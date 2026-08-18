#include "wal/wal.hpp"

#include <cstring>
#include <string>

#include "common/encoding.hpp"
#include "storage/page.hpp"

namespace vectorlite {
namespace {

constexpr std::size_t kRecordHeaderSize = 1 + 8 + 8 + 4 + 4;
constexpr std::size_t kRecordCrcSize = 4;

void AppendU8(std::vector<std::byte>& out, std::uint8_t value) {
  out.push_back(static_cast<std::byte>(value));
}

void AppendU32(std::vector<std::byte>& out, std::uint32_t value) {
  const std::size_t offset = out.size();
  out.resize(offset + 4);
  StoreU32LE(out, offset, value);
}

void AppendU64(std::vector<std::byte>& out, std::uint64_t value) {
  const std::size_t offset = out.size();
  out.resize(offset + 8);
  StoreU64LE(out, offset, value);
}

}  // namespace

std::string_view WalRecordTypeName(WalRecordType type) noexcept {
  switch (type) {
    case WalRecordType::kBegin:
      return "Begin";
    case WalRecordType::kBeforeImage:
      return "BeforeImage";
    case WalRecordType::kAfterImage:
      return "AfterImage";
    case WalRecordType::kCommit:
      return "Commit";
    case WalRecordType::kAbort:
      return "Abort";
  }
  return "Unknown";
}

std::span<const std::byte> WalRecord::image() const {
  if (!is_image() || payload.size() != kPageSize) {
    return {};
  }
  return payload;
}

// --- Writing -----------------------------------------------------------------

Result<Lsn> WalWriter::Append(WalRecordType type, TransactionId transaction,
                              PageId page, std::span<const std::byte> payload) {
  if (payload.size() > std::numeric_limits<std::uint32_t>::max()) {
    return MakeError(ErrorCode::kInvalidArgument, "WAL payload is too large");
  }
  const Lsn lsn = next_lsn_++;

  const std::size_t start = buffer_.size();
  AppendU8(buffer_, static_cast<std::uint8_t>(type));
  AppendU64(buffer_, lsn);
  AppendU64(buffer_, transaction);
  AppendU32(buffer_, page.value);
  AppendU32(buffer_, static_cast<std::uint32_t>(payload.size()));
  buffer_.insert(buffer_.end(), payload.begin(), payload.end());

  // The CRC covers the record's own bytes only, so a torn write damages
  // exactly the record it landed in and recovery can stop there.
  const std::uint32_t crc = Crc32(std::span<const std::byte>(buffer_).subspan(
      start, buffer_.size() - start));
  AppendU32(buffer_, crc);
  return lsn;
}

Status WalWriter::ExtendChain() {
  auto guard = pager_->AllocatePage(PageType::kWal);
  if (!guard.has_value()) {
    return MakeError(guard.error());
  }
  const PageId id = guard->page_id();
  const PayloadSpan payload = MutablePayload(guard->mutable_data());
  StoreU32LE(payload, kWalNextOffset, kInvalidPageId.value);
  StoreU16LE(payload, kWalUsedOffset, 0);
  guard->Unpin();

  if (tail_.IsValid()) {
    auto tail_guard = pager_->Fetch(tail_);
    if (!tail_guard.has_value()) {
      return MakeError(tail_guard.error());
    }
    StoreU32LE(MutablePayload(tail_guard->mutable_data()), kWalNextOffset,
               id.value);
  } else {
    head_ = id;
  }
  tail_ = id;
  tail_used_ = 0;
  return Ok();
}

Status WalWriter::Flush() {
  if (buffer_.empty()) {
    return Ok();
  }

  std::size_t written = 0;
  while (written < buffer_.size()) {
    if (!tail_.IsValid() || tail_used_ >= kWalPageCapacity) {
      if (const Status status = ExtendChain(); !status.has_value()) {
        return status;
      }
    }
    auto guard = pager_->Fetch(tail_);
    if (!guard.has_value()) {
      return MakeError(guard.error());
    }
    const PayloadSpan payload = MutablePayload(guard->mutable_data());

    const std::size_t room = kWalPageCapacity - tail_used_;
    const std::size_t chunk = std::min(room, buffer_.size() - written);
    std::memcpy(payload.data() + kWalDataOffset + tail_used_,
                buffer_.data() + written, chunk);
    tail_used_ += chunk;
    written += chunk;
    StoreU16LE(payload, kWalUsedOffset, static_cast<std::uint16_t>(tail_used_));
  }
  buffer_.clear();

  // The chain head has to be in the header before the log means anything:
  // recovery has no other way to find it.
  if (pager_->wal_head() != head_) {
    if (const Status status = pager_->SetWalHead(head_); !status.has_value()) {
      return status;
    }
  }
  return Ok();
}

Status WalWriter::Sync() {
  if (const Status status = Flush(); !status.has_value()) {
    return status;
  }
  // Every WAL page plus the header, then one fsync. Flushing the whole pool
  // here would write data pages too, which is exactly what write-ahead forbids
  // before the log is durable — but the pool has no "flush these pages only"
  // primitive, so the WAL pages are flushed individually.
  for (PageId id = head_; id.IsValid();) {
    auto guard = pager_->Fetch(id);
    if (!guard.has_value()) {
      return MakeError(guard.error());
    }
    const PageId next =
        PageId{LoadU32LE(Payload(guard->data()), kWalNextOffset)};
    guard->Unpin();
    if (const Status status = pager_->buffer_pool().FlushPage(id);
        !status.has_value()) {
      return status;
    }
    id = next;
  }
  return pager_->SyncMeta();
}

Status WalWriter::Release() {
  buffer_.clear();
  if (!head_.IsValid()) {
    return Ok();
  }
  const PageId head = head_;
  head_ = kInvalidPageId;
  tail_ = kInvalidPageId;
  tail_used_ = 0;

  // The header stops naming the chain before its pages are freed, so a crash
  // mid-release leaves an empty log rather than one pointing at reused pages.
  if (const Status status = pager_->SetWalHead(kInvalidPageId);
      !status.has_value()) {
    return status;
  }
  return ReleaseWalChain(*pager_, head);
}

// --- Reading -----------------------------------------------------------------

Result<std::vector<WalRecord>> ReadWalChain(Pager& pager, PageId head) {
  // The chain is gathered into one byte stream first, because a record may
  // straddle a page boundary and parsing across pages otherwise means tracking
  // two positions at once.
  std::vector<std::byte> log;
  std::size_t pages = 0;
  for (PageId id = head; id.IsValid();) {
    auto guard = pager.Fetch(id);
    if (!guard.has_value()) {
      return MakeError(guard.error());
    }
    const ConstPayloadSpan payload = Payload(guard->data());
    if (DecodeHeader(guard->data()).page_type != PageType::kWal) {
      return MakeError(ErrorCode::kWalCorruption,
                       "page " + std::to_string(id.value) +
                           " is in the WAL chain but is not a WAL page");
    }
    const std::size_t used = LoadU16LE(payload, kWalUsedOffset);
    if (used > kWalPageCapacity) {
      return MakeError(ErrorCode::kWalCorruption,
                       "WAL page " + std::to_string(id.value) + " claims " +
                           std::to_string(used) +
                           " bytes, more than it can hold");
    }
    log.insert(
        log.end(), payload.begin() + kWalDataOffset,
        payload.begin() + kWalDataOffset + static_cast<std::ptrdiff_t>(used));
    id = PageId{LoadU32LE(payload, kWalNextOffset)};

    if (++pages > pager.page_count()) {
      return MakeError(ErrorCode::kWalCorruption,
                       "the WAL chain contains a cycle");
    }
  }

  std::vector<WalRecord> records;
  std::size_t offset = 0;
  while (offset + kRecordHeaderSize + kRecordCrcSize <= log.size()) {
    const std::size_t start = offset;
    const auto raw_type = LoadU8(log, offset);
    WalRecord record;
    record.lsn = LoadU64LE(log, offset + 1);
    record.transaction = LoadU64LE(log, offset + 9);
    record.page = PageId{LoadU32LE(log, offset + 17)};
    const std::size_t payload_length = LoadU32LE(log, offset + 21);

    const std::size_t total =
        kRecordHeaderSize + payload_length + kRecordCrcSize;
    if (start + total > log.size()) {
      break;  // truncated tail: the record was never fully written
    }
    const std::uint32_t stored_crc =
        LoadU32LE(log, start + kRecordHeaderSize + payload_length);
    const std::uint32_t actual_crc =
        Crc32(std::span<const std::byte>(log).subspan(
            start, kRecordHeaderSize + payload_length));
    if (stored_crc != actual_crc) {
      break;  // torn write: everything from here on never happened
    }
    if (raw_type < static_cast<std::uint8_t>(WalRecordType::kBegin) ||
        raw_type > static_cast<std::uint8_t>(WalRecordType::kAfterImage)) {
      return MakeError(
          ErrorCode::kWalCorruption,
          "WAL record has an unknown type " + std::to_string(raw_type));
    }
    record.type = static_cast<WalRecordType>(raw_type);
    record.payload.assign(
        log.begin() + static_cast<std::ptrdiff_t>(start + kRecordHeaderSize),
        log.begin() + static_cast<std::ptrdiff_t>(start + kRecordHeaderSize +
                                                  payload_length));
    records.push_back(std::move(record));
    offset = start + total;
  }
  return records;
}

Status ReleaseWalChain(Pager& pager, PageId head) {
  std::size_t freed = 0;
  for (PageId id = head; id.IsValid();) {
    auto guard = pager.Fetch(id);
    if (!guard.has_value()) {
      return MakeError(guard.error());
    }
    const PageId next =
        PageId{LoadU32LE(Payload(guard->data()), kWalNextOffset)};
    guard->Unpin();
    if (const Status status = pager.FreePage(id); !status.has_value()) {
      return status;
    }
    id = next;
    if (++freed > pager.page_count()) {
      return MakeError(ErrorCode::kWalCorruption,
                       "the WAL chain contains a cycle");
    }
  }
  return Ok();
}

}  // namespace vectorlite
