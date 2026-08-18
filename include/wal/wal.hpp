// include/wal/wal.hpp
//
// The write-ahead log (SPEC 11), stored as a chain of PageType::kWal pages
// allocated from the pager (RFC 0005). Nothing here names a file: SPEC 4.1
// makes the pager the only module allowed to touch the filesystem, so the log
// is paged storage like everything else.
//
// WAL page payload:
//
//   offset  size  field
//   0       4     next_wal_page   kInvalidPageId at the tail
//   4       2     bytes_used      record bytes written into this page
//   6       ...   record bytes
//
// Record, little-endian, spanning page boundaries freely:
//
//   u8  type
//   u64 lsn
//   u64 transaction_id
//   u32 page_id           kInvalidPageId for non-page records
//   u32 payload_length
//   ... payload
//   u32 crc32             over every preceding byte of this record
//
// An image record's payload is one whole page, so both redo and undo are an
// unconditional page overwrite rather than a replay of logical work that might
// be half-applied.
//
// Before-images are logged when a page is first modified and after-images when
// the transaction commits. That split is what makes the ordering rule cheap to
// honour: by the time any page can be written to disk its undo record is
// already in the log, so an eviction of uncommitted data is always reversible,
// while redo information is only needed for transactions that reached commit.
//
// The per-record CRC is what makes a torn tail detectable: reading stops at the
// first record that fails its checksum or claims to run past what was written,
// and everything after it is treated as never having been logged.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "common/result.hpp"
#include "common/types.hpp"
#include "pager/pager.hpp"

namespace vectorlite {

enum class WalRecordType : std::uint8_t {
  kBegin = 1,
  // The page as it was before the transaction first modified it. Appended at
  // modification time, so a page's undo record always exists before that page
  // can be written to disk.
  kBeforeImage = 2,
  kCommit = 3,
  kAbort = 4,
  // The page as it is at commit. Appended only during commit, since only a
  // committed transaction is ever redone.
  kAfterImage = 5,
};

[[nodiscard]] std::string_view WalRecordTypeName(WalRecordType type) noexcept;

using TransactionId = std::uint64_t;
inline constexpr TransactionId kNoTransaction = 0;

struct WalRecord {
  WalRecordType type = WalRecordType::kBegin;
  Lsn lsn = kNoLsn;
  TransactionId transaction = kNoTransaction;
  PageId page{};
  // One whole page for kBeforeImage and kAfterImage, empty otherwise.
  std::vector<std::byte> payload;

  [[nodiscard]] bool is_image() const noexcept {
    return type == WalRecordType::kBeforeImage ||
           type == WalRecordType::kAfterImage;
  }
  [[nodiscard]] std::span<const std::byte> image() const;
};

// Layout constants, exposed so the tests can reason about page boundaries
// rather than rediscover them.
inline constexpr std::size_t kWalNextOffset = 0;
inline constexpr std::size_t kWalUsedOffset = 4;
inline constexpr std::size_t kWalDataOffset = 6;
inline constexpr std::size_t kWalPageCapacity =
    kPagePayloadSize - kWalDataOffset;

// Appends records to the chain, allocating pages as it fills them.
//
// Records are buffered in memory and only reach WAL pages on Flush(), so a
// transaction that never commits costs no page writes. Flush() is what the
// write-ahead rule triggers, and Sync() is what a commit needs.
class WalWriter {
 public:
  explicit WalWriter(Pager& pager) : pager_(&pager) {}

  // Buffers a record and returns its LSN.
  [[nodiscard]] Result<Lsn> Append(WalRecordType type,
                                   TransactionId transaction, PageId page,
                                   std::span<const std::byte> payload);

  // Writes buffered records into WAL pages, extending the chain as needed, and
  // records the chain head in the database header. Does not fsync.
  [[nodiscard]] Status Flush();

  // Flush, then fsync the log and the header. After this returns, every record
  // appended so far survives a crash.
  [[nodiscard]] Status Sync();

  // Frees every page of the chain and clears the header's chain head. Called
  // once a commit's data pages are durable, and after a rollback.
  [[nodiscard]] Status Release();

  [[nodiscard]] Lsn next_lsn() const noexcept { return next_lsn_; }
  [[nodiscard]] bool has_buffered_records() const noexcept {
    return !buffer_.empty();
  }

 private:
  // Adds one page to the tail of the chain.
  [[nodiscard]] Status ExtendChain();

  Pager* pager_;
  Lsn next_lsn_ = 1;
  // Records serialized but not yet written into WAL pages.
  std::vector<std::byte> buffer_;
  PageId head_ = kInvalidPageId;
  PageId tail_ = kInvalidPageId;
  // Bytes already used in the tail page.
  std::size_t tail_used_ = 0;
};

// Reads the whole chain, stopping at the first damaged record.
[[nodiscard]] Result<std::vector<WalRecord>> ReadWalChain(Pager& pager,
                                                          PageId head);

// Frees every page of a chain. Used by recovery, which has no writer.
[[nodiscard]] Status ReleaseWalChain(Pager& pager, PageId head);

}  // namespace vectorlite
