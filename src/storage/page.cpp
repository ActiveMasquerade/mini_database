#include "storage/page.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "common/encoding.hpp"
#include "common/result.hpp"
#include "common/types.hpp"

namespace vectorlite {
namespace {

// Field offsets; see the layout table in page.hpp.
constexpr std::size_t kOffChecksum = 0;
constexpr std::size_t kOffPageId = 4;
constexpr std::size_t kOffLsn = 8;
constexpr std::size_t kOffPageType = 16;
constexpr std::size_t kOffReserved1 = 17;
constexpr std::size_t kOffFreeSpaceOffset = 18;
constexpr std::size_t kOffEntryCount = 20;
constexpr std::size_t kOffReserved2 = 22;

// Everything after the checksum field is protected by it.
constexpr std::size_t kChecksumCoverStart = 4;

constexpr std::uint32_t kCrc32Polynomial = 0xEDB8'8320u;

constexpr std::array<std::uint32_t, 256> MakeCrc32Table() {
  std::array<std::uint32_t, 256> table{};
  for (std::size_t i = 0; i < table.size(); ++i) {
    std::uint32_t remainder = static_cast<std::uint32_t>(i);
    for (int bit = 0; bit < 8; ++bit) {
      remainder = ((remainder & 1u) != 0u)
                      ? (kCrc32Polynomial ^ (remainder >> 1))
                      : (remainder >> 1);
    }
    table[i] = remainder;
  }
  return table;
}

constexpr std::array<std::uint32_t, 256> kCrc32Table = MakeCrc32Table();

}  // namespace

std::string_view PageTypeName(PageType type) noexcept {
  switch (type) {
    case PageType::kFree:
      return "Free";
    case PageType::kMeta:
      return "Meta";
    case PageType::kBTreeInternal:
      return "B+Internal";
    case PageType::kBTreeLeaf:
      return "B+Leaf";
    case PageType::kOverflow:
      return "Overflow";
    case PageType::kWal:
      return "WAL";
    case PageType::kCatalog:
      return "Catalog";
    case PageType::kVector:
      return "Vector";
  }
  return "Unknown";
}

bool IsKnownPageType(std::uint8_t raw) noexcept {
  return raw <= static_cast<std::uint8_t>(PageType::kVector);
}

std::uint32_t Crc32(std::span<const std::byte> bytes) noexcept {
  std::uint32_t crc = 0xFFFF'FFFFu;
  for (const std::byte b : bytes) {
    const std::size_t index = static_cast<std::size_t>(
        (crc ^ std::to_integer<std::uint32_t>(b)) & 0xFFu);
    crc = kCrc32Table[index] ^ (crc >> 8);
  }
  return crc ^ 0xFFFF'FFFFu;
}

PageHeader DecodeHeader(ConstPageSpan page) noexcept {
  PageHeader header;
  header.checksum = LoadU32LE(page, kOffChecksum);
  header.page_id = PageId{LoadU32LE(page, kOffPageId)};
  header.lsn = LoadU64LE(page, kOffLsn);
  header.page_type = static_cast<PageType>(LoadU8(page, kOffPageType));
  header.free_space_offset = LoadU16LE(page, kOffFreeSpaceOffset);
  header.entry_count = LoadU16LE(page, kOffEntryCount);
  return header;
}

void EncodeHeader(PageSpan page, const PageHeader& header) noexcept {
  StoreU32LE(page, kOffPageId, header.page_id.value);
  StoreU64LE(page, kOffLsn, header.lsn);
  StoreU8(page, kOffPageType, static_cast<std::uint8_t>(header.page_type));
  StoreU8(page, kOffReserved1, 0);
  StoreU16LE(page, kOffFreeSpaceOffset, header.free_space_offset);
  StoreU16LE(page, kOffEntryCount, header.entry_count);
  StoreU16LE(page, kOffReserved2, 0);
}

std::uint32_t ComputeChecksum(ConstPageSpan page) noexcept {
  return Crc32(page.subspan(kChecksumCoverStart));
}

void SealPage(PageSpan page) noexcept {
  StoreU32LE(page, kOffChecksum, ComputeChecksum(page));
}

void InitializePage(PageSpan page, PageId id, PageType type) noexcept {
  std::ranges::fill(page, std::byte{0});
  PageHeader header;
  header.page_id = id;
  header.page_type = type;
  EncodeHeader(page, header);
}

Status VerifyPage(ConstPageSpan page, PageId expected) noexcept {
  const std::uint32_t stored = LoadU32LE(page, kOffChecksum);
  const std::uint32_t actual = ComputeChecksum(page);
  if (stored != actual) {
    return MakeError(ErrorCode::kChecksumMismatch,
                     "page " + std::to_string(expected.value) + ": checksum " +
                         std::to_string(stored) + " does not match computed " +
                         std::to_string(actual));
  }

  const std::uint32_t stored_id = LoadU32LE(page, kOffPageId);
  if (stored_id != expected.value) {
    return MakeError(ErrorCode::kCorruptPage,
                     "page " + std::to_string(expected.value) +
                         ": header claims page id " +
                         std::to_string(stored_id));
  }

  const std::uint8_t raw_type = LoadU8(page, kOffPageType);
  if (!IsKnownPageType(raw_type)) {
    return MakeError(ErrorCode::kInvalidPageType,
                     "page " + std::to_string(expected.value) +
                         ": unknown page type " + std::to_string(raw_type));
  }
  return Ok();
}

ConstPayloadSpan Payload(ConstPageSpan page) noexcept {
  return page.subspan<kPageHeaderSize, kPagePayloadSize>();
}

PayloadSpan MutablePayload(PageSpan page) noexcept {
  return page.subspan<kPageHeaderSize, kPagePayloadSize>();
}

}  // namespace vectorlite
