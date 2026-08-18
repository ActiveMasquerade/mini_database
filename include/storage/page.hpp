// include/storage/page.hpp
//
// The on-disk page format (SPEC 6).
//
// This is a leaf header: it depends only on common/ and on nothing else in
// storage/. That is what lets pager/ include it without inverting the layering
// in SPEC 3 — the pager depends on the page *format*, which is shared
// vocabulary, not on the storage engine's logic.
//
// Pages are always interpreted through fixed-extent spans over caller-owned
// bytes. Nothing here allocates, so page traversal stays allocation-free as
// SPEC 6 requires.
//
// Layout, all little-endian:
//
//   offset  size  field
//   0       4     checksum            CRC-32 over bytes [4, 4096)
//   4       4     page_id
//   8       8     lsn
//   16      1     page_type
//   17      1     (reserved, zero)
//   18      2     free_space_offset   bytes into the payload
//   20      2     entry_count
//   22      2     (reserved, zero)
//   24      4072  payload
//
// The checksum occupies the first field so that every other byte of the page,
// header included, is covered by it.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

#include "common/result.hpp"
#include "common/types.hpp"

namespace vectorlite {

inline constexpr std::size_t kPageHeaderSize = 24;
inline constexpr std::size_t kPagePayloadSize = kPageSize - kPageHeaderSize;

using PageSpan = std::span<std::byte, kPageSize>;
using ConstPageSpan = std::span<const std::byte, kPageSize>;
using PayloadSpan = std::span<std::byte, kPagePayloadSize>;
using ConstPayloadSpan = std::span<const std::byte, kPagePayloadSize>;

// SPEC 6. kFree is not in the spec's list; it marks a page sitting on the free
// page list (SPEC 16) and is what a freed page's type becomes.
enum class PageType : std::uint8_t {
  kFree = 0,
  kMeta = 1,
  kBTreeInternal = 2,
  kBTreeLeaf = 3,
  kOverflow = 4,
  kWal = 5,
  kCatalog = 6,
  kVector = 7,
};

[[nodiscard]] std::string_view PageTypeName(PageType type) noexcept;
[[nodiscard]] bool IsKnownPageType(std::uint8_t raw) noexcept;

// The decoded header. This is a host-side value, deliberately not a packed
// struct overlaid on the page: encoding is explicit so the file format does
// not depend on the compiler's layout or the host's byte order.
struct PageHeader {
  std::uint32_t checksum = 0;
  PageId page_id{};
  Lsn lsn = kNoLsn;
  PageType page_type = PageType::kFree;
  std::uint16_t free_space_offset = 0;
  std::uint16_t entry_count = 0;

  friend bool operator==(const PageHeader&, const PageHeader&) = default;
};

[[nodiscard]] std::uint32_t Crc32(std::span<const std::byte> bytes) noexcept;

[[nodiscard]] PageHeader DecodeHeader(ConstPageSpan page) noexcept;

// Writes every header field except the checksum, which is only meaningful once
// the payload is final; call SealPage() before the page reaches the disk.
void EncodeHeader(PageSpan page, const PageHeader& header) noexcept;

// CRC-32 over bytes [4, 4096), i.e. everything the checksum protects.
[[nodiscard]] std::uint32_t ComputeChecksum(ConstPageSpan page) noexcept;

// Recomputes and stores the checksum. The buffer pool calls this immediately
// before writing, so callers never manage checksums by hand.
void SealPage(PageSpan page) noexcept;

// Zero-fills the page and writes a fresh header. Used for newly allocated
// pages, which must not expose whatever the recycled frame or file block
// previously held.
void InitializePage(PageSpan page, PageId id, PageType type) noexcept;

// Checks the checksum, then that the page identifies as `expected` and carries
// a known type. Checksum mismatch and invalid page type are fatal per SPEC 17;
// the returned Error reflects that.
[[nodiscard]] Status VerifyPage(ConstPageSpan page, PageId expected) noexcept;

[[nodiscard]] ConstPayloadSpan Payload(ConstPageSpan page) noexcept;
[[nodiscard]] PayloadSpan MutablePayload(PageSpan page) noexcept;

}  // namespace vectorlite
