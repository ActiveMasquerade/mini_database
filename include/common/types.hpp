// include/common/types.hpp
//
// Engine-wide vocabulary types. Everything here is a plain value with no
// behaviour beyond comparison, so any subsystem may depend on it without
// creating a layering edge.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

namespace vectorlite {

// SPEC 6: fixed 4096-byte pages, everywhere, forever.
inline constexpr std::size_t kPageSize = 4096;

// A page number within the database file. Wrapped in a struct rather than
// aliased to uint32_t so a page number can never be silently passed where a
// count, an offset, or a frame index is expected.
struct PageId {
  static constexpr std::uint32_t kInvalidValue = 0xFFFF'FFFFu;

  std::uint32_t value = kInvalidValue;

  [[nodiscard]] constexpr bool IsValid() const noexcept {
    return value != kInvalidValue;
  }

  friend constexpr auto operator<=>(const PageId&, const PageId&) = default;
};

inline constexpr PageId kInvalidPageId{PageId::kInvalidValue};

// SPEC 16: page 0 is always the database header.
inline constexpr PageId kMetaPageId{0};

[[nodiscard]] constexpr std::uint64_t PageOffset(PageId id) noexcept {
  return static_cast<std::uint64_t>(id.value) * kPageSize;
}

// Log sequence number (SPEC 6 page header, SPEC 11). Zero means "never
// written by a logged operation".
using Lsn = std::uint64_t;
inline constexpr Lsn kNoLsn = 0;

}  // namespace vectorlite

template <>
struct std::hash<vectorlite::PageId> {
  [[nodiscard]] std::size_t operator()(
      const vectorlite::PageId& id) const noexcept {
    return std::hash<std::uint32_t>{}(id.value);
  }
};
