// include/btree/overflow.hpp
//
// Overflow chains (SPEC 12, RFC 0006): a byte stream spread over
// PageType::kOverflow pages, for values too large to live inside a leaf cell.
//
// Page payload:
//
//   offset  size  field
//   0       4     next_page   kInvalidPageId at the tail
//   4       4     bytes_used  data bytes in this page
//   8       ...   data
//
// This is B+Tree-private in spirit — nothing above the tree should know a value
// was chained — but it lives in include/ because the tree's own translation
// units span two files. SPEC 22.2 still applies: only the B+Tree module calls
// these.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "common/result.hpp"
#include "common/types.hpp"
#include "pager/pager.hpp"
#include "storage/page.hpp"

namespace vectorlite {

inline constexpr std::size_t kOverflowNextOffset = 0;
inline constexpr std::size_t kOverflowUsedOffset = 4;
inline constexpr std::size_t kOverflowDataOffset = 8;
inline constexpr std::size_t kOverflowPageCapacity =
    kPagePayloadSize - kOverflowDataOffset;

// Writes `data` to a fresh chain and returns its head.
[[nodiscard]] Result<PageId> WriteOverflowChain(
    Pager& pager, std::span<const std::byte> data);

// Reads a chain into `out`, which is resized to `total_length`. Fails with
// kCorruptPage if the chain is shorter than claimed or contains a cycle.
[[nodiscard]] Status ReadOverflowChain(Pager& pager, PageId head,
                                       std::uint32_t total_length,
                                       std::vector<std::byte>& out);

// Returns every page of the chain to the free list.
[[nodiscard]] Status FreeOverflowChain(Pager& pager, PageId head);

// Walks the chain without materializing it, returning how many bytes it holds.
// Used by the invariant checker, which cares that a chain is intact rather than
// what it contains.
[[nodiscard]] Result<std::uint32_t> MeasureOverflowChain(Pager& pager,
                                                         PageId head);

}  // namespace vectorlite
