// include/btree/node.hpp
//
// Slotted-page B+Tree nodes (SPEC 7, refined by RFC 0002).
//
// A node is a view over a page's payload, never an owner. Nothing here
// allocates, so descending the tree touches only the buffer pool's frames
// (SPEC 6).
//
// Layout within the 4072-byte page payload:
//
//   offset  size  field
//   0       4     leaf: next_leaf page id | internal: rightmost child page id
//   4       2*n   slot array, n = entry_count, each slot a u16 cell offset
//   ...           free space
//   f..4072       cells, packed downward from the end of the payload
//
// `f` is the page header's free_space_offset. Cells are kept contiguous:
// removing one shifts the cells below it up rather than leaving a hole, so
// there is no fragmentation and no compaction pass that would need a scratch
// buffer.
//
// Cell contents:
//
//   leaf:      u16 key_len | u16 value_len | key | value
//   internal:  u16 key_len | u32 child     | key
//
// A leaf value_len's high bit is the overflow flag (RFC 0006). When it is set,
// the value stored in the cell is not the entry's value but an eight-byte
// reference to a chain of PageType::kOverflow pages holding it. A cell is
// bounded by a quarter page, so a real length never reaches 0x8000 and an
// inline cell is byte-for-byte what it was before overflow pages existed.
//
// For an internal node with keys k[0..n) and children c[0..n) plus a rightmost
// child, c[i] holds keys < k[i], and the rightmost child holds keys >= k[n-1].

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include "common/result.hpp"
#include "common/types.hpp"
#include "storage/page.hpp"

namespace vectorlite {

inline constexpr std::size_t kNodeHeaderSize = 4;
inline constexpr std::size_t kSlotSize = 2;

// Space a node has for slots plus cells.
inline constexpr std::size_t kNodeUsableSize =
    kPagePayloadSize - kNodeHeaderSize;

inline constexpr std::size_t kLeafCellOverhead = 4;      // key_len + value_len
inline constexpr std::size_t kInternalCellOverhead = 6;  // key_len + child

// A quarter of the usable space, which is what makes "split, then insert into
// the half the key belongs to" always succeed.
//
// After splitting a full node the left half can hold up to half the usable
// space plus one whole cell, so its remaining room is at least
// `kNodeUsableSize/2 - kMaxCellSize`. Requiring that to be at least another
// full cell gives 2*kMaxCellSize <= kNodeUsableSize/2, i.e. a quarter. A
// half-page bound looks sufficient but leaves cases where the post-split
// insert still fails and the tree would have to split twice.
//
// RFC 0002: the resulting ~1KB limit is close to SQLite's own max-local-payload
// for a 4KB page, which is the same trade-off arrived at independently. RFC
// 0006 turns it from a hard limit into the threshold at which a value spills to
// an overflow chain.
inline constexpr std::size_t kMaxCellSize = kNodeUsableSize / 4 - kSlotSize;

// Set in a leaf cell's value_len to mark the value as a chain reference.
inline constexpr std::uint16_t kOverflowFlag = 0x8000;

// u32 total_length | u32 chain_head, the whole of an overflow cell's value.
inline constexpr std::size_t kOverflowRefSize = 8;

// Keys are bounded by the internal-cell form, because a leaf key can be copied
// up into a separator: a key that fits a leaf but not an internal node would
// make an otherwise valid split impossible.
inline constexpr std::size_t kMaxKeySize = kMaxCellSize - kInternalCellOverhead;
inline constexpr std::size_t kMaxLeafPayload = kMaxCellSize - kLeafCellOverhead;

// Read-only view of a node.
class NodeView {
 public:
  explicit NodeView(ConstPageSpan page) : page_(page) {}

  [[nodiscard]] PageId page_id() const noexcept;
  [[nodiscard]] PageType page_type() const noexcept;
  [[nodiscard]] bool is_leaf() const noexcept;
  [[nodiscard]] std::uint16_t entry_count() const noexcept;

  // Leaf only: the next leaf in key order, or kInvalidPageId at the end of the
  // chain (SPEC 7: leaves are linked for range scans).
  [[nodiscard]] PageId next_leaf() const noexcept;

  // Internal only: the child holding keys >= the last key.
  [[nodiscard]] PageId rightmost_child() const noexcept;

  [[nodiscard]] std::span<const std::byte> KeyAt(std::uint16_t index) const;
  // Leaf only: the bytes stored in the cell. For an overflow entry that is the
  // eight-byte chain reference, not the value; callers that move cells around
  // (split, merge, redistribute) want exactly this, and callers that want the
  // value go through BTree, which resolves the chain.
  [[nodiscard]] std::span<const std::byte> ValueAt(std::uint16_t index) const;
  // Leaf only: whether ValueAt(index) is a chain reference (RFC 0006).
  [[nodiscard]] bool IsOverflowAt(std::uint16_t index) const;
  // Internal only.
  [[nodiscard]] PageId ChildAt(std::uint16_t index) const;

  // First index whose key is >= `key`, or entry_count() if there is none.
  [[nodiscard]] std::uint16_t LowerBound(std::span<const std::byte> key) const;

  // Index of an exactly matching key, if present.
  [[nodiscard]] std::optional<std::uint16_t> Find(
      std::span<const std::byte> key) const;

  // Internal only: index of the child to descend into, in [0, entry_count()].
  // entry_count() names the rightmost child, which has no cell of its own.
  [[nodiscard]] std::uint16_t ChildIndexFor(
      std::span<const std::byte> key) const;

  // Internal only: child by index, where entry_count() is the rightmost child.
  [[nodiscard]] PageId ChildAtIndex(std::uint16_t index) const;

  // Internal only: the child to descend into when searching for `key`.
  [[nodiscard]] PageId ChildFor(std::span<const std::byte> key) const;

  [[nodiscard]] std::size_t CellSizeAt(std::uint16_t index) const;

  // Slots plus cells. This, not the entry count, is what occupancy is measured
  // against (RFC 0002).
  [[nodiscard]] std::size_t used_bytes() const;
  [[nodiscard]] std::size_t free_bytes() const;

  // True when the node holds less than half its usable space. The root is
  // exempt; callers know whether they are looking at it.
  [[nodiscard]] bool IsUnderflowing() const;

  // Whether a cell of `cell_size` bytes plus its slot would still fit.
  [[nodiscard]] bool HasRoomFor(std::size_t cell_size) const;

 protected:
  [[nodiscard]] ConstPayloadSpan payload() const { return Payload(page_); }
  [[nodiscard]] std::uint16_t SlotAt(std::uint16_t index) const;
  [[nodiscard]] std::uint16_t free_space_offset() const noexcept;
  [[nodiscard]] std::size_t slots_end() const noexcept;

  ConstPageSpan page_;
};

// Read-write node. Mutating through this marks nothing dirty on its own; the
// caller obtained the PageSpan from PageGuard::mutable_data(), which did.
class Node : public NodeView {
 public:
  explicit Node(PageSpan page) : NodeView(ConstPageSpan(page)), page_(page) {}

  // Turns a freshly allocated page into an empty node of the given kind.
  static void InitLeaf(PageSpan page, PageId id);
  static void InitInternal(PageSpan page, PageId id);

  void set_next_leaf(PageId id);
  void set_rightmost_child(PageId id);
  void SetChildAt(std::uint16_t index, PageId child);

  // Inserts at `index`, shifting later slots right. Fails with kNoSpaceLeft if
  // the cell does not fit, and with kOutOfRange if it exceeds kMaxCellSize.
  // `overflow` records that `value` is a chain reference rather than the
  // entry's value; the node stores it either way and never follows it.
  [[nodiscard]] Status InsertLeafCell(std::uint16_t index,
                                      std::span<const std::byte> key,
                                      std::span<const std::byte> value,
                                      bool overflow = false);
  [[nodiscard]] Status InsertInternalCell(std::uint16_t index,
                                          std::span<const std::byte> key,
                                          PageId child);

  [[nodiscard]] Status AppendLeafCell(std::span<const std::byte> key,
                                      std::span<const std::byte> value,
                                      bool overflow = false);
  [[nodiscard]] Status AppendInternalCell(std::span<const std::byte> key,
                                          PageId child);

  // Replaces the value of an existing leaf entry, growing or shrinking the
  // cell in place.
  [[nodiscard]] Status ReplaceValueAt(std::uint16_t index,
                                      std::span<const std::byte> value,
                                      bool overflow = false);

  void RemoveCell(std::uint16_t index);

  // Index at which to split so both halves hold at least half their usable
  // space. Returns a value in [1, entry_count).
  [[nodiscard]] std::uint16_t SplitIndex() const;

 private:
  [[nodiscard]] PayloadSpan mutable_payload() { return MutablePayload(page_); }
  void SetSlotAt(std::uint16_t index, std::uint16_t offset);
  void set_entry_count(std::uint16_t count);
  void set_free_space_offset(std::uint16_t offset);

  // Carves `size` bytes off the cell heap and inserts a slot at `index`
  // pointing at them. Returns the payload offset of the new cell.
  [[nodiscard]] Result<std::uint16_t> AllocateCell(std::uint16_t index,
                                                   std::size_t size);

  PageSpan page_;
};

}  // namespace vectorlite
