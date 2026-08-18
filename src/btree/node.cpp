#include "btree/node.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "common/encoding.hpp"
#include "common/result.hpp"
#include "common/types.hpp"
#include "storage/key.hpp"
#include "storage/page.hpp"

namespace vectorlite {
namespace {

// Node header, at the start of the page payload.
constexpr std::size_t kOffLink = 0;  // next_leaf or rightmost_child

// Cell field offsets, relative to the cell's own start.
constexpr std::size_t kOffKeyLen = 0;
constexpr std::size_t kOffLeafValueLen = 2;
constexpr std::size_t kOffInternalChild = 2;

constexpr std::size_t kSlotArrayStart = kNodeHeaderSize;

std::uint16_t ToU16(std::size_t value) {
  return static_cast<std::uint16_t>(value);
}

// The stored value_len with the overflow flag masked off (RFC 0006).
std::size_t ValueLength(std::uint16_t stored) {
  return stored & static_cast<std::uint16_t>(~kOverflowFlag);
}

}  // namespace

// --- NodeView ---------------------------------------------------------------

PageId NodeView::page_id() const noexcept {
  return DecodeHeader(page_).page_id;
}

PageType NodeView::page_type() const noexcept {
  return DecodeHeader(page_).page_type;
}

bool NodeView::is_leaf() const noexcept {
  return page_type() == PageType::kBTreeLeaf;
}

std::uint16_t NodeView::entry_count() const noexcept {
  return DecodeHeader(page_).entry_count;
}

std::uint16_t NodeView::free_space_offset() const noexcept {
  return DecodeHeader(page_).free_space_offset;
}

std::size_t NodeView::slots_end() const noexcept {
  return kSlotArrayStart + static_cast<std::size_t>(entry_count()) * kSlotSize;
}

PageId NodeView::next_leaf() const noexcept {
  return PageId{LoadU32LE(payload(), kOffLink)};
}

PageId NodeView::rightmost_child() const noexcept {
  return PageId{LoadU32LE(payload(), kOffLink)};
}

std::uint16_t NodeView::SlotAt(std::uint16_t index) const {
  return LoadU16LE(
      payload(), kSlotArrayStart + static_cast<std::size_t>(index) * kSlotSize);
}

std::span<const std::byte> NodeView::KeyAt(std::uint16_t index) const {
  const ConstPayloadSpan data = payload();
  const std::size_t cell = SlotAt(index);
  const std::size_t key_len = LoadU16LE(data, cell + kOffKeyLen);
  const std::size_t key_start =
      cell + (is_leaf() ? kLeafCellOverhead : kInternalCellOverhead);
  return data.subspan(key_start, key_len);
}

std::span<const std::byte> NodeView::ValueAt(std::uint16_t index) const {
  const ConstPayloadSpan data = payload();
  const std::size_t cell = SlotAt(index);
  const std::size_t key_len = LoadU16LE(data, cell + kOffKeyLen);
  const std::size_t value_len =
      ValueLength(LoadU16LE(data, cell + kOffLeafValueLen));
  return data.subspan(cell + kLeafCellOverhead + key_len, value_len);
}

bool NodeView::IsOverflowAt(std::uint16_t index) const {
  return (LoadU16LE(payload(), SlotAt(index) + kOffLeafValueLen) &
          kOverflowFlag) != 0;
}

PageId NodeView::ChildAt(std::uint16_t index) const {
  return PageId{LoadU32LE(payload(), SlotAt(index) + kOffInternalChild)};
}

std::size_t NodeView::CellSizeAt(std::uint16_t index) const {
  const ConstPayloadSpan data = payload();
  const std::size_t cell = SlotAt(index);
  const std::size_t key_len = LoadU16LE(data, cell + kOffKeyLen);
  if (is_leaf()) {
    return kLeafCellOverhead + key_len +
           ValueLength(LoadU16LE(data, cell + kOffLeafValueLen));
  }
  return kInternalCellOverhead + key_len;
}

std::uint16_t NodeView::LowerBound(std::span<const std::byte> key) const {
  std::uint16_t low = 0;
  std::uint16_t high = entry_count();
  while (low < high) {
    const std::uint16_t mid =
        static_cast<std::uint16_t>(low + (high - low) / 2);
    if (CompareKeys(KeyAt(mid), key) < 0) {
      low = static_cast<std::uint16_t>(mid + 1);
    } else {
      high = mid;
    }
  }
  return low;
}

std::optional<std::uint16_t> NodeView::Find(
    std::span<const std::byte> key) const {
  const std::uint16_t index = LowerBound(key);
  if (index < entry_count() && CompareKeys(KeyAt(index), key) == 0) {
    return index;
  }
  return std::nullopt;
}

std::uint16_t NodeView::ChildIndexFor(std::span<const std::byte> key) const {
  // c[i] holds keys < k[i], so the first k[i] > key names the child. Note the
  // strict comparison: LowerBound finds k[i] >= key, and on equality the key
  // belongs to the right of that separator, in c[i+1].
  const std::uint16_t index = LowerBound(key);
  const std::uint16_t count = entry_count();
  if (index < count && CompareKeys(KeyAt(index), key) == 0) {
    return static_cast<std::uint16_t>(index + 1);
  }
  return index;
}

PageId NodeView::ChildAtIndex(std::uint16_t index) const {
  return index == entry_count() ? rightmost_child() : ChildAt(index);
}

PageId NodeView::ChildFor(std::span<const std::byte> key) const {
  return ChildAtIndex(ChildIndexFor(key));
}

std::size_t NodeView::used_bytes() const {
  std::size_t total = static_cast<std::size_t>(entry_count()) * kSlotSize;
  for (std::uint16_t i = 0; i < entry_count(); ++i) {
    total += CellSizeAt(i);
  }
  return total;
}

std::size_t NodeView::free_bytes() const {
  return static_cast<std::size_t>(free_space_offset()) - slots_end();
}

bool NodeView::IsUnderflowing() const {
  return used_bytes() * 2 < kNodeUsableSize;
}

bool NodeView::HasRoomFor(std::size_t cell_size) const {
  return free_bytes() >= cell_size + kSlotSize;
}

// --- Node -------------------------------------------------------------------

void Node::InitLeaf(PageSpan page, PageId id) {
  InitializePage(page, id, PageType::kBTreeLeaf);
  Node node(page);
  node.set_free_space_offset(ToU16(kPagePayloadSize));
  node.set_next_leaf(kInvalidPageId);
}

void Node::InitInternal(PageSpan page, PageId id) {
  InitializePage(page, id, PageType::kBTreeInternal);
  Node node(page);
  node.set_free_space_offset(ToU16(kPagePayloadSize));
  node.set_rightmost_child(kInvalidPageId);
}

void Node::set_next_leaf(PageId id) {
  StoreU32LE(mutable_payload(), kOffLink, id.value);
}

void Node::set_rightmost_child(PageId id) {
  StoreU32LE(mutable_payload(), kOffLink, id.value);
}

void Node::SetChildAt(std::uint16_t index, PageId child) {
  StoreU32LE(mutable_payload(), SlotAt(index) + kOffInternalChild, child.value);
}

void Node::SetSlotAt(std::uint16_t index, std::uint16_t offset) {
  StoreU16LE(mutable_payload(),
             kSlotArrayStart + static_cast<std::size_t>(index) * kSlotSize,
             offset);
}

void Node::set_entry_count(std::uint16_t count) {
  PageHeader header = DecodeHeader(page_);
  header.entry_count = count;
  EncodeHeader(page_, header);
}

void Node::set_free_space_offset(std::uint16_t offset) {
  PageHeader header = DecodeHeader(page_);
  header.free_space_offset = offset;
  EncodeHeader(page_, header);
}

Result<std::uint16_t> Node::AllocateCell(std::uint16_t index,
                                         std::size_t size) {
  if (size > kMaxCellSize) {
    // Reaching this means the B+Tree failed to spill an oversized value to an
    // overflow chain (RFC 0006), which is a bug rather than a user error.
    return MakeError(ErrorCode::kInvariantViolation,
                     "cell of " + std::to_string(size) +
                         " bytes exceeds the maximum cell size of " +
                         std::to_string(kMaxCellSize) +
                         "; the value should have been spilled to an overflow "
                         "chain (see RFC 0006)");
  }
  if (!HasRoomFor(size)) {
    return MakeError(ErrorCode::kNoSpaceLeft, "node is full");
  }

  const std::uint16_t count = entry_count();
  const std::uint16_t cell_offset = ToU16(free_space_offset() - size);
  const PayloadSpan data = mutable_payload();

  // Shift the slots at and after `index` one position right.
  if (index < count) {
    const std::size_t from =
        kSlotArrayStart + static_cast<std::size_t>(index) * kSlotSize;
    const std::size_t bytes =
        static_cast<std::size_t>(count - index) * kSlotSize;
    std::memmove(data.data() + from + kSlotSize, data.data() + from, bytes);
  }

  set_free_space_offset(cell_offset);
  set_entry_count(static_cast<std::uint16_t>(count + 1));
  SetSlotAt(index, cell_offset);
  return cell_offset;
}

Status Node::InsertLeafCell(std::uint16_t index, std::span<const std::byte> key,
                            std::span<const std::byte> value, bool overflow) {
  const std::size_t size = kLeafCellOverhead + key.size() + value.size();
  auto offset = AllocateCell(index, size);
  if (!offset.has_value()) {
    return MakeError(offset.error());
  }

  const PayloadSpan data = mutable_payload();
  StoreU16LE(data, *offset + kOffKeyLen, ToU16(key.size()));
  StoreU16LE(data, *offset + kOffLeafValueLen,
             static_cast<std::uint16_t>(ToU16(value.size()) |
                                        (overflow ? kOverflowFlag : 0)));
  const auto key_start =
      static_cast<std::ptrdiff_t>(*offset + kLeafCellOverhead);
  std::ranges::copy(key, data.begin() + key_start);
  std::ranges::copy(value, data.begin() + key_start +
                               static_cast<std::ptrdiff_t>(key.size()));
  return Ok();
}

Status Node::InsertInternalCell(std::uint16_t index,
                                std::span<const std::byte> key, PageId child) {
  const std::size_t size = kInternalCellOverhead + key.size();
  auto offset = AllocateCell(index, size);
  if (!offset.has_value()) {
    return MakeError(offset.error());
  }

  const PayloadSpan data = mutable_payload();
  StoreU16LE(data, *offset + kOffKeyLen, ToU16(key.size()));
  StoreU32LE(data, *offset + kOffInternalChild, child.value);
  std::ranges::copy(key, data.begin() + static_cast<std::ptrdiff_t>(
                                            *offset + kInternalCellOverhead));
  return Ok();
}

Status Node::AppendLeafCell(std::span<const std::byte> key,
                            std::span<const std::byte> value, bool overflow) {
  return InsertLeafCell(entry_count(), key, value, overflow);
}

Status Node::AppendInternalCell(std::span<const std::byte> key, PageId child) {
  return InsertInternalCell(entry_count(), key, child);
}

Status Node::ReplaceValueAt(std::uint16_t index,
                            std::span<const std::byte> value, bool overflow) {
  const std::span<const std::byte> key = KeyAt(index);
  const std::size_t new_size = kLeafCellOverhead + key.size() + value.size();

  // Check for room *before* removing anything. Remove-then-insert would lose
  // the entry outright if the larger value did not fit.
  if (new_size > kMaxCellSize || free_bytes() + CellSizeAt(index) < new_size) {
    return MakeError(ErrorCode::kNoSpaceLeft,
                     "replacement value does not fit in the node");
  }

  // Cells are packed, so resizing in place would have to move every cell below
  // this one. Removing and reinserting reuses the shift logic that already
  // exists, keeping one copy of it correct.
  const std::vector<std::byte> key_copy(key.begin(), key.end());
  RemoveCell(index);
  return InsertLeafCell(index, key_copy, value, overflow);
}

void Node::RemoveCell(std::uint16_t index) {
  const std::uint16_t count = entry_count();
  const std::uint16_t cell_offset = SlotAt(index);
  const std::size_t size = CellSizeAt(index);
  const std::uint16_t heap_start = free_space_offset();
  const PayloadSpan data = mutable_payload();

  // Close the hole: every cell below this one (lower offset) moves up by the
  // removed cell's size, so the heap stays contiguous and no compaction pass
  // is ever needed.
  const std::size_t below = static_cast<std::size_t>(cell_offset) - heap_start;
  if (below > 0) {
    std::memmove(data.data() + heap_start + size, data.data() + heap_start,
                 below);
  }

  // Drop the slot, then fix up every slot that pointed below the hole.
  const std::size_t slot_pos =
      kSlotArrayStart + static_cast<std::size_t>(index) * kSlotSize;
  const std::size_t tail =
      static_cast<std::size_t>(count - index - 1) * kSlotSize;
  if (tail > 0) {
    std::memmove(data.data() + slot_pos, data.data() + slot_pos + kSlotSize,
                 tail);
  }

  set_entry_count(static_cast<std::uint16_t>(count - 1));
  set_free_space_offset(ToU16(heap_start + size));

  for (std::uint16_t i = 0; i < count - 1; ++i) {
    const std::uint16_t offset = SlotAt(i);
    if (offset < cell_offset) {
      SetSlotAt(i, ToU16(offset + size));
    }
  }
}

std::uint16_t Node::SplitIndex() const {
  const std::uint16_t count = entry_count();
  const std::size_t half = used_bytes() / 2;

  std::size_t running = 0;
  for (std::uint16_t i = 0; i < count; ++i) {
    running += CellSizeAt(i) + kSlotSize;
    if (running >= half) {
      // Keep at least one entry on each side; a split that empties a node
      // would not reduce its occupancy and the insert would loop forever.
      const std::uint16_t index = static_cast<std::uint16_t>(i + 1);
      return std::clamp<std::uint16_t>(index, 1,
                                       static_cast<std::uint16_t>(count - 1));
    }
  }
  return static_cast<std::uint16_t>(count - 1);
}

}  // namespace vectorlite
