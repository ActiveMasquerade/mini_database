#include "btree/btree.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "btree/node.hpp"
#include "btree/overflow.hpp"
#include "common/encoding.hpp"
#include "common/result.hpp"
#include "common/types.hpp"
#include "pager/buffer_pool.hpp"
#include "pager/pager.hpp"
#include "storage/key.hpp"
#include "storage/page.hpp"

namespace vectorlite {
namespace {

std::vector<std::byte> Copy(std::span<const std::byte> bytes) {
  return {bytes.begin(), bytes.end()};
}

// Moves a node's contents onto a different page, leaving the destination's own
// identity — its page id and LSN — alone. Cell offsets are relative to the
// payload and child/next pointers name other pages, so nothing inside a node
// refers to the page it happens to sit on; only the header's identity fields
// must be preserved.
//
// This is what keeps a tree's root page id constant across a root split or a
// root collapse (RFC 0003).
void MoveNodeContents(PageSpan destination, ConstPageSpan source) {
  PageHeader header = DecodeHeader(destination);
  const PageHeader source_header = DecodeHeader(source);
  header.page_type = source_header.page_type;
  header.entry_count = source_header.entry_count;
  header.free_space_offset = source_header.free_space_offset;
  std::memcpy(MutablePayload(destination).data(), Payload(source).data(),
              kPagePayloadSize);
  EncodeHeader(destination, header);
}

std::string Describe(std::span<const std::byte> key) {
  return Key::FromEncoded(key).ToDebugString();
}

// The value an overflow entry stores in its cell: how long the real value is,
// and where its chain starts (RFC 0006).
struct OverflowRef {
  std::uint32_t total_length = 0;
  PageId head = kInvalidPageId;
};

using OverflowRefBytes = std::array<std::byte, kOverflowRefSize>;

OverflowRefBytes EncodeOverflowRef(std::uint32_t total_length, PageId head) {
  OverflowRefBytes bytes{};
  StoreU32LE(bytes, 0, total_length);
  StoreU32LE(bytes, 4, head.value);
  return bytes;
}

OverflowRef DecodeOverflowRef(std::span<const std::byte> value) {
  return {LoadU32LE(value, 0), PageId{LoadU32LE(value, 4)}};
}

// Space a merged pair would occupy in one node. For internal nodes the parent's
// separator descends into the merged node, so it counts too.
std::size_t MergedSize(const NodeView& left, const NodeView& right,
                       std::size_t separator_key_size) {
  std::size_t total = left.used_bytes() + right.used_bytes();
  if (!left.is_leaf()) {
    total += kInternalCellOverhead + separator_key_size + kSlotSize;
  }
  return total;
}

}  // namespace

// --- Cursor -----------------------------------------------------------------

std::span<const std::byte> Cursor::key() const {
  return NodeView(leaf_.data()).KeyAt(index_);
}

std::span<const std::byte> Cursor::value() const {
  if (value_overflowed_) {
    return overflow_value_;
  }
  return NodeView(leaf_.data()).ValueAt(index_);
}

Status Cursor::Materialize() {
  value_overflowed_ = false;
  overflow_value_.clear();
  if (!leaf_.valid()) {
    return Ok();
  }
  const NodeView node(leaf_.data());
  if (index_ >= node.entry_count() || !node.IsOverflowAt(index_)) {
    return Ok();
  }
  const OverflowRef ref = DecodeOverflowRef(node.ValueAt(index_));
  value_overflowed_ = true;
  return ReadOverflowChain(*pager_, ref.head, ref.total_length,
                           overflow_value_);
}

Status Cursor::SettleForward() {
  while (leaf_.valid()) {
    const NodeView node(leaf_.data());
    if (index_ < node.entry_count()) {
      return Materialize();
    }
    const PageId next = node.next_leaf();
    if (!next.IsValid()) {
      leaf_.Unpin();
      value_overflowed_ = false;
      overflow_value_.clear();
      return Ok();
    }
    auto guard = pager_->Fetch(next);
    if (!guard.has_value()) {
      return MakeError(guard.error());
    }
    leaf_ = std::move(*guard);
    index_ = 0;
  }
  return Ok();
}

Status Cursor::Next() {
  if (!leaf_.valid()) {
    return Ok();
  }
  ++index_;
  return SettleForward();
}

// --- Construction -----------------------------------------------------------

Result<BTree> BTree::Create(Pager& pager) {
  auto guard = pager.AllocatePage(PageType::kBTreeLeaf);
  if (!guard.has_value()) {
    return MakeError(guard.error());
  }
  Node::InitLeaf(guard->mutable_data(), guard->page_id());
  return BTree(pager, guard->page_id());
}

// --- Lookup -----------------------------------------------------------------

Result<PageGuard> BTree::FindLeaf(std::span<const std::byte> key) {
  PageId id = root_;
  // One pin at a time: reassigning `guard` releases the parent, so a descent
  // costs a single frame no matter how tall the tree is.
  for (std::size_t depth = 0; depth <= kPageSize; ++depth) {
    auto guard = pager_->Fetch(id);
    if (!guard.has_value()) {
      return MakeError(guard.error());
    }
    const NodeView node(guard->data());
    if (node.is_leaf()) {
      return std::move(*guard);
    }
    const PageId child = node.ChildFor(key);
    if (!child.IsValid()) {
      return MakeError(ErrorCode::kCorruptPage,
                       "internal page " + std::to_string(id.value) +
                           " has an invalid child pointer");
    }
    id = child;
  }
  return MakeError(ErrorCode::kInvariantViolation,
                   "b+tree descent exceeded any plausible depth; the tree "
                   "probably contains a cycle");
}

Result<std::optional<std::vector<std::byte>>> BTree::Get(
    std::span<const std::byte> key) {
  auto guard = FindLeaf(key);
  if (!guard.has_value()) {
    return MakeError(guard.error());
  }
  const NodeView node(guard->data());
  const auto index = node.Find(key);
  if (!index.has_value()) {
    return std::nullopt;
  }
  if (!node.IsOverflowAt(*index)) {
    return Copy(node.ValueAt(*index));
  }

  const OverflowRef ref = DecodeOverflowRef(node.ValueAt(*index));
  std::vector<std::byte> value;
  const Status status =
      ReadOverflowChain(*pager_, ref.head, ref.total_length, value);
  if (!status.has_value()) {
    return MakeError(status.error());
  }
  return value;
}

Result<bool> BTree::Contains(std::span<const std::byte> key) {
  auto guard = FindLeaf(key);
  if (!guard.has_value()) {
    return MakeError(guard.error());
  }
  return NodeView(guard->data()).Find(key).has_value();
}

Result<Cursor> BTree::Seek(std::span<const std::byte> key) {
  auto guard = FindLeaf(key);
  if (!guard.has_value()) {
    return MakeError(guard.error());
  }
  const std::uint16_t index = NodeView(guard->data()).LowerBound(key);
  Cursor cursor(pager_, std::move(*guard), index);
  const Status status = cursor.SettleForward();
  if (!status.has_value()) {
    return MakeError(status.error());
  }
  return cursor;
}

Result<Cursor> BTree::SeekFirst() {
  // The empty key is <= every encoded key, so this lands on the leftmost leaf.
  return Seek(std::span<const std::byte>{});
}

Result<Cursor> BTree::SeekLast() {
  PageId id = root_;
  for (std::size_t depth = 0; depth <= kPageSize; ++depth) {
    auto guard = pager_->Fetch(id);
    if (!guard.has_value()) {
      return MakeError(guard.error());
    }
    const NodeView node(guard->data());
    if (node.is_leaf()) {
      // Only an empty tree has an empty leaf: every non-root node holds at
      // least one entry (RFC 0002), so there is no backward walk to do here.
      if (node.entry_count() == 0) {
        return Cursor();
      }
      const auto last = static_cast<std::uint16_t>(node.entry_count() - 1);
      Cursor cursor(pager_, std::move(*guard), last);
      // Not SettleForward: the cursor is already on a valid entry, and
      // settling forward from the last one would run off the end.
      const Status status = cursor.Materialize();
      if (!status.has_value()) {
        return MakeError(status.error());
      }
      return cursor;
    }
    // The rightmost child holds every key at or above the last separator, so
    // the largest key in the subtree is always down that edge.
    const PageId child = node.rightmost_child();
    if (!child.IsValid()) {
      return MakeError(ErrorCode::kCorruptPage, "internal page " +
                                                    std::to_string(id.value) +
                                                    " has no rightmost child");
    }
    id = child;
  }
  return MakeError(ErrorCode::kInvariantViolation,
                   "b+tree descent exceeded any plausible depth; the tree "
                   "probably contains a cycle");
}

// --- Insert -----------------------------------------------------------------

Status BTree::Insert(std::span<const std::byte> key,
                     std::span<const std::byte> value) {
  return InsertOrReplace(key, value, /*replace_existing=*/false);
}

Status BTree::Upsert(std::span<const std::byte> key,
                     std::span<const std::byte> value) {
  return InsertOrReplace(key, value, /*replace_existing=*/true);
}

Status BTree::InsertOrReplace(std::span<const std::byte> key,
                              std::span<const std::byte> value,
                              bool replace_existing) {
  if (value.size() > std::numeric_limits<std::uint32_t>::max()) {
    return MakeError(ErrorCode::kOutOfRange,
                     "value of " + std::to_string(value.size()) +
                         " bytes exceeds the maximum storable length");
  }

  // The chain is written before the tree is touched, so a failure here leaves
  // the tree exactly as it was.
  const bool overflow = value.size() > kMaxLeafPayload;
  OverflowRefBytes reference{};
  std::span<const std::byte> stored = value;
  PageId head = kInvalidPageId;
  if (overflow) {
    auto written = WriteOverflowChain(*pager_, value);
    if (!written.has_value()) {
      return MakeError(written.error());
    }
    head = *written;
    reference =
        EncodeOverflowRef(static_cast<std::uint32_t>(value.size()), head);
    stored = reference;
  }

  auto split = InsertInto(root_, key, stored, replace_existing, overflow);
  if (!split.has_value()) {
    if (overflow) {
      // A duplicate key, a bad key length, or an allocation failure: the
      // entry never reached a leaf, so its chain is unreachable and would
      // otherwise leak the pages it holds.
      (void)FreeOverflowChain(*pager_, head);
    }
    return MakeError(split.error());
  }
  if (split->happened) {
    return GrowRoot(*split);
  }
  return Ok();
}

Result<BTree::Split> BTree::SplitLeaf(PageGuard& guard, Node& node) {
  auto new_guard = pager_->AllocatePage(PageType::kBTreeLeaf);
  if (!new_guard.has_value()) {
    return MakeError(new_guard.error());
  }
  Node::InitLeaf(new_guard->mutable_data(), new_guard->page_id());
  Node right(new_guard->mutable_data());

  const std::uint16_t split_at = node.SplitIndex();
  const std::uint16_t count = node.entry_count();
  for (std::uint16_t i = split_at; i < count; ++i) {
    // Cells move whole, overflow reference and all: a chain belongs to its
    // entry, not to the node the entry currently sits in (RFC 0006).
    const Status status = right.AppendLeafCell(node.KeyAt(i), node.ValueAt(i),
                                               node.IsOverflowAt(i));
    if (!status.has_value()) {
      return MakeError(status.error());
    }
  }
  // Reverse order so each removal only shifts cells that are already gone.
  for (std::uint16_t i = count; i > split_at; --i) {
    node.RemoveCell(static_cast<std::uint16_t>(i - 1));
  }

  // Splice the new leaf into the chain (SPEC 7.1: the chain must stay
  // complete and ascending).
  right.set_next_leaf(node.next_leaf());
  node.set_next_leaf(new_guard->page_id());

  Split split;
  split.happened = true;
  // Copy up: the leaf keeps its first key, and the parent gets a copy as the
  // separator. Leaves hold every key, so nothing may be moved out of them.
  split.separator = Copy(right.KeyAt(0));
  split.new_page = new_guard->page_id();
  split.index = split_at;
  (void)guard;
  return split;
}

Result<BTree::Split> BTree::SplitInternal(PageGuard& guard, Node& node) {
  auto new_guard = pager_->AllocatePage(PageType::kBTreeInternal);
  if (!new_guard.has_value()) {
    return MakeError(new_guard.error());
  }
  Node::InitInternal(new_guard->mutable_data(), new_guard->page_id());
  Node right(new_guard->mutable_data());

  const std::uint16_t split_at = node.SplitIndex();
  const std::uint16_t count = node.entry_count();

  Split split;
  split.happened = true;
  // Push up, not copy up: the separator key leaves this node entirely, because
  // an internal key is only a routing boundary and is not itself data.
  split.separator = Copy(node.KeyAt(split_at));
  split.new_page = new_guard->page_id();
  split.index = split_at;

  for (std::uint16_t i = static_cast<std::uint16_t>(split_at + 1); i < count;
       ++i) {
    const Status status =
        right.AppendInternalCell(node.KeyAt(i), node.ChildAt(i));
    if (!status.has_value()) {
      return MakeError(status.error());
    }
  }
  right.set_rightmost_child(node.rightmost_child());

  // The promoted key's own child becomes this node's rightmost.
  const PageId promoted_child = node.ChildAt(split_at);
  for (std::uint16_t i = count; i > split_at; --i) {
    node.RemoveCell(static_cast<std::uint16_t>(i - 1));
  }
  node.set_rightmost_child(promoted_child);

  (void)guard;
  return split;
}

namespace {

// Installs the separator produced by a child split. `child_index` is the index
// the split child occupies in `parent`; after the insert the entry that used
// to sit there points at the new right-hand page.
Status ApplySeparator(Node& parent, std::uint16_t child_index,
                      std::span<const std::byte> separator, PageId left_child,
                      PageId right_child) {
  const std::uint16_t count = parent.entry_count();
  const Status status =
      parent.InsertInternalCell(child_index, separator, left_child);
  if (!status.has_value()) {
    return status;
  }
  if (child_index == count) {
    parent.set_rightmost_child(right_child);
  } else {
    parent.SetChildAt(static_cast<std::uint16_t>(child_index + 1), right_child);
  }
  return Ok();
}

}  // namespace

Result<BTree::Split> BTree::InsertInto(PageId node_id,
                                       std::span<const std::byte> key,
                                       std::span<const std::byte> stored,
                                       bool replace_existing, bool overflow) {
  if (key.size() > kMaxKeySize) {
    return MakeError(ErrorCode::kOutOfRange,
                     "key of " + std::to_string(key.size()) +
                         " bytes exceeds the maximum of " +
                         std::to_string(kMaxKeySize) + " (see RFC 0002)");
  }

  auto guard = pager_->Fetch(node_id);
  if (!guard.has_value()) {
    return MakeError(guard.error());
  }

  if (!NodeView(guard->data()).is_leaf()) {
    std::uint16_t child_index = 0;
    PageId child_id{};
    {
      const NodeView view(guard->data());
      child_index = view.ChildIndexFor(key);
      child_id = view.ChildAtIndex(child_index);
    }

    auto child_split =
        InsertInto(child_id, key, stored, replace_existing, overflow);
    if (!child_split.has_value()) {
      return MakeError(child_split.error());
    }
    if (!child_split->happened) {
      return Split{};
    }

    // Only now is this node modified, so a descent that changes nothing does
    // not dirty every page on the path.
    Node node(guard->mutable_data());
    const std::size_t needed =
        kInternalCellOverhead + child_split->separator.size();
    if (node.HasRoomFor(needed)) {
      const Status status =
          ApplySeparator(node, child_index, child_split->separator, child_id,
                         child_split->new_page);
      if (!status.has_value()) {
        return MakeError(status.error());
      }
      return Split{};
    }

    // No room for the separator: split this node first, then apply the
    // separator to whichever half now owns the child's position. Children
    // 0..s stay left (s becoming the left node's rightmost); children s+1..n
    // move right, renumbered from zero.
    auto split = SplitInternal(*guard, node);
    if (!split.has_value()) {
      return MakeError(split.error());
    }
    if (child_index <= split->index) {
      const Status status =
          ApplySeparator(node, child_index, child_split->separator, child_id,
                         child_split->new_page);
      if (!status.has_value()) {
        return MakeError(status.error());
      }
    } else {
      auto right_guard = pager_->Fetch(split->new_page);
      if (!right_guard.has_value()) {
        return MakeError(right_guard.error());
      }
      Node right(right_guard->mutable_data());
      const Status status = ApplySeparator(
          right, static_cast<std::uint16_t>(child_index - split->index - 1),
          child_split->separator, child_id, child_split->new_page);
      if (!status.has_value()) {
        return MakeError(status.error());
      }
    }
    return split;
  }

  // Leaf.
  Node node(guard->mutable_data());
  if (const auto existing = node.Find(key); existing.has_value()) {
    if (!replace_existing) {
      return MakeError(ErrorCode::kDuplicateKey,
                       "key " + Describe(key) + " already exists");
    }
    // The replaced value's chain, if it had one, is now unreachable. Free it
    // before the cell that names it goes.
    if (node.IsOverflowAt(*existing)) {
      const OverflowRef old = DecodeOverflowRef(node.ValueAt(*existing));
      const Status freed = FreeOverflowChain(*pager_, old.head);
      if (!freed.has_value()) {
        return MakeError(freed.error());
      }
    }
    const Status replaced = node.ReplaceValueAt(*existing, stored, overflow);
    if (replaced.has_value()) {
      return Split{};
    }
    if (replaced.error().code() != ErrorCode::kNoSpaceLeft) {
      return MakeError(replaced.error());
    }
    // The larger value does not fit in place. Drop the old entry and fall
    // through to the ordinary insert path, which can split.
    node.RemoveCell(*existing);
  }

  const Status inserted =
      node.InsertLeafCell(node.LowerBound(key), key, stored, overflow);
  if (inserted.has_value()) {
    return Split{};
  }
  if (inserted.error().code() != ErrorCode::kNoSpaceLeft) {
    return MakeError(inserted.error());
  }

  auto split = SplitLeaf(*guard, node);
  if (!split.has_value()) {
    return MakeError(split.error());
  }

  // kMaxCellSize is a quarter of a node, which is what guarantees the entry
  // fits in whichever half it belongs to (RFC 0002).
  if (CompareKeys(key, split->separator) < 0) {
    const Status status =
        node.InsertLeafCell(node.LowerBound(key), key, stored, overflow);
    if (!status.has_value()) {
      return MakeError(status.error());
    }
  } else {
    auto right_guard = pager_->Fetch(split->new_page);
    if (!right_guard.has_value()) {
      return MakeError(right_guard.error());
    }
    Node right(right_guard->mutable_data());
    const Status status =
        right.InsertLeafCell(right.LowerBound(key), key, stored, overflow);
    if (!status.has_value()) {
      return MakeError(status.error());
    }
  }
  return split;
}

// The tree grows by one level. The obvious implementation allocates a new page
// for the new root, but then root() changes and every holder of the old id —
// the catalog, the database header — is silently stale. Instead the old root's
// contents move to a freshly allocated page and the root page itself is rebuilt
// as the new internal node, so the root page id never changes (RFC 0003).
Status BTree::GrowRoot(const Split& split) {
  auto root_guard = pager_->Fetch(root_);
  if (!root_guard.has_value()) {
    return MakeError(root_guard.error());
  }
  const PageType root_type = NodeView(root_guard->data()).page_type();

  auto left_guard = pager_->AllocatePage(root_type);
  if (!left_guard.has_value()) {
    return MakeError(left_guard.error());
  }
  // The splitting node kept the left half, so that is what moves down.
  MoveNodeContents(left_guard->mutable_data(), root_guard->data());
  const PageId left = left_guard->page_id();
  left_guard->Unpin();

  Node::InitInternal(root_guard->mutable_data(), root_);
  Node node(root_guard->mutable_data());
  const Status status = node.AppendInternalCell(split.separator, left);
  if (!status.has_value()) {
    return status;
  }
  node.set_rightmost_child(split.new_page);
  return Ok();
}

// --- Delete -----------------------------------------------------------------

Status BTree::Delete(std::span<const std::byte> key) {
  auto underflow = DeleteFrom(root_, key);
  if (!underflow.has_value()) {
    return MakeError(underflow.error());
  }
  return CollapseRootIfNeeded();
}

Result<bool> BTree::DeleteFrom(PageId node_id, std::span<const std::byte> key) {
  auto guard = pager_->Fetch(node_id);
  if (!guard.has_value()) {
    return MakeError(guard.error());
  }

  if (NodeView(guard->data()).is_leaf()) {
    Node node(guard->mutable_data());
    const auto index = node.Find(key);
    if (!index.has_value()) {
      return MakeError(ErrorCode::kKeyNotFound,
                       "key " + Describe(key) + " is not in the tree");
    }
    // The entry owns its chain, so removing the entry returns those pages
    // (RFC 0006). Freeing first keeps the cell that names the chain readable
    // until the free succeeds.
    if (node.IsOverflowAt(*index)) {
      const OverflowRef ref = DecodeOverflowRef(node.ValueAt(*index));
      const Status freed = FreeOverflowChain(*pager_, ref.head);
      if (!freed.has_value()) {
        return MakeError(freed.error());
      }
    }
    node.RemoveCell(*index);
    return node.IsUnderflowing();
  }

  std::uint16_t child_index = 0;
  PageId child_id{};
  {
    const NodeView view(guard->data());
    child_index = view.ChildIndexFor(key);
    child_id = view.ChildAtIndex(child_index);
  }

  auto child_underflow = DeleteFrom(child_id, key);
  if (!child_underflow.has_value()) {
    return MakeError(child_underflow.error());
  }

  if (*child_underflow) {
    Node node(guard->mutable_data());
    const Status status = RebalanceChild(*guard, node, child_index);
    if (!status.has_value()) {
      return MakeError(status.error());
    }
  }
  return NodeView(guard->data()).IsUnderflowing();
}

Status BTree::RebalanceChild(PageGuard& parent_guard, Node& parent,
                             std::uint16_t child_index) {
  (void)parent_guard;
  if (parent.entry_count() == 0) {
    // A childless root; CollapseRootIfNeeded deals with it.
    return Ok();
  }

  // Work on the pair (child_index-1, child_index) when there is a left
  // sibling, otherwise (0, 1). `separator` indexes the parent cell between
  // them.
  const std::uint16_t separator =
      child_index > 0 ? static_cast<std::uint16_t>(child_index - 1) : 0;

  auto left_guard = pager_->Fetch(parent.ChildAtIndex(separator));
  if (!left_guard.has_value()) {
    return MakeError(left_guard.error());
  }
  auto right_guard = pager_->Fetch(
      parent.ChildAtIndex(static_cast<std::uint16_t>(separator + 1)));
  if (!right_guard.has_value()) {
    return MakeError(right_guard.error());
  }

  const bool fits =
      MergedSize(NodeView(left_guard->data()), NodeView(right_guard->data()),
                 parent.KeyAt(separator).size()) <= kNodeUsableSize;

  left_guard->Unpin();
  right_guard->Unpin();

  return fits ? MergeChildren(parent, separator)
              : RedistributeChildren(parent, separator);
}

Status BTree::MergeChildren(Node& parent, std::uint16_t separator) {
  const PageId left_id = parent.ChildAtIndex(separator);
  const PageId right_id =
      parent.ChildAtIndex(static_cast<std::uint16_t>(separator + 1));

  {
    auto left_guard = pager_->Fetch(left_id);
    if (!left_guard.has_value()) {
      return MakeError(left_guard.error());
    }
    auto right_guard = pager_->Fetch(right_id);
    if (!right_guard.has_value()) {
      return MakeError(right_guard.error());
    }

    Node left(left_guard->mutable_data());
    const NodeView right(right_guard->data());

    if (left.is_leaf()) {
      for (std::uint16_t i = 0; i < right.entry_count(); ++i) {
        const Status status = left.AppendLeafCell(
            right.KeyAt(i), right.ValueAt(i), right.IsOverflowAt(i));
        if (!status.has_value()) {
          return status;
        }
      }
      // Keep the chain intact by inheriting the right leaf's successor.
      left.set_next_leaf(right.next_leaf());
    } else {
      // The parent's separator descends: it is exactly the boundary between
      // the left node's rightmost child and the right node's first child.
      const std::vector<std::byte> descending = Copy(parent.KeyAt(separator));
      Status status =
          left.AppendInternalCell(descending, left.rightmost_child());
      if (!status.has_value()) {
        return status;
      }
      for (std::uint16_t i = 0; i < right.entry_count(); ++i) {
        status = left.AppendInternalCell(right.KeyAt(i), right.ChildAt(i));
        if (!status.has_value()) {
          return status;
        }
      }
      left.set_rightmost_child(right.rightmost_child());
    }
  }

  // The merged node now covers the range both children covered, so it takes
  // the right-hand slot before the separator cell is dropped.
  if (separator + 1 == parent.entry_count()) {
    parent.set_rightmost_child(left_id);
  } else {
    parent.SetChildAt(static_cast<std::uint16_t>(separator + 1), left_id);
  }
  parent.RemoveCell(separator);

  return pager_->FreePage(right_id);
}

Status BTree::RedistributeChildren(Node& parent, std::uint16_t separator) {
  auto left_guard = pager_->Fetch(parent.ChildAtIndex(separator));
  if (!left_guard.has_value()) {
    return MakeError(left_guard.error());
  }
  auto right_guard = pager_->Fetch(
      parent.ChildAtIndex(static_cast<std::uint16_t>(separator + 1)));
  if (!right_guard.has_value()) {
    return MakeError(right_guard.error());
  }

  Node left(left_guard->mutable_data());
  Node right(right_guard->mutable_data());
  const std::vector<std::byte> old_separator = Copy(parent.KeyAt(separator));
  std::vector<std::byte> new_separator;

  if (left.is_leaf()) {
    // Move entries across the boundary until neither side is the larger by
    // more than one entry. The pair could not be merged, so their combined
    // contents exceed one node and both halves end up substantial.
    while (left.used_bytes() > right.used_bytes() && left.entry_count() > 1) {
      const std::uint16_t last =
          static_cast<std::uint16_t>(left.entry_count() - 1);
      if (!right.HasRoomFor(left.CellSizeAt(last))) {
        break;
      }
      const Status status = right.InsertLeafCell(
          0, left.KeyAt(last), left.ValueAt(last), left.IsOverflowAt(last));
      if (!status.has_value()) {
        return status;
      }
      left.RemoveCell(last);
    }
    while (right.used_bytes() > left.used_bytes() && right.entry_count() > 1) {
      if (!left.HasRoomFor(right.CellSizeAt(0))) {
        break;
      }
      const Status status = left.AppendLeafCell(
          right.KeyAt(0), right.ValueAt(0), right.IsOverflowAt(0));
      if (!status.has_value()) {
        return status;
      }
      right.RemoveCell(0);
    }
    new_separator = Copy(right.KeyAt(0));
  } else {
    // Internal redistribution rotates through the parent: the parent's
    // separator descends into one child and a key from the other rises to
    // replace it.
    if (left.used_bytes() > right.used_bytes() && left.entry_count() >= 1) {
      const std::uint16_t last =
          static_cast<std::uint16_t>(left.entry_count() - 1);
      const Status status =
          right.InsertInternalCell(0, old_separator, left.rightmost_child());
      if (!status.has_value()) {
        return status;
      }
      new_separator = Copy(left.KeyAt(last));
      left.set_rightmost_child(left.ChildAt(last));
      left.RemoveCell(last);
    } else if (right.entry_count() >= 1) {
      const Status status =
          left.AppendInternalCell(old_separator, left.rightmost_child());
      if (!status.has_value()) {
        return status;
      }
      new_separator = Copy(right.KeyAt(0));
      left.set_rightmost_child(right.ChildAt(0));
      right.RemoveCell(0);
    } else {
      return MakeError(ErrorCode::kInvariantViolation,
                       "neither sibling can donate a child during rebalance");
    }
  }

  const PageId left_id = left_guard->page_id();
  left_guard->Unpin();
  right_guard->Unpin();

  // Replacing the separator can need more room than the old one occupied.
  // Check before removing, so a failure leaves the tree untouched rather than
  // separator-less and unsearchable.
  const std::size_t needed = kInternalCellOverhead + new_separator.size();
  const std::size_t available =
      parent.free_bytes() + parent.CellSizeAt(separator) + kSlotSize;
  if (needed + kSlotSize > available) {
    return MakeError(ErrorCode::kNoSpaceLeft,
                     "parent cannot hold the new separator after "
                     "redistribution");
  }
  parent.RemoveCell(separator);
  return parent.InsertInternalCell(separator, new_separator, left_id);
}

Status BTree::CollapseRootIfNeeded() {
  // Loops because a collapse can in principle expose another empty internal
  // root; one pass is enough for the merges this tree performs, but the loop
  // costs nothing and removes the need to reason about that.
  for (std::size_t level = 0; level <= kPageSize; ++level) {
    auto guard = pager_->Fetch(root_);
    if (!guard.has_value()) {
      return MakeError(guard.error());
    }
    const NodeView node(guard->data());
    if (node.is_leaf() || node.entry_count() > 0) {
      return Ok();
    }

    // An internal root with no keys has exactly one child. That child's
    // contents move up into the root page rather than the child becoming the
    // root, so the root page id survives the collapse (RFC 0003).
    const PageId only_child = node.rightmost_child();
    if (!only_child.IsValid()) {
      return MakeError(ErrorCode::kInvariantViolation,
                       "empty internal root has no child");
    }

    auto child_guard = pager_->Fetch(only_child);
    if (!child_guard.has_value()) {
      return MakeError(child_guard.error());
    }
    // A collapsing root has one child, so if that child is a leaf it is the
    // tree's only leaf and no other leaf's next pointer names it. Moving it
    // therefore cannot break the leaf chain.
    MoveNodeContents(guard->mutable_data(), child_guard->data());
    child_guard->Unpin();

    if (const Status status = pager_->FreePage(only_child);
        !status.has_value()) {
      return status;
    }
  }
  return MakeError(ErrorCode::kInvariantViolation,
                   "root collapse did not terminate; the tree probably "
                   "contains a cycle");
}

// --- Validation -------------------------------------------------------------

Result<TreeStats> BTree::ValidateSubtree(PageId node_id, bool is_root,
                                         std::span<const std::byte> lower_bound,
                                         bool has_lower,
                                         std::span<const std::byte> upper_bound,
                                         bool has_upper) const {
  auto guard = pager_->Fetch(node_id);
  if (!guard.has_value()) {
    return MakeError(guard.error());
  }
  const NodeView node(guard->data());
  const std::uint16_t count = node.entry_count();

  if (!is_root && count == 0) {
    return MakeError(ErrorCode::kInvariantViolation,
                     "page " + std::to_string(node_id.value) +
                         " is a non-root node with no entries");
  }

  // Keys inside a node must be strictly ascending, and every one of them must
  // lie in the range this subtree's ancestors claim for it. A bad separator
  // shows up here rather than as a mysteriously missing key later.
  for (std::uint16_t i = 0; i < count; ++i) {
    const std::span<const std::byte> key = node.KeyAt(i);
    if (i > 0 &&
        CompareKeys(node.KeyAt(static_cast<std::uint16_t>(i - 1)), key) >= 0) {
      return MakeError(ErrorCode::kInvariantViolation,
                       "page " + std::to_string(node_id.value) +
                           ": keys out of order at index " + std::to_string(i));
    }
    if (has_lower && CompareKeys(key, lower_bound) < 0) {
      return MakeError(ErrorCode::kInvariantViolation,
                       "page " + std::to_string(node_id.value) + ": key " +
                           Describe(key) +
                           " is below this subtree's lower "
                           "bound " +
                           Describe(lower_bound));
    }
    if (has_upper && CompareKeys(key, upper_bound) >= 0) {
      return MakeError(ErrorCode::kInvariantViolation,
                       "page " + std::to_string(node_id.value) + ": key " +
                           Describe(key) +
                           " is at or above this subtree's "
                           "upper bound " +
                           Describe(upper_bound));
    }
  }

  TreeStats stats;
  if (node.is_leaf()) {
    // RFC 0006: an overflow entry's chain must be intact and hold exactly what
    // the cell claims. A dangling or truncated chain is otherwise invisible
    // until someone reads that one row.
    for (std::uint16_t i = 0; i < count; ++i) {
      if (!node.IsOverflowAt(i)) {
        continue;
      }
      const OverflowRef ref = DecodeOverflowRef(node.ValueAt(i));
      auto measured = MeasureOverflowChain(*pager_, ref.head);
      if (!measured.has_value()) {
        return MakeError(
            ErrorCode::kInvariantViolation,
            "page " + std::to_string(node_id.value) + ": key " +
                Describe(node.KeyAt(i)) +
                " has a broken overflow chain: " + measured.error().message());
      }
      if (*measured != ref.total_length) {
        return MakeError(ErrorCode::kInvariantViolation,
                         "page " + std::to_string(node_id.value) + ": key " +
                             Describe(node.KeyAt(i)) + " claims " +
                             std::to_string(ref.total_length) +
                             " overflow bytes but its chain holds " +
                             std::to_string(*measured));
      }
    }

    stats.height = 1;
    stats.leaf_count = 1;
    stats.entry_count = count;
    return stats;
  }

  stats.internal_count = 1;
  std::optional<std::size_t> child_height;

  for (std::uint16_t i = 0; i <= count; ++i) {
    const PageId child = node.ChildAtIndex(i);
    if (!child.IsValid()) {
      return MakeError(ErrorCode::kInvariantViolation,
                       "page " + std::to_string(node_id.value) +
                           ": invalid child pointer at index " +
                           std::to_string(i));
    }

    // Child i covers [key[i-1], key[i]), intersected with this node's own
    // range.
    const bool child_has_lower = i > 0 || has_lower;
    const bool child_has_upper = i < count || has_upper;
    const std::span<const std::byte> child_lower =
        i > 0 ? node.KeyAt(static_cast<std::uint16_t>(i - 1)) : lower_bound;
    const std::span<const std::byte> child_upper =
        i < count ? node.KeyAt(i) : upper_bound;

    auto child_stats =
        ValidateSubtree(child, /*is_root=*/false, child_lower, child_has_lower,
                        child_upper, child_has_upper);
    if (!child_stats.has_value()) {
      return MakeError(child_stats.error());
    }

    // SPEC 7.1: every leaf at the same depth.
    if (!child_height.has_value()) {
      child_height = child_stats->height;
    } else if (*child_height != child_stats->height) {
      return MakeError(ErrorCode::kInvariantViolation,
                       "page " + std::to_string(node_id.value) +
                           ": child heights differ (" +
                           std::to_string(*child_height) + " vs " +
                           std::to_string(child_stats->height) + ")");
    }

    stats.leaf_count += child_stats->leaf_count;
    stats.internal_count += child_stats->internal_count;
    stats.entry_count += child_stats->entry_count;
  }

  stats.height = child_height.value_or(0) + 1;
  return stats;
}

Result<TreeEstimate> BTree::Estimate() const {
  TreeEstimate estimate;
  std::size_t fanout_product = 1;
  PageId id = root_;

  for (std::size_t depth = 0; depth <= kPageSize; ++depth) {
    auto guard = pager_->Fetch(id);
    if (!guard.has_value()) {
      return MakeError(guard.error());
    }
    const NodeView node(guard->data());
    if (node.is_leaf()) {
      estimate.height = depth + 1;
      estimate.estimated_entries = fanout_product * node.entry_count();
      return estimate;
    }

    // An internal node with n keys has n+1 children.
    const std::size_t children =
        static_cast<std::size_t>(node.entry_count()) + 1;
    fanout_product *= children;
    // Descend the middle child rather than the leftmost: the leftmost is the
    // one an ascending insert pattern leaves half-empty, so sampling it would
    // systematically underestimate exactly the tree shape this engine produces
    // most often.
    id = node.ChildAtIndex(static_cast<std::uint16_t>(node.entry_count() / 2));
    if (!id.IsValid()) {
      return MakeError(ErrorCode::kCorruptPage,
                       "internal page has an invalid child pointer");
    }
  }
  return MakeError(ErrorCode::kInvariantViolation,
                   "b+tree descent exceeded any plausible depth; the tree "
                   "probably contains a cycle");
}

Result<TreeStats> BTree::Validate() const {
  auto stats = ValidateSubtree(root_, /*is_root=*/true, {}, false, {}, false);
  if (!stats.has_value()) {
    return MakeError(stats.error());
  }

  // SPEC 7.1: the leaf chain is complete and strictly ascending across the
  // whole tree. Walking it independently of the descent above is the point —
  // a tree can be perfectly ordered top-down and still have a broken chain,
  // which would silently truncate every range scan.
  PageId leaf_id = root_;
  for (std::size_t depth = 0; depth <= stats->height; ++depth) {
    auto guard = pager_->Fetch(leaf_id);
    if (!guard.has_value()) {
      return MakeError(guard.error());
    }
    const NodeView node(guard->data());
    if (node.is_leaf()) {
      break;
    }
    leaf_id = node.ChildAtIndex(0);
  }

  std::size_t chain_entries = 0;
  std::size_t chain_leaves = 0;
  std::vector<std::byte> previous;
  bool have_previous = false;

  while (leaf_id.IsValid()) {
    auto guard = pager_->Fetch(leaf_id);
    if (!guard.has_value()) {
      return MakeError(guard.error());
    }
    const NodeView node(guard->data());
    if (!node.is_leaf()) {
      return MakeError(ErrorCode::kInvariantViolation,
                       "page " + std::to_string(leaf_id.value) +
                           " is in the leaf chain but is not a leaf");
    }
    ++chain_leaves;
    if (chain_leaves > stats->leaf_count) {
      return MakeError(ErrorCode::kInvariantViolation,
                       "the leaf chain contains a cycle");
    }

    for (std::uint16_t i = 0; i < node.entry_count(); ++i) {
      const std::span<const std::byte> key = node.KeyAt(i);
      if (have_previous && CompareKeys(previous, key) >= 0) {
        return MakeError(
            ErrorCode::kInvariantViolation,
            "leaf chain is not strictly ascending at key " + Describe(key));
      }
      previous = Copy(key);
      have_previous = true;
      ++chain_entries;
    }
    leaf_id = node.next_leaf();
  }

  if (chain_leaves != stats->leaf_count) {
    return MakeError(ErrorCode::kInvariantViolation,
                     "the leaf chain visits " + std::to_string(chain_leaves) +
                         " leaves but the tree holds " +
                         std::to_string(stats->leaf_count));
  }
  if (chain_entries != stats->entry_count) {
    return MakeError(ErrorCode::kInvariantViolation,
                     "the leaf chain yields " + std::to_string(chain_entries) +
                         " entries but the tree holds " +
                         std::to_string(stats->entry_count));
  }
  return stats;
}

}  // namespace vectorlite
