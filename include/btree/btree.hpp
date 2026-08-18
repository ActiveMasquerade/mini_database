// include/btree/btree.hpp
//
// The B+Tree (SPEC 7), the engine's sole storage format from day one.
//
// Keys and values are opaque byte strings ordered by CompareKeys, so the tree
// is oblivious to key types: integer, text, and composite keys all work
// because storage/key.hpp encodes them order-preservingly. Leaves hold record
// payloads inline and are linked left to right, so a range scan is one descent
// followed by a walk along the chain (RFC 0002).
//
// The tree does not own its pages; the Pager does. A BTree is a root page id
// plus a reference to the pager, which is what lets the catalog hold many
// trees in one file.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "btree/node.hpp"
#include "common/result.hpp"
#include "common/types.hpp"
#include "pager/buffer_pool.hpp"
#include "pager/pager.hpp"

namespace vectorlite {

// Forward iterator over the leaf chain, in key order. Holds a pin on the
// current leaf, so a cursor left open holds a buffer frame.
class Cursor {
 public:
  Cursor() = default;

  [[nodiscard]] bool valid() const noexcept { return leaf_.valid(); }

  // Preconditions: valid(). The spans point into the pinned leaf — or, for a
  // value that lives in an overflow chain, into a buffer the cursor assembled
  // when it settled here (RFC 0006) — and are invalidated by Next().
  [[nodiscard]] std::span<const std::byte> key() const;
  [[nodiscard]] std::span<const std::byte> value() const;

  // Advances to the next entry, following the leaf chain. Becomes invalid at
  // the end of the tree.
  [[nodiscard]] Status Next();

 private:
  friend class BTree;
  Cursor(Pager* pager, PageGuard leaf, std::uint16_t index)
      : pager_(pager), leaf_(std::move(leaf)), index_(index) {}

  // Skips forward past empty leaves and off the end of the chain.
  [[nodiscard]] Status SettleForward();

  // Reads the current entry's overflow chain, if it has one. Called whenever
  // the cursor arrives at an entry, so that value() cannot fail: assembling
  // lazily would need a way to report a read error from a span-returning
  // accessor, and every caller of value() reads the value anyway.
  [[nodiscard]] Status Materialize();

  Pager* pager_ = nullptr;
  PageGuard leaf_;
  std::uint16_t index_ = 0;
  std::vector<std::byte> overflow_value_;
  bool value_overflowed_ = false;
};

// Structural facts gathered by Validate(), useful in tests and for the
// benchmark suite's tree-shape reporting.
struct TreeStats {
  std::size_t height = 0;  // 1 for a tree that is a single leaf
  std::size_t leaf_count = 0;
  std::size_t internal_count = 0;
  std::size_t entry_count = 0;
};

// A cheap approximation of a tree's size, for the planner's cost model
// (SPEC 5.3). Counting entries exactly means walking every leaf, which is the
// scan the planner is trying to decide whether to do.
struct TreeEstimate {
  std::size_t height = 1;
  std::size_t estimated_entries = 0;
};

class BTree {
 public:
  // Allocates a root leaf and returns the tree rooted at it.
  [[nodiscard]] static Result<BTree> Create(Pager& pager);

  // Attaches to an existing tree. The caller supplies the root recorded in the
  // catalog (or, for the catalog's own tree, in the database header).
  BTree(Pager& pager, PageId root) : pager_(&pager), root_(root) {}

  // Constant for the tree's whole lifetime, splits and collapses included
  // (RFC 0003). That is what makes it safe for the catalog to store a root id
  // once and for a caller to attach a short-lived BTree to it whenever needed.
  [[nodiscard]] PageId root() const noexcept { return root_; }

  // Fails with kDuplicateKey if the key is present.
  [[nodiscard]] Status Insert(std::span<const std::byte> key,
                              std::span<const std::byte> value);

  // Inserts, or replaces the value if the key is present.
  [[nodiscard]] Status Upsert(std::span<const std::byte> key,
                              std::span<const std::byte> value);

  // Returns the value, or nullopt when the key is absent. The value is copied
  // out because the page it lives on is unpinned on return; use a Cursor to
  // read many entries without copying each one.
  [[nodiscard]] Result<std::optional<std::vector<std::byte>>> Get(
      std::span<const std::byte> key);

  [[nodiscard]] Result<bool> Contains(std::span<const std::byte> key);

  // Fails with kKeyNotFound if the key is absent. Implements the full delete
  // algorithm required by SPEC 7: redistribution, merge, and root collapse.
  [[nodiscard]] Status Delete(std::span<const std::byte> key);

  // Cursor at the smallest key, invalid when the tree is empty.
  [[nodiscard]] Result<Cursor> SeekFirst();

  // Cursor at the first key >= `key`.
  [[nodiscard]] Result<Cursor> Seek(std::span<const std::byte> key);

  // Cursor at the largest key, invalid when the tree is empty. Used to derive
  // the next implicit rowid for a table with no declared primary key, which is
  // cheaper and more crash-safe than persisting a counter.
  [[nodiscard]] Result<Cursor> SeekLast();

  // Walks the whole tree checking the invariants of SPEC 7.1 as refined by
  // RFC 0002. Returns kInvariantViolation describing the first failure. This
  // is the oracle the property tests in SPEC 18 run against, and it is public
  // because it is also useful when diagnosing a corrupt database.
  [[nodiscard]] Result<TreeStats> Validate() const;

  // Estimates the entry count from a single root-to-leaf descent, multiplying
  // the fan-out seen at each level by the entries in the leaf it lands on. That
  // costs `height` page reads — three or four for any tree this engine will
  // hold — where an exact count costs one read per leaf.
  //
  // It is an estimate in the honest sense: it assumes the sampled path is
  // representative, which it is when nodes are uniformly filled and is not when
  // they are not. The planner uses it to choose between access paths whose
  // costs differ by orders of magnitude, so being wrong by a factor of two
  // changes nothing.
  [[nodiscard]] Result<TreeEstimate> Estimate() const;

 private:
  // What a child reports back to its parent after an insert.
  struct Split {
    bool happened = false;
    std::vector<std::byte> separator;
    PageId new_page = kInvalidPageId;
    // Where the node was cut. The caller needs it to work out which half a
    // pending child pointer now belongs to.
    std::uint16_t index = 0;
  };

  // Spills `value` to an overflow chain if it is too large to live in a cell,
  // then hands the result to InsertInto (RFC 0006).
  [[nodiscard]] Status InsertOrReplace(std::span<const std::byte> key,
                                       std::span<const std::byte> value,
                                       bool replace_existing);

  // `stored` is what the cell will hold: the value itself, or — when
  // `overflow` — the eight-byte reference to its chain.
  [[nodiscard]] Result<Split> InsertInto(PageId node_id,
                                         std::span<const std::byte> key,
                                         std::span<const std::byte> stored,
                                         bool replace_existing, bool overflow);
  [[nodiscard]] Result<Split> SplitLeaf(PageGuard& guard, Node& node);
  [[nodiscard]] Result<Split> SplitInternal(PageGuard& guard, Node& node);
  [[nodiscard]] Status GrowRoot(const Split& split);

  // Returns whether `node_id` underflows after the delete.
  [[nodiscard]] Result<bool> DeleteFrom(PageId node_id,
                                        std::span<const std::byte> key);
  // Restores the child at `child_index` by merging or redistributing with an
  // adjacent sibling.
  [[nodiscard]] Status RebalanceChild(PageGuard& parent_guard, Node& parent,
                                      std::uint16_t child_index);
  [[nodiscard]] Status MergeChildren(Node& parent, std::uint16_t separator);
  [[nodiscard]] Status RedistributeChildren(Node& parent,
                                            std::uint16_t separator);
  [[nodiscard]] Status CollapseRootIfNeeded();

  // Descends to the leaf that would hold `key`.
  [[nodiscard]] Result<PageGuard> FindLeaf(std::span<const std::byte> key);

  [[nodiscard]] Result<TreeStats> ValidateSubtree(
      PageId node_id, bool is_root, std::span<const std::byte> lower_bound,
      bool has_lower, std::span<const std::byte> upper_bound,
      bool has_upper) const;

  Pager* pager_;
  PageId root_;
};

}  // namespace vectorlite
