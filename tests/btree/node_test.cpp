#include "btree/node.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "common/error.hpp"
#include "common/types.hpp"
#include "storage/key.hpp"
#include "storage/page.hpp"

namespace vectorlite {
namespace {

using PageBuffer = std::array<std::byte, kPageSize>;

std::vector<std::byte> Bytes(std::string_view text) {
  std::vector<std::byte> out;
  out.reserve(text.size());
  for (const char c : text) {
    out.push_back(static_cast<std::byte>(c));
  }
  return out;
}

std::string ToString(std::span<const std::byte> bytes) {
  std::string out;
  out.reserve(bytes.size());
  for (const std::byte b : bytes) {
    out.push_back(static_cast<char>(b));
  }
  return out;
}

class LeafNodeTest : public ::testing::Test {
 protected:
  void SetUp() override { Node::InitLeaf(PageSpan(buffer_), PageId{1}); }
  [[nodiscard]] Node node() { return Node(PageSpan(buffer_)); }

  PageBuffer buffer_{};
};

class InternalNodeTest : public ::testing::Test {
 protected:
  void SetUp() override { Node::InitInternal(PageSpan(buffer_), PageId{2}); }
  [[nodiscard]] Node node() { return Node(PageSpan(buffer_)); }

  PageBuffer buffer_{};
};

// --- Initialization --------------------------------------------------------

TEST_F(LeafNodeTest, StartsEmptyAndTyped) {
  Node n = node();
  EXPECT_TRUE(n.is_leaf());
  EXPECT_EQ(n.page_type(), PageType::kBTreeLeaf);
  EXPECT_EQ(n.page_id(), PageId{1});
  EXPECT_EQ(n.entry_count(), 0);
  EXPECT_EQ(n.used_bytes(), 0U);
  EXPECT_EQ(n.free_bytes(), kNodeUsableSize);
  EXPECT_EQ(n.next_leaf(), kInvalidPageId);
}

TEST_F(InternalNodeTest, StartsEmptyAndTyped) {
  Node n = node();
  EXPECT_FALSE(n.is_leaf());
  EXPECT_EQ(n.page_type(), PageType::kBTreeInternal);
  EXPECT_EQ(n.entry_count(), 0);
  EXPECT_EQ(n.rightmost_child(), kInvalidPageId);
}

TEST_F(LeafNodeTest, EmptyNodeUnderflows) {
  EXPECT_TRUE(node().IsUnderflowing());
}

// --- Cell round-trip -------------------------------------------------------

TEST_F(LeafNodeTest, RoundTripsKeysAndValues) {
  Node n = node();
  ASSERT_TRUE(n.AppendLeafCell(Bytes("alpha"), Bytes("one")).has_value());
  ASSERT_TRUE(n.AppendLeafCell(Bytes("beta"), Bytes("two")).has_value());

  ASSERT_EQ(n.entry_count(), 2);
  EXPECT_EQ(ToString(n.KeyAt(0)), "alpha");
  EXPECT_EQ(ToString(n.ValueAt(0)), "one");
  EXPECT_EQ(ToString(n.KeyAt(1)), "beta");
  EXPECT_EQ(ToString(n.ValueAt(1)), "two");
}

TEST_F(LeafNodeTest, AcceptsEmptyValues) {
  Node n = node();
  ASSERT_TRUE(n.AppendLeafCell(Bytes("k"), {}).has_value());
  EXPECT_EQ(n.ValueAt(0).size(), 0U);
  EXPECT_EQ(ToString(n.KeyAt(0)), "k");
}

TEST_F(LeafNodeTest, InsertsAtAnIndexAndShiftsLaterSlots) {
  Node n = node();
  ASSERT_TRUE(n.AppendLeafCell(Bytes("a"), Bytes("1")).has_value());
  ASSERT_TRUE(n.AppendLeafCell(Bytes("c"), Bytes("3")).has_value());
  ASSERT_TRUE(n.InsertLeafCell(1, Bytes("b"), Bytes("2")).has_value());

  ASSERT_EQ(n.entry_count(), 3);
  EXPECT_EQ(ToString(n.KeyAt(0)), "a");
  EXPECT_EQ(ToString(n.KeyAt(1)), "b");
  EXPECT_EQ(ToString(n.KeyAt(2)), "c");
  EXPECT_EQ(ToString(n.ValueAt(1)), "2");
}

TEST_F(InternalNodeTest, RoundTripsKeysAndChildren) {
  Node n = node();
  ASSERT_TRUE(n.AppendInternalCell(Bytes("m"), PageId{10}).has_value());
  ASSERT_TRUE(n.AppendInternalCell(Bytes("t"), PageId{11}).has_value());
  n.set_rightmost_child(PageId{12});

  EXPECT_EQ(n.ChildAt(0), PageId{10});
  EXPECT_EQ(n.ChildAt(1), PageId{11});
  EXPECT_EQ(n.rightmost_child(), PageId{12});
  EXPECT_EQ(n.ChildAtIndex(2), PageId{12});
}

// --- Removal ---------------------------------------------------------------

// RemoveCell closes the hole by shifting cells and rewriting the slots that
// pointed past it. Getting that wrong corrupts neighbours rather than the
// removed entry, so every survivor is checked.
TEST_F(LeafNodeTest, RemovingFromTheMiddleLeavesNeighboursIntact) {
  Node n = node();
  ASSERT_TRUE(n.AppendLeafCell(Bytes("aaa"), Bytes("111")).has_value());
  ASSERT_TRUE(n.AppendLeafCell(Bytes("bbbbbb"), Bytes("22")).has_value());
  ASSERT_TRUE(n.AppendLeafCell(Bytes("cc"), Bytes("3333333")).has_value());

  n.RemoveCell(1);

  ASSERT_EQ(n.entry_count(), 2);
  EXPECT_EQ(ToString(n.KeyAt(0)), "aaa");
  EXPECT_EQ(ToString(n.ValueAt(0)), "111");
  EXPECT_EQ(ToString(n.KeyAt(1)), "cc");
  EXPECT_EQ(ToString(n.ValueAt(1)), "3333333");
}

TEST_F(LeafNodeTest, RemovalReclaimsSpaceExactly) {
  Node n = node();
  const std::size_t empty = n.free_bytes();
  ASSERT_TRUE(n.AppendLeafCell(Bytes("key"), Bytes("value")).has_value());
  EXPECT_LT(n.free_bytes(), empty);
  n.RemoveCell(0);
  EXPECT_EQ(n.free_bytes(), empty);
  EXPECT_EQ(n.used_bytes(), 0U);
}

// The real stress on the shifting logic: many differently sized cells removed
// in random order, with every survivor verified after each removal.
TEST_F(LeafNodeTest, SurvivesRandomizedRemovalOfVariedCells) {
  std::mt19937_64 rng(12345);
  std::uniform_int_distribution<int> key_len(1, 20);
  std::uniform_int_distribution<int> value_len(0, 40);
  std::uniform_int_distribution<int> chr('a', 'z');

  Node n = node();
  std::vector<std::pair<std::string, std::string>> model;

  for (int i = 0; i < 60; ++i) {
    std::string key = std::to_string(1000 + i);  // keeps keys distinct
    const int extra = key_len(rng);
    for (int j = 0; j < extra; ++j) {
      key.push_back(static_cast<char>(chr(rng)));
    }
    std::string value;
    const int vlen = value_len(rng);
    for (int j = 0; j < vlen; ++j) {
      value.push_back(static_cast<char>(chr(rng)));
    }
    if (!n.HasRoomFor(kLeafCellOverhead + key.size() + value.size())) {
      break;
    }
    ASSERT_TRUE(n.AppendLeafCell(Bytes(key), Bytes(value)).has_value());
    model.emplace_back(std::move(key), std::move(value));
  }
  ASSERT_GT(model.size(), 20U) << "test should fill the node meaningfully";

  while (!model.empty()) {
    std::uniform_int_distribution<std::size_t> pick(0, model.size() - 1);
    const std::size_t index = pick(rng);
    n.RemoveCell(static_cast<std::uint16_t>(index));
    model.erase(model.begin() + static_cast<std::ptrdiff_t>(index));

    ASSERT_EQ(n.entry_count(), model.size());
    for (std::size_t i = 0; i < model.size(); ++i) {
      const auto slot = static_cast<std::uint16_t>(i);
      EXPECT_EQ(ToString(n.KeyAt(slot)), model[i].first) << "at index " << i;
      EXPECT_EQ(ToString(n.ValueAt(slot)), model[i].second) << "at index " << i;
    }
  }
  EXPECT_EQ(n.used_bytes(), 0U);
}

// --- Search ----------------------------------------------------------------

TEST_F(LeafNodeTest, LowerBoundFindsTheFirstKeyAtOrAbove) {
  Node n = node();
  for (const auto* key : {"b", "d", "f"}) {
    ASSERT_TRUE(n.AppendLeafCell(Bytes(key), Bytes("v")).has_value());
  }

  EXPECT_EQ(n.LowerBound(Bytes("a")), 0);
  EXPECT_EQ(n.LowerBound(Bytes("b")), 0);
  EXPECT_EQ(n.LowerBound(Bytes("c")), 1);
  EXPECT_EQ(n.LowerBound(Bytes("f")), 2);
  EXPECT_EQ(n.LowerBound(Bytes("z")), 3);
}

TEST_F(LeafNodeTest, FindMatchesOnlyExactKeys) {
  Node n = node();
  ASSERT_TRUE(n.AppendLeafCell(Bytes("beta"), Bytes("v")).has_value());
  EXPECT_TRUE(n.Find(Bytes("beta")).has_value());
  EXPECT_FALSE(n.Find(Bytes("bet")).has_value());
  EXPECT_FALSE(n.Find(Bytes("betas")).has_value());
}

// c[i] holds keys strictly below k[i], so a key equal to a separator descends
// to the right of it. Getting this backwards loses exactly the boundary keys.
TEST_F(InternalNodeTest, KeyEqualToASeparatorDescendsRight) {
  Node n = node();
  ASSERT_TRUE(n.AppendInternalCell(Bytes("m"), PageId{10}).has_value());
  ASSERT_TRUE(n.AppendInternalCell(Bytes("t"), PageId{11}).has_value());
  n.set_rightmost_child(PageId{12});

  EXPECT_EQ(n.ChildFor(Bytes("a")), PageId{10});
  EXPECT_EQ(n.ChildFor(Bytes("m")), PageId{11});  // equal, not left
  EXPECT_EQ(n.ChildFor(Bytes("n")), PageId{11});
  EXPECT_EQ(n.ChildFor(Bytes("t")), PageId{12});  // equal, not middle
  EXPECT_EQ(n.ChildFor(Bytes("z")), PageId{12});
}

// --- Capacity --------------------------------------------------------------

// The B+Tree spills anything this large to an overflow chain before it reaches
// a node (RFC 0006), so a cell over the maximum means the spill was skipped:
// an internal inconsistency, not something a caller can provoke.
TEST_F(LeafNodeTest, RejectsCellsLargerThanTheMaximum) {
  Node n = node();
  const std::vector<std::byte> huge(kMaxCellSize + 1, std::byte{'x'});
  const Status status = n.AppendLeafCell(Bytes("k"), huge);
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kInvariantViolation);
  EXPECT_EQ(n.entry_count(), 0);
}

// A cell records whether its value is a chain reference, and says so through
// every path that copies cells between nodes.
TEST_F(LeafNodeTest, RemembersThatAValueOverflowed) {
  Node n = node();
  const std::vector<std::byte> reference(kOverflowRefSize, std::byte{7});
  ASSERT_TRUE(n.AppendLeafCell(Bytes("inline"), Bytes("v")).has_value());
  ASSERT_TRUE(n.AppendLeafCell(Bytes("spilled"), reference, /*overflow=*/true)
                  .has_value());

  EXPECT_FALSE(n.IsOverflowAt(0));
  EXPECT_TRUE(n.IsOverflowAt(1));
  // The flag lives in the length field, so an overflow cell must still report
  // its true size or the node's free-space accounting would drift.
  EXPECT_EQ(n.ValueAt(1).size(), kOverflowRefSize);
  EXPECT_EQ(n.CellSizeAt(1), kLeafCellOverhead + 7 + kOverflowRefSize);
}

TEST_F(LeafNodeTest, ReplacementCanTurnAValueIntoAnOverflowReference) {
  Node n = node();
  ASSERT_TRUE(
      n.AppendLeafCell(Bytes("k"), Bytes("a long inline value")).has_value());
  ASSERT_FALSE(n.IsOverflowAt(0));

  const std::vector<std::byte> reference(kOverflowRefSize, std::byte{3});
  ASSERT_TRUE(n.ReplaceValueAt(0, reference, /*overflow=*/true).has_value());
  EXPECT_TRUE(n.IsOverflowAt(0));
  EXPECT_EQ(n.ValueAt(0).size(), kOverflowRefSize);
}

TEST_F(LeafNodeTest, ReportsNoSpaceWhenFull) {
  Node n = node();
  const std::vector<std::byte> value(200, std::byte{'x'});
  int inserted = 0;
  while (true) {
    const Status status =
        n.AppendLeafCell(Bytes(std::to_string(1000 + inserted)), value);
    if (!status.has_value()) {
      EXPECT_EQ(status.error().code(), ErrorCode::kNoSpaceLeft);
      break;
    }
    ++inserted;
    ASSERT_LT(inserted, 100) << "node never filled";
  }
  EXPECT_GT(inserted, 0);
  EXPECT_FALSE(n.IsUnderflowing());
}

// Two maximum-sized cells must fit, or a full node could never be split.
TEST_F(LeafNodeTest, HoldsTwoMaximumSizedCells) {
  Node n = node();
  const std::vector<std::byte> value(kMaxCellSize - kLeafCellOverhead - 4,
                                     std::byte{'x'});
  EXPECT_TRUE(n.AppendLeafCell(Bytes("aaaa"), value).has_value());
  EXPECT_TRUE(n.AppendLeafCell(Bytes("bbbb"), value).has_value());
}

// --- Replace ---------------------------------------------------------------

TEST_F(LeafNodeTest, ReplacesValuesOfDifferentSizes) {
  Node n = node();
  ASSERT_TRUE(n.AppendLeafCell(Bytes("k1"), Bytes("short")).has_value());
  ASSERT_TRUE(n.AppendLeafCell(Bytes("k2"), Bytes("keepme")).has_value());

  ASSERT_TRUE(n.ReplaceValueAt(0, Bytes("much longer value")).has_value());
  EXPECT_EQ(ToString(n.ValueAt(0)), "much longer value");
  EXPECT_EQ(ToString(n.KeyAt(0)), "k1");
  EXPECT_EQ(ToString(n.ValueAt(1)), "keepme");

  ASSERT_TRUE(n.ReplaceValueAt(0, Bytes("s")).has_value());
  EXPECT_EQ(ToString(n.ValueAt(0)), "s");
  EXPECT_EQ(ToString(n.ValueAt(1)), "keepme");
}

// A failed replacement must not consume the entry it was replacing.
TEST_F(LeafNodeTest, FailedReplacementLeavesTheEntryIntact) {
  Node n = node();
  ASSERT_TRUE(n.AppendLeafCell(Bytes("k"), Bytes("v")).has_value());

  const std::vector<std::byte> huge(kMaxCellSize, std::byte{'x'});
  const Status status = n.ReplaceValueAt(0, huge);
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kNoSpaceLeft);

  ASSERT_EQ(n.entry_count(), 1);
  EXPECT_EQ(ToString(n.KeyAt(0)), "k");
  EXPECT_EQ(ToString(n.ValueAt(0)), "v");
}

// --- Split index -----------------------------------------------------------

TEST_F(LeafNodeTest, SplitIndexLeavesBothSidesNonEmpty) {
  Node n = node();
  for (int i = 0; i < 20; ++i) {
    ASSERT_TRUE(n.AppendLeafCell(Bytes(std::to_string(100 + i)), Bytes("value"))
                    .has_value());
  }
  const std::uint16_t split = n.SplitIndex();
  EXPECT_GE(split, 1);
  EXPECT_LT(split, n.entry_count());
}

TEST_F(LeafNodeTest, SplitIndexHandlesTwoEntries) {
  Node n = node();
  ASSERT_TRUE(n.AppendLeafCell(Bytes("a"), Bytes("1")).has_value());
  ASSERT_TRUE(n.AppendLeafCell(Bytes("b"), Bytes("2")).has_value());
  EXPECT_EQ(n.SplitIndex(), 1);
}

// Wildly uneven cells must still split somewhere legal.
TEST_F(LeafNodeTest, SplitIndexHandlesLopsidedCells) {
  Node n = node();
  const std::vector<std::byte> big(900, std::byte{'x'});
  ASSERT_TRUE(n.AppendLeafCell(Bytes("aaa"), big).has_value());
  ASSERT_TRUE(n.AppendLeafCell(Bytes("bbb"), Bytes("s")).has_value());
  ASSERT_TRUE(n.AppendLeafCell(Bytes("ccc"), Bytes("s")).has_value());

  const std::uint16_t split = n.SplitIndex();
  EXPECT_GE(split, 1);
  EXPECT_LT(split, 3);
}

}  // namespace
}  // namespace vectorlite
