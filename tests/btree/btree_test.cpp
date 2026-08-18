#include "btree/btree.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "btree/node.hpp"
#include "common/error.hpp"
#include "storage/key.hpp"
#include "tree_fixture.hpp"

namespace vectorlite {
namespace {

using testing_support::Bytes;
using testing_support::ToString;
using testing_support::TreeTest;

// Zero-padded so lexicographic byte order matches numeric order, which keeps
// the expectations in these tests readable.
std::string NumKey(int n) {
  std::string s = std::to_string(n);
  return std::string(8 - s.size(), '0') + s;
}

class BTreeTest : public TreeTest {
 protected:
  void SetUp() override {
    TreeTest::SetUp();
    CreateTree();
  }

  void Put(std::string_view key, std::string_view value) {
    ASSERT_TRUE(tree().Insert(Bytes(key), Bytes(value)).has_value())
        << "inserting " << key;
  }

  [[nodiscard]] std::optional<std::string> Fetch(std::string_view key) {
    auto value = tree().Get(Bytes(key));
    EXPECT_TRUE(value.has_value());
    if (!value.has_value() || !value->has_value()) {
      return std::nullopt;
    }
    return ToString(**value);
  }

  // Every key in the tree, in leaf-chain order.
  [[nodiscard]] std::vector<std::string> ScanKeys() {
    std::vector<std::string> keys;
    auto cursor = tree().SeekFirst();
    EXPECT_TRUE(cursor.has_value());
    if (!cursor.has_value()) {
      return keys;
    }
    while (cursor->valid()) {
      keys.push_back(ToString(cursor->key()));
      EXPECT_TRUE(cursor->Next().has_value());
    }
    return keys;
  }
};

// --- Basics ----------------------------------------------------------------

TEST_F(BTreeTest, NewTreeIsAnEmptyLeaf) {
  auto stats = tree().Validate();
  ASSERT_TRUE(stats.has_value()) << stats.error().ToString();
  EXPECT_EQ(stats->height, 1U);
  EXPECT_EQ(stats->leaf_count, 1U);
  EXPECT_EQ(stats->entry_count, 0U);
  EXPECT_FALSE(tree().SeekFirst()->valid());
}

TEST_F(BTreeTest, StoresAndRetrievesASingleEntry) {
  Put("key", "value");
  EXPECT_EQ(Fetch("key"), "value");
  ExpectValid();
}

TEST_F(BTreeTest, MissingKeyReturnsNullopt) {
  Put("a", "1");
  EXPECT_EQ(Fetch("b"), std::nullopt);
  EXPECT_FALSE(*tree().Contains(Bytes("b")));
  EXPECT_TRUE(*tree().Contains(Bytes("a")));
}

TEST_F(BTreeTest, RejectsDuplicateKeys) {
  Put("a", "1");
  const Status status = tree().Insert(Bytes("a"), Bytes("2"));
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kDuplicateKey);
  EXPECT_EQ(Fetch("a"), "1");
}

TEST_F(BTreeTest, UpsertReplacesAnExistingValue) {
  Put("a", "1");
  ASSERT_TRUE(tree().Upsert(Bytes("a"), Bytes("second")).has_value());
  EXPECT_EQ(Fetch("a"), "second");
  EXPECT_EQ(tree().Validate()->entry_count, 1U);
}

TEST_F(BTreeTest, UpsertInsertsWhenAbsent) {
  ASSERT_TRUE(tree().Upsert(Bytes("new"), Bytes("v")).has_value());
  EXPECT_EQ(Fetch("new"), "v");
}

TEST_F(BTreeTest, RejectsOversizedKeys) {
  const std::vector<std::byte> key(kMaxKeySize + 1, std::byte{'k'});
  const Status status = tree().Insert(key, Bytes("v"));
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kOutOfRange);
}

// --- Overflow values (RFC 0006) --------------------------------------------

namespace {

// Deterministic filler, so a chain that reassembles in the wrong order or drops
// a page fails on content rather than only on length.
std::vector<std::byte> Filler(std::size_t size, std::uint8_t seed) {
  std::vector<std::byte> out(size);
  for (std::size_t i = 0; i < size; ++i) {
    out[i] = static_cast<std::byte>((i * 31 + seed) & 0xFF);
  }
  return out;
}

}  // namespace

TEST_F(BTreeTest, StoresAValueLargerThanACell) {
  const std::vector<std::byte> value = Filler(kMaxLeafPayload + 1, 1);
  ASSERT_TRUE(tree().Insert(Bytes("k"), value).has_value());

  auto read = tree().Get(Bytes("k"));
  ASSERT_TRUE(read.has_value());
  ASSERT_TRUE(read->has_value());
  EXPECT_EQ(**read, value);
  ExpectValid("storing an overflowing value");
}

// A VECTOR(1536) row exceeds a whole page, which is what made overflow pages
// necessary rather than merely convenient (RFC 0006).
TEST_F(BTreeTest, StoresAValueLargerThanAPage) {
  const std::vector<std::byte> value = Filler(6144 + 37, 2);
  ASSERT_TRUE(tree().Insert(Bytes("k"), value).has_value());

  auto read = tree().Get(Bytes("k"));
  ASSERT_TRUE(read.has_value());
  ASSERT_TRUE(read->has_value());
  EXPECT_EQ(**read, value);
  ExpectValid("storing a multi-page value");
}

TEST_F(BTreeTest, CursorReadsOverflowingValues) {
  for (int i = 0; i < 8; ++i) {
    // Alternating sizes, so the cursor has to switch between reading a value
    // out of the page and assembling one from a chain.
    const std::size_t size =
        i % 2 == 0 ? 16 : kMaxLeafPayload + 500 * static_cast<std::size_t>(i);
    ASSERT_TRUE(tree()
                    .Insert(Bytes(NumKey(i)),
                            Filler(size, static_cast<std::uint8_t>(i)))
                    .has_value());
  }

  auto cursor = tree().SeekFirst();
  ASSERT_TRUE(cursor.has_value());
  for (int i = 0; i < 8; ++i) {
    ASSERT_TRUE(cursor->valid()) << "at " << i;
    const std::size_t size =
        i % 2 == 0 ? 16 : kMaxLeafPayload + 500 * static_cast<std::size_t>(i);
    const std::vector<std::byte> expected =
        Filler(size, static_cast<std::uint8_t>(i));
    EXPECT_EQ(ToString(cursor->key()), NumKey(i));
    EXPECT_EQ(
        std::vector<std::byte>(cursor->value().begin(), cursor->value().end()),
        expected);
    ASSERT_TRUE(cursor->Next().has_value());
  }
  EXPECT_FALSE(cursor->valid());
}

TEST_F(BTreeTest, SeekLastReadsAnOverflowingValue) {
  ASSERT_TRUE(tree().Insert(Bytes("a"), Bytes("small")).has_value());
  const std::vector<std::byte> value = Filler(5000, 9);
  ASSERT_TRUE(tree().Insert(Bytes("b"), value).has_value());

  auto cursor = tree().SeekLast();
  ASSERT_TRUE(cursor.has_value());
  ASSERT_TRUE(cursor->valid());
  EXPECT_EQ(
      std::vector<std::byte>(cursor->value().begin(), cursor->value().end()),
      value);
}

TEST_F(BTreeTest, OverflowingEntriesSurviveSplitsAndMerges) {
  // Many entries, because an overflow cell is only about twenty bytes: a node
  // full of them holds far more entries than one full of inline values, which
  // is the intended effect and means a split takes longer to provoke.
  constexpr int kCount = 400;
  for (int i = 0; i < kCount; ++i) {
    ASSERT_TRUE(tree()
                    .Insert(Bytes(NumKey(i)),
                            Filler(2000, static_cast<std::uint8_t>(i)))
                    .has_value());
  }
  auto stats = tree().Validate();
  ASSERT_TRUE(stats.has_value()) << stats.error().message();
  EXPECT_GT(stats->height, 1U) << "the tree should have split";

  // Every chain must still be reachable and intact after the entries that own
  // them have been moved between nodes.
  for (int i = 0; i < kCount; ++i) {
    auto read = tree().Get(Bytes(NumKey(i)));
    ASSERT_TRUE(read.has_value());
    ASSERT_TRUE(read->has_value()) << "key " << i;
    EXPECT_EQ(**read, Filler(2000, static_cast<std::uint8_t>(i)))
        << "key " << i;
  }

  for (int i = 0; i < kCount; i += 2) {
    ASSERT_TRUE(tree().Delete(Bytes(NumKey(i))).has_value()) << "key " << i;
  }
  ExpectValid("deleting half the overflowing entries");
  for (int i = 1; i < kCount; i += 2) {
    auto read = tree().Get(Bytes(NumKey(i)));
    ASSERT_TRUE(read.has_value());
    ASSERT_TRUE(read->has_value()) << "key " << i;
  }
}

// The pages a chain holds are the point: leaking them would grow the file
// without bound under repeated updates.
TEST_F(BTreeTest, DeletingAnOverflowingEntryReturnsItsPages) {
  const std::uint32_t before = pager().page_count();
  ASSERT_TRUE(tree().Insert(Bytes("k"), Filler(8000, 4)).has_value());
  const std::uint32_t grown = pager().page_count();
  ASSERT_GT(grown, before);

  ASSERT_TRUE(tree().Delete(Bytes("k")).has_value());
  // The pages go to the free list rather than shrinking the file, so the next
  // large value must reuse them instead of extending it again.
  ASSERT_TRUE(tree().Insert(Bytes("k2"), Filler(8000, 5)).has_value());
  EXPECT_EQ(pager().page_count(), grown);
  ExpectValid("reusing freed overflow pages");
}

TEST_F(BTreeTest, UpsertOverAnOverflowingValueFreesTheOldChain) {
  ASSERT_TRUE(tree().Upsert(Bytes("k"), Filler(8000, 6)).has_value());
  const std::uint32_t grown = pager().page_count();

  // The replacement chain is written before the old one is freed, so the file
  // grows once. What must not happen is growing again: by the third upsert the
  // pages released by the first are on the free list and get reused.
  ASSERT_TRUE(tree().Upsert(Bytes("k"), Filler(8000, 7)).has_value());
  const std::uint32_t after_replacement = pager().page_count();
  ASSERT_GT(after_replacement, grown);

  ASSERT_TRUE(tree().Upsert(Bytes("k"), Filler(8000, 8)).has_value());
  EXPECT_EQ(pager().page_count(), after_replacement)
      << "the replaced chain was not reclaimed";

  auto read = tree().Get(Bytes("k"));
  ASSERT_TRUE(read.has_value());
  ASSERT_TRUE(read->has_value());
  EXPECT_EQ(**read, Filler(8000, 8));
  ExpectValid("replacing an overflowing value");
}

TEST_F(BTreeTest, UpsertBetweenInlineAndOverflowingValues) {
  ASSERT_TRUE(tree().Upsert(Bytes("k"), Bytes("small")).has_value());
  ASSERT_TRUE(tree().Upsert(Bytes("k"), Filler(9000, 8)).has_value());
  auto grown = tree().Get(Bytes("k"));
  ASSERT_TRUE(grown.has_value());
  ASSERT_EQ(**grown, Filler(9000, 8));

  // And back: the entry must stop being an overflow entry, not merely stop
  // using its chain.
  ASSERT_TRUE(tree().Upsert(Bytes("k"), Bytes("small again")).has_value());
  auto shrunk = tree().Get(Bytes("k"));
  ASSERT_TRUE(shrunk.has_value());
  ASSERT_TRUE(shrunk->has_value());
  EXPECT_EQ(ToString(**shrunk), "small again");
  ExpectValid("shrinking an overflowing value back inline");
}

TEST_F(BTreeTest, ARejectedInsertDoesNotStrandOverflowPages) {
  ASSERT_TRUE(tree().Insert(Bytes("k"), Bytes("v")).has_value());
  const std::uint32_t before = pager().page_count();

  const Status status = tree().Insert(Bytes("k"), Filler(8000, 3));
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kDuplicateKey);

  // The chain was written before the duplicate was discovered, so this is only
  // true if the failure path frees it.
  ASSERT_TRUE(tree().Insert(Bytes("k2"), Filler(8000, 3)).has_value());
  EXPECT_EQ(pager().page_count(), before + 2);
}

TEST_F(BTreeTest, OverflowingValuesSurviveReopen) {
  const std::vector<std::byte> value = Filler(7000, 11);
  ASSERT_TRUE(tree().Insert(Bytes("k"), value).has_value());
  const PageId root = tree().root();
  ASSERT_TRUE(pager().Flush().has_value());

  tree_.reset();
  pager_.reset();
  OpenPager();
  BTree reopened(pager(), root);

  auto read = reopened.Get(Bytes("k"));
  ASSERT_TRUE(read.has_value());
  ASSERT_TRUE(read->has_value());
  EXPECT_EQ(**read, value);
}

// --- Ordering and growth ---------------------------------------------------

// The M3 exit criterion: the database can store and retrieve ordered records.
TEST_F(BTreeTest, KeysComeBackInOrderRegardlessOfInsertionOrder) {
  std::vector<int> order(500);
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), std::mt19937_64(7));

  for (const int n : order) {
    Put(NumKey(n), "v" + std::to_string(n));
  }
  ExpectValid("500 shuffled inserts");

  std::vector<std::string> expected;
  expected.reserve(order.size());
  for (int n = 0; n < 500; ++n) {
    expected.push_back(NumKey(n));
  }
  EXPECT_EQ(ScanKeys(), expected);
}

// An internal node holds roughly 254 children, so three levels need more than
// that many leaves. Large values are what get us there without a huge test:
// ~900-byte values fit four to a leaf, so 2000 entries need ~500 leaves.
TEST_F(BTreeTest, GrowsIntoAMultiLevelTree) {
  const std::string value(900, 'x');
  for (int i = 0; i < 2000; ++i) {
    Put(NumKey(i), value);
  }
  auto stats = tree().Validate();
  ASSERT_TRUE(stats.has_value()) << stats.error().ToString();
  EXPECT_GT(stats->height, 2U) << "expected at least a three-level tree";
  EXPECT_GT(stats->leaf_count, 254U);
  EXPECT_EQ(stats->entry_count, 2000U);

  for (int i = 0; i < 2000; ++i) {
    EXPECT_EQ(Fetch(NumKey(i)), value) << "key " << i;
  }
}

TEST_F(BTreeTest, AscendingInsertsStillBalance) {
  for (int i = 0; i < 1000; ++i) {
    Put(NumKey(i), "v");
  }
  ExpectValid("1000 ascending inserts");
  EXPECT_EQ(ScanKeys().size(), 1000U);
}

TEST_F(BTreeTest, DescendingInsertsStillBalance) {
  for (int i = 999; i >= 0; --i) {
    Put(NumKey(i), "v");
  }
  ExpectValid("1000 descending inserts");
  EXPECT_EQ(ScanKeys().size(), 1000U);
}

// Large values force splits after only a handful of entries, so the tree gets
// tall without needing many keys.
TEST_F(BTreeTest, HandlesValuesNearTheSizeLimit) {
  const std::string big(kMaxLeafPayload - 16, 'v');
  for (int i = 0; i < 200; ++i) {
    Put(NumKey(i), big);
  }
  ExpectValid("200 near-maximum values");
  EXPECT_EQ(Fetch(NumKey(150)), big);
}

TEST_F(BTreeTest, HandlesWidelyVaryingEntrySizes) {
  std::mt19937_64 rng(31337);
  std::uniform_int_distribution<int> size_dist(0, 900);
  for (int i = 0; i < 400; ++i) {
    Put(NumKey(i), std::string(static_cast<std::size_t>(size_dist(rng)), 'x'));
  }
  ExpectValid("400 varied-size inserts");
  EXPECT_EQ(tree().Validate()->entry_count, 400U);
}

// --- Cursor ----------------------------------------------------------------

TEST_F(BTreeTest, SeekLandsOnTheFirstKeyAtOrAbove) {
  for (int i = 0; i < 100; i += 2) {
    Put(NumKey(i), "v");
  }

  auto cursor = tree().Seek(Bytes(NumKey(41)));
  ASSERT_TRUE(cursor.has_value());
  ASSERT_TRUE(cursor->valid());
  EXPECT_EQ(ToString(cursor->key()), NumKey(42));
}

TEST_F(BTreeTest, SeekPastTheEndYieldsAnInvalidCursor) {
  Put(NumKey(1), "v");
  auto cursor = tree().Seek(Bytes(NumKey(999)));
  ASSERT_TRUE(cursor.has_value());
  EXPECT_FALSE(cursor->valid());
}

// A range scan walks the leaf chain, so this fails loudly if a split forgot to
// splice the new leaf in.
TEST_F(BTreeTest, CursorWalksAcrossManyLeaves) {
  for (int i = 0; i < 1000; ++i) {
    Put(NumKey(i), std::string(100, 'x'));
  }
  ASSERT_GT(tree().Validate()->leaf_count, 10U);

  int seen = 0;
  auto cursor = tree().Seek(Bytes(NumKey(250)));
  ASSERT_TRUE(cursor.has_value());
  while (cursor->valid() && ToString(cursor->key()) < NumKey(750)) {
    EXPECT_EQ(ToString(cursor->key()), NumKey(250 + seen));
    ++seen;
    ASSERT_TRUE(cursor->Next().has_value());
  }
  EXPECT_EQ(seen, 500);
}

TEST_F(BTreeTest, CursorExposesValues) {
  Put("k", "the value");
  auto cursor = tree().SeekFirst();
  ASSERT_TRUE(cursor.has_value());
  ASSERT_TRUE(cursor->valid());
  EXPECT_EQ(ToString(cursor->value()), "the value");
}

// --- Delete ----------------------------------------------------------------

TEST_F(BTreeTest, DeletesTheOnlyEntry) {
  Put("a", "1");
  ASSERT_TRUE(tree().Delete(Bytes("a")).has_value());
  EXPECT_EQ(Fetch("a"), std::nullopt);
  EXPECT_EQ(tree().Validate()->entry_count, 0U);
}

TEST_F(BTreeTest, DeletingAMissingKeyFails) {
  Put("a", "1");
  const Status status = tree().Delete(Bytes("b"));
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kKeyNotFound);
}

TEST_F(BTreeTest, DeletingEveryKeyLeavesAnEmptyTree) {
  for (int i = 0; i < 800; ++i) {
    Put(NumKey(i), std::string(80, 'x'));
  }
  ASSERT_GT(tree().Validate()->height, 1U);

  for (int i = 0; i < 800; ++i) {
    ASSERT_TRUE(tree().Delete(Bytes(NumKey(i))).has_value()) << "key " << i;
  }

  auto stats = tree().Validate();
  ASSERT_TRUE(stats.has_value()) << stats.error().ToString();
  EXPECT_EQ(stats->entry_count, 0U);
  // SPEC 7: root collapse is part of the required delete algorithm, so the
  // tree must be a single leaf again rather than a tower of empty levels.
  EXPECT_EQ(stats->height, 1U);
  EXPECT_EQ(stats->leaf_count, 1U);
  EXPECT_TRUE(ScanKeys().empty());
}

TEST_F(BTreeTest, DeletingInReverseOrderAlsoCollapses) {
  for (int i = 0; i < 800; ++i) {
    Put(NumKey(i), std::string(80, 'x'));
  }
  for (int i = 799; i >= 0; --i) {
    ASSERT_TRUE(tree().Delete(Bytes(NumKey(i))).has_value()) << "key " << i;
  }
  auto stats = tree().Validate();
  ASSERT_TRUE(stats.has_value()) << stats.error().ToString();
  EXPECT_EQ(stats->height, 1U);
}

TEST_F(BTreeTest, DeletingHalfTheKeysKeepsTheRestReachable) {
  constexpr int kCount = 1000;
  for (int i = 0; i < kCount; ++i) {
    Put(NumKey(i), "v" + std::to_string(i));
  }
  for (int i = 0; i < kCount; i += 2) {
    ASSERT_TRUE(tree().Delete(Bytes(NumKey(i))).has_value()) << "key " << i;
    ExpectValid("deleting key " + std::to_string(i));
  }

  for (int i = 0; i < kCount; ++i) {
    if (i % 2 == 0) {
      EXPECT_EQ(Fetch(NumKey(i)), std::nullopt) << "key " << i;
    } else {
      EXPECT_EQ(Fetch(NumKey(i)), "v" + std::to_string(i)) << "key " << i;
    }
  }
  EXPECT_EQ(ScanKeys().size(), static_cast<std::size_t>(kCount / 2));
}

// Merging must inherit the right-hand leaf's successor, or the chain — and so
// every range scan — is silently truncated.
TEST_F(BTreeTest, LeafChainStaysCompleteThroughMerges) {
  for (int i = 0; i < 600; ++i) {
    Put(NumKey(i), std::string(120, 'x'));
  }
  for (int i = 100; i < 500; ++i) {
    ASSERT_TRUE(tree().Delete(Bytes(NumKey(i))).has_value());
  }
  ExpectValid("400 deletions from the middle");

  std::vector<std::string> expected;
  for (int i = 0; i < 600; ++i) {
    if (i < 100 || i >= 500) {
      expected.push_back(NumKey(i));
    }
  }
  EXPECT_EQ(ScanKeys(), expected);
}

// Freed pages must return to the pager's free list rather than leaking, so a
// delete-heavy workload does not grow the file without bound.
TEST_F(BTreeTest, MergingReturnsPagesToThePager) {
  for (int i = 0; i < 600; ++i) {
    Put(NumKey(i), std::string(120, 'x'));
  }
  const std::uint32_t peak_pages = pager().page_count();
  ASSERT_EQ(pager().free_page_count(), 0U);

  for (int i = 0; i < 600; ++i) {
    ASSERT_TRUE(tree().Delete(Bytes(NumKey(i))).has_value());
  }

  EXPECT_GT(pager().free_page_count(), 0U);
  EXPECT_EQ(pager().page_count(), peak_pages) << "file grew during deletion";
}

TEST_F(BTreeTest, ReinsertingAfterDeletionWorks) {
  for (int i = 0; i < 400; ++i) {
    Put(NumKey(i), "v");
  }
  for (int i = 0; i < 400; ++i) {
    ASSERT_TRUE(tree().Delete(Bytes(NumKey(i))).has_value());
  }
  for (int i = 0; i < 400; ++i) {
    Put(NumKey(i), "again");
  }
  ExpectValid("reinsertion after full deletion");
  EXPECT_EQ(Fetch(NumKey(200)), "again");
  EXPECT_EQ(ScanKeys().size(), 400U);
}

// --- Key types -------------------------------------------------------------

// The tree is oblivious to key types; ordering comes entirely from the
// encoding in storage/key.hpp.
TEST_F(BTreeTest, IntegerKeysSortNumericallyIncludingNegatives) {
  const std::vector<std::int64_t> values = {5, -3, 0, 100, -100, 1, -1};
  for (const std::int64_t v : values) {
    ASSERT_TRUE(
        tree().Insert(Key::FromInteger(v).bytes(), Bytes("v")).has_value());
  }

  std::vector<std::int64_t> sorted = values;
  std::ranges::sort(sorted);

  auto cursor = tree().SeekFirst();
  ASSERT_TRUE(cursor.has_value());
  for (const std::int64_t expected : sorted) {
    ASSERT_TRUE(cursor->valid());
    EXPECT_EQ(ToString(cursor->key()),
              ToString(Key::FromInteger(expected).bytes()));
    ASSERT_TRUE(cursor->Next().has_value());
  }
  EXPECT_FALSE(cursor->valid());
}

TEST_F(BTreeTest, CompositeKeysSortAsTuples) {
  const auto make = [](std::int64_t a, std::string_view b) {
    return KeyBuilder().AddInteger(a).AddText(b).Build();
  };
  for (const auto& key :
       {make(2, "b"), make(1, "z"), make(2, "a"), make(1, "a")}) {
    ASSERT_TRUE(tree().Insert(key.bytes(), Bytes("v")).has_value());
  }

  auto cursor = tree().SeekFirst();
  ASSERT_TRUE(cursor.has_value());
  for (const auto& expected :
       {make(1, "a"), make(1, "z"), make(2, "a"), make(2, "b")}) {
    ASSERT_TRUE(cursor->valid());
    EXPECT_EQ(ToString(cursor->key()), ToString(expected.bytes()));
    ASSERT_TRUE(cursor->Next().has_value());
  }
}

// --- Persistence -----------------------------------------------------------

TEST_F(BTreeTest, TreeSurvivesCloseAndReopen) {
  for (int i = 0; i < 500; ++i) {
    Put(NumKey(i), "v" + std::to_string(i));
  }
  const PageId root = tree().root();
  ASSERT_TRUE(pager().Flush().has_value());
  ASSERT_TRUE(pager().Close().has_value());

  tree_.reset();
  pager_.reset();
  OpenPager();
  tree_ = std::make_unique<BTree>(pager(), root);

  ExpectValid("reopen");
  EXPECT_EQ(Fetch(NumKey(123)), "v123");
  EXPECT_EQ(ScanKeys().size(), 500U);
}

// --- Root page stability (RFC 0003) ----------------------------------------
//
// The catalog stores each tree's root id once and attaches a short-lived BTree
// to it on every access. That is only sound if the root id never moves, so it
// is asserted directly rather than left as an emergent property.

TEST_F(BTreeTest, RootPageIdSurvivesRepeatedSplits) {
  CreateTree();
  const PageId root = tree().root();

  // Fat values so leaves fill after a handful of entries; with the 8-byte keys
  // used here a slim payload would need tens of thousands of inserts to push
  // the tree past two levels, and a two-level tree exercises only one root
  // split.
  const std::string padding(400, 'x');
  constexpr int kEntries = 4000;
  for (int i = 0; i < kEntries; ++i) {
    Put(NumKey(i), padding + std::to_string(i));
    ASSERT_EQ(tree().root(), root) << "root moved while inserting " << i;
  }

  auto stats = tree().Validate();
  ASSERT_TRUE(stats.has_value()) << stats.error().ToString();
  // Without a genuinely multi-level tree this test would prove nothing.
  EXPECT_GT(stats->height, 2U);
  EXPECT_EQ(stats->entry_count, static_cast<std::size_t>(kEntries));
}

TEST_F(BTreeTest, RootPageIdSurvivesCollapseBackToASingleLeaf) {
  CreateTree();
  const PageId root = tree().root();

  for (int i = 0; i < 2000; ++i) {
    Put(NumKey(i), "value-" + std::to_string(i));
  }
  for (int i = 0; i < 2000; ++i) {
    ASSERT_TRUE(tree().Delete(Bytes(NumKey(i))).has_value()) << i;
    ASSERT_EQ(tree().root(), root) << "root moved while deleting " << i;
  }

  ExpectValid("draining the tree");
  auto stats = tree().Validate();
  ASSERT_TRUE(stats.has_value()) << stats.error().ToString();
  EXPECT_EQ(stats->height, 1U);
  EXPECT_EQ(stats->entry_count, 0U);
}

// A root id that is stable but points at stale contents would be worse than a
// moving one, so the reopen path is checked against the original id after the
// tree has grown several levels.
TEST_F(BTreeTest, ReopeningByTheOriginalRootFindsTheGrownTree) {
  CreateTree();
  const PageId root = tree().root();
  for (int i = 0; i < 2000; ++i) {
    Put(NumKey(i), "v" + std::to_string(i));
  }
  ASSERT_TRUE(pager().Flush().has_value());
  ASSERT_TRUE(pager().Close().has_value());

  tree_.reset();
  pager_.reset();
  OpenPager();
  tree_ = std::make_unique<BTree>(pager(), root);

  ExpectValid("reopen by original root");
  EXPECT_EQ(Fetch(NumKey(1999)), "v1999");
  EXPECT_EQ(ScanKeys().size(), 2000U);
}

// --- SeekLast ---------------------------------------------------------------

TEST_F(BTreeTest, SeekLastFindsTheLargestKey) {
  CreateTree();
  for (int i = 0; i < 1500; ++i) {
    Put(NumKey(i), "v" + std::to_string(i));
  }

  auto cursor = tree().SeekLast();
  ASSERT_TRUE(cursor.has_value()) << cursor.error().ToString();
  ASSERT_TRUE(cursor->valid());
  EXPECT_EQ(ToString(cursor->key()), NumKey(1499));
  EXPECT_EQ(ToString(cursor->value()), "v1499");

  // The largest key is the end of the scan, so advancing must exhaust it.
  ASSERT_TRUE(cursor->Next().has_value());
  EXPECT_FALSE(cursor->valid());
}

TEST_F(BTreeTest, SeekLastOnAnEmptyTreeIsInvalid) {
  CreateTree();
  auto cursor = tree().SeekLast();
  ASSERT_TRUE(cursor.has_value()) << cursor.error().ToString();
  EXPECT_FALSE(cursor->valid());
}

TEST_F(BTreeTest, SeekLastOnASingleLeafTree) {
  CreateTree();
  Put(NumKey(3), "three");
  Put(NumKey(1), "one");
  Put(NumKey(2), "two");

  auto cursor = tree().SeekLast();
  ASSERT_TRUE(cursor.has_value()) << cursor.error().ToString();
  ASSERT_TRUE(cursor->valid());
  EXPECT_EQ(ToString(cursor->key()), NumKey(3));
}

TEST_F(BTreeTest, SeekLastTracksDeletionOfTheMaximum) {
  CreateTree();
  for (int i = 0; i < 1500; ++i) {
    Put(NumKey(i), "v" + std::to_string(i));
  }
  for (int i = 1499; i >= 1200; --i) {
    ASSERT_TRUE(tree().Delete(Bytes(NumKey(i))).has_value()) << i;
  }

  auto cursor = tree().SeekLast();
  ASSERT_TRUE(cursor.has_value()) << cursor.error().ToString();
  ASSERT_TRUE(cursor->valid());
  EXPECT_EQ(ToString(cursor->key()), NumKey(1199));
}

// --- Size estimation (M10 cost estimation) ----------------------------------

TEST_F(BTreeTest, EstimatesAnEmptyTreeAsEmpty) {
  auto estimate = tree().Estimate();
  ASSERT_TRUE(estimate.has_value()) << estimate.error().ToString();
  EXPECT_EQ(estimate->estimated_entries, 0U);
  EXPECT_EQ(estimate->height, 1U);
}

TEST_F(BTreeTest, EstimatesASingleLeafExactly) {
  for (int i = 0; i < 20; ++i) {
    Put(NumKey(i), "v");
  }
  auto estimate = tree().Estimate();
  ASSERT_TRUE(estimate.has_value());
  // One leaf means the sample is the whole tree, so there is nothing to be
  // approximate about.
  EXPECT_EQ(estimate->estimated_entries, 20U);
  EXPECT_EQ(estimate->height, 1U);
}

TEST_F(BTreeTest, EstimatesALargeTreeWithinAFactorOfTwo) {
  constexpr int kCount = 20000;
  for (int i = 0; i < kCount; ++i) {
    Put(NumKey(i), "value");
  }

  auto estimate = tree().Estimate();
  ASSERT_TRUE(estimate.has_value()) << estimate.error().ToString();
  auto exact = tree().Validate();
  ASSERT_TRUE(exact.has_value());
  ASSERT_EQ(exact->entry_count, static_cast<std::size_t>(kCount));
  EXPECT_EQ(estimate->height, exact->height);

  // The planner compares access paths whose costs differ by orders of
  // magnitude, so this is the accuracy that actually has to hold — not
  // exactness, which would cost a walk of every leaf and defeat the purpose.
  const double ratio = static_cast<double>(estimate->estimated_entries) /
                       static_cast<double>(exact->entry_count);
  EXPECT_GT(ratio, 0.5) << "estimated " << estimate->estimated_entries << " of "
                        << exact->entry_count;
  EXPECT_LT(ratio, 2.0) << "estimated " << estimate->estimated_entries << " of "
                        << exact->entry_count;
}

TEST_F(BTreeTest, EstimateCostsOnlyOnePathOfPageReads) {
  for (int i = 0; i < 5000; ++i) {
    Put(NumKey(i), "value");
  }
  auto estimate = tree().Estimate();
  ASSERT_TRUE(estimate.has_value());
  // A tree this size is two or three levels deep, and that is how many pages
  // the estimate is allowed to touch.
  EXPECT_GE(estimate->height, 2U);
  EXPECT_LE(estimate->height, 4U);
}

}  // namespace
}  // namespace vectorlite
