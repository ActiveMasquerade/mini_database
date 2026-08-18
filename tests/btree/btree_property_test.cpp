// tests/btree/btree_property_test.cpp
//
// Property-based invariant fuzzing for the B+Tree (SPEC 18, RFC 0001).
//
// A weighted random operation sequence runs against the tree and against a
// std::map reference model in lockstep. After every operation the tree's answer
// must match the model's; periodically, and at the end, the whole tree is
// walked and checked against the invariants of SPEC 7.1 as refined by
// RFC 0002.
//
// CI runs this as (SPEC 22.1):
//
//     ./build/tests/btree/btree_property_test --fuzz-iterations=20000
//
// A failure prints the seed and the operation index. Re-running with
// --fuzz-seed=<seed> replays exactly the same sequence, which is what stands
// in for a shrinker (RFC 0001).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "btree/btree.hpp"
#include "btree/node.hpp"
#include "common/error.hpp"
#include "storage/key.hpp"
#include "tree_fixture.hpp"

namespace vectorlite {
namespace {

using testing_support::Bytes;
using testing_support::ToString;
using testing_support::TreeTest;

// Overridden by --fuzz-iterations. The default keeps a plain `ctest` run fast;
// CI passes 20000.
std::size_t g_fuzz_iterations = 1500;
std::uint64_t g_fuzz_seed = 0x5EED'0000'0000'0001ULL;

// Wide enough that inserts mostly land on fresh keys, so the live set can grow
// past the ~254-child fanout of an internal node and force a third level.
// Deletes stay well targeted regardless, because PickKey draws from the live
// set rather than from this space.
constexpr int kKeySpace = 20000;

// Keeps byte order equal to numeric order so a failure is readable.
std::string NumericKey(int n) {
  std::string s = std::to_string(n);
  return std::string(8 - s.size(), '0') + s;
}

class Workload {
 public:
  explicit Workload(std::uint64_t seed) : rng_(seed) {}

  [[nodiscard]] std::string RandomKey() {
    std::uniform_int_distribution<int> dist(0, kKeySpace - 1);
    std::string key = NumericKey(dist(rng_));
    // Some keys carry a variable-length suffix, so cells differ in size and
    // splits cannot be assumed uniform.
    std::uniform_int_distribution<int> suffix(0, 3);
    const int extra = suffix(rng_);
    for (int i = 0; i < extra; ++i) {
      key.push_back(static_cast<char>('a' + (dist(rng_) % 26)));
    }
    return key;
  }

  // Deletes and lookups mostly target keys that exist.
  //
  // Drawing them from RandomKey() instead looks reasonable but is almost
  // useless: the suffix makes the key space far larger than the live set, so
  // nearly every delete misses and the merge and redistribute paths — the
  // most intricate code in the tree — go untested. An early run of this fuzzer
  // managed 7 real deletes in 1500 operations.
  [[nodiscard]] std::string PickKey(
      const std::map<std::string, std::string>& model) {
    std::uniform_int_distribution<int> pick(0, 99);
    if (model.empty() || pick(rng_) >= 85) {
      return RandomKey();
    }
    std::uniform_int_distribution<std::size_t> index(0, model.size() - 1);
    return std::next(model.begin(), static_cast<std::ptrdiff_t>(index(rng_)))
        ->first;
  }

  [[nodiscard]] std::string RandomValue() {
    // A substantial minority of values are large. Beyond exercising the
    // near-limit path, this is what keeps leaf fanout low enough that the
    // working set below grows a three-level tree: with only small values the
    // tree tops out at height 2 and internal splits are never nested.
    std::uniform_int_distribution<int> pick(0, 99);
    const int roll = pick(rng_);
    std::size_t length = 0;
    if (roll < 65) {
      length = static_cast<std::size_t>(pick(rng_) % 60);
    } else if (roll < 95) {
      std::uniform_int_distribution<std::size_t> big(400, kMaxLeafPayload - 32);
      length = big(rng_);
    } else {
      // A few values spill to overflow chains (RFC 0006), some of them past a
      // whole page. Randomized alongside everything else is where they belong:
      // the chains have to survive the same splits, merges, redistributions,
      // and replacements as any other entry, and Validate() checks each one is
      // intact on every pass.
      std::uniform_int_distribution<std::size_t> huge(kMaxLeafPayload + 1,
                                                      3 * kPageSize);
      length = huge(rng_);
    }
    std::uniform_int_distribution<int> chr('a', 'z');
    std::string value(length, 'x');
    if (!value.empty()) {
      value[0] = static_cast<char>(chr(rng_));
      value[value.size() - 1] = static_cast<char>(chr(rng_));
    }
    return value;
  }

  // Weighted by the model's size, so the tree is driven up and back down
  // rather than growing monotonically. This is the part a generic property
  // library makes awkward (RFC 0001).
  enum class Op { kInsert, kUpsert, kDelete, kLookup, kScan };

  [[nodiscard]] Op NextOp(std::size_t model_size) {
    std::uniform_int_distribution<int> pick(0, 99);
    const int roll = pick(rng_);
    if (model_size < 200) {
      if (roll < 70) return Op::kInsert;
      if (roll < 80) return Op::kUpsert;
      if (roll < 88) return Op::kDelete;
      if (roll < 98) return Op::kLookup;
      return Op::kScan;
    }
    if (model_size > 6000) {
      if (roll < 20) return Op::kInsert;
      if (roll < 28) return Op::kUpsert;
      if (roll < 88) return Op::kDelete;
      if (roll < 98) return Op::kLookup;
      return Op::kScan;
    }
    if (roll < 55) return Op::kInsert;
    if (roll < 63) return Op::kUpsert;
    if (roll < 88) return Op::kDelete;
    if (roll < 98) return Op::kLookup;
    return Op::kScan;
  }

 private:
  std::mt19937_64 rng_;
};

class BTreePropertyTest : public TreeTest {
 protected:
  void SetUp() override {
    TreeTest::SetUp();
    CreateTree();
  }

  // Compares the tree's entire leaf-chain contents against the model. This is
  // what catches an entry that is present but unreachable, which a per-key
  // lookup would miss.
  void ExpectMatchesModel(const std::map<std::string, std::string>& model,
                          std::size_t op_index) {
    auto cursor = tree().SeekFirst();
    ASSERT_TRUE(cursor.has_value())
        << Context(op_index) << ": " << cursor.error().ToString();

    auto expected = model.begin();
    std::size_t seen = 0;
    while (cursor->valid()) {
      ASSERT_NE(expected, model.end())
          << Context(op_index) << ": tree holds more entries than the model";
      ASSERT_EQ(ToString(cursor->key()), expected->first)
          << Context(op_index) << ": key mismatch at position " << seen;
      ASSERT_EQ(ToString(cursor->value()), expected->second)
          << Context(op_index) << ": value mismatch for key "
          << expected->first;
      ++expected;
      ++seen;
      ASSERT_TRUE(cursor->Next().has_value()) << Context(op_index);
    }
    ASSERT_EQ(expected, model.end())
        << Context(op_index) << ": tree is missing " << model.size() - seen
        << " entries";
  }

  void ExpectInvariants(std::size_t op_index) {
    auto stats = tree().Validate();
    ASSERT_TRUE(stats.has_value())
        << Context(op_index) << ": " << stats.error().message();
  }

  [[nodiscard]] static std::string Context(std::size_t op_index) {
    return "seed=" + std::to_string(g_fuzz_seed) +
           " op=" + std::to_string(op_index);
  }
};

TEST_F(BTreePropertyTest, RandomizedOperationsPreserveInvariants) {
  Workload workload(g_fuzz_seed);
  std::map<std::string, std::string> model;

  // Full-tree validation is O(tree), so a long CI run checks periodically
  // while a short local run checks every single operation.
  const std::size_t validate_every =
      g_fuzz_iterations <= 2000 ? 1 : g_fuzz_iterations / 200;

  std::size_t inserts = 0;
  std::size_t deletes = 0;
  std::size_t max_size = 0;
  std::size_t max_height = 0;

  for (std::size_t op = 0; op < g_fuzz_iterations; ++op) {
    switch (workload.NextOp(model.size())) {
      case Workload::Op::kInsert: {
        const std::string key = workload.RandomKey();
        const std::string value = workload.RandomValue();
        const Status status = tree().Insert(Bytes(key), Bytes(value));
        if (model.contains(key)) {
          // A duplicate must be refused, and must not disturb the entry.
          ASSERT_FALSE(status.has_value())
              << Context(op) << ": duplicate key " << key << " was accepted";
          ASSERT_EQ(status.error().code(), ErrorCode::kDuplicateKey)
              << Context(op);
        } else {
          ASSERT_TRUE(status.has_value())
              << Context(op) << ": inserting " << key << ": "
              << status.error().ToString();
          model[key] = value;
          ++inserts;
        }
        break;
      }
      case Workload::Op::kUpsert: {
        const std::string key = workload.PickKey(model);
        const std::string value = workload.RandomValue();
        ASSERT_TRUE(tree().Upsert(Bytes(key), Bytes(value)).has_value())
            << Context(op) << ": upserting " << key;
        model[key] = value;
        break;
      }
      case Workload::Op::kDelete: {
        const std::string key = workload.PickKey(model);
        const Status status = tree().Delete(Bytes(key));
        if (model.contains(key)) {
          ASSERT_TRUE(status.has_value()) << Context(op) << ": deleting " << key
                                          << ": " << status.error().ToString();
          model.erase(key);
          ++deletes;
        } else {
          ASSERT_FALSE(status.has_value())
              << Context(op) << ": deleting absent key " << key << " succeeded";
          ASSERT_EQ(status.error().code(), ErrorCode::kKeyNotFound)
              << Context(op);
        }
        break;
      }
      case Workload::Op::kLookup: {
        const std::string key = workload.PickKey(model);
        auto value = tree().Get(Bytes(key));
        ASSERT_TRUE(value.has_value()) << Context(op) << ": looking up " << key;
        const auto expected = model.find(key);
        if (expected == model.end()) {
          ASSERT_FALSE(value->has_value())
              << Context(op) << ": found absent key " << key;
        } else {
          ASSERT_TRUE(value->has_value())
              << Context(op) << ": missing present key " << key;
          ASSERT_EQ(ToString(**value), expected->second) << Context(op);
        }
        break;
      }
      case Workload::Op::kScan: {
        // Range scans exercise the leaf chain, which nothing else here reads.
        const std::string from = workload.PickKey(model);
        auto cursor = tree().Seek(Bytes(from));
        ASSERT_TRUE(cursor.has_value()) << Context(op);
        auto expected = model.lower_bound(from);
        for (int step = 0; step < 20 && cursor->valid(); ++step) {
          ASSERT_NE(expected, model.end())
              << Context(op) << ": scan from " << from << " ran past the model";
          ASSERT_EQ(ToString(cursor->key()), expected->first) << Context(op);
          ++expected;
          ASSERT_TRUE(cursor->Next().has_value()) << Context(op);
        }
        break;
      }
    }

    max_size = std::max(max_size, model.size());
    if (op % validate_every == 0) {
      auto stats = tree().Validate();
      ASSERT_TRUE(stats.has_value())
          << Context(op) << ": " << stats.error().message();
      max_height = std::max(max_height, stats->height);
    }
  }

  ASSERT_NO_FATAL_FAILURE(ExpectInvariants(g_fuzz_iterations));
  ASSERT_NO_FATAL_FAILURE(ExpectMatchesModel(model, g_fuzz_iterations));

  auto stats = tree().Validate();
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->entry_count, model.size());

  // If the workload never grew a multi-level tree, it never tested anything
  // interesting — splits, merges, and root collapse all need height.
  EXPECT_GT(max_size, 200U) << "workload never grew the tree";
  // Height 2 means every internal split happened at the root. Nested internal
  // splits and merges are the cases most likely to harbour an off-by-one.
  // A short default run cannot grow that far, so only hold a full-length run
  // to it.
  if (g_fuzz_iterations >= 10000) {
    EXPECT_GT(max_height, 2U)
        << "workload never grew a three-level tree, so nested internal "
           "splits and merges went untested";
  }
  EXPECT_GT(inserts, 0U);
  EXPECT_GT(deletes, 0U);

  std::cerr << "[ fuzz     ] " << g_fuzz_iterations << " ops, seed "
            << g_fuzz_seed << ", " << inserts << " inserts, " << deletes
            << " deletes, peak " << max_size << " entries, peak height "
            << max_height << ", final height " << stats->height << "\n";
}

// Deleting every key in a random order is the hardest case for the rebalancing
// code: it forces repeated redistribution, merging, and finally root collapse.
TEST_F(BTreePropertyTest, DrainingTheTreeCollapsesItToASingleLeaf) {
  std::mt19937_64 rng(g_fuzz_seed ^ 0xD1E'D1E);
  constexpr int kCount = 1200;

  std::vector<int> keys(kCount);
  std::iota(keys.begin(), keys.end(), 0);
  std::shuffle(keys.begin(), keys.end(), rng);

  // ~900-byte values fit four to a leaf, so 1200 entries need ~300 leaves —
  // past the ~254 children an internal node holds, hence three levels.
  for (const int k : keys) {
    ASSERT_TRUE(tree()
                    .Insert(Bytes(NumericKey(k)), Bytes(std::string(900, 'x')))
                    .has_value());
  }
  ASSERT_GT(tree().Validate()->height, 2U) << "tree never got tall enough";

  std::shuffle(keys.begin(), keys.end(), rng);
  std::size_t remaining = keys.size();
  for (const int k : keys) {
    ASSERT_TRUE(tree().Delete(Bytes(NumericKey(k))).has_value())
        << "deleting " << k;
    --remaining;
    auto stats = tree().Validate();
    ASSERT_TRUE(stats.has_value())
        << "after deleting " << k << ": " << stats.error().message();
    ASSERT_EQ(stats->entry_count, remaining);
  }

  auto stats = tree().Validate();
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->height, 1U) << "root did not collapse";
  EXPECT_EQ(stats->leaf_count, 1U);
}

// Same-size keys and values make every node fill uniformly, which is the case
// where an off-by-one in the split index shows up as a lopsided tree.
TEST_F(BTreePropertyTest, UniformEntriesSplitEvenly) {
  constexpr int kCount = 3000;
  for (int i = 0; i < kCount; ++i) {
    ASSERT_TRUE(tree()
                    .Insert(Bytes(NumericKey(i)), Bytes(std::string(64, 'v')))
                    .has_value());
  }
  auto stats = tree().Validate();
  ASSERT_TRUE(stats.has_value()) << stats.error().message();
  EXPECT_EQ(stats->entry_count, static_cast<std::size_t>(kCount));

  // Each leaf holds roughly 4072/72 ~= 56 entries when full, so a tree that
  // split sanely needs well under twice the minimum number of leaves.
  const std::size_t minimum_leaves = kCount / 56;
  EXPECT_LT(stats->leaf_count, minimum_leaves * 3)
      << "tree used " << stats->leaf_count << " leaves for " << kCount
      << " entries, which suggests splits are leaving nodes near-empty";
}

}  // namespace
}  // namespace vectorlite

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);

  // GoogleTest leaves flags it does not recognise in argv, which is how the
  // fuzzer picks up the iteration count CI passes (SPEC 22.1).
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg.starts_with("--fuzz-iterations=")) {
      vectorlite::g_fuzz_iterations = static_cast<std::size_t>(
          std::strtoull(arg.substr(arg.find('=') + 1).data(), nullptr, 10));
    } else if (arg.starts_with("--fuzz-seed=")) {
      vectorlite::g_fuzz_seed =
          std::strtoull(arg.substr(arg.find('=') + 1).data(), nullptr, 10);
    }
  }
  return RUN_ALL_TESTS();
}
