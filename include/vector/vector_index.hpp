// include/vector/vector_index.hpp
//
// Vector search (SPEC 14). Phase 1 is exact cosine top-K: the baseline every
// later index is measured against for both latency and recall (SPEC 14 requires
// `vector_search_recall_at_10 >= 0.95` before HNSW may replace it as the
// default).
//
// This layer is deliberately storage-agnostic. It consumes vectors the caller
// feeds it and returns row keys, so the same code serves a full-table scan and
// a scan over the candidate set a relational filter produced — which is what
// SPEC 15's hybrid rule needs: never run vector search before relational
// filtering unless there is no filter.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "common/result.hpp"
#include "vector/distance.hpp"

namespace vectorlite {

// One search result: which row, and how far it was. Ordered by distance
// ascending, so the closest match is first.
struct ScoredRow {
  // The row's encoded primary key, copied because the page it came from is
  // unpinned by the time the caller reads this.
  std::vector<std::byte> key;
  float distance = 0.0F;

  friend bool operator==(const ScoredRow&, const ScoredRow&) = default;
};

// A bounded max-heap of the K smallest distances seen.
//
// A heap rather than a sort: a scan over N vectors keeping the K best costs
// O(N log K) and holds K results, while sorting all N costs O(N log N) and
// holds N. With N = 10,000 and K = 10 (SPEC 23's benchmark shape) that is the
// difference between holding ten rows and holding all of them.
class TopKCollector {
 public:
  explicit TopKCollector(std::size_t k) : k_(k) {}

  // Offers a candidate; keeps it only if it beats the current worst or the
  // heap is not yet full.
  void Offer(std::span<const std::byte> key, float distance);

  // Drains the heap into distance-ascending order. Ties break on the key, so a
  // corpus with duplicate distances returns a deterministic result rather than
  // one that depends on scan order.
  [[nodiscard]] std::vector<ScoredRow> Take();

  [[nodiscard]] std::size_t size() const noexcept { return heap_.size(); }
  [[nodiscard]] bool full() const noexcept { return heap_.size() >= k_; }
  // The distance to beat, or infinity while the heap is not yet full.
  [[nodiscard]] float worst_distance() const noexcept;

 private:
  std::size_t k_;
  std::vector<ScoredRow> heap_;
};

// Exact top-K over a set of candidates supplied by the caller (SPEC 14 phase
// 1). `dimension` is the width every candidate must have.
//
// The callback form exists so the scan never materializes the corpus: the
// execution layer hands over one vector at a time straight from the page it
// lives on.
class ExactVectorSearch {
 public:
  ExactVectorSearch(std::span<const float> query, std::size_t k);

  // Preconditions: `candidate.size() == query.size()`.
  void Consider(std::span<const std::byte> key,
                std::span<const float> candidate);

  [[nodiscard]] std::vector<ScoredRow> Take() { return collector_.Take(); }

  [[nodiscard]] std::size_t considered() const noexcept { return considered_; }

 private:
  std::span<const float> query_;
  // Constant across the scan, so it is computed once rather than per candidate.
  float query_norm_ = 0.0F;
  TopKCollector collector_;
  std::size_t considered_ = 0;
};

// Generates a random unit-ish vector. Lives here rather than in the benchmark
// so the benchmark and the recall tests draw their corpora from exactly the
// same generator (SPEC 23's harness calls it).
template <typename Rng, typename Distribution>
[[nodiscard]] std::vector<float> RandomVector(std::size_t dimension, Rng& rng,
                                              Distribution& distribution) {
  std::vector<float> values(dimension);
  for (float& value : values) {
    value = distribution(rng);
  }
  return values;
}

// Recall@k of an approximate result against the exact one: the fraction of the
// exact top-k that the approximate search also returned. This is the metric
// SPEC 14 gates HNSW on, so it is defined once, here, rather than in whichever
// test happens to need it.
[[nodiscard]] double RecallAtK(std::span<const ScoredRow> exact,
                               std::span<const ScoredRow> approximate,
                               std::size_t k);

}  // namespace vectorlite
