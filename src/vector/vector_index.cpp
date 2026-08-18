#include "vector/vector_index.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <utility>

namespace vectorlite {
namespace {

// Orders the heap so the *worst* (largest distance) candidate is on top, which
// is the one a better candidate displaces. The key tie-break keeps the order
// total, so results do not depend on the order the corpus was scanned in.
struct WorstFirst {
  [[nodiscard]] bool operator()(const ScoredRow& lhs,
                                const ScoredRow& rhs) const {
    if (lhs.distance != rhs.distance) {
      return lhs.distance < rhs.distance;
    }
    return lhs.key < rhs.key;
  }
};

}  // namespace

void TopKCollector::Offer(std::span<const std::byte> key, float distance) {
  if (k_ == 0) {
    return;
  }
  ScoredRow candidate{std::vector<std::byte>(key.begin(), key.end()), distance};

  if (heap_.size() < k_) {
    heap_.push_back(std::move(candidate));
    std::push_heap(heap_.begin(), heap_.end(), WorstFirst{});
    return;
  }
  // Strictly better than the current worst, so an equal distance does not
  // churn the heap for no gain.
  if (!WorstFirst{}(candidate, heap_.front())) {
    return;
  }
  std::pop_heap(heap_.begin(), heap_.end(), WorstFirst{});
  heap_.back() = std::move(candidate);
  std::push_heap(heap_.begin(), heap_.end(), WorstFirst{});
}

float TopKCollector::worst_distance() const noexcept {
  if (heap_.size() < k_) {
    return std::numeric_limits<float>::infinity();
  }
  return heap_.empty() ? std::numeric_limits<float>::infinity()
                       : heap_.front().distance;
}

std::vector<ScoredRow> TopKCollector::Take() {
  std::vector<ScoredRow> results = std::move(heap_);
  heap_.clear();
  std::ranges::sort(results, WorstFirst{});
  return results;
}

ExactVectorSearch::ExactVectorSearch(std::span<const float> query,
                                     std::size_t k)
    : query_(query),
      query_norm_(std::sqrt(SquaredNorm(query))),
      collector_(k) {}

void ExactVectorSearch::Consider(std::span<const std::byte> key,
                                 std::span<const float> candidate) {
  ++considered_;
  if (candidate.size() != query_.size()) {
    // A dimension mismatch means the row does not belong to this column, which
    // the schema already prevents; skipping is the safe reading and keeps the
    // hot path free of an error channel.
    return;
  }
  collector_.Offer(key, CosineDistanceWithNorm(candidate, query_, query_norm_));
}

double RecallAtK(std::span<const ScoredRow> exact,
                 std::span<const ScoredRow> approximate, std::size_t k) {
  const std::size_t limit = std::min(k, exact.size());
  if (limit == 0) {
    return 1.0;
  }

  std::set<std::vector<std::byte>> found;
  for (std::size_t i = 0; i < std::min(k, approximate.size()); ++i) {
    found.insert(approximate[i].key);
  }

  std::size_t hits = 0;
  for (std::size_t i = 0; i < limit; ++i) {
    if (found.contains(exact[i].key)) {
      ++hits;
    }
  }
  return static_cast<double>(hits) / static_cast<double>(limit);
}

}  // namespace vectorlite
