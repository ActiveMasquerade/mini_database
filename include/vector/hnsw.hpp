// include/vector/hnsw.hpp
//
// Hierarchical Navigable Small World graphs (SPEC 14 phase 2).
//
// Exact search reads every vector, which is why `vector_search_latency` in
// SPEC 23 is dominated by page reads rather than by arithmetic. HNSW replaces
// that with a graph walk that touches a few hundred candidates instead of
// tens of thousands, at the cost of being approximate — which is why SPEC 14
// gates it: it may only become the default once `vector_search_recall_at_10`
// is at least 0.95 against the exact baseline on the standard 10k x 384
// corpus. `RecallAtK` in vector_index.hpp is that measurement, and the
// benchmark publishes it.
//
// The index lives in memory and is built from a scan (RFC 0007). It is not
// persisted to `PageType::kVector` pages in v1: an on-disk graph has to survive
// crash recovery like any other page, and a wrong answer from a stale graph is
// far harder to notice than a wrong answer from a stale row. Building it takes
// one pass over data the engine can always regenerate it from.
//
// Vectors are stored normalized, so cosine distance is `1 - dot` and the search
// never computes a square root. A zero vector has no direction and keeps
// distance 1 from everything, matching CosineDistanceWithNorm.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "common/result.hpp"
#include "vector/vector_index.hpp"

namespace vectorlite {

// Defaults chosen by measurement on the SPEC 23 corpus (10k x 384), not by
// copying a paper: they are the cheapest combination that clears SPEC 14's
// recall@10 >= 0.95 gate with margin, reaching 0.99 while touching about a
// sixth of the corpus. Raising ef_construction to 800 buys nothing ef_search
// does not buy more cheaply.
struct HnswParameters {
  // Neighbours kept per node per layer. Layer 0 keeps twice this, which is
  // where almost all of the searching happens.
  std::size_t m = 32;
  // Candidate list width while building. Higher builds a better graph slowly.
  std::size_t ef_construction = 200;
  // Candidate list width while searching. This is the recall/latency dial, and
  // the one a caller might reasonably want to move per query.
  std::size_t ef_search = 300;
  // Layer assignment is randomized; a fixed seed makes a build reproducible,
  // which a recall threshold in CI requires.
  std::uint64_t seed = 0x9E37'79B9'7F4A'7C15ULL;
};

class HnswIndex {
 public:
  HnswIndex(std::size_t dimension, HnswParameters parameters = {});

  // Adds one vector. Incremental by construction — SPEC 14 names that as the
  // reason for choosing HNSW over a partitioning index — so a caller may
  // interleave adds and searches.
  [[nodiscard]] Status Add(std::vector<std::byte> key,
                           std::span<const float> vector);

  // The `k` nearest by cosine distance, ascending. `ef` overrides the
  // configured search width; it is clamped up to `k`, since a candidate list
  // narrower than the answer cannot fill it.
  [[nodiscard]] Result<std::vector<ScoredRow>> Search(
      std::span<const float> query, std::size_t k, std::size_t ef = 0) const;

  [[nodiscard]] std::size_t size() const noexcept { return keys_.size(); }
  [[nodiscard]] std::size_t dimension() const noexcept { return dimension_; }
  [[nodiscard]] const HnswParameters& parameters() const noexcept {
    return parameters_;
  }
  [[nodiscard]] std::size_t layer_count() const noexcept {
    return keys_.empty() ? 0 : top_layer_ + 1;
  }

  // Distance computations performed by the last Search. The whole point of the
  // index is that this is far below size(), and it is the only way to observe
  // that from outside without timing anything.
  [[nodiscard]] std::size_t last_search_distance_count() const noexcept {
    return last_search_distances_;
  }

 private:
  using NodeId = std::uint32_t;

  struct Neighbour {
    float distance = 0.0F;
    NodeId node = 0;
  };

  [[nodiscard]] std::span<const float> VectorAt(NodeId node) const;
  [[nodiscard]] float Distance(std::span<const float> query, NodeId node) const;

  // Walks one layer greedily, replacing the entry point whenever a neighbour is
  // closer. Used for the layers above the one being inserted into, where only
  // the single best node matters.
  [[nodiscard]] NodeId GreedyDescend(std::span<const float> query, NodeId entry,
                                     std::size_t layer) const;

  // The paper's SEARCH-LAYER: a best-first walk keeping the `ef` closest nodes
  // found so far. Returns them ascending by distance.
  [[nodiscard]] std::vector<Neighbour> SearchLayer(std::span<const float> query,
                                                   NodeId entry, std::size_t ef,
                                                   std::size_t layer) const;

  // The paper's heuristic neighbour selection: a candidate is kept only if it
  // is closer to the new node than to any neighbour already kept. Taking the
  // `m` nearest instead builds clusters of mutually-close nodes that the search
  // cannot escape, which costs recall exactly where it is hardest to get.
  [[nodiscard]] std::vector<Neighbour> SelectNeighbours(
      std::vector<Neighbour> candidates, std::size_t m) const;

  void Connect(NodeId node, const std::vector<Neighbour>& neighbours,
               std::size_t layer);

  [[nodiscard]] std::size_t MaxDegree(std::size_t layer) const noexcept {
    return layer == 0 ? parameters_.m * 2 : parameters_.m;
  }

  [[nodiscard]] std::size_t RandomLayer();

  std::size_t dimension_;
  HnswParameters parameters_;

  // One contiguous buffer rather than a vector per node: a graph walk touches
  // scattered nodes, and an indirection per candidate would add a cache miss to
  // every distance computation.
  std::vector<float> vectors_;
  std::vector<std::vector<std::byte>> keys_;
  // node -> layer -> neighbours.
  std::vector<std::vector<std::vector<NodeId>>> links_;

  NodeId entry_point_ = 0;
  std::size_t top_layer_ = 0;
  std::uint64_t rng_state_;

  // Visited marking by generation stamp, so a search costs no allocation and no
  // clearing pass.
  mutable std::vector<std::uint32_t> visited_;
  mutable std::uint32_t visit_generation_ = 0;
  mutable std::size_t last_search_distances_ = 0;
};

}  // namespace vectorlite
