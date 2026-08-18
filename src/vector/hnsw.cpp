#include "vector/hnsw.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "common/result.hpp"
#include "vector/distance.hpp"

namespace vectorlite {
namespace {

// Closest first, for the frontier of a best-first walk.
struct Nearer {
  bool operator()(const std::pair<float, std::uint32_t>& lhs,
                  const std::pair<float, std::uint32_t>& rhs) const noexcept {
    return lhs.first > rhs.first;
  }
};

// Farthest first, so the worst of the `ef` best is the one that gets evicted.
struct Farther {
  bool operator()(const std::pair<float, std::uint32_t>& lhs,
                  const std::pair<float, std::uint32_t>& rhs) const noexcept {
    return lhs.first < rhs.first;
  }
};

using Frontier =
    std::priority_queue<std::pair<float, std::uint32_t>,
                        std::vector<std::pair<float, std::uint32_t>>, Nearer>;
using Best =
    std::priority_queue<std::pair<float, std::uint32_t>,
                        std::vector<std::pair<float, std::uint32_t>>, Farther>;

// splitmix64: a small, fast generator with no state beyond a word. The layer
// assignment only needs uniform doubles, and carrying a std::mt19937_64 into
// the index would make an HnswIndex 2.5 KB larger for no benefit.
std::uint64_t NextRandom(std::uint64_t& state) noexcept {
  state += 0x9E37'79B9'7F4A'7C15ULL;
  std::uint64_t z = state;
  z = (z ^ (z >> 30)) * 0xBF58'476D'1CE4'E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D0'49BB'1331'11EBULL;
  return z ^ (z >> 31);
}

double NextUnit(std::uint64_t& state) noexcept {
  // 53 bits, the most a double represents exactly, mapped to (0, 1].
  const std::uint64_t bits = (NextRandom(state) >> 11) + 1;
  return static_cast<double>(bits) / static_cast<double>(1ULL << 53);
}

}  // namespace

HnswIndex::HnswIndex(std::size_t dimension, HnswParameters parameters)
    : dimension_(dimension),
      parameters_(parameters),
      rng_state_(parameters.seed) {
  if (parameters_.m == 0) {
    parameters_.m = 1;
  }
  if (parameters_.ef_construction < parameters_.m) {
    parameters_.ef_construction = parameters_.m;
  }
}

std::span<const float> HnswIndex::VectorAt(NodeId node) const {
  return std::span<const float>(vectors_).subspan(
      static_cast<std::size_t>(node) * dimension_, dimension_);
}

float HnswIndex::Distance(std::span<const float> query, NodeId node) const {
  ++last_search_distances_;
  // Both sides are stored normalized, so this is exactly cosine distance and
  // costs one dot product rather than three plus two square roots.
  return 1.0F - DotProduct(query, VectorAt(node));
}

std::size_t HnswIndex::RandomLayer() {
  // The paper's exponentially decaying assignment with mL = 1/ln(M): the
  // expected number of nodes at layer l falls by a factor of M each level, so
  // the top layer holds a handful of nodes and the descent through it is short.
  const double scale =
      1.0 / std::log(static_cast<double>(parameters_.m) + 1e-9);
  const double sample = -std::log(NextUnit(rng_state_)) * scale;
  // Capped so one unlucky draw cannot allocate a tower of empty layers.
  constexpr double kMaxLayer = 32.0;
  return static_cast<std::size_t>(std::min(std::floor(sample), kMaxLayer));
}

Status HnswIndex::Add(std::vector<std::byte> key,
                      std::span<const float> vector) {
  if (vector.size() != dimension_) {
    return MakeError(ErrorCode::kTypeMismatch,
                     "vector of dimension " + std::to_string(vector.size()) +
                         " does not match the index's " +
                         std::to_string(dimension_));
  }

  const auto node = static_cast<NodeId>(keys_.size());
  const std::size_t layer = RandomLayer();

  // Normalize on the way in. Every later distance is then one dot product, and
  // a zero vector stays zero — its distance to everything is 1, which is what
  // "no direction" means for cosine.
  const float norm = std::sqrt(SquaredNorm(vector));
  vectors_.reserve(vectors_.size() + dimension_);
  for (const float component : vector) {
    vectors_.push_back(norm == 0.0F ? 0.0F : component / norm);
  }
  keys_.push_back(std::move(key));
  links_.emplace_back(layer + 1);
  visited_.push_back(0);

  if (keys_.size() == 1) {
    entry_point_ = node;
    top_layer_ = layer;
    return Ok();
  }

  const std::span<const float> query = VectorAt(node);
  NodeId current = entry_point_;

  // Above the new node's own top layer there is nothing to link, so the descent
  // only needs the single closest node to start the next layer from.
  for (std::size_t level = top_layer_; level > layer; --level) {
    current = GreedyDescend(query, current, level);
  }

  const std::size_t start = std::min(layer, top_layer_);
  for (std::size_t level = start + 1; level-- > 0;) {
    std::vector<Neighbour> candidates =
        SearchLayer(query, current, parameters_.ef_construction, level);
    if (!candidates.empty()) {
      current = candidates.front().node;
    }
    const std::vector<Neighbour> chosen =
        SelectNeighbours(std::move(candidates), MaxDegree(level));
    Connect(node, chosen, level);
  }

  if (layer > top_layer_) {
    top_layer_ = layer;
    entry_point_ = node;
  }
  return Ok();
}

void HnswIndex::Connect(NodeId node, const std::vector<Neighbour>& neighbours,
                        std::size_t layer) {
  for (const Neighbour& neighbour : neighbours) {
    links_[node][layer].push_back(neighbour.node);
    links_[neighbour.node][layer].push_back(node);

    // The reverse link may push a neighbour over its degree limit. Re-selecting
    // from its full list, rather than dropping the newest link, is what keeps
    // the graph navigable: the link worth losing is the redundant one, not the
    // most recent one.
    std::vector<NodeId>& list = links_[neighbour.node][layer];
    if (list.size() <= MaxDegree(layer)) {
      continue;
    }
    const std::span<const float> centre = VectorAt(neighbour.node);
    std::vector<Neighbour> candidates;
    candidates.reserve(list.size());
    for (const NodeId other : list) {
      candidates.push_back(Neighbour{Distance(centre, other), other});
    }
    std::ranges::sort(candidates, {}, &Neighbour::distance);
    const std::vector<Neighbour> kept =
        SelectNeighbours(std::move(candidates), MaxDegree(layer));
    list.clear();
    for (const Neighbour& keep : kept) {
      list.push_back(keep.node);
    }
  }
}

HnswIndex::NodeId HnswIndex::GreedyDescend(std::span<const float> query,
                                           NodeId entry,
                                           std::size_t layer) const {
  NodeId current = entry;
  float best = Distance(query, current);
  bool improved = true;
  while (improved) {
    improved = false;
    for (const NodeId neighbour : links_[current][layer]) {
      const float distance = Distance(query, neighbour);
      if (distance < best) {
        best = distance;
        current = neighbour;
        improved = true;
      }
    }
  }
  return current;
}

std::vector<HnswIndex::Neighbour> HnswIndex::SearchLayer(
    std::span<const float> query, NodeId entry, std::size_t ef,
    std::size_t layer) const {
  ++visit_generation_;
  if (visit_generation_ == 0) {
    // Wrapped: every stamp would look visited, so start the epochs over.
    std::ranges::fill(visited_, 0);
    visit_generation_ = 1;
  }

  Frontier frontier;
  Best best;
  const float entry_distance = Distance(query, entry);
  frontier.emplace(entry_distance, entry);
  best.emplace(entry_distance, entry);
  visited_[entry] = visit_generation_;

  while (!frontier.empty()) {
    const auto [distance, node] = frontier.top();
    // Everything left in the frontier is at least this far away, so once it is
    // worse than the worst kept candidate the walk can stop.
    if (best.size() >= ef && distance > best.top().first) {
      break;
    }
    frontier.pop();

    for (const NodeId neighbour : links_[node][layer]) {
      if (visited_[neighbour] == visit_generation_) {
        continue;
      }
      visited_[neighbour] = visit_generation_;
      const float neighbour_distance = Distance(query, neighbour);
      if (best.size() < ef || neighbour_distance < best.top().first) {
        frontier.emplace(neighbour_distance, neighbour);
        best.emplace(neighbour_distance, neighbour);
        if (best.size() > ef) {
          best.pop();
        }
      }
    }
  }

  std::vector<Neighbour> results;
  results.reserve(best.size());
  while (!best.empty()) {
    results.push_back(Neighbour{best.top().first, best.top().second});
    best.pop();
  }
  // The heap yields farthest first, so reversing gives ascending order.
  std::ranges::reverse(results);
  return results;
}

std::vector<HnswIndex::Neighbour> HnswIndex::SelectNeighbours(
    std::vector<Neighbour> candidates, std::size_t m) const {
  if (candidates.size() <= m) {
    return candidates;
  }

  std::vector<Neighbour> kept;
  kept.reserve(m);
  for (const Neighbour& candidate : candidates) {
    if (kept.size() >= m) {
      break;
    }
    // Keep it only if it is closer to the query than to anything already kept.
    // A candidate that is nearer an existing neighbour than the query is
    // reachable through that neighbour, so the link would add reach the graph
    // already has while using up one of the node's few slots.
    const std::span<const float> candidate_vector = VectorAt(candidate.node);
    bool dominated = false;
    for (const Neighbour& existing : kept) {
      if (Distance(candidate_vector, existing.node) < candidate.distance) {
        dominated = true;
        break;
      }
    }
    if (!dominated) {
      kept.push_back(candidate);
    }
  }

  // The heuristic can be too strict on a clustered corpus and leave a node with
  // almost no links. Backfilling with the nearest rejected candidates keeps the
  // degree up, which matters more than purity for recall.
  for (const Neighbour& candidate : candidates) {
    if (kept.size() >= m) {
      break;
    }
    const bool already = std::ranges::any_of(
        kept, [&](const Neighbour& n) { return n.node == candidate.node; });
    if (!already) {
      kept.push_back(candidate);
    }
  }
  return kept;
}

Result<std::vector<ScoredRow>> HnswIndex::Search(std::span<const float> query,
                                                 std::size_t k,
                                                 std::size_t ef) const {
  if (query.size() != dimension_) {
    return MakeError(ErrorCode::kTypeMismatch,
                     "query of dimension " + std::to_string(query.size()) +
                         " does not match the index's " +
                         std::to_string(dimension_));
  }
  last_search_distances_ = 0;
  if (keys_.empty() || k == 0) {
    return std::vector<ScoredRow>{};
  }

  // The query is normalized once here for the same reason stored vectors are:
  // it makes every distance in the walk a bare dot product.
  std::vector<float> normalized(query.begin(), query.end());
  const float norm = std::sqrt(SquaredNorm(normalized));
  if (norm != 0.0F) {
    for (float& component : normalized) {
      component /= norm;
    }
  }

  NodeId current = entry_point_;
  for (std::size_t level = top_layer_; level > 0; --level) {
    current = GreedyDescend(normalized, current, level);
  }

  const std::size_t width = std::max(k, ef == 0 ? parameters_.ef_search : ef);
  std::vector<Neighbour> found = SearchLayer(normalized, current, width, 0);
  if (found.size() > k) {
    found.resize(k);
  }

  std::vector<ScoredRow> results;
  results.reserve(found.size());
  for (const Neighbour& neighbour : found) {
    results.push_back(ScoredRow{keys_[neighbour.node], neighbour.distance});
  }
  return results;
}

}  // namespace vectorlite
