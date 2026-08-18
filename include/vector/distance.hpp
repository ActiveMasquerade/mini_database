// include/vector/distance.hpp
//
// Vector distance kernels (SPEC 14 phase 1).
//
// These operate on plain float spans and know nothing about pages, rows, or
// the catalog. That is deliberate: it keeps the numerics testable against
// hand-computed fixtures (SPEC 18) and leaves the M10 optimization work
// confined to one file with an existing correctness baseline behind it
// (SPEC 22.8).
//
// Cosine *distance* is `1 - cosine_similarity`, so it lies in [0, 2] and
// smaller is more similar — which makes "nearest" and "smallest" the same
// direction and lets top-K use one comparator.

#pragma once

#include <cstddef>
#include <span>

namespace vectorlite {

// Preconditions: equal sizes. The caller checks that; the schema guarantees it
// for stored vectors, so re-checking per candidate would cost a branch on the
// hot path.
[[nodiscard]] float DotProduct(std::span<const float> lhs,
                               std::span<const float> rhs) noexcept;

// The portable reference implementation, always available whatever the build
// selected. It exists so a test can hold the vectorized kernel against
// something known-correct on the machine that is running it (SPEC 22.8): a
// hand-computed fixture proves the scalar path, and this proves the rest agree
// with it over inputs no fixture would cover.
[[nodiscard]] float ScalarDotProduct(std::span<const float> lhs,
                                     std::span<const float> rhs) noexcept;

[[nodiscard]] float SquaredNorm(std::span<const float> values) noexcept;

// Cosine similarity in [-1, 1]. A zero-norm vector has no direction, so
// similarity against one is defined as 0 rather than NaN — that keeps a
// degenerate row sortable and last instead of poisoning the comparator.
[[nodiscard]] float CosineSimilarity(std::span<const float> lhs,
                                     std::span<const float> rhs) noexcept;

[[nodiscard]] float CosineDistance(std::span<const float> lhs,
                                   std::span<const float> rhs) noexcept;

// Cosine distance against a vector whose norm the caller already has. A query
// vector's norm is constant across a scan, so hoisting it out turns three
// accumulations per candidate into two.
[[nodiscard]] float CosineDistanceWithNorm(std::span<const float> candidate,
                                           std::span<const float> query,
                                           float query_norm) noexcept;

// Which kernel the build selected, for the benchmark report and so a test can
// assert the vectorized path is actually being exercised rather than silently
// falling back.
[[nodiscard]] const char* DistanceKernelName() noexcept;

}  // namespace vectorlite
