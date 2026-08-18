#include "vector/distance.hpp"

#include <cmath>
#include <cstddef>

#if defined(__x86_64__) || defined(_M_X64)
#define VECTORLITE_X86 1
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
#define VECTORLITE_NEON 1
#include <arm_neon.h>
#endif

namespace vectorlite {
namespace {

// Four independent accumulators rather than one. Floating-point addition is not
// associative, so a compiler may not reorder a single-accumulator loop into
// independent chains on its own; writing the chains out lets the adds pipeline
// and gives the vectorizer something to widen.
constexpr std::size_t kUnroll = 4;

// The scalar kernel is not dead code once a vector kernel exists: it is the
// reference the vector kernels are tested against (SPEC 22.8 wants a correct
// baseline to compare with), and it is what runs on a machine without the
// instruction set.
float ScalarDot(const float* lhs, const float* rhs, std::size_t size) noexcept {
  const std::size_t body = size - (size % kUnroll);
  float a0 = 0.0F;
  float a1 = 0.0F;
  float a2 = 0.0F;
  float a3 = 0.0F;
  for (std::size_t i = 0; i < body; i += kUnroll) {
    a0 += lhs[i] * rhs[i];
    a1 += lhs[i + 1] * rhs[i + 1];
    a2 += lhs[i + 2] * rhs[i + 2];
    a3 += lhs[i + 3] * rhs[i + 3];
  }
  float total = (a0 + a1) + (a2 + a3);
  for (std::size_t i = body; i < size; ++i) {
    total += lhs[i] * rhs[i];
  }
  return total;
}

#if defined(VECTORLITE_X86)

// Written with target attributes and selected at run time rather than compiled
// in with -mavx2. The CI matrix builds one binary per platform and runs it on
// whatever the runner provides, and SPEC 23's benchmark numbers are only
// comparable if the binary is the same one everywhere; baking AVX2 into the
// whole translation unit would either crash on an older runner or force the
// build to target the oldest one.

__attribute__((target("avx2,fma"))) float Avx2Dot(const float* lhs,
                                                  const float* rhs,
                                                  std::size_t size) noexcept {
  // Two accumulators for the same reason the scalar kernel has four: one FMA
  // chain would serialize on its own latency.
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 16 <= size; i += 16) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(lhs + i), _mm256_loadu_ps(rhs + i),
                           acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(lhs + i + 8),
                           _mm256_loadu_ps(rhs + i + 8), acc1);
  }
  for (; i + 8 <= size; i += 8) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(lhs + i), _mm256_loadu_ps(rhs + i),
                           acc0);
  }

  const __m256 sum = _mm256_add_ps(acc0, acc1);
  const __m128 folded =
      _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
  const __m128 pairs = _mm_add_ps(folded, _mm_movehl_ps(folded, folded));
  const __m128 single = _mm_add_ss(pairs, _mm_shuffle_ps(pairs, pairs, 1));
  float total = _mm_cvtss_f32(single);

  for (; i < size; ++i) {
    total += lhs[i] * rhs[i];
  }
  return total;
}

__attribute__((target("sse2"))) float SseDot(const float* lhs, const float* rhs,
                                             std::size_t size) noexcept {
  __m128 acc0 = _mm_setzero_ps();
  __m128 acc1 = _mm_setzero_ps();
  std::size_t i = 0;
  for (; i + 8 <= size; i += 8) {
    acc0 = _mm_add_ps(acc0,
                      _mm_mul_ps(_mm_loadu_ps(lhs + i), _mm_loadu_ps(rhs + i)));
    acc1 = _mm_add_ps(
        acc1, _mm_mul_ps(_mm_loadu_ps(lhs + i + 4), _mm_loadu_ps(rhs + i + 4)));
  }
  for (; i + 4 <= size; i += 4) {
    acc0 = _mm_add_ps(acc0,
                      _mm_mul_ps(_mm_loadu_ps(lhs + i), _mm_loadu_ps(rhs + i)));
  }

  const __m128 sum = _mm_add_ps(acc0, acc1);
  const __m128 pairs = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
  const __m128 single = _mm_add_ss(pairs, _mm_shuffle_ps(pairs, pairs, 1));
  float total = _mm_cvtss_f32(single);

  for (; i < size; ++i) {
    total += lhs[i] * rhs[i];
  }
  return total;
}

#elif defined(VECTORLITE_NEON)

// NEON is part of the arm64 baseline, so there is nothing to detect: any
// machine that runs this binary has it.
float NeonDot(const float* lhs, const float* rhs, std::size_t size) noexcept {
  float32x4_t acc0 = vdupq_n_f32(0.0F);
  float32x4_t acc1 = vdupq_n_f32(0.0F);
  std::size_t i = 0;
  for (; i + 8 <= size; i += 8) {
    acc0 = vfmaq_f32(acc0, vld1q_f32(lhs + i), vld1q_f32(rhs + i));
    acc1 = vfmaq_f32(acc1, vld1q_f32(lhs + i + 4), vld1q_f32(rhs + i + 4));
  }
  for (; i + 4 <= size; i += 4) {
    acc0 = vfmaq_f32(acc0, vld1q_f32(lhs + i), vld1q_f32(rhs + i));
  }
  float total = vaddvq_f32(vaddq_f32(acc0, acc1));
  for (; i < size; ++i) {
    total += lhs[i] * rhs[i];
  }
  return total;
}

#endif

using DotKernel = float (*)(const float*, const float*, std::size_t) noexcept;

struct Selection {
  DotKernel dot = nullptr;
  const char* name = "scalar-unrolled-x4";
};

// Chosen once, at static-initialization time, rather than per call: the branch
// is trivial but the indirect call it replaces is not, and a per-call
// `__builtin_cpu_supports` would dominate a 384-element dot product.
Selection SelectKernel() noexcept {
#if defined(VECTORLITE_X86)
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
    return {&Avx2Dot, "avx2-fma"};
  }
  if (__builtin_cpu_supports("sse2")) {
    return {&SseDot, "sse2"};
  }
#elif defined(VECTORLITE_NEON)
  return {&NeonDot, "neon"};
#endif
  return {&ScalarDot, "scalar-unrolled-x4"};
}

const Selection& Kernel() noexcept {
  static const Selection selection = SelectKernel();
  return selection;
}

}  // namespace

float DotProduct(std::span<const float> lhs,
                 std::span<const float> rhs) noexcept {
  return Kernel().dot(lhs.data(), rhs.data(), lhs.size());
}

float ScalarDotProduct(std::span<const float> lhs,
                       std::span<const float> rhs) noexcept {
  return ScalarDot(lhs.data(), rhs.data(), lhs.size());
}

float SquaredNorm(std::span<const float> values) noexcept {
  return DotProduct(values, values);
}

float CosineSimilarity(std::span<const float> lhs,
                       std::span<const float> rhs) noexcept {
  const float norm_product = std::sqrt(SquaredNorm(lhs) * SquaredNorm(rhs));
  if (norm_product == 0.0F) {
    return 0.0F;
  }
  return DotProduct(lhs, rhs) / norm_product;
}

float CosineDistance(std::span<const float> lhs,
                     std::span<const float> rhs) noexcept {
  return 1.0F - CosineSimilarity(lhs, rhs);
}

float CosineDistanceWithNorm(std::span<const float> candidate,
                             std::span<const float> query,
                             float query_norm) noexcept {
  const float candidate_norm = std::sqrt(SquaredNorm(candidate));
  const float norm_product = candidate_norm * query_norm;
  if (norm_product == 0.0F) {
    return 1.0F;
  }
  return 1.0F - (DotProduct(candidate, query) / norm_product);
}

const char* DistanceKernelName() noexcept { return Kernel().name; }

}  // namespace vectorlite
