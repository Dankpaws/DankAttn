#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace dankattn::qsa {
// Decide once per dispatch. Never grow short-row scratch just to check
// whether a long-row packing path should run.
constexpr uint32_t min_blocks = 8192;
constexpr bool use_compact(bool decode, uint32_t rows, uint32_t first_blocks, uint32_t threshold) {
  return !decode && rows >= 128 && threshold != 0 && first_blocks >= threshold;
}

struct ScorePlan { uint32_t stride, rows; };

// A negative request selects the automatic byte budget. Kernels address
// [row][block] with stride <= blocks. Apply the budget to the allocation,
// including its spare words, and let plan() align rows at the live stride.
constexpr size_t default_score_words = (size_t(512) << 20) / sizeof(float);
constexpr size_t score_words(uint32_t tile, uint32_t decode, uint32_t blocks, int requested) {
  const uint32_t minimum = std::min(tile, std::max(decode, 16u));
  const size_t padded = size_t(blocks) + 1;
  if (requested >= 0) {
    const uint32_t rows = requested ? std::clamp(uint32_t(requested), minimum, tile) : tile;
    return size_t(rows) * padded;
  }
  return std::max(size_t(minimum) * blocks, std::min(size_t(tile) * padded, default_score_words));
}

// Each SIMD tile reads 16/inh query rows. Align every slab base to 16
// rows, and round up the live block stride to a score tile when possible.
// The caller provides at least 16 full rows whenever sub-batching is on.
inline ScorePlan plan(uint32_t m, uint32_t blocks, uint32_t live, size_t words) {
  if (!live || !words || size_t(m) * blocks <= words) return {blocks, m};
  const uint32_t stride = std::min(blocks, (live + 127u) / 128u * 128u);
  const size_t rows = words / stride;
  return {stride, rows >= m ? m : uint32_t(rows / 16 * 16)};
}
}  // namespace dankattn::qsa
