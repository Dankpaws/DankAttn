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
