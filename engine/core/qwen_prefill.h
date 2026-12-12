#pragma once
#include <algorithm>
#include <cstdint>

namespace dankattn::qwen_pf {
// Keep each cut inside one natural Model::feed step. Align intermediate
// cuts for 32-row GDN tiles. A tiny remainder would use a different GDN
// path (under 64), or even the decode path (under VMAX+1).
struct Slice { uint32_t rows, full_rows; };
constexpr Slice slice(uint32_t pos, uint32_t total, uint32_t limit, uint32_t mp, uint32_t start = 0) {
  const uint32_t left = std::min(total - pos, mp - pos % mp);
  const uint32_t step = std::max(64u, limit / 32u * 32u);
  // If a cut leaves a tiny tail, move the cut back to the preceding
  // complete tile. Below 128 rows only an unsplit step is safe.
  const uint32_t rows = left <= step || left < 128 ? left : std::min(step, (left - 64u) / 32u * 32u);
  return {rows, pos + left - std::max(start, pos - pos % mp)};
}
}  // namespace dankattn::qwen_pf
