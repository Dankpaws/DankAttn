#pragma once
#include <algorithm>
#include <cstdint>

namespace dankattn::qwen_pf {
// Remaining rows are outside this feed call. A whole ring of later
// commits overwrites every slot, even when the initial position wraps.
constexpr bool overwrite_ring(uint64_t remaining, uint32_t window) {
  return window != 0 && remaining >= window;
}
// A wrapped draft ring no longer contains the window ending at an older
// checkpoint. Leave enough real prompt rows to overwrite the entire ring.
constexpr bool ring_survives(uint32_t written, uint32_t target, uint32_t cap) {
  return written == target || (target < written && written <= cap);
}
constexpr uint32_t rewind_limit(uint32_t newest, uint32_t feed_end, uint32_t window,
                                bool synced, uint32_t written, uint32_t capacity) {
  if (synced && ring_survives(written, newest, capacity)) return newest;
  return window && feed_end >= window ? std::min(newest, feed_end - window) : 0;
}
constexpr bool need_last(uint64_t remaining, bool speculative, bool df2) {
  return !remaining || (speculative && !df2);
}

// A late fork can skip only whole prefill tiles. Keep the sampling anchor
// and, for DF2, enough real prompt rows to rebuild the entire draft window.
// Plain MTP has no bounded window and cannot borrow a target-only checkpoint.
constexpr uint32_t fork_limit(uint32_t prompt, bool spec, bool df2, uint32_t window, uint32_t mp) {
  if (spec && (!df2 || !window)) return 0;
  const uint32_t keep = spec ? window : 1u;
  return prompt > keep ? (prompt - keep) / mp * mp : 0;
}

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
