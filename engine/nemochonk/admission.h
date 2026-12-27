#pragma once
#include "config.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstddef>

namespace nemochonk {

// Conservative Banker's test in page units. A grant covers the entire prompt
// (including not-yet-executed prefill) and the next decode/verification span.
// Charge shared pages once per reader: no credit for a prefix that can be
// evicted, remounted or copied on write. Grants never shrink on a draft miss.
template<size_t N> struct PageBudget {
  struct Claim { uint32_t granted = 0, limit = 0; };
  uint32_t capacity;
  std::array<Claim,N> claims{};

  bool reserve(size_t lane, uint32_t pages, uint32_t limit) {
    auto& current = claims[lane];
    if (pages > limit || limit > capacity) return false;
    if (current.granted >= pages && current.limit == limit) return true;
    auto order = claims;
    order[lane] = {pages, limit};
    uint32_t free = capacity;
    for (auto c : order) {
      if (c.granted > free) return false;
      free -= c.granted;
    }
    // Try to finish the request with least additional need first. Releasing
    // its grant can only help subsequent requests. No physical eviction or
    // replay is required, even if every request uses its full output limit.
    auto need = [](Claim c) { return c.limit - c.granted; };
    std::sort(order.begin(), order.end(), [&](Claim a, Claim b) { return need(a) < need(b); });
    for (auto c : order) {
      if (need(c) > free) return false;
      free += c.granted;
    }
    current = {pages, limit};
    return true;
  }
  void release(size_t lane) { claims[lane] = {}; }
};

// Lossless anti-thrash admission cap (independent of Banker's PageBudget<N>).
// Bounds concurrent active lanes and active prefills, optionally prioritizes
// warm prefix hits among the first 4 FIFO eligible text requests (bounded by
// 3 bypasses or aged head), and applies hysteresis when pool occupancy spikes
// or warm cache hit rate collapses.
struct AdmissionCap {
  unsigned lanes = 1, prefill = 1;
  bool adaptive = false, priority = false;
  unsigned skips = 0, samples = 0, hits = 0;
  bool warm = false, slump = false, tight = false;

  constexpr void observe(bool hit) {
    hits += hit ? 1u : 0u;
    if (++samples != 8) return;
    if (hits >= 5) { warm = true; slump = false; }
    else if (warm && hits <= 2) slump = true;
    samples = hits = 0;
  }

  constexpr bool slow() const { return adaptive && (tight || slump); }

  constexpr bool allow(unsigned busy, unsigned filling,
                       uint64_t granted, uint32_t total) {
    if (adaptive && total) {
      if (100ull * granted >= 85ull * total) tight = true;
      else if (100ull * granted <= 65ull * total) tight = false;
    }
    const bool throttled = slow();
    const unsigned lane_cap = std::max(1u, throttled ? (lanes + 1u) / 2u : lanes);
    const unsigned pf_cap = std::max(1u, throttled ? 1u : prefill);
    return busy < lane_cap && filling < pf_cap;
  }

  // n >= 1. Candidates are lane-compatible and FIFO ordered.
  template<class Hit>
  constexpr size_t pick(size_t n, bool aged, Hit hit) const {
    if (priority && !aged && skips < 3 && n > 1) {
      const size_t limit = std::min<size_t>(n, 4);
      for (size_t i = 0; i < limit; ++i)
        if (hit(i)) return i;
    }
    return 0;
  }

  constexpr void committed(size_t offset) {
    skips = offset ? skips + 1u : 0u;
  }
};

// Interleaving can split a solo prefill tile, but must keep its arithmetic.
// Rows in a wide tile use prefill kernels. A real final 1..MAXM rows use
// verification kernels, whose accumulation and rounding differ. Preserve
// that boundary even if the last decoding peer leaves during prefill.
inline constexpr size_t prefill_slice(size_t remaining, size_t target, size_t tail,
                                      size_t maximum, size_t consumed) {
  const size_t window = std::min(remaining, maximum - consumed % maximum);
  if (window <= target || window - target <= tail) return window;
  // A hard slice limit cannot absorb the tail. Leave both pieces wide
  // even if the decoder reserves a final token (TAIL_FOLD=0). The serving
  // target is at least 64. Moving two fragments preserves its alignment.
  if (window - target <= MAXM + 1 && target >= 4 * MAXM) return target - 2 * MAXM;
  return target;
}

// A fork inside a wide tile must leave a wide launch on both sides.
// Preserve full-tile cuts, including before a genuine verifier-sized tail.
// If the fork is too close to the start of a tile, share up to its start.
inline constexpr size_t prefill_fork(size_t common, size_t shorter, size_t origin,
                                     size_t offset, size_t maximum) {
  if (origin > offset || common <= offset || common >= shorter) return 0;
  const size_t base = common - (common - origin) % maximum;
  const size_t end = base + std::min(shorter - base, maximum);
  constexpr size_t wide = MAXM + 2; // May need one separate final row.
  const size_t cut = end - base >= 2 * wide && common - base >= wide
                       ? std::min(common, end - wide) : base;
  return cut > offset && cut - offset >= wide ? cut : 0;
}

// Hardware limits affect only automatic serving. A primary that already
// exceeds the reported allowance keeps the old warning and single-slot path.
inline uint32_t automatic_lanes(uint64_t budget, uint64_t base, uint64_t per_lane) {
  constexpr uint64_t margin = 256ull << 20;
  if (!per_lane || base + margin >= budget) return 1;
  return 1 + uint32_t(std::min<uint64_t>(7, (budget - base - margin) / per_lane));
}

} // namespace nemochonk
