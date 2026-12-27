#pragma once
#include "checkpoint_pages.h"
#include "config.h"
#include <algorithm>
#include <array>
#include <bitset>
#include <cstdint>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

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

// Grants and limits are logical page counts, as in PageBudget. Only fully
// immutable pages with validated, pinned identities qualify for sharing.
// The scheduler owns the pins and must transact changes with the mount.
template<size_t N> class SharedPageBudget {
  using Pages = std::span<const PageRef>;
  struct Claim {
    uint32_t granted = 0, limit = 0;
    std::vector<PageRef> shared;
  };
  struct Readers {
    uint64_t gen = 0;
    std::bitset<N> lanes;
    bool operator==(const Readers&) const = default;
  };
  struct Usage {
    uint64_t logical = 0, physical = 0;
    std::vector<Readers> refs;
    bool operator==(const Usage&) const = default;
  };
  std::array<Claim,N> claims_{};
  Usage usage_;

  // Finishing any feasible lane only increases free space, so least
  // remaining need first is complete. Walk that order backwards: each
  // suffix pays for the union of its immutable pages and all private
  // grants, plus the first finisher's remaining (entirely private) need.
  // This counts a page until its last reader finishes, even for partially
  // overlapping prefixes. Build the proposed refcounts off to the side.
  uint64_t required(size_t lane, uint32_t pages, uint32_t limit, Pages shared, Usage& out) const {
    struct Step { size_t lane; uint32_t granted, need; Pages shared; };
    std::array<Step,N> order;
    for (size_t i = 0; i < N; ++i) {
      const auto& c = claims_[i];
      order[i] = i == lane ? Step{i, pages, limit - pages, shared}
                           : Step{i, c.granted, c.limit - c.granted, c.shared};
    }
    std::sort(order.begin(), order.end(), [](const Step& a, const Step& b) { return a.need > b.need; });
    uint64_t peak = 0;
    out.refs.resize(usage_.refs.size());
    for (const auto& s : order) {
      out.logical += s.granted;
      out.physical += s.granted - s.shared.size();
      for (auto [pid, gen] : s.shared) {
        // A still-pinned pid cannot change generation, even on remount.
        if (pid >= capacity) return UINT64_MAX;
        if (pid < usage_.refs.size()) {
          const auto& old = usage_.refs[pid];
          if (old.gen != gen && old.lanes.any()) return UINT64_MAX;
        }
        if (pid >= out.refs.size()) out.refs.resize(size_t(pid) + 1);
        auto& r = out.refs[pid];
        if (r.lanes[s.lane]) return UINT64_MAX;
        if (r.lanes.none()) {
          r.gen = gen;
          ++out.physical;
        }
        r.lanes.set(s.lane);
      }
      peak = std::max(peak, out.physical + s.need);
    }
    return peak;
  }

public:
  const uint32_t capacity;
  explicit SharedPageBudget(uint32_t total) : capacity(total) {}

  uint32_t physical_pages() const { return uint32_t(usage_.physical); }
  uint64_t logical_pages() const { return usage_.logical; }
  uint64_t shared_saved_pages() const { return logical_pages() - physical_pages(); }
  size_t refcount(uint32_t pid) const {
    return pid < usage_.refs.size() ? usage_.refs[pid].lanes.count() : 0;
  }

  // Additional physical pages over the current grant (never negative).
  // UINT32_MAX indicates malformed input. This is not a safety test.
  uint32_t marginal_pages(size_t lane, uint32_t pages, Pages shared) const {
    if (lane >= N || pages > capacity || shared.size() > pages) return UINT32_MAX;
    pages = std::max(pages, claims_[lane].granted);
    Usage next;
    if (required(lane, pages, pages, shared, next) == UINT64_MAX) return UINT32_MAX;
    return next.physical > usage_.physical ? uint32_t(next.physical - usage_.physical) : 0;
  }

  // Preserve both prefix and high-water mark on shorter verification spans.
  bool reserve(size_t lane, uint32_t pages, uint32_t limit) {
    if (lane >= N || pages > limit) return false;
    const auto& c = claims_[lane];
    if (pages <= c.granted && limit == c.limit) return true;
    return reserve_shared(lane, std::max(pages, c.granted), limit, c.shared);
  }

  // Replace the complete immutable set atomically. A failed proposal
  // leaves the old grant, limit, identities and reader counts intact.
  bool reserve_shared(size_t lane, uint32_t pages, uint32_t limit, Pages shared) {
    if (lane >= N || shared.size() > pages || limit > capacity) return false;
    auto& c = claims_[lane];
    pages = std::max(pages, c.granted);
    if (pages > limit) return false;
    Usage next;
    if (required(lane, pages, limit, shared, next) > capacity) return false;
    if (shared.data() != c.shared.data()) c.shared.assign(shared.begin(), shared.end());
    c.granted = pages;
    c.limit = limit;
    usage_ = std::move(next);
    return true;
  }

  bool commit_shared(size_t lane, Pages shared) {
    if (lane >= N || !claims_[lane].limit) return false;
    const auto& c = claims_[lane];
    return reserve_shared(lane, c.granted, c.limit, shared);
  }

  void release(size_t lane) {
    if (lane >= N) return;
    auto& c = claims_[lane];
    usage_.logical -= c.granted;
    usage_.physical -= c.granted - c.shared.size();
    for (auto p : c.shared) {
      auto& r = usage_.refs[p.pid];
      r.lanes.reset(lane);
      if (r.lanes.none()) {
        r.gen = 0;
        --usage_.physical;
      }
    }
    c = {};
  }

  bool safe() const {
    Usage check;
    return required(N, 0, 0, {}, check) <= capacity && check == usage_;
  }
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
