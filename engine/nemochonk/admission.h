#pragma once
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

// Avoid a second launch for a short suffix. In particular, a verifier-sized
// suffix can select different kernels and change an otherwise greedy result.
// Preserve the same final partial batch as an uninterrupted PFM prefill.
inline size_t prefill_slice(size_t remaining, size_t target, size_t tail, size_t maximum,
                            size_t consumed) {
  if (remaining > target && remaining <= maximum - consumed % maximum && remaining - target <= tail)
    return remaining;
  return target;
}

// Hardware limits affect only automatic serving. A primary that already
// exceeds the reported allowance keeps the old warning and single-slot path.
inline uint32_t automatic_lanes(uint64_t budget, uint64_t base, uint64_t per_lane) {
  constexpr uint64_t margin = 256ull << 20;
  if (!per_lane || base + margin >= budget) return 1;
  return 1 + uint32_t(std::min<uint64_t>(7, (budget - base - margin) / per_lane));
}

} // namespace nemochonk
