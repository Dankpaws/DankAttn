#pragma once
#include <cstdint>

namespace dankattn::sched {

// Stops a reply stuck in an exact repetition: the last `limit` tokens all equal the token `p` before them
// for some period p <= 64 (0 = disabled). Shared across all DankAttn engines via DANKATTN_LOOP_GUARD.
struct LoopGuard {
  static constexpr uint32_t P = 64;
  uint32_t hist[P] = {}, run[P + 1] = {};
  uint64_t n = 0;
  bool push(uint32_t t, uint32_t limit) {
    if (!limit) return false;
    bool hit = false;
    for (uint32_t p = 1; p <= P; p++) {
      run[p] = (n >= p && hist[(n - p) % P] == t) ? run[p] + 1 : 0u;
      if (run[p] >= limit) hit = true;
    }
    hist[n % P] = t;
    n++;
    return hit;
  }
};

}  // namespace dankattn::sched
