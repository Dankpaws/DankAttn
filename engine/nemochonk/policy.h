#pragma once
#include "suffix_lookup.h"
#include "../lookup.h"
#include <chrono>
#include <cmath>
#include <cstdlib>

namespace nemochonk {

inline bool nc_opt_in(const char* key) {
  const char* s = std::getenv(key);
  return s && std::string_view(s) == "1";
}

inline float nc_fourth_margin() {
  const char* s = std::getenv("DANKATTN_NC_FOURTH_MARGIN");
  if (!s) return 3.0f;
  char* end = nullptr;
  float gap = std::strtof(s, &end);
  return !*end && std::isfinite(gap) && gap > 0 ? gap : 0;
}

// Request-local feedback. Depth zero includes the cache-only shifted MTP
// pass, so resuming after a cooldown never needs a target replay.
struct DepthPolicy {
  bool enabled = false;
  uint32_t depth = 2, cooldown = 0;
  uint32_t mtp_rounds = 0, ar_rounds = 0, lookup_accepted = 0;
  uint32_t reached[MAX_MTP_DEPTH]{};
  double conditional[MAX_MTP_DEPTH]{};
  double fourth_yield = 0;

  struct Cost {
    uint32_t n = 0;
    double ms = 0;
    void add(double elapsed) {
      ms += (elapsed - ms) / std::min(++n, 8u);
    }
  };
  struct LookupStats {
    Cost cost;
    double rows = 0;
    uint32_t skips = 0;
  };
  using Lookup = dankattn::lookup::Lookup;
  LookupStats matches[Lookup::NB][MAXM]{};
  Cost costs[2][MAX_MTP_DEPTH+1]{}, overall[MAX_MTP_DEPTH+1]{};
  uint32_t context = 0, turns = 0, candidate = 0, streak = 0;

  // Relearn timings as attention grows. Prefer costs with similar shifted
  // batches, falling back to all batches until both sizes have been seen.
  void prepare(uint32_t pos) {
    if (context == pos / 4096) return;
    context = pos / 4096;
    for (auto& bucket : costs) for (auto& c : bucket) c = {};
    for (auto& c : overall) c = {};
    for (auto& bucket : matches) for (auto& s : bucket) s = {};
    turns = streak = 0;
    fourth_yield = 0;
  }

  double rate(uint32_t d, uint32_t pending) const {
    auto& local = costs[pending > 1][d];
    double ms = local.n >= 2 ? local.ms : overall[d].ms;
    double rows = 1, survival = 1;
    for (uint32_t i = 0; i < d; ++i) {
      survival *= conditional[i];
      rows += survival;
    }
    if (d == MTP_DEPTH) rows += fourth_yield;
    return ms > 0 ? rows / ms : 0;
  }

  bool use_lookup(uint32_t len, uint32_t span, uint32_t pending) {
    if (!enabled) return true;
    auto& s = matches[Lookup::bucket(len)][span];
    if (s.cost.n < 3 || s.rows >= rate(depth, pending) * s.cost.ms) return true;
    return ++s.skips % 8 == 0;
  }

  void observe_lookup(uint32_t len, uint32_t span, uint32_t accepted, double ms) {
    auto& s = matches[Lookup::bucket(len)][span];
    s.cost.add(ms);
    s.rows += (1. + accepted - s.rows) / std::min(s.cost.n, 8u);
  }

  uint32_t choose(uint32_t pos, uint32_t pending) {
    prepare(pos);
    if (cooldown) { --cooldown; return 0; }
    // Probe AR and adjacent depths, then refresh one comparison every
    // eight rounds. Keep depth four available as an explicit override.
    if (pending > MAXM) return depth;
    ++turns;
    if (turns <= 8 && turns % 2 == 0) return (turns / 2) % 4;
    if (turns % 8 == 0) {
      switch ((turns / 8) % 3) {
        case 0: return 0;
        case 1: return depth == 1 ? 2 : depth - 1;
        default: return depth == 3 ? 2 : depth + 1;
      }
    }
    return depth;
  }

  void observe(uint32_t pos, uint32_t pending, uint32_t d, uint32_t accepted, double ms) {
    prepare(pos);
    if (pending > MAXM) return; // first catch-up after a large prefill
    // A gated extension belongs to the depth-3 action. Charge it the
    // observed cost and credit a bonus only when the fourth token survived.
    if (d == MAX_MTP_DEPTH) d = MTP_DEPTH;
    costs[pending > 1][d].add(ms);
    overall[d].add(ms);
    if (d == MTP_DEPTH)
      fourth_yield += (double(accepted > MTP_DEPTH) - fourth_yield) / std::min(overall[d].n, 8u);
    // Only the first mismatch supplies negative evidence.
    for (uint32_t i = 0; i < d && i <= accepted; ++i)
      conditional[i] += (double(i < accepted) - conditional[i]) / std::min(++reached[i], 16u);
    if (!d || turns < 8 || !overall[depth].n) return;
    uint32_t best = depth;
    for (uint32_t i = 0; i <= 3; ++i)
      if (overall[i].n && rate(i, pending) > rate(best, pending)) best = i;
    if (rate(best, pending) <= rate(depth, pending) * 1.05) { streak = 0; return; }
    if (candidate != best) { candidate = best; streak = 0; }
    if (++streak < 3) return;
    if (!best) cooldown = 8;
    else depth = best;
    streak = 0;
  }
};
} // namespace nemochonk
