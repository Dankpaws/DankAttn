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
  if (!s) return 0;
  char* end = nullptr;
  float gap = std::strtof(s, &end);
  return !*end && std::isfinite(gap) && gap > 0 ? gap : 0;
}

// Request-local feedback. Depth zero includes the cache-only shifted MTP
// pass, so resuming after a cooldown never needs a target replay.
struct DepthPolicy {
  bool enabled = false;
  bool v2 = false;
  // Action 4 requests the GPU gate, including trials that stop at three.
  bool gate_enabled = false;
  uint32_t depth = MTP_DEPTH, cooldown = 0;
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
    for (uint32_t i = 0; i < std::min(d, MTP_DEPTH); ++i) {
      survival *= conditional[i];
      rows += survival;
    }
    if (d == MAX_MTP_DEPTH) rows += fourth_yield;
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
    if (pending > MAXM) return depth;
    ++turns;
    if (v2) {
      if (turns == 2) return 1;
      if (gate_enabled && turns == 3) return MAX_MTP_DEPTH;
      if (turns == 4 && conditional[0] >= 0.72 && conditional[1] >= 0.68) return MTP_DEPTH;
      if (turns == 8 && conditional[0] < 0.30) return 0;
      if (turns > 8 && turns % 16 == 0) {
        if (depth == 1 && conditional[0] >= 0.55) return 2;
        if (depth == 2 && conditional[0] >= 0.72 && conditional[1] >= 0.68) return MTP_DEPTH;
        if (depth >= MTP_DEPTH) return 2;
      }
      if (turns > 8 && turns % 16 == 8) {
        if (depth == 2 && conditional[1] < 0.60) return 1;
        if (conditional[0] < 0.30) return 0;
      }
      return depth;
    }
    // Compare against the fixed baseline first. Avoid AR and shallow
    // probes while the first two drafts are consistently surviving.
    if (turns == 2) return 2;
    if (gate_enabled && turns == 3) return MAX_MTP_DEPTH;
    if (turns == 4 && conditional[1] < .8) return 1;
    if (turns == 6 && conditional[0] < .65) return 0;
    // Refresh deeper acceptance after a downshift. A shallow round
    // cannot supply evidence about the next draft.
    if (turns % 8 == 0 && depth < MTP_DEPTH) return depth + 1;
    if (turns > 4 && turns % 16 == 4) {
      if (conditional[0] < .65) return 0;
      if (conditional[1] < .8) return 1;
      if (depth >= MTP_DEPTH) return 2;
    }
    if (gate_enabled && turns % 16 == 12)
      return depth == MAX_MTP_DEPTH ? MTP_DEPTH : MAX_MTP_DEPTH;
    return depth;
  }

  void observe(uint32_t pos, uint32_t pending, uint32_t d, uint32_t accepted, double ms) {
    prepare(pos);
    if (pending > MAXM) return; // first catch-up after a large prefill
    costs[pending > 1][d].add(ms);
    overall[d].add(ms);
    if (d == MAX_MTP_DEPTH)
      fourth_yield += (double(accepted > MTP_DEPTH) - fourth_yield) / std::min(overall[d].n, 8u);
    // A closed gate is not a fourth-token mismatch. Only train the
    // shared prefix here. The joint fourth yield includes closed trials.
    for (uint32_t i = 0; i < std::min(d, MTP_DEPTH) && i <= accepted; ++i)
      conditional[i] += (double(i < accepted) - conditional[i]) / std::min(++reached[i], 16u);
    if (!d || turns < 4 || !overall[depth].n) return;
    uint32_t best = depth;
    for (uint32_t i = 0; i <= (gate_enabled ? MAX_MTP_DEPTH : MTP_DEPTH); ++i)
      if (overall[i].n && rate(i, pending) > rate(best, pending)) best = i;
    if (rate(best, pending) <= rate(depth, pending) * 1.02) { streak = 0; return; }
    if (candidate != best) { candidate = best; streak = 0; }
    if (++streak < 2) return;
    if (!best) cooldown = 8;
    else depth = best;
    streak = 0;
  }
};
} // namespace nemochonk
