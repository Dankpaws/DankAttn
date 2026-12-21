#pragma once
#include <algorithm>
#include <cstdint>

namespace nemochonk {
// Measured milliseconds per target pass, indexed by ready lanes and context.
// Seed the estimate from the Prime v2 screen, then learn from actual AR work.
struct LaneCosts {
  static constexpr double prior[4][4] = {
    {8, 9, 9, 10}, {10.7, 11.1, 11.7, 12.9},
    {11.4, 11.9, 13.7, 14}, {13, 13.7, 15.7, 16.5}
  };
  double measured[4][4]{};
  static unsigned bucket(uint32_t pos) { return std::min(3u, pos / 65536u); }
  double baseline(unsigned b, uint32_t pos) const {
    const auto i = std::min(b, 4u)-1, j = bucket(pos);
    return measured[i][j] ? measured[i][j] : prior[i][j];
  }
  void observe(unsigned b, uint32_t pos, double ms) {
    if (!b || b > 4 || ms <= 0) return;
    const auto old = baseline(b, pos);
    measured[b-1][bucket(pos)] = old + 0.125*(std::clamp(ms, old*0.5, old*2)-old);
  }
};

// Compare the change in the longest remaining token budget over the same
// passes. The identity of the lagging request may change within a window.
struct BatchProgress {
  uint64_t members[4]{};
  unsigned size = 0, rounds = 0, longest = 0, pause = 0;
  double elapsed = 0;

  bool allow(const uint64_t* ids, unsigned n, unsigned remaining) {
    if (!n || n > 4) { *this = {}; return false; }
    if (size != n || !std::equal(ids, ids+n, members)) {
      *this = {};
      std::copy_n(ids, n, members);
      size = n;
    }
    if (pause) { --pause; return false; }
    if (!rounds) longest = remaining;
    return true;
  }
  void observe(unsigned remaining, double ms, double baseline) {
    elapsed += ms;
    if (++rounds < 24) return;
    if (longest > remaining && elapsed > baseline * (longest-remaining) * 1.03)
      pause = 96;
    rounds = 0;
    elapsed = 0;
  }
};

struct LanePolicy {
  unsigned depth = 1, samples = 0, tokens = 0, full = 0, batch = 0, cooldown = 0;
  double elapsed = 0, previous[5]{};
  static bool batch_allowed(unsigned ready, unsigned limit, bool greedy) {
    return ready && ready <= limit && ready <= (greedy ? 4u : 3u);
  }
  void clear_window() { samples = tokens = full = 0; elapsed = 0; }
  void resize(unsigned b) {
    if (batch == b) return;
    batch = b;
    clear_window();
    depth = 1;
    cooldown = 0;
    std::fill_n(previous, 5, 0.);
  }
  void plain_step() {
    if (cooldown && !--cooldown) depth = 1;
  }
  void observe(unsigned tried, unsigned kept, double ms, double baseline, unsigned limit, bool allow_plain = true) {
    if (!depth || tried != depth || ms <= 0 || baseline <= 0) return;
    elapsed += ms;
    tokens += kept;
    full += kept == tried+1;
    if (++samples < 12) return;
    const double per_token = elapsed/tokens;
    // A probe must beat its previous depth, not just beat AR.
    if (depth > 1 && (per_token >= previous[depth-1]*0.99 || per_token > baseline)) {
      --depth;
      cooldown = 48;
    } else if (allow_plain && depth == 1 && per_token > baseline*1.10 && full <= 5) {
      depth = 0;
      cooldown = 48;
    } else if (cooldown) {
      cooldown = cooldown > samples ? cooldown-samples : 0;
    } else if (depth < limit && full >= 10 && per_token < baseline*0.9) {
      previous[depth] = per_token;
      ++depth;
    }
    clear_window();
  }
};
}
