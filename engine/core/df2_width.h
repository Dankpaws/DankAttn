#pragma once
#include <algorithm>
#include <cstdint>

namespace qwen {

// Predict the next causal block from the width already selected for
// verification. This is available before GPU acceptance, even in single-sync
// mode. Keep the history local to a generation. Only the 8-row overlay uses it.
struct Df2Width {
  static constexpr unsigned SHORT = 1, LONG = 2;
  unsigned mode;
  uint32_t small = 0, next = 7;

  void observe(uint32_t chosen) {
    small = chosen <= 2 ? std::min(small + 1, 3u) : 0u;
    if ((mode & SHORT) && small == 3) next = 3;
    else if ((mode & LONG) && chosen >= 7) next = 14;
    else next = 7;
  }

  uint32_t gamma(uint32_t trained, uint32_t room) const {
    return std::min(mode ? next : trained, std::max(1u, room));
  }

  // A short block should save a pass, and a long one already contains
  // the second block's positions. Only chain from a full native block.
  bool can_chain(uint32_t k, uint32_t trained) const { return !mode || k == trained; }
};

// Generation-local marginal verify cost. Start with the M5 Ultra slope
// between 4 and 16 rows (9.09 and 15.40 ms). Center live samples separately
// so a different fixed cost or a run at constant width cannot bias the slope.
struct Df2RowCost {
  static constexpr double prior = (15.40 - 9.09) / 12.0;
  double weight = 0, rows_mean = 0, ms_mean = 0, variance = 0, covariance = 0;

  void observe(uint32_t rows, double ms) {
    if (!(ms > 0)) return;
    const double dx = rows - rows_mean, dy = ms - ms_mean;
    weight = 0.99 * weight + 1;
    rows_mean += dx / weight;
    ms_mean += dy / weight;
    variance = 0.99 * variance + dx * (rows - rows_mean);
    covariance = 0.99 * covariance + dx * (ms - ms_mean);
  }

  double price(double tokens_per_ms) const {
    // Regularize by the width variance of one pair of 4/16-row samples.
    const double slope = (covariance + 72 * prior) / (variance + 72);
    return tokens_per_ms * std::clamp(slope, prior / 2, prior * 2);
  }

  // Each additional row earns the probability of reaching and accepting
  // that draft. These gains only decrease, so stop at the first loss.
  template<class Probability>
  uint32_t choose(uint32_t k, double tokens_per_ms, Probability probability) const {
    const double threshold = price(tokens_per_ms);
    double survival = 1;
    for (uint32_t i = 0; i < k; ++i) {
      survival *= probability(i);
      if (survival <= threshold) return i;
    }
    return k;
  }
};

}  // namespace qwen
