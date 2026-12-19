#pragma once
#include "../core/sample.h"
#include <array>
#include <cstring>

namespace nemochonk {
// Unmasked sampling with no top-k or nucleus truncation. The Gumbel draw
// is keyed by token ID, so sorting the survivors cannot change the winner.
// Store one maximum per block to avoid rereading most of the vocabulary.
template<unsigned V>
inline uint32_t sample_min_p(const float* logits, float temp, float min_p,
                             uint64_t seed, uint32_t pos) {
  constexpr unsigned block = 64;
  static_assert(V && V % block == 0);
  std::array<float, V / block> peaks;
  const float neg = -std::numeric_limits<float>::infinity();
  float peak = neg;
  for (unsigned i = 0; i < V; i += block) {
    using Four = float __attribute__((vector_size(16)));
    Four high[4] = {{neg,neg,neg,neg},{neg,neg,neg,neg},{neg,neg,neg,neg},{neg,neg,neg,neg}};
    for (unsigned j = 0; j < block; j += 16) {
      Four x[4];
      std::memcpy(x, logits+i+j, sizeof(x));
      for (unsigned k = 0; k < 4; ++k)
        high[k] = x[k] > high[k] ? x[k] : high[k];
    }
    for (unsigned k = 1; k < 4; ++k)
      high[0] = high[k] > high[0] ? high[k] : high[0];
    const auto h = high[0];
    const float p = std::max(std::max(h[0], h[1]), std::max(h[2], h[3]));
    peaks[i/block] = p;
    peak = std::max(peak, p);
  }
  const float inv = 1.0f / temp;
  const float max_s = peak * inv;
  if (!std::isfinite(max_s)) return UINT32_MAX;
  const float cut = std::max(max_s + std::log(min_p), max_s - 18.0f);
  uint32_t chosen = UINT32_MAX;
  float best = neg;
  for (unsigned i = 0; i < V; i += block) {
    if (peaks[i/block] * inv < cut) continue;
    for (unsigned j = i; j < i+block; ++j) {
      const float s = logits[j] * inv;
      if (!(s >= cut)) continue;
      const float g = s + dankattn::sample::gumbel_noise(seed, pos, j);
      if (g > best) { best = g; chosen = j; }
    }
  }
  return chosen;
}
}
