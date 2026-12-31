#pragma once
#include "config.h"
#include <algorithm>
#include <cstddef>

namespace hy4 {

constexpr uint32_t MAXM = 16;     // rows of a decode / verify step (mm2); more rows go through mmp / mmpg

// Row budget before tail/branch splits. MR is a multiple of 16 and can be
// as small as MAXM (decode only). Pager writes cannot use read overflow.
inline uint32_t mixed_prefill_chunk(const Config& c, uint32_t mr, size_t left, uint32_t n_decoding,
                                    uint32_t write_rows = UINT32_MAX) {
  if (!n_decoding) return mr;
  uint32_t cap = c.pf_dec_chunk;
  if (c.pf_dec_adaptive) {
    // Favor decode latency near completion or under heavy contention.
    // Give long prompts enough rows to populate routed expert tiles.
    const uint32_t floor = std::min(cap, (std::min(mr, c.pf_dec_min) + 15u) / 16u * 16u);
    if (n_decoding >= 4 || left <= 512) cap = floor;
    else if (left < 2048) cap = std::clamp(512u, floor, cap);
  } else if (!c.pf_dec_explicit && n_decoding >= 2) {
    // Match sched::adaptive_pf_chunk for unconfigured launches.
    cap = std::max(64u, cap / 2);
  }
  cap = std::min(cap, write_rows);
  return std::min({mr, write_rows, std::max(MAXM + 1u, cap / 16u * 16u)});
}

// RC1 was served with 1024-row prefill chunks. The last <= MAXM
// tokens of a prompt crossing that boundary take the decode path. Keep
// that arithmetic when using a larger scratch buffer or sharing a prefix.
inline size_t scalar_tail(size_t total) {
  const size_t tail = total % 1024u;
  return tail <= MAXM ? tail : 0;
}

inline size_t prefill_count(size_t total, size_t left, size_t chunk) {
  if (!cfg().pf_tail || chunk < 2 * MAXM + 2) return std::min(chunk, left);
  const size_t reserve = scalar_tail(total);
  if (left <= reserve) return left;
  const size_t block = left - reserve;
  if (block <= chunk) return block;
  return block - chunk <= MAXM ? block - (MAXM + 1) : chunk;
}

// A fresh control skips reuse but must still use the same image arithmetic
// as a cache miss. Otherwise e.g. 100 rows at chunk 96 end in four decodes.
inline bool canonical_vision_rows(bool cache_enabled) {
  const auto& c = cfg();
  return cache_enabled || (c.vision_dfly && c.canonical && c.pf_tail && c.pf_suffix);
}

}  // namespace hy4
