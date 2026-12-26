#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace pf4_test {
static inline uint32_t frag_off(uint32_t m, uint32_t k, uint32_t K) {
  const uint32_t kk = k & 31u, mm = m & 15u;
  const uint32_t l = ((kk >> 2) & 1u) | ((mm & 3u) << 1) | (((kk >> 3) & 1u) << 3) | (((mm >> 2) & 1u) << 4);
  const uint32_t i = (kk & 3u) | ((mm >> 3) << 2) | ((kk >> 4) << 3);
  return ((m >> 4) * (K >> 5) + (k >> 5)) * 512u + l * 16u + i;
}

inline float bf16_to_f32(uint16_t bits) {
  return std::bit_cast<float>(uint32_t(bits) << 16);
}

struct Errors {
  double max_rel_ref, max_abs_pf2;
  bool passed() const { return max_rel_ref < 2e-2 && max_abs_pf2 < 5e-2; }
};

// Both device buffers use a 16-row fragment layout, the FP64 reference is row-major.
inline Errors compare(const uint16_t* out4, const uint16_t* out2, const double* ref,
                      uint32_t M, uint32_t NH, uint32_t HD) {
  double max_rel_ref = 0.0, max_abs_pf2 = 0.0;
  for (uint32_t r = 0; r < M; r++) {
    for (uint32_t h = 0; h < NH; h++) {
      double en = 0.0, rn = 0.0;
      for (uint32_t d = 0; d < HD; d++) {
        const uint32_t fo = frag_off(r, h * HD + d, NH * HD);
        const double y4 = double(bf16_to_f32(out4[fo]));
        const double y2 = double(bf16_to_f32(out2[fo]));
        const double yr = ref[(std::size_t(r) * NH + h) * HD + d];
        // std::max would silently discard a NaN and mask an entire bad head.
        if (!std::isfinite(y4) || !std::isfinite(y2) || !std::isfinite(yr))
          return {INFINITY, INFINITY};
        en += (y4 - yr) * (y4 - yr);
        rn += yr * yr;
        max_abs_pf2 = std::max(max_abs_pf2, std::abs(y4 - y2));
      }
      if (!std::isfinite(en) || !std::isfinite(rn)) return {INFINITY, INFINITY};
      max_rel_ref = std::max(max_rel_ref, std::sqrt(en / std::max(rn, 1e-12)));
    }
  }
  return {max_rel_ref, max_abs_pf2};
}
}  // namespace pf4_test
