#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace dankattn::qwen_pf {
// Text only. Keep the scalar f64 expressions in rope_rows, but evaluate each
// frequency once per tile and each sin/cos pair once per position.
inline std::vector<double> rope_freq(double theta, uint32_t rot) {
  std::vector<double> inv(rot / 2);
  for (uint32_t j = 0; j < rot / 2; ++j)
    inv[j] = 1.0 / std::pow(theta, double(2 * j) / double(rot));
  return inv;
}

inline void rope_range(const double* inv, uint32_t rot, uint32_t ratio, uint32_t p0, uint32_t rows,
                       uint32_t begin, uint32_t end, float* tokens, float* blocks) {
  const auto write = [&](uint32_t pos, float* c, float* s) {
    for (uint32_t j = 0; j < rot / 2; ++j) {
      const double ang = double(pos) * inv[j];
      c[j] = c[j + rot / 2] = float(std::cos(ang));
      s[j] = s[j + rot / 2] = float(std::sin(ang));
    }
  };
  for (uint32_t r = begin; r < end; ++r) {
    write(p0 + r, tokens + r * rot, tokens + (rows + r) * rot);
    const uint32_t base = (p0 + r) / ratio * ratio;
    float* dst = blocks + 2 * r * rot;
    // Never read another worker's rows. A partial first block may even
    // start before this tile, so reconstruct its key locally.
    if (base >= p0 + begin) {
      const uint32_t k = base - p0;
      std::copy_n(tokens + k * rot, rot, dst);
      std::copy_n(tokens + (rows + k) * rot, rot, dst + rot);
    } else if (r == begin) {
      write(base, dst, dst + rot);
    } else {
      std::copy_n(dst - 2 * rot, 2 * rot, dst);
    }
  }
}
}  // namespace dankattn::qwen_pf
