#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace dankattn {
// One [N/32][K/64] block. W16 and W8 use identical right-operand lane order.
// Two consecutive 32x32 fragments share 32 scales, one per output channel.
template<class Half>
inline void pf_shadow_block(const Half* src, int8_t* dst, Half* scales) {
  auto channel = [](unsigned i) {
    const unsigned lane = (i >> 5) & 31;
    return ((lane >> 1) & 3) + 4 * (lane >> 4) + 8 * ((i >> 2) & 3);
  };
  float peak[32] = {};
  for (unsigned i = 0; i < 2048; ++i) {
    float& p = peak[channel(i)];
    p = std::max(p, std::fabs(float(src[i])));
  }
  for (unsigned c = 0; c < 32; ++c)
    scales[c] = Half(peak[c] ? std::max(peak[c] / 127.0f, 0x1p-24f) : 1.0f);
  for (unsigned i = 0; i < 2048; ++i) {
    const float q = std::rint(float(src[i]) / float(scales[channel(i)]));
    dst[i] = int8_t(std::clamp(q, -127.0f, 127.0f));
  }
}
}  // namespace dankattn
