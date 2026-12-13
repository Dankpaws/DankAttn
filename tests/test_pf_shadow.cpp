#include "core/pf_shadow.h"
#include <cassert>

int main() {
  // Construct packed data from logical (channel, k) coordinates, including
  // a padded channel and maxima in the second fragment.
  _Float16 src[2048], scales[32];
  int8_t dst[2048];
  auto offset = [](int c, int k) {
    int lane = ((c & 3) << 1) | ((c & 4) << 2) | ((k >> 2) & 1) | (k & 8);
    return (k / 32) * 1024 + lane * 32 + (k & 16) + (c / 8) * 4 + (k & 3);
  };
  for (int c = 0; c < 32; ++c)
    for (int k = 0; k < 64; ++k)
      src[offset(c, k)] = (c % 16) * (k == 63 ? -127 : k);
  dankattn::pf_shadow_block(src, dst, scales);
  for (int c = 0; c < 32; ++c) {
    assert(scales[c] == (c % 16 ? c % 16 : 1));
    for (int k = 0; k < 64; ++k)
      assert(dst[offset(c, k)] == (c % 16 ? (k == 63 ? -127 : k) : 0));
  }
}
