#include "core/qwen_prefill.h"
#include <cassert>
#include <cstdio>

int main() {
  using namespace dankattn::qwen_pf;
  // Two actual failures: a five-token decode tail, and a 293-row prefill
  // that incorrectly dropped below the dense matmul cutoff of 512.
  static_assert(slice(1024, 2053, 1024, 4096).rows >= 64);
  static_assert(slice(2048, 2341, 1024, 4096).full_rows == 2341);
  static_assert(slice(4096, 4100, 1024, 4096).rows == 4);
  static_assert(slice(4096, 4100, 1024, 4096).full_rows == 4);
  static_assert(slice(4077, 8192, 1024, 4096, 4077).full_rows == 19);
  static_assert(slice(940, 1060, 512, 4096, 600).full_rows == 460);
  // Vary the number of decoding lanes between slices. The canonical feed
  // boundaries and the amount of the first tile reused must remain fixed.
  for (uint32_t mp : {512u, 1024u, 2048u, 4096u}) {
    for (uint32_t start : {0u, 11u, 128u, mp-7, mp, mp+17}) {
      for (uint32_t n = 1; n <= 2*mp+129; n++) {
        const uint32_t total = start+n;
        uint32_t tile = start, pos = start;
        constexpr uint32_t limits[] = {64, 81, 128, 257, 512, 1024, 4096};
        uint32_t i = n%7;
        while (pos < total) {
          uint32_t cap = std::min(limits[i++ % 7], mp);
          const uint32_t end = std::min(total, tile + (mp - tile%mp));
          const auto s = slice(pos,total,cap,mp,start);
          assert(s.rows > 0 && pos + s.rows <= end);
          assert(s.full_rows == end-tile);
          assert(s.rows >= 64 || s.rows == s.full_rows);
          assert(s.rows <= cap || s.rows < 128);
          pos += s.rows;
          if (pos == end) tile = end;
          else assert(s.rows%32 == 0 && end-pos >= 64);
        }
        assert(pos == total);
      }
    }
  }
  puts("Qwen interleaved prefill boundaries OK");
}
