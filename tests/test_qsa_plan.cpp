#include "core/qsa_plan.h"
#include <cassert>
#include <cstdio>

int main() {
  using namespace dankattn::qsa;
  static_assert(!use_compact(false, 4096, 262144, 0));
  static_assert(!use_compact(true, 4096, 262144, min_blocks));
  static_assert(!use_compact(false, 127, min_blocks, min_blocks));
  static_assert(!use_compact(false, 4096, min_blocks - 1, min_blocks));
  static_assert(use_compact(false, 128, min_blocks, min_blocks));
  static_assert(use_compact(false, 256, 262144, min_blocks));
  static_assert(score_words(4096, 64, 262144, -1) == 512u * 262144);
  static_assert(score_words(4096, 64, 262144, 0) == 4096ull * 262145);
  static_assert(score_words(4096, 64, 262144, 1) == 64u * 262145);
  static_assert(score_words(4096, 64, 262144, 256) == 256u * 262145);
  static_assert(score_words(4096, 64, 262144, 5000) == score_words(4096, 64, 262144, 0));
  // The minimum full-width decode allocation takes precedence even at an
  // unusually large capacity where the target cannot hold 64 rows.
  static_assert(score_words(4096, 64, 3000000, -1) == 64u * 3000000);
  for (uint32_t cap : {131072u, 262144u, 262145u, 1044480u, 1048576u, 4194300u}) {
    const uint32_t blocks = cap / 4;
    const size_t words = score_words(4096, 64, blocks, -1);
    assert(words <= (512ull << 20) / sizeof(float) && words >= size_t(64) * blocks);
    const auto p = plan(4096, blocks, blocks, words);
    assert(p.rows >= 64 && p.rows % 16 == 0 && size_t(p.rows) * p.stride <= words);
    if (cap == 1048576) assert(p.rows == 512);
    if (cap == 131072) assert(p.rows == 4096);
  }
  for (uint32_t blocks : {513u, 8191u, 8192u, 8193u, 250000u, 262144u}) {
    for (uint32_t rows : {16u, 64u, 129u, 256u, 512u, 4096u}) {
      const size_t words = size_t(rows) * (blocks + 1);
      for (uint32_t m : {1u, 16u, 17u, 127u, 128u, 129u, 511u, 2048u, 4095u, 4096u}) {
        for (uint32_t live : {513u, 1023u, 8191u, 8192u, 8193u, 249999u, blocks - 1, blocks}) {
          if (live > blocks || live < 513) continue;
          const auto p = plan(m, blocks, live, words);
          assert(p.rows && p.rows <= m && (p.rows == m || p.rows % 16 == 0));
          assert(p.stride >= live && p.stride <= blocks && (p.stride == blocks || p.stride % 128 == 0));
          assert(size_t(p.rows) * p.stride <= words);
          if (m <= rows) assert(p.rows == m && p.stride == blocks);
          auto old = plan(m, blocks, live, 0);
          assert(old.rows == m && old.stride == blocks);
        }
      }
    }
  }
  puts("QSA score slabs OK");
}
