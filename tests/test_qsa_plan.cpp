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
