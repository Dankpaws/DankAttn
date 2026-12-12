// Whole-step A/B on the same prefilled state. INK_VERIFY_KV_ROWS=2 is required.
// build/ink_verify_steps <ink-pack> <ids.bin> [largest_context] [kv8]
#include "../engine/inkling2/inkling2.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

static double median(std::vector<double> a) {
  std::sort(a.begin(), a.end());
  return (a[(a.size() - 1) / 2] + a[a.size() / 2]) * .5;
}

int main(int argc, char** argv) {
  if (argc < 3) return 2;
  @autoreleasepool {
    const uint32_t limit = argc > 3 ? atoi(argv[3]) : 131072;
    const bool kv8 = argc < 5 || atoi(argv[4]);
    if (limit < 8192 || limit > 524288) return 2;
    std::ifstream f(argv[2], std::ios::binary);
    std::vector<uint32_t> data(limit + 256);
    if (!f.read((char*)data.data(), data.size() * 4)) return 3;
    ink2::Model m;
    m.load(argv[1], limit + 512, 0, kv8);
    if (m.verify_kv_rows != 2 || !m.p_attn_verify_global) return 4;
    printf("kv8,context,rows,words,stock_gpu_ms,pair_gpu_ms,stock_wall_ms,pair_wall_ms\n");
    for (uint32_t ctx : {8192u, 32765u, 65536u, 131070u, 300000u}) {
      if (ctx > limit) continue;
      while (m.pos < ctx) {
        @autoreleasepool {
          const uint32_t n = std::min(ink2::MP, ctx - m.pos);
          m.step({data.begin() + m.pos, data.begin() + m.pos + n});
        }
      }
      for (uint32_t width : {1u, 2u, 3u, 5u, 8u, 16u}) {
        @autoreleasepool {
          const std::vector<uint32_t> ids(data.begin() + ctx, data.begin() + ctx + width);
          std::vector<float> a, b;
          m.verify_kv_min = UINT32_MAX;
          const auto ref = m.step_all(ids, &a);
          m.rollback(0, width);
          m.verify_kv_min = 0;
          const auto alt = m.step_all(ids, &b);
          m.rollback(0, width);
          if (a.empty() || a.size() != b.size() || ref != alt || memcmp(a.data(), b.data(), a.size() * sizeof(float))) {
            fprintf(stderr, "logits or IDs differ at context=%u M=%u\n", ctx, width);
            return 5;
          }
          std::vector<double> gpu[2], wall[2];
          for (int i = -1; i < 4; i++) {
            const auto first = data.begin() + ctx + (i + 1) * width;
            const std::vector<uint32_t> slice(first, first + width);
            std::vector<uint32_t> original;
            for (int arm : {0, 1, 1, 0}) {
              double ms = 0;
              m.verify_kv_min = arm ? 0 : UINT32_MAX;
              const auto t0 = std::chrono::steady_clock::now();
              const auto out = m.step(slice, &ms);
              const auto t1 = std::chrono::steady_clock::now();
              if (original.empty()) original = out;
              else if (original != out) return 6;
              m.rollback(0, width);
              if (m.pos != ctx) return 7;
              if (i >= 0) {
                gpu[arm].push_back(ms);
                wall[arm].push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
              }
            }
          }
          printf("%u,%u,%u,%zu,%.6f,%.6f,%.6f,%.6f\n", kv8, ctx, width, a.size(),
                 median(gpu[0]), median(gpu[1]), median(wall[0]), median(wall[1]));
          fflush(stdout);
        }
      }
    }
  }
}
