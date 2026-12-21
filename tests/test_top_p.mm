// From the repo root on macOS:
// xcrun clang++ -std=c++20 -fobjc-arc -framework Metal -framework Foundation tests/test_top_p.mm -o /tmp/test_top_p
// /tmp/test_top_p
#include "../engine/core/gpu_sample.h"
#include <cmath>

int main() {
  @autoreleasepool {
    mtl::Ctx ctx;
    auto shared = ctx.pipe(mtl::slurp("engine/kernels/hy4.metal"), "h4_sample");
    auto standalone = ctx.pipe(mtl::slurp("engine/kernels/sampling.metal"), "dank_sample_masked_lp",
                               {{"DANK_SAMPLING_STANDALONE", "1"}});
    // Finite logits are already sorted by descending value, then ascending ID.
    // A negative level puts a single maximum before the boundary tie.
    struct Case {
      unsigned count, tail;
      float level, low;
      float p = 0.5f;
      unsigned k = 0;
      bool nonfinite = false;
    };
    const Case cases[] = {
        {65536, 0, 0, -1}, {65535, 32768, 0, -1}, {65536, 32768, 0, -1},
        {65537, 32768, 0, -1}, {131072, 32768, 0, -1},
        {256, 200, -0.001f, -0.1f}, {257, 200, -0.001f, -0.1f}, {300, 200, -0.01f, -0.1f},
        {33, 0, 0, -1, 1.0f, 7}, {33, 0, 0, -1, 0.5f, 7},
        {33, 0, 0, -1, 0.5f, 0, true}, {33, 0, 0, -1, 1.0f, 0, true},
    };
    // Keep each Metal buffer offset aligned and leave room for logprobs.
    struct alignas(256) Slot { dankattn::GpuSampler::Out result; };
    constexpr unsigned draws = 32;
    for (auto c : cases) {
      const unsigned group_end = c.count + (c.level < 0);
      const unsigned finite_count = group_end + c.tail;
      const unsigned n = finite_count + (c.nonfinite ? 3 : 0);
      auto logits = ctx.buf((n + 1) * sizeof(float));
      auto r = (float*)logits.contents;
      r[0] = 0;
      for (unsigned i = 1; i < finite_count; ++i) r[i] = i < group_end ? c.level : c.low;
      if (c.nonfinite) {
        r[finite_count] = INFINITY;
        r[finite_count + 1] = -INFINITY;
        r[finite_count + 2] = NAN;
      }
      r[n] = 100;  // excluded by the mask, outside the unmasked vocabulary
      // Apply top-k first, then keep the shortest prefix reaching p of its mass.
      const unsigned limit = c.k ? std::min(c.k, finite_count) : finite_count;
      double total = 0, mass = 0;
      for (unsigned i = 0; i < limit; ++i) total += std::exp(double(r[i]));
      unsigned keep = 0;
      while (keep < limit && mass < c.p * total) mass += std::exp(double(r[keep++]));

      auto mask = ctx.buf((n / 32 + 1) * sizeof(unsigned));
      auto bits = (unsigned*)mask.contents;
      std::fill_n(bits, n / 32, UINT32_MAX);
      bits[n / 32] = (1u << (n % 32)) - 1;
      auto out = ctx.buf(draws * 4 * sizeof(Slot));
      auto cb = [ctx.q commandBuffer];
      for (unsigned seed = 1; seed <= draws; ++seed) {
        for (unsigned mode = 0; mode < 4; ++mode) {
          auto e = [cb computeCommandEncoder];
          const unsigned offset = ((seed - 1) * 4 + mode) * sizeof(Slot);
          [e setBuffer:logits offset:0 atIndex:0];
          if (mode == 0) {
            struct {
              unsigned M, N, pos, s0, s1;
              float inv_t, lmin, top_p;
              unsigned top_k;
            } a{1, n, 0, seed, 0, 1, -INFINITY, c.p, c.k};
            [e setComputePipelineState:shared];
            [e setBuffer:out offset:offset atIndex:1];
            [e setBytes:&a length:sizeof a atIndex:2];
          } else {
            // Reference draw bypasses both filters on the known eligible prefix.
            const unsigned width = mode == 3 ? keep : n + (mode == 2);
            dankattn::GpuSampler::Args a{width, unsigned(mode == 2), 0, 0, 1,
                                         mode == 3 ? 1.0f : c.p, mode == 3 ? 0u : c.k, 0, seed, 0, 0, UINT32_MAX};
            [e setComputePipelineState:standalone];
            [e setBuffer:mask offset:0 atIndex:1];
            [e setBuffer:out offset:offset atIndex:2];
            [e setBytes:&a length:sizeof a atIndex:3];
          }
          [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
          [e endEncoding];
        }
      }
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) mtl::die("top-p dispatch", cb.error);
      for (unsigned i = 0; i < draws; ++i) {
        auto slots = (const Slot*)out.contents + i * 4;
        auto id = [&](unsigned mode) { return slots[mode].result.chosen; };
        if (id(3) >= keep || id(0) != id(3) || id(1) != id(3) || id(2) != id(3)) {
          fprintf(stderr, "N=%u p=%g k=%u keep=%u seed=%u shared=%u standalone=%u masked=%u reference=%u\n",
                  n, c.p, c.k, keep, i + 1, id(0), id(1), id(2), id(3));
          return 1;
        }
      }
    }
    puts("top-p histogram OK");
  }
}
