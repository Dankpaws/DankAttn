// Run from the repo root on macOS:
// xcrun clang++ -std=c++20 -fobjc-arc -framework Metal -framework Foundation tests/test_sampling_width.mm -o /tmp/test_sampling_width
// /tmp/test_sampling_width
#include "../engine/model.h"

int main() {
  @autoreleasepool {
    mtl::Ctx ctx;
    const auto src = mtl::slurp("engine/kernels/ops.metal");
    auto single = ctx.pipe(src, "sample_rows");
    auto chunk = ctx.pipe(src, "sample_chunk");
    auto merge = ctx.pipe(src, "sample_merge");
    constexpr unsigned M = 16;
    for (unsigned N : {1, 16, 20, 63, 64, 65, 8193}) {
      const unsigned nch = (N + 8191) / 8192;
      auto logits = ctx.buf(M * N * sizeof(float));
      auto map = ctx.buf(N * sizeof(unsigned));
      auto cand = ctx.buf(M * nch * 64 * sizeof(unsigned));
      auto ref = ctx.buf(M * sizeof(unsigned));
      auto one = ctx.buf(M * sizeof(unsigned));
      auto two = ctx.buf(M * sizeof(unsigned));
      for (unsigned i = 0; i < N; ++i) ((unsigned*)map.contents)[i] = N - i;
      // Tied rows prefer low IDs. Other rows put the best logit in the last chunk.
      for (unsigned r = 0; r < M; ++r)
        for (unsigned i = 0; i < N; ++i)
          ((float*)logits.contents)[r * N + i] = r % 2 ? -float(N - i) / 16 : -8.0f;

      for (unsigned mode = 0; mode < 4; ++mode) {
        const unsigned per_row = mode & 1, mapped = mode >> 1;
        qwen::Model::SampleArgs a{M, N, 1, 1, 20, 17, 0, 1, mapped, per_row, 0};
        qwen::Model::RowSamp rows[M];
        constexpr unsigned ks[] = {64, 20, 1, 16};
        for (unsigned r = 0; r < M; ++r)
          rows[r] = {1, 1, ks[r % 4], r + 7, 0, r, 0};
        auto cb = [ctx.q commandBuffer];
        auto run = [&](id<MTLComputePipelineState> pipe, id<MTLBuffer> out) {
          auto e = [cb computeCommandEncoder];
          [e setComputePipelineState:pipe];
          [e setBuffer:logits offset:0 atIndex:0];
          [e setBuffer:out offset:0 atIndex:1];
          [e setBytes:&a length:sizeof a atIndex:2];
          [e setBytes:rows length:sizeof rows atIndex:4];
          if (pipe != chunk) [e setBuffer:map offset:0 atIndex:3];
          if (pipe == merge) [e setBuffer:cand offset:0 atIndex:5];
          auto grid = pipe == chunk ? MTLSizeMake(nch, M, 1) : MTLSizeMake(M, 1, 1);
          [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
          [e endEncoding];
        };
        run(single, one);
        run(chunk, cand);
        run(merge, two);
        // Same random draws with explicitly bounded host inputs.
        a.top_k = std::min(a.top_k, N);
        for (auto& row : rows) row.top_k = std::min(row.top_k, N);
        run(single, ref);
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) mtl::die(cb.error.localizedDescription.UTF8String);
        for (unsigned r = 0; r < M; ++r) {
          unsigned k = per_row ? rows[r].top_k : a.top_k;
          for (unsigned c = 0; c < nch; ++c) {
            const unsigned start = c * 8192, end = std::min(start + 8192, N);
            auto ids = (unsigned*)cand.contents + (r * nch + c) * 64;
            for (unsigned i = 0; i < 64; ++i) {
              if (i < std::min(k, end - start) ? ids[i] < start || ids[i] >= end : ids[i] != UINT32_MAX)
                mtl::die("bad sample_chunk candidate or padding");
            }
          }
          unsigned x = ((unsigned*)one.contents)[r], y = ((unsigned*)two.contents)[r];
          unsigned expected = ((unsigned*)ref.contents)[r];
          if (x != expected || y != expected || x >= N || (r % 2 ? x < N - k : x >= k)) {
            fprintf(stderr, "N=%u per_row=%u row=%u single=%u merge=%u expected=%u\n",
                    N, per_row, r, x, y, expected);
            return 1;
          }
        }
      }
    }
    puts("sampling width OK");
  }
}
