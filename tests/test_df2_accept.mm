// Run from the repo root with the same flags as test_sampling_width.mm.
#include "../engine/model.h"
#include <cassert>

int main() {
  @autoreleasepool {
    mtl::Ctx ctx;
    auto pipe = ctx.pipe(mtl::slurp("engine/kernels/df2.metal"), "df2_gpu_accept");
    auto acc = ctx.buf(8 * sizeof(unsigned));
    auto next = ctx.buf(4 * sizeof(unsigned));
    constexpr unsigned off = UINT32_MAX;
    for (unsigned eos : {1u, 2u, 3u, 9u})
      for (unsigned budget : {0u, 1u, 2u, 3u, off})
        for (unsigned close : {1u, 2u, 9u})
          for (unsigned left : {1u, 3u, 4u})
            for (unsigned stop : {2u, 8u}) {
              unsigned v[] = {0, 1, 2, 3}, g[] = {1, 2, 3, 4};
              qwen::Model::Df2AccArgs a{3, 4, 10, 99, left, budget, close, eos, 1, {stop}};
              auto host = qwen::Model::cut_drafts(g, 3, left, eos, {a.stops, 1}, budget, close);
              unsigned expected = std::min({3u, left - 1, eos - 1, stop - 1});
              if (budget != off && close > std::max(1u, budget))
                expected = std::min(expected, std::max(1u, budget) - 1);
              assert(host == expected);
              auto cb = [ctx.q commandBuffer];
              auto e = [cb computeCommandEncoder];
              [e setComputePipelineState:pipe];
              [e setBytes:v length:sizeof v atIndex:0];
              [e setBytes:g length:sizeof g atIndex:1];
              [e setBuffer:acc offset:0 atIndex:2];
              [e setBuffer:next offset:0 atIndex:3];
              [e setBytes:&a length:sizeof a atIndex:4];
              [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
              [e endEncoding];
              [cb commit];
              [cb waitUntilCompleted];
              assert(!cb.error);
              auto out = (unsigned*)acc.contents;
              assert(out[0] == expected && out[1] == expected + 1 && out[2] == g[expected]);
              assert(out[3] == 11 + expected && ((unsigned*)next.contents)[0] == g[expected]);
            }
    puts("DF2 host and GPU acceptance passed");
  }
}
