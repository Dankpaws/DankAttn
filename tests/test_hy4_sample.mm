// From repo root on Apple Silicon, build with
// xcrun clang++ -O2 -std=c++20 -fobjc-arc -framework Metal -framework Foundation tests/test_hy4_sample.mm -o /tmp/test_hy4_sample
#include "../engine/core/gpu_sample.h"
#include <cmath>
#include <limits>
#include <random>

int main() {
  @autoreleasepool {
    mtl::Ctx ctx;
    const auto src = mtl::slurp("engine/kernels/sampling.metal");
    const std::map<std::string,std::string> defs{{"DANK_SAMPLING_STANDALONE","1"},{"DANK_SAMPLING_ROWS","1"}};
    auto one = ctx.pipe(src, "dank_sample_rows", defs);
    auto split = ctx.pipe(src, "dank_sample_parts", defs);
    auto merge = ctx.pipe(src, "dank_sample_merge", defs);
    constexpr unsigned M = 16;
    auto partial = ctx.buf(M * 256 * 8);
    auto ref = ctx.buf(M * sizeof(unsigned));
    auto result = ctx.buf(M * sizeof(unsigned));
    std::mt19937 rng(95223);
    std::uniform_real_distribution<float> uniform(-17.5f, 3.0f);
    unsigned compared = 0;
    for (unsigned N : {1,31,32,113,1024,8195,120832,120833}) {
      auto logits = ctx.buf(size_t(M) * N * sizeof(float));
      for (unsigned rep = 0; rep < 24; ++rep) {
        @autoreleasepool {
          dankattn::GpuSampler::Args args[M];
          constexpr float temps[] = {0,0.01f,0.25f,0.9f,1.0f,1.5f,5.0f};
          for (unsigned r = 0; r < M; ++r) {
            float* l = (float*)logits.contents + size_t(r) * N;
            float t = temps[(r+rep) % std::size(temps)];
            for (unsigned j = 0; j < N; ++j) {
              if (r == 0) l[j] = j & 1 ? INFINITY : NAN;
              else if (r == 1) l[j] = -INFINITY;
              else if (r == 2) l[j] = 0.0f;
              else if (r == 3) l[j] = j == N-1 || j == N/3 || j == N/7 ? 5.0f : -3.5f;
              else if (r == 4) l[j] = j == N/2 ? std::numeric_limits<float>::max() : -3.5f;
              else if (r == 5) l[j] = j == N-1 ? -4.0f : -INFINITY;
              else if (r == 6) l[j] = j % 9 ? uniform(rng) : NAN;
              else if (r == 7) l[j] = float(j % 8) * 0.125f;
              else l[j] = uniform(rng);
            }
            args[r] = {N,0,0,0,t,1,0,0,uint32_t(rng()),uint32_t(rng()),uint32_t(rng()),UINT32_MAX};
          }
          for (unsigned parts : {1,31,64,128,160,256}) {
            auto cb = [ctx.q commandBuffer];
            auto e = [cb computeCommandEncoder];
            [e setComputePipelineState:one];
            [e setBuffer:logits offset:0 atIndex:0];
            [e setBuffer:ref offset:0 atIndex:1];
            [e setBytes:args length:sizeof args atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(M,1,1) threadsPerThreadgroup:MTLSizeMake(1024,1,1)];
            [e setComputePipelineState:split];
            [e setBuffer:partial offset:0 atIndex:1];
            [e setBytes:&parts length:sizeof parts atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(parts,M,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [e setComputePipelineState:merge];
            [e setBuffer:partial offset:0 atIndex:0];
            [e setBuffer:result offset:0 atIndex:1];
            [e setBytes:&parts length:sizeof parts atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(M,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) mtl::die(cb.error.localizedDescription.UTF8String);
            for (unsigned r=0;r<M;++r) {
              auto want = ((unsigned*)ref.contents)[r], got = ((unsigned*)result.contents)[r];
              if (want != got) {
                fprintf(stderr,"N=%u rep=%u row=%u T=%g parts=%u want=%u got=%u\n",N,rep,r,args[r].temp,parts,want,got);
                return 1;
              }
              ++compared;
            }
          }
        }
      }
    }
    printf("exact sampler comparisons %u passed\n",compared);
  }
}
