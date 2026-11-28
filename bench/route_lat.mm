// route_lat: per-dispatch latency of h4_route variants (engine/kernels/hy4.metal) at Hy4's shape, measured as
// 400 dependent dispatches in one serial encoder minus the same count of an empty kernel. Small buffers only:
// safe beside a serving engine. Build: sh build.sh bench/route_lat (or clang++ like the other benches).
#include "../engine/mtl.h"
#include <cstdio>
#include <random>
#include <vector>

struct RouteArgs { uint32_t M, E, topk, Nin, lat, I; float scale; };

int main(int argc, char** argv) {
  @autoreleasepool {
    mtl::Ctx C;
    std::string src = mtl::slurp(mtl::tree_root() + "/engine/kernels/hy4.metal");
    const char* extra = R"MSL(
kernel void rl_empty(device uint* d [[buffer(2)]], uint m [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
  if (tid == 0 && m == 0xFFFFFFFFu) d[0] = 1u;
}
)MSL";
    src += extra;
    const uint32_t M = argc > 1 ? atoi(argv[1]) : 1, N = argc > 2 ? atoi(argv[2]) : 400;
    RouteArgs a{M, 512, 16, 512 + 1536 + 3072, 1536, 1536, 2.5f};
    std::mt19937 rng(3);
    std::normal_distribution<float> nd;
    id<MTLBuffer> Y = C.buf(size_t(M) * a.Nin * 4), bias = C.buf(512 * 4), topi = C.buf(size_t(M) * 16 * 4),
                  topw = C.buf(size_t(M) * 16 * 4), lat = C.buf(size_t(16) * 1536 * 2 + 4096),
                  mo = C.buf(size_t(16) * 3072 * 2 + 4096);
    for (size_t i = 0; i < size_t(M) * a.Nin; i++) ((float*)Y.contents)[i] = nd(rng);
    for (int i = 0; i < 512; i++) ((float*)bias.contents)[i] = 0.01f * nd(rng);
    auto time = [&](const char* fn) {
      id<MTLComputePipelineState> p = C.pipe(src, fn);
      double best = 1e9;
      for (int it = 0; it < 7; it++) {
        id<MTLCommandBuffer> cb = [C.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];  // serial: each dispatch waits for the last
        [e setComputePipelineState:p];
        [e setBuffer:Y offset:0 atIndex:0]; [e setBuffer:bias offset:0 atIndex:1];
        [e setBuffer:topi offset:0 atIndex:2]; [e setBuffer:topw offset:0 atIndex:3];
        [e setBuffer:lat offset:0 atIndex:4]; [e setBuffer:mo offset:0 atIndex:5];
        [e setBytes:&a length:sizeof a atIndex:6];
        for (uint32_t k = 0; k < N; k++)
          [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const double us = (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / N;
        if (it > 0) best = std::min(best, us);
      }
      return best;
    };
    std::vector<uint32_t> ref;
    auto grab = [&]() { return std::vector<uint32_t>((uint32_t*)topi.contents, (uint32_t*)topi.contents + M * 16); };
    std::vector<float> refw;
    auto grabw = [&]() { return std::vector<float>((float*)topw.contents, (float*)topw.contents + M * 16); };
    const double t0 = time("rl_empty");
    printf("M=%u, %u dependent dispatches: empty kernel %.2f us/dispatch\n", M, N, t0);
    for (const char* fn : {"h4_route", "h4_route_m", "h4_route_p1", "h4_route_p6", "h4_route_p2", "h4_route_p4"}) {
      memset(topi.contents, 0, topi.length); memset(topw.contents, 0, topw.length);
      const double t = time(fn);
      std::string chk;
      if (!strcmp(fn, "h4_route")) { ref = grab(); refw = grabw(); }
      else if (!strcmp(fn, "h4_route_m") || !strcmp(fn, "h4_route_p1"))
        chk = (grab() == ref && memcmp(grabw().data(), refw.data(), refw.size() * 4) == 0) ? "  topi/topw bit-identical" : "  DIFFER";
      printf("%-14s %7.2f us/dispatch  (+%.2f over empty)%s\n", fn, t, t - t0, chk.c_str());
    }
  }
  return 0;
}
