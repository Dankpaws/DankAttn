// LoopCD guide kernel check (runs beside a live server: a few MB of GPU memory).
//   clang++ -std=c++20 -fobjc-arc -O2 bench/lcd_guide_test.mm -framework Metal -framework Foundation -o build/lcd_guide_test
//   build/lcd_guide_test [kernel_dir]
// 1. Compiles inkling2.metal and inkling2_attn.metal (every macro set the engine uses) through the Metal API.
// 2. ink_loopcd_guide on synthetic softcapped rows (200,058 valid of 200,064) against a double-precision port of
//    oMLX's loopcd.guide(): skip off / on, thinking rows, an exact top-2 tie, a peaked row, a flat row.
// 3. ink_softcap_argmax_p1 with cap 0 (argmax only) leaves the row untouched and finds the same argmax as the CPU.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../engine/mtl.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

struct LcdGuideArgs { uint32_t V_valid, V_pad, first_ctrl, skip; float strength; };

static void cpu_guide(const float* f, const float* r, float* out, uint32_t V, uint32_t first_ctrl, bool skip,
                      bool think, double strength) {
  uint32_t i1 = 0;
  for (uint32_t v = 1; v < V; v++) if (f[v] > f[i1]) i1 = v;
  double z = 0.0, s2 = -INFINITY;
  for (uint32_t v = 0; v < V; v++) {
    z += std::exp(double(f[v]) - f[i1]);
    if (v != i1) s2 = std::max(s2, double(f[v]));
  }
  const double margin = (1.0 - std::exp(s2 - f[i1])) / z;
  double w = strength * (1.0 - margin);
  if (skip && think) w = 0.0;
  std::vector<double> g(V);
  for (uint32_t v = 0; v < V; v++) g[v] = double(f[v]) + w * (double(f[v]) - double(r[v]));
  if (!skip) { for (uint32_t v = 0; v < V; v++) out[v] = float(g[v]); return; }
  const uint32_t n = std::min(first_ctrl, V);
  double mf = -INFINITY, mg = -INFINITY;
  for (uint32_t v = 0; v < n; v++) { mf = std::max(mf, double(f[v])); mg = std::max(mg, g[v]); }
  double sf = 0.0, sg = 0.0;
  for (uint32_t v = 0; v < n; v++) { sf += std::exp(double(f[v]) - mf); sg += std::exp(g[v] - mg); }
  const double shift = (mf + std::log(sf)) - (mg + std::log(sg));
  for (uint32_t v = 0; v < V; v++) out[v] = float(v < n ? g[v] + shift : double(f[v]));
}

int main(int argc, char** argv) {
  @autoreleasepool {
    const std::string kdir = argc > 1 ? argv[1] : "engine/kernels/";
    mtl::Ctx C;
    int fails = 0;

    // 1. Compile every kernel source / macro set the Inkling engine builds.
    const std::string ink = mtl::slurp(kdir + "inkling2.metal");
    const std::string att = mtl::slurp(kdir + "inkling2_attn.metal");
    C.pipe(ink, "ink_softcap_argmax_p1");
    auto guide = C.pipe(ink, "ink_loopcd_guide");
    auto p1 = C.pipe(ink, "ink_softcap_argmax_p1");
    for (const char* loc : {"0", "1"})
      for (const char* kv8 : {"0", "1"})
        for (const char* fork : {"0", "1"}) {
          C.pipe(att, "ink_attn_pf_mma", {{"ATT_LOCAL", loc}, {"ATT_KV8", kv8}, {"ATT_FORK", fork}});
          C.pipe(att, "ink_attn_pf_mma2", {{"ATT_LOCAL", loc}, {"ATT_KV8", kv8}, {"ATT_FORK", fork}});
          C.pipe(att, "ink_attn_split_gqa", {{"ATT_LOCAL", loc}, {"ATT_KV8", kv8}, {"ATT_FORK", fork}});
        }
    printf("compile: inkling2.metal + inkling2_attn.metal (8 macro sets, incl. ink_attn_pf_mma2) OK\n");

    // 2. Guide vs CPU.
    const uint32_t Vv = 200058, Vp = 200064, FC = 199998;
    const uint32_t R = 8;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<float> f(size_t(R) * Vp, 0.0f), r(size_t(R) * Vp, 0.0f);
    auto cap = [](float x) { return std::tanh(x / 30.0f) * 30.0f; };
    for (uint32_t m = 0; m < R; m++)
      for (uint32_t v = 0; v < Vv; v++) {
        f[size_t(m) * Vp + v] = cap(nd(rng));
        r[size_t(m) * Vp + v] = cap(f[size_t(m) * Vp + v] + 0.7f * nd(rng));
      }
    // row 2: exact top-2 tie; row 3: peaked; row 4: flat; row 5: peak on a control token
    f[2 * Vp + 10] = 29.0f; f[2 * Vp + 20] = 29.0f;
    f[3 * Vp + 7] = 29.5f;
    for (uint32_t v = 0; v < Vv; v++) f[4 * Vp + v] = 0.25f;
    f[5 * Vp + 200008] = 29.9f;
    std::vector<uint32_t> think = {0, 1, 0, 0, 0, 0, 1, 0};

    id<MTLBuffer> bf = [C.dev newBufferWithBytes:f.data() length:f.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bt = [C.dev newBufferWithBytes:think.data() length:think.size() * 4 options:MTLResourceStorageModeShared];
    for (uint32_t skip = 0; skip < 2; skip++) {
      id<MTLBuffer> bio = [C.dev newBufferWithBytes:r.data() length:r.size() * 4 options:MTLResourceStorageModeShared];
      LcdGuideArgs ga{Vv, Vp, FC, skip, 0.5f};
      id<MTLCommandBuffer> cb = [C.q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:guide];
      [e setBuffer:bf offset:0 atIndex:0];
      [e setBuffer:bio offset:0 atIndex:1];
      [e setBuffer:bt offset:0 atIndex:2];
      [e setBytes:&ga length:sizeof(ga) atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(R, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      const float* got = (const float*)[bio contents];
      std::vector<float> want(Vv);
      for (uint32_t m = 0; m < R; m++) {
        cpu_guide(&f[size_t(m) * Vp], &r[size_t(m) * Vp], want.data(), Vv, FC, skip != 0, think[m] != 0, 0.5);
        double md = 0.0, mref = 0.0;
        uint32_t ag = 0, aw = 0;
        for (uint32_t v = 0; v < Vv; v++) {
          md = std::max(md, std::fabs(double(got[size_t(m) * Vp + v]) - want[v]));
          mref = std::max(mref, std::fabs(double(want[v])));
          if (got[size_t(m) * Vp + v] > got[size_t(m) * Vp + ag]) ag = v;
          if (want[v] > want[aw]) aw = v;
        }
        const bool ok = md <= 2e-4 * std::max(1.0, mref) && ag == aw;
        if (!ok) fails++;
        printf("guide skip=%u row %u think=%u: max|gpu-cpu| %.2e (scale %.1f), argmax %u/%u %s\n", skip, m, think[m],
               md, mref, ag, aw, ok ? "OK" : "FAIL");
      }
    }

    // 3. Argmax-only p1 (cap 0) on row 0 of f: values untouched, same argmax as the CPU.
    {
      id<MTLBuffer> bl = [C.dev newBufferWithBytes:f.data() length:size_t(Vp) * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> pv = [C.dev newBufferWithLength:64 * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> pi = [C.dev newBufferWithLength:64 * 4 options:MTLResourceStorageModeShared];
      const float zero = 0.0f;
      id<MTLCommandBuffer> cb = [C.q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:p1];
      [e setBuffer:bl offset:0 atIndex:0];
      [e setBuffer:pv offset:0 atIndex:1];
      [e setBuffer:pi offset:0 atIndex:2];
      [e setBytes:&Vv length:4 atIndex:3];
      [e setBytes:&Vp length:4 atIndex:4];
      [e setBytes:&zero length:4 atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(1, 64, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      const bool same = memcmp([bl contents], f.data(), size_t(Vv) * 4) == 0;
      float bv = -1e30f; uint32_t bi = 0;
      for (uint32_t k = 0; k < 64; k++) {
        const float v = ((const float*)[pv contents])[k];
        const uint32_t i = ((const uint32_t*)[pi contents])[k];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
      }
      uint32_t aw = 0;
      for (uint32_t v = 1; v < Vv; v++) if (f[v] > f[aw]) aw = v;
      const bool ok = same && bi == aw;
      if (!ok) fails++;
      printf("argmax-only p1: row untouched %s, argmax %u/%u %s\n", same ? "yes" : "NO", bi, aw, ok ? "OK" : "FAIL");
    }
    printf("%s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
  }
}
