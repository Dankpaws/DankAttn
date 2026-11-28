// Results and conclusions: hy4/ARCHITECTURE_AND_PERF.md, Tested & Rejected item 9 (2026-11-28). Args: K G dispatch_tgs weight_tiles.
// natp: prefill-shaped W4 probe. A threadgroup of 4 simdgroups owns one 32-col weight stream and
// 64 rows (16 per simdgroup), like mmpg (MMP_CH=4, NF=1): per chunk of 4 k-steps, each simdgroup
// stages one k-step of weights in threadgroup memory, then every simdgroup runs all 4.
//   refg: stage unpacked bf16 (2 KB per k-step, current design)  -> coop wb from TG -> run
//   natg: stage raw packed int4 (512 B per k-step)                -> tensor<threadgroup int4b> -> run
//   natd: no staging; every simdgroup runs on the device tensor tile (L1-shared)
// Build: clang++ -std=c++20 -O2 -fobjc-arc natp.mm -framework Metal -framework Foundation -o natp
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static const char* kSrc = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
constant constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
struct A { uint K, G, wmod; };

kernel void idx(device int* L [[buffer(0)]], device int* R [[buffer(1)]], device int* D [[buffer(2)]],
                ushort l [[thread_index_in_simdgroup]]) {
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto wb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto c = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(xa)>, remove_addrspace_t<decltype(wb)>, float>();
  for (ushort i = 0; i < 16; i++) { auto ix = xa.get_multidimensional_index(i); L[(l * 16 + i) * 2] = ix[0]; L[(l * 16 + i) * 2 + 1] = ix[1]; }
  for (ushort i = 0; i < 32; i++) { auto ix = wb.get_multidimensional_index(i); R[(l * 32 + i) * 2] = ix[0]; R[(l * 32 + i) * 2 + 1] = ix[1]; }
  for (ushort i = 0; i < 16; i++) { auto ix = c.get_multidimensional_index(i); D[(l * 16 + i) * 2] = ix[0]; D[(l * 16 + i) * 2 + 1] = ix[1]; }
}

// X: [sg 4][ks][lane][16] bf16 in xa order. WR: [t][ks][lane] uint4 (permuted). WT: [t][ks][32 n][16 B].
// S: [t][K/G][32] float. Y: [t][sg][lane][16].
#define PRE                                                                                   \
  const uint t = tt % a.wmod;                                                                 \
  const uint KS = a.K / 32, KPG = a.G / 32;                                                   \
  matmul2d<desc, execution_simdgroup> op;
#define XLOAD(ks)                                                                             \
  { const device bfloat4* xp = (const device bfloat4*)(X + ((size_t(sg) * KS + (ks)) * 32 + l) * 16); \
    for (int q = 0; q < 4; q++) { bfloat4 xv = xp[q]; xa[4*q] = xv.x; xa[4*q+1] = xv.y; xa[4*q+2] = xv.z; xa[4*q+3] = xv.w; } }
#define SCALE(ks)                                                                             \
  if (((ks) + 1) % KPG == 0) {                                                                \
    const device float* sp = S + (size_t(t) * (a.K / a.G) + (ks) / KPG) * 32;               \
    for (ushort i = 0; i < 16; i++) { acc[i] = fma(c[i], sp[nidx[i]], acc[i]); c[i] = 0.0f; } \
  }
#define OUT for (ushort i = 0; i < 16; i++) Y[((size_t(t) * 4 + sg) * 32 + l) * 16 + i] = acc[i];
#define NIDX                                                                                  \
  ushort nidx[16];                                                                            \
  for (ushort i = 0; i < 16; i++) nidx[i] = c.get_multidimensional_index(i)[0];               \
  float acc[16];                                                                              \
  for (int i = 0; i < 16; i++) { acc[i] = 0.0f; c[i] = 0.0f; }

kernel void refg(device const uint4* WR [[buffer(0)]], device const uchar* WT [[buffer(1)]],
                 device const bfloat* X [[buffer(2)]], device const float* S [[buffer(3)]],
                 device float* Y [[buffer(4)]], constant A& a [[buffer(5)]],
                 uint tt [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                 ushort l [[thread_index_in_simdgroup]]) {
  PRE
  threadgroup bfloat4 Wt[4][8][32];
  auto xa = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto wb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto c = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(xa)>, remove_addrspace_t<decltype(wb)>, float>();
  NIDX
  for (uint kc = 0; kc < KS; kc += 4) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      const uint4 v = WR[(size_t(t) * KS + kc + sg) * 32 + l];
      const uint w4[4] = {v.x, v.y, v.z, v.w};
      bfloat e[32];
#pragma clang loop unroll(full)
      for (int j = 0; j < 4; j++)
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; i++) {
          e[8 * j + i] = bfloat(float(int((w4[j] >> (8 * i)) & 15u) - 8));
          e[8 * j + 4 + i] = bfloat(float(int((w4[j] >> (8 * i + 4)) & 15u) - 8));
        }
      for (int q = 0; q < 8; q++) Wt[sg][q][l] = bfloat4(e[4*q], e[4*q+1], e[4*q+2], e[4*q+3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint u = 0; u < 4; u++) {
      const uint ks = kc + u;
      for (int q = 0; q < 8; q++) { bfloat4 w = Wt[u][q][l]; wb[4*q] = w.x; wb[4*q+1] = w.y; wb[4*q+2] = w.z; wb[4*q+3] = w.w; }
      XLOAD(ks)
      op.run(xa, wb, c);
      SCALE(ks)
    }
  }
  OUT
}

kernel void natg(device const uint4* WR [[buffer(0)]], device const uchar* WT [[buffer(1)]],
                 device const bfloat* X [[buffer(2)]], device const float* S [[buffer(3)]],
                 device float* Y [[buffer(4)]], constant A& a [[buffer(5)]],
                 uint tt [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                 ushort l [[thread_index_in_simdgroup]]) {
  PRE
  threadgroup uint4 Wq[4][32];  // 512 B per k-step
  auto xa = op.template get_left_input_cooperative_tensor<bfloat, int4b_format, float>();
  tensor<threadgroup int4b_format, dextents<int, 2>, metal::tensor_inline> w0((threadgroup uchar*)&Wq[0][0], dextents<int, 2>(32, 32));
  auto c = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(xa)>, remove_addrspace_t<decltype(w0)>, float>();
  NIDX
  const device uint4* wt4 = (const device uint4*)WT + size_t(t) * KS * 32;
  for (uint kc = 0; kc < KS; kc += 4) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Wq[sg][l] = wt4[(kc + sg) * 32 + l];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint u = 0; u < 4; u++) {
      const uint ks = kc + u;
      tensor<threadgroup int4b_format, dextents<int, 2>, metal::tensor_inline> wk((threadgroup uchar*)&Wq[u][0], dextents<int, 2>(32, 32));
      XLOAD(ks)
      op.run(xa, wk, c);
      SCALE(ks)
    }
  }
  OUT
}

kernel void natd(device const uint4* WR [[buffer(0)]], device const uchar* WT [[buffer(1)]],
                 device const bfloat* X [[buffer(2)]], device const float* S [[buffer(3)]],
                 device float* Y [[buffer(4)]], constant A& a [[buffer(5)]],
                 uint tt [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                 ushort l [[thread_index_in_simdgroup]]) {
  PRE
  auto xa = op.template get_left_input_cooperative_tensor<bfloat, int4b_format, float>();
  device const uchar* base = WT + size_t(t) * KS * 512;
  tensor<device int4b_format, dextents<int, 2>, metal::tensor_inline> w0((device uchar*)base, dextents<int, 2>(32, 32));
  auto c = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(xa)>, remove_addrspace_t<decltype(w0)>, float>();
  NIDX
  for (uint ks = 0; ks < KS; ks++) {
    tensor<device int4b_format, dextents<int, 2>, metal::tensor_inline> wk((device uchar*)(base + size_t(ks) * 512), dextents<int, 2>(32, 32));
    XLOAD(ks)
    op.run(xa, wk, c);
    SCALE(ks)
  }
  OUT
}
)MSL";

static uint16_t f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return u >> 16; }

int main(int argc, char** argv) {
  @autoreleasepool {
    const uint K = argc > 1 ? atoi(argv[1]) : 4096, G = argc > 2 ? atoi(argv[2]) : 64;
    const uint ndisp = argc > 3 ? atoi(argv[3]) : 4096, ntile = argc > 4 ? atoi(argv[4]) : 64;
    const uint KS = K / 32;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    MTLCompileOptions* o = [MTLCompileOptions new];
    o.languageVersion = MTLLanguageVersion4_1; o.mathMode = MTLMathModeSafe;
    o.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    NSError* e = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(kSrc) options:o error:&e];
    if (!lib) { printf("compile FAIL: %s\n", e.localizedDescription.UTF8String); return 1; }
    auto P = [&](const char* fn) { NSError* er = nil; auto p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(fn)] error:&er]; if (!p) printf("pipe %s: %s\n", fn, er.localizedDescription.UTF8String); return p; };
    id<MTLComputePipelineState> pidx = P("idx"), pr = P("refg"), pg = P("natg"), pd = P("natd");
    if (!pidx || !pr || !pg || !pd) return 1;
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLBuffer> bL = [dev newBufferWithLength:4 * 1024 options:0], bR = [dev newBufferWithLength:4 * 2048 options:0], bD = [dev newBufferWithLength:4 * 1024 options:0];
    { auto cb = [q commandBuffer]; auto en = [cb computeCommandEncoder]; [en setComputePipelineState:pidx];
      [en setBuffer:bL offset:0 atIndex:0]; [en setBuffer:bR offset:0 atIndex:1]; [en setBuffer:bD offset:0 atIndex:2];
      [en dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; [en endEncoding]; [cb commit]; [cb waitUntilCompleted]; }
    const int* Li = (const int*)bL.contents; const int* Ri = (const int*)bR.contents;
    std::mt19937 rng(5); std::normal_distribution<float> nd; std::uniform_int_distribution<int> ud(-8, 7);
    std::vector<uint16_t> Xl(64 * K); for (auto& x : Xl) x = f2bf(nd(rng) * 3.0f);
    std::vector<int8_t> Wl(size_t(ntile) * 32 * K); for (auto& w : Wl) w = ud(rng);
    std::vector<float> Sv(size_t(ntile) * (K / G) * 32); for (auto& s : Sv) s = std::fabs(nd(rng)) * 0.01f + 1e-3f;
    std::vector<uint16_t> Xp(size_t(4) * KS * 32 * 16);
    for (int sg = 0; sg < 4; sg++) for (uint ks = 0; ks < KS; ks++) for (int l = 0; l < 32; l++) for (int i = 0; i < 16; i++) {
      int k = Li[(l * 16 + i) * 2], m = Li[(l * 16 + i) * 2 + 1];
      Xp[((size_t(sg) * KS + ks) * 32 + l) * 16 + i] = Xl[(sg * 16 + m) * K + ks * 32 + k];
    }
    std::vector<uint32_t> WR(size_t(ntile) * KS * 32 * 4, 0);
    std::vector<uint8_t> WT(size_t(ntile) * KS * 512, 0);
    for (uint t = 0; t < ntile; t++) for (uint ks = 0; ks < KS; ks++) {
      for (int l = 0; l < 32; l++) {
        uint32_t* w = &WR[((size_t(t) * KS + ks) * 32 + l) * 4];
        for (int el = 0; el < 32; el++) {
          int k = Ri[(l * 32 + el) * 2], n = Ri[(l * 32 + el) * 2 + 1];
          int code = Wl[(size_t(t) * 32 + n) * K + ks * 32 + k];
          int j = el / 8, r = el % 8; w[j] |= uint32_t((code + 8) & 15) << (8 * (r & 3) + 4 * (r >> 2));
        }
      }
      uint8_t* d = &WT[(size_t(t) * KS + ks) * 512];
      for (int n = 0; n < 32; n++) for (int k = 0; k < 32; k++) d[n * 16 + k / 2] |= uint8_t((Wl[(size_t(t) * 32 + n) * K + ks * 32 + k] & 15) << (4 * (k & 1)));
    }
    id<MTLBuffer> bWR = [dev newBufferWithBytes:WR.data() length:WR.size() * 4 options:0];
    id<MTLBuffer> bWT = [dev newBufferWithBytes:WT.data() length:WT.size() options:0];
    id<MTLBuffer> bX = [dev newBufferWithBytes:Xp.data() length:Xp.size() * 2 options:0];
    id<MTLBuffer> bS = [dev newBufferWithBytes:Sv.data() length:Sv.size() * 4 options:0];
    const size_t ny = size_t(ntile) * 4 * 512;
    id<MTLBuffer> bY[3] = {[dev newBufferWithLength:ny * 4 options:0], [dev newBufferWithLength:ny * 4 options:0], [dev newBufferWithLength:ny * 4 options:0]};
    struct { uint K, G, wmod; } aa = {K, G, ntile};
    auto run = [&](id<MTLComputePipelineState> p, id<MTLBuffer> y, int iters) {
      double best = 1e9;
      for (int it = 0; it < iters; it++) {
        auto cb = [q commandBuffer]; auto en = [cb computeCommandEncoder]; [en setComputePipelineState:p];
        [en setBuffer:bWR offset:0 atIndex:0]; [en setBuffer:bWT offset:0 atIndex:1]; [en setBuffer:bX offset:0 atIndex:2];
        [en setBuffer:bS offset:0 atIndex:3]; [en setBuffer:y offset:0 atIndex:4]; [en setBytes:&aa length:sizeof(aa) atIndex:5];
        [en dispatchThreadgroups:MTLSizeMake(ndisp, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; [en endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3; if (it > 0 && ms < best) best = ms;
      }
      return best;
    };
    id<MTLComputePipelineState> ps[3] = {pr, pg, pd};
    double tm[3];
    for (int w = 0; w < 30; w++) run(ps[w % 3], bY[w % 3], 1);  // clocks up
    for (int i = 0; i < 3; i++) tm[i] = 1e9;
    for (int r = 0; r < 8; r++) for (int j = 0; j < 3; j++) { int i = (r & 1) ? 2 - j : j; tm[i] = std::min(tm[i], run(ps[i], bY[i], 2)); }
    const float* y0 = (const float*)bY[0].contents;
    size_t d1 = 0, d2 = 0;
    for (size_t i = 0; i < ny; i++) { d1 += memcmp(&y0[i], &((const float*)bY[1].contents)[i], 4) != 0; d2 += memcmp(&y0[i], &((const float*)bY[2].contents)[i], 4) != 0; }
    const double wbytes = double(ndisp) * 32 * K / 2;  // weight bytes streamed (4-bit)
    printf("K=%u G=%u disp=%u wtiles=%u 64 rows/TG: bit-diff natg %zu natd %zu of %zu | refg %.3f ms [%.0f GB/s]  natg %.3f ms %.2fx  natd %.3f ms %.2fx\n",
           K, G, ndisp, ntile, d1, d2, ny, tm[0], wbytes / tm[0] / 1e6, tm[1], tm[1] / tm[0], tm[2], tm[2] / tm[0]);
  }
  return 0;
}
