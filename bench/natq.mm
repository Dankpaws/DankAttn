// Results and conclusions: hy4/ARCHITECTURE_AND_PERF.md, Tested & Rejected item 9 (2026-11-28).
// Args: K G dispatch_tgs reps weight_tiles [bits 4|8] [lv0 0|1]. Keep weight_tiles small beside a live engine.
// natq: does matmul2d with a native int4b/int8 right operand match the register-unpack (bf16) path
// bit for bit, and is it cheaper per k-step?  One simdgroup = one 16x32 output tile over K.
// Build: clang++ -std=c++20 -O2 -fobjc-arc natq.mm -framework Metal -framework Foundation -o natq
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static const char* kSrc = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
constant constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

// index dump: left (16x32) and right (32x32) cooperative tensor element -> (ix0, ix1)
kernel void idx(device int* L [[buffer(0)]], device int* R [[buffer(1)]], device int* D [[buffer(2)]],
                ushort l [[thread_index_in_simdgroup]]) {
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto wb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto c = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(xa)>, remove_addrspace_t<decltype(wb)>, float>();
  for (ushort i = 0; i < xa.get_capacity(); i++) { auto ix = xa.get_multidimensional_index(i); L[(l * 16 + i) * 2] = ix[0]; L[(l * 16 + i) * 2 + 1] = ix[1]; }
  for (ushort i = 0; i < wb.get_capacity(); i++) { auto ix = wb.get_multidimensional_index(i); R[(l * 32 + i) * 2] = ix[0]; R[(l * 32 + i) * 2 + 1] = ix[1]; }
  for (ushort i = 0; i < c.get_capacity(); i++) { auto ix = c.get_multidimensional_index(i); D[(l * 16 + i) * 2] = ix[0]; D[(l * 16 + i) * 2 + 1] = ix[1]; }
  if (l == 0) { L[1024] = xa.get_capacity(); R[2048] = wb.get_capacity(); D[1024] = c.get_capacity(); }
}

struct A { uint K, G, ntile, reps, wmod; };

// X: per tile-independent, [ks][lane][16] bf16 pre-permuted to xa order (shared by all tiles)
// WR (ref): [tile][ks][lane] uint4 (W4) or 2x uint4 (W8), pre-permuted to wb order
// WN (native): [tile][32 n][K] codes, packed along K (W4: 2 per byte)
// S: [tile][K/G][32] float group scales; Y: [tile][16][32] float (destination order)
#define SCALE_STEP(KPG)                                                              \
  if ((ks + 1) % (KPG) == 0) {                                                       \
    for (ushort i = 0; i < 16; i++) {                                                \
      auto ix = c.get_multidimensional_index(i);                                     \
      acc[i] = fma(c[i], S[(size_t(t) * (a.K / a.G) + ks / (KPG)) * 32 + ix[0]], acc[i]); \
      c[i] = 0.0f;                                                                   \
    }                                                                                \
  }
#define STORE_OUT                                                                    \
  for (ushort i = 0; i < 16; i++) Y[(size_t(t) * 32 + l) * 16 + i] = acc[i];

kernel void ref4(device const uint4* WR [[buffer(0)]], device const uchar* WN [[buffer(1)]],
                 device const bfloat* X [[buffer(2)]], device const float* S [[buffer(3)]],
                 device float* Y [[buffer(4)]], constant A& a [[buffer(5)]],
                 uint tt [[threadgroup_position_in_grid]], ushort l [[thread_index_in_simdgroup]]) {
  const uint t = tt % a.wmod;
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto wb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto c = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(xa)>, remove_addrspace_t<decltype(wb)>, float>();
  const uint KS = a.K / 32, KPG = a.G / 32;
  float acc[16];
  for (int i = 0; i < 16; i++) { acc[i] = 0.0f; c[i] = 0.0f; }
  for (uint r = 0; r < a.reps; r++)
  for (uint ks = 0; ks < KS; ks++) {
    const uint4 v = WR[(size_t(t) * KS + ks) * 32 + l];
    const uint w4[4] = {v.x, v.y, v.z, v.w};
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; j++)
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; i++) {
        wb[8 * j + i] = bfloat(float(int((w4[j] >> (8 * i)) & 15u) - 8));
        wb[8 * j + 4 + i] = bfloat(float(int((w4[j] >> (8 * i + 4)) & 15u) - 8));
      }
    const device bfloat4* xp = (const device bfloat4*)(X + (size_t(ks) * 32 + l) * 16);
    for (int q = 0; q < 4; q++) { bfloat4 xv = xp[q]; xa[4*q] = xv.x; xa[4*q+1] = xv.y; xa[4*q+2] = xv.z; xa[4*q+3] = xv.w; }
    op.run(xa, wb, c);
    SCALE_STEP(KPG)
  }
  STORE_OUT
}

kernel void ref8(device const uint4* WR [[buffer(0)]], device const uchar* WN [[buffer(1)]],
                 device const bfloat* X [[buffer(2)]], device const float* S [[buffer(3)]],
                 device float* Y [[buffer(4)]], constant A& a [[buffer(5)]],
                 uint tt [[threadgroup_position_in_grid]], ushort l [[thread_index_in_simdgroup]]) {
  const uint t = tt % a.wmod;
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto wb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto c = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(xa)>, remove_addrspace_t<decltype(wb)>, float>();
  const uint KS = a.K / 32, KPG = a.G / 32;
  float acc[16];
  for (int i = 0; i < 16; i++) { acc[i] = 0.0f; c[i] = 0.0f; }
  for (uint r = 0; r < a.reps; r++)
  for (uint ks = 0; ks < KS; ks++) {
    const uint4 v0 = WR[((size_t(t) * KS + ks) * 32 + l) * 2], v1 = WR[((size_t(t) * KS + ks) * 32 + l) * 2 + 1];
    const uint w8[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma clang loop unroll(full)
    for (int j = 0; j < 8; j++) {
      const float4 f4 = float4(as_type<char4>(w8[j]));
      wb[4*j] = bfloat(f4.x); wb[4*j+1] = bfloat(f4.y); wb[4*j+2] = bfloat(f4.z); wb[4*j+3] = bfloat(f4.w);
    }
    const device bfloat4* xp = (const device bfloat4*)(X + (size_t(ks) * 32 + l) * 16);
    for (int q = 0; q < 4; q++) { bfloat4 xv = xp[q]; xa[4*q] = xv.x; xa[4*q+1] = xv.y; xa[4*q+2] = xv.z; xa[4*q+3] = xv.w; }
    op.run(xa, wb, c);
    SCALE_STEP(KPG)
  }
  STORE_OUT
}

#ifndef NT
#define NT int4b_format
#endif
#if NBITS == 4
typedef device uchar* nptr_t;
#else
typedef device int8_t* nptr_t;
#endif
// native: right operand is a device tensor view [n][k] of NT codes (transposed right, K fastest)
kernel void nat(device const uint4* WR [[buffer(0)]], device const uchar* WN [[buffer(1)]],
                device const bfloat* X [[buffer(2)]], device const float* S [[buffer(3)]],
                device float* Y [[buffer(4)]], constant A& a [[buffer(5)]],
                uint tt [[threadgroup_position_in_grid]], ushort l [[thread_index_in_simdgroup]]) {
  const uint t = tt % a.wmod;
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<bfloat, NT, float>();
  const uint KS = a.K / 32, KPG = a.G / 32;
  const uint bpr = a.K * NBITS / 8;  // bytes per n row
  tensor<device NT, dextents<int, 2>, metal::tensor_inline> Wt((nptr_t)(WN + size_t(t) * 32 * bpr), dextents<int, 2>(a.K, 32));
  auto w0 = Wt.template slice<32, 32>(0, 0);
  auto c = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(xa)>, remove_addrspace_t<decltype(w0)>, float>();
  float acc[16];
  for (int i = 0; i < 16; i++) { acc[i] = 0.0f; c[i] = 0.0f; }
  for (uint r = 0; r < a.reps; r++)
  for (uint ks = 0; ks < KS; ks++) {
    const device bfloat4* xp = (const device bfloat4*)(X + (size_t(ks) * 32 + l) * 16);
    for (int q = 0; q < 4; q++) { bfloat4 xv = xp[q]; xa[4*q] = xv.x; xa[4*q+1] = xv.y; xa[4*q+2] = xv.z; xa[4*q+3] = xv.w; }
    auto wk = Wt.template slice<32, 32>(ks * 32, 0);
    op.run(xa, wk, c);
    SCALE_STEP(KPG)
  }
  STORE_OUT
}
// native, tile-contiguous: each k-step's 32x32 tile is its own [32 n][32 k] block (W4 512 B, W8 1 KB)
kernel void natt(device const uint4* WR [[buffer(0)]], device const uchar* WN [[buffer(1)]],
                 device const bfloat* X [[buffer(2)]], device const float* S [[buffer(3)]],
                 device float* Y [[buffer(4)]], constant A& a [[buffer(5)]],
                 uint tt [[threadgroup_position_in_grid]], ushort l [[thread_index_in_simdgroup]]) {
  const uint t = tt % a.wmod;
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<bfloat, NT, float>();
  const uint KS = a.K / 32, KPG = a.G / 32;
  constexpr uint TB = 32 * 32 * NBITS / 8;
  device const uchar* base = WN + size_t(t) * KS * TB;
  tensor<device NT, dextents<int, 2>, metal::tensor_inline> w0((nptr_t)base, dextents<int, 2>(32, 32));
  auto c = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(xa)>, remove_addrspace_t<decltype(w0)>, float>();
  float acc[16];
  for (int i = 0; i < 16; i++) { acc[i] = 0.0f; c[i] = 0.0f; }
  for (uint r = 0; r < a.reps; r++)
  for (uint ks = 0; ks < KS; ks++) {
    const device bfloat4* xp = (const device bfloat4*)(X + (size_t(ks) * 32 + l) * 16);
    for (int q = 0; q < 4; q++) { bfloat4 xv = xp[q]; xa[4*q] = xv.x; xa[4*q+1] = xv.y; xa[4*q+2] = xv.z; xa[4*q+3] = xv.w; }
    tensor<device NT, dextents<int, 2>, metal::tensor_inline> wk((nptr_t)(base + size_t(ks) * TB), dextents<int, 2>(32, 32));
    op.run(xa, wk, c);
    SCALE_STEP(KPG)
  }
  STORE_OUT
}
)MSL";

// optional compile-only snippets
static const char* kCoopInt4 = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal; using namespace mpp::tensor_ops;
constant constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
kernel void k(device float* Y [[buffer(0)]], ushort l [[thread_index_in_simdgroup]]) {
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<bfloat, int4b_format, float>();
  auto wb = op.template get_right_input_cooperative_tensor<bfloat, int4b_format, float>();
  Y[l] = float(wb.get_capacity());
}
)MSL";
static const char* kScaled = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal; using namespace mpp::tensor_ops;
constant constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
using SB = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
kernel void k(device uchar* W [[buffer(0)]], device uchar* SC [[buffer(1)]], device half* X [[buffer(2)]], device float* Y [[buffer(3)]]) {
  matmul2d<desc, execution_simdgroup> op;
  tensor<device metal_fp8_e4m3_format, dextents<int, 2>, metal::tensor_inline, SB> Wt(W, dextents<int, 2>(32, 32), SB(SC));
  tensor<device half, dextents<int, 2>, metal::tensor_inline> Xt(X, dextents<int, 2>(32, 16));
  tensor<device float, dextents<int, 2>, metal::tensor_inline> Yt(Y, dextents<int, 2>(32, 16));
  op.run(Xt, Wt, Yt);
}
)MSL";

static uint16_t f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return u >> 16; }
static float bf2f(uint16_t b) { uint32_t u = uint32_t(b) << 16; float f; memcpy(&f, &u, 4); return f; }

int main(int argc, char** argv) {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    printf("device %s\n", dev.name.UTF8String);
    auto compile = [&](const char* src, MTLLanguageVersion lv, NSDictionary* defs, NSString** err) -> id<MTLLibrary> {
      MTLCompileOptions* o = [MTLCompileOptions new];
      o.languageVersion = lv; o.mathMode = MTLMathModeSafe;
      o.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
      if (defs) o.preprocessorMacros = defs;
      NSError* e = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:@(src) options:o error:&e];
      if (err) *err = e ? e.localizedDescription : nil;
      return lib;
    };
    // compile matrix
    struct { const char* name; const char* src; } snips[] = {{"coop right int4b", kCoopInt4}, {"fp8 x half + ue8m0 blockwise", kScaled}};
    for (auto& s : snips)
      for (int v = 0; v < 2; v++) {
        NSString* err = nil;
        id<MTLLibrary> lib = compile(s.src, v ? MTLLanguageVersion4_1 : MTLLanguageVersion4_0, nil, &err);
        std::string msg = err ? std::string(err.UTF8String) : "";
        size_t p = msg.find("error:"); if (p != std::string::npos) msg = msg.substr(p, 220);
        for (auto& ch : msg) if (ch == '\n') ch = ' ';
        printf("compile %-30s MSL %s: %s %s\n", s.name, v ? "4.1" : "4.0", lib ? "OK" : "FAIL", lib ? "" : msg.c_str());
      }

    const uint K = argc > 1 ? atoi(argv[1]) : 4096, G = argc > 2 ? atoi(argv[2]) : 64;
    const uint ndisp = argc > 3 ? atoi(argv[3]) : 1024, reps = argc > 4 ? atoi(argv[4]) : 1, ntile = argc > 5 ? atoi(argv[5]) : 64;
    const uint KS = K / 32;
    id<MTLCommandQueue> q = [dev newCommandQueue];
    const int onlyb = argc > 6 ? atoi(argv[6]) : 0;
    for (int bits : {4, 8}) {
      if (onlyb && bits != onlyb) continue;
      const int lv0 = argc > 7 ? atoi(argv[7]) : 0;
      for (int lvi = lv0; lvi < 2; lvi++) {
        MTLLanguageVersion lv = lvi ? MTLLanguageVersion4_1 : MTLLanguageVersion4_0;
        NSString* err = nil;
        NSDictionary* defs = @{@"NT" : bits == 4 ? @"int4b_format" : @"int8_t", @"NBITS" : @(bits).stringValue};
        id<MTLLibrary> lib = compile(kSrc, lv, defs, &err);
        if (!lib) { printf("W%d MSL %s compile FAIL: %s\n", bits, lvi ? "4.1" : "4.0", err.UTF8String); continue; }
        auto P = [&](const char* fn) { NSError* e = nil; id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(fn)] error:&e]; if (!p) printf("pipe %s: %s\n", fn, e.localizedDescription.UTF8String); return p; };
        id<MTLComputePipelineState> pidx = P("idx"), pref = P(bits == 4 ? "ref4" : "ref8"), pnat = P("nat"), pnatt = P("natt");
        if (!pidx || !pref || !pnat || !pnatt) continue;
        // index maps
        id<MTLBuffer> bL = [dev newBufferWithLength:4 * 2048 options:0], bR = [dev newBufferWithLength:4 * 4096 options:0], bD = [dev newBufferWithLength:4 * 2048 options:0];
        { id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
          [en setComputePipelineState:pidx]; [en setBuffer:bL offset:0 atIndex:0]; [en setBuffer:bR offset:0 atIndex:1]; [en setBuffer:bD offset:0 atIndex:2];
          [en dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; [en endEncoding]; [cb commit]; [cb waitUntilCompleted]; }
        const int* Li = (const int*)bL.contents; const int* Ri = (const int*)bR.contents; const int* Di = (const int*)bD.contents;
        if (bits == 4 && lvi == 0) printf("capacities: left %d right %d dest %d\n", Li[1024], Ri[2048], Di[1024]);
        // data
        std::mt19937 rng(11); std::normal_distribution<float> nd; std::uniform_int_distribution<int> ud(bits == 4 ? -8 : -127, bits == 4 ? 7 : 127);
        std::vector<uint16_t> Xl(16 * K);  // logical [m][k]
        for (auto& x : Xl) x = f2bf(nd(rng) * 3.0f);
        std::vector<int8_t> Wl(size_t(ntile) * 32 * K);  // logical [t][n][k]
        for (auto& w : Wl) w = ud(rng);
        std::vector<float> Sv(size_t(ntile) * (K / G) * 32);
        for (auto& s : Sv) s = std::fabs(nd(rng)) * 0.01f + 1e-3f;
        // pre-permuted X: [ks][lane][16]; left ix: try (ix0=k, ix1=m)
        std::vector<uint16_t> Xp(size_t(KS) * 32 * 16);
        for (uint ks = 0; ks < KS; ks++) for (int l = 0; l < 32; l++) for (int i = 0; i < 16; i++) {
          int k = Li[(l * 16 + i) * 2], m = Li[(l * 16 + i) * 2 + 1];
          Xp[(size_t(ks) * 32 + l) * 16 + i] = Xl[m * K + ks * 32 + k];
        }
        // ref weights: right ix (ix0=k, ix1=n) under transpose_right
        const int WVn = bits == 4 ? 1 : 2;
        std::vector<uint32_t> WR(size_t(ntile) * KS * 32 * WVn * 4, 0);
        for (uint t = 0; t < ntile; t++) for (uint ks = 0; ks < KS; ks++) for (int l = 0; l < 32; l++) {
          uint32_t* w = &WR[((size_t(t) * KS + ks) * 32 + l) * WVn * 4];
          for (int e = 0; e < 32; e++) {
            int k = Ri[(l * 32 + e) * 2], n = Ri[(l * 32 + e) * 2 + 1];
            int code = Wl[(size_t(t) * 32 + n) * K + ks * 32 + k];
            if (bits == 4) { int j = e / 8, r = e % 8, byte = r & 3, hi = r >> 2; w[j] |= uint32_t((code + 8) & 15) << (8 * byte + 4 * hi); }
            else { w[e / 4] |= uint32_t(uint8_t(code)) << (8 * (e % 4)); }
          }
        }
        // native weights [t][n][k], W4 low nibble = even k (try)
        const size_t bpr = size_t(K) * bits / 8;
        std::vector<uint8_t> WN(size_t(ntile) * 32 * bpr, 0);
        for (size_t r = 0; r < size_t(ntile) * 32; r++) for (uint k = 0; k < K; k++) {
          int code = Wl[r * K + k];
          if (bits == 4) WN[r * bpr + k / 2] |= uint8_t((code & 15) << (4 * (k & 1)));
          else WN[r * bpr + k] = uint8_t(code);
        }
        id<MTLBuffer> bWR = [dev newBufferWithBytes:WR.data() length:WR.size() * 4 options:0];
        const size_t TB = 32 * 32 * bits / 8;
        std::vector<uint8_t> WT(WN.size(), 0);  // [t][ks][n][32k]
        for (uint t = 0; t < ntile; t++) for (uint ks = 0; ks < KS; ks++) for (int n = 0; n < 32; n++) for (int k = 0; k < 32; k++) {
          int code = Wl[(size_t(t) * 32 + n) * K + ks * 32 + k];
          uint8_t* d = &WT[(size_t(t) * KS + ks) * TB];
          if (bits == 4) d[n * 16 + k / 2] |= uint8_t((code & 15) << (4 * (k & 1))); else d[n * 32 + k] = uint8_t(code);
        }
        id<MTLBuffer> bWN = [dev newBufferWithBytes:WN.data() length:WN.size() options:0];
        id<MTLBuffer> bWT = [dev newBufferWithBytes:WT.data() length:WT.size() options:0];
        WN.clear(); WN.shrink_to_fit(); WT.clear(); WT.shrink_to_fit(); WR.clear(); WR.shrink_to_fit();
        id<MTLBuffer> bX = [dev newBufferWithBytes:Xp.data() length:Xp.size() * 2 options:0];
        id<MTLBuffer> bS = [dev newBufferWithBytes:Sv.data() length:Sv.size() * 4 options:0];
        id<MTLBuffer> bY0 = [dev newBufferWithLength:size_t(ntile) * 512 * 4 options:0], bY1 = [dev newBufferWithLength:size_t(ntile) * 512 * 4 options:0];
        struct { uint K, G, ntile, reps, wmod; } aa = {K, G, ndisp, 1, ntile};
        id<MTLBuffer> bY2 = [dev newBufferWithLength:size_t(ntile) * 512 * 4 options:0];
        auto run = [&](id<MTLComputePipelineState> p, id<MTLBuffer> y, uint rp, int iters) {
          aa.reps = rp; double best = 1e9;
          for (int it = 0; it < iters; it++) {
            id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
            [en setComputePipelineState:p];
            [en setBuffer:bWR offset:0 atIndex:0]; [en setBuffer:(p == pnatt ? bWT : bWN) offset:0 atIndex:1]; [en setBuffer:bX offset:0 atIndex:2];
            [en setBuffer:bS offset:0 atIndex:3]; [en setBuffer:y offset:0 atIndex:4]; [en setBytes:&aa length:sizeof(aa) atIndex:5];
            [en dispatchThreadgroups:MTLSizeMake(ndisp, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; [en endEncoding];
            [cb commit]; [cb waitUntilCompleted];
            double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3; if (it > 0 && ms < best) best = ms;
          }
          return best;
        };
        run(pref, bY0, 1, 2); run(pnat, bY1, 1, 2); run(pnatt, bY2, 1, 2);
        const float* y2 = (const float*)bY2.contents; size_t ndiff2 = 0;
        const float* y0 = (const float*)bY0.contents; const float* y1 = (const float*)bY1.contents;
        // fp64 reference on tile 0..3, destination ix (ix0=n, ix1=m)
        double maxrel0 = 0, maxrel1 = 0; size_t ndiff = 0, nbad = 0;
        for (uint t = 0; t < ntile; t++) for (int l = 0; l < 32; l++) for (int i = 0; i < 16; i++) {
          size_t o = (size_t(t) * 32 + l) * 16 + i;
          if (memcmp(&y0[o], &y1[o], 4)) ndiff++;
          if (memcmp(&y0[o], &y2[o], 4)) ndiff2++;
          if (t < 4) {
            int n = Di[(l * 16 + i) * 2], m = Di[(l * 16 + i) * 2 + 1];
            double ref = 0;
            for (uint g = 0; g < K / G; g++) { double p = 0; for (uint k = g * G; k < (g + 1) * G; k++) p += double(bf2f(Xl[m * K + k])) * Wl[(size_t(t) * 32 + n) * K + k]; ref += p * Sv[(size_t(t) * (K / G) + g) * 32 + n]; }
            double d = std::fabs(ref) + 1e-30;
            maxrel0 = std::max(maxrel0, std::fabs(y0[o] - ref) / d); maxrel1 = std::max(maxrel1, std::fabs(y1[o] - ref) / d);
            if (std::fabs(y1[o] - ref) / d > 1e-3) nbad++;
          }
        }
        size_t tot = size_t(ntile) * 512;
        printf("W%d MSL %s K=%u G=%u data tiles=%u disp=%u: ref-vs-native bit-diff %zu/%zu (tiled %zu); max rel err vs f64: ref %.2e native %.2e (native >1e-3: %zu)\n",
               bits, lvi ? "4.1" : "4.0", K, G, ntile, ndisp, ndiff, tot, ndiff2, maxrel0, maxrel1, nbad);
        // timing: DRAM/SLC-sized (reps 1) and cache-hot (reps R over a small tile set is same buffer)
        for (int w = 0; w < 10; w++) { run(pref, bY0, reps, 1); run(pnat, bY1, reps, 1); run(pnatt, bY2, reps, 1); }
        double tr = 1e9, tn = 1e9, tt2 = 1e9;
        for (int r = 0; r < 6; r++) {
          if (r & 1) { tt2 = std::min(tt2, run(pnatt, bY2, reps, 2)); tn = std::min(tn, run(pnat, bY1, reps, 2)); tr = std::min(tr, run(pref, bY0, reps, 2)); }
          else { tr = std::min(tr, run(pref, bY0, reps, 2)); tn = std::min(tn, run(pnat, bY1, reps, 2)); tt2 = std::min(tt2, run(pnatt, bY2, reps, 2)); }
        }
        double bytes = double(size_t(ntile) * 32 * K * bits / 8) / ntile * ndisp * reps;
        printf("    time reps=%u: ref %.3f ms (%.0f GB/s eff)  native %.3f ms (%.0f GB/s eff)  native/ref %.2fx  tiled %.3f ms %.2fx\n",
               reps, tr, bytes / tr / 1e6, tn, bytes / tn / 1e6, tn / tr, tt2, tt2 / tr);
      }
    }
  }
  return 0;
}
