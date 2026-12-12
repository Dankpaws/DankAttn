// fmtpeak: matrix-unit throughput by weight format on this GPU. Each simdgroup runs 16x32x32 matmul2d ops (transposed
// right operand, as the engine's kernels) with the right operand read as a device tensor_inline tile of the format,
// 4 independent accumulators. Two regimes per format: hot (64 tiles per simdgroup, cache-resident: what the matrix unit
// and the format's decode cost) and streamed (a 256 MB weight array read once per pass: whether the format's bytes or
// its decode bound the step). Formats the runtime compiler rejects are reported as such.
// Throughput only: the data is a constant byte pattern and the result a checksum; no correctness check.
// Build: sh build.sh bench (-> build/fmtpeak). Usage: build/fmtpeak [compile]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>

static const char* kSrc = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
constant constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
struct Args { uint ntile, iters, stride_tiles; };
#define TILE(off) tensor<device RT, dextents<int, 2>, metal::tensor_inline>((device RP*)(W + size_t(off) * TB), dextents<int, 2>(32, 32))
kernel void fp(device const uchar* W [[buffer(0)]], device float* out [[buffer(1)]], constant Args& a [[buffer(2)]],
               uint g [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
               ushort l [[thread_index_in_simdgroup]], ushort nsg [[simdgroups_per_threadgroup]]) {
  matmul2d<desc, execution_simdgroup> op;
  auto w0 = TILE(0);
  auto xa = op.template get_left_input_cooperative_tensor<LT, RT, CT>();
  auto c0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(xa)>, remove_addrspace_t<decltype(w0)>, CT>();
  auto c1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(xa)>, remove_addrspace_t<decltype(w0)>, CT>();
  auto c2 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(xa)>, remove_addrspace_t<decltype(w0)>, CT>();
  auto c3 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(xa)>, remove_addrspace_t<decltype(w0)>, CT>();
  for (ushort i = 0; i < 16; i++) { xa[i] = LT(int(l + i) % 3); c0[i] = 0; c1[i] = 0; c2[i] = 0; c3[i] = 0; }
  const uint me = g * nsg + sg;
  // hot: this simdgroup cycles over its own ntile tiles; streamed (stride_tiles > 0): consecutive tiles of its own
  // stripe of the big array, read once
  const uint base = a.stride_tiles ? me * a.stride_tiles : (me % 64u) * a.ntile;
  for (uint t = 0; t < a.iters; t += 4) {
    const uint i0 = a.stride_tiles ? t : (t % a.ntile);
    auto w0t = TILE(base + i0);
    auto w1t = TILE(base + i0 + 1);
    auto w2t = TILE(base + i0 + 2);
    auto w3t = TILE(base + i0 + 3);
    op.run(xa, w0t, c0);
    op.run(xa, w1t, c1);
    op.run(xa, w2t, c2);
    op.run(xa, w3t, c3);
  }
  float s = 0;
  for (ushort i = 0; i < 16; i++) s += float(c0[i]) + float(c1[i]) + float(c2[i]) + float(c3[i]);
  out[me * 32 + l] = s;
}
)MSL";

int main(int argc, char** argv) {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { fprintf(stderr, "fmtpeak: no Metal device\n"); return 1; }
    printf("device %s, Apple10 %d, Apple11 %d, Metal4 %d\n", dev.name.UTF8String, [dev supportsFamily:MTLGPUFamilyApple10],
           [dev supportsFamily:MTLGPUFamilyApple11], [dev supportsFamily:MTLGPUFamilyMetal4]);
    struct Cfg { const char *nm, *lt, *rt, *rp, *ct; int tb; };
    const Cfg cfg[] = {
        {"half x half -> f32", "half", "half", "half", "float", 2048},
        {"bf16 x bf16 -> f32", "bfloat", "bfloat", "bfloat", "float", 2048},
        {"half x int8 -> f32", "half", "int8_t", "int8_t", "float", 1024},
        {"int8 x int8 -> i32", "int8_t", "int8_t", "int8_t", "int32_t", 1024},
        {"half x fp8e4m3 -> f32", "half", "metal_fp8_e4m3_format", "uchar", "float", 1024},
        {"half x fp8e5m2 -> f32", "half", "metal_fp8_e5m2_format", "uchar", "float", 1024},
        {"half x int4b -> f32", "half", "int4b_format", "uchar", "float", 512},
        {"bf16 x int4b -> f32", "bfloat", "int4b_format", "uchar", "float", 512},
        {"int8 x int4b -> i32", "int8_t", "int4b_format", "uchar", "int32_t", 512},
        {"half x fp4e2m1 -> f32", "half", "metal_fp4_e2m1_format", "uchar", "float", 512},
        {"half x int2b -> f32", "half", "int2b_format", "uchar", "float", 256},
        {"int8 x int2b -> i32", "int8_t", "int2b_format", "uchar", "int32_t", 256},
    };
    id<MTLCommandQueue> q = [dev newCommandQueue];
    const size_t big = size_t(256) << 20;
    id<MTLBuffer> W = [dev newBufferWithLength:big + (4 << 20) options:MTLResourceStorageModeShared];
    if (!q || !W) { fprintf(stderr, "fmtpeak: queue or weight allocation failed\n"); return 1; }
    memset(W.contents, 0x22, W.length);  // small normal values in every format
    const uint ntg = 1024, sgs = 4, nsg = ntg * sgs;
    id<MTLBuffer> out = [dev newBufferWithLength:size_t(nsg) * 32 * 4 options:MTLResourceStorageModeShared];
    if (!out) { fprintf(stderr, "fmtpeak: output allocation failed\n"); return 1; }
    for (const Cfg& c : cfg) {
      MTLCompileOptions* o = [MTLCompileOptions new];
      o.languageVersion = MTLLanguageVersion4_1;
      o.preprocessorMacros = @{@"LT": @(c.lt), @"RT": @(c.rt), @"RP": @(c.rp), @"CT": @(c.ct), @"TB": @(c.tb)};
      NSError* e = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:@(kSrc) options:o error:&e];
      id<MTLComputePipelineState> p = nil;
      if (lib) p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"fp"] error:&e];
      if (!p) {
        std::string m = e ? e.localizedDescription.UTF8String : "?";
        size_t k = m.find("error:");
        printf("%-24s REJECTED: %s\n", c.nm, m.substr(k == std::string::npos ? 0 : k, 300).c_str());
        continue;
      }
      if (argc > 1 && std::string(argv[1]) == "compile") { printf("%-24s compiles\n", c.nm); continue; }
      auto run = [&](uint ntile, uint iters, uint stride) {
        struct { uint ntile, iters, stride_tiles; } a{ntile, iters, stride};
        double best = 1e9;
        for (int rep = 0; rep < 6; rep++) {
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
          if (!en) { fprintf(stderr, "%s: no command encoder\n", c.nm); std::exit(1); }
          [en setComputePipelineState:p];
          [en setBuffer:W offset:0 atIndex:0];
          [en setBuffer:out offset:0 atIndex:1];
          [en setBytes:&a length:sizeof a atIndex:2];
          [en dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * sgs, 1, 1)];
          [en endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          const double s = cb.GPUEndTime - cb.GPUStartTime;
          if (cb.status != MTLCommandBufferStatusCompleted || !std::isfinite(s) || s <= 0) {
            fprintf(stderr, "%s: invalid GPU run %d: %s\n", c.nm, rep,
                    cb.error ? cb.error.localizedDescription.UTF8String : "no valid timing");
            std::exit(1);
          }
          if (rep > 0 && s < best) best = s;
        }
        return best;
      };
      run(64, 256, 0);  // clocks up
      const uint hot_it = 2048;
      const double th = run(64, hot_it, 0);
      const double fl = double(nsg) * hot_it * 16 * 32 * 32 * 2;
      // streamed: every simdgroup reads its own stripe of the 256 MB once
      const uint stripe = uint(big / c.tb / nsg) & ~3u;
      const double ts = run(0, stripe, stripe);
      const double bytes = double(nsg) * stripe * c.tb, fls = double(nsg) * stripe * 16 * 32 * 32 * 2;
      printf("%-24s hot %6.1f TFLOPS (%.2f ms) | streamed %6.0f GB/s, %5.1f TFLOPS at M=16 (%.2f ms, %.0f MB)\n", c.nm,
             fl / th / 1e12, th * 1e3, bytes / ts / 1e9, fls / ts / 1e12, ts * 1e3, bytes / 1e6);
    }
  }
  return 0;
}
