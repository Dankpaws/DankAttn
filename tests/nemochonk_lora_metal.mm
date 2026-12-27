#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../engine/nemochonk/kernel_args.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::string slurp(const std::filesystem::path& path) {
  std::ifstream f(path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

int main(int argc, char** argv) {
  const char* metal_path = argc > 1 ? argv[1] : "engine/kernels/nemochonk_lora.metal";
  // Compile against the same argument layout as the production library.
  const auto dir = std::filesystem::path(metal_path).parent_path();
  std::string src = "#include <metal_stdlib>\nusing namespace metal;\n" +
                    slurp(dir / "common.metal") + "\n" +
                    slurp(dir / "../nemochonk/kernel_args.h") + "\n" + slurp(metal_path);

  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  if (!dev) { std::puts("NO METAL DEVICE"); return 1; }
  NSError* err = nil;
  MTLCompileOptions* opts = [MTLCompileOptions new];
  id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()]
                                         options:opts error:&err];
  if (!lib) {
    std::fprintf(stderr, "compile error: %s\n", err.localizedDescription.UTF8String);
    return 1;
  }
  auto make_pso = [&](const char* name) {
    NSError* e = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) { std::fprintf(stderr, "missing fn %s\n", name); std::exit(1); }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&e];
    if (!pso) { std::fprintf(stderr, "pso error %s: %s\n", name, e.localizedDescription.UTF8String); std::exit(1); }
    return pso;
  };
  id<MTLComputePipelineState> p_down = make_pso("nc_lora_down");
  id<MTLComputePipelineState> p_down_frag = make_pso("nc_lora_down_frag");
  id<MTLComputePipelineState> p_down_r2 = make_pso("nc_lora_down_relu2");
  id<MTLComputePipelineState> p_up = make_pso("nc_lora_up_f32");
  id<MTLComputePipelineState> p_up_bf16 = make_pso("nc_lora_up_bf16_out");
  id<MTLCommandQueue> q = [dev newCommandQueue];

  const uint32_t rows = 33, K = 3072, N = 3072, R = 32;
  std::vector<float> x(rows * K), A(R * K), B(N * R), y0(rows * N);
  for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(float(i) * 0.013f) * 1.5f;
  for (size_t i = 0; i < A.size(); ++i) A[i] = std::cos(float(i) * 0.017f) * 0.05f;
  for (size_t i = 0; i < B.size(); ++i) B[i] = std::sin(float(i) * 0.023f) * 0.05f;
  for (size_t i = 0; i < y0.size(); ++i) y0[i] = std::cos(float(i) * 0.007f) * 0.3f;

  // Assemble register fragments independently, including a partial tile.
  auto bf16 = [](float v) { return uint16_t(std::bit_cast<uint32_t>(v) >> 16); };
  auto expand = [](uint16_t v) { return std::bit_cast<float>(uint32_t(v) << 16); };
  std::vector<uint16_t> frag(((rows+15)/16)*16*K), y16(y0.size());
  for (uint32_t m=0; m<rows; ++m) for (uint32_t k=0; k<K; ++k) {
    const uint32_t lane = ((k>>2)&1) | ((m&3)<<1) | (k&8) | ((m&4)<<2);
    const uint32_t offset = (m/16*K/32 + k/32)*512 + lane*16 + (k&3) + ((m&8)>>1) + ((k&16)>>1);
    frag[offset] = bf16(x[m*K+k]);
  }
  std::transform(y0.begin(), y0.end(), y16.begin(), bf16);
  auto run_case = [&](bool relu2, uint32_t mask, bool packed=false, bool compact=false) {
    const uint32_t M = mask == UINT32_MAX ? rows : 3;
    auto enabled = [&](size_t row) { return mask == UINT32_MAX || (row < 32 && (mask & (1u << row))); };
    const void* input = packed ? (const void*)frag.data() : (const void*)x.data();
    const void* output = compact ? (const void*)y16.data() : (const void*)y0.data();
    id<MTLBuffer> bx = [dev newBufferWithBytes:input length:(packed ? frag.size()*2 : x.size()*4) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bA = [dev newBufferWithBytes:A.data() length:A.size()*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bB = [dev newBufferWithBytes:B.data() length:B.size()*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bt = [dev newBufferWithLength:M*R*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithBytes:output length:M*N*(compact ? 2 : 4) options:MTLResourceStorageModeShared];
    std::memset(bt.contents, 0, M*R*sizeof(float));
    NcLoraArgs la{N, K, M, R, mask};
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:(packed ? p_down_frag : relu2 ? p_down_r2 : p_down)];
    [ce setBuffer:bx offset:0 atIndex:0];
    [ce setBuffer:bA offset:0 atIndex:1];
    [ce setBuffer:bt offset:0 atIndex:2];
    [ce setBytes:&la length:sizeof(la) atIndex:3];
    [ce dispatchThreadgroups:MTLSizeMake(R, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [ce setComputePipelineState:(compact ? p_up_bf16 : p_up)];
    [ce setBuffer:bt offset:0 atIndex:0];
    [ce setBuffer:bB offset:0 atIndex:1];
    [ce setBuffer:by offset:0 atIndex:2];
    [ce setBytes:&la length:sizeof(la) atIndex:3];
    [ce dispatchThreadgroups:MTLSizeMake((N+127)/128, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [ce endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
      std::fprintf(stderr, "dispatch failed: %s\n", cb.error.localizedDescription.UTF8String);
      std::exit(1);
    }

    // CPU reference
    std::vector<float> t_ref(M * R, 0.0f), y_ref(y0.begin(), y0.begin() + M*N);
    if (compact) std::transform(y16.begin(), y16.begin()+M*N, y_ref.begin(), expand);
    for (uint32_t m = 0; m < M; ++m) if (enabled(m))
      for (uint32_t r = 0; r < R; ++r) {
        double s = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
          float v = x[m*K + k];
          if (packed) v = expand(bf16(v));
          if (relu2) { float rv = v > 0.0f ? 16.0f * std::tanh(v / 16.0f) : 0.0f; v = rv * rv; }
          s += double(v) * double(A[r*K + k]);
        }
        t_ref[m*R + r] = float(s);
      }
    for (uint32_t m = 0; m < M; ++m)
      for (uint32_t n = 0; n < N; ++n) {
        double s = 0.0;
        for (uint32_t r = 0; r < R; ++r) s += double(t_ref[m*R + r]) * double(B[n*R + r]);
        y_ref[m*N + n] += float(s);
      }
    const float* tg = (const float*)bt.contents;
    float max_t = 0.0f, max_y = 0.0f, max_d = 0.0f;
    for (size_t i = 0; i < t_ref.size(); ++i) {
      if (!std::isfinite(tg[i]) || (!enabled(i/R) && tg[i] != 0)) std::exit(1);
      max_t = std::max(max_t, std::fabs(tg[i] - t_ref[i]));
    }
    for (size_t i = 0; i < y_ref.size(); ++i) {
      const float y = compact ? expand(((const uint16_t*)by.contents)[i]) : ((const float*)by.contents)[i];
      if (!std::isfinite(y) || (!enabled(i/N) && y != y_ref[i])) std::exit(1);
      // Allow the final BF16 round-to-nearest in the W8 compact store.
      const float rounding = compact ? std::fabs(y_ref[i]) / 256.f : 0.f;
      max_y = std::max(max_y, std::fabs(y - y_ref[i]) - rounding);
      max_d = std::max(max_d, std::fabs(y - (compact ? expand(y16[i]) : y0[i])));
    }
    std::printf("%s mask=0x%x max_t_err=%.3e max_y_err=%.3e max_delta=%.3e %s\n",
                compact ? "frag-bf16" : packed ? "frag" : relu2 ? "relu2" : "linear", mask, max_t, max_y, max_d,
                (max_t < 1e-4f && max_y < 1e-4f && max_d > 1e-2f) ? "PASS" : "FAIL");
    if (!(max_t < 1e-4f && max_y < 1e-4f && max_d > 1e-2f)) std::exit(1);
  };

  for (uint32_t mask : {UINT32_MAX, 0b101u, 0b010u}) {
    run_case(false, mask);
    run_case(true, mask);
  }
  run_case(false, UINT32_MAX, true);
  run_case(false, UINT32_MAX, true, true);
  return 0;
}
