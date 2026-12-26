#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../engine/nemochonk/kernel_args.h"
#include <algorithm>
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
  const auto args = std::filesystem::path(metal_path).parent_path() / "../nemochonk/kernel_args.h";
  std::string src = "#include <metal_stdlib>\nusing namespace metal;\n" + slurp(args) + "\n" + slurp(metal_path);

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
  id<MTLComputePipelineState> p_down_r2 = make_pso("nc_lora_down_relu2");
  id<MTLComputePipelineState> p_up = make_pso("nc_lora_up_f32");
  id<MTLCommandQueue> q = [dev newCommandQueue];

  const uint32_t M = 3, K = 3072, N = 3072, R = 32;
  std::vector<float> x(M * K), A(R * K), B(N * R), y0(M * N);
  for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(float(i) * 0.013f) * 1.5f;
  for (size_t i = 0; i < A.size(); ++i) A[i] = std::cos(float(i) * 0.017f) * 0.05f;
  for (size_t i = 0; i < B.size(); ++i) B[i] = std::sin(float(i) * 0.023f) * 0.05f;
  for (size_t i = 0; i < y0.size(); ++i) y0[i] = std::cos(float(i) * 0.007f) * 0.3f;

  auto run_case = [&](bool relu2, uint32_t mask) {
    id<MTLBuffer> bx = [dev newBufferWithBytes:x.data() length:x.size()*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bA = [dev newBufferWithBytes:A.data() length:A.size()*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bB = [dev newBufferWithBytes:B.data() length:B.size()*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bt = [dev newBufferWithLength:M*R*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithBytes:y0.data() length:y0.size()*4 options:MTLResourceStorageModeShared];
    std::memset(bt.contents, 0, M*R*sizeof(float));
    NcLoraArgs la{N, K, M, R, mask};
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:(relu2 ? p_down_r2 : p_down)];
    [ce setBuffer:bx offset:0 atIndex:0];
    [ce setBuffer:bA offset:0 atIndex:1];
    [ce setBuffer:bt offset:0 atIndex:2];
    [ce setBytes:&la length:sizeof(la) atIndex:3];
    [ce dispatchThreadgroups:MTLSizeMake(R, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [ce setComputePipelineState:p_up];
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
    std::vector<float> t_ref(M * R, 0.0f), y_ref = y0;
    for (uint32_t m = 0; m < M; ++m) if (mask & (1u << m))
      for (uint32_t r = 0; r < R; ++r) {
        double s = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
          float v = x[m*K + k];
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
    const float* yg = (const float*)by.contents;
    float max_t = 0.0f, max_y = 0.0f, max_d = 0.0f;
    for (size_t i = 0; i < t_ref.size(); ++i) {
      if (!std::isfinite(tg[i]) || (!(mask & (1u << (i/R))) && tg[i] != 0)) std::exit(1);
      max_t = std::max(max_t, std::fabs(tg[i] - t_ref[i]));
    }
    for (size_t i = 0; i < y_ref.size(); ++i) {
      if (!std::isfinite(yg[i]) || (!(mask & (1u << (i/N))) && yg[i] != y0[i])) std::exit(1);
      max_y = std::max(max_y, std::fabs(yg[i] - y_ref[i]));
      max_d = std::max(max_d, std::fabs(yg[i] - y0[i]));
    }
    std::printf("%s mask=0x%x max_t_err=%.3e max_y_err=%.3e max_delta=%.3e %s\n",
                relu2 ? "relu2" : "linear", mask, max_t, max_y, max_d,
                (max_t < 1e-4f && max_y < 1e-4f && max_d > 1e-2f) ? "PASS" : "FAIL");
    if (!(max_t < 1e-4f && max_y < 1e-4f && max_d > 1e-2f)) std::exit(1);
  };

  for (uint32_t mask : {UINT32_MAX, 0b101u, 0b010u}) {
    run_case(false, mask);
    run_case(true, mask);
  }
  return 0;
}
