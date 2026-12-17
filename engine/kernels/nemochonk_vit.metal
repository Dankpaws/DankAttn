// Pixtral. FP32 row-major activations and residuals throughout. BF16
// conversion only for Metal tensor operands. One image per encoder pass.
#include <metal_stdlib>
using namespace metal;
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#include "common.metal"
#include "../nemochonk/dsa_args.h"

kernel void nc_vit_patch(device const float* pixels [[buffer(0)]], device float* x [[buffer(1)]],
                         constant NcVitArgs& a [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  uint y = (g.y / a.cols) * 14 + (g.x % 196) / 14;
  uint col = (g.y % a.cols) * 14 + g.x % 14;
  x[g.y * 588 + g.x] = pixels[((g.x / 196) * a.rows * 14 + y) * a.cols * 14 + col];
}

// X[M,K] @ W[N,K]^T, including the 588-wide flattened convolution.
// N divisible by 32. Mask the last M and K tiles independently.
kernel void nc_vit_linear(device const float* x [[buffer(0)]], device const bfloat* weight [[buffer(1)]],
                          device float* y [[buffer(2)]], constant NcLinearArgs& a [[buffer(3)]],
                          uint2 g [[threadgroup_position_in_grid]], ushort l [[thread_index_in_simdgroup]]) {
  constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto q = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto w = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto o = op.template get_destination_cooperative_tensor<decltype(q), decltype(w), float>();
  const ushort m0 = ((l >> 1) & 3) + 4 * (l >> 4), n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1);
  for (int i = 0; i < 16; ++i) o[i] = 0;
  for (uint k = 0; k < a.K; k += 32) {
    for (int i = 0; i < 16; ++i) {
      uint r = g.y * 16 + m0 + 8 * ((i >> 2) & 1);
      uint d = k + n0 + (i & 3) + 16 * (i >> 3);
      q[i] = bfloat(r < a.M && d < a.K ? x[r * a.K + d] : 0.0f);
    }
    for (int i = 0; i < 32; ++i) {
      uint n = g.x * 32 + m0 + 8 * ((i >> 2) & 3);
      uint d = k + n0 + (i & 3) + 16 * (i >> 4);
      w[i] = d < a.K ? weight[n * a.K + d] : bfloat(0.0f);
    }
    op.run(q, w, o);
  }
  for (int i = 0; i < 16; ++i) {
    uint r = g.y * 16 + m0 + 8 * ((i >> 2) & 1);
    uint n = g.x * 32 + n0 + (i & 3) + 16 * (i >> 3);
    if (r < a.M) y[r * a.N + n] = o[i];
  }
}

kernel void nc_vit_rms(device const float* x [[buffer(0)]], device const bfloat* w [[buffer(1)]],
                       device float* y [[buffer(2)]], uint r [[threadgroup_position_in_grid]],
                       ushort t [[thread_index_in_threadgroup]]) {
  threadgroup float sh[8];
  float ss = 0;
  for (uint i = t; i < 2048; i += 256) {
    float v = x[r * 2048 + i];
    ss = fma(v, v, ss);
  }
  float inv = rsqrt(tg_sum(ss, sh, t, 256) / 2048.0f + 1e-5f);
  for (uint i = t; i < 2048; i += 256) y[r * 2048 + i] = x[r * 2048 + i] * inv * float(w[i]);
}

kernel void nc_vit_rope(device float2* q [[buffer(0)]], device float2* k [[buffer(1)]],
                        constant NcVitArgs& a [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  // The frequency table concatenates the even bands followed by the odd.
  uint pair = g.x % 64, band = 2 * (pair % 32) + pair / 32;
  uint pos = pair < 32 ? g.y / a.cols : g.y % a.cols;
  float angle = float(pos) * precise::pow(10000.0f, -float(band) / 64.0f);
  float cs = precise::cos(angle), sn = precise::sin(angle);
  uint i = g.y * 1024 + g.x;
  float2 u = q[i], v = k[i];
  q[i] = float2(u.x * cs - u.y * sn, u.y * cs + u.x * sn);
  k[i] = float2(v.x * cs - v.y * sn, v.y * cs + v.x * sn);
}

// Bidirectional attention. One simdgroup per 16 queries and head.
// Maintain the softmax statistics in FP32 across 32-key tiles.
kernel void nc_vit_attn(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                        device const float* v [[buffer(2)]], device float* out [[buffer(3)]],
                        constant uint& n [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                        ushort l [[thread_index_in_simdgroup]]) {
  const ushort m0 = ((l >> 1) & 3) + 4 * (l >> 4), n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1);
  uint base = g.y * 128;
  constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto p = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto w = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
#define DEST op.template get_destination_cooperative_tensor<decltype(p), decltype(w), float>()
  auto cs = DEST; auto o0 = DEST; auto o1 = DEST; auto o2 = DEST; auto o3 = DEST;
#undef DEST
  for (int i = 0; i < 16; ++i) { o0[i] = 0; o1[i] = 0; o2[i] = 0; o3[i] = 0; }
  float mx[2] = {-INFINITY,-INFINITY}, den[2] = {0,0};
  for (uint j0 = 0; j0 < n; j0 += 32) {
    for (int i = 0; i < 16; ++i) cs[i] = 0;
    for (int c = 0; c < 4; ++c) {
      for (int i = 0; i < 16; ++i) {
        uint r = g.x * 16 + m0 + 8 * ((i >> 2) & 1);
        uint d = base + c * 32 + n0 + (i & 3) + 16 * (i >> 3);
        p[i] = bfloat(r < n ? q[r * 2048 + d] : 0.0f);
      }
      for (int i = 0; i < 32; ++i) {
        uint j = j0 + m0 + 8 * ((i >> 2) & 3);
        uint d = base + c * 32 + n0 + (i & 3) + 16 * (i >> 4);
        w[i] = bfloat(j < n ? k[j * 2048 + d] : 0.0f);
      }
      op.run(p, w, cs);
    }
    float s[16];
    for (int i = 0; i < 16; ++i) {
      uint j = j0 + n0 + (i & 3) + 16 * (i >> 3);
      s[i] = j < n ? cs[i] * 0.08838834764831844f : -INFINITY;
    }
    for (int r = 0; r < 2; ++r) {
      float next = mx[r];
      for (int i = 0; i < 16; ++i) if (((i >> 2) & 1) == r) next = max(next, s[i]);
      next = max(next, simd_shuffle_xor(next, 1));
      next = max(next, simd_shuffle_xor(next, 8));
      float keep = exp(mx[r] - next), sum = 0;
      for (int i = 0; i < 16; ++i) if (((i >> 2) & 1) == r) {
        float prob = exp(s[i] - next);
        sum += prob;
        p[i] = bfloat(prob);
        o0[i] *= keep; o1[i] *= keep; o2[i] *= keep; o3[i] *= keep;
      }
      sum += simd_shuffle_xor(sum, 1);
      sum += simd_shuffle_xor(sum, 8);
      den[r] = den[r] * keep + sum;
      mx[r] = next;
    }
    for (int c = 0; c < 4; ++c) {
      for (int i = 0; i < 32; ++i) {
        uint j = j0 + n0 + (i & 3) + 16 * (i >> 4);
        uint d = base + c * 32 + m0 + 8 * ((i >> 2) & 3);
        w[i] = bfloat(j < n ? v[j * 2048 + d] : 0.0f);
      }
      if (c == 0) op.run(p, w, o0);
      else if (c == 1) op.run(p, w, o1);
      else if (c == 2) op.run(p, w, o2);
      else op.run(p, w, o3);
    }
  }
  for (int i = 0; i < 16; ++i) {
    uint r = (i >> 2) & 1, row = g.x * 16 + m0 + 8 * r;
    if (row >= n) continue;
    uint off = row * 2048 + base + n0 + (i & 3) + 16 * (i >> 3);
    out[off] = o0[i] / den[r];
    out[off + 32] = o1[i] / den[r];
    out[off + 64] = o2[i] / den[r];
    out[off + 96] = o3[i] / den[r];
  }
}

kernel void nc_vit_add(device float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) { x[i] += y[i]; }

kernel void nc_vit_swiglu(device float* gate [[buffer(0)]], device const float* up [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) { gate[i] = silu(gate[i]) * up[i]; }

kernel void nc_vit_merge(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                         constant NcVitArgs& a [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  uint r = g.y / a.cols, c = g.y % a.cols;
  uint block = (r / 2) * (a.cols / 2) + c / 2;
  y[block * 8192 + g.x * 4 + (r % 2) * 2 + c % 2] = x[g.y * 2048 + g.x];
}

kernel void nc_vit_gelu(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float v = x[i];
  x[i] = 0.5f * v * (1.0f + precise::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
}
