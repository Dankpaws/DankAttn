// Dispatch dimensions and scratch layouts live in kernel_args.h.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#include "common.metal"
#include "../nemochonk/kernel_args.h"
#include "nemochonk_bf16.metal"
#include "nemochonk_mxfp8.metal"
#include "nemochonk_mxfp4.metal"

kernel void nc_fourth_gate(device const uint* margins [[buffer(0)]],
                           device NcFourthGate* gate [[buffer(1)]],
                           uint tid [[thread_index_in_threadgroup]]) {
  if (tid >= gate->count) return;
  const bool take = nc_margin_passes(margins[0], gate->threshold) &&
                    nc_margin_passes(margins[1], gate->threshold) &&
                    nc_margin_passes(margins[2], gate->threshold);
  if (!tid) gate->drafted = uint(take);
  const NcGrid groups = gate->requested[tid];
  gate->indirect[tid] = take ? groups : NcGrid{0, 0, 0};
}

kernel void nc_embed_repeat(device const uint* ids [[buffer(0)]],
                            device const bfloat* table [[buffer(1)]],
                            device float* streams [[buffer(2)]],
                            uint2 p [[thread_position_in_grid]]) {
  const bfloat x = table[ids[p.y] * 3072 + p.x];
  for (uint s = 0; s < 3; ++s) streams[(3 * p.y + s) * 3072 + p.x] = x;
}

template<ushort X, ushort Y>
static inline bfloat4 nc_quant_quartet(bfloat4 y);

static inline float4 nc_wide_updated(float4 prev, float4 u, float gain, float keep) {
  return fma(u, float4(gain), prev * keep);
}

template<bool MX, bool Write = false, bool Shortcut = false>
static inline void nc_read_norm(device float4* streams, device const float* logits,
                                device const bfloat4* norm, device float4* out, device bfloat4* frag,
                                uint m, ushort tid, threadgroup float* sums,
                                device const float4* update = nullptr, device const float4* add = nullptr,
                                device const float* write_logit = nullptr, device const float* retention = nullptr,
                                device const float* short_logits = nullptr, device const bfloat4* short_norm = nullptr,
                                device float4* shortcut = nullptr, device bfloat4* short_frag = nullptr) {
  float coeff[3], gain[3], keep[3];
  float4 mix[3], short_mix[3];
  float short_coeff[3], short_ss = 0;
  for (uint s = 0; s < 3; ++s) {
    coeff[s] = sigm(logits[s]);
    if (Shortcut) short_coeff[s] = sigm(short_logits[s]);
    if (Write) {
      gain[s] = 2.0f * sigm(write_logit[s]);
      keep[s] = 1.0f - 0.1f * sigm(-retention[s]);
    }
  }
  const uint base = tid / 4 + (tid & 3) * 64;
  float ss = 0;
  for (uint i = 0; i < 3; ++i) {
    const uint d = base + i * 256;
    float4 u = 0.0f;
    if (Write) {
      u = update[m * 768 + d];
      if (add) u += add[m * 768 + d];
    }
    float4 x = 0.0f, sx = 0.0f;
    for (uint s = 0; s < 3; ++s) {
      const uint k = (3 * m + s) * 768 + d;
      float4 v = streams[k];
      if (Write) {
        // Each quartet has one owner. Keep the residual in FP32 across blocks.
        v = nc_wide_updated(v, u, gain[s], keep[s]);
        streams[k] = v;
      }
      x = fma(float4(coeff[s]), v, x);
      if (Shortcut) sx = fma(float4(short_coeff[s]), v, sx);
    }
    mix[i] = x;
    const float4 v = transpose_lane4(mix[i], tid);
    for (uint j = 0; j < 4; ++j) ss = fma(v[j], v[j], ss);
    if (Shortcut) {
      short_mix[i] = sx;
      const float4 sv = transpose_lane4(short_mix[i], tid);
      for (uint j = 0; j < 4; ++j) short_ss = fma(sv[j], sv[j], short_ss);
    }
  }
  float r, short_r = 0;
  if (Shortcut) {
    // Two independent tg_sum reductions in the same order, sharing a barrier.
    const float a = simd_sum(ss), b = simd_sum(short_ss);
    if (!(tid & 31)) {
      sums[tid / 32] = a;
      sums[8 + tid / 32] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0, short_total = 0;
    for (uint i = 0; i < 8; ++i) {
      total += sums[i];
      short_total += sums[8 + i];
    }
    r = rsqrt(total / 3072.0f + 1e-5f);
    short_r = rsqrt(short_total / 3072.0f + 1e-5f);
  } else {
    r = rsqrt(tg_sum(ss, sums, tid, 256) / 3072.0f + 1e-5f);
  }
  for (uint i = 0; i < 3; ++i) {
    const uint d = base + i * 256;
    const bfloat4 y = bfloat4(mix[i] * r * float4(norm[d]));
    if (out) out[m * 768 + d] = float4(y);
    if (Shortcut) {
      const bfloat4 z = bfloat4(short_mix[i] * short_r * float4(short_norm[d]));
      if (short_frag) short_frag[frag_off(m, d * 4, 3072) / 4] = z;
      else shortcut[m * 768 + d] = float4(z);
    }
    // frag_off preserves the low two column bits, so a quartet is contiguous.
    if (frag) frag[frag_off(m, d * 4, 3072) / 4] = MX ? nc_quant_quartet<4, 8>(y) : y;
  }
}

kernel void nc_wide_read_rmsnorm(device float4* streams [[buffer(0)]],
                                 device const float* logits [[buffer(1)]],
                                 device const bfloat4* norm [[buffer(2)]],
                                 device float4* out [[buffer(3)]],
                                 uint m [[threadgroup_position_in_grid]],
                                 ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  nc_read_norm<false>(streams, logits, norm, out, nullptr, m, tid, sums);
}

kernel void nc_wide_read_rmsnorm_frag(device float4* streams [[buffer(0)]],
                                      device const float* logits [[buffer(1)]],
                                      device const bfloat4* norm [[buffer(2)]],
                                      device float4* out [[buffer(3)]],
                                      device bfloat4* frag [[buffer(4)]],
                                      uint m [[threadgroup_position_in_grid]],
                                      ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  nc_read_norm<false>(streams, logits, norm, out, frag, m, tid, sums);
}

kernel void nc_wide_read_rmsnorm_mxfp8(device float4* streams [[buffer(0)]],
                                       device const float* logits [[buffer(1)]],
                                       device const bfloat4* norm [[buffer(2)]],
                                       device float4* out [[buffer(3)]],
                                       device bfloat4* frag [[buffer(4)]],
                                       constant uint& keep_x [[buffer(5)]],
                                       uint m [[threadgroup_position_in_grid]],
                                       ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  nc_read_norm<true>(streams, logits, norm, keep_x ? out : nullptr, frag, m, tid, sums);
}

// Attention and the MoE shortcut both read the same committed FP32 streams.
kernel void nc_wide_write_read_moe(device float4* streams [[buffer(0)]],
                                    device const float* logits [[buffer(1)]],
                                    device const bfloat4* norm [[buffer(2)]],
                                    device float4* out [[buffer(3)]],
                                    device const float4* update [[buffer(4)]],
                                    device const float4* shared [[buffer(5)]],
                                    device const float* write_logit [[buffer(6)]],
                                    device const float* retention [[buffer(7)]],
                                    device bfloat4* frag [[buffer(8)]],
                                    device const float* short_logits [[buffer(9)]],
                                    device const bfloat4* short_norm [[buffer(10)]],
                                    device float4* shortcut [[buffer(11)]],
                                    constant uint2& flags [[buffer(12)]],
                                    uint m [[threadgroup_position_in_grid]],
                                    ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float sums[16];
  nc_read_norm<true, true, true>(streams, logits, norm, out, flags.y ? frag : nullptr, m, tid, sums,
                                 update, flags.x ? shared : nullptr, write_logit, retention,
                                 short_logits, short_norm, shortcut);
}

// Prefill packs both BF16 operands directly. Only sparse indexing
// also consumes a row-major mixer input.
kernel void nc_wide_write_read_moe_pf(device float4* streams [[buffer(0)]],
                                    device const float* logits [[buffer(1)]],
                                    device const bfloat4* norm [[buffer(2)]],
                                    device float4* out [[buffer(3)]],
                                    device const float4* update [[buffer(4)]],
                                    device const float4* shared [[buffer(5)]],
                                    device const float* write_logit [[buffer(6)]],
                                    device const float* retention [[buffer(7)]],
                                    device bfloat4* frag [[buffer(8)]],
                                    device const float* short_logits [[buffer(9)]],
                                    device const bfloat4* short_norm [[buffer(10)]],
                                    device bfloat4* short_frag [[buffer(11)]],
                                    constant uint2& flags [[buffer(12)]],
                                    uint m [[threadgroup_position_in_grid]],
                                    ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float sums[16];
  nc_read_norm<false, true, true>(streams, logits, norm, flags.y ? out : nullptr, frag, m, tid, sums,
                                 update, flags.x ? shared : nullptr, write_logit, retention,
                                 short_logits, short_norm, nullptr, short_frag);
}

kernel void nc_wide_write_read_rmsnorm(device float4* streams [[buffer(0)]],
                                       device const float* logits [[buffer(1)]],
                                       device const bfloat4* norm [[buffer(2)]],
                                       device float4* out [[buffer(3)]],
                                       device const float4* update [[buffer(4)]],
                                       device const float4* shared [[buffer(5)]],
                                       device const float* write_logit [[buffer(6)]],
                                       device const float* retention [[buffer(7)]],
                                       constant uint2& flags [[buffer(8)]],
                                       uint m [[threadgroup_position_in_grid]],
                                       ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  nc_read_norm<false, true>(streams, logits, norm, out, nullptr, m, tid, sums,
                            update, flags.x ? shared : nullptr, write_logit, retention);
}

kernel void nc_wide_write_read_rmsnorm_mxfp8(device float4* streams [[buffer(0)]],
                                             device const float* logits [[buffer(1)]],
                                             device const bfloat4* norm [[buffer(2)]],
                                             device float4* out [[buffer(3)]],
                                             device const float4* update [[buffer(4)]],
                                             device const float4* shared [[buffer(5)]],
                                             device const float* write_logit [[buffer(6)]],
                                             device const float* retention [[buffer(7)]],
                                             device bfloat4* frag [[buffer(8)]],
                                             constant uint2& flags [[buffer(9)]],
                                             uint m [[threadgroup_position_in_grid]],
                                             ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  nc_read_norm<true, true>(streams, logits, norm, flags.y ? out : nullptr, frag, m, tid, sums,
                           update, flags.x ? shared : nullptr, write_logit, retention);
}

kernel void nc_wide_write_read_rmsnorm_frag(device float4* streams [[buffer(0)]],
                                            device const float* logits [[buffer(1)]],
                                            device const bfloat4* norm [[buffer(2)]],
                                            device float4* out [[buffer(3)]],
                                            device const float4* update [[buffer(4)]],
                                            device const float4* shared [[buffer(5)]],
                                            device const float* write_logit [[buffer(6)]],
                                            device const float* retention [[buffer(7)]],
                                            device bfloat4* frag [[buffer(8)]],
                                            constant uint2& flags [[buffer(9)]],
                                            uint m [[threadgroup_position_in_grid]],
                                            ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  nc_read_norm<false, true>(streams, logits, norm, flags.y ? out : nullptr, frag, m, tid, sums,
                            update, flags.x ? shared : nullptr, write_logit, retention);
}

#include "nemochonk_quant.metal"

// X, Y and 16 are the lane bits selecting quartets within a 32-column
// MX block. Wide reads use 4 and 8, paired fragment stores use 1 and 2.
template<ushort X, ushort Y>
static inline bfloat4 nc_quant_quartet(bfloat4 y) {
  const float4 a = abs(float4(y));
  float peak = max(max(a.x, a.y), max(a.z, a.w));
  peak = max(peak, simd_shuffle_xor(peak, X));
  peak = max(peak, simd_shuffle_xor(peak, Y));
  peak = max(peak, simd_shuffle_xor(peak, 16));
  const float scale = nc_scale(peak);
  for (uint j = 0; j < 4; ++j) {
    uchar code;
    y[j] = nc_quant_scaled(float(y[j]), scale, code);
  }
  return y;
}

kernel void nc_mxfp8_quant_act(device const float* x [[buffer(0)]],
                               device uchar* bytes [[buffer(1)]],
                               device half* scales [[buffer(2)]],
                               device bfloat* qdq [[buffer(3)]],
                               constant NcQuantArgs& a [[buffer(4)]],
                               uint2 p [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
  const uint k_blk = p.x * 4 + sg;
  if (k_blk * 32 >= a.K) return;
  const uint k = k_blk * 32 + lane, i = p.y * a.K + k;
  float scale;
  uchar code;
  const bfloat value = nc_quant_value(x[i], scale, code);
  if (!a.frag) {
    if (lane == 0) scales[i / 32] = half(scale);
    bytes[i] = code;
    qdq[i] = value;
  } else {
    qdq[frag_off(p.y, k, a.K)] = value;
  }
}

// One SIMD group per 32 contiguous columns, including compact expert rows.
static inline void nc_relu_quant(device const float* x, device bfloat* frag, uint K, uint2 p) {
  const float t = 16.0f * tanh(x[p.y * K + p.x] / 16.0f);
  const float h = max(0.0f, t);
  const float v = h * h;
  float scale;
  uchar code;
  frag[frag_off(p.y, p.x, K)] = nc_quant_value(v, scale, code);
}

kernel void nc_relu2_mxfp8_frag(device const float* x [[buffer(0)]],
                                device bfloat* frag [[buffer(1)]],
                                constant uint& K [[buffer(2)]],
                                uint2 p [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
  nc_relu_quant(x, frag, K, uint2(p.x * 128 + sg * 32 + lane, p.y));
}

// Row-major raw BF16 fallback for the four-column index projection.
kernel void nc_raw_pf(device const float4* x [[buffer(0)]], device const bfloat4* w [[buffer(1)]],
                      device float4* y [[buffer(2)]], constant NcRawArgs& a [[buffer(3)]],
                      uint2 p [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort t [[thread_index_in_threadgroup]]) {
  threadgroup float4 xs[2][32][9], ws[2][24][9];  // K stride 32 + 4
  const uint row = 32 * p.y, col = 24 * p.x;
  const uint r = t / 8, k4 = t % 8;
  simdgroup_float8x8 acc[3];
  #pragma unroll
  for (uint j = 0; j < 3; ++j)
    acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint k = 0; k < 768; k += 8) {
    const uint bank = (k / 8) & 1;
    #pragma unroll
    for (uint i = r; i < 32; i += 16) {
      xs[bank][i][k4] = row + i < a.M ? x[(row + i) * 768 + k + k4] : float4(0);
      if (i < 24)
        ws[bank][i][k4] = col + i < a.N ? float4(w[(col + i) * 768 + k + k4]) : float4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint q = 0; q < 8; q += 2) {
      simdgroup_float8x8 lhs;
      simdgroup_load(lhs, (threadgroup float*)&xs[bank][sg * 8][q], 36);
      #pragma unroll
      for (uint j = 0; j < 3; ++j) {
        if (col + j * 8 < a.N) {
          simdgroup_float8x8 rhs;
          simdgroup_load(rhs, (threadgroup float*)&ws[bank][j * 8][q], 36, ulong2(0), true);
          simdgroup_multiply_accumulate(acc[j], lhs, rhs, acc[j]);
        }
      }
    }
  }

  // The last step reads bank 1, so bank 0 can hold the output now.
  #pragma unroll
  for (uint j = 0; j < 3; ++j)
    simdgroup_store(acc[j], (threadgroup float*)&xs[0][sg * 8][j * 2], 36);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = t; i < 32 * 6; i += 128) {
    const uint m = row + i / 6, n = col + 4 * (i % 6);
    if (m < a.M && n < a.N)
      y[m * (a.N / 4) + n / 4] = float4(bfloat4(xs[0][i / 6][i % 6]));
  }
}

// One 16x32 fragment consists of two 8x32 bands. Each contiguous
// eight-bfloat word pairs quartets at rows r and r+8. Invert frag_off
// for word t, so consecutive writers cover consecutive 16-byte stores.
static inline uint2 nc_frag_pair(uint t) {
  const uint lane = t >> 1;
  return uint2((t & 1) * 16 + (lane & 1) * 4 + (lane & 8),
               ((lane >> 1) & 3) + (lane >> 4) * 4);
}

static inline void nc_store_pair(device bfloat* out, uint row, uint rows,
                                 bfloat4 lo, bfloat4 hi) {
  if (row + 8 < rows)
    *(device uint4*)out = uint4(as_type<uint2>(lo), as_type<uint2>(hi));
  else
    *(device bfloat4*)out = lo;
}

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// Three 64x32 tiles across N. The first spans the decay/beta split at
// column 24. Alternate K64 panels to publish and retire in one barrier.
kernel void nc_raw_gdp_pf(device const bfloat4* frag [[buffer(0)]],
                          device const uint4* decay [[buffer(1)]],
                          device const uint4* beta [[buffer(2)]],
                          device float* yd [[buffer(3)]],
                          device float* yb [[buffer(4)]],
                          constant uint& M [[buffer(5)]],
                          uint2 p [[threadgroup_position_in_grid]],
                          ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto wb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

  threadgroup bfloat4 panel[2][2][8][32];
  const uint rb = p.y * 4 + sg;
  // Four lanes load each K32 row, scattering adjacent quartets to
  // consecutive lanes of the transposed right operand.
  const uint col = p.x * 32 + sg * 8 + (lane >> 2);
  device const uint4* w = col < 24 ? decay + col * 384 : beta + (col - 24) * 384;
  const uint q = sg + 2 * (lane & 2);
  const uint dst = ((lane >> 1) & 6) | ((lane & 1) << 3) | (lane & 16);
  for (uint k = 0; k < 96; k += 2) {
    const uint bank = (k >> 1) & 1;
    #pragma unroll
    for (uint u = 0; u < 2; ++u) {
      const uint4 word = w[(k + u) * 4 + (lane & 3)];
      panel[bank][u][q][dst] = as_type<bfloat4>(word.xy);
      panel[bank][u][q][dst + 1] = as_type<bfloat4>(word.zw);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rb * 16 >= M) continue;
    for (uint u = 0; u < 2; ++u) {
      device const bfloat4* xp = frag + ((rb * 96 + k + u) * 32 + lane) * 4;
      for (int j = 0; j < 4; ++j) {
        const bfloat4 v = xp[j];
        xa[4*j] = v.x; xa[4*j+1] = v.y; xa[4*j+2] = v.z; xa[4*j+3] = v.w;
      }
      for (int j = 0; j < 8; ++j) {
        const bfloat4 v = panel[bank][u][j][lane];
        wb[4*j] = v.x; wb[4*j+1] = v.y; wb[4*j+2] = v.z; wb[4*j+3] = v.w;
      }
      op.run(xa, wb, acc);
    }
  }
  const uint m0 = rb * 16 + ((lane >> 1) & 3) + 4 * (lane >> 4);
  const uint n0 = p.x * 32 + 4 * (lane & 1) + (lane & 8);
  for (int i = 0; i < 16; ++i) {
    const uint m = m0 + 8 * ((i >> 2) & 1);
    if (m >= M) continue;
    const uint n = n0 + (i & 3) + 16 * (i >> 3);
    const float y = float(bfloat(acc[i]));
    if (n < 24) yd[m * 24 + n] = y;
    else yb[m * 72 + n - 24] = y;
  }
}

// Plain BF16 packing can gather the two quartets directly.
kernel void nc_frag_pf(device const float4* x [[buffer(0)]],
                       device bfloat* frag [[buffer(1)]],
                       constant NcFragArgs& a [[buffer(2)]],
                       uint2 p [[threadgroup_position_in_grid]],
                       ushort t [[thread_index_in_threadgroup]]) {
  const uint2 q = nc_frag_pair(t);
  const uint row = p.y * 16 + q.y;
  if (row >= a.rows) return;
  const uint i = (row * a.K + p.x * 32 + q.x) / 4;
  const bfloat4 lo = bfloat4(x[i]);
  const bfloat4 hi = row + 8 < a.rows ? bfloat4(x[i + 2 * a.K]) : bfloat4(bfloat(0.0f));
  nc_store_pair(frag + frag_off(p.y * 16, p.x * 32, a.K) + t * 8, row, a.rows, lo, hi);
}

kernel void nc_frag(device const float* x [[buffer(0)]], device bfloat* f [[buffer(1)]],
                    constant uint& k [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
  if (p.x < k) f[frag_off(p.y,p.x,k)] = bfloat(x[p.y*k+p.x]);
}

// Round directly on the scaled E4M3 lattice. For positive magnitudes the
// step is max(2^(floor(log2(v))-3), scale * 2^-9). Adding a power of two
// with that FP32 ULP rounds to nearest even, then subtraction is exact.
// Keep these operations separate (safe math). Only raw inputs can exceed
// 448 * scale, since the ReLU paths are bounded by 256.
template<bool Relu>
static inline bfloat4 nc_quant_frag_quartet(float4 u) {
  float4 v = u;
  if (Relu) {
    v = float4(0.0f);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
      if (u[i] > 0.0f) {
        // At and above 64 the squared result rounds to 256 in MXFP8.
        float h = 16.0f;
        if (u[i] < 64.0f) {
          h = 16.0f * tanh(u[i] * 0.0625f);
        }
        v[i] = h * h;
      }
    }
  }
  // Bits 0, 1 and 4 of nc_frag_pair's word index span one MX block.
  float4 mag = Relu ? v : abs(v);
  float peak = max(max(mag.x, mag.y), max(mag.z, mag.w));
  peak = max(peak, simd_shuffle_xor(peak, 1));
  peak = max(peak, simd_shuffle_xor(peak, 2));
  peak = max(peak, simd_shuffle_xor(peak, 16));
  const float scale = nc_scale(peak);
  if (!Relu) mag = min(mag, float4(448.0f * scale));
  const uint4 exponent = as_type<uint4>(mag) & 0x7f800000u;
  const uint min_bias = as_type<uint>(scale) + (14u << 23);
  const float4 bias = as_type<float4>(max(exponent + (20u << 23), uint4(min_bias)));
  const float4 rounded = (mag + bias) - bias;
  return bfloat4(Relu ? rounded : copysign(rounded, v));
}

template<bool Relu>
static inline void nc_quant_frag_pf(device const float4* x, device bfloat* frag,
                                    constant NcFragArgs& a, uint2 p, ushort t) {
  const uint2 q = nc_frag_pair(t);
  const uint row = p.y * 16 + q.y;
  const uint i = (row * a.K + p.x * 32 + q.x) / 4;
  // Keep all shuffle partners active for the partial last fragment.
  const float4 lo = row < a.rows ? x[i] : float4(0);
  const float4 hi = row + 8 < a.rows ? x[i + 2 * a.K] : float4(0);
  const bfloat4 y0 = nc_quant_frag_quartet<Relu>(lo);
  const bfloat4 y1 = nc_quant_frag_quartet<Relu>(hi);
  if (row < a.rows)
    nc_store_pair(frag + frag_off(p.y * 16, p.x * 32, a.K) + t * 8, row, a.rows, y0, y1);
}

kernel void nc_relu2_mxfp8_frag_pf(device const float4* x [[buffer(0)]],
                                   device bfloat* frag [[buffer(1)]],
                                   constant NcFragArgs& a [[buffer(2)]],
                                   uint2 p [[threadgroup_position_in_grid]],
                                   ushort t [[thread_index_in_threadgroup]]) {
  nc_quant_frag_pf<true>(x, frag, a, p, t);
}

kernel void nc_mxfp8_quant_act_pf(device const float4* x [[buffer(0)]],
                                  device bfloat* frag [[buffer(1)]],
                                  constant NcFragArgs& a [[buffer(2)]],
                                  uint2 p [[threadgroup_position_in_grid]],
                                  ushort t [[thread_index_in_threadgroup]]) {
  nc_quant_frag_pf<false>(x, frag, a, p, t);
}

// One SIMD group per expert. Each half loads a different 768-column
// partition, two adjacent quartets per lane. Restore the original lane
// order before simd_sum, then join the four partitions in increasing K.
template<uint Rows>
static inline void nc_moe_router_tile(device const float4* shortcut,
                                      device const uint4* gate,
                                      device float* logits,
                                      uint expert, uint m0, ushort lane) {
  float logit[Rows] = {};
#pragma clang loop unroll(full)
  for (uint pair = 0; pair < 2; ++pair) {
    const uint base = (pair * 2 + lane / 16) * 96 + (lane & 15);
    float4 lo[Rows] = {}, hi[Rows] = {};
#pragma clang loop unroll(full)
    for (uint i = 0; i < 6; ++i) {
      const uint k = base + i * 16;
      const uint4 w = gate[expert * 384 + k];
      const float4 wlo = float4(as_type<bfloat4>(w.xy));
      const float4 whi = float4(as_type<bfloat4>(w.zw));
#pragma clang loop unroll(full)
      for (uint r = 0; r < Rows; ++r) {
        const uint x = (m0 + r) * 768 + k * 2;
        lo[r] = fma(shortcut[x], wlo, lo[r]);
        hi[r] = fma(shortcut[x + 1], whi, hi[r]);
      }
    }
#pragma clang loop unroll(full)
    for (uint r = 0; r < Rows; ++r) {
      const float a = (lo[r].x + lo[r].y) + (lo[r].z + lo[r].w);
      const float b = (hi[r].x + hi[r].y) + (hi[r].z + hi[r].w);
      for (ushort part = 0; part < 2; ++part) {
        const ushort src = lane / 2 + part * 16;
        const float even = simd_shuffle(a, src);
        const float odd = simd_shuffle(b, src);
        logit[r] += simd_sum((lane & 1) ? odd : even);
      }
    }
  }
  if (!lane) {
#pragma clang loop unroll(full)
    for (uint r = 0; r < Rows; ++r)
      logits[(m0 + r) * 512 + expert] = logit[r];
  }
}

kernel void nc_moe_router_scores(device const float4* shortcut [[buffer(0)]],
                                 device const uint4* gate [[buffer(1)]],
                                 device float* logits [[buffer(2)]],
                                 uint2 p [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
  nc_moe_router_tile<1>(shortcut, gate, logits, p.x, p.y, lane);
}

kernel void nc_moe_router_scores_multi(device const float4* shortcut [[buffer(0)]],
                                       device const uint4* gate [[buffer(1)]],
                                       device float* logits [[buffer(2)]],
                                       constant uint& M [[buffer(3)]],
                                       uint2 p [[threadgroup_position_in_grid]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
  const uint m0 = p.y * 4;
  switch (M - m0) {
    case 1: nc_moe_router_tile<1>(shortcut, gate, logits, p.x, m0, lane); break;
    case 2: nc_moe_router_tile<2>(shortcut, gate, logits, p.x, m0, lane); break;
    case 3: nc_moe_router_tile<3>(shortcut, gate, logits, p.x, m0, lane); break;
    default: nc_moe_router_tile<4>(shortcut, gate, logits, p.x, m0, lane); break;
  }
}

kernel void nc_moe_router_scores_five(device const float4* shortcut [[buffer(0)]],
                                      device const uint4* gate [[buffer(1)]],
                                      device float* logits [[buffer(2)]],
                                      uint2 p [[threadgroup_position_in_grid]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
  nc_moe_router_tile<5>(shortcut, gate, logits, p.x, 0, lane);
}

// One SIMD group per row selects all ten experts without TG barriers.
// Each lane retains its 16 candidates. Ties always prefer the lowest ID.
static inline uint nc_select_top10(device const float* logits, device const float* bias,
                                    device float* weights, ushort lane) {
  float score[16];
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16; ++i) {
    const uint e = i * 32 + lane;
    score[i] = sigm(logits[e]) + bias[e];
  }
  uint expert = 0;
  uint used = 0;
  for (uint j = 0; j < 10; ++j) {
    // Reduce scores independently of the ID tie break. Only the winning
    // rank needs its unbiased sigmoid, so keep it out of the search loop.
    float peak[4];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i)
      peak[i] = fmax(fmax(score[i], score[i + 4]), fmax(score[i + 8], score[i + 12]));
    const float best = fmax(-INFINITY, fmax(fmax(peak[0], peak[1]), fmax(peak[2], peak[3])));
    const float high = simd_max(best);
    uint hits = 0;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i)
      hits |= score[i] == best ? (1u << i) : 0u;
    const uint avail = (~used) & 0xFFFFu;
    const uint fallback_id = avail ? ctz(avail) * 32 + lane : 512u;
    const uint id = best > -INFINITY ? ctz(hits) * 32 + lane : lane;
    const uint pick = high > -INFINITY ? simd_min(best == high ? id : 512u) : simd_min(fallback_id);
    if (lane == j) expert = pick < 512u ? pick : 512u;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i)
      if (pick == i * 32 + lane) { score[i] = -INFINITY; used |= (1u << i); }
  }
  const float selected = (expert < 512 && isfinite(logits[expert])) ? sigm(logits[expert]) : 0.0f;
  float sum = 0;
#pragma clang loop unroll(full)
  for (ushort j = 0; j < 10; ++j) sum += simd_shuffle(selected, j);
  if (lane < 10) weights[lane] = sum > 0 ? selected / sum * 3.16f : 0.0f;
  return expert & 511u;
}

kernel void nc_moe_router_top10_single(device const float* logits [[buffer(0)]],
                                        device const float* bias [[buffer(1)]],
                                        device float* weights [[buffer(2)]],
                                        device uint* slots [[buffer(3)]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
  const uint expert = nc_select_top10(logits, bias, weights, lane);
  if (lane < 10) slots[lane] = expert;
}

kernel void nc_moe_router_top10_plan(device const float* logits [[buffer(0)]],
                                     device const float* bias [[buffer(1)]],
                                     device float* weights [[buffer(2)]],
                                     device uint* slots [[buffer(3)]],
                                     device uint* roff [[buffer(4)]],
                                     device uint* rcnt [[buffer(5)]],
                                     device uint* rlist [[buffer(6)]],
                                     device uint* cidx [[buffer(7)]],
                                     device uint* wtile [[buffer(8)]],
                                     device uint* ind [[buffer(9)]],
                                     constant NcPlanArgs& a [[buffer(10)]],
                                     ushort tid [[thread_index_in_threadgroup]],
                                     ushort m [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint rows[512];
  threadgroup uint offsets[512], totals[16];
  atomic_store_explicit(&rows[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint expert = 0;
  if (m < a.M) expert = nc_select_top10(logits + m * 512, bias, weights + m * 10, lane);

  // At most one hit per row per expert. A bit mask gives both the count
  // and a deterministic compact row index without a second atomic pass.
  if (m < a.M && lane < 10)
    atomic_fetch_or_explicit(&rows[expert], 1u << m, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint mask = atomic_load_explicit(&rows[tid], memory_order_relaxed);
  const uint tr = nc_mx4_tile_rows(a.M);
  const uint count = popcount(mask), tiles = (count + tr - 1) / tr;
  // Each field totals at most 16 * 10, so no carries between bytes.
  const uint packed = (tiles << 16) | (count << 8) | uint(count != 0);
  const uint inc = simd_prefix_inclusive_sum(packed);
  if (lane == 31) totals[m] = inc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint prefix = inc - packed;
  for (uint i = 0; i < m; ++i) prefix += totals[i];
  const uint z = prefix & 255, offset = (prefix >> 8) & 255, tile = prefix >> 16;
  offsets[tid] = offset;
  if (count) {
    slots[z] = tid;
    roff[z] = offset;
    rcnt[z] = count;
    if (a.M > tr) {
      for (uint i = 0; i < tiles; ++i) wtile[tile + i] = (z << 16) | i;
    }
  }
  if (tid == 511) {
    ind[0] = a.gx_gu; ind[1] = tile + tiles; ind[2] = 1;
    ind[3] = a.gx_dn; ind[4] = tile + tiles; ind[5] = 1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (m < a.M && lane < 10) {
    const uint hits = atomic_load_explicit(&rows[expert], memory_order_relaxed);
    const uint row = offsets[expert] + popcount(hits & ((1u << m) - 1));
    rlist[row] = m;
    cidx[m * 10 + lane] = row;
  }
}

kernel void nc_moe_router_top10(device const float* logits [[buffer(0)]],
                                device const float* bias [[buffer(1)]],
                                device uint* ids [[buffer(2)]],
                                device float* weights [[buffer(3)]],
                                uint m [[threadgroup_position_in_grid]],
                                ushort e [[thread_index_in_threadgroup]]) {
  threadgroup float best[16], selected[10];
  threadgroup uint index[16], winner[10];
  const float sigma = sigm(logits[m * 512 + e]);
  float score = sigma + bias[e];
  for (uint j = 0; j < 10; ++j) {
    const float high = simd_max(score);
    const uint id = simd_min(score == high ? uint(e) : 512u);
    if ((e & 31) == 0) {
      best[e / 32] = high;
      index[e / 32] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e < 32) {
      const float v = e < 16 ? best[e] : -INFINITY;
      const float peak = simd_max(v);
      const uint pick = simd_min(e < 16 && v == peak ? index[e] : 512u);
      if (!e) winner[j] = pick;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == winner[j]) {
      selected[j] = sigma;
      score = -INFINITY;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (e < 10) {
    float sum = 0;
    for (uint j = 0; j < 10; ++j) sum += selected[j];
    ids[m * 10 + e] = winner[e];
    weights[m * 10 + e] = sum > 0.0f ? selected[e] / sum * 3.16f : 0.0f;
  }
}

// Integer histogram atomics only. cidx restores top-k order before any
// floating-point combine, irrespective of the order rows enter a bucket.
DANKATTN_DEFINE_PLAN_LISTS(nc_moe_plan_lists, NcPlanArgs)

kernel void nc_moe_combine_rmsnorm(device const float4* experts [[buffer(0)]],
                                   device const uint* cidx [[buffer(1)]],
                                   device const float* weights [[buffer(2)]],
                                   device const bfloat4* norm [[buffer(3)]],
                                   device bfloat4* frag [[buffer(4)]],
                                   constant uint2& flags [[buffer(5)]],
                                   uint m [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  // Three lanes per quartet load the three 256-column stripes. Transpose
  // only for RMS so each of the original 256 lanes squares in stripe order.
  const uint d = tid / 4 + (tid & 3) * 64;
  float4 x = 0.0f;
  if (d < 192) {
#pragma clang loop unroll(full)
    for (uint j = 10 * m; j < 10 * m + 10; ++j)
      x = fma(float4(weights[j]), experts[(flags.y ? j : cidx[j]) * 192 + d], x);
  }
  const float4 v = transpose_lane4(x, tid);
  float ss = 0;
  for (uint i = 0; i < 3; ++i) ss = fma(v[i], v[i], ss);
  const float r = rsqrt(tg_sum(ss, sums, tid, 256) / 768.0f + 1e-5f);
  if (d < 192) {
    const bfloat4 y = bfloat4(x * r * float4(norm[d]));
    if (flags.x) frag[frag_off(m, d * 4, 768) / 4] = y;
    else ((device float4*)frag)[m * 192 + d] = float4(y);
  }
}

// A SIMD group owns a contiguous MX block on each iteration. Keep
// the original BF16 boundary between RMS normalization and quantization.
static inline bfloat nc_mtp_quant(float normalized) {
  float scale;
  uchar code;
  return nc_quant_value(float(bfloat(normalized)), scale, code);
}

// Each deeper proposal consumes the preceding normalized hidden row and token.
kernel void nc_mtp_chain(device const float* src [[buffer(0)]],
                         device const uint* tokens [[buffer(1)]],
                         device float* dst [[buffer(2)]],
                         device uint* ids [[buffer(3)]],
                         constant uint2* from [[buffer(4)]],
                         uint row [[threadgroup_position_in_grid]],
                         ushort tid [[thread_index_in_threadgroup]]) {
  if (!tid) ids[row] = tokens[from[row].y];
  for (uint d = tid; d < 3072; d += 256)
    dst[row * 3072 + d] = src[from[row].x * 3072 + d];
}

kernel void nc_mtp_concat_norm_mxfp8(device const bfloat* table [[buffer(0)]],
                                     device const float* h [[buffer(1)]],
                                     device const bfloat* norm_e [[buffer(2)]],
                                     device const bfloat* norm_h [[buffer(3)]],
                                     device bfloat* out [[buffer(4)]],
                                     device const uint* ids [[buffer(5)]],
                                     uint2 p [[threadgroup_position_in_grid]],
                                     ushort tid [[thread_index_in_threadgroup]]) {
  device const bfloat* emb = table + ids[p.y] * 3072u;
  threadgroup float sums[8];
  float x[12], ss = 0;
  for (uint i = 0; i < 12; ++i) {
    const uint d = tid + i * 256;
    x[i] = p.x == 0 ? float(emb[d]) : h[p.y * 3072 + d];
    ss = fma(x[i], x[i], ss);
  }
  const float r = rsqrt(tg_sum(ss, sums, tid, 256) / 3072.0f + 1e-5f);
  for (uint i = 0; i < 12; ++i) {
    const uint d = tid + i * 256;
    const float w = p.x == 0 ? float(norm_e[d]) : float(norm_h[d]);
    out[frag_off(p.y, p.x * 3072 + d, 6144)] = nc_mtp_quant(x[i] * r * w);
  }
}

// Inlined callers select the residual inputs and required output layouts.
// Attention also needs FP32 rows for its index projections.
static inline void nc_mtp_norm(device const float* x, device const bfloat* w,
                               device const float* update, device const float* shared,
                               device float* residual, device float* out, device bfloat* mx,
                               uint m, ushort tid, threadgroup float* sums) {
  float values[12], ss = 0;
  for (uint i = 0; i < 12; ++i) {
    const uint d = m * 3072 + tid + i * 256;
    float v = x[d];
    if (update) {
      const float delta = shared ? update[d] + shared[d] : update[d];
      v = float(bfloat(v + delta));
      if (residual) residual[d] = v;
    }
    values[i] = v;
    ss = fma(v, v, ss);
  }
  const float r = rsqrt(tg_sum(ss, sums, tid, 256) / 3072.0f + 1e-5f);
  for (uint i = 0; i < 12; ++i) {
    const uint d = tid + i * 256;
    const float y = values[i] * r * float(w[d]);
    if (out) out[m * 3072 + d] = float(bfloat(y));
    if (mx) mx[frag_off(m, d, 3072)] = nc_mtp_quant(y);
  }
}

kernel void nc_mtp_attn_norm(device const float* x [[buffer(0)]],
                             device const bfloat* w [[buffer(1)]],
                             device float* out [[buffer(2)]],
                             device bfloat* mx [[buffer(3)]],
                             uint m [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  nc_mtp_norm(x, w, nullptr, nullptr, nullptr, out, mx, m, tid, sums);
}

kernel void nc_mtp_short_norm(device const float* x [[buffer(0)]],
                              device const bfloat* w [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              uint m [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  nc_mtp_norm(x, w, nullptr, nullptr, nullptr, out, nullptr, m, tid, sums);
}

kernel void nc_mtp_ffn_norm(device const float* x [[buffer(0)]],
                            device const bfloat* w [[buffer(1)]],
                            device const float* update [[buffer(2)]],
                            device float* residual [[buffer(3)]],
                            device bfloat* mx [[buffer(4)]],
                            uint m [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  nc_mtp_norm(x, w, update, nullptr, residual, nullptr, mx, m, tid, sums);
}

kernel void nc_mtp_out_norm(device const float* x [[buffer(0)]],
                            device const bfloat* w [[buffer(1)]],
                            device const float* update [[buffer(2)]],
                            device const float* shared [[buffer(3)]],
                            device float* out [[buffer(4)]],
                            uint m [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  nc_mtp_norm(x, w, update, shared, nullptr, out, nullptr, m, tid, sums);
}

// Reduce each SIMD group to its highest key and lowest matching token.
// Only the first SIMD group needs to combine the eight group winners.
static inline NcWinner nc_simd_best(NcWinner v) {
  uint key = simd_max(v.key);
  return {key, simd_min(v.key == key ? v.token : 0xffffffffu)};
}
static inline NcWinner nc_group_best(NcWinner v, threadgroup NcWinner* tmp, ushort tid) {
  v = nc_simd_best(v);
  if (!(tid & 31)) tmp[tid >> 5] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32) v = nc_simd_best(tmp[tid & 7]);
  return v;
}

kernel void nc_argmax_final(device const NcWinner* partials [[buffer(0)]],
                            device uint* token [[buffer(1)]],
                            ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup NcWinner tmp[8];
  NcWinner v = partials[tid];
  for (uint i = tid + 256; i < NC_LM_PARTS; i += 256) v = nc_best(v, partials[i]);
  v = nc_group_best(v, tmp, tid);
  if (!tid) *token = v.token;
}
