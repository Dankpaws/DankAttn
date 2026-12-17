// Dispatch dimensions and scratch layouts live in kernel_args.h.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#include "common.metal"
#include "../nemochonk/kernel_args.h"
#include "nemochonk_bf16.metal"
#include "nemochonk_mxfp8.metal"
#include "nemochonk_mxfp4.metal"

kernel void nc_embed_repeat(device const uint* ids [[buffer(0)]],
                            device const bfloat* table [[buffer(1)]],
                            device bfloat* streams [[buffer(2)]],
                            uint2 p [[thread_position_in_grid]]) {
  const bfloat x = table[ids[p.y] * 3072 + p.x];
  for (uint s = 0; s < 3; ++s) streams[(3 * p.y + s) * 3072 + p.x] = x;
}

template<ushort X, ushort Y>
static inline bfloat4 nc_quant_quartet(bfloat4 y);

static inline bfloat4 nc_wide_updated(bfloat4 prev, float4 u, float gain, float keep) {
  return bfloat4(fma(u, float4(gain), float4(prev) * keep));
}

template<bool MX, bool Write = false, bool Shortcut = false>
static inline void nc_read_norm(device bfloat4* streams, device const float* logits,
                                device const bfloat4* norm, device float4* out, device bfloat4* frag,
                                uint m, ushort tid, threadgroup float* sums,
                                device const float4* update = nullptr, device const float4* add = nullptr,
                                device const float* write_logit = nullptr, device const float* retention = nullptr,
                                device const float* short_logits = nullptr, device const bfloat4* short_norm = nullptr,
                                device float4* shortcut = nullptr) {
  float coeff[3], gain[3], keep[3];
  float4 mix[3], short_mix[3];
  float short_coeff[3], short_ss = 0;
  for (uint s = 0; s < 3; ++s) {
    coeff[s] = float(bfloat(sigm(logits[s])));
    if (Shortcut) short_coeff[s] = float(bfloat(sigm(short_logits[s])));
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
      bfloat4 v = streams[k];
      if (Write) {
        // Each quartet has one owner. Mix the same rounded BF16 value we store.
        v = nc_wide_updated(v, u, gain[s], keep[s]);
        streams[k] = v;
      }
      x = fma(float4(coeff[s]), float4(v), x);
      if (Shortcut) sx = fma(float4(short_coeff[s]), float4(v), sx);
    }
    mix[i] = float4(bfloat4(x));
    const float4 v = transpose_lane4(mix[i], tid);
    for (uint j = 0; j < 4; ++j) ss = fma(v[j], v[j], ss);
    if (Shortcut) {
      short_mix[i] = float4(bfloat4(sx));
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
    if (Shortcut) shortcut[m * 768 + d] = float4(bfloat4(short_mix[i] * short_r * float4(short_norm[d])));
    // frag_off preserves the low two column bits, so a quartet is contiguous.
    if (frag) frag[frag_off(m, d * 4, 3072) / 4] = MX ? nc_quant_quartet<4, 8>(y) : y;
  }
}

kernel void nc_wide_read_rmsnorm(device bfloat4* streams [[buffer(0)]],
                                 device const float* logits [[buffer(1)]],
                                 device const bfloat4* norm [[buffer(2)]],
                                 device float4* out [[buffer(3)]],
                                 uint m [[threadgroup_position_in_grid]],
                                 ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  nc_read_norm<false>(streams, logits, norm, out, nullptr, m, tid, sums);
}

kernel void nc_wide_read_rmsnorm_frag(device bfloat4* streams [[buffer(0)]],
                                      device const float* logits [[buffer(1)]],
                                      device const bfloat4* norm [[buffer(2)]],
                                      device float4* out [[buffer(3)]],
                                      device bfloat4* frag [[buffer(4)]],
                                      uint m [[threadgroup_position_in_grid]],
                                      ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  nc_read_norm<false>(streams, logits, norm, out, frag, m, tid, sums);
}

kernel void nc_wide_read_rmsnorm_mxfp8(device bfloat4* streams [[buffer(0)]],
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

// Attention and the MoE shortcut both read the same committed BF16 streams.
kernel void nc_wide_write_read_moe(device bfloat4* streams [[buffer(0)]],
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

kernel void nc_wide_write_read_rmsnorm(device bfloat4* streams [[buffer(0)]],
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

kernel void nc_wide_write_read_rmsnorm_mxfp8(device bfloat4* streams [[buffer(0)]],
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

kernel void nc_wide_write_read_rmsnorm_frag(device bfloat4* streams [[buffer(0)]],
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

// 448 = 1.75 * 2^8. Compare the significand directly to avoid log2
// rounding a value just above an exact block boundary down to that boundary.
static inline float nc_scale(float amax) {
  if (amax == 0.0f) return 1.0f;
  const uint bits = as_type<uint>(amax);
  const int e = int(bits >> 23) - 127 - 8 + int((bits & 0x7fffffu) > 0x600000u);
  return as_type<float>(uint(clamp(e, -24, 15) + 127) << 23);
}

// Round the significand in units of its FP8 ULP. The subnormal bin and
// first normal bin share a 2^-9 step. A rounded 16 carries into the exponent.
static inline uchar nc_e4m3(float x, thread float& rounded) {
  const float a = min(abs(x), 448.0f);
  const int bin = max(int(as_type<uint>(a) >> 23) - 127 + 6, 0);
  const float step = as_type<float>(uint(127 - 9 + bin) << 23);
  const float inv_step = as_type<float>(uint(127 + 9 - bin) << 23);
  const float units = rint(a * inv_step);
  rounded = copysign(units * step, x);
  return uchar((bin * 8 + int(units)) | int((as_type<uint>(x) >> 24) & 128u));
}

static inline bfloat nc_quant_scaled(float v, float scale, thread uchar& code) {
  const float inv_scale = as_type<float>((254u << 23) - as_type<uint>(scale));
  float rounded;
  code = nc_e4m3(v * inv_scale, rounded);
  return bfloat(rounded * scale);
}

static inline bfloat nc_quant_value(float v, thread float& scale, thread uchar& code) {
  scale = nc_scale(simd_max(abs(v)));
  return nc_quant_scaled(v, scale, code);
}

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
template<bool Expert>
static inline void nc_relu_quant(device const float* x, device bfloat* frag, uint K, uint2 p) {
  const float t = 16.0f * tanh(x[p.y * K + p.x] / 16.0f);
  // Only the expert path rounds the clamp before squaring.
  const float h = max(0.0f, Expert ? float(bfloat(t)) : t);
  const float v = float(bfloat(h * h));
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
  nc_relu_quant<false>(x, frag, K, uint2(p.x * 128 + sg * 32 + lane, p.y));
}

kernel void nc_expert_relu_mxfp8_frag(device const float* x [[buffer(0)]],
                                      device bfloat* frag [[buffer(1)]],
                                      constant uint& K [[buffer(2)]],
                                      uint2 p [[threadgroup_position_in_grid]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
  nc_relu_quant<true>(x, frag, K, uint2(p.x * 128 + sg * 32 + lane, p.y));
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

// GDP's 24 decay and 72 beta columns form two 48-column tiles. Read
// the existing BF16 frag (x is already BF16-rounded) twice instead of
// reading FP32 x four times. Each SIMD group computes 16x24. Alternating
// 80x36 panels need only one barrier per K step, plus the final store.
kernel void nc_raw_gdp_pf(device const uint4* frag [[buffer(0)]],
                          device const bfloat4* decay [[buffer(1)]],
                          device const bfloat4* beta [[buffer(2)]],
                          device float4* yd [[buffer(3)]],
                          device float4* yb [[buffer(4)]],
                          constant uint& M [[buffer(5)]],
                          uint2 p [[threadgroup_position_in_grid]],
                          ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort t [[thread_index_in_threadgroup]]) {
  threadgroup float4 panels[2][80 * 9];
  const uint row = p.y * 32, col = p.x * 48;
  const uint2 pair = nc_frag_pair(t % 64);
  const uint r = (t / 64) * 16 + pair.y;
  const uint n = t / 8, k4 = t % 8;
  simdgroup_float8x8 acc[2][3];
  #pragma unroll
  for (uint i = 0; i < 2; ++i) {
    #pragma unroll
    for (uint j = 0; j < 3; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  for (uint k = 0; k < 96; ++k) {
    threadgroup float4* panel = panels[k & 1];
    const uint off = ((2 * p.y + t / 64) * 96 + k) * 64 + t % 64;
    const uint4 word = row + r + 8 < M ? frag[off] :
        uint4(row + r < M ? ((device const uint2*)frag)[2 * off] : uint2(0), uint2(0));
    panel[r * 9 + pair.x / 4] = float4(as_type<bfloat4>(word.xy));
    panel[(r + 8) * 9 + pair.x / 4] = float4(as_type<bfloat4>(word.zw));
    #pragma unroll
    for (uint j = 0; j < 48; j += 16) {
      const uint c = col + n + j;
      const uint u = k * 8 + k4;
      panel[(32 + n + j) * 9 + k4] =
          float4(c < 24 ? decay[c * 768 + u] : beta[(c - 24) * 768 + u]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint q = 0; q < 8; q += 2) {
      simdgroup_float8x8 a, b;
      simdgroup_load(a, (threadgroup float*)(panel + (sg / 2 * 16) * 9 + q), 36);
      simdgroup_load(b, (threadgroup float*)(panel + (sg / 2 * 16 + 8) * 9 + q), 36);
      #pragma unroll
      for (uint j = 0; j < 3; ++j) {
        simdgroup_float8x8 w;
        const uint c = 32 + sg % 2 * 24 + j * 8;
        simdgroup_load(w, (threadgroup float*)(panel + c * 9 + q), 36, ulong2(0), true);
        simdgroup_multiply_accumulate(acc[0][j], a, w, acc[0][j]);
        simdgroup_multiply_accumulate(acc[1][j], b, w, acc[1][j]);
      }
    }
  }
  // K ends in panel 1. Panel 0 is free after the last loop barrier.
  #pragma unroll
  for (uint i = 0; i < 2; ++i) {
    #pragma unroll
    for (uint j = 0; j < 3; ++j) {
      const uint m = sg / 2 * 16 + i * 8, c = sg % 2 * 6 + j * 2;
      simdgroup_store(acc[i][j], (threadgroup float*)&panels[0][m * 12 + c], 48);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (uint i = t; i < 32 * 12; i += 128) {
    const uint m = row + i / 12, c = col / 4 + i % 12;
    if (m < M) {
      const float4 y = float4(bfloat4(panels[0][i]));
      if (c < 6) yd[m * 6 + c] = y;
      else yb[m * 18 + c - 6] = y;
    }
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

// Each SIMD group quantizes four complete MX blocks. Pad by a quartet
// to stagger banks on the transposed reads. All threads reach the barrier.
template<bool Relu>
static inline void nc_quant_frag_pf(device const float* x, device bfloat* frag,
                                    constant NcFragArgs& a, uint2 p, ushort t,
                                    threadgroup bfloat4* tile) {
  const uint base = p.y * 16, col = p.x * 32;
  #pragma unroll
  for (uint r = t / 32; r < 16; r += 4) {
    if (base + r < a.rows) {
      const uint lane = t & 31;
      const float u = x[(base + r) * a.K + col + lane];
      float v = u;
      if (Relu) {
        v = 0.0f;
        if (u > 0.0f) {
          const float h = 16.0f * tanh(u * 0.0625f);
          v = float(bfloat(h * h));
        }
      }
      float scale;
      uchar code;
      ((threadgroup bfloat*)tile)[r * 36 + lane] = nc_quant_value(v, scale, code);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t >= 64) return;
  const uint2 q = nc_frag_pair(t);
  const uint row = base + q.y;
  if (row >= a.rows) return;
  threadgroup bfloat4* src = tile + q.y * 9 + q.x / 4;
  const bfloat4 hi = row + 8 < a.rows ? src[8 * 9] : bfloat4(bfloat(0.0f));
  nc_store_pair(frag + frag_off(base, col, a.K) + t * 8, row, a.rows, src[0], hi);
}

kernel void nc_relu2_mxfp8_frag_pf(device const float* x [[buffer(0)]],
                                   device bfloat* frag [[buffer(1)]],
                                   constant NcFragArgs& a [[buffer(2)]],
                                   uint2 p [[threadgroup_position_in_grid]],
                                   ushort t [[thread_index_in_threadgroup]]) {
  threadgroup bfloat4 tile[16 * 9];
  nc_quant_frag_pf<true>(x, frag, a, p, t, tile);
}

// Each lane owns one contiguous output word. In nc_frag_pair, bits
// 0, 1 and 4 of t select the eight quartets of a single MX block.
static inline bfloat4 nc_expert_quartet(float4 u) {
  bfloat4 v = bfloat4(bfloat(0.0f));
  #pragma unroll
  for (uint i = 0; i < 4; ++i) {
    if (u[i] > 0.0f) {
      const float h = float(bfloat(16.0f * tanh(u[i] * 0.0625f)));
      v[i] = bfloat(h * h);
    }
  }
  return nc_quant_quartet<1, 2>(v);
}

kernel void nc_expert_relu_mxfp8_frag_pf(device const float4* x [[buffer(0)]],
                                         device bfloat* frag [[buffer(1)]],
                                         constant NcFragArgs& a [[buffer(2)]],
                                         uint2 p [[threadgroup_position_in_grid]],
                                         ushort t [[thread_index_in_threadgroup]]) {
  const uint2 q = nc_frag_pair(t);
  const uint row = p.y * 16 + q.y;
  const uint i = (row * a.K + p.x * 32 + q.x) / 4;
  // Keep all shuffle partners active for the partial last fragment.
  const float4 lo = row < a.rows ? x[i] : float4(0);
  const float4 hi = row + 8 < a.rows ? x[i + 2 * a.K] : float4(0);
  const bfloat4 y0 = nc_expert_quartet(lo);
  const bfloat4 y1 = nc_expert_quartet(hi);
  if (row < a.rows)
    nc_store_pair(frag + frag_off(p.y * 16, p.x * 32, a.K) + t * 8, row, a.rows, y0, y1);
}

kernel void nc_mxfp8_quant_act_pf(device const float* x [[buffer(0)]],
                                  device bfloat* frag [[buffer(1)]],
                                  constant NcFragArgs& a [[buffer(2)]],
                                  uint2 p [[threadgroup_position_in_grid]],
                                  ushort t [[thread_index_in_threadgroup]]) {
  threadgroup bfloat4 tile[16 * 9];
  nc_quant_frag_pf<false>(x, frag, a, p, t, tile);
}

// One SIMD group per expert. Each half loads a different 768-column
// partition, two adjacent quartets per lane. Restore the original lane
// order before simd_sum, then join the four partitions in increasing K.
kernel void nc_moe_router_scores(device const float4* shortcut [[buffer(0)]],
                                 device const uint4* gate [[buffer(1)]],
                                 device float* logits [[buffer(2)]],
                                 uint2 p [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
  float logit = 0;
#pragma clang loop unroll(full)
  for (uint pair = 0; pair < 2; ++pair) {
    const uint base = (pair * 2 + lane / 16) * 96 + (lane & 15);
    float4 lo = 0.0f, hi = 0.0f;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 6; ++i) {
      const uint k = base + i * 16;
      const uint4 w = gate[p.x * 384 + k];
      const uint x = p.y * 768 + k * 2;
      lo = fma(shortcut[x], float4(as_type<bfloat4>(w.xy)), lo);
      hi = fma(shortcut[x + 1], float4(as_type<bfloat4>(w.zw)), hi);
    }
    const float a = (lo.x + lo.y) + (lo.z + lo.w);
    const float b = (hi.x + hi.y) + (hi.z + hi.w);
    for (ushort part = 0; part < 2; ++part) {
      const ushort src = lane / 2 + part * 16;
      const float even = simd_shuffle(a, src);
      const float odd = simd_shuffle(b, src);
      logit += simd_sum((lane & 1) ? odd : even);
    }
  }
  if (!lane) logits[p.y * 512 + p.x] = logit;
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
    const uint id = best > -INFINITY ? ctz(hits) * 32 + lane : lane;
    const uint pick = simd_min(best == high ? id : 512u);
    if (lane == j) expert = high > -INFINITY ? pick : 512u;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i)
      if (pick == i * 32 + lane) score[i] = -INFINITY;
  }
  const float selected = expert < 512 ? sigm(logits[expert]) : 0.0f;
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
  const uint count = popcount(mask), tiles = (count + 3) / 4;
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
    if (a.M > 4) {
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
