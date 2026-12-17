// Dispatch dimensions and scratch layouts live in kernel_args.h.
#include <metal_stdlib>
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

static inline bfloat4 nc_quant_quartet(bfloat4 y);

template<bool MX>
static inline void nc_read_norm(device const bfloat4* streams, device const float* logits,
                                device const bfloat4* norm, device float4* out, device bfloat4* frag,
                                uint m, ushort tid, threadgroup float* sums) {
  float coeff[3];
  float4 mix[3];
  for (uint s = 0; s < 3; ++s) coeff[s] = float(bfloat(sigm(logits[s])));
  const uint base = tid / 4 + (tid & 3) * 64;
  float ss = 0;
  for (uint i = 0; i < 3; ++i) {
    const uint d = base + i * 256;
    float4 x = 0.0f;
    for (uint s = 0; s < 3; ++s)
      x = fma(float4(coeff[s]), float4(streams[(3 * m + s) * 768 + d]), x);
    mix[i] = float4(bfloat4(x));
    const float4 v = transpose_lane4(mix[i], tid);
    for (uint j = 0; j < 4; ++j) ss = fma(v[j], v[j], ss);
  }
  const float r = rsqrt(tg_sum(ss, sums, tid, 256) / 3072.0f + 1e-5f);
  for (uint i = 0; i < 3; ++i) {
    const uint d = base + i * 256;
    const bfloat4 y = bfloat4(mix[i] * r * float4(norm[d]));
    if (out) out[m * 768 + d] = float4(y);
    // frag_off preserves the low two column bits, so a quartet is contiguous.
    if (frag) frag[frag_off(m, d * 4, 3072) / 4] = MX ? nc_quant_quartet(y) : y;
  }
}

kernel void nc_wide_read_rmsnorm(device const bfloat4* streams [[buffer(0)]],
                                 device const float* logits [[buffer(1)]],
                                 device const bfloat4* norm [[buffer(2)]],
                                 device float4* out [[buffer(3)]],
                                 uint m [[threadgroup_position_in_grid]],
                                 ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  nc_read_norm<false>(streams, logits, norm, out, nullptr, m, tid, sums);
}

kernel void nc_wide_read_rmsnorm_frag(device const bfloat4* streams [[buffer(0)]],
                                      device const float* logits [[buffer(1)]],
                                      device const bfloat4* norm [[buffer(2)]],
                                      device float4* out [[buffer(3)]],
                                      device bfloat4* frag [[buffer(4)]],
                                      uint m [[threadgroup_position_in_grid]],
                                      ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  nc_read_norm<false>(streams, logits, norm, out, frag, m, tid, sums);
}

kernel void nc_wide_read_rmsnorm_mxfp8(device const bfloat4* streams [[buffer(0)]],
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

static inline void nc_write_update(device bfloat4* streams, float4 u, device const float* write_logit,
                                   device const float* retention, uint2 p) {
  for (uint s = 0; s < 3; ++s) {
    const uint i = (3 * p.y + s) * 768 + p.x;
    const float keep = 1.0f - 0.1f * sigm(-retention[s]);
    streams[i] = bfloat4(fma(u, float4(2.0f * sigm(write_logit[s])), float4(streams[i]) * keep));
  }
}

kernel void nc_wide_write(device bfloat4* streams [[buffer(0)]],
                          device const float4* update [[buffer(1)]],
                          device const float* write_logit [[buffer(2)]],
                          device const float* retention [[buffer(3)]],
                          uint2 p [[thread_position_in_grid]]) {
  nc_write_update(streams, update[p.y * 768 + p.x], write_logit, retention, p);
}

kernel void nc_wide_write_add(device bfloat4* streams [[buffer(0)]],
                              device const float4* routed [[buffer(1)]],
                              device const float4* shared [[buffer(2)]],
                              device const float* write_logit [[buffer(3)]],
                              device const float* retention [[buffer(4)]],
                              uint2 p [[thread_position_in_grid]]) {
  const uint i = p.y * 768 + p.x;
  nc_write_update(streams, routed[i] + shared[i], write_logit, retention, p);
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

// The eight lanes with matching low two bits own one 32-column MX block.
// Reduce only those lanes, after the same BF16 rounding as the plain read.
static inline bfloat4 nc_quant_quartet(bfloat4 y) {
  const float4 a = abs(float4(y));
  float peak = max(max(a.x, a.y), max(a.z, a.w));
  peak = max(peak, simd_shuffle_xor(peak, 4));
  peak = max(peak, simd_shuffle_xor(peak, 8));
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

// Narrow prefill projections (GDP decay/beta and index weights). Reuse
// each activation across four outputs. Keep the original six FMAs per
// lane, horizontal sum, simd_sum and ordered four-way reduction intact.
kernel void nc_raw_pf(device const float4* x [[buffer(0)]], device const bfloat4* w [[buffer(1)]],
                      device float4* y [[buffer(2)]], constant uint& M [[buffer(3)]],
                      uint2 p [[threadgroup_position_in_grid]], uint2 size [[threadgroups_per_grid]],
                      ushort t [[thread_index_in_threadgroup]]) {
  threadgroup float4 partial[4][4];
  const uint base = p.y * 4;
  float4 acc[4][4] = {};
  for (uint i = t; i < 768; i += 128) {
    float4 weight[4];
    #pragma unroll
    for (uint c = 0; c < 4; ++c)
      weight[c] = float4(w[(p.x * 4 + c) * 768 + i]);
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
      const float4 v = x[min(base + r, M - 1u) * 768 + i];
      #pragma unroll
      for (uint c = 0; c < 4; ++c)
        acc[r][c] = fma(v, weight[c], acc[r][c]);
    }
  }
  #pragma unroll
  for (uint r = 0; r < 4; ++r) {
    float4 sums;
    #pragma unroll
    for (uint c = 0; c < 4; ++c) {
      const float4 a = acc[r][c];
      sums[c] = simd_sum((a.x + a.y) + (a.z + a.w));
    }
    if ((t & 31) == 0) partial[t / 32][r] = sums;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 4 && base + t < M) {
    float4 s = float4(0.0f);
    for (uint sg = 0; sg < 4; ++sg) s += partial[sg][t];
    y[(base + t) * size.x + p.x] = float4(bfloat4(s));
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
template<bool Relu, bool Expert>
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
          const float h0 = 16.0f * tanh(u * 0.0625f);
          const float h = Expert ? float(bfloat(h0)) : h0;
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
  nc_quant_frag_pf<true, false>(x, frag, a, p, t, tile);
}

kernel void nc_expert_relu_mxfp8_frag_pf(device const float* x [[buffer(0)]],
                                         device bfloat* frag [[buffer(1)]],
                                         constant NcFragArgs& a [[buffer(2)]],
                                         uint2 p [[threadgroup_position_in_grid]],
                                         ushort t [[thread_index_in_threadgroup]]) {
  threadgroup bfloat4 tile[16 * 9];
  nc_quant_frag_pf<true, true>(x, frag, a, p, t, tile);
}

kernel void nc_mxfp8_quant_act_pf(device const float* x [[buffer(0)]],
                                  device bfloat* frag [[buffer(1)]],
                                  constant NcFragArgs& a [[buffer(2)]],
                                  uint2 p [[threadgroup_position_in_grid]],
                                  ushort t [[thread_index_in_threadgroup]]) {
  threadgroup bfloat4 tile[16 * 9];
  nc_quant_frag_pf<false, false>(x, frag, a, p, t, tile);
}

// Four fixed 768-column partitions. A separate dispatch joins them in
// increasing K order, independent of expert popularity and batch size.
kernel void nc_moe_router_partials(device const float* shortcut [[buffer(0)]],
                                   device const bfloat* gate [[buffer(1)]],
                                   device float* partials [[buffer(2)]],
                                   uint3 p [[threadgroup_position_in_grid]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
  device const float4* xv = (device const float4*)(shortcut + p.z * 3072u + p.y * 768u);
  device const bfloat4* wv = (device const bfloat4*)(gate + p.x * 3072u + p.y * 768u);
  float4 acc = 0.0f;
  for (uint k = lane; k < 192u; k += 32u) acc = fma(xv[k], float4(wv[k]), acc);
  float sum = simd_sum((acc.x + acc.y) + (acc.z + acc.w));
  if (!lane) partials[(p.z * 512 + p.x) * 4 + p.y] = sum;
}

kernel void nc_moe_router_top10(device const float* partials [[buffer(0)]],
                                device const float* bias [[buffer(1)]],
                                device uint* ids [[buffer(2)]],
                                device float* weights [[buffer(3)]],
                                constant uint& logits [[buffer(4)]],
                                uint m [[threadgroup_position_in_grid]],
                                ushort e [[thread_index_in_threadgroup]]) {
  threadgroup float best[16], selected[10];
  threadgroup uint index[16], winner[10];
  float logit = 0;
  if (logits) logit = partials[m * 512 + e];
  else {
    for (uint k = 0; k < 4; ++k) logit += partials[(m * 512 + e) * 4 + k];
  }
  const float sigma = sigm(logit);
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

kernel void nc_moe_combine_rmsnorm(device const float* experts [[buffer(0)]],
                                   device const uint* cidx [[buffer(1)]],
                                   device const float* weights [[buffer(2)]],
                                   device const bfloat* norm [[buffer(3)]],
                                   device bfloat* frag [[buffer(4)]],
                                   constant uint& packed [[buffer(5)]],
                                   uint m [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  float x[3] = {0, 0, 0};
  for (uint j = 10 * m; j < 10 * m + 10; ++j)
    for (uint i = 0; i < 3; ++i)
      x[i] = fma(weights[j], experts[cidx[j] * 768 + tid + i * 256], x[i]);
  float ss = 0;
  for (uint i = 0; i < 3; ++i) ss = fma(x[i], x[i], ss);
  const float r = rsqrt(tg_sum(ss, sums, tid, 256) / 768.0f + 1e-5f);
  for (uint i = 0; i < 3; ++i) {
    const uint d = tid + i * 256;
    const bfloat v = bfloat(x[i] * r * float(norm[d]));
    if (packed) frag[frag_off(m, d, 768)] = v;
    else ((device float*)frag)[m * 768 + d] = float(v);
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
