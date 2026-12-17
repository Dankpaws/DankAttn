// One dispatch per contiguous range in a slot. See kernel_args.h for grids.
#include <metal_stdlib>
using namespace metal;
#include "common.metal"
#include "../nemochonk/kernel_args.h"

constant uint NC_CHANNELS = 16896;
constant uint NC_VBASE = 3072 + 9216;

// One owner per channel. Keep history chronological in registers and
// rotate only at dispatch boundaries, even for one- and two-token calls.
kernel void nc_gdp_conv_silu(device const float* raw [[buffer(0)]],
                             device const bfloat* conv [[buffer(1)]],
                             device float* ring [[buffer(2)]],
                             device float* mixed [[buffer(3)]],
                             constant NcGdpArgs& a [[buffer(4)]],
                             uint c [[thread_position_in_grid]]) {
  device float* history = ring + size_t(a.slot) * 3 * NC_CHANNELS + c;
  float x0 = history[(a.pos % 3) * NC_CHANNELS];
  float x1 = history[((a.pos + 1) % 3) * NC_CHANNELS];
  float x2 = history[((a.pos + 2) % 3) * NC_CHANNELS];
  const float4 w = float4(float(conv[4*c]), float(conv[4*c+1]),
                          float(conv[4*c+2]), float(conv[4*c+3]));
  for (uint t = 0; t < a.M; ++t) {
    const uint i = t * NC_CHANNELS + c;
    const float x3 = float(bfloat(raw[i]));
    const float y = fma(x3, w.w, fma(x2, w.z, fma(x1, w.y, x0 * w.x)));
    mixed[i] = float(bfloat(silu(y)));
    x0 = x1;
    x1 = x2;
    x2 = x3;
  }
  const uint end = a.pos + a.M;
  history = ring + size_t(a.dst) * 3 * NC_CHANNELS + c;
  history[(end % 3) * NC_CHANNELS] = x0;
  history[((end + 1) % 3) * NC_CHANNELS] = x1;
  history[((end + 2) % 3) * NC_CHANNELS] = x2;
}

// log(1+u) with correction for the rounding of 1+u in the negative tail.
static inline float nc_softplus(float x) {
  const float u = exp(-abs(x)), v = 1.0f + u;
  return max(x, 0.0f) + (v == 1.0f ? u : log(v) * (u / (v - 1.0f)));
}

kernel void nc_gdp_prep_gates(device float* mixed [[buffer(0)]],
                              device const float* decay [[buffer(1)]],
                              device const float* beta_logits [[buffer(2)]],
                              device const float* a_log [[buffer(3)]],
                              device const float* dt_bias [[buffer(4)]],
                              device float* g [[buffer(5)]],
                              device float* beta [[buffer(6)]],
                              constant NcGdpArgs& a [[buffer(7)]],
                              uint2 p [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
  const uint t = p.y, h = p.x, i = t * 24 + h;
  if (t >= a.M) return;
  if (lane == 0) {
    if (sg == 0) g[i] = -exp(a_log[h]) * nc_softplus(decay[i] + dt_bias[h]);
    else beta[i * 3 + sg - 1] = sigm(beta_logits[i * 3 + sg - 1]);
  }
  // SG 0 owns Q, SGs 1..3 own the three keys. V is already in place.
  const uint offset = sg == 0 ? h * 128 : 3072 + (h * 3 + sg - 1) * 128;
  device float4* row = (device float4*)(mixed + t * NC_CHANNELS + offset);
  const float4 x = row[lane];
  const float inv = rsqrt(simd_sum(dot(x, x)) + 1e-6f);
  row[lane] = float4(bfloat4(x * inv));
}

// One SG owns a complete value row, four consecutive key dimensions per
// lane. All three rank-one updates must see the preceding updated state.
static inline void nc_delta(thread float4& s, float4 key, float value, float beta) {
  const float error = beta * (value - simd_sum(dot(s, key)));
  s = fma(float4(error), key, s);
}

static inline void nc_readout(float4 s, float4 q, device float* out, ushort lane) {
  const float y = simd_sum(dot(s, q)) * 0.08838834764831845f;  // 1/sqrt(128)
  if (!lane) *out = y;
}

kernel void nc_gdp_decode_step(device const float* mixed [[buffer(0)]],
                               device const float* g [[buffer(1)]],
                               device const float* beta [[buffer(2)]],
                               device float* state [[buffer(3)]],
                               device float* out [[buffer(4)]],
                               constant NcGdpArgs& a [[buffer(5)]],
                               uint2 p [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
  const uint h = p.x, v = p.y * 4 + sg;
  const uint i4 = (h * 64 + v) * 32 + lane;
  device float4* rows = (device float4*)state + i4;
  float4 s = rows[a.slot * 24 * 64 * 32];
  for (uint t = 0; t < a.M; ++t) {
    const uint i = t * 24 + h;
    device const float* x = mixed + t * NC_CHANNELS;
    s *= exp(g[i]);
    for (uint j = 0; j < 3; ++j) {
      const uint k = h * 3 + j;
      const float4 key = ((device const float4*)(x + 3072 + k * 128))[lane];
      nc_delta(s, key, x[NC_VBASE + k * 64 + v], beta[i * 3 + j]);
    }
    nc_readout(s, ((device const float4*)(x + h * 128))[lane], out + i * 64 + v, lane);
  }
  rows[a.dst * 24 * 64 * 32] = s;
}

// Chunk-contiguous staging as in gdn_chunk, with 24 expanded steps per
// tile. Keep the small 4x128 state stripe in registers across all tiles.
// Direct FP32 updates avoid a BF16 projection of the recurrent state.
// Each SG loads one vector per token. Four SGs share the staged vectors,
// while lanes 0..23 of each SG prefetch that value row's scalar inputs.
kernel void nc_gdp_prefill_chunk(device const float* mixed [[buffer(0)]],
                                 device const float* g [[buffer(1)]],
                                 device const float* beta [[buffer(2)]],
                                 device float* state [[buffer(3)]],
                                 device float* out [[buffer(4)]],
                                 constant NcGdpArgs& a [[buffer(5)]],
                                 uint2 p [[threadgroup_position_in_grid]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 vectors[8][4][32];  // K0, K1, K2, Q
  const uint h = p.x, v = p.y * 4 + sg;
  const uint i4 = (h * 64 + v) * 32 + lane;
  device float4* rows = (device float4*)state + i4;
  float4 s = rows[a.slot * 24 * 64 * 32];
  const uint offset = sg == 3 ? h * 128 : 3072 + (h * 3 + sg) * 128;
  for (uint base = 0; base < a.M; base += 8) {
    const uint n = min(8u, a.M - base);
    for (uint r = 0; r < n; ++r) {
      device const float* x = mixed + (base + r) * NC_CHANNELS;
      vectors[r][sg][lane] = ((device const float4*)(x + offset))[lane];
    }
    float value = 0, b = 0, decay = 0;
    if (lane < n * 3) {
      const uint t = base + lane / 3, j = lane % 3;
      value = mixed[t * NC_CHANNELS + NC_VBASE + (h * 3 + j) * 64 + v];
      b = beta[(t * 24 + h) * 3 + j];
    }
    if (lane < n) decay = exp(g[(base + lane) * 24 + h]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < n; ++r) {
      s *= simd_shuffle(decay, ushort(r));
      for (uint j = 0; j < 3; ++j) {
        const ushort src = ushort(3 * r + j);
        nc_delta(s, vectors[r][j][lane], simd_shuffle(value, src), simd_shuffle(b, src));
      }
      nc_readout(s, vectors[r][3][lane], out + ((base + r) * 24 + h) * 64 + v, lane);
    }
    // No SG may start loading the next tile while peers still consume Q.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  rows[a.dst * 24 * 64 * 32] = s;
}

kernel void nc_gdp_ogate_norm(device const float* out [[buffer(0)]],
                              device const float* gate [[buffer(1)]],
                              device const bfloat* norm [[buffer(2)]],
                              device bfloat* frag [[buffer(3)]],
                              constant uint& packed [[buffer(4)]],
                              uint2 p [[threadgroup_position_in_grid]],
                              ushort lane [[thread_index_in_simdgroup]]) {
  const uint d = p.x * 64 + lane, i = p.y * 1536 + d;
  const float x = float(bfloat(out[i])) * silu(gate[i]);
  const float y = float(bfloat(out[i + 32])) * silu(gate[i + 32]);
  const float r = rsqrt(simd_sum(fma(x, x, y * y)) / 64.0f + 1e-5f);
  const bfloat a = bfloat(x * r * float(norm[d])), b = bfloat(y * r * float(norm[d + 32]));
  if (packed) {
    frag[frag_off(p.y, d, 1536)] = a;
    frag[frag_off(p.y, d + 32, 1536)] = b;
  } else {
    ((device float*)frag)[i] = float(a);
    ((device float*)frag)[i + 32] = float(b);
  }
}
