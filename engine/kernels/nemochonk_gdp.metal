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

constant uint NC_C4 = NC_CHANNELS / 4;

kernel void nc_gdp_conv_silu_pf(device const float4* raw [[buffer(0)]],
                                device const bfloat4* conv [[buffer(1)]],
                                device float4* ring [[buffer(2)]],
                                device float4* mixed [[buffer(3)]],
                                constant NcGdpArgs& a [[buffer(4)]],
                                uint2 p [[thread_position_in_grid]]) {
  const uint c = p.x, base = p.y * NC_CONV_TILE;
  const uint stop = min(base + uint(NC_CONV_TILE), a.M);
  device float4* history = ring + size_t(a.slot) * 3 * NC_C4 + c;
  // Only tile zero accesses the ring. Other tiles can run in any order
  // because the three preceding tokens are in the immutable projection.
  float4 x0, x1, x2;
  if (base == 0) {
    x0 = history[(a.pos % 3) * NC_C4];
    x1 = history[((a.pos + 1) % 3) * NC_C4];
    x2 = history[((a.pos + 2) % 3) * NC_C4];
  } else {
    x0 = float4(bfloat4(raw[(base - 3) * NC_C4 + c]));
    x1 = float4(bfloat4(raw[(base - 2) * NC_C4 + c]));
    x2 = float4(bfloat4(raw[(base - 1) * NC_C4 + c]));
  }
  // Packed weights are [channel, tap]. Broadcast each tap across time.
  const float4x4 w = transpose(float4x4(float4(conv[4*c]), float4(conv[4*c+1]),
                                       float4(conv[4*c+2]), float4(conv[4*c+3])));
  for (uint t = base; t < stop; ++t) {
    const uint i = t * NC_C4 + c;
    const float4 x3 = float4(bfloat4(raw[i]));
    const float4 y = fma(x3, w[3], fma(x2, w[2], fma(x1, w[1], x0 * w[0])));
    mixed[i] = float4(bfloat4(float4(silu(y.x), silu(y.y), silu(y.z), silu(y.w))));
    x0 = x1;
    x1 = x2;
    x2 = x3;
  }
  // M > MAXM >= 3. Tile zero can publish the entire next history
  // directly from the projection without waiting for the last tile.
  if (base == 0) {
    const uint end = a.pos + a.M;
    for (uint j = 0; j < 3; ++j)
      history[((end + j) % 3) * NC_C4] = float4(bfloat4(raw[(a.M - 3 + j) * NC_C4 + c]));
  }
}

// log(1+u) with correction for the rounding of 1+u in the negative tail.
static inline float nc_softplus(float x) {
  const float u = exp(-abs(x)), v = 1.0f + u;
  return max(x, 0.0f) + (v == 1.0f ? u : log(v) * (u / (v - 1.0f)));
}

// Each SIMD group covers one complete 128-channel Q, K or V block.
// The last M groups compute independent gates, one lane per head.
kernel void nc_gdp_conv_silu_gates(device const float4* raw [[buffer(0)]],
                                   device const bfloat4* conv [[buffer(1)]],
                                   device float4* ring [[buffer(2)]],
                                   device float4* mixed [[buffer(3)]],
                                   device const float* decay [[buffer(4)]],
                                   device const float* beta_logits [[buffer(5)]],
                                   device const float* a_log [[buffer(6)]],
                                   device const float* dt_bias [[buffer(7)]],
                                   device float* g [[buffer(8)]],
                                   device float* beta [[buffer(9)]],
                                   constant NcGdpArgs& a [[buffer(10)]],
                                   uint block [[threadgroup_position_in_grid]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
  if (block >= NC_C4 / 32) {
    if (lane < 24) {
      const uint i = (block - NC_C4 / 32) * 24 + lane;
      g[i] = -exp(a_log[lane]) * nc_softplus(decay[i] + dt_bias[lane]);
      for (uint j = 0; j < 3; ++j)
        beta[i * 3 + j] = sigm(beta_logits[i * 3 + j]);
    }
    return;
  }
  const uint c = block * 32 + lane;
  device float4* history = ring + size_t(a.slot) * 3 * NC_C4 + c;
  float4 x0 = history[(a.pos % 3) * NC_C4];
  float4 x1 = history[((a.pos + 1) % 3) * NC_C4];
  float4 x2 = history[((a.pos + 2) % 3) * NC_C4];
  const float4x4 w = transpose(float4x4(float4(conv[4*c]), float4(conv[4*c+1]),
                                       float4(conv[4*c+2]), float4(conv[4*c+3])));
  for (uint t = 0; t < a.M; ++t) {
    const uint i = t * NC_C4 + c;
    const float4 x3 = float4(bfloat4(raw[i]));
    const float4 y = fma(x3, w[3], fma(x2, w[2], fma(x1, w[1], x0 * w[0])));
    float4 x = float4(bfloat4(float4(silu(y.x), silu(y.y), silu(y.z), silu(y.w))));
    if (block < NC_VBASE / 128) {
      const float inv = rsqrt(simd_sum(dot(x, x)) + 1e-6f);
      x = float4(bfloat4(x * inv));
    }
    mixed[i] = x;
    x0 = x1;
    x1 = x2;
    x2 = x3;
  }
  const uint end = a.pos + a.M;
  history = ring + size_t(a.dst) * 3 * NC_C4 + c;
  history[(end % 3) * NC_C4] = x0;
  history[((end + 1) % 3) * NC_C4] = x1;
  history[((end + 2) % 3) * NC_C4] = x2;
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

// One group per head. Each SIMD group owns two value rows separated
// by 32, preserving the lane pairs of ogate_norm. Publish all tokens
// together so verification needs only one barrier for the entire chunk.
kernel void nc_gdp_decode_step_ogate(device const float* mixed [[buffer(0)]],
                                     device const float* g [[buffer(1)]],
                                     device const float* beta [[buffer(2)]],
                                     device float* state [[buffer(3)]],
                                     device const float* gate [[buffer(4)]],
                                     device const bfloat* norm [[buffer(5)]],
                                     device float* out [[buffer(6)]],
                                     constant NcGdpArgs& a [[buffer(7)]],
                                     uint h [[threadgroup_position_in_grid]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float readout[NC_GDP_MAXM][64];
  device float4* rows = (device float4*)state + (h * 64 + sg) * 32 + lane;
  float4 s0 = rows[a.slot * 24 * 64 * 32];
  float4 s1 = rows[a.slot * 24 * 64 * 32 + 32 * 32];
  for (uint t = 0; t < a.M; ++t) {
    const uint i = t * 24 + h;
    device const float* x = mixed + t * NC_CHANNELS;
    const float scale = exp(g[i]);
    s0 *= scale;
    s1 *= scale;
    for (uint j = 0; j < 3; ++j) {
      const uint k = h * 3 + j;
      const float4 key = ((device const float4*)(x + 3072 + k * 128))[lane];
      const float gain = beta[i * 3 + j];
      device const float* v = x + NC_VBASE + k * 64 + sg;
      nc_delta(s0, key, v[0], gain);
      nc_delta(s1, key, v[32], gain);
    }
    const float4 q = ((device const float4*)(x + h * 128))[lane];
    const float y0 = simd_sum(dot(s0, q)) * 0.08838834764831845f;
    const float y1 = simd_sum(dot(s1, q)) * 0.08838834764831845f;
    if (!lane) {
      readout[t][sg] = y0;
      readout[t][sg + 32] = y1;
    }
  }
  rows[a.dst * 24 * 64 * 32] = s0;
  rows[a.dst * 24 * 64 * 32 + 32 * 32] = s1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < a.M) {
    const uint d = h * 64 + lane, i = sg * 1536 + d;
    const float x = float(bfloat(readout[sg][lane])) * silu(gate[i]);
    const float y = float(bfloat(readout[sg][lane + 32])) * silu(gate[i + 32]);
    const float r = rsqrt(simd_sum(fma(x, x, y * y)) / 64.0f + 1e-5f);
    out[i] = float(bfloat(x * r * float(norm[d])));
    out[i + 32] = float(bfloat(y * r * float(norm[d + 32])));
  }
}

// Each SG updates two adjacent value rows in registers. Both use the
// same gates and FP32 K/Q tile, with independent reductions in row order.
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
  const uint h = p.x, v = p.y * 8 + sg * 2;
  const uint i4 = (h * 64 + v) * 32 + lane;
  device float4* rows = (device float4*)state + i4;
  float4 s0 = rows[a.slot * 24 * 64 * 32];
  float4 s1 = rows[a.slot * 24 * 64 * 32 + 32];
  const uint offset = sg == 3 ? h * 128 : 3072 + (h * 3 + sg) * 128;
  for (uint base = 0; base < a.M; base += 8) {
    const uint n = min(8u, a.M - base);
    for (uint r = 0; r < n; ++r) {
      device const float* x = mixed + (base + r) * NC_CHANNELS;
      vectors[r][sg][lane] = ((device const float4*)(x + offset))[lane];
    }
    float2 value = float2(0);
    float b = 0, decay = 0;
    if (lane < n * 3) {
      const uint t = base + lane / 3, j = lane % 3;
      value = ((device const float2*)(mixed + t * NC_CHANNELS + NC_VBASE + (h * 3 + j) * 64))[v / 2];
      b = beta[(t * 24 + h) * 3 + j];
    }
    if (lane < n) decay = exp(g[(base + lane) * 24 + h]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < n; ++r) {
      const float scale = simd_shuffle(decay, ushort(r));
      s0 *= scale;
      s1 *= scale;
      for (uint j = 0; j < 3; ++j) {
        const ushort src = ushort(3 * r + j);
        const float4 key = vectors[r][j][lane];
        const float2 val = simd_shuffle(value, src);
        const float gain = simd_shuffle(b, src);
        nc_delta(s0, key, val.x, gain);
        nc_delta(s1, key, val.y, gain);
      }
      const float4 q = vectors[r][3][lane];
      device float* y = out + ((base + r) * 24 + h) * 64 + v;
      nc_readout(s0, q, y, lane);
      nc_readout(s1, q, y + 1, lane);
    }
    // No SG may start loading the next tile while peers still consume Q.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  rows[a.dst * 24 * 64 * 32] = s0;
  rows[a.dst * 24 * 64 * 32 + 32] = s1;
}

// Long prefill only. Keep the original single-bank path for short final chunks.
kernel void nc_gdp_prefill_chunk_db(device const float* mixed [[buffer(0)]],
                                    device const float* g [[buffer(1)]],
                                    device const float* beta [[buffer(2)]],
                                    device float* state [[buffer(3)]],
                                    device float* out [[buffer(4)]],
                                    constant NcGdpArgs& a [[buffer(5)]],
                                    uint2 p [[threadgroup_position_in_grid]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
  // prep_gates already rounded K/Q to BF16. Two alternating banks fit
  // in the original 16 KiB. All arithmetic and recurrent state stay FP32.
  threadgroup bfloat4 vectors[2][8][4][32];  // K0, K1, K2, Q
  const uint h = p.x, v = p.y * 4 + sg;
  device float4* row = (device float4*)state + ((size_t(a.slot) * 24 + h) * 64 + v) * 32;
  float4 s = row[lane];
  const uint offset = sg == 3 ? h * 128 : 3072 + (h * 3 + sg) * 128;
  for (uint base = 0; base < a.M; base += 8) {
    const uint bank = (base / 8) & 1, n = min(8u, a.M - base);
    for (uint r = 0; r < n; ++r) {
      device const float* x = mixed + (base + r) * NC_CHANNELS;
      vectors[bank][r][sg][lane] = bfloat4(((device const float4*)(x + offset))[lane]);
    }
    float value = 0, b = 0, decay = 0;
    if (lane < n * 3) {
      const uint t = base + lane / 3, j = lane % 3;
      value = mixed[t * NC_CHANNELS + NC_VBASE + (h * 3 + j) * 64 + v];
      b = beta[(t * 24 + h) * 3 + j];
    }
    if (lane < n) decay = exp(g[(base + lane) * 24 + h]);
    // Publishes this bank and retires all reads of the other bank.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < n; ++r) {
      const float4 k0 = float4(vectors[bank][r][0][lane]);
      const float4 k1 = float4(vectors[bank][r][1][lane]);
      const float4 k2 = float4(vectors[bank][r][2][lane]);
      const float4 q = float4(vectors[bank][r][3][lane]);
      const ushort src = ushort(3 * r);
      s *= simd_shuffle(decay, ushort(r));
      nc_delta(s, k0, simd_shuffle(value, src), simd_shuffle(b, src));
      nc_delta(s, k1, simd_shuffle(value, ushort(src+1)), simd_shuffle(b, ushort(src+1)));
      nc_delta(s, k2, simd_shuffle(value, ushort(src+2)), simd_shuffle(b, ushort(src+2)));
      nc_readout(s, q, out + ((base + r) * 24 + h) * 64 + v, lane);
    }
  }
  row[lane] = s;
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
