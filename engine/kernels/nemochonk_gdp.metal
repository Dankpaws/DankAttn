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

// Tile over time without re-reading the ring at tile boundaries.
template<bool Normalize, typename T, typename Raw>
static inline void nc_gdp_conv_tile(device const Raw* raw, device const bfloat4* conv,
                                    device float4* ring, device T* mixed,
                                    constant NcGdpArgs& a, uint2 p, ushort lane) {
  const uint base = p.y * NC_CONV_TILE;
  const uint c = p.x * 32 + lane;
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
    bfloat4 x = bfloat4(float4(silu(y.x), silu(y.y), silu(y.z), silu(y.w)));
    if (Normalize && p.x < NC_VBASE / 128) {
      const float4 z = float4(x);
      const float inv = rsqrt(simd_sum(dot(z, z)) + 1e-6f);
      x = bfloat4(z * inv);
    }
    mixed[i] = T(x);
    x0 = x1;
    x1 = x2;
    x2 = x3;
  }
  // Tile zero owns publication even when the source and destination alias.
  // Short calls retain any unconsumed history in the sliding window.
  if (base == 0) {
    const uint end = a.pos + a.M;
    history = ring + size_t(a.dst) * 3 * NC_C4 + c;
    if (stop == a.M) {
      history[(end % 3) * NC_C4] = x0;
      history[((end + 1) % 3) * NC_C4] = x1;
      history[((end + 2) % 3) * NC_C4] = x2;
    } else {
      for (uint j = 0; j < 3; ++j)
        history[((end + j) % 3) * NC_C4] = float4(bfloat4(raw[(a.M - 3 + j) * NC_C4 + c]));
    }
  }
}

// Large non-prefill batches still use separate FP32 gate preparation.
kernel void nc_gdp_conv_silu_pf(device const bfloat4* raw [[buffer(0)]],
                                device const bfloat4* conv [[buffer(1)]],
                                device float4* ring [[buffer(2)]],
                                device float4* mixed [[buffer(3)]],
                                constant NcGdpConvArgs& args [[buffer(4)]],
                                uint2 p [[threadgroup_position_in_grid]],
                                ushort lane [[thread_index_in_simdgroup]]) {
  constant NcGdpArgs& a = args.seq;
  if (args.raw_bf16) nc_gdp_conv_tile<false>(raw, conv, ring, mixed, a, p, lane);
  else nc_gdp_conv_tile<false>((device const float4*)raw, conv, ring, mixed, a, p, lane);
}

// log(1+u) with correction for the rounding of 1+u in the negative tail.
static inline float nc_softplus(float x) {
  const float u = exp(-abs(x)), v = 1.0f + u;
  return max(x, 0.0f) + (v == 1.0f ? u : log(v) * (u / (v - 1.0f)));
}

// One SIMD group per 128 channels, plus one per token for the gates.
// Q/K and V are already BF16 at their last rounding boundary.
kernel void nc_gdp_conv_silu_gates_pf(
    device const bfloat4* raw [[buffer(0)]],
    device const bfloat4* conv [[buffer(1)]],
    device float4* ring [[buffer(2)]],
    device bfloat4* mixed [[buffer(3)]],
    device const float* decay [[buffer(4)]],
    device const float* beta_logits [[buffer(5)]],
    device const float* a_log [[buffer(6)]],
    device const float* dt_bias [[buffer(7)]],
    device float4* gates [[buffer(8)]],
    constant NcGdpConvArgs& args [[buffer(9)]],
    uint2 p [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
  constant NcGdpArgs& a = args.seq;
  const uint base = p.y * NC_CONV_TILE;
  if (p.x >= NC_C4 / 32) {
    const uint t = base + (p.x - NC_C4 / 32);
    if (t < a.M && lane < 24) {
      const uint i = t * 24 + lane;
      const float g = -exp(a_log[lane]) * nc_softplus(decay[i] + dt_bias[lane]);
      gates[i] = float4(exp(g), sigm(beta_logits[i * 3]),
                        sigm(beta_logits[i * 3 + 1]), sigm(beta_logits[i * 3 + 2]));
    }
    return;
  }
  if (args.raw_bf16) nc_gdp_conv_tile<true>(raw, conv, ring, mixed, a, p, lane);
  else nc_gdp_conv_tile<true>((device const float4*)raw, conv, ring, mixed, a, p, lane);
}

static inline device NcGdpTapeRow* nc_tape(device float* mixed, constant NcGdpArgs& a, uint t) {
  return (device NcGdpTapeRow*)(mixed + NC_GDP_TAPE_OFFSET)
         + nc_gdp_tape_index(a.dst % a.prefix_stride, t);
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
                                   device const float4* input [[buffer(10)]],
                                   constant NcGdpArgs& a [[buffer(11)]],
#ifdef NC_GDP_LORA_GATES
                                   uint3 groups [[threadgroups_per_grid]],
#endif
                                   uint block [[threadgroup_position_in_grid]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
  if (block >= NC_C4 / 32) {
#ifdef NC_GDP_LORA_GATES
    // The host schedules one group per row for already adjusted gate logits.
    if (groups.x == NC_C4 / 32 + 96) {
#else
    if (a.M == 1
#ifdef NC_GDP_FUSE_M
        || a.M == 2
#endif
    ) {
#endif
      // One SIMD group per gate. Match nc_bf16_tile in logical lane order,
      // including its BF16 rounding before the gate nonlinearity.
      const uint row = block - NC_C4 / 32;
      const uint n = row < 24 ? row : row - 24;
      device const bfloat4* w = (device const bfloat4*)(row < 24 ? decay : beta_logits);
      if (a.M == 1) {
        float4 acc = {};
#pragma clang loop unroll(full)
        for (uint q = lane; q < 768; q += 32)
          acc = fma(input[q], float4(w[n * 768 + q]), acc);
        float v = (acc.x + acc.y) + (acc.z + acc.w);
#pragma clang loop unroll(full)
        for (ushort mask = 16; mask; mask >>= 1) v += simd_shuffle_xor(v, mask);
        if (!lane) {
          v = float(bfloat(v));
          if (row < 24) g[n] = -exp(a_log[n]) * nc_softplus(v + dt_bias[n]);
          else beta[n] = sigm(v);
        }
        return;
      }
#ifdef NC_GDP_FUSE_M
      // Load each BF16 weight float4 ONCE per 4-row chunk (covers M=2..4 in a single scan).
      for (uint t0 = 0; t0 < a.M; t0 += 4) {
        const uint tr = min(4u, a.M - t0);
        float4 acc0 = {}, acc1 = {}, acc2 = {}, acc3 = {};
#pragma clang loop unroll(full)
        for (uint q = lane; q < 768; q += 32) {
          const float4 wv = float4(w[n * 768 + q]);
          acc0 = fma(input[(t0 + 0) * 768 + q], wv, acc0);
          if (tr > 1) acc1 = fma(input[(t0 + 1) * 768 + q], wv, acc1);
          if (tr > 2) acc2 = fma(input[(t0 + 2) * 768 + q], wv, acc2);
          if (tr > 3) acc3 = fma(input[(t0 + 3) * 768 + q], wv, acc3);
        }
        float4 vs = float4((acc0.x + acc0.y) + (acc0.z + acc0.w),
                           (acc1.x + acc1.y) + (acc1.z + acc1.w),
                           (acc2.x + acc2.y) + (acc2.z + acc2.w),
                           (acc3.x + acc3.y) + (acc3.z + acc3.w));
#pragma clang loop unroll(full)
        for (ushort mask = 16; mask; mask >>= 1) {
          vs.x += simd_shuffle_xor(vs.x, mask);
          vs.y += simd_shuffle_xor(vs.y, mask);
          vs.z += simd_shuffle_xor(vs.z, mask);
          vs.w += simd_shuffle_xor(vs.w, mask);
        }
        if (!lane) {
          if (row < 24) {
            const float ae = -exp(a_log[n]), dt = dt_bias[n];
            g[(t0 + 0) * 24 + n] = ae * nc_softplus(float(bfloat(vs.x)) + dt);
            if (tr > 1) g[(t0 + 1) * 24 + n] = ae * nc_softplus(float(bfloat(vs.y)) + dt);
            if (tr > 2) g[(t0 + 2) * 24 + n] = ae * nc_softplus(float(bfloat(vs.z)) + dt);
            if (tr > 3) g[(t0 + 3) * 24 + n] = ae * nc_softplus(float(bfloat(vs.w)) + dt);
          } else {
            beta[(t0 + 0) * 72 + n] = sigm(float(bfloat(vs.x)));
            if (tr > 1) beta[(t0 + 1) * 72 + n] = sigm(float(bfloat(vs.y)));
            if (tr > 2) beta[(t0 + 2) * 72 + n] = sigm(float(bfloat(vs.z)));
            if (tr > 3) beta[(t0 + 3) * 72 + n] = sigm(float(bfloat(vs.w)));
          }
        }
      }
      return;
#endif
    }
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
    if (a.prefix_stride && t < NC_GDP_PREFIXES && t + 1 < a.M) {
      const uint slot = nc_gdp_prefix_slot(a.dst, a.prefix_stride, t + 1);
      device float4* prefix = ring + size_t(slot) * 3 * NC_C4 + c;
      const uint next = a.pos + t + 1;
      prefix[(next % 3) * NC_C4] = x1;
      prefix[((next + 1) % 3) * NC_C4] = x2;
      prefix[((next + 2) % 3) * NC_C4] = x3;
    } else if (a.prefix_stride && t + 1 < a.M) {
      device NcGdpTapeRow* row = nc_tape((device float*)mixed, a, t);
      ((device bfloat4*)row->raw)[c] = bfloat4(x3);
      if (block >= 24 && block < 96)
        ((device bfloat4*)row->key[block - 24])[lane] = bfloat4(x);
    }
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
static inline float nc_delta(thread float4& s, float4 key, float value, float beta) {
  const float error = beta * (value - simd_sum(dot(s, key)));
  s = fma(float4(error), key, s);
  return error;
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
template<bool Tape, typename MixedPtr>
static inline void nc_gdp_decode_step_ogate_impl(MixedPtr mixed,
                                                 device const float* g,
                                                 device const float* beta,
                                                 device float* state,
                                                 device const float* gate,
                                                 device const bfloat* norm,
                                                 device float* out,
                                                 constant NcGdpArgs& a,
                                                 threadgroup float (*readout)[64],
                                                 uint h, ushort sg, ushort lane) {
  device float4* rows = (device float4*)state + (h * 64 + sg) * 32 + lane;
  float4 s0 = rows[a.slot * 24 * 64 * 32];
  float4 s1 = rows[a.slot * 24 * 64 * 32 + 32 * 32];
  for (uint t = 0; t < a.M; ++t) {
    const uint i = t * 24 + h;
    device const float* x = mixed + t * NC_CHANNELS;
    const float scale = exp(g[i]);
    const bool record = Tape && a.prefix_stride && t >= NC_GDP_PREFIXES && t + 1 < a.M;
    if constexpr (Tape) {
      if (record && !sg && !lane) nc_tape(mixed, a, t)->scale[h] = scale;
    }
    s0 *= scale;
    s1 *= scale;
    for (uint j = 0; j < 3; ++j) {
      const uint k = h * 3 + j;
      const float4 key = ((device const float4*)(x + 3072 + k * 128))[lane];
      const float gain = beta[i * 3 + j];
      device const float* v = x + NC_VBASE + k * 64 + sg;
      const float e0 = nc_delta(s0, key, v[0], gain);
      const float e1 = nc_delta(s1, key, v[32], gain);
      if constexpr (Tape) {
        if (record && !lane) {
          device float* errors = nc_tape(mixed, a, t)->error[k];
          errors[sg] = e0;
          errors[sg + 32] = e1;
        }
      }
    }
    if (a.prefix_stride && t < NC_GDP_PREFIXES && t + 1 < a.M) {
      const uint slot = nc_gdp_prefix_slot(a.dst, a.prefix_stride, t + 1);
      rows[slot * 24 * 64 * 32] = s0;
      rows[slot * 24 * 64 * 32 + 32 * 32] = s1;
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
  nc_gdp_decode_step_ogate_impl<false>(mixed, g, beta, state, gate, norm, out, a, readout, h, sg, lane);
}

kernel void nc_gdp_decode_step_ogate_tape(device float* mixed [[buffer(0)]],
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
  nc_gdp_decode_step_ogate_impl<true>(mixed, g, beta, state, gate, norm, out, a, readout, h, sg, lane);
}

// Four consecutive value rows per SIMD group. The recorded errors already
// include the ordered dot reductions, so recovery needs only scale and FMA.
kernel void nc_gdp_replay_tape(device const float* mixed [[buffer(0)]],
                               device float4* state [[buffer(1)]],
                               device float4* ring [[buffer(2)]],
                               constant NcGdpArgs& a [[buffer(3)]],
                               uint2 p [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
  device const NcGdpTapeRow* tape = (device const NcGdpTapeRow*)(mixed + NC_GDP_TAPE_OFFSET)
                                    + p.y * NC_GDP_TAPE_ROWS;
  const uint src = a.slot + p.y, dst = a.dst + p.y;
  if (p.x >= 96) {
    // One writer per physical ring element. For keep 5 or 6, some
    // of the last three rows still live in the fourth prefix ring.
    const uint i = (p.x - 96) * 128 + sg * 32 + lane;
    const uint t = a.M - 3 + i / NC_C4, c = i % NC_C4;
    const uint r = ((a.pos + t) % 3) * NC_C4 + c;
    ring[dst * 3 * NC_C4 + r] = t < NC_GDP_PREFIXES
        ? ring[src * 3 * NC_C4 + r]
        : float4(((device const bfloat4*)tape[t - NC_GDP_PREFIXES].raw)[c]);
    return;
  }
  const uint h = p.x / 4, v = (p.x % 4) * 16 + sg * 4;
  const uint base = (h * 64 + v) * 32 + lane;
  float4 s[4];
  #pragma unroll
  for (uint d = 0; d < 4; ++d) s[d] = state[src * 24 * 64 * 32 + base + d * 32];
  for (uint t = 0; t < a.M - NC_GDP_PREFIXES; ++t) {
    device const NcGdpTapeRow& row = tape[t];
    const float scale = row.scale[h];
    #pragma unroll
    for (uint d = 0; d < 4; ++d) s[d] *= scale;
    #pragma unroll
    for (uint j = 0; j < 3; ++j) {
      const uint k = h * 3 + j;
      const float4 key = float4(((device const bfloat4*)row.key[k])[lane]);
      const float4 error = ((device const float4*)row.error[k])[v / 4];
      #pragma unroll
      for (uint d = 0; d < 4; ++d) s[d] = fma(float4(error[d]), key, s[d]);
    }
  }
  #pragma unroll
  for (uint d = 0; d < 4; ++d) state[dst * 24 * 64 * 32 + base + d * 32] = s[d];
}

// Each SG updates two adjacent value rows in registers. A single 8 KiB
// tile shares the rounded keys and queries. Widen before all arithmetic.
kernel void nc_gdp_prefill_chunk(device const bfloat4* mixed [[buffer(0)]],
                                 device const float4* gates [[buffer(1)]],
                                 device float* state [[buffer(2)]],
                                 device float2* out [[buffer(3)]],
                                 constant NcGdpArgs& a [[buffer(4)]],
                                 uint2 p [[threadgroup_position_in_grid]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat4 vectors[8][4][32];  // K0, K1, K2, Q
  const uint h = p.x, v = p.y * 8 + sg * 2;
  const uint i4 = (h * 64 + v) * 32 + lane;
  device float4* rows = (device float4*)state + i4;
  float4 s0 = rows[a.slot * 24 * 64 * 32];
  float4 s1 = rows[a.slot * 24 * 64 * 32 + 32];
  const uint offset = (sg == 3 ? h : 24 + h * 3 + sg) * 32 + lane;
  device const bfloat2* values = (device const bfloat2*)mixed + NC_VBASE / 2 + h * 96 + v / 2;
  for (uint base = 0; base < a.M; base += 8) {
    const uint n = min(8u, a.M - base);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < n; ++r)
      vectors[r][sg][lane] = mixed[(base + r) * NC_C4 + offset];
    float2 value = float2(0);
    if (lane < n * 3)
      value = float2(values[(base + lane / 3) * (NC_CHANNELS / 2) + (lane % 3) * 32]);
    float4 gate = float4(0);
    if (lane < n) gate = gates[(base + lane) * 24 + h];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < n; ++r) {
      const float4 params = simd_shuffle(gate, ushort(r));
      s0 *= params.x;
      s1 *= params.x;
      #pragma unroll
      for (uint j = 0; j < 3; ++j) {
        const ushort src = ushort(3 * r + j);
        const float4 key = float4(vectors[r][j][lane]);
        const float2 val = simd_shuffle(value, src);
        const float gain = params[j + 1];
        nc_delta(s0, key, val.x, gain);
        nc_delta(s1, key, val.y, gain);
      }
      const float4 q = float4(vectors[r][3][lane]);
      const float y0 = simd_sum(dot(s0, q)) * 0.08838834764831845f;
      const float y1 = simd_sum(dot(s1, q)) * 0.08838834764831845f;
      if (!lane) {
        const uint i = ((base + r) * 24 + h) * 32 + v / 2;
        if (a.M > NC_GDP_MAXM) ((device bfloat2*)out)[i] = bfloat2(float2(y0, y1));
        else out[i] = float2(y0, y1);
      }
    }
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
                              constant NcGdpNormArgs& args [[buffer(4)]],
                              uint2 p [[threadgroup_position_in_grid]],
                              ushort lane [[thread_index_in_simdgroup]]) {
  const uint d = p.x * 64 + lane, i = p.y * 1536 + d;
  // Large prefill already rounded the readout at the recurrence store.
  const float ox = args.readout_bf16 ? float(((device const bfloat*)out)[i]) : float(bfloat(out[i]));
  const float oy = args.readout_bf16 ? float(((device const bfloat*)out)[i + 32]) : float(bfloat(out[i + 32]));
  const float gx = args.gate_bf16 ? float(((device const bfloat*)gate)[i]) : gate[i];
  const float gy = args.gate_bf16 ? float(((device const bfloat*)gate)[i + 32]) : gate[i + 32];
  const float x = ox * silu(gx);
  const float y = oy * silu(gy);
  const float r = rsqrt(simd_sum(fma(x, x, y * y)) / 64.0f + 1e-5f);
  const bfloat a = bfloat(x * r * float(norm[d])), b = bfloat(y * r * float(norm[d + 32]));
  if (args.packed) {
    frag[frag_off(p.y, d, 1536)] = a;
    frag[frag_off(p.y, d + 32, 1536)] = b;
  } else {
    ((device float*)frag)[i] = float(a);
    ((device float*)frag)[i + 32] = float(b);
  }
}

// Batched AR decode across B independent lanes (1 row per lane, B <= NC_GDP_MAXM).
// Grid: (NC_C4/32 + 1, B), 32 threads. Bit-identical to M=1 nc_gdp_conv_silu_gates per lane.
kernel void nc_gdp_conv_silu_gates_lanes(device const float4* raw [[buffer(0)]],
                                         device const bfloat4* conv [[buffer(1)]],
                                         device float4* ring [[buffer(2)]],
                                         device float4* mixed [[buffer(3)]],
                                         device const float* decay [[buffer(4)]],
                                         device const float* beta_logits [[buffer(5)]],
                                         device const float* a_log [[buffer(6)]],
                                         device const float* dt_bias [[buffer(7)]],
                                         device float* g [[buffer(8)]],
                                         device float* beta [[buffer(9)]],
                                         constant NcGdpLanesArgs& a [[buffer(10)]],
                                         uint2 tg [[threadgroup_position_in_grid]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
  const uint block = tg.x, b = tg.y;
  if (b >= a.B) return;
  if (block >= NC_C4 / 32) {
    if (lane < 24) {
      const uint i = b * 24 + lane;
      g[i] = -exp(a_log[lane]) * nc_softplus(decay[i] + dt_bias[lane]);
      for (uint j = 0; j < 3; ++j)
        beta[i * 3 + j] = sigm(beta_logits[i * 3 + j]);
    }
    return;
  }
  const uint c = block * 32 + lane;
  const NcLaneGdp L = a.lanes[b];
  const uint rslot = L.read_slot + a.cache;
  const uint wslot = L.write_slot + a.cache;
  device float4* history = ring + size_t(rslot) * 3 * NC_C4 + c;
  const float4 x0 = history[(L.pos % 3) * NC_C4];
  const float4 x1 = history[((L.pos + 1) % 3) * NC_C4];
  const float4 x2 = history[((L.pos + 2) % 3) * NC_C4];
  const float4x4 w = transpose(float4x4(float4(conv[4*c]), float4(conv[4*c+1]),
                                       float4(conv[4*c+2]), float4(conv[4*c+3])));
  const uint i = b * NC_C4 + c;
  const float4 x3 = float4(bfloat4(raw[i]));
  const float4 y = fma(x3, w[3], fma(x2, w[2], fma(x1, w[1], x0 * w[0])));
  float4 x = float4(bfloat4(float4(silu(y.x), silu(y.y), silu(y.z), silu(y.w))));
  if (block < NC_VBASE / 128) {
    const float inv = rsqrt(simd_sum(dot(x, x)) + 1e-6f);
    x = float4(bfloat4(x * inv));
  }
  mixed[i] = x;
  const uint end = L.pos + 1;
  history = ring + size_t(wslot) * 3 * NC_C4 + c;
  history[(end % 3) * NC_C4] = x1;
  history[((end + 1) % 3) * NC_C4] = x2;
  history[((end + 2) % 3) * NC_C4] = x3;
}

// Grid: (24, B), 1024 threads. Bit-identical to M=1 nc_gdp_decode_step_ogate per lane.
kernel void nc_gdp_decode_step_ogate_lanes(device const float* mixed [[buffer(0)]],
                                           device const float* g [[buffer(1)]],
                                           device const float* beta [[buffer(2)]],
                                           device float* state [[buffer(3)]],
                                           device const float* gate [[buffer(4)]],
                                           device const bfloat* norm [[buffer(5)]],
                                           device float* out [[buffer(6)]],
                                           constant NcGdpLanesArgs& a [[buffer(7)]],
                                           uint2 p [[threadgroup_position_in_grid]],
                                           ushort sg [[simdgroup_index_in_threadgroup]],
                                           ushort lane [[thread_index_in_simdgroup]]) {
  const uint h = p.x, b = p.y;
  if (b >= a.B) return;
  const NcLaneGdp L = a.lanes[b];
  const uint rslot = L.read_slot + a.cache;
  const uint wslot = L.write_slot + a.cache;
  threadgroup float readout[64];
  device float4* rows = (device float4*)state + (h * 64 + sg) * 32 + lane;
  float4 s0 = rows[size_t(rslot) * 24 * 64 * 32];
  float4 s1 = rows[size_t(rslot) * 24 * 64 * 32 + 32 * 32];
  const uint i = b * 24 + h;
  device const float* x = mixed + b * NC_CHANNELS;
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
    readout[sg] = y0;
    readout[sg + 32] = y1;
  }
  rows[size_t(wslot) * 24 * 64 * 32] = s0;
  rows[size_t(wslot) * 24 * 64 * 32 + 32 * 32] = s1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const uint d = h * 64 + lane, oi = b * 1536 + d;
    const float rx = float(bfloat(readout[lane])) * silu(gate[oi]);
    const float ry = float(bfloat(readout[lane + 32])) * silu(gate[oi + 32]);
    const float r = rsqrt(simd_sum(fma(rx, rx, ry * ry)) / 64.0f + 1e-5f);
    out[oi] = float(bfloat(rx * r * float(norm[d])));
    out[oi + 32] = float(bfloat(ry * r * float(norm[d + 32])));
  }
}

// Grid (NC_C4/32 + max_width, B), 32 threads. Each lane saves its
// ring after every prefix so the host can commit without replay.
kernel void nc_gdp_conv_silu_gates_lanes_v2(device const float4* raw [[buffer(0)]],
                                            device const bfloat4* conv [[buffer(1)]],
                                            device float4* ring [[buffer(2)]],
                                            device float4* mixed [[buffer(3)]],
                                            device const float* decay [[buffer(4)]],
                                            device const float* beta_logits [[buffer(5)]],
                                            device const float* a_log [[buffer(6)]],
                                            device const float* dt_bias [[buffer(7)]],
                                            device float* g [[buffer(8)]],
                                            device float* beta [[buffer(9)]],
                                            constant NcGdpLanesArgs& a [[buffer(10)]],
                                            uint2 tg [[threadgroup_position_in_grid]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
  const uint block = tg.x, b = tg.y;
  if (b >= a.B) return;
  if (block >= NC_C4 / 32) {
    const uint t = block - NC_C4 / 32;
    if (t >= a.lanes[b].width) return;
    if (lane < 24) {
      const uint i = (a.lanes[b].row + t) * 24 + lane;
      g[i] = -exp(a_log[lane]) * nc_softplus(decay[i] + dt_bias[lane]);
      for (uint j = 0; j < 3; ++j)
        beta[i * 3 + j] = sigm(beta_logits[i * 3 + j]);
    }
    return;
  }
  const uint c = block * 32 + lane;
  const NcLaneGdp L = a.lanes[b];
  const uint rslot = L.read_slot + a.cache;
  const uint wslot = L.write_slot + a.cache;
  device float4* rhist = ring + size_t(rslot) * 3 * NC_C4 + c;
  float4 x0 = rhist[(L.pos % 3) * NC_C4];
  float4 x1 = rhist[((L.pos + 1) % 3) * NC_C4];
  float4 x2 = rhist[((L.pos + 2) % 3) * NC_C4];
  const float4x4 w = transpose(float4x4(float4(conv[4*c]), float4(conv[4*c+1]),
                                       float4(conv[4*c+2]), float4(conv[4*c+3])));
  for (uint t = 0; t < L.width; ++t) {
    const uint i = (a.lanes[b].row + t) * NC_C4 + c;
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
    const uint end = L.pos + t + 1;
    device float4* dst = ring + size_t(t == 0 ? rslot : t == 1 ? wslot : L.extra[t-2] + a.cache) * 3 * NC_C4 + c;
    dst[(end % 3) * NC_C4] = x0;
    dst[((end + 1) % 3) * NC_C4] = x1;
    dst[((end + 2) % 3) * NC_C4] = x2;
  }
}

// Grid: (24, B), 1024 threads.
// Save a separate state for each possible accepted prefix.
kernel void nc_gdp_decode_step_ogate_lanes_v2(device const float* mixed [[buffer(0)]],
                                              device const float* g [[buffer(1)]],
                                              device const float* beta [[buffer(2)]],
                                              device float* state [[buffer(3)]],
                                              device const float* gate [[buffer(4)]],
                                              device const bfloat* norm [[buffer(5)]],
                                              device float* out [[buffer(6)]],
                                              constant NcGdpLanesArgs& a [[buffer(7)]],
                                              uint2 p [[threadgroup_position_in_grid]],
                                              ushort sg [[simdgroup_index_in_threadgroup]],
                                              ushort lane [[thread_index_in_simdgroup]]) {
  const uint h = p.x, b = p.y;
  if (b >= a.B) return;
  const NcLaneGdp L = a.lanes[b];
  const uint rslot = L.read_slot + a.cache;
  const uint wslot = L.write_slot + a.cache;
  threadgroup float readout[5][64];
  device float4* rows = (device float4*)state + (h * 64 + sg) * 32 + lane;
  float4 s0 = rows[size_t(rslot) * 24 * 64 * 32];
  float4 s1 = rows[size_t(rslot) * 24 * 64 * 32 + 32 * 32];
  for (uint t = 0; t < L.width; ++t) {
    const uint row = a.lanes[b].row + t;
    const uint i = row * 24 + h;
    device const float* x = mixed + row * NC_CHANNELS;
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
    const uint dst = t == 0 ? rslot : t == 1 ? wslot : L.extra[t-2] + a.cache;
    rows[size_t(dst) * 24 * 64 * 32] = s0;
    rows[size_t(dst) * 24 * 64 * 32 + 32 * 32] = s1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < L.width) {
    const uint row = L.row + sg;
    const uint d = h * 64 + lane, oi = row * 1536 + d;
    const float rx = float(bfloat(readout[sg][lane])) * silu(gate[oi]);
    const float ry = float(bfloat(readout[sg][lane + 32])) * silu(gate[oi + 32]);
    const float r = rsqrt(simd_sum(fma(rx, rx, ry * ry)) / 64.0f + 1e-5f);
    out[oi] = float(bfloat(rx * r * float(norm[d])));
    out[oi + 32] = float(bfloat(ry * r * float(norm[d + 32])));
  }
}
