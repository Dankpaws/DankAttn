// Decode only. All producers supply BF16-rounded values in FP32 rows.
// Physical lanes i and i+16 load quartets (2i,2i+1) and (2i+32,2i+33).
// Exchange the middle two so each accumulator still visits q, q+32, ...
template<uint Rows>
static inline float nc_bf16_tile(device const float4* x, device const uint4* w,
                               device float* y, constant NcBf16Args& a,
                               uint m, uint n, ushort lane) {
  const uint stride = a.K / 4;
  const bool odd = lane >= 16;
  const uint q = 2 * (lane & 15) + uint(odd);
  float4 acc[Rows] = {};
#pragma clang loop unroll_count(2)
  for (uint base = 0; base < stride; base += 64) {
    const uint4 pair = w[(n * stride + base) / 2 + lane];
    const uint2 other = simd_shuffle_xor(odd ? pair.xy : pair.zw, ushort(16));
    const float4 first = float4(as_type<bfloat4>(odd ? other : pair.xy));
    const float4 second = float4(as_type<bfloat4>(odd ? pair.zw : other));
#pragma clang loop unroll(full)
    for (uint r = 0; r < Rows; ++r) {
      const uint i = (m + r) * stride + base + q;
      acc[r] = fma(x[i], first, acc[r]);
      acc[r] = fma(x[i + 32], second, acc[r]);
    }
  }
  float first_row = 0;
#pragma clang loop unroll(full)
  for (uint r = 0; r < Rows; ++r) {
    float s = (acc[r].x + acc[r].y) + (acc[r].z + acc[r].w);
    // Logical masks 16,8,4,2,1 under the lane permutation above.
#pragma clang loop unroll(full)
    for (ushort mask = 8; mask; mask >>= 1) s += simd_shuffle_xor(s, mask);
    s += simd_shuffle_xor(s, ushort(16));
    if (!r) first_row = s;
    if (y && !lane) y[(m + r) * a.N + n] = a.fp32 ? s : float(bfloat(s));
  }
  return first_row;
}

kernel void nc_bf16_mm(device const float4* x [[buffer(0)]],
                       device const uint4* w [[buffer(1)]],
                       device float* y [[buffer(2)]],
                       constant NcBf16Args& a [[buffer(3)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
  nc_bf16_tile<1>(x, w, y, a, 0, tg.x * 4 + sg, lane);
}

kernel void nc_bf16_verify(device const float4* x [[buffer(0)]],
                           device const uint4* w [[buffer(1)]],
                           device float* y [[buffer(2)]],
                           constant NcBf16Args& a [[buffer(3)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
  const uint m = tg.y * 4, n = tg.x * 4 + sg;
  switch (a.M - m) {
    case 1: nc_bf16_tile<1>(x, w, y, a, m, n, lane); break;
    case 2: nc_bf16_tile<2>(x, w, y, a, m, n, lane); break;
    case 3: nc_bf16_tile<3>(x, w, y, a, m, n, lane); break;
    default: nc_bf16_tile<4>(x, w, y, a, m, n, lane); break;
  }
}

// Four consecutive logits per SIMD group. Use the same lane-zero result
// as nc_bf16_mm, including the FP32 summation order and signed zero.
kernel void nc_bf16_lmhead_argmax(device const float4* x [[buffer(0)]],
                                  device const uint4* w [[buffer(1)]],
                                  device NcWinner* partials [[buffer(2)]],
                                  constant NcBf16Args& a [[buffer(3)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup NcWinner tmp[4];
  NcWinner best{0, 0xffffffffu};
  for (uint j = 0; j < 4; ++j) {
    const uint n = group * 16 + sg * 4 + j;
    const float s = nc_bf16_tile<1>(x, w, nullptr, a, 0, n, lane);
    if (!lane) best = nc_best(best, nc_candidate(as_type<uint>(s), n));
  }
  if (!lane) tmp[sg] = best;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && !lane)
    partials[group] = nc_best(nc_best(tmp[0], tmp[1]), nc_best(tmp[2], tmp[3]));
}

// Shared with the fused draft head in nemochonk.metal.
#ifdef __METAL_VERSION__
static inline NcWinner nc_group_best(NcWinner v, threadgroup NcWinner* tmp, ushort tid);
#endif

// Read raw FP32 bits so signed zero, subnormals and NaNs follow nc_candidate.
// Token indices are local to each row, including the special leading NaN.
kernel void nc_argmax_logits(device const uint* logits [[buffer(0)]],
                             device NcWinner* partials [[buffer(1)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup NcWinner tmp[8];
  const uint part = tg.y * NC_LOGIT_PARTS + tg.x;
  NcWinner v{0, 0xffffffffu};
#pragma clang loop unroll(full)
  for (uint i = tid; i < 1024; i += 256)
    v = nc_best(v, nc_candidate(logits[part * 1024 + i], tg.x * 1024 + i));
  v = nc_group_best(v, tmp, tid);
  if (!tid) partials[part] = v;
}

// Unlike nc_argmax_final's 16384 draft partials, one row fits in 256 threads.
kernel void nc_argmax_logits_final(device const NcWinner* partials [[buffer(0)]],
                                   device uint* tokens [[buffer(1)]],
                                   uint row [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup NcWinner tmp[8];
  NcWinner v = nc_group_best(partials[row * NC_LOGIT_PARTS + tid], tmp, tid);
  if (!tid) tokens[row] = v.token;
}

kernel void nc_bf16_verify_five(device const float4* x [[buffer(0)]],
                           device const uint4* w [[buffer(1)]],
                           device float* y [[buffer(2)]],
                           constant NcBf16Args& a [[buffer(3)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
  nc_bf16_tile<5>(x, w, y, a, 0, tg.x * 4 + sg, lane);
}

// Keep the two best scores in each 16-token tile. A second candidate
// from the winning SIMD group must still be eligible for runner-up.
kernel void nc_bf16_lmhead_pair(device const float4* x [[buffer(0)]],
                                device const uint4* w [[buffer(1)]],
                                device NcPair* partials [[buffer(2)]],
                                constant NcBf16Args& a [[buffer(3)]],
                                uint group [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup NcPair tmp[4];
  NcPair best{{0, 0xffffffffu}, 0};
  for (uint j = 0; j < 4; ++j) {
    const uint n = group * 16 + sg * 4 + j;
    const float s = nc_bf16_tile<1>(x, w, nullptr, a, 0, n, lane);
    if (!lane) best = nc_merge_pair(best, {nc_candidate(as_type<uint>(s), n), 0});
  }
  if (!lane) tmp[sg] = best;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && !lane)
    partials[group] = nc_merge_pair(nc_merge_pair(tmp[0], tmp[1]), nc_merge_pair(tmp[2], tmp[3]));
}

kernel void nc_pair_final(device const NcPair* partials [[buffer(0)]],
                          device uint* token [[buffer(1)]],
                          device float* margin [[buffer(2)]],
                          ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup NcPair tmp[256];
  NcPair v = partials[tid];
  for (uint i = tid + 256; i < NC_LM_PARTS; i += 256) v = nc_merge_pair(v, partials[i]);
  tmp[tid] = v;
  for (uint step = 128; step; step >>= 1) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < step) tmp[tid] = nc_merge_pair(tmp[tid], tmp[tid + step]);
  }
  if (!tid) {
    const float a = as_type<float>(nc_score_bits(tmp[0].first.key));
    const float b = as_type<float>(nc_score_bits(tmp[0].second));
    *token = tmp[0].first.token;
    *margin = isfinite(a) && isfinite(b) ? a - b : 0.0f;
  }
}

#ifdef __METAL_VERSION__
#include "nemochonk_lmhead_q4.metal"
#endif
