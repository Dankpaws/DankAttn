// GDP symmetric W8, group size 64. Buffers: X, row-major signed bytes
// [N,K], row-major half scales [N,K/64], FP32 Y (BF16 for rounded prefill), NcBf16Args.
// K % 128 == 0. Four SIMD groups per decode/verify TG cover eight
// decode columns or four verify columns. Prefill uses the BF16 frag.

static inline float nc_w8_reduce(float4 acc) {
  float s = (acc.x + acc.y) + (acc.z + acc.w);
#pragma clang loop unroll(full)
  for (ushort mask = 16; mask; mask >>= 1) s += simd_shuffle_xor(s, mask);
  return s;
}

// Pair two output columns for decode, or reuse one weight across Rows
// tokens for verify. Keep a float4 accumulator for each row in the tile.
template<uint Rows, bool Pair>
static inline void nc_w8_step(device const float4* x, device const char4* w0,
                              device const char4* w1, uint stride, uint q,
                              half s0, half s1, thread float4* acc) {
  const char4 v0 = w0[q];
  if constexpr (Pair) {
    const char4 v1 = w1[q];
    const float4 weight0 = float4(v0) * float(s0);
    const float4 weight1 = float4(v1) * float(s1);
#pragma clang loop unroll(full)
    for (uint r = 0; r < Rows; ++r) {
      const float4 input = x[r * stride + q];
      acc[2*r] = fma(input, weight0, acc[2*r]);
      acc[2*r+1] = fma(input, weight1, acc[2*r+1]);
    }
  } else {
    const float4 weight = float4(v0) * float(s0);
#pragma clang loop unroll(full)
    for (uint r = 0; r < Rows; ++r)
      acc[r] = fma(x[r * stride + q], weight, acc[r]);
  }
}

template<uint Rows, bool Pair>
static inline void nc_w8_accumulate(device const float4* x, device const char4* w,
                                    device const half* scales, uint K, uint n0, uint n1,
                                    ushort lane, thread float4* acc) {
  const uint stride = K / 4;
  device const char4* w0 = w + n0 * stride;
  device const char4* w1 = w + n1 * stride;
  device const half* sc0 = scales + n0 * (K / 64);
  device const half* sc1 = scales + n1 * (K / 64);
  const uint side = lane >> 4;
  if (K % 256 == 0) {
    // Each aligned half4 covers two successive 128-element steps.
    // Lanes 0..15 consume x,z and lanes 16..31 consume y,w.
#pragma clang loop unroll_count(2)
    for (uint b = 0; b < K / 256; ++b) {
      const half4 s0 = ((device const half4*)sc0)[b];
      half4 s1 = half4(0);
      if constexpr (Pair) s1 = ((device const half4*)sc1)[b];
      const uint q = b * 64 + lane;
      nc_w8_step<Rows, Pair>(x, w0, w1, stride, q, s0[side], s1[side], acc);
      nc_w8_step<Rows, Pair>(x, w0, w1, stride, q + 32, s0[side + 2], s1[side + 2], acc);
    }
  } else {
    // Rows with an odd number of 128-element steps can be half4-misaligned.
    for (uint q = lane; q < stride; q += 32) {
      half s1 = 0;
      if constexpr (Pair) s1 = sc1[q / 16];
      nc_w8_step<Rows, Pair>(x, w0, w1, stride, q, sc0[q / 16], s1, acc);
    }
  }
}

static inline float2 nc_w8_pair(device const float4* x, device const char4* w,
                                device const half* scales, uint K, uint n0, uint n1,
                                ushort lane) {
  float4 acc[2] = {};
  nc_w8_accumulate<1, true>(x, w, scales, K, n0, n1, lane, acc);
  return float2(nc_w8_reduce(acc[0]), nc_w8_reduce(acc[1]));
}

template<uint Rows>
static inline void nc_w8_tile(device const float4* x, device const char4* w,
                              device const half* scales, device float* y,
                              constant NcBf16Args& a, uint m, uint n, ushort lane) {
  float4 acc[Rows] = {};
  nc_w8_accumulate<Rows, false>(x + m * (a.K / 4), w, scales, a.K, n, n, lane, acc);
#pragma clang loop unroll(full)
  for (uint r = 0; r < Rows; ++r) {
    const float s = nc_w8_reduce(acc[r]);
    if (!lane) y[(m + r) * a.N + n] = a.fp32 ? s : float(bfloat(s));
  }
}

static inline void nc_w8_rows(device const float4* x, device const char4* w,
                              device const half* scales, device float* y,
                              constant NcBf16Args& a, uint m, uint n, ushort lane) {
  switch (a.M - m) {
    case 1: nc_w8_tile<1>(x, w, scales, y, a, m, n, lane); break;
    case 2: nc_w8_tile<2>(x, w, scales, y, a, m, n, lane); break;
    case 3: nc_w8_tile<3>(x, w, scales, y, a, m, n, lane); break;
    default: nc_w8_tile<4>(x, w, scales, y, a, m, n, lane); break;
  }
}

kernel void nc_w8_mm_1row(device const float4* x [[buffer(0)]],
                          device const char4* w [[buffer(1)]],
                          device const half* scales [[buffer(2)]],
                          device float* y [[buffer(3)]],
                          constant NcBf16Args& a [[buffer(4)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 4 + sg;
  if (n >= a.N) return;
  nc_w8_tile<1>(x, w, scales, y, a, 0, n, lane);
}

kernel void nc_w8_mm(device const float4* x [[buffer(0)]],
                     device const char4* w [[buffer(1)]],
                     device const half* scales [[buffer(2)]],
                     device float* y [[buffer(3)]],
                     constant NcBf16Args& a [[buffer(4)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8 + sg * 2;
  if (n >= a.N) return;
  const bool paired = n + 1 < a.N;
  const float2 s = nc_w8_pair(x, w, scales, a.K, n, paired ? n + 1 : n, lane);
  if (!lane) {
    y[n] = a.fp32 ? s.x : float(bfloat(s.x));
    if (paired) y[n + 1] = a.fp32 ? s.y : float(bfloat(s.y));
  }
}

// Share each activation between two adjacent columns without changing
// the per-output FMA chain or SIMD reduction order.
template<uint Rows>
static inline void nc_w8_columns(device const float4* x, device const char4* w,
                                  device const half* scales, device float* y,
                                  constant NcBf16Args& a, uint n, ushort lane) {
  float4 acc[Rows * 2] = {};
  nc_w8_accumulate<Rows, true>(x, w, scales, a.K, n, n + 1, lane, acc);
#pragma clang loop unroll(full)
  for (uint i = 0; i < Rows * 2; ++i) {
    const float v = nc_w8_reduce(acc[i]);
    if (!lane) y[(i / 2) * a.N + n + (i % 2)] = a.fp32 ? v : float(bfloat(v));
  }
}

kernel void nc_w8_pair_2(device const float4* x [[buffer(0)]],
                         device const char4* w [[buffer(1)]],
                         device const half* scales [[buffer(2)]],
                         device float* y [[buffer(3)]],
                         constant NcBf16Args& a [[buffer(4)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
  nc_w8_columns<2>(x, w, scales, y, a, tg.x * 8 + sg * 2, lane);
}

kernel void nc_w8_pair_3(device const float4* x [[buffer(0)]],
                         device const char4* w [[buffer(1)]],
                         device const half* scales [[buffer(2)]],
                         device float* y [[buffer(3)]],
                         constant NcBf16Args& a [[buffer(4)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
  nc_w8_columns<3>(x, w, scales, y, a, tg.x * 8 + sg * 2, lane);
}

kernel void nc_w8_pair_4(device const float4* x [[buffer(0)]],
                         device const char4* w [[buffer(1)]],
                         device const half* scales [[buffer(2)]],
                         device float* y [[buffer(3)]],
                         constant NcBf16Args& a [[buffer(4)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
  nc_w8_columns<4>(x, w, scales, y, a, tg.x * 8 + sg * 2, lane);
}

kernel void nc_w8_pair_6(device const float4* x [[buffer(0)]],
                         device const char4* w [[buffer(1)]],
                         device const half* scales [[buffer(2)]],
                         device float* y [[buffer(3)]],
                         constant NcBf16Args& a [[buffer(4)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
  nc_w8_columns<6>(x, w, scales, y, a, tg.x * 8 + sg * 2, lane);
}

kernel void nc_w8_pair_8(device const float4* x [[buffer(0)]],
                         device const char4* w [[buffer(1)]],
                         device const half* scales [[buffer(2)]],
                         device float* y [[buffer(3)]],
                         constant NcBf16Args& a [[buffer(4)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
  nc_w8_columns<8>(x, w, scales, y, a, tg.x * 8 + sg * 2, lane);
}

kernel void nc_w8_verify(device const float4* x [[buffer(0)]],
                         device const char4* w [[buffer(1)]],
                         device const half* scales [[buffer(2)]],
                         device float* y [[buffer(3)]],
                         constant NcBf16Args& a [[buffer(4)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
  nc_w8_rows(x, w, scales, y, a, tg.y * 4, tg.x * 4 + sg, lane);
}

kernel void nc_w8_verify_five(device const float4* x [[buffer(0)]],
                              device const char4* w [[buffer(1)]],
                              device const half* scales [[buffer(2)]],
                              device float* y [[buffer(3)]],
                              constant NcBf16Args& a [[buffer(4)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
  nc_w8_tile<5>(x, w, scales, y, a, tg.y * 5, tg.x * 4 + sg, lane);
}

kernel void nc_w8_verify_six(device const float4* x [[buffer(0)]],
                              device const char4* w [[buffer(1)]],
                              device const half* scales [[buffer(2)]],
                              device float* y [[buffer(3)]],
                              constant NcBf16Args& a [[buffer(4)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
  nc_w8_tile<6>(x, w, scales, y, a, tg.y * 6, tg.x * 4 + sg, lane);
}

kernel void nc_w8_verify_eight(device const float4* x [[buffer(0)]],
                              device const char4* w [[buffer(1)]],
                              device const half* scales [[buffer(2)]],
                              device float* y [[buffer(3)]],
                              constant NcBf16Args& a [[buffer(4)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
  nc_w8_tile<8>(x, w, scales, y, a, tg.y * 8, tg.x * 4 + sg, lane);
}

// Eight-row grids: each group covers up to eight rows with a compile-time
// tile for the exact remaining row count. Currently selected for M=14.
static inline void nc_w8_rows8(device const float4* x, device const char4* w,
                               device const half* scales, device float* y,
                               constant NcBf16Args& a, uint m, uint n, ushort lane) {
  switch (a.M - m) {
    case 1: nc_w8_tile<1>(x, w, scales, y, a, m, n, lane); break;
    case 2: nc_w8_tile<2>(x, w, scales, y, a, m, n, lane); break;
    case 3: nc_w8_tile<3>(x, w, scales, y, a, m, n, lane); break;
    case 4: nc_w8_tile<4>(x, w, scales, y, a, m, n, lane); break;
    case 5: nc_w8_tile<5>(x, w, scales, y, a, m, n, lane); break;
    case 6: nc_w8_tile<6>(x, w, scales, y, a, m, n, lane); break;
    case 7: nc_w8_tile<7>(x, w, scales, y, a, m, n, lane); break;
    default: nc_w8_tile<8>(x, w, scales, y, a, m, n, lane); break;
  }
}

kernel void nc_w8_verify_rows8(device const float4* x [[buffer(0)]],
                               device const char4* w [[buffer(1)]],
                               device const half* scales [[buffer(2)]],
                               device float* y [[buffer(3)]],
                               constant NcBf16Args& a [[buffer(4)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
  nc_w8_rows8(x, w, scales, y, a, tg.y * 8, tg.x * 4 + sg, lane);
}

kernel void nc_w8_verify_thirteen(device const float4* x [[buffer(0)]],
                              device const char4* w [[buffer(1)]],
                              device const half* scales [[buffer(2)]],
                              device float* y [[buffer(3)]],
                              constant NcBf16Args& a [[buffer(4)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
  if (tg.y == 0) nc_w8_tile<8>(x, w, scales, y, a, 0, tg.x * 4 + sg, lane);
  else nc_w8_tile<5>(x, w, scales, y, a, 8, tg.x * 4 + sg, lane);
}

template<bool Indexed, typename Partial>
static inline void nc_w8_head(device const float4* x, device const char4* w,
                              device const half* scales, device Partial* partials,
                              constant NcBf16Args& a, device const uint* ids,
                              threadgroup Partial* tmp, Partial empty,
                              uint group, ushort sg, ushort lane) {
  if constexpr (Indexed) {
    const uint count = (a.N + 15) / 16;
    for (uint i = count + group * 128 + sg * 32 + lane; i < NC_LM_PARTS; i += count * 128)
      partials[i] = empty;
  }
  Partial best = empty;
  for (uint j = 0; j < 4; j += 2) {
    const uint i = group * 16 + sg * 4 + j;
    uint n0 = i, n1 = i + 1;
    bool paired = true;
    if constexpr (Indexed) {
      if (i >= a.N) break;
      paired = i + 1 < a.N;
      n0 = ids[i];
      n1 = paired ? ids[i + 1] : n0;
    }
    const float2 s = nc_w8_pair(x, w, scales, a.K, n0, n1, lane);
    if (!lane) {
      best = nc_head_merge(best, nc_candidate(as_type<uint>(s.x), n0));
      if (paired) best = nc_head_merge(best, nc_candidate(as_type<uint>(s.y), n1));
    }
  }
  if (!lane) tmp[sg] = best;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && !lane)
    partials[group] = nc_head_merge(nc_head_merge(tmp[0], tmp[1]), nc_head_merge(tmp[2], tmp[3]));
}

kernel void nc_w8_lmhead_argmax(device const float4* x [[buffer(0)]],
                                device const char4* w [[buffer(1)]],
                                device const half* scales [[buffer(2)]],
                                device NcWinner* partials [[buffer(3)]],
                                constant NcBf16Args& a [[buffer(4)]],
                                uint group [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup NcWinner tmp[4];
  nc_w8_head<false>(x, w, scales, partials, a, nullptr, tmp, NcWinner{0, 0xffffffffu}, group, sg, lane);
}

kernel void nc_w8_lmhead_pair(device const float4* x [[buffer(0)]],
                              device const char4* w [[buffer(1)]],
                              device const half* scales [[buffer(2)]],
                              device NcPair* partials [[buffer(3)]],
                              constant NcBf16Args& a [[buffer(4)]],
                              uint group [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup NcPair tmp[4];
  nc_w8_head<false>(x, w, scales, partials, a, nullptr, tmp, NcPair{{0, 0xffffffffu}, 0}, group, sg, lane);
}

kernel void nc_w8_lmhead_argmax_indexed(device const float4* x [[buffer(0)]],
                                        device const char4* w [[buffer(1)]],
                                        device const half* scales [[buffer(2)]],
                                        device NcWinner* partials [[buffer(3)]],
                                        device const uint* ids [[buffer(4)]],
                                        constant NcBf16Args& a [[buffer(5)]],
                                        uint group [[threadgroup_position_in_grid]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup NcWinner tmp[4];
  nc_w8_head<true>(x, w, scales, partials, a, ids, tmp, NcWinner{0, 0xffffffffu}, group, sg, lane);
}

kernel void nc_w8_lmhead_pair_indexed(device const float4* x [[buffer(0)]],
                                      device const char4* w [[buffer(1)]],
                                      device const half* scales [[buffer(2)]],
                                      device NcPair* partials [[buffer(3)]],
                                      device const uint* ids [[buffer(4)]],
                                      constant NcBf16Args& a [[buffer(5)]],
                                      uint group [[threadgroup_position_in_grid]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup NcPair tmp[4];
  nc_w8_head<true>(x, w, scales, partials, a, ids, tmp, NcPair{{0, 0xffffffffu}, 0}, group, sg, lane);
}

// Shared-RNG Gumbel-max + min_p draft sampling for W8 shortlist head.
// Pass 1 computes shortlist logits once (writing ~128 KiB to L2) and partial maxes.
// Pass 2 applies exact target Gumbel noise + min_p cut using global max logit.
struct NcDraftRng {
  uint s0, s1;
  uint pos;
  float inv_t;
  float min_p_log;
  uint count;
};

static inline uint nc_hmix(uint x) {
  x ^= x >> 16; x *= 0x7feb352du;
  x ^= x >> 15; x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

static inline float nc_gumbel(uint s0, uint s1, uint pos, uint tok) {
  const uint h = nc_hmix(nc_hmix(nc_hmix(s0 ^ 0x9E3779B9u) ^ s1)
                         ^ nc_hmix(pos * 0x85EBCA6Bu + 0x27d4eb2fu)
                         ^ (tok * 0xC2B2AE35u));
  const float u = (float(h >> 9) + 0.5f) * (1.0f / 8388608.0f);
  return -log(-log(u));
}

kernel void nc_w8_lmhead_logits_indexed(device const float4* x [[buffer(0)]],
                                        device const char4* w [[buffer(1)]],
                                        device const half* scales [[buffer(2)]],
                                        device NcWinner* partials [[buffer(3)]],
                                        device const uint* ids [[buffer(4)]],
                                        device float* logits_out [[buffer(5)]],
                                        constant NcBf16Args& a [[buffer(6)]],
                                        uint group [[threadgroup_position_in_grid]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup NcWinner tmp[4];
  const NcWinner empty{0, 0xffffffffu};
  const uint count = (a.N + 15) / 16;
  for (uint i = count + group * 128 + sg * 32 + lane; i < NC_LM_PARTS; i += count * 128)
    partials[i] = empty;
  NcWinner best = empty;
  for (uint j = 0; j < 4; j += 2) {
    const uint i = group * 16 + sg * 4 + j;
    if (i >= a.N) break;
    const bool paired = i + 1 < a.N;
    const uint n0 = ids[i];
    const uint n1 = paired ? ids[i + 1] : n0;
    const float2 s = nc_w8_pair(x, w, scales, a.K, n0, n1, lane);
    if (!lane) {
      logits_out[i] = s.x;
      best = nc_head_merge(best, nc_candidate(as_type<uint>(s.x), n0));
      if (paired) {
        logits_out[i + 1] = s.y;
        best = nc_head_merge(best, nc_candidate(as_type<uint>(s.y), n1));
      }
    }
  }
  if (!lane) tmp[sg] = best;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && !lane)
    partials[group] = nc_head_merge(nc_head_merge(tmp[0], tmp[1]), nc_head_merge(tmp[2], tmp[3]));
}

kernel void nc_draft_gumbel_max(device const NcWinner* max_partials [[buffer(0)]],
                                device NcWinner* out_peak [[buffer(1)]],
                                constant uint& n_parts [[buffer(2)]],
                                ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup NcWinner tmp_max[8];
  NcWinner mv{0, 0xffffffffu};
  for (uint i = tid; i < n_parts; i += 256) mv = nc_best(mv, max_partials[i]);
  mv = nc_group_best(mv, tmp_max, tid);
  if (!tid) *out_peak = mv;
}

kernel void nc_draft_gumbel_part(device const float* logits [[buffer(0)]],
                                 device const uint* ids [[buffer(1)]],
                                 device const NcWinner* peak_buf [[buffer(2)]],
                                 device NcWinner* gparts [[buffer(3)]],
                                 constant NcDraftRng& rng [[buffer(4)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float tg_g[8];
  threadgroup uint tg_id[8];
  const NcWinner mv = *peak_buf;
  const uint k = mv.key;
  const uint bits = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
  const float max_s = as_type<float>(bits) * rng.inv_t;
  const float cut = max(max_s + rng.min_p_log, max_s - 18.0f);
  float best_g = -INFINITY;
  uint best_id = 0xffffffffu;
  if (isfinite(max_s)) {
    for (uint i = group * 256 + tid; i < rng.count; i += 32 * 256) {
      const float s = logits[i] * rng.inv_t;
      if (s >= cut) {
        const uint id = ids[i];
        const float g = s + nc_gumbel(rng.s0, rng.s1, rng.pos, id);
        if (g > best_g || (g == best_g && id < best_id)) { best_g = g; best_id = id; }
      }
    }
  }
  const float sm = simd_max(best_g);
  const uint si = simd_min(best_g == sm ? best_id : 0xffffffffu);
  if (!(tid & 31)) { tg_g[tid >> 5] = sm; tg_id[tid >> 5] = si; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32) {
    const float g = tg_g[tid & 7];
    const uint id = tg_id[tid & 7];
    const float gm = simd_max(g);
    const uint gi = simd_min(g == gm ? id : 0xffffffffu);
    if (!tid) gparts[group] = (gi != 0xffffffffu) ? nc_candidate(as_type<uint>(gm), gi) : NcWinner{0, 0xffffffffu};
  }
}

kernel void nc_draft_gumbel_final(device const NcWinner* gparts [[buffer(0)]],
                                  device const NcWinner* peak_buf [[buffer(1)]],
                                  device uint* out_token [[buffer(2)]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
  const NcWinner v = nc_simd_best(gparts[lane]);
  if (!lane) *out_token = (v.token != 0xffffffffu) ? v.token : peak_buf->token;
}

// Pending counts differ on the first depth. Compact only the final hidden
// row of each active lane, leaving the original rows intact for nc_mtp_chain.
kernel void nc_w8_batch_gather(device const float4* src [[buffer(0)]],
                               device float4* x [[buffer(1)]],
                               constant NcDraftBatch& a [[buffer(2)]],
                               uint r [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]]) {
  const uint stride = a.K / 4;
  for (uint q = tid; q < stride; q += 256)
    x[r * stride + q] = src[a.src[r] * stride + q];
}

template<uint Rows>
static inline void nc_w8_batch_scan(device const float4* x, device const char4* w,
                                    device const half* scales, device NcWinner* parts,
                                    device const uint* ids, constant NcDraftBatch& a,
                                    threadgroup NcWinner* tmp, uint group, ushort sg, ushort lane) {
  NcWinner best[Rows];
  for (uint r = 0; r < Rows; ++r) best[r] = {0, 0xffffffffu};
  for (uint j = 0; j < 4; j += 2) {
    const uint i = group * 16 + sg * 4 + j;
    if (i >= a.N) break;
    const uint n0 = a.indexed ? ids[i] : i;
    const uint n1 = i + 1 < a.N ? (a.indexed ? ids[i+1] : i+1) : n0;
    float4 acc[2*Rows] = {};
    nc_w8_accumulate<Rows, true>(x, w, scales, a.K, n0, n1, lane, acc);
#pragma clang loop unroll(full)
    for (uint r = 0; r < Rows; ++r) {
      const float s0 = nc_w8_reduce(acc[2*r]);
      const float s1 = nc_w8_reduce(acc[2*r+1]);
      if (!lane) {
        best[r] = nc_best(best[r], nc_candidate(as_type<uint>(s0), n0));
        if (i+1 < a.N) best[r] = nc_best(best[r], nc_candidate(as_type<uint>(s1), n1));
      }
    }
  }
  if (!lane) for (uint r = 0; r < Rows; ++r) tmp[4*r+sg] = best[r];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && !lane) for (uint r = 0; r < Rows; ++r) {
    const uint t = 4*r;
    parts[r*((a.N+15)/16)+group] = nc_best(nc_best(tmp[t], tmp[t+1]), nc_best(tmp[t+2], tmp[t+3]));
  }
}

kernel void nc_w8_batch_head(device const float4* x [[buffer(0)]],
                             device const char4* w [[buffer(1)]],
                             device const half* scales [[buffer(2)]],
                             device NcWinner* parts [[buffer(3)]],
                             device const uint* ids [[buffer(4)]],
                             constant NcDraftBatch& a [[buffer(5)]],
                             uint group [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup NcWinner tmp[16];
  switch (a.count) {
    case 2: nc_w8_batch_scan<2>(x,w,scales,parts,ids,a,tmp,group,sg,lane); break;
    case 3: nc_w8_batch_scan<3>(x,w,scales,parts,ids,a,tmp,group,sg,lane); break;
    case 4: nc_w8_batch_scan<4>(x,w,scales,parts,ids,a,tmp,group,sg,lane); break;
  }
}

struct NcBatchDraftRng {
  NcDraftRng lanes[4];
  uint n_parts;
  uint stride;
  uint dst[4];
};

template<uint Rows>
static inline void nc_w8_batch_logits_scan(device const float4* x, device const char4* w,
                                           device const half* scales, device NcWinner* parts,
                                           device const uint* ids, device float* logits_out,
                                           constant NcDraftBatch& a, threadgroup NcWinner* tmp,
                                           uint group, ushort sg, ushort lane) {
  NcWinner best[Rows];
  for (uint r = 0; r < Rows; ++r) best[r] = {0, 0xffffffffu};
  const uint n_parts = (a.N + 15) / 16;
  for (uint j = 0; j < 4; j += 2) {
    const uint i = group * 16 + sg * 4 + j;
    if (i >= a.N) break;
    const uint n0 = a.indexed ? ids[i] : i;
    const uint n1 = i + 1 < a.N ? (a.indexed ? ids[i+1] : i+1) : n0;
    float4 acc[2*Rows] = {};
    nc_w8_accumulate<Rows, true>(x, w, scales, a.K, n0, n1, lane, acc);
#pragma clang loop unroll(full)
    for (uint r = 0; r < Rows; ++r) {
      const float s0 = nc_w8_reduce(acc[2*r]);
      const float s1 = nc_w8_reduce(acc[2*r+1]);
      if (!lane) {
        logits_out[r * a.N + i] = s0;
        best[r] = nc_best(best[r], nc_candidate(as_type<uint>(s0), n0));
        if (i+1 < a.N) {
          logits_out[r * a.N + i + 1] = s1;
          best[r] = nc_best(best[r], nc_candidate(as_type<uint>(s1), n1));
        }
      }
    }
  }
  if (!lane) for (uint r = 0; r < Rows; ++r) tmp[4*r+sg] = best[r];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && !lane) for (uint r = 0; r < Rows; ++r) {
    const uint t = 4*r;
    parts[r * n_parts + group] = nc_best(nc_best(tmp[t], tmp[t+1]), nc_best(tmp[t+2], tmp[t+3]));
  }
}

kernel void nc_w8_batch_logits(device const float4* x [[buffer(0)]],
                               device const char4* w [[buffer(1)]],
                               device const half* scales [[buffer(2)]],
                               device NcWinner* parts [[buffer(3)]],
                               device const uint* ids [[buffer(4)]],
                               device float* logits_out [[buffer(5)]],
                               constant NcDraftBatch& a [[buffer(6)]],
                               uint group [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup NcWinner tmp[16];
  switch (a.count) {
    case 2: nc_w8_batch_logits_scan<2>(x,w,scales,parts,ids,logits_out,a,tmp,group,sg,lane); break;
    case 3: nc_w8_batch_logits_scan<3>(x,w,scales,parts,ids,logits_out,a,tmp,group,sg,lane); break;
    case 4: nc_w8_batch_logits_scan<4>(x,w,scales,parts,ids,logits_out,a,tmp,group,sg,lane); break;
  }
}

kernel void nc_draft_batch_gumbel_max(device const NcWinner* parts [[buffer(0)]],
                                      device NcWinner* peaks [[buffer(1)]],
                                      constant NcBatchDraftRng& br [[buffer(2)]],
                                      uint r [[threadgroup_position_in_grid]],
                                      ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup NcWinner tmp_max[8];
  device const NcWinner* row = parts + r * br.n_parts;
  NcWinner mv{0, 0xffffffffu};
  for (uint i = tid; i < br.n_parts; i += 256) mv = nc_best(mv, row[i]);
  mv = nc_group_best(mv, tmp_max, tid);
  if (!tid) peaks[r] = mv;
}

kernel void nc_draft_batch_gumbel_part(device const float* logits [[buffer(0)]],
                                       device const uint* ids [[buffer(1)]],
                                       device const NcWinner* peaks [[buffer(2)]],
                                       device NcWinner* gparts [[buffer(3)]],
                                       constant NcBatchDraftRng& br [[buffer(4)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       ushort tid [[thread_index_in_threadgroup]]) {
  const uint group = tg.x, r = tg.y;
  const NcDraftRng rng = br.lanes[r];
  if (rng.inv_t <= 0.0f) {
    if (!tid) gparts[r * 32 + group] = NcWinner{0, 0xffffffffu};
    return;
  }
  threadgroup float tg_g[8];
  threadgroup uint tg_id[8];
  const NcWinner mv = peaks[r];
  const uint k = mv.key;
  const uint bits = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
  const float max_s = as_type<float>(bits) * rng.inv_t;
  const float cut = max(max_s + rng.min_p_log, max_s - 18.0f);
  device const float* row = logits + r * br.stride;
  float best_g = -INFINITY;
  uint best_id = 0xffffffffu;
  if (isfinite(max_s)) {
    for (uint i = group * 256 + tid; i < rng.count; i += 32 * 256) {
      const float s = row[i] * rng.inv_t;
      if (s >= cut) {
        const uint id = ids[i];
        const float g = s + nc_gumbel(rng.s0, rng.s1, rng.pos, id);
        if (g > best_g || (g == best_g && id < best_id)) { best_g = g; best_id = id; }
      }
    }
  }
  const float sm = simd_max(best_g);
  const uint si = simd_min(best_g == sm ? best_id : 0xffffffffu);
  if (!(tid & 31)) { tg_g[tid >> 5] = sm; tg_id[tid >> 5] = si; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32) {
    const float g = tg_g[tid & 7];
    const uint id = tg_id[tid & 7];
    const float gm = simd_max(g);
    const uint gi = simd_min(g == gm ? id : 0xffffffffu);
    if (!tid) gparts[r * 32 + group] = (gi != 0xffffffffu) ? nc_candidate(as_type<uint>(gm), gi) : NcWinner{0, 0xffffffffu};
  }
}

kernel void nc_draft_batch_gumbel_final(device const NcWinner* gparts [[buffer(0)]],
                                        device const NcWinner* peaks [[buffer(1)]],
                                        device uint* out_tokens [[buffer(2)]],
                                        constant NcBatchDraftRng& br [[buffer(3)]],
                                        uint r [[threadgroup_position_in_grid]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
  const NcWinner v = nc_simd_best(gparts[r * 32 + lane]);
  if (!lane) out_tokens[br.dst[r]] = (v.token != 0xffffffffu) ? v.token : peaks[r].token;
}

kernel void nc_w8_batch_final(device const NcWinner* parts [[buffer(0)]],
                              device uint* tokens [[buffer(1)]],
                              constant NcDraftBatch& a [[buffer(2)]],
                              uint r [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup NcWinner tmp[8];
  NcWinner v = {0, 0xffffffffu};
  const uint count = (a.N+15)/16;
  for (uint i = tid; i < count; i += 256) v = nc_best(v, parts[r*count+i]);
  v = nc_group_best(v, tmp, tid);
  if (!tid) tokens[a.dst[r]] = v.token;
}

#ifdef __METAL_VERSION__
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// 128 rows x 64 columns (32 with NC_W8_PF_OPT). Each SG owns 16 rows.
kernel void nc_w8_prefill(device const bfloat4* x [[buffer(0)]],
                          device const uint4* w [[buffer(1)]],
                          device const half2* scales [[buffer(2)]],
                          device float* y [[buffer(3)]],
                          constant NcBf16Args& a [[buffer(4)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint CH = 8, KC = 4;
#ifdef NC_W8_PF_OPT
  threadgroup bfloat4 Wt[1][KC][8][32];
  const uint rb = tg.y * CH + sg, row0 = rb * 16, col0 = tg.x * 32;
#else
  threadgroup bfloat4 Wt[2][KC][8][32];
  const uint rb = tg.y * CH + sg, row0 = rb * 16, col0 = tg.x * 64;
#endif
  const uint Mloc = row0 < a.M ? min(16u, a.M - row0) : 0;
  const uint G = a.K / 128;

  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto wb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto c0 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
#ifdef NC_W8_PF_OPT
  for (int i = 0; i < 16; ++i) c0[i] = 0.0f;
#else
  auto c1 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  for (int i = 0; i < 16; ++i) { c0[i] = 0.0f; c1[i] = 0.0f; }
#endif

#ifdef NC_W8_PF_PIPE
  // Eight lanes per column, one char4 per lane per K=32 step.
  // Reproduce OPT's scatter with the K step independent of the lane.
  const uint col = sg * 4 + (lane >> 3);
  const uint q = (col >> 3) + (lane & 4);
  const uint dst = 2 * (col & 3) + 4 * (col & 4) + (lane & 1) + 4 * (lane & 2);
  const size_t n = col0 + col;
  device const uint* words = (device const uint*)w + n * (a.K / 4) + (lane & 7);
  device const half* sc = (device const half*)scales + n * G * 2;
  uint ring[2];
  half scale;
  if (G) {
    ring[0] = words[0];
    ring[1] = words[8];
    scale = sc[0];
  }
#else
  // Four lanes cover one group of 64 signed bytes per uint4 load.
  // Each lane scatters its 16 bytes into four adjacent operand lanes.
#ifdef NC_W8_PF_OPT
  // SGs 0..3 stage K[0..63], SGs 4..7 stage K[64..127] for the same columns.
  const uint n = col0 + (sg & 3) * 8 + (lane >> 2);
  const uint side = sg >> 2, u0 = 2 * side + ((lane >> 1) & 1);
  const uint q = (sg & 3) + 4 * (lane & 1);
  const uint dst = ((lane >> 1) & 6) | (lane & 16);
  w += size_t(n) * (a.K / 16) + 4 * side + (lane & 3);
  device const half* sc = (device const half*)scales + size_t(n) * G * 2 + side;
  uint4 pending = w[0];
  half scale = sc[0];
#else
  const uint n = col0 + sg * 8 + (lane >> 2);
  const uint uf = sg >> 2, q = (sg & 3) + 4 * (lane & 1);
  const uint dst = ((lane >> 1) & 6) | (lane & 16);
  w += size_t(n) * (a.K / 16) + (lane & 3);
  scales += size_t(n) * G;
  uint4 pending[2] = {w[0], w[4]};
  half2 scale = scales[0];
#endif
#endif
  for (uint g = 0; g < G; ++g) {
#ifdef NC_W8_PF_PIPE
    if (g) threadgroup_barrier(mem_flags::mem_threadgroup);
    // Refill each slot two steps ahead. Steps 2 and 3 prime the next
    // tile before publishing this one, including for inactive row groups.
    #pragma unroll
    for (uint pair = 0; pair < 2; ++pair) {
      const uint next = 2 * g + pair + 1;
      const bool refill = next < 2 * G;
      const float s = float(scale);
      #pragma unroll
      for (uint j = 0; j < 2; ++j) {
        const float4 bytes = float4(as_type<char4>(ring[j]));
        if (refill) ring[j] = words[16 * next + 8 * j];
        Wt[0][2 * pair + j][q][dst] = bfloat4(bytes * s);
      }
      if (refill) scale = sc[next];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#else
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef NC_W8_PF_OPT
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
      const float4 bytes = float4(as_type<char4>(pending[j]));
      Wt[0][u0][q][dst + (j & 1) + 4 * (j & 2)] = bfloat4(bytes * float(scale));
    }
#else
    #pragma unroll
    for (uint b = 0; b < 2; ++b) {
      const uint u = 2 * b + ((lane >> 1) & 1);
      #pragma unroll
      for (uint j = 0; j < 4; ++j) {
        const float4 bytes = float4(as_type<char4>(pending[b][j]));
        Wt[uf][u][q][dst + (j & 1) + 4 * (j & 2)] = bfloat4(bytes * float(scale[b]));
      }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Inactive row groups still stage weights and participate in both barriers.
    if (g + 1 < G) {
      w += 8;
#ifdef NC_W8_PF_OPT
      pending = w[0];
      scale = sc[2 * (g + 1)];
#else
      pending[0] = w[0];
      pending[1] = w[4];
      scale = scales[g + 1];
#endif
    }
#endif
    if (!Mloc) continue;
    for (uint u = 0; u < KC; ++u) {
      const uint ks = g * KC + u;
      const device bfloat4* xp = x + ((size_t(rb) * (a.K / 32) + ks) * 32 + lane) * 4;
      for (int j = 0; j < 4; ++j) {
        const bfloat4 v = xp[j];
        xa[4*j] = v.x; xa[4*j+1] = v.y; xa[4*j+2] = v.z; xa[4*j+3] = v.w;
      }
      for (int j = 0; j < 8; ++j) {
        const bfloat4 v = Wt[0][u][j][lane];
        wb[4*j] = v.x; wb[4*j+1] = v.y; wb[4*j+2] = v.z; wb[4*j+3] = v.w;
      }
      op.run(xa, wb, c0);
#ifndef NC_W8_PF_OPT
      for (int j = 0; j < 8; ++j) {
        const bfloat4 v = Wt[1][u][j][lane];
        wb[4*j] = v.x; wb[4*j+1] = v.y; wb[4*j+2] = v.z; wb[4*j+3] = v.w;
      }
      op.run(xa, wb, c1);
#endif
    }
  }
  const uint m0 = ((lane >> 1) & 3) + 4 * (lane >> 4);
  const uint n0 = col0 + 4 * (lane & 1) + (lane & 8);
  for (int i = 0; i < 16; ++i) {
    const uint m = m0 + 8 * ((i >> 2) & 1);
    if (m < Mloc) {
      const uint col = n0 + (i & 3) + 16 * (i >> 3);
      const size_t off = size_t(row0 + m) * a.N + col;
      if (a.fp32) {
        y[off] = c0[i];
#ifndef NC_W8_PF_OPT
        y[off + 32] = c1[i];
#endif
      } else {
        ((device bfloat*)y)[off] = bfloat(c0[i]);
#ifndef NC_W8_PF_OPT
        ((device bfloat*)y)[off + 32] = bfloat(c1[i]);
#endif
      }
    }
  }
}

#ifdef NC_W8_PF_I8
#include "nemochonk_relu_regs.metal"
// Packed W8 and cached MX projections. frag_q8 packs a signed byte per BF16 and one float per 64.
// Stage two groups at once using the same right-operand scatter as PF_OPT.
template<typename Out, bool Fused>
kernel void nc_pf_i8(device const char4* x [[buffer(0)]],
                        device const uint4* w [[buffer(1)]],
                        device const half* scales [[buffer(2)]],
                        device Out* y [[buffer(3)]],
                        device const float* xs [[buffer(4)]],
                        constant NcBf16Args& a [[buffer(5)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup char4 wt[2][4][8][32];
  threadgroup half st[2][2][32];
  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto wb = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto c = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), int32_t>();
  float acc[16] = {};
  const uint rb = tg.y * 8 + sg, col0 = tg.x * 32, groups = a.K / 64;
  const uint row = rb * 16 + ((lane >> 1) & 3) + 4 * (lane >> 4);
  const uint n0 = 4 * (lane & 1) + (lane & 8);
  const uint col = (sg & 3) * 8 + (lane >> 2), side = sg >> 2;
  const uint u0 = 2 * side + ((lane >> 1) & 1);
  const uint q = (sg & 3) + 4 * (lane & 1);
  const uint dst = ((lane >> 1) & 6) | (lane & 16);
  const size_t base = size_t(col0 + col) * groups + side;
  w += 4 * base + (lane & 3);
  uint4 pending = w[0];
  half scale = scales[base];
  for (uint g = 0; g < groups; g += 2) {
    const uint bank = (g >> 1) & 1;
    if (!(lane & 3)) st[bank][side][col] = scale;
    #pragma unroll
    for (uint j = 0; j < 4; ++j)
      wt[bank][u0][q][dst + (j & 1) + 4 * (j & 2)] = as_type<char4>(pending[j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g + 2 < groups) {
      pending = w[4 * (g + 2)];
      scale = scales[base + g + 2];
    }
    // Inactive SIMD groups still publish their portion of every tile.
    if (rb * 16 >= a.M) continue;
    #pragma unroll
    for (uint b = 0; b < 2; ++b) {
      for (int i = 0; i < 16; ++i) c[i] = 0;
      #pragma unroll
      for (uint u = 2 * b; u < 2 * b + 2; ++u) {
        const size_t ks = size_t(rb) * (a.K / 32) + 2 * g + u;
        for (uint j = 0; j < 4; ++j) {
          const char4 v = x[(ks * 32 + lane) * 4 + j];
          xa[4*j] = v.x; xa[4*j+1] = v.y; xa[4*j+2] = v.z; xa[4*j+3] = v.w;
        }
        for (uint j = 0; j < 8; ++j) {
          const char4 v = wt[bank][u][j][lane];
          wb[4*j] = v.x; wb[4*j+1] = v.y; wb[4*j+2] = v.z; wb[4*j+3] = v.w;
        }
        op.run(xa, wb, c);
      }
      const float s0 = row < a.M ? xs[row * groups + g + b] : 0.0f;
      const float s1 = row + 8 < a.M ? xs[(row + 8) * groups + g + b] : 0.0f;
      #pragma unroll
      for (uint i = 0; i < 16; ++i) {
        const uint n = n0 + (i & 3) + 16 * (i >> 3);
        const float sw = float(st[bank][b][n]);
        acc[i] = fma(float(c[i]), sw * ((i & 4) ? s1 : s0), acc[i]);
      }
    }
  }
  if constexpr (Fused) {
    const uint row0 = rb * 16;
    if (row0 < a.M)
      nc_relu2_mxfp8_regs(acc, col0, a.M - row0, row0, n0, row - row0,
                          (device bfloat4*)y, a.N);
  } else {
    for (uint i = 0; i < 16; ++i) {
      const uint m = row + 8 * ((i >> 2) & 1);
      const uint n = col0 + n0 + (i & 3) + 16 * (i >> 3);
      if (m < a.M) y[size_t(m) * a.N + n] = Out(acc[i]);
    }
  }
}

// Keep the compact WQKV/ogate store statically typed as in Wave 2.
#define NC_PF_ENTRY(NAME, TYPE, FUSED) \
  template [[host_name(#NAME)]] kernel void nc_pf_i8<TYPE, FUSED>( \
    device const char4*, device const uint4*, device const half*, device TYPE*, \
    device const float*, constant NcBf16Args&, uint2, ushort, ushort);
NC_PF_ENTRY(nc_w8_pf_i8, bfloat, false)
NC_PF_ENTRY(nc_pf_i8_float, float, false)
NC_PF_ENTRY(nc_pf_i8_relu, bfloat, true)
#undef NC_PF_ENTRY
#endif
