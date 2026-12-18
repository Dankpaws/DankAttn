// GDP symmetric W8, group size 64. Buffers: X, row-major signed bytes
// [N,K], row-major half scales [N,K/64], FP32 Y, NcBf16Args.
// N % 4 == K % 128 == 0. Decode/verify launch 128 threads, grid (N/4,ceil(M/4))
// except M=5 uses one row tile. Prefill consumes the existing BF16 frag.
static inline float4 nc_w8_input(device const float4* x, uint m, uint q, uint stride) {
  return x[m * stride + q];
}

static inline float4 nc_w8_input(device const bfloat4* x, uint m, uint q, uint stride) {
  return float4(x[frag_off(m, q * 4, stride * 4) / 4]);
}

template<uint Rows, typename X>
static inline float nc_w8_tile(device const X* x, device const char4* w,
                               device const half* scales, device float* y,
                               constant NcBf16Args& a, uint m, uint n, ushort lane) {
  const uint stride = a.K / 4;
  float4 acc[Rows] = {};
  // Physical lane == logical quartet. Each step reads 128 contiguous
  // bytes and two scales. Dequantize once in FP32 for all live rows.
  for (uint q = lane; q < stride; q += 32) {
    const uint i = n * stride + q;
    const float4 weight = float4(w[i]) * float(scales[i / 16]);
#pragma clang loop unroll(full)
    for (uint r = 0; r < Rows; ++r)
      acc[r] = fma(nc_w8_input(x, m + r, q, stride), weight, acc[r]);
  }
  float first_row = 0;
#pragma clang loop unroll(full)
  for (uint r = 0; r < Rows; ++r) {
    float s = (acc[r].x + acc[r].y) + (acc[r].z + acc[r].w);
    // Same logical reduction as nc_bf16_tile, without its lane permutation.
#pragma clang loop unroll(full)
    for (ushort mask = 16; mask; mask >>= 1) s += simd_shuffle_xor(s, mask);
    if (!r) first_row = s;
    if (y && !lane) y[(m + r) * a.N + n] = a.fp32 ? s : float(bfloat(s));
  }
  return first_row;
}

template<typename X>
static inline void nc_w8_rows(device const X* x, device const char4* w,
                              device const half* scales, device float* y,
                              constant NcBf16Args& a, uint m, uint n, ushort lane) {
  switch (a.M - m) {
    case 1: nc_w8_tile<1>(x, w, scales, y, a, m, n, lane); break;
    case 2: nc_w8_tile<2>(x, w, scales, y, a, m, n, lane); break;
    case 3: nc_w8_tile<3>(x, w, scales, y, a, m, n, lane); break;
    default: nc_w8_tile<4>(x, w, scales, y, a, m, n, lane); break;
  }
}

kernel void nc_w8_mm(device const float4* x [[buffer(0)]],
                     device const char4* w [[buffer(1)]],
                     device const half* scales [[buffer(2)]],
                     device float* y [[buffer(3)]],
                     constant NcBf16Args& a [[buffer(4)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
  nc_w8_tile<1>(x, w, scales, y, a, 0, tg.x * 4 + sg, lane);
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
  nc_w8_tile<5>(x, w, scales, y, a, 0, tg.x * 4 + sg, lane);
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
  for (uint j = 0; j < 4; ++j) {
    uint n = group * 16 + sg * 4 + j;
    if constexpr (Indexed) {
      if (n >= a.N) break;
      n = ids[n];
    }
    const float s = nc_w8_tile<1>(x, w, scales, nullptr, a, 0, n, lane);
    if (!lane) best = nc_head_merge(best, nc_candidate(as_type<uint>(s), n));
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

#ifdef __METAL_VERSION__
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// 128 rows x 64 columns. Each SIMD group computes two 16x32 fragments.
kernel void nc_w8_prefill(device const bfloat4* x [[buffer(0)]],
                          device const uint2* w [[buffer(1)]],
                          device const half* scales [[buffer(2)]],
                          device float* y [[buffer(3)]],
                          constant NcBf16Args& a [[buffer(4)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint CH = 8, KC = 2;
  threadgroup bfloat4 Wt[2][KC][8][32];
  const uint rb = tg.y * CH + sg, row0 = rb * 16, col0 = tg.x * 64;
  const uint Mloc = row0 < a.M ? min(16u, a.M - row0) : 0;
  const uint G = a.K / 64;

  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto wb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto c0 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  auto c1 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  for (int i = 0; i < 16; ++i) { c0[i] = 0.0f; c1[i] = 0.0f; }

  // Four lanes per weight row. Split each 8-byte load into adjacent
  // right-operand lanes, with quartets 4..7 covering the upper 16 K.
  const uint n = col0 + sg * 8 + (lane >> 2);
  const uint uf = sg >> 2, q = (sg & 3) + 2 * (lane & 2);
  const uint dst = ((lane >> 1) & 6) | ((lane & 1) << 3) | (lane & 16);
  w += size_t(n) * (a.K / 8) + (lane & 3);
  scales += size_t(n) * G;
  uint2 pending[KC] = {w[0], w[4]};
  half scale = scales[0];
  for (uint g = 0; g < G; ++g) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint u = 0; u < KC; ++u) {
      Wt[uf][u][q][dst] = bfloat4(float4(as_type<char4>(pending[u].x)) * float(scale));
      Wt[uf][u][q][dst + 1] = bfloat4(float4(as_type<char4>(pending[u].y)) * float(scale));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Inactive row groups still stage weights and participate in both barriers.
    if (g + 1 < G) {
      w += 8;
      pending[0] = w[0];
      pending[1] = w[4];
      scale = scales[g + 1];
    }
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
      for (int j = 0; j < 8; ++j) {
        const bfloat4 v = Wt[1][u][j][lane];
        wb[4*j] = v.x; wb[4*j+1] = v.y; wb[4*j+2] = v.z; wb[4*j+3] = v.w;
      }
      op.run(xa, wb, c1);
    }
  }
  const uint m0 = ((lane >> 1) & 3) + 4 * (lane >> 4);
  const uint n0 = col0 + 4 * (lane & 1) + (lane & 8);
  for (int i = 0; i < 16; ++i) {
    const uint m = m0 + 8 * ((i >> 2) & 1);
    if (m < Mloc) {
      const uint col = n0 + (i & 3) + 16 * (i >> 3);
      const size_t off = size_t(row0 + m) * a.N + col;
      y[off] = a.fp32 ? c0[i] : float(bfloat(c0[i]));
      y[off + 32] = a.fp32 ? c1[i] : float(bfloat(c1[i]));
    }
  }
}
