// E4M3FN as in mm2's decode_fp8_e4m3. Normal exponents need a bias
// adjustment of 127-7. The subnormal step is exactly 2^-9.
static inline float nc_mx_decode(uint b) {
  const uint mag = b & 127u;
  const float v = mag < 8 ? float(mag) * (1.0f / 512.0f)
                          : as_type<float>((mag + 960u) << 20);
  return (b & 128u) ? -v : v;
}

static inline float4 nc_mx_unpack(uint w) {
  return float4(nc_mx_decode(w), nc_mx_decode(w >> 8),
                nc_mx_decode(w >> 16), nc_mx_decode(w >> 24));
}

#ifdef NC_MX_LUT_PIPE
static inline float4 nc_mx_unpack_lut(uint w, threadgroup const half* lut) {
  return float4(float(lut[w & 255u]), float(lut[(w >> 8) & 255u]),
                float(lut[(w >> 16) & 255u]), float(lut[(w >> 24) & 255u]));
}

template<uint Rows>
static inline void nc_mx_tile_lut(device const bfloat4* x, device const uint4* w,
                                  device const uchar* scales, device float* y,
                                  constant NcMxArgs& a, uint m, uint group, ushort lane,
                                  threadgroup const half* lut) {
  const uint nf = group / 8, col = group & 7;
  const uint wl = (col & 3) * 2 + (col & 4) * 4 + (lane & 1) + (lane & 2) * 4;
  const uint steps = a.K / 32;
  float acc[Rows][4] = {};
  uint ks = lane / 4;
  if (ks < steps) {
    uint tile = nf * steps + ks;
    uint4 lo = w[(tile * 32 + wl) * 2];
    uint4 hi = w[(tile * 32 + wl) * 2 + 1];
    for (; ks + 8 < steps; ks += 8) {
      const uint ntile = nf * steps + ks + 8;
      const uint4 nlo = w[(ntile * 32 + wl) * 2];
      const uint4 nhi = w[(ntile * 32 + wl) * 2 + 1];
      float4 x0[Rows], x1[Rows];
#pragma clang loop unroll(full)
      for (uint r = 0; r < Rows; ++r) {
        const uint q = frag_off(m + r, ks * 32 + (lane & 3) * 4, a.K) / 4;
        x0[r] = float4(x[q]);
        x1[r] = float4(x[q + 2]);
      }
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4; ++j) {
        const float scale = as_type<float>(uint(scales[tile * 32 + col + 8 * j]) << 23);
        const float4 a0 = nc_mx_unpack_lut(lo[j], lut), a1 = nc_mx_unpack_lut(hi[j], lut);
#pragma clang loop unroll(full)
        for (uint r = 0; r < Rows; ++r) {
          const float v = dot(x0[r], a0) + dot(x1[r], a1);
          acc[r][j] = fma(v, scale, acc[r][j]);
        }
      }
      tile = ntile; lo = nlo; hi = nhi;
    }
    float4 x0[Rows], x1[Rows];
#pragma clang loop unroll(full)
    for (uint r = 0; r < Rows; ++r) {
      const uint q = frag_off(m + r, ks * 32 + (lane & 3) * 4, a.K) / 4;
      x0[r] = float4(x[q]);
      x1[r] = float4(x[q + 2]);
    }
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
      const float scale = as_type<float>(uint(scales[tile * 32 + col + 8 * j]) << 23);
      const float4 a0 = nc_mx_unpack_lut(lo[j], lut), a1 = nc_mx_unpack_lut(hi[j], lut);
#pragma clang loop unroll(full)
      for (uint r = 0; r < Rows; ++r) {
        const float v = dot(x0[r], a0) + dot(x1[r], a1);
        acc[r][j] = fma(v, scale, acc[r][j]);
      }
    }
  }
#pragma clang loop unroll(full)
  for (uint r = 0; r < Rows; ++r) {
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
      float s = acc[r][j];
#pragma clang loop unroll(full)
      for (ushort mask = 16; mask; mask >>= 1) s += simd_shuffle_xor(s, mask);
      if (!lane) y[(m + r) * a.N + nf * 32 + col + 8 * j] = s;
    }
  }
}

static inline void nc_mx_fill_lut128(threadgroup half* lut, ushort tid) {
  lut[tid] = half(nc_mx_decode(tid));
  lut[tid + 128] = half(nc_mx_decode(tid + 128));
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void nc_mxfp8_mm_m1(device const bfloat4* x [[buffer(0)]],
                           device const uint4* w [[buffer(1)]],
                           device const uchar* scales [[buffer(2)]],
                           device float* y [[buffer(3)]],
                           constant NcMxArgs& a [[buffer(4)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup half lut[256];
  nc_mx_fill_lut128(lut, tid);
  nc_mx_tile_lut<1>(x, w, scales, y, a, 0, tg.x * 4 + sg, lane, lut);
}

kernel void nc_mxfp8_mm(device const bfloat4* x [[buffer(0)]],
                        device const uint4* w [[buffer(1)]],
                        device const uchar* scales [[buffer(2)]],
                        device float* y [[buffer(3)]],
                        constant NcMxArgs& a [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]],
                        ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup half lut[256];
  nc_mx_fill_lut128(lut, tid);
  const uint m = tg.y * 4, group = tg.x * 4 + sg;
  switch (a.M - m) {
    case 1: nc_mx_tile_lut<1>(x, w, scales, y, a, m, group, lane, lut); break;
    case 2: nc_mx_tile_lut<2>(x, w, scales, y, a, m, group, lane, lut); break;
    case 3: nc_mx_tile_lut<3>(x, w, scales, y, a, m, group, lane, lut); break;
    default: nc_mx_tile_lut<4>(x, w, scales, y, a, m, group, lane, lut); break;
  }
}

kernel void nc_mxfp8_mm_five(device const bfloat4* x [[buffer(0)]],
                             device const uint4* w [[buffer(1)]],
                             device const uchar* scales [[buffer(2)]],
                             device float* y [[buffer(3)]],
                             constant NcMxArgs& a [[buffer(4)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]],
                             ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup half lut[256];
  nc_mx_fill_lut128(lut, tid);
  nc_mx_tile_lut<5>(x, w, scales, y, a, tg.y * 5, tg.x * 4 + sg, lane, lut);
}

kernel void nc_mxfp8_mm_six(device const bfloat4* x [[buffer(0)]],
                            device const uint4* w [[buffer(1)]],
                            device const uchar* scales [[buffer(2)]],
                            device float* y [[buffer(3)]],
                            constant NcMxArgs& a [[buffer(4)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]],
                            ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup half lut[256];
  nc_mx_fill_lut128(lut, tid);
  nc_mx_tile_lut<6>(x, w, scales, y, a, tg.y * 6, tg.x * 4 + sg, lane, lut);
}

kernel void nc_mxfp8_mm_eight(device const bfloat4* x [[buffer(0)]],
                              device const uint4* w [[buffer(1)]],
                              device const uchar* scales [[buffer(2)]],
                              device float* y [[buffer(3)]],
                              constant NcMxArgs& a [[buffer(4)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]],
                              ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup half lut[256];
  nc_mx_fill_lut128(lut, tid);
  nc_mx_tile_lut<8>(x, w, scales, y, a, tg.y * 8, tg.x * 4 + sg, lane, lut);
}

kernel void nc_mxfp8_mm_thirteen(device const bfloat4* x [[buffer(0)]],
                                 device const uint4* w [[buffer(1)]],
                                 device const uchar* scales [[buffer(2)]],
                                 device float* y [[buffer(3)]],
                                 constant NcMxArgs& a [[buffer(4)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]],
                                 ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup half lut[256];
  nc_mx_fill_lut128(lut, tid);
  if (tg.y == 0) nc_mx_tile_lut<8>(x, w, scales, y, a, 0, tg.x * 4 + sg, lane, lut);
  else nc_mx_tile_lut<5>(x, w, scales, y, a, 8, tg.x * 4 + sg, lane, lut);
}

static inline void nc_mx_rows8_lut(device const bfloat4* x, device const uint4* w,
                                   device const uchar* scales, device float* y,
                                   constant NcMxArgs& a, uint m, uint group, ushort lane,
                                   threadgroup const half* lut) {
  switch (a.M - m) {
    case 1: nc_mx_tile_lut<1>(x, w, scales, y, a, m, group, lane, lut); break;
    case 2: nc_mx_tile_lut<2>(x, w, scales, y, a, m, group, lane, lut); break;
    case 3: nc_mx_tile_lut<3>(x, w, scales, y, a, m, group, lane, lut); break;
    case 4: nc_mx_tile_lut<4>(x, w, scales, y, a, m, group, lane, lut); break;
    case 5: nc_mx_tile_lut<5>(x, w, scales, y, a, m, group, lane, lut); break;
    case 6: nc_mx_tile_lut<6>(x, w, scales, y, a, m, group, lane, lut); break;
    case 7: nc_mx_tile_lut<7>(x, w, scales, y, a, m, group, lane, lut); break;
    default: nc_mx_tile_lut<8>(x, w, scales, y, a, m, group, lane, lut); break;
  }
}

kernel void nc_mxfp8_mm_rows8(device const bfloat4* x [[buffer(0)]],
                              device const uint4* w [[buffer(1)]],
                              device const uchar* scales [[buffer(2)]],
                              device float* y [[buffer(3)]],
                              constant NcMxArgs& a [[buffer(4)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]],
                              ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup half lut[256];
  nc_mx_fill_lut128(lut, tid);
  nc_mx_rows8_lut(x, w, scales, y, a, tg.y * 8, tg.x * 4 + sg, lane, lut);
}
#else
// One SIMD group owns n + {0,8,16,24}. Each quartet of threads reads
// one K step, in two adjacent-lane pairs (64 bytes per pair). The four
// native lanes differ in bits 0 and 3, selecting K offsets 0,4,8,12.
// The second uint4 holds the same columns at K+16.
template<uint Rows>
static inline void nc_mx_tile(device const bfloat4* x, device const uint4* w,
                              device const uchar* scales, device float* y,
                              constant NcMxArgs& a, uint m, uint group, ushort lane) {
  const uint nf = group / 8, col = group & 7;
  const uint wl = (col & 3) * 2 + (col & 4) * 4 + (lane & 1) + (lane & 2) * 4;
  const uint steps = a.K / 32;
  float acc[Rows][4] = {};
  for (uint ks = lane / 4; ks < steps; ks += 8) {
    const uint tile = nf * steps + ks;
    const uint4 lo = w[(tile * 32 + wl) * 2];
    const uint4 hi = w[(tile * 32 + wl) * 2 + 1];
    float4 x0[Rows], x1[Rows];
#pragma clang loop unroll(full)
    for (uint r = 0; r < Rows; ++r) {
      const uint q = frag_off(m + r, ks * 32 + (lane & 3) * 4, a.K) / 4;
      x0[r] = float4(x[q]);
      x1[r] = float4(x[q + 2]);
    }
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
      const float scale = as_type<float>(uint(scales[tile * 32 + col + 8 * j]) << 23);
      const float4 a0 = nc_mx_unpack(lo[j]), a1 = nc_mx_unpack(hi[j]);
#pragma clang loop unroll(full)
      for (uint r = 0; r < Rows; ++r) {
        const float v = dot(x0[r], a0) + dot(x1[r], a1);
        acc[r][j] = fma(v, scale, acc[r][j]);
      }
    }
  }
#pragma clang loop unroll(full)
  for (uint r = 0; r < Rows; ++r) {
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
      float s = acc[r][j];
#pragma clang loop unroll(full)
      for (ushort mask = 16; mask; mask >>= 1) s += simd_shuffle_xor(s, mask);
      if (!lane) y[(m + r) * a.N + nf * 32 + col + 8 * j] = s;
    }
  }
}

// Keep multi-row register requirements out of single-token decode.
// Two independent SIMD groups cover eight output columns per threadgroup.
kernel void nc_mxfp8_mm_m1(device const bfloat4* x [[buffer(0)]],
                           device const uint4* w [[buffer(1)]],
                           device const uchar* scales [[buffer(2)]],
                           device float* y [[buffer(3)]],
                           constant NcMxArgs& a [[buffer(4)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
  nc_mx_tile<1>(x, w, scales, y, a, 0, tg.x * 2 + sg, lane);
}

kernel void nc_mxfp8_mm(device const bfloat4* x [[buffer(0)]],
                        device const uint4* w [[buffer(1)]],
                        device const uchar* scales [[buffer(2)]],
                        device float* y [[buffer(3)]],
                        constant NcMxArgs& a [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
  const uint m = tg.y * 4, group = tg.x * 4 + sg;
  switch (a.M - m) {
    case 1: nc_mx_tile<1>(x, w, scales, y, a, m, group, lane); break;
    case 2: nc_mx_tile<2>(x, w, scales, y, a, m, group, lane); break;
    case 3: nc_mx_tile<3>(x, w, scales, y, a, m, group, lane); break;
    default: nc_mx_tile<4>(x, w, scales, y, a, m, group, lane); break;
  }
}

kernel void nc_mxfp8_mm_five(device const bfloat4* x [[buffer(0)]],
                        device const uint4* w [[buffer(1)]],
                        device const uchar* scales [[buffer(2)]],
                        device float* y [[buffer(3)]],
                        constant NcMxArgs& a [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
  nc_mx_tile<5>(x, w, scales, y, a, tg.y * 5, tg.x * 4 + sg, lane);
}

kernel void nc_mxfp8_mm_six(device const bfloat4* x [[buffer(0)]],
                        device const uint4* w [[buffer(1)]],
                        device const uchar* scales [[buffer(2)]],
                        device float* y [[buffer(3)]],
                        constant NcMxArgs& a [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
  nc_mx_tile<6>(x, w, scales, y, a, tg.y * 6, tg.x * 4 + sg, lane);
}

kernel void nc_mxfp8_mm_eight(device const bfloat4* x [[buffer(0)]],
                        device const uint4* w [[buffer(1)]],
                        device const uchar* scales [[buffer(2)]],
                        device float* y [[buffer(3)]],
                        constant NcMxArgs& a [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
  nc_mx_tile<8>(x, w, scales, y, a, tg.y * 8, tg.x * 4 + sg, lane);
}

kernel void nc_mxfp8_mm_thirteen(device const bfloat4* x [[buffer(0)]],
                        device const uint4* w [[buffer(1)]],
                        device const uchar* scales [[buffer(2)]],
                        device float* y [[buffer(3)]],
                        constant NcMxArgs& a [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
  if (tg.y == 0) nc_mx_tile<8>(x, w, scales, y, a, 0, tg.x * 4 + sg, lane);
  else nc_mx_tile<5>(x, w, scales, y, a, 8, tg.x * 4 + sg, lane);
}

static inline void nc_mx_rows8(device const bfloat4* x, device const uint4* w,
                               device const uchar* scales, device float* y,
                               constant NcMxArgs& a, uint m, uint group, ushort lane) {
  switch (a.M - m) {
    case 1: nc_mx_tile<1>(x, w, scales, y, a, m, group, lane); break;
    case 2: nc_mx_tile<2>(x, w, scales, y, a, m, group, lane); break;
    case 3: nc_mx_tile<3>(x, w, scales, y, a, m, group, lane); break;
    case 4: nc_mx_tile<4>(x, w, scales, y, a, m, group, lane); break;
    case 5: nc_mx_tile<5>(x, w, scales, y, a, m, group, lane); break;
    case 6: nc_mx_tile<6>(x, w, scales, y, a, m, group, lane); break;
    case 7: nc_mx_tile<7>(x, w, scales, y, a, m, group, lane); break;
    default: nc_mx_tile<8>(x, w, scales, y, a, m, group, lane); break;
  }
}

kernel void nc_mxfp8_mm_rows8(device const bfloat4* x [[buffer(0)]],
                              device const uint4* w [[buffer(1)]],
                              device const uchar* scales [[buffer(2)]],
                              device float* y [[buffer(3)]],
                              constant NcMxArgs& a [[buffer(4)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
  nc_mx_rows8(x, w, scales, y, a, tg.y * 8, tg.x * 4 + sg, lane);
}

#endif
