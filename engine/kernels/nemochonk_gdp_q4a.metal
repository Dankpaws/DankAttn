// Native asymmetric 4-bit GDP matvec & low-register multi-row verify (group size 64).
// Unpacks 1 float4 of nibbles at a time across Rows, keeping peak live registers minimal,
// and shares x loads + x-group sums across paired output columns for M=1..4.
// Exact same per-quarter dot/sum & SIMD reduction order for M=1 and M=2..16 -> 0.000e+00 parity.

static inline float nc_q4a_reduce(float v) {
#pragma clang loop unroll(full)
  for (ushort mask = 16; mask; mask >>= 1) v += simd_shuffle_xor(v, mask);
  return v;
}

static inline float4 nc_q4a_unpack4(uint b16) {
  return float4(float(b16 & 15u), float((b16 >> 4) & 15u),
                float((b16 >> 8) & 15u), float((b16 >> 12) & 15u));
}

static inline float nc_sum4(float4 v) {
  return (v.x + v.y) + (v.z + v.w);
}

// Single-column low-register tile: only 1 float4 of q and 1 float4 of x live at a time.
template<uint Rows>
static inline void nc_q4a_tile(device const float4* x,
                               device const uint2* w,
                               device const half2* meta,
                               device float* y,
                               constant NcBf16Args& a,
                               uint m, uint n, ushort lane) {
  const uint xstride = a.K / 4;
  const uint wstride = a.K / 16;
  const uint mstride = a.K / 64;
  device const uint2* wr = w + size_t(n) * wstride;
  device const half2* mr = meta + size_t(n) * mstride;
  const uint g0 = lane >> 2;
  const uint sub = lane & 3;
  float acc[Rows] = {};
  const uint steps = a.K / 512;
  for (uint s = 0; s < steps; ++s) {
    const uint g = s * 8 + g0;
    const uint2 packed = wr[g * 4 + sub];
    const half2 scz = mr[g];
    const uint xbase = g * 16 + sub * 4;
    float dq[Rows] = {};
    float sx[Rows] = {};
    const uint parts[4] = {packed.x, packed.x >> 16, packed.y, packed.y >> 16};
#pragma clang loop unroll(full)
    for (uint qk = 0; qk < 4; ++qk) {
      const float4 qv = nc_q4a_unpack4(parts[qk]);
#pragma clang loop unroll(full)
      for (uint r = 0; r < Rows; ++r) {
        const float4 xv = x[size_t(m + r) * xstride + xbase + qk];
        dq[r] += dot(xv, qv);
        sx[r] += nc_sum4(xv);
      }
    }
    const float sc = float(scz.x), zp = float(scz.y);
#pragma clang loop unroll(full)
    for (uint r = 0; r < Rows; ++r)
      acc[r] = fma(dq[r], sc, fma(sx[r], zp, acc[r]));
  }
#pragma clang loop unroll(full)
  for (uint r = 0; r < Rows; ++r) {
    const float v = nc_q4a_reduce(acc[r]);
    if (!lane) y[(m + r) * a.N + n] = a.fp32 ? v : float(bfloat(v));
  }
}

// Paired-column low-register tile: shares x loads AND x-group sums across 2 output columns.
// Exact same per-row arithmetic & reduction order as nc_q4a_tile<Rows>.
template<uint Rows>
static inline void nc_q4a_tile_pair(device const float4* x,
                                    device const uint2* w,
                                    device const half2* meta,
                                    device float* y,
                                    constant NcBf16Args& a,
                                    uint m, uint n0, ushort lane) {
  const bool paired = n0 + 1 < a.N;
  const uint n1 = paired ? n0 + 1 : n0;
  const uint xstride = a.K / 4;
  const uint wstride = a.K / 16;
  const uint mstride = a.K / 64;
  device const uint2* w0 = w + size_t(n0) * wstride;
  device const uint2* w1 = w + size_t(n1) * wstride;
  device const half2* m0 = meta + size_t(n0) * mstride;
  device const half2* m1 = meta + size_t(n1) * mstride;
  const uint g0 = lane >> 2;
  const uint sub = lane & 3;
  float acc0[Rows] = {};
  float acc1[Rows] = {};
  const uint steps = a.K / 512;
  for (uint s = 0; s < steps; ++s) {
    const uint g = s * 8 + g0;
    const uint idx = g * 4 + sub;
    const uint2 p0 = w0[idx];
    const uint2 p1 = w1[idx];
    const half2 scz0 = m0[g];
    const half2 scz1 = m1[g];
    const uint xbase = g * 16 + sub * 4;
    float dq0[Rows] = {}, dq1[Rows] = {}, sx[Rows] = {};
    const uint a_parts[4] = {p0.x, p0.x >> 16, p0.y, p0.y >> 16};
    const uint b_parts[4] = {p1.x, p1.x >> 16, p1.y, p1.y >> 16};
#pragma clang loop unroll(full)
    for (uint qk = 0; qk < 4; ++qk) {
      const float4 qv0 = nc_q4a_unpack4(a_parts[qk]);
      const float4 qv1 = nc_q4a_unpack4(b_parts[qk]);
#pragma clang loop unroll(full)
      for (uint r = 0; r < Rows; ++r) {
        const float4 xv = x[size_t(m + r) * xstride + xbase + qk];
        dq0[r] += dot(xv, qv0);
        dq1[r] += dot(xv, qv1);
        sx[r] += nc_sum4(xv);
      }
    }
    const float sc0 = float(scz0.x), zp0 = float(scz0.y);
    const float sc1 = float(scz1.x), zp1 = float(scz1.y);
#pragma clang loop unroll(full)
    for (uint r = 0; r < Rows; ++r) {
      acc0[r] = fma(dq0[r], sc0, fma(sx[r], zp0, acc0[r]));
      acc1[r] = fma(dq1[r], sc1, fma(sx[r], zp1, acc1[r]));
    }
  }
#pragma clang loop unroll(full)
  for (uint r = 0; r < Rows; ++r) {
    const float v0 = nc_q4a_reduce(acc0[r]);
    const float v1 = nc_q4a_reduce(acc1[r]);
    if (!lane) {
      y[(m + r) * a.N + n0] = a.fp32 ? v0 : float(bfloat(v0));
      if (paired) y[(m + r) * a.N + n1] = a.fp32 ? v1 : float(bfloat(v1));
    }
  }
}

kernel void nc_q4a_mm_pair(device const float4* x [[buffer(0)]],
                           device const uint2* w [[buffer(1)]],
                           device const half2* meta [[buffer(2)]],
                           device float* y [[buffer(3)]],
                           constant NcBf16Args& a [[buffer(4)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
  const uint n0 = tg.x * 8 + sg * 2;
  if (n0 >= a.N) return;
  nc_q4a_tile_pair<1>(x, w, meta, y, a, 0, n0, lane);
}

kernel void nc_q4a_mm_1row(device const float4* x [[buffer(0)]],
                           device const uint2* w [[buffer(1)]],
                           device const half2* meta [[buffer(2)]],
                           device float* y [[buffer(3)]],
                           constant NcBf16Args& a [[buffer(4)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 4 + sg;
  if (n >= a.N) return;
  nc_q4a_tile<1>(x, w, meta, y, a, 0, n, lane);
}

// Paired-column verify for M=2..4 (covers MTP3 M=4, B=2, B=4)
kernel void nc_q4a_verify(device const float4* x [[buffer(0)]],
                          device const uint2* w [[buffer(1)]],
                          device const half2* meta [[buffer(2)]],
                          device float* y [[buffer(3)]],
                          constant NcBf16Args& a [[buffer(4)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
  const uint m = tg.y * 4, n0 = tg.x * 8 + sg * 2;
  if (n0 >= a.N) return;
  switch (a.M - m) {
    case 1: nc_q4a_tile_pair<1>(x, w, meta, y, a, m, n0, lane); break;
    case 2: nc_q4a_tile_pair<2>(x, w, meta, y, a, m, n0, lane); break;
    case 3: nc_q4a_tile_pair<3>(x, w, meta, y, a, m, n0, lane); break;
    default: nc_q4a_tile_pair<4>(x, w, meta, y, a, m, n0, lane); break;
  }
}
