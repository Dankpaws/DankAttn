// Native mx4 fragments. Lane bits 0 and 3 select a K quartet, the
// remaining bits select one of eight rows. Each byte pairs rows n,n+8.
// One lookup per byte gives both output columns. Every E2M1 value
// (including negative zero) is exact in half. Widen before the FP32 dot.
#ifdef __METAL_VERSION__
typedef half2 NcMx4Pair;
#else
struct NcMx4Pair { float x, y; };
#endif
#define NC_MX4_ROW(h) \
  NcMx4Pair(0.f,h), NcMx4Pair(.5f,h), NcMx4Pair(1.f,h), NcMx4Pair(1.5f,h), \
  NcMx4Pair(2.f,h), NcMx4Pair(3.f,h), NcMx4Pair(4.f,h), NcMx4Pair(6.f,h), \
  NcMx4Pair(-0.f,h), NcMx4Pair(-.5f,h), NcMx4Pair(-1.f,h), NcMx4Pair(-1.5f,h), \
  NcMx4Pair(-2.f,h), NcMx4Pair(-3.f,h), NcMx4Pair(-4.f,h), NcMx4Pair(-6.f,h)
constant NcMx4Pair nc_mx4_pairs[256] = {
  NC_MX4_ROW(0.f), NC_MX4_ROW(.5f), NC_MX4_ROW(1.f), NC_MX4_ROW(1.5f),
  NC_MX4_ROW(2.f), NC_MX4_ROW(3.f), NC_MX4_ROW(4.f), NC_MX4_ROW(6.f),
  NC_MX4_ROW(-0.f), NC_MX4_ROW(-.5f), NC_MX4_ROW(-1.f), NC_MX4_ROW(-1.5f),
  NC_MX4_ROW(-2.f), NC_MX4_ROW(-3.f), NC_MX4_ROW(-4.f), NC_MX4_ROW(-6.f)
};
#undef NC_MX4_ROW

struct NcMx4Quartets {
  NcMx4Pair a, b, c, d;
};

static inline NcMx4Quartets nc_mx4_unpack(uint w) {
  return {nc_mx4_pairs[w & 255], nc_mx4_pairs[(w >> 8) & 255],
          nc_mx4_pairs[(w >> 16) & 255], nc_mx4_pairs[w >> 24]};
}

#ifdef NC_MX4_TGLUT
static inline NcMx4Quartets nc_mx4_unpack_tg(uint w, threadgroup const NcMx4Pair* lut) {
  return {lut[w & 255], lut[(w >> 8) & 255],
          lut[(w >> 16) & 255], lut[w >> 24]};
}
#endif

static inline float4 nc_mx4_quartet(NcMx4Quartets q, uint high) {
  return high ? float4(q.a.y, q.b.y, q.c.y, q.d.y)
              : float4(q.a.x, q.b.x, q.c.x, q.d.x);
}

static inline float4 nc_mx4_quartet(uint w) {
  return nc_mx4_quartet(nc_mx4_unpack(w), 0);
}

// Defined later in nemochonk.metal.
static inline bfloat nc_quant_value(float v, thread float& scale, thread uchar& code);

static inline void nc_mx4_store(device float* y, uint row, uint col, uint N, float v) {
  y[row * N + col] = v;
}

// The final join gives one SIMD group a complete 32-column MX block.
// Quantize once after the FP32 clamp and square, as in prefill.
static inline void nc_mx4_store(device bfloat* frag, uint row, uint col, uint N, float v) {
  const float t = 16.0f * tanh(v / 16.0f);
  const float h = max(0.0f, t);
  const float u = h * h;
  float scale;
  uchar code;
  frag[frag_off(row, col, N)] = nc_quant_value(u, scale, code);
}

// Rows only controls register reuse. Every token sees the same K stripes,
// lane tree and final join, even when the planner permutes its compact row.
template<uint Rows, bool Down, bool Single = false, typename Out>
static inline void nc_mx4_tile(device const uint4* w, device const uchar* scales,
                              device const bfloat4* x, device Out* y,
                              device const uint* rlist, constant NcMx4Args& a,
                              threadgroup float* part, uint row, uint col, ushort sg, ushort lane) {
  const uint n = ((lane >> 1) & 3) + 4 * (lane >> 4);
  const uint k = 4 * (lane & 1) + (lane & 8);
  uint base[Rows];
  float acc[Rows][4] = {};
#pragma clang loop unroll(full)
  for (uint r = 0; r < Rows; ++r)
    base[r] = frag_off(Down ? row + r : (Single ? 0 : rlist[row + r]), k, a.K) / 4;

  // Each 32-wide stripe spans 32 uint4s, 32 scales and 128 bfloat4s.
  // Walk every fourth stripe and share its unpacked weights across Rows.
  w += lane;
  // Both expert widths are multiples of 256. Decode two consecutive
  // iterations per trip (3 trips for W1, 16 for W2), in stripe order.
  const uint step = Single ? 256 : 128;
#pragma clang loop unroll(disable)
  for (uint block = 0; block < a.K; block += step) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < step; i += 128) {
      const uint stripe = block + i + sg * 32;
      const uint4 v = w[stripe];
      float scale[4];
#ifdef __METAL_VERSION__
      // Load the 32 UE8M0 bytes once per SIMD group. Four K lanes
      // consume the same scale for each output column.
      const float own = as_type<float>(uint(scales[stripe + lane]) << 23);
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4; ++j)
        scale[j] = simd_shuffle(own, ushort(n + 8 * j));
#else
      for (uint j = 0; j < 4; ++j)
        scale[j] = as_type<float>(uint(scales[stripe + n + 8 * j]) << 23);
#endif
      if (Rows <= 2) {
        // Keep only one column pair unpacked at a time on the common path.
        float4 lo[Rows], hi[Rows];
#pragma clang loop unroll(full)
        for (uint r = 0; r < Rows; ++r) {
          lo[r] = float4(x[base[r] + stripe * 4]);
          hi[r] = float4(x[base[r] + stripe * 4 + 2]);
        }
#pragma clang loop unroll(full)
        for (uint p = 0; p < 2; ++p) {
          const NcMx4Quartets a0 = nc_mx4_unpack(v[p]), a1 = nc_mx4_unpack(v[p + 2]);
#pragma clang loop unroll(full)
          for (uint h = 0; h < 2; ++h) {
            const uint j = 2 * p + h;
            const float4 u = nc_mx4_quartet(a0, h), t = nc_mx4_quartet(a1, h);
#pragma clang loop unroll(full)
            for (uint r = 0; r < Rows; ++r)
              acc[r][j] = fma(dot(u, lo[r]) + dot(t, hi[r]), scale[j], acc[r][j]);
          }
        }
      } else {
        // Reuse 16 packed half2 weights across rows instead of keeping
        // up to 40 FP32 activations live across columns.
        NcMx4Quartets q[4];
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) q[j] = nc_mx4_unpack(v[j]);
#pragma clang loop unroll(full)
        for (uint r = 0; r < Rows; ++r) {
          const float4 lo = float4(x[base[r] + stripe * 4]);
          const float4 hi = float4(x[base[r] + stripe * 4 + 2]);
#pragma clang loop unroll(full)
          for (uint j = 0; j < 4; ++j) {
            const float4 u = nc_mx4_quartet(q[j / 2], j & 1);
            const float4 t = nc_mx4_quartet(q[2 + j / 2], j & 1);
            acc[r][j] = fma(dot(u, lo) + dot(t, hi), scale[j], acc[r][j]);
          }
        }
      }
    }
  }
#pragma clang loop unroll(full)
  for (uint r = 0; r < Rows; ++r) {
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
      float v = acc[r][j];
      v += simd_shuffle_xor(v, 1);
      v += simd_shuffle_xor(v, 8);
      if (!k) part[(r * 4 + sg) * 32 + n + 8 * j] = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  for (uint r = sg; r < Rows; r += 4) {
    threadgroup const float* p = part + r * 128 + lane;
    const float v = (p[0] + p[32]) + (p[64] + p[96]);
    nc_mx4_store(y, row + r, col + lane, a.N, v);
  }
}

// With one token the router emits ten distinct slots in rank order.
// W1 always reads token zero, W2 reads the corresponding compact row.
kernel void nc_mxfp4_moe_single(device const uint4* w [[buffer(0)]],
                                device const uchar* scales [[buffer(1)]],
                                device const bfloat4* x [[buffer(2)]],
                                device float* y [[buffer(3)]],
                                device const uint* slots [[buffer(4)]],
                                constant NcMx4Args& a [[buffer(5)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[4 * 32];
  const uint offset = (slots[tg.y] * (a.N / 32) + tg.x) * a.K;
  nc_mx4_tile<1, true, true>(w + offset, scales + offset, x, y,
                             nullptr, a, part, tg.y, tg.x * 32, sg, lane);
}

kernel void nc_mxfp4_moe_single_relu_frag(
    device const uint4* w [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const bfloat4* x [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    device const uint* slots [[buffer(4)]],
    constant NcMx4Args& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[4 * 32];
  const uint offset = (slots[tg.y] * (a.N / 32) + tg.x) * a.K;
  nc_mx4_tile<1, false, true>(w + offset, scales + offset, x, y,
                             nullptr, a, part, tg.y, tg.x * 32, sg, lane);
}

// Stage just the packed stripe. Delay LUT expansion and scale conversion
// until consumption so the next stripe has no live FP32 intermediates.
struct NcMx4Stage {
  uint4 weights;
  uchar scale[4];
};

static inline NcMx4Stage nc_mx4_load_stage(device const uint4* w,
                                           device const uchar* scales, uint stripe) {
  return {w[stripe], {scales[stripe], scales[stripe + 8],
                      scales[stripe + 16], scales[stripe + 24]}};
}

static inline void nc_mx4_consume(NcMx4Stage cur, device const bfloat4* x,
                                   thread float* acc
#ifdef NC_MX4_TGLUT
                                   , threadgroup const NcMx4Pair* lut
#endif
                                   ) {
  const float4 lo = float4(x[0]), hi = float4(x[2]);
#pragma clang loop unroll(full)
  for (uint p = 0; p < 2; ++p) {
#ifdef NC_MX4_TGLUT
    const NcMx4Quartets a0 = nc_mx4_unpack_tg(cur.weights[p], lut);
    const NcMx4Quartets a1 = nc_mx4_unpack_tg(cur.weights[p + 2], lut);
#else
    const NcMx4Quartets a0 = nc_mx4_unpack(cur.weights[p]);
    const NcMx4Quartets a1 = nc_mx4_unpack(cur.weights[p + 2]);
#endif
#pragma clang loop unroll(full)
    for (uint h = 0; h < 2; ++h) {
      const uint j = 2 * p + h;
      const float4 u = nc_mx4_quartet(a0, h), t = nc_mx4_quartet(a1, h);
      const float scale = as_type<float>(uint(cur.scale[j]) << 23);
      acc[j] = fma(dot(u, lo) + dot(t, hi), scale, acc[j]);
    }
  }
}

template<bool Down, typename Out>
static inline void nc_mx4_single_pipe(device const uint4* w, device const uchar* scales,
                                      device const bfloat4* x, device Out* y,
                                      device const uint* slots, constant NcMx4Args& a,
                                      threadgroup float* part, uint2 tg, ushort sg, ushort lane
#ifdef NC_MX4_TGLUT
, threadgroup NcMx4Pair* lut
#endif
) {
  const uint offset = (slots[tg.y] * (a.N / 32) + tg.x) * a.K;
  const uint n = ((lane >> 1) & 3) + 4 * (lane >> 4);
  const uint k = 4 * (lane & 1) + (lane & 8);
  w += offset + lane;
  scales += offset + n;
  x += frag_off(Down ? tg.y : 0, k, a.K) / 4;
#ifdef NC_MX4_TGLUT
  const ushort tid = sg * 32 + lane;
  lut[tid] = nc_mx4_pairs[tid];
  lut[tid + 128] = nc_mx4_pairs[tid + 128];
  threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
  float acc[4] = {};
  uint stripe = sg * 32;
  NcMx4Stage cur = nc_mx4_load_stage(w, scales, stripe);
  // Issue the next independent loads before the current LUT lookups.
  // Drain separately so even the last expert never reads past K.
#pragma clang loop unroll(disable)
  for (; stripe + 128 < a.K; stripe += 128) {
    const NcMx4Stage next = nc_mx4_load_stage(w, scales, stripe + 128);
#ifdef NC_MX4_TGLUT
    nc_mx4_consume(cur, x + stripe * 4, acc, lut);
#else
    nc_mx4_consume(cur, x + stripe * 4, acc);
#endif
    cur = next;
  }
#ifdef NC_MX4_TGLUT
  nc_mx4_consume(cur, x + stripe * 4, acc, lut);
#else
  nc_mx4_consume(cur, x + stripe * 4, acc);
#endif

#pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j) {
    float v = acc[j];
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 8);
    if (!k) part[sg * 32 + n + 8 * j] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    threadgroup const float* p = part + lane;
    const float v = (p[0] + p[32]) + (p[64] + p[96]);
    nc_mx4_store(y, tg.y, tg.x * 32 + lane, a.N, v);
  }
}

kernel void nc_mxfp4_moe_single_pipe(
    device const uint4* w [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const bfloat4* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    device const uint* slots [[buffer(4)]],
    constant NcMx4Args& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[4 * 32];
#ifdef NC_MX4_TGLUT
  threadgroup NcMx4Pair lut[256];
  nc_mx4_single_pipe<true>(w, scales, x, y, slots, a, part, tg, sg, lane, lut);
#else
  nc_mx4_single_pipe<true>(w, scales, x, y, slots, a, part, tg, sg, lane);
#endif
}

kernel void nc_mxfp4_moe_single_relu_frag_pipe(
    device const uint4* w [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const bfloat4* x [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    device const uint* slots [[buffer(4)]],
    constant NcMx4Args& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[4 * 32];
#ifdef NC_MX4_TGLUT
  threadgroup NcMx4Pair lut[256];
  nc_mx4_single_pipe<false>(w, scales, x, y, slots, a, part, tg, sg, lane, lut);
#else
  nc_mx4_single_pipe<false>(w, scales, x, y, slots, a, part, tg, sg, lane);
#endif
}

// Shared by the router and both expert projections.
static inline uint nc_mx4_tile_rows(uint M) {
  return (M == 5 || M == 6) ? M : 4u;
}

#ifdef NC_MX4_GRP_PIPE
template<bool Down, typename Out>
static inline void nc_mx4_pipe_one(device const uint4* w, device const uchar* scales,
                                   device const bfloat4* x, device Out* y,
                                   uint in_row, uint out_row, uint col, constant NcMx4Args& a,
                                   threadgroup float* part, ushort sg, ushort lane
#ifdef NC_MX4_TGLUT
                                   , threadgroup NcMx4Pair* lut
#endif
) {
  const uint n = ((lane >> 1) & 3) + 4 * (lane >> 4);
  const uint k = 4 * (lane & 1) + (lane & 8);
  w += lane;
  scales += n;
  x += frag_off(in_row, k, a.K) / 4;
#ifdef NC_MX4_TGLUT
  const ushort tid = sg * 32 + lane;
  lut[tid] = nc_mx4_pairs[tid];
  lut[tid + 128] = nc_mx4_pairs[tid + 128];
  threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
  float acc[4] = {};
  uint stripe = sg * 32;
  NcMx4Stage cur = nc_mx4_load_stage(w, scales, stripe);
#pragma clang loop unroll(disable)
  for (; stripe + 128 < a.K; stripe += 128) {
    const NcMx4Stage next = nc_mx4_load_stage(w, scales, stripe + 128);
#ifdef NC_MX4_TGLUT
    nc_mx4_consume(cur, x + stripe * 4, acc, lut);
#else
    nc_mx4_consume(cur, x + stripe * 4, acc);
#endif
    cur = next;
  }
#ifdef NC_MX4_TGLUT
  nc_mx4_consume(cur, x + stripe * 4, acc, lut);
#else
  nc_mx4_consume(cur, x + stripe * 4, acc);
#endif
#pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j) {
    float v = acc[j];
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 8);
    if (!k) part[sg * 32 + n + 8 * j] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    threadgroup const float* p = part + lane;
    const float v = (p[0] + p[32]) + (p[64] + p[96]);
    nc_mx4_store(y, out_row, col + lane, a.N, v);
  }
}
#endif

#ifdef NC_MX4_GRP_PIPE_MULTI
template<uint Rows>
static inline void nc_mx4_consume_multi(NcMx4Stage cur, device const bfloat4* x,
                                        thread const uint* base, uint stripe,
                                        thread float (*acc)[4]
#ifdef NC_MX4_TGLUT
                                        , threadgroup const NcMx4Pair* lut
#endif
) {
  float scale[4];
#pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j)
    scale[j] = as_type<float>(uint(cur.scale[j]) << 23);
  if constexpr (Rows <= 2) {
    float4 lo[Rows], hi[Rows];
#pragma clang loop unroll(full)
    for (uint r = 0; r < Rows; ++r) {
      lo[r] = float4(x[base[r] + stripe * 4]);
      hi[r] = float4(x[base[r] + stripe * 4 + 2]);
    }
#pragma clang loop unroll(full)
    for (uint p = 0; p < 2; ++p) {
#ifdef NC_MX4_TGLUT
      const NcMx4Quartets a0 = nc_mx4_unpack_tg(cur.weights[p], lut);
      const NcMx4Quartets a1 = nc_mx4_unpack_tg(cur.weights[p + 2], lut);
#else
      const NcMx4Quartets a0 = nc_mx4_unpack(cur.weights[p]);
      const NcMx4Quartets a1 = nc_mx4_unpack(cur.weights[p + 2]);
#endif
#pragma clang loop unroll(full)
      for (uint h = 0; h < 2; ++h) {
        const uint j = 2 * p + h;
        const float4 u = nc_mx4_quartet(a0, h), t = nc_mx4_quartet(a1, h);
#pragma clang loop unroll(full)
        for (uint r = 0; r < Rows; ++r)
          acc[r][j] = fma(dot(u, lo[r]) + dot(t, hi[r]), scale[j], acc[r][j]);
      }
    }
  } else {
    NcMx4Quartets q[4];
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
#ifdef NC_MX4_TGLUT
      q[j] = nc_mx4_unpack_tg(cur.weights[j], lut);
#else
      q[j] = nc_mx4_unpack(cur.weights[j]);
#endif
    }
#pragma clang loop unroll(full)
    for (uint r = 0; r < Rows; ++r) {
      const float4 lo = float4(x[base[r] + stripe * 4]);
      const float4 hi = float4(x[base[r] + stripe * 4 + 2]);
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4; ++j) {
        const float4 u = nc_mx4_quartet(q[j / 2], j & 1);
        const float4 t = nc_mx4_quartet(q[2 + j / 2], j & 1);
        acc[r][j] = fma(dot(u, lo) + dot(t, hi), scale[j], acc[r][j]);
      }
    }
  }
}

template<uint Rows, bool Down, typename Out>
static inline void nc_mx4_pipe_tile(device const uint4* w, device const uchar* scales,
                                    device const bfloat4* x, device Out* y,
                                    device const uint* rlist, constant NcMx4Args& a,
                                    threadgroup float* part, uint row, uint col,
                                    ushort sg, ushort lane
#ifdef NC_MX4_TGLUT
                                    , threadgroup NcMx4Pair* lut
#endif
) {
  const uint n = ((lane >> 1) & 3) + 4 * (lane >> 4);
  const uint k = 4 * (lane & 1) + (lane & 8);
  uint base[Rows];
  float acc[Rows][4] = {};
#pragma clang loop unroll(full)
  for (uint r = 0; r < Rows; ++r)
    base[r] = frag_off(Down ? row + r : rlist[row + r], k, a.K) / 4;
  w += lane;
  scales += n;
#ifdef NC_MX4_TGLUT
  const ushort tid = sg * 32 + lane;
  lut[tid] = nc_mx4_pairs[tid];
  lut[tid + 128] = nc_mx4_pairs[tid + 128];
  threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
  uint stripe = sg * 32;
  NcMx4Stage cur = nc_mx4_load_stage(w, scales, stripe);
#pragma clang loop unroll(disable)
  for (; stripe + 128 < a.K; stripe += 128) {
    const NcMx4Stage next = nc_mx4_load_stage(w, scales, stripe + 128);
#ifdef NC_MX4_TGLUT
    nc_mx4_consume_multi<Rows>(cur, x, base, stripe, acc, lut);
#else
    nc_mx4_consume_multi<Rows>(cur, x, base, stripe, acc);
#endif
    cur = next;
  }
#ifdef NC_MX4_TGLUT
  nc_mx4_consume_multi<Rows>(cur, x, base, stripe, acc, lut);
#else
  nc_mx4_consume_multi<Rows>(cur, x, base, stripe, acc);
#endif
#pragma clang loop unroll(full)
  for (uint r = 0; r < Rows; ++r) {
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
      float v = acc[r][j];
      v += simd_shuffle_xor(v, 1);
      v += simd_shuffle_xor(v, 8);
      if (!k) part[(r * 4 + sg) * 32 + n + 8 * j] = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  for (uint r = sg; r < Rows; r += 4) {
    threadgroup const float* p = part + r * 128 + lane;
    const float v = (p[0] + p[32]) + (p[64] + p[96]);
    nc_mx4_store(y, row + r, col + lane, a.N, v);
  }
}
#endif

template<bool Down, typename Out>
static inline void nc_mx4_mm(device const uint4* w, device const uchar* scales,
                             device const bfloat4* x, device Out* y, device const uint* slots,
                             device const uint* roff, device const uint* rcnt,
                             device const uint* rlist, device const uint* wtile,
                             constant NcMx4Args& a, threadgroup float* part,
                             uint2 tg, ushort sg, ushort lane
#if defined(NC_MX4_GRP_PIPE) && defined(NC_MX4_TGLUT)
                             , threadgroup NcMx4Pair* lut
#endif
) {
  // Each token visits an expert at most once. For M <= 6 every active
  // expert has exactly one tile, so tile and slot prefixes coincide.
  const uint tr = nc_mx4_tile_rows(a.M);
  const uint tile = a.M <= tr ? tg.y << 16 : wtile[tg.y];
  const uint z = tile >> 16, start = (tile & 65535) * tr;
  const uint row = roff[z] + start;
  // Each N fragment occupies K uint4s and K UE8M0 bytes.
  const uint offset = (slots[z] * (a.N / 32) + tg.x) * a.K;
  w += offset;
  scales += offset;
  const uint col = tg.x * 32;
  // Remaining expert rows may span several tiles. Only write this slice.
  const uint rem = rcnt[z] - start;
  switch (rem < tr ? rem : tr) {
    case 1:
#ifdef NC_MX4_GRP_PIPE
#ifdef NC_MX4_TGLUT
      nc_mx4_pipe_one<Down>(w, scales, x, y, Down ? row : rlist[row], row, col, a, part, sg, lane, lut);
#else
      nc_mx4_pipe_one<Down>(w, scales, x, y, Down ? row : rlist[row], row, col, a, part, sg, lane);
#endif
#else
      nc_mx4_tile<1, Down>(w, scales, x, y, rlist, a, part, row, col, sg, lane);
#endif
      break;
    case 2:
#if defined(NC_MX4_GRP_PIPE_MULTI) && defined(NC_MX4_GRP_PIPE)
#ifdef NC_MX4_TGLUT
      nc_mx4_pipe_tile<2, Down>(w, scales, x, y, rlist, a, part, row, col, sg, lane, lut);
#else
      nc_mx4_pipe_tile<2, Down>(w, scales, x, y, rlist, a, part, row, col, sg, lane);
#endif
#else
      nc_mx4_tile<2, Down>(w, scales, x, y, rlist, a, part, row, col, sg, lane);
#endif
      break;
    case 3:
#if defined(NC_MX4_GRP_PIPE_MULTI) && defined(NC_MX4_GRP_PIPE)
#ifdef NC_MX4_TGLUT
      nc_mx4_pipe_tile<3, Down>(w, scales, x, y, rlist, a, part, row, col, sg, lane, lut);
#else
      nc_mx4_pipe_tile<3, Down>(w, scales, x, y, rlist, a, part, row, col, sg, lane);
#endif
#else
      nc_mx4_tile<3, Down>(w, scales, x, y, rlist, a, part, row, col, sg, lane);
#endif
      break;
    case 4:
#if defined(NC_MX4_GRP_PIPE_MULTI) && defined(NC_MX4_GRP_PIPE)
#ifdef NC_MX4_TGLUT
      nc_mx4_pipe_tile<4, Down>(w, scales, x, y, rlist, a, part, row, col, sg, lane, lut);
#else
      nc_mx4_pipe_tile<4, Down>(w, scales, x, y, rlist, a, part, row, col, sg, lane);
#endif
#else
      nc_mx4_tile<4, Down>(w, scales, x, y, rlist, a, part, row, col, sg, lane);
#endif
      break;
    case 5: nc_mx4_tile<5, Down>(w, scales, x, y, rlist, a, part, row, col, sg, lane); break;
    case 6: nc_mx4_tile<6, Down>(w, scales, x, y, rlist, a, part, row, col, sg, lane); break;
  }
}

kernel void nc_mxfp4_moe_mm(device const uint4* w [[buffer(0)]],
                            device const uchar* scales [[buffer(1)]],
                            device const bfloat4* x [[buffer(2)]],
                            device float* y [[buffer(3)]],
                            device const uint* slots [[buffer(4)]],
                            device const uint* roff [[buffer(5)]],
                            device const uint* rcnt [[buffer(6)]],
                            device const uint* rlist [[buffer(7)]],
                            device const uint* wtile [[buffer(8)]],
                            constant NcMx4Args& a [[buffer(9)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[6 * 4 * 32];
#if defined(NC_MX4_GRP_PIPE) && defined(NC_MX4_TGLUT)
  threadgroup NcMx4Pair lut[256];
  nc_mx4_mm<true>(w, scales, x, y, slots, roff, rcnt, rlist, wtile, a, part, tg, sg, lane, lut);
#else
  nc_mx4_mm<true>(w, scales, x, y, slots, roff, rcnt, rlist, wtile, a, part, tg, sg, lane);
#endif
}

kernel void nc_mxfp4_moe_mm_relu_frag(
    device const uint4* w [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const bfloat4* x [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    device const uint* slots [[buffer(4)]],
    device const uint* roff [[buffer(5)]],
    device const uint* rcnt [[buffer(6)]],
    device const uint* rlist [[buffer(7)]],
    device const uint* wtile [[buffer(8)]],
    constant NcMx4Args& a [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[6 * 4 * 32];
#if defined(NC_MX4_GRP_PIPE) && defined(NC_MX4_TGLUT)
  threadgroup NcMx4Pair lut[256];
  nc_mx4_mm<false>(w, scales, x, y, slots, roff, rcnt, rlist, wtile, a, part, tg, sg, lane, lut);
#else
  nc_mx4_mm<false>(w, scales, x, y, slots, roff, rcnt, rlist, wtile, a, part, tg, sg, lane);
#endif
}
