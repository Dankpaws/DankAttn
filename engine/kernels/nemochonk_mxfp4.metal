// Native mx4 fragments. Lane bits 0 and 3 select a K quartet, the
// remaining bits select one of eight rows. Each byte pairs rows n,n+8.
constant float nc_e2m1[16] = {
    0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6
};

static inline float4 nc_mx4_quartet(uint w) {
  return float4(nc_e2m1[w & 15], nc_e2m1[(w >> 8) & 15],
                nc_e2m1[(w >> 16) & 15], nc_e2m1[(w >> 24) & 15]);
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
  scales += n;
  for (uint stripe = sg * 32; stripe < a.K; stripe += 128) {
    const uint4 v = w[stripe];
    float4 lo[Rows], hi[Rows];
#pragma clang loop unroll(full)
    for (uint r = 0; r < Rows; ++r) {
      lo[r] = float4(x[base[r] + stripe * 4]);
      hi[r] = float4(x[base[r] + stripe * 4 + 2]);
    }
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
      const uint shift = (j & 1) * 4;
      const float4 u = nc_mx4_quartet(v[j / 2] >> shift);
      const float4 t = nc_mx4_quartet(v[2 + j / 2] >> shift);
      const float s = as_type<float>(uint(scales[stripe + 8 * j]) << 23);
#pragma clang loop unroll(full)
      for (uint r = 0; r < Rows; ++r)
        acc[r][j] = fma(dot(u, lo[r]) + dot(t, hi[r]), s, acc[r][j]);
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

template<bool Down, typename Out>
static inline void nc_mx4_mm(device const uint4* w, device const uchar* scales,
                             device const bfloat4* x, device Out* y, device const uint* slots,
                             device const uint* roff, device const uint* rcnt,
                             device const uint* rlist, device const uint* wtile,
                             constant NcMx4Args& a, threadgroup float* part,
                             uint2 tg, ushort sg, ushort lane) {
  // Each token visits an expert at most once. For M <= 5 every active
  // expert has exactly one tile, so tile and slot prefixes coincide.
  const uint tr = a.M == 5 ? 5u : 4u;
  const uint tile = a.M <= 5 ? tg.y << 16 : wtile[tg.y];
  const uint z = tile >> 16, start = (tile & 65535) * tr;
  const uint row = roff[z] + start;
  // Each N fragment occupies K uint4s and K UE8M0 bytes.
  const uint offset = (slots[z] * (a.N / 32) + tg.x) * a.K;
  w += offset;
  scales += offset;
  const uint col = tg.x * 32;
  const uint rem = rcnt[z] - start;
  if (a.M == 5 && rem >= 5) {
    nc_mx4_tile<5, Down>(w, scales, x, y, rlist, a, part, row, col, sg, lane);
  } else {
    switch (rem) {
      case 1: nc_mx4_tile<1, Down>(w, scales, x, y, rlist, a, part, row, col, sg, lane); break;
      case 2: nc_mx4_tile<2, Down>(w, scales, x, y, rlist, a, part, row, col, sg, lane); break;
      case 3: nc_mx4_tile<3, Down>(w, scales, x, y, rlist, a, part, row, col, sg, lane); break;
      default: nc_mx4_tile<4, Down>(w, scales, x, y, rlist, a, part, row, col, sg, lane); break;
    }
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
  threadgroup float part[5 * 4 * 32];
  nc_mx4_mm<true>(w, scales, x, y, slots, roff, rcnt, rlist, wtile, a, part, tg, sg, lane);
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
  threadgroup float part[5 * 4 * 32];
  nc_mx4_mm<false>(w, scales, x, y, slots, roff, rcnt, rlist, wtile, a, part, tg, sg, lane);
}
