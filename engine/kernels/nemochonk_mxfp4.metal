// Native mx4 fragments. Lane bits 0 and 3 select a K quartet, the
// remaining bits select one of eight rows. Each byte pairs rows n,n+8.
constant float nc_e2m1[16] = {
    0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6
};

static inline float4 nc_mx4_quartet(uint w) {
  return float4(nc_e2m1[w & 15], nc_e2m1[(w >> 8) & 15],
                nc_e2m1[(w >> 16) & 15], nc_e2m1[(w >> 24) & 15]);
}

// Rows only controls register reuse. Every token sees the same K stripes,
// lane tree and final join, even when the planner permutes its compact row.
template<uint Rows, bool Single = false>
static inline void nc_mx4_tile(device const uint4* w, device const uchar* scales,
                              device const bfloat4* x, device float* y,
                              device const uint* rlist, constant NcMx4Args& a,
                              threadgroup float* part, uint row, ushort sg, ushort lane) {
  const uint n = ((lane >> 1) & 3) + 4 * (lane >> 4);
  const uint k = 4 * (lane & 1) + (lane & 8);
  uint base[Rows];
  float acc[Rows][4] = {};
#pragma clang loop unroll(full)
  for (uint r = 0; r < Rows; ++r)
    base[r] = frag_off(a.down ? row + r : (Single ? 0 : rlist[row + r]), k, a.K) / 4;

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
  if (sg < Rows) {
    threadgroup const float* p = part + sg * 128 + lane;
    const float v = (p[0] + p[32]) + (p[64] + p[96]);
    y[(row + sg) * a.N + lane] = a.down ? v : float(bfloat(v));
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
  nc_mx4_tile<1, true>(w + offset, scales + offset, x, y + tg.x * 32,
                      nullptr, a, part, tg.y, sg, lane);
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
  threadgroup float part[4 * 4 * 32];
  // Each token visits an expert at most once. For M <= 4 every active
  // expert has exactly one tile, so tile and slot prefixes coincide.
  const uint tile = a.M <= 4 ? tg.y << 16 : wtile[tg.y];
  const uint z = tile >> 16, start = (tile & 65535) * 4;
  const uint row = roff[z] + start;
  // Each N fragment occupies K uint4s and K UE8M0 bytes.
  const uint offset = (slots[z] * (a.N / 32) + tg.x) * a.K;
  w += offset;
  scales += offset;
  y += tg.x * 32;
  switch (rcnt[z] - start) {
    case 1: nc_mx4_tile<1>(w, scales, x, y, rlist, a, part, row, sg, lane); break;
    case 2: nc_mx4_tile<2>(w, scales, x, y, rlist, a, part, row, sg, lane); break;
    case 3: nc_mx4_tile<3>(w, scales, x, y, rlist, a, part, row, sg, lane); break;
    default: nc_mx4_tile<4>(w, scales, x, y, rlist, a, part, row, sg, lane); break;
  }
}
