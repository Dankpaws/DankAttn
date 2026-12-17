// Decode only. All producers supply BF16-rounded values in FP32 rows.
// Lane l owns quartets l, l+32, ... for every M. Rows only changes reuse.
template<uint Rows>
static inline void nc_bf16_tile(device const float4* x, device const bfloat4* w,
                               device float* y, constant NcBf16Args& a,
                               uint m, uint n, ushort lane) {
  const uint stride = a.K / 4;
  float4 acc[Rows] = {};
#pragma clang loop unroll_count(4)
  for (uint q = lane; q < stride; q += 32) {
    const float4 weight = float4(w[n * stride + q]);
#pragma clang loop unroll(full)
    for (uint r = 0; r < Rows; ++r)
      acc[r] = fma(x[(m + r) * stride + q], weight, acc[r]);
  }
#pragma clang loop unroll(full)
  for (uint r = 0; r < Rows; ++r) {
    float s = (acc[r].x + acc[r].y) + (acc[r].z + acc[r].w);
#pragma clang loop unroll(full)
    for (ushort mask = 16; mask; mask >>= 1) s += simd_shuffle_xor(s, mask);
    if (!lane) y[(m + r) * a.N + n] = a.logits ? s : float(bfloat(s));
  }
}

kernel void nc_bf16_mm(device const float4* x [[buffer(0)]],
                       device const bfloat4* w [[buffer(1)]],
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
