// Match nc_quant_frag_quartet<true>, including the saturated tanh shortcut.
static inline float4 nc_w1_relu2(float4 u) {
  float4 v = float4(0.0f);
#pragma unroll
  for (uint i = 0; i < 4; ++i) {
    if (u[i] > 0.0f) {
      float h = 16.0f;
      if (u[i] < 64.0f) h = 16.0f * tanh(u[i] * 0.0625f);
      v[i] = h * h;
    }
  }
  return v;
}

// Safe math keeps the two operations separate for nearest-even E4M3 rounding.
static inline bfloat4 nc_w1_round(float4 v, uint min_bias) {
  const uint4 exponent = as_type<uint4>(v) & 0x7f800000u;
  const float4 bias = as_type<float4>(max(exponent + (20u << 23), uint4(min_bias)));
  return bfloat4((v + bias) - bias);
}

static inline void nc_relu2_mxfp8_regs(thread const float* acc, uint nb, uint Mloc, uint row0,
                                      ushort n0, ushort m0, device bfloat4* frag, uint N) {
  // acc[8*h + 4*r + j] is (m0 + 8*r, n0 + 16*h + j). Lane bits 0 and 3
  // select the four quartet pairs of one row. Keep all lanes in the shuffles.
#pragma unroll
  for (uint r = 0; r < 2; ++r) {
    const uint i = 4 * r;
    const float4 lo = nc_w1_relu2(float4(acc[i], acc[i+1], acc[i+2], acc[i+3]));
    const float4 hi = nc_w1_relu2(float4(acc[i+8], acc[i+9], acc[i+10], acc[i+11]));
    const float4 v = max(lo, hi);
    float peak = max(max(v.x, v.y), max(v.z, v.w));
    peak = max(peak, simd_shuffle_xor(peak, 1));
    peak = max(peak, simd_shuffle_xor(peak, 8));
    const uint min_bias = as_type<uint>(nc_scale(peak)) + (14u << 23);
    const uint m = m0 + 8 * r;
    if (m < Mloc) {
      // Expert lists start at arbitrary rows. Column bit 4 adds eight BF16s.
      const uint dst = frag_off(row0 + m, nb + n0, N) / 4;
      frag[dst] = nc_w1_round(lo, min_bias);
      frag[dst + 2] = nc_w1_round(hi, min_bias);
    }
  }
}
