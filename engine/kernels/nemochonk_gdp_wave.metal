// 96 groups per sequence. Each SIMD group keeps four value rows in
// registers and streams normalized K/Q directly, without a tile barrier.
#include "nemochonk_gdp.metal"
kernel void nc_gdp_wave(device const bfloat4* mixed [[buffer(0)]],
                        device const float4* gates [[buffer(1)]],
                        device float4* state [[buffer(2)]],
                        device bfloat4* out [[buffer(3)]],
                        constant NcGdpArgs& a [[buffer(4)]],
                        uint2 p [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
  const uint h = p.x, v = p.y * 16 + sg * 4;
  const uint i = (h * 64 + v) * 32 + lane;
  constexpr uint stride = 24 * 64 * 32;
  float4 s[4];
  #pragma unroll
  for (uint j = 0; j < 4; ++j) s[j] = state[a.slot * stride + i + j * 32];
  for (uint t = 0; t < a.M; ++t) {
    const float4 gate = gates[t * 24 + h];
    const auto x = mixed + t * NC_C4;
    #pragma unroll
    for (uint j = 0; j < 4; ++j) s[j] *= gate.x;
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
      const float4 key = float4(x[(24 + h * 3 + k) * 32 + lane]);
      const float4 value = float4(x[NC_VBASE / 4 + (h * 3 + k) * 16 + v / 4]);
      #pragma unroll
      for (uint j = 0; j < 4; ++j) nc_delta(s[j], key, value[j], gate[k+1]);
    }
    const float4 q = float4(x[h * 32 + lane]);
    float4 y;
    #pragma unroll
    for (uint j = 0; j < 4; ++j) y[j] = simd_sum(dot(s[j], q)) * 0.08838834764831845f;
    if (!lane) out[(t * 24 + h) * 16 + v / 4] = bfloat4(y);
  }
  #pragma unroll
  for (uint j = 0; j < 4; ++j) state[a.dst * stride + i + j * 32] = s[j];
}
