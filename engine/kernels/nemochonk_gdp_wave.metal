// Configurable SIMD groups per threadgroup, 1, 2 or 4 value rows per SG.
#include "nemochonk_gdp.metal"
#ifndef NC_GDP_WAVE_ROWS
#define NC_GDP_WAVE_ROWS 4
#endif
#ifndef NC_GDP_WAVE_SGS
#define NC_GDP_WAVE_SGS 4
#endif
#if NC_GDP_WAVE_ROWS == 1
using NcWaveStorage = bfloat;
using NcWaveValues = float;
#elif NC_GDP_WAVE_ROWS == 2
using NcWaveStorage = bfloat2;
using NcWaveValues = float2;
#elif NC_GDP_WAVE_ROWS == 4
using NcWaveStorage = bfloat4;
using NcWaveValues = float4;
#else
#error "NC_GDP_WAVE_ROWS must be 1, 2 or 4"
#endif

kernel void nc_gdp_wave(device const bfloat4* mixed [[buffer(0)]],
                        device const float4* gates [[buffer(1)]],
                        device float4* state [[buffer(2)]],
                        device NcWaveStorage* out [[buffer(3)]],
                        constant NcGdpArgs& a [[buffer(4)]],
                        uint2 p [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint rows = NC_GDP_WAVE_ROWS;
  constexpr uint packs = 64 / rows;
  const uint h = p.x, pack = p.y * NC_GDP_WAVE_SGS + sg;
  const uint v = pack * rows;
  const uint i = (h * 64 + v) * 32 + lane;
  constexpr uint stride = 24 * 64 * 32;
  float4 s[rows];
  #pragma unroll
  for (uint j = 0; j < rows; ++j) s[j] = state[a.slot * stride + i + j * 32];
  for (uint t = 0; t < a.M; ++t) {
    const float4 gate = gates[t * 24 + h];
    const auto x = mixed + t * NC_C4;
    const auto values = (device const NcWaveStorage*)x + NC_VBASE / rows;
    #pragma unroll
    for (uint j = 0; j < rows; ++j) s[j] *= gate.x;
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
      const float4 key = float4(x[(24 + h * 3 + k) * 32 + lane]);
#if NC_GDP_WAVE_ROWS == 1
      const float value = float(values[(h * 3 + k) * packs + pack]);
      nc_delta(s[0], key, value, gate[k+1]);
#else
      const NcWaveValues value = NcWaveValues(values[(h * 3 + k) * packs + pack]);
      #pragma unroll
      for (uint j = 0; j < rows; ++j) nc_delta(s[j], key, value[j], gate[k+1]);
#endif
    }
    const float4 q = float4(x[h * 32 + lane]);
#if NC_GDP_WAVE_ROWS == 1
    const float y = simd_sum(dot(s[0], q)) * 0.08838834764831845f;
    if (!lane) out[(t * 24 + h) * packs + pack] = bfloat(y);
#else
    NcWaveValues y;
    #pragma unroll
    for (uint j = 0; j < rows; ++j) y[j] = simd_sum(dot(s[j], q)) * 0.08838834764831845f;
    if (!lane) out[(t * 24 + h) * packs + pack] = NcWaveStorage(y);
#endif
  }
  #pragma unroll
  for (uint j = 0; j < rows; ++j) state[a.dst * stride + i + j * 32] = s[j];
}
