// M=1. First use of sums, so no barrier is needed before publishing.
static inline float nc_stripe_sum(float ss, threadgroup float* sums, ushort tid) {
  const float part = simd_sum(ss);
  if (!(tid & 31)) sums[tid >> 5] = part;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0;
  for (uint j = 0; j < 8; ++j) total += sums[j];
  return total;
}

// At M=1 experts are in router order. Each lane owns three columns in RMS order.
kernel void nc_stripe_combine(device const float* experts [[buffer(0)]],
    device const float* weights [[buffer(1)]], device const bfloat* norm [[buffer(2)]],
    device float* out [[buffer(3)]], ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  float3 x = 0.0f;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 10; ++j) {
    const uint k = j * 768 + tid;
    x = fma(float3(weights[j]), float3(experts[k], experts[k+256], experts[k+512]), x);
  }
  float ss = 0;
  for (uint i = 0; i < 3; ++i) ss = fma(x[i], x[i], ss);
  const float r = rsqrt(nc_stripe_sum(ss, sums, tid) / 768.0f + 1e-5f);
  for (uint i = 0; i < 3; ++i) {
    const uint d = tid + i * 256;
    out[d] = float(bfloat(x[i] * r * float(norm[d])));
  }
}

// One SIMD per threadgroup. The host guarantees whole 32-column blocks.
kernel void nc_solo_quant(device const float* x [[buffer(0)]], device bfloat* frag [[buffer(1)]],
    constant uint& K [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
  float scale;
  uchar code;
  frag[frag_off(p.y, p.x, K)] = nc_quant_value(x[p.y * K + p.x], scale, code);
}
