// Runtime trunk-only LoRA residual kernels for NemoChonk (v1).
// Computes y += (x @ A^T) @ B^T in FP32, with (alpha / r) pre-folded into B on load.
// Only compiled and dispatched when at least one adapter is active.

kernel void nc_lora_down(device const float* x [[buffer(0)]],
                         device const float* A [[buffer(1)]],
                         device float* tmp [[buffer(2)]],
                         constant NcLoraArgs& a [[buffer(3)]],
                         uint2 gid [[threadgroup_position_in_grid]],
                         uint2 tpos [[thread_position_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const uint r = gid.x;
  const uint m = gid.y;
  const uint tid = tpos.x;
  if (r >= a.R || m >= a.M) return;
  if (m < 32 && !(a.row_mask & (1u << m))) return;
  device const float* xr = x + size_t(m) * a.K;
  device const float* ar = A + size_t(r) * a.K;
  float sum = 0.0f;
  for (uint k = tid; k < a.K; k += 128) sum = fma(xr[k], ar[k], sum);
  sum = simd_sum(sum);
  threadgroup float partials[4];
  if (lane == 0) partials[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) tmp[size_t(m) * a.R + r] = partials[0] + partials[1] + partials[2] + partials[3];
}

// Wide GDP and routed MoE prefills can write the BF16-rounded activation
// directly into the base product's fragment. Load that exact value without
// materializing a second input or changing the reduction order.
kernel void nc_lora_down_frag(device const bfloat* x [[buffer(0)]],
                              device const float* A [[buffer(1)]],
                              device float* tmp [[buffer(2)]],
                              constant NcLoraArgs& a [[buffer(3)]],
                              uint2 gid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  const uint r = gid.x, m = gid.y;
  if (r >= a.R || m >= a.M) return;
  if (m < 32 && !(a.row_mask & (1u << m))) return;
  device const float* ar = A + size_t(r) * a.K;
  float sum = 0.0f;
  for (uint k = tid; k < a.K; k += 128)
    sum = fma(float(x[frag_off(m, k, a.K)]), ar[k], sum);
  sum = simd_sum(sum);
  threadgroup float partials[4];
  if (lane == 0) partials[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) tmp[size_t(m) * a.R + r] = partials[0] + partials[1] + partials[2] + partials[3];
}

// Same as nc_lora_down, applying clamped ReLU^2 on the fly to match shared_experts.w2 input.
kernel void nc_lora_down_relu2(device const float* x [[buffer(0)]],
                               device const float* A [[buffer(1)]],
                               device float* tmp [[buffer(2)]],
                               constant NcLoraArgs& a [[buffer(3)]],
                               uint2 gid [[threadgroup_position_in_grid]],
                               uint2 tpos [[thread_position_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const uint r = gid.x;
  const uint m = gid.y;
  const uint tid = tpos.x;
  if (r >= a.R || m >= a.M) return;
  if (m < 32 && !(a.row_mask & (1u << m))) return;
  device const float* xr = x + size_t(m) * a.K;
  device const float* ar = A + size_t(r) * a.K;
  float sum = 0.0f;
  for (uint k = tid; k < a.K; k += 128) {
    float v = xr[k];
    if (v > 0.0f) {
      float rv = 16.0f * tanh(v * (1.0f / 16.0f));
      v = rv * rv;
    } else {
      v = 0.0f;
    }
    sum = fma(v, ar[k], sum);
  }
  sum = simd_sum(sum);
  threadgroup float partials[4];
  if (lane == 0) partials[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) tmp[size_t(m) * a.R + r] = partials[0] + partials[1] + partials[2] + partials[3];
}

kernel void nc_lora_up_f32(device const float* tmp [[buffer(0)]],
                           device const float* B [[buffer(1)]],
                           device float* y [[buffer(2)]],
                           constant NcLoraArgs& a [[buffer(3)]],
                           uint2 gid [[threadgroup_position_in_grid]],
                           uint2 tpos [[thread_position_in_threadgroup]]) {
  const uint n = gid.x * 128 + tpos.x;
  const uint m = gid.y;
  if (n >= a.N || m >= a.M) return;
  if (m < 32 && !(a.row_mask & (1u << m))) return;
  device const float* tr = tmp + size_t(m) * a.R;
  device const float* br = B + size_t(n) * a.R;
  float sum = 0.0f;
  for (uint r = 0; r < a.R; ++r) sum = fma(tr[r], br[r], sum);
  y[size_t(m) * a.N + n] += sum;
}

kernel void nc_lora_up_bf16_out(device const float* tmp [[buffer(0)]],
                                device const float* B [[buffer(1)]],
                                device bfloat* y [[buffer(2)]],
                                constant NcLoraArgs& a [[buffer(3)]],
                                uint2 gid [[threadgroup_position_in_grid]],
                                uint2 tpos [[thread_position_in_threadgroup]]) {
  const uint n = gid.x * 128 + tpos.x;
  const uint m = gid.y;
  if (n >= a.N || m >= a.M) return;
  if (m < 32 && !(a.row_mask & (1u << m))) return;
  device const float* tr = tmp + size_t(m) * a.R;
  device const float* br = B + size_t(n) * a.R;
  float sum = 0.0f;
  for (uint r = 0; r < a.R; ++r) sum = fma(tr[r], br[r], sum);
  const size_t idx = size_t(m) * a.N + n;
  y[idx] = bfloat(float(y[idx]) + sum);
}
