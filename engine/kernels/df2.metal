// DFlash2 overlay drafter kernels for Qwen4-35B-A3B (5-layer Qwen3 SWA-2048 + 2-tap dynamic conv).
#include <metal_stdlib>
using namespace metal;
#include "common.metal"

// 0. GPU-side exact acceptance + next-draft anchor setup (1 TG, 32 threads).
// gpu_acc layout: [0]=a, [1]=j=a+1, [2]=nt=amax_i[a], [3]=new_df2_ctx_pos, [4..19]=g[0..MV-1].
// left: tokens the reply may still emit; think_left: thinking tokens until the budget is spent (0xFFFFFFFF: none);
// stops: the request's stop ids. Acceptance ends at the accepted token that ends the reply (it becomes nt, unfed),
// as Model::cut_accept does on the host.
struct Df2AccArgs { uint E, B, df2_ctx_pos, df2_mask_id, left, think_left, think_end, nstop; uint stops[8]; };
kernel void df2_gpu_accept(device const uint* v_ids [[buffer(0)]],
                           device const uint* amax_i [[buffer(1)]],
                           device uint* gpu_acc [[buffer(2)]],
                           device uint* df2_ids [[buffer(3)]],
                           constant Df2AccArgs& a [[buffer(4)]],
                           uint tid [[thread_index_in_threadgroup]]) {
  if (tid == 0u) {
    const uint MV = a.E + 1u;
    for (uint r = 0u; r < MV; r++) gpu_acc[4u + r] = amax_i[r];
    uint acc = 0u;
    bool on = a.think_left != 0xFFFFFFFFu;
    uint tl = a.think_left;
    while (acc < a.E && v_ids[acc + 1u] == amax_i[acc]) {
      const uint t = amax_i[acc];
      bool end = acc + 1u >= a.left;
      for (uint s = 0u; s < a.nstop; s++) end = end || t == a.stops[s];
      if (!end && on) {
        if (t == a.think_end) on = false;
        else if (--tl == 0u) end = true;
      }
      if (end) break;
      acc++;
    }
    const uint j = acc + 1u;
    const uint nt = amax_i[acc];
    gpu_acc[0] = acc;
    gpu_acc[1] = j;
    gpu_acc[2] = nt;
    gpu_acc[3] = a.df2_ctx_pos + j;
    df2_ids[0] = nt;
    for (uint i = 1u; i < a.B; i++) df2_ids[i] = a.df2_mask_id;
  }
}

// 1. Capture completed target layer residual averaged over HC streams: taps[tap_idx, row0+r, c] = mean_s(h[r, s, c]).
// Grid: (M, 1, 1), TG: 256 threads.
struct Df2TapArgs { uint H, HC, MP, tap_idx, row0; };
kernel void df2_tap_mean(device const float* h [[buffer(0)]],
                         device float* taps [[buffer(1)]],
                         constant Df2TapArgs& a [[buffer(2)]],
                         uint r [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint tpg [[threads_per_threadgroup]]) {
  const uint W = a.H * a.HC;
  const float inv = 1.0f / float(a.HC);
  device const float* hr = h + size_t(r) * W;
  device float* dst = taps + (size_t(a.tap_idx) * a.MP + a.row0 + r) * a.H;
  for (uint c = tid; c < a.H; c += tpg) {
    float s = 0.0f;
    for (uint k = 0u; k < a.HC; k++) s += hr[size_t(k) * a.H + c];
    dst[c] = s * inv;
  }
}

// 2. Concatenate N_TAPS captured target layers into bf16 matmul fragment [n_commit, N_TAPS * H] for df2.fc.
// Grid: (n_commit, 1, 1), TG: 256 threads.
struct Df2CatArgs { uint H, MP, n_taps, row0, use_acc; };
kernel void df2_cat_taps(device const float* taps [[buffer(0)]],
                         device act_t* out_frag [[buffer(1)]],
                         constant Df2CatArgs& a [[buffer(2)]],
                         device const uint* gpu_acc [[buffer(3)]],
                         uint r [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint tpg [[threads_per_threadgroup]]) {
  if (a.use_acc && r >= gpu_acc[1]) return;
  const uint K = a.n_taps * a.H;
  const uint src_r = a.row0 + r;
  for (uint t = 0u; t < a.n_taps; t++) {
    device const float* src = taps + (size_t(t) * a.MP + src_r) * a.H;
    const uint k0 = t * a.H;
    for (uint c = tid; c < a.H; c += tpg) {
      out_frag[frag_off(r, k0 + c, K)] = act_t(src[c]);
    }
  }
}

// 3. Target token embedding lookup (raw bf16 -> f32) for [anchor, mask, ..., mask].
// Grid: (B, 1, 1), TG: 256 threads.
struct Df2EmbArgs { uint H; };
kernel void df2_embed(device const bfloat* emb [[buffer(0)]],
                      device const uint* ids [[buffer(1)]],
                      device float* out [[buffer(2)]],
                      constant Df2EmbArgs& a [[buffer(3)]],
                      uint r [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint tpg [[threads_per_threadgroup]]) {
  device const bfloat* src = emb + size_t(ids[r]) * a.H;
  device float* dst = out + size_t(r) * a.H;
  for (uint c = tid; c < a.H; c += tpg) dst[c] = float(src[c]);
}

// 3b. Fused df2_embed + layer-0 RMSNorm (bit-identical to df2_embed followed by df2_rms).
// Grid: (B, 1, 1), TG: 256 threads.
struct Df2EmbRmsArgs { uint H; float eps; };
kernel void df2_embed_rms(device const bfloat* emb [[buffer(0)]],
                          device const uint* ids [[buffer(1)]],
                          device const float* norm_w [[buffer(2)]],
                          device float* out_h [[buffer(3)]],
                          device float* out_f32 [[buffer(4)]],
                          device act_t* out_frag [[buffer(5)]],
                          constant Df2EmbRmsArgs& a [[buffer(6)]],
                          uint r [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint tpg [[threads_per_threadgroup]]) {
  device const bfloat* src = emb + size_t(ids[r]) * a.H;
  device float* dst = out_h + size_t(r) * a.H;
  threadgroup float sm[8];
  float s2 = 0.0f;
  for (uint c = tid; c < a.H; c += tpg) {
    const float v = float(src[c]);
    dst[c] = v;
    s2 += v * v;
  }
  s2 = simd_sum(s2);
  if ((tid & 31u) == 0u) sm[tid >> 5] = s2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tot = 0.0f;
    for (uint i = 0u; i < 8u; i++) tot += sm[i];
    sm[0] = rsqrt(tot / float(a.H) + a.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = sm[0];
  device float* yr = out_f32 + size_t(r) * a.H;
  for (uint c = tid; c < a.H; c += tpg) {
    const float v = float(bfloat(dst[c] * inv * norm_w[c]));
    yr[c] = v;
    out_frag[frag_off(r, c, a.H)] = act_t(v);
  }
}

// 4. Qwen3 RMSNorm (w[c], not 1 + w[c]) writing optional f32 and/or bf16 frag.
// Grid: (M, 1, 1), TG: 256 threads.
struct Df2RmsArgs { uint H, row_off, write_f32, write_frag; float eps; uint use_acc; };
kernel void df2_rms(device const float* x [[buffer(0)]],
                    device const float* w [[buffer(1)]],
                    device float* y_f32 [[buffer(2)]],
                    device act_t* y_frag [[buffer(3)]],
                    constant Df2RmsArgs& a [[buffer(4)]],
                    device const uint* gpu_acc [[buffer(5)]],
                    uint r [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint tpg [[threads_per_threadgroup]]) {
  if (a.use_acc && r >= gpu_acc[1]) return;
  device const float* xr = x + size_t(a.row_off + r) * a.H;
  threadgroup float sm[8];
  float s2 = 0.0f;
  for (uint c = tid; c < a.H; c += tpg) { const float v = xr[c]; s2 += v * v; }
  s2 = simd_sum(s2);
  if ((tid & 31u) == 0u) sm[tid >> 5] = s2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tot = 0.0f;
    for (uint i = 0u; i < 8u; i++) tot += sm[i];
    sm[0] = rsqrt(tot / float(a.H) + a.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = sm[0];
  device float* yr = y_f32 + size_t(r) * a.H;
  for (uint c = tid; c < a.H; c += tpg) {
    const float v = float(bfloat(xr[c] * inv * w[c]));
    if (a.write_f32) yr[c] = v;
    if (a.write_frag) y_frag[frag_off(r, c, a.H)] = act_t(v);
  }
}

#ifdef DF2_PROJECT_CONV
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// W8g128, K=2048, one tile of <=8 rows. Pair the two taps of 32 groups
// in one TG. Each tap keeps mm2's eight consecutive K slices and scale
// FMAs. Stage 0 consumes both sums locally, stage 1 publishes them for
// conv1_rms. The projection input and convolution output must be disjoint.
struct Df2ProjectArgs { uint rows, group_size, block; };
kernel void df2_project_conv(device const uint4* weights [[buffer(0)]],
                             device const half* scales [[buffer(1)]],
                             device const act4_t* frag [[buffer(2)]],
                             device const float4* x [[buffer(3)]],
                             device const float4* base [[buffer(4)]],
                             device float* dyn [[buffer(5)]],
                             device act4_t* out [[buffer(6)]],
                             constant Df2ProjectArgs& a [[buffer(7)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<act_t, act_t, float>();
  auto wb = op.template get_right_input_cooperative_tensor<act_t, act_t, float>();
  auto dst = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  const uint G = 2048u / a.group_size;
  const uint nf = tg.x + (2u * tg.y + (sg >> 3)) * (G / 32u);
  const uint m = ((lane >> 1) & 3) + 4 * (lane >> 4);
  const uint n = 4 * (lane & 1) + 8 * ((lane >> 3) & 1);
  float acc[8] = {};
  for (uint u = 0; u < 2; ++u) {
    const uint group = (sg & 7u) * 2 + u;
    for (uint i = 0; i < 16; ++i) dst[i] = 0.0f;
#pragma clang loop unroll(full)
    for (uint k = 0; k < 4; ++k) {
      const uint ks = group * 4 + k;
      const uint ix = (ks * 32 + lane) * 4;
      const uint iw = (nf * 2048 + ks * 32 + lane) * 2;
      const uint4 lo = weights[iw], hi = weights[iw + 1];
      const uint words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma clang loop unroll(full)
      for (uint j = 0; j < 8; ++j) {
        const float4 w = float4(as_type<char4>(words[j]));
        for (uint e = 0; e < 4; ++e) wb[4 * j + e] = act_t(w[e]);
      }
      for (uint h = 0; h < 2; ++h) {
        const act4_t v = m < a.rows ? frag[ix + 2 * h] : act4_t(0);
        for (uint e = 0; e < 4; ++e) {
          xa[8 * h + e] = v[e];
          xa[8 * h + 4 + e] = act_t(0);
        }
      }
      op.run(xa, wb, dst);
    }
    for (uint h = 0; h < 2; ++h)
      for (uint j = 0; j < 4; ++j) {
        const float scale = float(scales[(nf * 16 + group) * 32 + n + 16 * h + j]);
        acc[4 * h + j] = fma(dst[8 * h + j], scale, acc[4 * h + j]);
      }
  }
  threadgroup float partials[16][8][32];
  if (m < a.rows)
    for (uint h = 0; h < 2; ++h)
      for (uint j = 0; j < 4; ++j)
        partials[sg][m][n + 16 * h + j] = acc[4 * h + j];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint r = sg & 7u;
  if (r >= a.rows) return;
  const uint g = tg.x * 32 + lane;
  if (tg.y == 1) {
    float sum = 0.0f;
    for (uint i = 0; i < 8; ++i) sum += partials[(sg & 8u) + i][r][lane];
    dyn[r * 4 * G + (2 + (sg >> 3)) * G + g] = sum;
    return;
  }
  float d0 = 0.0f, d1 = 0.0f;
  for (uint i = 0; i < 8; ++i) {
    d0 += partials[i][r][lane];
    d1 += partials[8 + i][r][lane];
  }
  // Two simdgroups share a row. Split each group's aligned channel quads.
  for (uint j = 4 * (sg >> 3); j < a.group_size; j += 8) {
    const uint c = g * a.group_size + j, q = c / 4;
    const float4 v0 = x[r * 512 + q];
    const float4 v1 = r % a.block ? x[(r - 1) * 512 + q] : float4(0.0f);
    const float4 y = (base[q] + d0) * v0 + (base[512 + q] + d1) * v1;
    out[frag_off(r, c, 2048) / 4] = act4_t(y);
  }
}
#endif

// 5. Grouped 2-tap dynamic causal convolution within each B-token draft block.
// Scalar grid (B, 1, 1) or vector grid (B, ceil(H/512), 1).
struct Df2ConvArgs { uint H, group_size, stage, B; };
kernel void df2_conv(device const float* x [[buffer(0)]],
                     device const float* dyn [[buffer(1)]],
                     device const float* base [[buffer(2)]],
                     device const float* res [[buffer(3)]],
                     device float* out_f32 [[buffer(4)]],
                     device act_t* out_frag [[buffer(5)]],
                     constant Df2ConvArgs& a [[buffer(6)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint2 grid [[threadgroups_per_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint2 tpg2 [[threads_per_threadgroup]]) {
  const uint r = tg.x, tpg = tpg2.x;
  const uint G = a.H / a.group_size;
  const uint dyn_stride = 4u * G;
  const uint r_blk = r % a.B;
  device const float* dr = dyn + size_t(r) * dyn_stride + size_t(a.stage) * (2u * G);
  device const float* b0 = base + size_t(a.stage) * (2u * a.H);
  device const float* b1 = b0 + a.H;
  device const float* x0 = x + size_t(r) * a.H;
  device const float* x1 = (r_blk > 0u) ? (x + size_t(r - 1u) * a.H) : x0;
  device const float* rr = res + size_t(r) * a.H;
  device float* yr = out_f32 + size_t(r) * a.H;
  // Stage 0 has no row reduction. Each group owns 128 four-channel
  // vectors. Groups and frag_off both preserve aligned quads.
  if (grid.y > 1u) {
    const uint i = tg.y * tpg + tid;
    const uint c = i * 4u;
    if (c >= a.H) return;
    const uint g = c / a.group_size;
    const float4 v0 = ((device const float4*)x0)[i];
    const float4 v1 = r_blk ? ((device const float4*)x1)[i] : float4(0.0f);
    const float4 y = (((device const float4*)b0)[i] + dr[g]) * v0
                   + (((device const float4*)b1)[i] + dr[G + g]) * v1;
    ((device act4_t*)out_frag)[frag_off(r, c, a.H) >> 2] = act4_t(y);
    return;
  }
  for (uint c = tid; c < a.H; c += tpg) {
    const uint g = c / a.group_size;
    const float v0 = x0[c];
    const float v1 = (r_blk > 0u) ? x1[c] : 0.0f;
    const float y = (b0[c] + dr[g]) * v0 + (b1[c] + dr[G + g]) * v1;
    if (a.stage == 0u) out_frag[frag_off(r, c, a.H)] = act_t(y);
    else yr[c] = rr[c] + y;
  }
}

// 5b. Fused stage-1 conv + residual add + next RMSNorm (bit-identical to df2_conv(stage=1) followed by df2_rms).
// Supports both full-block norms (rms_row_off=0, rms_rows=B) and final norm (rms_row_off=1, rms_rows=gamma).
// Grid: (B, 1, 1), TG: 256 threads.
struct Df2Conv1RmsArgs { uint H, group_size, B, rms_row_off, rms_rows, write_f32, write_frag; float eps; };
kernel void df2_conv1_rms(device const float* x [[buffer(0)]],
                          device const float* dyn [[buffer(1)]],
                          device const float* base [[buffer(2)]],
                          device float* h_io [[buffer(3)]],
                          device const float* norm_w [[buffer(4)]],
                          device float* y_f32 [[buffer(5)]],
                          device act_t* y_frag [[buffer(6)]],
                          constant Df2Conv1RmsArgs& a [[buffer(7)]],
                          uint r [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint tpg [[threads_per_threadgroup]]) {
#ifdef DF2_RMS_GS
  // Both stage-1 dispatches use exactly 256 threads for H=2048.
  // Keep each thread's eight FP32 residuals live across the reduction.
  constexpr uint width = 2048u, stride = 256u, gs = DF2_RMS_GS;
  float residual[8];
#else
  const uint width = a.H, stride = tpg, gs = a.group_size;
#endif
  const uint G = width / gs;
  const uint dyn_stride = 4u * G;
  const uint r_blk = r % a.B;
  device const float* dr = dyn + size_t(r) * dyn_stride + 2u * G;
  device const float* b0 = base + 2u * width;
  device const float* b1 = b0 + width;
  device const float* x0 = x + size_t(r) * width;
  device const float* x1 = (r_blk > 0u) ? (x + size_t(r - 1u) * width) : x0;
  device float* hr = h_io + size_t(r) * width;

  threadgroup float sm[8];
  float s2 = 0.0f;
  for (uint c = tid; c < width; c += stride) {
    const uint g = c / gs;
    const float v0 = x0[c];
    const float v1 = (r_blk > 0u) ? x1[c] : 0.0f;
    const float y = (b0[c] + dr[g]) * v0 + (b1[c] + dr[G + g]) * v1;
    const float hv = hr[c] + y;
    hr[c] = hv;
#ifdef DF2_RMS_GS
    residual[c / stride] = hv;
#endif
    s2 += hv * hv;
  }
  if (r_blk < a.rms_row_off || r_blk >= a.rms_row_off + a.rms_rows) return;
  s2 = simd_sum(s2);
  if ((tid & 31u) == 0u) sm[tid >> 5] = s2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef DF2_RMS_GS
  // Read-only partials: replicate the same ordered sum in each thread
  // instead of publishing the reciprocal via sm[0] and a second barrier.
  float tot = 0.0f;
  for (uint i = 0u; i < 8u; i++) tot += sm[i];
  const float inv = rsqrt(tot / float(width) + a.eps);
#else
  if (tid == 0u) {
    float tot = 0.0f;
    for (uint i = 0u; i < 8u; i++) tot += sm[i];
    sm[0] = rsqrt(tot / float(width) + a.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = sm[0];
#endif
  // Final norm drops the anchor in *each* block, packing all proposal rows.
  const uint out_r = (r / a.B) * a.rms_rows + r_blk - a.rms_row_off;
  device float* yr = y_f32 + size_t(out_r) * width;
  for (uint c = tid; c < width; c += stride) {
#ifdef DF2_RMS_GS
    const float h = residual[c / stride];
#else
    const float h = hr[c];
#endif
    const float v = float(bfloat(h * inv * norm_w[c]));
    if (a.write_f32) yr[c] = v;
    if (a.write_frag) y_frag[frag_off(out_r, c, width)] = act_t(v);
  }
}

// 6. Context KV cache write: k_norm + NeoX RoPE -> ring buffer [cap, nkv, hd] (bf16).
// Grid: (n_commit, nkv, 1), TG: 128 threads (hd == 128).
struct Df2KvArgs { uint nkv, hd, pos0, cap; float eps, rope_theta; uint use_acc; };
#ifdef DF2_KV4
struct Df2KvLane { Df2KvArgs args; uint row0, count; };
kernel void df2_kv_ctx4(device const float* kv_ctx [[buffer(0)]],
                        device const float* k_norm [[buffer(1)]],
                        device bfloat* k0 [[buffer(2)]], device bfloat* v0 [[buffer(3)]],
                        device bfloat* k1 [[buffer(4)]], device bfloat* v1 [[buffer(5)]],
                        device bfloat* k2 [[buffer(6)]], device bfloat* v2 [[buffer(7)]],
                        device bfloat* k3 [[buffer(8)]], device bfloat* v3 [[buffer(9)]],
                        constant Df2KvLane* lanes [[buffer(10)]],
                        uint3 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tg.x, h = tg.y, z = tg.z;
  if (row >= lanes[z].count) return;  // uniform across the threadgroup
  constant Df2KvArgs& a = lanes[z].args;
  kv_ctx += size_t(lanes[z].row0) * 2u * a.nkv * a.hd;
  device bfloat* k_cache = z == 0 ? k0 : z == 1 ? k1 : z == 2 ? k2 : k3;
  device bfloat* v_cache = z == 0 ? v0 : z == 1 ? v1 : z == 2 ? v2 : v3;
#else
kernel void df2_kv_ctx(device const float* kv_ctx [[buffer(0)]],
                       device const float* k_norm [[buffer(1)]],
                       device bfloat* k_cache [[buffer(2)]],
                       device bfloat* v_cache [[buffer(3)]],
                       constant Df2KvArgs& a [[buffer(4)]],
                       device const uint* gpu_acc [[buffer(5)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tg.x, h = tg.y;
  if (a.use_acc && row >= gpu_acc[1]) return;
#endif
  const uint kv_dim = a.nkv * a.hd;
  device const float* kr = kv_ctx + size_t(row) * (2u * kv_dim) + h * a.hd;
  device const float* vr = kv_ctx + size_t(row) * (2u * kv_dim) + kv_dim + h * a.hd;

  threadgroup float sm[4];
  threadgroup float kn[128];
  const float x = kr[tid];
  float s2 = simd_sum(x * x);
  if ((tid & 31u) == 0u) sm[tid >> 5] = s2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) sm[0] = rsqrt((sm[0] + sm[1] + sm[2] + sm[3]) / float(a.hd) + a.eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  kn[tid] = x * sm[0] * k_norm[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint half_d = a.hd >> 1;
  const uint d = tid % half_d;
  const float freq = float(a.pos0 + row) * pow(a.rope_theta, -float(2u * d) / float(a.hd));
  const float cs = cos(freq), sn = sin(freq);
  const float k_rot = (tid < half_d) ? (kn[d] * cs - kn[d + half_d] * sn)
                                     : (kn[d + half_d] * cs + kn[d] * sn);
  const uint slot = (a.pos0 + row) % a.cap;
  const size_t out_off = (size_t(slot) * a.nkv + h) * a.hd + tid;
  k_cache[out_off] = bfloat(k_rot);
  v_cache[out_off] = bfloat(vr[tid]);
}

// 7. Draft block QKV norm + NeoX RoPE -> Q [B, nh, hd] (f32), K_blk/V_blk [B, nkv, hd] (bf16).
// Grid: (block, nh + nkv, lanes), TG: 128 threads (hd == 128).
struct Df2QkvArgs { uint nh, nkv, hd, pos0[8]; float eps, rope_theta; uint use_acc; };
kernel void df2_qkv_rope(device const float* qkv [[buffer(0)]],
                         device const float* q_norm [[buffer(1)]],
                         device const float* k_norm [[buffer(2)]],
                         device float* Q_out [[buffer(3)]],
                         device bfloat* K_out [[buffer(4)]],
                         device bfloat* V_out [[buffer(5)]],
                         constant Df2QkvArgs& a [[buffer(6)]],
                         device const uint* gpu_acc [[buffer(7)]],
                         uint3 grid [[threadgroups_per_grid]],
                         uint3 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tg.z * grid.x + tg.x, idx = tg.y;
  const uint pos0 = a.use_acc ? gpu_acc[3] : a.pos0[tg.z];
  const uint q_dim = a.nh * a.hd, kv_dim = a.nkv * a.hd;
  const uint tot_dim = q_dim + 2u * kv_dim;
  const bool is_q = (idx < a.nh);
  const uint h = is_q ? idx : (idx - a.nh);
  device const float* src = qkv + size_t(row) * tot_dim + (is_q ? (h * a.hd) : (q_dim + h * a.hd));
  device const float* nw = is_q ? q_norm : k_norm;

  threadgroup float sm[4];
  threadgroup float xn[128];
  const float x = src[tid];
  float s2 = simd_sum(x * x);
  if ((tid & 31u) == 0u) sm[tid >> 5] = s2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) sm[0] = rsqrt((sm[0] + sm[1] + sm[2] + sm[3]) / float(a.hd) + a.eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  xn[tid] = x * sm[0] * nw[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint half_d = a.hd >> 1;
  const uint d = tid % half_d;
  const float freq = float(pos0 + tg.x) * pow(a.rope_theta, -float(2u * d) / float(a.hd));
  const float cs = cos(freq), sn = sin(freq);
  const float rot = (tid < half_d) ? (xn[d] * cs - xn[d + half_d] * sn)
                                   : (xn[d + half_d] * cs + xn[d] * sn);
  if (is_q) {
    Q_out[(size_t(row) * a.nh + h) * a.hd + tid] = rot;
  } else {
    K_out[(size_t(row) * a.nkv + h) * a.hd + tid] = bfloat(rot);
    device const float* vsrc = qkv + size_t(row) * tot_dim + q_dim + kv_dim + h * a.hd;
    V_out[(size_t(row) * a.nkv + h) * a.hd + tid] = bfloat(vsrc[tid]);
  }
}

// 8a. Causal SWA-2048 Block Attention (4 Q heads per TG, supports any G = nh/nkv divisible by 4).
// Grid: (B, nh / 4, 1), TG: 128 threads (4 simdgroups).
struct Df2AttnArgs { uint row0, nh, nkv, hd, ctx_len, cap, window, n_splits, use_acc; };
kernel void df2_attn(device const float4* Q [[buffer(0)]],
                     device const bfloat4* K_ctx [[buffer(1)]],
                     device const bfloat4* V_ctx [[buffer(2)]],
                     device const bfloat4* K_blk [[buffer(3)]],
                     device const bfloat4* V_blk [[buffer(4)]],
                     device act_t* out_frag [[buffer(5)]],
                     constant Df2AttnArgs& a [[buffer(6)]],
                     device const uint* gpu_acc [[buffer(7)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tg.x, qg = tg.y;
  const uint sg = tid >> 5, lane = tid & 31u;
  const uint h0 = qg * 4u;
  const uint kvh = h0 / (a.nh / a.nkv);
  const uint ctx_len = a.use_acc ? gpu_acc[3] : a.ctx_len;
  const uint q_abs = ctx_len + row;
  const uint t_start = (q_abs + 1u > a.window) ? (q_abs + 1u - a.window) : 0u;
  const float scale = rsqrt(float(a.hd));
  const size_t q_base = size_t(row) * a.nh + h0;
  const float4 q0 = Q[(q_base + 0u) * 32u + lane] * scale;
  const float4 q1 = Q[(q_base + 1u) * 32u + lane] * scale;
  const float4 q2 = Q[(q_base + 2u) * 32u + lane] * scale;
  const float4 q3 = Q[(q_base + 3u) * 32u + lane] * scale;

  float m0 = -1e30f, l0 = 0.0f; float4 o0 = float4(0.0f);
  float m1 = -1e30f, l1 = 0.0f; float4 o1 = float4(0.0f);
  float m2 = -1e30f, l2 = 0.0f; float4 o2 = float4(0.0f);
  float m3 = -1e30f, l3 = 0.0f; float4 o3 = float4(0.0f);

  for (uint t = t_start + sg; t < ctx_len; t += 4u) {
    const uint sl = t % a.cap;
    const size_t kv_off = (size_t(sl) * a.nkv + kvh) * 32u + lane;
    const float4 k4 = float4(K_ctx[kv_off]);
    const float4 v4 = float4(V_ctx[kv_off]);
    { const float s = simd_sum(dot(q0, k4)); const float mn = max(m0, s); const float al = (l0 > 0.0f) ? exp(m0 - mn) : 0.0f; const float p = exp(s - mn); o0 = fma(p, v4, o0 * al); l0 = l0 * al + p; m0 = mn; }
    { const float s = simd_sum(dot(q1, k4)); const float mn = max(m1, s); const float al = (l1 > 0.0f) ? exp(m1 - mn) : 0.0f; const float p = exp(s - mn); o1 = fma(p, v4, o1 * al); l1 = l1 * al + p; m1 = mn; }
    { const float s = simd_sum(dot(q2, k4)); const float mn = max(m2, s); const float al = (l2 > 0.0f) ? exp(m2 - mn) : 0.0f; const float p = exp(s - mn); o2 = fma(p, v4, o2 * al); l2 = l2 * al + p; m2 = mn; }
    { const float s = simd_sum(dot(q3, k4)); const float mn = max(m3, s); const float al = (l3 > 0.0f) ? exp(m3 - mn) : 0.0f; const float p = exp(s - mn); o3 = fma(p, v4, o3 * al); l3 = l3 * al + p; m3 = mn; }
  }
  for (uint j = sg; j <= row; j += 4u) {
    const size_t kv_off = (size_t(j) * a.nkv + kvh) * 32u + lane;
    const float4 k4 = float4(K_blk[kv_off]);
    const float4 v4 = float4(V_blk[kv_off]);
    { const float s = simd_sum(dot(q0, k4)); const float mn = max(m0, s); const float al = (l0 > 0.0f) ? exp(m0 - mn) : 0.0f; const float p = exp(s - mn); o0 = fma(p, v4, o0 * al); l0 = l0 * al + p; m0 = mn; }
    { const float s = simd_sum(dot(q1, k4)); const float mn = max(m1, s); const float al = (l1 > 0.0f) ? exp(m1 - mn) : 0.0f; const float p = exp(s - mn); o1 = fma(p, v4, o1 * al); l1 = l1 * al + p; m1 = mn; }
    { const float s = simd_sum(dot(q2, k4)); const float mn = max(m2, s); const float al = (l2 > 0.0f) ? exp(m2 - mn) : 0.0f; const float p = exp(s - mn); o2 = fma(p, v4, o2 * al); l2 = l2 * al + p; m2 = mn; }
    { const float s = simd_sum(dot(q3, k4)); const float mn = max(m3, s); const float al = (l3 > 0.0f) ? exp(m3 - mn) : 0.0f; const float p = exp(s - mn); o3 = fma(p, v4, o3 * al); l3 = l3 * al + p; m3 = mn; }
  }

  threadgroup float sm_m[4][4], sm_l[4][4];
  threadgroup float4 sm_o[4][4][32];
  if (lane == 0u) {
    sm_m[0][sg] = m0; sm_l[0][sg] = l0;
    sm_m[1][sg] = m1; sm_l[1][sg] = l1;
    sm_m[2][sg] = m2; sm_l[2][sg] = l2;
    sm_m[3][sg] = m3; sm_l[3][sg] = l3;
  }
  sm_o[0][sg][lane] = o0;
  sm_o[1][sg][lane] = o1;
  sm_o[2][sg][lane] = o2;
  sm_o[3][sg][lane] = o3;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint qh = h0 + sg;
  float mm = max(max(sm_m[sg][0], sm_m[sg][1]), max(sm_m[sg][2], sm_m[sg][3]));
  float ll = 0.0f;
  float4 oo = float4(0.0f);
  for (uint s = 0u; s < 4u; s++) {
    const float w = (sm_l[sg][s] > 0.0f) ? exp(sm_m[sg][s] - mm) : 0.0f;
    ll += sm_l[sg][s] * w;
    oo += sm_o[sg][s][lane] * w;
  }
  const float4 out4 = oo / max(ll, 1e-30f);
  const uint K_tot = a.nh * a.hd;
  const uint k0 = qh * a.hd + lane * 4u;
  out_frag[frag_off(a.row0 + row, k0 + 0u, K_tot)] = act_t(out4.x);
  out_frag[frag_off(a.row0 + row, k0 + 1u, K_tot)] = act_t(out4.y);
  out_frag[frag_off(a.row0 + row, k0 + 2u, K_tot)] = act_t(out4.z);
  out_frag[frag_off(a.row0 + row, k0 + 3u, K_tot)] = act_t(out4.w);
}

// 8b. Split-K SWA-2048 Block Attention for ctx_len > 128. Grid: (B, nh / 4, n_splits), TG: 128 threads.
kernel void df2_attn_split(device const float4* Q [[buffer(0)]],
                           device const bfloat4* K_ctx [[buffer(1)]],
                           device const bfloat4* V_ctx [[buffer(2)]],
                           device const bfloat4* K_blk [[buffer(3)]],
                           device const bfloat4* V_blk [[buffer(4)]],
                           device float* part_out [[buffer(5)]],
                           constant Df2AttnArgs& a [[buffer(6)]],
                           device const uint* gpu_acc [[buffer(7)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tg.x, qg = tg.y, sp = tg.z;
  const uint sg = tid >> 5, lane = tid & 31u;
  const uint h0 = qg * 4u;
  const uint kvh = h0 / (a.nh / a.nkv);
  const uint ctx_len = a.use_acc ? gpu_acc[3] : a.ctx_len;
  const uint q_abs = ctx_len + row;
  const uint t_start = (q_abs + 1u > a.window) ? (q_abs + 1u - a.window) : 0u;
  const uint total_ctx = (ctx_len > t_start) ? (ctx_len - t_start) : 0u;
  const uint chunk = (total_ctx + a.n_splits - 1u) / a.n_splits;
  const uint t0 = t_start + sp * chunk;
  const uint t1 = min(ctx_len, t0 + chunk);

  const float scale = rsqrt(float(a.hd));
  const size_t q_base = size_t(row) * a.nh + h0;
  const float4 q0 = Q[(q_base + 0u) * 32u + lane] * scale;
  const float4 q1 = Q[(q_base + 1u) * 32u + lane] * scale;
  const float4 q2 = Q[(q_base + 2u) * 32u + lane] * scale;
  const float4 q3 = Q[(q_base + 3u) * 32u + lane] * scale;

  float m0 = -1e30f, l0 = 0.0f; float4 o0 = float4(0.0f);
  float m1 = -1e30f, l1 = 0.0f; float4 o1 = float4(0.0f);
  float m2 = -1e30f, l2 = 0.0f; float4 o2 = float4(0.0f);
  float m3 = -1e30f, l3 = 0.0f; float4 o3 = float4(0.0f);

  for (uint t = t0 + sg; t < t1; t += 4u) {
    const uint sl = t % a.cap;
    const size_t kv_off = (size_t(sl) * a.nkv + kvh) * 32u + lane;
    const float4 k4 = float4(K_ctx[kv_off]);
    const float4 v4 = float4(V_ctx[kv_off]);
    { const float s = simd_sum(dot(q0, k4)); const float mn = max(m0, s); const float al = (l0 > 0.0f) ? exp(m0 - mn) : 0.0f; const float p = exp(s - mn); o0 = fma(p, v4, o0 * al); l0 = l0 * al + p; m0 = mn; }
    { const float s = simd_sum(dot(q1, k4)); const float mn = max(m1, s); const float al = (l1 > 0.0f) ? exp(m1 - mn) : 0.0f; const float p = exp(s - mn); o1 = fma(p, v4, o1 * al); l1 = l1 * al + p; m1 = mn; }
    { const float s = simd_sum(dot(q2, k4)); const float mn = max(m2, s); const float al = (l2 > 0.0f) ? exp(m2 - mn) : 0.0f; const float p = exp(s - mn); o2 = fma(p, v4, o2 * al); l2 = l2 * al + p; m2 = mn; }
    { const float s = simd_sum(dot(q3, k4)); const float mn = max(m3, s); const float al = (l3 > 0.0f) ? exp(m3 - mn) : 0.0f; const float p = exp(s - mn); o3 = fma(p, v4, o3 * al); l3 = l3 * al + p; m3 = mn; }
  }
  if (sp == 0u) {
    for (uint j = sg; j <= row; j += 4u) {
      const size_t kv_off = (size_t(j) * a.nkv + kvh) * 32u + lane;
      const float4 k4 = float4(K_blk[kv_off]);
      const float4 v4 = float4(V_blk[kv_off]);
      { const float s = simd_sum(dot(q0, k4)); const float mn = max(m0, s); const float al = (l0 > 0.0f) ? exp(m0 - mn) : 0.0f; const float p = exp(s - mn); o0 = fma(p, v4, o0 * al); l0 = l0 * al + p; m0 = mn; }
      { const float s = simd_sum(dot(q1, k4)); const float mn = max(m1, s); const float al = (l1 > 0.0f) ? exp(m1 - mn) : 0.0f; const float p = exp(s - mn); o1 = fma(p, v4, o1 * al); l1 = l1 * al + p; m1 = mn; }
      { const float s = simd_sum(dot(q2, k4)); const float mn = max(m2, s); const float al = (l2 > 0.0f) ? exp(m2 - mn) : 0.0f; const float p = exp(s - mn); o2 = fma(p, v4, o2 * al); l2 = l2 * al + p; m2 = mn; }
      { const float s = simd_sum(dot(q3, k4)); const float mn = max(m3, s); const float al = (l3 > 0.0f) ? exp(m3 - mn) : 0.0f; const float p = exp(s - mn); o3 = fma(p, v4, o3 * al); l3 = l3 * al + p; m3 = mn; }
    }
  }

  threadgroup float sm_m[4][4], sm_l[4][4];
  threadgroup float4 sm_o[4][4][32];
  if (lane == 0u) {
    sm_m[0][sg] = m0; sm_l[0][sg] = l0;
    sm_m[1][sg] = m1; sm_l[1][sg] = l1;
    sm_m[2][sg] = m2; sm_l[2][sg] = l2;
    sm_m[3][sg] = m3; sm_l[3][sg] = l3;
  }
  sm_o[0][sg][lane] = o0;
  sm_o[1][sg][lane] = o1;
  sm_o[2][sg][lane] = o2;
  sm_o[3][sg][lane] = o3;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint qh = h0 + sg;
  float mm = max(max(sm_m[sg][0], sm_m[sg][1]), max(sm_m[sg][2], sm_m[sg][3]));
  float ll = 0.0f;
  float4 oo = float4(0.0f);
  for (uint s = 0u; s < 4u; s++) {
    const float w = (sm_l[sg][s] > 0.0f) ? exp(sm_m[sg][s] - mm) : 0.0f;
    ll += sm_l[sg][s] * w;
    oo += sm_o[sg][s][lane] * w;
  }
  device float* dst = part_out + ((size_t(row) * a.nh + qh) * a.n_splits + sp) * 130u;
  dst[lane * 4u + 0u] = oo.x;
  dst[lane * 4u + 1u] = oo.y;
  dst[lane * 4u + 2u] = oo.z;
  dst[lane * 4u + 3u] = oo.w;
  if (lane == 0u) { dst[128u] = mm; dst[129u] = ll; }
}

// 8c. Reduce n_splits partials -> out_frag [B, nh * hd]. Grid: (B, nh, 1), TG: 32 threads.
kernel void df2_attn_reduce(device const float* part_out [[buffer(0)]],
                            device act_t* out_frag [[buffer(1)]],
                            constant Df2AttnArgs& a [[buffer(2)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_threadgroup]]) {
  const uint row = tg.x, qh = tg.y;
  device const float* base = part_out + (size_t(row) * a.nh + qh) * a.n_splits * 130u;
  float mm = -1e30f;
  for (uint sp = 0u; sp < a.n_splits; sp++) {
    if (base[sp * 130u + 129u] > 0.0f) mm = max(mm, base[sp * 130u + 128u]);
  }
  float ll = 0.0f;
  float4 oo = float4(0.0f);
  for (uint sp = 0u; sp < a.n_splits; sp++) {
    const float ls = base[sp * 130u + 129u];
    if (ls <= 0.0f) continue;
    const float w = exp(base[sp * 130u + 128u] - mm);
    ll += ls * w;
    const float4 v4 = float4(base[sp * 130u + lane * 4u + 0u], base[sp * 130u + lane * 4u + 1u],
                             base[sp * 130u + lane * 4u + 2u], base[sp * 130u + lane * 4u + 3u]);
    oo = fma(w, v4, oo);
  }
  const float4 out4 = oo / max(ll, 1e-30f);
  const uint K_tot = a.nh * a.hd;
  const uint k0 = qh * a.hd + lane * 4u;
  out_frag[frag_off(a.row0 + row, k0 + 0u, K_tot)] = act_t(out4.x);
  out_frag[frag_off(a.row0 + row, k0 + 1u, K_tot)] = act_t(out4.y);
  out_frag[frag_off(a.row0 + row, k0 + 2u, K_tot)] = act_t(out4.z);
  out_frag[frag_off(a.row0 + row, k0 + 3u, K_tot)] = act_t(out4.w);
}

// 9a. Exact Top-16 over V_valid logits (Stage 1: Grid (rows, n_blk, 1), TG 256).
struct Df2TopkArgs { uint V_valid, V_pad, mapped, n_blk; };
#ifdef DF2_SIMD_TOPK
// Each SIMD group nominates its best (logit, original head index). All
// eight groups independently reduce those eight nominees, so no broadcast
// barrier is needed. Alternate slots: the next iteration's barrier protects
// the previous read before its slot can be reused.
template <uint N>
static inline void df2_pick16(thread float (&lv)[N], thread uint (&li)[N],
                              threadgroup float* sv, threadgroup uint* si,
                              device float* values, device uint* indices,
                              device const uint* ids_map, bool mapped, uint tid) {
  const uint lane = tid & 31u;
  for (uint k = 0; k < 16u; ++k) {
    float v = lv[0];
    uint id = li[0];
    #pragma unroll
    for (uint j = 1; j < N; ++j) {
      const bool better = lv[j] > v || (lv[j] == v && li[j] < id);
      v = better ? lv[j] : v;
      id = better ? li[j] : id;
    }
    const float best = simd_max(v);
    const uint idx = simd_min(v == best ? id : 0xffffffffu);
    const uint base = (k & 1u) * 8u;
    if (lane == 0u) {
      sv[base + (tid >> 5)] = best;
      si[base + (tid >> 5)] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint slot = base + (lane & 7u);
    const float winner = simd_max(sv[slot]);
    const uint pick = simd_min(sv[slot] == winner ? si[slot] : 0xffffffffu);
    if (tid == 0u) {
      values[k] = winner;
      indices[k] = mapped && pick != 0xffffffffu ? ids_map[pick] : pick;
    }
    #pragma unroll
    for (uint j = 0; j < N; ++j) {
      if (li[j] == pick) { lv[j] = -INFINITY; li[j] = 0xffffffffu; }
    }
  }
}
#endif

kernel void df2_topk16_p1(device const float* logits [[buffer(0)]],
                          device float* part_v [[buffer(1)]],
                          device uint* part_i [[buffer(2)]],
                          constant Df2TopkArgs& a [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tg.x, blk = tg.y;
  device const float* lr = logits + size_t(row) * a.V_pad;
  const uint stride = a.n_blk * 256u;
#ifdef DF2_SIMD_TOPK
#ifdef DF2_SUB_MERGE
  constexpr uint slots = 8u;  // 16 blocks x 256 threads x 8 logits
#else
  constexpr uint slots = 16u;
#endif
  float lv[slots];
  uint li[slots];
  #pragma unroll
  for (uint j = 0; j < slots; ++j) {
    const uint v = blk * 256u + tid + j * stride;
    lv[j] = v < a.V_valid ? lr[v] : -INFINITY;
    li[j] = v < a.V_valid ? v : 0xffffffffu;
  }
  threadgroup float sv[16];
  threadgroup uint si[16];
  const size_t out = (size_t(row) * a.n_blk + blk) * 16u;
  df2_pick16<slots>(lv, li, sv, si, part_v + out, part_i + out, part_i, false, tid);
#else
  float lv[16];
  uint li[16];
  uint n = 0u;
  for (uint v = blk * 256u + tid; v < a.V_valid && n < 16u; v += stride) {
    lv[n] = lr[v];
    li[n] = v;
    n++;
  }
  threadgroup float sm_v[8];
  threadgroup uint sm_i[8];
  const size_t out_base = (size_t(row) * a.n_blk + blk) * 16u;
  for (uint k = 0u; k < 16u; k++) {
    float bv = -1e30f; uint bi = 0xFFFFFFFFu; uint bj = 16u;
    for (uint j = 0u; j < n; j++) {
      if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) { bv = lv[j]; bi = li[j]; bj = j; }
    }
    float sv = bv; uint si = bi;
    for (ushort d = 16; d > 0; d >>= 1) {
      const float ov = simd_shuffle_down(sv, d);
      const uint oi = simd_shuffle_down(si, d);
      if (ov > sv || (ov == sv && oi < si)) { sv = ov; si = oi; }
    }
    if ((tid & 31u) == 0u) { sm_v[tid >> 5] = sv; sm_i[tid >> 5] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float fv = sm_v[0]; uint fi = sm_i[0];
      for (uint s = 1u; s < 8u; s++) {
        if (sm_v[s] > fv || (sm_v[s] == fv && sm_i[s] < fi)) { fv = sm_v[s]; fi = sm_i[s]; }
      }
      sm_v[0] = fv; sm_i[0] = fi;
      part_v[out_base + k] = fv;
      part_i[out_base + k] = fi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (bj < n && bi == sm_i[0]) lv[bj] = -1e30f;
  }
#endif
}

// 9b. Exact Top-16 Stage 2: merge n_blk x 16 partials -> [rows, 16] (maps through sub_ids if mapped).
kernel void df2_topk16_p2(device const float* part_v [[buffer(0)]],
                          device const uint* part_i [[buffer(1)]],
                          device float* top_v [[buffer(2)]],
                          device uint* top_i [[buffer(3)]],
                          device const uint* sub_ids [[buffer(4)]],
                          constant Df2TopkArgs& a [[buffer(5)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
  const uint n_in = a.n_blk * 16u;
  const size_t in_base = size_t(row) * n_in;
#ifdef DF2_SIMD_TOPK
  float lv[4];
  uint li[4];
  #pragma unroll
  for (uint j = 0; j < 4u; ++j) {
    const uint i = tid + j * 256u;
    lv[j] = i < n_in ? part_v[in_base + i] : -INFINITY;
    li[j] = i < n_in ? part_i[in_base + i] : 0xffffffffu;
  }
  threadgroup float sv[16];
  threadgroup uint si[16];
  df2_pick16<4>(lv, li, sv, si, top_v + row * 16u, top_i + row * 16u, sub_ids, a.mapped != 0u, tid);
#else
  float lv[4];
  uint li[4];
  uint n = 0u;
  for (uint idx = tid; idx < n_in && n < 4u; idx += 256u) {
    lv[n] = part_v[in_base + idx];
    li[n] = part_i[in_base + idx];
    n++;
  }
  threadgroup float sm_v[8];
  threadgroup uint sm_i[8];
  const size_t out_base = size_t(row) * 16u;
  for (uint k = 0u; k < 16u; k++) {
    float bv = -1e30f; uint bi = 0xFFFFFFFFu; uint bj = 4u;
    for (uint j = 0u; j < n; j++) {
      if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) { bv = lv[j]; bi = li[j]; bj = j; }
    }
    float sv = bv; uint si = bi;
    for (ushort d = 16; d > 0; d >>= 1) {
      const float ov = simd_shuffle_down(sv, d);
      const uint oi = simd_shuffle_down(si, d);
      if (ov > sv || (ov == sv && oi < si)) { sv = ov; si = oi; }
    }
    if ((tid & 31u) == 0u) { sm_v[tid >> 5] = sv; sm_i[tid >> 5] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float fv = sm_v[0]; uint fi = sm_i[0];
      for (uint s = 1u; s < 8u; s++) {
        if (sm_v[s] > fv || (sm_v[s] == fv && sm_i[s] < fi)) { fv = sm_v[s]; fi = sm_i[s]; }
      }
      sm_v[0] = fv; sm_i[0] = fi;
      top_v[out_base + k] = fv;
      top_i[out_base + k] = (a.mapped && fi < a.V_valid) ? sub_ids[fi] : fi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (bj < n && bi == sm_i[0]) lv[bj] = -1e30f;
  }
#endif
}

static inline ulong df2_mix64(ulong v) {
  v += 0x9E3779B97F4A7C15ul;
  v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ul;
  v = (v ^ (v >> 27)) * 0x94D049BB133111EBul;
  return v ^ (v >> 31);
}
static inline float df2_gumbel(uint s0, uint s1, uint pos, uint tok) {
  ulong h = df2_mix64((ulong(s1) << 32) | ulong(s0));
  h = df2_mix64(h ^ (ulong(pos) * 0x9E3779B97F4A7C15ul + ulong(tok)));
  const float u = clamp(float(h >> 40) * (1.0f / 16777216.0f), 1e-7f, 1.0f - 1e-7f);
  return -log(-log(u));
}

// The target's decode sampling noise (ops.metal sample_rows / sample_merge), bit for bit: drafting with the same
// noise as the verify makes a draft land whenever the selector ranks the target's own perturbed winner first.
static inline float df2_gumbel_target(uint s0, uint s1, uint pos, uint t) {
  const ulong seed = (ulong(s1) << 32) | ulong(s0);
  const ulong h = df2_mix64(seed ^ df2_mix64(ulong(pos) * 0x9E3779B97F4A7C15ul ^ (ulong(t) << 1)));
  const float u = (float((h >> 41) & 0x7FFFFFul) + 0.5f) / 8388608.0f;
  return -log(-log(u));
}

// 10. DFlash2 Candidate Path Selector (rank=256, top_k=16, greedy + coupled Gumbel-max).
// Grid: (1, 1, 1), TG: 256 threads.
struct Df2SelArgs { uint gamma, anchor_tok, pos0, seed0, seed1; float inv_temp, softcap; uint coupled; float scale; uint use_acc; };
kernel void df2_select(
#ifdef DF2_SUB_MERGE
                       device const float* part_v [[buffer(0)]],
                       device const uint* part_i [[buffer(1)]],
                       device const uint* sub_ids [[buffer(9)]],
                       device uint* debug_ids [[buffer(10)]],
#else
                       device const float* unary [[buffer(0)]],
                       device const uint* cand_ids [[buffer(1)]],
#endif
                       device const float* h_sel [[buffer(2)]],
                       device const bfloat* pred_cb [[buffer(3)]],
                       device const bfloat* succ_cb [[buffer(4)]],
                       device uint* draft_out [[buffer(5)]],
                       constant Df2SelArgs& a [[buffer(6)]],
                       device float* sel_dbg [[buffer(7)]],  // [p][17]: 16 selector scores, then the pick
                       device const uint* gpu_acc [[buffer(8)]],
                       uint tid [[thread_index_in_threadgroup]]) {
  // 8 simdgroups process 8 candidates in parallel (2 iterations for 16 candidates); each lane handles 8 dims via bfloat4.
  const uint sg = tid >> 5;
  const uint lane = tid & 31u;
  const uint d0 = lane * 8u;
#ifdef DF2_SUB_MERGE
  // One SIMD group merges one row. Even and odd ranks split the 16 sorted
  // lists into 32 sorted subsequences. Only the winning lane advances.
  // Resolve ties in head space before mapping, exactly as in stage 2.
  threadgroup float unary[256];
  threadgroup uint cand_ids[256];
  for (uint p = sg; p < a.gamma; p += 8u) {
    float v[8];
    uint id[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; j++) {
      const uint i = p * 256u + (lane >> 1) * 16u + (lane & 1u) + j * 2u;
      v[j] = part_v[i];
      id[j] = part_i[i];
    }
    uint mine = 0u;
    float value = 0.0f;
    for (uint k = 0u; k < 16u; k++) {
      const float best = simd_max(v[0]);
      const uint pick = simd_min(v[0] == best ? id[0] : 0xffffffffu);
      if (lane == k) { mine = pick; value = best; }
      if (id[0] == pick) {
        #pragma unroll
        for (uint j = 0u; j < 7u; j++) { v[j] = v[j + 1u]; id[j] = id[j + 1u]; }
        v[7] = -INFINITY;
        id[7] = 0xffffffffu;
      }
    }
    if (lane < 16u) {
      const uint i = p * 16u + lane;
      const uint tok = mine == 0xffffffffu ? mine : sub_ids[mine];
      unary[i] = value;
      cand_ids[i] = tok;
      debug_ids[i] = tok;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
  threadgroup float scores[16];
  threadgroup uint prev_tok;
  if (tid == 0u) prev_tok = a.use_acc ? gpu_acc[2] : a.anchor_tok;
  const uint pos0 = a.use_acc ? (gpu_acc[3] + 1u) : a.pos0;
#ifdef DF2_SIMD_SEL
  // The random draw depends on the candidate, not on the selected prefix.
  // Prepare every draw in parallel while initializing prev_tok. The host
  // bounds gamma by the 16-row decode tile (7 for the 5L overlay).
  threadgroup float noise[256];
  if (a.inv_temp > 0.0f && tid < a.gamma * 16u) {
    const uint ct = cand_ids[tid];
    const uint pos = pos0 + (tid >> 4);
    noise[tid] = a.coupled ? df2_gumbel_target(a.seed0, a.seed1, pos, ct)
                           : df2_gumbel(a.seed0, a.seed1, pos, ct);
  }
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv_cap = (a.softcap > 0.0f) ? (1.0f / a.softcap) : 0.0f;
  for (uint p = 0u; p < a.gamma; p++) {
    const uint pt = prev_tok;
    float4 ph0 = float4(0.0f), ph1 = float4(0.0f);
    if (pt != 0xffffffffu) {
      device const bfloat4* pr = (device const bfloat4*)(pred_cb + size_t(pt) * 256u + d0);
      device const float4* hs = (device const float4*)(h_sel + size_t(p) * 256u + d0);
      ph0 = float4(pr[0]) * hs[0];
      ph1 = float4(pr[1]) * hs[1];
    }
    for (uint it = 0u; it < 2u; it++) {
      const uint k = sg + it * 8u;
      const uint cid = cand_ids[size_t(p) * 16u + k];
      float prod = 0.0f;
      if (cid != 0xffffffffu) {
        device const bfloat4* sr = (device const bfloat4*)(succ_cb + size_t(cid) * 256u + d0);
        prod = simd_sum(dot(ph0, float4(sr[0])) + dot(ph1, float4(sr[1])));
      }
      if (lane == 0u) {
        float sc = (cid == 0xffffffffu) ? -INFINITY : (unary[size_t(p) * 16u + k] + prod);
        if (cid != 0xffffffffu && a.softcap > 0.0f) sc = tanh(sc * inv_cap) * a.softcap;
        scores[k] = sc;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef DF2_SIMD_SEL
    if (sg == 0u) {
      const uint k = lane & 15u;
      const float sc = scores[k];
      const float val = a.inv_temp > 0.0f ? sc * a.scale * a.inv_temp + noise[p * 16u + k] : sc;
      const float best = simd_max(val);
      // Both halves vote on the same 16 candidates. Match the serial
      // scan's first-index tie break, including greedy mode.
      const uint pick = simd_min(val == best ? k : 16u) & 15u;
      if (lane < 16u) sel_dbg[p * 17u + lane] = sc;
      if (lane == 0u) {
        const uint tok = cand_ids[p * 16u + pick];
        sel_dbg[p * 17u + 16u] = float(pick);
        draft_out[p] = tok;
        prev_tok = tok;
      }
    }
#else
    if (tid == 0u) {
      float mx = -1e30f;
      uint pick = 0u;
      if (a.inv_temp > 0.0f) {
        for (uint k = 0u; k < 16u; k++) {
          const uint ct = cand_ids[size_t(p) * 16u + k];
          const float g = scores[k] * a.scale * a.inv_temp + (a.coupled ? df2_gumbel_target(a.seed0, a.seed1, pos0 + p, ct)
                                                              : df2_gumbel(a.seed0, a.seed1, pos0 + p, ct));
          if (g > mx) { mx = g; pick = k; }
        }
      } else {
        for (uint k = 0u; k < 16u; k++) {
          if (scores[k] > mx) { mx = scores[k]; pick = k; }
        }
      }
      const uint tok = cand_ids[size_t(p) * 16u + pick];
      for (uint k = 0u; k < 16u; k++) sel_dbg[p * 17u + k] = scores[k];
      sel_dbg[p * 17u + 16u] = float(pick);
      draft_out[p] = tok;
      prev_tok = tok;
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
