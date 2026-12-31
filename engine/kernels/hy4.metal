// hy4: the Hy4-flash specific ops (everything that is not an mm2 / mmp matmul).
// Rows are decode / verify rows (M <= MAXM) unless a kernel says otherwise. f32 everywhere except
// the bf16 matmul operands (frag layout, see mm2.metal) and the bf16 latent cache.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Latent rows of the sparse layers are paged in 2^LAT_SHIFT-token pages: 128-token radix blocks (PAGED_KV) or
// the KV pager's smaller arena pages (HY4_KV_PAGER, lat_tab entries are global arena pages).
#ifndef LAT_SHIFT
#define LAT_SHIFT 7
#endif
#define LAT_MASK ((1u << LAT_SHIFT) - 1u)
#ifdef LANES
struct LaneState {
  device uchar* lat;
  device float* tokring;
  device bfloat* bk;
  device const uint* kv_tab;
  device const uint* lat_tab;
};
#define LANE_PARAMS , device const LaneState* lt [[buffer(12)]], device const uint* row_lane [[buffer(13)]], device const uint* row_pos [[buffer(14)]]
#define ROW_POS(m) (row_pos[m])
#ifdef PAGED_KV
#define KV_TAB_PARAM
#define PAGED_POS(t) ((kv_tab[(t) >> 7] << 7) | ((t) & 127u))
#define LAT_POS(t) ((kv_tab[(t) >> LAT_SHIFT] << LAT_SHIFT) | ((t) & LAT_MASK))
#define PAGED_GRP(g) ((kv_tab[(g) >> 5] << 5) | ((g) & 31u))
#else
#define KV_TAB_PARAM
#define PAGED_POS(t) (t)
#define LAT_POS(t) (t)
#define PAGED_GRP(g) (g)
#endif
#else
#define LANE_PARAMS
#define ROW_POS(m) (a.p0 + (m))
#ifdef PAGED_KV
#define KV_TAB_PARAM , device const uint* kv_tab [[buffer(15)]]
#define PAGED_POS(t) ((kv_tab[(t) >> 7] << 7) | ((t) & 127u))
#define LAT_POS(t) ((kv_tab[(t) >> LAT_SHIFT] << LAT_SHIFT) | ((t) & LAT_MASK))
#define PAGED_GRP(g) ((kv_tab[(g) >> 5] << 5) | ((g) & 31u))
#else
#define KV_TAB_PARAM
#define PAGED_POS(t) (t)
#define LAT_POS(t) (t)
#define PAGED_GRP(g) (g)
#endif
#endif

// A physical key group contains four tokens, each key spans 128 BF16s.
// The directory and the real key buffers are both in the slot residency set.
#ifdef H4_BK_GROUPS
struct H4KeySlab { device bfloat* keys; };
#define KEY_GROUP(tab, g) (reinterpret_cast<device const H4KeySlab*>(tab)[(g) / H4_BK_GROUPS].keys + size_t((g) & (H4_BK_GROUPS - 1u)) * 128u)
#else
#define KEY_GROUP(tab, g) ((tab) + size_t(g) * 128u)
#endif

#include "common.metal"
#include "sampling.metal"

// ------------------------------------------------------------------ embedding
struct EmbArgs { uint M, H, HC; };
kernel void h4_embed(device const uint* ids [[buffer(0)]], device const bfloat* E [[buffer(1)]],
                     device float* h [[buffer(2)]], constant EmbArgs& a [[buffer(3)]],
                     uint2 g [[thread_position_in_grid]]) {
  const uint c = g.x, m = g.y;
  if (c >= a.H || m >= a.M) return;
  const float v = float(E[size_t(ids[m]) * a.H + c]);
  for (uint s = 0; s < a.HC; s++) h[(size_t(m) * a.HC + s) * a.H + c] = v;
}

// Multimodal embedding: scatter precomputed visual embeddings (vis_idx[m] >= 0) else token embed.
kernel void h4_embed_vis(device const uint* ids [[buffer(0)]], device const bfloat* E [[buffer(1)]],
                         device const float* vis [[buffer(2)]], device const int* vis_idx [[buffer(3)]],
                         device float* h [[buffer(4)]], constant EmbArgs& a [[buffer(5)]],
                         uint2 g [[thread_position_in_grid]]) {
  const uint c = g.x, m = g.y;
  if (c >= a.H || m >= a.M) return;
  const int vi = vis_idx[m];
  const float v = vi >= 0 ? vis[size_t(vi) * a.H + c] : float(E[size_t(ids[m]) * a.H + c]);
  for (uint s = 0; s < a.HC; s++) h[(size_t(m) * a.HC + s) * a.H + c] = v;
}

// ------------------------------------------------------------------ hyper-connections
// Two-pass hyper-connection read-in over NP channel slices (grid (NP, M), 256 threads): pass 1 injects and
// writes per-slice partials [m][slice][18] = 8 mix dots, then the 10 Gram terms <h_s, h_t> (s <= t);
// pass 2 reduces them in slice order (every threadgroup the same way), so |flat|^2 = trace(G) and
// |x|^2 = pre' G pre come without another pass over the streams.
// mode 0: sublayer read-in (8 mixes); mode 1: head (4 mixes); mode 2: inject only (before Engram).
struct HcArgs { uint M, H, inject, mode; float eps, hc_eps, mag; uint ynorm; };  // ynorm: y = rms(y) * w (h4_rms's bits)
// Single-pass Gram-trick hyper-connection read-in (1 threadgroup of 1024 threads per row):
// Each thread holds its H/1024 (<= 4, 3 for H=3072) channels of h[4] in registers across one 18-sum
// barrier, eliminating the hcpart global round-trip, the second h[] read, and half the HC dispatches.
kernel void h4_hc_1pass(device float* h [[buffer(0)]], device const float* y [[buffer(1)]],
                        device const float* postp [[buffer(2)]], device const float* fn [[buffer(3)]],
                        device const float* base [[buffer(4)]], device const float* scale [[buffer(5)]],
                        device const float* nw [[buffer(6)]], device bfloat* xfrag [[buffer(7)]],
                        device float* xf [[buffer(8)]], device float* post [[buffer(9)]],
                        constant HcArgs& a [[buffer(10)]], device const float* yw [[buffer(11)]],
                        uint m [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                        ushort actual_ntg [[threads_per_threadgroup]]) {
#ifdef HC_3072
  constexpr ushort ntg = 1024;
  constexpr uint H = 3072, W = H * 4;
#else
  const ushort ntg = actual_ntg;
  const uint H = a.H, W = 4 * H;
#endif
#ifdef HC_3072
  threadgroup float shp[32][18];
#define HC_PARTIAL(i,sg) shp[sg][i]
#else
  threadgroup float shp[18][32];
#define HC_PARTIAL(i,sg) shp[i][sg]
#endif
  threadgroup float sh_y[32];
  threadgroup float tot18[18];
  device float* hr = h + size_t(m) * W;
  const uint nmix = a.mode == 0 ? 8 : 4;
  float yr = 1.0f;
  if (a.inject && a.ynorm) {
    device const float* xr = y + size_t(m) * H;
    float ss = 0.0f;
    for (uint c = tid; c < H; c += ntg) ss = fma(xr[c], xr[c], ss);
    yr = rsqrt(tg_sum(ss, sh_y, tid, ntg) / float(H) + a.eps);
  }
  float vreg[4][4];  // up to 4 channels per thread (H <= 4096; H=3072 uses 3)
  float acc[18];
  for (uint i = 0; i < 18; i++) acc[i] = 0.0f;
  uint kc = 0;
  for (uint c = tid; c < H; c += ntg, kc++) {
    const float yc = a.inject ? (a.ynorm ? y[size_t(m) * H + c] * yr * yw[c] : y[size_t(m) * H + c]) : 0.0f;
    float v[4];
    for (uint s = 0; s < 4; s++) {
      v[s] = hr[s * H + c];
      if (a.inject) { v[s] = fma(postp[m * 4 + s], yc, v[s]); hr[s * H + c] = v[s]; }
      vreg[kc][s] = v[s];
    }
    if (a.mode == 2) continue;
    for (uint j = 0; j < nmix; j++)
      for (uint s = 0; s < 4; s++) acc[j] = fma(fn[size_t(j) * W + s * H + c], v[s], acc[j]);
    uint q = 8;
    for (uint s = 0; s < 4; s++)
      for (uint t = s; t < 4; t++) { acc[q] = fma(v[s], v[t], acc[q]); q++; }
  }
  if (a.mode == 2) return;
  const ushort sgi = tid / 32, ns = (ntg + 31) / 32;
  for (uint i = 0; i < 18; i++) {
    const float t = simd_sum(acc[i]);
    if ((tid & 31) == 0) HC_PARTIAL(i,sgi) = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 18) {
    float t = 0.0f;
    for (ushort k = 0; k < ns; k++) t += HC_PARTIAL(tid,k);
    tot18[tid] = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float G[4][4];
  uint q = 8;
  for (uint s = 0; s < 4; s++)
    for (uint u = s; u < 4; u++) { G[s][u] = tot18[q]; G[u][s] = tot18[q]; q++; }
  const float tr = G[0][0] + G[1][1] + G[2][2] + G[3][3];
  const float r = rsqrt(tr / float(W) + a.eps);
  float pre[4];
  for (uint s = 0; s < 4; s++) pre[s] = sigm(tot18[s] * r * scale[0] + base[s]) + a.hc_eps;
  if (a.mode == 0 && tid < 4) post[m * 4 + tid] = a.mag * sigm(tot18[4 + tid] * r * scale[1] + base[4 + tid]) + a.hc_eps;
  float x2 = 0.0f;
  for (uint s = 0; s < 4; s++)
    for (uint u = 0; u < 4; u++) x2 = fma(pre[s] * pre[u], G[s][u], x2);
  const float xr = rsqrt(x2 / float(H) + a.eps);
  kc = 0;
  for (uint c = tid; c < H; c += ntg, kc++) {
    float x = 0.0f;
    for (uint s = 0; s < 4; s++) x = fma(pre[s], vreg[kc][s], x);
    const float v = x * xr * nw[c];
#ifdef HC_3072
    if (a.mode == 1)
#endif
      xf[size_t(m) * H + c] = v;
    xfrag[frag_off(m, c, H)] = bfloat(v);
  }
}
#undef HC_PARTIAL
kernel void h4_hc_part(device float* h [[buffer(0)]], device const float* y [[buffer(1)]],
                       device const float* postp [[buffer(2)]], device const float* fn [[buffer(3)]],
                       device float* part [[buffer(4)]], constant HcArgs& a [[buffer(5)]],
                       device const float* yw [[buffer(6)]],
                       uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                       uint2 ntg2 [[threads_per_threadgroup]], uint2 ng [[threadgroups_per_grid]]) {
#ifdef H4_HC_POST
  // Hot decode path. Each of twelve slices injects a normalized
  // sublayer result, then produces the same eighteen partial sums.
  // Keep the 256-way RMS and all reductions in RC1's channel order.
  constexpr uint H = 3072, W = 4*H;
  const uint m = tg.y, c = 256*tg.x + tid;
  device float* hr = h + size_t(m)*W;
  device const float* yr = y + size_t(m)*H;
  threadgroup float sh[8];
  threadgroup float sums[8][18];
  const ushort sg = tid >> 5, lane = tid & 31;
  float v[4], acc[18] = {};
  const float4 mix = *(const device float4*)(postp + 4*m);
#if (H4_HC_POST & 2)
  for (uint i = 0; i < 4; ++i) v[i] = hr[H*i+c];
  const float cw = yw[c], cy = yr[c];
#endif
#if (H4_HC_POST & 4)
  float weights[8][4];
  for (uint j = 0; j < 8; ++j)
    for (uint i = 0; i < 4; ++i)
      weights[j][i] = fn[W*j + H*i + c];
#endif
  float ss = 0;
  for (uint i = 0; i < 12; ++i) {
    const float u = yr[256*i+tid];
    ss = fma(u, u, ss);
  }
  const float sub = simd_sum(ss);
  if (!lane) sh[sg] = sub;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float norm = 0;
  for (uint i = 0; i < 8; ++i) norm += sh[i];
  const float r = rsqrt(norm / float(H) + a.eps);
#if (H4_HC_POST & 2)
  const float yc = cy * r * cw;
#else
  const float yc = yr[c] * r * yw[c];
  for (uint i = 0; i < 4; ++i) v[i] = hr[H*i+c];
#endif
  for (uint i = 0; i < 4; ++i) {
    v[i] = fma(mix[i], yc, v[i]);
    hr[i*H+c] = v[i];
  }
#pragma clang loop unroll(full)
  for (uint j = 0; j < 8; ++j)
    for (uint i = 0; i < 4; ++i) {
#if (H4_HC_POST & 4)
      acc[j] = fma(weights[j][i], v[i], acc[j]);
#else
      acc[j] = fma(fn[W*j + H*i + c], v[i], acc[j]);
#endif
    }
  uint q = 8;
  for (uint i = 0; i < 4; ++i)
    for (uint j = i; j < 4; ++j)
      acc[q++] = fma(v[i], v[j], 0.0f);
  for (uint i = 0; i < 18; ++i) {
    const float total = simd_sum(acc[i]);
    if (!lane) sums[sg][i] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 18) {
    float total = 0;
    for (uint i = 0; i < 8; ++i) total += sums[i][tid];
    part[(m * 12 + tg.x) * 18 + tid] = total;
  }
#else
#ifdef HC_3072
  constexpr ushort ntg = 256;
  constexpr uint H = 3072, W = 4 * H, per = 256;
#else
  const ushort ntg = ushort(ntg2.x);
  const uint H = a.H, W = 4 * H, per = H / ng.x;
#endif
  threadgroup float sh[32];
  const uint m = tg.y, c0 = tg.x * per;
  device float* hr = h + size_t(m) * W;
  const uint nmix = a.mode == 0 ? 8 : 4;
  // ynorm (decode): the sublayer output's RMSNorm, as h4_rms computes it (same threads, order and
  // expression), instead of a separate dispatch; every slice of the row recomputes the row's scale
  float yr = 1.0f;
  if (a.inject && a.ynorm) {
    device const float* xr = y + size_t(m) * H;
    float ss = 0.0f;
    for (uint i = tid; i < H; i += ntg) ss = fma(xr[i], xr[i], ss);
    yr = rsqrt(tg_sum(ss, sh, tid, ntg) / float(H) + a.eps);
  }
  float acc[18];
  for (uint i = 0; i < 18; i++) acc[i] = 0.0f;
  for (uint c = c0 + tid; c < c0 + per; c += ntg) {
    float v[4];
    const float yc = a.inject ? (a.ynorm ? y[size_t(m) * H + c] * yr * yw[c] : y[size_t(m) * H + c]) : 0.0f;
    for (uint s = 0; s < 4; s++) {
      v[s] = hr[s * H + c];
      if (a.inject) { v[s] = fma(postp[m * 4 + s], yc, v[s]); hr[s * H + c] = v[s]; }
    }
    if (a.mode == 2) continue;
    for (uint j = 0; j < nmix; j++)
      for (uint s = 0; s < 4; s++) acc[j] = fma(fn[size_t(j) * W + s * H + c], v[s], acc[j]);
    uint q = 8;
    for (uint s = 0; s < 4; s++)
      for (uint t = s; t < 4; t++) { acc[q] = fma(v[s], v[t], acc[q]); q++; }
  }
  if (a.mode == 2) return;
  // the 18 sums of tg_sum (simd sums, then the simdgroups' in order from 0.0f) behind one barrier
#ifdef HC_3072
  threadgroup float shp[32][18];
#define HC_PARTIAL(i,sg) shp[sg][i]
#else
  threadgroup float shp[18][32];
#define HC_PARTIAL(i,sg) shp[i][sg]
#endif
  const ushort sgi = tid / 32, ns = (ntg + 31) / 32;
  for (uint i = 0; i < 18; i++) {
    const float t = simd_sum(acc[i]);
    if ((tid & 31) == 0) HC_PARTIAL(i,sgi) = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 18) {
    float t = 0.0f;
    for (ushort k = 0; k < ns; k++) t += HC_PARTIAL(tid,k);
    part[(size_t(m) * ng.x + tg.x) * 18 + tid] = t;
  }
  (void)sh;
#endif
}
#undef HC_PARTIAL
kernel void h4_hc_fin(device const float* h [[buffer(0)]], device const float* part [[buffer(1)]],
                      device const float* base [[buffer(2)]], device const float* scale [[buffer(3)]],
                      device const float* nw [[buffer(4)]], device bfloat* xfrag [[buffer(5)]],
                      device float* xf [[buffer(6)]], device float* post [[buffer(7)]],
                      constant HcArgs& a [[buffer(8)]], constant uint& np [[buffer(9)]],
                      uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      uint2 ntg2 [[threads_per_threadgroup]], uint2 ng [[threadgroups_per_grid]]) {
  const uint m = tg.y;
  float t[18];
#ifdef HC_3072
#ifdef H4_HC_PACK
  // Four consecutive channels occupy four consecutive BF16 lanes
  // in frag_off. Reuse each set of scalar coefficients four times.
  const uint first = (tg.x * ntg2.x + tid) * 4;
  device const float4* residual = (device const float4*)(h + m*12288 + first);
#endif
  // Each lane accumulates one of the 18 columns, in the original left-to-right
  // slice order. Broadcast the sums and reuse them across all 32 channels.
  constexpr ushort ntg = 256;
  constexpr uint H = 3072, W = 4 * H;
  const ushort lane = tid & 31;
  float sum = 0.0f;
  if (lane < 18) {
    for (uint p = 0; p < 12; ++p) sum += part[(m * 12 + p) * 18 + lane];
  }
  for (ushort i = 0; i < 18; ++i) t[i] = simd_broadcast(sum, i);
#else
  const ushort ntg = ushort(ntg2.x);
  const uint H = a.H, W = 4 * H;
  for (uint i = 0; i < 18; i++) t[i] = 0.0f;
  for (uint p = 0; p < np; p++)
    for (uint i = 0; i < 18; i++) t[i] += part[(size_t(m) * np + p) * 18 + i];
#endif
  float G[4][4];
  uint q = 8;
  for (uint s = 0; s < 4; s++)
    for (uint u = s; u < 4; u++) { G[s][u] = t[q]; G[u][s] = t[q]; q++; }
  const float tr = G[0][0] + G[1][1] + G[2][2] + G[3][3];
  const float r = rsqrt(tr / float(W) + a.eps);
  float pre[4];
#ifdef H4_HC_PACK
  const uint i = lane & 3;
  const float w0 = sigm(sum * r * scale[0] + base[i]) + a.hc_eps;
  for (ushort j = 0; j < 4; ++j) pre[j] = simd_broadcast(w0,j);
  if (a.mode == 0 && tg.x == 0 && tid >= 4 && tid < 8)
    post[m*4+i] = a.mag * sigm(sum * r * scale[1] + base[tid]) + a.hc_eps;
#else
  for (uint s = 0; s < 4; s++) pre[s] = sigm(t[s] * r * scale[0] + base[s]) + a.hc_eps;
  if (a.mode == 0 && tg.x == 0 && tid < 4) post[m * 4 + tid] = a.mag * sigm(t[4 + tid] * r * scale[1] + base[4 + tid]) + a.hc_eps;
#endif
  float x2 = 0.0f;
  for (uint s = 0; s < 4; s++)
    for (uint u = 0; u < 4; u++) x2 = fma(pre[s] * pre[u], G[s][u], x2);
  const float xr = rsqrt(x2 / float(H) + a.eps);
#ifdef H4_HC_PACK
  float4 v[4];
  for (ushort j = 0; j < 4; ++j) v[j] = residual[j*768];
  const float4 norm_weight = *(device const float4*)(nw + first);
  float4 x = 0.0f;
  for (uint j = 0; j < 4; ++j) x = fma(float4(pre[j]),v[j],x);
  const float4 out = x * xr * norm_weight;
  if (a.mode == 1) *(device float4*)(xf + m*H + first) = out;
  *(device bfloat4*)(xfrag + frag_off(m,first,H)) = bfloat4(out);
#else
  device const float* hr = h + size_t(m) * W;
  const uint per = H / ng.x;
  for (uint c = tg.x * per + tid; c < (tg.x + 1) * per; c += ntg) {
    float x = 0.0f;
    for (uint s = 0; s < 4; s++) x = fma(pre[s], hr[s * H + c], x);
    const float v = x * xr * nw[c];
#ifdef HC_3072
    if (a.mode == 1)
#endif
      xf[size_t(m) * H + c] = v;
    xfrag[frag_off(m, c, H)] = bfloat(v);
  }
#endif
}

// ------------------------------------------------------------------ generic RMSNorm of a row slice
// out f32 rows [M][D] (stride ldo) and/or a bf16 frag [M][D]; eps per call. One threadgroup per row.
struct RmsArgs { uint M, D, ldi, off, ldo, want_f, want_frag; float eps; uint fo, fk; };  // frag column offset / width (0: D)
kernel void h4_rms(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                   device float* y [[buffer(2)]], device bfloat* yf [[buffer(3)]], constant RmsArgs& a [[buffer(4)]],
                   uint m [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                   ushort ntg [[threads_per_threadgroup]]) {
  threadgroup float sh[32];
  device const float* xr = x + size_t(m) * a.ldi + a.off;
  float ss = 0.0f;
  for (uint i = tid; i < a.D; i += ntg) ss = fma(xr[i], xr[i], ss);
  const float r = rsqrt(tg_sum(ss, sh, tid, ntg) / float(a.D) + a.eps);
  for (uint i = tid; i < a.D; i += ntg) {
    const float v = xr[i] * r * w[i];
    if (a.want_f) y[size_t(m) * a.ldo + i] = v;
    if (a.want_frag) yf[frag_off(m, a.fo + i, a.fk ? a.fk : a.D)] = bfloat(v);
  }
}

// ------------------------------------------------------------------ RoPE (interleaved pairs)
// rope tables from the host: [M][64] per base, cos[0..31] then sin[0..31] (pair j turns by inv_j)
static inline void rope_pair(thread float& x0, thread float& x1, float c, float s) {
  const float a = x0 * c - x1 * s, b = x1 * c + x0 * s;
  x0 = a; x1 = b;
}

// ------------------------------------------------------------------ latent cache rows
// bf16 (kv8=0): 576 values (1152 B).
// kv8  (kv8=1): 576 int8 then 18 f16 scales, one per 32 dims, in a 640-byte row.
// tq4  (kv8=2): TurboQuant 4-bit — Rademacher + H_32 rotated 512-dim kv_nope in 4-bit Lloyd-Max
//               Gaussian (256 B, 2 nibbles/byte in lat_phys order) + unrotated 64-dim k_rope in
//               int8 (64 B at offset 256) + 18 f16 scales (36 B at offset 320), padded to 368 B/row.
constant uint KV8_ROW = 640;
constant uint KV4_ROW = 368;
constant float TQ4_LUT[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9424f, -0.6568f, -0.3881f, -0.1284f,
     0.1284f,  0.3881f,  0.6568f,  0.9424f,  1.2562f,  1.6180f,  2.0690f,  2.7326f,
};
static inline float tq_sign(uint c, uint l) {
  uint h = (c * 32u + l) * 2654435761u;
  h ^= h >> 16;
  return (h & 1u) ? -1.0f : 1.0f;
}
static inline float tq_hadamard32(float x, ushort l) {
#pragma clang loop unroll(full)
  for (ushort s = 1; s < 32; s <<= 1) {
    const float o = simd_shuffle_xor(x, s);
    x = (l & s) ? (o - x) : (x + o);
  }
  return x * 0.176776695f;  // 1 / sqrt(32)
}
static inline uint tq4_quant(float u) {
  const float ax = abs(u);
  const uint q = uint(ax >= 0.2582f) + uint(ax >= 0.5224f) + uint(ax >= 0.7996f) + uint(ax >= 1.0993f) +
                 uint(ax >= 1.4371f) + uint(ax >= 1.8435f) + uint(ax >= 2.4008f);
  return u >= 0.0f ? (8u + q) : (7u - q);
}
static inline float latv(device const uchar* lat, uint row, uint d, uint kv8) {
  if (kv8 == 2u) {
    device const uchar* r = lat + size_t(row) * KV4_ROW;
    const float sc = float(((device const half*)(r + 320))[d >> 5]);
    if (d < 512u) {
      const uchar b = r[d >> 1];
      const uint code = (d & 1u) ? (b >> 4) : (b & 15u);
      return TQ4_LUT[code] * sc;
    }
    return float(as_type<char>(r[256u + (d - 512u)])) * sc;
  }
  if (kv8) {
    device const uchar* r = lat + size_t(row) * KV8_ROW;
    return float(as_type<char>(r[d])) * float(((device const half*)(r + 576))[d >> 5]);
  }
  return float(((device const bfloat*)lat)[size_t(row) * 576 + d]);
}
// 4 consecutive dims d..d+3 (one scale group) as bf16 operands
static inline bfloat4 latv4(device const uchar* lat, uint row, uint d, uint kv8) {
  if (kv8 == 2u) {
    device const uchar* r = lat + size_t(row) * KV4_ROW;
    const float sc = float(((device const half*)(r + 320))[d >> 5]);
    if (d < 512u) {
      const ushort p = *(device const ushort*)(r + (d >> 1));
      return bfloat4(bfloat(TQ4_LUT[p & 15u] * sc), bfloat(TQ4_LUT[(p >> 4) & 15u] * sc),
                     bfloat(TQ4_LUT[(p >> 8) & 15u] * sc), bfloat(TQ4_LUT[(p >> 12) & 15u] * sc));
    }
    const char4 c = as_type<char4>(*(device const uint*)(r + 256u + (d - 512u)));
    return bfloat4(bfloat(float(c.x) * sc), bfloat(float(c.y) * sc), bfloat(float(c.z) * sc), bfloat(float(c.w) * sc));
  }
  if (kv8) {
    device const uchar* r = lat + size_t(row) * KV8_ROW;
    const char4 c = as_type<char4>(*(device const uint*)(r + d));
    const float sc = float(((device const half*)(r + 576))[d >> 5]);
    return bfloat4(bfloat(float(c.x) * sc), bfloat(float(c.y) * sc), bfloat(float(c.z) * sc), bfloat(float(c.w) * sc));
  }
  return as_type<bfloat4>(*(device const uint2*)((device const bfloat*)lat + size_t(row) * 576 + d));
}

#ifdef PAGED_KV
// Produce logical rows using precisely the existing attention operand.
// One expansion is consumed by all the queries in the current chunk.
kernel void h4_lat_expand(device const uchar* lat [[buffer(0)]], device bfloat4* dst [[buffer(1)]],
                          device const uint* kv_tab [[buffer(2)]],
                          uint row [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
  const uint key = LAT_POS(row);
  for (uint i = tid; i < 144u; i += 128u)
    dst[size_t(row) * 144u + i] = latv4(lat, key, 4u*i, 1);
}
#endif

// Latent rows are stored with the dims of every 32-dim chunk permuted, phys(w) = 4 (w % 8) + w / 8, so
// a lane's attention operands are 4 consecutive bytes/halves for K (dims n0.. of the MMA k index, in
// physical order, Q read through the inverse) and for V (logical dims m0 + 8 j, physical 4 m0 + j).
static inline uint lat_phys(uint x) { return (x & ~31u) | ((x & 7u) << 2) | ((x >> 3) & 3u); }
static inline uint lat_logic(uint p) { return (p & ~31u) | ((p & 3u) << 3) | ((p >> 2) & 7u); }

// ------------------------------------------------------------------ attention input
// From attn.in's rows [M][Nin]: q_a -> rms -> frag (K=1024) for q_b; kv_a -> rms(512) + rope(64)
// -> latent cache row; sparse layers: indexer token key -> rms -> ring, head weights.
// One threadgroup (256) per row.
// BF16 sliding-window latents are 576 values per position. Both
// addresses use absolute positions, so wraparound needs no extra pass.
struct SwaStageArgs { uint first, src_rows, dst_rows, width; };
kernel void h4_swa_stage(device const uint4* src [[buffer(0)]], device uint4* dst [[buffer(1)]],
                         constant SwaStageArgs& a [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
                         ushort tid [[thread_index_in_threadgroup]]) {
  const uint p = a.first + group;
  const uint i = (p & (a.src_rows-1)) * a.width, j = (p & (a.dst_rows-1)) * a.width;
  for (uint k = tid; k < a.width; k += 64) dst[j+k] = src[i+k];
}

struct KvArgs { uint M, Nin, p0, ring, sparse, ikoff, iwoff, kvoff; float eps; float iw_scale; uint kv8, tok_mask; };
kernel void h4_attn_in(device const float* Y [[buffer(0)]], device const float* qa_w [[buffer(1)]],
                       device const float* kva_w [[buffer(2)]], device const float* ik_w [[buffer(3)]],
                       device const float* rope [[buffer(4)]], device bfloat* qa_frag [[buffer(5)]],
                       device uchar* lat [[buffer(6)]], device float* tokring [[buffer(7)]],
                       device float* iw [[buffer(8)]], constant KvArgs& a [[buffer(9)]],
                       uint m [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                       ushort input_ntg [[threads_per_threadgroup]] LANE_PARAMS KV_TAB_PARAM) {
  threadgroup float kr[64];
  threadgroup float lv[576];
  threadgroup float gs[18];
  device const float* yr = Y + size_t(m) * a.Nin;
  const uint pos = ROW_POS(m);
#ifdef H4_WRITE_REG
  // The single-row, lane, and correction encoders all use 256 threads.
  constexpr ushort ntg = 256;
#else
  const ushort ntg = input_ntg;
#endif
#ifdef LANES
  lat = lt[row_lane[m]].lat;
  if (a.sparse) tokring = lt[row_lane[m]].tokring;
#ifdef PAGED_KV
  device const uint* kv_tab = lt[row_lane[m]].lat_tab;
#endif
#endif
  // the three norms' sums of squares (q_a, kv latent, indexer key) behind one barrier, each summed as
  // tg_sum does (simd sums, then the simdgroups in order from 0.0f)
  device const float* kv = yr + a.kvoff;
  device const float* ik = yr + a.ikoff;
  float s3[3] = {0.0f, 0.0f, 0.0f};
  for (uint i = tid; i < 1024; i += ntg) s3[0] = fma(yr[i], yr[i], s3[0]);
  for (uint i = tid; i < 512; i += ntg) s3[1] = fma(kv[i], kv[i], s3[1]);
  if (a.sparse) for (uint i = tid; i < 128; i += ntg) s3[2] = fma(ik[i], ik[i], s3[2]);
  threadgroup float sh3[3][32];
  {
    const ushort sgi = tid / 32, ns = (ntg + 31) / 32;
    for (uint j = 0; j < 3; j++) { const float t = simd_sum(s3[j]); if ((tid & 31) == 0) sh3[j][sgi] = t; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 3; j++) { float t = 0.0f; for (ushort k = 0; k < ns; k++) t += sh3[j][k]; s3[j] = t; }
  }
  float r = rsqrt(s3[0] / 1024.0f + a.eps);
  for (uint i = tid; i < 1024; i += ntg) qa_frag[frag_off(m, i, 1024)] = bfloat(yr[i] * r * qa_w[i]);
#ifdef H4_WRITE_REG
  // One lane writes one logical dimension in the existing physical
  // permutation. Each 32-value KV8 scale stays in its owning SIMD group.
  // Both lanes in a rotary pair intentionally evaluate that same pair.
  if (a.kv8 < 2u) {
    const device float* rp = rope + size_t(m) * 64;
    const uint row = a.ring ? pos % a.ring : LAT_POS(pos);
    const float norm = rsqrt(s3[1] / 512.0f + a.eps);
#pragma clang loop unroll(full)
    for (uint part = 0; part < 3; ++part) {
      const uint d = tid + 256u * part;
      if (d >= 576u) continue;
      float v;
      if (part < 2) {
        v = kv[d] * norm * kva_w[d];
      } else {
        const uint k = tid >> 1;
        float x = kv[512u + 2*k], y = kv[513u + 2*k];
        rope_pair(x,y,rp[k],rp[32u+k]);
        v = (tid & 1u) ? y : x;
      }
      if (!a.kv8) {
        ((device bfloat*)lat)[size_t(row)*576 + lat_phys(d)] = bfloat(v);
      } else {
        device uchar* dst = lat + size_t(row) * KV8_ROW;
        const half scale = half(simd_max(abs(v)) / 127.0f);
        if (!(tid & 31u)) ((device half*)(dst+576))[d >> 5] = scale;
        const float sc = float(scale);
        dst[lat_phys(d)] = as_type<uchar>(char(sc > 0.0f ? clamp(rint(v / sc), -127.0f, 127.0f) : 0.0f));
      }
    }
    if (a.sparse) {
      if (tid < 128) {
        const float inv = rsqrt(s3[2] / 128.0f + a.eps);
        tokring[(pos & a.tok_mask) * 128 + tid] = ik[tid] * inv * ik_w[tid];
      }
      if (tid < 16) iw[m*16 + tid] = yr[a.iwoff + tid] * a.iw_scale;
    }
    return;
  }
#endif
  // kv latent
  r = rsqrt(s3[1] / 512.0f + a.eps);
  const uint row = a.ring ? pos % a.ring : LAT_POS(pos);
  for (uint i = tid; i < 512; i += ntg) lv[i] = kv[i] * r * kva_w[i];
  device const float* rp = rope + size_t(m) * 64;
  if (tid < 32) {
    float x0 = kv[512 + 2 * tid], x1 = kv[512 + 2 * tid + 1];
    rope_pair(x0, x1, rp[tid], rp[32 + tid]);
    kr[2 * tid] = x0; kr[2 * tid + 1] = x1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 64) lv[512 + tid] = kr[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (a.kv8 == 2u) {
    device uchar* lr = lat + size_t(row) * KV4_ROW;
    const ushort sgi = tid >> 5, l = tid & 31u;
    for (uint c = sgi; c < 16u; c += 8u) {
      float x = lv[c * 32u + l] * tq_sign(c, l);
      x = tq_hadamard32(x, l);
      const float rms = sqrt(simd_sum(x * x) / 32.0f);
      const half sc_h = half(rms);
      const float sc = float(sc_h);
      if (l == 0u) ((device half*)(lr + 320))[c] = sc_h;
      const uint code = tq4_quant(sc > 0.0f ? (x / sc) : 0.0f);
      const ushort l0 = ushort(lat_logic(2u * (l & 15u)));
      const ushort l1 = ushort(lat_logic(2u * (l & 15u) + 1u));
      const uint c0 = simd_shuffle(code, l0);
      const uint c1 = simd_shuffle(code, l1);
      if (l < 16u) lr[c * 16u + l] = uchar(c0 | (c1 << 4));
    }
    // Keep 64-dim k_rope (chunks 16..17) in int8 to preserve long-context RoPE phase accuracy
    if (sgi < 2u) {
      const uint c = 16u + sgi;
      const float v_log = lv[c * 32u + l];
      const float mx = simd_max(abs(v_log));
      const half sc_h = half(mx / 127.0f);
      const float sc = float(sc_h);
      if (l == 0u) ((device half*)(lr + 320))[c] = sc_h;
      const float v_phys = lv[c * 32u + lat_logic(l)];
      lr[256u + sgi * 32u + l] = as_type<uchar>(char(sc > 0.0f ? clamp(rint(v_phys / sc), -127.0f, 127.0f) : 0.0f));
    }
  } else if (a.kv8) {
    device uchar* lr = lat + size_t(row) * KV8_ROW;
    if (tid < 18) {
      float mx = 0.0f;
      for (uint i = 0; i < 32; i++) mx = max(mx, abs(lv[tid * 32 + i]));
      const half sc = half(mx / 127.0f);
      ((device half*)(lr + 576))[tid] = sc;
      gs[tid] = float(sc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 576; i += ntg) {  // i: physical position
      const float sc = gs[i >> 5];
      lr[i] = as_type<uchar>(char(sc > 0.0f ? clamp(rint(lv[lat_logic(i)] / sc), -127.0f, 127.0f) : 0.0f));
    }
  } else {
    device bfloat* lr = (device bfloat*)lat + size_t(row) * 576;
    for (uint i = tid; i < 576; i += ntg) lr[i] = bfloat(lv[lat_logic(i)]);
  }
  if (!a.sparse) return;
  r = rsqrt(s3[2] / 128.0f + a.eps);
  for (uint i = tid; i < 128; i += ntg) tokring[(pos & a.tok_mask) * 128 + i] = ik[i] * r * ik_w[i];
  if (tid < 16) iw[m * 16 + tid] = yr[a.iwoff + tid] * a.iw_scale;
}

// From q_b's rows [M][nh*256 (+2048)]: q_nope per head -> the kb matmul's per-head frag
// [head][16 rows][192]; q_rope (rotated) -> qr [M][nh][64]; sparse: indexer q (last 64 of each head
// rotated by the long base) -> iq [M][16][128]. Grid (nh + 16, M), 64 threads.
struct QArgs { uint M, nh, Nq, sparse, rs; };
kernel void h4_q_prep(device const float* Y [[buffer(0)]], device const float* rope [[buffer(1)]],
                      device const float* rope_idx [[buffer(2)]], device bfloat* qn_frag [[buffer(3)]],
                      device float* qr [[buffer(4)]], device float* iq [[buffer(5)]], constant QArgs& a [[buffer(6)]],
                      uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
  const uint hh = tg.x, m = tg.y;
  device const float* yr = Y + size_t(m) * a.Nq;
  if (hh < a.nh) {
    device const float* q = yr + hh * 256;
    device bfloat* fr = qn_frag + size_t(hh) * a.rs * 192;
    for (uint i = tid; i < 192; i += 64) fr[frag_off(m, i, 192)] = bfloat(q[i]);
    if (tid < 32) {
      device const float* rp = rope + size_t(m) * 64;
      float x0 = q[192 + 2 * tid], x1 = q[192 + 2 * tid + 1];
      rope_pair(x0, x1, rp[tid], rp[32 + tid]);
      qr[(size_t(m) * a.nh + hh) * 64 + 2 * tid] = x0;
      qr[(size_t(m) * a.nh + hh) * 64 + 2 * tid + 1] = x1;
    }
    return;
  }
  if (!a.sparse) return;
  const uint ih = hh - a.nh;
  device const float* q = yr + a.nh * 256 + ih * 128;
  auto store = [&](uint d, float v) {
#if (H4_INDEX & 512)
    ((device bfloat*)iq)[size_t(m)*2048+frag_off(ih,d,128)] = bfloat(v);
#else
    iq[(size_t(m)*16+ih)*128+d] = v;
#endif
  };
  store(tid,q[tid]);
  if (tid < 32) {
    device const float* rp = rope_idx + size_t(m) * 64;
    float x0 = q[64 + 2 * tid], x1 = q[64 + 2 * tid + 1];
    rope_pair(x0, x1, rp[tid], rp[32 + tid]);
    store(64+2*tid,x0);
    store(64+2*tid+1,x1);
  }
}

// ------------------------------------------------------------------ indexer
// Pool the groups completed by this step's rows: group g = pos / 4 when pos % 4 == 3. The token keys
// sit in the ring (32 positions). One threadgroup (128) per row; rows that close no group return.
struct PoolArgs { uint M, p0; float eps; uint tok_mask; };
kernel void h4_idx_pool(device const float* tokring [[buffer(0)]], device const float* kvp [[buffer(1)]],
                        device const float* kgp [[buffer(2)]], device const float* ape [[buffer(3)]],
                        device const float* knorm [[buffer(4)]], device const float* rope_tab [[buffer(5)]],
                        device bfloat* bk [[buffer(6)]], constant PoolArgs& a [[buffer(7)]],
                        uint m [[threadgroup_position_in_grid]], ushort c [[thread_index_in_threadgroup]] LANE_PARAMS KV_TAB_PARAM) {
  threadgroup float tk[4][128];
  threadgroup float pooled[128];
  threadgroup float sh[32];
  const uint pos = ROW_POS(m);
  if (pos % 4 != 3) return;
#ifdef LANES
  tokring = lt[row_lane[m]].tokring;
  bk = lt[row_lane[m]].bk;
#ifdef PAGED_KV
  device const uint* kv_tab = lt[row_lane[m]].kv_tab;
#endif
#endif
  const uint g = pos / 4;
  for (uint s = 0; s < 4; s++) tk[s][c] = tokring[((4 * g + s) & a.tok_mask) * 128 + c];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float v[4] = {0.0f, 0.0f, 0.0f, 0.0f}, gt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  device const float* kvp_c = kvp + size_t(c) * 128;
  device const float* kgp_c = kgp + size_t(c) * 128;
  for (uint k = 0; k < 128; k++) {
    const float wv = kvp_c[k], wg = kgp_c[k];
    for (uint s = 0; s < 4; s++) {
      const float t = tk[s][k];
      v[s] = fma(wv, t, v[s]);
      gt[s] = fma(wg, t, gt[s]);
    }
  }
  float mx = -INFINITY;
  for (uint s = 0; s < 4; s++) {
    gt[s] += ape[s * 128 + c];
    mx = max(mx, gt[s]);
  }
  float den = 0.0f, num = 0.0f;
  for (uint s = 0; s < 4; s++) { const float e = exp(gt[s] - mx); den += e; num = fma(e, v[s], num); }
  const float p = num / den;
  const float r = rsqrt(tg_sum(p * p, sh, c, 128) / 128.0f + a.eps);
  pooled[c] = p * r * knorm[c];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // rope on the last 64 at the group's first position: the host table row for that position
  float o = pooled[c];
  if (c >= 64) {
    const uint j = (c - 64) / 2;
    device const float* rp = rope_tab + size_t(m) * 64;  // row m holds position 4g (host-filled)
    const float x0 = pooled[64 + 2 * j], x1 = pooled[64 + 2 * j + 1];
    o = (c & 1) ? x1 * rp[j] + x0 * rp[32 + j] : x0 * rp[j] - x1 * rp[32 + j];
  }
  KEY_GROUP(bk, PAGED_GRP(g))[c] = bfloat(o);
}

// scores[m][g] = sum_h w_h relu(q_h . k_g) for g < pos / 4 on the matrix units: per simdgroup
// S[16 heads][32 groups] = q . k over 4 k-steps of 32 dims (q as bf16 hi + lo, keys bf16), then
// sum_h w_h relu(S) across the lanes (256 groups per threadgroup, 8 simdgroups of 32).
#ifndef H4_INDEX
#define H4_INDEX 0
#endif
#if (H4_INDEX & 2)
#define H4_IDX_COMPACT 1
#endif
#if ((H4_INDEX & 6) == 6)
#define H4_IDX_EARLY 1
#endif
#if (H4_INDEX & 8)
#define H4_IDX_BANKS 4
#else
#define H4_IDX_BANKS 1
#endif
struct ScoreArgs { uint M, p0, dense_max, gmax, row0; };
kernel void h4_idx_score_mma(device const float* iq [[buffer(0)]], device const float* iw [[buffer(1)]],
                             device const bfloat* bk [[buffer(2)]], device float* scores [[buffer(3)]],
                             constant ScoreArgs& a [[buffer(4)]],
                             uint2 tile [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort l [[thread_index_in_simdgroup]] LANE_PARAMS KV_TAB_PARAM) {
#ifdef H4_SCORE_FLIP
  const uint2 tg = tile.yx;
#else
  const uint2 tg = tile;
#endif
#if defined(H4_PAIRED_SCORE) && !defined(LANES)
  // Consecutive queries use the same pooled keys. Each row has an
  // independent FP32 accumulator and its own causal bound.
  constexpr uint step = H4_PAIRED_SCORE;
  const uint row0 = step * tg.y, first = a.row0 + row0;
  if (first >= a.M) return;
  const uint last = min(first + step - 1u, a.M - 1u);
  const uint maxpos = a.p0 + last;
  if (maxpos < a.dense_max) return;
  const uint groups = maxpos / 4, g0 = tg.x * 256 + sg * 32;
  if (g0 >= groups) return;
  const uint page = simd_broadcast(uint(PAGED_GRP(g0)), ushort(0));
  const ushort m0 = ((l >> 1) & 3) + 4 * (l >> 4), n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1);
  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto qh = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto wb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto c0 = op.template get_destination_cooperative_tensor<decltype(qh), decltype(wb), float>();
  auto c1 = op.template get_destination_cooperative_tensor<decltype(qh), decltype(wb), float>();
  for (int i = 0; i < 16; ++i) { c0[i] = 0.0f; c1[i] = 0.0f; }
#if H4_PAIRED_SCORE == 4
  auto c2 = op.template get_destination_cooperative_tensor<decltype(qh), decltype(wb), float>();
  auto c3 = op.template get_destination_cooperative_tensor<decltype(qh), decltype(wb), float>();
  for (int i=0; i<16; ++i) { c2[i]=0.0f; c3[i]=0.0f; }
#endif
  for (uint ks = 0; ks < 4; ++ks) {
    for (uint qq = 0; qq < 4; ++qq) {
      const uint sub = m0 + 8*qq;
      for (uint hh = 0; hh < 2; ++hh) {
        const uint c = ks*32 + n0 + 16*hh;
        const bfloat4 w = g0 + sub < groups
            ? *(device const bfloat4*)(KEY_GROUP(bk, page + sub) + c)
            : bfloat4(0);
        for (uint e = 0; e < 4; ++e) wb[hh*16 + qq*4 + e] = w[e];
      }
    }
#pragma clang loop unroll(full)
    for (uint j = 0; j < step; ++j) {
      const size_t q0 = size_t(min(first+j,last))*2048;
#if (H4_INDEX & 512)
      device const bfloat4* q = (device const bfloat4*)((device const bfloat*)iq+q0+ks*512+l*16);
      for (uint i=0; i<4; ++i) {
        const bfloat4 v = q[i];
        for (uint e=0; e<4; ++e) qh[4*i+e]=v[e];
      }
#else
      device const float* q = iq + q0;
      for (uint i = 0; i < 16; ++i) {
        const uint h = m0 + 8 * ((i >> 2) & 1), d = ks*32 + n0 + (i&3) + 16*(i>>3);
        qh[i] = bfloat(q[h*128+d]);
      }
#endif
      if (!j) op.run(qh,wb,c0);
      else if (j==1) op.run(qh,wb,c1);
#if H4_PAIRED_SCORE == 4
      else if (j==2) op.run(qh,wb,c2);
      else op.run(qh,wb,c3);
#endif
    }
  }
#pragma clang loop unroll(full)
  for (uint j = 0; j < step; ++j) {
    const uint m = first + j, pos = a.p0 + m;
    if (m > last || pos < a.dense_max) continue;
    const float w0 = iw[m * 16 + m0], w1 = iw[m * 16 + m0 + 8];
    for (uint k = 0; k < 8; ++k) {
      const uint i = (k & 3) + 8*(k >> 2);
#if H4_PAIRED_SCORE == 4
      const float lo = j==0 ? c0[i] : j==1 ? c1[i] : j==2 ? c2[i] : c3[i];
      const float hi = j==0 ? c0[i+4] : j==1 ? c1[i+4] : j==2 ? c2[i+4] : c3[i+4];
#else
      const float lo = j ? c1[i] : c0[i];
      const float hi = j ? c1[i + 4] : c0[i + 4];
#endif
      float v = fma(w0, max(lo, 0.0f), w1 * max(hi, 0.0f));
      v += simd_shuffle_xor(v, 2);
      v += simd_shuffle_xor(v, 4);
      v += simd_shuffle_xor(v, 16);
      const uint g = g0 + n0 + (k&3) + 16*(k>>2);
      if (m0 == 0 && g < pos / 4) scores[size_t(row0 + j)*a.gmax + g] = v;
    }
  }
#else
  const uint mb = tg.y, m = a.row0 + mb, pos = ROW_POS(m);
  if (pos < a.dense_max) return;
#ifdef LANES
  bk = lt[row_lane[m]].bk;
#ifdef PAGED_KV
  device const uint* kv_tab = lt[row_lane[m]].kv_tab;
#endif
#endif
  const uint G = pos / 4, g0 = tg.x * 256 + sg * 32;
  if (g0 >= G) return;
  const ushort m0 = ((l >> 1) & 3) + 4 * (l >> 4), n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1);
  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto qh = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto wb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto cs = op.template get_destination_cooperative_tensor<decltype(qh), decltype(wb), float>();
  for (int i = 0; i < 16; i++) cs[i] = 0.0f;
#if (H4_INDEX & 1)
  // Every 32-key tile is exactly one 128-token KV page. Its physical
  // location is uniform across lanes and all four K fragments.
  const uint page = simd_broadcast(uint(PAGED_GRP(g0)), ushort(0));
#endif
  for (uint ks = 0; ks < 4; ks++) {
#if (H4_INDEX & 512)
    device const bfloat4* q = (device const bfloat4*)((device const bfloat*)iq+size_t(m)*2048+ks*512+l*16);
    for (uint i=0; i<4; ++i) {
      const bfloat4 v = q[i];
      for (uint e=0; e<4; ++e) qh[4*i+e]=v[e];
    }
#else
    device const float* q = iq + size_t(m)*2048;
    for (int i = 0; i < 16; i++) {
      const uint h = m0 + 8 * ((i >> 2) & 1), d = ks * 32 + n0 + (i & 3) + 16 * (i >> 3);
      qh[i] = bfloat(q[h * 128 + d]);
    }
#endif
    for (int qq = 0; qq < 4; qq++) {
      const uint g = g0 + m0 + 8 * qq;
      for (int hh = 0; hh < 2; hh++) {
#if (H4_INDEX & 1)
        const uint phys = page + m0 + 8*qq;
        const bfloat4 b4 = g < G ? *(device const bfloat4*)(KEY_GROUP(bk, phys) + ks * 32 + n0 + 16 * hh) : bfloat4(bfloat(0.0f));
#else
        const bfloat4 b4 = g < G ? *(device const bfloat4*)(KEY_GROUP(bk, PAGED_GRP(g)) + ks * 32 + n0 + 16 * hh) : bfloat4(bfloat(0.0f));
#endif
        for (int e = 0; e < 4; e++) wb[hh * 16 + qq * 4 + e] = b4[e];
      }
    }
    op.run(qh, wb, cs);
  }
  const float w0 = iw[m * 16 + m0], w1 = iw[m * 16 + m0 + 8];
  float sc[8];
  for (int j = 0; j < 8; j++) {  // group n0 + (j & 3) + 16 (j >> 2): elements i = (j & 3) + 8 (j >> 2) (+4: head + 8)
    const int i = (j & 3) + 8 * (j >> 2);
    sc[j] = fma(w0, max(cs[i], 0.0f), w1 * max(cs[i + 4], 0.0f));
  }
  for (int j = 0; j < 8; j++) {
    float v = sc[j];
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 16);
    sc[j] = v;
  }
  if (m0 != 0) return;
  for (int j = 0; j < 8; j++) {
    const uint g = g0 + n0 + (j & 3) + 16 * (j >> 2);
    if (g < G) scores[size_t(mb) * a.gmax + g] = sc[j];
  }
#endif
}

#if (H4_INDEX & 1024)
// At least 'need' of the 32 input keys are >= this order statistic.
// Each key is the maximum of a disjoint set, so this holds for the
// source scores too, including degenerate ties. No approximation.
static inline uint h4_simd_bound(uint v, uint need, uint lane) {
#pragma clang loop unroll(full)
  for (uint span = 2; span <= 32; span *= 2) {
#pragma clang loop unroll(full)
    for (uint stride = span/2; stride; stride >>= 1) {
      const uint other = simd_shuffle_xor(v, ushort(stride));
      const bool high = ((lane & span) == 0) == ((lane & stride) == 0);
      v = high ? max(v,other) : min(v,other);
    }
  }
  return simd_broadcast(v, ushort(need-1u));
}
#endif

// Top (511) groups by score among g < G, ties to the lower index; emits the selected token positions
// in ascending order: the picked groups' 4 tokens each, then the query's own group up to pos.
// One threadgroup (1024) per row. Rows inside the dense range emit 0..pos.
struct TopArgs { uint M, p0, dense_max, gmax, ktop, selmax, row0; };
kernel void h4_idx_topk(device const float* scores [[buffer(0)]], device uint* sel [[buffer(1)]],
                        device uint* nsel [[buffer(2)]], device uint* mark [[buffer(3)]], constant TopArgs& a [[buffer(4)]],
                        uint mb [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                        ushort ntg [[threads_per_threadgroup]] LANE_PARAMS) {
  const uint m = a.row0 + mb;
  threadgroup atomic_uint histogram[H4_IDX_BANKS * 256];
  threadgroup atomic_uint* hist = histogram + 256 * ((tid >> 5) & (H4_IDX_BANKS - 1));
  threadgroup uint pref, need, cnt_s[1024 / 32];
#ifdef H4_IDX_EARLY
  threadgroup uint complete;
#endif
  threadgroup uint base_out;
  threadgroup uint cand_k[2048];
  threadgroup atomic_uint cand_n;
  threadgroup uint use_cand;
  const uint pos = ROW_POS(m);
  device uint* so = sel + size_t(m) * a.selmax;
  if (pos < a.dense_max) {
    for (uint i = tid; i <= pos; i += ntg) so[i] = i;
    if (tid == 0) nsel[m] = pos + 1;
    return;
  }
  const uint G = pos / 4;
  device const float* sc = scores + size_t(mb) * a.gmax;
  device uint* mk = mark + size_t(mb) * (a.gmax / 32 + 1);
  const uint K = min(a.ktop, G);
  // radix select of the K-th largest key, 8 bits at a time from the top;
  // when pass 0's winning bucket has <= 2048 items, compact them into TG memory on pass 1
  // so passes 2 & 3 do zero DRAM reads.
  if (tid == 0) { pref = 0; need = K; use_cand = 0; atomic_store_explicit(&cand_n, 0u, memory_order_relaxed); }
  uint mask = 0;
  int first_shift = 24;
#if (H4_INDEX & 1024)
  // Choose a guaranteed lower bound on the K-th key from two disjoint
  // stripes per thread. Radix select only needs the keys above that
  // bound. Homogeneous / quantized rows can terminate after counting.
  const bool prefilter = G >= 8192u && K && K <= ntg*2u;
  uint bound = 0;
  if (prefilter) {
    uint2 best(0u);
    for (uint g = tid; g < G; g += 2u*ntg) {
      best.x = max(best.x, fkey(sc[g]));
      if (g + ntg < G) best.y = max(best.y, fkey(sc[g+ntg]));
    }
    const uint nsg = ntg >> 5, kth = (K + 2u*nsg - 1u)/(2u*nsg);
    const uint lo0 = h4_simd_bound(best.x, kth, tid & 31u);
    const uint lo1 = h4_simd_bound(best.y, kth, tid & 31u);
    if (!(tid & 31u)) cnt_s[tid >> 5] = min(lo0,lo1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint local = tid & 31u;
    bound = simd_min(local < nsg ? cnt_s[local] : ~0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#if (H4_INDEX & 2048)
#if (H4_INDEX & 16384)
    for (uint g = tid; (g & ~31u) < G; g += ntg) {
      const uint k = g < G ? fkey(sc[g]) : 0u;
      if (!simd_any(k > bound)) continue;
      const uint take = uint(k > bound);
      const uint slot = simd_prefix_exclusive_sum(take);
      const uint count = simd_broadcast(slot + take, ushort(31));
      uint start = 0;
      if (!(tid & 31u)) start = atomic_fetch_add_explicit(&cand_n, count, memory_order_relaxed);
      const uint i = simd_broadcast_first(start) + slot;
      if (take && i < 2048u) cand_k[i] = k;
    }
#else
    for (uint g = tid; g < G; g += ntg) {
      const uint k = fkey(sc[g]);
      if (k > bound) {
        const uint i = atomic_fetch_add_explicit(&cand_n, 1u, memory_order_relaxed);
        if (i < 2048u) cand_k[i] = k;
      }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint above = atomic_load_explicit(&cand_n, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (above < K) {
      if (!tid) { pref = bound; need = K - above; }
      first_shift = -1;
      mask = ~0u;
    } else if (above <= 2048u) {
      if (!tid) use_cand = 1;
    } else if (!tid) {
      // Overflow discards the scratch list. All original scores are
      // intact and the ordinary radix loop still handles any input.
      atomic_store_explicit(&cand_n, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
  }
#endif
  for (int shift = first_shift; shift >= 0; shift -= 8) {
    for (uint i = tid; i < 256 * H4_IDX_BANKS; i += ntg)
      atomic_store_explicit(&histogram[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint p = pref, nd = need;
    const uint uc = use_cand;
#if ((H4_INDEX & 3072) == 3072)
    if ((shift <= 8 || prefilter) && uc) {
#else
    if (shift <= 8 && uc) {
#endif
      const uint nc = min(2048u, atomic_load_explicit(&cand_n, memory_order_relaxed));
      for (uint i = tid; i < nc; i += ntg) {
        const uint k = cand_k[i];
        if ((k & mask) == p) atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], 1u, memory_order_relaxed);
      }
    } else if (shift == 16 && uc) {
      for (uint g = tid; g < G; g += ntg) {
        const uint k = fkey(sc[g]);
#if (H4_INDEX & 1024)
        if (prefilter && k < bound) continue;
#endif
        if ((k & mask) == p) {
          atomic_fetch_add_explicit(&hist[(k >> 16) & 255u], 1u, memory_order_relaxed);
          const uint ci = atomic_fetch_add_explicit(&cand_n, 1u, memory_order_relaxed);
          if (ci < 2048u) cand_k[ci] = k;
        }
      }
    } else {
      for (uint g = tid; g < G; g += ntg) {
        const uint k = fkey(sc[g]);
#if (H4_INDEX & 1024)
        if (prefilter && k < bound) continue;
#endif
        if ((k & mask) == p) atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint h = 0;
    if (tid < 256) {
      for (uint i = 0; i < H4_IDX_BANKS; ++i)
        h += atomic_load_explicit(&histogram[256 * i + 255 - tid], memory_order_relaxed);
      const uint inc = simd_prefix_inclusive_sum(h);
      if ((tid & 31) == 31) cnt_s[tid / 32] = inc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256) {
      const uint sg = tid / 32;
      uint base = 0;
      for (uint s = 0; s < sg; s++) base += cnt_s[s];
      const uint hi = base + simd_prefix_inclusive_sum(h);
      const uint lo = hi - h;
      if (lo < nd && hi >= nd) {
        pref = p | ((255u - tid) << shift);
        need = nd - lo;
#ifdef H4_IDX_EARLY
        // All keys in this bucket are needed. Remaining low bits can
        // no longer affect membership, even at an exact tie.
        complete = uint(nd == hi);
#endif
#if ((H4_INDEX & 3072) == 3072)
        if (!prefilter)
#endif
        if (shift == 24) use_cand = (!(H4_INDEX & 16) && h <= 2048u) ? 1u : 0u;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mask |= 255u << shift;
#ifdef H4_IDX_EARLY
#if (H4_INDEX & 1024)
    // The final stable pass scans the full input. Prefix ties at the
    // lower bound can include excluded keys until this byte is refined.
    if (complete && (!prefilter || pref > bound)) break;
#else
    if (complete) break;
#endif
#endif
  }
  const uint thr = pref;      // the K-th largest key
  const uint ties = need;     // how many keys equal to thr to take (lowest indices first)
#ifdef H4_IDX_COMPACT
  // A contiguous interval per SIMD group keeps all reads coalesced.
  // Rank equals separately so only the earliest required ties survive.
  // No global scratch, serial compaction or dependence on atomic order.
  threadgroup uint2 prefix[32];
  const uint lane = tid & 31, sg = tid >> 5;
  const uint quanta = (G + ntg - 1u) / ntg;
  const uint start = sg * 32u * quanta + lane;
  uint eq = 0, gt = 0, epack = 0, gpack = 0;
#if (H4_INDEX & 8192)
  // One bit pair per input key. A 1M-token context and 1024 threads
  // fit in eight words apiece with no second pass over the scores.
  uint2 keys[8];
  if (quanta <= 256u) {
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8; ++j) {
      uint2 bits(0u);
      for (uint i = 0; i + 32*j < quanta && i < 32; ++i) {
        const uint g = start + 32*(i + 32*j);
        if (g < G) {
          const uint val = fkey(sc[g]) & mask;
          bits.x |= uint(val == thr) << i;
          bits.y |= uint(val > thr) << i;
        }
      }
      keys[j] = bits;
      eq += popcount(bits.x);
      gt += popcount(bits.y);
    }
  } else
#endif
  for (uint i = 0; i < quanta; ++i) {
    const uint g = start + 32*i;
    if (g < G) {
      const uint val = fkey(sc[g]) & mask;
      const uint iseq = uint(val == thr), isgt = uint(val > thr);
      eq += iseq;
      gt += isgt;
      epack |= iseq << (i & 31);
      gpack |= isgt << (i & 31);
    }
  }
  const uint sum_gt = simd_sum(gt), sum_eq = simd_sum(eq);
  if (!lane) prefix[sg] = uint2(sum_gt, sum_eq);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const uint2 item = lane < (ntg >> 5) ? prefix[lane] : uint2(0);
    const uint gbase = simd_prefix_exclusive_sum(item.x);
    const uint ebase = simd_prefix_exclusive_sum(item.y);
    prefix[lane] = uint2(gbase, ebase);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint2 prior = prefix[sg];
  uint rank = prior.y;
  uint out = prior.x + min(rank, ties);
  if (sum_gt || (sum_eq && rank < ties)) {
#if (H4_INDEX & 8192)
    if (quanta <= 256u) {
#pragma clang loop unroll(full)
      for (uint j = 0; j < 8; ++j) {
        uint todo = simd_or(keys[j].x | keys[j].y);
        while (todo) {
          const uint bit = ctz(todo);
          todo &= todo - 1u;
          const uint g = start + 32*(bit + 32*j);
          const uint iseq = (keys[j].x >> bit) & 1u, isgt = (keys[j].y >> bit) & 1u;
          const uint before = simd_prefix_exclusive_sum(iseq);
          const uint emit = isgt | (iseq & uint(rank + before < ties));
          const uint slot = simd_prefix_exclusive_sum(emit);
          if (emit) ((device uint4*)so)[out + slot] = uint4(0,1,2,3) + 4*g;
          rank += simd_broadcast(before + iseq, ushort(31));
          out += simd_broadcast(slot + emit, ushort(31));
        }
      }
    } else
#endif
    for (uint i = 0; i < quanta; ++i) {
      const uint g = start + 32*i;
      uint iseq = (epack >> (i & 31)) & 1u, isgt = (gpack >> (i & 31)) & 1u;
      if (quanta > 32) {
        const uint val = g < G ? fkey(sc[g]) & mask : 0;
        iseq = uint(g < G && val == thr);
        isgt = uint(g < G && val > thr);
      }
#if (H4_INDEX & 4096)
      if (!simd_any(iseq || isgt)) continue;
#endif
      const uint before = simd_prefix_exclusive_sum(iseq);
      const uint emit = isgt | (iseq & uint(rank + before < ties));
      const uint slot = simd_prefix_exclusive_sum(emit);
      if (emit) {
        const uint base = 4 * (out + slot);
        for (uint j = 0; j < 4; ++j) so[base+j] = 4 * g + j;
      }
      rank += simd_broadcast(before + iseq, ushort(31));
      out += simd_broadcast(slot + emit, ushort(31));
    }
  }
  if (tid < (pos & 3u) + 1u) so[K*4 + tid] = 4*G + tid;
  if (!tid) nsel[m] = K * 4 + (pos & 3u) + 1u;
#else
  // mark: keys > thr, plus the first `ties` keys == thr in index order. Each thread owns a
  // contiguous range of 32-group words; a prefix over the threads' == counts ranks the ties.
  const uint nw = (G + 31) / 32;
  const uint per = (nw + ntg - 1) / ntg, w0 = tid * per, w1 = min(nw, w0 + per);
  const uint lane = tid & 31, sg = tid / 32;
  uint neq = 0;
  for (uint wi = w0; wi < w1; wi++) {
    uint bits = 0;
    for (uint b = 0; b < 32; b++) {
      const uint g = wi * 32 + b;
      if (g >= G) break;
      const uint k = fkey(sc[g]);
      if (k > thr) bits |= 1u << b;
      neq += k == thr;
    }
    mk[wi] = bits;
  }
  {
    const uint inc = simd_prefix_inclusive_sum(neq);
    if (lane == 31) cnt_s[sg] = inc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      uint s = 0;
      for (uint i = 0; i < (ntg + 31) / 32; i++) { const uint t = cnt_s[i]; cnt_s[i] = s; s += t; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rank = cnt_s[sg] + inc - neq;  // ties before this thread's range
    if (neq > 0 && rank < ties) {
      for (uint wi = w0; wi < w1 && rank < ties; wi++)
        for (uint b = 0; b < 32 && rank < ties; b++) {
          const uint g = wi * 32 + b;
          if (g < G && fkey(sc[g]) == thr) { mk[wi] |= 1u << b; rank++; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup_barrier(mem_flags::mem_device);
  // ascending compaction: per-thread counts over the same word ranges, then a prefix
  uint c = 0;
  for (uint wi = w0; wi < w1; wi++) c += popcount(mk[wi]);
  uint incl = simd_prefix_inclusive_sum(c);
  if (lane == 31) cnt_s[sg] = incl;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint s = 0;
    for (uint i = 0; i < (ntg + 31) / 32; i++) { const uint t = cnt_s[i]; cnt_s[i] = s; s += t; }
    base_out = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint o = cnt_s[sg] + incl - c;
  for (uint wi = w0; wi < w1; wi++) {
    uint bits = mk[wi];
    while (bits) {
      const uint b = ctz(bits);
      bits &= bits - 1;
      const uint g = wi * 32 + b;
      for (uint t = 0; t < 4; t++) so[4 * o + t] = 4 * g + t;
      o++;
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
  const uint tot = base_out * 4;
  for (uint t = tid; t <= pos - 4 * G; t += ntg) so[tot + t] = 4 * G + t;
  if (tid == 0) nsel[m] = tot + (pos - 4 * G + 1);
#endif
}

// ------------------------------------------------------------------ attention (matrix units)
// MLA as MQA (16x32x32 bf16 cooperative tensors, f32 accumulate): a threadgroup takes 16 heads of one
// row as the M side and walks the row's keys in 32-key tiles. 8 simdgroups: S = Q K^T over the 18
// 32-dim k-steps of the 576-wide latent row, partials summed in sg order in threadgroup memory;
// every simdgroup runs online softmax and accumulates O for dims sg*64..+64. Grid (nh / 16, M, splits), 256 threads.
struct AttnArgs { uint M, nh, p0, sliding, window, ring, splits, selmax; float scale; uint rs; uint kv8; uint direct, rsf, tshift, qfrag; };
kernel void h4_attn_mma(device const float* qlat [[buffer(0)]], device const float* qr [[buffer(1)]],
                        device const uchar* lat [[buffer(2)]], device const uint* sel [[buffer(3)]],
                        device const uint* nsel [[buffer(4)]], device float* part [[buffer(5)]],
                        constant AttnArgs& a [[buffer(6)]],
                        device const float* sinks [[buffer(7)]], device bfloat* ofrag [[buffer(8)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort l [[thread_index_in_simdgroup]] LANE_PARAMS KV_TAB_PARAM) {
#ifdef H4_REDUCE_TILE
  threadgroup float Reduced[16][32];
#endif
  threadgroup float Sp[8][16][32];
#ifdef H4_SPLIT_TILES
  const uint m = tg.y, h0 = tg.x * 16, split = tg.z >> a.tshift;
#else
  const uint m = tg.y, h0 = tg.x * 16, split = tg.z;
#endif
  const uint pos = ROW_POS(m);
#ifdef LANES
  lat = lt[row_lane[m]].lat;
#ifdef PAGED_KV
  device const uint* kv_tab = lt[row_lane[m]].lat_tab;
#endif
#endif
#ifdef ATT_SLIDING
  constexpr bool sliding = (ATT_SLIDING != 0);
#else
  const bool sliding = a.sliding != 0;
#endif
#ifdef ATT_KV8
  constexpr uint kv8_ = ATT_KV8;
#else
  const uint kv8_ = a.kv8;
#endif
  uint nk, k0;
  if (sliding) { k0 = pos + 1 > a.window ? pos + 1 - a.window : 0; nk = pos + 1 - k0; }
  else { k0 = 0; nk = nsel[m]; }
#ifdef H4_SPLIT_TILES
  const uint per = (nk + a.splits - 1) / a.splits;
  const uint j_begin = split * per + 32u * (tg.z & ((1u << a.tshift) - 1u));
  const uint j_end = min(min(nk, (split+1)*per), j_begin + 32u);
#elif defined(H4_PREFILL)
  const uint j_begin = 0, j_end = nk;
#else
  const uint per = (nk + a.splits - 1) / a.splits, j_begin = split * per, j_end = min(nk, j_begin + per);
#endif
  auto keyof = [&](uint j) -> uint {
    if (sliding) return (k0 + j) & (a.ring - 1u);
    return LAT_POS(sel[size_t(m) * a.selmax + j]);
  };
  const ushort m0 = ((l >> 1) & 3) + 4 * (l >> 4), n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1);
  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
#define LEFT op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>()
  auto qh0 = LEFT; auto qh1 = LEFT; auto qh2 = LEFT;
  auto xa = LEFT;
#undef LEFT
  auto wb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto cs = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  auto o0 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  auto o1 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
#ifdef H4_KV_REUSE
  const uint d0 = sg * 32u, d1 = d0 + 256u;
#else
  const uint d0 = sg * 64u, d1 = d0 + 32u;
#endif
  const uint nks = sg < 2 ? 3 : 2;  // k-steps sg, sg + 8, sg + 16 (< 18)
#ifdef H4_STATIC_STEPS
  #pragma clang loop unroll(full)
  for (uint t = 0; t < 3; t++) {
    if (t >= nks) continue;
#else
  for (uint t = 0; t < nks; t++) {
#endif
    const uint ks = sg + 8 * t;
#ifdef H4_QFRAG
    if (a.qfrag && ks < 16u) {
      // The projection wrote the exact BF16 inputs once, already in K order.
      const uint base = ((h0 >> 4) * a.M + m) * 8192u + ks * 512u + l * 16u;
      auto q = (device const bfloat4*)((device const bfloat*)qlat + base);
      for (uint j = 0; j < 4; ++j) {
        const bfloat4 v = q[j];
        for (uint u = 0; u < 4; ++u) {
          if (!t) qh0[j*4+u] = v[u]; else qh1[j*4+u] = v[u];
        }
      }
    } else
#endif
    if (kv8_ == 2u && ks < 16u) {
      for (uint r = 0; r < 16; r++) {
        const uint hh = h0 + r, d = ks * 32 + l;
        float v = d < 512 ? qlat[(size_t(hh) * a.rs + m) * 512 + d] : qr[(size_t(m) * a.nh + hh) * 64 + d - 512];
        Sp[sg][r][l] = tq_hadamard32(v * tq_sign(ks, l), l);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (int i = 0; i < 16; i++) {
        const uint r = m0 + 8 * ((i >> 2) & 1);
        const uint dl = lat_logic(n0 + (i & 3) + 16 * (i >> 3));
        const bfloat hi = bfloat(Sp[sg][r][dl]);
        if (t == 0) qh0[i] = hi; else if (t == 1) qh1[i] = hi; else qh2[i] = hi;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      for (int i = 0; i < 16; i++) {
        const uint hh = h0 + m0 + 8 * ((i >> 2) & 1), d = lat_logic(ks * 32 + n0 + (i & 3) + 16 * (i >> 3));
        const float v = d < 512 ? qlat[(size_t(hh) * a.rs + m) * 512 + d] : qr[(size_t(m) * a.nh + hh) * 64 + d - 512];
        const bfloat hi = bfloat(v);
        if (t == 0) qh0[i] = hi; else if (t == 1) qh1[i] = hi; else qh2[i] = hi;
      }
    }
  }
  for (int i = 0; i < 16; i++) { o0[i] = 0.0f; o1[i] = 0.0f; }
  float mx[2] = {-INFINITY, -INFINITY}, lsum[2] = {0.0f, 0.0f};
#ifdef H4_GATHER_TILE
  // Top-k emits aligned 4-tuples, including a possible short final
  // tuple. Translate the first entry once when the group is aligned.
  // A partial split can start midway through the first tuple.
  auto tile_key = [&](uint j) -> uint {
#ifdef H4_CLAMP_KEYS
    // The tail is still masked before softmax. Feed an in-range
    // duplicate through the product for the unused columns only.
    if (j_end == 0) return 0u;
    j = min(j,j_end-1u);
#endif
    return j < j_end ? keyof(j) : 0xFFFFFFFFu;
  };
#endif
  for (uint j0 = j_begin; j0 < j_end; j0 += 32) {
    for (int i = 0; i < 16; i++) cs[i] = 0.0f;
    uint tk[4], tv[8];
#ifdef H4_KV_REUSE
    bfloat4 saved[2][8];
#endif
#ifdef H4_CLAMP_KEYS
    constexpr bool full = true;
#else
    constexpr bool full = false;
#endif
#ifdef H4_GATHER_TILE
    // One selected key and page translation per lane. K and V consume
    // different permutations of the same 32 keys.
    const uint key = tile_key(j0 + l);
    for (int qq = 0; qq < 4; qq++) tk[qq] = simd_shuffle(key, ushort(m0 + 8 * qq));
    for (int hh = 0; hh < 2; hh++)
      for (int e = 0; e < 4; e++) tv[hh * 4 + e] = simd_shuffle(key, ushort(n0 + e + 16 * hh));
#else
    auto key_at = [&](uint j) {
#ifdef H4_CLAMP_KEYS
      return keyof(min(j,j_end-1u));
#else
      return j < j_end ? keyof(j) : 0xFFFFFFFFu;
#endif
    };
    for (int qq = 0; qq < 4; qq++) tk[qq] = key_at(j0 + m0 + 8 * qq);
    for (int hh = 0; hh < 2; hh++)
      for (int e = 0; e < 4; e++) tv[hh*4+e] = key_at(j0 + n0 + e + 16 * hh);
#endif
#ifdef H4_STATIC_STEPS
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 3; t++) {
      if (t >= nks) continue;
#else
    for (uint t = 0; t < nks; t++) {
#endif
      const uint d = (sg + 8 * t) * 32 + n0;
      for (int qq = 0; qq < 4; qq++)
        for (int hh = 0; hh < 2; hh++) {
          const bfloat4 b4 = full || tk[qq] != 0xFFFFFFFFu ? latv4(lat, tk[qq], d + 16 * hh, kv8_) : bfloat4(bfloat(0.0f));
#ifdef H4_KV_REUSE
          if (t == 0) saved[0][qq * 2 + hh] = b4;
          if (t == 1) saved[1][qq * 2 + hh] = b4;
#endif
          for (int e = 0; e < 4; e++) wb[hh * 16 + qq * 4 + e] = b4[e];
        }
      if (t == 0) op.run(qh0, wb, cs); else if (t == 1) op.run(qh1, wb, cs); else op.run(qh2, wb, cs);
    }
#ifndef H4_REDUCE_TILE
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    for (int i = 0; i < 16; i++) Sp[sg][i][l] = cs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef H4_REDUCE_TILE
    // Each of eight SIMD groups reduces two columns, in the original
    // order. The separate destination lets the next tile overwrite Sp
    // as soon as all eight partial sums have been consumed.
    for (uint i = 2 * sg; i < 2 * sg + 2u; ++i) {
      float v = 0.0f;
      for (uint q = 0; q < 8; ++q) v += Sp[q][i][l];
      const uint j = j0 + n0 + (i & 3) + 16 * (i >> 3);
      Reduced[i][l] = j < j_end ? v * a.scale : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s[16];
    for (int i = 0; i < 16; i++) s[i] = Reduced[i][l];
#else
    float s[16];
    for (int i = 0; i < 16; i++) {
      const uint j = j0 + n0 + (i & 3) + 16 * (i >> 3);
      float v = 0.0f;
      for (uint q = 0; q < 8; q++) v += Sp[q][i][l];
      s[i] = j < j_end ? v * a.scale : -INFINITY;
    }
#endif
#ifdef ATT_LOCAL_MAX
    float c[2], cn[2];
    for (int r = 0; r < 2; r++) {
      float mb = -INFINITY;
      for (int i = 0; i < 16; i++) if (((i >> 2) & 1) == r) mb = max(mb, s[i]);
      mb = max(mb, simd_shuffle_xor(mb, 1));
      mb = max(mb, simd_shuffle_xor(mb, 8));
      const float mn = max(mx[r], mb);
      c[r] = (mx[r] > -INFINITY) ? exp(mx[r] - mn) : 0.0f;
      cn[r] = (mb > -INFINITY) ? exp(mb - mn) : 0.0f;
      float bs = 0.0f;
      for (int i = 0; i < 16; i++)
        if (((i >> 2) & 1) == r) { s[i] = (mb > -INFINITY) ? exp(s[i] - mb) : 0.0f; bs += s[i]; }
      bs += simd_shuffle_xor(bs, 1);
      bs += simd_shuffle_xor(bs, 8);
      lsum[r] = fma(bs, cn[r], lsum[r] * c[r]);
      mx[r] = mn;
    }
    for (int i = 0; i < 16; i++) xa[i] = bfloat(s[i]);
    // O += P V: reuse dead `cs` for per-tile P_local @ V so bfloat(exp(s - mb)) keeps full dynamic range,
    // then rescale-accumulate into o0/o1 in float32.
#if defined(H4_KV_REUSE) && !defined(H4_NATURAL_V)
#ifndef H4_REDUCE_TILE
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    // The score reduction has vacated Sp. Each simdgroup owns two
    // disjoint 32-dim chunks of V, matching its two cached K operands.
    threadgroup uint2* kt = reinterpret_cast<threadgroup uint2*>(&Sp[sg][0][0]);
    auto kaddr = [](uint row, uint d4) -> uint {
      return (row << 3) + d4;
    };
#endif
#ifdef H4_NATURAL_V
    // The non-transposed right operand consumes V from the very same
    // lanes as K. Its 8x16 quadrants differ in register order. Leave
    // columns in cache order until the store, preserving the order of
    // the 32 keys along the reduction dimension.
    constexpr auto vd = matmul2d_descriptor(16,32,32,false,false,false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<vd, execution_simdgroup> opv;
    auto av = opv.template get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    auto bv = opv.template get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    auto cv = opv.template get_destination_cooperative_tensor<decltype(av),decltype(bv),float>();
    for (int i=0; i<16; ++i) av[i] = xa[i];
#endif
#ifdef H4_UNROLL_V
    #pragma clang loop unroll(full)
#endif
    for (int nc = 0; nc < 2; nc++) {
#ifdef H4_NATURAL_V
      for (uint q=0; q<4; ++q) {
        for (uint h=0; h<2; ++h) {
          const bfloat4 v = saved[nc][2*q+h];
          const uint base = (q>>1)*16 + h*8 + (q&1)*4;
          for (uint e=0; e<4; ++e) bv[base+e] = v[e];
        }
      }
      for (int i=0; i<16; ++i) cv[i]=0.0f;
      opv.run(av,bv,cv);
      for (int i=0; i<16; ++i) cs[i]=cv[i];
#else
#ifdef H4_KV_REUSE
      for (uint q = 0; q < 4; q++)
        for (uint h = 0; h < 2; h++)
          kt[kaddr(m0 + 8 * q, (n0 >> 2) + h * 4)] = as_type<uint2>(saved[nc][q * 2 + h]);
      simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
      const uint d = (nc == 0 ? d0 : d1) + 4 * m0;  // physical: logical dims m0 + 8 jq of this chunk
      for (int hh = 0; hh < 2; hh++)
        for (int e = 0; e < 4; e++) {
          const uint kk = tv[hh * 4 + e];
#ifdef H4_KV_REUSE
          const bfloat4 b4 = as_type<bfloat4>(kt[kaddr(n0 + e + 16 * hh, m0)]);
#else
          const bfloat4 b4 = full || kk != 0xFFFFFFFFu ? latv4(lat, kk, d, kv8_) : bfloat4(bfloat(0.0f));
#endif
          for (int jq = 0; jq < 4; jq++) wb[hh * 16 + jq * 4 + e] = b4[jq];
        }
#if defined(H4_KV_REUSE)
      simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
      for (int i = 0; i < 16; i++) cs[i] = 0.0f;
      op.run(xa, wb, cs);
#endif
      if (nc == 0) {
        for (int i = 0; i < 16; i++) { const int r = (i >> 2) & 1; o0[i] = fma(cs[i], cn[r], o0[i] * c[r]); }
      } else {
        for (int i = 0; i < 16; i++) { const int r = (i >> 2) & 1; o1[i] = fma(cs[i], cn[r], o1[i] * c[r]); }
      }
    }
#else
    float c[2];
    for (int r = 0; r < 2; r++) {
      float mb = -INFINITY;
      for (int i = 0; i < 16; i++) if (((i >> 2) & 1) == r) mb = max(mb, s[i]);
      mb = max(mb, simd_shuffle_xor(mb, 1));
      mb = max(mb, simd_shuffle_xor(mb, 8));
      const float mn = max(mx[r], mb);
      c[r] = exp(mx[r] - mn);
      float bs = 0.0f;
      for (int i = 0; i < 16; i++)
        if (((i >> 2) & 1) == r) { s[i] = exp(s[i] - mn); bs += s[i]; }
      bs += simd_shuffle_xor(bs, 1);
      bs += simd_shuffle_xor(bs, 8);
      lsum[r] = lsum[r] * c[r] + bs;
      mx[r] = mn;
    }
    for (int i = 0; i < 16; i++) { const float cc = c[(i >> 2) & 1]; o0[i] *= cc; o1[i] *= cc; }
    for (int i = 0; i < 16; i++) xa[i] = bfloat(s[i]);
    // O += P V: right operand V (k = key, n = dim); lane element i -> key n0 + (i&3) + 16(i>>4), dim m0 + 8((i>>2)&3)
#if defined(H4_KV_REUSE) && !defined(H4_NATURAL_V)
#ifndef H4_REDUCE_TILE
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    // The score reduction has vacated Sp. Each simdgroup owns two
    // disjoint 32-dim chunks of V, matching its two cached K operands.
    threadgroup uint2* kt = reinterpret_cast<threadgroup uint2*>(&Sp[sg][0][0]);
    auto kaddr = [](uint row, uint d4) -> uint {
      return (row << 3) + d4;
    };
#endif
#ifdef H4_UNROLL_V
    #pragma clang loop unroll(full)
#endif
    for (int nc = 0; nc < 2; nc++) {
#ifdef H4_KV_REUSE
      for (uint q = 0; q < 4; q++)
        for (uint h = 0; h < 2; h++)
          kt[kaddr(m0 + 8 * q, (n0 >> 2) + h * 4)] = as_type<uint2>(saved[nc][q * 2 + h]);
      simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
      const uint d = (nc == 0 ? d0 : d1) + 4 * m0;  // physical: logical dims m0 + 8 jq of this chunk
      for (int hh = 0; hh < 2; hh++)
        for (int e = 0; e < 4; e++) {
          const uint kk = tv[hh * 4 + e];
#ifdef H4_KV_REUSE
          const bfloat4 b4 = as_type<bfloat4>(kt[kaddr(n0 + e + 16 * hh, m0)]);
#else
          const bfloat4 b4 = full || kk != 0xFFFFFFFFu ? latv4(lat, kk, d, kv8_) : bfloat4(bfloat(0.0f));
#endif
          for (int jq = 0; jq < 4; jq++) wb[hh * 16 + jq * 4 + e] = b4[jq];
        }
#if defined(H4_KV_REUSE)
      simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
      if (nc == 0) op.run(xa, wb, o0); else op.run(xa, wb, o1);
    }
#endif
  }
  auto out_col = [](uint p) -> uint {
#ifdef H4_NATURAL_V
    return lat_logic(p);
#else
    return p;
#endif
  };
#ifndef H4_SPLIT_TILES
#ifdef H4_PREFILL
  {
#else
  if (a.direct) {
#endif
#pragma clang fp contract(off)  // h4_attn_merge rounds w * l before adding the sink term (a simd_sum between)
    if (kv8_ == 2u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);  // wait for all sgs to finish reading Sp from last j0 tile
      for (uint nc = 0; nc < 2; nc++) {
        const uint c = (nc == 0 ? d0 : d1) / 32;
        for (int r = 0; r < 2; r++) {
          const uint hh = h0 + m0 + 8 * r;
          const float sk = sinks[hh];
          const float M_ = max(lsum[r] > 0.0f ? mx[r] : -INFINITY, sk);
          const float w = lsum[r] > 0.0f ? exp(mx[r] - M_) : 0.0f;
          const float inv = 1.0f / (w * lsum[r] + exp(sk - M_));
          for (int i = 0; i < 16; i++) {
            if (((i >> 2) & 1) != r) continue;
            const uint dn = out_col(n0 + (i & 3) + 16 * (i >> 3));
            const float v = w != 0.0f ? 0.0f + w * (nc == 0 ? o0[i] : o1[i]) : 0.0f;
            Sp[sg][m0 + 8 * r][dn] = v * inv;
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rh = 0; rh < 16; rh++) {
          const float v = tq_hadamard32(Sp[sg][rh][l], l) * tq_sign(c, l);
          device bfloat* fr = ofrag + size_t(h0 + rh) * a.rsf * 512;
          fr[frag_off(m, c * 32 + l, 512)] = bfloat(v);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      return;
    }
    for (int r = 0; r < 2; r++) {
      const uint hh = h0 + m0 + 8 * r;
      const float sk = sinks[hh];
      const float M_ = max(lsum[r] > 0.0f ? mx[r] : -INFINITY, sk);
      const float w = lsum[r] > 0.0f ? exp(mx[r] - M_) : 0.0f;
      const float inv = 1.0f / (w * lsum[r] + exp(sk - M_));
      device bfloat* fr = ofrag + size_t(hh) * a.rsf * 512;
      for (int i = 0; i < 16; i++) {
        if (((i >> 2) & 1) != r) continue;
        const uint dn = out_col(n0 + (i & 3) + 16 * (i >> 3));
        const float v0 = w != 0.0f ? 0.0f + w * o0[i] : 0.0f, v1 = w != 0.0f ? 0.0f + w * o1[i] : 0.0f;
        fr[frag_off(m, d0 + dn, 512)] = bfloat(v0 * inv);
        fr[frag_off(m, d1 + dn, 512)] = bfloat(v1 * inv);
      }
    }
    return;
  }
#endif
  for (int r = 0; r < 2; r++) {
    const uint hh = h0 + m0 + 8 * r;
#ifdef H4_SPLIT_TILES
    device float* pp = part + ((size_t(m) * a.nh + hh) * (a.splits << a.tshift) + tg.z) * 514;
#else
    device float* pp = part + ((size_t(m) * a.nh + hh) * a.splits + split) * 514;
#endif
    if (sg == 0 && n0 == 0) { pp[0] = mx[r]; pp[1] = lsum[r]; }
    for (int i = 0; i < 16; i++) {
      if (((i >> 2) & 1) != r) continue;
      const uint dn = out_col(n0 + (i & 3) + 16 * (i >> 3));
      pp[2 + d0 + dn] = o0[i];
      pp[2 + d1 + dn] = o1[i];
    }
  }
}

// merge the splits with the sink and write the per-head frag for vb: [head][16 rows][512]
struct MergeArgs { uint M, nh, splits, rs, kv_mode; };
kernel void h4_attn_merge(device const float* part [[buffer(0)]], device const float* sinks [[buffer(1)]],
                          device bfloat* ofrag [[buffer(2)]], constant MergeArgs& a [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float wsp[64];
  threadgroup float inv;
  const uint hh = tg.x, m = tg.y;
  device const float* pp = part + (size_t(m) * a.nh + hh) * a.splits * 514;
  if (tid < 32) {  // split weights once: lane = split
    const bool on = tid < a.splits;
    const float ms = on ? pp[tid * 514] : -INFINITY, ls = on ? pp[tid * 514 + 1] : 0.0f;
    const float M_ = max(simd_max(ls > 0.0f ? ms : -INFINITY), sinks[hh]);
    const float w = ls > 0.0f ? exp(ms - M_) : 0.0f;
    const float den = simd_sum(w * ls) + exp(sinks[hh] - M_);
    if (on) wsp[tid] = w;
    if (tid == 0) inv = 1.0f / den;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device bfloat* fr = ofrag + size_t(hh) * a.rs * 512;
  for (uint d = tid; d < 512; d += 128) {
    float v = 0.0f;
    for (uint s = 0; s < a.splits; s++) if (wsp[s] != 0.0f) v += wsp[s] * pp[s * 514 + 2 + d];
    v *= inv;
    if (a.kv_mode == 2u) {
      const uint c = d >> 5, lane = d & 31u;
      v = tq_hadamard32(v, lane) * tq_sign(c, lane);
    }
    fr[frag_off(m, d, 512)] = bfloat(v);
  }
}

// Independent tile output is (local maximum, sum, P_local @ V) in FP32.
// Replay the running-max update in increasing key order before doing the
// original cross-split reduction, including sink, in the original order.
#ifndef H4_NTILES
#define H4_NTILES 8
#endif
inline float2 tile_norm(device const float* p, threadgroup float2* factors) {
  float mx = -INFINITY, sum = 0.0f;
  for (uint i = 0; i < H4_NTILES; ++i) {
    const float mb = p[514*i], bs = p[514*i+1];
    const float mn = max(mx, mb);
    const float c = mx > -INFINITY ? exp(mx - mn) : 0.0f;
    const float cn = mb > -INFINITY ? exp(mb - mn) : 0.0f;
    sum = fma(bs, cn, sum * c);
    mx = mn;
    factors[i] = float2(c, cn);
  }
  return float2(mx,sum);
}
inline float tile_accum(device const float* p, threadgroup const float2* factors, uint d) {
  float o = 0.0f;
#ifdef H4_HINT_ACC
  float stash[H4_NTILES];
  for (uint i = 0; i < H4_NTILES; ++i) stash[i] = p[514*i+2+d];
#endif
  for (uint i = 0; i < H4_NTILES; ++i) {
    const float2 k = factors[i];
#ifdef H4_HINT_ACC
    o = fma(stash[i], k.y, o * k.x);
#else
    o = fma(p[514*i+2+d], k.y, o * k.x);
#endif
  }
  return o;
}

kernel void h4_merge_tiles(device const float* part [[buffer(0)]], device const float* sinks [[buffer(1)]],
                           device bfloat* ofrag [[buffer(2)]], constant MergeArgs& a [[buffer(3)]],
                           uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                           ushort2 dims [[threads_per_threadgroup]]) {
  const ushort ntg = dims.x;
  threadgroup float wsp[8];
  threadgroup float2 factors[64];
  threadgroup float inv;
  const uint hh = tg.x, m = tg.y;
  device const float* pp = part + (size_t(m) * a.nh + hh) * a.splits * H4_NTILES * 514;
  if (tid < 32) {
    const bool on = tid < a.splits;
    float2 ms = float2(-INFINITY,0.0f);
    if (on) ms = tile_norm(pp+tid*H4_NTILES*514, factors+tid*8);
    const float M_ = max(simd_max(ms.y > 0.0f ? ms.x : -INFINITY), sinks[hh]);
    const float w = ms.y > 0.0f ? exp(ms.x - M_) : 0.0f;
    const float den = simd_sum(w * ms.y) + exp(sinks[hh] - M_);
    if (on) wsp[tid] = w;
    if (tid == 0) inv = 1.0f / den;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device bfloat* fr = ofrag + size_t(hh) * a.rs * 512;
  for (uint d = tid; d < 512; d += ntg) {
    float v = 0.0f;
    for (uint s = 0; s < a.splits; s++)
      if (wsp[s] != 0.0f) v += wsp[s] * tile_accum(pp + s*H4_NTILES*514, factors+s*8, d);
    fr[frag_off(m, d, 512)] = bfloat(v * inv);
  }
}

// o [M][nh*256] = vb_out[head][m][d] * sigmoid(gate[m][head*256 + d]) -> frag for o_proj
struct GateArgs { uint M, nh, rs; };
kernel void h4_gate(device const float* vb [[buffer(0)]], device const float* gate [[buffer(1)]],
                    device bfloat* ofrag [[buffer(2)]], constant GateArgs& a [[buffer(3)]],
                    uint2 g [[thread_position_in_grid]]) {
  const uint i = g.x, m = g.y, N = a.nh * 256;
  if (i >= N || m >= a.M) return;
  const uint hh = i / 256, d = i % 256;
  const float v = vb[(size_t(hh) * a.rs + m) * 256 + d] * sigm(gate[size_t(m) * N + i]);
  ofrag[frag_off(m, i, N)] = bfloat(v);
}

// ------------------------------------------------------------------ MoE
// Router (sigmoid + correction bias, top-k, renormalised, scaled), the latent input frag and the
// shared expert's activation. One threadgroup (512) per row. moe.in rows: router | ldn | sgu.
struct RouteArgs { uint M, E, topk, Nin, lat, I; float scale; };
// Compare under exactly the router's score-descending, ID-ascending order.
static inline void rank_exchange(thread float& value, thread uint& expert, ushort bit, bool better) {
  const float other = simd_shuffle_xor(value, bit);
  const uint id = simd_shuffle_xor(expert, bit);
  if (((other > value) || (other == value && id < expert)) == better) {
    value = other;
    expert = id;
  }
}

// Merge sixteen sorted top-16 lists. Reverse the second half to make
// a bitonic sequence, and keep the winning half after each merge.
template <bool LOCAL_SORT>
static inline void route_512(device const float* yr, device const float* bias, device uint* topi,
                             device float* topw, constant RouteArgs& a, uint m, ushort tid,
                             threadgroup float* sc, threadgroup float* cv, threadgroup uint* ce,
                             threadgroup float* cv2, threadgroup uint* ce2) {
  const ushort lane = tid & 31, sgi = tid >> 5;
  const float score = sigm(yr[tid]);
  sc[tid] = score;
  float v = score + bias[tid];
  uint id = tid;
  if (LOCAL_SORT) {
    for (ushort width = 2; width <= 32; width *= 2) {
      for (ushort bit = width/2; bit; bit >>= 1)
        rank_exchange(v, id, bit, bool(lane & width) == bool(lane & bit));
    }
    if (lane < 16) { cv[sgi*16+lane] = v; ce[sgi*16+lane] = id; }
  } else {
    uint r = 0;
    for (ushort j = 0; j < 32; ++j) {
      const float u = simd_shuffle(v, j);
      r += (u > v) || (u == v && j < lane);
    }
    if (r < 16) { cv[sgi*16+r] = v; ce[sgi*16+r] = tid; }
  }
  for (uint groups = 8; groups; groups >>= 1) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi < groups) {
      const uint from = 32 * sgi + (lane < 16 ? lane : 47 - lane);
      v = cv[from];
      id = ce[from];
      for (ushort bit = 16; bit; bit >>= 1)
        rank_exchange(v, id, bit, (lane & bit) == 0);
      if (groups == 1) {
        const float w = sc[id];
        float total = 0.0f;
        for (ushort j = 0; j < 16; ++j) total += simd_shuffle(w, j);
        if (lane < 16) {
          topi[m*16+lane] = id;
          topw[m*16+lane] = w / (total + 1e-20f) * a.scale;
        }
      } else if (lane < 16) {
        cv2[sgi*16+lane] = v;
        ce2[sgi*16+lane] = id;
      }
    }
    auto f = cv; cv = cv2; cv2 = f;
    auto i = ce; ce = ce2; ce2 = i;
  }
}

// PARTS (moegap probe variants only; production is 7): 1 router sigmoid + top-k, 2 latent frag, 4 shared-expert act
template <uint PARTS>
static inline void route_body(device const float* Y, device const float* bias, device uint* topi, device float* topw,
                              device bfloat* lat_frag, device bfloat* mo_frag, constant RouteArgs& a, uint m, ushort tid,
                              ushort ntg, threadgroup float* sc, threadgroup float* ch, threadgroup uint* pick,
                              threadgroup float* cv, threadgroup uint* ce, threadgroup uint* cr,
                              threadgroup float* cv2, threadgroup uint* ce2) {
  device const float* yr = Y + size_t(m) * a.Nin;
  const bool fixed = (PARTS & 64) && a.E == 512 && ntg == 512 && a.topk == 16;
  if ((PARTS & 1) && !fixed) for (uint e = tid; e < a.E; e += ntg) { const float s = sigm(yr[e]); sc[e] = s; ch[e] = s + bias[e]; }
  if (PARTS & 2) for (uint i = tid; i < a.lat; i += ntg) lat_frag[frag_off(m, i, a.lat)] = bfloat(yr[a.E + i]);
  device const float* sg = yr + a.E + a.lat;
  if (PARTS & 4) for (uint c = tid; c < a.I; c += ntg) {
    const uint f = c / 16, j = c % 16;
    mo_frag[frag_off(m, a.lat + c, a.lat + a.I)] = bfloat(silu(sg[32 * f + j]) * sg[32 * f + 16 + j]);
  }
  if (!(PARTS & 1)) return;
  if (fixed) {
    route_512<(PARTS & 128) != 0>(yr, bias, topi, topw, a, m, tid, sc, cv, ce, cv2, ce2);
    return;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // top-k by rank: expert e's rank = experts scoring higher, ties to the lower index; ranks < k are picked
  // in rank order, the same picks and order as repeated argmax
  if (a.E == 512 && ntg == 512 && a.topk <= 16) {
    // two stages, same picks: each simdgroup ranks its 32 experts and keeps its top 16 (every global top-16
    // expert is in its simdgroup's top 16), then a candidate's rank among the 256 candidates is its global
    // rank whenever that is < 16, and >= 16 otherwise
    const uint sgi = tid / 32;
    const float v = ch[tid];
    uint r = 0;
    for (ushort j = 0; j < 32; j++) {
      const float u = simd_shuffle(v, j);
      r += (u > v) || (u == v && sgi * 32 + j < tid);
    }
    if (r < 16) { cv[sgi * 16 + r] = v; ce[sgi * 16 + r] = tid; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (PARTS & 8) return;
    if (PARTS & 32) {
      // merge tree (same picks and order): the 16 lists cv/ce[16 L ..] are sorted best first under the strict
      // order (value desc, then index asc). Each round, simdgroup s merges lists 2s and 2s + 1 in registers: an
      // element's merged position is its index plus the other list's elements that beat it; positions < 16 stay.
      const ushort lane = tid & 31, i = lane & 15;
      threadgroup float* sv = cv;
      threadgroup uint* se = ce;
      threadgroup float* dv = cv2;
      threadgroup uint* de = ce2;
      for (uint nl = 16; nl > 1; nl >>= 1) {
        if (sgi < nl / 2) {
          const uint lst = 2 * sgi + (lane >> 4);
          const float x = sv[lst * 16 + i];
          const uint xe = se[lst * 16 + i];
          uint cnt = 0;
          for (ushort j = 0; j < 16; j++) {
            const ushort o = (lane < 16) ? ushort(16 + j) : j;
            const float u = simd_shuffle(x, o);
            const uint ue = simd_shuffle(xe, o);
            cnt += (u > x) || (u == x && ue < xe);
          }
          const uint pos = i + cnt;
          if (pos < 16) { dv[sgi * 16 + pos] = x; de[sgi * 16 + pos] = xe; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* tv = sv; sv = dv; dv = tv;
        threadgroup uint* te = se; se = de; de = te;
      }
      // tail on simdgroup 0: lane k holds pick k; the sum is the same left fold in k order, then each weight is
      // the same expression as the serial tail
      if (sgi == 0) {
        const uint ek = se[lane < 16 ? lane : 0];
        const float vk = sc[ek];
        float s = 0.0f;
        for (ushort k = 0; k < 16; k++) if (k < a.topk) s += simd_shuffle(vk, k);
        if (lane < a.topk) {
          topi[m * a.topk + lane] = ek;
          topw[m * a.topk + lane] = vk / (s + 1e-20f) * a.scale;
        }
      }
      return;
    }
    const uint c = tid & 255, h = tid >> 8;
    const float vc = cv[c];
    const uint ec = ce[c];
    uint rr = 0;
    for (uint f = h * 128; f < h * 128 + 128; f++) { const float u = cv[f]; rr += (u > vc) || (u == vc && ce[f] < ec); }
    cr[tid] = rr;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256) { const uint R = cr[tid] + cr[tid + 256]; if (R < a.topk) pick[R] = ec; }
  } else
  for (uint e = tid; e < a.E; e += ntg) {
    const float v = ch[e];
    uint r = 0;
    for (uint f = 0; f < a.E; f++) { const float u = ch[f]; r += (u > v) || (u == v && f < e); }
    if (r < a.topk) pick[r] = e;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (PARTS & 16) return;
  if (tid == 0) {
    float s = 0.0f;
    for (uint k = 0; k < a.topk; k++) s += sc[pick[k]];
    for (uint k = 0; k < a.topk; k++) {
      topi[m * a.topk + k] = pick[k];
      topw[m * a.topk + k] = sc[pick[k]] / (s + 1e-20f) * a.scale;
    }
  }
}

#define ROUTE_KERNEL(NAME, PARTS)                                                                          \
kernel void NAME(device const float* Y [[buffer(0)]], device const float* bias [[buffer(1)]],                \
                 device uint* topi [[buffer(2)]], device float* topw [[buffer(3)]],                          \
                 device bfloat* lat_frag [[buffer(4)]], device bfloat* mo_frag [[buffer(5)]],                \
                 constant RouteArgs& a [[buffer(6)]],                                                        \
                 uint m [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],        \
                 ushort ntg [[threads_per_threadgroup]]) {                                                   \
  threadgroup float sc[512], ch[512], cv[256], cv2[128];                                                     \
  threadgroup uint pick[32], ce[256], cr[512], ce2[128];                                                     \
  route_body<PARTS>(Y, bias, topi, topw, lat_frag, mo_frag, a, m, tid, ntg, sc, ch, pick, cv, ce, cr, cv2, ce2); \
}
ROUTE_KERNEL(h4_route, 7)
ROUTE_KERNEL(h4_route_p1, 1)
ROUTE_KERNEL(h4_route_p2, 2)
ROUTE_KERNEL(h4_route_p4, 4)
ROUTE_KERNEL(h4_route_p6, 6)
ROUTE_KERNEL(h4_route_p9, 9)
ROUTE_KERNEL(h4_route_p17, 17)
ROUTE_KERNEL(h4_route_bitonic, 103)
ROUTE_KERNEL(h4_route_sorted, 231)
ROUTE_KERNEL(h4_route_m, 39)  // HY4_ROUTE2: merge-tree top-k + simdgroup tail, same bits

// distinct experts of the step's rows, ascending -> slots, nslots; slot_of[e] for the combine;
// rmask[slot * 4] = 16-bit bitmask of rows routed to that expert (for mm2 a.rm)
// moegap probe: dst[i] = src[0]
kernel void h4_route_counts(device const uint* cnt [[buffer(0)]], device const uint* rows [[buffer(1)]],
                            device uint* hist [[buffer(2)]], constant uint& first [[buffer(3)]],
                            ushort lane [[thread_index_in_threadgroup]]) {
  hist[first + lane] = lane < cnt[0] ? rows[lane] : 0;
}

kernel void h4_u32cp(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]], constant uint& i [[buffer(2)]]) { dst[i] = src[0]; }

struct PlanArgs { uint M, topk, E; };
kernel void h4_plan(device const uint* topi [[buffer(0)]], device uint* slots [[buffer(1)]],
                    device uint* nslots [[buffer(2)]], device uint* slot_of [[buffer(3)]],
                    constant PlanArgs& a [[buffer(4)]], device uint* rmask [[buffer(5)]],
                    ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint used[512];
  for (uint e = tid; e < a.E; e += 512) atomic_store_explicit(&used[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < a.M * a.topk; i += 512)
    atomic_fetch_or_explicit(&used[topi[i]], 1u << (i / a.topk), memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup uint sgsum[16];
  const uint mask = tid < a.E ? atomic_load_explicit(&used[tid], memory_order_relaxed) : 0u;
  const uint u = mask ? 1u : 0u;
  const uint inc = simd_prefix_inclusive_sum(u);
  if ((tid & 31) == 31) sgsum[tid / 32] = inc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint base = 0;
  for (uint g = 0; g < tid / 32; g++) base += sgsum[g];
  const uint at = base + inc - u;
  if (tid < a.E) {
    if (u) { slots[at] = tid; rmask[at * 4] = mask; }
    slot_of[tid] = u ? at : 0xFFFFFFFFu;
  }
  if (tid == 511) nslots[0] = base + inc;
}

// routed latent output [m][c] = sum_k w_k * down[slot(e_k)][m][c] -> mo frag columns 0..lat
struct CombArgs { uint M, topk, lat, ystride; };
kernel void h4_combine(device const float* yd [[buffer(0)]], device const uint* topi [[buffer(1)]],
                       device const float* topw [[buffer(2)]], device const uint* slot_of [[buffer(3)]],
                       device bfloat* mo_frag [[buffer(4)]], constant CombArgs& a [[buffer(5)]],
                       uint2 g [[thread_position_in_grid]]) {
  const uint c = g.x, m = g.y;
  if (c >= a.lat || m >= a.M) return;
  float s = 0.0f;
  for (uint k = 0; k < a.topk; k++) {
    const uint sl = slot_of[topi[m * a.topk + k]];
    s = fma(topw[m * a.topk + k], yd[size_t(sl) * a.ystride + size_t(m) * a.lat + c], s);
  }
  mo_frag[frag_off(m, c, 2 * a.lat)] = bfloat(s);
}

// Target M=1. Slots already follow top-k order, so all 16 addresses are
// known without reading topi or slot_of. Retain the original FMA left fold.
kernel void h4_combine_solo(device const float* yd [[buffer(0)]],
                            device const float* topw [[buffer(1)]],
                            device bfloat* mo_frag [[buffer(2)]],
                            constant CombArgs& a [[buffer(3)]],
                            uint c [[thread_position_in_grid]]) {
  if (c >= a.lat) return;
  float s = 0.0f;
#pragma clang loop unroll(full)
  for (uint k = 0; k < 16; ++k)
    s = fma(topw[k], yd[k * a.ystride + c], s);
  mo_frag[frag_off(0, c, 2 * a.lat)] = bfloat(s);
}

// ------------------------------------------------------------------ Block-128 WHT on MoE act frags
struct WhtArgs { uint M, I; };
static inline void wht128_inplace(device bfloat* base, uint row, uint k0, uint I, ushort l) {
  // k0 is a multiple of 128, so (k0 + 4*l) is 4-aligned and frag_off(+0..+3) are 4 contiguous 8B-aligned bfloats.
  device bfloat4* p = (device bfloat4*)(base + frag_off(row, k0 + 4u * l, I));
  const bfloat4 v = *p;
  float a0 = float(v.x), a1 = float(v.y), a2 = float(v.z), a3 = float(v.w);
  // Stages 1 & 2 (strides 1, 2 in registers)
  { float t0 = a0 + a1, t1 = a0 - a1, t2 = a2 + a3, t3 = a2 - a3; a0 = t0; a1 = t1; a2 = t2; a3 = t3; }
  { float t0 = a0 + a2, t2 = a0 - a2, t1 = a1 + a3, t3 = a1 - a3; a0 = t0; a1 = t1; a2 = t2; a3 = t3; }
  // Stages 3..7 (strides 4, 8, 16, 32, 64 across the 32-lane simdgroup)
#pragma clang loop unroll(full)
  for (ushort mask = 1; mask <= 16; mask <<= 1) {
    const float sgn = (l & mask) ? -1.0f : 1.0f;
    const float b0 = simd_shuffle_xor(a0, mask);
    const float b1 = simd_shuffle_xor(a1, mask);
    const float b2 = simd_shuffle_xor(a2, mask);
    const float b3 = simd_shuffle_xor(a3, mask);
    a0 = fma(sgn, a0, b0);
    a1 = fma(sgn, a1, b1);
    a2 = fma(sgn, a2, b2);
    a3 = fma(sgn, a3, b3);
  }
  const float inv = 0.08838834764831845f;  // 1 / sqrt(128)
  *p = bfloat4(bfloat(a0 * inv), bfloat(a1 * inv), bfloat(a2 * inv), bfloat(a3 * inv));
}
// Prefill: act is compact frag_off(row, c, I) over row in [0, M*topk). 4 SGs (128 threads) = 4 rows/TG.
// Grid (I/128, ceil(M*topk / 4)), 128 threads.
kernel void h4_wht128_pf(device bfloat* act [[buffer(0)]], constant WhtArgs& a [[buffer(1)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort l [[thread_index_in_simdgroup]]) {
  const uint row = tg.y * 4u + sg;
  if (row < a.M) wht128_inplace(act, row, tg.x * 128u, a.I, l);
}
// Decode/verify: act is [smax][16 * I] frags; 1 SG per (block128, active slot) walks only set bits of rmask.
// Grid (I/128, smax), 32 threads.
kernel void h4_wht128_dec(device bfloat* act [[buffer(0)]], device const uint* nslots [[buffer(1)]],
                          device const uint* rmask [[buffer(2)]], constant WhtArgs& a [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]], ushort l [[thread_index_in_threadgroup]]) {
  const uint sl = tg.y;
  if (sl >= *nslots) return;
  uint mask = rmask[sl * 4u] & ((a.M >= 32u) ? 0xFFFFFFFFu : ((1u << a.M) - 1u));
  device bfloat* base = act + size_t(sl) * (a.I >> 5) * 512u;
  const uint k0 = tg.x * 128u;
  while (mask) {
    const uint m = ctz(mask);
    mask &= mask - 1u;
    wht128_inplace(base, m, k0, a.I, l);
  }
}

// ------------------------------------------------------------------ Engram
static inline float fp8_e4m3(uchar b) {
  const uint s = b >> 7, e = (b >> 3) & 15u, mnt = b & 7u;
  float v;
  if (e == 0) v = float(mnt) * 0.001953125f;            // 2^-9 subnormal step
  else if (e == 15 && mnt == 7) v = NAN;
  else v = ldexp(1.0f + float(mnt) * 0.125f, int(e) - 7);
  return s ? -v : v;
}
// rows [M][16][96] fp8 -> per-head rms * w -> frag [M][1536]. Grid (16, M), 96 threads.
struct EngRowArgs { uint M; float eps; };
kernel void h4_eng_rows(device const uchar* rows [[buffer(0)]], device const float* lnorm [[buffer(1)]],
                        device bfloat* frag [[buffer(2)]], constant EngRowArgs& a [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float sh[32];
  const uint hh = tg.x, m = tg.y;
  const float v = fp8_e4m3(rows[(size_t(m) * 16 + hh) * 96 + tid]);
  const float r = rsqrt(tg_sum(v * v, sh, tid, 96) / 96.0f + a.eps);
  frag[frag_off(m, hh * 96 + tid, 1536)] = bfloat(v * r * lnorm[hh * 96 + tid]);
}
// rows [M][16][60] affine u4_g32 (48B packed nibbles + 3 x half2(scale, bias)) -> per-head rms * w -> frag [M][1536].
kernel void h4_eng_rows_q4(device const uchar* rows [[buffer(0)]], device const float* lnorm [[buffer(1)]],
                           device bfloat* frag [[buffer(2)]], constant EngRowArgs& a [[buffer(3)]],
                           uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float sh[32];
  const uint hh = tg.x, m = tg.y;
  device const uchar* rp = rows + (size_t(m) * 16 + hh) * 60;
  const uchar b = rp[tid >> 1];
  const uint code = (tid & 1) ? (b >> 4) : (b & 15u);
  const half2 sb = ((device const half2*)(rp + 48))[tid >> 5];
  const float v = fma(float(code), float(sb.x), float(sb.y));
  const float r = rsqrt(tg_sum(v * v, sh, tid, 96) / 96.0f + a.eps);
  frag[frag_off(m, hh * 96 + tid, 1536)] = bfloat(v * r * lnorm[hh * 96 + tid]);
}
// h_s += (gate_s + hcs_s) * main, gate_s = sigmoid(signed sqrt(rms(k_s) . rms(h_s) / sqrt(H)))
struct EngMixArgs { uint M, H; float eps; };
kernel void h4_eng_mix(device float* h [[buffer(0)]], device const float* Y [[buffer(1)]],
                       device const float* bias [[buffer(2)]], device const float* nk [[buffer(3)]],
                       device const float* nq [[buffer(4)]], device const float* gamma [[buffer(5)]],
                       device const float* hcs [[buffer(6)]], device const uint* live [[buffer(7)]],
                       constant EngMixArgs& a [[buffer(8)]],
                       uint m [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                       ushort ntg [[threads_per_threadgroup]]) {
  threadgroup float shp[13][32];
  threadgroup float tot13[13];
  if (!live[m]) return;
  const uint H = a.H;
  device const float* y = Y + size_t(m) * 5 * H;
  device float* hr = h + size_t(m) * 4 * H;
  float acc[13];
  for (uint i = 0; i < 13; i++) acc[i] = 0.0f;
  for (uint c = tid; c < H; c += ntg) {
    const float v = y[4 * H + c] + bias[4 * H + c];
    acc[0] = fma(v, v, acc[0]);
    for (uint s = 0; s < 4; s++) {
      const float k = y[s * H + c] + bias[s * H + c], q = hr[s * H + c];
      acc[1 + 3 * s] = fma(k, k, acc[1 + 3 * s]);
      acc[2 + 3 * s] = fma(q, q, acc[2 + 3 * s]);
      acc[3 + 3 * s] = fma(k * nk[s * H + c], q * nq[s * H + c], acc[3 + 3 * s]);
    }
  }
  const ushort sgi = tid / 32, ns = (ntg + 31) / 32;
  for (uint i = 0; i < 13; i++) {
    const float t = simd_sum(acc[i]);
    if ((tid & 31) == 0) shp[i][sgi] = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 13) {
    float t = 0.0f;
    for (ushort k = 0; k < ns; k++) t += shp[tid][k];
    tot13[tid] = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float vr = rsqrt(tot13[0] / float(H) + a.eps);
  float g[4];
  for (uint s = 0; s < 4; s++) {
    const float K = tot13[1 + 3 * s], Q = tot13[2 + 3 * s], D = tot13[3 + 3 * s];
    float d = D * rsqrt(K / float(H) + a.eps) * rsqrt(Q / float(H) + a.eps) * rsqrt(float(H));
    d = sqrt(max(abs(d), 1e-6f)) * (d >= 0.0f ? 1.0f : -1.0f);
    g[s] = sigm(d);
  }
  for (uint c = tid; c < H; c += ntg) {
    const float main = gamma[c] * (y[4 * H + c] + bias[4 * H + c]) * vr;
    for (uint s = 0; s < 4; s++) hr[s * H + c] = fma(g[s] + hcs[s * H + c], main, hr[s * H + c]);
  }
}

// ------------------------------------------------------------------ argmax
struct ArgArgs { uint M, N; };
kernel void h4_argmax(device const float* y [[buffer(0)]], device uint* out [[buffer(1)]],
                      constant ArgArgs& a [[buffer(2)]], uint m [[threadgroup_position_in_grid]],
                      ushort tid [[thread_index_in_threadgroup]], ushort ntg [[threads_per_threadgroup]]) {
  threadgroup float bv[32];
  threadgroup uint bi[32];
  device const float* r = y + size_t(m) * a.N;
  float v = -INFINITY;
  uint idx = 0;
  for (uint i = tid; i < a.N; i += ntg) if (r[i] > v) { v = r[i]; idx = i; }
  for (ushort off = 16; off > 0; off >>= 1) {
    const float ov = simd_shuffle_down(v, off);
    const uint oi = simd_shuffle_down(idx, off);
    if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
  }
  if ((tid & 31) == 0) { bv[tid / 32] = v; bi[tid / 32] = idx; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float b = bv[0]; uint bix = bi[0];
    for (uint s = 1; s < ntg / 32; s++) if (bv[s] > b || (bv[s] == b && bi[s] < bix)) { b = bv[s]; bix = bi[s]; }
    out[m] = bix;
  }
}

// ------------------------------------------------------------------ prefill MoE planning
// Per-expert row lists for mmpg. slots = active experts ascending, roff/rcnt per slot, rlist = the
// expert's rows, cidx[m * topk + k] = compact row of that pick. Counts and placement through
// threadgroup atomics over all picks (1024 threads), so the order of rows inside an expert's list
// is arbitrary: each compact row is computed on its own, so no output bit depends on it.
struct ListArgs { uint M, topk, E, tile_rows, gx_gu, gx_dn; };
DANKATTN_DEFINE_PLAN_LISTS(h4_plan_lists, ListArgs)
// routed latent output of prefill rows from the compact down outputs
struct CombCArgs { uint M, topk, lat; };
kernel void h4_combine_c(device const float* yd [[buffer(0)]], device const uint* cidx [[buffer(1)]],
                         device const float* topw [[buffer(2)]], device bfloat* mo_frag [[buffer(3)]],
                         constant CombCArgs& a [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
  const uint c = g.x, m = g.y;
  if (c >= a.lat || m >= a.M) return;
  float s = 0.0f;
  for (uint k = 0; k < a.topk; k++)
    s = fma(topw[m * a.topk + k], yd[size_t(cidx[m * a.topk + k]) * a.lat + c], s);
  mo_frag[frag_off(m, c, 2 * a.lat)] = bfloat(s);
}

// ------------------------------------------------------------------ DFly2 drafter
// x[m][c] += (g ? g[c] : 1) * y[m][c]  (residual adds; the slot-0 fusion's gate)
struct AddArgs { uint M, H, ldy, gated; };
kernel void h4_add(device float* x [[buffer(0)]], device const float* yv [[buffer(1)]], device const float* g [[buffer(2)]],
                   constant AddArgs& a [[buffer(3)]], uint2 t [[thread_position_in_grid]]) {
  const uint c = t.x, m = t.y;
  if (c >= a.H || m >= a.M) return;
  const float v = yv[size_t(m) * a.ldy + c];
  x[size_t(m) * a.H + c] += a.gated ? g[c] * v : v;
}
// draft key lists: row q of the block sees the target layer's selection of the source row (all
// positions < the anchor), then the block's own positions anchor..anchor+q
struct DselArgs { uint rows, src, anchor, selmax_t, selmax_d; };
kernel void h4_dsel(device const uint* tsel [[buffer(0)]], device const uint* tnsel [[buffer(1)]],
                    device uint* dsel [[buffer(2)]], device uint* dnsel [[buffer(3)]], constant DselArgs& a [[buffer(4)]],
                    uint2 t [[thread_position_in_grid]]) {
  const uint i = t.x, q = t.y;
  if (q >= a.rows) return;
  const uint nh = tnsel[a.src];
  device uint* o = dsel + size_t(q) * a.selmax_d;
  if (i < nh) o[i] = tsel[size_t(a.src) * a.selmax_t + i];
  else if (i <= nh + q) o[i] = a.anchor + (i - nh);
  if (i == 0) dnsel[q] = nh + q + 1;
}
// Fused DFly2 post-attn norm + residual add + post-ln -> frag (replaces 3 dispatches per layer with 1)
struct DPostArgs { uint M, H; float eps; };
kernel void h4_d_post_add_ln(device const float* Yo [[buffer(0)]], device const float* post_w [[buffer(1)]],
                             device float* dx [[buffer(2)]], device const float* ln_w [[buffer(3)]],
                             device bfloat* frag [[buffer(4)]], constant DPostArgs& a [[buffer(5)]],
                             uint m [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                             ushort ntg [[threads_per_threadgroup]]) {
  threadgroup float sh[32];
  device const float* yr = Yo + size_t(m) * a.H;
  device float* xr = dx + size_t(m) * a.H;
  float s0 = 0.0f;
  for (uint i = tid; i < a.H; i += ntg) s0 = fma(yr[i], yr[i], s0);
  const float r0 = rsqrt(tg_sum(s0, sh, tid, ntg) / float(a.H) + a.eps);
  float s1 = 0.0f;
  for (uint i = tid; i < a.H; i += ntg) {
    const float v = xr[i] + yr[i] * r0 * post_w[i];
    xr[i] = v;
    s1 = fma(v, v, s1);
  }
  const float r1 = rsqrt(tg_sum(s1, sh, tid, ntg) / float(a.H) + a.eps);
  for (uint i = tid; i < a.H; i += ntg) frag[frag_off(m, i, a.H)] = bfloat(xr[i] * r1 * ln_w[i]);
}

// out = x + y as a frag (no norm): the corrected draft hidden feeds lm_head directly
struct AddFArgs { uint M, H, ldx, offx; };
kernel void h4_add_frag(device const float* x [[buffer(0)]], device const float* yv [[buffer(1)]],
                        device bfloat* frag [[buffer(2)]], constant AddFArgs& a [[buffer(3)]],
                        device const uint* gate [[buffer(4)]], uint2 t [[thread_position_in_grid]]) {
  if (gate[0] == 0) return;
  const uint c = t.x, m = t.y;
  if (c >= a.H || m >= a.M) return;
  const float v = x[size_t(m) * a.ldx + a.offx + c] + yv[size_t(m) * a.H + c];
  frag[frag_off(m, c, a.H)] = bfloat(v);
}

// ------------------------------------------------------------------ sampling
// Gumbel-max: token = argmax_t(logit_t / T + G(seed, pos, t)), G from a counter hash, so a position's
// draw is fixed by (seed, position) alone: exact categorical sampling at temperature T, deterministic per
// seed, and speculation stays exact (a draft is accepted iff it equals the token drawn here).
// (hmix, gumbel, fkey_inv, trunc_cut live in sampling.metal included above.)

struct SampArgs { uint M, N, p0, s0, s1; float inv_t; float lmin; float top_p; uint top_k; };  // lmin: log(min_p), -inf off
kernel void h4_sample(device const float* y [[buffer(0)]], device uint* out [[buffer(1)]],
                      constant SampArgs& a [[buffer(2)]], uint m [[threadgroup_position_in_grid]],
                      ushort tid [[thread_index_in_threadgroup]], ushort ntg [[threads_per_threadgroup]]) {
  threadgroup float bv[32], bm[32];
  threadgroup uint bi[32], pn[2];
  threadgroup atomic_uint hist[TOP_P_WORDS];
  device const float* r = y + size_t(m) * a.N;
  const uint pos = a.p0 + m;
  const float M_ = sampling_peak(r, a.N, a.inv_t, bm, tid, ntg);
  const TopKCut cut = trunc_cut(r, nullptr, 0u, a.N, a.inv_t, M_, a.lmin, a.top_p, a.top_k, hist, pn, tid, ntg);
  float v = -INFINITY;
  uint idx = 0;
  for (uint i = tid; i < a.N; i += ntg) {
    const float l = r[i] * a.inv_t;
    if (!in_top_k(l, i, cut)) continue;
    const float s = l + gumbel(a.s0, a.s1, pos, i);
    if (s > v) { v = s; idx = i; }
  }
  for (ushort off = 16; off > 0; off >>= 1) {
    const float ov = simd_shuffle_down(v, off);
    const uint oi = simd_shuffle_down(idx, off);
    if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
  }
  if ((tid & 31) == 0) { bv[tid / 32] = v; bi[tid / 32] = idx; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float b = bv[0]; uint bix = bi[0];
    for (uint s = 1; s < ntg / 32; s++) if (bv[s] > b || (bv[s] == b && bi[s] < bix)) { b = bv[s]; bix = bi[s]; }
    out[m] = bix;
  }
}

// EXPERIMENT (HY4_TOL, branch spec-tol): verify-row sampling that accepts a near-tie draft. Same draw as
// h4_sample / h4_argmax; then, if row m+1's input token (the draft this row verifies) survives the same
// truncation and its score is within tol of the winner's, it is emitted instead. NOT exact: output differs
// from plain decoding wherever a substitution happens. tol is in score units (logit / T, Gumbel added).
struct TolArgs { uint M, N, p0, s0, s1; float inv_t; float lmin; float top_p; uint top_k; float tol; uint samp; };
kernel void h4_sample_tol(device const float* y [[buffer(0)]], device uint* out [[buffer(1)]],
                          constant TolArgs& a [[buffer(2)]], device const uint* ids [[buffer(3)]],
                          device uint* nsub [[buffer(4)]],
                          uint m [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]], ushort ntg [[threads_per_threadgroup]]) {
  threadgroup float bv[32], bm[32];
  threadgroup uint bi[32], pn[2];
  threadgroup atomic_uint hist[TOP_P_WORDS];
  device const float* r = y + size_t(m) * a.N;
  const uint pos = a.p0 + m;
  const float it = a.samp ? a.inv_t : 1.0f;
  const float M_ = sampling_peak(r, a.N, it, bm, tid, ntg);
  const TopKCut cut = a.samp ? trunc_cut(r, nullptr, 0u, a.N, it, M_, a.lmin, a.top_p, a.top_k,
                                       hist, pn, tid, ntg)
                           : TopKCut{-INFINITY, 0xFFFFFFFFu};
  float v = -INFINITY;
  uint idx = 0;
  for (uint i = tid; i < a.N; i += ntg) {
    const float l = r[i] * it;
    if (!in_top_k(l, i, cut)) continue;
    const float s = a.samp ? l + gumbel(a.s0, a.s1, pos, i) : l;
    if (s > v) { v = s; idx = i; }
  }
  for (ushort off = 16; off > 0; off >>= 1) {
    const float ov = simd_shuffle_down(v, off);
    const uint oi = simd_shuffle_down(idx, off);
    if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
  }
  if ((tid & 31) == 0) { bv[tid / 32] = v; bi[tid / 32] = idx; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float b = bv[0]; uint bix = bi[0];
    for (uint s = 1; s < ntg / 32; s++) if (bv[s] > b || (bv[s] == b && bi[s] < bix)) { b = bv[s]; bix = bi[s]; }
    if (m + 1 < a.M && a.tol > 0.0f) {
      const uint c = ids[m + 1];
      if (c < a.N && c != bix) {
        const float lc = r[c] * it;
        if (in_top_k(lc, c, cut)) {
          const float sc = a.samp ? lc + gumbel(a.s0, a.s1, pos, c) : lc;
          if (b - sc <= a.tol) { bix = c; atomic_fetch_add_explicit((device atomic_uint*)nsub, 1u, memory_order_relaxed); }
        }
      }
    }
    out[m] = bix;
  }
}

// argmax / Gumbel draw that also writes the chosen token's softmax probability at temperature 1 (or T):
// the drafter's confidence, which decides how many drafts a round verifies
kernel void h4_pick_p(device const float* y [[buffer(0)]], device uint* out [[buffer(1)]],
                      constant SampArgs& a [[buffer(2)]], device float* prob [[buffer(3)]],
                      device float* pmax [[buffer(4)]], device const uint* gate [[buffer(5)]],
                      device float* marg [[buffer(6)]],
                      uint m [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort ntg [[threads_per_threadgroup]]) {
  if (gate[0] == 0) return;  // a dead draft (h4_dgate): nothing reads its token
  threadgroup float bv[32], bm[32], bs[32], bv2[32];
  threadgroup uint bi[32], pn[2];
  threadgroup atomic_uint hist[TOP_P_WORDS];
  device const float* r = y + size_t(m) * a.N;
  const bool samp = a.inv_t > 0.0f;  // greedy callers pass inv_t < 0
  const float it = samp ? a.inv_t : 1.0f;
  const float M_ = sampling_peak(r, a.N, it, bm, tid, ntg);
  const TopKCut cut = samp ? trunc_cut(r, nullptr, 0u, a.N, it, M_, a.lmin, a.top_p, a.top_k,
                                       hist, pn, tid, ntg)
                           : TopKCut{-INFINITY, 0xFFFFFFFFu};
  // v2: the runner-up's (perturbed) score, for the margin; top-1 selection and its tie-break are unchanged
  float v = -INFINITY, v2 = -INFINITY, se = 0.0f;
  uint idx = 0;
  for (uint i = tid; i < a.N; i += ntg) {
    const float l = r[i] * it;
    if (isfinite(l)) se += exp(l - M_);
    if (!in_top_k(l, i, cut)) continue;
    const float s = samp ? l + gumbel(a.s0, a.s1, a.p0 + m, i) : l;
    if (s > v) { v2 = v; v = s; idx = i; } else if (s > v2) v2 = s;
  }
  for (ushort off = 16; off > 0; off >>= 1) {
    const float ov = simd_shuffle_down(v, off);
    const uint oi = simd_shuffle_down(idx, off);
    const float ov2 = simd_shuffle_down(v2, off);
    if (ov > v || (ov == v && oi < idx)) { v2 = max(v, ov2); v = ov; idx = oi; } else v2 = max(v2, ov);
  }
  se = simd_sum(se);
  if ((tid & 31) == 0) { bv[tid / 32] = v; bi[tid / 32] = idx; bs[tid / 32] = se; bv2[tid / 32] = v2; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float b = bv[0], b2 = bv2[0]; uint bix = bi[0]; float S = 0.0f;
    for (uint s = 1; s < ntg / 32; s++) {
      if (bv[s] > b || (bv[s] == b && bi[s] < bix)) { b2 = max(b, bv2[s]); b = bv[s]; bix = bi[s]; } else b2 = max(b2, bv[s]);
    }
    for (uint s = 0; s < ntg / 32; s++) S += bs[s];
    out[m] = bix;
    marg[m] = S > 0.0f ? b - b2 : 0.0f;  // +inf when nothing else survived truncation
    prob[m] = S > 0.0f ? exp(r[bix] * it - M_) / S : 0.0f;
    pmax[m] = S > 0.0f ? 1.0f / S : 0.0f;  // the distribution's top probability: a confidence that does not depend on the draw
  }
}

// gate[0] = 1 while the drafts so far keep their cumulative probability at or above the cut (the host's rule, so a
// draft the host would verify always has its head computed); probabilities of dead drafts are stale but <= 1
struct DgArgs { uint n; float cut; };
kernel void h4_dgate(device const float* prob [[buffer(0)]], device uint* gate [[buffer(1)]], constant DgArgs& a [[buffer(2)]]) {
  float c = 1.0f;
  for (uint i = 0; i < a.n; i++) c *= prob[i];
  gate[0] = c >= a.cut ? 1u : 0u;
}

// ------------------------------------------------------------------ batched multi-lane DFly2 drafting
struct DraftEhRow { device const float* xf; uint dx_row, xf_row; };
struct DraftEhArgs { uint n, H; float eps; };
// Pack n lanes' slot-0 fusion inputs: rms(dx[dx_row]) * enorm -> dfrag2[j, 0..H), rms(xf[xf_row]) * hnorm -> dfrag2[j, H..2H)
kernel void h4_draft_eh_rms(device const float* dx [[buffer(0)]], device const float* enorm [[buffer(1)]],
                            device const float* hnorm [[buffer(2)]], device bfloat* dfrag2 [[buffer(3)]],
                            device const DraftEhRow* rows [[buffer(4)]], constant DraftEhArgs& a [[buffer(5)]],
                            uint j [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                            ushort ntg [[threads_per_threadgroup]]) {
  threadgroup float sh[2][32];
  const DraftEhRow r = rows[j];
  device const float* xr = dx + size_t(r.dx_row) * a.H;
  device const float* hr = r.xf + size_t(r.xf_row) * a.H;
  float s0 = 0.0f, s1 = 0.0f;
  for (uint i = tid; i < a.H; i += ntg) {
    s0 = fma(xr[i], xr[i], s0);
    s1 = fma(hr[i], hr[i], s1);
  }
  const ushort sgi = tid / 32, ns = (ntg + 31) / 32;
  const float t0 = simd_sum(s0), t1 = simd_sum(s1);
  if ((tid & 31) == 0) { sh[0][sgi] = t0; sh[1][sgi] = t1; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot0 = 0.0f, tot1 = 0.0f;
  for (ushort k = 0; k < ns; k++) { tot0 += sh[0][k]; tot1 += sh[1][k]; }
  const float r0 = rsqrt(tot0 / float(a.H) + a.eps), r1 = rsqrt(tot1 / float(a.H) + a.eps);
  for (uint i = tid; i < a.H; i += ntg) {
    dfrag2[frag_off(j, i, 2 * a.H)] = bfloat(xr[i] * r0 * enorm[i]);
    dfrag2[frag_off(j, a.H + i, 2 * a.H)] = bfloat(hr[i] * r1 * hnorm[i]);
  }
}

// dx[row0[j]][c] += gate[c] * Yo[j][c]
struct DraftAddArgs { uint n, H; };
kernel void h4_draft_eh_add(device float* dx [[buffer(0)]], device const float* Yo [[buffer(1)]],
                            device const float* gate [[buffer(2)]], device const uint* row0 [[buffer(3)]],
                            constant DraftAddArgs& a [[buffer(4)]], uint2 t [[thread_position_in_grid]]) {
  const uint c = t.x, j = t.y;
  if (c >= a.H || j >= a.n) return;
  dx[size_t(row0[j]) * a.H + c] += gate[c] * Yo[size_t(j) * a.H + c];
}

// Per-row draft key lists across lanes: row m belongs to a lane with its own tsel/tnsel/src/anchor/local_q
struct DselLaneRow { device const uint* tsel; device const uint* tnsel; uint src, anchor, q; };
struct DselLaneArgs { uint M, selmax_t, selmax_d; };
kernel void h4_dsel_lanes(device const DselLaneRow* rows [[buffer(0)]], device uint* dsel [[buffer(1)]],
                          device uint* dnsel [[buffer(2)]], constant DselLaneArgs& a [[buffer(3)]],
                          uint2 t [[thread_position_in_grid]]) {
  const uint i = t.x, m = t.y;
  if (m >= a.M) return;
  const DselLaneRow r = rows[m];
  const uint nh = r.tnsel[r.src];
  device uint* o = dsel + size_t(m) * a.selmax_d;
  if (i < nh) o[i] = r.tsel[size_t(r.src) * a.selmax_t + i];
  else if (i <= nh + r.q) o[i] = r.anchor + (i - nh);
  if (i == 0) dnsel[m] = nh + r.q + 1;
}

// Fused hidden-correction input for step s2 across n lanes:
// rms(dh[row0[j] + s2 + first]) * hchn -> dfrag2[j, 0..H), rms(embed[tok_j]) * hcen -> dfrag2[j, H..2H)
struct DraftHcArgs { uint n, H, s2; float eps; uint first; };
kernel void h4_draft_hc_in(device const float* dh [[buffer(0)]], device const bfloat* E [[buffer(1)]],
                           device const float* hchn [[buffer(2)]], device const float* hcen [[buffer(3)]],
                           device const uint* row0 [[buffer(4)]], device const uint* tok_in [[buffer(5)]],
                           device const uint* max_d [[buffer(6)]], device const uint* gate [[buffer(7)]],
                           device bfloat* dfrag2 [[buffer(8)]], constant DraftHcArgs& a [[buffer(9)]],
                           uint j [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                           ushort ntg [[threads_per_threadgroup]]) {
  if (gate[0] == 0 || a.s2 >= max_d[j]) return;
  threadgroup float sh[2][32];
  device const float* hr = dh + size_t(row0[j] + a.s2 + a.first) * a.H;
  device const bfloat* er = E + size_t(tok_in[j]) * a.H;
  float s0 = 0.0f, s1 = 0.0f;
  for (uint i = tid; i < a.H; i += ntg) {
    const float hv = hr[i], ev = float(er[i]);
    s0 = fma(hv, hv, s0);
    s1 = fma(ev, ev, s1);
  }
  const ushort sgi = tid / 32, ns = (ntg + 31) / 32;
  const float t0 = simd_sum(s0), t1 = simd_sum(s1);
  if ((tid & 31) == 0) { sh[0][sgi] = t0; sh[1][sgi] = t1; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot0 = 0.0f, tot1 = 0.0f;
  for (ushort k = 0; k < ns; k++) { tot0 += sh[0][k]; tot1 += sh[1][k]; }
  const float r0 = rsqrt(tot0 / float(a.H) + a.eps), r1 = rsqrt(tot1 / float(a.H) + a.eps);
  for (uint i = tid; i < a.H; i += ntg) {
    dfrag2[frag_off(j, i, 2 * a.H)] = bfloat(hr[i] * r0 * hchn[i]);
    dfrag2[frag_off(j, a.H + i, 2 * a.H)] = bfloat(float(er[i]) * r1 * hcen[i]);
  }
}

// Per-lane hidden correction add -> frag (for lm_head_w4)
struct DraftCorrArgs { uint n, H, s2; };
kernel void h4_draft_corr(device const float* dh [[buffer(0)]], device const float* Yo [[buffer(1)]],
                          device const uint* row0 [[buffer(2)]], device const uint* max_d [[buffer(3)]],
                          device const uint* gate [[buffer(4)]], device bfloat* frag [[buffer(5)]],
                          constant DraftCorrArgs& a [[buffer(6)]], uint2 t [[thread_position_in_grid]]) {
  const uint c = t.x, j = t.y;
  if (c >= a.H || j >= a.n || gate[0] == 0 || a.s2 >= max_d[j]) return;
  const float v = dh[size_t(row0[j] + a.s2 + 1) * a.H + c] + Yo[size_t(j) * a.H + c];
  frag[frag_off(j, c, a.H)] = bfloat(v);
}

// Per-lane draft sampling (same bits as h4_pick_p, per-row SampRow)
struct SampRow { uint N, pos, s0, s1; float inv_t, lmin, top_p; uint top_k; };
kernel void h4_pick_p_lanes(device const float* y [[buffer(0)]], device uint* out [[buffer(1)]],
                            device const SampRow* sr [[buffer(2)]], device float* prob [[buffer(3)]],
                            device float* pmax [[buffer(4)]], device const uint* gate [[buffer(5)]],
                            device const uint* max_d [[buffer(6)]], constant uint& s2 [[buffer(7)]],
                            device float* marg [[buffer(8)]],
                            uint m [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                            ushort ntg [[threads_per_threadgroup]]) {
  if (gate[0] == 0 || s2 >= max_d[m]) return;
  threadgroup float bv[32], bm[32], bs[32], bv2[32];
  threadgroup uint bi[32], pn[2];
  threadgroup atomic_uint hist[TOP_P_WORDS];
  const SampRow a = sr[m];
  device const float* r = y + size_t(m) * a.N;
  const bool samp = a.inv_t > 0.0f;
  const float it = samp ? a.inv_t : 1.0f;
  const float M_ = sampling_peak(r, a.N, it, bm, tid, ntg);
  const TopKCut cut = samp ? trunc_cut(r, nullptr, 0u, a.N, it, M_, a.lmin, a.top_p, a.top_k,
                                       hist, pn, tid, ntg)
                           : TopKCut{-INFINITY, 0xFFFFFFFFu};
  // v2: the runner-up's (perturbed) score, for the margin; top-1 selection and its tie-break are unchanged
  float v = -INFINITY, v2 = -INFINITY, se = 0.0f;
  uint idx = 0;
  for (uint i = tid; i < a.N; i += ntg) {
    const float l = r[i] * it;
    if (isfinite(l)) se += exp(l - M_);
    if (!in_top_k(l, i, cut)) continue;
    const float s = samp ? l + gumbel(a.s0, a.s1, a.pos, i) : l;
    if (s > v) { v2 = v; v = s; idx = i; } else if (s > v2) v2 = s;
  }
  for (ushort off = 16; off > 0; off >>= 1) {
    const float ov = simd_shuffle_down(v, off);
    const uint oi = simd_shuffle_down(idx, off);
    const float ov2 = simd_shuffle_down(v2, off);
    if (ov > v || (ov == v && oi < idx)) { v2 = max(v, ov2); v = ov; idx = oi; } else v2 = max(v2, ov);
  }
  se = simd_sum(se);
  if ((tid & 31) == 0) { bv[tid / 32] = v; bi[tid / 32] = idx; bs[tid / 32] = se; bv2[tid / 32] = v2; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float b = bv[0], b2 = bv2[0]; uint bix = bi[0]; float S = 0.0f;
    for (uint s = 1; s < ntg / 32; s++) {
      if (bv[s] > b || (bv[s] == b && bi[s] < bix)) { b2 = max(b, bv2[s]); b = bv[s]; bix = bi[s]; } else b2 = max(b2, bv[s]);
    }
    for (uint s = 0; s < ntg / 32; s++) S += bs[s];
    out[m] = bix;
    marg[m] = S > 0.0f ? b - b2 : 0.0f;  // +inf when nothing else survived truncation
    prob[m] = S > 0.0f ? exp(r[bix] * it - M_) / S : 0.0f;
    pmax[m] = S > 0.0f ? 1.0f / S : 0.0f;
  }
}

struct DgLaneArgs { uint n_lanes, step, stride; float cut; };
kernel void h4_dgate_lanes(device const float* prob [[buffer(0)]], device const uint* max_d [[buffer(1)]],
                           device uint* gate [[buffer(2)]], constant DgLaneArgs& a [[buffer(3)]]) {
  uint any = 0u;
  for (uint j = 0; j < a.n_lanes; j++) {
    if (a.step >= max_d[j]) continue;
    float c = 1.0f;
    for (uint i = 0; i < a.step; i++) c *= prob[i * a.stride + j];
    if (c >= a.cut) { any = 1u; break; }
  }
  gate[0] = any;
}

// Per-row sampling for multi-lane steps: each row carries its own pos, seed, temperature (inv_t <= 0: greedy),
// min_p, top_p, and top_k. Identical bits to h4_argmax (greedy) and h4_sample (sampled).
kernel void h4_sample_lanes(device const float* y [[buffer(0)]], device uint* out [[buffer(1)]],
                            device const SampRow* sr [[buffer(2)]], uint m [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]], ushort ntg [[threads_per_threadgroup]]) {
  threadgroup float bv[32], bm[32];
  threadgroup uint bi[32], pn[2];
  threadgroup atomic_uint hist[TOP_P_WORDS];
  const SampRow a = sr[m];
  device const float* r = y + size_t(m) * a.N;
  float v = -INFINITY;
  uint idx = 0;
  if (a.inv_t <= 0.0f) {
    for (uint i = tid; i < a.N; i += ntg) if (r[i] > v) { v = r[i]; idx = i; }
  } else {
    const float M_ = sampling_peak(r, a.N, a.inv_t, bm, tid, ntg);
    const TopKCut cut = trunc_cut(r, nullptr, 0u, a.N, a.inv_t, M_, a.lmin, a.top_p, a.top_k, hist, pn, tid, ntg);
    for (uint i = tid; i < a.N; i += ntg) {
      const float l = r[i] * a.inv_t;
      if (!in_top_k(l, i, cut)) continue;
      const float s = l + gumbel(a.s0, a.s1, a.pos, i);
      if (s > v) { v = s; idx = i; }
    }
  }
  for (ushort off = 16; off > 0; off >>= 1) {
    const float ov = simd_shuffle_down(v, off);
    const uint oi = simd_shuffle_down(idx, off);
    if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
  }
  if ((tid & 31) == 0) { bv[tid / 32] = v; bi[tid / 32] = idx; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float b = bv[0]; uint bix = bi[0];
    for (uint s = 1; s < ntg / 32; s++) if (bv[s] > b || (bv[s] == b && bi[s] < bix)) { b = bv[s]; bix = bi[s]; }
    out[m] = bix;
  }
}


// ------------------------------------------------------------------ DFly2 AttentiveCorrection
// Gated intra-block prefix attention over slots 0..slot (<= 16 keys), added directly into ofrag
// (which already holds the context sparse-attention read from h4_attn_merge).
struct AcBlkArgs { uint M, nh, rs, slot, blk_stride; float scale; };
kernel void h4_ac_block_attn(device const float* qlat [[buffer(0)]], device const float* qr [[buffer(1)]],
                             device const bfloat* ac_blk [[buffer(2)]], device const float* bgate [[buffer(3)]],
                             device const float* brel [[buffer(4)]], device const float* bsink [[buffer(5)]],
                             device const float* bgbias [[buffer(6)]], device bfloat* ofrag [[buffer(7)]],
                             device const uint* gate [[buffer(8)]], constant AcBlkArgs& a [[buffer(9)]],
                             uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
  if (gate[0] == 0) return;
  threadgroup float sh[32];
  threadgroup float wj[16];
  threadgroup float gscale;
  const uint hh = tg.x, m = tg.y;
  const uint nkeys = a.slot + 1;
  device const float* q = qlat + (size_t(hh) * a.rs + m) * 512;
  device const float* qpe = qr + (size_t(m) * a.nh + hh) * 64;
  device const bfloat* blk = ac_blk + size_t(m) * a.blk_stride * 576;
  for (uint j = 0; j < nkeys; j++) {
    device const bfloat* kj = blk + size_t(j) * 576;
    float s = 0.0f;
    for (uint d = tid; d < 512; d += 128) s = fma(q[d], float(kj[lat_phys(d)]), s);
    if (tid < 64) s = fma(qpe[tid], float(kj[lat_phys(512 + tid)]), s);
    const float dot = tg_sum(s, sh, tid, 128);
    if (tid == 0) wj[j] = dot * a.scale + brel[hh * 16 + (a.slot - j)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float M_ = bsink[hh];
    for (uint j = 0; j < nkeys; j++) M_ = max(M_, wj[j]);
    float den = exp(bsink[hh] - M_);
    for (uint j = 0; j < nkeys; j++) { wj[j] = exp(wj[j] - M_); den += wj[j]; }
    const float g = tanh(bgate[size_t(m) * a.nh + hh] + bgbias[hh * 16 + a.slot]);
    gscale = g / den;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float gs = gscale;
  device bfloat* fr = ofrag + size_t(hh) * a.rs * 512;
  for (uint d = tid; d < 512; d += 128) {
    const uint pd = lat_phys(d);
    float acc = 0.0f;
    for (uint j = 0; j < nkeys; j++) acc = fma(wj[j], float(blk[size_t(j) * 576 + pd]), acc);
    const uint off = frag_off(m, d, 512);
    fr[off] = bfloat(float(fr[off]) + gs * acc);
  }
}

// Ungated vb_out[head][m][256] -> frag [M, nh*256] for AttentiveCorrection o_proj
struct YvFragArgs { uint M, nh, rs; };
kernel void h4_yv_to_frag(device const float* vb [[buffer(0)]], device bfloat* ofrag [[buffer(1)]],
                          device const uint* gate [[buffer(2)]], constant YvFragArgs& a [[buffer(3)]],
                          uint2 g [[thread_position_in_grid]]) {
  if (gate[0] == 0) return;
  const uint i = g.x, m = g.y, N = a.nh * 256;
  if (i >= N || m >= a.M) return;
  const uint hh = i / 256, d = i % 256;
  ofrag[frag_off(m, i, N)] = bfloat(vb[(size_t(hh) * a.rs + m) * 256 + d]);
}

// out = x + y1 + y2 as a frag (gated): SwiGLU + AttentiveCorrection -> lm_head
kernel void h4_add_frag2(device const float* x [[buffer(0)]], device const float* y1 [[buffer(1)]],
                         device const float* y2 [[buffer(2)]], device bfloat* frag [[buffer(3)]],
                         constant AddFArgs& a [[buffer(4)]], device const uint* gate [[buffer(5)]],
                         uint2 t [[thread_position_in_grid]]) {
  if (gate[0] == 0) return;
  const uint c = t.x, m = t.y;
  if (c >= a.H || m >= a.M) return;
  const float v = x[size_t(m) * a.ldx + a.offx + c] + y1[size_t(m) * a.H + c] + y2[size_t(m) * a.H + c];
  frag[frag_off(m, c, a.H)] = bfloat(v);
}

// Gate AttentiveCorrection's context nsel and head count by dgate[s2]: sets nsel_out[0] = gate[0] ? nsel_in[0] : 0
// and nh_out[0] = gate[0] ? nh : 0 so dead tail slots skip d_ac_kb, d_ac_attn, and d_ac_vb.
struct AcGateArgs { uint nh; };
kernel void h4_ac_gate_nsel(device const uint* nsel_in [[buffer(0)]], device const uint* gate [[buffer(1)]],
                            device uint* nsel_out [[buffer(2)]], device uint* nh_out [[buffer(3)]],
                            constant AcGateArgs& a [[buffer(4)]], uint tid [[thread_position_in_grid]]) {
  if (tid == 0) {
    const uint on = gate[0] != 0 ? 1u : 0u;
    nsel_out[0] = on ? nsel_in[0] : 0u;
    nh_out[0] = on ? a.nh : 0u;
  }
}

// Multi-lane slot-0 block-key input: dfrag2[j] = [norm(dh[row0[j]]); norm(embed[anchor[j]])]
struct AcBlk0Args { uint n, H; float eps; };
kernel void h4_ac_blk0_in(device const float* dh [[buffer(0)]], device const bfloat* E [[buffer(1)]],
                          device const float* hchn [[buffer(2)]], device const float* hcen [[buffer(3)]],
                          device const uint* row0 [[buffer(4)]], device const uint* anchor [[buffer(5)]],
                          device bfloat* dfrag2 [[buffer(6)]], constant AcBlk0Args& a [[buffer(7)]],
                          uint j [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                          ushort ntg [[threads_per_threadgroup]]) {
  threadgroup float sh[2][32];
  device const float* hr = dh + size_t(row0[j]) * a.H;
  device const bfloat* er = E + size_t(anchor[j]) * a.H;
  float s0 = 0.0f, s1 = 0.0f;
  for (uint i = tid; i < a.H; i += ntg) {
    const float hv = hr[i], ev = float(er[i]);
    s0 = fma(hv, hv, s0);
    s1 = fma(ev, ev, s1);
  }
  const ushort sgi = tid / 32, ns = (ntg + 31) / 32;
  const float t0 = simd_sum(s0), t1 = simd_sum(s1);
  if ((tid & 31) == 0) { sh[0][sgi] = t0; sh[1][sgi] = t1; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot0 = 0.0f, tot1 = 0.0f;
  for (ushort k = 0; k < ns; k++) { tot0 += sh[0][k]; tot1 += sh[1][k]; }
  const float r0 = rsqrt(tot0 / float(a.H) + a.eps), r1 = rsqrt(tot1 / float(a.H) + a.eps);
  for (uint i = tid; i < a.H; i += ntg) {
    dfrag2[frag_off(j, i, 2 * a.H)] = bfloat(hr[i] * r0 * hchn[i]);
    dfrag2[frag_off(j, a.H + i, 2 * a.H)] = bfloat(float(er[i]) * r1 * hcen[i]);
  }
}

// Multi-lane AttentiveCorrection attn_in: qa -> rms -> qa_frag[m]; kva -> rms(512)+rope(64) -> ac_blk[m * blk_stride + slot]
struct AcInArgs { uint M, Nin, kvoff, slot, blk_stride; float eps; };
kernel void h4_ac_in_lanes(device const float* Y [[buffer(0)]], device const float* qa_w [[buffer(1)]],
                           device const float* kva_w [[buffer(2)]], device const float* rope [[buffer(3)]],
                           device bfloat* qa_frag [[buffer(4)]], device bfloat* ac_blk [[buffer(5)]],
                           constant AcInArgs& a [[buffer(6)]], uint m [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]], ushort ntg [[threads_per_threadgroup]]) {
  threadgroup float sh[2][32], kr[64], lv[576];
  device const float* yr = Y + size_t(m) * a.Nin;
  device const float* kv = yr + a.kvoff;
  float s0 = 0.0f, s1 = 0.0f;
  for (uint i = tid; i < 1024; i += ntg) s0 = fma(yr[i], yr[i], s0);
  for (uint i = tid; i < 512; i += ntg) s1 = fma(kv[i], kv[i], s1);
  const ushort sgi = tid / 32, ns = (ntg + 31) / 32;
  const float t0 = simd_sum(s0), t1 = simd_sum(s1);
  if ((tid & 31) == 0) { sh[0][sgi] = t0; sh[1][sgi] = t1; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot0 = 0.0f, tot1 = 0.0f;
  for (ushort k = 0; k < ns; k++) { tot0 += sh[0][k]; tot1 += sh[1][k]; }
  const float r0 = rsqrt(tot0 / 1024.0f + a.eps), r1 = rsqrt(tot1 / 512.0f + a.eps);
  for (uint i = tid; i < 1024; i += ntg) qa_frag[frag_off(m, i, 1024)] = bfloat(yr[i] * r0 * qa_w[i]);
  for (uint i = tid; i < 512; i += ntg) lv[i] = kv[i] * r1 * kva_w[i];
  device const float* rp = rope + size_t(m) * 64;
  if (tid < 32) {
    float x0 = kv[512 + 2 * tid], x1 = kv[512 + 2 * tid + 1];
    rope_pair(x0, x1, rp[tid], rp[32 + tid]);
    kr[2 * tid] = x0; kr[2 * tid + 1] = x1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 64) lv[512 + tid] = kr[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device bfloat* lr = ac_blk + (size_t(m) * a.blk_stride + a.slot) * 576;
  for (uint i = tid; i < 576; i += ntg) lr[i] = bfloat(lv[lat_logic(i)]);
}

// Multi-lane context-only selection for AttentiveCorrection (gated by dgate[s2] and s2 < max_d[m])
struct AcSelLaneArgs { uint M, selmax_t, selmax_d, s2, nh; };
kernel void h4_ac_sel_lanes(device const DselLaneRow* rows [[buffer(0)]], device uint* dsel [[buffer(1)]],
                            device uint* dnsel [[buffer(2)]], device const uint* gate [[buffer(3)]],
                            device const uint* max_d [[buffer(4)]], device uint* nh_out [[buffer(5)]],
                            constant AcSelLaneArgs& a [[buffer(6)]], uint2 t [[thread_position_in_grid]]) {
  const uint i = t.x, m = t.y;
  if (m >= a.M) return;
  const uint on = (gate[0] != 0 && a.s2 < max_d[m]) ? 1u : 0u;
  if (m == 0 && i == 0) nh_out[0] = gate[0] != 0 ? a.nh : 0u;
  const DselLaneRow r = rows[m];
  const uint nh = on ? r.tnsel[r.src] : 0u;
  if (i == 0) dnsel[m] = nh;
  if (i < nh) dsel[size_t(m) * a.selmax_d + i] = r.tsel[size_t(r.src) * a.selmax_t + i];
}

// Per-lane SwiGLU + AttentiveCorrection residual add -> frag (for lm_head_w4)
kernel void h4_draft_corr2(device const float* dh [[buffer(0)]], device const float* y1 [[buffer(1)]],
                           device const float* y2 [[buffer(2)]], device const uint* row0 [[buffer(3)]],
                           device const uint* max_d [[buffer(4)]], device const uint* gate [[buffer(5)]],
                           device bfloat* frag [[buffer(6)]], constant DraftCorrArgs& a [[buffer(7)]],
                           uint2 t [[thread_position_in_grid]]) {
  const uint c = t.x, j = t.y;
  if (c >= a.H || j >= a.n || gate[0] == 0 || a.s2 >= max_d[j]) return;
  const float v = dh[size_t(row0[j] + a.s2 + 1) * a.H + c] + y1[size_t(j) * a.H + c] + y2[size_t(j) * a.H + c];
  frag[frag_off(j, c, a.H)] = bfloat(v);
}

// KV pager: mark the latent pages a sparse layer's selection reads, one bit per (slot, page), so the host
// resolves each page once instead of walking rows x selmax entries. Bits are set only if clear (fewer
// atomics where prefill rows pick the same pages); the host clears the words it reads.
struct PgMarkArgs { uint M, selmax, shift, words, lanes, slot; };
kernel void h4_pg_mark(device const uint* sel [[buffer(0)]], device const uint* nsel [[buffer(1)]],
                       device atomic_uint* bits [[buffer(2)]], constant PgMarkArgs& a [[buffer(3)]],
                       device const uint* row_lane [[buffer(4)]], uint2 t [[thread_position_in_grid]]) {
  const uint j = t.x, m = t.y;
  if (m >= a.M || j >= nsel[m]) return;
  const uint p = sel[size_t(m) * a.selmax + j] >> a.shift;
  const uint lane = a.lanes ? row_lane[m] : a.slot;
  device atomic_uint* w = bits + size_t(lane) * a.words + (p >> 5);
  const uint bit = 1u << (p & 31u);
  if ((atomic_load_explicit(w, memory_order_relaxed) & bit) == 0u) atomic_fetch_or_explicit(w, bit, memory_order_relaxed);
}

// Hy4.1 DFly2.1. One projected anchor/target pair serves up to three
// positions, each with its own learned per-channel gate.
kernel void h4_draft_fuse012(device float* dx [[buffer(0)]], device const float* proj [[buffer(1)]],
                             device const float* g0 [[buffer(2)]], device const uint* row0 [[buffer(3)]],
                             constant DraftAddArgs& a [[buffer(4)]], device const float* g1 [[buffer(5)]],
                             device const float* g2 [[buffer(6)]], device const uint* md [[buffer(7)]],
                             uint2 t [[thread_position_in_grid]]) {
  uint c = t.x, j = t.y;
  if (c >= a.H || j >= a.n || !md[j]) return;
  uint off = row0[j] * a.H + c;
  float v = proj[j * a.H + c];
  dx[off] += g0[c] * v;
  if (md[j] > 1) dx[off + a.H] += g1[c] * v;
  if (md[j] > 2) dx[off + a.H * 2] += g2[c] * v;
}

// The autoregressive part of the draft is rank 128. The full W8 language
// head has already been evaluated for the entire block.
struct StopArgs { uint stride; float cut; };
kernel void h4_lc_scale(device const float* low [[buffer(0)]], device const float* scale [[buffer(1)]],
                        device bfloat* frag [[buffer(2)]], device const uint* md [[buffer(3)]],
                        device const uint* gate [[buffer(4)]], constant uint& s [[buffer(5)]],
                        device const float* hidden [[buffer(6)]], device const uint* row0 [[buffer(7)]],
                        device const float* weights [[buffer(8)]], device const float* bias [[buffer(9)]],
                        device float* confidence [[buffer(10)]],
#ifdef H4_CUT_HEAD
                        device uint* next_gate [[buffer(11)]], constant StopArgs& a [[buffer(12)]],
#endif
                        uint2 t [[thread_position_in_grid]]) {
  uint k = t.x, j = t.y;
  if (!gate[0] || s >= md[j]) {
#ifdef H4_CUT_HEAD
    if (!k) next_gate[0] = 0;
#endif
    return;
  }
  float l = low[j * 128 + k] * scale[s];
  frag[frag_off(j, k, 128)] = bfloat(l);
  // Fuse the checkpoint's per-slot acceptance estimate with the rank-128
  // pack. Only proposal length uses this signal, never target acceptance.
  threadgroup float partial[4];
  const device float* h = hidden + (row0[j] + s) * 3072;
  float dot = l * weights[3072 + k];
  for (uint c = k; c < 3072; c += 128) dot = fma(h[c], weights[c], dot);
  float r = simd_sum(dot);
  if ((k & 31) == 0) partial[k >> 5] = r;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!k) {
    const float pr = 1.0f / (1.0f + exp(-(bias[0] + partial[0] + partial[1] + partial[2] + partial[3])));
#ifdef H4_CUT_HEAD
    float c = 1.0f;
    for (uint i = 0; i < s; ++i) c *= confidence[i*a.stride];
    confidence[s*a.stride] = pr;
    next_gate[0] = c * pr >= a.cut;
#else
    confidence[j] = pr;
#endif
  }
}

kernel void h4_lc_add(device float* correction [[buffer(0)]], device const float* base [[buffer(1)]],
                      device const uint* row0 [[buffer(2)]], device const uint* md [[buffer(3)]],
                      device const uint* gate [[buffer(4)]], constant DraftCorrArgs& a [[buffer(5)]],
                      uint2 t [[thread_position_in_grid]]) {
  uint i = t.x, j = t.y;
  if (gate[0] && a.s2 < md[j])
    correction[j * a.H + i] += base[(row0[j] + a.s2) * a.H + i];
}

// Confidence-gated DFly2.1 only. The target still samples and verifies
// every proposed token. Distribute the unfiltered Gumbel-max over the GPU
// while combining the W8 base logits and the rank-128 correction.
struct LcPart { float score; uint id; };
struct LcPickArgs { uint parts, step; };
inline LcPart lc_reduce(float v, uint i, threadgroup LcPart* tmp, ushort tid, ushort ntg) {
  const ushort lane = tid & 31u, sg = tid >> 5;
  float hi = simd_max(v);
  uint id = simd_min(v == hi ? i : 0xffffffffu);
  if (!lane) tmp[sg] = LcPart{hi, id};
  threadgroup_barrier(mem_flags::mem_threadgroup);
  LcPart z = lane < ntg / 32 ? tmp[lane] : LcPart{-INFINITY, 0xffffffffu};
  hi = simd_max(z.score);
  id = simd_min(z.score == hi ? z.id : 0xffffffffu);
  return LcPart{hi, id};
}
kernel void h4_lc_parts(device const float* corr [[buffer(0)]], device const float* base [[buffer(1)]],
                        device const uint* row0 [[buffer(2)]], device const uint* md [[buffer(3)]],
                        device const uint* gate [[buffer(4)]], constant LcPickArgs& a [[buffer(5)]],
                        device const SampRow* sr [[buffer(6)]], device LcPart* parts [[buffer(7)]],
                        uint2 grp [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                        ushort2 shape [[threads_per_threadgroup]]) {
  const ushort ntg = shape.x;
  if (!gate[0] || a.step >= md[grp.y]) return;
  threadgroup LcPart tmp[32];
  const SampRow s = sr[grp.y];
  const uint n = s.N;
  const uint off = (row0[grp.y] + a.step) * n;
  const bool sample = s.inv_t > 0;
  float v = -INFINITY;
  uint id = 0xffffffffu;
  for (uint i = grp.x * ntg + tid; i < n; i += a.parts * ntg) {
    const float value = corr[grp.y * n + i] + base[off + i];
    const float l = sample ? value * s.inv_t : value;
    const float z = sample ? l + gumbel(s.s0, s.s1, s.pos, i) : l;
    if (isfinite(l) && z > v) { id = i; v = z; }
  }
  LcPart r = lc_reduce(v, id, tmp, tid, ntg);
  if (!tid) parts[grp.y * a.parts + grp.x] = r;
}
kernel void h4_lc_winner(device const LcPart* parts [[buffer(0)]], device uint* out [[buffer(1)]],
                         device const uint* gate [[buffer(2)]], device const uint* md [[buffer(3)]],
                         constant LcPickArgs& a [[buffer(4)]],
                         uint j [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                         ushort ntg [[threads_per_threadgroup]]) {
  if (!gate[0] || a.step >= md[j]) return;
  threadgroup LcPart tmp[32];
  LcPart x = tid < a.parts ? parts[j * a.parts + tid] : LcPart{-INFINITY, 0xffffffffu};
  LcPart r = lc_reduce(x.score, x.id, tmp, tid, ntg);
  if (!tid) out[j] = isfinite(r.score) ? r.id : 0u;
}
