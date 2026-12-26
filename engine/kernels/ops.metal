// Row ops for the Qwen engine (qwen4_exp / qwen4_moe / qwen4). Every kernel processes rows independently (or, for the
// GatedDeltaNet recurrence, strictly in row order), with a fixed threadgroup shape and a
// fixed reduction order, so a row's bits never depend on how many rows share the step.
//
// Matmul inputs are written straight into the register-direct left-operand layout
// ("frag"): for row m and column k of a K-wide input, element offset
//   ((m / 16) * (K / 32) + k / 32) * 512 + lane * 16 + elem
// with lane/elem from frag_lane_elem below. All other activations are f32.
#include <metal_stdlib>
using namespace metal;
#ifndef HCT
#define HCT 256
#endif

constant float EPS = 1e-6f;

#include "common.metal"
#include "sampling.metal"
static inline float softplus(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }

static inline float tg_max(float v, threadgroup float* tmp, ushort sg, ushort lane, ushort nsg) {
  v = simd_max(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) tmp[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = tmp[0];
  for (ushort i = 1; i < nsg; i++) s = max(s, tmp[i]);
  return s;
}

// Sum ksplit partials [split][M][N] for (m, n) in split order.
static inline float psum(device const float* y, uint split, uint M, uint N, uint m, uint n) {
  float s = 0.0f;
  for (uint p = 0; p < split; p++) s += y[(size_t(p) * M + m) * N + n];
  return s;
}

#define TGARGS                                                                     \
  uint row [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], \
      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], \
      ushort ntid [[threads_per_threadgroup]]

// Ride-along prefetch: threadgroups with z >= 1 of a latency-bound dispatch do none of its work;
// each thread reads 16 uint4 of an upcoming op's weights (RAW) so that op finds them in cache.
struct PfArgs { uint gx, gy, tpt, n; };  // work grid x/y, threads per threadgroup, uint4 in range
#define PF_PARAMS device const uint4* RAW [[buffer(PFB)]], device uint* pfsink [[buffer(PFB + 1)]], constant PfArgs& pfa [[buffer(PFB + 2)]]
#define PF_RIDE(G3, TID)                                                                   \
  if (G3.z >= 1) {                                                                         \
    const uint pi_ = (((G3.z - 1) * pfa.gy + G3.y) * pfa.gx + G3.x) * pfa.tpt + uint(TID); \
    const uint pb_ = pi_ * 16;                                                             \
    if (pb_ < pfa.n) {                                                                     \
      uint4 ps_ = uint4(0);                                                                \
      for (uint pj_ = 0; pj_ < 16; pj_++) ps_ += RAW[pb_ + pj_];                           \
      if (ps_.x == 0xFFFFFFFFu && ps_.y == 0x9E3779B9u) pfsink[0] = ps_.z;                 \
    }                                                                                      \
    return;                                                                                \
  }
#define PFB 20

struct HcArgs {
  uint M, H, HC;
  uint inject;          // 0 none; 1 o rows [M][H]; 2 MoE decode combine; 3 MoE prefill tile combine
  uint Nd, R, topk;     // previous hc down output [M][Nd]: inject weights at [R, R + HC)
};

// h += o (x) inj (optional); hn = groupnorm(h) * (1 + w); writes hn (f32) and its frag (bf16).
// One threadgroup (256 threads) per (row, stream): the norm groups are the streams. The
// inject weights 2 sigmoid(y / HC) and the MoE combine are computed here, with the same
// arithmetic the standalone hc_mid / moe_combine kernels used.
kernel void hc_pre(device float* h [[buffer(0)]], device const float* o [[buffer(1)]],
                   device const float* ydn [[buffer(2)]], device const float* w [[buffer(3)]],
                   device float* hn [[buffer(4)]], device act_t* hnf [[buffer(5)]],
                   constant HcArgs& a [[buffer(6)]],
                   device const float* yd [[buffer(7)]], device const float* ysh [[buffer(8)]],
                   device const uint* topi [[buffer(9)]], device const float* topw [[buffer(10)]],
                   device const uint* slot_of [[buffer(11)]], device const float* sgate [[buffer(12)]],
                   uint3 g3 [[threadgroup_position_in_grid]],
                   ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort lane [[thread_index_in_simdgroup]], PF_PARAMS) {
  threadgroup float tmp[32];
  threadgroup uint sl[16];
  threadgroup float wt[16];
  PF_RIDE(g3, tid)
  const uint2 g = g3.xy;
#ifdef HC_WIDTH
  constexpr uint width = HC_WIDTH;
#else
  const uint width = a.H;
#endif
#ifdef HC_EXPERTS
  constexpr uint experts = HC_EXPERTS;
#else
  const uint experts = a.topk;
#endif
#ifdef HC_RESIDUAL
  // The post-attention residual never needs the expert sort or its barrier.
  constexpr uint inject = 1;
#else
  const uint inject = a.inject;
#endif
  const uint row = g.x, s = g.y, W = width * a.HC;
  device float* hr = h + size_t(row) * W + s * width;
  const float iv = inject ? 2.0f * sigm(ydn[size_t(row) * a.Nd + a.R + s] / float(a.HC)) : 0.0f;
  float sgt = 0.0f;
  if (inject >= 2) {
#ifdef HC_SORT1
    if (tid == 0) {
      uint id[16];
      for (uint k = 0; k < experts; k++) { id[k] = topi[row * experts + k]; sl[k] = slot_of[row * experts + k]; wt[k] = topw[row * experts + k]; }
      for (uint i = 1; i < experts; i++)  // insertion sort by expert id (ids are distinct)
        for (uint j = i; j > 0 && id[j] < id[j - 1]; j--) {
          uint t = id[j]; id[j] = id[j - 1]; id[j - 1] = t;
          t = sl[j]; sl[j] = sl[j - 1]; sl[j - 1] = t;
          float f = wt[j]; wt[j] = wt[j - 1]; wt[j - 1] = f;
        }
    }
#else
    // ascending by expert id (ids are distinct): each of the first topk threads writes its entry at its rank, the
    // order the single-thread insertion sort (HC_SORT1, DANKATTN_HC_SORT1=1) produces, without its serial chain
    if (tid < experts) {
      const uint id = topi[row * experts + tid];
      uint rank = 0;
      for (uint q = 0; q < experts; q++) rank += topi[row * experts + q] < id ? 1u : 0u;
      sl[rank] = slot_of[row * experts + tid];
      wt[rank] = topw[row * experts + tid];
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sgt = sgate[row];
  }
  const ushort NT = HCT;  // threads per (row, stream)
#ifndef HC_HMAX
#define HC_HMAX 2560  // largest H this pipeline serves; the host defines it only when H > 2560
#endif
  float v[(HC_HMAX + HCT - 1) / HCT];
  float ss = 0.0f;
#ifdef HC_DEC_PAIR
  // H == 2 * NT. Keep the two strided columns per thread (same RMS tree),
  // sharing the expert index and weight across independent accumulators.
  float2 pair = float2(hr[tid], hr[tid + NT]);
  if (inject) {
    const size_t base = size_t(row) * width + tid;
    float2 oc = float2(0.0f);
    if (inject == 1) {
      oc = float2(o[base], o[base + NT]);
    } else {
      for (uint q = 0; q < experts; q++) {
        const size_t idx = inject == 2 ? size_t(sl[q]) * a.M + row : size_t(sl[q]);
        const size_t off = idx * width + tid;
        oc += float2(yd[off], yd[off + NT]) * wt[q];
      }
      oc += sgt * float2(ysh[base], ysh[base + NT]);
    }
    pair = fma(oc, float2(iv), pair);
    hr[tid] = pair.x;
    hr[tid + NT] = pair.y;
  }
  v[0] = pair.x;
  v[1] = pair.y;
  ss = fma(pair.x, pair.x, ss);
  ss = fma(pair.y, pair.y, ss);
  // tmp is private to this reduction, so tg_sum's initial reuse fence is redundant.
  const float partial = simd_sum(ss);
  if (lane == 0) tmp[sg] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (ushort i = 0; i < NT / 32; i++) total += tmp[i];
  const float inv = rsqrt(total / float(width) + EPS);
#else
  for (uint j = 0; j < (width + NT - 1) / NT; j++) {
    const uint c = tid + NT * j;
    if (c >= width) break;
    float x = hr[c];
    if (inject) {
      float oc;
      if (inject == 1) {
        oc = o[size_t(row) * width + c];
      } else if (inject == 2) {
        oc = 0.0f;
        for (uint q = 0; q < experts; q++) oc += yd[(size_t(sl[q]) * a.M + row) * width + c] * wt[q];
        oc += sgt * ysh[size_t(row) * width + c];
      } else {
        oc = 0.0f;
        for (uint q = 0; q < experts; q++) oc += yd[size_t(sl[q]) * width + c] * wt[q];
        oc += sgt * ysh[size_t(row) * width + c];
      }
      x = fma(oc, iv, x);
      hr[c] = x;
    }
    v[j] = x;
    ss = fma(x, x, ss);
  }
  const float inv = rsqrt(tg_sum(ss, tmp, sg, lane, NT / 32) / float(width) + EPS);
#endif
  for (uint j = 0; j < (width + NT - 1) / NT; j++) {
    const uint c = tid + NT * j, e = s * width + c;
    if (c >= width) break;
    const float y = v[j] * inv * (1.0f + w[e]);
    hn[size_t(row) * W + e] = y;
    hnf[frag_off(row, e, W)] = act_t(y);
  }
}

// Prefill hc_pre (M > MAXM, HCT=256): one TG per row across all HC streams.
// Computes the pending output (o or MoE tile combine) ONCE per (row, c) into oc[],
// eliminating moe_combine_tiles and the 4x redundant yd/ysh reads across streams.
kernel void hc_pre_pf(device float* h [[buffer(0)]], device const float* o [[buffer(1)]],
                      device const float* ydn [[buffer(2)]], device const float* w [[buffer(3)]],
                      device float* hn [[buffer(4)]], device act_t* hnf [[buffer(5)]],
                      constant HcArgs& a [[buffer(6)]],
                      device const float* yd [[buffer(7)]], device const float* ysh [[buffer(8)]],
                      device const uint* topi [[buffer(9)]], device const float* topw [[buffer(10)]],
                      device const uint* slot_of [[buffer(11)]], device const float* sgate [[buffer(12)]],
                      uint3 g3 [[threadgroup_position_in_grid]],
                      ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float tmp[32];
  threadgroup uint sl[16];
  threadgroup float wt[16];
  const uint row = g3.x, W = a.H * a.HC;
  constexpr ushort NT = HCT;
  constexpr uint JMAX = (HC_HMAX + HCT - 1) / HCT;
  const uint nj = (a.H + NT - 1) / NT;
  float oc[JMAX];
  if (a.inject) {
    float sgt = 0.0f;
    if (a.inject >= 2) {
      if (tid < a.topk) {
        const uint id = topi[row * a.topk + tid];
        uint rank = 0;
        for (uint q = 0; q < a.topk; q++) rank += topi[row * a.topk + q] < id ? 1u : 0u;
        sl[rank] = slot_of[row * a.topk + tid];
        wt[rank] = topw[row * a.topk + tid];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      sgt = sgate[row];
    }
    for (uint j = 0; j < nj; j++) {
      const uint c = tid + NT * j;
      if (c >= a.H) break;
      if (a.inject == 1) {
        oc[j] = o[size_t(row) * a.H + c];
      } else if (a.inject == 2) {
        float acc = 0.0f;
        for (uint q = 0; q < a.topk; q++) acc += yd[(size_t(sl[q]) * a.M + row) * a.H + c] * wt[q];
        oc[j] = acc + sgt * ysh[size_t(row) * a.H + c];
      } else if (a.inject == 4) {
        float acc = 0.0f;
        device const bfloat* yd16 = (device const bfloat*)yd;
        for (uint q = 0; q < a.topk; q++) acc += float(yd16[size_t(sl[q]) * a.H + c]) * wt[q];
        oc[j] = acc + sgt * ysh[size_t(row) * a.H + c];
      } else {
        float acc = 0.0f;
        for (uint q = 0; q < a.topk; q++) acc += yd[size_t(sl[q]) * a.H + c] * wt[q];
        oc[j] = acc + sgt * ysh[size_t(row) * a.H + c];
      }
    }
  }
  for (uint s = 0; s < a.HC; s++) {
    device float* hr = h + size_t(row) * W + s * a.H;
    const float iv = a.inject ? 2.0f * sigm(ydn[size_t(row) * a.Nd + a.R + s] / float(a.HC)) : 0.0f;
    float v[JMAX];
    float ss = 0.0f;
    for (uint j = 0; j < nj; j++) {
      const uint c = tid + NT * j;
      if (c >= a.H) break;
      float x = hr[c];
      if (a.inject) {
        x = fma(oc[j], iv, x);
        hr[c] = x;
      }
      v[j] = x;
      ss = fma(x, x, ss);
    }
    const float inv = rsqrt(tg_sum(ss, tmp, sg, lane, NT / 32) / float(a.H) + EPS);
    for (uint j = 0; j < nj; j++) {
      const uint c = tid + NT * j, e = s * a.H + c;
      if (c >= a.H) break;
      const float y = v[j] * inv * (1.0f + w[e]);
      hn[size_t(row) * W + e] = y;
      hnf[frag_off(row, e, W)] = act_t(y);
    }
  }
}

// Fused prefill hc_pre_pf + GS=128 int8 frag quantization (writes hn + x_i8 + x_sc directly,
// skipping the 67 MB hnf DRAM write and the standalone frag_q8 dispatch for mm.dn).
// Requires (a.H % 128 == 0) && a.H <= HC_HMAX && HCT == 256 (8 simdgroups x 32 lanes x float4 = 1024 floats/iter).
kernel void hc_pre_pf_q8(device float* h [[buffer(0)]], device const float* o [[buffer(1)]],
                         device const float* ydn [[buffer(2)]], device const float* w [[buffer(3)]],
                         device float* hn [[buffer(4)]], device uint* x_i8 [[buffer(5)]],
                         constant HcArgs& a [[buffer(6)]],
                         device const float* yd [[buffer(7)]], device const float* ysh [[buffer(8)]],
                         device const uint* topi [[buffer(9)]], device const float* topw [[buffer(10)]],
                         device const uint* slot_of [[buffer(11)]], device const float* sgate [[buffer(12)]],
                         device float* x_sc [[buffer(13)]],
                         uint3 g3 [[threadgroup_position_in_grid]],
                         ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float tmp[32];
  threadgroup uint sl[16];
  threadgroup float wt[16];
  const uint row = g3.x, W = a.H * a.HC, G = W >> 7;
  constexpr uint JMAX4 = (HC_HMAX / 4u + 255u) / 256u;
  const uint H4 = a.H >> 2;
  float4 oc4[JMAX4];
  if (a.inject) {
    float sgt = 0.0f;
    if (a.inject >= 2) {
      if (tid < a.topk) {
        const uint id = topi[row * a.topk + tid];
        uint rank = 0;
        for (uint q = 0; q < a.topk; q++) rank += topi[row * a.topk + q] < id ? 1u : 0u;
        sl[rank] = slot_of[row * a.topk + tid];
        wt[rank] = topw[row * a.topk + tid];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      sgt = sgate[row];
    }
#pragma clang loop unroll(full)
    for (uint j = 0; j < JMAX4; j++) {
      const uint c4 = (j * 8u + sg) * 32u + lane;
      if (c4 < H4) {
        const uint c = c4 << 2;
        if (a.inject == 1) {
          oc4[j] = *(device const float4*)(o + size_t(row) * a.H + c);
        } else if (a.inject == 2) {
          float4 acc = float4(0.0f);
          for (uint q = 0; q < a.topk; q++)
            acc += *(device const float4*)(yd + (size_t(sl[q]) * a.M + row) * a.H + c) * wt[q];
          oc4[j] = acc + sgt * *(device const float4*)(ysh + size_t(row) * a.H + c);
        } else if (a.inject == 4) {
          float4 acc = float4(0.0f);
          device const bfloat* yd16 = (device const bfloat*)yd;
          for (uint q = 0; q < a.topk; q++)
            acc += float4(*(device const bfloat4*)(yd16 + size_t(sl[q]) * a.H + c)) * wt[q];
          oc4[j] = acc + sgt * *(device const float4*)(ysh + size_t(row) * a.H + c);
        } else {
          float4 acc = float4(0.0f);
          for (uint q = 0; q < a.topk; q++)
            acc += *(device const float4*)(yd + size_t(sl[q]) * a.H + c) * wt[q];
          oc4[j] = acc + sgt * *(device const float4*)(ysh + size_t(row) * a.H + c);
        }
      }
    }
  }
  const uint G_stream = a.H >> 7;
  for (uint s = 0; s < a.HC; s++) {
    device float* hr = h + size_t(row) * W + s * a.H;
    const float iv = a.inject ? 2.0f * sigm(ydn[size_t(row) * a.Nd + a.R + s] / float(a.HC)) : 0.0f;
    float4 v4[JMAX4];
    float ss = 0.0f;
#pragma clang loop unroll(full)
    for (uint j = 0; j < JMAX4; j++) {
      const uint c4 = (j * 8u + sg) * 32u + lane;
      if (c4 < H4) {
        const uint c = c4 << 2;
        float4 x = *(device const float4*)(hr + c);
        if (a.inject) {
          x = fma(oc4[j], iv, x);
          *(device float4*)(hr + c) = x;
        }
        v4[j] = x;
        ss = fma(x.x, x.x, fma(x.y, x.y, fma(x.z, x.z, fma(x.w, x.w, ss))));
      }
    }
    const float inv = rsqrt(tg_sum(ss, tmp, sg, lane, 8u) / float(a.H) + EPS);
#pragma clang loop unroll(full)
    for (uint j = 0; j < JMAX4; j++) {
      const uint c4 = (j * 8u + sg) * 32u + lane;
      if (c4 < H4) {
        const uint c = c4 << 2, e = s * a.H + c;
        const float4 w4 = *(device const float4*)(w + e);
        const float4 y4 = v4[j] * inv * (float4(1.0f) + w4);
#if defined(HN_BF16) && HN_BF16 == 1
        *(device bfloat4*)((device bfloat*)hn + size_t(row) * W + e) = bfloat4(y4);
#else
        *(device float4*)(hn + size_t(row) * W + e) = y4;
#endif
        // Exact GS=128 per-simdgroup int8 quantization straight to x_i8 + x_sc
        const float4 yb = float4(bfloat4(bfloat(y4.x), bfloat(y4.y), bfloat(y4.z), bfloat(y4.w)));
        const float lm = max(max(fabs(yb.x), fabs(yb.y)), max(fabs(yb.z), fabs(yb.w)));
        const float amax = simd_max(lm);
        const float qinv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        if (lane == 0u) x_sc[size_t(row) * G + s * G_stream + j * 8u + sg] = amax * (1.0f / 127.0f);
        const char4 c4q = char4(
            int8_t(clamp(rint(yb.x * qinv), -127.0f, 127.0f)),
            int8_t(clamp(rint(yb.y * qinv), -127.0f, 127.0f)),
            int8_t(clamp(rint(yb.z * qinv), -127.0f, 127.0f)),
            int8_t(clamp(rint(yb.w * qinv), -127.0f, 127.0f)));
        x_i8[frag_off(row, e, W) >> 2] = as_type<uint>(c4q);
      }
    }
  }
}

struct MidArgs {
  uint M, split, N;  // y partials [split][M][N]
  uint R, HC;        // low rank, streams; y[0:R] down, y[R:R+HC] inject
  uint combine;
};

// d = silu(down / HC) -> frag (K = R); inj = 2 sigmoid(inject / HC). One thread per output.
kernel void hc_mid(device const float* y [[buffer(0)]], device act_t* df [[buffer(1)]],
                   device float* inj [[buffer(2)]], constant MidArgs& a [[buffer(3)]],
                   uint2 g [[thread_position_in_grid]]) {
  const uint row = g.y, j = g.x;
  if (j < a.R) df[frag_off(row, j, a.R)] = act_t(silu(y[size_t(row) * a.N + j] / float(a.HC)));
  else if (a.combine && j < a.R + a.HC) inj[row * a.HC + (j - a.R)] = 2.0f * sigm(y[size_t(row) * a.N + j] / float(a.HC));
}

struct MixArgs {
  uint M, split, H, HC;  // mw partials [split][M][H*HC]
};

// x = mean_s(sigmoid(mw_s) * hn_s) -> f32 and frag (K = H). One thread per output.
kernel void hc_mix(device const float* mw [[buffer(0)]], device const float* hn [[buffer(1)]],
                   device float* x [[buffer(2)]], device act_t* xf [[buffer(3)]],
                   constant MixArgs& a [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
  const uint row = g.y, c = g.x, W = a.H * a.HC;
  if (c >= a.H) return;
  float s = 0.0f;
  for (uint t = 0; t < a.HC; t++) s += sigm(mw[size_t(row) * W + t * a.H + c]) * hn[size_t(row) * W + t * a.H + c];
  s = s / float(a.HC);
  x[size_t(row) * a.H + c] = s;
  xf[frag_off(row, c, a.H)] = act_t(s);
}

// ------------------------------------------------------------------ GatedDeltaNet
// Output gate of the gated RMSNorm: transformers' output_gate_type (else hidden_act).
// Flash-Next sets sigmoid; Qwen4 configs may say silu. The host compiles the GDN pipelines
// with GDN_GATE_SILU for silu models only, so sigmoid models build the same library as before.
#ifdef GDN_GATE_SILU
static inline float gdn_gate(float z) { return z * sigm(z); }
#else
static inline float gdn_gate(float z) { return sigm(z); }
#endif

struct GdnArgs {
  uint M, split, N;          // proj partials [split][M][N]: q | k | v | z | b | a
  uint nk, nv, dk, dv;       // 16, 48, 128, 128
  uint conv_par;             // which conv history buffer to read (writes the other)
  uint mode;                 // 0 update (outputs + state), 1 verify (outputs only), 2 commit (state only)
  uint row0;                 // lanes: row of the output frag that this dispatch's row 0 is (inputs: buffer offset)
};

// One state column of the delta rule for one row. Columns are independent; a simdgroup
// holds a column with lane l owning dk rows [4l, 4l+4) (dk == 128), so both reductions are
// one simd_sum. gdn_step and gdn_scan both go through here, so their bits match.
#ifndef GDN_NC
#define GDN_NC 4
#endif
static inline float gdn_col(thread float* st, float4 k4, float4 q4, float v, float beta, float decay) {
  float kv = 0.0f;
  for (int j = 0; j < 4; j++) {
    st[j] *= decay;
    kv = fma(st[j], k4[j], kv);
  }
  const float delta = (v - simd_sum(kv)) * beta;
  float ov = 0.0f;
  for (int j = 0; j < 4; j++) {
    st[j] = fma(k4[j], delta, st[j]);
    ov = fma(st[j], q4[j], ov);
  }
  return simd_sum(ov);
}

// One threadgroup (1024 threads) per value head. Simdgroup sg owns state columns
// [4 sg, 4 sg + 4) (gdn_col layout). Rows are processed strictly in order.
template<uint Rows>
static inline void gdn_head(device const float* y, device float* convh, device const float* convw, device float* S,
                            device const float* A_log, device const float* dt_bias, device const float* nw,
                            device act_t* of, constant GdnArgs& a, uint M, uint conv_par, uint row0, uint hv,
                            threadgroup float* qs, threadgroup float* ks, threadgroup float* vs, threadgroup float* zs,
                            threadgroup float* os, threadgroup float* tmp, threadgroup float* sc,
                            ushort t, ushort sg, ushort lane) {
  const uint C = 2 * a.nk * a.dk + a.nv * a.dv;
  const uint hk = hv / (a.nv / a.nk);
  // channels this head needs: q[hk], k[hk], v[hv]
  const uint chq = hk * a.dk, chk = a.nk * a.dk + hk * a.dk, chv = 2 * a.nk * a.dk + hv * a.dv;
  device const float* hin = convh + conv_par * 3 * C;
  device float* hout = convh + (1 - conv_par) * 3 * C;
  float st[4][4];
  device float* Sh = S + size_t(hv) * a.dk * a.dv;
  for (int cc = 0; cc < 4; cc++) {
    const float4 v = *(device const float4*)(Sh + (sg * 4 + cc) * a.dk + 4 * lane);
    for (int j = 0; j < 4; j++) st[cc][j] = v[j];
  }
  const float Aexp = exp(A_log[hv]);
  // Hoist conv weights and 3-element causal conv history into registers across all M rows
  uint conv_which = 0u, conv_cc = 0u, conv_ch = 0u;
  float4 cw = float4(0.0f);
  float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
  if (t < 384) {
    conv_which = t / 128;
    conv_cc = t & 127;
    conv_ch = conv_which == 0 ? chq + conv_cc : conv_which == 1 ? chk + conv_cc : chv + conv_cc;
    cw = *(device const float4*)(convw + conv_ch * 4);
    w0 = hin[0 * C + conv_ch];
    w1 = hin[1 * C + conv_ch];
    w2 = hin[2 * C + conv_ch];
  }

  // Rows=4 is a verify-only pipeline. Stage independent inputs together,
  // keep the register recurrence serial, then normalize all outputs in parallel.
  for (uint base = 0; base < M; base += Rows) {
    const uint count = Rows == 1 ? 1u : min(Rows, M - base);
    for (uint jr = 0; jr < count; ++jr) {
      const uint r = base + jr;
      // causal conv (kernel 4) via register sliding window + fused l2norm simd_sum for q (sg 0..3) and k (sg 4..7)
      if (t < 384) {
        const float w3 = (a.split == 1u) ? y[size_t(r) * a.N + conv_ch] : psum(y, a.split, M, a.N, r, conv_ch);
        float acc = fma(cw.x, w0, 0.0f);
        acc = fma(cw.y, w1, acc);
        acc = fma(cw.z, w2, acc);
        acc = fma(cw.w, w3, acc);
        w0 = w1; w1 = w2; w2 = w3;
        acc = silu(acc);
        if (conv_which == 0) {
          qs[jr * 128 + conv_cc] = acc;
          const float qq = simd_sum(acc * acc);
          if (lane == 0) tmp[jr * 8 + sg] = qq;          // tmp[0..3] = q^2 sums
        } else if (conv_which == 1) {
          ks[jr * 128 + conv_cc] = acc;
          const float kk2 = simd_sum(acc * acc);
          if (lane == 0) tmp[jr * 8 + sg] = kk2;         // tmp[4..7] = k^2 sums
        } else {
          vs[jr * 128 + conv_cc] = acc;
        }
      } else if (t < 512) {
        const uint zc = t - 384;
        zs[jr * 128 + zc] = (a.split == 1u) ? y[size_t(r) * a.N + C + hv * a.dv + zc] : psum(y, a.split, M, a.N, r, C + hv * a.dv + zc);
      }
      if (t == 512) {
        const float bb = (a.split == 1u) ? y[size_t(r) * a.N + C + a.nv * a.dv + hv] : psum(y, a.split, M, a.N, r, C + a.nv * a.dv + hv);
        const float aa = (a.split == 1u) ? y[size_t(r) * a.N + C + a.nv * a.dv + a.nv + hv] : psum(y, a.split, M, a.N, r, C + a.nv * a.dv + a.nv + hv);
        sc[jr * 2] = sigm(bb);                                  // beta
        sc[jr * 2 + 1] = exp(-Aexp * softplus(aa + dt_bias[hv]));   // decay
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint jr = 0; jr < count; ++jr) {
      threadgroup float* sums = tmp + jr * 8;
      float nq = ((sums[0] + sums[1]) + sums[2]) + sums[3];
      float nk2 = ((sums[4] + sums[5]) + sums[6]) + sums[7];
      const float iq = rsqrt(nq + 1e-6f) / sqrt(float(a.dk)), ik = rsqrt(nk2 + 1e-6f);
      const float beta = sc[jr * 2], decay = sc[jr * 2 + 1];
      float4 k4, q4;
      for (int j = 0; j < 4; j++) { k4[j] = ks[jr * 128 + 4 * lane + j] * ik; q4[j] = qs[jr * 128 + 4 * lane + j] * iq; }
      for (int cc = 0; cc < 4; cc++) {
        const float o = gdn_col(st[cc], k4, q4, vs[jr * 128 + sg * 4 + cc], beta, decay);
#ifdef GDN_OVERLAP
        if (a.mode != 2 && lane == cc) os[jr * 128 + sg * 4 + cc] = o;
#else
        if (lane == cc) os[jr * 128 + sg * 4 + cc] = o;
#endif
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each 128-thread set retains the original four SIMD reduction trees.
    const uint col = t & 127, row = t / 128;
    const bool active_row = row < count;
#ifdef GDN_OVERLAP
    if (a.mode == 2) continue;
#endif
    const float o = active_row ? os[t] : 0.0f;
    const float z = active_row ? zs[t] : 0.0f;
    const float o2 = simd_sum(o * o);
    // Separate from q/k sums so the next tile can start before gated
    // stores finish. Its first fence protects reuse of os and RMS sums.
    threadgroup float* rms = tmp + Rows * 8;
    if (lane == 0 && active_row) rms[sg] = o2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active_row && a.mode != 2) {
      threadgroup float* rr = rms + row * 4;
      const float tot = ((rr[0] + rr[1]) + rr[2]) + rr[3];
      float v = o * rsqrt(tot / float(a.dv) + EPS) * nw[col] * gdn_gate(z);
      of[frag_off(row0 + base + row, hv * a.dv + col, a.nv * a.dv)] = act_t(v);
    }
#ifndef GDN_OVERLAP
    if (Rows == 1 && base + 1 < M) threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
  }
  if (a.mode == 1) return;
  for (int cc = 0; cc < 4; cc++)
    *(device float4*)(Sh + (sg * 4 + cc) * a.dk + 4 * lane) = float4(st[cc][0], st[cc][1], st[cc][2], st[cc][3]);
  // new conv history directly from register sliding window (zero extra hin/y reads)
  if (t < 384 && (conv_which == 2 || hv % (a.nv / a.nk) == 0)) {
    hout[0 * C + conv_ch] = w0;
    hout[1 * C + conv_ch] = w1;
    hout[2 * C + conv_ch] = w2;
  }
}

kernel void gdn_step(device const float* y [[buffer(0)]],
                     device float* convh [[buffer(1)]],      // [2][3][C] conv input history
                     device const float* convw [[buffer(2)]],// [C][4]
                     device float* S [[buffer(3)]],          // [nv][dv][dk] (column-major per head)
                     device const float* A_log [[buffer(4)]], device const float* dt_bias [[buffer(5)]],
                     device const float* nw [[buffer(6)]],   // [dv]
                     device act_t* of [[buffer(7)]],        // frag, K = nv * dv
                     constant GdnArgs& a [[buffer(8)]],
                     uint3 g3 [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], PF_PARAMS) {
  PF_RIDE(g3, t)
#ifdef GDN_VERIFY_FAST
  constexpr uint rows = 4;
#else
  constexpr uint rows = 1;
#endif
  threadgroup float qs[128 * rows], ks[128 * rows], vs[128 * rows], zs[128 * rows], os[128 * rows];
  threadgroup float tmp[12 * rows], sc[2 * rows];
  gdn_head<rows>(y, convh, convw, S, A_log, dt_bias, nw, of, a, a.M, a.conv_par, a.row0, g3.x, qs, ks, vs, zs, os, tmp, sc, t, sg, lane);
}

// GPU-predicated commit replay (mode 2): reads M = gpu_acc[1] (a + 1) from device memory.
kernel void gdn_step_acc(device const float* y [[buffer(0)]],
                         device float* convh [[buffer(1)]],
                         device const float* convw [[buffer(2)]],
                         device float* S [[buffer(3)]],
                         device const float* A_log [[buffer(4)]], device const float* dt_bias [[buffer(5)]],
                         device const float* nw [[buffer(6)]],
                         device act_t* of [[buffer(7)]],
                         constant GdnArgs& a [[buffer(8)]],
                         device const uint* gpu_acc [[buffer(9)]],
                         uint3 g3 [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float qs[128], ks[128], vs[128], zs[128], os[128];
  threadgroup float tmp[32];
  threadgroup float sc[2];
  gdn_head<1>(y, convh, convw, S, A_log, dt_bias, nw, of, a, gpu_acc[1], a.conv_par, a.row0, g3.x, qs, ks, vs, zs, os, tmp, sc, t, sg, lane);
}

// gdn_step for every lane of a joint step in one dispatch: threadgroup (head, 0, lane). Lane k's rows
// are rows row0.. of the layer input (split 1), its state, conv history and parity from the table.
struct LaneGdn { device float* S; device float* convh; uint M, row0, conv_par, pad; };
kernel void gdn_lanes(device const float* y [[buffer(0)]], device const LaneGdn* lt [[buffer(1)]],
                      device const float* convw [[buffer(2)]],
                      device const float* A_log [[buffer(4)]], device const float* dt_bias [[buffer(5)]],
                      device const float* nw [[buffer(6)]], device act_t* of [[buffer(7)]],
                      constant GdnArgs& a [[buffer(8)]],
                      uint3 g3 [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float qs[128], ks[128], vs[128], zs[128], os[128];
  threadgroup float tmp[32];
  threadgroup float sc[2];
  const LaneGdn L = lt[g3.z];
  gdn_head<1>(y + size_t(L.row0) * a.N, L.convh, convw, L.S, A_log, dt_bias, nw, of, a, L.M, L.conv_par, L.row0, g3.x,
           qs, ks, vs, zs, os, tmp, sc, t, sg, lane);
}

// ------------------------------------------------------------------ embeddings / logits
struct EmbArgs { uint M, H, HC; };
kernel void embed(device const uint* ids [[buffer(0)]], device const bfloat* E [[buffer(1)]],
                  device float* h [[buffer(2)]], constant EmbArgs& a [[buffer(3)]], TGARGS) {
  const uint id = ids[row];
  for (uint e = tid; e < a.H * a.HC; e += ntid) h[size_t(row) * a.H * a.HC + e] = float(E[size_t(id) * a.H + e % a.H]);
}

// After embed on a step with image rows: rows flagged in vmap take the vision tower's bf16 row instead.
kernel void embed_vis(device const uint* vmap [[buffer(0)]], device const bfloat* V [[buffer(1)]],
                      device float* h [[buffer(2)]], constant EmbArgs& a [[buffer(3)]], TGARGS) {
  if (!vmap[row]) return;
  for (uint e = tid; e < a.H * a.HC; e += ntid) h[size_t(row) * a.H * a.HC + e] = float(V[size_t(row) * a.H + e % a.H]);
}

struct ArgArgs { uint M, split, N; };
static inline void finish_argmax(float best, float sec, uint bi, uint row, ushort tid, ushort sg, ushort lane,
                                 ushort ntid, threadgroup float* tv, threadgroup uint* ti, threadgroup float* ts,
                                 device uint* out, device float* outv, device float* outm) {
  for (ushort off = 16; off > 0; off >>= 1) {
    float ov = simd_shuffle_down(best, off);
    uint oi = simd_shuffle_down(bi, off);
    float os = simd_shuffle_down(sec, off);
    if (ov > best || (ov == best && oi < bi)) { sec = max(best, os); best = ov; bi = oi; }
    else sec = max(sec, ov);
  }
  if (lane == 0) { tv[sg] = best; ti[sg] = bi; ts[sg] = sec; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    best = tv[0]; bi = ti[0];
    for (ushort i = 1; i < ntid / 32; i++)
      if (tv[i] > best || (tv[i] == best && ti[i] < bi)) { best = tv[i]; bi = ti[i]; }
    if (bi == 0xFFFFFFFFu) bi = 0;  // no finite logit (all NaN / -inf): a valid token id, not the sentinel
    out[row] = bi;
    outv[row] = best;
    float s2 = -INFINITY;  // runner-up: the winner group's own second, every other group's best
    for (ushort i = 0; i < ntid / 32; i++) s2 = max(s2, ti[i] == bi ? ts[i] : tv[i]);
    outm[row] = best - s2;
  }
}

// argmax per row over partials; ties go to the lowest index.
kernel void argmax_rows(device const float* y [[buffer(0)]], device uint* out [[buffer(1)]],
                        device float* outv [[buffer(2)]], constant ArgArgs& a [[buffer(3)]], TGARGS,
                        device float* outm [[buffer(4)]]) {  // outm: best minus runner-up (draft confidence)
  threadgroup float tv[32];
  threadgroup uint ti[32];
  threadgroup float ts[32];
  float best = -INFINITY, sec = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  for (uint n = tid; n < a.N; n += ntid) {
    float v = psum(y, a.split, a.M, a.N, row, n);
    if (v > best) { sec = best; best = v; bi = n; }
    else if (v > sec) sec = v;
  }
  finish_argmax(best, sec, bi, row, tid, sg, lane, ntid, tv, ti, ts, out, outv, outm);
}

// ------------------------------------------------------------------ MoE
struct RouteArgs {
  uint M, split, N;        // fused partials [split][M][N]: router E | shared gate I | shared up I | shared_gate 1
  uint E, I, topk;
};

// Per row: softmax over E router logits (f32), top-k with ties to the lower expert id,
// renormalised; shared gate. One simdgroup per row (E <= 512: 16 logits per lane).
// Then the same threadgroup builds the expert plan (moe_plan's job), after a barrier.
kernel void moe_route(device const float* y [[buffer(0)]], device uint* topi [[buffer(1)]],
                      device float* topw [[buffer(2)]], device act_t* shf [[buffer(3)]],
                      device float* sgate [[buffer(4)]], constant RouteArgs& a [[buffer(5)]],
                      device uint* slots [[buffer(6)]], device uint* nslots [[buffer(7)]],
                      device uint* slot_of [[buffer(8)]], device uint* rmask [[buffer(9)]],
                      ushort sgi [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                      ushort tid [[thread_index_in_threadgroup]], uint3 ntid3 [[threads_per_threadgroup]],
                      uint3 g3 [[threadgroup_position_in_grid]], PF_PARAMS) {
  PF_RIDE(g3, tid)
  const ushort ntid = ushort(ntid3.x);
  threadgroup uint used[512];
  threadgroup uint pos[512];
  threadgroup uint chosen[64 * 16];  // rows <= 64, topk <= 16
  threadgroup atomic_uint um[512 * 4];
  const uint ntiles = (a.M + 15) >> 4;
  for (uint e = tid; e < a.E; e += ntid) {
    used[e] = 0;
    for (uint t = 0; t < ntiles; t++) atomic_store_explicit(&um[e * 4 + t], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // shared-expert activation: every thread of the (wider) threadgroup helps
  for (uint idx = tid; idx < a.M * a.I; idx += ntid) {
    const uint rr = idx / a.I, j = idx % a.I;
    device const float* yq = y + size_t(rr) * a.N;
    shf[frag_off(rr, j, a.I)] = act_t(silu(yq[a.E + j]) * yq[a.E + a.I + j]);
  }
  for (uint row = sgi; row < a.M; row += ntid / 32) {  // one simdgroup per row (rows past 32: again)
  device const float* yr = y + size_t(row) * a.N;
  float my_w = 0.0f;
  uint my_i = 0u;
  float tot = 0.0f;
  if (a.E <= 256) {
    float p[8];
    float mx = -INFINITY;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8; j++) {
      const uint e = lane + 32 * j;
      p[j] = e < a.E ? yr[e] : -INFINITY;
      mx = max(mx, p[j]);
    }
    mx = simd_max(mx);
    float den = 0.0f;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8; j++) {
      const uint e = lane + 32 * j;
      p[j] = e < a.E ? exp(p[j] - mx) : 0.0f;
      den += p[j];
    }
    den = simd_sum(den);
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8; j++) p[j] = (lane + 32 * j) < a.E ? p[j] / den : -1.0f;
    for (uint k = 0; k < a.topk; k++) {
      float bv = -2.0f;
      uint bi = 0xFFFFFFFFu;
#pragma clang loop unroll(full)
      for (uint j = 0; j < 8; j++)
        if (p[j] > bv) { bv = p[j]; bi = lane + 32 * j; }
      const float m = simd_max(bv);
      bi = simd_min(bv == m ? bi : 0xFFFFFFFFu);
      bv = m;
      if (lane == k) { my_w = bv; my_i = bi; }
      tot += bv;
#pragma clang loop unroll(full)
      for (uint j = 0; j < 8; j++)
        if (lane + 32 * j == bi) p[j] = -2.0f;
    }
  } else {
    float p[16];
    float mx = -INFINITY;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 16; j++) {
      const uint e = lane + 32 * j;
      p[j] = e < a.E ? yr[e] : -INFINITY;
      mx = max(mx, p[j]);
    }
    mx = simd_max(mx);
    float den = 0.0f;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 16; j++) {
      const uint e = lane + 32 * j;
      p[j] = e < a.E ? exp(p[j] - mx) : 0.0f;
      den += p[j];
    }
    den = simd_sum(den);
#pragma clang loop unroll(full)
    for (uint j = 0; j < 16; j++) p[j] = (lane + 32 * j) < a.E ? p[j] / den : -1.0f;
    for (uint k = 0; k < a.topk; k++) {
      float bv = -2.0f;
      uint bi = 0xFFFFFFFFu;
#pragma clang loop unroll(full)
      for (uint j = 0; j < 16; j++)
        if (p[j] > bv) { bv = p[j]; bi = lane + 32 * j; }
      const float m = simd_max(bv);
      bi = simd_min(bv == m ? bi : 0xFFFFFFFFu);
      bv = m;
      if (lane == k) { my_w = bv; my_i = bi; }
      tot += bv;
#pragma clang loop unroll(full)
      for (uint j = 0; j < 16; j++)
        if (lane + 32 * j == bi) p[j] = -2.0f;
    }
  }
  if (lane < a.topk) {
    topi[row * a.topk + lane] = my_i;
    topw[row * a.topk + lane] = my_w / tot;
    chosen[row * a.topk + lane] = my_i;
  }
  if (lane == 0) sgate[row] = sigm(yr[a.E + 2 * a.I]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < a.M * a.topk; i += ntid) {
    const uint r = i / a.topk;
    used[chosen[i]] = 1;
    atomic_fetch_or_explicit(&um[chosen[i] * 4 + (r >> 4)], 1u << (r & 15), memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32) {  // ascending compaction: lane owns experts [step*lane, step*(lane+1))
    const uint step = a.E <= 256 ? 8 : 16;
    uint c = 0;
    for (uint j = 0; j < step; j++) c += (step * tid + j < a.E && used[step * tid + j]) ? 1u : 0u;
    uint n = simd_prefix_exclusive_sum(c);
    for (uint j = 0; j < step; j++) {
      const uint e = step * tid + j;
      if (e >= a.E) break;
      pos[e] = n;
      if (used[e]) slots[n++] = e;
    }
    if (tid == 31) nslots[0] = n;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < a.M * a.topk; i += ntid) slot_of[i] = pos[chosen[i]];
  // rmask[slot][tile]: bit m set when row 16 tile + m is routed to the slot's expert; the
  // grouped decode matmuls store and post-process only those rows
  for (uint e = tid; e < a.E; e += ntid)
    if (used[e])
      for (uint t = 0; t < 4; t++) rmask[pos[e] * 4 + t] = t < ntiles ? atomic_load_explicit(&um[e * 4 + t], memory_order_relaxed) : 0u;
}

// One row per SIMD group. Preserve the softmax denominator order and
// lowest-index tie break of the general router.
static inline void route_choices(device const float* y, uint E, uint topk, ushort lane,
                                 thread float& my_w, thread uint& my_i, thread float& tot) {
  my_w = 0.0f;
  my_i = 0u;
  tot = 0.0f;
  float p[8];
  float mx = -INFINITY;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 8; j++) {
    const uint e = lane + 32 * j;
    p[j] = e < E ? y[e] : -INFINITY;
    mx = max(mx, p[j]);
  }
  mx = simd_max(mx);
  float den = 0.0f;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 8; j++) {
    const uint e = lane + 32 * j;
    p[j] = e < E ? exp(p[j] - mx) : 0.0f;
    den += p[j];
  }
  den = simd_sum(den);
#pragma clang loop unroll(full)
  for (uint j = 0; j < 8; j++) p[j] = (lane + 32 * j) < E ? p[j] / den : -1.0f;
  for (uint k = 0; k < topk; k++) {
    float bv = -2.0f;
    uint bi = 0xFFFFFFFFu;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8; j++)
      if (p[j] > bv) { bv = p[j]; bi = lane + 32 * j; }
    const float m = simd_max(bv);
    bi = simd_min(bv == m ? bi : 0xFFFFFFFFu);
    bv = m;
    if (lane == k) { my_w = bv; my_i = bi; }
    tot += bv;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8; j++)
      if (lane + 32 * j == bi) p[j] = -2.0f;
  }
}

// moe_route for one row (plain decode), E <= 256, topk <= 32: the same softmax, top-k and renormalisation code as
// moe_route (same values, same order of operations), and the same plan it builds for M = 1 (slots = the k chosen
// experts ascending, nslots = k, slot_of = each choice's rank, rmask = row 0 in tile 0), without the threadgroup
// tables, atomics and barriers the many-row plan needs. Simdgroup 0 routes; every thread helps with the shared
// activation. Outputs are bit-identical to moe_route at M = 1.
kernel void moe_route1(device const float* y [[buffer(0)]], device uint* topi [[buffer(1)]],
                       device float* topw [[buffer(2)]], device act_t* shf [[buffer(3)]],
                       device float* sgate [[buffer(4)]], constant RouteArgs& a [[buffer(5)]],
                       device uint* slots [[buffer(6)]], device uint* nslots [[buffer(7)]],
                       device uint* slot_of [[buffer(8)]], device uint* rmask [[buffer(9)]],
                       ushort sgi [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                       ushort tid [[thread_index_in_threadgroup]], uint3 ntid3 [[threads_per_threadgroup]],
                       uint3 g3 [[threadgroup_position_in_grid]], PF_PARAMS) {
  PF_RIDE(g3, tid)
  const ushort ntid = ushort(ntid3.x);
  for (uint j = tid; j < a.I; j += ntid) shf[frag_off(0, j, a.I)] = act_t(silu(y[a.E + j]) * y[a.E + a.I + j]);
  if (sgi != 0) return;
  float my_w, tot;
  uint my_i;
  route_choices(y, a.E, a.topk, lane, my_w, my_i, tot);
  // rank of this lane's expert among the k chosen (distinct): its slot in the ascending plan
  uint rank = 0;
  for (uint j = 0; j < a.topk; j++) {
    const uint other = simd_shuffle(my_i, ushort(j));
    rank += (lane < a.topk && other < my_i) ? 1u : 0u;
  }
  if (lane < a.topk) {
    topi[lane] = my_i;
    topw[lane] = my_w / tot;
    slots[rank] = my_i;
    slot_of[lane] = rank;
    rmask[rank * 4 + 0] = 1u;
    rmask[rank * 4 + 1] = 0u;
    rmask[rank * 4 + 2] = 0u;
    rmask[rank * 4 + 3] = 0u;
  }
  if (lane == 0) {
    sgate[0] = sigm(y[a.E + 2 * a.I]);
    nslots[0] = a.topk;
  }
}

// E=256, I=512, topk=8. M routing SIMD groups run alongside eight
// activation groups. Each aligned four-column run is contiguous in frag.
kernel void moe_route16(device const float* y [[buffer(0)]], device uint* topi [[buffer(1)]],
                       device float* topw [[buffer(2)]], device act_t* shf [[buffer(3)]],
                       device float* sgate [[buffer(4)]], constant RouteArgs& a [[buffer(5)]],
                       device uint* slots [[buffer(6)]], device uint* nslots [[buffer(7)]],
                       device uint* slot_of [[buffer(8)]], device uint* rmask [[buffer(9)]],
                       ushort sgi [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                       ushort tid [[thread_index_in_threadgroup]], uint3 ntid3 [[threads_per_threadgroup]],
                       uint3 g3 [[threadgroup_position_in_grid]], PF_PARAMS) {
  PF_RIDE(g3, tid)
  threadgroup atomic_uint masks[256];
  threadgroup ushort pos[256];
  const uint row = sgi;
  if (a.M > 1 && tid < 256) atomic_store_explicit(&masks[tid], 0u, memory_order_relaxed);
  float my_w, tot;
  uint my_i = 0;
  if (row < a.M) {
    device const float* yr = y + size_t(row) * a.N;
    route_choices(yr, 256, 8, lane, my_w, my_i, tot);
    if (lane < 8) {
      topi[row * 8 + lane] = my_i;
      topw[row * 8 + lane] = my_w / tot;
    }
    if (lane == 0) sgate[row] = sigm(yr[1280]);
  } else {
    for (uint i = tid - 32 * a.M; i < 128 * a.M; i += 256) {
      const uint r = i >> 7, j = (i & 127) * 4;
      device const float* src = y + size_t(r) * a.N + 256 + j;
      const float4 g = *(device const float4*)src;
      const float4 u = *(device const float4*)(src + 512);
      *(device act4_t*)(shf + frag_off(r, j, 512)) =
          act4_t(act_t(silu(g.x) * u.x), act_t(silu(g.y) * u.y), act_t(silu(g.z) * u.z), act_t(silu(g.w) * u.w));
    }
  }
  if (a.M == 1) {
    if (row == 0) {
      uint rank = 0;
      for (ushort j = 0; j < 8; j++) rank += simd_shuffle(my_i, j) < my_i ? 1u : 0u;
      if (lane < 8) {
        slots[rank] = my_i;
        slot_of[lane] = rank;
        ((device uint4*)rmask)[rank] = uint4(1, 0, 0, 0);
      }
      if (lane == 0) nslots[0] = 8;
    }
    return;
  }

  // A nonzero low half is both the used flag and the complete row mask.
  // Keep each choice in its lane through compaction, with no chosen[].
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (row < a.M && lane < 8)
    atomic_fetch_or_explicit(&masks[my_i], 1u << row, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgi == 0) {
    uint bits[8], count = 0;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8; j++) {
      bits[j] = atomic_load_explicit(&masks[8 * lane + j], memory_order_relaxed);
      count += bits[j] != 0 ? 1u : 0u;
    }
    uint n = simd_prefix_exclusive_sum(count);
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8; j++) {
      if (bits[j]) {
        const uint e = 8 * lane + j;
        pos[e] = ushort(n);
        slots[n] = e;
        ((device uint4*)rmask)[n++] = uint4(bits[j], 0, 0, 0);
      }
    }
    if (lane == 31) nslots[0] = n;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (row < a.M && lane < 8) slot_of[row * 8 + lane] = pos[my_i];
}

struct PlanArgs { uint M, topk, E; };
// Unique routed experts across rows, ascending: slots[0..n), slot_of[row][k].
kernel void moe_plan(device const uint* topi [[buffer(0)]], device uint* slots [[buffer(1)]],
                     device uint* nslots [[buffer(2)]], device uint* slot_of [[buffer(3)]],
                     constant PlanArgs& a [[buffer(4)]], ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup uint used[512];
  threadgroup uint pos[512];
  if (tid < a.E) used[tid] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < a.M * a.topk) used[topi[tid]] = 1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint n = 0;
    for (uint e = 0; e < a.E; e++) { pos[e] = n; if (used[e]) slots[n++] = e; }
    nslots[0] = n;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < a.M * a.topk) slot_of[tid] = pos[topi[tid]];
}

// Per-expert compact row lists + indirect worklist for mmpg grouped MoE prefill.
struct ListArgs { uint M, topk, E, tile_rows, gx_gu, gx_dn; };
DANKATTN_DEFINE_PLAN_LISTS(moe_plan_lists, ListArgs)

struct ActArgs { uint M, split, N, I; };  // gate_up partials [slot][split][M][N = 2I]
kernel void moe_act(device const float* y [[buffer(0)]], device act_t* af [[buffer(1)]],
                    device const uint* nslots [[buffer(2)]], constant ActArgs& a [[buffer(3)]],
                    uint2 g [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                    uint2 ntg [[threads_per_threadgroup]]) {
  const uint slot = g.y, row = g.x, ntid = ntg.x;
  if (slot >= nslots[0]) return;
  device const float* ys = y + size_t(slot) * a.split * a.M * a.N;
  device act_t* as = af + size_t(slot) * 16 * a.I;
  for (uint j = tid; j < a.I; j += ntid) {
    float gg = psum(ys, a.split, a.M, a.N, row, j), u = psum(ys, a.split, a.M, a.N, row, a.I + j);
    as[frag_off(row, j, a.I)] = act_t(silu(gg) * u);
  }
}

// Dense Qwen4 SwiGLU activation: gate|up rows [split][M][N = 2I] (gate in columns [0, I), up in
// [I, 2I), the order convert/pack.py writes for ffn.gu) -> silu(gate) * up as the bf16 left-operand
// fragment of ffn.dn. Same arithmetic as moe_act for one slot, without the router's slot count.
kernel void ffn_act(device const float* y [[buffer(0)]], device act_t* af [[buffer(1)]],
                    constant ActArgs& a [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]],
                    ushort tid [[thread_index_in_threadgroup]], uint2 ntg [[threads_per_threadgroup]]) {
  const uint row = g.x, ntid = ntg.x;
  for (uint j = tid; j < a.I; j += ntid) {
    float gg = psum(y, a.split, a.M, a.N, row, j), u = psum(y, a.split, a.M, a.N, row, a.I + j);
    af[frag_off(row, j, a.I)] = act_t(silu(gg) * u);
  }
}

struct CombArgs {
  uint M, split, H, topk;  // expert down partials [slot][split][M][H]
  uint ssplit;             // shared down partials [ssplit][M][H]
};
// o[row] = sum over the row's experts in ascending id of w * y + sgate * shared (HF order).
// One thread per (row, column).
kernel void moe_combine(device const float* yd [[buffer(0)]], device const float* ysh [[buffer(1)]],
                        device const uint* topi [[buffer(2)]], device const float* topw [[buffer(3)]],
                        device const uint* slot_of [[buffer(4)]], device const float* sgate [[buffer(5)]],
                        device float* o [[buffer(6)]], constant CombArgs& a [[buffer(7)]],
                        uint3 g3 [[threadgroup_position_in_grid]], ushort lt [[thread_index_in_threadgroup]], PF_PARAMS) {
  PF_RIDE(g3, lt)
  const uint2 g = g3.xy;
  // the row's experts sorted by id once per threadgroup (ids are distinct), then one column
  // per thread: same summation order as before
  threadgroup uint sl[16];
  threadgroup float wt[16];
  const uint row = g.y, c = g.x * 256 + lt;
  if (lt == 0) {
    uint id[16];
    for (uint k = 0; k < a.topk; k++) { id[k] = topi[row * a.topk + k]; sl[k] = slot_of[row * a.topk + k]; wt[k] = topw[row * a.topk + k]; }
    for (uint i = 1; i < a.topk; i++)
      for (uint j = i; j > 0 && id[j] < id[j - 1]; j--) {
        uint t = id[j]; id[j] = id[j - 1]; id[j - 1] = t;
        t = sl[j]; sl[j] = sl[j - 1]; sl[j - 1] = t;
        float f = wt[j]; wt[j] = wt[j - 1]; wt[j - 1] = f;
      }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (c >= a.H) return;
  float s = 0.0f;
  for (uint q = 0; q < a.topk; q++) s += yd[(size_t(sl[q]) * a.M + row) * a.H + c] * wt[q];
  s += sgate[row] * ysh[size_t(row) * a.H + c];
  o[size_t(row) * a.H + c] = s;
}

// ------------------------------------------------------------------ PLE (layer 2)
struct PleArgs {
  uint M, split, N;   // key|value partials [split][M][N], N = HC*H + H
  uint H, HC;
  uint par;           // conv history buffer to read (writes the other)
  uint hist;          // history rows kept = (kernel-1)*dilation (9)
  uint dil, ksz;      // 3, 4
  uint mode;          // 0 update, 1 verify (h only), 2 commit (history only)
};

// Per row: gate each stream by its normalised key . normalised query; gv, gvn -> f32.
kernel void ple_gate(device const float* y [[buffer(0)]], device const float* h [[buffer(1)]],
                     device const float* nkw [[buffer(2)]], device const float* nqw [[buffer(3)]],
                     device const float* ncw [[buffer(4)]], device float* gv [[buffer(5)]],
                     device float* gvn [[buffer(6)]], constant PleArgs& a [[buffer(7)]], TGARGS) {
  threadgroup float tmp[32];
  const uint W = a.H * a.HC;
  device const float* hr = h + size_t(row) * W;
  float sk[4] = {0, 0, 0, 0}, sq[4] = {0, 0, 0, 0};
  for (uint e = tid; e < W; e += ntid) {
    const float kv = psum(y, a.split, a.M, a.N, row, e), qv = hr[e];
    sk[e / a.H] += kv * kv;
    sq[e / a.H] += qv * qv;
  }
  float ik[4], iq[4];
  for (uint s = 0; s < a.HC; s++) {
    ik[s] = rsqrt(tg_sum(sk[s], tmp, sg, lane, ntid / 32) / float(a.H) + EPS);
    iq[s] = rsqrt(tg_sum(sq[s], tmp, sg, lane, ntid / 32) / float(a.H) + EPS);
  }
  float dot[4] = {0, 0, 0, 0};
  for (uint e = tid; e < W; e += ntid) {
    const uint s = e / a.H;
    const float kn = psum(y, a.split, a.M, a.N, row, e) * ik[s] * (1.0f + nkw[e]);
    const float qn = hr[e] * iq[s] * (1.0f + nqw[e]);
    dot[s] = fma(kn, qn, dot[s]);
  }
  float gate[4];
  for (uint s = 0; s < a.HC; s++) {
    float gg = tg_sum(dot[s], tmp, sg, lane, ntid / 32) / sqrt(float(a.H));
    gg = sqrt(max(fabs(gg), 1e-6f)) * sign(gg);
    gate[s] = sigm(gg);
  }
  float sv[4] = {0, 0, 0, 0};
  for (uint e = tid; e < W; e += ntid) {
    const float v = gate[e / a.H] * psum(y, a.split, a.M, a.N, row, W + e % a.H);
    gv[size_t(row) * W + e] = v;
    sv[e / a.H] += v * v;
  }
  float iv[4];
  for (uint s = 0; s < a.HC; s++) iv[s] = rsqrt(tg_sum(sv[s], tmp, sg, lane, ntid / 32) / float(a.H) + EPS);
  for (uint e = tid; e < W; e += ntid) gvn[size_t(row) * W + e] = gv[size_t(row) * W + e] * iv[e / a.H] * (1.0f + ncw[e]);
}

// Per channel, rows in order: h += gv + silu(dilated causal conv over gvn history).
kernel void ple_conv(device float* h [[buffer(0)]], device const float* gv [[buffer(1)]],
                     device const float* gvn [[buffer(2)]], device float* hist [[buffer(3)]],  // [2][hist][W]
                     device const float* cw [[buffer(4)]], constant PleArgs& a [[buffer(5)]],
                     uint ch [[thread_position_in_grid]]) {
  const uint W = a.H * a.HC;
  if (ch >= W) return;
  device const float* hin = hist + a.par * a.hist * W;
  device float* hout = hist + (1 - a.par) * a.hist * W;
  for (uint r = 0; r < a.M && a.mode != 2; r++) {
    float acc = 0.0f;
    for (uint j = 0; j < a.ksz; j++) {
      const int src = int(r) - int((a.ksz - 1 - j) * a.dil);
      const float xv = src < 0 ? hin[(int(a.hist) + src) * W + ch] : gvn[size_t(src) * W + ch];
      acc = fma(cw[ch * a.ksz + j], xv, acc);
    }
    h[size_t(r) * W + ch] += gv[size_t(r) * W + ch] + silu(acc);
  }
  if (a.mode == 1) return;
  for (uint j = 0; j < a.hist; j++) {
    const int src = int(a.M) - int(a.hist) + int(j);
    hout[j * W + ch] = src < 0 ? hin[(int(a.hist) + src) * W + ch] : gvn[size_t(src) * W + ch];
  }
}

// GPU-predicated PLE history commit (mode 2): reads M = gpu_acc[1] (a + 1) from device memory.
kernel void ple_conv_acc(device float* h [[buffer(0)]], device const float* gv [[buffer(1)]],
                         device const float* gvn [[buffer(2)]], device float* hist [[buffer(3)]],
                         device const float* cw [[buffer(4)]], constant PleArgs& a [[buffer(5)]],
                         device const uint* gpu_acc [[buffer(6)]],
                         uint ch [[thread_position_in_grid]]) {
  (void)h; (void)gv; (void)cw;
  const uint W = a.H * a.HC;
  if (ch >= W) return;
  const uint M = gpu_acc[1];
  device const float* hin = hist + a.par * a.hist * W;
  device float* hout = hist + (1 - a.par) * a.hist * W;
  for (uint j = 0; j < a.hist; j++) {
    const int src = int(M) - int(a.hist) + int(j);
    hout[j * W + ch] = src < 0 ? hin[(int(a.hist) + src) * W + ch] : gvn[size_t(src) * W + ch];
  }
}

// ------------------------------------------------------------------ MTP input fusion, copies
struct RmsArgs { uint D, K, src_stride, src_row0; };
// Per row: x * rsqrt(mean(x^2) + eps) * (1 + w) over D, written to a K-wide frag with
// element e at frag row r * (D / K) + e / K (D = K: plain; D = HC*K: one row per stream).
kernel void rms_frag(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                     device act_t* f [[buffer(2)]], constant RmsArgs& a [[buffer(3)]], TGARGS) {
  threadgroup float tmp[32];
  device const float* xr = x + size_t(a.src_row0 + row) * a.src_stride;
  float ss = 0.0f;
  for (uint e = tid; e < a.D; e += ntid) ss = fma(xr[e], xr[e], ss);
  const float inv = rsqrt(tg_sum(ss, tmp, sg, lane, ntid / 32) / float(a.D) + EPS);
  const uint per = a.D / a.K;
  for (uint e = tid; e < a.D; e += ntid) f[frag_off(row * per + e / a.K, e % a.K, a.K)] = act_t(xr[e] * inv * (1.0f + w[e]));
}

struct FuseArgs { uint H, HC; };
// h[r][s*H + c] = pe[r][c] + ph[r*HC + s][c]
kernel void mtp_fuse(device const float* pe [[buffer(0)]], device const float* ph [[buffer(1)]],
                     device float* h [[buffer(2)]], constant FuseArgs& a [[buffer(3)]],
                     uint2 g [[thread_position_in_grid]]) {
  const uint r = g.y, e = g.x;
  if (e >= a.H * a.HC) return;
  const uint s = e / a.H, c = e % a.H;
  h[size_t(r) * a.H * a.HC + e] = pe[size_t(r) * a.H + c] + ph[(size_t(r) * a.HC + s) * a.H + c];
}

struct CopyArgs { uint n, src0, dst0, rows; };  // floats per row, first source/dest row
kernel void copy_rows(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                      constant CopyArgs& a [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  if (g.x >= a.n || g.y >= a.rows) return;
  dst[size_t(a.dst0 + g.y) * a.n + g.x] = src[size_t(a.src0 + g.y) * a.n + g.x];
}

// ------------------------------------------------------------------ prefill MoE (tiles)
// Routing for many rows: one simdgroup per row, same arithmetic as moe_route.
kernel void moe_route_rows(device const float* y [[buffer(0)]], device uint* topi [[buffer(1)]],
                           device float* topw [[buffer(2)]], device act_t* shf [[buffer(3)]],
                           device float* sgate [[buffer(4)]], constant RouteArgs& a [[buffer(5)]],
                           uint tgi [[threadgroup_position_in_grid]], ushort sgi [[simdgroup_index_in_threadgroup]],
                           ushort nsg [[simdgroups_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = tgi * nsg + sgi;
  if (row >= a.M) return;
  device const float* yr = y + size_t(row) * a.N;
  float p[16];
  float mx = -INFINITY;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 16; j++) {
    const uint e = lane + 32 * j;
    p[j] = e < a.E ? yr[e] : -INFINITY;
    mx = max(mx, p[j]);
  }
  mx = simd_max(mx);
  float den = 0.0f;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 16; j++) {
    const uint e = lane + 32 * j;
    p[j] = e < a.E ? exp(p[j] - mx) : 0.0f;
    den += p[j];
  }
  den = simd_sum(den);
#pragma clang loop unroll(full)
  for (uint j = 0; j < 16; j++) p[j] = (lane + 32 * j) < a.E ? p[j] / den : -1.0f;
  float cw[16];
  uint ci[16];
  float tot = 0.0f;
  for (uint k = 0; k < a.topk; k++) {
    float bv = -2.0f;
    uint bi = 0xFFFFFFFFu;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 16; j++)
      if (p[j] > bv) { bv = p[j]; bi = lane + 32 * j; }
    for (ushort off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_xor(bv, off);
      const uint oi = simd_shuffle_xor(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    cw[k] = bv;
    ci[k] = bi;
    tot += bv;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 16; j++)
      if (lane + 32 * j == bi) p[j] = -2.0f;
  }
  if (lane == 0) {
    for (uint k = 0; k < a.topk; k++) {
      topi[row * a.topk + k] = ci[k];
      topw[row * a.topk + k] = cw[k] / tot;
    }
    sgate[row] = sigm(yr[a.E + 2 * a.I]);
  }
  for (uint j = lane; j < a.I; j += 32) shf[frag_off(row, j, a.I)] = act_t(silu(yr[a.E + j]) * yr[a.E + a.I + j]);
}

struct TileArgs { uint M, topk, E, maxtiles; };
// Rows of each expert, in row order, cut into 16-row tiles (tiles ascending by expert).
// Stable counting sort with one thread per expert scanning the assignments in order, so
// the plan is identical to a serial pass. M * topk <= 5120.
kernel void moe_plan_tiles(device const uint* topi [[buffer(0)]], device uint* tile_exp [[buffer(1)]],
                           device uint* ntiles [[buffer(2)]], device uint* tile_rows [[buffer(3)]],
                           device uint* assign_pos [[buffer(4)]], constant TileArgs& a [[buffer(5)]],
                           ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup ushort tp[10240];
  threadgroup uint first_tile[513];
  const uint NA = a.M * a.topk;
  for (uint i = tid; i < NA; i += 1024) tp[i] = ushort(topi[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint c = 0;
  if (tid < a.E) {
    const threadgroup ushort4* tp4 = (const threadgroup ushort4*)tp;
    const ushort4 me = ushort4(ushort(tid));
    for (uint i = 0; i < NA / 4; i++) {
      const bool4 m = tp4[i] == me;
      c += uint(m.x) + uint(m.y) + uint(m.z) + uint(m.w);
    }
    for (uint i = NA / 4 * 4; i < NA; i++) c += tp[i] == tid ? 1u : 0u;
  }
  if (tid < a.E) first_tile[tid] = (c + 15) / 16;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint t = 0;
    for (uint e = 0; e < a.E; e++) { const uint n = first_tile[e]; first_tile[e] = t; t += n; }
    first_tile[a.E] = t;
    ntiles[0] = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < a.E) {
    const uint t0 = first_tile[tid], t1 = first_tile[tid + 1];
    for (uint t = t0; t < t1; t++) {
      tile_exp[t] = tid;
      for (uint r = 0; r < 16; r++) tile_rows[t * 16 + r] = 0xFFFFFFFFu;
    }
    uint k = 0;
    for (uint i = 0; i < NA; i++)
      if (tp[i] == tid) {
        const uint slot = t0 * 16 + k++;
        tile_rows[slot] = i / a.topk;
        assign_pos[i] = slot;
      }
  }
}

struct GatherArgs { uint K; };
// tile frags (16 rows each) <- rows of the layer input frag. In the frag layout k, k+1, k+2,
// k+3 (k % 4 == 0) of a row are adjacent, so each thread moves 8 bytes.
kernel void moe_gather(device const act_t* xf [[buffer(0)]], device act_t* xg [[buffer(1)]],
                       device const uint* tile_rows [[buffer(2)]], device const uint* ntiles [[buffer(3)]],
                       constant GatherArgs& a [[buffer(4)]], uint3 g [[thread_position_in_grid]]) {
  const uint k = g.x * 4, i = g.y, t = g.z;
  if (t >= ntiles[0] || k >= a.K) return;
  const uint row = tile_rows[t * 16 + i];
  *(device uint2*)(xg + size_t(t) * 16 * a.K + frag_off(i, k, a.K)) =
      row == 0xFFFFFFFFu ? uint2(0) : *(device const uint2*)(xf + frag_off(row, k, a.K));
}

// o[row] = sum over the row's experts in ascending id of w * y + sgate * shared, from tiles
kernel void moe_combine_tiles(device const float* yd [[buffer(0)]], device const float* ysh [[buffer(1)]],
                              device const uint* topi [[buffer(2)]], device const float* topw [[buffer(3)]],
                              device const uint* assign_pos [[buffer(4)]], device const float* sgate [[buffer(5)]],
                              device float* o [[buffer(6)]], constant CombArgs& a [[buffer(7)]],
                              uint2 g [[threadgroup_position_in_grid]], ushort lt [[thread_index_in_threadgroup]]) {
  // the row's experts sorted by id once per threadgroup (ids are distinct), then one column
  // per thread: same summation order as before
  threadgroup uint sl[16];
  threadgroup float wt[16];
  const uint row = g.y, c = g.x * 256 + lt;
  if (lt == 0) {
    uint id[16];
    for (uint k = 0; k < a.topk; k++) { id[k] = topi[row * a.topk + k]; sl[k] = assign_pos[row * a.topk + k]; wt[k] = topw[row * a.topk + k]; }
    for (uint i = 1; i < a.topk; i++)
      for (uint j = i; j > 0 && id[j] < id[j - 1]; j--) {
        uint t = id[j]; id[j] = id[j - 1]; id[j - 1] = t;
        t = sl[j]; sl[j] = sl[j - 1]; sl[j - 1] = t;
        float f = wt[j]; wt[j] = wt[j - 1]; wt[j - 1] = f;
      }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (c >= a.H) return;
  float s = 0.0f;
  for (uint q = 0; q < a.topk; q++) s += yd[size_t(sl[q]) * a.H + c] * wt[q];
  s += sgate[row] * ysh[size_t(row) * a.H + c];
  o[size_t(row) * a.H + c] = s;
}

// ------------------------------------------------------------------ sampling
// Exact top-k / top-p / temperature sampling by Gumbel-max with noise keyed by
// (seed, predicted position, token): sample = argmax over the kept tokens of
// logit / T + Gumbel(hash(seed, pos, token)). Deterministic for a seed, and the same
// rule for verify rows and MTP drafts, so speculation stays lossless.
struct SampleArgs {
  uint M, N;
  float temp, top_p;
  uint top_k;            // <= 64
  uint seed_lo, seed_hi;
  uint pos0;             // position predicted by row 0 (row r predicts pos0 + r)
  uint mapped;           // logits index i is token idmap[i] (restricted draft head)
  uint per_row;          // settings and position per row from RowSamp[row] (joint steps); temp <= 0 keeps argmax
  float min_p;
};
struct RowSamp { float temp, top_p; uint top_k, seed_lo, seed_hi, pos; float min_p; };

static inline ulong mix64(ulong v) {
  v += 0x9E3779B97F4A7C15ul;
  v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ul;
  v = (v ^ (v >> 27)) * 0x94D049BB133111EBul;
  return v ^ (v >> 31);
}
// fkey(float) lives in sampling.metal included above.

static inline uint choose_candidate(constant SampleArgs& a, constant RowSamp* rs, uint row,
                                    device const uint* idmap, threadgroup uint* cand_i, threadgroup float* cand_v,
                                    uint K, float temp, float top_p, uint seed_lo, uint seed_hi, uint pos,
                                    bool presorted = false) {
  uint n = K;
  // sort by logit desc, ties by index asc (insertion; n <= 64).
  // When presorted by (fkey desc, index asc), float order is identical unless both +0.0f and -0.0f can appear.
  if (!presorted || (n > 1 && cand_v[0] >= 0.0f && cand_v[n - 1] <= 0.0f)) {
    for (uint i = 1; i < n; i++)
      for (uint j = i; j > 0 && (cand_v[j] > cand_v[j - 1] || (cand_v[j] == cand_v[j - 1] && cand_i[j] < cand_i[j - 1])); j--) {
        float tv = cand_v[j]; cand_v[j] = cand_v[j - 1]; cand_v[j - 1] = tv;
        uint ti = cand_i[j]; cand_i[j] = cand_i[j - 1]; cand_i[j - 1] = ti;
      }
  }
  const float mx = cand_v[0] / temp;
  const float min_p = a.per_row ? rs[row].min_p : a.min_p;
  if (min_p > 0.0f) {
    const float threshold = mx + log(min_p);
    while (n > 1 && cand_v[n - 1] / temp < threshold) --n;
  }
  float den = 0.0f;
  for (uint i = 0; i < n; i++) den += exp(cand_v[i] / temp - mx);
  float cum = 0.0f;
  uint keep = n;
  for (uint i = 0; i < n; i++) {
    cum += exp(cand_v[i] / temp - mx) / den;
    if (cum >= top_p) { keep = i + 1; break; }
  }
  const ulong seed = (ulong(seed_hi) << 32) | seed_lo;
  const ulong p = pos;
  float best = -INFINITY;
  uint bi = cand_i[0];
  for (uint i = 0; i < keep; i++) {
    const uint tokid = a.mapped ? idmap[cand_i[i]] : cand_i[i];
    const ulong h = mix64(seed ^ mix64(p * 0x9E3779B97F4A7C15ul ^ (ulong(tokid) << 1)));
    // 23 bits: x + 0.5 is exact, so u stays inside (0, 1) (24 bits rounded 2^24 - 0.5 up to u = 1, g = +inf)
    const float u = (float((h >> 41) & 0x7FFFFFul) + 0.5f) / 8388608.0f;
    const float g = -log(-log(u));
    const float sc = cand_v[i] / temp + g;
    if (sc > best) { best = sc; bi = cand_i[i]; }
  }
  return bi;
}

kernel void sample_rows(device const float* lg [[buffer(0)]], device uint* out [[buffer(1)]],
                        constant SampleArgs& a [[buffer(2)]], device const uint* idmap [[buffer(3)]],
                        constant RowSamp* rs [[buffer(4)]], TGARGS) {
  float temp = a.temp, top_p = a.top_p;
  uint top_k = a.top_k, seed_lo = a.seed_lo, seed_hi = a.seed_hi, pos = a.pos0 + row;
  if (a.per_row) {
    const RowSamp s = rs[row];
    if (s.temp <= 0.0f) return;  // a greedy lane: its argmax stands (uniform per threadgroup, before any barrier)
    temp = s.temp; top_p = s.top_p; top_k = s.top_k; seed_lo = s.seed_lo; seed_hi = s.seed_hi; pos = s.pos;
  }
  threadgroup atomic_uint hist[256];
  threadgroup uint bcast[2];
  threadgroup atomic_uint above_cnt, tie_cnt;
  threadgroup uint sgc[32];
  threadgroup uint cand_i[64];
  threadgroup float cand_v[64];
  device const float* r = lg + size_t(row) * a.N;
  const uint K = min(min(top_k, 64u), a.N);
  if (K == 0) return;
  // exact K-th largest key: 4-pass 8-bit radix select
  uint prefix = 0, mask = 0, need = K;
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint n = tid; n < a.N; n += ntid) {
      const uint kk = fkey(r[n]);
      if ((kk & mask) == prefix) atomic_fetch_add_explicit(&hist[(kk >> shift) & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      uint cum = 0, d = 0;
      for (int i = 255; i >= 0; i--) {
        const uint hc = atomic_load_explicit(&hist[i], memory_order_relaxed);
        if (cum + hc >= need) { d = uint(i); break; }
        cum += hc;
      }
      bcast[0] = d;
      bcast[1] = need - cum;
      if (shift == 0) {
        atomic_store_explicit(&above_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&tie_cnt, 0u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= bcast[0] << shift;
    mask |= 255u << shift;
    need = bcast[1];
  }
  const uint thr = prefix;
  const uint ties_needed = need;
  const uint n_above = K - ties_needed;
  // Single coalesced pass collects all keys > thr and (when ties do not overflow) all keys == thr.
  for (uint n = tid; n < a.N; n += ntid) {
    const float v = r[n];
    const uint kk = fkey(v);
    if (kk > thr) {
      const uint s = atomic_fetch_add_explicit(&above_cnt, 1u, memory_order_relaxed);
      if (s < K) { cand_i[s] = n; cand_v[s] = v; }
    } else if (kk == thr) {
      const uint s = atomic_fetch_add_explicit(&tie_cnt, 1u, memory_order_relaxed);
      if (s < ties_needed) { cand_i[n_above + s] = n; cand_v[n_above + s] = v; }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Rare excess-tie fallback: SIMD-parallel prefix scan picks the ties_needed lowest-index ties.
  if (atomic_load_explicit(&tie_cnt, memory_order_relaxed) > ties_needed) {
    const uint R = (a.N + ntid - 1) / ntid, n0 = uint(tid) * R, n1 = min(a.N, n0 + R);
    uint nt = 0;
    for (uint n = n0; n < n1; n++) nt += (fkey(r[n]) == thr) ? 1u : 0u;
    const uint sgt = simd_sum(nt);
    if (lane == 0) sgc[sg] = sgt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint vt = (lane < (ntid >> 5)) ? sgc[lane] : 0u;
    uint tb = simd_shuffle(simd_prefix_exclusive_sum(vt), sg) + simd_prefix_exclusive_sum(nt);
    if (tb < ties_needed) {
      for (uint n = n0; n < n1 && tb < ties_needed; n++) {
        const float v = r[n];
        if (fkey(v) == thr) {
          cand_i[n_above + tb] = n;
          cand_v[n_above + tb] = v;
          tb++;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) {
    out[row] = choose_candidate(a, rs, row, idmap, cand_i, cand_v, K, temp, top_p, seed_lo, seed_hi, pos, false);
  }
}

// sample_rows in two stages, same result: the global top-K (key desc, ties lowest index first) is inside
// the union of every vocab chunk's own top-K, so sample_chunk takes each SCH-token chunk's top-K on its own
// threadgroup (grid chunks x rows) into cand[row][chunk][64] (ascending index, 0xFFFFFFFF pads), and
// sample_merge (one threadgroup per row) bitonic-sorts the <= SCAND candidates, keeps K, and runs
// sample_rows' sort / top-p / Gumbel code unchanged.
constant uint SCH = 8192, SCAND = 2048;
static inline bool samp_row(constant SampleArgs& a, constant RowSamp* rs, uint row, thread float& temp, thread float& top_p,
                            thread uint& top_k, thread uint& seed_lo, thread uint& seed_hi, thread uint& pos) {
  temp = a.temp; top_p = a.top_p; top_k = a.top_k; seed_lo = a.seed_lo; seed_hi = a.seed_hi; pos = a.pos0 + row;
  if (a.per_row) {
    const RowSamp s = rs[row];
    if (s.temp <= 0.0f) return false;
    temp = s.temp; top_p = s.top_p; top_k = s.top_k; seed_lo = s.seed_lo; seed_hi = s.seed_hi; pos = s.pos;
  }
  return true;
}

kernel void sample_chunk(device const float* lg [[buffer(0)]], device uint* cand [[buffer(1)]],
                         constant SampleArgs& a [[buffer(2)]], constant RowSamp* rs [[buffer(4)]],
                         uint2 g [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint chunk = g.x, row = g.y;
  float temp, top_p; uint top_k, s0, s1, pos;
  if (!samp_row(a, rs, row, temp, top_p, top_k, s0, s1, pos)) return;
  threadgroup atomic_uint hist[256];
  threadgroup uint bcast[2];
  threadgroup uint sgc[2][32];
  device const float* r = lg + size_t(row) * a.N;
  const uint nch = (a.N + SCH - 1) / SCH;
  device uint* co = cand + (size_t(row) * nch + chunk) * 64;
  const uint c0 = chunk * SCH, c1 = min(a.N, c0 + SCH);
  const uint K = min(min(top_k, 64u), c1 - c0);
  if (tid < 64 && tid >= K) co[tid] = 0xFFFFFFFFu;
  uint prefix = 0, mask = 0, need = K;
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint n = c0 + tid; n < c1; n += 1024) {
      const uint kk = fkey(r[n]);
      if ((kk & mask) == prefix) atomic_fetch_add_explicit(&hist[(kk >> shift) & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      uint cum = 0, d = 0;
      for (int i = 255; i >= 0; i--) {
        const uint hc = atomic_load_explicit(&hist[i], memory_order_relaxed);
        if (cum + hc >= need) { d = uint(i); break; }
        cum += hc;
      }
      bcast[0] = d;
      bcast[1] = need - cum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= bcast[0] << shift;
    mask |= 255u << shift;
    need = bcast[1];
  }
  const uint thr = prefix, ties_needed = need;
  const uint R = (c1 - c0 + 1023) / 1024, n0 = c0 + uint(tid) * R, n1 = min(c1, n0 + R);
  uint na = 0, nt = 0;
  for (uint n = n0; n < n1; n++) {
    const uint kk = fkey(r[n]);
    na += kk > thr ? 1u : 0u;
    nt += kk == thr ? 1u : 0u;
  }
  const uint sga = simd_sum(na), sgt = simd_sum(nt);
  if (lane == 0) { sgc[0][sg] = sga; sgc[1][sg] = sgt; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint va = sgc[0][lane], vt = sgc[1][lane];
  const uint above_before = simd_shuffle(simd_prefix_exclusive_sum(va), sg) + simd_prefix_exclusive_sum(na);
  uint tie_before = simd_shuffle(simd_prefix_exclusive_sum(vt), sg) + simd_prefix_exclusive_sum(nt);
  uint out = above_before + min(tie_before, ties_needed);
  for (uint n = n0; n < n1; n++) {
    const uint kk = fkey(r[n]);
    if (kk > thr || (kk == thr && tie_before < ties_needed)) {
      if (kk == thr) tie_before++;
      co[out++] = n;
    }
  }
}

static inline void bitonic_reg_step(uint i, thread uint& mk, thread uint& mi, uint k2, uint j) {
  const uint pk = simd_shuffle_xor(mk, ushort(j));
  const uint pi = simd_shuffle_xor(mi, ushort(j));
  const bool want_better = ((i & k2) == 0u) == ((i & j) == 0u);
  const bool partner_better = (pk > mk) || (pk == mk && pi < mi);
  if (partner_better == want_better) { mk = pk; mi = pi; }
}

static inline void load_merge_cand(device const float* r, device const uint* ci, uint i, uint n_actual, uint K,
                                   thread uint& mk, thread uint& mi) {
  if (i < n_actual) {
    const uint chunk = i / K, off = i - chunk * K;
    const uint id = ci[chunk * 64u + off];
    mi = id;
    mk = (id == 0xFFFFFFFFu) ? 0u : fkey(r[id]);
  } else {
    mi = 0xFFFFFFFFu;
    mk = 0u;
  }
}

kernel void sample_merge(device const float* lg [[buffer(0)]], device uint* out [[buffer(1)]],
                         constant SampleArgs& a [[buffer(2)]], device const uint* idmap [[buffer(3)]],
                         constant RowSamp* rs [[buffer(4)]], device const uint* cand [[buffer(5)]], TGARGS) {
  float temp, top_p; uint top_k, seed_lo, seed_hi, pos;
  if (!samp_row(a, rs, row, temp, top_p, top_k, seed_lo, seed_hi, pos)) return;
  const uint K = min(min(top_k, 64u), a.N);
  if (K == 0) return;
  threadgroup uint sk[SCAND], si[SCAND];
  threadgroup uint cand_i[64];
  threadgroup float cand_v[64];
  device const float* r = lg + size_t(row) * a.N;
  const uint nch = (a.N + SCH - 1) / SCH;
  const uint n_actual = nch * K;
  uint P = 32u;
  while (P < n_actual) P <<= 1;
  device const uint* ci = cand + size_t(row) * (nch * 64u);

  // Compact bitonic sort over P = next_pow2(max(32, nch * K)) <= SCAND.
  // Intra-simdgroup stages (k2 <= 32 and j < 32) run in registers via simd_shuffle_xor with zero barriers.
  if (P <= uint(ntid)) {
    uint mk = 0u, mi = 0xFFFFFFFFu;
    if (tid < P) {
      load_merge_cand(r, ci, tid, n_actual, K, mk, mi);
      for (uint k2 = 2u; k2 <= 32u; k2 <<= 1) {
        for (uint j = k2 >> 1; j > 0u; j >>= 1) bitonic_reg_step(tid, mk, mi, k2, j);
      }
    }
    for (uint k2 = 64u; k2 <= P; k2 <<= 1) {
      if (tid < P) { sk[tid] = mk; si[tid] = mi; }
      for (uint j = k2 >> 1; j >= 32u; j >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < P) {
          const uint p = uint(tid) ^ j;
          if (p > uint(tid)) {
            const bool first_i = sk[tid] > sk[p] || (sk[tid] == sk[p] && si[tid] < si[p]);
            const bool up = (uint(tid) & k2) == 0u;
            if (up != first_i) {
              const uint tk = sk[tid]; sk[tid] = sk[p]; sk[p] = tk;
              const uint ti = si[tid]; si[tid] = si[p]; si[p] = ti;
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < P) {
        mk = sk[tid]; mi = si[tid];
        for (uint j = 16u; j > 0u; j >>= 1) bitonic_reg_step(tid, mk, mi, k2, j);
      }
    }
    if (tid < K) { cand_i[tid] = mi; cand_v[tid] = (mi < a.N) ? r[mi] : -INFINITY; }
  } else {
    // P == 2048 with ntid == 1024 (2 elements per thread, both halves aligned to 32-lane simdgroups)
    const uint i0 = tid, i1 = uint(tid) + uint(ntid);
    uint mk0 = 0u, mi0 = 0xFFFFFFFFu, mk1 = 0u, mi1 = 0xFFFFFFFFu;
    load_merge_cand(r, ci, i0, n_actual, K, mk0, mi0);
    load_merge_cand(r, ci, i1, n_actual, K, mk1, mi1);
    for (uint k2 = 2u; k2 <= 32u; k2 <<= 1) {
      for (uint j = k2 >> 1; j > 0u; j >>= 1) {
        bitonic_reg_step(i0, mk0, mi0, k2, j);
        bitonic_reg_step(i1, mk1, mi1, k2, j);
      }
    }
    for (uint k2 = 64u; k2 <= P; k2 <<= 1) {
      sk[i0] = mk0; si[i0] = mi0;
      sk[i1] = mk1; si[i1] = mi1;
      for (uint j = k2 >> 1; j >= 32u; j >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < P; i += ntid) {
          const uint p = i ^ j;
          if (p > i) {
            const bool first_i = sk[i] > sk[p] || (sk[i] == sk[p] && si[i] < si[p]);
            const bool up = (i & k2) == 0u;
            if (up != first_i) {
              const uint tk = sk[i]; sk[i] = sk[p]; sk[p] = tk;
              const uint ti = si[i]; si[i] = si[p]; si[p] = ti;
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mk0 = sk[i0]; mi0 = si[i0];
      mk1 = sk[i1]; mi1 = si[i1];
      for (uint j = 16u; j > 0u; j >>= 1) {
        bitonic_reg_step(i0, mk0, mi0, k2, j);
        bitonic_reg_step(i1, mk1, mi1, k2, j);
      }
    }
    if (tid < K) { cand_i[tid] = mi0; cand_v[tid] = (mi0 < a.N) ? r[mi0] : -INFINITY; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {  // from here on sample_rows' code
    out[row] = choose_candidate(a, rs, row, idmap, cand_i, cand_v, K, temp, top_p, seed_lo, seed_hi, pos, true);
  }
}

// ------------------------------------------------------------------ GatedDeltaNet, split
// Same arithmetic as gdn_step, in three passes: gdn_pre (row-parallel: conv, silu, l2 norms,
// beta, decay), gdn_scan (per head, rows in order: the state recurrence only) and gdn_post
// (row-parallel: gated rmsnorm). Reductions keep gdn_step's simdgroup trees, so the bits match.
kernel void gdn_pre(device const float* y [[buffer(0)]], device const float* convh [[buffer(1)]],
                    device const float* convw [[buffer(2)]], device const float* A_log [[buffer(3)]],
                    device const float* dt_bias [[buffer(4)]], device float* qn [[buffer(5)]],
                    device float* kn [[buffer(6)]], device float* vv [[buffer(7)]], device float* bd [[buffer(8)]],
                    constant GdnArgs& a [[buffer(9)]], uint2 g [[threadgroup_position_in_grid]],
                    ushort t [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float tmp[32];
  const uint r = g.x, hv = g.y;
  const uint C = 2 * a.nk * a.dk + a.nv * a.dv;
  const uint hk = hv / (a.nv / a.nk);
  const uint chq = hk * a.dk, chk = a.nk * a.dk + hk * a.dk, chv = 2 * a.nk * a.dk + hv * a.dv;
  device const float* hin = convh + a.conv_par * 3 * C;
  float o3[3];
  for (uint which = 0; which < 3; which++) {
    const uint ch = which == 0 ? chq + t : which == 1 ? chk + t : chv + t;
    float acc = 0.0f;
    for (int j = 0; j < 4; j++) {
      const int src = int(r) - 3 + j;
      float xv = src < 0 ? hin[(3 + src) * C + ch] : psum(y, a.split, a.M, a.N, uint(src), ch);
      acc = fma(convw[ch * 4 + j], xv, acc);
    }
    o3[which] = silu(acc);
  }
  // gdn_step's tg_sum over 32 simdgroups where only simdgroups 0..3 are non-zero
  float pq = simd_sum(o3[0] * o3[0]), pk = simd_sum(o3[1] * o3[1]);
  if (lane == 0) tmp[sg] = pq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float nq = 0.0f;
  for (ushort i = 0; i < 4; i++) nq += tmp[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) tmp[sg] = pk;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float nk2 = 0.0f;
  for (ushort i = 0; i < 4; i++) nk2 += tmp[i];
  const float iq = rsqrt(nq + 1e-6f) / sqrt(float(a.dk)), ik = rsqrt(nk2 + 1e-6f);
  const size_t o = (size_t(r) * a.nv + hv) * a.dv + t;
  qn[o] = o3[0] * iq;
  kn[o] = o3[1] * ik;
  vv[o] = o3[2];
  if (t == 0) {
    const float bb = psum(y, a.split, a.M, a.N, r, C + a.nv * a.dv + hv);
    const float aa = psum(y, a.split, a.M, a.N, r, C + a.nv * a.dv + a.nv + hv);
    bd[(size_t(r) * a.nv + hv) * 2] = sigm(bb);
    bd[(size_t(r) * a.nv + hv) * 2 + 1] = exp(-exp(A_log[hv]) * softplus(aa + dt_bias[hv]));
  }
}

// Threadgroup (head hv, block of 4 GDN_NC columns); simdgroup sg takes GDN_NC columns. No barriers:
// columns are independent, so the row loop is one simdgroup's dependency chain.
kernel void gdn_scan(device const float* y [[buffer(0)]], device float* convh [[buffer(1)]],
                     device float* S [[buffer(2)]], device const float* qn [[buffer(3)]],
                     device const float* kn [[buffer(4)]], device const float* vv [[buffer(5)]],
                     device const float* bd [[buffer(6)]], device float* oraw [[buffer(7)]],
                     constant GdnArgs& a [[buffer(8)]], uint2 g [[threadgroup_position_in_grid]],
                     ushort t [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
  const uint C = 2 * a.nk * a.dk + a.nv * a.dv;
  const uint hv = g.x, c0 = (g.y * 4 + sg) * GDN_NC;
  float st[GDN_NC][4];
  device float* Sh = S + size_t(hv) * a.dk * a.dv;
  for (int cc = 0; cc < GDN_NC; cc++) {
    const float4 v = *(device const float4*)(Sh + (c0 + cc) * a.dk + 4 * lane);
    for (int j = 0; j < 4; j++) st[cc][j] = v[j];
  }
  for (uint r = 0; r < a.M; r++) {
    const size_t base = (size_t(r) * a.nv + hv) * a.dv;
    const float beta = bd[(size_t(r) * a.nv + hv) * 2], decay = bd[(size_t(r) * a.nv + hv) * 2 + 1];
    const float4 k4 = *(device const float4*)(kn + base + 4 * lane), q4 = *(device const float4*)(qn + base + 4 * lane);
    const float vl = lane < GDN_NC ? vv[base + c0 + lane] : 0.0f;
    float mine = 0.0f;
    for (int cc = 0; cc < GDN_NC; cc++) {
      const float o = gdn_col(st[cc], k4, q4, simd_shuffle(vl, ushort(cc)), beta, decay);
      if (lane == cc) mine = o;
    }
    if (lane < GDN_NC && a.mode != 2) oraw[base + c0 + lane] = mine;
  }
  if (a.mode == 1) return;
  for (int cc = 0; cc < GDN_NC; cc++)
    *(device float4*)(Sh + (c0 + cc) * a.dk + 4 * lane) = float4(st[cc][0], st[cc][1], st[cc][2], st[cc][3]);
  if (g.y == 0) {
    const uint hk = hv / (a.nv / a.nk);
    const uint chq = hk * a.dk, chk = a.nk * a.dk + hk * a.dk, chv = 2 * a.nk * a.dk + hv * a.dv;
    device const float* hin = convh + a.conv_par * 3 * C;
    device float* hout = convh + (1 - a.conv_par) * 3 * C;
    for (uint which = 0; which < 3; which++) {
      const uint ch = which == 0 ? chq + t : which == 1 ? chk + t : chv + t;
      if (which == 2 || hv % (a.nv / a.nk) == 0) {
        for (int j = 0; j < 3; j++) {
          const int src = int(a.M) - 3 + j;
          hout[j * C + ch] = src < 0 ? hin[(3 + src) * C + ch] : psum(y, a.split, a.M, a.N, uint(src), ch);
        }
      }
    }
  }
}

kernel void gdn_post(device const float* y [[buffer(0)]], device const float* oraw [[buffer(1)]],
                     device const float* nw [[buffer(2)]], device act_t* of [[buffer(3)]],
                     constant GdnArgs& a [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]]) {
  const uint r = g.x, hv = g.y;
  const uint C = 2 * a.nk * a.dk + a.nv * a.dv;
  const size_t base = (size_t(r) * a.nv + hv) * a.dv;
  if (a.dv == 128) {
    // Single simdgroup handles 4 chunks of 32 lanes, preserving the exact
    // ((p0 + p1) + p2) + p3 reduction order of the 4-simdgroup kernel with no barrier.
    float o[4];
    float o2 = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 4; i++) {
      const float oi = oraw[base + i * 32 + lane];
      o[i] = oi;
      o2 += simd_sum(oi * oi);
    }
    const float inv = rsqrt(o2 / 128.0f + EPS);
    #pragma unroll
    for (uint i = 0; i < 4; i++) {
      const uint t = i * 32 + lane;
      const float z = psum(y, a.split, a.M, a.N, r, C + hv * 128 + t);
      const float v = o[i] * inv * nw[t] * gdn_gate(z);
      of[frag_off(r, hv * 128 + t, a.nv * 128)] = act_t(v);
    }
    return;
  }
  float o2 = 0.0f;
  for (uint s = 0; s < a.dv; s += 32) {
    const uint t = s + lane;
    const float o = t < a.dv ? oraw[base + t] : 0.0f;
    o2 += simd_sum(o * o);
  }
  const float inv = rsqrt(o2 / float(a.dv) + EPS);
  for (uint s = 0; s < a.dv; s += 32) {
    const uint t = s + lane;
    if (t < a.dv) {
      const float o = oraw[base + t];
      const float z = psum(y, a.split, a.M, a.N, r, C + hv * a.dv + t);
      const float v = o * inv * nw[t] * gdn_gate(z);
      of[frag_off(r, hv * a.dv + t, a.nv * a.dv)] = act_t(v);
    }
  }
}

// argmax / sample index -> token id for the restricted draft head
kernel void map_ids(device uint* v [[buffer(0)]], device const uint* idmap [[buffer(1)]],
                    constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i < n) v[i] = idmap[v[i]];
}

// Parallel tile plan. Placement of a row inside its expert's tiles does not affect any
// result (rows are independent through the expert matmuls and the combine sums each row's
// experts in id order), so slots are taken with atomics.
kernel void plan_count(device const uint* topi [[buffer(0)]], device atomic_uint* cnt [[buffer(1)]],
                       constant TileArgs& a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i < a.M * a.topk) atomic_fetch_add_explicit(&cnt[topi[i]], 1u, memory_order_relaxed);
}
kernel void plan_prefix(device atomic_uint* cnt [[buffer(0)]], device uint* first_tile [[buffer(1)]],
                        device uint* tile_exp [[buffer(2)]], device uint* ntiles [[buffer(3)]],
                        device uint* tile_rows [[buffer(4)]], constant TileArgs& a [[buffer(5)]],
                        ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup uint nt[512], ft[513];
  if (tid < a.E) nt[tid] = (atomic_load_explicit(&cnt[tid], memory_order_relaxed) + 15) / 16;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint t = 0;
    for (uint e = 0; e < a.E; e++) { ft[e] = t; t += nt[e]; }
    ft[a.E] = t;
    ntiles[0] = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < a.E) {
    first_tile[tid] = ft[tid];
    for (uint t = ft[tid]; t < ft[tid + 1]; t++) {
      tile_exp[t] = tid;
      for (uint r = 0; r < 16; r++) tile_rows[t * 16 + r] = 0xFFFFFFFFu;
    }
    atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);  // reused as fill counters
  }
}
kernel void plan_scatter(device const uint* topi [[buffer(0)]], device atomic_uint* fill [[buffer(1)]],
                         device const uint* first_tile [[buffer(2)]], device uint* tile_rows [[buffer(3)]],
                         device uint* assign_pos [[buffer(4)]], constant TileArgs& a [[buffer(5)]],
                         uint i [[thread_position_in_grid]]) {
  if (i >= a.M * a.topk) return;
  const uint e = topi[i];
  const uint slot = first_tile[e] * 16 + atomic_fetch_add_explicit(&fill[e], 1u, memory_order_relaxed);
  tile_rows[slot] = i / a.topk;
  assign_pos[i] = slot;
}

kernel void zero_u32(device uint* v [[buffer(0)]], uint i [[thread_position_in_grid]]) { v[i] = 0; }

// whole words, unlike copy_rows' floats (small integers are denormal floats and may flush)
kernel void copy_u32(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]],
                     constant uint& dst0 [[buffer(2)]], uint i [[thread_position_in_grid]]) { dst[dst0 + i] = src[i]; }

// ------------------------------------------------------------------ exact lm_head pruning (DANKATTN_LM_PRUNE)
// The sampler reads only each row's top K <= 64 logits (greedy: the argmax and the runner-up for amax_m). A W8
// shadow head gives yh with a certified bound |y_n - yh_n| <= c_n * ||x||_2 (c_n = ||W16_n - Wq_n||_2 plus a
// rounding margin, built at load). tau = K-th largest (yh - e); every token with yh + e < tau has an exact logit
// below the K-th largest exact candidate, so only candidates (yh + e >= tau) are recomputed, with the head's own
// mm2 kernel on gathered fragments (each row keeps its column position), and every other logit is -inf. The top-K
// set, its values, top-p, the Gumbel pick, the argmax and amax_m are then bit-identical to the full head.
constant uint LPCH = 8192;
struct LpArgs {
  uint M, N, KS;       // rows, vocab, k-steps (K / 32)
  uint cap;            // gathered fragments (32 rows each)
  uint gx, gy, gz;     // full-head grid, dispatched indirectly when the candidates overflow cap
  uint per_row;        // K from RowSamp[row]
  float temp;
  uint top_k;
};
static inline uint lp_k(constant LpArgs& a, constant RowSamp* rs, uint row) {
  float t = a.temp;
  uint k = a.top_k;
  if (a.per_row) { t = rs[row].temp; k = rs[row].top_k; }
  if (t <= 0.0f) return 2u;
  return max(2u, min(k ? k : 64u, 64u));
}
// ||x_row||_2 of the head's left operand (16-row block 0 fragments, element i of lane l of k-step ks at
// X[(ks * 32 + l) * 16 + i], row ((l >> 1) & 3) + 4 (l >> 4) + 8 ((i >> 2) & 1)), rounded up
static inline float lp_xnorm(device const act_t* X, uint KS, uint m, ushort tid, ushort ntid, ushort sg, ushort lane,
                             threadgroup float* tmp) {
  float s = 0.0f;
  for (uint j = tid; j < KS * 32; j += ntid) {
    const uint ks = j >> 5, r = j & 31, ii = r >> 2;
    const uint l = (r & 1) | ((m & 3) << 1) | (((r >> 1) & 1) << 3) | (((m >> 2) & 1) << 4);
    const uint i = (ii & 3) | (((m >> 3) & 1) << 2) | ((ii >> 2) << 3);
    const float v = float(X[(ks * 32 + l) * 16 + i]);
    s = fma(v, v, s);
  }
  s = simd_sum(s);
  if (lane == 0) tmp[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f;
  for (uint i = 0; i < uint(ntid) / 32; i++) t += tmp[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return sqrt(t) * (1.0f + 1.0f / 2048.0f);
}
#define LP_TG_ARGS                                                                                         \
  uint2 g [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],                   \
      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],             \
      uint2 tptg [[threads_per_threadgroup]]
// radix select of the K-th largest of KEY(n) over n in [n0, n1) (whole threadgroup); returns the key, need = ties
#define LP_SELECT(n0, n1, KEY, K, out_thr, out_need)                                                       \
  {                                                                                                        \
    uint prefix = 0, mask = 0, need = (K);                                                                 \
    for (int shift = 24; shift >= 0; shift -= 8) {                                                         \
      if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);                          \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                                     \
      for (uint n = (n0) + tid; n < (n1); n += ntid) {                                                     \
        const uint kk = KEY;                                                                               \
        if ((kk & mask) == prefix) atomic_fetch_add_explicit(&hist[(kk >> shift) & 255u], 1u, memory_order_relaxed); \
      }                                                                                                    \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                                     \
      if (tid == 0) {                                                                                      \
        uint cum = 0, d = 0;                                                                               \
        for (int i = 255; i >= 0; i--) {                                                                   \
          const uint hc = atomic_load_explicit(&hist[i], memory_order_relaxed);                            \
          if (cum + hc >= need) { d = uint(i); break; }                                                    \
          cum += hc;                                                                                       \
        }                                                                                                  \
        bcast[0] = d;                                                                                      \
        bcast[1] = need - cum;                                                                             \
      }                                                                                                    \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                                     \
      prefix |= bcast[0] << shift;                                                                         \
      mask |= 255u << shift;                                                                               \
      need = bcast[1];                                                                                     \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                                     \
    }                                                                                                      \
    out_thr = prefix;                                                                                      \
    out_need = need;                                                                                       \
  }

// grid (chunks of LPCH, rows): per 256-token segment (one simdgroup, 8 consecutive tokens per lane) the largest
// lower- and upper-bound keys -> seg[row][2 * (chunk * 32 + sg) + {0, 1}]; logits -> -inf. tau' = K-th largest
// segment maximum <= tau (the K largest segment maxima are K distinct tokens), so candidates {yh + e >= tau'}
// still hold the exact top K, and tau' = tau whenever the top K sit in distinct segments (64 of 992: nearly always).
kernel void lp_chunk(device const float* yh [[buffer(0)]], device const act_t* X [[buffer(1)]],
                     device const float* cs [[buffer(2)]], device float* lg [[buffer(3)]], device uint* seg [[buffer(4)]],
                     constant LpArgs& a [[buffer(5)]], constant RowSamp* rs [[buffer(6)]], device float* xno [[buffer(7)]],
                     LP_TG_ARGS) {
  const ushort ntid = ushort(tptg.x);
  threadgroup float tmp[32];
  const uint chunk = g.x, row = g.y, nch = (a.N + LPCH - 1) / LPCH;
  const float xn = lp_xnorm(X, a.KS, row, tid, ntid, sg, lane, tmp);
  if (chunk == 0 && tid == 0) xno[row] = xn;
  device const float* yr = yh + size_t(row) * a.N;
  device float* lr = lg + size_t(row) * a.N;
  const uint n0 = chunk * LPCH + uint(tid) * 8, n1 = min(a.N, n0 + 8);
  uint klo = 0, khi = 0;
  for (uint n = n0; n < n1; n++) {
    lr[n] = -INFINITY;
    klo = max(klo, fkey(fma(-cs[n], xn, yr[n])));
    khi = max(khi, fkey(fma(cs[n], xn, yr[n])));
  }
  klo = simd_max(klo);
  khi = simd_max(khi);
  if (lane == 0) {
    device uint* o = seg + (size_t(row) * nch * 32 + chunk * 32 + sg) * 2;
    o[0] = klo;
    o[1] = khi;
  }
}

// grid (chunks, rows): tau' = K-th largest segment maximum of the row; mark tokens with an upper bound >= tau'
// (a segment whose largest upper bound is below tau' is skipped)
kernel void lp_mark(device const float* yh [[buffer(0)]], device const float* xno [[buffer(1)]],
                    device const float* cs [[buffer(2)]], device atomic_uint* bits [[buffer(3)]],
                    device const uint* seg [[buffer(4)]], constant LpArgs& a [[buffer(5)]], constant RowSamp* rs [[buffer(6)]],
                    LP_TG_ARGS) {
  const ushort ntid = ushort(tptg.x);
  threadgroup atomic_uint hist[256];
  threadgroup uint bcast[2];
  const uint chunk = g.x, row = g.y, nch = (a.N + LPCH - 1) / LPCH, NS = nch * 32;
  const float xn = xno[row];
  device const uint* sr = seg + size_t(row) * NS * 2;
  uint thr;
#ifdef LP_TOP2
  // One segment per thread. Drop exactly one winning lane at each level
  // so duplicate maxima count twice, just as in the radix selection.
  threadgroup uint2 leaders[32];
  if (ntid == 1024 && NS <= ntid && lp_k(a, rs, row) == 2u) {
    const uint key = tid < NS ? sr[2 * tid] : 0u;
    const uint hi = simd_max(key);
    const uint win = simd_min(key == hi ? uint(lane) : 32u);
    const uint next = simd_max(lane == win ? 0u : key);
    if (lane == 0) leaders[sg] = uint2(hi, next);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each SIMD group independently merges the same 32 pairs.
    const uint2 pair = leaders[lane];
    const uint best = simd_max(pair.x);
    const uint first = simd_min(pair.x == best ? uint(lane) : 32u);
    thr = simd_max(lane == first ? pair.y : pair.x);
  } else
#endif
  {
    uint need;
    LP_SELECT(0u, NS, sr[2 * n], lp_k(a, rs, row), thr, need)
    (void)need;
  }
  if (sr[2 * (chunk * 32 + sg) + 1] < thr) return;  // this simdgroup's segment cannot reach tau' (no barriers follow)
  const float tau = fkey_inv(thr);
  device const float* yr = yh + size_t(row) * a.N;
  const uint n0 = chunk * LPCH + uint(tid) * 8, n1 = min(a.N, n0 + 8);
  for (uint n = n0; n < n1; n++)
    if (fma(cs[n], xn, yr[n]) >= tau) atomic_fetch_or_explicit(&bits[n >> 5], 1u << (n & 31u), memory_order_relaxed);
}

// one threadgroup: candidate union -> slots, bucketed by column (n & 31) so each row keeps its fragment column;
// ctl: [0] fragments used, [1] overflow, [2] candidates, [3] largest bucket, [4..6] fallback grid, [8..] totals
kernel void lp_bucket(device atomic_uint* bits [[buffer(0)]], device uint* slot [[buffer(1)]], device uint* ctl [[buffer(2)]],
                      constant LpArgs& a [[buffer(3)]], ushort tid [[thread_index_in_threadgroup]],
                      ushort ntid [[threads_per_threadgroup]]) {
  threadgroup atomic_uint bc[32];
  if (tid < 32) atomic_store_explicit(&bc[tid], 0u, memory_order_relaxed);
  for (uint i = tid; i < a.cap * 32; i += ntid) slot[i] = 0xFFFFFFFFu;
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  const uint NW = (a.N + 31) / 32;
  for (uint w = tid; w < NW; w += ntid) {
    uint v = atomic_load_explicit(&bits[w], memory_order_relaxed);
    if (!v) continue;
    atomic_store_explicit(&bits[w], 0u, memory_order_relaxed);
    while (v) {
      const uint b = ctz(v);
      v &= v - 1u;
      const uint s = atomic_fetch_add_explicit(&bc[b], 1u, memory_order_relaxed);
      if (s < a.cap) slot[s * 32 + b] = w * 32 + b;
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint mx = 0, tot = 0;
    for (uint b = 0; b < 32; b++) {
      const uint c = atomic_load_explicit(&bc[b], memory_order_relaxed);
      mx = max(mx, c);
      tot += c;
    }
    const uint over = mx > a.cap ? 1u : 0u;
    ctl[0] = min(mx, a.cap);
    ctl[1] = over;
    ctl[2] = tot;
    ctl[3] = mx;
    ctl[4] = over ? a.gx : 0u;
    ctl[5] = a.gy;
    ctl[6] = a.gz;
    ctl[8] += 1u;
    ctl[9] += tot;
    ctl[10] = max(ctl[10], tot);
    ctl[11] += over;
    ctl[12] = max(ctl[12], mx);
  }
}

// grid (cap fragments, k-steps) x 32 lanes: copy each slot's row (same column) into the scratch fragments
kernel void lp_gather(device const uint2* W [[buffer(0)]], device uint2* Wd [[buffer(1)]], device const uint* slot [[buffer(2)]],
                      device const uint* ctl [[buffer(3)]], constant LpArgs& a [[buffer(4)]],
                      uint2 g [[threadgroup_position_in_grid]], ushort l [[thread_index_in_threadgroup]]) {
  const uint f = g.x, ks = g.y;
  if (ctl[1] != 0u || f >= ctl[0]) return;
  const size_t db = (size_t(f * a.KS + ks) * 32 + l) * 8;
  for (uint q = 0; q < 4; q++) {  // lane l holds columns ((l >> 1) & 3) + 4 (l >> 4) + 8 q: elements 4q.. and 16 + 4q..
    const uint c = ((l >> 1) & 3u) + 4u * (l >> 4) + 8u * q;
    const uint r = slot[f * 32 + c];
    uint2 v0 = uint2(0), v1 = uint2(0);
    if (r != 0xFFFFFFFFu) {
      const size_t sb = (size_t((r >> 5) * a.KS + ks) * 32 + l) * 8;
      v0 = W[sb + q];
      v1 = W[sb + 4 + q];
    }
    Wd[db + q] = v0;
    Wd[db + 4 + q] = v1;
  }
}

// grid (cap fragments) x 32 columns: exact candidate logits into the -inf row
kernel void lp_scatter(device const float* yc [[buffer(0)]], device float* lg [[buffer(1)]], device const uint* slot [[buffer(2)]],
                       device const uint* ctl [[buffer(3)]], constant LpArgs& a [[buffer(4)]],
                       uint f [[threadgroup_position_in_grid]], ushort c [[thread_index_in_threadgroup]]) {
  if (ctl[1] != 0u || f >= ctl[0]) return;
  const uint r = slot[f * 32 + c];
  if (r == 0xFFFFFFFFu) return;
  const uint NC = a.cap * 32;
  for (uint m = 0; m < a.M; m++) lg[size_t(m) * a.N + r] = yc[size_t(m) * NC + f * 32 + c];
}

// One group per row after the indirect fallback. Slots are unique but
// unordered, so break ties by token ID even within a single thread.
kernel void lp_scatter_max(device const float* yc [[buffer(0)]], device float* lg [[buffer(1)]],
                           device const uint* slot [[buffer(2)]], device const uint* ctl [[buffer(3)]],
                           constant LpArgs& a [[buffer(4)]], device uint* out [[buffer(5)]],
                           device float* outv [[buffer(6)]], device float* outm [[buffer(7)]], TGARGS) {
  threadgroup float tv[32], ts[32];
  threadgroup uint ti[32];
  float best = -INFINITY, sec = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  const bool full = ctl[1] != 0u;
  const uint count = full ? a.N : ctl[0] * 32;
  for (uint i = tid; i < count; i += ntid) {
    const uint n = full ? i : slot[i];
    if (n == 0xFFFFFFFFu) continue;
    float v;
    if (full) {
      v = psum(lg, 1u, a.M, a.N, row, n);
    } else {
      const float raw = yc[size_t(row) * a.cap * 32 + i];
      lg[size_t(row) * a.N + n] = raw;
      v = 0.0f + raw;  // psum with split = 1
    }
    if (v > best || (bi != 0xFFFFFFFFu && v == best && n < bi)) {
      sec = best;
      best = v;
      bi = n;
    } else if (v > sec) sec = v;
  }
  finish_argmax(best, sec, bi, row, tid, sg, lane, ntid, tv, ti, ts, out, outv, outm);
}

// test mode (DANKATTN_LM_PRUNE=2): ref = the full head's logits, refi = its [amax_i | amax_m | amax_v] (after sampling).
// st: [0] bound violations, [1] candidate bits differ, [2] token differs, [3] amax_m differs, [4] rows, [5] amax_v
// differs, [6] max |y - yh| / bound in 1e-6
kernel void lp_check(device const float* lg [[buffer(0)]], device const float* ref [[buffer(1)]], device const float* yh [[buffer(2)]],
                     device const float* cs [[buffer(3)]], device const float* xno [[buffer(4)]], device atomic_uint* st [[buffer(5)]],
                     constant LpArgs& a [[buffer(6)]], device const uint* refi [[buffer(7)]], device const uint* ai [[buffer(8)]],
                     device const uint* am [[buffer(9)]], device const uint* av [[buffer(10)]], uint2 p [[thread_position_in_grid]]) {
  const uint n = p.x, row = p.y;
  if (n >= a.N) return;
  const size_t o = size_t(row) * a.N + n;
  const float y = ref[o], e = cs[n] * xno[row];
  if (fabs(y - yh[o]) > e) atomic_fetch_add_explicit(&st[0], 1u, memory_order_relaxed);
  if (e > 0.0f) atomic_fetch_max_explicit(&st[6], uint(min(fabs(y - yh[o]) / e, 4000.0f) * 1e6f), memory_order_relaxed);
  if (isfinite(lg[o]) && as_type<uint>(lg[o]) != as_type<uint>(y)) atomic_fetch_add_explicit(&st[1], 1u, memory_order_relaxed);
  if (n == 0) {
    atomic_fetch_add_explicit(&st[4], 1u, memory_order_relaxed);
    if (ai[row] != refi[row]) atomic_fetch_add_explicit(&st[2], 1u, memory_order_relaxed);
    if (am[row] != refi[a.M + row]) atomic_fetch_add_explicit(&st[3], 1u, memory_order_relaxed);
    if (av[row] != refi[2 * a.M + row]) atomic_fetch_add_explicit(&st[5], 1u, memory_order_relaxed);
  }
}
