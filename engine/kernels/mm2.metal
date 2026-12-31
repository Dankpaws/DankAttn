// mm2: register-direct W4/W8 x bf16 matmul for M <= 16 * TILES rows, two-level split-K.
//
// A threadgroup of SG simdgroups owns one 32-wide output fragment and one of `ksplit`
// K ranges; its simdgroups take consecutive group-aligned slices of that range. Slices
// are reduced in threadgroup memory in simdgroup order, then the ksplit threadgroup
// partials in split order by whichever threadgroup arrives last. Both orders are fixed
// per tensor (never by M or timing), so a row's bits are the same at every M.
//
// Weights: converter layout (convert/layout.py). Activations: bf16 left-operand frags.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#ifndef DANKATTN_ACT_T
#define DANKATTN_ACT_T
#ifdef ACT_FP16
typedef half act_t;
typedef half2 act2_t;
typedef half4 act4_t;
#else
typedef bfloat act_t;
typedef bfloat2 act2_t;
typedef bfloat4 act4_t;
#endif
#endif

#ifndef WBITS
#define WBITS 4
#endif
#ifndef GS
#define GS 128
#endif
#if WBITS == 2 || WBITS == 20
#define WLOAD uint2
#define WV 1            // uint2 per lane per k-step (8 B = 32 x 2-bit codes)
#elif WBITS == 3
#define WLOAD uint
#define WV 3            // uint per lane per k-step (12 B = 8 B lo2 + 4 B hi1)
#elif WBITS == 6
#define WLOAD uint2
#define WV 3            // uint2 per lane per k-step (24 B = 16 B lo4 + 8 B hi2)
#elif WBITS == 40 || WBITS == 41  // NVFP4 (40, GS=16 in-unpack) / MXFP4 (41, GS=32 group-scaled)
#define WLOAD uint4
#define WV 1            // uint4 per lane per k-step (16 B = 32 E2M1 nibbles)
#elif WBITS == 80       // MXFP8 (E4M3FN, GS=32, f16 power-of-two scales)
#define WLOAD uint4
#define WV 2            // uint4 per lane per k-step (32 B = 32 FP8 bytes)
#else
#define WLOAD uint4
#define WV (WBITS / 4)  // uint4 per lane per k-step
#endif
#ifndef XMODE
#define XMODE 0         // 0: bf16 frags; 1: f32 rows, silu(x / xdiv); 2: f32 rows [gate | up], silu(g) * u
#endif
#ifndef PF
#define PF 1            // k-steps of weights in flight per simdgroup
#endif

static inline float xsilu(float x) { return x / (1.0f + exp(-x)); }

#if WBITS == 2
constant float W2_LUT[4] = {-1.0f, -0.2998f, 0.2998f, 1.0f};
#elif WBITS == 20
constant float W2_LUT[4] = {-1.0f, -0.33333334f, 0.33333334f, 1.0f};
#elif WBITS == 40 || WBITS == 41
constant float E2M1_LUT[16] = {
  0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
  -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
#elif WBITS == 80
static inline float decode_fp8_e4m3(uint b) {
  const uint s = (b >> 7) & 1u, e = (b >> 3) & 15u, m = b & 7u;
  const float v = (e == 0u) ? (float(m) * (1.0f / 512.0f)) : ldexp(1.0f + float(m) * 0.125f, int(e) - 7);
  return s ? -v : v;
}
#endif

#if WBITS == 2 || WBITS == 20
#define W2_BF_LO ((WBITS == 2) ? act_t(0.2998046875f) : act_t(0.33333334f))
#define W2_BF_V(c) ((c) == 0 ? act_t(-1.0f) : (c) == 1 ? -W2_BF_LO : (c) == 2 ? W2_BF_LO : act_t(1.0f))
#define W2_BF_E(b) act4_t(W2_BF_V((b)&3), W2_BF_V(((b)>>2)&3), W2_BF_V(((b)>>4)&3), W2_BF_V(((b)>>6)&3))
#define W2_BF_R4(b) W2_BF_E(b), W2_BF_E((b)+1), W2_BF_E((b)+2), W2_BF_E((b)+3)
#define W2_BF_R16(b) W2_BF_R4(b), W2_BF_R4((b)+4), W2_BF_R4((b)+8), W2_BF_R4((b)+12)
#define W2_BF_R64(b) W2_BF_R16(b), W2_BF_R16((b)+16), W2_BF_R16((b)+32), W2_BF_R16((b)+48)
constant act4_t W2_LUT256_BF[256] = { W2_BF_R64(0), W2_BF_R64(64), W2_BF_R64(128), W2_BF_R64(192) };
#undef W2_BF_R64
#undef W2_BF_R16
#undef W2_BF_R4
#undef W2_BF_E
#undef W2_BF_V
#undef W2_BF_LO
#elif WBITS == 4
#define W4_BF_E(b) act2_t(act_t(int((b)&15) - 8), act_t(int(((b)>>4)&15) - 8))
#define W4_BF_R4(b) W4_BF_E(b), W4_BF_E((b)+1), W4_BF_E((b)+2), W4_BF_E((b)+3)
#define W4_BF_R16(b) W4_BF_R4(b), W4_BF_R4((b)+4), W4_BF_R4((b)+8), W4_BF_R4((b)+12)
#define W4_BF_R64(b) W4_BF_R16(b), W4_BF_R16((b)+16), W4_BF_R16((b)+32), W4_BF_R16((b)+48)
constant act2_t W4_LUT256_BF[256] = { W4_BF_R64(0), W4_BF_R64(64), W4_BF_R64(128), W4_BF_R64(192) };
#undef W4_BF_R64
#undef W4_BF_R16
#undef W4_BF_R4
#undef W4_BF_E
#endif

#if defined(NC_PREFILL) && WBITS == 80
// Exact BF16 bits for E4M3. The first eight magnitudes are m/512,
// then the bias changes by 120 and the mantissa moves left four bits.
// Keep code 127 at 480 as in decode_fp8_e4m3, and preserve negative zero.
#define NC_E8(b) b, b+16, b+32, b+48, b+64, b+80, b+96, b+112
#define NC_E32(b) NC_E8(b), NC_E8(b+128), NC_E8(b+256), NC_E8(b+384)
#define NC_MAG(s) s, s+0x3b00, s+0x3b80, s+0x3bc0, s+0x3c00, s+0x3c20, s+0x3c40, s+0x3c60, \
    NC_E8(s+0x3c80), NC_E8(s+0x3d00), NC_E8(s+0x3d80), \
    NC_E32(s+0x3e00), NC_E32(s+0x4000), NC_E32(s+0x4200)
constant ushort nc_e4m3_bits[256] = { NC_MAG(0), NC_MAG(0x8000) };
#undef NC_MAG
#undef NC_E32
#undef NC_E8
#elif defined(NC_PREFILL) && WBITS == 41
// One BF16 pair per packed byte, low nibble first. The two halves
// of each word occupy separate quartets in the matrix operand.
#define NC_P(a, b) act2_t(act_t(a), act_t(b))
#define NC_PAIR(h) NC_P(0.0f,h), NC_P(0.5f,h), NC_P(1.0f,h), NC_P(1.5f,h), \
    NC_P(2.0f,h), NC_P(3.0f,h), NC_P(4.0f,h), NC_P(6.0f,h), \
    NC_P(-0.0f,h), NC_P(-0.5f,h), NC_P(-1.0f,h), NC_P(-1.5f,h), \
    NC_P(-2.0f,h), NC_P(-3.0f,h), NC_P(-4.0f,h), NC_P(-6.0f,h)
constant act2_t nc_e2m1_pairs[256] = {
  NC_PAIR(0.0f), NC_PAIR(0.5f), NC_PAIR(1.0f), NC_PAIR(1.5f),
  NC_PAIR(2.0f), NC_PAIR(3.0f), NC_PAIR(4.0f), NC_PAIR(6.0f),
  NC_PAIR(-0.0f), NC_PAIR(-0.5f), NC_PAIR(-1.0f), NC_PAIR(-1.5f),
  NC_PAIR(-2.0f), NC_PAIR(-3.0f), NC_PAIR(-4.0f), NC_PAIR(-6.0f)
};
#undef NC_PAIR
#undef NC_P
#endif

// Unpack one lane's k-step of W4 / W6 / W8 / NVFP4(40) / MXFP8(80) weights into 32 bfloats.
// For NVFP4 (WBITS == 40), sp0/sp1 are the two GS=16 half scale slabs for this 32-wide k-step
// and nbase = ((l >> 1) & 3) + 4 * (l >> 4) is this lane's base output column in 0..7.
template<typename Dst>
static inline void unpack_w(thread const WLOAD* v, thread Dst& out,
                            device const half* sp0 = nullptr, device const half* sp1 = nullptr,
                            ushort nbase = 0) {
#if WBITS == 2 || WBITS == 20
  const uint w2[2] = {v[0].x, v[0].y};
#pragma clang loop unroll(full)
  for (int j = 0; j < 2; j++) {
    const uint x = w2[j];
    const act4_t b0 = W2_LUT256_BF[x & 255u];
    const act4_t b1 = W2_LUT256_BF[(x >> 8) & 255u];
    const act4_t b2 = W2_LUT256_BF[(x >> 16) & 255u];
    const act4_t b3 = W2_LUT256_BF[x >> 24];
    out[16 * j + 0] = b0.x; out[16 * j + 1] = b0.y; out[16 * j + 2] = b0.z; out[16 * j + 3] = b0.w;
    out[16 * j + 4] = b1.x; out[16 * j + 5] = b1.y; out[16 * j + 6] = b1.z; out[16 * j + 7] = b1.w;
    out[16 * j + 8] = b2.x; out[16 * j + 9] = b2.y; out[16 * j + 10] = b2.z; out[16 * j + 11] = b2.w;
    out[16 * j + 12] = b3.x; out[16 * j + 13] = b3.y; out[16 * j + 14] = b3.z; out[16 * j + 15] = b3.w;
  }
#elif WBITS == 3
  const uint lo2[2] = {v[0], v[1]};
  const uint hi1 = v[2];
#pragma clang loop unroll(full)
  for (int j = 0; j < 2; j++) {
    const uint lw = lo2[j];
    const uint hw = hi1 >> (16 * j);
#pragma clang loop unroll(full)
    for (int i = 0; i < 16; i++) {
      out[16 * j + i] = act_t(float(int(((lw >> (2 * i)) & 3u) | (((hw >> i) & 1u) << 2)) - 4));
    }
  }
#elif WBITS == 4
  const uint w4[4] = {v[0].x, v[0].y, v[0].z, v[0].w};
#pragma clang loop unroll(full)
  for (int j = 0; j < 4; j++) {
    const uint x = w4[j];
#if defined(H4_W4_BIAS)
    // A BF16 value in [128, 143] has unit spacing. Insert a code
    // directly into its mantissa and subtract the signed-zero point.
#if H4_W4_BIAS == 1
    const ushort4 bytes = ushort4(as_type<uchar4>(x));
    const bfloat4 lo = as_type<bfloat4>((bytes & ushort4(15)) | ushort4(0x4300)) - bfloat(136);
    const bfloat4 hi = as_type<bfloat4>((bytes >> 4) | ushort4(0x4300)) - bfloat(136);
    for (uint i = 0; i < 4; i++) {
      out[8*j+i] = act_t(lo[i]);
      out[8*j+i+4] = act_t(hi[i]);
    }
#elif H4_W4_BIAS == 2
    for (uint k = 0; k < 4; ++k) {
      const uint bits = ((x >> (k*4)) & 0x000f000fu) | 0x43004300u;
      const bfloat2 w = as_type<bfloat2>(bits) - bfloat(136);
      const uint lane = 8*j + (k>>1) + ((k&1)<<2);
      out[lane] = act_t(w.x);
      out[lane+2] = act_t(w.y);
    }
#else
    const ushort4 bytes = ushort4(as_type<uchar4>(x));
    const half4 lo = as_type<half4>((bytes & ushort4(15)) | ushort4(0x6400)) - half(1032);
    const half4 hi = as_type<half4>((bytes >> 4) | ushort4(0x6400)) - half(1032);
    for (uint i = 0; i < 4; i++) {
      out[8*j+i] = act_t(lo[i]);
      out[8*j+i+4] = act_t(hi[i]);
    }
#endif
#elif defined(EXPERT_ROWS) || defined(HY4_DIRECT_W4)
    // Four low nibbles, then four high nibbles. All codes are exact
    // integers in [-8,7] in either activation type. Avoid 16 LUT reads.
    const uchar4 bytes = as_type<uchar4>(x);
    const int4 lo = int4(bytes & uchar4(15)) - 8;
    const int4 hi = int4(bytes >> 4) - 8;
    for (int i = 0; i < 4; i++) {
      out[8 * j + i] = act_t(float(lo[i]));
      out[8 * j + 4 + i] = act_t(float(hi[i]));
    }
#else
    const act2_t b0 = W4_LUT256_BF[x & 255u];
    const act2_t b1 = W4_LUT256_BF[(x >> 8) & 255u];
    const act2_t b2 = W4_LUT256_BF[(x >> 16) & 255u];
    const act2_t b3 = W4_LUT256_BF[x >> 24];
    out[8 * j + 0] = b0.x; out[8 * j + 4] = b0.y;
    out[8 * j + 1] = b1.x; out[8 * j + 5] = b1.y;
    out[8 * j + 2] = b2.x; out[8 * j + 6] = b2.y;
    out[8 * j + 3] = b3.x; out[8 * j + 7] = b3.y;
#endif
  }
#elif WBITS == 41
  const uint w4[4] = {v[0].x, v[0].y, v[0].z, v[0].w};
#pragma clang loop unroll(full)
  for (int j = 0; j < 4; j++)
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) {
#ifdef NC_PREFILL
      const act2_t pair = nc_e2m1_pairs[(w4[j] >> (8 * i)) & 255u];
      out[8 * j + i] = pair.x;
      out[8 * j + 4 + i] = pair.y;
#else
      out[8 * j + i] = act_t(E2M1_LUT[(w4[j] >> (8 * i)) & 15u]);
      out[8 * j + 4 + i] = act_t(E2M1_LUT[(w4[j] >> (8 * i + 4)) & 15u]);
#endif
    }
#elif WBITS == 40
  const uint w4[4] = {v[0].x, v[0].y, v[0].z, v[0].w};
  const float sc[2][4] = {
    {float(sp0[nbase]), float(sp0[nbase + 8]), float(sp0[nbase + 16]), float(sp0[nbase + 24])},
    {float(sp1[nbase]), float(sp1[nbase + 8]), float(sp1[nbase + 16]), float(sp1[nbase + 24])}
  };
#pragma clang loop unroll(full)
  for (int j = 0; j < 4; j++) {
    const int kh = j >> 1, g0 = (j & 1) << 1;
    const float s_lo = sc[kh][g0], s_hi = sc[kh][g0 + 1];
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) {
      out[8 * j + i] = act_t(E2M1_LUT[(w4[j] >> (8 * i)) & 15u] * s_lo);
      out[8 * j + 4 + i] = act_t(E2M1_LUT[(w4[j] >> (8 * i + 4)) & 15u] * s_hi);
    }
  }
#elif WBITS == 6
  const uint w4[4] = {v[0].x, v[0].y, v[1].x, v[1].y};
  const uint h2[2] = {v[2].x, v[2].y};
#pragma clang loop unroll(full)
  for (int j = 0; j < 4; j++) {
    const uint hw = h2[j >> 1] >> (16 * (j & 1));
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) {
      out[8 * j + i] = act_t(float(int(((w4[j] >> (8 * i)) & 15u) | (((hw >> (2 * i)) & 3u) << 4)) - 32));
      out[8 * j + 4 + i] = act_t(float(int(((w4[j] >> (8 * i + 4)) & 15u) | (((hw >> (2 * i + 8)) & 3u) << 4)) - 32));
    }
  }
#elif WBITS == 16
#pragma clang loop unroll(full)
  for (int j = 0; j < 4; j++) {
    const half4 h0 = as_type<half4>(v[j].xy), h1 = as_type<half4>(v[j].zw);
    out[8 * j + 0] = act_t(h0.x); out[8 * j + 1] = act_t(h0.y);
    out[8 * j + 2] = act_t(h0.z); out[8 * j + 3] = act_t(h0.w);
    out[8 * j + 4] = act_t(h1.x); out[8 * j + 5] = act_t(h1.y);
    out[8 * j + 6] = act_t(h1.z); out[8 * j + 7] = act_t(h1.w);
  }
#elif WBITS == 80
  const uint w8[8] = {v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w};
#pragma clang loop unroll(full)
  for (int j = 0; j < 8; j++)
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) out[4 * j + i] = act_t(decode_fp8_e4m3((w8[j] >> (8 * i)) & 255u));
#else
  const uint w8[8] = {v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w};
#pragma clang loop unroll(full)
  for (int j = 0; j < 8; j++) {
    const float4 f4 = float4(as_type<char4>(w8[j]));
    out[4 * j + 0] = act_t(f4.x); out[4 * j + 1] = act_t(f4.y);
    out[4 * j + 2] = act_t(f4.z); out[4 * j + 3] = act_t(f4.w);
  }
#endif
}

struct MmArgs {
  uint N, K, M;
  uint ksplit;            // threadgroup-level K splits
  uint wstride, sstride;  // grouped: per expert, uint4 / half
  uint xstride;           // grouped: per slot, uint4 (0: shared input)
  uint pstride;           // grouped: per slot, floats of partials
  uint ystride;           // grouped: per slot, floats of output
  uint sgs;               // simdgroups per fragment (K slices); the threadgroup holds nsg / sgs fragments
  uint ldx;               // XMODE 1/2: floats per input row (XMODE 2: up half starts at K)
  float xdiv;             // XMODE 1 divisor
  uint psplit;            // floats between split slabs of the partials
  // epilogue (EPI): 1 hc down -> silu(y / xdiv) frag for n < R; 2 hc up (streams interleaved
  // by 8) -> x = mean_s sigmoid(y) * hn, f32 and frag; 3 expert gate|up (interleaved by 16)
  // -> silu(g) * u frag per slot
  uint R, H, HC;
  // ride-along prefetch (ungrouped mm2 only): threadgroups with z >= pf_z0 do no matmul work;
  // each thread reads 16 uint4 of the NEXT op's weights (RAW) so that op finds them in cache.
  uint pf_z0, pf_gx, pf_gy, pf_tpt, pf_n;  // first prefetch z, grid x/y, threads per tg, uint4 in range
  // ksplit > 1 without atomics: red 1 = store this split's partials and stop; red 2 = the
  // follow-up dispatch (one simdgroup per fragment) that sums them in split order + epilogue
  uint red;
  uint rm;   // GROUPED decode: store / post-process only the routed rows (rmask from moe_route)
};

#include "common.metal"
#include "mm2_epilogues.metal"

// TILES (1, 2 or 4): 16-row tiles per threadgroup that share every unpacked weight operand, so a
// step of up to 16 * TILES rows reads each weight once. Tile t is rows 16t.. of this threadgroup's
// rows; its arithmetic (and so its bits) is that of the same 16 rows with TILES 1.
#ifndef TILES
#define TILES 1
#endif
#if TILES > 1 && defined(GATHER)
#error "GATHER tiles are gathered rows; TILES applies to decode/verify rows only"
#endif

kernel void mm2(device const WLOAD* W [[buffer(0)]], device const half* S [[buffer(1)]],
                device const uint4* X [[buffer(2)]], device float* P [[buffer(3)]],
                device float* Y [[buffer(4)]], constant MmArgs& a [[buffer(5)]],
                device const uint* slots [[buffer(6)]], device const uint* nslots [[buffer(7)]],
                device atomic_uint* cnt [[buffer(8)]],
                device act_t* E0 [[buffer(9)]], device const float* E1 [[buffer(10)]], device float* E2 [[buffer(11)]],
                threadgroup float* red [[threadgroup(0)]],  // [TILES][simdgroups][16][32], sized by the host
                uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                ushort nsg [[simdgroups_per_threadgroup]], ushort l [[thread_index_in_simdgroup]],
#if EPI == 4
                device float* e3_buf [[buffer(12)]],
                device float* e4_buf [[buffer(13)]], device float* e5_buf [[buffer(14)]],
#else
                device const uint* trows [[buffer(12)]],    // GATHER: tile rows (16 per tile)
                device const uint4* RAW [[buffer(13)]], device uint* pfsink [[buffer(14)]],
#endif
                device const uint* rmask [[buffer(15)]]) {
#if !defined(GROUPED) && EPI != 4 && !defined(ONE_K)
  if (tg.z >= a.pf_z0) {
    const uint i = (((tg.z - a.pf_z0) * a.pf_gy + tg.y) * a.pf_gx + tg.x) * a.pf_tpt + uint(sg) * 32 + l;
    const uint b = i * 16;
    if (b >= a.pf_n) return;
    uint4 s = uint4(0);
    for (uint j = 0; j < 16; j++) s += RAW[b + j];
    if (s.x == 0xFFFFFFFFu && s.y == 0x9E3779B9u) pfsink[0] = s.z;  // keeps the reads alive; scratch buffer only
    return;
  }
#endif
#ifdef ONE_K
  constexpr uint width = ONE_K, slices = ONE_SG, splits = ONE_SP;
#else
  const uint width = a.K, slices = a.sgs, splits = a.ksplit;
#endif
  const ushort nft = nsg / slices, fl = sg / slices;   // fragments per threadgroup, this simdgroup's fragment
#if defined(ONE_K) && ONE_SP > 1
  const uint nf = tg.y * nft + fl, split = tg.x;
#else
  const uint nf = tg.x * nft + fl, split = tg.y;
#endif
  const ushort sl = sg % slices;                      // this simdgroup's slice of the fragment
  uint Mloc[TILES];  // rows of each 16-row tile
  const uint KF = (width / 32) * 64;                   // uint4 per 16-row block of a bf16 frag
#ifdef GROUPED
  if (tg.z >= nslots[0]) return;
  {
    const uint e = slots[tg.z];
    W += size_t(e) * a.wstride;
    S += size_t(e) * a.sstride;
#ifndef GATHER
    X += size_t(tg.z) * a.xstride;
#endif
    P += size_t(tg.z) * a.pstride;
#ifndef H4_QFRAG
    Y += size_t(tg.z) * a.ystride;
#endif
    cnt += tg.z * (a.N / 32);
#if EPI != 5
    E0 += size_t(tg.z) * 16 * TILES * a.R;
#endif
  }
  const uint row0 = 0;
  for (uint t = 0; t < TILES; t++) Mloc[t] = TILES == 1 ? a.M : (a.M > 16 * t ? min(16u, a.M - 16 * t) : 0u);
#else
  // row blocks: tg.z picks 16 * TILES rows; their outputs, partials and counters are disjoint
#ifndef ONE_K
  if (a.red == 2) {  // the follow-up dispatch of red 1: tg.z is one 16-row block whatever TILES is
    const uint rb = tg.z;
    Y += size_t(rb) * 16 * a.N;
    P += size_t(rb) * 16 * a.N;
    const uint Mb = min(16u, a.M - rb * 16), row0 = rb * 16;
    const uint f = tg.x * nsg + sg;
    if (f >= a.N / 32) return;
    const uint fb = f * 32;
    for (uint idx = l; idx < Mb * 32; idx += 32) {
      const uint m = idx >> 5, n = fb + (idx & 31);
      float s = 0.0f;
      for (uint c = 0; c < splits; c += 16) {  // 16 partials at a time: issue every load first, then sum in split order
        float v[16];
#pragma clang loop unroll(full)
        for (uint p = 0; p < 16; p++) v[p] = c + p < splits ? P[size_t(c + p) * a.psplit + m * a.N + n] : 0.0f;
#pragma clang loop unroll(full)
        for (uint p = 0; p < 16; p++) if (c + p < splits) s += v[p];
      }
      Y[m * a.N + n] = s;
    }
    epilogue(Y, a.N, fb, Mb, row0, l, E0, E1, E2, a);
    return;
  }
  {
    const uint rb = tg.z * TILES;
    X += size_t(rb) * KF;  // (as before for XMODE 1/2 too: their f32 rows only meet rb 0, in decode)
    Y += size_t(rb) * 16 * a.N;
    P += size_t(rb) * 16 * a.N;
    cnt += tg.z * (a.N / 32);
    for (uint t = 0; t < TILES; t++) Mloc[t] = a.M > (rb + t) * 16 ? min(16u, a.M - (rb + t) * 16) : 0u;
  }
#endif
  const uint row0 = tg.z * TILES * 16;
#endif
  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<act_t, act_t, float>();
  auto wb = op.template get_right_input_cooperative_tensor<act_t, act_t, float>();
  auto c0 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
#if TILES > 1
  auto c1 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
#endif
#if TILES > 2
  auto c2 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  auto c3 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
#endif

#if WBITS == 40 || WBITS == 16
  const uint KS = width / 32, G = width / (WBITS == 40 ? 16 : 32);
  const uint ksper = KS / (splits * slices);
  const uint ks0 = (split * slices + sl) * ksper, nks = ksper;
#else
  const uint KS = width / 32, G = width / GS, KPG = GS / 32;
#ifdef H4_LC_SPLIT
  constexpr uint nks = 32;
  const uint ks0 = ((H4_LC_SPLIT-1) * 3 + sl) * nks;
#else
  const uint gper = G / (splits * slices);            // groups per simdgroup slice
  const uint ks0 = (split * slices + sl) * gper * KPG, nks = gper * KPG;
#endif
#endif
  const ushort n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1), m0 = ((l >> 1) & 3) + 4 * (l >> 4);
  device const WLOAD* Wp = W + (size_t(nf) * KS * 32 + l) * WV;
  device const half* Sp = S + size_t(nf) * G * 32;

#ifdef GATHER
  const uint grow[2] = {trows[tg.z * 16 + m0], trows[tg.z * 16 + m0 + 8]};
  // frag_off(src, 32 ks + n0 + 16 h, K) = goff[h][r] + 512 ks: the row and lane part, once
  uint goff[2][2];
  for (int h = 0; h < 2; h++)
    for (int r = 0; r < 2; r++) goff[h][r] = grow[r] == 0xFFFFFFFFu ? 0u : frag_off(grow[r], n0 + 16 * h, width);
#endif
  float acc[TILES][16];
  for (int t = 0; t < TILES; t++)
    for (int i = 0; i < 16; i++) acc[t][i] = 0.0f;
  for (int i = 0; i < 16; i++) {
    c0[i] = 0.0f;
#if TILES > 1
    c1[i] = 0.0f;
#endif
#if TILES > 2
    c2[i] = 0.0f;
    c3[i] = 0.0f;
#endif
  }
  // tile tt's left operand (expanded in the k-loop below)
#if XMODE == 0 && defined(GATHER)
#define LOAD_X(tt)                                                                                         \
      for (int h = 0; h < 2; h++)                                                                          \
        for (int r = 0; r < 2; r++) {                                                                      \
          const uint src = grow[r];                                                                        \
          const uint2 w = src == 0xFFFFFFFFu ? uint2(0) : *(const device uint2*)((const device act_t*)X + goff[h][r] + ks * 512); \
          const act4_t b4 = as_type<act4_t>(w);                                                          \
          for (int e = 0; e < 4; e++) xa[h * 8 + r * 4 + e] = b4[e];                                       \
        }
#elif XMODE == 0 && defined(XMASK) && TILES == 1
  // XMASK: lane l holds rows m0 (elements 0-3, 8-11) and m0 + 8 (4-7, 12-15). A row past M or (grouped) not
  // routed to this expert is never stored, and matmul rows are independent, so its operand is zero-filled in
  // registers instead of loaded: every stored bit is unchanged, and the dead rows cost no load traffic.
  uint xlive = 0xFFFFu;
#ifdef GROUPED
  if (a.rm) xlive = rmask[tg.z * 4];
#endif
#ifdef EXPERT_ROWS
  const bool xl0 = (xlive >> m0) & 1u;
  const bool xl1 = EXPERT_ROWS > 8 && ((xlive >> (m0 + 8)) & 1u);
#elif defined(VERIFY_ROWS)
  const bool xl0 = m0 < a.M, xl1 = VERIFY_ROWS != 8 && m0 + 8 < a.M;
#elif defined(ONE_K)
  const bool xl0 = m0 == 0, xl1 = false;
#else
  const bool xl0 = m0 < Mloc[0] && ((xlive >> m0) & 1u), xl1 = m0 + 8 < Mloc[0] && ((xlive >> (m0 + 8)) & 1u);
#endif
#define LOAD_X(tt)                                                                                         \
      {                                                                                                    \
        const device uint2* xp2 = (const device uint2*)(X + size_t(tt) * KF + (ks * 32 + l) * 2);          \
        const act4_t q0 = as_type<act4_t>(xl0 ? xp2[0] : uint2(0)), q1 = as_type<act4_t>(xl1 ? xp2[1] : uint2(0)); \
        const act4_t q2 = as_type<act4_t>(xl0 ? xp2[2] : uint2(0)), q3 = as_type<act4_t>(xl1 ? xp2[3] : uint2(0)); \
        for (int e = 0; e < 4; e++) { xa[e] = q0[e]; xa[4 + e] = q1[e]; xa[8 + e] = q2[e]; xa[12 + e] = q3[e]; } \
      }
#elif XMODE == 0
#define LOAD_X(tt)                                                                                         \
      {                                                                                                    \
        const device uint4* xp4 = X + size_t(tt) * KF + (ks * 32 + l) * 2;                                 \
        const uint4 v0 = xp4[0], v1 = xp4[1];                                                              \
        const act4_t q0 = as_type<act4_t>(v0.xy), q1 = as_type<act4_t>(v0.zw);                          \
        const act4_t q2 = as_type<act4_t>(v1.xy), q3 = as_type<act4_t>(v1.zw);                          \
        for (int e = 0; e < 4; e++) { xa[e] = q0[e]; xa[4 + e] = q1[e]; xa[8 + e] = q2[e]; xa[12 + e] = q3[e]; } \
      }
#else
      // f32 rows, transformed exactly as the standalone kernels did before fusion
#if XMODE == 1
#define XVAL(m, k) act_t(xsilu(xr[(m) * a.ldx + (k)] / a.xdiv))
#else
#define XVAL(m, k) act_t(xsilu(xr[(m) * a.ldx + (k)]) * xr[(m) * a.ldx + width + (k)])
#endif
#define LOAD_X(tt)                                                                                         \
      {                                                                                                    \
        const device float* xr = (const device float*)X;                                                   \
        for (int i = 0; i < 16; i++) {                                                                     \
          const uint m = 16 * (tt) + m0 + 8 * ((i >> 2) & 1), k = ks * 32 + n0 + (i & 3) + 16 * (i >> 3); \
          xa[i] = m < a.M ? XVAL(m, k) : act_t(0.0f);                                                     \
        }                                                                                                  \
      }
#endif
  // PF k-steps of weights in flight; the ring index is a compile-time constant after
  // unrolling, so the ring stays in registers.
  WLOAD ring[PF][WV];
#pragma clang loop unroll(full)
  for (uint u = 0; u < PF; u++)
    if (u < nks)
      for (int v = 0; v < WV; v++) ring[u][v] = Wp[size_t(ks0 + u) * 32 * WV + v];
  for (uint t = 0; t < nks; t += PF) {
#pragma clang loop unroll(full)
    for (uint u = 0; u < PF; u++) {
      if (t + u >= nks) break;
      const uint ks = ks0 + t + u;
#ifdef XFIRST
      // XFIRST: issue this k-step's left operand (and its group's scales) before the weight refill, so waiting on
      // them never waits on the refill
      LOAD_X(0)
#if WBITS != 40 && WBITS != 16
      float s8x[8];
      if ((ks + 1) % KPG == 0) {
        const device half* sp = Sp + (ks / KPG) * 32;
        for (int q4 = 0; q4 < 4; q4++) { s8x[q4] = float(sp[n0 + q4]); s8x[4 + q4] = float(sp[n0 + 16 + q4]); }
      }
#endif
#endif
      // unpack straight into the operand (no int8 temporary: fewer live registers), once for every tile
#if WBITS == 40
      unpack_w(ring[u], wb, Sp + (2 * ks) * 32, Sp + (2 * ks + 1) * 32, m0);
#else
      unpack_w(ring[u], wb);
#endif
      if (t + u + PF < nks)
        for (int v = 0; v < WV; v++) ring[u][v] = Wp[size_t(ks + PF) * 32 * WV + v];
#ifndef XFIRST
      LOAD_X(0)
#endif
      op.run(xa, wb, c0);
#if TILES > 1
      if (Mloc[1]) { LOAD_X(1) op.run(xa, wb, c1); }
#endif
#if TILES > 2
      if (Mloc[2]) { LOAD_X(2) op.run(xa, wb, c2); }
      if (Mloc[3]) { LOAD_X(3) op.run(xa, wb, c3); }
#endif
#undef LOAD_X
#if WBITS != 40 && WBITS != 16
      if ((ks + 1) % KPG == 0) {
#ifdef XFIRST
        const thread float* s8 = s8x;
#else
        const device half* sp = Sp + (ks / KPG) * 32;
        float s8[8];
        for (int q4 = 0; q4 < 4; q4++) { s8[q4] = float(sp[n0 + q4]); s8[4 + q4] = float(sp[n0 + 16 + q4]); }
#endif
        for (int i = 0; i < 16; i++) {
#if (defined(EXPERT_ROWS) && EXPERT_ROWS == 8) || (defined(VERIFY_ROWS) && VERIFY_ROWS == 8)
          // Upper rows have no consumers. Reset the MMA destination but
          // elide their persistent FP32 accumulators and scale FMAs.
          if (i & 4) { c0[i] = 0.0f; continue; }
#endif
          const float sc = s8[(i & 3) + 4 * (i >> 3)];
          acc[0][i] = fma(c0[i], sc, acc[0][i]); c0[i] = 0.0f;
#if TILES > 1
          acc[1][i] = fma(c1[i], sc, acc[1][i]); c1[i] = 0.0f;
#endif
#if TILES > 2
          acc[2][i] = fma(c2[i], sc, acc[2][i]); c2[i] = 0.0f;
          acc[3][i] = fma(c3[i], sc, acc[3][i]); c3[i] = 0.0f;
#endif
        }
      }
#endif
    }
  }
#if WBITS == 40 || WBITS == 16
  for (int i = 0; i < 16; i++) {
    acc[0][i] = c0[i];
#if TILES > 1
    acc[1][i] = c1[i];
#endif
#if TILES > 2
    acc[2][i] = c2[i];
    acc[3][i] = c3[i];
#endif
  }
#endif
#ifdef EXPERT_ROWS
  // The mask is generated for this slot by moe_route. Keep the original
  // lane layout for SwiGLU. Only live lanes exchange partials across slices.
#if ONE_SG > 1
  for (uint r = 0; r < EXPERT_ROWS / 8; r++) {
    const uint m = m0 + 8 * r;
    if (!((xlive >> m) & 1u)) continue;
    for (uint h = 0; h < 2; h++)
      for (uint j = 0; j < 4; j++)
        red[(sg * a.M + m) * 32 + n0 + 16 * h + j] = acc[0][8 * h + 4 * r + j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
#if ONE_SG > 1
  if (sl != 0) return;
  for (uint r = 0; r < EXPERT_ROWS / 8; r++) {
    const uint m = m0 + 8 * r;
    if (!((xlive >> m) & 1u)) continue;
    for (uint h = 0; h < 2; h++)
      for (uint j = 0; j < 4; j++) {
        float sum = 0.0f;
        for (uint i = 0; i < slices; i++)
          sum += red[((sg + i) * a.M + m) * 32 + n0 + 16 * h + j];
        acc[0][8 * h + 4 * r + j] = sum;
      }
  }
#endif
#if EPI == 3
  epi3_regs(acc[0], nf * 32, EXPERT_ROWS, 0, n0, m0, E0, a, xlive);
#else
  for (uint r = 0; r < EXPERT_ROWS / 8; r++) {
    const uint m = m0 + 8 * r;
    if (!((xlive >> m) & 1u)) continue;
    for (uint h = 0; h < 2; h++)
      for (uint j = 0; j < 4; j++)
        Y[m * a.N + nf * 32 + n0 + 16 * h + j] = acc[0][8 * h + 4 * r + j];
  }
#endif
#elif defined(H4_HEAD_REGS)
  // Each head is independent. One SIMD group receives a complete
  // 32-column fragment and only its live rows publish results.
  for (uint r=0; r<VERIFY_ROWS/8; ++r) {
    const uint m = m0 + 8*r;
    if (m >= a.M) continue;
    for (uint h=0; h<2; ++h) {
      const uint first = (nf*32 + n0 + h*16);
      for (uint j=0; j<4; ++j) {
        const uint n = first+j;
        const float s = acc[0][8*h+4*r+j];
        Y[m*a.N+n] = s;
      }
    }
  }
#elif defined(VERIFY_ROWS)
  // Dense, single tile. Transpose the MMA outputs to [sg][row][column]
  // so one simdgroup can sum a full row, with exactly the decode slice order.
  const uint rows = a.M;
  for (uint r = 0; r < (VERIFY_ROWS == 8 ? 1 : 2); r++) {
    const uint m = m0 + 8 * r;
    if (m >= rows) continue;
    for (uint h = 0; h < 2; h++)
      for (uint j = 0; j < 4; j++)
        red[(sg * rows + m) * 32 + n0 + 16 * h + j] = acc[0][8 * h + 4 * r + j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#if EPI == 2
  // Keep HC's paired products and shuffle in their original lanes.
  if (sl != 0) return;
  float paired[16] = {};
  for (uint r = 0; r < 2; r++) {
    const uint m = m0 + 8 * r;
    if (m >= rows) continue;
    for (uint i = 0; i < slices; i++)
      for (uint h = 0; h < 2; h++)
        for (uint j = 0; j < 4; j++)
          paired[8 * h + 4 * r + j] += red[((sg + i) * rows + m) * 32 + n0 + 16 * h + j];
  }
  epi2_regs(paired, nf * 32, rows, 0, l, m0, E0, E1, E2, a);
#else
  const uint n = nf * 32 + l;
#if ONE_SP == 1
  for (uint m = sl; m < rows; m += slices) {
#if defined(H4_LC_SPLIT) && H4_LC_SPLIT == 2
    // Unused rows on shorter lanes are ignored by the confidence and
    // pick kernels. Only read valid slots of the hidden-side scratch.
    const uint idx = min(15u, ((device const uint*)E1)[m] + a.ldx);
    float s = Y[idx * a.N + n];
#else
    float s = 0.0f;
#endif
    for (uint i = 0; i < slices; i++) s += red[((sg - sl + i) * rows + m) * 32 + l];
#if defined(H4_LC_SPLIT) && H4_LC_SPLIT == 2
    const float up = simd_shuffle_xor(s, ushort(16));
    if (l < 16) E0[frag_off(m, nf * 16 + l, a.R)] = act_t(xsilu(s) * up);
#elif EPI == 3
    const float up = simd_shuffle_xor(s,ushort(16));
    if (l < 16) E0[frag_off(m,nf*16+l,a.R)] = act_t(xsilu(s)*up);
#elif EPI == 5
    const uint col = tg.z * a.N + n;
    E0[frag_off(m, col, a.R)] = act_t(s * esigm(E1[size_t(m) * a.H + a.HC + col]));
#elif defined(H4_PREPARE)
    // The projection already has one row's 32 consecutive columns in a
    // SIMD group. Scatter non-rotary values and rotate adjacent pairs
    // before publishing queries in the consumer's native layout.
    const bool idx = n >= a.R * 256;
    const uint off = idx ? n - a.R * 256 : n;
    const uint h = idx ? off / 128 : off / 256;
    const uint d = idx ? off % 128 : off % 256;
    const uint base = idx ? 64 : 192;
    auto index_value = [&](uint j, float v) {
#ifdef H4_PACK_IQ
      ((device bfloat*)Y)[m*2048 + frag_off(h,j,128)] = bfloat(v);
#else
      Y[(m*16+h)*128+j] = v;
#endif
    };
    if (d < base) {
      if (idx) index_value(d,s);
      else E0[h*16*192 + frag_off(m,d,192)] = act_t(s);
    } else {
      const float x1 = simd_shuffle_xor(s,ushort(1));
      if ((l & 1u) == 0u) {
        const uint j = d-base;
        device const float* rp = E1 + m*64 + (j>>1);
        const float c = rp[0], b = rp[32];
        const float u = s*c - x1*b, v = x1*c + s*b;
        if (idx) { index_value(d,u); index_value(d+1,v); }
        else {
          const uint at = (m*a.R+h)*64+j;
          E2[at] = u; E2[at+1] = v;
        }
      }
    }
#elif defined(H4_QFRAG)
    const uint k = (n & ~31u) | ((n & 7u) << 2) | ((n >> 3) & 3u);
    const uint base = ((tg.z >> 4) * a.M + m) * 8192u;
    ((device bfloat*)Y)[base + frag_off(tg.z & 15u,k,512u)] = bfloat(s);
#else
    Y[m * a.N + n] = s;
#endif
  }
#else
  // Both split shapes have one fragment per TG. Keep the single publishing
  // simdgroup and last-arrival protocol. Adjacent splits of a row are contiguous.
  device atomic_float* parts = (device atomic_float*)P + nf * rows * splits * 32 + l;
  if (sl == 0) {
    for (uint m = 0; m < rows; m++) {
      float s = 0.0f;
      for (uint i = 0; i < slices; i++) s += red[(i * rows + m) * 32 + l];
      atomic_store_explicit(&parts[(m * splits + split) * 32], s, memory_order_relaxed);
    }
    simdgroup_barrier(mem_flags::mem_device);
    if (l == 0) {
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      const bool last = atomic_fetch_add_explicit(&cnt[nf], 1u, memory_order_relaxed) == splits - 1;
      if (last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      red[0] = last ? 1.0f : 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!red[0]) return;
  simdgroup_barrier(mem_flags::mem_device);
  for (uint m = sl; m < rows; m += slices) {
    float v[splits];
    for (uint i = 0; i < splits; i++)
      v[i] = atomic_load_explicit(&parts[(m * splits + i) * 32], memory_order_relaxed);
    float s = 0.0f;
    for (uint i = 0; i < splits; i++) s += v[i];
#if EPI == 1
    if (n < a.R) E0[frag_off(m, n, a.R)] = act_t(xsilu(s / a.xdiv));
    else Y[m * a.N + n] = s;
#else
    Y[m * a.N + n] = s;
#endif
  }
  if (sg == 0 && l == 0) atomic_store_explicit(&cnt[nf], 0u, memory_order_relaxed);
#endif
#endif
#elif defined(ONE_K)
  // Only lanes 0, 1, 8 and 9 own row zero. Each holds four columns from
  // each half of the fragment. Single-slice experts need no reduction.
#if ONE_SG == 1
#if EPI == 3
  epi3_regs(acc[0], nf * 32, 1, 0, n0, m0, E0, a);
#else
  if (m0 == 0)
    for (uint j = 0; j < 4; j++) {
      Y[nf * 32 + n0 + j] = acc[0][j];
      Y[nf * 32 + n0 + j + 16] = acc[0][8 + j];
    }
#endif
#else
  {
    // One 32-float row per simdgroup. Keep the generic slice order.
    if (m0 == 0) {
      for (uint i = 0; i < 4; i++) {
        red[sg * 32 + n0 + i] = acc[0][i];
        red[sg * 32 + n0 + 16 + i] = acc[0][8 + i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sl != 0) return;
#if EPI == 2
    // Restore the register layout for the original paired HC products.
    float r[16] = {};
    for (uint i = 0; i < slices; i++) {
      for (uint j = 0; j < 4; j++) {
        r[j] += red[(sg + i) * 32 + n0 + j];
        r[j + 8] += red[(sg + i) * 32 + n0 + 16 + j];
      }
    }
    epi2_regs(r, nf * 32, 1, 0, l, m0, E0, E1, E2, a);
#else
    const uint n = nf * 32 + l;
    float s = 0.0f;
    for (uint i = 0; i < slices; i++) s += red[(sg + i) * 32 + l];
#if ONE_SP > 1
    // Store splits together per fragment. The last arrival still sums
    // in split order, with the same device fences as the tiled path.
    device atomic_float* parts = (device atomic_float*)P + nf * splits * 32 + l;
    const uint pitch = 32;
    atomic_store_explicit(&parts[split * pitch], s, memory_order_relaxed);
    simdgroup_barrier(mem_flags::mem_device);
    bool done = false;
    if (l == 0) {
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      done = atomic_fetch_add_explicit(&cnt[nf], 1u, memory_order_relaxed) == splits - 1;
      if (done) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    if (!simd_any(done)) return;
    simdgroup_barrier(mem_flags::mem_device);

    float v[splits];
    for (uint i = 0; i < splits; i++) v[i] = atomic_load_explicit(&parts[i * pitch], memory_order_relaxed);
    s = 0.0f;
    for (uint i = 0; i < splits; i++) s += v[i];
    if (!l) atomic_store_explicit(&cnt[nf], 0u, memory_order_relaxed);
#endif
#if EPI == 1
    if (n < a.R) E0[frag_off(0, n, a.R)] = act_t(xsilu(s / a.xdiv));
    else Y[n] = s;
#else
    Y[n] = s;
#endif
#endif
  }
#endif
#else
  // level 1: simdgroups of this threadgroup, in order (each tile on its own)
  const bool par_join = (a.sgs > 1 && a.ksplit > 1 && a.red == 0 && nft == 1);
  if (a.sgs > 1) {
#if TILES == 1
    if (Mloc[0] <= 8u) {
      for (int h = 0; h < 2; h++)
        for (int e = 0; e < 4; e++) {
          const int i = h * 8 + e;
          red[(sg * 8 + h * 4 + e) * 32 + l] = acc[0][i];
        }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sl == 0) {
        for (int h = 0; h < 2; h++)
          for (int e = 0; e < 4; e++) {
            const int i = h * 8 + e;
            float s = 0.0f;
            for (ushort k = 0; k < a.sgs; k++) s += red[((sg + k) * 8 + h * 4 + e) * 32 + l];
            acc[0][i] = s;
          }
      } else if (!par_join) return;
    } else
#endif
    {
      for (int t = 0; t < TILES; t++)
        for (int i = 0; i < 16; i++) red[((t * nsg + sg) * 16 + i) * 32 + l] = acc[t][i];  // [.][i][lane]: lanes on distinct banks
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sl == 0) {
        for (int t = 0; t < TILES; t++)
          for (int i = 0; i < 16; i++) {
            float s = 0.0f;
            for (ushort k = 0; k < a.sgs; k++) s += red[((t * nsg + sg + k) * 16 + i) * 32 + l];
            acc[t][i] = s;
          }
      } else if (!par_join) return;
    }
  }
  // level 2: threadgroups across ksplit, in split order, by the last arrival
  const uint nb = nf * 32;
  if (a.ksplit == 1) {
    for (uint t = 0; t < TILES; t++) {
      if (!Mloc[t]) continue;
      // routed rows of this tile, read here rather than at entry so the mask is not live across the k-loop
      const uint live = a.rm ? rmask[tg.z * 4 + t] : 0xFFFFu;
#if EPI == 3
      epi3_regs(acc[t], nb, Mloc[t], row0 + 16 * t, n0, m0, E0, a, live);
#elif EPI == 2
      if (a.HC == 4u) {
        epi2_regs(acc[t], nb, Mloc[t], row0 + 16 * t, l, m0, E0, E1, E2, a);
      } else {
        device float* Yt = Y + size_t(t) * 16 * a.N;
        for (int i = 0; i < 16; i++) {
          const uint m = m0 + 8 * ((i >> 2) & 1), n = nb + n0 + (i & 3) + 16 * (i >> 3);
          if (m < Mloc[t] && ((live >> m) & 1u)) Yt[m * a.N + n] = acc[t][i];
        }
        epilogue(Yt, a.N, nb, Mloc[t], row0 + 16 * t, l, E0, E1, E2, a, live);
      }
#elif EPI == 1
      epi1_regs(acc[t], Y + size_t(t) * 16 * a.N, a.N, nb, Mloc[t], row0 + 16 * t, n0, m0, E0, a);
#elif EPI == 5
      for (int i = 0; i < 16; i++) {
        const uint m = m0 + 8 * ((i >> 2) & 1), n = nb + n0 + (i & 3) + 16 * (i >> 3);
        if (m < Mloc[t] && ((live >> m) & 1u)) {
          const uint col = tg.z * a.N + n;
          const float gv = E1[size_t(row0 + 16 * t + m) * a.H + a.HC + col];
          E0[frag_off(row0 + 16 * t + m, col, a.R)] = act_t(acc[t][i] * esigm(gv));
        }
      }
#else
      device float* Yt = Y + size_t(t) * 16 * a.N;
      for (int i = 0; i < 16; i++) {
        const uint m = m0 + 8 * ((i >> 2) & 1), n = nb + n0 + (i & 3) + 16 * (i >> 3);
        if (m < Mloc[t] && ((live >> m) & 1u)) Yt[m * a.N + n] = acc[t][i];
      }
#if EPI == 4
      epilogue(Yt, a.N, nb, Mloc[t], row0 + 16 * t, l, E0, E1, E2, a, live, e3_buf, e4_buf, e5_buf);
#else
      epilogue(Yt, a.N, nb, Mloc[t], row0 + 16 * t, l, E0, E1, E2, a, live);
#endif
#endif
    }
    return;
  }
  if (a.red == 1) {
    for (uint t = 0; t < TILES; t++)
      for (int i = 0; i < 16; i++) {
        const uint m = m0 + 8 * ((i >> 2) & 1), n = nb + n0 + (i & 3) + 16 * (i >> 3);
        if (m < Mloc[t]) P[size_t(split) * a.psplit + (16 * t + m) * a.N + n] = acc[t][i];
      }
    return;
  }
  device atomic_float* Pa = (device atomic_float*)P;
  bool last = false;
  if (sl == 0) {
    for (uint t = 0; t < TILES; t++) {
      const uint live = a.rm ? rmask[tg.z * 4 + t] : 0xFFFFu;
      for (int i = 0; i < 16; i++) {
        const uint m = m0 + 8 * ((i >> 2) & 1), n = nb + n0 + (i & 3) + 16 * (i >> 3);
        if (m < Mloc[t] && ((live >> m) & 1u))
          atomic_store_explicit(&Pa[size_t(split) * a.psplit + (16 * t + m) * a.N + n], acc[t][i], memory_order_relaxed);
      }
    }
    // Order all 32 lanes' partial stores within the simdgroup, then release with a single lane-0 atomic
    // (16 arrivals per fragment instead of 512 — 32x less cache-line contention on cnt[nf]).
    simdgroup_barrier(mem_flags::mem_device);
    if (l == 0) {
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      last = (atomic_fetch_add_explicit(&cnt[nf], 1u, memory_order_relaxed) == a.ksplit - 1u);
      if (last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    last = simd_any(last);
    if (par_join && l == 0) red[fl] = last ? 1.0f : 0.0f;
  }
  if (par_join) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    last = (red[fl] != 0.0f);
  }
  if (!last) return;
  simdgroup_barrier(mem_flags::mem_device);
  const uint n = nb + l;
  for (uint t = 0; t < TILES; t++) {
    if (!Mloc[t]) continue;
    const uint live = a.rm ? rmask[tg.z * 4 + t] : 0xFFFFu;
    device float* Yt = Y + size_t(t) * 16 * a.N;
    // Without a parallel join only slice 0 survived the first reduction.
    // It must finish every row, including odd rows when nft > 1 and sgs == 2.
    for (uint m = sl; m < Mloc[t]; m += (par_join ? a.sgs : 1u)) {
      if (!((live >> m) & 1u)) continue;
      float s = 0.0f;
      for (uint c = 0; c < a.ksplit; c += 16) {  // 16 partials at a time: issue every load first, then sum in split order
        float v[16];
#pragma clang loop unroll(full)
        for (uint p = 0; p < 16; p++)
          v[p] = c + p < a.ksplit ? atomic_load_explicit(&Pa[size_t(c + p) * a.psplit + (16 * t + m) * a.N + n], memory_order_relaxed) : 0.0f;
#pragma clang loop unroll(full)
        for (uint p = 0; p < 16; p++) if (c + p < a.ksplit) s += v[p];
      }
#if EPI == 1
      if (n < a.R) E0[frag_off(row0 + 16 * t + m, n, a.R)] = act_t(xsilu(s / a.xdiv));
      else Yt[m * a.N + n] = s;
#else
      Yt[m * a.N + n] = s;
#endif
    }
  }
  if (sl == 0 && l == 0) atomic_store_explicit(&cnt[nf], 0u, memory_order_relaxed);
#if EPI != 0 && EPI != 1
  if (par_join) threadgroup_barrier(mem_flags::mem_device);
  if (sl == 0) {
    for (uint t = 0; t < TILES; t++)
      if (Mloc[t]) {
        const uint live = a.rm ? rmask[tg.z * 4 + t] : 0xFFFFu;
#if EPI == 4
        epilogue(Y + size_t(t) * 16 * a.N, a.N, nb, Mloc[t], row0 + 16 * t, l, E0, E1, E2, a, live, e3_buf, e4_buf, e5_buf);
#elif EPI == 5
        epilogue(Y + size_t(t) * 16 * a.N, a.N, nb, Mloc[t], row0 + 16 * t, l, E0, E1, E2, a, live, tg.z);
#else
        epilogue(Y + size_t(t) * 16 * a.N, a.N, nb, Mloc[t], row0 + 16 * t, l, E0, E1, E2, a, live);
#endif
      }
  }
#endif
#endif
}

#if defined(NC_PREFILL) && (WBITS == 80 || WBITS == 41)
// UE8M0 scales can underflow half. Expand four adjacent exponent bytes
// directly into FP32, preserving the scalar shift even for 0 and 255.
// Keep prefetched scales packed until the corresponding matrix op.
static inline uint2 nc_load_scales(device const uchar* p) {
  return uint2(as_type<uint>(*(device const uchar4*)p),
               as_type<uint>(*(device const uchar4*)(p + 16)));
}
static inline void nc_scales(uint2 packed, thread float* s8) {
  const float4 lo = as_type<float4>(uint4(as_type<uchar4>(packed.x)) << 23);
  const float4 hi = as_type<float4>(uint4(as_type<uchar4>(packed.y)) << 23);
  for (int q = 0; q < 4; ++q) { s8[q] = lo[q]; s8[q + 4] = hi[q]; }
}
#endif

// mmp: prefill twin of mm2 for dense tensors (XMODE 0). A threadgroup owns one 32-column
// fragment and 8 row blocks (128 rows), one per simdgroup. Each k-step's weight operand is
// unpacked once into threadgroup memory and shared by the 8 simdgroups (mm2 unpacks it once
// per 16 rows); each simdgroup walks the whole K range itself and replays mm2's reductions
// exactly: k-steps into c, c scaled into acc per group, slices summed from 0.0f in order,
// splits summed from 0.0f in order. So every output bit equals mm2's, with no split-K
// partials in memory.
#ifndef GROUPED
kernel void mmp(device const WLOAD* W [[buffer(0)]], device const half* S [[buffer(1)]],
                device const uint4* X [[buffer(2)]], device float* P [[buffer(3)]],
                device float* Y [[buffer(4)]], constant MmArgs& a [[buffer(5)]],
                device const uint* slots [[buffer(6)]], device const uint* nslots [[buffer(7)]],
                device atomic_uint* cnt [[buffer(8)]],
                device act_t* E0 [[buffer(9)]], device const float* E1 [[buffer(10)]], device float* E2 [[buffer(11)]],
                uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                ushort l [[thread_index_in_simdgroup]]) {
#ifndef MMP_CH
#define MMP_CH 8
#endif
#ifndef MMP_NF
#define MMP_NF 1
#endif
#ifndef MMP_FAST
#define MMP_FAST 0
#endif
#ifndef MMP_I8
#define MMP_I8 0
#endif
#if MMP_I8 == 1 && MMP_NF == 2 && MMP_FAST == 1
  // INT8 x INT8 -> INT32 prefill matmul (128 rows x 64 cols, 8 simdgroups):
  // W8 loads straight into 8 KB char4 Wt with zero unpack ALU; W4 unpacks directly to char4;
  // X8 (from frag_q8) is 1 uint4/lane/k-step (half of bf16 X), with per-(row, group) scales in P.
  constexpr uint CH = 8;
#ifndef MMP_KC
#define MMP_KC 4
#endif
  constexpr uint KC = MMP_KC;
  threadgroup char4 Wt[2][KC][8][32];
  const uint N32 = a.N / 32;
  const uint nf0 = tg.x * 2;
  const bool has1 = (nf0 + 1) < N32;
  const uint rb = tg.y * CH + sg;
  const uint KS = a.K / 32, G = a.K / GS;
  const uint KPG = GS / 32u;
  const bool live = rb * 16 < a.M;
  const uint Mloc = live ? min(16u, a.M - rb * 16) : 0;
  const uint row0 = rb * 16;
  device const uint4* X8 = X + size_t(rb) * KS * 32;
  device const float* Xs = P;
  Y += size_t(rb) * 16 * a.N;
  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto wb = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto c0 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), int32_t>();
  auto c1 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), int32_t>();
  const ushort n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1), m0 = ((l >> 1) & 3) + 4 * (l >> 4);
  const uint uf = sg >> 2, uk = sg & 3u;
  device const WLOAD* Wpu = W + (size_t(nf0 + (uf && has1 ? 1u : 0u)) * KS * 32 + l) * WV;
  device const half* Sp0 = S + size_t(nf0) * G * 32;
  device const half* Sp1 = has1 ? S + size_t(nf0 + 1) * G * 32 : Sp0;
  float acc0[16], acc1[16];
  for (int i = 0; i < 16; i++) { acc0[i] = 0.0f; acc1[i] = 0.0f; c0[i] = 0; c1[i] = 0; }
  for (uint kc = 0; kc < KS; kc += KC) {
    const uint nch = min(KC, KS - kc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (uf == 0 || has1) {
      for (uint ku = uk; ku < nch; ku += 4u) {
        WLOAD v[WV];
        for (int q = 0; q < WV; q++) v[q] = Wpu[size_t(kc + ku) * 32 * WV + q];
#if WBITS == 8
        const uint w8[8] = {v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w};
#pragma clang loop unroll(full)
        for (int q = 0; q < 8; q++) Wt[uf][ku][q][l] = as_type<char4>(w8[q]);
#elif WBITS == 4
        const uint w4[4] = {v[0].x, v[0].y, v[0].z, v[0].w};
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; j++) {
          const uint x = w4[j];
          Wt[uf][ku][2 * j + 0][l] = char4(int(x & 15u) - 8, int((x >> 8) & 15u) - 8, int((x >> 16) & 15u) - 8, int((x >> 24) & 15u) - 8);
          Wt[uf][ku][2 * j + 1][l] = char4(int((x >> 4) & 15u) - 8, int((x >> 12) & 15u) - 8, int((x >> 20) & 15u) - 8, int((x >> 28) & 15u) - 8);
        }
#endif
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!live) continue;
    for (uint u = 0; u < nch; u++) {
      const uint ks = kc + u;
      const uint4 xv = X8[ks * 32 + l];
      const uint x4[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma clang loop unroll(full)
      for (int q = 0; q < 4; q++) {
        const char4 c4 = as_type<char4>(x4[q]);
        xa[4 * q] = c4.x; xa[4 * q + 1] = c4.y; xa[4 * q + 2] = c4.z; xa[4 * q + 3] = c4.w;
      }
#pragma clang loop unroll(full)
      for (int q = 0; q < 8; q++) {
        const char4 wv = Wt[0][u][q][l];
        wb[4 * q] = wv.x; wb[4 * q + 1] = wv.y; wb[4 * q + 2] = wv.z; wb[4 * q + 3] = wv.w;
      }
      op.run(xa, wb, c0);
      if (has1) {
#pragma clang loop unroll(full)
        for (int q = 0; q < 8; q++) {
          const char4 wv = Wt[1][u][q][l];
          wb[4 * q] = wv.x; wb[4 * q + 1] = wv.y; wb[4 * q + 2] = wv.z; wb[4 * q + 3] = wv.w;
        }
        op.run(xa, wb, c1);
      }
      if ((ks + 1) % KPG == 0) {
        const uint gi = ks / KPG;
        const float xs0 = (m0 < Mloc) ? Xs[size_t(row0 + m0) * G + gi] : 0.0f;
        const float xs1 = (m0 + 8 < Mloc) ? Xs[size_t(row0 + m0 + 8) * G + gi] : 0.0f;
        const device half* sp0 = Sp0 + gi * 32;
        const float4 s0a = float4(*(const device half4*)(sp0 + n0));
        const float4 s0b = float4(*(const device half4*)(sp0 + n0 + 16));
        const float s8_0[8] = {s0a.x, s0a.y, s0a.z, s0a.w, s0b.x, s0b.y, s0b.z, s0b.w};
        for (int i = 0; i < 16; i++) {
          const float xs = (i & 4) ? xs1 : xs0;
          acc0[i] = fma(float(c0[i]), xs * s8_0[(i & 3) + 4 * (i >> 3)], acc0[i]);
          c0[i] = 0;
        }
        if (has1) {
          const device half* sp1 = Sp1 + gi * 32;
          const float4 s1a = float4(*(const device half4*)(sp1 + n0));
          const float4 s1b = float4(*(const device half4*)(sp1 + n0 + 16));
          const float s8_1[8] = {s1a.x, s1a.y, s1a.z, s1a.w, s1b.x, s1b.y, s1b.z, s1b.w};
          for (int i = 0; i < 16; i++) {
            const float xs = (i & 4) ? xs1 : xs0;
            acc1[i] = fma(float(c1[i]), xs * s8_1[(i & 3) + 4 * (i >> 3)], acc1[i]);
            c1[i] = 0;
          }
        }
      }
    }
  }
  if (!live) return;
  const uint nb0 = nf0 * 32;
#if EPI == 1
  epi1_regs(acc0, Y, a.N, nb0, Mloc, row0, n0, m0, E0, a);
  if (has1) epi1_regs(acc1, Y, a.N, nb0 + 32, Mloc, row0, n0, m0, E0, a);
  return;
#elif EPI == 2
  if (a.HC == 4) {
    epi2_regs(acc0, nb0, Mloc, row0, l, m0, E0, E1, E2, a);
    if (has1) epi2_regs(acc1, nb0 + 32, Mloc, row0, l, m0, E0, E1, E2, a);
    return;
  }
#elif EPI == 3
  epi3_regs(acc0, nb0, Mloc, row0, n0, m0, E0, a);
  if (has1) epi3_regs(acc1, nb0 + 32, Mloc, row0, n0, m0, E0, a);
  return;
#endif
  for (int i = 0; i < 16; i++) {
    const uint m = m0 + 8 * ((i >> 2) & 1), n = nb0 + n0 + (i & 3) + 16 * (i >> 3);
    if (m < Mloc) Y[m * a.N + n] = acc0[i];
  }
  epilogue(Y, a.N, nb0, Mloc, row0, l, E0, E1, E2, a);
  if (has1) {
    const uint nb1 = nb0 + 32;
    for (int i = 0; i < 16; i++) {
      const uint m = m0 + 8 * ((i >> 2) & 1), n = nb1 + n0 + (i & 3) + 16 * (i >> 3);
      if (m < Mloc) Y[m * a.N + n] = acc1[i];
    }
    epilogue(Y, a.N, nb1, Mloc, row0, l, E0, E1, E2, a);
  }
#elif MMP_NF == 2 && MMP_FAST == 1
  // 2x N-fragments per threadgroup (128 rows x 64 cols, 8 simdgroups) without split-K replay:
  // only c0/c1 + acc0/acc1 (64 floats/thread, matching baseline NF=1 register pressure), Wt = 16 KB
  // (4 k-steps x 2 fragments unpacked in parallel by sg 0..3 and sg 4..7), halving X device loads.
#ifdef H4_PF_CH
  constexpr uint CH = H4_PF_CH;
  constexpr uint KC = CH / 2;
#else
  constexpr uint CH = 8;
  constexpr uint KC = 4;
#endif
#ifdef HY4_PF_DOUBLE
  threadgroup act4_t banks[2][2][KC][8][32];
#else
  threadgroup act4_t Wt[2][KC][8][32];
#endif
  const uint N32 = a.N / 32;
  const uint nf0 = tg.x * 2;
#if defined(NC_PREFILL) || defined(HY4_PF_ALIGNED)
  constexpr bool has1 = true;  // host checks N % 64 and K % 128
#else
  const bool has1 = (nf0 + 1) < N32;
#endif
  const uint rb = tg.y * CH + sg;
  const uint KS = a.K / 32, G = a.K / (WBITS == 40 ? 16 : GS);
  const uint KPG = (WBITS == 40) ? 1u : (GS / 32u);
  const bool live = rb * 16 < a.M;
  const uint Mloc = live ? min(16u, a.M - rb * 16) : 0;
  const uint row0 = rb * 16;
  X += size_t(rb) * KS * 64;
#ifdef NC_RELU2_MXFP8_EPI
  // frag_off takes global rows, so preserve the unshifted base.
  device bfloat4* frag = (device bfloat4*)Y;
#else
  Y += size_t(rb) * 16 * a.N;
#endif
  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<act_t, act_t, float>();
  auto wb = op.template get_right_input_cooperative_tensor<act_t, act_t, float>();
  auto c0 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  auto c1 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  const ushort n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1), m0 = ((l >> 1) & 3) + 4 * (l >> 4);
  const uint uf = sg / KC, uk = sg & (KC-1u);
  device const WLOAD* Wpu = W + (size_t(nf0 + (uf && has1 ? 1u : 0u)) * KS * 32 + l) * WV;
#ifdef NC_PREFILL
  // Stage the next four K steps in registers during the current eight
  // matmuls. Keep a single 16 KiB unpacked tile and both barriers.
#if WBITS == 16
  const uint row = (nf0 + uf) * 32 + (l >> 2);
  const uint dst = ((l >> 1) & 6) | ((l & 1) << 3) | (l & 16);
  device const uint4* next_w = W + size_t(row) * (a.K / 8) + uk * 4 + (l & 3);
  const uint stride = a.K; // eight BF16 rows, in uint4 units
  constexpr uint advance = KC * 4;
#else
  device const uint4* next_w = Wpu + uk * 32 * WV;
  constexpr uint stride = 1, advance = KC * 32 * WV;
  device const uchar* Sp0 = (device const uchar*)S + size_t(nf0) * G * 32;
  device const uchar* Sp1 = Sp0 + G * 32;
#endif
  uint4 pending[WV];
  for (uint q = 0; q < WV; ++q) pending[q] = next_w[q * stride];
#else
  device const half* Sp0 = S + size_t(nf0) * G * 32;
  device const half* Sp1 = has1 ? S + size_t(nf0 + 1) * G * 32 : Sp0;
#endif
#ifdef HY4_PF_WEIGHTS
  WLOAD wpipe[WV];
  for (int q = 0; q < WV; q++) wpipe[q] = Wpu[size_t(uk) * 32 * WV + q];
#endif
  float acc0[16], acc1[16];
  for (int i = 0; i < 16; i++) { acc0[i] = 0.0f; acc1[i] = 0.0f; c0[i] = 0.0f; c1[i] = 0.0f; }
  for (uint kc = 0; kc < KS; kc += KC) {
#if defined(NC_PREFILL) || defined(HY4_PF_ALIGNED)
    constexpr uint nch = KC;
#else
    const uint nch = min(KC, KS - kc);
#endif
#ifdef HY4_PF_DOUBLE
    threadgroup act4_t (*Wt)[KC][8][32] = banks[(kc / KC) & 1];
#else
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
#ifdef H4_PF_SCALES
    const device half* ls0 = Sp0 + (kc / KPG) * 32 + n0;
    const device half* ls1 = Sp1 + (kc / KPG) * 32 + n0;
    const half4 pre0 = *(device const half4*)ls0, pre1 = *(device const half4*)(ls0+16);
    const half4 pre2 = *(device const half4*)ls1, pre3 = *(device const half4*)(ls1+16);
#endif
#ifdef HY4_PF_XLOAD
    act4_t xpipe[KC][4];
    if (live) {
      for (uint u = 0; u < KC; ++u) {
        const device act4_t* row = (const device act4_t*)(X + ((kc + u) * 32 + l) * 2);
        for (uint q = 0; q < 4; ++q) xpipe[u][q] = row[q];
      }
    }
#endif
    if (uk < nch && (uf == 0 || has1)) {
#if defined(NC_PREFILL) && WBITS == 16
      // Split each aligned 128-bit load between the two destination lanes.
      for (uint r = 0; r < 4; ++r) {
        const uint4 pair = pending[r];
        const uint q = r + 2 * (l & 2);
        Wt[uf][uk][q][dst] = as_type<act4_t>(pair.xy);
        Wt[uf][uk][q][dst + 1] = as_type<act4_t>(pair.zw);
      }
#elif defined(NC_PREFILL) && WBITS == 80
      // Expand each prefetched word straight into its shared quartet.
#pragma clang loop unroll(full)
      for (uint q = 0; q < 8; ++q) {
        const uchar4 b = as_type<uchar4>(pending[q / 4][q % 4]);
        Wt[uf][uk][q][l] = as_type<act4_t>(ushort4(nc_e4m3_bits[b.x], nc_e4m3_bits[b.y],
                                                    nc_e4m3_bits[b.z], nc_e4m3_bits[b.w]));
      }
#else
      WLOAD v[WV];
#ifdef HY4_PF_WEIGHTS
      for (int q = 0; q < WV; q++) v[q] = wpipe[q];
      if (kc + KC < KS)
        for (int q = 0; q < WV; q++) wpipe[q] = Wpu[size_t(kc + KC + uk) * 32 * WV + q];
#else
      for (int q = 0; q < WV; q++) v[q] = Wpu[size_t(kc + uk) * 32 * WV + q];
#endif
      act_t e[32];
#if WBITS == 40
      device const half* Spu = uf ? Sp1 : Sp0;
      const uint ks_u = kc + uk;
      unpack_w(v, e, Spu + (2 * ks_u) * 32, Spu + (2 * ks_u + 1) * 32, m0);
#else
      unpack_w(v, e);
#endif
      for (int q = 0; q < 8; q++)
        Wt[uf][uk][q][l] = act4_t(e[4 * q], e[4 * q + 1], e[4 * q + 2], e[4 * q + 3]);
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef NC_PREFILL
    // Even inactive row groups must supply their part of the next tile.
    if (kc + KC < KS) {
      next_w += advance;
      for (uint q = 0; q < WV; ++q) pending[q] = next_w[q * stride];
    }
#endif
    if (!live) continue;
#ifdef H4_PF_UNROLL
    #pragma clang loop unroll(full)
#endif
    for (uint u = 0; u < nch; u++) {
      const uint ks = kc + u;
      const device act4_t* xp4 = (const device act4_t*)(X + (ks * 32 + l) * 2);
      for (int q = 0; q < 4; q++) {
#ifdef HY4_PF_XLOAD
        const act4_t xv = xpipe[u][q];
#else
        const act4_t xv = xp4[q];
#endif
        xa[4 * q] = xv.x; xa[4 * q + 1] = xv.y; xa[4 * q + 2] = xv.z; xa[4 * q + 3] = xv.w;
      }
      for (int q = 0; q < 8; q++) {
        const act4_t wv = Wt[0][u][q][l];
        wb[4 * q] = wv.x; wb[4 * q + 1] = wv.y; wb[4 * q + 2] = wv.z; wb[4 * q + 3] = wv.w;
      }
      op.run(xa, wb, c0);
      if (has1) {
        for (int q = 0; q < 8; q++) {
          const act4_t wv = Wt[1][u][q][l];
          wb[4 * q] = wv.x; wb[4 * q + 1] = wv.y; wb[4 * q + 2] = wv.z; wb[4 * q + 3] = wv.w;
        }
        op.run(xa, wb, c1);
      }
#if WBITS != 40 && WBITS != 16
      if ((ks + 1) % KPG == 0) {
        const uint gi = ks / KPG;
#ifdef NC_PREFILL
        float s8[8];
        nc_scales(nc_load_scales(Sp0 + gi * 32 + n0), s8);
#else
        const device half* sp0 = Sp0 + gi * 32;
        float s8[8];

#ifdef H4_PF_SCALES
          for (int q4 = 0; q4 < 4; q4++) { s8[q4] = float(pre0[q4]); s8[4+q4] = float(pre1[q4]); }
#elif defined(HY4_PF_HALF4)
          const half4 lo0 = *(device const half4*)(sp0 + n0);
          const half4 hi0 = *(device const half4*)(sp0 + n0 + 16);
          for (int q4 = 0; q4 < 4; q4++) { s8[q4] = float(lo0[q4]); s8[4 + q4] = float(hi0[q4]); }
#else
          for (int q4 = 0; q4 < 4; q4++) { s8[q4] = float(sp0[n0 + q4]); s8[4 + q4] = float(sp0[n0 + 16 + q4]); }
#endif
#endif
        for (int i = 0; i < 16; i++) { acc0[i] = fma(c0[i], s8[(i & 3) + 4 * (i >> 3)], acc0[i]); c0[i] = 0.0f; }
        if (has1) {
#ifdef NC_PREFILL
          nc_scales(nc_load_scales(Sp1 + gi * 32 + n0), s8);
#else
          const device half* sp1 = Sp1 + gi * 32;

#ifdef H4_PF_SCALES
          for (int q4 = 0; q4 < 4; q4++) { s8[q4] = float(pre2[q4]); s8[4+q4] = float(pre3[q4]); }
#elif defined(HY4_PF_HALF4)
          const half4 lo1 = *(device const half4*)(sp1 + n0);
          const half4 hi1 = *(device const half4*)(sp1 + n0 + 16);
          for (int q4 = 0; q4 < 4; q4++) { s8[q4] = float(lo1[q4]); s8[4 + q4] = float(hi1[q4]); }
#else
          for (int q4 = 0; q4 < 4; q4++) { s8[q4] = float(sp1[n0 + q4]); s8[4 + q4] = float(sp1[n0 + 16 + q4]); }
#endif
#endif
          for (int i = 0; i < 16; i++) { acc1[i] = fma(c1[i], s8[(i & 3) + 4 * (i >> 3)], acc1[i]); c1[i] = 0.0f; }
        }
      }
#endif
    }
  }
  if (!live) return;
#if WBITS == 40 || WBITS == 16
  for (int i = 0; i < 16; i++) { acc0[i] = c0[i]; if (has1) acc1[i] = c1[i]; }
#endif
  const uint nb0 = nf0 * 32;
#ifdef NC_RELU2_MXFP8_EPI
  nc_relu2_mxfp8_regs(acc0, nb0, Mloc, row0, n0, m0, frag, a.N);
  nc_relu2_mxfp8_regs(acc1, nb0 + 32, Mloc, row0, n0, m0, frag, a.N);
  return;
#elif EPI == 1
  epi1_regs(acc0, Y, a.N, nb0, Mloc, row0, n0, m0, E0, a);
  if (has1) epi1_regs(acc1, Y, a.N, nb0 + 32, Mloc, row0, n0, m0, E0, a);
  return;
#elif EPI == 2
  if (a.HC == 4) {
    epi2_regs(acc0, nb0, Mloc, row0, l, m0, E0, E1, E2, a);
    if (has1) epi2_regs(acc1, nb0 + 32, Mloc, row0, l, m0, E0, E1, E2, a);
    return;
  }
#elif EPI == 3
  epi3_regs(acc0, nb0, Mloc, row0, n0, m0, E0, a);
  if (has1) epi3_regs(acc1, nb0 + 32, Mloc, row0, n0, m0, E0, a);
  return;
#elif EPI == 5
  // ERNIE-5.5 HCA wo_a fused gate*sigm + frag_a pack (ldx == 1, z = group 0..7, a.R = 8192, a.H = g_stride=40960, a.HC = g_off=32768)
  {
    const uint m_base = rb * 16u;
    for (int i = 0; i < 16; i++) {
      const uint m = m0 + 8 * ((i >> 2) & 1), n = nb0 + n0 + (i & 3) + 16 * (i >> 3);
      if (m < Mloc) {
        const uint col = z * a.N + n;
        const float gv = E1[size_t(m_base + m) * a.H + a.HC + col];
        E0[frag_off(m_base + m, col, a.R)] = act_t(acc0[i] * esigm(gv));
      }
    }
    if (has1) {
      const uint nb1 = nb0 + 32;
      for (int i = 0; i < 16; i++) {
        const uint m = m0 + 8 * ((i >> 2) & 1), n = nb1 + n0 + (i & 3) + 16 * (i >> 3);
        if (m < Mloc) {
          const uint col = z * a.N + n;
          const float gv = E1[size_t(m_base + m) * a.H + a.HC + col];
          E0[frag_off(m_base + m, col, a.R)] = act_t(acc1[i] * esigm(gv));
        }
      }
    }
  }
  return;
#endif
  for (int i = 0; i < 16; i++) {
    const uint m = m0 + 8 * ((i >> 2) & 1), n = nb0 + n0 + (i & 3) + 16 * (i >> 3);
    if (m < Mloc) Y[m * a.N + n] = acc0[i];
  }
  epilogue(Y, a.N, nb0, Mloc, row0, l, E0, E1, E2, a);
  if (has1) {
    const uint nb1 = nb0 + 32;
    for (int i = 0; i < 16; i++) {
      const uint m = m0 + 8 * ((i >> 2) & 1), n = nb1 + n0 + (i & 3) + 16 * (i >> 3);
      if (m < Mloc) Y[m * a.N + n] = acc1[i];
    }
    epilogue(Y, a.N, nb1, Mloc, row0, l, E0, E1, E2, a);
  }
#else
  constexpr uint CH = MMP_CH;               // k-steps per chunk = simdgroups per threadgroup
  threadgroup act_t Wt[CH][4][32][8];      // [k-step][8-element quarter][lane][8]
  const uint nf = tg.x, rb = tg.y * CH + sg;
  const uint KS = a.K / 32, G = a.K / (WBITS == 40 ? 16 : GS);
  const uint KPG = (WBITS == 40) ? 1u : (GS / 32u);
#if MMP_FAST == 0
  const uint sks = G / (a.ksplit * a.sgs) * KPG;  // k-steps per mm2 slice
#endif
  const bool live = rb * 16 < a.M;
  const uint Mloc = live ? min(16u, a.M - rb * 16) : 0;
  const uint row0 = rb * 16;
  X += size_t(rb) * KS * 64;
  Y += size_t(rb) * 16 * a.N;
  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<act_t, act_t, float>();
  auto wb = op.template get_right_input_cooperative_tensor<act_t, act_t, float>();
  auto c = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  const ushort n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1), m0 = ((l >> 1) & 3) + 4 * (l >> 4);
  device const WLOAD* Wp = W + (size_t(nf) * KS * 32 + l) * WV;
  device const half* Sp = S + size_t(nf) * G * 32;
#if MMP_FAST == 1
  float acc[16];
  for (int i = 0; i < 16; i++) { acc[i] = 0.0f; c[i] = 0.0f; }
#else
  float acc[16], r1[16], r2[16];
  for (int i = 0; i < 16; i++) { acc[i] = 0.0f; r1[i] = 0.0f; r2[i] = 0.0f; c[i] = 0.0f; }
#endif
  for (uint kc = 0; kc < KS; kc += CH) {
    const uint nch = min(CH, KS - kc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < nch) {
      WLOAD v[WV];
      for (int q = 0; q < WV; q++) v[q] = Wp[size_t(kc + sg) * 32 * WV + q];
      act_t e[32];
      unpack_w(v, e);
      for (int q = 0; q < 4; q++)
        for (int i = 0; i < 8; i++) Wt[sg][q][l][i] = e[q * 8 + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!live) continue;
    for (uint u = 0; u < nch; u++) {
      const uint ks = kc + u;
      const device act_t* xp = (const device act_t*)(X + (ks * 32 + l) * 2);
      for (int i = 0; i < 16; i++) xa[i] = xp[i];
      for (int q = 0; q < 4; q++)
        for (int i = 0; i < 8; i++) wb[q * 8 + i] = Wt[u][q][l][i];
      op.run(xa, wb, c);
#if WBITS == 16
#if MMP_FAST == 0
      if ((ks + 1) % sks == 0) {
        for (int i = 0; i < 16; i++) { acc[i] = c[i]; c[i] = 0.0f; }
      }
#endif
#else
      if ((ks + 1) % KPG == 0) {
        const device half* sp = Sp + (ks / KPG) * 32;
        float s8[8];
        for (int q4 = 0; q4 < 4; q4++) { s8[q4] = float(sp[n0 + q4]); s8[4 + q4] = float(sp[n0 + 16 + q4]); }
        for (int i = 0; i < 16; i++) { acc[i] = fma(c[i], s8[(i & 3) + 4 * (i >> 3)], acc[i]); c[i] = 0.0f; }
      }
#endif
#if MMP_FAST == 0
      if ((ks + 1) % sks == 0) {  // end of mm2 slice q = (split, sl)
        const uint q = ks / sks, sl = q % a.sgs, split = q / a.sgs;
        if (a.sgs > 1) {
          if (sl == 0) for (int i = 0; i < 16; i++) r1[i] = 0.0f;
          for (int i = 0; i < 16; i++) r1[i] += acc[i];
        } else {
          for (int i = 0; i < 16; i++) r1[i] = acc[i];
        }
        for (int i = 0; i < 16; i++) acc[i] = 0.0f;
        if (sl == a.sgs - 1) {
          if (a.ksplit > 1) {
            if (split == 0) for (int i = 0; i < 16; i++) r2[i] = 0.0f;
            for (int i = 0; i < 16; i++) r2[i] += r1[i];
          } else {
            for (int i = 0; i < 16; i++) r2[i] = r1[i];
          }
        }
      }
#endif
    }
  }
  if (!live) return;
#if WBITS == 16 && MMP_FAST == 1
  for (int i = 0; i < 16; i++) acc[i] = c[i];
#endif
  const uint nb = nf * 32;
#if MMP_FAST == 1
#define MMP_OUT acc
#else
#define MMP_OUT r2
#endif
#if EPI == 3
  epi3_regs(MMP_OUT, nb, Mloc, row0, n0, m0, E0, a);
  return;
#endif
  for (int i = 0; i < 16; i++) {
    const uint m = m0 + 8 * ((i >> 2) & 1), n = nb + n0 + (i & 3) + 16 * (i >> 3);
    if (m < Mloc) Y[m * a.N + n] = MMP_OUT[i];
  }
  epilogue(Y, a.N, nb, Mloc, row0, l, E0, E1, E2, a);
#undef MMP_OUT
#endif
}
#endif

// mmpg: mmp for grouped weights (experts, or one weight per attention head) over row lists, for
// prefill. Slot z (weight slots[z]) multiplies rows i < count of its list: source row = list[off + i]
// (ldx 0), i of a per-slot input X + z * xstride (ldx 1, count M, outputs at z * M + i), or off + i
// (ldx 2). Outputs are compact: Y row = off + i (ldx 0/2) or z * M + i (ldx 1); EPI 3 writes its frag
// at the same row. Same reduction order as mm2 GROUPED, so bits equal the decode path's.
#ifdef GROUPED
kernel void mmpg(device const WLOAD* W [[buffer(0)]], device const half* S [[buffer(1)]],
                 device const uint4* X [[buffer(2)]], device float* P [[buffer(3)]],
                 device float* Y [[buffer(4)]], constant MmArgs& a [[buffer(5)]],
                 device const uint* slots [[buffer(6)]], device const uint* nslots [[buffer(7)]],
                 device atomic_uint* cnt [[buffer(8)]],
                 device act_t* E0 [[buffer(9)]], device const float* E1 [[buffer(10)]], device float* E2 [[buffer(11)]],
                 device const uint* roff [[buffer(12)]], device const uint* rcnt [[buffer(13)]],
                 device const uint* rlist [[buffer(14)]], device const uint* wtile [[buffer(15)]],
                 uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                 ushort l [[thread_index_in_simdgroup]]) {
#ifndef MMP_CH
#define MMP_CH 8
#endif
#ifndef MMP_NF
#define MMP_NF 1
#endif
#ifndef MMP_FAST
#define MMP_FAST 0
#endif
#if defined(H4_EXP_REG) && (WBITS == 4 || WBITS == 6) && (EPI == 0 || EPI == 3)
  // A pair of 16x32 MMA results per simdgroup. Reuse a weight over two
  // groups of rows, or an input over two groups of output channels.
  // Independent groups can retire early on a partially occupied expert.
  constexpr uint CH = MMP_CH, K = 1536, KS = K / 32, G = K / GS, KPG = GS / 32;
  constexpr uint blocks = H4_EXP_REG == 3 ? 1 : 2;
  constexpr uint NR = H4_EXP_REG == 2 ? 2 : 1, MR = blocks / NR;
  const uint wt = wtile[tg.y], z = wt >> 16, tile = wt & 65535u;
  const uint off = roff[z], count = rcnt[z];
  constexpr uint nworkers = MMP_NF / NR;
  const uint row = 16 * (tile * CH + (sg / nworkers) * MR);
  if (row >= count) return;
  const uint nf = MMP_NF * tg.x + (sg % nworkers) * NR;
  const uint expid = slots[z];
  W += size_t(expid) * a.wstride + (size_t(nf) * KS * 32 + l) * WV;
  S += size_t(expid) * a.sstride + size_t(nf) * G * 32;
  const ushort n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1), m0 = ((l >> 1) & 3) + 4 * (l >> 4);
#ifdef H4_TINY
  constexpr bool dummy_load = true;
#else
  constexpr bool dummy_load = false;
#endif
  uint offs[MR][2][2];
  bool ok[MR][2];
  for (uint i = 0; i < MR; ++i) {
    for (uint r = 0; r < 2; ++r) {
      const uint ix = row + 16*i + m0 + 8*r;
      ok[i][r] = ix < count;
      const uint src = !ok[i][r] ? 0u : a.ldx == 0 ? rlist[off+ix] : off+ix;
      for (uint h = 0; h < 2; ++h) offs[i][h][r] = frag_off(src, n0 + 16*h, K);
    }
  }
  constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<act_t, act_t, float>();
  auto wb = op.template get_right_input_cooperative_tensor<act_t, act_t, float>();
  auto c0 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  auto c1 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  float acc[2][16];
  for (uint j = 0; j < 16; ++j) { c0[j] = 0; c1[j] = 0; acc[0][j] = acc[1][j] = 0.0f; }
#ifdef HY4_EXP_PIPE
  WLOAD pre[NR][WV];
  for (uint i = 0; i < NR; ++i)
    for (uint w = 0; w < WV; ++w) pre[i][w] = W[i * KS * 32 * WV + w];
#endif
  for (uint g = 0; g < G; ++g) {
#pragma clang loop unroll(full)
    for (uint t = 0; t < KPG; ++t) {
      const uint ks = g * KPG + t;
#pragma clang loop unroll(full)
      for (uint b = 0; b < blocks; ++b) {
#ifdef H4_SKIP_HALF
        if (MR == 2 && b && row + 16 >= count) continue;
#endif
        if (MR == 2 || b == 0) {
          const uint i = b % MR;
          for (uint h = 0; h < 2; ++h)
            for (uint r = 0; r < 2; ++r) {
              // A dead row may read row zero. MMA never mixes different
              // input rows, and the epilogue omits the padded results.
              const uint2 v = (dummy_load || ok[i][r]) ?
                  *(device const uint2*)((device const act_t*)X + offs[i][h][r] + ks*512) : uint2(0);
              const act4_t xval = as_type<act4_t>(v);
              for (uint j = 0; j < 4; ++j) xa[h*8 + r*4 + j] = xval[j];
            }
        }
        if (NR == 2 || b == 0) {
          const uint i = b % NR;
          WLOAD v[WV];
          for (uint w = 0; w < WV; ++w) {
#ifdef HY4_EXP_PIPE
            v[w] = pre[i][w];
            if (ks+1 < KS) pre[i][w] = W[(i * KS + ks + 1) * 32 * WV + w];
#else
            v[w] = W[(i * KS + ks) * 32 * WV + w];
#endif
          }
          unpack_w(v,wb);
        }
        if (!b) op.run(xa,wb,c0); else op.run(xa,wb,c1);
      }
    }
    for (uint i = 0; i < NR; ++i) {
      const device half* sp = S + (i * G + g) * 32 + n0;
      const half4 lo = *(device const half4*)sp, hi = *(device const half4*)(sp+16);
      for (uint j = 0; j < 16; ++j) {
        const float sc = float(j < 8 ? lo[j&3] : hi[j&3]);
        if (!i) { acc[0][j] = fma(c0[j],sc,acc[0][j]); c0[j] = 0.0f; }
        if (blocks == 2 && (NR == 1 || i)) { acc[1][j] = fma(c1[j],sc,acc[1][j]); c1[j] = 0.0f; }
      }
    }
  }
  for (uint b = 0; b < blocks; ++b) {
    const uint ix = row + (b % MR)*16;
    if (ix >= count) continue;
    const uint width = min(16u,count-ix), base = (nf + b % NR) * 32;
#if EPI == 3
    epi3_regs(acc[b],base,width,off+ix,n0,m0,E0,a);
#else
    for (uint j = 0; j < 16; ++j) {
      const uint m = m0 + 8*((j >> 2) & 1);
      if (m < width) Y[(off+ix+m) * a.N + base + n0 + (j&3) + 16*(j>>3)] = acc[b][j];
    }
#endif
  }
#elif (MMP_CH == 1 || (MMP_CH == 2 && WBITS == 41 && GS == 32 && defined(MMPG_DOUBLE_X))) && MMP_NF == 4 && MMP_FAST == 1
  // CH=2 reuses each unpack and scale pair for two 16-row fragments.
  // GS=32 resets c after each op, so only acc needs a second copy.
  // All 4 simdgroups share the same rows and each owns one 32-col N-fragment!
  // Zero Wt shared mem, zero W barriers; X (4 KB per 16 rows) is loaded cooperatively once
  // and shared across all 4 N-fragments (4x fewer scattered X gathers, 100% SG utilization).
  // With two banks the next gather writes a different bank. Its
  // publish barrier also retires every reader of the previous bank.
#ifdef MMPG_DOUBLE_X
  constexpr uint banks = 2;
#else
  constexpr uint banks = 1;
#endif
  constexpr uint CH = MMP_CH;
#if defined(NC_PREFILL) && !defined(CONTIG_X)
  // Adjacent lanes gather/store one quartet each at unit stride.
  threadgroup act4_t Xt[banks][CH][4][4][32];
#else
  threadgroup act4_t Xt[banks][CH][4][32][4];
#endif
  uint z = tg.z, ty = tg.y;
  if (a.rm) { const uint wt = wtile[tg.y]; z = wt >> 16; ty = wt & 0xFFFFu; }
  if (z >= nslots[0]) return;
  const uint count = a.ldx == 1 ? a.M : rcnt[z], off = a.ldx == 1 ? z * a.M : roff[z];
  const uint rb = ty * CH;
  if (rb * 16u >= count) return;
  W += size_t(slots[z]) * a.wstride;
  S += size_t(slots[z]) * a.sstride;
  if (a.ldx == 1) X += size_t(z) * a.xstride;
  const uint N32 = a.N / 32u;
  const uint nf = tg.x * 4u + sg;
#ifdef NC_PREFILL
  constexpr bool valid_nf = true; // planner emits exactly N / 128 groups
#else
  const bool valid_nf = (nf < N32);
#endif
  const uint KS = a.K / 32u, G = a.K / (WBITS == 40 ? 16 : GS);
  const uint KPG = (WBITS == 40) ? 1u : (GS / 32u);
  const uint rows = min(16u * CH, count - rb * 16u);
  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<act_t, act_t, float>();
  auto wb = op.template get_right_input_cooperative_tensor<act_t, act_t, float>();
  auto c = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  const ushort n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1), m0 = ((l >> 1) & 3) + 4 * (l >> 4);
#ifdef CONTIG_X
  X += size_t((a.ldx == 2 ? (off >> 4) : 0u) + rb) * KS * 64;
#else
#ifdef NC_PREFILL
  uint goff[CH][2];
#else
  uint goff[CH][2][2];
#endif
  bool gok[CH][2];
#pragma clang loop unroll(full)
  for (uint t = 0; t < CH; ++t) {
    for (int r = 0; r < 2; r++) {
      const uint i = (rb + t) * 16u + m0 + 8u * r;
      gok[t][r] = i < count;
      const uint src = !gok[t][r] ? 0u : a.ldx == 0 ? rlist[off + i] : a.ldx == 1 ? i : off + i;
#ifdef NC_PREFILL
      // frag_off puts k bit 4 in offset bit 3 within the same lane.
      goff[t][r] = frag_off(src, n0, a.K);
#else
      for (int hh = 0; hh < 2; hh++) goff[t][hh][r] = frag_off(src, n0 + 16 * hh, a.K);
#endif
    }
  }
#endif
  device const WLOAD* Wp = W + (size_t(valid_nf ? nf : 0u) * KS * 32 + l) * WV;
#ifdef NC_PREFILL
  device const uchar* Sp = (device const uchar*)S + size_t(nf) * G * 32;
#else
  device const half* Sp = S + size_t(valid_nf ? nf : 0u) * G * 32;
#endif
  float acc[CH][16];
  for (int i = 0; i < 16; i++) {
    c[i] = 0.0f;
    for (uint t = 0; t < CH; ++t) acc[t][i] = 0.0f;
  }
#ifdef NC_MMPG_DEEP
  // Carry only the next 32-wide step across the X publish barrier.
  uint4 vp[1] = {Wp[0]};
  uint2 sp = nc_load_scales(Sp + n0);
#elif defined(NC_MMPG_INNOV)
  // NC MXFP4 prefill has whole 128-wide K tiles. Carry two packed
  // steps across the X gather instead of loading four at each tile.
  uint4 vp[2][1];
  uint2 scales[2];
#pragma clang loop unroll(full)
  for (uint u = 0; u < 2; ++u) {
    vp[u][0] = Wp[u * 32];
    scales[u] = nc_load_scales(Sp + u * 32 + n0);
  }
#endif
  for (uint kc = 0; kc < KS; kc += 4u) {
#ifdef NC_MMPG_DEEP
    constexpr uint nch = 4;
#elif defined(NC_MMPG_INNOV)
    constexpr uint nch = 4;
#else
#ifdef NC_PREFILL
    constexpr uint nch = 4; // LATENT and EXPERT_H are multiples of 128
#else
    const uint nch = min(4u, KS - kc);
#endif
    WLOAD vp[4][WV];
    if (valid_nf) {
#pragma clang loop unroll(full)
      for (uint u = 0; u < 4u; u++)
        if (u < nch)
          for (int q = 0; q < WV; q++) vp[u][q] = Wp[size_t(kc + u) * 32 * WV + q];
    }
#ifdef NC_PREFILL
    // Issue all four aligned scale pairs alongside vp, before the X gather.
    uint2 scales[4];
#pragma clang loop unroll(full)
    for (uint u = 0; u < 4; ++u)
      scales[u] = nc_load_scales(Sp + (kc + u) * 32 + n0);
#endif
#endif
    const uint bank = (kc / 4u) % banks;
    if (sg < nch) {
      const uint ks_x = kc + sg;
#pragma clang loop unroll(full)
      for (uint t = 0; t < CH; ++t) {
        if (t * 16u >= rows) continue;
#ifdef CONTIG_X
        const device act4_t* xp4 = (const device act4_t*)(X + ((t * KS + ks_x) * 32 + l) * 2);
        for (int q = 0; q < 4; q++) Xt[bank][t][sg][l][q] = xp4[q];
#elif defined(NC_PREFILL)
        for (int r = 0; r < 2; ++r) {
          const device act_t* row = (const device act_t*)X + goff[t][r] + ks_x * 512;
          for (int hh = 0; hh < 2; ++hh) {
            const uint2 w = gok[t][r] ? *(const device uint2*)(row + 8 * hh) : uint2(0);
            Xt[bank][t][sg][hh * 2 + r][l] = as_type<act4_t>(w);
          }
        }
#else
        for (int hh = 0; hh < 2; hh++)
          for (int r = 0; r < 2; r++) {
            const uint2 w = gok[t][r] ? *(const device uint2*)((const device act_t*)X + goff[t][hh][r] + ks_x * 512) : uint2(0);
            Xt[bank][t][sg][l][hh * 2 + r] = as_type<act4_t>(w);
          }
#endif
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid_nf) {
#ifdef NC_PREFILL
#pragma clang loop unroll(full)
#endif
      for (uint u = 0; u < nch; u++) {
        const uint ks = kc + u;
#ifdef NC_MMPG_DEEP
        const uint2 packed = sp;
        // Only the fourth unrolled step can cross the end of K.
        const bool refill = u < 3u || kc + 4u < KS;
        if (refill) sp = nc_load_scales(Sp + (ks + 1u) * 32 + n0);
        unpack_w(vp, wb);
        if (refill) vp[0] = Wp[(ks + 1u) * 32];
        float s8[8];
        nc_scales(packed, s8);
#elif defined(NC_MMPG_INNOV)
        // Unrolling makes the slot static. Refill before op.run, with
        // the final two refills feeding the next tile's first two ops.
        const uint slot = u & 1u;
        unpack_w(vp[slot], wb);
        const uint2 packed = scales[slot];
        if (u < 2u || kc + 4u < KS) {
          vp[slot][0] = Wp[(ks + 2u) * 32];
          scales[slot] = nc_load_scales(Sp + (ks + 2u) * 32 + n0);
        }
        float s8[8];
        nc_scales(packed, s8);
#else
#if WBITS == 40
        unpack_w(vp[u], wb, Sp + (2 * ks) * 32, Sp + (2 * ks + 1) * 32, m0);
#else
        unpack_w(vp[u], wb);
#endif
#if WBITS != 40
#ifdef NC_PREFILL
        float s8[8];
        nc_scales(scales[u], s8);
#else
        const device half* sp = Sp + (ks / KPG) * 32;
        const float4 s0 = float4(*(const device half4*)(sp + n0));
        const float4 s1 = float4(*(const device half4*)(sp + n0 + 16));
        const float s8[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#endif
#endif
#endif
#pragma clang loop unroll(full)
        for (uint t = 0; t < CH; ++t) {
          if (t * 16u >= rows) continue;
          for (int q = 0; q < 4; q++) {
#if defined(NC_PREFILL) && !defined(CONTIG_X)
            const act4_t xv = Xt[bank][t][u][q][l];
#else
            const act4_t xv = Xt[bank][t][u][l][q];
#endif
            xa[4 * q] = xv.x; xa[4 * q + 1] = xv.y; xa[4 * q + 2] = xv.z; xa[4 * q + 3] = xv.w;
          }
          op.run(xa, wb, c);
#if WBITS != 40
          if ((ks + 1) % KPG == 0) {
            for (int i = 0; i < 16; i++) { acc[t][i] = fma(c[i], s8[(i & 3) + 4 * (i >> 3)], acc[t][i]); c[i] = 0.0f; }
          }
#endif
        }
      }
    }
    if (banks == 1) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!valid_nf) return;
#pragma clang loop unroll(full)
  for (uint t = 0; t < CH; ++t) {
    if (t * 16u >= rows) continue;
#if WBITS == 40
    for (int i = 0; i < 16; i++) acc[t][i] = c[i];
#endif
    const uint nb = nf * 32u, row0 = off + (rb + t) * 16u;
    const uint Mloc = min(16u, rows - 16u * t);
#if defined(NC_RELU2_MXFP8_EPI)
    nc_relu2_mxfp8_regs(acc[t], nb, Mloc, row0, n0, m0, (device bfloat4*)Y, a.N);
#elif EPI == 3
    epi3_regs(acc[t], nb, Mloc, row0, n0, m0, E0, a);
#else
    device float* Yb = Y + size_t(row0) * a.N;
    for (int i = 0; i < 16; i++) {
      const uint m = m0 + 8 * ((i >> 2) & 1), n = nb + n0 + (i & 3) + 16 * (i >> 3);
      if (m < Mloc) Yb[m * a.N + n] = acc[t][i];
    }
    epilogue(Yb, a.N, nb, Mloc, row0, l, E0 - 0, E1, E2, a);
#endif
  }
#elif defined(MMP_I8) && MMP_I8 == 1 && MMP_NF == 2 && MMP_FAST == 1
  // INT8-activation grouped MoE prefill (2x NAX throughput on M5, half X gather bandwidth,
  // zero W8->bf16 unpack): X holds int8 frags from frag_q8, P holds per-(row,group) float scales.
  constexpr uint CH = MMP_CH;
#ifndef MMPG_KC
#define MMPG_KC (CH / 2)
#endif
  constexpr uint KC = MMPG_KC;
  threadgroup char4 Wt[2][KC][8][32];
  uint z = tg.z, ty = tg.y;
  if (a.rm) { const uint wt = wtile[tg.y]; z = wt >> 16; ty = wt & 0xFFFFu; }
  if (z >= nslots[0]) return;
  const uint count = a.ldx == 1 ? a.M : rcnt[z], off = a.ldx == 1 ? z * a.M : roff[z];
  if (ty * CH * 16 >= count) return;
  W += size_t(slots[z]) * a.wstride;
  S += size_t(slots[z]) * a.sstride;
  const uint N32 = a.N / 32;
  const uint nf0 = tg.x * 2;
  const bool has1 = (nf0 + 1) < N32;
  const uint rb = ty * CH + sg;
  const uint KS = a.K / 32, G = a.K / GS, KPG = GS / 32;
  const bool live = rb * 16 < count;
  const uint Mloc = live ? min(16u, count - rb * 16) : 0;
  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto wb = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto c0 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), int32_t>();
  auto c1 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), int32_t>();
  const ushort n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1), m0 = ((l >> 1) & 3) + 4 * (l >> 4);
  const device int8_t* X8 = (const device int8_t*)X;
  const device float* Xs = P;
  uint goff[2][2], gsrc[2];
  bool gok[2];
  for (int r = 0; r < 2; r++) {
    const uint i = rb * 16 + m0 + 8 * r;
    gok[r] = i < count;
    const uint src = !gok[r] ? 0u : a.ldx == 0 ? rlist[off + i] : a.ldx == 1 ? i : off + i;
    gsrc[r] = src;
    for (int hh = 0; hh < 2; hh++) goff[hh][r] = frag_off(src, n0 + 16 * hh, a.K);
  }
  const uint uf = sg / (CH / 2), uk = sg % (CH / 2);
  device const WLOAD* Wpu = W + (size_t(nf0 + (uf && has1 ? 1u : 0u)) * KS * 32 + l) * WV;
  device const half* Sp0 = S + size_t(nf0) * G * 32;
  device const half* Sp1 = has1 ? S + size_t(nf0 + 1) * G * 32 : Sp0;
  float acc0[16], acc1[16];
  for (int i = 0; i < 16; i++) { acc0[i] = 0.0f; acc1[i] = 0.0f; c0[i] = 0; c1[i] = 0; }
  for (uint kc = 0; kc < KS; kc += KC) {
    const uint nch = min(KC, KS - kc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (uf == 0 || has1) {
      for (uint ku = uk; ku < nch; ku += (CH / 2)) {
        WLOAD v[WV];
        for (int q = 0; q < WV; q++) v[q] = Wpu[size_t(kc + ku) * 32 * WV + q];
#if WBITS == 8
        const uint w8[8] = {v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w};
#pragma clang loop unroll(full)
        for (int q = 0; q < 8; q++) Wt[uf][ku][q][l] = as_type<char4>(w8[q]);
#elif WBITS == 4
        const uint w4[4] = {v[0].x, v[0].y, v[0].z, v[0].w};
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; j++) {
          const uint x = w4[j];
          Wt[uf][ku][2 * j + 0][l] = char4(int(x & 15u) - 8, int((x >> 8) & 15u) - 8, int((x >> 16) & 15u) - 8, int((x >> 24) & 15u) - 8);
          Wt[uf][ku][2 * j + 1][l] = char4(int((x >> 4) & 15u) - 8, int((x >> 12) & 15u) - 8, int((x >> 20) & 15u) - 8, int((x >> 28) & 15u) - 8);
        }
#endif
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!live) continue;
    for (uint u = 0; u < nch; u++) {
      const uint ks = kc + u;
      for (int hh = 0; hh < 2; hh++)
        for (int r = 0; r < 2; r++) {
          const uint w = gok[r] ? *(const device uint*)(X8 + goff[hh][r] + ks * 512) : 0u;
          const char4 c4 = as_type<char4>(w);
          xa[hh * 8 + r * 4 + 0] = c4.x; xa[hh * 8 + r * 4 + 1] = c4.y;
          xa[hh * 8 + r * 4 + 2] = c4.z; xa[hh * 8 + r * 4 + 3] = c4.w;
        }
#pragma clang loop unroll(full)
      for (int q = 0; q < 8; q++) {
        const char4 wv = Wt[0][u][q][l];
        wb[4 * q] = wv.x; wb[4 * q + 1] = wv.y; wb[4 * q + 2] = wv.z; wb[4 * q + 3] = wv.w;
      }
      op.run(xa, wb, c0);
      if (has1) {
#pragma clang loop unroll(full)
        for (int q = 0; q < 8; q++) {
          const char4 wv = Wt[1][u][q][l];
          wb[4 * q] = wv.x; wb[4 * q + 1] = wv.y; wb[4 * q + 2] = wv.z; wb[4 * q + 3] = wv.w;
        }
        op.run(xa, wb, c1);
      }
      if ((ks + 1) % KPG == 0) {
        const uint gi = ks / KPG;
        const float xs0 = gok[0] ? Xs[size_t(gsrc[0]) * G + gi] : 0.0f;
        const float xs1 = gok[1] ? Xs[size_t(gsrc[1]) * G + gi] : 0.0f;
        const device half* sp0 = Sp0 + gi * 32;
        const float4 s0a = float4(*(const device half4*)(sp0 + n0));
        const float4 s0b = float4(*(const device half4*)(sp0 + n0 + 16));
        const float s8_0[8] = {s0a.x, s0a.y, s0a.z, s0a.w, s0b.x, s0b.y, s0b.z, s0b.w};
        for (int i = 0; i < 16; i++) {
          const float xs = (i & 4) ? xs1 : xs0;
          acc0[i] = fma(float(c0[i]), xs * s8_0[(i & 3) + 4 * (i >> 3)], acc0[i]);
          c0[i] = 0;
        }
        if (has1) {
          const device half* sp1 = Sp1 + gi * 32;
          const float4 s1a = float4(*(const device half4*)(sp1 + n0));
          const float4 s1b = float4(*(const device half4*)(sp1 + n0 + 16));
          const float s8_1[8] = {s1a.x, s1a.y, s1a.z, s1a.w, s1b.x, s1b.y, s1b.z, s1b.w};
          for (int i = 0; i < 16; i++) {
            const float xs = (i & 4) ? xs1 : xs0;
            acc1[i] = fma(float(c1[i]), xs * s8_1[(i & 3) + 4 * (i >> 3)], acc1[i]);
            c1[i] = 0;
          }
        }
      }
    }
  }
  if (!live) return;
  const uint nb0 = nf0 * 32, row0 = off + rb * 16;
#if EPI == 3
  epi3_regs(acc0, nb0, Mloc, row0, n0, m0, E0, a);
  if (has1) epi3_regs(acc1, nb0 + 32, Mloc, row0, n0, m0, E0, a);
  return;
#endif
#if defined(YD_BF16) && YD_BF16 == 1
  device bfloat* Yb = (device bfloat*)Y + size_t(row0) * a.N;
  for (int i = 0; i < 16; i++) {
    const uint m = m0 + 8 * ((i >> 2) & 1), n = nb0 + n0 + (i & 3) + 16 * (i >> 3);
    if (m < Mloc) Yb[m * a.N + n] = bfloat(acc0[i]);
  }
  if (has1) {
    const uint nb1 = nb0 + 32;
    for (int i = 0; i < 16; i++) {
      const uint m = m0 + 8 * ((i >> 2) & 1), n = nb1 + n0 + (i & 3) + 16 * (i >> 3);
      if (m < Mloc) Yb[m * a.N + n] = bfloat(acc1[i]);
    }
  }
#else
  device float* Yb = Y + size_t(row0) * a.N;
  for (int i = 0; i < 16; i++) {
    const uint m = m0 + 8 * ((i >> 2) & 1), n = nb0 + n0 + (i & 3) + 16 * (i >> 3);
    if (m < Mloc) Yb[m * a.N + n] = acc0[i];
  }
  epilogue(Yb, a.N, nb0, Mloc, row0, l, E0 - 0, E1, E2, a);
  if (has1) {
    const uint nb1 = nb0 + 32;
    for (int i = 0; i < 16; i++) {
      const uint m = m0 + 8 * ((i >> 2) & 1), n = nb1 + n0 + (i & 3) + 16 * (i >> 3);
      if (m < Mloc) Yb[m * a.N + n] = acc1[i];
    }
    epilogue(Yb, a.N, nb1, Mloc, row0, l, E0 - 0, E1, E2, a);
  }
#endif
#elif MMP_NF == 2 && MMP_FAST == 1
  // 2x N-fragments per threadgroup (CH*16 rows x 64 cols, CH simdgroups) without split-K replay:
  // KC = CH/2 k-steps x 2 fragments unpacked in parallel into Wt[2][KC][8][32] (8 KB at CH=4),
  // halving scattered X gathers and TG launch overhead for MoE prefill (moe_gu / moe_dn).
  constexpr uint CH = MMP_CH;
  constexpr uint KCS = CH / 2;
#ifdef HY4_EXP_2X
  constexpr uint LOOPS = 2;
#else
  constexpr uint LOOPS = 1;
#endif
  constexpr uint KC = KCS * LOOPS;
#ifdef HY4_EXP_DB
  threadgroup act4_t banks[2][2][KC][8][32];
#else
  threadgroup act4_t Wt[2][KC][8][32];
#endif
  uint z = tg.z, ty = tg.y;
  if (a.rm) { const uint wt = wtile[tg.y]; z = wt >> 16; ty = wt & 0xFFFFu; }
  if (z >= nslots[0]) return;
  const uint count = a.ldx == 1 ? a.M : rcnt[z], off = a.ldx == 1 ? z * a.M : roff[z];
  if (ty * CH * 16 >= count) return;
  W += size_t(slots[z]) * a.wstride;
  S += size_t(slots[z]) * a.sstride;
  if (a.ldx == 1) X += size_t(z) * a.xstride;
  const uint N32 = a.N / 32;
  const uint nf0 = tg.x * 2;
#ifdef HY4_EXP_K
  constexpr bool has1 = true;
#else
  const bool has1 = (nf0 + 1) < N32;
#endif
  const uint rb = ty * CH + sg;
#ifdef HY4_EXP_K
  constexpr uint KS = HY4_EXP_K / 32, G = HY4_EXP_K / GS;
#else
  const uint KS = a.K / 32, G = a.K / (WBITS == 40 ? 16 : GS);
#endif
  const uint KPG = (WBITS == 40) ? 1u : (GS / 32u);
  const bool live = rb * 16 < count;
  const uint Mloc = live ? min(16u, count - rb * 16) : 0;
  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<act_t, act_t, float>();
  auto wb = op.template get_right_input_cooperative_tensor<act_t, act_t, float>();
  auto c0 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  auto c1 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  const ushort n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1), m0 = ((l >> 1) & 3) + 4 * (l >> 4);
#ifdef CONTIG_X
  X += size_t((a.ldx == 2 ? (off >> 4) : 0u) + rb) * KS * 64;
#else
  uint goff[2][2];
  bool gok[2];
  for (int r = 0; r < 2; r++) {
    const uint i = rb * 16 + m0 + 8 * r;
    gok[r] = i < count;
    const uint src = !gok[r] ? 0u : a.ldx == 0 ? rlist[off + i] : a.ldx == 1 ? i : off + i;
    for (int hh = 0; hh < 2; hh++) goff[hh][r] = frag_off(src, n0 + 16 * hh, a.K);
  }
#endif
#ifdef H4_EXP_XFIRST
  // Issue the next activation load ahead of the weight exchange. For
  // incomplete groups the extra values feed only discarded outputs.
  uint2 next_x[4];
  for (uint q = 0; q < 4; ++q)
    next_x[q] = *(const device uint2*)((const device act_t*)X + goff[q>>1][q&1]);
#endif
  const uint uf = sg / KCS, first_k = sg % KCS;
  device const WLOAD* Wpu = W + (size_t(nf0 + (uf && has1 ? 1u : 0u)) * KS * 32 + l) * WV;
  device const half* Sp0 = S + size_t(nf0) * G * 32;
  device const half* Sp1 = has1 ? S + size_t(nf0 + 1) * G * 32 : Sp0;
#ifdef HY4_EXP_PIPE
  WLOAD pipe_data[LOOPS][WV];
  for (uint j = 0; j < LOOPS; ++j)
    for (uint q = 0; q < WV; ++q) pipe_data[j][q] = Wpu[size_t(first_k + j * KCS) * 32 * WV + q];
#endif
  float acc0[16], acc1[16];
  for (int i = 0; i < 16; i++) { acc0[i] = 0.0f; acc1[i] = 0.0f; c0[i] = 0.0f; c1[i] = 0.0f; }
  for (uint kc = 0; kc < KS; kc += KC) {
#ifdef HY4_EXP_K
    constexpr uint nch = KC;
#else
    const uint nch = min(KC, KS - kc);
#endif
#ifdef HY4_EXP_DB
    threadgroup act4_t (*Wt)[KC][8][32] = banks[(kc / KC) & 1];
#else
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
#pragma clang loop unroll(full)
    for (uint j = 0; j < LOOPS; ++j) {
      const uint uk = first_k + j * KCS;
      if (uk >= nch || (uf != 0 && !has1)) continue;
      WLOAD v[WV];
#ifdef HY4_EXP_PIPE
      for (int q = 0; q < WV; q++) v[q] = pipe_data[j][q];
      if (kc + KC < KS)
        for (int q = 0; q < WV; q++) pipe_data[j][q] = Wpu[size_t(kc + KC + uk) * 32 * WV + q];
#else
      for (int q = 0; q < WV; q++) v[q] = Wpu[size_t(kc + uk) * 32 * WV + q];
#endif
      act_t e[32];
#if WBITS == 40
      device const half* Spu = uf ? Sp1 : Sp0;
      const uint ks_u = kc + uk;
      unpack_w(v, e, Spu + (2 * ks_u) * 32, Spu + (2 * ks_u + 1) * 32, m0);
#else
      unpack_w(v, e);
#endif
      for (int q = 0; q < 8; q++)
        Wt[uf][uk][q][l] = act4_t(e[4 * q], e[4 * q + 1], e[4 * q + 2], e[4 * q + 3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!live) continue;
#ifdef H4_EXP_UNROLL
#pragma clang loop unroll(full)
#endif
    for (uint u = 0; u < nch; u++) {
      const uint ks = kc + u;
#ifdef CONTIG_X
      const device act4_t* xp4 = (const device act4_t*)(X + (ks * 32 + l) * 2);
      for (int q = 0; q < 4; q++) {
        const act4_t xv = xp4[q];
        xa[4 * q] = xv.x; xa[4 * q + 1] = xv.y; xa[4 * q + 2] = xv.z; xa[4 * q + 3] = xv.w;
      }
#else
      for (int hh = 0; hh < 2; hh++)
        for (int r = 0; r < 2; r++) {
#ifdef H4_EXP_XFIRST
          const uint2 w = next_x[2*hh+r];
          if (ks + 1 < KS)
            next_x[2*hh+r] = *(const device uint2*)((const device act_t*)X + goff[hh][r] + (ks+1)*512);
#elif defined(H4_EXP_XALL)
          const uint2 w = *(const device uint2*)((const device act_t*)X + goff[hh][r] + ks * 512);
#else
          const uint2 w = gok[r] ? *(const device uint2*)((const device act_t*)X + goff[hh][r] + ks * 512) : uint2(0);
#endif
          const act4_t b4 = as_type<act4_t>(w);
          for (int e = 0; e < 4; e++) xa[hh * 8 + r * 4 + e] = b4[e];
        }
#endif
      for (int q = 0; q < 8; q++) {
        const act4_t wv = Wt[0][u][q][l];
        wb[4 * q] = wv.x; wb[4 * q + 1] = wv.y; wb[4 * q + 2] = wv.z; wb[4 * q + 3] = wv.w;
      }
      op.run(xa, wb, c0);
      if (has1) {
        for (int q = 0; q < 8; q++) {
          const act4_t wv = Wt[1][u][q][l];
          wb[4 * q] = wv.x; wb[4 * q + 1] = wv.y; wb[4 * q + 2] = wv.z; wb[4 * q + 3] = wv.w;
        }
        op.run(xa, wb, c1);
      }
#if WBITS != 40 && WBITS != 16
      if ((ks + 1) % KPG == 0) {
        const uint gi = ks / KPG;
        const device half* sp0 = Sp0 + gi * 32;
        float s8[8];
#ifdef H4_EXP_SCALES
          const half value0 = sp0[l];
          for (uint j = 0; j < 8; ++j)
            s8[j] = float(simd_shuffle(value0, ushort(n0 + (j & 3) + 16*(j >> 2))));
#elif defined(HY4_EXP_VEC)
          const half4 lo0 = *(device const half4*)(sp0 + n0);
          const half4 hi0 = *(device const half4*)(sp0 + n0 + 16);
          for (int q4 = 0; q4 < 4; q4++) { s8[q4] = float(lo0[q4]); s8[4 + q4] = float(hi0[q4]); }
#else
        for (int q4 = 0; q4 < 4; q4++) { s8[q4] = float(sp0[n0 + q4]); s8[4 + q4] = float(sp0[n0 + 16 + q4]); }
#endif
        for (int i = 0; i < 16; i++) { acc0[i] = fma(c0[i], s8[(i & 3) + 4 * (i >> 3)], acc0[i]); c0[i] = 0.0f; }
        if (has1) {
          const device half* sp1 = Sp1 + gi * 32;
#ifdef H4_EXP_SCALES
          const half value1 = sp1[l];
          for (uint j = 0; j < 8; ++j)
            s8[j] = float(simd_shuffle(value1, ushort(n0 + (j & 3) + 16*(j >> 2))));
#elif defined(HY4_EXP_VEC)
          const half4 lo1 = *(device const half4*)(sp1 + n0);
          const half4 hi1 = *(device const half4*)(sp1 + n0 + 16);
          for (int q4 = 0; q4 < 4; q4++) { s8[q4] = float(lo1[q4]); s8[4 + q4] = float(hi1[q4]); }
#else
          for (int q4 = 0; q4 < 4; q4++) { s8[q4] = float(sp1[n0 + q4]); s8[4 + q4] = float(sp1[n0 + 16 + q4]); }
#endif
          for (int i = 0; i < 16; i++) { acc1[i] = fma(c1[i], s8[(i & 3) + 4 * (i >> 3)], acc1[i]); c1[i] = 0.0f; }
        }
      }
#endif
    }
  }
  if (!live) return;
#if WBITS == 40 || WBITS == 16
  for (int i = 0; i < 16; i++) { acc0[i] = c0[i]; if (has1) acc1[i] = c1[i]; }
#endif
  const uint nb0 = nf0 * 32, row0 = off + rb * 16;
#if EPI == 3
  epi3_regs(acc0, nb0, Mloc, row0, n0, m0, E0, a);
  if (has1) epi3_regs(acc1, nb0 + 32, Mloc, row0, n0, m0, E0, a);
  return;
#elif EPI == 5
  // ERNIE-5.5 HCA wo_a fused gate*sigm + frag_a pack (ldx == 1, z = group 0..7, a.R = 8192, a.H = g_stride=40960, a.HC = g_off=32768)
  {
    const uint m_base = rb * 16u;
    for (int i = 0; i < 16; i++) {
      const uint m = m0 + 8 * ((i >> 2) & 1), n = nb0 + n0 + (i & 3) + 16 * (i >> 3);
      if (m < Mloc) {
        const uint col = z * a.N + n;
        const float gv = E1[size_t(m_base + m) * a.H + a.HC + col];
        E0[frag_off(m_base + m, col, a.R)] = act_t(acc0[i] * esigm(gv));
      }
    }
    if (has1) {
      const uint nb1 = nb0 + 32;
      for (int i = 0; i < 16; i++) {
        const uint m = m0 + 8 * ((i >> 2) & 1), n = nb1 + n0 + (i & 3) + 16 * (i >> 3);
        if (m < Mloc) {
          const uint col = z * a.N + n;
          const float gv = E1[size_t(m_base + m) * a.H + a.HC + col];
          E0[frag_off(m_base + m, col, a.R)] = act_t(acc1[i] * esigm(gv));
        }
      }
    }
  }
  return;
#endif
#ifdef H4_GROUP_Q
  // Store the BF16 left operand of QK in the exact same head/key
  // permutation as the small-batch query kernel.
  for (int i = 0; i < 16; ++i) {
    const uint m = m0 + 8*((i>>2)&1), n = nb0+n0+(i&3)+16*(i>>3);
    if (m < Mloc) {
      const uint k = (n & ~31u) | ((n & 7u)<<2) | ((n>>3)&3u);
      const uint base = ((z>>4)*a.M+rb*16+m)*8192u;
      const uint off = base + frag_off(z&15u,k,512u);
      ((device bfloat*)Y)[off] = bfloat(acc0[i]);
      ((device bfloat*)Y)[off+512] = bfloat(acc1[i]);
    }
  }
#elif defined(YD_BF16) && YD_BF16 == 1
  device bfloat* Yb = (device bfloat*)Y + size_t(row0) * a.N;
  for (int i = 0; i < 16; i++) {
    const uint m = m0 + 8 * ((i >> 2) & 1), n = nb0 + n0 + (i & 3) + 16 * (i >> 3);
    if (m < Mloc) Yb[m * a.N + n] = bfloat(acc0[i]);
  }
  if (has1) {
    const uint nb1 = nb0 + 32;
    for (int i = 0; i < 16; i++) {
      const uint m = m0 + 8 * ((i >> 2) & 1), n = nb1 + n0 + (i & 3) + 16 * (i >> 3);
      if (m < Mloc) Yb[m * a.N + n] = bfloat(acc1[i]);
    }
  }
#else
  device float* Yb = Y + size_t(row0) * a.N;
  for (int i = 0; i < 16; i++) {
    const uint m = m0 + 8 * ((i >> 2) & 1), n = nb0 + n0 + (i & 3) + 16 * (i >> 3);
    if (m < Mloc) Yb[m * a.N + n] = acc0[i];
  }
  epilogue(Yb, a.N, nb0, Mloc, row0, l, E0 - 0, E1, E2, a);
  if (has1) {
    const uint nb1 = nb0 + 32;
    for (int i = 0; i < 16; i++) {
      const uint m = m0 + 8 * ((i >> 2) & 1), n = nb1 + n0 + (i & 3) + 16 * (i >> 3);
      if (m < Mloc) Yb[m * a.N + n] = acc1[i];
    }
    epilogue(Yb, a.N, nb1, Mloc, row0, l, E0 - 0, E1, E2, a);
  }
#endif
#else
  constexpr uint CH = MMP_CH;
  threadgroup act_t Wt[CH][4][32][8];
  uint z = tg.z, ty = tg.y;
  if (a.rm) { const uint wt = wtile[tg.y]; z = wt >> 16; ty = wt & 0xFFFFu; }
  if (z >= nslots[0]) return;
  const uint count = a.ldx == 1 ? a.M : rcnt[z], off = a.ldx == 1 ? z * a.M : roff[z];
  if (ty * CH * 16 >= count) return;
  W += size_t(slots[z]) * a.wstride;
  S += size_t(slots[z]) * a.sstride;
  if (a.ldx == 1) X += size_t(z) * a.xstride;
  const uint nf = tg.x, rb = ty * CH + sg;
  const uint KS = a.K / 32, G = a.K / (WBITS == 40 ? 16 : GS);
  const uint KPG = (WBITS == 40) ? 1u : (GS / 32u);
#ifndef MMP_FAST
#define MMP_FAST 0
#endif
#if MMP_FAST == 0
  const uint sks = G / (a.ksplit * a.sgs) * KPG;
#endif
  const bool live = rb * 16 < count;
  const uint Mloc = live ? min(16u, count - rb * 16) : 0;
  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<act_t, act_t, float>();
  auto wb = op.template get_right_input_cooperative_tensor<act_t, act_t, float>();
  auto c = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  const ushort n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1), m0 = ((l >> 1) & 3) + 4 * (l >> 4);
  // this lane's two source rows (m0, m0 + 8 of the block) and their frag offsets at k-step 0
  uint goff[2][2];
  bool gok[2];
  for (int r = 0; r < 2; r++) {
    const uint i = rb * 16 + m0 + 8 * r;
    gok[r] = i < count;
    const uint src = !gok[r] ? 0u : a.ldx == 0 ? rlist[off + i] : a.ldx == 1 ? i : off + i;
    for (int hh = 0; hh < 2; hh++) goff[hh][r] = frag_off(src, n0 + 16 * hh, a.K);
  }
  device const WLOAD* Wp = W + (size_t(nf) * KS * 32 + l) * WV;
  device const half* Sp = S + size_t(nf) * G * 32;
#if MMP_FAST == 1
  float acc[16];
  for (int i = 0; i < 16; i++) { acc[i] = 0.0f; c[i] = 0.0f; }
#else
  float acc[16], r1[16], r2[16];
  for (int i = 0; i < 16; i++) { acc[i] = 0.0f; r1[i] = 0.0f; r2[i] = 0.0f; c[i] = 0.0f; }
#endif
  for (uint kc = 0; kc < KS; kc += CH) {
    const uint nch = min(CH, KS - kc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < nch) {
      WLOAD v[WV];
      for (int q = 0; q < WV; q++) v[q] = Wp[size_t(kc + sg) * 32 * WV + q];
      act_t e[32];
      unpack_w(v, e);
      for (int q = 0; q < 4; q++)
        for (int i = 0; i < 8; i++) Wt[sg][q][l][i] = e[q * 8 + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!live) continue;
    for (uint u = 0; u < nch; u++) {
      const uint ks = kc + u;
      for (int hh = 0; hh < 2; hh++)
        for (int r = 0; r < 2; r++) {
          const uint2 w = gok[r] ? *(const device uint2*)((const device act_t*)X + goff[hh][r] + ks * 512) : uint2(0);
          const act4_t b4 = as_type<act4_t>(w);
          for (int e = 0; e < 4; e++) xa[hh * 8 + r * 4 + e] = b4[e];
        }
      for (int q = 0; q < 4; q++)
        for (int i = 0; i < 8; i++) wb[q * 8 + i] = Wt[u][q][l][i];
      op.run(xa, wb, c);
#if WBITS == 16
#if MMP_FAST == 0
      if ((ks + 1) % sks == 0) {
        for (int i = 0; i < 16; i++) { acc[i] = c[i]; c[i] = 0.0f; }
      }
#endif
#else
      if ((ks + 1) % KPG == 0) {
        const device half* sp = Sp + (ks / KPG) * 32;
        float s8[8];
        for (int q4 = 0; q4 < 4; q4++) { s8[q4] = float(sp[n0 + q4]); s8[4 + q4] = float(sp[n0 + 16 + q4]); }
        for (int i = 0; i < 16; i++) { acc[i] = fma(c[i], s8[(i & 3) + 4 * (i >> 3)], acc[i]); c[i] = 0.0f; }
      }
#endif
#if MMP_FAST == 0
      if ((ks + 1) % sks == 0) {
        const uint q = ks / sks, sl = q % a.sgs, split = q / a.sgs;
        if (a.sgs > 1) {
          if (sl == 0) for (int i = 0; i < 16; i++) r1[i] = 0.0f;
          for (int i = 0; i < 16; i++) r1[i] += acc[i];
        } else {
          for (int i = 0; i < 16; i++) r1[i] = acc[i];
        }
        for (int i = 0; i < 16; i++) acc[i] = 0.0f;
        if (sl == a.sgs - 1) {
          if (a.ksplit > 1) {
            if (split == 0) for (int i = 0; i < 16; i++) r2[i] = 0.0f;
            for (int i = 0; i < 16; i++) r2[i] += r1[i];
          } else {
            for (int i = 0; i < 16; i++) r2[i] = r1[i];
          }
        }
      }
#endif
    }
  }
  if (!live) return;
  const uint nb = nf * 32, row0 = off + rb * 16;
#if MMP_FAST == 1
#define MMPG_OUT acc
#else
#define MMPG_OUT r2
#endif
#if EPI == 3
  epi3_regs(MMPG_OUT, nb, Mloc, row0, n0, m0, E0, a);
  return;
#endif
  device float* Yb = Y + size_t(row0) * a.N;
  for (int i = 0; i < 16; i++) {
    const uint m = m0 + 8 * ((i >> 2) & 1), n = nb + n0 + (i & 3) + 16 * (i >> 3);
    if (m < Mloc) Yb[m * a.N + n] = MMPG_OUT[i];
  }
  // epilogue rows are compact rows row0.. of E0 (EPI 3 frag of K = R), not per slot
  epilogue(Yb, a.N, nb, Mloc, row0, l, E0 - 0, E1, E2, a);
#undef MMPG_OUT
#endif
}
#endif

#if WBITS == 2 || WBITS == 20
#define W2_LO ((WBITS == 2) ? 0.2998046875h : 0.333251953125h)
#define W2_V(c) ((c) == 0 ? -1.0h : (c) == 1 ? -W2_LO : (c) == 2 ? W2_LO : 1.0h)
#define W2_E(b) half4(W2_V((b)&3), W2_V(((b)>>2)&3), W2_V(((b)>>4)&3), W2_V(((b)>>6)&3))
#define W2_R4(b) W2_E(b), W2_E((b)+1), W2_E((b)+2), W2_E((b)+3)
#define W2_R16(b) W2_R4(b), W2_R4((b)+4), W2_R4((b)+8), W2_R4((b)+12)
#define W2_R64(b) W2_R16(b), W2_R16((b)+16), W2_R16((b)+32), W2_R16((b)+48)
constant half4 W2_LUT256[256] = { W2_R64(0), W2_R64(64), W2_R64(128), W2_R64(192) };
#undef W2_R64
#undef W2_R16
#undef W2_R4
#undef W2_E
#undef W2_V
#undef W2_LO
#endif

static inline uint mm1_frag_off_m0(uint k) {
  const uint kk = k & 31u;
  const uint l = ((kk >> 2) & 1u) | (((kk >> 3) & 1u) << 3);
  const uint i = (kk & 3u) | ((kk >> 4) << 3);
  return (k >> 5) * 512u + l * 16u + i;
}

static inline float mm1_situ(float g, float u, float beta, float lbeta) {
  float ga = beta * tanh(g / beta) / (1.0f + exp(-g));
  float ua = (lbeta > 0.0f) ? (lbeta * tanh(u / lbeta)) : u;
  return ga * ua;
}

static inline float mm1_h4_swiglu(float g, float u) {
#ifdef SWIGLU_LIMIT
  return xsilu(min(g, float(SWIGLU_LIMIT))) * clamp(u, -float(SWIGLU_LIMIT), float(SWIGLU_LIMIT));
#else
  return xsilu(g) * u;
#endif
}

// ==================================================================
// mm1: Dedicated M=1 SIMD matvec directly on register-direct W2/W4/W8 weights
// and row-0 bf16 frags. Zero matmul2d padding, zero mmpart/atomics, 100% coalesced!
// FUSE: 0=plain f32 Y, 1=wo_a/vb gate*sigm + bf16 frag_a, 2=moe_gu SiTU-GLU + bf16 frag_b,
//       3=Hy4 SwiGLU (+ optional SWIGLU_LIMIT) + bf16 frag.
// Grid: (N / 32 / nft, 1, grouped ? nz : 1), TG: (32 * sgs * nft, 1, 1).
// ==================================================================
kernel void mm1(device const WLOAD* W [[buffer(0)]], device const half* S [[buffer(1)]],
                device const uint4* X [[buffer(2)]], device float* Y [[buffer(3)]],
                constant MmArgs& a [[buffer(4)]], device const uint* slots [[buffer(5)]],
#if defined(FUSE) && FUSE == 1
                device const float* gate_buf [[buffer(6)]],
#elif defined(FUSE) && FUSE == 2
                constant float2& situ_p [[buffer(6)]],
#endif
#ifdef MM1_GATED
                device const uint* nslots [[buffer(7)]],
#endif
                uint3 tg [[threadgroup_position_in_grid]],
                ushort sg [[simdgroup_index_in_threadgroup]],
                ushort l [[thread_index_in_simdgroup]],
                ushort sgs_tg [[simdgroups_per_threadgroup]]) {
#ifdef MM1_GATED
  if (tg.z >= nslots[0]) return;
#endif
  threadgroup float sh[32][32]; // up to sgs*nft=32 (4 KB)
  const uint nft = sgs_tg / a.sgs;
  const uint fi = sg / a.sgs;
  const uint sl = sg % a.sgs;
  const uint nf = tg.x * nft + fi;
#ifdef GROUPED
  const uint z = tg.z;
  const uint slot = slots[z];
  W += size_t(slot) * a.wstride;
  S += size_t(slot) * a.sstride;
  X += size_t(z) * a.xstride;
#if !defined(FUSE) || FUSE == 0
  Y += size_t(z) * a.ystride;
#endif
#endif
  const uint KS = a.K / 32u, G = a.K / GS, KPG = GS / 32u;
  const uint gper = G / a.sgs;
  const uint g0 = sl * gper;
  const uint ks0 = g0 * KPG;

  const ushort n_base = ((l >> 1) & 3u) + 4u * (l >> 4);
  const ushort l_x = (l & 1u) | (l & 8u);
  device const WLOAD* Wp = W + (size_t(nf) * KS * 32u + l) * WV;
  device const half* Sp = S + size_t(nf) * G * 32u;
  device const act_t* Xbf = (device const act_t*)X;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

#if (WBITS == 2 || WBITS == 20) && GS == 32 && !(defined(W2_BIT) && W2_BIT)
  // Continuous 2-deep double-buffered W2 g32 matvec (zero cold stalls, half register pressure!)
  if (gper > 0u) {
    uint2 vw0 = Wp[size_t(ks0) * 32u];
    uint2 vw1 = (gper > 1u) ? Wp[size_t(ks0 + 1u) * 32u] : uint2(0);
    for (uint g = 0u; g < gper; g += 2u) {
      const uint ks_b = ks0 + g;
      const uint2 nv0 = (g + 2u < gper) ? Wp[size_t(ks_b + 2u) * 32u] : uint2(0);
      device const act_t* xp0 = Xbf + size_t(ks_b) * 512u + l_x * 16u;
      const half4 x0h = half4(float4(*(device const act4_t*)(xp0)));
      const half4 x1h = half4(float4(*(device const act4_t*)(xp0 + 8u)));
      device const half* sp0 = Sp + (g0 + g) * 32u;
      const float s00 = float(sp0[n_base + 0u]), s01 = float(sp0[n_base + 8u]);
      const float s02 = float(sp0[n_base + 16u]), s03 = float(sp0[n_base + 24u]);
      acc0 = fma(float(dot(W2_LUT256[vw0.x & 255u], x0h) + dot(W2_LUT256[vw0.y & 255u], x1h)), s00, acc0);
      acc1 = fma(float(dot(W2_LUT256[(vw0.x >> 8) & 255u], x0h) + dot(W2_LUT256[(vw0.y >> 8) & 255u], x1h)), s01, acc1);
      acc2 = fma(float(dot(W2_LUT256[(vw0.x >> 16) & 255u], x0h) + dot(W2_LUT256[(vw0.y >> 16) & 255u], x1h)), s02, acc2);
      acc3 = fma(float(dot(W2_LUT256[vw0.x >> 24], x0h) + dot(W2_LUT256[vw0.y >> 24], x1h)), s03, acc3);
      vw0 = nv0;
      if (g + 1u < gper) {
        const uint2 nv1 = (g + 3u < gper) ? Wp[size_t(ks_b + 3u) * 32u] : uint2(0);
        device const act_t* xp1 = Xbf + size_t(ks_b + 1u) * 512u + l_x * 16u;
        const half4 y0h = half4(float4(*(device const act4_t*)(xp1)));
        const half4 y1h = half4(float4(*(device const act4_t*)(xp1 + 8u)));
        device const half* sp1 = sp0 + 32u;
        const float s10 = float(sp1[n_base + 0u]), s11 = float(sp1[n_base + 8u]);
        const float s12 = float(sp1[n_base + 16u]), s13 = float(sp1[n_base + 24u]);
        acc0 = fma(float(dot(W2_LUT256[vw1.x & 255u], y0h) + dot(W2_LUT256[vw1.y & 255u], y1h)), s10, acc0);
        acc1 = fma(float(dot(W2_LUT256[(vw1.x >> 8) & 255u], y0h) + dot(W2_LUT256[(vw1.y >> 8) & 255u], y1h)), s11, acc1);
        acc2 = fma(float(dot(W2_LUT256[(vw1.x >> 16) & 255u], y0h) + dot(W2_LUT256[(vw1.y >> 16) & 255u], y1h)), s12, acc2);
        acc3 = fma(float(dot(W2_LUT256[vw1.x >> 24], y0h) + dot(W2_LUT256[vw1.y >> 24], y1h)), s13, acc3);
        vw1 = nv1;
      }
    }
  }
#elif WBITS == 8
  // Continuous cross-group software-pipelined W8 matvec (zero stalls across group boundaries!)
  if (gper > 0u) {
    uint4 v0 = Wp[size_t(ks0) * 32u * 2u + 0u];
    uint4 v1 = Wp[size_t(ks0) * 32u * 2u + 1u];
    const uint ks_end = ks0 + gper * KPG;
    for (uint g = 0; g < gper; g++) {
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      const uint ks_g = ks0 + g * KPG;
      device const half* sp = Sp + (g0 + g) * 32u;
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma clang loop unroll(full)
      for (uint u = 0; u < KPG; u++) {
        const uint ks = ks_g + u;
        uint4 nv0, nv1;
        if (ks + 1u < ks_end) {
          nv0 = Wp[size_t(ks + 1u) * 32u * 2u + 0u];
          nv1 = Wp[size_t(ks + 1u) * 32u * 2u + 1u];
        }
        if (u == KPG - 1u) {
          s0 = float(sp[n_base + 0u]);
          s1 = float(sp[n_base + 8u]);
          s2 = float(sp[n_base + 16u]);
          s3 = float(sp[n_base + 24u]);
        }
        device const act_t* xp = Xbf + size_t(ks) * 512u + l_x * 16u;
        const float4 x0 = float4(*(device const act4_t*)(xp));
        const float4 x1 = float4(*(device const act4_t*)(xp + 8u));
        c0 += dot(float4(as_type<char4>(v0.x)), x0) + dot(float4(as_type<char4>(v1.x)), x1);
        c1 += dot(float4(as_type<char4>(v0.y)), x0) + dot(float4(as_type<char4>(v1.y)), x1);
        c2 += dot(float4(as_type<char4>(v0.z)), x0) + dot(float4(as_type<char4>(v1.z)), x1);
        c3 += dot(float4(as_type<char4>(v0.w)), x0) + dot(float4(as_type<char4>(v1.w)), x1);
        if (ks + 1u < ks_end) { v0 = nv0; v1 = nv1; }
      }
      acc0 = fma(c0, s0, acc0);
      acc1 = fma(c1, s1, acc1);
      acc2 = fma(c2, s2, acc2);
      acc3 = fma(c3, s3, acc3);
    }
  }
#elif WBITS == 4
  // Continuous cross-group software-pipelined W4 matvec
  if (gper > 0u) {
    uint4 v0 = Wp[size_t(ks0) * 32u];
    const uint ks_end = ks0 + gper * KPG;
    auto dec4_lo = [](uint w) -> float4 {
      return float4(int(w & 15u) - 8, int((w >> 8) & 15u) - 8, int((w >> 16) & 15u) - 8, int((w >> 24) & 15u) - 8);
    };
    auto dec4_hi = [](uint w) -> float4 {
      return float4(int((w >> 4) & 15u) - 8, int((w >> 12) & 15u) - 8, int((w >> 20) & 15u) - 8, int((w >> 28) & 15u) - 8);
    };
    for (uint g = 0; g < gper; g++) {
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      const uint ks_g = ks0 + g * KPG;
      device const half* sp = Sp + (g0 + g) * 32u;
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma clang loop unroll(full)
      for (uint u = 0; u < KPG; u++) {
        const uint ks = ks_g + u;
        uint4 nv0;
        if (ks + 1u < ks_end) nv0 = Wp[size_t(ks + 1u) * 32u];
        if (u == KPG - 1u) {
          s0 = float(sp[n_base + 0u]); s1 = float(sp[n_base + 8u]);
          s2 = float(sp[n_base + 16u]); s3 = float(sp[n_base + 24u]);
        }
        device const act_t* xp = Xbf + size_t(ks) * 512u + l_x * 16u;
        const float4 x0 = float4(*(device const act4_t*)(xp));
        const float4 x1 = float4(*(device const act4_t*)(xp + 8u));
        c0 += dot(dec4_lo(v0.x), x0) + dot(dec4_lo(v0.z), x1);
        c1 += dot(dec4_hi(v0.x), x0) + dot(dec4_hi(v0.z), x1);
        c2 += dot(dec4_lo(v0.y), x0) + dot(dec4_lo(v0.w), x1);
        c3 += dot(dec4_hi(v0.y), x0) + dot(dec4_hi(v0.w), x1);
        if (ks + 1u < ks_end) v0 = nv0;
      }
      acc0 = fma(c0, s0, acc0); acc1 = fma(c1, s1, acc1);
      acc2 = fma(c2, s2, acc2); acc3 = fma(c3, s3, acc3);
    }
  }
#elif WBITS == 41
  // Continuous cross-group software-pipelined MXFP4 (E2M1, GS=32) matvec
  if (gper > 0u) {
    uint4 v0 = Wp[size_t(ks0) * 32u];
    const uint ks_end = ks0 + gper * KPG;
    auto dec_e2m1_lo = [](uint w) -> float4 {
      return float4(E2M1_LUT[w & 15u], E2M1_LUT[(w >> 8) & 15u], E2M1_LUT[(w >> 16) & 15u], E2M1_LUT[(w >> 24) & 15u]);
    };
    auto dec_e2m1_hi = [](uint w) -> float4 {
      return float4(E2M1_LUT[(w >> 4) & 15u], E2M1_LUT[(w >> 12) & 15u], E2M1_LUT[(w >> 20) & 15u], E2M1_LUT[(w >> 28) & 15u]);
    };
    for (uint g = 0; g < gper; g++) {
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      const uint ks_g = ks0 + g * KPG;
      device const half* sp = Sp + (g0 + g) * 32u;
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma clang loop unroll(full)
      for (uint u = 0; u < KPG; u++) {
        const uint ks = ks_g + u;
        uint4 nv0;
        if (ks + 1u < ks_end) nv0 = Wp[size_t(ks + 1u) * 32u];
        if (u == KPG - 1u) {
          s0 = float(sp[n_base + 0u]); s1 = float(sp[n_base + 8u]);
          s2 = float(sp[n_base + 16u]); s3 = float(sp[n_base + 24u]);
        }
        device const act_t* xp = Xbf + size_t(ks) * 512u + l_x * 16u;
        const float4 x0 = float4(*(device const act4_t*)(xp));
        const float4 x1 = float4(*(device const act4_t*)(xp + 8u));
        c0 += dot(dec_e2m1_lo(v0.x), x0) + dot(dec_e2m1_lo(v0.z), x1);
        c1 += dot(dec_e2m1_hi(v0.x), x0) + dot(dec_e2m1_hi(v0.z), x1);
        c2 += dot(dec_e2m1_lo(v0.y), x0) + dot(dec_e2m1_lo(v0.w), x1);
        c3 += dot(dec_e2m1_hi(v0.y), x0) + dot(dec_e2m1_hi(v0.w), x1);
        if (ks + 1u < ks_end) v0 = nv0;
      }
      acc0 = fma(c0, s0, acc0); acc1 = fma(c1, s1, acc1);
      acc2 = fma(c2, s2, acc2); acc3 = fma(c3, s3, acc3);
    }
  }
#elif WBITS == 3
  // 3-bit symmetric int3 (lo2 + hi1, 12 B/lane) matvec
  for (uint g = 0; g < gper; g++) {
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    const uint ks_g = ks0 + g * KPG;
    device const half* sp = Sp + (g0 + g) * 32u;
#pragma clang loop unroll(full)
    for (uint u = 0; u < KPG; u++) {
      const uint ks = ks_g + u;
      device const uint* wp = Wp + size_t(ks) * 32u * 3u;
      const uint lo0 = wp[0], lo1 = wp[1], hi = wp[2];
      device const act_t* xp = Xbf + size_t(ks) * 512u + l_x * 16u;
      const float4 x0 = float4(*(device const act4_t*)(xp));
      const float4 x1 = float4(*(device const act4_t*)(xp + 8u));
      auto dec3 = [](uint lw, uint hw, uint off) -> float4 {
        return float4(
          float(int(((lw >> (2 * (off + 0))) & 3u) | (((hw >> (off + 0)) & 1u) << 2)) - 4),
          float(int(((lw >> (2 * (off + 1))) & 3u) | (((hw >> (off + 1)) & 1u) << 2)) - 4),
          float(int(((lw >> (2 * (off + 2))) & 3u) | (((hw >> (off + 2)) & 1u) << 2)) - 4),
          float(int(((lw >> (2 * (off + 3))) & 3u) | (((hw >> (off + 3)) & 1u) << 2)) - 4));
      };
      c0 += dot(dec3(lo0, hi, 0u), x0) + dot(dec3(lo1, hi >> 16, 0u), x1);
      c1 += dot(dec3(lo0, hi, 4u), x0) + dot(dec3(lo1, hi >> 16, 4u), x1);
      c2 += dot(dec3(lo0, hi, 8u), x0) + dot(dec3(lo1, hi >> 16, 8u), x1);
      c3 += dot(dec3(lo0, hi, 12u), x0) + dot(dec3(lo1, hi >> 16, 12u), x1);
    }
    acc0 = fma(c0, float(sp[n_base + 0u]), acc0);
    acc1 = fma(c1, float(sp[n_base + 8u]), acc1);
    acc2 = fma(c2, float(sp[n_base + 16u]), acc2);
    acc3 = fma(c3, float(sp[n_base + 24u]), acc3);
  }
#else
  for (uint g = 0; g < gper; g++) {
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    const uint ks_g = ks0 + g * KPG;
#pragma clang loop unroll(full)
    for (uint u = 0; u < KPG; u++) {
      const uint ks = ks_g + u;
      device const act_t* xp = Xbf + size_t(ks) * 512u + l_x * 16u;
      const float4 x0 = float4(*(device const act4_t*)(xp));
      const float4 x1 = float4(*(device const act4_t*)(xp + 8u));

#if WBITS == 4
      const uint4 v0 = Wp[size_t(ks) * 32u];
      auto dec4_lo = [](uint w) -> float4 {
        return float4(int(w & 15u) - 8, int((w >> 8) & 15u) - 8, int((w >> 16) & 15u) - 8, int((w >> 24) & 15u) - 8);
      };
      auto dec4_hi = [](uint w) -> float4 {
        return float4(int((w >> 4) & 15u) - 8, int((w >> 12) & 15u) - 8, int((w >> 20) & 15u) - 8, int((w >> 28) & 15u) - 8);
      };
      c0 += dot(dec4_lo(v0.x), x0) + dot(dec4_lo(v0.z), x1);
      c1 += dot(dec4_hi(v0.x), x0) + dot(dec4_hi(v0.z), x1);
      c2 += dot(dec4_lo(v0.y), x0) + dot(dec4_lo(v0.w), x1);
      c3 += dot(dec4_hi(v0.y), x0) + dot(dec4_hi(v0.w), x1);
#elif WBITS == 2 || WBITS == 20
      const uint2 v0 = Wp[size_t(ks) * 32u];
      const half4 x0h = half4(x0);
      const half4 x1h = half4(x1);
      c0 += float(dot(W2_LUT256[v0.x & 255u], x0h)) + float(dot(W2_LUT256[v0.y & 255u], x1h));
      c1 += float(dot(W2_LUT256[(v0.x >> 8) & 255u], x0h)) + float(dot(W2_LUT256[(v0.y >> 8) & 255u], x1h));
      c2 += float(dot(W2_LUT256[(v0.x >> 16) & 255u], x0h)) + float(dot(W2_LUT256[(v0.y >> 16) & 255u], x1h));
      c3 += float(dot(W2_LUT256[v0.x >> 24], x0h)) + float(dot(W2_LUT256[v0.y >> 24], x1h));
#endif
    }
    device const half* sp = Sp + (g0 + g) * 32u;
    acc0 = fma(c0, float(sp[n_base + 0u]), acc0);
    acc1 = fma(c1, float(sp[n_base + 8u]), acc1);
    acc2 = fma(c2, float(sp[n_base + 16u]), acc2);
    acc3 = fma(c3, float(sp[n_base + 24u]), acc3);
  }
#endif

  // Reduce across the 4 lanes sharing the same n_base (bits 0 and 3)
  acc0 += simd_shuffle_xor(acc0, 1); acc0 += simd_shuffle_xor(acc0, 8);
  acc1 += simd_shuffle_xor(acc1, 1); acc1 += simd_shuffle_xor(acc1, 8);
  acc2 += simd_shuffle_xor(acc2, 1); acc2 += simd_shuffle_xor(acc2, 8);
  acc3 += simd_shuffle_xor(acc3, 1); acc3 += simd_shuffle_xor(acc3, 8);

  if (a.sgs == 1u) {
    if ((l & 9u) == 0u) {
#if defined(FUSE) && FUSE == 1
      device bfloat* Ybf = (device bfloat*)Y;
      const uint c0_i = z * a.ystride + nf * 32u + n_base;
      Ybf[mm1_frag_off_m0(c0_i + 0u)] = bfloat(acc0 / (1.0f + exp(-gate_buf[c0_i + 0u])));
      Ybf[mm1_frag_off_m0(c0_i + 8u)] = bfloat(acc1 / (1.0f + exp(-gate_buf[c0_i + 8u])));
      Ybf[mm1_frag_off_m0(c0_i + 16u)] = bfloat(acc2 / (1.0f + exp(-gate_buf[c0_i + 16u])));
      Ybf[mm1_frag_off_m0(c0_i + 24u)] = bfloat(acc3 / (1.0f + exp(-gate_buf[c0_i + 24u])));
#elif defined(FUSE) && FUSE == 2
      device bfloat* Ybf = (device bfloat*)Y + size_t(z) * a.ystride;
      const uint c0_i = nf * 16u + n_base;
      Ybf[mm1_frag_off_m0(c0_i + 0u)] = bfloat(mm1_situ(acc0, acc2, situ_p.x, situ_p.y));
      Ybf[mm1_frag_off_m0(c0_i + 8u)] = bfloat(mm1_situ(acc1, acc3, situ_p.x, situ_p.y));
#elif defined(FUSE) && FUSE == 3
      device bfloat* Ybf = (device bfloat*)Y
#ifdef GROUPED
          + size_t(z) * a.ystride
#endif
          ;
      const uint c0_i = nf * 16u + n_base;
      Ybf[mm1_frag_off_m0(c0_i + 0u)] = bfloat(mm1_h4_swiglu(acc0, acc2));
      Ybf[mm1_frag_off_m0(c0_i + 8u)] = bfloat(mm1_h4_swiglu(acc1, acc3));
#else
      device float* Yo = Y + nf * 32u;
      Yo[n_base + 0u] = acc0;
      Yo[n_base + 8u] = acc1;
      Yo[n_base + 16u] = acc2;
      Yo[n_base + 24u] = acc3;
#endif
    }
    return;
  }

  if ((l & 9u) == 0u) {
    sh[sg][n_base + 0u] = acc0;
    sh[sg][n_base + 8u] = acc1;
    sh[sg][n_base + 16u] = acc2;
    sh[sg][n_base + 24u] = acc3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sl != 0u) return;

  const uint base_sg = fi * a.sgs;
  float sum = 0.0f;
  for (uint s = 0; s < a.sgs; s++) sum += sh[base_sg + s][l];

#if defined(FUSE) && FUSE == 1
  const uint c_i = z * a.ystride + nf * 32u + l;
  ((device bfloat*)Y)[mm1_frag_off_m0(c_i)] = bfloat(sum / (1.0f + exp(-gate_buf[c_i])));
#elif defined(FUSE) && FUSE == 2
  const float uv = simd_shuffle_xor(sum, 16);
  if (l < 16u) {
    device bfloat* Ybf = (device bfloat*)Y + size_t(z) * a.ystride;
    Ybf[mm1_frag_off_m0(nf * 16u + l)] = bfloat(mm1_situ(sum, uv, situ_p.x, situ_p.y));
  }
#elif defined(FUSE) && FUSE == 3
  const float uv = simd_shuffle_xor(sum, 16);
  if (l < 16u) {
    device bfloat* Ybf = (device bfloat*)Y
#ifdef GROUPED
        + size_t(z) * a.ystride
#endif
        ;
    Ybf[mm1_frag_off_m0(nf * 16u + l)] = bfloat(mm1_h4_swiglu(sum, uv));
  }
#else
  Y[nf * 32u + l] = sum;
#endif
}

#if GS >= 32
// Quantize bf16 frag activations [M, K] -> int8 frag X8 + per-(row, group) float scale Xs.
// Grid: (K / GS, (M + 15) / 16, 1), 32 threads (1 simdgroup) per TG.
struct Q8Args { uint M, K; };
kernel void frag_q8(device const uint4* X [[buffer(0)]], device uint4* X8 [[buffer(1)]],
                    device float* Xs [[buffer(2)]], constant Q8Args& a [[buffer(3)]],
                    uint2 tg [[threadgroup_position_in_grid]], ushort l [[thread_index_in_simdgroup]]) {
  constexpr uint KPG = GS / 32u;
  const uint gi = tg.x, rb = tg.y, KS = a.K / 32u, G = a.K / GS;
  const ushort m0 = ((l >> 1) & 3) + 4 * (l >> 4), n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1);
  act4_t xv[KPG][4];
  float amax0 = 0.0f, amax1 = 0.0f;
#pragma clang loop unroll(full)
  for (uint u = 0; u < KPG; u++) {
    const uint ks = gi * KPG + u;
    const device act4_t* xp4 = (const device act4_t*)(X + ((size_t(rb) * KS + ks) * 32 + l) * 2);
#pragma clang loop unroll(full)
    for (int q = 0; q < 4; q++) {
      const act4_t b = xp4[q];
      xv[u][q] = b;
      const float m = max(max(fabs(float(b.x)), fabs(float(b.y))), max(fabs(float(b.z)), fabs(float(b.w))));
      if (q & 1) amax1 = max(amax1, m); else amax0 = max(amax0, m);
    }
  }
  amax0 = max(amax0, simd_shuffle_xor(amax0, 1));
  amax0 = max(amax0, simd_shuffle_xor(amax0, 8));
  amax1 = max(amax1, simd_shuffle_xor(amax1, 1));
  amax1 = max(amax1, simd_shuffle_xor(amax1, 8));
  const float inv0 = amax0 > 0.0f ? (127.0f / amax0) : 0.0f;
  const float inv1 = amax1 > 0.0f ? (127.0f / amax1) : 0.0f;
  const uint row0 = rb * 16u + m0;
  if (n0 == 0) {
    if (row0 < a.M) Xs[size_t(row0) * G + gi] = amax0 * (1.0f / 127.0f);
    if (row0 + 8u < a.M) Xs[size_t(row0 + 8u) * G + gi] = amax1 * (1.0f / 127.0f);
  }
#pragma clang loop unroll(full)
  for (uint u = 0; u < KPG; u++) {
    const uint ks = gi * KPG + u;
    uint out4[4];
#pragma clang loop unroll(full)
    for (int q = 0; q < 4; q++) {
      const float inv = (q & 1) ? inv1 : inv0;
      const act4_t b = xv[u][q];
      const char4 c4 = char4(
          int8_t(clamp(rint(float(b.x) * inv), -127.0f, 127.0f)),
          int8_t(clamp(rint(float(b.y) * inv), -127.0f, 127.0f)),
          int8_t(clamp(rint(float(b.z) * inv), -127.0f, 127.0f)),
          int8_t(clamp(rint(float(b.w) * inv), -127.0f, 127.0f)));
      out4[q] = as_type<uint>(c4);
    }
    X8[(size_t(rb) * KS + ks) * 32 + l] = uint4(out4[0], out4[1], out4[2], out4[3]);
  }
}
#endif

#if WBITS == 8 && GS >= 32
// ==================================================================
// mm_sm: Dedicated small-M (M <= MAXM) SIMD matvec for W8 dense / HC / narrow-N shapes.
// One row per tg.z (zero register spill, 100% bit-identical across M=1..16), zero 16-row
// matmul2d padding, register-direct EPI 0/1/2, supports sgs up to 16 (no ksplit atomics
// ==================================================================
// mm_sm: Dedicated small-M (M <= MAXM) SIMD matvec for W8 & W4 dense / HC / narrow-N shapes.
// Supports Metal [[function_constant(0)]] FC_EPI (0=plain, 1=HC down SiLU, 2=HC up 4-stream mix)
// so all 3 epilogues specialize from a single compiled MTLLibrary with zero DCE overhead.
// Grid: (N / 32 / nft, ksplit, M), TG: (32 * sgs * nft, 1, 1).
// ==================================================================
constant int FC_EPI [[function_constant(0)]];
constant bool HAS_FC_EPI = is_function_constant_defined(FC_EPI);

kernel void mm_sm(device const WLOAD* W [[buffer(0)]], device const half* S [[buffer(1)]],
                  device const uint4* X [[buffer(2)]], device float* part [[buffer(3)]],
                  device float* Y [[buffer(4)]], constant MmArgs& a [[buffer(5)]],
                  device atomic_uint* counters [[buffer(8)]],
                  device act_t* e0 [[buffer(9)]], device const float* e1 [[buffer(10)]],
                  device float* e2 [[buffer(11)]],
                  uint3 tg [[threadgroup_position_in_grid]],
                  ushort sg [[simdgroup_index_in_threadgroup]],
                  ushort l [[thread_index_in_simdgroup]],
                  ushort sgs_tg [[simdgroups_per_threadgroup]]) {
  threadgroup float sh[16][32];
  const uint nft = sgs_tg / a.sgs;
  const uint fi = sg / a.sgs;
  const uint sl = sg % a.sgs;
  const uint nf = tg.x * nft + fi;
  const uint r = tg.z;

  const uint KS = a.K / 32u, G = a.K / GS, KPG = GS / 32u;
  const uint g_split = G / a.ksplit;
  const uint gper = g_split / a.sgs;
  const uint g0 = tg.y * g_split + sl * gper;
  const uint ks0 = g0 * KPG;

  const ushort n_base = ((l >> 1) & 3u) + 4u * (l >> 4);
  const ushort l_x = (l & 1u) | (l & 8u);
  const ushort lx_m = l_x | ((r & 3u) << 1) | (((r >> 2) & 1u) << 4);
  const ushort i_m = ((r >> 3) & 1u) << 2;
  device const WLOAD* Wp = W + (size_t(nf) * KS * 32u + l) * WV;
  device const half* Sp = S + size_t(nf) * G * 32u;
  device const act_t* Xbf = (device const act_t*)X + size_t(r >> 4) * KS * 512u + lx_m * 16u + i_m;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

#if WBITS == 8
  if (gper > 0u) {
    uint4 v0 = Wp[size_t(ks0) * 32u * 2u + 0u];
    uint4 v1 = Wp[size_t(ks0) * 32u * 2u + 1u];
    const uint ks_end = ks0 + gper * KPG;
    for (uint g = 0; g < gper; g++) {
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      const uint ks_g = ks0 + g * KPG;
      device const half* sp = Sp + (g0 + g) * 32u;
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma clang loop unroll(full)
      for (uint u = 0; u < KPG; u++) {
        const uint ks = ks_g + u;
        uint4 nv0, nv1;
        if (ks + 1u < ks_end) {
          nv0 = Wp[size_t(ks + 1u) * 32u * 2u + 0u];
          nv1 = Wp[size_t(ks + 1u) * 32u * 2u + 1u];
        }
        if (u == KPG - 1u) {
          s0 = float(sp[n_base + 0u]);
          s1 = float(sp[n_base + 8u]);
          s2 = float(sp[n_base + 16u]);
          s3 = float(sp[n_base + 24u]);
        }
        device const act_t* xp = Xbf + size_t(ks) * 512u;
        const float4 x0 = float4(*(device const act4_t*)(xp));
        const float4 x1 = float4(*(device const act4_t*)(xp + 8u));
        c0 += dot(float4(as_type<char4>(v0.x)), x0) + dot(float4(as_type<char4>(v1.x)), x1);
        c1 += dot(float4(as_type<char4>(v0.y)), x0) + dot(float4(as_type<char4>(v1.y)), x1);
        c2 += dot(float4(as_type<char4>(v0.z)), x0) + dot(float4(as_type<char4>(v1.z)), x1);
        c3 += dot(float4(as_type<char4>(v0.w)), x0) + dot(float4(as_type<char4>(v1.w)), x1);
        if (ks + 1u < ks_end) { v0 = nv0; v1 = nv1; }
      }
      acc0 = fma(c0, s0, acc0);
      acc1 = fma(c1, s1, acc1);
      acc2 = fma(c2, s2, acc2);
      acc3 = fma(c3, s3, acc3);
    }
  }
#elif WBITS == 4
  if (gper > 0u) {
    uint4 v0 = Wp[size_t(ks0) * 32u];
    const uint ks_end = ks0 + gper * KPG;
    auto dec4_lo = [](uint w) -> float4 {
      return float4(int(w & 15u) - 8, int((w >> 8) & 15u) - 8, int((w >> 16) & 15u) - 8, int((w >> 24) & 15u) - 8);
    };
    auto dec4_hi = [](uint w) -> float4 {
      return float4(int((w >> 4) & 15u) - 8, int((w >> 12) & 15u) - 8, int((w >> 20) & 15u) - 8, int((w >> 28) & 15u) - 8);
    };
    for (uint g = 0; g < gper; g++) {
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      const uint ks_g = ks0 + g * KPG;
      device const half* sp = Sp + (g0 + g) * 32u;
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma clang loop unroll(full)
      for (uint u = 0; u < KPG; u++) {
        const uint ks = ks_g + u;
        uint4 nv0;
        if (ks + 1u < ks_end) nv0 = Wp[size_t(ks + 1u) * 32u];
        if (u == KPG - 1u) {
          s0 = float(sp[n_base + 0u]);
          s1 = float(sp[n_base + 8u]);
          s2 = float(sp[n_base + 16u]);
          s3 = float(sp[n_base + 24u]);
        }
        device const act_t* xp = Xbf + size_t(ks) * 512u;
        const float4 x0 = float4(*(device const act4_t*)(xp));
        const float4 x1 = float4(*(device const act4_t*)(xp + 8u));
        c0 += dot(dec4_lo(v0.x), x0) + dot(dec4_lo(v0.z), x1);
        c1 += dot(dec4_hi(v0.x), x0) + dot(dec4_hi(v0.z), x1);
        c2 += dot(dec4_lo(v0.y), x0) + dot(dec4_lo(v0.w), x1);
        c3 += dot(dec4_hi(v0.y), x0) + dot(dec4_hi(v0.w), x1);
        if (ks + 1u < ks_end) v0 = nv0;
      }
      acc0 = fma(c0, s0, acc0);
      acc1 = fma(c1, s1, acc1);
      acc2 = fma(c2, s2, acc2);
      acc3 = fma(c3, s3, acc3);
    }
  }
#endif

  acc0 += simd_shuffle_xor(acc0, 1); acc0 += simd_shuffle_xor(acc0, 8);
  acc1 += simd_shuffle_xor(acc1, 1); acc1 += simd_shuffle_xor(acc1, 8);
  acc2 += simd_shuffle_xor(acc2, 1); acc2 += simd_shuffle_xor(acc2, 8);
  acc3 += simd_shuffle_xor(acc3, 1); acc3 += simd_shuffle_xor(acc3, 8);
  if ((l & 9u) == 0u) {
    sh[sg][n_base + 0u] = acc0;
    sh[sg][n_base + 8u] = acc1;
    sh[sg][n_base + 16u] = acc2;
    sh[sg][n_base + 24u] = acc3;
  }
  if (a.sgs > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
  else simdgroup_barrier(mem_flags::mem_threadgroup);
  if (sl != 0u) return;

  const uint base_sg = fi * a.sgs;
  float val = 0.0f;
  for (uint si = 0; si < a.sgs; si++) val += sh[base_sg + si][l];

  const uint col = nf * 32u + l;
  if (a.ksplit > 1u) {
    // the partials cross threadgroups inside this dispatch: atomic (L1-bypassing) stores and loads, as mm2's join.
    // Plain loads read stale lines here (a 16-row verify of the HC down on mm_sm differed run to run).
    device atomic_float* pa = (device atomic_float*)part;
    atomic_store_explicit(&pa[(size_t(r) * a.ksplit + tg.y) * a.N + col], val, memory_order_relaxed);
    simdgroup_barrier(mem_flags::mem_device);
    bool last = false;
    if (l == 0u) {
      const uint cid = r * (a.N / 32u) + nf;
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      const uint done = atomic_fetch_add_explicit(&counters[cid], 1u, memory_order_relaxed);
      last = (done + 1u == a.ksplit);
      if (last) {
        atomic_store_explicit(&counters[cid], 0u, memory_order_relaxed);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      }
    }
    if (!simd_any(last)) return;
    simdgroup_barrier(mem_flags::mem_device);
    float s = 0.0f;
    for (uint k = 0; k < a.ksplit; k++) s += atomic_load_explicit(&pa[(size_t(r) * a.ksplit + k) * a.N + col], memory_order_relaxed);
    val = s;
  }

  const int eff_epi = HAS_FC_EPI ? FC_EPI : EPI;
  if (eff_epi == 0) {
    Y[size_t(r) * a.N + col] = val;
  } else if (eff_epi == 1) {
    if (col < a.R) e0[frag_off(r, col, a.R)] = act_t(xsilu(val / a.xdiv));
    else Y[size_t(r) * a.N + col] = val;
  } else if (eff_epi == 2) {
    const uint s_idx = l >> 3, j_idx = l & 7u, c_out = nf * 8u + j_idx, W_hc = a.H * a.HC;
    float term = esigm(val) * e1[size_t(r) * W_hc + size_t(s_idx) * a.H + c_out];
    term += simd_shuffle_xor(term, 8);
    term += simd_shuffle_xor(term, 16);
    if (s_idx == 0u) {
      const float out = term * 0.25f;
      e2[size_t(r) * a.H + c_out] = out;
      e0[frag_off(r, c_out, a.H)] = act_t(out);
    }
  }
}
#endif
