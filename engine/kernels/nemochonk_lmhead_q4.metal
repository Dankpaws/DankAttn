// Shadow head only, M=1, K=3072. Unlike the interleaved MoE fragments,
// both arrays are dense row-major. For token n, group g=0..95, i=0..31:
//   p = n*96 + g
//   code[n,32*g+i] = (bytes[16*p+i/2] >> (4*(i&1))) & 15
//   weight = LUT[code] * decode(s[p])
// bytes: [N,1536] u8, viewed as [N,96] little-endian uint4 (align 16).
// s: [N,96] u8 exponent for MX, binary16 for offset-binary W4 or NF4.
// Lane L loads g=L,32+L,64+L. Each stripe reads four aligned 128 B
// weight lines and 32 B (MX) or 64 B (W4/NF4) of contiguous scales.
enum NcHeadFormat { NcHeadMX, NcHeadW4, NcHeadNF4, NcHeadBF16 };
constant float nc_int4[16] = {-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7};
constant float nc_nf4[16] = {
    -1.f, -.6961928009986877f, -.5250730514526367f, -.39491748809814453f,
    -.28444138169288635f, -.18477343022823334f, -.09105003625154495f, 0.f,
    .07958029955625534f, .16093020141124725f, .24611230194568634f, .33791524171829224f,
    .44070982933044434f, .5626170039176941f, .7229568362236023f, 1.f
};

// Defined in nemochonk_mxfp4.metal, later in the same translation unit.
static inline float4 nc_mx4_quartet(uint w);
template<NcHeadFormat F>
static inline float4 nc_head_quartet(uint v) {
  if constexpr (F == NcHeadMX) return nc_mx4_quartet(v);
  constant float* lut = F == NcHeadW4 ? nc_int4 : nc_nf4;
  return float4(lut[v & 15], lut[(v >> 8) & 15], lut[(v >> 16) & 15], lut[v >> 24 & 15]);
}

template<NcHeadFormat F, typename Scale>
static inline float nc_head_dot(device const float4* x, device const uint4* w,
                                device const Scale* scales, uint n, ushort lane) {
  float sum = 0;
#pragma clang loop unroll(disable)
  for (uint g = lane; g < 96; g += 32) {
    const uint p = n * 96 + g;
    const uint4 packed = w[p];
    float scale;
    if constexpr (F == NcHeadMX) scale = as_type<float>(uint(scales[p]) << 23);
    else scale = float(scales[p]);
    float4 acc = 0;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
      const float4 a = x[g * 8 + j * 2], b = x[g * 8 + j * 2 + 1];
      acc = fma(float4(a.xz, b.xz), nc_head_quartet<F>(packed[j]), acc);
      acc = fma(float4(a.yw, b.yw), nc_head_quartet<F>(packed[j] >> 4), acc);
    }
    sum = fma((acc.x + acc.y) + (acc.z + acc.w), scale, sum);
  }
#pragma clang loop unroll(full)
  for (ushort mask = 16; mask; mask >>= 1) sum += simd_shuffle_xor(sum, mask);
  return sum;
}

static inline NcWinner nc_head_merge(NcWinner a, NcWinner b) { return nc_best(a, b); }
static inline NcPair nc_head_merge(NcPair a, NcPair b) { return nc_merge_pair(a, b); }
static inline NcPair nc_head_merge(NcPair a, NcWinner b) { return nc_merge_pair(a, {b, 0}); }

// Indexed: a.N is the number of distinct, valid vocabulary IDs (1..262144).
// Launch ceil(a.N/16) groups. Fill unused partials with the identity so
// both fixed-size final kernels can consume a reused buffer without a clear.
template<NcHeadFormat F, bool Indexed, typename Scale, typename Partial>
static inline void nc_shadow_head(device const float4* x, device const uint4* w,
                                  device const Scale* scales, device Partial* partials,
                                  constant NcBf16Args& a, device const uint* ids,
                                  threadgroup Partial* tmp, Partial empty,
                                  uint group, ushort sg, ushort lane) {
  if constexpr (Indexed) {
    const uint count = (a.N + 15) / 16;
    for (uint i = count + group * 128 + sg * 32 + lane; i < NC_LM_PARTS; i += count * 128)
      partials[i] = empty;
  }
  Partial best = empty;
  for (uint j = 0; j < 4; ++j) {
    uint n = group * 16 + sg * 4 + j;
    if constexpr (Indexed) {
      if (n >= a.N) break;
      n = ids[n];
    }
    float s;
    if constexpr (F == NcHeadBF16) s = nc_bf16_tile<1>(x, w, nullptr, a, 0, n, lane);
    else s = nc_head_dot<F>(x, w, scales, n, lane);
    if (!lane) {
      const NcWinner v = nc_candidate(as_type<uint>(s), n);
      best = nc_head_merge(best, v);
    }
  }
  if (!lane) tmp[sg] = best;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && !lane)
    partials[group] = nc_head_merge(nc_head_merge(tmp[0], tmp[1]), nc_head_merge(tmp[2], tmp[3]));
}

#define NC_HEAD_GRID \
    uint group [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], \
    ushort lane [[thread_index_in_simdgroup]]
#define NC_HEAD_INPUTS device const float4* x [[buffer(0)]], device const uint4* w [[buffer(1)]]
#define NC_HEAD_Q4(NAME, FORMAT, SCALE, OUT, EMPTY) \
kernel void NAME(NC_HEAD_INPUTS, device const SCALE* s [[buffer(2)]], \
                 device OUT* partials [[buffer(3)]], constant NcBf16Args& a [[buffer(4)]], \
                 NC_HEAD_GRID) { \
  threadgroup OUT tmp[4]; \
  nc_shadow_head<FORMAT, false>(x, w, s, partials, a, nullptr, tmp, EMPTY, group, sg, lane); \
} \
kernel void NAME##_indexed(NC_HEAD_INPUTS, device const SCALE* s [[buffer(2)]], \
                           device OUT* partials [[buffer(3)]], device const uint* shortlist_ids [[buffer(4)]], \
                           constant NcBf16Args& a [[buffer(5)]], NC_HEAD_GRID) { \
  threadgroup OUT tmp[4]; \
  nc_shadow_head<FORMAT, true>(x, w, s, partials, a, shortlist_ids, tmp, EMPTY, group, sg, lane); \
}
#define NC_HEAD_BF16(NAME, OUT, EMPTY) \
kernel void NAME(NC_HEAD_INPUTS, device OUT* partials [[buffer(2)]], \
                 device const uint* shortlist_ids [[buffer(3)]], constant NcBf16Args& a [[buffer(4)]], \
                 NC_HEAD_GRID) { \
  threadgroup OUT tmp[4]; \
  nc_shadow_head<NcHeadBF16, true, uchar>(x, w, nullptr, partials, a, shortlist_ids, tmp, EMPTY, group, sg, lane); \
}

#define NC_EMPTY_WINNER NcWinner{0, 0xffffffffu}
#define NC_EMPTY_PAIR NcPair{NC_EMPTY_WINNER, 0}
NC_HEAD_Q4(nc_q4_lmhead_argmax, NcHeadMX, uchar, NcWinner, NC_EMPTY_WINNER)
NC_HEAD_Q4(nc_q4_lmhead_pair, NcHeadMX, uchar, NcPair, NC_EMPTY_PAIR)
NC_HEAD_Q4(nc_w4_lmhead_argmax, NcHeadW4, half, NcWinner, NC_EMPTY_WINNER)
NC_HEAD_Q4(nc_w4_lmhead_pair, NcHeadW4, half, NcPair, NC_EMPTY_PAIR)
NC_HEAD_Q4(nc_nf4_lmhead_argmax, NcHeadNF4, half, NcWinner, NC_EMPTY_WINNER)
NC_HEAD_Q4(nc_nf4_lmhead_pair, NcHeadNF4, half, NcPair, NC_EMPTY_PAIR)
NC_HEAD_BF16(nc_bf16_lmhead_argmax_indexed, NcWinner, NC_EMPTY_WINNER)
NC_HEAD_BF16(nc_bf16_lmhead_pair_indexed, NcPair, NC_EMPTY_PAIR)
#undef NC_EMPTY_PAIR
#undef NC_EMPTY_WINNER
#undef NC_HEAD_BF16
#undef NC_HEAD_Q4
#undef NC_HEAD_INPUTS
#undef NC_HEAD_GRID
