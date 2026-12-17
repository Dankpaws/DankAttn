// Shared Metal 4 shader primitives for all DankAttn engines.
// Included via mtl::slurp() relative `#include "common.metal"`.
#ifndef DANKATTN_COMMON_METAL
#define DANKATTN_COMMON_METAL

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

// Register-direct left-operand ("frag") layout offset for Metal 4 matmul2d (16x32 bf16 tiles).
static inline uint frag_off(uint m, uint k, uint K) {
  const uint kk = k & 31, mm = m & 15;
  const uint l = ((kk >> 2) & 1) | ((mm & 3) << 1) | (((kk >> 3) & 1) << 3) | (((mm >> 2) & 1) << 4);
  const uint i = (kk & 3) | ((mm >> 3) << 2) | ((kk >> 4) << 3);
  return ((m >> 4) * (K >> 5) + (k >> 5)) * 512 + l * 16 + i;
}

static inline float silu(float x) { return x / (1.0f + exp(-x)); }
static inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

// Transpose four float4s within each set of four consecutive SIMD lanes.
// Lane j loads scalar columns (tid & ~3) + j * ntg + [0,3]. After the
// transpose each lane has tid + [0,3] * ntg in scalar reduction order.
static inline float4 transpose_lane4(float4 v, ushort tid) {
  const bool odd = (tid & 1) != 0, high = (tid & 2) != 0;
  const float2 a = simd_shuffle_xor(odd ? v.xz : v.yw, 1);
  if (odd) v.xz = a;
  else v.yw = a;
  const float2 b = simd_shuffle_xor(high ? v.xy : v.zw, 2);
  if (high) v.xy = b;
  else v.zw = b;
  return v;
}

// Deterministic threadgroup sum: simd_sum per simdgroup, then simdgroup partials in index order.
static inline float tg_sum(float v, threadgroup float* tmp, ushort sg, ushort lane, ushort nsg) {
  v = simd_sum(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) tmp[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0.0f;
  for (ushort i = 0; i < nsg; i++) s += tmp[i];
  return s;
}

static inline float tg_sum(float v, threadgroup float* sh, ushort tid, ushort ntg) {
  return tg_sum(v, sh, ushort(tid / 32), ushort(tid & 31), ushort((ntg + 31) / 32));
}

// Per-expert compact row lists + indirect worklist for mmpg grouped MoE prefill.
// Parameterized by kernel name and args struct type (requires fields M, topk, E, tile_rows, gx_gu, gx_dn).
#define DANKATTN_DEFINE_PLAN_LISTS(NAME, ARGS_TYPE)                                                  \
  kernel void NAME(device const uint* topi [[buffer(0)]], device uint* slots [[buffer(1)]],          \
                   device uint* nslots [[buffer(2)]], device uint* roff [[buffer(3)]],               \
                   device uint* rcnt [[buffer(4)]], device uint* rlist [[buffer(5)]],                \
                   device uint* cidx [[buffer(6)]], constant ARGS_TYPE& a [[buffer(7)]],             \
                   device uint* wtile [[buffer(8)]], device uint* ind [[buffer(9)]],                 \
                   ushort tid [[thread_index_in_threadgroup]],                                       \
                   ushort ntg [[threads_per_threadgroup]]) {                                         \
    threadgroup atomic_uint cnt[512];                                                                \
    threadgroup uint off[512], sgs[32], sgt[32];                                                     \
    const uint n = a.M * a.topk;                                                                     \
    for (uint e = tid; e < 512; e += ntg) atomic_store_explicit(&cnt[e], 0u, memory_order_relaxed);  \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                 \
    for (uint i = tid; i < n; i += ntg) atomic_fetch_add_explicit(&cnt[topi[i]], 1u, memory_order_relaxed); \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                 \
    const uint e = tid;                                                                              \
    const uint c = e < a.E ? atomic_load_explicit(&cnt[e], memory_order_relaxed) : 0u;               \
    const uint act = c ? 1u : 0u;                                                                    \
    const uint nt = c ? (c + a.tile_rows - 1) / a.tile_rows : 0u;                                    \
    const uint pk = (c << 10) | act;                                                                 \
    const uint inc = simd_prefix_inclusive_sum(pk);                                                  \
    const uint inct = simd_prefix_inclusive_sum(nt);                                                 \
    if ((tid & 31) == 31) { sgs[tid / 32] = inc; sgt[tid / 32] = inct; }                             \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                 \
    uint base = 0, baset = 0;                                                                        \
    for (uint g = 0; g < tid / 32; g++) { base += sgs[g]; baset += sgt[g]; }                         \
    const uint ex = base + inc - pk, o = ex >> 10, z = ex & 1023u;                                   \
    const uint tb = baset + inct - nt;                                                               \
    if (e < 512) off[e] = o;                                                                         \
    if (e < a.E && c) {                                                                              \
      slots[z] = e; roff[z] = o; rcnt[z] = c;                                                        \
      for (uint t = 0; t < nt; t++) wtile[tb + t] = (z << 16) | t;                                   \
    }                                                                                                \
    if (e == 511) {                                                                                  \
      nslots[0] = (base + inc) & 1023u;                                                              \
      const uint ttot = baset + inct;                                                                \
      ind[0] = a.gx_gu; ind[1] = ttot; ind[2] = 1;                                                   \
      ind[3] = a.gx_dn; ind[4] = ttot; ind[5] = 1;                                                   \
    }                                                                                                \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                 \
    for (uint e2 = tid; e2 < 512; e2 += ntg) atomic_store_explicit(&cnt[e2], 0u, memory_order_relaxed); \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                 \
    for (uint i = tid; i < n; i += ntg) {                                                            \
      const uint x = topi[i];                                                                        \
      const uint j = off[x] + atomic_fetch_add_explicit(&cnt[x], 1u, memory_order_relaxed);          \
      rlist[j] = i / a.topk;                                                                         \
      cidx[i] = j;                                                                                   \
    }                                                                                                \
  }

#endif
