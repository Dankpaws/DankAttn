#ifndef DANKATTN_FRAGMENT_MATMUL
#define DANKATTN_FRAGMENT_MATMUL

#ifdef DANKATTN_M4_FRAGMENTS
#include "fragment_coordinates.metal"

// Map coordinates back to (lane, slot). Keep the existing on-disk packs and
// surrounding shader math in their M5 order; only MPP sees native M4 order.
template<bool M4, bool Right>
static inline uint2 fragment_register(uint2 xy) {
  if constexpr (M4) {
    const uint x = Right ? xy.y : xy.x, y = Right ? xy.x : xy.y;
    return uint2(((x >> 1) & 1) | ((x & 4) << 1) | ((y & 3) << 1) | ((y & 4) << 2),
                 (x & 1) | ((x >> 2) & 6) | (y & ~7u));
  }
  const uint x = xy.x, y = xy.y;
  const uint lane = ((x >> 2) & 1) | (x & 8) | ((y & 3) << 1) | ((y & 4) << 2);
  return uint2(lane, Right ? ((x & 3) | ((y >> 1) & 12) | (x & 16))
                          : ((x & 3) | ((y >> 1) & 4) | ((x >> 1) & 8)));
}

template<typename T>
static inline T shuffle_fragment_element(T value, ushort lane) {
  if constexpr (sizeof(T) == 2) return as_type<T>(simd_shuffle(as_type<ushort>(value), lane));
  else if constexpr (sizeof(T) == 1) return T(simd_shuffle(int(value), lane));
  else return simd_shuffle(value, lane);
}

template<bool ToM4, bool Right, typename Tensor>
static inline void remap_fragment(thread const Tensor& src, thread Tensor& dst, ushort lane) {
  // In a given destination slot, only these source slot bits depend on
  // the lane. Issue each shuffle with a uniform register index.
  constexpr uint mask = Right ? 3 : 2;
#pragma clang loop unroll(full)
  for (uint i = 0; i < (Right ? 32u : 16u); ++i) {
    const uint2 from = fragment_register<!ToM4, Right>(fragment_xy<ToM4, Right>(lane, i));
    const uint base = from.y & ~mask;
    const auto a = shuffle_fragment_element(src[base], ushort(from.x));
    const auto b = shuffle_fragment_element(src[base | 2], ushort(from.x));
    auto v = (from.y & 2) ? b : a;
    if constexpr (Right) {
      const auto c = shuffle_fragment_element(src[base | 1], ushort(from.x));
      const auto d = shuffle_fragment_element(src[base | 3], ushort(from.x));
      if (from.y & 1) v = (from.y & 2) ? d : c;
    }
    dst[i] = v;
  }
}

template<typename Op, typename A, typename B, typename C>
static inline void run_fragment_matmul(thread Op& op, thread const A& a, thread const B& b,
                                       thread C& c, ushort lane) {
  A ma = a;
  B mb = b;
  C mc = c;
  remap_fragment<true, false>(a, ma, lane);
  remap_fragment<true, true>(b, mb, lane);
  remap_fragment<true, false>(c, mc, lane);
  op.run(ma, mb, mc);
  remap_fragment<false, false>(mc, c, lane);
}
#define DANKATTN_FRAGMENT_RUN(op, a, b, c, lane) run_fragment_matmul(op, a, b, c, lane)
#else
#define DANKATTN_FRAGMENT_RUN(op, a, b, c, lane) op.run(a, b, c)
#endif
#endif
