#ifndef DANKATTN_FRAGMENT_COORDINATES
#define DANKATTN_FRAGMENT_COORDINATES

// Coordinates for matmul2d(16,32,32,false,true,false), one 32-lane simdgroup.
// A/C are indexed (column, row); transposed B is indexed (K, N).
template<bool M4, bool Right>
static inline uint2 fragment_xy(uint lane, uint slot) {
  const uint row8 = ((lane >> 1) & 3) | ((lane >> 2) & 4);
  if constexpr (M4) {
    const uint x = (slot & 1) | ((lane & 1) << 1) | ((lane & 8) >> 1) | ((slot & 6) << 2);
    const uint y = row8 | ((slot >> 3) << 3);
    return Right ? uint2(y, x) : uint2(x, y);
  } else {
    const uint x = ((lane & 1) << 2) | (lane & 8) | (slot & 3);
    return Right ? uint2(x | (slot & 16), row8 | ((slot & 12) << 1))
                 : uint2(x | ((slot & 8) << 1), row8 | ((slot & 4) << 1));
  }
}
#endif
