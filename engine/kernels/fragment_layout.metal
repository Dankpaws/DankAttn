#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#include "fragment_coordinates.metal"

template<typename Tensor>
static bool matches_element(thread Tensor& tensor, ushort i, uint2 expected) {
  if (!tensor.is_valid_element(i)) return false;
  const auto index = tensor.get_multidimensional_index(i);
  return uint(index[0]) == expected.x && uint(index[1]) == expected.y;
}

template<bool M4, typename T, typename Acc>
static bool matches_fragment_layout(uint l) {
  constexpr auto d = matmul2d_descriptor(16, 32, 32, false, true, false,
                                         matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d, execution_simdgroup> op;
  auto a = op.template get_left_input_cooperative_tensor<T, T, Acc>();
  auto b = op.template get_right_input_cooperative_tensor<T, T, Acc>();
  auto c = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), Acc>();
  if (a.get_capacity() != 16 || b.get_capacity() != 32 || c.get_capacity() != 16) return false;
  for (ushort i = 0; i < 16; ++i) {
    const uint2 expected = fragment_xy<M4, false>(l, i);
    if (!matches_element(a, i, expected) || !matches_element(c, i, expected))
      return false;
  }
  for (ushort i = 0; i < 32; ++i)
    if (!matches_element(b, i, fragment_xy<M4, true>(l, i))) return false;
  return true;
}

kernel void check_fragment_layout(device uint* valid [[buffer(0)]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
  const bool m5 = matches_fragment_layout<false, bfloat, float>(lane) &&
                  matches_fragment_layout<false, int8_t, int32_t>(lane);
  const bool m4 = matches_fragment_layout<true, bfloat, float>(lane) &&
                  matches_fragment_layout<true, int8_t, int32_t>(lane);
  valid[lane] = uint(m5) | (uint(m4) << 1);
}
