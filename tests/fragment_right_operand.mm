// Independent coordinate-free reference for the transposed MPP operand.
// From the repo root: mkdir -p build
// Build: xcrun clang++ -std=c++20 -O2 -fobjc-arc -I. tests/fragment_right_operand.mm -framework Metal -framework Foundation -o build/test-fragment-right
#include "engine/mtl.h"
#include <algorithm>

static const char* kSource = R"(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
constant constexpr int K = 32, N = 32, M = 16;
constant constexpr auto desc = matmul2d_descriptor(M, N, K, false, true, false,
                                         matmul2d_descriptor::mode::multiply_accumulate);
#ifdef BF
using Elem = bfloat;
using Acc = float;
#else
using Elem = int8_t;
using Acc = int32_t;
#endif

kernel void oracle(device Elem* a0 [[buffer(0)]], device Elem* b0 [[buffer(1)]],
                   device Acc* out [[buffer(2)]], uint g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint seed = g / 8, slice = (g / 4) & 1, mode = g & 3;
  device Elem* ap = a0 + (seed * 2 + slice) * M * 128;
  device Elem* bp = b0 + seed * N * 128;
  device Acc* optr = out + g * M * N;
  auto a = tensor(ap, dextents<int32_t, 2>(K, M), array<int32_t, 2>{1, 128});
  auto b = tensor(bp, dextents<int32_t, 2>(K, N), array<int32_t, 2>{1, 128});
  auto c = tensor(optr, dextents<int32_t, 2>(N, M));
  matmul2d<desc, execution_simdgroup> mm;
  // DS4-style tensor handles: no shader-side lane map for any operand.
  if (mode == 0) {
    auto dst = mm.template get_destination_cooperative_tensor<decltype(a), decltype(b), Acc>();
    for (ushort i = 0; i < dst.get_capacity(); ++i)
      if (dst.is_valid_element(i)) dst[i] = Acc(0);
    mm.run(a, b, dst);
    dst.store(c);
    return;
  }

  auto ax = mm.template get_left_input_cooperative_tensor<Elem, Elem, Acc>();
  auto bx = mm.template get_right_input_cooperative_tensor<Elem, Elem, Acc>();
  auto dst = mm.template get_destination_cooperative_tensor<decltype(ax), decltype(bx), Acc>();
  for (ushort i = 0; i < ax.get_capacity(); ++i) {
    const auto xy = ax.get_multidimensional_index(i);
    ax[i] = ap[xy[1] * 128 + xy[0]];
  }
  for (ushort i = 0; i < bx.get_capacity(); ++i) {
    auto xy = mode == 2 ? fragment_xy<false, true>(lane, i) : fragment_xy<true, true>(lane, i);
    if (mode == 3) xy = xy.yx;
    bx[i] = bp[xy.y * 128 + xy.x];
  }
  for (ushort i = 0; i < dst.get_capacity(); ++i)
    if (dst.is_valid_element(i)) dst[i] = Acc(0);
  mm.run(ax, bx, dst);
  dst.store(c);
}
)";

template<typename Elem, typename Acc>
static bool check(mtl::Ctx& ctx, const std::string& src, bool bf) {
  constexpr unsigned seeds = 2, modes = 4, n = 32, m = 16, stride = 128, groups = seeds * 2 * modes;
  auto a = ctx.buf(seeds * 2 * m * stride * sizeof(Elem));
  auto b = ctx.buf(seeds * n * stride * sizeof(Elem));
  auto out = ctx.buf(groups * m * n * sizeof(Acc));
  auto encval = [bf](int v) -> Elem {
    if (!bf) return Elem(v);
    float f = float(v);
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    return Elem(bits >> 16);
  };
  auto value = [](unsigned k, unsigned c, unsigned seed) -> int {
    // The pair across the two runs uniquely encodes each (K, N) position.
    return seed ? int(c) - 16 : int(k) - 16;
  };
  auto* ap = static_cast<Elem*>(a.contents);
  auto* bp = static_cast<Elem*>(b.contents);
  auto* got = static_cast<Acc*>(out.contents);
  std::fill_n(ap, seeds * 2 * m * stride, encval(0));
  std::fill_n(bp, seeds * n * stride, encval(121)); // poison physical padding
  std::fill_n(got, groups * m * n, Acc(12345));
  for (unsigned s = 0; s < seeds; ++s) {
    for (unsigned h = 0; h < 2; ++h)
      for (unsigned r = 0; r < m; ++r)
        ap[((s * 2 + h) * m + r) * stride + h * m + r] = encval(1);
    for (unsigned c = 0; c < n; ++c)
      for (unsigned k = 0; k < n; ++k)
        bp[(s * n + c) * stride + k] = encval(value(k, c, s));
  }

  std::map<std::string, std::string> defines;
  if (bf) defines["BF"] = "1";
  auto cb = [ctx.q commandBuffer];
  auto enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:ctx.pipe(src, "oracle", defines)];
  [enc setBuffer:a offset:0 atIndex:0];
  [enc setBuffer:b offset:0 atIndex:1];
  [enc setBuffer:out offset:0 atIndex:2];
  [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  [enc endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.error) mtl::die("right operand check", cb.error);
  unsigned errors[modes] = {};
  for (unsigned s = 0; s < seeds; ++s)
    for (unsigned h = 0; h < 2; ++h)
      for (unsigned r = 0; r < m; ++r)
        for (unsigned c = 0; c < n; ++c)
          for (unsigned mode = 0; mode < modes; ++mode)
            errors[mode] += got[(((s * 2 + h) * modes + mode) * m + r) * n + c] != Acc(value(h * m + r, c, s));

  printf("%s mismatches / 2048: tensor=%u M4=%u M5=%u swapped=%u\n",
         bf ? "BF16" : "INT8", errors[0], errors[1], errors[2], errors[3]);
  const bool unique_layout = (errors[1] == 0) != (errors[2] == 0);
  return errors[0] == 0 && unique_layout && errors[3] > 0;
}

int main() {
  @autoreleasepool {
    mtl::Ctx ctx;
    const auto dir = mtl::tree_root() + "/engine/kernels/";
    const auto src = "#include <metal_stdlib>\nusing namespace metal;\n" +
        mtl::slurp(dir + "fragment_coordinates.metal") + kSource;
    const bool bf = check<uint16_t,float>(ctx, src, true);
    const bool i8 = check<int8_t,int32_t>(ctx, src, false);
    return bf && i8 ? 0 : 1;
  }
}
