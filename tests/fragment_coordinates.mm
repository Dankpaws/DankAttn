// Real-GPU layout regression, no model pack needed. From the repo root:
// mkdir -p build
// xcrun clang++ -std=c++20 -O2 -fobjc-arc -I. tests/fragment_coordinates.mm -framework Metal -framework Foundation -o build/test-fragment-coordinates
// ./build/test-fragment-coordinates
#include "engine/mtl.h"
#include <algorithm>
#include <limits>

static const char* kShader = R"(
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

template<bool Right, typename Tensor>
static uint2 coords(thread Tensor& t, uint mode, ushort lane, ushort slot) {
  if (mode == 0 || mode == 3) return fragment_xy<false, Right>(lane, slot);
  if (mode == 1) return fragment_xy<true, Right>(lane, slot);
  const auto i = t.get_multidimensional_index(slot);
  return uint2(i[0], i[1]);
}

kernel void probe(device float* out [[buffer(0)]], uint group [[threadgroup_position_in_grid]],
                  ushort lane [[thread_index_in_simdgroup]]) {
  constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
#ifdef BF
  using Elem = bfloat;
  using Acc = float;
#else
  using Elem = int8_t;
  using Acc = int32_t;
#endif
  matmul2d<desc, execution_simdgroup> op;
  auto a = op.template get_left_input_cooperative_tensor<Elem, Elem, Acc>();
  auto b = op.template get_right_input_cooperative_tensor<Elem, Elem, Acc>();
  auto c = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), Acc>();
  const uint mode = group % 4, seed = group / 4;
  for (ushort i = 0; i < a.get_capacity(); ++i) {
    const auto xy = coords<false>(a, mode, lane, i);
    a[i] = Elem(int((xy.y * 13 + xy.x * 17 + xy.y * xy.x + seed * (xy.y + 3)) % 19) - 9);
  }
  for (ushort i = 0; i < b.get_capacity(); ++i) {
    const auto xy = coords<true>(b, mode, lane, i);
    b[i] = Elem(int((xy.x * 7 + xy.y * 11 + 3 * xy.x * xy.y + seed * (xy.x + 5)) % 17) - 8);
  }
  for (ushort i = 0; i < c.get_capacity(); ++i) {
    const auto xy = coords<false>(c, mode, lane, i);
    c[i] = Acc(int(xy.y) - int(xy.x));
  }
  // Reuse a nonuniform accumulator, as real kernels do across K tiles.
  for (int step = 0; step < 2; ++step) {
    if (mode == 3) run_fragment_matmul(op, a, b, c, lane);
    else op.run(a, b, c);
  }
  for (ushort i = 0; i < c.get_capacity(); ++i) {
    const auto xy = coords<false>(c, mode, lane, i);
    out[group * 512 + xy.y * 32 + xy.x] = float(c[i]);
  }
}
)";

static void dispatch(mtl::Ctx& ctx, id<MTLComputePipelineState> pipe, id<MTLBuffer> out, unsigned n) {
  auto cb = [ctx.q commandBuffer];
  auto enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:pipe];
  [enc setBuffer:out offset:0 atIndex:0];
  [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  [enc endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.error) mtl::die("fragment test", cb.error);
}

int main() {
  @autoreleasepool {
    mtl::Ctx ctx;
    const auto dir = mtl::tree_root() + "/engine/kernels/";
    auto validity = ctx.buf(32 * sizeof(uint32_t));
    dispatch(ctx, ctx.pipe(mtl::slurp(dir + "fragment_layout.metal"), "check_fragment_layout"), validity, 1);
    unsigned mask = 3;
    for (int lane = 0; lane < 32; ++lane) mask &= static_cast<uint32_t*>(validity.contents)[lane];
    if (mask != 1 && mask != 2) {
      fprintf(stderr, "No unique known cooperative layout\n");
      return 1;
    }
    printf("All 4096 A/B/C indices match %s layout\n", mask == 2 ? "M4" : "M5");

    const auto source = "#include <metal_stdlib>\nusing namespace metal;\n#define DANKATTN_M4_FRAGMENTS 1\n" +
                        mtl::slurp(dir + "fragment_matmul.metal") + kShader;
    constexpr int seeds = 16, modes = 4, outputs = seeds * modes * 512;
    bool ok = true;
    for (bool bf : {false, true}) {
      std::map<std::string, std::string> defs;
      if (bf) defs["BF"] = "1";
      auto out = ctx.buf(outputs * sizeof(float));
      auto* values = static_cast<float*>(out.contents);
      std::fill_n(values, outputs, std::numeric_limits<float>::quiet_NaN());
      dispatch(ctx, ctx.pipe(source, "probe", defs), out, seeds * modes);

      int wrong[modes] = {};
      for (int seed = 0; seed < seeds; ++seed)
        for (int r = 0; r < 16; ++r)
          for (int c = 0; c < 32; ++c) {
            int want = r - c;
            for (int k = 0; k < 32; ++k)
              want += 2 * ((r*13+k*17+r*k+seed*(r+3))%19-9) * ((k*7+c*11+3*k*c+seed*(k+5))%17-8);
            for (int mode = 0; mode < modes; ++mode)
              wrong[mode] += values[(seed * modes + mode) * 512 + r * 32 + c] != want;
          }
      printf("%s: M5=%d M4=%d Metal=%d M4-bridge=%d mismatches / %d\n",
             bf ? "BF16" : "INT8", wrong[0], wrong[1], wrong[2], wrong[3], seeds * 512);
      ok &= wrong[mask == 2 ? 1 : 0] == 0 && wrong[mask == 2 ? 0 : 1] > 0 &&
            wrong[2] == 0 && (mask != 2 || wrong[3] == 0);
    }
    return ok ? 0 : 1;
  }
}
