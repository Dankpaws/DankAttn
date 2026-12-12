// Direct parity and timing for the Inkling global attention partials. No model required.
#include "../engine/mtl.h"
#include <algorithm>
#include <array>
#include <bit>
#include <random>

static double median(std::vector<double> a) {
  std::sort(a.begin(), a.end());
  return (a[(a.size() - 1) / 2] + a[a.size() / 2]) * .5;
}

static void test(mtl::Ctx& c, const std::string& src, bool kv8, uint32_t nsp, uint32_t pos,
                 uint32_t rows, uint32_t fork, uint32_t limit, int repeat) {
  constexpr uint32_t nh = 24, nkv = 8, dim = 128, rel = 1024;
  const uint32_t cap = limit ? limit : pos + rows;
  const uint32_t args[] = {rows, nh, nkv, dim, rel, pos, cap, 1024u, nsp, fork};
  auto stub = c.buf(16);
  id<MTLBuffer> b[16];
  for (auto& x : b) x = stub;
  std::mt19937 rng(42);
  auto f32 = [&](size_t elements) {
    auto data = c.buf(elements * 4);
    for (size_t i = 0; i < elements; i++) ((float*)data.contents)[i] = float(int(rng() % 73) - 36) / 41.f;
    return data;
  };
  b[0] = f32(rows * nh * dim);
  b[3] = f32(rows * nh * rel);
  for (uint32_t part = 0; part < (fork ? 2u : 1u); part++) {
    const size_t n = size_t(part ? fork : cap) * nkv;
    for (uint32_t v = 0; v < 2; v++) {
      if (kv8) {
        const int at = (part ? 12 : 5) + 2 * v;
        b[at] = c.buf(n * dim);
        b[at + 1] = c.buf(n * 2);
        auto val = (uint32_t*)b[at].contents;
        for (size_t i = 0; i < n * dim / 4; i++) val[i] = rng();
        for (size_t i = 0; i < n; i++) ((__fp16*)b[at + 1].contents)[i] = __fp16((1 + rng() % 9) / 512.f);
      } else {
        const int at = (part ? 10 : 1) + v;
        b[at] = c.buf(n * dim * 2);
        auto val = (uint16_t*)b[at].contents;
        for (size_t i = 0; i < n * dim; i++) val[i] = std::bit_cast<uint32_t>(float(int(rng() % 101) - 50) / 32.f) >> 16;
      }
    }
  }
  id<MTLBuffer> out[3];
  id<MTLComputePipelineState> p[3];
  std::vector<double> times[3];
  const size_t bytes = size_t(rows) * nh * nsp * 130 * sizeof(float);
  for (int a = 0; a < 3; a++) {
    p[a] = c.pipe(src, "ink_attn_split_gqa", {{"ATT_LOCAL", "0"}, {"ATT_KV8", kv8 ? "1" : "0"},
                                              {"ATT_QROWS", std::to_string(fork || pos + rows > cap ? 1 : 1 << a)}});
    out[a] = c.buf(bytes);
    memset(out[a].contents, 0x11 * (a + 1), bytes);
  }
  for (int i = -2; i < repeat; i++) {
    for (int u = 0; u < 3; u++) {
      const int a = (u + i + 3) % 3;
      auto cb = [c.q commandBuffer];
      auto e = [cb computeCommandEncoder];
      [e setComputePipelineState:p[a]];
      b[4] = out[a];
      for (int z = 0; z < 16; z++)
        if (z == 9) [e setBytes:args length:sizeof args atIndex:z];
        else [e setBuffer:b[z] offset:0 atIndex:z];
      const int shift = fork || pos + rows > cap ? 0 : a;
      [e dispatchThreadgroups:MTLSizeMake((rows + (1 << shift) - 1) >> shift, nkv, nsp)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) mtl::die("ink_attn_split_gqa", cb.error);
      if (i >= 0) times[a].push_back((cb.GPUEndTime - cb.GPUStartTime) * 1000.);
    }
    if (i == -1 || i == repeat - 1) {
      for (int a : {1, 2}) {
        const auto ref = (const uint32_t*)out[0].contents, alt = (const uint32_t*)out[a].contents;
        for (size_t j = 0; j < bytes / 4; j++) {
          if (ref[j] == alt[j]) continue;
          fprintf(stderr, "FAIL: KV8=%u split=%u pos=%u M=%u fork=%u group=%u word=%zu stock=%x got=%x\n",
                  kv8, nsp, pos, rows, fork, 1 << a, j, ref[j], alt[j]);
          exit(1);
        }
      }
    }
  }
  printf("%u,%u,%u,%u,%u,%u,%zu,%.6f,%.6f,%.6f\n", kv8, nsp, pos, rows, fork, cap, bytes / 4,
         median(times[0]), median(times[1]), median(times[2]));
  fflush(stdout);
}

int main() {
  @autoreleasepool {
    mtl::Ctx c;
    const auto src = mtl::slurp(mtl::tree_root() + "/engine/kernels/inkling2_attn.metal");
    puts("kv8,splits,pos,rows,fork,cap,partial_words,one_ms,two_ms,four_ms");
    for (bool kv8 : {true, false}) {
      for (uint32_t sp : {8u, 64u}) {
        for (uint32_t pos : {0u, 63u, 1022u, 8191u, 32763u}) {
          @autoreleasepool { test(c, src, kv8, sp, pos, 7, 0, 0, 6); }
        }
        @autoreleasepool { test(c, src, kv8, sp, 4091, 13, 3073, 1053, 6); }
        @autoreleasepool { test(c, src, kv8, sp, 8190, 8, 7777, 129, 6); }
      }
      for (uint32_t nr : {2u, 3u, 5u, 8u, 16u}) {
        @autoreleasepool { test(c, src, kv8, 64, 32768, nr, 0, 0, 12); }
      }
      if (getenv("INK_TEST_LONG")) {
        for (uint32_t pos : {131070u, 300000u}) {
          @autoreleasepool { test(c, src, kv8, 64, pos, 8, 0, 0, 18); }
        }
      }
    }
  }
}
