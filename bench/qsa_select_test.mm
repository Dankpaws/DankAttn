// Standalone Apple GPU parity test. No weights or running server required.
// sh build.sh bench && build/qsa_select_test
#include "../engine/mtl.h"
#include <algorithm>
#include <bit>
#include <numeric>
#include <random>

static void check(mtl::Ctx& c, id<MTLComputePipelineState> regular, id<MTLComputePipelineState> compact,
                  uint32_t blocks, uint32_t rows) {
  constexpr uint32_t k = 512, ratio = 4;
  // Use a larger stride and poison uncommitted scores, including partial last blocks.
  const uint32_t stride = blocks + 37, p0 = blocks * ratio - rows;
  const uint32_t args[16] = {rows, 1, 0, 0, 0, 0, 4, 128, 0, p0, ratio, stride * ratio, k * ratio};
  auto scores = c.buf(size_t(rows) * stride * sizeof(float));
  auto sel = c.buf(size_t(rows) * k * sizeof(uint32_t));
  auto nsel = c.buf(rows * sizeof(uint32_t));
  std::vector<uint32_t> want(size_t(rows) * k, UINT32_MAX), count(rows, UINT32_MAX);
  std::mt19937 rng(blocks);
  for (uint32_t r = 0; r < rows; r++) {
    const uint32_t n = (p0 + r + 1) / ratio;
    float* s = (float*)scores.contents + size_t(r) * stride;
    std::fill_n(s, stride, 1e10f);
    for (uint32_t j = 0; j < n; j++) {
      switch (r % 24) {
        case 0: s[j] = 0; break;                                     // clipped low
        case 1: s[j] = 128.f + float(rng() % 256); break;            // clipped high
        case 2: s[j] = 6.f; break;                                    // equal, overflow
        case 3: case 4: case 5: s[j] = j < 1020 + r % 24 ? 8.f : 1.f; break; // 1023, 1024, 1025
        case 6: s[j] = std::bit_cast<float>(0x41000000u + uint32_t(rng() % 32)); break;
        case 7: s[j] = float(rng() % 16); break;                      // many cutoff ties
        case 8: s[j] = j < 511 ? 8.f : 0.f; break;
        case 9: s[j] = (rng() % 4) ? 0.f : float(rng() % 10000) * .001f; break;
        case 10: s[j] = j < 512 ? 1.f : 0.f; break;                   // exact count in clipped bin
        case 11: s[j] = j < 511 ? .5f : 0.f; break;                   // zero is the threshold
        case 12: s[j] = j < 70 ? 9.f : j < 512 ? .125f : 0.f; break; // need is less than k
        case 13: s[j] = j < 511 ? 70.f : 40.f; break;                 // two values clipped high
        case 14: s[j] = j < 1025 ? 512.f : 1.f; break;                // homogeneous high tie
        case 15: s[j] = float(rng() % 12003) / 65536.f; break;          // under the normal range
        case 16: s[j] = 50.f + float(rng() % 12003) / 128.f; break;      // over the normal range
        case 17: s[j] = std::bit_cast<float>(0x40c00000u + uint32_t(rng() % 4096)); break;
        case 18: s[j] = std::bit_cast<float>(0x41000100u - uint32_t(j ? 64 + j % 2 : 0)); break; // overflow twice
        case 19: s[j] = std::bit_cast<float>(0x41000100u - uint32_t(j ? 7 + j % 2 : 0)); break;  // exact-bin edge
        case 20: s[j] = j < 511 ? 32.f : (j & 1) ? .25f : .375f; break;
        case 21: s[j] = std::bit_cast<float>(0x00800000u + uint32_t(rng() % 0x7f000000u)); break;
        case 22: s[j] = j < 513 ? float(j + 1) * .001f : 0.f; break;
        default: s[j] = 2.f + float(rng() % 100000) * .0001f;
      }
    }
    std::shuffle(s, s + n, rng);
    if (n <= k) continue;
    std::vector<uint32_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0u);
    std::nth_element(ids.begin(), ids.begin() + k - 1, ids.end(),
                     [s](uint32_t a, uint32_t b) { return s[a] == s[b] ? a < b : s[a] > s[b]; });
    std::sort(ids.begin(), ids.begin() + k);
    std::copy_n(ids.begin(), k, want.begin() + size_t(r) * k);
    count[r] = k;
  }
  for (id<MTLComputePipelineState> p : {regular, compact}) {
    memset(sel.contents, 0xff, sel.length);
    memset(nsel.contents, 0, nsel.length);
    auto cb = [c.q commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    for (uint32_t i = 0; i < 3; i++) [e setBuffer:scores offset:0 atIndex:i];
    [e setBuffer:sel offset:0 atIndex:3];
    [e setBuffer:nsel offset:0 atIndex:4];
    [e setBytes:args length:sizeof args atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) mtl::die("QSA select", cb.error);
    for (uint32_t r = 0; r < rows; r++) {
      if (((uint32_t*)nsel.contents)[r] != count[r] ||
          memcmp((uint32_t*)sel.contents + size_t(r) * k, want.data() + size_t(r) * k, k * sizeof(uint32_t))) {
        fprintf(stderr, "FAIL %s: blocks %u row %u\n", p == regular ? "qsa_select" : "qsa_compact", blocks, r);
        exit(1);
      }
    }
  }
  printf("QSA: %u rows, up to %u blocks, both kernels match CPU\n", rows, blocks);
}

// Compare every score word, selection and sentinel with the original one-lane
// dispatches. Include untouched tails so a lane overwriting its neighbor fails.
struct Lane {
  uint64_t kc, vc, raw, bk;
  uint32_t pos, row0, rows, pad;
};
static_assert(sizeof(Lane) == 48);
static void check_lanes(mtl::Ctx& c, const std::string& at, uint32_t heads,
                        const std::vector<uint32_t>& positions, const std::vector<uint32_t>& lengths) {
  constexpr uint32_t cap = 32768, blocks = cap / 4, k = 512, hd = 128;
  const uint32_t n = uint32_t(lengths.size()), rows = std::accumulate(lengths.begin(), lengths.end(), 0u);
  const uint32_t rpt = 16 / heads, width = *std::max_element(lengths.begin(), lengths.end());
  auto tab = c.buf(n * sizeof(Lane)), which = c.buf(rows);
  auto iq = c.buf((rows + rpt) * heads * hd * 4);
  std::mt19937 rng(43);
  auto fill = [&](id<MTLBuffer> b) {
    auto p = (float*)b.contents;
    for (size_t i = 0; i < b.length / 4; ++i) p[i] = float(int(rng() % 41) - 20) / 32.f;
  };
  fill(iq);
  std::vector<id<MTLBuffer>> keys;
  auto lanes = (Lane*)tab.contents;
  for (uint32_t i = 0, r = 0; i < n; r += lengths[i++]) {
    keys.push_back(c.buf((blocks + 128) * hd * 4));
    fill(keys.back());
    lanes[i] = {0, 0, 0, keys[i].gpuAddress, positions[i], r, lengths[i], 0};
    memset((uint8_t*)which.contents + r, i, lengths[i]);
  }
  std::vector<uint8_t> ref;
  for (bool joint : {false, true}) {
    std::map<std::string, std::string> flags;
    if (joint) flags["LANES"] = "1";
    auto score = c.pipe(at, "qsa_scores", flags);
    auto select = c.pipe(at, "qsa_select", flags);
    auto sc = c.buf(rows * blocks * 4), ids = c.buf(rows * k * 4), count = c.buf(rows * 4);
    for (auto b : {sc, ids, count}) memset(b.contents, 0xa5, b.length);
    auto cb = [c.q commandBuffer];
    auto e = [cb computeCommandEncoder];
    if (joint) {
      [e setBuffer:tab offset:0 atIndex:20];
      [e setBuffer:which offset:0 atIndex:21];
      for (auto b : keys) [e useResource:b usage:MTLResourceUsageRead];
    }
    for (uint32_t i = 0; i < (joint ? 1 : n); i++) {
      const uint32_t base = joint ? 0 : lanes[i].row0, m = joint ? rows : lengths[i];
      const uint32_t args[16] = {m, 1, 0, 0, 0, 0, heads, hd, 0, joint ? 0 : positions[i], 4, cap, 2048};
      [e setComputePipelineState:score];
      [e setBuffer:iq offset:base * heads * hd * 4 atIndex:0];
      [e setBuffer:keys[i] offset:0 atIndex:1];
      [e setBuffer:sc offset:base * blocks * 4 atIndex:2];
      [e setBytes:args length:sizeof args atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(blocks / 128, ((joint ? width : m) + rpt - 1) / rpt, joint ? n : 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [e setComputePipelineState:select];
      [e setBuffer:ids offset:base * k * 4 atIndex:3];
      [e setBuffer:count offset:base * 4 atIndex:4];
      [e setBytes:args length:sizeof args atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) mtl::die("QSA lanes", cb.error);
    size_t offset = 0;
    for (auto b : {sc, ids, count}) {
      const auto p = (const uint8_t*)b.contents;
      if (!joint) ref.insert(ref.end(), p, p + b.length);
      else if (memcmp(ref.data() + offset, p, b.length)) mtl::die("QSA lane results differ");
      offset += b.length;
    }
  }
  printf("QSA: %u heads, %u rows across %u lanes match serial\n", heads, rows, n);
}

int main() {
  @autoreleasepool {
    mtl::Ctx c;
    const auto at = mtl::slurp(mtl::tree_root() + "/engine/kernels/attn.metal");
    for (uint32_t h : {4u, 16u}) {
      @autoreleasepool {
        check_lanes(c, at, h, {1024, 2048, 8192, 32765}, {1, 7, 5, 3});
        check_lanes(c, at, h, {2047, 2048, 2049, 2050, 2051, 2052, 2053, 30001}, {2, 2, 2, 2, 2, 2, 2, 2});
        check_lanes(c, at, h, std::vector<uint32_t>(16, 32767), std::vector<uint32_t>(16, 1));
      }
    }
    auto regular = c.pipe(at, "qsa_select");
    auto compact = c.pipe(at, "qsa_compact");
    for (uint32_t nb : {513u, 576u, 1025u, 2049u, 8191u, 8192u, 8193u, 65536u, 262144u, 2097153u}) {
      @autoreleasepool { check(c, regular, compact, nb, nb > 262144 ? 16u : nb > 65536 ? 96u : 240u); }
    }
  }
}
