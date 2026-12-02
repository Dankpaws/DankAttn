// Unit test for dankattn::KvPager (one wired arena of per-layer LRU pools + overflow <-> NVMe backing file)
// and the h4_pg_mark kernel. Exits non-zero on the first mismatch.
//   - every page the pager hands out holds exactly the bytes last written for it, under heavy
//     oversubscription, overflow spills, dirty write-back and coalesced reads (16- and 128-token pages,
//     kv8 and tq4 rows)
//   - LRU / pin invariants: hits never evict pages the same call needs; pinned pages survive
//   - drafter-style calls (no overflow) report pages that found no room instead of corrupting anything
//   - prefix-cache block read / write round trips (resident and cold, partial last block), invalidation
//   - a prefix-cache thread reading an idle prefix while the engine thread pages the same (shared) blocks
//   - h4_pg_mark marks exactly the (slot, page) set of a random selection, single-slot and lanes
#import <Metal/Metal.h>
#include "../engine/core/kv_pager.h"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <thread>
#include <vector>

using dankattn::KvPager;

static uint64_t mix(uint64_t s) {
  s ^= s >> 33; s *= 0xff51afd7ed558ccdull; s ^= s >> 33; s *= 0xc4ceb9fe1a85ec53ull; s ^= s >> 33;
  return s;
}
static void fill(uint8_t* p, size_t n, uint32_t layer, uint32_t cold, uint32_t ver) {
  uint64_t s = mix((uint64_t(layer) << 48) ^ (uint64_t(cold) << 16) ^ ver);
  for (size_t i = 0; i < n; i++) {
    if ((i & 7) == 0) s = mix(s + i);
    p[i] = uint8_t(s >> ((i & 7) * 8));
  }
}
static bool check(const uint8_t* p, size_t n, uint32_t layer, uint32_t cold, uint32_t ver) {
  std::vector<uint8_t> want(n);
  fill(want.data(), n, layer, cold, ver);
  return memcmp(p, want.data(), n) == 0;
}

#define REQUIRE(c, ...)                         \
  do {                                          \
    if (!(c)) {                                 \
      fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
      fprintf(stderr, __VA_ARGS__);             \
      fprintf(stderr, "\n");                    \
      return 1;                                 \
    }                                           \
  } while (0)

static bool run_io(std::vector<KvPager::IoOp>& ops) {
  for (auto& op : ops)
    if (!KvPager::run_one(op)) return false;
  return true;
}

static int suite(id<MTLDevice> dev, const char* label, uint32_t shift, size_t row) {
  constexpr uint32_t NL = 12, NBLK = 64;
  const uint32_t ppb = 128u >> shift, NPG = NBLK * ppb;
  const uint32_t POOL = std::max<uint32_t>(24u, NPG / 10u), OVF = NPG;
  const size_t pb = (size_t(1) << shift) * row;
  id<MTLBuffer> arena = [dev newBufferWithLength:KvPager::arena_bytes_for(NL, POOL, OVF, pb) options:MTLResourceStorageModeShared];
  REQUIRE(arena, "arena alloc");
  uint8_t* A = (uint8_t*)arena.contents;
  KvPager pg;
  REQUIRE(pg.init(NL, shift, POOL, OVF, NBLK, row, A), "init");
  REQUIRE(pg.page_bytes() == pb && pg.pages_per_block() == ppb && pg.num_cold() == NPG, "geometry");
  auto at = [&](uint32_t g) { return A + size_t(g) * pb; };
  std::vector<uint32_t> ver(size_t(NL) * NPG, 0);  // last version written per (layer, page); 0 = never

  // 1) write every page of every layer, a few pages a step (forces dirty evictions of earlier pages)
  const uint32_t WCH = std::min<uint32_t>(37u, POOL / 2u);
  for (uint32_t l = 0; l < NL; l++) {
    for (uint32_t c0 = 0; c0 < NPG; c0 += WCH) {
      std::vector<uint32_t> cs, out;
      for (uint32_t c = c0; c < std::min(NPG, c0 + WCH); c++) cs.push_back(c);
      out.resize(cs.size());
      REQUIRE(pg.ensure(l, cs.data(), cs.size(), true, false, out.data(), run_io), "write ensure l%u c%u", l, c0);
      for (size_t i = 0; i < cs.size(); i++) {
        REQUIRE(out[i] != KvPager::INVALID && out[i] / POOL == l, "write page outside layer pool");
        fill(at(out[i]), pb, l, cs[i], 1);
        ver[size_t(l) * NPG + cs[i]] = 1;
      }
      pg.unpin_all();
    }
  }
  // 2) decode-like steps: each layer selects a clustered + scattered set larger than its pool (overflow),
  //    plus a few dirty "write" pages that get version bumps
  std::mt19937 rng(1234 + shift);
  for (uint32_t step = 0; step < 60; step++) {
    for (uint32_t l = 0; l < NL; l++) {
      std::vector<uint32_t> wr = {NPG - 1 - (step % 8)}, wo(1);
      REQUIRE(pg.ensure(l, wr.data(), 1, true, false, wo.data(), run_io), "dirty ensure");
      ver[size_t(l) * NPG + wr[0]]++;
      fill(at(wo[0]), pb, l, wr[0], ver[size_t(l) * NPG + wr[0]]);
      pg.begin_resolve();
      std::set<uint32_t> s;
      const uint32_t base = (step * 13u) % NPG;
      for (uint32_t i = 0; i < POOL / 2; i++) s.insert((base + i) % NPG);       // clustered
      for (uint32_t i = 0; i < POOL; i++) s.insert(rng() % NPG);                // scattered
      s.insert(wr[0]);
      std::vector<uint32_t> cs(s.begin(), s.end()), out(cs.size());
      std::shuffle(cs.begin(), cs.end(), rng);
      cs.push_back(cs[0]);  // duplicate in the same call
      out.resize(cs.size());
      REQUIRE(pg.ensure(l, cs.data(), cs.size(), false, true, out.data(), run_io), "resolve ensure");
      std::set<uint32_t> gseen;
      for (size_t i = 0; i < cs.size(); i++) {
        REQUIRE(out[i] != KvPager::INVALID, "resolve left page %u unmapped", cs[i]);
        if (i + 1 < cs.size()) REQUIRE(gseen.insert(out[i]).second, "two pages share arena page %u", out[i]);
        const uint32_t v = ver[size_t(l) * NPG + cs[i]];
        REQUIRE(check(at(out[i]), pb, l, cs[i], v), "%s step %u layer %u page %u v%u: bytes differ", label, step, l, cs[i], v);
      }
      REQUIRE(out.back() == out[0], "duplicate mapped twice");
    }
    pg.unpin_all();
  }
  // 3) drafter-style (no overflow): more pages than the pool -> some INVALID, every mapped page exact
  {
    std::vector<uint32_t> cs, out;
    for (uint32_t c = 0; c < POOL * 2 && c < NPG; c++) cs.push_back(c);
    out.resize(cs.size());
    REQUIRE(pg.ensure(3, cs.data(), cs.size(), false, false, out.data(), run_io), "draft ensure io");
    uint32_t mapped = 0;
    for (size_t i = 0; i < cs.size(); i++) {
      if (out[i] == KvPager::INVALID) continue;
      mapped++;
      REQUIRE(out[i] / POOL == 3, "draft page outside pool");
      REQUIRE(check(at(out[i]), pb, 3, cs[i], ver[size_t(3) * NPG + cs[i]]), "draft page bytes");
    }
    REQUIRE(mapped == POOL, "draft mapped %u of a %u-page pool", mapped, POOL);
    // a dirty request with no room must fail
    std::vector<uint32_t> w = {POOL * 2 + 1}, wo(1);
    if (w[0] < NPG) REQUIRE(!pg.ensure(3, w.data(), 1, true, false, wo.data(), run_io), "dirty ensure without room succeeded");
    pg.unpin_all();
  }
  // 4) prefix-cache block round trips: read every block of layer 5 (resident or cold), partial last block
  std::vector<uint8_t> blk(size_t(128) * row), want(size_t(128) * row);
  for (uint32_t b = 0; b < NBLK; b++) {
    const size_t nb = (b == NBLK - 1) ? size_t(77) * row : size_t(128) * row;
    REQUIRE(pg.read_block_bytes(5, b, blk.data(), nb), "read_block_bytes");
    for (uint32_t sub = 0; sub < ppb; sub++) {
      const size_t o = sub * pb;
      if (o >= nb) break;
      const uint32_t c = b * ppb + sub;
      fill(want.data(), pb, 5, c, ver[size_t(5) * NPG + c]);
      REQUIRE(memcmp(blk.data() + o, want.data(), std::min(pb, nb - o)) == 0, "read_block_bytes block %u sub %u", b, sub);
    }
  }
  // write a block (version 50 for every page), then page it in and compare
  {
    const uint32_t b = 7;
    for (uint32_t sub = 0; sub < ppb; sub++) fill(blk.data() + sub * pb, pb, 5, b * ppb + sub, 50);
    REQUIRE(pg.write_block_bytes(5, b, blk.data(), size_t(128) * row), "write_block_bytes");
    std::vector<uint32_t> cs, out(ppb);
    for (uint32_t sub = 0; sub < ppb; sub++) { cs.push_back(b * ppb + sub); ver[size_t(5) * NPG + b * ppb + sub] = 50; }
    pg.begin_resolve();
    REQUIRE(pg.ensure(5, cs.data(), cs.size(), false, true, out.data(), run_io), "ensure after write_block");
    for (uint32_t sub = 0; sub < ppb; sub++) REQUIRE(check(at(out[sub]), pb, 5, cs[sub], 50), "write_block round trip sub %u", sub);
    pg.unpin_all();
  }
  // 5) invalidation: a recycled block's pages are gone everywhere and read back as zeros
  pg.invalidate_block(9);
  for (uint32_t l = 0; l < NL; l++)
    for (uint32_t sub = 0; sub < ppb; sub++) REQUIRE(pg.hot_slot_of(l, 9 * ppb + sub) == KvPager::INVALID, "invalidate left a mapping");
  REQUIRE(pg.read_block_bytes(2, 9, blk.data(), blk.size()), "read invalidated");
  for (size_t i = 0; i < blk.size(); i++) REQUIRE(blk[i] == 0, "invalidated block not zero");
  for (uint32_t l = 0; l < NL; l++)
    for (uint32_t sub = 0; sub < ppb; sub++) ver[size_t(l) * NPG + 9 * ppb + sub] = 0;
  // 6) a prefix-cache thread reads blocks 0..15 of layer 1 (an idle prefix) while the engine thread pages the
  //    same blocks (shared prefix) and others, with evictions, for a while
  {
    std::atomic<bool> stop{false}, bad{false};
    std::atomic<uint64_t> reads{0};
    std::thread th([&] {
      std::vector<uint8_t> b2(size_t(128) * row), w2(pb);
      while (!stop.load()) {
        for (uint32_t b = 0; b < 16 && !stop.load(); b++) {
          if (b == 9) continue;
          if (!pg.read_block_bytes(1, b, b2.data(), b2.size())) { bad = true; return; }
          for (uint32_t sub = 0; sub < ppb; sub++) {
            const uint32_t c = b * ppb + sub;
            fill(w2.data(), pb, 1, c, ver[size_t(1) * NPG + c]);
            if (memcmp(b2.data() + sub * pb, w2.data(), pb) != 0) { bad = true; return; }
          }
          reads++;
        }
      }
    });
    std::mt19937 r2(99);
    for (uint32_t step = 0; step < 300 && !bad.load(); step++) {
      pg.begin_resolve();
      std::set<uint32_t> s;
      for (uint32_t i = 0; i < POOL; i++) {
        uint32_t c = r2() % NPG;
        if (c / ppb == 9) continue;
        s.insert(c);
      }
      std::vector<uint32_t> cs(s.begin(), s.end()), out(cs.size());
      REQUIRE(pg.ensure(1, cs.data(), cs.size(), false, true, out.data(), run_io), "concurrent ensure");
      for (size_t i = 0; i < cs.size(); i++)
        REQUIRE(check(at(out[i]), pb, 1, cs[i], ver[size_t(1) * NPG + cs[i]]), "concurrent page bytes");
      pg.unpin_all();
    }
    stop = true;
    th.join();
    REQUIRE(!bad.load(), "prefix-cache thread read wrong bytes");
    REQUIRE(reads.load() > 0, "prefix-cache thread made no progress");
  }
  const auto st = pg.stats();
  REQUIRE(st.overflow > 0, "overflow never used");
  REQUIRE(st.pread_ops < st.pread_pages, "no read coalescing (%llu ops for %llu pages)", st.pread_ops, st.pread_pages);
  printf("kv_pager_test [%s, %u-token pages, %zu B/page, pool %u, %u pages/layer]: PASS | hits %llu misses %llu "
         "overflow %llu (peak %u) evict %llu | read %llu pages in %llu ops (%.1f MB) write %llu pages (%.1f MB)\n",
         label, 1u << shift, pb, POOL, NPG, st.hits, st.misses, st.overflow, st.overflow_peak, st.evictions,
         st.pread_pages, st.pread_ops, st.pread_bytes / 1e6, st.pwrite_pages, st.pwrite_bytes / 1e6);
  return 0;
}

// Expand `#include "x"` like mtl::slurp does for the engine.
static std::string slurp(const std::string& path, int depth = 0) {
  std::ifstream f(path);
  if (!f.good() || depth > 8) return "";
  std::string out, line;
  const std::string dir = path.substr(0, path.rfind('/'));
  while (std::getline(f, line)) {
    const size_t p = line.find_first_not_of(" \t");
    if (p != std::string::npos && line.compare(p, 10, "#include \"") == 0) {
      const size_t q = line.find('"', p + 10);
      out += slurp(dir + "/" + line.substr(p + 10, q - p - 10), depth + 1) + "\n";
    } else {
      out += line + "\n";
    }
  }
  return out;
}

// h4_pg_mark against a CPU reference (compiles hy4.metal with the pager's macros, so the whole file is checked)
static int pg_mark_test(id<MTLDevice> dev, const std::string& root) {
  const std::string text = slurp(root + "/engine/kernels/hy4.metal");
  REQUIRE(!text.empty(), "cannot read engine/kernels/hy4.metal");
  NSString* src = [NSString stringWithUTF8String:text.c_str()];
  for (int lanes = 0; lanes < 2; lanes++) {
    MTLCompileOptions* o = [MTLCompileOptions new];
    o.languageVersion = MTLLanguageVersion4_0;  // as engine/mtl.h compiles every kernel
    o.mathMode = MTLMathModeSafe;
    NSMutableDictionary* defs = [@{@"PAGED_KV" : @"1", @"LAT_SHIFT" : @"4", @"ATT_SLIDING" : @"0", @"ATT_KV8" : @"1"} mutableCopy];
    if (lanes) defs[@"LANES"] = @"1";
    o.preprocessorMacros = defs;
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:o error:&err];
    REQUIRE(lib, "hy4.metal (LANES=%d, LAT_SHIFT=4) does not compile: %s", lanes, err ? err.localizedDescription.UTF8String : "?");
    for (NSString* k in @[ @"h4_attn_in", @"h4_attn_mma", @"h4_idx_pool", @"h4_idx_score_mma" ]) {
      id<MTLFunction> fn = [lib newFunctionWithName:k];
      REQUIRE(fn, "missing %s", k.UTF8String);
      id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
      REQUIRE(ps, "pipeline %s (LANES=%d): %s", k.UTF8String, lanes, err ? err.localizedDescription.UTF8String : "?");
    }
    if (lanes) continue;
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"h4_pg_mark"] error:&err];
    REQUIRE(ps, "h4_pg_mark pipeline");
    id<MTLCommandQueue> q = [dev newCommandQueue];
    const uint32_t SELMAX = 2048, M = 37, SLOTS = 4, CAP = 65536, shift = 4, words = (CAP >> shift) / 32;
    std::mt19937 rng(7);
    for (int mode = 0; mode < 2; mode++) {
      id<MTLBuffer> sel = [dev newBufferWithLength:size_t(M) * SELMAX * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> nsel = [dev newBufferWithLength:M * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bits = [dev newBufferWithLength:size_t(SLOTS) * words * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> rl = [dev newBufferWithLength:M * 4 options:MTLResourceStorageModeShared];
      memset(bits.contents, 0, bits.length);
      std::vector<std::set<uint32_t>> want(SLOTS);
      for (uint32_t m = 0; m < M; m++) {
        const uint32_t n = rng() % (SELMAX + 1), lane = mode ? rng() % SLOTS : 2u;
        ((uint32_t*)nsel.contents)[m] = n;
        ((uint32_t*)rl.contents)[m] = lane;
        for (uint32_t j = 0; j < SELMAX; j++) {
          const uint32_t t = (j < n) ? ((rng() % 3) ? (rng() % 4096) : (rng() % CAP)) : 0xFFFFFFFFu;  // past nsel: garbage
          ((uint32_t*)sel.contents)[size_t(m) * SELMAX + j] = t;
          if (j < n) want[lane].insert(t >> shift);
        }
      }
      struct { uint32_t M, selmax, shift, words, lanes, slot; } a{M, SELMAX, shift, words, uint32_t(mode), 2u};
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:ps];
      [e setBuffer:sel offset:0 atIndex:0];
      [e setBuffer:nsel offset:0 atIndex:1];
      [e setBuffer:bits offset:0 atIndex:2];
      [e setBytes:&a length:sizeof a atIndex:3];
      [e setBuffer:rl offset:0 atIndex:4];
      [e dispatchThreads:MTLSizeMake(SELMAX, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      REQUIRE(!cb.error, "pg_mark command buffer failed");
      const uint32_t* B = (const uint32_t*)bits.contents;
      for (uint32_t s = 0; s < SLOTS; s++)
        for (uint32_t p = 0; p < (CAP >> shift); p++) {
          const bool got = (B[size_t(s) * words + p / 32] >> (p % 32)) & 1u;
          REQUIRE(got == (want[s].count(p) != 0), "pg_mark mode %d slot %u page %u: got %d", mode, s, p, int(got));
        }
      printf("h4_pg_mark [%s]: PASS (%zu pages marked)\n", mode ? "lanes" : "single slot",
             want[0].size() + want[1].size() + want[2].size() + want[3].size());
    }
  }
  return 0;
}

int main(int argc, char** argv) {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { fprintf(stderr, "no Metal device\n"); return 1; }
    for (uint32_t shift : {4u, 7u}) {
      if (suite(dev, "kv8", shift, 640) != 0) return 1;
      if (suite(dev, "tq4", shift, 368) != 0) return 1;
    }
    const std::string root = argc > 1 ? argv[1] : ".";
    if (pg_mark_test(dev, root) != 0) return 1;
    printf("ALL KV PAGER TESTS PASSED\n");
  }
  return 0;
}
