// mmlad: the mm2 decode k-loop ladder on real engine shapes (see docs/hardware.md).
// Runs the engine's own mm2 source (engine/kernels/mm2.metal, ACT_FP16 + XMASK as Model compiles it) at M=1 in a chain
// of dependent dispatches, cold (every dispatch on its own weight copy, ~1.5 GB of copies, evicted between reps) or hot
// (one copy), and strips pieces off the k-loop by source substitution:
//   full    the kernel as shipped
//   noop    unpack + matrix op removed (weight, activation and scale loads kept alive)
//   noX     also no activation loads (weight + scale loads, reduce, join, epilogue)
// Sweeps (sgs, ksplit) at fixed bytes (k-steps per simdgroup varies) and PF (k-steps of weights in flight).
// Build: sh build.sh bench (-> build/mmlad). Run from the tree root: build/mmlad [tree root]
#include "../engine/mtl.h"
#include "../engine/mm_args.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static const char* kAux = R"(
#include <metal_stdlib>
using namespace metal;
kernel void empty(device uint* d [[buffer(0)]], uint t [[thread_position_in_grid]]) { if (t == 0xFFFFFFFFu) d[0] = 1; }
// writes n uints of X (the matmul's activation input) from a few threadgroups, as hc_pre / route do before a matmul
kernel void xwrite(device uint* x [[buffer(0)]], constant uint2& a [[buffer(1)]], uint gid [[thread_position_in_grid]],
                   uint gsz [[threads_per_grid]]) {
  for (uint j = gid; j < a.x; j += gsz) x[j] = (x[j] & 0x7BFF7BFFu) ^ (a.y & 0x00010001u);  // keeps fp16 finite
}
kernel void evict(device const uint4* W [[buffer(0)]], device uint* o [[buffer(1)]], constant uint& n [[buffer(2)]],
                  uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
  uint4 s = 0; for (uint j = gid; j < n; j += gsz) s += W[j]; o[gid & 4095] = s.x + s.y + s.z + s.w;
}
)";

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::string rep(std::string s, const std::string& a, const std::string& b) {
  size_t p = s.find(a);
  if (p == std::string::npos) { fprintf(stderr, "ablation anchor not found: %s\n", a.c_str()); exit(2); }
  return s.replace(p, a.size(), b);
}

// noop: drop the matrix op but keep the weight loads alive (fold one word of each k-step into `keep`)
static std::string ablate(std::string src, int level) {
  if (level == 0) return src;
  src = rep(src, "  float acc[TILES][16];\n", "  float acc[TILES][16];\n  uint keep = 0;\n");
  src = rep(src, "      unpack_w(ring[u], wb);\n#endif", "      keep ^= ring[u][0].x ^ ring[u][WV - 1].w;\n#endif");
  if (level == 1) src = rep(src, "      op.run(xa, wb, c0);\n", "      keep ^= uint(as_type<ushort>(half(xa[0])));\n");
  if (level >= 2) {
    src = rep(src, "      op.run(xa, wb, c0);\n", "");
    src = rep(src, "#ifndef XFIRST\n      LOAD_X(0)\n#endif\n", "");
  }
  src = rep(src, "  // level 1: simdgroups of this threadgroup, in order", "  if (keep == 0x9E3779B9u) acc[0][0] += 1.0f;\n  // level 1: simdgroups of this threadgroup, in order");
  return src;
}

struct Shape { const char* nm; uint32_t N, K, wbits, gs, sgs, ks; };

int main(int argc, char** argv) {
  @autoreleasepool {
    mtl::Ctx C;
    const std::string root = argc > 1 ? argv[1] : ".";
    const std::string mmsrc = "#define ACT_FP16 1\n" + mtl::slurp(root + "/engine/kernels/mm2.metal");
    id<MTLComputePipelineState> pe = C.pipe(kAux, "empty"), pev = C.pipe(kAux, "evict"), pxw = C.pipe(kAux, "xwrite");
    // MMLAD_XW: 1 = a 4-threadgroup dispatch rewrites X before every mm2 (fresh input, as in the engine);
    //           2 = the same dispatch writes a dummy buffer instead (control: same dispatch + barrier cost)
    const int XW = getenv("MMLAD_XW") ? atoi(getenv("MMLAD_XW")) : 0;
    // MMLAD_EPI: run mm2 with this fused epilogue (1 = HC down silu(y/HC) frag, 2 = HC up stream mix), as the engine does
    const int EPIV = getenv("MMLAD_EPI") ? atoi(getenv("MMLAD_EPI")) : 0;
    id<MTLBuffer> E0b = C.buf(size_t(64) << 20), E1b = C.buf(size_t(64) << 20), E2b = C.buf(size_t(64) << 20);
    const size_t EV = size_t(3) << 30;
    id<MTLBuffer> evb = C.buf(EV), evo = C.buf(16384), dbuf = C.buf(64);
    memset(evb.contents, 1, EV);
    auto evict = [&] {
      id<MTLCommandBuffer> cb = [C.q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      const uint32_t n = uint32_t(EV / 16);
      [e setComputePipelineState:pev]; [e setBuffer:evb offset:0 atIndex:0]; [e setBuffer:evo offset:0 atIndex:1];
      [e setBytes:&n length:4 atIndex:2];
      [e dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    };
    auto warm = [&](double sec) { const double t0 = now_s(); while (now_s() - t0 < sec) evict(); };

    // engine configs (split_tab: W8 dense rows and the fp16 rows of the Prime pack); stage dump 2026-12-10 confirms them
    const std::vector<Shape> shapes = {
        {"gdn.in", 12352, 2048, 8, 128, 2, 1},  // mm.in in the stage dump: 193 TGs x 128 threads, 25.7 MB
        {"out", 2048, 4096, 16, 32, 8, 1},      // fp16, 64 TGs x 256
        {"hc.dn", 288, 8192, 16, 32, 4, 16},    // fp16, 9x16 TGs x 128
        {"hc.up", 8192, 256, 16, 32, 2, 1},     // fp16, 128 TGs x 128
        {"moe.in", 1312, 2048, 16, 32, 4, 4},   // fp16, 41x4 TGs x 128
    };
    const uint32_t MR = getenv("MMLAD_M") ? uint32_t(atoi(getenv("MMLAD_M"))) : 1u;  // rows (<= 16)
    const double SPAN = getenv("MMLAD_SPAN_GB") ? atof(getenv("MMLAD_SPAN_GB")) : 0.0;  // > 0: copies spread over this span
    const char* only = getenv("MMLAD_SHAPES");
    const bool quick = getenv("MMLAD_QUICK") != nullptr;  // engine split (PF 1, full kernel) only
    std::mt19937 rr(5);
    for (const auto& sh : shapes) {
      if (only && !strstr(only, sh.nm)) continue;
      const size_t wbytes = sh.wbits == 16 ? size_t(sh.N) * sh.K * 2 : size_t(sh.N) * sh.K * sh.wbits / 8;
      const size_t sbytes = sh.wbits == 16 ? 64 : size_t(sh.N) * (sh.K / sh.gs) * 2;
      const int NW = int(std::max<size_t>(8, std::min<size_t>(400, (size_t(1536) << 20) / wbytes)));
      std::vector<id<MTLBuffer>> Wt(NW), St(NW);
      std::vector<size_t> Woff(NW, 0);
      id<MTLBuffer> big = nil;
      if (SPAN > 0) {  // one large buffer, copy i at offset i * span / NW (16 KB aligned): same bytes, larger virtual span
        big = C.buf(size_t(SPAN * 1073741824.0));
        for (int i = 0; i < NW; i++) Woff[i] = (size_t(SPAN * 1073741824.0) / NW) & ~size_t(16383);
        for (int i = 0; i < NW; i++) Woff[i] *= size_t(i);
      }
      for (int i = 0; i < NW; i++) {
        if (big) Wt[i] = big; else Wt[i] = C.buf(wbytes);
        St[i] = C.buf(sbytes);
        uint8_t* w = (uint8_t*)Wt[i].contents + Woff[i];
        if (sh.wbits == 16) { __fp16* h = (__fp16*)w; for (size_t j = 0; j < wbytes / 2; j++) h[j] = __fp16(float(int(rr() % 200) - 100) * 1e-4f); }
        else for (size_t j = 0; j < wbytes; j++) w[j] = uint8_t(rr());
        __fp16* sc = (__fp16*)St[i].contents; for (size_t j = 0; j < sbytes / 2; j++) sc[j] = __fp16(0.001f * (1 + rr() % 7));
      }
      id<MTLBuffer> XD = C.buf(size_t(16) * sh.K * 2);  // dummy target for MMLAD_XW=2
      id<MTLBuffer> Xb = C.buf(size_t(16) * sh.K * 2), Pb = C.buf(size_t(64) * 16 * sh.N * 4 + 64), Yb = C.buf(size_t(16) * sh.N * 4),
                    Cb = C.buf(size_t(sh.N / 32) * 4 * 64 + 64), Db = C.buf(1 << 16);
      { __fp16* x = (__fp16*)Xb.contents; for (size_t j = 0; j < size_t(16) * sh.K; j++) x[j] = __fp16(float(int(rr() % 200) - 100) / 100.f); }
      memset(Cb.contents, 0, Cb.length);
      printf("\nR shape %s N=%u K=%u W%u g%u %.2f MB per call, %d cold copies; engine split sgs %u ksplit %u; M=%u span_gb=%.1f\n", sh.nm,
             sh.N, sh.K, sh.wbits, sh.gs, wbytes / 1048576.0, NW, sh.sgs, sh.ks, MR, SPAN > 0 ? SPAN : NW * wbytes / 1073741824.0);
      struct Cfg { uint32_t sgs, ks, pf; int abl; };
      std::vector<Cfg> cfgs;
      for (uint32_t pf : {1u, 2u, 4u}) if (!quick || pf == 1) cfgs.push_back({sh.sgs, sh.ks, pf, 0});
      if (!quick) for (int abl : {1, 2}) cfgs.push_back({sh.sgs, sh.ks, 1, abl});
      const uint32_t KS = sh.K / 32;
      if (!quick) for (uint32_t sgs : {1u, 2u, 4u, 8u, 16u})
        for (uint32_t ks : {1u, 2u, 4u, 8u, 16u, 32u}) {
          if (sgs == sh.sgs && ks == sh.ks) continue;
          const uint32_t G = sh.wbits == 16 ? KS : sh.K / sh.gs;  // split unit: k-steps (fp16) or scale groups (W8)
          if (G % (sgs * ks) || sgs * ks > G) continue;
          const uint32_t nks = KS / (sgs * ks);
          if (nks < 1 || nks > 64) continue;
          cfgs.push_back({sgs, ks, 1, 0});
        }
      std::map<std::string, id<MTLComputePipelineState>> pipes;
      for (const auto& c : cfgs) {
        std::map<std::string, std::string> defs = {{"XMASK", "1"}, {"WBITS", std::to_string(sh.wbits)}, {"GS", std::to_string(sh.gs)},
                                                   {"PF", std::to_string(c.pf)}};
        if (EPIV) defs["EPI"] = std::to_string(EPIV);
        const std::string key = std::to_string(c.pf) + "/" + std::to_string(c.abl) + "/" + std::to_string(EPIV);
        if (!pipes.count(key)) pipes[key] = C.pipe(ablate(mmsrc, c.abl), "mm2", defs);
        id<MTLComputePipelineState> pm = pipes[key];
        uint32_t nft = 1;
        while (c.sgs * nft < 4 && (sh.N / 32) % (nft * 2) == 0) nft *= 2;
        const uint32_t tgs = sh.N / 32 / nft, tpg = 32 * c.sgs * nft, nks = KS / (c.sgs * c.ks);
        MmArgs a{};
        a.N = sh.N; a.K = sh.K; a.M = MR; a.ksplit = c.ks; a.sgs = c.sgs; a.xdiv = 1.0f; a.psplit = 16 * sh.N; a.pstride = 16 * sh.N;
        if (EPIV == 1) { a.xdiv = 4.0f; a.R = 256; }   // engine: mm.dn with xdiv HC, epiR = R
        a.H = 2048; a.HC = 4;
        auto chain = [&](bool cold, bool emptyk) {
          id<MTLCommandBuffer> cb = [C.q commandBuffer];
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setComputePipelineState:emptyk ? pe : pm];
          for (int i = 0; i < NW; i++) {
            if (XW && !emptyk) {  // the writer dispatch before this matmul (serial encoder: a barrier between them)
              const uint32_t xa[2] = {uint32_t(size_t(16) * sh.K * 2 / 4), uint32_t(i)};
              [e setComputePipelineState:pxw];
              [e setBuffer:(XW == 1 ? Xb : XD) offset:0 atIndex:0];
              [e setBytes:xa length:8 atIndex:1];
              [e dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              [e setComputePipelineState:pm];
            }
            if (emptyk) { [e setBuffer:dbuf offset:0 atIndex:0]; }
            else {
              [e setBuffer:Wt[cold ? i : 0] offset:Woff[cold ? i : 0] atIndex:0];
              [e setBuffer:St[cold ? i : 0] offset:0 atIndex:1];
              [e setBuffer:Xb offset:0 atIndex:2];
              [e setBuffer:Pb offset:0 atIndex:3];
              [e setBuffer:Yb offset:0 atIndex:4];
              [e setBytes:&a length:sizeof a atIndex:5];
              for (int b = 6; b <= 15; b++) [e setBuffer:(b == 8 ? Cb : b == 9 ? E0b : b == 10 ? E1b : b == 11 ? E2b : Db) offset:0 atIndex:b];
              [e setThreadgroupMemoryLength:(c.sgs > 1 ? size_t(c.sgs) * nft * 32 * (MR <= 8 ? 8 : 16) * 4 : 16) atIndex:0];
            }
            [e dispatchThreadgroups:MTLSizeMake(tgs, c.ks, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
          }
          [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
          return mtl::gpu_seconds(cb) * 1e6 / NW;
        };
        warm(0.3);
        std::vector<double> vc, vh, ve;
        for (int r = 0; r < 5; r++) { evict(); vc.push_back(chain(true, false)); }
        for (int r = 0; r < 5; r++) vh.push_back(chain(false, false));
        for (int r = 0; r < 5; r++) ve.push_back(chain(false, true));
        std::sort(vc.begin(), vc.end()); std::sort(vh.begin(), vh.end()); std::sort(ve.begin(), ve.end());
        const char* an[] = {"full", "noop", "noX"};
        printf("R mm2 epi=%d xw=%d M=%u span_gb=%.1f shape=%s abl=%s sgs=%u ksplit=%u nft=%u pf=%u tgs=%u tpg=%u simdgroups=%u ksteps_per_sg=%u inflight_kb=%.0f "
               "cold_us=%.2f hot_us=%.2f empty_us=%.2f cold_gbs=%.0f\n",
               EPIV, XW, MR, SPAN > 0 ? SPAN : NW * wbytes / 1073741824.0, sh.nm, an[c.abl], c.sgs, c.ks, nft, c.pf, tgs * c.ks, tpg, tgs * c.ks * tpg / 32, nks,
               double(tgs * c.ks * tpg / 32) * c.pf * (sh.wbits == 16 ? 2048 : 1024) / 1024.0, vc[2], vh[2], ve[2], wbytes / (vc[2] * 1e-6) / 1e9);
        fflush(stdout);
      }
    }
  }
}
