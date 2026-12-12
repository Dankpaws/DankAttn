// mmexp: the routed-expert pair of a Qwen4 decode step (gate|up then down) on the engine's own mm2, M=1 (see docs/hardware.md).
// Eight expert slots per call, picked at random from 256-expert layer copies (~2.5 GB, evicted between reps, so cold),
// in a chain of dependent dispatches. Variants at identical bytes:
//   engine   gate|up grouped + EPI 3 (SwiGLU into the down's input), down grouped  (Model::encode_layer, decode M <= MAXM)
//   noepi    gate|up grouped without the epilogue (EPI 0), down grouped             -> the epilogue's cost
//   dense    plain mm2 over 8 contiguous experts' bytes (N x 8), no slots           -> the grouped indirection's cost
//   fresh_slots     engine, with a one-threadgroup dispatch writing the slots on the GPU right before (as route does)
//   writer_control  the same writer dispatch on a dummy buffer, slots host-written  -> fresh - control = cost of fresh slots
// Prime's experts: W8 g64, gate|up N=1024 K=2048 (sgs 4), down N=2048 K=512 (sgs 1, nft 4), as the stage dump shows.
// Build: sh build.sh bench (-> build/mmexp). Run from the tree root.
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
// writes 8 distinct expert ids (as route does right before the expert matmuls); a = {offset, seed}
kernel void slotw(device uint* s [[buffer(0)]], constant uint2& a [[buffer(1)]], uint t [[thread_position_in_grid]]) {
  if (t < 8u) s[a.x + t] = (a.y * 131u + t * 37u) & 255u;
}
kernel void evict(device const uint4* W [[buffer(0)]], device uint* o [[buffer(1)]], constant uint& n [[buffer(2)]],
                  uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
  uint4 s = 0; for (uint j = gid; j < n; j += gsz) s += W[j]; o[gid & 4095] = s.x + s.y + s.z + s.w;
}
)";

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
  @autoreleasepool {
    mtl::Ctx C;
    const std::string root = argc > 1 ? argv[1] : ".";
    const std::string mmsrc = "#define ACT_FP16 1\n" + mtl::slurp(root + "/engine/kernels/mm2.metal");
    id<MTLComputePipelineState> pev = C.pipe(kAux, "evict"), psw = C.pipe(kAux, "slotw");
    const size_t EV = size_t(3) << 30;
    id<MTLBuffer> evb = C.buf(EV), evo = C.buf(16384);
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

    const uint32_t E = 256, SL = 8, H = 2048, I = 512, GS = 64;
    const uint32_t NGU = 2 * I, KGU = H, NDN = H, KDN = I;
    const size_t wgu = size_t(NGU) * KGU, sgu = size_t(NGU) * (KGU / GS) * 2;  // bytes per expert
    const size_t wdn = size_t(NDN) * KDN, sdn = size_t(NDN) * (KDN / GS) * 2;
    const int NL = 3;  // layer copies (~0.83 GB each)
    std::mt19937 rr(9);
    std::vector<id<MTLBuffer>> Wg(NL), Sg(NL), Wd(NL), Sd(NL);
    for (int l = 0; l < NL; l++) {
      Wg[l] = C.buf(wgu * E); Sg[l] = C.buf(sgu * E); Wd[l] = C.buf(wdn * E); Sd[l] = C.buf(sdn * E);
      for (id<MTLBuffer> b : {Wg[l], Wd[l]}) { uint8_t* p = (uint8_t*)b.contents; for (size_t j = 0; j < b.length; j++) p[j] = uint8_t(rr()); }
      for (id<MTLBuffer> b : {Sg[l], Sd[l]}) { __fp16* p = (__fp16*)b.contents; for (size_t j = 0; j < b.length / 2; j++) p[j] = __fp16(0.001f * (1 + rr() % 7)); }
    }
    // activations: gate|up input (fp16 frag, 16 rows), down input written by EPI 3 (fp16 frag per slot)
    id<MTLBuffer> X = C.buf(size_t(16) * H * 2), AF = C.buf(size_t(SL) * 16 * I * 2 + 4096), YG = C.buf(size_t(SL) * 16 * NGU * 4),
                  YD = C.buf(size_t(SL) * 16 * NDN * 4), P = C.buf(size_t(64) << 20), CNT = C.buf(size_t(1) << 20),
                  D = C.buf(1 << 20), SLOTS = C.buf(4096), NSL = C.buf(64), RM = C.buf(4096), TR = C.buf(1 << 16);
    { __fp16* x = (__fp16*)X.contents; for (size_t j = 0; j < size_t(16) * H; j++) x[j] = __fp16(float(int(rr() % 200) - 100) / 100.f); }
    memset(AF.contents, 0, AF.length); memset(CNT.contents, 0, CNT.length); memset(RM.contents, 0xff, RM.length);
    ((uint32_t*)NSL.contents)[0] = SL;

    const std::map<std::string, std::string> base = {{"XMASK", "1"}, {"WBITS", "8"}, {"GS", "64"}};
    auto with = [](std::map<std::string, std::string> m, std::map<std::string, std::string> x) { for (auto& [k, v] : x) m[k] = v; return m; };
    id<MTLComputePipelineState> p_gu_epi3 = C.pipe(mmsrc, "mm2", with(base, {{"GROUPED", "1"}, {"EPI", "3"}}));
    id<MTLComputePipelineState> p_grp = C.pipe(mmsrc, "mm2", with(base, {{"GROUPED", "1"}}));
    id<MTLComputePipelineState> p_dense = C.pipe(mmsrc, "mm2", base);

    auto args = [&](uint32_t N, uint32_t K, uint32_t sgs, bool grouped, uint32_t epiR, uint32_t xstride) {
      MmArgs a{};
      a.N = N; a.K = K; a.M = 1; a.ksplit = 1; a.sgs = sgs; a.xdiv = 1.0f; a.xstride = xstride;
      a.pstride = N; a.ystride = N; a.psplit = grouped ? N : 16 * N; a.R = epiR; a.H = H; a.HC = 4;
      if (grouped) { a.wstride = uint32_t(size_t(N) * K / 16); a.sstride = uint32_t(size_t(N) * (K / GS)); }
      return a;
    };
    auto nft_of = [](uint32_t N, uint32_t sgs) { uint32_t nft = 1; while (sgs * nft < 4 && (N / 32) % (nft * 2) == 0) nft *= 2; return nft; };
    // one encoder, NS pairs (gate|up, down), each pair on fresh random experts of the next layer copy
    auto chain = [&](int variant, int NS, bool cold) {
      id<MTLCommandBuffer> cb = [C.q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      std::uniform_int_distribution<uint32_t> ed(0, E - 1);
      for (int i = 0; i < NS; i++) {
        const int l = cold ? i % NL : 0;
        uint32_t sl[SL];
        for (uint32_t s = 0; s < SL; s++) { uint32_t x; do { x = ed(rr); } while (std::find(sl, sl + s, x) != sl + s); sl[s] = cold ? x : s; }
        if (variant < 2 || variant >= 3) {
          memcpy((uint32_t*)SLOTS.contents + (i % 64) * SL, sl, sizeof sl);  // slots for this pair (host-written, GPU-visible)
          const NSUInteger so = NSUInteger((i % 64) * SL * 4);
          if (variant >= 3) {  // the route-like writer: on the slots themselves (3) or on a dummy (4)
            const uint32_t wa[2] = {uint32_t(variant == 3 ? (i % 64) * SL : 0), uint32_t(i + 1)};
            [e setComputePipelineState:psw];
            [e setBuffer:(variant == 3 ? SLOTS : D) offset:0 atIndex:0];
            [e setBytes:wa length:8 atIndex:1];
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          }
          // gate|up
          const uint32_t sg1 = 4, nf1 = nft_of(NGU, sg1);
          MmArgs a1 = args(NGU, KGU, sg1, true, I, 0);
          [e setComputePipelineState:(variant == 1 ? p_grp : p_gu_epi3)];
          [e setBuffer:Wg[l] offset:0 atIndex:0]; [e setBuffer:Sg[l] offset:0 atIndex:1]; [e setBuffer:X offset:0 atIndex:2];
          [e setBuffer:P offset:0 atIndex:3]; [e setBuffer:YG offset:0 atIndex:4]; [e setBytes:&a1 length:sizeof a1 atIndex:5];
          [e setBuffer:SLOTS offset:so atIndex:6]; [e setBuffer:NSL offset:0 atIndex:7]; [e setBuffer:CNT offset:0 atIndex:8];
          [e setBuffer:AF offset:0 atIndex:9]; [e setBuffer:D offset:0 atIndex:10]; [e setBuffer:D offset:0 atIndex:11];
          [e setBuffer:TR offset:0 atIndex:12]; [e setBuffer:D offset:0 atIndex:13]; [e setBuffer:D offset:0 atIndex:14];
          [e setBuffer:RM offset:0 atIndex:15];
          [e setThreadgroupMemoryLength:size_t(sg1) * nf1 * 32 * 8 * 4 atIndex:0];
          [e dispatchThreadgroups:MTLSizeMake(NGU / 32 / nf1, 1, SL) threadsPerThreadgroup:MTLSizeMake(32 * sg1 * nf1, 1, 1)];
          // down: input = the EPI 3 output, one 16-row frag per slot
          const uint32_t sg2 = 1, nf2 = nft_of(NDN, sg2);
          MmArgs a2 = args(NDN, KDN, sg2, true, 0, 16 * I / 8);
          [e setComputePipelineState:p_grp];
          [e setBuffer:Wd[l] offset:0 atIndex:0]; [e setBuffer:Sd[l] offset:0 atIndex:1]; [e setBuffer:AF offset:0 atIndex:2];
          [e setBuffer:YD offset:0 atIndex:4]; [e setBytes:&a2 length:sizeof a2 atIndex:5];
          [e setThreadgroupMemoryLength:16 atIndex:0];
          [e dispatchThreadgroups:MTLSizeMake(NDN / 32 / nf2, 1, SL) threadsPerThreadgroup:MTLSizeMake(32 * sg2 * nf2, 1, 1)];
        } else {
          // dense: the same bytes as one matmul over 8 contiguous experts (N x 8), no slots; experts sl[0]..+8 clamp
          const uint32_t e0 = std::min<uint32_t>(sl[0], E - SL);
          const uint32_t sg1 = 4, nf1 = nft_of(NGU * SL, sg1);
          MmArgs a1 = args(NGU * SL, KGU, sg1, false, 0, 0);
          [e setComputePipelineState:p_dense];
          [e setBuffer:Wg[l] offset:wgu * e0 atIndex:0]; [e setBuffer:Sg[l] offset:sgu * e0 atIndex:1]; [e setBuffer:X offset:0 atIndex:2];
          [e setBuffer:P offset:0 atIndex:3]; [e setBuffer:YG offset:0 atIndex:4]; [e setBytes:&a1 length:sizeof a1 atIndex:5];
          for (int b = 6; b <= 15; b++) [e setBuffer:(b == 8 ? CNT : D) offset:0 atIndex:b];
          [e setThreadgroupMemoryLength:size_t(sg1) * nf1 * 32 * 8 * 4 atIndex:0];
          [e dispatchThreadgroups:MTLSizeMake(NGU * SL / 32 / nf1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * sg1 * nf1, 1, 1)];
          const uint32_t sg2 = 1, nf2 = nft_of(NDN * SL, sg2);
          MmArgs a2 = args(NDN * SL, KDN, sg2, false, 0, 0);
          [e setBuffer:Wd[l] offset:wdn * e0 atIndex:0]; [e setBuffer:Sd[l] offset:sdn * e0 atIndex:1]; [e setBuffer:AF offset:0 atIndex:2];
          [e setBuffer:YD offset:0 atIndex:4]; [e setBytes:&a2 length:sizeof a2 atIndex:5];
          [e setThreadgroupMemoryLength:16 atIndex:0];
          [e dispatchThreadgroups:MTLSizeMake(NDN * SL / 32 / nf2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * sg2 * nf2, 1, 1)];
        }
      }
      [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
      if (cb.error) mtl::die("command buffer", cb.error);
      return mtl::gpu_seconds(cb) * 1e6 / NS;
    };
    const double mb = (wgu + sgu + wdn + sdn) * SL / 1048576.0;
    printf("R mmexp experts %u of %u per call, W8 g64, %.2f MB per pair (gate|up %.2f + down %.2f)\n", SL, E, mb,
           (wgu + sgu) * SL / 1048576.0, (wdn + sdn) * SL / 1048576.0);
    const char* nm[] = {"engine", "noepi", "dense", "fresh_slots", "writer_control"};
    for (int round = 0; round < 2; round++)
      for (int v = 0; v < 5; v++) {
        warm(0.3);
        std::vector<double> c, h;
        for (int r = 0; r < 5; r++) { evict(); c.push_back(chain(v, 120, true)); }
        for (int r = 0; r < 5; r++) h.push_back(chain(v, 120, false));
        std::sort(c.begin(), c.end()); std::sort(h.begin(), h.end());
        printf("R mmexp variant=%s round=%d pair_cold_us=%.2f pair_hot_us=%.2f cold_gbs=%.0f\n", nm[v], round, c[2], h[2],
               mb * 1048576.0 / (c[2] * 1e-6) / 1e9);
        fflush(stdout);
      }
  }
}
