// DankAttn: Qwen3.8-Flash-Next (qwen4_exp) on a DankAttn pack, M <= 16 rows per step.
#pragma once
#include "core/pack_identity.h"
#include "core/pack.h"
#include "core/qwen_prefill.h"
#include "core/mtl4.h"
#include "core/burst_edit.h"
#include "mtl.h"
#include "qvision.h"
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <span>
#include <vector>
#include <functional>
#include <chrono>
#include <map>
#include <array>
#include <deque>
#include <algorithm>
#include <dispatch/dispatch.h>
#include <memory>
#include <unordered_map>

namespace qwen {

// Build-time sizes. The old -DOPUS_MAXM / -DOPUS_MP spellings still work.
#if defined(OPUS_MAXM) && !defined(DANKATTN_MAXM)
#define DANKATTN_MAXM OPUS_MAXM
#endif
#if defined(OPUS_MP) && !defined(DANKATTN_MP)
#define DANKATTN_MP OPUS_MP
#endif
#ifndef DANKATTN_MAXM
#define DANKATTN_MAXM 64
#endif
constexpr uint32_t MAXM = DANKATTN_MAXM;   // most rows of a step on the decode kernels (capacity; wide exact steps)
#ifndef DANKATTN_VMAX
#define DANKATTN_VMAX 16
#endif
// decode / verify / lane rows per step: every scheduling decision, and the decode-vs-prefill threshold of any forward
// that does not ask for a wide exact step (Model::wide)
constexpr uint32_t VMAX = DANKATTN_VMAX;
static_assert(VMAX <= MAXM && VMAX <= 16, "VMAX: at most 16 rows and at most MAXM");
constexpr uint32_t ASPLIT = 32; // attention key splits per row, max (SMAX in attn.metal)
#ifndef DANKATTN_MP
#define DANKATTN_MP 2048
#endif
constexpr uint32_t MP = DANKATTN_MP;  // prefill rows per step
constexpr int NSLOT = 16;       // per-call RoPE / token slots inside one command buffer
constexpr uint32_t MAXD = 7;    // most MTP drafts per round

using dankattn::Lin;
using dankattn::Raw;
using dankattn::qwen_pf::DensePath;

struct Layer {
#ifdef DANKATTN_RETENTION_BENCH
  Lin dense_in;  // retained Q/gate/K/V view of in, with the same split-K plan
#endif
  bool attn = false, ple = false;
  Lin ahc_dn, ahc_up, mhc_dn, mhc_up, in, out, moe_in, moe_sdown, moe_gu, moe_dn, ple_kv;
  Lin ffn_gu, ffn_dn;                              // dense Qwen4 SwiGLU (no MoE): gate | up, down
  Raw ahc_norm, mhc_norm;
  Raw conv, A_log, dt_bias, gnorm;                 // GDN
  Raw q_norm, k_norm, iq_norm, ik_norm;            // attention
  Raw ple_nk, ple_nq, ple_nc, ple_conv;            // PLE
  // state
  id<MTLBuffer> S, convh;                          // GDN
  id<MTLBuffer> Kc, Vc, rawk, bk;                  // attention cache
  id<MTLBuffer> plehist;                           // PLE conv history
  id<MTLBuffer> gin;                               // GDN layer input rows (kept for commit)
};

// A text decode lane with just the mutable target state. The execution driver
// owns the weights, gin, hidden tiles, logits and all other scratch.
struct BranchSlot {
  std::vector<Layer> L;
  id<MTLBuffer> h_last_row = nil;
  uint32_t cap = 0, pos = 0, conv_par = 0, ple_par = 0;
  std::vector<uint32_t> history;  // only the PLE n-gram suffix is needed
};

struct Checkpoint {  // recurrent state at a prefill boundary (pos multiple of CKPT)
  uint32_t pos = 0, conv_par = 0, ple_par = 0;
  dankattn::qwen_pf::MtpMatmul mtp_matmul{};
  id<MTLBuffer> blob = nil;               // per layer S, convh, plehist, then the last-row hidden
  id<MTLBuffer> df2_blob = nil;           // optional complete draft K/V ring
  uint64_t pinned = 0;                     // > 0: a later request branched from here (kept; larger = more recent)
};

// Exact speculation (serve mode, requests with constrained decoding / logprobs / penalties): generate()
// drafts as usual, but every verify row is re-sampled by the caller's exact sampler under the request's
// token mask, and drafts are kept while they equal those samples. Implemented by serve.inc.
struct ExactHook {
  bool observe = false;  // report logprobs without changing the native sample
  bool constrained = false;  // masks come from the front end (OPMK / OPFF / OPSM)
  bool fuse_unrestricted = false;  // unrestricted (empty-mask) rounds can run fused native DFlash2
  virtual bool cancelled() const = 0;
  virtual ~ExactHook() = default;
  // the control message for the token after the current anchor: a mask (empty: any token) or, is_ff,
  // a forced span. false: cancelled / closed.
  virtual bool ctrl(bool& is_ff, std::vector<uint32_t>& ids) = 0;
  virtual void probe(const std::vector<uint32_t>& drafts) = 0;          // SPEC_PROBE: masks after each draft
  virtual bool probe_masks(std::vector<std::vector<uint32_t>>& m) = 0;  // the probe's answer
  virtual void accept(uint32_t n) = 0;                                   // SPEC_ACCEPT
  // sample row `row` of logits (token position pos) under `allow`; keeps its logprob for lp(row)
  virtual uint32_t sample(id<MTLBuffer> logits, size_t byte_off, const std::vector<uint32_t>* allow, uint32_t pos,
                          uint32_t row) = 0;
  // optional batched exact sampling across rows 0..n_rows-1 in one GPU dispatch; returns false to fall back
  virtual bool sample_batch(id<MTLBuffer> /*logits*/, uint32_t /*row_stride_floats*/,
                            const std::vector<const std::vector<uint32_t>*>& /*allows*/, uint32_t /*pos0*/,
                            uint32_t /*n_rows*/, std::vector<uint32_t>& /*out*/) {
    return false;
  }
  virtual void lp(uint32_t row, uint32_t tok) = 0;  // send row's logprob (before the token is emitted)
};

struct SpecStats {
  double prefill_ms = 0, draft_ms = 0, verify_ms = 0;
  uint32_t rounds = 0, accepted = 0, reused = 0, drafted = 0;
  double cpu_encode_ms = 0, cpu_host_ms = 0, wall_ms = 0;
  double commit_ms = 0;  // joint speculation: the lanes' commit command buffer
  // hybrid chain: verify rows fed, context-lookup tokens proposed / tested / accepted
  uint32_t rows = 0, lk_proposed = 0, lk_tested = 0, lk_accepted = 0, lk_override = 0;
  // streak mode: chunks verified through the prefill path, how many rolled back, tokens gained
  uint32_t streak_chunks = 0, streak_fail = 0, streak_tokens = 0, ext_batches = 0, drafts_made = 0, tol_accepted = 0;
  double streak_ms = 0;
};

// Context-continuation + prediction-buffer burst index lives in engine/core/burst_edit.h.
using Lookup = dankattn::BurstEdit;

// Confidence-scheduled DFlash2 verify width (DANKATTN_DF2_SCHED=0 disables). The drafter's selector scores
// 16 candidates per position; the softmax probability of its pick is a calibrated acceptance estimate
// (measured 2026-12-04 on 33 SPEED-Bench prompts: bins match their acceptance within a few points at
// every position). Each round verifies the k drafts (0..K) that maximise E[tokens] - lam * cost(k + 1):
// E from the per-(position, prob bin) acceptance table, learned online; cost from a verify-ms-per-row line
// fitted online on this machine; lam the realised tokens per ms. Fewer rows never change the output.
struct Df2Sched {
  static constexpr int NB = 8;
  double q[4][NB] = {{.20, .32, .54, .69, .74, .84, .91, .98},
                     {.18, .33, .56, .63, .73, .85, .91, .98},
                     {.15, .32, .46, .67, .77, .86, .91, .98},
                     {.19, .35, .53, .66, .78, .87, .92, .98}};
  // verify ms = c0 + c1 * rows by exponentially weighted least squares; prior from the M5 Ultra
  // (8.29 ms at 1 row, 12.98 at 8, ctx 2K) that only shapes the slope until rows vary
  double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
  double lam = 0.2;
  static constexpr double C1P = 0.67, KS = 20.0;
  Df2Sched() { observe(1, 8.29, 3.0); observe(8, 12.98, 3.0); }
  static int bin(float p) {
    static const float e[NB] = {0.f, .3f, .5f, .7f, .8f, .9f, .95f, .98f};
    int b = 0;
    while (b + 1 < NB && p >= e[b + 1]) b++;
    return b;
  }
  void observe(uint32_t rows, double ms, double w = 1.0) {
    const double f = 0.99;
    sw = sw * f + w; sx = sx * f + w * rows; sy = sy * f + w * ms;
    sxx = sxx * f + w * rows * rows; sxy = sxy * f + w * rows * ms;
  }
  double cost(uint32_t rows) const {
    const double mx = sx / sw, my = sy / sw;
    const double vx = sxx / sw - mx * mx, cv = sxy / sw - mx * my;
    const double c1 = (cv * sw + KS * C1P) / (vx * sw + KS);
    return my + c1 * (double(rows) - mx);
  }
  uint32_t choose(const float* prob, uint32_t K) const {
    double E = 1.0, P = 1.0, best = -1e300;
    uint32_t bk = 0;
    for (uint32_t k = 0; k <= K; k++) {
      if (k) { P *= q[std::min<uint32_t>(k - 1, 3)][bin(prob[k - 1])]; E += P; }
      const double v = E - lam * cost(k + 1);
      if (v > best) { best = v; bk = k; }
    }
    return bk;
  }
  // positions 0..n-1 were verified as drafts; the first a were accepted
  void learn(const float* prob, uint32_t n, uint32_t a) {
    for (uint32_t p = 0; p < n && p <= a; p++) {
      double& r = q[std::min<uint32_t>(p, 3)][bin(prob[p])];
      r = 0.97 * r + 0.03 * (p < a ? 1.0 : 0.0);
    }
  }
};

struct GdnArgs { uint32_t M, split, N, nk, nv, dk, dv, conv_par, mode, row0 = 0; };
struct NgramTable;

// Owned by one serving request. Workers write only private CPU storage.
// Join on cancellation before the table or request can go away.
struct PleSlice {
  dispatch_group_t group = nil;
  std::shared_ptr<std::vector<uint16_t>> data;
  uint32_t start = 0, rows = 0;
  ~PleSlice() { if (group) dispatch_group_wait(group, DISPATCH_TIME_FOREVER); }
};
struct Rec;  // CPU-side PLE n-gram rows (engine/ngram.mm)

// kv8 for Models built from now on: -1 = from DANKATTN_KV8, else 0/1 (kvtest builds one of each)
inline int kv8_force = -1;
inline bool kv8_default() {
  if (kv8_force >= 0) return kv8_force != 0;
  const char* e = getenv("DANKATTN_KV8");
  return e && atoi(e) != 0;
}

#ifdef DANKATTN_RETENTION_BENCH
struct RetentionState {
  bool active = false;
  uint32_t prefix_len = 0;
  uint32_t kept = 0;
  bool dense_no_idx = false;
  uint32_t physical(uint32_t logical) const {
    return active ? kept + (logical - prefix_len) : logical;
  }
};
#endif
struct Model {
  dankattn::PackIdentity pack_identity;
  mtl::Ctx C;
  std::string dir;
  // config
  uint32_t H, HC, R, nL, vocab, E, topk, I, eos;
  uint32_t nh, nkv, hd, inh, ihd, rot, ratio, budget;
  uint32_t nk, nv, dk, dv;
  double rope_theta;
  std::vector<int> ple_layers;
  // dense: Qwen4 SwiGLU layers instead of MoE (no num_experts in the config; E = topk = I = 0),
  // If its intermediate size. gdn_silu: GDN output gate is silu (output_gate_type, else hidden_act).
  bool dense = false, gdn_silu = false, big_gpu = false;
  uint32_t If = 0;
  id<MTLComputePipelineState> k_ffn_act = nil;
  void encode_ffn(Rec& rc, Layer& l, uint32_t M);
  // weights
  std::vector<id<MTLBuffer>> files;
  std::vector<Layer> L;
  Lin mix_dn, mix_up, lm_head;
  Raw mix_norm, embed;
  NgramTable* ngram = nullptr;
  // kernels
  id<MTLComputePipelineState> k_mm_w8g128, k_mm_w8g64, k_mm_w4g128, k_mm_w4g128_grp, k_mm_w4g64_grp, k_mm_w8g128_grp = nil, k_mm_w8g64_grp = nil, k_mm_w4g64, k_mm_w4g128_grp_x2, k_mm_w8g64_x1, k_hc_pre, k_hc_pre_pf, k_hc_pre_pf_q8 = nil, k_hc_mid, k_hc_mix, k_gdn, k_gdn_verify = nil, k_gdn_acc = nil,
      k_embed, k_argmax, k_route, k_plan, k_act, k_comb, k_attn_prep, k_attn_blocks, k_qsa, k_attn_rows,
      k_ple_gate, k_ple_conv, k_ple_conv_acc = nil;
  // scratch
  id<MTLBuffer> ids, h, hn, hnf, ydn, df, inj, ymw, x, xf, yin, of, yo, topi, topw, sgate, shf, slots, nslots,
      slot_of, rmask, ygu, af, yd, ysh, moe_o, logits, amax_i, amax_v, rope, rope_blk, q, gate, iq, scores, sel, nsel,
      ple_e, ple_gv, ple_gvn, mix_x, part, counters, h_tgt, lane_h_tgt, mtp_h, seed_h, erows, pe, ph;
  id<MTLComputePipelineState> k_copy, k_rms_frag, k_mtp_fuse, k_route_rows, k_plan_tiles, k_gather, k_comb_tiles;
  bool fused_layout = false, attn_mma = false, attn_tile_splits = false;
  bool kv8 = kv8_default();  // K/V caches as int8 + half scale per 32 dims (attn.metal kv8_scales)
  size_t kv_data(size_t rows) const { return rows * nkv * hd; }
  size_t kv_bytes(size_t ntok) const { return kv8 ? ntok * nkv * hd + ntok * nkv * (hd / 32) * 2 : ntok * nkv * hd * 2; }
  // blit src's K/V cache rows [0, P) into dst (caps may differ: kv8 scales sit after cap rows)
  void kv_copy(id<MTLBlitCommandEncoder> bl, const struct Layer& s, uint32_t scap, struct Layer& d, size_t P) const;
  id<MTLComputePipelineState> k_plan_count, k_plan_prefix, k_plan_scatter, k_zero, k_plan_lists;
  id<MTLComputePipelineState> k_mmpg_gu[2][2][2], k_mmpg_dn[2][2][2];  // [w8][gs64][fast]
  id<MTLComputePipelineState> k_mmpg_gu_i8[2][2], k_mmpg_dn_i8[2][2];  // [w8][gs64] MMP_I8=1: grouped MoE prefill (CH=4)
  id<MTLBuffer> plan_cnt, plan_first;
  id<MTLBuffer> roff, rcnt, rlist, wtile, mmpg_ind;
  id<MTLBuffer> nsel_trunk, nsel_mtp;
  id<MTLSharedEvent> ple_event;
  uint64_t ple_wait = 0, ple_counter = 0;
  dispatch_group_t plain_rows_grp = nil;  // forward(): this step's async n-gram rows (nil: none in flight)  // > 0: wait for ple_event >= ple_wait before PLE
  id<MTLComputePipelineState> k_qsa_scores, k_qsa_compact = nil;
  size_t qsa_slab_words = 0;  // score scratch available for sub-batching, or zero for the original layout
  uint32_t qsa_compact_nb = 0;  // minimum complete blocks at the first prefill row
  // long-context block select (attn.metal qsa_mt): decode/verify rows with >= qmt_nb blocks
  // (DANKATTN_QSA_MT_NB, 0 = off) take six chunked dispatches instead of one threadgroup per row
  static constexpr uint32_t QMT_CH = 4096;
  id<MTLComputePipelineState> k_qsa_mt = nil;
  // two-stage sampling (ops.metal sample_chunk / sample_merge; DANKATTN_SAMPLE2=0 keeps sample_rows)
  id<MTLComputePipelineState> k_sample_chunk = nil, k_sample_merge = nil;
  id<MTLBuffer> samp_cand = nil;
  uint32_t samp_rows = 0;
  // exact lm_head pruning (DANKATTN_LM_PRUNE=1, 2 = also run the full head and check; ops.metal lp_*): a W8
  // shadow head and per-row bounds built at load from a 16-bit head; candidates recomputed with the head's mm2
  static constexpr uint32_t LP_CAP = 64;  // gathered fragments (2,048 rows); more falls back to the full head
  int lp_mode = 0;
  bool lp_report_owner = false;
  uint32_t lp_n = 0;
  bool lp_full = false;  // a caller reads the whole logits row (logprobs, exact lanes, grammar, TOL, debug)
  Lin lmq, lpw;
  id<MTLBuffer> lp_c = nil, lp_yh = nil, lp_tk = nil, lp_bits = nil, lp_slot = nil, lp_ctl = nil, lp_y = nil, lp_xn = nil;
  id<MTLBuffer> lp_ref = nil, lp_refi = nil, lp_st = nil;
  id<MTLComputePipelineState> k_lp_chunk = nil, k_lp_mark = nil, k_lp_bucket = nil, k_lp_gather = nil, k_lp_scatter = nil,
                              k_lp_check = nil, k_lp_scatter_max = nil;
  id<MTLBuffer> mm_ind = nil;  // mm(): dispatch the main grid indirectly from mm_ind at mm_ind_off
  size_t mm_ind_off = 0;
  void lp_build(const Model* share, bool big_gpu);
  bool encode_lm_pruned(Rec& rc, uint32_t M, const void* rs, size_t rs_len, bool per_row, float temp, uint32_t top_k);
  void lp_report() const;
  void encode_sample(Rec& rc, const char* name, id<MTLBuffer> lg, id<MTLBuffer> out, const void* sa, size_t sa_len,
                     id<MTLBuffer> idmap, size_t idmap_off, const void* rs, size_t rs_len, uint32_t M, uint32_t N);
  id<MTLBuffer> qmt_h = nil, qmt_c = nil;
  uint32_t qmt_nb = 0, qmt_cmax = 0;
  uint32_t hct = 256;
  id<MTLComputePipelineState> k_gdn_pre, k_gdn_scan, k_gdn_post, k_gdn_chunk_wy, k_gdn_chunk_recur;
  id<MTLBuffer> g_qn, g_kn, g_vv, g_o, g_bd;
  id<MTLBuffer> g_w, g_u, g_ks, g_qs, g_p, g_gc;
  void encode_gdn(Rec& rc, Layer& l, id<MTLBuffer> gi, const GdnArgs& ga, uint32_t M);
  id<MTLComputePipelineState> k_epi1[2][2], k_epi2[2][2], k_epi3[2][2];  // epi3: [w8 experts][gs64]
  // Match the original pipeline as well as its exact reduction tree.
  struct RowKernel {
    id<MTLComputePipelineState> original, specialized;
    uint32_t k, slices, splits;
  };
  std::vector<RowKernel> row_kernels, verify_kernels, expert_kernels[2], dense_kernels[2];
  id<MTLComputePipelineState> k_hc_pre_residual = nil;
  id<MTLComputePipelineState> k_mm_w16 = nil, k_epi1_w16 = nil, k_epi2_w16 = nil;
  id<MTLComputePipelineState> k_mmp_w16[3] = {}, k_mmp_w16_nf2[3] = {}, k_mmp_w16_nf1f[3] = {};
  bool act_fp16 = false, has_w16 = false;
  id<MTLComputePipelineState> k_mm_sm[2][3];  // [gs64][epi]: small-M W8 SIMD matvec (M <= MAXM)
  bool commit_overlap = false, gdn_commit_started = false;  // encode_commit / encode_df2_commit: independent layers without barriers
  std::vector<id<MTLBuffer>> df2_kv_ctx_l;  // drafter commit K/V scratch per layer (commit_overlap, <= MAXM rows)
  id<MTLComputePipelineState> k_mmp[2][2][3];  // prefill dense matmul [w4][gs64][epi]
  id<MTLComputePipelineState> k_mmp_nf2[2][2][3];  // MMP_NF=2 MMP_FAST=1
  id<MTLComputePipelineState> k_mmp_nf1f[2][2][3]; // MMP_NF=1 MMP_FAST=1 (odd N/32 shapes: mm.dn, moe.in)
  id<MTLComputePipelineState> k_mmp_i8[2][2][3];   // MMP_I8=1 MMP_NF=2 MMP_FAST=1
  id<MTLComputePipelineState> k_frag_q8[2];        // [gs64]: bf16 frag -> int8 frag + per-(row,group) scale
  id<MTLBuffer> x_i8, x_sc;
  uint32_t mmp_min = 512;
  uint32_t unsplit_rows = 0;  // preserve the dense matmul algorithm on partial prefill slices
  bool mmp_eligible(uint32_t rows) const { return std::max(rows, unsplit_rows) >= mmp_min; }
  DensePath dense_path(uint32_t rows, DensePath replay = DensePath::Auto) const {
    if (replay != DensePath::Auto) return replay;
    if (dec(rows)) return DensePath::Decode;
    return use_mmp && mmp_eligible(rows) ? DensePath::Mmp : DensePath::Prefill;
  }
  uint32_t mmp_ch = 8;  // mmp row blocks per threadgroup (one simdgroup each): 8 = 128 rows per weight read
  uint32_t xf_q8_gs = 0;      // non-zero when x_i8/x_sc already hold frag_q8(xf, M, K, gs)
  // ride-along prefetch: the next ungrouped mm2 dispatches carry extra threadgroups that read
  // pf (the weights of an upcoming bandwidth-bound op), pf_mb bytes each (0 disables)
  struct Pf { id<MTLBuffer> b = nil; size_t off = 0, bytes = 0; } pf;
  size_t pf_mb = size_t(16) << 20, pf_take = 0;
  id<MTLBuffer> pf_sink;
  size_t pf_hc = 0, pf_gdn = 0, pf_route = 0, pf_comb = 0;  // bytes carried per op (DANKATTN_PF_HC/GDN/ROUTE/COMB, MB)
  // acceptance estimate of an MTP draft by argmax margin (best logit - runner-up), calibrated online
  double conf_rate[6] = {0.35, 0.42, 0.58, 0.85, 0.90, 0.97};
  static uint32_t conf_bin(float m) { return m < 1.0f ? 0 : m < 2.0f ? 1 : m < 3.0f ? 2 : m < 5.0f ? 3 : m < 8.0f ? 4 : 5; }
  std::map<std::string, double>* mtp_profile = nullptr;  // per-op times of mtp_forward (mprof mode)
  std::vector<uint16_t> pre_frag;  // n-gram rows of the next prefill chunk, fetched in the background
  uint32_t pre_frag_M = 0;
  bool pf_mm = false;
  // mm2 TILES 2 / 4 variants of each decode pipeline: not built (wide steps run TILES 1 blocks; kept for experiments)
  std::map<void*, std::array<id<MTLComputePipelineState>, 2>> mm2_tiled;
  static uint32_t tiles_for(uint32_t M) { return M <= 16 ? 1 : M <= 32 ? 2 : 4; }
  bool rmask_on = false;  // decode MoE: moe_route wrote rmask for this step's slots (DANKATTN_RMASK=0 disables)
  bool rmask_ok = true;
  bool pipe_is_gather(id<MTLComputePipelineState> p) const {
    for (int b = 0; b < 2; b++)
      for (int g = 0; g < 2; g++)
        if (p && (p == k_epi3_ga[b][g] || p == k_grp_ga[b][g])) return true;
    return false;
  }
  bool red2 = false;   // join mm2's ksplit partials with a second dispatch instead of atomics (DANKATTN_RED2)  // also ride on ungrouped mm2 dispatches (measured: no net gain)
  // binds the prefetch buffers of an ops.metal kernel whose work grid is (gx, gy, 1) and returns
  // the extra z layers to dispatch; takes up to `take` bytes from pf
  uint32_t pf_ride(id<MTLComputeCommandEncoder> e, uint32_t gx, uint32_t gy, uint32_t tpt, size_t take) {
    struct { uint32_t gx, gy, tpt, n; } a{gx, gy, tpt, 0};
    take = std::min(take, pf.bytes);
    uint32_t pz = 0;
    if (take) {
      const size_t tl = size_t(gx) * gy * tpt;
      a.n = uint32_t(take / 16);
      pz = uint32_t((take / 256 + tl - 1) / tl);
      [e setBuffer:pf.b offset:pf.off atIndex:20];
      pf.off += take;
      pf.bytes -= take;
    } else {
      [e setBuffer:pf_sink offset:0 atIndex:20];
    }
    [e setBuffer:pf_sink offset:0 atIndex:21];
    [e setBytes:&a length:sizeof a atIndex:22];
    return pz;
  }
  void pf_set(const Lin& w, size_t skip = 0) {
    const size_t n = (size_t(w.N) * w.K * w.bits / 8) & ~size_t(4095);
    pf = skip < n ? Pf{w.w, w.woff + skip, n - skip} : Pf{};
  }   // rows from which the prefill matmul twin (mmp) beats mm2 row blocks
  static constexpr uint32_t SROWS = 256;  // most rows of one streak chunk (per-row logits)
  bool want_all = false;    // prefill-path forward: logits / argmax for every row, not just the last
  // forward(): rows in (VMAX, MAXM] run on the decode kernels, with per-row arithmetic equal to one-row decode (exact
  // lookup bursts); otherwise more than VMAX rows take the prefill kernels
  bool wide = false;
  bool dec(uint32_t M) const { return M <= VMAX || (wide && M <= MAXM); }
  std::vector<uint32_t> stop_ids;  // draft chains end at these (plus eos); drafts only
  Checkpoint snapshot();                 // recurrent state now (not kept in ckpts)
  void rollback(const Checkpoint& c);
  // Become a copy of `src` at its current position (src.pos <= cap): the attention caches up to src.pos,
  // the recurrent state, history and any synchronized draft context. Both must be built on the same pack.
  void fork_from(const Model& src);
  // start from src's history[0:p], where p is src's newest checkpoint at or below `common` (src keeps
  // running: its cache rows below p are final). Returns p, 0 when src has no such checkpoint.
  size_t fork_prefix(Model& src, size_t common, bool copy_df2 = true);
  size_t fork_draft_checkpoint(size_t common, size_t limit, size_t feed_end) const;
  size_t draft_checkpoint(size_t common, size_t feed_end) const;
  void keep_fork_checkpoint(Model& src);
  size_t ckpt_below(size_t common) const;  // newest checkpoint position <= common, 0 if none    // back to a snapshot taken earlier in this conversation
  bool use_mmp = true, gather_mode = false;  // gather_mode: grouped matmul reads tile rows via tile_rows
  id<MTLComputePipelineState> k_epi3_ga[2][2] = {}, k_grp_ga[2][2] = {};  // [w8 experts][gs64]
  bool has_e8 = false;  // some layer has 8-bit routed experts (W8 grouped pipelines compiled)
  id<MTLBuffer> attn_part, rope_slot[NSLOT], rope_blk_slot[NSLOT], draft_out, mtp_ids[NSLOT], h_last_row, amax_m, draft_m;
  id<MTLBuffer> seed_h_lane[NSLOT];  // joint speculation: each lane's draft seed
  id<MTLComputePipelineState> k_attn_merge, k_attn_prefill, k_attn_rows_pf, k_attn_rows_pf2, k_attn_rows_pf4_tg;
  id<MTLBuffer> tile_exp, ntiles, tile_rows, assign_pos;
  uint32_t maxtiles = 0;
  // MTP head
  bool has_mtp = false;
  // DFlash2 overlay drafter (dflash2_manifest.json + pack-df2-00.bin)
  struct Df2Layer {
    Raw attn_norm, mlp_norm, q_norm, k_norm, attn_conv_base, mlp_conv_base;
    Lin qkv, kv, o, attn_conv_kproj, mlp_gu, mlp_dn, mlp_conv_kproj;
    id<MTLBuffer> k_cache = nil, v_cache = nil;
  };
  bool has_df2 = false, df2_synced = false, df2_has_sel = false;
  bool lane_df2_batch = false, lane_mtp_cold = false;
  uint32_t lane_df2_keep = 0;
  uint32_t df2_nL = 0, df2_nh = 0, df2_nkv = 0, df2_hd = 0, df2_I = 0;
  unsigned df2_width_mode = 0;
  bool df2_sub_merge = false;
  uint32_t df2_block = 8, df2_mask_id = 0, df2_window = 2048, df2_conv_gs = 16;
  uint32_t df2_cap = 2048, df2_ctx_pos = 0;
  uint32_t df2_valid_len = 0;  // contiguous committed rows ending at df2_ctx_pos
  float df2_eps = 1e-6f, df2_rope_theta = 1e7f, df2_softcap = 0.0f;
  std::vector<uint32_t> df2_target_layers;
  std::vector<int> df2_tap_at_layer;  // size nL: tap index to capture at start of layer li (-1 if none)
  std::vector<RowKernel> df2_kernels;
  Lin df2_fc, df2_sel_hproj;
  Raw df2_hidden_norm, df2_norm, df2_sel_pred_cb, df2_sel_succ_cb;
  std::vector<Df2Layer> df2_L;
  std::vector<id<MTLBuffer>> df2_files;
  id<MTLComputePipelineState> k_df2_gpu_accept = nil, k_df2_tap_mean = nil, k_df2_cat_taps = nil, k_df2_embed = nil, k_df2_embed_rms = nil,
      k_df2_project_conv = nil, k_df2_rms = nil, k_df2_conv = nil, k_df2_conv1_rms = nil, k_df2_kv_ctx = nil, k_df2_kv_ctx4 = nil, k_df2_qkv_rope = nil,
      k_df2_attn = nil, k_df2_attn_split = nil, k_df2_attn_reduce = nil, k_df2_topk16_p1 = nil,
      k_df2_topk16_p2 = nil, k_df2_select = nil,
      k_mm_w4g64_epi3 = nil, k_mm_w4g128_epi3 = nil, k_mm_w8g64_epi3 = nil, k_mm_w8g128_epi3 = nil;
  id<MTLBuffer> df2_gpu_acc = nil, df2_taps = nil, df2_taps_frag = nil, df2_ctx_h = nil, df2_frag = nil, df2_kv_ctx = nil,
      df2_ids = nil, df2_h = nil, df2_h_norm = nil, df2_dyn = nil, df2_qkv = nil, df2_Q = nil,
      df2_K_blk = nil, df2_V_blk = nil, df2_o_frag = nil, df2_o_out = nil, df2_gu_frag = nil,
      df2_dn_out = nil, df2_apart = nil, df2_tmp = nil, df2_hsel = nil, df2_pv = nil, df2_pi = nil,
      df2_tv = nil, df2_ti = nil, df2_sel_dbg = nil;
  id<MTLSharedEvent> df2_acc_ev = nil;
  uint64_t df2_acc_val = 0;
  Df2Sched df2_sched;
  void encode_df2_commit(Rec& rc, uint32_t n_commit, uint32_t tap_row0, id<MTLBuffer> gpu_acc = nil);
  struct Df2Lane { Model* model; uint32_t anchor; };
  void encode_df2_draft(Rec& rc, uint32_t anchor_tok, uint32_t gamma, id<MTLBuffer> gpu_acc = nil,
                        uint32_t pos_off = 0, std::span<const Df2Lane> batch = {});
  void df2_commit(uint32_t n_commit, uint32_t tap_row0, double* ms = nullptr);
  // DFlash2 on pool lanes (joint speculation). Called on the driver after a joint verify: its taps hold every lane's
  // rows; the context projections run once over all rows, then each lane's accepted rows go into that lane's own ring.
  void encode_df2_commit_lanes(Rec& rc, const std::vector<Model*>& L, const std::vector<uint32_t>& row0,
                               const std::vector<uint32_t>& n);
  // A lane drafts with DFlash2 while its ring holds every committed position (df2_ctx_pos == pos); the drafts below
  // were made for anchor df2_lane_anchor at position df2_lane_pos (a lane whose drafts don't match drafts again).
  bool df2_lane_ok() const { return has_df2 && df2_synced && df2_ctx_pos == pos; }
  std::vector<uint32_t> df2_lane_d;
  uint32_t df2_lane_pos = 0xFFFFFFFFu, df2_lane_anchor = 0;
  float df2_lane_p[16] = {};  // the drafts' selector probabilities (df2_sched picks the chain length from them)
  void df2_lane_take(uint32_t anchor, uint32_t gamma);  // after a draft: keep its tokens and probabilities
  Layer mtp;
  Lin mtp_mix_dn, mtp_mix_up, mtp_fc_emb, mtp_fc_hid, mtp_head;  // mtp_head: draft-only 4-bit lm_head
  bool has_draft_head = false, has_sub_head = false;
  Raw sub_ids;
  id<MTLComputePipelineState> k_map_ids;
  double t_encode = 0, t_host = 0, t_ngwait = 0;  // t_ngwait: feed() blocked on the background n-gram fetch
  std::chrono::steady_clock::time_point enc_t0;  // cumulative CPU ms: encoding, host-side prep (rope, n-grams)
  Raw mtp_mix_norm, mtp_norm_emb, mtp_norm_hid;
  uint32_t mtp_pos = 0, seed = 0, prev_dn_N = 0;
  uint32_t mtp_lane_origin = 0;  // first target position represented by a newly seeded MTP lane suffix
  uint32_t spec_level = 0;  // joint speculation: log2 of this lane's chain depth
  uint32_t acc_src0 = 0;  // driver lane_h_tgt row of this lane's first pending accept pair
  void keep_mtp_tail(const Model& driver, size_t pending);
  id<MTLBuffer> dump_h = nil, dump_moe = nil;
  // btest: weight bytes the step reads. Dense matmuls are counted on the host; each layer's distinct
  // expert count (the router's nslots) is copied to dump_nslots[layer]
  bool count_bytes = false;
  double dense_bytes = 0;
  std::map<std::string, double> bytes_by_tag;  // btest: dense weight bytes per op tag
  id<MTLBuffer> dump_nslots = nil;
  id<MTLComputePipelineState> k_route16 = nil;
  id<MTLComputePipelineState> k_route1 = nil;  // moe_route at M = 1 (plain decode)
  id<MTLComputePipelineState> k_copy_u32;
  bool skip_attn_extras = true;
  std::vector<uint32_t> pending_toks;
  // sampling (temp <= 0: greedy)
  float temp = 0.0f, top_p = 1.0f, min_p = 0.0f;
  bool tol_off = false;  // this request asked for exact acceptance (request flags & 8): DANKATTN_TOL does not apply
  uint32_t top_k = 20;
  uint64_t sample_seed = 0;
  // joint steps: each row sampled with its own lane's settings and position (forward_lanes fills this
  // while it encodes, and only when some lane samples; layout matches RowSamp in ops.metal)
  struct SampleArgs {
    uint32_t M, N;
    float temp, top_p;
    uint32_t top_k, seed_lo, seed_hi, pos0, mapped, per_row;
    float min_p;
  };
  struct RowSamp { float temp, top_p; uint32_t top_k, seed_lo, seed_hi, pos; float min_p; };
  std::vector<RowSamp> row_samp;
  void prepare_sampling_rows(uint32_t ahead);
  bool lane_rows = false;  // a forward_lanes step is being encoded: sampling comes from row_samp only
  id<MTLComputePipelineState> k_sample;
  bool mtp_synced = false;
  dankattn::qwen_pf::MtpBoundary mtp_boundary;
  static constexpr uint32_t CKPT = 1024;  // checkpoint spacing; older ones thinned to 8192
  size_t ckpt_keep = 8, ckpt_far = 8192, ckpt_pins = 4;
  uint64_t pin_tick = 0;
  std::vector<size_t> branch_pts;  // where recent requests left this conversation's history (pin the checkpoint below)  // checkpoint retention (fewer when several slots share the RAM)
  std::vector<Checkpoint> ckpts;
  std::vector<id<MTLBuffer>> ckpt_pool;
  static constexpr size_t DF2_CKPT_POOL_MAX = 1;
  std::vector<id<MTLBuffer>> df2_ckpt_pool;
  std::vector<id<MTLBuffer>> df2_ckpt_drop;  // excess recycled DF2 blobs awaiting scheduler-thread sync & release
  size_t ckpt_bytes() const;
  size_t df2_ckpt_bytes() const;
  void recycle_ckpt(Checkpoint& c);
  void drain_df2_ckpt_drop();
  void wait_state_copies() { sync_copies(); }
  void save_ckpt();
  bool restore_ckpt(size_t common);  // largest checkpoint <= common; false if none
  uint64_t prefix_fingerprint() const;
  size_t prefix_bytes(uint32_t p) const;
  size_t df2_ring_bytes() const;  // one DFlash2 context ring (K or V) of one drafter layer
  bool read_prefix_header(const std::string& path, uint64_t expected_fp,
                                 std::vector<uint32_t>& out_toks, size_t* out_bytes = nullptr) const;
  // The scheduler waits for shared Metal copies before dispatching file I/O.
  bool save_prefix_synced(const std::string& path, double* ms, size_t* bytes);
  bool load_prefix_synced(const std::string& path, double* ms, bool allow_growth = true);
  bool save_prefix(const std::string& path, double* out_ms = nullptr, size_t* out_bytes = nullptr);
  bool load_prefix(const std::string& path, double* out_ms = nullptr);
  id<MTLResidencySet> kv_rs = nil;
  dankattn::ResidencyKeeper kv_residency;
  dankattn::ResidencyKeeper residency;  // residency refresh (DANKATTN_RESIDENCY_MS)
  dankattn::Mtl4Runtime* mtl4 = nullptr;  // Metal 4 command encoding (DANKATTN_MTL4=1)
  uint32_t cap = 0;        // logical context limit
#ifdef DANKATTN_RETENTION_BENCH
  RetentionState retention;
  id<MTLComputePipelineState> k_attn_prep_dense = nil;
  void prepare_trunk_kv(uint32_t rows, uint32_t reserve = 0);
  bool replace_retained_kv(uint32_t new_kv_cap);
  size_t kv_allocated_bytes() const;
#endif
  uint32_t kv_cap = 0;     // allocated rows and K/V scale stride
  bool lazy_kv = false;
  void ensure_kv_cap(size_t needed_end, size_t live_hint = 0);
#ifdef DANKATTN_RETENTION_BENCH
  void allocate_kv(Layer& l, uint32_t rows, id<MTLResidencySet> rs, size_t live = 0, bool omit_index = false);
#else
  void allocate_kv(Layer& l, uint32_t rows, id<MTLResidencySet> rs, size_t live = 0);
#endif
  void attach_kv(id<MTLResidencySet> rs);
  void detach_kv();
  uint32_t pos = 0;        // tokens already in the cache
  uint32_t conv_par = 0, ple_par = 0;
  std::vector<uint32_t> history;  // all tokens fed so far (for PLE n-grams)
  Lookup lk;                      // context-continuation draft index over history

  // Vision (<pack>/vision, Qwen4 VL). vspans: the image spans of this conversation in kv order. Empty means
  // text only, and every position path is then the plain 1D one (bit-identical to a text-only build). With
  // spans, rope positions follow HF get_rope_index (interleaved MRoPE): image token i of a span starting
  // at text position s sits at (s, s + i / wm, s + i % wm), and text after it continues at s + max(hm, wm).
  struct VisSpan {
    uint32_t kv0 = 0, n = 0, hm = 0, wm = 0;  // first kv index; tokens (= hm * wm, merged grid)
    uint64_t hash = 0;                        // the front end's image fingerprint
    const uint16_t* pix = nullptr;            // bf16 [4 n][768] merge-window patches, request lifetime only
    std::shared_ptr<std::vector<uint16_t>> emb;  // bf16 [n][H] once encoded (request lifetime)
  };
  std::shared_ptr<QVision> vision;  // shared by every Model on the pack
  std::vector<VisSpan> vspans;
  size_t vis_reuse_cap = SIZE_MAX;  // one-shot: generate / resume_to keep at most this many tokens
  double vis_ms = 0;                // tower GPU ms since the last vis_release
  id<MTLBuffer> vis_step = nil, vis_rowmap = nil;  // this forward's image rows (bf16 [MP][H]) and row flags
  uint32_t vis_rows = 0;                           // > 0: the step's embed is followed by embed_vis
  id<MTLComputePipelineState> k_embed_vis = nil;
  void pos3(uint32_t kv, uint32_t p[3]) const;
  // Adopt a request's spans (kv order). Checkpoints past the first span that differs from what this
  // conversation holds are dropped and the next resume keeps at most that many tokens. Returns that point.
  size_t set_vision(std::vector<VisSpan> sp);
  void vis_release();                          // after a request: pixels and embeddings go, positions stay
  void vis_prepare(uint32_t p0, uint32_t M);  // encode (once) and stage the image rows of p0 .. p0+M-1

  // share: another Model on the same pack whose device, pipelines and (read-only) weight buffers
  // this one reuses; it then only owns its own conversation state
  Model(const std::string& pack_dir, uint32_t capacity, const Model* share = nullptr, bool pool_storage = false);
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;
  // Only the main pool slot can own placement heaps. Loaned views keep the
  // original K/V scale stride in this slot, so cap itself never shrinks.
  bool heap_kv = false;
  bool elastic = false;
  void resize_kv(uint32_t new_cap, size_t live_hint = 0);
  uint32_t loan_limit = UINT32_MAX;
  bool cache_fits(size_t end) const { return end <= cap && end <= size_t(loan_limit) + MAXM; }
  struct CacheView {
    id<MTLBuffer> Kc, Vc, rawk, bk;
  };
  std::vector<CacheView> alternate;
  uint32_t alternate_cap = 0;
  bool prepare_loan(const Model& owner, uint32_t width, uint32_t index);
  void swap_cache();
  // Feed M tokens at positions pos..pos+M-1; returns greedy next token per row.
  std::vector<uint32_t> step(const std::vector<uint32_t>& toks, double* gpu_ms = nullptr,
                             std::vector<float>* logits_out = nullptr,
                             std::map<std::string, double>* profile = nullptr);  // per-op GPU ms
  void reset();
  // mode 0: feed and commit; mode 1: verify (commit later with commit(j))
  enum class Output { Tokens, PrefillLast, PrefillState };
  std::vector<uint32_t> forward(const std::vector<uint32_t>& toks, int mode, double* gpu_ms = nullptr,
                                std::vector<float>* logits_out = nullptr,
                                std::map<std::string, double>* profile = nullptr, Output output = Output::Tokens,
                                bool save_h_tgt = true, bool commit_df2 = false);
  void commit(uint32_t j);
  // Lanes: several conversations (Models on the same pack, built with `share`) advance in ONE step.
  // The rows of all lanes are concatenated (at most VMAX in total); every stateless op runs once over
  // all of them, the stateful ops (GatedDeltaNet, attention, PLE conv) once per lane on that lane's own
  // state and position. Called on the driver, whose scratch buffers the step uses; a lane's bits are the
  // same as when it runs alone. mode as forward(); after mode 1 call commit_lane on each lane.
  struct LaneRef {
    Model* m; uint32_t row0, M, p0; int slot;
    // Branch lanes use the driver for positions and their own state below.
    Layer* layers = m->L.data();
    uint32_t cap = m->kv_cap, conv_par = m->conv_par, ple_par = m->ple_par;
  };
  std::vector<LaneRef> jl;  // non-empty while a joint step is being encoded
  std::vector<std::vector<uint32_t>> forward_lanes(const std::vector<Model*>& lanes,
                                                   const std::vector<std::vector<uint32_t>>& toks, int mode,
                                                   std::vector<std::vector<float>>* logits_out = nullptr,
                                                   double* gpu_ms = nullptr,
                                                   std::map<std::string, double>* profile = nullptr);
  // One token per distinct branch. Full FP32 rows (stride lm_head.N) live until the next forward.
  // No GPU token selection, MTP staging or DFlash2 taps.
  const float* forward_branches(const std::vector<BranchSlot*>& lanes, const std::vector<uint32_t>& tokens);
  void commit_lane(Model& drv, uint32_t row0, uint32_t j);  // this lane's first j rows of the joint verify
  void encode_commit_lane(Rec& rc, Model& drv, uint32_t row0, uint32_t j);
  // Joint speculation. Every lane runs its own strict MTP chain (K = 1 << level, never > MAXD); the lanes'
  // draft calls share one command buffer, the verify is one joint step, the commit is per lane. `drv` is the
  // driver: the stateful kernels read each lane's own state, the driver's scratch holds the joint rows.
  // out[k] = lane k's tokens, bit-identical to generate_spec(prompts[k]) on that lane alone.
  std::vector<std::vector<uint32_t>> generate_spec_lanes(Model& drv, const std::vector<Model*>& lanes,
                                                        const std::vector<std::vector<uint32_t>>& prompts,
                                                        uint32_t n, SpecStats* st = nullptr);
  void spec_lanes_round(Model& drv, const std::vector<Model*>& lanes, std::vector<uint32_t>& x,
                        std::vector<std::vector<uint32_t>>& acc, std::vector<std::vector<uint32_t>>& out,
                        std::vector<bool>& live, uint32_t n, SpecStats* st,
                        const std::function<uint32_t(uint32_t, const std::vector<uint32_t>&)>* cut = nullptr);
  // cut (pool serving): given lane k and the tokens this round would emit, how many to keep (>= 1); the
  // round then accepts only those, exactly as plain decoding would stop there (stop token, thinking
  // budget, max_tokens)
  // Lanes through the MTP head in one pass (joint speculation's drafts); see step.inc
  std::vector<uint32_t> mtp_lanes(const std::vector<Model*>& lanes, const std::vector<std::vector<uint32_t>>& toks,
                                  const std::vector<std::pair<id<MTLBuffer>, uint32_t>>& src,
                                  const std::vector<id<MTLBuffer>>& seed, double* gpu_ms = nullptr);
  void encode_ple_lanes(Rec& rc, Layer& l, size_t li, int mode);
  void encode_gdn_lanes(Rec& rc, Layer& l, size_t li, int mode);
  void encode_attn_lanes(Rec& rc, Layer& l, size_t li);
  // Lane-batched stateful ops (DANKATTN_LANE_BATCH, default on): one dispatch per layer for every lane of a
  // joint step; each lane's state is found through a table of buffer addresses, each row's lane in rowlane
  bool lane_batch = true;
  id<MTLComputePipelineState> k_qsa_scores_l = nil, k_qsa_l = nil;
  id<MTLComputePipelineState> k_gdn_lanes, k_attn_prep_l, k_attn_blocks_l, k_attn_rows_l, k_attn_merge_l;
  id<MTLBuffer> lane_attn_tab, lane_gdn_tab, rowlane, rope_lanes, rope_blk_lanes;
  void lanes_tables();  // rowlane and the step's rope tables, from jl
  void encode_gdn_lanes_b(Rec& rc, Layer& l, size_t li, int mode);
  void encode_attn_lanes_b(Rec& rc, Layer& l, size_t li);
  std::vector<uint32_t> mtp_forward(const std::vector<uint32_t>& toks, id<MTLBuffer> src, uint32_t src0,
                                    double* gpu_ms = nullptr, bool cache_only = false,
                                    dankattn::qwen_pf::MtpMatmul replay = {});
  uint32_t last_feed_row = 0;  // final logits row before any native MTP pass
  // A nonzero remaining count promises more prompt rows before any sampling.
  // The caller must discard an incomplete DF2 ring on cancellation. Supply
  // mtp_next at a serving cut independently of the optional PLE lookahead.
  uint32_t feed(const std::vector<uint32_t>& toks, bool with_mtp, SpecStats* st = nullptr, size_t remaining = 0,
                PleSlice* ple = nullptr, std::span<const uint32_t> next = {}, uint32_t mtp_next = UINT32_MAX);
  ExactHook* exact_hook = nullptr;  // see ExactHook; generate() then needs DFlash2 speculation
  // Optional cooperative yield hooks called between generate() rounds when the GPU is idle,
  // allowing Server::run_pool() to admit and step concurrent pool lanes without waiting for slot 0.
  std::function<bool()> has_yield_work = nullptr;
  std::function<void()> on_round_yield = nullptr;
  // Set by on_round_yield (the pool hands this request to a lane): generate() returns at this round boundary,
  // with everything but the last emitted token committed (pos == history.size()), as at a stop token.
  bool handoff_now = false;
  // Where a reply ends, for cutting a speculation round's acceptance there (serve sets them per request): the accepted
  // token that ends the reply (a request stop, the last token max_new allows, the one that spends the thinking budget)
  // becomes the round's final, unfed token, so the slot ends a reply holding the emitted tokens minus the last, as a lane
  // does. Without the cut a round could commit the rows of accepted drafts past the end, which the conversation never had.
  uint32_t think_end_id = 0xFFFFFFFFu;
  std::function<uint32_t()> think_left;  // thinking tokens until the budget is spent; UINT32_MAX (or unset): none
  // accepted drafts c[0..a) of a round, n tokens emitted before it: how many of them to accept
  uint32_t cut_accept(const uint32_t* c, uint32_t a, uint32_t n, uint32_t max_new) const {
    const uint32_t tl0 = think_left ? think_left() : 0xFFFFFFFFu;
    return cut_drafts(c, a, max_new - n, eos, stop_ids, tl0, think_end_id);
  }
  struct Df2AccArgs {
    uint32_t E, B, df2_ctx_pos, df2_mask_id, left, think_left, think_end, eos, nstop, stops[8];
  };
  static uint32_t cut_drafts(const uint32_t* c, uint32_t a, uint32_t left, uint32_t eos,
                             std::span<const uint32_t> stop_ids, uint32_t tl0, uint32_t think_end_id) {
    bool on = tl0 != 0xFFFFFFFFu;
    uint32_t tl = tl0;
    for (uint32_t k = 0; k < a; k++) {
      const uint32_t t = c[k];
      if (k + 1 >= left || t == eos || std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end()) return k;
      if (on) {
        if (t == think_end_id) on = false;
        else if (tl == 0 || --tl == 0) return k;
      }
    }
    return a;
  }
  uint32_t plain_decode(uint32_t x, uint32_t count, const std::function<bool(uint32_t)>& cb, SpecStats* st);
  uint32_t generate(const std::vector<uint32_t>& prompt, uint32_t max_new, bool spec,
                    const std::function<bool(uint32_t)>& cb, SpecStats* st = nullptr, bool refill_df2 = false);
  std::vector<uint32_t> generate_spec(const std::vector<uint32_t>& prompt, uint32_t n, SpecStats* st = nullptr);

 private:
  template<class Lane, class TokenRow>
  std::vector<std::vector<uint32_t>> forward_lanes_impl(const std::vector<Lane*>& lanes,
      const std::vector<TokenRow>& toks, int mode, std::vector<std::vector<float>>* logits_out,
      double* gpu_ms, std::map<std::string, double>* profile);
  std::vector<id<MTLCounterSampleBuffer>> prof_pool;  // per-op timestamps, PROF_OPS ops per buffer
  void mm(Rec& rc, const char* tag, const Lin& w, id<MTLBuffer> X, id<MTLBuffer> Y, uint32_t M,
          uint32_t slots_max = 0, uint32_t xstride = 0, uint32_t ystride = 0,
          id<MTLComputePipelineState> pipe = nil, uint32_t ldx = 0, float xdiv = 1.0f, bool barrier = true,
          int epi = 0, id<MTLBuffer> e0 = nil, id<MTLBuffer> e1 = nil, id<MTLBuffer> e2 = nil, uint32_t epiR = 0,
          bool input_q8 = false);
  void set_rope(uint32_t p0, uint32_t M, int slot = 0);
  void encode_commit(Rec& rc, uint32_t j, id<MTLBuffer> gpu_acc = nil);
  // Encode before the first write to recurrent state (S, conv / PLE history, h_last_row) in a step: orders it after
  // any checkpoint / snapshot copy still reading that state on the GPU (Mtl4Runtime::fence_copies)
  void state_fence(Rec& rc);
  void reset_synced();
  id<MTLCommandBuffer> legacy_copy_cb = nil;
  void sync_copies() {
    if (mtl4 && mtl4->enabled) mtl4->wait_copies();
    if (legacy_copy_cb) { [legacy_copy_cb waitUntilCompleted]; legacy_copy_cb = nil; }
  }  // CPU: those copies have finished
  // checkpoint blob copies: q4 (ordered by state_fence) with MTL4, else the legacy queue as before
  void state_copy(const std::vector<dankattn::BlitCopy>& cps, bool wait);
  void start_plain_rows(const uint32_t* toks, uint32_t M);
  void finish_plain_rows();
  void encode_embed(Rec& rc, uint32_t M);
  uint32_t encode_trunk(Rec& rc, uint32_t M, int mode, uint32_t p0, Output output = Output::Tokens,
                        uint32_t first_layer = 0, bool save_h_tgt = true);
  void encode_mtp(Rec& rc, uint32_t M, const uint32_t* host_toks, id<MTLBuffer> src, uint32_t src0, int slot,
                  int out_slot, uint32_t sample_base = 0, bool cache_only = false,
                  dankattn::qwen_pf::MtpMatmul replay = {});
  void copy(Rec& rc, id<MTLBuffer> src, uint32_t src0, id<MTLBuffer> dst, uint32_t dst0, uint32_t rows, uint32_t n,
            bool barrier = true);
  void copy_enc(id<MTLComputeCommandEncoder> e, id<MTLBuffer> src, uint32_t src0, id<MTLBuffer> dst,
                       uint32_t dst0, uint32_t rows, uint32_t n);
  void encode_layer(Rec& rc, Layer& l, uint32_t M, uint32_t p0, int mode, uint32_t& pending, bool kv_only = false);
  void encode_head(Rec& rc, const Lin& dn, const Lin& up, const Raw& norm, uint32_t M, uint32_t pending, uint32_t p0,
                   const Lin* head = nullptr);
  void begin(Rec& rc, std::map<std::string, double>* profile);
  double finish(Rec& rc, std::map<std::string, double>* profile);
  void copy_mtp_to_seed(uint32_t row = 0);
  bool encode_hc_pre(Rec& rc, const Raw& norm, uint32_t M, uint32_t inject, id<MTLBuffer> o, size_t pf_bytes = 0,
                     const Lin* down = nullptr);
  void hc_block(Rec& rc, const Lin& dn, const Lin& up, const Raw& norm, uint32_t M, uint32_t inject, id<MTLBuffer> o);
};

}  // namespace qwen
