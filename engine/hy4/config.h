// Single source of truth for all DankAttn (Hy4) runtime HY4_* environment knobs and defaults.
// Shared knobs inherit from dankattn::CommonConfig (accepting both DANKATTN_* and HY4_*).
#pragma once
#include "../core/config.h"

namespace hy4 {

using dankattn::env_b;
using dankattn::env_f;
using dankattn::env_i;
using dankattn::env_i64;
using dankattn::env_s;
using dankattn::env_set;
using dankattn::env_u;

struct Config : dankattn::CommonConfig {
  Config()
      : dankattn::CommonConfig(dankattn::CommonConfig::load("HY4_", dankattn::CommonDefaults{
            .side_lanes = 3,
            .side_cap = 32768,
            .pf_dec_chunk = 256,
            .kv8 = true,
            .spec_constrained = true,
            .min_p = 0.02f,
            .tol = 0.0f,
            .residency_ms = 1000,
            .pcache_dir = "",
            .pcache_gb = 40.0,
            .pcache_free_gb = 15.0,
        })) {}

  bool ssd_pcache_verify = env_b("HY4_SSD_PCACHE_VERIFY", false);
  bool ssd_pcache = env_b("HY4_SSD_PCACHE", false);
  std::string ssd_pcache_dir = env_s("HY4_SSD_PCACHE_DIR");

  // Prefill & KV layout
  uint32_t mp = env_u("HY4_MP", 1024);
  // An explicit ceiling selects fixed-size mixed slices unless adaptive sizing is enabled.
  bool pf_dec_explicit = dankattn::env_raw_alias("DANKATTN_PF_DEC_CHUNK", "HY4_PF_DEC_CHUNK") != nullptr;
  bool pf_dec_adaptive = env_b("HY4_PF_DEC_ADAPTIVE", false);
  uint32_t pf_dec_min = uint32_t(std::max(0, env_i("HY4_PF_DEC_MIN", 256)));
  bool kv4 = env_b("HY4_KV4", false);  // TurboQuant 4-bit (Hadamard H_32 + Lloyd-Max Gaussian, 336 B/row)
  uint32_t kv_mode() const { return kv4 ? 2u : (kv8 ? 1u : 0u); }
  bool paged_kv = env_b("HY4_PAGED_KV", false);  // shared 128-token paged KV pool + radix prefix tree across slots
  bool kv_pager = env_b("HY4_KV_PAGER", false);  // indexer-driven on-demand KV residency (wired bk + hot lat pool <-> NVMe)
  bool kv_bounded = env_b("HY4_KV_BOUNDED", false);
  bool kv_fork = env_b("HY4_KV_FORK", false);
  bool kv_checkpoint = env_b("HY4_KV_CHECKPOINT", false);
  bool kv_binding = env_b("HY4_KV_BINDING", false);
  uint32_t bk_slab = env_u("HY4_BK_SLAB", 0);  // tokens per physical index-key allocation
  bool kv_draft = env_b("HY4_KV_DRAFT", false);
  bool kv_resident = env_b("HY4_KV_RESIDENT", false);
  uint32_t kv_hot_mb = env_u("HY4_KV_HOT_MB", 512);  // target for the per-layer LRU pools (MB, all sparse layers); a floor applies
  uint32_t kv_batch_io = env_u("HY4_KV_BATCH_IO", 0);
  uint32_t kv_ahead_mb = env_u("HY4_KV_AHEAD_MB", 0);
  uint32_t kv_page = env_u("HY4_KV_PAGE", 16);       // pager page in tokens (power of two, 8..128); smaller = less read per miss
  uint32_t kv_pool_pages = env_u("HY4_KV_POOL_PAGES", 0);  // TESTING: force pool pages per layer, floor ignored (0 = auto)
  uint32_t kv_pool_cap = env_u("HY4_KV_POOL_CAP", 0);  // total logical pooled tokens for bk/radix (0 = slot 0 cap)
  std::string kv_pager_dir = env_s("HY4_KV_PAGER_DIR");  // cold NVMe backing directory (empty = TMPDIR)
  bool dense_attn = env_set("HY4_DENSE");
  uint32_t gch = env_u("HY4_GCH", 4);
  uint32_t commit_layers = env_u("HY4_COMMIT_LAYERS", 6);
  // bit-identical decode speedups (2026-11-28, gate: calib2048 byte-identical): mm2 zero-fills operand rows past M /
  // not routed instead of loading them; route's top-k as a merge tree with a one-simdgroup tail. 0 = previous path.
  bool xmask = env_b("HY4_XMASK", true);
  uint32_t route_merge = env_u("HY4_ROUTE_MERGE", 0);
  bool route2 = env_b("HY4_ROUTE2", true);

  // Attention splits, concurrency & matmul split overrides
  uint32_t as_swa = env_u("HY4_AS_SWA", 2);
  uint32_t as_dsa = env_u("HY4_AS_DSA", 8);
  uint32_t hc_post = env_u("HY4_HC_POST", 0);
  uint32_t index_flags = env_u("HY4_INDEX", 0);
  uint32_t index_tg = env_u("HY4_INDEX_TG", 256);
  uint32_t as_draft = env_u("HY4_AS_DRAFT", 8);
  uint32_t swa_tile_max = env_u("HY4_TILE_SWA", 0);
  uint32_t dsa_tile_max = env_u("HY4_TILE_DSA", 0);
  uint32_t tile_ntg = env_u("HY4_TILE_NTG", 256);
  bool attn_profile = env_b("HY4_ATTN_PROFILE", false);
  uint32_t tile_adapt = env_u("HY4_TILE_ADAPT", 0);
  uint32_t pf_attn_swa = env_u("HY4_PF_ATTN_SWA",0);
  uint32_t pf_attn_dsa = env_u("HY4_PF_ATTN_DSA",0);
  bool fuse_gate = env_b("HY4_FUSE_GATE", true);
  bool mm1_draft = env_b("HY4_MM1_DRAFT", true);
  bool mm1 = env_b("HY4_MM1", false);
  bool conc = env_b("HY4_CONC", true);
  std::string splits = env_s("HY4_SPLITS");
  int split_tab = env_i("HY4_SPLIT_TAB", -1);  // -1 = auto (on for Ultra/Max, off for Base/Pro); 0/1 overrides
  bool split_dump = env_set("HY4_SPLIT_DUMP");

  // DFly2 drafter & speculation
  bool no_dfly = env_set("HY4_NO_DFLY");
  std::string dfly21_dir = env_s("HY4_DFLY21_DIR");
  uint32_t target_pick = env_u("HY4_TARGET_PICK", 0);
  uint32_t dfly_dense = env_u("HY4_DFLY_DENSE", 0);
  uint32_t dfly_fuse = env_u("HY4_DFLY_FUSE", 0);
  uint32_t dfly_split = env_u("HY4_DFLY_SPLIT", 0);
  uint32_t dfly_pick = env_u("HY4_DFLY_PICK", 0);
  bool dfly_conf = env_b("HY4_DFLY_CONF", false);
  uint32_t dfly_adaptive_min = env_u("HY4_DFLY_ADAPTIVE_MIN", 0);  // single-request draft floor, 0 disables
  bool dfly_trim_tail = env_b("HY4_DFLY_TRIM_TAIL", false);  // skip sparsely occupied joint correction steps
  int dfly_unwired = env_i("HY4_DFLY_UNWIRED", -1);  // -1 = auto (on for MoE drafters on Metal 3, off on Metal 4), 0/1 overrides
  uint32_t dblock = env_u("HY4_DBLOCK", 0);  // 0 = max(manifest.block, 8) (or manifest.block for AC)
  uint32_t proposal_full = env_u("HY4_PROPOSAL_FULL", 0);
  float proposal_temp_scale = float(env_f("HY4_PROPOSAL_TEMP_SCALE", 1.0));
  float confidence_power = float(env_f("HY4_CONFIDENCE_POWER", 1.0));
  float draft_cut = float(env_f("HY4_DRAFT_CUT", 0.2));
  bool draft_adapt = env_b("HY4_DRAFT_ADAPT", true);   // fan-out-aware expected-tok/ms draft length selector
  double draft_pscale = env_f("HY4_DRAFT_PSCALE", 1.0);
  bool dhead_w8 = env_i("HY4_DHEAD", 4) == 8;
  // Target-only verification when the pack has no compatible draft head.
  bool lookup_only = env_b("HY4_LOOKUP_ONLY", false);
  uint32_t lookup_min = env_u("HY4_LOOKUP_MIN", 4);
  bool kv_admit = env_b("HY4_KV_ADMIT", false);
  uint32_t checkpoints = env_u("HY4_CHECKPOINTS", 8);
  uint32_t dec_quanta = env_u("HY4_DECODE_QUANTA", 1);
  uint32_t idle_pf = env_u("HY4_IDLE_PREFILL", 0);   // reingest emitted text in idle chunks
  uint32_t idle_grace = env_u("HY4_IDLE_GRACE", 48);
  bool write_reg = env_b("HY4_WRITE_REG", false);  // fixed-width latent projection and KV packing
  uint32_t pf_ramp = env_u("HY4_PF_RAMP", 0);  // bound initial wait on another user's large prompt
  uint32_t pf_short = env_u("HY4_PF_SHORT", 0);
  uint32_t slot_cache = env_u("HY4_SLOT_CACHE", 0);
  bool final_anchor = env_b("HY4_FINAL_ANCHOR", false);
  bool prompt_row = env_b("HY4_PROMPT_ROW", false);
  bool canonical = env_b("HY4_CANONICAL", false);
  // The new opt-in selects resident image staging unless explicitly disabled.
  // Preserve the old experiment's requirement to enable M4 separately.
  bool vision_dfly = env_b("HY4_VISION_DFLY", env_b("HY4_VISION_DRAFT", false));
  bool vision_m4 = env_b("HY4_VISION_M4", env_b("HY4_VISION_DFLY", false));
  bool stage_vision_m4(bool m4, bool resident_index) const {
    return m4 && vision_m4 && resident_index;
  }
  bool allow_dfly21(bool image, bool m4, bool resident_index) const {
    if (!image) return true;
    return vision_dfly && tol == 0 && (!m4 || stage_vision_m4(m4, resident_index));
  }
  bool vision_cache = env_b("HY4_VISION_CACHE", false);
  bool pf_suffix = env_b("HY4_PF_SUFFIX", false);
  bool pf_tail = env_b("HY4_PF_TAIL", false);
  bool fresh_prompts = env_b("HY4_FRESH_PROMPTS", false);  // validation: no in-memory reuse
  uint32_t pf_branch = env_u("HY4_PF_BRANCH", 0);  // queued text branches, final scalar tails
  bool branch_ckpt = env_b("HY4_BRANCH_CKPT", false);
  bool fork_prefix = env_b("HY4_FORK_PREFIX", false);
  bool lookup = env_b("HY4_LOOKUP", true);
  // sam_lookup inherited from CommonConfig (DANKATTN_SAM / HY4_SAM)
  double lk_pmin = env_f("HY4_LK_PMIN", 0.1);
  uint32_t lk_skip = env_u("HY4_LK_SKIP", 8);
  double lk_skip_rate = env_f("HY4_LK_SKIP_RATE", 0.8);
  uint32_t lk_emax = env_u("HY4_LK_EMAX", 15);

  // Multi-lane serving & joint speculation (side_lanes, side_cap from CommonConfig)
  bool retain_branch = env_b("HY4_RETAIN_BRANCH", false);
  uint32_t retain_prompts = env_u("HY4_RETAIN_PROMPTS",0);
  uint32_t idle_slots = env_u("HY4_IDLE_SLOTS", 0);
  uint32_t exact_rows = env_u("HY4_EXACT_ROWS", 0);  // bit 0: masks, bit 1: plain logprobs
  bool batch_sample = env_b("HY4_BATCH_SAMPLE", false) && env_b("DANKATTN_GPU_SAMPLE", true);
  bool js = env_b("HY4_JS", true);
  bool joint_exact = env_b("HY4_JOINT_EXACT", false);
  uint32_t joint_masks = env_u("HY4_JOINT_MASKS", 0);
  uint32_t joint_rank = env_u("HY4_JOINT_RANK", 0);
  float joint_min = float(env_f("HY4_JOINT_MIN", 0.0));
  uint32_t js_rows = env_u("HY4_JS_ROWS", 16);
  uint32_t js_lanes = env_u("HY4_JS_LANES", 16);

  // Engram I/O & residency (min_p, tol, residency_ms, pcache_* from CommonConfig)
  uint32_t eng_io = env_u("HY4_ENG_IO", 0);
  bool eng_warm = env_b("HY4_ENG_WARM", true) && !(eng_io & 1);
  bool eng_stage = env_b("HY4_ENG_STAGE", false);
  bool eng_consume = env_b("HY4_ENG_CONSUME", false) || eng_stage;
  bool eng_sync = env_set("HY4_ENG_SYNC");
  bool eng_rdahead = env_set("HY4_ENG_RDAHEAD");
  bool eng_pf_nocache = env_b("HY4_ENG_PF_NOCACHE", true);
  bool eng_dedup = env_b("HY4_ENG_DEDUP", true);
  uint32_t eng_cache_mb = env_u("HY4_ENG_CACHE_MB", 128);
  uint32_t io_threads = env_u("HY4_IO_THREADS", 96);
  uint32_t io_pool = env_u("HY4_IO_POOL", 128);
  bool time_rows = env_set("HY4_TIME_ROWS");
};

inline const Config& cfg() {
  static const Config c;
  return c;
}

}  // namespace hy4
