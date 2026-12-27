#include "config.h"
#include "lora.h"
#include <optional>
#include <span>
#include <cmath>

namespace nemochonk {
// Tekken delimiters take effect after their own target row.
static bool think_after(bool in_think, uint32_t token) {
  return token == 34 ? true : token == 35 ? false : in_think;
}

static bool think_prefix(std::span<const uint32_t> ids) {
  bool in_think = false;
  for (auto token : ids) in_think = think_after(in_think, token);
  return in_think;
}

static size_t think_chunk(std::span<const uint32_t> ids) {
  for (size_t i = 0; i < ids.size(); ++i)
    if (ids[i] == 34 || ids[i] == 35) return i + 1;
  return ids.size();
}

static size_t paged_checkpoint_slots(bool resume, int requested, uint64_t available, size_t bytes) {
  if (!resume || requested == 0 || available < bytes) return 0;
  // Spend up to one fifth of free memory, retaining one slot when it fits.
  const size_t target = std::clamp(requested, 4, 64);
  return std::min(target, std::max<size_t>(1, available / 5 / bytes));
}

enum class MmpgMode { Base, Deep, Innov };

static MmpgMode mmpg_mode(const char* innov, const char* deep) {
  const bool use_innov = innov && std::string_view(innov) == "1";
  if (deep ? std::atoi(deep) != 0 : !use_innov) return MmpgMode::Deep;
  return use_innov ? MmpgMode::Innov : MmpgMode::Base;
}

static bool q4a_metadata_fits(float minimum, float step) {
  auto fits = [](float x) { return std::isfinite(x) && std::abs(x) <= 65504.0f; };
  // Halfway to the smallest FP16 subnormal rounds to zero (ties to even).
  return fits(minimum) && fits(step) && (step == 0 || step > 0x1p-25f);
}

struct GdpWavePlan {
  uint32_t rows, sgs;
  uint32_t groups() const { return DV / (rows * sgs); }
  uint32_t threads() const { return 32 * sgs; }
};

static std::optional<GdpWavePlan> gdp_wave_plan(const char* rows_env, const char* sgs_env) {
  auto parse = [](const char* value, uint32_t fallback) {
    if (!value) return fallback;
    const char* end = value + std::string_view(value).size();
    uint32_t n = 0;
    auto result = std::from_chars(value, end, n);
    return result.ec == std::errc{} && result.ptr == end ? n : 0u;
  };
  const uint32_t rows = parse(rows_env, 1), sgs = parse(sgs_env, 4);
  // Bound both factors before multiplication or division. Metal caps groups at 1024 threads.
  if ((rows != 1 && rows != 2 && rows != 4) || !sgs || sgs > 1024 / 32 ||
      DV % (rows * sgs) != 0) return std::nullopt;
  return GdpWavePlan{rows, sgs};
}
} // namespace nemochonk

#ifndef NC_GDP_PLAN_TEST
#include "mx_pf_i8.h"
#define DANKATTN_MTL4_IMPL
#include "nemochonk.h"
#include "checkpoint_pages.h"
#include "checkpoint_store.h"
#include "admission.h"
#include "pack_format.h"
#include "kernel_args.h"
#include "dsa_args.h"
#include "vision.h"
#include "../core/config.h"
#include "../core/runtime.h"
#include "../mm_args.h"
#include <bit>
#include <cerrno>
#include <cstddef>
#include <unordered_map>

namespace nemochonk {
using std::string;
using Buffer = id<MTLBuffer>;
using Encoder = id<MTLComputeCommandEncoder>;
using Pipeline = id<MTLComputePipelineState>;
using dankattn::Raw;
static constexpr MTLSize grid(size_t x, size_t y=1, size_t z=1) { return {x,y,z}; }
static_assert(NC_ASPLIT == ASPLIT && NC_TOPK == INDEX_TOPK);

struct Weight {
  Raw data, scales, aux;
  uint32_t bits, n, k, experts;
  bool mx_matrix = false;
  Buffer pf_codes = nil, pf_scales = nil;
};
struct KV {
  Buffer k, v, sk, sv, index, scale;
};
struct Slot {
  Buffer state, conv;
  std::vector<KV> trunk;
  KV draft;
  Tokens image_positions;
  std::vector<float> embeddings;
};
struct Model::Impl {
  Model& m;
  Slot slot;
  struct Prompt {
    Tokens ids;
    std::vector<unsigned char> data;
    uint32_t pending = 0, mtp_pos = 0, adapter = 0;
    bool speculative = false;
  };
  uint32_t last_logit_row = 0;
  std::vector<Prompt> prompts; // Increasing boundary positions, then empty slots.
  void copy_prompt(Prompt& prompt, bool restore, bool with_logits);
  uint32_t layers = 0, M = 0, saved_pos = 0, saved_mtp = 0;
  // Each GDP bank holds ng layers. Every dispatch overwrites its
  // entire destination, so only the initial bank needs clearing.
  uint32_t banks = 2, prefixes = 0;
  uint32_t ng = 0, read_base = 0, write_base = 0, saved_base = 0;
  struct Lane {
    uint32_t cap = 0;
    uint32_t kv_base = 0;
    uint32_t gdp_base = 0;
    uint32_t gdp_banks = 2;
    uint32_t pos = 0;
    uint32_t mtp_pos = 0;
    uint32_t read_base = 0;
    uint32_t write_base = 0;
    uint32_t pending_count = 0;
    std::vector<float> pending_hidden; // committed target rows awaiting shifted labels
    std::vector<Prompt> prompts;
    std::vector<uint32_t> pages; // pinned physical page IDs for logical pages [0..pages.size()-1]
    uint64_t last_used = 0;
    uint64_t base_ckpt_id = 0;
    uint64_t pinned_ckpt_id = 0;
    uint32_t lora_id = 0, prompt_end = UINT32_MAX;
  };
  std::vector<Lane> lanes;
  uint32_t prompt_adapter(uint32_t lane) const {
    return m.prompt_adapter(lanes.empty() ? default_lora_slot : lanes[lane].lora_id);
  }
  uint32_t prefix_bank(const Lane& l, uint32_t offset) const {
    return l.gdp_base + ((l.read_base - l.gdp_base) / ng + offset) % l.gdp_banks * ng;
  }
  Buffer page_table = nil; // uint32_t[MAXM * NC_MAX_PAGES]
  bool paged_mode = false;
  uint32_t total_pages = 0;
  struct PhysPage {
    uint32_t pin = 0;
    uint64_t gen = 1;
    uint64_t last_used = 0;
  };
  std::vector<PhysPage> phys_pages;
  std::vector<uint32_t> free_pages;
  uint64_t page_clock = 0;
  struct RadixCkpt : Prompt {
    std::vector<uint32_t> pages;
    std::vector<uint64_t> page_gens;
    uint64_t last_used = 0;
    uint64_t ckpt_id = 0;
    uint64_t parent_ckpt_id = 0;
    uint32_t active_refs = 0;
    uint32_t branch_count = 0;
    bool shared_parent = false;
    bool has_logits = true;
    double gd_base = 0;  // eviction inflation when last saved or resumed
    uint32_t gd_hits = 1; // saves and resumes since this slot was filled
    bool valid_draft() const {
      return pending && pending <= MAXM && size_t(mtp_pos) + pending == ids.size();
    }
    uint32_t writable_from(bool draft) const {
      // An AR reader never writes the shifted draft labels.
      return draft && speculative ? mtp_pos : uint32_t(ids.size());
    }
  };
  std::vector<RadixCkpt> ckpts;
  nemochonk::kvstore::CheckpointStore kv_store;
  nemochonk::kvstore::KvBuffers kv_buffers_view(bool draft = true) {
    nemochonk::kvstore::KvBuffers b{};
    // AR captures own only the trunk. Other lanes can still write shifted
    // draft labels on a borrowed page, and those bytes have no AR meaning.
    b.has_mtp = m.has_mtp && draft;
    for (uint32_t l = 0; l < N_DSA && l < slot.trunk.size(); ++l) {
      auto& tk = slot.trunk[l];
      b.trunk[l] = {tk.k.contents, tk.v.contents, tk.sk.contents, tk.sv.contents, tk.index.contents, tk.scale.contents};
    }
    if (b.has_mtp) {
      auto& dk = slot.draft;
      b.draft = {dk.k.contents, dk.v.contents, nullptr, nullptr, dk.index.contents, dk.scale.contents};
    }
    return b;
  }
  // copy_prompt packs only the live state, optional pending draft input and
  // optional final logits. Never persist or restore unused slot capacity.
  template<class Ckpt>
  size_t snapshot_bytes(const Ckpt& c) const {
    return (slot.state.length + slot.conv.length) / total_gdp_banks +
           (c.speculative && m.has_mtp ? c.pending * D * sizeof(float) : 0) +
           (c.has_logits ? VOCAB * sizeof(float) : 0);
  }
  RadixCkpt* restore_disk_ckpt(const nemochonk::kvstore::DiskCkptMeta& meta) {
    if (!paged_mode || !kv_store.enabled || meta.adapter != prompt_adapter(active_lane)) return nullptr;
    const uint32_t n = uint32_t(meta.ids.size());
    const uint32_t need_pages = (n + NC_PAGE_SIZE - 1u) / NC_PAGE_SIZE;
    if (need_pages > avail_pages()) return nullptr;
    // Find an unpinned RadixCkpt slot first (never evict active_refs).
    RadixCkpt* dst = nullptr;
    for (auto& c : ckpts) {
      if (!ckpt_valid(c) && !c.active_refs) { dst = &c; break; }
    }
    if (!dst) {
      for (auto& c : ckpts) {
        if (c.active_refs) continue;
        if (!dst || c.last_used < dst->last_used) dst = &c;
      }
    }
    if (!dst || snapshot_bytes(meta) > dst->data.size()) return nullptr;
    std::vector<uint32_t> pids;
    pids.reserve(need_pages);
    auto rollback = [&]() {
      for (uint32_t pid : pids) {
        if (phys_pages[pid].pin > 0) phys_pages[pid].pin--;
        phys_pages[pid].last_used = ++page_clock;
      }
    };
    for (uint32_t i = 0; i < need_pages; ++i) {
      uint32_t pid = alloc_page();
      if (pid == UINT32_MAX) { rollback(); return nullptr; }
      phys_pages[pid].pin++;
      phys_pages[pid].last_used = ++page_clock;
      pids.push_back(pid);
    }
    m.gpu.wait_copies();
    std::vector<uint8_t> gdp_bytes;
    if (!kv_store.load_checkpoint(meta, pids.data(), need_pages, kv_buffers_view(meta.has_mtp),
                                  gdp_bytes, snapshot_bytes(meta))) {
      rollback();
      return nullptr;
    }
    // Populate RadixCkpt and release temporary I/O pins (mount_checkpoint_pages will pin on mount).
    dst->ckpt_id = ++next_ckpt_id;
    dst->parent_ckpt_id = 0;
    dst->adapter = meta.adapter;
    dst->pending = meta.pending ? meta.pending : 1u;
    dst->mtp_pos = meta.mtp_pos;
    dst->speculative = meta.speculative;
    dst->has_logits = meta.has_logits;
    dst->last_used = ++m.clock_tick;
    dst->gd_base = gd_inflation;
    dst->gd_hits = 1;
    dst->shared_parent = false;
    dst->pages = pids;
    dst->page_gens.resize(need_pages);
    for (uint32_t i = 0; i < need_pages; ++i) {
      dst->page_gens[i] = phys_pages[pids[i]].gen;
      if (phys_pages[pids[i]].pin > 0) phys_pages[pids[i]].pin--;
      phys_pages[pids[i]].last_used = ++page_clock;
    }
    kv_store.remember_restored(meta, dst->pages, dst->page_gens);
    std::memcpy(dst->data.data(), gdp_bytes.data(), gdp_bytes.size());
    dst->ids = meta.ids;
    return dst;
  }
  const bool trace_cache = dankattn::env_i_alias("DANKATTN_NC_CACHE_STATS", nullptr, 0) == 1;
  struct CacheStats {
    uint64_t exact = 0, partial = 0, miss = 0, no_logits = 0, stale = 0,
             draft = 0, mount_failed = 0, replaced = 0, invalidated = 0,
             pinned = 0, resumes = 0, absent = 0, matched_tokens = 0,
             reused_tokens = 0;
  } stats;
  void report_cache() const {
    const auto& s = stats;
    fprintf(stderr, "nc_cache exact=%llu partial=%llu miss=%llu no_logits=%llu stale=%llu "
            "draft=%llu mount_failed=%llu replaced=%llu invalidated=%llu pinned=%llu "
            "resumes=%llu absent=%llu matched_tokens=%llu reused_tokens=%llu\n",
            s.exact, s.partial, s.miss, s.no_logits, s.stale, s.draft, s.mount_failed,
            s.replaced, s.invalidated, s.pinned, s.resumes, s.absent,
            s.matched_tokens, s.reused_tokens);
  }
  double gd_inflation = 0;
  bool ckpt_lru = [] {
    const char* v = std::getenv("DANKATTN_NC_CKPT_EVICT");
    return v && std::string_view(v) == "lru";
  }();
  uint64_t next_ckpt_id = 0;
  bool last_resume_was_spec = true;
  RadixCkpt* find_ckpt_by_id(uint64_t id) {
    if (!id) return nullptr;
    for (auto& c : ckpts) if (c.ckpt_id == id) return &c;
    return nullptr;
  }
  void release_lane_ckpt_pin(uint32_t lane) {
    if (!paged_mode || lane >= lanes.size()) return;
    auto& L = lanes[lane];
    if (L.pinned_ckpt_id) {
      if (auto* c = find_ckpt_by_id(L.pinned_ckpt_id); c && c->active_refs > 0)
        c->active_refs--;
      L.pinned_ckpt_id = 0;
    }
  }
  void pin_lane_ckpt(uint32_t lane, RadixCkpt& c) {
    if (!paged_mode || lane >= lanes.size()) return;
    auto& L = lanes[lane];
    if (L.pinned_ckpt_id == c.ckpt_id) return;
    release_lane_ckpt_pin(lane);
    c.active_refs++;
    L.pinned_ckpt_id = c.ckpt_id;
  }
  bool ckpt_valid(const RadixCkpt& c) const {
    return !c.ids.empty() && c.pages.size() == (c.ids.size() + NC_PAGE_SIZE - 1) / NC_PAGE_SIZE &&
           checkpoint_pages_valid(*this, c.pages, c.page_gens, c.pages.size());
  }
  RadixCkpt* radix_match(Rows ids, bool speculative, uint32_t adapter = UINT32_MAX) {
    if (adapter == UINT32_MAX) adapter = prompt_adapter(active_lane);
    RadixCkpt* best = nullptr;
    for (auto& c : ckpts) {
      const auto n = c.ids.size();
      if (c.adapter != adapter || !n || n > ids.size() || (n == ids.size() && !c.has_logits)) continue;
      if (best && (n < best->ids.size() ||
          (n == best->ids.size() && best->speculative == speculative))) continue;
      // A draft-capable checkpoint includes the complete target state. AR
      // can mount it too. The reverse direction must disable speculation.
      if (c.speculative && m.has_mtp && !c.valid_draft()) continue;
      if (ckpt_valid(c) && std::equal(c.ids.begin(), c.ids.end(), ids.begin())) best = &c;
    }
    return best;
  }
  const kvstore::DiskCkptMeta* preferred_disk_match(Rows ids, bool speculative, uint32_t adapter,
                                                    const RadixCkpt* ram) const {
    if (!kv_store.enabled) return nullptr;
    const auto* disk = kv_store.match(ids.data(), ids.size(), speculative, m.has_mtp, adapter);
    if (disk && (!ram || disk->ids.size() > ram->ids.size() ||
        (disk->ids.size() == ram->ids.size() && speculative && disk->speculative && !ram->speculative)))
      return disk;
    return nullptr;
  }
  uint32_t alloc_page() {
    while (!free_pages.empty()) {
      const uint32_t pid = free_pages.back();
      free_pages.pop_back();
      if (phys_pages[pid].pin == 0) {
        phys_pages[pid].gen++;
        return pid;
      }
    }
    uint32_t victim = UINT32_MAX;
    uint64_t oldest = UINT64_MAX;
    for (uint32_t i = 0; i < total_pages; ++i) {
      if (phys_pages[i].pin == 0 && phys_pages[i].last_used < oldest) {
        oldest = phys_pages[i].last_used;
        victim = i;
      }
    }
    if (victim != UINT32_MAX) phys_pages[victim].gen++;
    return victim;
  }
  void copy_page_tokens(uint32_t dst_pid, uint32_t src_pid, uint32_t count) {
    if (!count) return;
    m.gpu.wait_copies();
    const size_t dst_tok = size_t(dst_pid) * NC_PAGE_SIZE;
    const size_t src_tok = size_t(src_pid) * NC_PAGE_SIZE;
    auto copy_kv = [&](KV& kv, bool fp8) {
      auto cp = [&](Buffer b, size_t stride) {
        memcpy(static_cast<char*>(b.contents) + dst_tok * stride,
               static_cast<const char*>(b.contents) + src_tok * stride,
               size_t(count) * stride);
      };
      cp(kv.k, fp8 ? 256 : 512);
      cp(kv.v, fp8 ? 256 : 512);
      if (fp8) { cp(kv.sk, 8); cp(kv.sv, 8); }
      cp(kv.index, 128);
      cp(kv.scale, 4);
    };
    for (auto& kv : slot.trunk) copy_kv(kv, true);
    if (m.has_mtp) copy_kv(slot.draft, false);
  }
  void ensure_lane_pages(uint32_t lane, uint32_t needed_tokens) {
    if (!paged_mode || lane >= lanes.size()) return;
    const uint32_t need_pages = (needed_tokens + NC_PAGE_SIZE - 1) / NC_PAGE_SIZE;
    if (need_pages > NC_MAX_PAGES) mtl::die("lane page count exceeds NC_MAX_PAGES");
    auto& L = lanes[lane];
    auto* pt = static_cast<uint32_t*>(page_table.contents) + size_t(lane) * NC_MAX_PAGES;
    while (L.pages.size() < need_pages) {
      const uint32_t pid = alloc_page();
      if (pid == UINT32_MAX) mtl::die("paged KV pool exhausted");
      phys_pages[pid].pin++;
      phys_pages[pid].last_used = ++page_clock;
      pt[L.pages.size()] = pid;
      L.pages.push_back(pid);
    }
    if (!L.pages.empty()) phys_pages[L.pages.back()].last_used = ++page_clock;
  }
  void release_lane_pages_impl(uint32_t lane) {
    if (!paged_mode || lane >= lanes.size()) return;
    release_lane_ckpt_pin(lane);
    auto& L = lanes[lane];
    for (uint32_t pid : L.pages) {
      if (pid < phys_pages.size()) {
        if (phys_pages[pid].pin > 0) phys_pages[pid].pin--;
        phys_pages[pid].last_used = ++page_clock;
      }
    }
    L.pages.clear();
    L.base_ckpt_id = 0;
  }
  uint32_t avail_pages() const {
    if (!paged_mode) return total_pages;
    uint32_t n = 0;
    for (uint32_t i = 0; i < total_pages; ++i) if (phys_pages[i].pin == 0) ++n;
    return n;
  }
  std::vector<Prompt>& lane_prompts(uint32_t lane) {
    return lane == 0 || lane >= lanes.size() ? prompts : lanes[lane].prompts;
  }
  const std::vector<Prompt>& lane_prompts(uint32_t lane) const {
    return lane == 0 || lane >= lanes.size() ? prompts : lanes[lane].prompts;
  }
  uint32_t active_lane = 0;
  uint32_t spec_lanes = 1;
  uint32_t total_gdp_banks = 2;
  uint32_t total_kv_cap = 0;
  uint32_t total_draft_cap = 0;
  // Global shared-prefix checkpoints for multi-lane swarm forking (GDP + trunk KV snapshot).
  struct SharedPrefix {
    uint32_t adapter = 0;
    Tokens tokens;
    std::vector<unsigned char> gdp;   // state_bytes + conv_bytes
    std::vector<unsigned char> kv;    // na * tokens.size() * 660 bytes
    uint64_t last_used = 0;
  };
  std::vector<SharedPrefix> shared_prefixes;
  uint32_t max_shared_prefixes = 4;
  uint64_t shared_prefix_clock = 0;
  void sync_active_to_lane() {
    if (lanes.empty()) return;
    auto& L = lanes[active_lane];
    L.pos = m.pos;
    L.mtp_pos = m.mtp_pos;
    L.read_base = read_base;
    L.write_base = write_base;
  }
  void load_active_from_lane(uint32_t lane) {
    active_lane = lane;
    const auto& L = lanes[lane];
    m.pos = L.pos;
    m.mtp_pos = L.mtp_pos;
    m.cap = L.cap;
    read_base = L.read_base;
    write_base = L.write_base;
  }
  std::shared_ptr<NcVision> vision;
  std::unordered_map<string,Weight> weights;
  struct LoraGpuPair { Buffer A = nil, B = nil; uint32_t n = 0, k = 0, r = 0; };
  struct LoraSlot {
    std::string name, path;
    float scale = 1.0f;
    uint32_t max_r = 0;
    std::unordered_map<string,LoraGpuPair> pairs;
  };
  std::vector<LoraSlot> lora_slots;
  uint32_t default_lora_slot = 0;
  std::array<uint32_t, 16> batch_lora_masks{};
  bool lora_gdp_gates = false, lora_router = false, lora_mqa_wo = false;
  Buffer lora_tmp = nil;
  uint32_t lora_max_r = 0;
  bool lora_decode_only = false;
  bool in_prefill = false;
  bool lora_think_only = false, lora_think_gate = true;
  bool in_think = false, saved_in_think = false;
  bool lora_active() const { return lora_slots.size() > 1; }
  bool batch_lora_active() const {
    for (size_t i = 1; i < lora_slots.size() && i < batch_lora_masks.size(); ++i)
      if (batch_lora_masks[i]) return true;
    return false;
  }
  bool lora_enabled_here() const {
    return lora_active() && lora_think_gate && (!lora_decode_only || !in_prefill) && batch_lora_active();
  }
  bool lora_has_weight(const string& name) const {
    for (size_t i = 1; i < lora_slots.size() && i < batch_lora_masks.size(); ++i)
      if (batch_lora_masks[i] && lora_slots[i].pairs.count(name)) return true;
    return false;
  }
  bool dsa_locality = dankattn::env_b_alias("DANKATTN_NC_DSA_LOCALITY", nullptr, false);
  std::array<Buffer, N_DSA> dsa_loc_sel{};
  struct DsaLocStats {
    static constexpr uint32_t GRANS[4] = {16, 32, 64, 256};
    uint64_t steps = 0;
    uint64_t pos_sum = 0;
    uint64_t layer_pages[4] = {};
    uint64_t union_pages[4] = {};
    uint64_t overlap_num[4] = {};
    uint64_t overlap_den[4] = {};
    std::array<std::vector<uint32_t>, N_DSA> prev[4];
    void record(const std::array<Buffer, N_DSA>& bufs, uint32_t ctx_len) {
      ++steps;
      pos_sum += ctx_len;
      std::vector<uint32_t> cur, un;
      for (int g = 0; g < 4; ++g) {
        const uint32_t gran = GRANS[g];
        un.clear();
        for (uint32_t l = 0; l < N_DSA; ++l) {
          const auto* ids = static_cast<const uint32_t*>(bufs[l].contents);
          cur.resize(INDEX_TOPK);
          for (uint32_t i = 0; i < INDEX_TOPK; ++i) cur[i] = ids[i] / gran;
          std::sort(cur.begin(), cur.end());
          cur.erase(std::unique(cur.begin(), cur.end()), cur.end());
          layer_pages[g] += cur.size();
          un.insert(un.end(), cur.begin(), cur.end());
          if (!prev[g][l].empty()) {
            size_t i = 0, j = 0, inter = 0;
            const auto& pv = prev[g][l];
            while (i < cur.size() && j < pv.size()) {
              if (cur[i] == pv[j]) { ++inter; ++i; ++j; }
              else if (cur[i] < pv[j]) ++i;
              else ++j;
            }
            overlap_num[g] += inter;
            overlap_den[g] += cur.size();
          }
          prev[g][l] = cur;
        }
        std::sort(un.begin(), un.end());
        un.erase(std::unique(un.begin(), un.end()), un.end());
        union_pages[g] += un.size();
      }
      if (steps % 32 == 0) dump("periodic");
    }
    void dump(const char* tag) const {
      if (!steps) return;
      const double mean_pos = double(pos_sum) / double(steps);
      fprintf(stderr, "nc_dsa_locality[%s] steps=%llu mean_ctx=%.0f\n",
              tag, (unsigned long long)steps, mean_pos);
      for (int g = 0; g < 4; ++g) {
        const uint32_t gran = GRANS[g];
        const double total_p = std::max(1.0, std::ceil(mean_pos / double(gran)));
        const double mean_lp = double(layer_pages[g]) / double(steps * N_DSA);
        const double mean_un = double(union_pages[g]) / double(steps);
        const double ov = overlap_den[g] ? (100.0 * double(overlap_num[g]) / double(overlap_den[g])) : 0.0;
        fprintf(stderr,
                "  gran=%3u tok: total=%.0f  per_layer=%.1f (%.1f%%)  8L_union=%.1f (%.1f%%)  step_reuse=%.1f%%\n",
                gran, total_p, mean_lp, 100.0 * mean_lp / total_p,
                mean_un, 100.0 * mean_un / total_p, ov);
      }
    }
  } dsa_loc_stats;
  std::vector<Buffer> files;
  const Weight* draft_head = nullptr;
  Buffer shortlist_ids = nil;
  uint32_t shortlist_prefix = 0, shortlist_count = 0;
  std::vector<uint8_t> shortlist_seen;
  id<MTLHeap> heap;
  size_t score_slab_bytes = 0;
  size_t used = 0;
  // All scratch keys are literals. Resolve them at compile time while keeping
  // allocations lazy and checking each request against the original size.
  static constexpr std::string_view scratch_names[] = {
    "argmax_part", "lora_tmp", "attn_part", "beta", "beta_l", "cidx", "codes", "combined", "decay", "dense",
    "draft_gumbel", "draft_hidden", "draft_logits", "draft_tokens", "dummy", "expert_h", "expert_z", "fourth_gate", "frag", "g", "gate", "gdp_o", "greedy_tokens",
    "hidden", "ids", "ind", "k", "ki", "latent", "logits", "mixed", "mtp_r", "mtp_x", "norm",
    "nslots", "o", "ogate", "partials", "prob", "q", "q8", "qi", "qkv", "qs", "rcnt", "rlist",
    "roff", "routed", "router", "scales", "scores", "selected", "shared", "short_frag", "shortcut",
    "slots", "streams", "top", "update", "v", "wi", "wide_frag", "wtile", "x"
  };
  static constexpr size_t DRAFT_GUMBEL_BYTES = 4 * (64 + 32 * sizeof(NcWinner));
  struct ScratchId {
    size_t index = 0;
    consteval ScratchId(const char* name) {
      for (auto key : scratch_names) {
        if (key == name) return;
        ++index;
      }
      throw "unknown NemoChonk scratch buffer";
    }
  };
  struct Scratch {
    Buffer buffer = nil;
    size_t bytes = 0;
  };
  Scratch scratch[std::size(scratch_names)];
  // Fixed kernels share one index for the PSO and profiler name.
#define NC_KERNELS(X) \
  X(stripe_combine) X(solo_quant) \
  X(bf16_lmhead_argmax_indexed) X(bf16_lmhead_pair_indexed) \
  X(w8_lmhead_argmax) X(w8_lmhead_pair) X(w8_lmhead_argmax_indexed) X(w8_lmhead_pair_indexed) \
  X(w8_lmhead_logits_indexed) X(draft_gumbel_max) X(draft_gumbel_part) X(draft_gumbel_final) \
  X(w8_batch_logits) X(draft_batch_gumbel_max) X(draft_batch_gumbel_part) X(draft_batch_gumbel_final) \
  X(w4_lmhead_argmax) X(w4_lmhead_pair) X(nf4_lmhead_argmax) X(nf4_lmhead_pair) \
  X(q4_lmhead_argmax) X(q4_lmhead_pair) \
  X(argmax_final) X(argmax_logits) X(argmax_logits_final) \
  X(bf16_lmhead_pair) X(pair_final) X(bf16_lmhead_argmax) X(bf16_mm) X(bf16_verify) X(bf16_verify_five) X(dsa_decode) X(dsa_decode_lanes) X(dsa_merge) X(dsa_merge_lora) \
  X(dsa_prefill) X(embed_repeat) X(fourth_gate) X(frag) X(frag_pf) \
  X(gdp_conv_silu) X(gdp_conv_silu_gates) X(gdp_conv_silu_gates_lanes) X(gdp_conv_silu_gates_lanes_v2) X(gdp_conv_silu_gates_pf) X(gdp_conv_silu_pf) \
  X(gdp_decode_step) X(gdp_decode_step_ogate) X(gdp_decode_step_ogate_lanes) X(gdp_decode_step_ogate_lanes_v2) X(gdp_decode_step_ogate_tape) X(gdp_ogate_norm) X(gdp_prefill_chunk) X(gdp_wave) \
  X(gdp_replay_tape) X(gdp_prep_gates) X(idx_fp8_quant_store) X(idx_fp8_quant_store_lanes) X(idx_key_store) X(idx_key_store_lanes) \
  X(idx_score_topk2048) X(idx_score_topk2048_lanes) X(idx_scores) \
  X(idx_hist) X(idx_hist_lanes) X(idx_cut) X(idx_cut_lanes) X(idx_compact) X(idx_compact_lanes) X(idx_scores_small) X(idx_scores_small_lanes) X(idx_scores_four_lanes) X(idx_scores_pair_lanes) X(idx_scores_mpp_lanes) \
  X(kv_store_bf16) X(kv_store_bf16_lanes) X(kv_store_fp8) X(kv_store_fp8_lanes) X(layernorm_f32) X(moe_combine_rmsnorm) \
  X(moe_plan_lists) X(moe_router_scores) X(moe_router_scores_multi) X(moe_router_scores_five) \
  X(moe_router_top10) X(moe_router_top10_plan) \
  X(moe_router_top10_single) \
  X(mtp_chain) X(mtp_attn_norm) X(mtp_concat_norm_mxfp8) X(mtp_ffn_norm) X(mtp_out_norm) X(mtp_short_norm) \
  X(mxfp4_moe_mm) X(mxfp4_moe_mm_relu_frag) X(mxfp4_moe_single) X(mxfp4_moe_single_relu_frag) \
  X(mxfp4_moe_single_pipe) X(mxfp4_moe_single_relu_frag_pipe) \
  X(mxfp8_mm) X(mxfp8_mm_five) X(mxfp8_mm_six) X(mxfp8_mm_eight) X(mxfp8_mm_thirteen) X(mxfp8_mm_rows8) X(mxfp8_mm_m1) X(mxfp8_quant_act) X(mxfp8_quant_act_pf) X(raw_gdp_pf) X(raw_pf) \
  X(w8_batch_gather) X(w8_batch_head) X(w8_batch_final) \
  X(w8_pair_2) X(w8_pair_3) X(w8_pair_4) X(w8_pair_6) X(w8_pair_8) \
  X(w8_mm) X(w8_mm_1row) X(w8_verify) X(w8_verify_five) X(w8_verify_six) X(w8_verify_eight) X(w8_verify_rows8) X(w8_verify_thirteen) X(w8_prefill) X(w8_pf_quant) X(w8_pf_i8) X(mx_pf_quant) X(pf_i8_float) X(pf_i8_relu) X(q4a_mm_pair) X(q4a_mm_1row) X(q4a_verify) \
  X(relu2_mxfp8_frag) X(relu2_mxfp8_frag_pf) X(wide_read_rmsnorm) X(wide_read_rmsnorm_frag) \
  X(wide_read_rmsnorm_mxfp8) X(wide_write_read_moe) X(wide_write_read_moe_pf) X(wide_write_read_rmsnorm) X(wide_write_read_rmsnorm_frag) \
  X(wide_write_read_rmsnorm_mxfp8) \
  X(lora_down) X(lora_down_frag) X(lora_down_relu2) X(lora_up_f32) X(lora_up_bf16_out)
#define NC_ID(fn) nc_##fn,
  enum PsoId { NC_KERNELS(NC_ID) pso_count };
#undef NC_ID
#define NC_NAME(fn) "nc_" #fn,
  static constexpr const char* names[] = { NC_KERNELS(NC_NAME) };
#undef NC_NAME
#undef NC_KERNELS
  PsoId draft_argmax = nc_bf16_lmhead_argmax, draft_pair = nc_bf16_lmhead_pair;
  Pipeline psos[pso_count] = {};
  PsoId last = pso_count;
  std::map<string,Pipeline> prefill_pipes;
  string core, gdp_src, dsa_src, mm_src;
  dankattn::Rec rec;
  uint32_t gdp_bits = pack::BF16, lmhead_bits = pack::BF16;
  const std::optional<GdpWavePlan> gdp_wave = []() -> std::optional<GdpWavePlan> {
    if (!dankattn::env_b_alias("DANKATTN_NC_GDP_WAVE",nullptr,true)) return std::nullopt;
    auto plan = gdp_wave_plan(std::getenv("DANKATTN_NC_GDP_ROWS"), std::getenv("DANKATTN_NC_GDP_SGS"));
    if (!plan) mtl::die("DANKATTN_NC_GDP_ROWS must be 1, 2 or 4 and DANKATTN_NC_GDP_SGS must be "
                        "1..32 with ROWS * SGS dividing 64 exactly");
    return plan;
  }();
  bool batch_draft_head = false;
  bool index_mpp = dankattn::env_b_alias("DANKATTN_NC_INDEX_MPP",nullptr,false);
  const bool pair_index = dankattn::env_b_alias("DANKATTN_NC_PAIR_INDEX",nullptr,false);
  const bool four_keys = dankattn::env_b_alias("DANKATTN_NC_FOUR_KEYS",nullptr,false);
  bool overlap_enabled = dankattn::env_b_alias("DANKATTN_NC_OVERLAP",nullptr,false);
  // Each Joined dispatch waits for every preceding dispatch. Independent
  // dispatches share the last barrier and may run in either order.
  enum Order { Joined, Independent };
  enum class LoraInput { Rows, Relu2, Bf16Frag, LastRow };
  void apply_lora(const string& name, uint32_t n, uint32_t k, Buffer x, Buffer y,
                  bool bf16_out=false, LoraInput input=LoraInput::Rows) {
    if (!lora_enabled_here()) return;
    // Mixed lanes never exceed MAXM. Longer prefills use a single adapter
    // and all rows, including those beyond the width of the lane mask.
    static_assert(MAXM <= 32);
    for (size_t id = 1; id < lora_slots.size() && id < batch_lora_masks.size(); ++id) {
      const uint32_t mask = batch_lora_masks[id];
      if (!mask) continue;
      auto it = lora_slots[id].pairs.find(name);
      if (it == lora_slots[id].pairs.end()) continue;
      const auto& lp = it->second;
      if (!x || lp.n != n || lp.k != k)
        mtl::die(("invalid LoRA projection for " + name).c_str());
      const uint32_t rows = input == LoraInput::LastRow ? 1 : M;
      Raw operand{x, size_t(M - rows) * k * sizeof(float), 0};
      const auto down = input == LoraInput::Bf16Frag ? nc_lora_down_frag :
                        input == LoraInput::Relu2 ? nc_lora_down_relu2 : nc_lora_down;
      NcLoraArgs la{n, k, rows, lp.r, mask};
      lora_tmp = tmp("lora_tmp", size_t(PFM) * lora_max_r * sizeof(float));
      // All adapters share the same temporary, so both dispatches must join.
      run(down, grid(lp.r, rows), 128, {operand, lp.A, lora_tmp}, la, 3, Joined);
      run(bf16_out ? nc_lora_up_bf16_out : nc_lora_up_f32,
          grid((n + 127) / 128, rows), 128, {lora_tmp, lp.B, y}, la, 3, Joined);
    }
  }
  dankattn::ResidencyKeeper keeper;

  Impl(Model& model, const string& dir, bool serving);
  void load(const string& dir, size_t& bytes);
  Weight& weight(const string& name, size_t elements, uint32_t bits) {
    auto it = weights.find(name);
    size_t bytes = elements * (bits == 41 ? 4 : bits == 80 ? 8 : bits) / 8;
    if (it == weights.end() || it->second.data.bytes != bytes || it->second.bits != bits)
      mtl::die(("missing or malformed tensor " + name).c_str());
    return it->second;
  }
  Raw raw(const string& name, size_t n, uint32_t bits=16) { return weight(name,n,bits).data; }

  // Each named allocation has a fixed upper bound, independent of live M.
  Buffer tmp(ScratchId key, size_t bytes = PFM*D*4) {
    auto& [b, capacity] = scratch[key.index];
    if (!b) {
      auto sa = [m.C.dev heapBufferSizeAndAlignWithLength:bytes options:MTLResourceStorageModeShared];
      used = (used+sa.align-1) & ~(sa.align-1);
      if (used+sa.size > heap.size) mtl::die("scratch arena exhausted");
      b = [heap newBufferWithLength:bytes options:MTLResourceStorageModeShared offset:used];
      if (!b) mtl::die("scratch buffer allocation");
      capacity = bytes;
      used += sa.size;
    }
    if (capacity < bytes) mtl::die(("scratch overflow " + string(scratch_names[key.index])).c_str());
    return b;
  }
  unsigned pair_mask = dankattn::env_u_alias("DANKATTN_NC_W8_PAIR_MASK",nullptr,0);
  bool w8_pf_pipe = dankattn::env_u_alias("DANKATTN_NC_W8_PF_PIPE",nullptr,1) == 1;
  bool w8_pf_opt = w8_pf_pipe || dankattn::env_u_alias("DANKATTN_NC_W8_PF_OPT",nullptr,0) == 1;
  bool batch_decode = false;
  void begin(uint32_t rows) {
    batch_decode = false;
    M = rows;
    last = pso_count;
    rec.prof = m.profile;
    rec.mtl4 = &m.gpu;
    rec.mtl4_e = m.gpu.begin(false, MTL4VisibilityOptionNone, true, rec.prof);
  }
  void end() {
    double ms = 0;
    m.gpu.commit_and_wait(&ms);
    fourth = nullptr;
    rec.mtl4_e = nil;
    if (rec.prof) m.gpu.resolve_prof(m.timings);
    m.gpu_ms += ms;
    mtl::last_use() = mtl::now_s();
  }
  struct Arg {
    // Files, scratch and slot storage outlive all dispatches.
    __unsafe_unretained Buffer b;
    size_t off;
    Arg(Buffer x) : b(x), off(0) {}
    Arg(const Raw& r) : b(r.b), off(r.off) {}
  };
  bool pprof_detail = getenv("DANKATTN_NC_PPROF_DETAIL") && atoi(getenv("DANKATTN_NC_PPROF_DETAIL")) != 0;
  const char* op_label_override = nullptr;
  using Args = std::initializer_list<Arg>;
  Encoder bind(PsoId kernel, Args args, const void* bytes=nullptr, size_t length=0, int index=-1, Order order=Joined) {
    const char* lbl = (pprof_detail && rec.prof && op_label_override) ? op_label_override : names[kernel];
    op_label_override = nullptr;
    auto e = rec.op(lbl, order==Joined);
    if (last != kernel) {
      [e setComputePipelineState:psos[kernel]];
      last = kernel;
    }
    if (index >= 0) {
      // The Metal 4 proxy has no setBuffers: method. Bake stable model-owned
      // buffers and shard offsets per runtime slot, updating just the constants.
      // Constants can fill a hole (plan_lists) or follow the last buffer.
      constexpr size_t capacity = 16;
      size_t count = std::max(args.size(),size_t(index)+1);
      if (count > capacity) mtl::die("too many NemoChonk arguments");
      Buffer buffers[capacity] = {};
      NSUInteger offsets[capacity] = {};
      size_t i = 0;
      for (const auto& arg : args) {
        buffers[i] = arg.b;
        offsets[i++] = arg.off;
      }
      m.gpu.bind_baked(buffers,offsets,uint32_t(count),uint32_t(index),bytes,length);
    } else {
      size_t i = 0;
      for (const auto& arg : args) {
        if (arg.b) [e setBuffer:arg.b offset:arg.off atIndex:i];
        ++i;
      }
    }
    return e;
  }
  Buffer fourth_buffer = nil;
  NcFourthGate* fourth = nullptr;
  const uint32_t* gate_fourth(Raw margins, float threshold) {
    static_assert(sizeof(NcGrid) == 12 && offsetof(NcFourthGate,indirect) == 0);
    fourth_buffer = tmp("fourth_gate",sizeof(NcFourthGate));
    // The CPU fills requested grids while encoding, before commit. The
    // predicate runs directly, then every remaining M=1 kernel uses run().
    run(nc_fourth_gate,grid(1),NC_FOURTH_GRIDS,{margins,fourth_buffer});
    fourth = static_cast<NcFourthGate*>(fourth_buffer.contents);
    fourth->count = 0;
    fourth->threshold = std::bit_cast<uint32_t>(threshold);
    return &fourth->drafted;
  }
  template<class A = uint32_t>
  void run(PsoId kernel, MTLSize groups, uint32_t threads, Args args, A a = {}, int index = -1, Order order=Joined) {
    auto e = bind(kernel,args,&a,sizeof(a),index,order);
    if (fourth) [[unlikely]] {
      if (fourth->count >= NC_FOURTH_GRIDS) mtl::die("fourth draft grid overflow");
      const uint32_t i = fourth->count++;
      fourth->requested[i] = {uint32_t(groups.width),uint32_t(groups.height),uint32_t(groups.depth)};
      [e dispatchThreadgroupsWithIndirectBuffer:fourth_buffer indirectBufferOffset:i*sizeof(NcGrid)
                         threadsPerThreadgroup:grid(threads)];
      return;
    }
    [e dispatchThreadgroups:groups threadsPerThreadgroup:grid(threads)];
  }
  void flat(PsoId kernel, uint32_t n, Args args, uint32_t rows=1) {
    auto e = bind(kernel,args);
    [e dispatchThreads:grid(n,rows) threadsPerThreadgroup:grid(256)];
  }
  static constexpr size_t max_elems = size_t(PFM) * TOP_K * EXPERT_H;
  const bool combine_stripe = dankattn::env_u_alias("DANKATTN_NC_COMBINE_STRIPE",nullptr,1) == 1;
  const bool mx_lut_pipe = dankattn::env_u_alias("DANKATTN_NC_MX_LUT_PIPE",nullptr,1) == 1;
  const bool w8_1row_sm = dankattn::env_u_alias("DANKATTN_NC_W8_1ROW_SM",nullptr,1) == 1;
  const bool mx4_tglut = dankattn::env_u_alias("DANKATTN_NC_MX4_TGLUT",nullptr,1) == 1;
  const bool mx4_grp_pipe = dankattn::env_u_alias("DANKATTN_NC_MX4_GRP_PIPE",nullptr,1) == 1;
  const bool mx4_grp_pipe_multi = dankattn::env_u_alias("DANKATTN_NC_MX4_GRP_PIPE_MULTI",nullptr,1) == 1;
  const bool gdp_fuse_m = dankattn::env_u_alias("DANKATTN_NC_GDP_FUSE_M",nullptr,1) == 1;
  const uint32_t solo_pair_mask = uint32_t(dankattn::env_u_alias("DANKATTN_NC_SOLO_PAIR_MASK",nullptr,12));
  const bool solo_pair_vocab = dankattn::env_u_alias("DANKATTN_NC_SOLO_PAIR_VOCAB",nullptr,0) == 1;
  const bool gdp_q4a = dankattn::env_u_alias("DANKATTN_NC_GDP_Q4A",nullptr,0) == 1;
  bool use_q4a = false;
  struct Q4aEntry { Raw data, meta; };
  std::map<string, Q4aEntry> q4a_weights;
  const bool quant_solo = dankattn::env_u_alias("DANKATTN_NC_QUANT_SOLO",nullptr,1) == 1;
  const bool mx_i8 = dankattn::env_u_alias("DANKATTN_NC_MX_PF_I8",nullptr,0) == 1;
  const bool dsa_i8 = dankattn::env_u_alias("DANKATTN_NC_DSA_PF_I8",nullptr,0) == 1;
  const bool w8_i8 = dankattn::env_u_alias("DANKATTN_NC_W8_PF_I8",nullptr,0) == 1;
  const bool fuse_dense = dankattn::env_u_alias("DANKATTN_NC_PF_FUSE_DENSE",nullptr,1) == 1;
  const bool fuse_w1 = dankattn::env_b_alias("DANKATTN_NC_FUSE_W1",nullptr,true);
  Buffer relu_frag(Buffer x, uint32_t k, bool expert) {
    static_assert(DENSE_H%128 == 0 && SHARED_H%128 == 0 && EXPERT_H%128 == 0);
    Buffer f = tmp("frag",max_elems*2);
    const uint32_t rows = expert ? M*TOP_K : M;
    if (expert || M > MAXM) {
      if (pprof_detail && rec.prof)
        op_label_override = expert ? "nc_relu2_routed" : (k == DENSE_H ? "nc_relu2_dense" : "nc_relu2_shared");
      run(nc_relu2_mxfp8_frag_pf,
          grid(k/32,(rows+15)/16),64,{x,f},NcFragArgs{k,rows},2);
    } else
      run(nc_relu2_mxfp8_frag,
          grid(k/128,rows),128,{x,f},k,2);
    return f;
  }
  Buffer frag(Buffer x, uint32_t k, bool mx, uint32_t factor=1, Order order=Joined) {
    Buffer f = tmp("frag",max_elems*2);
    if (M > MAXM) {
      const uint32_t rows = mx ? M*factor : M;
      run(mx ? nc_mxfp8_quant_act_pf : nc_frag_pf,grid(k/32,(rows+15)/16),
          64,{x,f},NcFragArgs{k,rows},2);
    } else if (mx && M == 1 && quant_solo && k%32 == 0)
      run(nc_solo_quant,grid(k/32,factor),32,{x,f},k,2,order);
    else if (mx)
      run(nc_mxfp8_quant_act,grid((k/32+3)/4,M*factor),128,
          {x,tmp("codes",max_elems),tmp("scales",max_elems/16),f},NcQuantArgs{k,1u},4,order);
    else run(nc_frag,grid((k/32+3)/4,M),128,{x,f},k,2);
    return f;
  }
  Raw quant_w8_pf(Buffer x, uint32_t k) {
    static_assert(PFM % 16 == 0 && LATENT <= D && O_GATE <= D && D + D/64*4 <= QKV*4);
    auto q = tmp("mixed",PFM*QKV*4);
    Raw xs{q,size_t(PFM)*k,size_t(PFM)*(k/64)*4};
    run(nc_w8_pf_quant,grid(k/64,(M+15)/16),32,{x,q,xs},std::array<uint32_t,2>{M,k},3);
    return xs;
  }
  Raw quant_mx_pf(Buffer x, uint32_t k) {
    static_assert(DENSE_H + DENSE_H/64*4 <= QKV*4);
    auto q = tmp("mixed",PFM*QKV*4);
    Raw xs{q,size_t(PFM)*k,size_t(PFM)*(k/64)*4};
    run(nc_mx_pf_quant,grid(k/64,(M+15)/16),32,{x,q,xs},std::array<uint32_t,2>{M,k},3);
    return xs;
  }
  void mm(const string& name, uint32_t bits, uint32_t n, uint32_t k,
          Buffer input, Buffer y, bool packed=false, bool down=false, Order order=Joined, bool dense_epi=false,
          Raw prepared={}, Buffer lora_x=nil, bool relu2_x=false);
  void dense(const string& p, Buffer x, Buffer y, uint32_t h, Buffer mx, Order order=Joined);
  std::pair<Buffer,Buffer> moe(const string& p, Buffer shortcut, Buffer x, Buffer packed, Buffer mx=nil);
  void gdp(const string& p, Buffer x, Buffer packed, Buffer mx, Buffer y, uint32_t cache, bool pf,
           const string& route);
  void gdp_lanes(const string& p, Buffer x, Buffer mx, Buffer y, const string& route, NcGdpLanesArgs& ga, bool v2=false);
  void route_scores(const string& p, Buffer shortcut);
  void route_plan(const string& p, Order order=Joined);
  Buffer combine_moe(const string& p, Order order);
  std::pair<Buffer,Buffer> finish_moe(const string& p, Buffer x, Buffer mx, Order order);
  Buffer merge_attention(const string& wo, Buffer part, Buffer o, Buffer q) {
    if (lora_mqa_wo && lora_enabled_here() && lora_has_weight(wo)) {
      // This joined merge retires decode's last read of q. Its M x 4096
      // FP32 rows can now hold the adapter input until the joined wo.
      run(nc_dsa_merge_lora,grid(M,Q_HEADS),256,{part,o,q});
      return q;
    }
    run(nc_dsa_merge,grid(M,Q_HEADS),256,{part,o});
    return nil;
  }
  void attention(const string& p, Buffer x, Buffer y, KV& kv, uint32_t pos, bool fp8, bool pf, Buffer packed, Buffer mx,
                 bool cache_only=false, const string& route={}, uint32_t kv_base=0, uint32_t dsa_layer=N_DSA);
  void attention_lanes(const string& p, Buffer x, Buffer y, KV& kv, Buffer mx, const string& route,
                       const NcDsaLanesArgs& da, bool any_select, uint32_t max_keys);
  void forward_chunk(Rows ids, bool want_logits, bool pf, Buffer greedy, uint32_t next, bool folded);
  void forward(Rows ids, bool want_logits, bool pf, Buffer greedy=nil, uint32_t next=VOCAB, bool fold=false);
  void forward_lanes(std::span<const uint32_t> lane_ids, Rows ids, Buffer greedy=nil);
  void forward_lanes_v2(std::span<const uint32_t> lane_ids, Rows pairs, Rows widths, Buffer greedy=nil);
  void mtp(Arg ids, Arg hidden, uint32_t pos, bool cache_only=false);
  void nc_argmax_vocab(Arg token, const Raw* margin, uint32_t row_idx=UINT32_MAX, const DraftRng* rng=nullptr);
};

// The stock WBITS=16 unpack reads half fragments. Load two BF16 quartets
// directly from the original rows, preserving subnormals and outliers. MX
// scales can underflow half, so specialize the two scale loads to UE8M0.
// Fail closed if the shared source changes these operand layouts.
static string operands(string src, uint32_t bits, bool is_mmp=false, bool fp32=false) {
  auto replace = [&](string old, string next) {
    size_t i = src.find(old);
    if (i == string::npos) mtl::die("incompatible mm2 operand layout");
    src.replace(i,old.size(),next);
  };
  if (bits == 16) {
    replace("const half4 h0 = as_type<half4>(v[j].xy), h1 = as_type<half4>(v[j].zw);",
            "const bfloat4 h0 = as_type<bfloat4>(v[j].xy), h1 = as_type<bfloat4>(v[j].zw);");
    replace("kernel void mm2(", R"MSL(
static inline uint4 nc_load_w(device const uint4* w, uint n, uint k, uint lane, uint v, uint ks) {
  uint row = n*32 + ((lane>>1)&3) + 4*(lane>>4) + 16*(v&1);
  uint col = ks*32 + 4*(lane&1) + (lane&8) + 16*(v>>1);
  device const uint2* p = (device const uint2*)w + (size_t(row)*k+col)/4;
  return uint4(p[0],p[2*k]);
}
kernel void mm2()MSL");
    for (string ks : {"ks0 + u", "ks + PF"})
      replace("Wp[size_t("+ks+") * 32 * WV + v]", "nc_load_w(W,nf,width,l,v,"+ks+")");
  } else if (bits == 80) {
    if (!is_mmp) {
      replace("device const half* Sp = S + size_t(nf)", "device const uchar* Sp = (device const uchar*)S + size_t(nf)");
      for (int i=0;i<2;++i) {
        replace("const device half* sp = Sp +", "const device uchar* sp = Sp +");
        for (string index : {"n0 + q4","n0 + 16 + q4"})
          replace("float(sp["+index+"])", "as_type<float>(uint(sp["+index+"]) << 23)");
      }
    }
  }
  // MX products feed FP32 activations. Keep their accumulators intact.
  if (fp32 || bits != 16) return src;
  auto round_all = [&](string old, string next) {
    size_t pos = 0;
    while ((pos = src.find(old, pos)) != string::npos) {
      src.replace(pos, old.size(), next);
      pos += next.size();
    }
  };
  round_all("Y[m * a.N + n] = s;",
            "Y[m * a.N + n] = float(bfloat(s));");
  round_all("Y[m * a.N + nf * 32 + n0 + 16 * h + j] = acc[0][8 * h + 4 * r + j];",
            "Y[m * a.N + nf * 32 + n0 + 16 * h + j] = float(bfloat(acc[0][8 * h + 4 * r + j]));");
  round_all("Y[m * a.N + n] = acc0[i];",
            "Y[m * a.N + n] = float(bfloat(acc0[i]));");
  round_all("Y[m * a.N + n] = acc1[i];",
            "Y[m * a.N + n] = float(bfloat(acc1[i]));");
  return src;
}

// A second row fragment amortizes expert unpacking once the average
// list spans at least one full fragment. Keep short prefills at 16 rows.
static constexpr uint32_t expert_chunks(uint32_t rows) {
  return rows * TOP_K >= 16 * EXPERTS ? 2 : 1;
}

void Model::Impl::mm(const string& name, uint32_t bits, uint32_t n, uint32_t k,
                     Buffer input, Buffer y, bool packed, bool down, Order order, bool dense_epi, Raw prepared,
                     Buffer lora_x, bool relu2_x) {
  const bool grouped = bits == 41;
  // A packed W8 or BF16 operand contains the same BF16-rounded rows as
  // decode. MXFP8 additionally quantizes them, so it needs the original x.
  auto add_projection = [&](bool bf16_out=false) {
    if (!lora_active() || grouped || dense_epi) return;
    const auto layout = relu2_x ? LoraInput::Relu2 :
                        packed && !lora_x && bits != 80 ? LoraInput::Bf16Frag : LoraInput::Rows;
    Buffer x = lora_x ? lora_x : (packed && bits == 80 ? nil : input);
    apply_lora(name, n, k, x, y, bf16_out, layout);
  };
  // A sibling cannot implicitly pack into shared frag scratch. Only
  // direct BF16/W8 decode and prepacked single dispatches are eligible.
  if (order == Independent && (M > MAXM ? grouped || !packed : bits != 16 && bits != pack::W8 && !packed))
    mtl::die("overlap requires independent operands");
  size_t elems = size_t(n)*k*(grouped ? EXPERTS : 1);
  auto& w = weight(name,elems,bits);
  if (w.n != n || w.k != k || w.experts != (grouped ? EXPERTS : 1))
    mtl::die(("wrong matrix shape "+name).c_str());
  // Keep residual updates, routed latent activations, router scores and
  // logits in FP32. GDP internal projections and index keys retain BF16.
  const bool fp32 = bits == pack::W8 ? (n == D || n == LATENT || n == VOCAB) :
                    bits == 16 && (n == D || n == LATENT || n == VOCAB || n == EXPERTS);
  // Three K=1 lanes produce six rows. Reuse one weight load across
  // all six, preserving each dot product's original accumulation order.
  // Thirteen rows use an eight-row tile and a five-row tail, avoiding
  // four scans of each projection while keeping the other grids intact.
  const uint32_t tile = (M == 13 || M % 8 == 0) ? 8 : M % 6 == 0 ? 6 : M % 5 == 0 ? 5 : 4;
  // The 14-row verify width otherwise falls back to four-row tiles and four
  // weight scans. An eight-slot grid cuts that to two scans; other widths
  // measured neutral or slower on the Studio, so keep the existing tiles.
  const uint32_t rows8_tiles = (M + 7) / 8;
  const bool use_rows8 = M == 14;
  if (bits == pack::W8) {
    if (packed != (M > MAXM) || (packed ? n%64 : M != 1 && n%4) || k%128 || w.scales.bytes != elems/32)
      mtl::die("invalid W8 GDP layout");
    // Only these two consumers accept compact BF16 rows.
    if (packed && !fp32 && n != QKV && n != O_GATE) mtl::die("unexpected W8 prefill output");
    if (!packed && use_q4a) {
      if (auto it = q4a_weights.find(name); it != q4a_weights.end()) {
        const bool use_1row = M == 1 && w8_1row_sm && n <= 3072;
        const auto qk = M == 1 ? (use_1row ? nc_q4a_mm_1row : nc_q4a_mm_pair) : nc_q4a_verify;
        const auto qg = M == 1 ? grid(use_1row ? (n+3)/4 : (n+7)/8) : grid((n+7)/8, (M+3)/4);
        run(qk, qg, 128, {input, it->second.data, it->second.meta, y}, NcBf16Args{n, k, M, uint32_t(fp32)}, 4, order);
        add_projection();
        return;
      }
    }
    if (M <= 8 && n % 8 == 0 &&
        (batch_decode ? (pair_mask & (1u << M)) : (solo_pair_mask & (1u << M) && (solo_pair_vocab || n != VOCAB)))) {
      const auto pair = M == 2 ? nc_w8_pair_2 : M == 3 ? nc_w8_pair_3 :
                        M == 4 ? nc_w8_pair_4 : M == 6 ? nc_w8_pair_6 :
                        M == 8 ? nc_w8_pair_8 : pso_count;
      if (pair != pso_count) {
        run(pair,grid(n/8),128,{input,w.data,w.scales,y},NcBf16Args{n,k,M,uint32_t(fp32)},4,order);
        add_projection();
        return;
      }
    }
    const bool use_1row = M == 1 && w8_1row_sm && n <= 3072;
    const auto kernel = packed ? nc_w8_prefill : M == 1 ? (use_1row ? nc_w8_mm_1row : nc_w8_mm) :
                        use_rows8 ? nc_w8_verify_rows8 :
                        M == 13 ? nc_w8_verify_thirteen : tile == 8 ? nc_w8_verify_eight : tile == 6 ? nc_w8_verify_six :
                        tile == 5 ? nc_w8_verify_five : nc_w8_verify;
    const auto groups = packed ? grid(n/(w8_pf_opt ? 32 : 64),(M+127)/128) : M == 1 ? grid(use_1row ? (n+3)/4 : (n+7)/8) :
                        grid(n/4, use_rows8 ? rows8_tiles : (M+tile-1)/tile);
    if (packed && pprof_detail && rec.prof) {
      op_label_override = (n == QKV) ? "nc_w8_pf_wqkv" :
                          (n == O_GATE) ? "nc_w8_pf_wogate" :
                          (k == O_GATE && n == D) ? "nc_w8_pf_wo" :
                          (n == LATENT) ? "nc_w8_pf_down" :
                          (k == LATENT) ? "nc_w8_pf_up" : "nc_w8_pf_other";
    }
    const bool i8 = packed && w8_i8 && ((k == D && (n == QKV || n == O_GATE || n == LATENT)) ||
                                        (n == D && (k == O_GATE || k == LATENT)));
    if (i8) {
      Raw xs = prepared.b ? prepared : quant_w8_pf(input,k);
      run(fp32 ? nc_pf_i8_float : nc_w8_pf_i8,grid(n/32,(M+127)/128),256,{xs.b,w.data,w.scales,y,xs},
          NcBf16Args{n,k,M,uint32_t(fp32)},5,prepared.b ? order : Joined);
      add_projection(!fp32);
      return;
    }
    run(kernel,groups,packed ? 256 : 128,
        {input,w.data,w.scales,y},NcBf16Args{n,k,M,uint32_t(fp32)},4,order);
    add_projection(packed && !fp32);
    return;
  }
  if (bits == 16 && M <= MAXM) {
    if (packed || n%4 || k%256) mtl::die("invalid BF16 decode layout");
    // Four drafts plus the anchor can share one load of each weight.
    const auto kernel = M == 1 ? nc_bf16_mm : M == 5 ? nc_bf16_verify_five : nc_bf16_verify;
    run(kernel,grid(n/4,M == 5 ? 1 : (M+3)/4),128,
        {input,w.data,y},NcBf16Args{n,k,M,fp32},3,order);
    add_projection();
    return;
  }
  if (bits == 16 && n%32) {
    if (k != D || n%4) mtl::die("raw projection shape");
    run(nc_raw_pf,grid((n+23)/24,(M+31)/32),128,{input,w.data,y},NcRawArgs{n,M},3);
    add_projection();
    return;
  }
  if (bits != 16 && w.aux.bytes != elems/32) mtl::die("missing exact MX scales");
  Buffer x = packed ? input : frag(input,k,bits!=16,down ? TOP_K : 1);
  if (M > MAXM && w.pf_codes) {
    Raw xs = prepared.b ? prepared : quant_mx_pf(x,k);
    if (pprof_detail && rec.prof) {
      if (name.find(".mqa.") != string::npos) op_label_override = "mmp_dsa";
      else if (name.find("shared_") != string::npos)
        op_label_override = n == D ? "mmp_shared_w2" : "mmp_shared_w1";
      else op_label_override = n == D ? "mmp_dense_w2" : "mmp_dense_w1";
    }
    run(dense_epi ? nc_pf_i8_relu : nc_pf_i8_float,grid(n/32,(M+127)/128),256,
        {xs.b,w.pf_codes,w.pf_scales,y,xs},NcBf16Args{n,k,M,uint32_t(!dense_epi)},5,
        prepared.b ? order : Joined);
    add_projection();
    return;
  }
  if (bits == 80 && M <= MAXM) {
    if (n%32 || k%32) mtl::die("invalid MXFP8 decode layout");
    if (M == 1)
      run(nc_mxfp8_mm_m1,grid(mx_lut_pipe ? n/16 : n/8),mx_lut_pipe ? 128 : 64,{x,w.data,w.aux,y},NcMxArgs{n,k,M},4,order);
    else {
      const auto kernel = M == 13 ? nc_mxfp8_mm_thirteen : use_rows8 ? nc_mxfp8_mm_rows8 : tile == 8 ? nc_mxfp8_mm_eight : tile == 6 ? nc_mxfp8_mm_six :
                          tile == 5 ? nc_mxfp8_mm_five : nc_mxfp8_mm;
      run(kernel,grid(n/16, use_rows8 ? rows8_tiles : (M+tile-1)/tile),128,{x,w.data,w.aux,y},NcMxArgs{n,k,M},4,order);
    }
    add_projection();
    return;
  }
  if (grouped && M == 1) {
    static_assert(LATENT % 256 == 0 && EXPERT_H % 256 == 0); // Two 128-wide K steps per loop.
    static const bool innov = dankattn::env_b_alias("DANKATTN_NC_MOE_DEC_INNOV","NC_MOE_DEC_INNOV",true);
    const auto kernel = innov
        ? (down ? nc_mxfp4_moe_single_pipe : nc_mxfp4_moe_single_relu_frag_pipe)
        : (down ? nc_mxfp4_moe_single : nc_mxfp4_moe_single_relu_frag);
    run(kernel,grid(n/32,TOP_K),128,
        {w.data,w.aux,x,y,tmp("slots")},NcMx4Args{n,k,down,M},5,order);
    return;
  }
  if (grouped && M <= MAXM) {
    NcMx4Args a{n,k,down,M};
    auto e = bind(down ? nc_mxfp4_moe_mm : nc_mxfp4_moe_mm_relu_frag,
                  {w.data,w.aux,x,y,tmp("slots"),tmp("roff"),
                   tmp("rcnt"),tmp("rlist"),tmp("wtile")},&a,sizeof(a),9,order);
    [e dispatchThreadgroupsWithIndirectBuffer:tmp("ind") indirectBufferOffset:(down?12:0)
                         threadsPerThreadgroup:grid(128)];
    return;
  }
  bool use_mmp = !grouped && M > MAXM;
  if ((grouped || use_mmp) && (k%128 || n%(grouped ? 128 : 64))) mtl::die("incomplete prefill tile");
  string pkey = (use_mmp ? "mmp" : "mm") + std::to_string(bits);
  if (fp32) pkey += "_fp32";
  const uint32_t ch = expert_chunks(M);
  if (grouped && M > MAXM) pkey += "_prefill" + std::to_string(ch);
  const bool fused = grouped && !down && M > MAXM && fuse_w1;
  if (dense_epi) pkey += "_dense_relu2";
  if (fused) pkey += "_relu2_mxfp8";
  const auto mode = grouped && M > MAXM
      ? mmpg_mode(std::getenv("DANKATTN_NC_MMPG_INNOV"), std::getenv("DANKATTN_NC_MMPG_DEEP"))
      : MmpgMode::Base;
  if (mode == MmpgMode::Deep) pkey += "_deep";
  else if (mode == MmpgMode::Innov) pkey += "_innov";
  auto& p = prefill_pipes[pkey];
  if (!p) {
    std::map<string,string> defs{{"WBITS",std::to_string(bits)},{"GS","32"},{"EPI","0"}};
    if (grouped) {
      defs.insert({{"GROUPED","1"},{"MMP_CH",std::to_string(ch)},{"MMP_NF","4"},{"MMP_FAST","1"}});
      if (M > MAXM) defs.emplace("MMPG_DOUBLE_X","1");
      if (mode == MmpgMode::Deep) defs.emplace("NC_MMPG_DEEP","1");
      else if (mode == MmpgMode::Innov) defs.emplace("NC_MMPG_INNOV","1");
      if (fused) defs.emplace("NC_RELU2_MXFP8_EPI","1");
    } else if (use_mmp) defs.insert({{"MMP_CH","8"},{"MMP_NF","2"},{"MMP_FAST","1"}});
    if (dense_epi) defs.emplace("NC_RELU2_MXFP8_EPI","1");
    if (grouped || use_mmp) defs.emplace("NC_PREFILL","1");
    p = m.C.pipe(operands(mm_src,bits,use_mmp,fp32),grouped?"mmpg":use_mmp?"mmp":"mm2",defs);
  }
  MmArgs a;
  a.N=n; a.K=k; a.M=M;
  // Fixed partitions for a given weight, with a separate ordered join.
  a.ksplit = grouped || use_mmp || n == VOCAB ? 1 : 4;
  a.psplit = MAXM*n;
  a.red = a.ksplit > 1 ? 1 : 0;
  a.rm = grouped;
  a.ldx = down ? 2 : 0;
  a.wstride = n*k/32;
  a.sstride = n*k/64; // mm2 advances a half* before viewing UE8M0
  Buffer part = tmp("partials",4*MAXM*QKV*4);
  Buffer dummy = tmp("dummy");
  auto dispatch = [&] {
    const char* mm_lbl = grouped ? "mmpg" : use_mmp ? "mmp" : a.red==2 ? "mm2_join" : "mm2";
    if (pprof_detail && rec.prof) {
      if (grouped) mm_lbl = down ? "mmpg_w2" : "mmpg_w1";
      else if (use_mmp) {
        if (name.find("shared_") != string::npos) mm_lbl = (n == D) ? "mmp_shared_w2" : "mmp_shared_w1";
        else if (name.find("gate") != string::npos) mm_lbl = "mmp_router";
        else if (name.find("index") != string::npos || name.find("idx") != string::npos) mm_lbl = "mmp_idx";
        else if (name.find("wq") != string::npos || name.find("wk") != string::npos || name.find("wv") != string::npos || name.find("wo") != string::npos) mm_lbl = "mmp_dsa";
        else mm_lbl = (n == D) ? "mmp_dense_w2" : "mmp_dense_w1";
      }
    }
    auto e = rec.op(mm_lbl,order==Joined || a.red==2);
    last = pso_count;
    [e setComputePipelineState:p];
    id<MTLBuffer> b[16] = {w.data.b, bits==16 ? dummy : w.aux.b, x, part, y, nil,
      tmp("slots"),tmp("nslots"),dummy,dummy,dummy,dummy,tmp("roff"),tmp("rcnt"),tmp("rlist"),tmp("wtile")};
    NSUInteger offsets[16] = {w.data.off, bits==16 ? 0 : w.aux.off};
    m.gpu.bind_baked(b,offsets,16,5,&a,sizeof a);
    if (grouped) {
      [e dispatchThreadgroupsWithIndirectBuffer:tmp("ind") indirectBufferOffset:(down?12:0)
                           threadsPerThreadgroup:grid(128)];
    } else if (use_mmp) {
      [e dispatchThreadgroups:grid((n+63)/64,(M+127)/128) threadsPerThreadgroup:grid(256)];
    } else {
      [e setThreadgroupMemoryLength:16 atIndex:0];
      [e dispatchThreadgroups:grid(n/128,a.red==1?a.ksplit:1) threadsPerThreadgroup:grid(128)];
    }
  };
  dispatch();
  if (a.ksplit > 1) { a.red=2; dispatch(); }
  add_projection();
}

void Model::Impl::dense(const string& p, Buffer x, Buffer y, uint32_t h, Buffer mx, Order order) {
  auto a = tmp("dense",PFM*DENSE_H*4);
  Order w1_order = order;
  if (lora_enabled_here()) {
    const string in_key = p + "in";
    if (lora_has_weight(in_key)) {
      apply_lora(in_key, D, D, x, x);
      mx = nil; // Re-quantize from the LoRA-adjusted input.
      w1_order = Joined;
    }
  }
  // Fused W1 writes BF16 fragments into dense, leaving its input scratch intact.
  const bool fused = M > MAXM && fuse_dense &&
      (!lora_enabled_here() || (!lora_has_weight(p+"w1") && !lora_has_weight(p+"w2")));
  mm(p+"w1",80,h,D,mx ? mx : x,a,mx != nil,false,w1_order,fused,{},x);
  mm(p+"w2",80,D,h,fused ? a : relu_frag(a,h,false),y,true,false,Joined,false,{},fused ? nil : a,true);
}

void Model::Impl::route_scores(const string& p, Buffer shortcut) {
  static_assert(MAXM == 16 && EXPERTS == 512 && TOP_K == 10);
  auto g = raw(p+"gate",EXPERTS*D);
  auto r = tmp("router",PFM*EXPERTS*4);
  if (M == 1) {
    run(nc_moe_router_scores,grid(EXPERTS,1),32,{shortcut,g,r});
  } else if (M == 5) {
    run(nc_moe_router_scores_five,grid(EXPERTS,1),32,{shortcut,g,r});
  } else {
    run(nc_moe_router_scores_multi,grid(EXPERTS,(M+3)/4),32,{shortcut,g,r},M,3);
  }
  if (lora_router) apply_lora(p+"gate", EXPERTS, D, shortcut, r);
}

void Model::Impl::route_plan(const string& p, Order order) {
  auto logits=tmp("router",PFM*EXPERTS*4), prob=tmp("prob"), cidx=tmp("cidx");
  auto bias=raw(p+"router_biases",EXPERTS,32);
  if (M == 1) {
    run(nc_moe_router_top10_single,grid(1),32,{logits,bias,prob,tmp("slots")},0u,-1,order);
  } else {
    // Small-batch planning and both projections share nc_mx4_tile_rows in Metal.
    run(nc_moe_router_top10_plan,grid(1),512,
        {logits,bias,prob,tmp("slots"),tmp("roff"),tmp("rcnt"),tmp("rlist"),cidx,tmp("wtile"),tmp("ind")},
        NcPlanArgs{M,TOP_K,EXPERTS,0,EXPERT_H/32,LATENT/32},10,order);
  }
}

std::pair<Buffer,Buffer> Model::Impl::moe(const string& p, Buffer shortcut, Buffer x, Buffer packed, Buffer mx) {
  auto lat=tmp("latent");
  const bool pair = M > MAXM && packed && overlap_enabled && !rec.prof;
  if (M > MAXM) {
    auto logits=tmp("router",PFM*EXPERTS*4), prob=tmp("prob"), cidx=tmp("cidx");
    auto bias=raw(p+"router_biases",EXPERTS,32);
    auto ids=tmp("top");
    mm(p+"gate",16,EXPERTS,D,packed ? packed : shortcut,logits,packed != nil);
    if (pair) mm(p+"down_proj",weights.at(p+"down_proj").bits,LATENT,D,packed,lat,true,false,Independent);
    run(nc_moe_router_top10,grid(M),512,{logits,bias,ids,prob});
    run(nc_moe_plan_lists,grid(1),512,{ids,tmp("slots"),tmp("nslots"),tmp("roff"),tmp("rcnt"),
        tmp("rlist"),cidx,Buffer(nil),tmp("wtile"),tmp("ind")},
        NcPlanArgs{M,TOP_K,EXPERTS,16*expert_chunks(M),EXPERT_H/128,LATENT/128},7);
  } else {
    route_scores(p,shortcut);
    route_plan(p);
  }
  auto h=tmp("expert_h",max_elems*sizeof(float));
  auto z=tmp("expert_z",PFM*TOP_K*LATENT*4);
  const bool use_mmp = M > MAXM;
  if (!pair) mm(p+"down_proj",weights.at(p+"down_proj").bits,LATENT,D,use_mmp && packed ? packed : shortcut,lat,use_mmp && packed != nil);
  mm(p+"experts_w1",41,EXPERT_H,LATENT,lat,h);
  // Decode and fused prefill write W2 fragments into expert_h. W1 still reads tmp("frag").
  if (use_mmp && !fuse_w1) h=relu_frag(h,EXPERT_H,true);
  mm(p+"experts_w2",41,LATENT,EXPERT_H,h,z,true,true);
  return finish_moe(p,x,mx,Joined);
}

Buffer Model::Impl::combine_moe(const string& p, Order order) {
  const bool use_mmp = M > MAXM;
  auto z=tmp("expert_z",PFM*TOP_K*LATENT*4), combined=tmp("combined");
  if (M == 1 && combine_stripe) {
    run(nc_stripe_combine,grid(1),256,{z,tmp("prob"),raw(p+"expert_norm",LATENT),combined},0,-1,order);
    return combined;
  }
  run(nc_moe_combine_rmsnorm,grid(M),256,{z,tmp("cidx"),tmp("prob"),raw(p+"expert_norm",LATENT),combined},
      std::array<uint32_t,2>{uint32_t(use_mmp),uint32_t(M == 1)},5,order);
  return combined;
}

std::pair<Buffer,Buffer> Model::Impl::finish_moe(const string& p, Buffer x, Buffer mx, Order order) {
  // When W2 ran alongside GDP output, the FFN read joins both. Combine
  // can share its barrier. Prefill can independently pair up and shared
  // W1 because their packed inputs live in separate buffers.
  const bool use_mmp = M > MAXM;
  auto combined=combine_moe(p,order);
  auto routed=tmp("routed"), shared=tmp("shared");
  mm(p+"up_proj",weights.at(p+"up_proj").bits,D,LATENT,combined,routed,use_mmp);
  const bool pair = use_mmp && mx && overlap_enabled && !rec.prof;
  dense(p+"shared_",x,shared,SHARED_H,mx,pair ? Independent : order);
  return {routed,shared};
}

// The preceding GDP recurrence or DSA attention joined all projections.
// Top10 only touches router/top/prob. The joined latent pack retires both
// siblings and can share its barrier with the disjoint list/indirect writes.
static Buffer prefill_expert_w1(Model::Impl& net, const string& route) {
  const uint32_t rows=net.M;
  auto ids=net.tmp("top"), h=net.tmp("expert_h",net.max_elems*sizeof(float));
  net.run(net.nc_moe_router_top10,grid(rows),512,
          {net.tmp("router",PFM*EXPERTS*4),net.raw(route+"router_biases",EXPERTS,32),ids,net.tmp("prob")},
          0u,-1,net.Independent);
  auto input=net.frag(net.tmp("latent"),LATENT,true);
  net.run(net.nc_moe_plan_lists,grid(1),512,
          {ids,net.tmp("slots"),net.tmp("nslots"),net.tmp("roff"),net.tmp("rcnt"),
           net.tmp("rlist"),net.tmp("cidx"),Buffer(nil),net.tmp("wtile"),net.tmp("ind")},
          NcPlanArgs{rows,TOP_K,EXPERTS,16*expert_chunks(rows),EXPERT_H/128,LATENT/128},7,net.Independent);
  net.mm(route+"experts_w1",41,EXPERT_H,LATENT,input,h,true);
  return h;
}

// GDP BF16/W8 already has packed output in ogate. For MX, the joined
// output pack can reuse W1's frag before fused W2 reads expert_h. Unfused
// W2 itself consumes frag, so serialize the MX pack and wo in that case.
static void prefill_expert_output(Model::Impl& net, const string& route, Buffer h,
                                  const string& wo, uint32_t bits, uint32_t k, Buffer f, Buffer y) {
  const bool mx = bits == pack::MXFP8;
  Buffer raw_x = mx ? f : nil;
  if (!net.fuse_w1) h=net.relu_frag(h,EXPERT_H,true);
  else if (mx) f=net.frag(f,k,true);
  net.mm(route+"experts_w2",41,LATENT,EXPERT_H,h,net.tmp("expert_z",PFM*TOP_K*LATENT*4),true,true);
  const bool packed = !mx || net.fuse_w1;
  net.mm(wo,bits,D,k,f,y,packed,false,packed ? net.Independent : net.Joined,false,{},raw_x);
}

void Model::Impl::gdp(const string& p, Buffer x, Buffer packed, Buffer mx, Buffer y, uint32_t cache, bool pf,
                      const string& route) {
  // Decode reads the pre-mixer residual. Pair router/down with
  // GDP projections, plan/quant with conv, W1 with recurrence and W2
  // with output. W1 consumes frag before the shared expert reuses it.
  const bool overlap = !route.empty() && M <= MAXM;
  const bool routed_pf = !route.empty() && M > MAXM;
  const Order order = route.empty() ? Joined : Independent;
  // W8 shares BF16 inputs. Only MXFP8 needs wide_frag in decode or
  // a separate activation pack in prefill.
  const bool quant = gdp_bits == pack::MXFP8;
  Buffer mix_in = quant ? (mx ? mx : frag(x,D,true)) : (packed ? packed : x);
  const bool prepacked = quant || packed != nil;
  Buffer latent=nil, input=nil, h=nil;
  if (overlap) {
    latent=tmp("latent");
    h=tmp("expert_h",PFM*TOP_K*EXPERT_H*4);
    route_scores(route,tmp("shortcut"));
    mm(route+"down_proj",weights.at(route+"down_proj").bits,LATENT,D,tmp("shortcut"),latent,false,false,Independent);
  }
  // During prefix capture only MAXM rows are live. The tape fits in the
  // same tracked prefill allocation already charged to scratch_bytes and
  // the wired limit. Another forward invalidates prefixes before reuse.
  static_assert(NC_GDP_TAPE_OFFSET == MAXM*QKV && CONV_K == 4);
  static_assert(N_GDP*NC_GDP_TAPE_ROWS*sizeof(NcGdpTapeRow) <= (PFM-MAXM)*QKV*4);
  auto qkv=tmp("qkv",PFM*QKV*4), mixed=tmp("mixed",PFM*QKV*4);
  auto gate=tmp("gate"), decay=tmp("decay"), beta_l=tmp("beta_l");
  auto g=tmp("g"), beta=tmp("beta"), f=tmp("ogate");
  const bool use_mmp = M > MAXM;
  // Both projections read the same INT8 rows in mixed. Join the quantizer
  // before the first read and both readers before convolution reuses mixed.
  Raw mix_i8;
  if (use_mmp && gdp_bits == pack::W8 && w8_i8) mix_i8=quant_w8_pf(mix_in,D);
  mm(p+"wqkv",gdp_bits,QKV,D,mix_in,qkv,prepacked,false,mix_i8.b ? Joined : order,false,mix_i8,quant ? x : nil);
  const bool parallel_pf = overlap_enabled && use_mmp && packed && !rec.prof;
  mm(p+"wo_gate",gdp_bits,O_GATE,D,mix_in,gate,prepacked,false,
     parallel_pf ? Independent : order,false,mix_i8,quant ? x : nil);
  auto projection = [&](const char* name, uint32_t n) {
    auto& w = weight(p+name,n*D,16);
    if (w.n != n || w.k != D || w.experts != 1) mtl::die("wrong GDP projection shape");
    return w.data;
  };
  // The fused scalar gate consumes weights directly. A gate adapter must
  // instead update the projection before softplus and sigmoid.
  const bool gate_adapter = lora_gdp_gates && lora_enabled_here() &&
                            (lora_has_weight(p+"w_decay") || lora_has_weight(p+"w_beta"));
  const bool fused = !gate_adapter && !pf && (M == 1 || (gdp_fuse_m && M == 2));
  if (use_mmp && packed) {
    static_assert(GDP_HEADS == 24 && K_HH == 3 && D == 3072);
    run(nc_raw_gdp_pf,grid(3,(M+63)/64),128,
        {packed,projection("w_decay",24),projection("w_beta",72),decay,beta_l},M,5,parallel_pf ? Independent : Joined);
    if (gate_adapter) {
      apply_lora(p+"w_decay", GDP_HEADS, D, packed, decay, false, LoraInput::Bf16Frag);
      apply_lora(p+"w_beta", GDP_HEADS*K_HH, D, packed, beta_l, false, LoraInput::Bf16Frag);
    }
  } else if (!fused) {
    mm(p+"w_decay",16,GDP_HEADS,D,x,decay,false,false,order);
    mm(p+"w_beta",16,GDP_HEADS*K_HH,D,x,beta_l,false,false,order);
  }
  NcGdpArgs a{M,read_base+cache,m.pos,write_base+cache,prefixes ? ng : 0u};
  if (!pf && !use_mmp) {
    static_assert(MAXM == NC_GDP_MAXM && DK == 128 && DV == 64 && K_HH == 3 && GDP_HEADS == 24);
    run(nc_gdp_conv_silu_gates,grid(QKV/128+(fused ? 96 : M)),32,
        {qkv,raw(p+"qkv_conv",QKV*CONV_K),slot.conv,mixed,
         fused ? Arg(projection("w_decay",GDP_HEADS)) : Arg(decay),
         fused ? Arg(projection("w_beta",GDP_HEADS*K_HH)) : Arg(beta_l),
         raw(p+"a_log",GDP_HEADS,32),raw(p+"dt_bias",GDP_HEADS,32),g,beta,x},a,11);
    if (overlap) {
      route_plan(route,Independent);
      input=frag(latent,LATENT,true,1,Independent);
    }
    run(prefixes && M > NC_GDP_PREFIXES + 1 ? nc_gdp_decode_step_ogate_tape : nc_gdp_decode_step_ogate,
        grid(GDP_HEADS),1024,{mixed,g,beta,slot.state,gate,raw(p+"o_norm",O_GATE),f},a,7);
    if (overlap) {
      mm(route+"experts_w1",41,EXPERT_H,LATENT,input,h,true,false,Independent);
    }
  } else {
    auto o=tmp("gdp_o");
    const bool compact = use_mmp && gdp_bits == pack::W8;
    const NcGdpConvArgs conv_args{a,compact};
    if (pf) {
      static_assert(QKV % 128 == 0 && NC_CONV_TILE >= 3);
      const auto conv_grid = grid(QKV/128+NC_CONV_TILE,(M+NC_CONV_TILE-1)/NC_CONV_TILE);
      // Reuse mixed as BF16 scratch and g as [scale, beta0, beta1, beta2].
      run(nc_gdp_conv_silu_gates_pf,conv_grid,32,
          {qkv,raw(p+"qkv_conv",QKV*CONV_K),slot.conv,mixed,decay,beta_l,
           raw(p+"a_log",GDP_HEADS,32),raw(p+"dt_bias",GDP_HEADS,32),g},conv_args,9);
      const bool wave = use_mmp && gdp_wave;
      run(wave ? nc_gdp_wave : nc_gdp_prefill_chunk,grid(GDP_HEADS,wave ? gdp_wave->groups() : 8),wave ? gdp_wave->threads() : 128,
          {mixed,g,slot.state,o},a,4);
    } else {
      if (use_mmp && (compact || read_base == write_base)) {
        const auto conv_grid = grid(QKV/128,(M+NC_CONV_TILE-1)/NC_CONV_TILE);
        run(nc_gdp_conv_silu_pf,conv_grid,32,{qkv,raw(p+"qkv_conv",QKV*CONV_K),slot.conv,mixed},conv_args,4);
      } else {
        run(nc_gdp_conv_silu,grid(QKV/256),256,{qkv,raw(p+"qkv_conv",QKV*CONV_K),slot.conv,mixed},a,4);
      }
      run(nc_gdp_prep_gates,grid(GDP_HEADS,M),128,{mixed,decay,beta_l,raw(p+"a_log",GDP_HEADS,32),
          raw(p+"dt_bias",GDP_HEADS,32),g,beta},a,7);
      run(nc_gdp_decode_step,grid(GDP_HEADS,16),128,{mixed,g,beta,slot.state,o},a,5);
    }
    // Grouped dispatches stay Joined. Ogate reads o/gate and writes
    // ogate alongside W1. W2 joins both before wo consumes ogate.
    if (routed_pf) h=prefill_expert_w1(*this,route);
    run(nc_gdp_ogate_norm,grid(GDP_HEADS,M),32,{o,gate,raw(p+"o_norm",O_GATE),f},
        NcGdpNormArgs{use_mmp && !quant,pf && use_mmp,compact},4,routed_pf ? Independent : Joined);
    if (routed_pf) return prefill_expert_output(*this,route,h,p+"wo",gdp_bits,O_GATE,f,y);
  }
  // Joined pack retires routed W1's latent frag. W2 reads expert_h,
  // so it can still run independently alongside wo.
  mm(p+"wo",gdp_bits,D,O_GATE,quant ? frag(f,O_GATE,true) : f,y,use_mmp || quant,false,Joined,false,{},quant ? f : nil);
  if (overlap) {
    mm(route+"experts_w2",41,LATENT,EXPERT_H,h,tmp("expert_z",PFM*TOP_K*LATENT*4),true,true,Independent);
  }
}

void Model::Impl::attention(const string& p, Buffer x, Buffer y, KV& kv, uint32_t pos, bool fp8, bool pf, Buffer packed, Buffer mx,
                            bool cache_only, const string& route, uint32_t kv_base, uint32_t dsa_layer) {
  (void)kv_base;
  const bool overlap = !route.empty() && M <= MAXM;
  const uint32_t pt_lane = lanes.empty() ? 0u : active_lane;
  Arg pt_arg = pt_lane ? Arg(Raw{page_table, size_t(pt_lane) * NC_MAX_PAGES * sizeof(uint32_t), 0}) : Arg(page_table);
  Arg kv_k = Arg(kv.k);
  Arg kv_v = Arg(kv.v);
  Arg kv_sk = Arg(kv.sk);
  Arg kv_sv = Arg(kv.sv);
  Arg kv_idx = Arg(kv.index);
  Arg kv_isc = Arg(kv.scale);
  Buffer latent=nil, input=nil, h=nil, combined=nil;
  if (overlap) {
    // Trunk decode supplies Q/K/V in wide_frag. Router and down only read shortcut.
    latent=tmp("latent");
    route_scores(route,tmp("shortcut"));
    mm(route+"down_proj",weights.at(route+"down_proj").bits,LATENT,D,tmp("shortcut"),latent,false,false,Independent);
  }
  auto q=tmp("q",PFM*4096*4), k=tmp("k"), v=tmp("v"), o=tmp("o",PFM*4096*4);
  auto f=mx ? mx : frag(x,D,true);
  Raw qkv_i8;
  if (dsa_i8 && M > MAXM && p != "mtp.") qkv_i8=quant_mx_pf(f,D);
  auto project=[&](const char* suffix,uint32_t n,Buffer out,Order order) {
    mm(p+suffix,80,n,D,f,out,true,false,order,false,qkv_i8,x);
  };
  if (!cache_only) project("mqa.wq",4096,q,(qkv_i8.b || route.empty()) ? Joined : Independent);
  const Order kv_order = overlap_enabled && M > MAXM && !rec.prof ? Independent : Joined;
  project("mqa.wk",256,k,cache_only ? Joined : kv_order);
  if (overlap) route_plan(route,Independent);
  project("mqa.wv",256,v,kv_order);
  NcDsaArgs a{pos,uint32_t(fp8)};
  if (fp8) run(nc_kv_store_fp8,grid(M,4),32,{k,v,kv_k,kv_v,kv_sk,kv_sv,pt_arg},a,7);
  else run(nc_kv_store_bf16,grid(M),256,{k,v,kv_k,kv_v,pt_arg},a,5);

  string i=p+"idx.";
  auto qi=tmp("qi"), ki=tmp("ki"), wi=tmp("wi"), norm=tmp("norm");
  auto q8=tmp("q8"), qs=tmp("qs");
  auto sel = (dsa_locality && !pf && M == 1 && dsa_layer < N_DSA && dsa_loc_sel[dsa_layer])
                 ? dsa_loc_sel[dsa_layer]
                 : tmp("selected");
  // Index keys survive for future queries. Queries are local to this step
  // and only used when attention actually selects a sparse subset.
  const bool select = !cache_only && pos+M > INDEX_TOPK;
  if (select) {
    run(nc_layernorm_f32,grid(M),128,{x,raw(i+"q_in_norm_w",D),raw(i+"q_in_norm_b",D),norm},NcNormArgs{D},4);
    mm(i+"wq_b",80,512,D,norm,qi);
  }
  const bool use_mmp = M > MAXM;
  mm(i+"wk",16,128,D,use_mmp && packed ? packed : x,ki,use_mmp && packed != nil);
  // Joined idx.wk retires idx.wq_b's implicit frag/codes/scales pack.
  // All remaining attention projections use direct BF16 or prepacked inputs.
  if (overlap) input=frag(latent,LATENT,true,1,Independent);
  run(nc_layernorm_f32,grid(M),128,{ki,raw(i+"k_norm_w",128),raw(i+"k_norm_b",128),norm},NcNormArgs{128},4);
  if (!select) {
    run(nc_idx_key_store,grid(M),32,{norm,kv_idx,kv_isc,pt_arg},a,4);
    if (cache_only) return;
  } else {
    run(nc_idx_fp8_quant_store,grid(M),32,{qi,norm,q8,kv_idx,qs,kv_isc,pt_arg},a,7);
    mm(i+"weights_proj",16,4,D,x,wi);
    const uint32_t width = pos+M;
    const uint32_t parts = M <= MAXM && width > 4096 ? 32 : 4;
    // Compact only up to half a row, so scores and IDs share one extra row.
    const uint32_t stride = score_stride(width,parts);
    const uint32_t rows = score_batch_rows(score_slab_bytes,stride,M);
    Args args{q8,kv_idx,qs,kv_isc,wi,sel,tmp("scores",score_slab_bytes),pt_arg};
    for (uint32_t first=0; first<M; first+=rows) {
      const uint32_t count = std::min(rows,M-first);
      NcIndexArgs ia{pos,first,stride,width,count,parts};
      const uint32_t keys = pos+first+count;
      if (keys > INDEX_TOPK) {
        // A short final slab of a prefill must use the same MPP reduction.
        if (M <= MAXM) {
          static_assert(NC_PAGE_SIZE % 16 == 0);
          run(nc_idx_scores_small,grid((keys + (count == 1 ? 127u : 31u)) /
                                       (count == 1 ? 128u : 32u)),256,args,ia,8);
        }
        else {
          static_assert(NC_IDX_SG == 4 && NC_IDX_BQ == 16 && NC_IDX_BK == 32);
          run(nc_idx_scores,grid((keys+NC_IDX_TILE_K-1)/NC_IDX_TILE_K,(count+NC_IDX_BQ-1)/NC_IDX_BQ),
              32*NC_IDX_SG,args,ia,8);
        }
        run(nc_idx_hist,grid(parts,count),256,args,ia,8);
        run(nc_idx_cut,grid(count),256,args,ia,8);
        run(nc_idx_compact,grid(parts,count),256,args,ia,8);
      }
      run(nc_idx_score_topk2048,grid(count),count <= MAXM ? 1024 : 256,args,ia,8);
    }
  }
  // Pair W1 with top-k (key store for short contexts), W2 with decode,
  // combine with merge and up with output. Each attention step joins the last pair.
  if (overlap) {
    h=tmp("expert_h",PFM*TOP_K*EXPERT_H*4);
    mm(route+"experts_w1",41,EXPERT_H,LATENT,input,h,true,false,Independent);
  }
  const bool merged = M <= MAXM;
  const string wo = p+"mqa.wo";
  Buffer raw_o = nil;
  if (!merged) {
    static_assert(Q_HEADS == 16 && KV_HEADS == 1 && HEAD_DIM == 256 && FP8_GROUP == 128);
    run(nc_dsa_prefill,grid(M),128,{q,kv_k,kv_v,kv_sk,kv_sv,sel,o,pt_arg},a,8);
  } else {
    auto part=tmp("attn_part",MAXM*NC_PART_FLOATS*4);
    run(nc_dsa_decode,grid(M,Q_HEADS/2,ASPLIT),256,{q,kv_k,kv_v,kv_sk,kv_sv,sel,part,pt_arg},a,8);
    if (overlap)
      mm(route+"experts_w2",41,LATENT,EXPERT_H,h,tmp("expert_z",PFM*TOP_K*LATENT*4),true,true,Independent);
    raw_o=merge_attention(wo,part,o,q);
    if (overlap) combined=combine_moe(route,Independent);
  }
  if (!merged && !route.empty()) {
    h=prefill_expert_w1(*this,route);
    return prefill_expert_output(*this,route,h,wo,80,4096,o,y);
  }
  mm(wo,80,D,4096,o,y,merged,false,Joined,false,{},raw_o);
  if (overlap) mm(route+"up_proj",weights.at(route+"up_proj").bits,D,LATENT,combined,tmp("routed"),false,false,Independent);
}

void Model::Impl::gdp_lanes(const string& p, Buffer x, Buffer mx, Buffer y, const string& route, NcGdpLanesArgs& ga, bool v2) {
  const bool overlap = !route.empty();
  const Order order = route.empty() ? Joined : Independent;
  const bool quant = gdp_bits == pack::MXFP8;
  Buffer mix_in = quant ? (mx ? mx : frag(x,D,true)) : x;
  Buffer latent=nil, input=nil, h=nil;
  if (overlap) {
    latent=tmp("latent");
    h=tmp("expert_h",PFM*TOP_K*EXPERT_H*4);
    route_scores(route,tmp("shortcut"));
    mm(route+"down_proj",weights.at(route+"down_proj").bits,LATENT,D,tmp("shortcut"),latent,false,false,Independent);
  }
  auto qkv=tmp("qkv",PFM*QKV*4), mixed=tmp("mixed",PFM*QKV*4);
  auto gate=tmp("gate"), decay=tmp("decay"), beta_l=tmp("beta_l");
  auto g=tmp("g"), beta=tmp("beta"), f=tmp("ogate");
  mm(p+"wqkv",gdp_bits,QKV,D,mix_in,qkv,quant,false,order,false,{},x);
  mm(p+"wo_gate",gdp_bits,O_GATE,D,mix_in,gate,quant,false,order,false,{},x);
  mm(p+"w_decay",16,GDP_HEADS,D,x,decay,false,false,order);
  mm(p+"w_beta",16,GDP_HEADS*K_HH,D,x,beta_l,false,false,order);
  run(v2 ? nc_gdp_conv_silu_gates_lanes_v2 : nc_gdp_conv_silu_gates_lanes,
      grid(QKV/128+(v2 ? ga.max_width : 1),ga.B),32,
      {qkv,raw(p+"qkv_conv",QKV*CONV_K),slot.conv,mixed,decay,beta_l,
       raw(p+"a_log",GDP_HEADS,32),raw(p+"dt_bias",GDP_HEADS,32),g,beta},ga,10);
  if (overlap) {
    route_plan(route,Independent);
    input=frag(latent,LATENT,true,1,Independent);
  }
  run(v2 ? nc_gdp_decode_step_ogate_lanes_v2 : nc_gdp_decode_step_ogate_lanes,
      grid(GDP_HEADS,ga.B),1024,
      {mixed,g,beta,slot.state,gate,raw(p+"o_norm",O_GATE),f},ga,7);
  if (overlap) {
    mm(route+"experts_w1",41,EXPERT_H,LATENT,input,h,true,false,Independent);
  }
  mm(p+"wo",gdp_bits,D,O_GATE,quant ? frag(f,O_GATE,true) : f,y,quant,false,Joined,false,{},f);
  if (overlap) {
    mm(route+"experts_w2",41,LATENT,EXPERT_H,h,tmp("expert_z",PFM*TOP_K*LATENT*4),true,true,Independent);
  }
}

void Model::Impl::attention_lanes(const string& p, Buffer x, Buffer y, KV& kv, Buffer mx, const string& route,
                                  const NcDsaLanesArgs& da, bool any_select, uint32_t max_keys) {
  const bool overlap = !route.empty();
  Buffer latent=nil, input=nil, h=nil, combined=nil;
  if (overlap) {
    latent=tmp("latent");
    route_scores(route,tmp("shortcut"));
    mm(route+"down_proj",weights.at(route+"down_proj").bits,LATENT,D,tmp("shortcut"),latent,false,false,Independent);
  }
  auto q=tmp("q",PFM*4096*4), k=tmp("k"), v=tmp("v"), o=tmp("o",PFM*4096*4);
  auto f=mx ? mx : frag(x,D,true);
  mm(p+"mqa.wq",80,4096,D,f,q,true,false,route.empty() ? Joined : Independent,false,{},x);
  mm(p+"mqa.wk",80,256,D,f,k,true,false,Joined,false,{},x);
  if (overlap) route_plan(route,Independent);
  mm(p+"mqa.wv",80,256,D,f,v,true,false,Joined,false,{},x);
  if (da.fp8) run(nc_kv_store_fp8_lanes,grid(da.B,4),32,{k,v,kv.k,kv.v,kv.sk,kv.sv,page_table},da,7);
  else run(nc_kv_store_bf16_lanes,grid(da.B),256,{k,v,kv.k,kv.v,page_table},da,5);

  string i=p+"idx.";
  auto qi=tmp("qi"), ki=tmp("ki"), wi=tmp("wi"), norm=tmp("norm");
  auto q8=tmp("q8"), qs=tmp("qs"), sel=tmp("selected");
  if (any_select) {
    run(nc_layernorm_f32,grid(M),128,{x,raw(i+"q_in_norm_w",D),raw(i+"q_in_norm_b",D),norm},NcNormArgs{D},4);
    mm(i+"wq_b",80,512,D,norm,qi);
  }
  mm(i+"wk",16,128,D,x,ki,false);
  if (overlap) input=frag(latent,LATENT,true,1,Independent);
  run(nc_layernorm_f32,grid(M),128,{ki,raw(i+"k_norm_w",128),raw(i+"k_norm_b",128),norm},NcNormArgs{128},4);
  if (!any_select) {
    run(nc_idx_key_store_lanes,grid(da.B),32,{norm,kv.index,kv.scale,page_table},da,4);
  } else {
    run(nc_idx_fp8_quant_store_lanes,grid(da.B),32,{qi,norm,q8,kv.index,qs,kv.scale,page_table},da,7);
    mm(i+"weights_proj",16,4,D,x,wi);
    Args args{q8,kv.index,qs,kv.scale,wi,sel,tmp("scores",score_slab_bytes),page_table};
    bool paired = pair_index && da.B >= 4 && da.B % 2 == 0;
    for (uint32_t i = 0; paired && i < da.B; i += 2)
      paired = da.lanes[i].lane_id == da.lanes[i+1].lane_id &&
               da.lanes[i].pos + 1 == da.lanes[i+1].pos;
    // MPP wins for long verification spans sharing a table. Keep independent
    // decode rows and short or uneven batches on their original dispatch.
    bool grouped = index_mpp && da.B >= 2 && da.B % 2 == 0;
    for (uint32_t r = 0; grouped && r < da.B; r += 2) {
      grouped = da.lanes[r].pos >= 131072 && da.lanes[r].lane_id == da.lanes[r+1].lane_id &&
                da.lanes[r].pos + 1 == da.lanes[r+1].pos;
    }
    if (grouped) run(nc_idx_scores_mpp_lanes,grid((max_keys+127)/128,da.B),128,args,da,8);
    else if (paired) run(nc_idx_scores_pair_lanes,grid((max_keys+31)/32,da.B/2),256,args,da,8);
    else if (four_keys) run(nc_idx_scores_four_lanes,grid((max_keys+31)/32,da.B),256,args,da,8);
    else run(nc_idx_scores_small_lanes,grid((max_keys+7)/8,da.B),256,args,da,8);
    run(nc_idx_hist_lanes,grid(da.parts,da.B),256,args,da,8);
    run(nc_idx_cut_lanes,grid(da.B),256,args,da,8);
    run(nc_idx_compact_lanes,grid(da.parts,da.B),256,args,da,8);
    run(nc_idx_score_topk2048_lanes,grid(da.B),1024,args,da,8);
  }
  if (overlap) {
    h=tmp("expert_h",PFM*TOP_K*EXPERT_H*4);
    mm(route+"experts_w1",41,EXPERT_H,LATENT,input,h,true,false,Independent);
  }
  auto part=tmp("attn_part",MAXM*NC_PART_FLOATS*4);
  run(nc_dsa_decode_lanes,grid(da.B,Q_HEADS/2,ASPLIT),256,{q,kv.k,kv.v,kv.sk,kv.sv,sel,part,page_table},da,8);
  if (overlap)
    mm(route+"experts_w2",41,LATENT,EXPERT_H,h,tmp("expert_z",PFM*TOP_K*LATENT*4),true,true,Independent);
  const string wo = p+"mqa.wo";
  Buffer raw_o=merge_attention(wo,part,o,q);
  if (overlap) combined=combine_moe(route,Independent);
  mm(wo,80,D,4096,o,y,true,false,Joined,false,{},raw_o);
  if (overlap) mm(route+"up_proj",weights.at(route+"up_proj").bits,D,LATENT,combined,tmp("routed"),false,false,Independent);
}

void Model::Impl::forward(Rows ids, bool want_logits, bool pf, Buffer greedy, uint32_t next, bool fold) {
  const bool folded = (want_logits || fold) && ids.size() > MAXM;
  if (!lora_think_only || think_chunk(ids) == ids.size())
    return forward_chunk(ids, want_logits, pf, greedy, next, folded);

  // Each forward reuses row zero. Keep all verify rows for sampling and
  // shifted MTP catch-up, but only the final output of a folded prefill.
  const bool keep_rows = ids.size() <= MAXM && next == VOCAB;
  std::vector<float> hidden, logits;
  Tokens winners;
  if (keep_rows) {
    hidden.resize(ids.size() * D);
    if (want_logits) logits.resize(ids.size() * VOCAB);
    if (greedy) winners.resize(ids.size());
  }
  for (size_t i = 0; i < ids.size();) {
    const size_t n = think_chunk(ids.subspan(i));
    const bool last = i + n == ids.size();
    const uint32_t label = !last && next != VOCAB ? ids[i+n] : next;
    forward_chunk(ids.subspan(i, n), want_logits && (!folded || last), pf,
                  folded && !last ? nil : greedy, label, folded && last);
    if (keep_rows) {
      memcpy(hidden.data()+i*D, tmp("hidden").contents, n*D*sizeof(float));
      if (want_logits) memcpy(logits.data()+i*VOCAB, m.logits.contents, n*VOCAB*sizeof(float));
      if (greedy) memcpy(winners.data()+i, greedy.contents, n*sizeof(uint32_t));
    }
    i += n;
  }
  if (keep_rows) {
    memcpy(tmp("hidden").contents, hidden.data(), hidden.size()*sizeof(float));
    if (want_logits) {
      memcpy(m.logits.contents, logits.data(), logits.size()*sizeof(float));
      last_logit_row = uint32_t(ids.size()-1);
    }
    if (greedy) memcpy(greedy.contents, winners.data(), winners.size()*sizeof(uint32_t));
  }
  prefixes = 0;  // A partial commit across dispatches must restore and replay.
}

void Model::Impl::forward_chunk(Rows ids, bool want_logits, bool pf, Buffer greedy, uint32_t next, bool folded) {
  in_prefill = pf;
  // Decoder::feed also processes constrained anchors and forced output spans.
  // Their dispatch shape does not make them part of the input prompt.
  if (pf && lora_decode_only && !lanes.empty()) in_prefill = m.pos < lanes[active_lane].prompt_end;
  batch_lora_masks.fill(0);
  {
    const uint32_t lid = lanes.empty() ? default_lora_slot : lanes[active_lane].lora_id;
    if (lid > 0 && lid < lora_slots.size() && lid < batch_lora_masks.size())
      batch_lora_masks[lid] = 0xFFFFFFFFu;
  }
  if (lora_think_only) lora_think_gate = in_think;
  uint32_t n=uint32_t(ids.size());
  ensure_lane_pages(active_lane, m.pos + n);
  // Only the first forward after save reads and writes different banks.
  static_assert(NC_GDP_PREFIXES == MAX_MTP_DEPTH && NC_GDP_PREFIXES + 1 <= MAXM);
  prefixes = !pf && banks > 2 && read_base != write_base && n <= MAXM ? n-1 : 0;
  auto tokens=tmp("ids"), streams=tmp("streams",PFM*3*D*sizeof(float));
  memcpy(tokens.contents,ids.data(),n*4);
  // Both dispatches read this allocation. Stage the lookahead before begin()
  // so MTP can bind the shifted view without overwriting in-flight target IDs.
  if (next != VOCAB) static_cast<uint32_t*>(tokens.contents)[n]=next;
  begin(n);
  flat(nc_embed_repeat,D,{tokens,raw("embed.weight",size_t(VOCAB)*D),streams},M);
  auto& positions=slot.image_positions;
  auto it=std::lower_bound(positions.begin(),positions.end(),m.pos);
  if (active_lane == 0 && it != positions.end() && *it < m.pos+M) {
    end();
    while (it != positions.end() && *it < m.pos+n) {
      auto src=slot.embeddings.data() + size_t(it-positions.begin())*D;
      auto dst=(float*)streams.contents + (*it-m.pos)*3*D;
      for (uint32_t stream=0;stream<3;++stream)
        memcpy(dst+stream*D,src,D*sizeof(float));
      ++it;
    }
    begin(n);
  }
  // Every mixer/FFN output is followed by a read before its buffer is reused.
  // The first read consumes that write exactly once. MoE shortcuts then
  // read the same committed streams as the mixer, before its own update.
  struct WideWrite {
    Buffer update, shared;
    Raw gain, retention;
  } pending{};
  auto write = [&](const string& p, Buffer y, Buffer shared=nil) {
    auto gain=raw(p+"write_logit",3,32), retention=raw(p+"ret_logit",3,32);
    pending={y,shared,gain,retention};
  };
  auto read = [&](const string& p, Buffer x, Buffer packed=nil, Buffer mx=nil, bool keep_x=true) {
    auto logits=raw(p+"read_logit",3,32), norm=raw(p+"norm",D);
    if (pending.update) {
      std::array<uint32_t,2> flags{uint32_t(pending.shared != nil),uint32_t(keep_x)};
      PsoId kernel = mx ? nc_wide_write_read_rmsnorm_mxfp8 :
                          packed ? nc_wide_write_read_rmsnorm_frag : nc_wide_write_read_rmsnorm;
      run(kernel,grid(M),256,
          {streams,logits,norm,x,pending.update,pending.shared ? pending.shared : pending.update,
           pending.gain,pending.retention,mx ? mx : packed},flags,(mx || packed) ? 9 : 8);
      pending={};
    } else if (mx) {
      run(nc_wide_read_rmsnorm_mxfp8,grid(M),256,{streams,logits,norm,x,mx},uint32_t(keep_x),5);
    } else {
      run(packed ? nc_wide_read_rmsnorm_frag : nc_wide_read_rmsnorm,grid(M),256,
          {streams,logits,norm,x,packed});
    }
  };
  auto x=tmp("x"), shortcut=tmp("shortcut"), update=tmp("update");
  // After the mixer, reuse its fragment buffer for the FFN input. This
  // survives routed W1, which uses tmp("frag") for its latent operands.
  Buffer scratch_f=tmp("wide_frag",PFM*D*2);
  Buffer wide=M > MAXM ? scratch_f : nil;
  Buffer short_f=M > MAXM ? tmp("short_frag",PFM*D*2) : nil;
  Buffer mx=M <= MAXM ? scratch_f : nil;
  const bool overlap_pf = wide && overlap_enabled && !rec.prof &&
      dankattn::env_b_alias("DANKATTN_NC_PF_OVERLAP",nullptr,true);
  for (uint32_t b=0;b<layers;++b) {
    // Start the GPU while encoding the remaining decode/verify blocks.
    // flush orders the two command buffers with an event on the GPU.
    if (b == 2 && !pf && M <= MAXM && !rec.prof) {
      rec.mtl4_e = m.gpu.flush();
      last = pso_count;
    }
    const auto& block=BLOCKS[b];
    string p=string(b<10?"b0":"b")+std::to_string(b)+".";
    const bool need_mx = !block.gdp || gdp_bits == pack::MXFP8;
    // The fused flag emits MX in decode and retains row-major x in prefill.
    if (block.moe && pending.update) {
      run(wide ? nc_wide_write_read_moe_pf : nc_wide_write_read_moe,grid(M),256,
          {streams,raw(p+"attn_read_logit",3,32),raw(p+"attn_norm",D),x,
           pending.update,pending.shared ? pending.shared : pending.update,pending.gain,pending.retention,
           scratch_f,raw(p+"moe.short_read_logit",3,32),raw(p+"moe.short_norm",D),short_f ? short_f : shortcut},
          std::array<uint32_t,2>{uint32_t(pending.shared != nil),uint32_t(need_mx)},12);
      pending={};
    } else {
      read(p+"attn_",x,wide,need_mx ? mx : nil,need_mx || !wide);
      if (block.moe) read(p+"moe.short_",shortcut,short_f);
    }
    const bool overlap = overlap_enabled && block.moe && !pf && M <= MAXM && !rec.prof;
    const bool start_pf = overlap_pf && block.moe;
    const string route = (overlap || start_pf) ? p+"moe." : string{};
    Buffer mixer_mx=mx;
    if (start_pf) {
      // Pack before the joined gate so no implicit pack interrupts this
      // group. Gate/down read short_frag and write router/latent. GDP
      // reads wide_frag and/or frag, DSA reads frag. Their outputs are
      // disjoint. The next conv or KV store joins all projections.
      if (need_mx) mixer_mx=frag(x,D,true);
      mm(route+"gate",16,EXPERTS,D,short_f,tmp("router",PFM*EXPERTS*4),true);
      mm(route+"down_proj",weights.at(route+"down_proj").bits,LATENT,D,short_f,tmp("latent"),true,false,Independent);
    }
    if (block.gdp) gdp(p+"gdp.",x,wide,mixer_mx,update,block.cache,pf,route);
    else attention(p,x,update,slot.trunk[block.cache],m.pos,TRUNK_FP8_KV,pf,wide,mixer_mx,false,route,
                   lanes.empty() ? 0u : lanes[active_lane].kv_base, block.cache);
    write(p+"attn_",update);
    if (!block.moe && !block.dense) continue;
    read(p+"ffn_",x,nil,scratch_f,lora_enabled_here());
    if (overlap && !block.gdp) {
      // The FFN read joins both outputs and replaces wide_frag for shared W1.
      auto shared=tmp("shared");
      dense(route+"shared_",x,shared,SHARED_H,scratch_f);
      write(p+"ffn_",tmp("routed"),shared);
    } else if (block.moe) {
      // The FFN read joins W2 and wo. Combine reads expert_z/cidx/prob
      // into combined while the FFN read replaces wide_frag.
      auto [routed,shared] = (overlap || start_pf) ? finish_moe(route,x,scratch_f,Independent)
                                                   : moe(p+"moe.",shortcut,x,short_f,scratch_f);
      write(p+"ffn_",routed,shared);
    } else {
      dense(p+"dense.",x,update,DENSE_H,scratch_f);
      write(p+"ffn_",update);
    }
  }
  auto h=tmp("hidden");
  read("final.",h);
  if (lora_enabled_here() && lora_has_weight("final.readout"))
    apply_lora("final.readout", D, D, h, h);
  const uint32_t logit_rows = folded ? 1 : n;
  constexpr size_t row_bytes = D*sizeof(float);
  if (folded && want_logits) {
    // Match the M=1 decode kernels without packing or projecting earlier rows.
    Raw last{h,(n-1)*row_bytes,row_bytes};
    auto& w=weight("output.weight",size_t(VOCAB)*D,lmhead_bits);
    if (w.n!=VOCAB || w.k!=D || w.experts!=1) mtl::die("wrong output shape");
    const NcBf16Args args{VOCAB,D,1,1};
    if (lmhead_bits == pack::W8) {
      if (w.scales.bytes != size_t(VOCAB)*D/32) mtl::die("invalid W8 output scales");
      run(nc_w8_mm,grid((VOCAB+7)/8),128,{last,w.data,w.scales,m.logits},args,4);
    } else {
      run(nc_bf16_mm,grid(VOCAB/4),128,{last,w.data,m.logits},args,3);
    }
    if (lora_active()) apply_lora("output.weight", VOCAB, D, h, m.logits, false, LoraInput::LastRow);
  } else if (!folded && want_logits) {
    mm("output.weight",lmhead_bits,VOCAB,D,h,m.logits);
  }
  if (want_logits) last_logit_row = logit_rows-1;
  if (want_logits && greedy) {
    static_assert(VOCAB == NC_LOGIT_PARTS*1024 && NC_LOGIT_PARTS == 256);
    static_assert(MAXM*NC_LOGIT_PARTS <= NC_LM_PARTS);
    auto part=tmp("argmax_part",NC_LM_PARTS*sizeof(NcPair));
    run(nc_argmax_logits,grid(NC_LOGIT_PARTS,logit_rows),256,{m.logits,part});
    run(nc_argmax_logits_final,grid(logit_rows),256,{part,greedy});
  }
  // Leave the gate closed for both shifted prefill and standalone drafts.
  if (lora_think_only) lora_think_gate = false;
  if (next != VOCAB && (!folded || n > 1)) {
    // A folded final chunk only has labels ids[1..n). The anchor is unknown.
    M = folded ? n-1 : n;
    mtp(Raw{tokens,sizeof(uint32_t),M*sizeof(uint32_t)},h,m.mtp_pos,true);
    m.mtp_pos+=M;
    M = n;
  }
  end();
  if (dsa_locality && !pf && n == 1 && m.pos >= INDEX_TOPK && dsa_loc_sel[0])
    dsa_loc_stats.record(dsa_loc_sel, m.pos + 1);
  // draft_multi and prompt snapshots consume pending hidden rows from row zero.
  if (folded && next != VOCAB && n > 1)
    memcpy(h.contents,static_cast<const char*>(h.contents)+(n-1)*row_bytes,row_bytes);
  read_base=write_base;
  // Advance CPU state with the target cursor. Rollback restores both.
  if (lora_think_only) in_think = think_after(in_think, ids.back());
  m.pos+=n;
  sync_active_to_lane();
}

void Model::Impl::forward_lanes(std::span<const uint32_t> lane_ids, Rows ids, Buffer greedy) {
  sync_active_to_lane();
  const uint32_t B = uint32_t(lane_ids.size());
  if (!B || B > MAXM || ids.size() != B) mtl::die("invalid step_lanes batch");
  NcGdpLanesArgs ga{};
  ga.B = B;
  NcDsaLanesArgs da{};
  da.B = B;
  da.fp8 = TRUNK_FP8_KV;
  uint32_t max_keys = 0;
  bool any_select = false;
  in_prefill = false;
  batch_lora_masks.fill(0);
  for (uint32_t i = 0; i < B; ++i) {
    const uint32_t l = lane_ids[i];
    if (l >= lanes.size()) mtl::die("lane index out of range");
    const auto& L = lanes[l];
    if (L.lora_id > 0 && L.lora_id < lora_slots.size() && L.lora_id < batch_lora_masks.size())
      batch_lora_masks[L.lora_id] |= (1u << i);
    if (L.pos >= L.cap || ids[i] >= VOCAB) mtl::die("lane step out of range");
    ensure_lane_pages(l, L.pos + 1);
    ga.lanes[i] = {L.read_base, L.write_base, L.pos, 0};
    da.lanes[i] = {L.pos, l};
    const uint32_t keys = L.pos + 1;
    if (keys > max_keys) max_keys = keys;
    if (keys > INDEX_TOPK) any_select = true;
  }
  if (any_select) {
    da.width = max_keys;
    da.parts = max_keys > 4096 ? 32 : 4;
    da.stride = score_stride(da.width, da.parts);
    if (size_t(B) * da.stride * sizeof(uint32_t) > score_slab_bytes)
      mtl::die("batched DSA score slab overflow");
  }
  prefixes = 0;
  auto tokens=tmp("ids"), streams=tmp("streams",PFM*3*D*sizeof(float));
  memcpy(tokens.contents,ids.data(),B*4);
  begin(B);
  batch_decode = true;
  flat(nc_embed_repeat,D,{tokens,raw("embed.weight",size_t(VOCAB)*D),streams},M);
  struct WideWrite {
    Buffer update, shared;
    Raw gain, retention;
  } pending{};
  auto write = [&](const string& p, Buffer y, Buffer shared=nil) {
    auto gain=raw(p+"write_logit",3,32), retention=raw(p+"ret_logit",3,32);
    pending={y,shared,gain,retention};
  };
  auto read = [&](const string& p, Buffer x, Buffer mx=nil, bool keep_x=true) {
    auto logits=raw(p+"read_logit",3,32), norm=raw(p+"norm",D);
    if (pending.update) {
      std::array<uint32_t,2> flags{uint32_t(pending.shared != nil),uint32_t(keep_x)};
      PsoId kernel = mx ? nc_wide_write_read_rmsnorm_mxfp8 : nc_wide_write_read_rmsnorm;
      run(kernel,grid(M),256,
          {streams,logits,norm,x,pending.update,pending.shared ? pending.shared : pending.update,
           pending.gain,pending.retention,mx},flags,mx ? 9 : 8);
      pending={};
    } else if (mx) {
      run(nc_wide_read_rmsnorm_mxfp8,grid(M),256,{streams,logits,norm,x,mx},uint32_t(keep_x),5);
    } else {
      run(nc_wide_read_rmsnorm,grid(M),256,{streams,logits,norm,x});
    }
  };
  auto x=tmp("x"), shortcut=tmp("shortcut"), update=tmp("update");
  Buffer mx=tmp("wide_frag",PFM*D*2);
  for (uint32_t b=0; b<layers; ++b) {
    if (b == 2 && !rec.prof) {
      rec.mtl4_e = m.gpu.flush();
      last = pso_count;
    }
    const auto& block=BLOCKS[b];
    string p=string(b<10?"b0":"b")+std::to_string(b)+".";
    const bool need_mx = !block.gdp || gdp_bits == pack::MXFP8;
    if (block.moe && pending.update) {
      run(nc_wide_write_read_moe,grid(M),256,
          {streams,raw(p+"attn_read_logit",3,32),raw(p+"attn_norm",D),x,
           pending.update,pending.shared ? pending.shared : pending.update,pending.gain,pending.retention,
           mx,raw(p+"moe.short_read_logit",3,32),raw(p+"moe.short_norm",D),shortcut},
          std::array<uint32_t,2>{uint32_t(pending.shared != nil),uint32_t(need_mx)},12);
      pending={};
    } else {
      read(p+"attn_",x,need_mx ? mx : nil,true);
      if (block.moe) read(p+"moe.short_",shortcut);
    }
    const bool overlap = overlap_enabled && block.moe && !rec.prof;
    const string route = overlap ? p+"moe." : string{};
    if (block.gdp) {
      ga.cache = block.cache;
      gdp_lanes(p+"gdp.",x,mx,update,route,ga);
    } else {
      attention_lanes(p,x,update,slot.trunk[block.cache],mx,route,da,any_select,max_keys);
    }
    write(p+"attn_",update);
    if (!block.moe && !block.dense) continue;
    read(p+"ffn_",x,mx,lora_enabled_here());
    if (overlap && !block.gdp) {
      auto shared=tmp("shared");
      dense(route+"shared_",x,shared,SHARED_H,mx);
      write(p+"ffn_",tmp("routed"),shared);
    } else if (block.moe) {
      auto [routed,shared] = overlap ? finish_moe(route,x,mx,Independent)
                                     : moe(p+"moe.",shortcut,x,nil,mx);
      write(p+"ffn_",routed,shared);
    } else {
      dense(p+"dense.",x,update,DENSE_H,mx);
      write(p+"ffn_",update);
    }
  }
  auto h=tmp("hidden");
  read("final.",h);
  if (lora_enabled_here() && lora_has_weight("final.readout"))
    apply_lora("final.readout", D, D, h, h);
  mm("output.weight",lmhead_bits,VOCAB,D,h,m.logits);
  last_logit_row = B - 1;
  if (greedy) {
    auto part=tmp("argmax_part",NC_LM_PARTS*sizeof(NcPair));
    run(nc_argmax_logits,grid(NC_LOGIT_PARTS,B),256,{m.logits,part});
    run(nc_argmax_logits_final,grid(B),256,{part,greedy});
  }
  end();
  for (uint32_t i = 0; i < B; ++i) {
    auto& L = lanes[lane_ids[i]];
    L.read_base = L.write_base;
    L.pos += 1;
  }
  load_active_from_lane(active_lane);
}

void Model::Impl::forward_lanes_v2(std::span<const uint32_t> lane_ids, Rows pairs, Rows widths, Buffer greedy) {
  sync_active_to_lane();
  const uint32_t B = uint32_t(lane_ids.size());
  const uint32_t total_M = uint32_t(pairs.size());
  uint32_t row = 0;
  if (!B || total_M > MAXM || (!widths.empty() && widths.size() != B)) mtl::die("invalid step_lanes_v2 batch");
  NcGdpLanesArgs ga{};
  ga.B = B;
  NcDsaLanesArgs da{};
  da.B = total_M;
  da.fp8 = TRUNK_FP8_KV;
  uint32_t max_keys = 0;
  bool any_select = false;
  in_prefill = false;
  batch_lora_masks.fill(0);
  for (uint32_t i = 0; i < B; ++i) {
    const uint32_t l = lane_ids[i];
    if (l >= lanes.size()) mtl::die("lane index out of range");
    const auto& L = lanes[l];
    const uint32_t n = widths.empty() ? 2 : widths[i];
    if (!n || n > 5 || n > L.gdp_banks || L.pos + n > L.cap || row + n > total_M)
      mtl::die("invalid lane verify width");
    ensure_lane_pages(l, L.pos + n);
    ga.max_width = std::max(ga.max_width, n);
    auto& desc = ga.lanes[i];
    desc = {L.read_base, prefix_bank(L, 1), L.pos, row, n};
    for (uint32_t j = 0; j < n; ++j) {
      if (pairs[row] >= VOCAB) mtl::die("invalid verify token");
      if (j >= 2) desc.extra[j-2] = prefix_bank(L, j);
      if (L.lora_id > 0 && L.lora_id < lora_slots.size() && L.lora_id < batch_lora_masks.size())
        batch_lora_masks[L.lora_id] |= (1u << row);
      da.lanes[row++] = {L.pos + j, l};
    }
    const uint32_t keys = L.pos + n;
    if (keys > max_keys) max_keys = keys;
    if (keys > INDEX_TOPK) any_select = true;
  }
  if (row != total_M) mtl::die("invalid verify layout");
  if (any_select) {
    da.width = max_keys;
    da.parts = max_keys > 4096 ? 32 : 4;
    da.stride = score_stride(da.width, da.parts);
    if (size_t(total_M) * da.stride * sizeof(uint32_t) > score_slab_bytes)
      mtl::die("batched v2 DSA score slab overflow");
  }
  prefixes = 0;
  auto tokens=tmp("ids"), streams=tmp("streams",PFM*3*D*sizeof(float));
  memcpy(tokens.contents,pairs.data(),total_M*4);
  begin(total_M);
  batch_decode = lane_ids.size() > 1;
  flat(nc_embed_repeat,D,{tokens,raw("embed.weight",size_t(VOCAB)*D),streams},M);
  struct WideWrite {
    Buffer update, shared;
    Raw gain, retention;
  } pending{};
  auto write = [&](const string& p, Buffer y, Buffer shared=nil) {
    auto gain=raw(p+"write_logit",3,32), retention=raw(p+"ret_logit",3,32);
    pending={y,shared,gain,retention};
  };
  auto read = [&](const string& p, Buffer x, Buffer mx=nil, bool keep_x=true) {
    auto logits=raw(p+"read_logit",3,32), norm=raw(p+"norm",D);
    if (pending.update) {
      std::array<uint32_t,2> flags{uint32_t(pending.shared != nil),uint32_t(keep_x)};
      PsoId kernel = mx ? nc_wide_write_read_rmsnorm_mxfp8 : nc_wide_write_read_rmsnorm;
      run(kernel,grid(M),256,
          {streams,logits,norm,x,pending.update,pending.shared ? pending.shared : pending.update,
           pending.gain,pending.retention,mx},flags,mx ? 9 : 8);
      pending={};
    } else if (mx) {
      run(nc_wide_read_rmsnorm_mxfp8,grid(M),256,{streams,logits,norm,x,mx},uint32_t(keep_x),5);
    } else {
      run(nc_wide_read_rmsnorm,grid(M),256,{streams,logits,norm,x});
    }
  };
  auto x=tmp("x"), shortcut=tmp("shortcut"), update=tmp("update");
  Buffer mx=tmp("wide_frag",PFM*D*2);
  for (uint32_t b=0; b<layers; ++b) {
    if (b == 2 && !rec.prof) {
      rec.mtl4_e = m.gpu.flush();
      last = pso_count;
    }
    const auto& block=BLOCKS[b];
    string p=string(b<10?"b0":"b")+std::to_string(b)+".";
    const bool need_mx = !block.gdp || gdp_bits == pack::MXFP8;
    if (block.moe && pending.update) {
      run(nc_wide_write_read_moe,grid(M),256,
          {streams,raw(p+"attn_read_logit",3,32),raw(p+"attn_norm",D),x,
           pending.update,pending.shared ? pending.shared : pending.update,pending.gain,pending.retention,
           mx,raw(p+"moe.short_read_logit",3,32),raw(p+"moe.short_norm",D),shortcut},
          std::array<uint32_t,2>{uint32_t(pending.shared != nil),uint32_t(need_mx)},12);
      pending={};
    } else {
      read(p+"attn_",x,need_mx ? mx : nil,true);
      if (block.moe) read(p+"moe.short_",shortcut);
    }
    const bool overlap = overlap_enabled && block.moe && !rec.prof;
    const string route = overlap ? p+"moe." : string{};
    if (block.gdp) {
      ga.cache = block.cache;
      gdp_lanes(p+"gdp.",x,mx,update,route,ga,true);
    } else {
      attention_lanes(p,x,update,slot.trunk[block.cache],mx,route,da,any_select,max_keys);
    }
    write(p+"attn_",update);
    if (!block.moe && !block.dense) continue;
    read(p+"ffn_",x,mx,lora_enabled_here());
    if (overlap && !block.gdp) {
      auto shared=tmp("shared");
      dense(route+"shared_",x,shared,SHARED_H,mx);
      write(p+"ffn_",tmp("routed"),shared);
    } else if (block.moe) {
      auto [routed,shared] = overlap ? finish_moe(route,x,mx,Independent)
                                     : moe(p+"moe.",shortcut,x,nil,mx);
      write(p+"ffn_",routed,shared);
    } else {
      dense(p+"dense.",x,update,DENSE_H,mx);
      write(p+"ffn_",update);
    }
  }
  auto h=tmp("hidden");
  read("final.",h);
  if (lora_enabled_here() && lora_has_weight("final.readout"))
    apply_lora("final.readout", D, D, h, h);
  mm("output.weight",lmhead_bits,VOCAB,D,h,m.logits);
  last_logit_row = total_M - 1;
  if (greedy) {
    auto part=tmp("argmax_part",NC_LM_PARTS*sizeof(NcPair));
    run(nc_argmax_logits,grid(NC_LOGIT_PARTS,total_M),256,{m.logits,part});
    run(nc_argmax_logits_final,grid(total_M),256,{part,greedy});
  }
  end();
}

void Model::Impl::mtp(Arg ids, Arg hidden, uint32_t pos, bool cache_only) {
  auto concat=tmp("frag",max_elems*2);
  auto table=raw("embed.weight",size_t(VOCAB)*D);
  auto out=tmp("draft_hidden"), x=tmp("mtp_x"), r=tmp("mtp_r"), z=tmp("update");
  auto input=tmp("x"), shortcut=tmp("shortcut");
  // Routed experts overwrite frag before the shared expert consumes its input.
  auto mx=tmp("wide_frag",PFM*D*2);
  run(nc_mtp_concat_norm_mxfp8,grid(2,M),256,{table,hidden,raw("mtp.norm_e",D),
      raw("mtp.norm_h",D),concat,ids});
  mm("mtp.linear",80,D,2*D,concat,x,true);
  run(nc_mtp_attn_norm,grid(M),256,{x,raw("mtp.attn_norm",D),input,mx});
  static const bool mtp_overlap_env = dankattn::env_u_alias("DANKATTN_NC_MTP_OVERLAP", nullptr, 1) == 1;
  const bool mtp_overlap = !cache_only && M <= MAXM && mtp_overlap_env;
  const string route = mtp_overlap ? "mtp.moe." : string{};
  if (mtp_overlap)
    run(nc_mtp_short_norm,grid(M),256,{x,raw("mtp.short_norm",D),shortcut});
  const uint32_t d_kv_base = (!lanes.empty() && active_lane < spec_lanes) ? lanes[active_lane].kv_base : 0u;
  attention("mtp.",input,z,slot.draft,pos,MTP_FP8_KV,M>MAXM,nil,mx,cache_only,route,d_kv_base);
  if (cache_only) return;
  if (!mtp_overlap)
    run(nc_mtp_short_norm,grid(M),256,{x,raw("mtp.short_norm",D),shortcut});
  run(nc_mtp_ffn_norm,grid(M),256,{x,raw("mtp.ffn_norm",D),z,r,mx});
  if (mtp_overlap) {
    auto routed=tmp("routed"), shared=tmp("shared");
    dense("mtp.moe.shared_", nil, shared, SHARED_H, mx, Joined);
    run(nc_mtp_out_norm,grid(M),256,{r,raw("mtp.out_norm",D),routed,shared,out});
  } else {
    auto [routed,shared] = moe("mtp.moe.",shortcut,nil,nil,mx);
    run(nc_mtp_out_norm,grid(M),256,{r,raw("mtp.out_norm",D),routed,shared,out});
  }
}

void Model::Impl::nc_argmax_vocab(Arg token, const Raw* margin, uint32_t row_idx, const DraftRng* rng) {
  static_assert(D % 256 == 0);
  static_assert(VOCAB == NC_LM_PARTS*16 && sizeof(NcWinner) == 8);
  // Keep M intact for the next depth's hidden-row offset.
  const uint32_t r = row_idx == UINT32_MAX ? (M - 1) : row_idx;
  Raw last{tmp("draft_hidden"),size_t(r)*D*4,D*4};
  auto& w=weight("output.weight",size_t(VOCAB)*D,lmhead_bits);
  if (w.n!=VOCAB || w.k!=D || w.experts!=1) mtl::die("wrong output shape");
  auto part=tmp("argmax_part",NC_LM_PARTS*sizeof(NcPair));
  const NcBf16Args args{VOCAB,D,1,1};
  const bool use_gumbel = rng && rng->enabled && !margin &&
      lmhead_bits == pack::W8 && !draft_head && shortlist_prefix && rng->temp > 0.0f;
  if (use_gumbel) {
    struct NcDraftRngArgs { uint32_t s0, s1, pos; float inv_t, min_p_log; uint32_t count; };
    const uint32_t n_parts = (shortlist_count + 15) / 16;
    auto dlog = tmp("draft_logits", size_t(VOCAB)*sizeof(float));
    run(nc_w8_lmhead_logits_indexed, grid(n_parts), 128,
        {last, w.data, w.scales, part, shortlist_ids, dlog}, NcBf16Args{shortlist_count, D, 1, 1}, 6);
    auto gbuf = tmp("draft_gumbel", DRAFT_GUMBEL_BYTES);
    Raw peak_r{gbuf, 0, sizeof(NcWinner)};
    Raw gparts_r{gbuf, 64, 32 * sizeof(NcWinner)};
    run(nc_draft_gumbel_max, grid(1), 256, {part, peak_r}, n_parts, 2);
    const NcDraftRngArgs ra{
        uint32_t(rng->seed & 0xffffffffu),
        uint32_t(rng->seed >> 32),
        rng->pos,
        1.0f / rng->temp,
        (rng->min_p > 0.0f && rng->min_p <= 1.0f) ? std::log(rng->min_p) : -1e30f,
        shortlist_count
    };
    run(nc_draft_gumbel_part, grid(32), 256, {dlog, shortlist_ids, peak_r, gparts_r}, ra, 4);
    run(nc_draft_gumbel_final, grid(1), 32, {gparts_r, peak_r, token});
    return;
  }
  const auto kernel = margin ? draft_pair : draft_argmax;
  if (lmhead_bits == pack::W8 && !draft_head) {
    if (shortlist_prefix) {
      run(kernel,grid((shortlist_count+15)/16),128,
          {last,w.data,w.scales,part,shortlist_ids},NcBf16Args{shortlist_count,D,1,1},5);
    } else {
      run(kernel,grid(NC_LM_PARTS),128,
          {last,w.data,w.scales,part},args,4);
    }
  } else if (shortlist_prefix) {
    run(kernel,grid((shortlist_count+15)/16),128,
        {last,w.data,part,shortlist_ids},NcBf16Args{shortlist_count,D,1,1},4);
  } else if (draft_head) {
    run(kernel,grid(NC_LM_PARTS),128,
        {last,draft_head->data,draft_head->scales,part},args,4);
  } else {
    run(kernel,grid(NC_LM_PARTS),128,
        {last,w.data,part},args,3);
  }
  if (margin) run(nc_pair_final,grid(1),256,{part,token,*margin});
  else run(nc_argmax_final,grid(1),256,{part,token});
}

void Model::Impl::load(const string& dir, size_t& bytes) {
  NSDictionary* j=dankattn::jload(dir+"/manifest.json");
  layers=[j[@"n_layers_packed"] unsignedIntValue];
  if (![j[@"engine"] isEqual:@"nemochonk"] || [j[@"format_version"] intValue]!=pack::version ||
      [j[@"n_blocks"] intValue]!=N_BLOCKS || !layers || layers>N_BLOCKS)
    mtl::die("incompatible NemoChonk manifest");
  NSArray* names=j[@"files"];
  if (![names isKindOfClass:NSArray.class] || !names.count || names.count>104)
    mtl::die("invalid shard list");
  const string mode=dankattn::env_s_alias("DANKATTN_NC_MTP_LMHEAD",nullptr,"0");
  shortlist_prefix=pack::shortlist_size(mode);
  const bool enabled=!shortlist_prefix && mode!="0" && mode!="bf16" && !mode.empty();
  if (enabled && mode!="auto" && mode!="1" && mode!="mxfp4" && mode!="nf4" && mode!="w4")
    mtl::die("invalid DANKATTN_NC_MTP_LMHEAD");
  NSArray* required=j[@"requires"];
  bool req_gdp=false, req_lmhead=false, req_latent=false;
  if (required) {
    if (![required isKindOfClass:NSArray.class]) mtl::die("unsupported NemoChonk pack requirements");
    for (id cap_req in required) {
      if (![cap_req isKindOfClass:NSString.class]) mtl::die("unsupported NemoChonk pack requirements");
      if ([cap_req isEqual:@"gdp_w8a16"] && !req_gdp) req_gdp=true;
      else if ([cap_req isEqual:@"lmhead_w8a16"] && !req_lmhead) req_lmhead=true;
      else if ([cap_req isEqual:@"latent_w8a16"] && !req_latent) req_latent=true;
      else mtl::die("unsupported NemoChonk pack requirements");
    }
    if ((req_lmhead || req_latent) && !req_gdp) mtl::die("unsupported NemoChonk pack requirements");
  }
  const string quant=dankattn::env_s_alias("DANKATTN_NC_GDP_QUANT",nullptr,"");
  const auto selection=pack::gdp_mode(req_gdp,quant);
  if (selection==pack::GdpMode::Invalid)
    mtl::die("invalid DANKATTN_NC_GDP_QUANT for this pack (Prime requires W8)");
  const bool prime=selection==pack::GdpMode::Standalone;
  const bool enable_gdp=selection==pack::GdpMode::Overlay;
  if (prime) gdp_bits=pack::W8;
  if (req_lmhead) lmhead_bits=pack::W8;
  if (req_lmhead && mode=="bf16") mtl::die("invalid DANKATTN_NC_MTP_LMHEAD=bf16 for W8 LM head pack");
  size_t standalone_count=0;
  struct Projection { string key; uint32_t n, k; };
  std::vector<Projection> expected;
  if (prime || enable_gdp) {
    for (uint32_t b=0;b<layers;++b) if (BLOCKS[b].gdp) {
      string p=string(b<10?"b0":"b")+std::to_string(b)+".gdp.";
      expected.push_back({p+"wqkv",QKV,D});
      expected.push_back({p+"wo_gate",O_GATE,D});
      expected.push_back({p+"wo",D,O_GATE});
    }
  }
  if (req_lmhead) expected.push_back({"output.weight",VOCAB,D});
  if (req_latent) {
    for (uint32_t b=0;b<layers;++b) if (BLOCKS[b].moe) {
      string p=string(b<10?"b0":"b")+std::to_string(b)+".moe.";
      expected.push_back({p+"down_proj",LATENT,D});
      expected.push_back({p+"up_proj",D,LATENT});
    }
  }
  bool seen_head=false, seen_gdp=false;
  uint32_t shard=0;
  for (NSString* file in names) {
    if (![file isKindOfClass:NSString.class]) mtl::die("invalid filename");
    string name=file.UTF8String;
    mtl::check_pack_filename(name);
    if (name.size()!=[file lengthOfBytesUsingEncoding:NSUTF8StringEncoding]) mtl::die("invalid filename");
    bool vit=name=="pack-vision-00.bin", mtp=name=="pack-mtp-00.bin";
    bool head=name=="pack-mtp-lmhead-00.bin";
    const bool overlay=name=="pack-gdp-q8-00.bin";
    if (overlay) {
      if (prime || seen_gdp || ![j[@"overlays"][@"gdp_q8"] isEqual:file]) mtl::die("invalid GDP overlay");
      seen_gdp=true;
      if (!enable_gdp) continue;
    } else if (head) {
      if (seen_head || ![j[@"overlays"][@"mtp_lmhead"] isEqual:file]) mtl::die("invalid draft head overlay");
      seen_head=true;
      if (!enabled) continue;
    } else if (vit || mtp) {
      if (![j[@"overlays"][vit ? @"vision" : @"mtp"] isEqual:file]) mtl::die("invalid overlay");
    } else {
      char expected[32];
      snprintf(expected,sizeof expected,"pack-%02u.bin",shard++);
      if (name!=expected) mtl::die("invalid trunk shard order");
    }
    string path=dir+"/"+name;
    struct stat st{};
    if (lstat(path.c_str(),&st)) {
      if (head && errno==ENOENT) continue; // Optional overlay absent, retain full BF16.
      mtl::die("missing or inaccessible shard");
    }
    if (!S_ISREG(st.st_mode) || st.st_size<int64_t(sizeof(pack::Header)) ||
        uint64_t(st.st_size)>WIRED_LIMIT-bytes) mtl::die("invalid or oversized shard");
    if (vit) {
      bytes+=st.st_size;
      files.push_back(nil);
      continue;
    }
    size_t length=0;
    const auto options = (head || overlay) ? (MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked)
                              : MTLResourceStorageModeShared;
    Buffer b=dankattn::mmap_file(m.C.dev,path,length,MAP_SHARED,nullptr,options);
    const size_t charge=(head || overlay) ? b.length : length;
    if (charge>WIRED_LIMIT-bytes) mtl::die("oversized mapped shard");
    bytes+=charge;
    uint32_t index=uint32_t(files.size());
    files.push_back(b);
    auto h=(const pack::Header*)b.contents;
    if (length<sizeof(*h) || memcmp(h->magic,pack::magic,8) || h->format_version!=pack::version ||
        h->file_bytes!=length || h->table_offset<sizeof(*h) || h->table_offset%16 ||
        h->table_offset>length || length-h->table_offset!=size_t(h->tensor_count)*sizeof(pack::TensorDesc))
      mtl::die("invalid pack header");
    if (head && h->tensor_count!=1) mtl::die("invalid draft head tensor count");
    // Require a complete, ordered overlay. No other trunk key may be replaced.
    size_t next=sizeof(*h);
    if (overlay) {
      if (expected.empty() || h->tensor_count!=expected.size()) mtl::die("incomplete GDP overlay");
    }
    auto table=(const pack::TensorDesc*)((const uint8_t*)b.contents+h->table_offset);
    if (overlay) {
      gdp_bits=table[0].bits;
      if ((quant=="w8" && gdp_bits!=pack::W8) || (quant=="mxfp8" && gdp_bits!=pack::MXFP8))
        mtl::die("wrong GDP overlay format");
    }
    for (uint32_t i=0;i<h->tensor_count;++i) {
      auto& d=table[i];
      if (!memchr(d.name,0,sizeof d.name)) mtl::die("invalid tensor name");
      string key=d.name;
      if (!overlay && d.bits==pack::W8) {
        auto it=std::find_if(expected.begin(),expected.end(),[&](const Projection& p){ return key==p.key; });
        if (!prime || it==expected.end() || d.rank!=2 || d.experts!=1 || d.shape[0]!=it->n ||
            d.shape[1]!=it->k || d.shape[2] || d.shape[3] ||
            !pack::gdp_w8.matches(d,d.off,size_t(it->n)*it->k))
          mtl::die("invalid standalone W8 GDP tensor");
        ++standalone_count;
      }
      if (key.starts_with("gdp_q8.")!=overlay) mtl::die("misplaced GDP overlay tensor");
      if (overlay) {
        const auto& [target,n,k]=expected[i];
        const size_t elems=size_t(n)*k;
        const auto& layout=gdp_bits==pack::W8 ? pack::gdp_w8 : pack::gdp_mxfp8;
        if (key!="gdp_q8."+target || d.rank!=2 || d.experts!=1 || d.shape[0]!=n || d.shape[1]!=k ||
            d.shape[2] || d.shape[3] || !layout.matches(d,next,elems))
          mtl::die("invalid GDP overlay layout");
        next=d.soff+d.sbytes+d.aux_bytes;
      }
      if ((key=="mtp.output_q4")!=head || key.starts_with("mtp.")!=(mtp || head))
        mtl::die("misplaced tensor");
      if (head) {
        constexpr size_t elements=size_t(VOCAB)*D;
        const char* fmt=d.bits==pack::HEAD_MXFP4 ? "mxfp4" : d.bits==pack::HEAD_NF4 ? "nf4" :
                        d.bits==pack::HEAD_W4 ? "w4" : nullptr;
        if (!fmt || (mode!="auto" && mode!="1" && mode!=fmt)) mtl::die("wrong draft head format");
        if (d.gs!=32 || d.rank!=2 || d.experts!=1 || d.shape[0]!=VOCAB || d.shape[1]!=D ||
            d.shape[2] || d.shape[3] || d.off!=sizeof(*h) || d.bytes!=elements/2 ||
            d.soff!=d.off+d.bytes || d.sbytes!=elements/(d.bits==pack::HEAD_MXFP4 ? 32 : 16) ||
            d.aux_off || d.aux_bytes || h->table_offset!=d.soff+d.sbytes)
          mtl::die("invalid draft head layout");
      }
      auto slice=[&](size_t off,size_t n) -> Raw {
        if (!off && !n) return {};
        if (off<sizeof(*h) || off%16 || off>h->table_offset || n>h->table_offset-off)
          mtl::die(("invalid tensor range "+key).c_str());
        return {mtl::checked_file(files,index,off,n,key),off,n};
      };
      if (d.rank<1 || d.rank>4 || (d.bits==41 && (d.rank!=3 || d.shape[0]!=EXPERTS)))
        mtl::die("invalid tensor dimensions");
      Weight w{slice(d.off,d.bytes),slice(d.soff,d.sbytes),slice(d.aux_off,d.aux_bytes),d.bits,
               d.rank>=2 ? d.shape[d.rank-2] : 1u,d.shape[d.rank-1],d.experts,
               d.rank==2 && d.bits==pack::MXFP8 && d.gs==32};
      if (overlay) {
        const auto& [target,n,k]=expected[i];
        auto& base=weight(target,size_t(n)*k,pack::BF16);
        if (base.n!=n || base.k!=k || base.experts!=1) mtl::die("invalid GDP source shape");
        base=w;
        continue;
      }
      auto [it,inserted]=weights.emplace(key,w);
      if (!inserted) mtl::die("duplicate pack tensor");
      if (head) draft_head=&it->second;
    }
    if (overlay && next!=h->table_offset) mtl::die("invalid GDP overlay size");
    m.has_mtp |= mtp;
  }
  // Duplicate keys were rejected at insertion, so the count covers every projection.
  if (prime && standalone_count!=expected.size()) mtl::die("incomplete standalone W8 GDP");
  if (!shard) mtl::die("missing trunk");
  if (enable_gdp && !seen_gdp) mtl::die("missing GDP overlay");
  use_q4a = gdp_q4a && gdp_bits == pack::W8;
  if (gdp_q4a && !use_q4a)
    fprintf(stderr, "nemochonk ignoring DANKATTN_NC_GDP_Q4A=1 (requires W8 GDP)\n");
  if (use_q4a) {
    const size_t original_files = files.size();
    size_t total_q4a = 0;
    for (const auto& [key, w] : weights) {
      if (key.find(".gdp.wqkv") == string::npos &&
          key.find(".gdp.wo_gate") == string::npos &&
          key.find(".gdp.wo") == string::npos) continue;
      if (w.bits != pack::W8 || (w.k % 512) != 0) mtl::die("unexpected GDP shape for Q4A");
      const size_t elems = size_t(w.n) * w.k;
      const size_t qbytes = elems / 2;
      const size_t mbytes = (elems / 64) * 4;
      Buffer qb = m.C.buf(qbytes);
      Buffer mb = m.C.buf(mbytes);
      auto* qdst = static_cast<uint8_t*>(qb.contents);
      auto* mdst = static_cast<_Float16*>(mb.contents);
      const auto* src = reinterpret_cast<const int8_t*>(static_cast<const uint8_t*>(w.data.b.contents) + w.data.off);
      const auto* scs = reinterpret_cast<const _Float16*>(static_cast<const uint8_t*>(w.scales.b.contents) + w.scales.off);
      const uint32_t groups = w.k / 64;
      for (uint32_t r = 0; use_q4a && r < w.n; ++r) {
        const size_t roff = size_t(r) * w.k;
        const size_t goff = size_t(r) * groups;
        for (uint32_t g = 0; g < groups; ++g) {
          const float wsc = float(scs[goff + g]);
          const int8_t* gp = src + roff + size_t(g) * 64;
          int8_t imin = gp[0], imax = gp[0];
          for (int i = 1; i < 64; ++i) {
            if (gp[i] < imin) imin = gp[i];
            if (gp[i] > imax) imax = gp[i];
          }
          const float lo = float(imin) * wsc;
          const float hi = float(imax) * wsc;
          const float step = (hi - lo) / 15.0f;
          if (!q4a_metadata_fits(lo, step)) {
            fprintf(stderr, "nemochonk GDP Q4A disabled: %s row %u group %u min=%g step=%g "
                            "outside finite FP16 range, falling back to W8\n",
                    key.c_str(), r, g, lo, step);
            use_q4a = false;
            break;
          }
          const _Float16 hsc = static_cast<_Float16>(step);
          const _Float16 hzp = static_cast<_Float16>(lo);
          const float fsc = float(hsc), fzp = float(hzp);
          const float inv = fsc > 0.0f ? (1.0f / fsc) : 0.0f;
          mdst[(goff + g) * 2] = hsc;
          mdst[(goff + g) * 2 + 1] = hzp;
          uint8_t* out = qdst + (roff + size_t(g) * 64) / 2;
          for (int i = 0; i < 64; i += 2) {
            int q0 = inv > 0.0f ? int(std::clamp(std::nearbyint((float(gp[i]) * wsc - fzp) * inv), 0.0f, 15.0f)) : 0;
            int q1 = inv > 0.0f ? int(std::clamp(std::nearbyint((float(gp[i+1]) * wsc - fzp) * inv), 0.0f, 15.0f)) : 0;
            out[i / 2] = uint8_t(q0 | (q1 << 4));
          }
        }
      }
      if (!use_q4a) break;
      files.push_back(qb);
      files.push_back(mb);
      q4a_weights.emplace(key, Q4aEntry{Raw{qb, 0, qbytes}, Raw{mb, 0, mbytes}});
      total_q4a += qbytes + mbytes;
    }
    if (!use_q4a) {
      // Drop every converted tensor. The original W8 mappings remain intact.
      q4a_weights.clear();
      files.resize(original_files);
    } else {
      bytes += total_q4a;
      fprintf(stderr, "nemochonk GDP Q4A g64 enabled (%zu tensors, %.2f MiB)\n",
              q4a_weights.size(), total_q4a / (1024.0 * 1024.0));
    }
  }
  vision=nc_vision_load(m.C,dir);
}

// Inactive lineages park their Metal buffers and prompt slots here. The
// active lineage uses Impl::slot and Impl::prompts directly. GDP banks and
// scratch are shared, since each boundary carries its own recurrent state.
struct Model::Lineage {
  uint32_t capacity;
  uint64_t used = 0;
  std::vector<KV> trunk;
  KV draft{};
  std::vector<Impl::Prompt> prompts;
  Impl::Prompt assistant;
};

static size_t prompt_slot_count(size_t total, size_t per_slot, size_t budget = WIRED_LIMIT) {
  if (!dankattn::env_b_alias("DANKATTN_NC_RESUME",nullptr,false)) return 0;
  size_t slots = std::clamp(dankattn::env_i_alias("DANKATTN_NC_RESUME_SLOTS",nullptr,3),1,4);
  if (total + slots*per_slot <= budget) return slots;
  fprintf(stderr,"nemochonk prompt checkpoints exceed wired budget, disabled\n");
  return 0;
}

static bool matches(const auto& p, Rows ids, bool spec, bool mtp, uint32_t adapter) {
  return p.adapter == adapter && !p.ids.empty() && p.speculative==spec && p.ids.size()<=ids.size() &&
         (!spec || !mtp || p.mtp_pos+p.pending==p.ids.size()) &&
         std::equal(p.ids.begin(),p.ids.end(),ids.begin());
}

Model::Impl::Impl(Model& model, const string& dir, bool serving) : m(model) {
  if (!m.cap || m.cap>MAX_CTX) mtl::die("context out of range");
  size_t bytes=0;
  load(dir,bytes);
  std::vector<Weight*> selected;
  size_t cache_bytes=0;
  auto select_mx=[&](const string& name,uint32_t n,uint32_t k) {
    size_t count=size_t(n)*k;
    auto& w=weight(name,count,pack::MXFP8);
    if (!w.mx_matrix || w.n!=n || w.k!=k || w.experts!=1 || w.aux.bytes!=count/32 ||
        n%32 || k%128 || k>DENSE_H)
      mtl::die(("invalid MX prefill matrix "+name).c_str());
    size_t charge=count+count/32;
    if (charge>WIRED_LIMIT-bytes) mtl::die("MX prefill cache exceeds wired limit");
    bytes+=charge;
    cache_bytes+=charge;
    selected.push_back(&w);
  };
  if (mx_i8 || dsa_i8) for (uint32_t b=0;b<layers;++b) {
    string prefix=string(b<10?"b0":"b")+std::to_string(b)+".";
    const auto& block=BLOCKS[b];
    if (mx_i8 && (block.moe || block.dense)) {
      auto base=prefix+(block.moe ? "moe.shared_" : "dense.");
      uint32_t h=block.moe ? SHARED_H : DENSE_H;
      select_mx(base+"w1",h,D);
      select_mx(base+"w2",D,h);
    }
    if (dsa_i8 && !block.gdp) {
      select_mx(prefix+"mqa.wq",4096,D);
      select_mx(prefix+"mqa.wk",256,D);
      select_mx(prefix+"mqa.wv",256,D);
      select_mx(prefix+"mqa.wo",D,4096);
    }
  }
  const bool cache_i8=!selected.empty();
  const bool use_w8_i8=w8_i8 && gdp_bits==pack::W8;
  const size_t shortlist_bytes=shortlist_prefix ? VOCAB*sizeof(uint32_t) : 0;
  if (lmhead_bits == pack::W8 && !draft_head) {
    batch_draft_head = gdp_bits == pack::W8 &&
        dankattn::env_s_alias("DANKATTN_NC_BATCH_DRAFT_HEAD",nullptr,"1") == "1";
    if (batch_draft_head) fprintf(stderr,"nemochonk batched W8 draft head enabled\n");
    if (shortlist_prefix) {
      draft_argmax=nc_w8_lmhead_argmax_indexed;
      draft_pair=nc_w8_lmhead_pair_indexed;
      fprintf(stderr,"nemochonk W8A16 shared shortlist prefix %u\n",shortlist_prefix);
    } else {
      draft_argmax=nc_w8_lmhead_argmax;
      draft_pair=nc_w8_lmhead_pair;
      fprintf(stderr,"nemochonk W8A16 shared full draft head\n");
    }
  } else if (shortlist_prefix) {
    draft_argmax=nc_bf16_lmhead_argmax_indexed;
    draft_pair=nc_bf16_lmhead_pair_indexed;
    fprintf(stderr,"nemochonk BF16 shortlist prefix %u\n",shortlist_prefix);
  } else if (draft_head) {
    switch (draft_head->bits) {
      case pack::HEAD_MXFP4: draft_argmax=nc_q4_lmhead_argmax; draft_pair=nc_q4_lmhead_pair; break;
      case pack::HEAD_NF4: draft_argmax=nc_nf4_lmhead_argmax; draft_pair=nc_nf4_lmhead_pair; break;
      case pack::HEAD_W4: draft_argmax=nc_w4_lmhead_argmax; draft_pair=nc_w4_lmhead_pair; break;
      default: mtl::die("unknown draft head format");
    }
  }
  uint32_t na=0;
  for (uint32_t i=0;i<layers;++i) BLOCKS[i].gdp ? ++ng : ++na;
  const size_t state_bytes=size_t(ng)*GDP_HEADS*DV*DK*4, conv_bytes=size_t(ng)*(CONV_K-1)*QKV*4;
  // Charge the score slab once, using the same capacity for all dispatches.
  constexpr size_t fixed_arena=scratch_bytes(0);
  // FP32 scales per 128 values. Reserve room for runtime constants,
  // page rounding and one full-resolution vision encode.
  size_t total=bytes+shortlist_bytes+fixed_arena+2*(state_bytes+conv_bytes)+size_t(m.cap)*(na*660+(m.has_mtp?1156:0))
               +(64u<<20)+(vision ? (1ull<<30) : 0);
  const bool automatic = serving && !std::getenv("DANKATTN_NC_LANES");
  uint64_t budget = WIRED_LIMIT;
  if (automatic) {
    uint64_t mb = 0;
    size_t len = sizeof(mb);
    if (sysctlbyname("iogpu.wired_limit_mb", &mb, &len, nullptr, 0)) mb = 0;
    const uint64_t limit = mb ? mb << 20 : uint64_t(m.C.dev.recommendedMaxWorkingSetSize);
    budget = std::min(budget, limit);
  }
  // If even the minimum tile cannot fit, preserve the existing single
  // stream startup warning instead of failing an otherwise loadable pack.
  const uint64_t slab_limit = budget >= total + score_tile_bytes(m.cap) ? budget : WIRED_LIMIT;
  const size_t available=total < slab_limit ? slab_limit-total : 0;
  score_slab_bytes=score_bytes(m.cap,available);
  if (m.cap > INDEX_TOPK && score_slab_bytes < score_tile_bytes(m.cap))
    mtl::die("NemoChonk wired budget cannot fit a DSA score tile");
  const size_t arena=fixed_arena+score_slab_bytes;
  total+=score_slab_bytes;
  if (dankattn::env_b_alias("DANKATTN_NC_PREFIX",nullptr,true)) {
    const size_t extra=NC_GDP_PREFIXES*(state_bytes+conv_bytes);
    if (total+extra<=budget) {
      banks+=NC_GDP_PREFIXES;
      total+=extra;
    } else {
      fprintf(stderr,"nemochonk GDP prefixes exceed wired budget, using replay\n");
    }
  }
  const uint32_t min_pages = (m.cap + NC_PAGE_SIZE - 1u) / NC_PAGE_SIZE;
  const uint32_t cap0_aligned = min_pages * NC_PAGE_SIZE;
  const size_t page_bytes = size_t(NC_PAGE_SIZE) * (na * 660 + (m.has_mtp ? 1156 : 0));
  const size_t snapshot = state_bytes + conv_bytes + (MAXM*D + VOCAB)*sizeof(float);
  const size_t per_slot = snapshot + size_t(m.cap)*sizeof(uint32_t);
  total_gdp_banks = banks;
  total_pages = min_pages;
  total_kv_cap = cap0_aligned;
  total_draft_cap = cap0_aligned;
  spec_lanes = 1;
  uint32_t num_lanes = 1;
  size_t slots = 0;
  size_t ckpt_slots = 0;
  size_t count = 0;
  size_t requested = 1;
  uint32_t side = 16384;
  const uint32_t side_banks = uint32_t(std::clamp(
      dankattn::env_i_alias("DANKATTN_NC_LANE_DEPTH", nullptr, 1), 1, 4)) + 1;
  total += size_t(cap0_aligned - m.cap) * (na * 660 + (m.has_mtp ? 1156 : 0));
  total += size_t(MAXM) * NC_MAX_PAGES * sizeof(uint32_t);
  const size_t per_lane_gdp = side_banks * (state_bytes + conv_bytes);
  // A single dispatch gate cannot represent unrelated lanes in a batch.
  if (const char* flag = std::getenv("DANKATTN_NC_LORA_THINK_ONLY"); flag && std::string_view(flag) == "1") {
    const char* adapter = std::getenv("DANKATTN_NC_LORA");
    const char* adapters = std::getenv("DANKATTN_NC_LORAS");
    lora_think_only = (adapter && *adapter) || (adapters && *adapters);
    lora_think_gate = !lora_think_only;
  }
  const uint32_t req_lanes = lora_think_only ? 1u : automatic
      ? (banks >= side_banks ? automatic_lanes(budget, total, per_lane_gdp) : 1u)
      : uint32_t(std::clamp(dankattn::env_i_alias("DANKATTN_NC_LANES",nullptr,1),1,int(MAXM)));
  if (req_lanes > 1 && total + per_lane_gdp <= budget) {
    if (banks < side_banks) mtl::die("deep speculation requires GDP prefixes");
    paged_mode = true;
    // Select established W8 dispatches once, after validating the layout.
    // Explicit lane profiles, single-slot serving and CLI checks stay unchanged.
    if (automatic && gdp_bits == pack::W8) {
      if (!std::getenv("DANKATTN_NC_OVERLAP")) overlap_enabled = true;
      if (!std::getenv("DANKATTN_NC_W8_PAIR_MASK")) pair_mask = 92; // 2, 3, 4 or 6 rows
    }
    while (num_lanes < req_lanes && total + per_lane_gdp <= budget) {
      total += per_lane_gdp;
      total_gdp_banks += side_banks;
      ++num_lanes;
    }
    spec_lanes = m.has_mtp ? num_lanes : 1u;
    // Allocate a shared Radix checkpoint pool (each slot holds GDP state + hidden + logits).
    // With per-lineage ancestor deduplication, each active session uses <=2 slots (prompt + assistant);
    // 32 slots leaves ample headroom for shared prefixes and branches across 8 lanes.
    const size_t ckpt_bytes = snapshot + (1u << 20); // ~32.4 MiB per checkpoint
    ckpt_slots = paged_checkpoint_slots(
        dankattn::env_b_alias("DANKATTN_NC_RESUME",nullptr,true),
        dankattn::env_i_alias("DANKATTN_NC_CKPT_SLOTS",nullptr,32),
        total < budget ? budget - total : 0, ckpt_bytes);
    total += ckpt_slots * ckpt_bytes;
    // Size the unified physical KV page pool from remaining wired headroom (up to target pool tokens).
    const uint32_t default_pool = m.cap >= 65536u ? 2097152u : (m.cap * num_lanes);
    const uint32_t target_tokens = uint32_t(std::clamp(
        dankattn::env_i_alias("DANKATTN_NC_POOL_TOKENS",nullptr,int(default_pool)),
        int(cap0_aligned), int(4u << 20)));
    const uint32_t target_pages = (target_tokens + NC_PAGE_SIZE - 1u) / NC_PAGE_SIZE;
    const size_t safety_margin = m.cap >= 65536u ? (256u << 20) : 0;
    const size_t pool_avail = (total + safety_margin < budget) ? (budget - safety_margin - total) : 0;
    const uint32_t extra_pages = uint32_t(std::min<size_t>(target_pages - min_pages, pool_avail / page_bytes));
    total_pages = min_pages + extra_pages;
    total += size_t(extra_pages) * page_bytes;
    total_kv_cap = total_pages * NC_PAGE_SIZE;
    total_draft_cap = total_kv_cap;
    fprintf(stderr,"nemochonk paged lanes %u/%u (spec %u) cap %u pool %u tok (%u pages x %u, gdp banks %u, ckpts %zu)\n",
            num_lanes, req_lanes, spec_lanes, m.cap, total_kv_cap, total_pages, NC_PAGE_SIZE, total_gdp_banks, ckpt_slots);
  } else {
    slots = prompt_slot_count(total,per_slot,budget);
    total += slots*per_slot;
    requested = std::clamp(dankattn::env_i_alias("DANKATTN_NC_LINEAGES",nullptr,2),1,8);
    side = uint32_t(std::clamp(dankattn::env_i_alias("DANKATTN_NC_SIDE_CAP",nullptr,16384),1,int(m.cap)));
    const size_t side_bytes=size_t(side)*(na*660+(m.has_mtp?1156:0)) +
                            (slots+1)*(snapshot+size_t(side)*sizeof(uint32_t)) + (2u<<20);
    if (slots && total+per_slot<=budget) {
      total+=per_slot;
      count=1;
      while (count<requested && total+side_bytes<=budget) {
        total+=side_bytes;
        ++count;
      }
    }
    if (slots)
      fprintf(stderr,"nemochonk prompt slots %zu lineages %zu/%zu side cap %u assistant %s\n",
              slots,std::max<size_t>(1,count),requested,count>1 ? side : 0,count ? "on" : "off");
  }
  lanes.resize(num_lanes);
  lanes[0] = {m.cap, 0, 0, banks, 0, 0, 0, 0};
  for (uint32_t l = 1; l < num_lanes; ++l) {
    const uint32_t gdp_off = (banks + side_banks * (l - 1)) * ng;
    lanes[l] = {m.cap, 0, gdp_off, side_banks, 0, 0, gdp_off, gdp_off};
  }
  mtl::check_wired_limit(total,m.C.dev);
  auto init_prompt=[&](Prompt& p, uint32_t capacity) {
    p.data.resize(snapshot);
    p.ids.reserve(capacity);
  };
  prompts.resize(slots);
  for (auto& p : prompts) init_prompt(p,m.cap);
  ckpts.resize(ckpt_slots);
  for (auto& c : ckpts) c.data.resize(snapshot);
  for (size_t i=0;i<count;++i) {
    auto& l=*m.lineages.emplace_back(std::make_unique<Lineage>());
    l.capacity=i ? side : m.cap;
    init_prompt(l.assistant,l.capacity);
    if (i) {
      l.prompts.resize(slots);
      for (auto& p : l.prompts) init_prompt(p,side);
    }
  }
  if (total>WIRED_LIMIT) mtl::die("NemoChonk wired budget exceeded");
  fprintf(stderr,"nemochonk %u blocks cap %u wired estimate %.2f GiB\n",layers,m.cap,total/1073741824.);
  lora_slots.clear();
  lora_slots.push_back(LoraSlot{"base", "", 1.0f, 0, {}}); // slot 0 = pure base model
  auto add_lora_slot = [&](const std::string& alias, const std::string& path, float scale_override) {
    auto host = nemochonk::lora::load_adapter(path, scale_override);
    nemochonk::lora::validate_targets(host, weights, D, m.cap > INDEX_TOPK);
    LoraSlot sl;
    sl.name = alias;
    sl.path = path;
    sl.scale = scale_override;
    // An explicit zero keeps its wire slot but must not disable fused
    // base kernels or allocate adapter buffers.
    if (scale_override == 0) {
      fprintf(stderr, "nemochonk LoRA[%zu:%s] disabled by scale=0 (%s)\n",
              lora_slots.size(), alias.c_str(), path.c_str());
      lora_slots.push_back(std::move(sl));
      return;
    }
    sl.max_r = host.max_r;
    lora_max_r = std::max(lora_max_r, host.max_r);
    for (const auto& [name, ph] : host.pairs) {
      lora_gdp_gates |= name.ends_with(".gdp.w_decay") || name.ends_with(".gdp.w_beta");
      lora_router |= name.ends_with(".moe.gate");
      lora_mqa_wo |= name.ends_with(".mqa.wo");
      LoraGpuPair gp;
      gp.n = ph.n; gp.k = ph.k; gp.r = ph.r;
      gp.A = m.C.buf(ph.A.size() * sizeof(float));
      gp.B = m.C.buf(ph.B.size() * sizeof(float));
      std::memcpy(gp.A.contents, ph.A.data(), ph.A.size() * sizeof(float));
      std::memcpy(gp.B.contents, ph.B.data(), ph.B.size() * sizeof(float));
      sl.pairs.emplace(name, gp);
    }
    const size_t tmp_bytes = size_t(PFM) * sl.max_r * sizeof(float);
    const size_t slot_id = lora_slots.size();
    fprintf(stderr, "nemochonk LoRA[%zu:%s] loaded: %zu target matrices, max_r=%u, scale=%.8g, %.1f MiB (%s)\n",
            slot_id, alias.c_str(), sl.pairs.size(), sl.max_r, scale_override,
            (host.total_bytes + tmp_bytes) / 1048576.0, path.c_str());
    lora_slots.push_back(std::move(sl));
  };
  try {
    auto scale = [] {
      const char* value = std::getenv("DANKATTN_NC_LORA_SCALE");
      return value && *value ? lora::parse_scale(value) : 1.0f;
    };
    if (const char* list = std::getenv("DANKATTN_NC_LORAS"); list && *list) {
      for (const auto& spec : lora::parse_slots(list, scale()))
        add_lora_slot(spec.alias, spec.path, spec.scale);
    } else if (const char* path = std::getenv("DANKATTN_NC_LORA"); path && *path) {
      add_lora_slot("default", path, scale());
    }
  } catch (const std::exception& e) {
    mtl::die(("NemoChonk LoRA registration failed: " + string(e.what())).c_str());
  }
  if (lora_active()) {
    default_lora_slot = 1;
    // Multi-LoRA defaults to decode-only so pure base prompt rows can be shared.
    lora_decode_only = dankattn::env_b_alias("DANKATTN_NC_LORA_DECODE_ONLY", nullptr, lora_slots.size() > 2);
    for (auto& l : lanes) l.lora_id = default_lora_slot;
    fprintf(stderr, "nemochonk LoRA policy: slots=%zu default=%u decode_only=%d think_only=%d\n",
            lora_slots.size() - 1, default_lora_slot, int(lora_decode_only), int(lora_think_only));
  }
  if (dsa_locality) {
    for (uint32_t l = 0; l < N_DSA; ++l)
      dsa_loc_sel[l] = m.C.buf(INDEX_TOPK * sizeof(uint32_t));
  }
  string root=mtl::tree_root()+"/engine/kernels/";
  core=mtl::slurp(root+"nemochonk.metal");
  if (lora_active()) core+="\n"+mtl::slurp(root+"nemochonk_lora.metal");
  if (mx_lut_pipe) core.insert(0, "#define NC_MX_LUT_PIPE 1\n");
  if (mx4_tglut) core.insert(0, "#define NC_MX4_TGLUT 1\n");
  if (mx4_grp_pipe) core.insert(0, "#define NC_MX4_GRP_PIPE 1\n");
  if (mx4_grp_pipe_multi) core.insert(0, "#define NC_MX4_GRP_PIPE_MULTI 1\n");
  if (gdp_bits==pack::W8 || cache_i8) {
    if (use_w8_i8 || cache_i8) core+="\n#define NC_W8_PF_I8 1\n";
    if (w8_pf_opt) core+="\n#define NC_W8_PF_OPT 1\n";
    if (w8_pf_pipe) core+="\n#define NC_W8_PF_PIPE 1\n";
    core+="\n"+mtl::slurp(root+"nemochonk_gdp_q8.metal");
    if (use_q4a) core+="\n"+mtl::slurp(root+"nemochonk_gdp_q4a.metal");
  }
  if (combine_stripe || quant_solo) core+="\n"+mtl::slurp(root+"nemochonk_solo.metal");
  gdp_src=mtl::slurp(root+(gdp_wave ? "nemochonk_gdp_wave.metal" : "nemochonk_gdp.metal"));
  if (gdp_fuse_m) gdp_src.insert(0, "#define NC_GDP_FUSE_M 1\n");
  if (lora_gdp_gates) gdp_src.insert(0, "#define NC_GDP_LORA_GATES 1\n");
  if (gdp_wave)
    gdp_src.insert(0, "#define NC_GDP_WAVE_ROWS " + std::to_string(gdp_wave->rows) +
                      "\n#define NC_GDP_WAVE_SGS " + std::to_string(gdp_wave->sgs) + "\n");
  dsa_src=mtl::slurp(root+"nemochonk_dsa.metal");
  mm_src=mtl::slurp(root+"mm2.metal");
  for (size_t i=0;i<pso_count;++i) {
    std::string_view fn = names[i];
    if (i==nc_stripe_combine && !combine_stripe) continue;
    if (i==nc_solo_quant && !quant_solo) continue;
    if (i==nc_idx_scores_mpp_lanes && !index_mpp) continue;
    if (fn.starts_with("nc_lora_") && !lora_active()) continue;
    if (i==nc_dsa_merge_lora) {
      if (lora_mqa_wo) psos[i] = m.C.pipe(dsa_src,"nc_dsa_merge",{{"NC_DSA_LORA_WO","1"}});
      continue;
    }
    if (i==nc_gdp_wave && !gdp_wave) continue;
    if (i==nc_w8_pf_quant || i==nc_mx_pf_quant) {
      if (i==nc_w8_pf_quant ? use_w8_i8 : cache_i8)
        psos[i] = m.C.pipe(mm_src,"frag_q8",{{"GS","64"},{"XMASK","1"}});
      continue;
    }
    if (i==nc_w8_pf_i8 && !use_w8_i8) continue;
    if (i==nc_pf_i8_float && !use_w8_i8 && !cache_i8) continue;
    if (i==nc_pf_i8_relu && !(cache_i8 && mx_i8 && fuse_dense)) continue;
    if (fn.starts_with("nc_w8_batch_") && !batch_draft_head) continue;
    if (fn.starts_with("nc_q4a_") && !use_q4a) continue;
    if (fn.starts_with("nc_w8_") && gdp_bits!=pack::W8) continue;
    if (fn.find("_lmhead_")!=std::string_view::npos && i!=draft_argmax && i!=draft_pair &&
        !(i==nc_w8_lmhead_logits_indexed && lmhead_bits==pack::W8 && shortlist_prefix && !draft_head)) continue;
    bool dsa = fn.starts_with("nc_dsa") || fn.starts_with("nc_kv") ||
               fn.starts_with("nc_idx") || fn == "nc_layernorm_f32";
    psos[i] = m.C.pipe(dsa ? dsa_src : fn.starts_with("nc_gdp") ? gdp_src : core,names[i]);
    if (i == nc_gdp_wave && (psos[i].threadExecutionWidth != 32 ||
                             gdp_wave->threads() > psos[i].maxTotalThreadsPerThreadgroup))
      mtl::die("DANKATTN_NC_GDP_SGS exceeds the GDP wave pipeline limit or SIMD width is not 32");
  }
  // mtl::Ctx::pipe uses MTLMathModeSafe + MTLMathFloatingPointFunctionsPrecise.
  // Ctx::heap creates shared placement storage with MTLHazardTrackingModeTracked.
  heap=m.C.heap(arena);
  m.logits=tmp("logits",MAXM*VOCAB*4);
  m.C.track=true;
  if (cache_i8) {
    for (auto* w : selected) {
      w->pf_codes=m.C.buf(w->data.bytes);
      w->pf_scales=m.C.buf(w->data.bytes/32);
    }
    auto jobs=selected.data();
    dispatch_apply(selected.size(),DISPATCH_APPLY_AUTO,^(size_t i) {
      auto& w=*jobs[i];
      auto view=[](const Raw& r) { return static_cast<const uint8_t*>(r.b.contents)+r.off; };
      if (!mx_pf::convert(view(w.data),view(w.aux),w.n,w.k,
                          static_cast<int8_t*>(w.pf_codes.contents),
                          static_cast<mx_pf::Half*>(w.pf_scales.contents)))
        mtl::die("invalid MXFP8 or unrepresentable INT8 prefill scale");
    });
    fprintf(stderr,"MX prefill INT8 g64 %zu tensors %zu bytes\n",selected.size(),cache_bytes);
  }
  if (shortlist_prefix) {
    shortlist_ids=m.C.buf(shortlist_bytes);
    auto* ids=static_cast<uint32_t*>(shortlist_ids.contents);
    for (uint32_t i=0;i<shortlist_prefix;++i) ids[i]=i;
    // Paged lanes rebuild the shared list when a lane retires.
    shortlist_count = shortlist_prefix;
    shortlist_seen.resize((VOCAB-shortlist_prefix+7)/8);
  }
  slot.state=m.C.buf(total_gdp_banks*state_bytes);
  slot.conv=m.C.buf(total_gdp_banks*conv_bytes);
  page_table=m.C.buf(size_t(MAXM)*NC_MAX_PAGES*sizeof(uint32_t));
  {
    auto* pt = static_cast<uint32_t*>(page_table.contents);
    for (uint32_t l = 0; l < MAXM; ++l)
      for (uint32_t p = 0; p < NC_MAX_PAGES; ++p)
        pt[size_t(l) * NC_MAX_PAGES + p] = p < total_pages ? p : 0u;
  }
  if (paged_mode) {
    phys_pages.resize(total_pages);
    free_pages.reserve(total_pages);
    for (uint32_t p = total_pages; p > 0; --p) free_pages.push_back(p - 1);
  }
  auto cache=[&](bool fp8, uint32_t capacity) {
    auto buf=[&](size_t stride){ return m.C.buf(stride*capacity); };
    return KV{buf(fp8?256:512),buf(fp8?256:512),fp8?buf(8):tmp("dummy"),
              fp8?buf(8):tmp("dummy"),buf(128),buf(4)};
  };
  for (uint32_t a=0;a<na;++a) slot.trunk.push_back(cache(true,total_kv_cap));
  if (m.has_mtp) slot.draft=cache(false,total_draft_cap);
  for (size_t i=1;i<count;++i) {
    auto& l=*m.lineages[i];
    for (uint32_t a=0;a<na;++a) l.trunk.push_back(cache(true,side));
    if (m.has_mtp) l.draft=cache(false,side);
  }
  m.C.track=false;
  m.gpu.init(m.C.dev);
  m.gpu.add_heap(heap);
  m.gpu.add_buffers(files);
  m.gpu.add_buffers(m.C.made);
  if (lora_active()) {
    std::vector<Buffer> lbufs;
    for (size_t s = 1; s < lora_slots.size(); ++s)
      for (const auto& [_, gp] : lora_slots[s].pairs) { lbufs.push_back(gp.A); lbufs.push_back(gp.B); }
    m.gpu.add_buffers(lbufs);
  }
  if (dsa_locality) {
    std::vector<Buffer> dbufs(dsa_loc_sel.begin(), dsa_loc_sel.end());
    m.gpu.add_buffers(dbufs);
  }
  if (paged_mode) {
    if (const char* kv_dir = std::getenv("DANKATTN_NC_KV_DIR"); kv_dir && *kv_dir) {
      uint64_t fp = 14695981039346656037ull;
      {
        std::ifstream mf(dir + "/manifest.json", std::ios::binary);
        std::string ms((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
        fp = nemochonk::kvstore::fnv1a_64(ms.data(), ms.size(), fp);
      }
      // The same manifest can serve different GDP overlays and quantized
      // prefill paths. Their hidden state, KV and saved logits may differ.
      const uint64_t cfg_sig[] = {
          N_GDP, N_DSA, NC_PAGE_SIZE, TRUNK_FP8_KV, m.has_mtp, PFM, MAXM, tail_fold_enabled(),
          gdp_bits, lmhead_bits, use_q4a, mx_i8, dsa_i8, use_w8_i8,
      };
      fp = nemochonk::kvstore::fnv1a_64(cfg_sig, sizeof(cfg_sig), fp);
      if (lora_active() && !lora_decode_only) {
        // The on-disk slot numbers refer to this immutable set of weights.
        // Hash the loaded values once, in stable order. A file may be replaced
        // at the same path between restarts, including its alpha/r metadata.
        auto include = [&](const void* data, size_t size) {
          fp = nemochonk::kvstore::fnv1a_64(data, size, fp);
        };
        for (size_t s = 1; s < lora_slots.size(); ++s) {
          const auto& sl = lora_slots[s];
          const uint64_t settings[] = {s, sl.pairs.size(), uint64_t(lora_think_only)};
          include(settings, sizeof(settings));
          include(&sl.scale, sizeof(sl.scale));
          std::map<string, const LoraGpuPair*> ordered;
          for (const auto& [name, pair] : sl.pairs) ordered.emplace(name, &pair);
          for (const auto& [name, pair] : ordered) {
            const uint64_t shape[] = {name.size(), pair->n, pair->k, pair->r};
            include(shape, sizeof(shape));
            include(name.data(), name.size());
            include(pair->A.contents, size_t(pair->r) * pair->k * sizeof(float));
            include(pair->B.contents, size_t(pair->r) * pair->n * sizeof(float));
          }
        }
      } else {
        const char* tag = "base_pf";
        fp = nemochonk::kvstore::fnv1a_64(tag, 7, fp);
      }
      const uint64_t quota_gib = dankattn::env_u_alias("DANKATTN_NC_KV_DISK_GIB", nullptr, 64);
      const uint32_t min_toks = dankattn::env_u_alias("DANKATTN_NC_KV_MIN_TOKENS", nullptr, 1024);
      const char* codec = std::getenv("DANKATTN_NC_KV_CODEC");
      const bool use_lz4 = !(codec && std::string_view(codec) == "raw");
      if (kv_store.init(kv_dir, fp, quota_gib, min_toks, use_lz4)) {
        fprintf(stderr, "nemochonk kv_store: dir=%s ckpts=%zu pages=%zu disk=%.1f MiB quota=%llu GiB min_tok=%u lz4=%d\n",
                kv_dir, kv_store.ckpts.size(), kv_store.page_sizes.size(), kv_store.total_bytes / 1048576.0,
                (unsigned long long)quota_gib, min_toks, int(use_lz4));
      } else {
        fprintf(stderr, "nemochonk kv_store: failed to initialize %s\n", kv_dir);
      }
    }
  }
  keeper.start({m.gpu.own_rs},1000);
}
Model::Model(const string& pack,uint32_t capacity,bool serving) : cap(capacity) {
  impl=std::make_unique<Impl>(*this,pack,serving);
  reset();
}
Model::~Model() {
  gpu.wait_copies();
  if (impl && impl->dsa_locality) impl->dsa_loc_stats.dump("final");
  if (impl && impl->kv_store.enabled) impl->kv_store.report("final");
}

// Speculative verification rotates the GDP banks. Copy the active bank
// out of that rotation, and restore into bank zero. KV/index writes only
// append past the saved positions, including the shifted draft position.
void Model::Impl::copy_prompt(Prompt& prompt, bool restore, bool with_logits) {
  m.gpu.wait_copies();
  auto* cursor = prompt.data.data();
  auto transfer = [&](Buffer buf, size_t offset, size_t bytes) {
    auto* live = static_cast<unsigned char*>(buf.contents) + offset;
    if (restore) memcpy(live,cursor,bytes);
    else memcpy(cursor,live,bytes);
    cursor += bytes;
  };
  const size_t lane_bank = lanes.empty() ? 0 : (lanes[active_lane].gdp_base / ng);
  for (Buffer buf : {slot.state, slot.conv}) {
    size_t bytes = buf.length / total_gdp_banks;
    transfer(buf, restore ? lane_bank * bytes : (read_base/ng)*bytes, bytes);
  }
  if (prompt.speculative && m.has_mtp)
    transfer(tmp("hidden"),0,prompt.pending*D*sizeof(float));
  // Sampling can modify the live logits. Keep the raw final row in the slot.
  if (with_logits) {
    constexpr size_t bytes = VOCAB*sizeof(float);
    if (restore) last_logit_row = 0;
    transfer(m.logits,last_logit_row*bytes,bytes);
  }
}

uint32_t Model::full_capacity() const {
  return lineages.empty() ? cap : lineages.front()->capacity;
}

void Model::select_lineage(Rows ids, bool spec, uint32_t max_new, bool text) {
  if (lineages.empty()) return;
  const uint32_t adapter = impl->prompt_adapter(impl->active_lane);
  const size_t need=ids.size()+size_t(max_new);
  if (need>full_capacity()) mtl::die("request exceeds lineage capacity");
  size_t chosen=0, longest=0;
  for (size_t i=0;i<lineages.size();++i) {
    auto& l=*lineages[i];
    auto consider=[&](const Impl::Prompt& p) {
      if (text && p.ids.size()>longest && matches(p,ids,spec,has_mtp,adapter)) {
        chosen=i;
        longest=p.ids.size();
      }
    };
    consider(l.assistant);
    for (auto& p : i==active ? impl->prompts : l.prompts) consider(p);
  }
  // Fill an empty primary first. Once occupied, recycle the least recently
  // used side that can hold the entire request, including verification.
  if (!longest && lineages[0]->used) {
    for (size_t i=1;i<lineages.size();++i)
      if (need<=lineages[i]->capacity && (!chosen || lineages[i]->used<lineages[chosen]->used))
        chosen=i;
  }
  auto activate=[&](size_t index) {
    if (index==active) return;
    gpu.wait_copies();
    auto exchange=[&](Lineage& l) {
      impl->slot.trunk.swap(l.trunk);
      if (has_mtp) std::swap(impl->slot.draft,l.draft);
      impl->prompts.swap(l.prompts);
    };
    exchange(*lineages[active]);
    exchange(*lineages[index]);
    active=index;
    cap=lineages[index]->capacity;
    impl->slot.image_positions.clear();
    impl->slot.embeddings.clear();
  };
  if (need>lineages[chosen]->capacity) {
    // A growing side conversation needs the primary. Copy only its valid
    // prefix once, including shifted draft KV, before retiring the side.
    activate(0);
    auto& src=*lineages[chosen];
    gpu.wait_copies();
    auto copy_kv=[](KV& dst, const KV& from, size_t n, bool fp8) {
      auto copy=[&](Buffer d, Buffer s, size_t stride) {
        memcpy(d.contents,s.contents,n*stride);
      };
      copy(dst.k,from.k,fp8?256:512);
      copy(dst.v,from.v,fp8?256:512);
      if (fp8) {
        copy(dst.sk,from.sk,8);
        copy(dst.sv,from.sv,8);
      }
      copy(dst.index,from.index,128);
      copy(dst.scale,from.scale,4);
    };
    for (size_t a=0;a<src.trunk.size();++a)
      copy_kv(impl->slot.trunk[a],src.trunk[a],longest,true);
    auto promote=[&](Impl::Prompt& dst, Impl::Prompt& p) {
      dst.ids.clear();
      if (matches(p,ids,spec,has_mtp,adapter)) {
        dst=p;
        if (has_mtp && spec && p.ids.size()==longest)
          copy_kv(impl->slot.draft,src.draft,p.mtp_pos,false);
      }
      p.ids.clear();
    };
    for (size_t i=0;i<src.prompts.size();++i) promote(impl->prompts[i],src.prompts[i]);
    promote(lineages[0]->assistant,src.assistant);
    src.used=0;
  } else {
    activate(chosen);
  }
}

void Model::save_assistant(Rows ids, uint32_t pending, bool spec) {
  if (lineages.empty() || !cache_generated_rows(impl->active_lane) || ids.size()!=pos || !pending || pending>MAXM || pending>pos ||
      !impl->slot.image_positions.empty() || (spec && has_mtp && mtp_pos+pending!=pos)) return;
  auto& p=lineages[active]->assistant;
  p.adapter=impl->prompt_adapter(impl->active_lane);
  p.pending=pending;
  p.mtp_pos=mtp_pos;
  p.speculative=spec;
  // Verification may have projected rejected rows after the committed
  // prefix. A replay without projection leaves those verification logits.
  impl->last_logit_row=pending-1;
  impl->copy_prompt(p,false,true);
  p.ids.assign(ids.begin(),ids.end());
}

size_t Model::prompt_slots() const {
#ifdef __OBJC__
  if (impl->paged_mode) return impl->ckpts.size();
#endif
  return impl->prompts.size();
}

void Model::shortlist_reset() {
  auto& p=*impl;
  if (!p.shortlist_prefix) return;
  std::fill(p.shortlist_seen.begin(),p.shortlist_seen.end(),0);
  p.shortlist_count=p.shortlist_prefix;
}

void Model::shortlist_add(Rows ids) {
  auto& p=*impl;
  if (!p.shortlist_prefix) return;
  auto* out=static_cast<uint32_t*>(p.shortlist_ids.contents);
  for (auto t : ids) {
    if (t<p.shortlist_prefix || t>=VOCAB) continue;
    const auto i=t-p.shortlist_prefix;
    auto& byte=p.shortlist_seen[i/8];
    const uint8_t bit=1u<<(i%8);
    if (byte & bit) continue;
    byte |= bit;
    out[p.shortlist_count++]=t;
  }
}

void Model::discard_prompt() {
#ifdef __OBJC__
  if (impl->paged_mode) {
    impl->release_lane_pages_impl(impl->active_lane);
    return;
  }
  if (!lineages.empty()) {
    lineages[active]->assistant.ids.clear();
    lineages[active]->used=0;
  }
#endif
  for (auto& p : impl->lane_prompts(impl->active_lane)) p.ids.clear();
  if (impl->active_lane < impl->lanes.size()) impl->lanes[impl->active_lane].last_used = 0;
}

void Model::save_prompt(Rows ids, uint32_t pending, bool speculative, bool with_logits) {
  const uint32_t adapter = impl->prompt_adapter(impl->active_lane);
#ifdef __OBJC__
  if (!cache_generated_rows(impl->active_lane) && pos > impl->lanes[impl->active_lane].prompt_end) return;
  if (impl->paged_mode) {
    if (impl->ckpts.empty()) return;
    if (ids.size() != pos || !pos || pending > MAXM || pending > pos ||
        (impl->active_lane == 0 && !impl->slot.image_positions.empty()) ||
        (speculative && (!pending || (has_mtp && mtp_pos + pending != pos)))) return;
    const uint32_t npages = (pos + NC_PAGE_SIZE - 1u) / NC_PAGE_SIZE;
    auto& L = impl->lanes[impl->active_lane];
    if (L.pages.size() < npages) return;
    const uint64_t parent_id = L.base_ckpt_id;
    // Retain possible branch points even before a second client arrives.
    // Never infer duplicate identity from length, or rewrite a pinned slot.
    Impl::RadixCkpt* dst = nullptr;
    for (auto& c : impl->ckpts) {
      if (!impl->ckpt_valid(c)) {
        if (!c.active_refs && !dst) dst = &c;
        continue;
      }
      if (c.adapter != adapter || c.speculative != speculative || c.ids.size() != ids.size() ||
          !std::equal(c.ids.begin(), c.ids.end(), ids.begin())) continue;
      if (c.has_logits || !with_logits) {
        L.base_ckpt_id = c.ckpt_id;
        L.last_used = c.last_used = ++clock_tick;
        c.gd_base = impl->gd_inflation;
        ++c.gd_hits;
        if (with_logits) impl->pin_lane_ckpt(impl->active_lane, c);
        if (impl->kv_store.enabled) {
          gpu.wait_copies();
          impl->kv_store.save_checkpoint(c.ids.data(), c.ids.size(), c.pages.data(), uint32_t(c.pages.size()),
                                         impl->kv_buffers_view(c.speculative), c.data.data(), impl->snapshot_bytes(c),
                                         c.mtp_pos, c.pending, c.speculative, c.has_logits, false, c.adapter,
                                         c.page_gens, c.ckpt_id);
        }
        return;
      }
      // Upgrading an assistant boundary needs a fresh logits snapshot.
      if (!c.active_refs) { dst = &c; break; }
    }
    if (!dst) {
      // Under pressure protect fanout, then the current parent. A long
      // linear conversation has at most one child per node and ages by LRU.
      for (auto& c : impl->ckpts) c.branch_count = 0;
      for (const auto& child : impl->ckpts)
        if (auto* parent = impl->find_ckpt_by_id(child.parent_ckpt_id))
          ++parent->branch_count;
      // Rebuild cost in tokens: those past the nearest valid ancestor still in
      // the cache, plus a fixed prefill overhead (~40 ms, about 192 tokens of
      // Prime v2 prefill on the M5 Ultra), weighted by how often it was used.
      auto cost = [&](const Impl::RadixCkpt& c) {
        size_t base = 0;
        for (auto* p = impl->find_ckpt_by_id(c.parent_ckpt_id); p; p = impl->find_ckpt_by_id(p->parent_ckpt_id))
          if (impl->ckpt_valid(*p)) { base = p->ids.size(); break; }
        return double(c.gd_hits) * (double(c.ids.size() > base ? c.ids.size() - base : 0) + 192.0);
      };
      auto rank = [&](const auto& c) {
        // A coalesced fanout has just one child here, the shared extension.
        // Protect the original return point while that child still exists.
        const bool fanout = c.branch_count >= 2 || (c.branch_count && c.shared_parent);
        return std::pair{fanout ? 2 : c.ckpt_id == parent_id ? 1 : 0,
                         impl->ckpt_lru ? double(c.last_used) : c.gd_base + cost(c)};
      };
      for (auto& c : impl->ckpts) {
        if (c.active_refs) continue;
        if (!dst || rank(c) < rank(*dst)) dst = &c;
      }
      if (!dst) { if (impl->trace_cache) ++impl->stats.pinned; return; }
      if (impl->trace_cache) ++impl->stats.replaced;
      if (!impl->ckpt_lru) impl->gd_inflation = std::max(impl->gd_inflation, rank(*dst).second);
    }
    if (impl->trace_cache && dst->ckpt_id && !impl->ckpt_valid(*dst)) ++impl->stats.invalidated;
    dst->ckpt_id = ++impl->next_ckpt_id;
    dst->parent_ckpt_id = impl->find_ckpt_by_id(parent_id) ? parent_id : 0;
    dst->adapter = adapter;
    dst->pending = pending ? pending : 1u;
    dst->mtp_pos = speculative ? mtp_pos : 0;
    dst->speculative = speculative;
    dst->has_logits = with_logits;
    dst->last_used = ++clock_tick;
    dst->gd_base = impl->gd_inflation;
    dst->gd_hits = 1;
    dst->shared_parent = false;
    dst->pages.assign(L.pages.begin(), L.pages.begin() + npages);
    dst->page_gens.resize(npages);
    for (uint32_t i = 0; i < npages; ++i) {
      const uint32_t pid = dst->pages[i];
      dst->page_gens[i] = impl->phys_pages[pid].gen;
      impl->phys_pages[pid].last_used = ++impl->page_clock;
    }
    impl->copy_prompt(*dst, false, with_logits);
    dst->ids.assign(ids.begin(), ids.end());
    if (std::getenv("DANKATTN_NC_CKPT_DEBUG")) {
      size_t valid_n = 0;
      for (const auto& c : impl->ckpts) if (impl->ckpt_valid(c)) ++valid_n;
      fprintf(stderr, "ckpt save lane=%u len=%zu wlog=%d spec=%d pend=%u slot=%td valid=%zu/%zu\n",
              impl->active_lane, ids.size(), int(with_logits), int(speculative), pending,
              dst - impl->ckpts.data(), valid_n, impl->ckpts.size());
    }
    L.base_ckpt_id = dst->ckpt_id;
    L.last_used = dst->last_used;
    if (with_logits) impl->pin_lane_ckpt(impl->active_lane, *dst);
    if (impl->kv_store.enabled) {
      gpu.wait_copies();
      impl->kv_store.save_checkpoint(dst->ids.data(), dst->ids.size(), dst->pages.data(), uint32_t(dst->pages.size()),
                                     impl->kv_buffers_view(dst->speculative), dst->data.data(), impl->snapshot_bytes(*dst),
                                     dst->mtp_pos, dst->pending, dst->speculative, dst->has_logits, false, dst->adapter,
                                     dst->page_gens, dst->ckpt_id);
    }
    return;
  }
#endif
  auto& slots = impl->lane_prompts(impl->active_lane);
  if (slots.empty()) return;
  if (ids.size()!=pos || !pending || pending>MAXM || pending>pos ||
      (impl->active_lane == 0 && !impl->slot.image_positions.empty()) ||
      (speculative && has_mtp && mtp_pos+pending!=pos)) return discard_prompt();

#ifdef __OBJC__
  if (!lineages.empty()) lineages[active]->used=++clock_tick;
#endif
  if (impl->active_lane < impl->lanes.size()) impl->lanes[impl->active_lane].last_used = ++clock_tick;
  // Resume left only ancestors. Reuse an equal boundary or the first free slot.
  auto it = std::find_if(slots.begin(),slots.end(),[&](const auto& p) {
    return p.ids.empty() || p.ids.size()==pos;
  });
  if (it==slots.end()) {
    // Keep the root and recycle the oldest middle buffer without copying its data.
    if (slots.size()>2) std::rotate(slots.begin()+1,slots.begin()+2,slots.end());
    it = slots.end()-1;
  }
  it->adapter = adapter;
  it->pending = pending;
  it->mtp_pos = mtp_pos;
  it->speculative = speculative;
  impl->copy_prompt(*it,false,with_logits);
  it->ids.assign(ids.begin(),ids.end());
}

uint32_t Model::resume_prompt(Rows ids, bool speculative) {
  if (ids.empty()) return 0;
  const uint32_t adapter = impl->prompt_adapter(impl->active_lane);
#ifdef __OBJC__
  if (impl->paged_mode) {
    const auto previous = impl->lanes[impl->active_lane].pinned_ckpt_id;
    impl->release_lane_pages_impl(impl->active_lane);
    auto* best = impl->radix_match(ids, speculative);
    if (const auto* dbest = impl->preferred_disk_match(ids, speculative, adapter, best)) {
      // A restore can recycle unpinned pages before an I/O error. Dropping
      // its pins cannot undo those writes or restore the old generations.
      if (auto* restored = impl->restore_disk_ckpt(*dbest)) best = restored;
      else if (best && !impl->ckpt_valid(*best)) best = impl->radix_match(ids, speculative);
    }
    // Count reasons only at actual mount attempts, never during scheduler probes.
    // A reason can accompany a partial hit if a longer boundary was unusable.
    if (impl->trace_cache) {
      ++impl->stats.resumes;
      bool stale = false, draft = false, no_logits = false, any = false;
      size_t matched = 0;
      for (const auto& c : impl->ckpts) {
        const auto n = c.ids.size();
        if (c.adapter != adapter || !n || n > ids.size() ||
            !std::equal(c.ids.begin(), c.ids.end(), ids.begin())) continue;
        any = true;
        matched = std::max(matched, n);
        if (best && n <= best->ids.size()) continue;
        if (!impl->ckpt_valid(c)) stale = true;
        else if (n == ids.size() && !c.has_logits) no_logits = true;
        else if (c.speculative && has_mtp && !c.valid_draft()) draft = true;
      }
      impl->stats.matched_tokens += matched;
      if (!any) ++impl->stats.absent;
      impl->stats.stale += stale;
      impl->stats.draft += draft;
      impl->stats.no_logits += no_logits;
    }
    if (!best) {
      if (impl->trace_cache) { ++impl->stats.miss; impl->report_cache(); }
      return 0;
    }
    const uint32_t n = uint32_t(best->ids.size());
    auto& L = impl->lanes[impl->active_lane];
    auto* pt = static_cast<uint32_t*>(impl->page_table.contents) + size_t(impl->active_lane) * NC_MAX_PAGES;
    const bool resume_spec = speculative && best->speculative;
    const uint32_t writable_from = best->writable_from(speculative && has_mtp);
    if (!mount_checkpoint_pages(*impl, L.pages, best->pages, n, writable_from)) {
      std::fill_n(pt, NC_MAX_PAGES, 0u);
      impl->last_resume_was_spec = false;
      if (impl->trace_cache) { ++impl->stats.mount_failed; impl->report_cache(); }
      return 0;  // The caller resets and prefills cold.
    }
    std::copy(L.pages.begin(), L.pages.end(), pt);
    if (impl->trace_cache) {
      if (n == ids.size()) ++impl->stats.exact;
      else ++impl->stats.partial;
      impl->stats.reused_tokens += n;
      impl->report_cache();
    }
    impl->copy_prompt(*best, true, n == ids.size());
    impl->read_base = impl->write_base = L.gdp_base;
    impl->prefixes = 0;
    pos = n;
    if (impl->lora_think_only) impl->in_think = think_prefix(ids.first(pos));
    mtp_pos = best->mtp_pos;
    shortlist_add(ids.first(pos));
    best->last_used = ++clock_tick;
    best->gd_base = impl->gd_inflation;
    ++best->gd_hits;
    L.last_used = best->last_used;
    L.base_ckpt_id = best->ckpt_id;
    impl->last_resume_was_spec = resume_spec;
    // Another lane built a longer prefix while this request was waiting.
    // Count the old checkpoint as a fork even though the lanes now share
    // a single continuation. This is an eviction preference, never a pin.
    if (previous && previous != best->ckpt_id) {
      auto* prior = impl->find_ckpt_by_id(previous);
      if (prior && prior->ids.size() < n) {
        prior->shared_parent = true;
      }
    }
    impl->pin_lane_ckpt(impl->active_lane, *best);
    impl->sync_active_to_lane();
    return best->pending;
  }
#endif
  auto& slots = impl->lane_prompts(impl->active_lane);
  const uint32_t lane_base = impl->lanes.empty() ? 0u : impl->lanes[impl->active_lane].gdp_base;
  auto restore=[&](auto& p) {
    impl->copy_prompt(p,true,p.ids.size()==ids.size());
    impl->read_base=impl->write_base=lane_base;
    impl->prefixes=0;
    pos = uint32_t(p.ids.size());
#ifdef __OBJC__
    if (impl->lora_think_only) impl->in_think = think_prefix(ids.first(pos));
#endif
    mtp_pos = p.mtp_pos;
    if (impl->lanes.size() <= 1) shortlist_reset();
    shortlist_add(ids.first(pos));
    if (impl->active_lane < impl->lanes.size()) {
      impl->lanes[impl->active_lane].last_used = ++clock_tick;
      impl->sync_active_to_lane();
    }
    return p.pending;
  };
  // The assistant checkpoint is always the youngest descendant. Consume
  // it before saving a new prompt, even on an exact assistant retry.
#ifdef __OBJC__
  if (!lineages.empty()) {
    auto& p=lineages[active]->assistant;
    const auto pending=matches(p,ids,speculative,has_mtp,adapter) ? restore(p) : 0;
    p.ids.clear();
    if (pending) return pending;
  }
#endif
  // Drop skipped descendants before the first write to shared KV rows.
  for (auto it=slots.rbegin(); it!=slots.rend(); ++it) {
    auto& p=*it;
    if (p.ids.empty()) continue;
    if (matches(p,ids,speculative,has_mtp,adapter)) return restore(p);
    p.ids.clear();
  }
  return 0;
}

Rows Model::restored_greedy() {
  // Match nc_argmax_logits even for ties, signed zeros and NaNs.
  NcWinner best{0,UINT32_MAX};
  const float* scores = row(0);
  for (uint32_t i=0; i<VOCAB; ++i)
    best = nc_best(best,nc_candidate(std::bit_cast<uint32_t>(scores[i]),i));
  auto tokens = impl->tmp("greedy_tokens",MAXM*sizeof(uint32_t));
  auto* out = static_cast<uint32_t*>(tokens.contents);
  out[0] = best.token;
  return Rows(out,1);
}

void Model::reset() {
  if (impl->lanes.size() <= 1) shortlist_reset();
  discard_prompt();
  gpu.wait_copies();
  pos=mtp_pos=0;
  if (impl->lora_think_only) impl->in_think = false;
  auto& s=impl->slot;
  const uint32_t base = impl->lanes.empty() ? 0u : impl->lanes[impl->active_lane].gdp_base;
  impl->read_base=impl->write_base=base;
  impl->prefixes=0;
  const size_t bank_idx = base / impl->ng;
  const size_t state_bank = s.state.length / impl->total_gdp_banks;
  const size_t conv_bank = s.conv.length / impl->total_gdp_banks;
  memset(static_cast<char*>(s.state.contents) + bank_idx * state_bank, 0, state_bank);
  memset(static_cast<char*>(s.conv.contents) + bank_idx * conv_bank, 0, conv_bank);
  if (impl->active_lane == 0) {
    s.image_positions.clear();
    s.embeddings.clear();
  }
  impl->sync_active_to_lane();
}
void Model::save() {
  // Preserve the current bank. The first step writes the next bank,
  // and subsequent steps can update that bank in place (including vtest).
#ifdef __OBJC__
  if (impl->lora_think_only) impl->saved_in_think = impl->in_think;
#endif
  impl->saved_pos=pos;
  impl->saved_mtp=mtp_pos;
  impl->saved_base=impl->read_base;
  impl->prefixes=0;
  impl->write_base=(impl->read_base+impl->ng)%(impl->banks*impl->ng);
}
bool Model::select_prefix(uint32_t keep) {
  if (!keep || keep>impl->prefixes) return false;
  if (keep <= NC_GDP_PREFIXES) {
    impl->read_base=impl->write_base=nc_gdp_prefix_slot(impl->write_base,impl->ng,keep);
  } else {
#ifdef __OBJC__
    // Replace the rejected full-span bank in place. Both the checkpoint
    // and the fourth prefix remain intact, even across bank wraparound.
    @autoreleasepool {
      auto& p=*impl;
      const auto src=nc_gdp_prefix_slot(p.write_base,p.ng,NC_GDP_PREFIXES);
      NcGdpArgs a{keep,src,p.saved_pos,p.write_base,0};
      p.begin(keep);
      p.run(Impl::nc_gdp_replay_tape,grid(GDP_HEADS*4+3*QKV/(4*128),p.ng),128,
            {p.tmp("mixed",PFM*QKV*4),p.slot.state,p.slot.conv},a,3);
      p.end();
    }
#else
    return false;  // The synchronous decoder harness has no GPU tape.
#endif
  }
  impl->prefixes=0;
  // Target KV and hidden rows already contain the prefix. Shifted MTP
  // still ends at the pre-verify position and catches up on the next draft.
  pos=impl->saved_pos+keep;
#ifdef __OBJC__
  // Only an unsplit verify has prefix banks. Its sole possible delimiter
  // is the final row, which a proper prefix necessarily rejects.
  if (impl->lora_think_only) impl->in_think = impl->saved_in_think;
  impl->sync_active_to_lane();
#endif
  return true;
}
void Model::restore() {
  // KV and index caches are append-only. Position limits their visible prefix.
  impl->prefixes=0;
  pos=impl->saved_pos;
  mtp_pos=impl->saved_mtp;
  impl->read_base=impl->write_base=impl->saved_base;
#ifdef __OBJC__
  if (impl->lora_think_only) impl->in_think = impl->saved_in_think;
  impl->sync_active_to_lane();
#endif
}
static void validate(Rows ids, uint32_t remaining, uint32_t max_rows) {
  if (ids.empty() || ids.size()>max_rows || ids.size()>remaining ||
      *std::max_element(ids.begin(),ids.end())>=VOCAB) mtl::die("invalid step");
}
void Model::step(Rows ids, bool want_logits, bool prefill) {
  validate(ids,cap-pos,prefill ? PFM : MAXM);
  @autoreleasepool { impl->forward(ids,want_logits,prefill); }
}
Rows Model::step_greedy(Rows ids, bool prefill) {
  validate(ids,cap-pos,prefill ? PFM : MAXM);
  @autoreleasepool {
    auto tokens=impl->tmp("greedy_tokens",MAXM*sizeof(uint32_t));
    impl->forward(ids,true,prefill,tokens);
    return Rows((const uint32_t*)tokens.contents,ids.size()>MAXM ? 1 : ids.size());
  }
}

uint32_t Model::lane_count() const {
  return uint32_t(impl->lanes.size());
}
uint32_t Model::lane_capacity(uint32_t lane) const {
  if (lane >= impl->lanes.size()) mtl::die("lane_capacity out of range");
  return impl->lanes[lane].cap;
}
uint32_t Model::lane_pos(uint32_t lane) const {
  if (lane >= impl->lanes.size()) mtl::die("lane_pos out of range");
  return lane == impl->active_lane ? pos : impl->lanes[lane].pos;
}
size_t Model::lane_prefix_match(uint32_t lane, Rows ids, bool speculative) const {
  if (lane >= impl->lanes.size() || ids.empty()) return 0;
  if (impl->paged_mode) return radix_match_len(ids, speculative, impl->lanes[lane].lora_id);
  const uint32_t adapter = impl->prompt_adapter(lane);
  size_t best = 0;
  for (const auto& p : impl->lane_prompts(lane)) {
    if (p.ids.size() > best && matches(p, ids, speculative, has_mtp, adapter)) best = p.ids.size();
  }
  return best;
}
size_t Model::radix_match_len(Rows ids, bool speculative, uint32_t lora_id) const {
  if (!impl->paged_mode || ids.empty()) return 0;
  const uint32_t adapter = prompt_adapter(lora_id);
  const auto* best = impl->radix_match(ids, speculative, adapter);
  if (const auto* disk = impl->preferred_disk_match(ids, speculative, adapter, best)) return disk->ids.size();
  return best ? best->ids.size() : 0;
}
std::vector<PageRef> Model::radix_shared_pages(Rows ids, bool speculative, uint32_t lora_id) const {
  if (!impl->paged_mode || ids.empty()) return {};
  if (lora_id != UINT32_MAX && lora_id >= impl->lora_slots.size()) return {};
  const uint32_t adapter = prompt_adapter(lora_id);
  const auto* c = impl->radix_match(ids, speculative, adapter);
  // A disk restore can recycle the RAM match. A target-only hit can only
  // earn credit for a draft request once the decoder has switched to AR.
  if (!c || (speculative && !c->speculative) ||
      impl->preferred_disk_match(ids, speculative, adapter, c)) return {};
  const auto count = immutable_page_count(c->writable_from(speculative && has_mtp));
  std::vector<PageRef> refs;
  refs.reserve(count);
  for (size_t i = 0; i < count; ++i) refs.push_back({c->pages[i], c->page_gens[i]});
  return refs;
}
std::vector<PageRef> Model::pinned_shared_pages(bool speculative) const {
  if (!impl->paged_mode) return {};
  // A duplicate save can select an equivalent checkpoint backed by other
  // pages. Only the lane's own page table proves which pages it still pins.
  const auto& pages = impl->lanes[impl->active_lane].pages;
  const auto count = immutable_page_count(speculative && has_mtp ? std::min(pos, mtp_pos) : pos);
  if (count > pages.size()) return {};
  std::vector<PageRef> refs;
  refs.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    const auto pid = pages[i];
    if (pid >= impl->phys_pages.size() || !impl->phys_pages[pid].pin) return {};
    refs.push_back({pid, impl->phys_pages[pid].gen});
  }
  return refs;
}
uint64_t Model::radix_revision() const {
  return impl->next_ckpt_id;
}
bool Model::last_resumed_spec() const {
  return impl->last_resume_was_spec;
}
uint32_t Model::pool_available_pages() const {
  return impl->avail_pages();
}
uint32_t Model::pool_total_pages() const {
  return impl->total_pages;
}
void Model::release_lane_pages(uint32_t lane) {
  impl->release_lane_pages_impl(lane);
  // A text checkpoint hit on the next request bypasses reset().
  if (!lane) {
    impl->slot.image_positions.clear();
    impl->slot.embeddings.clear();
  }
}
uint64_t Model::lane_last_used(uint32_t lane) const {
  if (lane >= impl->lanes.size()) return 0;
  return impl->lanes[lane].last_used;
}
void Model::set_active_lane(uint32_t lane) {
  if (lane >= impl->lanes.size()) mtl::die("set_active_lane out of range");
  if (lane == impl->active_lane) return;
  impl->sync_active_to_lane();
  impl->load_active_from_lane(lane);
}
bool Model::set_lane_lora(uint32_t lane, uint32_t lora_id, uint32_t prompt_end) {
  if (lane >= impl->lanes.size()) mtl::die("set_lane_lora out of range");
  if (lora_id == UINT32_MAX) lora_id = default_lora_id();
  if (lora_id >= impl->lora_slots.size()) return false;
  auto& L = impl->lanes[lane];
  L.lora_id = lora_id;
  L.prompt_end = prompt_end;
  return true;
}
uint32_t Model::default_lora_id() const {
  return impl->default_lora_slot;
}
uint32_t Model::prompt_adapter(uint32_t lora_id) const {
  // Slots are immutable for this worker. Decode-only adapters all prefill
  // under the base model, so their prompt boundaries are interchangeable.
  if (impl->lora_decode_only) return 0;
  return lora_id == UINT32_MAX ? default_lora_id() : lora_id;
}
bool Model::cache_generated_rows(uint32_t lane) const {
  // On a subsequent turn the same generated IDs are *input* tokens. A
  // decode-only adapter's hidden rows cannot represent that base prefill.
  return !impl->lora_decode_only || !impl->lanes[lane].lora_id;
}
void Model::reset_lane(uint32_t lane) {
  set_active_lane(lane);
  reset();
}
Rows Model::step_lanes(std::span<const uint32_t> lanes, Rows ids, bool greedy) {
  if (lanes.empty() || lanes.size() > MAXM || ids.size() != lanes.size())
    mtl::die("invalid step_lanes arguments");
  if (lanes.size() == 1) {
    set_active_lane(lanes[0]);
    if (greedy) return step_greedy(ids, false);
    step(ids, true, false);
    return {};
  }
  @autoreleasepool {
    Buffer tokens = greedy ? impl->tmp("greedy_tokens", MAXM * sizeof(uint32_t)) : nil;
    impl->forward_lanes(lanes, ids, tokens);
    if (!greedy) return {};
    return Rows((const uint32_t*)tokens.contents, lanes.size());
  }
}

// Drop a lane's pending hidden rows after it stops drafting for the request.
void Model::clear_lane_hidden(uint32_t lane) {
  if (lane >= impl->lanes.size()) mtl::die("invalid clear_lane_hidden");
  auto& L = impl->lanes[lane];
  L.pending_count = 0;
  L.pending_hidden.clear();
}

uint32_t Model::spec_lane_limit() const {
  // This bounds draft KV only. Solo suffix verification uses the target alone.
  return has_mtp ? impl->spec_lanes : 0u;
}

// Scalar draft_multi reads row zero of shared scratch, which may now
// contain a sibling's prefill or the uncommitted rows of a verify batch.
// Keep target rows from plain passes until a lane can profitably draft again.
// Only the last row still lacks its shifted label. Populate the other KV rows
// in one cache-only MTP pass, without computing proposals or the LM head.
void Model::defer_lane_hidden(uint32_t lane, uint32_t row) {
  if (lane >= impl->lanes.size() || row >= MAXM) mtl::die("invalid deferred row");
  auto& L = impl->lanes[lane];
  if (!L.pending_count || L.pending_count >= PFM) mtl::die("invalid deferred count");
  const auto* h = static_cast<const float*>(impl->tmp("hidden").contents) + size_t(row)*D;
  L.pending_hidden.insert(L.pending_hidden.end(), h, h+D);
  ++L.pending_count;
}

void Model::compact_lane_hidden(Rows history, uint32_t pending) {
  if (pending <= 1) return;
  if (pending > PFM || history.size() != pos || mtp_pos + pending != pos)
    mtl::die("deferred draft cursor mismatch");
  restore_lane_hidden(pending);
  draft_multi(history.last(pending-1), 0);
  auto& L = impl->lanes[impl->active_lane];
  std::copy_n(L.pending_hidden.end()-D, D, L.pending_hidden.begin());
  L.pending_hidden.resize(D);
  L.pending_count = 1;
  impl->sync_active_to_lane();
}

void Model::restore_lane_hidden(uint32_t count) {
  const auto& L = impl->lanes[impl->active_lane];
  if (!count || count != L.pending_count) mtl::die("lane hidden count mismatch");
  gpu.wait_copies();
  memcpy(impl->tmp("hidden").contents, L.pending_hidden.data(), size_t(count) * D * sizeof(float));
}
bool Model::has_lane_hidden(uint32_t lane, uint32_t count) const {
  return lane < impl->lanes.size() && count > 0 && count == impl->lanes[lane].pending_count;
}

void Model::capture_lane_hidden(uint32_t lane, uint32_t src_row, uint32_t count) {
  if (lane >= impl->lanes.size() || !count || count > MAXM) mtl::die("invalid capture_lane_hidden");
  gpu.wait_copies();
  auto& L = impl->lanes[lane];
  L.pending_count = count;
  L.pending_hidden.resize(size_t(count) * D);
  const float* h = static_cast<const float*>(impl->tmp("hidden").contents) + size_t(src_row) * D;
  memcpy(L.pending_hidden.data(), h, size_t(count) * D * sizeof(float));
}

// Submit all proposal depths together. Only shifted target rows advance the
// persistent draft cursor. Speculative KV beyond it is overwritten on reentry.
Tokens Model::draft_lanes(Rows ids, const std::vector<Tokens>& shifted, Rows anchors, Rows widths,
                          std::span<const DraftRng> rngs) {
  const size_t B = ids.size();
  if (!has_mtp || !B || B != widths.size() || B != anchors.size() || B != shifted.size() || B > MAXM)
    mtl::die("invalid draft layout");
  auto& p = *impl;
  p.sync_active_to_lane();
  Tokens packed;
  uint32_t offsets[MAXM]{}, last_row[MAXM]{}, max_width = 1;
  for (size_t i = 0; i < B; ++i) {
    if (!widths[i] || widths[i] > 5 || packed.size() + widths[i] > MAXM)
      mtl::die("invalid draft width");
    offsets[i] = uint32_t(packed.size());
    packed.resize(packed.size() + widths[i]);
    packed[offsets[i]] = anchors[i];
    if (widths[i] == 1) continue;
    if (ids[i] >= p.spec_lanes) mtl::die("invalid draft lane");
    auto& L = p.lanes[ids[i]];
    if (shifted[i].empty() || shifted[i].size() != L.pending_count ||
        L.mtp_pos + shifted[i].size() + widths[i]-2 > L.cap)
      mtl::die("draft pending mismatch");
    p.ensure_lane_pages(ids[i], L.mtp_pos + L.pending_count + widths[i]-2);
    max_width = std::max(max_width, widths[i]);
  }
  if (max_width == 1) return packed;
  @autoreleasepool {
    auto id_buf = p.tmp("ids"), hid_buf = p.tmp("hidden");
    auto tok_buf = p.tmp("draft_tokens", MAXM * sizeof(uint32_t));
    auto concat = p.tmp("frag", Impl::max_elems * 2);
    auto table = p.raw("embed.weight", size_t(VOCAB) * D);
    auto out = p.tmp("draft_hidden"), x = p.tmp("mtp_x"), rr = p.tmp("mtp_r"), z = p.tmp("update");
    auto input = p.tmp("x"), shortcut = p.tmp("shortcut");
    auto mx = p.tmp("wide_frag", PFM * D * 2);
    for (uint32_t depth = 1; depth < max_width; ++depth) {
      std::array<std::array<uint32_t, 2>, MAXM> from{};
      NcDsaLanesArgs da{};
      da.fp8 = MTP_FP8_KV;
      uint32_t total_M = 0, max_keys = 0;
      for (size_t i = 0; i < B; ++i) {
        if (widths[i] <= depth) continue;
        const auto& L = p.lanes[ids[i]];
        const auto cnt = depth == 1 ? L.pending_count : 1u;
        if (total_M + cnt > MAXM) mtl::die("draft row overflow");
        if (depth == 1) {
          memcpy(static_cast<uint32_t*>(id_buf.contents) + total_M, shifted[i].data(), cnt * sizeof(uint32_t));
          memcpy(static_cast<float*>(hid_buf.contents) + total_M * D, L.pending_hidden.data(), cnt * D * sizeof(float));
        } else {
          from[total_M] = {last_row[i], offsets[i]+depth-1};
        }
        const auto pos = depth == 1 ? L.mtp_pos : L.mtp_pos + L.pending_count + depth-2;
        for (uint32_t j = 0; j < cnt; ++j) da.lanes[total_M++] = {pos+j, ids[i]};
        last_row[i] = total_M-1;
        max_keys = std::max(max_keys, pos+cnt);
      }
      da.B = total_M;
      const bool any_select = max_keys > INDEX_TOPK;
      if (any_select) {
        da.width = max_keys;
        da.parts = max_keys > 4096 ? 32 : 4;
        da.stride = score_stride(da.width, da.parts);
      }
      if (depth == 1) p.begin(total_M);
      else {
        p.M = total_M;
        p.run(Impl::nc_mtp_chain, grid(total_M), 256, {out, tok_buf, hid_buf, id_buf}, from, 4);
      }
      p.run(Impl::nc_mtp_concat_norm_mxfp8, grid(2, total_M), 256,
            {table, hid_buf, p.raw("mtp.norm_e", D), p.raw("mtp.norm_h", D), concat, id_buf});
      p.mm("mtp.linear", 80, D, 2 * D, concat, x, true);
      p.run(Impl::nc_mtp_attn_norm, grid(total_M), 256, {x, p.raw("mtp.attn_norm", D), input, mx});
      p.attention_lanes("mtp.", input, z, p.slot.draft, mx, {}, da, any_select, max_keys);
      p.run(Impl::nc_mtp_short_norm, grid(total_M), 256, {x, p.raw("mtp.short_norm", D), shortcut});
      p.run(Impl::nc_mtp_ffn_norm, grid(total_M), 256, {x, p.raw("mtp.ffn_norm", D), z, rr, mx});
      auto [routed, shared] = p.moe("mtp.moe.", shortcut, nil, nil, mx);
      p.run(Impl::nc_mtp_out_norm, grid(total_M), 256, {rr, p.raw("mtp.out_norm", D), routed, shared, out});
      NcDraftBatch batch{};
      DraftRng batch_rngs[4]{};
      bool any_batch_rng = false;
      auto score = [&] {
        if (!batch.count) return;
        if (batch.count == 1) {
          DraftRng sr = batch_rngs[0];
          if (sr.enabled) sr.pos += depth - 1;
          p.nc_argmax_vocab(Raw{tok_buf, batch.dst[0]*sizeof(uint32_t), sizeof(uint32_t)}, nullptr, batch.src[0],
                            sr.enabled ? &sr : nullptr);
        } else {
          auto& w = p.weight("output.weight", size_t(VOCAB)*D, pack::W8);
          if (w.n != VOCAB || w.k != D || w.experts != 1) mtl::die("wrong output shape");
          batch.indexed = p.shortlist_prefix != 0;
          batch.N = batch.indexed ? p.shortlist_count : VOCAB;
          batch.K = D;
          // Both buffers are dead until the next chain. Joined dispatches
          // finish scattering tokens before either scratch region is reused.
          static_assert(4*NC_LM_PARTS*sizeof(NcWinner) <= PFM*D*sizeof(float));
          p.run(Impl::nc_w8_batch_gather, grid(batch.count), 256, {out, hid_buf}, batch, 2);
          if (any_batch_rng && batch.indexed) {
            struct NcDraftRngArgs { uint32_t s0, s1, pos; float inv_t, min_p_log; uint32_t count; };
            struct NcBatchDraftRngArgs { NcDraftRngArgs lanes[4]; uint32_t n_parts, stride, dst[4]; };
            const uint32_t n_parts = (batch.N + 15) / 16;
            NcBatchDraftRngArgs br{};
            br.n_parts = n_parts;
            br.stride = batch.N;
            for (uint32_t r = 0; r < batch.count; ++r) {
              br.dst[r] = batch.dst[r];
              if (batch_rngs[r].enabled && batch_rngs[r].temp > 0.0f) {
                br.lanes[r] = {
                    uint32_t(batch_rngs[r].seed & 0xffffffffu),
                    uint32_t(batch_rngs[r].seed >> 32),
                    batch_rngs[r].pos + depth - 1,
                    1.0f / batch_rngs[r].temp,
                    (batch_rngs[r].min_p > 0.0f && batch_rngs[r].min_p <= 1.0f) ? std::log(batch_rngs[r].min_p) : -1e30f,
                    batch.N
                };
              }
            }
            auto gbuf = p.tmp("draft_gumbel", Impl::DRAFT_GUMBEL_BYTES);
            Raw peaks_r{gbuf, 0, 4 * sizeof(NcWinner)};
            Raw gparts_r{gbuf, 64, 4 * 32 * sizeof(NcWinner)};
            p.run(Impl::nc_w8_batch_logits, grid(n_parts), 128,
                  {hid_buf, w.data, w.scales, input, p.shortlist_ids, logits}, batch, 6);
            p.run(Impl::nc_draft_batch_gumbel_max, grid(batch.count), 256, {input, peaks_r}, br, 2);
            p.run(Impl::nc_draft_batch_gumbel_part, grid(32, batch.count), 256,
                  {logits, p.shortlist_ids, peaks_r, gparts_r}, br, 4);
            p.run(Impl::nc_draft_batch_gumbel_final, grid(batch.count), 32,
                  {gparts_r, peaks_r, tok_buf}, br, 3);
          } else {
            p.run(Impl::nc_w8_batch_head, grid((batch.N+15)/16), 128,
                  {hid_buf, w.data, w.scales, input, batch.indexed ? p.shortlist_ids : id_buf}, batch, 5);
            p.run(Impl::nc_w8_batch_final, grid(batch.count), 256, {input, tok_buf}, batch, 2);
          }
        }
        batch.count = 0;
        any_batch_rng = false;
      };
      for (size_t i = 0; i < B; ++i) {
        if (widths[i] <= depth) continue;
        batch.src[batch.count] = last_row[i];
        batch_rngs[batch.count] = (i < rngs.size()) ? rngs[i] : DraftRng{};
        if (batch_rngs[batch.count].enabled) any_batch_rng = true;
        batch.dst[batch.count++] = offsets[i]+depth;
        if (!p.batch_draft_head || batch.count == 4) score();
      }
      score();
    }
    p.end();
    const auto* tokens = static_cast<const uint32_t*>(tok_buf.contents);
    for (size_t i = 0; i < B; ++i) {
      if (widths[i] == 1) continue;
      std::copy_n(tokens + offsets[i]+1, widths[i]-1, packed.begin()+offsets[i]+1);
      auto& L = p.lanes[ids[i]];
      L.mtp_pos += L.pending_count;
      L.pending_count = 0;
    }
    p.load_active_from_lane(p.active_lane);
  }
  return packed;
}

Rows Model::step_lanes_v2(Rows lane_ids, Rows pairs, bool greedy, Rows widths) {
  if (lane_ids.empty() || pairs.size() > MAXM) mtl::die("invalid step_lanes_v2 arguments");
  @autoreleasepool {
    Buffer tokens = greedy ? impl->tmp("greedy_tokens", MAXM * sizeof(uint32_t)) : nil;
    impl->forward_lanes_v2(lane_ids, pairs, widths, tokens);
    if (!greedy) return {};
    return Rows((const uint32_t*)tokens.contents, pairs.size());
  }
}

void Model::commit_lanes_v2(std::span<const uint32_t> lane_ids, std::span<const uint32_t> keeps, Rows widths) {
  size_t row = 0;
  if (!widths.empty() && widths.size() != keeps.size()) mtl::die("invalid commit widths");
  if (lane_ids.size() != keeps.size()) mtl::die("invalid commit_lanes_v2");
  const float* h = static_cast<const float*>(impl->tmp("hidden").contents);
  for (size_t i = 0; i < lane_ids.size(); ++i) {
    const uint32_t l = lane_ids[i];
    const uint32_t k = keeps[i];
    const uint32_t width = widths.empty() ? 2 : widths[i];
    if (l >= impl->lanes.size() || !k || k > width || row + width > MAXM)
      mtl::die("invalid commit prefix");
    auto& L = impl->lanes[l];
    L.read_base = L.write_base = impl->prefix_bank(L, k-1);
    L.pos += k;
    if (width == 1 && L.pending_count) {
      defer_lane_hidden(l, uint32_t(row++));
      continue;
    }
    L.pending_count = k;
    L.pending_hidden.resize(size_t(k) * D);
    memcpy(L.pending_hidden.data(), h + row * D, size_t(k) * D * sizeof(float));
    row += width;
  }
  impl->load_active_from_lane(impl->active_lane);
}

void Model::save_shared_prefix(uint32_t lane, Rows tokens) {
  if (lane >= impl->lanes.size() || tokens.size() < 128 || !impl->max_shared_prefixes) return;
  impl->sync_active_to_lane();
  const auto& L = impl->lanes[lane];
  const uint32_t n = uint32_t(tokens.size());
  const uint32_t adapter = impl->prompt_adapter(lane);
  if (!cache_generated_rows(lane) && n > L.prompt_end) return;
  // A primary prompt can reach 1M tokens. Bound host copies to the
  // useful side-lane window even when the primary has a much larger KV.
  if (n != L.pos || n > L.cap || impl->lanes.size() < 2 ||
      n > std::min(impl->lanes[1].cap, 16384u)) return;
  gpu.wait_copies();
  // Deduplicate exact match.
  for (auto& sp : impl->shared_prefixes) {
    if (sp.adapter == adapter && sp.tokens.size() == n && std::equal(sp.tokens.begin(), sp.tokens.end(), tokens.begin())) {
      sp.last_used = ++impl->shared_prefix_clock;
      return;
    }
  }
  Impl::SharedPrefix* dst = nullptr;
  if (impl->shared_prefixes.size() < impl->max_shared_prefixes) {
    dst = &impl->shared_prefixes.emplace_back();
  } else {
    dst = &*std::min_element(impl->shared_prefixes.begin(), impl->shared_prefixes.end(),
                             [](const auto& a, const auto& b) { return a.last_used < b.last_used; });
  }
  dst->adapter = adapter;
  dst->tokens.assign(tokens.begin(), tokens.end());
  dst->last_used = ++impl->shared_prefix_clock;
  const size_t state_bank = impl->slot.state.length / impl->total_gdp_banks;
  const size_t conv_bank = impl->slot.conv.length / impl->total_gdp_banks;
  const size_t bank_idx = L.read_base / impl->ng;
  dst->gdp.resize(state_bank + conv_bank);
  memcpy(dst->gdp.data(), static_cast<const char*>(impl->slot.state.contents) + bank_idx * state_bank, state_bank);
  memcpy(dst->gdp.data() + state_bank, static_cast<const char*>(impl->slot.conv.contents) + bank_idx * conv_bank, conv_bank);
  const size_t na = impl->slot.trunk.size();
  dst->kv.resize(na * size_t(n) * 660);
  unsigned char* out = dst->kv.data();
  for (size_t a = 0; a < na; ++a) {
    const auto& kv = impl->slot.trunk[a];
    auto copy_out = [&](Buffer b, size_t stride) {
      if (impl->paged_mode) {
        uint32_t rem = n, lp = 0;
        while (rem > 0) {
          const uint32_t chunk = std::min<uint32_t>(rem, NC_PAGE_SIZE);
          const size_t phys = size_t(L.pages[lp++]) * NC_PAGE_SIZE;
          memcpy(out, static_cast<const char*>(b.contents) + phys * stride, size_t(chunk) * stride);
          out += size_t(chunk) * stride;
          rem -= chunk;
        }
      } else {
        memcpy(out, static_cast<const char*>(b.contents) + size_t(L.kv_base) * stride, size_t(n) * stride);
        out += size_t(n) * stride;
      }
    };
    copy_out(kv.k, 256);
    copy_out(kv.v, 256);
    copy_out(kv.sk, 8);
    copy_out(kv.sv, 8);
    copy_out(kv.index, 128);
    copy_out(kv.scale, 4);
  }
}

uint32_t Model::fork_shared_prefix(uint32_t lane, Rows ids) {
  if (lane >= impl->lanes.size() || ids.size() < 129 || impl->shared_prefixes.empty()) return 0;
  const uint32_t adapter = impl->prompt_adapter(lane);
  Impl::SharedPrefix* best = nullptr;
  for (auto& sp : impl->shared_prefixes) {
    const size_t n = sp.tokens.size();
    if (sp.adapter == adapter && n < ids.size() && (!best || n > best->tokens.size()) &&
        n < impl->lanes[lane].cap &&
        std::equal(sp.tokens.begin(), sp.tokens.end(), ids.begin())) {
      best = &sp;
    }
  }
  if (!best) return 0;
  best->last_used = ++impl->shared_prefix_clock;
  set_active_lane(lane);
  gpu.wait_copies();
  auto& L = impl->lanes[lane];
  const uint32_t n = uint32_t(best->tokens.size());
  impl->release_lane_pages_impl(lane);
  impl->ensure_lane_pages(lane, n);
  const size_t state_bank = impl->slot.state.length / impl->total_gdp_banks;
  const size_t conv_bank = impl->slot.conv.length / impl->total_gdp_banks;
  const size_t bank_idx = L.gdp_base / impl->ng;
  memcpy(static_cast<char*>(impl->slot.state.contents) + bank_idx * state_bank, best->gdp.data(), state_bank);
  memcpy(static_cast<char*>(impl->slot.conv.contents) + bank_idx * conv_bank, best->gdp.data() + state_bank, conv_bank);
  const size_t na = impl->slot.trunk.size();
  const unsigned char* src = best->kv.data();
  for (size_t a = 0; a < na; ++a) {
    auto& kv = impl->slot.trunk[a];
    auto copy_in = [&](Buffer b, size_t stride) {
      if (impl->paged_mode) {
        uint32_t rem = n, lp = 0;
        while (rem > 0) {
          const uint32_t chunk = std::min<uint32_t>(rem, NC_PAGE_SIZE);
          const size_t phys = size_t(L.pages[lp++]) * NC_PAGE_SIZE;
          memcpy(static_cast<char*>(b.contents) + phys * stride, src, size_t(chunk) * stride);
          src += size_t(chunk) * stride;
          rem -= chunk;
        }
      } else {
        memcpy(static_cast<char*>(b.contents) + size_t(L.kv_base) * stride, src, size_t(n) * stride);
        src += size_t(n) * stride;
      }
    };
    copy_in(kv.k, 256);
    copy_in(kv.v, 256);
    copy_in(kv.sk, 8);
    copy_in(kv.sv, 8);
    copy_in(kv.index, 128);
    copy_in(kv.scale, 4);
  }
  pos = n;
  if (impl->lora_think_only) impl->in_think = think_prefix(ids.first(pos));
  mtp_pos = 0;
  impl->read_base = impl->write_base = L.gdp_base;
  impl->prefixes = 0;
  impl->sync_active_to_lane();
  return n;
}

// Like step_prefill_with_mtp, but the last label is already inside ids.
// Requesting logits tells forward to exclude the staged lookahead from MTP.
Rows step_tail_with_mtp(Model& m, Rows ids, bool greedy, bool want_logits) {
  validate(ids,m.cap-m.pos,PFM);
  if (ids.size()<=MAXM || !m.has_mtp || m.mtp_pos!=m.pos) mtl::die("invalid MTP tail");
  @autoreleasepool {
    Buffer tokens=(greedy && want_logits) ? m.impl->tmp("greedy_tokens",MAXM*sizeof(uint32_t)) : nil;
    m.impl->forward(ids,want_logits,true,tokens,ids.back(),true);
    if (!greedy || !want_logits) return {};
    return Rows((const uint32_t*)tokens.contents,1);
  }
}
Tokens Model::draft_multi(Rows ids, uint32_t depth, float fourth_margin, DraftRng rng) {
  validate(ids,cap-mtp_pos,depth ? MAXM : PFM);
  if (!has_mtp || depth > MAX_MTP_DEPTH || (depth && depth-1 > cap-mtp_pos-ids.size()))
    mtl::die("invalid MTP step");
  impl->ensure_lane_pages(impl->active_lane, mtp_pos + uint32_t(ids.size()) + depth);
  @autoreleasepool {
    auto& p=*impl;
    auto input=p.tmp("ids");
    memcpy(input.contents,ids.data(),ids.size_bytes());
    p.begin(uint32_t(ids.size()));
    static const bool last_only = dankattn::env_u_alias("DANKATTN_NC_MTP_LAST_ONLY", nullptr, 1) == 1;
    if (last_only && depth > 0 && ids.size() > 1) {
      const uint32_t pref = uint32_t(ids.size() - 1);
      Raw in_pref{input, 0, size_t(pref)*sizeof(uint32_t)};
      Raw hid_pref{p.tmp("hidden"), 0, size_t(pref)*D*4};
      p.M = pref;
      p.mtp(in_pref, hid_pref, mtp_pos, true);
      Raw in_last{input, size_t(pref)*sizeof(uint32_t), sizeof(uint32_t)};
      Raw hid_last{p.tmp("hidden"), size_t(pref)*D*4, D*4};
      p.M = 1;
      p.mtp(in_last, hid_last, mtp_pos + pref, false);
      mtp_pos += pref + 1;  // Only the shifted target prefix survives verification.
    } else {
      p.mtp(input,p.tmp("hidden"),mtp_pos,depth==0);
      mtp_pos+=p.M;  // Only the shifted target prefix survives verification.
    }
    static_assert(MAX_MTP_DEPTH == 4 && MTP_DEPTH == 3);
    const bool gated=depth==4 && fourth_margin>0;
    constexpr size_t offset=MAX_MTP_DEPTH*sizeof(uint32_t);
    constexpr size_t margin_bytes=MTP_DEPTH*sizeof(float);
    static_assert(offset+margin_bytes <= MAXM*sizeof(uint32_t));
    auto tokens=p.tmp("draft_tokens",MAXM*sizeof(uint32_t));
    const uint32_t* drafted=nullptr;
    for (uint32_t i=0;i<depth;++i) {
      Raw token{tokens,i*sizeof(uint32_t),sizeof(uint32_t)};
      const bool measure=gated && i<MTP_DEPTH;
      Raw gap{tokens,offset+i*sizeof(float),sizeof(float)};
      DraftRng step_rng = rng;
      step_rng.pos = rng.pos + i;
      p.nc_argmax_vocab(token,measure ? &gap : nullptr, UINT32_MAX, rng.enabled ? &step_rng : nullptr);
      if (measure && i+1==MTP_DEPTH) {
#ifdef __OBJC__
        // Gate both the speculative cache writes and the fourth LM head.
        drafted=p.gate_fourth(Raw{tokens,offset,margin_bytes},fourth_margin);
#else
        // The synchronous C++ decoder harness has no indirect encoder.
        p.end();
        uint32_t margins[MTP_DEPTH];
        memcpy(margins,(const char*)tokens.contents+offset,sizeof(margins));
        for (uint32_t bits : margins) {
          if (!nc_margin_passes(bits,std::bit_cast<uint32_t>(fourth_margin))) {
            auto first=(const uint32_t*)tokens.contents;
            return Tokens(first,first+MTP_DEPTH);
          }
        }
        p.begin(1);
#endif
      }
      if (i+1 == depth) break;
      // Read the last normalized row before the next depth reuses draft_hidden.
      Raw last{p.tmp("draft_hidden"),size_t(p.M-1)*D*4,D*4};
      p.M=1;
      p.mtp(token,last,mtp_pos+i);
    }
    p.end();
    if (drafted && !*drafted) depth=MTP_DEPTH;
    auto first=(const uint32_t*)tokens.contents;
    return Tokens(first,first+depth);
  }
}

void Model::step_prefill_with_mtp(Rows ids, uint32_t next) {
  validate(ids,cap-pos,PFM);
  if (!has_mtp || mtp_pos!=pos || next>=VOCAB) mtl::die("invalid MTP prefill");
  @autoreleasepool { impl->forward(ids,false,true,nullptr,next); }
}

string Model::images(Rows ids, const std::vector<dankattn::proto::VisImg>& imgs,
                     const std::atomic<bool>* cancel) {
  if (!imgs.empty() && !impl->vision) return "vision overlay unavailable";
  auto& s=impl->slot;
  size_t cursor=0;
  auto text_until = [&](size_t end) {
    if (end<cursor || end>ids.size()) return false;
    while (cursor<end) {
      auto t=ids[cursor++];
      if (t==IMG || t==IMG_BREAK || t==IMG_END) return false;
    }
    return true;
  };
  for (auto& im : imgs) {
    if (im.T!=1 || !im.h || !im.w || im.h>MAX_IMAGE/PATCH || im.w>MAX_IMAGE/PATCH ||
        im.h%2 || im.w%2 || im.pixels.size()!=size_t(im.h)*im.w*768) return "invalid Pixtral frame";
    if (!text_until(im.tok_off)) return "overlapping images or unexpected image token";
    auto& pos=cursor;
    for (uint32_t r=0;r<im.h/2;++r) {
      for (uint32_t c=0;c<im.w/2;++c) {
        if (pos>=ids.size() || ids[pos]!=IMG) return "missing image row";
        s.image_positions.push_back(uint32_t(pos++));
      }
      if (pos>=ids.size() || ids[pos++]!=(r+1==im.h/2 ? IMG_END : IMG_BREAK)) return "bad image separator";
    }
  }
  if (!text_until(ids.size())) return "unexpected image token";
  for (auto& im : imgs) {
    if (cancel && cancel->load()) return {};
    uint32_t h=im.h*PATCH, w=im.w*PATCH;
    std::vector<float> chw(3*h*w);
    size_t i=0;
    for (uint32_t r=0;r<h;r+=PATCH)
      for (uint32_t c=0;c<w;c+=PATCH)
        for (uint32_t ch=0;ch<3;++ch)
          for (uint32_t y=0;y<PATCH;++y)
            for (uint32_t x=0;x<PATCH;++x)
              chw[(ch*h+r+y)*w+c+x]=std::bit_cast<float>(uint32_t(im.pixels[i++])<<16);
    string error;
    auto v=nc_vision_encode_images(*impl->vision,{{chw.data(),h,w}},&error);
    if (!error.empty()) return error;
    if (v.size()!=size_t(h/28)*(w/28)*D) return "wrong vision output shape";
    s.embeddings.insert(s.embeddings.end(),v.begin(),v.end());
  }
  return {};
}
} // namespace nemochonk
#endif // NC_GDP_PLAN_TEST
