#pragma once
#include "checkpoint_pages.h"
#include "config.h"
#include "../core/mtl4.h"
#include "../core/proto.h"
#include <memory>
#include <span>

// Integration boundary: pack v1, raw BF16 rows and mm2 MX codes with exact UE8M0 aux scales.
// Residual streams and row-major activations use FP32. Embedding rows
// and packed left operands use BF16. Target and MTP logits/hidden
// have distinct lifetimes. Each step completes before host sampling or restore.
// OPUS VisImg pads each whole frame to 768 BF16 values per patch.
// Read the first h*w*588 values as contiguous row-major CHW patches.
namespace nemochonk {
using Tokens = std::vector<uint32_t>;
using Rows = std::span<const uint32_t>;

struct DraftRng {
  bool enabled = false;
  float temp = 0.0f;
  float min_p = 0.005f;
  uint64_t seed = 0;
  uint32_t pos = 0;
};

struct Model {
  struct Impl;
  mtl::Ctx C;
  dankattn::Mtl4Runtime gpu;
  std::unique_ptr<Impl> impl;
  id<MTLBuffer> logits = nil;
  uint32_t cap, pos = 0, mtp_pos = 0;
  bool has_mtp = false, profile = false;
  double gpu_ms = 0;
  std::map<std::string, double> timings;

  Model(const std::string& pack, uint32_t capacity, bool serving = false);
  ~Model();
  void reset();
  void shortlist_reset();
  void shortlist_add(Rows ids);
  // Only the selected lineage is live. cap follows its physical KV buffers.
  struct Lineage;
  std::vector<std::unique_ptr<Lineage>> lineages;
  size_t active = 0;
  uint64_t clock_tick = 0;
  uint32_t full_capacity() const;
  void select_lineage(Rows ids, bool speculative, uint32_t max_new, bool text = true);
  void save_assistant(Rows ids, uint32_t pending, bool speculative);
  // Text boundaries within a lineage share KV and snapshot GDP, hidden rows and logits.
  // Resume drops descendants before the decoder can overwrite their KV rows.
  size_t prompt_slots() const;
  uint32_t resume_prompt(Rows ids, bool speculative);
  Rows restored_greedy();
  void save_prompt(Rows ids, uint32_t pending, bool speculative, bool with_logits = true);
  void discard_prompt();
  void save();
  // After save and one verification step, commit a nonempty proper
  // prefix. False leaves state unchanged for restore and replay.
  bool select_prefix(uint32_t keep);
  void restore();
  std::string images(Rows ids, const std::vector<dankattn::proto::VisImg>& imgs,
                     const std::atomic<bool>* cancel = nullptr);
  void step(Rows ids, bool want_logits = true, bool prefill = false);
  // Advance both caches, using next as the last shifted label.
  void step_prefill_with_mtp(Rows ids, uint32_t next);
  // One token per target row, valid until the next greedy step.
  Rows step_greedy(Rows ids, bool prefill = false);
  // Multi-lane concurrent execution (DANKATTN_NC_LANES > 1).
  uint32_t lane_count() const;
  uint32_t lane_capacity(uint32_t lane) const;
  uint32_t lane_pos(uint32_t lane) const;
  size_t lane_prefix_match(uint32_t lane, Rows ids, bool speculative) const;
  size_t radix_match_len(Rows ids, bool speculative, uint32_t lora_id = UINT32_MAX) const;
  // A probe neither pins nor restores. Reconcile with the active lane after
  // every mount or publication, including private copies and cold misses.
  std::vector<PageRef> radix_shared_pages(Rows ids, bool speculative, uint32_t lora_id) const;
  std::vector<PageRef> pinned_shared_pages(bool speculative) const;
  uint64_t radix_revision() const;
  bool last_resumed_spec() const;
  uint32_t pool_available_pages() const;
  uint32_t pool_total_pages() const;
  void release_lane_pages(uint32_t lane);
  uint64_t lane_last_used(uint32_t lane) const;
  void set_active_lane(uint32_t lane);
  // A server request supplies its prompt length. Control tokens after that
  // boundary are generated rows even when they take a prefill-shaped step.
  bool set_lane_lora(uint32_t lane, uint32_t lora_id, uint32_t prompt_end = UINT32_MAX);
  uint32_t default_lora_id() const;
  uint32_t prompt_adapter(uint32_t lora_id) const;
  bool cache_generated_rows(uint32_t lane) const;
  void reset_lane(uint32_t lane);
  // Batched AR decode across 1..MAXM independent lanes (1 token per lane).
  // Leaves logits in row(0..B-1); returns greedy winners when greedy=true.
  Rows step_lanes(std::span<const uint32_t> lanes, Rows ids, bool greedy = false);
  // Batched speculation. Widths include the anchor and must sum to at most MAXM.
  uint32_t spec_lane_limit() const;
  void clear_lane_hidden(uint32_t lane);
  void defer_lane_hidden(uint32_t lane, uint32_t row);
  void compact_lane_hidden(Rows history, uint32_t pending);
  void restore_lane_hidden(uint32_t count);
  bool has_lane_hidden(uint32_t lane, uint32_t count) const;
  void capture_lane_hidden(uint32_t lane, uint32_t src_row, uint32_t count);
  Tokens draft_lanes(Rows lanes, const std::vector<Tokens>& shifted, Rows anchors, Rows widths,
                     std::span<const DraftRng> rngs = {});
  Rows step_lanes_v2(std::span<const uint32_t> lanes, Rows pairs, bool greedy = false, Rows widths = {});
  void commit_lanes_v2(std::span<const uint32_t> lanes, std::span<const uint32_t> keeps, Rows widths = {});
  // Shared-prefix checkpoint cache across concurrent lanes (zero redundant prefill).
  // Saves the active lane's GDP bank + trunk KV [0..pos) for tokens[0..pos).
  void save_shared_prefix(uint32_t lane, Rows tokens);
  // Attempts to fork the longest strict prefix checkpoint (< ids.size()) into `lane`.
  // Returns matched token count (0 on miss). Copies GDP + trunk KV [0..matched) into `lane`.
  uint32_t fork_shared_prefix(uint32_t lane, Rows ids);
  // Depth zero advances the shifted prefix without projecting logits.
  Tokens draft_multi(Rows shifted, uint32_t depth, float fourth_margin = 0, DraftRng rng = {});
  const float* row(size_t r) const { return (const float*)logits.contents + r * VOCAB; }
};
} // namespace nemochonk
