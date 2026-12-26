// Host fixture for nemochonk_scheduler_cpu.py. Actual Inbox, prompt selection, page
// allocator, checkpoint save and restore, Decoder and both serve loops.
// Forward uses synthetic adapter-tagged logits. No weights or Metal are run.
#include "engine/core/scheduler.h"
#include "engine/nemochonk/admission.h"
#include "engine/nemochonk/checkpoint_store.h"
#include "engine/nemochonk/checkpoint_pages.h"
#include "engine/nemochonk/lane_policy.h"
#include "engine/nemochonk/min_p.h"
#include "engine/nemochonk/policy.h"
#include "engine/nemochonk/prefix_coalesce.h"
#define NC_GDP_PLAN_TEST
#include "engine/nemochonk/nemochonk.mm"
#include <cassert>
#include <stdexcept>
struct Buffer {
  void* contents = nullptr;
  size_t length = 0;
};
static constexpr Buffer nil{};
struct MTLBuffer {};
template<class T> using id = Buffer;
namespace mtl {
struct Ctx {};
[[noreturn]] void die(const char* s) { throw std::runtime_error(s); }
}
namespace dankattn {
#include "config.inc"
struct Mtl4Runtime { void wait_copies() {} };
struct GpuSampler { uint32_t sample(auto&&...) { mtl::die("GPU sampling not supported"); } };
namespace sched {
#include "sampler.inc"
}
}

#define __OBJC__
namespace nemochonk {
using std::string;
#include "model.inc"
#include "impl.inc"
  // No actual forward pass. Each affected row has a deterministic tag.
  // A tagged GDP bank keeps its tag when later chunks are prefilled as base.
  std::vector<float> scores, hidden;
  std::vector<unsigned char> draft_memory;
  std::atomic<bool>* cancel_during_step = nullptr;
  std::vector<uint32_t> table, state, conv, winners;
  Buffer tmp(const char* name) {
    assert(std::string_view(name) == "hidden");
    return {hidden.data(), hidden.size()*sizeof(float)};
  }
  void tag_forward(bool pf, size_t count) {
#include "gate.inc"
    if (cancel_during_step) {
      cancel_during_step->store(true);
      cancel_during_step = nullptr;
    }
    auto& tag = state.at(active_lane);
    if (lora_enabled_here()) tag = lanes[active_lane].lora_id;
    const unsigned token = 100 + tag;
    for (size_t r = 0; r < count; ++r) {
      auto* row = scores.data()+r*VOCAB;
      std::fill_n(row, VOCAB, 0.0f);
      row[token] = 1;
      winners[r] = token;
    }
    last_logit_row = unsigned(count-1);
  }
  Impl(Model& parent) : m(parent) {}
};
#include "methods.inc"

Model::Model(const std::string& fixture, uint32_t capacity, bool)
    : impl(std::make_unique<Impl>(*this)), cap(capacity) {
  auto& p = *impl;
  p.paged_mode = !fixture.starts_with("solo-");
  p.lora_decode_only = fixture == "decode-only-assistant" || fixture == "control-shared-prompt" ||
      fixture.starts_with("solo-decode-") || fixture.starts_with("paged-decode-");
  p.lora_slots.resize(3);
  p.default_lora_slot = 1;
  p.ng = 1;
  p.total_pages = cap / NC_PAGE_SIZE;
  p.total_gdp_banks = 2;
  p.lanes.resize(p.paged_mode ? 2 : 1);
  for (unsigned i = 0; i < p.lanes.size(); ++i) {
    auto& lane = p.lanes[i];
    lane.cap = cap;
    lane.gdp_base = lane.read_base = lane.write_base = i;
  }
  if (fixture.starts_with("coalesce-mtp-")) {
    has_mtp = true;
    p.spec_lanes = 2;
    p.draft_memory.resize(cap * (512*2 + 128 + 4));
    auto* ptr = p.draft_memory.data();
    auto bytes = [&](Buffer& buffer, size_t stride) {
      buffer = {ptr, cap*stride};
      ptr += cap*stride;
    };
    bytes(p.slot.draft.k, 512);
    bytes(p.slot.draft.v, 512);
    bytes(p.slot.draft.index, 128);
    bytes(p.slot.draft.scale, 4);
  }
  p.state.resize(p.total_gdp_banks);
  p.conv.resize(p.total_gdp_banks);
  p.slot.state = {p.state.data(), p.state.size()*sizeof(uint32_t)};
  p.slot.conv = {p.conv.data(), p.conv.size()*sizeof(uint32_t)};
  p.winners.resize(MAXM);
  p.scores.resize(MAXM*VOCAB);
  p.hidden.resize(PFM*D);
  logits = {p.scores.data(), p.scores.size()*sizeof(float)};
  p.table.resize(MAXM*NC_MAX_PAGES);
  p.page_table = {p.table.data(), p.table.size()*sizeof(uint32_t)};
  const size_t snapshot = 8 + (MAXM*D + VOCAB)*sizeof(float);
  if (p.paged_mode) {
    p.phys_pages.resize(p.total_pages);
    for (unsigned i=p.total_pages; i; --i) p.free_pages.push_back(i-1);
    p.ckpts.resize(8);
    for (auto& c : p.ckpts) c.data.resize(snapshot);
  } else {
    p.prompts.resize(3);
    for (auto& c : p.prompts) c.data.resize(snapshot);
    auto& l = *lineages.emplace_back(std::make_unique<Lineage>());
    l.capacity = capacity;
    l.assistant.data.resize(snapshot);
  }
}
Model::~Model() = default;
void Model::shortlist_reset() {}
void Model::shortlist_add(Rows) {}
void Model::step(Rows ids, bool, bool prefill) {
  validate(ids, cap-pos, prefill ? PFM : MAXM);
  impl->ensure_lane_pages(impl->active_lane, pos + ids.size());
  impl->tag_forward(prefill, ids.size() > MAXM ? 1 : ids.size());
  pos += ids.size();
  impl->sync_active_to_lane();
}
Rows Model::step_greedy(Rows ids, bool prefill) {
  step(ids, true, prefill);
  return Rows(impl->winners).first(ids.size() > MAXM ? 1 : ids.size());
}
Rows Model::restored_greedy() {
  impl->winners[0] = std::max_element(row(0), row(1))-row(0);
  return Rows(impl->winners).first(1);
}
Rows Model::step_lanes(Rows lanes, Rows ids, bool greedy) {
  assert(lanes.size() == 1);
  set_active_lane(lanes[0]);
  if (greedy) return step_greedy(ids);
  step(ids);
  return {};
}
std::string Model::images(Rows, const std::vector<dankattn::proto::VisImg>& imgs, const std::atomic<bool>*) {
  assert(imgs.empty());
  return {};
}
// These scenarios never need the GPU draft or verification paths.
void Model::save() { std::abort(); }
bool Model::select_prefix(uint32_t) { std::abort(); }
void Model::restore() { std::abort(); }
Tokens Model::draft_lanes(Rows, const std::vector<Tokens>&, Rows, Rows, std::span<const DraftRng>) { std::abort(); }
Rows Model::step_lanes_v2(Rows, Rows, bool, Rows) { std::abort(); }
void Model::commit_lanes_v2(Rows, Rows, Rows) { std::abort(); }
// Only MTP prefill, never candidate proposals. Advance the same shifted
// cursor as the GPU route, with one pending hidden row after a folded tail.
Rows step_tail_with_mtp(Model& m, Rows ids, bool greedy, bool want_logits) {
  assert(m.has_mtp && m.mtp_pos==m.pos && ids.size()>MAXM);
  m.step(ids,want_logits,true);
  m.mtp_pos += ids.size()-1;
  m.impl->sync_active_to_lane();
  return greedy && want_logits ? Rows(m.impl->winners).first(1) : Rows{};
}
void Model::step_prefill_with_mtp(Rows ids, uint32_t next) {
  assert(has_mtp && mtp_pos==pos && next<VOCAB);
  step(ids,false,true);
  mtp_pos += ids.size();
  impl->sync_active_to_lane();
}
Tokens Model::draft_multi(Rows ids, uint32_t depth, float, DraftRng) {
  assert(has_mtp && !depth && mtp_pos+ids.size()==pos);
  mtp_pos += ids.size();
  impl->sync_active_to_lane();
  return {};
}
#include "engine/nemochonk/spec.inc"
#include "serve.inc"
} // namespace nemochonk
#undef __OBJC__

int main(int argc, char** argv) {
  using namespace dankattn;
  using namespace nemochonk;
  assert(argc == 2);
  const std::string mode = argv[1];
  // By default, four physical pages of 256 tokens. Coalescing needs longer prompts.
  Model m(mode, mode.starts_with("coalesce-") ? 4*PFM : 1024);
  sched::Inbox in;
  in.closed = true; // EOF after all inputs, so unexpected control waits return.
  GpuSampler sampler;
  auto push = [&](unsigned rid, Tokens prompt, unsigned adapter, bool masked=false, unsigned count=1) {
    auto r = std::make_shared<sched::Req>();
    r->rid = rid;
    r->ids = std::move(prompt);
    r->max_new = count;
    r->flags = proto::FLAG_LORA_ID | (masked ? 64u : 0u);
    r->lora_id = adapter;
    in.queue.push_back(r);
    in.live[rid] = r;
    if (masked) in.mask_q[rid].push_back({false, {777}, {}});
    return r;
  };
  auto run = [&] {
    if (m.lane_count() > 1) serve_multilane(m, in, sampler);
    else {
      while (!in.queue.empty()) {
        auto r = in.queue.front();
        in.queue.pop_front();
        request(m, in, *r, sampler);
      }
    }
    assert(in.live.empty() && in.queue.empty());
    for (auto& p : m.impl->phys_pages) assert(!p.pin);
    for (auto& ckpt : m.impl->ckpts) assert(!ckpt.active_refs);
  };
  if (mode.starts_with("priority-") || mode == "control-fifo") {
    setenv("DANKATTN_NC_ADMIT_PREFIX", mode == "control-fifo" ? "0" : "1", 1);
    const bool reverse = mode == "priority-reverse";
    Tokens warm(mode == "priority-fits" ? 280 : 640, 42);
    push(3, Tokens(160, 42), 0);
    run();
    // An aged request takes the first lane and claims two pages.
    // The small request fits in one. The warm request needs three.
    auto holder = push(0, Tokens(511, 51), 0);
    holder->arrived -= std::chrono::seconds(1);
    auto head = push(1, Tokens(8, 53), 0, !reverse);
    if (mode == "priority-bad-id") head->ids.back() = VOCAB;
    push(2, warm, 0, reverse);
    run();
  } else if (mode.starts_with("coalesce-")) {
    setenv("DANKATTN_NC_COALESCE", "1", 1);
    if (!mode.ends_with("-auto")) setenv("DANKATTN_NC_LANES", "2", 1);
    if (mode.ends_with("-branch")) setenv("DANKATTN_NC_BRANCH_CACHE", "1", 1);
    Tokens ids(PFM+2, 42);
    auto a = push(0, ids, 0);
    if (!mode.ends_with("-exact")) ids[PFM] = 57;
    auto b = push(1, ids, 0);
    if (m.has_mtp) { a->flags |= 1u; b->flags |= 1u; }
    if (mode.ends_with("-cancel-leader")) m.impl->cancel_during_step = &a->cancel;
    if (mode.ends_with("-cancel-follower")) m.impl->cancel_during_step = &b->cancel;
    run();
  } else if (mode.starts_with("solo-decode-") || mode.starts_with("paged-decode-")) {
    auto r = push(1, Tokens(160, 42), 1, false, 3);
    if (mode.ends_with("-mask")) {
      r->flags |= 64u;
      // Both possible winners permitted on every step.
      for (int i=0; i<3; ++i) in.mask_q[1].push_back({false, {100,101}, {}});
    }
    run();
  } else {
    Tokens ids(160, 42);
    if (mode == "coalesced-adapter-base") setenv("DANKATTN_NC_COALESCE", "1", 1);
    if (mode != "control-cold") push(0, ids, 1, false, mode == "decode-only-assistant" ? 3 : 1);
    if (mode != "coalesced-adapter-base") run();
    if (mode == "paged-prefix") ids.push_back(57);
    if (mode == "decode-only-assistant") ids.insert(ids.end(), {100, 101, 101, 57});
    const unsigned slot = mode == "control-same" ? 1 :
      (mode == "paged-adapter-other" || mode == "control-shared-prompt") ? 2 : 0;
    push(1, ids, slot);
    run();
  }
  return 0;
}
