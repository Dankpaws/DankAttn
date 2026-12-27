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
  const SharedPageBudget<MAXM>* budget = nullptr;
  size_t max_batch = 0;
  uint64_t max_saved = 0, max_logical = 0;
  std::vector<uint32_t> table, state, conv, winners;
  Buffer tmp(const char* name) {
    assert(std::string_view(name) == "hidden");
    return {hidden.data(), hidden.size()*sizeof(float)};
  }
  void tag_forward(bool pf, size_t count, size_t offset = 0) {
#include "gate.inc"
    if (budget) {
      assert(budget->safe());
      assert(budget->physical_pages() >= total_pages - avail_pages());
      for (uint32_t i = 0; i < total_pages; ++i) assert(budget->refcount(i) <= phys_pages[i].pin);
      max_saved = std::max(max_saved, budget->shared_saved_pages());
      max_logical = std::max(max_logical, budget->logical_pages());
    }
    if (cancel_during_step) {
      cancel_during_step->store(true);
      cancel_during_step = nullptr;
    }
    auto& tag = state.at(active_lane);
    if (lora_enabled_here()) tag = lanes[active_lane].lora_id;
    const unsigned token = 100 + tag;
    for (size_t r = offset; r < offset + count; ++r) {
      auto* row = scores.data()+r*VOCAB;
      std::fill_n(row, VOCAB, 0.0f);
      row[token] = 1;
      winners[r] = token;
    }
    last_logit_row = unsigned(offset+count-1);
  }
  Impl(Model& parent) : m(parent) {}
};
#include "methods.inc"

Model::Model(const std::string& fixture, uint32_t capacity, bool)
    : impl(std::make_unique<Impl>(*this)), cap(capacity) {
  auto& p = *impl;
  p.paged_mode = !fixture.starts_with("solo-");
  p.lora_decode_only = fixture == "shared-decode-only" ||
      fixture == "decode-only-assistant" || fixture == "control-shared-prompt" ||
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
  if (fixture.starts_with("coalesce-mtp-") || fixture.starts_with("shared-mtp-")) {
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
  assert(!lanes.empty() && lanes.size() == ids.size() && lanes.size() <= MAXM);
  impl->max_batch = std::max(impl->max_batch, lanes.size());
  for (size_t i = 0; i < lanes.size(); ++i) {
    set_active_lane(lanes[i]);
    validate(ids.subspan(i, 1), cap-pos, 1);
    impl->ensure_lane_pages(lanes[i], pos + 1);
    impl->tag_forward(false, 1, i);
    ++pos;
    impl->sync_active_to_lane();
  }
  return greedy ? Rows(impl->winners).first(lanes.size()) : Rows{};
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
  if (mode.starts_with("shared-")) {
    if (mode != "shared-default") setenv("DANKATTN_NC_ADMIT_SHARED", mode == "shared-off" ? "0" : "1", 1);
    setenv("DANKATTN_NC_CACHE_STATS", "1", 1);
  }
  // By default, four physical pages of 256 tokens. Coalescing needs longer prompts.
  Model m(mode, mode.starts_with("coalesce-") ? 4*PFM :
                mode == "shared-coalesce" ? 6*NC_PAGE_SIZE :
                mode == "shared-mtp-valid" || mode == "shared-growth" ? 5*NC_PAGE_SIZE : 1024);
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
    if (m.lane_count() > 1) {
      SharedPageBudget<MAXM> budget{m.pool_total_pages()};
      m.impl->budget = &budget;
      const int rc = serve_multilane(m, in, sampler, budget);
      assert(rc == 0);
      assert(budget.safe() && !budget.physical_pages() && !budget.logical_pages());
      m.impl->budget = nullptr;
    } else {
      while (!in.queue.empty()) {
        auto r = in.queue.front();
        in.queue.pop_front();
        request(m, in, *r, sampler);
      }
    }
    assert(in.live.empty() && in.queue.empty());
    for (auto& p : m.impl->phys_pages) assert(!p.pin);
    for (auto& lane : m.impl->lanes) assert(lane.pages.empty() && !lane.pinned_ckpt_id);
    for (auto& ckpt : m.impl->ckpts) assert(!ckpt.active_refs);
  };
  if (mode == "shared-private-fallback") {
    // One writable source fills the last page. COW must fail, but the
    // original grant covers a full cold prefill after dropping all pins.
    push(2, Tokens(800, 42), 1);
    run();
    push(0, Tokens(832, 42), 1, false, 5);
    run();
    assert(m.impl->stats.mount_failed == 1 && !m.impl->max_saved);
  } else if (mode.starts_with("shared-")) {
    // Each sibling needs three pages. With four available, both fit only
    // if they share two full pages and have separate writable tails.
    auto& p = *m.impl;
    const bool cold = mode == "shared-publish" || mode == "shared-coalesce";
    const bool draft = m.has_mtp && mode != "shared-mtp-ar";
    const bool grow = mode == "shared-growth";
    const bool retry = mode == "shared-retry";
    const bool stale = mode == "shared-stale" || mode == "shared-disk-failure";
    const bool other = mode == "shared-adapter" || mode == "shared-decode-only";
    const bool serial = mode == "shared-off" || mode == "shared-adapter" || stale ||
                        mode == "shared-mtp-ar" || mode == "shared-mtp-tail" || retry;
    if (mode == "shared-coalesce") setenv("DANKATTN_NC_COALESCE", "1", 1);
    Tokens prefix(retry || mode == "shared-mtp-valid" ? 544 : 512, 42);
    Tokens a = prefix;
    // With five pages only one of two readers can grow to a fourth
    // logical page until the first finisher releases its private tail.
    a.resize(grow ? 748 : prefix.size()+32, 53);
    Tokens b = a;
    if (!cold) {
      b[prefix.size()] = 57;
      auto warm = push(2, prefix, 1);
      if (draft) warm->flags |= 1u;
      run();
      assert(m.radix_shared_pages(a, false, 1).size() == 2);
      if (other) assert(m.radix_shared_pages(b, false, 2).size() == (mode == "shared-adapter" ? 0 : 2));
      if (m.has_mtp) {
        // A folded tail has one pending shifted label. At exactly 512
        // tokens the second target page is still writable by an MTP reader.
        const size_t expected = !draft ? 0 : mode == "shared-mtp-tail" ? 1 : 2;
        assert(m.radix_shared_pages(b, true, 1).size() == expected);
      }
      if (mode == "shared-stale") {
        p.ensure_lane_pages(0, 3*NC_PAGE_SIZE);
        const auto victim = p.lanes[0].pages.back();
        m.release_lane_pages(0);
        assert(victim == p.ckpts[0].pages.front() && !p.ckpt_valid(p.ckpts[0]));
      } else if (mode == "shared-disk-failure") {
        // A preferred disk hit with a missing manifest recycles a RAM page
        // before failing. No prefix may be credited or mounted from it.
        auto& disk = p.kv_store.ckpts.emplace_back();
        disk.ids = a;
        disk.has_logits = true;
        disk.adapter = 1;
        p.kv_store.enabled = true;
        assert(m.radix_match_len(a, false, 1) == a.size());
      }
      if (stale) assert(m.radix_shared_pages(a, false, 1).empty());
    }
    const unsigned count = draft ? 1 : grow ? 24 : 5;
    auto first = push(0, a, 1, false, count);
    auto second = push(1, b, other ? 2 : 1, false, count);
    if (draft) first->flags |= 1u;
    if (m.has_mtp) second->flags |= 1u;
    if (mode == "shared-cancel") p.cancel_during_step = &second->cancel;
    run();
    if (retry) {
      // Protecting the original tail during COW needs a fifth temporary
      // page. The second mount must roll back and wait for the first lane.
      assert(p.stats.mount_failed && p.stats.partial == 2);
    }
    if (mode == "shared-disk-failure") assert(p.kv_store.stats.restore_failures == 1);
    if (mode == "shared-mtp-ar") assert(!m.last_resumed_spec());
    assert(p.max_logical == (serial ? 3 : grow ? 7 : 6));
    assert(p.max_saved == (serial ? 0 : 2));
    if (!draft) assert(p.max_batch == (serial || second->cancel ? 1 : 2));
  } else if (mode.starts_with("priority-") || mode == "control-fifo") {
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
