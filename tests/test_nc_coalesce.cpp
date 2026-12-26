#include "nemochonk/admission.h"
#include "nemochonk/prefix_coalesce.h"
#include <array>
#include <cassert>
#include <vector>

using namespace nemochonk;
using IDs = std::vector<uint32_t>;
using Coalesce = PrefixCoalesce<8>;

static IDs make_prompt(size_t n, uint32_t token = 101) {
  return IDs(n, token);
}

static IDs append(IDs ids, uint32_t token, size_t n = 1) {
  ids.insert(ids.end(), n, token);
  return ids;
}

static size_t align_boundary(const Coalesce::Candidate& a, const Coalesce::Candidate& b) {
  const size_t lcp = exact_lcp(a.ids, b.ids);
  if (lcp < 128) return 0;
  // For identical complete prompts allow exact end; otherwise require 256-token page alignment.
  if (lcp == a.ids.size() && lcp == b.ids.size()) return lcp;
  const size_t aligned = (lcp / 256) * 256;
  return aligned >= 128 ? aligned : 0;
}

static void test_identical_cold() {
  std::array<IDs, 8> prompts;
  std::array<Coalesce::Candidate, 8> cands;
  Coalesce::Key key{1, 1, false};
  for (uint32_t i = 0; i < 8; ++i) {
    prompts[i] = make_prompt(8192);
    cands[i] = {{i, i + 1}, key, prompts[i], 0, i, true};
  }
  Coalesce pc;
  pc.reconcile(cands, align_boundary);
  assert(pc.role(cands[0].ticket) == Coalesce::Role::Leader);
  assert(pc.stop_at(cands[0].ticket) == 8192);
  assert(pc.follower_count(cands[0].ticket) == 7);
  for (uint32_t i = 1; i < 8; ++i)
    assert(pc.role(cands[i].ticket) == Coalesce::Role::Waiting);

  size_t reused_total = 0;
  size_t attached = pc.publish(cands[0].ticket, 8192, [&](Coalesce::Ticket ft, size_t b) {
    assert(b == 8192);
    reused_total += b;
    cands[ft.lane].offset = b;
    return true;
  });
  assert(attached == 7);
  assert(reused_total == 7 * 8192);
  for (uint32_t i = 0; i < 8; ++i)
    assert(pc.role(cands[i].ticket) == Coalesce::Role::Ready);
}

static void test_divergent_suffix_and_nested() {
  IDs p = make_prompt(4096);
  IDs x = append(p, 300, 1024);
  IDs a = append(x, 201, 17);
  IDs b = append(x, 202, 31);
  IDs c = append(p, 203, 63);
  Coalesce::Key key{1, 1, false};
  std::array<Coalesce::Candidate, 3> cands{{
      {{0, 10}, key, a, 0, 0, true},
      {{1, 11}, key, b, 0, 1, true},
      {{2, 12}, key, c, 0, 2, true},
  }};
  Coalesce pc;
  pc.reconcile(cands, align_boundary);
  assert(pc.role(cands[0].ticket) == Coalesce::Role::Leader);
  assert(pc.stop_at(cands[0].ticket) == 4096);
  assert(pc.follower_count(cands[0].ticket) == 2);

  size_t computed = 4096;
  size_t attached = pc.publish(cands[0].ticket, 4096, [&](Coalesce::Ticket ft, size_t bnd) {
    cands[ft.lane].offset = bnd;
    return true;
  });
  cands[0].offset = 4096;
  assert(attached == 2);

  // Second wave: A and B still share X (1024 tokens); C diverged.
  pc.reconcile(cands, align_boundary);
  assert(pc.role(cands[0].ticket) == Coalesce::Role::Leader);
  assert(pc.stop_at(cands[0].ticket) == 5120);
  assert(pc.role(cands[1].ticket) == Coalesce::Role::Waiting);
  assert(pc.role(cands[2].ticket) == Coalesce::Role::Ready);
  attached = pc.publish(cands[0].ticket, 5120, [&](Coalesce::Ticket ft, size_t bnd) {
    cands[ft.lane].offset = bnd;
    return true;
  });
  cands[0].offset = 5120;
  computed += 1024;
  assert(attached == 1);
  // Remaining unique tails: A(17), B(31), C(63).
  computed += (a.size() - cands[0].offset) + (b.size() - cands[1].offset) + (c.size() - cands[2].offset);
  assert(computed == 4096 + 1024 + 17 + 31 + 63);
}

static void test_leader_cancel_and_promotion() {
  IDs p = make_prompt(8192);
  Coalesce::Key key{1, 1, false};
  std::array<Coalesce::Candidate, 3> cands{{
      {{0, 1}, key, p, 0, 0, true},
      {{1, 2}, key, p, 0, 1, true},
      {{2, 3}, key, p, 0, 2, true},
  }};
  Coalesce pc;
  pc.reconcile(cands, align_boundary);
  assert(pc.role(cands[0].ticket) == Coalesce::Role::Leader);

  // Leader cancels before publication: followers immediately return to Ready.
  pc.retire(cands[0].ticket);
  assert(pc.role(cands[1].ticket) == Coalesce::Role::Ready);
  assert(pc.role(cands[2].ticket) == Coalesce::Role::Ready);

  // Re-reconcile promotes lane 1 cleanly.
  cands[0].eligible = false;
  pc.reconcile(cands, align_boundary);
  assert(pc.role(cands[1].ticket) == Coalesce::Role::Leader);
  assert(pc.role(cands[2].ticket) == Coalesce::Role::Waiting);

  // Stale generation ticket must be ignored after lane 1 is reused.
  Coalesce::Ticket stale{1, 1};
  pc.retire(stale);
  assert(pc.role(cands[1].ticket) == Coalesce::Role::Leader);
  assert(pc.role(cands[2].ticket) == Coalesce::Role::Waiting);

  // Publication decline / failed attach leaves everyone Ready (no hang).
  assert(pc.publish(cands[1].ticket, 8192, [](Coalesce::Ticket, size_t) { return false; }) == 0);
  assert(pc.role(cands[2].ticket) == Coalesce::Role::Ready);
}

static void test_follower_cancel_and_bypass() {
  IDs p = make_prompt(4096);
  IDs short_lcp = make_prompt(127);
  Coalesce::Key k_ar{1, 1, false}, k_mtp{1, 1, true}, k_other{2, 1, false};
  std::array<Coalesce::Candidate, 6> cands{{
      {{0, 1}, k_ar, p, 0, 0, true},
      {{1, 2}, k_ar, p, 0, 1, true},
      {{2, 3}, k_ar, p, 0, 2, true},
      {{3, 4}, k_ar, short_lcp, 0, 3, true},   // LCP < 128 -> Ready
      {{4, 5}, k_mtp, p, 0, 4, true},          // different spec mode -> Ready
      {{5, 6}, k_other, p, 0, 5, true},        // different model epoch -> Ready
  }};
  Coalesce pc;
  pc.reconcile(cands, align_boundary);
  assert(pc.role(cands[0].ticket) == Coalesce::Role::Leader);
  assert(pc.follower_count(cands[0].ticket) == 2);
  assert(pc.role(cands[3].ticket) == Coalesce::Role::Ready);
  assert(pc.role(cands[4].ticket) == Coalesce::Role::Ready);
  assert(pc.role(cands[5].ticket) == Coalesce::Role::Ready);

  // Cancel middle follower; leader and lane 2 survive.
  pc.retire(cands[1].ticket);
  cands[1].eligible = false;
  assert(pc.role(cands[0].ticket) == Coalesce::Role::Leader);
  assert(pc.follower_count(cands[0].ticket) == 1);
  assert(pc.role(cands[2].ticket) == Coalesce::Role::Waiting);

  // Ineligible (vision/LoRA) lane stays Ready.
  cands[0].eligible = false;
  pc.reconcile(cands, align_boundary);
  assert(pc.role(cands[2].ticket) == Coalesce::Role::Ready);
}

struct SimResult {
  unsigned completed = 0, reloads = 0, useful_slices = 0, total_work = 0;
  unsigned peak_cold = 0, pending = 0;
};

static SimResult simulate_surge(unsigned prefill_cap) {
  constexpr unsigned RESIDENT = 2, JOBS = 16, SLICES = 8;
  struct Job { unsigned id, done = 0; bool resident = false; };
  std::vector<Job> queued;
  for (unsigned i = 0; i < JOBS; ++i) queued.push_back({i, 0, false});
  std::vector<Job> active;
  std::vector<unsigned> lru; // front = LRU, back = MRU
  AdmissionCap cap{8, prefill_cap, false, false};
  SimResult r;

  auto touch_lru = [&](unsigned id) -> bool {
    auto it = std::find(lru.begin(), lru.end(), id);
    if (it != lru.end()) {
      lru.erase(it);
      lru.push_back(id);
      return true;
    }
    if (lru.size() >= RESIDENT) lru.erase(lru.begin());
    lru.push_back(id);
    return false;
  };

  while (!queued.empty() || !active.empty()) {
    while (!queued.empty() && cap.allow(unsigned(active.size()), unsigned(active.size()), 0, 100)) {
      active.push_back(queued.front());
      queued.erase(queued.begin());
    }
    r.peak_cold = std::max(r.peak_cold, unsigned(active.size()));
    for (auto& j : active) {
      const bool hit = touch_lru(j.id);
      if (j.done > 0 && !hit) ++r.reloads;
      ++j.done;
      ++r.useful_slices;
    }
    active.erase(std::remove_if(active.begin(), active.end(), [&](const Job& j) {
      if (j.done >= SLICES) { ++r.completed; return true; }
      return false;
    }), active.end());
  }
  r.total_work = r.useful_slices + r.reloads;
  r.pending = unsigned(queued.size() + active.size());
  return r;
}

static void test_canonical_boundary() {
  // Exact full length for identical prompts; multiple of PFM (2048) for divergent prompts.
  IDs d1 = append(make_prompt(9022), 11, 14);
  IDs d2 = append(make_prompt(9022), 22, 14);
  assert(canonical_shared_boundary(d1, d2, 2048, 128) == 8192);
  assert(canonical_shared_boundary(d1, d2, 2048, 128, 257) == 8449);
  assert(canonical_shared_boundary(d1, d2, 2048, 128, 8191) == 0);
  assert(canonical_shared_boundary(d1, d2, 2048, 128, 9023) == 0);
  assert(canonical_shared_boundary(d1, d1, 2048, 128, 8191) == d1.size());
  assert(canonical_shared_boundary(d1, d1, 2048, 128) == 9036);
  assert(canonical_shared_boundary(make_prompt(1500), append(make_prompt(1500), 9, 5), 2048, 128) == 0);
}

static void test_admission_cap_and_hysteresis() {
  // Fairness: max 3 bypasses before forcing FIFO head; aged head always goes first.
  AdmissionCap c{4, 2, true, true};
  auto always_warm = [](size_t i) { return i > 0; };
  assert(c.pick(4, false, always_warm) == 1);
  c.committed(1);
  assert(c.pick(4, false, always_warm) == 1);
  c.committed(1);
  assert(c.pick(4, false, always_warm) == 1);
  c.committed(1);
  assert(c.pick(4, false, always_warm) == 0); // forced FIFO after 3 skips
  c.committed(0);
  assert(c.pick(4, true, always_warm) == 0);  // aged head wins immediately

  // Occupancy hysteresis: >=85% enters tight, 75% stays tight, <=65% exits.
  assert(c.allow(1, 0, 85, 100));   // enters tight; cap becomes (4+1)/2=2, prefill=1
  assert(c.slow());
  assert(!c.allow(2, 0, 75, 100));  // still tight at 75%
  assert(!c.allow(1, 1, 75, 100));  // prefill capped to 1
  assert(c.allow(1, 0, 65, 100));   // exits tight at 65%
  assert(!c.slow());

  // Hit-rate slump hysteresis: warm (>=5/8) -> slump (<=2/8) -> recover (>=5/8).
  for (int i = 0; i < 8; ++i) c.observe(i < 6);
  assert(!c.slow());
  for (int i = 0; i < 8; ++i) c.observe(i < 2);
  assert(c.slow());
  for (int i = 0; i < 8; ++i) c.observe(i < 5);
  assert(!c.slow());

  // Anti-thrash surge simulation.
  auto unlimited = simulate_surge(8);
  auto limited = simulate_surge(2);
  assert(unlimited.completed == 16 && limited.completed == 16);
  assert(unlimited.reloads > 0);
  assert(limited.reloads == 0);
  assert(limited.peak_cold == 2);
  assert(limited.useful_slices == 16 * 8);
  assert(limited.total_work < unlimited.total_work);
  assert(limited.pending == 0);
}

static void test_page_budget_interaction() {
  PageBudget<3> b{10};
  assert(b.reserve(0, 6, 9));       // leader
  assert(b.claims[1].granted == 0); // queued follower owns no grant
  assert(!b.reserve(1, 4, 7));      // shared reader still needs Banker's safety
  assert(b.claims[1].granted == 0 && b.claims[0].granted == 6);

  b.release(0);                     // leader cancelled
  assert(b.reserve(1, 4, 7));       // promoted follower
  assert(b.reserve(2, 3, 10));
  assert(!b.reserve(2, 4, 10));     // unsafe growth leaves grant intact
  assert(b.claims[2].granted == 3);

  assert(b.reserve(1, 7, 7));
  b.release(1);
  assert(b.reserve(2, 10, 10));
  b.release(2);
  for (auto cl : b.claims) assert(cl.granted == 0 && cl.limit == 0);
}

int main() {
  test_identical_cold();
  test_divergent_suffix_and_nested();
  test_leader_cancel_and_promotion();
  test_follower_cancel_and_bypass();
  test_canonical_boundary();
  test_admission_cap_and_hysteresis();
  test_page_budget_interaction();
  return 0;
}
