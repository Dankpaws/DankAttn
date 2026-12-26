#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace nemochonk {

// Exact element-wise longest common prefix of token IDs.
inline size_t exact_lcp(std::span<const uint32_t> a, std::span<const uint32_t> b) {
  const size_t n = std::min(a.size(), b.size());
  size_t i = 0;
  while (i < n && a[i] == b[i]) ++i;
  return i;
}

// Canonical chunk-aligned boundary for exact solo-equivalent prefix coalescing.
// Identical complete prompts share their exact length; divergent prompts cut on
// a multiple of chunk_size from the start of the uncached suffix. A mounted
// prefix can put that origin partway through a physical page.
inline size_t canonical_shared_boundary(std::span<const uint32_t> a, std::span<const uint32_t> b,
                                        size_t chunk_size, size_t min_share = 128, size_t origin = 0) {
  const size_t lcp = exact_lcp(a, b);
  if (lcp < min_share) return 0;
  if (lcp == a.size() && lcp == b.size()) return lcp;
  if (!chunk_size || lcp <= origin || lcp - origin < chunk_size) return 0;
  const size_t aligned = lcp - (lcp - origin) % chunk_size;
  return aligned >= min_share ? aligned : 0;
}

// Scheduler-local single-flight registry for in-flight prefix coalescing.
// Metal-free and single-threaded: one leader executes each compatible shared
// prefix while followers remain Waiting on their admitted lanes (holding their
// own PageBudget grants) and skip SRPF scheduling and starvation aging.
//
// Invariants:
// - Generation-qualified Ticket prevents stale references after lane reuse.
// - A lane belongs to at most one flight; leaders never wait on another leader.
// - Retirement/cancellation/abort of a leader immediately releases all followers
//   to Ready at their existing offsets so nothing can hang.
// - Publication is synchronous: followers attach if the callback succeeds, or
//   return to Ready to promote/re-prefill on the next scheduling pass.
template<size_t N>
class PrefixCoalesce {
public:
  using Ids = std::span<const uint32_t>;

  struct Ticket {
    uint32_t lane = 0;
    uint64_t generation = 0;
    bool valid() const { return generation != 0; }
    bool operator==(const Ticket&) const = default;
  };

  struct Key {
    uint64_t model_epoch = 0;
    uint64_t execution_plan = 0;
    bool speculative = false;
    bool operator==(const Key&) const = default;
  };

  struct Candidate {
    Ticket ticket{};
    Key key{};
    Ids ids{};
    size_t offset = 0;
    uint64_t order = 0; // smaller is older (tie-break)
    bool eligible = false;
  };

  enum class Role : uint8_t { Ready, Leader, Waiting };

  struct Flight {
    bool active = false;
    Ticket leader{};
    Key key{};
    size_t boundary = 0;
    std::array<Ticket, N> followers{};
    size_t count = 0;
  };

  Role role(Ticket t) const {
    if (!t.valid() || t.lane >= N) return Role::Ready;
    const auto& e = entries_[t.lane];
    return e.ticket == t ? e.role : Role::Ready;
  }

  size_t stop_at(Ticket t) const {
    if (role(t) != Role::Leader) return 0;
    const auto fi = entries_[t.lane].flight;
    if (fi >= N || !flights_[fi].active || flights_[fi].leader != t) return 0;
    return flights_[fi].boundary;
  }

  size_t follower_count(Ticket t) const {
    if (role(t) != Role::Leader) return 0;
    const auto fi = entries_[t.lane].flight;
    if (fi >= N || !flights_[fi].active || flights_[fi].leader != t) return 0;
    return flights_[fi].count;
  }

  // Reconcile eligible prefilling lanes into single-flight groups.
  // boundary_fn(leader_candidate, follower_candidate) returns the safe shared
  // boundary B (0 if incompatible or no useful boundary > both offsets).
  template<class BoundaryFn>
  void reconcile(std::span<const Candidate> cands, BoundaryFn&& boundary_fn) {
    // 1. Prune entries whose ticket is no longer present or no longer eligible.
    auto find_cand = [&](Ticket t) -> const Candidate* {
      for (const auto& c : cands)
        if (c.eligible && c.ticket == t) return &c;
      return nullptr;
    };

    for (size_t fi = 0; fi < N; ++fi) {
      auto& fl = flights_[fi];
      if (!fl.active) continue;
      const Candidate* lead = find_cand(fl.leader);
      if (!lead || !(lead->key == fl.key) || lead->offset >= fl.boundary) {
        dissolve(fi);
        continue;
      }
      size_t keep = 0;
      for (size_t k = 0; k < fl.count; ++k) {
        const Ticket ft = fl.followers[k];
        const Candidate* fc = find_cand(ft);
        if (!fc || !(fc->key == fl.key) || fc->offset >= fl.boundary ||
            boundary_fn(*lead, *fc) < fl.boundary) {
          clear_entry(ft);
          continue;
        }
        fl.followers[keep++] = ft;
      }
      fl.count = keep;
      if (!fl.count) dissolve(fi);
    }

    // 2. Register any eligible Ready lanes into existing compatible flights.
    for (const auto& fc : cands) {
      if (!fc.eligible || !fc.ticket.valid() || fc.ticket.lane >= N) continue;
      if (role(fc.ticket) != Role::Ready) continue;
      for (size_t fi = 0; fi < N; ++fi) {
        auto& fl = flights_[fi];
        if (!fl.active || !(fl.key == fc.key) || fc.offset >= fl.boundary) continue;
        const Candidate* lead = find_cand(fl.leader);
        if (!lead) continue;
        const size_t b = boundary_fn(*lead, fc);
        if (b >= fl.boundary && fl.count < N) {
          fl.followers[fl.count++] = fc.ticket;
          entries_[fc.ticket.lane] = {fc.ticket, Role::Waiting, fi};
          break;
        }
      }
    }

    // 3. Build deterministic election order for remaining Ready lanes:
    //    furthest progress first, then oldest order, then lowest lane index.
    std::array<size_t, N> ord{};
    size_t nready = 0;
    for (size_t i = 0; i < cands.size() && nready < N; ++i) {
      const auto& c = cands[i];
      if (!c.eligible || !c.ticket.valid() || c.ticket.lane >= N) continue;
      if (role(c.ticket) != Role::Ready) continue;
      ord[nready++] = i;
    }
    std::sort(ord.begin(), ord.begin() + ptrdiff_t(nready), [&](size_t ia, size_t ib) {
      const auto& a = cands[ia];
      const auto& b = cands[ib];
      if (a.offset != b.offset) return a.offset > b.offset;
      if (a.order != b.order) return a.order < b.order;
      return a.ticket.lane < b.ticket.lane;
    });

    for (size_t p = 0; p < nready; ++p) {
      const auto& lead = cands[ord[p]];
      if (role(lead.ticket) != Role::Ready) continue;
      size_t best_b = 0;
      for (size_t q = p + 1; q < nready; ++q) {
        const auto& fc = cands[ord[q]];
        if (role(fc.ticket) != Role::Ready || !(fc.key == lead.key)) continue;
        const size_t b = boundary_fn(lead, fc);
        if (b > lead.offset && b > fc.offset) {
          if (!best_b || b < best_b) best_b = b;
        }
      }
      if (!best_b) continue;
      const size_t fi = alloc_flight();
      if (fi >= N) break;
      auto& fl = flights_[fi];
      fl = {};
      fl.active = true;
      fl.leader = lead.ticket;
      fl.key = lead.key;
      fl.boundary = best_b;
      entries_[lead.ticket.lane] = {lead.ticket, Role::Leader, fi};
      for (size_t q = p + 1; q < nready && fl.count < N; ++q) {
        const auto& fc = cands[ord[q]];
        if (role(fc.ticket) != Role::Ready || !(fc.key == lead.key)) continue;
        const size_t b = boundary_fn(lead, fc);
        if (b >= best_b && best_b > fc.offset) {
          fl.followers[fl.count++] = fc.ticket;
          entries_[fc.ticket.lane] = {fc.ticket, Role::Waiting, fi};
        }
      }
      if (!fl.count) dissolve(fi);
    }
  }

  // Synchronously notify followers when leader reaches >= flight.boundary.
  // attach_fn(follower_ticket, boundary) returns true if follower attached to
  // the published checkpoint. Always dissolves the flight after fanout so
  // nested branches re-elect cleanly on the next reconcile().
  template<class AttachFn>
  size_t publish(Ticket leader, size_t reached, AttachFn&& attach_fn) {
    if (role(leader) != Role::Leader) return 0;
    const size_t fi = entries_[leader.lane].flight;
    if (fi >= N || !flights_[fi].active || flights_[fi].leader != leader) return 0;
    auto& fl = flights_[fi];
    if (reached < fl.boundary) return 0;
    const size_t b = fl.boundary;
    std::array<Ticket, N> followers = fl.followers;
    const size_t count = fl.count;
    dissolve(fi);
    size_t attached = 0;
    for (size_t i = 0; i < count; ++i) {
      if (attach_fn(followers[i], b)) ++attached;
    }
    return attached;
  }

  // Remove a follower or dissolve the flight if this ticket is its leader.
  void retire(Ticket t) noexcept {
    if (!t.valid() || t.lane >= N) return;
    const auto& e = entries_[t.lane];
    if (!(e.ticket == t) || e.flight >= N) return;
    const size_t fi = e.flight;
    auto& fl = flights_[fi];
    if (!fl.active) { entries_[t.lane] = {}; return; }
    if (e.role == Role::Leader && fl.leader == t) {
      dissolve(fi);
      return;
    }
    if (e.role == Role::Waiting) {
      size_t keep = 0;
      for (size_t k = 0; k < fl.count; ++k) {
        if (!(fl.followers[k] == t)) fl.followers[keep++] = fl.followers[k];
      }
      fl.count = keep;
      entries_[t.lane] = {};
      if (!fl.count) dissolve(fi);
    }
  }

  void abort(Ticket t) noexcept { retire(t); }

  void clear() noexcept {
    for (auto& e : entries_) e = {};
    for (auto& f : flights_) f = {};
  }

private:
  struct Entry {
    Ticket ticket{};
    Role role = Role::Ready;
    size_t flight = N;
  };

  size_t alloc_flight() const noexcept {
    for (size_t i = 0; i < N; ++i)
      if (!flights_[i].active) return i;
    return N;
  }

  void clear_entry(Ticket t) noexcept {
    if (t.valid() && t.lane < N && entries_[t.lane].ticket == t)
      entries_[t.lane] = {};
  }

  void dissolve(size_t fi) noexcept {
    auto& fl = flights_[fi];
    if (!fl.active) return;
    clear_entry(fl.leader);
    for (size_t i = 0; i < fl.count; ++i) clear_entry(fl.followers[i]);
    fl = {};
  }

  std::array<Entry, N> entries_{};
  std::array<Flight, N> flights_{};
};

} // namespace nemochonk
