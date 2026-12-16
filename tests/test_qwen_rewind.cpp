#include "core/qwen_prefill.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <memory>
#include <unordered_set>
#include <vector>

namespace pf = dankattn::qwen_pf;
constexpr uint32_t MP = 4096, CKPT = 1024, window = 2048, cap = window;
using Tokens = std::vector<uint32_t>;
struct Slot {
  uint32_t abs_pos, tok_id;
  uint64_t prefix_hash;
  bool operator==(const Slot&) const = default;
};
using Ring = std::array<Slot, cap>;
constexpr uint64_t initial = 14695981039346656037ull;
uint64_t mix(uint64_t h, uint32_t tok) { return (h ^ tok) * 1099511628211ull; }

// The oracle always writes one row at a time. Branch by copying the live
// state at the split, including its wrapped ring, then append only new rows.
struct Reference {
  Tokens history;
  Ring ring{};
  uint64_t hash = initial;

  Reference branch(uint32_t end, uint32_t turn) const {
    Reference r = *this;
    for (uint32_t p = history.size(); p < end; ++p) {
      const uint32_t tok = (turn * 7919 + p * 31) % 65521;
      r.history.push_back(tok);
      r.hash = mix(r.hash, tok);
      r.ring[p % cap] = {p, tok, r.hash};
    }
    return r;
  }
};

template<class T> using Pool = std::vector<std::unique_ptr<T>>;
template<class T> std::unique_ptr<T> acquire(Pool<T>& pool, const T& value) {
  if (pool.empty()) return std::make_unique<T>(value);
  auto b = std::move(pool.back());
  pool.pop_back();
  *b = value;
  return b;
}

struct Checkpoint {
  uint32_t pos, pinned;
  std::unique_ptr<uint64_t> blob;
  std::unique_ptr<Ring> df2_blob;
};

struct Model {
  Tokens history;
  uint64_t hash = initial;
  Ring ring{};
  uint32_t ctx = 0, valid = 0, tick = 0, df2_ready = 0;
  bool synced = false;
  std::vector<Checkpoint> ckpts;
  Pool<uint64_t> pool;
  static constexpr size_t DF2_CKPT_POOL_MAX = 1;
  Pool<Ring> df2_pool, df2_drop;
  std::unordered_set<const Ring*> resident;
  size_t unregistered = 0;

  std::unique_ptr<Ring> acquire_df2(const Ring& value) {
    const bool fresh = df2_pool.empty();
    auto b = acquire(df2_pool, value);
    const bool added = resident.insert(b.get()).second;
    assert(added == fresh);
    return b;
  }
  void drain_df2_drop() {
    for (auto& b : df2_drop) {
      const size_t removed = resident.erase(b.get());
      assert(removed == 1);
      unregistered += removed;
    }
    df2_drop.clear();
  }

  uint32_t pos() const { return history.size(); }
  bool lane_ok() const { return synced && ctx == pos(); }
  uint32_t common(const Tokens& q) const {
    uint32_t p = 0;
    while (p < pos() && p < q.size() - 1 && history[p] == q[p]) ++p;
    return p;
  }
  void check(const Reference& ref, bool complete = true) const {
    assert(history == ref.history && hash == ref.hash);
    if (complete) assert(lane_ok() && valid == std::min(pos(), cap));
    if (valid) assert(ctx == pos());
    for (uint32_t p = pos() - valid; p < pos(); ++p)
      assert(ring[p % cap] == ref.ring[p % cap]);
  }

  void recycle(Checkpoint& c) {
    pool.push_back(std::move(c.blob));
    if (c.df2_blob) {
      auto& dest = df2_pool.size() < DF2_CKPT_POOL_MAX ? df2_pool : df2_drop;
      dest.push_back(std::move(c.df2_blob));
    }
  }
  void clear_ckpts() {
    for (auto& c : ckpts) recycle(c);
    ckpts.clear();
    drain_df2_drop();
  }
  void save_ckpt() {
    Checkpoint c{pos(), 0, acquire(pool, hash), nullptr};
    if (pf::ring_complete(pos(), ctx, valid, window)) c.df2_blob = acquire_df2(ring);
    ckpts.push_back(std::move(c));
    // Short retention exercises pruning without a huge prompt.
    for (size_t i = 0; i + 2 < ckpts.size();) {
      if (ckpts[i].pinned || ckpts[i].pos % 8192 == 0) ++i;
      else {
        recycle(ckpts[i]);
        ckpts.erase(ckpts.begin() + i);
      }
    }
    drain_df2_drop();
  }
  void pin(Checkpoint& c) {
    c.pinned = ++tick;
    Checkpoint* oldest = &c;
    unsigned count = 0;
    for (auto& k : ckpts) if (k.pinned) {
      if (k.pinned < oldest->pinned) oldest = &k;
      ++count;
    }
    if (count > 4) oldest->pinned = 0;
  }
  uint32_t draft_checkpoint(uint32_t shared, uint32_t end) const {
    uint32_t best = 0;
    for (const auto& c : ckpts)
      if (c.pos <= shared && c.pos <= pos() &&
          pf::ckpt_df2_usable(c.pos, bool(c.df2_blob), end, window, synced, ctx, cap))
        best = std::max(best, c.pos);
    return best;
  }
  bool restore_ckpt(uint32_t limit) {
    while (!ckpts.empty() && ckpts.back().pos > limit) {
      recycle(ckpts.back());
      ckpts.pop_back();
    }
    drain_df2_drop();
    if (ckpts.empty()) return false;
    auto& c = ckpts.back();
    pin(c);
    history.resize(c.pos);
    hash = *c.blob;
    if (c.df2_blob) ring = *c.df2_blob;
    synced = c.df2_blob || (synced && pf::ring_survives(ctx, pos(), cap));
    ctx = pos();
    valid = synced ? std::min(pos(), cap) : 0;
    return true;
  }
  void fork_prefix(Model& src, uint32_t limit, bool copy_df2 = true) {
    clear_ckpts();
    for (auto it = src.ckpts.rbegin(); it != src.ckpts.rend(); ++it) {
      if (it->pos > limit || it->pos > src.pos()) continue;
      src.pin(*it);
      history.assign(src.history.begin(), src.history.begin() + it->pos);
      hash = *it->blob;
      synced = copy_df2 && it->df2_blob;
      if (synced) ring = *it->df2_blob;
      ctx = pos();
      valid = synced ? std::min(pos(), cap) : 0;
      return;
    }
    assert(false);
  }
  void keep_fork_checkpoint(const Model& src) {
    if (!ckpts.empty()) return;
    for (auto it = src.ckpts.rbegin(); it != src.ckpts.rend(); ++it) {
      if (it->pos > pos()) continue;
      Checkpoint c{it->pos, 0, acquire(pool, *it->blob), nullptr};
      if (it->df2_blob) c.df2_blob = acquire_df2(*it->df2_blob);
      ckpts.push_back(std::move(c));
      return;
    }
  }
  void feed(const Tokens& q, uint32_t end, bool spec = true, uint32_t remaining = 0) {
    while (pos() < end) {
      const uint32_t rows = std::min(end - pos(), MP - pos() % MP);
      const uint32_t stop = pos() + rows;
      const bool commit = spec && !pf::overwrite_ring(remaining, window) && stop + window >= end;
      for (uint32_t p = pos(); p < stop; ++p) {
        hash = mix(hash, q[p]);
        history.push_back(q[p]);
        if (commit && stop - p <= cap) {
          const uint32_t abs = ctx + rows - (stop - p);
          ring[abs % cap] = {abs, q[p], hash};
        }
      }
      if (spec) ctx += rows;
      valid = commit ? pf::advance_valid(valid, std::min(rows, cap), cap) : 0;
      if (pos() % CKPT == 0) save_ckpt();
    }
    synced = spec && !remaining;
  }
  void reset() {
    clear_ckpts();
    history.clear();
    hash = initial;
    ctx = valid = 0;
    synced = false;
  }
  uint32_t generate(const Tokens& q, bool masked = false, bool spec = true) {
    const uint32_t end = q.size() - masked;
    if (common(q) != pos() || (spec && !synced)) {
      const uint32_t resume = spec ? draft_checkpoint(common(q), end) : common(q);
      if (!resume || !restore_ckpt(resume)) reset();
    }
    const uint32_t reuse = pos();
    if (reuse < end) feed(q, end, spec);
    return reuse;
  }
  uint32_t resume_to(const Tokens& q) {
    const uint32_t shared = common(q);
    if (shared != pos() && !restore_ckpt(draft_checkpoint(shared, q.size()))) reset();
    if (!lane_ok()) {
      if (pos() && !pf::overwrite_ring(q.size() - pos(), window)) reset();
      ctx = pos();
      valid = 0;
    }
    return pos();
  }
  uint32_t admit(const Tokens& q, Model* donor = nullptr, bool lending = true) {
    const uint32_t own = common(q) == pos() ? pos() : draft_checkpoint(common(q), q.size());
    if (donor) {
      const uint32_t limit = pf::fork_limit(q.size(), true, true, window, CKPT);
      const uint32_t shared = donor->common(q);
      uint32_t best = 0;
      for (const auto& c : donor->ckpts)
        if (c.pos <= shared && c.pos <= donor->pos() &&
            pf::fork_ckpt_df2_usable(c.pos, bool(c.df2_blob), limit, q.size() - 1))
          best = std::max(best, c.pos);
      if (best >= own + CKPT) fork_prefix(*donor, best);
    }
    const uint32_t reuse = resume_to(q);
    df2_ready = 0;
    if (lending && pos() && !lane_ok()) {
      synced = false;
      valid = 0;
      ctx = pos();
      df2_ready = pos() + window;
    }
    feed(q, q.size());
    if (pos() < df2_ready) synced = false;
    return reuse;
  }
};

void test_lane_rotation_pool_cap() {
  Model lanes[2];
  for (uint32_t turn = 0; turn < 6; ++turn) {
    auto& lane = lanes[turn % 2];
    const auto prompt = Reference{}.branch(12 * MP, turn);
    // Feed one block at a time so every retained checkpoint saves a complete ring.
    for (uint32_t end = MP; end <= prompt.history.size(); end += MP)
      lane.feed(prompt.history, end);
    lane.check(prompt);
    const size_t before = lane.resident.size();
    const size_t prior = lane.unregistered;
    assert(before >= 6);
    assert(lane.restore_ckpt(8192));
    assert(lane.df2_pool.size() <= 1 && lane.df2_drop.empty());
    assert(lane.resident.size() == 2);  // restored checkpoint and one spare
    assert(lane.unregistered - prior == before - 2);
    lane.reset();
    assert(lane.df2_pool.size() == 1 && lane.df2_drop.empty());
    assert(lane.resident.size() == 1 && lane.resident.count(lane.df2_pool.back().get()));
    assert(lane.unregistered - prior == before - 1);
  }
}

int main() {
  test_lane_rotation_pool_cap();
  const auto early = Reference{}.branch(4096, 1);
  const auto split = early.branch(8192, 1);
  const auto replay = split.branch(9000, 1);
  const auto long_prompt = split.branch(12000, 2);
  Model main_slot, donor;
  main_slot.feed(replay.history, 9000);
  main_slot.check(replay);
  assert(main_slot.ckpts.back().pos == 8192 && main_slot.ckpts.back().df2_blob);
  assert(*main_slot.ckpts.back().df2_blob == split.ring);
  assert(main_slot.generate(replay.history) == 8192);
  main_slot.check(replay);
  donor.feed(long_prompt.history, 12000);
  donor.check(long_prompt);
  assert(donor.ckpts.back().pos == 8192 && !donor.ckpts.back().df2_blob);

  Model worker, fallback;
  assert(worker.admit(replay.history, &main_slot) == 8192);
  assert(worker.df2_ready == 0);
  worker.check(replay);
  assert(fallback.admit(replay.history, &donor) == 4096);
  assert(fallback.df2_ready == 4096 + window && fallback.pos() >= fallback.df2_ready);
  fallback.check(replay);
  // The refill saved a wrapped ring on the worker. Lending must not defer
  // drafting on subsequent short branches that restore it.
  for (uint32_t turn : {3u, 4u, 5u}) {
    const auto next = split.branch(8500 + turn, turn);
    assert(fallback.admit(next.history) == 8192 && fallback.df2_ready == 0);
    fallback.check(next);
  }

  // #65: keep private copies, then force the donor to overwrite both buffers.
  worker.keep_fork_checkpoint(main_slot);
  auto& kept = worker.ckpts.back();
  const auto& original = main_slot.ckpts.back();
  assert(original.pinned && !kept.pinned && kept.blob != original.blob);
  assert(kept.df2_blob && kept.df2_blob != original.df2_blob);
  Model vision;
  vision.fork_prefix(main_slot, 8192, false);
  vision.ctx = 0;  // matches borrow_vision_text (serve.inc)
  assert(!vision.lane_ok() && !vision.valid);
  vision.check(split, false);
  vision.keep_fork_checkpoint(main_slot);
  const auto partial = split.branch(9216, 6);
  const auto image = partial.branch(10240, 6);
  vision.ctx = vision.pos();  // matches generate() refill rebase
  vision.feed(image.history, 9216, true, 1024);
  vision.check(partial, false);
  assert(!vision.synced && vision.valid == 1024 && !vision.ckpts.back().df2_blob);
  vision.feed(image.history, 10240);
  vision.check(image);
  main_slot.reset();
  const auto other = Reference{}.branch(9000, 7);
  main_slot.feed(other.history, 9000);
  main_slot.check(other);
  assert(main_slot.pool.empty() && main_slot.df2_pool.empty());
  assert(*main_slot.ckpts.back().blob != *kept.blob);
  assert(*main_slot.ckpts.back().df2_blob != *kept.df2_blob);
  assert(worker.restore_ckpt(8192));
  worker.check(split);

  // A masked anchor belongs to verify. Compare the entire state just before
  // that first draft read, then commit the anchor and check again.
  for (bool saved : {false, true}) for (uint32_t length : {10240u, 10241u}) {
    Model m;
    const auto& prior = saved ? replay : long_prompt;
    m.feed(prior.history, prior.history.size());
    m.check(prior);
    assert(bool(m.ckpts.back().df2_blob) == saved);
    const auto head = split.branch(length - 1, 8);
    const auto prompt = head.branch(length, 8);
    assert(m.generate(prompt.history, true) == (saved || length == 10241 ? 8192 : 4096));
    m.check(head);
    m.feed(prompt.history, length);
    m.check(prompt);
  }

  Model repeated;
  repeated.feed(replay.history, 9000);
  for (uint32_t turn : {9u, 10u, 11u, 12u}) {
    const auto next = split.branch(turn == 10 ? 17100 : 9300, turn);
    assert(repeated.generate(next.history) == 8192);
    repeated.check(next);
  }
  const auto plain = split.branch(10240, 13);
  assert(repeated.generate(plain.history, false, false) == 8192);
  repeated.check(plain, false);
  assert(!repeated.synced && !repeated.valid && !repeated.ckpts.back().df2_blob);
  const auto speculative = plain.branch(10400, 14);
  assert(repeated.generate(speculative.history) == 8192);
  repeated.check(speculative);

  // A pinned 4096 checkpoint survives pruning, then a rewind across
  // several wraps must rebuild from it without any of the newer rows.
  Model pinned;
  pinned.feed(early.history, 4096);
  pinned.check(early);
  assert(pinned.restore_ckpt(4096));
  const auto far = split.branch(20480, 15);
  pinned.feed(far.history, 20480);
  pinned.check(far);
  assert(pinned.ckpts.front().pos == 4096 && pinned.ckpts.front().pinned);
  assert(!pinned.pool.empty());
  const auto rewind = early.branch(5000, 16);
  assert(pinned.generate(rewind.history) == 4096);
  pinned.check(rewind);

  // Unwrapped ring rewind: checkpoint at 1024 has no df2_blob, but live ring never wrapped (1536 <= 2048).
  const auto u_ckpt = Reference{}.branch(1024, 17);
  const auto u_turn1 = u_ckpt.branch(1536, 17);
  const auto u_turn2 = u_ckpt.branch(1200, 18);
  Model unwrapped;
  unwrapped.feed(u_ckpt.history, 1024);
  unwrapped.resident.erase(unwrapped.ckpts.back().df2_blob.get());
  unwrapped.ckpts.back().df2_blob.reset();  // simulate checkpoint without saved df2_blob
  unwrapped.feed(u_turn1.history, 1536);
  unwrapped.check(u_turn1);
  assert(unwrapped.generate(u_turn2.history) == 1024);
  unwrapped.check(u_turn2);
  std::puts("ALL QWEN REWIND TESTS PASSED");
}
