// ERNIE-5.5 serve loop (included by main.mm): conversation slots (one main slot + E5_SIDE_LANES side lanes),
// rollback checkpoints, SSD prefix cache for slot 0, prefill chunks interleaved with decoding lanes, joint
// verify across lanes, and exact speculation for constrained / logprobs / penalty requests.
//
// Sampling is deterministic per (seed, position): a token sampled at position p is the same whether it came
// from a 1-row step, a verify row or a joint-lane row with the same logits, so speculation never changes what a
// request would have sampled from those logits.
//
// Env: E5_SIDE_LANES (side lanes, default 2), E5_SIDE_CAP (tokens per side lane, default 16384),
// E5_PCACHE (dir, default <tree>/pcache_e5; 0 = off), E5_PCACHE_GB (LRU budget, default 40),
// E5_PCACHE_FREE_GB (disk kept free, default 15), E5_CKPTS (checkpoints per slot, default 8),
// E5_DRAFT_K (max PLD draft, default 7), E5_JOINT (joint verify across lanes, default 1),
// E5_LOOP_GUARD (stop a reply whose last N tokens repeat with a period <= 64; default 1024, 0 = off),
// E5_MIN_THINK (no </think> before this many thinking tokens, default 4; 0 = off),
// E5_SPEC_CONSTRAINED (speculate on constrained / logprobs / penalty requests, default 1).
#include "../core/pcache.h"

namespace serve {

using dankattn::proto::put;
using dankattn::sched::Inbox;
using dankattn::sched::ReqP;
using dankattn::sched::Req;

struct Cfg {
  uint32_t side_lanes, side_cap, ckpts, draft_k, loop_guard, min_think;
  bool joint, spec_constrained;
  std::string pcache_dir;
  double pcache_gb, pcache_free_gb;
};
static const Cfg& cfg() {
  static Cfg c = [] {
    Cfg x;
    x.side_lanes = uint32_t(std::max(0, dankattn::env_i("E5_SIDE_LANES", 2)));
    x.side_cap = uint32_t(std::max(0, dankattn::env_i("E5_SIDE_CAP", 16384))) / 128u * 128u;
    x.ckpts = uint32_t(std::max(0, dankattn::env_i("E5_CKPTS", 8)));
    x.draft_k = uint32_t(std::max(0, dankattn::env_i("E5_DRAFT_K", 7)));
    x.loop_guard = uint32_t(std::max(0, dankattn::env_i("E5_LOOP_GUARD", 1024)));
    x.min_think = uint32_t(std::max(0, dankattn::env_i("E5_MIN_THINK", 4)));
    x.joint = dankattn::env_b("E5_JOINT", true);
    x.spec_constrained = dankattn::env_b("E5_SPEC_CONSTRAINED", true);
    x.pcache_dir = dankattn::env_s("E5_PCACHE", mtl::tree_root() + "/pcache_e5");
    x.pcache_gb = dankattn::env_f("E5_PCACHE_GB", 40.0);
    x.pcache_free_gb = dankattn::env_f("E5_PCACHE_FREE_GB", 15.0);
    return x;
  }();
  return c;
}

static Inbox& inbox_state() { static Inbox in; return in; }
static dankattn::GpuSampler& gpu_sampler() { static dankattn::GpuSampler g; return g; }

// SSD prefix cache of slot 0 (synchronous: a save happens only when slot 0 is about to be overwritten).
struct PrefixCache : dankattn::pcache::AsyncCache {
  static constexpr uint32_t PC_MIN = 4096, PC_GAIN = 1024;
  void init(const ernie55::Model& m) {
    AsyncCache::init("ernie55", ".e5p", cfg().pcache_dir, size_t(cfg().pcache_gb * 1e9),
                     size_t(cfg().pcache_free_gb * 1e9), PC_MIN, PC_GAIN,
                     [&](const std::string& p, Entry& en) {
                       if (!m.read_prefix_header(p, en.toks)) return false;
                       struct stat st{};
                       if (stat(p.c_str(), &st) != 0) return false;
                       en.bytes = size_t(st.st_size);
                       en.floor = uint32_t(en.toks.size());
                       return true;
                     });
  }
  // save the current slot (must be slot 0)
  void save(ernie55::Model& m, const std::string& protect = "") {
    if (!on || m.pos < PC_MIN) return;
    const size_t need = size_t(m.pos) * 5200 + m.ckpt_bytes(m.pos) + (size_t(1) << 20);
    AsyncCache::start_save(m.pos, m.history, need, protect, /*async=*/false, [] {},
                           [&m](const std::string& p, double* ms, size_t* bytes, uint32_t* floor) {
                             const auto t0 = std::chrono::steady_clock::now();
                             const bool ok = m.save_prefix(p, bytes);
                             *ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3;
                             *floor = m.pos;
                             return ok;
                           });
  }
  uint32_t load(ernie55::Model& m, int e, const std::vector<uint32_t>& prompt, uint32_t rid, uint32_t c0) {
    uint32_t got = 0;
    AsyncCache::start_load(ents[size_t(e)].path, rid, c0, /*async=*/false, [] {},
                           [](const std::string&) {},
                           [&](double* ms) -> uint32_t {
                             const auto t0 = std::chrono::steady_clock::now();
                             got = m.load_prefix(ents[size_t(e)].path, prompt);
                             *ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3;
                             return got;
                           });
    return got;
  }
};
static PrefixCache& pcache() { static PrefixCache p; return p; }

// Stops a reply stuck in an exact repetition: the last `n` tokens all equal the token `p` before them for some
// period p <= 64 (2026-11-24: a Kannada prompt looped "<|ERNIE_PAD|>" spelled in ordinary tokens for 12k tokens).
struct LoopGuard {
  static constexpr uint32_t P = 64;
  uint32_t hist[P] = {}, run[P + 1] = {};
  uint64_t n = 0;
  bool push(uint32_t t, uint32_t limit) {
    bool hit = false;
    for (uint32_t p = 1; p <= P; p++) {
      run[p] = (n >= p && hist[(n - p) % P] == t) ? run[p] + 1 : 0u;
      if (limit && run[p] >= limit) hit = true;
    }
    hist[n % P] = t;
    n++;
    return hit;
  }
};

struct Active {
  ReqP q;
  int slot = -1;
  std::chrono::steady_clock::time_point t0;
  std::vector<uint32_t> rest;
  size_t pref_off = 0;
  uint32_t reused = 0;
  double pms = 0.0;
  uint32_t b = 0;  // sampled, not yet emitted / fed
  bool prefilling = true, spec = false, thinking = false, length = false, looped = false;
  uint32_t nthink = 0, n = 0;
  uint32_t rounds = 0, accepted = 0, rows = 0, joint_rounds = 0;
  double verify_ms = 0.0;
  NgramTable ng;
  bool ng_ready = false;
  LoopGuard guard;
  bool constrained() const { return (q->flags & 64u) != 0u; }
  bool needs_exact() const { return (q->flags & (64u | 128u | 256u)) != 0u; }
};

static uint32_t slot_pos(const ernie55::Model& m, int s) { return s == m.cur_slot ? m.pos : m.slots_[size_t(s)].pos; }
static uint32_t slot_cap(const ernie55::Model& m, int s) { return s == m.cur_slot ? m.cap : m.slots_[size_t(s)].cap; }
static std::vector<uint32_t>& slot_hist(ernie55::Model& m, int s) {
  return s == m.cur_slot ? m.history : m.slots_[size_t(s)].history;
}

// emit a token to the client; true when the request is finished
static bool emit_tok(ernie55::Model& m, Active& a, uint32_t t) {
  if (dankattn::sched::is_stop_token(m.eos, *a.q, t)) return true;
  put(a.q->rid, t);
  a.n++;
  if (a.thinking) { if (t == a.q->think_end) a.thinking = false; else a.nthink++; }
  if (a.guard.push(t, cfg().loop_guard)) { a.looped = true; a.length = true; return true; }
  if (a.n >= a.q->max_new || slot_pos(m, a.slot) + 1 >= slot_cap(m, a.slot)) { a.length = true; return true; }
  return a.q->cancel.load();
}

// Thinking floor: while a thinking request has written fewer than E5_MIN_THINK thinking tokens (counting rows
// already accepted ahead of this one), its </think> logit is -inf. Applied to the logits in place, before sampling.
static void think_floor(const ernie55::Model& m, const Active& a, uint32_t row, uint32_t ahead) {
  if (!a.thinking || !cfg().min_think || !a.q->think_end || a.nthink + ahead >= cfg().min_think) return;
  float* lg = (float*)[m.logits_buf contents] + size_t(row) * m.vocab;
  lg[a.q->think_end] = -INFINITY;
}

// sample logits row `row` of m.logits_buf for position `pos` (no mask; logprobs/penalties handled inside)
static uint32_t sample_row(ernie55::Model& m, Active& a, uint32_t row, uint32_t pos, uint32_t ahead,
                           const std::vector<uint32_t>* allow, float* lp, std::vector<std::pair<uint32_t, float>>* tops) {
  think_floor(m, a, row, ahead);
  float lpv = 0.0f;
  std::vector<std::pair<uint32_t, float>> tv;
  const uint32_t t = dankattn::sched::sample_row_exact(*a.q, gpu_sampler(), m.C, m.logits_buf,
                                                      size_t(row) * m.vocab * 4u, m.vocab, allow, 0.0f, pos, lpv, tv);
  if (lp) *lp = lpv;
  if (tops) *tops = std::move(tv);
  return t;
}

static void finish_active(ernie55::Model& m, Active& a, std::vector<bool>& busy) {
  char sb[256] = "";
  int k = 0;
  if (a.rounds)
    k = snprintf(sb, sizeof sb, " spec %u rounds (%u joint), %u accepted, %.1f rows/round, verify %.1f ms/round",
                 a.rounds, a.joint_rounds, a.accepted, double(a.rows) / a.rounds, a.verify_ms / a.rounds);
  if (a.looped && k >= 0 && size_t(k) < sizeof sb) snprintf(sb + k, sizeof sb - size_t(k), " [loop guard]");
  dankattn::sched::finish_request(inbox_state(), *a.q, a.reused, a.n, a.rounds, a.accepted, a.length, a.pms, a.t0,
                                  "ernie55", "slot", a.slot, sb);
  if (a.slot >= 0) busy[size_t(a.slot)] = false;
  (void)m;
}

// last admission time per slot (LRU among side lanes)
static std::vector<uint64_t>& slot_used() { static std::vector<uint64_t> u; return u; }

// A continuation (>= 256 shared tokens) goes to the slot that holds it. A new conversation goes to slot 0 when
// slot 0 holds nothing worth keeping (< 4,096 tokens); otherwise to an empty side lane, then the least recently
// used side lane that fits, so slot 0's long conversation isn't evicted by short unrelated requests (titles,
// subagents, OpenBot); slot 0 last (its conversation is saved to the SSD prefix cache first).
static int pick_free_slot(const ernie55::Model& m, const Req& q, const std::vector<bool>& busy) {
  const uint32_t side_min = 256, keep_main = 4096;
  auto fits = [&](int i) { return q.ids.size() + 1 <= (i == m.cur_slot ? m.cap : m.slots_[size_t(i)].cap); };
  auto spos = [&](int i) { return i == m.cur_slot ? m.pos : m.slots_[size_t(i)].pos; };
  int best = -1;
  uint32_t bc = 0;
  for (int i = 0; i < int(m.slots_.size()); i++) {
    if (busy[size_t(i)] || !fits(i)) continue;
    const uint32_t c = m.common_with(i, q.ids);
    if (best < 0 || c > bc) { bc = c; best = i; }
  }
  if (best < 0) return -1;
  // a conversation saved to the SSD prefix cache comes back into slot 0 when the file covers more than memory
  if (!busy[0] && fits(0) && pcache().on) {
    uint32_t fk = 0;
    if (pcache().best(q.ids, &fk) >= 0 && fk >= PrefixCache::PC_MIN && fk > bc + PrefixCache::PC_GAIN) return 0;
  }
  if (bc >= side_min) return best;
  if (!busy[0] && fits(0) && spos(0) < keep_main) return 0;
  int side = -1;
  for (int i = 1; i < int(m.slots_.size()); i++) {
    if (busy[size_t(i)] || !fits(i)) continue;
    if (side < 0 || (spos(i) == 0) > (spos(side) == 0) ||
        ((spos(i) == 0) == (spos(side) == 0) && slot_used()[size_t(i)] < slot_used()[size_t(side)]))
      side = i;
  }
  if (side >= 0) return side;
  return !busy[0] && fits(0) ? 0 : -1;
}

static void drop_req(Inbox& in, std::deque<ReqP>::iterator& it, const std::string& why) {
  send_error((*it)->rid, why);
  in.live.erase((*it)->rid);
  in.mask_q.erase((*it)->rid);
  in.spec_mask_q.erase((*it)->rid);
  it = in.queue.erase(it);
}

static void admit_requests(ernie55::Model& m, std::vector<Active>& active, std::vector<bool>& busy) {
  auto& in = inbox_state();
  for (;;) {
    ReqP q;
    {
      std::lock_guard<std::mutex> g(in.mu);
      bool found = false;
      for (auto it = in.queue.begin(); it != in.queue.end();) {
        ReqP c = *it;
        if (c->cancel.load()) { in.live.erase(c->rid); in.mask_q.erase(c->rid); it = in.queue.erase(it); continue; }
        if (c->flags & 2u) { drop_req(in, it, "ernie55: fanout groups (flags & 2) are not supported"); continue; }
        if (c->flags & 32u) { drop_req(in, it, "ERNIE-5.5 text engine does not support vision inputs"); continue; }
        if (c->ids.empty()) { drop_req(in, it, "empty prompt"); continue; }
        if (const std::string why = dankattn::proto::bad_token_ids(*c, m.vocab); !why.empty()) { drop_req(in, it, why); continue; }
        const uint32_t cap0 = m.cur_slot == 0 ? m.cap : m.slots_[0].cap;
        if (c->ids.size() + 1 > cap0) {
          drop_req(in, it, "prompt of " + std::to_string(c->ids.size()) + " tokens exceeds the context capacity of " +
                               std::to_string(cap0));
          continue;
        }
        if (pick_free_slot(m, *c, busy) >= 0) { q = c; in.queue.erase(it); found = true; break; }
        ++it;
      }
      if (!found) return;
    }
    const int sl = pick_free_slot(m, *q, busy);
    if (sl < 0) { in.push_front(q); return; }
    m.use_slot(sl);
    {
      static uint64_t clock = 0;
      if (slot_used().size() < m.slots_.size()) slot_used().resize(m.slots_.size(), 0);
      slot_used()[size_t(sl)] = ++clock;
    }
    Active a;
    a.q = q;
    a.slot = sl;
    a.t0 = std::chrono::steady_clock::now();
    PrefixCache& pc = pcache();
    if (sl == 0 && pc.on) {
      const uint32_t c0 = m.resumable(q->ids);
      uint32_t keep = 0;
      std::string best_path;
      const int e = pc.best(q->ids, &keep, &best_path);
      const bool restore = e >= 0 && keep > c0 + PrefixCache::PC_GAIN;
      if (restore || m.pos > c0 + PrefixCache::PC_MIN) pc.save(m, restore ? best_path : "");
      if (restore) {
        uint32_t keep2 = 0;
        const int e2 = pc.best(q->ids, &keep2);
        if (e2 >= 0 && pc.load(m, e2, q->ids, q->rid, c0) == 0) m.reset();
      }
    }
    a.reused = m.resume(q->ids);
    a.rest.assign(q->ids.begin() + a.reused, q->ids.end());
    a.spec = (q->flags & 1u) && cfg().draft_k > 0 && (cfg().spec_constrained || !a.needs_exact());
    a.thinking = (q->flags & 4u) != 0u;
    busy[size_t(sl)] = true;
    active.push_back(std::move(a));
  }
}

// drafts for `a` (its slot is current or not; the n-gram index follows the slot history)
static void draft_for(ernie55::Model& m, Active& a, uint32_t max_k, std::vector<uint32_t>& out) {
  out.clear();
  if (!a.spec || max_k == 0) return;
  std::vector<uint32_t>& h = slot_hist(m, a.slot);
  if (!a.ng_ready) {
    a.ng.clear();
    if (h.size() >= 3) a.ng.index_range(h, 2, h.size());
    a.ng_ready = true;
  }
  // the anchor joins the history only when it is fed; draft from history + anchor
  h.push_back(a.b);
  a.ng.draft(h, max_k, out);
  h.pop_back();
}

// keep the n-gram index in step with tokens appended to the slot history since `from`
static void index_new(ernie55::Model& m, Active& a, size_t from) {
  if (!a.ng_ready) return;
  std::vector<uint32_t>& h = slot_hist(m, a.slot);
  if (h.size() >= 3) a.ng.index_range(h, std::max<size_t>(2, from > 0 ? from : 0), h.size());
}

// One exact round for one lane on its own (the slot is made current): feed anchor + drafts, sample each row at
// its position, accept while the sample equals the draft. Constrained requests get the anchor's mask (or a
// jump-forward span) first and speculative masks for the drafts (SPEC_PROBE / OPSM) while the GPU runs.
// The anchor has been emitted. Returns true when the request is finished.
static bool round_single(ernie55::Model& m, Inbox& in, Active& a) {
  m.use_slot(a.slot);
  const bool constrained = a.constrained();
  const bool want_lp = (a.q->flags & 128u) != 0u;
  const bool has_pen = (a.q->flags & 256u) != 0u;
  const uint32_t room = (m.pos + 2u < m.cap) ? (m.cap - m.pos - 2u) : 0u;
  std::vector<uint32_t> drafts;
  draft_for(m, a, std::min<uint32_t>({cfg().draft_k, ernie55::MAXM - 1u, room, a.q->max_new > a.n ? a.q->max_new - a.n : 0u}), drafts);

  std::vector<uint32_t> mask0;
  if (constrained) {
    bool is_ff = false;
    if (!in.pop_ctrl(a.q->rid, a.q->cancel, is_ff, mask0)) return true;
    if (is_ff) {
      // jump-forward: feed anchor + forced span in one step, then sample the next branching token
      std::vector<uint32_t> batch{a.b};
      bool stopped = false;
      for (uint32_t t : mask0) {
        batch.push_back(t);
        if (has_pen) a.q->seen_counts[t]++;
        if ((stopped = emit_tok(m, a, t))) break;
      }
      fflush(stdout);
      if (stopped) return true;
      const size_t from = m.history.size();
      double g = 0.0;
      double* gp = &g;
      size_t off = 0;
      while (off < batch.size()) {
        const size_t e = std::min(batch.size(), off + size_t(ernie55::PREFILL_M));
        std::vector<uint32_t> c(batch.begin() + long(off), batch.begin() + long(e));
        m.step(c, gp, true, true);
        off = e;
      }
      a.pms += g;
      index_new(m, a, from);
      auto emit_ff = [&](uint32_t t) { return emit_tok(m, a, t); };
      auto feed_ff = [&](const std::vector<uint32_t>& ft) -> size_t {
        const size_t fr = m.history.size();
        m.step(ft, nullptr, true, true);
        index_new(m, a, fr);
        return 0u;
      };
      think_floor(m, a, 0, 0);
      return !dankattn::sched::sample_or_jump_forward_gpu(in, *a.q, gpu_sampler(), m.C, m.logits_buf, 0u, m.vocab,
                                                          0.0f, m.pos, a.b, emit_ff, feed_ff);
    }
    if (!drafts.empty() && !mask0.empty() && std::find(mask0.begin(), mask0.end(), drafts[0]) == mask0.end()) drafts.clear();
  }

  std::vector<uint32_t> v{a.b};
  v.insert(v.end(), drafts.begin(), drafts.end());
  const uint32_t rows = uint32_t(v.size());
  const uint32_t p0 = m.pos;
  if (constrained && !drafts.empty()) dankattn::proto::send_spec_probe(a.q->rid, drafts);
  const size_t from = m.history.size();
  double g = 0.0;
  m.step(v, &g, true, false);
  std::vector<std::vector<uint32_t>> spec_masks;
  if (constrained && !drafts.empty() && !in.pop_spec_masks(a.q->rid, a.q->cancel, spec_masks)) {
    m.truncate(p0 + 1u);
    return true;
  }
  struct V { uint32_t tok; float lp; std::vector<std::pair<uint32_t, float>> tops; };
  std::vector<V> ver;
  ver.reserve(rows);
  for (uint32_t r = 0; r < rows; r++) {
    const std::vector<uint32_t>* allow = nullptr;
    if (constrained) allow = (r == 0u) ? &mask0 : &spec_masks[r - 1u];
    V x;
    x.tok = sample_row(m, a, r, p0 + 1u + r, r, allow, &x.lp, &x.tops);
    if (has_pen) a.q->seen_counts[x.tok]++;
    const bool cont = (r + 1u < rows) && x.tok == v[r + 1u] && (!constrained || r < spec_masks.size()) &&
                      !dankattn::sched::is_stop_token(m.eos, *a.q, x.tok) && (a.n + r + 1u < a.q->max_new) &&
                      !(a.thinking && a.q->budget && a.nthink + r + 1u >= a.q->budget) && (p0 + r + 2u < m.cap);
    ver.push_back(std::move(x));
    if (!cont) break;
  }
  const uint32_t acc = uint32_t(ver.size()) - 1u;
  m.truncate(p0 + 1u + acc);
  index_new(m, a, from);
  if (!drafts.empty()) {
    a.rounds++;
    a.accepted += acc;
    a.rows += rows;
    a.verify_ms += g;
  }
  bool stop = false;
  if (acc > 0 && constrained) dankattn::proto::send_spec_accept(a.q->rid, acc);
  for (uint32_t j = 0; j < acc && !stop; j++) {
    if (want_lp) dankattn::proto::send_logprob(a.q->rid, ver[j].tok, ver[j].lp, ver[j].tops);
    stop = emit_tok(m, a, ver[j].tok);
  }
  // the next anchor's logprob goes out now (it is emitted at the start of the next round), unless it is a stop
  // token, which is never emitted as content
  if (!stop && want_lp && !dankattn::sched::is_stop_token(m.eos, *a.q, ver[acc].tok))
    dankattn::proto::send_logprob(a.q->rid, ver[acc].tok, ver[acc].lp, ver[acc].tops);
  a.b = ver[acc].tok;
  fflush(stdout);
  return stop;
}

// One joint round over 2+ plain (unconstrained) lanes: each lane's anchor (emitted) plus drafts within an even
// share of MAXM rows, one step_lanes(), per-lane acceptance. Returns which lanes finished.
static void round_joint(ernie55::Model& m, std::vector<Active*>& lanes, std::vector<bool>& done) {
  const uint32_t nl = uint32_t(lanes.size());
  const uint32_t share = std::max<uint32_t>(1u, ernie55::MAXM / nl);
  std::vector<ernie55::Model::LaneBatch> batches(nl);
  std::vector<uint32_t> p0(nl), row0(nl);
  std::vector<size_t> hist_from(nl);
  uint32_t r = 0;
  for (uint32_t i = 0; i < nl; i++) {
    Active& a = *lanes[i];
    const uint32_t sp = slot_pos(m, a.slot), sc = slot_cap(m, a.slot);
    const uint32_t room = (sp + 2u < sc) ? (sc - sp - 2u) : 0u;
    std::vector<uint32_t> d;
    draft_for(m, a, std::min<uint32_t>({cfg().draft_k, share - 1u, room, a.q->max_new > a.n ? a.q->max_new - a.n : 0u}), d);
    batches[i].slot = a.slot;
    batches[i].toks.push_back(a.b);
    batches[i].toks.insert(batches[i].toks.end(), d.begin(), d.end());
    p0[i] = sp;
    row0[i] = r;
    hist_from[i] = slot_hist(m, a.slot).size();
    r += uint32_t(batches[i].toks.size());
  }
  double g = 0.0;
  m.step_lanes(batches, &g);
  for (uint32_t i = 0; i < nl; i++) {
    Active& a = *lanes[i];
    const auto& v = batches[i].toks;
    const uint32_t rows = uint32_t(v.size());
    std::vector<uint32_t> ver;
    for (uint32_t k = 0; k < rows; k++) {
      const uint32_t t = sample_row(m, a, row0[i] + k, p0[i] + 1u + k, k, nullptr, nullptr, nullptr);
      ver.push_back(t);
      const bool cont = (k + 1u < rows) && t == v[k + 1u] && !dankattn::sched::is_stop_token(m.eos, *a.q, t) &&
                        (a.n + k + 1u < a.q->max_new) &&
                        !(a.thinking && a.q->budget && a.nthink + k + 1u >= a.q->budget);
      if (!cont) break;
    }
    const uint32_t acc = uint32_t(ver.size()) - 1u;
    if (acc + 1u < rows) {
      m.use_slot(a.slot);
      m.truncate(p0[i] + 1u + acc);
    }
    index_new(m, a, hist_from[i]);
    if (rows > 1) { a.rounds++; a.accepted += acc; a.rows += rows; a.verify_ms += g; }
    a.joint_rounds++;
    bool stop = false;
    for (uint32_t j = 0; j < acc && !stop; j++) stop = emit_tok(m, a, ver[j]);
    a.b = ver[acc];
    if (stop) done[i] = true;
  }
  fflush(stdout);
}

static int run(ernie55::Model& m) {
  m.max_ckpts = cfg().ckpts;
  const uint32_t n_side = std::min<uint32_t>(ernie55::MAXM - 1u, cfg().side_lanes);
  if (n_side && cfg().side_cap) {
    const uint32_t sc = std::min(cfg().side_cap, m.slots_[0].cap);
    for (uint32_t i = 0; i < n_side; i++) m.add_slot(sc);
    fprintf(stderr, "ernie55: %u side lanes x %u tokens (+%.2f GB state), total GPU state %.2f GB\n", n_side, sc,
            n_side * m.slot_state_bytes(sc) / 1e9, m.C.allocated / 1e9);
    mtl::check_wired_limit(m.mapped_bytes + m.C.allocated, m.C.dev);
  }
  pcache().init(m);
  slot_used().assign(m.slots_.size(), 0);
  auto& in = inbox_state();
  in.start_reader();
  send_u32_pair(0u, dankattn::proto::READY);

  std::vector<Active> active;
  std::vector<bool> busy(m.slots_.size(), false);

  for (;;) {
    admit_requests(m, active, busy);
    if (active.empty()) {
      if (!in.wait_for_work()) break;
      continue;
    }
    @autoreleasepool {
      for (size_t i = 0; i < active.size();) {
        if (active[i].q->cancel.load()) {
          finish_active(m, active[i], busy);
          active.erase(active.begin() + long(i));
        } else i++;
      }
      if (active.empty()) continue;

      // 1) one prefill chunk for the first prefilling request (smaller while other lanes decode)
      uint32_t n_dec = 0;
      for (const auto& a : active) if (!a.prefilling) n_dec++;
      const uint32_t pf_chunk = dankattn::sched::adaptive_pf_chunk(ernie55::PREFILL_M, 256u, ernie55::MAXM + 1u, n_dec, 128u);
      for (auto& a : active) {
        if (!a.prefilling) continue;
        m.use_slot(a.slot);
        const size_t end = std::min(a.rest.size(), a.pref_off + pf_chunk);
        const bool last = end >= a.rest.size();
        std::vector<uint32_t> c(a.rest.begin() + long(a.pref_off), a.rest.begin() + long(end));
        double g = 0.0;
        m.step(c, &g, last, true);
        a.pms += g;
        a.pref_off = end;
        if (last) {
          a.prefilling = false;
          a.rest.clear();
          m.save_ckpt();
          auto emit_ff = [&](uint32_t t) { return emit_tok(m, a, t); };
          auto feed_ff = [&](const std::vector<uint32_t>& ft) -> size_t { m.step(ft, nullptr, true, true); return 0u; };
          think_floor(m, a, 0, 0);
          if (!dankattn::sched::sample_or_jump_forward_gpu(in, *a.q, gpu_sampler(), m.C, m.logits_buf, 0u, m.vocab,
                                                           0.0f, m.pos, a.b, emit_ff, feed_ff))
            a.q->cancel = true;
        }
        break;
      }

      std::vector<size_t> dec;
      for (size_t i = 0; i < active.size(); i++) if (!active[i].prefilling && !active[i].q->cancel.load()) dec.push_back(i);
      if (dec.empty()) continue;

      // 2) thinking budget: emit the forced close, feed it, sample the next token
      bool forced = false;
      for (size_t i : dec) {
        Active& a = active[i];
        if (a.thinking && a.q->budget && a.nthink >= a.q->budget && !a.q->force.empty()) {
          a.thinking = false;
          bool stop = false;
          for (uint32_t t : a.q->force) if ((stop = emit_tok(m, a, t))) break;
          fflush(stdout);
          if (stop) { a.q->cancel = true; forced = true; continue; }
          m.use_slot(a.slot);
          const size_t from = m.history.size();
          m.step(a.q->force, nullptr, true, true);
          index_new(m, a, from);
          a.b = sample_row(m, a, 0, m.pos, 0, nullptr, nullptr, nullptr);
          forced = true;
        }
      }
      if (forced) continue;

      // 3) emit every anchor; exact lanes run alone, plain lanes run one joint round (or alone if single)
      std::vector<bool> done(active.size(), false);
      std::vector<size_t> plain, exact;
      for (size_t i : dec) {
        Active& a = active[i];
        if (emit_tok(m, a, a.b)) done[i] = true;
        else if (a.needs_exact() || !cfg().joint) exact.push_back(i);
        else plain.push_back(i);
      }
      fflush(stdout);
      for (size_t i : exact) if (round_single(m, in, active[i])) done[i] = true;
      if (plain.size() == 1) {
        if (round_single(m, in, active[plain[0]])) done[plain[0]] = true;
      } else if (plain.size() > 1) {
        std::vector<Active*> lanes;
        for (size_t i : plain) lanes.push_back(&active[i]);
        std::vector<bool> ld(lanes.size(), false);
        round_joint(m, lanes, ld);
        for (size_t j = 0; j < plain.size(); j++) if (ld[j]) done[plain[j]] = true;
      }
      for (size_t i = active.size(); i-- > 0;) {
        if (done[i]) {
          // a finished conversation keeps a checkpoint where it ended, so the next turn resumes from it
          m.use_slot(active[i].slot);
          m.save_ckpt();
          finish_active(m, active[i], busy);
          active.erase(active.begin() + long(i));
        }
      }
    }
  }
  in.join();
  m.use_slot(0);
  pcache().save(m);  // a clean stop keeps the main conversation for the next start
  return 0;
}

}  // namespace serve
