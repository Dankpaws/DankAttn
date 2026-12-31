// DankAttn Hy4 serve: the DankAttn binary protocol (engine/serve.inc) with continuous multi-lane batching.
//   in,  request: 'OPUS', rid, n, ids[n], max_new, flags (1 = speculate, 4 = thinking budget, 16 = min_p), nstop, stops[nstop],
//                 f32 temperature (<= 0 greedy), f32 top_p, u32 top_k, u64 seed, then for flags & 4: budget,
//                 end-of-thinking token, nforce, force[nforce]; for flags & 16: f32 min_p.
//   in,  cancel:  'OPCX', rid
//   out: (rid, token) records; (rid, 0xFFFFFFFF) then u32 {reused, n_prompt, n_gen, rounds, accepted, length}
//        and f32 {prefill_ms_gpu, wall_ms}; (rid, 0xFFFFFFFE), u32 length, message; (0, 0xFFFFFFFD) when ready.
// temperature, min_p, top_k, and top_p are applied on GPU (both target sampling and DFly2 drafting).
// 1 active request uses full DFly2 + context-lookup speculation; 2+ active requests speculate jointly: each lane
// drafts, one step_lanes() verifies every lane's rows (HY4_JS=0: plain one-row lanes).
#include "../core/pcache.h"
#include "../core/scheduler.h"
#include "../core/serve_loop.h"
#include "exact.h"
#include "ssd_pcache.h"

namespace serve {

using dankattn::proto::END;
using dankattn::proto::ERR;
using dankattn::proto::READY;
using dankattn::proto::VisImg;
using dankattn::sched::Req;
using dankattn::sched::ReqP;

static dankattn::sched::Inbox& inbox_state() { static dankattn::sched::Inbox in; return in; }
static dankattn::GpuSampler& gpu_sampler() { static dankattn::GpuSampler gs; return gs; }

void put(uint32_t rid, uint32_t w) { dankattn::proto::put(rid, w, false); }
void error(uint32_t rid, const std::string& msg) {
  dankattn::proto::send_err(rid, msg);
  fprintf(stderr, "hy4: rid %u refused: %s\n", rid, msg.c_str());
}

// feed toks (prefill chunks or one verify / decode step); returns the next token and where the source
// row of the last fed token sits for the drafter. Checks cancel between chunks.
static uint32_t feed(hy4::Model& m, const std::vector<uint32_t>& toks, uint32_t& sx, uint32_t& ss, double* gpu,
                     const std::atomic<bool>* cancel = nullptr) {
  uint32_t b = 0;
  for (size_t i = 0; i < toks.size(); i += m.MR) {
    if (cancel && cancel->load()) return 0;
    const bool last = (i + m.MR >= toks.size());
    std::vector<uint32_t> c(toks.begin() + i, toks.begin() + std::min(toks.size(), i + m.MR));
    if (!last) m.next_hint.assign(toks.begin() + i + m.MR, toks.begin() + std::min(toks.size(), i + 2 * m.MR));
    double g = 0;
    auto res = m.step(c, gpu ? &g : nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr,
                      /*need_head=*/last, /*async_ok=*/(!last && !gpu));
    if (last) b = res.back();
    if (gpu) *gpu += g;
    sx = ss = c.size() > hy4::MAXM ? 0 : uint32_t(c.size()) - 1;
  }
  return b;
}

// SSD prefix cache for the main slot. Multiple sessions and subagents take turns on slot 0, and each
// switch re-prefilled the whole conversation (17-32 s at 20-36k tokens, minutes past 200k). Before a request
// drops more than PC_MIN tokens of slot 0's state, the state goes to a file (Model::save_prefix, ~8.5 KB a
// token); a request whose prompt continues a file's history restores it and prefills only the rest.
// HY4_PCACHE=<dir> (default <tree>/pcache, 0 = off), HY4_PCACHE_GB (LRU budget, default 40), HY4_PCACHE_FREE_GB
// (the disk keeps at least this much free, default 15: the Mac had 21 GiB free on 2026-11-19).
struct PrefixCache : dankattn::pcache::AsyncCache {
  static constexpr uint32_t PC_MIN = 4096, PC_GAIN = 1024;
  hy4::Model::PrefixLoad load_res;

  static void notify_inbox() {
    { std::lock_guard<std::mutex> g(inbox_state().mu); }
    inbox_state().notify_all();
  }

  void init(const hy4::Model& m, const std::string& def) {
    const std::string d = hy4::cfg().pcache_set ? hy4::cfg().pcache_dir : def;
    AsyncCache::init("hy4", ".hy4p", d, size_t(hy4::cfg().pcache_gb * 1e9),
                     size_t(hy4::cfg().pcache_free_gb * 1e9), PC_MIN, PC_GAIN,
                     [&](const std::string& p, Entry& en) {
                       return hy4::Model::prefix_tokens(p, m.fingerprint, en.toks, &en.bytes, &en.floor);
                     });
  }

  bool start_load(hy4::Model& m, const std::string& path, uint32_t rid, uint32_t c0, bool async) {
    load_res = hy4::Model::PrefixLoad{};
    return AsyncCache::start_load(
        path, rid, c0, async, notify_inbox,
        [this, &m](const std::string& p) { m.load_prefix_into(0, p, load_res); },
        [this, &m](double* ms) -> uint32_t {
          if (ms) *ms = load_res.ms;
          return m.apply_prefix_load(0, std::move(load_res));
        });
  }

  uint32_t finish_load(hy4::Model& m) {
    return AsyncCache::finish_load([this, &m](double* ms) -> uint32_t {
      if (ms) *ms = load_res.ms;
      return m.apply_prefix_load(0, std::move(load_res));
    });
  }

  bool save(hy4::Model& m, const std::string& protect = "", bool async = false) {
    if (!on) return false;
    auto snap = std::make_shared<hy4::Model::PrefixSnap>(m.snapshot_prefix(0));
    if (snap->pos < PC_MIN) return false;
    const size_t need = size_t(snap->pos) * 8600 + (size_t(140) << 20);
    return AsyncCache::start_save(
        snap->pos, snap->history, need, protect, async, notify_inbox,
        [&m, snap](const std::string& p, double* ms, size_t* bytes, uint32_t* floor) {
          return m.save_prefix_snap(*snap, p, ms, bytes, floor);
        });
  }
};

static PrefixCache& pcache() { static PrefixCache p; return p; }

// the lookup indexes outlive requests (one per slot, synced to the slot's history at each request)
static hy4spec::Spec& spec_state() { static hy4spec::Spec s; return s; }

struct Active {
  hy4spec::Prop proposal;
  ReqP q;
  int slot = -1;
  std::chrono::steady_clock::time_point t0;
  std::vector<uint32_t> rest;
  std::vector<float> vis_embeds;
  std::vector<int32_t> vis_idx;       // length == q->ids.size(), -1 for text
  std::vector<hy4::Pos3D> req_pos3d;  // length == q->ids.size() when multimodal
  bool vis_ready = false;
  size_t pref_off = 0;
  size_t branch_target = 0, last_peers = 1;
  uint32_t reused = 0;
  double pms = 0.0;
  uint32_t b = 0, sx = 0, ss = 0;
  bool prefilling = true, spec = false, thinking = false, length = false, looped = false;
  bool lk_synced = false;
  uint32_t nthink = 0, n = 0;
  hy4spec::Stats st;
  dankattn::sched::LoopGuard guard;
  dankattn::BurstEdit burst;
  // Masks, penalties, logprobs and forced tokens stay on the scalar path.
  // Switch early when the next round could reach a forced thinking close.
  bool needs_exact() const {
    if (q->exact_lane()) return true;
    if (!hy4::cfg().batch_sample) return thinking || q->temp > 0;
    return thinking && !q->force.empty() && uint64_t(nthink) + hy4::MAXM >= q->budget;
  }
  bool is_stop(const hy4::Model& m, uint32_t t) const {
    return dankattn::sched::is_stop_token(m.eos, *q, t);
  }
};

// Image padding IDs alone say nothing about the pixels. Identical
// patch bytes in different grids also have different rotary positions.
struct ImageStamp {
  uint32_t offset, t, h, w;
  uint64_t hash;
};
static std::vector<std::vector<ImageStamp>>& slot_imgs() {
  static std::vector<std::vector<ImageStamp>> s;
  return s;
}

static uint32_t image_limit(int slot, const Req& q) {
  uint32_t limit = uint32_t(q.ids.size());
  if (slot >= int(slot_imgs().size())) return q.imgs.empty() ? limit : std::min(limit,q.imgs.front().tok_off);
  const auto& old = slot_imgs()[slot];
  size_t k = 0;
  while (k < old.size() && k < q.imgs.size()) {
    const auto& a = old[k];
    const auto& b = q.imgs[k];
    if (a.offset != b.tok_off || a.hash != b.hash || a.t != b.T || a.h != b.h || a.w != b.w) break;
    ++k;
  }
  if (k < old.size()) limit = std::min(limit,old[k].offset);
  if (k < q.imgs.size()) limit = std::min(limit,q.imgs[k].tok_off);
  return limit;
}

static bool emit_tok(hy4::Model& m, Active& a, uint32_t t, bool announced = false) {
  if (!announced && a.q->cancel.load()) return true;
  if (t >= m.vocab) { a.q->failure = "sampling failed: no valid token in logits"; return true; }
  put(a.q->rid, t);
  a.n++;
  a.q->account_thinking(t, a.thinking, a.nthink);
  if (a.is_stop(m, t)) return true;
  if (a.guard.push(t, hy4::cfg().loop_guard)) { a.looped = true; a.length = true; return true; }
  const uint32_t spos = (a.slot == m.cur_slot) ? m.pos : m.slots_[a.slot].pos;
  const uint32_t scap = (a.slot == m.cur_slot) ? m.cap : m.slots_[a.slot].cap;
  if (a.n >= a.q->max_new || spos + 1 >= scap) { a.length = true; return true; }
  return a.q->cancel.load();
}

// If a stop, cancellation or loop guard cuts an accepted prefix, keep
// only the positions that reached this request's output stream.
static bool emit_accepted(hy4::Model& m, Active& a, const std::vector<uint32_t>& out) {
  const uint32_t start = a.n;
  for (size_t i = 1; i < out.size(); ++i) {
    if (!emit_tok(m, a, out[i])) continue;
    const uint32_t extra = uint32_t(out.size() - 1) - (a.n - start);
    // Scalar serving ends on an emitted, unconsumed anchor. If a
    // terminal token happened to match a draft, unfeed it as well.
    // Otherwise next turn's prefill may start one row later and use
    // different arithmetic. A cancellation can return before emission.
    const uint32_t unfeed = extra + uint32_t(hy4::cfg().final_anchor && a.n - start == i);
    if (unfeed) {
      m.use_slot(a.slot);
      m.truncate(m.pos - unfeed);
      a.st.accepted -= extra;
    }
    return true;
  }
  return false;
}

// Opt-in paging diagnostics. The counters are cumulative for the whole
// process. Serial trials separate prefill, retry and follow-up traffic.
static void pager_progress(const hy4::Model& m, const Active& a, bool done) {
  static const bool profile = hy4::env_b("HY4_PAGER_STATS",false);
  if (!profile || !m.kv_pager || a.slot < 0) return;
  const auto st = m.kv_pager_pool.stats();
  const uint32_t pos = a.slot == m.cur_slot ? m.pos : m.slots_[a.slot].pos;
  const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now()-a.t0).count();
  fprintf(stderr, "hy4: pager progress [%u,%u,%.6f,%.3f,%llu,%llu,%.3f,%.3f,%.3f,%llu,%llu,%llu,%llu,%u,%llu,%llu,%llu,%llu]\n",
          pos,unsigned(done),elapsed,a.pms,(unsigned long long)m.pg_resident,(unsigned long long)m.pg_resolves,
          m.pg_wait_ms,m.pg_resolve_ms,m.pg_ahead_ms,(unsigned long long)st.hits,(unsigned long long)st.misses,
          (unsigned long long)st.staged,(unsigned long long)st.overflow,st.overflow_peak,(unsigned long long)st.evictions,
          (unsigned long long)st.pread_ops,(unsigned long long)st.pread_bytes,(unsigned long long)st.pwrite_bytes);
}

#include "prompt_row.inc"
#include "ssd_pcache.inc"

// Once an answer is on the wire, re-evaluate its consumed text with
// prefill arithmetic. The next turn can reuse matching text without
// inheriting different decode reductions. Keep the original prompt
// checkpoint and logits for a retry. Never enqueue another worker.
static int idle_answer = -1;

static void prepare_answer(hy4::Model& m, dankattn::sched::Inbox& in) {
  const int slot = std::exchange(idle_answer, -1);
  if (slot < 0) return;
  auto& row = prompt_row(slot);
  const uint32_t n = row.n;
  const uint32_t end = m.cur_slot == slot ? m.pos : m.slots_[slot].pos;
  if (m.MR < 32 || !n || hy4::scalar_tail(n) || end < n + 64 || end > 65536 ||
      (m.kv_pager && (end >> m.pg_shift) + 2 >= m.pg_pool)) return;
  // Let an immediate follow-up, cancellation or shutdown win. Each
  // remaining chunk is a yield point, even when generating a long file.
  {
    std::unique_lock<std::mutex> lk(in.mu);
    if (in.cv.wait_for(lk, std::chrono::milliseconds(std::min(500u, hy4::cfg().idle_grace)),
                       [&]{ return in.closed || !in.queue.empty(); })) return;
  }
  m.use_slot(slot);
  if (m.mrope_delta || m.history.size() < end ||
      (!m.can_truncate(n) && std::none_of(m.ckpts.begin(), m.ckpts.end(),
          [n](const auto& cp){ return cp.pos == n; }))) return;
  const uint32_t cap = std::min(n + 1024u, end);
  std::vector<uint32_t> text(m.history.begin(), m.history.begin() + cap);
  if (m.resume(text, cap - n) != n) mtl::die("idle answer lost its prompt checkpoint");
  m.slots_[slot].has_df_src = false;
  const uint32_t chunk = std::clamp(hy4::cfg().idle_pf, 32u, std::min(256u, m.MR));
  while (m.pos + hy4::MAXM < cap) {
    {
      std::lock_guard<std::mutex> lk(in.mu);
      if (in.closed || !in.queue.empty()) break;
    }
    const uint32_t stop = std::min(m.pos + chunk, cap);
    std::vector<uint32_t> part(text.begin()+m.pos, text.begin()+stop);
    m.step(part, nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, false, false);
    row.ready = m.pos;
  }
}

static void finish_active(hy4::Model& m, Active& a, std::vector<bool>& slot_busy) {
  pager_progress(m,a,true);
  if (a.burst.burst_chunks > 0)
    dankattn::proto::send_burst_stats(a.q->rid, a.burst.burst_tokens, a.burst.burst_chunks, a.burst.burst_rollbacks);
  const auto& st = a.st;
  char sb[288] = "";
  if (a.spec && st.rounds)
    snprintf(sb, sizeof sb, " spec %u rounds, %u accepted, %.1f rows/round, draft %.1f / verify %.1f ms/round, %u lookup-only, lookup %u/%u%s",
             st.rounds, st.accepted, double(st.rows) / st.rounds, st.draft_ms / st.rounds, st.verify_ms / st.rounds, st.lk_only,
             st.lk_accepted, st.lk_tested, a.looped ? " [loop-guard]" : "");
  else if (a.looped)
    snprintf(sb, sizeof sb, " [loop-guard]");
  dankattn::sched::finish_request(inbox_state(), *a.q, a.reused, a.n, st.rounds, st.accepted, a.length, a.pms, a.t0,
                                  "hy4", "slot", a.slot, sb);
  if (a.slot >= 0) slot_busy[a.slot] = false;
  if (hy4::cfg().idle_pf && m.paged_kv && m.mtl4.enabled && hy4::cfg().kv_fork &&
      a.n >= 64 && !a.nthink && !a.looped && !a.q->cancel && !a.prefilling &&
      a.q->imgs.empty() && prefill_suffix(*a.q)) idle_answer = a.slot;
}

static void apply_sampling(hy4::Model& m, const Req& q) {
  m.temp = q.temp > 0 ? q.temp : 0.0f;
  m.top_p = (q.top_p > 0.0f && q.top_p <= 1.0f) ? q.top_p : 1.0f;
  m.top_k = q.top_k;
  m.min_p = q.min_p >= 0.0f ? q.min_p : m.default_min_p;
  m.seed = q.seed;
}

#include "pool_admission.inc"
#include "retained_prompt.inc"

// A scheduler may see several branches before the first one has finished
// its prefill. Cache the common text while the sliding states are live.
// One aligned checkpoint, chosen by shared token count, avoids evicting
// all the useful history when a batch has many different lengths.
static size_t plan_branch(const hy4::Model& m, Active& a, const std::vector<Active>& active,
                          size_t offset, size_t end) {
  const auto& c = hy4::cfg();
  if (!c.pf_branch || !c.branch_ckpt || !c.kv_checkpoint || !m.paged_kv || !m.mtl4.enabled ||
      m.max_ckpts < 2 || !a.q->imgs.empty() || !prefill_suffix(*a.q) || end <= offset) return end;
  const auto& src = a.q->ids;
  if ((c.pf_branch & 1) && c.kv_fork && c.fork_prefix && (c.slot_cache & 2) &&
      !a.branch_target && a.last_peers != active.size()) {
    a.last_peers = active.size();
    std::vector<size_t> prefixes;
    for (const auto& peer : active) {
      if (&peer == &a || !peer.prefilling || peer.pref_off || peer.q->cancel ||
          !peer.q->imgs.empty()) continue;
      const auto& dst = peer.q->ids;
      auto front = std::mismatch(src.begin(), src.end(), dst.begin(), dst.end());
      size_t n = std::min(size_t(front.first-src.begin()), dst.size()-replay_count(m, *peer.q));
      n = std::min(n,src.size()-hy4::scalar_tail(src.size())) & ~size_t(127);
      if (n <= offset || n < 512 || n < peer.reused+256 || n+512 >= src.size()) continue;
      prefixes.push_back(n);
    }
    std::sort(prefixes.begin(), prefixes.end());
    size_t best = 0;
    for (size_t i = 0; i < prefixes.size(); ++i) {
      const auto score = prefixes[i] * (prefixes.size()-i);
      if (score >= best) { best = score; a.branch_target = prefixes[i]; }
    }
  }
  if (a.branch_target > offset && a.branch_target < end) return a.branch_target;
  // The prompt itself can end in a scalar decode tail. Its predecessor
  // is the furthest canonical prefix an extended conversation can adopt.
  if (!a.branch_target && (c.pf_branch & 2) && end < src.size() && end >= 512 &&
      src.size()-end == hy4::scalar_tail(src.size())) a.branch_target = end;
  return end;
}

// Share immutable text blocks only. Each borrower gets private sliding
// and indexer rings and a private copy of any unfinished block.
static void fork_text_prefix(hy4::Model& m, Active& dst, const std::vector<Active>& active) {
  const bool idle_fork = (hy4::cfg().slot_cache & 2) && can_cache_prompt(*dst.q) && m.paged_kv;
  const bool rows = idle_fork && (hy4::cfg().slot_cache & 4);
  if (hy4::cfg().fresh_prompts || !hy4::cfg().fork_prefix || !m.mtl4.enabled ||
      (m.paged_kv ? (!hy4::cfg().kv_fork || pcache().on) : m.has_dfly) ||
      dst.pref_off || !dst.q->imgs.empty() || dst.q->ids.size() < (rows ? 32 : 513) ||
      dst.reused == dst.q->ids.size() ||
      (!idle_fork && active.size() < 2)) return;
  const PromptRow* scores = nullptr;
  const hy4::Model::Slot* donor = nullptr;
  const hy4::Model::Ckpt* snapshot = nullptr;
  uint32_t n = dst.reused;
  const size_t limit = dst.q->ids.size() - replay_count(m, *dst.q);
  for (int i = 0; i < int(m.slots_.size()); ++i) {
    if (i == dst.slot) continue;
    auto owner = std::find_if(active.begin(), active.end(), [i](const auto& a) { return a.slot == i; });
    if (owner == active.end() && !idle_fork) continue;
    if (owner != active.end() && (owner->prefilling || !owner->q->imgs.empty())) continue;
    if (i < int(slot_imgs().size()) && !slot_imgs()[i].empty()) continue;
    const auto& s = m.slots_[i];
    const size_t text = owner == active.end() ? size_t(prompt_row(i).n) : owner->q->ids.size();
    if (s.mrope_delta != 0 || m.MR + m.window > hy4::RING) continue;
    // The same input can be in flight with another seed or grammar.
    // Only reuse its pre-sampling distribution and corresponding rings.
    const size_t goal = dst.q->ids.size();
    if (rows && prompt_row(i).n == goal && text == goal && s.pos >= goal && s.history.size() >= goal &&
        std::equal(dst.q->ids.begin(), dst.q->ids.end(), s.history.begin())) {
      const hy4::Model::Ckpt* cp = nullptr;
      if (goal < s.ring_floor || s.pos-goal > hy4::RING - m.window - m.MR) {
        for (const auto& ck : s.ckpts) if (ck.pos == goal) { cp = &ck; break; }
        if (!cp) continue;
      }
      scores = &prompt_row(i);
      snapshot = cp;
      n = uint32_t(goal);
      donor = &s;
      break;
    }
    const auto lim = std::min({limit, text, s.history.size(), size_t(s.pos)});
    if (lim < size_t(n) + 256) continue;
    uint32_t c = 0;
    while (c < lim && s.history[c] == dst.q->ids[c]) ++c;
    if (rows && (hy4::cfg().slot_cache & 8) && prefill_suffix(*dst.q))
      c = clean_prefix(prompt_row(i),c);
    else c -= c % 128;
    if (c < 512 || c < n + 256) continue;
    const hy4::Model::Ckpt* saved = nullptr;
    if (c < s.ring_floor || s.pos - c > hy4::RING - m.window - m.MR) {
      if (!idle_fork) continue;
      for (auto it = s.ckpts.rbegin(); it != s.ckpts.rend(); ++it) {
        if (it->pos <= c && it->pos % 128 == 0) { saved = &*it; break; }
      }
      if (!saved || saved->pos < 512 || saved->pos < n + 256) continue;
      c = saved->pos;
    }
    donor = &s; n = c; snapshot = saved;
  }
  if (!donor) return;
  // use_slot() drained the previous slot's async prefill. The live Metal 4
  // buffers are shared CPU/GPU storage. No private GPU copies are needed.
  m.reset();
  const auto& s = *donor;
  if (m.paged_kv) m.share_kv_prefix(s, n);
  if (snapshot) m.restore_shared_ring(*snapshot);
  auto copy_ring = [n](id<MTLBuffer> to, id<MTLBuffer> from, uint32_t capacity,
                        size_t stride, uint32_t count) {
    uint32_t start = (n - count) % capacity;
    const uint32_t first = std::min(count, capacity - start);
    auto src = static_cast<const uint8_t*>(from.contents);
    auto dst = static_cast<uint8_t*>(to.contents);
    memcpy(dst + start*stride, src + start*stride, first*stride);
    if (first < count) memcpy(dst, src, (count-first)*stride);
  };
  if (!snapshot) for (size_t i = 0; i < m.L.size(); ++i) {
    auto& l = m.L[i];
    if (l.sparse) {
      if (!m.paged_kv) {
        memcpy(l.lat.contents, s.lat[i].contents, n * m.lat_row(l));
        memcpy(l.bk.contents, s.bk[i].contents, size_t(n / 4) * 256);
      }
      copy_ring(l.tokring, s.tokring[i], m.tok_rows, 512, 4);
    } else copy_ring(l.lat, s.lat[i], m.swa_rows, 1152, std::min(n, m.window));
  }
  m.history.assign(s.history.begin(), s.history.begin() + n);
  m.pos = m.ring_floor = n;
  if (scores) {
    auto& here = prompt_row(dst.slot);
    const auto use = here.last_use;
    here = *scores;
    here.ready = 0;
    here.last_use = use;
  }
  dst.reused = n;
  dst.rest.assign(dst.q->ids.begin() + n, dst.q->ids.end());
  fprintf(stderr, "hy4: slot %d copied %u shared prompt tokens\n", dst.slot, n);
}

static int pick_free_slot(hy4::Model& m, const Req& q, const std::vector<bool>& busy) {
  if (hy4::cfg().slot_cache && can_cache_prompt(q))
    return choose_text_slot(m, q, busy);
  const uint32_t side_min = 256;
  int best = -1;
  uint32_t bc = 0;
  for (int i = 0; i < int(m.slots_.size()); i++) {
    if (busy[i] || q.ids.size() + 1 > m.slots_[i].cap) continue;
    const uint32_t c = m.common_with(i, q.ids);
    if (best < 0 || c > bc) { bc = c; best = i; }
  }
  if (best < 0) return -1;
  if (bc >= side_min) return best;
  // Low prefix overlap: prefer a free side lane that fits so slot 0's big conversation isn't evicted
  int side_best = -1;
  uint32_t side_bc = 0;
  for (int i = 1; i < int(m.slots_.size()); i++) {
    if (busy[i] || q.ids.size() + 1 > m.slots_[i].cap) continue;
    const uint32_t c = m.common_with(i, q.ids);
    if (side_best < 0 || c > side_bc) { side_bc = c; side_best = i; }
  }
  if (side_best >= 0) return side_best;
  return !busy[0] && q.ids.size() + 1 <= m.slots_[0].cap ? 0 : -1;
}


static void admit_requests(hy4::Model& m, std::vector<Active>& active, std::vector<bool>& slot_busy,
                           size_t max_active) {
  auto& in = inbox_state();
  for (;;) {
    ReqP q;
    {
      std::lock_guard<std::mutex> g(in.mu);
      if (in.queue.empty() || active.size() >= max_active) return;
      // Validate front request or find first request that fits a free slot
      bool found = false;
      for (auto it = in.queue.begin(); it != in.queue.end();) {
        ReqP cand = *it;
        if (cand->cancel.load()) {
          dankattn::proto::send_result(*cand, 0, 0, 0, 0, false, 0, 0);
          in.forget_locked(cand->rid);
          it = in.queue.erase(it);
          continue;
        }
        if ((cand->flags & 2u) != 0u && cand->grp1 > max_active) {
          error(cand->rid, "hy4: group size " + std::to_string(cand->grp1) + " exceeds " +
                           std::to_string(max_active) + " lanes");
          in.live.erase(cand->rid);
          in.mask_q.erase(cand->rid);
          it = in.queue.erase(it);
          continue;
        }
        if ((cand->flags & 32) && !cand->imgs.empty() && !m.has_vision) {
          error(cand->rid, "hy4: pack has no vision tower");
          in.live.erase(cand->rid);
          in.mask_q.erase(cand->rid);
          it = in.queue.erase(it);
          continue;
        }
        if (cand->ids.empty()) {
          error(cand->rid, "empty prompt");
          in.live.erase(cand->rid);
          in.mask_q.erase(cand->rid);
          it = in.queue.erase(it);
          continue;
        }
        if (const std::string why = dankattn::proto::bad_token_ids(*cand, m.vocab); !why.empty()) {
          error(cand->rid, why);
          in.live.erase(cand->rid);
          in.mask_q.erase(cand->rid);
          it = in.queue.erase(it);
          continue;
        }
        if (std::any_of(cand->prediction.begin(), cand->prediction.end(), [&](uint32_t t) {
              return t != dankattn::FlatNgramIndex::SENTINEL && t >= m.vocab;
            })) {
          error(cand->rid, "prediction token outside vocabulary");
          in.live.erase(cand->rid);
          in.mask_q.erase(cand->rid);
          it = in.queue.erase(it);
          continue;
        }
        if (cand->ids.size() + 1 > m.slots_[0].cap) {
          error(cand->rid, "prompt of " + std::to_string(cand->ids.size()) + " tokens exceeds the context capacity of " +
                               std::to_string(m.slots_[0].cap));
          in.live.erase(cand->rid);
          in.mask_q.erase(cand->rid);
          it = in.queue.erase(it);
          continue;
        }
        if (hy4::cfg().kv_admit && reserved(m, active, *cand) > m.kv_pool_cap / 128u) {
          ++it;
          continue;
        }
        if (pick_free_slot(m, *cand, slot_busy) >= 0) {
          q = cand;
          in.queue.erase(it);
          found = true;
          break;
        }
        ++it;
      }
      if (!found) return;
    }
    const int sl = pick_free_slot(m, *q, slot_busy);
    if (sl < 0) {
      in.push_front(q);
      return;
    }
    const size_t spare = hy4::cfg().kv_admit ? retire_idle_blocks(m, active, slot_busy, sl, *q) : 0;
    PrefixCache& pc = pcache();
    if (sl == 0 && pc.on) {
      m.use_slot(0);
      const uint32_t c0 = m.resumable(q->ids);
      uint32_t keep = 0;
      std::string best_path;
      const int e = pc.best(q->ids, &keep, &best_path);
      const bool restore = e >= 0 && keep > c0 + PrefixCache::PC_GAIN;
      if (restore || m.pos > c0 + PrefixCache::PC_MIN) {
        // When other lanes are active, save slot 0 asynchronously so side lanes never stall;
        // slot_busy[0] stays true until the writer finishes, and q waits at the front of inbox.
        const bool use_async = !active.empty();
        if (pc.save(m, restore ? best_path : "", use_async)) {
          slot_busy[0] = true;
          in.push_front(q);
          return;
        }
      }
      if (restore) {
        std::string load_path;
        const int ei = pc.best(q->ids, &keep, &load_path);
        if (ei >= 0) {
          const bool use_async = !active.empty();
          if (pc.start_load(m, load_path, q->rid, c0, use_async)) {
            slot_busy[0] = true;
            in.push_front(q);
            return;
          }
        }
      }
    }
    m.use_slot(sl);
    if (hy4::cfg().retain_prompts) retain_text(m, sl, *q, spare);
    m.slots_[sl].has_df_src = false;
    if (slot_imgs().size() < m.slots_.size()) slot_imgs().resize(m.slots_.size());
    Active a;
    a.q = q;
    q->input_row_rng = true;
    a.slot = sl;
    a.t0 = std::chrono::steady_clock::now();
    if (!q->prediction.empty()) a.burst.set_prediction(q->prediction, (q->flags & 1024u) == 0u);
    restore_ssd_prompt(m,*q,sl);
    const uint32_t img_reuse_cap = image_limit(sl,*q);
    auto& cache = prompt_row(sl);
    static uint64_t use_tick = 0;
    cache.last_use = ++use_tick;
    const bool cacheable = can_cache_prompt(*q) && (cache_vision() || slot_imgs()[sl].empty());
    const bool retry = cacheable && cache.n && cache.n == q->ids.size() && img_reuse_cap == cache.n &&
                       m.history.size() >= cache.n &&
                       std::equal(q->ids.begin(), q->ids.end(), m.history.begin());
    // When the last request diverged by only a few tokens, keep the
    // original prefill arithmetic for its suffix. Tiny native decodes
    // accumulate attention and projection sums in a different order.
    const uint32_t replay = replay_count(m, *q);
    const uint32_t size = uint32_t(q->ids.size());
    const uint32_t allow = cacheable ? clean_prefix(cache, std::min(img_reuse_cap,size - std::min(size,replay))) : 0u;
    // Replaying one image-prompt token as decode changes its logprobs.
    // In canonical mode, start over if we cannot restore a prefill row.
    const bool fresh_image = !q->imgs.empty() && !cache_vision() &&
                             (hy4::cfg().canonical || hy4::cfg().vision_dfly);
    if (hy4::cfg().fresh_prompts || fresh_image) m.reset();
    else if (hy4::cfg().canonical && can_cache_prompt(*q)) {
      a.reused = m.resume(q->ids, retry ? 0u : size - allow);
      if (retry && a.reused != size && a.reused > allow)
        a.reused = m.resume(q->ids, size - allow);
    } else a.reused = m.resume(q->ids, retry ? 0u : replay);
    cache.ready = 0;
    if (!retry || a.reused != cache.n) cache.n = 0;
    if (a.reused > img_reuse_cap) {
      if (m.can_truncate(img_reuse_cap)) {
        m.truncate(img_reuse_cap);
        a.reused = img_reuse_cap;
      } else {
        m.reset();
        a.reused = 0;
      }
    }
    slot_imgs()[sl].clear();
    for (const auto& im : q->imgs) slot_imgs()[sl].push_back({im.tok_off, im.T, im.h, im.w, im.hash});
    a.rest.assign(q->ids.begin() + a.reused, q->ids.end());
    const bool spec_constrained = hy4::cfg().spec_constrained;
    a.spec = (q->flags & 1) && (m.has_dfly || spec_state().standalone(m)) && (spec_constrained || !(q->flags & (64u | 128u | 256u)));
    // Match Model::step even for a cache hit with no embeddings to upload.
    if (m.df21 && a.spec)
      a.spec = hy4::cfg().allow_dfly21(!q->imgs.empty(), m.mtl4.enabled, m.vis_idx_b != nil);
    a.thinking = q->start_thinking();
    slot_busy[sl] = true;
    active.push_back(std::move(a));
  }
}

// Bit-exact step for a request with constrained decoding (OPMK/OPFF), logprobs, or penalties (flags & (64|128|256)):
// uses DFly2 + context-lookup speculation with resumable SPEC_PROBE/OPSM when a.spec is on, else 1-row.
// Caller has already emitted anchor a.b (and flushed stdout). Returns true if the request finished.
static bool step_constrained_lane(hy4::Model& m, dankattn::sched::Inbox& in, Active& a,
                                  uint32_t first_row = UINT32_MAX, double elapsed = 0) {
  // Unmasked requests can verify together and still sample sequentially,
  // including penalties, top logprobs and per-token thinking limits.
  const bool joint = first_row != UINT32_MAX;
  const uint32_t base_row = joint ? first_row : 0;
  m.use_slot(a.slot);
  apply_sampling(m, *a.q);
  hy4spec::Spec& sp = spec_state();
  const uint32_t tok_in = a.b;
  const uint32_t room = (m.pos + 2u < m.cap) ? (m.cap - m.pos - 2u) : 0u;
  const uint32_t cmax = std::min(sp.emax, room);
  auto emit_ff = [&](uint32_t t) { return emit_tok(m, a, t); };
  bool fed = false;
  auto feed_ff = [&](const std::vector<uint32_t>& ftoks) -> size_t {
    a.b = feed(m, ftoks, a.sx, a.ss, nullptr, &a.q->cancel);
    fed = true;
    return size_t(a.sx) * size_t(m.lm_head.N) * 4u;
  };

  // A parked row already has its DFly source in the slot. Refresh it
  // only when this turn actually wrote a new source into shared scratch.
  const bool resume_row = a.q->control.wait == dankattn::sched::Wait::Row;
  if (!joint && (resume_row || a.q->forced_token() != UINT32_MAX || !a.spec ||
                 (m.has_dfly && !m.slots_[a.slot].has_df_src) ||
                 cmax == 0u || m.pos + sp.max_rows(m) + 1u >= m.cap)) {
    if (!resume_row) {
      a.sx = 0;
      a.b = m.step({tok_in}).back();
    }
    bool stop = !dankattn::sched::sample_or_jump_forward_gpu(
        in, *a.q, gpu_sampler(), m.C, m.logits, 0u, m.vocab, m.default_min_p, m.pos, a.b,
        emit_ff, feed_ff, m.cap, a.length, &m.mtl4);
    if (!stop && (!resume_row || fed)) m.save_dfly_src(a.slot, a.sx);
    return stop;
  }

  // 1) Draft from anchor (overlaps with frontend computing OPFF/OPMK_0 for tok_in)
  if (!joint && !a.lk_synced) { sp.begin(m); a.lk_synced = true; }
  sp.st = a.st;
  auto& pr = a.proposal;
  if (!joint && !a.q->control.parked()) {
    pr = sp.propose(m, tok_in, ~0u, ~0u, m.has_dfly, std::min(cmax, a.q->max_new - a.n), true,
                    [&](uint32_t t) { return a.is_stop(m, t); }, a.burst.has_prediction() ? &a.burst : nullptr);
    a.st = sp.st;
  }
  auto& drafts = pr.c;
  if (joint && ((a.q->flags & 64u) || m.pos != pr.p0 + drafts.size() + 1))
    mtl::die("joint sampler received an invalid row span");

  const dankattn::GpuSampler::Out* sampled = nullptr;
  const uint32_t verify_start = joint ? pr.p0 : m.pos;
  const auto res = dankattn::serve_loop::run_exact_spec_round(
      in, *a.q, m.vocab, a.b, joint ? pr.p0 : m.pos, m.cap, a.n, a.thinking, a.nthink, drafts,
      [&](uint32_t t) { return emit_tok(m, a, t, true); },
      [&](uint32_t t) { return a.is_stop(m, t); },
      [&](const std::vector<uint32_t>& batch) -> bool {
        const size_t off = feed_ff(batch);
        if (a.q->cancel.load()) return true;
        if (!dankattn::sched::sample_or_jump_forward_gpu(
                in, *a.q, gpu_sampler(), m.C, m.logits, off,
                m.vocab, m.default_min_p, m.pos, a.b, emit_ff, feed_ff, m.cap, a.length, &m.mtl4)) {
          return true;
        }
        m.save_dfly_src(a.slot, a.sx);
        a.st = sp.st;
        return false;
      },
      [&](const std::vector<uint32_t>& v, double* gms, const auto& mask, const auto& next) {
        if (joint) *gms = elapsed;
        else m.step(v, gms);
        const auto& q = *a.q;
        const bool constrained = q.flags & 64u;
        const bool lp = q.flags & 128u;
        const size_t n = constrained ? std::min(v.size(), next.size() + 1) : v.size();
        if (!(hy4::cfg().exact_rows & (constrained ? 1u : 2u)) || !hy4::cfg().batch_sample ||
            !q.input_row_rng || (q.flags & 256u) || q.cancel || n < 2 || n > hy4::ExactBatch::limit ||
            m.lm_head.N != m.vocab) return;
        const float min_p = q.min_p >= 0 ? q.min_p : m.default_min_p;
        dankattn::GpuSampler::Args args{
            m.vocab, 0, lp, lp ? std::min(q.top_logprobs, 20u) : 0u, q.temp > 0 ? q.temp : 0.0f,
            q.top_p > 0 && q.top_p <= 1 ? q.top_p : 1.0f, q.top_k, min_p > 0 ? min_p : 0.0f,
            uint32_t(q.seed), uint32_t(q.seed >> 32), verify_start, UINT32_MAX};
        static hy4::ExactBatch exact;
        sampled = exact.run(m.C, &m.mtl4, m.logits, size_t(base_row) * m.vocab * 4,
                            uint32_t(n), args, constrained ? &mask : nullptr, next, &q.packed_mask);
      },
      [&](uint32_t p0, uint32_t) { m.truncate(p0 + 1u); },
      [&](uint32_t r, uint32_t pos, const std::vector<uint32_t>* allow,
          float& lp_val, std::vector<std::pair<uint32_t, float>>& tops) {
        if (sampled) {
          const auto& draw = sampled[r];
          if (draw.chosen >= m.vocab) {
            a.q->failure = "sampling failed: no valid token in logits or mask";
            a.q->cancel = true;
            return UINT32_MAX;
          }
          lp_val = draw.chosen_lp;
          for (uint32_t i = 0; i < draw.n_top; ++i) tops.emplace_back(draw.top_ids[i], draw.top_lps[i]);
          return draw.chosen;
        }
        const size_t lg_off = size_t(base_row + r) * size_t(m.lm_head.N) * 4u;
        return dankattn::sched::sample_row_exact(
            *a.q, gpu_sampler(), m.C, m.logits, lg_off, m.vocab, allow, m.default_min_p, pos, lp_val, tops, &m.mtl4);
      },
      [&](uint32_t p0, uint32_t mrows, uint32_t emitted, const std::vector<uint32_t>&, double g2) {
        if (pr.burst_prop) {
          // A parked Active can move while another request is admitted.
          a.burst.record_prediction_verify(pr.burst_m, pr.burst_prop, emitted);
        } else if (pr.L && !drafts.empty()) {
          dankattn::spec::update_lookup_ema(pr.L->rate, pr.src, pr.clen, emitted, hy4spec::Lookup::bucket, [&](bool hit) {
            sp.st.lk_tested++;
            sp.st.lk_accepted += hit;
          });
          for (uint32_t i = 0; i < drafts.size() && i < pr.src.size(); i++) sp.st.lk_proposed += pr.src[i] == 1;
        }
        m.truncate(p0 + emitted + 1u);
        m.save_dfly_src(a.slot, base_row + emitted);
        sp.st.rounds++;
        sp.st.accepted += emitted;
        sp.st.rows += mrows;
        sp.st.draft_ms += pr.draft_ms;
        sp.st.verify_ms += g2;
        a.st = sp.st;
      }, &a.length);
  if (joint && !res.mrows) m.truncate(pr.p0 + 1u);  // cancellation before verification
  return res.stopped;
}

int main(hy4::Model& m) {
  const uint32_t n_side = std::min<uint32_t>(hy4::MAXM - 1, hy4::cfg().side_lanes);
  const uint32_t side_cap = hy4::cfg().side_cap;
  const uint32_t max_active = 1 + (side_cap ? n_side : 0);
  if (side_cap && n_side) {
    // An eight-agent burst should not force the caller's entire prompt
    // out of memory. Standby slots compete for the same bounded KV pool.
    const auto spare = hy4::cfg().kv_admit && hy4::cfg().slot_cache ?
        std::min(hy4::MAXM - max_active,hy4::cfg().idle_slots) : 0u;
    for (uint32_t i = 0; i < n_side + spare; i++) m.add_slot(std::min(side_cap, m.slots_[0].cap));
    fprintf(stderr, "hy4: %u side lanes x %u tokens (%zu total slots), state now %.2f GB\n",
            n_side, std::min(side_cap, m.slots_[0].cap), m.slots_.size(), m.C.allocated / 1e9);
    mtl::check_wired_limit(m.mapped_bytes + m.C.allocated, m.C.dev);
  }
  pcache().init(m, mtl::tree_root() + "/pcache");
  start_ssd_cache(m);
  m.max_ckpts = std::clamp(hy4::cfg().checkpoints, 1u, 32u);
  if (hy4::cfg().kv_admit &&
      (!m.paged_kv || !hy4::cfg().kv_fork || pcache().on || m.kv_pool_cap < m.slots_[0].cap ||
       std::any_of(m.slots_.begin(), m.slots_.end(), [&](const auto& s) { return s.cap != m.slots_[0].cap; })))
    mtl::die("HY4_KV_ADMIT needs equal paged slots with in-memory forks and no file cache");
  auto& in = inbox_state();
  in.start_reader(dankattn::proto::ReadOpts{.keep_images = true, .parse_fpr_suffixes = false});
  put(0, READY);
  fflush(stdout);

  std::vector<Active> active;
  std::vector<bool> slot_busy(m.slots_.size(), false);
  std::vector<uint32_t> out;
  uint32_t delay = 0, overtakes = 0;
  const uint32_t rounds = std::clamp(hy4::cfg().dec_quanta, 1u, 32u);

  for (;;) {
    // Release slot 0 if an async prefix-cache save or load finished (and no Active request owns slot 0)
    if (slot_busy[0] && !pcache().saving.load() && !pcache().loading.load()) {
      bool owned = false;
      for (const auto& a : active) if (a.slot == 0) { owned = true; break; }
      if (!owned) {
        if (pcache().save_th.joinable()) pcache().wait_save();
        if (pcache().load_th.joinable()) pcache().finish_load(m);
        slot_busy[0] = false;
      }
    }
    admit_requests(m, active, slot_busy, max_active);
    if (active.empty()) {
      if (idle_answer >= 0) @autoreleasepool { prepare_answer(m, in); }
      if (!in.wait_for_work([&] { return !pcache().saving.load() && !pcache().loading.load(); })) break;
      continue;
    }
    idle_answer = -1;
    @autoreleasepool {
      // 1) Drop any cancelled active requests before spending GPU work
      for (size_t i = 0; i < active.size();) {
        if (active[i].q->cancel.load()) {
          finish_active(m,active[i], slot_busy);
          active.erase(active.begin() + long(i));
        } else i++;
      }
      if (active.empty()) continue;

      // 2) Prefill one chunk for the first prefilling request (adaptive chunk cap when decode lanes are active)
      uint32_t n_decoding = 0;
      for (const auto& a : active) if (!a.prefilling) n_decoding++;
      const auto chunk_for = [&](const Active& a, size_t off) {
        // A reused prefix can start partway through the first hot page.
        const uint32_t page = 1u << m.pg_shift;
        const uint32_t writable = m.kv_pager ? m.pg_pool * page - (a.reused + off) % page : UINT32_MAX;
        return hy4::mixed_prefill_chunk(hy4::cfg(), m.MR, a.rest.size() - off, n_decoding, writable);
      };
      const bool ready = delay && std::any_of(active.begin(), active.end(), [&](const auto& a) {
        return !a.prefilling && !a.q->cancel && in.runnable(*a.q);
      });
      size_t prefill = choose_prefill(active, chunk_for, ready, delay, overtakes);
      bool replay_only = false;
      while (prefill < active.size()) {
        Active& a = active[prefill];
        m.use_slot(a.slot);
        apply_sampling(m, *a.q);
        fork_text_prefix(m, a, active);
        if (replay_only && !a.rest.empty()) break;
        // Prepare 3D MRoPE positions & encode any uncached images once before the first prefill chunk.
        if (!a.vis_ready && !a.q->imgs.empty()) {
          const size_t L = a.q->ids.size();
          a.req_pos3d.resize(L);
          a.vis_idx.assign(L, -1);
          uint32_t cur_pos = 0;
          size_t tok_i = 0;
          for (const auto& im : a.q->imgs) {
            while (tok_i < im.tok_off && tok_i < L) {
              a.req_pos3d[tok_i++] = hy4::Pos3D{cur_pos, cur_pos, cur_pos};
              cur_pos++;
            }
            const uint32_t hm = im.h / m.v_merge, wm = im.w / m.v_merge, cols = wm + 1u;
            const uint32_t step = std::max(hm, cols);
            const uint32_t n_toks = im.T * hm * cols;
            const bool need_enc = (im.tok_off + n_toks > a.reused);
            int32_t base_vi = -1;
            if (need_enc) {
              double vms = 0;
              auto emb = m.encode_vision(im.pixels.data(), im.T, im.h, im.w, &vms);
              a.pms += vms;
              base_vi = int32_t(a.vis_embeds.size() / m.H);
              a.vis_embeds.insert(a.vis_embeds.end(), emb.begin(), emb.end());
            }
            for (uint32_t t = 0; t < im.T; t++) {
              for (uint32_t r = 0; r < hm; r++) {
                for (uint32_t c0 = 0; c0 < cols; c0++) {
                  if (tok_i < L) {
                    a.req_pos3d[tok_i] = hy4::Pos3D{cur_pos + t * step, cur_pos + t * step + r, cur_pos + t * step + c0};
                    if (need_enc) a.vis_idx[tok_i] = base_vi + int32_t((t * hm + r) * cols + c0);
                    tok_i++;
                  }
                }
              }
            }
            cur_pos += im.T * step;
          }
          while (tok_i < L) {
            a.req_pos3d[tok_i++] = hy4::Pos3D{cur_pos, cur_pos, cur_pos};
            cur_pos++;
          }
          a.vis_ready = true;
        }
        const bool cached = a.rest.empty();
        const bool need_logits = cached || a.needs_exact();
        const size_t left = a.rest.size() - a.pref_off;
        const uint32_t pf_chunk = chunk_for(a, a.pref_off);
        // On a new long prompt check the queue and cancellation between
        // short initial chunks. Grow toward full throughput as the prompt
        // advances. Never change the canonical scalar tail or image layout.
        const uint32_t ramp = hy4::cfg().pf_ramp;
        uint32_t text_chunk = pf_chunk;
        if (ramp && !n_decoding && a.q->imgs.empty() &&
            a.rest.size() > pf_chunk && hy4::cfg().pf_tail) {
          const uint32_t start = std::min(pf_chunk,std::max(64u,ramp));
          const size_t step = 1u + a.pref_off / start;
          text_chunk = uint32_t(std::min<size_t>(pf_chunk,start*std::bit_floor(step)));
        }
        const uint32_t vis_chunk = hy4::cfg().pf_tail ? std::min(1024u, pf_chunk) : pf_chunk;
        const bool canonical_image = !a.q->imgs.empty() && hy4::canonical_vision_rows(cache_vision());
        const size_t proposed = a.pref_off + (a.q->imgs.empty() ? hy4::prefill_count(a.q->ids.size(),left,text_chunk)
            : canonical_image ? hy4::prefill_count(a.q->ids.size(),left,vis_chunk)
                             : std::min(left,size_t(vis_chunk)));
        const size_t end = plan_branch(m, a, active, a.reused + a.pref_off, a.reused + proposed) - a.reused;
        const bool last_chunk = (end >= a.rest.size());
        // A fresh request can end with up to sixteen scalar rows at a
        // 1024 boundary. Other short suffixes must use prefill arithmetic.
        const bool short_pf = !cached && (canonical_image || prefill_suffix(*a.q)) &&
                              end-a.pref_off <= hy4::MAXM && left > hy4::scalar_tail(a.q->ids.size());
        std::vector<uint32_t> c(a.rest.begin() + long(a.pref_off), a.rest.begin() + long(end));
        if (!last_chunk) {
          const size_t hint_end = std::min(a.rest.size(), end + chunk_for(a, end));
          m.next_hint.assign(a.rest.begin() + long(end), a.rest.begin() + long(hint_end));
        }
        double g = 0;
        const size_t g_off = a.reused + a.pref_off;
        if (cached) {
          prompt_row(a.slot).load(m);
        } else if (!a.req_pos3d.empty()) {
          const uint32_t n_vis = uint32_t(a.vis_embeds.size() / m.H);
          auto res = m.step(c, &g, nullptr, nullptr, n_vis ? a.vis_embeds.data() : nullptr, n_vis,
                            n_vis ? a.vis_idx.data() + g_off : nullptr, a.req_pos3d.data() + g_off,
                            /*need_head=*/last_chunk, /*async_ok=*/false, short_pf);
          if (last_chunk) a.b = res.back();
        } else if (!last_chunk && !short_pf && n_decoding == 0 && m.mtl4.enabled && !m.kv_pager) {
          const auto t_pf0 = std::chrono::steady_clock::now();
          m.step(c, nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr,
                 /*need_head=*/false, /*async_ok=*/true);
          g = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count() * 1e3;
        } else {
          auto res = m.step(c, &g, nullptr, nullptr, nullptr, 0, nullptr, nullptr,
                            /*need_head=*/last_chunk, /*async_ok=*/false, short_pf);
          if (last_chunk) a.b = res.back();
        }
        a.sx = cached || short_pf || c.size() > hy4::MAXM ? 0u : uint32_t(c.size()) - 1u;
        if (!cached && last_chunk && can_cache_prompt(*a.q)) {
          auto& row = prompt_row(a.slot);
          row.save(m, a.sx);
          save_ssd_prompt(m,*a.q,row);
        }
        if (last_chunk && hy4::cfg().ssd_pcache_verify && a.q->imgs.empty()) {
          hy4::ssd::Hash digest;
          digest.add(static_cast<const float*>(m.logits.contents)+size_t(a.sx)*m.lm_head.N,m.vocab*4);
          fprintf(stderr,"hy4: FP32 prompt SHA256 %s\n",hy4::ssd::hex(digest.finish()).c_str());
        }
        if (need_logits && end >= a.rest.size()) {
          const size_t lg_off = size_t(a.sx) * size_t(m.lm_head.N) * 4u;
          auto emit_ff = [&](uint32_t t) { return emit_tok(m, a, t); };
          auto feed_ff = [&](const std::vector<uint32_t>& ftoks) -> size_t {
            a.b = feed(m, ftoks, a.sx, a.ss, nullptr, &a.q->cancel);
            return size_t(a.sx) * size_t(m.lm_head.N) * 4u;
          };
          if (!dankattn::sched::sample_or_jump_forward_gpu(
                  in, *a.q, gpu_sampler(), m.C, m.logits, lg_off, m.vocab, m.default_min_p, m.pos, a.b,
                  emit_ff, feed_ff, m.cap, a.length, &m.mtl4)) {
            a.q->cancel = true;
          }
        }
        a.pms += g;
        a.pref_off = end;
        if (last_chunk || ((a.reused+end)>>14) != (g_off>>14)) pager_progress(m,a,false);
        // Keep the selected fork through the donor's last chunk. Otherwise
        // capture the first completed chunk after each power of two.
        if (!last_chunk && a.branch_target && m.pos == a.branch_target) m.save_ckpt();
        else if ((!a.branch_target || m.pos < a.branch_target) &&
            hy4::cfg().branch_ckpt && !last_chunk && !n_decoding &&
            (m.paged_kv ? hy4::cfg().kv_checkpoint : !m.has_dfly) &&
            a.q->imgs.empty() && m.pos >= 1024 &&
            m.pos >= a.reused + 512 && std::bit_width(m.pos) != std::bit_width(m.pos - uint32_t(c.size())))
          m.save_ckpt();
        if (a.pref_off >= a.rest.size()) {
          a.prefilling = false;
          a.rest.clear();
          a.vis_embeds.clear();
          a.vis_idx.clear();
          a.req_pos3d.clear();
          m.save_dfly_src(a.slot, a.sx);
          // A single lane can enter draft_lanes without a slot switch.
          // Finish the image checkpoint on its queue before publishing
          // the ring state to either the single or joint draft path.
          m.save_ckpt(/*synchronous=*/a.spec && m.df21 && !a.q->imgs.empty());
          // Direct forks hold explicit references. No radix lookup is used
          // in this mode, so return old blocks to the free list on rewind.
          if (m.paged_kv && (!hy4::cfg().kv_fork || pcache().on)) m.commit_kv_blocks(a.slot);
        }
        if (a.prefilling && n_decoding) delay = rounds - 1u;
        else if (!n_decoding) delay = 0;

        // Several slots may already have their prompt logits. Sample
        // their anchors before the next joint step. Never run a second
        // prefill chunk or wait for a new grammar packet in this loop.
        // The set is bounded by max_active. New arrivals wait as usual.
        if (!last_chunk || !(hy4::cfg().slot_cache & 32) || !m.paged_kv ||
            !m.mtl4.enabled || !can_cache_prompt(*a.q)) break;
        auto next = std::find_if(active.begin(), active.end(), [&](const Active& b) {
          if (!b.prefilling || b.pref_off || b.q->cancel || (b.q->flags & 64u) ||
              !b.q->imgs.empty() || !can_cache_prompt(*b.q)) return false;
          return b.rest.empty() || (a.q->imgs.empty() && a.q->ids == b.q->ids);
        });
        if (next == active.end()) break;
        prefill = size_t(next - active.begin());
        replay_only = true;
      }

      // 3) Count ready-to-decode requests
      const auto dec_idx = in.decoding_lanes(active);
      if (dec_idx.empty()) continue;

      // 4a) Single-request fast path: full DFly2 + context-lookup speculation (identical to single-slot mode)
      if (dec_idx.size() == 1) {
        Active& a = active[dec_idx[0]];
        m.use_slot(a.slot);
        apply_sampling(m, *a.q);
        hy4spec::Spec& sp = spec_state();
        const bool need_lg = a.needs_exact();
        bool stop = false;
        if (need_lg) {
          stop = !a.q->control.parked() && emit_tok(m, a, a.b);
          fflush(stdout);
          if (!stop) stop = step_constrained_lane(m, in, a);
        } else if (!a.spec || (m.has_dfly && !m.slots_[a.slot].has_df_src) || m.pos + sp.max_rows(m) + 1 >= m.cap) {
          stop = emit_tok(m, a, a.b);
          fflush(stdout);
          if (!stop) {
            a.b = m.step({a.b}).back();
            m.save_dfly_src(a.slot, 0);
          }
        } else {
          // Emit the anchor immediately (before draft+verify) to cut TTFT and match multi-lane (4b)
          stop = emit_tok(m, a, a.b);
          fflush(stdout);
          if (!stop) {
            if (!a.lk_synced) { sp.begin(m); a.lk_synced = true; }
            sp.st = a.st;
            out.clear();
            uint32_t sx = ~0u, ss = ~0u;
            sp.round(m, a.b, sx, ss, out, [&](uint32_t t) { return a.is_stop(m, t); },
                     a.burst.has_prediction() ? &a.burst : nullptr, a.q->max_new - a.n);
            m.save_dfly_src(a.slot, sx);
            a.st = sp.st;
            // out[0] is the anchor already emitted above
            stop = emit_accepted(m, a, out);
          }
        }
        fflush(stdout);
        if (stop) {
          finish_active(m,a, slot_busy);
          active.erase(active.begin() + long(dec_idx[0]));
        }
        continue;
      }

      // 4b) 2..MAXM concurrent decoding requests: each anchor goes out first (a request that ends on it leaves
      // the step), constrained/logprobs/penalty lanes run bit-exact speculative verify via step_constrained_lane,
      // and the rest run one joint round: per-lane drafts, one step_lanes() verify, per-lane acceptance.
      const bool js_on = hy4::cfg().js;
      const uint32_t js_rows = hy4::cfg().js_rows;
      const uint32_t js_lanes = hy4::cfg().js_lanes;
      std::vector<size_t> step_idx, lg_idx;
      const bool batch_masks = hy4::cfg().joint_masks && dec_idx.size() >= hy4::cfg().joint_masks;
      std::vector<bool> done(active.size(), false);
      for (size_t idx : dec_idx) {
        Active& a = active[idx];
        if (!a.q->control.parked() && emit_tok(m, a, a.b)) {
          done[idx] = true;
        } else if (a.needs_exact()) {
          // Keep in-flight control messages and forced thinking markers
          // on their original path. A new masked anchor gets one row,
          // other exact requests can also share the draft step.
          const bool masked = (a.q->flags & 64u) != 0;
          const bool share = !a.q->control.parked() && a.q->forced_token() == UINT32_MAX &&
                             (masked ? batch_masks : hy4::cfg().joint_exact);
          (share ? step_idx : lg_idx).push_back(idx);
        } else {
          step_idx.push_back(idx);
        }
      }
      fflush(stdout);
      for (size_t idx : lg_idx) {
        if (step_constrained_lane(m, in, active[idx])) done[idx] = true;
      }
      if (!step_idx.empty()) {
        hy4spec::Spec& sp = spec_state();
        const bool joint = js_on && m.has_dfly && step_idx.size() <= js_lanes;
        std::vector<hy4spec::Lane> ln(step_idx.size());
        std::vector<hy4spec::Lane*> lp;
        for (size_t j = 0; j < step_idx.size(); j++) {
          Active& a = active[step_idx[j]];
          hy4spec::Lane& l = ln[j];
          l.slot = a.slot;
          l.b = a.b; l.sx = ~0u; l.ss = ~0u;
          l.src = m.slots_[a.slot].has_df_src;
          if (a.needs_exact()) l.verify_exact = &a.proposal;
          l.spec = joint && a.spec && !(a.q->flags & 64u);
          l.limit = a.q->max_new - a.n;
          l.samp.temp = a.q->temp > 0 ? a.q->temp : 0.0f;
          l.samp.min_p = a.q->min_p >= 0.0f ? a.q->min_p : m.default_min_p;
          l.samp.top_p = (a.q->top_p > 0.0f && a.q->top_p <= 1.0f) ? a.q->top_p : 1.0f;
          l.samp.top_k = a.q->top_k;
          l.samp.seed = a.q->seed;
          l.is_stop = [&m, &a](uint32_t t) { return a.is_stop(m, t); };
          l.burst = a.burst.has_prediction() ? &a.burst : nullptr;
          l.st = a.st;
          if (l.spec && !a.lk_synced) { m.use_slot(a.slot); sp.begin(m); a.lk_synced = true; }
          lp.push_back(&l);
        }
        double elapsed = 0;
        sp.joint(m, lp, js_rows, &elapsed);
        std::vector<size_t> resume;
        for (size_t j = 0; j < step_idx.size(); j++) {
          Active& a = active[step_idx[j]];
          const hy4spec::Lane& l = ln[j];
          if (l.verify_exact) {
            a.st = l.st;
            if (a.q->flags & 64u) {
              // A forced span may overwrite the entire scratch buffer.
              // Save every outstanding distribution before any such feed.
              auto& c = a.q->control;
              const float* row = (const float*)m.logits.contents + size_t(l.sx)*m.lm_head.N;
              c.row.assign(row,row+m.vocab);
              c.selected = UINT32_MAX;
              c.wait = dankattn::sched::Wait::Row;
              c.deadline = std::chrono::steady_clock::now() + in.control_timeout;
              m.save_dfly_src(a.slot,l.sx);
              resume.push_back(step_idx[j]);
            } else if (step_constrained_lane(m,in,a,l.sx,elapsed)) {
              done[step_idx[j]] = true;
            }
            continue;
          }
          a.b = l.b;
          m.save_dfly_src(a.slot, l.sx);
          a.st = l.st;
          // out[0] is the anchor emitted above
          if (emit_accepted(m, a, l.out)) done[step_idx[j]] = true;
        }
        for (auto idx : resume)
          if (step_constrained_lane(m,in,active[idx])) done[idx] = true;
        fflush(stdout);
      }
      for (size_t i = active.size(); i-- > 0;) {
        if (done[i]) {
          finish_active(m,active[i], slot_busy);
          active.erase(active.begin() + long(i));
        }
      }
    }
  }
  in.join();
  // a clean stop (stdin closed) keeps the main conversation for the next start
  pcache().wait_save();
  pcache().wait_load();
  m.use_slot(0);
  pcache().save(m);
  return 0;
}

}  // namespace serve
