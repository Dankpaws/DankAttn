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
static std::vector<std::vector<std::pair<uint32_t, uint64_t>>>& slot_imgs();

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
          if (!slot_imgs().empty()) slot_imgs()[0].clear();
          return m.apply_prefix_load(0, std::move(load_res));
        });
  }

  uint32_t finish_load(hy4::Model& m) {
    return AsyncCache::finish_load([this, &m](double* ms) -> uint32_t {
      if (ms) *ms = load_res.ms;
      if (!slot_imgs().empty()) slot_imgs()[0].clear();
      return m.apply_prefix_load(0, std::move(load_res));
    });
  }

  bool save(hy4::Model& m, const std::string& protect = "", bool async = false) {
    if (!on) return false;
    // Exclude multimodal prefixes until the SSD cache format carries image fingerprints & MRoPE state.
    if (!slot_imgs().empty() && !slot_imgs()[0].empty()) return false;
    // Fence any cancelled async prefill writes before exposing slot 0 buffers to the SSD snapshot writer.
    if (m.mtl4.enabled) m.mtl4.wait_pending();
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
  ReqP q;
  int slot = -1;
  std::chrono::steady_clock::time_point t0;
  std::vector<uint32_t> rest;
  id<MTLBuffer> vis_buf = nil;
  std::vector<int32_t> vis_idx;       // length == q->ids.size(), -1 for text
  std::vector<hy4::Pos3D> req_pos3d;  // length == q->ids.size() when multimodal
  bool vis_ready = false;
  size_t pref_off = 0;
  uint32_t reused = 0;
  double pms = 0.0;
  uint32_t b = 0, sx = 0, ss = 0;
  bool prefilling = true, spec = false, thinking = false, length = false, looped = false;
  bool lk_synced = false;
  uint32_t nthink = 0, n = 0;
  hy4spec::Stats st;
  dankattn::sched::LoopGuard guard;
  dankattn::BurstEdit burst;
  bool is_stop(const hy4::Model& m, uint32_t t) const {
    return dankattn::sched::is_stop_token(m.eos, *q, t);
  }
};

// Per-slot image fingerprint list [(tok_off, hash)] so two different images of the same resolution
// never falsely hit each other's KV prefix cache on identical <image_pad> token IDs.
static std::vector<std::vector<std::pair<uint32_t, uint64_t>>>& slot_imgs() {
  static std::vector<std::vector<std::pair<uint32_t, uint64_t>>> s;
  return s;
}

static bool emit_tok(hy4::Model& m, Active& a, uint32_t t, uint32_t pending_feed = 0u) {
  put(a.q->rid, t);
  a.n++;
  if (a.thinking) { if (t == a.q->think_end) a.thinking = false; else a.nthink++; }
  if (a.is_stop(m, t)) return true;
  if (a.guard.push(t, hy4::cfg().loop_guard)) { a.looped = true; a.length = true; return true; }
  const uint32_t spos = (a.slot == m.cur_slot) ? m.pos : m.slots_[a.slot].pos;
  const uint32_t scap = (a.slot == m.cur_slot) ? m.cap : m.slots_[a.slot].cap;
  if (a.n >= a.q->max_new || spos + pending_feed + 1u >= scap) { a.length = true; return true; }
  return a.q->cancel.load();
}

static void finish_active(hy4::Model& m, Active& a, std::vector<bool>& slot_busy) {
  m.free_vis_buf(a.vis_buf);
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
}

static void apply_sampling(hy4::Model& m, const Req& q) {
  m.temp = q.temp > 0 ? q.temp : 0.0f;
  m.top_p = (q.top_p > 0.0f && q.top_p <= 1.0f) ? q.top_p : 1.0f;
  m.top_k = q.top_k;
  m.min_p = q.min_p >= 0.0f ? q.min_p : m.default_min_p;
  m.seed = q.seed;
}

static int pick_free_slot(hy4::Model& m, const Req& q, const std::vector<bool>& busy) {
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

static void admit_requests(hy4::Model& m, std::vector<Active>& active, std::vector<bool>& slot_busy) {
  auto& in = inbox_state();
  for (;;) {
    ReqP q;
    std::vector<uint32_t> cancelled_rids;
    {
      std::lock_guard<std::mutex> g(in.mu);
      if (in.queue.empty()) return;
      // Validate front request or find first request that fits a free slot
      bool found = false;
      for (auto it = in.queue.begin(); it != in.queue.end();) {
        ReqP cand = *it;
        if (cand->cancel.load()) {
          cancelled_rids.push_back(cand->rid);
          in.live.erase(cand->rid);
          in.mask_q.erase(cand->rid);
          in.spec_mask_q.erase(cand->rid);
          it = in.queue.erase(it);
          continue;
        }
        if ((cand->flags & 2u) != 0u && cand->grp1 > m.slots_.size()) {
          error(cand->rid, "hy4: group size " + std::to_string(cand->grp1) + " exceeds " +
                           std::to_string(m.slots_.size()) + " lanes");
          in.live.erase(cand->rid);
          in.mask_q.erase(cand->rid);
          in.spec_mask_q.erase(cand->rid);
          it = in.queue.erase(it);
          continue;
        }
        if ((cand->flags & 32) && (cand->has_images || !cand->imgs.empty()) && !m.has_vision) {
          error(cand->rid, "hy4: pack has no vision tower");
          in.live.erase(cand->rid);
          in.mask_q.erase(cand->rid);
          in.spec_mask_q.erase(cand->rid);
          it = in.queue.erase(it);
          continue;
        }
        if (cand->ids.empty()) {
          error(cand->rid, "empty prompt");
          in.live.erase(cand->rid);
          in.mask_q.erase(cand->rid);
          in.spec_mask_q.erase(cand->rid);
          it = in.queue.erase(it);
          continue;
        }
        if (const std::string why = dankattn::proto::bad_token_ids(*cand, m.vocab); !why.empty()) {
          error(cand->rid, why);
          in.live.erase(cand->rid);
          in.mask_q.erase(cand->rid);
          in.spec_mask_q.erase(cand->rid);
          it = in.queue.erase(it);
          continue;
        }
        if (cand->ids.size() + 1 > m.slots_[0].cap) {
          error(cand->rid, "prompt of " + std::to_string(cand->ids.size()) + " tokens exceeds the context capacity of " +
                               std::to_string(m.slots_[0].cap));
          in.live.erase(cand->rid);
          in.mask_q.erase(cand->rid);
          in.spec_mask_q.erase(cand->rid);
          it = in.queue.erase(it);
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
      if (!found && cancelled_rids.empty()) return;
    }
    for (uint32_t crid : cancelled_rids) {
      dankattn::proto::send_end(crid, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f);
    }
    if (!q) return;
    const int sl = pick_free_slot(m, *q, slot_busy);
    if (sl < 0) {
      in.push_front(q);
      return;
    }
    PrefixCache& pc = pcache();
    if (sl == 0 && pc.on && q->imgs.empty() && !q->has_images) {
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
    m.slots_[sl].has_df_src = false;
    if (slot_imgs().size() < m.slots_.size()) slot_imgs().resize(m.slots_.size());
    Active a;
    a.q = q;
    a.slot = sl;
    a.t0 = std::chrono::steady_clock::now();
    if (!q->prediction.empty()) a.burst.set_prediction(q->prediction, (q->flags & 1024u) == 0u);
    // Clamp prefix reuse at the first image span that differs from what is cached in this slot.
    uint32_t img_reuse_cap = uint32_t(q->ids.size());
    {
      const auto& prev = slot_imgs()[sl];
      const size_t n_cur = q->imgs.size(), n_prv = prev.size();
      const size_t nm = std::min(n_cur, n_prv);
      size_t k = 0;
      while (k < nm && prev[k].first == q->imgs[k].tok_off && prev[k].second == q->imgs[k].hash) k++;
      if (k < n_cur) img_reuse_cap = std::min(img_reuse_cap, q->imgs[k].tok_off);
      if (k < n_prv) img_reuse_cap = std::min(img_reuse_cap, prev[k].first);
    }
    a.reused = m.resume(q->ids);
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
    for (const auto& im : q->imgs) slot_imgs()[sl].push_back({im.tok_off, im.hash});
    a.rest.assign(q->ids.begin() + a.reused, q->ids.end());
    const bool spec_constrained = hy4::cfg().spec_constrained;
    a.spec = (q->flags & 1) && m.has_dfly && (spec_constrained || !(q->flags & (64u | 128u | 256u)));
    a.thinking = (q->flags & 4) != 0;
    slot_busy[sl] = true;
    active.push_back(std::move(a));
  }
}

// Bit-exact step for a request with constrained decoding (OPMK/OPFF), logprobs, or penalties (flags & (64|128|256)):
// uses DFly2 + context-lookup speculation with overlapped SPEC_PROBE/OPSM when a.spec is on, else 1-row.
// Caller has already emitted anchor a.b (and flushed stdout). Returns true if the request finished.
static bool step_constrained_lane(hy4::Model& m, dankattn::sched::Inbox& in, Active& a) {
  m.use_slot(a.slot);
  apply_sampling(m, *a.q);
  hy4spec::Spec& sp = spec_state();
  const uint32_t tok_in = a.b;
  const uint32_t room = (m.pos + 2u < m.cap) ? (m.cap - m.pos - 2u) : 0u;
  const uint32_t cmax = std::min(sp.emax, room);
  uint32_t ff_pending = 0u;
  auto emit_ff = [&](uint32_t t) { return emit_tok(m, a, t, ++ff_pending); };
  auto feed_ff = [&](const std::vector<uint32_t>& ftoks) -> size_t {
    ff_pending = 0u;
    uint32_t sx = 0, ss = 0;
    a.b = feed(m, ftoks, sx, ss, nullptr, &a.q->cancel);
    const size_t r = (ftoks.size() > hy4::MAXM) ? 0u : (ftoks.size() - 1u);
    return r * size_t(m.lm_head.N) * 4u;
  };

  if (!a.spec || !m.slots_[a.slot].has_df_src || cmax == 0u || m.pos + sp.max_rows(m) + 1u >= m.cap) {
    a.b = m.step({tok_in}).back();
    bool stop = !dankattn::sched::sample_or_jump_forward_gpu(
        in, *a.q, gpu_sampler(), m.C, m.logits, 0u, m.vocab, m.default_min_p, m.pos, a.b,
        emit_ff, feed_ff, &m.mtl4);
    if (!stop) m.save_dfly_src(a.slot, 0);
    return stop;
  }

  // 1) Draft from anchor (overlaps with frontend computing OPFF/OPMK_0 for tok_in)
  if (!a.lk_synced) { sp.begin(m); a.lk_synced = true; }
  sp.st = a.st;
  const hy4spec::Prop pr = sp.propose(m, tok_in, ~0u, ~0u, true, cmax, true, [&](uint32_t t) { return a.is_stop(m, t); });
  std::vector<uint32_t> drafts = pr.c;

  const auto res = dankattn::serve_loop::run_exact_spec_round(
      in, *a.q, a.b, m.pos, m.cap, a.n, a.thinking, a.nthink, drafts,
      emit_ff,
      [&](uint32_t t) { return a.is_stop(m, t); },
      [&](const std::vector<uint32_t>& batch) -> bool {
        uint32_t sx = 0, ss = 0;
        a.b = feed(m, batch, sx, ss, nullptr, &a.q->cancel);
        if (a.q->cancel.load()) return true;
        const size_t r = (batch.size() > hy4::MAXM) ? 0u : (batch.size() - 1u);
        if (!dankattn::sched::sample_or_jump_forward_gpu(
                in, *a.q, gpu_sampler(), m.C, m.logits, r * size_t(m.lm_head.N) * 4u,
                m.vocab, m.default_min_p, m.pos, a.b, emit_ff, feed_ff, &m.mtl4)) {
          return true;
        }
        m.save_dfly_src(a.slot, sx);
        a.st = sp.st;
        return false;
      },
      [&](const std::vector<uint32_t>& v, double* gms) { m.step(v, gms); },
      [&](uint32_t p0, uint32_t) { m.truncate(p0 + 1u); },
      [&](uint32_t r, uint32_t pos, const std::vector<uint32_t>* allow,
          float& lp_val, std::vector<std::pair<uint32_t, float>>& tops) {
        const size_t lg_off = size_t(r) * size_t(m.lm_head.N) * 4u;
        return dankattn::sched::sample_row_exact(
            *a.q, gpu_sampler(), m.C, m.logits, lg_off, m.vocab, allow, m.default_min_p, pos, lp_val, tops, &m.mtl4);
      },
      [&](uint32_t p0, uint32_t mrows, uint32_t emitted, const std::vector<uint32_t>&, double g2) {
        if (pr.L && !drafts.empty()) {
          dankattn::spec::update_lookup_ema(pr.L->rate, pr.src, pr.clen, emitted, hy4spec::Lookup::bucket, [&](bool hit) {
            sp.st.lk_tested++;
            sp.st.lk_accepted += hit;
          });
          for (uint32_t i = 0; i < drafts.size() && i < pr.src.size(); i++) sp.st.lk_proposed += pr.src[i] == 1;
        }
        m.truncate(p0 + emitted + 1u);
        m.save_dfly_src(a.slot, emitted);
        sp.st.rounds++;
        sp.st.accepted += emitted;
        sp.st.rows += mrows;
        sp.st.draft_ms += pr.draft_ms;
        sp.st.verify_ms += g2;
        a.st = sp.st;
      },
      [&](uint32_t n_rows, uint32_t pos0, const std::vector<const std::vector<uint32_t>*>& allows,
          std::vector<dankattn::GpuSampler::BatchRowOut>& out_rows) {
        return dankattn::sched::sample_rows_exact_gpu(
            *a.q, gpu_sampler(), m.C, m.logits, 0u, m.lm_head.N, m.vocab, n_rows, allows,
            m.default_min_p, pos0, out_rows, &m.mtl4);
      },
      m.vocab);
  return res.stopped;
}

int main(hy4::Model& m) {
  const uint32_t n_side = std::min<uint32_t>(hy4::MAXM - 1, hy4::cfg().side_lanes);
  const uint32_t side_cap = hy4::cfg().side_cap;
  if (side_cap && n_side) {
    for (uint32_t i = 0; i < n_side; i++) m.add_slot(std::min(side_cap, m.slots_[0].cap));
    fprintf(stderr, "hy4: %u side lanes x %u tokens (%zu total slots), state now %.2f GB\n",
            n_side, std::min(side_cap, m.slots_[0].cap), m.slots_.size(), m.C.allocated / 1e9);
    mtl::check_wired_limit(m.mapped_bytes + m.C.allocated, m.C.dev);
  }
  pcache().init(m, mtl::tree_root() + "/pcache");
  auto& in = inbox_state();
  in.start_reader(dankattn::proto::ReadOpts{.keep_images = true, .parse_fpr_suffixes = false});
  put(0, READY);
  fflush(stdout);

  std::vector<Active> active;
  std::vector<bool> slot_busy(m.slots_.size(), false);
  std::vector<uint32_t> out;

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
    admit_requests(m, active, slot_busy);
    if (active.empty()) {
      if (!in.wait_for_work([&] { return !pcache().saving.load() && !pcache().loading.load(); })) break;
      continue;
    }
    @autoreleasepool {
      // 1) Drop any cancelled active requests before spending GPU work
      for (size_t i = 0; i < active.size();) {
        if (active[i].q->cancel.load()) {
          finish_active(m, active[i], slot_busy);
          active.erase(active.begin() + long(i));
        } else i++;
      }
      if (active.empty()) continue;

      // 2) Prefill one chunk for the first prefilling request (adaptive chunk cap when decode lanes are active)
      uint32_t n_decoding = 0;
      for (const auto& a : active) if (!a.prefilling) n_decoding++;
      const uint32_t pf_chunk = dankattn::sched::adaptive_pf_chunk(
          m.MR, hy4::cfg().pf_dec_chunk, hy4::MAXM + 1u, n_decoding, 16u);
      for (size_t i = 0; i < active.size(); i++) {
        if (!active[i].prefilling) continue;
        Active& a = active[i];
        m.use_slot(a.slot);
        apply_sampling(m, *a.q);
        // Prepare 3D MRoPE positions & encode any uncached images once before the first prefill chunk.
        if (!a.vis_ready && !a.q->imgs.empty()) {
          const size_t L = a.q->ids.size();
          a.req_pos3d.resize(L);
          a.vis_idx.assign(L, -1);
          std::vector<float> vis_embeds;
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
              base_vi = int32_t(vis_embeds.size() / m.H);
              vis_embeds.insert(vis_embeds.end(), emb.begin(), emb.end());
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
          if (!vis_embeds.empty()) {
            a.vis_buf = m.alloc_vis_buf(vis_embeds.data(), uint32_t(vis_embeds.size() / m.H));
          }
          a.vis_ready = true;
        }
        const bool need_logits = (a.q->flags & (64u | 128u | 256u)) != 0u;
        const size_t end = std::min(a.rest.size(), a.pref_off + pf_chunk);
        const bool last_chunk = (end >= a.rest.size());
        std::vector<uint32_t> c(a.rest.begin() + long(a.pref_off), a.rest.begin() + long(end));
        if (!last_chunk)
          m.next_hint.assign(a.rest.begin() + long(end), a.rest.begin() + long(std::min(a.rest.size(), end + pf_chunk)));
        double g = 0;
        const size_t g_off = a.reused + a.pref_off;
        const hy4::Pos3D* p3 = a.req_pos3d.empty() ? nullptr : (a.req_pos3d.data() + g_off);
        const int32_t* vi = a.vis_buf ? (a.vis_idx.data() + g_off) : nullptr;
        bool chunk_has_vis = false;
        if (vi) {
          for (size_t r = 0; r < c.size(); r++) {
            if (vi[r] >= 0) { chunk_has_vis = true; break; }
          }
        }
        if (!chunk_has_vis && !last_chunk && n_decoding == 0 && m.mtl4.enabled && !m.kv_pager) {
          const auto t_pf0 = std::chrono::steady_clock::now();
          m.step(c, nullptr, nullptr, nullptr, nullptr, 0, nullptr, p3,
                 /*need_head=*/false, /*async_ok=*/true);
          g = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count() * 1e3;
        } else {
          auto res = m.step(c, &g, nullptr, nullptr, nullptr, 0,
                            chunk_has_vis ? vi : nullptr, p3,
                            /*need_head=*/last_chunk, /*async_ok=*/false,
                            chunk_has_vis ? a.vis_buf : nil);
          if (last_chunk) a.b = res.back();
        }
        if (need_logits && end >= a.rest.size()) {
          const size_t row_i = (c.size() > hy4::MAXM) ? 0u : (c.size() - 1u);
          const size_t lg_off = row_i * size_t(m.lm_head.N) * 4u;
          auto emit_ff = [&](uint32_t t) { return emit_tok(m, a, t); };
          auto feed_ff = [&](const std::vector<uint32_t>& ftoks) -> size_t {
            uint32_t sx = 0, ss = 0;
            a.b = feed(m, ftoks, sx, ss, nullptr, &a.q->cancel);
            const size_t r = (ftoks.size() > hy4::MAXM) ? 0u : (ftoks.size() - 1u);
            return r * size_t(m.lm_head.N) * 4u;
          };
          if (!dankattn::sched::sample_or_jump_forward_gpu(
                  in, *a.q, gpu_sampler(), m.C, m.logits, lg_off, m.vocab, m.default_min_p, m.pos, a.b,
                  emit_ff, feed_ff, &m.mtl4)) {
            a.q->cancel = true;
          }
        }
        a.pms += g;
        a.pref_off = end;
        if (a.pref_off >= a.rest.size()) {
          a.prefilling = false;
          a.rest.clear();
          m.free_vis_buf(a.vis_buf);
          a.vis_idx.clear();
          a.req_pos3d.clear();
          m.save_dfly_src(a.slot, c.size() > hy4::MAXM ? 0 : uint32_t(c.size()) - 1);
          m.save_ckpt();
          if (m.paged_kv) m.commit_kv_blocks(a.slot);
        }
        break;  // one chunk per loop iteration so arriving requests / active decodes stay responsive
      }

      // 3) Count ready-to-decode requests
      std::vector<size_t> dec_idx;
      for (size_t i = 0; i < active.size(); i++)
        if (!active[i].prefilling) dec_idx.push_back(i);
      if (dec_idx.empty()) continue;

      // Handle thinking-budget exhaustion on any decoding request first
      bool did_force = false;
      for (size_t idx : dec_idx) {
        Active& a = active[idx];
        if (a.thinking && a.nthink >= a.q->budget && !a.q->force.empty()) {
          a.thinking = false;
          bool stop = false;
          for (auto t : a.q->force) if ((stop = emit_tok(m, a, t))) break;
          fflush(stdout);
          if (stop) {
            a.q->cancel = true;
          } else {
            m.use_slot(a.slot);
            apply_sampling(m, *a.q);
            a.b = feed(m, a.q->force, a.sx, a.ss, nullptr, &a.q->cancel);
            if (!a.q->cancel.load()) m.save_dfly_src(a.slot, a.sx);
          }
          did_force = true;
        }
      }
      if (did_force) continue;

      // 4a) Single-request fast path: full DFly2 + context-lookup speculation (identical to single-slot mode)
      if (dec_idx.size() == 1) {
        Active& a = active[dec_idx[0]];
        m.use_slot(a.slot);
        apply_sampling(m, *a.q);
        hy4spec::Spec& sp = spec_state();
        const bool need_lg = (a.q->flags & (64u | 128u | 256u)) != 0u;
        bool stop = false;
        if (need_lg) {
          stop = emit_tok(m, a, a.b);
          fflush(stdout);
          if (!stop) stop = step_constrained_lane(m, in, a);
        } else if (!a.spec || !m.slots_[a.slot].has_df_src || m.pos + sp.max_rows(m) + 1 >= m.cap) {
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
                     a.burst.has_prediction() ? &a.burst : nullptr);
            m.save_dfly_src(a.slot, sx);
            a.st = sp.st;
            // out[0] is the anchor already emitted above
            for (size_t i = 1; i < out.size() && !stop; i++) stop = emit_tok(m, a, out[i]);
          }
        }
        fflush(stdout);
        if (stop) {
          finish_active(m, a, slot_busy);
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
      std::vector<bool> done(active.size(), false);
      for (size_t idx : dec_idx) {
        Active& a = active[idx];
        if (emit_tok(m, a, a.b)) {
          done[idx] = true;
        } else if ((a.q->flags & (64u | 128u | 256u)) != 0u) {
          lg_idx.push_back(idx);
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
          l.spec = joint && a.spec;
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
        sp.joint(m, lp, js_rows);
        for (size_t j = 0; j < step_idx.size(); j++) {
          Active& a = active[step_idx[j]];
          const hy4spec::Lane& l = ln[j];
          a.b = l.b;
          m.save_dfly_src(a.slot, l.sx);
          a.st = l.st;
          // out[0] is the anchor emitted above
          bool stop = false;
          for (size_t i = 1; i < l.out.size() && !stop; i++) stop = emit_tok(m, a, l.out[i]);
          if (stop) done[step_idx[j]] = true;
        }
        fflush(stdout);
      }
      for (size_t i = active.size(); i-- > 0;) {
        if (done[i]) {
          finish_active(m, active[i], slot_busy);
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
