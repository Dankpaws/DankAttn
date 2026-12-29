// DankAttn Inkling2 serve: the DankAttn binary protocol (same framing as engine/hy4/serve.inc, spoken by
// server/engine_frontend.py) with continuous multi-lane batching.
//   in,  request: 'OPUS', rid, n, ids[n], max_new, flags (1 = speculate, 4 = thinking budget, 16 = min_p), nstop, stops[nstop],
//                 f32 temperature (<= 0 greedy), f32 top_p, u32 top_k, u64 seed, then for flags & 4: budget,
//                 end-of-thinking token, nforce, force[nforce]; for flags & 16: f32 min_p.
//                 flags & 2 (fanout groups) and & 32 (images) are refused.
//   in,  cancel:  'OPCX', rid
//   out: (rid, token) records; (rid, 0xFFFFFFFF) then u32 {reused, n_prompt, n_gen, rounds, accepted, length}
//        and f32 {prefill_ms_gpu, wall_ms}; (rid, 0xFFFFFFFE), u32 length, message; (0, 0xFFFFFFFD) when ready.
// Every lane is an independent sequence (Model::add_lane). Each loop iteration prefills one chunk of one
// waiting request, then runs one speculation round over every decoding lane: each lane drafts (3-gram lookup,
// else DSpark with the p_max cut), one step_lanes() verifies all lanes' rows (MAXM rows split evenly), and
// each lane accepts, rolls back and commits its DSpark context on its own. One decoding lane gets all MAXM rows.
// Prompt reuse: a lane resumes a prompt that extends exactly what it has processed, or rewinds to the end of
// its last prefill (sconv states are checkpointed there; the local KV rings must still hold the window before
// it, so at most MP + INK_RING_SLACK tokens may have followed). Clients that drop reasoning from earlier turns
// land on the checkpoint. Anything else re-prefills from zero.
#include "../core/burst_edit.h"
#include "../core/config.h"
#include "../core/pcache.h"
#include "../core/sam_lookup.h"
#include "../core/scheduler.h"
#include "../core/serve_loop.h"
#include <unistd.h>

namespace iserve {

static const dankattn::CommonConfig& serve_cfg() {
  static const dankattn::CommonConfig c = dankattn::CommonConfig::load("INK_", dankattn::CommonDefaults{
      .side_lanes = 3,
      .side_cap = 0,
      .pf_dec_chunk = 256,
      .kv8 = true,
      .spec_constrained = true,
      .pcache_dir = mtl::tree_root() + "/pcache_ink",
      .pcache_gb = 20.0,
      .pcache_free_gb = 15.0,
  });
  return c;
}

static dankattn::sched::Inbox& inbox_state();

// Persistent SSD prefix cache for Lane 0 (shared AsyncCache: atomic .tmp writes, pack fingerprint, LRU + free-disk
// guard, and non-blocking background save/load while side lanes decode).
// Env: INK_PCACHE=<dir> (default <tree>/pcache_ink, 0 = off), INK_PCACHE_GB (default 20), INK_PCACHE_FREE_GB (default 15).
struct PrefixCache : dankattn::pcache::AsyncCache {
  static constexpr uint32_t PC_MIN = 2048, PC_GAIN = 1024;
  ink2::Model::PrefixLoad load_res;

  static void notify_inbox() {
    { std::lock_guard<std::mutex> g(inbox_state().mu); }
    inbox_state().notify_all();
  }

  void init(const ink2::Model& m, const std::string& def) {
    const auto& c = serve_cfg();
    const std::string dir = c.pcache_set ? c.pcache_dir : def;
    AsyncCache::init("inkling2", ".inkp", dir,
                     size_t(c.pcache_gb * 1e9),
                     size_t(c.pcache_free_gb * 1e9),
                     PC_MIN, PC_GAIN,
                     [&](const std::string& p, Entry& en) {
                       if (!ink2::Model::prefix_tokens(p, m.fingerprint, en.toks, &en.bytes)) return false;
                       en.floor = uint32_t(en.toks.size());
                       return true;
                     });
  }

  bool save(ink2::Model& m, const std::vector<uint32_t>& hist, const std::string& protect = "", bool async = false) {
    if (!on) return false;
    auto snap = std::make_shared<ink2::Model::PrefixSnap>(m.snapshot_prefix(0, hist));
    if (snap->pos < PC_MIN || snap->fork_pos != 0 || snap->history.size() < snap->pos) return false;
    const size_t need = size_t(snap->pos) * 22000u + (size_t(190) << 20);
    return AsyncCache::start_save(
        snap->pos, snap->history, need, protect, async, notify_inbox,
        [&m, snap](const std::string& p, double* ms, size_t* bytes, uint32_t* floor) {
          if (floor) *floor = snap->pos;
          return m.save_prefix_snap(*snap, p, ms, bytes);
        });
  }

  bool start_load(ink2::Model& m, const std::string& path, std::vector<uint32_t>& hist0,
                  uint32_t rid, uint32_t c0, bool async) {
    // apply_prefix_load only replaces history on success.
    hist0.clear();
    auto target = std::make_shared<ink2::Model::PrefixSnap>(m.snapshot_prefix(0, {}));
    load_res = ink2::Model::PrefixLoad{};
    return AsyncCache::start_load(
        path, rid, c0, async, notify_inbox,
        [this, &m, target](const std::string& p) { m.load_prefix_into(*target, p, load_res); },
        [this, &m, &hist0](double* ms) -> uint32_t {
          if (ms) *ms = load_res.ms;
          return m.apply_prefix_load(0, std::move(load_res), &hist0);
        });
  }

  uint32_t finish_load(ink2::Model& m, std::vector<uint32_t>& hist0) {
    return AsyncCache::finish_load([this, &m, &hist0](double* ms) -> uint32_t {
      if (ms) *ms = load_res.ms;
      return m.apply_prefix_load(0, std::move(load_res), &hist0);
    });
  }

  uint32_t restore(ink2::Model& m, int idx, std::vector<uint32_t>& hist0, uint32_t rid, uint32_t c0) {
    if (idx < 0 || idx >= int(ents.size())) return 0;
    start_load(m, ents[idx].path, hist0, rid, c0, /*async=*/false);
    return m.pos;
  }
};

static PrefixCache& pcache() { static PrefixCache p; return p; }

using dankattn::proto::CAND_SEP;
using dankattn::proto::END;
using dankattn::proto::ERR;
using dankattn::proto::READY;
using dankattn::sched::Req;
using dankattn::sched::ReqP;

static dankattn::sched::Inbox& inbox_state() { static dankattn::sched::Inbox in; return in; }
static dankattn::GpuSampler& gpu_sampler() { static dankattn::GpuSampler gs; return gs; }

void put(uint32_t rid, uint32_t w) { dankattn::proto::put(rid, w, false); }
void error(uint32_t rid, const std::string& msg) {
  dankattn::proto::send_err(rid, msg);
  fprintf(stderr, "inkling2: rid %u refused: %s\n", rid, msg.c_str());
}

// Unified lookup wrapper dispatching to 3-gram Lookup (default) or Suffix Automaton (DANKATTN_SAM / INK_SAM=1).
struct InkLookup {
  static constexpr uint32_t NONE = dankattn::lookup::Lookup::NONE;
  static constexpr uint32_t MAXLEN = dankattn::lookup::Lookup::MAXLEN;
  static constexpr uint32_t NB = dankattn::lookup::Lookup::NB;
  dankattn::lookup::Lookup lk3;
  dankattn::SamLookup sam;
  double rate[NB] = {0.30, 0.50, 0.70, 0.85};
  void sync(const std::vector<uint32_t>& hist, bool check) {
    if (serve_cfg().sam_lookup) sam.sync(hist, check);
    else lk3.sync(hist, check);
  }
  uint32_t find(const std::vector<uint32_t>& hist, const std::vector<uint32_t>& tail, uint32_t* len) const {
    return serve_cfg().sam_lookup ? sam.find(hist, tail, len) : lk3.find(hist, tail, len);
  }
};

struct Active {
  std::vector<uint32_t> drafts;
  ink2::LookupProp proposal;
  ReqP q;
  int lane = -1;
  std::chrono::steady_clock::time_point t0;
  std::vector<uint32_t> rest;  // prompt tokens still to prefill
  size_t pref_off = 0;
  uint32_t reused = 0;
  double pms = 0.0;
  uint32_t b = 0;  // next token to emit (sampled, not yet fed)
  bool prefilling = true, spec = false, thinking = false, length = false, looped = false;
  uint32_t nthink = 0, n = 0, rounds = 0, accepted = 0;
  std::unique_ptr<InkLookup> lk;
  dankattn::sched::LoopGuard guard;
  dankattn::BurstEdit burst;
  dankattn::BurstEdit::Match burst_m;
  uint32_t burst_prop = 0;
  bool is_stop(const ink2::Model& m, uint32_t t) const {
    return dankattn::sched::is_stop_token(m.eos, *q, t);
  }
};

// Tokens each lane has processed (its KV / sconv state covers exactly these, pos == size()).
static std::vector<std::vector<uint32_t>>& lane_hist() {
  static std::vector<std::vector<uint32_t>> h;
  return h;
}
// Per lane: sconv states right after its last prefill, at position pos.
struct Ckpt {
  uint32_t pos = 0;
  std::vector<uint8_t> conv;
};
static std::vector<Ckpt>& lane_ckpt() {
  static std::vector<Ckpt> c;
  return c;
}

// Leave the same verify headroom as emit_tok, including on a split-KV side lane.
static uint32_t lane_limit(const ink2::Model& m, const Active& a) {
  const uint64_t end = uint64_t(m.lane_fork_pos(a.lane)) + m.lane_global_cap(a.lane);
  const uint32_t cap = uint32_t(std::min<uint64_t>(m.cap, end));
  return cap > ink2::MAXM ? cap - ink2::MAXM : 0;
}

static bool emit_tok(ink2::Model& m, Active& a, uint32_t t, bool announced = false) {
  if (!announced && a.q->cancel.load()) return true;
  put(a.q->rid, t);
  a.n++;
  a.q->account_thinking(t, a.thinking, a.nthink);
  if (a.is_stop(m, t)) return true;
  if (a.guard.push(t, serve_cfg().loop_guard)) { a.looped = true; a.length = true; return true; }
  if (a.n >= a.q->max_new || m.lane_pos(a.lane) + 1 >= lane_limit(m, a)) {
    a.length = true;
    return true;
  }
  return a.q->cancel.load();
}

static void finish_active(Active& a, std::vector<bool>& busy) {
  if (a.burst.burst_chunks > 0)
    dankattn::proto::send_burst_stats(a.q->rid, a.burst.burst_tokens, a.burst.burst_chunks, a.burst.burst_rollbacks);
  char sb[192] = "";
  if (a.spec && a.rounds)
    snprintf(sb, sizeof sb, " spec %u rounds, %.2f tok/round%s", a.rounds, double(a.accepted) / a.rounds,
             a.looped ? " [loop-guard]" : "");
  else if (a.looped)
    snprintf(sb, sizeof sb, " [loop-guard]");
  dankattn::sched::finish_request(inbox_state(), *a.q, a.reused, a.n, a.rounds, a.accepted, a.length, a.pms, a.t0,
                                  "inkling2", "lane", a.lane, sb);
  if (a.lane >= 0) busy[a.lane] = false;
}

// Highest fork_pos among currently active side lanes reading Lane 0's global KV.
// Lane 0 must not reset or rewind below this floor while any such side lane is busy.
static uint32_t active_fork_floor(const ink2::Model& m, const std::vector<bool>& busy) {
  uint32_t fl = 0;
  for (int i = 1; i < int(busy.size()); i++) {
    if (busy[i] && m.lane_fork_src(i) == 0) fl = std::max(fl, m.lane_fork_pos(i));
  }
  return fl;
}

// Clear any idle side lane whose forked prefix in Lane 0 is about to be overwritten.
static void invalidate_stale_forks(ink2::Model& m, const std::vector<bool>& busy, uint32_t new_pos0) {
  auto& H = lane_hist();
  auto& CK = lane_ckpt();
  for (int i = 1; i < int(busy.size()); i++) {
    if (!busy[i] && m.lane_fork_src(i) == 0 && m.lane_fork_pos(i) > new_pos0) {
      m.clear_lane_fork(i);
      H[i].clear();
      CK[i] = {};
    }
  }
}

// Longest free-lane reuse: a lane whose processed tokens are a strict prefix of ids. Ties and no reuse prefer
// the lane with the least to lose (shortest history), so a long conversation stays resumable.
// When Lane 0 holds a matching prefix (live h0 or rewindable ck0) and is busy (or a side lane gives strictly
// better reuse), an idle side lane can Split-KV fork from Lane 0 if the suffix fits its side cap.
// fork_mode: 0 = direct, 1 = fork_lane(0, ln) at h0.size(), 2 = fork_lane_at(0, ln, ck0.pos, ck0.conv).
static int pick_lane(const ink2::Model& m, const std::vector<uint32_t>& ids, const std::vector<bool>& busy,
                     uint32_t* reuse, bool* rewind, int* fork_mode) {
  int best = -1;
  uint32_t bc = 0;
  size_t bl = 0;
  bool brw = false;
  int bfm = 0;
  auto& H = lane_hist();
  auto& CK = lane_ckpt();
  const uint32_t floor0 = active_fork_floor(m, busy);

  for (int i = 0; i < int(busy.size()); i++) {
    if (busy[i]) continue;
    const auto& h = H[i];
    const auto& ck = CK[i];
    const uint32_t fpos = (m.lane_fork_src(i) == 0) ? m.lane_fork_pos(i) : 0u;
    uint32_t c = 0;
    bool rw = false;
    if (!h.empty() && h.size() < ids.size() && std::equal(h.begin(), h.end(), ids.begin())) {
      c = uint32_t(h.size());
    } else if (ck.pos > 0 && ck.pos >= fpos && ck.pos < ids.size() && ck.pos <= h.size() &&
               h.size() - ck.pos <= m.rewind_slack() &&
               std::equal(h.begin(), h.begin() + ck.pos, ids.begin())) {
      c = ck.pos;
      rw = true;
    }
    if (i == 0 && floor0 > 0 && c < floor0) continue;  // protect active forked side lanes
    const uint32_t eff_used = (c > 0 && fpos > 0) ? uint32_t(ids.size() - fpos) : uint32_t(ids.size());
    if (eff_used + ink2::MAXM + 1u >= m.lane_global_cap(i)) continue;
    if (best < 0 || c > bc || (c == bc && h.size() < bl)) {
      best = i; bc = c; bl = h.size(); brw = rw; bfm = 0;
    }
  }

  // Split-KV fork from Lane 0 -> an idle side lane (works even while Lane 0 is busy decoding!)
  static const bool allow_splitkv = !(getenv("INK_SPLITKV_SERVE") && atoi(getenv("INK_SPLITKV_SERVE")) == 0);
  // loading may already be false before finish_load publishes the metadata.
  if (allow_splitkv && !pcache().load_th.joinable() && busy.size() > 1 && ids.size() + ink2::MAXM + 1u < m.cap) {
    const auto& h0 = H[0];
    const auto& ck0 = CK[0];
    uint32_t fc = 0;
    int fm = 0;
    if (h0.size() >= 64u && h0.size() < ids.size() && std::equal(h0.begin(), h0.end(), ids.begin())) {
      fc = uint32_t(h0.size());
      fm = 1;
    } else if (ck0.pos >= 64u && ck0.pos < ids.size() && ck0.pos <= h0.size() &&
               h0.size() - ck0.pos <= m.rewind_slack() &&
               std::equal(h0.begin(), h0.begin() + ck0.pos, ids.begin())) {
      fc = ck0.pos;
      fm = 2;
    }
    if (fc > 0 && (best < 0 || fc > bc)) {
      const uint32_t suffix_len = uint32_t(ids.size() - fc);
      int fk = -1;
      size_t fkl = 0;
      for (int i = 1; i < int(busy.size()); i++) {
        if (busy[i]) continue;
        if (suffix_len + ink2::MAXM + 1u >= m.lane_global_cap(i)) continue;
        if (fk < 0 || H[i].size() < fkl) { fk = i; fkl = H[i].size(); }
      }
      if (fk >= 0) {
        best = fk; bc = fc; brw = false; bfm = fm;
      }
    }
  }

  *reuse = bc;
  *rewind = brw;
  *fork_mode = bfm;
  return best;
}

// A joint step keeps all its logits until the next model dispatch. Resolve
// truncated draws while those rows are live, using each lane's own seed.
// Nonfinite confidence also indicates a row needing finite-only sampling.
static uint32_t checked_draw(ink2::Model& m, Req& q, int lane, uint32_t row, uint32_t pos, uint32_t native) {
  const auto& sp = lane == m.active_lane ? m.samp : m.lanes_[lane].samp;
  const bool truncated = sp.temp > 0 && (sp.top_k || (sp.top_p > 0 && sp.top_p < 1));
  const bool finite = row < m.last_conf.size() && std::isfinite(m.last_conf[row]);
  if (!truncated && finite && native < m.vocab_valid) return native;
  if (!finite && row < m.last_conf.size()) m.last_conf[row] = 0.0f;
  Req draw;
  draw.input_row_rng = true;
  draw.temp = sp.temp;
  draw.top_k = sp.top_k;
  draw.top_p = sp.top_p;
  draw.min_p = sp.min_p;
  draw.seed = sp.seed;
  float lp;
  std::vector<std::pair<uint32_t, float>> tops;
  const auto t = dankattn::sched::sample_row_exact(
      draw, gpu_sampler(), m.C, m.b_logits, size_t(row) * m.vocab_pad * sizeof(float),
      m.vocab_valid, nullptr, 0.0f, pos, lp, tops, &m.mtl4);
  if (draw.failure) {
    q.failure = draw.failure;
    q.cancel = true;
  }
  return t;
}

static std::pair<uint32_t, uint32_t> verify_draws(
    ink2::Model& m, Req& q, int lane, uint32_t row, const std::vector<uint32_t>& inputs,
    const std::vector<uint32_t>& native) {
  const uint32_t p0 = m.lane_pos(lane) - uint32_t(inputs.size());
  uint32_t acc = 0;
  while (!q.cancel) {
    const uint32_t t = checked_draw(m, q, lane, row + acc, p0 + acc + 1u, native[row + acc]);
    if (acc + 1u == inputs.size() || t != inputs[acc + 1u] || dankattn::sched::is_stop_token(m.eos, q, t))
      return {acc, t};
    ++acc;
  }
  return {0, UINT32_MAX};
}

static void run_fpr(ink2::Model& m, const ReqP& q, uint32_t n_lanes, uint32_t draft_k, float draft_cut, bool use_lookup) {
  const auto t0 = std::chrono::steady_clock::now();
  const uint32_t K = std::max(2u, std::min(q->grp0 ? q->grp0 : n_lanes, n_lanes));
  const uint32_t Q = (q->grp1 == 0u) ? K : std::max(1u, std::min(q->grp1, K));
  const uint32_t mode = q->grp2 & 0xFu;        // 0 = select, 1 = candidates
  const uint32_t prune_lvl = (q->grp2 >> 4) & 0xFu;
  const bool spec = (q->flags & 1) && m.has_mtp;
  auto is_stop = [&](uint32_t t) {
    return t == m.eos || std::find(q->stops.begin(), q->stops.end(), t) != q->stops.end();
  };

  if (mode == 2u) {
    for (uint32_t k = 0; k < K && k < q->fpr_suffixes.size(); ++k) {
      const size_t suffix = q->fpr_suffixes[k].size();
      const size_t used = suffix + (k ? 0 : q->ids.size());
      if (q->ids.size() + suffix + ink2::MAXM >= m.cap || used + ink2::MAXM >= m.lane_global_cap(int(k))) {
        error(q->rid, "FPR section exceeds lane capacity");
        inbox_state().forget(q->rid);
        return;
      }
    }
  }

  // Stage 0: Prefill once on Lane 0 (with full prefix reuse / rewind!)
  m.use_lane(0);
  auto& h0 = lane_hist()[0];
  auto& ck0 = lane_ckpt()[0];
  uint32_t reuse = 0;
  bool rw = false;
  if (!h0.empty() && h0.size() < q->ids.size() && std::equal(h0.begin(), h0.end(), q->ids.begin())) {
    reuse = uint32_t(h0.size());
  } else if (ck0.pos > 0 && ck0.pos < q->ids.size() && ck0.pos <= h0.size() &&
             ck0.pos <= m.pos && m.pos - ck0.pos <= m.rewind_slack() &&
             std::equal(h0.begin(), h0.begin() + ck0.pos, q->ids.begin())) {
    reuse = ck0.pos;
    rw = true;
  }
  if (pcache().on) {
    uint32_t dkeep = 0;
    std::string dpath;
    const int di = pcache().best(q->ids, &dkeep, &dpath);
    const bool want_disk = (di >= 0 && dkeep > reuse + PrefixCache::PC_GAIN);
    if (reuse == 0 || want_disk) {
      pcache().save(m, h0, want_disk ? dpath : "");
    }
    if (want_disk) {
      invalidate_stale_forks(m, std::vector<bool>(n_lanes, false), 0u);
      ck0 = {};
      reuse = pcache().restore(m, di, h0, q->rid, reuse);
      rw = false;
    }
  }
  if (reuse == 0) { m.reset(); h0.clear(); ck0 = {}; }
  else if (rw) { m.rewind(reuse, ck0.conv); h0.resize(reuse); }

  ink2::Model::Samp base_sp;
  base_sp.temp = q->temp > 0 ? q->temp : 0.0f;
  base_sp.top_p = (q->top_p > 0.0f && q->top_p <= 1.0f) ? q->top_p : 1.0f;
  base_sp.top_k = q->top_k;
  base_sp.min_p = q->min_p >= 0.0f ? q->min_p : 0.0f;
  base_sp.seed = q->seed;
  m.samp = base_sp;

  double pms = 0.0;
  uint32_t b0 = 0;
  float conf0 = 0.0f;
  for (size_t i = reuse; i < q->ids.size(); i += ink2::MP) {
    if (q->cancel.load()) break;
    std::vector<uint32_t> c(q->ids.begin() + long(i), q->ids.begin() + long(std::min(q->ids.size(), i + ink2::MP)));
    double g = 0;
    b0 = m.step(c, &g).back();
    if (i + c.size() == q->ids.size()) {
      const uint32_t row = c.size() > ink2::MAXM ? 0u : uint32_t(c.size()) - 1u;
      b0 = checked_draw(m, *q, 0, row, m.pos, b0);
    }
    conf0 = m.last_conf.empty() ? 0.0f : m.last_conf.back();
    pms += g;
    if (m.has_mtp) m.mtp_commit(uint32_t(c.size()));
    h0.insert(h0.end(), c.begin(), c.end());
  }
  if (q->cancel.load()) {
    const float wall = std::chrono::duration<float>(std::chrono::steady_clock::now() - t0).count() * 1e3f;
    dankattn::sched::send_result(*q, reuse, 0u, 0u, 0u, false, float(pms), wall);
    inbox_state().forget(q->rid);
    return;
  }

  const uint32_t fork_pos = m.pos;
  ck0.pos = fork_pos;
  m.save_conv(ck0.conv);

  // Zero-copy Split-KV fork from Lane 0 -> Lanes 1..K-1
  for (uint32_t k = 1; k < K; k++) {
    m.fork_lane(0, int(k));
    ink2::Model::Samp spk = base_sp;
    if (mode != 2u && spk.temp <= 0.0f) { spk.temp = 0.8f; if (spk.min_p <= 0.0f) spk.min_p = 0.02f; }
    spk.seed = q->seed + k;
    m.lanes_[k].samp = spk;
    lane_hist()[k] = h0;
  }

  struct FprLane {
    int lane = 0;
    uint32_t b = 0;
    float b_conf = 0.0f;
    std::vector<uint32_t> toks;
    std::vector<float> confs;
    bool done = false, pruned = false, length = false;
    uint32_t rounds = 0, accepted = 0;
    std::unique_ptr<InkLookup> lk;
  };
  std::vector<FprLane> fls(K);
  for (uint32_t k = 0; k < K; k++) {
    fls[k].lane = int(k);
    fls[k].b = b0;
    fls[k].b_conf = conf0;
    fls[k].lk = std::make_unique<InkLookup>();
  }

  // Mode 2 (Parallel Section Fill): batch all K lanes' short section prompts via step_lanes() + mtp_commit_lanes()!
  if (mode == 2u) {
    std::vector<size_t> soff(K, 0);
    for (;;) {
      std::vector<std::pair<int, std::vector<uint32_t>>> batches;
      std::vector<uint32_t> bk;
      uint32_t rem_budget = ink2::MAXM;
      for (uint32_t k = 0; k < K && rem_budget > 0u; k++) {
        if (k >= q->fpr_suffixes.size() || soff[k] >= q->fpr_suffixes[k].size()) continue;
        const size_t rem = q->fpr_suffixes[k].size() - soff[k];
        const uint32_t take = uint32_t(std::min<size_t>(rem, rem_budget));
        std::vector<uint32_t> c(q->fpr_suffixes[k].begin() + long(soff[k]),
                                q->fpr_suffixes[k].begin() + long(soff[k] + take));
        soff[k] += take;
        rem_budget -= take;
        batches.push_back({int(k), std::move(c)});
        bk.push_back(k);
      }
      if (batches.empty() || q->cancel) break;
      double g = 0;
      auto out = m.step_lanes(batches, &g);
      pms += g;
      std::vector<ink2::Model::MtpCommitReq> creqs;
      uint32_t r0 = 0;
      for (size_t j = 0; j < batches.size(); j++) {
        const uint32_t k = bk[j];
        const auto& c = batches[j].second;
        const uint32_t mrows = uint32_t(c.size());
        const uint32_t row = r0 + mrows - 1u;
        if (soff[k] == q->fpr_suffixes[k].size())
          fls[k].b = checked_draw(m, *q, int(k), row, m.lane_pos(int(k)), out[row]);
        fls[k].b_conf = (r0 + mrows - 1u < m.last_conf.size()) ? m.last_conf[r0 + mrows - 1u] : 0.0f;
        if (m.has_mtp) creqs.push_back({int(k), r0, mrows});
        auto& hk = lane_hist()[k];
        hk.insert(hk.end(), c.begin(), c.end());
        r0 += mrows;
      }
      if (m.has_mtp && !creqs.empty()) m.mtp_commit_lanes(creqs, r0);
    }
    m.use_lane(0);
  }

  uint32_t n_emit = 0;
  uint32_t next_flush = 1u;  // for mode == 2: lane 0 streams live, lanes 1..K-1 flush in order as soon as ready
  if (mode == 2u && !q->cancel) {
    const float zf = 0.0f; const uint32_t zu = 0u;
    put(q->rid, CAND_SEP);
    fwrite(&zf, 4, 1, stdout);
    fwrite(&zu, 4, 1, stdout);
    fflush(stdout);
  }

  auto push_tok = [&](FprLane& fl, uint32_t t, float cf) -> bool {
    fl.toks.push_back(t);
    fl.confs.push_back(cf);
    if (mode == 2u && fl.lane == 0) {
      put(q->rid, t);
      n_emit++;
    }
    if (is_stop(t)) { fl.done = true; return true; }
    const uint32_t lcap = m.lane_global_cap(fl.lane);
    const uint32_t used = (fl.lane == 0) ? m.lane_pos(0) : (m.lane_pos(fl.lane) - fork_pos);
    if (fl.toks.size() >= q->max_new || m.lane_pos(fl.lane) + ink2::MAXM + 1u >= m.cap ||
        used + ink2::MAXM + 1u >= lcap) {
      fl.length = true;
      fl.done = true;
      return true;
    }
    return false;
  };

  auto flush_ready_sections = [&]() {
    if (mode != 2u || !fls[0].done) return;
    while (next_flush < K && fls[next_flush].done) {
      const auto& fl = fls[next_flush];
      const float tc = 0.0f;
      const uint32_t cf = fl.length ? 1u : 0u;
      put(q->rid, CAND_SEP);
      fwrite(&tc, 4, 1, stdout);
      fwrite(&cf, 4, 1, stdout);
      for (uint32_t t : fl.toks) { put(q->rid, t); n_emit++; }
      next_flush++;
    }
  };

  uint32_t n_finished = 0, n_pruned = 0;
  uint32_t tot_rounds = 0, tot_acc = 0;

  // Stage 1: Parallel Exploration + Online DeepConf Pruning + Quorum
  while (n_finished < Q && !q->cancel.load()) {
    std::vector<uint32_t> step_idx;
    for (uint32_t k = 0; k < K; k++) {
      if (fls[k].done || fls[k].pruned) continue;
      if (push_tok(fls[k], fls[k].b, fls[k].b_conf)) n_finished++;
      else step_idx.push_back(k);
    }
    if (n_finished >= Q || step_idx.empty()) break;

    const uint32_t budget = std::max(1u, ink2::MAXM / uint32_t(step_idx.size()));
    const uint32_t cmax = budget > 1u ? (budget - 1u) : 0u;
    std::vector<std::vector<uint32_t>> lane_drafts(step_idx.size());
    std::vector<ink2::LookupProp> lprops(step_idx.size());
    std::vector<ink2::Model::MtpDraftReq> dreqs;
    std::vector<size_t> dreq_map;
    for (size_t j = 0; j < step_idx.size(); j++) {
      FprLane& fl = fls[step_idx[j]];
      auto& h = lane_hist()[fl.lane];
      if (spec && cmax > 0u) {
        lprops[j] = ink2::lookup_prepare(*fl.lk, h, fl.b, cmax, use_lookup);
        if (lprops[j].lk_only) {
          lane_drafts[j] = ink2::lookup_merge(*fl.lk, h, lprops[j], {}, {}, cmax, draft_cut, m.big_gpu, uint32_t(step_idx.size()));
        } else {
          dreqs.push_back({fl.lane, fl.b});
          dreq_map.push_back(j);
        }
      }
    }
    if (!dreqs.empty()) {
      std::vector<std::vector<uint32_t>> d_out;
      std::vector<std::vector<float>> d_probs;
      m.draft_lanes(dreqs, std::min(draft_k, cmax), d_out, &d_probs);
      for (size_t di = 0; di < dreqs.size(); di++) {
        const size_t j = dreq_map[di];
        FprLane& fl = fls[step_idx[j]];
        lane_drafts[j] = ink2::lookup_merge(*fl.lk, lane_hist()[fl.lane], lprops[j], d_out[di], d_probs[di],
                                            cmax, draft_cut, m.big_gpu, uint32_t(step_idx.size()));
      }
    }
    std::vector<std::pair<int, std::vector<uint32_t>>> batches;
    for (size_t j = 0; j < step_idx.size(); j++) {
      FprLane& fl = fls[step_idx[j]];
      std::vector<uint32_t> v{fl.b};
      v.insert(v.end(), lane_drafts[j].begin(), lane_drafts[j].end());
      batches.push_back({fl.lane, std::move(v)});
    }
    const auto out = m.step_lanes(batches);

    uint32_t r0 = 0;
    std::vector<ink2::Model::MtpCommitReq> creqs;
    for (size_t j = 0; j < step_idx.size(); j++) {
      FprLane& fl = fls[step_idx[j]];
      const auto& v = batches[j].second;
      const uint32_t mrows = uint32_t(v.size());
      const auto [acc, next] = verify_draws(m, *q, fl.lane, r0, v, out);
      if (spec) ink2::lookup_update(*fl.lk, lprops[j], acc);
      bool stop = false;
      uint32_t emitted = 0;
      while (emitted < acc && !stop && !q->cancel) {
        const float cf = (r0 + emitted < m.last_conf.size()) ? m.last_conf[r0 + emitted] : 0.0f;
        stop = push_tok(fl, v[1u + emitted], cf);
        emitted++;
      }
      const uint32_t keep = 1u + emitted;
      m.use_lane(fl.lane);
      m.rollback(keep, mrows);
      if (m.has_mtp) creqs.push_back({fl.lane, r0, keep});
      auto& h = lane_hist()[fl.lane];
      h.insert(h.end(), v.begin(), v.begin() + keep);
      fl.b = next;
      fl.b_conf = (r0 + keep - 1u < m.last_conf.size()) ? m.last_conf[r0 + keep - 1u] : 0.0f;
      fl.rounds++;
      fl.accepted += keep;
      tot_rounds++;
      tot_acc += keep;
      if (stop) n_finished++;
      r0 += mrows;
    }
    if (m.has_mtp && !creqs.empty()) m.mtp_commit_lanes(creqs, r0);
    if (mode == 2u && !q->cancel) {
      flush_ready_sections();
      fflush(stdout);
    }

    // Online DeepConf confidence pruning (drop clearly spiraling lanes early when n_alive > remaining needed)
    if (prune_lvl > 0u) {
      std::vector<std::pair<float, uint32_t>> alive_sc;
      uint32_t min_len = 0xFFFFFFFFu;
      for (uint32_t k = 0; k < K; k++) {
        if (fls[k].done || fls[k].pruned) continue;
        min_len = std::min(min_len, uint32_t(fls[k].confs.size()));
        const size_t n = fls[k].confs.size();
        const size_t w = std::min<size_t>(n, 64u);
        float s = 0.0f;
        for (size_t i = n - w; i < n; i++) s += fls[k].confs[i];
        alive_sc.push_back({w ? s / float(w) : 0.0f, k});
      }
      const uint32_t need = (Q > n_finished) ? (Q - n_finished) : 0u;
      if (min_len >= 128u && alive_sc.size() > need && alive_sc.size() >= 2u) {
        std::sort(alive_sc.begin(), alive_sc.end());
        const float med = alive_sc[alive_sc.size() / 2].first;
        const float thr = (prune_lvl == 1u ? 0.72f : 0.82f) * med;
        if (alive_sc[0].first < thr) {
          fls[alive_sc[0].second].pruned = true;
          n_pruned++;
        }
      }
    }
  }

  // Stage 2: Resolve
  auto tail_conf = [](const FprLane& fl) {
    const size_t n = fl.confs.size();
    const size_t w = std::min<size_t>(n, 128u);
    if (w == 0) return 0.0f;
    double s = 0.0;
    for (size_t i = n - w; i < n; i++) s += fl.confs[i];
    return float(s / double(w));
  };

  std::vector<uint32_t> cands;
  if (mode == 2u) {
    for (uint32_t k = 0; k < K; k++) cands.push_back(k);  // exact section order 0..K-1
  } else {
    for (uint32_t k = 0; k < K; k++) if (fls[k].done && !fls[k].pruned) cands.push_back(k);
    if (cands.empty()) {
      for (uint32_t k = 0; k < K; k++) if (!fls[k].pruned) cands.push_back(k);
    }
    if (cands.empty()) cands.push_back(0u);
  }

  auto restore_fork = [&] {
    m.use_lane(0);
    if (fork_pos <= m.pos && m.pos - fork_pos <= m.rewind_slack()) {
      m.rewind(fork_pos, ck0.conv);
      h0 = q->ids;
    } else {
      // The ring has overwritten the prefix. Rebuild on the next admission.
      m.reset();
      h0.clear();
      ck0 = {};
    }
  };
  bool out_len = false;
  int win_lane = int(cands[0]);
  float win_conf = 0.0f;

  if (q->cancel.load()) {
    restore_fork();
  } else if (mode == 2u) {
    // Flush any remaining buffered sections in order 1..K-1 (lane 0 was streamed live!)
    while (next_flush < K) {
      const auto& fl = fls[next_flush];
      const float tc = tail_conf(fl);
      const uint32_t cf = fl.length ? 1u : 0u;
      put(q->rid, CAND_SEP);
      fwrite(&tc, 4, 1, stdout);
      fwrite(&cf, 4, 1, stdout);
      for (uint32_t t : fl.toks) { put(q->rid, t); n_emit++; }
      next_flush++;
    }
    restore_fork();
  } else if (mode == 0u) {
    // Mode 0: in-engine Self-Certainty + Consensus selection
    auto tail_sig = [&](const FprLane& fl) {
      std::vector<uint32_t> sig;
      for (uint32_t t : fl.toks) if (!is_stop(t)) sig.push_back(t);
      if (sig.size() > 48u) sig.erase(sig.begin(), sig.end() - 48);
      return sig;
    };
    std::vector<std::vector<uint32_t>> sigs;
    for (uint32_t k : cands) sigs.push_back(tail_sig(fls[k]));
    float best_sc = -1e30f;
    size_t best_i = 0;
    for (size_t i = 0; i < cands.size(); i++) {
      const auto& fl = fls[cands[i]];
      const float tc = tail_conf(fl);
      uint32_t peers = 0;
      for (size_t j = 0; j < cands.size(); j++)
        if (j != i && !sigs[i].empty() && sigs[i] == sigs[j]) peers++;
      const float sc = tc + 0.5f * float(peers) - (fl.length ? 10.0f : 0.0f);
      if (sc > best_sc) { best_sc = sc; best_i = i; win_conf = tc; }
    }
    const auto& win = fls[cands[best_i]];
    win_lane = win.lane;
    out_len = win.length;
    for (uint32_t t : win.toks) { put(q->rid, t); n_emit++; }
    if (win.lane != 0) {
      m.promote_lane(win.lane, 0);
      lane_hist()[0] = lane_hist()[win.lane];
    }
    m.use_lane(0);
  } else {
    // Mode 1: emit all surviving candidates separated by CAND_SEP, rewind Lane 0 to fork_pos for zero-prefill judge/synth!
    for (uint32_t k : cands) {
      const auto& fl = fls[k];
      const float tc = tail_conf(fl);
      const uint32_t cf = fl.length ? 1u : 0u;
      put(q->rid, CAND_SEP);
      fwrite(&tc, 4, 1, stdout);
      fwrite(&cf, 4, 1, stdout);
      for (uint32_t t : fl.toks) { put(q->rid, t); n_emit++; }
    }
    restore_fork();
  }

  for (uint32_t k = 1; k < n_lanes; k++) {
    m.clear_lane_fork(int(k));
    lane_hist()[k].clear();
    lane_ckpt()[k] = {};
  }
  const float wall = std::chrono::duration<float>(std::chrono::steady_clock::now() - t0).count() * 1e3f;
  dankattn::sched::send_result(*q, reuse, n_emit, tot_rounds, tot_acc, out_len, float(pms), wall);
  fprintf(stderr, "inkling2: rid %u FPR(%s) K=%u Q=%u pruned=%u prompt %zu (reused %u, prefill %.0f ms) emit %u (agg %u) in %.0f ms (win=L%d sc=%.2f)\n",
          q->rid, mode == 0u ? "select" : (mode == 2u ? "fast" : "cands"), K, Q, n_pruned, q->ids.size(), reuse, pms, n_emit, tot_acc, wall, win_lane, win_conf);
  inbox_state().forget(q->rid);
}

static void admit_requests(ink2::Model& m, std::vector<Active>& active, std::vector<bool>& busy,
                           uint32_t n_lanes, uint32_t draft_k, float draft_cut, bool use_lookup) {
  auto& in = inbox_state();
  for (;;) {
    ReqP q;
    {
      std::lock_guard<std::mutex> g(in.mu);
      if (in.queue.empty()) return;
      if (in.queue.front()->flags & 2) {
        if (!active.empty() || busy[0]) return;  // FPR also needs exclusive cache access
      } else {
        if (std::find(busy.begin(), busy.end(), false) == busy.end()) return;
      }
      q = in.queue.front();
      in.queue.pop_front();
    }
    std::string why;
    if (q->cancel.load()) why = "";
    else if ((q->flags & 2) && n_lanes < 2) why = "inkling2: FPR requires at least two lanes";
    else if (q->flags & dankattn::proto::FLAG_MONGREL_KV) why = "inkling2: MongrelKV is not supported by this engine";
    else if (q->flags & 32) why = "inkling2: image input is not supported by this engine";
    else if (q->ids.empty()) why = "empty prompt";
    else if (std::string bad = dankattn::proto::bad_token_ids(*q, m.vocab_valid); !bad.empty()) why = std::move(bad);
    else if (q->ids.size() + ink2::MAXM + 1 >= m.cap)
      why = "prompt of " + std::to_string(q->ids.size()) + " tokens exceeds the context capacity of " + std::to_string(m.cap);
    if (q->cancel.load()) {
      dankattn::proto::send_result(*q, 0, 0, 0, 0, false, 0, 0);
      in.forget(q->rid);
      continue;
    }
    if (!why.empty()) {
      error(q->rid, why);
      in.forget(q->rid);
      continue;
    }
    if (q->flags & 2) {
      run_fpr(m, q, n_lanes, draft_k, draft_cut, use_lookup);
      continue;
    }
    uint32_t reuse = 0;
    bool rw = false;
    int fork_mode = 0;
    const int ln = pick_lane(m, q->ids, busy, &reuse, &rw, &fork_mode);
    if (ln < 0) {
      in.push_front(q);
      return;
    }
    auto& h = lane_hist()[ln];
    if (fork_mode > 0) {
      const auto& h0 = lane_hist()[0];
      if (fork_mode == 1) {
        m.fork_lane(0, ln);
        h = h0;
      } else {
        m.fork_lane_at(0, ln, reuse, lane_ckpt()[0].conv);
        h.assign(h0.begin(), h0.begin() + reuse);
      }
      lane_ckpt()[ln] = {};
      m.use_lane(ln);
      fprintf(stderr, "inkling2: rid %u lane %d split-kv forked from L0 @ %u (mode=%d, suffix=%zu)\n",
              q->rid, ln, reuse, fork_mode, q->ids.size() - reuse);
    } else {
      m.use_lane(ln);
      if (ln == 0 && pcache().on && active_fork_floor(m, busy) == 0u) {
        uint32_t dkeep = 0;
        std::string dpath;
        const int di = pcache().best(q->ids, &dkeep, &dpath);
        const bool want_disk = (di >= 0 && dkeep > reuse + PrefixCache::PC_GAIN);
        const bool use_async = !active.empty();
        if (reuse == 0 || want_disk) {
          if (pcache().save(m, h, want_disk ? dpath : "", use_async)) {
            busy[0] = true;
            in.push_front(q);
            return;
          }
        }
        if (want_disk) {
          std::string dpath2;
          const int di2 = pcache().best(q->ids, &dkeep, &dpath2);
          if (di2 >= 0) {
            invalidate_stale_forks(m, busy, 0u);
            lane_ckpt()[0] = {};
            if (pcache().start_load(m, dpath2, h, q->rid, reuse, use_async)) {
              busy[0] = true;
              in.push_front(q);
              return;
            }
            reuse = m.pos;  // zero on failed restore
            rw = false;
          }
        }
      }
      if (reuse == 0) {
        if (ln == 0) invalidate_stale_forks(m, busy, 0u);
        m.reset();
        h.clear();
        lane_ckpt()[ln] = {};
      } else if (rw) {
        if (ln == 0) invalidate_stale_forks(m, busy, reuse);
        m.rewind(reuse, lane_ckpt()[ln].conv);
        h.resize(reuse);
      }
    }
    ink2::Model::Samp sp;
    sp.temp = q->temp > 0 ? q->temp : 0.0f;
    sp.top_p = (q->top_p > 0.0f && q->top_p <= 1.0f) ? q->top_p : 1.0f;
    sp.top_k = q->top_k;
    sp.min_p = q->min_p >= 0.0f ? q->min_p : 0.0f;
    sp.seed = q->seed;
    m.samp = sp;
    Active a;
    a.q = q;
    q->input_row_rng = true;
    a.lane = ln;
    a.t0 = std::chrono::steady_clock::now();
    a.reused = reuse;
    a.rest.assign(q->ids.begin() + reuse, q->ids.end());
    const bool spec_constrained = serve_cfg().spec_constrained;
    a.spec = (q->flags & 1) && m.has_mtp && (spec_constrained || !(q->flags & (64u | 128u | 256u)));
    a.thinking = q->start_thinking();
    a.lk = std::make_unique<InkLookup>();
    if (!q->prediction.empty()) a.burst.set_prediction(q->prediction, (q->flags & 1024u) == 0u);
    busy[ln] = true;
    active.push_back(std::move(a));
  }
}

// Feed toks on lane a (prefill chunks or a forced span), committing DSpark context right away
// (b_taps holds this step's rows only until the next step). Returns the token after the last one fed.
static uint32_t feed(ink2::Model& m, Active& a, const std::vector<uint32_t>& toks, double* gpu, size_t& logits_off) {
  m.use_lane(a.lane);
  uint32_t b = 0;
  for (size_t i = 0; i < toks.size(); i += ink2::MP) {
    std::vector<uint32_t> c(toks.begin() + long(i), toks.begin() + long(std::min(toks.size(), i + ink2::MP)));
    double g = 0;
    b = m.step(c, &g).back();
    logits_off = (c.size() > ink2::MAXM ? 0u : c.size() - 1u) * size_t(m.vocab_pad) * sizeof(float);
    if (gpu) *gpu += g;
    if (m.has_mtp) m.mtp_commit(uint32_t(c.size()));
    auto& h = lane_hist()[a.lane];
    h.insert(h.end(), c.begin(), c.end());
  }
  return b;
}

int main(ink2::Model& m) {
  const auto& c = serve_cfg();
  const uint32_t n_lanes = std::max<uint32_t>(1u, std::min<uint32_t>(ink2::MAXM,
      dankattn::env_u_alias("DANKATTN_LANES", "INK_LANES", 4u)));
  const uint32_t side_cap = c.side_cap;
  while (m.lanes_.size() < n_lanes) m.add_lane(side_cap);
  lane_hist().assign(n_lanes, {});
  lane_ckpt().assign(n_lanes, {});
  m.lcd_hist = &lane_hist();  // LoopCD: thinking-block detection starts from each lane's history
  if (m.loopcd)
    fprintf(stderr, "inkling2: LoopCD on (strength %.2f, skip thinking %d, out %d)\n", m.lcd_strength,
            int(m.lcd_skip_think), m.lcd_out);
  const uint32_t draft_k = dankattn::env_u("INK_DRAFT_K", 7u);
  const float draft_cut = float(dankattn::env_f("INK_DRAFT_CUT", 0.50));
  const bool use_lookup = dankattn::env_b("INK_LOOKUP", true);
  const uint32_t pf_dec_chunk = c.pf_dec_chunk;
  pcache().init(m, mtl::tree_root() + "/pcache_ink");
  fprintf(stderr, "inkling2: serving %u lanes (L0=%u, side=%u, rewind slack %u), GPU state %.2f GB, DSpark %s, power %s\n", n_lanes,
          m.cap, side_cap ? side_cap : m.cap, m.rewind_slack(), m.C.allocated / 1e9, m.has_mtp ? "on" : "off",
          ink2::power_mode_name());
  auto& in = inbox_state();
  in.start_reader(dankattn::proto::ReadOpts{.keep_images = false, .parse_fpr_suffixes = true});
  put(0, READY);
  fflush(stdout);

  std::vector<Active> active;
  std::vector<bool> busy(n_lanes, false);

  for (;;) {
    // Release Lane 0 if an async prefix-cache save or load finished (and no Active request owns Lane 0)
    if (busy[0] && !pcache().busy()) {
      bool owned = false;
      for (const auto& a : active) if (a.lane == 0) { owned = true; break; }
      if (!owned) {
        if (pcache().save_th.joinable()) pcache().wait_save();
        if (pcache().load_th.joinable()) {
          pcache().finish_load(m, lane_hist()[0]);
        }
        busy[0] = false;
      }
    }
    admit_requests(m, active, busy, n_lanes, draft_k, draft_cut, use_lookup);
    if (active.empty()) {
      if (!in.wait_for_work([&] { return !pcache().busy(); })) break;
      continue;
    }
    @autoreleasepool {
      for (size_t i = 0; i < active.size();) {
        if (active[i].q->cancel.load()) {
          finish_active(active[i], busy);
          active.erase(active.begin() + long(i));
        } else i++;
      }
      if (active.empty()) continue;

      // 1) One prefill chunk for the first prefilling request (adaptive chunk cap while other lanes decode)
      uint32_t n_decoding = 0;
      for (const auto& a : active) if (!a.prefilling) n_decoding++;
      const uint32_t max_pf = ink2::eco_mode() ? std::min<uint32_t>(ink2::MP, 256u) : ink2::MP;
      const uint32_t chunk = dankattn::sched::adaptive_pf_chunk(max_pf, pf_dec_chunk, ink2::MAXM + 1u, n_decoding);
      for (auto& a : active) {
        if (!a.prefilling) continue;
        const bool need_lg = a.q->exact_lane() || a.thinking;
        const size_t end = std::min(a.rest.size(), a.pref_off + chunk);
        std::vector<uint32_t> c(a.rest.begin() + long(a.pref_off), a.rest.begin() + long(end));
        size_t lg_off = 0;
        a.b = feed(m, a, c, &a.pms, lg_off);
        if (!need_lg && end >= a.rest.size()) {
          const uint32_t row = uint32_t(lg_off / (size_t(m.vocab_pad) * sizeof(float)));
          a.b = checked_draw(m, *a.q, a.lane, row, m.pos, a.b);
        } else if (end >= a.rest.size()) {
          auto emit_ff = [&](uint32_t t) { return emit_tok(m, a, t); };
          auto feed_ff = [&](const std::vector<uint32_t>& ftoks) -> size_t {
            size_t off = 0;
            a.b = feed(m, a, ftoks, nullptr, off);
            return off;
          };
          if (!dankattn::sched::sample_or_jump_forward_gpu(
                  in, *a.q, gpu_sampler(), m.C, m.b_logits, lg_off, m.vocab_valid, 0.0f, m.pos, a.b,
                  emit_ff, feed_ff, lane_limit(m, a), a.length, &m.mtl4)) {
            a.q->cancel = true;
          }
        }
        a.pref_off = end;
        if (a.pref_off >= a.rest.size()) {
          a.prefilling = false;
          a.rest.clear();
          auto& ck = lane_ckpt()[a.lane];
          m.use_lane(a.lane);
          ck.pos = m.pos;
          m.save_conv(ck.conv);
        }
        break;
      }

      const auto dec = in.decoding_lanes(active);
      if (dec.empty()) continue;

      // 3) Emit every decoding lane's pending token; lanes that stop on it leave the round
      std::vector<bool> done(active.size(), false);
      std::vector<size_t> step_idx, lg_idx;
      for (size_t i : dec) {
        if (!active[i].q->control.parked() && emit_tok(m, active[i], active[i].b)) done[i] = true;
        else if (active[i].q->exact_lane() || active[i].thinking) lg_idx.push_back(i);
        else step_idx.push_back(i);
      }
      fflush(stdout);

      // 3b) Constrained-decoding (OPMK/OPFF), logprobs, or penalty lanes:
      //     bit-exact speculative verify (resumable SPEC_PROBE/OPSM) when a.spec is on, else 1-row.
      for (size_t idx : lg_idx) {
        Active& a = active[idx];
        m.use_lane(a.lane);
        const uint32_t tok_in = a.b;
        const uint32_t limit = lane_limit(m, a);
        const uint32_t room = (m.pos + 2u < limit) ? (limit - m.pos - 2u) : 0u;
        const uint32_t cmax = std::min<uint32_t>(ink2::MAXM - 1u, room);
        auto emit_ff = [&](uint32_t t) { return emit_tok(m, a, t); };
        auto feed_ff = [&](const std::vector<uint32_t>& ftoks) -> size_t {
          size_t off = 0;
          a.b = feed(m, a, ftoks, nullptr, off);
          return off;
        };

        const bool resume_row = a.q->control.wait == dankattn::sched::Wait::Row;
        if (resume_row || a.q->forced_token() != UINT32_MAX || !a.spec || cmax == 0u) {
          if (!resume_row) {
            a.b = m.step({tok_in}).back();
            if (m.has_mtp) m.mtp_commit(1u);
            lane_hist()[a.lane].push_back(tok_in);
            a.rounds++;
            a.accepted++;
          }
          if (!dankattn::sched::sample_or_jump_forward_gpu(
                  in, *a.q, gpu_sampler(), m.C, m.b_logits, 0u, m.vocab_valid, 0.0f, m.pos, a.b,
                  emit_ff, feed_ff, lane_limit(m, a), a.length, &m.mtl4)) {
            done[idx] = true;
          }
          continue;
        }

        // 1) Draft from anchor (overlaps with frontend computing OPFF/OPMK_0 for tok_in)
        auto& h = lane_hist()[a.lane];
        auto& lprop = a.proposal;
        auto& drafts = a.drafts;
        if (!a.q->control.parked()) {
          drafts.clear();
          lprop = {};
          a.burst_prop = 0;
          if (a.burst.propose_prediction(h, tok_in, cmax, drafts, &a.burst_m)) {
            a.burst_prop = uint32_t(drafts.size());
          } else {
            lprop = ink2::lookup_prepare(*a.lk, h, tok_in, cmax, use_lookup);
            if (lprop.lk_only) {
              drafts = ink2::lookup_merge(*a.lk, h, lprop, {}, {}, cmax, draft_cut, m.big_gpu, 1u);
            } else {
              std::vector<std::vector<uint32_t>> d_out;
              std::vector<std::vector<float>> d_probs;
              m.draft_lanes({{a.lane, tok_in}}, std::min(draft_k, cmax), d_out, &d_probs);
              drafts = ink2::lookup_merge(*a.lk, h, lprop, d_out[0], d_probs[0], cmax, draft_cut, m.big_gpu, 1u);
            }
          }
        }

        auto retain = [&](uint32_t keep, uint32_t rows, const uint32_t* tokens) {
          m.rollback(keep, rows);
          if (m.has_mtp) m.mtp_commit(keep);
          h.insert(h.end(), tokens, tokens + keep);
          a.rounds++;
          a.accepted += keep;
        };
        const auto res = dankattn::serve_loop::run_exact_spec_round(
            in, *a.q, m.vocab_valid, a.b, m.pos, lane_limit(m, a), a.n, a.thinking, a.nthink, drafts,
            [&](uint32_t t) { return emit_tok(m, a, t, true); },
            [&](uint32_t t) { return dankattn::sched::is_stop_token(m.eos, *a.q, t); },
            [&](const std::vector<uint32_t>& batch) -> bool {
              const size_t off = feed_ff(batch);
              a.rounds++;
              a.accepted += uint32_t(batch.size());
              return !dankattn::sched::sample_or_jump_forward_gpu(
                  in, *a.q, gpu_sampler(), m.C, m.b_logits, off,
                  m.vocab_valid, 0.0f, m.pos, a.b, emit_ff, feed_ff, lane_limit(m, a), a.length, &m.mtl4);
            },
            [&](const std::vector<uint32_t>& v, double*) { m.step(v); },
            [&](uint32_t, uint32_t mrows) { retain(1u, mrows, &tok_in); },
            [&](uint32_t r, uint32_t pos, const std::vector<uint32_t>* allow,
                float& lp_val, std::vector<std::pair<uint32_t, float>>& tops) {
              const size_t lg_off = size_t(r) * size_t(m.vocab_pad) * 4u;
              return dankattn::sched::sample_row_exact(
                  *a.q, gpu_sampler(), m.C, m.b_logits, lg_off, m.vocab_valid, allow, 0.0f, pos, lp_val, tops, &m.mtl4);
            },
            [&](uint32_t, uint32_t mrows, uint32_t emitted, const std::vector<uint32_t>& v, double) {
              if (a.burst_prop > 0) {
                a.burst.record_prediction_verify(a.burst_m, a.burst_prop, emitted);
                a.burst_prop = 0;
              } else {
                ink2::lookup_update(*a.lk, lprop, emitted);
              }
              retain(1u + emitted, mrows, v.data());
            }, &a.length);
        if (res.stopped) done[idx] = true;
      }

      if (!step_idx.empty()) {
        // 4) Batched drafts across lanes, one joint verify
        const uint32_t budget = std::max(1u, ink2::MAXM / uint32_t(step_idx.size()));
        const uint32_t cmax = budget > 1u ? (budget - 1u) : 0u;
        std::vector<std::vector<uint32_t>> lane_drafts(step_idx.size());
        std::vector<ink2::LookupProp> lprops(step_idx.size());
        std::vector<ink2::Model::MtpDraftReq> dreqs;
        std::vector<size_t> dreq_map;
        for (size_t j = 0; j < step_idx.size(); j++) {
          Active& a = active[step_idx[j]];
          auto& h = lane_hist()[a.lane];
          a.burst_prop = 0;
          if (a.spec && cmax > 0u) {
            if (a.burst.propose_prediction(h, a.b, cmax, lane_drafts[j], &a.burst_m)) {
              a.burst_prop = uint32_t(lane_drafts[j].size());
            } else {
              lprops[j] = ink2::lookup_prepare(*a.lk, h, a.b, cmax, use_lookup);
              if (lprops[j].lk_only) {
                lane_drafts[j] = ink2::lookup_merge(*a.lk, h, lprops[j], {}, {}, cmax, draft_cut, m.big_gpu, uint32_t(step_idx.size()));
              } else {
                dreqs.push_back({a.lane, a.b});
                dreq_map.push_back(j);
              }
            }
          }
        }
        if (!dreqs.empty()) {
          std::vector<std::vector<uint32_t>> d_out;
          std::vector<std::vector<float>> d_probs;
          m.draft_lanes(dreqs, std::min(draft_k, cmax), d_out, &d_probs);
          for (size_t di = 0; di < dreqs.size(); di++) {
            const size_t j = dreq_map[di];
            Active& a = active[step_idx[j]];
            lane_drafts[j] = ink2::lookup_merge(*a.lk, lane_hist()[a.lane], lprops[j], d_out[di], d_probs[di],
                                                cmax, draft_cut, m.big_gpu, uint32_t(step_idx.size()));
          }
        }
        std::vector<std::pair<int, std::vector<uint32_t>>> batches;
        for (size_t j = 0; j < step_idx.size(); j++) {
          Active& a = active[step_idx[j]];
          std::vector<uint32_t> v{a.b};
          v.insert(v.end(), lane_drafts[j].begin(), lane_drafts[j].end());
          batches.push_back({a.lane, std::move(v)});
        }
        const auto out = m.step_lanes(batches);

        // 5) Per lane: accept, emit, roll back, then ONE batched DSpark commit across all lanes
        uint32_t r0 = 0;
        std::vector<ink2::Model::MtpCommitReq> creqs;
        for (size_t j = 0; j < step_idx.size(); j++) {
          Active& a = active[step_idx[j]];
          const auto& v = batches[j].second;
          const uint32_t mrows = uint32_t(v.size());
          const auto [acc, next] = verify_draws(m, *a.q, a.lane, r0, v, out);
          if (a.burst_prop > 0) {
            a.burst.record_prediction_verify(a.burst_m, a.burst_prop, acc);
            a.burst_prop = 0;
          } else if (a.spec) {
            ink2::lookup_update(*a.lk, lprops[j], acc);
          }
          bool stop = false;
          uint32_t emitted = 0;  // accepted drafts emitted (the anchor v[0] went out in step 3)
          while (emitted < acc && !stop) {
            const uint32_t before = a.n;
            stop = emit_tok(m, a, v[1u + emitted]);
            emitted += a.n - before;
          }
          const uint32_t keep = 1u + emitted;  // rows the lane keeps: anchor + emitted drafts
          m.use_lane(a.lane);
          m.rollback(keep, mrows);
          if (m.has_mtp) creqs.push_back({a.lane, r0, keep});
          auto& h = lane_hist()[a.lane];
          h.insert(h.end(), v.begin(), v.begin() + keep);
          a.b = next;
          a.rounds++;
          a.accepted += keep;
          if (stop || a.q->cancel) done[step_idx[j]] = true;
          r0 += mrows;
        }
        if (m.has_mtp && !creqs.empty()) m.mtp_commit_lanes(creqs, r0);
        fflush(stdout);
      }
      for (size_t i = active.size(); i-- > 0;) {
        if (done[i]) {
          finish_active(active[i], busy);
          active.erase(active.begin() + long(i));
        }
      }
    }
  }
  pcache().wait_save();
  if (pcache().load_th.joinable()) pcache().finish_load(m, lane_hist()[0]);
  m.use_lane(0);
  pcache().save(m, lane_hist()[0]);
  in.join();
  return 0;
}

}  // namespace iserve
