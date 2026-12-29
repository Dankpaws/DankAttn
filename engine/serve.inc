// serve mode: requests from the HTTP front end on stdin, tokens back on stdout.
//
// Protocol (all little-endian u32 unless noted):
//   in,  request: 'OPUS', rid, n, ids[n], max_new, flags (1 = speculate, 2 = group member), nstop, stops[nstop],
//                 f32 temperature (<= 0 greedy), f32 top_p, u32 top_k, u64 seed,
//                 then for a group member (flags & 2): group id, group size, member index,
//                 then for a thinking budget (flags & 4): budget, end-of-thinking token, nforce, force[nforce];
//                 flags & 8: exact acceptance for this request (no DANKATTN_TOL), no extra fields
//                 flags & 16: f32 min_p
//                 flags & 64 / 128 / 256: constrained decoding (OPMK masks, OPFF jump-forward spans from the front
//                 end), logprobs, sampling penalties (fields: core/proto.h). Slots and joint lanes
//                 share full-logit handling. Logprobs alone observe the native sampler.
//                 flags & 16384: Thousand Minds extension after all optional fields (core/proto.h)
//   in,  grammar: 'OPBM', rid, payload_bytes, seq, node decisions for a TREE_FRONTIER
//   in,  cancel:  'OPCX', rid
//   out, tree: length-prefixed TREE_FRONTIER, TREE_LEAF and TREE_STATS records, then ordinary END or ERR
//   out: records of (rid, word): a token; 0xFFFFFFFF then the stats {u32 reused, n_prompt, n_gen, rounds,
//        accepted, flags (1 = the reply reached its token limit: max_new or the capacity), f32 prefill_ms_gpu,
//        wall_ms}; 0xFFFFFFFE then u32 length and an error message; (0, 0xFFFFFFFD) once, when ready to serve
//
// A lone request runs alone on a conversation slot (DANKATTN_SLOTS), speculation included. A group (the
// branches of one fanout, see the front end's start_group) waits until all its members have arrived,
// then runs on the lane slots (DANKATTN_LANES, each DANKATTN_LANE_CAP tokens): the members' longest common
// prefix is prefilled once on lane 0 (resuming from what lane 0 already holds), forked into the other
// lanes, each lane prefills its own tail, and every lane then decodes one row per joint step
// (forward_lanes, bit-identical to decoding alone). Lone requests wait while a group runs.
//
// Pool mode (DANKATTN_POOL=1): lone requests also run on the lanes, so independent conversations (a lead's
// subagents, several chats) decode together. A request goes to a conversation slot when a slot already
// holds its conversation or it does not fit a lane; to the lane that holds its conversation; otherwise
// to a lane while the slots are busy with a recently used conversation (DANKATTN_SLOT_PROTECT_S) or lanes are
// running, else to a slot. Lane requests join the running joint step between steps: the lane resumes
// from what it holds (prefill_to), its last prompt token gives the first token, then it decodes one row
// per step; each row samples with its own request's settings, so a reply equals the same request run
// alone. A slot request yields to the lanes between its rounds; while lanes run, it moves to an idle lane at a
// round boundary when it fits one (DANKATTN_HANDOFF, default on): the lane becomes an exact copy of the slot
// (fork_from), is fed the last emitted token and decodes on in the joint step, so the reply is the same tokens
// and every stream shares one weight read per step instead of taking turns. A group waits until no lane runs.
//
// Thinking budget: the reply starts inside a thinking block; after `budget` thinking tokens without the
// end-of-thinking token, the `force` tokens (the front end's closing text) are fed and emitted in place of
// the model's next tokens, and the answer follows.
#include "core/config.h"
#include "core/mongrelkv.h"
#include "core/pcache.h"
#include "core/scheduler.h"
#include "core/qwen_plan.h"
#include "core/qwen_prefill.h"
#include <numeric>

namespace qwen {
extern thread_local const dankattn::sched::LoopGuard* burst_guard;
extern thread_local uint32_t burst_guard_limit;
}

namespace serve {

using dankattn::proto::END;
using dankattn::proto::ERR;
using dankattn::proto::FLAG_MONGREL_KV;
using dankattn::proto::FLAG_THOUSAND_MINDS;
using dankattn::proto::OpbmControl;
using dankattn::proto::READY;
using dankattn::sched::Req;
using dankattn::sched::ReqP;

static dankattn::sched::Inbox& inbox_state() { static dankattn::sched::Inbox in; return in; }
static dankattn::GpuSampler& gpu_sampler() { static dankattn::GpuSampler gs; return gs; }

// SSD prefix cache for slot 0: on by default in <tree>/pcache_q4 (DANKATTN_PCACHE=<dir> moves it, =0 turns it off),
// shared by Qwen4 packs with distinct v3 fingerprints. See docs/install.md for retention and cleanup.
// Supports non-blocking async save/load while pool lanes decode concurrently.
struct PrefixCache : dankattn::pcache::AsyncCache {
  static constexpr uint32_t PC_MIN = 4096, PC_GAIN = 1024;
  uint64_t fp = 0;
  double last_load_ms = 0.0;
  uint32_t last_load_pos = 0;

  static void notify_inbox() {
    { std::lock_guard<std::mutex> g(inbox_state().mu); }
    inbox_state().notify_all();
  }

  void init(const qwen::Model& m) {
    const auto cfg = dankattn::CommonConfig::load(nullptr, dankattn::CommonDefaults{
        .pcache_dir = mtl::tree_root() + "/pcache_q4",
        .pcache_gb = 40.0,
        .pcache_free_gb = 15.0,
    });
    if (cfg.pcache_dir.empty() || cfg.pcache_dir == "0") return;
    fp = m.prefix_fingerprint();
    key_salt = fp;
    AsyncCache::init("dankattn", ".q4p", cfg.pcache_dir,
                     size_t(cfg.pcache_gb * 1e9), size_t(cfg.pcache_free_gb * 1e9),
                     PC_MIN, PC_GAIN,
                     [this, &m](const std::string& p, Entry& en) {
                       if (!m.read_prefix_header(p, fp, en.toks, &en.bytes)) return false;
                       en.floor = uint32_t(en.toks.size());
                       return true;
                     });
  }

  bool save(qwen::Model& m, const std::string& protect = "", bool async = false) {
    if (!on || m.pos < PC_MIN || !m.vspans.empty()) return false;
    if (m.mtl4 && m.mtl4->enabled) m.mtl4->wait_copies();
    return AsyncCache::start_save(
        m.pos, m.history, m.prefix_bytes(m.pos), protect, async, notify_inbox,
        [&m](const std::string& p, double* ms, size_t* bytes, uint32_t* floor) {
          if (floor) *floor = m.pos;
          return m.save_prefix_synced(p, ms, bytes);
        });
  }

  bool start_load(qwen::Model& m, const std::string& path, uint32_t rid, uint32_t c0, uint32_t rows,
                  bool async = false) {
    if (!on || path.empty() || rows > m.cap || rows > m.loan_limit) return false;
    // Only the scheduler may drain the shared runtime and invalidate tables.
    wait_save();
    wait_load();
    m.wait_state_copies();
    m.ensure_kv_cap(rows);
    last_load_ms = 0.0;
    last_load_pos = 0;
    const bool started = AsyncCache::start_load(
        path, rid, c0, async, notify_inbox,
        [this, &m](const std::string& p) {
          if (m.load_prefix_synced(p, &last_load_ms, /*allow_growth=*/false)) last_load_pos = m.pos;
        },
        [this](double* ms) -> uint32_t {
          if (ms) *ms = last_load_ms;
          return last_load_pos;
        });
    if (!async) m.drain_df2_ckpt_drop();
    return started;
  }

  uint32_t finish_load() {
    return AsyncCache::finish_load([this](double* ms) -> uint32_t {
      if (ms) *ms = last_load_ms;
      return last_load_pos;
    });
  }
};
static PrefixCache& pcache() { static PrefixCache p; return p; }
constexpr uint32_t EXACT_FLAGS = 64u | 128u | 256u;  // constrained / logprobs / penalties

std::mutex out_mu;
void put(uint32_t rid, uint32_t w) { dankattn::proto::put(rid, w, false); }
void flush() { fflush(stdout); }
void error(const Req& q, const std::string& msg) {
  std::lock_guard<std::mutex> g(out_mu);
  dankattn::proto::send_err(q.rid, msg);
  fprintf(stderr, "dankattn: rid %u refused: %s\n", q.rid, msg.c_str());
}
void end(const Req& q, uint32_t reused, uint32_t n, uint32_t rounds, uint32_t accepted, float prefill_ms, float wall_ms,
         bool length = false) {
  std::lock_guard<std::mutex> g(out_mu);
  dankattn::sched::send_result(q, reused, n, rounds, accepted, length, prefill_ms, wall_ms);
}
void forget(uint32_t rid) { inbox_state().forget(rid); }

// The server runs one tree at a time, with one synchronous frontier outstanding.
// Inbox.mu protects the mailbox. OPCX and EOF already notify Inbox.cv.
struct TreeMailbox {
  enum State { Idle, Waiting, Ready } state = Idle;
  OpbmControl control;
};
static TreeMailbox tree_mailbox;

static void receive_opbm(OpbmControl&& msg) {
  auto& in = inbox_state();
  std::lock_guard<std::mutex> lock(in.mu);
  auto& box = tree_mailbox;
  if (box.state != TreeMailbox::Waiting || box.control.rid != msg.rid || box.control.seq != msg.seq) return;
  box.control = std::move(msg);
  box.state = TreeMailbox::Ready;
  in.cv.notify_all();
}

static std::vector<dankattn::minds::GrammarDecision> tree_grammar(
    const Req& q, uint32_t seq, const std::vector<dankattn::minds::GrammarQuery>& queries) {
  auto& in = inbox_state();
  {
    std::lock_guard<std::mutex> lock(in.mu);
    if (q.cancel) return {};
    tree_mailbox = {TreeMailbox::Waiting, {q.rid, seq, {}}};
  }
  // Arm the mailbox before flushing. Neither pipe I/O nor inference holds the inbox lock.
  bool sent;
  {
    std::lock_guard<std::mutex> lock(out_mu);
    sent = dankattn::proto::write_tree_frontier(q.rid, seq, queries);
  }
  std::unique_lock<std::mutex> lock(in.mu);
  if (sent) in.cv.wait(lock, [&] { return tree_mailbox.state == TreeMailbox::Ready || q.cancel || in.closed; });
  auto box = std::exchange(tree_mailbox, {});
  lock.unlock();
  if (!sent) throw std::runtime_error("failed to write tree frontier");
  if (q.cancel) return {};
  if (box.state != TreeMailbox::Ready) throw std::runtime_error("input closed while waiting for OPBM");

  // The runner matches by node ID and validates membership and vocabulary bounds.
  std::vector<dankattn::minds::GrammarDecision> decisions;
  decisions.reserve(box.control.nodes.size());
  for (auto& node : box.control.nodes) {
    decisions.push_back({node.node_id, uint8_t(node.mode), std::move(node.forced_ids), std::move(node.allowed_ids)});
  }
  return decisions;
}

static void finish_minds(const Req& q, const dankattn::minds::MindResult& result, uint32_t eos = UINT32_MAX) {
  if (!result.error.empty()) { error(q, result.error); return; }
  uint64_t generated = 0;
  bool length = false;
  const auto& stats = result.stats;
  std::lock_guard<std::mutex> lock(out_mu);
  for (const auto& leaf : result.leaves) {
    if (!dankattn::proto::write_tree_leaf(q.rid, leaf, stdout, leaf.sum_logprob))
      return dankattn::proto::send_err(q.rid, "failed to write tree leaf");
    size_t n = leaf.tokens.size();
    if (n && dankattn::sched::is_stop_token(eos, q, leaf.tokens.back())) --n;
    generated += uint64_t(n) * leaf.seed_indices.size();
    length |= leaf.finish_reason == 1;
  }
  if (!dankattn::proto::write_tree_stats(q.rid, stats, stdout, stats.root_entropy, stats.root_top1_prob,
                                         stats.pruned_branches, stats.early_exited))
    return dankattn::proto::send_err(q.rid, "failed to write tree stats");
  // END counts logical output tokens across all seeds. Its count is only 32 bits.
  dankattn::proto::send_end(q.rid, 0, uint32_t(q.ids.size()), uint32_t(std::min<uint64_t>(generated, UINT32_MAX)),
                            0, 0, length ? 1u : 0u, float(stats.prefill_ms), float(stats.wall_ms));
}

static void cancel_queued(const Req& q) {
  if (!(q.flags & FLAG_THOUSAND_MINDS)) return end(q, 0, 0, 0, 0, 0, 0);
  // Before prefill every seed still shares the empty trajectory.
  dankattn::minds::MindResult result;
  auto& leaf = result.leaves.emplace_back();
  leaf.finish_reason = 2;
  leaf.seed_indices.resize(q.minds.seeds.size());
  std::iota(leaf.seed_indices.begin(), leaf.seed_indices.end(), 0u);
  result.stats.num_seeds = uint32_t(leaf.seed_indices.size());
  result.stats.distinct_leaves = 1;
  result.stats.pool_slots_used = 0;
  finish_minds(q, result);
}

// main.mm includes thousand_minds.inc before serve.inc. Tree branches use the
// model's shared scratch exclusively and never become resumable conversations.
static void serve_minds(qwen::Model& model, Req& q) {
  using namespace dankattn::minds;
  MindRequest mreq;
  mreq.max_new = dankattn::plan::make(q, model.cap).output;
  if (q.ids.empty() || !mreq.max_new) {
    error(q, "Thousand Minds requires a nonempty prompt and room for output");
    return;
  }
  mreq.prompt_ids = q.ids;
  mreq.seeds = q.minds.seeds;
  if (q.minds.pool_slots) mreq.pool_slots = q.minds.pool_slots;
  if (q.minds.batch_width) mreq.batch_width = q.minds.batch_width;
  mreq.prune_beam = q.minds.prune_beam;
  mreq.prune_mode = static_cast<dankattn::minds::PruneMode>(q.minds.prune_mode);
  mreq.confidence_threshold = q.minds.confidence_threshold;
  mreq.cancel = &q.cancel;
  auto& p = mreq.policy;
  p.backend = (q.minds.options & 2u) ? SamplerBackend::NativeQwen : SamplerBackend::CpuFull;
  p.temperature = q.temp;
  p.top_p = q.top_p;
  p.top_k = q.top_k;
  p.min_p = std::max(0.0f, q.min_p);
  p.rep_pen = q.rep_pen;
  p.freq_pen = q.freq_pen;
  p.pres_pen = q.pres_pen;
  p.logit_bias = q.logit_bias;
  p.eos_id = model.eos;
  p.stop_ids = q.stops;
  if (q.minds.options & 1u) {
    mreq.grammar_cb = [&q](uint32_t seq, const std::vector<GrammarQuery>& queries) {
      return tree_grammar(q, seq, queries);
    };
  }

  try {
    pcache().save(model);
    // The runner resets the driver and clears vision during prefill.
    struct Reset {
      qwen::Model& model;
      ~Reset() { model.lp_full = false; model.reset(); }
    } reset{model};
    finish_minds(q, dankattn::minds::run_thousand_minds(model, mreq), model.eos);
  } catch (const std::exception& e) {
    error(q, e.what());
  }
}

// Serve one isolated Qwen4 request hydrated from a verified MHSP v1/v2 page.
// Runs strictly solo on slot 0, bypasses SSD prefix-cache reads/writes and
// speculation, and wipes the slot via RAII before returning.
static void serve_mongrel_kv(qwen::Model& m, Req& q) {
  if (q.ids.empty() || !q.max_new) {
    error(q, "empty prompt or max_tokens 0");
    return;
  }
  uint32_t peek_n_pos = 0;
  std::string err;
  if (!dankattn::mongrelkv::peek_mhsp_n_pos(
          q.mongrel_kv.payload.data(), q.mongrel_kv.payload.size(), &peek_n_pos, &err)) {
    error(q, err);
    return;
  }
  if (size_t(peek_n_pos) + q.ids.size() + 9u > size_t(m.cap)) {
    error(q, "MHSP prefix + prompt exceeds context capacity of " + std::to_string(m.cap));
    return;
  }
  const uint32_t avail_out = uint32_t(size_t(m.cap) - size_t(peek_n_pos) - q.ids.size() - 8u);
  const uint32_t max_new = std::min(q.max_new, avail_out);
  if (!max_new) {
    error(q, "MHSP prefix + prompt leaves no room for generation");
    return;
  }

  try {
    pcache().wait_save();
    pcache().wait_load();
    if (pcache().on && m.pos > 0) pcache().save(m);
    m.reset();
    m.vspans.clear();
    m.branch_pts.clear();
    struct ResetGuard {
      qwen::Model& m;
      ~ResetGuard() {
        m.exact_hook = nullptr;
        m.lp_full = false;
        m.reset();
        m.vspans.clear();
        m.branch_pts.clear();
      }
    } guard_reset{m};

    m.ensure_kv_cap(std::min<size_t>(
        m.cap, size_t(peek_n_pos) + q.ids.size() + max_new + qwen::MAXM));

    dankattn::mongrelkv::Qwen4Geometry geom;
    geom.H = m.H;
    geom.HC = m.HC;
    geom.nL = m.nL;
    geom.vocab = m.vocab;
    geom.nkv = m.nkv;
    geom.hd = m.hd;
    geom.ihd = m.ihd;
    geom.ratio = m.ratio;
    geom.nk = m.nk;
    geom.nv = m.nv;
    geom.dk = m.dk;
    geom.dv = m.dv;
    geom.dconv = 4u;
    geom.ple_conv_k = 4u;
    geom.ple_ngram = m.ngram ? m.ngram->ngram_size : 3u;
    geom.cap = m.cap;
    geom.is_attn.resize(m.nL);
    geom.is_ple.resize(m.nL);

    dankattn::mongrelkv::Qwen4SlotView view;
    view.layers.resize(m.nL);
    view.h_last_row = m.h_last_row ? static_cast<float*>(m.h_last_row.contents) : nullptr;
    view.h_last_row_bytes = m.h_last_row ? m.h_last_row.length : 0u;
    view.kv_cap = m.kv_cap;
    view.kv8 = m.kv8;
    for (uint32_t i = 0; i < m.nL; ++i) {
      const qwen::Layer& l = m.L[i];
      geom.is_attn[i] = l.attn ? 1u : 0u;
      geom.is_ple[i] = l.ple ? 1u : 0u;
      auto& lv = view.layers[i];
      if (l.S) { lv.S = static_cast<float*>(l.S.contents); lv.S_bytes = l.S.length; }
      if (l.convh) { lv.convh = static_cast<float*>(l.convh.contents); lv.convh_bytes = l.convh.length; }
      if (l.Kc) { lv.Kc = l.Kc.contents; lv.Kc_bytes = l.Kc.length; }
      if (l.Vc) { lv.Vc = l.Vc.contents; lv.Vc_bytes = l.Vc.length; }
      if (l.rawk) { lv.rawk = static_cast<uint16_t*>(l.rawk.contents); lv.rawk_bytes = l.rawk.length; }
      if (l.bk) { lv.bk = static_cast<float*>(l.bk.contents); lv.bk_bytes = l.bk.length; }
      if (l.plehist) { lv.plehist = static_cast<float*>(l.plehist.contents); lv.plehist_bytes = l.plehist.length; }
    }

    dankattn::mongrelkv::HydratedQwen4Info hinfo;
    if (!dankattn::mongrelkv::hydrate_qwen4_slot(
            geom, view, q.mongrel_kv.payload.data(), q.mongrel_kv.payload.size(),
            q.mongrel_kv.pos_offset, q.ids.size(), &hinfo, &err)) {
      error(q, err);
      return;
    }

    m.pos = hinfo.n_pos;
    m.conv_par = 0;
    m.ple_par = 0;
    m.history = std::move(hinfo.tok_hist);
    m.mtp_synced = false;
    m.df2_synced = false;
    m.df2_valid_len = 0;
    m.df2_ctx_pos = 0;
    m.df2_lane_pos = UINT32_MAX;
    m.lk.clear_all();
    m.set_vision({});
    set_sampling(m, q);

    qwen::SpecStats st;
    const auto t0 = std::chrono::steady_clock::now();
    bool length = false;
    uint32_t n = 0;
    dankattn::sched::LoopGuard guard;
    static const uint32_t loop_guard_lim = dankattn::CommonConfig::load(nullptr).loop_guard;

    if (needs_full_sampler(q)) {
      m.lp_full = true;
      std::deque<uint32_t> force;
      size_t off = prefill_full(m, q, q.ids, st);
      auto emit = [&](uint32_t t) -> bool {
        {
          std::lock_guard<std::mutex> g(out_mu);
          put(q.rid, t);
        }
        if (q.cancel || dankattn::sched::is_stop_token(m.eos, q, t)) return true;
        n++;
        if (guard.push(t, loop_guard_lim)) { length = true; return true; }
        if (n >= max_new || m.pos + 2 >= m.cap) { length = true; return true; }
        return false;
      };
      for (;;) {
        uint32_t tok = 0;
        if (!sample_full(m, q, off, tok, emit, force, length, 0, UINT32_MAX, &st.verify_ms)) break;
        if (q.control.parked()) {
          yield_control(m, q);
          continue;
        }
        const bool stop = emit(tok);
        flush();
        if (stop || q.cancel) break;
        double ms = 0;
        m.step({tok}, &ms);
        off = 0;
      }
      m.lp_full = false;
    } else {
      uint32_t tok = m.feed(q.ids, /*with_mtp=*/false, &st);
      for (;;) {
        {
          std::lock_guard<std::mutex> g(out_mu);
          put(q.rid, tok);
          flush();
        }
        if (q.cancel || dankattn::sched::is_stop_token(m.eos, q, tok)) break;
        n++;
        if (guard.push(tok, loop_guard_lim)) { length = true; break; }
        if (n >= max_new || m.pos + 2 >= m.cap) { length = true; break; }
        tok = m.feed({tok}, /*with_mtp=*/false, nullptr);
      }
    }

    const float wall = std::chrono::duration<float>(std::chrono::steady_clock::now() - t0).count() * 1e3f;
    fprintf(stderr, "dankattn: mongrel_kv mhsp_v%u hydrated %u tokens (qsa=%u gdn=%u) + suffix %zu -> gen %u, prefill %.0f ms, wall %.0f ms\n",
            hinfo.version, hinfo.n_pos, hinfo.populated_qsa, hinfo.populated_gdn,
            q.ids.size(), n, st.prefill_ms, double(wall));
    {
      std::lock_guard<std::mutex> g(out_mu);
      if (q.failure) {
        dankattn::proto::send_err(q.rid, q.failure);
      } else if (q.invalid_jump) {
        dankattn::proto::send_err(q.rid, "jump-forward token outside the vocabulary");
      } else {
        const uint32_t total_prompt = uint32_t(size_t(hinfo.n_pos) + q.ids.size());
        dankattn::proto::send_end(q.rid, hinfo.n_pos, total_prompt, n, n, 0u,
                                  length ? 1u : 0u, float(st.prefill_ms), wall);
      }
    }
  } catch (const std::exception& e) {
    error(q, e.what());
  }
}

// Where a reply stands in its thinking block, for the budget.
struct Think {
  bool on = false;  // still thinking under a budget
  uint32_t n = 0, budget = 0, end = 0;
  explicit Think(const Req& q) : on(q.flags & 4), budget(q.budget), end(q.think_end) {}
  // after emitting t: true when the budget is spent (the caller feeds the force tokens next)
  bool spent(uint32_t t) {
    if (!on) return false;
    if (t == end) { on = false; return false; }
    if (++n < budget) return false;
    on = false;
    return true;
  }
};

// The fast sampler only represents top-k up to 64.
static bool needs_full_sampler(const Req& q) {
  return (q.flags & EXACT_FLAGS) || q.top_k > 64;
}

// Reporting probabilities must not replace the model's seeded sampler.
static bool observe_only(const Req& q) {
  return (q.flags & EXACT_FLAGS) == 128u && q.top_k <= 64;
}

// Constrained-only requests without logprobs, penalties or top_k > 64 can use the model's
// native GPU sampler (amax_i) on unrestricted (empty-mask) steps, allowing fused DFlash2
// rounds while thinking and matching exact_run token for token. DANKATTN_CONSTRAINED_FUSE=0 opts out.
static bool native_unrestricted_ok(const Req& q) {
  static const bool on = !(getenv("DANKATTN_CONSTRAINED_FUSE") && atoi(getenv("DANKATTN_CONSTRAINED_FUSE")) == 0);
  return on && (q.flags & EXACT_FLAGS) == 64u && q.top_k <= 64;
}

void set_sampling(qwen::Model& m, const Req& q) {
  m.temp = q.temp;
  m.top_p = q.top_p;
  m.min_p = std::max(0.0f, q.min_p);
  m.top_k = q.top_k ? std::min<uint32_t>(q.top_k, 64) : 64;
  m.sample_seed = q.seed;
  m.stop_ids = q.stops;
  m.tol_off = q.flags & 8;
}

// Bring m to a start of `prefix` without feeding: keep what it holds when that is a prefix, else resume
// from a checkpoint, else start over. Returns the tokens kept (m.pos).
uint32_t resume_to(qwen::Model& m, const std::vector<uint32_t>& prefix, size_t df2_total = 0) {
  const size_t vcap = m.vis_reuse_cap;  // set_vision: keep nothing at or past an image that changed
  m.vis_reuse_cap = SIZE_MAX;
  size_t c = 0;
  while (c < m.history.size() && c < prefix.size() && c < vcap && m.history[c] == prefix[c]) c++;
  if (c == m.history.size() && c <= prefix.size()) {
    // m holds a prefix of `prefix`
  } else if (!m.restore_ckpt(df2_total && m.has_df2 ? m.draft_checkpoint(c, df2_total) : c)) {
    m.reset();
  }
  if (df2_total && m.has_df2 && !m.df2_lane_ok()) {
    if (!dankattn::qwen_pf::overwrite_ring(df2_total - m.pos, m.df2_window) && m.pos) m.reset();
    m.df2_ctx_pos = m.pos;
    m.df2_valid_len = 0;
  }
  return m.pos;
}

// Bring m to exactly `prefix` (optionally with MTP pass). Returns the tokens reused.
uint32_t prefill_to(qwen::Model& m, const std::vector<uint32_t>& prefix, qwen::SpecStats* st,
                    bool with_mtp, uint32_t mtp_next) {
  const uint32_t reused = resume_to(m, prefix, with_mtp ? prefix.size() : 0);
  if (with_mtp && m.has_df2) m.mtp_pos = m.pos;
  if (m.pos < prefix.size())
    m.feed({prefix.begin() + m.pos, prefix.end()}, with_mtp, st, 0, nullptr, {}, mtp_next);
  return reused;
}

// A request's images as Model spans (kv order), or an error message. Each image is one still frame
// (T = 1), its patches in merge-window order, 768 bf16 values each, and its <|image_pad|> run starts at tok_off.
std::string vision_spans(const qwen::Model& m, const Req& q, std::vector<qwen::Model::VisSpan>& sp) {
  sp.clear();
  if (q.imgs.empty()) return "";
  if (!m.vision) return "this pack has no vision tower (<pack>/vision)";
  for (const auto& im : q.imgs) {
    if (im.T != 1) return "video input is not supported (image T must be 1)";
    if (!im.h || !im.w || im.h % 2 || im.w % 2) return "image patch grid must be positive and even";
    const uint32_t n = im.h * im.w / 4;
    if (size_t(im.tok_off) + n > q.ids.size()) return "image tokens run past the prompt";
    for (uint32_t i = 0; i < n; i++)
      if (q.ids[im.tok_off + i] != m.vision->image_token_id) return "image token count does not match its patch grid";
    if (im.pixels.size() != size_t(im.h) * im.w * 768) return "image pixel payload size does not match its grid";
    sp.push_back({im.tok_off, n, im.h / 2, im.w / 2, im.hash, im.pixels.data(), nullptr});
  }
  std::sort(sp.begin(), sp.end(), [](auto& a, auto& b) { return a.kv0 < b.kv0; });
  for (size_t i = 1; i < sp.size(); i++)
    if (sp[i].kv0 < sp[i - 1].kv0 + sp[i - 1].n) return "image token runs overlap";
  return "";
}

static void yield_control(qwen::Model& m, const Req& q) {
  inbox_state().yield_control(q, [&] {
    if (!m.on_round_yield || (m.has_yield_work && !m.has_yield_work())) return false;
    m.on_round_yield();
    return true;
  });
}

// ExactHook for a request with EXACT_FLAGS: generate() drafts with DFlash2, and every verify row is sampled
// here by the shared exact sampler under the request's mask (as Hy4's step_constrained_lane), so the reply
// equals exact_run's token for token, in fewer steps.
struct ServeHook : qwen::ExactHook {
  dankattn::sched::Inbox& in;
  const Req& q;
  qwen::Model& m;
  std::vector<std::pair<float, std::vector<std::pair<uint32_t, float>>>> lps;
  bool jumping = false, failed = false;
  std::vector<std::vector<uint32_t>> masks;
  ServeHook(dankattn::sched::Inbox& in_, const Req& q_, qwen::Model& m_) : in(in_), q(q_), m(m_) {
    constrained = q.flags & 64u;
    observe = observe_only(q);
    fuse_unrestricted = native_unrestricted_ok(q);
  }
  bool cancelled() const override { return failed || q.cancel.load(); }
  bool ctrl(bool& is_ff, std::vector<uint32_t>& ids) override {
    if (!constrained) { is_ff = false; ids.clear(); return !q.cancel; }
    int status;
    while (!(status = q.control.poll(in.try_pop_ctrl(q.rid, q.cancel, is_ff, ids),
                                     dankattn::sched::Wait::Anchor, in.control_timeout, &q.failure)))
      yield_control(m, q);
    if (status < 0 || (is_ff && !q.accept_jump(ids, m.vocab))) return false;
    jumping = is_ff;
    return true;
  }
  void probe(const std::vector<uint32_t>& d) override {
    dankattn::proto::send_spec_probe(q.rid, d);
    // The verifier's replay buffers are shared with the pool. Yield here,
    // before generate writes them, never from the post-verify callback.
    int status;
    while (!(status = q.control.poll(in.try_pop_spec_masks(q.rid, q.cancel, masks),
                                     dankattn::sched::Wait::Spec, in.control_timeout, &q.failure)))
      yield_control(m, q);
    failed = status < 0;
  }
  bool probe_masks(std::vector<std::vector<uint32_t>>& pm) override {
    pm = std::move(masks);
    return !cancelled();
  }
  void accept(uint32_t n) override { dankattn::proto::send_spec_accept(q.rid, n); }
  uint32_t sample(id<MTLBuffer> lg, size_t off, const std::vector<uint32_t>* allow, uint32_t pos, uint32_t row) override {
    if (fuse_unrestricted && (!allow || allow->empty())) {
      return static_cast<const uint32_t*>(m.amax_i.contents)[off / (size_t(m.vocab) * 4)];
    }
    if (lps.size() <= row) lps.resize(row + 1);
    float lp = 0.0f;
    std::vector<std::pair<uint32_t, float>> tops;
    const uint32_t selected = observe ? static_cast<const uint32_t*>(m.amax_i.contents)[off / (size_t(m.vocab) * 4)] : UINT32_MAX;
    if (observe && selected >= m.vocab) {
      q.failure = "sampling failed: native token outside the vocabulary";
      failed = true;
      return UINT32_MAX;
    }
    const uint32_t t = dankattn::sched::sample_row_exact(
        q, gpu_sampler(), m.C, lg, off, m.vocab, allow, 0.0f, pos, lp, tops, m.mtl4, selected);
    if (t == UINT32_MAX) { failed = true; return t; }
    if (q.flags & 256u) q.seen_counts[t]++;
    lps[row] = {lp, std::move(tops)};
    return t;
  }
  bool sample_batch(id<MTLBuffer> lg, uint32_t row_stride_floats,
                    const std::vector<const std::vector<uint32_t>*>& allows, uint32_t pos0,
                    uint32_t n_rows, std::vector<uint32_t>& out) override {
    std::vector<dankattn::GpuSampler::BatchRowOut> bout;
    const uint32_t* sel = observe ? static_cast<const uint32_t*>(m.amax_i.contents) : nullptr;
    if (!dankattn::sched::sample_rows_exact_gpu(
            q, gpu_sampler(), m.C, lg, 0u, row_stride_floats, m.vocab, n_rows, allows,
            0.0f, pos0, bout, m.mtl4, sel)) {
      return false;
    }
    if (lps.size() < n_rows) lps.resize(n_rows);
    out.resize(n_rows);
    for (uint32_t r = 0; r < n_rows; r++) {
      out[r] = bout[r].chosen;
      lps[r] = {bout[r].chosen_lp, std::move(bout[r].tops)};
    }
    return true;
  }
  void lp(uint32_t row, uint32_t tok) override {
    if ((q.flags & 128u) && row < lps.size()) dankattn::proto::send_logprob(q.rid, tok, lps[row].first, lps[row].second);
  }
};

static size_t row_stride(const qwen::Model& m) { return size_t(m.vocab) * sizeof(float); }

// End a prefill with full logits for a slot, an admitted lane or the last interleaved chunk.
// Logprobs alone must preserve the native prefill arithmetic. A mask or penalty instead
// consumes an anchor row, matching the first verify row of the speculative path.
static size_t prefill_full(qwen::Model& m, const Req& q, const std::vector<uint32_t>& suffix, qwen::SpecStats& st,
                           qwen::PleSlice* ple = nullptr) {
  if (observe_only(q)) {
    m.feed(suffix, false, &st, 0, ple);
    return m.last_feed_row * row_stride(m);
  }
  if (suffix.size() > 1) m.feed({suffix.begin(), suffix.end() - 1}, false, &st, 0, ple);
  m.mtp_synced = m.df2_synced = false;
  m.df2_valid_len = 0;
  double ms = 0;
  m.step({suffix.back()}, &ms);
  st.prefill_ms += ms;
  return 0;
}

// One implementation for both slot and pool. A forced span can overwrite the
// shared logits. Only save later rows when a jump actually occurs.
template<class Emit>
static bool sample_full(qwen::Model& m, const Req& q, size_t off, uint32_t& tok, Emit emit, std::deque<uint32_t>& force, bool& length,
                        size_t pending_bytes = 0, uint32_t winner = UINT32_MAX, double* verify_ms = nullptr) {
  const bool native = native_unrestricted_ok(q);
  uint32_t selected = UINT32_MAX;
  if (!q.control.parked()) {
    q.control.native = UINT32_MAX;
    // An explicit choice also goes through the sampler for logprobs and penalties.
    if (!force.empty()) {
      selected = force.front();
      force.pop_front();
    } else if (observe_only(q) || native) {
      // Joint forwards return the driver's choices by value. Only a local
      // forward (prefill or slot decode) writes this lane's private amax_i.
      if (winner == UINT32_MAX) winner = static_cast<const uint32_t*>(m.amax_i.contents)[off / row_stride(m)];
      if (winner >= m.vocab) {
        q.failure = "sampling failed: native token outside the vocabulary";
        return false;
      }
      if (native) q.control.native = winner;
      else selected = winner;
    }
  }
  std::vector<uint8_t> pending;
  auto* next = static_cast<uint8_t*>(m.logits.contents) + off + row_stride(m);
  auto feed_ff = [&](const std::vector<uint32_t>& f) -> size_t {
    if (pending_bytes && pending.empty()) pending.assign(next, next + pending_bytes);
    size_t last = 0;
    for (size_t i = 0; i < f.size(); i += qwen::MP) {
      double ms = 0;
      const auto choices = m.step({f.begin() + i, f.begin() + std::min(f.size(), i + qwen::MP)}, &ms);
      last = choices.size() - 1;
      if (native) q.control.native = choices.back();
      if (verify_ms) *verify_ms += ms;
    }
    return last * row_stride(m);
  };
  const bool sampled = dankattn::sched::sample_or_jump_forward_gpu(
      inbox_state(), q, gpu_sampler(), m.C, m.logits, off, m.vocab, 0.0f, m.pos, tok, emit, feed_ff, m.cap, length, m.mtl4, selected);
  if (!pending.empty()) memcpy(next, pending.data(), pending.size());
  return sampled;
}

// Exact one-row decode for a request with constrained decoding, logprobs or penalties (EXACT_FLAGS).
// Each step's logits are sampled by dankattn::sched::sample_or_jump_forward_gpu: under the front end's
// OPMK mask for this token, or after feeding an OPFF span of forced tokens in one forward pass. No
// speculation, so the slot's draft state is marked stale for the next speculative request.
uint32_t exact_run(qwen::Model& m, const Req& q, uint32_t max_new, qwen::SpecStats& st, bool& length) {
  const auto tp = std::chrono::steady_clock::now();
  st.reused = resume_to(m, {q.ids.begin(), q.ids.end() - 1});
  Think th(q);
  std::deque<uint32_t> force;
  size_t off = prefill_full(m, q, {q.ids.begin() + m.pos, q.ids.end()}, st);
  st.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp).count();
  uint32_t n = 0;
  dankattn::sched::LoopGuard guard;
  static const uint32_t loop_guard_lim = dankattn::CommonConfig::load(nullptr).loop_guard;
  auto emit = [&](uint32_t t) -> bool {  // true: the reply ends here
    {
      std::lock_guard<std::mutex> g(out_mu);
      put(q.rid, t);
    }
    if (q.cancel || t == m.eos || std::find(q.stops.begin(), q.stops.end(), t) != q.stops.end()) return true;  // not counted, as generate()
    n++;
    if (guard.push(t, loop_guard_lim)) { length = true; return true; }
    if (n >= max_new || m.pos + 2 >= m.cap) { length = true; return true; }
    return false;
  };
  double ms = 0;
  for (;;) {
    uint32_t tok = 0;
    if (!sample_full(m, q, off, tok, emit, force, length, 0, UINT32_MAX, &st.verify_ms)) break;
    if (q.control.parked()) {
      yield_control(m, q);
      continue;
    }
    const bool stop = emit(tok);
    flush();
    if (stop) break;
    if (th.spent(tok)) force.assign(q.force.begin(), q.force.end());
    // All logits have been consumed. Only the token survives a scratch reuse.
    if (m.on_round_yield && (!m.has_yield_work || m.has_yield_work())) m.on_round_yield();
    if (q.cancel) break;
    m.step({tok}, &ms);
    st.verify_ms += ms;
    off = 0;
  }
  flush();
  m.mtp_synced = m.df2_synced = false;
  m.df2_valid_len = 0;
  st.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp).count();
  return n;
}

struct Server {
  std::vector<std::unique_ptr<qwen::Model>> slots, lanes;
  std::vector<uint64_t> used;
  uint64_t tick = 0;
  size_t KEEP_MIN = 2048, LOSE_MAX = 256;
  double group_wait_s = 60;
  // pool mode
  bool pool = false;
  dankattn::plan::Loan loan;
  uint32_t base_cap = 0;
  bool lending = false;
  // Only switch layouts between requests, with all lane work drained.
  // The owner's K/V buffers, history and scale offsets never move.
  void lend(bool enable) {
    if (!loan.count || lending == enable) return;
    if (!runs.empty() || in_slot || (enable && slots[0]->pos > loan.limit))
      mtl::die("unsafe pool layout change");
    if (enable && slots[0]->elastic) slots[0]->resize_kv(dankattn::plan::pool_rows);
    for (size_t k = lanes.size() - loan.count; k < lanes.size(); ++k) {
      lanes[k]->swap_cache();
      lane_used[k] = 0;
    }
    slots[0]->loan_limit = enable ? loan.limit : UINT32_MAX;
    lending = enable;
    fprintf(stderr, "dankattn: pool %s slot tail (%u x %u, slot prefix %u)\n",
            enable ? "lending" : "reclaimed", loan.count, loan.limit, loan.limit);
  }
  double slot_protect_s = 600;
  size_t lane_min_out = 2048;  // a lane takes a request only with this much room left for its reply
  bool share_prefix = true;    // DANKATTN_SHARE_PREFIX: a new lane request may fork from another model's checkpoint
  bool lane_spec = true;       // DANKATTN_LANE_SPEC: joint MTP speculation on the lanes (at most VMAX/2 running)
  bool in_slot = false;        // true while lone() is active on a slot (enables cooperative yield to pool lanes)
  bool handoff = true;         // DANKATTN_HANDOFF: a slot request moves to an idle lane while lanes run
  qwen::Model* slot_m = nullptr;  // the slot lone() runs on while it may hand off (first phase, plain request)
  uint64_t handoffs = 0;
  // Prefill chunk cap when lanes decode (0 = off); halved by adaptive_pf_chunk at 2+ decoding streams. 2048, not the
  // shared 256: with top-8 of 256 experts a 128-row chunk already streams ~98% of the experts, so small chunks cost
  // nearly as much as large ones and multiply the stalls. M5 Ultra, fp16d pack, ~20K prompt beside 3 decoding
  // streams (2026-12-09): TTFT 16-18 s -> 4.1-4.7 s, streams lose 2.5-3.3x fewer tokens, longest pause 0.11 -> 0.22 s.
  uint32_t pf_dec_chunk = dankattn::CommonConfig::load(nullptr, {.pf_dec_chunk = 2048}).pf_dec_chunk;
  uint32_t loop_guard_lim = dankattn::CommonConfig::load(nullptr).loop_guard;  // exact-period repetition guard (0 = off)
  uint64_t spec_rounds = 0;
  std::vector<std::chrono::steady_clock::time_point> slot_at;  // last use of each slot
  std::vector<uint64_t> lane_used;  // LRU tick per lane
  uint64_t solo_tick = 0;          // last wide turn that reached decode alone
  uint64_t saved_tick = 0;         // one SSD save attempt per displaced slot
  struct Run {  // a lone request decoding (or chunk-prefilling) on a lane
    ReqP q;
    uint32_t lane = 0, x = 0, n = 0, max_new = 0, reused = 0, steps = 0, forked = 0;
    float pre_ms = 0, fork_ms = 0;
    bool spec = false;  // admitted with the MTP pass: may run joint speculation rounds
    bool exact = false; // constrained / logprobs / penalties (EXACT_FLAGS)
    bool looped = false;
    qwen::PleSlice ple;
    bool skipped_df2 = false;
    bool solo = false;
    size_t df2_ready = 0;
    uint32_t feed(qwen::Model& m, const std::vector<uint32_t>& ids, qwen::SpecStats* st) {
      const uint32_t x = m.feed(ids, spec, st);
      // A prefix fork copies no drafter rows. Until the whole window has
      // been refilled, even an interrupted prefill must stay on fallback.
      if (m.pos < df2_ready) m.df2_synced = false;
      return x;
    }
    size_t pf_next = SIZE_MAX;  // cursor into the immutable request prompt
    bool prefilling() const { return pf_next < q->ids.size(); }
    std::vector<uint32_t> acc;  // joint speculation: pairs awaiting the next accept call
    uint32_t accepted = 0, rounds = 0;
    Think th;
    dankattn::sched::LoopGuard guard;
    std::deque<uint32_t> force;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    bool length = false;
    explicit Run(ReqP r) : q(std::move(r)), th(*q) {}
  };
  std::vector<std::unique_ptr<Run>> runs;
  uint64_t pool_steps = 0, pool_rows = 0;

  // Requests feeding a token id outside the vocabulary are refused before anything embeds them. Collected while
  // in.mu is held, refused after it is released (error() and forget() take their own locks).
  using Refused = std::vector<std::pair<ReqP, std::string>>;
  bool refuse_bad_ids(const ReqP& q, Refused& out) const {
    std::string why = dankattn::proto::bad_token_ids(*q, slots[0]->vocab);
    if (q->flags & FLAG_THOUSAND_MINDS) {
      // Reject incompatible modes before group scheduling or ordinary mask handling.
      constexpr uint32_t supported = FLAG_THOUSAND_MINDS | 8u | 16u | 256u;
      if (q->flags & ~supported) why = "incompatible OPUS flags for Thousand Minds";
      if ((q->minds.options & ~3u) || q->minds.batch_width > 16) why = "invalid Thousand Minds options or batch width";
    }
    if (why.empty() && (q->flags & FLAG_MONGREL_KV)) {
      constexpr uint32_t supported = FLAG_MONGREL_KV | 8u | 16u | 64u | 128u | 256u;
      if (q->flags & ~supported) why = "incompatible OPUS flags for MongrelKV (disable speculation, groups, vision, thinking budget, prediction, and LoRA)";
      else if (q->mongrel_kv.payload.empty()) why = "empty MongrelKV payload";
      else if (q->mongrel_kv.pos_offset != 0u) why = "non-zero pos_offset is unsupported for MHSP pages";
    }
    if (why.empty()) return false;
    out.emplace_back(q, std::move(why));
    return true;
  }
  static void send_refused(Refused& r) {
    for (auto& [q, why] : r) { error(*q, why); forget(q->rid); }
    r.clear();
  }

  static size_t common(const std::vector<uint32_t>& h, const std::vector<uint32_t>& ids) {
    size_t c = 0;
    while (c < h.size() && c < ids.size() && h[c] == ids[c]) c++;
    return c;
  }
  // common prefix capped at the first image span where m and q disagree (same-size images share token IDs)
  static size_t common_vis(const qwen::Model& m, const Req& q) {
    size_t c = common(m.history, q.ids);
    if (m.vspans.empty() && q.imgs.empty()) return c;
    std::vector<size_t> ord(q.imgs.size());
    for (size_t i = 0; i < ord.size(); i++) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return q.imgs[a].tok_off < q.imgs[b].tok_off; });
    const size_t nm = std::min(m.vspans.size(), ord.size());
    size_t k = 0;
    while (k < nm) {
      const auto& s = m.vspans[k];
      const auto& im = q.imgs[ord[k]];
      if (s.kv0 != im.tok_off || s.n != im.h * im.w / 4u || s.hm != im.h / 2u || s.wm != im.w / 2u || s.hash != im.hash)
        break;
      k++;
    }
    if (k < m.vspans.size()) c = std::min<size_t>(c, m.vspans[k].kv0);
    if (k < ord.size()) c = std::min<size_t>(c, q.imgs[ord[k]].tok_off);
    return c;
  }
  // m holds a conversation this request continues (at most LOSE_MAX of its tokens dropped)
  bool extends(const qwen::Model& m, const Req& q) const {
    const auto& h = m.history;
    return !h.empty() && h.size() - common_vis(m, q) <= LOSE_MAX;
  }
  bool lane_busy(uint32_t k) const {
    for (auto& r : runs) if (r->lane == k) return true;
    return false;
  }
  bool fits_lane(const Req& q, uint32_t capacity) const {
    const auto plan = dankattn::plan::make(q, slots[0]->cap);
    return plan.fits_lane(q.ids.size(), capacity, lane_min_out);
  }
  // the idle lane holding this request's conversation (longest shared prefix), or -1
  int lane_of(const Req& q) const {
    int best = -1;
    size_t bc = 0;
    for (uint32_t k = 0; k < lanes.size(); k++)
      if (!lane_busy(k) && fits_lane(q, lanes[k]->cap) && extends(*lanes[k], q)) {
        const size_t c = common(lanes[k]->history, q.ids);
        if (best < 0 || c > bc) { best = int(k); bc = c; }
      }
    return best;
  }
  // crowded: other lone requests are already waiting, so this one would queue behind them on a slot
  bool to_lane(const Req& q, bool crowded) const {
    if (q.flags & (FLAG_THOUSAND_MINDS | FLAG_MONGREL_KV)) return false;
    if (!pool || lanes.empty() || !fits_lane(q, lanes.back()->cap)) return false;
    if (!q.imgs.empty()) return false;        // image rows prefill on a slot (forward), not in joint steps
    const int ln = lane_of(q);
    if (!in_slot)
      for (auto& s : slots)
        if (extends(*s, q) && !(ln >= 0 && common(lanes[size_t(ln)]->history, q.ids) > common_vis(*s, q))) return false;
    if (ln >= 0 || !runs.empty() || crowded) return true;
    const auto now = std::chrono::steady_clock::now();
    for (size_t s = 0; s < slots.size(); s++) {
      const bool held = slots[s]->history.size() >= KEEP_MIN &&
                        std::chrono::duration<double>(now - slot_at[s]).count() < slot_protect_s;
      if (!held) return false;  // a free slot: the request gets speculation there
    }
    return true;
  }
  // A tool result or a re-encoded reply may change more than LOSE_MAX
  // tokens. Reuse a substantial checkpoint in place before discarding an
  // unrelated worker just to copy that same checkpoint from its neighbour.
  size_t branch_reuse(const qwen::Model& m, const Req& q) const {
    const size_t p = m.ckpt_below(common_vis(m, q));
    return p >= KEEP_MIN && p > m.history.size() / 2 ? p : 0;
  }
  int idle_lane(const Req& q) const {
    if (int k = lane_of(q); k >= 0) return k;
    int best = -1;
    size_t reuse = 0;
    const bool wide = lending && !fits_lane(q, base_cap);
    for (uint32_t k = 0; k < lanes.size(); k++) {
      if (lane_busy(k) || !fits_lane(q, lanes[k]->cap)) continue;
      if (wide && !lanes[k]->pos) return int(k);
      const size_t p = wide ? branch_reuse(*lanes[k], q) : 0;
      // Keep the wide lanes available for conversations which need them.
      if (best < 0 || lanes[k]->cap < lanes[best]->cap ||
          (lanes[k]->cap == lanes[best]->cap && (p > reuse || (p == reuse && lane_used[k] < lane_used[best])))) {
        best = int(k);
        reuse = p;
      }
    }
    return best;
  }
  // A new chat can start on a wide lane while a previous one still
  // holds the slot. Keep the newer history when the last worker arrives.
  bool ready_to_replace(uint32_t k, const Req& q) {
    auto& src = *lanes[k];
    if (!lending || src.cap <= base_cap || lane_used[k] != solo_tick || solo_tick <= used[0] ||
        src.pos < KEEP_MIN || fits_lane(q, base_cap) || extends(src, q) ||
        !src.df2_lane_ok() || branch_reuse(src, q)) return true;
    auto& dst = *slots[0];
    // A busy disk or failed write must not freeze the other lanes.
    if (pcache().saving.load()) return false;
    if (saved_tick != used[0]) {
      saved_tick = used[0];
      if (pcache().save(dst, "", /*async=*/true)) return false;
    }
    dst.fork_from(src);
    dst.ckpts.swap(src.ckpts);
    dst.ckpt_pool.swap(src.ckpt_pool);
    dst.df2_ckpt_pool.swap(src.df2_ckpt_pool);
    dst.df2_ckpt_drop.swap(src.df2_ckpt_drop);
    dst.branch_pts.swap(src.branch_pts);
    dst.pin_tick = src.pin_tick;
    src.reset();
    dst.drain_df2_ckpt_drop();
    used[0] = lane_used[k];
    slot_at[0] = std::chrono::steady_clock::now();
    fprintf(stderr, "dankattn: retained lane %u in slot (%u tokens)\n", k, dst.pos);
    return true;
  }
  // emit run r's next token x (or a forced one); false once the run is over
  bool emit(Run& r) {
    // Workers can arrive during the final tool call. Remember who was
    // already decoding when they arrived, even if all lanes are now busy.
    if (!r.n && lane_used[r.lane] != tick) r.solo = false;
    if (!r.force.empty()) { r.x = r.force.front(); r.force.pop_front(); }
    put(r.q->rid, r.x);
    if (!is_stop(r, r.x) && r.th.spent(r.x)) r.force.assign(r.q->force.begin(), r.q->force.end());
    const bool stop = r.force.empty() && (r.x == lanes[0]->eos ||
                      std::find(r.q->stops.begin(), r.q->stops.end(), r.x) != r.q->stops.end());
    if (!stop && r.guard.push(r.x, loop_guard_lim)) { r.looped = true; r.n++; return false; }
    return !(stop || ++r.n >= r.max_new || r.q->cancel);
  }
  void finish_run(Run& r) {
    lanes[r.lane]->lp_full = false;
    const float wall = std::chrono::duration<float>(std::chrono::steady_clock::now() - r.t0).count() * 1e3f;
    // Don't promote each worker in a stream of unrelated requests.
    lane_used[r.lane] = ++tick;
    if (r.solo && !r.q->cancel && lending && lanes[r.lane]->cap > base_cap) solo_tick = tick;
    fprintf(stderr, "dankattn: lane %u req prompt %zu (reused %u%s) gen %u in %u joint steps, prefill %.0f ms, %.1f tok/s wall%s%s\n",
            r.lane, r.q->ids.size(), r.reused,
            r.forked ? (", forked " + std::to_string(r.forked) + " in " + std::to_string(int(r.fork_ms)) + " ms").c_str() : "",
            r.n, r.steps, r.pre_ms, r.n / std::max(1e-9, wall * 1e-3),
            r.q->cancel ? " (cancelled)" : "", r.looped ? " [loop-guard]" : "");
    end(*r.q, r.reused, r.n, r.rounds ? r.rounds : r.steps, r.accepted, r.pre_ms, wall, r.n >= r.max_new || r.looped || r.length);
    forget(r.q->rid);
  }
  bool is_stop(const Run& r, uint32_t t) const {
    return t == lanes[0]->eos || std::find(r.q->stops.begin(), r.q->stops.end(), t) != r.q->stops.end();
  }
  // emit run r's forced tokens (a spent thinking budget) and feed them, with the MTP pass, after r.x;
  // the model's next token becomes r.x. false once the run is over.
  bool feed_force(Run& r) {
    std::vector<uint32_t> seq{r.x};
    bool on = true;
    {
      std::lock_guard<std::mutex> g(out_mu);
      while (!r.force.empty() && on) {
        const uint32_t f = r.force.front();
        r.force.pop_front();
        put(r.q->rid, f);
        seq.push_back(f);
        on = ++r.n < r.max_new && !r.q->cancel;
      }
      flush();
    }
    if (!on) return false;
    qwen::Model& m = *lanes[r.lane];
    if (m.has_df2) m.mtp_pos = m.pos;
    qwen::SpecStats st;
    r.x = r.feed(m, seq, &st);
    memcpy(m.seed_h_lane[r.lane].contents, m.seed_h.contents, m.seed_h.length);
    m.spec_level = 0;
    r.acc.clear();
    std::lock_guard<std::mutex> g(out_mu);
    on = emit(r);
    flush();
    return on;
  }
  // one joint speculation round over the ordinary decoding lanes
  void spec_step() {
    const uint32_t NL = uint32_t(lanes.size());
    std::vector<qwen::Model*> L;
    for (auto& l : lanes) L.push_back(l.get());
    std::vector<Run*> by(NL, nullptr);
    std::vector<bool> live(NL, false);
    std::vector<uint32_t> x(NL, 0);
    std::vector<std::vector<uint32_t>> acc(NL), out(NL);
    for (auto& r : runs) {
      if (r->prefilling() || r->exact) continue;
      by[r->lane] = r.get(); live[r->lane] = true; x[r->lane] = r->x; acc[r->lane] = r->acc;
    }
    // keep the round's tokens up to and including the first that ends the run or spends the budget
    std::function<uint32_t(uint32_t, const std::vector<uint32_t>&)> cut = [&](uint32_t k, const std::vector<uint32_t>& e) {
      Run& r = *by[k];
      Think th = r.th;
      uint32_t n = r.n;
      return dankattn::plan::speculative_prefix(e, r.guard, loop_guard_lim, [&](uint32_t t) {
        return is_stop(r, t) || th.spent(t) || ++n >= r.max_new || r.q->cancel;
      });
    };
    lanes[0]->spec_lanes_round(*lanes[0], L, x, acc, out, live, UINT32_MAX, nullptr, &cut);
    spec_rounds++;
    std::vector<Run*> forcing, done;
    {
      std::lock_guard<std::mutex> g(out_mu);
      for (auto& rp : runs) {
        Run& r = *rp;
        if (r.prefilling() || r.exact) continue;
        const auto& o = out[r.lane];
        r.rounds++;
        r.steps++;
        r.accepted += uint32_t(o.size()) - 1;
        r.acc = acc[r.lane];
        bool on = true;
        for (uint32_t t : o) {  // the cut guarantees an ending token is the round's last
          r.x = t;
          put(r.q->rid, t);
          if (!is_stop(r, t) && r.th.spent(t)) r.force.assign(r.q->force.begin(), r.q->force.end());
          const bool stop = r.force.empty() && is_stop(r, t);
          if (!stop && r.guard.push(t, loop_guard_lim)) { r.looped = true; r.n++; on = false; break; }
          if (stop || ++r.n >= r.max_new || r.q->cancel) on = false;
        }
        if (!on) done.push_back(&r);
        else if (!r.force.empty()) forcing.push_back(&r);
      }
      flush();
    }
    for (Run* r : done) lanes[r->lane]->keep_mtp_tail(*lanes[0], r->acc.size());
    for (Run* r : forcing) {
      lanes[r->lane]->keep_mtp_tail(*lanes[0], r->acc.size());
      if (!feed_force(*r)) done.push_back(r);
    }
    for (Run* r : done) {
      finish_run(*r);
      runs.erase(std::find_if(runs.begin(), runs.end(), [&](auto& p) { return p.get() == r; }));
    }
  }
  // start q on lane k: resume what the lane holds, feed the prompt's last token for the first token
  void admit(ReqP q, uint32_t k) {
    auto r = std::make_unique<Run>(q);
    r->lane = k;
    r->solo = lending && !in_slot && runs.empty() && !(q->flags & 2);
    if (q->ids.empty() || !q->max_new) { error(*q, "empty prompt or max_tokens 0"); forget(q->rid); return; }
    r->max_new = dankattn::plan::make(*q, (q->flags & 2) ? base_cap : lanes[k]->cap).output;
    qwen::Model& m = *lanes[k];
    // Reserve before building any batched lane views, including lookahead.
    if (m.elastic)
      m.ensure_kv_cap(std::min<size_t>(m.cap, q->ids.size() + r->max_new + qwen::MAXM));
    set_sampling(m, *q);
    qwen::SpecStats st;
    const std::vector<uint32_t> head(q->ids.begin(), q->ids.end() - 1);
    r->exact = needs_full_sampler(*q);
    m.lp_full = r->exact;  // exact lanes sample from whole logits rows (lm_head pruning stays off for them)
    r->spec = !r->exact && lane_spec && m.has_mtp && (q->flags & 1);
    const bool draft_ring = r->spec && m.has_df2;
    const size_t limit = draft_ring ? dankattn::qwen_pf::fork_limit(uint32_t(q->ids.size()), true, true,
                                                                   m.df2_window, qwen::Model::CKPT) : head.size();
    // what this lane can resume by itself: an exact extension, else its newest checkpoint inside the prefix
    const size_t c_own = common(m.history, head);
    const size_t own = c_own == m.history.size() ? c_own :
        (draft_ring ? m.draft_checkpoint(c_own, q->ids.size()) : m.ckpt_below(c_own));
    // another lane or slot may hold a longer start of this prompt (subagents share their system prompt):
    // fork from its newest checkpoint inside the shared part
    qwen::Model* donor = nullptr;
    size_t dp = 0;
    if (share_prefix) {
      auto consider = [&](qwen::Model& d) {
        if (&d == &m) return;
        const size_t shared = common_vis(d, *q);
        const size_t p = draft_ring ? d.fork_draft_checkpoint(shared, limit, q->ids.size() - 1)
                                    : d.ckpt_below(std::min(limit, shared));
        if (p > dp) { dp = p; donor = &d; }
      };
      for (auto& l : lanes) consider(*l);
      for (auto& s : slots) consider(*s);
    }
    if (donor && dp >= own + qwen::Model::CKPT) {
      const auto tf = std::chrono::steady_clock::now();
      r->forked = uint32_t(m.fork_prefix(*donor, dp));
      r->fork_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - tf).count();
    }
    m.set_vision({});  // lane requests carry no images: drop any image state this lane holds
    const bool any_decoding = in_slot || std::any_of(runs.begin(), runs.end(), [](const auto& rp) { return !rp->prefilling(); });
    r->reused = resume_to(m, head, draft_ring ? q->ids.size() : 0);
    r->skipped_df2 = draft_ring && m.pos && !m.df2_lane_ok();
    const size_t rem = q->ids.size() - m.pos;
    if (lending && m.cap > base_cap && r->spec && m.has_df2 && m.pos && !m.df2_lane_ok()) {
      m.df2_synced = false;
      m.df2_valid_len = 0;
      m.df2_ctx_pos = m.pos;  // absolute positions for the rows we are about to commit
      r->df2_ready = size_t(m.pos) + m.df2_window;
    }
    // A cold long worker must also yield to newly arriving slot work.
    if (pf_dec_chunk > 0 && (any_decoding || (lending && m.cap > base_cap)) && rem > pf_dec_chunk) {
      // Interleave chunked prefill with active decoding lanes so they never freeze on long prompts.
      if (draft_ring) m.mtp_pos = m.pos;
      r->pf_next = m.pos;
      lane_used[k] = ++tick;
      runs.push_back(std::move(r));
      return;
    }
    if (r->exact) {
      const size_t off = prefill_full(m, *q, {q->ids.begin() + m.pos, q->ids.end()}, st);
      r->pre_ms = float(st.prefill_ms);
      lane_used[k] = ++tick;
      if (exact_sample_and_emit(*r, off)) runs.push_back(std::move(r));
      else finish_run(*r);
      return;
    }
    if (r->spec) {
      // as generate() with speculation: the remaining prompt goes through the MTP pass too, whose last row
      // drafts the first token; the draft cache picks up at the resume point
      if (draft_ring) m.mtp_pos = m.pos;
      r->x = r->feed(m, {q->ids.begin() + m.pos, q->ids.end()}, &st);
      memcpy(m.seed_h_lane[k].contents, m.seed_h.contents, m.seed_h.length);
      m.spec_level = 0;
    } else {
      r->x = m.feed(std::vector<uint32_t>(q->ids.begin() + m.pos, q->ids.end()), false, &st);
    }
    r->pre_ms = float(st.prefill_ms);
    lane_used[k] = ++tick;
    bool on;
    {
      std::lock_guard<std::mutex> g(out_mu);
      on = emit(*r);
      flush();
    }
    if (on) runs.push_back(std::move(r));
    else finish_run(*r);
  }
  // Sample the current logits row on an exact (constrained/logprobs/penalties) pool lane and emit it.
  // Returns true while the run remains active, false when finished/cancelled.
  bool exact_sample_and_emit(Run& r, size_t logits_off, size_t pending_bytes = 0, uint32_t winner = UINT32_MAX) {
    qwen::Model& m = *lanes[r.lane];
    auto emit_e = [&](uint32_t t) -> bool {
      {
        std::lock_guard<std::mutex> g(out_mu);
        put(r.q->rid, t);
      }
      if (r.q->cancel || is_stop(r, t)) return true;
      r.n++;
      if (r.guard.push(t, loop_guard_lim)) { r.looped = true; return true; }
      return r.n >= r.max_new || m.pos + 2 >= m.cap;
    };
    uint32_t tok = 0;
    const bool sampled = sample_full(m, *r.q, logits_off, tok, emit_e, r.force, r.length, pending_bytes, winner);
    if (!sampled) {
      std::lock_guard<std::mutex> g(out_mu);
      flush();
      return false;
    }
    if (r.q->control.parked()) return true;
    r.x = tok;
    const bool stop = emit_e(tok);
    if (!stop && r.th.spent(tok)) r.force.assign(r.q->force.begin(), r.q->force.end());
    {
      std::lock_guard<std::mutex> g(out_mu);
      flush();
    }
    return !stop;
  }
  // All one-row requests share a trunk. Dispatch a separate speculative round
  // only when all ordinary lanes can use it together.
  void step_pool_lanes(bool allow_idle = true) {
    if (runs.empty()) return;
    auto& in = inbox_state();
    // Resolve saved rows before starting another joint forward. A resumed
    // OPFF may overwrite the entire shared logits buffer and park again.
    for (auto it = runs.begin(); it != runs.end();) {
      Run& r = **it;
      if (r.q->control.parked() && in.runnable(*r.q) && !exact_sample_and_emit(r, 0)) {
        finish_run(r);
        it = runs.erase(it);
      } else ++it;
    }
    if (runs.empty()) return;
    if (std::all_of(runs.begin(), runs.end(), [](const auto& r) { return r->q->control.parked(); })) {
      if (allow_idle) in.idle_tick();
      return;
    }
    prefill_one_chunk();
    size_t ordinary = 0;
    bool speculate = lane_spec;
    for (auto& r : runs) {
      if (r->prefilling() || r->exact) continue;
      ++ordinary;
      if (!r->spec || !r->force.empty()) speculate = false;
    }
    speculate = speculate && ordinary && ordinary * 2 <= qwen::VMAX;
    pool_step(speculate);
    if (speculate) spec_step();
  }
  // Several workers can be admitted together before any sibling has
  // produced a checkpoint. Look again once, before launching PLE or
  // encoding the first slice. Slots may be restoring asynchronously.
  void refresh_lane_prefix(Run& r, qwen::Model& m) {
    const size_t limit = dankattn::qwen_pf::fork_limit(uint32_t(r.q->ids.size()), r.spec,
                                                        m.has_df2, m.df2_window, qwen::MP);
    const size_t minimum = r.pf_next + qwen::Model::CKPT;
    if (limit < minimum) return;
    qwen::Model* donor = nullptr;
    size_t best = 0;
    for (auto& lane : lanes) {
      if (lane.get() == &m || lane->pos < minimum) continue;
      const size_t shared = std::min(limit, common_vis(*lane, *r.q));
      for (const auto& ck : lane->ckpts) {
        if (ck.pos >= minimum && ck.pos > best && ck.pos <= shared && ck.pos <= lane->pos &&
            ck.pos % qwen::MP == 0) {
          best = ck.pos;
          donor = lane.get();
        }
      }
    }
    if (!donor) return;
    const auto start = std::chrono::steady_clock::now();
    const size_t copied = m.fork_prefix(*donor, best);
    if (!copied) return;
    r.fork_ms += std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count();
    r.pf_next = r.reused = r.forked = uint32_t(copied);
    if (r.spec) {
      // As with PF_TRIM, cancellation must invalidate a partially refilled ring.
      if (m.has_df2) m.mtp_pos = m.pos;
      r.skipped_df2 = m.has_df2 && !m.df2_lane_ok();
    }
  }
  // Avoid a long prefill dispatch between every pair of foreground tokens.
  // Give a cold worker a bounded share even during an unbroken reply.
  uint32_t decode_turns = 0;
  bool skipped_oldest = false;
  void prefill_one_chunk() {
    auto oldest = runs.end(), warm = runs.end();
    for (auto p = runs.begin(); p != runs.end(); ++p) {
      if (!(*p)->prefilling()) continue;
      // Don't make a cancelled worker wait for another long prefill.
      if ((*p)->q->cancel) {
        // A later short continuation could expose holes in the draft ring.
        if ((*p)->skipped_df2) lanes[(*p)->lane]->reset();
        finish_run(**p);
        runs.erase(p);
        return;
      }
      if (oldest == runs.end()) oldest = p;
      const Run& r = **p;
      if (warm == runs.end() && lending && lanes[r.lane]->cap > base_cap &&
          dankattn::plan::warm_turn(r.q->ids.size(), r.reused, r.forked, KEEP_MIN)) warm = p;
    }
    if (oldest == runs.end()) { decode_turns = 0; skipped_oldest = false; return; }
    // A returning conversation can pass an older prefill for one slice.
    // The older request must make progress before another can pass it.
    auto it = warm != runs.end() && !skipped_oldest ? warm : oldest;
    Run& r = **it;
    uint32_t n_dec = in_slot ? 1u : 0u;
    for (const auto& rp : runs) if (!rp->prefilling()) n_dec++;
    uint32_t lim = dankattn::sched::adaptive_pf_chunk(qwen::MP, pf_dec_chunk, 64u, n_dec);
    if (lending && lanes[r.lane]->cap > base_cap && n_dec) {
      if (++decode_turns < (it == warm ? 2u : in_slot ? 8u : 4u)) return;
      lim = std::min(lim, in_slot && it != warm ? 512u : 1024u);
    }
    skipped_oldest = it != oldest;
    decode_turns = 0;
    qwen::Model& m = *lanes[r.lane];
    static const bool refresh = dankattn::env_b("DANKATTN_PF_REFORK", false);
    if (refresh && share_prefix && r.pf_next == r.reused) refresh_lane_prefix(r, m);
    // The exact masked sampler consumes its last anchor as a single, separate step.
    const bool anchor = r.exact && !observe_only(*r.q);
    const uint32_t total = uint32_t(r.q->ids.size()) - uint32_t(anchor);
    const auto slice = dankattn::qwen_pf::slice(uint32_t(r.pf_next), total, lim, qwen::MP, r.reused);
    static const bool match = dankattn::env_b("DANKATTN_PF_MATCH", true);
    size_t end = match ? r.pf_next + slice.rows : std::min(r.pf_next + lim, r.q->ids.size());
    if (match && anchor && end == total) end++;
    std::vector<uint32_t> chunk(r.q->ids.begin() + r.pf_next, r.q->ids.begin() + end);
    r.pf_next = end;
    // Preserve the canonical dense kernel on every slice of the tile.
    // This hint belongs only to this prefill, including all early returns.
    m.unsplit_rows = match ? slice.full_rows : 0;
    struct Restore { qwen::Model& m; ~Restore() { m.unsplit_rows = 0; } } restore{m};
    set_sampling(m, *r.q);
    qwen::SpecStats st;
    static const bool ahead = dankattn::env_b("DANKATTN_PF_AHEAD", false);
    auto* ple = ahead && match && m.ngram ? &r.ple : nullptr;
    if (r.exact && !r.prefilling()) {
      const size_t off = prefill_full(m, *r.q, chunk, st, ple);
      r.pre_ms += float(st.prefill_ms);
      if (!exact_sample_and_emit(r, off)) {
        finish_run(r);
        runs.erase(it);
      }
      return;
    }
    static const bool trim = dankattn::env_b("DANKATTN_PF_TRIM", false);
    const size_t remaining = trim ? r.q->ids.size() - end : 0;
    if (r.spec && m.has_df2 && dankattn::qwen_pf::overwrite_ring(remaining, m.df2_window))
      r.skipped_df2 = true;
    std::span<const uint32_t> next;
    if (ple && end < total) {
      const auto prediction = dankattn::qwen_pf::slice(uint32_t(end), total, lim, qwen::MP, r.reused);
      if (prediction.rows >= 64 && chunk.size() >= 64)
        next = {r.q->ids.data() + end, prediction.rows};
    }
    const uint32_t mtp_next = end < total ? r.q->ids[end] : UINT32_MAX;
    const uint32_t last = m.feed(chunk, r.spec, &st, remaining, ple, next, mtp_next);
    if (m.pos < r.df2_ready || (r.skipped_df2 && r.prefilling())) m.df2_synced = false;
    r.pre_ms += float(st.prefill_ms);
    if (!r.prefilling()) {
      r.x = last;
      if (r.spec) {
        memcpy(m.seed_h_lane[r.lane].contents, m.seed_h.contents, m.seed_h.length);
        m.spec_level = 0;
      }
      bool on;
      {
        std::lock_guard<std::mutex> g(out_mu);
        on = emit(r);
        flush();
      }
      if (!on) {
        finish_run(r);
        runs.erase(it);
      }
    }
  }
  void pool_step(bool exact_only) {
    std::vector<size_t> indices, done;
    for (size_t i = 0; i < runs.size(); ++i)
      if (!runs[i]->prefilling() && !runs[i]->q->control.parked() && (!exact_only || runs[i]->exact)) indices.push_back(i);
    if (indices.empty()) return;
    const size_t limit = lanes[0]->fused_layout ? qwen::VMAX : 1;
    for (size_t start = 0; start < indices.size(); start += limit) {
      const size_t count = std::min(limit, indices.size() - start);
      std::vector<qwen::Model*> active;
      std::vector<std::vector<uint32_t>> tokens;
      size_t driver = 0;
      for (size_t j = 0; j < count; ++j) {
        Run& r = *runs[indices[start + j]];
        if (r.exact) driver = j;  // full logits when any row needs them
        active.push_back(lanes[r.lane].get());
        tokens.push_back({r.x});
        ++r.steps;
      }
      auto& m = *active[driver];
      std::vector<std::vector<uint32_t>> choices;
      if (count == 1) choices.push_back(m.step(tokens.front()));
      else choices = m.forward_lanes(active, tokens, 0);
      ++pool_steps;
      pool_rows += count;
      const size_t stride = size_t(m.vocab) * sizeof(float);
      for (size_t j = 0; j < count; ++j) {
        const size_t i = indices[start + j];
        Run& r = *runs[i];
        if (r.exact) {
          if (!exact_sample_and_emit(r, j * stride, (count - j - 1) * stride, choices[j][0])) done.push_back(i);
          continue;
        }
        if (r.spec) {  // a plain step skipped a draft position
          r.acc.clear();
          if (active[j]->has_df2) active[j]->mtp_pos = active[j]->pos;
          else active[j]->mtp_synced = false;
          active[j]->spec_level = 0;
        }
        r.x = choices[j][0];
        std::lock_guard<std::mutex> g(out_mu);
        if (!emit(r)) done.push_back(i);
      }
      std::lock_guard<std::mutex> g(out_mu);
      flush();
    }
    for (auto it = done.rbegin(); it != done.rend(); ++it) {
      finish_run(*runs[*it]);
      runs.erase(runs.begin() + *it);
    }
  }

  // Handoff: slot model m stopped at a round boundary holding q.ids + said minus the last emitted token. An idle lane
  // becomes an exact copy (fork_from), is fed that token (one decode row, the bits the slot would compute) and the
  // request goes on as a Run in the joint step, with its count, thinking budget and loop guard carried over.
  bool move_to_lane(const ReqP& qp, qwen::Model& m, const std::vector<uint32_t>& said, const Think& th,
                    const dankattn::sched::LoopGuard& guard, uint32_t n, uint32_t max_new, const qwen::SpecStats& st,
                    std::chrono::steady_clock::time_point t0) {
    if (!qp || said.empty() || qp->cancel) return false;
    const Req& q = *qp;
    const size_t P = q.ids.size() + said.size() - 1;
    if (m.pos != P || m.history.size() != P || !std::equal(q.ids.begin(), q.ids.end(), m.history.begin()) ||
        !std::equal(said.begin(), said.end() - 1, m.history.begin() + long(q.ids.size()))) {
      fprintf(stderr, "dankattn: handoff skipped: slot holds %zu tokens at pos %u, expected %zu\n", m.history.size(), m.pos, P);
      return false;
    }
    int k = -1;
    for (uint32_t i = 0; i < lanes.size(); i++)
      if (!lane_busy(i) && (k < 0 || lane_used[i] < lane_used[size_t(k)])) k = int(i);
    if (k < 0 || !fits_lane(q, base_cap) || P + 9 + lane_min_out > base_cap) return false;
    qwen::Model& L = *lanes[size_t(k)];
    const auto tf = std::chrono::steady_clock::now();
    L.fork_from(m);
    L.set_vision({});
    set_sampling(L, q);
    L.lp_full = false;
    auto r = std::make_unique<Run>(qp);
    r->lane = uint32_t(k);
    r->max_new = max_new;
    r->n = n;
    r->th = th;
    r->guard = guard;
    r->reused = st.reused;
    r->t0 = t0;
    r->forked = uint32_t(P);
    r->spec = lane_spec && L.has_mtp;
    qwen::SpecStats st2;
    if (r->spec) {
      if (L.has_df2) L.mtp_pos = L.pos;
      r->x = L.feed({said.back()}, true, &st2);
      memcpy(L.seed_h_lane[k].contents, L.seed_h.contents, L.seed_h.length);
      L.spec_level = 0;
    } else {
      r->x = L.feed({said.back()}, false, &st2);
    }
    r->fork_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - tf).count();
    r->pre_ms = float(st.prefill_ms);
    lane_used[size_t(k)] = ++tick;
    handoffs++;
    fprintf(stderr, "dankattn: handoff %llu: slot request at %zu tokens (%u emitted) -> lane %d in %.1f ms\n",
            (unsigned long long)handoffs, P, n, k, double(r->fork_ms));
    bool on;
    {
      std::lock_guard<std::mutex> g(out_mu);
      on = emit(*r);
      flush();
    }
    if (on) runs.push_back(std::move(r));
    else finish_run(*r);
    return true;
  }

  // Image rows require a slot. Reuse only the matching text before the
  // first image, leaving the source lane available to its conversation.
  // Return true when generate() must refill a missing draft window.
  bool borrow_vision_text(qwen::Model& dst, const Req& q) {
    if (!lending || !share_prefix || q.imgs.empty() || q.cancel || !loan.fits_slot(q) ||
        needs_full_sampler(q) || pcache().saving.load() || pcache().loading.load()) return false;
    const bool spec = q.flags & 1;
    const size_t n = q.ids.size();
    const size_t same = std::min(n - 1, common_vis(dst, q));
    const size_t own = same == dst.history.size() ? same : dst.ckpt_below(same);
    size_t best = own;
    int donor = -1;
    bool whole = false;
    for (uint32_t k = 0; k < lanes.size(); ++k) {
      auto& src = *lanes[k];
      if (lane_busy(k) || !src.vspans.empty() || src.pos != src.history.size() || src.pos <= best) continue;
      const size_t shared = std::min(n - 1, common_vis(src, q));
      const bool live = shared == src.pos && (!spec || src.df2_lane_ok());
      const size_t p = live ? shared : src.ckpt_below(
          dankattn::plan::vision_checkpoint_limit(shared, n, spec ? dst.df2_window : 0));
      if (p > best) { best = p; donor = int(k); whole = live; }
    }
    if (donor < 0 || best < KEEP_MIN || best - own < 1024) return false;
    auto& src = *lanes[size_t(donor)];
    if (whole) dst.fork_from(src);
    else {
      if (!dst.fork_prefix(src, best, false)) return false;
      dst.df2_synced = false;
      dst.df2_ctx_pos = 0;
      dst.df2_valid_len = 0;
      dst.df2_lane_pos = UINT32_MAX;
    }
    dst.keep_fork_checkpoint(src);
    fprintf(stderr, "dankattn: vision text from lane %d (%u tokens, %s)\n",
            donor, dst.pos, whole ? "live" : "checkpoint");
    return spec && !whole;
  }

  // true when the request moved to a lane (handoff): its Run finishes it, so the caller must not forget it
  bool lone(Req& q, const ReqP& qp = nullptr) {
    const uint32_t NS = uint32_t(slots.size());
    // slot choice: a slot this request extends (at most LOSE_MAX of its tokens dropped) with
    // the longest shared prefix; otherwise the slot where prefill now plus the loss of the
    // most recent conversation is smallest
    uint32_t si = 0;
    {
      size_t best_ext = 0, best_cost = ~size_t(0);
      bool have_ext = false;
      uint64_t mru = 0;
      for (uint32_t s = 0; s < NS; s++) mru = std::max(mru, used[s]);
      for (uint32_t s = 0; s < NS; s++) {
        if (q.ids.size() + q.max_new + 8 > slots[s]->cap) continue;  // does not fit this slot
        const auto& h = slots[s]->history;
        const size_t c = common_vis(*slots[s], q);
        const size_t lost = h.size() - c;
        if (lost <= LOSE_MAX && !h.empty()) {
          if (!have_ext || c > best_ext) { have_ext = true; best_ext = c; si = s; }
        } else if (!have_ext) {
          // losing under KEEP_MIN tokens of a conversation is cheaper than a slot switch (~50 ms)
          const size_t pen = lost < KEEP_MIN ? 0 : (used[s] == mru && tick ? lost : (used[s] ? lost / 4 : 0));
          const size_t cost = (q.ids.size() - c) + pen + (used[s] == mru ? 0 : 64);
          if (cost < best_cost) { best_cost = cost; si = s; }
        }
      }
    }
    // No slot holds prompt + max_new: slot 0 is the largest. The reply is cut at its capacity
    // (finish "length"); a prompt that does not fit at all is refused, not fatal.
    uint32_t max_new = q.max_new;
    if (q.ids.size() + max_new + 8 > slots[si]->cap) {
      si = 0;
      if (q.ids.size() + 9 > slots[0]->cap) {
        error(q, "prompt of " + std::to_string(q.ids.size()) + " tokens exceeds the context capacity of " +
                     std::to_string(slots[0]->cap));
        return false;
      }
      max_new = uint32_t(slots[0]->cap - q.ids.size() - 8);
    }
    if (q.ids.empty() || !max_new) { error(q, "empty prompt or max_tokens 0"); return false; }
    std::vector<qwen::Model::VisSpan> vsp;
    if (const std::string verr = vision_spans(*slots[si], q, vsp); !verr.empty()) { error(q, verr); return false; }
    used[si] = ++tick;
    if (si < slot_at.size()) slot_at[si] = std::chrono::steady_clock::now();
    qwen::Model& m = *slots[si];
    if (si == 0 && pcache().on && q.imgs.empty()) {
      const uint32_t c0 = uint32_t(common_vis(m, q));
      uint32_t keep = 0;
      std::string best_path;
      const int e = pcache().best(q.ids, &keep, &best_path);
      const bool restore = e >= 0 && keep > c0 + PrefixCache::PC_GAIN;
      if (restore || m.pos > c0 + PrefixCache::PC_MIN) pcache().save(m, restore ? best_path : "");
      if (restore) {
        std::string load_path;
        uint32_t keep2 = 0;
        if (pcache().best(q.ids, &keep2, &load_path) >= 0) pcache().start_load(m, load_path, q.rid, c0, keep2, /*async=*/false);
      }
    }
    const bool refill_df2 = borrow_vision_text(m, q);
    m.set_vision(std::move(vsp));
    // pixels and embeddings live for this request only (positions stay with the conversation)
    struct VisDone { qwen::Model& m; ~VisDone() { if (m.vis_ms > 0) fprintf(stderr, "dankattn: vision tower %.1f ms\n", m.vis_ms); m.vis_release(); } } vis_done{m};
    set_sampling(m, q);
    // Only slot generation probes the lookup index. Lane prefill can
    // reapply sampling settings dozens of times for the same request.
    m.lk.reset_request();
    qwen::SpecStats st;
    const auto t0 = std::chrono::steady_clock::now();
    Think th(q);
    // generate() cuts a round's acceptance where the reply ends (Model::cut_accept): the budget's state is read live
    m.think_end_id = q.think_end;
    m.think_left = [&th]() -> uint32_t { return th.on ? th.budget - th.n : 0xFFFFFFFFu; };
    struct ThinkOff { qwen::Model& m; ~ThinkOff() { m.think_left = nullptr; m.think_end_id = 0xFFFFFFFFu; } } think_off{m};
    bool spent = false;
    std::vector<uint32_t> said;  // emitted tokens, for the second phase of a spent budget
    auto say = [&](uint32_t t) {
      std::lock_guard<std::mutex> g(out_mu);
      put(q.rid, t);
      flush();
    };
    // A delivered non-stop token counts even when its callback ends generation.
    uint32_t n = 0;
    auto say_generated = [&](uint32_t t) {
      say(t);
      if (dankattn::sched::is_stop_token(m.eos, q, t)) return false;
      ++n;
      return true;
    };
    static const bool exact_spec = dankattn::CommonConfig::load(nullptr).spec_constrained;
    dankattn::sched::LoopGuard guard;
    struct GuardScope {
      const dankattn::sched::LoopGuard* previous;
      uint32_t limit;
      ~GuardScope() {
        qwen::burst_guard = previous;
        qwen::burst_guard_limit = limit;
      }
    } scope{std::exchange(qwen::burst_guard, &guard), std::exchange(qwen::burst_guard_limit, loop_guard_lim)};
    bool looped = false;
    try {
    // Closing a thinking block is a committed token sequence, outside the draft.
    if (needs_full_sampler(q) && !(q.flags & 4u) && exact_spec && (q.flags & 1) && m.has_df2) {
      // Masked speculation can probe before the first output callback.
      if (!q.prediction.empty()) m.lk.set_prediction(q.prediction, (q.flags & 1024u) == 0);
      ServeHook hook(inbox_state(), q, m);
      m.exact_hook = &hook;
      m.generate(q.ids, max_new, true, [&](uint32_t t) {
        const bool non_stop = say_generated(t);
        if (hook.jumping && (q.flags & 256u)) q.seen_counts[t]++;
        if (q.cancel || !non_stop) return false;
        if (guard.push(t, loop_guard_lim)) { looped = true; return false; }
        return true;
      }, &st);
      m.exact_hook = nullptr;
      const float wall = std::chrono::duration<float>(std::chrono::steady_clock::now() - t0).count() * 1e3f;
      fprintf(stderr, "dankattn: slot %u exact spec req (flags %u) prompt %zu (reused %u) gen %u in %u rounds (%.2f tok/round), prefill %.0f ms, %.1f tok/s wall%s%s\n",
              si, q.flags & EXACT_FLAGS, q.ids.size(), st.reused, n, st.rounds, double(n) / std::max(1u, st.rounds), st.prefill_ms,
              n / std::max(1e-9, double(wall) * 1e-3), q.cancel ? " (cancelled)" : "", looped ? " [loop-guard]" : "");
      end(q, st.reused, n, st.rounds, st.accepted, float(st.prefill_ms), wall, n >= max_new || looped);
      return false;
    }
    if (needs_full_sampler(q)) {
      bool length = false;
      m.lp_full = true;  // exact_run samples from whole logits rows
      const uint32_t n = exact_run(m, q, max_new, st, length);
      m.lp_full = false;
      const float wall = std::chrono::duration<float>(std::chrono::steady_clock::now() - t0).count() * 1e3f;
      fprintf(stderr, "dankattn: slot %u exact req (flags %u) prompt %zu (reused %u) gen %u, prefill %.0f ms, %.1f tok/s wall%s\n",
              si, q.flags & EXACT_FLAGS, q.ids.size(), st.reused, n, st.prefill_ms, n / std::max(1e-9, double(wall) * 1e-3),
              q.cancel ? " (cancelled)" : "");
      end(q, st.reused, n, n, 0, float(st.prefill_ms), wall, length);
      return false;
    }
    // generate() can clear the lookup on reset or checkpoint restore.
    // Its first ordinary output precedes draft selection. Install the
    // prediction there, retaining the learned cursor across continuations.
    auto ensure_prediction = [&]() {
      if (!q.prediction.empty() && (q.flags & 1) && !m.lk.has_prediction())
        m.lk.set_prediction(q.prediction, (q.flags & 1024u) == 0);
    };
    auto cb1 = [&](uint32_t t) {
      said.push_back(t);
      if (!say_generated(t) || q.cancel) return false;
      if (th.spent(t)) { spent = true; return false; }
      if (guard.push(t, loop_guard_lim)) { looped = true; return false; }
      ensure_prediction();
      return true;
    };
    // while lanes run, the yield hook may ask generate() to stop at a round boundary (handoff_now): the request then
    // moves to a lane, or, when that is not possible after all, continues here from what the slot holds
    slot_m = (qp && handoff && pool && !lanes.empty() && fits_lane(q, base_cap) && (q.flags & 1) && q.imgs.empty()) ? &m : nullptr;
    struct SlotOff { Server& s; qwen::Model& m; ~SlotOff() { s.slot_m = nullptr; m.handoff_now = false; } } slot_off{*this, m};
    m.generate(q.ids, max_new, q.flags & 1, cb1, &st, refill_df2);
    while (m.handoff_now) {
      m.handoff_now = false;
      slot_m = nullptr;
      if (move_to_lane(qp, m, said, th, guard, n, max_new, st, t0)) return true;
      std::vector<uint32_t> p2 = q.ids;
      p2.insert(p2.end(), said.begin(), said.end());
      qwen::SpecStats st2;
      m.generate(p2, max_new - n, q.flags & 1, cb1, &st2);
      st.rounds += st2.rounds; st.accepted += st2.accepted; st.verify_ms += st2.verify_ms; st.draft_ms += st2.draft_ms;
      st.wall_ms += st2.wall_ms;
    }
    slot_m = nullptr;
    // budget spent: emit the closing tokens and continue the same conversation with them (it extends
    // what the slot holds, so nothing is prefilled again).
    if (spent && !q.cancel && !looped && n < max_new && q.force.size() >= max_new - n) {
      for (uint32_t t : q.force) {
        if (n >= max_new || q.cancel) break;
        say(t);
        ++n;
      }
    } else if (spent && !q.cancel && !looped && n + q.force.size() < max_new) {
      std::vector<uint32_t> p2 = q.ids;
      p2.insert(p2.end(), said.begin(), said.end());
      p2.insert(p2.end(), q.force.begin(), q.force.end());
      for (uint32_t t : q.force) say(t);
      n += uint32_t(q.force.size());
      qwen::SpecStats st2;
      m.generate(p2, max_new - n, q.flags & 1, [&](uint32_t t) {
        if (!say_generated(t) || q.cancel) return false;
        if (guard.push(t, loop_guard_lim)) { looped = true; return false; }
        ensure_prediction();
        return true;
      }, &st2);
      st.rounds += st2.rounds;
      st.accepted += st2.accepted;
      st.prefill_ms += st2.prefill_ms;
      st.verify_ms += st2.verify_ms;
      st.draft_ms += st2.draft_ms;
      st.wall_ms += st2.wall_ms;
      st.streak_chunks += st2.streak_chunks;
      st.streak_fail += st2.streak_fail;
      st.streak_tokens += st2.streak_tokens;
    }
    const float wall = std::chrono::duration<float>(std::chrono::steady_clock::now() - t0).count() * 1e3f;
    fprintf(stderr, "dankattn: slot %u req prompt %zu (reused %u) gen %u in %u rounds (%.2f tok/round), prefill %.0f ms, %.1f tok/s wall%s%s\n",
            si, q.ids.size(), st.reused, n, st.rounds, double(n) / std::max(1u, st.rounds), st.prefill_ms,
            n / std::max(1e-9, double(wall) * 1e-3), q.cancel ? " (cancelled)" : "", looped ? " [loop-guard]" : "");
    if (st.tol_accepted) fprintf(stderr, "dankattn: tolerant acceptance took %u of %u tokens\n", st.tol_accepted, n);
    if (st.streak_chunks > 0) {
      std::lock_guard<std::mutex> g(out_mu);
      dankattn::proto::send_burst_stats(q.rid, st.streak_tokens, st.streak_chunks, st.streak_fail);
    }
    end(q, st.reused, n, st.rounds, st.accepted, float(st.prefill_ms), wall, n >= max_new || looped);
    } catch (const std::runtime_error& e) {
      m.exact_hook = nullptr;
      m.lp_full = false;
      m.reset();
      m.vspans.clear();
      error(q, e.what());
    }
    return false;
  }

  void group(std::vector<ReqP> g) {
    std::sort(g.begin(), g.end(), [](const ReqP& a, const ReqP& b) { return a->grp2 < b->grp2; });
    const uint32_t N = uint32_t(g.size());
    auto refuse = [&](const std::string& why) { for (auto& q : g) error(*q, "group of " + std::to_string(N) + " refused: " + why); };
    if (N > lanes.size()) { refuse("the server has " + std::to_string(lanes.size()) + " lanes (DANKATTN_LANES)"); return; }
    const uint32_t cap = base_cap;
    std::vector<uint32_t> max_new(N);
    for (uint32_t k = 0; k < N; k++) {
      const Req& q = *g[k];
      if (q.grp1 != N || q.grp2 != k) { refuse("inconsistent group size or duplicate index"); return; }
      if (q.ids.empty() || !q.max_new) { refuse("member " + std::to_string(k) + " has an empty prompt or max_tokens 0"); return; }
      if (q.ids.size() + 9 > cap) {
        refuse("member " + std::to_string(k) + " prompt of " + std::to_string(q.ids.size()) +
               " tokens exceeds the lane capacity of " + std::to_string(cap) + " (DANKATTN_LANE_CAP)");
        return;
      }
      max_new[k] = dankattn::plan::make(q, cap).output;
    }
    for (auto& q : g)
      if (!q->imgs.empty()) { refuse("images in fanout groups are not supported (send them as a lone request)"); return; }
    // A group owns all its lanes until completion. Reuse the pool's per-row
    // sampler and forced-span handling when the simple fanout path can't.
    if (std::any_of(g.begin(), g.end(), [](const ReqP& q) { return needs_full_sampler(*q); })) {
      for (uint32_t k = 0; k < N; ++k) admit(g[k], k);
      while (!runs.empty()) step_pool_lanes();
      return;
    }
    // longest common prefix, leaving every member at least one token of its own
    size_t P = g[0]->ids.size() - 1;
    for (auto& q : g) P = std::min({P, q->ids.size() - 1, common(q->ids, g[0]->ids)});
    const auto t0 = std::chrono::steady_clock::now();
    qwen::Model& drv = *lanes[0];
    drv.set_vision({});
    set_sampling(drv, *g[0]);  // shared prefix uses lane 0
    static const bool group_spec_env = !(getenv("DANKATTN_GROUP_SPEC") && atoi(getenv("DANKATTN_GROUP_SPEC")) == 0);
    const bool use_spec = group_spec_env && lane_spec && drv.has_mtp && (N * 2 <= qwen::VMAX) &&
                          std::all_of(g.begin(), g.end(), [](const ReqP& q) { return (q->flags & 1) != 0; });
    qwen::SpecStats pst;
    const uint32_t reused = prefill_to(drv, {g[0]->ids.begin(), g[0]->ids.begin() + P}, &pst, use_spec, g[0]->ids[P]);
    const double ms_prefix = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for (uint32_t k = 1; k < N; k++) lanes[k]->fork_from(drv);
    const double ms_fork = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() - ms_prefix;
    // each lane's own tail; its last row gives the first token
    std::vector<uint32_t> x(N), n(N, 0), acc_cnt(N, 0);
    std::vector<bool> on(N, true);
    std::vector<Think> th;
    std::vector<std::deque<uint32_t>> force(N);  // tokens fed and emitted in place of the model's
    std::vector<std::vector<uint32_t>> acc(N);   // joint speculation: accepted pairs awaiting next round
    for (auto& q : g) th.emplace_back(*q);
    std::vector<float> pre_ms(N, 0);
    std::vector<qwen::Model*> L;
    for (uint32_t k = 0; k < N; k++) {
      qwen::Model& m = *lanes[k];
      if (k) set_sampling(m, *g[k]);
      qwen::SpecStats st;
      if (use_spec && m.has_df2) m.mtp_pos = m.pos;
      x[k] = m.feed(std::vector<uint32_t>(g[k]->ids.begin() + P, g[k]->ids.end()), use_spec, &st);
      if (use_spec) {
        memcpy(m.seed_h_lane[k].contents, m.seed_h.contents, m.seed_h.length);
        m.spec_level = 0;
      }
      pre_ms[k] = float(st.prefill_ms + (k ? 0 : pst.prefill_ms));
      L.push_back(&m);
    }
    const auto td = std::chrono::steady_clock::now();
    const double ms_tails = std::chrono::duration<double, std::milli>(td - t0).count() - ms_prefix - ms_fork;
    auto stop_tok = [&](uint32_t k, uint32_t t) {
      return t == drv.eos || std::find(g[k]->stops.begin(), g[k]->stops.end(), t) != g[k]->stops.end();
    };
    std::vector<dankattn::sched::LoopGuard> guards(N);
    std::vector<bool> looped(N, false);
    auto emit = [&](uint32_t k) {  // x[k] is lane k's next token
      if (!force[k].empty()) { x[k] = force[k].front(); force[k].pop_front(); }
      put(g[k]->rid, x[k]);
      if (!stop_tok(k, x[k]) && th[k].spent(x[k])) force[k].assign(g[k]->force.begin(), g[k]->force.end());
      const bool stop = force[k].empty() && stop_tok(k, x[k]);
      if (!stop && guards[k].push(x[k], loop_guard_lim)) { looped[k] = true; n[k]++; on[k] = false; return; }
      if (stop || ++n[k] >= max_new[k] || g[k]->cancel) on[k] = false;
    };
    uint32_t steps = 0;
    size_t total = 0;
    {
      std::lock_guard<std::mutex> lk(out_mu);
      for (uint32_t k = 0; k < N; k++) emit(k);
      flush();
    }
    auto finish_lane = [&](uint32_t k) {
      const float wall = std::chrono::duration<float>(std::chrono::steady_clock::now() - t0).count() * 1e3f;
      end(*g[k], k ? uint32_t(P) : reused, n[k], steps, acc_cnt[k], pre_ms[k], wall, n[k] >= max_new[k] || looped[k]);
      total += n[k];
    };
    for (uint32_t k = 0; k < N; k++) if (!on[k]) finish_lane(k);
    bool spec_active = use_spec;
    for (;;) {
      bool any_live = false, any_force = false;
      for (uint32_t k = 0; k < N; k++) {
        if (on[k]) {
          any_live = true;
          if (!force[k].empty()) any_force = true;
        }
      }
      if (!any_live) break;
      if (spec_active && !any_force) {
        std::vector<std::vector<uint32_t>> out(N);
        std::function<uint32_t(uint32_t, const std::vector<uint32_t>&)> cut = [&](uint32_t k, const std::vector<uint32_t>& e) {
          Think tk_c = th[k];
          uint32_t nk = n[k];
          return dankattn::plan::speculative_prefix(e, guards[k], loop_guard_lim, [&](uint32_t t) {
            return stop_tok(k, t) || tk_c.spent(t) || ++nk >= max_new[k] || g[k]->cancel;
          });
        };
        // The verifier retires EOS lanes before we publish their final tokens.
        auto live = on;
        drv.spec_lanes_round(drv, L, x, acc, out, live, UINT32_MAX, nullptr, &cut);
        steps++;
        std::vector<uint32_t> done;
        {
          std::lock_guard<std::mutex> lk(out_mu);
          for (uint32_t k = 0; k < N; k++) {
            if (!on[k]) continue;
            if (!out[k].empty()) acc_cnt[k] += uint32_t(out[k].size()) - 1;
            for (uint32_t t : out[k]) {
              x[k] = t;
              emit(k);
            }
            if (!live[k]) on[k] = false;
            if (!on[k]) done.push_back(k);
          }
          flush();
        }
        for (uint32_t k : done) {
          L[k]->keep_mtp_tail(drv, acc[k].size());
          finish_lane(k);
        }
        continue;
      }
      if (spec_active)
        for (uint32_t k = 0; k < N; ++k) if (on[k]) L[k]->mtp_synced = false;
      spec_active = false;
      std::vector<qwen::Model*> act;
      std::vector<uint32_t> idx;
      std::vector<std::vector<uint32_t>> tk;
      for (uint32_t k = 0; k < N; k++)
        if (on[k]) { act.push_back(L[k]); idx.push_back(k); tk.push_back({x[k]}); }
      if (act.empty()) break;
      auto out = drv.forward_lanes(act, tk, 0);
      steps++;
      std::vector<uint32_t> done;
      {
        std::lock_guard<std::mutex> lk(out_mu);
        for (size_t j = 0; j < idx.size(); j++) {
          x[idx[j]] = out[j][0];
          emit(idx[j]);
          if (!on[idx[j]]) done.push_back(idx[j]);
        }
        flush();
      }
      for (uint32_t k : done) finish_lane(k);
    }
    const double ms_dec = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td).count();
    fprintf(stderr, "dankattn: group %u x%u%s: shared prefix %zu (reused %u), prefix %.0f ms, fork %.0f ms, tails %.0f ms; "
                    "%zu tokens in %u joint steps, %.1f ms/step, decode %.1f tok/s aggregate, %.1f tok/s overall\n",
            g[0]->grp0, N, use_spec ? " (MTP spec)" : "", P, reused, ms_prefix, ms_fork, ms_tails, total, steps,
            ms_dec / std::max(1u, steps), total / std::max(1e-9, ms_dec * 1e-3),
            total / std::max(1e-9, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()));
  }

  using Pending = std::map<uint32_t, std::vector<ReqP>>;

  // A group's queue time begins when its last member arrives. A complete group
  // must not expire while draining earlier lane work. One ordering for both modes.
  static Pending::iterator ready_group(Pending& pending) {
    return dankattn::plan::oldest_ready(pending);
  }

  void expire_groups(Pending& pending) {
    const auto now = std::chrono::steady_clock::now();
    for (auto it = pending.begin(); it != pending.end();) {
      auto& members = it->second;
      const bool incomplete = members.size() < members.front()->grp1;
      const bool expired = incomplete && std::chrono::duration<double>(now - members.front()->arrived).count() > group_wait_s;
      const bool gone = std::any_of(members.begin(), members.end(), [](auto& q) { return q->cancel.load(); });
      if (!expired && !gone) { ++it; continue; }
      for (auto& q : members) {
        error(*q, "group " + std::to_string(q->grp0) + (gone ? ": member cancelled" : ": timed out awaiting members"));
        forget(q->rid);
      }
      it = pending.erase(it);
    }
  }

  void dispatch_group(Pending& pending, Pending::iterator it) {
    solo_tick = 0;
    auto grp = std::move(it->second);
    pending.erase(it);
    group(grp);
    for (auto& q : grp) forget(q->rid);
  }

  void run_pool() {
    auto& in = inbox_state();
    std::deque<ReqP> slot_q, lane_q;
    Pending pending;
    auto drop = [](const ReqP& q) { cancel_queued(*q); forget(q->rid); };
    // Hold later arrivals in the inbox once a request needs the full slot.
    // Trees also drain active lanes before taking over their shared scratch.
    // No request may keep a stale wide-lane assignment across reclamation.
    auto full_slot = [&](const Req& q) {
      return (q.flags & (FLAG_THOUSAND_MINDS | FLAG_MONGREL_KV)) || (lending && !loan.fits_slot(q));
    };
    auto draining = [&]() {
      return !slot_q.empty() && full_slot(*slot_q.back());
    };
    auto receive = [&](bool wait) {
      if (draining()) return true;
      std::vector<ReqP> fresh;
      Refused refused;
      {
        std::unique_lock<std::mutex> lk(in.mu);
        if (wait) {
          const bool busy = !runs.empty() || !slot_q.empty() || !lane_q.empty() || ready_group(pending) != pending.end();
          if (in.queue.empty() && !busy && !in.closed) in.cv.wait_for(lk, std::chrono::seconds(pending.empty() ? 3600 : 1));
          if (in.closed && in.queue.empty() && !busy) return false;
        }
        for (auto& q : in.queue) {
          if (refuse_bad_ids(q, refused)) continue;
          if (q->flags & 2) pending[q->grp0].push_back(q);
          else fresh.push_back(q);
        }
        in.queue.clear();
      }
      send_refused(refused);
      for (auto it = fresh.begin(); it != fresh.end(); ++it) {
        auto& q = *it;
        if (q->cancel) { drop(q); continue; }
        const bool crowded = in_slot || !slot_q.empty() || !lane_q.empty() || fresh.size() > 1;
        (to_lane(*q, crowded) ? lane_q : slot_q).push_back(q);
        if (draining()) {
          std::lock_guard<std::mutex> lk(in.mu);
          in.queue.insert(in.queue.begin(), it + 1, fresh.end());
          break;
        }
      }
      return true;
    };
    auto admit_waiters = [&](Pending::iterator ready) {
      const uint64_t slot_before = used[0];
      for (auto it = lane_q.begin(); it != lane_q.end();) {
        if ((*it)->cancel) { drop(*it); it = lane_q.erase(it); continue; }
        if (ready != pending.end() && ready->second.back()->arrived <= (*it)->arrived) break;
        // A preceding worker can move this waiting continuation to slot 0.
        // Recheck the route before waiting for any of the workers to finish.
        if (lending && slot_q.empty() && used[0] != slot_before && !to_lane(**it, true)) {
          slot_q.push_back(*it);
          it = lane_q.erase(it);
          continue;
        }
        const int k = idle_lane(**it);
        // A long request waiting for a wide lane need not block short ones.
        if (k < 0) { ++it; continue; }
        if (!in_slot && slot_q.empty() && !ready_to_replace(uint32_t(k), **it)) { ++it; continue; }
        auto q = *it;
        it = lane_q.erase(it);
        admit(q, uint32_t(k));
      }
    };
    for (;;) {
      // Restore mutates slot 0 in place. Only advance existing lanes until
      // we join, before any routing, group admission or prefix donation.
      if (pcache().load_th.joinable()) {
        if (pcache().loading.load() && !runs.empty()) {
          step_pool_lanes();
          continue;
        }
        pcache().finish_load();
        slots[0]->drain_df2_ckpt_drop();
      }
      if (runs.empty() && pcache().save_th.joinable()) pcache().wait_save();
      if (loan.count && !lending && slot_q.empty() && lane_q.empty() && runs.empty() &&
          slots[0]->pos <= loan.limit && !pcache().saving.load()) lend(true);
      if (!receive(true)) break;
      expire_groups(pending);
      auto ready = ready_group(pending);
      // Once at the head, drain active lanes. Later arrivals cannot steal their places.
      if (ready != pending.end() &&
          (lane_q.empty() || ready->second.back()->arrived <= lane_q.front()->arrived) &&
          (slot_q.empty() || ready->second.back()->arrived <= slot_q.front()->arrived)) {
        if (runs.empty()) dispatch_group(pending, ready);
        else step_pool_lanes();
        continue;
      }
      admit_waiters(ready);
      if (ready != pending.end() && (slot_q.empty() || ready->second.back()->arrived <= slot_q.front()->arrived)) {
        step_pool_lanes();
        continue;
      }
      // poll background slot-0 SSD prefix cache I/O so lanes never stall
      if (!pcache().saving.load() && pcache().save_th.joinable()) pcache().wait_save();
      // a slot request runs on slot 0 while cooperatively yielding between rounds to admit/step pool lanes
      if (!slot_q.empty() && !pcache().saving.load() && !pcache().loading.load()) {
        auto q = slot_q.front();
        if (full_slot(*q)) {
          if (!runs.empty() || !lane_q.empty()) { step_pool_lanes(); continue; }
          lend(false);
        }
        // If pool lanes are running and slot 0 needs an SSD pcache save/load, run it asynchronously
        // while lanes keep decoding instead of blocking the pool loop.
        if (!runs.empty() && !slots.empty() && pcache().on && q->imgs.empty() && !q->cancel &&
            !(q->flags & FLAG_MONGREL_KV)) {
          qwen::Model& m0 = *slots[0];
          const uint32_t c0 = uint32_t(common_vis(m0, *q));
          uint32_t keep = 0;
          std::string best_path;
          const int e = pcache().best(q->ids, &keep, &best_path);
          const bool restore = e >= 0 && keep > c0 + PrefixCache::PC_GAIN;
          if ((restore || m0.pos > c0 + PrefixCache::PC_MIN) && pcache().save(m0, restore ? best_path : "", /*async=*/true)) {
            continue;
          }
          if (restore) {
            std::string load_path;
            uint32_t keep2 = 0;
            if (pcache().best(q->ids, &keep2, &load_path) >= 0 &&
                pcache().start_load(m0, load_path, q->rid, c0, keep2, /*async=*/true)) {
              continue;
            }
          }
        }
        slot_q.pop_front();
        if (q->cancel) drop(q);
        else if (q->flags & FLAG_THOUSAND_MINDS) {
          serve_minds(*slots[0], *q);
          forget(q->rid);
        } else if (q->flags & FLAG_MONGREL_KV) {
          serve_mongrel_kv(*slots[0], *q);
          forget(q->rid);
        } else {
          auto has_work = [&]() -> bool {
            if (!runs.empty() || !lane_q.empty()) return true;
            if (draining()) return false;
            std::lock_guard<std::mutex> lk(in.mu);
            return !in.queue.empty();
          };
          auto yield_step = [&]() {
            receive(false);
            admit_waiters(ready_group(pending));
            // A ready slot must not sleep when all pool lanes are parked.
            step_pool_lanes(q->control.parked());
            // lanes are running and one is idle: the slot request joins them at this round boundary
            if (slot_m && !runs.empty() && slot_m->pos + 9 + lane_min_out <= lanes[0]->cap)
              for (uint32_t k = 0; k < lanes.size(); k++)
                if (!lane_busy(k)) { slot_m->handoff_now = true; break; }
          };
          struct YieldGuard {
            Server& s;
            ~YieldGuard() {
              s.in_slot = false;
              for (auto& sl : s.slots) { sl->has_yield_work = nullptr; sl->on_round_yield = nullptr; }
            }
          } yg{*this};
          in_slot = true;
          for (auto& sl : slots) { sl->has_yield_work = has_work; sl->on_round_yield = yield_step; }
          if (!lone(*q, q)) forget(q->rid);
        }
        continue;
      }
      step_pool_lanes();
    }
  }

  void run() {
    auto& in = inbox_state();
    if (!slots.empty()) pcache().init(*slots[0]);
    in.start_reader(dankattn::proto::ReadOpts{.keep_images = !slots.empty() && slots[0]->vision != nullptr,
                                             .on_opbm = receive_opbm});
    if (pool) {
      run_pool();
      in.join();
      save_on_stop();
      return;
    }
    std::deque<ReqP> lone_q;
    Pending pending;
    for (;;) {
      Refused refused;
      {
        std::unique_lock<std::mutex> lk(in.mu);
        if (in.queue.empty() && lone_q.empty() && !in.closed && ready_group(pending) == pending.end())
          in.cv.wait_for(lk, std::chrono::seconds(pending.empty() ? 3600 : 1));
        if (in.closed && in.queue.empty() && lone_q.empty() && ready_group(pending) == pending.end()) break;
        for (auto& q : in.queue) {
          if (refuse_bad_ids(q, refused)) continue;
          if (q->flags & 2) pending[q->grp0].push_back(q);
          else lone_q.push_back(q);
        }
        in.queue.clear();
      }
      send_refused(refused);
      expire_groups(pending);
      auto ready = ready_group(pending);
      if (ready != pending.end() && (lone_q.empty() || ready->second.back()->arrived <= lone_q.front()->arrived)) {
        dispatch_group(pending, ready);
      } else if (!lone_q.empty()) {
        auto q = lone_q.front();
        lone_q.pop_front();
        if (q->cancel) cancel_queued(*q);
        else if (q->flags & FLAG_THOUSAND_MINDS) serve_minds(*slots[0], *q);
        else if (q->flags & FLAG_MONGREL_KV) serve_mongrel_kv(*slots[0], *q);
        else lone(*q);
        forget(q->rid);
      }
    }
    in.join();
    save_on_stop();
  }
  // A clean stop (stdin closed: qwen4_serve.sh stop, the front end's --idle-unload sleep) keeps slot 0's
  // conversation in the SSD prefix cache for the next start, as the Hy4 and ERNIE servers do. No-op with
  // DANKATTN_PCACHE=0, under PC_MIN tokens, or with images in the conversation.
  void save_on_stop() {
    pcache().wait_save();
    pcache().wait_load();
    if (!slots.empty()) slots[0]->drain_df2_ckpt_drop();
    if (!slots.empty()) pcache().save(*slots[0]);  // synchronous; logs "pcache: saved ..."
  }
};

int main(int argc, char** argv) {
  uint32_t cap = argc > 3 ? atoi(argv[3]) : 131072;
  auto env = [](const char* k, long d) { return getenv(k) ? atol(getenv(k)) : d; };
  Server S;
  // Conversation slots (DANKATTN_SLOTS, default 1): each keeps one conversation's caches, so
  // requests that alternate between conversations do not re-prefill each other's context.
  // All slots share the weights and the per-step scratch; a slot costs only its own state.
  const uint32_t NS = uint32_t(std::max(1L, env("DANKATTN_SLOTS", 1)));
  S.KEEP_MIN = size_t(env("DANKATTN_SLOT_KEEP", 2048));
  S.LOSE_MAX = size_t(env("DANKATTN_SLOT_LOSE", 256));
  S.group_wait_s = double(env("DANKATTN_GROUP_WAIT_S", 60));
  S.slot_protect_s = double(env("DANKATTN_SLOT_PROTECT_S", 600));
  S.lane_min_out = size_t(env("DANKATTN_LANE_MIN_OUT", 2048));
  S.share_prefix = env("DANKATTN_SHARE_PREFIX", 1) != 0;
  S.lane_spec = env("DANKATTN_LANE_SPEC", 1) != 0;
  S.handoff = env("DANKATTN_HANDOFF", 1) != 0;
  const uint32_t NL = uint32_t(std::clamp<long>(env("DANKATTN_LANES", 0), 0, qwen::NSLOT));
  const uint32_t lcap = uint32_t(std::min<long>(env("DANKATTN_LANE_CAP", 16384), cap));
  S.base_cap = lcap;
  S.pool = NL > 0 && env("DANKATTN_POOL", 0) != 0;
  if (NS == 1 && S.pool && env("DANKATTN_LANE_BORROW", 1))
    S.loan = dankattn::plan::loan(cap, lcap, NL);
  S.slots.emplace_back(new qwen::Model(argv[1], cap, nullptr, S.loan.count != 0));
  if (S.slots[0]->kv_cap < cap && !S.slots[0]->elastic) S.loan = {};
  // extra slots hold shorter conversations by default (DANKATTN_SLOT_CAP tokens, default cap / 2)
  const uint32_t cap2 = getenv("DANKATTN_SLOT_CAP") ? std::min<uint32_t>(cap, atoi(getenv("DANKATTN_SLOT_CAP"))) : cap / 2;
  for (uint32_t i = 1; i < NS; i++) S.slots.emplace_back(new qwen::Model(argv[1], cap2, S.slots[0].get()));
  // several slots share the RAM: fewer checkpoints each (branch points stay pinned regardless)
  if (NS > 1) for (auto& sl : S.slots) { sl->ckpt_keep = 4; sl->ckpt_far = 16384; }
  // checkpoint retention (~120 MB each): DANKATTN_CKPT_KEEP newest plus one every DANKATTN_CKPT_FAR tokens per slot,
  // DANKATTN_LANE_CKPT_KEEP / DANKATTN_LANE_CKPT_FAR per lane (far must be a multiple of the 1,024 spacing)
  for (auto& sl : S.slots) {
    sl->ckpt_keep = size_t(env("DANKATTN_CKPT_KEEP", long(sl->ckpt_keep)));
    sl->ckpt_far = size_t(env("DANKATTN_CKPT_FAR", long(sl->ckpt_far)));
  }
  // Every lane retains its original allocation for full-slot operation.
  for (uint32_t i = 0; i < NL; i++) {
    S.lanes.emplace_back(new qwen::Model(argv[1], lcap, S.slots[0].get(), i >= NL - S.loan.count));
    S.lanes.back()->ckpt_keep = size_t(env("DANKATTN_LANE_CKPT_KEEP", 2));
    S.lanes.back()->ckpt_far = size_t(env("DANKATTN_LANE_CKPT_FAR", 16384));
  }
  S.used.assign(NS, 0);
  S.slot_at.assign(NS, std::chrono::steady_clock::now() - std::chrono::hours(24));
  S.lane_used.assign(NL, 0);
  for (uint32_t i = 0; i < S.loan.count; ++i) {
    if (!S.lanes[NL - 1 - i]->prepare_loan(*S.slots[0], S.loan.limit, i)) {
      S.loan = {};
      break;
    }
  }
  {
    size_t tot = S.slots[0]->C.allocated;
    for (size_t i = 1; i < NS; i++) tot += S.slots[i]->C.allocated - S.slots[0]->C.allocated;
    for (auto& l : S.lanes) tot += l->C.allocated - S.slots[0]->C.allocated;
    fprintf(stderr, "dankattn: state buffers %.1f GiB in %u slot(s) and %u lane(s) of %u tokens\n", tot / 1073741824.0, NS, NL, lcap);
  }
  if (env("DANKATTN_WARM", 1) != 0) {
    // first use of each pipeline and code path costs ~0.3 s: pay it now, not on the first request
    const auto tw = std::chrono::steady_clock::now();
    std::vector<uint32_t> w(2100);
    for (size_t i = 0; i < w.size(); i++) w[i] = 1000 + uint32_t(i * 7919 % 50000);
    for (size_t n : {size_t(40), w.size()}) {
      S.slots[0]->generate(std::vector<uint32_t>(w.begin(), w.begin() + n), 6, true, [](uint32_t) { return true; }, nullptr);
      S.slots[0]->reset();
    }
    if (NL > 1) {
      std::vector<qwen::Model*> L;
      std::vector<std::vector<uint32_t>> t;
      for (auto& l : S.lanes) { l->feed({w.begin(), w.begin() + 40}, false); L.push_back(l.get()); t.push_back({w[40]}); }
      S.lanes[0]->forward_lanes(L, t, 0);
      for (auto& l : S.lanes) l->reset();
    }
    fprintf(stderr, "dankattn: warm-up %.0f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count());
  }
  fprintf(stderr, "dankattn: serving (cap %u tokens, mtp %s, %u conversation slots, %u lanes%s)\n", cap,
          S.slots[0]->has_mtp ? "on" : "off", NS, NL, S.pool ? ", pool" : "");
  {
    std::lock_guard<std::mutex> g(out_mu);
    put(0, READY);
    flush();
  }
  S.run();
  return 0;
}

}  // namespace serve
