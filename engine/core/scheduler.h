// Shared serving inbox, OPMK mask queue, cancellation, adaptive prefill chunking,
// masked/logprobs sampling, and request completion helpers for all DankAttn engines.
#pragma once
#ifdef __OBJC__
#include "gpu_sample.h"
#endif
#include "loop_guard.h"
#include "proto.h"
#include "sample.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dankattn::sched {

// Owned by the serving thread. Row resumes sampling after a completed forward,
// Anchor resumes a draft after emitting its anchor, Spec resumes after a probe.
// Keep mask0 at a stable address for PackedMask even when active lanes move.
enum class Wait { None, Row, Anchor, Spec };
struct Control {
  Wait wait = Wait::None;
  std::chrono::steady_clock::time_point deadline{};
  std::vector<uint32_t> mask0;
  std::vector<float> row;
  uint32_t selected = UINT32_MAX;
  // The current row's unmasked sample belongs to this request, including
  // while parked. A mask or an explicit selection still takes precedence.
  uint32_t native = UINT32_MAX;

  bool parked() const { return wait != Wait::None; }
  int poll(int status, Wait phase, std::chrono::milliseconds timeout, const char** failure) {
    if (!status) {
      const auto now = std::chrono::steady_clock::now();
      if (!parked()) {
        wait = phase;
        deadline = now + timeout;
      }
      if (now < deadline) return 0;
      if (failure) *failure = "timed out waiting for decoding control";
      status = -1;
    }
    wait = Wait::None;
    return status;
  }
};

// Serving state belongs to the consumer, independent of wire cancellation.
struct Req : proto::Request {
  mutable Control control;
  mutable const char* failure = nullptr;
  bool input_row_rng = false;
  size_t closing = SIZE_MAX;

  bool start_thinking() {
    if (!(flags & 4u)) return false;
    if (budget || force.empty()) return true;
    closing = 0;
    return false;
  }
  uint32_t forced_token() const { return closing < force.size() ? force[closing] : UINT32_MAX; }
  void account_thinking(uint32_t t, bool& thinking, uint32_t& nthink) {
    if (closing < force.size()) { ++closing; return; }
    if (!thinking) return;
    if (t == think_end) thinking = false;
    else if (++nthink >= budget && !force.empty()) {
      thinking = false;
      closing = 0;
    }
  }
  bool exact_lane() const {
    return (flags & (64u | 128u | 256u)) || closing < force.size();
  }
};

inline void send_result(const Req& q, uint32_t reused, uint32_t n, uint32_t rounds,
                        uint32_t accepted, bool length, float prefill_ms, float wall_ms) {
  if (q.failure) return proto::send_err(q.rid, q.failure);
  proto::send_result(q, reused, n, rounds, accepted, length, prefill_ms, wall_ms);
}
using ReqP = std::shared_ptr<Req>;

// Thread-safe OPUS/OPCX/OPMK/OPFF packet reader, request inbox, cancel tracker, and control queue.
struct Inbox {
  struct CtrlMsg {
    bool is_ff = false;  // true: OPFF jump-forward token span; false: OPMK allowed-token list
    std::vector<uint32_t> ids, words;
  };

  std::mutex mu;
  std::condition_variable cv;
  std::deque<ReqP> queue;
  std::map<uint32_t, std::shared_ptr<proto::Request>> live;
  std::map<uint32_t, std::deque<CtrlMsg>> mask_q;
  std::map<uint32_t, std::deque<std::vector<std::vector<uint32_t>>>> spec_mask_q;
  bool closed = false;
  std::thread reader_th;

  void start_reader(proto::ReadOpts opts = {}, FILE* in = stdin) {
    reader_th = std::thread([this, opts, in]() {
      for (;;) {
        auto q = std::make_shared<Req>();
        uint32_t ctrl_rid = 0;
        std::vector<uint32_t> mask_ids, mask_words;
        std::vector<std::vector<uint32_t>> spec_masks;
        const auto kind = proto::read_packet(*q, ctrl_rid, opts, in, &mask_ids, &spec_masks, nullptr, &mask_words);
        if (kind == proto::PacketKind::Eof) break;
        if (kind == proto::PacketKind::Cancel) {
          std::lock_guard<std::mutex> g(mu);
          if (auto it = live.find(ctrl_rid); it != live.end()) it->second->cancel = true;
          cv.notify_all();
          continue;
        }
        if (kind == proto::PacketKind::Mask && mask_words.empty()) sample::canonicalize(mask_ids);
        if (kind == proto::PacketKind::Mask || kind == proto::PacketKind::FastForward) {
          std::lock_guard<std::mutex> g(mu);
          if (live.count(ctrl_rid)) {
            mask_q[ctrl_rid].push_back(CtrlMsg{kind == proto::PacketKind::FastForward, std::move(mask_ids),
                                                std::move(mask_words)});
            cv.notify_all();
          }
          continue;
        }
        if (kind == proto::PacketKind::SpecMasks) {
          for (auto& row : spec_masks) sample::canonicalize(row);
          std::lock_guard<std::mutex> g(mu);
          if (live.count(ctrl_rid)) {
            spec_mask_q[ctrl_rid].push_back(std::move(spec_masks));
            cv.notify_all();
          }
          continue;
        }
        q->arrived = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> g(mu);
        live[q->rid] = q;
        queue.push_back(std::move(q));
        cv.notify_all();
      }
      {
        std::lock_guard<std::mutex> g(mu);
        closed = true;
      }
      cv.notify_all();
    });
  }

  void join() {
    if (reader_th.joinable()) reader_th.join();
  }

  void notify_all() { cv.notify_all(); }

  void forget(uint32_t rid) {
    std::lock_guard<std::mutex> g(mu);
    forget_locked(rid);
  }

  void forget_locked(uint32_t rid) {
    live.erase(rid);
    mask_q.erase(rid);
    spec_mask_q.erase(rid);
  }

  void push_front(ReqP q) {
    std::lock_guard<std::mutex> g(mu);
    queue.push_front(std::move(q));
  }

  // Per packet. Unrelated inbox traffic never extends a parked deadline.
  std::chrono::milliseconds control_timeout{5000};

  // Block until an OPMK mask or OPFF fast-forward span arrives for `rid`, or until cancelled / EOF.
  bool pop_ctrl(uint32_t rid, const std::atomic<bool>& cancel, bool& out_is_ff, std::vector<uint32_t>& out,
                const char** failure = nullptr) {
    std::unique_lock<std::mutex> g(mu);
    if (!cv.wait_for(g, control_timeout, [&] {
      if (closed || cancel.load()) return true;
      auto it = mask_q.find(rid);
      return it != mask_q.end() && !it->second.empty();
    })) {
      if (failure) *failure = "timed out waiting for decoding control";
      return false;
    }
    if (cancel.load()) return false;
    auto it = mask_q.find(rid);
    if (it == mask_q.end() || it->second.empty()) return false;
    auto& msg = it->second.front();
    out_is_ff = msg.is_ff;
    out = std::move(msg.ids);
    // Each new control replaces the previous association, including OPFF
    // and unrestricted OPMK. Only the consuming lane accesses packed_mask.
    live.at(rid)->packed_mask = {&out, std::move(msg.words)};
    it->second.pop_front();
    return true;
  }

  // Validate the whole jump outside the inbox lock, before any consumer
  // emits tokens, updates penalties or feeds a prefix to the model.
  template<class Request>
  bool pop_checked_ctrl(const Request& req, uint32_t vocab, bool& is_ff, std::vector<uint32_t>& ids) {
    const char** error = nullptr;
    if constexpr (requires { req.failure; }) error = &req.failure;
    return pop_ctrl(req.rid, req.cancel, is_ff, ids, error) && (!is_ff || req.accept_jump(ids, vocab));
  }

  // Nonblocking check for an OPMK/OPFF control packet: returns 1 if popped, 0 if pending, -1 if closed/cancelled.
  int try_pop_ctrl(uint32_t rid, const std::atomic<bool>& cancel, bool& out_is_ff, std::vector<uint32_t>& out) {
    std::lock_guard<std::mutex> g(mu);
    if (cancel.load()) return -1;
    auto it = mask_q.find(rid);
    if (it != mask_q.end() && !it->second.empty()) {
      auto& msg = it->second.front();
      out_is_ff = msg.is_ff;
      out = std::move(msg.ids);
      live.at(rid)->packed_mask = {&out, std::move(msg.words)};
      it->second.pop_front();
      return 1;
    }
    return (closed || cancel.load()) ? -1 : 0;
  }

  int try_pop_spec_masks(uint32_t rid, const std::atomic<bool>& cancel,
                         std::vector<std::vector<uint32_t>>& out) {
    std::lock_guard<std::mutex> g(mu);
    if (cancel.load()) return -1;
    auto it = spec_mask_q.find(rid);
    if (it == spec_mask_q.end() || it->second.empty()) return closed ? -1 : 0;
    out = std::move(it->second.front());
    it->second.pop_front();
    return 1;
  }

  // Avoid switching model slots just to poll. Consumption still rechecks
  // cancellation under mu. A timed-out lane runs once to report its error.
  bool runnable(const Req& q) {
    const auto& c = q.control;
    if (!c.parked() || q.cancel || std::chrono::steady_clock::now() >= c.deadline) return true;
    std::lock_guard<std::mutex> g(mu);
    auto ready = [&](const auto& queues) {
      auto it = queues.find(q.rid);
      return it != queues.end() && !it->second.empty();
    };
    return closed || (c.wait == Wait::Spec ? ready(spec_mask_q) : ready(mask_q));
  }

  // Only used when all lanes are parked. Bound a missed wakeup or a
  // queued request that cannot yet get a slot to one scheduler tick.
  void idle_tick() {
    std::unique_lock<std::mutex> lock(mu);
    if (!closed) cv.wait_for(lock, std::chrono::milliseconds(1));
  }

  // Block until an OPSM speculative mask batch arrives for `rid`, or until cancelled / EOF.
  bool pop_spec_masks(uint32_t rid, const std::atomic<bool>& cancel, std::vector<std::vector<uint32_t>>& out,
                      const char** failure = nullptr) {
    std::unique_lock<std::mutex> g(mu);
    if (!cv.wait_for(g, control_timeout, [&] {
      if (closed || cancel.load()) return true;
      auto it = spec_mask_q.find(rid);
      return it != spec_mask_q.end() && !it->second.empty();
    })) {
      if (failure) *failure = "timed out waiting for decoding control";
      return false;
    }
    if (cancel.load()) return false;
    auto it = spec_mask_q.find(rid);
    if (it == spec_mask_q.end() || it->second.empty()) return false;
    out = std::move(it->second.front());
    it->second.pop_front();
    return true;
  }

  // Prefill has its own scheduling pass. A resumed lane still has work
  // on the previous anchor, so the caller must skip its usual emission.
  template<class Active>
  std::vector<size_t> decoding_lanes(const std::vector<Active>& active) {
    std::vector<size_t> ready;
    bool all_parked = !active.empty();
    for (size_t i = 0; i < active.size(); ++i) {
      const auto& a = active[i];
      if (!a.q->control.parked()) all_parked = false;
      if (!a.prefilling && !a.q->cancel && runnable(*a.q)) ready.push_back(i);
    }
    if (ready.empty() && all_parked) idle_tick();
    return ready;
  }

  // A synchronous slot keeps its continuation on the stack. Each yield
  // admits new arrivals and advances the pool by one scheduler turn.
  template<class Yield>
  void yield_control(const Req& q, Yield&& advance) {
    while (!runnable(q)) {
      if (!advance()) idle_tick();
    }
  }

  // Wait while idle until either EOF or a queued request is ready (and `extra_ready()` is true).
  // Returns false when the stream is closed and the inbox is empty.
  template <typename Pred>
  bool wait_for_work(Pred&& extra_ready) {
    std::unique_lock<std::mutex> g(mu);
    cv.wait(g, [&] { return closed || (!queue.empty() && extra_ready()); });
    return !(queue.empty() && closed);
  }

  bool wait_for_work() {
    return wait_for_work([] { return true; });
  }
};

inline bool is_stop_token(uint32_t eos, const proto::Request& q, uint32_t tok) {
  return tok == eos || std::find(q.stops.begin(), q.stops.end(), tok) != q.stops.end();
}

// Adaptive prefill chunk size: full `max_pf` when no lanes are decoding; shrinks to `dec_chunk`
// (or half `dec_chunk` when 2+ lanes decode) to bound inter-token latency on active streams.
inline uint32_t adaptive_pf_chunk(uint32_t max_pf, uint32_t dec_chunk, uint32_t min_chunk,
                                  uint32_t n_decoding, uint32_t align = 1u) {
  if (n_decoding == 0u) return max_pf;
  const uint32_t cap = (n_decoding >= 2u) ? std::max<uint32_t>(64u, dec_chunk / 2u) : dec_chunk;
  const uint32_t aligned = (align > 1u) ? ((cap / align) * align) : cap;
  return std::min(max_pf, std::max(min_chunk, aligned));
}

// Apply frequency_penalty, presence_penalty, repetition_penalty, and logit_bias into a reusable scratch buffer.
inline void apply_penalties(const Req& req, const float* src, uint32_t vocab, std::vector<float>& dst) {
  dst.resize(vocab);
  if (vocab > 0) std::memcpy(dst.data(), src, size_t(vocab) * sizeof(float));
  if ((req.freq_pen != 0.0f || req.pres_pen != 0.0f || req.rep_pen != 1.0f) && !req.seen_counts.empty()) {
    for (const auto& [tid, cnt] : req.seen_counts) {
      if (tid >= vocab) continue;
      float v = dst[tid];
      if (req.rep_pen != 1.0f) v = (v > 0.0f) ? (v / req.rep_pen) : (v * req.rep_pen);
      if (req.freq_pen != 0.0f) v -= req.freq_pen * float(cnt);
      if (req.pres_pen != 0.0f) v -= req.pres_pen;
      dst[tid] = v;
    }
  }
  for (const auto& [tid, bias] : req.logit_bias) {
    if (tid < vocab) dst[tid] += bias;
  }
}

#ifdef __OBJC__
inline bool gpu_sample_enabled() {
  // Default on across all Metal 4 engines.
  // Set DANKATTN_GPU_SAMPLE=0 to fall back to the CPU sampler.
  static const bool use_gpu = !(getenv("DANKATTN_GPU_SAMPLE") && atoi(getenv("DANKATTN_GPU_SAMPLE")) == 0);
  return use_gpu;
}

template <class Request>
inline bool can_gpu_sample_exact(const Request& req, bool has_mask) {
  const bool want_lp = (req.flags & 128u) != 0u;
  const bool has_pen = (req.flags & 256u) != 0u;
  return gpu_sample_enabled() && !has_pen && (req.input_row_rng || has_mask || want_lp);
}

// Exact single-row sampler shared by both 1-row OPMK/logprobs/penalties and speculative verify rows.
template <class Request>
inline uint32_t sample_row_exact(
    Request& req, GpuSampler& gs, mtl::Ctx& C,
    id<MTLBuffer> logits_buf, size_t logits_byte_off, uint32_t vocab,
    const std::vector<uint32_t>* allowed, float default_min_p, uint32_t pos,
    float& out_lp, std::vector<std::pair<uint32_t, float>>& out_tops,
    Mtl4Runtime* mtl4 = nullptr, uint32_t selected = UINT32_MAX) {
  const bool want_lp = (req.flags & 128u) != 0u;
  const bool has_pen = (req.flags & 256u) != 0u;
  out_lp = 0.0f;
  out_tops.clear();
  const float eff_temp = req.temp > 0.0f ? req.temp : 0.0f;
  const float eff_top_p = (req.top_p > 0.0f && req.top_p <= 1.0f) ? req.top_p : 1.0f;
  const float eff_min_p = req.min_p >= 0.0f ? req.min_p : default_min_p;
  // Use GPU sampling for Hy4/Inkling2 exact rows and for masks/logprobs. Plain unconstrained
  // decode (e.g. ERNIE-5.5) already has CPU-synced logits and avoids an extra GPU roundtrip/sync.
  // Hy4 and Inkling2 key Gumbel noise by the input row.
  if (req.input_row_rng && pos) --pos;
  auto checked = [&](uint32_t tok) {
    if (tok == UINT32_MAX) {
      req.failure = "sampling failed: no valid token in logits or mask";
      // Direct sampler clients also use cancel as their stop signal.
      if constexpr (!std::is_const_v<Request>) req.cancel = true;
    }
    return tok;
  };
  if (can_gpu_sample_exact(req, allowed != nullptr)) {
    return checked(gs.sample(
        C, logits_buf, logits_byte_off, vocab, allowed,
        eff_temp, eff_top_p, req.top_k, eff_min_p,
        req.seed, pos, want_lp, req.top_logprobs, out_lp, out_tops, mtl4, selected, &req.packed_mask));
  }
  const float* lg = (const float*)((const uint8_t*)logits_buf.contents + logits_byte_off);
  static thread_local std::vector<float> adj;
  if (has_pen) {
    apply_penalties(req, lg, vocab, adj);
    lg = adj.data();
  }
  return checked(sample::sample_and_logprobs(
      lg, vocab, allowed,
      eff_temp, eff_top_p, req.top_k, eff_min_p,
      req.seed, pos, want_lp, req.top_logprobs, out_lp, out_tops, selected));
}

// Batched exact GPU sampler for speculative verify rows (when !has_pen and GPU sampling applies).
// Returns false if CPU row-by-row fallback should be used instead.
template <class Request>
inline bool sample_rows_exact_gpu(
    Request& req, GpuSampler& gs, mtl::Ctx& C,
    id<MTLBuffer> logits_buf, size_t logits_byte_off, uint32_t logits_row_stride, uint32_t vocab,
    uint32_t n_rows, const std::vector<const std::vector<uint32_t>*>& allowed_rows,
    float default_min_p, uint32_t pos0,
    std::vector<GpuSampler::BatchRowOut>& out_rows,
    Mtl4Runtime* mtl4 = nullptr, const uint32_t* selected_rows = nullptr) {
  if (n_rows <= 1u) return false;
  bool has_mask = false;
  for (uint32_t r = 0; r < n_rows && r < allowed_rows.size(); r++) {
    if (allowed_rows[r] != nullptr) { has_mask = true; break; }
  }
  if (!can_gpu_sample_exact(req, has_mask)) return false;
  const bool want_lp = (req.flags & 128u) != 0u;
  const float eff_temp = req.temp > 0.0f ? req.temp : 0.0f;
  const float eff_top_p = (req.top_p > 0.0f && req.top_p <= 1.0f) ? req.top_p : 1.0f;
  const float eff_min_p = req.min_p >= 0.0f ? req.min_p : default_min_p;
  if (req.input_row_rng) {
    if (pos0 == 0u) return false;
    --pos0;
  }
  gs.sample_batch(
      C, logits_buf, logits_byte_off, logits_row_stride, vocab, n_rows, allowed_rows,
      eff_temp, eff_top_p, req.top_k, eff_min_p, req.seed, pos0,
      want_lp, req.top_logprobs, out_rows, mtl4, selected_rows, &req.packed_mask);
  return true;
}

#endif

// batch may already contain the emitted anchor. Its row counts against
// room even though the model position won't move until after publication.
template<class Request, class Emit>
inline bool emit_jump(const Request& req, const std::vector<uint32_t>& ids,
                      std::vector<uint32_t>& batch, size_t room, bool* length, Emit&& emit) {
  batch.reserve(std::min(room, batch.size() + ids.size()));
  bool stop = false;
  for (uint32_t t : ids) {
    if (batch.size() >= room || req.cancel) break;
    if constexpr (requires { req.forced_token(); }) {
      if (req.forced_token() != UINT32_MAX && req.forced_token() != t) {
        req.failure = "jump-forward conflicts with thinking closure";
        stop = true;
        break;
      }
    }
    // An OPFF token is the only branch at this position.
    if (req.flags & 128u) proto::send_logprob(req.rid, t, 0.0f, {});
    batch.push_back(t);
    if (req.flags & 256u) req.seen_counts[t]++;
    if (emit(t)) { stop = true; break; }
  }
  fflush(stdout);
  if (stop || req.cancel) return false;
  if (batch.size() < room) return true;
  if (length) *length = true;
  return false;
}

// A true result keeps the lane alive. Only publish out_tok when !parked().
// Save the current row on a miss, including after an OPFF feed. Restore
// into row zero on resume only if the sampler actually needs the logits.
template <class EmitFn, class FeedFfFn, class SampleFn>
inline bool sample_or_jump(
    Inbox& inbox, const Req& req, float* logits, size_t logits_byte_off, uint32_t vocab,
    uint32_t& pos_ref, uint32_t& out_tok, EmitFn&& emit_fn, FeedFfFn&& feed_ff_fn,
    uint32_t cap, bool& length, uint32_t selected, SampleFn&& sample) {
  auto& c = req.control;
  const bool constrained = (req.flags & 64u) != 0u;
  const bool want_lp = (req.flags & 128u) != 0u;
  const bool has_pen = (req.flags & 256u) != 0u;
  auto& ctrl_ids = c.mask0;
  for (;;) {
    if (req.cancel) { c.wait = Wait::None; return false; }
    if (pos_ref >= cap) { length = true; return false; }
    if (constrained) {
      bool is_ff = false;
      const int status = c.poll(inbox.try_pop_ctrl(req.rid, req.cancel, is_ff, ctrl_ids),
                                Wait::Row, inbox.control_timeout, &req.failure);
      if (status < 0) return false;
      if (!status) {
        if (c.row.empty()) {
          const float* src = logits + logits_byte_off / sizeof(float);
          c.row.assign(src, src + vocab);
          c.selected = selected;
        }
        return true;
      }
      if (!c.row.empty()) selected = c.selected;
      if (is_ff) {
        if (!req.accept_jump(ctrl_ids, vocab)) return false;
        if (ctrl_ids.empty()) continue;
        c.row.clear();  // The forward below replaces this row.
        std::vector<uint32_t> fed;
        if (!emit_jump(req, ctrl_ids, fed, cap - pos_ref, &length, emit_fn)) return false;
        logits_byte_off = feed_ff_fn(fed);
        if (req.cancel.load()) return false;
        continue;
      }
      if (selected == UINT32_MAX && req.forced_token() == UINT32_MAX &&
          c.native < vocab && ctrl_ids.empty() && !want_lp && !has_pen) {
        c.row.clear();
        out_tok = c.native;
        return true;
      }
      if (!c.row.empty()) {
        logits_byte_off = 0;
        std::memcpy(logits, c.row.data(), size_t(vocab) * sizeof(float));
        c.row.clear();
      }
    }
    float lp_val = 0.0f;
    std::vector<std::pair<uint32_t, float>> tops;
    if (req.forced_token() != UINT32_MAX) selected = req.forced_token();
    out_tok = sample(logits_byte_off, constrained ? &ctrl_ids : nullptr, lp_val, tops, selected);
    if (out_tok == UINT32_MAX) return false;
    if (has_pen) req.seen_counts[out_tok]++;
    if (want_lp) proto::send_logprob(req.rid, out_tok, lp_val, tops);
    return true;
  }
}

#ifdef __OBJC__
template <typename EmitFn, typename FeedFfFn>
inline bool sample_or_jump_forward_gpu(
    Inbox& inbox, const Req& req, GpuSampler& gs, mtl::Ctx& C,
    id<MTLBuffer> logits_buf, size_t logits_byte_off, uint32_t vocab,
    float default_min_p, uint32_t& pos_ref, uint32_t& out_tok,
    EmitFn&& emit_fn, FeedFfFn&& feed_ff_fn, uint32_t cap, bool& length,
    Mtl4Runtime* mtl4 = nullptr, uint32_t selected = UINT32_MAX) {
  return sample_or_jump(inbox, req, static_cast<float*>(logits_buf.contents), logits_byte_off, vocab,
                        pos_ref, out_tok, emit_fn, feed_ff_fn, cap, length, selected,
      [&](size_t off, const auto* ids, float& lp, auto& tops, uint32_t choice) {
        return sample_row_exact(req, gs, C, logits_buf, off, vocab, ids, default_min_p,
                                pos_ref, lp, tops, mtl4, choice);
      });
}
#endif

inline void finish_request(
    Inbox& inbox, const Req& req, uint32_t reused, uint32_t n_gen,
    uint32_t rounds, uint32_t accepted, bool length, double prefill_ms,
    std::chrono::steady_clock::time_point t0, const char* tag,
    const char* slot_kind, int slot_id, const char* extra_log = "") {
  const float wall = std::chrono::duration<float>(std::chrono::steady_clock::now() - t0).count() * 1e3f;
  sched::send_result(req, reused, n_gen, rounds, accepted, length, prefill_ms, wall);
  if (tag && *tag) {
    fprintf(stderr, "%s: rid %u %s %d prompt %zu (reused %u, prefill %.0f ms) gen %u in %.0f ms%s\n",
            tag, req.rid, slot_kind ? slot_kind : "slot", slot_id, req.ids.size(),
            reused, prefill_ms, n_gen, wall, extra_log ? extra_log : "");
  }
  inbox.forget(req.rid);
}

}  // namespace dankattn::sched
