// Shared serving inbox, OPMK mask queue, cancellation, adaptive prefill chunking,
// masked/logprobs sampling, and request completion helpers for all DankAttn engines.
#pragma once
#include "gpu_sample.h"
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
#include <unordered_map>
#include <utility>
#include <vector>

namespace dankattn::sched {

using Req = proto::Request;
using ReqP = std::shared_ptr<Req>;

// Thread-safe OPUS/OPCX/OPMK/OPFF packet reader, request inbox, cancel tracker, and control queue.
struct Inbox {
  struct CtrlMsg {
    bool is_ff = false;  // true: OPFF jump-forward token span; false: OPMK allowed-token list
    std::vector<uint32_t> ids;
  };

  std::mutex mu;
  std::condition_variable cv;
  std::deque<ReqP> queue;
  std::map<uint32_t, ReqP> live;
  std::map<uint32_t, std::deque<CtrlMsg>> mask_q;
  std::map<uint32_t, std::deque<std::vector<std::vector<uint32_t>>>> spec_mask_q;
  bool closed = false;
  std::thread reader_th;

  void start_reader(proto::ReadOpts opts = {}, FILE* in = stdin) {
    reader_th = std::thread([this, opts, in]() {
      for (;;) {
        auto q = std::make_shared<Req>();
        uint32_t ctrl_rid = 0;
        std::vector<uint32_t> mask_ids;
        std::vector<std::vector<uint32_t>> spec_masks;
        const auto kind = proto::read_packet(*q, ctrl_rid, opts, in, &mask_ids, &spec_masks);
        if (kind == proto::PacketKind::Eof) break;
        if (kind == proto::PacketKind::Cancel) {
          std::lock_guard<std::mutex> g(mu);
          if (auto it = live.find(ctrl_rid); it != live.end()) it->second->cancel = true;
          cv.notify_all();
          continue;
        }
        if (kind == proto::PacketKind::Mask || kind == proto::PacketKind::FastForward) {
          std::lock_guard<std::mutex> g(mu);
          if (live.count(ctrl_rid)) {
            mask_q[ctrl_rid].push_back(CtrlMsg{kind == proto::PacketKind::FastForward, std::move(mask_ids)});
            cv.notify_all();
          }
          continue;
        }
        if (kind == proto::PacketKind::SpecMasks) {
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
    live.erase(rid);
    mask_q.erase(rid);
    spec_mask_q.erase(rid);
  }

  void push_front(ReqP q) {
    std::lock_guard<std::mutex> g(mu);
    queue.push_front(std::move(q));
  }

  // Block until an OPMK mask or OPFF fast-forward span arrives for `rid`, or until cancelled / EOF.
  bool pop_ctrl(uint32_t rid, const std::atomic<bool>& cancel, bool& out_is_ff, std::vector<uint32_t>& out) {
    std::unique_lock<std::mutex> g(mu);
    cv.wait(g, [&] {
      if (closed || cancel.load()) return true;
      auto it = mask_q.find(rid);
      return it != mask_q.end() && !it->second.empty();
    });
    auto it = mask_q.find(rid);
    if (it == mask_q.end() || it->second.empty()) return false;
    out_is_ff = it->second.front().is_ff;
    out = std::move(it->second.front().ids);
    it->second.pop_front();
    return true;
  }

  // Block until an OPSM speculative mask batch arrives for `rid`, or until cancelled / EOF.
  bool pop_spec_masks(uint32_t rid, const std::atomic<bool>& cancel, std::vector<std::vector<uint32_t>>& out) {
    std::unique_lock<std::mutex> g(mu);
    cv.wait(g, [&] {
      if (closed || cancel.load()) return true;
      auto it = spec_mask_q.find(rid);
      return it != spec_mask_q.end() && !it->second.empty();
    });
    auto it = spec_mask_q.find(rid);
    if (it == spec_mask_q.end() || it->second.empty()) return false;
    out = std::move(it->second.front());
    it->second.pop_front();
    return true;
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

inline bool is_stop_token(uint32_t eos, const Req& q, uint32_t tok) {
  return tok == eos || std::find(q.stops.begin(), q.stops.end(), tok) != q.stops.end();
}

// Stops a reply stuck in an exact repetition: the last `limit` tokens all equal the token `p` before them
// for some period p <= 64 (0 = disabled). Shared across all DankAttn engines via DANKATTN_LOOP_GUARD.
struct LoopGuard {
  static constexpr uint32_t P = 64;
  uint32_t hist[P] = {}, run[P + 1] = {};
  uint64_t n = 0;
  bool push(uint32_t t, uint32_t limit) {
    if (!limit) return false;
    bool hit = false;
    for (uint32_t p = 1; p <= P; p++) {
      run[p] = (n >= p && hist[(n - p) % P] == t) ? run[p] + 1 : 0u;
      if (run[p] >= limit) hit = true;
    }
    hist[n % P] = t;
    n++;
    return hit;
  }
};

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

inline bool gpu_sample_enabled() {
  // Default on across all Metal 4 engines (bit-identical to CPU sampler, 1.5x faster on wide masks).
  // Set DANKATTN_GPU_SAMPLE=0 to fall back to the CPU sampler.
  static const bool use_gpu = !(getenv("DANKATTN_GPU_SAMPLE") && atoi(getenv("DANKATTN_GPU_SAMPLE")) == 0);
  return use_gpu;
}

inline bool can_gpu_sample_exact(const Req& req, bool has_mask) {
  const bool want_lp = (req.flags & 128u) != 0u;
  const bool has_pen = (req.flags & 256u) != 0u;
  return gpu_sample_enabled() && !has_pen && (has_mask || want_lp);
}

// Exact single-row sampler shared by both 1-row OPMK/logprobs/penalties and speculative verify rows.
inline uint32_t sample_row_exact(
    const Req& req, GpuSampler& gs, mtl::Ctx& C,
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
  // Only dispatch GPU sampler when an OPMK mask or logprobs are requested: plain unconstrained
  // decode (e.g. ERNIE-5.5) already has CPU-synced logits and avoids an extra GPU roundtrip/sync.
  if (can_gpu_sample_exact(req, allowed != nullptr)) {
    return gs.sample(
        C, logits_buf, logits_byte_off, vocab, allowed,
        eff_temp, eff_top_p, req.top_k, eff_min_p,
        req.seed, pos, want_lp, req.top_logprobs, out_lp, out_tops, mtl4, selected);
  }
  const float* lg = (const float*)((const uint8_t*)logits_buf.contents + logits_byte_off);
  static thread_local std::vector<float> adj;
  if (has_pen) {
    apply_penalties(req, lg, vocab, adj);
    lg = adj.data();
  }
  return sample::sample_and_logprobs(
      lg, vocab, allowed,
      eff_temp, eff_top_p, req.top_k, eff_min_p,
      req.seed, pos, want_lp, req.top_logprobs, out_lp, out_tops, selected);
}

// Batched exact GPU sampler for speculative verify rows (when !has_pen and GPU sampling applies).
// Returns false if CPU row-by-row fallback should be used instead.
inline bool sample_rows_exact_gpu(
    const Req& req, GpuSampler& gs, mtl::Ctx& C,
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
  gs.sample_batch(
      C, logits_buf, logits_byte_off, logits_row_stride, vocab, n_rows, allowed_rows,
      eff_temp, eff_top_p, req.top_k, eff_min_p, req.seed, pos0,
      want_lp, req.top_logprobs, out_rows, mtl4, selected_rows);
  return true;
}

// Jump-forward + masked/logprobs/penalty sampler: handles any queued OPFF forced-token spans in a single
// batched forward pass (`feed_ff_fn`) before sampling the next branching token under OPMK/logprobs/penalties.
// `emit_fn(tok)` returns true if the request should stop (EOS/stop/max_new/cap/cancel).
// `feed_ff_fn(toks)` feeds `toks` into the model and returns the byte offset of the final row in `logits_buf`.
// Returns false if the request ended or was cancelled during jump-forward / waiting for a mask.
template <typename EmitFn, typename FeedFfFn>
inline bool sample_or_jump_forward_gpu(
    Inbox& inbox, const Req& req, GpuSampler& gs, mtl::Ctx& C,
    id<MTLBuffer> logits_buf, size_t logits_byte_off, uint32_t vocab,
    float default_min_p, uint32_t& pos_ref, uint32_t& out_tok,
    EmitFn&& emit_fn, FeedFfFn&& feed_ff_fn, Mtl4Runtime* mtl4 = nullptr, uint32_t selected = UINT32_MAX) {
  const bool constrained = (req.flags & 64u) != 0u;
  const bool want_lp = (req.flags & 128u) != 0u;
  const bool has_pen = (req.flags & 256u) != 0u;
  std::vector<uint32_t> ctrl_ids;
  for (;;) {
    if (constrained) {
      bool is_ff = false;
      if (!inbox.pop_ctrl(req.rid, req.cancel, is_ff, ctrl_ids)) return false;
      if (is_ff) {
        if (ctrl_ids.empty()) continue;
        for (uint32_t t : ctrl_ids) {
          if (t >= vocab) return false;
        }
        std::vector<uint32_t> fed;
        fed.reserve(ctrl_ids.size());
        bool stopped = false;
        for (uint32_t t : ctrl_ids) {
          fed.push_back(t);
          if (has_pen) req.seen_counts[t]++;
          if (emit_fn(t)) { stopped = true; break; }
        }
        fflush(stdout);
        if (stopped) return false;
        logits_byte_off = feed_ff_fn(fed);
        if (req.cancel.load()) return false;
        continue;
      }
    }
    float lp_val = 0.0f;
    std::vector<std::pair<uint32_t, float>> tops;
    out_tok = sample_row_exact(
        req, gs, C, logits_buf, logits_byte_off, vocab,
        constrained ? &ctrl_ids : nullptr, default_min_p, pos_ref, lp_val, tops, mtl4, selected);
    if (has_pen) req.seen_counts[out_tok]++;
    if (want_lp) proto::send_logprob(req.rid, out_tok, lp_val, tops);
    return true;
  }
}

inline void finish_request(
    Inbox& inbox, const Req& req, uint32_t reused, uint32_t n_gen,
    uint32_t rounds, uint32_t accepted, bool length, double prefill_ms,
    std::chrono::steady_clock::time_point t0, const char* tag,
    const char* slot_kind, int slot_id, const char* extra_log = "") {
  const float wall = std::chrono::duration<float>(std::chrono::steady_clock::now() - t0).count() * 1e3f;
  proto::send_end(req.rid, reused, uint32_t(req.ids.size()), n_gen, rounds, accepted,
                  length ? 1u : 0u, float(prefill_ms), wall);
  if (tag && *tag) {
    fprintf(stderr, "%s: rid %u %s %d prompt %zu (reused %u, prefill %.0f ms) gen %u in %.0f ms%s\n",
            tag, req.rid, slot_kind ? slot_kind : "slot", slot_id, req.ids.size(),
            reused, prefill_ms, n_gen, wall, extra_log ? extra_log : "");
  }
  inbox.forget(req.rid);
}

}  // namespace dankattn::sched
