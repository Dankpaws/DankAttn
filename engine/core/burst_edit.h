// Burst Speculative Editing: flat zero-allocation n-gram index + forward-cursor tracking +
// AIMD burst controller for code rewrites and multi-hunk edits.
//
// Pure C++20, zero platform/Metal dependencies so it can be unit-tested on any host.
// Supports both:
//   1. An explicit per-request prediction buffer (OpenAI `prediction` / file buffers),
//      where multiple buffers may be separated by SENTINEL (0xFFFFFFFF).
//   2. Implicit conversation-history continuations (replacing std::unordered_map Lookup).
//
// Every proposed token still goes through exact target verification; a stale or wrong
// proposal costs verify rows, never output correctness.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace dankattn {

struct FlatNgramIndex {
  static constexpr uint32_t N = 3;
  static constexpr uint32_t CAND = 64;
  static constexpr uint32_t MAXLEN = 64;
  static constexpr uint32_t NONE = 0xFFFFFFFFu;
  static constexpr uint32_t SENTINEL = 0xFFFFFFFFu;
  static constexpr uint32_t HBITS = 19, HSIZE = 1u << HBITS, HMASK = HSIZE - 1u;  // 512k buckets (2 MB)

  std::vector<uint32_t> head;  // lazily allocated to HSIZE on first insert
  std::vector<uint32_t> prev;  // intrusive chain per token position
  std::vector<uint32_t> tok;   // indexed tokens

  static uint64_t hash_ngram(const uint32_t* t) {
    uint64_t h = 1469598103934665603ull;
    for (uint32_t i = 0; i < N; i++) {
      h ^= t[i];
      h *= 1099598103934665603ull ^ 0x9e3779b97f4a7c15ull;  // FNV-like mixing
    }
    return h;
  }

  static uint32_t bucket_of(const uint32_t* t) {
    const uint64_t h = hash_ngram(t);
    return uint32_t((h ^ (h >> 32)) & HMASK);
  }

  static bool has_sentinel(const uint32_t* t) {
    for (uint32_t i = 0; i < N; i++) {
      if (t[i] == SENTINEL) return true;
    }
    return false;
  }

  void clear() {
    if (!head.empty()) std::fill(head.begin(), head.end(), NONE);
    prev.clear();
    tok.clear();
  }

  void truncate(size_t c) {
    if (c >= tok.size()) return;
    if (!head.empty()) {
      for (size_t p = tok.size(); p-- > std::max<size_t>(c, size_t(N));) {
        if (has_sentinel(&tok[p - N])) continue;
        const uint32_t b = bucket_of(&tok[p - N]);
        if (head[b] == uint32_t(p)) head[b] = prev[p];
      }
    }
    tok.resize(c);
    prev.resize(c);
  }

  void sync(const std::vector<uint32_t>& src, bool check_prefix = true) {
    size_t c = std::min(tok.size(), src.size());
    if (check_prefix) {
      size_t k = 0;
      while (k < c && tok[k] == src[k]) k++;
      c = k;
    }
    if (c < tok.size()) truncate(c);
    if (src.size() > tok.size()) {
      if (head.empty()) head.assign(HSIZE, NONE);
      const size_t old_sz = tok.size();
      tok.insert(tok.end(), src.begin() + long(old_sz), src.end());
      prev.resize(src.size(), NONE);
      for (size_t p = std::max<size_t>(old_sz, size_t(N)); p < src.size(); p++) {
        if (has_sentinel(&tok[p - N])) continue;
        const uint32_t b = bucket_of(&tok[p - N]);
        prev[p] = head[b];
        head[b] = uint32_t(p);
      }
    }
  }

  void build(const std::vector<uint32_t>& src) {
    clear();
    sync(src, false);
  }

  // Find longest backward match of `tail` in `tok`.
  // If `cursor != NONE`, candidates in the forward window `[cursor, cursor + fwd_win]`
  // receive a strong proximity preference so multi-hunk edits re-lock onto the next
  // unchanged line rather than jumping to duplicate boilerplate elsewhere in the file.
  uint32_t find(const std::vector<uint32_t>& tail, uint32_t* out_len,
                uint32_t cursor = NONE, uint32_t fwd_win = 512,
                bool* out_fwd_hit = nullptr, uint32_t* out_hits = nullptr) const {
    *out_len = 0;
    if (out_fwd_hit) *out_fwd_hit = false;
    if (out_hits) *out_hits = 0;
    if (tail.size() < N || head.empty() || tok.empty()) return NONE;
    if (has_sentinel(&tail[tail.size() - N])) return NONE;

    // 1) O(1) fast path: check exact cursor continuation first.
    if (cursor != NONE && cursor >= N && cursor < tok.size() && tok[cursor] != SENTINEL) {
      uint32_t m = 0;
      while (m < MAXLEN && m < cursor && m < tail.size() &&
             tok[cursor - 1 - m] != SENTINEL &&
             tok[cursor - 1 - m] == tail[tail.size() - 1 - m]) {
        m++;
      }
      if (m >= N) {
        *out_len = m;
        if (out_fwd_hit) *out_fwd_hit = true;
        if (out_hits) *out_hits = 1;
        return cursor;
      }
    }

    const uint32_t b = bucket_of(&tail[tail.size() - N]);
    uint32_t best = NONE;
    uint32_t best_len = 0;
    uint32_t best_score = 0;
    uint32_t best_dist = NONE;
    bool best_fwd = false;
    uint32_t hits = 0;

    uint32_t seen = 0;
    for (uint32_t p = head[b]; p != NONE && seen < CAND; p = prev[p], seen++) {
      if (p >= tok.size() || tok[p] == SENTINEL) continue;
      uint32_t m = 0;
      while (m < MAXLEN && m < p && m < tail.size() &&
             tok[p - 1 - m] != SENTINEL &&
             tok[p - 1 - m] == tail[tail.size() - 1 - m]) {
        m++;
      }
      if (m < N) continue;
      hits++;

      const bool in_fwd = (cursor != NONE && p >= cursor && p <= cursor + fwd_win);
      const uint32_t dist = in_fwd ? (p - cursor) : NONE;
      // Forward-window matches get +16 effective match length so a 3-4 token re-lock
      // right after an edited line beats a longer match far away in the file.
      const uint32_t score = m + (in_fwd ? 16u : 0u);

      bool better = false;
      if (score > best_score) {
        better = true;
      } else if (score == best_score) {
        if (in_fwd && best_fwd) {
          better = dist < best_dist;  // nearest forward line wins
        } else if (m > best_len) {
          better = true;
        }
      }
      if (better) {
        best = p;
        best_len = m;
        best_score = score;
        best_dist = dist;
        best_fwd = in_fwd;
      }
    }

    if (best == NONE) return NONE;
    *out_len = best_len;
    if (out_fwd_hit) *out_fwd_hit = best_fwd;
    if (out_hits) *out_hits = hits;
    return best;
  }
};

struct BurstEdit {
  enum Source : uint8_t { SRC_NONE = 0, SRC_PRED = 1, SRC_HIST = 2 };

  static constexpr uint32_t NB = 4;
  static constexpr uint32_t NONE = FlatNgramIndex::NONE;
  static constexpr uint32_t MAXLEN = FlatNgramIndex::MAXLEN;

  FlatNgramIndex hist_idx;
  FlatNgramIndex pred_idx;

  // EMA acceptance rates by match-length bucket (<=4, <=8, <=16, >16)
  double hist_rate[NB] = {0.30, 0.50, 0.70, 0.85};
  double pred_rate[NB] = {0.75, 0.85, 0.92, 0.96};

  // Forward-cursor state (per request). Keep independent pred/hist cursors so switching
  // between tool-framing / prediction buffers and file history preserves both locks.
  Source cursor_src = SRC_NONE;
  uint32_t cursor_pos = NONE;
  uint32_t cursor_age = 0;       // tokens emitted since last confirmed cursor match
  uint32_t pred_cursor_pos = NONE;
  uint32_t pred_cursor_age = 0;
  uint32_t hist_cursor_pos = NONE;
  uint32_t hist_cursor_age = 0;
  uint32_t burst_bet = 32;       // AIMD burst window (16..256)
  uint32_t cooldown = 0;         // verify rounds to wait after a bad burst
  uint32_t good = 0;             // consecutive accepted lookup/prediction tokens
  uint32_t bursts_seen = 0;      // successful bursts in this request (warms re-lock)
  uint32_t clean_bursts = 0;     // consecutive 100%-accepted bursts (gates >64 row bets)
  uint32_t burst_tokens = 0;     // accepted prediction-burst tokens (for OPUS telemetry)
  uint32_t burst_chunks = 0;     // prediction-burst verify rounds
  uint32_t burst_rollbacks = 0;  // prediction-burst rounds with < 100% acceptance

  // Short-burst mode (8..MAXM rows inside mode==1 verify, zero rollback)
  bool short_enabled = true;     // DANKATTN_SHORT_BURST (default 1 when enabled)
  double short_rate = 0.70;      // EMA of acceptance on short-burst extension rows (i >= Keff)
  uint32_t short_cap = 11;       // target draft count E in [7..31] (rows = E + 1 in [8..32])
  uint32_t short_hits = 0;       // consecutive short-burst rounds with accepted extension tokens
  uint32_t eff_smin = 16;        // adaptive mode==0 entry streak (16 -> 24 -> 32 on short-hunk rollbacks)

  // Configurable parameters
  bool enabled = true;           // DANKATTN_BURST_EDIT (default 1)
  bool pred_apply = true;        // true = OpenAI `prediction` (single-file apply), false = `speculate_buffers` (working set)
  uint32_t hist_smin = 16;       // min streak before bursting from history (legacy: 48)
  uint32_t pred_smin = 4;        // min streak before bursting from explicit prediction
  uint32_t fwd_win = 512;        // forward-cursor re-lock window in tokens
  uint32_t max_cursor_age = 512; // keep cursor warm across edits up to this many tokens

  static uint32_t bucket(uint32_t len) {
    return len <= 4 ? 0 : len <= 8 ? 1 : len <= 16 ? 2 : 3;
  }

  bool has_prediction() const { return !pred_idx.tok.empty(); }

  void reset_request() {
    pred_idx.clear();
    pred_apply = true;
    pred_rate[0] = 0.75; pred_rate[1] = 0.85; pred_rate[2] = 0.92; pred_rate[3] = 0.96;
    hist_rate[0] = 0.30; hist_rate[1] = 0.50; hist_rate[2] = 0.70; hist_rate[3] = 0.85;
    cursor_src = SRC_NONE;
    cursor_pos = NONE;
    cursor_age = 0;
    pred_cursor_pos = NONE;
    pred_cursor_age = 0;
    hist_cursor_pos = NONE;
    hist_cursor_age = 0;
    burst_bet = 32;
    cooldown = 0;
    good = 0;
    bursts_seen = 0;
    clean_bursts = 0;
    burst_tokens = 0;
    burst_chunks = 0;
    burst_rollbacks = 0;
    short_rate = 0.70;
    short_cap = 11;
    short_hits = 0;
    eff_smin = hist_smin;
  }

  void clear_all() {
    hist_idx.clear();
    reset_request();
  }

  void set_prediction(const std::vector<uint32_t>& pred, bool apply_mode = true) {
    reset_request();
    pred_apply = apply_mode;
    if (!pred.empty()) {
      pred_idx.build(pred);
      if (apply_mode) {
        cursor_src = SRC_PRED;
        cursor_pos = 0;  // bias initial match toward the top of the file in apply mode
        pred_cursor_pos = 0;
        short_cap = 15;  // explicit single-file prediction starts at full MAXM=16 short bursts
      }
      cursor_age = 0;
      burst_bet = 32;
    }
  }

  void sync_history(const std::vector<uint32_t>& hist) { hist_idx.sync(hist, true); }
  void truncate_history(size_t newsize) {
    hist_idx.truncate(newsize);
    if (cursor_src == SRC_HIST && cursor_pos != NONE && cursor_pos >= newsize) {
      cursor_src = SRC_NONE;
      cursor_pos = NONE;
    }
    if (hist_cursor_pos != NONE && hist_cursor_pos >= newsize) {
      hist_cursor_pos = NONE;
    }
  }

  struct Match {
    Source src = SRC_NONE;
    uint32_t pos = NONE;
    uint32_t len = 0;
    bool fwd_hit = false;
    uint32_t hits = 0;  // number of >=N-gram matches in the source index (1 = unique anchor)

    bool valid() const { return src != SRC_NONE && pos != NONE; }
    bool unique() const { return hits == 1u; }
  };

  const std::vector<uint32_t>& buf_of(Source s) const {
    return s == SRC_PRED ? pred_idx.tok : hist_idx.tok;
  }

  double rate_of(Source s, uint32_t len) const {
    return (s == SRC_PRED ? pred_rate : hist_rate)[bucket(len)];
  }

  void update_rate(Source s, uint32_t len, bool accepted) {
    if (s == SRC_NONE) return;
    double& r = (s == SRC_PRED ? pred_rate : hist_rate)[bucket(len)];
    r = 0.9 * r + 0.1 * (accepted ? 1.0 : 0.0);
  }

  // Query prediction buffer first (if present), then conversation history.
  Match find(const std::vector<uint32_t>& tail) const {
    Match pm, hm;

    const bool use_split = (enabled && short_enabled);
    if (has_prediction()) {
      const bool pc_warm = use_split ? (pred_cursor_pos != NONE && pred_cursor_age <= max_cursor_age)
                                     : (cursor_src == SRC_PRED && cursor_pos != NONE && cursor_age <= max_cursor_age);
      const uint32_t c = pc_warm ? (use_split ? pred_cursor_pos : cursor_pos) : NONE;
      pm.pos = pred_idx.find(tail, &pm.len, c, fwd_win, &pm.fwd_hit, &pm.hits);
      if (pm.pos != NONE) pm.src = SRC_PRED;
    }

    if (!hist_idx.tok.empty()) {
      const bool hc_warm = use_split ? (hist_cursor_pos != NONE && hist_cursor_age <= max_cursor_age)
                                     : (cursor_src == SRC_HIST && cursor_pos != NONE && cursor_age <= max_cursor_age);
      const uint32_t c = hc_warm ? (use_split ? hist_cursor_pos : cursor_pos) : NONE;
      hm.pos = hist_idx.find(tail, &hm.len, c, fwd_win, &hm.fwd_hit, &hm.hits);
      if (hm.pos != NONE) hm.src = SRC_HIST;
    }

    if (pm.valid()) {
      if (pred_apply) {
        // Explicit single-file prediction buffer wins unless history has a dramatically longer match
        // and prediction wasn't a forward-cursor hit.
        if (!hm.valid() || pm.fwd_hit || pm.len + 4 >= hm.len) return pm;
      } else {
        // Working-set mode (`speculate_buffers`): prefer history on equal/shorter matches so
        // in-session files and conversation history aren't overridden by unrelated workspace buffers.
        if (!hm.valid() || (pm.fwd_hit && !hm.fwd_hit) || pm.len > hm.len) return pm;
      }
    }
    return hm;
  }

  // Advance cursor by 1 token when continuing sequentially inside a draft chain.
  bool can_advance(const Match& m) const {
    if (!m.valid()) return false;
    const auto& b = buf_of(m.src);
    return m.pos < b.size() && b[m.pos] != FlatNgramIndex::SENTINEL;
  }

  uint32_t token_at(const Match& m) const { return buf_of(m.src)[m.pos]; }

  // Propose up to `max_k` verbatim continuation tokens from the explicit prediction buffer
  // (OpenAI `prediction` / `speculate_buffers`) after `hist + anchor`. Zero-cost no-op when no
  // prediction buffer is set. Returns true when at least one token was proposed.
  bool propose_prediction(const std::vector<uint32_t>& hist, uint32_t anchor, uint32_t max_k,
                          std::vector<uint32_t>& out, Match* out_match = nullptr) const {
    out.clear();
    if (!enabled || !has_prediction() || max_k == 0) return false;
    const size_t htail = std::min<size_t>(hist.size(), MAXLEN - 1u);
    std::vector<uint32_t> tail;
    tail.reserve(htail + 1u);
    if (htail > 0) tail.insert(tail.end(), hist.end() - long(htail), hist.end());
    tail.push_back(anchor);
    const bool use_split = (enabled && short_enabled);
    const bool cursor_warm = use_split ? (pred_cursor_pos != NONE && pred_cursor_age <= max_cursor_age)
                                       : (cursor_src == SRC_PRED && cursor_pos != NONE && cursor_age <= max_cursor_age);
    const uint32_t c = cursor_warm ? (use_split ? pred_cursor_pos : cursor_pos) : NONE;
    Match m;
    m.pos = pred_idx.find(tail, &m.len, c, fwd_win, &m.fwd_hit, &m.hits);
    if (m.pos == NONE) return false;
    m.src = SRC_PRED;
    const auto& buf = pred_idx.tok;
    for (uint32_t i = 0; i < max_k && m.pos + i < buf.size(); i++) {
      const uint32_t t = buf[m.pos + i];
      if (t == FlatNgramIndex::SENTINEL) break;
      out.push_back(t);
    }
    if (out.empty()) return false;
    if (out_match) *out_match = m;
    return true;
  }

  // Record verification outcome for a prediction proposal from `propose_prediction()`.
  void record_prediction_verify(const Match& m, uint32_t proposed, uint32_t accepted) {
    if (!m.valid() || proposed == 0) return;
    const uint32_t tested = std::min(proposed, accepted + 1u);
    for (uint32_t i = 0; i < tested; i++) update_rate(SRC_PRED, m.len + i, i < accepted);
    if (accepted > 0) {
      cursor_src = SRC_PRED;
      cursor_pos = m.pos + accepted;
      cursor_age = 0;
      pred_cursor_pos = m.pos + accepted;
      pred_cursor_age = 0;
      good += accepted;
      bursts_seen++;
    } else {
      cursor_age++;
      if (pred_cursor_pos != NONE) pred_cursor_age++;
      good = 0;
    }
    burst_tokens += accepted;
    burst_chunks++;
    if (accepted < proposed) burst_rollbacks++;
  }

  // Decide whether to enter the prefill-path burst verifier (16..max_rows tokens in one GPU pass).
  struct BurstPlan {
    bool fire = false;
    Source src = SRC_NONE;
    uint32_t pos = NONE;
    uint32_t len = 0;
    uint32_t rows = 0;  // total rows including anchor x (so rows-1 drafted tokens)
  };

  BurstPlan plan_burst(const std::vector<uint32_t>& tail, uint32_t remaining, uint32_t max_rows) const {
    BurstPlan bp;
    if (cooldown > 0) return bp;

    const uint32_t min_rows = (has_prediction() && pred_apply) ? 16u : 24u;
    if (remaining < min_rows) return bp;

    const Match m = find(tail);
    if (!m.valid()) return bp;

    const bool is_pred = (m.src == SRC_PRED);
    bool trigger = false;
    const uint32_t smin = short_enabled ? std::max(hist_smin, eff_smin) : hist_smin;
    const uint32_t relock_good = 4u;
    if (is_pred && pred_apply) {
      // Explicit single-file prediction buffer: trigger quickly unless EMA shows repeated rollbacks.
      const double rate = pred_rate[bucket(m.len)];
      if (rate >= 0.45) {
        if (m.len >= 6) trigger = true;
        else if (m.fwd_hit && m.len >= 4) trigger = true;
        else if (good >= pred_smin && m.len >= 3) trigger = true;
      }
    } else if (is_pred && enabled) {
      // Working-set buffers (`speculate_buffers`): conservative entry + EMA gate so high-divergence
      // tasks (e.g. template filling) don't thrash on rollback/re-feed.
      const double rate = pred_rate[bucket(m.len)];
      if (rate >= 0.50) {
        if (good >= smin && m.len >= 8) trigger = true;
        else if (bursts_seen > 0 && m.fwd_hit && m.len >= 6 && good >= relock_good) trigger = true;
      }
    } else if (!is_pred && enabled) {
      // Implicit history edit: much faster entry than legacy SMIN=48 once aligned.
      if (good >= smin && m.len >= 8) trigger = true;
      else if (bursts_seen > 0 && m.fwd_hit && m.len >= 6 && good >= relock_good) trigger = true;
    } else {
      // Legacy behavior (DANKATTN_BURST_EDIT=0)
      const uint32_t legacy_bet = good >= 512 ? 256 : good >= 256 ? 128 : good >= 128 ? 64 : 32;
      if (hist_smin > 0 && good >= hist_smin && m.len >= 16) {
        const auto& b = buf_of(m.src);
        uint32_t avail = 0;
        while (m.pos + avail < b.size() && b[m.pos + avail] != FlatNgramIndex::SENTINEL && avail < max_rows) avail++;
        uint32_t nr = std::min<uint32_t>({legacy_bet, max_rows, remaining, avail + 1u});
        if (nr >= 24u) {
          bp.fire = true;
          bp.src = m.src;
          bp.pos = m.pos;
          bp.len = m.len;
          bp.rows = nr;
        }
      }
      return bp;
    }

    if (!trigger) return bp;

    const auto& b = buf_of(m.src);
    uint32_t avail = 0;
    while (m.pos + avail < b.size() && b[m.pos + avail] != FlatNgramIndex::SENTINEL && avail < max_rows) avail++;

    const uint32_t target_bet = std::clamp<uint32_t>(burst_bet, min_rows, max_rows);
    const uint32_t nr = std::min<uint32_t>({target_bet, max_rows, remaining, avail + 1u});
    if (nr < min_rows) return bp;

    bp.fire = true;
    bp.src = m.src;
    bp.pos = m.pos;
    bp.len = m.len;
    bp.rows = nr;
    return bp;
  }

  // Update cursor + AIMD burst window after a burst verify of `nr` rows (1 anchor + nr-1 drafts)
  // where `accepted` draft tokens matched (0 <= accepted <= nr - 1).
  void on_burst_result(Source src, uint32_t start_pos, uint32_t nr, uint32_t accepted,
                       uint32_t max_rows, uint32_t match_len = 8) {
    const bool full = (accepted + 1u == nr);
    const bool fast_pred = (has_prediction() && pred_apply);
    if (full) {
      update_rate(src, match_len, true);
      cursor_src = src;
      cursor_pos = start_pos + accepted;
      cursor_age = 0;
      if (src == SRC_PRED) { pred_cursor_pos = start_pos + accepted; pred_cursor_age = 0; }
      else if (src == SRC_HIST) { hist_cursor_pos = start_pos + accepted; hist_cursor_age = 0; }
      good += accepted;
      bursts_seen++;
      clean_bursts++;
      // Ramp conservatively past 64 rows so rollback re-feed cost stays bounded on multi-hunk edits:
      // 32 -> 64 -> 96 -> 128 -> 256 only across consecutive 100%-clean bursts.
      uint32_t next_bet = burst_bet;
      if (burst_bet < 64u) next_bet = 64u;
      else if (burst_bet < 96u) next_bet = 96u;
      else if (clean_bursts >= 3u && burst_bet < 128u) next_bet = 128u;
      else if (clean_bursts >= 5u) next_bet = max_rows;
      burst_bet = std::min<uint32_t>(max_rows, next_bet);
      cooldown = 0;
      if (short_enabled) eff_smin = hist_smin;
    } else if (accepted >= 8u) {
      // Partial accept: we hit the start of an edit hunk! Keep the cursor locked right at
      // the edit boundary and step back to a nimble burst size instead of throwing away the lock.
      update_rate(src, match_len, true);
      cursor_src = src;
      cursor_pos = start_pos + accepted;
      cursor_age = 1;  // 1 bonus token emitted at the edit start
      if (src == SRC_PRED) { pred_cursor_pos = start_pos + accepted; pred_cursor_age = 1; }
      else if (src == SRC_HIST) { hist_cursor_pos = start_pos + accepted; hist_cursor_age = 1; }
      good = 0;
      bursts_seen++;
      clean_bursts = 0;
      burst_bet = std::clamp<uint32_t>(accepted, fast_pred ? 24u : 32u, 64u);
      cooldown = 0;
    } else {
      // Bad burst: step back briefly so DFlash2/MTP handles novel tokens without thrashing.
      update_rate(src, match_len, false);
      if (accepted == 0) update_rate(src, match_len, false);
      if (accepted > 0) {
        cursor_src = src;
        cursor_pos = start_pos + accepted;
        if (src == SRC_PRED) pred_cursor_pos = start_pos + accepted;
        else if (src == SRC_HIST) hist_cursor_pos = start_pos + accepted;
      }
      cursor_age += accepted + 1u;
      if (pred_cursor_pos != NONE) pred_cursor_age += accepted + 1u;
      if (hist_cursor_pos != NONE) hist_cursor_age += accepted + 1u;
      good = 0;
      clean_bursts = 0;
      burst_bet = fast_pred ? 24u : 32u;
      cooldown = (accepted == 0) ? 3u : 1u;
      if (short_enabled) {
        eff_smin = std::min<uint32_t>(32u, std::max(hist_smin, eff_smin) + 8u);
      }
    }
  }

  // Decide whether the mode==1 verify chain builder should short-burst past `keff` up to
  // `min(emax, 31)` drafts (up to MAXM rows = 16 or 32) without multiplicative `p *= pl` decay.
  // Returns 0 to use normal PMIN gating, or the target draft count E_cap in [keff+1 .. min(emax, 31)].
  uint32_t short_burst_cap(const Match& mlk, uint32_t keff, uint32_t agree,
                           bool tail_lk, uint32_t emax) const {
    if (!enabled || !short_enabled || !mlk.valid() || !can_advance(mlk)) return 0;
    const uint32_t max_e = std::min<uint32_t>(emax, 31u);
    if (keff >= max_e) return 0;

    const bool fast_pred = (mlk.src == SRC_PRED && pred_apply);
    const bool uniq = mlk.unique();
    // Unique anchors lock faster than repeated boilerplate, but SRC_HIST still requires >= 5
    // tokens and >= 2 DFlash2 agreements (or >= 8-token match) so short coincidences in novel
    // codegen don't pad dead verify rows.
    const uint32_t min_len = fast_pred ? 4u : (uniq ? 5u : 6u);
    if (mlk.len < min_len) return 0;

    const bool uniq_locked = fast_pred ? (uniq && tail_lk && (agree >= 1u || mlk.len >= 6u))
                                       : (uniq && tail_lk && (agree >= 2u || mlk.len >= 8u));
    const bool df2_locked = (agree >= 3u && tail_lk) || uniq_locked;
    const bool ctx_locked = fast_pred ? (mlk.len >= 6u || (mlk.fwd_hit && mlk.len >= 4u))
                                      : (agree >= 1u && ((good >= 8u && mlk.len >= 8u && tail_lk) ||
                                                         (good >= 6u && mlk.fwd_hit && mlk.len >= 6u)));

    if (df2_locked) {
      if (short_rate < 0.25) return 0;
    } else if (ctx_locked) {
      if (short_rate < 0.35 || short_cap <= 7u) return 0;
    } else {
      return 0;
    }

    // `short_cap` is authoritative for both history and apply mode so backoff works uniformly on
    // stale predictions (apply mode starts at 15 and ramps 15 -> 23 -> 31 only on real hits).
    uint32_t cap = short_cap;
    if (cap <= keff && df2_locked && short_rate >= 0.35) cap = 11u;
    if (mlk.len >= 12u || short_hits >= 1u) {
      cap = std::max<uint32_t>(cap, 15u);
    }
    cap = std::min<uint32_t>(cap, max_e);
    return cap > keff ? cap : 0u;
  }

  // Update short-burst cap & EMA after a mode==1 verify round that extended past `keff` (`E > keff`).
  void on_short_burst_result(uint32_t keff, uint32_t E, uint32_t accepted,
                             bool miss_was_lk = false, uint32_t emax = 15u) {
    if (E <= keff) return;
    const uint32_t max_e = std::min<uint32_t>(emax, 31u);
    if (accepted < keff) {
      if (miss_was_lk) {
        short_rate = 0.70 * short_rate;
        short_hits = 0;
        short_cap = (short_cap > 15u) ? 15u : (short_cap > 11u) ? 11u : 7u;
      } else {
        // DFlash2 missed before reaching the extension rows, so those extra verify rows were
        // still wasted GPU work. Decay gently so novel codegen throttles off without punishing
        // a single unlucky edit boundary.
        short_rate = 0.85 * short_rate;
        short_hits = 0;
        if (short_cap > 15u) short_cap = 15u;
        else if (short_cap > 11u) short_cap = 11u;
        else if (short_rate < 0.40) short_cap = 7u;
      }
      return;
    }
    const uint32_t ext = E - keff;
    const uint32_t ext_acc = accepted - keff;
    if (accepted == E) {
      short_rate = 0.85 * short_rate + 0.15 * 1.0;
      short_hits++;
      if (short_cap < 15u) short_cap = 15u;
      else if (max_e > 15u) short_cap = std::min<uint32_t>(max_e, short_cap < 23u ? 23u : max_e);
      short_cap = std::min<uint32_t>(short_cap, max_e);
      if (eff_smin > hist_smin) eff_smin = std::max(hist_smin, eff_smin - 8u);
    } else if (ext_acc >= 2u) {
      // Hunk boundary hit after accepting >= 2 extension tokens: stay nimble for next re-lock.
      const double frac = double(ext_acc) / double(ext);
      short_rate = 0.85 * short_rate + 0.15 * std::max(0.65, frac);
      short_hits++;
      short_cap = (max_e > 15u && ext_acc >= 8u) ? 15u : 11u;
    } else {
      // 0..1 extension tokens accepted: fast backoff so novel code throttles off in 2-3 misses.
      short_rate = 0.70 * short_rate;
      short_hits = 0;
      short_cap = (short_cap > 15u) ? 15u : (short_cap > 11u) ? 11u : 7u;
    }
  }

  // Skip the 2nd DFlash2 GPU draft pass (DF2_CHAIN) when short-burst is actively landing hits
  // and lookup already has a warm cursor lock to fill rows 7..15 on CPU for free.
  bool should_skip_df2_chain() const {
    return enabled && short_enabled && short_hits >= 1u && short_rate >= 0.45 && short_cap >= 11u &&
           cursor_src != SRC_NONE && cursor_pos != NONE && cursor_age == 0 && good >= 6u;
  }

  // Update cursor + good streak after a normal (non-burst) verify round.
  // `match_src[i]` / `match_pos[i]` record where each draft token came from (SRC_NONE if drafter-only).
  void on_verify_round(uint32_t E, uint32_t accepted,
                       const Source* match_src, const uint32_t* match_pos) {
    if (cooldown > 0) cooldown--;

    bool saw_cursor = false;
    bool saw_pred = false;
    bool saw_hist = false;
    for (uint32_t i = 0; i < accepted; i++) {
      if (match_src[i] != SRC_NONE) {
        good++;
        if (match_pos[i] != NONE) {
          cursor_src = match_src[i];
          cursor_pos = match_pos[i] + 1u;
          cursor_age = 0;
          saw_cursor = true;
          if (match_src[i] == SRC_PRED) {
            pred_cursor_pos = match_pos[i] + 1u;
            pred_cursor_age = 0;
            saw_pred = true;
          } else if (match_src[i] == SRC_HIST) {
            hist_cursor_pos = match_pos[i] + 1u;
            hist_cursor_age = 0;
            saw_hist = true;
          }
        }
      } else {
        good = 0;
      }
    }
    if (!saw_cursor) {
      cursor_age += accepted + 1u;
    }
    if (!saw_pred && pred_cursor_pos != NONE) {
      pred_cursor_age += accepted + 1u;
    }
    if (!saw_hist && hist_cursor_pos != NONE) {
      hist_cursor_age += accepted + 1u;
    }
    if (accepted < E) {
      good = 0;
    }
  }
};

}  // namespace dankattn
