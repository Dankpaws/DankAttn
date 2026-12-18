// Regression tests for Model::generate()'s deferred-commit state machine
// (dankattn::spec::CommitState in engine/core/spec_coord.h, used by engine/step.inc).
// Verifies at-most-once and at-least-once commit semantics across normal rounds,
// cancelled exact speculation (EOF on xh->ctrl(), forced-token stop, probe_masks abort),
// single-sync fused rounds, burst-edit, and round yields for both DFlash2 and MTP.
#include "core/spec_coord.h"
#include "core/proto.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <vector>

using dankattn::spec::CommitState;

namespace {

struct SimConfig {
  bool has_df2 = true;
  bool use_xh = false;
  bool single_sync = false;
  uint32_t max_new = 10;
  uint32_t K_draft = 4;
  uint32_t accept_per_round = 2;  // drafts accepted per verify (rows committed = a + 1)

  // Exact-speculation hooks (when use_xh == true):
  // ctrl_plan[round]: 0 = normal mask, 1 = EOF/cancel on ctrl1, 2 = forced span (stops in cb),
  //                   3 = forced span (EOF/ff2 on ctrl2), 4 = forced span (valid, continues to verify)
  std::vector<int> ctrl_plan;
  int probe_fail_round = -1;  // if >= 0, probe_masks() returns false on this round
  int cb_stop_after = -1;     // if >= 0, cb() returns false once emitted == cb_stop_after

  // Non-xh hooks:
  int burst_fire_round = -1;
  bool burst_meets_min = true;
  int yield_round = -1;
  bool yield_handoff = false;
};

struct SimResult {
  uint32_t pos = 0;
  uint32_t df2_ctx_pos = 0;
  uint32_t mtp_pos = 0;
  bool mtp_synced = true;
  uint32_t emitted = 0;
  uint32_t verifies = 0;
  uint32_t commits = 0;
  uint32_t mtp_accept_calls = 0;
  std::vector<uint32_t> verify_commit_counts;
};

SimResult run_sim(const SimConfig& cfg) {
  SimResult r;
  // Simulate prefill of 10 tokens (or 9 if xh && !observe so last prompt token is anchor).
  const uint32_t init_pos = cfg.use_xh ? 9u : 10u;
  r.pos = init_pos;
  r.df2_ctx_pos = init_pos;
  r.mtp_pos = init_pos - 1;  // MTP lags trunk by 1

  CommitState commit_st;
  uint32_t n = 0;
  std::vector<uint32_t> t_acc;
  std::deque<uint32_t> forced_q;
  int pending_verify_id = -1;
  uint32_t expected_pos = init_pos;

  auto do_commit = [&](uint32_t rows, bool fused) {
    assert(pending_verify_id >= 0);
    assert(size_t(pending_verify_id) < r.verify_commit_counts.size());
    r.verify_commit_counts[size_t(pending_verify_id)]++;
    assert(r.verify_commit_counts[size_t(pending_verify_id)] == 1 && "double commit detected");
    pending_verify_id = -1;
    r.commits++;
    r.pos += rows;
    expected_pos += rows;
    if (cfg.has_df2) r.df2_ctx_pos += rows;
    (void)fused;
  };

  auto settle = [&] {
    if (!commit_st.take_settle()) return;
    if (cfg.has_df2) {
      do_commit(commit_st.a_prev + 1, false);
      return;
    }
    do_commit(commit_st.a_prev + 1, false);
    if (!t_acc.empty()) {
      r.mtp_pos += uint32_t(t_acc.size());
      r.mtp_accept_calls++;
    }
  };

  auto cb = [&](uint32_t /*tok*/) -> bool {
    r.emitted++;
    if (cfg.cb_stop_after >= 0 && int(r.emitted) >= cfg.cb_stop_after) return false;
    return true;
  };

  int round = 0;
  while (n < cfg.max_new) {
    // 1. Burst-edit path (!xh)
    if (!cfg.use_xh && round == cfg.burst_fire_round) {
      if (commit_st.pending) settle();
      if (cfg.burst_meets_min) {
        const uint32_t burst_rows = std::min<uint32_t>(4u, cfg.max_new - n);
        r.pos += burst_rows;
        expected_pos += burst_rows;
        if (cfg.has_df2) r.df2_ctx_pos += burst_rows;
        else r.mtp_pos += burst_rows;
        commit_st.on_burst_done();
        bool go = true;
        for (uint32_t k = 0; k < burst_rows && go; k++) go = cb(100 + k) && ++n < cfg.max_new;
        round++;
        if (!go) break;
        continue;
      }
    }

    // 2. Drafting (+ bundled commit of previous non-fused verify)
    uint32_t appended = 0;
    if (cfg.has_df2) {
      if (commit_st.take_prefetched_draft()) {
        appended = cfg.K_draft - 1;
      } else {
        if (commit_st.take_draft_commit()) {
          do_commit(commit_st.a_prev + 1, false);
        }
        commit_st.after_draft();
        appended = cfg.K_draft - 1;
      }
    } else {
      if (commit_st.take_draft_commit()) {
        do_commit(commit_st.a_prev + 1, false);
        assert(!t_acc.empty());
        r.mtp_pos += uint32_t(t_acc.size());
        r.mtp_accept_calls++;
      }
      appended = cfg.K_draft - 1;
      r.mtp_pos += appended;
      commit_st.after_draft();
    }

    // 3. Exact speculation control message (xh && !forced_round)
    bool forced_round = !forced_q.empty();
    if (cfg.use_xh && !forced_round) {
      auto abort_before_verify = [&] {
        if (!cfg.has_df2) {
          r.mtp_pos -= appended;
          if (appended) r.mtp_synced = false;
        }
      };
      const int action = (size_t(round) < cfg.ctrl_plan.size()) ? cfg.ctrl_plan[size_t(round)] : 0;
      if (action == 1) {
        abort_before_verify();
        break;
      }
      if (action == 2 || action == 3 || action == 4) {
        const std::vector<uint32_t> forced_span = (action == 2) ? std::vector<uint32_t>{7, 8, 9}
                                                                : std::vector<uint32_t>{7, 8};
        bool go = true;
        for (uint32_t t : forced_span) {
          forced_q.push_back(t);
          if (!(go = cb(t) && ++n < cfg.max_new)) break;
        }
        if (!go) {
          abort_before_verify();
          break;
        }
        if (action == 3) {
          abort_before_verify();
          break;
        }
        forced_round = !forced_q.empty();
      }
    }

    // 4. Verify
    const bool fuse_round = cfg.single_sync && cfg.has_df2 && !cfg.use_xh && !forced_round && (cfg.max_new - n > 1u);
    const int vid = int(r.verifies++);
    r.verify_commit_counts.push_back(0);
    assert(pending_verify_id == -1 && "previous verify was dropped before next verify");
    pending_verify_id = vid;

    if (fuse_round) {
      const uint32_t a = std::min<uint32_t>(cfg.accept_per_round, cfg.max_new - n - 1u);
      do_commit(a + 1, true);
      commit_st.on_fused_verify(a);
      bool go = true;
      for (uint32_t k = 0; k < a && go; k++) go = cb(200 + k) && ++n < cfg.max_new;
      if (go) go = cb(300) && ++n < cfg.max_new;
      if (!go) break;
      commit_st.mark_prefetched_draft();
      if (round == cfg.yield_round && cfg.yield_handoff) break;
      round++;
      continue;
    }

    // Non-fused verify
    if (cfg.use_xh && !forced_round && round == cfg.probe_fail_round) {
      if (!cfg.has_df2) {
        r.mtp_pos -= appended;
        t_acc.clear();
        r.mtp_synced = false;
      }
      commit_st.mark_pending(0);
      break;
    }

    uint32_t a = 0;
    bool nt_forced = false;
    if (forced_round) {
      const uint32_t E = std::min<uint32_t>(uint32_t(forced_q.size()), cfg.K_draft);
      for (uint32_t i = 0; i < E; i++) forced_q.pop_front();
      a = E;
      if (!forced_q.empty()) {
        forced_q.pop_front();
        nt_forced = true;
      }
    } else {
      a = std::min<uint32_t>(cfg.accept_per_round, cfg.max_new - n - 1u);
    }

    commit_st.mark_pending(a);
    const uint32_t keep = std::min(a, appended);
    if (!cfg.has_df2) r.mtp_pos -= appended - keep;
    t_acc.clear();
    for (uint32_t k = keep; k < a; k++) t_acc.push_back(400 + k);
    t_acc.push_back(500);

    bool go = true;
    if (cfg.use_xh) {
      if (!forced_round) {
        for (uint32_t k = 0; k < a && go; k++) go = cb(600 + k) && ++n < cfg.max_new;
      }
      if (go && !nt_forced) go = cb(700) && ++n < cfg.max_new;
      if (!go) break;
      if (round == cfg.yield_round) {
        if (commit_st.pending) settle();
        if (cfg.yield_handoff) break;
      }
      round++;
      continue;
    }

    for (uint32_t k = 0; k < a && go; k++) go = cb(600 + k) && ++n < cfg.max_new;
    if (go) go = cb(700) && ++n < cfg.max_new;
    if (!go) break;
    if (round == cfg.yield_round) {
      if (commit_st.pending) settle();
      if (cfg.yield_handoff) break;
    }
    round++;
  }

  // Loop exit settle
  if (commit_st.pending) settle();

  // Final invariants:
  assert(!commit_st.pending && "pending must be false after loop exit");
  assert(pending_verify_id == -1 && "a verify was dropped without commit");
  assert(r.commits == r.verifies && "every verify must be committed exactly once");
  for (uint32_t c : r.verify_commit_counts) {
    assert(c == 1 && "every verify must have commit count == 1");
  }
  assert(r.pos == expected_pos);
  if (cfg.has_df2) assert(r.df2_ctx_pos == r.pos);
  if (!cfg.has_df2 && r.mtp_synced) assert(r.mtp_pos == r.pos - 1);
  return r;
}

void test_unit_state() {
  CommitState st;
  assert(st.first && !st.pending && !st.have_draft && !st.needs_draft_commit());
  assert(!st.take_draft_commit());
  assert(!st.take_settle());

  // Round 0: draft -> verify -> mark_pending
  st.after_draft();
  assert(!st.first && !st.pending);
  st.mark_pending(3);
  assert(st.pending && st.a_prev == 3 && st.needs_draft_commit());

  // Round 1: commit-and-draft consumes pending immediately
  assert(st.take_draft_commit());
  assert(!st.pending && !st.needs_draft_commit());
  st.after_draft();

  // If cancelled before verify: settle() MUST be a no-op!
  assert(!st.take_settle());
  // And a redundant take_draft_commit() is also a no-op!
  assert(!st.take_draft_commit());
}

void test_normal_rounds() {
  for (bool df2 : {true, false}) {
    SimConfig cfg;
    cfg.has_df2 = df2;
    cfg.max_new = 12;
    auto r = run_sim(cfg);
    assert(r.verifies == 4 && r.commits == 4 && r.emitted == 12);

    // Early stop via cb returning false
    cfg.cb_stop_after = 5;
    r = run_sim(cfg);
    assert(r.verifies == 2 && r.commits == 2 && r.emitted == 5);
  }
}

void test_exact_cancel_after_commit_before_verify() {
  // Exact Bug #3 scenario: round 0 verifies (pending=true), round 1 commits round 0 + drafts,
  // then xh->ctrl() returns false (EOF/cancel) before round 1 verify.
  for (bool df2 : {true, false}) {
    SimConfig cfg;
    cfg.has_df2 = df2;
    cfg.use_xh = true;
    cfg.max_new = 20;
    cfg.ctrl_plan = {0, 1};  // round 0 normal, round 1 EOF on ctrl1
    auto r = run_sim(cfg);
    assert(r.verifies == 1 && r.commits == 1);
    assert(r.pos == 9u + 3u);  // init_pos(9) + round0(a=2 -> 3 rows), NOT 9 + 6!
    if (df2) assert(r.df2_ctx_pos == r.pos);
    else assert(r.mtp_pos == r.pos - 1);
  }

  // Cancel on round 0 (first == true): zero verifies, zero commits.
  for (bool df2 : {true, false}) {
    SimConfig cfg;
    cfg.has_df2 = df2;
    cfg.use_xh = true;
    cfg.max_new = 20;
    cfg.ctrl_plan = {1};
    auto r = run_sim(cfg);
    assert(r.verifies == 0 && r.commits == 0 && r.pos == 9u);
    if (!df2) assert(r.mtp_pos == 8u);
  }
}

void test_exact_forced_token_stop() {
  // Round 0 normal (3 tokens emitted), round 1 commits round 0 + drafts, then ctrl1 returns
  // a forced span that hits cb_stop_after / max_new before verify.
  for (bool df2 : {true, false}) {
    SimConfig cfg;
    cfg.has_df2 = df2;
    cfg.use_xh = true;
    cfg.max_new = 5;  // round 0 emits 3 tokens, round 1 forced span of 3 hits max_new at 2nd token
    cfg.ctrl_plan = {0, 2};
    auto r = run_sim(cfg);
    assert(r.verifies == 1 && r.commits == 1 && r.emitted == 5);
    assert(r.pos == 9u + 3u);

    // Same via cb returning false during forced span
    cfg.max_new = 20;
    cfg.cb_stop_after = 4;
    r = run_sim(cfg);
    assert(r.verifies == 1 && r.commits == 1 && r.emitted == 4);
    assert(r.pos == 9u + 3u);

    // Forced span succeeds, then second ctrl2 returns EOF/ff2 before verify
    cfg.cb_stop_after = -1;
    cfg.ctrl_plan = {0, 3};
    r = run_sim(cfg);
    assert(r.verifies == 1 && r.commits == 1 && r.emitted == 5);
    assert(r.pos == 9u + 3u);

    // Forced span succeeds and proceeds to verify, then normal ctrl on next round
    cfg.ctrl_plan = {0, 4, 1};
    r = run_sim(cfg);
    assert(r.verifies == 2 && r.commits == 2);
  }
}

void test_exact_probe_masks_abort() {
  for (bool df2 : {true, false}) {
    // Round 0 probe_masks fails after verify: commits 1 anchor row, MTP skips empty encode_mtp.
    SimConfig cfg;
    cfg.has_df2 = df2;
    cfg.use_xh = true;
    cfg.max_new = 20;
    cfg.probe_fail_round = 0;
    auto r = run_sim(cfg);
    assert(r.verifies == 1 && r.commits == 1 && r.pos == 10u);
    if (!df2) assert(r.mtp_accept_calls == 0 && !r.mtp_synced);

    // Round 1 probe_masks fails after round 0 commit + round 1 verify: commits round 0 (3) + round 1 anchor (1).
    cfg.probe_fail_round = 1;
    r = run_sim(cfg);
    assert(r.verifies == 2 && r.commits == 2 && r.pos == 9u + 3u + 1u);
    if (!df2) assert(r.mtp_accept_calls == 1 && !r.mtp_synced);
  }
}

void test_single_sync_burst_and_yield() {
  // Single-sync fused rounds ending on a 1-token non-fused final round (max_new - n == 1)
  {
    SimConfig cfg;
    cfg.has_df2 = true;
    cfg.single_sync = true;
    cfg.max_new = 10;  // 3 + 3 + 3 (fused) + 1 (non-fused final)
    auto r = run_sim(cfg);
    assert(r.verifies == 4 && r.commits == 4 && r.emitted == 10);
  }
  // Single-sync + handoff_now
  {
    SimConfig cfg;
    cfg.has_df2 = true;
    cfg.single_sync = true;
    cfg.max_new = 20;
    cfg.yield_round = 1;
    cfg.yield_handoff = true;
    auto r = run_sim(cfg);
    assert(r.verifies == 2 && r.commits == 2);
  }
  // Single-sync + burst fire (both nr >= min_burst and nr < min_burst)
  for (bool meets_min : {true, false}) {
    SimConfig cfg;
    cfg.has_df2 = true;
    cfg.single_sync = true;
    cfg.max_new = 14;
    cfg.burst_fire_round = 1;
    cfg.burst_meets_min = meets_min;
    auto r = run_sim(cfg);
    assert(r.commits == r.verifies);
  }
  // Non-fused burst fire (settles pending before burst) + yield settle
  for (bool df2 : {true, false}) {
    SimConfig cfg;
    cfg.has_df2 = df2;
    cfg.max_new = 14;
    cfg.burst_fire_round = 1;
    cfg.burst_meets_min = true;
    auto r = run_sim(cfg);
    assert(r.commits == r.verifies);

    cfg.burst_fire_round = -1;
    cfg.yield_round = 1;
    cfg.yield_handoff = false;
    r = run_sim(cfg);
    assert(r.commits == r.verifies && r.emitted == 14);

    cfg.yield_handoff = true;
    r = run_sim(cfg);
    assert(r.verifies == 2 && r.commits == 2);
  }
}

// Exact forced-span boundary regression (C1): a forced span of length 16 (VMAX=16, EMAX=15)
// empties forced_q when popping the 16th forced token as nt_forced, while after_mask is
// still unconsumed. Tracking has_after_mask explicitly prevents calling ctrl() again (deadlock).
void test_exact_forced_span_boundaries() {
  constexpr uint32_t VMAX = 16;
  for (uint32_t flen : {1u, 15u, 16u, 17u, 31u, 32u, 33u}) {
    // Frontend sends: (1) OPFF of length flen, (2) OPMK after_mask, (3) OPMK for next token.
    struct Ctrl { bool ff; std::vector<uint32_t> ids; };
    std::deque<Ctrl> inbox;
    std::vector<uint32_t> ff_toks(flen);
    for (uint32_t i = 0; i < flen; i++) ff_toks[i] = 100u + i;
    inbox.push_back({true, ff_toks});
    inbox.push_back({false, {42u}});  // after_mask
    inbox.push_back({false, {43u}});  // mask after token 42

    std::deque<uint32_t> forced_q;
    std::vector<uint32_t> after_mask;
    bool has_after_mask = false;
    uint32_t n = 0;
    const uint32_t max_new = flen + 2u;  // all forced tokens + 42 + 43
    uint32_t emitted_42 = 0, emitted_43 = 0;
    uint32_t rounds = 0;

    while (n < max_new && rounds < 20u) {
      rounds++;
      const uint32_t EMAX = std::min<uint32_t>(VMAX - 1u, max_new - n - 1u);
      bool forced_round = !forced_q.empty() || has_after_mask;
      std::vector<uint32_t> xmask;
      if (!forced_round) {
        assert(!inbox.empty());  // would deadlock in production!
        auto msg = std::move(inbox.front());
        inbox.pop_front();
        if (msg.ff) {
          for (uint32_t t : msg.ids) {
            forced_q.push_back(t);
            if (++n >= max_new) break;
          }
          assert(!inbox.empty());
          auto msg2 = std::move(inbox.front());
          inbox.pop_front();
          assert(!msg2.ff);
          after_mask = std::move(msg2.ids);
          has_after_mask = true;
          forced_round = !forced_q.empty() || has_after_mask;
        } else {
          xmask = std::move(msg.ids);
        }
      }
      uint32_t E = 0;
      if (forced_round) {
        while (!forced_q.empty() && E < EMAX) {
          forced_q.pop_front();
          E++;
        }
      }
      uint32_t nt = 0;
      bool nt_forced = false;
      if (forced_round) {
        if (!forced_q.empty()) {
          nt = forced_q.front();
          forced_q.pop_front();
          nt_forced = true;
        } else {
          assert(has_after_mask);
          nt = after_mask[0];
          has_after_mask = false;
        }
      } else {
        nt = xmask[0];
      }
      if (!nt_forced) {
        if (nt == 42u) emitted_42++;
        if (nt == 43u) emitted_43++;
        n++;
      }
    }
    assert(n == max_new);
    assert(emitted_42 == 1u && emitted_43 == 1u);
    assert(forced_q.empty() && !has_after_mask && inbox.empty());
  }
}

void test_proto_validation_wave1() {
  using namespace dankattn::proto;
  Request q;
  q.ids = {1, 2, 3};
  q.force = {4, 5};
  q.prediction = {6, UINT32_MAX, 7};
  assert(bad_token_ids(q, 10u).empty());

  q.force = {4, 10u};
  assert(!bad_token_ids(q, 10u).empty());
  q.force = {4};

  q.prediction = {6, UINT32_MAX, 10u};
  assert(!bad_token_ids(q, 10u).empty());

  // Overflowing 32-bit image dimensions must be rejected as Eof instead of wrapping uint64_t.
  FILE* f = tmpfile();
  assert(f != nullptr);
  auto wr = [&](const void* p, size_t n) { assert(fwrite(p, 1, n, f) == n); };
  const uint32_t magic = MAGIC_REQ, rid = 1u, nids = 1u, tok = 1u;
  const uint32_t max_new = 4u, flags = 32u, nstops = 0u;
  struct { float temp, top_p; uint32_t top_k; uint64_t seed; } __attribute__((packed)) sp{0.0f, 1.0f, 0u, 1ull};
  const uint32_t n_imgs = 1u;
  // 2^31 * 2^31 * 4 * 768 wraps uint64_t to 0!
  const uint32_t hdr4[4] = {1u << 31, 1u << 31, 4u, 0u};
  const uint64_t ih = 0x1234ull;
  wr(&magic, 4); wr(&rid, 4); wr(&nids, 4); wr(&tok, 4);
  wr(&max_new, 4); wr(&flags, 4); wr(&nstops, 4);
  wr(&sp, sizeof sp);
  wr(&n_imgs, 4); wr(hdr4, 16); wr(&ih, 8);
  rewind(f);

  Request out_q;
  uint32_t ctrl_rid = 0;
  ReadOpts opts;
  opts.keep_images = true;
  assert(read_packet(out_q, ctrl_rid, opts, f) == PacketKind::Eof);
  fclose(f);
}

}  // namespace

int main() {
  test_unit_state();
  test_normal_rounds();
  test_exact_cancel_after_commit_before_verify();
  test_exact_forced_token_stop();
  test_exact_probe_masks_abort();
  test_single_sync_burst_and_yield();
  test_exact_forced_span_boundaries();
  test_proto_validation_wave1();
  printf("ALL SPEC COMMIT TESTS PASSED\n");
  return 0;
}
