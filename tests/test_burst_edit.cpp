// Unit tests for BurstEdit (engine/core/burst_edit.h) and OPUS prediction framing (engine/core/proto.h).
// Build & run on any host:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror tests/test_burst_edit.cpp -Iengine -o /tmp/test_burst_edit && /tmp/test_burst_edit
#include "core/burst_edit.h"
#include "core/proto.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

using dankattn::BurstEdit;
using dankattn::FlatNgramIndex;

// Test 1: Forward-cursor re-lock beats duplicate boilerplate elsewhere in the file.
static void test_forward_cursor_relock() {
  // Construct a synthetic file with repeated boilerplate sequence {10, 20, 30}
  // at positions 10, 110, and 400.
  std::vector<uint32_t> file(500);
  for (uint32_t i = 0; i < 500; i++) file[i] = 1000 + i;
  auto put_boilerplate = [&](uint32_t pos, uint32_t tag) {
    file[pos + 0] = 10;
    file[pos + 1] = 20;
    file[pos + 2] = 30;
    file[pos + 3] = tag;  // unique continuation token after boilerplate
  };
  put_boilerplate(10, 9001);
  put_boilerplate(110, 9002);
  put_boilerplate(400, 9003);  // most recent in file (naive lookup would jump here!)

  BurstEdit be;
  be.set_prediction(file);

  // Pretend we just finished a burst at position 95 (right before an edit at 95..109).
  be.on_burst_result(BurstEdit::SRC_PRED, 60, 36, 35, 256);
  assert(be.cursor_src == BurstEdit::SRC_PRED);
  assert(be.cursor_pos == 95);

  // Now the model emits the edited lines and lands on {10, 20, 30} at line ~110.
  std::vector<uint32_t> tail = {7777, 7778, 10, 20, 30};
  auto m = be.find(tail);
  assert(m.valid());
  assert(m.src == BurstEdit::SRC_PRED);
  assert(m.fwd_hit);
  // Must re-lock onto position 113 (tag 9002), NOT 403 (tag 9003)!
  assert(m.pos == 113);
  assert(be.token_at(m) == 9002);
  printf("PASS: test_forward_cursor_relock (locked pos=%u, tok=%u)\n", m.pos, be.token_at(m));
}

// Test 2: Full end-to-end simulation of a 1,200-token multi-hunk code edit comparing
// BurstEdit with explicit prediction vs legacy SMIN=48 streak mode.
struct SimStats {
  uint32_t decode_rounds = 0;
  uint32_t burst_rounds = 0;
  uint32_t burst_rollbacks = 0;
  uint32_t burst_tokens = 0;
  double est_ms = 0.0;  // M5 Ultra model: ~9.0 ms/decode round, ~0.45 ms/row burst (+ re-feed on rollback)
};

static SimStats simulate_edit(const std::vector<uint32_t>& prompt,
                              const std::vector<uint32_t>& target_out,
                              const std::vector<uint32_t>& pred,
                              bool burst_edit_on) {
  BurstEdit be;
  be.enabled = burst_edit_on;
  be.hist_smin = burst_edit_on ? 16u : 48u;
  if (!pred.empty()) be.set_prediction(pred);

  std::vector<uint32_t> hist = prompt;
  be.sync_history(hist);

  SimStats s;
  size_t pos = 0;
  const uint32_t SROWS = 256;

  while (pos + 1 < target_out.size()) {
    uint32_t x = target_out[pos];
    std::vector<uint32_t> tail(hist.end() - std::min<size_t>(hist.size(), BurstEdit::MAXLEN), hist.end());
    tail.push_back(x);

    auto bp = be.plan_burst(tail, uint32_t(target_out.size() - pos), SROWS);
    if (bp.fire) {
      const auto& buf = be.buf_of(bp.src);
      std::vector<uint32_t> v{x};
      for (uint32_t i = 0; i + 1 < bp.rows && bp.pos + i < buf.size(); i++) {
        if (buf[bp.pos + i] == FlatNgramIndex::SENTINEL) break;
        v.push_back(buf[bp.pos + i]);
      }
      uint32_t nr = uint32_t(v.size());
      uint32_t a = 0;
      while (a + 1 < nr && pos + 1 + a < target_out.size() && target_out[pos + 1 + a] == v[a + 1]) a++;

      be.on_burst_result(bp.src, bp.pos, nr, a, SROWS);
      s.burst_rounds++;
      if (a + 1 != nr) {
        s.burst_rollbacks++;
        // Verify chunk (0.45 ms/row) + rollback re-feed of accepted prefix (0.45 ms/row)
        s.est_ms += 0.45 * nr + 0.45 * (a + 1);
      } else {
        s.est_ms += 0.45 * nr;
      }
      s.burst_tokens += a + 1;
      for (uint32_t k = 0; k < a + 1; k++) hist.push_back(target_out[pos + k]);
      pos += a + 1;
      be.sync_history(hist);
      continue;
    }

    // Normal verify round (simulate DFlash2 + lookup hybrid up to 8 drafts)
    auto mlk = be.find(tail);
    uint32_t E = 0;
    BurstEdit::Source msrc[8];
    uint32_t mpos[8];
    uint32_t draft[8];
    while (E < 8 && pos + 1 + E < target_out.size()) {
      if (be.can_advance(mlk)) {
        draft[E] = be.token_at(mlk);
        msrc[E] = mlk.src;
        mpos[E] = mlk.pos;
        mlk.pos++;
        mlk.len++;
      } else {
        // Simulate DFlash2 getting ~50% acceptance on novel edit tokens
        draft[E] = (E < 2) ? target_out[pos + 1 + E] : 999999u;
        msrc[E] = BurstEdit::SRC_NONE;
        mpos[E] = BurstEdit::NONE;
      }
      E++;
    }
    uint32_t a = 0;
    while (a < E && target_out[pos + 1 + a] == draft[a]) a++;
    be.on_verify_round(E, a, msrc, mpos);
    s.decode_rounds++;
    s.est_ms += 10.5;  // ~10.5 ms per normal DFlash2 verify round on M5 Ultra
    for (uint32_t k = 0; k < a + 1; k++) hist.push_back(target_out[pos + k]);
    pos += a + 1;
    be.sync_history(hist);
  }
  return s;
}

static void test_multi_hunk_edit_simulation() {
  // Build a 1,200-token original file
  std::vector<uint32_t> orig(1200);
  for (uint32_t i = 0; i < 1200; i++) orig[i] = 2000 + i;

  // Prompt contains the original file
  std::vector<uint32_t> prompt = {1, 2, 3, 4, 5};
  prompt.insert(prompt.end(), orig.begin(), orig.end());
  prompt.push_back(6);

  // Target output: 4 surgical edits (each ~15 new tokens) scattered across the 1,200-token file
  std::vector<uint32_t> edited;
  auto append_range = [&](size_t a, size_t b) {
    edited.insert(edited.end(), orig.begin() + long(a), orig.begin() + long(b));
  };
  auto append_new = [&](uint32_t base, uint32_t cnt) {
    for (uint32_t i = 0; i < cnt; i++) edited.push_back(base + i);
  };
  append_range(0, 220);
  append_new(50000, 15);
  append_range(230, 520);
  append_new(51000, 18);
  append_range(535, 860);
  append_new(52000, 12);
  append_range(870, 1200);

  auto legacy = simulate_edit(prompt, edited, {}, false);
  auto implicit_burst = simulate_edit(prompt, edited, {}, true);
  auto explicit_pred = simulate_edit(prompt, edited, orig, true);

  const double tok_s_legacy = edited.size() / (legacy.est_ms * 1e-3);
  const double tok_s_impl = edited.size() / (implicit_burst.est_ms * 1e-3);
  const double tok_s_pred = edited.size() / (explicit_pred.est_ms * 1e-3);

  printf("SIM 1,200-tok 4-hunk edit (file in prompt):\n");
  printf("  legacy (SMIN=48)  : %u burst chunks (%u tok), %u decode rounds -> ~%.0f tok/s\n",
         legacy.burst_rounds, legacy.burst_tokens, legacy.decode_rounds, tok_s_legacy);
  printf("  burst (history)   : %u burst chunks (%u tok), %u decode rounds -> ~%.0f tok/s\n",
         implicit_burst.burst_rounds, implicit_burst.burst_tokens, implicit_burst.decode_rounds, tok_s_impl);
  printf("  burst (prediction): %u burst chunks (%u tok), %u decode rounds -> ~%.0f tok/s\n",
         explicit_pred.burst_rounds, explicit_pred.burst_tokens, explicit_pred.decode_rounds, tok_s_pred);

  assert(explicit_pred.burst_tokens > legacy.burst_tokens);
  assert(tok_s_pred > tok_s_legacy * 1.10);
  assert(tok_s_pred > 1300.0);

  // Dense multi-hunk edit (edit every ~90 tokens) + out-of-prompt prediction (Fast Apply)
  std::vector<uint32_t> dense;
  for (size_t off = 0; off < 1000; off += 100) {
    dense.insert(dense.end(), orig.begin() + long(off), orig.begin() + long(off + 85));
    for (uint32_t j = 0; j < 10; j++) dense.push_back(60000 + uint32_t(off) + j);
  }
  auto d_legacy = simulate_edit(prompt, dense, {}, false);
  auto d_pred = simulate_edit({1, 2, 3, 4, 5}, dense, orig, true);  // file NOT in prompt, only in `prediction`!
  const double d_tok_legacy = dense.size() / (d_legacy.est_ms * 1e-3);
  const double d_tok_pred = dense.size() / (d_pred.est_ms * 1e-3);
  printf("SIM 950-tok 10-hunk dense edit:\n");
  printf("  legacy (in-prompt, SMIN=48): %u burst chunks (%u tok), %u decode rounds -> ~%.0f tok/s\n",
         d_legacy.burst_rounds, d_legacy.burst_tokens, d_legacy.decode_rounds, d_tok_legacy);
  printf("  burst (out-of-prompt pred) : %u burst chunks (%u tok), %u decode rounds -> ~%.0f tok/s\n",
         d_pred.burst_rounds, d_pred.burst_tokens, d_pred.decode_rounds, d_tok_pred);
  auto d_legacy_oop = simulate_edit({1, 2, 3, 4, 5}, dense, {}, false);
  const double d_tok_legacy_oop = dense.size() / (d_legacy_oop.est_ms * 1e-3);
  printf("  legacy (out-of-prompt)     : %u burst chunks (%u tok), %u decode rounds -> ~%.0f tok/s\n",
         d_legacy_oop.burst_rounds, d_legacy_oop.burst_tokens, d_legacy_oop.decode_rounds, d_tok_legacy_oop);
  assert(d_pred.burst_tokens > d_legacy.burst_tokens * 2);
  assert(d_tok_pred > d_tok_legacy * 1.15);
  assert(d_tok_pred > d_tok_legacy_oop * 2.5);
  printf("PASS: test_multi_hunk_edit_simulation\n");
}

// Test 3: Multi-buffer sentinel isolation (no matches cross SENTINEL boundary).
static void test_sentinel_isolation() {
  std::vector<uint32_t> multi = {
      100, 101, 102, 103, 104,
      FlatNgramIndex::SENTINEL,
      200, 201, 202, 203, 204,
  };
  BurstEdit be;
  be.set_prediction(multi);
  std::vector<uint32_t> tail = {102, 103, 104};
  auto m = be.find(tail);
  assert(!m.valid());  // pos 5 is SENTINEL, must not be returned!

  std::vector<uint32_t> tail2 = {200, 201, 202};
  auto m2 = be.find(tail2);
  assert(m2.valid() && m2.pos == 9 && be.token_at(m2) == 203);
  printf("PASS: test_sentinel_isolation\n");
}

// Test 4: OPUS binary packet round-trip with flags & 512 (prediction buffer).
static void test_proto_prediction_roundtrip() {
  FILE* f = tmpfile();
  assert(f != nullptr);

  const uint32_t magic = dankattn::proto::MAGIC_REQ;
  const uint32_t rid = 42;
  const uint32_t prompt[3] = {11, 22, 33};
  const uint32_t max_new = 256;
  const uint32_t flags = 1u | 512u;  // spec + prediction
  const uint32_t nstop = 1, stop0 = 2;
  struct { float temp, top_p; uint32_t top_k; uint64_t seed; } __attribute__((packed)) sp{0.0f, 1.0f, 0u, 12345ull};
  const uint32_t pred[4] = {100, 200, 0xFFFFFFFFu, 300};
  const uint32_t n_pred = 4;

  uint32_t hdr[3] = {magic, rid, 3};
  uint32_t tail[3] = {max_new, flags, nstop};
  fwrite(hdr, 4, 3, f);
  fwrite(prompt, 4, 3, f);
  fwrite(tail, 4, 3, f);
  fwrite(&stop0, 4, 1, f);
  fwrite(&sp, sizeof sp, 1, f);
  fwrite(&n_pred, 4, 1, f);
  fwrite(pred, 4, 4, f);
  rewind(f);

  dankattn::proto::Request out;
  uint32_t cancel_rid = 0;
  auto kind = dankattn::proto::read_packet(out, cancel_rid, {}, f);
  fclose(f);

  assert(kind == dankattn::proto::PacketKind::Request);
  assert(out.rid == 42);
  assert(out.flags == (1u | 512u));
  assert(out.prediction.size() == 4);
  assert(out.prediction[0] == 100 && out.prediction[1] == 200 &&
         out.prediction[2] == 0xFFFFFFFFu && out.prediction[3] == 300);
  printf("PASS: test_proto_prediction_roundtrip\n");
}

// Test 5: reset_request() resets hist_rate so acceptance state does not leak across requests.
static void test_hist_rate_reset() {
  dankattn::BurstEdit be;
  for (int i = 0; i < 20; i++) be.update_rate(dankattn::BurstEdit::SRC_HIST, 12, false);
  assert(be.rate_of(dankattn::BurstEdit::SRC_HIST, 12) < 0.25);

  be.reset_request();
  assert(be.rate_of(dankattn::BurstEdit::SRC_HIST, 4) > 0.29 && be.rate_of(dankattn::BurstEdit::SRC_HIST, 4) < 0.31);
  assert(be.rate_of(dankattn::BurstEdit::SRC_HIST, 8) > 0.49 && be.rate_of(dankattn::BurstEdit::SRC_HIST, 8) < 0.51);
  assert(be.rate_of(dankattn::BurstEdit::SRC_HIST, 12) > 0.69 && be.rate_of(dankattn::BurstEdit::SRC_HIST, 12) < 0.71);
  assert(be.rate_of(dankattn::BurstEdit::SRC_HIST, 24) > 0.84 && be.rate_of(dankattn::BurstEdit::SRC_HIST, 24) < 0.86);
  printf("PASS: test_hist_rate_reset\n");
}

// Test 6: Working-set mode (apply_mode=false) prefers history on equal matches and backs off on EMA drops.
static void test_workset_ema_backoff() {
  dankattn::BurstEdit be;
  std::vector<uint32_t> doc(80);
  for (uint32_t i = 0; i < 80; i++) doc[i] = 5000u + i;

  be.sync_history(doc);
  be.set_prediction(doc, /*apply_mode=*/false);
  assert(!be.pred_apply);
  assert(be.cursor_src == dankattn::BurstEdit::SRC_NONE);

  // Equal match in history and working-set buffer -> history wins (no aggressive pred override)
  std::vector<uint32_t> tail(doc.begin() + 10, doc.begin() + 20);
  auto m = be.find(tail);
  assert(m.valid() && m.src == dankattn::BurstEdit::SRC_HIST);

  // Out-of-history working-set buffer: fires once good >= hist_smin, then backs off after bad bursts
  be.clear_all();
  be.set_prediction(doc, /*apply_mode=*/false);
  be.good = 16;
  auto bp1 = be.plan_burst(tail, 128, 128);
  assert(bp1.fire && bp1.src == dankattn::BurstEdit::SRC_PRED);

  // Repeated 0-accepted rollbacks drive pred_rate below 0.50 -> plan_burst stops firing
  for (int i = 0; i < 6; i++) {
    be.on_burst_result(dankattn::BurstEdit::SRC_PRED, bp1.pos, 32, 0, 128, bp1.len);
  }
  be.cooldown = 0;
  be.good = 32;
  auto bp2 = be.plan_burst(tail, 128, 128);
  assert(!bp2.fire);
  printf("PASS: test_workset_ema_backoff\n");
}

// Test 7: Short-burst lock/cap state machine (8..16 rows inside mode==1 verify).
static void test_short_burst_lock_and_cap() {
  BurstEdit be;
  std::vector<uint32_t> doc(120);
  for (uint32_t i = 0; i < 120; i++) doc[i] = 8000u + i;
  be.sync_history(doc);

  BurstEdit::Match m;
  m.src = BurstEdit::SRC_HIST;
  m.pos = 20;
  m.len = 3;
  m.fwd_hit = false;
  m.hits = 3;  // repeated boilerplate

  // Cold 3-gram or non-unique 5-token idiom with agree=2 -> must NOT lock (protects novel codegen)
  assert(be.short_burst_cap(m, 7, /*agree=*/0, /*tail_lk=*/false, 15) == 0);
  m.len = 5;
  assert(be.short_burst_cap(m, 7, /*agree=*/2, /*tail_lk=*/true, 15) == 0);

  // ctx_locked (good >= 8, len >= 8) must still require agree >= 1 so pure-L blind shots don't fire
  be.good = 15;
  m.len = 10;
  assert(be.short_burst_cap(m, 7, /*agree=*/0, /*tail_lk=*/true, 15) == 0);
  assert(be.short_burst_cap(m, 7, /*agree=*/1, /*tail_lk=*/true, 15) == 11);
  be.good = 0;

  // Unique SRC_HIST anchor: 4-token / agree=1 must NOT trigger (protects novel codegen);
  // 5-token unique anchor with agree=2 probes conservatively at 11 drafts (not straight to 15)
  m.hits = 1;
  m.len = 4;
  assert(be.short_burst_cap(m, 7, /*agree=*/1, /*tail_lk=*/true, 15) == 0);
  m.len = 5;
  assert(be.short_burst_cap(m, 7, /*agree=*/1, /*tail_lk=*/true, 15) == 0);
  assert(be.short_burst_cap(m, 7, /*agree=*/2, /*tail_lk=*/true, 15) == 11);
  m.hits = 3;

  // Tier 1 (non-unique): DFlash2 agrees on >= 3 tokens and len >= 6 -> cold probe at 11 drafts (12 rows)
  m.len = 6;
  assert(be.short_burst_cap(m, 7, /*agree=*/3, /*tail_lk=*/true, 15) == 11);

  // Full hit on extension (all 11 drafts accepted) -> steps up to 15 drafts (16 rows = MAXM)
  be.on_short_burst_result(/*keff=*/7, /*E=*/11, /*accepted=*/11);
  assert(be.short_cap == 15);
  assert(be.short_hits == 1);
  assert(be.short_burst_cap(m, 7, /*agree=*/3, /*tail_lk=*/true, 15) == 15);

  // Hunk boundary partial hit (4 of 8 extension tokens accepted) -> stays healthy, nimble 11-draft cap
  be.on_short_burst_result(/*keff=*/7, /*E=*/15, /*accepted=*/11);
  assert(be.short_cap == 11);
  assert(be.short_rate > 0.65);

  // Mismatch inside DFlash2 prefix (accepted < keff) -> gentle EMA decay (keeps cap=11 on a single
  // unlucky round, but throttles off if novel codegen repeatedly wastes unreached extension rows)
  const double rate_saved = be.short_rate;
  be.on_short_burst_result(/*keff=*/7, /*E=*/11, /*accepted=*/3);
  assert(be.short_rate < rate_saved && be.short_rate > rate_saved * 0.80);
  assert(be.short_cap == 11);

  // 4 consecutive extension misses (0 accepted past keff) -> fast backoff throttles off completely
  for (int i = 0; i < 4; i++) {
    be.on_short_burst_result(/*keff=*/7, /*E=*/11, /*accepted=*/7);
  }
  assert(be.short_cap == 7);
  assert(be.short_rate < 0.25);
  m.len = 12;
  assert(be.short_burst_cap(m, 7, /*agree=*/3, /*tail_lk=*/true, 15) == 0);

  // reset_request() restores defaults cleanly
  be.reset_request();
  assert(be.short_cap == 11);
  assert(be.short_hits == 0);
  assert(be.short_rate > 0.69 && be.short_rate < 0.71);
  assert(be.eff_smin == 16);

  // Adaptive eff_smin ramps 16 -> 24 -> 32 on bad mode==0 rollbacks (<8 accepted),
  // leaves profitable partial accepts (8..19) untouched, and resets on a clean full burst
  be.on_burst_result(BurstEdit::SRC_HIST, 20, 32, 12, 256, 8);
  assert(be.eff_smin == 16);
  be.on_burst_result(BurstEdit::SRC_HIST, 20, 32, 5, 256, 8);
  assert(be.eff_smin == 24);
  be.on_burst_result(BurstEdit::SRC_HIST, 20, 32, 3, 256, 8);
  assert(be.eff_smin == 32);
  // Full short-burst hit decays eff_smin by 8 (32 -> 24 -> 16)
  be.on_short_burst_result(/*keff=*/7, /*E=*/11, /*accepted=*/11, false, 31);
  assert(be.eff_smin == 24);
  be.on_short_burst_result(/*keff=*/7, /*E=*/15, /*accepted=*/15, false, 31);
  assert(be.eff_smin == 16);
  be.on_burst_result(BurstEdit::SRC_HIST, 20, 32, 3, 256, 8);
  assert(be.eff_smin == 24);
  be.on_burst_result(BurstEdit::SRC_HIST, 20, 32, 31, 256, 8);
  assert(be.eff_smin == 16);

  // Apply mode (`SRC_PRED`, pred_apply=true) starts at 15, ramps to 23/31 only on hits,
  // and obeys backoff on misses instead of forcing 31
  be.set_prediction(doc, /*apply_mode=*/true);
  BurstEdit::Match pm;
  pm.src = BurstEdit::SRC_PRED;
  pm.pos = 20;
  pm.len = 6;
  pm.fwd_hit = true;
  pm.hits = 1;
  assert(be.short_burst_cap(pm, 7, /*agree=*/2, /*tail_lk=*/true, 31) == 15);
  be.on_short_burst_result(/*keff=*/7, /*E=*/15, /*accepted=*/15, false, 31);
  assert(be.short_burst_cap(pm, 7, /*agree=*/2, /*tail_lk=*/true, 31) == 23);
  be.on_short_burst_result(/*keff=*/7, /*E=*/23, /*accepted=*/7, true, 31);
  assert(be.short_burst_cap(pm, 7, /*agree=*/2, /*tail_lk=*/true, 31) == 15);
  be.on_short_burst_result(/*keff=*/7, /*E=*/15, /*accepted=*/7, true, 31);
  assert(be.short_burst_cap(pm, 7, /*agree=*/2, /*tail_lk=*/true, 31) == 11);
  printf("PASS: test_short_burst_lock_and_cap\n");
}

// Test 8: Surgical edit_file hunks (5 hunks, 25-35 tok each, no prediction buffer, pure history).
// Models the real M5 Ultra Df2Sched mode==1 verify cost (8.29 + 0.67 * (rows - 1) ms) and PMIN=0.15.
static SimStats simulate_surgical_edits(const std::vector<uint32_t>& prompt,
                                        const std::vector<uint32_t>& target_out,
                                        bool short_burst_on) {
  BurstEdit be;
  be.enabled = true;
  be.short_enabled = short_burst_on;
  be.hist_smin = 16u;

  std::vector<uint32_t> hist = prompt;
  be.sync_history(hist);

  SimStats s;
  size_t pos = 0;
  const uint32_t SROWS = 256;
  const uint32_t EMAX = 15;  // MAXM - 1
  const uint32_t KEFF = 7;   // df2_block - 1
  const double PMIN = 0.15;

  while (pos + 1 < target_out.size()) {
    uint32_t x = target_out[pos];
    std::vector<uint32_t> tail(hist.end() - std::min<size_t>(hist.size(), BurstEdit::MAXLEN), hist.end());
    tail.push_back(x);

    auto bp = be.plan_burst(tail, uint32_t(target_out.size() - pos), SROWS);
    if (bp.fire) {
      const auto& buf = be.buf_of(bp.src);
      std::vector<uint32_t> v{x};
      for (uint32_t i = 0; i + 1 < bp.rows && bp.pos + i < buf.size(); i++) {
        if (buf[bp.pos + i] == FlatNgramIndex::SENTINEL) break;
        v.push_back(buf[bp.pos + i]);
      }
      uint32_t nr = uint32_t(v.size());
      uint32_t a = 0;
      while (a + 1 < nr && pos + 1 + a < target_out.size() && target_out[pos + 1 + a] == v[a + 1]) a++;
      be.on_burst_result(bp.src, bp.pos, nr, a, SROWS, bp.len);
      s.burst_rounds++;
      if (a + 1 != nr) {
        s.burst_rollbacks++;
        s.est_ms += 0.45 * nr + 0.45 * (a + 1);
      } else {
        s.est_ms += 0.45 * nr;
      }
      s.burst_tokens += a + 1;
      for (uint32_t k = 0; k < a + 1; k++) hist.push_back(target_out[pos + k]);
      pos += a + 1;
      be.sync_history(hist);
      continue;
    }

    // Mode == 1 verify round (simulating DFlash2 + BurstEdit chain builder in engine/step.inc)
    auto mlk = be.find(tail);
    std::vector<uint32_t> c, clen, mpos;
    std::vector<uint8_t> src;
    std::vector<BurstEdit::Source> msrc;
    bool mtp_ok = true;
    double p = 1.0;
    uint32_t sb_agree = 0, sb_cap = 0;
    bool sb_checked = false, sb_used = false;
    const uint32_t rem = uint32_t(target_out.size() - pos - 1);
    const uint32_t emax_r = std::min(EMAX, rem);

    while (c.size() < emax_r) {
      const uint32_t i = uint32_t(c.size());
      if (i == KEFF && !sb_checked) {
        sb_checked = true;
        const bool tail_lk = !src.empty() && (src.back() == 1 || src.back() == 2);
        sb_cap = be.short_burst_cap(mlk, KEFF, sb_agree, tail_lk, emax_r);
      }
      const bool hm = mtp_ok && i < KEFF;
      const bool hl = be.can_advance(mlk);
      if (!hm && !hl) break;
      if (i >= KEFF && sb_cap > 0 && (i >= sb_cap || !hl)) break;

      // DFlash2 predicts verbatim tokens well (~4-5 tokens) and novel tokens ~2 tokens
      const uint32_t d_tok = (i < 4 || (hl && be.token_at(mlk) == target_out[pos + 1 + i]))
                                 ? target_out[pos + 1 + i]
                                 : 999999u;
      const double pm = 0.85;
      const uint32_t ltok = hl ? be.token_at(mlk) : 0u;
      const double pl = hl ? be.rate_of(mlk.src, mlk.len) : 0.0;

      uint32_t t;
      uint8_t stype;
      BurstEdit::Source usrc = BurstEdit::SRC_NONE;
      uint32_t upos = BurstEdit::NONE;
      if (hm && hl && d_tok == ltok) { t = d_tok; stype = 2; usrc = mlk.src; upos = mlk.pos; p *= std::max(pm, pl); sb_agree++; }
      else if (hm && (!hl || pl <= pm)) { t = d_tok; stype = 0; p *= pm; }
      else { t = ltok; stype = 1; usrc = mlk.src; upos = mlk.pos; p *= pl; mtp_ok = false; }

      if (i >= KEFF) {
        if (sb_cap > 0) sb_used = true;
        else if (p < PMIN) break;
      }
      c.push_back(t);
      src.push_back(stype);
      clen.push_back(mlk.len);
      msrc.push_back(usrc);
      mpos.push_back(upos);
      tail.push_back(t);
      if (hl && ltok == t) { mlk.pos++; mlk.len++; }
      else mlk = be.find(tail);
    }

    const uint32_t E = uint32_t(c.size());
    uint32_t a = 0;
    while (a < E && target_out[pos + 1 + a] == c[a]) a++;
    for (uint32_t i = 0; i < E && i <= a; i++) {
      if (src[i] == 1) be.update_rate(msrc[i], clen[i], i < a);
      else if (src[i] == 2 && i < a && short_burst_on) be.update_rate(msrc[i], clen[i], true);
    }
    if (sb_used) be.on_short_burst_result(KEFF, E, a);
    be.on_verify_round(E, a, msrc.data(), mpos.data());
    s.decode_rounds++;
    // M5 Ultra Df2Sched mode==1 cost: 8.29 ms + 0.67 ms * (rows - 1)
    s.est_ms += 8.29 + 0.67 * double(E);
    for (uint32_t k = 0; k < a + 1; k++) hist.push_back(target_out[pos + k]);
    pos += a + 1;
    be.sync_history(hist);
  }
  return s;
}

static void test_surgical_edit_file_hunks() {
  // Original file in prompt (800 tokens)
  std::vector<uint32_t> file(800);
  for (uint32_t i = 0; i < 800; i++) file[i] = 3000u + i;
  std::vector<uint32_t> prompt = {1, 2, 3, 4, 5};
  prompt.insert(prompt.end(), file.begin(), file.end());

  // 5 surgical edit_file calls: each emits tool framing (6 novel tok), oldString (28 verbatim tok),
  // framing (4 novel tok), newString (14 verbatim + 5 edited + 14 verbatim tok), closing (3 novel tok).
  std::vector<uint32_t> out;
  auto push_novel = [&](uint32_t base, uint32_t cnt) {
    for (uint32_t i = 0; i < cnt; i++) out.push_back(base + i);
  };
  for (uint32_t h = 0; h < 5; h++) {
    const uint32_t off = 50u + h * 140u;
    push_novel(70000u + h * 100u, 6);  // <tool_call><function=edit_file><parameter=oldString>
    out.insert(out.end(), file.begin() + long(off), file.begin() + long(off + 28));
    push_novel(71000u + h * 100u, 4);  // </parameter><parameter=newString>
    out.insert(out.end(), file.begin() + long(off), file.begin() + long(off + 14));
    push_novel(72000u + h * 100u, 5);  // surgical 5-token edit
    out.insert(out.end(), file.begin() + long(off + 14), file.begin() + long(off + 28));
    push_novel(73000u + h * 100u, 3);  // </parameter></function></tool_call>
  }

  auto base = simulate_surgical_edits(prompt, out, /*short_burst_on=*/false);
  auto sb = simulate_surgical_edits(prompt, out, /*short_burst_on=*/true);
  const double base_tps = out.size() / (base.est_ms * 1e-3);
  const double sb_tps = out.size() / (sb.est_ms * 1e-3);

  printf("SIM 5 surgical edit_file hunks (%zu tok, history-only):\n", out.size());
  printf("  baseline (PMIN=0.15): %u decode rounds, %u bursts (%u rb) -> ~%.0f tok/s\n",
         base.decode_rounds, base.burst_rounds, base.burst_rollbacks, base_tps);
  printf("  short-burst (8..16) : %u decode rounds, %u bursts (%u rb) -> ~%.0f tok/s (%.1f%% faster)\n",
         sb.decode_rounds, sb.burst_rounds, sb.burst_rollbacks, sb_tps,
         100.0 * (sb_tps / base_tps - 1.0));

  assert(sb.decode_rounds < base.decode_rounds);
  assert(sb_tps > base_tps * 1.15);
  printf("PASS: test_surgical_edit_file_hunks\n");
}

static void test_bad_burst_ages_split_cursors_and_propose_prediction() {
  BurstEdit be;
  std::vector<uint32_t> pred;
  // Two identical 4-token prefixes [500, 501, 502, 503] separated by > fwd_win
  pred.insert(pred.end(), {500, 501, 502, 503, 1111, 1112, 1113, 1114});
  for (uint32_t i = 0; i < 600; i++) pred.push_back(40000u + i);
  pred.insert(pred.end(), {500, 501, 502, 503, 2221, 2222, 2223, 2224});
  be.set_prediction(pred, /*apply_mode=*/true);

  // Lock pred_cursor near the second occurrence via record_prediction_verify (Hy4/Inkling/ERNIE path)
  BurstEdit::Match m;
  m.src = BurstEdit::SRC_PRED;
  m.pos = 608;
  m.len = 4;
  be.record_prediction_verify(m, 4, 2);
  assert(be.pred_cursor_pos == 610);
  assert(be.pred_cursor_age == 0);

  // Intervening history match shifts cursor_src to SRC_HIST, but pred_cursor stays warm for propose_prediction
  std::vector<uint32_t> hist = {9001, 9002, 9003, 9004, 9005, 9006};
  be.sync_history(hist);
  BurstEdit::Source hsrc[2] = {BurstEdit::SRC_HIST, BurstEdit::SRC_HIST};
  uint32_t hpos[2] = {3, 4};
  be.on_verify_round(2, 2, hsrc, hpos);
  assert(be.cursor_src == BurstEdit::SRC_HIST);
  assert(be.pred_cursor_pos == 610);

  std::vector<uint32_t> out;
  BurstEdit::Match pm;
  assert(be.propose_prediction({500, 501, 502}, 503, 4, out, &pm));
  assert(pm.hits == 2);
  assert(out.size() == 4 && out[0] == 2221);  // stayed locked on second occurrence via pred_cursor_pos

  // Bad burst must age both split cursors rather than leaving pred_cursor_age == 0
  const uint32_t age_before = be.pred_cursor_age;
  be.on_burst_result(BurstEdit::SRC_PRED, 608, 32, 0, 256, 4);
  assert(be.pred_cursor_age > age_before);
  assert(be.hist_cursor_age > 0);
  printf("PASS: test_bad_burst_ages_split_cursors_and_propose_prediction\n");
}

int main() {
  test_forward_cursor_relock();
  test_multi_hunk_edit_simulation();
  test_sentinel_isolation();
  test_proto_prediction_roundtrip();
  test_hist_rate_reset();
  test_workset_ema_backoff();
  test_short_burst_lock_and_cap();
  test_surgical_edit_file_hunks();
  test_bad_burst_ages_split_cursors_and_propose_prediction();
  printf("ALL BURST-EDIT TESTS PASSED\n");
  return 0;
}
