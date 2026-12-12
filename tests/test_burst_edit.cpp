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

static void test_prediction_across_reset() {
  BurstEdit be;
  std::vector<uint32_t> doc(128);
  for (uint32_t i = 0; i < doc.size(); i++) doc[i] = i + 100;
  for (bool apply : {true, false}) {
    be.sync_history({7, 8, 9, 10});
    be.set_prediction(doc, apply);
    auto* storage = be.pred_idx.tok.data();
    {
      dankattn::PendingPrediction pending(be, true);
      be.clear_all();
    }
    assert(be.hist_idx.tok.empty());
    assert(be.pred_idx.tok.data() == storage && be.pred_idx.tok == doc);
    assert(be.pred_apply == apply);
    assert(be.cursor_src == (apply ? BurstEdit::SRC_PRED : BurstEdit::SRC_NONE));
    if (!apply) be.good = be.hist_smin;
    auto bp = be.plan_burst({100, 101, 102, 103, 104, 105, 106, 107}, 128, 128);
    assert(bp.fire && bp.src == BurstEdit::SRC_PRED);
    be.set_prediction({});
    assert(!be.has_prediction());
  }
  be.set_prediction(doc);
  {
    dankattn::PendingPrediction pending(be, false);
    be.clear_all();
  }
  assert(!be.has_prediction());
}

int main() {
  test_prediction_across_reset();
  test_forward_cursor_relock();
  test_multi_hunk_edit_simulation();
  test_sentinel_isolation();
  test_proto_prediction_roundtrip();
  test_hist_rate_reset();
  test_workset_ema_backoff();
  printf("ALL BURST-EDIT TESTS PASSED\n");
  return 0;
}
