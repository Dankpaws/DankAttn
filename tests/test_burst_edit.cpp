// Unit tests for BurstEdit (engine/core/burst_edit.h) and OPUS prediction framing (engine/core/proto.h).
// Build & run on any host:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror tests/test_burst_edit.cpp -Iengine -o /tmp/test_burst_edit && /tmp/test_burst_edit
#include "core/burst_edit.h"
#include "transform_stats.h"
#include "edit_run.h"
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

static void test_gaps() {
  using T = std::vector<uint32_t>;
  const T plain{1,2,3,4,6,7,8,9,11,12,13,4,6,7,18,19};
  const T longer{1,2,3,4,20,21,6,7,8,9,11,12,13,4,20,21,6,7,18,19};
  auto stop = [](uint32_t t) { return t == 99; };
  for (bool insert : {false,true}) {
    BurstEdit lk;
    lk.set_prediction(insert ? plain : longer);
    dankattn::TransformEdit edits(0);
    edits.observe(lk, insert ? longer : plain);
    assert(edits.active);
    T next = insert ? T{4,6,7,99} : T{4,20,21,6,7,99};
    auto d = edits.propose(next, 1, 16, 100, stop);
    assert(d.changed && d.replacements == 1);
    assert(d.tokens == (insert ? T{20,21,6,7,99} : T{6,7,99}));
    assert(d.resume(insert ? 2 : 0, 6) == (insert ? 2u : 4u));
    if (insert) assert(d.resume(0, 20) == FlatNgramIndex::NONE);
    next[0] = 55;
    assert(!edits.propose(next, 1, 16, 100, stop).changed);
    next[0] = 4;
    next[next.size()-2] = FlatNgramIndex::SENTINEL;
    assert(!edits.propose(next, 1, 16, 100, stop).changed);
  }
}

static void test_numbered_deletion() {
  // Seven BPE tokens for ", expire=3600", followed by a shared right anchor.
  using T = std::vector<uint32_t>;
  T old, done;
  for (uint32_t i : {1u,2u,3u}) {
    old.insert(old.end(), {10,11,12,i, 20,21,22,23,24,25,25, 30,31,32,33});
    if (i < 3) done.insert(done.end(), {10,11,12,i, 30,31,32,33});
  }
  BurstEdit lk;
  lk.set_prediction(old);
  dankattn::TransformEdit edits(0);
  edits.observe(lk, done);
  auto stop = [](uint32_t) { return false; };
  auto d = edits.propose(old, 34, 16, 100, stop);
  assert(d.changed && d.tokens == T({30,31,32,33}) && d.offsets[1] == 42);
  old[32] = 88;
  assert(!edits.propose(old, 34, 16, 100, stop).changed);
}

static void test_compound_edit() {
  using Edit = dankattn::TransformEdit;
  using Tokens = std::vector<uint32_t>;
  const auto stop = [](uint32_t t) { return t == 99; };
  assert(Edit::delay(20000, 850, false) == 128);
  assert(Edit::delay(20000, 850, true) == 0);
  assert(Edit::delay(20000, 6000, false) == 0);
  assert(Edit::delay(500, 40, false) == SIZE_MAX);
  // parse(v1) -> validate(clean(v1)). The inner argument varies between
  // rows. Neither the prefix nor the closing punctuation is safe alone.
  BurstEdit lk;
  Tokens h;
  for (unsigned i : {1,2,3}) {
    h.insert(h.end(), {7,8,i,4, 20,21,i,22, 6,7,8,9});
  }
  lk.sync_history(h);
  Edit edits(h.size());
  auto emit = [&](unsigned row, unsigned value, unsigned close) {
    h.insert(h.end(), {7,8,row,4, 30,31,21,value,close, 6,7,8,9});
    edits.observe(lk, h);
  };
  emit(1,1,32);
  assert(!edits.active);
  emit(2,2,32);
  assert(edits.compound == 1);
  Tokens input{4,20,21,3,22,6};
  auto d = edits.propose(input, 1, 20, 100, stop, true);
  assert(d.changed && d.tokens == Tokens({30,31,21,3,32,6}));
  assert(d.offsets == Tokens({1,1,1,1,1,5,6}));
  assert(d.replaced == std::vector<uint8_t>({1,1,1,0,1,0}));
  for (auto bad : {Tokens{4,20,21,99,22,6}, Tokens{4,20,21,FlatNgramIndex::SENTINEL,22,6},
                   Tokens{4,20,21,3,23,6}, Tokens{4,20,21,3,22,7}}) {
    assert(!edits.propose(bad, 1, 16, 100, stop).changed);
  }
  // A two- or three-token argument uses the same surrounding rewrite.
  auto wide = edits.propose({4,20,21,1,0,22,6}, 1, 20, 100, stop, true);
  assert(wide.tokens == Tokens({30,31,21,1,0,32,6}));
  assert(wide.offsets == Tokens({1,1,1,1,1,1,6,7}));
  assert(wide.replaced == std::vector<uint8_t>({1,1,1,0,0,1,0}));
  assert(edits.propose({4,20,21,1,0,0,22,6}, 1, 20, 100, stop).changed);
  // A budget cut inside any width must not consume the rest of the
  // source. Every prefix has a corresponding source cursor.
  for (unsigned width = 1; width <= 3; ++width) {
    Tokens source{4,20,21}, expected{30,31,21};
    for (unsigned i = 0; i < width; ++i) {
      source.push_back(40+i);
      expected.push_back(40+i);
    }
    source.insert(source.end(), {22,6});
    expected.insert(expected.end(), {32,6});
    for (size_t limit = 0; limit <= expected.size(); ++limit) {
      auto cut = edits.propose(source, 1, limit, 100, stop, true);
      assert(cut.tokens == Tokens(expected.begin(), expected.begin() + limit));
      assert(cut.replaced.size() == limit && cut.offsets.size() == limit + 1);
      assert(cut.offsets.back() == (limit + 1 < expected.size() ? 1 : limit));
      assert(cut.replacements == (limit + 1 >= expected.size()));
    }
  }
  for (auto bad : {Tokens{4,20,21,3,99,22,6}, Tokens{4,20,21,3,FlatNgramIndex::SENTINEL,22,6},
                   Tokens{4,20,21,1,0,0,0,22,6}, Tokens{4,20,21,1,0,22}}) {
    assert(!edits.propose(bad, 1, 20, 100, stop).changed);
  }
  emit(3,3,33);  // conflicting output retires the pattern
  assert(!edits.propose(input, 1, 20, 100, stop).changed);
  // Learn on two-token arguments, then shrink. The literal output suffix
  // still follows the last copied token. An exception at this width retires it.
  Tokens wide_file, wide_answer;
  for (unsigned i : {1, 2}) {
    wide_file.insert(wide_file.end(), {7,8,i,4, 20,21,i,i,22, 6,7,8,9});
    wide_answer.insert(wide_answer.end(), {7,8,i,4, 30,31,21,i,i,32, 6,7,8,9});
  }
  wide_file.insert(wide_file.end(), {7,8,3,4, 20,21,3,22, 6,7,8,9});
  lk.set_prediction(wide_file, true);
  Edit shrink(0);
  shrink.observe(lk, wide_answer);
  assert(shrink.propose(input, 1, 20, 100, stop).tokens == d.tokens);
  wide_answer.insert(wide_answer.end(), {7,8,3,4, 30,31,21,3,33, 6,7,8,9});
  shrink.observe(lk, wide_answer);
  assert(!shrink.propose(input, 1, 20, 100, stop).changed);

  // The right flank of the last confirmed rewrite survives a short suffix.
  Tokens file, answer;
  for (unsigned i = 1; i <= 6; ++i) {
    file.insert(file.end(), {7,8,i,4, 20,21,i,22, 6,7,8,9});
    if (i <= 2) answer.insert(answer.end(), {7,8,i,4, 30,31,21,i,32, 6,7,8,9});
  }
  lk.set_prediction(file, true);
  Edit paired(0);
  paired.observe(lk, answer);
  assert(paired.relock(file, {7}, 100, stop) == 25);
  assert(paired.relock(file, {8}, 100, stop) == FlatNgramIndex::NONE);
  BurstEdit::BurstPlan plan{};
  dankattn::EditRun run;
  auto burst = run.select(plan, lk, paired, {7}, 0, 48, 100, stop, true);
  assert(plan.fire && plan.pos == 25 && plan.src == BurstEdit::SRC_PRED);
  assert(run.relocked == 1 && burst.replacements == 4);
  answer.insert(answer.end(), {7,8,3,4});
  paired.observe(lk, answer);
  assert(paired.relock(file, {7,8,3,4,30}, 100, stop) == FlatNgramIndex::NONE);
  answer.insert(answer.end(), {30,31,21,3});
  paired.observe(lk, answer);
  assert(paired.relock(file, {7,8,3,4,30,31,21,3,32}, 100, stop) == 32);
  assert(paired.relock(file, {7,8,4,4,30,31,21,3,32}, 100, stop) == FlatNgramIndex::NONE);
  answer.insert(answer.end(), 32, 77);
  paired.observe(lk, answer);
  assert(paired.relock(file, answer, 100, stop) == FlatNgramIndex::NONE);
  // A long exact match in a prior tool result must still be able to
  // burst after learning a rule. Never use this path for a short suffix
  // or copy past the original prompt into this generation.
  Tokens previous(100, 17);
  lk.sync_history(previous);
  for (auto length : {8u, 16u}) {
    plan = {true, BurstEdit::SRC_HIST, 35, length, 48};
    auto literal = run.select(plan, lk, paired, {}, 60, 48, 100, stop, true);
    assert(literal.tokens.empty());
    assert(plan.fire == (length == 16));
    if (plan.fire) assert(plan.rows == 26);
  }
  plan = {true, BurstEdit::SRC_HIST, 55, 32, 48};
  run.select(plan, lk, paired, {}, 60, 48, 100, stop, false);
  assert(!plan.fire);
  printf("PASS: test_compound_edit\n");
}

static void test_transform() {
  using Edit = dankattn::TransformEdit;
  using Tokens = std::vector<uint32_t>;
  auto stop = [](uint32_t t) { return t == 99; };
  // Model sees two old calls in a tool result and emits two migrated calls.
  const Tokens file{1,2,3,4, 20,21, 6,7,8,9, 11,12,13,4, 20,21, 6,17,18,19};
  const Tokens first{1,2,3,4, 30,31,32, 6,7,8,9};
  const Tokens second{11,12,13,4, 30,31,32, 6,17,18,19};
  for (bool explicit_buffer : {false, true}) {
    BurstEdit lk;
    Tokens h{77};
    if (explicit_buffer) lk.set_prediction(file, true);
    else h = file;
    lk.sync_history(h);
    Edit edits(h.size());
    h.insert(h.end(), first.begin(), first.end());
    edits.observe(lk, h);
    edits.observe(lk, h);
    assert(!edits.active);
    for (auto t : second) {
      h.push_back(t);
      lk.sync_history(h);
      edits.observe(lk, h);
    }
    assert(edits.active);
    Tokens next{4,20,21,6,37,38,99,54};
    auto d = edits.propose(next, 1, 16, 100, stop);
    assert(d.changed && d.tokens == Tokens({30,31,32,6,37,38,99}));
    assert(d.replaced.empty());
    assert(d.resume(0, 30) == FlatNgramIndex::NONE);
    assert(d.resume(2, 32) == 3 && d.resume(3, 77) == FlatNgramIndex::NONE);
    assert(d.resume(4, 37) == 5 && d.resume(7, 0) == FlatNgramIndex::NONE);
    assert(edits.propose(next, 1, 16, 100, stop, true, 4).tokens == Tokens({30,31,32,6}));
    dankattn::EditRun run;
    BurstEdit::BurstPlan bp{true, BurstEdit::SRC_HIST, 1, 6, 5};
    run.finish(bp, d, 5, 4, 37);
    assert(run.next.fire && run.next.pos == 5);
    // Stale continuation cannot enter generated text.
    auto empty = run.select(bp, lk, edits, {}, 5, 64, 100, stop, true);
    assert(!bp.fire && empty.tokens.empty() && !run.next.fire);
    run.finish(bp, d, 5, 1, 31);
    assert(!run.next.fire && run.backoff == 4 && !run.fallback);
    bp.src = BurstEdit::SRC_PRED;
    run.finish(bp, d, 5, 1, 31);
    assert(run.fallback);

    // Verify a full probe, consume the independent bonus, then resume
    // without searching a repeated suffix. Never cross a file separator.
    BurstEdit files;
    Tokens repeated;
    for (int i = 0; i < 12; ++i) repeated.insert(repeated.end(), file.begin(), file.end());
    repeated.push_back(FlatNgramIndex::SENTINEL);
    repeated.insert(repeated.end(), file.begin(), file.end());
    files.set_prediction(repeated, true);
    {
      dankattn::EditRun route;
      BurstEdit::BurstPlan plan{true, BurstEdit::SRC_PRED, 4, 6, 32};
      auto probe = route.select(plan, files, edits, {}, 0, 256, 100, stop, true);
      assert(plan.fire && plan.rows == 48u);
      assert(probe.tokens.size() == plan.rows && probe.changed);
      // A split replacement must never advance to the next source operation.
      if (probe.offsets.back() == probe.offsets[plan.rows - 1]) {
        route.finish(plan, probe, plan.rows, plan.rows - 1, probe.tokens.back());
        assert(!route.next.fire);
        continue;
      }
      route.finish(plan, probe, plan.rows, plan.rows - 1, probe.tokens.back());
      assert(route.next.fire);
      auto more = route.select(plan, files, edits, {}, 0, 256, 100, stop, true);
      assert(plan.fire && plan.pos == probe.offsets.back());
      assert(more.offsets.back() == 12 * file.size() && route.resumed == 1);
    }
    auto measured = edits.propose(file, 4, 9, 100, stop, true);
    assert(measured.replaced == std::vector<uint8_t>({1,1,1,0,0,0,0,0,0}));
    auto src = explicit_buffer ? BurstEdit::SRC_PRED : BurstEdit::SRC_HIST;
    dankattn::TransformStats stats;
    stats.record(1, 1, 77, 10, 2.5, measured.tokens.data(), 9, measured, lk, src, 4);
    assert(stats.proposed == 3 && stats.tested == 2 && stats.accepted == 1);
    assert(stats.passed == 1 && stats.misses == 1 && stats.copies == 0);
    stats.record(3, 0, 55, 1, 2.0, nullptr, 0, {}, lk, BurstEdit::SRC_NONE, 0);
    Tokens df{30,31,99};
    std::vector<BurstEdit::Source> sources(9, src);
    stats.record(4, 9, 55, 10, 1.0, measured.tokens.data(), 9, measured, lk,
                 BurstEdit::SRC_NONE, 0, sources.data(), nullptr, &df);
    assert(stats.recovered == 1 && stats.gap_rounds == 1 && stats.gap_tokens == 1 && stats.gap_ms == 2);
    assert(stats.df_compared == 3 && stats.df_same == 2 && stats.chain_edits == 1);
    assert(stats.accepted == 4 && stats.copies == 6 && stats.burst_edits == 1);
    assert(stats.rows == 21 && stats.rounds == 3 && stats.verify_ms == 5.5);
    assert(d.offsets == Tokens({1,1,1,3,4,5,6,7}));
    assert(edits.propose(next, 1, 2, 100, stop).tokens == Tokens({30,31}));
    assert(edits.propose(next, 1, 8, 31, stop).tokens == Tokens({30}));
    assert(!edits.propose({7,20,21,8}, 1, 8, 100, stop).changed);
    assert(!edits.propose({4,20,FlatNgramIndex::SENTINEL,21,6}, 1, 8, 100, stop).changed);
    assert(!Edit(h.size()).propose(next, 1, 8, 100, stop).changed);
    // A conflicting verified edit retires the rule.
    h.insert(h.end(), {1,2,3,4, 50, 6,7,8,9});
    edits.observe(lk, h);
    assert(!edits.propose(next, 1, 8, 100, stop).changed);
  }
  printf("PASS: test_transform\n");
}

int main() {
  test_gaps();
  test_numbered_deletion();
  test_compound_edit();
  test_transform();
  test_forward_cursor_relock();
  test_multi_hunk_edit_simulation();
  test_sentinel_isolation();
  test_proto_prediction_roundtrip();
  test_hist_rate_reset();
  test_workset_ema_backoff();
  printf("ALL BURST-EDIT TESTS PASSED\n");
  return 0;
}
