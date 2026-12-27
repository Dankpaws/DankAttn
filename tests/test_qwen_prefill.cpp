#include "core/prefill_rope.h"
#include <cstring>
#include "core/qwen_prefill.h"
#include "prompt_window.h"
#include <cassert>
#include <cstdio>
#include <numeric>

static void check_mtp_cuts() {
  using namespace dankattn::qwen_pf;
  constexpr uint32_t bonus = 42;
  std::vector<uint32_t> prompt(4097);
  std::iota(prompt.begin(), prompt.end(), 100u);
  prompt[2048] = 0;  // Token zero is also a real successor.
  const auto whole = mtp_inputs(prompt, 0, prompt.size(), bonus);
  assert(whole[2047] == 0 && whole.back() == bonus);
  for (uint32_t chunk : {1u, 257u, 1024u, 2048u, 4096u}) for (bool trim : {false, true}) {
    std::vector<uint32_t> actual;
    for (size_t i = 0; i < prompt.size(); i += chunk) {
      const auto end = std::min(i + chunk, prompt.size());
      const auto toks = std::span(prompt).subspan(i, end - i);
      const uint32_t successor = end < prompt.size() ? prompt[end] : UINT32_MAX;
      bool sample = need_last(trim ? prompt.size() - end : 0, true, false, successor);
      assert(sample == (end == prompt.size()));
      for (size_t r = 0; r < toks.size(); r += 512) {
        auto pairs = mtp_inputs(toks, r, std::min<size_t>(512, toks.size() - r), sample ? bonus : successor);
        actual.insert(actual.end(), pairs.begin(), pairs.end());
      }
    }
    assert(actual == whole);
  }
  // A cancelled slice can have a known successor not present in history.
  // An older checkpoint, in contrast, can read its successor from history.
  MtpBoundary edge{2048, 99};
  assert(edge.checkpoint(2048, std::span(prompt).first(2048)).repair(2048, 0));
  assert(!edge.checkpoint(2048, prompt).repair(2048, 99));
  assert(!edge.repair(2049, 0));  // A later decode no longer owns that hidden row.
  assert(!edge.checkpoint(1024, prompt).repair(1024, prompt[1024]));
  assert(edge.checkpoint(1024, prompt).repair(1024, 0));
  edge.matmul = {DensePath::Mmp, DensePath::Prefill};
  const MtpMatmul saved{DensePath::Mmp, DensePath::Mmp};
  const auto live = edge.checkpoint(2048, prompt, saved);
  const auto older = edge.checkpoint(1024, prompt, saved);
  assert(live.matmul.hidden == DensePath::Mmp && live.matmul.token == DensePath::Prefill);
  assert(older.matmul.hidden == DensePath::Mmp && older.matmul.token == DensePath::Mmp);
  // A branch can diverge at an earlier restored checkpoint and then
  // diverge *again* when a member forks the driver's shared prefix.
  for (size_t cut : {0u, 1u, 2048u, 4096u}) {
    for (size_t reused : {size_t(0), cut / 2, cut}) for (bool diverge : {false, true}) {
      auto member = prompt;
      if (diverge) member[cut] = 7;
      auto old = prompt;
      old[reused] = 77;
      auto pairs = mtp_inputs(std::span(old).first(reused), 0, reused, old[reused]);
      auto at = MtpBoundary{uint32_t(old.size()), bonus}.checkpoint(uint32_t(reused), old);
      if (reused < cut) {
        if (at.repair(uint32_t(reused), prompt[reused])) pairs.back() = prompt[reused];
        auto middle = mtp_inputs(std::span(prompt).first(cut), reused, cut - reused, prompt[cut]);
        pairs.insert(pairs.end(), middle.begin(), middle.end());
        at = {uint32_t(cut), prompt[cut]};
      }
      if (at.repair(uint32_t(cut), member[cut])) pairs.back() = member[cut];
      auto tail = mtp_inputs(std::span(member).subspan(cut), 0, member.size() - cut, bonus);
      pairs.insert(pairs.end(), tail.begin(), tail.end());
      assert(pairs == mtp_inputs(member, 0, member.size(), bonus));
    }
  }
}

static void check_pending_lane_rows() {
  using namespace dankattn::qwen_pf;
  constexpr uint32_t start = 4096;
  std::vector<uint32_t> tokens(start + 8);
  std::iota(tokens.begin(), tokens.end(), 11u);
  // Two lanes share a verify. The driver then admits a prefill or advances
  // a non-speculative request before the other lane consumes its pairs.
  for (uint32_t k = 0; k <= 7; ++k) for (uint32_t accepted = 0; accepted <= k; ++accepted) {
    const uint32_t appended = k ? k - 1 : 0;
    uint32_t pos = start + appended, keep;
    assert(rewind_mtp_pos(false, pos, appended, accepted, appended, keep));
    const uint32_t pending = accepted - keep + 1;
    assert(pos + pending == start + accepted + 1 && pending <= 2);
    for (uint32_t row0 : {0u, 8u}) {
      uint32_t rows[2][16]{};
      auto& verify = rows[joint_verify(true, 1)];
      std::iota(verify, verify + 16, 100u);
      for (bool lanes : {false, true}) for (int mode : {0, 1}) {
        if (lanes && mode == 1) continue;
        std::fill_n(rows[joint_verify(lanes, mode)], 16, 42u);
      }
      for (uint32_t i = 0; i < pending; ++i)
        assert(verify[row0 + keep + i] == 100 + row0 + keep + i);
    }
    // A completed lane can resume with a different token, including zero.
    // An interrupted lane may have started a new draft suffix at 'start'.
    const uint32_t end = pos + pending;
    const auto history = std::span(tokens).first(end);
    for (uint32_t origin : {0u, start}) for (uint32_t first : {0u, 91u}) {
      auto plan = resume_mtp(end, first, true, origin, pos - origin, {end, UINT32_MAX, pending});
      assert(plan.origin == origin && plan.written == pos - origin && plan.replay == pending);
      auto tail = mtp_inputs(history, end - plan.replay, plan.replay, first);
      if (pending == 2) assert(tail.front() == tokens[end - 1]);
      assert(tail.back() == first && plan.origin + plan.written + tail.size() == end);
      assert(mtp_checkpoint_rows(pos, true, origin, plan.written) == pos - origin);
      assert(!mtp_checkpoint_rows(end, true, origin, plan.written));  // still pending
      auto warm = resume_mtp(end, first, true, origin, end - origin, {end, first});
      assert(warm.origin == origin && warm.written == end - origin && warm.replay == 0);
      auto branch = resume_mtp(end, first + 1, true, origin, end - origin, {end, first});
      assert(branch.origin == origin && branch.written == end - origin - 1 && branch.replay == 1);
    }
  }
  // Never advertise unwritten rows, or rewind through the origin of a suffix.
  static_assert(resume_mtp(100, 3, false, 0, 100, {}).origin == 100);
  static_assert(resume_mtp(100, 3, true, 0, 98, {}).origin == 100);
  static_assert(resume_mtp(100, 3, true, 0, 99, {99, 4, 1}).origin == 100);
  static_assert(resume_mtp(100, 3, true, 100, 0, {100, 4}).replay == 0);
  static_assert(resume_mtp(1, 3, true, UINT32_MAX, 2, {}).origin == 1);
  static_assert(mtp_checkpoint_rows(99, true, 100, 10) == 0);
  static_assert(mtp_checkpoint_rows(105, true, 100, 10) == 5);
  static_assert(mtp_checkpoint_rows(105, false, 100, 10) == 0);
}

int main() {
  using namespace dankattn::qwen_pf;
  check_mtp_cuts();
  check_pending_lane_rows();
  // Reverse worker order so a cross-range dependency cannot pass by accident.
  for (uint32_t p0 : {0u, 3u, 131071u}) for (uint32_t ratio : {1u, 4u, 64u}) {
    constexpr uint32_t rows = 137, rot = 64;
    constexpr double theta = 1e7;
    auto inv = rope_freq(theta, rot);
    std::vector<float> tok(2 * rows * rot), blk(tok.size());
    for (int b = 128; b >= 0; b -= 32)
      rope_range(inv.data(), rot, ratio, p0, rows, b, std::min(rows, uint32_t(b + 32)), tok.data(), blk.data());
    for (uint32_t r = 0; r < rows; ++r) for (uint32_t j = 0; j < rot; ++j) {
      const double f = 1.0 / std::pow(theta, double(2 * (j % (rot / 2))) / double(rot));
      auto check = [](float a, float b) { assert(std::memcmp(&a, &b, sizeof(float)) == 0); };
      const double a = double(p0 + r) * f, b = double((p0 + r) / ratio * ratio) * f;
      check(tok[r * rot + j], float(std::cos(a)));
      check(tok[(rows + r) * rot + j], float(std::sin(a)));
      check(blk[2 * r * rot + j], float(std::cos(b)));
      check(blk[(2 * r + 1) * rot + j], float(std::sin(b)));
    }
  }
  static_assert(need_last(0, true, true) && need_last(1, true, false));
  static_assert(!need_last(1, true, true) && !need_last(1, false, false));
  static_assert(need_last(0, true, true, 0) && !need_last(1, true, true, 0));
  static_assert(!need_last(0, true, false, 0));
  assert(mtp_count(nullptr, 3, 1) == 3);
  assert(mtp_count("0", 3, 1) == 1);  // KLO must always create a first draft.
  assert(mtp_count("0", 2) == 0);     // XN=0 disables extensions.
  for (auto invalid : {"", "-1", "3x", "4294967296"}) assert(mtp_count(invalid, 2) == 2);
  static_assert(!mtp_can_extend(3, 0, 13, 16, 15));
  static_assert(!mtp_can_extend(0, 2, 13, 16, 15));
  static_assert(!mtp_can_extend(3, UINT32_MAX, UINT32_MAX, 16, 15));
  static_assert(!mtp_can_extend(13, 2, 15, 16, 15));
  static_assert(!mtp_can_extend(3, 2, 13, 16, 4));
  static_assert(mtp_can_extend(11, 2, 13, 16, 13));
  uint32_t chain = 3;
  while (mtp_can_extend(chain, 2, 13, 16, 7)) chain += 2;
  assert(chain == 7);
  static_assert(!overwrite_ring(2047, 2048) && overwrite_ring(2048, 2048));
  static_assert(ring_complete(1024, 1024, 1024, 2048));
  static_assert(ring_complete(8192, 8192, 2048, 2048));
  static_assert(!ring_complete(8192, 8191, 2048, 2048));
  static_assert(!ring_complete(8192, 8192, 2047, 2048));
  static_assert(advance_valid(500, 512, 2048) == 1012);
  static_assert(advance_valid(1, UINT32_MAX, 2048) == 2048);
  static_assert(ckpt_df2_usable(8192, true, 8192, 2048, false, 0, 2048));
  static_assert(!ckpt_df2_usable(8192, true, 8191, 2048, true, 8192, 2048));
  static_assert(ckpt_df2_usable(1024, false, 1025, 2048, true, 1536, 2048));
  static_assert(!ckpt_df2_usable(1024, false, 1025, 2048, false, 1536, 2048));
  static_assert(!ckpt_df2_usable(8192, false, 10239, 2048, true, 12000, 2048));
  static_assert(ckpt_df2_usable(8192, false, 10240, 2048, false, 12000, 2048));
  static_assert(fork_ckpt_df2_usable(8192, true, 4096, 8192));
  static_assert(!fork_ckpt_df2_usable(8192, true, 4096, 8191));
  static_assert(!fork_ckpt_df2_usable(8192, false, 4096, 9000));
  static_assert(fork_ckpt_df2_usable(4096, false, 4096, 9000));
  static_assert(rewind_limit(110592, 111943, 2048, true, 112199, 2048) == 109895);
  static_assert(rewind_limit(86016, 87127, 2048, true, 87325, 2048) == 85079);
  static_assert(rewind_limit(86016, 88064, 2048, true, 89000, 2048) == 86016);
  static_assert(rewind_limit(86016, 88063, 2048, true, 89000, 2048) == 86015);
  static_assert(rewind_limit(1024, 1100, 2048, true, 1536, 2048) == 1024);
  static_assert(rewind_limit(1024, 1100, 2048, false, 1536, 2048) == 0);
  static_assert(rewind_limit(8192, 8200, 2048, true, 8192, 2048) == 8192);
  // Admission uses checkpoint spacing, including a final one-token anchor.
  static_assert(fork_limit(3071, true, true, 2048, 1024) == 0);
  static_assert(fork_limit(3072, true, true, 2048, 1024) == 1024);
  static_assert(fork_limit(4095, true, true, 2048, 1024) == 1024);
  static_assert(fork_limit(4096, false, false, 0, 2048) == 2048);
  static_assert(fork_limit(4097, false, false, 0, 2048) == 4096);
  static_assert(fork_limit(8192, true, false, 2048, 2048) == 0);
  static_assert(fork_limit(8192, true, true, 0, 2048) == 0);
  static_assert(fork_limit(4095, true, true, 2048, 2048) == 0);
  static_assert(fork_limit(4096, true, true, 2048, 2048) == 2048);
  for (unsigned n = 1; n < 500; ++n) {
    unsigned full[73] = {}, trimmed[73] = {};
    for (unsigned i = 0; i < n;) {
      unsigned end = std::min(n, i + 1 + (i + n) % 111);
      bool skip = overwrite_ring(n - end, 73);
      for (; i < end; ++i) {
        full[(i + 57) % 73] = i + 1;
        if (!skip) trimmed[(i + 57) % 73] = i + 1;
      }
    }
    assert(std::equal(full, full + 73, trimmed));
  }
  // A private slice fetch must hash the same tokens as the synchronous
  // gather after the current slice has been appended, including EOS.
  std::vector<uint32_t> history{13, 17, 19}, current(64, 42), next(129, 7);
  current[62] = 0;
  history.insert(history.end(), current.begin(), current.end());
  for (unsigned order = 2; order <= 8; ++order) {
    auto staged = dankattn::prompt_window(current, next.data(), next.size(), order);
    assert(staged == dankattn::prompt_window(history, next.data(), next.size(), order));
    assert(staged.size() == next.size() + order - 1);
  }
  // Two actual failures: a five-token decode tail, and a 293-row prefill
  // that incorrectly dropped below the dense matmul cutoff of 512.
  static_assert(slice(1024, 2053, 1024, 4096).rows >= 64);
  static_assert(slice(2048, 2341, 1024, 4096).full_rows == 2341);
  static_assert(slice(4096, 4100, 1024, 4096).rows == 4);
  static_assert(slice(4096, 4100, 1024, 4096).full_rows == 4);
  static_assert(slice(4077, 8192, 1024, 4096, 4077).full_rows == 19);
  static_assert(slice(940, 1060, 512, 4096, 600).full_rows == 460);
  // Vary the number of decoding lanes between slices. The canonical feed
  // boundaries and the amount of the first tile reused must remain fixed.
  for (uint32_t mp : {512u, 1024u, 2048u, 4096u}) {
    for (uint32_t start : {0u, 11u, 128u, mp-7, mp, mp+17}) {
      for (uint32_t n = 1; n <= 2*mp+129; n++) {
        const uint32_t total = start+n;
        uint32_t tile = start, pos = start;
        constexpr uint32_t limits[] = {64, 81, 128, 257, 512, 1024, 4096};
        uint32_t i = n%7;
        while (pos < total) {
          uint32_t cap = std::min(limits[i++ % 7], mp);
          const uint32_t end = std::min(total, tile + (mp - tile%mp));
          const auto s = slice(pos,total,cap,mp,start);
          assert(s.rows > 0 && pos + s.rows <= end);
          assert(s.full_rows == end-tile);
          assert(s.rows >= 64 || s.rows == s.full_rows);
          assert(s.rows <= cap || s.rows < 128);
          pos += s.rows;
          if (pos == end) tile = end;
          else assert(s.rows%32 == 0 && end-pos >= 64);
        }
        assert(pos == total);
      }
    }
  }
  // DFlash2 never writes the MTP KV cache: rejections must leave mtp_pos untouched
  // (preventing uint32_t underflow -> invalid KV resize on elastic KV growth).
  {
    uint32_t mtp_pos = 0, keep = 99;
    assert(rewind_mtp_pos(/*has_df2=*/true, mtp_pos, /*appended=*/6, /*accepted=*/0, /*jd=*/0, keep));
    assert(mtp_pos == 0 && keep == 0);
    mtp_pos = 20;
    for (int round = 0; round < 10; ++round) {
      assert(rewind_mtp_pos(/*has_df2=*/true, mtp_pos, /*appended=*/13, /*accepted=*/1, /*jd=*/1, keep));
      assert(mtp_pos == 20 && keep == 0);
    }
    // MTP path: normal rewind, exact-zero boundary, and underflow detection.
    mtp_pos = 100 + 6;
    assert(rewind_mtp_pos(/*has_df2=*/false, mtp_pos, /*appended=*/6, /*accepted=*/4, /*jd=*/2, keep));
    assert(keep == 2 && mtp_pos == 102);
    mtp_pos = 4;
    assert(rewind_mtp_pos(/*has_df2=*/false, mtp_pos, /*appended=*/6, /*accepted=*/2, /*jd=*/6, keep));
    assert(keep == 2 && mtp_pos == 0);
    mtp_pos = 2;
    assert(!rewind_mtp_pos(/*has_df2=*/false, mtp_pos, /*appended=*/6, /*accepted=*/3, /*jd=*/3, keep));
    assert(mtp_pos == 2);
    mtp_pos = 0;
    assert(!rewind_mtp_pos(/*has_df2=*/false, mtp_pos, /*appended=*/6, /*accepted=*/0, /*jd=*/0, keep));
    assert(mtp_pos == 0);
  }
  puts("Qwen interleaved prefill boundaries OK");
}
