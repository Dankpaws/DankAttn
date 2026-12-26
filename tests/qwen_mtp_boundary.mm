// Native MTP state has one-token lookahead. Speculative-vs-plain output
// alone cannot detect stale rows because the verifier rejects bad drafts.
#include "../engine/model.h"
#include "../engine/core/cli.h"
#include <cassert>
#include <cstring>

using qwen::Model;
using Tokens = std::vector<uint32_t>;

struct State {
  uint32_t token, draft, origin, rows;
  std::vector<uint8_t> bytes;
  bool operator==(const State&) const = default;
};

static State state(Model& m, uint32_t token) {
  assert(m.mtp_synced && m.mtp_lane_origin + m.mtp_pos == m.pos);
  State s{token, m.seed, m.mtp_lane_origin, m.mtp_pos, {}};
  auto take = [&](id<MTLBuffer> b, size_t off, size_t len) {
    assert(b && off + len <= b.length);
    const auto* p = static_cast<const uint8_t*>(b.contents) + off;
    s.bytes.insert(s.bytes.end(), p, p + len);
  };
  for (id<MTLBuffer> b : {m.mtp.Kc, m.mtp.Vc}) {
    if (m.kv8) {
      take(b, 0, m.kv_data(s.rows));
      take(b, m.kv_data(m.kv_cap), m.kv_bytes(s.rows) - m.kv_data(s.rows));
    } else {
      take(b, 0, m.kv_bytes(s.rows));
    }
  }
  take(m.mtp.rawk, 0, size_t(s.rows) * m.ihd * 2);
  take(m.mtp.bk, 0, size_t(s.rows / m.ratio) * m.ihd * 4);
  return s;
}

static void check(const char* label, uint32_t cut, const State& ref, const State& got) {
  size_t diff = 0;
  if (ref.bytes.size() == got.bytes.size()) {
    for (size_t i = 0; i < ref.bytes.size(); ++i) diff += ref.bytes[i] != got.bytes[i];
  }
  printf("%s %s cut=%u origin=%u/%u rows=%u/%u changed=%zu target=%u/%u draft=%u/%u\n",
         got == ref ? "PASS" : "FAIL", label, cut, ref.origin, got.origin, ref.rows, got.rows,
         diff, ref.token, got.token, ref.draft, got.draft);
  fflush(stdout);
  assert(got == ref);
}

static void prefill(Model& m, Model& sibling, const Tokens& ids, uint32_t cut, uint32_t unsplit = 0) {
  const Tokens left(ids.begin(), ids.begin() + cut), right(ids.begin() + cut, ids.begin() + cut + 13);
  auto start = [&](uint32_t successor) {
    m.reset();
    m.unsplit_rows = unsplit;
    m.feed(left, true, nullptr, right.size(), nullptr, {}, successor);
    m.unsplit_rows = 0;
  };
  // Compare the KV-only path with a full draft pass on identical pairs.
  // The target's last fused norm can leave unrelated quantization in scratch.
  m.reset();
  m.unsplit_rows = unsplit;
  const auto anchor = m.feed(left, true);
  m.unsplit_rows = 0;
  const auto full = state(m, anchor);
  start(anchor);
  assert(full.bytes == state(m, anchor).bytes);
  start(right[0]);
  const auto good = state(m, 0);
  const auto ref = state(m, m.feed(right, true));
  const auto other = (right[0] + 1) % m.vocab;
  start(other);
  assert(good.bytes != state(m, 0).bytes);  // Ensure this successor changes actual draft K/V.
  sibling.fork_from(m);
  check("fork", cut, ref, state(sibling, sibling.feed(right, true)));
  check("resume", cut, ref, state(m, m.feed(right, true)));
  if (cut % Model::CKPT == 0) {
    start(other);
    m.feed({other, right[1], right[2]}, true);
    const size_t copied = sibling.fork_prefix(m, cut);
    assert(copied == cut);
    check("fork-prefix", cut, ref, state(sibling, sibling.feed(right, true)));
    const bool restored = m.restore_ckpt(cut);
    assert(restored && m.pos == cut);
    check("checkpoint", cut, ref, state(m, m.feed(right, true)));
  }
}

// Force a one-draft verify with zero or one accepted draft. Interrupt it,
// do unrelated work on the driver and resume with a changed next token.
static void terminal(Model& driver, Model& lane, const Tokens& ids, bool accept, bool target_only) {
  const Tokens prefix(ids.begin(), ids.begin() + 64);
  driver.reset();
  const uint32_t anchor = driver.feed(prefix, false);
  const uint32_t next = driver.feed({anchor}, false);
  lane.reset();
  const auto given = lane.feed(prefix, !target_only);
  assert(given == anchor);
  lane.spec_level = 0;
  lane.seed = accept ? next : (next + 1) % lane.vocab;
  std::vector<Tokens> acc(1), out(1);
  std::vector<bool> live{true};
  Tokens x{anchor};
  driver.spec_lanes_round(driver, {&lane}, x, acc, out, live, 32, nullptr);
  const uint32_t pending = accept ? 2 : 1;
  assert(acc[0].size() == pending && out[0].size() == pending && out[0][0] == next);
  // Another prefill can run on the pool driver before the lane retires.
  driver.reset();
  driver.feed(Tokens(ids.begin() + 200, ids.begin() + 237), true);
  lane.keep_mtp_tail(driver, pending);
  const Tokens tail{(x[0] + 1) % lane.vocab, ids[77], ids[78]};
  driver.reset();
  driver.feed(Tokens(ids.begin() + 300, ids.begin() + 380), true);
  const auto got = state(lane, lane.feed(tail, true));

  // Repeat the same target history with every successor known in advance.
  driver.reset();
  driver.feed(prefix, !target_only);
  Tokens committed{anchor};
  if (accept) committed.push_back(next);
  driver.feed(committed, true, nullptr, tail.size(), nullptr, {}, tail[0]);
  const auto ref = state(driver, driver.feed(tail, true));
  assert(ref.origin == (target_only ? prefix.size() : 0));
  check(target_only ? "target-only" : "pending", pending, ref, got);
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  setenv("DANKATTN_DRAFTER", "mtp", 1);
  @autoreleasepool {
    const auto ids = dankattn::cli::read_ids("tests/data/ids8k.bin");
    assert(ids.size() >= 4096 + 13);
    Model m(argv[1], 8192);
    assert(m.has_mtp && m.mtp.attn && !m.has_df2);
    Model sibling(argv[1], m.cap, &m);
    for (uint32_t cut : {1u, 4u, 16u, 17u, 127u, 128u, 129u, 255u, 257u, 511u, 512u, 513u,
                         Model::CKPT, 1025u, 4096u}) prefill(m, sibling, ids, cut);
    prefill(m, sibling, ids, 64, 4096);
    terminal(m, sibling, ids, false, false);
    terminal(m, sibling, ids, true, false);
    terminal(m, sibling, ids, false, true);
  }
  return 0;
}
