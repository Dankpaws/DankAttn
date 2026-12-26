// g++ -std=c++20 -O2 -pthread -Iengine tests/test_nonblocking_ctrl.cpp
#include "core/serve_loop.h"
#include <array>
#include <cassert>
#include <unistd.h>

using namespace dankattn;
using namespace std::chrono_literals;
using Tokens = std::vector<uint32_t>;
using Clock = std::chrono::steady_clock;
using sched::Wait;
constexpr uint32_t V = 16;
using Scratch = std::array<float, V * 2>;

static sched::ReqP request(sched::Inbox& in, uint32_t rid, uint32_t flags = 64 | 256) {
  auto q = std::make_shared<sched::Req>();
  q->rid = rid;
  q->flags = flags;
  q->max_new = 100;
  in.live[rid] = q;
  return q;
}

static void push(sched::Inbox& in, uint32_t rid, Tokens ids, bool jump = false, Tokens words = {}) {
  std::lock_guard lock(in.mu);
  in.mask_q[rid].push_back({jump, std::move(ids), std::move(words)});
  in.notify_all();
}

// Use the production jump/park/resume loop with a CPU sampler. Every lane
// reuses the same two rows, including the mock forward after a forced span.
struct Lane {
  sched::ReqP q;
  uint32_t pos = 1, token = UINT32_MAX, feeds = 0;
  bool length = false, prefilling = false;
  Tokens output;

  Lane(sched::Inbox& in, uint32_t id, uint32_t flags = 64 | 256) : q(request(in, id, flags)) {}

  bool turn(sched::Inbox& in, Scratch& buf, uint32_t peak, uint32_t selected = UINT32_MAX) {
    if (!q->control.parked()) {
      buf.fill(-1);
      buf[V + peak] = 10;
    }
    auto emit = [&](uint32_t t) { output.push_back(t); return false; };
    auto feed = [&](const Tokens& ids) {
      ++feeds;
      pos += ids.size();
      buf.fill(-1);
      buf[V + ids.back()] = 10;
      return V * sizeof(float);
    };
    const bool alive = sched::sample_or_jump(
        in, *q, buf.data(), V * sizeof(float), V, pos, token, emit, feed, 10000, length, selected,
        [&](size_t off, const Tokens* allow, float& lp, auto& tops, uint32_t choice) {
          return sample::sample_and_logprobs(buf.data() + off / sizeof(float), V, allow,
                                              0, 1, 0, 0, 0, pos, false, 0, lp, tops, choice);
        });
    if (alive && !q->control.parked()) { emit(token); ++pos; }
    return alive;
  }
};

static void delayed_mask() {
  sched::Inbox in;
  Scratch buf;
  std::vector<Lane> active;
  active.emplace_back(in, 1);
  active.emplace_back(in, 2, 0);
  auto& a = active[0];
  auto& b = active[1];
  const auto start = Clock::now();
  assert(a.turn(in, buf, 7));
  assert(a.q->control.wait == Wait::Row && !in.runnable(*a.q));
  assert(in.control_timeout == 5s);
  auto deadline = a.q->control.deadline;
  // B finishes before the producer even starts sending A's control.
  for (uint32_t i = 0; i < 100; ++i) {
    assert(in.decoding_lanes(active) == std::vector<size_t>{1});
    assert(b.turn(in, buf, i % V));
    assert(b.token == i % V);
    assert(a.output.empty() && !in.runnable(*a.q));
  }
  assert(Clock::now() - start < 1s && b.output.size() == 100);
  in.forget(2);
  active.pop_back();
  assert(a.turn(in, buf, 0) && a.q->control.deadline == deadline);
  push(in, 1, {3, 7}, false, {(1u << 3) | (1u << 7)});
  assert(in.decoding_lanes(active) == std::vector<size_t>{0});
  assert(a.turn(in, buf, 0));
  assert(a.output == Tokens{7} && a.q->seen_counts.at(7) == 1);
  assert(!a.q->control.parked() && a.q->control.row.empty());
  uint32_t word;
  assert(a.q->packed_mask.upload(&a.q->control.mask0, &word, 1) && word == 136);
  assert(a.turn(in, buf, 2, 6));
  buf.fill(42);
  push(in, 1, {});
  assert(a.turn(in, buf, 0) && a.token == 6 && a.q->packed_mask.words.empty());
}

static void native_mask_timing() {
  sched::Inbox in;
  Scratch buf;
  Lane a(in, 1, 64), b(in, 2, 64);
  // Emulate sampled (non-argmax) choices from a joint forward.
  a.q->control.native = 3;
  b.q->control.native = 7;
  push(in, 2, {});
  assert(a.turn(in, buf, 11) && a.q->control.parked());
  assert(b.turn(in, buf, 12) && b.token == 7);
  buf.fill(42);
  const auto other = buf;
  push(in, 1, {}, true);
  assert(a.turn(in, buf, 0) && a.q->control.parked() && a.feeds == 0);
  assert(buf == other && a.q->control.row.size() == V);
  push(in, 1, {});
  assert(a.turn(in, buf, 0) && a.token == 3);
  assert(buf == other && a.q->control.row.empty());
  // A restricted row still needs logits. A forced token outranks an
  // unrestricted draw even if the forced row had to park.
  push(in, 2, {8});
  assert(b.turn(in, buf, 12) && b.token == 8);
  assert(a.turn(in, buf, 11, 9) && a.q->control.parked());
  push(in, 1, {});
  assert(a.turn(in, buf, 0) && a.token == 9);
  Lane penalized(in, 3);
  penalized.q->control.native = 3;
  push(in, 3, {});
  assert(penalized.turn(in, buf, 11) && penalized.token == 11);
  assert(penalized.q->seen_counts.at(11) == 1);
}

static void slot_yield() {
  sched::Inbox in;
  Scratch buf;
  Lane slot(in, 1), pool(in, 2, 0);
  assert(slot.turn(in, buf, 6));
  in.yield_control(*slot.q, [&] {
    assert(pool.turn(in, buf, 7) && pool.output.size() <= 20);
    if (pool.output.size() == 20) push(in, 1, {6, 7});
    return true;
  });
  assert(pool.output.size() == 20 && slot.turn(in, buf, 0) && slot.token == 6);
  assert(slot.turn(in, buf, 3));
  in.yield_control(*slot.q, [&] {
    slot.q->cancel = true;
    push(in, 1, {3});
    return true;
  });
  assert(!slot.turn(in, buf, 0) && in.mask_q.at(1).size() == 1);
}

// Drive the real reader through a pipe, including cancellation after a
// packet has arrived but before the consumer gets the lane back.
static void wire_cancel() {
  sched::Inbox in;
  Scratch buf;
  Lane lane(in, 11);
  int fds[2];
  assert(pipe(fds) == 0);
  FILE* input = fdopen(fds[0], "rb");
  assert(input);
  in.start_reader({}, input);
  assert(lane.turn(in, buf, 3));
  Tokens packets{proto::MAGIC_MASK, 11, 1, 3, proto::MAGIC_CANCEL, 11,
                 proto::MAGIC_FF, 11, 1, 4, proto::MAGIC_SPECMASK, 11, 1, 1, 5};
  const auto bytes = packets.size() * sizeof(uint32_t);
  assert(write(fds[1], packets.data(), bytes) == ssize_t(bytes));
  close(fds[1]);
  in.join();
  std::fclose(input);
  assert(in.closed && lane.q->cancel && !lane.turn(in, buf, 0));
  assert(in.mask_q.at(11).size() == 2 && in.spec_mask_q.at(11).front().front() == Tokens{5});
  assert(lane.output.empty() && lane.feeds == 0);
}

static void jumps() {
  sched::Inbox in;
  Scratch buf;
  Lane a(in, 3);
  assert(a.turn(in, buf, 1));
  push(in, 3, {4, 5}, true);
  assert(a.turn(in, buf, 0) && a.q->control.parked());
  assert(a.feeds == 1 && a.pos == 3 && (a.output == Tokens{4, 5}));
  buf.fill(99);
  push(in, 3, {}, true);
  push(in, 3, {2, 5});
  assert(a.turn(in, buf, 0) && a.token == 5 && a.feeds == 1);
  assert(a.q->seen_counts.at(5) == 2);
  push(in, 3, {1, V}, true);
  assert(!a.turn(in, buf, 2) && a.q->invalid_jump && a.feeds == 1);
  assert((a.output == Tokens{4, 5, 5}));
}

static void cancelled_or_closed() {
  sched::Inbox in;
  Scratch buf;
  Lane a(in, 4);
  assert(a.turn(in, buf, 1));
  a.q->cancel = true;
  push(in, 4, {9});
  push(in, 4, {3}, true);
  in.spec_mask_q[4].push_back({{2}});
  assert(in.runnable(*a.q) && !a.turn(in, buf, 0));
  bool ff = false;
  Tokens ids;
  std::vector<Tokens> masks;
  assert(in.try_pop_ctrl(4, a.q->cancel, ff, ids) == -1);
  assert(in.try_pop_spec_masks(4, a.q->cancel, masks) == -1);
  assert(in.mask_q.at(4).size() == 2 && in.spec_mask_q.at(4).size() == 1);
  assert(a.output.empty() && !a.q->failure);
  in.forget(4);
  assert(in.mask_q.empty() && in.spec_mask_q.empty());
  Lane b(in, 5);
  assert(b.turn(in, buf, 1));
  in.closed = true;
  assert(in.runnable(*b.q) && !b.turn(in, buf, 1) && !b.q->failure);
}

static void timeout() {
  sched::Inbox in;
  in.control_timeout = 150ms;
  Scratch buf;
  Lane a(in, 1), b(in, 2);
  assert(a.turn(in, buf, 3));
  const auto deadline = a.q->control.deadline;
  for (int i = 0; i < 50; ++i) {
    push(in, 2, {6});
    assert(b.turn(in, buf, 4) && b.token == 6);
    assert(a.turn(in, buf, 1) && a.q->control.deadline == deadline);
  }
  assert(b.output.size() == 50 && !a.q->failure);
  std::this_thread::sleep_until(deadline);
  assert(in.runnable(*a.q) && !a.turn(in, buf, 1));
  assert(a.q->failure && std::strstr(a.q->failure, "timed out") && a.output.empty());
  push(in, 2, {8});
  assert(b.turn(in, buf, 4) && b.token == 8 && !b.q->failure);
}

static void speculative() {
  sched::Inbox in;
  auto q = request(in, 9);
  Lane b(in, 10, 0);
  Scratch buf;
  uint32_t anchor = 1, verified = 0, committed = 0;
  Tokens drafts{2, 3}, emitted;
  auto unexpected = [](auto&&...) { assert(false); return false; };
  auto round = [&] {
    return serve_loop::run_exact_spec_round(
        in, *q, V, anchor, 10, 80, 1, false, 0, drafts,
        [&](uint32_t t) { emitted.push_back(t); return false; },
        [](uint32_t) { return false; }, unexpected,
        [&](const Tokens& v, double*) { assert((v == Tokens{1, 2, 3})); ++verified; },
        unexpected,
        [&](uint32_t r, uint32_t pos, const Tokens* mask, float&, auto&) {
          assert(pos == 11 + r && mask && *mask == Tokens{r + 2});
          uint32_t word = 0;
          assert(q->packed_mask.upload(mask, &word, 1) == (r == 0));
          return mask->front();
        },
        [&](uint32_t p, uint32_t rows, uint32_t acc, const auto&, double) {
          assert(p == 10 && rows == 3 && acc == 2);
          ++committed;
        });
  };
  FILE* capture = std::tmpfile();
  std::fflush(stdout);
  const int saved = dup(STDOUT_FILENO);
  assert(capture && saved >= 0 && dup2(fileno(capture), STDOUT_FILENO) >= 0);
  assert(round().parked && q->control.wait == Wait::Anchor);
  push(in, 9, {2}, false, {4});
  assert(round().parked && q->control.wait == Wait::Spec);
  push(in, 9, {7});  // next anchor must not wake the speculative wait
  for (int i = 0; i < 30; ++i) {
    assert(!in.runnable(*q) && round().parked && b.turn(in, buf, 7));
    assert(!verified && !committed && emitted.empty() && anchor == 1);
  }
  in.spec_mask_q[9].push_back({{3}, {4}});
  assert(in.runnable(*q));
  auto result = round();
  assert(!result.parked && !result.stopped && result.emitted == 2 && anchor == 4);
  assert((emitted == Tokens{2, 3}) && verified == 1 && committed == 1);
  assert(in.mask_q.at(9).size() == 1 && q->seen_counts.at(4) == 1);
  // Neither cancellation nor timeout after a real probe may invoke
  // verification, rollback, or commit.
  q = request(in, 14);
  push(in, 14, {2});
  assert(round().parked && q->control.wait == Wait::Spec);
  q->control.deadline = Clock::now();
  assert(round().stopped && q->failure && verified == 1);
  q = request(in, 15);
  push(in, 15, {2});
  assert(round().parked && q->control.wait == Wait::Spec);
  q->cancel = true;
  in.spec_mask_q[15].push_back({{5}});
  assert(round().stopped && !q->failure && in.spec_mask_q.at(15).size() == 1);
  assert(verified == 1 && committed == 1);
  // Exactly one terminal packet per lane. A timeout is ERR and a
  // cancellation is END. Neither leaves any control queues behind.
  for (unsigned id : {14, 15}) {
    auto req = std::static_pointer_cast<sched::Req>(in.live.at(id));
    sched::finish_request(in, *req, 0, 1, 0, 0, false, 0, req->arrived, nullptr, nullptr, 0);
    assert(!in.live.count(id) && !in.mask_q.count(id) && !in.spec_mask_q.count(id));
  }
  std::fflush(stdout);
  assert(dup2(saved, STDOUT_FILENO) >= 0);
  close(saved);
  std::rewind(capture);
  Tokens wire(21);
  assert(std::fread(wire.data(), 4, wire.size(), capture) == wire.size());
  uint32_t err[3], end[10];
  assert(std::fread(err, sizeof(err), 1, capture) == 1);
  assert(err[0] == 14 && err[1] == proto::ERR && err[2] > 0);
  assert(std::fseek(capture, err[2], SEEK_CUR) == 0);
  assert(std::fread(end, sizeof(end), 1, capture) == 1);
  assert(end[0] == 15 && end[1] == proto::END);
  assert(std::fgetc(capture) == EOF);
  std::fclose(capture);
  assert((wire == Tokens{9, proto::SPEC_PROBE, 2, 2, 3, 9, proto::SPEC_ACCEPT, 1, 9, proto::SPEC_ACCEPT, 1,
                         14, proto::SPEC_PROBE, 2, 2, 3, 15, proto::SPEC_PROBE, 2, 2, 3}));
}

// OPFF after a parked anchor feeds the anchor and span exactly once.
// The next OPMK applies to the saved post-jump row.
static void speculative_jump() {
  sched::Inbox in;
  Scratch buf;
  Lane a(in, 12), b(in, 13, 0);
  uint32_t anchor = 1;
  Tokens drafts{2}, batch;
  auto unexpected = [](auto&&...) { assert(false); return 0u; };
  auto round = [&] {
    return serve_loop::run_exact_spec_round(
        in, *a.q, V, anchor, a.pos, 80, 1, false, 0, drafts,
        [&](uint32_t t) { a.output.push_back(t); return false; }, unexpected,
        [&](const Tokens& ids) {
          batch = ids;
          a.pos += ids.size();
          return !a.turn(in, buf, 8);
        }, unexpected, unexpected, unexpected, unexpected);
  };
  assert(round().parked);
  push(in, 12, {4, 6}, true);
  const auto result = round();
  assert(result.parked && result.did_ff && !result.stopped && a.q->control.wait == Wait::Row);
  assert((batch == Tokens{1, 4, 6}) && (a.output == Tokens{4, 6}));
  assert(b.turn(in, buf, 9));
  push(in, 12, {8, 9});
  assert(a.turn(in, buf, 0) && (a.output == Tokens{4, 6, 8}));
  assert(a.pos == 5 && a.q->seen_counts.at(4) == 1 && a.q->seen_counts.at(6) == 1);
}

static void stress() {
  sched::Inbox in;
  Scratch buf;
  constexpr unsigned count = 32, rounds = 200;
  std::vector<Lane> lanes;
  for (unsigned i = 0; i < count; ++i) {
    lanes.emplace_back(in, i);
    assert(lanes.back().turn(in, buf, i % V));
  }
  // Reverse arrival order and run a concurrent producer while the serving
  // thread scans forward. All 32 requests compete for the same scratch.
  std::thread reader([&] {
    for (unsigned r = 0; r < rounds; ++r)
      for (unsigned i = count; i-- > 0;) {
        push(in, i, {});
        if (i % 4 == 0) std::this_thread::yield();
      }
  });
  const auto stop = Clock::now() + 5s;
  size_t remaining = count * rounds;
  while (remaining) {
    assert(Clock::now() < stop);
    for (auto& a : lanes) {
      size_t n = a.output.size();
      if (n == rounds || !in.runnable(*a.q)) continue;
      assert(a.turn(in, buf, (a.q->rid + n) % V));
      if (a.output.size() != n) {
        assert(a.output.size() == n + 1 && a.token == (a.q->rid + n) % V);
        --remaining;
      }
    }
  }
  reader.join();
  for (auto& a : lanes) {
    assert(!a.q->failure && !a.q->control.parked() && in.mask_q.at(a.q->rid).empty());
    in.forget(a.q->rid);
  }
}

int main() {
  delayed_mask();
  native_mask_timing();
  slot_yield();
  wire_cancel();
  jumps();
  cancelled_or_closed();
  timeout();
  speculative();
  speculative_jump();
  stress();
  std::puts("ALL NONBLOCKING CONTROL TESTS PASSED");
}
