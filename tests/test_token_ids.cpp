// CPU protocol checks. Compile as Objective-C++ on macOS to exercise the
// actual speculative serving loop with stubbed model callbacks as well.
#include "core/proto.h"
#ifdef __OBJC__
#include "core/serve_loop.h"
#endif
#include <cassert>
#include <cstdio>
#include <unistd.h>

using namespace dankattn;
constexpr uint32_t vocab = 32;
using Tokens = std::vector<uint32_t>;

static void check_terminal() {
  FILE* capture = std::tmpfile();
  assert(capture);
  std::fflush(stdout);
  int saved = dup(STDOUT_FILENO);
  assert(saved >= 0 && dup2(fileno(capture), STDOUT_FILENO) >= 0);

  proto::Request bad, good;
  bad.rid = 1;
  good.rid = 2;
  assert(!bad.accept_jump({0, vocab - 1, vocab}, vocab));
  proto::send_result(bad, 0, 0, 0, 0, false, 0, 0);
  assert(good.accept_jump({0, vocab - 1}, vocab));
  proto::send_result(good, 0, 2, 0, 0, false, 0, 0);
  assert(dup2(saved, STDOUT_FILENO) >= 0);
  close(saved);

  std::rewind(capture);
  uint32_t error[3], end[10];
  assert(std::fread(error, sizeof error, 1, capture) == 1);
  assert(error[0] == bad.rid && error[1] == proto::ERR && error[2] > 0);
  assert(std::fseek(capture, error[2], SEEK_CUR) == 0);
  assert(std::fread(end, sizeof end, 1, capture) == 1);
  assert(end[0] == good.rid && end[1] == proto::END && end[4] == 2);
  assert(std::fgetc(capture) == EOF);
  std::fclose(capture);
}

#ifdef __OBJC__
static void check_speculative_jump() {
  sched::Inbox in;
  auto q = std::make_shared<proto::Request>();
  q->rid = 3;
  q->flags = 64u | 256u;
  in.live[q->rid] = q;
  q->cancel = true;
  bool ff = false;
  Tokens ids;
  std::vector<Tokens> masks;
  in.mask_q[q->rid].push_back({false, {3}, {}});
  in.spec_mask_q[q->rid].push_back({{4}});
  assert(!in.pop_ctrl(q->rid, q->cancel, ff, ids));
  assert(in.try_pop_ctrl(q->rid, q->cancel, ff, ids) == -1);
  assert(!in.pop_spec_masks(q->rid, q->cancel, masks));
  q->cancel = false;
  assert(in.pop_ctrl(q->rid, q->cancel, ff, ids) && ids == Tokens{3});
  assert(in.pop_spec_masks(q->rid, q->cancel, masks) && masks.front() == Tokens{4});
  in.mask_q[q->rid].push_back({true, {1, 2, vocab}, {}});
  uint32_t anchor = 5;
  Tokens drafts;
  auto unexpected = [](auto&&...) { assert(false); return 0u; };
  in.mask_q[q->rid].push_front({false, {}, {}});
  bool rolled_back = false;
  auto cancelled = serve_loop::run_exact_spec_round(
      in, *q, vocab, anchor, 0, 64, 0, false, 0, drafts,
      unexpected, unexpected, unexpected,
      [&](auto&&...) { q->cancel = true; },
      [&](uint32_t p, uint32_t rows) { assert(!p && rows == 1); rolled_back = true; },
      unexpected, unexpected);
  assert(cancelled.stopped && rolled_back && anchor == 5);
  q->cancel = false;
  auto result = serve_loop::run_exact_spec_round(
      in, *q, vocab, anchor, 0, 64, 0, false, 0, drafts,
      unexpected, unexpected, unexpected, unexpected, unexpected, unexpected, unexpected);
  assert(result.stopped && q->invalid_jump && q->seen_counts.empty() && anchor == 5);
}
#endif

int main() {
  proto::Request valid;
  valid.ids = {0};
  valid.force = {0, vocab - 1};
  assert(proto::bad_token_ids(valid, vocab).empty());
  assert(valid.accept_jump({}, vocab));
  assert(valid.accept_jump(valid.force, vocab));
  for (auto id : {vocab, UINT32_MAX}) {
    for (const auto& span : {Tokens{id, 1}, Tokens{1, id, 2}, Tokens{1, 2, id}}) {
      proto::Request req;
      req.ids = {1};
      req.force = span;
      assert(proto::bad_token_ids(req, vocab).find("forced token") != std::string::npos);
      assert(!req.accept_jump(span, vocab));
      assert(req.invalid_jump && req.seen_counts.empty());
    }
  }
  check_terminal();
#ifdef __OBJC__
  check_speculative_jump();
#endif
  puts("TOKEN ID CHECKS PASSED");
}
