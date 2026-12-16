#include "core/qwen_plan.h"
#include <cassert>
#include <map>
#include <memory>
#include <cstdio>
using namespace dankattn;
int main() {
  static_assert(plan::warm_turn(54978, 45056, false, 2048));
  static_assert(!plan::warm_turn(54978, 45056, true, 2048));
  static_assert(!plan::warm_turn(19366, 4096, false, 2048));
  static_assert(!plan::warm_turn(2048, 2047, false, 2048));
  static_assert(!plan::warm_turn(4096, 2048, false, 2048));
  static_assert(plan::warm_turn(65536, 49152, false, 2048));
  static_assert(!plan::warm_turn(65537, 49152, false, 2048));
  std::map<int, std::vector<std::shared_ptr<proto::Request>>> pending;
  auto add = [&](int id, int time) {
    auto m = std::make_shared<proto::Request>();
    m->grp1 = 2;
    m->arrived += std::chrono::seconds(time);
    pending[id].push_back(m);
  };
  add(1, 1); add(2, 2);
  assert(plan::oldest_ready(pending) == pending.end());
  add(2, 3); add(1, 4);
  assert(plan::oldest_ready(pending)->first == 2);
  pending.erase(2);
  assert(plan::oldest_ready(pending)->first == 1);
  proto::Request q;
  q.ids.resize(12000);
  q.max_new = 8192;
  q.flags = 1;
  q.top_k = 20;
  auto p = plan::make(q, 65536);
  static_assert(plan::vision_checkpoint_limit(89000, 92205, 2048) == 89000);
  static_assert(plan::vision_checkpoint_limit(89000, 89100, 2048) == 87052);
  static_assert(plan::vision_checkpoint_limit(8192, 9000, 0) == 8192);
  static_assert(plan::vision_checkpoint_limit(4096, 4096, 0) == 4095);
  static_assert(plan::vision_checkpoint_limit(128, 2048, 2048) == 0);
  static_assert(plan::vision_checkpoint_limit(128, 0, 0) == 0);
  assert(p.output == 8192);
  assert(!p.fits_lane(q.ids.size(), 16384, 2048)); // old scheduler cut this to 4,376
  assert(p.fits_lane(q.ids.size(), 20200, 2048));
  q.max_new = UINT32_MAX;
  assert(plan::make(q, 12008).output == 0);
  assert(plan::make(q, 12009).output == 1);
  assert(plan::make(q, 0).output == 0);
  for (unsigned cap = 12000; cap <= 30000; ++cap) {
    auto a = plan::make(q, 20000);
    if (a.fits_lane(q.ids.size(), cap, 0))
      assert(plan::make(q, cap).output >= a.output);
  }
  static_assert(plan::elastic_pool(1048576, 64));
  static_assert(plan::elastic_pool(1048576, 262144 - 249856));
  static_assert(!plan::elastic_pool(1048576, 262144 - 249856 + 1));
  static_assert(!plan::elastic_pool(262144, 64));
  static_assert(!plan::elastic_pool(2097152, 64));
  static_assert(!plan::elastic_pool(1048575, 64));
  auto loan = plan::loan(1048576, 32768, 8);
  assert(loan.count == 3 && loan.limit == 249856);
  assert(!plan::loan(131072, 32768, 8).count);
  assert(!plan::loan(1048576, 16384, 8).count);
  assert(!plan::loan(1048576, 262144, 8).count);
  assert(!plan::loan(1048576, 32768, 0).count);
  assert(!plan::loan(1048575, 32768, 8).count);
  assert(plan::loan(262144, 32768, 2).count == 2);
  q.ids.resize(16000);
  q.max_new = 32768;
  assert(!plan::make(q, 1048576).fits_lane(q.ids.size(), 32768, 2048));
  assert(plan::make(q, 1048576).fits_lane(q.ids.size(), loan.limit, 2048));
  assert(loan.fits_slot(q));
  q.ids.resize(216099);
  assert(loan.fits_slot(q));
  assert(plan::make(q, 1048576).fits_lane(q.ids.size(), loan.limit, 2048));
  q.ids.resize(loan.limit - q.max_new - plan::reserve);
  assert(loan.fits_slot(q));
  ++q.max_new;
  assert(!loan.fits_slot(q));
  q.max_new = UINT32_MAX;
  assert(!loan.fits_slot(q));
  for (uint32_t cap = 262144; cap <= 1048576; cap += 4096) {
    auto a = plan::loan(cap, 32768, 8);
    assert(a.count == 3 && a.limit % 4096 == 0);
    assert(a.limit + 64 + a.count * a.limit * 17 / 16 <= cap);
    assert(a.limit + 64 + (a.limit + 512) * a.count <= cap);
  }
  puts("ALL QWEN PLAN TESTS PASSED");
}
