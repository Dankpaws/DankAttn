#include "core/qwen_plan.h"
#include <cassert>
#include <map>
#include <memory>
#include <cstdio>
using namespace dankattn;
int main() {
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
  puts("ALL QWEN PLAN TESTS PASSED");
}
