// c++ -O2 -pthread -std=c++20 tests/hy4_engram_cache.cpp -o /tmp/cache-test && /tmp/cache-test
#include "../engine/hy4/engram_cache.h"
#include <array>
#include <cassert>
#include <thread>
#include <vector>

using Row = std::array<uint8_t, 96>;
static Row value(uint64_t key) {
  Row row{};
  for (size_t i = 0; i < row.size(); i++) row[i] = uint8_t((key >> (8*(i%8))) ^ i);
  return row;
}
int main() {
  hy4::EngramCache c;
  Row copy;
  for (size_t limit : {0, 96, 105, 212, 8192}) {
    c.init(limit, copy.size());
    assert(!c.get(0, copy.data()));
    for (uint64_t k : {0ull, 0xFFFFFFFFull, 0x100000000ull, ~0ull}) {
      c.put(k, value(k).data());
      if (limit >= 105) {
        assert(c.get(k, copy.data()) && copy == value(k));
        if (limit == 105) assert(!c.get(k^0x100000000ull, copy.data()));
      } else assert(!c.get(k, copy.data()));
    }
    if (limit < 105) continue;
    std::vector<std::thread> threads;
    std::atomic<uint32_t> hits{0};
    for (unsigned worker = 0; worker < 8; ++worker) {
      threads.emplace_back([worker, &hits, &c] {
        Row output;
        uint64_t state = worker+17;
        for (unsigned i = 0; i < 60000; ++i) {
          state = state * 6364136223846793005ull + 1;
          const uint64_t key = ((state>>54) % 37u) * 0x100000001ull;
          Row data = value(key);
          c.put(key,data.data());
          if (c.get(key,output.data())) {
            assert(data == output);
            ++hits;
          }
        }
      });
    }
    for (auto& th : threads) th.join();
    assert(hits > 0);
  }
}
