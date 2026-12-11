#include "core/sample.h"
#include "prompt_window.h"
#include <cassert>
#include <cstdio>
#include <random>

int main() {
  std::mt19937 rng(42);
  // Every lookback used by rows_bf16 must be identical, including EOS and short prefixes.
  for (int i = 0; i < 10000; ++i) {
    const size_t order = 2 + rng() % 7, m = 1 + rng() % 16;
    std::vector<uint32_t> history(rng() % 257), rows(m);
    for (auto& v : history) v = rng() % 13;
    for (auto& v : rows) v = rng() % 13;
    const auto window = dankattn::prompt_window(history, rows.data(), m, order);
    assert(window.size() <= order - 1 + m);
    history.insert(history.end(), rows.begin(), rows.end());
    for (size_t r = 0; r < m; ++r) {
      for (size_t d = 0; d < order; ++d) {
        const size_t a = history.size() - m + r, b = window.size() - m + r;
        assert((a < d) == (b < d));
        if (a < d || history[a - d] == 0) {
          if (a >= d) assert(window[b - d] == 0);
          break;
        }
        assert(history[a - d] == window[b - d]);
      }
    }
  }
  float values[] = {0, 1, 2, 3};
  float lp;
  std::vector<std::pair<uint32_t, float>> tops;
  for (uint32_t id = 0; id < 4; ++id) {
    // Logprobs report the given token even when it is outside the returned top two.
    const auto t = dankattn::sample::sample_and_logprobs(
        values, 4, nullptr, 1, 1, 1, 1, 2, 3, true, 2, lp, tops, id);
    assert(t == id && tops.size() == 2 && tops[0].first == 3 && tops[1].first == 2);
    assert(std::abs(lp - (values[id] - std::log(1 + std::exp(1.) + std::exp(2.) + std::exp(3.)))) < 1e-6);
  }
  puts("ALL QWEN EXECUTION TESTS PASSED");
}
