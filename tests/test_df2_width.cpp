#include "core/df2_width.h"
#include <cassert>
#include <cmath>

int main() {
  qwen::Df2RowCost cost;
  const auto half = [](unsigned) { return 0.5; };
  // Third row earns .125 tokens, above the new price but below .2 * .67.
  assert(cost.choose(7, .2, half) == 3);
  assert(cost.choose(7, .4, half) == 2);
  assert(cost.choose(0, .2, half) == 0);
  assert(cost.choose(14, .2, [](unsigned) { return 1.; }) == 14);
  assert(cost.choose(14, .2, [](unsigned) { return 0.; }) == 0);
  const double initial = cost.price(.2);
  for (unsigned i = 0; i < 100; ++i) cost.observe(4, 20 + i % 2);
  assert(std::abs(cost.price(.2) - initial) < 1e-10);
  cost = {};
  for (unsigned i = 0; i < 100; ++i) {
    cost.observe(4, 10);
    cost.observe(16, 19);
  }
  assert(std::abs(cost.price(.2) - .15) < .002);
  assert(cost.choose(7, .2, half) == 2);

  for (unsigned mode = 0; mode < 4; ++mode) {
    qwen::Df2Width w{mode};
    assert(w.gamma(7, 15) == 7);
    w.observe(1);
    w.observe(2);
    assert(w.gamma(7, 15) == 7);
    w.observe(0);
    assert(w.gamma(7, 15) == ((mode & 1) ? 3u : 7u));
    w.observe(3);
    assert(w.gamma(7, 15) == 7);
    w.observe(9);
    assert(w.gamma(7, 15) == ((mode & 2) ? 14u : 7u));
    for (unsigned chosen = 0; chosen <= 15; ++chosen) {
      w.observe(chosen);
      for (unsigned room = 0; room <= 15; ++room) {
        const unsigned k = w.gamma(7, room);
        assert(k && k <= (room ? room : 1));
        assert(k <= ((mode & 2) ? 14u : 7u));
        if (room > k && w.can_chain(k, 7)) assert(k == 7);
      }
    }
  }
}
