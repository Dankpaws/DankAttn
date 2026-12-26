// c++ -std=c++20 tests/test_nc_release_fixes.cpp -o /tmp/nc_release && /tmp/nc_release
#define NC_GDP_PLAN_TEST
#include "../engine/nemochonk/nemochonk.mm"
#include <bit>
#include <cassert>
#include <string>
#include <atomic>
#include <deque>
#include <limits>
#include <memory>
#include <set>
#include <vector>

#define NC_SERVE_LOGIC_TEST
namespace nemochonk {
#include "../engine/nemochonk/spec.inc"
}

static void test_think_chunks() {
  using namespace nemochonk;
  constexpr uint32_t tokens[] = {7, 34, 8, 34, 35, 35, 34, 9};
  constexpr bool gates[] = {false, false, true, true, true, false, false, true};
  const std::span<const uint32_t> ids(tokens);
  // Resume at every possible prefix, including immediately after a delimiter.
  for (size_t start = 0; start <= ids.size(); ++start) {
    bool state = think_prefix(ids.first(start));
    for (size_t i = start; i < ids.size();) {
      const auto n = think_chunk(ids.subspan(i));
      assert(n && n <= ids.size() - i);
      for (size_t j = i; j < i+n; ++j) assert(state == gates[j]);
      i += n;
      state = think_after(state, ids[i-1]);
    }
    assert(state);
  }
}

static void test_paged_checkpoint_slots() {
  using nemochonk::paged_checkpoint_slots;
  for (auto available : {0, 99, 100, 499, 500, 100000}) {
    assert(paged_checkpoint_slots(false, 32, available, 100) == 0);
    assert(paged_checkpoint_slots(true, 0, available, 100) == 0);
  }
  assert(paged_checkpoint_slots(true, 32, 99, 100) == 0);
  assert(paged_checkpoint_slots(true, 32, 100, 100) == 1);
  assert(paged_checkpoint_slots(true, 32, 1499, 100) == 2);
  assert(paged_checkpoint_slots(true, 1, 100000, 100) == 4);
  assert(paged_checkpoint_slots(true, 32, 100000, 100) == 32);
  assert(paged_checkpoint_slots(true, 65, 100000, 100) == 64);
}

static void test_mmpg_mode() {
  using enum nemochonk::MmpgMode;
  using nemochonk::mmpg_mode;
  assert(mmpg_mode(nullptr, nullptr) == Deep);
  assert(mmpg_mode("0", nullptr) == Deep);
  assert(mmpg_mode("1", nullptr) == Innov);
  assert(mmpg_mode("1", "0") == Innov);
  assert(mmpg_mode("1", "1") == Deep);
  assert(mmpg_mode(nullptr, "0") == Base);
  assert(mmpg_mode("0", "0") == Base);
}

static void test_queue() {
  struct Request { std::atomic<bool> cancel; };
  Request blocked{false}, first{true}, waiting{false}, second{true};
  std::deque<Request*> queue{&blocked, &first, &waiting, &second};
  std::vector<Request*> cancelled;
  assert(nemochonk::queued_cancelled(queue));
  nemochonk::take_cancelled(queue, cancelled);
  assert(!nemochonk::queued_cancelled(queue));
  nemochonk::take_cancelled(queue, cancelled);
  assert((cancelled == std::vector<Request*>{&first, &second}));
  assert((queue == std::deque<Request*>{&blocked, &waiting}));
  blocked.cancel = waiting.cancel = true;
  nemochonk::take_cancelled(queue, cancelled);
  assert(queue.empty() && cancelled.size() == 4);
}

static void test_shared_prompt_boundary() {
  using nemochonk::shared_prompt_boundary;
  for (size_t n : {129, 2048, 2049}) {
    std::vector<unsigned> ids(n, 1), peer(ids);
    for (bool extend : {false, true}) {
      if (extend) peer.push_back(2);
      assert(shared_prompt_boundary(ids, peer, true) == n);
      assert(shared_prompt_boundary(ids, peer, false) == n - 1);
    }
    peer[n - 1] = 2;
    assert(shared_prompt_boundary(ids, peer, true) == n - 1);
  }
}

static void test_shared_boundary_cache() {
  struct Req { std::vector<unsigned> ids; };
  nemochonk::SharedBoundaryCache<Req> cache(3);
  auto a = std::make_shared<Req>(Req{{1, 2, 3, 4}});
  auto b = std::make_shared<Req>(Req{{1, 2, 3, 5}});
  auto c = std::make_shared<Req>(Req{{1, 2, 3, 4, 6}});
  auto d = std::make_shared<Req>(Req{{1, 2, 9}});
  assert(cache.get(0, 1, a, b, true) == 3);
  assert(cache.get(1, 0, b, a, true) == 3);
  assert(cache.get(0, 2, a, c, true) == 4);
  assert(cache.get(0, 0, a, a, true) == 0);
  // A reused lane must not see the previous request pair's length.
  assert(cache.get(0, 1, a, d, true) == 2);
  assert(cache.get(0, 1, a, b, true) == 3);
  nemochonk::SharedBoundaryCache<Req> no_logits(3);
  assert(no_logits.get(0, 2, a, c, false) == 3);
  assert(no_logits.get(2, 0, c, a, false) == 4);
}

static void test_finite_winner() {
  using nemochonk::finite_winner;
  constexpr float inf = std::numeric_limits<float>::infinity();
  const float row[] = {10, inf, -inf, std::numeric_limits<float>::quiet_NaN()};
  assert(finite_winner(row, 0));
  for (unsigned i = 1; i < 4; ++i) assert(!finite_winner(row, i));
  assert(!finite_winner(row, UINT32_MAX));
}

static void test_shortlist() {
  struct Model {
    std::set<unsigned> ids{0, 1, 2, 3, 4};
    void shortlist_reset() { ids = {0, 1}; }
    void shortlist_add(const std::vector<unsigned>& tokens) { ids.insert(tokens.begin(), tokens.end()); }
  } model;
  struct Decoder { std::vector<unsigned> history; } a{{2, 3}}, b{{3, 4}};
  struct Lane { bool occupied; Decoder* dec; } lanes[] = {{true, &a}, {true, &b}};
  lanes[0] = {false, nullptr};
  nemochonk::rebuild_shortlist(model, lanes);
  assert((model.ids == std::set<unsigned>{0, 1, 3, 4}));
  lanes[1] = {false, nullptr};
  nemochonk::rebuild_shortlist(model, lanes);
  assert((model.ids == std::set<unsigned>{0, 1}));
}

static void test_paged_spec() {
  using enum nemochonk::PagedSpec;
  using nemochonk::paged_spec;
  for (bool lookup : {false, true}) {
    assert(paged_spec(false, false, lookup, 0, 0, false, false) == Off);
    assert(paged_spec(true, true, lookup, 0, 4, true, false) == Off);
    assert(paged_spec(true, false, lookup, 0, 0, false, false) == Lookup);
    assert(paged_spec(true, false, lookup, 1, 0, false, true) == Off);
  }
  assert(paged_spec(true, false, true, 0, 4, true, false) == Lookup);
  assert(paged_spec(true, false, false, 0, 4, false, false) == Mtp);
  assert(paged_spec(true, false, false, 1, 4, false, true) == Off);
  assert(paged_spec(true, false, false, 1, 4, true, true) == Mtp);
}

static void test_q4a_metadata() {
  using nemochonk::q4a_metadata_fits;
  assert(q4a_metadata_fits(0, 0));
  assert(!q4a_metadata_fits(0, 0x1p-24f / 15));
  assert(!q4a_metadata_fits(0, 0x1p-25f));
  assert(q4a_metadata_fits(0, std::nextafter(0x1p-25f, 1.f)));
  assert(q4a_metadata_fits(0, 0x1p-24f));
  assert(q4a_metadata_fits(-65504, 65504));
  assert(q4a_metadata_fits(65504, 0));
  assert(!q4a_metadata_fits(-127.f * 1024, 254.f * 1024 / 15));
  assert(!q4a_metadata_fits(0, 127.f * 8192 / 15));
  const float over = std::nextafter(65504.f, 65505.f);
  const float inf = std::numeric_limits<float>::infinity();
  for (float bad : {over, -over, inf, -inf, std::numeric_limits<float>::quiet_NaN()}) {
    assert(!q4a_metadata_fits(bad, 1));
    assert(!q4a_metadata_fits(0, bad));
  }
}

using nemochonk::gdp_wave_plan;

int main() {
  test_think_chunks();
  test_paged_checkpoint_slots();
  test_mmpg_mode();
  test_queue();
  test_shared_prompt_boundary();
  test_shared_boundary_cache();
  test_finite_winner();
  test_shortlist();
  test_paged_spec();
  test_q4a_metadata();
  auto defaults = gdp_wave_plan(nullptr, nullptr);
  assert(defaults && defaults->rows == 1 && defaults->sgs == 4);
  assert(defaults->groups() == 16 && defaults->threads() == 128);

  for (unsigned rows = 0; rows <= 8; ++rows) {
    for (unsigned sgs = 0; sgs <= 64; ++sgs) {
      auto plan = gdp_wave_plan(std::to_string(rows).c_str(), std::to_string(sgs).c_str());
      bool valid = (rows == 1 || rows == 2 || rows == 4) &&
                   std::has_single_bit(sgs) && sgs <= 32 && rows * sgs <= 64;
      assert(bool(plan) == valid);
      if (!plan) continue;
      assert(plan->threads() == 32 * sgs);
      unsigned writes[64] = {};
      for (unsigned y = 0; y < plan->groups(); ++y)
        for (unsigned sg = 0; sg < plan->sgs; ++sg)
          for (unsigned j = 0; j < plan->rows; ++j) {
            unsigned row = (y * plan->sgs + sg) * plan->rows + j;
            assert(row < 64);
            ++writes[row];
          }
      for (auto count : writes) assert(count == 1);
    }
  }
  for (auto invalid : {"", "-1", "2x", "3", "4294967295", "4294967297"}) {
    assert(!gdp_wave_plan(invalid, nullptr));
    assert(!gdp_wave_plan(nullptr, invalid));
  }
}
