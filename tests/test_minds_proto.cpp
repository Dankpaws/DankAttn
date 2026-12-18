// g++ -O2 -std=c++17 -Wall -Wextra -Werror -Iengine tests/test_minds_proto.cpp -o /tmp/test_minds_proto && /tmp/test_minds_proto
// For UBSan add -fsanitize=undefined -fno-sanitize-recover=undefined.
#include "core/proto.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace dankattn::proto;
using Words = std::vector<uint32_t>;

static_assert(FLAG_THOUSAND_MINDS == 0x4000u && MAGIC_OPBM == 0x4D42504Fu);
static_assert(RESP_TREE_FRONTIER == 0xFFFFFFF6u && RESP_TREE_LEAF == 0xFFFFFFF5u &&
              RESP_TREE_STATS == 0xFFFFFFF4u);

// Build reference packets independently of the engine's writers and struct padding.
static uint32_t f32(float x) {
  uint32_t bits;
  std::memcpy(&bits, &x, sizeof bits);
  return bits;
}

static std::vector<uint8_t> bytes(const Words& words) {
  std::vector<uint8_t> out;
  for (uint32_t w : words)
    for (int shift = 0; shift < 32; shift += 8) out.push_back(uint8_t(w >> shift));
  return out;
}

static FILE* input(const Words& words, size_t truncate_bytes = 0) {
  FILE* f = std::tmpfile();
  assert(f);
  auto buf = bytes(words);
  assert(truncate_bytes <= buf.size());
  const size_t size = buf.size() - truncate_bytes;
  assert(std::fwrite(buf.data(), 1, size, f) == size);
  std::rewind(f);
  return f;
}

constexpr uint32_t legacy_flags = 2u | 4u | 16u | 32u | 128u | 256u | 512u;

static Words opus(uint32_t extra_flags) {
  return {0x5355504Fu, 42, 2, 11, 12, 64, legacy_flags | extra_flags, 2, 13, 14,
          f32(0.5f), f32(0.75f), 32, 0x76543210u, 0xfedcba98u,
          100, 4, 1,  // group
          10, 27, 2, 28, 29,  // thinking budget
          f32(0.125f), 0, 5,  // min_p, image count, top_logprobs
          f32(-0.5f), f32(0.25f), f32(1.25f), 1, 31, f32(-2.0f),
          3, 41, UINT32_MAX, 42};  // prediction
}

static void check_opus(const Request& q, uint32_t extra_flags) {
  assert(q.rid == 42 && q.ids == Words({11, 12}) && q.max_new == 64);
  assert(q.flags == (legacy_flags | extra_flags) && q.stops == Words({13, 14}));
  assert(q.temp == 0.5f && q.top_p == 0.75f && q.top_k == 32 && q.seed == 0xfedcba9876543210ull);
  assert(q.grp0 == 100 && q.grp1 == 4 && q.grp2 == 1);
  assert(q.budget == 10 && q.think_end == 27 && q.force == Words({28, 29}));
  assert(q.min_p == 0.125f && q.imgs.empty() && q.top_logprobs == 5);
  assert(q.freq_pen == -0.5f && q.pres_pen == 0.25f && q.rep_pen == 1.25f);
  assert(q.logit_bias.size() == 1 && q.logit_bias[0] == std::make_pair(31u, -2.0f));
  assert(q.prediction == Words({41, UINT32_MAX, 42}));
}

static void test_opus() {
  Words stream = opus(0);
  const Words tree = opus(0x4000u);
  stream.insert(stream.end(), tree.begin(), tree.end());
  stream.insert(stream.end(), {48, 2, 1, 73, 16, 7, 2, f32(0.875f), 2,
                               0x12345678, 0x89abcdef, 99, 0});
  stream.insert(stream.end(), tree.begin(), tree.end());
  stream.insert(stream.end(), {48, 1, 3, 91, 8, 4, 3,  // v1 with three seeds, including a duplicate
                               0x12345678, 0x89abcdef, 0, 0, 0x12345678, 0x89abcdef,
                               0x5843504Fu, 42});  // following OPCX must remain intact
  FILE* f = input(stream);
  Request legacy, q;
  uint32_t rid = 0;
  assert(read_packet(legacy, rid, {}, f) == PacketKind::Request);
  check_opus(legacy, 0);
  assert(legacy.minds.seeds.empty());
  assert(read_packet(q, rid, {}, f) == PacketKind::Request);
  check_opus(q, FLAG_THOUSAND_MINDS);
  const auto& m = q.minds;
  assert(m.version == 2 && m.options == 1 && m.pool_slots == 73 && m.batch_width == 16 && m.prune_beam == 7);
  assert(m.prune_mode == 2 && m.confidence_threshold == 0.875f);
  assert(m.seeds == std::vector<uint64_t>({0x89abcdef12345678ull, 99}));
  // A v1 packet must clear both v2 fields when the reader reuses the request.
  assert(read_packet(q, rid, {}, f) == PacketKind::Request);
  check_opus(q, FLAG_THOUSAND_MINDS);
  assert(m.version == 1 && m.options == 3 && m.pool_slots == 91 && m.batch_width == 8 && m.prune_beam == 4);
  assert(m.prune_mode == 0 && m.confidence_threshold == 0.0f);
  assert(m.seeds == std::vector<uint64_t>({0x89abcdef12345678ull, 0, 0x89abcdef12345678ull}));
  assert(read_packet(q, rid, {}, f) == PacketKind::Cancel && rid == 42);
  assert(read_packet(q, rid, {}, f) == PacketKind::Eof);
  std::fclose(f);

  // Both seed-count boundaries, with no legacy optional fields.
  auto check_boundary = [&](uint32_t version, uint32_t n, uint32_t mode, float threshold) {
    Words packet{0x5355504Fu, 7, 1, 11, 32, 0x4000u, 0, f32(0), f32(1), 0, 0, 0,
                 (version == 1 ? 24u : 32u) + 8 * n, version, 0, 0, 0, 0};
    if (version == 2) packet.insert(packet.end(), {mode, f32(threshold)});
    packet.push_back(n);
    packet.resize(packet.size() + 2 * n, UINT32_MAX);
    packet.insert(packet.end(), {0x5355504Fu, 8, 1, 12, 10, 0, 0, f32(0), f32(1), 0, 77, 0});
    FILE* in = input(packet);
    Request edge;
    assert(read_packet(edge, rid, {}, in) == PacketKind::Request);
    assert(edge.minds.version == version && edge.minds.prune_mode == mode);
    assert(edge.minds.confidence_threshold == threshold);
    assert(edge.minds.seeds == std::vector<uint64_t>(n, UINT64_MAX));
    assert(read_packet(edge, rid, {}, in) == PacketKind::Request);
    assert(edge.rid == 8 && edge.flags == 0 && edge.seed == 77 && edge.minds.seeds.empty());
    std::fclose(in);
  };
  check_boundary(1, 1, 0, 0.0f);
  check_boundary(1, 4096, 0, 0.0f);
  check_boundary(2, 1, 0, 0.0f);
  check_boundary(2, 4096, 1, 1.25f);  // any finite nonnegative threshold is valid
}

static void test_opbm() {
  const Words control = {0x4D42504Fu, 42, 76, 9, 3,
                         17, 0, 0, 0,
                         18, 1, 2, 70, 71, 3, 80, 81, 82,
                         19, 2, 0, 0};
  Words stream = control;
  stream.insert(stream.end(), control.begin(), control.end());
  stream.insert(stream.end(), {0x5843504Fu, 99});
  FILE* f = input(stream);
  Request q;
  uint32_t rid = 0;
  OpbmControl c;
  assert(read_packet(q, rid, {}, f, nullptr, nullptr, &c) == PacketKind::Opbm);
  assert(rid == 42 && c.rid == 42 && c.seq == 9 && c.nodes.size() == 3);
  assert(c.nodes[0].node_id == 17 && c.nodes[0].mode == 0 && c.nodes[0].allowed_ids.empty());
  assert(c.nodes[1].node_id == 18 && c.nodes[1].mode == 1 && c.nodes[1].forced_ids == Words({70, 71}));
  assert(c.nodes[1].allowed_ids == Words({80, 81, 82}));
  assert(c.nodes[2].node_id == 19 && c.nodes[2].mode == 2 && c.nodes[2].forced_ids.empty());

  // The serving reader delivers OPBM through the hook and returns the next legacy packet.
  static int calls = 0;
  ReadOpts opts;
  opts.on_opbm = [](OpbmControl&& msg) {
    assert(msg.rid == 42 && msg.seq == 9 && msg.nodes.size() == 3);
    ++calls;
  };
  assert(read_packet(q, rid, opts, f) == PacketKind::Cancel && rid == 99 && calls == 1);
  std::fclose(f);
}

static void test_legacy_controls() {
  // A grammar reply handled by the reader must leave all linear controls in order.
  FILE* f = input({0x4B4D504Fu, 10, 2, 11, 12,                 // OPMK
                   0x4D42504Fu, 20, 24, 1, 1, 5, 0, 0, 0,    // OPBM
                   0x4646504Fu, 10, 1, 13,                     // OPFF
                   0x4D53504Fu, 10, 2, 0, 2, 14, 15,           // OPSM
                   0x5843504Fu, 10});                          // OPCX
  Request q;
  uint32_t rid = 0;
  Words ids;
  std::vector<Words> masks;
  ReadOpts opts;
  opts.on_opbm = [](OpbmControl&& msg) { assert(msg.rid == 20 && msg.seq == 1); };
  auto next = [&]() { return read_packet(q, rid, opts, f, &ids, &masks); };
  assert(next() == PacketKind::Mask && rid == 10 && ids == Words({11, 12}));
  assert(next() == PacketKind::FastForward && rid == 10 && ids == Words({13}));
  assert(next() == PacketKind::SpecMasks && rid == 10 && masks == std::vector<Words>({{}, {14, 15}}));
  assert(next() == PacketKind::Cancel && rid == 10);
  assert(next() == PacketKind::Eof);
  std::fclose(f);
}

static void test_dense_masks() {
  const Words expected{0, 7, 8, 31, 32, 63, 64};
  FILE* f = input({0x424D504Fu, 7, 3, 0x80000181u, 0x80000001u, 1,
                   MAGIC_MASK, 8, 7, 0, 7, 8, 31, 32, 63, 64,
                   MAGIC_MASK, 9, 0, MAGIC_FF, 10, 1, 32});
  Request q;
  uint32_t rid = 0;
  Words ids, words;
  auto next = [&] { return read_packet(q, rid, {}, f, &ids, nullptr, nullptr, &words); };
  assert(next() == PacketKind::Mask && rid == 7 && ids == expected);
  PackedMask packed{&ids, words};
  Words dst(4, UINT32_MAX), sparse(4);
  // The first draft checks operate on the expanded ID vector.
  for (uint32_t t = 0; t < 96; ++t)
    assert((std::find(ids.begin(), ids.end(), t) != ids.end()) == bool(words[t / 32] & (1u << (t % 32))));
  assert(!packed.upload(&expected, dst.data(), dst.size()));  // unrelated speculative row
  assert(packed.upload(&ids, dst.data(), dst.size()));
  assert(next() == PacketKind::Mask && rid == 8 && words.empty() && ids == expected);
  for (auto t : ids) sparse[t / 32] |= 1u << (t % 32);
  assert(dst == sparse);
  assert(next() == PacketKind::Mask && rid == 9 && ids.empty() && words.empty());
  assert(next() == PacketKind::FastForward && rid == 10 && ids == Words{32});
  assert(next() == PacketKind::Eof);
  std::fclose(f);

  Words full(8192, UINT32_MAX);
  full.insert(full.begin(), {MAGIC_MASK_BITS, 11, 8192});
  f = input(full);
  assert(next() == PacketKind::Mask && rid == 11 && words.size() == 8192);
  assert(ids.size() == 262144 && ids.front() == 0 && ids.back() == 262143);
  std::fclose(f);
}

static void test_invalid_packets() {
  auto reject = [](const Words& packet, size_t truncate_bytes = 0) {
    FILE* f = input(packet, truncate_bytes);
    Request q;
    OpbmControl c;
    uint32_t rid = 0;
    assert(read_packet(q, rid, {}, f, nullptr, nullptr, &c) == PacketKind::Eof);
    std::fclose(f);
  };
  reject({MAGIC_MASK_BITS, 1, 0});
  reject({MAGIC_MASK_BITS, 1, 1, 0});
  reject({MAGIC_MASK_BITS, 1, MAX_MASK_IDS / 32u + 1});
  reject({MAGIC_MASK_BITS, 1, 2, 1, 2}, 1);
  auto reject_ext = [&](const Words& ext) {
    Words packet = opus(0x4000u);
    packet.insert(packet.end(), ext.begin(), ext.end());
    reject(packet);
  };
  reject_ext({40, 3, 0, 0, 0, 0, 1, f32(0.5f), 1, 0, 0});  // unknown version
  reject_ext({24, 1, 0, 0, 0, 0, 0});        // no seeds
  reject_ext({32, 1, 0, 0, 0, 0, 2, 0, 0, 1, 1});  // count crosses the declared boundary
  reject_ext({28, 1, 0, 0, 0, 0, 1, 0, 0});  // length excludes half of seed
  reject_ext({32, 1, 0, 0, 0, 0, 1, 0});     // truncated seed
  Words excess = {24 + 8 * 4097, 1, 0, 0, 0, 0, 4097};
  excess.resize(7 + 2 * 4097);
  reject_ext(excess);

  reject_ext({40, 2, 0, 0, 0, 0, 3, f32(0.5f), 1, 0, 0});  // invalid prune mode
  for (float threshold : {-0.25f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()})
    reject_ext({40, 2, 0, 0, 0, 0, 1, f32(threshold), 1, 0, 0});
  reject_ext({32, 2, 0, 0, 0, 0, 1, 0, 0});  // no seeds
  reject_ext({36, 2, 0, 0, 0, 0, 1, 0, 1, 0, 0});  // partial seed in declared length
  reject_ext({40, 2, 0, 0, 0, 0, 1, 0, 2, 0, 0, 1, 1});  // count exceeds payload
  reject_ext({48, 2, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1});  // trailing bytes
  Words excess_v2 = {32 + 8 * 4097, 2, 0, 0, 0, 0, 1, 0, 4097};
  excess_v2.resize(9 + 2 * 4097);
  reject_ext(excess_v2);

  // Truncate a valid v2 extension at every byte, including within the length word.
  Words packet = opus(0x4000u);
  const Words ext = {40, 2, 0, 0, 0, 0, 1, f32(0.5f), 1, 11, 12};
  packet.insert(packet.end(), ext.begin(), ext.end());
  for (size_t cut = 1; cut <= 4 * ext.size(); ++cut) reject(packet, cut);

  reject({MAGIC_OPBM, 42, 9, 9, 0});  // partial word
  reject({MAGIC_OPBM, 42, 0xFFFFFFFCu, 9, 0});
  reject({MAGIC_OPBM, 42, 24, 9, UINT32_MAX, 17, 0, 0, 0});
  reject({MAGIC_OPBM, 42, 24, 9, 1, 17, 3, 0, 0});      // unknown mode
  reject({MAGIC_OPBM, 42, 24, 9, 1, 17, 1, UINT32_MAX, 0});
  reject({MAGIC_OPBM, 42, 24, 9, 1, 17, 1, 0, 1, 91});  // allowed id outside payload
  reject({MAGIC_OPBM, 42, 28, 9, 1, 17, 1, 0, 1});      // truncated allowed array
  reject({MAGIC_OPBM, 42, 28, 9, 1, 17, 1, 0, 0, 91});  // trailing word inside payload
}

static void test_responses() {
  // Use the core's field widths while keeping this test independent of Metal.
  struct Query { uint32_t node_id, parent_id, depth, incoming_token; };
  struct Leaf { uint32_t leaf_id; uint8_t finish_reason; Words tokens, seed_indices; };
  struct Stats {
    uint32_t num_seeds;
    uint64_t independent_evals, shared_evals, replay_evals;
    uint32_t max_active_branches, distinct_leaves, state_copies, pool_slots_used;
    double prefill_ms, decode_ms, sample_ms, copy_ms, wall_ms;
  };
  FILE* f = std::tmpfile();
  assert(f);
  const std::vector<Query> queries = {{17, 12, 4, 3}, {18, 13, 5, 9}};
  assert(write_tree_frontier(42, 9, queries, f));
  assert(write_tree_leaf(42, Leaf{20, 1, {91, 92, 93}, {0, 2}}, f, -3.75f));
  assert(write_tree_leaf(42, Leaf{21, 2, {}, {1}}, f));
  const Stats stats{3, 0x600000011ull, 0x400000022ull, 0x100000033ull, 7, 2, 15, 8,
                    1.25, 2.5, 0.75, 0.125, 5.125};
  assert(write_tree_stats(42, stats, f, 1.5f, 0.625f, 9, 1));
  const auto expected = bytes({
      42, 0xFFFFFFF6u, 40, 9, 2, 17, 12, 4, 3, 18, 13, 5, 9,
      42, 0xFFFFFFF5u, 40, 20, 1, 3, 91, 92, 93, 2, 0, 2, f32(-3.75f),
      42, 0xFFFFFFF5u, 24, 21, 2, 0, 1, 1, f32(0.0f),
      42, 0xFFFFFFF4u, 84, 2, 3, 0x11, 6, 0x22, 4, 0x33, 1, 7, 2, 15, 8,
      f32(1.25f), f32(2.5f), f32(0.75f), f32(0.125f), f32(5.125f),
      f32(1.5f), f32(0.625f), 9, 1});
  std::rewind(f);
  for (uint8_t b : expected) assert(std::fgetc(f) == b);
  assert(std::fgetc(f) == EOF);
  std::fclose(f);
}

int main() {
  test_opus();
  test_opbm();
  test_legacy_controls();
  test_dense_masks();
  test_invalid_packets();
  test_responses();
  std::puts("Thousand Minds protocol tests passed");
}
