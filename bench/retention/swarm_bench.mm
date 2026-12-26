// Shared-prefix retention benchmark. Keep the page layout compatible with native.mm.
#ifdef DANKATTN_RETENTION_BENCH
#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>
#include "../../engine/model.h"
#include "select_v2.h"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

extern "C" {
struct Store;
Store* open_store(uint8_t*, uint32_t, uint32_t, uint32_t, const char*);
bool append_block(Store*, const void*, size_t);
bool resolve(Store*, const uint32_t*, uint32_t, uint32_t*, uint64_t*);
void close_store(Store*);
}

namespace {
using namespace std;
using Clock = chrono::steady_clock;
using Digest = array<unsigned char, CC_SHA256_DIGEST_LENGTH>;
constexpr uint32_t page = 16, block = 128;
static_assert(endian::native == endian::little);

void check(bool ok, const string& message) {
  if (!ok) throw runtime_error(message);
}

double elapsed(Clock::time_point start) {
  return chrono::duration<double, milli>(Clock::now() - start).count();
}

uint32_t positive(string_view s) {
  int value;
  auto end = s.data() + s.size();
  auto r = from_chars(s.data(), end, value);
  check(r.ec == errc{} && r.ptr == end && value > 0, "invalid positive integer");
  return value;
}

struct Options {
  uint32_t budget = 0, steps = 64;
  vector<uint32_t> batches;
  string dir, vocab, output, policy;
  int mode;

  Options(int argc, char** argv) {
    for (int i = 5; i + 1 < argc; i += 2) {
      string key = argv[i], value = argv[i + 1];
      if (key == "--budget") budget = positive(value);
      else if (key == "--decode-steps") steps = positive(value);
      else if (key == "--pager-dir") dir = value;
      else if (key == "--vocab") vocab = value;
      else if (key == "--out") output = value;
      else if (key == "--policy") policy = value;
      else if (key == "--batches") {
        check(!value.empty() && value.back() != ',', "invalid batch list");
        istringstream list(value);
        for (string item; getline(list, item, ',');) {
          uint32_t b = positive(item);
          check(b <= qwen::NSLOT && b <= qwen::VMAX, "batch exceeds NSLOT or VMAX");
          batches.push_back(b);
        }
      } else throw runtime_error("unknown option " + key);
    }
    check(argc >= 5 && argc % 2 && budget && !batches.empty() && !dir.empty() &&
          !vocab.empty() && !output.empty() && (policy == "graph" || policy == "clean_graph"),
          "usage: <pack> retain-swarm prefix.bin questions.jsonl --budget B --batches 1,4,8,16 "
          "--policy graph|clean_graph --pager-dir DIR --vocab vocab.bin [--decode-steps 64] --out results.jsonl");
    mode = policy == "graph" ? RETAIN_MODE_GRAPH : RETAIN_MODE_CLEAN_GRAPH;
  }
};

vector<int32_t> read_prefix(const string& path) {
  ifstream f(path, ios::binary | ios::ate);
  streamoff bytes = f.tellg();
  check(bytes > 0 && bytes % 4 == 0 && bytes / 4 <= INT32_MAX, "invalid prefix file");
  vector<int32_t> ids(bytes / 4);
  f.seekg(0);
  check(bool(f.read(reinterpret_cast<char*>(ids.data()), bytes)), "short prefix");
  return ids;
}

vector<string> read_vocab(const string& path) {
  ifstream f(path, ios::binary);
  auto word = [&] {
    uint32_t u;
    check(bool(f.read(reinterpret_cast<char*>(&u), 4)), "short vocab file");
    return u;
  };
  auto n = word();
  check(n && n <= INT32_MAX, "invalid vocabulary size");
  vector<string> pieces(n);
  for (auto& piece : pieces) {
    piece.resize(word());
    check(bool(f.read(piece.data(), piece.size())), "short vocabulary piece");
  }
  check(f.peek() == EOF, "extra vocabulary data");
  return pieces;
}

struct Question {
  vector<int32_t> ids;
  NSString* expected;
};

vector<Question> read_questions(const string& path) {
  ifstream input(path);
  vector<Question> questions;
  for (string line; getline(input, line);) {
    if (line.find_first_not_of(" \t\r") == string::npos) continue;
    @autoreleasepool {
      NSData* data = [NSData dataWithBytes:line.data() length:line.size()];
      NSDictionary* obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:nullptr];
      check([obj isKindOfClass:[NSDictionary class]] && [obj[@"expected"] isKindOfClass:[NSString class]] &&
            [obj[@"q_ids"] isKindOfClass:[NSArray class]], "invalid question");
      Question q{{}, obj[@"expected"]};
      for (NSNumber* x in obj[@"q_ids"]) {
        check([x isKindOfClass:[NSNumber class]] && x.doubleValue == x.unsignedIntValue &&
              x.unsignedIntValue < INT32_MAX, "invalid query token");
        q.ids.push_back(x.unsignedIntValue);
      }
      check(!q.ids.empty() && q.ids.size() <= INT32_MAX, "invalid query length");
      questions.push_back(std::move(q));
    }
  }
  check(input.eof() && !questions.empty(), "cannot read questions");
  return questions;
}

// A page is a sequence of contiguous plane slices. Rebuild this list after
// replacement so neither buffer pointers nor KV8 scale offsets survive it.
struct Plane {
  uint8_t* base;
  size_t stride;
  uint32_t group;
};

struct Layout {
  vector<Plane> planes;
  size_t page_bytes = 0;

  explicit Layout(qwen::Model& m) {
    check(m.ratio && page % m.ratio == 0, "QSA groups must divide a page");
    auto add = [&](id<MTLBuffer> buf, size_t offset, size_t stride, uint32_t group = 1) {
      check(buf && offset + stride * (m.kv_cap / group) <= buf.length, "invalid KV plane");
      planes.push_back({static_cast<uint8_t*>(buf.contents) + offset, stride, group});
      page_bytes += stride * (page / group);
    };
    // Plain Model::step never populates the separate speculative MTP head.
    for (auto& l : m.L) if (l.attn) {
      for (id<MTLBuffer> kv : {l.Kc, l.Vc}) {
        // vperm(t) is within a head. Preserve the stored bytes verbatim.
        add(kv, 0, m.kv_data(1) * (m.kv8 ? 1 : 2));
        if (m.kv8) add(kv, m.kv_data(m.kv_cap), m.kv_bytes(1) - m.kv_data(1));
      }
      add(l.rawk, 0, m.ihd * 2);
      add(l.bk, 0, m.ihd * 4, m.ratio);
    }
    check(page_bytes && page_bytes <= UINT32_MAX && page_bytes % page == 0, "invalid page size");
  }

  // Copy even the unfinished rawk tail. Only complete groups have a valid bk.
  void transfer(uint8_t* packed, uint32_t row, uint32_t rows, bool restore) const {
    for (const auto& p : planes) {
      auto* live = p.base + (row / p.group) * p.stride;
      size_t n = (rows / p.group) * p.stride;
      if (restore) memcpy(live, packed, n);
      else memcpy(packed, live, n);
      packed += (page / p.group) * p.stride;
    }
  }
};

Digest digest(const uint8_t* data, size_t bytes) {
  Digest d;
  CC_SHA256(data, CC_LONG(bytes), d.data());
  return d;
}

using Pager = unique_ptr<Store, decltype(&close_store)>;

vector<Digest> save_prefix(qwen::Model& m, const string& dir, vector<uint8_t>& arena,
                           uint32_t slots, Pager& store) {
  Layout layout(m);
  uint32_t blocks = (m.pos + block - 1) / block;
  arena.resize(slots * layout.page_bytes);
  store.reset(open_store(arena.data(), slots, blocks, layout.page_bytes / page, dir.c_str()));
  check(bool(store), "cannot open pager");
  vector<Digest> hashes;
  vector<uint8_t> buf(layout.page_bytes * (block / page));
  for (uint32_t row = 0; row < m.pos; row += block) {
    if (row + block > m.pos) fill(buf.begin(), buf.end(), 0);
    for (uint32_t j = 0; j < block && row + j < m.pos; j += page) {
      auto* dst = buf.data() + (j / page) * layout.page_bytes;
      layout.transfer(dst, row + j, min(page, m.pos - row - j), false);
      hashes.push_back(digest(dst, layout.page_bytes));
    }
    check(append_block(store.get(), buf.data(), buf.size()), "pager block write failed");
  }
  return hashes;
}

uint32_t prefill_question(qwen::Model& m, const vector<int32_t>& ids) {
  uint32_t next = 0;
  for (size_t off = 0; off < ids.size(); off += qwen::MP) {
    @autoreleasepool {
      auto out = m.step({ids.begin() + off, ids.begin() + min(ids.size(), off + qwen::MP)});
      check(!out.empty(), "missing greedy token");
      next = out.back();
    }
  }
  return next;
}

// Match check_native.py's normalization, limited to the first six predictions.
bool correct(const vector<uint32_t>& tokens, const vector<string>& vocab, NSString* expected) {
  string answer;
  for (auto t : tokens) answer += vocab.at(t);
  for (auto stop : {"<|im_end|>", "<|endoftext|>"}) {
    auto end = answer.find(stop);
    if (end != string::npos) answer.resize(end);
  }
  NSString* decoded = [[NSString alloc] initWithBytes:answer.data() length:answer.size()
                                            encoding:NSUTF8StringEncoding];
  check(decoded != nil, "invalid UTF-8 in vocabulary");
  NSString* trimmed = [decoded stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
  return [trimmed.lowercaseString isEqualToString:expected];
}

void run(int argc, char** argv) {
  Options opt(argc, argv);
  const auto prefix = read_prefix(argv[3]);
  const uint32_t n = prefix.size(), pages = (n + page - 1) / page;
  check(opt.budget <= n && (opt.budget == n || opt.budget % page == 0),
        "budget must be a page multiple or the full prefix length");
  const uint32_t limit = (opt.budget + page - 1) / page;
  const uint32_t max_b = *max_element(opt.batches.begin(), opt.batches.end());
  const uint32_t slots = min(pages, max_b * limit);
  const auto questions = read_questions(argv[4]);
  const auto vocab = read_vocab(opt.vocab);
  vector<const char*> pieces;
  for (const auto& piece : vocab) pieces.push_back(piece.c_str());
  size_t longest = 0;
  for (const auto& q : questions) longest = max(longest, q.ids.size());
  auto capacity = [&](size_t rows) {
    size_t end = rows + longest + opt.steps;
    check(end <= UINT32_MAX - block, "context too large");
    return uint32_t((end + block - 1) / block * block);
  };
  const uint32_t logical = capacity(size_t(n) + 256);
  const uint32_t compact = capacity(size_t(opt.budget) + 128);
  auto start = Clock::now();
  unique_ptr<RetainIndex, decltype(&retain_index_destroy)> index(
      retain_index_create(prefix.data(), n, page, pieces.data(), pieces.size()), retain_index_destroy);
  double index_ms = elapsed(start);
  check(bool(index), "index creation failed");
  filesystem::create_directories(opt.dir);
  ofstream output(opt.output);
  output.exceptions(ios::failbit | ios::badbit);
  check(setenv("DANKATTN_LAZY_KV", "0", 1) == 0, "cannot disable lazy KV");
  qwen::Model m(argv[1], logical);
  check(m.kv_cap == logical && m.fused_layout, "swarm requires eager KV and a fused-layout pack");
  auto valid = [&](int32_t t) { return t >= 0 && uint32_t(t) < m.vocab && size_t(t) < vocab.size(); };
  check(all_of(prefix.begin(), prefix.end(), valid), "invalid prefix token");
  for (const auto& q : questions)
    check(all_of(q.ids.begin(), q.ids.end(), valid), "invalid question token");

  start = Clock::now();
  // Like Model::feed, materialize h_last_row for the recurrent checkpoint.
  // Ordinary step() only returns tokens and leaves h_last_row untouched.
  for (size_t off = 0; off < n; off += qwen::MP) {
    @autoreleasepool {
      m.forward({prefix.begin() + off, prefix.begin() + min(prefix.size(), off + qwen::MP)},
                0, nullptr, nullptr, nullptr, qwen::Model::Output::PrefillState);
    }
  }
  double prefill_ms = elapsed(start);
  check(m.pos == n, "incomplete prefix prefill");
  const size_t full_bytes = m.kv_allocated_bytes();
  const auto snapshot = m.snapshot();
  m.wait_state_copies();
  vector<uint8_t> arena;
  Pager store(nullptr, close_store);
  start = Clock::now();
  const auto hashes = save_prefix(m, opt.dir, arena, slots, store);
  double pack_ms = elapsed(start);
  check(m.replace_retained_kv(compact), "KV replacement failed");

  vector<unique_ptr<qwen::Model>> peers;
  vector<qwen::Model*> pool{&m};
  while (pool.size() < max_b) {
    // The shared constructor allocates fixed KV at its capacity. Raise only
    // the logical limit afterward. Scratch and weights come from slot zero.
    auto& peer = peers.emplace_back(make_unique<qwen::Model>(argv[1], compact, &m));
    peer->cap = logical;
    pool.push_back(peer.get());
  }
  vector<Layout> layouts;
  for (auto* lane : pool) {
    lane->temp = 0;
    layouts.emplace_back(*lane);
    check(lane->kv_cap == compact && layouts.back().page_bytes * slots == arena.size(),
          "incompatible compact lane");
  }
  const size_t page_bytes = layouts.front().page_bytes;
  printf("%s N=%u budget=%u steps=%u prefill=%.1f ms  lane_batch=%d\n",
         opt.policy.c_str(), n, opt.budget, opt.steps, prefill_ms, int(m.lane_batch));
  printf(" B   requested  union overlap   select resolve  gather   query  decode (ms)  tok/s   /lane  KV/full GiB  correct\n");
  for (uint32_t b : opt.batches) @autoreleasepool {
    vector<qwen::Model*> lanes(pool.begin(), pool.begin() + b);
    auto question = [&](size_t i) -> const Question& { return questions[i % questions.size()]; };
    vector<vector<uint32_t>> selected(b, vector<uint32_t>(limit));
    vector<uint32_t> kept(b);
    start = Clock::now();
    for (uint32_t i = 0; i < b; ++i) {
      const auto& ids = question(i).ids;
      RetainStats stats{};
      int k = retain_select_pages(index.get(), ids.data(), ids.size(), opt.budget, opt.mode,
                                  selected[i].data(), limit, &stats);
      check(k > 0 && uint32_t(k) <= limit && stats.pages_selected == uint32_t(k), "selection failed");
      selected[i].resize(k);
    }
    double select_all_ms = elapsed(start);
    vector<uint32_t> united;
    for (uint32_t i = 0; i < b; ++i) {
      const auto& p = selected[i];
      check(is_sorted(p.begin(), p.end()) && adjacent_find(p.begin(), p.end()) == p.end() &&
            p.back() < hashes.size(), "invalid selected pages");
      kept[i] = (p.size() - 1) * page + min(page, n - p.back() * page);
      check(kept[i] <= opt.budget && (n - kept[i]) % m.ratio == 0, "unaligned QSA tail");
      united.insert(united.end(), p.begin(), p.end());
    }
    const size_t requested = united.size();
    sort(united.begin(), united.end());
    united.erase(unique(united.begin(), united.end()), united.end());
    check(united.size() <= slots, "union exceeds arena");
    double overlap = 100.0 * (requested - united.size()) / requested;
    vector<uint32_t> locations(united.size());
    uint64_t stats[3]{};
    start = Clock::now();
    bool ok = resolve(store.get(), united.data(), united.size(), locations.data(), stats);
    double union_resolve_ms = elapsed(start);
    check(ok, "union resolve failed");
    vector<uint8_t*> restored(pages);
    for (size_t j = 0; j < united.size(); ++j) {
      check(locations[j] < slots, "invalid arena slot");
      auto* src = arena.data() + locations[j] * page_bytes;
      check(digest(src, page_bytes) == hashes[united[j]], "SHA-256 mismatch on page " + to_string(united[j]));
      restored[united[j]] = src;
    }

    start = Clock::now();
    for (uint32_t i = 0; i < b; ++i) {
      auto& lane = *lanes[i];
      for (uint32_t j = 0; j < selected[i].size(); ++j)
        layouts[i].transfer(restored[selected[i][j]], j * page, min(page, kept[i] - j * page), true);
      // rollback blits S, convh, plehist and h_last_row, restores parity
      // and pos, but only resizes history. Peers also need the PLE tokens.
      lane.rollback(snapshot);
      lane.history.assign(prefix.begin(), prefix.end());
      lane.pos = n;
      lane.retention = {true, n, kept[i]};
    }
    double gather_all_ms = elapsed(start);

    vector<vector<uint32_t>> inputs(b, vector<uint32_t>(1)), first(b);
    for (auto& ids : first) ids.reserve(6);
    start = Clock::now();
    for (uint32_t i = 0; i < b; ++i) {
      inputs[i][0] = prefill_question(*lanes[i], question(i).ids);
      first[i].push_back(inputs[i][0]);
    }
    double query_prefill_ms = elapsed(start);
    start = Clock::now();
    for (uint32_t step = 1; step < opt.steps; ++step) @autoreleasepool {
      auto next = m.forward_lanes(lanes, inputs, 0);
      for (uint32_t i = 0; i < b; ++i) {
        inputs[i][0] = next[i].back();
        if (step < 6) first[i].push_back(inputs[i][0]);
      }
    }
    double decode_ms = elapsed(start);
    double rate = opt.steps > 1 ? 1000.0 * b * (opt.steps - 1) / decode_ms : 0;
    size_t swarm_bytes = 0, projected = b * full_bytes;
    uint32_t hits = 0;
    NSMutableArray* results = [NSMutableArray arrayWithCapacity:b];
    for (uint32_t i = 0; i < b; ++i) {
      check(lanes[i]->kv_cap == compact && lanes[i]->pos == n + question(i).ids.size() + opt.steps - 1,
            "unexpected KV growth or lane position");
      swarm_bytes += lanes[i]->kv_allocated_bytes();
      bool match = correct(first[i], vocab, question(i).expected);
      hits += match;
      NSMutableArray* tokens = [NSMutableArray arrayWithCapacity:first[i].size()];
      for (auto t : first[i]) [tokens addObject:@(t)];
      [results addObject:@{@"question_index": @(i % questions.size()), @"kept_tokens": @(kept[i]),
                           @"first6_ids": tokens, @"expected": question(i).expected, @"correct": @(match)}];
    }
    NSDictionary* row = @{
      @"type": @"swarm", @"policy": [NSString stringWithUTF8String:opt.policy.c_str()],
      @"length": @(n), @"budget": @(opt.budget), @"B": @(b), @"decode_steps": @(opt.steps),
      @"lane_batch": @(m.lane_batch), @"kv8": @(m.kv8), @"qsa_ratio": @(m.ratio),
      @"logical_cap": @(logical), @"compact_cap": @(compact), @"index_ms": @(index_ms),
      @"prefill_ms": @(prefill_ms), @"pack_ms": @(pack_ms), @"select_all_ms": @(select_all_ms),
      @"total_pages_requested": @(requested), @"union_pages": @(united.size()), @"overlap_pct": @(overlap),
      @"page_bytes": @(page_bytes), @"arena_bytes": @(arena.size()), @"sha256_ok": @YES,
      @"hits": @(stats[0]), @"evictions": @(stats[1]), @"pread_bytes": @(stats[2]),
      @"union_resolve_ms": @(union_resolve_ms), @"gather_all_ms": @(gather_all_ms),
      @"query_prefill_ms": @(query_prefill_ms), @"decode_ms": @(decode_ms),
      @"agg_decode_tok_s": @(rate), @"per_lane_tok_s": @(rate / b),
      @"kv_full_1lane_bytes": @(full_bytes), @"swarm_kv_bytes": @(swarm_bytes),
      @"projected_full_kv_bytes": @(projected), @"correct": @(hits),
      @"first6_accuracy": @(double(hits) / b), @"lanes": results
    };
    NSData* json = [NSJSONSerialization dataWithJSONObject:row options:0 error:nullptr];
    check(json != nil, "cannot serialize swarm result");
    output.write(static_cast<const char*>(json.bytes), json.length) << endl;
    constexpr double gib = 1073741824.0;
    printf("%2u %11zu %6zu %6.1f%% %8.2f %7.2f %7.2f %7.2f %10.2f %7.1f %7.1f %5.2f/%5.2f  %u/%u\n",
           b, requested, united.size(), overlap, select_all_ms, union_resolve_ms, gather_all_ms,
           query_prefill_ms, decode_ms, rate, rate / b, swarm_bytes / gib, projected / gib, hits, b);
    fflush(stdout);
  }
}
}  // namespace

int run_swarm_bench(int argc, char** argv) {
  try {
    run(argc, argv);
    return 0;
  } catch (const std::exception& e) {
    fprintf(stderr, "retain-swarm: %s\n", e.what());
    return 2;
  }
}
#endif
