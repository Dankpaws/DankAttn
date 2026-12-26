#ifdef DANKATTN_RETENTION_BENCH
#import <Foundation/Foundation.h>
#include "../../engine/model.h"
#include "select_v2.h"
#include <algorithm>
#include <bit>
#include <chrono>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string_view>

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
  uint32_t budget = 0, gen = 128, queries = 4;
  string dir, vocab, output, policy;
  int mode = 0;
  Options(int argc, char** argv) {
    for (int i = 5; i + 1 < argc; i += 2) {
      string key = argv[i], value = argv[i+1];
      if (key == "--budget") budget = positive(value);
      else if (key == "--gen") gen = positive(value);
      else if (key == "--queries") queries = positive(value);
      else if (key == "--pager-dir") dir = value;
      else if (key == "--vocab") vocab = value;
      else if (key == "--out") output = value;
      else if (key == "--policy") policy = value;
      else throw runtime_error("unknown option " + key);
    }
    check(argc >= 5 && argc % 2 && budget && !dir.empty() && !vocab.empty() && !output.empty()
          && (policy == "graph" || policy == "clean_graph"),
          "usage: <pack> retain-spec prefix.bin questions.jsonl --budget B --policy graph|clean_graph "
          "--pager-dir DIR --vocab vocab.bin [--gen 128] [--queries 4] --out trials.jsonl");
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
  NSDictionary* fields;
  vector<int32_t> ids;
  vector<uint32_t> pages;
  uint32_t kept = 0;
};

vector<Question> read_questions(const string& path, size_t limit) {
  ifstream input(path);
  vector<Question> questions;
  for (string line; questions.size() < limit && getline(input, line);) {
    if (line.find_first_not_of(" \t\r") == string::npos) continue;
    @autoreleasepool {
      NSData* data = [NSData dataWithBytes:line.data() length:line.size()];
      NSDictionary* obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:nullptr];
      check([obj isKindOfClass:[NSDictionary class]] && obj[@"id"] && obj[@"kind"] &&
            obj[@"depth"] && [obj[@"expected"] isKindOfClass:[NSString class]], "invalid question metadata");
      Question q{obj, {}, {}};
      NSArray* ids = obj[@"q_ids"];
      check([ids isKindOfClass:[NSArray class]], "missing q_ids");
      for (NSNumber* x in ids) {
        check([x isKindOfClass:[NSNumber class]] && x.doubleValue == x.unsignedIntValue &&
              x.unsignedIntValue < INT32_MAX, "invalid question token");
        q.ids.push_back(x.unsignedIntValue);
      }
      check(!q.ids.empty() && q.ids.size() <= INT32_MAX, "invalid question length");
      questions.push_back(std::move(q));
    }
  }
  check((input.eof() || questions.size() == limit) && !questions.empty(), "cannot read questions");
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

  Layout(qwen::Model& m, bool dense) {
    check(m.ratio && page % m.ratio == 0, "QSA groups must divide a page");
    auto add = [&](id<MTLBuffer> buf, size_t offset, size_t stride, uint32_t group = 1) {
      check(buf && offset + stride * (m.kv_cap / group) <= buf.length, "invalid KV plane");
      planes.push_back({static_cast<uint8_t*>(buf.contents) + offset, stride, group});
      page_bytes += stride * (page / group);
    };
    // DFlash2 uses a separate ring in the prefix checkpoint.
    for (auto& l : m.L) if (l.attn) {
      for (id<MTLBuffer> kv : {l.Kc, l.Vc}) {
        // vperm(t) is within a head. Preserve the stored bytes verbatim.
        add(kv, 0, m.kv_data(1) * (m.kv8 ? 1 : 2));
        if (m.kv8) add(kv, m.kv_data(m.kv_cap), m.kv_bytes(1) - m.kv_data(1));
      }
      if (!dense) {
        add(l.rawk, 0, m.ihd * 2);
        add(l.bk, 0, m.ihd * 4, m.ratio);
      }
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

NSArray* numbers(const vector<uint32_t>& ids) {
  NSMutableArray* values = [NSMutableArray arrayWithCapacity:ids.size()];
  for (auto x : ids) [values addObject:@(x)];
  return values;
}

struct Paging {
  size_t page_bytes = 0;
  double write_ms = 0, resolve_ms = 0, gather_ms = 0;
  uint64_t hits = 0, pread_bytes = 0;
};

// Two independent cold stores, both populated from the same full prefill.
struct Pager {
  vector<uint8_t> arena;
  unique_ptr<Store, decltype(&close_store)> store{nullptr, close_store};
  Paging cost;
  uint32_t slots;

  Pager(qwen::Model& m, const Options& opt, bool dense) : slots((opt.budget + page - 1) / page) {
    Layout src(m, dense);
    cost.page_bytes = src.page_bytes;
    arena.resize(slots * src.page_bytes);
    store.reset(open_store(arena.data(), slots, (m.pos + block - 1) / block,
                           src.page_bytes / page, opt.dir.c_str()));
    check(bool(store), "cannot open pager");
    vector<uint8_t> buf(src.page_bytes * (block / page));
    for (uint32_t row = 0; row < m.pos; row += block) {
      if (row + block > m.pos) fill(buf.begin(), buf.end(), 0);
      for (uint32_t j = 0; j < block && row + j < m.pos; j += page)
        src.transfer(buf.data() + (j / page) * src.page_bytes, row + j, min(page, m.pos-row-j), false);
      auto start = Clock::now();
      bool ok = append_block(store.get(), buf.data(), buf.size());
      cost.write_ms += elapsed(start);
      check(ok, "pager block write failed");
    }
  }

  Paging gather(const Layout& dst, const vector<uint32_t>& pages, uint32_t kept) {
    check(dst.page_bytes == cost.page_bytes, "incompatible compact layout");
    Paging result = cost;
    vector<uint32_t> locations(pages.size());
    uint64_t stats[3]{};
    auto start = Clock::now();
    bool ok = resolve(store.get(), pages.data(), pages.size(), locations.data(), stats);
    result.resolve_ms = elapsed(start);
    check(ok, "pager resolve failed");
    result.hits = stats[0];
    result.pread_bytes = stats[2];
    start = Clock::now();
    for (uint32_t j = 0; j < pages.size(); ++j) {
      check(locations[j] < slots, "invalid pager slot");
      dst.transfer(arena.data() + locations[j] * dst.page_bytes, j * page, min(page, kept-j*page), true);
    }
    result.gather_ms = elapsed(start);
    return result;
  }
};

struct Trial {
  vector<uint32_t> ids;
  qwen::SpecStats stats;
  uint32_t prefix_len = 0;
  double query_ms = 0, decode_ms = 0;
};

Trial decode(qwen::Model& m, const Question& q, uint32_t gen, bool spec) {
  Trial t;
  t.ids.reserve(gen);
  const auto cap = m.kv_cap;
  t.prefix_len = m.pos;
  vector<uint32_t> suffix(q.ids.begin(), q.ids.end());
  vector<uint32_t> prompt;
  if (spec) {
    prompt = m.history;
    prompt.insert(prompt.end(), suffix.begin(), suffix.end());
  }
  // As in main.mm spec, token one comes from query prefill. Never stop on EOS.
  auto start = Clock::now(), first = start;
  if (spec) {
    // generate_spec resets the model. generate can reuse the restored DF2 ring.
    m.generate(prompt, gen, true, [&](uint32_t id) {
      if (t.ids.empty()) first = Clock::now();
      t.ids.push_back(id);
      return true;
    }, &t.stats);
  } else {
    t.ids.push_back(m.feed(suffix, false));
    first = Clock::now();
    while (t.ids.size() < gen) t.ids.push_back(m.step({t.ids.back()}).back());
  }
  t.decode_ms = gen > 1 ? elapsed(first) : 0;
  t.query_ms = chrono::duration<double, milli>(first - start).count();
  check(t.ids.size() == gen && (!spec || (t.stats.reused == t.prefix_len && (gen == 1 || t.stats.rounds))),
        "incomplete generation or prefix reuse failed");
  check(m.pos == t.prefix_len + q.ids.size() + gen - 1, "unexpected final position");
  check(m.kv_cap == cap, "KV grew during decode; check retention handling in speculative verify");
  return t;
}

bool correct(const Trial& t, const vector<string>& vocab, NSString* expected) {
  string answer;
  for (size_t i = 0; i < min<size_t>(6, t.ids.size()); ++i)
    answer += vocab.at(t.ids[i]);
  for (auto stop : {"<|im_end|>", "<|endoftext|>"}) {
    auto pos = answer.find(stop);
    if (pos != string::npos) answer.resize(pos);
  }
  auto begin = answer.find_first_not_of(" \r\t\n");
  if (begin == string::npos) return false;
  answer = answer.substr(begin, answer.find_last_not_of(" \r\t\n") - begin + 1);
  NSString* value = [NSString stringWithUTF8String:answer.c_str()];
  return value && [value caseInsensitiveCompare:expected] == NSOrderedSame;
}

bool report(ofstream& output, const Options& opt, const vector<string>& vocab, qwen::Model& m,
            size_t i, const Question& q, const char* arm, const Paging& io, const Trial& t,
            const char* baseline, const Trial& ref) {
  const auto& st = t.stats;
  // Keep the boolean for older receipt readers. Count only comparisons across arms.
  const bool distinct = strcmp(arm, baseline) != 0;
  const bool exact = t.ids == ref.ids;
  bool hit = correct(t, vocab, q.fields[@"expected"]);
  double rate = t.decode_ms ? 1000.0 * (t.ids.size() - 1) / t.decode_ms : 0;
  double mean = st.rounds ? double(st.accepted) / st.rounds : 0;
  size_t bytes = m.kv_allocated_bytes();
  double mib = bytes / 1048576.0;
  uint32_t n = t.prefix_len;
  const auto& r = m.retention;
  printf("%2zu %-23s %3d %3d %8.2f %9zu %8.2f %7.2f %7.2f %7.2f %4zu %9.2f %7.2f %4u %4u %5.2f %5s %3d\n",
         i, arm, int(m.kv8), int(r.dense_no_idx), mib, io.page_bytes, io.write_ms, io.resolve_ms,
         io.gather_ms, t.query_ms, t.ids.size(), t.decode_ms, rate, st.rounds, st.accepted, mean,
         !distinct ? "-" : exact ? "yes" : "NO", int(hit));
  NSMutableDictionary* row = [q.fields mutableCopy];
  [row addEntriesFromDictionary:@{
    @"arm": @(arm), @"policy": @(opt.policy.c_str()), @"length": @(n), @"budget": @(opt.budget),
    @"kept_tokens": @(r.active ? r.kept : n), @"pages": r.active ? numbers(q.pages) : @[],
    @"kv8": @(bool(m.kv8)), @"dense_no_idx": @(r.dense_no_idx), @"kv_cap": @(m.kv_cap),
    @"kv_bytes": @(bytes), @"kv_mib": @(mib), @"pager_page_bytes": @(io.page_bytes),
    @"write_ms": @(io.write_ms), @"resolve_ms": @(io.resolve_ms), @"gather_ms": @(io.gather_ms),
    @"hits": @(io.hits), @"pread_bytes": @(io.pread_bytes), @"query_ms": @(t.query_ms),
    @"gen_tokens": @(t.ids.size()), @"decode_tokens": @(t.ids.size() - 1), @"decode_ms": @(t.decode_ms), @"decode_tok_s": @(rate),
    @"spec_rounds": @(st.rounds), @"drafted": @(st.drafted), @"accepted_drafts": @(st.accepted), @"mean_accept_per_round": @(mean),
    @"generated_ids": numbers(t.ids), @"correct_first_6": @(hit),
    @"greedy_arm": @(baseline), @"independent_comparison": @(distinct), @"exact_match_vs_greedy": @(exact)
  }];
  NSData* json = [NSJSONSerialization dataWithJSONObject:row options:0 error:nullptr];
  check(json != nil, "cannot serialize trial");
  output.write(static_cast<const char*>(json.bytes), json.length) << endl;
  if (!exact)
    fprintf(stderr, "query %zu: %s differs from %s at token %zu\n", i, arm, baseline,
            size_t(mismatch(t.ids.begin(), t.ids.end(), ref.ids.begin(), ref.ids.end()).first - t.ids.begin()));
  return exact;
}

bool run(int argc, char** argv) {
  Options opt(argc, argv);
  auto prefix = read_prefix(argv[3]);
  const uint32_t n = prefix.size(), slots = (opt.budget + page - 1) / page;
  check(opt.budget <= n && (opt.budget == n || opt.budget % page == 0),
        "budget must be a page multiple or the full prefix length");
  auto questions = read_questions(argv[4], opt.queries);
  auto vocab = read_vocab(opt.vocab);
  vector<const char*> pieces;
  for (auto& s : vocab) pieces.push_back(s.c_str());
  size_t longest = 0;
  for (auto& q : questions) longest = max(longest, q.ids.size());
  auto capacity = [&](size_t rows) {
    size_t end = rows + longest + opt.gen + qwen::VMAX;
    check(end <= UINT32_MAX - block, "context too large");
    return uint32_t((end + block - 1) / block * block);
  };

  // Count drafter proposals only, excluding lookup and burst editing.
  check(setenv("DANKATTN_LAZY_KV", "0", 1) == 0 && setenv("DANKATTN_LK", "0", 1) == 0,
        "cannot configure benchmark");
  qwen::Model m(argv[1], capacity(n));
  check(m.has_df2, "DFlash2 overlay required (check pack and DANKATTN_DRAFTER)");
  m.temp = 0;
  m.tol_off = true;
  auto valid = [&](int32_t id) { return id >= 0 && uint32_t(id) < m.vocab && size_t(id) < vocab.size(); };
  check(all_of(prefix.begin(), prefix.end(), valid), "invalid prefix token");
  check(m.ratio && page % m.ratio == 0, "unsupported QSA ratio");
  unique_ptr<RetainIndex, decltype(&retain_index_destroy)> index(
      retain_index_create(prefix.data(), n, page, pieces.data(), pieces.size()), retain_index_destroy);
  check(bool(index), "index creation failed");
  for (auto& q : questions) {
    check(all_of(q.ids.begin(), q.ids.end(), valid), "invalid question token");
    q.pages.resize(slots);
    RetainStats stats{};
    int k = retain_select_pages(index.get(), q.ids.data(), q.ids.size(), opt.budget, opt.mode,
                                q.pages.data(), slots, &stats);
    check(k > 0 && uint32_t(k) <= slots && stats.pages_selected == uint32_t(k), "selection failed");
    q.pages.resize(k);
    check(is_sorted(q.pages.begin(), q.pages.end()) &&
          adjacent_find(q.pages.begin(), q.pages.end()) == q.pages.end() &&
          q.pages.back() < (n + page - 1) / page, "invalid selected pages");
    q.kept = (k - 1) * page + min(page, n - q.pages.back() * page);
    check(q.kept <= opt.budget && (n - q.kept) % m.ratio == 0, "unaligned retained prefix");
  }
  index.reset();
  filesystem::create_directories(opt.dir);
  ofstream output(opt.output);
  output.exceptions(ios::failbit | ios::badbit);

  // Keep the exact prefix checkpoint across query/decode checkpoint cuts.
  // snapshot()/rollback() alone would leave the drafter ring overwritten.
  m.ckpt_far = n;
  m.ckpt_keep = 1;
  @autoreleasepool { m.feed({prefix.begin(), prefix.end()}, true); }
  if (m.ckpts.empty() || m.ckpts.back().pos != n) m.save_ckpt();
  m.wait_state_copies();
  check(m.pos == n && m.ckpts.back().df2_blob, "missing DFlash2 prefix checkpoint");
  const auto scheduler = m.df2_sched;
  auto restore = [&] {
    check(m.restore_ckpt(n) && m.pos == n && m.df2_lane_ok(), "prefix restore failed");
    m.df2_sched = scheduler;
  };
  Pager indexed(m, opt, false), dense(m, opt, true);
  bool ok = true;
  puts(" q arm                     kv8 noI    KV_MiB    page_B write_ms resolve  gather   query  gen decode_ms   tok/s rnds  acc  mean exact ans");
  vector<Trial> retained(questions.size());
  for (size_t i = 0; i < questions.size(); ++i) {
    @autoreleasepool {
      auto& q = questions[i];
      restore();
      auto ref = decode(m, q, opt.gen, false);
      report(output, opt, vocab, m, i, q, "full_greedy", {}, ref, "full_greedy", ref);
      restore();
      auto spec = decode(m, q, opt.gen, true);
      ok &= report(output, opt, vocab, m, i, q, "full_dflash2", {}, spec, "full_greedy", ref);
    }
  }
  for (bool no_idx : {false, true}) {
    restore();
    m.retention = {true, n, questions.front().kept, no_idx};
    check(m.replace_retained_kv(capacity(opt.budget)), "KV replacement failed");
    if (no_idx) {
      auto no_index = [](const qwen::Layer& l) { return !l.attn || (!l.rawk && !l.bk); };
      check(all_of(m.L.begin(), m.L.end(), no_index) && no_index(m.mtp),
            "dense replacement still allocated QSA buffers");
    }
    Layout dst(m, no_idx);
    for (size_t i = 0; i < questions.size(); ++i) {
      @autoreleasepool {
        auto& q = questions[i];
        restore();
        m.retention.kept = q.kept;
        auto io = (no_idx ? dense : indexed).gather(dst, q.pages, q.kept);
        auto& ref = retained[i];
        if (!no_idx) {
          ref = decode(m, q, opt.gen, false);
          report(output, opt, vocab, m, i, q, "retained_greedy", io, ref, "retained_greedy", ref);
          continue;
        }
        auto greedy = decode(m, q, opt.gen, false);
        bool same = report(output, opt, vocab, m, i, q, "retained_dense_greedy", io, greedy,
                           "retained_greedy", ref);
        // Above the QSA budget, indexed attention can legitimately be sparse.
        if (q.kept + q.ids.size() + opt.gen <= m.budget) ok &= same;
        // Both dense arms share the measured gather. Decode writes only suffix rows.
        restore();
        auto spec = decode(m, q, opt.gen, true);
        ok &= report(output, opt, vocab, m, i, q, "retained_dense_dflash2", io, spec,
                     "retained_dense_greedy", greedy);
      }
    }
  }
  output.close();
  return ok;
}
}  // namespace

int run_spec_bench(int argc, char** argv) {
  try {
    return run(argc, argv) ? 0 : 1;
  } catch (const std::exception& e) {
    fprintf(stderr, "retain-spec: %s\n", e.what());
    return 2;
  }
}
#endif
