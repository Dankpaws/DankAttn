// Single-lane Qwen4 retention benchmark. Each policy owns an independent
// backing file and LRU. Only the currently running policy uses the CPU arena.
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
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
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

struct Policy {
  string name;
  int mode;
  unique_ptr<Store, decltype(&close_store)> store{nullptr, close_store};
  double write_ms = 0;
};

struct Options {
  uint32_t budget = 0, count = 6;
  string dir, vocab, output;
  vector<Policy> policies;

  Options(int argc, char** argv) {
    const map<string, int> modes{
      {"recent", RETAIN_MODE_RECENT}, {"rare", RETAIN_MODE_RARE},
      {"query", RETAIN_MODE_QUERY}, {"longest", RETAIN_MODE_LONGEST},
      {"idf", RETAIN_MODE_IDF}, {"symbol", RETAIN_MODE_SYMBOL},
      {"graph", RETAIN_MODE_GRAPH}, {"clean_graph", RETAIN_MODE_CLEAN_GRAPH}};
    for (int i = 5; i + 1 < argc; i += 2) {
      string key = argv[i], value = argv[i+1];
      if (key == "--budget") budget = positive(value);
      else if (key == "--new") count = positive(value);
      else if (key == "--pager-dir") dir = value;
      else if (key == "--vocab") vocab = value;
      else if (key == "--out") output = value;
      else if (key == "--policies") {
        istringstream list(value);
        for (string name; getline(list, name, ',');) {
          check(modes.contains(name), "unknown policy " + name);
          for (const auto& p : policies) check(p.name != name, "duplicate policy " + name);
          policies.push_back(Policy{name, modes.at(name)});
        }
      } else throw runtime_error("unknown option " + key);
    }
    check(argc >= 5 && argc % 2 && budget && !dir.empty() && !policies.empty() && !output.empty(),
          "usage: <pack> retain prefix.bin questions.jsonl --budget B --policies LIST "
          "--pager-dir DIR [--vocab vocab.bin] [--new 6] --out trials.jsonl");
    // The library's token-only fallback is IDF. Never label that as a symbol or graph trial.
    for (const auto& p : policies)
      check(!vocab.empty() || p.mode < RETAIN_MODE_SYMBOL, p.name + " requires --vocab vocab.bin");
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
  if (path.empty()) return {};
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
  vector<uint32_t> required;
};

vector<Question> read_questions(const string& path, uint32_t pages) {
  ifstream input(path);
  vector<Question> questions;
  for (string line; getline(input, line);) {
    if (line.find_first_not_of(" \t\r") == string::npos) continue;
    @autoreleasepool {
      NSData* data = [NSData dataWithBytes:line.data() length:line.size()];
      NSDictionary* obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
      check([obj isKindOfClass:[NSDictionary class]] && obj[@"id"] && obj[@"kind"] &&
            obj[@"depth"] && obj[@"expected"], "invalid question metadata");
      Question q{obj, {}, {}};
      auto numbers = [&](NSString* key, auto& dst, uint32_t limit) {
        NSArray* a = obj[key];
        check([a isKindOfClass:[NSArray class]], "missing question array");
        for (NSNumber* x in a) {
          check([x isKindOfClass:[NSNumber class]] && x.doubleValue == x.unsignedIntValue &&
                x.unsignedIntValue < limit, "invalid question token or page");
          dst.push_back(x.unsignedIntValue);
        }
      };
      numbers(@"q_ids", q.ids, INT32_MAX);
      numbers(@"required_pages", q.required, pages);
      check(!q.ids.empty(), "empty question");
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

vector<Digest> save_prefix(qwen::Model& m, Options& opt, vector<uint8_t>& arena,
                           uint32_t slots, double& pack_ms) {
  Layout layout(m);
  uint32_t blocks = (m.pos + block - 1) / block;
  arena.resize(slots * layout.page_bytes);
  for (auto& policy : opt.policies) {
    policy.store.reset(open_store(arena.data(), slots, blocks, layout.page_bytes / page, opt.dir.c_str()));
    check(bool(policy.store), "cannot open pager");
  }
  vector<Digest> hashes;
  vector<uint8_t> buf(layout.page_bytes * (block / page));
  for (uint32_t row = 0; row < m.pos; row += block) {
    auto start = Clock::now();
    if (row + block > m.pos) fill(buf.begin(), buf.end(), 0);
    for (uint32_t j = 0; j < block && row + j < m.pos; j += page) {
      auto* dst = buf.data() + (j / page) * layout.page_bytes;
      layout.transfer(dst, row + j, min(page, m.pos - row - j), false);
      hashes.push_back(digest(dst, layout.page_bytes));
    }
    pack_ms += elapsed(start);
    for (auto& policy : opt.policies) {
      start = Clock::now();
      check(append_block(policy.store.get(), buf.data(), buf.size()), "pager block write failed");
      policy.write_ms += elapsed(start);
    }
  }
  return hashes;
}

struct Answer {
  vector<uint32_t> tokens;
  vector<float> logits;
  double query_ms, decode_ms;
};

Answer answer(qwen::Model& m, const Question& q, uint32_t count) {
  Answer a;
  a.tokens.reserve(count);
  vector<uint32_t> ids(q.ids.begin(), q.ids.end());
  double gpu_ms = 0;
  auto start = Clock::now();
  size_t offset = 0;
  while (ids.size() - offset > qwen::MP) {
    m.step({ids.begin() + offset, ids.begin() + offset + qwen::MP}, &gpu_ms);
    offset += qwen::MP;
  }
  vector<float> logits;
  auto out = m.step({ids.begin() + offset, ids.end()}, &gpu_ms, &logits);
  a.query_ms = elapsed(start);
  check(!out.empty() && logits.size() == out.size() * m.vocab, "missing logits");
  // Small queries return one row per token, prefill may return only the last.
  a.logits.assign(logits.end() - m.vocab, logits.end());
  a.tokens.push_back(out.back());
  start = Clock::now();
  while (a.tokens.size() < count)
    a.tokens.push_back(m.step({a.tokens.back()}, &gpu_ms).back());
  a.decode_ms = elapsed(start);
  return a;
}

double log_partition(const vector<float>& logits) {
  double peak = *max_element(logits.begin(), logits.end()), sum = 0;
  for (double x : logits) {
    if (!isfinite(x)) throw runtime_error("non-finite logits");
    sum += exp(x - peak);
  }
  check(isfinite(sum) && sum > 0, "non-finite logits");
  return peak + log(sum);
}

NSArray* numbers(const vector<uint32_t>& ids) {
  NSMutableArray* values = [NSMutableArray arrayWithCapacity:ids.size()];
  for (auto x : ids) [values addObject:@(x)];
  return values;
}

void run(int argc, char** argv) {
  vector<uint8_t> arena;  // Must outlive every store, including on exceptions.
  Options opt(argc, argv);
  auto prefix = read_prefix(argv[3]);
  uint32_t n = prefix.size(), slots = (opt.budget + page - 1) / page;
  check(opt.budget <= n && (opt.budget == n || opt.budget % page == 0),
        "budget must be a page multiple or the full prefix length");
  auto questions = read_questions(argv[4], (n + page - 1) / page);
  auto vocab = read_vocab(opt.vocab);
  vector<const char*> pieces;
  for (auto& piece : vocab) pieces.push_back(piece.c_str());
  size_t longest = 0;
  for (const auto& q : questions) longest = max(longest, q.ids.size());
  auto capacity = [&](size_t rows) {
    size_t end = rows + longest + opt.count;
    check(end <= UINT32_MAX - block, "context too large");
    return uint32_t((end + block - 1) / block * block);
  };
  filesystem::create_directories(opt.dir);
  ofstream output(opt.output);
  output.exceptions(ios::failbit | ios::badbit);
  check(setenv("DANKATTN_LAZY_KV", "0", 1) == 0, "cannot disable lazy KV");
  qwen::Model m(argv[1], capacity(size_t(n) + 256));
  auto valid = [&](int32_t token) {
    return token >= 0 && uint32_t(token) < m.vocab && (pieces.empty() || size_t(token) < pieces.size());
  };
  check(all_of(prefix.begin(), prefix.end(), valid), "prefix token out of range");
  for (const auto& q : questions)
    check(all_of(q.ids.begin(), q.ids.end(), valid), "query token out of range");

  auto start = Clock::now();
  for (size_t off = 0; off < n; off += qwen::MP) {
    @autoreleasepool {
      m.step({prefix.begin() + off, prefix.begin() + min(prefix.size(), off + qwen::MP)});
    }
  }
  double prefill_ms = elapsed(start);
  auto snapshot = m.snapshot();
  m.wait_state_copies();
  size_t full_bytes = m.kv_allocated_bytes();
  uint32_t full_cap = m.kv_cap;
  double pack_ms = 0;
  auto hashes = save_prefix(m, opt, arena, slots, pack_ms);

  vector<Answer> refs;
  for (auto& q : questions) {
    @autoreleasepool {
      m.rollback(snapshot);
      m.pos = n;
      refs.push_back(answer(m, q, opt.count));
    }
  }
  m.rollback(snapshot);
  check(m.replace_retained_kv(capacity(size_t(opt.budget) + 64)), "KV replacement failed");
  size_t compact_bytes = m.kv_allocated_bytes();
  Layout compact(m);
  check(arena.size() == slots * compact.page_bytes, "incompatible compact layout");

  for (auto& policy : opt.policies) {
    start = Clock::now();
    unique_ptr<RetainIndex, decltype(&retain_index_destroy)> index(
        retain_index_create(prefix.data(), n, page, pieces.empty() ? nullptr : pieces.data(), pieces.size()),
        retain_index_destroy);
    double index_ms = elapsed(start);
    check(bool(index), "index creation failed");
    for (size_t i = 0; i < questions.size(); ++i) {
      @autoreleasepool {
        auto& q = questions[i];
        const auto& ref = refs[i];
        m.rollback(snapshot);
        m.pos = n;
        vector<uint32_t> pages(slots), locations(slots);
        RetainStats sel{};
        int k = retain_select_pages(index.get(), q.ids.data(), q.ids.size(), opt.budget,
                                    policy.mode, pages.data(), slots, &sel);
        check(k > 0 && uint32_t(k) <= slots && sel.pages_selected == uint32_t(k), "selection failed");
        pages.resize(k);
        check(is_sorted(pages.begin(), pages.end()) && adjacent_find(pages.begin(), pages.end()) == pages.end()
              && pages.back() < hashes.size(), "invalid selected pages");
        uint32_t kept = (k - 1) * page + min(page, n - pages.back() * page);
        check(kept <= opt.budget && (n - kept) % m.ratio == 0, "unaligned QSA tail");
        m.retention = {true, n, kept};

        uint64_t stats[3]{};
        start = Clock::now();
        bool ok = resolve(policy.store.get(), pages.data(), k, locations.data(), stats);
        double resolve_ms = elapsed(start);
        check(ok && (i || !stats[0]), "pager resolve failed or unexpected cold hits");
        auto packed = [&](size_t j) { return arena.data() + locations[j] * compact.page_bytes; };
        for (int j = 0; j < k; ++j) {
          check(locations[j] < slots && digest(packed(j), compact.page_bytes) == hashes[pages[j]],
                "SHA-256 mismatch on page " + to_string(pages[j]));
        }
        start = Clock::now();
        for (uint32_t j = 0; j < pages.size(); ++j)
          compact.transfer(packed(j), j * page, min(page, kept - j * page), true);
        double gather_ms = elapsed(start);
        Answer cand = answer(m, q, opt.count);

        double z = log_partition(ref.logits), w = log_partition(cand.logits);
        double kl = 0, max_diff = 0;
        for (size_t t = 0; t < m.vocab; ++t) {
          double a = ref.logits[t], b = cand.logits[t];
          kl += exp(a - z) * ((a - z) - (b - w));
          max_diff = max(max_diff, abs(a - b));
        }
        bool identical = !memcmp(ref.logits.data(), cand.logits.data(), m.vocab * sizeof(float));
        check(opt.budget != n || (kept == n && identical && kl == 0 && ref.tokens == cand.tokens),
              "full-budget identity failed for " + policy.name + " question " + to_string(i));
        uint32_t covered = 0;
        for (auto p : q.required) covered += binary_search(pages.begin(), pages.end(), p);
        double restore_ms = sel.select_ms + resolve_ms + gather_ms;
        NSMutableDictionary* row = [q.fields mutableCopy];
        [row addEntriesFromDictionary:@{
          @"type": @"trial", @"policy": [NSString stringWithUTF8String:policy.name.c_str()],
          @"length": @(n), @"budget": @(opt.budget), @"kept_tokens": @(kept),
          @"pages": numbers(pages), @"pages_selected": @(sel.pages_selected),
          @"mandatory_pages": @(sel.mandatory_pages), @"hops_used": @(sel.hops_used),
          @"symbols_resolved": @(sel.symbols_resolved), @"decoys_penalized": @(sel.decoys_penalized),
          @"required_covered": @(covered), @"retained_required": @(covered == q.required.size()),
          @"sha256_ok": @YES, @"page_tokens": @(page), @"vocab_size": @(pieces.size()),
          @"kv8": @(m.kv8), @"qsa_ratio": @(m.ratio), @"page_bytes": @(compact.page_bytes),
          @"kv_full_bytes": @(full_bytes), @"kv_compact_bytes": @(compact_bytes),
          @"kv_full_cap": @(full_cap), @"kv_compact_cap": @(m.kv_cap), @"arena_bytes": @(arena.size()),
          @"hits": @(stats[0]), @"evictions": @(stats[1]), @"pread_bytes": @(stats[2]),
          @"prefill_ms": @(prefill_ms), @"pack_ms": @(pack_ms), @"write_ms": @(policy.write_ms),
          @"index_ms": @(index_ms), @"select_ms": @(sel.select_ms), @"resolve_ms": @(resolve_ms),
          @"gather_ms": @(gather_ms), @"restore_ms": @(restore_ms),
          @"full_query_ms": @(ref.query_ms), @"full_decode_ms": @(ref.decode_ms),
          @"query_ms": @(cand.query_ms), @"decode_ms": @(cand.decode_ms),
          @"total_ms": @(restore_ms + cand.query_ms + cand.decode_ms),
          @"full_top1": @(ref.tokens.front()), @"top1": @(cand.tokens.front()),
          @"full_ids": numbers(ref.tokens), @"generated_ids": numbers(cand.tokens),
          @"kl": @(kl), @"max_abs_logit_diff": @(max_diff), @"logits_identical": @(identical)
        }];
        NSData* json = [NSJSONSerialization dataWithJSONObject:row options:0 error:nil];
        check(json != nil, "cannot serialize trial");
        output.write(static_cast<const char*>(json.bytes), json.length) << '\n';
      }
    }
    policy.store.reset();
    output.flush();
  }
}
}  // namespace

int run_retention_bench(int argc, char** argv) {
  try {
    run(argc, argv);
    return 0;
  } catch (const std::exception& e) {
    fprintf(stderr, "retain: %s\n", e.what());
    return 2;
  }
}
#endif
