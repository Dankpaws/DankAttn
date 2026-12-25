// Cold selective prefill over chronological token spans, with a shared full baseline.
#ifdef DANKATTN_RETENTION_BENCH
#import <Foundation/Foundation.h>
#include "../../engine/model.h"
#include "select_v2.h"
#include <algorithm>
#include <bit>
#include <chrono>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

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

struct Policy {
  string name;
  int mode;
};

struct Options {
  uint32_t budget = 0, count = 6;
  string vocab, output;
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
    check(argc >= 5 && argc % 2 && budget && !vocab.empty() && !policies.empty() && !output.empty(),
          "usage: <pack> retain-qf prefix.bin questions.jsonl --budget B --policies LIST "
          "--vocab vocab.bin [--new 6] --out trials.jsonl");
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
      check([obj isKindOfClass:[NSDictionary class]] && obj[@"id"] && [obj[@"kind"] isKindOfClass:[NSString class]] &&
            obj[@"depth"] && [obj[@"expected"] isKindOfClass:[NSString class]], "invalid question metadata");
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
      check(!q.ids.empty() && q.ids.size() <= INT32_MAX, "invalid question length");
      questions.push_back(std::move(q));
    }
  }
  check(input.eof() && !questions.empty(), "cannot read questions");
  return questions;
}

struct Answer {
  vector<uint32_t> tokens;
  vector<float> logits;
  double query_ms, decode_ms;
  bool correct = false;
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
  a.decode_ms = count > 1 ? elapsed(start) : 0;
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

// studio_gen.py stores decoded UTF-8 pieces, including chat delimiters.
bool correct(const Answer& a, const Question& q, const vector<string>& vocab) {
  string text;
  for (auto token : a.tokens) {
    if (token >= vocab.size()) return false;
    text += vocab[token];
    auto end = min(text.find("<|im_end|>"), text.find("<|endoftext|>"));
    if (end != string::npos) {
      text.resize(end);
      break;
    }
  }
  NSString* decoded = [[NSString alloc] initWithBytes:text.data() length:text.size()
                                            encoding:NSUTF8StringEncoding];
  NSString* trimmed = [decoded stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
  return [trimmed.lowercaseString isEqualToString:q.fields[@"expected"]];
}

double prefill(qwen::Model& m, const vector<int32_t>& ids) {
  auto start = Clock::now();
  for (size_t off = 0; off < ids.size(); off += qwen::MP) {
    @autoreleasepool {
      m.step({ids.begin() + off, ids.begin() + min(ids.size(), off + qwen::MP)});
    }
  }
  return elapsed(start);
}

struct Summary {
  string name;
  size_t bytes, total = 0, hits = 0, lost = 0, won = 0, decoded = 0;
  double cold_ms = 0, decode_ms = 0;
  struct Accuracy { size_t hits = 0, total = 0; };
  map<string, Accuracy> by_kind;

  Summary(string policy, size_t kv_bytes) : name(std::move(policy)), bytes(kv_bytes) {}

  void add(const Question& q, const Answer& a, bool full_correct, double ttft) {
    ++total;
    hits += a.correct;
    lost += full_correct && !a.correct;
    won += !full_correct && a.correct;
    NSString* kind = q.fields[@"kind"];
    auto& accuracy = by_kind[kind.UTF8String];
    accuracy.hits += a.correct;
    ++accuracy.total;
    cold_ms += ttft;
    decode_ms += a.decode_ms;
    decoded += a.tokens.size() - 1;
  }
};

void report(const vector<Summary>& rows) {
  const auto& full = rows.front();
  printf("\n%-12s %9s %4s %4s %12s %8s %12s %10s", "policy", "correct", "lost", "won",
         "cold TTFT ms", "speedup", "decode tok/s", "KV saved");
  for (auto& [kind, accuracy] : full.by_kind) printf(" %10s", kind.c_str());
  printf("\n");
  for (const auto& row : rows) {
    printf("%-12s %4zu/%-4zu %4zu %4zu %12.2f %7.2fx ", row.name.c_str(), row.hits, row.total,
           row.lost, row.won, row.cold_ms / row.total, full.cold_ms / row.cold_ms);
    if (row.decode_ms > 0) printf("%12.2f", 1000.0 * row.decoded / row.decode_ms);
    else printf("%12s", "-");
    printf(" %9.2f%%", 100.0 * (1 - double(row.bytes) / full.bytes));
    for (auto& [kind, accuracy] : row.by_kind) printf(" %9.1f%%", 100.0 * accuracy.hits / accuracy.total);
    printf("\n");
  }
}

void run(int argc, char** argv) {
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
  ofstream output(opt.output);
  output.exceptions(ios::failbit | ios::badbit);
  auto start = Clock::now();
  unique_ptr<RetainIndex, decltype(&retain_index_destroy)> index(
      retain_index_create(prefix.data(), n, page, pieces.data(), pieces.size()), retain_index_destroy);
  double index_ms = elapsed(start);
  check(bool(index), "index creation failed");

  check(setenv("DANKATTN_LAZY_KV", "0", 1) == 0, "cannot disable lazy KV");
  qwen::Model m(argv[1], capacity(size_t(n) + 256));
  auto valid = [&](int32_t token) { return token >= 0 && uint32_t(token) < m.vocab; };
  check(all_of(prefix.begin(), prefix.end(), valid), "prefix token out of range");
  for (const auto& q : questions)
    check(all_of(q.ids.begin(), q.ids.end(), valid), "query token out of range");

  double full_prefill_ms = prefill(m, prefix);
  size_t full_bytes = m.kv_allocated_bytes();
  vector<Summary> summaries;
  summaries.emplace_back("full", full_bytes);
  vector<Answer> refs;
  {
    auto snapshot = m.snapshot();
    m.wait_state_copies();
    for (const auto& q : questions) {
      @autoreleasepool {
        m.rollback(snapshot);
        m.pos = n;
        refs.push_back(answer(m, q, opt.count));
        auto& ref = refs.back();
        ref.correct = correct(ref, q, vocab);
        summaries.front().add(q, ref, ref.correct, full_prefill_ms + ref.query_ms);
      }
    }
  }

  uint32_t compact_cap = capacity(size_t(opt.budget) + 128);
  check(m.replace_retained_kv(compact_cap), "KV replacement failed");
  size_t compact_bytes = m.kv_allocated_bytes();
  vector<uint32_t> pages(slots);
  vector<int32_t> compact_ids;
  compact_ids.reserve(opt.budget);
  for (const auto& policy : opt.policies) {
    summaries.emplace_back(policy.name, compact_bytes);
    for (size_t i = 0; i < questions.size(); ++i) {
      @autoreleasepool {
        const auto& q = questions[i];
        const auto& ref = refs[i];
        // reset_synced clears recurrent buffers, history, position and parities.
        // Every selected prompt starts at zero with ordinary contiguous KV.
        m.reset();
        m.retention = {};
        check(m.pos == 0 && m.history.empty() && !m.conv_par && !m.ple_par, "incomplete reset");

        pages.resize(slots);
        RetainStats stats{};
        start = Clock::now();
        int k = retain_select_pages(index.get(), q.ids.data(), q.ids.size(), opt.budget,
                                    policy.mode, pages.data(), slots, &stats);
        double select_ms = elapsed(start);
        check(k > 0 && uint32_t(k) <= slots && stats.pages_selected == uint32_t(k), "selection failed");
        pages.resize(k);
        check(is_sorted(pages.begin(), pages.end()) && adjacent_find(pages.begin(), pages.end()) == pages.end()
              && pages.back() < (n + page - 1) / page, "invalid selected pages");
        compact_ids.clear();
        for (auto p : pages) {
          uint32_t first = p * page;
          compact_ids.insert(compact_ids.end(), prefix.begin() + first, prefix.begin() + min(first + page, n));
        }
        check(compact_ids.size() <= opt.budget, "selection exceeded budget");
        double qf_prefill_ms = prefill(m, compact_ids);
        Answer cand = answer(m, q, opt.count);
        check(m.kv_cap == compact_cap, "unexpected KV growth");
        cand.correct = correct(cand, q, vocab);
        double cold_ms = select_ms + qf_prefill_ms + cand.query_ms;
        summaries.back().add(q, cand, ref.correct, cold_ms);

        double z = log_partition(ref.logits), w = log_partition(cand.logits);
        double kl = 0, max_diff = 0;
        for (size_t t = 0; t < m.vocab; ++t) {
          double a = ref.logits[t], b = cand.logits[t];
          kl += exp(a - z) * ((a - z) - (b - w));
          max_diff = max(max_diff, abs(a - b));
        }
        uint32_t covered = 0;
        for (auto p : q.required) covered += binary_search(pages.begin(), pages.end(), p);
        NSDictionary* row = @{
          @"id": q.fields[@"id"], @"kind": q.fields[@"kind"],
          @"depth": q.fields[@"depth"], @"expected": q.fields[@"expected"],
          @"policy": [NSString stringWithUTF8String:policy.name.c_str()], @"mode": @"query_first",
          @"length": @(n), @"budget": @(opt.budget), @"compact_tokens": @(compact_ids.size()),
          @"index_ms": @(index_ms), @"full_prefill_ms": @(full_prefill_ms),
          @"full_query_ms": @(ref.query_ms), @"full_decode_ms": @(ref.decode_ms),
          @"full_cold_ttft_ms": @(full_prefill_ms + ref.query_ms),
          @"select_ms": @(select_ms), @"qf_prefill_ms": @(qf_prefill_ms),
          @"qf_query_ms": @(cand.query_ms), @"qf_decode_ms": @(cand.decode_ms),
          @"qf_cold_ttft_ms": @(cold_ms),
          @"kv_full_bytes": @(full_bytes), @"kv_compact_bytes": @(compact_bytes),
          @"full_ids": numbers(ref.tokens), @"generated_ids": numbers(cand.tokens),
          @"full_top1": @(ref.tokens.front()), @"top1": @(cand.tokens.front()),
          @"kl": @(kl), @"max_abs_logit_diff": @(max_diff),
          @"required_covered": @(covered), @"required_total": @(q.required.size())
        };
        NSData* json = [NSJSONSerialization dataWithJSONObject:row options:0 error:nil];
        check(json != nil, "cannot serialize trial");
        output.write(static_cast<const char*>(json.bytes), json.length) << '\n';
      }
    }
    output.flush();
  }
  report(summaries);
}
}  // namespace

int run_query_first_bench(int argc, char** argv) {
  try {
    run(argc, argv);
    return 0;
  } catch (const std::exception& e) {
    fprintf(stderr, "retain-qf: %s\n", e.what());
    return 2;
  }
}
#endif
