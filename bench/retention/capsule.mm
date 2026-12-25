#ifdef DANKATTN_RETENTION_BENCH
#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>
#include "../../engine/model.h"
#include "ram_tiered_pager.h"
#include "select_v2.h"
#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <unistd.h>

namespace {
using namespace std;
namespace fs = std::filesystem;
using Clock = chrono::steady_clock;
using qwen::Model;
using retention::RamPagerStats;
using retention::RamTieredPager;
constexpr uint32_t page = 16;
constexpr size_t sha = CC_SHA256_DIGEST_LENGTH;
constexpr double mib = 1048576;
static_assert(endian::native == endian::little);

void check(bool ok, const string& why) {
  if (!ok) throw runtime_error(why);
}

double elapsed(Clock::time_point start) {
  return chrono::duration<double, milli>(Clock::now() - start).count();
}

vector<string> split(const string& s) {
  vector<string> result;
  size_t begin = 0;
  for (;;) {
    size_t end = s.find(',', begin);
    result.push_back(s.substr(begin, end - begin));
    check(!result.back().empty(), "empty path");
    if (end == string::npos) return result;
    begin = end + 1;
  }
}

struct Options {
  vector<string> dirs, questions;
  string policy, output, ref, verify = "load";
  uint32_t budget = 0, gen = 6, passes = 1, ram_mb = 0;
  int mode = 0, verification = 1;
  bool preload = false, has_ram = false;

  Options(int argc, char** argv, bool build) {
    check(!build || argc >= 5, "capsule-build requires prefix.bin and vocab.bin");
    for (int i = build ? 5 : 3; i < argc; ++i) {
      string key = argv[i];
      if (!build && key == "--preload") { preload = true; continue; }
      check(++i < argc && *argv[i], "missing value for " + key);
      string value = argv[i];
      auto number = [&](bool allow_zero = false) {
        int x = 0;
        auto end = value.data() + value.size();
        auto r = from_chars(value.data(), end, x);
        check(r.ec == errc{} && r.ptr == end && (allow_zero ? x >= 0 : x > 0), "invalid " + key);
        return uint32_t(x);
      };
      if (key == "--budget") budget = number();
      else if (key == "--gen") gen = number();
      else if (key == "--policy") policy = value;
      else if (build && key == "--capsule") dirs = {value};
      else if (build && key == "--ref-questions") questions = {value};
      else if (build && key == "--ref-out") output = value;
      else if (!build && key == "--capsules") dirs = split(value);
      else if (!build && key == "--questions") questions = split(value);
      else if (!build && key == "--passes") passes = number();
      else if (!build && key == "--ram-mb") { ram_mb = number(true); has_ram = true; }
      else if (!build && key == "--out") output = value;
      else if (!build && key == "--ref") ref = value;
      else if (!build && key == "--verify") verify = value;
      else throw runtime_error("unknown option " + key);
    }
    check(!dirs.empty(), build ? "missing --capsule" : "missing --capsules");
    if (build && questions.empty()) {
      check(output.empty(), "--ref-out requires --ref-questions");
      return;
    }
    check(questions.size() == dirs.size(), "supply one questions file per capsule");
    check(!output.empty() && budget && (policy == "graph" || policy == "clean_graph"),
          "require --budget B --policy graph|clean_graph and --ref-out (build) or --out (query)");
    check(build || has_ram, "missing --ram-mb");
    check(ref.empty() || dirs.size() == 1, "--ref requires one capsule");
    check(verify == "none" || verify == "load" || verify == "always", "invalid --verify");
    verification = verify == "none" ? 0 : verify == "load" ? 1 : 2;
    mode = policy == "graph" ? RETAIN_MODE_GRAPH : RETAIN_MODE_CLEAN_GRAPH;
  }
};

ofstream writer(const fs::path& path) {
  ofstream out(path, ios::binary);
  check(bool(out), "cannot write " + path.string());
  out.exceptions(ios::badbit | ios::failbit);
  return out;
}

template<class T = uint8_t>
vector<T> read_exact(const fs::path& path, size_t bytes) {
  check(bytes && bytes % sizeof(T) == 0 && fs::file_size(path) == bytes, "invalid size " + path.string());
  vector<T> v(bytes / sizeof(T));
  ifstream f(path, ios::binary);
  check(bool(f.read(reinterpret_cast<char*>(v.data()), bytes)), "cannot read " + path.string());
  return v;
}

NSDictionary* parse(const string& line) {
  NSData* data = [NSData dataWithBytes:line.data() length:line.size()];
  NSDictionary* obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:nullptr];
  check([obj isKindOfClass:[NSDictionary class]], "expected JSON object");
  return obj;
}

void write_json(ofstream& out, NSDictionary* obj) {
  NSData* data = [NSJSONSerialization dataWithJSONObject:obj options:0 error:nullptr];
  check(data != nil, "JSON serialization failed");
  out.write(static_cast<const char*>(data.bytes), data.length) << '\n';
}

vector<NSDictionary*> lines(const string& path) {
  vector<NSDictionary*> result;
  ifstream in(path);
  for (string line; getline(in, line);)
    if (line.find_first_not_of(" \r\t") != string::npos)
      @autoreleasepool { result.push_back(parse(line)); }
  check(in.eof() && !result.empty(), "missing or empty " + path);
  return result;
}

NSString* hex64(uint64_t n) {
  return [NSString stringWithFormat:@"%016llx", (unsigned long long)n];
}

NSString* digest(const vector<uint8_t>& bytes) {
  check(bytes.size() <= UINT32_MAX, "metadata too large");
  uint8_t hash[sha];
  CC_SHA256(bytes.data(), CC_LONG(bytes.size()), hash);
  char s[2 * sha + 1];
  for (size_t i = 0; i < sha; ++i) snprintf(s + 2*i, 3, "%02x", hash[i]);
  return @(s);
}

struct Question {
  NSDictionary* fields;
  vector<int32_t> ids;
};

vector<Question> questions(const string& path, size_t& longest) {
  vector<Question> result;
  for (auto obj : lines(path)) {
    Question q{obj, {}};
    NSArray* ids = obj[@"q_ids"];
    check([ids isKindOfClass:[NSArray class]] && ids.count && ids.count <= INT32_MAX &&
          [obj[@"expected"] isKindOfClass:[NSString class]], "invalid question in " + path);
    for (NSNumber* x in ids) {
      check([x isKindOfClass:[NSNumber class]] && x.doubleValue == x.unsignedIntValue &&
            x.unsignedIntValue < INT32_MAX, "invalid question token");
      q.ids.push_back(x.unsignedIntValue);
    }
    longest = max(longest, q.ids.size());
    result.push_back(std::move(q));
  }
  return result;
}

struct Capsule {
  fs::path dir;
  vector<Question> qs;
  vector<int32_t> prefix;
  vector<string> vocab;
  vector<uint8_t> state, hashes;
  unique_ptr<RetainIndex, decltype(&retain_index_destroy)> index{nullptr, retain_index_destroy};
  int handle = -1;
  double index_ms = 0;

  uint32_t n() const { return uint32_t(prefix.size()); }
  uint32_t count() const { return (n() + page - 1) / page; }

  void inputs(Model& m, const fs::path& tokens, const fs::path& pieces, uint32_t budget) {
    size_t bytes = fs::file_size(tokens);
    check(bytes / 4 <= INT32_MAX, "prefix too long");
    prefix = read_exact<int32_t>(tokens, bytes);
    check(qs.empty() || (budget <= n() && (budget == n() || budget % page == 0)),
          "budget must be a page multiple within the prefix or the full prefix length");
    ifstream f(pieces, ios::binary);
    auto word = [&] {
      uint32_t x;
      check(bool(f.read(reinterpret_cast<char*>(&x), 4)), "short vocab");
      return x;
    };
    size_t remaining = fs::file_size(pieces);
    uint32_t size = word();
    check(size && size <= INT32_MAX && size <= remaining / 4, "invalid vocab size");
    remaining -= 4;
    vocab.resize(size);
    for (auto& piece : vocab) {
      auto len = word();
      check(remaining >= 4ull + len, "short vocab piece");
      remaining -= 4ull + len;
      piece.resize(len);
      check(bool(f.read(piece.data(), len)), "short vocab piece");
    }
    check(!remaining, "extra vocab data");
    auto valid = [&](int32_t t) { return t >= 0 && uint32_t(t) < min<size_t>(m.vocab, size); };
    check(all_of(prefix.begin(), prefix.end(), valid), "invalid prefix token");
    for (auto& q : qs) check(all_of(q.ids.begin(), q.ids.end(), valid), "invalid question token");
  }

  void make_index() {
    auto start = Clock::now();
    vector<const char*> pieces;
    for (auto& s : vocab) pieces.push_back(s.c_str());
    index.reset(retain_index_create(prefix.data(), n(), page, pieces.data(), pieces.size()));
    check(bool(index), "cannot build index");
    index_ms = elapsed(start);
  }
};

// Retain the original shared buffers across replacement for an independent
// in-process reference. Each scale plane starts after *allocated* data rows.
struct Layout {
  struct Plane {
    id<MTLBuffer> owner;
    uint8_t* base;
    size_t stride;
  };
  vector<Plane> planes;
  size_t bytes = 0;

  explicit Layout(Model& m) {
    for (auto& l : m.L) if (l.attn) {
      for (id<MTLBuffer> b : {l.Kc, l.Vc}) {
        check(b && b.contents && b.length >= m.kv_bytes(m.kv_cap), "invalid KV buffer");
        auto p = static_cast<uint8_t*>(b.contents);
        planes.push_back({b, p, m.kv_data(1) * (m.kv8 ? 1 : 2)});
        if (m.kv8) planes.push_back({b, p + m.kv_data(m.kv_cap), m.kv_bytes(1) - m.kv_data(1)});
        bytes += page * m.kv_bytes(1);
      }
    }
    check(bytes && bytes <= UINT32_MAX, "invalid page size");
  }

  void save(const Capsule& c, const fs::path& dir) const {
    auto kv = writer(dir / "kv_pages.bin"), hashes = writer(dir / "sha256.bin");
    vector<uint8_t> buf(bytes);
    for (uint32_t row = 0; row < c.n(); row += page) {
      auto rows = min(page, c.n() - row);
      if (rows < page) fill(buf.begin(), buf.end(), 0);
      auto dst = buf.data();
      for (auto& p : planes) {
        memcpy(dst, p.base + row * p.stride, rows * p.stride);
        dst += page * p.stride;
      }
      uint8_t hash[sha];
      CC_SHA256(buf.data(), CC_LONG(bytes), hash);
      kv.write(reinterpret_cast<const char*>(buf.data()), bytes);
      hashes.write(reinterpret_cast<const char*>(hash), sha);
    }
    kv.close();
    hashes.close();
  }

  void gather(const vector<const uint8_t*>& ptrs, uint32_t kept) const {
    uint32_t row = 0;
    for (auto src : ptrs) {
      auto rows = min(page, kept - row);
      for (auto& p : planes) {
        memcpy(p.base + row * p.stride, src, rows * p.stride);
        src += page * p.stride;
      }
      row += rows;
    }
  }
};

// v1: five little-endian words, full history (including the PLE tail),
// ckpt_copies in engine order, then append_df2_copies in layer K/V order.
struct Header {
  uint32_t pos, conv, ple, ctx, valid;
};
static_assert(sizeof(Header) == 20);

size_t state_size(Model& m, uint32_t n) {
  return sizeof(Header) + size_t(n) * 4 + m.ckpt_bytes() + m.df2_ckpt_bytes();
}

void save_state(Model& m, Capsule& c, const fs::path& path) {
  if (m.ckpts.empty() || m.ckpts.back().pos != m.pos) m.save_ckpt();
  m.wait_state_copies();
  auto& cp = m.ckpts.back();
  check(m.history.size() == c.n() && cp.blob && (!m.has_df2 || (m.df2_lane_ok() && cp.df2_blob)),
        "incomplete prefix checkpoint");
  Header h{m.pos, m.conv_par, m.ple_par, m.df2_ctx_pos, m.df2_valid_len};
  c.state.resize(state_size(m, c.n()));
  auto dst = c.state.data();
  auto put = [&](const void* p, size_t bytes) {
    memcpy(dst, p, bytes);
    dst += bytes;
  };
  put(&h, sizeof(h));
  put(m.history.data(), size_t(c.n()) * 4);
  put(cp.blob.contents, m.ckpt_bytes());
  if (m.has_df2) put(cp.df2_blob.contents, m.df2_ckpt_bytes());
  auto out = writer(path);
  out.write(reinterpret_cast<const char*>(c.state.data()), c.state.size());
  out.close();
}

void restore(Model& m, const Capsule& c) {
  auto src = c.state.data();
  auto get = [&](void* dst, size_t bytes) {
    memcpy(dst, src, bytes);
    src += bytes;
  };
  Header h;
  get(&h, sizeof(h));
  m.pos = h.pos;
  m.conv_par = h.conv;
  m.ple_par = h.ple;
  m.history.resize(h.pos);
  get(m.history.data(), size_t(h.pos) * 4);
  m.lk.clear_all();
  for (auto& l : m.L)
    for (id<MTLBuffer> b : {l.S, l.convh, l.plehist})
      if (b) get(b.contents, b.length);
  get(m.h_last_row.contents, size_t(m.H) * m.HC * 4);
  if (m.has_df2) {
    for (auto& l : m.df2_L)
      for (id<MTLBuffer> b : {l.k_cache, l.v_cache}) get(b.contents, m.df2_ring_bytes());
    m.df2_ctx_pos = h.ctx;
    m.df2_valid_len = h.valid;
    m.df2_synced = true;
    m.df2_lane_pos = UINT32_MAX;
  }
  m.mtp_synced = false;
  m.mtp_pos = 0;
  m.retention = {true, h.pos, 0, true};
}

NSDictionary* manifest(Model& m, const Capsule& c, size_t bytes) {
  return @{
    @"schema_version": @1, @"pack_identity": hex64(m.pack_identity.value),
    @"prefix_fingerprint": hex64(m.prefix_fingerprint()), @"N": @(c.n()),
    @"kv8": @(m.kv8), @"dense_no_idx": @(true), @"page_tokens": @(page),
    @"page_bytes": @(bytes), @"num_pages": @(c.count()), @"has_df2": @(m.has_df2),
    @"recurrent_bytes": @(state_size(m, c.n())), @"kv_file_bytes": @(c.count() * bytes),
    @"prefix_bytes": @(size_t(c.n()) * 4), @"vocab_bytes": @(fs::file_size(c.dir / "vocab.bin")),
    @"recurrent_sha256": digest(c.state)
  };
}

void load(Model& m, Capsule& c, const Options& opt, const Layout& layout, RamTieredPager& pager) {
  auto dir = c.dir;
  auto records = lines((dir / "manifest.json").string());
  check(records.size() == 1, "invalid manifest");
  NSDictionary* meta = records.front();
  c.inputs(m, dir / "prefix.bin", dir / "vocab.bin", opt.budget);
  c.state = read_exact(dir / "recurrent.bin", state_size(m, c.n()));
  NSDictionary* expected = manifest(m, c, layout.bytes);
  for (NSString* key in expected)
    check([expected[key] isEqual:meta[key]], dir.string() + ": incompatible " + key.UTF8String);
  Header h;
  memcpy(&h, c.state.data(), sizeof(h));
  check(h.pos == c.n() && h.conv < 2 && h.ple < 2 &&
        (!m.has_df2 || (h.ctx == c.n() && h.valid == min(c.n(), m.df2_cap))) &&
        !memcmp(c.state.data() + sizeof(h), c.prefix.data(), size_t(c.n()) * 4),
        "inconsistent recurrent state in " + dir.string());
  auto kv = dir / "kv_pages.bin";
  check(fs::file_size(kv) == layout.bytes * c.count(), "wrong KV file size");
  c.hashes = read_exact(dir / "sha256.bin", c.count() * sha);
  c.handle = pager.open_capsule(kv.string(), c.count(), c.hashes);
  check(c.handle >= 0, "cannot open " + kv.string());
}

struct Trial {
  vector<uint32_t> pages, ids;
  uint32_t kept = 0;
  float logit = 0;
  double restore_ms = 0, select_ms = 0, gather_ms = 0, query_ms = 0, decode_ms = 0;
  RamPagerStats io{};
  bool correct = false, exact = false;

  // The pager reports disjoint times. TTFT includes verification exactly once.
  double resolve_ms() const { return io.resolve_ms + io.verify_ms; }
  double ttft() const { return restore_ms + select_ms + resolve_ms() + gather_ms + query_ms; }

  void select(const Options& opt, const Capsule& c, const Question& q) {
    pages.resize((opt.budget + page - 1) / page);
    RetainStats stats{};
    auto start = Clock::now();
    int k = retain_select_pages(c.index.get(), q.ids.data(), q.ids.size(), opt.budget, opt.mode,
                                pages.data(), pages.size(), &stats);
    select_ms = elapsed(start);
    check(k > 0 && size_t(k) <= pages.size() && stats.pages_selected == uint32_t(k), "selection failed");
    pages.resize(k);
    check(is_sorted(pages.begin(), pages.end()) && adjacent_find(pages.begin(), pages.end()) == pages.end()
          && pages.back() < c.count(), "invalid page selection");
    kept = (k - 1) * page + min(page, c.n() - pages.back() * page);
    check(kept <= opt.budget, "selection exceeds budget");
  }

  void run(Model& m, const Question& q, uint32_t gen) {
    auto cap = m.kv_cap, n = m.pos;
    size_t offset = 0;
    ids.reserve(gen);
    vector<float> logits;
    auto start = Clock::now();
    while (q.ids.size() - offset > qwen::MP) {
      m.step({q.ids.begin() + offset, q.ids.begin() + offset + qwen::MP});
      offset += qwen::MP;
    }
    auto out = m.step({q.ids.begin() + offset, q.ids.end()}, nullptr, &logits);
    query_ms = elapsed(start);
    check(!out.empty() && out.back() < m.vocab && logits.size() == out.size() * m.vocab, "missing top1");
    ids.push_back(out.back());
    logit = logits[logits.size() - m.vocab + ids.front()];
    check(isfinite(logit), "nonfinite top1 logit");
    start = Clock::now();
    while (ids.size() < gen) ids.push_back(m.step({ids.back()}).back());
    decode_ms = gen > 1 ? elapsed(start) : 0;
    check(m.pos == n + q.ids.size() + gen - 1 && m.kv_cap == cap, "unexpected position or KV growth");
  }
};

NSArray* numbers(const vector<uint32_t>& ids) {
  NSMutableArray* values = [NSMutableArray arrayWithCapacity:ids.size()];
  for (auto x : ids) [values addObject:@(x)];
  return values;
}
bool is_correct(const Trial& t, const vector<string>& vocab, NSString* expected) {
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

NSMutableDictionary* record(const Options& opt, const Question& q, const Trial& t) {
  NSMutableDictionary* row = [q.fields mutableCopy];
  [row addEntriesFromDictionary:@{
    @"policy": @(opt.policy.c_str()), @"budget": @(opt.budget), @"pages": numbers(t.pages),
    @"kept_tokens": @(t.kept), @"generated_ids": numbers(t.ids), @"top1": @(t.ids.front()),
    @"top1_logit": @(double(t.logit)), @"top1_logit_bits": @(bit_cast<uint32_t>(t.logit))
  }];
  return row;
}

uint32_t capacity(size_t rows, uint32_t alignment = page) {
  size_t rounded = (rows + alignment - 1) / alignment * alignment;
  check(rounded <= UINT32_MAX - 512, "context too long");
  return uint32_t(rounded);
}

void compact(Model& m, size_t rows) {
  check(m.ratio && page % m.ratio == 0, "unsupported QSA ratio");
  m.retention.dense_no_idx = true;
  check(m.replace_retained_kv(capacity(rows, lcm(m.ratio, 4u))), "dense KV replacement failed");
}

void reference(Model& m, Capsule& c, const Options& opt, const Layout& src, size_t rows) {
  c.make_index();
  compact(m, rows);
  Layout dst(m);
  auto out = writer(opt.output);
  for (auto& q : c.qs) @autoreleasepool {
    Trial t;
    t.select(opt, c, q);
    check(m.restore_ckpt(c.n()) && m.pos == c.n(), "prefix checkpoint restore failed");
    m.retention = {true, c.n(), t.kept, true};
    // Direct live-to-live plane copies bypass both the file layout and pager.
    for (size_t i = 0; i < src.planes.size(); ++i) {
      auto& p = src.planes[i];
      uint32_t row = 0;
      for (auto id : t.pages) {
        auto count = min(page, c.n() - id * page);
        memcpy(dst.planes[i].base + row * p.stride, p.base + id * page * p.stride, count * p.stride);
        row += count;
      }
    }
    t.run(m, q, opt.gen);
    write_json(out, record(opt, q, t));
  }
  out.close();
}

void build(const Options& opt, char** argv) {
  Capsule c;
  fs::path target = opt.dirs.front();
  if (target.filename().empty()) target = target.parent_path();
  check(!fs::exists(target), "capsule already exists");
  c.dir = target.string() + ".tmp." + to_string(getpid());
  size_t longest = 0;
  if (!opt.questions.empty()) c.qs = questions(opt.questions.front(), longest);
  auto bytes = fs::file_size(argv[3]);
  check(bytes && bytes % 4 == 0 && bytes / 4 <= INT32_MAX, "invalid prefix size");
  size_t suffix = longest + opt.gen + 128;
  Model m(argv[1], capacity(bytes / 4 + max<size_t>(512, suffix)));
  m.temp = 0;
  m.tol_off = true;
  c.inputs(m, argv[3], argv[4], opt.budget);
  m.ckpt_keep = 1;
  m.ckpt_far = c.n();
  auto start = Clock::now();
  @autoreleasepool { m.feed({c.prefix.begin(), c.prefix.end()}, m.has_df2); }
  m.wait_state_copies();
  check(m.pos == c.n(), "incomplete prefill");
  double prefill = elapsed(start);
  start = Clock::now();
  Layout src(m);
  check(fs::create_directories(c.dir), "cannot create staging directory");
  uintmax_t total = 0;
  try {
    src.save(c, c.dir);
    save_state(m, c, c.dir / "recurrent.bin");
    fs::copy_file(argv[3], c.dir / "prefix.bin");
    fs::copy_file(argv[4], c.dir / "vocab.bin");
    auto out = writer(c.dir / "manifest.json");
    write_json(out, manifest(m, c, src.bytes));
    out.close();
    for (auto& f : fs::directory_iterator(c.dir)) total += f.file_size();
    fs::rename(c.dir, target);
  } catch (...) {
    error_code ignored;
    fs::remove_all(c.dir, ignored);
    throw;
  }
  printf("N=%u kv8=%d has_df2=%d prefill_ms=%.2f save_ms=%.2f kv_file_mib=%.2f recurrent_mib=%.2f total_capsule_mib=%.2f\n",
         c.n(), int(m.kv8), int(m.has_df2), prefill, elapsed(start), src.bytes * c.count() / mib,
         c.state.size() / mib, total / mib);
  if (!c.qs.empty()) reference(m, c, opt, src, opt.budget + suffix);
}

void summary(uint32_t pass, const Capsule& c, const vector<Trial>& ts, bool compare) {
  auto median = [&](auto value) {
    vector<double> v;
    for (auto& t : ts) v.push_back(value(t));
    sort(v.begin(), v.end());
    return (v[(v.size()-1)/2] + v[v.size()/2]) / 2;
  };
  uint64_t hits = 0, misses = 0, evictions = 0;
  size_t correct = 0, exact = 0, decoded = 0;
  double ms = 0;
  for (auto& t : ts) {
    hits += t.io.ram_hits;
    misses += t.io.ram_misses;
    evictions += t.io.evictions;
    correct += t.correct;
    exact += t.exact;
    decoded += t.ids.size() - 1;
    ms += t.decode_ms;
  }
  printf("%4u %-16s 0 %8llu %8llu %8llu %8.3f %8.3f %8.3f %8.3f %8.3f %8.3f %8.3f %8.2f %s %zu/%zu\n",
         pass, c.dir.c_str(), (unsigned long long)hits, (unsigned long long)misses, (unsigned long long)evictions,
         median([](auto& t){ return t.restore_ms; }), median([](auto& t){ return t.select_ms; }),
         median([](auto& t){ return t.resolve_ms(); }), median([](auto& t){ return t.io.verify_ms; }),
         median([](auto& t){ return t.gather_ms; }), median([](auto& t){ return t.query_ms; }),
         median([](auto& t){ return t.ttft(); }), ms ? 1000.0 * decoded / ms : 0,
         compare ? (exact == ts.size() ? "yes" : "NO") : "-", correct, ts.size());
}

bool query(const Options& opt, const char* pack) {
  vector<Capsule> caps(opt.dirs.size());
  size_t longest = 0, rounds = 0;
  for (size_t i = 0; i < caps.size(); ++i) {
    caps[i].dir = opt.dirs[i];
    caps[i].qs = questions(opt.questions[i], longest);
    rounds = max(rounds, caps[i].qs.size());
  }
  vector<NSDictionary*> refs;
  if (!opt.ref.empty()) {
    refs = lines(opt.ref);
    check(refs.size() == rounds, "wrong reference count");
  }

  // Construct only at compact size. replace_retained_kv initializes dense_in
  // and drops the compact constructor's indexer. Only the logical limit grows.
  size_t rows = opt.budget + longest + opt.gen + 128;
  Model m(pack, capacity(rows));
  m.temp = 0;
  m.tol_off = true;
  compact(m, rows);
  Layout dst(m);
  RamTieredPager pager(size_t(opt.ram_mb) << 20, dst.bytes);
  for (auto& c : caps) {
    load(m, c, opt, dst, pager);
    m.cap = max(m.cap, capacity(c.n() + longest + opt.gen + 128));
  }
  RamPagerStats warm{};
  double preload_ms = 0;
  if (opt.preload) {
    auto start = Clock::now();
    for (auto& c : caps)
      check(pager.preload_capsule(c.handle, opt.verification != 0, &warm),
            "preload failed (check RAM and hashes): " + c.dir.string());
    preload_ms = elapsed(start);
  }
  printf("compact_cap=%zu kv_cap=%u page_bytes=%zu ram_pages=%zu preload_ms=%.3f\n",
         rows, m.kv_cap, dst.bytes, pager.ram_capacity_pages(), preload_ms);
  for (auto& c : caps) {
    c.make_index();
    printf("capsule=%s N=%u index_ms=%.3f\n", c.dir.c_str(), c.n(), c.index_ms);
  }
  auto out = writer(opt.output);
  bool ok = true;
  puts("pass capsule prefix_tokens_executed ram_hits ram_misses evictions "
       "median_ms[restore select resolve verify gather query TTFT] decode_tok/s exact_vs_ref correct/total");
  for (uint32_t pass = 1; pass <= opt.passes; ++pass) {
    vector<vector<Trial>> trials(caps.size());
    for (size_t j = 0; j < rounds; ++j) {
      for (size_t i = 0; i < caps.size(); ++i) @autoreleasepool {
        auto& c = caps[i];
        if (j >= c.qs.size()) continue;
        auto& q = c.qs[j];
        auto& t = trials[i].emplace_back();
        auto start = Clock::now();
        restore(m, c);
        t.restore_ms = elapsed(start);
        t.select(opt, c, q);
        m.retention.kept = t.kept;
        vector<const uint8_t*> ptrs;
        check(pager.resolve(c.handle, t.pages.data(), t.pages.size(), opt.verification, ptrs, &t.io)
              && ptrs.size() == t.pages.size(), "page resolution failed: " + c.dir.string());
        start = Clock::now();
        dst.gather(ptrs, t.kept);
        t.gather_ms = elapsed(start);
        t.run(m, q, opt.gen);
        t.correct = is_correct(t, c.vocab, q.fields[@"expected"]);
        auto row = record(opt, q, t);
        [row addEntriesFromDictionary:@{
          @"pass": @(pass), @"capsule": @(c.dir.c_str()), @"capsule_index": @(i), @"query_index": @(j),
          @"N": @(c.n()), @"prefix_tokens_executed": @0, @"kv8": @(m.kv8), @"dense_no_idx": @(true),
          @"compact_cap": @(rows), @"kv_cap": @(m.kv_cap), @"kv_bytes": @(m.kv_allocated_bytes()),
          @"page_bytes": @(dst.bytes), @"ram_mb": @(opt.ram_mb), @"verify": @(opt.verify.c_str()),
          @"preload_ms": @(preload_ms), @"index_ms": @(c.index_ms),
          @"ram_hits": @(t.io.ram_hits), @"ram_misses": @(t.io.ram_misses), @"evictions": @(t.io.evictions),
          @"ssd_ops": @(t.io.ssd_ops), @"ssd_bytes": @(t.io.ssd_bytes),
          @"restore_ms": @(t.restore_ms), @"select_ms": @(t.select_ms), @"resolve_ms": @(t.resolve_ms()),
          @"resolve_excl_verify_ms": @(t.io.resolve_ms), @"verify_ms": @(t.io.verify_ms),
          @"gather_ms": @(t.gather_ms), @"query_ms": @(t.query_ms), @"capsule_ttft_ms": @(t.ttft()),
          @"decode_ms": @(t.decode_ms), @"decode_tokens": @(opt.gen - 1),
          @"decode_tok_s": @(t.decode_ms ? 1000.0 * (opt.gen - 1) / t.decode_ms : 0),
          @"correct_first_6": @(t.correct), @"exact_vs_ref": [NSNull null]
        }];
        if (!refs.empty()) {
          NSDictionary* ref = refs[j];
          NSNumber* value = ref[@"top1_logit"];
          check([value isKindOfClass:[NSNumber class]] && [ref[@"q_ids"] isEqual:q.fields[@"q_ids"]],
                "invalid or out-of-order reference");
          double diff = abs(double(t.logit) - value.floatValue);
          t.exact = [ref[@"generated_ids"] isEqual:row[@"generated_ids"]] &&
                    [ref[@"top1"] isEqual:row[@"top1"]] && diff == 0 &&
                    bit_cast<uint32_t>(value.floatValue) == bit_cast<uint32_t>(t.logit) &&
                    (!ref[@"top1_logit_bits"] || [ref[@"top1_logit_bits"] isEqual:row[@"top1_logit_bits"]]);
          row[@"exact_vs_ref"] = @(t.exact);
          row[@"top1_logit_diff"] = @(diff);
          if (!t.exact) {
            ok = false;
            fprintf(stderr, "reference mismatch pass=%u question=%zu top1_logit_diff=%.17g\n", pass, j, diff);
          }
        }
        write_json(out, row);
      }
    }
    out.flush();
    for (size_t i = 0; i < caps.size(); ++i) summary(pass, caps[i], trials[i], !refs.empty());
  }
  out.close();
  for (auto& c : caps) pager.close_capsule(c.handle);
  return ok;
}

int run(int argc, char** argv, bool building) {
  try {
    Options opt(argc, argv, building);
    check(setenv("DANKATTN_LAZY_KV", "0", 1) == 0, "cannot disable lazy KV");
    if (building) build(opt, argv);
    else if (!query(opt, argv[1])) return 1;
    return 0;
  } catch (const exception& e) {
    fprintf(stderr, "%s: %s\n", argv[2], e.what());
    return 2;
  }
}
}  // namespace

int run_capsule_build(int argc, char** argv) { return run(argc, argv, true); }
int run_capsule_query(int argc, char** argv) { return run(argc, argv, false); }
#endif
