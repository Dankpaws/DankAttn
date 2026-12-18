#include "nemochonk.h"
#include "policy.h"
#include "../core/cli.h"
#include "../core/config.h"
#include "../core/scheduler.h"
#include "../lookup.h"
#include <charconv>
#include <cstdlib>
#include <numeric>
#include <sstream>

namespace nemochonk {
#include "spec.inc"
#include "serve.inc"

static Tokens read_tokens(const std::string& path) {
  if (!path.ends_with(".json")) {
    auto data = mtl::slurp(path);
    if (data.size() % sizeof(uint32_t)) mtl::die("partial binary token");
    Tokens ids(data.size() / sizeof(uint32_t));
    if (!ids.empty()) memcpy(ids.data(), data.data(), data.size());
    return ids;
  }
  id json = dankattn::jload(path);
  id ids = [json isKindOfClass:NSDictionary.class] ? json[@"tokens"] : json;
  if (![ids isKindOfClass:NSArray.class]) mtl::die("expected token array");
  Tokens v;
  for (id t in ids) {
    if (![t isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)t) == CFBooleanGetTypeID() ||
        [t doubleValue] != [t unsignedIntValue] ||
        [t unsignedIntValue] >= VOCAB) mtl::die("invalid token");
    v.push_back([t unsignedIntValue]);
  }
  return v;
}

// The comparator uses full logits on short inputs and the last eight rows
// on long ones. Keep top-20 for every row without retaining T*V floats.
static int dump(Model& m, Rows ids, const char* path) {
  size_t n = ids.size(), keep = n <= 256 ? n : 8;
  Tokens rows(keep), order(VOCAB), top;
  std::iota(rows.begin(), rows.end(), n - keep);
  std::iota(order.begin(), order.end(), 0);
  std::vector<float> logits, values;
  logits.reserve(keep * VOCAB);
  for (size_t i = 0; i < n; i += MAXM) {
    auto chunk = ids.subspan(i, std::min<size_t>(MAXM, n-i));
    m.step(chunk);
    for (size_t r = 0; r < chunk.size(); ++r) {
      auto p = m.row(r);
      if (!std::all_of(p, p + VOCAB, [](float x){return std::isfinite(x);}))
        mtl::die("nonfinite logits");
      std::partial_sort(order.begin(), order.begin()+20, order.end(), [&](auto a, auto b) {
        return p[a] == p[b] ? a < b : p[a] > p[b];
      });
      for (size_t j = 0; j < 20; ++j) {
        top.push_back(order[j]);
        values.push_back(p[order[j]]);
      }
      if (i+r >= n-keep) logits.insert(logits.end(), p, p+VOCAB);
    }
  }
  std::ostringstream s;
  size_t off = 0;
  auto field = [&](const char* key, const char* type, size_t h, size_t w = 0) {
    s << (off ? "," : "{") << "\"" << key << "\":{\"dtype\":\"" << type << "\",\"shape\":[" << h;
    if (w) s << "," << w;
    s << "],\"data_offsets\":[" << off;
    off += h * (w ? w : 1) * 4;
    s << "," << off << "]}";
  };
  field("tokens","I32",n);
  field("logits_rows","I32",keep);
  field("logits","F32",keep,VOCAB);
  field("top20_ids","I32",n,20);
  field("top20_logits","F32",n,20);
  s << "}";
  auto hdr = s.str();
  while (hdr.size()%8) hdr += ' ';
  uint64_t bytes = hdr.size();
  FILE* f = fopen(path,"wb");
  if (!f) mtl::die("cannot create fixture");
  auto write = [&](const auto& v) {
    if (fwrite(v.data(), sizeof(v[0]), v.size(), f) != v.size()) mtl::die("fixture write");
  };
  write(std::array{bytes});
  write(hdr);
  write(ids);
  write(rows);
  write(logits);
  write(top);
  write(values);
  if (fclose(f)) mtl::die("fixture close");
  return 0;
}

static int check(Model& m, Tokens ids, bool pf) {
  while (ids.size() < MAXM) ids.push_back(uint32_t(1000 + ids.size()));
  float worst = 0;
  bool different = false;
  for (size_t i = 0; i < ids.size(); i += MAXM) {
    auto chunk = Rows(ids).subspan(i, std::min<size_t>(MAXM, ids.size()-i));
    m.save();
    std::vector<float> ref;
    ref.reserve(chunk.size()*VOCAB);
    for (auto t : chunk) {
      m.step(Rows(&t,1));
      ref.insert(ref.end(), m.row(0), m.row(1));
    }
    m.restore();
    m.step(chunk, true, pf);
    auto diff = dankattn::cli::compare_logits(ref.data(), m.row(0), ref.size());
    different |= diff.n_diff || memcmp(ref.data(), m.row(0), ref.size()*4);
    worst = std::max(worst, diff.max_abs);
  }
  printf("%s M=1 vs M=16 max_abs %.3e %s\n", pf ? "pfcheck" : "vtest", worst, different?"FAIL":"PASS");
  return different ? 1 : 0;
}

// Compare the exact same prefill boundaries, with and without intervening
// generation. A single cold prefill can change floating point reduction order.
static int resume_check(Model& m) {
  Tokens ids(8192);
  for (size_t i=0; i<ids.size(); ++i) ids[i]=1000+i;
  Tokens suffix{1111,2222,3333}, reference_drafts;
  std::vector<float> reference;
  for (bool spec : {false,true}) for (size_t n : {16,17,2048,2049,8192}) {
    auto prefix = Rows(ids).first(n);
    auto check = [&](Decoder& d, bool resumed) {
      d.feed(suffix);
      if (m.pos!=n+suffix.size() || d.history.size()!=m.pos) mtl::die("bad resume position");
      auto end = m.row(suffix.size());
      if (!resumed) reference.assign(m.row(0),end);
      else if (memcmp(reference.data(),m.row(0),reference.size()*sizeof(float)))
        mtl::die("resume logit mismatch");
      auto drafts = d.catch_up(1234,3);
      if (!resumed) reference_drafts = drafts;
      else if (drafts!=reference_drafts) mtl::die("resume draft mismatch");
    };
    Decoder ref(m,spec);
    ref.feed(prefix);
    check(ref,false);
    Decoder trial(m,spec);
    trial.feed(prefix);
    m.save_prompt(prefix,trial.pending,spec);
    // Force partial commits and overwrite scratch, GDP and both KV tails.
    uint32_t anchor = 55555;
    for (int i=0; i<6; ++i)
      trial.round(anchor,4,[&](uint32_t,uint32_t){ return 55556u+i; },
                  [](uint32_t){ return false; });
    Tokens next(prefix.begin(),prefix.end());
    next.insert(next.end(),suffix.begin(),suffix.end());
    Decoder restored(m,spec,false,next);
    if (m.pos!=n || !std::equal(prefix.begin(),prefix.end(),restored.history.begin(),
                                restored.history.end())) mtl::die("resume miss");
    check(restored,true);
    printf("resumecheck n=%zu spec=%d PASS\n",n,spec);
  }
  return 0;
}

// Compare a chain of partial commits with the same tokens fed directly.
// Poison the rejected suffix so stale convolution, KV or hidden rows show up
// on the next step. Each keep length starts at all three ring offsets.
static int prefix_check(Model& m, Tokens ids) {
  constexpr uint32_t width = MAX_MTP_DEPTH + 1;
  std::vector<float> reference;
  Tokens drafts;
  for (bool verify : {false, true}) {
    m.reset();
    size_t offset = 0;
    for (uint32_t round = 0; round <= 3 * MAX_MTP_DEPTH; ++round) {
      uint32_t keep = 1 + round % MAX_MTP_DEPTH;
      Tokens chunk;
      for (uint32_t i = 0; i < keep; ++i) chunk.push_back(ids[(m.pos+i)%ids.size()]);
      if (verify) {
        m.save();
        chunk.resize(width, 1000 + round);
      }
      m.step(chunk);
      if (verify && !m.select_prefix(keep)) mtl::die("GDP prefix capture unavailable");
      if (verify) {
        if (memcmp(reference.data()+offset, m.row(0), size_t(keep)*VOCAB*sizeof(float)))
          mtl::die("GDP prefix logit mismatch");
      } else reference.insert(reference.end(), m.row(0), m.row(keep));
      offset += size_t(keep)*VOCAB;
      if (m.has_mtp) {
        Tokens shifted(chunk.begin()+1, chunk.begin()+keep);
        shifted.push_back(ids[m.pos%ids.size()]);
        auto next = m.draft_multi(shifted, 1);
        if (verify) {
          if (next.front() != drafts[round]) mtl::die("GDP prefix MTP mismatch");
        } else drafts.push_back(next.front());
      }
    }
  }
  puts("prefixcheck PASS");
  return 0;
}

static int generate(Model& m, Rows ids, uint32_t n, const std::string& mode) {
  Decoder dec(m, mode == "spec", true);
  m.profile = mode == "pprof";
  auto start = dankattn::host_now();
  auto r = dec.feed(ids);
  auto greedy = [&](uint32_t i, uint32_t) {
    return dec.winners[i];
  };
  uint32_t anchor = greedy(r,m.pos), count = 0;
  double prefill_gpu_ms = m.gpu_ms;
  auto mid = dankattn::host_now();
  m.profile = mode == "dprof";
  auto emit = [&](uint32_t t) {
    if (t == EOS && mode != "bench" && mode != "dprof") return true;
    if (mode == "gen" || dec.speculate) printf("%s%u", count ? " " : "", t);
    return ++count >= n;
  };
  if (mode != "pprof" && n && !emit(anchor)) {
    if (dec.speculate) {
      while (!dec.round(anchor, n-count-1, greedy, emit)) {}
    } else {
      // AR needs neither proposal allocation nor a growing lookup history.
      do {
        anchor = m.step_greedy(Rows(&anchor,1))[0];
      } while (!emit(anchor));
    }
  }
  if (mode == "gen" || dec.speculate) puts("");
  double dt = dankattn::host_now() - mid;
  fprintf(stderr, "prefill %zu %.2f tok/s decode %u %.2f tok/s gpu %.2f ms\n",
          ids.size(), ids.size()/(mid-start), count, dt && count ? (count-1)/dt : 0, m.gpu_ms);
  if (count > 1)
    fprintf(stderr, "decode tokens %u wall %.2f ms gpu %.2f ms\n", count-1, dt*1000, m.gpu_ms-prefill_gpu_ms);
  if (dec.speculate) {
    fprintf(stderr, "spec %s rounds %u accepted %u/%u (%.2f%%) depth %u lookup rounds %u proposed %u\n",
            m.has_mtp?"mtp":"lookup",
            dec.rounds, dec.accepted, dec.proposed, 100.*dec.accepted/std::max(1u,dec.proposed),
            m.has_mtp ? dec.mtp_depth : 0, dec.lookup_rounds, dec.lookup_tokens);
    fprintf(stderr, "policy %s AR %u MTP depths 1..4 %u %u %u %u lookup accepted %u "
                    "prefix selections %u replays %u draft %.2f verify %.2f recovery %.2f ms\n",
            dec.policy.enabled ? "adaptive" : "fixed", dec.by_depth[0], dec.by_depth[1],
            dec.by_depth[2], dec.by_depth[3], dec.by_depth[4], dec.policy.lookup_accepted,
            dec.prefix_selections, dec.replays, dec.draft_ms, dec.verify_ms, dec.replay_ms);
  }
  if (dec.fourth_margin > 0)
    fprintf(stderr,"fourth margin %.4g eligible %u drafted %u accepted %u\n",
            dec.fourth_margin,dec.gate_trials,dec.gate_drafts,dec.gate_accepted);
  for (auto& [op,ms] : m.timings) fprintf(stderr,"%30s %.4f ms\n",op.c_str(),ms);
  return 0;
}
} // namespace nemochonk

int main(int argc, char** argv) {
  using namespace nemochonk;
  @autoreleasepool {
    if (argc < 3) mtl::die("usage: dankattn-nemochonk PACK MODE [ids.bin|tokens.json] [count|out.safetensors]");
    std::string mode = argv[2];
    uint32_t cap = dankattn::env_u_alias("DANKATTN_CAP","NEMOCHONK_CAP",0);
    if (mode == "serve") {
      Model m(argv[1], cap ? cap : MAX_CTX);
      return serve(m);
    }
    if (mode == "resumecheck") {
      if (cap && cap < 8256) mtl::die("insufficient resumecheck CAP");
      Model m(argv[1],cap ? cap : 8256);
      return resume_check(m);
    }
    bool test = mode == "prefixcheck" || mode == "vtest" || mode == "pfcheck";
    bool fixture = mode == "dump-fixtures";
    if (!fixture && !test && mode != "gen" && mode != "spec" && mode != "bench" &&
        mode != "dprof" && mode != "pprof") mtl::die("unknown mode");
    if (fixture && argc < 5) mtl::die("dump-fixtures requires tokens.json and output path");
    Tokens ids = argc >= 4 ? read_tokens(argv[3]) : Tokens{1,1000,1001};
    if (ids.empty() || ids.size() > MAX_CTX || *std::max_element(ids.begin(),ids.end()) >= VOCAB)
      mtl::die("bad prompt");
    uint64_t n = 0;
    if (!test && !fixture && mode != "pprof") {
      n = 32;
      if (argc > 4) {
        const char* end = argv[4] + strlen(argv[4]);
        auto parsed = std::from_chars(argv[4], end, n);
        if (parsed.ec != std::errc{} || parsed.ptr != end) mtl::die("invalid token count");
      }
    }
    if (n > MAX_CTX || n + ids.size() > MAX_CTX) mtl::die("context overflow");
    if (mode == "prefixcheck") {
      constexpr uint32_t required = 3 * MAX_MTP_DEPTH * (MAX_MTP_DEPTH+1) / 2 + MAX_MTP_DEPTH+1;
      if (cap && cap < required) mtl::die("insufficient prefixcheck CAP");
      Model m(argv[1],cap ? cap : required);
      return prefix_check(m,ids);
    }
    if (!cap) cap = std::max<uint32_t>(MAXM, uint32_t(ids.size()+n));
    if (cap < ids.size()+n || (test && cap < MAXM)) mtl::die("insufficient CAP");
    Model m(argv[1],cap);
    if (test) return check(m,ids,mode=="pfcheck");
    if (fixture) return dump(m,ids,argv[4]);
    return generate(m,ids,uint32_t(n),mode);
  }
}
