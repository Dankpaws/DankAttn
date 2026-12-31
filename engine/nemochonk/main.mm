#include "admission.h"
#include "prefix_coalesce.h"
#include "min_p.h"
#include "lane_policy.h"
#include "nemochonk.h"
#include "policy.h"
#include "../core/cli.h"
#include "../core/config.h"
#include "../core/scheduler.h"
#include "../lookup.h"
#include <charconv>
#include <cstdlib>
#include <cstring>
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

// Exercise large-M prefill boundaries (M > MAXM) which vtest/pfcheck skip.
// Optionally save/compare logits against a baseline build via
// DANKATTN_NC_PFCHECK_SAVE or DANKATTN_NC_PFCHECK_REF.
static int pfcheck_large(Model& m) {
  std::vector<size_t> sizes{17, 32, 128, 819, 820, 2048};
  if (PFM > 2048) sizes.push_back(PFM);
  const size_t max_n = sizes.back();
  Tokens ids(max_n);
  for (size_t i = 0; i < max_n; ++i) ids[i] = uint32_t(1000 + (i * 131 + 7) % 30000);
  const char* save_path = getenv("DANKATTN_NC_PFCHECK_SAVE");
  const char* ref_path = getenv("DANKATTN_NC_PFCHECK_REF");
  const bool strict = dankattn::env_b_alias("DANKATTN_NC_PFCHECK_STRICT", nullptr, false);
  if (strict && (!ref_path || !*ref_path)) mtl::die("strict pfcheck-large requires DANKATTN_NC_PFCHECK_REF");
  const auto finite = [](const auto& row) {
    return std::all_of(row.begin(), row.end(), [](float x) { return std::isfinite(x); });
  };
  FILE* fsave = save_path && *save_path ? fopen(save_path, "wb") : nullptr;
  FILE* fref = ref_path && *ref_path ? fopen(ref_path, "rb") : nullptr;
  if (save_path && *save_path && !fsave) mtl::die("cannot open DANKATTN_NC_PFCHECK_SAVE");
  if (ref_path && *ref_path && !fref) mtl::die("cannot open DANKATTN_NC_PFCHECK_REF");
  int rc = 0;
  for (size_t n : sizes) {
    if (n + 2 > m.cap) continue;
    auto sub = Rows(ids).first(n);
    Decoder trial(m, false, false);
    auto last = trial.feed(sub);
    std::vector<float> pf_logits(m.row(last), m.row(last + 1));
    if (!finite(pf_logits)) {
      fprintf(stderr, "pfcheck-large n=%zu nonfinite pf logits\n", n);
      rc = 1;
      break;
    }
    uint32_t top_pf = uint32_t(std::max_element(pf_logits.begin(), pf_logits.end()) - pf_logits.begin());
    // Follow-up M=1 decode step verifies GDP + KV/index state continuity.
    m.step(Rows(&top_pf, 1));
    std::vector<float> next_logits(m.row(0), m.row(1));
    if (!finite(next_logits)) {
      fprintf(stderr, "pfcheck-large n=%zu nonfinite next logits\n", n);
      rc = 1;
      break;
    }
    uint32_t top_next = uint32_t(std::max_element(next_logits.begin(), next_logits.end()) - next_logits.begin());
    if (fsave && (fwrite(pf_logits.data(), sizeof(float), VOCAB, fsave) != VOCAB ||
                  fwrite(next_logits.data(), sizeof(float), VOCAB, fsave) != VOCAB)) {
      perror("pfcheck-large write");
      rc = 1;
      break;
    }
    if (fref) {
      std::vector<float> r_pf(VOCAB), r_next(VOCAB);
      if (fread(r_pf.data(), sizeof(float), VOCAB, fref) == VOCAB &&
          fread(r_next.data(), sizeof(float), VOCAB, fref) == VOCAB) {
        auto d1 = dankattn::cli::compare_logits(r_pf.data(), pf_logits.data(), VOCAB);
        auto d2 = dankattn::cli::compare_logits(r_next.data(), next_logits.data(), VOCAB);
        uint32_t r_top1 = uint32_t(std::max_element(r_pf.begin(), r_pf.end()) - r_pf.begin());
        uint32_t r_top2 = uint32_t(std::max_element(r_next.begin(), r_next.end()) - r_next.begin());
        const bool valid = finite(r_pf) && finite(r_next);
        if (!valid) fprintf(stderr, "pfcheck-large n=%zu nonfinite reference logits\n", n);
        const bool exact = valid && !std::memcmp(r_pf.data(), pf_logits.data(), VOCAB * sizeof(float)) &&
                                    !std::memcmp(r_next.data(), next_logits.data(), VOCAB * sizeof(float));
        const bool ok = strict ? exact : valid && top_pf == r_top1 && top_next == r_top2 &&
                                         d1.max_abs < 5e-2f && d2.max_abs < 5e-2f;
        printf("pfcheck-large n=%4zu ref_max_abs=%.3e next_max_abs=%.3e top1=%u/%u next=%u/%u %s%s\n",
               n, d1.max_abs, d2.max_abs, top_pf, r_top1, top_next, r_top2,
               ok ? "PASS" : "FAIL", exact ? " (EXACT)" : "");
        if (!ok) rc = 1;
      } else {
        rc = 1;
        printf("pfcheck-large n=%4zu top1=%u next=%u (no ref entry)\n", n, top_pf, top_next);
      }
    } else {
      printf("pfcheck-large n=%4zu top1=%u next=%u (saved=%d)\n", n, top_pf, top_next, fsave ? 1 : 0);
    }
  }
  if (fsave && fclose(fsave)) {
    perror("pfcheck-large close baseline");
    rc = 1;
  }
  if (strict && !rc && (fgetc(fref) != EOF || ferror(fref))) {
    fprintf(stderr, "pfcheck-large unexpected data or error at end of reference\n");
    rc = 1;
  }
  if (fref && fclose(fref)) {
    perror("pfcheck-large close reference");
    rc = 1;
  }
  return rc;
}

// Compare the exact same prefill boundaries, with and without intervening
// generation. A single cold prefill can change floating point reduction order.
static int resume_check(Model& m) {
  Tokens ids(8192);
  for (size_t i=0; i<ids.size(); ++i) ids[i]=1000+i;
  const size_t slots = m.prompt_slots();
  if (!slots) mtl::die("resumecheck requires DANKATTN_NC_RESUME=1 and wired headroom");
  for (bool spec : {false,true}) for (size_t n : {16,17,2048,2049,8192}) {
    auto prefix = Rows(ids).first(n);
    struct Turn {
      size_t parent;
      Tokens suffix;
      std::vector<float> logits;
      Tokens drafts;
    };
    // Parent zero is the root. Return to the abandoned branch after S2:
    // even though its tokens match again, S1's KV rows have been overwritten.
    std::vector<Turn> turns;
    turns.push_back({0,{1111,2222,3333},{},{}});
    if (slots>1) {
      turns.push_back({0,{4444,5555,6666},{},{}});
      turns.push_back({0,{1111,2222,3333,7777},{},{}});
      if (n==17) {
        for (size_t i=0; i<slots; ++i)
          turns.push_back({turns.size(),{uint32_t(8000+i)},{},{}});
        // Branch from the penultimate turn after eviction, then from the root.
        if (slots>=3) turns.push_back({turns.size()-1,{9000},{},{}});
        turns.push_back({0,{9999},{},{}});
      }
    }
    // Build uninterrupted references before starting the shared KV lineage.
    std::vector<Tokens> prompts{Tokens(prefix.begin(),prefix.end())};
    for (auto& turn : turns) {
      Decoder ref(m,spec);
      ref.feed(prefix);
      std::vector<size_t> path;
      for (size_t i=turn.parent; i; i=turns[i-1].parent) path.push_back(i);
      for (auto i=path.rbegin(); i!=path.rend(); ++i) ref.feed(turns[*i-1].suffix);
      ref.feed(turn.suffix);
      prompts.push_back(ref.history);
      turn.logits.assign(m.row(0),m.row(turn.suffix.size()));
      turn.drafts = ref.catch_up(1234,3);
    }
    Decoder trial(m,spec,true);
    const auto last = trial.feed(prefix);
    const auto winner = trial.winners[last];
    const auto pending = trial.pending;
    const auto shifted = m.mtp_pos;
    std::vector<float> final_logits(m.row(last),m.row(last+1));
    m.save_prompt(prefix,trial.pending,spec);
    // Force partial commits and overwrite scratch, GDP and both KV tails.
    uint32_t anchor = 55555;
    for (int i=0; i<6; ++i)
      trial.round(anchor,4,[&](uint32_t,uint32_t){ return 55556u+i; },
                  [](uint32_t){ return false; });
    // Retry after decode, then retry the re-saved boundary in greedy mode.
    // The extension below must still consume every pending hidden row.
    for (bool greedy : {false,true}) {
      Decoder retry(m,spec,greedy,prefix);
      if (m.pos!=n || retry.history!=prompts.front() || retry.pending!=pending ||
          m.mtp_pos!=shifted) mtl::die("wrong exact resume state");
      auto row = retry.feed(prefix.subspan(m.pos));
      if (row || memcmp(final_logits.data(),m.row(0),VOCAB*sizeof(float)))
        mtl::die("exact resume logit mismatch");
      if (greedy && (retry.winners.size()!=1 || retry.winners[0]!=winner))
        mtl::die("exact resume greedy mismatch");
      m.save_prompt(prefix,retry.pending,spec);
    }
    for (size_t i=0; i<turns.size(); ++i) {
      auto& turn = turns[i];
      auto& next = prompts[i+1];
      Decoder restored(m,spec,false,next);
      if (m.pos!=prompts[turn.parent].size() || restored.history!=prompts[turn.parent])
        mtl::die("wrong resume boundary");
      restored.feed(turn.suffix);
      if (m.pos!=next.size() || restored.history!=next) mtl::die("bad resume position");
      m.save_prompt(next,restored.pending,spec);
      if (memcmp(turn.logits.data(),m.row(0),turn.logits.size()*sizeof(float)))
        mtl::die("resume logit mismatch");
      if (restored.catch_up(1234,3)!=turn.drafts) mtl::die("resume draft mismatch");
    }
    Tokens cold{42,43};
    Decoder mismatch(m,spec,false,cold);
    if (m.pos || m.resume_prompt(prompts.back(),spec)) mtl::die("stale resume after miss");
    printf("resumecheck n=%zu spec=%d PASS\n",n,spec);
  }
#ifdef __OBJC__
  // Compare with uninterrupted decode, including a stop during verification
  // and a length stop that needs the final emitted anchor committed.
  if (!m.lineages.empty()) for (bool spec : {false,true}) for (bool length : {false,true}) {
    const auto root=Rows(ids).first(17);
    const Tokens suffix{EOS,777,888};
    m.reset();
    m.select_lineage(root,spec,32);
    Decoder live(m,spec,false,root);
    live.feed(root);
    m.save_prompt(root,live.pending,spec);
    uint32_t anchor=55555;
    for (uint32_t i=0;i<4;++i)
      live.round(anchor,4,[&](uint32_t,uint32_t){ return 55556u+i; },
                 [&](uint32_t){ return i==3; });
    if (length) live.feed(Rows(&anchor,1));
    auto committed=live.history;
    if (committed.size()<=root.size() || committed.size()!=m.pos)
      mtl::die("bad assistant history");
    const auto last=live.pending-1;
    std::vector<float> raw(m.row(last),m.row(last+1));
    m.save_assistant(committed,live.pending,spec);
    live.feed(suffix);
    std::vector<float> expected(m.row(0),m.row(suffix.size()));
    auto drafts=live.catch_up(1234,3);

    if (m.lineages.size()>1) {
      const Tokens side{42u+2u*spec+length};
      m.select_lineage(side,spec,0);
      if (!m.active) mtl::die("side request evicted primary");
      Decoder helper(m,spec,false,side);
      if (m.pos) mtl::die("unexpected side hit");
      helper.feed(side);
      m.save_prompt(side,helper.pending,spec);
    }
    auto next=committed;
    if (length) next.insert(next.end(),suffix.begin(),suffix.end());
    m.select_lineage(next,spec,8);
    Decoder resumed(m,spec,false,next);
    if (!m.cache_generated_rows(0)) {
      // Decode-only output rows must be recomputed as base input next turn.
      if (m.active || m.pos!=root.size() || !std::equal(root.begin(),root.end(),resumed.history.begin(),resumed.history.end()))
        mtl::die("decode-only assistant reused non-base rows");
      printf("resumecheck base prompt retained spec=%d length=%d lineages=%zu PASS\n",
             spec,length,m.lineages.size());
      continue;
    }
    if (m.active || resumed.history!=committed || m.pos!=committed.size())
      mtl::die("missed assistant boundary");
    if (!length && memcmp(raw.data(),m.row(0),VOCAB*sizeof(float)))
      mtl::die("assistant exact retry logit mismatch");
    resumed.feed(suffix);
    if (memcmp(expected.data(),m.row(0),expected.size()*sizeof(float)) ||
        resumed.catch_up(1234,3)!=drafts) mtl::die("assistant continuation mismatch");
    printf("resumecheck assistant spec=%d length=%d lineages=%zu PASS\n",
           spec,length,m.lineages.size());
  }
#endif
  return 0;
}

// Each sweep starts from position zero. The last verification temporarily
// needs the whole chunk, including the suffix that will be rejected.
struct PrefixSweep {
  uint32_t width, min_keep, max_keep, rounds;

  constexpr uint32_t keep(uint32_t round) const {
    return min_keep + round % (max_keep - min_keep + 1);
  }
  constexpr uint32_t capacity() const {
    uint32_t pos = 0;
    for (uint32_t r = 1; r < rounds; ++r) pos += keep(r - 1);
    return pos + width;
  }
};
static constexpr PrefixSweep prefix_sweeps[] = {
  {MAX_MTP_DEPTH + 1, 1, MAX_MTP_DEPTH, 3 * MAX_MTP_DEPTH + 1}, // direct prefix banks
  {MAXM, MAX_MTP_DEPTH + 1, MAXM - 1, MAXM - 1 - MAX_MTP_DEPTH}, // compact GDP tape
};
static constexpr uint32_t prefix_capacity() {
  uint32_t cap = 0;
  for (const auto& sweep : prefix_sweeps) cap = std::max(cap, sweep.capacity());
  return cap;
}

// Compare a chain of partial commits with the same tokens fed directly.
// Poison the rejected suffix so stale convolution, KV or hidden rows show up
// on the next step. Each keep length starts at all three ring offsets.
static int prefix_check(Model& m, Tokens ids) {
  for (const auto& sweep : prefix_sweeps) {
    std::vector<float> reference;
    Tokens drafts;
    for (bool verify : {false, true}) {
      m.reset();
      size_t offset = 0;
      for (uint32_t round = 0; round < sweep.rounds; ++round) {
        uint32_t keep = sweep.keep(round);
        Tokens chunk;
        for (uint32_t i = 0; i < keep; ++i) chunk.push_back(ids[(m.pos+i)%ids.size()]);
        if (verify) {
          m.save();
          chunk.resize(sweep.width, 1000 + round);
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
  }
  puts("prefixcheck PASS");
  return 0;
}

static int generate(Model& m, Rows ids, uint32_t n, const std::string& mode) {
  const bool t1 = mode == "spec_t1" || mode == "bench_t1";
  const bool spec_mode = mode == "spec" || mode == "spec_t1";
  const uint64_t t1_seed = getenv("DANKATTN_NC_T1_SEED") ? strtoull(getenv("DANKATTN_NC_T1_SEED"), nullptr, 10) : 42ull;
  Decoder dec(m, spec_mode, !t1);
  if (t1 && spec_mode && nc_opt_in("DANKATTN_NC_DRAFT_GUMBEL"))
    dec.draft_rng = DraftRng{true, 1.0f, 0.005f, t1_seed, 0};
  m.profile = mode == "pprof";
  auto start = dankattn::host_now();
  auto r = dec.feed(ids);
  auto sampler = [&](uint32_t i, uint32_t pos) {
    if (!t1) return dec.winners[i];
    const auto tok = nemochonk::sample_min_p<VOCAB>(m.row(i), 1.0f, 0.005f, t1_seed, pos);
    return tok == UINT32_MAX ? 0u : tok;
  };
  uint32_t anchor = sampler(r, m.pos), count = 0;
  double prefill_gpu_ms = m.gpu_ms;
  auto mid = dankattn::host_now();
  m.profile = mode == "dprof";
  auto emit = [&](uint32_t t) {
    if (t == EOS && mode != "bench" && mode != "dprof" && !t1) return true;
    if (mode == "gen" || dec.verifying() || t1) printf("%s%u", count ? " " : "", t);
    return ++count >= n;
  };
  if (mode != "pprof" && n && !emit(anchor)) {
    if (dec.verifying()) {
      while (!dec.round(anchor, n-count-1, sampler, emit)) {}
    } else if (t1) {
      do {
        m.step(Rows(&anchor,1), true);
        anchor = sampler(0, m.pos);
      } while (!emit(anchor));
    } else {
      // AR needs neither proposal allocation nor a growing lookup history.
      do {
        anchor = m.step_greedy(Rows(&anchor,1))[0];
      } while (!emit(anchor));
    }
  }
  if (mode == "gen" || dec.verifying() || t1) puts("");
  double dt = dankattn::host_now() - mid;
  fprintf(stderr, "prefill %zu %.2f tok/s decode %u %.2f tok/s gpu %.2f ms\n",
          ids.size(), ids.size()/(mid-start), count, dt && count ? (count-1)/dt : 0, m.gpu_ms);
  if (count > 1)
    fprintf(stderr, "decode tokens %u wall %.2f ms gpu %.2f ms\n", count-1, dt*1000, m.gpu_ms-prefill_gpu_ms);
  if (dec.verifying()) {
    fprintf(stderr, "spec %s rounds %u accepted %u/%u (%.2f%%) depth %u lookup rounds %u proposed %u\n",
            m.has_mtp && dec.speculate?"mtp":"lookup",
            dec.rounds, dec.accepted, dec.proposed, 100.*dec.accepted/std::max(1u,dec.proposed),
            m.has_mtp && dec.speculate ? dec.mtp_depth : 0, dec.lookup_rounds, dec.lookup_tokens);
    fprintf(stderr, "policy %s AR %u MTP depths 1..4 %u %u %u %u lookup accepted %u "
                    "prefix selections %u replays %u draft %.2f verify %.2f recovery %.2f ms\n",
            dec.policy.enabled ? "adaptive" : "fixed", dec.by_depth[0], dec.by_depth[1],
            dec.by_depth[2], dec.by_depth[3], dec.by_depth[4], dec.policy.lookup_accepted,
            dec.prefix_selections, dec.replays, dec.draft_ms, dec.verify_ms, dec.replay_ms);
    fprintf(stderr, "mtp_detail prop %u %u %u %u reach %u %u %u %u acc %u %u %u %u "
                    "lookup prop %u reach %u acc %u singleton %u blocked %u\n",
            dec.mtp_prop[1], dec.mtp_prop[2], dec.mtp_prop[3], dec.mtp_prop[4],
            dec.mtp_reach[1], dec.mtp_reach[2], dec.mtp_reach[3], dec.mtp_reach[4],
            dec.mtp_acc[1], dec.mtp_acc[2], dec.mtp_acc[3], dec.mtp_acc[4],
            dec.lookup_proposed, dec.lookup_reached, dec.lookup_acc,
            dec.singleton_rounds, dec.blocked_rounds);
    fprintf(stderr, "verify_m");
    for (uint32_t mm = 1; mm <= MAXM; ++mm)
      if (dec.verify_cnt_by_m[mm])
        fprintf(stderr, " %u:%u:%.3f", mm, dec.verify_cnt_by_m[mm],
                dec.verify_ms_by_m[mm] / dec.verify_cnt_by_m[mm]);
    fprintf(stderr, "\ndraft_k");
    for (uint32_t kk = 0; kk <= MAX_MTP_DEPTH; ++kk)
      if (dec.draft_cnt_by_k[kk])
        fprintf(stderr, " %u:%u:%.3f", kk, dec.draft_cnt_by_k[kk],
                dec.draft_ms_by_k[kk] / dec.draft_cnt_by_k[kk]);
    fprintf(stderr, "\n");
  }
  if (dec.fourth_margin > 0)
    fprintf(stderr,"fourth margin %.4g eligible %u drafted %u accepted %u\n",
            dec.fourth_margin,dec.gate_trials,dec.gate_drafts,dec.gate_accepted);
  for (auto& [op,ms] : m.timings) fprintf(stderr,"%30s %.4f ms\n",op.c_str(),ms);
  return 0;
}

// Verify batched step_lanes() bit-for-bit against isolated M=1 serial runs
// across both dense (pos < 2048) and sparse (pos >= 2048) contexts.
static int lane_check(Model& m) {
  const uint32_t L = m.lane_count();
  if (L < 2) mtl::die("lanecheck requires DANKATTN_NC_LANES >= 2");
  auto run_case = [&](const char* label, std::vector<uint32_t> lengths, uint32_t steps) -> int {
    const uint32_t B = uint32_t(lengths.size());
    std::vector<Tokens> prompts(B), next_toks(B);
    for (uint32_t b = 0; b < B; ++b) {
      prompts[b].resize(lengths[b]);
      for (uint32_t i = 0; i < lengths[b]; ++i)
        prompts[b][i] = uint32_t(1000 + ((b + 1) * 997 + i * 131) % 30000);
      next_toks[b].resize(steps);
      for (uint32_t s = 0; s < steps; ++s)
        next_toks[b][s] = uint32_t(5000 + b * 313 + s * 71);
    }
    // Reference: isolated M=1 runs on lane 0.
    std::vector<std::vector<float>> ref(B * steps);
    for (uint32_t b = 0; b < B; ++b) {
      m.reset_lane(0);
      Decoder d(m, false, false);
      d.feed(prompts[b]);
      for (uint32_t s = 0; s < steps; ++s) {
        m.step(Rows(&next_toks[b][s], 1), true, false);
        ref[b * steps + s].assign(m.row(0), m.row(1));
      }
    }
    // Batched: prefill each lane independently, then step_lanes() together.
    std::vector<uint32_t> lane_ids(B);
    for (uint32_t b = 0; b < B; ++b) {
      lane_ids[b] = b;
      m.reset_lane(b);
      Decoder d(m, false, false);
      d.feed(prompts[b]);
    }
    float worst = 0;
    bool different = false;
    for (uint32_t s = 0; s < steps; ++s) {
      Tokens batch(B);
      for (uint32_t b = 0; b < B; ++b) batch[b] = next_toks[b][s];
      auto winners = m.step_lanes(lane_ids, batch, true);
      for (uint32_t b = 0; b < B; ++b) {
        auto diff = dankattn::cli::compare_logits(ref[b * steps + s].data(), m.row(b), VOCAB);
        different |= diff.n_diff || memcmp(ref[b * steps + s].data(), m.row(b), VOCAB * sizeof(float));
        worst = std::max(worst, diff.max_abs);
        uint32_t ref_top = uint32_t(std::max_element(ref[b * steps + s].begin(), ref[b * steps + s].end()) -
                                    ref[b * steps + s].begin());
        if (winners[b] != ref_top) different = true;
      }
    }
    printf("lanecheck %-14s B=%u steps=%u max_abs=%.3e %s\n",
           label, B, steps, worst, different ? "FAIL" : "PASS");
    return different ? 1 : 0;
  };
  int rc = 0;
  rc |= run_case("short-2", {16, 24}, 4);
  if (L >= 4) rc |= run_case("short-4", {8, 17, 33, 64}, 4);
  if (L >= 7) rc |= run_case("short-7", std::vector<uint32_t>(7, 32), 2);
  if (L >= 8) rc |= run_case("short-8", {8, 12, 16, 20, 24, 28, 32, 40}, 3);
  if (L >= 9) rc |= run_case("short-9", std::vector<uint32_t>(9, 32), 2);
  if (L >= 11) rc |= run_case("short-11", std::vector<uint32_t>(11, 32), 2);
  if (L >= 13) rc |= run_case("short-13", std::vector<uint32_t>(13, 32), 3);
  if (L >= 14) rc |= run_case("short-14", std::vector<uint32_t>(14, 32), 2);
  if (L >= 15) rc |= run_case("short-15", std::vector<uint32_t>(15, 32), 2);
  if (m.lane_capacity(0) >= 2100 && m.lane_capacity(1) >= 2100)
    rc |= run_case("mixed-sparse", {2052, 64}, 3);
  if (L >= 4 && m.lane_capacity(1) >= 2100)
    rc |= run_case("sparse-4", {2048, 2049, 2060, 128}, 3);
  if (L >= 8 && m.lane_capacity(1) >= 2100)
    rc |= run_case("sparse-8", {2048, 2049, 2060, 128, 2100, 64, 2055, 32}, 2);
  return rc;
}

// Benchmark batched AR decode across B independent lanes at context ctx.
static int lane_bench(Model& m, uint32_t B, uint32_t ctx, uint32_t steps) {
  if (B < 1 || B > m.lane_count()) mtl::die("lanebench B exceeds allocated DANKATTN_NC_LANES");
  std::vector<uint32_t> lane_ids(B);
  Tokens cur(B);
  for (uint32_t b = 0; b < B; ++b) {
    if (ctx + steps + 2 > m.lane_capacity(b)) mtl::die("lanebench ctx+steps exceeds lane capacity");
    lane_ids[b] = b;
    m.reset_lane(b);
    Tokens prompt(ctx);
    for (uint32_t i = 0; i < ctx; ++i) prompt[i] = uint32_t(1000 + ((b + 1) * 997 + i * 131) % 30000);
    Decoder d(m, false, true);
    uint32_t row = d.feed(prompt);
    cur[b] = d.winners[row];
  }
  // 2 warmup steps before timing.
  for (uint32_t w = 0; w < 2; ++w) {
    auto win = m.step_lanes(lane_ids, cur, true);
    for (uint32_t b = 0; b < B; ++b) cur[b] = win[b];
  }
  const double gpu0 = m.gpu_ms;
  const auto t0 = std::chrono::steady_clock::now();
  for (uint32_t s = 0; s < steps; ++s) {
    auto win = m.step_lanes(lane_ids, cur, true);
    for (uint32_t b = 0; b < B; ++b) cur[b] = win[b];
  }
  const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  const double gpu_ms = m.gpu_ms - gpu0;
  const double agg = (double(B) * steps * 1000.0) / wall_ms;
  printf("lanebench B=%2u ctx=%6u steps=%3u agg=%7.2f tok/s per_lane=%6.2f tok/s wall/step=%6.2f ms gpu/step=%6.2f ms\n",
         B, ctx, steps, agg, agg / B, wall_ms / steps, gpu_ms / steps);
  return 0;
}

// Verify shared-prefix forking bit-for-bit against cold prefill and benchmark 8-agent swarm TTFT.
static int swarm_check(Model& m, uint32_t B, uint32_t prefix_len, uint32_t suffix_len) {
  if (B < 2 || B > m.lane_count()) mtl::die("swarmcheck requires DANKATTN_NC_LANES >= B");
  Tokens prefix(prefix_len);
  for (uint32_t i = 0; i < prefix_len; ++i) prefix[i] = uint32_t(1000 + (i * 131 + 7) % 30000);
  std::vector<Tokens> prompts(B);
  for (uint32_t b = 0; b < B; ++b) {
    prompts[b] = prefix;
    for (uint32_t j = 0; j < suffix_len; ++j)
      prompts[b].push_back(uint32_t(20000 + b * 503 + j * 17));
  }
  // Reference: cold prefill of lane 1 on lane 0, then 1 decode step.
  m.reset_lane(0);
  Decoder ref_d(m, false, false);
  uint32_t ref_row = ref_d.feed(prompts[1]);
  std::vector<float> ref_logits(m.row(ref_row), m.row(ref_row + 1));

  // Swarm: lane 0 prefills prefix -> save_shared_prefix -> lanes 1..B-1 fork + prefill suffix.
  const auto t0 = std::chrono::steady_clock::now();
  m.reset_lane(0);
  Decoder d0(m, false, false);
  d0.feed(prefix);
  m.save_shared_prefix(0, prefix);
  const auto t_prefix = std::chrono::steady_clock::now();
  d0.feed(Rows(prompts[0]).subspan(prefix_len));
  float worst = 0;
  bool diff_any = false;
  for (uint32_t b = 1; b < B; ++b) {
    m.reset_lane(b);
    uint32_t forked = m.fork_shared_prefix(b, prompts[b]);
    if (forked != prefix_len) mtl::die("swarmcheck expected full prefix fork");
    Decoder db(m, false, false);
    // Reset decoder pos to forked state (Decoder ctor called reset; restore forked state).
    uint32_t f2 = m.fork_shared_prefix(b, prompts[b]);
    (void)f2;
    uint32_t r = db.feed(Rows(prompts[b]).subspan(prefix_len));
    if (b == 1) {
      auto d = dankattn::cli::compare_logits(ref_logits.data(), m.row(r), VOCAB);
      worst = d.max_abs;
      diff_any = d.n_diff || memcmp(ref_logits.data(), m.row(r), VOCAB * sizeof(float));
    }
  }
  const auto t_end = std::chrono::steady_clock::now();
  const double pf_ms = std::chrono::duration<double, std::milli>(t_prefix - t0).count();
  const double total_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
  const double cold_est_ms = pf_ms * B;
  printf("swarmcheck B=%u prefix=%u suffix=%u max_abs=%.3e %s | shared_pf=%.1f ms total_all=%0.1f ms (vs cold_est=%.1f ms, %.2fx)\n",
         B, prefix_len, suffix_len, worst, diff_any ? "FAIL" : "PASS",
         pf_ms, total_ms, cold_est_ms, cold_est_ms / total_ms);
  return diff_any ? 1 : 0;
}

// Verify batched speculation with optional oracle proposals to exercise every prefix.
// produces bit-identical greedy tokens to isolated M=1 AR runs across B lanes.
static int lane_spec_check(Model& m, uint32_t B, uint32_t ctx, uint32_t rounds) {
  if (!m.has_mtp) mtl::die("lanespeccheck requires MTP pack");
  if (B < 2 || B > m.spec_lane_limit()) mtl::die("lanespeccheck B exceeds spec_lane_limit");
  std::vector<Tokens> prompts(B), ref_out(B), spec_out(B);
  for (uint32_t b = 0; b < B; ++b) {
    prompts[b].resize(ctx);
    for (uint32_t i = 0; i < ctx; ++i)
      prompts[b][i] = uint32_t(1000 + ((b + 1) * 997 + i * 131) % 30000);
  }
  const bool trace_drafts = nc_opt_in("DANKATTN_NC_TRACE_DRAFTS");
  const bool oracle = nc_opt_in("DANKATTN_NC_CHECK_PREFIXES");
  for (uint32_t b = 0; b < B; ++b) {
    m.reset_lane(0);
    Decoder d(m, false, true);
    uint32_t row = d.feed(prompts[b]);
    uint32_t tok = d.winners[row];
    ref_out[b].push_back(tok);
    for (uint32_t i = 0; i < rounds * 5; ++i) {
      tok = m.step_greedy(Rows(&tok, 1), false)[0];
      ref_out[b].push_back(tok);
    }
  }
  const auto depth = uint32_t(std::clamp(dankattn::env_i_alias("DANKATTN_NC_LANE_DEPTH",nullptr,1),1,4));
  if (B * 2 > MAXM || !ctx || !rounds) mtl::die("invalid lanespeccheck size");
  std::vector<uint32_t> lane_ids(B);
  std::vector<Tokens> hist(B);
  std::vector<uint32_t> anchors(B), pending(B);
  for (uint32_t b = 0; b < B; ++b) {
    lane_ids[b] = b;
    m.reset_lane(b);
    Decoder d(m, true, true);
    uint32_t row = d.feed(prompts[b]);
    m.capture_lane_hidden(b, 0, d.pending);
    hist[b] = d.history;
    pending[b] = d.pending;
    anchors[b] = d.winners[row];
    spec_out[b].push_back(anchors[b]);
  }
  // Short prompts can leave up to MAXM pending rows per lane. Subsequent
  // rounds keep at most the verification batch width across all lanes.
  if (std::accumulate(pending.begin(), pending.end(), 0u) > MAXM) {
    for (uint32_t b = 0; b < B; ++b) {
      if (pending[b] <= 1) continue;
      m.set_active_lane(b);
      m.compact_lane_hidden(hist[b], pending[b]);
      pending[b] = 1;
    }
  }
  uint32_t tot_proposed = 0, tot_accepted = 0;
  double draft_ms = 0, verify_ms = 0;
  const auto t_start = std::chrono::steady_clock::now();
  for (uint32_t r = 0; r < rounds; ++r) {
    std::vector<Tokens> shifted(B);
    for (uint32_t b = 0; b < B; ++b) {
      shifted[b].assign(hist[b].end() - pending[b] + 1, hist[b].end());
      shifted[b].push_back(anchors[b]);
    }
    const auto td0 = std::chrono::steady_clock::now();
    Tokens widths(B, 2);
    uint32_t rows = 2*B;
    for (uint32_t k=2; k<=depth; ++k)
      for (uint32_t b=0; b<B && rows<MAXM; ++b) { ++widths[(b+r)%B]; ++rows; }
    auto pairs = m.draft_lanes(lane_ids, shifted, anchors, widths);
    if (trace_drafts) {
      fprintf(stderr, "draft %u", r);
      for (auto t : pairs) fprintf(stderr, " %u", t);
      fprintf(stderr, "\n");
    }
    if (oracle) {
      uint32_t base = 0;
      for (uint32_t b = 0; b < B; ++b) {
        const auto accept = (r+b) % widths[b];
        for (uint32_t j = 1; j < widths[b]; ++j) {
          const auto truth = ref_out[b][spec_out[b].size()+j-1];
          pairs[base+j] = j <= accept ? truth : (truth+1) % VOCAB;
        }
        base += widths[b];
      }
    }
    const auto td1 = std::chrono::steady_clock::now();
    draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();
    auto winners = m.step_lanes_v2(lane_ids, pairs, true, widths);
    const auto tv1 = std::chrono::steady_clock::now();
    verify_ms += std::chrono::duration<double, std::milli>(tv1 - td1).count();
    Tokens keeps(B, 0);
    uint32_t offset = 0;
    for (uint32_t b = 0; b < B; ++b) {
      tot_proposed += widths[b]-1;
      for (uint32_t j=0; j<widths[b]; ++j) {
        const auto t = winners[offset+j];
        hist[b].push_back(pairs[offset+j]);
        spec_out[b].push_back(t);
        ++keeps[b];
        anchors[b] = t;
        if (j+1 == widths[b] || t != pairs[offset+j+1]) break;
        ++tot_accepted;
      }
      pending[b] = keeps[b];
      offset += widths[b];
    }
    m.commit_lanes_v2(lane_ids, keeps, widths);
  }
  const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
  bool ok = true;
  for (uint32_t b = 0; b < B; ++b)
    if (!std::equal(spec_out[b].begin(), spec_out[b].end(), ref_out[b].begin())) ok = false;
  const uint32_t tot_committed = rounds * B + tot_accepted;
  const double agg_tps = (double(tot_committed) * 1000.0) / wall_ms;
  printf("lanespeccheck B=%u ctx=%u rounds=%u committed=%u acc=%u/%u (%.1f%%) agg=%.2f tok/s per_lane=%.2f tok/s draft=%.2fms/r verify=%.2fms/r %s\n",
         B, ctx, rounds, tot_committed, tot_accepted, tot_proposed,
         100.0 * tot_accepted / std::max(1u, tot_proposed),
         agg_tps, agg_tps / B, draft_ms / rounds, verify_ms / rounds,
         ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
static int kv_check(const char* pack, uint32_t cap) {
  const char* kv_dir = std::getenv("DANKATTN_NC_KV_DIR");
  if (!kv_dir || !*kv_dir) mtl::die("kvcheck requires DANKATTN_NC_KV_DIR");
  Tokens ids(4113);
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = 1000u + uint32_t((i * 131u + 17u) % 40000u);
  ids[0] = 1;
  bool ok = true;
  for (bool spec : {false, true}) {
    std::vector<float> ref_logits(VOCAB);
    Tokens ref_gen;
    {
      Model m(pack, cap);
      if (m.lane_count() < 2) mtl::die("kvcheck requires paged mode (DANKATTN_NC_LANES>=2)");
      m.set_active_lane(0);
      m.reset();
      // Pass empty prefix to Decoder so reference run genuinely prefills cold.
      Decoder dec(m, spec, true, Rows{});
      uint32_t row = dec.feed(ids);
      m.save_prompt(ids, dec.pending, dec.speculate, true);
      // Repeated save must hit dirty-tracked zero-wear skip.
      m.save_prompt(ids, dec.pending, dec.speculate, true);
      std::memcpy(ref_logits.data(), m.row(row), VOCAB * sizeof(float));
      uint32_t cur = dec.winners[row];
      for (int s = 0; s < 16; ++s) {
        ref_gen.push_back(cur);
        if (s + 1 < 16) {
          m.step(Rows(&cur, 1), true, false);
          cur = uint32_t(std::max_element(m.row(0), m.row(0) + VOCAB) - m.row(0));
        }
      }
    }
    // Full restart: fresh Model with empty RAM pool must restore from SSD bit-for-bit.
    {
      Model m(pack, cap);
      m.set_active_lane(0);
      m.reset();
      const uint32_t pnd = m.resume_prompt(ids, spec);
      const uint32_t reused_pos = m.pos;
      if (!pnd || reused_pos != ids.size()) {
        fprintf(stderr, "kvcheck spec=%d FAIL: expected pos=%zu got pos=%u pnd=%u\n",
                int(spec), ids.size(), reused_pos, pnd);
        ok = false;
        continue;
      }
      auto winners = m.restored_greedy();
      float max_abs = 0.0f;
      const float* got = m.row(pnd - 1);
      for (uint32_t v = 0; v < VOCAB; ++v)
        max_abs = std::max(max_abs, std::fabs(got[v] - ref_logits[v]));
      uint32_t cur = winners[pnd - 1];
      Tokens got_gen;
      for (int s = 0; s < 16; ++s) {
        got_gen.push_back(cur);
        if (s + 1 < 16) {
          m.step(Rows(&cur, 1), true, false);
          cur = uint32_t(std::max_element(m.row(0), m.row(0) + VOCAB) - m.row(0));
        }
      }
      const bool match = (max_abs == 0.0f) && (got_gen == ref_gen);
      printf("kvcheck spec=%d len=%zu reused=%u max_abs=%.3e gen_match=%d %s\n",
             int(spec), ids.size(), reused_pos, max_abs, int(got_gen == ref_gen), match ? "PASS" : "FAIL");
      if (!match) ok = false;
    }
  }
  return ok ? 0 : 1;
}
} // namespace nemochonk

#include "../core/cache_crypto.h"
int main(int argc, char** argv) {
  dankattn::crypto::disable_core_dumps();
  using namespace nemochonk;
  @autoreleasepool {
    if (argc < 3) mtl::die("usage: dankattn-nemochonk PACK MODE [ids.bin|tokens.json] [count|out.safetensors]");
    std::string mode = argv[2];
    uint32_t cap = dankattn::env_u_alias("DANKATTN_CAP","NEMOCHONK_CAP",0);
    if (mode == "serve") {
      Model m(argv[1], cap ? cap : MAX_CTX, true);
      return serve(m);
    }
    if (mode == "resumecheck") {
      if (cap && cap < 8256) mtl::die("insufficient resumecheck CAP");
      Model m(argv[1],cap ? cap : 8256);
      if (m.lane_count() != 1) mtl::die("resumecheck requires DANKATTN_NC_LANES=1");
      return resume_check(m);
    }
    if (mode == "pfcheck-large") {
      uint32_t req = std::max<uint32_t>(2100, PFM + 16);
      if (cap && cap < req) mtl::die("insufficient pfcheck-large CAP");
      Model m(argv[1], cap ? cap : req);
      return pfcheck_large(m);
    }
    if (mode == "lanecheck") {
      Model m(argv[1], cap ? cap : 4096);
      return lane_check(m);
    }
    if (mode == "kvcheck") {
      return kv_check(argv[1], cap ? cap : 8192);
    }
    if (mode == "lanebench") {
      uint32_t B = argc > 3 ? uint32_t(atoi(argv[3])) : 4;
      uint32_t ctx = argc > 4 ? uint32_t(atoi(argv[4])) : 1024;
      uint32_t steps = argc > 5 ? uint32_t(atoi(argv[5])) : 32;
      uint32_t req = std::max<uint32_t>(ctx + steps + 16, 1024);
      Model m(argv[1], cap ? cap : req);
      return lane_bench(m, B, ctx, steps);
    }
    if (mode == "swarmcheck") {
      uint32_t B = argc > 3 ? uint32_t(atoi(argv[3])) : 8;
      uint32_t plen = argc > 4 ? uint32_t(atoi(argv[4])) : 8192;
      uint32_t slen = argc > 5 ? uint32_t(atoi(argv[5])) : 64;
      uint32_t req = std::max<uint32_t>(plen + slen + 64, 2048);
      Model m(argv[1], cap ? cap : req);
      return swarm_check(m, B, plen, slen);
    }
    if (mode == "lanespeccheck") {
      uint32_t B = argc > 3 ? uint32_t(atoi(argv[3])) : 2;
      uint32_t ctx = argc > 4 ? uint32_t(atoi(argv[4])) : 1024;
      uint32_t rounds = argc > 5 ? uint32_t(atoi(argv[5])) : 16;
      uint32_t req = std::max<uint32_t>(ctx + rounds * 5 + 64, 2048);
      Model m(argv[1], cap ? cap : req);
      return lane_spec_check(m, B, ctx, rounds);
    }
    bool test = mode == "prefixcheck" || mode == "vtest" || mode == "pfcheck";
    bool fixture = mode == "dump-fixtures";
    bool mtpaudit = mode == "mtpaudit";
    if (!fixture && !test && !mtpaudit && mode != "gen" && mode != "spec" && mode != "bench" &&
        mode != "spec_t1" && mode != "bench_t1" &&
        mode != "dprof" && mode != "pprof") mtl::die("unknown mode");
    if (fixture && argc < 5) mtl::die("dump-fixtures requires tokens.json and output path");
    Tokens ids = argc >= 4 ? read_tokens(argv[3]) : Tokens{1,1000,1001};
    if (ids.empty() || ids.size() > MAX_CTX || *std::max_element(ids.begin(),ids.end()) >= VOCAB)
      mtl::die("bad prompt");
    uint64_t n = 0;
    if (!test && !fixture && !mtpaudit && mode != "pprof") {
      n = 32;
      if (argc > 4) {
        const char* end = argv[4] + strlen(argv[4]);
        auto parsed = std::from_chars(argv[4], end, n);
        if (parsed.ec != std::errc{} || parsed.ptr != end) mtl::die("invalid token count");
      }
    }
    if (n > MAX_CTX || n + ids.size() > MAX_CTX) mtl::die("context overflow");
    if (mode == "prefixcheck") {
      constexpr uint32_t required = prefix_capacity();
      if (cap && cap < required) mtl::die("insufficient prefixcheck CAP");
      Model m(argv[1],cap ? cap : required);
      return prefix_check(m,ids);
    }
    if (!cap) cap = std::max<uint32_t>(MAXM, uint32_t(ids.size()+n+(mtpaudit ? MAX_MTP_DEPTH+1 : 0)));
    if (cap < ids.size()+n || (test && cap < MAXM)) mtl::die("insufficient CAP");
    Model m(argv[1],cap);
    if (test) return check(m,ids,mode=="pfcheck");
    if (fixture) return dump(m,ids,argv[4]);
    if (mtpaudit) {
      Decoder dec(m, true, true);
      auto r = dec.feed(ids);
      uint32_t anchor = dec.winners[r];
      auto drafts = dec.catch_up(anchor, MTP_DEPTH);
      printf("sampled %u drafts", anchor);
      for (uint32_t d : drafts) printf(" %u", d);
      puts("");
      return 0;
    }
    return generate(m,ids,uint32_t(n),mode);
  }
}
