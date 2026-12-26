#include "engine/nemochonk/min_p.h"
#include "engine/nemochonk/checkpoint_pages.h"
// CPU harness. The Python test supplies the production request, draft and image functions.
#include "engine/core/proto.h"
#include "engine/lookup.h"
#include "engine/nemochonk/config.h"
#include "engine/nemochonk/pack_format.h"
#include "engine/nemochonk/kernel_args.h"
#include "engine/nemochonk/vision.h"
#include "engine/nemochonk/policy.h"
#include "engine/nemochonk/lane_policy.h"
#include <bit>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <thread>
#include <unistd.h>

namespace mtl { [[noreturn]] void die(const char*) { std::abort(); } }

namespace dankattn {
#include "decoder_env.inc"
struct GpuSampler {};
namespace sched {
using Req = proto::Request;
struct Inbox {
  bool expect_error=false;
  void forget(uint32_t) { assert(expect_error); expect_error=false; }
  struct Ctrl { bool jump; std::vector<uint32_t> ids; };
  std::vector<Ctrl> controls;
  size_t consumed=0;
  bool pop_ctrl(uint32_t, std::atomic<bool>&, bool& jump, std::vector<uint32_t>& ids) {
    const auto& ctrl=controls.at(consumed++);
    jump=ctrl.jump;
    ids=ctrl.ids;
    return true;
  }
  uint32_t generated = 0, accepted = 0, reused = 0;
};
bool is_stop_token(uint32_t eos, Req& q, uint32_t t) {
  return t == eos || std::find(q.stops.begin(), q.stops.end(), t) != q.stops.end();
}
std::vector<uint32_t> samples, sampled;
std::vector<off_t> visible_bytes;
uint32_t sample_row_exact(Req& q, GpuSampler&, int, int, size_t offset, uint32_t vocab,
                          std::vector<uint32_t>* mask, float, uint32_t pos, float& lp, auto&, int*) {
  assert(!q.cancel && offset < size_t(nemochonk::MAXM)*vocab*4);
  if (!visible_bytes.empty())
    assert(lseek(STDOUT_FILENO,0,SEEK_CUR)==visible_bytes.at(pos-q.ids.size()));
  lp=0;
  auto t=samples.at(pos - q.ids.size());
  if (mask) {
    assert(mask->size()==1 && mask->front()==t);
    sampled.push_back(pos);
  }
  return t;
}
void finish_request(Inbox& in, Req&, int reused, uint32_t count, uint32_t, uint32_t accepted, auto...) {
  in.reused = reused;
  in.generated = count;
  in.accepted = accepted;
}
}
}

namespace nemochonk {
using std::string;
using Tokens = std::vector<uint32_t>;
using Rows = std::span<const uint32_t>;
struct NcVision {};
std::vector<float> nc_vision_encode_images(const NcVision&, const std::vector<NcImage>& images, string*) {
  return std::vector<float>(images[0].height/28 * (images[0].width/28) * D);
}
struct DraftRng {
  bool enabled = false;
  float temp = 0.0f;
  float min_p = 0.005f;
  uint64_t seed = 0;
  uint32_t pos = 0;
};
struct Model {
  int C=0, logits=0, gpu=0;
  uint32_t cap=MAX_CTX, pos=0, mtp_pos=0, saved_pos=0, saved_mtp=0, replays=0, draft_token=100;
  uint32_t ng=N_GDP, read_base=0, write_base=0, saved_base=0;
  uint32_t banks=2+NC_GDP_PREFIXES, prefixes=0;
  bool has_mtp=true;
  std::atomic<bool>* cancel=nullptr;
  bool cancel_prefill=false;
  struct {
    Tokens image_positions;
    std::vector<float> embeddings;
  } slot;
  std::shared_ptr<NcVision> vision;
  Model* impl=this;
  string images(Rows, const std::vector<dankattn::proto::VisImg>&, const std::atomic<bool>* = nullptr);
  Tokens hidden_ids, shifted;
  struct Prompt {
    Tokens ids, data;
    std::vector<float> logits;
    uint32_t pending=0, mtp_pos=0, adapter=0;
    bool speculative=false;
  };
  std::vector<Prompt> prompts;
  uint32_t adapter = 0;
  uint32_t prompt_adapter(uint32_t lane) const { assert(!lane); return adapter; }
  size_t prompt_slots() const;
  void discard_prompt();
  // Single-lane CPU model. The Metal checks exercise paged resume and lane state.
  struct Lane { uint32_t gdp_base = 0; uint64_t last_used = 0; };
  std::array<Lane,1> lanes{};
  uint32_t active_lane = 0;
  uint64_t clock_tick = 0;
  std::vector<Prompt>& lane_prompts(uint32_t lane) { assert(!lane); return prompts; }
  void sync_active_to_lane() {}
  void ensure_lane_pages(uint32_t lane, uint32_t end) { assert(!lane && end <= cap); }
  void save_prompt(Rows, uint32_t, bool, bool = true);
  uint32_t resume_prompt(Rows, bool);
  Rows restored_greedy();
  void copy_prompt(Prompt& prompt, bool restore, bool with_logits) {
    if (with_logits) {
      if (restore) {
        last_logit_row=0;
        std::copy(prompt.logits.begin(),prompt.logits.end(),scores.begin());
      } else prompt.logits.assign(row(last_logit_row),row(last_logit_row+1));
    }
    // Stand in for GPU hidden rows and the visible part of the draft cache.
    if (restore) {
      hidden_ids=prompt.data;
      shifted.resize(prompt.mtp_pos);
    } else prompt.data=hidden_ids;
  }
  void reset() {
    shortlist_reset();
    discard_prompt();
    pos=mtp_pos=replays=read_base=write_base=prefixes=0;
    slot={};
    shifted.clear();
    hidden_ids.clear();
  }
  void save();
  void restore();
  bool select_prefix(uint32_t keep);
  // A rolling prefix hash stands in for shared target KV in resume_check.
  Tokens hashes;
  std::vector<float> scores;
  size_t last_logit_row=0, forwards=0;
  const float* row(size_t r) const { return scores.data()+r*VOCAB; }
  void step(Rows ids, bool logits=true, bool prefill=false) {
    ++forwards;
    assert(!ids.empty() && ids.size() <= (logits ? MAXM : PFM));
    assert(pos+ids.size() <= cap);
    prefixes=!prefill && banks>2 && read_base!=write_base && ids.size()<=NC_GDP_PREFIXES+1
             ? uint32_t(ids.size()-1) : 0;
    if (logits && !prompts.empty()) {
      scores.resize(MAXM*VOCAB);
      last_logit_row=ids.size()-1;
    }
    if (!hashes.empty()) {
      for (size_t i=0; i<ids.size(); ++i) {
        hashes[pos+i+1]=hashes[pos+i]*31+ids[i];
        if (logits) {
          auto* out=scores.data()+i*VOCAB;
          std::fill_n(out,VOCAB,0.f);
          out[ids[i]+1]=1.f;
          out[VOCAB-1]=std::bit_cast<float>(0x3e000000u | (hashes[pos+i+1]&0x7fffffu));
        }
      }
    }
    hidden_ids.assign(ids.begin(),ids.end());
    read_base=write_base;
    if (!logits && !prefill) ++replays; // replay after rollback
    pos+=ids.size();
    if (cancel && prefill==cancel_prefill) *cancel=true;
  }
  void step_prefill_with_mtp(Rows, uint32_t);
  void forward(Rows ids, bool logits, bool prefill, std::nullptr_t, uint32_t lookahead) {
    assert(prefill && !logits);
    step(ids,logits,prefill);
    std::copy(ids.begin()+1,ids.end(),input);
    input[ids.size()-1]=lookahead;
    begin(ids.size());
    mtp(Buffer{input},Buffer{&hidden},mtp_pos,true);
    mtp_pos+=M;
    M=0; // Shares the target completion, no standalone draft wait.
  }
  uint32_t winners[MAXM];
  Rows step_greedy(Rows ids, bool prefill=false) {
    step(ids,true,prefill);
    for (size_t i=0; i<ids.size(); ++i) winners[i]=(ids[i]+1)%VOCAB;
    return Rows(winners,ids.size());
  }
  Tokens draft_multi(Rows ids, uint32_t depth, float margin=0, DraftRng rng={});

  // Stand in for the encoder while running the production draft_multi loop.
  struct Buffer { uint32_t* contents; };
  Buffer shortlist_ids{};
  uint32_t shortlist_prefix=0, shortlist_count=0;
  std::vector<uint8_t> shortlist_seen;
  void shortlist_reset();
  void shortlist_add(Rows);
  struct Raw { Buffer b; size_t off=0, bytes=0; };
  uint32_t input[PFM], output[MAXM], hidden, draft_hidden;
  uint32_t M=0, waits=0, predictions=0, last_rows=0, next=0;
  bool chain=false, cache_pass=false;
  Buffer tmp(std::string_view key, size_t bytes=0) {
    if (key=="greedy_tokens") return {winners};
    if (key=="ids") return {input};
    if (key=="hidden") return {&hidden};
    if (key=="draft_hidden") return {&draft_hidden};
    assert(key=="draft_tokens" && bytes==sizeof(output));
    return {output};
  }
  float gaps[3]={3,3,3};
  void begin(uint32_t rows) {
    if (mtp_pos==pos && predictions==3) {
      assert(!M && rows==1);
      M=1;
      return;
    }
    assert(!M && mtp_pos+rows==pos);
    M=rows;
    predictions=0;
  }
  void mtp(Buffer ids, Buffer h, uint32_t start, bool cache_only) {
    cache_pass=cache_only;
    assert(ids.contents==input && h.contents==&hidden && start==mtp_pos);
    // Each catch-up must pair the last target hidden prefix with the
    // following labels. No rejected positions or overwritten rows.
    assert(M<=hidden_ids.size() && shifted.size()==start);
    for (uint32_t i=0;i<M;++i) {
      if (!shifted.empty()) assert(shifted.back()==hidden_ids[i]);
      shifted.push_back(input[i]);
    }
    next=input[M-1]+1;
    if (!hashes.empty() && !cache_only)
      for (auto t : shifted) next=(next*31+t)%(VOCAB-MAX_MTP_DEPTH);
    last_rows=M;
  }
  void mtp(Raw ids, Raw h, uint32_t start, bool cache_only=false) {
    if (ids.b.contents==input && h.b.contents==&hidden) {
      cache_pass=cache_only;
      assert(shifted.size()==start);
      const uint32_t off = uint32_t(ids.off / sizeof(uint32_t));
      assert(off + M <= hidden_ids.size());
      for (uint32_t i=0;i<M;++i) {
        if (!shifted.empty()) assert(shifted.back()==hidden_ids[off+i]);
        shifted.push_back(input[off+i]);
      }
      next=input[off+M-1]+1;
      if (!hashes.empty() && !cache_only)
        for (auto t : shifted) next=(next*31+t)%(VOCAB-MAX_MTP_DEPTH);
      last_rows=M;
      return;
    }
    assert(M==1 && predictions && start==pos+predictions-1 && start<cap);
    assert(ids.b.contents==output && ids.off==(predictions-1)*4);
    assert(h.b.contents==&draft_hidden && h.off==(last_rows-1)*D*4);
    next=output[predictions-1]+1;
    last_rows=M;
  }
  void nc_argmax_vocab(Raw token, const Raw* margin, uint32_t=UINT32_MAX, const DraftRng* =nullptr) {
    if (margin) {
      assert(predictions<3 && margin->off==(MAX_MTP_DEPTH+predictions)*4);
      memcpy((char*)margin->b.contents+margin->off,&gaps[predictions],4);
    }
    assert(M && predictions<MAX_MTP_DEPTH && token.b.contents==output && token.off==predictions*4);
    output[predictions++]=chain ? next : draft_token;
  }
  void end() { assert(M && mtp_pos==pos); M=0; ++waits; }
};
#include "engine/nemochonk/spec.inc"
#include "decoder_methods.inc"
}

// Exercise the kernel's actual ordering helpers over the two reduction passes.
static void test_argmax() {
  using namespace nemochonk;
  std::vector<float> logits(VOCAB, -std::numeric_limits<float>::infinity());
  auto check = [&] {
    NcWinner winner{0,UINT32_MAX};
    for (uint32_t base=0;base<VOCAB;base+=1024) {
      NcWinner part{0,UINT32_MAX};
      for (uint32_t lane=0;lane<256;++lane)
        for (uint32_t i=base+lane;i<base+1024;i+=256)
          part=nc_best(part,nc_candidate(std::bit_cast<uint32_t>(logits[i]),i));
      winner=nc_best(winner,part);
    }
    NcPair pair{{0,UINT32_MAX},0};
    for (uint32_t base=0;base<VOCAB;base+=16) {
      NcPair tile{{0,UINT32_MAX},0};
      for (uint32_t i=base;i<base+16;++i)
        tile=nc_merge_pair(tile,{nc_candidate(std::bit_cast<uint32_t>(logits[i]),i),0});
      pair=nc_merge_pair(pair,tile);
    }
    assert(pair.first.token==winner.token && pair.first.key==winner.key);
    uint32_t runner=0;
    for (uint32_t i=0;i<VOCAB;++i) if (i!=winner.token)
      runner=std::max(runner,nc_candidate(std::bit_cast<uint32_t>(logits[i]),i).key);
    assert(pair.second==runner);
    if (std::isfinite(logits[winner.token]))
      assert(std::bit_cast<float>(nc_score_bits(pair.first.key))==logits[winner.token]);
    NcWinner fused{0,UINT32_MAX};
    for (uint32_t lane=0; lane<256; ++lane) {
      NcWinner v{0,UINT32_MAX};
      for (uint32_t g=lane; g<NC_LM_PARTS; g+=256) {
        NcWinner part{0,UINT32_MAX};
        for (uint32_t i=g*16; i<g*16+16; ++i)
          part=nc_best(part,nc_candidate(std::bit_cast<uint32_t>(logits[i]),i));
        v=nc_best(v,part);
      }
      fused=nc_best(fused,v);
    }
    assert(fused.token==winner.token && fused.key==winner.key);
    assert(winner.token==std::max_element(logits.begin(),logits.end())-logits.begin());
  };
  check();
  logits.back()=-1;
  check();
  logits[255]=logits[256]=logits[1024]=-1;
  check();
  logits[1000]=-0.5f;
  logits[1001]=-0.25f;
  check();  // Both top scores in a single tile.
  logits[999]=-0.f;
  logits[1000]=0.f;
  check();
  logits[3]=std::numeric_limits<float>::quiet_NaN();
  logits[2047]=logits[2048]=logits.back()=42;
  check();
  logits[0]=logits[3];
  check();
}

namespace nemochonk {
static void test_suffix_lookup() {
  SuffixLookup index;
  Tokens tail{1,2,3}, h{1,2,3};
  index.sync(h);
  assert(!index.find(h,tail,15).prop_len); // no continuation yet
  h.insert(h.end(),{4,5,6,7,8});
  index.sync(h);
  auto hit=index.find(h,tail,15);
  assert(hit.p==3 && hit.match_len==3 && hit.prop_len==3 && !hit.clipped);
  assert(!index.find(h,tail,0).prop_len && !index.find(h,Rows(tail).last(2),15).prop_len);
  // Two votes for 4 beat the more recent 9. Copy from the newest 4.
  h.insert(h.end(),{1,2,3,4,55,66,77,1,2,3,9});
  index.sync(h);
  hit=index.find(h,tail,15);
  assert(hit.p==11 && hit.match_len==3 && hit.prop_len==4 && h[hit.p+1]==55);
  h.insert(h.end(),{1,2,3,9,55,66,77});
  index.sync(h);
  hit=index.find(h,tail,15);
  assert(hit.p==h.size()-4 && hit.prop_len==2); // tied votes, lower confidence

  // Shrink, replace at the same length, then explicitly restart on a branch.
  h={1,2,3,8};
  index.sync(h);
  assert(index.find(h,tail,15).prop_len==1);
  h={5,6,7,8};
  index.sync(h);
  assert(!index.find(h,tail,15).match_len && index.find(h,Tokens{5,6,7},15).p==3);
  index.reset();
  h={1,2,3,4,5,6,7,8};
  index.sync(h);
  assert(index.find(h,tail,1).clipped);

  // The only four-token hit falls out exactly at the ring bound. Even
  // after 64K tokens it must stay invisible, without a timing threshold.
  h.assign(SuffixLookup::CAND+4,7);
  h.front()=9;
  tail={9,7,7,7};
  index.sync(h);
  assert(index.find(h,tail,15).match_len==4);
  h.push_back(7);
  index.sync(h);
  assert(index.find(h,tail,15).match_len==3);
  h.resize(65536,7);
  index.sync(h);
  for (int i=0;i<1000;++i) {
    h.push_back(7);
    index.sync(h);
    hit=index.find(h,tail,15);
    assert(hit.match_len==3 && hit.p==h.size()-1 && hit.prop_len==1);
  }
}

static void test_suffix_resume() {
  Model m;
  m.prompts.resize(1);
  Tokens prompt;
  for (uint32_t t=10;t<=33;++t) prompt.push_back(t);
  Decoder initial(m,true);
  initial.feed(prompt);
  m.save_prompt(prompt,initial.pending,true);
  // A recent trigram collision loses to the cached 12-token suffix.
  prompt.insert(prompt.end(),{19,20,21,99,98,97});
  for (uint32_t t=10;t<=20;++t) prompt.push_back(t);
  Decoder resumed(m,true,false,prompt);
  assert(m.pos==24);
  resumed.feed(Rows(prompt).subspan(m.pos));
  auto v=resumed.propose(21,6);
  assert(v==Tokens({21,22,23,24,25,26,27}) && resumed.match==12 && resumed.clipped);
  Decoder fresh(m,true);
  fresh.feed(Tokens{19,20});
  fresh.propose(21,6);
  assert(!fresh.match && !fresh.lookup_rounds);
}

static void test_suffix_greedy() {
  for (bool mtp : {false,true}) for (bool reject : {false,true}) {
    Tokens prompt;
    for (uint32_t t=100;t<=146;++t) prompt.push_back(t);
    if (reject) prompt[34]=999; // reject after two correct lookup drafts
    for (uint32_t t=100;t<=130;++t) prompt.push_back(t);
    auto generate=[&](bool spec) {
      Model m;
      m.has_mtp=mtp;
      m.chain=true;
      Decoder dec(m,spec,true);
      dec.feed(Rows(prompt).first(prompt.size()-3));
      auto last=dec.feed(Rows(prompt).last(3));
      uint32_t anchor=dec.winners[last];
      Tokens output{anchor};
      auto sample=[&](uint32_t row,uint32_t) { return dec.winners[row]; };
      auto emit=[&](uint32_t token) { output.push_back(token); return false; };
      while (output.size()<40) {
        assert(!dec.round(anchor,uint32_t(39-output.size()),sample,emit));
        if (spec && dec.rounds==1) {
          assert(dec.match==32 && dec.lookup_tokens==15 && !dec.clipped);
          assert(dec.policy.lookup_accepted==(reject ? 2u : 15u));
          assert(dec.replays==unsigned(reject));
        }
      }
      assert(output.size()==40 && m.pos==prompt.size()+39);
      assert(std::equal(output.begin(),output.end()-1,dec.history.begin()+prompt.size()));
      return output;
    };
    assert(generate(true)==generate(false));
  }
}

static void test_lookup_only() {
  setenv("DANKATTN_NC_LOOKUP_ONLY","1",1);
  for (uint32_t span : {4u,8u,15u}) for (bool reject : {false,true}) {
    setenv("DANKATTN_NC_LOOKUP_SPAN",std::to_string(span).c_str(),1);
    Model m;
    m.prompts.resize(1);
    Tokens prompt(PFM,42);
    for (uint32_t t=100;t<180;++t) prompt.push_back(t);
    // Recent 32-token match has a different continuation.
    for (uint32_t t=132;t<164;++t) prompt.push_back(t);
    prompt.push_back(900);
    for (uint32_t t=100;t<163;++t) prompt.push_back(t);
    Decoder initial(m,true);
    initial.feed(prompt);
    assert(!initial.speculate && initial.lookup_only && !m.mtp_pos && !m.waits);
    m.save_prompt(prompt,initial.pending,initial.speculate);
    Decoder d(m,true,false,prompt);
    assert(m.pos==prompt.size() && d.history==prompt);
    uint32_t anchor=163, calls=0;
    auto sample=[&](uint32_t row,uint32_t pos) {
      assert(pos==prompt.size()+calls+1 && row==calls);
      ++calls;
      return reject && calls==3 ? 999u : 163+calls;
    };
    auto emit=[&](uint32_t) { return !reject && calls==4; };
    assert(d.round(anchor,15,sample,emit)==!reject);
    assert(d.match==64 && d.lookup_tokens==span && calls==(reject ? 3u : 4u));
    for (uint32_t t=163;t<163+calls;++t) prompt.push_back(t);
    assert(d.history==prompt && m.pos==prompt.size());
    if (reject) {
      assert(d.propose(anchor,15)==Tokens{999});
      assert(d.propose(anchor,15,Tokens{77})==Tokens({999,77}));
      assert(!d.round(anchor,15,[&](uint32_t r,uint32_t pos) {
        assert(!r && pos==prompt.size()+1);
        return 55u;
      },emit));
      assert(d.history.back()==999 && anchor==55 && m.pos==prompt.size()+1);
    }
    assert(!m.mtp_pos && !m.waits && !m.predictions && m.shifted.empty());
  }
  unsetenv("DANKATTN_NC_LOOKUP_ONLY");
  unsetenv("DANKATTN_NC_LOOKUP_SPAN");
}

static void test_margin() {
  unsetenv("DANKATTN_MTP_DEPTH");
  for (auto value : {"","0","-1","nan","inf","2oops"}) {
    setenv("DANKATTN_NC_FOURTH_MARGIN",value,1);
    assert(nc_fourth_margin()==0);
  }
  Model probe;
  setenv("DANKATTN_NC_FOURTH_MARGIN","0",1);
  assert(Decoder(probe,true).fourth_margin==0);
  setenv("DANKATTN_NC_FOURTH_MARGIN","2.5",1);
  assert(Decoder(probe,true).fourth_margin==2.5f);
  unsetenv("DANKATTN_NC_FOURTH_MARGIN");
  assert(Decoder(probe,true).fourth_margin==0);
  setenv("DANKATTN_NC_FOURTH_MARGIN","3",1);
  for (int weak : {-1,0,1,2,3}) {
    Model m;
    m.chain=true;
    if (weak>=0 && weak<3) m.gaps[weak]=2.99f;
    if (weak==3) m.gaps[0]=std::numeric_limits<float>::quiet_NaN();
    Decoder dec(m,true,true);
    dec.feed(Tokens{10,20,30});
    uint32_t anchor=40;
    auto sample=[&](uint32_t r,uint32_t) { return dec.winners[r]; };
    assert(!dec.round(anchor,4,sample,[](uint32_t){return false;}));
    bool extend=weak<0;
    assert(dec.gate_trials==1 && dec.gate_drafts==extend && dec.gate_accepted==extend);
    assert(m.waits==1u+extend && m.predictions==3u+extend);
    assert(m.mtp_pos==3 && m.pos==7u+extend && dec.pending==4u+extend);
    assert(anchor==44u+extend);
    dec.propose(anchor,3);
    assert(m.mtp_pos==m.pos && m.predictions==3 && dec.gate_trials==1);
  }
  for (auto override : {"1","2","3","4"}) {
    setenv("DANKATTN_MTP_DEPTH",override,1);
    Model m;
    Decoder dec(m,true);
    assert(!dec.fourth_margin);
  }
  unsetenv("DANKATTN_MTP_DEPTH");
  unsetenv("DANKATTN_NC_FOURTH_MARGIN");
}

static void test_gate_drift() {
  setenv("DANKATTN_NC_FOURTH_MARGIN","3",1);
  // The same target stream must survive a near-threshold decision either
  // way, including when the fourth draft is wrong and needs rollback.
  for (bool extend : {false,true}) for (bool miss : {false,true}) {
    Model m;
    m.chain=true;
    m.gaps[1]=extend ? 3.f : std::nextafter(3.f,0.f);
    Decoder dec(m,true);
    dec.policy.enabled=true;
    dec.policy.depth=4;
    dec.feed(Tokens{10,20,30});
    uint32_t anchor=40;
    Tokens target{41,42,43,miss ? 99u : 44u,45,46}, output;
    auto sample=[&](uint32_t,uint32_t pos) {
      assert(pos==4+output.size());
      return target.at(pos-4);
    };
    auto emit=[&](uint32_t t) { output.push_back(t); return false; };
    assert(!dec.round(anchor,4,sample,emit));
    bool hit=extend && !miss;
    assert(dec.gate_trials==1 && dec.gate_drafts==extend && dec.gate_accepted==hit);
    assert(dec.accepted==3u+hit && dec.proposed==3u+extend);
    assert(!dec.policy.overall[3].n && dec.policy.overall[4].n==1 && dec.policy.fourth_yield==double(hit));
    assert(dec.policy.conditional[2]==1 && !dec.policy.reached[3]);
    assert(m.pos==3+output.size() && dec.pending==output.size());
    for (size_t i=output.size();i<target.size();++i)
      assert(!dec.round(anchor,0,sample,emit));
    assert(output==target && dec.gate_trials==1 && m.mtp_pos+1==m.pos);
  }

  unsetenv("DANKATTN_NC_FOURTH_MARGIN");

  // One miss after 16 successes drops conditional acceptance by 1/16.
  // At these costs that crosses the 2% threshold for switching to two.
  DepthPolicy p;
  p.depth=3;
  p.observe(100,1,2,2,3.);
  for (int i=0;i<16;++i) p.observe(100,1,3,3,4.04);
  p.turns=9;
  assert(p.rate(2,1)<1.02*p.rate(3,1));
  p.observe(100,1,3,2,4.04);
  assert(p.conditional[2]==15./16 && p.streak==1 && p.depth==3);
  p.observe(100,1,3,3,4.04);
  assert(p.depth==2 && !p.streak && !p.cooldown);
}

static void test_prefix() {
  // Verify every layer offset, including the last layer on bank wrap.
  for (uint32_t stride : {1u,3u,N_GDP}) {
    constexpr uint32_t banks=2+NC_GDP_PREFIXES;
    for (uint32_t dst=0;dst<banks*stride;++dst)
      for (uint32_t keep=1;keep<=NC_GDP_PREFIXES;++keep)
        assert(nc_gdp_prefix_slot(dst,stride,keep)==(dst+keep*stride)%(banks*stride));
  }
  setenv("DANKATTN_MTP_DEPTH","4",1);
  for (bool greedy : {false,true}) for (bool capture : {false,true}) {
    Model m;
    if (!capture) m.banks=2;
    m.chain=true;
    Decoder dec(m,true,greedy);
    Tokens expected{50,51,52};
    dec.feed(expected);
    uint32_t anchor=53, selections=0;
    // Vary the rejected row across consecutive rounds, including full
    // acceptance between partial commits. Use new anchors to avoid lookup.
    for (auto keep : {1u,2u,3u,4u,5u,4u,3u,2u,1u,1u}) {
      auto first=anchor;
      auto dst=(m.read_base+m.ng)%(m.banks*m.ng);
      uint32_t calls=0;
      auto sample=[&](uint32_t row, uint32_t pos) {
        assert(row==calls++ && pos==expected.size()+row+1);
        if (greedy) assert(dec.winners[row]==first+row+1);
        return row+1==keep ? first+10 : first+row+1;
      };
      assert(!dec.round(anchor,4,sample,[](uint32_t){ return false; }));
      assert(calls==keep && anchor==first+10);
      assert(m.mtp_pos==expected.size() && dec.pending==keep);
      for (uint32_t i=0;i<keep;++i) expected.push_back(first+i);
      assert(m.pos==expected.size() && dec.history==expected);
      selections+=keep<5;
      assert(dec.prefix_selections==(capture ? selections : 0));
      assert(dec.replays==m.replays && m.replays==(capture ? 0 : selections));
      assert(m.read_base==m.write_base);
      if (capture) assert(m.read_base==(dst+(keep<5 ? keep : 0)*m.ng)%(m.banks*m.ng));
      assert(!m.select_prefix(0) && !m.select_prefix(5));
      if (keep<5) assert(!m.select_prefix(keep));
    }
    dec.catch_up(anchor,0);
    expected.push_back(anchor);
    assert(m.shifted==Tokens(expected.begin()+1,expected.end()));
  }
  unsetenv("DANKATTN_MTP_DEPTH");
}

static void test_min_p() {
  constexpr unsigned V = 4096;
  std::vector<float> scores(V+1);
  auto* x = scores.data()+1; // no alignment assumption
  for (unsigned n = 0; n < 80; ++n) {
    for (unsigned i = 0; i < V; ++i)
      x[i] = n < 4 ? 1.f : float(dankattn::sample::hmix(i+n) % 1000) / 24.f;
    x[n] = std::numeric_limits<float>::quiet_NaN();
    x[V-1] = x[V-2] = n % 2 ? 44.f : 0.f;
    const float temp = n % 3 ? 1.f : 0.7f;
    const float min_p = n % 4 ? 0.005f : 1.f;
    const uint64_t seed = 0xabcd123400000000ull + n;
    float lp;
    std::vector<std::pair<uint32_t,float>> tops;
    const auto ref = dankattn::sample::sample_and_logprobs(
        x,V,nullptr,temp,1,0,min_p,seed,n,false,0,lp,tops);
    assert(sample_min_p<V>(x,temp,min_p,seed,n) == ref);
  }
  x[0] = std::numeric_limits<float>::infinity();
  assert(sample_min_p<V>(x,1,0.005f,42,0) == UINT32_MAX);
}

static void test_lane_policy() {
  BatchProgress group;
  uint64_t ids[] = {1, 2, 3};
  for (unsigned t = 0; t < 24; ++t) {
    assert(group.allow(ids, 3, 400-t));
    group.observe(399-t, 15, 12);
  }
  for (unsigned t = 0; t < 96; ++t) assert(!group.allow(ids, 3, 376-t));
  assert(group.allow(ids, 3, 280));
  for (unsigned t = 0; t < 24; ++t) {
    assert(group.allow(ids, 3, 280-2*t));
    group.observe(278-2*t, 15, 12);
  }
  assert(group.allow(ids, 3, 232));
  group.pause = 32;
  ids[1] = 4;
  assert(group.allow(ids, 3, 240));
  assert(!group.allow(ids, 5, 240));
  LaneCosts cost;
  cost.observe(3, 0, 100);
  assert(cost.baseline(3, 0)>11.4 && cost.baseline(3, 65536)==11.9);
  assert(!LanePolicy::batch_allowed(4,4,false));
  assert(LanePolicy::batch_allowed(3,3,false));
  assert(!LanePolicy::batch_allowed(3,2,true));
  assert(LanePolicy::batch_allowed(4,4,true));
  LanePolicy fast, slow;
  for (unsigned depth = 1; depth <= 4; ++depth) {
    for (int i = 0; i < 12; ++i) {
      fast.observe(depth, depth + 1, 14, 10, 4);
      slow.observe(1, 1, 14, 10, 4);
    }
    assert(fast.depth == std::min(depth + 1, 4u));
    assert(slow.depth == 0);
  }
  // Even a high acceptance rate must pay for the additional verification.
  for (int i = 0; i < 12; ++i) fast.observe(4, 5, 60, 10, 4);
  for (int i = 0; i < 12; ++i) fast.observe(3, 4, 15, 10, 3);
  for (int i=0; i<47; ++i) slow.plain_step();
  assert(!slow.depth);
  slow.plain_step();
  assert(slow.depth==1);
  assert(fast.depth==3);
  fast.resize(2);
  assert(fast.depth==1 && !fast.samples);
}

static void test_policy() {
  DepthPolicy gated;
  gated.observe(100,1,4,4,5.);
  assert(gated.rate(4,1)==1. && !gated.overall[3].n && gated.overall[4].n==1);
  gated.observe(100,1,3,3,4.);
  gated.observe(100,1,4,3,7.);
  assert(gated.fourth_yield==0.5 && gated.rate(3,1)==1.);
  assert(gated.rate(4,1)==4.5/6. && gated.overall[3].n==1);
  // Adaptive gating competes on its own measured yield and cost.
  for (bool hit : {false,true}) {
    DepthPolicy adaptive;
    adaptive.gate_enabled=true;
    for (int i=0;i<16;++i) {
      auto d=adaptive.choose(100,1);
      adaptive.observe(100,1,d,hit ? d : std::min(d,3u),d==4 ? 4.5 : 4.);
    }
    assert(adaptive.overall[4].n && adaptive.depth==(hit ? 4u : 3u));
  }
  DepthPolicy p;
  p.enabled=true;
  p.depth=2;
  p.observe(100,1,3,1,5.);
  assert(p.reached[0]==1 && p.reached[1]==1 && !p.reached[2]);
  p.observe(100,1,2,2,1.);
  for (int i=0;i<3;++i) p.observe_lookup(7,5,0,10.);
  assert(!p.use_lookup(7,5,1) && p.use_lookup(7,4,1) && p.use_lookup(16,5,1));
  for (int i=0;i<3;++i) p.observe_lookup(32,15,0,10.);
  assert(!p.use_lookup(32,15,1) && p.use_lookup(16,15,1));
  assert(p.reached[0]==2 && p.reached[1]==2 && !p.reached[2]);
  p.prepare(4096);
  assert(!p.overall[2].n && p.use_lookup(7,5,1));
  bool cooled=false, resumed=false;
  for (int i=0;i<80;++i) {
    auto d=p.choose(100,1);
    if (!d && p.cooldown) cooled=true;
    if (cooled && d) resumed=true;
    p.observe(100,1,d,0,d ? 5. : 1.);
  }
  assert(cooled && resumed);

  // On a short high-acceptance run only probe depth two twice.
  // When the third draft consistently fails, downshift promptly.
  for (bool high : {false,true}) {
    DepthPolicy fast;
    unsigned probes=0;
    for (int i=0;i<32;++i) {
      auto d=fast.choose(100,1);
      assert(d==2 || d==3);
      probes+=d==2;
      fast.observe(100,1,d,high ? d : 2,d==2 ? 3. : 3.85);
      if (i>=4) assert(fast.depth==(high ? 3u : 2u));
    }
    assert(high ? probes==2 : probes>=24);
  }

  setenv("DANKATTN_NC_ADAPTIVE","1",1);
  Model m;
  setenv("DANKATTN_MTP_DEPTH","4",1);
  Decoder fixed(m,true);
  assert(!fixed.policy.enabled && fixed.mtp_depth==4);
  unsetenv("DANKATTN_MTP_DEPTH");
  {
    Decoder dec_v2(m,true);
    assert(dec_v2.policy.enabled && dec_v2.policy.v2 && dec_v2.policy.depth==2);
  }
  setenv("DANKATTN_NC_ADAPTIVE_V2","0",1);
  Decoder dec(m,true);
  assert(dec.policy.enabled && dec.policy.depth==3);
  dec.feed(Tokens{60,61});
  dec.policy.cooldown=2;
  uint32_t anchor=62;
  for (unsigned i=0;i<3;++i) {
    auto sample=[](uint32_t, uint32_t pos){ return pos+60; };
    assert(!dec.round(anchor,4,sample,[](uint32_t){ return false; }));
    assert(m.cache_pass==(i<2) && m.mtp_pos==i+2);
    assert(m.shifted.back()==i+62);
  }
  assert(dec.policy.ar_rounds==2 && dec.policy.mtp_rounds==1);
  // Eligibility is independent of the current adaptive depth. The first
  // trigger has four available tokens and the second has five.
  for (auto d : {1u,3u}) {
    Decoder short_match(m,true);
    short_match.policy.depth=d;
    short_match.feed(Tokens{70,71,72,73,74,70,71});
    short_match.propose(72,8);
    assert(!short_match.lookup_rounds);
    Decoder full(m,true);
    full.policy.depth=d;
    full.feed(Tokens{70,71,72,73,74,75,70,71});
    uint32_t t=72;
    auto sample=[](uint32_t row,uint32_t){ return row ? 90u : 73u; };
    assert(!full.round(t,8,sample,[](uint32_t){ return false; }));
    assert(full.lookup_rounds==1 && full.policy.lookup_accepted==1);
    assert(!full.policy.mtp_rounds && !full.policy.reached[0] && m.cache_pass);
  }
  Decoder clipped(m,true);
  clipped.feed(Tokens{60,61});
  auto reject=[](uint32_t,uint32_t){ return 99u; };
  auto more=[](uint32_t){ return false; };
  assert(!clipped.round(anchor,1,reject,more));
  assert(clipped.proposed==1 && !clipped.policy.reached[0] && !clipped.policy.overall[1].n);

  // Control latency belongs to the policy, outside GPU diagnostics.
  Decoder timed(m,true);
  timed.feed(Tokens{60,61});
  auto wait=[](uint32_t) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    return true;
  };
  assert(!timed.round(anchor,4,reject,more,nullptr,wait));
  assert(timed.policy.overall[3].ms >= timed.draft_ms+timed.verify_ms+timed.replay_ms+4.);

  // A singleton can be proposed directly without training MTP or AR.
  Decoder masked(m,true);
  masked.feed(Tokens{60,61});
  assert(!masked.round(anchor,4,reject,more,nullptr,Decoder::AlwaysSample{},Tokens{99}));
  assert(m.cache_pass && masked.accepted==1 && masked.pending==2);
  assert(!masked.policy.turns && !masked.policy.mtp_rounds && !masked.policy.ar_rounds);

  // A wider mask still rejects an illegal first draft before verification.
  Decoder blocked(m,true);
  blocked.feed(Tokens{60,61});
  assert(!blocked.round(anchor,4,reject,more,nullptr,Decoder::AlwaysSample{},Tokens{98,99}));
  assert(!blocked.accepted && blocked.pending==1 && m.hidden_ids.size()==1);
  assert(blocked.policy.reached[0]==1 && !blocked.policy.reached[1]);

  // Cancellation while waiting for the next grammar control must not
  // sample the row or replay a partial round, even with just two banks.
  m.banks=2;
  Decoder waiting(m,true);
  waiting.feed(Tokens{60,61});
  std::atomic<bool> cancelled=false;
  auto control=[&](uint32_t) { cancelled=true; return false; };
  assert(waiting.round(anchor,4,reject,more,&cancelled,control));
  assert(!m.replays && !waiting.policy.reached[0]);
  m.banks=2+NC_GDP_PREFIXES;

  // Neither stop nor cancellation may train the policy. The next request
  // must discard even a cancelled verify whose first draft was accepted.
  for (bool stop : {false,true}) {
    Decoder early(m,true);
    early.feed(Tokens{60,61});
    std::atomic<bool> cancel=false;
    uint32_t calls=0;
    auto sample=[&](uint32_t,uint32_t) { ++calls; return m.draft_token; };
    auto emit=[&](uint32_t) { cancel=!stop; return stop; };
    assert(early.round(anchor,4,sample,emit,&cancel));
    assert(calls==1 && !early.policy.reached[0] && !m.replays);
    Decoder next(m,true);
    assert(!m.pos && !m.mtp_pos && !m.prefixes && !m.read_base);
  }
  unsetenv("DANKATTN_NC_ADAPTIVE");
}

static void test_pack_modes() {
  using namespace pack;
  static_assert(gdp_mode(false,"")==GdpMode::Bf16 && gdp_mode(true,"")==GdpMode::Standalone);
  for (auto mode : {"auto","1","w8"}) {
    assert(gdp_mode(true,mode)==GdpMode::Standalone);
    assert(gdp_mode(false,mode)==GdpMode::Overlay);
  }
  for (auto mode : {"0","bf16"}) {
    assert(gdp_mode(true,mode)==GdpMode::Invalid);
    assert(gdp_mode(false,mode)==GdpMode::Bf16);
  }
  static_assert(gdp_mode(true,"mxfp8")==GdpMode::Invalid && gdp_mode(false,"mxfp8")==GdpMode::Overlay);
  static_assert(gdp_mode(false,"bad")==GdpMode::Invalid);
  static_assert(shortlist_size("0")==0 && shortlist_size("bf16")==0 && shortlist_size("64k")==65536);
}

static void test_shortlist() {
  Model m;
  constexpr uint32_t base=pack::shortlist_size("64k");
  Tokens ids(VOCAB);
  m.shortlist_prefix=base;
  m.shortlist_ids={ids.data()};
  m.shortlist_seen.resize((VOCAB-base+7)/8);
  m.reset();
  m.shortlist_add(Tokens{base-1,base,base,VOCAB-1,VOCAB,UINT32_MAX});
  assert(m.shortlist_count==base+2 && ids[base]==base && ids[base+1]==VOCAB-1);
  m.shortlist_reset();
  for (uint32_t t=base;t<VOCAB;++t) m.shortlist_add(Rows(&t,1));
  m.shortlist_add(Tokens{base,VOCAB-1,VOCAB});
  assert(m.shortlist_count==VOCAB && ids.back()==VOCAB-1);

  m.prompts.resize(1);
  m.chain=true;
  Tokens prompt{base+9,1,base+9,base+7};
  Decoder d(m,true);
  d.feed(prompt);
  m.save_prompt(prompt,d.pending,true);
  uint32_t anchor=base+20;
  auto sample=[](uint32_t i,uint32_t){ return i ? base+30 : base+21; };
  assert(!d.round(anchor,3,sample,[](uint32_t){ return false; }));
  assert(m.shortlist_count==base+4 && ids[base+2]==base+20 && ids[base+3]==base+21);
  prompt.push_back(base+8);
  Decoder resumed(m,true,false,prompt);
  assert(m.pos==4 && m.shortlist_count==base+2 && ids[base]==base+9 && ids[base+1]==base+7);
  resumed.feed(Rows(prompt).subspan(m.pos));
  assert(m.shortlist_count==base+3 && ids[base+2]==base+8);
}

static void test_resume() {
  using namespace dankattn;
  Model m;
  GpuSampler sampler;
  sched::Inbox in;
  sched::Req q;
  q.flags=1;
  q.max_new=5;
  sched::samples={60,61,62,63,64};
  auto run = [&](uint32_t reused) {
    request(m,in,q,sampler);
    assert(in.reused==reused);
  };
  q.ids={50,51};
  run(0);
  q.ids.push_back(52);
  run(0); // disabled
  setenv("DANKATTN_NC_RESUME","0",1);
  assert(prompt_slot_count(0,1)==0);
  setenv("DANKATTN_NC_RESUME","1",1);
  unsetenv("DANKATTN_NC_RESUME_SLOTS");
  assert(prompt_slot_count(WIRED_LIMIT-300,100)==3);
  assert(prompt_slot_count(WIRED_LIMIT-299,100)==0);
  for (int count=-1; count<=5; ++count) {
    setenv("DANKATTN_NC_RESUME_SLOTS",std::to_string(count).c_str(),1);
    assert(prompt_slot_count(0,1)==size_t(std::clamp(count,1,4)));
  }
  unsetenv("DANKATTN_NC_RESUME_SLOTS");
  unsetenv("DANKATTN_NC_RESUME");

  auto boundaries = [&] {
    Tokens sizes;
    for (auto& p : m.prompts) if (!p.ids.empty()) sizes.push_back(p.ids.size());
    return sizes;
  };
  for (size_t slots=1; slots<=4; ++slots) {
    m.prompts.resize(slots);
    m.cap=8256;
    m.hashes.resize(m.cap+1);
    m.chain=true;
    assert(resume_check(m)==0);
    m.chain=false;
    m.hashes.clear();
    for (bool spec : {false,true}) {
      q.flags=spec;
      q.ids.assign(PFM+MAXM,100);
      const uint32_t root=q.ids.size();
      run(0);
      run(root); // exact retry after generation
      for (uint32_t i=0; i<5; ++i) {
        q.ids.push_back(101+i);
        run(root+i);
        Tokens expected;
        if (slots>1) expected.push_back(root);
        const size_t recent=std::min<size_t>(i+1, slots==1 ? 1 : slots-1);
        for (size_t k=0; k<recent; ++k) expected.push_back(root+i+2-recent+k);
        assert(boundaries()==expected);
      }
      run(root+5); // exact retry after eviction
      q.ids.resize(root+1);
      q.ids.back()=200;
      run(slots==1 ? 0 : root);
      q.ids.back()=101;
      q.ids.push_back(102);
      run(slots==1 ? 0 : root); // abandoned branch
      q.ids[0]=90;
      run(0);
      assert(boundaries()==Tokens{root+2});
      q.flags=!spec;
      run(0); // identical tokens with incompatible speculative state
      q.ids.push_back(103);
      run(root+2);
      assert(boundaries()==(slots==1 ? Tokens{root+3} : Tokens{root+2,root+3}));
      m.discard_prompt();
    }
  }
  m.prompts.resize(3);
  // Equal and strict-prefix matches must use the same prefill adapter.
  q.ids.assign(160,100);
  q.max_new=1;
  m.adapter=1;
  run(0);
  run(160);
  m.adapter=2;
  run(0);
  q.ids.push_back(101);
  m.adapter=0;
  run(0);
  run(161);
  m.discard_prompt();
  // A one-token response needs no forwards on retry, even with new sampling
  // parameters and a live row overwritten by the previous request.
  q.ids.assign(8128,100);
  q.flags=1;
  q.max_new=1;
  run(0);
  auto forwards=m.forwards;
  auto raw=m.prompts.front().logits;
  std::fill_n(m.scores.begin(),VOCAB,-1.f);
  q.flags|=256;
  q.temp=.8f;
  q.top_p=.9f;
  q.seed=42;
  q.freq_pen=.2f;
  run(8128);
  assert(m.forwards==forwards && q.seen_counts.at(60)==1);
  assert(!memcmp(raw.data(),m.row(0),VOCAB*sizeof(float)));
  m.discard_prompt();
  q.max_new=5;
  q.flags=1;
  q.ids={50,51};
  Decoder initial(m,true);
  initial.feed(q.ids);
  m.save_prompt(q.ids,initial.pending,true);
  m.prompts[0].data.clear();
  m.save_prompt(q.ids,initial.pending,true);
  assert(boundaries()==Tokens{2} && m.prompts[0].data==q.ids);
  q.ids.push_back(52);
  run(2);
  m.prompts[1].mtp_pos++; // inconsistent shifted state must fall back
  q.ids.push_back(53);
  run(2);
  assert(boundaries()==Tokens({2,4}));
  in.expect_error=true;
  q.force={VOCAB};
  request(m,in,q,sampler);
  assert(!in.expect_error && boundaries().empty());
  q.force.clear();
  run(0);
  q.ids.push_back(54);
  run(4);
  for (bool prefill : {false,true}) {
    m.cancel=&q.cancel;
    m.cancel_prefill=prefill;
    q.ids.push_back(14);
    run(q.ids.size()-1);
    assert(q.cancel && boundaries().empty());
    q.cancel=false;
    m.cancel=nullptr;
    run(0);
    q.ids.push_back(15);
    run(q.ids.size()-1);
  }
  m.vision=std::make_shared<NcVision>();
  proto::VisImg image{1,2,2,uint32_t(q.ids.size())};
  image.pixels.resize(4*768);
  q.imgs={image};
  q.ids.insert(q.ids.end(),{IMG,IMG_END});
  run(0);
  assert(boundaries().empty());
}

static void test_prefill_mtp() {
  for (auto size : {MAXM, MAXM+1, PFM, PFM+1, 4*PFM, 50*PFM}) {
    Tokens prompt(size);
    for (uint32_t i=0;i<size;++i) prompt[i]=10+i;
    Model m;
    Decoder dec(m,true);
    auto row=dec.feed(prompt);
    assert(m.pos==size && m.mtp_pos+dec.pending==size && row+1==dec.pending);
    assert(dec.pending<=MAXM && m.waits==0);
    if (size>=PFM && size%PFM==0) assert(m.forwards==size/PFM+1);
    assert(m.shifted==Tokens(prompt.begin()+1,prompt.begin()+1+m.mtp_pos));
    dec.catch_up(42,0);
    assert(m.waits==1 && m.mtp_pos==size && !dec.pending);
    assert(m.shifted.back()==42 && std::equal(prompt.begin()+1,prompt.end(),m.shifted.begin()));
  }
  Model m;
  std::atomic<bool> cancel=false;
  m.cancel=&cancel;
  m.cancel_prefill=true;
  Decoder dec(m,true);
  dec.feed(Tokens(3*PFM,55),&cancel);
  assert(cancel && m.forwards==1 && m.pos==PFM && m.mtp_pos==PFM && !dec.pending);
}

static void test_coalesced_mtp_fork() {
  // The CPU model disables tail folding, so reaching the fork takes two
  // slices. The last one cannot consume the leader's private next label.
  Model m;
  m.prompts.resize(1);
  Tokens ids(PFM + 2, 42);
  ids[PFM] = 57;
  Decoder leader(m, true);
  constexpr bool branch_cache = false, coalesce = true, late = false, fork = true;
  static_assert(!finalize_prefill_slice(branch_cache, coalesce, false, late, fork)); // AR
  static_assert(!finalize_prefill_slice(branch_cache, false, true, late, fork)); // coalescing off
  static_assert(!finalize_prefill_slice(branch_cache, coalesce, true, late, false)); // between forks
  while (m.pos < PFM) {
    const size_t slice = PFM - m.pos;
    auto suffix = Rows(ids).subspan(m.pos);
    if (finalize_prefill_slice(branch_cache, coalesce, leader.speculate, late, fork))
      suffix = suffix.first(slice);
    auto r = leader.feed_slice(suffix, slice, nullptr, false);
    assert(r.consumed);
  }
  assert(m.mtp_pos == PFM-1 && leader.pending == 1);
  m.save_prompt(leader.history, leader.pending, true, false);
  for (uint32_t label : {57u, 83u}) {
    ids[PFM] = label;
    Decoder follower(m, true, false, ids);
    assert(m.pos == PFM && follower.pending == 1);
    follower.feed(Rows(ids).subspan(m.pos));
    assert(m.shifted.size() == PFM && m.shifted.back() == label);
  }
}

static void test_round_flush() {
  using namespace dankattn;
  // Inspect the underlying file offset without flushing stdio between samples.
  fflush(stdout);
  int saved=dup(STDOUT_FILENO);
  assert(saved>=0);
  for (bool constrained : {false,true}) {
    FILE* out=tmpfile();
    assert(out && dup2(fileno(out),STDOUT_FILENO)>=0);
    Model m;
    sched::Inbox in;
    GpuSampler sampler;
    sched::Req q;
    q.flags=1|(constrained ? 64 : 0);
    q.temp=1;
    q.ids={50};
    q.max_new=8;
    sched::samples={60,100,100,100,101,100,EOS};
    sched::visible_bytes={0,8,8,8,8,40,40};
    if (constrained) {
      setenv("DANKATTN_NC_CONSTRAINED","1",1);
      for (size_t i=0;i<sched::samples.size();++i) {
        in.controls.push_back({false,{sched::samples[i]}});
        sched::visible_bytes[i]=8*i;
      }
    }
    request(m,in,q,sampler);
    assert(in.generated==6 && lseek(STDOUT_FILENO,0,SEEK_CUR)==48);
    sched::visible_bytes.clear();
    fclose(out);
  }
  unsetenv("DANKATTN_NC_CONSTRAINED");
  assert(dup2(saved,STDOUT_FILENO)>=0);
  close(saved);
}

static void test_serve_greedy() {
  using namespace dankattn;
  for (bool spec : {false,true}) {
    Model m;
    sched::Inbox in;
    GpuSampler sampler;
    sched::Req q;
    q.flags=spec;
    q.max_new=8;
    sched::samples.clear(); // Any call to sample_row_exact would throw.
    for (auto n : {1u,MAXM,MAXM+1,PFM+MAXM}) {
      q.ids.assign(n,50);
      q.ids.back()=98;
      q.stops={102};
      request(m,in,q,sampler);
      assert(in.generated==3 && m.pos==n+3);
      assert(in.accepted==unsigned(spec)); // Draft 100 accepted, then 101 rejected.
    }
    q.ids={0};
    request(m,in,q,sampler);
    assert(in.generated==1 && m.pos==2); // 1 followed by EOS

    q.ids={98};
    q.flags|=4;
    q.budget=2;
    q.force={THINK_END,60};
    q.stops={62};
    request(m,in,q,sampler);
    assert(in.generated==5 && m.pos==6); // 99, 100, THINK_END, 60, 61
    q.flags=spec;
    m.cancel=&q.cancel;
    for (bool prefill : {true,false}) {
      m.cancel_prefill=prefill;
      q.cancel=false;
      request(m,in,q,sampler);
      assert(q.cancel && in.generated==unsigned(!prefill));
    }
  }

  Model m;
  sched::Inbox in;
  GpuSampler sampler;
  sched::samples={EOS};
  auto fallback=[&](auto configure) {
    sched::Req q;
    q.ids={50};
    q.max_new=1;
    configure(q);
    request(m,in,q,sampler);
    assert(in.generated==0);
  };
  fallback([](auto& q){ q.temp=.5f; });
  fallback([](auto& q){ q.flags=128; });
  fallback([](auto& q){ q.flags=256; q.rep_pen=1.1f; });
  fallback([](auto& q){ q.flags=256; q.pres_pen=.1f; });
  fallback([](auto& q){ q.flags=256; q.freq_pen=.1f; });
  fallback([](auto& q){ q.flags=256; q.logit_bias={{51,-1.f}}; });
  m.scores={std::numeric_limits<float>::quiet_NaN()};
  fallback([](auto& q){ q.ids={VOCAB-1}; }); // GPU winner zero with a leading NaN
}

static void test_controls() {
  using namespace dankattn;
  for (bool spec : {false,true}) {
    setenv("DANKATTN_NC_CONSTRAINED",spec ? "1" : "0",1);
    Model m;
    GpuSampler sampler;
    sched::Req q;
    q.flags=1|64|256;
    q.ids={50,51};
    q.max_new=7;
    sched::Inbox in;
    // Interrupt verification with a grammar jump after one accepted draft.
    // Only target samples consume masks. A rejected draft consumes no penalty.
    in.controls={{false,{60}},{false,{100}},{true,{61,62}},
                 {false,{63}},{false,{64}},{false,{65}}};
    sched::samples={60,100,0,0,63,64,65};
    sched::sampled.clear();
    request(m,in,q,sampler);
    assert(in.generated==7 && in.accepted==(spec ? 2u : 0u) && in.consumed==in.controls.size());
    assert(sched::sampled==Tokens({2,3,6,7,8}));
    assert(q.seen_counts.size()==7 && q.seen_counts.at(100)==1 && m.pos==8);
    if (spec) {
      assert(m.shifted==Tokens({51,60,100,61,62,63}));
      assert(m.hidden_ids==Tokens({63,64}));
    }
    else assert(m.shifted.empty());
  }
  unsetenv("DANKATTN_NC_CONSTRAINED");
}

static void test_checkpoint_pages() {
  struct Pool {
    struct Page { uint32_t pin = 0, copied = 0; uint64_t last_used = 0; };
    std::array<Page,5> phys_pages{};
    uint64_t page_clock = 0;
    uint32_t alloc_page() {
      // Prefer evicting the source if the mount failed to protect it.
      for (uint32_t i = 0; i < phys_pages.size(); ++i)
        if (!phys_pages[i].pin) return i;
      return UINT32_MAX;
    }
    void copy_page_tokens(uint32_t dst, uint32_t src, uint32_t count) {
      assert(dst != src && phys_pages[src].pin && phys_pages[dst].pin == 1);
      assert(src * NC_PAGE_SIZE + count <= 2 * NC_PAGE_SIZE + MAXM);
      phys_pages[dst].copied = count;
    }
  };
  // An AR reader (pending=0) can share every complete target page. An
  // MTP reader must privatize even a full page containing pending rows.
  constexpr uint32_t boundary = 2 * NC_PAGE_SIZE;
  for (uint32_t n = boundary - MAXM; n <= boundary + MAXM; ++n) {
    const Tokens src = n <= boundary ? Tokens{0,1} : Tokens{0,1,2};
    for (uint32_t pending = 0; pending <= MAXM; ++pending) {
      Pool pool;
      Tokens pages;
      assert(mount_checkpoint_pages(pool, pages, src, n, n - pending));
      assert(pages.size() == src.size());
      for (uint32_t i = 0; i < pages.size(); ++i) {
        const bool shared = (i+1)*NC_PAGE_SIZE <= n-pending;
        assert((pages[i] == src[i]) == shared);
        assert(pool.phys_pages[src[i]].pin == uint32_t(shared));
        assert(pool.phys_pages[src[i]].last_used);
        const auto& page = pool.phys_pages[pages[i]];
        assert(page.pin == 1 && page.last_used);
        assert(page.copied == (shared ? 0u : std::min<uint32_t>(n-i*NC_PAGE_SIZE, NC_PAGE_SIZE)));
      }
    }
  }
  // Fail either allocation of a two-page writable tail. Keep the other
  // reader's pins intact and leave no partial mount or speculative writes.
  for (uint32_t free : {0u,1u}) {
    Pool pool;
    pool.phys_pages[0].pin = pool.phys_pages[4].pin = 1;
    pool.phys_pages[3].pin = 1-free;
    const auto before = pool.phys_pages;
    Tokens pages;
    assert(!mount_checkpoint_pages(pool, pages, Tokens{0,1,2}, boundary+1, boundary-1));
    assert(pool.page_clock == 0);
    assert(pages.empty());
    for (uint32_t i = 0; i < before.size(); ++i)
      assert(pool.phys_pages[i].pin == before[i].pin && !pool.phys_pages[i].copied);
  }
}
} // namespace nemochonk

int main() {
  unsetenv("DANKATTN_NC_LOOKUP_ONLY");
  unsetenv("DANKATTN_NC_ADAPTIVE");
  unsetenv("DANKATTN_NC_CONSTRAINED");
  unsetenv("DANKATTN_NC_FOURTH_MARGIN");
  nemochonk::test_checkpoint_pages();
  nemochonk::test_suffix_lookup();
  nemochonk::test_suffix_resume();
  nemochonk::test_suffix_greedy();
  nemochonk::test_lookup_only();
  nemochonk::test_margin();
  nemochonk::test_gate_drift();
  nemochonk::test_prefix();
  nemochonk::test_min_p();
  nemochonk::test_lane_policy();
  nemochonk::test_policy();
  nemochonk::test_prefill_mtp();
  nemochonk::test_coalesced_mtp_fork();
  nemochonk::test_round_flush();
  nemochonk::test_serve_greedy();
  nemochonk::test_controls();
  nemochonk::test_pack_modes();
  nemochonk::test_shortlist();
  nemochonk::test_resume();
  test_argmax();
  using namespace nemochonk;
  using namespace dankattn;
  static_assert(uint64_t(MAX_CTX)*HEAD_DIM <= UINT32_MAX);
  static_assert(score_bytes(4096) == uint64_t(PFM)*4096*4);
  static_assert(score_bytes(MAX_CTX) == (256ull<<20));
  static_assert(score_rows(MAX_CTX,4096) >= PFM && score_rows(MAX_CTX,MAX_CTX) == 64);
  for (uint32_t cap : {4096u,65536u,65537u,MAX_CTX-1,MAX_CTX}) {
    const uint32_t rows = score_rows(cap,cap);
    assert(rows > 0);
    uint32_t covered = 0;
    for (uint32_t first=0; first<PFM; first+=rows) {
      const auto count = std::min(rows,PFM-first);
      assert(uint64_t(count)*cap*sizeof(uint32_t) <= score_bytes(cap));
      covered += count;
    }
    assert(covered == PFM);
  }
  Model m;
  unsetenv("DANKATTN_MTP_DEPTH");
  assert(Decoder(m,true).mtp_depth==3);
  for (auto bad : {"", "0", "5", "2x"}) {
    setenv("DANKATTN_MTP_DEPTH",bad,1);
    assert(Decoder(m,true).mtp_depth==3);
  }
  for (uint32_t depth=0;depth<=MAX_MTP_DEPTH;++depth) {
    setenv("DANKATTN_MTP_DEPTH",std::to_string(std::max(1u,depth)).c_str(),1);
    Model probe;
    probe.chain=true;
    Decoder dec(probe,true);
    dec.feed(Tokens{10,20,30});
    Tokens expected{40,41,42,43,44};
    expected.resize(depth+1);
    assert(dec.propose(40,depth ? MAXM : 0)==expected);
    assert(probe.waits==1 && probe.predictions==depth && probe.cache_pass==(depth==0));
    assert(Tokens(probe.input,probe.input+3)==Tokens({20,30,40}));
    assert(probe.mtp_pos==3 && dec.pending==0);

    Decoder greedy(probe,true,true);
    auto last=greedy.feed(Tokens{10,20,39});
    uint32_t anchor=greedy.winners[last];
    assert(anchor==40);
    Tokens emitted;
    auto sample=[&](uint32_t row,uint32_t) { return greedy.winners[row]; };
    auto emit=[&](uint32_t t) { emitted.push_back(t); return false; };
    assert(!greedy.round(anchor,depth,sample,emit));
    for (auto& t : expected) ++t;
    assert(emitted==expected && greedy.accepted==depth && !probe.replays);
  }
  unsetenv("DANKATTN_MTP_DEPTH");
  {
    // Repeated suffix at token 37 of the raw_code greedy24 fixture.
    Decoder dec(m,true);
    dec.feed(Tokens{17973,83009,4444,1045,1049,1041,1677,17973,83009});
    assert(dec.propose(4444,MAXM)==Tokens({4444,1045,1049,1041}));
    assert(dec.lookup_rounds==1 && m.cache_pass);
  }
  for (bool overlay : {false,true}) {
    Model probe;
    probe.has_mtp=overlay;
    Decoder dec(probe,true);
    Tokens prompt;
    for (uint32_t t=10;t<42;++t) prompt.push_back(t);
    for (uint32_t t=10;t<25;++t) prompt.push_back(t);
    dec.feed(prompt);
    auto v=dec.propose(25,100);
    assert(v==Tokens(prompt.begin()+15,prompt.begin()+15+MAXM));
    assert(dec.lookup_rounds==1 && probe.predictions==0);
    if (overlay) assert(probe.cache_pass && probe.mtp_pos==probe.pos && !dec.pending);
    // Reject the second lookup token, then resume MTP from just the committed rows.
    Decoder retry(probe,true);
    retry.feed(prompt);
    uint32_t anchor=25;
    auto sample=[](uint32_t row, uint32_t) { return row ? 99u : 26u; };
    auto emit=[](uint32_t) { return false; };
    assert(!retry.round(anchor,5,sample,emit));
    assert(retry.lookup_rounds==1 && retry.lookup_tokens==5 && retry.proposed==5 && retry.accepted==1);
    assert(probe.replays==1 && probe.pos==prompt.size()+2 && anchor==99);
    assert(probe.read_base==0 && probe.write_base==0);
    if (overlay) {
      assert(retry.propose(anchor,3)==Tokens({99,100,100,100}));
      assert(probe.mtp_pos==probe.pos && !probe.cache_pass);
      assert(probe.input[0]==26 && probe.input[1]==99);
    }
  }
  // A saved bank must survive several single-row steps in vtest/pfcheck.
  m.banks=2;
  for (auto base : {0u,N_GDP}) {
    assert(m.read_base==base);
    m.save();
    assert(m.write_base==N_GDP-base);
    m.step(Tokens{42});
    m.step(Tokens{43});
    assert(m.read_base==N_GDP-base);
    m.restore();
    assert(m.read_base==base && m.write_base==base && m.pos==m.saved_pos);
    m.save();
    m.step(Tokens{42,43});
  }
  m.banks=2+NC_GDP_PREFIXES;
  sched::Inbox in;
  GpuSampler sampler;
  sched::Req q;
  q.flags=1;
  q.temp=1; // Exercise the scripted sampler for rejection and stop cases.
  sched::samples.assign(16,100);
  for (auto n : {1u,16u,17u,511u,512u,513u,528u,529u,PFM-1,PFM,PFM+1,PFM+MAXM,PFM+MAXM+1,3072u,MAX_CTX-8}) {
    q.ids.assign(n,100);
    for (auto limit : {0u,1u,2u,8u,UINT32_MAX}) {
      if (limit==UINT32_MAX && n!=MAX_CTX-8) continue;
      q.max_new=limit;
      request(m,in,q,sampler);
      assert(in.generated==std::min(limit,MAX_CTX-n) && m.replays==0);
      assert(m.pos==n+(in.generated ? in.generated-1 : 0));
    }
  }
  m.has_mtp=false;
  q.max_new=8;
  for (auto n : {1,20}) {
    q.ids.assign(n,100);
    request(m,in,q,sampler);
    assert(in.generated==8 && in.accepted>0);
  }
  m.has_mtp=true;
  q.ids.assign(INDEX_TOPK-2,100);
  sched::samples[1]=101; // reject first draft after crossing 2048
  request(m,in,q,sampler);
  assert(!m.replays && m.saved_pos>=INDEX_TOPK-1 && in.generated==8);
  sched::samples[1]=100;
  sched::samples[2]=EOS;
  request(m,in,q,sampler);
  assert(!m.replays && m.pos==INDEX_TOPK && in.generated==2 && in.accepted==1);
  m.draft_token=EOS;
  sched::samples[1]=EOS;
  request(m,in,q,sampler);
  assert(in.generated==1 && in.accepted==0);
  m.draft_token=100;
  q.flags=5; q.budget=5; q.force={THINK_END};
  sched::samples={THINK,100,THINK_END,100,100,100,100,100};
  request(m,in,q,sampler);
  assert(in.generated==8 && !m.replays);
  q.flags=129; q.ids.assign(PFM+1,100);
  m.cancel=&q.cancel;
  for (bool pf : {true,false}) {
    m.cancel_prefill=pf;
    q.cancel=false;
    request(m,in,q,sampler);
    assert(q.cancel && in.generated==(pf ? 0u : 1u) && m.replays==0);
    if (pf) assert(m.pos==PFM);
  }
  m.reset();
  proto::VisImg a{1,4,2,1}, b{1,2,2,5};
  a.pixels.resize(8*768); b.pixels.resize(4*768);
  Tokens ids={1,IMG,IMG_BREAK,IMG,IMG_END,IMG,IMG_END};
  assert(!m.images(ids,{a,b}).empty());
  m.vision=std::make_shared<NcVision>();
  assert(m.images(ids,{a,b}).empty() && m.slot.image_positions==Tokens({1,3,5}));
  for (auto images : {std::vector{a},std::vector{a,a},std::vector{b,a}}) {
    m.reset();
    assert(!m.images(ids,images).empty());
  }
  for (auto i : {2,4,6}) {
    m.reset();
    auto bad=ids;
    bad[i]=i==2 ? IMG_END : IMG_BREAK;
    assert(!m.images(bad,{a,b}).empty());
  }
}
