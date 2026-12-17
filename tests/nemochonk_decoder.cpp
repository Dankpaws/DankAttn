// CPU harness. The Python test supplies the production request, draft and image functions.
#include "engine/core/proto.h"
#include "engine/lookup.h"
#include "engine/nemochonk/config.h"
#include "engine/nemochonk/kernel_args.h"
#include "engine/nemochonk/vision.h"
#include <bit>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>

namespace mtl { [[noreturn]] void die(const char*) { std::abort(); } }

namespace dankattn {
struct GpuSampler {};
namespace sched {
using Req = proto::Request;
struct Inbox {
  void forget(uint32_t) { assert(false); }
  bool pop_ctrl(uint32_t, std::atomic<bool>&, bool&, std::vector<uint32_t>&) { return false; }
  uint32_t generated = 0, accepted = 0;
};
bool is_stop_token(uint32_t eos, Req&, uint32_t t) { return t == eos; }
std::vector<uint32_t> samples;
uint32_t sample_row_exact(Req& q, GpuSampler&, int, int, size_t offset, uint32_t vocab,
                          std::vector<uint32_t>*, float, uint32_t pos, float&, auto&, int*) {
  assert(!q.cancel && offset < size_t(nemochonk::MAXM)*vocab*4);
  return samples.at(pos - q.ids.size());
}
void finish_request(Inbox& in, Req&, int, uint32_t count, uint32_t, uint32_t accepted, auto...) {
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
struct Model {
  int C=0, logits=0, gpu=0;
  uint32_t cap=MAX_CTX, pos=0, mtp_pos=0, saved_pos=0, saved_mtp=0, replays=0, draft_token=100;
  uint32_t ng=N_GDP, read_base=0, write_base=0, saved_base=0;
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
  void reset() { pos=mtp_pos=replays=read_base=write_base=0; slot={}; }
  void save();
  void restore();
  void step(Rows ids, bool logits=true, bool prefill=false) {
    assert(!ids.empty() && ids.size() <= (logits ? MAXM : PFM));
    assert(pos+ids.size() <= cap);
    read_base=write_base;
    if (!logits && !prefill) ++replays; // replay after rollback
    pos+=ids.size();
    if (cancel && prefill==cancel_prefill) *cancel=true;
  }
  uint32_t winners[MAXM];
  Rows step_greedy(Rows ids, bool prefill=false) {
    step(ids,true,prefill);
    for (size_t i=0; i<ids.size(); ++i) winners[i]=ids[i]+1;
    return Rows(winners,ids.size());
  }
  Tokens draft_multi(Rows ids, uint32_t depth);

  // Stand in for the encoder while running the production draft_multi loop.
  struct Buffer { uint32_t* contents; };
  struct Raw { Buffer b; size_t off=0, bytes=0; };
  uint32_t input[PFM], output[MAX_MTP_DEPTH], hidden, draft_hidden;
  uint32_t M=0, waits=0, predictions=0, last_rows=0, next=0;
  bool chain=false, cache_pass=false;
  Buffer tmp(std::string_view key, size_t bytes=0) {
    if (key=="ids") return {input};
    if (key=="hidden") return {&hidden};
    if (key=="draft_hidden") return {&draft_hidden};
    assert(key=="draft_tokens" && bytes==sizeof(output));
    return {output};
  }
  void begin(uint32_t rows) {
    assert(!M && mtp_pos+rows==pos);
    M=rows;
    predictions=0;
  }
  void mtp(Buffer ids, Buffer h, uint32_t start, bool cache_only) {
    cache_pass=cache_only;
    assert(ids.contents==input && h.contents==&hidden && start==mtp_pos);
    next=input[M-1]+1;
    last_rows=M;
  }
  void mtp(Raw ids, Raw h, uint32_t start) {
    assert(M==1 && predictions && start==pos+predictions-1 && start<cap);
    assert(ids.b.contents==output && ids.off==(predictions-1)*4);
    assert(h.b.contents==&draft_hidden && h.off==(last_rows-1)*D*4);
    next=output[predictions-1]+1;
    last_rows=M;
  }
  void nc_argmax_vocab(Raw token) {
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
  logits[999]=-0.f;
  logits[1000]=0.f;
  check();
  logits[3]=std::numeric_limits<float>::quiet_NaN();
  logits[2047]=logits[2048]=logits.back()=42;
  check();
  logits[0]=logits[3];
  check();
}

int main() {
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
  sched::Inbox in;
  GpuSampler sampler;
  sched::Req q;
  q.flags=1;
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
  assert(m.replays==1 && m.saved_pos>=INDEX_TOPK-1 && in.generated==8);
  sched::samples[1]=100;
  sched::samples[2]=EOS;
  request(m,in,q,sampler);
  assert(m.replays==1 && m.pos==INDEX_TOPK && in.generated==2 && in.accepted==1);
  m.draft_token=EOS;
  sched::samples[1]=EOS;
  request(m,in,q,sampler);
  assert(in.generated==1 && in.accepted==0);
  m.draft_token=100;
  q.flags=5; q.budget=5; q.force={THINK_END};
  sched::samples={THINK,100,THINK_END,100,100,100,100,100};
  request(m,in,q,sampler);
  assert(in.generated==8 && m.replays==1);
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
