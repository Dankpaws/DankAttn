// CPU harness. The Python test supplies the production request and image functions.
#include "engine/core/proto.h"
#include "engine/lookup.h"
#include "engine/nemochonk/config.h"
#include "engine/nemochonk/vision.h"
#include <bit>
#include <cassert>
#include <span>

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
  uint32_t cap=MAX_CTX, pos=0, mtp_pos=0, saved=0, restores=0, draft_token=100;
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
  void reset() { pos=mtp_pos=restores=0; slot={}; }
  void save() { saved=pos; }
  void restore() { pos=saved; ++restores; }
  void step(Rows ids, bool logits=true, bool prefill=false) {
    assert(!ids.empty() && ids.size() <= (logits ? MAXM : PFM));
    assert(pos+ids.size() <= cap);
    pos+=ids.size();
    if (cancel && prefill==cancel_prefill) *cancel=true;
  }
  uint32_t draft(Rows ids, bool deeper, bool predict) {
    assert(has_mtp && !ids.empty() && ids.size() <= (predict ? MAXM : PFM));
    assert(deeper ? ids.size()==1 : mtp_pos+ids.size()==pos);
    mtp_pos+=ids.size();
    assert(mtp_pos<=cap);
    return draft_token;
  }
};
#include "engine/nemochonk/spec.inc"
#include "request_and_images.inc"
}

int main() {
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
  sched::Inbox in;
  GpuSampler sampler;
  sched::Req q;
  q.flags=1;
  sched::samples.assign(16,100);
  for (auto n : {1u,16u,17u,511u,512u,513u,528u,529u,PFM-1,PFM,PFM+1,PFM+MAXM,PFM+MAXM+1,2047u,2048u,2049u,MAX_CTX-8}) {
    q.ids.assign(n,100);
    for (auto limit : {0u,1u,2u,8u,UINT32_MAX}) {
      if (limit==UINT32_MAX && n!=MAX_CTX-8) continue;
      q.max_new=limit;
      request(m,in,q,sampler);
      assert(in.generated==std::min(limit,MAX_CTX-n));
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
  assert(m.restores==1 && m.saved>=INDEX_TOPK-1 && in.generated==8);
  sched::samples[1]=100;
  sched::samples[2]=EOS;
  request(m,in,q,sampler);
  assert(m.restores==1 && m.pos==INDEX_TOPK && in.generated==2 && in.accepted==1);
  m.draft_token=EOS;
  sched::samples[1]=EOS;
  request(m,in,q,sampler);
  assert(in.generated==1 && in.accepted==0);
  m.draft_token=100;
  q.flags=5; q.budget=5; q.force={THINK_END};
  sched::samples={THINK,100,THINK_END,100,100,100,100,100};
  request(m,in,q,sampler);
  assert(in.generated==8 && m.restores==1);
  q.flags=129; q.ids.assign(1025,100);
  m.cancel=&q.cancel;
  for (bool pf : {true,false}) {
    m.cancel_prefill=pf;
    q.cancel=false;
    request(m,in,q,sampler);
    assert(q.cancel && in.generated==(pf ? 0u : 1u) && m.restores==0);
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
