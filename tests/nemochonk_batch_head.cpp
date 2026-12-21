// Run via nemochonk_decoder.py. Execute production W8 shader functions with
// CPU stand-ins for vector operations, group memory and SIMD shuffles.
#include "engine/nemochonk/config.h"
#include "engine/nemochonk/kernel_args.h"
#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

using uint = uint32_t;
using ushort = uint16_t;
using half = float; // Test scales are exactly representable powers of two.
struct half4 { half v[4]; half4(half s=0) : v{s,s,s,s} {} half operator[](uint i) const { return v[i]; } };
struct char4 { int8_t x,y,z,w; };
struct float2 { float x,y; float2(float a,float b) : x(a),y(b) {} };
struct float4 {
  float x,y,z,w;
  float4() = default;
  float4(float a,float b,float c,float d) : x(a),y(b),z(c),w(d) {}
  explicit float4(char4 a) : x(a.x),y(a.y),z(a.z),w(a.w) {}
  float4 operator*(float s) const { return {x*s,y*s,z*s,w*s}; }
};
static float4 fma(float4 a,float4 b,float4 c) {
  return {std::fma(a.x,b.x,c.x),std::fma(a.y,b.y,c.y),
          std::fma(a.z,b.z,c.z),std::fma(a.w,b.w,c.w)};
}
template<class T> T as_type(float x) { return std::bit_cast<T>(x); }
static uint current, stage;
static float simd_shuffle_xor(float v, ushort mask) {
  static float sent[2*2*4*5][32];
  assert(stage < 80 && mask == (16u >> (stage%5)));
  auto& row = sent[stage++];
  row[current] = v;
  return current & mask ? 0 : row[current^mask];
}
static NcWinner nc_group_best(NcWinner v, NcWinner* tmp, ushort tid) {
  return tmp[0] = tid == 255 ? v : nc_best(tmp[0],v);
}
static NcWinner nc_head_merge(NcWinner a, NcWinner b) { return nc_best(a,b); }
#define kernel
#define thread
#define device
#define constant const
#define threadgroup static
#define threadgroup_barrier(flags) ((void)0)
#include "w8_head.inc"
#undef thread
#undef device
#undef constant
#undef kernel
#undef threadgroup

// Descending order supplies lane zero with all its shuffle partners and
// SIMD group zero with the other groups' winners.
template<class F> void dispatch(uint groups,F f) {
  for (uint g=0;g<groups;++g) for (uint t=128;t--;) {
    current=t%32;
    stage=0;
    f(g,t/32,current);
  }
}

static void check(uint K, uint vocab, std::vector<uint> sizes, bool tie) {
  const uint stride=K/4;
  std::mt19937 rng(71);
  std::vector<float4> hidden(16*stride), x(4*stride);
  std::vector<char4> w(vocab*stride);
  std::vector<half4> scales(vocab*K/256);
  auto byte=[&] { return int8_t(int(rng()%255)-127); };
  for (auto& v:w) v={byte(),byte(),byte(),byte()};
  for (auto& s:scales) for (auto& v:s.v) v=std::ldexp(1.f,-int(rng()%12));
  auto sc=reinterpret_cast<const half*>(scales.data());
  std::vector<uint> ids(vocab);
  std::iota(ids.begin(),ids.end(),0);
  std::shuffle(ids.begin(),ids.end(),rng);
  for (uint rows:{2u,3u,4u}) for (uint n:sizes) {
    NcDraftBatch a{rows,n!=vocab,n,K,{2,3,7,13},{1,5,8,14}};
    for (auto& v:hidden) v=tie ? float4{} : float4(char4{byte(),byte(),byte(),byte()});
    uint tokens[16];
    std::fill_n(tokens,16,UINT32_MAX);
    const uint groups=(n+15)/16;
    std::vector<NcWinner> parts(groups*rows), solo(NC_LM_PARTS);
    for (uint r=0;r<rows;++r) for (uint t=0;t<256;++t)
      nc_w8_batch_gather(hidden.data(),x.data(),a,r,t);
    dispatch(groups,[&](uint g,uint sg,uint lane) {
      nc_w8_batch_head(x.data(),w.data(),sc,parts.data(),ids.data(),a,g,sg,lane);
    });
    for (uint r=0;r<rows;++r) {
      for (uint t=256;t--;) nc_w8_batch_final(parts.data(),tokens,a,r,t);
      auto src=hidden.data()+a.src[r]*stride;
      NcWinner tmp[4];
      dispatch(groups,[&](uint g,uint sg,uint lane) {
        if (a.indexed)
          nc_w8_head<true>(src,w.data(),sc,solo.data(),{n,K,1,1},ids.data(),
                           tmp,NcWinner{0,UINT32_MAX},g,sg,lane);
        else
          nc_w8_head<false>(src,w.data(),sc,solo.data(),{n,K,1,1},nullptr,
                            tmp,NcWinner{0,UINT32_MAX},g,sg,lane);
      });
      NcWinner best{0,UINT32_MAX};
      for (uint g=0;g<groups;++g) {
        const auto got=parts[r*groups+g];
        assert(got.key==solo[g].key && got.token==solo[g].token);
        best=nc_best(best,solo[g]);
      }
      assert(tokens[a.dst[r]]==best.token);
      if (tie) assert(best.token==(a.indexed ? *std::min_element(ids.begin(),ids.begin()+n) : 0));
      tokens[a.dst[r]]=UINT32_MAX;
    }
    for (auto t:tokens) assert(t==UINT32_MAX);
  }
}

int main() {
  for (bool tie:{false,true}) check(nemochonk::D,80,{1,15,17,63,80},tie);
  // Exercise multi-iteration final reductions and an odd shortlist tail.
  check(256,32784,{32769},false);
}
