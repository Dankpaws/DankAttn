// c++ -std=c++20 -O2 -Wno-attributes -Wno-unknown-pragmas tests/nemochonk_bf16.cpp -o /tmp/nc && /tmp/nc
// Execute the decode shader with CPU stand-ins for Metal types and SIMD shuffles.
#include "../engine/nemochonk/config.h"
#include "../engine/nemochonk/kernel_args.h"
#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using std::isfinite;

using namespace nemochonk;
using uint = uint32_t;
using ushort = uint16_t;
struct uint2 { uint x, y; };
struct bfloat {
  ushort bits;
  bfloat(float x = 0) {
    uint u = std::bit_cast<uint>(x);
    bits = (u + 0x7fffu + ((u >> 16) & 1)) >> 16;
  }
  operator float() const { return std::bit_cast<float>(uint(bits) << 16); }
};
struct float4 { float x, y, z, w; };
struct bfloat4 {
  bfloat x, y, z, w;
  operator float4() const { return {x,y,z,w}; }
};
static float4 fma(float4 a, float4 b, float4 c) {
  return {std::fma(a.x,b.x,c.x), std::fma(a.y,b.y,c.y),
          std::fma(a.z,b.z,c.z), std::fma(a.w,b.w,c.w)};
}

struct uint4 { uint2 xy, zw; };
template<class T, class U> static T as_type(U v) { return std::bit_cast<T>(v); }

// Run the low half once to supply the high half's weight exchanges.
// The descending pass then has all the partners needed by lane zero.
static uint current, stage, step;
static uint2 simd_shuffle_xor(uint2 v, ushort mask) {
  static uint2 sent[4*D/256][32];
  assert(mask == 16 && step < 4*D/256);
  auto& values = sent[step++];
  values[current] = v;
  return values[current ^ mask];
}

// Only lane zero publishes. Visit lanes in descending order so every
// higher partner in its reduction tree has already supplied its value.
static float simd_shuffle_xor(float s, ushort mask) {
  static float partial[4*5][32];
  constexpr ushort masks[] = {8,4,2,1,16};
  assert(stage < 20 && mask == masks[stage % 5]);
  auto& values = partial[stage++];
  values[current] = s;
  return !(current & mask) ? values[current ^ mask] : 0;
}
// Visit threads in descending order so thread zero receives the whole group.
static inline NcWinner nc_group_best(NcWinner v, NcWinner* tmp, ushort tid) {
  if (tid == 255) tmp[0] = v;
  else tmp[0] = nc_best(tmp[0],v);
  return tmp[0];
}

// Run SIMD groups in descending order so group zero sees all four winners.
#define threadgroup static
#define threadgroup_barrier(flags) ((void)0)
#define device
#define constant const
#define kernel
#include "../engine/kernels/nemochonk_bf16.metal"
#undef kernel
#undef constant
#undef device
#undef threadgroup_barrier
#undef threadgroup

static void check_greedy() {
  std::vector<uint> bits(MAXM*VOCAB, std::bit_cast<uint>(-INFINITY));
  std::vector<NcWinner> parts(MAXM*NC_LOGIT_PARTS);
  uint tokens[MAXM];
  std::mt19937 rng(42);
  for (uint r=0; r<MAXM; ++r) {
    uint* row=bits.data()+r*VOCAB;
    if (r==1) row[VOCAB-1]=std::bit_cast<uint>(-1.f);
    if (r==2) row[1023]=row[1024]=row[VOCAB-1]=std::bit_cast<uint>(42.f);
    if (r==3) { row[255]=0x80000000u; row[256]=0; } // signed zero tie
    if (r==4) { row[0]=0xffc00000u; row[1]=0x7f800000u; } // leading NaN wins
    if (r==5) { row[1]=0x7fc00000u; row[2]=0; row[3]=1; } // subnormal wins
    if (r>=6) std::generate(row,row+VOCAB,[&]{return rng();});
    for (uint g=0; g<NC_LOGIT_PARTS; ++g)
      for (int t=255; t>=0; --t)
        nc_argmax_logits(bits.data(),parts.data(),{g,r},t);
  }
  for (uint r=0; r<MAXM; ++r) {
    for (int t=255; t>=0; --t)
      nc_argmax_logits_final(parts.data(),tokens,r,t);
    const uint* row=bits.data()+r*VOCAB;
    uint best=0;
    for (uint i=1; i<VOCAB; ++i)
      if (std::bit_cast<float>(row[i])>std::bit_cast<float>(row[best])) best=i;
    assert(tokens[r]==best);
  }
}

static std::vector<uint4> pack(const bfloat4* w, NcBf16Args a) {
  std::vector<uint4> packed(a.N*a.K/8);
  for (uint i=0; i<packed.size(); ++i)
    packed[i]={std::bit_cast<uint2>(w[2*i]),std::bit_cast<uint2>(w[2*i+1])};
  return packed;
}

static std::vector<float> run(const float4* x, const bfloat4* w, NcBf16Args a) {
  std::vector<float> y(a.N*a.M, NAN);
  auto packed=pack(w,a);
  auto shader = a.M == 1 ? nc_bf16_mm : nc_bf16_verify;
  for (uint m=0; m<a.M; m+=4)
    for (uint n=0; n<a.N; ++n) {
      auto visit = [&](uint lane) {
        current=lane;
        stage=step=0;
        shader(x,packed.data(),y.data(),a,{n/4,m/4},n%4,current);
        assert(step == a.K/256);
      };
      for (int l=15; l>=0; --l) visit(l);
      for (int l=31; l>=0; --l) visit(l);
    }
  return y;
}

// Original bfloat4 shader, including its lane assignment and summation tree.
static float baseline(const float4* x, const bfloat4* w, uint k) {
  float sums[32];
  for (uint lane=0; lane<32; ++lane) {
    float4 acc{};
    for (uint q=lane; q<k/4; q+=32) acc=fma(x[q],float4(w[q]),acc);
    sums[lane]=(acc.x+acc.y)+(acc.z+acc.w);
  }
  for (uint mask=16; mask; mask>>=1)
    for (uint i=0; i<mask; ++i) sums[i]+=sums[i+mask];
  return sums[0];
}

// mm2 has one slice and four ordered splits (one for logits). Scalar
// emulation is exact for fixtures where every partial is representable.
// Arbitrary matmul2d internal summation cannot be inferred on Linux.
static float mm2(const float4* x, const bfloat4* w, uint k, uint splits) {
  float sum=0;
  for (uint i=0; i<splits; ++i) {
    float part=0;
    for (uint j=i*k/4/splits; j<(i+1)*k/4/splits; ++j) {
      part=std::fma(x[j].x,float(w[j].x),part);
      part=std::fma(x[j].y,float(w[j].y),part);
      part=std::fma(x[j].z,float(w[j].z),part);
      part=std::fma(x[j].w,float(w[j].w),part);
    }
    sum+=part;
  }
  return sum;
}

static void check(uint k, bool exact) {
  constexpr uint n=8;
  std::mt19937 rng(123);
  auto value = [&]() -> float {
    int v=int(rng()%63)-31;
    return exact ? v : std::ldexp(float(v),int(rng()%30)-12);
  };
  std::vector<float4> x(MAXM*k/4);
  std::vector<bfloat4> w(n*k/4);
  for (auto& q:x) q={value(),value(),value(),value()};
  for (auto& q:w) q={value(),value(),value(),value()};
  auto fp=run(x.data(),w.data(),{n,k,MAXM,1});
  auto bf=run(x.data(),w.data(),{n,k,MAXM,0});
  for (uint i=0; i<n*MAXM; ++i) {
    assert(std::isfinite(fp[i]) && bf[i]==float(bfloat(fp[i])));
    auto row=x.data()+i/n*k/4;
    auto col=w.data()+i%n*k/4;
    assert(std::bit_cast<uint>(fp[i])==std::bit_cast<uint>(baseline(row,col,k)));
    if (exact) {
      assert(fp[i]==mm2(row,col,k,1));
      assert(bf[i]==float(bfloat(mm2(row,col,k,4))));
    }
  }
  assert(fp!=bf);
  for (uint logits:{0u,1u}) {
    const auto& ref=logits ? fp : bf;
    for (uint m=1; m<=MAXM; ++m) {
      auto y=run(x.data(),w.data(),{n,k,m,logits});
      for (uint i=0; i<m*n; ++i)
        assert(std::bit_cast<uint>(y[i])==std::bit_cast<uint>(ref[i]));
      auto single=run(x.data()+(m-1)*k/4,w.data(),{n,k,1,logits});
      for (uint j=0; j<n; ++j)
        assert(std::bit_cast<uint>(single[j])==std::bit_cast<uint>(ref[(m-1)*n+j]));
    }
  }
}

static void check_lmhead(uint n, uint k, bool tie) {
  std::mt19937 rng(17);
  auto value = [&]() { return float(int(rng()%31)-15); };
  std::vector<float4> x(k/4);
  std::vector<bfloat4> w(n*k/4);
  for (auto& q:x) q={value(),value(),value(),value()};
  for (auto& q:w) q={value(),value(),value(),value()};
  x[0]={1,1,1,1};
  if (tie) {
    // A BF16-rounded logit would incorrectly tie token zero with the maxima.
    for (uint t:{0u, 13u, 14u, 15u, 16u, n-1}) {
      std::fill_n(w.data()+t*k/4,k/4,bfloat4{});
      w[t*k/4]={0x1p20f, float(t!=0), 0, 0};
    }
  }
  NcBf16Args a{n,k,1,1};
  auto logits=run(x.data(),w.data(),a);
  NcWinner old{0,UINT32_MAX};
  for (uint base=0; base<n; base+=1024) {
    NcWinner part{0,UINT32_MAX};
    for (uint lane=0; lane<256; ++lane)
      for (uint i=base+lane; i<base+1024; i+=256)
        part=nc_best(part,nc_candidate(std::bit_cast<uint>(logits[i]),i));
    old=nc_best(old,part);
  }
  auto packed=pack(w.data(),a);
  std::vector<NcWinner> parts(n/16);
  for (uint g=0; g<n/16; ++g) {
    for (int sg=3; sg>=0; --sg) {
      auto visit = [&](uint lane) {
        current=lane;
        stage=step=0;
        nc_bf16_lmhead_argmax(x.data(),packed.data(),parts.data(),a,g,sg,lane);
        assert(step==4*k/256 && stage==20);
      };
      for (int l=15; l>=0; --l) visit(l);
      for (int l=31; l>=0; --l) visit(l);
    }
    NcWinner ref{0,UINT32_MAX};
    for (uint i=g*16; i<g*16+16; ++i)
      ref=nc_best(ref,nc_candidate(std::bit_cast<uint>(logits[i]),i));
    assert(ref.key==parts[g].key && ref.token==parts[g].token);
  }
  NcWinner winner{0,UINT32_MAX};
  for (uint lane=0; lane<256; ++lane) {
    NcWinner v=parts[lane];
    for (uint i=lane+256; i<parts.size(); i+=256) v=nc_best(v,parts[i]);
    winner=nc_best(winner,v);
  }
  assert(winner.token==old.token && winner.key==old.key);
  if (tie) assert(winner.token==13);
}

int main() {
  check_greedy();
  static_assert(VOCAB==NC_LM_PARTS*16);
  check_lmhead(4096,D,false);
  check_lmhead(4096,D,true);
  check_lmhead(VOCAB,256,true);
  puts("Fused LM head matched all partial winners and draft tokens");
  static_assert(LATENT%256==0 && O_GATE%256==0 && D%256==0 && MAXM==16);
  for (uint k:{LATENT,O_GATE,D}) {
    check(k,true);
    check(k,false);
  }
  puts("Exact-sum mm2 fixtures and rounding passed. CPU M=1..16 max_abs 0.000e+00");

  // One nonzero product per split. The ordered join loses the unit,
  // whereas lane zero cancels the large terms before adding lane one.
  std::vector<float4> x(D/4,{1,1,1,1});
  std::vector<bfloat4> w(4*D/4);
  w[0].x=0x1p25f;
  w[D/16+1].x=1;
  w[D/8].x=-0x1p25f;
  w[D/4]={256,1,0,0};
  w[D/2]={256,3,0,0};
  auto rounded=run(x.data(),w.data(),{4,D,1,0});
  auto logits=run(x.data(),w.data(),{4,D,1,1});
  assert(rounded[1]==256 && rounded[2]==260);
  assert(logits[1]==257 && logits[2]==259);
  float old=mm2(x.data(),w.data(),D,4);
  float now=rounded[0];
  assert(old==0 && now==1);
  printf("Cancellation example: mm2 join %.0f, nc_bf16_mm %.0f\n",old,now);
}
