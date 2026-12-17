// c++ -std=c++20 -O2 -Wno-attributes -Wno-unknown-pragmas tests/nemochonk_bf16.cpp -o /tmp/nc && /tmp/nc
// Execute the decode shader with CPU stand-ins for Metal types and SIMD shuffles.
#include "../engine/nemochonk/config.h"
#include "../engine/nemochonk/kernel_args.h"
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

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
template<class T> static T as_type(uint2 v) { return std::bit_cast<T>(v); }

// Run the low half once to supply the high half's weight exchanges.
// The descending pass then has all the partners needed by lane zero.
static uint current, stage, step;
static uint2 simd_shuffle_xor(uint2 v, ushort mask) {
  static uint2 sent[D/256][32];
  assert(mask == 16 && step < D/256);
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
#define device
#define constant const
#define kernel
#include "../engine/kernels/nemochonk_bf16.metal"
#undef kernel
#undef constant
#undef device

static std::vector<float> run(const float4* x, const bfloat4* w, NcBf16Args a) {
  std::vector<float> y(a.N*a.M, NAN);
  std::vector<uint4> packed(a.N*a.K/8);
  for (uint i=0; i<packed.size(); ++i)
    packed[i]={std::bit_cast<uint2>(w[2*i]),std::bit_cast<uint2>(w[2*i+1])};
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

int main() {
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
