// c++ -std=c++20 -O2 -Wno-attributes -Wno-unknown-pragmas tests/nemochonk_mxfp8.cpp -o /tmp/mx && /tmp/mx
#include "../engine/nemochonk/config.h"
#include "../engine/nemochonk/kernel_args.h"
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace nemochonk;
using uint = uint32_t;
using ushort = uint16_t;
using uchar = uint8_t;
struct uint2 { uint x, y; };
using uint4 = std::array<uint,4>;
struct float4 { float x, y, z, w; };
using std::fma;
template<class T> static T as_type(uint x) { return std::bit_cast<T>(x); }
struct bfloat {
  ushort bits;
  bfloat(float x = 0) {
    uint u = std::bit_cast<uint>(x);
    bits = (u + 0x7fffu + ((u >> 16) & 1)) >> 16;
  }
  operator float() const { return as_type<float>(uint(bits) << 16); }
};
struct bfloat4 {
  bfloat v[4];
  operator float4() const { return {v[0],v[1],v[2],v[3]}; }
};
static float dot(float4 x, float4 w) {
  return (x.x*w.x+x.y*w.y)+(x.z*w.z+x.w*w.w);
}
// common.metal, restricted to one 16-row fragment.
static uint frag_off(uint m, uint k, uint) {
  uint l = ((k>>2)&1) | ((m&3)<<1) | (k&8) | ((m&4)<<2);
  return (k>>5)*512 + l*16 + (k&3) + ((m&8)>>1) + ((k&16)>>1);
}

// Descending lane order supplies every partner needed by lane zero.
static uint current, stage;
static float simd_shuffle_xor(float s, ushort mask) {
  static float partial[4*4*5][32];
  assert(stage < 80 && mask == (16 >> (stage%5)));
  auto& values = partial[stage++];
  values[current] = s;
  return current < mask ? values[current ^ mask] : 0;
}
#define device
#define constant const
#define kernel
#include "../engine/kernels/nemochonk_mxfp8.metal"
#undef kernel
#undef constant
#undef device

// Scalar mm2 decode, including its behavior for the two unused NaN codes.
static float decode(uint b) {
  int e = (b>>3)&15, m = b&7;
  float v = e ? std::ldexp(1.0f+m/8.0f,e-7) : m/512.0f;
  return b&128 ? -v : v;
}

static constexpr uint N = 64;
static_assert(MAXM == 16);
static void check(uint K, bool exact) {
  std::mt19937 rng(81);
  std::vector<uint4> w(N*K/16);
  std::vector<uchar> scales(N*K/32);
  std::vector<float> unpacked(N*K), x(MAXM*K);
  for (auto& s : scales) s = 124 + rng()%(exact ? 3 : 10);
  // Walk serialized mm2 lanes and scatter using convert.layout.RN/RK.
  for (uint i=0; i<N*K; ++i) {
    uint tile=i/1024, l=i/32%32, j=i%32;
    uint n=(l/2)%4 + 4*(l/16) + 8*(j/4%4);
    uint k=4*(l%2) + 8*(l/8%2) + j%4 + 16*(j/16);
    uint b=exact ? 48+rng()%16+(rng()%2)*128 : rng()%256;
    w[i/16][i/4%4] |= b << (8*(i%4));
    uint row=tile/(K/32)*32+n, col=tile%(K/32)*32+k;
    unpacked[row*K+col]=std::ldexp(decode(b),int(scales[tile*32+n])-127);
  }
  for (auto& v : x) v=exact ? float(int(rng()%7)-3) : decode(rng()%256);
  auto run = [&](uint start, uint M) {
    std::vector<bfloat4> frag(MAXM*K/4);
    // Invert the left operand lane map independently of frag_off.
    for (uint q=0; q<frag.size(); ++q) {
      uint l=q/4%32, j=q%4;
      uint m=l/2%4+4*(l/16)+8*(j%2), k=q/128*32+4*(l%2)+8*(l/8%2)+16*(j/2);
      for (uint t=0; t<4; ++t)
        frag[q].v[t]=m<M ? x[(start+m)*K+k+t] : NAN;
    }
    std::vector<float> y(M*N,NAN);
    for (uint m=0; m<M; m+=4)
      for (uint g=0; g<N/4; ++g)
        for (int lane=31; lane>=0; --lane) {
          current=lane;
          stage=0;
          if (M == 1)
            nc_mxfp8_mm_m1(frag.data(),w.data(),scales.data(),y.data(),{N,K,M},{g/2,0},g%2,lane);
          else
            nc_mxfp8_mm(frag.data(),w.data(),scales.data(),y.data(),{N,K,M},{g/4,m/4},g%4,lane);
        }
    return y;
  };
  auto ref=run(0,MAXM);
  bool retains_low_bits=false;
  for (uint i=0; i<ref.size(); ++i) {
    assert(std::isfinite(ref[i]));
    retains_low_bits |= ref[i] != float(bfloat(ref[i]));
    // Restricted magnitudes make the entire four-split reference exact.
    // Real matmul2d partials can round differently on unrestricted inputs.
    if (exact) {
      float sum=0;
      for (uint split=0; split<4; ++split) {
        float part=0;
        for (uint k=split*K/4; k<(split+1)*K/4; ++k)
          part=std::fma(x[i/N*K+k],unpacked[i%N*K+k],part);
        sum+=part;
      }
      assert(ref[i]==sum);
    }
  }
  assert(retains_low_bits);
  for (uint m=1; m<=MAXM; ++m) {
    auto prefix=run(0,m), single=run(m-1,1);
    for (uint i=0; i<m*N; ++i)
      assert(std::bit_cast<uint>(prefix[i])==std::bit_cast<uint>(ref[i]));
    for (uint i=0; i<N; ++i)
      assert(std::bit_cast<uint>(single[i])==std::bit_cast<uint>(ref[(m-1)*N+i]));
  }
}

int main() {
  for (uint b=0; b<256; ++b)
    assert(std::bit_cast<uint>(nc_mx_decode(b))==std::bit_cast<uint>(decode(b)));
  for (uint k : {128u,D,SHARED_H,2*D,DENSE_H}) check(k,true);
  check(D,false);
  puts("CPU MXFP8 mm2 exact sums passed. M=1..16 max_abs 0.000e+00");
}
