// c++ -std=c++20 -O2 -Wno-attributes -Wno-unknown-pragmas tests/nemochonk_mxfp4.cpp -o /tmp/mx4 && /tmp/mx4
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
using uchar = uint8_t;
using uint4 = std::array<uint,4>;
struct uint2 { uint x,y; };
struct bfloat {
  ushort bits;
  bfloat(float v=0) {
    uint u = std::bit_cast<uint>(v);
    bits = (u + 0x7fff + ((u >> 16) & 1)) >> 16;
  }
  operator float() const { return std::bit_cast<float>(uint(bits) << 16); }
};
using bfloat4 = std::array<bfloat,4>;
struct float4 {
  float x,y,z,w;
  float4() = default;
  float4(float a,float b,float c,float d): x(a),y(b),z(c),w(d) {}
  explicit float4(bfloat4 a): float4(a[0],a[1],a[2],a[3]) {}
};
static float dot(float4 a,float4 b) {
  return (a.x*b.x+a.y*b.y)+(a.z*b.z+a.w*b.w);
}
using std::fma;
using std::max;
using std::tanh;
template<class T> T as_type(uint u) { return std::bit_cast<T>(u); }
static uint frag_off(uint m,uint k,uint K) {
  uint lane = ((k>>2)&1) | ((m&3)<<1) | (k&8) | ((m&4)<<2);
  return (m/16*K/32+k/32)*512 + lane*16 + (k&3) + ((m&8)>>1) + ((k&16)>>1);
}

// Descending lane order computes the higher XOR partners first. Only
// lanes with bits 0 and 3 clear publish the completed reduction.
static uint current, stage;
static float simd_shuffle_xor(float v,uint mask) {
  static float values[32][32];
  assert(stage<32 && mask==(stage%2 ? 8u : 1u));
  auto& lanes = values[stage++];
  lanes[current]=v;
  return current & mask ? 0 : lanes[current ^ mask];
}

// First pass collects each lane's writes, second pass reads the full TG.
static bool replay;
static float shared[512];
static float activated[32], peak;
static bfloat quantize(float v,float amax) {
  // E4M3 step in original units, including the shared subnormal bin.
  int e=amax ? std::clamp(int(std::ceil(std::log2(double(amax)/448))),-24,15) : 0;
  if (!v) return bfloat(0);
  int step=max(e-9,std::ilogb(v)-3);
  return bfloat(std::ldexp(std::rint(std::ldexp(v,-step)),step));
}
static inline bfloat nc_quant_value(float v,float&,uchar&) {
  if (!replay) return bfloat(0);
  assert(std::bit_cast<uint>(v)==std::bit_cast<uint>(activated[current]));
  // Mirror nc_scale and nc_e4m3 for nonnegative values. The reference
  // above uses the mathematical exponent and rounds in unscaled units.
  uint bits=std::bit_cast<uint>(peak);
  int e=int(bits>>23)-135+int((bits&0x7fffffu)>0x600000u);
  float scale=peak ? std::ldexp(1.f,std::clamp(e,-24,15)) : 1.f;
  float x=std::min(v/scale,448.f);
  int bin=max(int(std::bit_cast<uint>(x)>>23)-121,0);
  float step=std::ldexp(1.f,bin-9);
  return bfloat(std::rint(x/step)*step*scale);
}

// Reconstruct the old row-major W1 store from the completed partials,
// then run nc_relu_quant<true> for all lanes before replaying the SIMD group.
static void unfused(uint sg,float* y) {
  peak=0;
  for (uint l=0; l<32; ++l) {
    const float* p=shared+sg*128+l;
    y[l]=float(bfloat((p[0]+p[32])+(p[64]+p[96])));
    float t=16.f*tanh(y[l]/16.f);
    float h=max(0.f,float(bfloat(t)));
    activated[l]=float(bfloat(h*h));
    peak=max(peak,activated[l]);
  }
}
static void barrier(float* part,uint rows,uint sg,uint n,uint k) {
  if (!replay && !k)
    for (uint r=0; r<rows; ++r)
      for (uint j=0; j<4; ++j) {
        uint i=(r*4+sg)*32+n+8*j;
        shared[i]=part[i];
      }
  std::copy_n(shared,rows*128,part);
}
#define threadgroup_barrier(flags) barrier(part,Rows,sg,n,k)
#define thread
#define device
#define kernel
#define threadgroup
#define constant const
#include "../engine/kernels/nemochonk_mxfp4.metal"
#undef constant
#undef threadgroup
#undef kernel
#undef device
#undef thread
#undef threadgroup_barrier

// Independent mmpg WBITS=41 unpack, one logical (n,k) at a time.
static float reference(const uint4* w,const uchar* s,const float* x,uint n,uint K) {
  constexpr float mag[] = {0,.5,1,1.5,2,3,4,6};
  float sum=0;
  for (uint g=0; g<K/32; ++g) {
    uint tile=n/32*K+32*g;
    float group=0;
    for (uint k=0; k<32; ++k) {
      uint lane=(n%4)*2+(n%8/4)*16+(k/4)%2+(k/8%2)*8;
      uint i=k%4+4*(n%32/8)+16*(k/16);
      uint byte=w[tile+lane][i/8] >> (8*(i%4));
      uint q=(byte >> (i&4)) & 15;
      group += x[g*32+k] * (q&8 ? -mag[q&7] : mag[q]);
    }
    sum=std::fma(group,std::ldexp(1.f,int(s[tile+n%32])-127),sum);
  }
  return sum;
}

static void check(NcMx4Args a) {
  const uint N=a.N,K=a.K,stride=N*K/32;
  std::mt19937 rng(41);
  std::vector<uint4> w(3*stride);
  std::vector<uchar> s(w.size());
  for (auto& words:w) for (auto& v:words) v=rng();
  // Bounded dyadic values keep the scalar reference exact in any sum order.
  for (auto& v:s) v=122+rng()%5;
  std::vector<float> x(MAXM*K);
  for (auto& v:x) v=(int(rng()%31)-15)*.125f;

  auto run = [&](uint count,uint off,uint rows=MAXM) {
    a.M=rows;
    uint slots[]={0,2}, roff[]={0,off}, rcnt[]={off,count};
    std::vector<uint> list(off+count);
    std::vector<bfloat4> frag(((off+count+15)/16)*16*K/4);
    std::vector<float> y((off+count)*N,NAN);
    std::vector<bfloat> packed(a.down ? 0 : ((off+count+15)/16)*16*N,bfloat(-1));
    for (uint i=0; i<count; ++i) {
      uint token=list[off+i]=count-1-i;
      uint src=a.down ? off+i : token;
      for (uint k=0; k<K; ++k)
        frag[frag_off(src,k,K)/4][k%4]=x[token*K+k];
    }
    uint tiles[]={1<<16,(1<<16)+1,(1<<16)+2,(1<<16)+3};
    for (uint t=0; t<(count+3)/4; ++t)
      for (uint nf=0; nf<N/32; ++nf)
        for (bool second:{false,true}) {
          replay=second;
          for (uint sg=0; sg<4; ++sg) {
            uint row=off+t*4+sg;
            bool check_frag=!a.down && replay && row<off+count;
            if (check_frag) unfused(sg,y.data()+row*N+nf*32);
            for (int l=31; l>=0; --l) {
              current=l;
              stage=0;
              uint2 tg{nf,rows<=4 ? 1u : t};
              auto wt=rows<=4 ? nullptr : tiles;
              if (!a.down) {
                if (rows==1)
                  nc_mxfp4_moe_single_relu_frag(w.data(),s.data(),frag.data(),packed.data(),
                                                slots,a,{nf,off},sg,l);
                else
                  nc_mxfp4_moe_mm_relu_frag(w.data(),s.data(),frag.data(),packed.data(),
                                            slots,roff,rcnt,list.data(),wt,a,tg,sg,l);
              } else if (rows==1)
                nc_mxfp4_moe_single(w.data(),s.data(),frag.data(),y.data(),slots,a,{nf,off},sg,l);
              else nc_mxfp4_moe_mm(w.data(),s.data(),frag.data(),y.data(),slots,roff,rcnt,
                                    list.data(),wt,a,tg,sg,l);
            }
            if (check_frag)
              for (uint l=0; l<32; ++l)
                assert(packed[frag_off(row,nf*32+l,N)].bits==quantize(activated[l],peak).bits);
          }
        }
    if (!a.down)
      for (uint row=0; row<packed.size()/N; ++row)
        if (row<off || row>=off+count)
          for (uint col=0; col<N; ++col)
            assert(packed[frag_off(row,col,N)].bits==bfloat(-1).bits);
    for (uint i=0; i<off*N; ++i) assert(std::isnan(y[i]));
    std::vector<float> result(count*N);
    for (uint i=0; i<count; ++i)
      std::copy_n(y.data()+(off+i)*N,N,result.data()+list[off+i]*N);
    return result;
  };
  auto batch=run(MAXM,13);
  float error=0;
  bool rounded=false;
  for (uint i=0; i<MAXM*N; ++i) {
    float v=reference(w.data()+2*stride,s.data()+2*stride,x.data()+i/N*K,i%N,K);
    rounded |= v!=float(bfloat(v));
    assert(std::isfinite(batch[i]));
    error=std::max(error,std::abs(batch[i]-(a.down?v:float(bfloat(v)))));
  }
  assert(rounded && error==0);
  if (!a.down) {
    // Include tiny and zero blocks alongside unsaturated tanh inputs.
    for (uint i=0; i<s.size(); ++i)
      s[i]=i%32==0 ? 0 : 100+rng()%17;
    std::fill_n(s.begin()+2*stride,K,0);
    run(4,15,4);
  }
  // Stress rounding with widely varying exponents and every tail length.
  for (auto& v:s) v=100+rng()%48;
  batch=run(MAXM,13);
  // No tile list for short batches. Exercise every expert occupancy,
  // including singleton experts in multi-token batches.
  for (uint rows=1; rows<=4; ++rows)
    for (uint count=1; count<=rows; ++count) {
      auto small=run(count,rows,rows);
      for (uint i=0; i<count*N; ++i)
        assert(std::bit_cast<uint>(small[i])==std::bit_cast<uint>(batch[i]));
    }
  float worst=0;
  for (uint count=1; count<MAXM; ++count) {
    auto small=run(count,count==1?0:5,max(count,5u));
    for (uint i=0; i<count*N; ++i) {
      assert(std::isfinite(small[i]) && std::isfinite(batch[i]));
      assert(std::bit_cast<uint>(small[i])==std::bit_cast<uint>(batch[i]));
      worst=std::max(worst,std::abs(small[i]-batch[i]));
    }
  }
  printf("W%u N=%u K=%u unpack max_abs %.3e M=1..16 max_abs %.3e\n",
         a.down+1,N,K,error,worst);
  assert(worst==0);
  if (!a.down) puts("Fused vs unfused expert MXFP8 fragments bit-identical");
}

int main() {
  check({EXPERT_H,LATENT,0,MAXM});
  check({LATENT,EXPERT_H,1,MAXM});
  check({768,3072,0,MAXM});
  check({3072,768,1,MAXM});
}
