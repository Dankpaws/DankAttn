// Linux CPU model of prefill fragment loads and tiled attention.
// c++ -std=c++20 -O2 -ffp-contract=off tests/nemochonk_dsa.cpp -o /tmp/dsa && /tmp/dsa
#include "../engine/nemochonk/dsa_args.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using Vec = std::vector<float>;
constexpr int D = 256, T = 32, Cap = 3072;
using Tile = std::array<float,T*D>;

static float bf(float x) {
  auto u = std::bit_cast<uint32_t>(x);
  return std::bit_cast<float>((u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u);
}

struct Cache {
  std::vector<uint8_t> bytes;
  Vec scales, values;
  Cache(std::mt19937& rng) : bytes(Cap*D), scales(Cap*2), values(Cap*D) {
    for (auto& x : bytes) x = (rng()%127) | (rng()&128);
    for (auto& x : scales) x = std::ldexp(1.f,-8-int(rng()%4));
    for (auto& x : values) x = bf(std::uniform_real_distribution<float>(-1,1)(rng));
  }
  float expand(uint8_t x, int off) const {
    unsigned m = x & 127;
    float v = m < 8 ? m/512.f : std::bit_cast<float>((m+960u)<<20);
    return bf((x & 128 ? -v : v)*scales[off/128]);
  }
  float get(int off, bool fp8) const {
    return fp8 ? expand(bytes[off],off) : values[off];
  }
};

static int m0(int l) { return ((l>>1)&3)+4*(l>>4); }
static int n0(int l) { return 4*(l&1)+8*((l>>3)&1); }

template<bool Sparse>
static void load(Tile& k, Tile& v, const Cache& K, const Cache& V, bool fp8,
                 const int* selected, int j0, int n) {
  int index[T]{};
  if (Sparse) std::copy_n(selected+j0,T,index);
  for (int sg=0; sg<4; ++sg) for (int c=0; c<2; ++c) {
    int d = sg*64+c*32;
    for (int l=0; l<T; ++l) for (int b=0; b<4; ++b) {
      int col = m0(l)+8*b, token = Sparse ? index[col] : j0+col;
      for (int u=0; u<2; ++u) for (int e=0; e<4; ++e) {
        int dim = d+n0(l)+16*u+e;
        k[col*D+dim] = Sparse || j0+col<n ? K.get(token*D+dim,fp8) : 0;
      }
    }
    for (int u=0; u<2; ++u) for (int e=0; e<4; ++e) {
      uint32_t packed[T]{};
      for (int l=0; l<T; ++l) {
        int col = n0(l)+16*u+e, token = Sparse ? index[col] : j0+col;
        int base = token*D+d+m0(l), part = m0(l)&3;
        if (fp8 && (Sparse || j0+col<n))
          std::memcpy(&packed[l],V.bytes.data()+base-part+8*part,4);
      }
      for (int l=0; l<T; ++l) for (int b=0; b<4; ++b) {
        int col = n0(l)+16*u+e, token = Sparse ? index[col] : j0+col;
        int dim = d+m0(l)+8*b, off = token*D+dim;
        uint8_t byte = packed[(l&~6)|(b<<1)] >> (8*(m0(l)&3));
        float x = 0;
        if (Sparse || j0+col<n) x = fp8 ? V.expand(byte,off) : V.values[off];
        v[col*D+dim] = x;
      }
    }
  }
}

// Use identical CPU reduction order for both sets of fragments. Hardware
// matrix accumulation and SIMD reductions still require Metal parity tests.
struct Attention {
  float mx = -INFINITY, den = 0;
  std::array<float,D> out{};
  void step(const float* q, const Tile& k, const Tile& v, int count) {
    float scores[T], next = mx;
    for (int j=0; j<count; ++j) {
      float s = 0;
      for (int sg=0; sg<4; ++sg) {
        float part = 0;
        for (int d=sg*64; d<(sg+1)*64; ++d) part += q[d]*k[j*D+d];
        s += part;
      }
      scores[j] = s/16;
      next = std::max(next,scores[j]);
    }
    float keep = std::exp(mx-next), sum = 0;
    for (float& x : out) x *= keep;
    for (int j=0; j<count; ++j) {
      float p = std::exp(scores[j]-next);
      sum += p;
      p = bf(p);
      for (int d=0; d<D; ++d) out[d] += p*v[j*D+d];
    }
    den = den*keep+sum;
    mx = next;
  }
};

int main() {
  std::mt19937 rng(42);
  Cache K(rng), V(rng);
  Vec q(16*D);
  for (float& x : q) x = bf(std::uniform_real_distribution<float>(-1,1)(rng));
  for (bool fp8 : {false,true}) {
    for (int pos : {0,16,30,31,32,1535,2046,2047,2048,3071}) {
      int row = pos%1536;
      NcDsaArgs a{unsigned(pos-row),unsigned(fp8)};
      int n = std::min(pos+1,int(NC_TOPK));
      std::vector<int> selected(pos+1);
      std::iota(selected.begin(),selected.end(),0);
      if (pos>=2048) std::shuffle(selected.begin(),selected.end(),rng);
      Attention ref[16], got[16];
      for (int j=0; j<n; j+=T) {
        Tile rk{}, rv{}, k, v;
        k.fill(NAN);
        v.fill(NAN);
        int count = std::min(T,n-j);
        for (int i=0; i<count; ++i) for (int d=0; d<D; ++d) {
          int off = selected[j+i]*D+d;
          rk[i*D+d] = K.get(off,fp8);
          rv[i*D+d] = V.get(off,fp8);
        }
        if (a.p0+row<2048) load<false>(k,v,K,V,fp8,nullptr,j,a.p0+row+1);
        else load<true>(k,v,K,V,fp8,selected.data(),j,2048);
        assert(!std::memcmp(k.data(),rk.data(),sizeof(k)));
        assert(!std::memcmp(v.data(),rv.data(),sizeof(v)));
        for (int h=0; h<16; ++h) {
          ref[h].step(q.data()+h*D,rk,rv,count);
          got[h].step(q.data()+h*D,k,v,count);
        }
      }
      for (int h=0; h<16; ++h) for (int d=0; d<D; ++d) {
        float x = bf(ref[h].out[d]/ref[h].den), y = bf(got[h].out[d]/got[h].den);
        assert(std::isfinite(x) && !std::memcmp(&x,&y,sizeof(x)));
      }
    }
    std::printf("%s dense, tail and sparse prefill K/V and outputs bit-exact\n",fp8?"FP8":"BF16");
  }
}
