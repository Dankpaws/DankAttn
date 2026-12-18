// Linux CPU models of decode splits, radix selection and prefill attention.
// c++ -std=c++20 -O2 -ffp-contract=off tests/nemochonk_dsa.cpp -o /tmp/dsa && /tmp/dsa
#include "../engine/nemochonk/dsa_args.h"
#include "../engine/nemochonk/config.h"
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
  static float unpack(uint8_t x) {
    unsigned m = x & 127;
    float v = m < 8 ? m/512.f : std::bit_cast<float>((m+960u)<<20);
    return x & 128 ? -v : v;
  }
  float expand(uint8_t x, int off) const {
    return bf(unpack(x)*scales[off/128]);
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
  for (int sg=0; sg<4; ++sg) for (int b=0; b<4; ++b) {
    uint32_t words[T][4]{};
    for (int l=0; l<T; ++l) {
      int col=m0(l)+8*b, token=Sparse ? index[col] : j0+col;
      if (fp8 && (Sparse || j0+col<n))
        std::memcpy(words[l],K.bytes.data()+token*D+sg*64+4*n0(l),16);
    }
    // Each shuffle exchanges the two words with a mismatched bit.
    for (int bit : {1,2}) {
      int mask=bit==1 ? 1 : 8;
      for (int l=0; l<T; ++l) if (!(l&mask))
        for (int w=0; w<4; ++w) if (w&bit)
          std::swap(words[l][w],words[l^mask][w^bit]);
    }
    for (int l=0; l<T; ++l) {
      int col=m0(l)+8*b, token=Sparse ? index[col] : j0+col;
      for (int w=0; w<4; ++w) for (int e=0; e<4; ++e) {
        int dim=sg*64+n0(l)+16*w+e, off=token*D+dim;
        uint8_t byte=words[l][w]>>(8*e);
        k[col*D+dim]=Sparse || j0+col<n ? (fp8 ? K.expand(byte,off) : K.values[off]) : 0;
      }
    }
  }
  for (int sg=0; sg<4; ++sg) for (int c=0; c<2; ++c) {
    int d = sg*64+c*32;
    for (int u=0; u<2; ++u) {
      uint32_t packed[T][4]{}, words[T][4];
      for (int l=0; l<T; ++l) {
        int col = n0(l)+16*u+(m0(l)&3), token = Sparse ? index[col] : j0+col;
        if (fp8 && (Sparse || j0+col<n))
          std::memcpy(packed[l],V.bytes.data()+token*D+d+16*(l>>4),16);
      }
      for (int l=0; l<T; ++l) for (int b=0; b<4; ++b)
        words[l][b] = packed[(l&15)+16*(b/2)][2*(b%2)+(l>>4)];
      uint32_t tokens[T][4]{};
      for (int l=0; l<T; ++l) for (int part=0; part<4; ++part)
        for (int b=0; b<4; ++b)
          tokens[l][part] |= ((words[l][b]>>(8*part))&255u)<<(8*b);
      for (int bit : {1,2}) {
        int mask=bit<<1;
        for (int l=0; l<T; ++l) if (!(l&mask))
          for (int w=0; w<4; ++w) if (w&bit)
            std::swap(tokens[l][w],tokens[l^mask][w^bit]);
      }
      for (int l=0; l<T; ++l) for (int e=0; e<4; ++e) for (int b=0; b<4; ++b) {
        int col = n0(l)+16*u+e, token = Sparse ? index[col] : j0+col;
        int dim = d+m0(l)+8*b, off = token*D+dim;
        uint8_t byte = tokens[l][e] >> (8*b);
        float x = 0;
        if (Sparse || j0+col<n) x = fp8 ? V.expand(byte,off) : V.values[off];
        v[col*D+dim] = x;
      }
    }
  }
}

// Compare the former four-lane softmax per head with the shared
// eight-lane version. Use the same order for the FP32 denominator.
static void check_prefill_exchange(std::mt19937 rng) {
  using Quad = std::array<float,4>;
  Quad scores[4][4][T], prob[4][T];
  float mx[16], den[16]{}, keep[16], ref_mx[16], ref_den[16]{};
  std::fill_n(mx,16,-INFINITY);
  std::fill_n(ref_mx,16,-INFINITY);
  for (int count=32; count>0; --count) {
    float logits[16][T], ref[16][T];
    for (int l=0; l<T; ++l) for (int i=0; i<4; ++i) {
      int h=m0(l)+8*(i&1), col=n0(l)+16*(i>>1);
      for (int e=0; e<4; ++e) {
        float sum=0;
        for (int sg=0; sg<4; ++sg) {
          float x=std::uniform_real_distribution<float>(-64,64)(rng);
          scores[sg][2*(i&1)+(l>>4)][(l&15)+16*(i>>1)][e]=x;
          sum+=x;
        }
        logits[h][col+e]=col+e<count ? sum/16 : -INFINITY;
      }
    }
    for (int sg=0; sg<4; ++sg) {
      Quad s[T];
      float peak[T], sums[T]{};
      for (int l=0; l<T; ++l) {
        peak[l]=mx[4*sg+((l>>1)&3)];
        for (int e=0; e<4; ++e) {
          float x=0;
          for (int k=0; k<4; ++k) x+=scores[k][sg][l][e];
          s[l][e]=n0(l)+16*(l>>4)+e<count ? x/16 : -INFINITY;
          peak[l]=std::max(peak[l],s[l][e]);
        }
      }
      for (int bit : {16,1,8}) for (int l=0; l<T; ++l) if (!(l&bit))
        peak[l]=peak[l^bit]=std::max(peak[l],peak[l^bit]);
      for (int l=0; l<T; ++l) for (int e=0; e<4; ++e) {
        float x=std::exp(s[l][e]-peak[l]);
        prob[sg][l][e]=bf(x);
        sums[l&15]+=x;
      }
      for (int bit : {1,8}) for (int l=0; l<16; ++l) if (!(l&bit))
        sums[l]+=sums[l^bit];
      for (int l=0; l<T; ++l) if (l<16 && n0(l)==0) {
        int h=4*sg+(l>>1);
        keep[h]=std::exp(mx[h]-peak[l]);
        den[h]=den[h]*keep[h]+sums[l];
        mx[h]=peak[l];
      }
    }
    for (int h=0; h<16; ++h) {
      float next=std::max(ref_mx[h],*std::max_element(logits[h],logits[h]+T));
      float scale=std::exp(ref_mx[h]-next), sums[4]{};
      for (int j=0; j<T; ++j) {
        float x=std::exp(logits[h][j]-next);
        ref[h][j]=bf(x);
        sums[(j/4)%4]+=x;
      }
      float sum=(sums[0]+sums[1])+(sums[2]+sums[3]);
      ref_den[h]=ref_den[h]*scale+sum;
      ref_mx[h]=next;
      assert(scale==keep[h] && next==mx[h] && ref_den[h]==den[h]);
    }
    for (int l=0; l<T; ++l) for (int i=0; i<4; ++i) {
      int h=m0(l)+8*(i&1), col=n0(l)+16*(i>>1);
      auto weights=prob[2*(i&1)+(l>>4)][(l&15)+16*(i>>1)];
      assert(!std::memcmp(weights.data(),ref[h]+col,sizeof(Quad)));
    }
  }
  std::puts("Prefill shared probabilities, rescaling and denominators bit-exact");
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

using Keys = std::vector<unsigned>;

// Original descending serial scan and stable greater-then-equal scatter.
static Keys original_topk(const Keys& keys) {
  unsigned cut=0, rank=2048;
  for (int shift=24; shift>=0; shift-=8) {
    unsigned hist[256]{};
    for (unsigned x : keys)
      if ((x & (0xffffff00u<<shift))==cut) ++hist[(x>>shift)&255];
    for (int b=255; b>=0; --b) {
      if (rank<=hist[b]) { cut |= unsigned(b)<<shift; break; }
      rank-=hist[b];
    }
  }
  Keys out;
  for (unsigned i=0; i<keys.size(); ++i) if (keys[i]>cut) out.push_back(i);
  assert(out.size()+rank==2048);
  for (unsigned i=0; i<keys.size() && out.size()<2048; ++i)
    if (keys[i]==cut) out.push_back(i);
  assert(out.size()==2048);
  return out;
}

static unsigned prefix(const unsigned* a, unsigned i) {
  return std::accumulate(a,a+i,0u);
}

static Keys parallel_topk(const Keys& input, unsigned nt) {
  unsigned n=input.size(), parts=nt==1024 && n>4096 ? 32 : 4;
  std::vector<std::array<unsigned,256>> partial(parts);
  unsigned counts[256]{};
  for (unsigned p=0; p<parts; ++p) {
    const unsigned hi=n*(p+1)/parts;
    for (unsigned i=n*p/parts; i<hi; i+=32) {
      unsigned common=input[i]>>24, votes=0;
      for (unsigned j=i; j<std::min(i+32,hi); ++j) {
        unsigned bin=input[j]>>24;
        if (bin==common) ++votes;
        else ++partial[p][255-bin];
      }
      partial[p][255-common]+=votes;
    }
    std::partial_sum(partial[p].begin(),partial[p].end(),partial[p].begin());
    for (unsigned t=0; t<256; ++t) counts[t]+=partial[p][t];
  }
  unsigned bin=0;
  while (counts[bin]<2048) ++bin;
  unsigned cut=(255-bin)<<24, rank=2048-(bin ? counts[bin-1] : 0);
  Keys scores, ids;
  bool compact=counts[bin]<=n/2;
  if (compact) {
    scores.resize(counts[bin]);
    ids.resize(counts[bin]);
    unsigned base=0;
    for (unsigned p=0; p<parts; ++p) {
      unsigned hi=n*(p+1)/parts, dst=base;
      constexpr unsigned run=32*NC_IDX_ITEMS;
      for (unsigned tile=n*p/parts; tile<hi; tile+=8*run) {
        unsigned totals[8]{}, values[8][run]{};
        for (unsigned sg=0; sg<8; ++sg)
          for (unsigned j=0; j<run; ++j) {
            unsigned i=tile+sg*run+j;
            if (i<hi) {
              values[sg][j]=input[i];
              totals[sg]+=values[sg][j]>=cut;
            }
          }
        for (unsigned sg=0; sg<8; ++sg) {
          unsigned offset=dst+prefix(totals,sg);
          for (unsigned j=0; j<run; ++j) {
            unsigned i=tile+sg*run+j;
            if (i<hi && values[sg][j]>=cut) {
              scores.at(offset)=values[sg][j];
              ids.at(offset++)=i;
            }
          }
        }
        dst+=prefix(totals,8);
      }
      base+=partial[p][bin];
      assert(base==dst);
    }
    n=scores.size();
  }
  const Keys& keys=compact ? scores : input;
  for (int shift=16; shift>=0; shift-=8) {
    unsigned hist[8][256]{}, counts[256]{}, totals[8]{};
    for (unsigned t=0; t<nt; ++t) for (unsigned i=t; i<n; i+=nt)
      if ((keys[i] & (0xffffff00u<<shift))==cut)
        ++hist[t/32%8][(keys[i]>>shift)&255];
    for (unsigned t=0; t<256; ++t) {
      for (auto& stripe : hist) counts[t] += stripe[255-t];
      totals[t/32] += counts[t];
    }
    unsigned need=rank, winners=0;
    for (unsigned t=0; t<256; ++t) {
      unsigned before=prefix(totals,t/32)+prefix(counts+t/32*32,t%32);
      if (before<need && need<=before+counts[t]) {
        cut |= (255-t)<<shift;
        rank=need-before;
        ++winners;
      }
    }
    assert(winners==1);
  }
  Keys ng(nt), ne(nt), out(2048,n);
  unsigned greater[32]{}, equal[32]{};
  for (unsigned t=0; t<nt; ++t) for (unsigned i=n*t/nt; i<n*(t+1)/nt; ++i) {
    ng[t]+=keys[i]>cut;
    ne[t]+=keys[i]==cut;
    greater[t/32]+=keys[i]>cut;
    equal[t/32]+=keys[i]==cut;
  }
  for (unsigned t=0; t<nt; ++t) {
    unsigned sg=t/32, lane=t%32;
    unsigned go=prefix(greater,sg)+prefix(ng.data()+32*sg,lane);
    unsigned eo=2048-rank+prefix(equal,sg)+prefix(ne.data()+32*sg,lane);
    for (unsigned i=n*t/nt; i<n*(t+1)/nt; ++i) {
      if (keys[i]>cut) out.at(go++)=compact ? ids[i] : i;
      else if (keys[i]==cut && eo<2048) out.at(eo++)=compact ? ids[i] : i;
    }
  }
  return out;
}

static void check_radix(std::mt19937& rng) {
  unsigned cases=0;
  for (unsigned n : {2049u,4096u,4097u,8192u,8207u,65536u,100003u,1u<<20}) {
    for (unsigned trial=0; trial<(n<=8192 ? 64u : 9u); ++trial) {
      Keys keys(n);
      for (unsigned i=0; i<n; ++i) {
        float x=std::uniform_real_distribution<float>(-100,100)(rng);
        switch (trial%9) {
          case 0: x=-3; break;
          case 1: x=-std::abs(x); break;
          case 2: x=int(rng()%5)-2; break;
          case 3: x=i==0 ? 100 : 0; break;
          case 4: x=i<2048 ? 1 : -1; break;
          case 5: x=i<2047 ? 1 : 0; break;
          case 7: x=i<1000 ? 100 : i<2900 ? 1 : -1; break;
          case 6: x=std::bit_cast<float>(0x3f800000u|unsigned(rng()&255)); break;
        }
        unsigned bits=std::bit_cast<unsigned>(x);
        keys[i]=bits^((bits>>31) ? 0xffffffffu : 0x80000000u);
      }
      std::shuffle(keys.begin(),keys.end(),rng);
      auto ref=original_topk(keys);
      for (unsigned nt : {256u,1024u}) assert(parallel_topk(keys,nt)==ref);
      ++cases;
    }
  }
  std::printf("Radix: %u inputs, all 2048 indices bit-exact at 256 and 1024 threads\n",cases);
}

using Row = std::array<float,D>;
struct Part {
  float mx=-INFINITY, den=0;
  Row val{};
};

// Same logits and V for all three schedules. The 128-split model uses a
// pairwise SIMD sum; the cancellation witness has exact integer denominators.
static float tree_sum(float* v, int n) {
  for (int step=n/2; step; step/=2)
    for (int i=0; i<step; ++i) v[i]+=v[i+step];
  return v[0];
}

// Compare sortable bits with a direct four-head scan under the same
// reduction tree. Include a slab offset, partial tile and untouched padding.
static void check_scores(std::mt19937& rng) {
  static_assert(NC_IDX_BK == 32 && NC_IDX_TILE_K == 128);
  constexpr unsigned first=5, rows=39, p0=2038, stride=2112;
  Cache q(rng), k(rng);
  float weights[(first+rows)*4];
  for (auto& x : weights) x=std::uniform_real_distribution<float>(-2,2)(rng);
  auto weight = [&](unsigned h) { return weights[h]*q.scales[h]*0.04419417382415922f; };
  auto bits = [](float score) {
    auto u=std::bit_cast<uint32_t>(score);
    return u ^ (u>>31 ? ~0u : 0x80000000u);
  };
  auto dot = [](const float* a, const float* b) {
    float lanes[32]{};
    for (int d=0; d<128; ++d) lanes[d/4]+=a[d]*b[d];
    return tree_sum(lanes,32);
  };
  float lut[256];
  for (unsigned x=0; x<256; ++x) {
    float v=Cache::unpack(x);
    lut[x]=bf(v);
    float staged=lut[x];
    assert(!std::memcmp(&v,&staged,sizeof(v)));
  }
  Keys ref(rows*stride,~0u), got=ref;
  float max_error=0;
  for (unsigned r=0; r<rows; ++r) {
    unsigned row=first+r, pos=p0+row;
    if (pos<NC_TOPK) continue;
    for (unsigned s=0; s<=pos; ++s) {
      float score=0;
      for (unsigned h=row*4; h<row*4+4; ++h) {
        float a[128], b[128];
        for (unsigned d=0; d<128; ++d) {
          a[d]=Cache::unpack(q.bytes[h*128+d]);
          b[d]=Cache::unpack(k.bytes[s*128+d]);
        }
        score+=std::max(dot(a,b)*k.scales[s],0.f)*weight(h);
      }
      ref[r*stride+s]=bits(score);
    }
  }
  for (unsigned r0=0; r0<rows; r0+=NC_IDX_BQ) {
    unsigned last=p0+first+std::min(rows,r0+NC_IDX_BQ)-1;
    for (unsigned base=0; base<p0+first+rows; base+=NC_IDX_TILE_K) {
      if (last<NC_TOPK || base>last) continue;
      float queries[NC_IDX_BQ*4][128]{};
      for (int l=0; l<32; ++l) for (int c=0; c<4; ++c)
        for (int u=0; u<2; ++u) for (int e=0; e<4; ++e) {
          unsigned d=32*c+n0(l)+16*u+e;
          for (unsigned sg=0; sg<NC_IDX_SG; ++sg) for (unsigned b=0; b<2; ++b) {
            unsigned h=16*sg+m0(l)+8*b;
            if (r0+h/4<rows) queries[h][d]=lut[q.bytes[((first+r0)*4+h)*128+d]];
          }
        }
      for (unsigned s0=base; s0<base+NC_IDX_TILE_K && s0<=last; s0+=NC_IDX_BK) {
        float keys[32][128]{};
        for (int l=0; l<32; ++l) for (int c=0; c<4; ++c)
          for (int u=0; u<2; ++u) for (int e=0; e<4; ++e) {
            unsigned d=32*c+n0(l)+16*u+e;
            for (unsigned b=0; b<4; ++b) {
              unsigned j=m0(l)+8*b;
              if (s0+j<=last) keys[j][d]=lut[k.bytes[(s0+j)*128+d]];
            }
          }
        for (unsigned sg=0; sg<NC_IDX_SG; ++sg) for (unsigned l=0; l<32; ++l)
          for (unsigned i=0; i<4; ++i) {
            unsigned h=16*sg+m0(l)+8*(i&1), r=r0+h/4, pos=p0+first+r;
            unsigned j=n0(l)+16*(i>>1)+(h&3), s=s0+j;
            if (r>=rows || pos<NC_TOPK || s>pos) continue;
            float score=0, alternate=0;
            for (unsigned b=0; b<4; ++b) {
              unsigned src=16*sg+m0((l&~6u)|(b<<1))+8*(i&1);
              assert(src==(h&~3u)+b);
              float w=weight((first+r0)*4+src);
              score+=std::max(dot(queries[src],keys[j])*k.scales[s],0.f)*w;
              // Probe rounding sensitivity with four FP32 partials. The
              // actual hardware accumulation order requires a Metal run.
              float sum=0;
              for (unsigned c=0; c<4; ++c) {
                float part=0;
                for (unsigned d=c*32; d<c*32+32; ++d) part+=queries[src][d]*keys[j][d];
                sum+=part;
              }
              alternate+=std::max(sum*k.scales[s],0.f)*w;
            }
            max_error=std::max(max_error,std::abs(score-alternate));
            got[r*stride+s]=bits(score);
          }
      }
    }
  }
  assert(ref==got);
  std::printf("Alternate FP32 reduction max absolute index score error %g\n",max_error);
  assert(max_error<1e-5f);
  std::puts("Index fragment layout bit-exact under matched reduction including causal tails and slab offset");
}

enum class Schedule { Original, Round6, Paired };
static Row decode(Schedule mode, unsigned p0, unsigned rows, unsigned row,
                  const Vec& scores, const std::vector<Row>& v) {
  assert(row<rows);
  unsigned n=std::min(p0+row+1,2048u);
  bool r6=mode==Schedule::Round6;
  unsigned splits=r6 ? std::min(n,128u) : 16;
  unsigned grid=r6 ? std::min(p0+rows,128u) : 16;
  std::array<Part,128> part{};
  float peak=-INFINITY;
  for (unsigned z=0; z<grid; ++z) {
    if (z>=splits) continue;
    unsigned start=n*z/splits, end=n*(z+1)/splits;
    Part& a=part[z];
    if (mode==Schedule::Original) {
      for (unsigned i=start; i<end; ++i) {
        float next=std::max(a.mx,scores[i]);
        float keep=std::exp(a.mx-next), p=std::exp(scores[i]-next);
        a.den=a.den*keep+p;
        for (int d=0; d<D; ++d) a.val[d]=a.val[d]*keep+v[i][d]*p;
        a.mx=next;
      }
    } else if (r6) {
      a.mx=*std::max_element(scores.begin()+start,scores.begin()+end);
      float weights[16]{};
      for (unsigned i=start; i<end; ++i) {
        float p=weights[i-start]=std::exp(scores[i]-a.mx);
        for (int d=0; d<D; ++d) a.val[d]+=v[i][d]*p;
      }
      a.den=tree_sum(weights,16);
    } else {
      float keep[128], prob[128];
      for (unsigned base=start; base<end; base+=16) {
        unsigned len=std::min(16u,end-base);
        float mx[16];
        std::copy_n(scores.data()+base,len,mx);
        for (int step=1; step<16; step*=2)
          for (int j=int(len)-1; j>=step; --j) mx[j]=std::max(mx[j],mx[j-step]);
        for (unsigned j=0; j<len; ++j) {
          float prev=j ? std::max(a.mx,mx[j-1]) : a.mx;
          float next=std::max(prev,scores[base+j]);
          keep[base+j-start]=std::exp(prev-next);
          prob[base+j-start]=std::exp(scores[base+j]-next);
        }
        a.mx=std::max(a.mx,mx[len-1]);
      }
      for (unsigned i=start; i<end; ++i) {
        float k=keep[i-start], p=prob[i-start];
        a.den=a.den*k+p;
        for (int d=0; d<D; ++d) a.val[d]=a.val[d]*k+v[i][d]*p;
      }
    }
    peak=std::max(peak,a.mx);
  }
  Row sums[4]{}, result{};
  float terms[128]{}, den=0;
  for (unsigned z=0; z<splits; ++z) {
    float f=std::exp(part[z].mx-peak);
    terms[z]=f*part[z].den;
    den+=terms[z];
    for (int d=0; d<D; ++d) sums[z/32][d]+=f*part[z].val[d];
  }
  if (r6) {
    float group[4];
    for (int i=0; i<4; ++i) group[i]=tree_sum(terms+32*i,32);
    den=(group[0]+group[1])+(group[2]+group[3]);
  }
  for (int d=0; d<D; ++d) {
    float num=sums[0][d];
    if (r6) num=(num+sums[1][d])+(sums[2][d]+sums[3][d]);
    result[d]=bf(num/den);
  }
  return result;
}

static void check_decode(std::mt19937& rng) {
  for (unsigned x=0; x<256; ++x) {
    unsigned m=x&127;
    float ref=m<8 ? float(m)/512 : std::bit_cast<float>((m+960u)<<20);
    if (x&128) ref=-ref;
    unsigned bits=m<8 ? std::bit_cast<unsigned>(float(m)*(1.f/512)) : (m+960u)<<20;
    assert((bits | ((x&128u)<<24))==std::bit_cast<unsigned>(ref));
  }
  Vec scores(2048);
  std::vector<Row> v(2048);
  v[0][0]=1;
  v[16][0]=-1;
  v[17][0]=0x1p-26f;
  for (unsigned h=0; h<=16; ++h) {
    if (h) {
      for (auto& s : scores) s=std::uniform_real_distribution<float>(-10,10)(rng);
      if (h==1) for (auto& key : v) for (float& x : key)
        x=bf(std::uniform_real_distribution<float>(-1,1)(rng));
    }
    for (unsigned pos : {0u,23u,119u,127u,128u,2046u,2047u,3071u,8191u}) {
      Row ref{};
      for (auto mode : {Schedule::Original,Schedule::Round6,Schedule::Paired}) {
        unsigned row=std::min(pos,7u);
        Row a=decode(mode,pos,1,0,scores,v), b=decode(mode,pos-row,16,row,scores,v);
        assert(!std::memcmp(a.data(),b.data(),sizeof(a)));
        if (mode==Schedule::Original) ref=a;
        if (mode==Schedule::Paired) assert(!std::memcmp(ref.data(),a.data(),sizeof(a)));
        if (!h && pos==2047 && mode==Schedule::Round6) {
          assert(ref[0]==0x1p-37f && a[0]==0);
          std::printf("128-split counterexample: original %a, round 6 %a\n",ref[0],a[0]);
        }
      }
    }
  }
  std::puts("Paired decode and merge bit-exact vs original and across M=1 and M=16");
}

// Check the two query offsets, token shuffle and two KV scales at the last
// pair of a batch. Use the same dot reduction on both sides.
static void check_pair(const Cache& K, const Cache& V, std::mt19937& rng) {
  Vec q(16*16*D);
  for (float& x : q) x=bf(std::uniform_real_distribution<float>(-1,1)(rng));
  Keys selected(16*2048,Cap), order(Cap);
  std::iota(order.begin(),order.end(),0);
  std::shuffle(order.begin(),order.end(),rng);
  std::copy_n(order.begin(),2048,selected.begin()+15*2048);
  for (bool fp8 : {false,true}) {
    Vec scores[2]={Vec(2048),Vec(2048)};
    std::vector<Row> values(2048);
    for (unsigned z=0; z<16; ++z) for (unsigned sg=0; sg<8; ++sg) {
      unsigned token[16];
      for (unsigned j=0; j<16; ++j) token[j]=selected[15*2048+z*128+sg*16+j];
      for (unsigned j=0; j<16; ++j) {
        unsigned i=z*128+sg*16+j, s=token[j];
        float lanes[2][32]{}, ref[2][32]{};
        for (unsigned l=0; l<32; ++l) {
          unsigned off=s*64+l, qp=(15*16+2*7)*64+l;
          for (unsigned half=0; half<2; ++half) {
            for (unsigned e=0; e<4; ++e) {
              unsigned k=(off+32*half)*4+e;
              float key=K.values[k];
              if (fp8) {
                unsigned x=K.bytes[k], m=x&127;
                unsigned bits=m<8 ? std::bit_cast<unsigned>(m/512.f) : (m+960u)<<20;
                key=std::bit_cast<float>(bits|((x&128u)<<24))*K.scales[2*s+half];
              }
              for (unsigned h=0; h<2; ++h)
                lanes[h][l]+=q[(qp+64*h+32*half)*4+e]*key;
            }
          }
        }
        for (unsigned t=0; t<D; ++t) {
          unsigned k=order[i]*D+t;
          unsigned off=s*D+t;
          values[i][t]=V.values[off];
          if (fp8) {
            unsigned x=V.bytes[off], m=x&127;
            float mag=m<8 ? m/512.f : std::bit_cast<float>((m+960u)<<20);
            values[i][t]=(x&128 ? -mag : mag)*V.scales[2*s+t/128];
          }
          assert(values[i][t]==V.get(k,fp8));
          for (unsigned h=0; h<2; ++h)
            ref[h][t%128/4]+=q[(254+h)*D+t]*K.get(k,fp8);
        }
        for (unsigned h=0; h<2; ++h) {
          scores[h][i]=tree_sum(lanes[h],32)/16;
          assert(scores[h][i]==tree_sum(ref[h],32)/16);
        }
      }
    }
    for (const auto& logits : scores) {
      Row a=decode(Schedule::Original,3071,1,0,logits,values);
      Row b=decode(Schedule::Paired,3056,16,15,logits,values);
      assert(!std::memcmp(a.data(),b.data(),sizeof(a)));
    }
  }
  std::puts("FP8 and BF16 sparse paired-head scores and outputs bit-exact");
}

static void check_slab() {
  using namespace nemochonk;
  constexpr uint64_t mib=1ull<<20;
  const char* name="DANKATTN_NC_SCORE_MB";
  unsetenv(name);
  assert(score_bytes(65535)==256*mib);
  assert(score_bytes(65536)==1024*mib);
  assert(score_bytes(MAX_CTX,900*mib)==256*mib);
  setenv(name,"512",1);
  assert(score_bytes(MAX_CTX)==512*mib);
  assert(score_bytes(MAX_CTX,300*mib)==300*mib);
  setenv(name,"1",1);
  assert(score_bytes(MAX_CTX)==score_tile_bytes(MAX_CTX));
  for (unsigned cap : {2049u,65536u,100003u,MAX_CTX}) {
    for (unsigned parts : {4u,32u}) {
      unsigned stride=score_stride(cap,parts);
      auto bytes=score_bytes(cap);
      unsigned rows=score_batch_rows(bytes,stride,PFM);
      assert(rows && rows%NC_IDX_BQ==0 && uint64_t(rows)*stride*4<=bytes);
    }
  }
  setenv(name,"64x",1);
  assert(score_bytes(MAX_CTX)==1024*mib);
  unsetenv(name);
  assert(score_batch_rows(47*400,100,48)==32);
  assert(score_batch_rows(47*400,100,47)==47);
}

int main() {
  check_slab();
  std::mt19937 rng(42);
  std::mt19937 decode_rng(7);
  check_prefill_exchange(rng);
  check_radix(decode_rng);
  check_decode(decode_rng);
  Cache K(rng), V(rng);
  check_pair(K,V,decode_rng);
  check_scores(decode_rng);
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
