// Linux CPU model of the Metal indexing and precision boundaries.
// c++ -std=c++20 -O2 -ffp-contract=off tests/nemochonk_gdp.cpp -o /tmp/gdp && /tmp/gdp
#include "../engine/nemochonk/config.h"
#include "../engine/nemochonk/kernel_args.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using Vec = std::vector<float>;
static void exact(const Vec& ref, const Vec& got, const char* name) {
  if (std::memcmp(ref.data(), got.data(), ref.size()*sizeof(float))) {
    std::fprintf(stderr, "%s mismatch\n", name);
    std::exit(1);
  }
}

#ifndef __OBJC__
using Four = std::array<float,4>;
constexpr int C = nemochonk::QKV, H = nemochonk::GDP_HEADS;
constexpr int D = nemochonk::DK, V = nemochonk::DV, O = H*V;
constexpr int Tile = NC_CONV_TILE;
static std::mt19937 rng(42);

static float bf(float x) {
  auto u = std::bit_cast<uint32_t>(x);
  return std::bit_cast<float>((u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u);
}

static Vec random_data(int n, float scale, bool rounded = false) {
  Vec data(n);
  std::uniform_real_distribution<float> dist(-scale, scale);
  for (float& x : data) {
    x = dist(rng);
    if (rounded) x = bf(x);
  }
  return data;
}

static float activate(float y) { return bf(y / (1.f + std::exp(-y))); }

static float dot(const float* x, const float* y);

static void normalize(float* x) {
  float inv = 1.f / std::sqrt(dot(x,x) + 1e-6f);
  for (int d=0; d<D; ++d) x[d] = bf(x[d]*inv);
}

static void conv_test() {
  auto w = random_data(C*4, 1, true);
  auto ref = random_data(3*C, 3, true), ring = ref;
  int pos = 5;
  for (int m : {1,2,3,15,16,512,512,17,31,32,33,1024,int(nemochonk::PFM)}) {
    auto raw = random_data(m*C, 3);
    Vec expected(m*C), mixed(m*C);
    for (int t=0; t<m; ++t) {
      int r = (pos+t)%3;
      for (int c=0; c<C; ++c) {
        float x = bf(raw[t*C+c]);
        float y = ref[r*C+c]*w[4*c];
        for (int j=1; j<3; ++j) y = std::fma(ref[(r+j)%3*C+c], w[4*c+j], y);
        expected[t*C+c] = activate(std::fma(x, w[4*c+3], y));
        ref[r*C+c] = x;
      }
    }
    // Original prep_gates assigns one query and three keys per head.
    for (int t=0; t<m; ++t) for (int h=0; h<H; ++h) {
      normalize(&expected[t*C+h*D]);
      for (int j=0; j<3; ++j) normalize(&expected[t*C+(H+h*3+j)*D]);
    }
    for (int base=0; base<m; base+=Tile) {
      for (int c=0; c<C; c+=4) {
        Four x[4], tap[4];
        for (int l=0; l<4; ++l) {
          for (int j=0; j<4; ++j) tap[j][l] = w[4*(c+l)+j];
          for (int j=0; j<3; ++j)
            x[j][l] = base ? bf(raw[(base-3+j)*C+c+l]) : ring[(pos+j)%3*C+c+l];
        }
        for (int t=base; t<std::min(base+Tile,m); ++t) {
          for (int l=0; l<4; ++l) {
            int i = t*C+c+l;
            x[3][l] = bf(raw[i]);
            float y = x[0][l]*tap[0][l];
            for (int j=1; j<4; ++j) y = std::fma(x[j][l], tap[j][l], y);
            mixed[i] = activate(y);
          }
          for (int j=0; j<3; ++j) x[j] = x[j+1];
        }
        if (!base) for (int j=0; j<3; ++j)
          for (int l=0; l<4; ++l)
            ring[(pos+m+j)%3*C+c+l] = m<=Tile ? x[j][l] : bf(raw[(m-3+j)*C+c+l]);
        // The SIMD reduction runs once all 32 lanes have rounded SiLU.
        if (c%128==124 && c<12288)
          for (int t=base; t<std::min(base+Tile,m); ++t) normalize(&mixed[t*C+c-124]);
      }
    }
    exact(expected, mixed, "mixed");
    exact(ref, ring, "ring");
    pos += m;
  }
  std::puts("fused conv + Q/K normalization and ring bit-exact");
}

// Use one deterministic sum order on both paths. The hardware simd_sum
// implementation is device-specific and must still be checked with vtest.
static float dot(const float* x, const float* y) {
  float sum = 0;
  for (int d=0; d<D; ++d) sum += x[d]*y[d];
  return sum;
}

static void recurrence(int m) {
  auto mixed = random_data(m*C, .15f, true);
  auto decay_in = random_data(m*H, 20), logits = random_data(m*H*3, 5);
  auto a_log = random_data(H, 2), bias = random_data(H, 1);
  auto softplus = [](float x) {
    float u = std::exp(-std::abs(x)), v = 1.f+u;
    return std::max(x,0.f) + (v==1.f ? u : std::log(v)*(u/(v-1.f)));
  };
  auto sigmoid = [](float x) { return 1.f/(1.f+std::exp(-x)); };
  Vec g(m*H), beta(m*H*3);
  for (int i=0; i<m*H; ++i)
    g[i] = -std::exp(a_log[i%H])*softplus(decay_in[i]+bias[i%H]);
  std::transform(logits.begin(),logits.end(),beta.begin(),sigmoid);
  auto ref = random_data(O*D, .1f), initial = ref;
  Vec expected(m*O);
  for (int t=0; t<m; ++t) for (int h=0; h<H; ++h) for (int v=0; v<V; ++v) {
    const float* x = mixed.data()+t*C;
    float* s = ref.data()+(h*V+v)*D;
    float decay = std::exp(g[t*H+h]);
    for (int d=0; d<D; ++d) s[d] *= decay;
    for (int j=0; j<3; ++j) {
      int k = 3*h+j;
      const float* key = x+(H+k)*D;
      float error = beta[t*H*3+k]*(x[4*H*D+k*V+v]-dot(s,key));
      for (int d=0; d<D; ++d) s[d] = std::fma(error,key[d],s[d]);
    }
    expected[t*O+h*V+v] = dot(s,x+h*D)*.08838834764831845f;
  }

  // The final 16 groups per tile publish the four FP32 scalars together.
  std::vector<Four> gates(m*H);
  for (int base=0; base<m; base+=Tile) for (int group=C/128; group<C/128+Tile; ++group) {
    int t = base+group-C/128;
    if (t>=m) continue;
    for (int lane=0; lane<24; ++lane) {
      int i = t*24+lane;
      float log_scale = -std::exp(a_log[lane])*softplus(decay_in[i]+bias[lane]);
      gates[i] = {std::exp(log_scale),sigmoid(logits[3*i]),
                  sigmoid(logits[3*i+1]),sigmoid(logits[3*i+2])};
    }
  }
  auto check = [&]<int Rows>() {
    Vec state = initial, out(m*O);
    constexpr bool db = Rows == 1;
    float vectors[db ? 2 : 1][8][4][D];
    for (int h=0; h<H; ++h) for (int group=0; group<V/(4*Rows); ++group) {
      auto stage = [&](int base) {
        auto& bank = vectors[db ? (base/8)&1 : 0];
        int n = std::min(8,m-base);
        for (int sg=0; sg<4; ++sg) {
          int offset = (sg==3 ? h : 24+h*3+sg)*32*4;
          for (int r=0; r<n; ++r) for (int d=0; d<D; ++d)
            bank[r][sg][d] = bf(mixed[(base+r)*C+offset+d]);
        }
      };
      if (db) stage(0);
      for (int base=0; base<m; base+=8) {
        // Model the next tile arriving before peers finish reading this one.
        if (!db) stage(base);
        else if (base+8 < m) stage(base+8);
        const auto& bank = vectors[db ? (base/8)&1 : 0];
        int n = std::min(8,m-base);
        for (int sg=0; sg<4; ++sg) {
          int v = (group*4+sg)*Rows;
          float* s = state.data()+(h*64+v)*128;
          float values[24][Rows], b[24];
          for (int lane=0; lane<n*3; ++lane) {
            int t = base+lane/3, j = lane%3;
            int idx = db ? t*C+12288+(h*3+j)*64+v
                         : 2*(12288/2+h*96+v/2+t*(C/2)+j*32);
            for (int k=0; k<Rows; ++k) values[lane][k] = bf(mixed[idx+k]);
            b[lane] = beta[(t*24+h)*3+j];
          }
          for (int r=0; r<n; ++r) {
            int i = (base+r)*24+h;
            float decay = db ? std::exp(g[i]) : gates[i][0];
            for (int d=0; d<Rows*D; ++d) s[d] *= decay;
            for (int j=0; j<3; ++j) {
              int src = 3*r+j;
              for (int k=0; k<Rows; ++k) {
                float* row = s+k*D;
                float e = (db ? b[src] : gates[i][j+1])*(values[src][k]-dot(row,bank[r][j]));
                for (int d=0; d<D; ++d) row[d] = std::fma(e,bank[r][j][d],row[d]);
              }
            }
            int dst = db ? i*64+v : 2*(i*32+v/2);
            for (int k=0; k<Rows; ++k) out[dst+k] = dot(s+k*D,bank[r][3])*.08838834764831845f;
          }
        }
      }
    }
    auto rel = [](const Vec& x, const Vec& y) {
      double err = 0, norm = 0;
      for (size_t i=0; i<x.size(); ++i) {
        double diff = double(x[i])-y[i];
        err += diff*diff;
        norm += double(x[i])*x[i];
      }
      return std::sqrt(err/norm);
    };
    double o = rel(expected,out), s = rel(ref,state);
    std::printf("prefill rows/SG=%d M=%d rel L2 output %.3e state %.3e\n",Rows,m,o,s);
    exact(expected,out,"prefill output");
    exact(ref,state,"prefill state");
  };
  check.template operator()<2>();
  check.template operator()<1>();
}

// One full layer with a deterministic small LM head. Exercise the last
// layer's tape offset, all ring phases and a different input after rejection.
static void tape_test(int pos) {
  constexpr int M = NC_GDP_MAXM, P = NC_GDP_PREFIXES, L = nemochonk::N_GDP-1;
  std::vector<NcGdpTapeRow> tape((L+1)*NC_GDP_TAPE_ROWS);
  auto pack = [](float x) { return NcTapeBf(std::bit_cast<uint32_t>(x)>>16); };
  auto unpack = [](NcTapeBf x) { return std::bit_cast<float>(uint32_t(x)<<16); };
  auto raw = random_data((M+1)*C, 1), w = random_data(C*4, 1, true);
  auto scale = random_data((M+1)*H, .1f), beta = random_data((M+1)*H*3, .5f);
  auto head = random_data(O*16, .1f, true);
  auto step = [&](Vec& state, Vec& ring, int t, int input, NcGdpTapeRow* record) {
    Vec x(C), y(O), logits(16);
    int r = (pos+t)%3;
    for (int c=0; c<C; ++c) {
      float a = bf(raw[input*C+c]);
      float z = ring[r*C+c]*w[4*c];
      for (int j=1; j<3; ++j) z = std::fma(ring[(r+j)%3*C+c],w[4*c+j],z);
      x[c] = activate(std::fma(a,w[4*c+3],z));
      ring[r*C+c] = a;
      if (record) record->raw[c] = pack(a);
    }
    for (int b=0; b<4*H; ++b) {
      normalize(&x[b*D]);
      if (record && b>=H)
        for (int d=0; d<D; ++d) record->key[b-H][d] = pack(x[b*D+d]);
    }
    for (int h=0; h<H; ++h) {
      float decay = std::exp(-std::abs(scale[input*H+h]));
      if (record) record->scale[h] = decay;
      for (int v=0; v<V; ++v) {
        float* s = &state[(h*V+v)*D];
        for (int d=0; d<D; ++d) s[d] *= decay;
        for (int j=0; j<3; ++j) {
          int k = h*3+j;
          float* key = &x[(H+k)*D];
          float e = (.5f+beta[input*3*H+k])*(x[4*H*D+k*V+v]-dot(s,key));
          if (record) record->error[k][v] = e;
          for (int d=0; d<D; ++d) s[d] = std::fma(e,key[d],s[d]);
        }
        y[h*V+v] = dot(s,&x[h*D])*.08838834764831845f;
      }
    }
    for (int i=0; i<16; ++i) for (int d=0; d<O; ++d)
      logits[i] = std::fma(y[d],head[i*O+d],logits[i]);
    return logits;
  };

  Vec ref = random_data(O*D,.1f), history = random_data(3*C,1,true);
  Vec verify = ref, ring = history, fourth, fourth_ring;
  for (int t=0; t<M; ++t) {
    step(verify,ring,t,t,t>=P && t+1<M ? &tape[nc_gdp_tape_index(L,t)] : nullptr);
    if (t+1==P) { fourth=verify; fourth_ring=ring; }
  }
  const auto* rows = tape.data()+L*NC_GDP_TAPE_ROWS;
  for (int keep=1; keep<M; ++keep) {
    step(ref,history,keep-1,keep-1,nullptr);
    if (keep<=P) continue;
    Vec got = fourth, restored(3*C);
    for (int group=0; group<H*4; ++group) for (int sg=0; sg<4; ++sg) {
      int h = group/4, v = (group%4)*16+sg*4;
      for (int t=0; t<keep-P; ++t) for (int i=0; i<4; ++i) {
        float* s = &got[(h*V+v+i)*D];
        for (int d=0; d<D; ++d) s[d] *= rows[t].scale[h];
        for (int j=0; j<3; ++j) {
          int k = 3*h+j;
          for (int d=0; d<D; ++d)
            s[d] = std::fma(rows[t].error[k][v+i],unpack(rows[t].key[k][d]),s[d]);
        }
      }
    }
    for (int i=0; i<3*C; ++i) {
      int t = keep-3+i/C, c = i%C, r = (pos+t)%3*C+c;
      restored[r] = t<P ? fourth_ring[r] : unpack(rows[t-P].raw[c]);
    }
    exact(ref,got,"tape state");
    exact(history,restored,"tape ring");
    Vec next = ref, next_ring = history;
    exact(step(next,next_ring,keep,M,nullptr),step(got,restored,keep,M,nullptr),"tape logits");
  }
  std::printf("CPU tape pos=%d keep=5..15 state, ring and test logits bit-exact\n",pos);
}

int main() {
  for (int pos : {3,4,5}) tape_test(pos);
  conv_test();
  for (int m : {1,2,7,8,9,16,17,31,512,1024,int(nemochonk::PFM)}) recurrence(m);
}

#else
// Standalone Metal test. Include the implementation to inspect the live bank
// without exposing device storage through Model's public interface.
// clang++ -std=c++20 -O2 -fobjc-arc -x objective-c++ tests/nemochonk_gdp.cpp engine/nemochonk/vision.mm -framework Metal -framework Foundation -o build/nc-tape
// DANKATTN_NC_PREFIX=1 build/nc-tape PACK
#include "../engine/nemochonk/nemochonk.mm"
#include <chrono>

int main(int argc, char** argv) {
  if (argc!=2) return 1;
  @autoreleasepool {
    using namespace nemochonk;
    Model m(argv[1],64);
    auto live = [&](Buffer buf) {
      auto& p = *m.impl;
      size_t count = buf.length/p.banks/sizeof(float);
      auto first = static_cast<const float*>(buf.contents)+(p.read_base/p.ng)*count;
      return Vec(first,first+count);
    };
    Tokens ids(MAXM);
    for (uint32_t i=0; i<MAXM; ++i) ids[i]=1000+i;
    for (uint32_t keep : {5u,8u,12u,15u}) {
      auto start = [&] {
        m.reset();
        m.step(Tokens{1,42,777,81,99});
      };
      start();
      for (uint32_t t=0; t<keep; ++t) m.step(Rows(ids).subspan(t,1));
      auto state = live(m.impl->slot.state), ring = live(m.impl->slot.conv);
      m.step(Tokens{9999});
      Vec logits(m.row(0),m.row(1));

      start();
      m.save();
      m.step(ids);
      double gpu = m.gpu_ms;
      auto begin = std::chrono::steady_clock::now();
      if (!m.select_prefix(keep)) mtl::die("tape unavailable");
      double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
      if (m.pos!=5+keep || m.mtp_pos!=0) mtl::die("wrong prefix positions");
      exact(state,live(m.impl->slot.state),"Metal tape state");
      exact(ring,live(m.impl->slot.conv),"Metal tape ring");
      std::printf("Metal tape keep=%u recovery %.3f ms GPU %.3f ms\n",keep,ms,m.gpu_ms-gpu);
      m.step(Tokens{9999});
      exact(logits,Vec(m.row(0),m.row(1)),"Metal next-token logits");
    }
    std::puts("Metal tape state, ring and logits bit-exact");
  }
}
#endif
