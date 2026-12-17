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

static void exact(const Vec& ref, const Vec& got, const char* name) {
  if (std::memcmp(ref.data(), got.data(), ref.size()*sizeof(float))) {
    std::fprintf(stderr, "%s mismatch\n", name);
    std::exit(1);
  }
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

int main() {
  conv_test();
  for (int m : {1,2,7,8,9,16,17,31,512,1024,int(nemochonk::PFM)}) recurrence(m);
}
