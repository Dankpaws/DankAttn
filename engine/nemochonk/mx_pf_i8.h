#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace nemochonk::mx_pf {
using Half = _Float16;
static_assert(sizeof(Half) == 2);

// Invert pack_mxfp8_codes. Each lane holds four rows of quartets in
// each K16 half. Scales are exact UE8M0 bytes from aux, even when stripped.
inline bool convert(const uint8_t* src, const uint8_t* aux, size_t n, size_t k,
                    int8_t* codes, Half* scales) {
  if (!n || !k || n%32 || k%128) return false;
  static const auto lut = [] {
    std::array<float,256> a{};
    for (unsigned b=0;b<256;++b) {
      unsigned m=b&127;
      float v=m<8 ? m/512.f : std::ldexp(float(8+(m&7)),int(m>>3)-10);
      a[b]=(b&128) ? -v : v;
    }
    return a;
  }();
  for (size_t r=0;r<n;++r) {
    size_t lane=2*(r&3)+4*(r&4);
    for (size_t g=0;g<k/64;++g) {
      float x[64], peak=0;
      for (size_t h=0;h<2;++h) {
        size_t tile=(r/32*(k/32)+2*g+h)*32;
        unsigned e=aux[tile+r%32];
        if (e==255) return false;
        float s=std::bit_cast<float>(uint32_t(e)<<23);
        auto p=src+(tile+lane)*32+(r&24)/2;
        for (unsigned j=0;j<32;++j) {
          unsigned b=p[32*(((j>>2)&1)+(j&8))+(j&16)+(j&3)];
          if ((b&127)==127) return false;
          float v=lut[b]*s;
          x[h*32+j]=v;
          peak=std::max(peak,std::abs(v));
        }
      }
      if (peak>65504.f*127) return false;
      // Round against the actual stored half. Preserve tiny nonzero scales.
      Half scale=peak ? Half(std::max(peak/127,0x1p-24f)) : Half(0);
      size_t dst=r*(k/64)+g;
      scales[dst]=scale;
      for (unsigned j=0;j<64;++j) {
        float q=scale ? std::nearbyint(x[j]/float(scale)) : 0.f;
        codes[64*dst+j]=int8_t(std::clamp(q,-127.f,127.f));
      }
    }
  }
  return true;
}
} // namespace nemochonk::mx_pf
