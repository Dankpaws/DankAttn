// xcrun clang++ -O2 -std=c++20 -fobjc-arc -framework Metal -framework Foundation tests/test_hy4_index.mm -o build/test_hy4_index
// Match every selected group, chronological order and partial causal tail
// to an independent stable CPU top-k. Exercise ties on both sides of K.
#include "../engine/mtl.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

static uint32_t key(float v) {
  if (std::isnan(v)) return 0;
  if (v==0) return 0x80000000u;
  const auto u=std::bit_cast<uint32_t>(v);
  return v<0 ? ~u : (u|0x80000000u);
}
int main() {
  @autoreleasepool {
    mtl::Ctx ctx;
    const auto src = mtl::slurp("engine/kernels/hy4.metal");
    constexpr unsigned rows=32, n=262144, limit=2048;
    const unsigned p0s[]={2016,2037,2048,2061,3072,4091,8192,12277,16381,32763,65530,
                          65536,131069,131101,252123,1048576-rows};
#if defined(CHECK_LONG)
    const unsigned modes[]={3079,7175,11271,15367,19463,23559,27655,31751};
    const unsigned threads[]={1024,1024,1024,1024,1024,1024,1024,1024};
#elif defined(CHECK_PREFILTER)
    // Include the deployed short (512) and bitmap (1024) selections.
    const unsigned modes[]={7,1031,3623,3079,7,1031,3623,11815};
    const unsigned threads[]={512,512,512,256,1024,1024,1024,1024};
#else
    const unsigned modes[]={0,2,6,14,30,7,15,31};
    const unsigned threads[]={256,256,256,256,256,512,512,1024};
#endif
    id<MTLComputePipelineState> pipes[8];
    for (unsigned i=0;i<8;++i)
      pipes[i]=ctx.pipe(src,"h4_idx_topk",{{"H4_INDEX",std::to_string(modes[i])}});
    auto scores=ctx.buf(rows*n*sizeof(float)), sel=ctx.buf(rows*limit*4),
         nsel=ctx.buf(rows*4), mark=ctx.buf(rows*(n/32+1)*4);
    std::mt19937 rng(27012);
    std::uniform_real_distribution<float> value(-27,29);
    auto* sc=static_cast<float*>(scores.contents);
    unsigned compared=0;
    for (unsigned p0:p0s) {
      std::vector<unsigned> counts(rows), want(rows*limit,0x67676767);
      for (unsigned m=0;m<rows;++m) {
        const unsigned pos=p0+m, G=pos/4;
        auto* q=sc+size_t(m)*n;
        for (unsigned g=0;g<G;++g) {
          float x=value(rng);
          switch (m%10) {
            case 0: x=(g&1)?0.0f:-0.0f;break;
            case 1: x=0.75f;break;
            case 2: x=float(int(rng()%9)-5);break;
            case 3: x=g%5==0 ? INFINITY : -INFINITY;break;
            case 4: x=std::bit_cast<float>(0x40100000u + uint32_t(rng()%4096u));break;
            case 5: x=g%3==0 ? NAN : x;break;
            case 6: x=g<511?1.5f:1.0f;break;
            case 7: x=std::bit_cast<float>(0x3F800000u + (G-1-g));break;
            case 8: x=float(g%512);break;
          }
#ifdef CHECK_PREFILTER
          if (m>=10) {
            x = value(rng);
            if (m==10) x = std::bit_cast<float>(uint32_t(rng()));
            if (m==11) x = std::bit_cast<float>(0x40400000u + uint32_t(rng()%4u));
            if (m==12) x = float(g%3u);
            if (m==13) x = g<=512 ? -0.f : -INFINITY;
            if (m==14) x = (g&1023) > 6 ? NAN : x;
            if (m==15) x = g<512 ? float(g) : float(0);
            if (m==16) x = g>G-520 ? value(rng)+17 : -1000;
            if (m==17) x = float(g%65536u);
            if (m==18) x = -fabsf(x);
            if (m==19) x = g%17 ? 1.f : 0.f;
            if (m>=20) x = fabsf(x*value(rng));
          }
#endif
#ifdef CHECK_DISTRIBUTION
          // Positive continuous scores, correlated neighbors and
          // a varying fraction of very recent groups.
          x=std::fabs(value(rng)*value(rng)) + float(((g>>4)+m)%11);
          if (g+511>=G && (m%4)==0) x+=120.0f;
#endif
          q[g]=x;
        }
        std::vector<unsigned> ids(G);
        std::iota(ids.begin(),ids.end(),0);
        if (G>511) {
          std::nth_element(ids.begin(),ids.begin()+511,ids.end(),[q](unsigned i,unsigned j) {
            const uint32_t ki=key(q[i]),kj=key(q[j]);
            return ki==kj ? i<j : ki>kj;
          });
          ids.resize(511);
          std::sort(ids.begin(),ids.end());
        }
        unsigned* dst=want.data()+m*limit;
        unsigned count=0;
        for (auto g:ids) for (unsigned i=0;i<4;++i) dst[count++]=g*4+i;
        for (unsigned i=G*4;i<=pos;++i) dst[count++]=i;
        counts[m]=count;
      }
      struct {unsigned M,p0,dense,gmax,k,selmax,row0;} args{rows,p0,2048,n,511,limit,0};
      printf("index %u tokens, us per 32 rows",p0);
      for (unsigned i=0;i<8;++i) {
        @autoreleasepool {
          std::memset(sel.contents,0x67,want.size()*4);
          std::memset(nsel.contents,0,rows*4);
          auto cb=[ctx.q commandBuffer];
#ifdef CHECK_LONG
          const unsigned reps=p0>=8192 ? 16:3;
#else
          const unsigned reps=(p0>=8192 && p0<=131101)?24:1;
#endif
          auto e=[cb computeCommandEncoder];
          [e setComputePipelineState:pipes[i]];
          [e setBuffer:scores offset:0 atIndex:0];
          [e setBuffer:sel offset:0 atIndex:1];
          [e setBuffer:nsel offset:0 atIndex:2];
          [e setBuffer:mark offset:0 atIndex:3];
          [e setBytes:&args length:sizeof args atIndex:4];
          for (unsigned r=0;r<reps;++r)
            [e dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(threads[i],1,1)];
          [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
          if (cb.error) mtl::die(cb.error.localizedDescription.UTF8String);
          const auto* got=static_cast<unsigned*>(sel.contents);
          const auto* cnt=static_cast<unsigned*>(nsel.contents);
          for (unsigned m=0;m<rows;++m) {
            for (unsigned j=m*limit;j<(m+1)*limit;++j)
              if (got[j]!=want[j] || cnt[m]!=counts[m]) {
                fprintf(stderr,"index at %u row %u mode %u offset %u got %u x %u vs %u x %u\n",
                        p0,m,modes[i],j%limit,got[j],cnt[m],want[j],counts[m]);
                return 1;
              }
          }
          compared+=rows;
          printf(" %u/%u=%.2f",modes[i],threads[i],(cb.GPUEndTime-cb.GPUStartTime)*1e6/reps);
        }
      }
      puts("");
    }
    printf("exact index comparisons %u passed\n",compared);
  }
}
