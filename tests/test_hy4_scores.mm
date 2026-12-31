// xcrun clang++ -O2 -std=c++20 -fobjc-arc -framework Metal -framework Foundation tests/test_hy4_scores.mm -o build/test_hy4_scores
// Compare the complete sparse score tile to the original float-Q implementation.
// Poison causal tails and shuffle the physical page table independently of Q.
#include "../engine/mtl.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

int main() {
  @autoreleasepool {
    mtl::Ctx ctx;
    const auto src=mtl::slurp("engine/kernels/hy4.metal");
    constexpr unsigned rows=128, slice=64, n=262144;
    constexpr unsigned modes[]={0,1,513,33,545,257,769,673,897};
    id<MTLComputePipelineState> prep[2], score[std::size(modes)];
    for (unsigned i=0; i<2; ++i)
      prep[i]=ctx.pipe(src,"h4_q_prep",{{"H4_INDEX",i?"512":"0"}});
    for (unsigned i=0; i<std::size(modes); ++i) {
      const unsigned f=modes[i];
      std::map<std::string,std::string> opts{{"PAGED_KV","1"},{"H4_INDEX",std::to_string(f)}};
      if (f&288) opts["H4_PAIRED_SCORE"]=(f&256)?"4":"2";
      if (f&128) opts["H4_SCORE_FLIP"]="1";
      score[i]=ctx.pipe(src,"h4_idx_score_mma",opts);
    }
    auto y=ctx.buf(rows*2048*4), rope=ctx.buf(rows*64*4), iq=ctx.buf(rows*2048*4),
         iw=ctx.buf(rows*16*4), bk=ctx.buf(n*128*2), table=ctx.buf(n/32*4),
         scores=ctx.buf((slice+1)*n*4), dummy=ctx.buf(4096);
    std::mt19937 rng(390215);
    std::uniform_real_distribution<float> value(-3.0f,3.0f);
    auto randomize=[&](id<MTLBuffer> buf) {
      auto p=static_cast<float*>(buf.contents);
      for (size_t i=0;i<buf.length/4;++i) p[i]=value(rng);
    };
    randomize(y); randomize(rope); randomize(iw);
    auto bytes=static_cast<uint16_t*>(bk.contents);
    for (size_t i=0;i<n*128;++i) bytes[i]=std::bit_cast<uint32_t>(value(rng))>>16;
    auto tab=static_cast<unsigned*>(table.contents);
    std::iota(tab,tab+n/32,0);
    std::shuffle(tab,tab+n/32,rng);
    struct Case {unsigned p0, count, row0;};
    const Case cases[]={{2039,31,0},{4096,63,0},{32759,1,0},{32759,7,0},{32759,64,0},
                        {131040,64,0},{524287,64,0},{1048512,64,0},{131015,17,64}};
    unsigned compared=0;
    for (auto [p0, count, row0]:cases) {
      const unsigned M=count+row0, top=p0+M-1, gmax=((top/4+31)&~31u);
      struct {unsigned M, nh, Nq, sparse, rs;} qa{M,0,2048,1,rows};
      struct {unsigned M,p0,dense,gmax,row0;} sa{M,p0,2048,gmax,row0};
      std::vector<unsigned> want((count+1)*gmax);
      printf("p%u/%u us",p0,count);
      for (unsigned i=0;i<std::size(modes);++i) {
        const unsigned f=modes[i], step=f&256?4:f&32?2:1;
        unsigned nx=((top+1)/4+255)/256, ny=(count+step-1)/step;
        if (f&128) std::swap(nx,ny);
        const unsigned reps=std::clamp(32000000u/(gmax*count),3u,64u);
        std::memset(scores.contents,0x67,want.size()*4);
        std::memset(iq.contents,0x5a,iq.length);
        for (unsigned run:{2u,reps}) {
          @autoreleasepool {
            auto cb=[ctx.q commandBuffer];
            auto e=[cb computeCommandEncoder];
            [e setComputePipelineState:prep[!!(f&512)]];
            [e setBuffer:y offset:0 atIndex:0];
            [e setBuffer:rope offset:0 atIndex:1];
            [e setBuffer:rope offset:0 atIndex:2];
            [e setBuffer:dummy offset:0 atIndex:3];
            [e setBuffer:dummy offset:0 atIndex:4];
            [e setBuffer:iq offset:0 atIndex:5];
            [e setBytes:&qa length:sizeof qa atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(16,M,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [e setComputePipelineState:score[i]];
            [e setBuffer:iq offset:0 atIndex:0];
            [e setBuffer:iw offset:0 atIndex:1];
            [e setBuffer:bk offset:0 atIndex:2];
            [e setBuffer:scores offset:0 atIndex:3];
            [e setBytes:&sa length:sizeof sa atIndex:4];
            [e setBuffer:table offset:0 atIndex:15];
            for (unsigned j=0;j<run;++j)
              [e dispatchThreadgroups:MTLSizeMake(nx,ny,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.error) mtl::die(cb.error.localizedDescription.UTF8String);
            if (run==reps) printf(" %u=%.2f",f,(cb.GPUEndTime-cb.GPUStartTime)*1e6/run);
          }
        }
        auto got=static_cast<unsigned*>(scores.contents);
        if (!i) {
          for (unsigned j=0;j<want.size();++j) {
            const unsigned m=row0+j/gmax, pos=p0+m;
            bool live=m<M && pos>=2048 && j%gmax<pos/4;
            if ((got[j]!=0x67676767)!=live || !std::isfinite(std::bit_cast<float>(got[j])))
              mtl::die("bad reference bounds or nonfinite score");
            want[j]=got[j];
          }
        } else {
          if (std::memcmp(got,want.data(),want.size()*4)) {
            auto j=std::mismatch(want.begin(),want.end(),got).first-want.begin();
            fprintf(stderr,"\nmode %u at row %zu group %zu got %08x vs %08x\n",
                    f,size_t(j/gmax),size_t(j%gmax),got[j],want[j]);
            return 1;
          }
          compared+=count;
        }
      }
      puts("");
    }
    printf("exact scores comparisons %u passed\n",compared);
  }
}
