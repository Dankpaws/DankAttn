// xcrun clang++ -O2 -std=c++20 -fobjc-arc -framework Metal -framework Foundation tests/test_hy4_router.mm -o /tmp/test_hy4_router
// Run at repository root with the same source loader and math mode as the engine.
#include "../engine/mtl.h"
#include <algorithm>
#include <cstring>
#include <random>

int main() {
  @autoreleasepool {
    mtl::Ctx ctx;
    const auto src = mtl::slurp("engine/kernels/hy4.metal");
    id<MTLComputePipelineState> pipes[3] = {
      ctx.pipe(src,"h4_route_m"),ctx.pipe(src,"h4_route_bitonic"),ctx.pipe(src,"h4_route_sorted")
    };
    constexpr unsigned rows=256, E=512, K=16, lat=1536, I=1536, Nin=E+lat+2*I;
    auto Y=ctx.buf(size_t(rows)*Nin*4), bias=ctx.buf(E*4);
    id<MTLBuffer> out[3][4];
    const size_t sizes[]={rows*K*4,rows*K*4,rows*lat*2,rows*(lat+I)*2};
    for (auto& o:out) for (int t=0;t<4;++t) o[t]=ctx.buf(sizes[t]);
    std::mt19937 rng(19244);
    std::uniform_real_distribution<float> val(-16,16);
    auto* buf=static_cast<float*>(Y.contents);
    unsigned compared=0;
    for (unsigned rep=0;rep<64;++rep) {
      @autoreleasepool {
        auto* b=static_cast<float*>(bias.contents);
        for (unsigned i=0;i<E;++i) b[i]=(rep%3==0)?0:((rep%3==1)?val(rng)/64:float(i%4)/4);
        for (unsigned m=0;m<rows;++m) {
          float* y=buf+m*Nin;
          for (unsigned i=0;i<Nin;++i) {
            float x=val(rng);
            if (i<E) switch (m%8) {
              case 0: x=0; break;
              case 1: x=i/32==rep%16?48.0f:-48.0f;break;
              case 2: x=float(int(rng()%8)-4);break;
              case 3: x=i%32==rep%32?32.0f:x-36;break;
              case 4: x=-100.f;break;
              case 5: x=float(i%16)-8.0f;break;
            }
            y[i]=x;
          }
        }
        const unsigned k=rep>=60?1+(rep-60)*4:16;
        struct {unsigned M,E,topk,Nin,lat,I;float scale;} a{rows,E,k,Nin,lat,I,2.5f};
        auto cb=[ctx.q commandBuffer];
        for (int i=0;i<3;i++) {
          auto e=[cb computeCommandEncoder];
          [e setComputePipelineState:pipes[i]];
          [e setBuffer:Y offset:0 atIndex:0];
          [e setBuffer:bias offset:0 atIndex:1];
          for (int t=0;t<4;++t) {
            memset(out[i][t].contents,0x23,sizes[t]);
            [e setBuffer:out[i][t] offset:0 atIndex:t+2];
          }
          [e setBytes:&a length:sizeof a atIndex:6];
          [e dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(512,1,1)];
          [e endEncoding];
        }
        [cb commit]; [cb waitUntilCompleted];
        if (cb.error) mtl::die(cb.error.localizedDescription.UTF8String);
        for (int v=1;v<3;v++) {
          for (int t=0;t<4;++t)
            if (std::memcmp(out[v][t].contents,out[0][t].contents,sizes[t])) {
              fprintf(stderr,"rep %u variant %d buffer %d differs\n",rep,v,t);
              return 1;
            }
          compared+=rows;
        }
        if (rep%3==0) for (unsigned j=0;j<k;++j)
          if (((uint32_t*)out[0][0].contents)[j]!=j) mtl::die("router tie break");
      }
    }
    printf("exact router comparisons %u passed\n",compared);
  }
}
