// PYTHONPATH=server python3 bench/nc_dsa_fixture.py PACK
// clang++ -std=c++20 -fobjc-arc -Wno-deprecated-declarations -O2 -DDANKATTN_NC_PFM=4096 bench/nc_dsa_model.mm engine/nemochonk/vision.mm -framework Metal -framework Foundation -o build/nc-dsa-model
// build/nc-dsa-model PACK source.bin
#include "../engine/nemochonk/nemochonk.mm"
#include <numeric>
using namespace nemochonk;

int main(int argc,char** argv) {
  if(argc!=3) mtl::die("usage: nc-dsa-model PACK source.bin");
  @autoreleasepool {
    auto blob=mtl::slurp(argv[2]);
    if(blob.size()!=132096*4) mtl::die("wrong fixture size");
    Tokens fixture(blob.size()/4);
    memcpy(fixture.data(),blob.data(),blob.size());
    for(auto x:fixture) if(x>=VOCAB) mtl::die("invalid token");
    setenv("DANKATTN_NC_LANES","3",1);
    setenv("DANKATTN_NC_LANE_DEPTH","3",1);
    setenv("DANKATTN_NC_POOL_TOKENS","262144",1);
    setenv("DANKATTN_NC_PAIR_INDEX","1",1);
    setenv("DANKATTN_NC_FOUR_KEYS","1",1);
    setenv("DANKATTN_NC_OVERLAP","1",1);
    setenv("DANKATTN_NC_W8_PAIR_MASK","92",1);
    setenv("DANKATTN_NC_INDEX_MPP","1",1);
    Model m(argv[1],132096);
    if(m.lane_count()!=3) mtl::die("need three paged lanes");
    for(unsigned ctx:{32768u,131072u}) {
      for(unsigned i=0;i<3;++i) m.reset_lane(i);
      m.set_active_lane(0);
      m.impl->index_mpp=false;
      Rows root=Rows(fixture).first(ctx);
      for(unsigned i=0;i<ctx;i+=PFM) {
        unsigned n=std::min(PFM,ctx-i);
        m.step(root.subspan(i,n),i+n==ctx,true);
      }
      m.save_prompt(root,1,false,true);
      printf("prefill ctx=%u complete\n",ctx); fflush(stdout);
      for(unsigned lanes:{1u,3u}) for(unsigned width:{1u,2u,4u}) {
        const unsigned rows=lanes*width, warm=2, steps=12;
        Tokens lane(lanes), widths(lanes,width), inputs(rows);
        std::iota(lane.begin(),lane.end(),0);
        std::vector<float> ref(size_t(steps)*rows*VOCAB);
        int trial=-2;
        for(int arm:{0,1,0,1,1,0,1,0,0,1}) {
          for(auto l:lane) {
            m.reset_lane(l);
            if(m.impl->active_lane!=l || m.pos!=0) mtl::die("lane reset failed");
            if(m.resume_prompt(root,false)!=1 || m.pos!=ctx || m.lane_pos(l)!=ctx) mtl::die("lost checkpoint");
            m.clear_lane_hidden(l);
          }
          m.impl->index_mpp=arm;
          unsigned long long diffs=0;
          unsigned flips=0;
          double wall=0,gpu=0,sq=0,norm=0;
          float peak=0;
          for(unsigned i=0;i<warm+steps;++i) {
            for(auto l:lane) for(unsigned j=0;j<width;++j)
              inputs[l*width+j]=fixture[ctx+256*l+i*width+j];
            auto start=std::chrono::steady_clock::now();
            double g0=m.gpu_ms;
            if(width==1) m.step_lanes(lane,inputs,false);
            else {
              m.step_lanes_v2(lane,inputs,false,widths);
              m.commit_lanes_v2(lane,widths,widths);
              for(auto l:lane) m.clear_lane_hidden(l);
            }
            if(i<warm) continue;
            wall+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            gpu+=m.gpu_ms-g0;
            float* base=ref.data()+size_t(i-warm)*rows*VOCAB;
            if(trial==-2) memcpy(base,m.row(0),size_t(rows)*VOCAB*4);
            for(unsigned r=0;r<rows;++r) {
              auto x=m.row(r);
              auto y=base+r*VOCAB;
              flips+=(std::max_element(x,x+VOCAB)-x)!=(std::max_element(y,y+VOCAB)-y);
              for(unsigned j=0;j<VOCAB;++j) {
                if(!std::isfinite(x[j])) mtl::die("nonfinite logit");
                double d=double(x[j])-y[j];
                diffs+=x[j]!=y[j];
                peak=std::max(peak,std::abs(x[j]-y[j]));
                sq+=d*d;
                norm+=double(y[j])*y[j];
              }
            }
          }
          for(auto l:lane) if(m.lane_pos(l)!=ctx+(warm+steps)*width) mtl::die("position drift");
          printf("dsa ctx=%u lanes=%u width=%u trial=%d arm=%d steps=%u wall_ms=%.5f gpu_ms=%.5f diff=%llu maxabs=%.8g rel_l2=%.8g flips=%u\n",
                 ctx,lanes,width,trial++,arm,steps,wall/steps,gpu/steps,diffs,peak,std::sqrt(sq/norm),flips);
          fflush(stdout);
        }
      }
    }
  }
}
