// Verify the read-ahead interval while the preceding layer is still in use.
#include "../engine/core/kv_pager.h"
#include <cassert>
#include <numeric>
#include <random>

int main() {
  using Pager=dankattn::KvPager;
  constexpr unsigned layers=3, pool=17, cold=38;
  std::mt19937 rng(24328);
  for (unsigned mode: {0,1,3,7}) for (unsigned shift: {3,4,5,6,7})
    for (unsigned extra: {0,1,8,16,21}) {
      const size_t bytes=64u<<shift;
      const unsigned ov=cold-pool+extra, ppb=128u>>shift;
      std::vector<uint8_t> arena(Pager::arena_bytes_for(layers,pool,ov,bytes));
      Pager p;
      assert(p.init(layers,shift,pool,ov,cold,64,arena.data(),"",mode));
      std::vector<uint32_t> ids(cold), out(cold), blocks((cold+ppb-1)/ppb);
      std::iota(ids.begin(),ids.end(),0u);
      std::iota(blocks.begin(),blocks.end(),0u);
      std::vector<uint8_t> want(bytes*cold*layers);
      for (auto& v:want) v=uint8_t(rng());
      auto io=[](auto& ops) {
        for (auto& op:ops) if (!Pager::run_one(op)) return false;
        return true;
      };
      auto row=[&](unsigned s,unsigned id) {return want.data()+(cold*s+id)*bytes;};
      for (unsigned s=0;s<layers;++s) {
        for (unsigned i=0;i<cold;i+=pool) {
          unsigned n=std::min(pool,cold-i);
          assert(p.ensure(s,ids.data()+i,n,true,false,out.data(),io));
          for (unsigned j=0;j<n;++j) {
            assert(out[j]!=Pager::INVALID);
            memcpy(arena.data()+out[j]*bytes,row(s,i+j),bytes);
          }
          p.unpin_all();
        }
      }
      unsigned prev=0, prev_count=0;
      auto check=[&]() {
        for (unsigned j=0;j<prev_count;++j) {
          assert(out[j]<layers*pool+ov);
          assert(!memcmp(arena.data()+out[j]*bytes,row(prev,ids[j]),bytes));
        }
      };
      for (unsigned t=0;t<96;++t) {
        const unsigned s=t%layers;
        if (t%7==0) p.begin_resolve();
        else {
          const size_t budget=(t%3 ? 2*cold : 5)*bytes;
          const unsigned tokens=(cold<<shift)-(t%2);
          assert(p.stage_prefix(s,blocks,tokens,budget,io));
          check();
        }
        std::shuffle(ids.begin(),ids.end(),rng);
        const unsigned n=t%5 ? cold : 1+rng()%cold;
        assert(p.ensure(s,ids.data(),n,false,true,out.data(),io));
        prev=s; prev_count=n;
        check();
        p.unpin_all();
      }
      assert(p.stats().staged>0 && p.stats().overflow_peak<=ov);
      assert(!p.stage_prefix(layers,blocks,128u,bytes,io));
      assert(!p.stage_prefix(0,blocks,128u*blocks.size()+1u,bytes,io));
    }
}
