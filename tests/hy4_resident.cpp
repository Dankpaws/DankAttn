// c++ -std=c++20 -O2 tests/hy4_resident.cpp -o /tmp/resident && /tmp/resident
#include "../engine/core/kv_pager.h"
#include <cassert>
#include <array>
#include <random>
int main() {
  using Pager = dankattn::KvPager;
  auto io = [](auto& jobs) {
    for (const auto& job : jobs) if (!Pager::run_one(job)) return false;
    return true;
  };
  for (unsigned shift = 3; shift <= 7; ++shift) {
    Pager p;
    const unsigned ppb = 128u >> shift, hot = ppb + 1, rows = 1u << shift;
    std::vector<uint8_t> mem(Pager::arena_bytes_for(2,hot,4,rows));
    assert(p.init(2,shift,hot,4,4,1,mem.data()));
    std::vector<uint32_t> prefix{2,0}, map(ppb*2,Pager::INVALID), ids(hot), out(hot);
    for (unsigned i=0;i<ppb;++i) ids[i]=p.cold_page(2,i);
    ids.back()=p.cold_page(0,0);
    assert(!p.map_resident_prefix(1,prefix,1,map.data()));
    assert(p.ensure(1,ids.data(),hot,true,false,out.data(),io));
    assert(p.map_resident_prefix(1,prefix,129,map.data()));
    assert(std::equal(out.begin(),out.end(),map.begin()));
    assert(!p.map_resident_prefix(0,prefix,1,map.data()));
    assert(!p.map_resident_prefix(1,{2},129,map.data()));
    assert(!p.map_resident_prefix(1,{4},1,map.data()));
    assert(!p.map_resident_prefix(1,prefix,129+rows,map.data()));
    p.unpin_all();
    uint32_t id=p.cold_page(3,0), slot;
    assert(p.ensure(1,&id,1,true,false,&slot,io));
    assert(!p.map_resident_prefix(1,prefix,1,map.data())); // evicted
    p.begin_resolve();
    assert(p.ensure(1,ids.data(),hot,false,true,out.data(),io));
    assert(p.stats().overflow==1);
    assert(!p.map_resident_prefix(1,prefix,129,map.data())); // overflow is temporary
    p.unpin_all();
    assert(p.ensure(1,ids.data(),hot,false,false,out.data(),io));
    assert(p.map_resident_prefix(1,prefix,129,map.data()));
    assert(std::equal(out.begin(),out.end(),map.begin()));
    p.invalidate_block(0);
    assert(!p.map_resident_prefix(1,prefix,129,map.data()));
    assert(p.map_resident_prefix(1,prefix,128,map.data()));
  }
  std::mt19937 rng(40311);
  for (unsigned shift=3;shift<=7;++shift) {
    Pager p;
    const unsigned rows=1u<<shift, ppb=128u>>shift, hot=ppb*6+1;
    std::vector<uint8_t> mem(Pager::arena_bytes_for(3,hot,4,rows));
    assert(p.init(3,shift,hot,4,16,1,mem.data()));
    struct Slot {
      std::vector<uint32_t> blocks;
      std::vector<uint32_t> tables[3];
      Pager::PrefixBinding bound[3];
    };
    Slot slots[5];
    for (auto& sl:slots)
      for (auto& v:sl.tables) v.resize(ppb*12,Pager::INVALID);
    std::vector<uint32_t> reference(ppb*12);
    unsigned hits=0, misses=0;
    for (unsigned it=0;it<20000;++it) {
      auto& sl=slots[rng()%5];
      unsigned layer=rng()%3;
      if (rng()%23==0) p.invalidate_block(rng()%16);
      if (rng()%9==0 || sl.blocks.size()>=12) {
        if (!sl.blocks.empty()) sl.blocks.resize(rng()%sl.blocks.size());
        for (auto& b:sl.bound) b={};
      }
      if (sl.blocks.empty() || rng()%4==0) sl.blocks.push_back(rng()%16);
      const unsigned len=sl.blocks.size()*128;
      const unsigned end=1+rng()%len;
      std::vector<uint32_t> ids;
      if (rng()%6==0 && end<=hot*rows) {
        for (unsigned i=0;i<end;i+=rows) ids.push_back(p.cold_page(sl.blocks[i/128],i%128/rows));
      } else ids={p.cold_page(sl.blocks.back(),rng()%ppb)};
      std::vector<unsigned> out(ids.size());
      assert(p.ensure(layer,ids.data(),ids.size(),true,false,out.data(),io));
      auto& table=sl.tables[layer];
      bool full=p.map_resident_prefix(layer,sl.blocks,end,reference.data());
      bool bound=p.map_resident_prefix(layer,sl.blocks,end,table.data(),&sl.bound[layer]);
      assert(full==bound);
      if (full) {
        assert(std::equal(reference.begin(),reference.begin()+1+(end-1)/rows,table.begin()));
        ++hits;
      } else ++misses;
      p.unpin_all();
    }
    assert(hits>1000 && misses>1000);
  }
}
