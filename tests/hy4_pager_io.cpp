// Exercise contiguous and scattered disk ranges, hot eviction and overflow.
#include "../engine/core/kv_pager.h"
#include <cassert>
#include <numeric>
#include <random>

// Rewinding a shared block can create a new, partial cold page at EOF.
// The pager must subsequently read a *whole* page. A later partial
// write must preserve the suffix of an already initialized page.
static void partial_cold_page(unsigned shift, unsigned mode) {
  using P = dankattn::KvPager;
  const size_t page_bytes = 640u << shift;
  P p;
  std::vector<uint8_t> mem(P::arena_bytes_for(2,4,4,page_bytes));
  assert(p.init(2,shift,4,4,3,640,mem.data(),"",mode));
  const uint32_t c=p.cold_page(2,0);
  auto io=[](auto& v) {
    for (auto& op : v) if (!P::run_one(op)) return false;
    return true;
  };
  std::vector<uint8_t> first(page_bytes,0x3b), second(3*640,0x51);
  for (unsigned pass=0; pass<3; ++pass) {
    if (pass) p.invalidate_block(2);
    if (pass==1) assert(p.write_block_bytes(1,2,first.data(),page_bytes));
    assert(p.write_block_bytes(1,2,second.data(),second.size()));
    uint32_t out=P::INVALID;
    assert(p.ensure(1,&c,1,true,false,&out,io));
    assert(out!=P::INVALID);
    for (size_t i=0; i<page_bytes; ++i)
      assert(mem[out*page_bytes+i] == (i<second.size()?0x51:pass==1?0x3b:0));
    p.unpin_all();
  }
}

int main() {
  using P = dankattn::KvPager;
  std::mt19937 rng(912);
  const unsigned hot=521, total=2*hot;
  for (unsigned mode: {0,1,2,3,7}) for (unsigned shift: {3,4,5,6,7}) {
    partial_cold_page(shift,mode);
    const size_t row_bytes = 64;
    const size_t bytes = row_bytes << shift;
    P p;
    std::vector<uint8_t> mem(P::arena_bytes_for(2,hot,hot,bytes));
    assert(p.init(2,shift,hot,hot,total,row_bytes,mem.data(),"",mode));
    std::vector<uint32_t> ids(total), out(total);
    std::iota(ids.begin(),ids.end(),0u);
    std::vector<uint8_t> expected(bytes*total);
    for (auto& x : expected) x = uint8_t(rng());
    unsigned written=0, read=0;
    auto io = [&](auto& jobs) {
      for (const auto& job : jobs) {
        assert(job.iov.size()<=256 && job.bytes()<=bytes*256);
        if (mode & 4) assert(job.bytes()<=524288);
        if (job.is_write) ++written;
        else ++read;
        if (!P::run_one(job)) return false;
      }
      return true;
    };
    for (unsigned pass=0;pass<2;++pass) {
      assert(p.ensure(1,ids.data()+pass*hot,hot,true,false,out.data(),io));
      for (unsigned j=0;j<hot;++j) {
        assert(out[j]!=P::INVALID);
        memcpy(mem.data()+out[j]*bytes,expected.data()+(pass*hot+j)*bytes,bytes);
      }
      p.unpin_all();
    }
    assert(mode & 1 ? written < 16 : written==hot);
    for (unsigned turn=0;turn<20;++turn) {
      p.begin_resolve();
      if (turn) std::shuffle(ids.begin(),ids.end(),rng);
      unsigned n=turn%2 ? hot : total;
      assert(p.ensure(1,ids.data(),n,false,true,out.data(),io));
      for (unsigned j=0;j<n;++j) {
        assert(out[j]!=P::INVALID);
        assert(memcmp(mem.data()+out[j]*bytes,expected.data()+ids[j]*bytes,bytes)==0);
      }
      p.unpin_all();
    }
    assert(read>0 && p.stats().overflow_peak==hot);
  }
}
