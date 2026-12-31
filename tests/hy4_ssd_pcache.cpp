#include "hy4/ssd_pcache.h"
#include "core/kv_pager.h"
#include <cassert>
#include <filesystem>
#include <fstream>
#include <random>
using namespace hy4::ssd;
namespace fs = std::filesystem;

struct Row {
  uint32_t n = 1026;
  std::vector<float> logits,hidden;
  std::vector<std::vector<uint32_t>> sel;
};
struct Buffer { void* contents; };
struct Layer { bool sparse; Buffer lat,tokring,bk; };
struct Slot { std::vector<uint32_t> kv_blocks; };
struct Model {
  uint32_t H=8,vocab=64,window=512,swa_rows=1024,tok_rows=1024,selmax=7;
  bool has_dfly=true;
  int cur_slot=0;
  std::vector<int> D{1,2}, sparse_idx{-1,0};
  std::vector<Slot> slots_{{{0,1,2,3,4,5,6,7,8}}};
  std::vector<uint8_t> swa,token,keys,arena;
  std::vector<Layer> L;
  dankattn::KvPager kv_pager_pool;
  size_t lat_row(const Layer&) { return 640; }
  uint8_t* index_keys(Buffer b,size_t,uint32_t block) {
    return static_cast<uint8_t*>(b.contents)+block*8192;
  }
  Model():swa(1024*1152),token(1024*512),keys(9*8192),
          arena(dankattn::KvPager::arena_bytes_for(1,4,4,32*640)),
          L{{false,{swa.data()},{},{}},{true,{},{token.data()},{keys.data()}}} {
    assert(kv_pager_pool.init(1,5,4,4,9,640,arena.data(),"",7));
  }
};

int main() {
  Hash h;
  h.add("abc",3);
  auto id=h.finish();
  assert(hex(id)=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  char root[]="/tmp/hy4-ssd-XXXXXX";
  assert(mkdtemp(root));
  std::mt19937 rng(13);
  auto fill=[&](auto& v){ for(auto& x:v) x=rng(); };
  Row r;
  r.sel={{0,3,511},{}};
  r.logits.resize(64);
  r.hidden.resize(8);
  fill(r.logits); fill(r.hidden);
  r.logits[3]=-0.f;
  Model src;
  fill(src.swa); fill(src.token); fill(src.keys);
  std::vector<uint8_t> lat(r.n*640);
  fill(lat);
  for (uint32_t i=0;i<r.n;i+=128)
    assert(src.kv_pager_pool.write_block_bytes(0,i/128,lat.data()+i*640,std::min(128u,r.n-i)*640));
  std::vector<uint32_t> ids(r.n);
  fill(ids);
  auto yes=[](size_t){return true;};
  auto never=[](Stream&,uint32_t){assert(false);return false;};
  std::string path;
  const size_t budget=5000000;
  {
    Cache c;
    c.start(root,id,2000,budget,0);
    assert(c.on);
    Cache busy;
    busy.start(root,id,2000,budget,0);
    assert(!busy.on);
    assert(c.save(ids,payload_size(src,r),[&](Stream& io){return payload(io,src,r);}));
    path=c.path_for(key(id,ids,c.io_crypto()));
    assert(fs::file_size(path)==c.ents[0].bytes);
    assert(!c.save(ids,1,[](Stream&){return false;}));
    assert(!fs::exists(path+".tmp"));
    std::ofstream(path+".tmp")<<"stale";
  }
  {
    Cache c;
    c.start(root,{},2000,budget,0);
    assert(!fs::exists(path+".tmp"));
    assert(!c.restore(ids,yes,never));
  }
  {
    Cache c;
    c.start(root,id,2000,budget,0);
    auto other=ids;
    other.back()++;
    assert(!c.restore(other,yes,never));
    other=ids;
    other.push_back(7);
    assert(!c.restore(other,[](size_t){return false;},never));
    Model dst;
    std::reverse(dst.slots_[0].kv_blocks.begin(),dst.slots_[0].kv_blocks.end());
    Row out;
    assert(c.restore(other,yes,[&](Stream& io,uint32_t n){
      out.n=n;
      return payload(io,dst,out);
    })==r.n);
    assert(out.sel==r.sel && out.hidden==r.hidden && out.logits.size()==r.logits.size());
    assert(!memcmp(out.logits.data(),r.logits.data(),4*r.logits.size()));
    for (unsigned i=0;i<512;++i) {
      auto at=(r.n-1-i)%1024;
      assert(!memcmp(&src.swa[at*1152],&dst.swa[at*1152],1152));
      if (i<4) assert(!memcmp(&src.token[at*512],&dst.token[at*512],512));
    }
    for (uint32_t i=0;i<r.n;i+=128) {
      auto rows=std::min(128u,r.n-i),block=8-i/128;
      std::vector<uint8_t> buf(rows*640);
      assert(dst.kv_pager_pool.read_block_bytes(0,block,buf.data(),buf.size()));
      assert(!memcmp(buf.data(),lat.data()+i*640,buf.size()));
      assert(!memcmp(src.keys.data()+i/128*8192,dst.keys.data()+block*8192,(rows+3)/4*256));
    }
  }
  std::ifstream input(path,std::ios::binary);
  std::string bytes((std::istreambuf_iterator<char>(input)),{});
  for (size_t at:{size_t(0),size_t(4),size_t(8),sizeof(Header),bytes.size()/2,bytes.size()-1,
                  bytes.size(),bytes.size()+1}) {
    auto bad=bytes;
    if (at<bad.size()) bad[at]^=1;
    else if (at==bad.size()) bad.pop_back();
    else bad+='x';
    std::ofstream(path,std::ios::binary)<<bad;
    Cache c;
    c.start(root,id,2000,budget,0);
    Model dst;
    Row out;
    assert(!c.restore(ids,yes,[&](Stream& io,uint32_t n){out.n=n;return payload(io,dst,out);}));
  }
  {
    Cache c;
    const size_t unit=Cache::entry_bytes(1,1,dankattn::crypto::cache_encrypt_enabled());
    c.start(root,id,2000,2*unit,0);
    assert(c.ents.empty());
    auto put=[&](uint32_t t){return c.save({t},1,[&](Stream& io){return io.transfer(&t,1);});};
    assert(put(1) && put(2));
    assert(c.restore({1},yes,[](Stream& io,uint32_t){char b;return io.transfer(&b,1)&&b==1;}));
    assert(put(3));
    assert(!c.restore({2},yes,never));
    assert(c.ents.size()==2 && c.ents.front().toks.front()==1);
    assert(!c.save({9},budget,[](Stream&){return true;}));
    assert(c.ents.size()==2);
  }
  fs::remove_all(root);
}
