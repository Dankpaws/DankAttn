// Scheduler-owned snapshots. Native little-endian RC1 format, no physical
// addresses or page numbers. Only publish a restored slot after EOF + auth/SHA.
// Encrypted by default (format = 2) via CNSA 2.0 AES-256-GCM + HKDF-SHA384 / HMAC-SHA384;
// opt-out via DANKATTN_CACHE_ENCRYPT=0 or [models.<m>.ssd_cache] encrypt = false (format = 1).
#pragma once
#include "../core/cache_crypto.h"
#include "../core/pcache.h"
#include <array>
#include <cstdlib>
#include <cstring>
#include <span>
#include <vector>
#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#else
#include <openssl/evp.h>
#endif

namespace hy4::ssd {
using Digest = std::array<uint8_t,32>;
struct Hash {
#ifdef __APPLE__
  CC_SHA256_CTX ctx;
  Hash() { CC_SHA256_Init(&ctx); }
  void add(const void* p, size_t n) {
    while (n) {
      const auto k = std::min<size_t>(n, 1u<<30);
      CC_SHA256_Update(&ctx,p,CC_LONG(k));
      p = static_cast<const char*>(p)+k;
      n -= k;
    }
  }
  Digest finish() { Digest d; CC_SHA256_Final(d.data(),&ctx); return d; }
#else
  EVP_MD_CTX* ctx = EVP_MD_CTX_new();
  Hash() { if (!ctx || !EVP_DigestInit_ex(ctx,EVP_sha256(),nullptr)) std::abort(); }
  ~Hash() { EVP_MD_CTX_free(ctx); }
  void add(const void* p,size_t n) { if (!EVP_DigestUpdate(ctx,p,n)) std::abort(); }
  Digest finish() {
    Digest d;
    if (!EVP_DigestFinal_ex(ctx,d.data(),nullptr)) std::abort();
    return d;
  }
#endif
  Hash(const Hash&) = delete;
  void field(const std::string& s) {
    const size_t n = s.size();
    add(&n,sizeof n);
    add(s.data(),n);
  }
};

constexpr uint32_t version = 1;
constexpr uint32_t version_encrypted = 2;
constexpr size_t ENC_CHUNK_BYTES = 256u << 10; // 256 KiB AES-256-GCM chunks
struct Header {
  uint32_t magic = 0x53593448, format = version, n = 0;
  Digest identity{}, key{};
};
static_assert(sizeof(Header)==76);

inline Digest key(const Digest& identity, std::span<const uint32_t> ids,
                  const dankattn::crypto::Context* crypto = nullptr) {
  Hash h;
  const uint32_t ver = crypto ? version_encrypted : version;
  h.add(&ver,4);
  h.add(identity.data(),identity.size());
  h.add(ids.data(),ids.size_bytes());
  Digest raw = h.finish();
  if (!crypto) return raw;
  uint8_t mac[48] = {};
  if (!crypto->hmac_sha384("dankattn/v1/hy4-ssd-id", raw.data(), raw.size(), mac)) return raw;
  Digest keyed{};
  std::memcpy(keyed.data(), mac, keyed.size());
  return keyed;
}

inline std::string hex(const Digest& d) {
  constexpr char digits[] = "0123456789abcdef";
  std::string s;
  for (auto b:d) { s += digits[b>>4]; s += digits[b&15]; }
  return s;
}

struct Stream {
  FILE* f;
  bool writing;
  const dankattn::crypto::Context* crypto = nullptr;
  Header aad_hdr{};
  bool encrypted_payload = false;
  uint64_t chunk_index = 0;
  std::vector<uint8_t> buf;
  size_t rpos = 0;
  bool eof_chunk = false;
  Hash hash{};
  size_t bytes = 0;

  void begin_encrypted(const Header& h) {
    aad_hdr = h;
    encrypted_payload = (crypto != nullptr);
    chunk_index = 0;
    buf.clear();
    rpos = 0;
    eof_chunk = false;
  }

  struct ChunkAad {
    uint64_t idx;
    uint32_t plain_len;
    uint32_t is_final;
    Header hdr;
    uint32_t pad;
  };
  static_assert(sizeof(ChunkAad) == 20 + sizeof(Header));

  bool write_chunk(const uint8_t* data, uint32_t len, bool is_final) {
    ChunkAad aad{chunk_index++, len, is_final ? 1u : 0u, aad_hdr, 0u};
    std::vector<uint8_t> sealed;
    if (!crypto->seal("dankattn/v1/hy4-ssd", &aad, sizeof(aad), data, len, sealed)) return false;
    if (fwrite(&len, sizeof(len), 1, f) != 1) return false;
    if (fwrite(sealed.data(), 1, sealed.size(), f) != sealed.size()) return false;
    bytes += sizeof(len) + sealed.size();
    return true;
  }

  bool flush_chunk() {
    if (!encrypted_payload || !writing || buf.empty()) return true;
    const uint32_t len = uint32_t(buf.size());
    bool ok = write_chunk(buf.data(), len, false);
    buf.clear();
    return ok;
  }

  bool read_next_chunk() {
    if (eof_chunk) return false;
    uint32_t len = 0;
    if (fread(&len, sizeof(len), 1, f) != 1 || len > ENC_CHUNK_BYTES) return false;
    const bool is_final = (len == 0);
    std::vector<uint8_t> sealed(size_t(len) + dankattn::crypto::AEAD_OVERHEAD);
    if (fread(sealed.data(), 1, sealed.size(), f) != sealed.size()) return false;
    bytes += sizeof(len) + sealed.size();
    ChunkAad aad{chunk_index++, len, is_final ? 1u : 0u, aad_hdr, 0u};
    buf.clear();
    if (!crypto->open("dankattn/v1/hy4-ssd", &aad, sizeof(aad), sealed.data(), sealed.size(), buf) ||
        buf.size() != len)
      return false;
    rpos = 0;
    if (is_final) eof_chunk = true;
    return true;
  }

  bool transfer_raw(void* p, size_t n) {
    if (!n) return true;
    if ((writing ? fwrite(p,1,n,f) : fread(p,1,n,f)) != n) return false;
    hash.add(p,n);
    bytes += n;
    return true;
  }

  bool transfer(void* p,size_t n) {
    if (!n) return true;
    if (!encrypted_payload) return transfer_raw(p, n);
    auto* ptr = static_cast<uint8_t*>(p);
    if (writing) {
      while (n > 0) {
        const size_t space = ENC_CHUNK_BYTES - buf.size();
        const size_t take = std::min(n, space);
        buf.insert(buf.end(), ptr, ptr + take);
        ptr += take;
        n -= take;
        if (buf.size() == ENC_CHUNK_BYTES && !flush_chunk()) return false;
      }
      return true;
    } else {
      while (n > 0) {
        if (rpos == buf.size()) {
          if (!read_next_chunk() || eof_chunk) return false;
        }
        const size_t avail = buf.size() - rpos;
        const size_t take = std::min(n, avail);
        std::memcpy(ptr, buf.data() + rpos, take);
        rpos += take;
        ptr += take;
        n -= take;
      }
      return true;
    }
  }

  bool finish() {
    if (encrypted_payload) {
      if (writing) return flush_chunk() && write_chunk(nullptr, 0, true);
      if (rpos != buf.size()) return false;
      if (!eof_chunk && !read_next_chunk()) return false;
      return eof_chunk && fgetc(f) == EOF && !ferror(f);
    }
    Digest actual = hash.finish(), expected;
    bytes += actual.size();
    if (writing) return fwrite(actual.data(),1,actual.size(),f)==actual.size();
    return fread(expected.data(),1,expected.size(),f)==expected.size() && expected==actual &&
           fgetc(f)==EOF && !ferror(f);
  }
  bool ring(void* base,uint32_t cap,uint32_t end,uint32_t rows,size_t stride) {
    const uint32_t at = (end-rows)%cap, first = std::min(rows,cap-at);
    return transfer(static_cast<uint8_t*>(base)+at*stride,first*stride) &&
           transfer(base,(rows-first)*stride);
  }
};

// Dimensions come exclusively from the live model. The one variable
// length per draft layer is bounded before allocation.
template<class Model,class Row>
size_t payload_size(Model& m,Row& r) {
  size_t size = 4*(r.logits.size()+r.hidden.size());
  for (const auto& s:r.sel) size += 4*(1+s.size());
  for (const auto& l:m.L)
    size += l.sparse ? std::min(r.n,4u)*512 + r.n*m.lat_row(l) + size_t((r.n+3)/4)*256
                     : size_t(std::min(r.n,m.window))*1152;
  return size;
}

template<class Model,class Row>
bool payload(Stream& io,Model& m,Row& r) {
  auto vector_io = [&](auto& v,size_t n) {
    if (!io.writing) v.resize(n);
    return v.size()==n && io.transfer(v.data(),n*4);
  };
  if (!vector_io(r.logits,m.vocab) || !vector_io(r.hidden,m.has_dfly ? m.H : 0)) return false;
  const size_t layers = m.has_dfly ? m.D.size() : 0;
  if (!io.writing) r.sel.resize(layers);
  if (r.sel.size()!=layers) return false;
  for (auto& s:r.sel) {
    uint32_t count = uint32_t(s.size());
    if (!io.transfer(&count,4) || count>m.selmax || !vector_io(s,count)) return false;
    for (auto pos:s) if (pos>=r.n) return false;
  }
  const auto& blocks = m.slots_[m.cur_slot].kv_blocks;
  if (blocks.size() < (r.n+127)/128) return false;
  std::vector<uint8_t> buf;
  for (size_t i=0;i<m.L.size();++i) {
    auto& l = m.L[i];
    if (!l.sparse) {
      if (!io.ring(l.lat.contents,m.swa_rows,r.n,std::min(r.n,m.window),1152)) return false;
      continue;
    }
    if (!io.ring(l.tokring.contents,m.tok_rows,r.n,std::min(r.n,4u),512)) return false;
    const auto stride = m.lat_row(l);
    buf.resize(128*stride);
    for (uint32_t off=0;off<r.n;off+=128) {
      const auto block = blocks[off/128], rows = std::min(128u,r.n-off);
      const auto len = rows*stride;
      const auto si = m.sparse_idx[i];
      if (io.writing && !m.kv_pager_pool.read_block_bytes(si,block,buf.data(),len)) return false;
      if (!io.transfer(buf.data(),len) || !io.transfer(m.index_keys(l.bk,i,block),((rows+3)/4)*256)) return false;
      if (!io.writing && !m.kv_pager_pool.write_block_bytes(si,block,buf.data(),len)) return false;
    }
  }
  return true;
}

struct Cache : dankattn::pcache::AsyncCache {
  Digest identity{};
  bool encrypt = true;
  dankattn::crypto::Context crypto;
  const dankattn::crypto::Context* io_crypto() const { return encrypt ? &crypto : nullptr; }
  std::string path_for(const Digest& d) const { return dir+"/"+hex(d)+ext; }

  static size_t encrypted_size(size_t plain_bytes) {
    const size_t chunks = (plain_bytes + ENC_CHUNK_BYTES - 1) / ENC_CHUNK_BYTES;
    return plain_bytes + chunks * (sizeof(uint32_t) + dankattn::crypto::AEAD_OVERHEAD);
  }
  static size_t entry_bytes(size_t n_toks, size_t payload_bytes, bool enc) {
    return enc
        ? (sizeof(Header) + encrypted_size(n_toks * 4) + encrypted_size(payload_bytes) +
           sizeof(uint32_t) + dankattn::crypto::AEAD_OVERHEAD)
        : (sizeof(Header) + n_toks * 4 + payload_bytes + sizeof(Digest));
  }

  static FILE* open_file(const std::string& path,bool write) {
    int fd = open(path.c_str(),O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK|
                  (write ? O_WRONLY|O_CREAT|O_EXCL : O_RDONLY),0600);
    if (fd<0) return nullptr;
    struct stat st{};
    FILE* f = nullptr;
    if (!fstat(fd,&st) && S_ISREG(st.st_mode) && st.st_uid==geteuid() && st.st_nlink==1)
      f = fdopen(fd,write ? "wb" : "rb");
    if (!f) close(fd);
    else setvbuf(f,nullptr,_IOFBF,1<<20);
    return f;
  }

  bool header(Stream& io,Entry& e,uint32_t cap) const {
    Header h;
    const uint32_t want_ver = encrypt ? version_encrypted : version;
    if (io.writing) {
      h.format = want_ver;
      h.n = uint32_t(e.toks.size());
      h.identity = identity;
      h.key = key(identity,e.toks,io_crypto());
    }
    if (!io.transfer_raw(&h,sizeof h) || h.magic!=Header{}.magic || h.format!=want_ver ||
        h.identity!=identity || !h.n || h.n>cap || path_for(h.key)!=e.path) return false;
    if (!io.writing) {
      struct stat st{};
      if (fstat(fileno(io.f),&st) || st.st_size<off_t(sizeof h+size_t(h.n)*4)) return false;
    }
    if (encrypt) io.begin_encrypted(h);
    e.toks.resize(h.n);
    if (!io.transfer(e.toks.data(),size_t(h.n)*4)) return false;
    if (encrypt && io.writing && !io.flush_chunk()) return false;
    return key(identity,e.toks,io_crypto())==h.key;
  }

  void start(std::string root,Digest id,uint32_t cap,size_t quota,size_t floor_bytes,int encrypt_opt=-1) {
    identity = id;
    dir = std::move(root);
    ext = ".hy4ssd";
    budget = quota;
    reserve = floor_bytes;
    crypto.reset();
    encrypt = (encrypt_opt < 0) ? dankattn::crypto::cache_encrypt_enabled() : (encrypt_opt != 0);
    if (encrypt && budget && !dir.empty() && dir != "0") {
      std::string err;
      if (!crypto.init_persistent(&err)) {
        // Fail closed: never silently downgrade to plaintext when encryption is enabled.
        fprintf(stderr, "hy4: SSD prompt cache encryption init failed (refusing plaintext fallback): %s\n", err.c_str());
        on = false;
        return;
      }
    }
    size_t total = 0;
    auto scan = [&](const std::string& path,Entry& e) {
      FILE* f = open_file(path,false);
      if (!f) return false;
      Stream io{f,false,io_crypto()};
      bool ok = header(io,e,cap);
      fclose(f);
      return ok;
    };
    auto matches = [](const std::string& name,const std::string& suffix) {
      return name.size()==64+suffix.size() && name.ends_with(suffix) &&
             name.find_first_not_of("0123456789abcdef")==64;
    };
    on = budget && !dir.empty() && dir!="0" && acquire_dir() &&
         dankattn::pcache::scan_dir(dir,ext,ents,clock,total,scan,matches) &&
         dankattn::pcache::make_room(ents,dir,0,budget,0,"");
    fprintf(stderr,"hy4: SSD prompt cache %s [%s] %s (%zu files)\n",
            on?"on":"off", encrypt?"encrypted":"plaintext", dir.c_str(), ents.size());
  }

  template<class Write>
  bool save(const std::vector<uint32_t>& ids,size_t size,Write write) {
    Entry e;
    e.path = path_for(key(identity,ids,io_crypto()));
    e.toks = ids;
    e.bytes = entry_bytes(ids.size(), size, encrypt);
    if (!on || ids.empty() || !dankattn::pcache::make_room(ents,dir,e.bytes,budget,reserve,"")) return false;
    const auto tmp = e.path+".tmp";
    FILE* f = open_file(tmp,true);
    if (!f) return false;
    Stream io{f,true,io_crypto()};
    bool ok = header(io,e,uint32_t(ids.size())) && write(io) && io.finish() && io.bytes==e.bytes &&
              !fflush(f) && !fsync(fileno(f));
    if (fclose(f) || !ok || rename(tmp.c_str(),e.path.c_str())) { unlink(tmp.c_str()); return false; }
    std::erase_if(ents,[&](const Entry& old){return old.path==e.path;});
    e.used = ++clock;
    ents.push_back(std::move(e));
    return true;
  }

  template<class Eligible,class Read>
  uint32_t restore(const std::vector<uint32_t>& ids,Eligible eligible,Read read) {
    if (!on) return 0;
    Entry* best = nullptr;
    for (auto& e:ents) {
      size_t n = e.toks.size();
      if (n && n<=ids.size() && (!best || n>best->toks.size()) && eligible(n) &&
          std::equal(e.toks.begin(),e.toks.end(),ids.begin())) best = &e;
    }
    if (!best) return 0;
    Entry e;
    e.path = best->path;
    FILE* f = open_file(e.path,false);
    if (!f) return 0;
    Stream io{f,false,io_crypto()};
    const auto n = uint32_t(best->toks.size());
    bool ok = header(io,e,n) && e.toks==best->toks && read(io,n) && io.finish();
    fclose(f);
    if (!ok) { best->toks.clear(); return 0; }
    best->used = ++clock;
    utimensat(AT_FDCWD,e.path.c_str(),nullptr,AT_SYMLINK_NOFOLLOW);
    return n;
  }
};
} // namespace hy4::ssd
