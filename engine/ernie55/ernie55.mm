// DankAttn (ERNIE-5.5): Metal 4 engine implementation.
#define DANKATTN_MTL4_IMPL
#include "ernie55.h"
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <chrono>

extern char** environ;

namespace ernie55 {

static bool is_http(const std::string& s) {
  return s.rfind("http://", 0) == 0 || s.rfind("https://", 0) == 0;
}

static FILE* spawn_curl(const std::vector<std::string>& args, pid_t& out_pid) {
  int pfd[2];
  if (pipe(pfd) != 0) mtl::die("pipe for curl");
  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_addclose(&fa, pfd[0]);
  posix_spawn_file_actions_adddup2(&fa, pfd[1], STDOUT_FILENO);
  posix_spawn_file_actions_addclose(&fa, pfd[1]);
  std::vector<char*> argv;
  argv.reserve(args.size() + 1);
  for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
  argv.push_back(nullptr);
  pid_t pid = 0;
  int rc = posix_spawn(&pid, "/usr/bin/curl", &fa, nullptr, argv.data(), environ);
  posix_spawn_file_actions_destroy(&fa);
  close(pfd[1]);
  if (rc != 0) {
    close(pfd[0]);
    mtl::die("posix_spawn /usr/bin/curl");
  }
  FILE* fp = fdopen(pfd[0], "r");
  if (!fp) {
    close(pfd[0]);
    waitpid(pid, nullptr, 0);
    mtl::die("fdopen curl pipe");
  }
  out_pid = pid;
  return fp;
}

static int finish_curl(FILE* fp, pid_t pid) {
  fclose(fp);
  int status = 0;
  while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
  return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? 0 : -1;
}

static std::string http_get_string(const std::string& url) {
  pid_t pid = 0;
  FILE* fp = spawn_curl({"curl", "-fsSL", "--", url}, pid);
  std::string out;
  char buf[65536];
  size_t n;
  while ((n = fread(buf, 1, sizeof(buf), fp)) > 0) out.append(buf, n);
  if (finish_curl(fp, pid) != 0) mtl::die(("curl failed " + url).c_str());
  return out;
}

static id<MTLBuffer> http_get_buffer(id<MTLDevice> dev, const std::string& url, size_t& out_len) {
  // Query Content-Length via HEAD without invoking a shell
  pid_t hpid = 0;
  FILE* hfp = spawn_curl({"curl", "-fsSIL", "--", url}, hpid);
  size_t sz = 0;
  char lbuf[1024];
  while (fgets(lbuf, sizeof(lbuf), hfp)) {
    if (strncasecmp(lbuf, "content-length:", 15) == 0) {
      sz = strtoull(lbuf + 15, nullptr, 10);
    }
  }
  if (finish_curl(hfp, hpid) != 0 || sz == 0) mtl::die(("zero content-length for " + url).c_str());
  size_t aligned = (sz + 16383) & ~size_t(16383);
  id<MTLBuffer> b = [dev newBufferWithLength:aligned options:MTLResourceStorageModeShared];
  if (!b) mtl::die(("alloc buffer for " + url).c_str());
  uint8_t* dst = (uint8_t*)[b contents];
  pid_t pid = 0;
  FILE* fp = spawn_curl({"curl", "-fsSL", "--", url}, pid);
  size_t got = 0;
  while (got < sz) {
    size_t n = fread(dst + got, 1, std::min<size_t>(1 << 20, sz - got), fp);
    if (n == 0) break;
    got += n;
  }
  if (finish_curl(fp, pid) != 0 || got != sz) mtl::die(("short read " + url).c_str());
  out_len = aligned;
  return b;
}

using dankattn::parse_json;

static void pick_split(uint32_t N, uint32_t K, uint32_t gs, uint32_t slots, uint32_t& sgs, uint32_t& ksplit) {
  const uint32_t G = K / gs;
  const uint32_t nf = (N / 32u) * slots;
  // Hy4-style M5 Ultra split picker: hit >= 1024 active 32-col slices, prefer low sgs (no TG reduction when nf>=1024)
  uint32_t s_tot = G;
  for (uint32_t s = 1; s <= G; s++) {
    if (G % s == 0 && nf * s >= 1024u) { s_tot = s; break; }
  }
  // For grouped weights (slots > 1), mm2 GROUPED with ksplit > 1 needs per-slot counters; keep ksplit=1 for grouped
  if (slots > 1) {
    if (nf >= 512u) { sgs = 1u; ksplit = 1u; return; }
    sgs = 1u;
    for (uint32_t c = 4u; c >= 1u; c--) {
      if (s_tot >= c && G % c == 0) { sgs = c; break; }
    }
    ksplit = 1u;
    return;
  }
  // Prefer ksplit over large sgs to minimize shared-memory reduction overhead while keeping ksplit <= 8
  ksplit = 1u;
  for (uint32_t k = 8u; k >= 1u; k--) {
    if (s_tot % k == 0 && (s_tot / k) <= 4u) { ksplit = k; break; }
  }
  sgs = s_tot / ksplit;
  if (sgs > 4u) {
    sgs = 4u;
    ksplit = std::min(8u, G / sgs);
    while (G % (sgs * ksplit) != 0 && ksplit > 1u) ksplit--;
  }
}

Model::Model(const std::string& pack, uint32_t capacity) : dir(pack), cap(capacity) {
  auto t0 = std::chrono::steady_clock::now();
  const bool remote = is_http(dir);
  std::string man_str = remote ? http_get_string(dir + "/manifest.json")
                               : mtl::slurp((dir + "/manifest.json").c_str());
  NSDictionary* man = parse_json(man_str);

  H = [man[@"H"] unsignedIntValue];
  HC = [man[@"HC"] unsignedIntValue];
  nL = [man[@"nL"] unsignedIntValue];
  vocab = [man[@"vocab"] unsignedIntValue];
  E = [man[@"E"] unsignedIntValue];
  topk = [man[@"topk"] unsignedIntValue];
  I = [man[@"I"] unsignedIntValue];
  moe_I = [man[@"moe_I"] unsignedIntValue];
  moe_lat = [man[@"moe_lat"] unsignedIntValue];
  nh = [man[@"nh"] unsignedIntValue];
  hd = [man[@"hd"] unsignedIntValue];
  nope = [man[@"nope"] unsignedIntValue];
  rdim = [man[@"rdim"] unsignedIntValue];
  o_groups = [man[@"o_groups"] unsignedIntValue];
  o_rank = [man[@"o_rank"] unsignedIntValue];
  win = [man[@"window"] unsignedIntValue];
  idx_topk = [man[@"idx_topk"] unsignedIntValue];
  sk_iters = [man[@"hc_sinkhorn_iters"] unsignedIntValue];
  bos = [man[@"bos"] unsignedIntValue];
  eos = [man[@"eos"] unsignedIntValue];
  eps = [man[@"eps"] floatValue];
  hc_eps = [man[@"hc_eps"] floatValue];
  situ_beta = [man[@"situ_beta"] floatValue];
  situ_lbeta = [man[@"situ_lbeta"] floatValue];
  hadamard = man[@"hadamard"] ? [man[@"hadamard"] boolValue] : false;

  if (cap % 128) mtl::die("capacity must be a multiple of 128");
  exact = dankattn::env_b("E5_EXACT", false);
  const bool want_mtl4 = dankattn::env_b("DANKATTN_MTL4", true);
  if (want_mtl4) C.track = true;

  // Load weight shards (mmap locally, or HTTP stream into unified RAM)
  MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
  rsd.label = @"ernie55-weights";
  NSError* err = nil;
  id<MTLResidencySet> rs = [C.dev newResidencySetWithDescriptor:rsd error:&err];
  if (!rs) mtl::die("residency set", err);

  NSArray* flist = man[@"files"];
  NSDictionary* T = man[@"tensors"];
  // Embedding offload: the table must start its shard and end on a page boundary, so the rest of the shard
  // maps as its own GPU buffer and the table as plain page-cached memory.
  int emb_file = -1;
  size_t emb_len = 0;
  if (!remote && dankattn::env_b("E5_EMBED_SSD", true)) {
    NSDictionary* et = T[@"embed"];
    const size_t pg = size_t(getpagesize());
    const uint64_t eoff = [et[@"off"] unsignedLongLongValue], eb = [et[@"bytes"] unsignedLongLongValue];
    if (et && eoff == 0 && eb > 0 && eb % pg == 0) {
      emb_file = int([et[@"file"] unsignedIntValue]);
      emb_len = size_t(eb);
    }
  }
  uint32_t fi = 0;
  for (NSString* f in flist) {
    std::string fn = [f UTF8String];
    mtl::check_pack_filename(fn);
    size_t len = 0;
    id<MTLBuffer> b = nil;
    uint64_t base = 0;
    if (remote) {
      fprintf(stderr, "\rloading shard %u/%lu (%s)...", fi + 1, (unsigned long)[flist count], fn.c_str());
      b = http_get_buffer(C.dev, dir + "/" + fn, len);
    } else if (int(fi) == emb_file) {
      const std::string p = dir + "/" + fn;
      const int fd = open(p.c_str(), O_RDONLY);
      if (fd < 0) mtl::die(("open " + p).c_str());
      struct stat st{};
      if (fstat(fd, &st) != 0) mtl::die(("stat " + p).c_str());
      const size_t sz = size_t(st.st_size), pg = size_t(getpagesize());
      if (sz <= emb_len) mtl::die("embed shard has nothing after the table");
      void* eh = mmap(nullptr, emb_len, PROT_READ, MAP_SHARED, fd, 0);
      const size_t rest = sz - emb_len, msz = (rest + pg - 1) & ~(pg - 1);
      void* gp = mmap(nullptr, msz, PROT_READ, MAP_SHARED, fd, off_t(emb_len));
      close(fd);
      if (eh == MAP_FAILED || gp == MAP_FAILED) mtl::die(("mmap " + p).c_str());
      embed_host = (const uint8_t*)eh;
      embed_host_bytes = emb_len;
      b = [C.dev newBufferWithBytesNoCopy:gp length:msz options:MTLResourceStorageModeShared
                              deallocator:^(void* q, NSUInteger l) { munmap(q, l); }];
      if (!b) mtl::die(("metal mmap buffer " + p).c_str());
      len = rest;
      base = emb_len;
    } else {
      std::string p = dir + "/" + fn;
      b = dankattn::mmap_file(C.dev, p, len, MAP_SHARED);
    }
    [rs addAllocation:b];
    files.push_back(b);
    file_base.push_back(base);
    mapped_bytes += len;
    fi++;
  }
  if (remote) fprintf(stderr, " done (%.2f GiB)\n", mapped_bytes / double(1024.0 * 1024 * 1024));
  [rs commit];
  [rs requestResidency];
  [C.q addResidencySet:rs];
  if (want_mtl4) {
    mtl4.init(C.dev);
    mtl4.add_residency_set(rs);
  }

  // tensor offsets are file offsets; a GPU buffer may start past an offloaded embedding table
  auto rebase = [&](uint32_t file, uint64_t off, const std::string& name) -> uint64_t {
    if (file < file_base.size()) {
      if (off < file_base[file]) mtl::die(("tensor inside the offloaded embedding range: " + name).c_str());
      return off - file_base[file];
    }
    return off;
  };
  auto lin = [&](const std::string& name, uint32_t slots = 1) {
    NSDictionary* t = T[@(name.c_str())];
    if (!t) mtl::die(("missing tensor " + name).c_str());
    Lin l;
    l.woff = rebase([t[@"file"] unsignedIntValue], [t[@"off"] unsignedLongLongValue], name);
    l.w = mtl::checked_file(files, [t[@"file"] unsignedIntValue], l.woff, 0, name);
    l.soff = rebase([t[@"sfile"] unsignedIntValue], [t[@"soff"] unsignedLongLongValue], name + ".scales");
    l.s = mtl::checked_file(files, [t[@"sfile"] unsignedIntValue], l.soff, 0, name + ".scales");
    l.N = [t[@"N"] unsignedIntValue];
    l.K = [t[@"K"] unsignedIntValue];
    l.bits = [t[@"bits"] unsignedIntValue];
    l.gs = [t[@"gs"] unsignedIntValue];
    l.experts = [t[@"experts"] unsignedIntValue];
    pick_split(l.N, l.K, l.gs, slots, l.sgs, l.ksplit);
    return l;
  };
  auto raw = [&](const std::string& name) {
    NSDictionary* t = T[@(name.c_str())];
    if (!t) mtl::die(("missing tensor " + name).c_str());
    Raw r;
    r.off = rebase([t[@"file"] unsignedIntValue], [t[@"off"] unsignedLongLongValue], name);
    r.bytes = [t[@"bytes"] unsignedLongLongValue];
    r.b = mtl::checked_file(files, [t[@"file"] unsignedIntValue], r.off, r.bytes, name);
    return r;
  };

  if (!embed_host) embed = raw("embed");
  hch_fn = raw("hch.fn");
  hch_base = raw("hch.base");
  hch_scale = raw("hch.scale");
  norm = raw("norm");
  lm_head = lin("lm_head");
  mm_r = raw("multimax.r");
  mm_t = raw("multimax.t");

  NSArray* crs = man[@"compress_ratios"];
  L.resize(nL);
  const size_t alloc0 = C.allocated;
  for (uint32_t i = 0; i < nL; i++) {
    Layer& l = L[i];
    std::string p = "L" + std::to_string(i);
    l.is_dsa = [crs[i] intValue] <= 0;
    l.is_moe = (i >= 1);

    l.ahc_fn = raw(p + ".ahc.fn");
    l.ahc_base = raw(p + ".ahc.base");
    l.ahc_scale = raw(p + ".ahc.scale");
    l.mhc_fn = raw(p + ".mhc.fn");
    l.mhc_base = raw(p + ".mhc.base");
    l.mhc_scale = raw(p + ".mhc.scale");
    l.attn_norm = raw(p + ".attn_norm");
    l.ffn_norm = raw(p + ".ffn_norm");
    l.vha_m = raw(p + ".attn.vha_m");
    l.sink = raw(p + ".attn.sink");
    l.attn_in = lin(p + ".attn.in");
    l.attn_qb = lin(p + ".attn.qb");

    if (!l.is_dsa) {
      l.q_norm = raw(p + ".attn.q_norm");
      l.kv_norm = raw(p + ".attn.kv_norm");
      l.comp_ape = raw(p + ".attn.comp_ape");
      l.comp_norm = raw(p + ".attn.comp_norm");
      l.wo_a = lin(p + ".attn.wo_a", o_groups);
      l.wo_b = lin(p + ".attn.wo_b");
    } else {
      l.qa_norm = raw(p + ".attn.qa_norm");
      l.kva_norm = raw(p + ".attn.kva_norm");
      l.idx_kn_w = raw(p + ".attn.idx_kn_w");
      l.idx_kn_b = raw(p + ".attn.idx_kn_b");
      l.kb = lin(p + ".attn.kb", nh);
      l.vb = lin(p + ".attn.vb", nh);
      l.attn_o = lin(p + ".attn.o");
    }

    if (!l.is_moe) {
      l.mlp_gu = lin(p + ".mlp.gu");
      l.mlp_dn = lin(p + ".mlp.dn");
    } else {
      l.moe_in = lin(p + ".moe.in");
      l.moe_bias = raw(p + ".moe.bias");
      l.moe_rscale = raw(p + ".moe.rscale");
      l.moe_lnorm = raw(p + ".moe.lnorm");
      l.moe_gu = lin(p + ".moe.gu", topk);
      l.moe_dn = lin(p + ".moe.dn", topk);
      l.moe_out = lin(p + ".moe.out");
    }
  }

  // Slot 0: this conversation's per-position and ring state
  slots_.resize(1);
  {
    Slot& s = slots_[0];
    s.cap = cap;
    s.comp_cache.assign(nL, nil); s.swa_kv.assign(nL, nil); s.comp_kv.assign(nL, nil); s.comp_sc.assign(nL, nil);
    s.lat_q8.assign(nL, nil); s.idx_k8.assign(nL, nil);
    for (uint32_t i = 0; i < nL; i++) {
      if (!L[i].is_dsa) {
        s.comp_cache[i] = C.buf(size_t(cap / 128) * 512 * 2);
        s.swa_kv[i] = C.buf(size_t(HCA_RING) * 512 * 2);
        s.comp_kv[i] = C.buf(size_t(COMP_RING) * 512 * 4);
        s.comp_sc[i] = C.buf(size_t(COMP_RING) * 512 * 4);
      } else {
        s.lat_q8[i] = C.buf(size_t(cap) * 672);
        s.idx_k8[i] = C.buf(size_t(cap) * 136);
      }
    }
    bind_slot_layers(0);
  }

  // Build RoPE tables (HCA YaRN + DSA plain)
  cos_hca = C.buf(size_t(cap) * 32 * 4);
  sin_hca = C.buf(size_t(cap) * 32 * 4);
  cos_mla = C.buf(size_t(cap) * 32 * 4);
  sin_mla = C.buf(size_t(cap) * 32 * 4);
  {
    const double base_hca = [man[@"compress_rope_theta"] doubleValue];
    const double base_mla = [man[@"rope_theta"] doubleValue];
    NSDictionary* rsc = man[@"rope_scaling"];
    const double factor = [rsc[@"factor"] doubleValue];
    const double orig_max = [rsc[@"original_max_position_embeddings"] doubleValue];
    const double beta_fast = [rsc[@"beta_fast"] doubleValue];
    const double beta_slow = [rsc[@"beta_slow"] doubleValue];

    auto find_corr = [&](double nrot) {
      return (64.0 * std::log(orig_max / (nrot * 2.0 * M_PI))) / (2.0 * std::log(base_hca));
    };
    double low = std::max(std::floor(find_corr(beta_fast)), 0.0);
    double high = std::min(std::ceil(find_corr(beta_slow)), 63.0);
    if (low == high) high += 0.001;

    double inv_hca[32], inv_mla[32];
    for (int j = 0; j < 32; j++) {
      double pf = std::pow(base_hca, double(2 * j) / 64.0);
      double ramp = std::clamp((double(j) - low) / (high - low), 0.0, 1.0);
      inv_hca[j] = (1.0 / (factor * pf)) * ramp + (1.0 / pf) * (1.0 - ramp);
      inv_mla[j] = 1.0 / std::pow(base_mla, double(2 * j) / 64.0);
    }
    float* ch = (float*)[cos_hca contents];
    float* sh = (float*)[sin_hca contents];
    float* cm = (float*)[cos_mla contents];
    float* sm = (float*)[sin_mla contents];
    for (uint32_t t = 0; t < cap; t++) {
      for (int j = 0; j < 32; j++) {
        double ah = double(t) * inv_hca[j];
        double am = double(t) * inv_mla[j];
        ch[size_t(t) * 32 + j] = float(std::cos(ah));
        sh[size_t(t) * 32 + j] = float(std::sin(ah));
        cm[size_t(t) * 32 + j] = float(std::cos(am));
        sm[size_t(t) * 32 + j] = float(std::sin(am));
      }
    }
  }

  // Scratch buffers (sized for PREFILL_M=640; alias big_c with mmpart when !hadamard to save 42 MB!)
  ids_buf = C.buf(PREFILL_M * 4);
  h_buf = C.buf(size_t(PREFILL_M) * HC * H * 4);
  h_tmp = C.buf(size_t(MAXM) * HC * H * 4);
  post_buf = C.buf(size_t(PREFILL_M) * HC * 4);
  comb_buf = C.buf(size_t(PREFILL_M) * HC * HC * 4);
  x_f32 = nil;  // unused (removed dead write)
  y_f32 = C.buf(size_t(PREFILL_M) * H * 4);
  frag_a = C.buf(size_t(PREFILL_M) * 16384 * 2);
  frag_b = C.buf(size_t(64) * PREFILL_M * 512 * 2);
  big_a = C.buf(size_t(PREFILL_M) * 40960 * 4);
  big_b = C.buf(size_t(PREFILL_M) * 32768 * 4);
  mmpart = C.buf(std::max(size_t(MAXM) * 201216 * 4 * 4, size_t(PREFILL_M) * 16384 * 4));
  big_c = hadamard ? C.buf(size_t(PREFILL_M) * 40960u * 4) : mmpart;
  q_rope = C.buf(size_t(PREFILL_M) * 64 * 64 * 4);
  iq_h = mmpart;  // aliased with mmpart (only live during dsa_q_prep -> dsa_idx_score, saves ~29 MB!)
  idx_w = C.buf(size_t(PREFILL_M) * 64 * 4);
  idx_sc = C.buf(size_t(IDX_SUB) * cap * 4);
  idx_sel = C.buf(size_t(PREFILL_M) * (idx_topk + win) * 4);
  idx_len = C.buf(size_t(PREFILL_M) * 4);
  top_ids = C.buf(size_t(PREFILL_M) * topk * 4);
  top_w = C.buf(size_t(PREFILL_M) * topk * 4);
  slots_buf = C.buf(64 * 4);
  nslots_buf = C.buf(4);
  for (uint32_t i = 0; i < 64; i++) ((uint32_t*)[slots_buf contents])[i] = i;
  *(uint32_t*)[nslots_buf contents] = 64;
  moe_slots = C.buf(512 * 4);
  moe_nslots = C.buf(4);
  roff = C.buf(512 * 4);
  rcnt = C.buf(512 * 4);
  rlist = C.buf(size_t(PREFILL_M) * topk * 4);
  cidx = C.buf(size_t(PREFILL_M) * topk * 4);
  wtile = C.buf((512 + size_t(PREFILL_M) * topk / 16 + 16) * 4);
  moe_ind = C.buf(32);
  hcpart = C.buf(size_t(PREFILL_M) * 16u * 34u * 4u);
  comp_kv_tmp = C.buf(size_t(PREFILL_M) * 512u * 4u);
  comp_sc_tmp = C.buf(size_t(PREFILL_M) * 512u * 4u);
  counters = C.buf(65536 * 4);
  memset([counters contents], 0, 65536 * 4);
  logits_buf = C.buf(size_t(MAXM) * vocab * 4);
  row_lane_b = C.buf(MAXM * 4);
  row_pos_b = C.buf(MAXM * 4);
  if (embed_host) {
    emb_rows = C.buf(size_t(PREFILL_M) * H * 2);
    iota_buf = C.buf(PREFILL_M * 4);
    for (uint32_t i = 0; i < PREFILL_M; i++) ((uint32_t*)[iota_buf contents])[i] = i;
  }

  state_bytes = C.allocated - alloc0;
  if (want_mtl4) {
    mtl4.add_buffers(C.made);
    fprintf(stderr, "ernie55: Metal 4 command encoding enabled (DANKATTN_MTL4=1, %zu tracked bufs)\n", C.made.size());
  }
  residency.start({rs, mtl4.own_rs}, dankattn::env_i("E5_RESIDENCY_MS", 1000));

  // Load Metal sources
  const std::string root = mtl::tree_root();
  mm2_src = mtl::slurp((root + "/engine/kernels/mm2.metal").c_str());
  e5_src = mtl::slurp((root + "/engine/kernels/ernie55.metal").c_str());

  double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3;
  fprintf(stderr, "ernie55 loaded: %u layers, cap=%u, weights=%.2f GiB, state=%.2f GiB%s (%.0f ms)\n",
          nL, cap, mapped_bytes / double(1024.0 * 1024 * 1024),
          state_bytes / double(1024.0 * 1024 * 1024),
          embed_host ? ", embedding table page-cached (E5_EMBED_SSD)" : "", ms);
  mtl::check_wired_limit(mapped_bytes + C.allocated, C.dev);
}

id<MTLComputePipelineState> Model::e5_pipe(const std::string& fn) {
  auto it = e5_pcache.find(fn);
  if (it != e5_pcache.end()) return it->second;
  static const bool unsorted = dankattn::env_b("E5_UNSORTED_TOPK", false);  // A/B: the old arrival-order top-k
  id<MTLComputePipelineState> p = unsorted ? C.pipe(e5_src, fn, {{"UNSORTED_TOPK", "1"}}) : C.pipe(e5_src, fn, {});
  e5_pcache[fn] = p;
  return p;
}

id<MTLComputePipelineState> Model::mm1_pipe(uint32_t bits, uint32_t gs, bool grouped, uint32_t fuse) {
  const uint64_t key = (1ULL << 56) | (uint64_t(bits) << 32) | (uint64_t(gs) << 16) | (uint64_t(grouped) << 8) | fuse;
  auto it = mm_pcache.find(key);
  if (it != mm_pcache.end()) return it->second;
  std::map<std::string, std::string> defs;
  defs["WBITS"] = std::to_string(bits);
  defs["GS"] = std::to_string(gs);
  if (grouped) defs["GROUPED"] = "1";
  if (fuse) defs["FUSE"] = std::to_string(fuse);
  static const bool w2_bit = getenv("E5_W2_BIT") && atoi(getenv("E5_W2_BIT")) != 0;
  if (w2_bit) defs["W2_BIT"] = "1";
  id<MTLComputePipelineState> p = C.pipe(mm2_src, "mm1", defs);
  mm_pcache[key] = p;
  return p;
}

void Model::dispatch_mm1(id<MTLComputeCommandEncoder> e, const Lin& w, id<MTLBuffer> X, id<MTLBuffer> Y,
                         id<MTLBuffer> sl, size_t sl_off, uint32_t nz, uint32_t xstride_u4, uint32_t ystride_f32,
                         uint32_t fuse, id<MTLBuffer> extra_buf, size_t extra_off) {
  const bool grouped = (sl != nil);
  const uint32_t raw_bits = (w.bits == 2 || w.bits == 20) ? 2u : w.bits;
  const uint32_t wunit = (raw_bits == 2 || raw_bits == 6) ? 8u : 16u;
  const uint32_t G = w.K / w.gs;
  const uint32_t nf_tot = (w.N / 32u) * (grouped ? nz : 1u);
  static const uint32_t max_nft = getenv("E5_MM1_NFT") ? uint32_t(atoi(getenv("E5_MM1_NFT"))) : 1u;
  static const uint32_t sgs_thr = getenv("E5_MM1_SGSTHR") ? uint32_t(atoi(getenv("E5_MM1_SGSTHR"))) : 1024u;
  static const uint32_t max_sgs = getenv("E5_MM1_MAXSGS") ? uint32_t(atoi(getenv("E5_MM1_MAXSGS"))) : 8u;
  static const uint32_t s1_thr = getenv("E5_MM1_S1THR") ? uint32_t(atoi(getenv("E5_MM1_S1THR"))) : 2048u;
  uint32_t sgs1 = 1u;
  if (nf_tot >= s1_thr) sgs1 = 1u;
  else if (nf_tot <= 128u && G % 32u == 0 && max_sgs >= 32u) sgs1 = 32u;
  else if (nf_tot < sgs_thr / 4u && G % 16u == 0 && max_sgs >= 16u) sgs1 = 16u;
  else if (nf_tot < sgs_thr / 2u && G % 8u == 0 && max_sgs >= 8u) sgs1 = 8u;
  else if (nf_tot < sgs_thr && G % 4u == 0 && max_sgs >= 4u) sgs1 = 4u;
  else if (nf_tot < sgs_thr * 2u && G % 2u == 0 && max_sgs >= 2u) sgs1 = 2u;
  uint32_t nft1 = 1u;
  while (sgs1 * nft1 < 4u && nft1 < max_nft && (w.N / 32u) % (nft1 * 2u) == 0) nft1 *= 2u;
  MmArgs a{};
  a.N = w.N;
  a.K = w.K;
  a.M = 1u;
  a.ksplit = 1u;
  a.wstride = grouped ? uint32_t(size_t(w.N) * w.K * raw_bits / 8 / wunit) : 0u;
  a.sstride = grouped ? uint32_t(size_t(w.N) * (w.K / w.gs)) : 0u;
  a.xstride = xstride_u4;
  a.ystride = ystride_f32;
  a.sgs = sgs1;
  [e setComputePipelineState:mm1_pipe(w.bits, w.gs, grouped, fuse)];
  if (mtl4.enabled && e == (id<MTLComputeCommandEncoder>)mtl4.proxy && fuse != 2u) {
    id<MTLBuffer> bufs[7] = {w.w, w.s, X, Y, nil, (grouped ? sl : slots_buf), (fuse == 1u ? extra_buf : nil)};
    NSUInteger offs[7] = {w.woff, w.soff, 0, 0, 0, (grouped ? sl_off : 0), (fuse == 1u ? extra_off : 0)};
    mtl4.bind_baked(bufs, offs, fuse == 1u ? 7u : 6u, 4u, &a, sizeof(a));
  } else {
    [e setBuffer:w.w offset:w.woff atIndex:0];
    [e setBuffer:w.s offset:w.soff atIndex:1];
    [e setBuffer:X offset:0 atIndex:2];
    [e setBuffer:Y offset:0 atIndex:3];
    [e setBytes:&a length:sizeof(a) atIndex:4];
    [e setBuffer:(grouped ? sl : slots_buf) offset:(grouped ? sl_off : 0) atIndex:5];
    if (fuse == 1u) {
      [e setBuffer:extra_buf offset:extra_off atIndex:6];
    } else if (fuse == 2u) {
      float situ_p[2] = {situ_beta, situ_lbeta};
      [e setBytes:situ_p length:sizeof(situ_p) atIndex:6];
    }
  }
  [e dispatchThreadgroups:MTLSizeMake(w.N / 32u / nft1, 1, grouped ? nz : 1)
    threadsPerThreadgroup:MTLSizeMake(32u * sgs1 * nft1, 1, 1)];
}

id<MTLComputePipelineState> Model::mm2_pipe(uint32_t bits, uint32_t gs, bool grouped, bool multi_slot, uint32_t epi) {
  const uint64_t key = (2ULL << 56) | (uint64_t(bits) << 32) | (uint64_t(gs) << 16) |
                       (uint64_t(grouped) << 8) | (uint64_t(multi_slot) << 4) | epi;
  auto it = mm_pcache.find(key);
  if (it != mm_pcache.end()) return it->second;
  std::map<std::string, std::string> defs;
  defs["WBITS"] = std::to_string(bits);
  defs["GS"] = std::to_string(gs);
  static const std::string pf_s = getenv("E5_PF") ? std::string(getenv("E5_PF")) : "1";
  defs["TILES"] = "1";
  defs["XMODE"] = "0";
  defs["PF"] = pf_s;
  if (grouped) defs["GROUPED"] = "1";
  if (multi_slot) defs["SLOTS"] = "1";
  if (epi) defs["EPI"] = std::to_string(epi);
  id<MTLComputePipelineState> p = C.pipe(mm2_src, "mm2", defs);
  mm_pcache[key] = p;
  return p;
}

id<MTLComputePipelineState> Model::mmp_pipe(uint32_t bits, uint32_t gs, uint32_t epi) {
  const uint64_t key = (3ULL << 56) | (uint64_t(bits) << 32) | (uint64_t(gs) << 16) | epi;
  auto it = mm_pcache.find(key);
  if (it != mm_pcache.end()) return it->second;
  std::map<std::string, std::string> defs;
  defs["WBITS"] = std::to_string(bits);
  defs["GS"] = std::to_string(gs);
  defs["MMP_FAST"] = "1";
  defs["MMP_NF"] = "2";
  defs["MMP_CH"] = "8";
  if (epi) {
    defs["EPI"] = std::to_string(epi);
    if (epi == 3u) {
      defs["SITU_BETA"] = std::to_string(situ_beta);
      defs["SITU_LBETA"] = std::to_string(situ_lbeta);
    }
  }
  id<MTLComputePipelineState> p = C.pipe(mm2_src, "mmp", defs);
  mm_pcache[key] = p;
  return p;
}

id<MTLComputePipelineState> Model::mmpg_pipe(uint32_t bits, uint32_t gs, bool contig_x, uint32_t ch,
                                             uint32_t epi, uint32_t nf) {
  const uint64_t key = (4ULL << 56) | (uint64_t(bits) << 32) | (uint64_t(gs) << 16) |
                       (uint64_t(contig_x) << 12) | (uint64_t(ch) << 8) | (uint64_t(nf) << 4) | epi;
  auto it = mm_pcache.find(key);
  if (it != mm_pcache.end()) return it->second;
  std::map<std::string, std::string> defs;
  defs["WBITS"] = std::to_string(bits);
  defs["GS"] = std::to_string(gs);
  defs["GROUPED"] = "1";
  defs["MMP_FAST"] = "1";
  defs["MMP_NF"] = std::to_string(nf);
  defs["MMP_CH"] = std::to_string(ch);
  if (contig_x) defs["CONTIG_X"] = "1";
  if (epi) {
    defs["EPI"] = std::to_string(epi);
    if (epi == 3u) {
      defs["SITU_BETA"] = std::to_string(situ_beta);
      defs["SITU_LBETA"] = std::to_string(situ_lbeta);
    }
  }
  id<MTLComputePipelineState> p = C.pipe(mm2_src, "mmpg", defs);
  mm_pcache[key] = p;
  return p;
}

void Model::dispatch_mm(id<MTLComputeCommandEncoder> e, const Lin& w, id<MTLBuffer> X, id<MTLBuffer> Y,
                        uint32_t M, id<MTLBuffer> sl, uint32_t nz, uint32_t xstride_u4, uint32_t ystride_f32,
                        uint32_t epi, id<MTLBuffer> E0, uint32_t R,
                        id<MTLBuffer> E1, uint32_t epi_H, uint32_t epi_HC) {
  static const bool no_mm1 = getenv("E5_NO_MM1") && atoi(getenv("E5_NO_MM1")) != 0;
  if (M == 1u && !no_mm1 && epi == 0u && !exact) {
    dispatch_mm1(e, w, X, Y, sl, 0, nz, xstride_u4, ystride_f32);
    return;
  }
  const bool grouped = (sl != nil);
  const uint32_t raw_bits = (w.bits == 2 || w.bits == 20) ? 2u : w.bits;
  const uint32_t wunit = (raw_bits == 2 || raw_bits == 6) ? 8u : 16u;
  if (M > MAXM) {
    // Prefill path: mmp (dense) or mmpg CONTIG_X (grouped per-head/per-group)
    constexpr uint32_t CH = 8u;
    constexpr uint32_t NF = 2u;
    const uint32_t gx = (w.N / 32 + NF - 1) / NF;
    MmArgs a{};
    a.N = w.N;
    a.K = w.K;
    a.M = M;
    a.ksplit = w.ksplit;
    a.wstride = grouped ? uint32_t(size_t(w.N) * w.K * raw_bits / 8 / wunit) : 0u;
    a.sstride = grouped ? uint32_t(size_t(w.N) * (w.K / w.gs)) : 0u;
    a.xstride = xstride_u4;
    a.sgs = w.sgs;
    a.ldx = grouped ? 1u : 0u;
    a.rm = 0u;
    a.R = R;
    a.H = epi_H;
    a.HC = epi_HC;
    [e setComputePipelineState:(grouped ? mmpg_pipe(w.bits, w.gs, true, CH, epi, NF) : mmp_pipe(w.bits, w.gs, epi))];
    if (mtl4.enabled && e == (id<MTLComputeCommandEncoder>)mtl4.proxy) {
      id<MTLBuffer> bufs[16] = {
          w.w, w.s, X, mmpart, Y, nil, (grouped ? sl : slots_buf), nslots_buf,
          counters, (E0 ? E0 : mmpart), (E1 ? E1 : mmpart), mmpart, roff, rcnt, rlist, wtile};
      NSUInteger offs[16] = {w.woff, w.soff, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
      mtl4.bind_baked(bufs, offs, 16u, 5u, &a, sizeof(a));
    } else {
      [e setBuffer:w.w offset:w.woff atIndex:0];
      [e setBuffer:w.s offset:w.soff atIndex:1];
      [e setBuffer:X offset:0 atIndex:2];
      [e setBuffer:mmpart offset:0 atIndex:3];
      [e setBuffer:Y offset:0 atIndex:4];
      [e setBytes:&a length:sizeof(a) atIndex:5];
      [e setBuffer:(grouped ? sl : slots_buf) offset:0 atIndex:6];
      [e setBuffer:nslots_buf offset:0 atIndex:7];
      [e setBuffer:counters offset:0 atIndex:8];
      [e setBuffer:(E0 ? E0 : mmpart) offset:0 atIndex:9];
      [e setBuffer:(E1 ? E1 : mmpart) offset:0 atIndex:10];
      [e setBuffer:mmpart offset:0 atIndex:11];
      [e setBuffer:roff offset:0 atIndex:12];
      [e setBuffer:rcnt offset:0 atIndex:13];
      [e setBuffer:rlist offset:0 atIndex:14];
      [e setBuffer:wtile offset:0 atIndex:15];
    }
    [e dispatchThreadgroups:MTLSizeMake(gx, (M + 16 * CH - 1) / (16 * CH), grouped ? nz : 1)
      threadsPerThreadgroup:MTLSizeMake(32 * CH, 1, 1)];
    return;
  }
  MmArgs a{};
  a.N = w.N;
  a.K = w.K;
  a.M = M;
  a.ksplit = w.ksplit;
  a.wstride = grouped ? uint32_t(size_t(w.N) * w.K * raw_bits / 8 / wunit) : 0u;
  a.sstride = grouped ? uint32_t(size_t(w.N) * (w.K / w.gs)) : 0u;
  a.xstride = xstride_u4;
  a.pstride = uint32_t(size_t(M) * w.N * w.ksplit);
  a.ystride = ystride_f32;
  a.sgs = w.sgs;
  a.psplit = grouped ? (M * w.N) : (16u * w.N);
  a.R = R;
  a.H = epi_H;
  a.HC = epi_HC;
  [e setComputePipelineState:mm2_pipe(w.bits, w.gs, grouped, false, epi)];
  if (mtl4.enabled && e == (id<MTLComputeCommandEncoder>)mtl4.proxy) {
    id<MTLBuffer> bufs[16] = {
        w.w, w.s, X, mmpart, Y, nil, (grouped ? sl : slots_buf), nslots_buf,
        counters, (E0 ? E0 : mmpart), (E1 ? E1 : mmpart), mmpart, mmpart,
        counters, counters, counters};
    NSUInteger offs[16] = {w.woff, w.soff, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    mtl4.bind_baked(bufs, offs, 16u, 5u, &a, sizeof(a));
  } else {
    [e setBuffer:w.w offset:w.woff atIndex:0];
    [e setBuffer:w.s offset:w.soff atIndex:1];
    [e setBuffer:X offset:0 atIndex:2];
    [e setBuffer:mmpart offset:0 atIndex:3];
    [e setBuffer:Y offset:0 atIndex:4];
    [e setBytes:&a length:sizeof(a) atIndex:5];
    [e setBuffer:(grouped ? sl : slots_buf) offset:0 atIndex:6];
    [e setBuffer:nslots_buf offset:0 atIndex:7];
    [e setBuffer:counters offset:0 atIndex:8];
    [e setBuffer:(E0 ? E0 : mmpart) offset:0 atIndex:9];
    [e setBuffer:(E1 ? E1 : mmpart) offset:0 atIndex:10];
    [e setBuffer:mmpart offset:0 atIndex:11];
    [e setBuffer:mmpart offset:0 atIndex:12];
    [e setBuffer:counters offset:0 atIndex:13];
    [e setBuffer:counters offset:0 atIndex:14];
    [e setBuffer:counters offset:0 atIndex:15];
  }
  uint32_t nft = 1u;
  while (w.sgs * nft < 4u && (w.N / 32u) % (nft * 2u) == 0) nft *= 2u;
  const size_t red_rows = (M <= 8u) ? 8u : 16u;
  [e setThreadgroupMemoryLength:(w.sgs > 1 ? size_t(w.sgs) * nft * 32 * red_rows * 4 : 16) atIndex:0];
  [e dispatchThreadgroups:MTLSizeMake(w.N / 32u / nft, w.ksplit, grouped ? nz : 1)
    threadsPerThreadgroup:MTLSizeMake(32u * w.sgs * nft, 1, 1)];
}

void Model::dispatch_mmpg_moe(id<MTLComputeCommandEncoder> e, const Lin& w, id<MTLBuffer> X, id<MTLBuffer> Y,
                              uint32_t M, uint32_t ldx, size_t ind_off,
                              uint32_t epi, id<MTLBuffer> E0, uint32_t R) {
  static const int mmpg_mode = getenv("E5_MMPG_MODE") ? atoi(getenv("E5_MMPG_MODE")) : 0;
  // mode 0: CH=1 NF=4 (16 rows x 128 cols, 4 SGs); mode 1: CH=4 NF=2 (64 rows x 64 cols, 4 SGs); mode 2: CH=2 NF=2 (32 rows x 64 cols, 2 SGs)
  const uint32_t CH = (mmpg_mode == 1) ? 4u : ((mmpg_mode == 2) ? 2u : 1u);
  const uint32_t NF = (mmpg_mode == 0) ? 4u : 2u;
  const uint32_t nsg = (mmpg_mode == 0) ? 4u : CH;
  const uint32_t raw_bits = (w.bits == 2 || w.bits == 20) ? 2u : w.bits;
  const uint32_t wunit = (raw_bits == 2 || raw_bits == 6) ? 8u : 16u;
  MmArgs a{};
  a.N = w.N;
  a.K = w.K;
  a.M = M;
  a.ksplit = w.ksplit;
  a.wstride = uint32_t(size_t(w.N) * w.K * raw_bits / 8 / wunit);
  a.sstride = uint32_t(size_t(w.N) * (w.K / w.gs));
  a.sgs = w.sgs;
  a.ldx = ldx;
  a.rm = 1u;
  a.R = R;
  [e setComputePipelineState:mmpg_pipe(w.bits, w.gs, false, CH, epi, NF)];
  if (mtl4.enabled && e == (id<MTLComputeCommandEncoder>)mtl4.proxy) {
    id<MTLBuffer> bufs[16] = {
        w.w, w.s, X, mmpart, Y, nil, moe_slots, moe_nslots,
        counters, (E0 ? E0 : mmpart), mmpart, mmpart, roff, rcnt, rlist, wtile};
    NSUInteger offs[16] = {w.woff, w.soff, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    mtl4.bind_baked(bufs, offs, 16u, 5u, &a, sizeof(a));
  } else {
    [e setBuffer:w.w offset:w.woff atIndex:0];
    [e setBuffer:w.s offset:w.soff atIndex:1];
    [e setBuffer:X offset:0 atIndex:2];
    [e setBuffer:mmpart offset:0 atIndex:3];
    [e setBuffer:Y offset:0 atIndex:4];
    [e setBytes:&a length:sizeof(a) atIndex:5];
    [e setBuffer:moe_slots offset:0 atIndex:6];
    [e setBuffer:moe_nslots offset:0 atIndex:7];
    [e setBuffer:counters offset:0 atIndex:8];
    [e setBuffer:(E0 ? E0 : mmpart) offset:0 atIndex:9];
    [e setBuffer:mmpart offset:0 atIndex:10];
    [e setBuffer:mmpart offset:0 atIndex:11];
    [e setBuffer:roff offset:0 atIndex:12];
    [e setBuffer:rcnt offset:0 atIndex:13];
    [e setBuffer:rlist offset:0 atIndex:14];
    [e setBuffer:wtile offset:0 atIndex:15];
  }
  [e dispatchThreadgroupsWithIndirectBuffer:moe_ind indirectBufferOffset:ind_off
                      threadsPerThreadgroup:MTLSizeMake(32u * nsg, 1, 1)];
}

const float* Model::step(const std::vector<uint32_t>& toks, double* gpu_ms,
                         bool need_logits, bool last_only) {
  const float* r = run_step(toks, gpu_ms, need_logits, last_only, nullptr);
  history.insert(history.end(), toks.begin(), toks.end());
  return r;
}

void Model::gather_embed(const uint32_t* ids, uint32_t M) {
  uint8_t* dst = (uint8_t*)[emb_rows contents];
  const size_t row = size_t(H) * 2;
  auto one = [&](size_t i) {
    const size_t off = size_t(ids[i]) * row;
    if (off + row > embed_host_bytes) mtl::die("token id outside the embedding table");
    memcpy(dst + i * row, embed_host + off, row);
  };
  if (M >= 64) {
    dispatch_apply(M, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) { one(i); });
  } else {
    for (uint32_t i = 0; i < M; i++) one(i);
  }
}

const float* Model::run_step(const std::vector<uint32_t>& toks, double* gpu_ms,
                             bool need_logits, bool last_only, const LaneRows* lanes) {
  mtl::last_use() = mtl::now_s();
  const uint32_t M = uint32_t(toks.size());
  const bool LN = lanes != nullptr;
  if (M == 0 || M > PREFILL_M) mtl::die("step M out of range");
  if (need_logits && !last_only && M > MAXM) mtl::die("all_logits requires M <= MAXM");
  if (LN && (M < 2 || M > MAXM || !need_logits || last_only)) mtl::die("step_lanes: 2..MAXM rows, all logits");
  if (!LN && pos + M > cap) mtl::die("context capacity exceeded");
  const uint32_t rb = (M + 15) / 16;
  memcpy([ids_buf contents], toks.data(), M * 4);
  // position of row r, and the largest row position (host-side sizing of attention / indexer grids)
  auto rowpos = [&](uint32_t r) -> uint32_t { return LN ? lanes->pos_of_row[r] : pos + r; };
  uint32_t pmax = pos + M - 1;
  if (LN) {
    pmax = 0;
    for (uint32_t r = 0; r < M; r++) pmax = std::max(pmax, lanes->pos_of_row[r]);
    memcpy([row_lane_b contents], lanes->slot_of_row.data(), M * 4);
    memcpy([row_pos_b contents], lanes->pos_of_row.data(), M * 4);
  }
  if (embed_host) gather_embed(toks.data(), M);

  static const int prof = getenv("E5_PROF") ? atoi(getenv("E5_PROF")) : 0;
  const bool use_m4 = mtl4.enabled;
  std::map<std::string, double> pt;
  std::vector<id<MTLCommandBuffer>> cbs;
  id<MTLCommandBuffer> cb = use_m4 ? nil : [C.q commandBuffer];
  double m4_t0 = use_m4 ? dankattn::host_now() : 0.0;
  id<MTLComputeCommandEncoder> e = use_m4
      ? mtl4.begin(/*auto_barrier=*/false, MTL4VisibilityOptionNone, /*record_ts=*/(gpu_ms != nullptr), /*prof=*/(prof > 0))
      : [cb computeCommandEncoder];

  static const bool no_barr = getenv("E5_NO_BARR") && atoi(getenv("E5_NO_BARR")) != 0;
  auto barr = [&]() { if (!no_barr) [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
  // lane-aware kernels: the LANES pipeline plus lane table / row lane / row position at buffers 20..22
  auto LP = [&](const char* fn) { return LN ? e5_pipe_lanes(fn) : e5_pipe(fn); };
  auto lane_bind = [&](uint32_t lid) {
    if (!LN) return;
    [e setBuffer:lane_tab[lid] offset:0 atIndex:20];
    [e setBuffer:row_lane_b offset:0 atIndex:21];
    [e setBuffer:row_pos_b offset:0 atIndex:22];
  };
  if (LN && !use_m4) {
    // Metal 3: buffers reached only through the lane tables must be made resident explicitly
    for (const Slot& sl : slots_)
      for (uint32_t i = 0; i < nL; i++)
        for (id<MTLBuffer> b : {sl.comp_cache[i], sl.swa_kv[i], sl.comp_kv[i], sl.comp_sc[i], sl.lat_q8[i], sl.idx_k8[i]})
          if (b) [e useResource:b usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
  }
  auto flush_cb = [&]() {
    if (use_m4) {
      e = mtl4.flush();
      return;
    }
    [e endEncoding];
    [cb commit];
    cbs.push_back(cb);
    cb = [C.q commandBuffer];
    e = [cb computeCommandEncoder];
  };
  auto mark = [&](const char* tag, int lvl = 1) {
    if (prof < lvl) return;
    if (use_m4) {
      mtl4.prof_mark(tag);
      return;
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    pt[tag] += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
    cb = [C.q commandBuffer];
    e = [cb computeCommandEncoder];
  };

  id<MTLBuffer> h_cur = h_buf;
  auto dispatch_mhc = [&](uint32_t m_rows, uint32_t inject, uint32_t mode,
                          const Raw& fn, const Raw& base, const Raw& scale, const Raw& nw,
                          size_t row_off = 0u) {
    // E5_EXACT: every decode / verify shape (1..MAXM rows) takes the same per-row path
    const bool small = exact ? (m_rows <= MAXM) : (m_rows <= 8u);
    const uint32_t npart = small ? 8u : 16u;
    struct { uint32_t M, H, inject, mode, sk_iters, npart; float eps, hc_eps; } ma{
      m_rows, H, inject, mode, sk_iters, npart, eps, hc_eps
    };
    if (small) {
      // 64-TG (M=1 exact 1.0 wave!) split-H x split-mix mHC (8 K-chunks x 8 mix-groups of 3 mixes, npart=8)
      id<MTLBuffer> h_in = h_cur;
      id<MTLBuffer> h_out = inject ? (h_cur == h_buf ? h_tmp : h_buf) : h_cur;
      const size_t h_in_off = row_off * HC * H * 4;
      const size_t h_out_off = (h_out == h_buf) ? (row_off * HC * H * 4) : 0u;
      [e setComputePipelineState:e5_pipe("e5_mhc_part")];
      [e setBuffer:h_in offset:h_in_off atIndex:0];
      [e setBuffer:y_f32 offset:row_off * H * 4 atIndex:1];
      [e setBuffer:post_buf offset:row_off * HC * 4 atIndex:2];
      [e setBuffer:comb_buf offset:row_off * HC * HC * 4 atIndex:3];
      [e setBuffer:fn.b offset:fn.off atIndex:4];
      [e setBuffer:hcpart offset:0 atIndex:5];
      [e setBytes:&ma length:sizeof(ma) atIndex:6];
      [e setBuffer:h_out offset:h_out_off atIndex:7];
      [e dispatchThreadgroups:MTLSizeMake(8u, (mode == 0u) ? 8u : 2u, m_rows) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      barr();
      if (inject) h_cur = h_out;
      const size_t h_fin_off = (h_cur == h_buf) ? (row_off * HC * H * 4) : 0u;
      [e setComputePipelineState:e5_pipe("e5_mhc_fin")];
      [e setBuffer:h_cur offset:h_fin_off atIndex:0];
      [e setBuffer:hcpart offset:0 atIndex:1];
      [e setBuffer:base.b offset:base.off atIndex:2];
      [e setBuffer:scale.b offset:scale.off atIndex:3];
      [e setBuffer:nw.b offset:nw.off atIndex:4];
      [e setBuffer:frag_a offset:0 atIndex:5];
      [e setBuffer:frag_a offset:0 atIndex:6];
      [e setBuffer:post_buf offset:row_off * HC * 4 atIndex:7];
      [e setBuffer:comb_buf offset:row_off * HC * HC * 4 atIndex:8];
      [e setBytes:&ma length:sizeof(ma) atIndex:9];
      [e dispatchThreadgroups:MTLSizeMake(16u, m_rows, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      barr();
    } else {
      // Fused inject + Gram + matmul2d prefill mHC (eliminates e5_mhc_pre_inject + second h read!) + e5_mhc_fin
      [e setComputePipelineState:e5_pipe("e5_mhc_pre_mma")];
      [e setBuffer:h_buf offset:row_off * HC * H * 4 atIndex:0];
      [e setBuffer:fn.b offset:fn.off atIndex:1];
      [e setBuffer:hcpart offset:0 atIndex:2];
      [e setBytes:&ma length:sizeof(ma) atIndex:3];
      [e setBuffer:y_f32 offset:row_off * H * 4 atIndex:4];
      [e setBuffer:post_buf offset:row_off * HC * 4 atIndex:5];
      [e setBuffer:comb_buf offset:row_off * HC * HC * 4 atIndex:6];
      [e dispatchThreadgroups:MTLSizeMake(16u, (m_rows + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      barr();
      [e setComputePipelineState:e5_pipe("e5_mhc_fin")];
      [e setBuffer:h_buf offset:row_off * HC * H * 4 atIndex:0];
      [e setBuffer:hcpart offset:0 atIndex:1];
      [e setBuffer:base.b offset:base.off atIndex:2];
      [e setBuffer:scale.b offset:scale.off atIndex:3];
      [e setBuffer:nw.b offset:nw.off atIndex:4];
      [e setBuffer:frag_a offset:0 atIndex:5];
      [e setBuffer:frag_a offset:0 atIndex:6];
      [e setBuffer:post_buf offset:row_off * HC * 4 atIndex:7];
      [e setBuffer:comb_buf offset:row_off * HC * HC * 4 atIndex:8];
      [e setBytes:&ma length:sizeof(ma) atIndex:9];
      [e dispatchThreadgroups:MTLSizeMake(16u, m_rows, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      barr();
    }
  };

  // 1. Embed
  {
    struct { uint32_t M, H, HC; } ea{M, H, HC};
    [e setComputePipelineState:e5_pipe("e5_embed")];
    if (embed_host) {
      [e setBuffer:iota_buf offset:0 atIndex:0];
      [e setBuffer:emb_rows offset:0 atIndex:1];
    } else {
      [e setBuffer:ids_buf offset:0 atIndex:0];
      [e setBuffer:embed.b offset:embed.off atIndex:1];
    }
    [e setBuffer:h_buf offset:0 atIndex:2];
    [e setBytes:&ea length:sizeof(ea) atIndex:3];
    [e dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barr();
  }

  for (uint32_t lid = 0; lid < nL; lid++) {
    Layer& l = L[lid];
    // Attention mHC pre (inject previous FFN output for lid > 0)
    dispatch_mhc(M, lid > 0 ? 1u : 0u, 0u, l.ahc_fn, l.ahc_base, l.ahc_scale, l.attn_norm);
    mark("mhc");

    // Attention
    if (!l.is_dsa) {
      // HCA: attn_in -> big_a [M, 2560]
      dispatch_mm(e, l.attn_in, frag_a, big_a, M, nil, 1, 0, 0);
      barr();
      mark("hca_in", 2);
      // hca_prep: writes qr_frag (frag_a), swa_kv, comp_kv, comp_sc
      {
        const uint32_t use_tmp = (M > 128u) ? 1u : 0u;
        struct { uint32_t M, p0, ring, cr, nope, rdim, comp_ring, use_tmp; float eps; } pa{
          M, pos, HCA_RING, 128u, nope, rdim, COMP_RING, use_tmp, eps
        };
        const bool m1 = (M == 1u && !exact);
        [e setComputePipelineState:(m1 ? e5_pipe("e5_hca_prep_m1") : LP("e5_hca_prep"))];
        lane_bind(lid);
        [e setBuffer:big_a offset:0 atIndex:0];
        [e setBuffer:l.q_norm.b offset:l.q_norm.off atIndex:1];
        [e setBuffer:l.kv_norm.b offset:l.kv_norm.off atIndex:2];
        [e setBuffer:l.comp_ape.b offset:l.comp_ape.off atIndex:3];
        [e setBuffer:cos_hca offset:0 atIndex:4];
        [e setBuffer:sin_hca offset:0 atIndex:5];
        [e setBuffer:frag_a offset:0 atIndex:6];
        [e setBuffer:l.hca_swa_kv offset:0 atIndex:7];
        [e setBuffer:l.hca_comp_kv offset:0 atIndex:8];
        [e setBuffer:l.hca_comp_sc offset:0 atIndex:9];
        [e setBytes:&pa length:sizeof(pa) atIndex:10];
        if (!m1) {
          [e setBuffer:comp_kv_tmp offset:0 atIndex:11];
          [e setBuffer:comp_sc_tmp offset:0 atIndex:12];
        }
        if (m1) {
          [e dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
          [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        barr();
      }
      // Compress every 128-token block completed in [p0, p0 + rows) of each slot segment
      auto compress_seg = [&](id<MTLBuffer> ckv, id<MTLBuffer> csc, id<MTLBuffer> ccache, uint32_t p0, uint32_t rows) {
        const uint32_t b_start = p0 / 128, b_end = (p0 + rows) / 128;
        if (b_end <= b_start) return;
        const uint32_t use_tmp = (rows > 128u) ? 1u : 0u;
        struct { uint32_t b0, ring, cr, nope, rdim, p0, use_tmp; float eps; } ca{
          b_start, COMP_RING, 128u, nope, rdim, p0, use_tmp, eps
        };
        [e setComputePipelineState:e5_pipe("e5_hca_compress")];
        [e setBuffer:ckv offset:0 atIndex:0];
        [e setBuffer:csc offset:0 atIndex:1];
        [e setBuffer:l.comp_norm.b offset:l.comp_norm.off atIndex:2];
        [e setBuffer:cos_hca offset:0 atIndex:3];
        [e setBuffer:sin_hca offset:0 atIndex:4];
        [e setBuffer:ccache offset:0 atIndex:5];
        [e setBytes:&ca length:sizeof(ca) atIndex:6];
        [e setBuffer:comp_kv_tmp offset:0 atIndex:7];
        [e setBuffer:comp_sc_tmp offset:0 atIndex:8];
        [e dispatchThreadgroups:MTLSizeMake(b_end - b_start, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
      };
      if (LN) {
        for (const auto& sg : lanes->segs) {
          const Slot& sl = slots_[sg.first];
          const uint32_t p0 = lanes->pos_of_row[sg.second.first];
          compress_seg(sl.comp_kv[lid], sl.comp_sc[lid], sl.comp_cache[lid], p0, sg.second.second);
        }
        if (!use_m4) barr();
      } else {
        const bool any = (pos + M) / 128 > pos / 128;
        compress_seg(l.hca_comp_kv, l.hca_comp_sc, l.hca_comp_cache, pos, M);
        if (M > 128u) {
          // chunk scratch -> compressor ring (its last COMP_RING rows), after the compressor read the ring
          if (any) barr();
          const uint32_t start = std::max(pos, pos + M > COMP_RING ? pos + M - COMP_RING : 0u);
          struct { uint32_t p0, start, ring; } sa{pos, start, COMP_RING};
          [e setComputePipelineState:e5_pipe("e5_comp_ring_store")];
          [e setBuffer:comp_kv_tmp offset:0 atIndex:0];
          [e setBuffer:comp_sc_tmp offset:0 atIndex:1];
          [e setBuffer:l.hca_comp_kv offset:0 atIndex:2];
          [e setBuffer:l.hca_comp_sc offset:0 atIndex:3];
          [e setBytes:&sa length:sizeof(sa) atIndex:4];
          [e dispatchThreads:MTLSizeMake(512, pos + M - start, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          if (!use_m4) barr();
        } else if (any && !use_m4) {
          barr();  // independent of attn_qb (frag_a -> big_a); synchronized by barr() after attn_qb
        }
      }
      mark("hca_prep", 2);
      // attn_qb: frag_a [M, 1024] -> big_a [M, 40960] = q(32768) | gate(8192)
      dispatch_mm(e, l.attn_qb, frag_a, big_a, M, nil, 1, 0, 0);
      barr();
      mark("hca_qb", 2);
      // q_norm + RoPE -> big_b [M, 64, 512] (fused into e5_hca_attn_m1 when M == 1!)
      static const bool old_attn_hca = dankattn::env_b("E5_OLD_HCA", dankattn::env_b("E5_OLD_ATTN", false));
      const bool hca_m1 = (M == 1u && !exact);
      if (old_attn_hca || !hca_m1) {
        struct { uint32_t M, p0, nh, hd, nope, rdim, stride; float eps; } qa{M, pos, nh, hd, nope, rdim, 40960u, eps};
        [e setComputePipelineState:LP("e5_hca_qnorm_rope")];
        lane_bind(lid);
        [e setBuffer:big_a offset:0 atIndex:0];
        [e setBuffer:cos_hca offset:0 atIndex:1];
        [e setBuffer:sin_hca offset:0 atIndex:2];
        [e setBuffer:big_b offset:0 atIndex:3];
        [e setBytes:&qa length:sizeof(qa) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(nh, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        barr();
      }
      // HCA attention -> mmpart [M, 32768] f32
      mark("hca_qnorm", 1);
      {
        const uint32_t approx_ntot = (pmax + 1u) / 128u + std::min(pmax + 1u, win);
        if (!old_attn_hca && hca_m1) {
          // Dedicated 1-pass M=1 HCA attention with FUSED Q-RMSNorm + RoPE (reads big_a directly!)
          struct { uint32_t M, p0, nh, hd, cr, win, ring, nope, rdim; float scale, eps; } aa{
            1u, pos, nh, hd, 128u, win, HCA_RING, nope, rdim, 1.0f / std::sqrt(float(hd)), eps
          };
          [e setComputePipelineState:e5_pipe("e5_hca_attn_m1")];
          [e setBuffer:big_a offset:0 atIndex:0];
          [e setBuffer:l.hca_comp_cache offset:0 atIndex:1];
          [e setBuffer:l.hca_swa_kv offset:0 atIndex:2];
          [e setBuffer:l.sink.b offset:l.sink.off atIndex:3];
          [e setBuffer:mmpart offset:0 atIndex:4];
          [e setBytes:&aa length:sizeof(aa) atIndex:5];
          [e setBuffer:cos_hca offset:0 atIndex:6];
          [e setBuffer:sin_hca offset:0 atIndex:7];
          [e dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          barr();
        } else if (!old_attn_hca && ((exact && M <= MAXM) || (M <= 8u && approx_ntot >= 64u))) {
          const uint32_t S = exact ? EXACT_S : std::min(std::max(2u, 16u / M), std::max(2u, (approx_ntot + 31u) / 32u));
          struct { uint32_t M, p0, nh, hd, cr, win, ring, S; float scale; } aa{
            M, pos, nh, hd, 128u, win, HCA_RING, S, 1.0f / std::sqrt(float(hd))
          };
          [e setComputePipelineState:LP("e5_hca_attn_mma_split")];
          lane_bind(lid);
          [e setBuffer:big_b offset:0 atIndex:0];
          [e setBuffer:l.hca_comp_cache offset:0 atIndex:1];
          [e setBuffer:l.hca_swa_kv offset:0 atIndex:2];
          [e setBuffer:l.sink.b offset:l.sink.off atIndex:3];
          [e setBuffer:frag_b offset:0 atIndex:4];
          [e setBytes:&aa length:sizeof(aa) atIndex:5];
          [e dispatchThreadgroups:MTLSizeMake(nh / 16u, M, S) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          barr();
          [e setComputePipelineState:e5_pipe("e5_hca_attn_merge")];
          [e setBuffer:frag_b offset:0 atIndex:0];
          [e setBuffer:mmpart offset:0 atIndex:1];
          [e setBytes:&aa length:sizeof(aa) atIndex:2];
          [e dispatchThreadgroups:MTLSizeMake(nh, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          barr();
        } else {
          struct { uint32_t M, p0, nh, hd, cr, win, ring; float scale; } aa{M, pos, nh, hd, 128u, win, HCA_RING, 1.0f / std::sqrt(float(hd))};
          [e setComputePipelineState:(old_attn_hca ? e5_pipe("e5_hca_attn") : LP("e5_hca_attn_mma"))];
          lane_bind(lid);
          [e setBuffer:big_b offset:0 atIndex:0];
          [e setBuffer:l.hca_comp_cache offset:0 atIndex:1];
          [e setBuffer:l.hca_swa_kv offset:0 atIndex:2];
          [e setBuffer:l.sink.b offset:l.sink.off atIndex:3];
          [e setBuffer:mmpart offset:0 atIndex:4];
          [e setBytes:&aa length:sizeof(aa) atIndex:5];
          [e dispatchThreadgroups:MTLSizeMake(old_attn_hca ? nh : (nh / 16u), M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          barr();
        }
      }
      mark("hca_attn");
      // VHA + inverse RoPE -> frag_b [8 groups, M, 4096] (matmul2d accelerated)
      const uint32_t g_stride_bf16 = rb * 128u * 512u;
      {
        struct { uint32_t M, p0, nh, hd, nope, rdim, n_groups, g_stride_bf16; } va{
          M, pos, nh, hd, nope, rdim, o_groups, g_stride_bf16
        };
        if (M == 1u && !exact) {
          [e setComputePipelineState:e5_pipe("e5_hca_vha_invrope_m1")];
          [e setBuffer:mmpart offset:0 atIndex:0];
          [e setBuffer:l.vha_m.b offset:l.vha_m.off atIndex:1];
          [e setBuffer:cos_hca offset:0 atIndex:2];
          [e setBuffer:sin_hca offset:0 atIndex:3];
          [e setBuffer:frag_b offset:0 atIndex:4];
          [e setBytes:&va length:sizeof(va) atIndex:5];
          [e dispatchThreadgroups:MTLSizeMake(4u, 16u, 1u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
          [e setComputePipelineState:LP("e5_hca_vha_invrope_mma")];
          lane_bind(lid);
          [e setBuffer:mmpart offset:0 atIndex:0];
          [e setBuffer:l.vha_m.b offset:l.vha_m.off atIndex:1];
          [e setBuffer:cos_hca offset:0 atIndex:2];
          [e setBuffer:sin_hca offset:0 atIndex:3];
          [e setBuffer:frag_b offset:0 atIndex:4];
          [e setBytes:&va length:sizeof(va) atIndex:5];
          [e dispatchThreadgroups:MTLSizeMake(4u, 4u, M) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        barr();
      }
      mark("hca_vha", 2);
      // Grouped wo_a + gate*sigm + frag_a pack (fused in mm1 for M==1, fused EPI=5 in mmpg for M>MAXM)
      static const bool no_mm1_hca = getenv("E5_NO_MM1") && atoi(getenv("E5_NO_MM1")) != 0;
      if (M == 1u && !no_mm1_hca && !exact) {
        dispatch_mm1(e, l.wo_a, frag_b, frag_a, slots_buf, 0, o_groups, g_stride_bf16 / 8, 1024u,
                     1u, big_a, 32768u * 4u);
        barr();
      } else {
        // Fused wo_a + gate*sigm + frag_a pack (EPI=5 in mm2 for M<=16 and mmpg for M>16!)
        dispatch_mm(e, l.wo_a, frag_b, big_b, M, slots_buf, o_groups, g_stride_bf16 / 8, M * 1024,
                    5u, frag_a, 8192u, big_a, 40960u, 32768u);
        barr();
      }
      mark("hca_wo_a", 2);
      // wo_b: frag_a [M, 8192] -> y_f32 [M, 4096]
      dispatch_mm(e, l.wo_b, frag_a, y_f32, M, nil, 1, 0, 0);
      barr();
      mark("hca_wo_b", 1);
    } else {
      // DSA: attn_in -> big_a [M, 1792]
      dispatch_mm(e, l.attn_in, frag_a, big_a, M, nil, 1, 0, 0);
      barr();
      // dsa_prep: writes qc_frag (frag_a), dsa_lat_q8, dsa_idx_k8, idx_w
      {
        struct { uint32_t M, p0, cap; float eps; } pa{M, pos, cap, eps};
        [e setComputePipelineState:LP("e5_dsa_prep")];
        lane_bind(lid);
        [e setBuffer:big_a offset:0 atIndex:0];
        [e setBuffer:l.qa_norm.b offset:l.qa_norm.off atIndex:1];
        [e setBuffer:l.kva_norm.b offset:l.kva_norm.off atIndex:2];
        [e setBuffer:l.idx_kn_w.b offset:l.idx_kn_w.off atIndex:3];
        [e setBuffer:l.idx_kn_b.b offset:l.idx_kn_b.off atIndex:4];
        [e setBuffer:cos_mla offset:0 atIndex:5];
        [e setBuffer:sin_mla offset:0 atIndex:6];
        [e setBuffer:frag_a offset:0 atIndex:7];
        [e setBuffer:l.dsa_lat_q8 offset:0 atIndex:8];
        [e setBuffer:l.dsa_idx_k8 offset:0 atIndex:9];
        [e setBuffer:idx_w offset:0 atIndex:10];
        [e setBytes:&pa length:sizeof(pa) atIndex:11];
        [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        barr();
      }
      // attn_qb: frag_a [M, 1024] -> big_a [M, 40960] = q(16384) | gate(16384) | iq(8192)
      dispatch_mm(e, l.attn_qb, frag_a, big_a, M, nil, 1, 0, 0);
      barr();
      // dsa_q_prep: q_nope -> frag_b [64, M, 192], q_rope -> q_rope, iq_h -> iq_h
      const uint32_t kb_gstride_bf16 = rb * (192u / 32u) * 512u;
      {
        struct { uint32_t M, p0, kb_gstride_bf16; } qa{M, pos, kb_gstride_bf16};
        [e setComputePipelineState:LP("e5_dsa_q_prep")];
        lane_bind(lid);
        [e setBuffer:big_a offset:0 atIndex:0];
        [e setBuffer:cos_mla offset:0 atIndex:1];
        [e setBuffer:sin_mla offset:0 atIndex:2];
        [e setBuffer:frag_b offset:0 atIndex:3];
        [e setBuffer:q_rope offset:0 atIndex:4];
        [e setBuffer:iq_h offset:0 atIndex:5];
        [e setBytes:&qa length:sizeof(qa) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(64, M, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
        barr();
      }
      // Indexer score + top-k, in row sub-batches that fit idx_sc
      mark("dsa_pre_mm");
      {
        static const bool old_attn = dankattn::env_b("E5_OLD_DSA", dankattn::env_b("E5_OLD_ATTN", false));
        // Rows per indexer sub-batch: idx_sc holds IDX_SUB x cap scores, but a row needs only pmax + 1 - win of
        // them, so at 100k context ~2.5x more rows fit (16 rows meant 16 top-k threadgroups on an 80-core GPU).
        // The kernels take the score row stride in the `cap` field; per-row arithmetic is unchanged.
        const uint32_t n_max = (pmax + 1u > win) ? (pmax + 1u - win) : 1u;
        const uint32_t sstride = (n_max + 31u) & ~31u;
        static const bool fixed_sub = dankattn::env_b("E5_IDX_SUB_FIXED", false);  // A/B: the old 16-row batches
        const uint32_t sc_cap = slots_[0].cap;  // idx_sc was sized from slot 0, the largest slot
        const uint32_t sub = fixed_sub ? IDX_SUB
            : std::max(IDX_SUB, std::min<uint32_t>(M, uint32_t((size_t(IDX_SUB) * sc_cap) / sstride)));
        for (uint32_t r0 = 0; r0 < M; r0 += sub) {
          const uint32_t rM = std::min(sub, M - r0);
          struct { uint32_t M, p0, win, topk, cap, row0; } ia{rM, pos, win, idx_topk, fixed_sub ? sc_cap : sstride, r0};
          uint32_t prow = 0;
          for (uint32_t r = r0; r < r0 + rM; r++) prow = std::max(prow, rowpos(r));
          uint32_t max_n_idx = (prow + 1u > win) ? (prow + 1u - win) : 0u;
          if (max_n_idx > idx_topk) {
            if (old_attn && !LN) {
              [e setComputePipelineState:e5_pipe("e5_dsa_idx_score")];
              [e setBuffer:iq_h offset:size_t(r0) * 64 * 128 * 4 atIndex:0];
              [e setBuffer:idx_w offset:size_t(r0) * 64 * 4 atIndex:1];
              [e setBuffer:l.dsa_idx_k8 offset:0 atIndex:2];
              [e setBuffer:idx_sc offset:0 atIndex:3];
              [e setBytes:&ia length:sizeof(ia) atIndex:4];
              [e dispatchThreads:MTLSizeMake(max_n_idx, rM, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
              [e setComputePipelineState:LP("e5_dsa_idx_score_mma")];
              lane_bind(lid);
              [e setBuffer:iq_h offset:0 atIndex:0];
              [e setBuffer:idx_w offset:0 atIndex:1];
              [e setBuffer:l.dsa_idx_k8 offset:0 atIndex:2];
              [e setBuffer:idx_sc offset:0 atIndex:3];
              [e setBytes:&ia length:sizeof(ia) atIndex:4];
              [e dispatchThreadgroups:MTLSizeMake((max_n_idx + 31u) / 32u, rM, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            barr();
          }
          [e setComputePipelineState:LP("e5_dsa_idx_topk")];
          lane_bind(lid);
          [e setBuffer:idx_sc offset:0 atIndex:0];
          [e setBuffer:idx_sel offset:0 atIndex:1];
          [e setBuffer:idx_len offset:0 atIndex:2];
          [e setBytes:&ia length:sizeof(ia) atIndex:3];
          [e dispatchThreadgroups:MTLSizeMake(rM, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          barr();
        }
      }
      mark("dsa_idx");
      // Grouped kb: frag_b [64, M, 192] -> big_b [64, M, 512]
      dispatch_mm(e, l.kb, frag_b, big_b, M, slots_buf, 64, kb_gstride_bf16 / 8, M * 512);
      barr();
      mark("dsa_kb");
      // DSA attention -> frag_b [64, M, 512] bf16 frags for vb
      const uint32_t vb_gstride_bf16 = rb * (512u / 32u) * 512u;
      {
        static const bool old_attn = dankattn::env_b("E5_OLD_DSA", dankattn::env_b("E5_OLD_ATTN", false));
        if (!old_attn && ((exact && M <= MAXM) || (M <= 8u && (pmax + 1u) >= 512))) {
          const uint32_t S = exact ? EXACT_S : ((M == 1u) ? 16u : ((M <= 4u) ? 8u : 4u));
          struct { uint32_t M, topk_win, qabs_gstride, vb_gstride_bf16, S; float scale; } da{
            M, idx_topk + win, M * 512u, vb_gstride_bf16, S, 1.0f / std::sqrt(256.0f)
          };
          [e setComputePipelineState:LP("e5_dsa_attn_mma_split")];
          lane_bind(lid);
          [e setBuffer:big_b offset:0 atIndex:0];
          [e setBuffer:q_rope offset:0 atIndex:1];
          [e setBuffer:l.dsa_lat_q8 offset:0 atIndex:2];
          [e setBuffer:idx_sel offset:0 atIndex:3];
          [e setBuffer:idx_len offset:0 atIndex:4];
          [e setBuffer:l.sink.b offset:l.sink.off atIndex:5];
          [e setBuffer:mmpart offset:0 atIndex:6];
          [e setBytes:&da length:sizeof(da) atIndex:7];
          [e dispatchThreadgroups:MTLSizeMake(4u, M, S) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          barr();
          [e setComputePipelineState:e5_pipe("e5_dsa_attn_merge")];
          [e setBuffer:mmpart offset:0 atIndex:0];
          [e setBuffer:frag_b offset:0 atIndex:1];
          [e setBytes:&da length:sizeof(da) atIndex:2];
          [e dispatchThreadgroups:MTLSizeMake(64u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          barr();
        } else {
          struct { uint32_t M, topk_win, qabs_gstride, vb_gstride_bf16; float scale; } da{
            M, idx_topk + win, M * 512u, vb_gstride_bf16, 1.0f / std::sqrt(256.0f)
          };
          [e setComputePipelineState:((old_attn && !LN) ? e5_pipe("e5_dsa_attn") : LP("e5_dsa_attn_mma"))];
          lane_bind(lid);
          [e setBuffer:big_b offset:0 atIndex:0];
          [e setBuffer:q_rope offset:0 atIndex:1];
          [e setBuffer:l.dsa_lat_q8 offset:0 atIndex:2];
          [e setBuffer:idx_sel offset:0 atIndex:3];
          [e setBuffer:idx_len offset:0 atIndex:4];
          [e setBuffer:l.sink.b offset:l.sink.off atIndex:5];
          [e setBuffer:frag_b offset:0 atIndex:6];
          [e setBytes:&da length:sizeof(da) atIndex:7];
          [e dispatchThreadgroups:MTLSizeMake(old_attn ? 64u : 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          barr();
        }
      }
      mark("dsa_attn");
      // Grouped vb: frag_b [64, M, 512] -> big_c [64, M, 256]
      dispatch_mm(e, l.vb, frag_b, big_c, M, slots_buf, 64, vb_gstride_bf16 / 8, M * 256);
      barr();
      // VHA + gate -> frag_a [M, 16384] (matmul2d accelerated)
      {
        struct { uint32_t M, o_gstride; } va{M, M * 256u};
        [e setComputePipelineState:e5_pipe("e5_dsa_vha_gate_mma")];
        [e setBuffer:big_c offset:0 atIndex:0];
        [e setBuffer:l.vha_m.b offset:l.vha_m.off atIndex:1];
        [e setBuffer:big_a offset:0 atIndex:2];
        [e setBuffer:frag_a offset:0 atIndex:3];
        [e setBytes:&va length:sizeof(va) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(4u, 2u, M) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barr();
      }
      // attn_o: frag_a [M, 16384] -> y_f32 [M, 4096]
      dispatch_mm(e, l.attn_o, frag_a, y_f32, M, nil, 1, 0, 0);
      barr();
      mark("dsa_post_mm");
    }

    // FFN mHC pre (inject attention output y_f32)
    dispatch_mhc(M, 1u, 0u, l.mhc_fn, l.mhc_base, l.mhc_scale, l.ffn_norm);
    mark("mhc");

    // FFN / MoE
    if (!l.is_moe) {
      // Dense L0: mlp_gu + fused SiTU-GLU EPI=3 in prefill (M > MAXM), writes to frag_b so X=frag_a isn't clobbered
      if (M > MAXM) {
        dispatch_mm(e, l.mlp_gu, frag_a, big_a, M, nil, 1, 0, 0, 3u, frag_b, I);
        barr();
        dispatch_mm(e, l.mlp_dn, frag_b, y_f32, M, nil, 1, 0, 0);
        barr();
      } else {
        dispatch_mm(e, l.mlp_gu, frag_a, big_a, M, nil, 1, 0, 0);
        barr();
        struct { uint32_t M, I, src_stride, src_off, dst_K, dst_off; float beta, lbeta; } sa{
          M, I, 2 * I, 0u, I, 0u, situ_beta, situ_lbeta
        };
        [e setComputePipelineState:e5_pipe("e5_situ_pack")];
        [e setBuffer:big_a offset:0 atIndex:0];
        [e setBuffer:frag_a offset:0 atIndex:1];
        [e setBytes:&sa length:sizeof(sa) atIndex:2];
        [e dispatchThreads:MTLSizeMake(I, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barr();
        dispatch_mm(e, l.mlp_dn, frag_a, y_f32, M, nil, 1, 0, 0);
        barr();
      }
    } else {
      // MoE: moe_in -> big_a [M, 7168]
      dispatch_mm(e, l.moe_in, frag_a, big_a, M, nil, 1, 0, 0);
      barr();
      mark("moe_in_mm", 2);
      // Router top-10 (fused with fc1 -> frag_a pack for M == 1)
      {
        struct { uint32_t M, E, topk; } ra{M, E, topk};
        if (M == 1 && !exact) {
          [e setComputePipelineState:e5_pipe("e5_route_topk_pack_m1")];
          [e setBuffer:big_a offset:0 atIndex:0];
          [e setBuffer:l.moe_bias.b offset:l.moe_bias.off atIndex:1];
          [e setBuffer:l.moe_rscale.b offset:l.moe_rscale.off atIndex:2];
          [e setBuffer:top_ids offset:0 atIndex:3];
          [e setBuffer:top_w offset:0 atIndex:4];
          [e setBuffer:frag_a offset:0 atIndex:5];
          [e setBytes:&ra length:sizeof(ra) atIndex:6];
          [e dispatchThreadgroups:MTLSizeMake(9, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
          barr();
        } else {
          [e setComputePipelineState:e5_pipe("e5_route_topk")];
          [e setBuffer:big_a offset:0 atIndex:0];
          [e setBuffer:l.moe_bias.b offset:l.moe_bias.off atIndex:1];
          [e setBuffer:l.moe_rscale.b offset:l.moe_rscale.off atIndex:2];
          [e setBuffer:top_ids offset:0 atIndex:3];
          [e setBuffer:top_w offset:0 atIndex:4];
          [e setBytes:&ra length:sizeof(ra) atIndex:5];
          [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          barr();
        }
      }
      mark("moe_route", 2);
      if (M == 1 && !exact) {
        mark("moe_in");
        // Fast single-token decode path (mm1 SIMD matvec grouped, nz=10; frag_a already packed)
        static const bool no_mm1 = getenv("E5_NO_MM1") && atoi(getenv("E5_NO_MM1")) != 0;
        if (!no_mm1 && !hadamard) {
          // Fused moe_gu + SiTU-GLU + frag_b pack (eliminates big_c round-trip & e5_situ_pack_m1)
          dispatch_mm1(e, l.moe_gu, frag_a, frag_b, top_ids, 0, topk, 0u, 32768u, 2u);
          barr();
        } else if (!no_mm1) {
          dispatch_mm1(e, l.moe_gu, frag_a, big_c, top_ids, 0, topk, 0u, 4096u);
          barr();
        } else {
          const uint32_t raw_bits = (l.moe_gu.bits == 2 || l.moe_gu.bits == 20) ? 2u : l.moe_gu.bits;
          const uint32_t wunit = (raw_bits == 2 || raw_bits == 6) ? 8u : 16u;
          MmArgs a{};
          a.N = l.moe_gu.N; a.K = l.moe_gu.K; a.M = 1; a.ksplit = l.moe_gu.ksplit;
          a.wstride = uint32_t(size_t(l.moe_gu.N) * l.moe_gu.K * raw_bits / 8 / wunit);
          a.sstride = uint32_t(size_t(l.moe_gu.N) * (l.moe_gu.K / l.moe_gu.gs));
          a.xstride = 0; a.pstride = l.moe_gu.N * l.moe_gu.ksplit; a.ystride = 4096u; a.sgs = l.moe_gu.sgs;
          a.psplit = l.moe_gu.N;
          [e setComputePipelineState:mm2_pipe(l.moe_gu.bits, l.moe_gu.gs, true, false)];
          [e setBuffer:l.moe_gu.w offset:l.moe_gu.woff atIndex:0];
          [e setBuffer:l.moe_gu.s offset:l.moe_gu.soff atIndex:1];
          [e setBuffer:frag_a offset:0 atIndex:2];
          [e setBuffer:mmpart offset:0 atIndex:3];
          [e setBuffer:big_c offset:0 atIndex:4];
          [e setBytes:&a length:sizeof(a) atIndex:5];
          [e setBuffer:top_ids offset:0 atIndex:6];
          [e setBuffer:nslots_buf offset:0 atIndex:7];
          [e setBuffer:counters offset:0 atIndex:8];
          [e setBuffer:mmpart offset:0 atIndex:9];
          [e setBuffer:mmpart offset:0 atIndex:10];
          [e setBuffer:mmpart offset:0 atIndex:11];
          [e setBuffer:mmpart offset:0 atIndex:12];
          [e setBuffer:counters offset:0 atIndex:13];
          [e setBuffer:counters offset:0 atIndex:14];
          [e setBuffer:counters offset:0 atIndex:15];
          uint32_t nft = 1u;
          while (l.moe_gu.sgs * nft < 4u && (l.moe_gu.N / 32u) % (nft * 2u) == 0) nft *= 2u;
          [e setThreadgroupMemoryLength:(l.moe_gu.sgs > 1 ? size_t(l.moe_gu.sgs) * nft * 32 * 16 * 4 : 16) atIndex:0];
          [e dispatchThreadgroups:MTLSizeMake(l.moe_gu.N / 32u / nft, l.moe_gu.ksplit, topk)
            threadsPerThreadgroup:MTLSizeMake(32u * l.moe_gu.sgs * nft, 1, 1)];
          barr();
        }
        if (hadamard) {
          for (uint32_t k = 0; k < topk; k++) {
            struct { uint32_t M, I, src_stride, src_off, dst_K, dst_off; float beta, lbeta; } sa{
              1u, 2048u, 4096u, k * 4096u, 2048u, 0u, situ_beta, situ_lbeta
            };
            [e setComputePipelineState:e5_pipe("e5_situ_had_pack")];
            [e setBuffer:big_c offset:0 atIndex:0];
            [e setBuffer:frag_b offset:size_t(k) * 32768 * 2 atIndex:1];
            [e setBytes:&sa length:sizeof(sa) atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
          barr();
        } else if (no_mm1) {
          struct { uint32_t I, topk, slab_bf16; float beta, lbeta; } sa{
            2048u, topk, 32768u, situ_beta, situ_lbeta
          };
          [e setComputePipelineState:e5_pipe("e5_situ_pack_m1")];
          [e setBuffer:big_c offset:0 atIndex:0];
          [e setBuffer:frag_b offset:0 atIndex:1];
          [e setBytes:&sa length:sizeof(sa) atIndex:2];
          [e dispatchThreads:MTLSizeMake(2048, topk, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          barr();
        }
        mark("moe_gu");
        if (!no_mm1) {
          dispatch_mm1(e, l.moe_dn, frag_b, big_b, top_ids, 0, topk, 32768u / 8u, 2048u);
          barr();
        } else {
          const uint32_t raw_bits = (l.moe_dn.bits == 2 || l.moe_dn.bits == 20) ? 2u : l.moe_dn.bits;
          const uint32_t wunit = (raw_bits == 2 || raw_bits == 6) ? 8u : 16u;
          MmArgs a{};
          a.N = l.moe_dn.N; a.K = l.moe_dn.K; a.M = 1; a.ksplit = l.moe_dn.ksplit;
          a.wstride = uint32_t(size_t(l.moe_dn.N) * l.moe_dn.K * raw_bits / 8 / wunit);
          a.sstride = uint32_t(size_t(l.moe_dn.N) * (l.moe_dn.K / l.moe_dn.gs));
          a.xstride = 32768u / 8u;
          a.pstride = l.moe_dn.N * l.moe_dn.ksplit; a.ystride = 2048u; a.sgs = l.moe_dn.sgs;
          a.psplit = l.moe_dn.N;
          [e setComputePipelineState:mm2_pipe(l.moe_dn.bits, l.moe_dn.gs, true, false)];
          [e setBuffer:l.moe_dn.w offset:l.moe_dn.woff atIndex:0];
          [e setBuffer:l.moe_dn.s offset:l.moe_dn.soff atIndex:1];
          [e setBuffer:frag_b offset:0 atIndex:2];
          [e setBuffer:mmpart offset:0 atIndex:3];
          [e setBuffer:big_b offset:0 atIndex:4];
          [e setBytes:&a length:sizeof(a) atIndex:5];
          [e setBuffer:top_ids offset:0 atIndex:6];
          [e setBuffer:nslots_buf offset:0 atIndex:7];
          [e setBuffer:counters offset:0 atIndex:8];
          [e setBuffer:mmpart offset:0 atIndex:9];
          [e setBuffer:mmpart offset:0 atIndex:10];
          [e setBuffer:mmpart offset:0 atIndex:11];
          [e setBuffer:mmpart offset:0 atIndex:12];
          [e setBuffer:counters offset:0 atIndex:13];
          [e setBuffer:counters offset:0 atIndex:14];
          [e setBuffer:counters offset:0 atIndex:15];
          uint32_t nft = 1u;
          while (l.moe_dn.sgs * nft < 4u && (l.moe_dn.N / 32u) % (nft * 2u) == 0) nft *= 2u;
          [e setThreadgroupMemoryLength:(l.moe_dn.sgs > 1 ? size_t(l.moe_dn.sgs) * nft * 32 * 16 * 4 : 16) atIndex:0];
          [e dispatchThreadgroups:MTLSizeMake(l.moe_dn.N / 32u / nft, l.moe_dn.ksplit, topk)
            threadsPerThreadgroup:MTLSizeMake(32u * l.moe_dn.sgs * nft, 1, 1)];
          barr();
        }
        mark("moe_dn_m1", 2);
        {
          struct { uint32_t M, topk, hadamard; float eps, beta, lbeta; } ca{1u, topk, hadamard ? 1u : 0u, eps, situ_beta, situ_lbeta};
          [e setComputePipelineState:e5_pipe("e5_moe_combine_pack_m1")];
          [e setBuffer:big_b offset:0 atIndex:0];
          [e setBuffer:top_w offset:0 atIndex:1];
          [e setBuffer:l.moe_lnorm.b offset:l.moe_lnorm.off atIndex:2];
          [e setBuffer:big_a offset:0 atIndex:3];
          [e setBuffer:frag_a offset:0 atIndex:4];
          [e setBytes:&ca length:sizeof(ca) atIndex:5];
          [e dispatchThreadgroups:MTLSizeMake(17, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
          barr();
        }
      } else {
        // Batched MoE path (prefill & speculative verify): plan_lists + mmpg (CH=1 NF=4 + fused EPI=3!)
        {
          struct { uint32_t M, K, src_stride, src_off; } pa{M, 2048u, 7168u, 1024u};
          [e setComputePipelineState:e5_pipe("e5_pack_f32")];
          [e setBuffer:big_a offset:0 atIndex:0];
          [e setBuffer:frag_a offset:0 atIndex:1];
          [e setBytes:&pa length:sizeof(pa) atIndex:2];
          [e dispatchThreads:MTLSizeMake(2048, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          if (!use_m4) barr();  // independent of e5_plan_lists (reads top_ids); synchronized by barr() after plan_lists
        }
        {
          static const int mmpg_mode = getenv("E5_MMPG_MODE") ? atoi(getenv("E5_MMPG_MODE")) : 0;
          const uint32_t tile_r = (mmpg_mode == 1) ? 64u : ((mmpg_mode == 2) ? 32u : 16u);
          const uint32_t nf = (mmpg_mode == 0) ? 4u : 2u;
          struct { uint32_t M, E, topk, tile_rows, gx_gu, gx_dn; } la{
            M, E, topk, tile_r, (l.moe_gu.N / 32u + nf - 1u) / nf, (l.moe_dn.N / 32u + nf - 1u) / nf
          };
          [e setComputePipelineState:e5_pipe("e5_plan_lists")];
          [e setBuffer:top_ids offset:0 atIndex:0];
          [e setBuffer:moe_slots offset:0 atIndex:1];
          [e setBuffer:moe_nslots offset:0 atIndex:2];
          [e setBuffer:roff offset:0 atIndex:3];
          [e setBuffer:rcnt offset:0 atIndex:4];
          [e setBuffer:rlist offset:0 atIndex:5];
          [e setBuffer:cidx offset:0 atIndex:6];
          [e setBytes:&la length:sizeof(la) atIndex:7];
          [e setBuffer:wtile offset:0 atIndex:8];
          [e setBuffer:moe_ind offset:0 atIndex:9];
          [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
          barr();
        }
        mark("moe_plan", 2);
        if (!hadamard) {
          // Fused moe_gu + SiTU-GLU EPI=3 straight from registers into frag_b!
          dispatch_mmpg_moe(e, l.moe_gu, frag_a, big_c, M, 0u, 0u, 3u, frag_b, 2048u);
          barr();
        } else {
          dispatch_mmpg_moe(e, l.moe_gu, frag_a, big_c, M, 0u, 0u);
          barr();
          struct { uint32_t M, I, src_stride, src_off, dst_K, dst_off; float beta, lbeta; } sa{
            M * topk, 2048u, 4096u, 0u, 2048u, 0u, situ_beta, situ_lbeta
          };
          [e setComputePipelineState:e5_pipe("e5_situ_had_pack")];
          [e setBuffer:big_c offset:0 atIndex:0];
          [e setBuffer:frag_b offset:0 atIndex:1];
          [e setBytes:&sa length:sizeof(sa) atIndex:2];
          [e dispatchThreadgroups:MTLSizeMake(M * topk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          barr();
        }
        mark("moe_gu_p", 2);
        dispatch_mmpg_moe(e, l.moe_dn, frag_b, big_b, M, 2u, 12u);
        barr();
        mark("moe_dn_p", 2);
        {
          struct { uint32_t M, topk, hadamard; float eps, beta, lbeta; } ca{M, topk, hadamard ? 1u : 0u, eps, situ_beta, situ_lbeta};
          [e setComputePipelineState:e5_pipe("e5_moe_combine_c_pack")];
          [e setBuffer:big_b offset:0 atIndex:0];
          [e setBuffer:cidx offset:0 atIndex:1];
          [e setBuffer:top_w offset:0 atIndex:2];
          [e setBuffer:l.moe_lnorm.b offset:l.moe_lnorm.off atIndex:3];
          [e setBuffer:big_a offset:0 atIndex:4];
          [e setBuffer:frag_a offset:0 atIndex:5];
          [e setBytes:&ca length:sizeof(ca) atIndex:6];
          [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
          barr();
        }
      }
      // moe_out: frag_a [M, 4096] -> y_f32 [M, 4096]
      mark("moe_comb", 1);
      dispatch_mm(e, l.moe_out, frag_a, y_f32, M, nil, 1, 0, 0);
      barr();
      mark("moe_out");
    }
    if (!prof && ((M > MAXM && (lid == 4 || lid == 14 || lid == 24 || lid == 34)) || (M <= MAXM && lid == 21))) flush_cb();
  }

  if (need_logits) {
    const uint32_t lm_M = last_only ? 1u : M;
    const size_t row_off = last_only ? size_t(M - 1) : 0u;
    // Final mHC head contraction (inject last layer's FFN output) + model.norm -> frag_a [lm_M, H]
    dispatch_mhc(lm_M, 1u, 1u, hch_fn, hch_base, hch_scale, norm, row_off);

    // lm_head -> logits_buf [lm_M, vocab]
    dispatch_mm(e, lm_head, frag_a, logits_buf, lm_M, nil, 1, 0, 0);
    barr();

    // MultiMax
    {
      struct { uint32_t M, V; } ma{lm_M, vocab};
      [e setComputePipelineState:e5_pipe("e5_multimax")];
      [e setBuffer:logits_buf offset:0 atIndex:0];
      [e setBuffer:mm_r.b offset:mm_r.off atIndex:1];
      [e setBuffer:mm_t.b offset:mm_t.off atIndex:2];
      [e setBytes:&ma length:sizeof(ma) atIndex:3];
      [e dispatchThreads:MTLSizeMake(vocab, lm_M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  }

  if (use_m4) {
    if (prof) mtl4.prof_mark("tail");
    double m4_gpu_ms = -1.0;
    mtl4.commit_and_wait(&m4_gpu_ms);
    if (prof) {
      mtl4.resolve_prof_marks(pt);
      double tot = 0;
      for (auto& kv : pt) tot += kv.second;
      if (gpu_ms) *gpu_ms = (m4_gpu_ms >= 0.0) ? m4_gpu_ms : tot;
      static int printed = 0;
      static const uint32_t prof_from = uint32_t(dankattn::env_i("E5_PROF_FROM", 0));  // profile steps starting at this position
      if (pos >= prof_from && (printed < 4 || (M == 1 && printed < 6))) {
        printed++;
        fprintf(stderr, "[PROF M=%u pos=%u tot=%.2fms]", M, pos, tot);
        for (auto& kv : pt) fprintf(stderr, " %s=%.1f", kv.first.c_str(), kv.second);
        fprintf(stderr, "\n");
      }
    } else if (gpu_ms) {
      *gpu_ms = (m4_gpu_ms >= 0.0) ? m4_gpu_ms : ((dankattn::host_now() - m4_t0) * 1e3);
    }
    if (!LN) pos += M;
    return need_logits ? (const float*)[logits_buf contents] : nullptr;
  }

  [e endEncoding];
  [cb commit];
  cbs.push_back(cb);
  [cb waitUntilCompleted];
  for (id<MTLCommandBuffer> c : cbs) {
    if ([c status] != MTLCommandBufferStatusCompleted) mtl::die("command buffer failed", [c error]);
  }
  if (prof) {
    pt["tail"] += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
    double tot = 0;
    for (auto& kv : pt) tot += kv.second;
    if (gpu_ms) *gpu_ms = tot;
    static int printed = 0;
    static const uint32_t prof_from = uint32_t(dankattn::env_i("E5_PROF_FROM", 0));  // profile steps starting at this position
      if (pos >= prof_from && (printed < 4 || (M == 1 && printed < 6))) {
      printed++;
      fprintf(stderr, "[PROF M=%u pos=%u tot=%.2fms]", M, pos, tot);
      for (auto& kv : pt) fprintf(stderr, " %s=%.1f", kv.first.c_str(), kv.second);
      fprintf(stderr, "\n");
    }
  } else {
    if (gpu_ms) {
      double t_sum = 0.0;
      for (id<MTLCommandBuffer> c : cbs) t_sum += ([c GPUEndTime] - [c GPUStartTime]) * 1e3;
      *gpu_ms = t_sum;
    }
  }

  if (!LN) pos += M;
  return need_logits ? (const float*)[logits_buf contents] : nullptr;
}

// ------------------------------------------------------------------ slots, rollback, checkpoints

void Model::bind_slot_layers(int i) {
  Slot& s = slots_[size_t(i)];
  for (uint32_t k = 0; k < nL; k++) {
    L[k].hca_comp_cache = s.comp_cache[k];
    L[k].hca_swa_kv = s.swa_kv[k];
    L[k].hca_comp_kv = s.comp_kv[k];
    L[k].hca_comp_sc = s.comp_sc[k];
    L[k].dsa_lat_q8 = s.lat_q8[k];
    L[k].dsa_idx_k8 = s.idx_k8[k];
  }
}

size_t Model::slot_state_bytes(uint32_t c) const {
  size_t b = 0;
  for (uint32_t i = 0; i < nL; i++)
    b += L[i].is_dsa ? size_t(c) * (672 + 136)
                     : size_t(c / 128) * 1024 + size_t(HCA_RING) * 1024 + size_t(COMP_RING) * 4096;
  return b;
}

int Model::add_slot(uint32_t c) {
  if (c == 0 || c % 128 || c > slots_[0].cap) mtl::die("add_slot: capacity must be a multiple of 128 and <= slot 0's");
  Slot s;
  s.cap = c;
  s.comp_cache.assign(nL, nil); s.swa_kv.assign(nL, nil); s.comp_kv.assign(nL, nil); s.comp_sc.assign(nL, nil);
  s.lat_q8.assign(nL, nil); s.idx_k8.assign(nL, nil);
  std::vector<id<MTLBuffer>> made;
  for (uint32_t i = 0; i < nL; i++) {
    if (!L[i].is_dsa) {
      made.push_back(s.comp_cache[i] = C.buf(size_t(c / 128) * 512 * 2));
      made.push_back(s.swa_kv[i] = C.buf(size_t(HCA_RING) * 512 * 2));
      made.push_back(s.comp_kv[i] = C.buf(size_t(COMP_RING) * 512 * 4));
      made.push_back(s.comp_sc[i] = C.buf(size_t(COMP_RING) * 512 * 4));
    } else {
      made.push_back(s.lat_q8[i] = C.buf(size_t(c) * 672));
      made.push_back(s.idx_k8[i] = C.buf(size_t(c) * 136));
    }
  }
  if (mtl4.enabled) mtl4.add_buffers(made);
  slots_.push_back(std::move(s));
  if (!lane_tab.empty()) rebuild_lane_tables();
  return int(slots_.size()) - 1;
}

void Model::use_slot(int i) {
  if (i == cur_slot) return;
  if (i < 0 || i >= int(slots_.size())) mtl::die("use_slot: no such slot");
  if (mtl4.enabled) mtl4.wait_pending();
  Slot& o = slots_[size_t(cur_slot)];
  o.pos = pos; o.swa_floor = swa_floor; o.comp_floor = comp_floor;
  o.history.swap(history); o.ckpts.swap(ckpts);
  Slot& n = slots_[size_t(i)];
  cap = n.cap; pos = n.pos; swa_floor = n.swa_floor; comp_floor = n.comp_floor;
  history.swap(n.history); ckpts.swap(n.ckpts);
  bind_slot_layers(i);
  cur_slot = i;
}

uint32_t Model::common_with(int i, const std::vector<uint32_t>& prompt) const {
  const std::vector<uint32_t>& h = (i == cur_slot) ? history : slots_[size_t(i)].history;
  uint32_t c = 0;
  while (c < h.size() && c < prompt.size() && h[c] == prompt[c]) c++;
  return c;
}

void Model::truncate(uint32_t n) {
  if (mtl4.enabled) mtl4.wait_pending();
  if (n >= pos) return;
  if (!can_truncate(n)) mtl::die("truncate: past the rings (needs a checkpoint or a re-prefill)");
  // ring rows written for positions >= n are stale now; only rows written before the old end stay valid
  swa_floor = std::max(swa_floor, pos > HCA_RING ? pos - HCA_RING : 0u);
  comp_floor = std::max(comp_floor, pos > COMP_RING ? pos - COMP_RING : 0u);
  pos = n;
  history.resize(n);
  while (!ckpts.empty() && ckpts.back().pos > n) ckpts.pop_back();
}

size_t Model::ckpt_bytes(uint32_t p) const {
  const uint32_t nw = std::min(p, win), nc = p - p / 128u * 128u;
  size_t b = 0;
  for (uint32_t i = 0; i < nL; i++)
    if (!L[i].is_dsa) b += size_t(nw) * 1024 + size_t(nc) * 4096;
  return b;
}

// ring rows of positions [p0, p0 + n) <-> contiguous bytes
static void ring_rows(uint8_t* ring, uint32_t ringN, size_t row, uint8_t* blob, uint32_t p0, uint32_t n, bool save) {
  for (uint32_t k = 0; k < n; k++) {
    uint8_t* r = ring + size_t((p0 + k) % ringN) * row;
    if (save) memcpy(blob + size_t(k) * row, r, row);
    else memcpy(r, blob + size_t(k) * row, row);
  }
}

void Model::write_ckpt(uint32_t p, uint8_t* dst) const {
  const uint32_t nw = std::min(p, win), bs = p / 128u * 128u, nc = p - bs;
  for (uint32_t i = 0; i < nL; i++) {
    if (L[i].is_dsa) continue;
    ring_rows((uint8_t*)[L[i].hca_swa_kv contents], HCA_RING, 1024, dst, p - nw, nw, true);
    dst += size_t(nw) * 1024;
    ring_rows((uint8_t*)[L[i].hca_comp_kv contents], COMP_RING, 2048, dst, bs, nc, true);
    dst += size_t(nc) * 2048;
    ring_rows((uint8_t*)[L[i].hca_comp_sc contents], COMP_RING, 2048, dst, bs, nc, true);
    dst += size_t(nc) * 2048;
  }
}

void Model::read_ckpt(uint32_t p, const uint8_t* src) {
  if (mtl4.enabled) mtl4.wait_pending();
  const uint32_t nw = std::min(p, win), bs = p / 128u * 128u, nc = p - bs;
  for (uint32_t i = 0; i < nL; i++) {
    if (L[i].is_dsa) continue;
    ring_rows((uint8_t*)[L[i].hca_swa_kv contents], HCA_RING, 1024, (uint8_t*)src, p - nw, nw, false);
    src += size_t(nw) * 1024;
    ring_rows((uint8_t*)[L[i].hca_comp_kv contents], COMP_RING, 2048, (uint8_t*)src, bs, nc, false);
    src += size_t(nc) * 2048;
    ring_rows((uint8_t*)[L[i].hca_comp_sc contents], COMP_RING, 2048, (uint8_t*)src, bs, nc, false);
    src += size_t(nc) * 2048;
  }
  swa_floor = p - nw;
  comp_floor = bs;
}

void Model::save_ckpt() {
  if (mtl4.enabled) mtl4.wait_pending();
  if (max_ckpts == 0 || pos == 0 || !can_truncate(pos)) return;
  if (!ckpts.empty() && ckpts.back().pos == pos) return;
  Ckpt c;
  c.pos = pos;
  if (ckpts.size() >= max_ckpts) {
    c.blob.swap(ckpts.front().blob);  // reuse the oldest checkpoint's allocation
    ckpts.erase(ckpts.begin());
  }
  c.blob.resize(ckpt_bytes(pos));
  write_ckpt(pos, c.blob.data());
  ckpts.push_back(std::move(c));
}

uint32_t Model::resume(const std::vector<uint32_t>& prompt) {
  if (prompt.empty()) { reset(); return 0; }
  uint32_t common = 0;
  const uint32_t lim = std::min<uint32_t>(uint32_t(history.size()), uint32_t(prompt.size()) - 1);
  while (common < lim && history[common] == prompt[common]) common++;
  if (can_truncate(common)) { truncate(common); return common; }
  while (!ckpts.empty() && ckpts.back().pos > common) ckpts.pop_back();
  if (ckpts.empty()) { reset(); return 0; }
  const Ckpt& c = ckpts.back();
  read_ckpt(c.pos, c.blob.data());
  pos = c.pos;
  history.resize(c.pos);
  return c.pos;
}

uint32_t Model::resumable(const std::vector<uint32_t>& prompt) const {
  if (prompt.empty()) return 0;
  uint32_t common = 0;
  const uint32_t lim = std::min<uint32_t>(uint32_t(history.size()), uint32_t(prompt.size()) - 1);
  while (common < lim && history[common] == prompt[common]) common++;
  if (can_truncate(common)) return common;
  for (size_t i = ckpts.size(); i-- > 0;)
    if (ckpts[i].pos <= common) return ckpts[i].pos;
  return 0;
}

// ------------------------------------------------------------------ prefix cache files
// Layout: header, history [pos] u32, checkpoint blob, then per layer: HCA compressed blocks [pos/128] x 1 KB,
// DSA latents [pos] x 672 B + indexer keys [pos] x 136 B.
struct PrefixHdr {
  uint32_t magic = 0x43503545;  // "E5PC"
  // v1 can contain state built from missing split-K output rows. Start cold.
  uint32_t version = 2;
  uint64_t fingerprint = 0;
  uint32_t pos = 0, nL = 0, H = 0, vocab = 0;
  uint64_t ckpt_bytes = 0, body_bytes = 0;
};

static uint64_t pack_fingerprint(const Model& m) {
  uint64_t h = 1469598103934665603ull;
  auto mix = [&](uint64_t v) { for (int i = 0; i < 8; i++) { h ^= (v >> (8 * i)) & 255u; h *= 1099511628211ull; } };
  mix(m.mapped_bytes + m.embed_host_bytes); mix(m.nL); mix(m.H); mix(m.vocab); mix(m.E);
  mix(HCA_RING); mix(COMP_RING); mix(m.win);
  return h;
}

bool Model::read_prefix_header(const std::string& path, std::vector<uint32_t>& toks) const {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) return false;
  PrefixHdr h;
  bool ok = fread(&h, sizeof h, 1, f) == 1 && h.magic == PrefixHdr{}.magic && h.version == PrefixHdr{}.version &&
            h.fingerprint == pack_fingerprint(*this) && h.nL == nL && h.H == H && h.vocab == vocab && h.pos > 0;
  if (ok) {
    toks.resize(h.pos);
    ok = fread(toks.data(), 4, h.pos, f) == h.pos;
  }
  fclose(f);
  return ok;
}

Model::PrefixSnap Model::snapshot_prefix() const {
  if (mtl4.enabled) const_cast<Model*>(this)->mtl4.wait_pending();
  PrefixSnap s;
  s.fingerprint = pack_fingerprint(*this);
  s.pos = (pos > 0 && can_truncate(pos) && history.size() >= pos) ? pos : 0u;
  s.cap = cap;
  s.nL = nL;
  s.H = H;
  s.vocab = vocab;
  if (s.pos > 0) {
    s.history.assign(history.begin(), history.begin() + long(s.pos));
    s.ck.resize(ckpt_bytes(s.pos));
    write_ckpt(s.pos, s.ck.data());
  }
  s.layers.resize(nL);
  for (uint32_t i = 0; i < nL; i++) {
    s.layers[i] = {L[i].is_dsa, L[i].hca_comp_cache, L[i].dsa_lat_q8, L[i].dsa_idx_k8};
  }
  return s;
}

bool Model::save_prefix_snap(const PrefixSnap& s, const std::string& path, double* out_ms, size_t* out_bytes) const {
  if (s.pos == 0 || s.history.size() < s.pos) return false;
  const auto t0 = std::chrono::steady_clock::now();
  PrefixHdr h;
  h.fingerprint = s.fingerprint;
  h.pos = s.pos; h.nL = s.nL; h.H = s.H; h.vocab = s.vocab;
  h.ckpt_bytes = uint32_t(s.ck.size());
  const std::string tmp = path + ".tmp";
  FILE* f = fopen(tmp.c_str(), "wb");
  if (!f) return false;
  bool ok = fwrite(&h, sizeof h, 1, f) == 1 && fwrite(s.history.data(), 4, s.pos, f) == s.pos &&
            (s.ck.empty() || fwrite(s.ck.data(), 1, s.ck.size(), f) == s.ck.size());
  size_t body = 0;
  for (uint32_t i = 0; i < s.nL && ok; i++) {
    if (!s.layers[i].is_dsa) {
      const size_t n = size_t(s.pos / 128) * 1024;
      ok = n == 0 || fwrite([s.layers[i].hca_comp_cache contents], 1, n, f) == n;
      body += n;
    } else {
      const size_t a = size_t(s.pos) * 672, b = size_t(s.pos) * 136;
      ok = fwrite([s.layers[i].dsa_lat_q8 contents], 1, a, f) == a &&
           fwrite([s.layers[i].dsa_idx_k8 contents], 1, b, f) == b;
      body += a + b;
    }
  }
  ok = (fclose(f) == 0) && ok;
  if (!ok || rename(tmp.c_str(), path.c_str()) != 0) {
    unlink(tmp.c_str());
    return false;
  }
  if (out_ms) *out_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3;
  if (out_bytes) *out_bytes = sizeof h + size_t(s.pos) * 4 + h.ckpt_bytes + body;
  return true;
}

void Model::load_prefix_into(const PrefixSnap& target, const std::string& path,
                             const std::vector<uint32_t>& prompt, PrefixLoad& out) const {
  out = PrefixLoad{};
  const auto t0 = std::chrono::steady_clock::now();
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) return;
  PrefixHdr h;
  bool ok = fread(&h, sizeof h, 1, f) == 1 && h.magic == PrefixHdr{}.magic && h.version == PrefixHdr{}.version &&
            h.fingerprint == target.fingerprint && h.nL == target.nL && h.H == target.H && h.vocab == target.vocab &&
            h.pos > 0 && h.pos < target.cap && h.ckpt_bytes == ckpt_bytes(h.pos);
  if (ok) {
    out.toks.resize(h.pos);
    ok = fread(out.toks.data(), 4, h.pos, f) == h.pos && h.pos < prompt.size() &&
         std::equal(out.toks.begin(), out.toks.end(), prompt.begin());
  }
  if (ok) {
    out.ck.resize(h.ckpt_bytes);
    ok = out.ck.empty() || fread(out.ck.data(), 1, out.ck.size(), f) == out.ck.size();
  }
  for (uint32_t i = 0; i < target.nL && ok; i++) {
    if (!target.layers[i].is_dsa) {
      const size_t n = size_t(h.pos / 128) * 1024;
      ok = n == 0 || fread([target.layers[i].hca_comp_cache contents], 1, n, f) == n;
    } else {
      const size_t a = size_t(h.pos) * 672, b = size_t(h.pos) * 136;
      ok = fread([target.layers[i].dsa_lat_q8 contents], 1, a, f) == a &&
           fread([target.layers[i].dsa_idx_k8 contents], 1, b, f) == b;
    }
  }
  fclose(f);
  out.ok = ok;
  out.pos = ok ? h.pos : 0u;
  out.ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3;
}

uint32_t Model::apply_prefix_load(PrefixLoad&& in) {
  reset();
  if (!in.ok || in.pos == 0) return 0;
  read_ckpt(in.pos, in.ck.data());
  pos = in.pos;
  history = std::move(in.toks);
  save_ckpt();
  return pos;
}

bool Model::save_prefix(const std::string& path, size_t* out_bytes) const {
  const PrefixSnap s = snapshot_prefix();
  return save_prefix_snap(s, path, nullptr, out_bytes);
}

uint32_t Model::load_prefix(const std::string& path, const std::vector<uint32_t>& prompt) {
  if (mtl4.enabled) mtl4.wait_pending();
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) return 0;
  PrefixHdr h;
  std::vector<uint32_t> toks;
  bool ok = fread(&h, sizeof h, 1, f) == 1 && h.magic == PrefixHdr{}.magic && h.version == PrefixHdr{}.version &&
            h.fingerprint == pack_fingerprint(*this) && h.nL == nL && h.H == H && h.vocab == vocab &&
            h.pos > 0 && h.pos < cap && h.ckpt_bytes == ckpt_bytes(h.pos);
  if (ok) {
    toks.resize(h.pos);
    ok = fread(toks.data(), 4, h.pos, f) == h.pos && h.pos < prompt.size() &&
         std::equal(toks.begin(), toks.end(), prompt.begin());
  }
  std::vector<uint8_t> ck;
  if (ok) {
    ck.resize(h.ckpt_bytes);
    ok = ck.empty() || fread(ck.data(), 1, ck.size(), f) == ck.size();
  }
  for (uint32_t i = 0; i < nL && ok; i++) {
    if (!L[i].is_dsa) {
      const size_t n = size_t(h.pos / 128) * 1024;
      ok = n == 0 || fread([L[i].hca_comp_cache contents], 1, n, f) == n;
    } else {
      const size_t a = size_t(h.pos) * 672, b = size_t(h.pos) * 136;
      ok = fread([L[i].dsa_lat_q8 contents], 1, a, f) == a && fread([L[i].dsa_idx_k8 contents], 1, b, f) == b;
    }
  }
  fclose(f);
  if (!ok) { reset(); return 0; }
  reset();
  read_ckpt(h.pos, ck.data());
  pos = h.pos;
  history = std::move(toks);
  return pos;
}

// ------------------------------------------------------------------ joint lanes

id<MTLComputePipelineState> Model::e5_pipe_lanes(const std::string& fn) {
  auto it = e5_pcache_lanes.find(fn);
  if (it != e5_pcache_lanes.end()) return it->second;
  static const bool unsorted = dankattn::env_b("E5_UNSORTED_TOPK", false);
  id<MTLComputePipelineState> p = unsorted ? C.pipe(e5_src, fn, {{"LANES", "1"}, {"UNSORTED_TOPK", "1"}})
                                           : C.pipe(e5_src, fn, {{"LANES", "1"}});
  e5_pcache_lanes[fn] = p;
  return p;
}

void Model::rebuild_lane_tables() {
  struct LaneStateHost { uint64_t comp_cache, swa_kv, comp_kv, comp_sc, lat_q8, idx_k8; };
  const size_t ns = slots_.size();
  auto addr = [](id<MTLBuffer> b) -> uint64_t { return b ? b.gpuAddress : 0; };
  std::vector<id<MTLBuffer>> fresh;
  if (lane_tab.size() != nL || (lane_tab[0] && lane_tab[0].length < ns * sizeof(LaneStateHost))) {
    // sized for every slot this process can add (MAXM), so later add_slot() calls rewrite in place
    const bool tr = C.track;
    C.track = false;
    lane_tab.assign(nL, nil);
    for (uint32_t li = 0; li < nL; li++) fresh.push_back(lane_tab[li] = C.buf(std::max<size_t>(ns, MAXM) * sizeof(LaneStateHost)));
    C.track = tr;
    if (mtl4.enabled) mtl4.add_buffers(fresh);
  }
  for (uint32_t li = 0; li < nL; li++) {
    LaneStateHost* t = (LaneStateHost*)[lane_tab[li] contents];
    for (size_t s = 0; s < ns; s++) {
      const Slot& sl = slots_[s];
      t[s] = {addr(sl.comp_cache[li]), addr(sl.swa_kv[li]), addr(sl.comp_kv[li]), addr(sl.comp_sc[li]),
              addr(sl.lat_q8[li]), addr(sl.idx_k8[li])};
    }
  }
}

const float* Model::step_lanes(const std::vector<LaneBatch>& batches, double* gpu_ms) {
  if (mtl4.enabled) mtl4.wait_pending();
  if (lane_tab.empty()) rebuild_lane_tables();
  // the current slot's live fields go back to its Slot so every slot is read from slots_
  {
    Slot& o = slots_[size_t(cur_slot)];
    o.pos = pos; o.swa_floor = swa_floor; o.comp_floor = comp_floor;
  }
  LaneRows lr;
  std::vector<uint32_t> toks;
  for (const auto& b : batches) {
    if (b.toks.empty()) continue;
    if (b.slot < 0 || b.slot >= int(slots_.size())) mtl::die("step_lanes: invalid slot");
    for (const auto& sg : lr.segs) if (sg.first == b.slot) mtl::die("step_lanes: slot appears twice");
    Slot& s = slots_[size_t(b.slot)];
    if (s.pos + b.toks.size() > s.cap) mtl::die("step_lanes: slot capacity exceeded");
    lr.segs.push_back({b.slot, {uint32_t(toks.size()), uint32_t(b.toks.size())}});
    for (size_t j = 0; j < b.toks.size(); j++) {
      lr.slot_of_row.push_back(uint32_t(b.slot));
      lr.pos_of_row.push_back(s.pos + uint32_t(j));
      toks.push_back(b.toks[j]);
    }
  }
  const float* lg = run_step(toks, gpu_ms, true, false, &lr);
  for (const auto& b : batches) {
    if (b.toks.empty()) continue;
    Slot& s = slots_[size_t(b.slot)];
    s.pos += uint32_t(b.toks.size());
    std::vector<uint32_t>& h = (b.slot == cur_slot) ? history : s.history;
    h.insert(h.end(), b.toks.begin(), b.toks.end());
  }
  pos = slots_[size_t(cur_slot)].pos;
  return lg;
}

}  // namespace ernie55
