// Called only on the scheduler thread. Keep AsyncCache's legacy slot-0
// importer disabled so slab allocation, admission and direct forks work.
static hy4::ssd::Cache& ssd_cache() {
  static hy4::ssd::Cache cache;
  return cache;
}

static bool pack_identity(hy4::ssd::Hash& hash,const std::string& root) {
  NSString* dir = [NSString stringWithUTF8String:root.c_str()];
  NSData* data = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"manifest.json"]];
  if (!data) return false;
  NSDictionary* manifest = [NSJSONSerialization JSONObjectWithData:data options:0 error:nullptr];
  if (![manifest isKindOfClass:[NSDictionary class]] || ![manifest[@"files"] isKindOfClass:[NSArray class]]) return false;
  hash.field(root);
  hash.add(data.bytes,data.length);
  // Packs are immutable. Include replacement/in-place modification stamps
  // even when a repack has identical tensor offsets and manifest bytes.
  NSMutableArray* paths = [manifest[@"files"] mutableCopy];
  NSDictionary* table = manifest[@"engram_table"];
  NSString* engram = [table isKindOfClass:[NSDictionary class]] ? table[@"path"] : nil;
  if (engram) [paths addObject:engram];
  for (NSString* name in paths) {
    NSString* path = name.isAbsolutePath ? name : [dir stringByAppendingPathComponent:name];
    struct stat st{};
    if (stat(path.fileSystemRepresentation,&st) || !S_ISREG(st.st_mode)) return false;
    for (uint64_t v : {uint64_t(st.st_dev),uint64_t(st.st_ino),uint64_t(st.st_size),
                       uint64_t(st.st_mtimespec.tv_sec),uint64_t(st.st_mtimespec.tv_nsec),
                       uint64_t(st.st_ctimespec.tv_sec),uint64_t(st.st_ctimespec.tv_nsec)})
      hash.add(&v,sizeof v);
  }
  return true;
}

static void start_ssd_cache(hy4::Model& m) {
  const auto& c = hy4::cfg();
  if (!c.ssd_pcache) return;
  if (pcache().on || c.pcache_dir!="0" || !m.kv_pager || !m.kv_pager_pool.active() || !m.mtl4.enabled || !c.kv_admit ||
      !c.kv_fork || !c.canonical || !c.pf_tail || !c.pf_suffix || !c.prompt_row || c.fresh_prompts) {
    fprintf(stderr,"hy4: incompatible SSD prompt cache configuration, off\n");
    return;
  }
  hy4::ssd::Hash h;
  NSData* binary = [NSData dataWithContentsOfFile:NSBundle.mainBundle.executablePath];
  if (!binary || !pack_identity(h,m.dir) || (m.df21 && !pack_identity(h,c.dfly21_dir))) {
    fprintf(stderr,"hy4: cannot identify SSD prompt cache build or pack, off\n");
    return;
  }
  h.add(binary.bytes,binary.length);
  const auto kernels = mtl::tree_root()+"/engine/kernels/";
  h.field(mtl::slurp(kernels+"hy4.metal"));
  h.field(mtl::slurp(kernels+"mm2.metal"));
  h.field(NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
  h.field(m.C.dev.name.UTF8String);
  h.add(&m.fingerprint,sizeof m.fingerprint);
  // Include kernel choices and layout overrides, but allow quota changes.
  NSDictionary* env = NSProcessInfo.processInfo.environment;
  for (NSString* name in [env.allKeys sortedArrayUsingSelector:@selector(compare:)]) {
    if (([name hasPrefix:@"HY4_"] || [name hasPrefix:@"DANKATTN_"]) && ![name containsString:@"PCACHE"]) {
      h.field(name.UTF8String);
      h.field([env[name] UTF8String]);
    }
  }
  ssd_cache().start(c.ssd_pcache_dir,h.finish(),m.cap,size_t(std::min(c.pcache_gb,1e9)*1e9),
                    size_t(std::min(c.pcache_free_gb,1e9)*1e9));
}

static bool ssd_text(const Req& q) {
  return ssd_cache().on && q.imgs.empty() && q.lora_id==UINT32_MAX && !q.ids.empty();
}

static void save_ssd_prompt(hy4::Model& m,const Req& q,PromptRow& row) {
  if (!ssd_text(q) || m.mrope_delta || row.n!=q.ids.size() || m.history!=q.ids ||
      row.n<std::max(4u,m.window)) return;
  m.mtl4.wait_pending();
  const bool ok = ssd_cache().save(q.ids,hy4::ssd::payload_size(m,row),[&](auto& io) {
    return hy4::ssd::payload(io,m,row);
  });
  fprintf(stderr,"hy4: SSD prompt %s %u tokens\n",ok?"saved":"save skipped",row.n);
}

static void restore_ssd_prompt(hy4::Model& m,const Req& q,int sl) {
  if (!ssd_text(q)) return;
  auto& row = prompt_row(sl);
  const size_t n = q.ids.size();
  const size_t limit = n-std::min<size_t>(n,replay_count(m,q));
  const size_t common = std::min<size_t>(m.common_with(sl,q.ids),image_limit(sl,q));
  const bool exact = row.n==n && common==n;
  size_t live = exact ? n : clean_prefix(row,uint32_t(std::min(common,limit)));
  if (!m.can_truncate(uint32_t(live))) {
    size_t i = m.ckpts.size();
    while (i && m.ckpts[i-1].pos>live) --i;
    live = i ? m.ckpts[i-1].pos : 0;
  }
  if (live==n) return;
  PromptRow candidate;
  const auto end = ssd_cache().restore(q.ids,[&](size_t k) {
    return k>live && k>=std::max(4u,m.window) &&
           (k==n || (k<=limit && !hy4::scalar_tail(k)));
  },[&](auto& io,uint32_t k) {
    // Admission has reserved the entire response. Only write fresh,
    // private blocks. No scheduler step can see a partially loaded row.
    m.reset();
    row = {};
    slot_imgs()[sl].clear();
    m.ensure_kv_blocks(sl,k);
    candidate.n = k;
    return hy4::ssd::payload(io,m,candidate);
  });
  if (!end) {
    if (candidate.n) {
      m.reset();
      fprintf(stderr,"hy4: rejected SSD prompt snapshot, cold prefill\n");
    }
    return;
  }
  m.history.assign(q.ids.begin(),q.ids.begin()+end);
  m.pos = m.ring_floor = end;
  row = std::move(candidate);
  fprintf(stderr,"hy4: SSD prompt restored %u tokens\n",end);
}
