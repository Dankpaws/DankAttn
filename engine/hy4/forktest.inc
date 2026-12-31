// Reproduce a paged shared-prefix fork using the serving code. The donor is
// then rewound into a shared block, overwritten and released. The sibling must
// still continue with exactly the logits seen before the fork.
static int fork_test(hy4::Model& m, const std::vector<uint32_t>& ids) {
  constexpr uint32_t n = 4608, checkpoint = 1041, partial = n - 61;
  if (!m.paged_kv || !hy4::cfg().kv_fork || !hy4::cfg().fork_prefix ||
      !m.mtl4.enabled || ids.size() < n + 16 || m.cap < n + 16) return 2;
  m.add_slot(m.cap);
  const std::vector<uint32_t> tail(ids.begin()+n, ids.begin()+n+16);
  size_t diffs = 0;
  for (bool restore : {false,true}) {
    m.use_slot(0);
    m.reset();
    prefill(m, {ids.begin(), ids.begin()+checkpoint}, nullptr);
    m.save_ckpt();
    // A live donor has a final prefill row. The CLI prefill helper skips
    // the output head, so finish a full block through step() and publish
    // the same scores and draft inputs as the serving scheduler.
    serve::prompt_row(0) = {};
    prefill(m, {ids.begin()+checkpoint, ids.begin()+n-128}, nullptr);
    m.step(std::vector<uint32_t>(ids.begin()+n-128, ids.begin()+n));
    if (hy4::cfg().prompt_row) serve::prompt_row(0).save(m, 0);
    std::vector<float> expected, got;
    m.step(tail, nullptr, &expected);
    m.truncate(n);
    const uint32_t cut = restore ? checkpoint : partial;
    const auto parent_block = m.slots_[0].kv_blocks.at(cut/128);
    std::vector<serve::Active> active(2);
    for (int k=0; k<2; ++k) {
      active[k].slot = k;
      active[k].q = std::make_shared<serve::Req>();
      active[k].q->ids.assign(ids.begin(), ids.begin()+n+(k ? 16 : 0));
    }
    active[0].prefilling=false;
    m.use_slot(1);
    m.reset();
    serve::fork_text_prefix(m,active[1],active);
    if (active[1].reused!=n || active[1].rest!=tail || !m.kv_pool.shared(parent_block)) {
      fprintf(stderr,"forktest: expected %u shared, got %u, tail %zu, pinned %d\n",
              n, unsigned(active[1].reused), active[1].rest.size(), int(m.kv_pool.shared(parent_block)));
      return 3;
    }
    m.use_slot(0);
    if (restore) {
      std::vector<uint32_t> prompt(ids.begin(),ids.begin()+checkpoint+1);
      if (m.resume(prompt)!=checkpoint) return 4;
    } else m.truncate(partial);
    if (m.slots_[0].kv_blocks.size()!=(cut+127)/128 || m.slots_[0].kv_blocks.back()==parent_block ||
        m.kv_pool.shared(parent_block)) return 5;
    m.step(std::vector<uint32_t>(128-cut%128, (ids[cut]+7)%m.vocab));
    m.reset();
    m.use_slot(1);
    m.step(tail, nullptr, &got);
    if (got.size()!=expected.size() || got.size()!=16*m.vocab) return 6;
    size_t changed=0;
    for (size_t k=0;k<got.size();++k) changed += got[k]!=expected[k] || !std::isfinite(got[k]);
    fprintf(stderr,"forktest: %u shared, %s to %u, %zu/%zu differing logits\n",
            n, restore?"checkpoint":"truncate",cut,changed,got.size());
    diffs+=changed;
    m.reset();
    if (m.kv_pool.stats().pinned_blocks) return 7;
  }
  return diffs ? 1 : 0;
}
