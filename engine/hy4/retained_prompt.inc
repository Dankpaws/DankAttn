// Keep an evicted text prompt without allocating another decode lane.
// One host checkpoint plus the existing paged block references suffices.
// No sampled result is stored. A restored prompt is sampled for its new
// request, including its grammar, penalties and seed.
struct RetainedPrompt {
  PromptRow row;
  std::vector<uint32_t> ids, blocks;
  std::vector<uint8_t> checkpoint;
};

static void retain_text(hy4::Model& m, int sl, const Req& q, size_t spare) {
  const auto& c = hy4::cfg();
  const size_t count = std::min(24u, c.retain_prompts);
  if (!count || !c.kv_admit || !c.kv_checkpoint || !c.pf_suffix ||
      !c.canonical || !c.pf_tail || !c.prompt_row || c.fresh_prompts ||
      !m.mtl4.enabled || !m.kv_pager || pcache().on) return;
  // The engine runs one scheduler. File cache is off. Each entry owns
  // one pin per logical block. Drop entries before admitting other work
  // so they never take room reserved for a live response.
  static std::vector<RetainedPrompt> saved;
  auto& cur = prompt_row(sl);
  auto& state = m.slots_[sl];
  const bool text = (sl >= int(slot_imgs().size()) || slot_imgs()[sl].empty()) && !m.mrope_delta;
  const size_t common = text && q.imgs.empty() ? m.common_with(sl,q.ids) : 0;
  size_t best = saved.size(), longest = common;
  if (q.imgs.empty()) {
    const size_t limit = q.ids.size() - std::min<size_t>(q.ids.size(),replay_count(m,q));
    for (size_t i=0; i<saved.size(); ++i) {
      const auto& ids = saved[i].ids;
      if (ids.size() <= longest || (ids.size() != q.ids.size() &&
          (ids.size() > limit || hy4::scalar_tail(ids.size())))) continue;
      if (!std::equal(ids.begin(),ids.end(),q.ids.begin())) continue;
      best = i;
      longest = ids.size();
    }
  }
  RetainedPrompt hit;
  if (best < saved.size()) {
    hit = std::move(saved[best]);
    saved.erase(saved.begin()+long(best));
  }
  const size_t n = cur.n, blocks = (n+127)/128;
  const auto cp = std::find_if(m.ckpts.begin(),m.ckpts.end(),[n](const auto& a){return a.pos==n;});
  const size_t limit = std::min<size_t>(spare,1024); // up to 131072 extra logical tokens
  const bool store = text && n >= std::max(512u,m.window) && n <= 65536 && n <= m.history.size() && n <= m.pos &&
                     blocks <= state.kv_blocks.size() && blocks <= limit &&
                     (common < 256 || !hit.ids.empty()) && cp != m.ckpts.end();
  size_t used = store ? blocks : 0;
  for (const auto& x : saved) used += x.blocks.size();
  {
    std::lock_guard<std::mutex> lock(m.kv_pool_mu);
    while (!saved.empty() && (used > limit || saved.size()+size_t(store) > count)) {
      used -= saved.front().blocks.size();
      m.kv_pool.release_blocks(saved.front().blocks);
      saved.erase(saved.begin());
    }
  }
  if (!store && hit.ids.empty()) return;
  m.mtl4.wait_pending();
  if (store) {
    auto& out = saved.emplace_back();
    out.row = std::move(cur);
    out.row.ready = 0;
    out.ids.assign(m.history.begin(),m.history.begin()+n);
    out.blocks.assign(state.kv_blocks.begin(),state.kv_blocks.begin()+blocks);
    const auto* data = static_cast<const uint8_t*>(cp->b.contents);
    out.checkpoint.assign(data,data+cp->b.length);
    std::lock_guard<std::mutex> lock(m.kv_pool_mu);
    for (uint32_t b : out.blocks) m.kv_pool.pin_block(b);
  }
  m.reset();
  cur = {};
  if (sl < int(slot_imgs().size())) slot_imgs()[sl].clear();
  if (hit.ids.empty()) return;

  const auto end = uint32_t(hit.ids.size());
  m.history.swap(hit.ids);
  m.pos = m.ring_floor = end;
  cur = std::move(hit.row);
  // Transfer ownership of the pinned blocks to this slot. Apply the
  // usual copy-on-write rule before appending to a partial one.
  state.kv_blocks.swap(hit.blocks);
  std::copy(state.kv_blocks.begin(),state.kv_blocks.end(),static_cast<uint32_t*>(state.kv_tab.contents));
  // If a returning conversation branches, its old state is still useful
  // for a retry with the earlier context. Share its pages only while
  // there is free space. No other prompt is evicted to keep this one.
  auto* rings = &hit.checkpoint;
  if (c.retain_branch && end < q.ids.size() && saved.size() < count &&
      used + state.kv_blocks.size() <= limit) {
    auto& parent = saved.emplace_back();
    parent.row = cur;
    parent.ids = m.history;
    parent.blocks = state.kv_blocks;
    parent.checkpoint.swap(hit.checkpoint);
    rings = &parent.checkpoint;
    std::lock_guard<std::mutex> lock(m.kv_pool_mu);
    for (uint32_t b : parent.blocks) m.kv_pool.pin_block(b);
  }
  m.trim_kv_blocks(end);
  size_t off = 0;
  for (auto& layer : m.L) {
    const auto cap = layer.sparse ? m.tok_rows : m.swa_rows;
    const auto nrows = layer.sparse ? 4u : m.window;
    const size_t stride = layer.sparse ? 512 : 1152;
    const auto at = (end-nrows)%cap;
    const auto first = std::min(nrows,cap-at);
    auto buf = layer.sparse ? layer.tokring : layer.lat;
    auto* dst = static_cast<uint8_t*>(buf.contents);
    if (end < nrows || off+nrows*stride > rings->size()) mtl::die("invalid retained prompt");
    memcpy(dst+at*stride,rings->data()+off,first*stride);
    if (first < nrows) memcpy(dst,rings->data()+off+first*stride,(nrows-first)*stride);
    off += nrows*stride;
  }
  fprintf(stderr,"hy4: restored %u prompt tokens, %zu retained prompts\n",end,saved.size());
}
