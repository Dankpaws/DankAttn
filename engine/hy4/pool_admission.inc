// The paged pool can cover more than three typical sessions even though
// only three maximum-length sessions fit. Count each logical block once
// per borrower (including shared blocks that can become private on a
// rewind). A request must fit through the entire response including the
// verification tail, without reducing its context or generation ceiling.
static size_t reservation(const hy4::Model& m, const Req& q) {
  const uint64_t end = q.ids.size() + uint64_t(q.max_new) + hy4::MAXM;
  return (std::min<uint64_t>(end, m.slots_[0].cap) + 127u) / 128u;
}

static size_t reserved(const hy4::Model& m, const std::vector<Active>& active, const Req& next) {
  size_t blocks = reservation(m, next);
  for (const auto& a : active) blocks += reservation(m, *a.q);
  return blocks;
}

static size_t retire_idle_blocks(hy4::Model& m, const std::vector<Active>& active,
                               const std::vector<bool>& busy, int slot, const Req& q) {
  size_t used = reserved(m, active, q);
  std::vector<int> idle;
  for (int i = 0; i < int(busy.size()); ++i) {
    if (i == slot || busy[i] || m.slots_[i].kv_blocks.empty()) continue;
    used += m.slots_[i].kv_blocks.size();
    idle.push_back(i);
  }
  if (used <= m.kv_pool_cap / 128u) return m.kv_pool_cap / 128u - used;
  std::sort(idle.begin(), idle.end(), [](int a, int b) { return retain_until(prompt_row(a)) < retain_until(prompt_row(b)); });
  for (int i : idle) {
    used -= m.slots_[i].kv_blocks.size();
    m.use_slot(i);
    m.reset();
    prompt_row(i).n = 0;
    if (i < int(slot_imgs().size())) slot_imgs()[i].clear();
    if (used <= m.kv_pool_cap / 128u) return m.kv_pool_cap / 128u - used;
  }
  mtl::die("paged admission: active reservation exceeded pool");
}

// Give an active stream up to a few decode rounds per long slice. A
// retry, a short suffix or a parked stream can make progress immediately.
// Bounded overtakes keep an endless run of tiny prompts from starving
// the first long one. One prefill step is still the only GPU owner.
static size_t choose_prefill(const std::vector<Active>& active, const auto& chunk_for, bool ready,
                             uint32_t& delay, uint32_t& overtakes) {
  size_t front = active.size(), short_job = active.size();
  for (size_t i = 0; i < active.size(); ++i) {
    const auto& a = active[i];
    if (!a.prefilling) continue;
    if (front == active.size()) front = i;
    const size_t threshold = std::min(hy4::cfg().pf_short, chunk_for(a, a.pref_off));
    if (threshold && a.rest.size() - a.pref_off <= threshold && a.q->imgs.empty()) {
      short_job = i;
      break;
    }
  }
  if (front == active.size()) { delay = overtakes = 0; return front; }
  if (short_job < active.size() && short_job != front && overtakes < 3) {
    ++overtakes;
    return short_job;
  }
  const auto& first = active[front];
  if (ready && delay && first.rest.size() - first.pref_off > chunk_for(first, first.pref_off)) {
    --delay;
    return active.size();
  }
  overtakes = 0;
  return front;
}
