// One prefill result per live slot. Replaying a short tail via
// decode kernels can change RC1's final row. Keep its FP32 logits, not the
// sampled token, so a retry may use any seed, sampler or grammar. Match
// against the engine's actual history and resume the full KV state first.
struct PromptRow {
  uint32_t n = 0, ready = 0;  // ready is an optional canonical extension of n
  uint64_t last_use = 0;
  std::vector<float> logits, hidden;
  std::vector<std::vector<uint32_t>> sel;

  void save(hy4::Model& m, uint32_t row) {
    const auto* scores = static_cast<const float*>(m.logits.contents) + size_t(row) * m.lm_head.N;
    logits.assign(scores, scores + m.vocab);
    if (m.has_dfly) {
      const auto* x = static_cast<const float*>(m.xf.contents) + size_t(row) * m.H;
      hidden.assign(x, x + m.H);
      sel.resize(m.D.size());
      for (size_t i = 0; i < m.D.size(); ++i) {
        const auto& l = m.L[m.D[i].tl];
        const auto* p = static_cast<const uint32_t*>(l.lsel.contents) + size_t(row) * m.selmax;
        const uint32_t count = static_cast<const uint32_t*>(l.lnsel.contents)[row];
        if (count > m.selmax) mtl::die("prompt row: invalid DFly selection");
        sel[i].assign(p, p + count);
      }
    }
    n = m.pos;
  }

  void load(hy4::Model& m) const {
    if (!n || m.pos != n || logits.size() != m.vocab) mtl::die("prompt row: cache miss");
    memcpy(m.logits.contents, logits.data(), size_t(m.vocab) * 4);
    if (m.has_dfly) {
      memcpy(m.xf.contents, hidden.data(), size_t(m.H) * 4);
      for (size_t i = 0; i < m.D.size(); ++i) {
        const auto& l = m.L[m.D[i].tl];
        static_cast<uint32_t*>(l.lnsel.contents)[0] = uint32_t(sel[i].size());
        if (!sel[i].empty()) memcpy(l.lsel.contents, sel[i].data(), sel[i].size() * 4);
      }
    }
  }
};

static PromptRow& prompt_row(int slot) {
  static std::array<PromptRow, hy4::MAXM> cache;
  return cache.at(slot);
}

static bool cache_vision() {
  const auto& c = hy4::cfg();
  return c.vision_cache && c.prompt_row && c.canonical && c.pf_tail && c.pf_suffix &&
         !c.fresh_prompts && !pcache().on;
}

static bool can_cache_prompt(const Req& q) {
  return hy4::cfg().prompt_row && !hy4::cfg().fresh_prompts && !pcache().on && (q.imgs.empty() || cache_vision());
}

static bool prefill_suffix(const Req& q) {
  return hy4::cfg().pf_suffix && hy4::cfg().canonical && hy4::cfg().pf_tail && can_cache_prompt(q);
}

static uint32_t replay_count(const hy4::Model&, const Req& q) {
  if (!hy4::cfg().pf_tail || (!q.imgs.empty() && !cache_vision()) || q.ids.empty()) return 1;
  // A partial hit just before a 1024 boundary must leave at least
  // 17 prefill rows before any scalar tail.
  const uint32_t n = uint32_t(q.ids.size());
  if (prefill_suffix(q)) return std::max(1u,uint32_t(hy4::scalar_tail(n)));
  return std::min(n, hy4::MAXM + 1u + uint32_t(hy4::scalar_tail(n)));
}

// Decode and prefill reduce in different orders. A request extended
// past the last prompt can reuse that prompt's prefill rows exactly.
// Re-ingest its final decode tail and the new assistant turn together
// when matching the result of a fresh prompt is required.
static uint32_t clean_prefix(const PromptRow& row, uint32_t limit) {
  if (!hy4::cfg().canonical || !hy4::cfg().pf_tail) return limit;
  if (!row.n) return 0;
  return std::min(limit, std::max(row.ready, row.n - uint32_t(hy4::scalar_tail(row.n))));
}

// Spend at most eight extra admissions on costly prompts. An idle
// 16K history gets five extra turns over an equally recent 512-token
// task. Empty histories remain the first eviction candidates.
static uint64_t retain_until(const PromptRow& row) {
  if (!(hy4::cfg().slot_cache & 16)) return row.last_use;
  if (!row.n) return 0;
  const auto units = std::max(1u, row.n / 512u);
  return row.last_use + std::min(8u, std::bit_width(units) - 1u);
}

// A slot can be reused only as far as its live sliding window or a
// checkpoint permits. History may extend well beyond either position.
static int choose_text_slot(hy4::Model& m, const Req& q, const std::vector<bool>& busy) {
  int best = -1, lru = -1;
  uint32_t bc = 0;
  uint64_t oldest = UINT64_MAX;
  const uint32_t last = uint32_t(q.ids.size());
  const uint32_t replay = std::min(last, replay_count(m, q));
  for (int i = 0; i < int(m.slots_.size()); i++) {
    const auto& s = m.slots_[i];
    if (busy[i] || last + 1 > s.cap) continue;
    const auto& cache = prompt_row(i);
    const uint64_t age = retain_until(cache);
    if (lru < 0 || age < oldest) { oldest = age; lru = i; }
    if (!cache_vision() && i < int(slot_imgs().size()) && !slot_imgs()[i].empty()) continue;
    const uint32_t p = i == m.cur_slot ? m.pos : s.pos;
    const uint32_t floor = i == m.cur_slot ? m.ring_floor : s.ring_floor;
    const auto& checkpoints = i == m.cur_slot ? m.ckpts : s.ckpts;
    const uint32_t raw = std::min({p, m.common_with(i, q.ids), image_limit(i,q)});
    const bool exact = cache.n && cache.n == last && raw == last;
    uint32_t use = exact ? raw : clean_prefix(cache, std::min(raw, last - replay));
    if (use < floor || p - use > hy4::RING - m.window - m.MR) {
      size_t k = checkpoints.size();
      while (k && checkpoints[k-1].pos > use) --k;
      use = k ? checkpoints[k-1].pos : 0;
    }
    if (exact && use == last) return i;
    if (best < 0 || use > bc) { best = i; bc = use; }
  }
  if (best < 0 || lru == best || bc < 256) return lru;
  if (q.imgs.empty() && (hy4::cfg().slot_cache & 2) && bc >= 512 && bc + 32 < prompt_row(best).n &&
      hy4::cfg().fork_prefix && hy4::cfg().kv_fork && m.paged_kv && m.mtl4.enabled) {
    // A branch that can cheaply borrow the old prompt should keep the
    // more recent of these two conversations alive in its own slot.
    const auto& s = m.slots_[best];
    const uint32_t p = best == m.cur_slot ? m.pos : s.pos;
    const uint32_t floor = best == m.cur_slot ? m.ring_floor : s.ring_floor;
    const uint32_t n = bc - bc % 128;
    const auto& cp = best == m.cur_slot ? m.ckpts : s.ckpts;
    if ((n >= floor && p - n <= hy4::RING - m.window - m.MR) ||
        std::any_of(cp.begin(), cp.end(), [n](const auto& c) { return c.pos == n; }))
      return lru;
  }
  return best;
}
