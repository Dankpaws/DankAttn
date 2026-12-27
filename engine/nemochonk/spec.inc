#ifndef NC_SERVE_LOGIC_TEST
#ifdef __OBJC__
Rows step_tail_with_mtp(Model& m, Rows ids, bool greedy, bool want_logits = true);
#endif

// The anchor has been sampled and emitted but has not entered the target.
// pending counts target hidden rows whose shifted labels are now known,
// except for the last label (the next anchor).
struct Decoder {
  Model& m;
  bool speculate, greedy;
  // Only speculate owns shifted draft state and speculative checkpoints.
  bool lookup_only;
  bool verifying() const { return speculate || lookup_only; }
  uint32_t lookup_span = MAXM - 1;
  Rows winners;
  uint32_t mtp_depth = MTP_DEPTH, lookup_rounds = 0, lookup_tokens = 0;
  DepthPolicy policy;
  DraftRng draft_rng;
  float fourth_margin = 0;
  uint32_t gate_trials = 0, gate_drafts = 0, gate_accepted = 0;
  uint32_t by_depth[MAX_MTP_DEPTH+1]{}, prefix_selections = 0, replays = 0;
  uint32_t mtp_prop[MAX_MTP_DEPTH+1]{}, mtp_reach[MAX_MTP_DEPTH+1]{}, mtp_acc[MAX_MTP_DEPTH+1]{};
  uint32_t lookup_proposed = 0, lookup_reached = 0, lookup_acc = 0;
  uint32_t singleton_rounds = 0, blocked_rounds = 0;
  double verify_ms_by_m[MAXM+1]{};
  uint32_t verify_cnt_by_m[MAXM+1]{};
  double draft_ms_by_k[MAX_MTP_DEPTH+1]{};
  uint32_t draft_cnt_by_k[MAX_MTP_DEPTH+1]{};
  double draft_ms = 0, verify_ms = 0, replay_ms = 0;
  uint32_t match = 0;
  bool clipped = false, gated = false;
  Tokens history;
  SuffixLookup lookup;
  uint32_t pending = 0, rounds = 0, accepted = 0, proposed = 0;
  uint32_t verify_passes = 0, verified_tokens = 0;

  Decoder(Model& model, bool spec, bool greedy_mode = false, Rows prompt = {},
          bool target_only = false) : m(model), speculate(spec), greedy(greedy_mode),
      lookup_only(target_only || (spec && nc_opt_in("DANKATTN_NC_LOOKUP_ONLY"))) {
    if (lookup_only) {
      speculate = false;
      if (const char* s = std::getenv("DANKATTN_NC_LOOKUP_SPAN")) {
        if (std::string_view(s) == "4") lookup_span = 4;
        else if (std::string_view(s) == "8") lookup_span = 8;
      }
    }
    if (speculate && m.has_mtp) {
      const char* depth = std::getenv("DANKATTN_MTP_DEPTH");
      if (depth && depth[0] >= '1' && depth[0] <= '0' + int(MAX_MTP_DEPTH) && !depth[1])
        mtp_depth = uint32_t(depth[0] - '0');
      else {
        policy.enabled = nc_opt_in("DANKATTN_NC_ADAPTIVE");
        policy.v2 = policy.enabled && dankattn::env_u_alias("DANKATTN_NC_ADAPTIVE_V2", nullptr, 1) == 1;
        if (policy.v2) policy.depth = 2;
        fourth_margin = nc_fourth_margin();
        policy.gate_enabled = fourth_margin > 0;
      }
      if (!policy.enabled) policy.depth = mtp_depth;
    }
    pending = m.resume_prompt(prompt, speculate);
    if (pending) history.assign(prompt.begin(), prompt.begin()+m.pos);
    else m.reset();
  }

  Tokens catch_up(uint32_t anchor, uint32_t depth, float margin = 0) {
    if (!pending || !speculate || !m.has_mtp) return {};
    Tokens shifted(history.end() - pending + 1, history.end());
    shifted.push_back(anchor);
    pending = 0;
    DraftRng rng = draft_rng;
    if (rng.enabled) rng.pos = m.pos + 1;
    return m.draft_multi(shifted, depth, margin, rng);
  }

  struct SliceResult {
    size_t consumed = 0;
    uint32_t row = 0;
  };

  // Advance at most one chunk of up to max_rows tokens from ids (the full remaining suffix).
  // Preserves exact finality, tail folding, and shifted MTP state across scheduler yields.
  SliceResult feed_slice(Rows ids, size_t max_rows, const std::atomic<bool>* cancel = nullptr,
                         bool final_logits = true, bool terminal = true) {
    if (ids.empty()) {
      if (greedy && pending) winners = m.restored_greedy();
      return {0, 0};
    }
    if (cancel && cancel->load()) return {0, pending ? pending - 1 : 0};
#ifdef __OBJC__
    const bool fold_tail = tail_fold_enabled();
#else
    // The synchronous decoder harness only implements full-row logits.
    constexpr bool fold_tail = false;
#endif
    const size_t cap_rows = std::max<size_t>(1, std::min<size_t>(PFM, max_rows));
    // An interim checkpoint withholds the next label. Only the real end
    // of a prompt can require a separate last-token forward.
    const size_t reserve = !fold_tail && terminal && ids.size() > MAXM ? 1 : 0;
    const size_t lim = std::min<size_t>(cap_rows, ids.size() - reserve);
    auto chunk = ids.first(lim);
    // A resumed prompt or a previous feed can still own pending hidden rows.
    if (pending) catch_up(chunk.front(), 0);
    if (cancel && cancel->load()) return {0, pending ? pending - 1 : 0};
    auto rest = ids.subspan(chunk.size());
    const bool advance_mtp = !rest.empty() && speculate && m.has_mtp;
    const bool folded = rest.empty() && chunk.size() > MAXM;
    if (advance_mtp) m.step_prefill_with_mtp(chunk, rest.front());
#ifdef __OBJC__
    else if (folded && speculate && m.has_mtp)
      winners = step_tail_with_mtp(m, chunk, greedy, final_logits);
#endif
    else if (greedy && rest.empty() && final_logits) winners = m.step_greedy(chunk, true);
    else m.step(chunk, rest.empty() && final_logits, true);
    m.shortlist_add(chunk);
    // Folded logits and the sole pending hidden row both start at row zero.
    pending = advance_mtp ? 0 : folded ? 1 : uint32_t(chunk.size());
    history.insert(history.end(), chunk.begin(), chunk.end());
    return {chunk.size(), pending ? pending - 1 : 0};
  }

  // Also used for forced spans. Leave the final chunk's logits available.
  uint32_t feed(Rows ids, const std::atomic<bool>* cancel = nullptr) {
    if (ids.empty()) {
      if (greedy && pending) winners = m.restored_greedy();
      return 0;
    }
    uint32_t row = 0;
    while (!ids.empty()) {
      if (cancel && cancel->load()) break;
      auto r = feed_slice(ids, PFM, cancel);
      row = r.row;
      if (!r.consumed) break;
      ids = ids.subspan(r.consumed);
    }
    return row;
  }

  Tokens propose(uint32_t anchor, uint32_t limit, Rows allowed = {}) {
    match = 0;
    clipped = gated = false;
    Tokens v{anchor};
    if (!verifying()) return v;
    const uint32_t room = std::min({limit, MAXM - 1, m.cap - m.pos - 1});
    // A singleton mask supplies a legal proposal without running any
    // draft heads. Still sample both target rows under their own controls.
    if (room && allowed.size() == 1) {
      catch_up(anchor, 0);
      v.push_back(allowed.front());
      return v;
    }
    if (policy.enabled) policy.prepare(m.pos);
    if (room && history.size() > lookup.N) {
      lookup.sync(history);
      std::array<uint32_t, SuffixLookup::LONG_MATCH> tail;
      const auto cap = lookup_only ? SuffixLookup::LONG_MATCH : SuffixLookup::MAXLEN;
      auto n = std::min<size_t>(history.size(), cap-1);
      std::copy_n(history.end()-n, n, tail.begin());
      tail[n] = anchor;
      auto hit = lookup.find(history, Rows(tail).first(n+1), std::min(room, lookup_span), cap);
      // With MTP, require a full draft before the current trigram.
      if (hit.prop_len && (lookup_only || !m.has_mtp || history.size()-hit.p >= mtp_depth + lookup.N - 1) &&
          policy.use_lookup(hit.match_len, hit.prop_len, pending)) {
        match = hit.match_len;
        clipped = hit.clipped;
        auto start = history.begin() + hit.p;
        v.insert(v.end(), start, start + hit.prop_len);
        ++lookup_rounds;
        lookup_tokens += hit.prop_len;
        // Advance only committed MTP keys/values before step overwrites hidden.
        if (!lookup_only) catch_up(anchor, 0);
        return v;
      }
    }
    if (lookup_only) return v; // A miss consumes only the anchor.
    auto depth = policy.enabled && room ? policy.choose(m.pos, pending) : mtp_depth;
    clipped = room < depth;
    // Never extend a clipped round, a lookup, an AR probe or an explicit depth.
    gated = fourth_margin > 0 && room >= MAX_MTP_DEPTH &&
            depth == (policy.enabled ? MAX_MTP_DEPTH : MTP_DEPTH);
    auto drafts = gated ? catch_up(anchor, MAX_MTP_DEPTH, fourth_margin)
                       : catch_up(anchor, std::min(room, depth));
    if (gated) {
      ++gate_trials;
      gate_drafts += drafts.size() == MAX_MTP_DEPTH;
    }
    v.insert(v.end(), drafts.begin(), drafts.end());
    return v;
  }

  // Sample each target row exactly once, in absolute position order.
  // A forced span interrupts verification after the last committed input.
  struct AlwaysSample { bool operator()(uint32_t) const { return true; } };
  struct NoFlush { void operator()() const {} };
  template<class Sample, class Emit, class Before = AlwaysSample, class Flush = NoFlush>
  bool round(uint32_t& anchor, uint32_t limit, Sample sample, Emit emit,
             const std::atomic<bool>* cancel = nullptr, Before before = {}, Rows allowed = {}, Flush flush = {}) {
    using Clock = std::chrono::steady_clock;
    using Ms = std::chrono::duration<double, std::milli>;
    const auto begin = Clock::now();
    const uint32_t shifted = pending;
    auto v = propose(anchor, limit, allowed);
    const bool singleton = allowed.size() == 1 && v.size() > 1;
    // Cancellation discards the whole request. The next Decoder resets the slot.
    if (cancel && cancel->load()) return true;
    const uint32_t start = m.pos, span = uint32_t(v.size()-1);
    // A known impossible first draft cannot yield a second target sample.
    bool blocked = span && !allowed.empty() &&
                   std::find(allowed.begin(), allowed.end(), v[1]) == allowed.end();
    if (blocked) { v.resize(1); ++blocked_rounds; }
    if (singleton) ++singleton_rounds;
    const uint32_t verify_m = uint32_t(v.size());
    const auto drafted = Clock::now();
    if (v.size() > 1) m.save();
    if (greedy) winners = m.step_greedy(v);
    else m.step(v);
    const auto verified = Clock::now();
    ++rounds;
    verify_passes += v.size() > 1;
    proposed += span;
    if (!match && !singleton) {
      ++by_depth[span];
      if (span) ++policy.mtp_rounds;
      else ++policy.ar_rounds;
    }
    uint32_t keep = 0;
    bool stop = false, interrupted = false;
    do {
      if (cancel && cancel->load()) return true;
      bool ready = before(keep);
      if (cancel && cancel->load()) return true;
      if (!ready) {
        ++keep;
        interrupted = true;
        break;
      }
      anchor = sample(keep, start + keep + 1);
      ++keep;
      stop = emit(anchor);
      if (stop || keep == v.size() || anchor != v[keep]) break;
      ++accepted;
    } while (true);
    const uint32_t acc_this = keep - 1;
    const uint32_t reached_this = (stop || interrupted) ? acc_this : std::min<uint32_t>(uint32_t(v.size() - 1), keep);
    if (match) {
      lookup_proposed += span;
      lookup_reached += reached_this;
      lookup_acc += acc_this;
    } else if (!singleton && !blocked) {
      for (uint32_t d = 1; d <= span && d <= MAX_MTP_DEPTH; ++d) ++mtp_prop[d];
      for (uint32_t d = 1; d <= reached_this && d <= MAX_MTP_DEPTH; ++d) ++mtp_reach[d];
      for (uint32_t d = 1; d <= acc_this && d <= MAX_MTP_DEPTH; ++d) ++mtp_acc[d];
    }
    flush(); // Deliver accepted tokens before any rollback replay.
    auto committed = Rows(v).first(keep);
    const auto sampled = Clock::now();
    if (keep < v.size()) {
      if (m.select_prefix(keep)) ++prefix_selections;
      else {
        m.restore();
        m.step(committed, false);
        ++replays;
      }
    }
    const double draft = Ms(drafted-begin).count(), verify = Ms(verified-drafted).count();
    const auto recovered = Clock::now();
    const double recovery = Ms(recovered-sampled).count();
    draft_ms += draft;
    verify_ms += verify;
    if (verify_m <= MAXM) { verify_ms_by_m[verify_m] += verify; ++verify_cnt_by_m[verify_m]; }
    if (!match && !singleton && span <= MAX_MTP_DEPTH) {
      draft_ms_by_k[span] += draft;
      ++draft_cnt_by_k[span];
    }
    if (keep < v.size()) replay_ms += recovery;
    if (match) policy.lookup_accepted += keep-1;
    else if (gated && keep == MAX_MTP_DEPTH+1) ++gate_accepted;
    if (policy.enabled && !singleton && !stop && !interrupted && !clipped && limit && shifted <= MAXM) {
      const double ms = Ms(recovered-begin).count();
      if (match) policy.observe_lookup(match, span, keep-1, ms);
      else policy.observe(start, shifted, gated ? MAX_MTP_DEPTH : span, keep-1, ms);
    }
    m.shortlist_add(committed);
    pending = keep;
    history.insert(history.end(), committed.begin(), committed.end());
    return stop;
  }
};
#endif

// Paged scheduling helpers shared with the CPU regression tests.
// Call both queue helpers under the inbox lock. Send terminal packets after unlocking.
static bool queued_cancelled(const auto& queue) {
  return std::any_of(queue.begin(), queue.end(), [](const auto& q) { return q->cancel.load(); });
}

static void take_cancelled(auto& queue, auto& cancelled) {
  std::erase_if(queue, [&](const auto& q) {
    if (!q->cancel) return false;
    cancelled.push_back(q);
    return true;
  });
}

static bool finite_winner(const float* logits, uint32_t winner) {
  return winner < VOCAB && std::isfinite(logits[winner]);
}

// A coalesced MTP follower needs the last hidden row with its shifted label
// still pending, even when explicit lanes leave the branch cache disabled.
constexpr bool finalize_prefill_slice(bool branch_cache, bool coalesce, bool speculative, bool late, bool fork) {
  return (branch_cache && (late || fork)) || (coalesce && speculative && fork);
}

static size_t shared_prompt_boundary(const auto& ids, const auto& peer, bool boundary_logits) {
  const size_t lim = std::min(ids.size(), peer.size());
  size_t k = 0;
  while (k < lim && ids[k] == peer[k]) ++k;
  // With cached logits an exact hit needs no extra forward for the last token.
  if (!boundary_logits && k && k == ids.size()) --k;
  return k;
}

// Requests are immutable after admission, so a shared prefix length only
// changes when a lane is assigned a different request. Weak references make
// lane reuse invalidate the entry without an explicit clear.
template<class Req>
class SharedBoundaryCache {
  struct Entry {
    std::weak_ptr<Req> a, b;
    size_t len = 0;
    bool ready = false;
  };
  size_t lanes;
  std::vector<Entry> entries;
 public:
  explicit SharedBoundaryCache(size_t n) : lanes(n), entries(n * n) {}
  size_t get(size_t i, size_t j, const std::shared_ptr<Req>& a,
             const std::shared_ptr<Req>& b, bool boundary_logits) {
    if (i == j || i >= lanes || j >= lanes || !a || !b) return 0;
    auto& e = entries[i * lanes + j];
    if (e.ready && e.a.lock() == a && e.b.lock() == b) return e.len;
    e.len = shared_prompt_boundary(a->ids, b->ids, boundary_logits);
    e.a = a;
    e.b = b;
    e.ready = true;
    return e.len;
  }
};

static void rebuild_shortlist(auto& model, const auto& lanes) {
  model.shortlist_reset();
  for (const auto& lane : lanes)
    if (lane.occupied) model.shortlist_add(lane.dec->history);
}

enum class PagedSpec { Off, Lookup, Mtp };

static PagedSpec paged_spec(bool requested, bool constrained, bool lookup_only,
                            uint32_t lane, uint32_t draft_lanes, bool batch, bool busy) {
  if (!requested || constrained) return PagedSpec::Off;
  if (lookup_only || !draft_lanes) return lane == 0 ? PagedSpec::Lookup : PagedSpec::Off;
  if (lane >= draft_lanes || (!batch && (busy || lane != 0))) return PagedSpec::Off;
  return PagedSpec::Mtp;
}
