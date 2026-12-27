// The HTTP supervisor negotiates this optional record. END and the native
// pipe protocol stay unchanged for all other readers.
static void report_timing(const dankattn::sched::Req& q, std::chrono::steady_clock::time_point start,
                          const Decoder& dec) {
  static const bool enabled = std::getenv("_DANKATTN_NC_REPORT") && nc_opt_in("DANKATTN_NC_TIMINGS");
  if (!enabled) return;
  const float queue = std::chrono::duration<float, std::milli>(start - q.arrived).count();
  const uint32_t h[] = {q.rid, 0xFFFFFFF3u, dec.proposed, dec.verify_passes, dec.verified_tokens};
  fwrite(h, sizeof(h), 1, stdout);
  fwrite(&queue, sizeof(queue), 1, stdout);
}

// One active slot, with an independent packet reader for OPCX and masks.
static void request(Model& m, dankattn::sched::Inbox& in, dankattn::sched::Req& q,
                    dankattn::GpuSampler& sampler) {
  using namespace dankattn;
  auto start = std::chrono::steady_clock::now();
#ifdef __OBJC__
  const auto capacity = m.full_capacity();
  // A malformed request hasn't selected a lineage to invalidate yet.
  bool selected = false;
#else
  // The synchronous CPU decoder has one fixed slot.
  const auto capacity = m.cap;
  bool selected = true;
#endif
  auto error = [&](const std::string& reason) {
    if (selected) m.discard_prompt();
    proto::send_err(q.rid, reason);
    in.forget(q.rid);
  };
  auto bad = proto::bad_token_ids(q, VOCAB);
  if (!bad.empty()) return error(bad);
  if (q.ids.empty() || q.ids.size() >= capacity) return error("prompt outside context capacity");

  bool constrained = q.flags & 64u, thinking = q.flags & 4u;
  bool spec = (q.flags & 1u) && (!constrained || nc_opt_in("DANKATTN_NC_CONSTRAINED"));
  // Flag 128 requests token logprobs even when top_logprobs is zero.
  const bool gpu_greedy = q.temp <= 0.0f && !constrained && !(q.flags & 128u) &&
      q.rep_pen == 1.0f && q.pres_pen == 0.0f && q.freq_pen == 0.0f && q.logit_bias.empty();
  const uint32_t max_new = std::min(q.max_new, capacity - uint32_t(q.ids.size()));
#ifdef __OBJC__
  if (!m.set_lane_lora(0, q.lora_id, uint32_t(q.ids.size()))) return error("invalid adapter slot");
  m.select_lineage(q.ids,spec && !nc_opt_in("DANKATTN_NC_LOOKUP_ONLY"),max_new,q.imgs.empty());
  selected = true;
#endif
  Decoder dec(m, spec, gpu_greedy, q.imgs.empty() ? Rows(q.ids) : Rows{});
  const uint32_t reused = m.pos;
  bad = m.images(q.ids, q.imgs, &q.cancel);
  if (!bad.empty()) return error(bad);
  uint32_t row = dec.feed(Rows(q.ids).subspan(reused), &q.cancel);
  if (!q.cancel && q.imgs.empty()) m.save_prompt(q.ids, dec.pending, dec.speculate);
  double pms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  uint32_t count = 0, thoughts = 0, anchor = 0;
  Rows forced_tail;
  Tokens mask;
  auto sample = [&](uint32_t r, uint32_t pos) {
    if (gpu_greedy) {
      const auto winner = dec.winners[r];
#ifndef __OBJC__
      // The CPU decoder can synthesize winners without allocating logits.
      if (m.scores.empty()) return winner;
#endif
      if (finite_winner(m.row(r), winner)) return winner;
    }
    float lp;
    std::vector<std::pair<uint32_t, float>> tops;
    auto t = sched::sample_row_exact(q, sampler, m.C, m.logits, size_t(r)*VOCAB*4, VOCAB,
        constrained ? &mask : nullptr, .005f, pos, lp, tops, &m.gpu);
    if (!q.cancel && (q.flags & 128u) && !sched::is_stop_token(EOS, q, t))
      proto::send_logprob(q.rid, t, lp, tops);
    return t;
  };
  auto emit = [&](uint32_t t, bool flush_now = true) {
    if (q.cancel || sched::is_stop_token(EOS, q, t)) return true;
    if (q.flags & 256u) q.seen_counts[t]++;
    if (thinking) {
      if (t == (q.think_end ? q.think_end : THINK_END)) thinking = false;
      else ++thoughts;
    }
    proto::put(q.rid, t, flush_now);
    return ++count >= max_new;
  };

  // Read exactly one control for each committed position. OPFF replaces
  // sampling there, including in the middle of an accepted draft run.
  bool jump = false, closed = false, invalid = false;
  auto control = [&] {
    if (!constrained) return true;
    do {
      if (!in.pop_ctrl(q.rid, q.cancel, jump, mask) || q.cancel) {
        closed = true;
        return false;
      }
    } while (jump && mask.empty());
    invalid = std::any_of(mask.begin(), mask.end(), [](uint32_t t){ return t >= VOCAB; });
    return !jump && !invalid;
  };
  bool have_anchor = false;
  while (!q.cancel && count < max_new) {
    bool force = thinking && thoughts >= q.budget && !q.force.empty();
    control();
    if (closed) break;
    if (invalid) return error(jump ? "invalid jump token" : "invalid mask");
    if (have_anchor && !force && !jump && (!constrained || dec.verifying())) {
      auto room = max_new - count - 1;
      if (thinking && thoughts < q.budget) room = std::min(room, q.budget - thoughts - 1);
      auto before = [&](uint32_t r) { return !r || control(); };
      // Grammar controls depend on immediate delivery of each token.
      const bool batch = dec.verifying() && !constrained && !(q.flags & 128u);
      const auto prior = count;
      auto emit_round = [&](uint32_t t) { return emit(t, !batch); };
      auto flush = [&] { if (batch && count != prior) fflush(stdout); };
      const auto passes = dec.verify_passes;
      const bool stopped = dec.round(anchor, room, sample, emit_round, &q.cancel, before, mask, flush);
      if (dec.verify_passes > passes) dec.verified_tokens += count - prior;
      if (stopped || closed) break;
      if (invalid) return error(jump ? "invalid jump token" : "invalid mask");
      if (!jump) continue;
      have_anchor = false; // interrupted round already committed its input
    }
    if (have_anchor) {
      row = dec.feed(Rows(&anchor, 1), &q.cancel);
      if (q.cancel) break;
      have_anchor = false;
    }
    if (force || jump) {
      if (force) thinking = false;
      const auto& span = force ? q.force : mask;
      const auto prior = count;
      bool stop = false;
      for (auto t : span) {
        if (emit(t)) { stop = true; break; }
      }
      if (stop) {
        forced_tail=Rows(span).first(count - prior);
        break;
      }
      if (!span.empty()) row = dec.feed(span, &q.cancel);
      continue;
    }
    anchor = sample(row, m.pos);
    if (emit(anchor)) break;
    have_anchor = true;
  }
#ifdef __OBJC__
  if (!q.cancel && !closed && !invalid && q.imgs.empty() && !m.lineages.empty() && count && m.cache_generated_rows(0)) {
    // EOS is never emitted. On a length stop the final anchor (or the
    // emitted prefix of a forced span) still needs to enter the target.
    const size_t end=q.ids.size()+count;
    if (!forced_tail.empty()) dec.feed(forced_tail,&q.cancel);
    else if (dec.history.size()+1==end) dec.feed(Rows(&anchor,1),&q.cancel);
    if (!q.cancel && dec.history.size()==end)
      m.save_assistant(dec.history,dec.pending,dec.speculate);
  }
#endif
  if (q.cancel || closed || invalid) m.discard_prompt();
  report_timing(q, start, dec);
  sched::finish_request(in, q, reused, count, dec.verifying() ? dec.rounds : 0, dec.accepted,
                        count >= max_new, pms, start, FAMILY, "slot", 0);
}

#ifdef __OBJC__
// Cooperative multi-lane scheduler (DANKATTN_NC_LANES > 1):
// - Preserves solo MTP fast path on lane 0 when only 1 request is active.
// - Batches 2..L ready AR decode lanes into a single m.step_lanes() GPU pass.
// - Interleaves chunked prefill slices (DANKATTN_NC_PF_SLICE under contention, PFM when solo).
// - Uses nonblocking try_pop_ctrl() so constrained lanes never stall sibling lanes.
static int serve_multilane(Model& m, dankattn::sched::Inbox& in, dankattn::GpuSampler& sampler,
                           SharedPageBudget<MAXM>& budget) {
  using namespace dankattn;
  using Clock = std::chrono::steady_clock;
  const uint32_t nlanes = m.lane_count();
  const bool automatic = !std::getenv("DANKATTN_NC_LANES");
  const bool checkpoints = m.prompt_slots() != 0;
  const bool boundary_logits = env_b_alias("DANKATTN_NC_BOUNDARY_LOGITS", nullptr, true);
  const bool branch_cache = checkpoints && env_b_alias("DANKATTN_NC_BRANCH_CACHE", nullptr, automatic);
  const size_t late_min = size_t(std::clamp(
      dankattn::env_i_alias("DANKATTN_NC_LATE_MIN", nullptr, 8192), 128, int(MAX_CTX)));
  SharedBoundaryCache<sched::Req> shared_boundary_cache(nlanes);
  const unsigned decode_quanta = std::clamp(
      dankattn::env_i_alias("DANKATTN_NC_DECODE_QUANTA", nullptr, automatic ? 3 : 1), 1, 16);
  unsigned decode_credit = 0;
  const size_t pf_slice = size_t(std::clamp(dankattn::env_i_alias("DANKATTN_NC_PF_SLICE", nullptr, automatic ? 1024 : 256), 64, int(PFM)));
  const size_t pf_tail = std::getenv("DANKATTN_NC_PF_SLICE") ? 0 : (automatic ? NC_PAGE_SIZE : MAXM + 1);
  const uint32_t lane_spec_max_b = uint32_t(std::clamp(
      dankattn::env_i_alias("DANKATTN_NC_LANE_SPEC_MAX_B", nullptr, automatic ? 4 : 2), 0, int(m.spec_lane_limit())));
  const uint32_t depth_limit = uint32_t(std::clamp(
      dankattn::env_i_alias("DANKATTN_NC_LANE_DEPTH", nullptr, 1), 1, 4));
  const bool adaptive = env_b_alias("DANKATTN_NC_LANE_ADAPTIVE", nullptr, automatic);
  // Group fallback and deeper batched proposals lost to depth-1 batches in the
  // 2026-12-19 lane study. Both stay available behind their switches.
  const bool group_pause = nc_opt_in("DANKATTN_NC_LANE_GROUP_PAUSE");
  const uint32_t group_depth = uint32_t(std::clamp(
      dankattn::env_i_alias("DANKATTN_NC_LANE_GROUP_DEPTH", nullptr, 1), 1, int(depth_limit)));
  // Lanes that cannot draft (constrained, no draft state, near a limit) join the
  // speculative verify pass at width 1 instead of forcing one plain pass for all.
  const bool riders_on = dankattn::env_i_alias("DANKATTN_NC_LANE_RIDERS", nullptr, 1) != 0;
  // Opt-in fairness for constrained lanes. Their next mask usually arrives
  // within a few hundred microseconds; stepping siblings without it skips that
  // lane's turn. Waiting speeds the constrained lane but slows its siblings.
  const int mask_wait_us = std::clamp(
      dankattn::env_i_alias("DANKATTN_NC_MASK_WAIT_US", nullptr, 0), 0, 50000);
  const bool coalesce_on = checkpoints && env_b_alias("DANKATTN_NC_COALESCE", nullptr, false);
  const unsigned active_cap = unsigned(std::clamp(
      dankattn::env_i_alias("DANKATTN_NC_ADMIT_MAX", nullptr, int(nlanes)), 1, int(nlanes)));
  AdmissionCap cap{
      active_cap,
      unsigned(std::clamp(
          dankattn::env_i_alias("DANKATTN_NC_ADMIT_PREFILLS", nullptr, int(active_cap)),
          1, int(active_cap))),
      env_b_alias("DANKATTN_NC_ADMIT_ADAPTIVE", nullptr, false),
      checkpoints && env_b_alias("DANKATTN_NC_ADMIT_PREFIX", nullptr, false)
  };
  PrefixCoalesce<MAXM> coalesce;
  uint64_t next_generation = 1;
  uint64_t next_order = 1;
  auto lane_limit = [&](size_t b) { return b >= 2 ? group_depth : depth_limit; };
  LaneCosts costs;
  BatchProgress progress;
  bool prefer_ar = false;
  size_t spec_rr = 0;
  const uint32_t primary_cap = m.lane_capacity(0);

  struct ActiveLane {
    uint32_t lane = 0;
    uint64_t generation = 0;
    uint64_t order = 0;
    bool occupied = false;
    sched::ReqP q;
    std::unique_ptr<Decoder> dec;
    size_t prompt_off = 0, prefill_origin = 0, planned_fork = 0;
    uint64_t checked_revision = 0;
    uint32_t max_new = 0, count = 0, thoughts = 0, anchor = 0, row = 0, reused = 0, adapter = 0;
    bool constrained = false, thinking = false, spec = false, gpu_greedy = false;
    bool prefilling = false, have_anchor = false;
    bool ctrl_ready = false, waiting_ctrl = false, jump = false, invalid = false, closed = false;
    bool has_saved_logits = false;
    uint32_t saved_greedy = 0;
    bool has_saved_greedy = false;
    std::vector<float> saved_logits;
    Tokens mask;
    Clock::time_point start;
    LanePolicy policy;
    bool deferred = false, blocked = false;
    unsigned skipped = 0;
    double pms = 0;
  };
  std::vector<ActiveLane> lanes(nlanes);
  for (uint32_t i = 0; i < nlanes; ++i) lanes[i].lane = i;

  const bool admit_shared = checkpoints && env_b_alias("DANKATTN_NC_ADMIT_SHARED", nullptr, true);
  auto reserve = [&](uint32_t lane, const sched::Req& q, uint32_t count, size_t span,
                     std::span<const PageRef> shared = {}) {
    const size_t max_new = std::min<size_t>(q.max_new, primary_cap - q.ids.size());
    auto pages = [&](size_t out) {
      return uint32_t((q.ids.size() + out + NC_PAGE_SIZE - 1) / NC_PAGE_SIZE);
    };
    const auto grant = pages(std::min(max_new, count + span));
    if (!shared.empty()) return budget.reserve_shared(lane, grant, pages(max_new), shared);
    // Growth keeps the committed identities and the grant high-water mark.
    return budget.reserve(lane, grant, pages(max_new));
  };

  // Same bound the plain path uses before deferring another hidden row.
  auto spec_max_ok = [&](const ActiveLane& L) {
    return lane_spec_max_b >= 2 && L.lane < m.spec_lane_limit() && L.dec->pending < PFM - 1;
  };
  auto snapshot = [&](ActiveLane& L) {
    if (L.dec->speculate && L.dec->pending && m.has_mtp)
      m.capture_lane_hidden(L.lane, 0, L.dec->pending);
  };
  auto compact = [&](ActiveLane& L) {
    if (!L.deferred) return;
    m.set_active_lane(L.lane);
    m.compact_lane_hidden(L.dec->history, L.dec->pending);
    L.dec->pending = 1;
    L.deferred = false;
  };
  auto restore = [&](ActiveLane& L) {
    compact(L);
    if (L.dec->speculate && L.dec->pending && m.has_mtp)
      m.restore_lane_hidden(L.dec->pending);
  };

  bool lane_released = false, shortlist_dirty = false;
  // Only drafting reads the shortlist. Coalesce all retirements since the
  // previous draft, including forced spans that finish before joint decode.
  auto refresh_shortlist = [&] {
    if (!shortlist_dirty) return;
    rebuild_shortlist(m, lanes);
    shortlist_dirty = false;
  };
  auto release_lane = [&](ActiveLane& L) {
    if (coalesce_on) coalesce.retire({L.lane, L.generation});
    m.release_lane_pages(L.lane);
    budget.release(L.lane);
    L.occupied = false;
    L.generation = 0;
    L.order = 0;
    L.q.reset();
    L.dec.reset();
    shortlist_dirty = true;
    L.mask.clear();
    L.saved_logits.clear();
    L.has_saved_logits = false;
    L.has_saved_greedy = false;
    L.prefilling = L.have_anchor = L.ctrl_ready = L.waiting_ctrl = L.jump = L.invalid = L.closed = false;
  };

  // resume_prompt replaces the previous pins, even on a miss. Before any
  // cold allocation, replace the entire proposal with the actual mount (an
  // empty set is a private reservation). Neither admission nor a waiting
  // follower has emitted anything, so a failed replacement can safely retry.
  auto commit_mount = [&](ActiveLane& L, size_t queue_index) {
    if (!admit_shared || budget.commit_shared(L.lane,
        m.pinned_shared_pages(L.spec && m.last_resumed_spec()))) return true;
    auto q = L.q;
    release_lane(L);
    std::lock_guard lock(in.mu);
    in.queue.insert(in.queue.begin() + ptrdiff_t(queue_index), q);
    return false;
  };
  auto publish_prompt = [&](ActiveLane& L, Rows ids, bool logits) {
    const uint32_t pending = L.dec->speculate ? L.dec->pending : 1u;
    m.save_prompt(ids, pending, L.dec->speculate, logits);
    // Publication can only extend the lane's immutable prefix. Register the
    // leader before a new arrival or a coalesced follower tries to share it.
    if (admit_shared && !budget.commit_shared(L.lane, m.pinned_shared_pages(L.dec->speculate)))
      mtl::die("invalid paged checkpoint publication");
  };
  auto finish_lane = [&](ActiveLane& L, const std::string& err = {}) {
    if (!L.occupied) return;
    if (!err.empty()) {
      proto::send_err(L.q->rid, err);
      in.forget(L.q->rid);
    } else {
      if (!L.q->cancel && !L.closed && !L.invalid && checkpoints && L.q->imgs.empty() && L.dec &&
          L.dec->history.size() == m.lane_pos(L.lane) && L.dec->history.size() > L.q->ids.size() &&
          m.cache_generated_rows(L.lane) &&
          (!L.dec->speculate || !m.has_mtp || m.has_lane_hidden(L.lane, L.dec->pending))) {
        // Save assistant-end Radix checkpoint so follow-up turns skip re-prefilling generated output.
        m.set_active_lane(L.lane);
        restore(L);
        publish_prompt(L, L.dec->history, false);
      }
      if (L.dec) report_timing(*L.q, L.start, *L.dec);
      sched::finish_request(in, *L.q, L.reused, L.count, L.dec ? L.dec->rounds : 0,
                            L.dec ? L.dec->accepted : 0, L.count >= L.max_new, L.pms, L.start,
                            FAMILY, "lane", int(L.lane));
    }
    release_lane(L);
    lane_released = true;
  };

  auto emit_tok = [&](ActiveLane& L, uint32_t t, bool flush_now = true) -> bool {
    auto& q = *L.q;
    if (q.cancel || sched::is_stop_token(EOS, q, t)) return true;
    if (q.flags & 256u) q.seen_counts[t]++;
    if (L.thinking) {
      if (t == (q.think_end ? q.think_end : THINK_END)) L.thinking = false;
      else ++L.thoughts;
    }
    proto::put(q.rid, t, flush_now);
    return ++L.count >= L.max_new;
  };

  auto sample_live_row = [&](ActiveLane& L, uint32_t r, uint32_t pos, bool use_winner, uint32_t winner) -> uint32_t {
    auto& q = *L.q;
    if (L.gpu_greedy && use_winner) {
      if (finite_winner(m.row(r), winner)) return winner;
    }
    if (!L.constrained && !(q.flags & (128u | 256u)) && q.temp > 0 && q.top_p == 1 &&
        !q.top_k && q.min_p > 0 && q.min_p <= 1) {
      const auto t = sample_min_p<VOCAB>(m.row(r), q.temp, q.min_p, q.seed, pos);
      if (t != UINT32_MAX) return t;
    }
    float lp;
    std::vector<std::pair<uint32_t, float>> tops;
    auto t = sched::sample_row_exact(q, sampler, m.C, m.logits, size_t(r) * VOCAB * 4, VOCAB,
        L.constrained ? &L.mask : nullptr, .005f, pos, lp, tops, &m.gpu);
    if (!q.cancel && (q.flags & 128u) && !sched::is_stop_token(EOS, q, t))
      proto::send_logprob(q.rid, t, lp, tops);
    return t;
  };

  auto sample_saved_logits = [&](ActiveLane& L, uint32_t pos) -> uint32_t {
    auto& q = *L.q;
    if (L.gpu_greedy && L.has_saved_greedy) {
      if (finite_winner(L.saved_logits.data(), L.saved_greedy)) return L.saved_greedy;
    }
    memcpy(m.logits.contents, L.saved_logits.data(), size_t(VOCAB) * sizeof(float));
    float lp;
    std::vector<std::pair<uint32_t, float>> tops;
    auto t = sched::sample_row_exact(q, sampler, m.C, m.logits, 0, VOCAB,
        L.constrained ? &L.mask : nullptr, .005f, pos, lp, tops, &m.gpu);
    if (!q.cancel && (q.flags & 128u) && !sched::is_stop_token(EOS, q, t))
      proto::send_logprob(q.rid, t, lp, tops);
    return t;
  };

  auto poll_ctrl = [&](ActiveLane& L) {
    if (!L.constrained || L.ctrl_ready || L.closed || L.invalid) return;
    for (;;) {
      int st = in.try_pop_ctrl(L.q->rid, L.q->cancel, L.jump, L.mask);
      if (st < 0) { L.closed = true; L.waiting_ctrl = false; return; }
      if (st == 0) { L.waiting_ctrl = true; return; }
      if (L.jump && L.mask.empty()) continue;
      L.invalid = std::any_of(L.mask.begin(), L.mask.end(), [](uint32_t t){ return t >= VOCAB; });
      L.ctrl_ready = true;
      L.waiting_ctrl = false;
      return;
    }
  };

  std::weak_ptr<sched::Req> validated_waiter;
  bool warned_constrained = false;
  auto drain_cancelled = [&] {
    std::vector<sched::ReqP> cancelled;
    {
      std::lock_guard lock(in.mu);
      take_cancelled(in.queue, cancelled);
    }
    for (const auto& q : cancelled) {
      if (validated_waiter.lock() == q) validated_waiter.reset();
      proto::send_end(q->rid, 0, uint32_t(q->ids.size()), 0, 0, 0, 0, 0, 0);
      in.forget(q->rid);
    }
  };
  auto admit = [&]() {
    size_t scan_idx = 0;
    bool primary_waiting = false;
    bool retry_fifo = false;
    while (std::any_of(lanes.begin(), lanes.end(), [](const auto& lane) { return !lane.occupied; })) {
      unsigned busy = 0, filling = 0;
      for (const auto& L : lanes) {
        busy += L.occupied ? 1u : 0u;
        filling += (L.occupied && L.prefilling) ? 1u : 0u;
      }
      const bool cap_ok = cap.allow(busy, filling, budget.physical_pages(), budget.capacity);

      sched::ReqP q;
      {
        std::lock_guard lock(in.mu);
        if (scan_idx >= in.queue.size()) return scan_idx;
        q = in.queue[scan_idx];
      }
      if (q->cancel) return scan_idx; // Raced the drain. Retry on the next tick.
      if (!cap_ok) {
        // Keep ADMIT_PREFILLS focused on distinct cold prefixes: allow a
        // follower through if there is a free active lane slot and it shares
        // a canonical prefix with an already-prefilling text lane.
        bool allow_follower = false;
        if (coalesce_on && !cap.slow() && busy < cap.lanes && q->imgs.empty() && !q->ids.empty()) {
          for (const auto& L : lanes) {
            if (!L.occupied || !L.prefilling || L.q->cancel || !L.q->imgs.empty()) continue;
            if (L.adapter == m.prompt_adapter(q->lora_id) &&
                canonical_shared_boundary(L.q->ids, q->ids, PFM, 128, L.reused) > L.prompt_off) {
              allow_follower = true;
              break;
            }
          }
        }
        if (!allow_follower) return SIZE_MAX;
      }
      // Optional bounded warm-prefix preference among the first 4 FIFO eligible text requests.
      size_t pick_idx = scan_idx;
      size_t pick_offset = 0;
      if (cap_ok && cap.priority && !retry_fifo && q->imgs.empty() && !q->ids.empty()) {
        std::vector<sched::ReqP> cands;
        {
          std::lock_guard lock(in.mu);
          for (size_t i = scan_idx; i < in.queue.size() && cands.size() < 4; ++i) {
            const auto& cand = in.queue[i];
            if (cand->cancel || !cand->imgs.empty() || cand->ids.empty() || cand->ids.size() >= primary_cap) break;
            cands.push_back(cand);
          }
        }
        if (cands.size() > 1) {
          bool any_occ_tmp = false;
          for (const auto& L : lanes) if (L.occupied) { any_occ_tmp = true; break; }
          int probe_lane = !any_occ_tmp ? 0 : -1;
          if (probe_lane < 0) {
            for (uint32_t i = 1; i < nlanes; ++i)
              if (!lanes[i].occupied) { probe_lane = int(i); break; }
            if (probe_lane < 0 && !lanes[0].occupied) probe_lane = 0;
          }
          if (probe_lane >= 0) {
            const bool aged = Clock::now() - cands[0]->arrived >= std::chrono::milliseconds(250);
            pick_offset = cap.pick(cands.size(), aged, [&](size_t i) {
              const auto& r = *cands[i];
              const auto mode = paged_spec((r.flags & 1u) != 0, (r.flags & 64u) != 0,
                                           nc_opt_in("DANKATTN_NC_LOOKUP_ONLY"),
                                           uint32_t(probe_lane), m.spec_lane_limit(),
                                           lane_spec_max_b >= 2, any_occ_tmp);
              return m.radix_match_len(r.ids, mode == PagedSpec::Mtp, r.lora_id) >= 128;
            });
            if (pick_offset > 0) {
              pick_idx = scan_idx + pick_offset;
              q = cands[pick_offset];
            }
          }
        }
      }
      retry_fifo = false;
      // The reader only appends. Requests are immutable apart from cancellation.
      auto bad = validated_waiter.lock() == q ? std::string{} : proto::bad_token_ids(*q, VOCAB);
      if (!bad.empty() || q->ids.empty() || q->ids.size() >= primary_cap ||
          std::any_of(q->force.begin(), q->force.end(), [](uint32_t t){ return t >= VOCAB; })) {
        {
          std::lock_guard lock(in.mu);
          if (pick_idx < in.queue.size() && in.queue[pick_idx] == q)
            in.queue.erase(in.queue.begin() + ptrdiff_t(pick_idx));
        }
        proto::send_err(q->rid, !bad.empty() ? bad :
                        (q->ids.empty() || q->ids.size() >= primary_cap) ? "prompt outside context capacity"
                                                                           : "invalid forced token");
        in.forget(q->rid);
        continue;
      }
      bool any_occupied = false;
      for (const auto& L : lanes) if (L.occupied) { any_occupied = true; break; }
      // All paged lanes have the full logical context. Only images require
      // lane zero. Clip requested output identically to the single-slot path.
      int chosen = -1;
      if (!any_occupied || (!q->imgs.empty() && !lanes[0].occupied)) chosen = 0;
      else if (q->imgs.empty()) {
        for (uint32_t i = 1; i < nlanes; ++i) {
          if (!lanes[i].occupied) { chosen = int(i); break; }
        }
        if (chosen < 0 && !primary_waiting && !lanes[0].occupied) chosen = 0;
      }
      if (chosen < 0) {
        primary_waiting = true;
        ++scan_idx;
        continue;
      }
      // Keep admission FIFO under memory pressure. Retrying every queued
      // million-token prompt on every decode iteration can itself stall decode.
      const bool requested = (q->flags & 1u) != 0;
      const bool constrained = (q->flags & 64u) != 0;
      const auto mode = paged_spec(requested, constrained, nc_opt_in("DANKATTN_NC_LOOKUP_ONLY"),
                                   uint32_t(chosen), m.spec_lane_limit(), lane_spec_max_b >= 2, any_occupied);
      const auto shared = admit_shared && q->imgs.empty()
          ? m.radix_shared_pages(q->ids, mode == PagedSpec::Mtp, q->lora_id) : std::vector<PageRef>{};
      if (!reserve(uint32_t(chosen), *q, 0, MAXM, shared)) {
        if (pick_offset > 0) {
          // Retry the head through normal validation and lane selection. No
          // request state or validation result can cross the failed grant.
          retry_fifo = true;
          continue;
        }
        validated_waiter = q;
        // Retry after scheduler progress, including a new shared publication.
        return SIZE_MAX;
      }
      {
        std::lock_guard lock(in.mu);
        if (pick_idx >= in.queue.size() || in.queue[pick_idx] != q) {
          budget.release(uint32_t(chosen));
          scan_idx = 0;
          continue;
        }
        in.queue.erase(in.queue.begin() + ptrdiff_t(pick_idx));
      }
      validated_waiter.reset();
      auto& L = lanes[uint32_t(chosen)];
      L.occupied = true;
      L.generation = next_generation++;
      L.order = next_order++;
      L.q = q;
      L.start = Clock::now();
      L.pms = 0;
      L.policy = {};
      L.skipped = 0;
      L.checked_revision = m.radix_revision();
      L.blocked = false;
      L.deferred = false;
      L.count = L.thoughts = L.anchor = L.row = L.reused = 0;
      L.constrained = constrained;
      L.thinking = (q->flags & 4u) != 0;
      L.gpu_greedy = q->temp <= 0.0f && !L.constrained && !(q->flags & 128u) &&
          q->rep_pen == 1.0f && q->pres_pen == 0.0f && q->freq_pen == 0.0f && q->logit_bias.empty();
      const uint32_t lcap = m.lane_capacity(L.lane);
      L.max_new = std::min(q->max_new, lcap - uint32_t(q->ids.size()));
      if (requested && L.constrained && !warned_constrained && nc_opt_in("DANKATTN_NC_CONSTRAINED")) {
        fprintf(stderr, "nemochonk paged verification lacks mask support, falling back to AR "
                        "for constrained requests despite DANKATTN_NC_CONSTRAINED=1\n");
        warned_constrained = true;
      }
      L.have_anchor = L.ctrl_ready = L.waiting_ctrl = L.jump = L.invalid = L.closed = false;
      L.has_saved_logits = L.has_saved_greedy = false;
      L.mask.clear();

      m.set_active_lane(L.lane);
#ifdef __OBJC__
      if (!m.set_lane_lora(L.lane, q->lora_id, uint32_t(q->ids.size()))) {
        finish_lane(L, "invalid adapter slot");
        continue;
      }
      L.adapter = m.prompt_adapter(q->lora_id);
#endif
      L.dec = std::make_unique<Decoder>(m, mode == PagedSpec::Mtp, L.gpu_greedy,
          q->imgs.empty() ? Rows(q->ids) : Rows{}, mode == PagedSpec::Lookup);
      L.spec = L.dec->speculate; // Radix mounts must use the same cache mode as Decoder.
      if (!commit_mount(L, pick_idx)) return SIZE_MAX;
      cap.committed(pick_offset);
      if (!m.pos && !L.spec && q->imgs.empty()) {
        const uint32_t forked = m.fork_shared_prefix(L.lane, q->ids);
        if (forked) {
          L.dec->history.assign(q->ids.begin(), q->ids.begin() + forked);
          m.shortlist_add(L.dec->history);
          L.dec->pending = 0;
          L.dec->speculate = false;
        }
      }
      if (m.pos && !m.last_resumed_spec()) {
        L.dec->speculate = false;
        if (m.pos < q->ids.size()) L.dec->pending = 0;
      }
      if (m.pos) snapshot(L);
      L.reused = m.pos;
      L.prompt_off = L.prefill_origin = m.pos;
      L.planned_fork = 0;
      if (!q->imgs.empty()) {
        auto img_err = m.images(q->ids, q->imgs, &q->cancel);
        if (!img_err.empty()) { finish_lane(L, img_err); continue; }
      }
      L.prefilling = L.prompt_off < q->ids.size();
      if (!L.prefilling) {
        if (cap.adaptive && checkpoints && q->imgs.empty() && q->ids.size() >= 128)
          cap.observe(L.reused >= 128);
        L.row = L.dec->feed({}, &q->cancel);
        L.pms = std::chrono::duration<double, std::milli>(Clock::now() - L.start).count();
        L.saved_logits.assign(m.row(L.row), m.row(L.row + 1));
        L.has_saved_logits = true;
        if (L.gpu_greedy && !L.dec->winners.empty()) {
          L.saved_greedy = L.dec->winners[L.row];
          L.has_saved_greedy = true;
        }
      }
    }
    return SIZE_MAX; // All lanes occupied.
  };

  for (;;) @autoreleasepool {
    lane_released = false;
    drain_cancelled();
    const size_t scanned = admit();

    // Retire cancelled / finished / closed / invalid lanes.
    uint32_t active_count = 0, decoding_count = 0;
    for (auto& L : lanes) {
      if (!L.occupied) continue;
      if (L.q->cancel || L.count >= L.max_new) { finish_lane(L); continue; }
      if (!L.prefilling) poll_ctrl(L);
      if (L.closed) { finish_lane(L); continue; }
      if (L.invalid) { finish_lane(L, L.jump ? "invalid jump token" : "invalid mask"); continue; }
      ++active_count;
      if (!L.prefilling) {
        // Cover forced spans, OPFF and the largest possible verifier batch,
        // including positions later rejected. Paused lanes keep all state.
        const bool force = L.thinking && L.thoughts >= L.q->budget && !L.q->force.empty();
        const size_t span = force ? L.q->force.size() : L.jump ? L.mask.size() : MAXM;
        L.blocked = !reserve(L.lane, *L.q, L.count, span);
        if (!L.blocked) ++decoding_count;
      }
    }

    if (!active_count) {
      if (!in.wait_for_work()) break;
      continue;
    }

    if (mask_wait_us > 0) {
      bool waiting = false, others = false;
      for (const auto& L : lanes) {
        if (!L.occupied || L.prefilling || L.blocked) continue;
        (L.waiting_ctrl ? waiting : others) = true;
      }
      if (waiting && others) {
        {
          std::unique_lock lock(in.mu);
          in.cv.wait_for(lock, std::chrono::microseconds(mask_wait_us), [&] {
            if (in.closed || queued_cancelled(in.queue)) return true;
            for (const auto& L : lanes) {
              if (!L.occupied || L.prefilling || L.blocked || !L.waiting_ctrl) continue;
              if (L.q->cancel) return true;
              auto it = in.mask_q.find(L.q->rid);
              if (it == in.mask_q.end() || it->second.empty()) return false;
            }
            return true;
          });
        }
        bool retire = false;
        for (auto& L : lanes) {
          if (!L.occupied || L.prefilling || L.blocked || !L.waiting_ctrl) continue;
          L.waiting_ctrl = false;
          poll_ctrl(L);
          retire = retire || L.closed || L.invalid || L.jump;
        }
        if (retire) continue;
      }
    }

    bool did_work = false;

    // 1. Solo MTP or suffix verification on lane 0 when no other lane is active.
    if (active_count == 1 && lanes[0].occupied) {
      auto& L = lanes[0];
      const bool force = L.thinking && L.thoughts >= L.q->budget && !L.q->force.empty();
      if (!L.prefilling && !L.blocked && L.have_anchor && L.dec->verifying() && !L.constrained && !force && !L.jump) {
        m.set_active_lane(0);
        compact(L);
        if (L.dec->lookup_only || !m.has_mtp || m.mtp_pos + L.dec->pending == m.pos) {
          restore(L);
          auto room = L.max_new - L.count - 1;
          if (L.thinking && L.thoughts < L.q->budget) room = std::min(room, L.q->budget - L.thoughts - 1);
          auto sample = [&](uint32_t r, uint32_t pos) {
            return sample_live_row(L, r, pos, L.gpu_greedy && r < L.dec->winners.size(),
                                   L.gpu_greedy && r < L.dec->winners.size() ? L.dec->winners[r] : 0u);
          };
          const bool batch = !(L.q->flags & 128u);
          const auto prior = L.count;
          auto emit_round = [&](uint32_t t) { return emit_tok(L, t, !batch); };
          auto flush = [&] { if (batch && L.count != prior) fflush(stdout); };
          const auto passes = L.dec->verify_passes;
          refresh_shortlist();
          static const bool draft_gumbel = dankattn::env_u_alias("DANKATTN_NC_DRAFT_GUMBEL", nullptr, 1) == 1;
          const bool use_dg = draft_gumbel && !L.gpu_greedy && !L.constrained &&
              !(L.q->flags & (128u | 256u)) && L.q->temp > 0 && L.q->top_p == 1 &&
              !L.q->top_k && L.q->min_p > 0 && L.q->min_p <= 1;
          L.dec->draft_rng = use_dg ? DraftRng{true, L.q->temp, L.q->min_p, L.q->seed, 0} : DraftRng{};
          const bool round_done = L.dec->round(L.anchor, room, sample, emit_round, &L.q->cancel,
                                               Decoder::AlwaysSample{}, {}, flush);
          if (L.dec->verify_passes > passes) L.dec->verified_tokens += L.count - prior;
          snapshot(L);
          if (round_done) finish_lane(L);
          did_work = true;
          continue;
        }
      }
    }

    // 2. Complete initial post-prefill sample or forced/jump spans on ready lanes.
    for (auto& L : lanes) {
      if (!L.occupied || L.prefilling || L.blocked || L.waiting_ctrl) continue;
      const bool force = L.thinking && L.thoughts >= L.q->budget && !L.q->force.empty();
      if (force || L.jump) {
        m.set_active_lane(L.lane);
        restore(L);
        if (L.have_anchor) {
          L.dec->feed(Rows(&L.anchor, 1), &L.q->cancel);
          // A stop inside the forced span can immediately publish this anchor.
          if (!L.q->cancel) snapshot(L);
          L.have_anchor = false;
        }
        if (L.q->cancel) { finish_lane(L); continue; }
        if (force) L.thinking = false;
        const auto& span = force ? L.q->force : L.mask;
        bool stop = false;
        for (auto t : span) {
          if (emit_tok(L, t)) { stop = true; break; }
        }
        if (stop) { finish_lane(L); did_work = true; continue; }
        if (!span.empty()) {
          L.row = L.dec->feed(span, &L.q->cancel);
          if (L.q->cancel) { finish_lane(L); continue; }
          snapshot(L);
          L.saved_logits.assign(m.row(L.row), m.row(L.row + 1));
          L.has_saved_logits = true;
          if (L.gpu_greedy && !L.dec->winners.empty()) {
            L.saved_greedy = L.dec->winners[L.row];
            L.has_saved_greedy = true;
          }
        }
        L.ctrl_ready = L.jump = false;
        did_work = true;
        continue;
      }
      if (!L.have_anchor && L.has_saved_logits) {
        L.anchor = sample_saved_logits(L, m.lane_pos(L.lane));
        L.has_saved_logits = L.has_saved_greedy = false;
        L.ctrl_ready = false;
        if (emit_tok(L, L.anchor)) finish_lane(L);
        else L.have_anchor = true;
        did_work = true;
      }
    }

    // 3. Joint decode batch across ready decoding lanes:
    //    Partition into spec-eligible vs AR-only so one ineligible lane never poisons
    //    MTP on sibling lanes (and never permanently disables speculate across turns).
    std::vector<uint32_t> spec_ready, ar_ready, riders;
    for (auto& L : lanes) {
      if (!L.occupied || L.prefilling || L.blocked || !L.have_anchor || L.waiting_ctrl || L.q->cancel) continue;
      const bool force = L.thinking && L.thoughts >= L.q->budget && !L.q->force.empty();
      // Sampling saved logits above consumed the control for that position.
      // Wait for the next mask before stepping this anchor.
      if (force || L.jump || (L.constrained && !L.ctrl_ready)) continue;
      if (L.deferred && L.dec->pending >= std::min(128u, uint32_t(PFM))) compact(L);
      const bool lane_ok = (lane_spec_max_b >= 2) && m.has_mtp &&
                           L.lane < m.spec_lane_limit() && L.dec && L.dec->speculate &&
                           !L.constrained && L.dec->pending > 0 && (L.deferred || L.dec->pending <= MAXM) &&
                           L.count + 2 <= L.max_new &&
                           m.lane_pos(L.lane) + 2 < m.lane_capacity(L.lane) &&
                           (!L.thinking || L.thoughts + 2 <= L.q->budget);
      if (lane_ok) spec_ready.push_back(L.lane);
      else ar_ready.push_back(L.lane);
    }
    if (adaptive) {
      const auto ready = uint32_t(spec_ready.size()+ar_ready.size());
      const bool greedy = std::all_of(spec_ready.begin(), spec_ready.end(),
          [&](uint32_t i) { return lanes[i].gpu_greedy; });
      // Greedy riders slowed the constrained lane in the study; keep greedy batches as before.
      const bool ride = riders_on && !greedy;
      bool allow = (ride ? !spec_ready.empty() : ar_ready.empty()) &&
                   LanePolicy::batch_allowed(ready, lane_spec_max_b, greedy);
      if (group_pause && allow && ready >= 2 && ar_ready.empty()) {
        uint64_t ids[4]{};
        unsigned n = 0, remaining = 0;
        for (auto i : spec_ready) {
          const auto& L = lanes[i];
          ids[n++] = L.q->rid;
          remaining = std::max(remaining, L.max_new-L.count);
        }
        allow = progress.allow(ids, n, remaining);
      } else if (!(allow && ride)) {
        progress = {};
      }
      bool draft = false;
      for (auto i : spec_ready) {
        auto& L = lanes[i];
        L.policy.resize(ready);
        if (allow && L.policy.depth) draft = true;
      }
      // An oversized batch runs one wide AR pass. Splitting it into smaller
      // speculative groups would reread the weights and stall the other lanes.
      if (ride && draft && !ar_ready.empty()) {
        riders.swap(ar_ready);
      } else if (!draft || !ar_ready.empty()) {
        ar_ready.insert(ar_ready.end(), spec_ready.begin(), spec_ready.end());
        spec_ready.clear();
      }
    }
    const bool solo_side_spec = (active_count == 1 && ar_ready.empty() && spec_ready.size() == 1 && spec_ready[0] > 0);
    const bool spec_can_run = (spec_ready.size() >= 2) || solo_side_spec ||
                              (!riders.empty() && !spec_ready.empty());
    const bool run_spec_now = spec_can_run && (ar_ready.empty() || !prefer_ar);
    bool verified_batch = false;
    if (run_spec_now) {
      std::vector<uint32_t> batch_lanes;
      Tokens batch_tokens;
      bool batch_gpu_greedy = true;
      uint32_t total_pending = 0;
      const size_t nspec = spec_ready.size();
      const size_t start = spec_rr % nspec;
      uint32_t pending_rows = 0;
      for (auto i : spec_ready) {
        auto& L = lanes[i];
        if (!L.policy.depth) continue;
        compact(L);
        pending_rows += L.dec->pending;
      }
      if (pending_rows > MAXM) {
        for (auto i : spec_ready) {
          auto& L = lanes[i];
          if (L.policy.depth && L.dec->pending > 1) { L.deferred = true; compact(L); }
        }
      }
      for (size_t k = 0; k < nspec && batch_lanes.size() < std::min(lane_spec_max_b, MAXM/2); ++k) {
        const uint32_t li = spec_ready[(start + k) % nspec];
        auto& L = lanes[li];
        const uint32_t need = L.policy.depth ? L.dec->pending : 0;
        if (total_pending + need > MAXM) continue;
        batch_lanes.push_back(li);
        batch_tokens.push_back(L.anchor);
        batch_gpu_greedy = batch_gpu_greedy && L.gpu_greedy;
        total_pending += need;
      }
      spec_rr = (start + batch_lanes.size()) % nspec;
      // 0 = drafting lane, 1 = rider that drops draft state, 2 = rider that keeps it.
      std::vector<char> rider(batch_lanes.size(), 0);
      if (!riders.empty()) {
        if (batch_lanes.size() + riders.size() > std::min(lane_spec_max_b, MAXM/2) ||
            batch_lanes.size() != nspec) {
          // Does not fit: one wide plain pass for everyone, as before.
          ar_ready.insert(ar_ready.end(), riders.begin(), riders.end());
          batch_lanes.clear();
          rider.clear();
        } else {
          for (auto li : riders) {
            auto& L = lanes[li];
            batch_lanes.push_back(li);
            batch_tokens.push_back(L.anchor);
            batch_gpu_greedy = batch_gpu_greedy && L.gpu_greedy;
            const bool keep = L.dec->speculate && m.has_mtp && !L.constrained && L.dec->pending &&
                              spec_max_ok(L) && m.has_lane_hidden(L.lane, L.dec->pending);
            rider.push_back(keep ? 2 : 1);
          }
        }
        riders.clear();
      }
      if (batch_lanes.size() >= 2 || (solo_side_spec && batch_lanes.size() == 1)) {
        const size_t B = batch_lanes.size();
        uint32_t max_pos = 0;
        for (auto li : batch_lanes) max_pos = std::max(max_pos, m.lane_pos(li));
        const double baseline = costs.baseline(uint32_t(B), max_pos);
        std::vector<Tokens> shifted(B);
        Tokens widths(B, 1), limits(B, 0);
        for (size_t i = 0; i < B; ++i) {
          auto& L = lanes[batch_lanes[i]];
          if (!L.policy.depth || rider[i]) continue;
          const uint32_t pnd = L.dec->pending;
          shifted[i].assign(L.dec->history.end() - pnd + 1, L.dec->history.end());
          shifted[i].push_back(L.anchor);
          uint32_t room = std::min(L.max_new - L.count, m.lane_capacity(L.lane) - m.lane_pos(L.lane));
          if (L.thinking) room = std::min(room, L.q->budget - L.thoughts);
          limits[i] = std::min(room-1, adaptive ? std::min(L.policy.depth, lane_limit(B)) : depth_limit);
        }
        // Distribute the 16 verifier rows fairly. Each lane owns its anchor.
        size_t rows = B;
        for (uint32_t k = 1; k <= (adaptive ? lane_limit(B) : depth_limit); ++k)
          for (size_t i = 0; i < B && rows < MAXM; ++i)
            if (limits[i] >= k) { ++widths[i]; ++rows; }
        refresh_shortlist();
        static const bool batch_draft_gumbel = dankattn::env_u_alias("DANKATTN_NC_DRAFT_GUMBEL", nullptr, 1) == 1;
        std::vector<DraftRng> batch_rngs(B);
        if (batch_draft_gumbel) {
          for (size_t i = 0; i < B; ++i) {
            auto& L = lanes[batch_lanes[i]];
            if (widths[i] > 1 && !L.gpu_greedy && !L.constrained &&
                !(L.q->flags & (128u | 256u)) && L.q->temp > 0 && L.q->top_p == 1 &&
                !L.q->top_k && L.q->min_p > 0 && L.q->min_p <= 1) {
              batch_rngs[i] = DraftRng{true, L.q->temp, L.q->min_p, L.q->seed, m.lane_pos(L.lane) + 1};
            }
          }
        }
        auto begin = Clock::now();
        auto pairs = m.draft_lanes(batch_lanes, shifted, batch_tokens, widths, batch_rngs);
        auto winners = m.step_lanes_v2(batch_lanes, pairs, batch_gpu_greedy, widths);
        Tokens keeps(B, 0), done(B, 0);
        uint32_t offset = 0;
        for (size_t i = 0; i < B; ++i) {
          auto& L = lanes[batch_lanes[i]];
          const uint32_t pos0 = m.lane_pos(L.lane) + 1;
          L.dec->rounds += widths[i] > 1;
          L.dec->proposed += widths[i]-1;
          const auto prior = L.count;
          for (uint32_t j = 0; j < widths[i]; ++j) {
            const uint32_t row = offset + j;
            const bool fast = batch_gpu_greedy && row < winners.size();
            const auto t = sample_live_row(L, row, pos0+j, fast, fast ? winners[row] : 0u);
            L.dec->history.push_back(pairs[row]);
            ++keeps[i];
            L.anchor = t;
            done[i] = emit_tok(L, t, false);
            if (done[i] || j+1 == widths[i] || t != pairs[row+1]) break;
            ++L.dec->accepted;
          }
          if (widths[i] > 1) {
            ++L.dec->verify_passes;
            L.dec->verified_tokens += L.count - prior;
          }
          offset += widths[i];
          L.ctrl_ready = false;
        }
        fflush(stdout);
        // Commit every lane before finish_lane can release pages or restore scratch.
        m.commit_lanes_v2(batch_lanes, keeps, widths);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now()-begin).count();
        if (group_pause && adaptive && B >= 2 && B == nspec) {
          unsigned remaining = 0;
          for (auto li : batch_lanes) {
            const auto& L = lanes[li];
            remaining = std::max(remaining, L.max_new-L.count);
          }
          progress.observe(remaining, ms, baseline);
        }
        offset = 0;
        for (size_t i = 0; i < B; ++i) {
          auto& L = lanes[batch_lanes[i]];
          if (rider[i] == 1) {
            // Mirror the plain path for lanes that do not keep draft state.
            L.dec->pending = 0;
            L.dec->speculate = false;
            L.deferred = false;
            m.clear_lane_hidden(L.lane);
          } else if (widths[i] == 1) {
            ++L.dec->pending;
            L.deferred = true;
            L.policy.plain_step();
          } else {
            L.dec->pending = keeps[i];
            // A single plain lane would still wait for the drafts of its
            // siblings. Let group progress control fallback in sampled batches.
            if (adaptive && !done[i])
              L.policy.observe(widths[i]-1, keeps[i], ms, baseline, lane_limit(B), B == 1);
          }
          m.shortlist_add(Rows(pairs).subspan(offset, keeps[i]));
          offset += widths[i];
          if (done[i]) finish_lane(L);
        }
        verified_batch = true;
        prefer_ar = !ar_ready.empty();
        did_work = true;
      }
    }
    // Only hold back spec lanes when a runnable verifier yielded to AR.
    // Otherwise step everyone and defer draft rows in the common AR path.
    if (!verified_batch && (!spec_can_run || run_spec_now))
      ar_ready.insert(ar_ready.end(), spec_ready.begin(), spec_ready.end());
    if (!verified_batch && !ar_ready.empty()) {
      auto batch_lanes = std::move(ar_ready);
      Tokens batch_tokens;
      batch_tokens.reserve(batch_lanes.size());
      bool batch_gpu_greedy = true;
      for (uint32_t li : batch_lanes) {
        auto& L = lanes[li];
        batch_tokens.push_back(L.anchor);
        batch_gpu_greedy = batch_gpu_greedy && L.gpu_greedy;
      }
      uint32_t max_pos = 0;
      for (auto li : batch_lanes) max_pos = std::max(max_pos, m.lane_pos(li));
      const auto begin = Clock::now();
      auto winners = m.step_lanes(batch_lanes, batch_tokens, batch_gpu_greedy);
      m.shortlist_add(batch_tokens);
      // Collect every hidden row before a finishing sibling restores shared scratch.
      for (size_t i = 0; i < batch_lanes.size(); ++i) {
        auto& L = lanes[batch_lanes[i]];
        L.dec->history.push_back(batch_tokens[i]);
        if (lane_spec_max_b >= 2 && L.dec->speculate && m.has_mtp &&
            !L.constrained && L.dec->pending && m.has_lane_hidden(L.lane, L.dec->pending)) {
          m.defer_lane_hidden(L.lane, uint32_t(i));
          ++L.dec->pending;
          L.deferred = true;
          if (adaptive && !L.policy.depth) L.policy.plain_step();
        } else {
          L.dec->pending = 0;
          L.dec->speculate = false;
          L.deferred = false;
        }
      }
      Tokens done;
      for (size_t i = 0; i < batch_lanes.size(); ++i) {
        auto& L = lanes[batch_lanes[i]];
        uint32_t next_tok = sample_live_row(L, uint32_t(i), m.lane_pos(L.lane),
            batch_gpu_greedy && i < winners.size(), batch_gpu_greedy && i < winners.size() ? winners[i] : 0u);
        L.ctrl_ready = false;
        if (emit_tok(L, next_tok)) done.push_back(L.lane);
        else L.anchor = next_tok;
      }
      if (adaptive) costs.observe(uint32_t(batch_lanes.size()), max_pos,
          std::chrono::duration<double, std::milli>(Clock::now()-begin).count());
      for (auto li : done) finish_lane(lanes[li]);
      prefer_ar = false;
      did_work = true;
    }

    // 4. Reconcile in-flight prefix coalescing flights (when opted in).
    if (coalesce_on) {
      std::array<PrefixCoalesce<MAXM>::Candidate, MAXM> cc{};
      size_t nc = 0;
      for (const auto& L : lanes) {
        if (!L.occupied || !L.prefilling || L.q->cancel || !L.q->imgs.empty()) continue;
        if (nc >= MAXM) break;
        cc[nc++] = {
            {L.lane, L.generation},
            {1u, L.adapter, L.spec},
            Rows(L.q->ids),
            L.prompt_off,
            L.order,
            true
        };
      }
      coalesce.reconcile(std::span<const PrefixCoalesce<MAXM>::Candidate>(cc.data(), nc),
          [&](const PrefixCoalesce<MAXM>::Candidate& a, const PrefixCoalesce<MAXM>::Candidate& b) -> size_t {
            if (a.key.speculative != b.key.speculative) return 0;
            const size_t origin = lanes[a.ticket.lane].reused;
            if (origin != lanes[b.ticket.lane].reused) return 0;
            return canonical_shared_boundary(a.ids, b.ids, PFM, 128, origin);
          });
    }

    // 4b. Run one interleaved prefill slice on the lane with shortest remaining prefill (SRPF),
    //     tie-breaking by oldest start time so short incremental continuations never stall behind cold prefills.
    ActiveLane* pf_lane = nullptr;
    size_t pf_rem = SIZE_MAX;
    for (auto& L : lanes) {
      if (!L.occupied || !L.prefilling || L.q->cancel) continue;
      if (coalesce_on && coalesce.role({L.lane, L.generation}) == PrefixCoalesce<MAXM>::Role::Waiting)
        continue;
      // A waiting sibling may already share a warm ancestor. Upgrade only
      // before its first local slice, and scan once per checkpoint publication.
      if (L.q->imgs.empty() && L.prompt_off == L.reused && L.checked_revision != m.radix_revision()) {
        L.checked_revision = m.radix_revision();
        const size_t match = m.radix_match_len(L.q->ids, L.spec, L.q->lora_id);
        if (match >= 128 && match > L.prompt_off) {
          m.set_active_lane(L.lane);
          const uint32_t pnd = m.resume_prompt(L.q->ids, L.spec);
          if (!pnd) m.reset();
          if (!commit_mount(L, 0)) continue;
          if (!pnd) {
            // A failed private tail allocation also released the old mount.
            L.reused = L.prompt_off = L.prefill_origin = L.planned_fork = 0;
            L.dec->history.clear();
            L.dec->pending = 0;
            L.dec->speculate = L.spec;
          } else {
            const bool kept_spec = L.spec && m.last_resumed_spec();
            // Siblings split a single logical prefill. A newly finished
            // independent prompt instead starts a fresh continuation.
            if (m.pos != L.planned_fork) L.prefill_origin = m.pos;
            L.planned_fork = 0;
            L.reused = m.pos;
            L.prompt_off = m.pos;
            L.dec->history.assign(L.q->ids.begin(), L.q->ids.begin() + m.pos);
            L.dec->pending = (kept_spec || m.pos == L.q->ids.size()) ? pnd : 0u;
            L.dec->speculate = kept_spec;
            snapshot(L);
          }
        }
      }
      const size_t rem = L.q->ids.size() - L.prompt_off;
      // An exact mount left its logits in shared scratch. Consume them before
      // scanning another lane that could restore a different checkpoint.
      if (!rem) {
        pf_lane = &L;
        pf_rem = 0; // Discard the earlier candidate's length and its decode delay.
        break;
      }
      // Age ready prefills after four missed slices. Among overdue lanes
      // rotate by missed opportunities, then prefer a shorter continuation.
      const unsigned age = L.skipped >= 4 ? L.skipped : 0;
      const unsigned prior = pf_lane && pf_lane->skipped >= 4 ? pf_lane->skipped : 0;
      if (!pf_lane || age > prior || (age == prior &&
          (rem < pf_rem || (rem == pf_rem && L.start < pf_lane->start)))) {
        pf_lane = &L;
        pf_rem = rem;
      }
    }
    // Allow a bounded decode burst between long prefill slices. Never delay
    // a short continuation, an exact mount, or a prefill with no ready peers.
    const size_t consumed = pf_lane ? pf_lane->prompt_off - pf_lane->prefill_origin : 0;
    const size_t target = decoding_count ? pf_slice : PFM;
    const size_t pf_limit = prefill_slice(pf_rem, target, pf_tail, PFM, consumed);
    if (pf_lane && did_work && decoding_count && pf_rem != SIZE_MAX &&
        pf_rem > pf_limit && decode_credit) {
      --decode_credit;
      continue;
    }
    decode_credit = 0;
    if (pf_lane) {
      auto& L = *pf_lane;
      for (auto& peer : lanes)
        if (peer.occupied && peer.prefilling &&
            (!coalesce_on || coalesce.role({peer.lane, peer.generation}) != PrefixCoalesce<MAXM>::Role::Waiting))
          ++peer.skipped;
      L.skipped = 0;
      if (decoding_count && pf_rem != SIZE_MAX && pf_rem > pf_limit) decode_credit = decode_quanta - 1;
      size_t slice = pf_limit;
      // Single-flight swarm prefix detection: use PrefixCoalesce target when enabled,
      // otherwise keep existing pairwise boundary detection.
      size_t shared_boundary = 0;
      if (coalesce_on) {
        shared_boundary = coalesce.stop_at({L.lane, L.generation});
      } else if (checkpoints && L.q->imgs.empty() && (branch_cache || !L.dec->speculate)) {
        // A speculative slice without independent finalization already
        // consumed the next label. It cannot provide a fork to any sibling.
        const uint32_t li = uint32_t(&L - lanes.data());
        for (uint32_t oi = 0; oi < nlanes; ++oi) {
          auto& other = lanes[oi];
          if (oi == li || !other.occupied || !other.prefilling || L.adapter != other.adapter || !other.q->imgs.empty() ||
              other.prompt_off >= L.q->ids.size() || other.prefill_origin != L.prefill_origin) continue;
          const size_t common = shared_boundary_cache.get(li, oi, L.q, other.q, boundary_logits);
          const size_t k = common == L.q->ids.size() ? common :
              prefill_fork(common, std::min(L.q->ids.size(), other.q->ids.size()),
                           L.prefill_origin, L.prompt_off, PFM);
          if (k >= 128 && k > L.prompt_off) {
            if (!shared_boundary || k < shared_boundary) shared_boundary = k;
            // Work toward this sibling's own fork counts as progress. Aging
            // it here would split a long common prefix into duplicate prefills.
            if (other.prompt_off == other.reused && k > other.prompt_off) {
              if (k < L.q->ids.size()) other.planned_fork = k;
              if (branch_cache) other.skipped = 0;
            }
          }
        }
      }
      // Plan toward the fork before splitting. Clipping only the very last
      // launch can strand a verifier-sized fragment immediately before it.
      if (shared_boundary > L.prompt_off)
        slice = prefill_slice(shared_boundary - L.prompt_off, target, pf_tail, PFM, consumed);
      // A late sibling cannot use a full prompt checkpoint if its tail differs.
      // Keep one natural chunk boundary near the end of a cold suffix.
      const size_t end = L.prompt_off + slice;
      const size_t total = L.q->ids.size();
      const bool late = !shared_boundary && total - L.reused >= late_min &&
                        end < total && total - end <= slice;
      const bool fork = end == shared_boundary && end < total;
      const bool publish = L.q->imgs.empty() &&
                           finalize_prefill_slice(branch_cache, coalesce_on, L.dec->speculate, late, fork);
      // Late fork boundaries are only mounted as prefixes; skip their logits.
      const bool save_logits = boundary_logits && !late;
      m.set_active_lane(L.lane);
      restore(L);
      Rows suffix = Rows(L.q->ids).subspan(L.prompt_off);
      // Normal MTP prefill consumes the next token as a shifted label.
      // Finish this chunk independently so either sibling can supply it.
      if (publish) suffix = suffix.first(slice);
      auto res = L.dec->feed_slice(suffix, slice, &L.q->cancel, !publish || save_logits, !publish);
      L.prompt_off += res.consumed;
      if (L.q->cancel) {
        finish_lane(L);
      } else {
        if (L.q->imgs.empty() && L.prompt_off >= 128 && (L.prompt_off == shared_boundary || (publish && L.prompt_off == end)) &&
            L.prompt_off < L.q->ids.size()) {
          snapshot(L);
          // Only a completed, independently finalized slice has a valid output
          // row. Otherwise radix_match falls back to the longest strict ancestor.
          const bool finalized = publish && save_logits && res.consumed == suffix.size();
          publish_prompt(L, Rows(L.q->ids).first(L.prompt_off), finalized);
          if (coalesce_on) {
            coalesce.publish({L.lane, L.generation}, L.prompt_off,
                [&](PrefixCoalesce<MAXM>::Ticket, size_t) { return true; });
          }
        }
        if (L.prompt_off >= L.q->ids.size()) {
          L.prefilling = false;
          if (cap.adaptive && checkpoints && L.q->imgs.empty() && L.q->ids.size() >= 128)
            cap.observe(L.reused >= 128);
          L.row = res.row;
          snapshot(L);
          L.pms = std::chrono::duration<double, std::milli>(Clock::now() - L.start).count();
          if (checkpoints && L.q->imgs.empty()) {
            publish_prompt(L, L.q->ids, true);
            if (coalesce_on) {
              coalesce.publish({L.lane, L.generation}, L.prompt_off,
                  [&](PrefixCoalesce<MAXM>::Ticket, size_t) { return true; });
            }
          }
          poll_ctrl(L);
          if (L.closed) {
            finish_lane(L);
          } else if (L.invalid) {
            finish_lane(L, L.jump ? "invalid jump token" : "invalid mask");
          } else if (!L.waiting_ctrl && !L.jump) {
            L.anchor = sample_live_row(L, L.row, m.pos,
                L.gpu_greedy && L.row < L.dec->winners.size(),
                L.gpu_greedy && L.row < L.dec->winners.size() ? L.dec->winners[L.row] : 0u);
            L.ctrl_ready = false;
            if (emit_tok(L, L.anchor)) finish_lane(L);
            else L.have_anchor = true;
          } else {
            L.saved_logits.assign(m.row(L.row), m.row(L.row + 1));
            L.has_saved_logits = true;
            if (L.gpu_greedy && L.row < L.dec->winners.size()) {
              L.saved_greedy = L.dec->winners[L.row];
              L.has_saved_greedy = true;
            }
          }
        }
      }
      did_work = true;
    }

    if (!did_work && !lane_released) {
      std::unique_lock lock(in.mu);
      in.cv.wait_for(lock, std::chrono::milliseconds(5), [&] {
        // Only newly arrived work can use a spare lane. An image waiting
        // for lane zero or an unchanged full queue must not spin this loop.
        if (in.closed || in.queue.size() > scanned) return true;
        if (queued_cancelled(in.queue)) return true;
        for (const auto& L : lanes) {
          if (!L.occupied) continue;
          if (L.q->cancel) return true;
          if (L.waiting_ctrl) {
            auto it = in.mask_q.find(L.q->rid);
            if (it != in.mask_q.end() && !it->second.empty()) return true;
          }
        }
        return false;
      });
    }
  }
  return 0;
}
#endif

static int serve(Model& m) {
  dankattn::sched::Inbox in;
  dankattn::GpuSampler sampler;
  in.start_reader({.keep_images = true});
  // The HTTP supervisor opts in to receiving the allocated capacity.
  uint32_t ready_id = 0;
#ifdef __OBJC__
  if (std::getenv("_DANKATTN_NC_REPORT")) ready_id = m.lane_count();
#endif
  dankattn::proto::put(ready_id, dankattn::proto::READY, true);
#ifdef __OBJC__
  if (m.lane_count() > 1) {
    SharedPageBudget<MAXM> budget{m.pool_total_pages()};
    int rc = serve_multilane(m, in, sampler, budget);
    in.join();
    return rc;
  }
#endif
  while (in.wait_for_work()) @autoreleasepool {
    dankattn::sched::ReqP q;
    {
      std::lock_guard lock(in.mu);
      q = in.queue.front();
      in.queue.pop_front();
    }
    request(m, in, *q, sampler);
  }
  in.join();
  return 0;
}
