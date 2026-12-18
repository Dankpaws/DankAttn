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
  for (auto t : q.force) if (t >= VOCAB) return error("invalid forced token");

  bool constrained = q.flags & 64u, thinking = q.flags & 4u;
  bool spec = (q.flags & 1u) && (!constrained || nc_opt_in("DANKATTN_NC_CONSTRAINED"));
  // Flag 128 requests token logprobs even when top_logprobs is zero.
  const bool gpu_greedy = q.temp <= 0.0f && !constrained && !(q.flags & 128u) &&
      q.rep_pen == 1.0f && q.pres_pen == 0.0f && q.freq_pen == 0.0f && q.logit_bias.empty();
  const uint32_t max_new = std::min(q.max_new, capacity - uint32_t(q.ids.size()));
#ifdef __OBJC__
  m.select_lineage(q.ids,spec,max_new,q.imgs.empty());
  selected = true;
#endif
  Decoder dec(m, spec, gpu_greedy, q.imgs.empty() ? Rows(q.ids) : Rows{});
  const uint32_t reused = m.pos;
  bad = m.images(q.ids, q.imgs, &q.cancel);
  if (!bad.empty()) return error(bad);
  uint32_t row = dec.feed(Rows(q.ids).subspan(reused), &q.cancel);
  if (!q.cancel && q.imgs.empty()) m.save_prompt(q.ids, dec.pending, spec);
  double pms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  uint32_t count = 0, thoughts = 0, anchor = 0;
  Rows forced_tail;
  Tokens mask;
  auto sample = [&](uint32_t r, uint32_t pos) {
    if (gpu_greedy) {
      const auto winner = dec.winners[r];
      // nc_candidate ranks a leading NaN first, while sample_row_exact skips it.
      if (winner != 0 || !std::isnan(m.row(r)[0])) return winner;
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
    if (have_anchor && !force && !jump && (!constrained || dec.speculate)) {
      auto room = max_new - count - 1;
      if (thinking && thoughts < q.budget) room = std::min(room, q.budget - thoughts - 1);
      auto before = [&](uint32_t r) { return !r || control(); };
      // Grammar controls depend on immediate delivery of each token.
      const bool batch = dec.speculate && !constrained && !(q.flags & 128u);
      const auto prior = count;
      auto emit_round = [&](uint32_t t) { return emit(t, !batch); };
      auto flush = [&] { if (batch && count != prior) fflush(stdout); };
      if (dec.round(anchor, room, sample, emit_round, &q.cancel, before, mask, flush) || closed) break;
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
  if (!q.cancel && !closed && !invalid && q.imgs.empty() && !m.lineages.empty() && count) {
    // EOS is never emitted. On a length stop the final anchor (or the
    // emitted prefix of a forced span) still needs to enter the target.
    const size_t end=q.ids.size()+count;
    if (!forced_tail.empty()) dec.feed(forced_tail,&q.cancel);
    else if (dec.history.size()+1==end) dec.feed(Rows(&anchor,1),&q.cancel);
    if (!q.cancel && dec.history.size()==end)
      m.save_assistant(dec.history,dec.pending,spec);
  }
#endif
  if (q.cancel || closed || invalid) m.discard_prompt();
  sched::finish_request(in, q, reused, count, dec.speculate ? dec.rounds : 0, dec.accepted,
                        count >= max_new, pms, start, FAMILY, "slot", 0);
}

static int serve(Model& m) {
  dankattn::sched::Inbox in;
  dankattn::GpuSampler sampler;
  in.start_reader({.keep_images = true});
  dankattn::proto::put(0, dankattn::proto::READY, true);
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
