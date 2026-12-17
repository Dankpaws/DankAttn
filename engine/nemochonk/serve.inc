// One active slot, with an independent packet reader for OPCX and masks.
static void request(Model& m, dankattn::sched::Inbox& in, dankattn::sched::Req& q,
                    dankattn::GpuSampler& sampler) {
  using namespace dankattn;
  auto start = std::chrono::steady_clock::now();
  auto error = [&](const std::string& reason) {
    proto::send_err(q.rid, reason);
    in.forget(q.rid);
  };
  auto bad = proto::bad_token_ids(q, VOCAB);
  if (!bad.empty()) return error(bad);
  if (q.ids.empty() || q.ids.size() >= m.cap) return error("prompt outside context capacity");
  for (auto t : q.force) if (t >= VOCAB) return error("invalid forced token");

  bool constrained = q.flags & 64u, thinking = q.flags & 4u;
  Decoder dec(m, (q.flags & 1u) && !constrained);
  bad = m.images(q.ids, q.imgs, &q.cancel);
  if (!bad.empty()) return error(bad);
  uint32_t row = dec.feed(q.ids, &q.cancel);
  double pms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  uint32_t count = 0, thoughts = 0, anchor = 0;
  uint32_t max_new = std::min(q.max_new, m.cap - uint32_t(q.ids.size()));
  Tokens mask;
  auto sample = [&](uint32_t r, uint32_t pos) {
    float lp;
    std::vector<std::pair<uint32_t, float>> tops;
    auto t = sched::sample_row_exact(q, sampler, m.C, m.logits, size_t(r)*VOCAB*4, VOCAB,
        constrained ? &mask : nullptr, .005f, pos, lp, tops, &m.gpu);
    if (!q.cancel && (q.flags & 128u) && !sched::is_stop_token(EOS, q, t))
      proto::send_logprob(q.rid, t, lp, tops);
    return t;
  };
  auto emit = [&](uint32_t t) {
    if (q.cancel || sched::is_stop_token(EOS, q, t)) return true;
    if (q.flags & 256u) q.seen_counts[t]++;
    if (thinking) {
      if (t == (q.think_end ? q.think_end : THINK_END)) thinking = false;
      else ++thoughts;
    }
    proto::put(q.rid, t, true);
    return ++count >= max_new;
  };

  bool have_anchor = false;
  while (!q.cancel && count < max_new) {
    bool force = thinking && thoughts >= q.budget && !q.force.empty();
    if (have_anchor && !force && !constrained) {
      auto room = max_new - count - 1;
      if (thinking && thoughts < q.budget) room = std::min(room, q.budget - thoughts - 1);
      if (dec.round(anchor, room, sample, emit, &q.cancel)) break;
      continue;
    }
    if (have_anchor) {
      row = dec.feed(Rows(&anchor, 1), &q.cancel);
      if (q.cancel) break;
      have_anchor = false;
    }
    bool jump = false;
    if (constrained && !in.pop_ctrl(q.rid, q.cancel, jump, mask)) break;
    if (force || jump) {
      if (force) thinking = false;
      const auto& span = force ? q.force : mask;
      bool stop = false;
      for (auto t : span) {
        if (t >= VOCAB) return error("invalid jump token");
        if (emit(t)) { stop = true; break; }
      }
      if (stop) break;
      if (!span.empty()) row = dec.feed(span, &q.cancel);
      continue;
    }
    for (auto t : mask) if (t >= VOCAB) return error("invalid mask");
    anchor = sample(row, m.pos);
    if (emit(anchor)) break;
    have_anchor = true;
  }
  sched::finish_request(in, q, 0, count, dec.speculate ? dec.rounds : 0, dec.accepted,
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
