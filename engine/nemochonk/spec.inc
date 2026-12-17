// The anchor has been sampled and emitted but has not entered the target.
// pending counts target hidden rows whose shifted labels are now known,
// except for the last label (the next anchor).
struct Decoder {
  Model& m;
  bool speculate;
  Tokens history;
  dankattn::lookup::Lookup lookup;
  uint32_t pending = 0, rounds = 0, accepted = 0, proposed = 0;

  Decoder(Model& model, bool spec) : m(model), speculate(spec) { m.reset(); }

  uint32_t catch_up(uint32_t anchor, bool predict) {
    if (!pending || !speculate || !m.has_mtp) return 0;
    Tokens shifted(history.end() - pending + 1, history.end());
    shifted.push_back(anchor);
    pending = 0;
    return m.draft(shifted, false, predict);
  }

  // Also used for forced spans. Leave the final chunk's logits available.
  uint32_t feed(Rows ids, const std::atomic<bool>* cancel = nullptr) {
    while (!ids.empty()) {
      if (cancel && cancel->load()) break;
      size_t lim = ids.size() > MAXM ? std::min<size_t>(PFM, ids.size() - 1) : ids.size();
      auto chunk = ids.first(lim);
      catch_up(chunk.front(), false);
      if (cancel && cancel->load()) break;
      ids = ids.subspan(chunk.size());
      m.step(chunk, ids.empty(), true);
      pending = uint32_t(chunk.size());
      history.insert(history.end(), chunk.begin(), chunk.end());
    }
    return pending ? pending - 1 : 0;
  }

  Tokens propose(uint32_t anchor, uint32_t limit) {
    Tokens v{anchor};
    if (!speculate) return v;
    uint32_t depth = std::min({limit, MTP_DEPTH, m.cap - m.pos - 1});
    if (m.has_mtp) {
      uint32_t t = catch_up(anchor, depth > 0);
      // Keep only the shifted target prefix. Subsequent depths append
      // temporary rows using the previous depth's normalized output.
      uint32_t committed = m.mtp_pos;
      for (uint32_t i = 0; i < depth; ++i) {
        v.push_back(t);
        if (i + 1 < depth) t = m.draft(Rows(&v.back(), 1), true, true);
      }
      m.mtp_pos = committed;
    } else if (depth) {
      lookup.sync(history, false);
      Tokens tail(history.end() - std::min<size_t>(history.size(), lookup.MAXLEN), history.end());
      tail.push_back(anchor);
      uint32_t len;
      auto p = lookup.find(history, tail, &len);
      while (p < history.size() && v.size() <= depth) v.push_back(history[p++]);
    }
    return v;
  }

  // Sample each target row exactly once, in absolute position order.
  // A mismatch becomes the next anchor. Replay only the committed prefix
  // from the pre-verify state so rejected rows cannot leak into the GDP.
  template<class Sample, class Emit>
  bool round(uint32_t& anchor, uint32_t limit, Sample sample, Emit emit,
             const std::atomic<bool>* cancel = nullptr) {
    auto v = propose(anchor, limit);
    // Cancellation discards the whole request. The next Decoder resets the slot.
    if (cancel && cancel->load()) return true;
    const uint32_t start = m.pos;
    if (v.size() > 1) m.save();
    m.step(v);
    ++rounds;
    proposed += uint32_t(v.size() - 1);
    uint32_t keep = 0;
    bool stop = false;
    do {
      if (cancel && cancel->load()) return true;
      anchor = sample(keep, start + keep + 1);
      ++keep;
      stop = emit(anchor);
      if (stop || keep == v.size() || anchor != v[keep]) break;
      ++accepted;
    } while (true);
    auto committed = Rows(v).first(keep);
    if (keep < v.size()) {
      m.restore();
      m.step(committed, false);
    }
    pending = keep;
    history.insert(history.end(), committed.begin(), committed.end());
    return stop;
  }
};
