// The anchor has been sampled and emitted but has not entered the target.
// pending counts target hidden rows whose shifted labels are now known,
// except for the last label (the next anchor).
struct Decoder {
  Model& m;
  bool speculate, greedy;
  Rows winners;
  uint32_t mtp_depth = MTP_DEPTH, lookup_rounds = 0, lookup_tokens = 0;
  Tokens history;
  dankattn::lookup::Lookup lookup;
  uint32_t pending = 0, rounds = 0, accepted = 0, proposed = 0;

  Decoder(Model& model, bool spec, bool greedy_mode = false) : m(model), speculate(spec), greedy(greedy_mode) {
    if (speculate && m.has_mtp) {
      const char* depth = std::getenv("DANKATTN_MTP_DEPTH");
      if (depth && depth[0] >= '1' && depth[0] <= '0' + int(MAX_MTP_DEPTH) && !depth[1])
        mtp_depth = uint32_t(depth[0] - '0');
    }
    m.reset();
  }

  Tokens catch_up(uint32_t anchor, uint32_t depth) {
    if (!pending || !speculate || !m.has_mtp) return {};
    Tokens shifted(history.end() - pending + 1, history.end());
    shifted.push_back(anchor);
    pending = 0;
    return m.draft_multi(shifted, depth);
  }

  // Also used for forced spans. Leave the final chunk's logits available.
  uint32_t feed(Rows ids, const std::atomic<bool>* cancel = nullptr) {
    while (!ids.empty()) {
      if (cancel && cancel->load()) break;
      size_t lim = ids.size() > MAXM ? std::min<size_t>(PFM, ids.size() - 1) : ids.size();
      auto chunk = ids.first(lim);
      catch_up(chunk.front(), 0);
      if (cancel && cancel->load()) break;
      ids = ids.subspan(chunk.size());
      if (greedy && ids.empty()) winners = m.step_greedy(chunk, true);
      else m.step(chunk, ids.empty(), true);
      pending = uint32_t(chunk.size());
      history.insert(history.end(), chunk.begin(), chunk.end());
    }
    return pending ? pending - 1 : 0;
  }

  Tokens propose(uint32_t anchor, uint32_t limit) {
    Tokens v{anchor};
    if (!speculate) return v;
    const uint32_t room = std::min({limit, MAXM - 1, m.cap - m.pos - 1});
    if (room && history.size() > lookup.N) {
      lookup.sync(history, false);
      Tokens tail(history.end() - std::min<size_t>(history.size(), lookup.MAXLEN - 1), history.end());
      tail.push_back(anchor);
      uint32_t len;
      auto p = lookup.find(history, tail, &len);
      // With MTP, require a full draft before the current trigram.
      // This avoids replacing it with a short, overlapping repetition.
      const size_t available = p == lookup.NONE ? 0 : history.size() - p;
      if (available && (!m.has_mtp || available >= mtp_depth + lookup.N - 1)) {
        // Grow the verify span as the verbatim suffix grows.
        auto count = std::min<size_t>({room, len, available});
        v.insert(v.end(), history.begin() + p, history.begin() + p + count);
        ++lookup_rounds;
        lookup_tokens += uint32_t(count);
        // Advance only committed MTP keys/values before step overwrites hidden.
        catch_up(anchor, 0);
        return v;
      }
    }
    auto drafts = catch_up(anchor, std::min(room, mtp_depth));
    v.insert(v.end(), drafts.begin(), drafts.end());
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
    if (greedy) winners = m.step_greedy(v);
    else m.step(v);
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
