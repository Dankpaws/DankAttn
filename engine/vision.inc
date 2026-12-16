// ---------------------------------------------------------------- vision (Qwen4 VL)
// (included by model.mm, after step.inc)

namespace qwen {

void Model::pos3(uint32_t kv, uint32_t p[3]) const {
  int64_t delta = 0;  // text position - kv index after the spans passed so far
  for (const auto& s : vspans) {
    if (kv < s.kv0) break;
    if (kv < s.kv0 + s.n) {
      const uint32_t i = kv - s.kv0, t0 = uint32_t(int64_t(s.kv0) + delta);
      p[0] = t0;
      p[1] = t0 + i / s.wm;
      p[2] = t0 + i % s.wm;
      return;
    }
    delta += int64_t(std::max(s.hm, s.wm)) - int64_t(s.n);
  }
  p[0] = p[1] = p[2] = uint32_t(int64_t(kv) + delta);
}

size_t Model::set_vision(std::vector<VisSpan> sp) {
  if (!sp.empty() && !vision) mtl::die("set_vision: image spans but no vision tower");
  size_t div = SIZE_MAX;
  const size_t nm = std::min(sp.size(), vspans.size());
  size_t k = 0;
  while (k < nm && sp[k].kv0 == vspans[k].kv0 && sp[k].n == vspans[k].n && sp[k].hm == vspans[k].hm &&
         sp[k].wm == vspans[k].wm && sp[k].hash == vspans[k].hash)
    k++;
  if (k < sp.size()) div = std::min<size_t>(div, sp[k].kv0);
  if (k < vspans.size()) div = std::min<size_t>(div, vspans[k].kv0);
  if (div != SIZE_MAX) {
    // state at or past div saw another image (or none): its checkpoints are wrong for this request
    sync_copies();
    while (!ckpts.empty() && ckpts.back().pos > div) {
      recycle_ckpt(ckpts.back());
      ckpts.pop_back();
    }
    drain_df2_ckpt_drop();
  }
  vis_reuse_cap = div;
  vspans = std::move(sp);
  return div;
}

void Model::vis_release() {
  for (auto& s : vspans) {
    s.pix = nullptr;
    s.emb.reset();
  }
  vis_ms = 0;
}

void Model::vis_prepare(uint32_t p0, uint32_t M) {
  vis_rows = 0;
  if (vspans.empty()) return;
  uint32_t* map = (uint32_t*)vis_rowmap.contents;
  bool any = false;
  for (auto& s : vspans) {
    const uint32_t a = std::max(p0, s.kv0), b = std::min(p0 + M, s.kv0 + s.n);
    if (a >= b) continue;
    if (!vision) mtl::die("forward: image rows but no vision tower");
    if (!s.emb) {
      if (!s.pix) throw std::runtime_error("forward: image rows to prefill but the request carried no pixels for them");
      double ms = 0;
      std::string verr;
      auto f = vision->encode(s.pix, 1, 2 * s.hm, 2 * s.wm, &ms, /*still_frame=*/true, &verr);
      if (!verr.empty()) throw std::runtime_error(verr);
      vis_ms += ms;
      auto e = std::make_shared<std::vector<uint16_t>>(size_t(s.n) * H);
      for (size_t i = 0; i < e->size(); i++) {  // f32 -> bf16, round to nearest even (torch .to(bfloat16))
        uint32_t u;
        memcpy(&u, &f[i], 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        (*e)[i] = uint16_t(u >> 16);
      }
      s.emb = e;
    }
    if (!any) memset(map, 0, size_t(M) * 4);
    any = true;
    for (uint32_t kv = a; kv < b; kv++) {
      map[kv - p0] = 1;
      memcpy((uint16_t*)vis_step.contents + size_t(kv - p0) * H, s.emb->data() + size_t(kv - s.kv0) * H, size_t(H) * 2);
    }
  }
  if (any) vis_rows = M;
}

}  // namespace qwen
