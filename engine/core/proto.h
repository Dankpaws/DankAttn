// Shared OPUS/OPCX binary framing, request parser, and token-prefix helpers for DankAttn serve loops.
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dankattn::proto {

constexpr uint32_t MAGIC_REQ = 0x5355504Fu;       // 'OPUS'
constexpr uint32_t MAGIC_CANCEL = 0x5843504Fu;    // 'OPCX'
constexpr uint32_t MAGIC_MASK = 0x4B4D504Fu;      // 'OPMK' (constrained-decoding allowed token IDs)
constexpr uint32_t MAGIC_MASK_BITS = 0x424D504Fu; // 'OPMB' (rid, word count, little-endian bitset)
constexpr uint32_t MAGIC_FF = 0x4646504Fu;        // 'OPFF' (jump-forward forced token span)
constexpr uint32_t MAGIC_SPECMASK = 0x4D53504Fu;  // 'OPSM' (speculative verify allowed-token mask batch)
constexpr uint32_t MAGIC_OPBM = 0x4D42504Fu;      // 'OPBM' (batched tree grammar decisions)
constexpr uint32_t FLAG_THOUSAND_MINDS = 16384u;  // 0x4000, length-delimited tail on OPUS
constexpr uint32_t FLAG_LORA_ID = 32768u;         // 0x8000, trailing u32 adapter slot (0=base, 1..N=loaded LoRA)
constexpr uint32_t FLAG_MONGREL_KV = 65536u;      // 0x10000, length-delimited MongrelKV page tail on OPUS

constexpr uint32_t END = 0xFFFFFFFFu;
constexpr uint32_t ERR = 0xFFFFFFFEu;
constexpr uint32_t READY = 0xFFFFFFFDu;
constexpr uint32_t CAND_SEP = 0xFFFFFFFCu;
constexpr uint32_t LOGPROB = 0xFFFFFFFBu;
constexpr uint32_t SPEC_PROBE = 0xFFFFFFFAu;
constexpr uint32_t SPEC_ACCEPT = 0xFFFFFFF9u;
constexpr uint32_t BURST_STATS = 0xFFFFFFF8u;
constexpr uint32_t RESP_TREE_FRONTIER = 0xFFFFFFF6u;
constexpr uint32_t RESP_TREE_LEAF = 0xFFFFFFF5u;
constexpr uint32_t RESP_TREE_STATS = 0xFFFFFFF4u;
constexpr uint32_t MINDS_VERSION = 2u;
constexpr uint32_t MAX_MINDS_SEEDS = 4096u;

inline bool rd(void* p, size_t n, FILE* f = stdin) { return n == 0 || fread(p, 1, n, f) == n; }
inline bool wr(const void* p, size_t n, FILE* f = stdout) { return n == 0 || fwrite(p, 1, n, f) == n; }

inline void put(uint32_t rid, uint32_t word, bool flush_now = false) {
  uint32_t b[2] = {rid, word};
  fwrite(b, 4, 2, stdout);
  if (flush_now) fflush(stdout);
}

inline void send_err(uint32_t rid, const std::string& msg) {
  uint32_t b[3] = {rid, ERR, uint32_t(msg.size())};
  fwrite(b, 4, 3, stdout);
  if (!msg.empty()) fwrite(msg.data(), 1, msg.size(), stdout);
  fflush(stdout);
}

inline void send_end(uint32_t rid, uint32_t reused, uint32_t n_prompt, uint32_t n_gen,
                     uint32_t rounds, uint32_t accepted, uint32_t flags,
                     float prefill_ms, float wall_ms) {
  uint32_t h[8] = {rid, END, reused, n_prompt, n_gen, rounds, accepted, flags};
  float f[2] = {prefill_ms, wall_ms};
  fwrite(h, 4, 8, stdout);
  fwrite(f, 4, 2, stdout);
  fflush(stdout);
}

inline void send_logprob(uint32_t rid, uint32_t tok, float lp,
                         const std::vector<std::pair<uint32_t, float>>& tops) {
  struct { uint32_t rid, tag, tok; float lp; uint32_t n_top; } __attribute__((packed)) hdr{
      rid, LOGPROB, tok, lp, uint32_t(tops.size())};
  fwrite(&hdr, sizeof(hdr), 1, stdout);
  for (const auto& [tid, tlp] : tops) {
    struct { uint32_t id; float lp; } __attribute__((packed)) entry{tid, tlp};
    fwrite(&entry, sizeof(entry), 1, stdout);
  }
}

inline void send_spec_probe(uint32_t rid, const std::vector<uint32_t>& drafts) {
  uint32_t hdr[3] = {rid, SPEC_PROBE, uint32_t(drafts.size())};
  fwrite(hdr, 4, 3, stdout);
  if (!drafts.empty()) fwrite(drafts.data(), 4, drafts.size(), stdout);
  fflush(stdout);
}

inline void send_spec_accept(uint32_t rid, uint32_t count) {
  uint32_t hdr[3] = {rid, SPEC_ACCEPT, count};
  fwrite(hdr, 4, 3, stdout);
}

inline void send_burst_stats(uint32_t rid, uint32_t burst_tokens, uint32_t burst_chunks, uint32_t burst_rollbacks) {
  uint32_t hdr[5] = {rid, BURST_STATS, burst_tokens, burst_chunks, burst_rollbacks};
  fwrite(hdr, 4, 5, stdout);
}

// Accept the runner's GrammarQuery, MindLeaf and MindStats without importing Metal into this header.
// Only a frontier needs an immediate flush: the runner blocks for its OPBM reply.
template <class Query>
inline bool write_tree_frontier(uint32_t rid, uint32_t seq, const std::vector<Query>& queries, FILE* out = stdout) {
  if (queries.size() > MAX_MINDS_SEEDS) return false;
  const uint32_t n = uint32_t(queries.size());
  const uint32_t hdr[] = {rid, RESP_TREE_FRONTIER, 8u + 16u * n, seq, n};
  if (!wr(hdr, sizeof hdr, out)) return false;
  for (const auto& q : queries) {
    const uint32_t node[] = {q.node_id, q.parent_id, q.depth, q.incoming_token};
    if (!wr(node, sizeof node, out)) return false;
  }
  return fflush(out) == 0;
}

template <class Leaf>
inline bool write_tree_leaf(uint32_t rid, const Leaf& leaf, FILE* out = stdout, float sum_logprob = 0.0f) {
  const auto& tokens = leaf.tokens;
  const auto& seeds = leaf.seed_indices;
  constexpr uint32_t fixed_bytes = 20u;  // leaf id, reason, two counts, sum_logprob
  if (seeds.size() > MAX_MINDS_SEEDS || tokens.size() > (UINT32_MAX - fixed_bytes) / 4u - seeds.size()) return false;
  const uint32_t n = uint32_t(tokens.size()), k = uint32_t(seeds.size());
  const uint32_t hdr[] = {rid, RESP_TREE_LEAF, fixed_bytes + 4u * (n + k), leaf.leaf_id, leaf.finish_reason, n};
  return wr(hdr, sizeof hdr, out) && wr(tokens.data(), n * 4u, out) &&
         wr(&k, 4, out) && wr(seeds.data(), k * 4u, out) && wr(&sum_logprob, 4, out);
}

template <class Stats>
inline bool write_tree_stats(uint32_t rid, const Stats& s, FILE* out = stdout,
                             float root_entropy = 0.0f, float root_top1_prob = 0.0f,
                             uint32_t pruned_branches = 0, uint32_t early_exited = 0) {
  const uint32_t hdr[] = {rid, RESP_TREE_STATS, 84u, MINDS_VERSION, s.num_seeds};
  const uint64_t evals[] = {s.independent_evals, s.shared_evals, s.replay_evals};
  const uint32_t counts[] = {s.max_active_branches, s.distinct_leaves, s.state_copies, s.pool_slots_used};
  const float ms[] = {float(s.prefill_ms), float(s.decode_ms), float(s.sample_ms), float(s.copy_ms), float(s.wall_ms)};
  const float root[] = {root_entropy, root_top1_prob};
  const uint32_t pruning[] = {pruned_branches, early_exited};
  return wr(hdr, sizeof hdr, out) && wr(evals, sizeof evals, out) &&
         wr(counts, sizeof counts, out) && wr(ms, sizeof ms, out) &&
         wr(root, sizeof root, out) && wr(pruning, sizeof pruning, out);
}

struct MindsExt {
  uint32_t version = 0, options = 0, pool_slots = 0, batch_width = 0, prune_beam = 0;
  uint32_t prune_mode = 0;
  float confidence_threshold = 0.0f;
  std::vector<uint64_t> seeds;
};

struct MongrelKvExt {
  uint32_t pos_offset = 0;
  std::vector<uint8_t> payload;
};

struct OpbmControl {
  struct Node {
    uint32_t node_id = 0, mode = 0;
    std::vector<uint32_t> forced_ids, allowed_ids;
  };
  uint32_t rid = 0, seq = 0;
  std::vector<Node> nodes;
};

struct VisImg {
  uint32_t T = 0, h = 0, w = 0, tok_off = 0;
  uint64_t hash = 0;
  std::vector<uint16_t> pixels;  // bf16 [T * h * w * 768]
};

// Keep the packed representation alongside the control vector. Existing draft
// checks and the CPU sampler consume IDs. OPSM rows have distinct vectors.
struct PackedMask {
  const std::vector<uint32_t>* owner = nullptr;
  std::vector<uint32_t> words;

  bool upload(const std::vector<uint32_t>* ids, uint32_t* dst, size_t count) const {
    if (!ids || ids != owner || words.empty()) return false;
    const size_t n = std::min(count, words.size());
    std::memcpy(dst, words.data(), n * sizeof(uint32_t));
    std::fill(dst + n, dst + count, 0u);  // model vocabulary may be padded
    return true;
  }
};

struct Request {
  uint32_t rid = 0, max_new = 0, flags = 0;
  uint32_t grp0 = 0, grp1 = 0, grp2 = 0;  // flags & 2: (gid, gsize, gindex) or (fpr_lanes, fpr_quorum, fpr_opts)
  std::vector<std::vector<uint32_t>> fpr_suffixes;  // inkling2 mode == 2 per-lane section prompts
  std::vector<uint32_t> ids, stops, force;
  std::vector<VisImg> imgs;
  uint32_t budget = 0, think_end = 0;
  float temp = 0.0f, top_p = 1.0f, min_p = -1.0f;
  uint32_t top_k = 0;
  uint64_t seed = 0;
  uint32_t top_logprobs = 0;  // flags & 128: emit per-token logprobs + top_logprobs (0..20)
  float freq_pen = 0.0f, pres_pen = 0.0f, rep_pen = 1.0f;  // flags & 256: sampling penalties
  std::vector<std::pair<uint32_t, float>> logit_bias;      // flags & 256: per-token logit bias
  std::vector<uint32_t> prediction;                        // flags & 512: predicted/file buffer tokens (0xFFFFFFFF separates buffers)
  mutable std::unordered_map<uint32_t, uint32_t> seen_counts;  // incremental generated-token counts for penalties
  std::atomic<bool> cancel{false};
  std::chrono::steady_clock::time_point arrived = std::chrono::steady_clock::now();
  MindsExt minds;
  PackedMask packed_mask;
  uint32_t lora_id = 0xFFFFFFFFu;  // 0xFFFFFFFF = engine default, 0 = base, 1..N = named adapter slot
  MongrelKvExt mongrel_kv;

  // Only the consuming lane touches this flag. Report the failure at the
  // normal terminal write so the request never gets both ERR and END.
  mutable bool invalid_jump = false;
  bool accept_jump(const std::vector<uint32_t>& span, uint32_t vocab) const {
    if (std::any_of(span.begin(), span.end(), [vocab](uint32_t t) { return t >= vocab; }))
      invalid_jump = true;
    return !invalid_jump;
  }
};

inline void send_result(const Request& q, uint32_t reused, uint32_t n_gen, uint32_t rounds,
                        uint32_t accepted, bool length, float prefill_ms, float wall_ms) {
  if (q.invalid_jump) return send_err(q.rid, "jump-forward token outside the vocabulary");
  send_end(q.rid, reused, uint32_t(q.ids.size()), n_gen, rounds, accepted, length ? 1u : 0u, prefill_ms, wall_ms);
}

enum class PacketKind { Eof, Cancel, Request, Mask, FastForward, SpecMasks, Opbm };

struct ReadOpts {
  bool keep_images = false;         // true for vision-capable engines (hy4); false drains stream cleanly
  bool parse_fpr_suffixes = false;  // true for inkling2 (reads per-lane suffixes when (grp2 & 0xF) == 2)
  void (*on_opbm)(OpbmControl&&) = nullptr;  // handle tree controls directly on the shared Inbox reader
};

inline constexpr uint32_t PROTO_VERSION = 1u;

// Defensive wire-length caps against malformed/truncated packets before std::vector::resize().
inline constexpr uint32_t MAX_IDS = 4u << 20;        // 4M tokens
inline constexpr uint32_t MAX_STOPS = 4096u;
inline constexpr uint32_t MAX_FORCE = 4096u;
inline constexpr uint32_t MAX_FPR_LANES = 64u;
inline constexpr uint32_t MAX_IMGS = 256u;
inline constexpr size_t   MAX_NPIX = size_t(64u) << 20;  // 128 MB bf16 per image
inline constexpr uint32_t MAX_BIAS = 65536u;
inline constexpr uint32_t MAX_PRED = 262144u;
inline constexpr uint32_t MAX_MASK_IDS = 1u << 20;   // 1M vocab IDs
inline constexpr uint32_t MAX_SPEC_MASKS = 64u;
inline constexpr uint32_t MAX_OPBM_BYTES = 256u << 20;  // bound aggregate storage for a batched mask reply
inline constexpr uint32_t MAX_MONGREL_KV_BYTES = 256u << 20;  // 256 MiB ceiling matching MongrelKV spec

inline bool read_minds_ext(MindsExt& ext, FILE* in) {
  constexpr uint32_t v1_bytes = 24u, v2_bytes = 32u;  // fixed fields including n_seeds
  uint32_t bytes, h[5], n;
  if (!rd(&bytes, 4, in) || bytes < v1_bytes + 8u || bytes > v2_bytes + 8u * MAX_MINDS_SEEDS ||
      bytes % 8u || !rd(h, sizeof h, in)) return false;
  if (h[0] != 1u && h[0] != 2u) return false;
  ext.version = h[0];
  ext.options = h[1];
  ext.pool_slots = h[2];
  ext.batch_width = h[3];
  ext.prune_beam = h[4];
  if (ext.version == 2u) {
    if (!rd(&ext.prune_mode, 4, in) || ext.prune_mode > 2u ||
        !rd(&ext.confidence_threshold, 4, in) || !std::isfinite(ext.confidence_threshold) ||
        ext.confidence_threshold < 0.0f) return false;
  } else {
    ext.prune_mode = 0;
    ext.confidence_threshold = 0.0f;
  }
  const uint32_t fixed_bytes = ext.version == 2u ? v2_bytes : v1_bytes;
  if (!rd(&n, 4, in) || !n || n > MAX_MINDS_SEEDS || bytes != fixed_bytes + 8u * n) return false;
  ext.seeds.resize(n);
  return rd(ext.seeds.data(), n * 8u, in);
}

// Called after MAGIC_OPBM. Charge every count and array to the declared payload
// before reading it, so an invalid inner length cannot consume the next packet.
inline bool read_opbm(OpbmControl& ctrl, FILE* in = stdin) {
  uint32_t bytes, count;
  if (!rd(&ctrl.rid, 4, in) || !rd(&bytes, 4, in) || bytes < 8 || bytes % 4 || bytes > MAX_OPBM_BYTES ||
      !rd(&ctrl.seq, 4, in) || !rd(&count, 4, in)) return false;
  uint32_t words = bytes / 4 - 2;
  if (count > MAX_MINDS_SEEDS || count > words / 4) return false;
  auto ids = [&](std::vector<uint32_t>& v) {
    uint32_t n;
    if (!words || !rd(&n, 4, in) || n > MAX_MASK_IDS || n >= words) return false;
    words -= 1 + n;
    v.resize(n);
    return rd(v.data(), n * 4u, in);
  };
  ctrl.nodes.resize(count);
  for (auto& node : ctrl.nodes) {
    if (words < 4 || !rd(&node.node_id, 4, in) || !rd(&node.mode, 4, in) || node.mode > 2) return false;
    words -= 2;
    if (!ids(node.forced_ids) || !ids(node.allowed_ids)) return false;
  }
  return words == 0;
}

// Read the next OPUS, OPCX, OPMK, OPMB, OPFF, OPSM, or OPBM packet from `in`.
inline PacketKind read_packet(Request& out_req, uint32_t& out_ctrl_rid,
                              const ReadOpts& opts = {}, FILE* in = stdin,
                              std::vector<uint32_t>* out_mask_ids = nullptr,
                              std::vector<std::vector<uint32_t>>* out_spec_masks = nullptr,
                              OpbmControl* out_opbm = nullptr,
                              std::vector<uint32_t>* out_mask_words = nullptr) {
  if (out_mask_words) out_mask_words->clear();
  uint32_t magic = 0;
  for (;;) {
    if (!rd(&magic, 4, in)) return PacketKind::Eof;
    if (magic != MAGIC_OPBM) break;
    OpbmControl ctrl;
    if (!read_opbm(ctrl, in)) return PacketKind::Eof;
    if (opts.on_opbm) {
      opts.on_opbm(std::move(ctrl));
    } else if (out_opbm) {
      out_ctrl_rid = ctrl.rid;
      *out_opbm = std::move(ctrl);
      return PacketKind::Opbm;
    }
  }
  if (magic == MAGIC_CANCEL) {
    if (!rd(&out_ctrl_rid, 4, in)) return PacketKind::Eof;
    return PacketKind::Cancel;
  }
  if (magic == MAGIC_MASK || magic == MAGIC_MASK_BITS || magic == MAGIC_FF) {
    uint32_t mh[2];
    if (!rd(mh, 8, in)) return PacketKind::Eof;
    out_ctrl_rid = mh[0];
    const uint32_t n = mh[1];
    if (magic == MAGIC_MASK_BITS) {
      if (!n || n > MAX_MASK_IDS / 32u) return PacketKind::Eof;
      std::vector<uint32_t> words(n);
      if (!rd(words.data(), size_t(n) * 4u, in)) return PacketKind::Eof;
      size_t count = 0;
      for (auto w : words) count += __builtin_popcount(w);
      if (!count) return PacketKind::Eof;  // empty OPMK alone means unrestricted
      if (out_mask_ids) {
        out_mask_ids->clear();
        out_mask_ids->reserve(count);
        for (uint32_t i = 0; i < n; ++i)
          for (uint32_t w = words[i]; w; w &= w - 1)
            out_mask_ids->push_back(32u * i + __builtin_ctz(w));
      }
      if (out_mask_words) *out_mask_words = std::move(words);
      return PacketKind::Mask;
    }
    if (n > MAX_MASK_IDS) return PacketKind::Eof;
    if (out_mask_ids) {
      out_mask_ids->resize(n);
      if (!rd(out_mask_ids->data(), size_t(n) * 4u, in)) return PacketKind::Eof;
    } else if (n) {
      std::vector<uint32_t> skip(n);
      if (!rd(skip.data(), size_t(n) * 4u, in)) return PacketKind::Eof;
    }
    return magic == MAGIC_FF ? PacketKind::FastForward : PacketKind::Mask;
  }
  if (magic == MAGIC_SPECMASK) {
    uint32_t mh[2];
    if (!rd(mh, 8, in)) return PacketKind::Eof;
    out_ctrl_rid = mh[0];
    const uint32_t n_masks = mh[1];
    if (n_masks > MAX_SPEC_MASKS) return PacketKind::Eof;
    if (out_spec_masks) out_spec_masks->resize(n_masks);
    for (uint32_t i = 0; i < n_masks; i++) {
      uint32_t len = 0;
      if (!rd(&len, 4, in) || len > MAX_MASK_IDS) return PacketKind::Eof;
      if (out_spec_masks) {
        (*out_spec_masks)[i].resize(len);
        if (len && !rd((*out_spec_masks)[i].data(), size_t(len) * 4u, in)) return PacketKind::Eof;
      } else if (len) {
        std::vector<uint32_t> skip(len);
        if (!rd(skip.data(), size_t(len) * 4u, in)) return PacketKind::Eof;
      }
    }
    return PacketKind::SpecMasks;
  }
  if (magic != MAGIC_REQ) return PacketKind::Eof;

  uint32_t hdr[2], tail[3];
  if (!rd(hdr, 8, in)) return PacketKind::Eof;
  out_req.rid = hdr[0];
  if (hdr[1] > MAX_IDS) return PacketKind::Eof;
  out_req.ids.resize(hdr[1]);
  if (!rd(out_req.ids.data(), out_req.ids.size() * 4, in) || !rd(tail, 12, in)) return PacketKind::Eof;
  out_req.max_new = tail[0];
  out_req.flags = tail[1];
  if (tail[2] > MAX_STOPS) return PacketKind::Eof;
  out_req.stops.resize(tail[2]);
  if (!rd(out_req.stops.data(), out_req.stops.size() * 4, in)) return PacketKind::Eof;

  struct { float temp, top_p; uint32_t top_k; uint64_t seed; } __attribute__((packed)) sp;
  if (!rd(&sp, sizeof sp, in)) return PacketKind::Eof;
  out_req.temp = sp.temp;
  out_req.top_p = sp.top_p;
  out_req.top_k = sp.top_k;
  out_req.seed = sp.seed;

  if (out_req.flags & 2u) {
    uint32_t g3[3];
    if (!rd(g3, 12, in)) return PacketKind::Eof;
    out_req.grp0 = g3[0];
    out_req.grp1 = g3[1];
    out_req.grp2 = g3[2];
    if (opts.parse_fpr_suffixes && (out_req.grp2 & 0xFu) == 2u) {
      if (out_req.grp0 > MAX_FPR_LANES) return PacketKind::Eof;
      out_req.fpr_suffixes.resize(out_req.grp0);
      for (uint32_t k = 0; k < out_req.grp0; k++) {
        uint32_t slen = 0;
        if (!rd(&slen, 4, in) || slen > MAX_IDS) return PacketKind::Eof;
        out_req.fpr_suffixes[k].resize(slen);
        if (!rd(out_req.fpr_suffixes[k].data(), size_t(slen) * 4u, in)) return PacketKind::Eof;
      }
    }
  }
  if (out_req.flags & 4u) {
    uint32_t t3[3];
    if (!rd(t3, 12, in)) return PacketKind::Eof;
    out_req.budget = t3[0];
    out_req.think_end = t3[1];
    if (t3[2] > MAX_FORCE) return PacketKind::Eof;
    out_req.force.resize(t3[2]);
    if (!rd(out_req.force.data(), out_req.force.size() * 4, in)) return PacketKind::Eof;
  }
  if (out_req.flags & 16u) {
    if (!rd(&out_req.min_p, 4, in)) return PacketKind::Eof;
  }
  if (out_req.flags & 32u) {
    uint32_t n_imgs = 0;
    if (!rd(&n_imgs, 4, in) || n_imgs > MAX_IMGS) return PacketKind::Eof;
    if (opts.keep_images) out_req.imgs.resize(n_imgs);
    std::vector<uint16_t> scratch;
    for (uint32_t k = 0; k < n_imgs; k++) {
      uint32_t hdr4[4];
      uint64_t ih = 0;
      if (!rd(hdr4, 16, in) || !rd(&ih, 8, in)) return PacketKind::Eof;
      const uint64_t npix64 = uint64_t(hdr4[0]) * hdr4[1] * hdr4[2] * 768ull;
      if (npix64 > MAX_NPIX) return PacketKind::Eof;
      const size_t npix = size_t(npix64);
      if (opts.keep_images) {
        auto& im = out_req.imgs[k];
        im.T = hdr4[0]; im.h = hdr4[1]; im.w = hdr4[2]; im.tok_off = hdr4[3]; im.hash = ih;
        im.pixels.resize(npix);
        if (!rd(im.pixels.data(), npix * 2u, in)) return PacketKind::Eof;
      } else if (npix) {
        scratch.resize(npix);
        if (!rd(scratch.data(), npix * 2u, in)) return PacketKind::Eof;
      }
    }
  }
  if (out_req.flags & 128u) {
    if (!rd(&out_req.top_logprobs, 4, in)) return PacketKind::Eof;
  }
  if (out_req.flags & 256u) {
    struct { float fp, pp, rp; uint32_t n_bias; } __attribute__((packed)) ph;
    if (!rd(&ph, sizeof ph, in)) return PacketKind::Eof;
    out_req.freq_pen = ph.fp;
    out_req.pres_pen = ph.pp;
    out_req.rep_pen = ph.rp;
    if (ph.n_bias > MAX_BIAS) return PacketKind::Eof;
    out_req.logit_bias.resize(ph.n_bias);
    for (uint32_t k = 0; k < ph.n_bias; k++) {
      struct { uint32_t id; float bias; } __attribute__((packed)) eb;
      if (!rd(&eb, sizeof eb, in)) return PacketKind::Eof;
      out_req.logit_bias[k] = {uint32_t(eb.id), float(eb.bias)};
    }
  }
  if (out_req.flags & 512u) {
    uint32_t n_pred = 0;
    if (!rd(&n_pred, 4, in)) return PacketKind::Eof;
    if (n_pred > MAX_PRED) return PacketKind::Eof;  // defensive cap against malformed packets
    out_req.prediction.resize(n_pred);
    if (n_pred && !rd(out_req.prediction.data(), size_t(n_pred) * 4u, in)) return PacketKind::Eof;
  }
  if (out_req.flags & FLAG_THOUSAND_MINDS) {
    if (!read_minds_ext(out_req.minds, in)) return PacketKind::Eof;
  } else {
    out_req.minds = {};
  }
  if (out_req.flags & FLAG_LORA_ID) {
    if (!rd(&out_req.lora_id, 4, in)) return PacketKind::Eof;
  } else {
    out_req.lora_id = 0xFFFFFFFFu;
  }
  if (out_req.flags & FLAG_MONGREL_KV) {
    uint32_t mh[2] = {0, 0};  // pos_offset, payload_bytes
    if (!rd(mh, 8, in) || mh[1] == 0u || mh[1] > MAX_MONGREL_KV_BYTES) return PacketKind::Eof;
    out_req.mongrel_kv.pos_offset = mh[0];
    out_req.mongrel_kv.payload.resize(mh[1]);
    if (!rd(out_req.mongrel_kv.payload.data(), mh[1], in)) return PacketKind::Eof;
  } else {
    out_req.mongrel_kv = {};
  }
  return PacketKind::Request;
}

// Empty if every token the request feeds the model (prompt, force, suffixes) is below `vocab`, else why not.
// The embedding kernels (h4_embed, ink_embed, e5_embed, embed) index their tables with these ids unbounded, and
// /v1/completions passes client token IDs through, so every engine checks this before admitting a request.
inline std::string bad_token_ids(const Request& q, uint32_t vocab) {
  auto why = [&](const char* what, size_t i, uint32_t t) {
    return std::string(what) + " token " + std::to_string(i) + " has id " + std::to_string(t) +
           ", outside the vocabulary [0, " + std::to_string(vocab) + ")";
  };
  for (size_t i = 0; i < q.ids.size(); i++)
    if (q.ids[i] >= vocab) return why("prompt", i, q.ids[i]);
  for (size_t i = 0; i < q.force.size(); i++)
    if (q.force[i] >= vocab) return why("forced", i, q.force[i]);
  for (const auto& s : q.fpr_suffixes)
    for (size_t i = 0; i < s.size(); i++)
      if (s[i] >= vocab) return why("suffix", i, s[i]);
  return {};
}

inline uint32_t common_prefix(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, size_t n) {
  uint32_t c = 0;
  const size_t lim = std::min({a.size(), b.size(), n});
  while (c < lim && a[c] == b[c]) c++;
  return c;
}

inline uint64_t fnv1a_tokens(const uint32_t* toks, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; i++) {
    h ^= toks[i];
    h *= 1099511628211ull;
  }
  return h;
}

}  // namespace dankattn::proto
