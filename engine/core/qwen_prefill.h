#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace dankattn::qwen_pf {
// Remaining rows are outside this feed call. A whole ring of later
// commits overwrites every slot, even when the initial position wraps.
constexpr bool overwrite_ring(uint64_t remaining, uint32_t window) {
  return window != 0 && remaining >= window;
}
// A wrapped draft ring no longer contains the window ending at an older
// checkpoint. Leave enough real prompt rows to overwrite the entire ring.
constexpr bool ring_survives(uint32_t written, uint32_t target, uint32_t cap) {
  return written == target || (target < written && written <= cap);
}
constexpr bool ring_complete(uint32_t pos, uint32_t ctx_pos, uint32_t valid_len, uint32_t window) {
  const uint32_t need = pos < window ? pos : window;
  return ctx_pos == pos && valid_len >= need;
}
constexpr uint32_t advance_valid(uint32_t valid_len, uint32_t committed, uint32_t cap) {
  const uint64_t next = uint64_t(valid_len) + uint64_t(committed);
  return next >= cap ? cap : uint32_t(next);
}
constexpr bool ckpt_df2_usable(uint32_t ckpt_pos, bool ckpt_has_df2, uint32_t feed_end, uint32_t window,
                               bool synced, uint32_t written, uint32_t cap) {
  if (ckpt_pos > feed_end) return false;
  if (ckpt_has_df2) return true;
  if (synced && ring_survives(written, ckpt_pos, cap)) return true;
  return overwrite_ring(uint64_t(feed_end) - ckpt_pos, window);
}
constexpr bool fork_ckpt_df2_usable(uint32_t ckpt_pos, bool ckpt_has_df2, uint32_t limit, uint32_t feed_end) {
  if (ckpt_pos > feed_end) return false;
  return ckpt_has_df2 || ckpt_pos <= limit;
}
constexpr uint32_t rewind_limit(uint32_t newest, uint32_t feed_end, uint32_t window,
                                bool synced, uint32_t written, uint32_t capacity) {
  if (synced && ring_survives(written, newest, capacity)) return newest;
  return window && feed_end >= window ? std::min(newest, feed_end - window) : 0;
}
// Plain MTP pairs hidden row p with token p+1. A serving cut can know the
// next token even with trimming and n-gram lookahead disabled.
constexpr bool need_last(uint64_t remaining, bool speculative, bool df2, uint32_t successor = UINT32_MAX) {
  return speculative && !df2 ? successor == UINT32_MAX : !remaining;
}
inline std::vector<uint32_t> mtp_inputs(std::span<const uint32_t> toks, size_t first, uint32_t count, uint32_t last) {
  if (!count) return {};
  std::vector<uint32_t> inputs(count);
  std::copy_n(toks.data() + first + 1, count - 1, inputs.begin());
  inputs.back() = first + count < toks.size() ? toks[first + count] : last;
  return inputs;
}
// The hidden projection processes HC times as many rows as the embedding
// and attention projections. Either can cross the prefill matmul threshold
// independently. A replacement row must use the original arithmetic.
enum class DensePath : uint8_t { Auto, Decode, Prefill, Mmp };
struct MtpMatmul {
  DensePath hidden = DensePath::Auto, token = DensePath::Auto;
};

// The pair at end - 1 belongs to the *next* token, which may change when
// a checkpoint is restored, a prefill is cancelled, or a sibling forks.
// h_last_row is usable only at the boundary that saved it, never after a
// later decode. Record the live successor even at the very end of history.
struct MtpBoundary {
  uint32_t end = 0, successor = UINT32_MAX;
  uint32_t pending = 0;  // after joint verify: the last accepted draft (if any) and the bonus
  MtpMatmul matmul{};

  constexpr bool repair(uint32_t pos, uint32_t first) const {
    return pos && pos == end && first != successor;
  }
  constexpr MtpBoundary checkpoint(uint32_t at, std::span<const uint32_t> history, MtpMatmul saved = {}) const {
    if (at == end) return *this;
    return {at, at < history.size() ? history[at] : UINT32_MAX, 0, saved};
  }
};

struct MtpResume {
  uint32_t origin, written, replay;
};

// Draft positions are relative to origin. An interrupted lane can keep
// the target prefix without inventing draft rows it never actually wrote.
constexpr MtpResume resume_mtp(uint32_t pos, uint32_t first, bool synced, uint32_t origin,
                              uint32_t written, MtpBoundary saved) {
  if (!synced || uint64_t(origin) + written + saved.pending != pos ||
      (saved.pending && (saved.end != pos || saved.pending > 2)))
    return {pos, 0, 0};
  if (saved.pending) return {origin, written, saved.pending};
  if (written && saved.repair(pos, first)) return {origin, written - 1, 1};
  return {origin, written, 0};
}

constexpr uint32_t mtp_checkpoint_rows(uint32_t pos, bool synced, uint32_t origin, uint32_t written) {
  return synced && pos > origin && pos - origin <= written ? pos - origin : 0;
}

// A joint verify leaves pending accept rows on its driver. Interleaved
// prefill, solo verify and ordinary lane decode all need separate scratch.
constexpr bool joint_verify(bool lanes, int mode) {
  return lanes && mode == 1;
}

// A late fork can skip only whole prefill tiles. Keep the sampling anchor
// and, for DF2, enough real prompt rows to rebuild the entire draft window.
// Plain MTP has no bounded window and cannot borrow a target-only checkpoint.
constexpr uint32_t fork_limit(uint32_t prompt, bool spec, bool df2, uint32_t window, uint32_t mp) {
  if (spec && (!df2 || !window)) return 0;
  const uint32_t keep = spec ? window : 1u;
  return prompt > keep ? (prompt - keep) / mp * mp : 0;
}

// Keep each cut inside one natural Model::feed step. Align intermediate
// cuts for 32-row GDN tiles. A tiny remainder would use a different GDN
// path (under 64), or even the decode path (under VMAX+1).
struct Slice { uint32_t rows, full_rows; };
constexpr Slice slice(uint32_t pos, uint32_t total, uint32_t limit, uint32_t mp, uint32_t start = 0) {
  const uint32_t left = std::min(total - pos, mp - pos % mp);
  const uint32_t step = std::max(64u, limit / 32u * 32u);
  // If a cut leaves a tiny tail, move the cut back to the preceding
  // complete tile. Below 128 rows only an unsplit step is safe.
  const uint32_t rows = left <= step || left < 128 ? left : std::min(step, (left - 64u) / 32u * 32u);
  return {rows, pos + left - std::max(start, pos - pos % mp)};
}

// Read once per tuning knob. Do not let negative or overflowing input wrap
// into a seemingly valid draft width.
inline uint32_t mtp_count(const char* value, uint32_t fallback, uint32_t minimum = 0) {
  if (!value) return fallback;
  const char* end = value + std::strlen(value);
  uint32_t count;
  const auto result = std::from_chars(value, end, count);
  if (result.ec != std::errc{} || result.ptr != end) return fallback;
  return std::max(minimum, count);
}

// An extension consumes at least one draft and reserves two verify rows.
constexpr bool mtp_can_extend(uint32_t k, uint32_t extra, uint32_t limit, uint32_t verify, uint32_t room) {
  const uint64_t total = uint64_t(k) + extra;
  return k && extra && total <= limit && total + 2 <= verify && total <= room;
}

// Rewind mtp_pos after a speculative verify round. DFlash2 uses its own
// context ring and never writes the MTP KV cache, so mtp_pos must stay untouched.
// Returns false on underflow; otherwise updates mtp_pos and keep_out.
constexpr bool rewind_mtp_pos(bool has_df2, uint32_t& mtp_pos, uint32_t appended, uint32_t accepted,
                              uint32_t jd, uint32_t& keep_out) {
  if (has_df2) {
    keep_out = 0;
    return true;
  }
  const uint32_t keep = std::min(std::min(accepted, appended), jd);
  const uint32_t drop = appended - keep;
  if (drop > mtp_pos) return false;
  mtp_pos -= drop;
  keep_out = keep;
  return true;
}
}  // namespace dankattn::qwen_pf
