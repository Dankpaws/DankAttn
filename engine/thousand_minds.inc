// Included by the Qwen CLI before serve.inc. All Metal work runs on the
// scheduler thread with exclusive use of the driver's execution scratch.
#pragma once
#include "core/thousand_minds_sampler.h"
#include "ngram.h"
#include <atomic>
#include <chrono>
#include <exception>
#include <fstream>
#include <functional>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>

namespace dankattn::minds {

struct GrammarQuery {
  uint32_t node_id, parent_id, depth, incoming_token;
};

struct GrammarDecision {
  uint32_t node_id = 0;
  uint8_t mode = 0;
  std::vector<uint32_t> forced_ids, allowed_ids;
};

using GrammarCallback = std::function<std::vector<GrammarDecision>(
    uint32_t seq, const std::vector<GrammarQuery>& queries)>;

enum class PruneMode : uint8_t {
  Multiplicity = 0,
  Logprob = 1,
  MeanLogprob = 2,
};

struct MindRequest {
  std::vector<uint32_t> prompt_ids;
  std::vector<uint64_t> seeds;
  uint32_t max_new = 64;
  SamplingPolicy policy;
  uint32_t pool_slots = 256;
  uint32_t batch_width = 16;
  uint32_t prune_beam = 0;
  std::string tmg_path;
  GrammarCallback grammar_cb;
  std::atomic<bool>* cancel = nullptr;
  PruneMode prune_mode = PruneMode::Multiplicity;
  float confidence_threshold = 0.0f;
};

struct MindLeaf {
  uint32_t leaf_id = 0;
  uint8_t finish_reason = 0;  // stop, length, cancelled
  std::vector<uint32_t> tokens, seed_indices;
  float sum_logprob = 0.0f;
  float mean_logprob = 0.0f;
};

struct MindStats {
  uint32_t num_seeds = 0;
  uint64_t independent_evals = 0, shared_evals = 0, replay_evals = 0;
  double reduction_factor = 1.0;
  uint32_t max_active_branches = 1, distinct_leaves = 0, state_copies = 0, pool_slots_used = 1;
  double prefill_ms = 0, decode_ms = 0, sample_ms = 0, copy_ms = 0, wall_ms = 0, effective_tok_s = 0;
  float root_entropy = 0.0f;
  float root_top1_prob = 0.0f;
  uint32_t pruned_branches = 0;
  uint32_t early_exited = 0;
};

struct MindResult {
  std::vector<MindLeaf> leaves;
  std::vector<uint32_t> seed_to_leaf;
  MindStats stats;
  std::string error;
};

namespace tree_detail {

using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Grammar {
  struct State {
    GrammarDecision decision;
    std::unordered_map<uint32_t, uint32_t> edges;
  };
  std::vector<State> states;
  uint32_t start = 0;

  void load(const std::string& path, uint32_t vocab) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = in.tellg();
    if (bytes < 12 || bytes % 4 || !in.seekg(0)) throw std::runtime_error("cannot read TMG1 grammar: " + path);
    size_t left = size_t(bytes / 4);
    auto word = [&]() {
      unsigned char b[4];
      if (!left || !in.read(reinterpret_cast<char*>(b), 4)) throw std::runtime_error("truncated TMG1 grammar");
      --left;
      return uint32_t(b[0]) | uint32_t(b[1]) << 8 | uint32_t(b[2]) << 16 | uint32_t(b[3]) << 24;
    };
    auto token = [&]() {
      const auto t = word();
      if (t >= vocab) throw std::runtime_error("TMG1 token outside the vocabulary");
      return t;
    };
    if (word() != 0x31474d54u) throw std::runtime_error("expected TMG1 magic");
    const auto count = word();
    start = word();
    if (start >= count || count > left / 3) throw std::runtime_error("invalid TMG1 state count or start");
    states.resize(count);
    for (auto& s : states) {
      const auto flags = word(), forced = word();
      if (flags > 1 || forced >= left) throw std::runtime_error("invalid TMG1 flags or forced span");
      for (uint32_t j = 0; j < forced; ++j) s.decision.forced_ids.push_back(token());
      const auto edges = word();
      if (edges > left / 2 || (!edges && !flags)) throw std::runtime_error("invalid TMG1 edge count");
      s.decision.mode = edges ? 1 : 2;  // acceptance follows any forced suffix
      for (uint32_t j = 0; j < edges; ++j) {
        const auto t = token(), dst = word();
        if (dst >= count || !s.edges.emplace(t, dst).second) throw std::runtime_error("invalid TMG1 transition");
        s.decision.allowed_ids.push_back(t);
      }
    }
    if (left) throw std::runtime_error("trailing TMG1 bytes");
  }
};

// The driver holds the prompt checkpoint for spill and independent runs.
// A compact CLI driver can itself be slot zero if every branch fits.
struct BranchPool {
  using Slot = qwen::BranchSlot;
  // Keep one allocation set per scheduler thread. The small driver buffer
  // distinguishes successive Model instances constructed at the same address.
  struct Storage {
    const qwen::Model* owner = nullptr;
    id<MTLBuffer> driver_row = nil;
    uint32_t cap = 0;
    size_t stride = 0;
    size_t heap_slots = 0;
    std::vector<size_t> offsets;
    std::vector<id<MTLHeap>> heaps;
    std::vector<std::unique_ptr<Slot>> slots;
    id<MTLResidencySet> residency = nil;
  };
  static Storage& cache() {
    static thread_local Storage saved;
    return saved;
  }

  qwen::Model& model;
  MindStats& stats;
  uint32_t cap, limit;
  Storage storage;
  std::unique_ptr<Slot> borrowed;
  std::vector<Slot*> slots;  // Only the slots admitted to this request.
  std::vector<dankattn::BlitCopy> copies;

  BranchPool(qwen::Model& m, MindStats& st, uint32_t capacity, uint32_t count)
      : model(m), stats(st), cap(capacity), limit(count) {
    const bool metal4 = m.mtl4 && m.mtl4->enabled;
    auto& saved = cache();
    if (saved.owner == &m && saved.driver_row == m.h_last_row && saved.cap == cap &&
        (saved.residency != nil) == metal4) {
      storage = std::move(saved);
    }
    saved = {};  // release a different key before measuring free memory
    if (!storage.owner) {
      storage.owner = &m;
      storage.driver_row = m.h_last_row;
      storage.cap = cap;
      if (metal4) {
        MTLResidencySetDescriptor* desc = [MTLResidencySetDescriptor new];
        desc.label = @"dankattn-minds";
        NSError* error = nil;
        storage.residency = [m.C.dev newResidencySetWithDescriptor:desc error:&error];
        if (!storage.residency) throw std::runtime_error("cannot create branch residency set");
      }
      plan_layout();
    }
    // currentAllocatedSize already includes the warm slots. Charge only
    // additional slots against the space left by weights and server scratch.
    const size_t budget = m.C.dev.recommendedMaxWorkingSetSize, used = m.C.dev.currentAllocatedSize;
    if (budget && storage.stride) {
      const size_t fit = storage.slots.size() + (budget - std::min(used, budget)) / storage.stride;
      limit = std::min<size_t>(limit, std::max<size_t>(1, fit));
    }
    if (metal4) m.mtl4->add_residency_set(storage.residency);
  }

  ~BranchPool() {
    if (borrowed) model.reset();  // its buffers no longer describe the prompt
    if (storage.residency) {
      // Cancellation or a grammar error may have skipped the next forward.
      if (!borrowed) model.mtl4->wait_copies();
      [model.mtl4->q4 removeResidencySet:storage.residency];
    }
    // Never retain a partially constructed/committed heap on an exception,
    // or an unbounded long-context working set between requests.
    const size_t budget = model.C.dev.recommendedMaxWorkingSetSize;
    if (!std::uncaught_exceptions() && storage.slots.size() <= 256 &&
        (!budget || storage.stride * storage.slots.size() <= budget / 3))
      cache() = std::move(storage);
  }

  // Planning and placement visit exactly the same buffers, in the same order.
  template<class Bind>
  void buffers(Slot& slot, Bind bind) const {
    slot.cap = cap;
    slot.L.resize(model.L.size());
    for (size_t i = 0; i < model.L.size(); ++i) {
      const auto& src = model.L[i];
      auto& l = slot.L[i];
      l.attn = src.attn;
      l.ple = src.ple;
      if (l.attn) {
        bind(l.Kc, model.kv_bytes(cap));
        bind(l.Vc, model.kv_bytes(cap));
        bind(l.rawk, size_t(cap) * model.ihd * 2);
        bind(l.bk, size_t(cap / model.ratio + 128) * model.ihd * 4);
      } else {
        bind(l.S, src.S.length);
        bind(l.convh, src.convh.length);
      }
      if (l.ple) bind(l.plehist, src.plehist.length);
    }
    bind(slot.h_last_row, model.h_last_row.length);
  }

  static constexpr auto heap_options = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked;

  void plan_layout() {
    size_t alignment = 16384;  // shared heap page rounding, as in mtl::Ctx
    auto round_up = [](size_t n, size_t a) { return (n + a - 1) & ~(a - 1); };
    storage.heap_slots = storage.residency ? 16 : 0;
    Slot layout;
    buffers(layout, [&](auto&, size_t n) {
      if (storage.heap_slots) {
        const auto req = [model.C.dev heapBufferSizeAndAlignWithLength:n options:heap_options];
        if (!req.align || req.size < n) {
          storage.heap_slots = 0;  // use direct buffers for an unsupported layout
        } else {
          alignment = std::max<size_t>(alignment, req.align);
          storage.stride = round_up(storage.stride, req.align);
          storage.offsets.push_back(storage.stride);
          n = req.size;
        }
      }
      storage.stride += n;
    });
    storage.stride = round_up(storage.stride, alignment);
  }

  // Tracked placement buffers match Model's KV heaps. Register the whole
  // heap once, and only after every slot in this chunk has been built.
  bool allocate(size_t count, bool placement) {
    id<MTLHeap> heap = nil;
    if (placement) {
      MTLHeapDescriptor* d = [MTLHeapDescriptor new];
      d.type = MTLHeapTypePlacement;
      d.storageMode = MTLStorageModeShared;
      d.hazardTrackingMode = MTLHazardTrackingModeTracked;
      d.size = count * storage.stride;
      heap = [model.C.dev newHeapWithDescriptor:d];
      if (!heap) return false;
    }
    const size_t before = storage.slots.size();
    std::vector<id<MTLBuffer>> direct;
    for (size_t j = 0; j < count; ++j) {
      auto slot = std::make_unique<Slot>();
      size_t index = 0;
      bool ok = true;
      buffers(*slot, [&](auto& b, size_t n) {
        if (!ok) return;
        if (heap) {
          const size_t off = j * storage.stride + storage.offsets[index++];
          b = [heap newBufferWithLength:n options:heap_options offset:off];
        } else {
          b = [model.C.dev newBufferWithLength:n options:MTLResourceStorageModeShared];
          if (b && storage.residency) direct.push_back(b);
        }
        ok = b != nil;
      });
      if (!ok) {
        storage.slots.resize(before);
        return false;
      }
      storage.slots.push_back(std::move(slot));
    }
    if (heap) {
      storage.heaps.push_back(heap);
      [storage.residency addAllocation:heap];
    } else {
      for (auto b : direct) [storage.residency addAllocation:b];
    }
    return true;
  }

  void grow(size_t target) {
    target = std::min<size_t>(target, limit);
    if (target <= slots.size()) return;
    const size_t first = borrowed ? 1 : 0;
    const size_t needed = target - first;
    const size_t before = storage.slots.size();
    while (storage.slots.size() < needed) {
      const size_t chunk = std::min(storage.heap_slots, needed - storage.slots.size());
      if (chunk) {
        // Back off once per failed size, down to direct buffers if necessary.
        if (!allocate(chunk, true)) storage.heap_slots = chunk / 2;
      } else if (!allocate(1, false)) {
        if (storage.slots.empty()) throw std::runtime_error("insufficient memory for one branch slot");
        limit = uint32_t(storage.slots.size());
        break;
      }
    }
    if (storage.residency && storage.slots.size() != before) [storage.residency commit];
    while (slots.size() < std::min<size_t>(target, limit))
      slots.push_back(storage.slots[slots.size() - first].get());
  }

  template<class Source>
  void set_position(const Source& src, Slot& dst) const {
    dst.pos = src.pos;
    dst.conv_par = src.conv_par;
    dst.ple_par = src.ple_par;
    const size_t keep = model.ngram ? model.ngram->ngram_size - 1 : 0;
    dst.history.assign(src.history.end() - std::min(keep, src.history.size()), src.history.end());
  }

  // Sources are either the driver or inherited slots, never destinations
  // of another copy in this wave. KV scales follow the entire data plane.
  template<class Source>
  void fork(const Source& src, Slot& dst) {
    set_position(src, dst);
    const size_t p = src.pos;
    uint32_t src_cap = src.cap;
    if constexpr (std::is_same_v<Source, qwen::Model>) src_cap = src.kv_cap;
    auto cp = [&](id<MTLBuffer> a, id<MTLBuffer> b, size_t size, size_t offset = 0) {
      if (size) copies.push_back({a, offset, b, offset, size});
    };
    // gdn_head and ple_conv read the selected half and fully replace the
    // opposite half before forward_lanes_impl toggles the lane's parity.
    auto bank = [&](id<MTLBuffer> a, id<MTLBuffer> b, uint32_t par) {
      const size_t bytes = a.length / 2;
      cp(a, b, bytes, par * bytes);
    };
    auto kv = [&](id<MTLBuffer> a, id<MTLBuffer> b) {
      if (!model.kv8) return cp(a, b, model.kv_bytes(p));
      auto kv_data = [&](size_t n) { return n * model.nkv * model.hd; };
      cp(a, b, kv_data(p));
      copies.push_back({a, kv_data(src_cap), b, kv_data(dst.cap), model.kv_bytes(p) - kv_data(p)});
    };
    for (size_t i = 0; i < src.L.size(); ++i) {
      const auto& s = src.L[i];
      auto& d = dst.L[i];
      if (s.attn) {
        kv(s.Kc, d.Kc);
        kv(s.Vc, d.Vc);
        // attn_blocks needs raw keys only for the unfinished block. No
        // block score is read at all if the entire lane fits dense attention.
        const size_t tail = p % model.ratio;
        cp(s.rawk, d.rawk, tail * model.ihd * 2, (p - tail) * model.ihd * 2);
        if (cap / model.ratio > model.budget / model.ratio)
          cp(s.bk, d.bk, (p / model.ratio) * model.ihd * 4);
      } else {
        cp(s.S, d.S, s.S.length);
        bank(s.convh, d.convh, src.conv_par);
      }
      if (s.ple) bank(s.plehist, d.plehist, src.ple_par);
    }
    // forward_branches writes h_last_row but never consumes its old value.
    ++stats.state_copies;
  }

  void flush() {
    if (copies.empty()) return;
    if (storage.residency) {
      auto& rt = *model.mtl4;
      rt.copy_async(copies);
      // GDN and PLE fence pending blits before their first state access.
      // Attention has no such fence, so order an attention-first model on
      // the queue as well. CPU encoding can overlap the blits in either case.
      if (!model.L.empty() && model.L.front().attn && !model.L.front().ple)
        [rt.q4 waitForEvent:rt.cp_ev value:rt.cp_val];
    } else {
      id<MTLCommandBuffer> cmd = [model.C.q commandBuffer];
      id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
      if (!blit) throw std::runtime_error("cannot encode branch copies");
      for (const auto& c : copies)
        [blit copyFromBuffer:c.src sourceOffset:c.soff toBuffer:c.dst destinationOffset:c.doff size:c.sz];
      [blit endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      if (cmd.error) throw std::runtime_error("branch copy failed");
    }
    copies.clear();
  }

  // Borrow the driver only when all possible descendants already fit. On a
  // cold tree keep it immutable and let bind() fork directly to the surviving
  // children in one batch, without allocating a slot per seed up front.
  int root(uint32_t max_branches) {
    if (!max_branches || max_branches > limit || max_branches - 1 > storage.slots.size() ||
        model.kv_cap != cap || !model.cache_fits(cap)) return -1;
    borrowed = std::make_unique<Slot>();
    borrowed->cap = cap;
    set_position(model, *borrowed);
    borrowed->h_last_row = model.h_last_row;
    borrowed->L.resize(model.L.size());
    for (size_t i = 0; i < model.L.size(); ++i) {
      const auto& s = model.L[i];
      auto& d = borrowed->L[i];
      d.attn = s.attn; d.ple = s.ple;
      d.S = s.S; d.convh = s.convh; d.plehist = s.plehist;
      d.Kc = s.Kc; d.Vc = s.Vc; d.rawk = s.rawk; d.bk = s.bk;
    }
    slots.push_back(borrowed.get());
    return 0;
  }
};

// A node awaiting a forward has emitted its last token, but its slot still
// contains the parent prefix. A spilled node needs only its path and CPU state.
struct Node {
  int slot = -1;
  std::vector<uint32_t> tokens, seeds;
  float sum_logprob = 0.0f;
  std::unordered_map<uint32_t, uint32_t> seen;
  uint32_t state = 0, forced = 0, parent = 0;
  GrammarDecision dynamic;  // node_id == 0 means a new control is needed

  float mean_logprob() const {
    return tokens.empty() ? 0.0f : sum_logprob / float(tokens.size());
  }
};

struct Engine {
  qwen::Model& model;
  const MindRequest& req;
  MindResult& result;
  MindStats& stats;
  BranchPool pool;
  Grammar grammar;
  uint32_t width, beam;
  float confidence_threshold;
  bool penalties;
  uint32_t seq = 0, next_id = 1;
  std::vector<float> root_logits;
  std::vector<Node> at_limit;
  std::vector<BatchSampleItem> items;
  std::vector<std::vector<SeedPartition>> partitions;

  Engine(qwen::Model& m, const MindRequest& r, MindResult& out, uint32_t cap, bool solo)
      : model(m), req(r), result(out), stats(out.stats),
        pool(m, stats, cap, solo ? 1 : std::min<uint32_t>(r.pool_slots, stats.num_seeds)),
        width(solo ? 1 : std::min(r.batch_width, qwen::VMAX)), beam(solo ? 0 : r.prune_beam),
        confidence_threshold(solo || r.grammar_cb || !r.tmg_path.empty() ? 0.0f : r.confidence_threshold),
        penalties(r.policy.rep_pen != 1 || r.policy.pres_pen != 0 || r.policy.freq_pen != 0) {
    if (!r.tmg_path.empty()) grammar.load(r.tmg_path, model.vocab);
  }

  bool cancelled() const { return req.cancel && req.cancel->load(std::memory_order_relaxed); }

  void prefill() {
    const auto start = Clock::now();
    // Match feed's natural MP boundaries, without speculation or periodic
    // checkpoints. Only the final prompt row predicts the first generated ID.
    struct Restore {
      qwen::Model& m;
      float temp;
      bool full, all, wide;
      ~Restore() { m.temp = temp; m.lp_full = full; m.want_all = all; m.wide = wide; }
    } restore{model, model.temp, model.lp_full, model.want_all, model.wide};
    model.reset();
    model.set_vision({});
    model.temp = 0;
    model.lp_full = true;
    model.want_all = model.wide = false;
    model.pre_frag_M = 0;
    model.row_samp.clear();
    const auto& ids = req.prompt_ids;
    using Output = qwen::Model::Output;
    for (size_t i = 0; i < ids.size() && !cancelled(); i += qwen::MP) {
      const size_t end = std::min(ids.size(), i + qwen::MP);
      const bool last = end == ids.size();
      std::vector<uint32_t> tile(ids.begin() + i, ids.begin() + end);
      auto out = model.forward(tile, 0, nullptr, nullptr, nullptr, last ? Output::PrefillLast : Output::PrefillState);
      if (last) {
        model.last_feed_row = uint32_t(out.size() - 1);
        const auto* logits = static_cast<const float*>(model.logits.contents) + size_t(model.last_feed_row) * model.lm_head.N;
        root_logits.assign(logits, logits + model.vocab);
        ++stats.shared_evals;
      }
    }
    stats.prefill_ms = elapsed(start);
  }

  void finish(Node& node, uint8_t reason) {
    if (node.seeds.empty()) return;
    stats.independent_evals += uint64_t(node.tokens.size()) * node.seeds.size();
    auto& leaf = result.leaves.emplace_back();
    leaf.finish_reason = reason;
    leaf.sum_logprob = node.sum_logprob;
    leaf.mean_logprob = node.mean_logprob();
    leaf.tokens = std::move(node.tokens);
    leaf.seed_indices = std::move(node.seeds);
    node.slot = -1;
    node.seeds.clear();
  }

  const GrammarDecision& decision(const Node& n) const {
    return grammar.states.empty() ? n.dynamic : grammar.states[n.state].decision;
  }

  bool accepted(const Node& n) const {
    const auto& d = decision(n);
    return d.mode == 2 && n.forced == d.forced_ids.size();
  }

  bool is_stop(uint32_t token) const {
    const auto& stops = req.policy.stop_ids;
    return token == req.policy.eos_id || std::find(stops.begin(), stops.end(), token) != stops.end();
  }

  void stop_dynamic(Node& n) {
    ++stats.pruned_branches;
    // OPBM also uses mode 2 for an accepted grammar suffix. No later sample
    // depends on it, so finish this lane without another model forward.
    for (uint32_t token : n.dynamic.forced_ids) {
      if (n.tokens.size() == req.max_new) return finish(n, 1);
      n.tokens.push_back(token);
      if (is_stop(token)) break;
    }
    finish(n, 0);
  }

  void controls(std::span<Node> nodes) {
    std::unordered_map<uint32_t, Node*> pending;
    std::vector<GrammarQuery> queries;
    for (auto& n : nodes) {
      if (n.dynamic.node_id) continue;  // still consuming a forced span
      if (!next_id) throw std::runtime_error("grammar node ID overflow");
      const uint32_t id = next_id++;
      pending.emplace(id, &n);
      queries.push_back({id, n.parent, uint32_t(n.tokens.size()), n.tokens.empty() ? 0u : n.tokens.back()});
    }
    if (queries.empty()) return;
    auto replies = req.grammar_cb(seq++, queries);
    if (cancelled()) return;
    for (auto& d : replies) {
      auto it = pending.find(d.node_id);
      if (it == pending.end() || d.mode > 2) throw std::runtime_error("invalid grammar decision");
      auto invalid = [&](uint32_t token) { return token >= model.vocab; };
      if (std::any_of(d.forced_ids.begin(), d.forced_ids.end(), invalid) ||
          std::any_of(d.allowed_ids.begin(), d.allowed_ids.end(), invalid))
        throw std::runtime_error("grammar token outside the vocabulary");
      auto& ids = d.allowed_ids;
      if (!std::is_sorted(ids.begin(), ids.end())) std::sort(ids.begin(), ids.end());
      ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
      it->second->dynamic = std::move(d);
      pending.erase(it);
    }
    if (!pending.empty()) throw std::runtime_error("missing grammar decisions");
  }

  // A full-vocabulary OPBM mask can take nearly 1 MiB per node. Query
  // resident nodes in bounded batches and discard terminal masks promptly.
  void query(std::vector<Node>& nodes, bool terminal) {
    if (!req.grammar_cb) return;
    for (size_t i = 0; i < nodes.size(); i += width) {
      if (cancelled()) return;
      auto batch = std::span<Node>(nodes).subspan(i, std::min<size_t>(width, nodes.size() - i));
      controls(batch);
      if (cancelled()) return;
      for (auto& n : batch) {
        if (n.dynamic.mode == 2) stop_dynamic(n);
        else if (terminal) finish(n, 1);
        else continue;
        n.dynamic = {};
      }
    }
    if (terminal) nodes.clear();
  }

  void emit(Node& child, uint32_t token, bool stopped, std::vector<Node>& next) {
    child.tokens.push_back(token);
    if (penalties) ++child.seen[token];
    if (stopped || accepted(child)) finish(child, 0);
    // A sampled edge may enter an accepting state exactly at max_new.
    // Resolve its status without allocating a slot or running another row.
    else if (child.tokens.size() == req.max_new && req.grammar_cb && !child.dynamic.node_id)
      at_limit.push_back(std::move(child));
    else if (child.tokens.size() == req.max_new) finish(child, 1);
    else next.push_back(std::move(child));
  }

  void expand(Node& n, std::vector<SeedPartition>& groups, std::vector<Node>& next) {
    // The provider has already consumed this node's forced span. Only a
    // sampled edge creates a new callback node with this parent ID.
    n.parent = decision(n).node_id;
    n.dynamic = {};
    n.forced = 0;
    n.seeds.clear();
    for (auto& group : groups) {
      Node child = &group == &groups.back() ? std::move(n) : n;
      child.seeds = std::move(group.seed_indices);
      child.sum_logprob += group.token_logprob;
      if (!grammar.states.empty()) child.state = grammar.states[child.state].edges.at(group.token);
      emit(child, group.token, group.stopped, next);
    }
  }

  void record_root(const PreparedCandidates& cand) {
    stats.root_entropy = cand.entropy;
    stats.root_top1_prob = cand.top1_prob;
    if (confidence_threshold > 0.0f && cand.top1_prob >= confidence_threshold)
      stats.early_exited = 1;
  }

  // Workers only read the wave. Apply their results and forced edges in lane
  // order before making another forward call that reuses the logits buffer.
  void sample_rows(std::span<Node> wave, const float* rows, std::vector<Node>& next) {
    const auto& policy = req.policy;
    items.clear();
    for (size_t i = 0; i < wave.size(); ++i) {
      const auto& n = wave[i];
      const auto& d = decision(n);
      if (n.forced < d.forced_ids.size()) continue;
      // Refilled lanes can have different depths, even in the same wave.
      items.push_back({rows + i * model.lm_head.N, penalties ? &n.seen : nullptr,
                       d.mode == 1 ? &d.allowed_ids : nullptr, &n.seeds,
                       uint32_t(req.prompt_ids.size() + n.tokens.size())});
    }
    if (cancelled()) return;
    if (wave.size() >= 2 && !items.empty()) {
      sample_batch_parallel(items, model.vocab, req.seeds, policy, partitions);
    } else if (!items.empty()) {
      // Keep the prompt and solo reference on the single-row sampler.
      const auto& item = items.front();
      auto candidates = prepare_candidates(item.raw_logits, model.vocab, policy, item.seen_counts, item.allowed);
      if (wave.front().tokens.empty()) record_root(candidates);
      // Keep the original candidate distribution for scoring. Greedy sampling
      // puts all seed indices into one partition on every subsequent row.
      if (stats.early_exited) candidates.greedy = true;
      partitions.resize(1);
      partitions[0] = sample_and_partition(candidates, req.seeds, *item.active_seed_indices, item.abs_pos, policy);
    }
    size_t row = 0;
    for (auto& n : wave) {
      if (cancelled()) return;
      const auto& d = decision(n);
      if (n.forced < d.forced_ids.size()) {
        const auto t = d.forced_ids[n.forced++];
        emit(n, t, is_stop(t), next);
      } else {
        expand(n, partitions[row++], next);
      }
    }
  }

  // Claim each surviving parent's slot for its first child before assigning
  // any copies. Slots left by stopped or pruned parents can now be reused.
  void bind(std::vector<Node>& front, std::vector<Node>& deferred) {
    const auto start = Clock::now();
    pool.grow(front.size());
    std::vector<bool> used(pool.slots.size());
    size_t owners = 0;
    for (size_t i = 0; i < front.size(); ++i) {
      const int slot = front[i].slot;
      if (slot < 0 || used[slot]) continue;
      used[slot] = true;
      if (owners != i) std::swap(front[owners], front[i]);
      ++owners;
    }
    while (front.size() > pool.slots.size()) {
      front.back().slot = -1;
      deferred.push_back(std::move(front.back()));
      front.pop_back();
    }
    stats.pool_slots_used = std::max(stats.pool_slots_used, uint32_t(front.size()));
    size_t free = 0;
    for (size_t i = owners; i < front.size(); ++i) {
      while (used[free]) ++free;
      auto& n = front[i];
      auto& dst = *pool.slots[free];
      if (n.slot < 0) pool.fork(model, dst);
      else pool.fork(*pool.slots[n.slot], dst);
      n.slot = int(free++);
    }
    pool.flush();  // no child may write before every fork has finished
    stats.copy_ms += elapsed(start);
  }

  // Reconstruct just the missing ancestors of spilled paths. Never resample,
  // advance the grammar, or count these steps as additional generated tokens.
  void advance(std::vector<Node>& front, std::vector<Node>& next) {
    std::vector<qwen::BranchSlot*> lanes;
    std::vector<uint32_t> tokens;
    auto forward = [&]() {
      const auto start = Clock::now();
      const float* rows = model.forward_branches(lanes, tokens);
      stats.decode_ms += elapsed(start);
      stats.shared_evals += lanes.size();
      lanes.clear();
      tokens.clear();
      return rows;
    };
    for (;;) {
      bool replay = false;
      for (auto& n : front) {
        auto* lane = pool.slots[n.slot];
        const size_t offset = lane->pos - req.prompt_ids.size();
        if (offset >= n.tokens.size() - 1) continue;
        replay = true;
        lanes.push_back(lane);
        tokens.push_back(n.tokens[offset]);
        if (lanes.size() == width) {
          if (cancelled()) return;
          stats.replay_evals += lanes.size();
          forward();
        }
      }
      if (!replay) break;
      if (cancelled()) return;
      if (!lanes.empty()) {
        stats.replay_evals += lanes.size();
        forward();
      }
    }
    for (size_t i = 0; i < front.size() && !cancelled(); i += width) {
      const size_t end = std::min(front.size(), i + width);
      for (size_t k = i; k < end; ++k) {
        lanes.push_back(pool.slots[front[k].slot]);
        tokens.push_back(front[k].tokens.back());
      }
      const auto* rows = forward();
      const auto start = Clock::now();
      sample_rows(std::span<Node>(front).subspan(i, end - i), rows, next);
      stats.sample_ms += elapsed(start);
    }
  }

  void prune(std::vector<Node>& next) {
    if (!beam || next.size() <= beam) return;
    std::stable_sort(next.begin(), next.end(), [mode = req.prune_mode](const Node& a, const Node& b) {
      if (mode != PruneMode::Multiplicity) {
        const float x = mode == PruneMode::Logprob ? a.sum_logprob : a.mean_logprob();
        const float y = mode == PruneMode::Logprob ? b.sum_logprob : b.mean_logprob();
        if (x != y) return x > y;
      }
      if (a.seeds.size() != b.seeds.size()) return a.seeds.size() > b.seeds.size();
      if (a.tokens.back() != b.tokens.back()) return a.tokens.back() < b.tokens.back();
      return a.tokens < b.tokens;
    });
    stats.pruned_branches += uint32_t(next.size() - beam);
    for (size_t i = beam; i < next.size(); ++i) finish(next[i], 1);
    next.resize(beam);
  }

  void walk(Node root, bool reuse_prompt) {
    root.state = grammar.start;
    std::vector<Node> front, deferred, next;
    front.push_back(std::move(root));
    bool first = true;
    while (!front.empty() && !cancelled()) {
      @autoreleasepool {
        if (!first) bind(front, deferred);
        query(front, false);
        if (cancelled()) break;
        for (auto& n : front) if (accepted(n)) finish(n, 0);
        std::erase_if(front, [](const Node& n) { return n.seeds.empty(); });
        const size_t base = next.size();
        if (first) {
          first = false;
          const auto start = Clock::now();
          // A forced or terminal grammar root bypasses the sampler entirely.
          if (front.empty() || !decision(front.front()).forced_ids.empty())
            record_root(prepare_candidates(root_logits.data(), model.vocab, req.policy));
          if (!front.empty()) sample_rows(front, root_logits.data(), next);
          stats.sample_ms += elapsed(start);
          // Only now is the confidence decision known. All root children
          // share the same prompt slot until bind() forks the survivors.
          if (!next.empty() && !reuse_prompt) {
            const auto copy_start = Clock::now();
            uint32_t bound = stats.num_seeds;
            if (beam) bound = std::min(bound, beam);
            if (stats.early_exited || req.policy.temperature <= 0 || req.policy.top_k == 1) bound = 1;
            const int slot = pool.root(bound);
            for (auto& child : next) child.slot = slot;
            stats.copy_ms += elapsed(copy_start);
          }
        } else if (!front.empty()) advance(front, next);
        if (!at_limit.empty()) query(at_limit, true);
        if (cancelled()) break;
        front.clear();
        if (beam && !deferred.empty()) {
          // Even with a beam wider than the pool, rank the entire logical
          // depth together. Earlier cohorts will need their paths restored.
          for (size_t i = base; i < next.size(); ++i) next[i].slot = -1;
        } else {
          prune(next);
          front.swap(next);
          stats.max_active_branches = std::max(stats.max_active_branches, uint32_t(front.size() + deferred.size()));
        }
        // Exact mode descends resident subtrees first. Fill vacancies from
        // the most recently deferred siblings, even if depths now differ.
        while (front.size() < pool.slots.size() && !deferred.empty()) {
          front.push_back(std::move(deferred.back()));
          deferred.pop_back();
        }
      }
    }
    for (auto* list : {&front, &next, &deferred, &at_limit})
      for (auto& n : *list) finish(n, 2);
  }

  void run(bool solo) {
    if (req.max_new && !cancelled()) prefill();
    if (solo) {
      // Reuse the immutable prompt only. Every seed has an independent
      // grammar, draw, and single-row decode trajectory, even for equal seeds.
      for (uint32_t i = 0; i < stats.num_seeds; ++i) {
        Node root;
        root.seeds.push_back(i);
        if (!req.max_new || cancelled()) finish(root, cancelled() ? 2 : 1);
        else walk(std::move(root), stats.num_seeds > 1);
      }
    } else {
      Node root;
      root.seeds.resize(stats.num_seeds);
      std::iota(root.seeds.begin(), root.seeds.end(), 0u);
      if (!req.max_new || cancelled()) finish(root, cancelled() ? 2 : 1);
      else walk(std::move(root), false);
    }
    // Stable leaf IDs independent of pool size, visit order and solo mode.
    auto& leaves = result.leaves;
    std::sort(leaves.begin(), leaves.end(), [](const MindLeaf& a, const MindLeaf& b) {
      if (a.tokens != b.tokens) return a.tokens < b.tokens;
      return a.finish_reason < b.finish_reason;
    });
    size_t count = 0;
    for (auto& l : leaves) {
      if (count && leaves[count - 1].tokens == l.tokens && leaves[count - 1].finish_reason == l.finish_reason) {
        auto& seeds = leaves[count - 1].seed_indices;
        seeds.insert(seeds.end(), l.seed_indices.begin(), l.seed_indices.end());
      } else {
        if (&l != &leaves[count]) leaves[count] = std::move(l);
        ++count;
      }
    }
    leaves.resize(count);
    result.seed_to_leaf.resize(stats.num_seeds);
    for (auto& l : leaves) {
      l.leaf_id = stats.distinct_leaves++;
      std::sort(l.seed_indices.begin(), l.seed_indices.end());
      for (uint32_t i : l.seed_indices) result.seed_to_leaf[i] = l.leaf_id;
    }
  }
};

inline MindResult execute(qwen::Model& model, const MindRequest& req, bool solo) {
  MindResult result;
  auto& stats = result.stats;
  const auto start = Clock::now();
  try {
    if (req.prompt_ids.empty() || req.seeds.empty() || req.seeds.size() > 4096)
      throw std::invalid_argument("minds requires a nonempty prompt and 1..4096 seeds");
    if (!req.pool_slots || !req.batch_width || req.batch_width > 16)
      throw std::invalid_argument("minds requires positive pool slots and batch width 1..16");
    if (!req.tmg_path.empty() && req.grammar_cb) throw std::invalid_argument("use only one grammar provider");
    if (!model.fused_layout || !model.ratio || !model.vocab || model.lm_head.N < model.vocab)
      throw std::invalid_argument("minds requires a fused-layout Qwen pack with a full LM head");
    if (std::any_of(req.prompt_ids.begin(), req.prompt_ids.end(), [&](uint32_t id) { return id >= model.vocab; }))
      throw std::invalid_argument("prompt token outside the vocabulary");
    const uint64_t end = uint64_t(req.prompt_ids.size()) + req.max_new;
    if (!model.cache_fits(req.prompt_ids.size()) || end + 64 > UINT32_MAX)
      throw std::invalid_argument("minds prompt or generation exceeds capacity");
    const uint32_t cap = uint32_t(end + 64);
    if (size_t(qwen::VMAX) * (cap / model.ratio) * sizeof(float) > model.scores.length)
      throw std::invalid_argument("insufficient QSA scratch for branch capacity");
    stats.num_seeds = uint32_t(req.seeds.size());
    Engine(model, req, result, cap, solo).run(solo);
  } catch (const std::exception& e) {
    result.error = e.what();
  }
  stats.wall_ms = elapsed(start);
  stats.reduction_factor = double(stats.independent_evals) / std::max<uint64_t>(1, stats.shared_evals);
  if (stats.wall_ms > 0) stats.effective_tok_s = 1000.0 * stats.independent_evals / stats.wall_ms;
  return result;
}

}  // namespace tree_detail

inline MindResult run_thousand_minds(qwen::Model& model, const MindRequest& req) {
  return tree_detail::execute(model, req, false);
}

inline MindResult run_solo_baseline(qwen::Model& model, const MindRequest& req) {
  return tree_detail::execute(model, req, true);
}

}  // namespace dankattn::minds
