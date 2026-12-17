// True Metal 4 Command Encoding backend (MTL4CommandQueue + MTL4CommandBuffer ring +
// MTL4ArgumentTable with redundant-bind elision & pre-baked static tables + bump-allocated
// constant buffer + MTL4VisibilityOptionNone intra-encoder barriers + serialized early commits).
//
// Exposes an Objective-C proxy (`DankMTL4Encoder`) implementing the exact subset of
// MTLComputeCommandEncoder selectors used by DankAttn engines so models can switch between
// Metal 3 and Metal 4 via DANKATTN_MTL4=1 for bit-exact A/B benchmarking without duplicating
// dispatch code.
#pragma once
#include "../mtl.h"
#include "env.h"
#include "pack.h"
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <map>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

@interface DankMTL4Encoder : NSObject {
 @public
  id<MTL4ComputeCommandEncoder> _enc;
  id<MTL4ArgumentTable> _at;
  id<MTL4ArgumentTable> _baked_at;       // non-nil when a pre-baked table is bound for the next dispatch
  id<MTLComputePipelineState> _bound_pso;
  uint64_t _bound_addr[32];
  uint32_t _bound_mask;
  uint8_t* _cbuf_ptr;
  uint64_t _cbuf_gpu;
  size_t _cbuf_off;
  size_t _cbuf_cap;
  bool _auto_barrier;  // true for serial-equivalent mode (barrier before every dispatch > 0)
  bool _dispatched;
  bool _barrier_done;  // true if an explicit barrier was already emitted since the last dispatch
  bool _at_dirty;
  MTL4VisibilityOptions _vis;
  // barrier audit (DANKATTN_AUDIT): bound ranges of the plain table and of the staged baked table
  uint64_t _rng_end[32];
  uint32_t _rng_const;  // indices bound with setBytes (constants)
  uint64_t _bk_a[32], _bk_b[32];
  uint32_t _bk_mask;
}
- (void)auditBaked:(const id<MTLBuffer>*)bufs offsets:(const NSUInteger*)offs count:(uint32_t)count bytesIndex:(uint32_t)bi;
- (void)auditDispatch;
- (void)auditGrid:(MTLSize)g tg:(MTLSize)t ind:(bool)ind;
- (void)resetState;
- (void)setBakedTable:(id<MTL4ArgumentTable>)table;
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state;
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index;
- (void)setBytes:(const void*)bytes length:(NSUInteger)length atIndex:(NSUInteger)index;
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index;
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope;
- (void)dispatchThreadgroups:(MTLSize)grid threadsPerThreadgroup:(MTLSize)tg;
- (void)dispatchThreads:(MTLSize)threads threadsPerThreadgroup:(MTLSize)tg;
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf
                          indirectBufferOffset:(NSUInteger)off
                         threadsPerThreadgroup:(MTLSize)tg;
- (void)endEncoding;
@end

#ifdef DANKATTN_MTL4_IMPL
@implementation DankMTL4Encoder
- (void)resetState {
  _baked_at = nil;
  _bound_pso = nil;
  _bound_mask = 0u;
  _rng_const = 0u;
  _bk_mask = 0u;
  _dispatched = false;
  _barrier_done = false;
  _at_dirty = true;
}
- (void)setBakedTable:(id<MTL4ArgumentTable>)table {
  _baked_at = table;
  _at_dirty = true;
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
  if (state == _bound_pso) return;
  _bound_pso = state;
  [_enc setComputePipelineState:state];
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
  if (__builtin_expect(_baked_at != nil, 0))
    mtl::die("MTL4: setBuffer called after bind_baked() before dispatch");
  const uint64_t addr = buffer ? (buffer.gpuAddress + offset) : 0ull;
  if (index < 32u) {
    _rng_end[index] = buffer ? (buffer.gpuAddress + buffer.length) : 0ull;
    _rng_const &= ~(1u << index);
    const uint32_t bit = 1u << index;
    if ((_bound_mask & bit) && _bound_addr[index] == addr) return;
    _bound_mask |= bit;
    _bound_addr[index] = addr;
  }
  [_at setAddress:addr atIndex:index];
  _at_dirty = true;
}
- (void)setBytes:(const void*)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
  if (__builtin_expect(_baked_at != nil, 0))
    mtl::die("MTL4: setBytes called after bind_baked() before dispatch");
  const size_t aligned = (length + 15u) & ~size_t(15u);
  if (_cbuf_off + aligned > _cbuf_cap) mtl::die("MTL4 constant bump buffer overflow");
  memcpy(_cbuf_ptr + _cbuf_off, bytes, length);
  const uint64_t addr = _cbuf_gpu + _cbuf_off;
  _cbuf_off += aligned;
  if (index < 32u) {
    _bound_mask |= (1u << index);
    _bound_addr[index] = addr;
    _rng_const |= (1u << index);
  }
  [_at setAddress:addr atIndex:index];
  _at_dirty = true;
}
- (void)auditBaked:(const id<MTLBuffer>*)bufs offsets:(const NSUInteger*)offs count:(uint32_t)count bytesIndex:(uint32_t)bi {
  _bk_mask = 0u;
  for (uint32_t i = 0; i < count && i < 32u; i++) {
    if (i == bi || !bufs[i]) continue;
    _bk_a[i] = bufs[i].gpuAddress + (offs ? offs[i] : 0u);
    _bk_b[i] = bufs[i].gpuAddress + bufs[i].length;
    _bk_mask |= 1u << i;
  }
}
- (void)auditDispatch {
  if (!dankattn::audit::recording()) return;
  dankattn::audit::Disp d;
  d.op = dankattn::audit::cur_op();
  d.barrier = _dispatched && (_barrier_done || _auto_barrier);
  d.forced = !_dispatched;  // first dispatch of an encoder: ordered by the command buffer boundary
  auto it = dankattn::audit::psos().find((__bridge const void*)_bound_pso);
  if (it == dankattn::audit::psos().end()) { d.fn = "?"; d.all = true; }
  else {
    d.fn = it->second.fn;
    d.all = it->second.all;
    for (uint32_t i = 0; i < 32u; i++) {
      const uint8_t acc = it->second.acc[i];
      if (!acc) continue;
      if (_baked_at) {
        if (_bk_mask & (1u << i)) d.r.push_back({_bk_a[i], _bk_b[i], acc});
      } else if ((_bound_mask & (1u << i)) && !(_rng_const & (1u << i)) && _bound_addr[i]) {
        d.r.push_back({_bound_addr[i], _rng_end[i], acc});
      }
    }
  }
  d.wbytes = dankattn::audit::cur_bytes();
  d.grouped = dankattn::audit::cur_grouped();
  dankattn::audit::cur_bytes() = 0;
  dankattn::audit::cur_grouped() = 0;
  dankattn::audit::log().push_back(std::move(d));
}
- (void)auditGrid:(MTLSize)g tg:(MTLSize)t ind:(bool)ind {
  if (!dankattn::audit::recording() || dankattn::audit::log().empty()) return;
  auto& d = dankattn::audit::log().back();
  d.g[0] = uint32_t(g.width); d.g[1] = uint32_t(g.height); d.g[2] = uint32_t(g.depth);
  d.t[0] = uint32_t(t.width); d.t[1] = uint32_t(t.height); d.t[2] = uint32_t(t.depth);
  d.ind = ind;
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
  [_enc setThreadgroupMemoryLength:length atIndex:index];
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
  (void)scope;
  if (!_dispatched || _barrier_done) return;
  [_enc barrierAfterEncoderStages:MTLStageDispatch
              beforeEncoderStages:MTLStageDispatch
                visibilityOptions:_vis];
  _barrier_done = true;
}
- (void)dispatchThreadgroups:(MTLSize)grid threadsPerThreadgroup:(MTLSize)tg {
  if (dankattn::audit::on()) { [self auditDispatch]; [self auditGrid:grid tg:tg ind:false]; }
  if (_auto_barrier && _dispatched && !_barrier_done) {
    [_enc barrierAfterEncoderStages:MTLStageDispatch
                beforeEncoderStages:MTLStageDispatch
                  visibilityOptions:_vis];
  }
  if (_baked_at) {
    [_enc setArgumentTable:_baked_at];
    _baked_at = nil;
    _at_dirty = true;
  } else if (_at_dirty) {
    [_enc setArgumentTable:_at];
    _at_dirty = false;
  }
  [_enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
  _dispatched = true;
  _barrier_done = false;
}
- (void)dispatchThreads:(MTLSize)threads threadsPerThreadgroup:(MTLSize)tg {
  if (dankattn::audit::on()) {
    [self auditDispatch];
    [self auditGrid:MTLSizeMake((threads.width + tg.width - 1) / tg.width, (threads.height + tg.height - 1) / tg.height,
                                (threads.depth + tg.depth - 1) / tg.depth) tg:tg ind:false];
  }
  if (_auto_barrier && _dispatched && !_barrier_done) {
    [_enc barrierAfterEncoderStages:MTLStageDispatch
                beforeEncoderStages:MTLStageDispatch
                  visibilityOptions:_vis];
  }
  if (_baked_at) {
    [_enc setArgumentTable:_baked_at];
    _baked_at = nil;
    _at_dirty = true;
  } else if (_at_dirty) {
    [_enc setArgumentTable:_at];
    _at_dirty = false;
  }
  [_enc dispatchThreads:threads threadsPerThreadgroup:tg];
  _dispatched = true;
  _barrier_done = false;
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf
                          indirectBufferOffset:(NSUInteger)off
                         threadsPerThreadgroup:(MTLSize)tg {
  if (dankattn::audit::on()) { [self auditDispatch]; [self auditGrid:MTLSizeMake(0, 0, 0) tg:tg ind:true]; }
  if (_auto_barrier && _dispatched && !_barrier_done) {
    [_enc barrierAfterEncoderStages:MTLStageDispatch
                beforeEncoderStages:MTLStageDispatch
                  visibilityOptions:_vis];
  }
  if (_baked_at) {
    [_enc setArgumentTable:_baked_at];
    _baked_at = nil;
    _at_dirty = true;
  } else if (_at_dirty) {
    [_enc setArgumentTable:_at];
    _at_dirty = false;
  }
  [_enc dispatchThreadgroupsWithIndirectBuffer:(buf.gpuAddress + off) threadsPerThreadgroup:tg];
  _dispatched = true;
  _barrier_done = false;
}
- (void)endEncoding {
  if (_enc) {
    [_enc endEncoding];
    _enc = nil;
  }
  [self resetState];
}
@end
#endif  // DANKATTN_MTL4_IMPL

namespace dankattn {

struct BakedTableKey {
  uint64_t h1 = 0, h2 = 0;
  bool operator==(const BakedTableKey& o) const { return h1 == o.h1 && h2 == o.h2; }
};
struct BakedTableKeyHash {
  size_t operator()(const BakedTableKey& k) const { return size_t(k.h1 ^ (k.h2 * 0x9E3779B97F4A7C15ull)); }
};

struct BlitCopy {
  id<MTLBuffer> src = nil;
  size_t soff = 0;
  id<MTLBuffer> dst = nil;
  size_t doff = 0;
  size_t sz = 0;
};

struct Mtl4Runtime {
  // MAX_CBS command buffers per step: up to FLUSH_CBS from flush() (early commits, unchanged cap) plus the
  // KV pager's CPU-event splits (split_cpu_event), one per sparse layer.
  static constexpr uint32_t MAX_CBS = 48;
  static constexpr uint32_t FLUSH_CBS = 16;
  static constexpr uint32_t SLOTS = 2;
  static constexpr uint32_t MAX_TS = 4096;

  struct StepSlot {
    id<MTL4CommandAllocator> allocs[MAX_CBS] = {};
    id<MTL4CommandBuffer> cbs[MAX_CBS] = {};
    id<MTLBuffer> cbuf = nil;
    uint32_t max_used_cb = 0;
    uint64_t pending_ev = 0;  // 0 if idle; >0 if committed async and not yet awaited
    uint64_t fb_upto = 0;     // fast-path commits made before pending_ev was signaled (fb_wait_reported)
    std::unordered_map<BakedTableKey, id<MTL4ArgumentTable>, BakedTableKeyHash> baked_tables;
  };

  bool enabled = false;
  id<MTLDevice> dev = nil;
  id<MTL4CommandQueue> q4 = nil;
  StepSlot slots[SLOTS];
  uint32_t cur_slot = 0;
  uint32_t cb_idx = 0;
  uint32_t n_flush = 0;  // flush() splits this step (capped at FLUSH_CBS - 1 like before)
  size_t cbuf_cap = 0;
  id<MTL4ArgumentTable> at = nil;
  id<MTLSharedEvent> ev = nil;
  id<MTLEvent> gpu_ev = nil;
  id<MTLResidencySet> own_rs = nil;
  id<MTLResidencySet> unwired_rs = nil;
  id<MTL4CounterHeap> ts_heap = nil;
  double ts_ms_per_tick = 0.0;
  bool ts_step_active = false;
  bool prof_active = false;
  bool prof_open = false;
  bool pending_async = false;

  // ---- Commit feedback. Metal 4 reports a failed command buffer only to a commit feedback handler (there is no
  // cb.error), so every commit carries one. Each commit needs its own MTL4CommitOptions: a reused options object
  // calls its handlers for the first commit only (measured 2026-12-02, macOS 27.0.1: 20 commits, 1 call; fresh
  // options, 20 calls), which is how v2026.12.01's pre-allocated options went silent after the first command
  // buffer. On the default path (fb_level == 0) each commit's feedback block captures a shared_ptr<FbState>
  // and its commit sequence number, setting an atomic error flag on failure and recording its completed seq;
  // no mutex or cv wait. When DANKATTN_MTL4_FB=1/2 is set, the timed handler collects GPU start/end/busy timing
  // and logs slow or all groups.
  struct FbGroup {
    double t_commit0 = 0, s0 = 1e300, e1 = 0, busy = 0, cmax = 0;
    double call0 = 0, returned0 = 0;
    int sent = 0, got = 0;
    NSError* err = nil;
  };
  // Shared across Mtl4Runtime and every in-flight Metal commit feedback block so a late callback after
  // ~Mtl4Runtime() can never touch freed memory.
  static constexpr uint32_t FB_RING = 256;
  struct FbState {
    FbGroup g;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<bool> has_err{false};
    std::atomic<uint64_t> sent_n{0}, done_n{0};
    std::atomic<uint64_t> completed_seq[FB_RING]{};
    // GPU span of the current step from commit feedback (GPUStartTime/GPUEndTime of every command buffer it
    // committed). The heap timestamps at indices 0/1 are not ordered after the step's concurrent dispatches, so
    // on a long step (prefill) the end mark can land well before the last kernel finishes (measured 2026-12-04:
    // 231-1014 ms for the same 8K prefill whose legacy-queue span is a steady ~1,095 ms). Reset in begin().
    std::atomic<double> step_s0{1e300}, step_e1{0.0};
    NSError* err = nil;
    static void atomic_min(std::atomic<double>& a, double v) {
      double c = a.load(std::memory_order_relaxed);
      while (v < c && !a.compare_exchange_weak(c, v, std::memory_order_relaxed)) {}
    }
    static void atomic_max(std::atomic<double>& a, double v) {
      double c = a.load(std::memory_order_relaxed);
      while (v > c && !a.compare_exchange_weak(c, v, std::memory_order_relaxed)) {}
    }
    static void atomic_max_u64(std::atomic<uint64_t>& a, uint64_t v) {
      uint64_t c = a.load(std::memory_order_relaxed);
      while (v > c && !a.compare_exchange_weak(c, v, std::memory_order_release, std::memory_order_relaxed)) {}
    }
  };
  int fb_level = 0;
  const char* fb_tag = "mtl4";
  uint64_t fb_id = 0;
  std::shared_ptr<FbState> fb_ = std::make_shared<FbState>();
  void (^fb_timed_handler)(id<MTL4CommitFeedback>) = nil;
  MTL4CommitOptions* fb_options(void (^h)(id<MTL4CommitFeedback>)) {
    MTL4CommitOptions* o = [MTL4CommitOptions new];
    [o addFeedbackHandler:h];
    return o;
  }

  ~Mtl4Runtime() {
    if (!enabled) return;
    if (pending_async) wait_pending();
    wait_copies();
    if (ev && ev_val > 0 && ev.signaledValue < ev_val) {
      const double t0 = dankattn::host_now();
      while (ev.signaledValue < ev_val && !fb_->has_err.load(std::memory_order_acquire)) {
        if (dankattn::host_now() - t0 > 10.0) break;
        [ev waitUntilSignaledValue:ev_val timeoutMS:100];
      }
    }
    if (fb_level == 0) {
      fb_wait_reported(fb_->sent_n.load(std::memory_order_acquire), /*die_on_err=*/false);
    } else {
      std::unique_lock<std::mutex> lk(fb_->mu);
      if (fb_->g.sent > fb_->g.got) {
        fb_->cv.wait_for(lk, std::chrono::seconds(10), [&] { return fb_->g.got >= fb_->g.sent; });
      }
    }
  }

  void check_fb_error() {
    if (!fb_->has_err.load(std::memory_order_acquire)) return;
    NSError* err = nil;
    {
      std::lock_guard<std::mutex> lk(fb_->mu);
      err = fb_->err;
      fb_->err = nil;
      fb_->has_err.store(false, std::memory_order_release);
    }
    if (err) mtl::die((std::string(fb_tag) + ": MTL4 command buffer failed").c_str(), err);
  }
  // Fast path: wait until the first `upto` fast commits have reported (their command buffers already finished:
  // the caller waited for an event signaled after them), then check the error flag.
  uint64_t fb_acked_seq = 0;  // highest fast-path seq already reported or timed out (host thread only)
  void fb_wait_reported(uint64_t upto, bool die_on_err = true) {
    if (fb_level != 0) return;  // the timed path waits for its feedback in fb_finish
    auto advance = [&]() {
      while (fb_acked_seq < upto) {
        const uint64_t next = fb_acked_seq + 1u;
        if (fb_->completed_seq[next & (FB_RING - 1u)].load(std::memory_order_acquire) < next) break;
        fb_acked_seq = next;
      }
    };
    advance();
    if (fb_acked_seq < upto) {
      const double t0 = dankattn::host_now();
      while (fb_acked_seq < upto) {
        if (dankattn::host_now() - t0 > 10.0) {
          fprintf(stderr, "%s: MTL4 commit feedback missing after 10 s (%llu of %llu)\n", fb_tag,
                  (unsigned long long)fb_acked_seq, (unsigned long long)upto);
          if (die_on_err) mtl::die((std::string(fb_tag) + ": MTL4 commit feedback timed out").c_str());
          fb_acked_seq = upto;
          break;
        }
        std::this_thread::yield();
        advance();
      }
    }
    if (die_on_err) check_fb_error();
  }
  void fb_commit(id<MTL4CommandBuffer> cb) {
    id<MTL4CommandBuffer> one[1] = {cb};
    if (fb_level == 0) {
      const uint64_t seq = fb_->sent_n.fetch_add(1, std::memory_order_relaxed) + 1u;
      std::shared_ptr<FbState> st = fb_;
      [q4 commit:one count:1 options:fb_options(^(id<MTL4CommitFeedback> f) {
        const double gs = f.GPUStartTime, ge = f.GPUEndTime;
        if (gs > 0 && ge >= gs) {
          FbState::atomic_min(st->step_s0, gs);
          FbState::atomic_max(st->step_e1, ge);
        }
        if (f.error) {
          std::lock_guard<std::mutex> lk(st->mu);
          if (!st->err) st->err = f.error;
          st->has_err.store(true, std::memory_order_release);
        }
        // after the error flag: a waiter that sees this seq also sees the flag
        FbState::atomic_max_u64(st->completed_seq[seq & (FB_RING - 1u)], seq);
        st->done_n.fetch_add(1, std::memory_order_release);
      })];
      return;
    }
    bool first;
    {
      std::lock_guard<std::mutex> lk(fb_->mu);
      first = fb_->g.sent++ == 0;
      if (first) fb_->g.t_commit0 = dankattn::host_now();
    }
    MTL4CommitOptions* opts = fb_options(fb_timed_handler);
    const double call = first ? dankattn::host_now() : 0;
    [q4 commit:one count:1 options:opts];
    if (first) {
      const double returned = dankattn::host_now();
      std::lock_guard<std::mutex> lk(fb_->mu);
      fb_->g.call0 = call;
      fb_->g.returned0 = returned;
    }
  }
  // Wait for feedback when timed logging is enabled; on the default fast path only check the atomic error flag.
  void fb_finish(double t_wake) {
    if (fb_level == 0) {
      check_fb_error();
      return;
    }
    std::unique_lock<std::mutex> lk(fb_->mu);
    FbGroup& g = fb_->g;
    if (g.sent == 0) return;
    if (!fb_->cv.wait_for(lk, std::chrono::seconds(10), [&] { return g.got >= g.sent; }))
      fprintf(stderr, "%s: MTL4 commit feedback missing after 10 s (%d of %d)\n", fb_tag, g.got, g.sent);
    fb_id++;
    const double queue = (g.s0 - g.t_commit0) * 1e3, span = (g.e1 - g.s0) * 1e3;
    const double wall = t_wake > 0 ? (t_wake - g.t_commit0) * 1e3 : -1.0;
    if (g.err || fb_level >= 2 || (fb_level >= 1 && queue > 50.0)) {
      fprintf(stderr, "mtl4-fb #%llu %s n=%d queue=%.2f span=%.2f busy=%.2f maxcb=%.2f wall=%.2f err=%s\n",
              (unsigned long long)fb_id, fb_tag, g.got, queue, span, g.busy * 1e3, g.cmax * 1e3, wall,
              g.err ? [[NSString stringWithFormat:@"%@/%ld", g.err.domain, (long)g.err.code] UTF8String] : "none");
      // GPUStartTime may precede the return from commit. Keep that overlap signed.
      // Multiple commands have no guaranteed mapping from earliest start to first call.
      if (!g.err && g.sent == 1 && g.got == 1 && g.s0 > 0 && g.s0 <= g.e1 &&
          g.call0 >= g.t_commit0 && g.returned0 >= g.call0)
        fprintf(stderr, "mtl4-submit #%llu prep_ms=%.3f commit_ms=%.3f after_return_ms=%.3f\n",
                (unsigned long long)fb_id, (g.call0 - g.t_commit0) * 1e3,
                (g.returned0 - g.call0) * 1e3, (g.s0 - g.returned0) * 1e3);
    }
    NSError* err = g.err;
    g = FbGroup{};
    lk.unlock();
    if (err) mtl::die((std::string(fb_tag) + ": MTL4 command buffer failed").c_str(), err);
  }
  uint32_t prof_idx = 2;
  bool prof_mark_started = false;
  std::vector<std::string> prof_names;
  uint64_t ev_val = 0;
  uint64_t gpu_ev_val = 0;
  id<MTL4ComputeCommandEncoder> cur_enc = nil;
  DankMTL4Encoder* proxy = nil;

  void init(id<MTLDevice> d, size_t cbuf_bytes = 4u << 20, uint32_t max_bufs = 32) {
    enabled = true;
    dev = d;
    cbuf_cap = cbuf_bytes;
    if (const char* fe = getenv("DANKATTN_MTL4_FB")) fb_level = atoi(fe);
    q4 = [dev newMTL4CommandQueue];
    if (!q4) mtl::die("newMTL4CommandQueue failed");
    for (uint32_t s = 0; s < SLOTS; s++) {
      for (uint32_t i = 0; i < MAX_CBS; i++) {
        slots[s].allocs[i] = [dev newCommandAllocator];
        slots[s].cbs[i] = [dev newCommandBuffer];
        if (!slots[s].allocs[i] || !slots[s].cbs[i]) mtl::die("MTL4 allocator/commandBuffer alloc failed");
      }
      slots[s].cbuf = [dev newBufferWithLength:cbuf_bytes options:MTLResourceStorageModeShared];
      if (!slots[s].cbuf) mtl::die("MTL4 cbuf alloc failed");
    }
    ev = [dev newSharedEvent];
    if (!ev) mtl::die("MTL4 newSharedEvent failed");
    gpu_ev = [dev newEvent];
    if (!gpu_ev) mtl::die("MTL4 newEvent failed");

    std::shared_ptr<FbState> st = fb_;
    fb_timed_handler = ^(id<MTL4CommitFeedback> f) {
      std::lock_guard<std::mutex> lk(st->mu);
      FbGroup& g = st->g;
      const double s = f.GPUStartTime, e = f.GPUEndTime;
      if (s > 0 && e >= s) {
        FbState::atomic_min(st->step_s0, s);
        FbState::atomic_max(st->step_e1, e);
      }
      if (s > 0 && s < g.s0) g.s0 = s;
      if (e > g.e1) g.e1 = e;
      if (s > 0 && e > s) { g.busy += e - s; if (e - s > g.cmax) g.cmax = e - s; }
      if (f.error && !g.err) {
        g.err = f.error;
        st->err = f.error;
        st->has_err.store(true, std::memory_order_release);
      }
      g.got++;
      st->cv.notify_all();
    };

    NSError* err = nil;
    MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
    atd.maxBufferBindCount = max_bufs;
    at = [dev newArgumentTableWithDescriptor:atd error:&err];
    if (!at) mtl::die("newArgumentTable failed", err);
    MTL4CounterHeapDescriptor* chd = [MTL4CounterHeapDescriptor new];
    chd.type = MTL4CounterHeapTypeTimestamp;
    chd.count = MAX_TS;
    ts_heap = [dev newCounterHeapWithDescriptor:chd error:&err];
    if (ts_heap) {
      const uint64_t freq = [dev queryTimestampFrequency];
      ts_ms_per_tick = (freq > 0) ? (1000.0 / double(freq)) : 0.0;
    }
    MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
    rsd.label = @"dankattn-mtl4-internal";
    own_rs = [dev newResidencySetWithDescriptor:rsd error:&err];
    if (!own_rs) mtl::die("MTL4 own_rs failed", err);
    for (uint32_t s = 0; s < SLOTS; s++) [own_rs addAllocation:slots[s].cbuf];
    [own_rs commit];
    [own_rs requestResidency];
    [q4 addResidencySet:own_rs];
    proxy = [DankMTL4Encoder new];
    proxy->_at = at;
    proxy->_cbuf_ptr = (uint8_t*)slots[0].cbuf.contents;
    proxy->_cbuf_gpu = slots[0].cbuf.gpuAddress;
    proxy->_cbuf_cap = cbuf_bytes;
    [proxy resetState];
  }

  // Bake a static argument table once (e.g., per-layer weight + fixed scratch bindings).
  id<MTL4ArgumentTable> bake_table(const uint64_t* addrs, uint32_t count) {
    if (!enabled || !dev) return nil;
    NSError* err = nil;
    MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
    atd.maxBufferBindCount = count;
    id<MTL4ArgumentTable> tbl = [dev newArgumentTableWithDescriptor:atd error:&err];
    if (!tbl) mtl::die("bake_table newArgumentTable failed", err);
    for (uint32_t i = 0; i < count; i++) [tbl setAddress:addrs[i] atIndex:i];
    return tbl;
  }

  // Bind a pre-baked static MTL4ArgumentTable with a single dynamic setBytes slot.
  // Hashes buffer pointers + offsets in pure C++ (0 Obj-C calls on cache hit), copies `bytes`
  // into the bump constant buffer, updates only `bytes_idx`, and stages the table on `proxy`.
  void bind_baked(const id<MTLBuffer>* bufs, const NSUInteger* offs, uint32_t count,
                  uint32_t bytes_idx, const void* bytes, size_t bytes_len) {
    uint64_t h1 = 1469598103934665603ull ^ (uint64_t(count) << 8) ^ uint64_t(bytes_idx);
    uint64_t h2 = 0x9E3779B97F4A7C15ull ^ uint64_t(count);
    for (uint32_t i = 0; i < count; i++) {
      if (i == bytes_idx) continue;
      const uint64_t p = (uint64_t)(uintptr_t)(__bridge const void*)bufs[i];
      const uint64_t o = uint64_t(offs ? offs[i] : 0u);
      h1 ^= p; h1 *= 1099511628211ull;
      h1 ^= o; h1 *= 1099511628211ull;
      h2 = (h2 ^ (p + 0x9E3779B97F4A7C15ull + (h2 << 6) + (h2 >> 2))) ^ (o * 0xBF58476D1CE4E5B9ull);
    }
    BakedTableKey key{h1, h2};
    auto& bt = slots[cur_slot].baked_tables;
    id<MTL4ArgumentTable> tbl = nil;
    auto it = bt.find(key);
    if (it != bt.end()) {
      tbl = it->second;
    } else {
      uint64_t addrs[32] = {};
      for (uint32_t i = 0; i < count && i < 32u; i++) {
        if (i == bytes_idx) continue;
        addrs[i] = bufs[i] ? (bufs[i].gpuAddress + (offs ? offs[i] : 0u)) : 0ull;
      }
      tbl = bake_table(addrs, count);
      bt.emplace(key, tbl);
    }
    const size_t aligned = (bytes_len + 15u) & ~size_t(15u);
    if (proxy->_cbuf_off + aligned > proxy->_cbuf_cap) mtl::die("MTL4 constant bump buffer overflow");
    memcpy(proxy->_cbuf_ptr + proxy->_cbuf_off, bytes, bytes_len);
    const uint64_t caddr = proxy->_cbuf_gpu + proxy->_cbuf_off;
    proxy->_cbuf_off += aligned;
    [tbl setAddress:caddr atIndex:bytes_idx];
    [proxy setBakedTable:tbl];
    if (audit::on()) [proxy auditBaked:bufs offsets:offs count:count bytesIndex:bytes_idx];
  }

  // Drop cached baked argument tables (call if any buffer previously passed to bind_baked() is
  // freed/reallocated, since cache keys hash Obj-C buffer pointer identity for 0-ObjC-call hits).
  void clear_baked_tables() {
    for (uint32_t s = 0; s < SLOTS; s++) slots[s].baked_tables.clear();
  }

  void add_residency_set(id<MTLResidencySet> rs) {
    if (enabled && q4 && rs) [q4 addResidencySet:rs];
  }

  void remove_residency_set(id<MTLResidencySet> rs) {
    if (enabled && q4 && rs) [q4 removeResidencySet:rs];
  }

  void add_buffers(const std::vector<id<MTLBuffer>>& bufs) {
    if (!enabled || !own_rs || bufs.empty()) return;
    for (id<MTLBuffer> b : bufs) if (b) [own_rs addAllocation:b];
    [own_rs commit];
    [own_rs requestResidency];
  }

  void remove_buffers(const std::vector<id<MTLBuffer>>& bufs) {
    if (!enabled || !own_rs || bufs.empty()) return;
    for (id<MTLBuffer> b : bufs) if (b) [own_rs removeAllocation:b];
    [own_rs commit];
  }

  // Register buffers with the MTL4 command queue without pinning them in wired RAM
  // (e.g. unwired drafter or vision weight files).
  void add_unwired_buffers(const std::vector<id<MTLBuffer>>& bufs) {
    if (!enabled || !q4 || bufs.empty()) return;
    if (!unwired_rs) {
      NSError* err = nil;
      MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
      rsd.label = @"dankattn-mtl4-unwired";
      unwired_rs = [dev newResidencySetWithDescriptor:rsd error:&err];
      if (!unwired_rs) mtl::die("MTL4 unwired_rs failed", err);
      [q4 addResidencySet:unwired_rs];
    }
    for (id<MTLBuffer> b : bufs) if (b) [unwired_rs addAllocation:b];
    [unwired_rs commit];
  }

  void remove_unwired_buffers(const std::vector<id<MTLBuffer>>& bufs) {
    if (!enabled || !unwired_rs || bufs.empty()) return;
    for (id<MTLBuffer> b : bufs)
      if (b) [unwired_rs removeAllocation:b];
    [unwired_rs commit];
  }

  void add_heap(id<MTLHeap> h) {
    if (!enabled || !own_rs || !h) return;
    [own_rs addAllocation:h];
    [own_rs commit];
    [own_rs requestResidency];
  }

  void wait_event(uint64_t target) {
    // Hybrid spin-then-block: spin briefly (default 1.5 ms, covering fast decode steps without the
    // ~0.07 ms OS wake-up cost), then fall back to blocking wait so long prefills don't burn a CPU core.
    // DANKATTN_SPIN_WAIT=0 sleeps immediately; DANKATTN_SPIN_US=0 restores unbounded spin.
    static const bool spin = !(getenv("DANKATTN_SPIN_WAIT") && atoi(getenv("DANKATTN_SPIN_WAIT")) == 0);
    static const double spin_s = getenv("DANKATTN_SPIN_US") ? (atof(getenv("DANKATTN_SPIN_US")) * 1e-6) : 0.0015;
    if (spin && ev.signaledValue < target) {
      const double t0 = spin_s > 0.0 ? dankattn::host_now() : 0.0;
      uint32_t iters = 0u;
      while (ev.signaledValue < target && !fb_->has_err.load(std::memory_order_acquire)) {
#if defined(__arm64__)
        __asm__ __volatile__("yield");
#endif
        if (spin_s > 0.0 && (++iters & 1023u) == 0u && (dankattn::host_now() - t0) >= spin_s) break;
      }
    }
    while (ev.signaledValue < target) {
      check_fb_error();
      [ev waitUntilSignaledValue:target timeoutMS:100];
    }
    check_fb_error();
  }

  void wait_pending() {
    if (!pending_async) return;
    uint64_t target = 0, upto = 0;
    for (uint32_t s = 0; s < SLOTS; s++) {
      if (slots[s].pending_ev > target) target = slots[s].pending_ev;
      if (slots[s].pending_ev > 0 && slots[s].fb_upto > upto) upto = slots[s].fb_upto;
    }
    if (target > 0) wait_event(target);
    fb_wait_reported(upto);
    for (uint32_t s = 0; s < SLOTS; s++) slots[s].pending_ev = 0;
    pending_async = false;
    fb_finish(0);
  }

  // Wait until slots[cur_slot] is idle (safe to overwrite per-slot CPU->GPU staging buffers before begin()).
  void ensure_cur_slot_idle() {
    if (!enabled) return;
    if (slots[cur_slot].pending_ev > 0) {
      wait_event(slots[cur_slot].pending_ev);
      fb_wait_reported(slots[cur_slot].fb_upto);
      slots[cur_slot].pending_ev = 0;
      bool any = false;
      for (uint32_t s = 0; s < SLOTS; s++) if (slots[s].pending_ev > 0) any = true;
      pending_async = any;
    } else {
      check_fb_error();
    }
  }

  id<MTLComputeCommandEncoder> begin(bool auto_barrier,
                                     MTL4VisibilityOptions vis = MTL4VisibilityOptionNone,
                                     bool record_ts = false,
                                     bool prof = false) {
    // Only stall if the target slot is itself still in flight (or if timed feedback / shared ts_heap is active).
    if (pending_async && (record_ts || prof || fb_level > 0)) {
      wait_pending();
    } else if (slots[cur_slot].pending_ev > 0) {
      wait_event(slots[cur_slot].pending_ev);
      fb_wait_reported(slots[cur_slot].fb_upto);
      slots[cur_slot].pending_ev = 0;
      bool any = false;
      for (uint32_t s = 0; s < SLOTS; s++) if (slots[s].pending_ev > 0) any = true;
      pending_async = any;
    } else {
      check_fb_error();
    }
    StepSlot& sl = slots[cur_slot];
    for (uint32_t i = 0; i <= sl.max_used_cb && i < MAX_CBS; i++) [sl.allocs[i] reset];
    cb_idx = 0;
    n_flush = 0;
    sl.max_used_cb = 0;
    ts_step_active = (record_ts || prof) && ts_heap != nil && ts_ms_per_tick > 0.0;
    fb_->step_s0.store(1e300, std::memory_order_relaxed);
    fb_->step_e1.store(0.0, std::memory_order_relaxed);
    prof_active = prof && ts_step_active;
    prof_open = false;
    prof_mark_started = false;
    prof_idx = 2u;
    prof_names.clear();
    [sl.cbs[0] beginCommandBufferWithAllocator:sl.allocs[0]];
    cur_enc = [sl.cbs[0] computeCommandEncoder];
    if (ts_step_active) {
      [cur_enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ts_heap atIndex:0];
    }
    if (prof_active) {
      [cur_enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ts_heap atIndex:2];
      prof_mark_started = true;
    }
    proxy->_enc = cur_enc;
    proxy->_cbuf_ptr = (uint8_t*)sl.cbuf.contents;
    proxy->_cbuf_gpu = sl.cbuf.gpuAddress;
    proxy->_cbuf_cap = cbuf_cap;
    proxy->_cbuf_off = 0;
    proxy->_auto_barrier = auto_barrier;
    proxy->_vis = vis;
    [proxy resetState];
    return (id<MTLComputeCommandEncoder>)proxy;
  }

  void prof_end_op() {
    if (prof_open && cur_enc && ts_heap) {
      [cur_enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                    intoHeap:ts_heap
                                     atIndex:(prof_idx - 1u)];
      prof_open = false;
    }
  }

  void prof_begin_op(const char* name) {
    if (!prof_active || !cur_enc || !ts_heap) return;
    prof_end_op();
    if (prof_idx + 2u > MAX_TS) return;
    [cur_enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                  intoHeap:ts_heap
                                   atIndex:prof_idx];
    prof_idx += 2u;
    prof_names.emplace_back(name);
    prof_open = true;
  }

  // Post-op timestamp marker for engines that attribute each span after its dispatches (Inkling2, ERNIE-5.5).
  void prof_mark(const char* name) {
    if (!prof_active || !cur_enc || !ts_heap || !prof_mark_started) return;
    if (prof_idx + 1u >= MAX_TS) return;
    prof_idx++;
    [cur_enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                  intoHeap:ts_heap
                                   atIndex:prof_idx];
    prof_names.emplace_back(name);
  }

  void resolve_prof_marks(std::map<std::string, double>& out) const {
    if (!prof_active || prof_names.empty() || !ts_heap || !prof_mark_started) return;
    const size_t n = prof_names.size();
    NSData* d = [ts_heap resolveCounterRange:NSMakeRange(2, n + 1)];
    if (!d || d.length < (n + 1) * sizeof(MTL4TimestampHeapEntry)) return;
    const MTL4TimestampHeapEntry* ts = (const MTL4TimestampHeapEntry*)d.bytes;
    for (size_t i = 0; i < n; i++) {
      const uint64_t t0 = ts[i].timestamp;
      const uint64_t t1 = ts[i + 1].timestamp;
      if (t1 >= t0) out[prof_names[i]] += double(t1 - t0) * ts_ms_per_tick;
    }
  }

  void resolve_prof(std::map<std::string, double>& out) const {
    if (!prof_active || prof_names.empty() || !ts_heap) return;
    const size_t n = prof_names.size();
    NSData* d = [ts_heap resolveCounterRange:NSMakeRange(2, n * 2)];
    if (!d || d.length < n * 2 * sizeof(MTL4TimestampHeapEntry)) return;
    const MTL4TimestampHeapEntry* ts = (const MTL4TimestampHeapEntry*)d.bytes;
    for (size_t i = 0; i < n; i++) {
      const uint64_t t0 = ts[2 * i].timestamp;
      const uint64_t t1 = ts[2 * i + 1].timestamp;
      if (t1 >= t0) out[prof_names[i]] += double(t1 - t0) * ts_ms_per_tick;
    }
  }

  // Early-commit the current MTL4CommandBuffer and open the next one in the ring, inserting
  // a GPU-only MTLEvent barrier so GPU execution stays strictly in-order while CPU encoding
  // overlaps with GPU execution of earlier layers.
  id<MTLComputeCommandEncoder> flush() {
    if (!enabled || n_flush + 1u >= FLUSH_CBS || cb_idx + 1u >= MAX_CBS) return (id<MTLComputeCommandEncoder>)proxy;
    n_flush++;
    StepSlot& sl = slots[cur_slot];
    const bool ab = proxy->_auto_barrier;
    prof_end_op();
    [proxy endEncoding];
    [sl.cbs[cb_idx] endCommandBuffer];
    fb_commit(sl.cbs[cb_idx]);
    const uint64_t mid = ++gpu_ev_val;
    [q4 signalEvent:gpu_ev value:mid];
    [q4 waitForEvent:gpu_ev value:mid];
    cb_idx++;
    if (cb_idx > sl.max_used_cb) sl.max_used_cb = cb_idx;
    [sl.cbs[cb_idx] beginCommandBufferWithAllocator:sl.allocs[cb_idx]];
    cur_enc = [sl.cbs[cb_idx] computeCommandEncoder];
    proxy->_enc = cur_enc;
    proxy->_auto_barrier = ab;
    [proxy resetState];
    return (id<MTLComputeCommandEncoder>)proxy;
  }

  // Commit what is encoded, then make the GPU wait for the host: the queue signals `e` = sig once everything
  // committed so far has finished, and later command buffers wait until the host sets `e` to ack. The host
  // keeps encoding meanwhile (KV pager: page in what a sparse layer's top-k selected, then ack).
  id<MTLComputeCommandEncoder> split_cpu_event(id<MTLSharedEvent> e, uint64_t sig, uint64_t ack) {
    if (!enabled) return (id<MTLComputeCommandEncoder>)proxy;
    if (cb_idx + 1u >= MAX_CBS) mtl::die("MTL4 split_cpu_event: out of command buffers for this step");
    StepSlot& sl = slots[cur_slot];
    const bool ab = proxy->_auto_barrier;
    prof_end_op();
    [proxy endEncoding];
    [sl.cbs[cb_idx] endCommandBuffer];
    fb_commit(sl.cbs[cb_idx]);
    [q4 signalEvent:e value:sig];
    [q4 waitForEvent:e value:ack];
    cb_idx++;
    if (cb_idx > sl.max_used_cb) sl.max_used_cb = cb_idx;
    [sl.cbs[cb_idx] beginCommandBufferWithAllocator:sl.allocs[cb_idx]];
    cur_enc = [sl.cbs[cb_idx] computeCommandEncoder];
    proxy->_enc = cur_enc;
    proxy->_auto_barrier = ab;
    [proxy resetState];
    return (id<MTLComputeCommandEncoder>)proxy;
  }

  void copy_buffers(std::initializer_list<BlitCopy> copies) {
    if (!cur_enc || copies.size() == 0) return;
    if (proxy->_dispatched) {
      [cur_enc barrierAfterEncoderStages:MTLStageDispatch
                     beforeEncoderStages:MTLStageBlit
                       visibilityOptions:(MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias)];
    }
    for (const auto& c : copies) {
      [cur_enc copyFromBuffer:c.src sourceOffset:c.soff toBuffer:c.dst destinationOffset:c.doff size:c.sz];
    }
    [cur_enc barrierAfterEncoderStages:MTLStageBlit
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:(MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias)];
    // The Blit->Dispatch barrier above already orders prior dispatches and these blits before the next dispatch.
    proxy->_barrier_done = true;
  }

  // ---- State copies (checkpoints, snapshots) committed to q4 without a CPU wait. They used to go to the legacy
  // queue, which nothing orders against q4: the next step could overwrite recurrent state the copy had not read
  // yet. Now the copy is its own q4 command buffer (after all earlier q4 work), and the next step encodes
  // fence_copies() right before its first write to that state, so everything before that point still overlaps
  // the copy. wait_copies() is the CPU side, for host writes (reset) and legacy-queue readers of the blobs.
  static constexpr uint32_t CP_RING = 4;
  id<MTL4CommandAllocator> cp_alloc[CP_RING] = {};
  id<MTL4CommandBuffer> cp_cb[CP_RING] = {};
  uint64_t cp_slot_val[CP_RING] = {};
  id<MTLSharedEvent> cp_ev = nil;
  uint64_t cp_val = 0;
  bool cp_pending = false;  // a copy was committed that no encoded step is fenced behind yet

  void cp_wait(uint64_t v) {
    while (cp_ev.signaledValue < v) {
      check_fb_error();
      [cp_ev waitUntilSignaledValue:v timeoutMS:100];
    }
  }
  void copy_async(const std::vector<BlitCopy>& cps) {
    if (!enabled || cps.empty()) return;
    if (!cp_ev) {
      cp_ev = [dev newSharedEvent];
      for (uint32_t i = 0; i < CP_RING; i++) { cp_alloc[i] = [dev newCommandAllocator]; cp_cb[i] = [dev newCommandBuffer]; }
    }
    const uint32_t i = uint32_t(cp_val % CP_RING);
    if (cp_slot_val[i]) cp_wait(cp_slot_val[i]);  // the allocator is reused only once its last copy finished
    [cp_alloc[i] reset];
    [cp_cb[i] beginCommandBufferWithAllocator:cp_alloc[i]];
    id<MTL4ComputeCommandEncoder> e = [cp_cb[i] computeCommandEncoder];
    [e barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                  beforeStages:MTLStageBlit
             visibilityOptions:MTL4VisibilityOptionDevice];
    for (const auto& c : cps)
      if (c.sz) [e copyFromBuffer:c.src sourceOffset:c.soff toBuffer:c.dst destinationOffset:c.doff size:c.sz];
    [e endEncoding];
    [cp_cb[i] endCommandBuffer];
    fb_commit(cp_cb[i]);
    const uint64_t v = ++cp_val;
    [q4 signalEvent:cp_ev value:v];
    cp_slot_val[i] = v;
    cp_pending = true;
  }
  // In the step being encoded: work encoded after this waits for every state copy committed before it.
  void fence_copies() {
    if (!cp_pending || !cur_enc) return;
    [cur_enc barrierAfterQueueStages:MTLStageBlit
                        beforeStages:(MTLStageDispatch | MTLStageBlit)
                   visibilityOptions:MTL4VisibilityOptionDevice];
    cp_pending = false;
  }
  void wait_copies() {
    if (cp_ev && cp_val) cp_wait(cp_val);
  }

  void commit_async() {
    StepSlot& sl = slots[cur_slot];
    prof_end_op();
    if (ts_step_active && cur_enc) {
      [cur_enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ts_heap atIndex:1];
    }
    [proxy endEncoding];
    cur_enc = nil;
    [sl.cbs[cb_idx] endCommandBuffer];
    fb_commit(sl.cbs[cb_idx]);
    // Order the next step's GPU work after this async commit on q4 without stalling the CPU.
    const uint64_t gmid = ++gpu_ev_val;
    [q4 signalEvent:gpu_ev value:gmid];
    [q4 waitForEvent:gpu_ev value:gmid];
    const uint64_t target = ++ev_val;
    [q4 signalEvent:ev value:target];
    sl.pending_ev = target;
    sl.fb_upto = fb_->sent_n.load(std::memory_order_relaxed);
    pending_async = true;
    cur_slot = (cur_slot + 1u) % SLOTS;
  }

  // Early-commit the current MTL4CommandBuffer, signal a CPU-visible MTLSharedEvent (without
  // stalling the GPU!), and open the next command buffer ordered behind it on q4. Optionally
  // writes a mid-step GPU timestamp at index 2 so verify vs commit+draft time can be split.
  id<MTLComputeCommandEncoder> flush_and_signal(id<MTLSharedEvent> sev, uint64_t val, bool record_mid_ts = false,
                                                uint64_t* out_fb_seq = nullptr) {
    if (!enabled) return (id<MTLComputeCommandEncoder>)proxy;
    if (cb_idx + 1u >= MAX_CBS) mtl::die("MTL4: flush_and_signal exceeded MAX_CBS");
    StepSlot& sl = slots[cur_slot];
    const bool ab = proxy->_auto_barrier;
    prof_end_op();
    if (record_mid_ts && ts_step_active && cur_enc && !prof_active) {
      [cur_enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ts_heap atIndex:2];
    }
    [proxy endEncoding];
    [sl.cbs[cb_idx] endCommandBuffer];
    fb_commit(sl.cbs[cb_idx]);
    if (out_fb_seq) *out_fb_seq = fb_->sent_n.load(std::memory_order_relaxed);
    const uint64_t mid = ++gpu_ev_val;
    [q4 signalEvent:gpu_ev value:mid];
    [q4 signalEvent:sev value:val];
    [q4 waitForEvent:gpu_ev value:mid];
    cb_idx++;
    if (cb_idx > sl.max_used_cb) sl.max_used_cb = cb_idx;
    [sl.cbs[cb_idx] beginCommandBufferWithAllocator:sl.allocs[cb_idx]];
    cur_enc = [sl.cbs[cb_idx] computeCommandEncoder];
    proxy->_enc = cur_enc;
    proxy->_auto_barrier = ab;
    [proxy resetState];
    return (id<MTLComputeCommandEncoder>)proxy;
  }

  // Commit the final command buffer of a step and signal `ev` without waiting yet; pair with wait_deferred().
  uint64_t commit_deferred(uint64_t& out_fb_upto) {
    StepSlot& sl = slots[cur_slot];
    prof_end_op();
    if (ts_step_active && cur_enc) {
      [cur_enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ts_heap atIndex:1];
    }
    [proxy endEncoding];
    cur_enc = nil;
    [sl.cbs[cb_idx] endCommandBuffer];
    fb_commit(sl.cbs[cb_idx]);
    out_fb_upto = fb_->sent_n.load(std::memory_order_relaxed);
    const uint64_t target = ++ev_val;
    [q4 signalEvent:ev value:target];
    return target;
  }

  void wait_deferred(uint64_t target, uint64_t fb_upto, double* out_tot_ms = nullptr, double* out_mid_ms = nullptr) {
    wait_event(target);
    // The verify CB finished ~1.2 ms ago (before df2_draft), so waiting on fb_upto-1 checks verify's feedback
    // immediately without stalling the critical path for the draft CB's async feedback thread; the draft CB's
    // feedback is checked on the next round before any subsequent tokens are streamed.
    static const bool fb_defer = !(getenv("DANKATTN_FB_DEFER") && atoi(getenv("DANKATTN_FB_DEFER")) == 0);
    const uint64_t wait_upto = (fb_defer && fb_level == 0 && fb_upto > 0) ? (fb_upto - 1u) : fb_upto;
    fb_wait_reported(wait_upto);
    for (uint32_t s = 0; s < SLOTS; s++) slots[s].pending_ev = 0;
    pending_async = false;
    fb_finish(fb_level > 0 ? dankattn::host_now() : 0.0);
    double tot_ms = 0.0;
    if (ts_step_active && ts_heap) {
      NSData* d = [ts_heap resolveCounterRange:NSMakeRange(0, out_mid_ms ? 3 : 2)];
      if (d && d.length >= (out_mid_ms ? 3u : 2u) * sizeof(MTL4TimestampHeapEntry)) {
        const MTL4TimestampHeapEntry* ts = (const MTL4TimestampHeapEntry*)d.bytes;
        if (ts[0].timestamp > 0 && ts[1].timestamp >= ts[0].timestamp)
          tot_ms = double(ts[1].timestamp - ts[0].timestamp) * ts_ms_per_tick;
        if (out_mid_ms && ts[0].timestamp > 0 && ts[2].timestamp >= ts[0].timestamp && ts[1].timestamp > ts[0].timestamp) {
          const double frac = double(ts[2].timestamp - ts[0].timestamp) / double(ts[1].timestamp - ts[0].timestamp);
          *out_mid_ms = tot_ms * std::min(1.0, std::max(0.0, frac));
        }
      }
    }
    if (tot_ms <= 0.0) {
      const double fs0 = fb_->step_s0.load(std::memory_order_acquire), fe1 = fb_->step_e1.load(std::memory_order_acquire);
      if (fs0 < 1e299 && fe1 >= fs0) tot_ms = (fe1 - fs0) * 1e3;
    }
    if (out_tot_ms) *out_tot_ms = tot_ms;
  }

  void commit_and_wait(double* out_gpu_ms = nullptr) {
    StepSlot& sl = slots[cur_slot];
    prof_end_op();
    if (ts_step_active && cur_enc) {
      [cur_enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ts_heap atIndex:1];
    }
    [proxy endEncoding];
    cur_enc = nil;
    [sl.cbs[cb_idx] endCommandBuffer];
    fb_commit(sl.cbs[cb_idx]);
    const uint64_t upto = fb_->sent_n.load(std::memory_order_relaxed);
    const uint64_t target = ++ev_val;
    [q4 signalEvent:ev value:target];
    wait_event(target);
    fb_wait_reported(upto);  // before the caller reads this step's logits
    for (uint32_t s = 0; s < SLOTS; s++) slots[s].pending_ev = 0;
    pending_async = false;
    fb_finish(fb_level > 0 ? dankattn::host_now() : 0.0);
    // every commit of this step has reported (fb_wait_reported / fb_finish above): its feedback span is complete
    const double fs0 = fb_->step_s0.load(std::memory_order_acquire), fe1 = fb_->step_e1.load(std::memory_order_acquire);
    static const bool heap_ts = getenv("DANKATTN_MTL4_HEAP_TS") != nullptr;  // old heap-timestamp reading, for A/B
    if (out_gpu_ms && !heap_ts && fs0 < 1e299 && fe1 >= fs0) {
      *out_gpu_ms = (fe1 - fs0) * 1e3;
    } else if (out_gpu_ms && ts_step_active && ts_heap) {
      NSData* d = [ts_heap resolveCounterRange:NSMakeRange(0, 2)];
      if (d && d.length >= 2 * sizeof(MTL4TimestampHeapEntry)) {
        const MTL4TimestampHeapEntry* ts = (const MTL4TimestampHeapEntry*)d.bytes;
        if (ts[0].timestamp > 0 && ts[1].timestamp >= ts[0].timestamp) {
          *out_gpu_ms = double(ts[1].timestamp - ts[0].timestamp) * ts_ms_per_tick;
        }
      }
    }
  }
};

}  // namespace dankattn
