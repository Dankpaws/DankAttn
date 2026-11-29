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
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mach/mach_time.h>
#include <mutex>
#include <map>
#include <string>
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
  _baked_at = nil;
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
  _baked_at = nil;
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
  dankattn::audit::log().push_back(std::move(d));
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
  if (dankattn::audit::on()) [self auditDispatch];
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
  if (dankattn::audit::on()) [self auditDispatch];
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
  if (dankattn::audit::on()) [self auditDispatch];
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

struct Mtl4Runtime {
  static constexpr uint32_t MAX_CBS = 16;
  static constexpr uint32_t MAX_TS = 4096;

  bool enabled = false;
  id<MTLDevice> dev = nil;
  id<MTL4CommandQueue> q4 = nil;
  id<MTL4CommandAllocator> allocs[MAX_CBS] = {};
  id<MTL4CommandBuffer> cbs[MAX_CBS] = {};
  uint32_t cb_idx = 0;
  uint32_t max_used_cb = 0;
  id<MTL4ArgumentTable> at = nil;
  id<MTLSharedEvent> ev = nil;
  id<MTLBuffer> cbuf = nil;
  id<MTLResidencySet> own_rs = nil;
  id<MTLResidencySet> unwired_rs = nil;
  id<MTL4CounterHeap> ts_heap = nil;
  double ts_ms_per_tick = 0.0;
  bool ts_step_active = false;
  bool prof_active = false;
  bool prof_open = false;
  bool pending_async = false;

  // ---- Commit feedback. Metal 4 reports a failed command buffer only to a commit feedback handler (there is no
  // cb.error), so every commit carries one; commit_and_wait()/wait_pending() wait for the feedback of the current
  // group and die on an error, like the Metal 3 paths do on cb.error. The handler only sees an NSError and GPU
  // start/end host times, never buffer contents. DANKATTN_MTL4_FB=1 also logs groups that waited > 50 ms to start,
  // 2 logs every group. One group = every commit between begin() and commit_and_wait()/commit_async().
  struct FbGroup {
    double t_commit0 = 0, s0 = 1e300, e1 = 0, busy = 0, cmax = 0;
    int sent = 0, got = 0;
    NSError* err = nil;
  };
  int fb_level = 0;
  const char* fb_tag = "mtl4";
  uint64_t fb_id = 0;
  FbGroup fb_g;
  std::mutex fb_mu;
  std::condition_variable fb_cv;
  static double fb_now() {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return double(mach_absolute_time()) * tb.numer / tb.denom * 1e-9;
  }
  void fb_commit(id<MTL4CommandBuffer> cb) {
    id<MTL4CommandBuffer> one[1] = {cb};
    {
      std::lock_guard<std::mutex> lk(fb_mu);
      if (fb_g.sent == 0) fb_g.t_commit0 = fb_now();
      fb_g.sent++;
    }
    Mtl4Runtime* self_ = this;
    MTL4CommitOptions* o = [MTL4CommitOptions new];
    [o addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
      std::lock_guard<std::mutex> lk(self_->fb_mu);
      FbGroup& g = self_->fb_g;
      const double s = f.GPUStartTime, e = f.GPUEndTime;
      if (s > 0 && s < g.s0) g.s0 = s;
      if (e > g.e1) g.e1 = e;
      if (s > 0 && e > s) { g.busy += e - s; if (e - s > g.cmax) g.cmax = e - s; }
      if (f.error && !g.err) g.err = f.error;
      g.got++;
      self_->fb_cv.notify_all();
    }];
    [q4 commit:one count:1 options:o];
  }
  // Wait for every feedback of the current group (they arrive just after the GPU signals), then report and reset.
  void fb_finish(double t_wake) {
    std::unique_lock<std::mutex> lk(fb_mu);
    FbGroup& g = fb_g;
    if (g.sent == 0) return;
    if (!fb_cv.wait_for(lk, std::chrono::seconds(10), [&] { return g.got >= g.sent; }))
      fprintf(stderr, "%s: MTL4 commit feedback missing after 10 s (%d of %d)\n", fb_tag, g.got, g.sent);
    fb_id++;
    const double queue = (g.s0 - g.t_commit0) * 1e3, span = (g.e1 - g.s0) * 1e3;
    const double wall = t_wake > 0 ? (t_wake - g.t_commit0) * 1e3 : -1.0;
    if (g.err || fb_level >= 2 || (fb_level >= 1 && queue > 50.0))
      fprintf(stderr, "mtl4-fb #%llu %s n=%d queue=%.2f span=%.2f busy=%.2f maxcb=%.2f wall=%.2f err=%s\n",
              (unsigned long long)fb_id, fb_tag, g.got, queue, span, g.busy * 1e3, g.cmax * 1e3, wall,
              g.err ? [[NSString stringWithFormat:@"%@/%ld", g.err.domain, (long)g.err.code] UTF8String] : "none");
    NSError* err = g.err;
    g = FbGroup{};
    lk.unlock();
    if (err) mtl::die((std::string(fb_tag) + ": MTL4 command buffer failed").c_str(), err);
  }
  uint32_t prof_idx = 2;
  std::vector<std::string> prof_names;
  uint64_t ev_val = 0;
  id<MTL4ComputeCommandEncoder> cur_enc = nil;
  DankMTL4Encoder* proxy = nil;
  std::unordered_map<BakedTableKey, id<MTL4ArgumentTable>, BakedTableKeyHash> baked_tables;

  void init(id<MTLDevice> d, size_t cbuf_bytes = 4u << 20, uint32_t max_bufs = 32) {
    enabled = true;
    dev = d;
    if (const char* fe = getenv("DANKATTN_MTL4_FB")) fb_level = atoi(fe);
    q4 = [dev newMTL4CommandQueue];
    if (!q4) mtl::die("newMTL4CommandQueue failed");
    for (uint32_t i = 0; i < MAX_CBS; i++) {
      allocs[i] = [dev newCommandAllocator];
      cbs[i] = [dev newCommandBuffer];
    }
    ev = [dev newSharedEvent];
    NSError* err = nil;
    MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
    atd.maxBufferBindCount = max_bufs;
    at = [dev newArgumentTableWithDescriptor:atd error:&err];
    if (!at) mtl::die("newArgumentTable failed", err);
    cbuf = [dev newBufferWithLength:cbuf_bytes options:MTLResourceStorageModeShared];
    if (!cbuf) mtl::die("MTL4 cbuf alloc failed");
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
    [own_rs addAllocation:cbuf];
    [own_rs commit];
    [own_rs requestResidency];
    [q4 addResidencySet:own_rs];
    proxy = [DankMTL4Encoder new];
    proxy->_at = at;
    proxy->_cbuf_ptr = (uint8_t*)cbuf.contents;
    proxy->_cbuf_gpu = cbuf.gpuAddress;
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
    id<MTL4ArgumentTable> tbl = nil;
    auto it = baked_tables.find(key);
    if (it != baked_tables.end()) {
      tbl = it->second;
    } else {
      uint64_t addrs[32] = {};
      for (uint32_t i = 0; i < count && i < 32u; i++) {
        if (i == bytes_idx) continue;
        addrs[i] = bufs[i] ? (bufs[i].gpuAddress + (offs ? offs[i] : 0u)) : 0ull;
      }
      tbl = bake_table(addrs, count);
      baked_tables.emplace(key, tbl);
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

  void add_residency_set(id<MTLResidencySet> rs) {
    if (enabled && q4 && rs) [q4 addResidencySet:rs];
  }

  void add_buffers(const std::vector<id<MTLBuffer>>& bufs) {
    if (!enabled || !own_rs || bufs.empty()) return;
    for (id<MTLBuffer> b : bufs) if (b) [own_rs addAllocation:b];
    [own_rs commit];
    [own_rs requestResidency];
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

  void add_heap(id<MTLHeap> h) {
    if (!enabled || !own_rs || !h) return;
    [own_rs addAllocation:h];
    [own_rs commit];
    [own_rs requestResidency];
  }

  void wait_pending() {
    if (!pending_async) return;
    while (ev.signaledValue < ev_val) {
      [ev waitUntilSignaledValue:ev_val timeoutMS:100];
    }
    pending_async = false;
    fb_finish(0);
  }

  id<MTLComputeCommandEncoder> begin(bool auto_barrier,
                                     MTL4VisibilityOptions vis = MTL4VisibilityOptionNone,
                                     bool record_ts = false,
                                     bool prof = false) {
    wait_pending();
    for (uint32_t i = 0; i <= max_used_cb && i < MAX_CBS; i++) [allocs[i] reset];
    cb_idx = 0;
    max_used_cb = 0;
    ts_step_active = (record_ts || prof) && ts_heap != nil && ts_ms_per_tick > 0.0;
    prof_active = prof && ts_step_active;
    prof_open = false;
    prof_idx = 2u;
    prof_names.clear();
    [cbs[0] beginCommandBufferWithAllocator:allocs[0]];
    cur_enc = [cbs[0] computeCommandEncoder];
    if (ts_step_active) {
      [cur_enc writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed intoHeap:ts_heap atIndex:0];
    }
    proxy->_enc = cur_enc;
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
  // an explicit queue event barrier so GPU execution stays strictly in-order while CPU encoding
  // overlaps with GPU execution of earlier layers.
  id<MTLComputeCommandEncoder> flush() {
    if (!enabled || cb_idx + 1u >= MAX_CBS) return (id<MTLComputeCommandEncoder>)proxy;
    const bool ab = proxy->_auto_barrier;
    prof_end_op();
    [proxy endEncoding];
    [cbs[cb_idx] endCommandBuffer];
    fb_commit(cbs[cb_idx]);
    const uint64_t mid = ++ev_val;
    [q4 signalEvent:ev value:mid];
    [q4 waitForEvent:ev value:mid];
    cb_idx++;
    if (cb_idx > max_used_cb) max_used_cb = cb_idx;
    [cbs[cb_idx] beginCommandBufferWithAllocator:allocs[cb_idx]];
    cur_enc = [cbs[cb_idx] computeCommandEncoder];
    proxy->_enc = cur_enc;
    proxy->_auto_barrier = ab;
    [proxy resetState];
    return (id<MTLComputeCommandEncoder>)proxy;
  }

  void copy_buffer(id<MTLBuffer> src, size_t soff, id<MTLBuffer> dst, size_t doff, size_t sz) {
    if (!cur_enc) return;
    [cur_enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageBlit
                     visibilityOptions:(MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias)];
    [cur_enc copyFromBuffer:src sourceOffset:soff toBuffer:dst destinationOffset:doff size:sz];
    [cur_enc barrierAfterEncoderStages:MTLStageBlit
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:(MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias)];
  }

  void commit_async() {
    prof_end_op();
    if (ts_step_active && cur_enc) {
      [cur_enc writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed intoHeap:ts_heap atIndex:1];
    }
    [proxy endEncoding];
    cur_enc = nil;
    [cbs[cb_idx] endCommandBuffer];
    fb_commit(cbs[cb_idx]);
    const uint64_t target = ++ev_val;
    [q4 signalEvent:ev value:target];
    pending_async = true;
  }

  void commit_and_wait(double* out_gpu_ms = nullptr) {
    prof_end_op();
    if (ts_step_active && cur_enc) {
      [cur_enc writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed intoHeap:ts_heap atIndex:1];
    }
    [proxy endEncoding];
    cur_enc = nil;
    [cbs[cb_idx] endCommandBuffer];
    fb_commit(cbs[cb_idx]);
    const uint64_t target = ++ev_val;
    [q4 signalEvent:ev value:target];
    while (ev.signaledValue < target) {
      [ev waitUntilSignaledValue:target timeoutMS:100];
    }
    pending_async = false;
    fb_finish(fb_now());
    if (out_gpu_ms && ts_step_active && ts_heap) {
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
