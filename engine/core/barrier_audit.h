// Barrier audit (DANKATTN_AUDIT=1, analysis only; never changes what is encoded).
// Records, per dispatch on the MTL4 proxy: the op name, the pipeline, every bound buffer's address range (bound
// address to the end of its allocation: conservative) and access (pipeline reflection), and whether a barrier
// preceded it. A greedy pass over the real order then keeps a barrier only where the dispatch touches a range that a
// dispatch since the last kept barrier writes (or writes a range one of them reads), and reports every other barrier
// site as removable. Pipelines whose function name contains "lanes" dereference addresses stored in buffers, so they
// are treated as reading and writing everything.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace dankattn::audit {

inline bool on() {
  static const bool b = getenv("DANKATTN_AUDIT") && atoi(getenv("DANKATTN_AUDIT"));
  return b;
}

struct PsoInfo {
  std::string fn;
  uint8_t acc[32] = {};  // 0 unbound / unknown, 1 read, 2 write, 3 read-write
  bool all = false;      // touches everything (indirect addresses)
};
inline std::unordered_map<const void*, PsoInfo>& psos() { static std::unordered_map<const void*, PsoInfo> m; return m; }

struct Range { uint64_t a = 0, b = 0; uint8_t acc = 0; };
struct Disp {
  std::string op, fn;
  bool barrier = false;  // a barrier was encoded right before it
  bool forced = false;   // first dispatch of an encoder (command buffer boundary): always ordered
  bool all = false;
  std::vector<Range> r;
  // stage descriptor (sdump): grid, threads per threadgroup, indirect dispatch, weight bytes the encoding op declared
  uint32_t g[3] = {0, 0, 0}, t[3] = {0, 0, 0};
  bool ind = false;
  double wbytes = 0;
  uint32_t grouped = 0;  // > 0: grouped expert matmul; wbytes is one expert's bytes, slots_max in this field
};
inline std::vector<Disp>& log() { static std::vector<Disp> v; return v; }
inline std::string& cur_op() { static std::string s; return s; }
inline bool& recording() { static bool b = false; return b; }
inline double& cur_bytes() { static double b = 0; return b; }     // set by Model::mm for its next dispatch
inline uint32_t& cur_grouped() { static uint32_t g = 0; return g; }

inline bool conflict(const Disp& x, const Disp& y) {
  if (x.all || y.all) return true;
  for (auto& p : x.r)
    for (auto& q : y.r)
      if (p.a < q.b && q.a < p.b && ((p.acc & 2) || (q.acc & 2))) return true;
  return false;
}

// Summary over the recorded dispatches: per (op, function) the barriers encoded before it, and how many of them the
// greedy minimal schedule does not need.
inline void report(FILE* f, const char* tag) {
  auto& v = log();
  std::map<std::pair<std::string, std::string>, std::tuple<uint32_t, uint32_t, uint32_t, std::string>> agg;
  std::vector<size_t> group;
  uint32_t kept = 0, removable = 0, encoded = 0;
  for (size_t i = 0; i < v.size(); i++) {
    bool need = false;
    std::string why;
    for (size_t j : group)
      if (conflict(v[i], v[j])) { need = true; why = v[j].op; break; }
    auto& [nd, nb, nrem, w] = agg[{v[i].op, v[i].fn}];
    nd++;
    if (v[i].forced) {
      group.clear();
    } else if (v[i].barrier) {
      nb++;
      encoded++;
      if (need) { kept++; group.clear(); } else { removable++; nrem++; }
      if (need && w.empty()) w = why;
    } else if (need) {
      // no barrier was encoded although one is needed: report loudly (a race in the current schedule)
      // bound ranges are conservative (a kernel may not touch a bound scratch buffer at run time), so this can be
      // a false positive; either way the two run concurrently, so the group is kept
      fprintf(f, "audit %s: overlap? %s (%s) runs without a barrier after conflicting %s\n", tag, v[i].op.c_str(),
              v[i].fn.c_str(), why.c_str());
    }
    group.push_back(i);
  }
  fprintf(f, "audit %s: %zu dispatches, %u barriers encoded, %u needed, %u removable\n", tag, v.size(), encoded, kept,
          removable);
  for (auto& [k, t] : agg) {
    auto& [nd, nb, nrem, w] = t;
    if (nrem)
      fprintf(f, "audit %s: %-18s %-26s dispatches %4u barriers %4u removable %4u\n", tag, k.first.c_str(),
              k.second.c_str(), nd, nb, nrem);
  }
}

}  // namespace dankattn::audit
