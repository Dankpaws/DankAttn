// Unified runtime configuration shared across all DankAttn engines.
// Every shared knob accepts a canonical DANKATTN_<NAME> env var with automatic fallback to the
// engine's legacy prefix (HY4_*, INK_*, E5_*), parsed once at startup.
#pragma once
#include "env.h"
#include <algorithm>
#include <cstdint>
#include <string>

namespace dankattn {

inline const char* env_raw_alias(const char* canonical, const char* legacy) {
  if (canonical) {
    if (const char* v = getenv(canonical)) return v;
  }
  if (legacy) {
    if (const char* v = getenv(legacy)) return v;
  }
  return nullptr;
}

inline int env_i_alias(const char* canonical, const char* legacy, int d) {
  const char* e = env_raw_alias(canonical, legacy);
  return e ? atoi(e) : d;
}

inline uint32_t env_u_alias(const char* canonical, const char* legacy, uint32_t d) {
  const char* e = env_raw_alias(canonical, legacy);
  return e ? uint32_t(std::max(0, atoi(e))) : d;
}

inline int64_t env_i64_alias(const char* canonical, const char* legacy, int64_t d) {
  const char* e = env_raw_alias(canonical, legacy);
  return e ? atoll(e) : d;
}

inline double env_f_alias(const char* canonical, const char* legacy, double d) {
  const char* e = env_raw_alias(canonical, legacy);
  return e ? atof(e) : d;
}

inline bool env_b_alias(const char* canonical, const char* legacy, bool d) {
  const char* e = env_raw_alias(canonical, legacy);
  return e ? atoi(e) != 0 : d;
}

inline bool env_set_alias(const char* canonical, const char* legacy) {
  return env_raw_alias(canonical, legacy) != nullptr;
}

inline std::string env_s_alias(const char* canonical, const char* legacy, const std::string& d = "") {
  const char* e = env_raw_alias(canonical, legacy);
  return e ? std::string(e) : d;
}

// Defaults supplied by each engine for shared runtime knobs.
struct CommonDefaults {
  uint32_t side_lanes = 3;
  uint32_t side_cap = 32768;
  uint32_t pf_dec_chunk = 256;
  bool kv8 = true;
  bool spec_constrained = true;
  float min_p = 0.0f;
  float tol = 0.0f;
  int64_t residency_ms = 1000;
  std::string pcache_dir;
  double pcache_gb = 40.0;
  double pcache_free_gb = 15.0;
  uint32_t loop_guard = 1024;
  bool sam_lookup = false;
};

// Canonical shared runtime config inherited/embedded by every engine.
struct CommonConfig {
  uint32_t side_lanes = 3;
  uint32_t side_cap = 32768;
  uint32_t pf_dec_chunk = 256;
  bool kv8 = true;
  bool spec_constrained = true;
  float min_p = 0.0f;
  float tol = 0.0f;
  int64_t residency_ms = 1000;
  std::string pcache_dir;
  bool pcache_set = false;
  double pcache_gb = 40.0;
  double pcache_free_gb = 15.0;
  uint32_t loop_guard = 1024;
  bool sam_lookup = false;

  // Load shared knobs, checking DANKATTN_<SUFFIX> first, then <legacy_prefix><SUFFIX>.
  // `legacy_prefix` may be e.g. "HY4_", "INK_", "E5_", or nullptr (canonical only).
  static CommonConfig load(const char* legacy_prefix, const CommonDefaults& d = {}) {
    auto leg = [&](const char* suffix) -> std::string {
      return legacy_prefix ? (std::string(legacy_prefix) + suffix) : std::string();
    };
    auto leg_c = [](const std::string& s) -> const char* { return s.empty() ? nullptr : s.c_str(); };

    CommonConfig c;
    const std::string l_sl = leg("SIDE_LANES");
    const std::string l_sc = leg("SIDE_CAP");
    const std::string l_pf = leg("PF_DEC_CHUNK");
    const std::string l_kv8 = leg("KV8");
    const std::string l_sp = leg("SPEC_CONSTRAINED");
    const std::string l_mp = leg("MIN_P");
    const std::string l_tol = leg("TOL");
    const std::string l_res = leg("RESIDENCY_MS");
    const std::string l_pc = leg("PCACHE");
    const std::string l_pcg = leg("PCACHE_GB");
    const std::string l_pcf = leg("PCACHE_FREE_GB");
    const std::string l_lg = leg("LOOP_GUARD");
    const std::string l_sam = leg("SAM");

    c.side_lanes = env_u_alias("DANKATTN_SIDE_LANES", leg_c(l_sl), d.side_lanes);
    c.side_cap = env_u_alias("DANKATTN_SIDE_CAP", leg_c(l_sc), d.side_cap);
    c.pf_dec_chunk = env_u_alias("DANKATTN_PF_DEC_CHUNK", leg_c(l_pf), d.pf_dec_chunk);
    c.kv8 = env_b_alias("DANKATTN_KV8", leg_c(l_kv8), d.kv8);
    // DANKATTN_SPEC_CONSTRAINED is canonical; also accept DANKATTN_EXACT_SPEC (Qwen4) and <PREFIX>_SPEC_CONSTRAINED.
    if (const char* v = getenv("DANKATTN_SPEC_CONSTRAINED")) c.spec_constrained = atoi(v) != 0;
    else if (const char* v2 = getenv("DANKATTN_EXACT_SPEC")) c.spec_constrained = atoi(v2) != 0;
    else c.spec_constrained = env_b_alias(nullptr, leg_c(l_sp), d.spec_constrained);
    c.min_p = float(env_f_alias("DANKATTN_MIN_P", leg_c(l_mp), double(d.min_p)));
    c.tol = float(env_f_alias("DANKATTN_TOL", leg_c(l_tol), double(d.tol)));
    c.residency_ms = env_i64_alias("DANKATTN_RESIDENCY_MS", leg_c(l_res), d.residency_ms);
    c.pcache_set = env_set_alias("DANKATTN_PCACHE", leg_c(l_pc));
    c.pcache_dir = env_s_alias("DANKATTN_PCACHE", leg_c(l_pc), d.pcache_dir);
    c.pcache_gb = std::max(0.0, env_f_alias("DANKATTN_PCACHE_GB", leg_c(l_pcg), d.pcache_gb));
    c.pcache_free_gb = std::max(0.0, env_f_alias("DANKATTN_PCACHE_FREE_GB", leg_c(l_pcf), d.pcache_free_gb));
    c.loop_guard = env_u_alias("DANKATTN_LOOP_GUARD", leg_c(l_lg), d.loop_guard);
    c.sam_lookup = env_b_alias("DANKATTN_SAM", leg_c(l_sam), d.sam_lookup);
    return c;
  }
};

}  // namespace dankattn
