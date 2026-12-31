// Shared typed environment-variable helpers for DankAttn engines.
#pragma once
#ifdef __APPLE__
#include <crt_externs.h>
#else
#include <unistd.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace dankattn {

// Until 2026-12 the Qwen engine and its scripts used the OPUS_ prefix (the engine's original name).
// Every engine's main() calls this first: each OPUS_<X> in the environment is copied to DANKATTN_<X>
// unless that is already set, so old scripts and kill switches keep working; one stderr line names them.
inline void adopt_legacy_env() {
  std::vector<std::pair<std::string, std::string>> found;
#ifdef __APPLE__
  char** env = *_NSGetEnviron();
#else
  char** env = environ;
#endif
  for (char** e = env; e && *e; e++) {
    if (strncmp(*e, "OPUS_", 5) != 0) continue;
    const char* eq = strchr(*e, '=');
    if (eq) found.emplace_back(std::string(*e + 5, size_t(eq - *e - 5)), std::string(eq + 1));
  }
  std::string names;
  for (auto& [k, v] : found) {  // setenv may move environ, so it runs after the scan
    const std::string nk = "DANKATTN_" + k;
    if (getenv(nk.c_str())) continue;
    setenv(nk.c_str(), v.c_str(), 0);
    names += (names.empty() ? "OPUS_" : ", OPUS_") + k;
  }
  if (!names.empty()) fprintf(stderr, "dankattn: read %s as DANKATTN_* (the OPUS_ prefix is deprecated)\n", names.c_str());
}

inline int env_i(const char* k, int d) { const char* e = getenv(k); return e ? atoi(e) : d; }
inline uint32_t env_u(const char* k, uint32_t d) { const char* e = getenv(k); return e ? uint32_t(atoi(e)) : d; }
inline int64_t env_i64(const char* k, int64_t d) { const char* e = getenv(k); return e ? atoll(e) : d; }
inline double env_f(const char* k, double d) { const char* e = getenv(k); return e ? atof(e) : d; }
inline bool env_b(const char* k, bool d) { const char* e = getenv(k); return e ? atoi(e) != 0 : d; }
inline bool env_set(const char* k) { return getenv(k) != nullptr; }
inline std::string env_s(const char* k, const std::string& d = "") { const char* e = getenv(k); return e ? std::string(e) : d; }

}  // namespace dankattn
