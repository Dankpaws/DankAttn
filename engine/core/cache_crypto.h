// CNSA 2.0-aligned at-rest cache encryption (AES-256-GCM + HKDF-SHA384 / HMAC-SHA384).
//
// On macOS (__APPLE__), backed by Apple CryptoKit + Security.framework (Keychain) via
// engine/core/cache_crypto.swift with zero third-party dependencies.
// On Linux (CPU unit tests), backed by OpenSSL EVP via engine/core/cache_crypto_openssl.cpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

extern "C" {

typedef struct dankattn_crypto_ctx dankattn_crypto_ctx_t;

// Keychain-backed persistent 256-bit master key (service="com.dankattn.cache", account="ssd-cache-master-v1").
// Creates a random 256-bit key in Keychain on first use (kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly).
// Returns NULL on failure (fail closed); writes human-readable reason to err_buf if non-null.
dankattn_crypto_ctx_t* dankattn_crypto_init_keychain(const char* service,
                                                     const char* account,
                                                     char* err_buf,
                                                     size_t err_cap);

// Ephemeral random 256-bit master key held only in RAM (never persisted).
dankattn_crypto_ctx_t* dankattn_crypto_init_ephemeral(char* err_buf, size_t err_cap);

// Explicit 32-byte raw key (for CI/unit tests or DANKATTN_CACHE_KEY_HEX).
dankattn_crypto_ctx_t* dankattn_crypto_init_raw(const uint8_t key[32],
                                                char* err_buf,
                                                size_t err_cap);

void dankattn_crypto_free(dankattn_crypto_ctx_t* ctx);

// 8-byte non-secret key fingerprint derived via HKDF-SHA384("dankattn/v1/dir-fp").
int dankattn_crypto_key_fp(const dankattn_crypto_ctx_t* ctx, uint8_t out_fp[8]);

// AES-256-GCM seal using domain-separated HKDF-SHA384 subkey.
// Output format: [12-byte random nonce][ciphertext (pt_len bytes)][16-byte GCM tag].
// `out_cap` must be >= pt_len + 28. Sets `*out_len = pt_len + 28` on success.
// Returns 0 on success, non-zero on error.
int dankattn_crypto_seal(const dankattn_crypto_ctx_t* ctx,
                         const char* domain,
                         const uint8_t* aad, size_t aad_len,
                         const uint8_t* pt, size_t pt_len,
                         uint8_t* out, size_t out_cap, size_t* out_len);

// AES-256-GCM open using domain-separated HKDF-SHA384 subkey.
// Input format: [12-byte nonce][ciphertext][16-byte GCM tag].
// `out_cap` must be >= sealed_len - 28. Sets `*out_len = sealed_len - 28` on success.
// Returns 0 on success, non-zero on authentication failure or error.
int dankattn_crypto_open(const dankattn_crypto_ctx_t* ctx,
                         const char* domain,
                         const uint8_t* aad, size_t aad_len,
                         const uint8_t* sealed, size_t sealed_len,
                         uint8_t* out, size_t out_cap, size_t* out_len);

// HMAC-SHA384 using domain-separated HKDF-SHA384 subkey. Writes 48 bytes to `out_mac`.
// Returns 0 on success, non-zero on error.
int dankattn_crypto_hmac_sha384(const dankattn_crypto_ctx_t* ctx,
                                const char* domain,
                                const uint8_t* data, size_t data_len,
                                uint8_t out_mac[48]);

}  // extern "C"

namespace dankattn::crypto {

constexpr size_t AEAD_NONCE_BYTES = 12;
constexpr size_t AEAD_TAG_BYTES = 16;
constexpr size_t AEAD_OVERHEAD = AEAD_NONCE_BYTES + AEAD_TAG_BYTES; // 28

// Returns true by default (opt-in); returns false only when explicitly disabled via
// DANKATTN_CACHE_ENCRYPT=0|false|no|off.
inline bool cache_encrypt_enabled() {
  const char* v = std::getenv("DANKATTN_CACHE_ENCRYPT");
  if (!v || !*v) return true;
  if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
      std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "no") == 0 ||
      std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) {
    return false;
  }
  return true;
}

// Prevent the OS from dumping process RAM (prompts, KV tensors, in-RAM keys) to /cores on crash.
// Zero-privilege, per-process, no root or LaunchDaemon needed.
inline void disable_core_dumps() {
#if defined(__unix__) || defined(__APPLE__)
  struct rlimit rl{};
  rl.rlim_cur = 0;
  rl.rlim_max = 0;
  setrlimit(RLIMIT_CORE, &rl);
#endif
}

inline bool parse_hex_key32(const char* hex, uint8_t out[32]) {
  if (!hex || std::strlen(hex) != 64) return false;
  auto nib = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  for (size_t i = 0; i < 32; ++i) {
    int hi = nib(hex[2 * i]), lo = nib(hex[2 * i + 1]);
    if (hi < 0 || lo < 0) return false;
    out[i] = uint8_t((hi << 4) | lo);
  }
  return true;
}

class Context {
 public:
  Context() = default;
  ~Context() { reset(); }
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;
  Context(Context&& o) noexcept : ctx_(o.ctx_) { o.ctx_ = nullptr; }
  Context& operator=(Context&& o) noexcept {
    if (this != &o) {
      reset();
      ctx_ = o.ctx_;
      o.ctx_ = nullptr;
    }
    return *this;
  }

  void reset() {
    if (ctx_) {
      dankattn_crypto_free(ctx_);
      ctx_ = nullptr;
    }
  }

  bool valid() const { return ctx_ != nullptr; }

  // Initialize persistent cache key: checks DANKATTN_CACHE_KEY_HEX (for CI/headless override),
  // otherwise uses macOS Keychain (service="com.dankattn.cache", account="ssd-cache-master-v1").
  bool init_persistent(std::string* err_out = nullptr,
                       const char* service = "com.dankattn.cache",
                       const char* account = "ssd-cache-master-v1") {
    reset();
    char err[256] = {};
    if (const char* hex = std::getenv("DANKATTN_CACHE_KEY_HEX"); hex && *hex) {
      uint8_t raw[32];
      if (!parse_hex_key32(hex, raw)) {
        if (err_out) *err_out = "DANKATTN_CACHE_KEY_HEX must be 64 hex characters (32 bytes)";
        return false;
      }
      ctx_ = dankattn_crypto_init_raw(raw, err, sizeof(err));
      volatile uint8_t* vp = raw;
      for (size_t i = 0; i < sizeof(raw); ++i) vp[i] = 0;
      if (!ctx_ && err_out) *err_out = err;
      return ctx_ != nullptr;
    }
    ctx_ = dankattn_crypto_init_keychain(service, account, err, sizeof(err));
    if (!ctx_ && err_out) *err_out = err;
    return ctx_ != nullptr;
  }

  bool init_ephemeral(std::string* err_out = nullptr) {
    reset();
    char err[256] = {};
    ctx_ = dankattn_crypto_init_ephemeral(err, sizeof(err));
    if (!ctx_ && err_out) *err_out = err;
    return ctx_ != nullptr;
  }

  bool init_raw(const uint8_t key[32], std::string* err_out = nullptr) {
    reset();
    char err[256] = {};
    ctx_ = dankattn_crypto_init_raw(key, err, sizeof(err));
    if (!ctx_ && err_out) *err_out = err;
    return ctx_ != nullptr;
  }

  std::string key_fp_hex() const {
    uint8_t fp[8] = {};
    if (!ctx_ || dankattn_crypto_key_fp(ctx_, fp) != 0) return "00000000";
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%02x%02x%02x%02x", fp[0], fp[1], fp[2], fp[3]);
    return std::string(buf);
  }

  bool seal(const char* domain,
            const void* aad, size_t aad_len,
            const void* pt, size_t pt_len,
            std::vector<uint8_t>& out) const {
    if (!ctx_) return false;
    out.resize(pt_len + AEAD_OVERHEAD);
    size_t out_len = 0;
    if (dankattn_crypto_seal(ctx_, domain,
                             static_cast<const uint8_t*>(aad), aad_len,
                             static_cast<const uint8_t*>(pt), pt_len,
                             out.data(), out.size(), &out_len) != 0) {
      out.clear();
      return false;
    }
    out.resize(out_len);
    return true;
  }

  bool seal_into(const char* domain,
                 const void* aad, size_t aad_len,
                 const void* pt, size_t pt_len,
                 uint8_t* out, size_t out_cap) const {
    if (!ctx_ || out_cap < pt_len + AEAD_OVERHEAD) return false;
    size_t out_len = 0;
    return dankattn_crypto_seal(ctx_, domain,
                                static_cast<const uint8_t*>(aad), aad_len,
                                static_cast<const uint8_t*>(pt), pt_len,
                                out, out_cap, &out_len) == 0 && out_len == pt_len + AEAD_OVERHEAD;
  }

  bool open(const char* domain,
            const void* aad, size_t aad_len,
            const void* sealed, size_t sealed_len,
            std::vector<uint8_t>& out) const {
    if (!ctx_ || sealed_len < AEAD_OVERHEAD) return false;
    out.resize(sealed_len - AEAD_OVERHEAD);
    size_t out_len = 0;
    if (dankattn_crypto_open(ctx_, domain,
                             static_cast<const uint8_t*>(aad), aad_len,
                             static_cast<const uint8_t*>(sealed), sealed_len,
                             out.data(), out.size(), &out_len) != 0) {
      out.clear();
      return false;
    }
    out.resize(out_len);
    return true;
  }

  bool open_into(const char* domain,
                 const void* aad, size_t aad_len,
                 const void* sealed, size_t sealed_len,
                 uint8_t* out, size_t out_cap) const {
    if (!ctx_ || sealed_len < AEAD_OVERHEAD || out_cap < sealed_len - AEAD_OVERHEAD) return false;
    size_t out_len = 0;
    return dankattn_crypto_open(ctx_, domain,
                                static_cast<const uint8_t*>(aad), aad_len,
                                static_cast<const uint8_t*>(sealed), sealed_len,
                                out, out_cap, &out_len) == 0 && out_len == sealed_len - AEAD_OVERHEAD;
  }

  bool hmac_sha384(const char* domain, const void* data, size_t len, uint8_t out_mac[48]) const {
    if (!ctx_) return false;
    return dankattn_crypto_hmac_sha384(ctx_, domain, static_cast<const uint8_t*>(data), len, out_mac) == 0;
  }

 private:
  dankattn_crypto_ctx_t* ctx_ = nullptr;
};

}  // namespace dankattn::crypto
