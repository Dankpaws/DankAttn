// OpenSSL backend for non-Apple hosts (used by Linux CPU unit tests).
// Implements the exact same CNSA 2.0 primitives (AES-256-GCM + HKDF-SHA384 / HMAC-SHA384)
// as engine/core/cache_crypto.swift.
#include "cache_crypto.h"

#include <array>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

#include <openssl/evp.h>
#include <openssl/hmac.h>
#include <openssl/kdf.h>
#include <openssl/rand.h>

struct dankattn_crypto_ctx {
  std::array<uint8_t, 32> master{};
  mutable std::mutex mu;
  mutable std::unordered_map<std::string, std::array<uint8_t, 32>> subkeys;

  ~dankattn_crypto_ctx() {
    OPENSSL_cleanse(master.data(), master.size());
    for (auto& kv : subkeys) OPENSSL_cleanse(kv.second.data(), kv.second.size());
  }

  bool derive_bytes(const char* info, uint8_t* out, size_t out_len) const {
    EVP_PKEY_CTX* pctx = EVP_PKEY_CTX_new_id(EVP_PKEY_HKDF, nullptr);
    if (!pctx) return false;
    bool ok = EVP_PKEY_derive_init(pctx) > 0 &&
              EVP_PKEY_CTX_set_hkdf_md(pctx, EVP_sha384()) > 0 &&
              EVP_PKEY_CTX_set1_hkdf_key(pctx, master.data(), int(master.size())) > 0 &&
              EVP_PKEY_CTX_add1_hkdf_info(pctx, reinterpret_cast<const unsigned char*>(info),
                                          int(std::strlen(info))) > 0;
    size_t len = out_len;
    ok = ok && EVP_PKEY_derive(pctx, out, &len) > 0 && len == out_len;
    EVP_PKEY_CTX_free(pctx);
    return ok;
  }

  bool get_subkey(const char* domain, std::array<uint8_t, 32>& out) const {
    std::lock_guard<std::mutex> lg(mu);
    auto it = subkeys.find(domain);
    if (it != subkeys.end()) {
      out = it->second;
      return true;
    }
    std::array<uint8_t, 32> k{};
    if (!derive_bytes(domain, k.data(), k.size())) return false;
    subkeys.emplace(domain, k);
    out = k;
    return true;
  }
};

static void set_err(char* buf, size_t cap, const char* msg) {
  if (!buf || cap == 0) return;
  std::strncpy(buf, msg, cap - 1);
  buf[cap - 1] = '\0';
}

extern "C" {

dankattn_crypto_ctx_t* dankattn_crypto_init_keychain(const char*, const char*, char* err_buf, size_t err_cap) {
  set_err(err_buf, err_cap, "macOS Keychain unavailable on this platform; set DANKATTN_CACHE_KEY_HEX or DANKATTN_CACHE_ENCRYPT=0");
  return nullptr;
}

dankattn_crypto_ctx_t* dankattn_crypto_init_ephemeral(char* err_buf, size_t err_cap) {
  auto* ctx = new dankattn_crypto_ctx();
  if (RAND_bytes(ctx->master.data(), int(ctx->master.size())) != 1) {
    delete ctx;
    set_err(err_buf, err_cap, "RAND_bytes failed");
    return nullptr;
  }
  return ctx;
}

dankattn_crypto_ctx_t* dankattn_crypto_init_raw(const uint8_t key[32], char* err_buf, size_t err_cap) {
  if (!key) {
    set_err(err_buf, err_cap, "null key");
    return nullptr;
  }
  auto* ctx = new dankattn_crypto_ctx();
  std::memcpy(ctx->master.data(), key, 32);
  return ctx;
}

void dankattn_crypto_free(dankattn_crypto_ctx_t* ctx) {
  delete ctx;
}

int dankattn_crypto_key_fp(const dankattn_crypto_ctx_t* ctx, uint8_t out_fp[8]) {
  if (!ctx || !out_fp) return -1;
  return ctx->derive_bytes("dankattn/v1/dir-fp", out_fp, 8) ? 0 : -2;
}

int dankattn_crypto_seal(const dankattn_crypto_ctx_t* ctx,
                         const char* domain,
                         const uint8_t* aad, size_t aad_len,
                         const uint8_t* pt, size_t pt_len,
                         uint8_t* out, size_t out_cap, size_t* out_len) {
  if (!ctx || !domain || !out || !out_len || out_cap < pt_len + 28) return -1;
  std::array<uint8_t, 32> key{};
  if (!ctx->get_subkey(domain, key)) return -2;
  uint8_t* nonce = out;
  uint8_t* ct = out + 12;
  uint8_t* tag = out + 12 + pt_len;
  if (RAND_bytes(nonce, 12) != 1) return -3;

  EVP_CIPHER_CTX* c = EVP_CIPHER_CTX_new();
  if (!c) return -4;
  int len = 0, total = 0;
  bool ok = EVP_EncryptInit_ex(c, EVP_aes_256_gcm(), nullptr, nullptr, nullptr) == 1 &&
            EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_GCM_SET_IVLEN, 12, nullptr) == 1 &&
            EVP_EncryptInit_ex(c, nullptr, nullptr, key.data(), nonce) == 1;
  if (ok && aad && aad_len > 0) {
    ok = EVP_EncryptUpdate(c, nullptr, &len, aad, int(aad_len)) == 1;
  }
  if (ok && pt_len > 0) {
    ok = EVP_EncryptUpdate(c, ct, &len, pt, int(pt_len)) == 1;
    total = len;
  }
  if (ok) {
    ok = EVP_EncryptFinal_ex(c, ct + total, &len) == 1;
    total += len;
  }
  if (ok) {
    ok = EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_GCM_GET_TAG, 16, tag) == 1;
  }
  EVP_CIPHER_CTX_free(c);
  OPENSSL_cleanse(key.data(), key.size());
  if (!ok || size_t(total) != pt_len) return -5;
  *out_len = pt_len + 28;
  return 0;
}

int dankattn_crypto_open(const dankattn_crypto_ctx_t* ctx,
                         const char* domain,
                         const uint8_t* aad, size_t aad_len,
                         const uint8_t* sealed, size_t sealed_len,
                         uint8_t* out, size_t out_cap, size_t* out_len) {
  if (!ctx || !domain || !sealed || !out_len || sealed_len < 28) return -1;
  const size_t pt_len = sealed_len - 28;
  if (out_cap < pt_len) return -2;
  std::array<uint8_t, 32> key{};
  if (!ctx->get_subkey(domain, key)) return -2;

  const uint8_t* nonce = sealed;
  const uint8_t* ct = sealed + 12;
  const uint8_t* tag = sealed + 12 + pt_len;

  EVP_CIPHER_CTX* c = EVP_CIPHER_CTX_new();
  if (!c) return -4;
  int len = 0, total = 0;
  bool ok = EVP_DecryptInit_ex(c, EVP_aes_256_gcm(), nullptr, nullptr, nullptr) == 1 &&
            EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_GCM_SET_IVLEN, 12, nullptr) == 1 &&
            EVP_DecryptInit_ex(c, nullptr, nullptr, key.data(), nonce) == 1;
  if (ok && aad && aad_len > 0) {
    ok = EVP_DecryptUpdate(c, nullptr, &len, aad, int(aad_len)) == 1;
  }
  if (ok && pt_len > 0) {
    ok = EVP_DecryptUpdate(c, out, &len, ct, int(pt_len)) == 1;
    total = len;
  }
  if (ok) {
    ok = EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_GCM_SET_TAG, 16, const_cast<uint8_t*>(tag)) == 1 &&
         EVP_DecryptFinal_ex(c, out + total, &len) == 1;
    total += len;
  }
  EVP_CIPHER_CTX_free(c);
  OPENSSL_cleanse(key.data(), key.size());
  if (!ok || size_t(total) != pt_len) return -5;
  *out_len = pt_len;
  return 0;
}

int dankattn_crypto_hmac_sha384(const dankattn_crypto_ctx_t* ctx,
                                const char* domain,
                                const uint8_t* data, size_t data_len,
                                uint8_t out_mac[48]) {
  if (!ctx || !domain || !out_mac) return -1;
  std::array<uint8_t, 32> key{};
  if (!ctx->get_subkey(domain, key)) return -2;
  unsigned int mac_len = 0;
  uint8_t* res = HMAC(EVP_sha384(), key.data(), int(key.size()), data, data_len, out_mac, &mac_len);
  OPENSSL_cleanse(key.data(), key.size());
  return (res != nullptr && mac_len == 48) ? 0 : -3;
}

}  // extern "C"
