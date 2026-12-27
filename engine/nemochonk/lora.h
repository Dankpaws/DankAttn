#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// Zero-dependency PEFT LoRA loader (adapter_config.json + adapter_model.safetensors).
// Converts F16/BF16/F32 tensors to FP32 and pre-folds (alpha / r) * scale_override into B.
// Pure C++ so it unit-tests directly on Linux as well as macOS.
namespace nemochonk::lora {

struct SlotSpec {
  std::string alias, path;
  float scale;
};

inline std::string_view trim(std::string_view s) {
  constexpr std::string_view ws = " \t\r\n\f\v";
  const size_t begin = s.find_first_not_of(ws);
  return begin == s.npos ? std::string_view{} : s.substr(begin, s.find_last_not_of(ws) + 1 - begin);
}

inline float parse_scale(std::string_view value) {
  std::string s(trim(value));
  char* end = nullptr;
  float scale = std::strtof(s.c_str(), &end);
  const auto mantissa = std::string_view(s).substr(0, s.find_first_of("eE"));
  if (s.empty() || s.find_first_not_of("+-0123456789.eE") != s.npos ||
      end != s.c_str() + s.size() || !std::isfinite(scale) ||
      (scale == 0 && mantissa.find_first_of("123456789") != mantissa.npos))
    throw std::runtime_error("invalid LoRA scale");
  return scale;
}

// Slot zero is the base model. Parse the complete list before allocating
// anything so a bad entry can never silently renumber the wire slots.
inline std::vector<SlotSpec> parse_slots(std::string_view list, float scale) {
  std::vector<SlotSpec> slots;
  if (list.empty()) return slots;
  for (;;) {
    if (slots.size() == 15) throw std::runtime_error("too many DANKATTN_NC_LORAS adapters (max 15)");
    const auto comma = list.find(',');
    auto item = trim(list.substr(0, comma));
    const auto eq = item.find('=');
    std::string alias = eq == item.npos ? "lora" + std::to_string(slots.size()+1)
                                        : std::string(trim(item.substr(0, eq)));
    if (eq != item.npos) item.remove_prefix(eq+1);
    const auto at = item.rfind('@');
    const auto path = trim(item.substr(0, at));
    if (alias.empty() || path.empty()) throw std::runtime_error("empty LoRA alias or path");
    for (const auto& slot : slots)
      if (slot.alias == alias) throw std::runtime_error("duplicate LoRA alias " + alias);
    slots.push_back({alias, std::string(path), at == item.npos ? scale : parse_scale(item.substr(at+1))});
    if (comma == list.npos) break;
    list.remove_prefix(comma+1);
  }
  return slots;
}

struct PairHost {
  uint32_t n = 0, k = 0, r = 0;
  std::vector<float> A; // [r, k] row-major
  std::vector<float> B; // [n, r] row-major, pre-scaled
};

struct AdapterHost {
  std::unordered_map<std::string, PairHost> pairs;
  uint32_t max_r = 0;
  float scale_factor = 1.0f;
  size_t total_bytes = 0;
  bool active() const { return !pairs.empty(); }
};

// A pack entry alone does not imply a trunk projection. Embeddings, norms,
// convolution, grouped experts and the separate draft model have no such
// dispatch. Sparse index weights only influence queries above the top-k cap.
inline bool supported_target(std::string_view name, bool sparse_index) {
  if (name == "final.readout" || name == "output.weight") return true;
  if (name.size() < 5 || name[0] != 'b' || name[3] != '.' ||
      name[1] < '0' || name[1] > '9' || name[2] < '0' || name[2] > '9') return false;
  const auto key = name.substr(4);
  return key == "mqa.wq" || key == "mqa.wk" || key == "mqa.wv" || key == "mqa.wo" ||
         key == "dense.in" || key == "dense.w1" || key == "dense.w2" ||
         key == "moe.shared_in" || key == "moe.shared_w1" || key == "moe.shared_w2" ||
         key == "moe.down_proj" || key == "moe.up_proj" || key == "moe.gate" ||
         key == "gdp.wqkv" || key == "gdp.wo_gate" || key == "gdp.wo" ||
         key == "gdp.w_decay" || key == "gdp.w_beta" ||
         (sparse_index && (key == "idx.wq_b" || key == "idx.wk" || key == "idx.weights_proj"));
}

// Check against the selected pack before allocating GPU buffers. Readout and
// the two FFN input residuals are square projections without a pack tensor of
// their own. For the latter, require the corresponding W1 in this block.
inline void validate_targets(const AdapterHost& host, const auto& weights, uint32_t width, bool sparse_index = true) {
  for (const auto& [name, pair] : host.pairs) {
    if (!supported_target(name, sparse_index))
      throw std::runtime_error("unsupported LoRA target " + name + " for this configuration");
    uint32_t n = width, k = width;
    if (name != "final.readout") {
      const bool input = name.ends_with(".dense.in") || name.ends_with(".moe.shared_in");
      const auto it = weights.find(input ? name.substr(0, name.size()-2) + "w1" : name);
      if (it == weights.end() || it->second.experts != 1)
        throw std::runtime_error("unknown or unsupported LoRA target " + name);
      if (!input) n = it->second.n;
      k = it->second.k;
    }
    if (pair.n != n || pair.k != k)
      throw std::runtime_error("LoRA shape mismatch for " + name + ", expected " +
                               std::to_string(n) + " x " + std::to_string(k));
  }
}

inline float bf16_to_f32(uint16_t v) {
  uint32_t bits = uint32_t(v) << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

inline float fp16_to_f32(uint16_t h) {
  uint32_t sign = (h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x03ffu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) bits = sign;
    else {
      exp = 1;
      while (!(mant & 0x0400u)) { mant <<= 1; --exp; }
      mant &= 0x03ffu;
      bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

inline std::string read_file_bytes(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot open " + p.string());
  auto sz = in.tellg();
  if (sz < 0) throw std::runtime_error("cannot stat " + p.string());
  std::string out(size_t(sz), '\0');
  in.seekg(0);
  if (sz > 0 && !in.read(out.data(), sz)) throw std::runtime_error("failed reading " + p.string());
  return out;
}

inline bool extract_json_number(std::string_view json, std::string_view key, double& out) {
  std::string needle = "\"" + std::string(key) + "\"";
  size_t pos = json.find(needle);
  if (pos == std::string_view::npos) return false;
  pos = json.find(':', pos + needle.size());
  if (pos == std::string_view::npos) return false;
  ++pos;
  while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) ++pos;
  std::string num;
  while (pos < json.size() && (std::isdigit(static_cast<unsigned char>(json[pos])) ||
         json[pos] == '-' || json[pos] == '+' || json[pos] == '.' || json[pos] == 'e' || json[pos] == 'E')) {
    num.push_back(json[pos++]);
  }
  if (num.empty()) return false;
  out = std::stod(num);
  return true;
}

inline std::string normalize_key(std::string name, bool& is_a, bool& is_b) {
  is_a = false;
  is_b = false;
  auto strip_suffix = [&](std::string_view suf, bool a) {
    if (name.size() > suf.size() && name.compare(name.size() - suf.size(), suf.size(), suf) == 0) {
      name.resize(name.size() - suf.size());
      if (a) is_a = true; else is_b = true;
      return true;
    }
    return false;
  };
  if (!strip_suffix(".lora_A.weight", true) &&
      !strip_suffix(".lora_A.default.weight", true) &&
      !strip_suffix(".lora_B.weight", false) &&
      !strip_suffix(".lora_B.default.weight", false)) {
    return {};
  }
  for (std::string_view pfx : {"base_model.model.", "model."}) {
    if (name.rfind(pfx, 0) == 0) name.erase(0, pfx.size());
  }
  return name;
}

struct TensorMeta {
  std::string dtype;
  std::vector<uint64_t> shape;
  uint64_t begin = 0, end = 0;
};

inline void skip_ws(std::string_view s, size_t& i) {
  while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
}

inline std::string parse_json_str(std::string_view s, size_t& i) {
  skip_ws(s, i);
  if (i >= s.size() || s[i] != '"') throw std::runtime_error("expected '\"' in safetensors header");
  ++i;
  std::string out;
  while (i < s.size() && s[i] != '"') {
    if (s[i] == '\\' && i + 1 < s.size()) { ++i; out.push_back(s[i++]); }
    else out.push_back(s[i++]);
  }
  if (i >= s.size()) throw std::runtime_error("unterminated string in safetensors header");
  ++i;
  return out;
}

inline uint64_t parse_json_u64(std::string_view s, size_t& i) {
  skip_ws(s, i);
  size_t start = i;
  while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
  if (i == start) throw std::runtime_error("expected integer in safetensors header");
  return std::stoull(std::string(s.substr(start, i - start)));
}

inline void skip_json_val(std::string_view s, size_t& i) {
  skip_ws(s, i);
  if (i >= s.size()) return;
  if (s[i] == '"') { (void)parse_json_str(s, i); return; }
  if (s[i] == '{' || s[i] == '[') {
    int depth = 1;
    ++i;
    while (i < s.size() && depth > 0) {
      if (s[i] == '"') { (void)parse_json_str(s, i); continue; }
      if (s[i] == '{' || s[i] == '[') ++depth;
      else if (s[i] == '}' || s[i] == ']') --depth;
      ++i;
    }
    return;
  }
  while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
}

inline std::unordered_map<std::string, TensorMeta> parse_safetensors_header(std::string_view hdr) {
  std::unordered_map<std::string, TensorMeta> out;
  size_t i = 0;
  skip_ws(hdr, i);
  if (i >= hdr.size() || hdr[i] != '{') throw std::runtime_error("invalid safetensors header");
  ++i;
  while (true) {
    skip_ws(hdr, i);
    if (i < hdr.size() && hdr[i] == '}') break;
    std::string key = parse_json_str(hdr, i);
    skip_ws(hdr, i);
    if (i >= hdr.size() || hdr[i] != ':') throw std::runtime_error("expected ':' in safetensors header");
    ++i;
    if (key == "__metadata__") {
      skip_json_val(hdr, i);
    } else {
      skip_ws(hdr, i);
      if (i >= hdr.size() || hdr[i] != '{') throw std::runtime_error("expected tensor object");
      ++i;
      TensorMeta tm;
      while (true) {
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == '}') { ++i; break; }
        std::string fk = parse_json_str(hdr, i);
        skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] != ':') throw std::runtime_error("expected ':' in tensor object");
        ++i;
        if (fk == "dtype") {
          tm.dtype = parse_json_str(hdr, i);
        } else if (fk == "shape") {
          skip_ws(hdr, i);
          if (i >= hdr.size() || hdr[i] != '[') throw std::runtime_error("expected '[' for shape");
          ++i;
          while (true) {
            skip_ws(hdr, i);
            if (i < hdr.size() && hdr[i] == ']') { ++i; break; }
            tm.shape.push_back(parse_json_u64(hdr, i));
            skip_ws(hdr, i);
            if (i < hdr.size() && hdr[i] == ',') ++i;
          }
        } else if (fk == "data_offsets") {
          skip_ws(hdr, i);
          if (i >= hdr.size() || hdr[i] != '[') throw std::runtime_error("expected '[' for data_offsets");
          ++i;
          tm.begin = parse_json_u64(hdr, i);
          skip_ws(hdr, i);
          if (i >= hdr.size() || hdr[i] != ',') throw std::runtime_error("expected ',' in data_offsets");
          ++i;
          tm.end = parse_json_u64(hdr, i);
          skip_ws(hdr, i);
          if (i >= hdr.size() || hdr[i] != ']') throw std::runtime_error("expected ']' in data_offsets");
          ++i;
        } else {
          skip_json_val(hdr, i);
        }
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == ',') ++i;
      }
      if (!out.emplace(std::move(key), std::move(tm)).second)
        throw std::runtime_error("duplicate safetensors tensor name");
    }
    skip_ws(hdr, i);
    if (i < hdr.size() && hdr[i] == ',') ++i;
  }
  return out;
}

inline std::vector<float> decode_tensor_f32(const char* base, size_t payload_len, const TensorMeta& tm) {
  if (tm.shape.size() != 2) throw std::runtime_error("LoRA tensor must be 2D");
  size_t count = size_t(tm.shape[0]) * size_t(tm.shape[1]);
  size_t elem_bytes = tm.dtype == "F32" ? 4 : (tm.dtype == "F16" || tm.dtype == "BF16") ? 2 : 0;
  if (!elem_bytes) throw std::runtime_error("unsupported LoRA dtype: " + tm.dtype);
  if (tm.end < tm.begin || tm.end > payload_len || tm.end - tm.begin != count * elem_bytes)
    throw std::runtime_error("LoRA tensor byte range mismatch");
  std::vector<float> out(count);
  const char* src = base + tm.begin;
  if (tm.dtype == "F32") {
    std::memcpy(out.data(), src, count * 4);
  } else if (tm.dtype == "BF16") {
    for (size_t i = 0; i < count; ++i) {
      uint16_t u; std::memcpy(&u, src + i * 2, 2);
      out[i] = bf16_to_f32(u);
    }
  } else {
    for (size_t i = 0; i < count; ++i) {
      uint16_t u; std::memcpy(&u, src + i * 2, 2);
      out[i] = fp16_to_f32(u);
    }
  }
  return out;
}

inline AdapterHost load_adapter(const std::string& path_str, float scale_override = 1.0f) {
  namespace fs = std::filesystem;
  fs::path p(path_str);
  fs::path st_path = fs::is_directory(p) ? (p / "adapter_model.safetensors") : p;
  fs::path cfg_path = fs::is_directory(p) ? (p / "adapter_config.json") : (p.parent_path() / "adapter_config.json");

  double cfg_r = 0, cfg_alpha = 0;
  if (fs::exists(cfg_path)) {
    std::string cfg = read_file_bytes(cfg_path);
    extract_json_number(cfg, "r", cfg_r);
    extract_json_number(cfg, "lora_alpha", cfg_alpha);
  }

  std::string raw = read_file_bytes(st_path);
  if (raw.size() < 8) throw std::runtime_error("safetensors file too small");
  uint64_t hdr_len = 0;
  std::memcpy(&hdr_len, raw.data(), 8);
  if (8 + hdr_len > raw.size()) throw std::runtime_error("safetensors header truncated");
  auto metas = parse_safetensors_header(std::string_view(raw.data() + 8, hdr_len));
  const char* payload = raw.data() + 8 + hdr_len;
  size_t payload_len = raw.size() - 8 - hdr_len;

  struct Pending {
    const TensorMeta* a = nullptr;
    const TensorMeta* b = nullptr;
  };
  std::unordered_map<std::string, Pending> pend;
  std::string unsupported;
  for (const auto& [k, tm] : metas) {
    bool is_a = false, is_b = false;
    std::string base = normalize_key(k, is_a, is_b);
    if (base.empty()) {
      if (k.find(".lora_") != k.npos) unsupported = k;
      continue;
    }
    // The bare and PEFT-prefixed names can represent the same projection.
    // Never let unordered map iteration choose the adapter weights.
    auto& pair = pend[base];
    auto& side = is_a ? pair.a : pair.b;
    if (side) throw std::runtime_error("duplicate LoRA tensor for " + base);
    side = &tm;
  }

  if (pend.empty()) throw std::runtime_error("no recognized LoRA A/B pairs in " + st_path.string());
  if (!unsupported.empty()) throw std::runtime_error("unsupported LoRA tensor " + unsupported);
  AdapterHost res;
  res.scale_factor = scale_override;
  for (const auto& [name, pb] : pend) {
    if (!pb.a || !pb.b) throw std::runtime_error("incomplete LoRA A/B pair for " + name);
    if (pb.a->shape.size() != 2 || pb.b->shape.size() != 2)
      throw std::runtime_error("LoRA tensor must be 2D for " + name);
    uint64_t r = pb.a->shape[0];
    uint64_t k = pb.a->shape[1];
    uint64_t n = pb.b->shape[0];
    if (pb.b->shape[1] != r || r == 0 || !n || !k)
      throw std::runtime_error("LoRA rank mismatch for " + name);
    float alpha = (cfg_alpha > 0 && cfg_r > 0) ? float(cfg_alpha / cfg_r) : 1.0f;
    float s = alpha * scale_override;
    if (!std::isfinite(s) || (s == 0 && scale_override != 0))
      throw std::runtime_error("invalid effective LoRA scale for " + name);
    PairHost ph;
    ph.n = uint32_t(n);
    ph.k = uint32_t(k);
    ph.r = uint32_t(r);
    ph.A = decode_tensor_f32(payload, payload_len, *pb.a);
    ph.B = decode_tensor_f32(payload, payload_len, *pb.b);
    if (!std::all_of(ph.A.begin(), ph.A.end(), [](float v) { return std::isfinite(v); }))
      throw std::runtime_error("nonfinite LoRA A weights for " + name);
    for (float& v : ph.B) {
      v *= s;
      if (!std::isfinite(v)) throw std::runtime_error("nonfinite scaled LoRA B weights for " + name);
    }
    res.max_r = std::max(res.max_r, ph.r);
    res.total_bytes += (ph.A.size() + ph.B.size()) * sizeof(float);
    res.pairs.emplace(name, std::move(ph));
  }
  return res;
}

} // namespace nemochonk::lora
