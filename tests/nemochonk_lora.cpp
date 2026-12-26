#include "../engine/nemochonk/lora.h"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

static uint16_t f32_to_bf16(float f) {
  uint32_t u; std::memcpy(&u, &f, 4);
  return uint16_t(u >> 16);
}

static void write_synthetic_adapter(const std::filesystem::path& dir) {
  std::filesystem::create_directories(dir);
  {
    std::ofstream cfg(dir / "adapter_config.json");
    cfg << R"({"r": 2, "lora_alpha": 4})";
  }
  // A: [2, 3] in F32, B: [4, 2] in BF16
  std::vector<float> A = {1.0f, -0.5f, 2.0f, 0.25f, 1.5f, -1.0f};
  std::vector<uint16_t> B_bf16;
  std::vector<float> B = {0.5f, 1.0f, -1.0f, 0.25f, 2.0f, -0.5f, 0.0f, 1.5f};
  for (float v : B) B_bf16.push_back(f32_to_bf16(v));

  size_t a_bytes = A.size() * 4;
  size_t b_bytes = B_bf16.size() * 2;
  std::string hdr =
      "{\"base_model.model.b05.mqa.wq.lora_A.default.weight\":{"
      "\"dtype\":\"F32\",\"shape\":[2,3],\"data_offsets\":[0," + std::to_string(a_bytes) + "]},"
      "\"base_model.model.b05.mqa.wq.lora_B.default.weight\":{"
      "\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[" + std::to_string(a_bytes) + "," +
      std::to_string(a_bytes + b_bytes) + "]}}";
  uint64_t hdr_len = hdr.size();
  std::ofstream st(dir / "adapter_model.safetensors", std::ios::binary);
  st.write(reinterpret_cast<const char*>(&hdr_len), 8);
  st.write(hdr.data(), hdr.size());
  st.write(reinterpret_cast<const char*>(A.data()), a_bytes);
  st.write(reinterpret_cast<const char*>(B_bf16.data()), b_bytes);
}

static void test_runtime_targets(const std::filesystem::path& dir) {
  using namespace nemochonk::lora;
  // Real target sizes with rank-one vectors. Cover both PEFT suffixes and
  // bare, model.*, base_model.model.* and nested model prefixes.
  std::ofstream(dir / "adapter_config.json") << R"({"r":1,"lora_alpha":2})";
  std::string hdr = "{";
  std::vector<float> data;
  auto add = [&](std::string key, uint32_t n, bool named, uint32_t k=3072) {
    for (bool a : {true, false}) {
      auto rows = a ? 1u : n, cols = a ? k : 1u;
      size_t start = data.size()*4;
      data.resize(data.size() + rows*cols, 0.25f);
      if (hdr.size() > 1) hdr += ",";
      hdr += "\"" + key + (a ? ".lora_A" : ".lora_B") + (named ? ".default" : "") +
             ".weight\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(rows) + "," +
             std::to_string(cols) + "],\"data_offsets\":[" + std::to_string(start) + "," +
             std::to_string(data.size()*4) + "]}";
    }
  };
  add("base_model.model.final.readout", 3072, true);
  add("b03.mqa.wq", 4096, false);
  add("model.b03.mqa.wk", 256, false);
  add("base_model.model.model.b03.mqa.wv", 256, true);
  add("b03.mqa.wo", 3072, false, 4096);
  add("b00.dense.in", 3072, false);
  add("b03.moe.shared_in", 3072, false);
  hdr += "}";
  auto write = [&] {
    uint64_t len = hdr.size();
    std::ofstream(dir / "adapter_model.safetensors", std::ios::binary)
        .write(reinterpret_cast<const char*>(&len), 8).write(hdr.data(), hdr.size())
        .write(reinterpret_cast<const char*>(data.data()), data.size()*4);
  };
  write();

  struct Matrix { uint32_t n, k, experts = 1; };
  std::unordered_map<std::string, Matrix> weights{
      {"b03.mqa.wq", {4096,3072}}, {"b03.mqa.wk", {256,3072}}, {"b03.mqa.wv", {256,3072}},
      {"b03.mqa.wo", {3072,4096}}, {"b00.dense.w1", {12288,3072}}, {"b03.moe.shared_w1", {4096,3072}}};
  auto host = load_adapter(dir.string());
  assert(host.pairs.size() == 7);
  validate_targets(host, weights, 3072);
  auto reject = [&] {
    try { validate_targets(host, weights, 3072); assert(false); }
    catch (const std::runtime_error&) {}
  };
  --host.pairs.at("b03.mqa.wq").k;
  reject();
  ++host.pairs.at("b03.mqa.wq").k;
  --host.pairs.at("b03.mqa.wo").k;
  reject();
  ++host.pairs.at("b03.mqa.wo").k;
  --host.pairs.at("final.readout").n;
  reject();
  ++host.pairs.at("final.readout").n;
  weights.erase("b03.moe.shared_w1");
  reject();
  weights.emplace("b03.moe.shared_w1", Matrix{4096,3072});
  // These are real single-expert pack entries, but none has a trunk
  // adapter dispatch. Matching its matrix shape alone must not admit it.
  for (const auto& [name, matrix] : std::unordered_map<std::string, Matrix>{
           {"embed.weight", {262144,3072}},
           {"b00.gdp.qkv_conv", {16896,4}}, {"b03.attn_norm", {1,3072}},
           {"mtp.linear", {3072,6144}}, {"mtp.mqa.wq", {4096,3072}},
           {"mtp.moe.shared_w1", {4096,3072}}}) {
    weights.emplace(name, matrix);
    auto& pair = host.pairs[name];
    pair.n = matrix.n;
    pair.k = matrix.k;
    reject();
    host.pairs.erase(name);
  }
  for (const auto& [name, matrix] : std::unordered_map<std::string, Matrix>{
           {"output.weight", {262144,3072}}, {"b00.gdp.wqkv", {16896,3072}},
           {"b00.gdp.wo_gate", {1536,3072}}, {"b00.gdp.wo", {3072,1536}},
           {"b00.gdp.w_beta", {72,3072}}, {"b00.gdp.w_decay", {24,3072}},
           {"b03.moe.gate", {512,3072}}, {"b03.moe.down_proj", {768,3072}},
           {"b03.moe.up_proj", {3072,768}}, {"b03.idx.wq_b", {512,3072}},
           {"b03.idx.wk", {128,3072}}, {"b03.idx.weights_proj", {4,3072}}}) {
    weights.emplace(name, matrix);
    auto& pair = host.pairs[name];
    pair.n = matrix.n;
    pair.k = matrix.k;
  }
  validate_targets(host, weights, 3072);
  try { validate_targets(host, weights, 3072, false); assert(false); }
  catch (const std::runtime_error& e) { assert(std::string(e.what()).find("idx.") != std::string::npos); }
  host.pairs["b07.unknown"] = host.pairs.at("b03.mqa.wk");
  reject();

  auto reject_file = [&](const char* reason) {
    write();
    try { load_adapter(dir.string()); assert(false); }
    catch (const std::runtime_error& e) { assert(std::string(e.what()).find(reason) != std::string::npos); }
  };
  // Valid pairs must not hide another malformed or ambiguous target.
  const auto saved = hdr;
  for (const auto& [index, value] : std::vector<std::pair<size_t, float>>{
           {0, std::numeric_limits<float>::quiet_NaN()}, {3072, std::numeric_limits<float>::infinity()},
           {3072, std::numeric_limits<float>::max()}}) {
    data[index] = value;
    reject_file("nonfinite");  // max() overflows only after scaling B by alpha / r.
    data[index] = 0.25f;
  }
  hdr.replace(hdr.find(".default."), 9, ".other.");
  reject_file("unsupported LoRA tensor");
  hdr = saved;
  hdr.pop_back();
  add("model.b03.mqa.wq", 4096, true);
  hdr += "}";
  reject_file("duplicate LoRA tensor");
}

static void test_registration() {
  using namespace nemochonk::lora;
  auto slots = parse_slots(" \tred = /a @ +1.5 , /b, blue = /c@-5e-1 ", 0.25f);
  assert(slots.size() == 3);
  assert(slots[0].alias == "red" && slots[0].path == "/a" && slots[0].scale == 1.5f);
  assert(slots[1].alias == "lora2" && slots[1].path == "/b" && slots[1].scale == 0.25f);
  assert(slots[2].alias == "blue" && slots[2].path == "/c" && slots[2].scale == -0.5f);
  assert(parse_slots("", 1).empty());
  auto disabled = parse_slots("off=/a@0.0e9,on=/b", 1);
  assert(disabled.size() == 2 && disabled[0].scale == 0 && disabled[1].scale == 1);
  for (const char* bad : {"x,", ",x", "x, ,y", "x,,y", "x= ", "=x", "x=@1", "x@", "x@nan",
                          "x@1e500", "x@1e-48", "x@1e-1000", "x@3suffix", "x@0x10", "red=x,red=y", "lora2=x,y",
                          "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16"}) {
    try { parse_slots(bad, 1); assert(false); }
    catch (const std::runtime_error&) {}
  }
}

int main() {
  test_registration();
  auto dir = (std::filesystem::temp_directory_path() / "dankattn_lora_test_XXXXXX").string();
  if (!mkdtemp(dir.data())) return 1;
  std::filesystem::path tmp(dir);
  write_synthetic_adapter(tmp);

  auto ad = nemochonk::lora::load_adapter(tmp.string(), 0.5f); // alpha/r = 2.0, * 0.5 = 1.0
  assert(ad.active());
  assert(ad.max_r == 2);
  auto it = ad.pairs.find("b05.mqa.wq");
  assert(it != ad.pairs.end());
  const auto& p = it->second;
  assert(p.n == 4 && p.k == 3 && p.r == 2);

  // Check x @ A^T @ B^T for x = [1, 2, -1]
  float x[3] = {1.0f, 2.0f, -1.0f};
  float t[2] = {0, 0};
  for (uint32_t r = 0; r < p.r; ++r)
    for (uint32_t k = 0; k < p.k; ++k) t[r] += x[k] * p.A[r * p.k + k];
  float y[4] = {0, 0, 0, 0};
  for (uint32_t n = 0; n < p.n; ++n)
    for (uint32_t r = 0; r < p.r; ++r) y[n] += t[r] * p.B[n * p.r + r];
  // Expected:
  // t0 = 1*1 + 2*(-0.5) + (-1)*2 = -2.0
  // t1 = 1*0.25 + 2*1.5 + (-1)*(-1) = 4.25
  // y0 = -2*0.5 + 4.25*1 = 3.25
  // y1 = -2*(-1) + 4.25*0.25 = 3.0625
  // y2 = -2*2 + 4.25*(-0.5) = -6.125
  // y3 = -2*0 + 4.25*1.5 = 6.375
  const float exp[4] = {3.25f, 3.0625f, -6.125f, 6.375f};
  for (int i = 0; i < 4; ++i) {
    assert(std::fabs(y[i] - exp[i]) < 1e-5f);
  }

  // Check scale=2.0 doubles B
  auto ad2 = nemochonk::lora::load_adapter(tmp.string(), 1.0f);
  assert(std::fabs(ad2.pairs.at("b05.mqa.wq").B[0] - 1.0f) < 1e-5f);

  // Unsupported tensor suffixes cannot silently consume a frontend slot.
  auto file = tmp / "adapter_model.safetensors";
  auto raw = nemochonk::lora::read_file_bytes(file);
  for (auto pos = raw.find(".default."); pos != raw.npos; pos = raw.find(".default."))
    raw.replace(pos, 9, ".unknown.");
  std::ofstream(file, std::ios::binary).write(raw.data(), raw.size());
  try { nemochonk::lora::load_adapter(tmp.string()); assert(false); }
  catch (const std::runtime_error& e) {
    assert(std::string(e.what()).find("no recognized") != std::string::npos);
  }
  test_runtime_targets(tmp);
  std::filesystem::remove_all(tmp);
  std::puts("nemochonk_lora PASS");
  return 0;
}
