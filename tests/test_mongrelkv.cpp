// Host C++20 test suite for DankAttn's MongrelKV Qwen4 bridge & OPUS protocol framing.
// Build (with canonical mongrelkv.h):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//       -DDANKATTN_HAS_MONGRELKV=1 -Iengine -I../mongrelkv/c
//       tests/test_mongrelkv.cpp engine/core/mongrelkv_impl.cpp -o /tmp/test_dankattn_mk
// Build (stub mode without mongrelkv.h):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -DDANKATTN_HAS_MONGRELKV=0 -Iengine
//       tests/test_mongrelkv.cpp engine/core/mongrelkv_impl.cpp -o /tmp/test_dankattn_mk_stub

#include "core/mongrelkv.h"
#include "core/proto.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace dankattn::proto;
using namespace dankattn::mongrelkv;

namespace {

static uint32_t f32_bits(float x) {
  uint32_t b = 0;
  std::memcpy(&b, &x, sizeof(b));
  return b;
}

static void push_u32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(uint8_t(v & 0xFFu));
  out.push_back(uint8_t((v >> 8) & 0xFFu));
  out.push_back(uint8_t((v >> 16) & 0xFFu));
  out.push_back(uint8_t((v >> 24) & 0xFFu));
}

static FILE* mem_file(const std::vector<uint8_t>& buf) {
  FILE* f = std::tmpfile();
  assert(f != nullptr);
  if (!buf.empty()) {
    assert(std::fwrite(buf.data(), 1, buf.size(), f) == buf.size());
  }
  std::rewind(f);
  return f;
}

static std::vector<uint8_t> build_opus_packet(uint32_t rid,
                                              uint32_t flags,
                                              uint32_t pos_offset,
                                              const std::vector<uint8_t>& mk_payload,
                                              bool omit_mk_tail = false,
                                              uint32_t override_mk_len = UINT32_MAX) {
  std::vector<uint8_t> buf;
  push_u32(buf, MAGIC_REQ);
  push_u32(buf, rid);
  push_u32(buf, 2u);     // n_ids
  push_u32(buf, 11u);    // id 0
  push_u32(buf, 12u);    // id 1
  push_u32(buf, 32u);    // max_new
  push_u32(buf, flags);  // flags
  push_u32(buf, 1u);     // n_stops
  push_u32(buf, 99u);    // stop 0
  push_u32(buf, f32_bits(0.0f));  // temp
  push_u32(buf, f32_bits(1.0f));  // top_p
  push_u32(buf, 0u);              // top_k
  push_u32(buf, 42u);             // seed lo
  push_u32(buf, 0u);              // seed hi
  if ((flags & FLAG_MONGREL_KV) && !omit_mk_tail) {
    const uint32_t plen =
        override_mk_len == UINT32_MAX ? uint32_t(mk_payload.size()) : override_mk_len;
    push_u32(buf, pos_offset);
    push_u32(buf, plen);
    buf.insert(buf.end(), mk_payload.begin(), mk_payload.end());
  }
  return buf;
}

static void test_opus_proto_mongrel_kv() {
  static_assert(FLAG_MONGREL_KV == 0x10000u);
  const std::vector<uint8_t> payload = {'M', 'H', 'S', 'P', 1, 2, 3, 4, 5};

  // Valid OPUS with FLAG_MONGREL_KV followed by OPCX cancel and standard OPUS (reusing Request).
  std::vector<uint8_t> stream = build_opus_packet(7u, FLAG_MONGREL_KV, 0u, payload);
  push_u32(stream, MAGIC_CANCEL);
  push_u32(stream, 7u);
  auto std_pkt = build_opus_packet(8u, 0u, 0u, {});
  stream.insert(stream.end(), std_pkt.begin(), std_pkt.end());

  FILE* f = mem_file(stream);
  Request req;
  uint32_t ctrl_rid = 0;
  assert(read_packet(req, ctrl_rid, {}, f) == PacketKind::Request);
  assert(req.rid == 7u);
  assert((req.flags & FLAG_MONGREL_KV) != 0u);
  assert(req.mongrel_kv.pos_offset == 0u);
  assert(req.mongrel_kv.payload == payload);

  assert(read_packet(req, ctrl_rid, {}, f) == PacketKind::Cancel);
  assert(ctrl_rid == 7u);

  // Reusing `req` for a standard packet MUST clear stale mongrel_kv state.
  assert(read_packet(req, ctrl_rid, {}, f) == PacketKind::Request);
  assert(req.rid == 8u);
  assert((req.flags & FLAG_MONGREL_KV) == 0u);
  assert(req.mongrel_kv.pos_offset == 0u);
  assert(req.mongrel_kv.payload.empty());
  std::fclose(f);

  // Zero-length payload fails closed.
  {
    auto bad = build_opus_packet(9u, FLAG_MONGREL_KV, 0u, {}, false, 0u);
    FILE* bf = mem_file(bad);
    Request r;
    uint32_t cr = 0;
    assert(read_packet(r, cr, {}, bf) == PacketKind::Eof);
    std::fclose(bf);
  }

  // Oversized payload (> MAX_MONGREL_KV_BYTES) fails closed.
  {
    auto bad = build_opus_packet(10u, FLAG_MONGREL_KV, 0u, {}, false, MAX_MONGREL_KV_BYTES + 1u);
    FILE* bf = mem_file(bad);
    Request r;
    uint32_t cr = 0;
    assert(read_packet(r, cr, {}, bf) == PacketKind::Eof);
    std::fclose(bf);
  }

  // Truncated payload fails closed.
  {
    auto bad = build_opus_packet(11u, FLAG_MONGREL_KV, 0u, payload);
    bad.pop_back();
    FILE* bf = mem_file(bad);
    Request r;
    uint32_t cr = 0;
    assert(read_packet(r, cr, {}, bf) == PacketKind::Eof);
    std::fclose(bf);
  }
}

#if DANKATTN_HAS_MONGRELKV

struct MockQwen4Slot {
  Qwen4Geometry geom;
  uint32_t kv_cap = 0;
  bool kv8 = false;

  std::vector<std::vector<uint8_t>> S_buf;
  std::vector<std::vector<uint8_t>> convh_buf;
  std::vector<std::vector<uint8_t>> Kc_buf;
  std::vector<std::vector<uint8_t>> Vc_buf;
  std::vector<std::vector<uint8_t>> rawk_buf;
  std::vector<std::vector<uint8_t>> bk_buf;
  std::vector<std::vector<uint8_t>> plehist_buf;
  std::vector<uint8_t> h_last_row_buf;

  static MockQwen4Slot make(const Qwen4Geometry& g, uint32_t kv_cap_in, bool kv8_in, uint8_t fill = 0x00u) {
    MockQwen4Slot s;
    s.geom = g;
    s.kv_cap = kv_cap_in;
    s.kv8 = kv8_in;
    const size_t gdn_c = size_t(2u) * g.nk * g.dk + size_t(g.nv) * g.dv;
    const size_t gdn_conv_bytes = size_t(2u) * (g.dconv - 1u) * gdn_c * sizeof(float);
    const size_t gdn_state_bytes = size_t(g.nv) * g.dv * g.dk * sizeof(float);
    const size_t ple_bytes = size_t(2u) * (g.ple_conv_k - 1u) * g.ple_ngram * g.HC * g.H * sizeof(float);
    const size_t kv_bytes = kv8_in
        ? size_t(kv_cap_in) * g.nkv * g.hd + size_t(kv_cap_in) * g.nkv * (g.hd / 32u) * sizeof(uint16_t)
        : size_t(kv_cap_in) * g.nkv * g.hd * sizeof(uint16_t);
    const size_t rawk_bytes = size_t(kv_cap_in) * g.ihd * sizeof(uint16_t);
    const size_t bk_rows = size_t(kv_cap_in / g.ratio) + 128u;
    const size_t bk_bytes = bk_rows * g.ihd * sizeof(float);

    s.S_buf.resize(g.nL);
    s.convh_buf.resize(g.nL);
    s.Kc_buf.resize(g.nL);
    s.Vc_buf.resize(g.nL);
    s.rawk_buf.resize(g.nL);
    s.bk_buf.resize(g.nL);
    s.plehist_buf.resize(g.nL);
    s.h_last_row_buf.assign(size_t(g.HC) * g.H * sizeof(float), fill);

    for (uint32_t i = 0; i < g.nL; ++i) {
      if (g.is_attn[i]) {
        s.Kc_buf[i].assign(kv_bytes, fill);
        s.Vc_buf[i].assign(kv_bytes, fill);
        s.rawk_buf[i].assign(rawk_bytes, fill);
        s.bk_buf[i].assign(bk_bytes, fill);
      } else {
        s.S_buf[i].assign(gdn_state_bytes, fill);
        s.convh_buf[i].assign(gdn_conv_bytes, fill);
      }
      if (g.is_ple[i]) {
        s.plehist_buf[i].assign(ple_bytes, fill);
      }
    }
    return s;
  }

  Qwen4SlotView view() {
    Qwen4SlotView v;
    v.kv_cap = kv_cap;
    v.kv8 = kv8;
    v.h_last_row = reinterpret_cast<float*>(h_last_row_buf.data());
    v.h_last_row_bytes = h_last_row_buf.size();
    v.layers.resize(geom.nL);
    for (uint32_t i = 0; i < geom.nL; ++i) {
      auto& lv = v.layers[i];
      if (!S_buf[i].empty()) {
        lv.S = reinterpret_cast<float*>(S_buf[i].data());
        lv.S_bytes = S_buf[i].size();
      }
      if (!convh_buf[i].empty()) {
        lv.convh = reinterpret_cast<float*>(convh_buf[i].data());
        lv.convh_bytes = convh_buf[i].size();
      }
      if (!Kc_buf[i].empty()) {
        lv.Kc = Kc_buf[i].data();
        lv.Kc_bytes = Kc_buf[i].size();
      }
      if (!Vc_buf[i].empty()) {
        lv.Vc = Vc_buf[i].data();
        lv.Vc_bytes = Vc_buf[i].size();
      }
      if (!rawk_buf[i].empty()) {
        lv.rawk = reinterpret_cast<uint16_t*>(rawk_buf[i].data());
        lv.rawk_bytes = rawk_buf[i].size();
      }
      if (!bk_buf[i].empty()) {
        lv.bk = reinterpret_cast<float*>(bk_buf[i].data());
        lv.bk_bytes = bk_buf[i].size();
      }
      if (!plehist_buf[i].empty()) {
        lv.plehist = reinterpret_cast<float*>(plehist_buf[i].data());
        lv.plehist_bytes = plehist_buf[i].size();
      }
    }
    return v;
  }

  bool all_bytes_equal(uint8_t val) const {
    auto check_vec = [val](const std::vector<uint8_t>& b) {
      for (uint8_t x : b) {
        if (x != val) return false;
      }
      return true;
    };
    if (!check_vec(h_last_row_buf)) return false;
    for (uint32_t i = 0; i < geom.nL; ++i) {
      if (!check_vec(S_buf[i]) || !check_vec(convh_buf[i]) || !check_vec(Kc_buf[i]) ||
          !check_vec(Vc_buf[i]) || !check_vec(rawk_buf[i]) || !check_vec(bk_buf[i]) ||
          !check_vec(plehist_buf[i])) {
        return false;
      }
    }
    return true;
  }
};

struct SyntheticMhspFixture {
  Qwen4Geometry geom;
  uint32_t n_pos = 0;
  std::vector<int32_t> tok_hist;
  std::vector<float> k_f32;
  std::vector<float> v_f32;
  std::vector<float> idx_ring;
  std::vector<float> idx_pool;
  std::vector<float> gdn_conv;
  std::vector<float> gdn_state;
  std::vector<float> ple_conv;
  std::vector<float> last_h_nextn;
  std::vector<uint8_t> wire;
};

static SyntheticMhspFixture build_mhsp_fixture(uint32_t n_pos,
                                               uint8_t kv_type,
                                               mk_hybrid_recurrent_quant_t rquant) {
  SyntheticMhspFixture fx;
  fx.n_pos = n_pos;
  fx.geom.H = 16;
  fx.geom.HC = 2;
  fx.geom.nL = 2;
  fx.geom.vocab = 1024;
  fx.geom.nkv = 2;
  fx.geom.hd = 64;     // multiple of 32 (exercises 2 x 32-dim vperm & kv8 groups!)
  fx.geom.ihd = 16;
  fx.geom.ratio = 4;   // pool stride = 4
  fx.geom.nk = 2;
  fx.geom.nv = 4;
  fx.geom.dk = 8;
  fx.geom.dv = 8;
  fx.geom.dconv = 4;
  fx.geom.ple_conv_k = 4;
  fx.geom.ple_ngram = 3;
  fx.geom.cap = 256;
  fx.geom.is_attn = {0u, 1u};  // layer 0 = GDN+PLE, layer 1 = QSA
  fx.geom.is_ple = {1u, 0u};

  const size_t kv_elems = size_t(n_pos) * fx.geom.nkv * fx.geom.hd;
  const uint32_t n_pool = n_pos / fx.geom.ratio;
  const size_t gdn_c = size_t(2u) * fx.geom.nk * fx.geom.dk + size_t(fx.geom.nv) * fx.geom.dv;
  const size_t gdn_conv_elems = size_t(fx.geom.dconv - 1u) * gdn_c;
  const size_t gdn_state_elems = size_t(fx.geom.nv) * fx.geom.dv * fx.geom.dk;
  const size_t ple_elems = size_t(fx.geom.ple_conv_k - 1u) * fx.geom.ple_ngram * fx.geom.HC * fx.geom.H;
  const size_t nextn_elems = size_t(fx.geom.HC) * fx.geom.H;

  fx.tok_hist.resize(n_pos);
  std::vector<uint8_t> tok_le(size_t(n_pos) * 4u);
  for (uint32_t i = 0; i < n_pos; ++i) {
    const uint32_t tid = 10u + ((i * 7u) % 900u);
    fx.tok_hist[i] = int32_t(tid);
    tok_le[size_t(i) * 4u + 0u] = uint8_t(tid & 0xFFu);
    tok_le[size_t(i) * 4u + 1u] = uint8_t((tid >> 8) & 0xFFu);
    tok_le[size_t(i) * 4u + 2u] = uint8_t((tid >> 16) & 0xFFu);
    tok_le[size_t(i) * 4u + 3u] = uint8_t((tid >> 24) & 0xFFu);
  }

  fx.k_f32.resize(kv_elems);
  fx.v_f32.resize(kv_elems);
  for (size_t i = 0; i < kv_elems; ++i) {
    fx.k_f32[i] = std::sin(float(i) * 0.031f) * 1.75f;
    fx.v_f32[i] = std::cos(float(i) * 0.023f) * 1.50f;
  }

  fx.idx_ring.resize(size_t(MK_MHSP_INDEXER_RING_ENTRIES) * fx.geom.ihd);
  for (size_t i = 0; i < fx.idx_ring.size(); ++i) {
    fx.idx_ring[i] = std::sin(float(i + 11) * 0.07f) * 0.8f;
  }
  fx.idx_pool.resize(size_t(n_pool) * fx.geom.ihd);
  for (size_t i = 0; i < fx.idx_pool.size(); ++i) {
    fx.idx_pool[i] = std::cos(float(i + 5) * 0.11f) * 0.9f;
  }

  fx.gdn_conv.resize(gdn_conv_elems);
  for (size_t i = 0; i < gdn_conv_elems; ++i) {
    fx.gdn_conv[i] = std::sin(float(i + 3) * 0.05f) * 0.6f;
  }
  fx.gdn_state.resize(gdn_state_elems);
  for (size_t i = 0; i < gdn_state_elems; ++i) {
    fx.gdn_state[i] = std::cos(float(i + 1) * 0.04f) * 1.2f;
  }
  fx.ple_conv.resize(ple_elems);
  for (size_t i = 0; i < ple_elems; ++i) {
    fx.ple_conv[i] = std::sin(float(i + 17) * 0.02f) * 0.4f;
  }
  fx.last_h_nextn.resize(nextn_elems);
  for (size_t i = 0; i < nextn_elems; ++i) {
    fx.last_h_nextn[i] = float(int(i) - 16) * 0.125f;
  }

  // Encode K/V payload into F16 or Q8_0 bytes.
  std::vector<uint8_t> k_bytes, v_bytes;
  if (kv_type == MK_HYBRID_KV_F16) {
    k_bytes.resize(kv_elems * 2u);
    v_bytes.resize(kv_elems * 2u);
    for (size_t i = 0; i < kv_elems; ++i) {
      uint16_t kh = 0, vh = 0;
      assert(mk_f32_to_f16_finite(fx.k_f32[i], &kh) == MK_OK);
      assert(mk_f32_to_f16_finite(fx.v_f32[i], &vh) == MK_OK);
      k_bytes[i * 2u] = uint8_t(kh & 0xFFu);
      k_bytes[i * 2u + 1u] = uint8_t(kh >> 8);
      v_bytes[i * 2u] = uint8_t(vh & 0xFFu);
      v_bytes[i * 2u + 1u] = uint8_t(vh >> 8);
    }
  } else {
    uint8_t* kp = nullptr;
    uint8_t* vp = nullptr;
    size_t kl = 0, vl = 0;
    assert(mk_hybrid_kv_quantize_q8_0(fx.k_f32.data(), kv_elems, &kp, &kl) == MK_OK);
    assert(mk_hybrid_kv_quantize_q8_0(fx.v_f32.data(), kv_elems, &vp, &vl) == MK_OK);
    k_bytes.assign(kp, kp + kl);
    v_bytes.assign(vp, vp + vl);
    mk_free(kp);
    mk_free(vp);
  }

  mk_mhsp_page_t page{};
  std::memcpy(page.envelope.magic, "MHSP", 4);
  page.envelope.version = (rquant == MK_RECURRENT_FP32) ? 1u : 2u;
  page.envelope.flags = 0u;
  page.envelope.n_pos = n_pos;
  page.envelope.tmax = 256u;
  std::memset(page.envelope.model_fingerprint, 0x11, MK_FINGERPRINT_BYTES);
  std::memset(page.envelope.tokenizer_fingerprint, 0x22, MK_FINGERPRINT_BYTES);
  std::memset(page.envelope.adapter_fingerprint, 0x33, MK_FINGERPRINT_BYTES);
  mk_sha256(tok_le.data(), tok_le.size(), page.envelope.prefix_token_sha256);

  page.header.hidden = fx.geom.H;
  page.header.n_layers = fx.geom.nL;
  page.header.n_qsa = 1u;
  page.header.n_gdn = 1u;
  page.header.n_kv_heads = fx.geom.nkv;
  page.header.head_dim = fx.geom.hd;
  page.header.idx_hd = fx.geom.ihd;
  page.header.idx_kpool = fx.geom.ratio;
  page.header.ple_index = 0u;
  page.header.hc = fx.geom.HC;
  page.header.gdn_nk = fx.geom.nk;
  page.header.gdn_nv = fx.geom.nv;
  page.header.gdn_dk = fx.geom.dk;
  page.header.gdn_dv = fx.geom.dv;
  page.header.gdn_dconv = fx.geom.dconv;
  page.header.ple_conv_k = fx.geom.ple_conv_k;
  page.header.ple_ngram = fx.geom.ple_ngram;
  page.header.vocab = fx.geom.vocab;
  page.header.kv_type = kv_type;
  page.header.has_mtp = 0u;
  page.header.enable_thinking = 0u;

  mk_mhsp_layer_t layers[2]{};
  // Layer 0: GDN + PLE
  layers[0].row.layer_id = 0u;
  layers[0].row.layer_type = MK_MHSP_LAYER_TYPE_GDN;
  layers[0].row.presence = MK_MHSP_PRESENCE_CONV | MK_MHSP_PRESENCE_GDN;
  layers[0].row.pool_stride = fx.geom.ratio;
  layers[0].row.n_pool = n_pool;
  layers[0].gdn_conv_state = fx.gdn_conv.data();
  layers[0].gdn_conv_len = fx.gdn_conv.size();
  layers[0].gdn_state = fx.gdn_state.data();
  layers[0].gdn_state_len = fx.gdn_state.size();

  // Layer 1: QSA
  layers[1].row.layer_id = 1u;
  layers[1].row.layer_type = MK_MHSP_LAYER_TYPE_QSA;
  layers[1].row.presence = MK_MHSP_PRESENCE_KV | MK_MHSP_PRESENCE_INDEXER;
  layers[1].row.pool_stride = fx.geom.ratio;
  layers[1].row.n_pool = n_pool;
  layers[1].k_bytes = k_bytes.data();
  layers[1].v_bytes = v_bytes.data();
  layers[1].kv_bytes_len = k_bytes.size();
  layers[1].indexer_ring = fx.idx_ring.data();
  layers[1].indexer_ring_len = fx.idx_ring.size();
  layers[1].indexer_pooled_keys = fx.idx_pool.data();
  layers[1].indexer_pooled_len = fx.idx_pool.size();

  page.layers = layers;
  page.n_layer_rows = 2u;
  page.ple_conv = fx.ple_conv.data();
  page.ple_conv_len = fx.ple_conv.size();
  page.tok_hist = fx.tok_hist.data();
  page.tok_hist_len = fx.tok_hist.size();
  page.last_h_nextn = fx.last_h_nextn.data();
  page.last_h_nextn_len = fx.last_h_nextn.size();

  uint8_t* raw = nullptr;
  size_t raw_len = 0;
  assert(mk_mhsp_encode(&page, rquant, &raw, &raw_len) == MK_OK);
  fx.wire.assign(raw, raw + raw_len);
  mk_free(raw);
  return fx;
}

static void verify_qwen4_hydration(uint32_t n_pos,
                                   uint8_t kv_type,
                                   mk_hybrid_recurrent_quant_t rquant,
                                   bool kv8_slot) {
  auto fx = build_mhsp_fixture(n_pos, kv_type, rquant);
  const uint32_t kv_cap = std::max<uint32_t>(n_pos + 32u, 128u);
  auto slot = MockQwen4Slot::make(fx.geom, kv_cap, kv8_slot, 0xCCu);
  auto view = slot.view();

  uint32_t peeked = 0;
  std::string err;
  assert(peek_mhsp_n_pos(fx.wire.data(), fx.wire.size(), &peeked, &err));
  assert(peeked == n_pos);

  HydratedQwen4Info info;
  assert(hydrate_qwen4_slot(fx.geom, view, fx.wire.data(), fx.wire.size(), 0u, 8u, &info, &err));
  assert(info.n_pos == n_pos);
  assert(info.version == (rquant == MK_RECURRENT_FP32 ? 1u : 2u));
  assert(info.populated_qsa == 1u);
  assert(info.populated_gdn == 1u);
  assert(!info.mtp_present);
  assert(info.tok_hist.size() == n_pos);
  for (uint32_t i = 0; i < n_pos; ++i) {
    assert(info.tok_hist[i] == uint32_t(fx.tok_hist[i]));
  }

  // Decode expected K/V & GDN state straight from canonical mk_mhsp_decode for exact comparison.
  mk_mhsp_page_t decoded{};
  assert(mk_mhsp_decode(fx.wire.data(), fx.wire.size(), &decoded) == MK_OK);
  const size_t kv_elems = size_t(n_pos) * fx.geom.nkv * fx.geom.hd;
  std::vector<float> exp_k(kv_elems), exp_v(kv_elems);
  assert(mk_hybrid_kv_dequantize(decoded.layers[1].k_bytes, decoded.layers[1].kv_bytes_len,
                                 decoded.header.kv_type, n_pos, fx.geom.nkv, fx.geom.hd,
                                 exp_k.data(), kv_elems) == MK_OK);
  assert(mk_hybrid_kv_dequantize(decoded.layers[1].v_bytes, decoded.layers[1].kv_bytes_len,
                                 decoded.header.kv_type, n_pos, fx.geom.nkv, fx.geom.hd,
                                 exp_v.data(), kv_elems) == MK_OK);

  // Verify Kc and vperm'd Vc layouts on BOTH BF16 (kv8=false) and Q8_0 (kv8=true)!
  if (!kv8_slot) {
    const auto* kc = reinterpret_cast<const uint16_t*>(slot.Kc_buf[1].data());
    const auto* vc = reinterpret_cast<const uint16_t*>(slot.Vc_buf[1].data());
    for (size_t row = 0; row < size_t(n_pos) * fx.geom.nkv; ++row) {
      for (uint32_t d = 0; d < fx.geom.hd; ++d) {
        uint16_t ek = 0, ev = 0;
        assert(mk_f32_to_bf16_finite(exp_k[row * fx.geom.hd + d], &ek) == MK_OK);
        assert(mk_f32_to_bf16_finite(exp_v[row * fx.geom.hd + d], &ev) == MK_OK);
        assert(kc[row * fx.geom.hd + d] == ek);
        assert(vc[row * fx.geom.hd + vperm(d)] == ev);
      }
    }
  } else {
    const size_t stride_bytes = size_t(kv_cap) * fx.geom.nkv * fx.geom.hd;
    const auto* kq = reinterpret_cast<const int8_t*>(slot.Kc_buf[1].data());
    const auto* ks = reinterpret_cast<const uint16_t*>(slot.Kc_buf[1].data() + stride_bytes);
    const auto* vq = reinterpret_cast<const int8_t*>(slot.Vc_buf[1].data());
    const auto* vs = reinterpret_cast<const uint16_t*>(slot.Vc_buf[1].data() + stride_bytes);
    const uint32_t ng = fx.geom.hd / 32u;
    for (size_t row = 0; row < size_t(n_pos) * fx.geom.nkv; ++row) {
      for (uint32_t d = 0; d < fx.geom.hd; ++d) {
        const uint32_t g = d / 32u;
        const float k_rec = float(kq[row * fx.geom.hd + d]) * mk_f16_to_f32(ks[row * ng + g]);
        const float v_rec = float(vq[row * fx.geom.hd + vperm(d)]) * mk_f16_to_f32(vs[row * ng + g]);
        assert(std::fabs(k_rec - exp_k[row * fx.geom.hd + d]) <= 0.03f);
        assert(std::fabs(v_rec - exp_v[row * fx.geom.hd + d]) <= 0.03f);
      }
    }
  }

  // Verify rawk circular ring tail p in [max(0, n_pos - 64), n_pos) -> rawk[p] and zeros before ring_start!
  const auto* rawk = reinterpret_cast<const uint16_t*>(slot.rawk_buf[1].data());
  const uint32_t ring_start = n_pos > 64u ? (n_pos - 64u) : 0u;
  for (uint32_t p = 0; p < n_pos; ++p) {
    for (uint32_t d = 0; d < fx.geom.ihd; ++d) {
      if (p < ring_start) {
        assert(rawk[size_t(p) * fx.geom.ihd + d] == 0u);
      } else {
        uint16_t eb = 0;
        assert(mk_f32_to_bf16_finite(fx.idx_ring[size_t(p & 63u) * fx.geom.ihd + d], &eb) == MK_OK);
        assert(rawk[size_t(p) * fx.geom.ihd + d] == eb);
      }
    }
  }

  // Verify bk pooled keys + zeroed padding after n_pool.
  const auto* bk = reinterpret_cast<const float*>(slot.bk_buf[1].data());
  const uint32_t n_pool = n_pos / fx.geom.ratio;
  for (size_t i = 0; i < size_t(n_pool) * fx.geom.ihd; ++i) {
    assert(bk[i] == fx.idx_pool[i]);
  }
  for (size_t i = size_t(n_pool) * fx.geom.ihd; i < size_t(n_pool + 8u) * fx.geom.ihd; ++i) {
    assert(bk[i] == 0.0f);
  }

  // Verify GDN recurrent state S (exact FP32 restored values from mk_mhsp_decode).
  const auto* s_ptr = reinterpret_cast<const float*>(slot.S_buf[0].data());
  for (size_t i = 0; i < decoded.layers[0].gdn_state_len; ++i) {
    assert(s_ptr[i] == decoded.layers[0].gdn_state[i]);
  }

  // Verify convh ping-pong slot 0 populated and slot 1 strictly zeroed!
  const auto* ch = reinterpret_cast<const float*>(slot.convh_buf[0].data());
  const size_t ch_n = fx.gdn_conv.size();
  for (size_t i = 0; i < ch_n; ++i) {
    assert(ch[i] == fx.gdn_conv[i]);
    assert(ch[ch_n + i] == 0.0f);
  }

  // Verify plehist ping-pong slot 0 populated and slot 1 strictly zeroed!
  const auto* ph = reinterpret_cast<const float*>(slot.plehist_buf[0].data());
  const size_t ph_n = fx.ple_conv.size();
  for (size_t i = 0; i < ph_n; ++i) {
    assert(ph[i] == fx.ple_conv[i]);
    assert(ph[ph_n + i] == 0.0f);
  }

  // Verify h_last_row!
  const auto* hl = reinterpret_cast<const float*>(slot.h_last_row_buf.data());
  for (size_t i = 0; i < fx.last_h_nextn.size(); ++i) {
    assert(hl[i] == fx.last_h_nextn[i]);
  }

  mk_mhsp_page_free(&decoded);
}

static void test_atomic_two_phase_failure_zero_mutation() {
  auto fx = build_mhsp_fixture(12u, MK_HYBRID_KV_F16, MK_RECURRENT_INT8_G32);
  constexpr uint8_t SENTINEL = 0xA5u;

  auto expect_fail_no_mutate = [&](const Qwen4Geometry& g,
                                   uint32_t kv_cap,
                                   const uint8_t* wire,
                                   size_t wire_len,
                                   uint32_t pos_offset,
                                   size_t suffix_len,
                                   const char* expect_substr) {
    auto slot = MockQwen4Slot::make(g, kv_cap, false, SENTINEL);
    auto view = slot.view();
    HydratedQwen4Info info;
    std::string err;
    const bool ok = hydrate_qwen4_slot(g, view, wire, wire_len, pos_offset, suffix_len, &info, &err);
    assert(!ok);
    assert(!err.empty());
    if (expect_substr) {
      assert(err.find(expect_substr) != std::string::npos);
    }
    assert(slot.all_bytes_equal(SENTINEL));
  };

  // 1. Non-zero pos_offset
  expect_fail_no_mutate(fx.geom, 64u, fx.wire.data(), fx.wire.size(), 1u, 4u, "pos_offset");

  // 2. Geometry mismatch (H)
  {
    auto g2 = fx.geom;
    g2.H += 8u;
    expect_fail_no_mutate(g2, 64u, fx.wire.data(), fx.wire.size(), 0u, 4u, "geometry");
  }

  // 3. Context overflow
  expect_fail_no_mutate(fx.geom, 64u, fx.wire.data(), fx.wire.size(), 0u, 240u, "capacity");

  // 4. Undersized kv_cap
  expect_fail_no_mutate(fx.geom, 8u, fx.wire.data(), fx.wire.size(), 0u, 4u, "capacity");

  // 5. Non-finite NaN injected into last_h_nextn tail
  {
    auto bad = fx.wire;
    bad[bad.size() - 4u] = 0x00u;
    bad[bad.size() - 3u] = 0x00u;
    bad[bad.size() - 2u] = 0xC0u;
    bad[bad.size() - 1u] = 0x7Fu;  // IEEE-754 qNaN
    expect_fail_no_mutate(fx.geom, 64u, bad.data(), bad.size(), 0u, 4u, "invalid MHSP");
  }

  // 6. Corrupted envelope prefix_token_sha256 (byte 120)
  {
    auto bad = fx.wire;
    bad[120u] ^= 0xFFu;
    expect_fail_no_mutate(fx.geom, 64u, bad.data(), bad.size(), 0u, 4u, "invalid MHSP");
  }

  // 7. Unknown magic
  {
    const uint8_t nope[16] = {'N', 'O', 'P', 'E', 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    expect_fail_no_mutate(fx.geom, 64u, nope, sizeof(nope), 0u, 4u, "magic");
  }

  // 8. Valid MKKV page -> wire-validated then rejected as unsupported architecture!
  {
    std::vector<float> k(2u * 2u * 64u, 0.25f), v(2u * 2u * 64u, -0.25f);
    mk_mkkv_layer_input_t lin{};
    lin.layer_id = 23u;
    lin.is_global = 1u;
    lin.head_dim = 64u;
    lin.quant = MK_MKKV_QUANT_BF16;
    lin.k_f32 = k.data();
    lin.v_f32 = v.data();
    uint8_t* mkkv = nullptr;
    size_t mkkv_len = 0;
    assert(mk_mkkv_encode_v1(MK_SCOPE_DONOR_23_ONLY, MK_MKKV_QUANT_BF16, 2u, 2u, &lin, 1u, 0, &mkkv, &mkkv_len) == MK_OK);
    expect_fail_no_mutate(fx.geom, 64u, mkkv, mkkv_len, 0u, 4u, "unsupported architecture");
    uint32_t pn = 0;
    std::string perr;
    assert(!peek_mhsp_n_pos(mkkv, mkkv_len, &pn, &perr));
    assert(perr.find("unsupported architecture") != std::string::npos);
    mk_free(mkkv);
  }
}

static std::vector<uint8_t> read_all(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  assert(in.good());
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), {});
}

static fs::path find_conformance_dir() {
  if (const char* env = std::getenv("MONGRELKV_CONFORMANCE_DIR"); env && env[0] != '\0') {
    fs::path p(env);
    if (fs::is_directory(p)) return p;
  }
  for (const char* rel : {"../mongrelkv/conformance", "third_party/mongrelkv/conformance"}) {
    fs::path p(rel);
    if (fs::is_directory(p)) return p;
  }
  return {};
}

static void test_official_conformance_and_posix_confinement() {
  // 1. POSIX confinement (traversal, intra-dir symlink, intermediate-dir symlink, real mkfifo).
#if defined(__unix__) || defined(__APPLE__)
  assert(mk_has_confined_posix_loader() != 0);
  const fs::path tmp = fs::temp_directory_path() / ("dankattn_mk_confine_" + std::to_string(::getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp / "allowed" / "sub");
  fs::create_directories(tmp / "outside");
  {
    std::ofstream(tmp / "allowed" / "ok.bin", std::ios::binary) << "hello";
    std::ofstream(tmp / "allowed" / "sub" / "deep.bin", std::ios::binary) << "deep";
    std::ofstream(tmp / "outside" / "secret.bin", std::ios::binary) << "secret";
  }
  fs::create_symlink(tmp / "outside" / "secret.bin", tmp / "allowed" / "escape_link.bin");
  fs::create_symlink(tmp / "allowed" / "ok.bin", tmp / "allowed" / "intra_link.bin");
  fs::create_symlink(tmp / "allowed" / "sub", tmp / "allowed" / "dir_link");
  const fs::path fifo_path = tmp / "allowed" / "pipe.bin";
  assert(::mkfifo(fifo_path.c_str(), 0600) == 0);

  uint8_t* data = nullptr;
  size_t len = 0;
  const std::string adir = (tmp / "allowed").string();
  assert(mk_read_file_confined(adir.c_str(), "ok.bin", 1024u, &data, &len) == MK_OK);
  assert(len == 5u && std::memcmp(data, "hello", 5u) == 0);
  mk_free(data);
  data = nullptr;

  assert(mk_read_file_confined(adir.c_str(), "../outside/secret.bin", 1024u, &data, &len) != MK_OK);
  assert(mk_read_file_confined(adir.c_str(), "escape_link.bin", 1024u, &data, &len) != MK_OK);
  assert(mk_read_file_confined(adir.c_str(), "intra_link.bin", 1024u, &data, &len) != MK_OK);
  assert(mk_read_file_confined(adir.c_str(), "dir_link/deep.bin", 1024u, &data, &len) != MK_OK);
  assert(mk_read_file_confined(adir.c_str(), "pipe.bin", 1024u, &data, &len) != MK_OK);
  fs::remove_all(tmp);
#endif

  // 2. Official conformance fixtures (dynamic discovery; zero hardcoded paths).
  const fs::path conf_dir = find_conformance_dir();
  if (conf_dir.empty()) {
    std::printf("note: conformance dir not present; skipping fixture sweep\n");
    return;
  }

  size_t pos_count = 0, neg_count = 0;
  auto dummy_fx = build_mhsp_fixture(12u, MK_HYBRID_KV_F16, MK_RECURRENT_FP32);

  for (const auto& entry : fs::directory_iterator(conf_dir / "positive")) {
    if (!entry.is_regular_file()) continue;
    const auto ext = entry.path().extension().string();
    if (ext != ".mkkv" && ext != ".mhsp" && ext != ".chsp") continue;
    auto blob = read_all(entry.path());
    const mk_format_t fmt = mk_detect_format(blob.data(), blob.size());
    if (ext == ".mkkv") {
      assert(fmt == MK_FORMAT_MKKV);
      mk_mkkv_page_t p{};
      assert(mk_mkkv_parse(blob.data(), blob.size(), 0, &p) == MK_OK);
      mk_mkkv_page_free(&p);
      // Must fail closed on Qwen4 with unsupported architecture.
      auto slot = MockQwen4Slot::make(dummy_fx.geom, 64u, false, 0xA5u);
      std::string err;
      assert(!hydrate_qwen4_slot(dummy_fx.geom, slot.view(), blob.data(), blob.size(), 0u, 2u, nullptr, &err));
      assert(err.find("unsupported architecture") != std::string::npos);
      assert(slot.all_bytes_equal(0xA5u));
    } else if (ext == ".chsp") {
      assert(fmt == MK_FORMAT_CHSP);
      mk_chsp_page_t p{};
      assert(mk_chsp_decode(blob.data(), blob.size(), &p) == MK_OK);
      mk_chsp_page_free(&p);
      auto slot = MockQwen4Slot::make(dummy_fx.geom, 64u, false, 0xA5u);
      std::string err;
      assert(!hydrate_qwen4_slot(dummy_fx.geom, slot.view(), blob.data(), blob.size(), 0u, 2u, nullptr, &err));
      assert(err.find("unsupported architecture") != std::string::npos);
      assert(slot.all_bytes_equal(0xA5u));
    } else if (ext == ".mhsp") {
      assert(fmt == MK_FORMAT_MHSP);
      mk_mhsp_page_t p{};
      assert(mk_mhsp_decode(blob.data(), blob.size(), &p) == MK_OK);
      // Build exact matching geometry and verify DankAttn hydration succeeds on BOTH BF16 & kv8!
      Qwen4Geometry g;
      g.H = p.header.hidden;
      g.HC = p.header.hc;
      g.nL = p.header.n_layers;
      g.vocab = p.header.vocab;
      g.nkv = p.header.n_kv_heads;
      g.hd = p.header.head_dim;
      g.ihd = p.header.idx_hd;
      g.ratio = p.header.idx_kpool;
      g.nk = p.header.gdn_nk;
      g.nv = p.header.gdn_nv;
      g.dk = p.header.gdn_dk;
      g.dv = p.header.gdn_dv;
      g.dconv = p.header.gdn_dconv;
      g.ple_conv_k = p.header.ple_conv_k;
      g.ple_ngram = p.header.ple_ngram;
      g.cap = std::max<uint32_t>(p.envelope.n_pos + 64u, 256u);
      g.is_attn.assign(g.nL, 0u);
      g.is_ple.assign(g.nL, 0u);
      g.is_ple[p.header.ple_index] = 1u;
      for (size_t i = 0; i < p.n_layer_rows; ++i) {
        if (p.layers[i].row.layer_type == MK_MHSP_LAYER_TYPE_QSA) {
          g.is_attn[p.layers[i].row.layer_id] = 1u;
        }
      }
      for (bool kv8_mode : {false, true}) {
        if (kv8_mode && (g.hd % 32u) != 0u) continue;
        auto slot = MockQwen4Slot::make(g, p.envelope.n_pos + 32u, kv8_mode, 0x00u);
        HydratedQwen4Info info;
        std::string err;
        const bool ok = hydrate_qwen4_slot(g, slot.view(), blob.data(), blob.size(), 0u, 4u, &info, &err);
        assert(ok);
        assert(info.n_pos == p.envelope.n_pos);
      }
      mk_mhsp_page_free(&p);
    }
    pos_count++;
  }
  assert(pos_count >= 11u);

  for (const auto& entry : fs::directory_iterator(conf_dir / "negative")) {
    if (!entry.is_regular_file()) continue;
    const auto ext = entry.path().extension().string();
    if (ext != ".mkkv" && ext != ".mhsp" && ext != ".chsp" && ext != ".bin") continue;
    auto blob = read_all(entry.path());
    auto slot = MockQwen4Slot::make(dummy_fx.geom, 64u, false, 0xA5u);
    std::string err;
    assert(!hydrate_qwen4_slot(dummy_fx.geom, slot.view(), blob.data(), blob.size(), 0u, 2u, nullptr, &err));
    assert(!err.empty());
    assert(slot.all_bytes_equal(0xA5u));
    neg_count++;
  }
  assert(neg_count >= 24u);
  std::printf("dankattn mongrelkv conformance: %zu positive + %zu negative PASS\n",
              pos_count, neg_count);
}

#endif  // DANKATTN_HAS_MONGRELKV

}  // namespace

int main() {
  test_opus_proto_mongrel_kv();

#if DANKATTN_HAS_MONGRELKV
  assert(compiled_in());
  // Non-wrap (n_pos=12 < 64) AND circular ring-wrap (n_pos=72 > 64),
  // across ALL 3 recurrent quants (FP32, INT8_G32, BF16), BOTH KV types (F16, Q8_0),
  // and BOTH DankAttn Metal 4 slot modes (BF16 kv8=false AND Q8_0 kv8=true)!
  for (uint32_t n_pos : {12u, 72u}) {
    for (uint8_t kv_type : {uint8_t(MK_HYBRID_KV_F16), uint8_t(MK_HYBRID_KV_Q8_0)}) {
      for (mk_hybrid_recurrent_quant_t rq :
           {MK_RECURRENT_FP32, MK_RECURRENT_INT8_G32, MK_RECURRENT_BF16}) {
        verify_qwen4_hydration(n_pos, kv_type, rq, false);
        verify_qwen4_hydration(n_pos, kv_type, rq, true);
      }
    }
  }
  test_atomic_two_phase_failure_zero_mutation();
  test_official_conformance_and_posix_confinement();

  // Verify vperm_inv(vperm(d)) == d AND full extract_qwen4_slot -> hydrate_qwen4_slot round-trip
  // across BF16/kv8 slot modes and FP32/Int8Group32/BF16 MHSP v1/v2 wire formats!
  for (uint32_t d = 0; d < 256u; ++d) {
    assert(vperm_inv(vperm(d)) == d);
    assert(vperm(vperm_inv(d)) == d);
  }
  for (bool kv8_mode : {false, true}) {
    for (uint8_t wire_kv : {uint8_t(MK_HYBRID_KV_F16), uint8_t(MK_HYBRID_KV_Q8_0)}) {
      for (uint8_t rq : {uint8_t(0u), uint8_t(1u), uint8_t(2u)}) {
        const auto fx = build_mhsp_fixture(12u, wire_kv, MK_RECURRENT_FP32);
        auto slot1 = MockQwen4Slot::make(fx.geom, 64u, kv8_mode, 0x00u);
        HydratedQwen4Info info1;
        std::string err;
        assert(hydrate_qwen4_slot(fx.geom, slot1.view(), fx.wire.data(), fx.wire.size(), 0u, 2u, &info1, &err));

        ExtractQwen4Options ex_opts;
        ex_opts.kv_type = wire_kv;
        ex_opts.rec_quant = rq;
        std::vector<uint8_t> extracted;
        assert(extract_qwen4_slot(fx.geom, slot1.view(), info1.n_pos, info1.tok_hist.data(),
                                  info1.tok_hist.size(), ex_opts, extracted, &err));
        assert(!extracted.empty());

        auto slot2 = MockQwen4Slot::make(fx.geom, 64u, kv8_mode, 0xA5u);
        HydratedQwen4Info info2;
        assert(hydrate_qwen4_slot(fx.geom, slot2.view(), extracted.data(), extracted.size(), 0u, 2u, &info2, &err));
        assert(info2.n_pos == info1.n_pos);
        assert(info2.tok_hist == info1.tok_hist);
        assert(info2.populated_qsa == info1.populated_qsa);
        assert(info2.populated_gdn == info1.populated_gdn);
        for (uint32_t l = 0; l < fx.geom.nL; ++l) {
          if (!fx.geom.is_attn[l]) {
            const float* s1 = reinterpret_cast<const float*>(slot1.S_buf[l].data());
            const float* s2 = reinterpret_cast<const float*>(slot2.S_buf[l].data());
            const size_t n_s = slot1.S_buf[l].size() / sizeof(float);
            const float tol = rq == 0u ? 0.0f : (rq == 2u ? 2e-2f : 3e-2f);
            for (size_t i = 0; i < n_s; ++i) assert(std::fabs(s1[i] - s2[i]) <= tol);
            assert(slot1.convh_buf[l] == slot2.convh_buf[l]);
          } else {
            const size_t rawk_active = size_t(info1.n_pos) * fx.geom.ihd * sizeof(uint16_t);
            assert(std::memcmp(slot1.rawk_buf[l].data(), slot2.rawk_buf[l].data(), rawk_active) == 0);
            const size_t bk_active = size_t(info1.n_pos / fx.geom.ratio) * fx.geom.ihd * sizeof(float);
            assert(std::memcmp(slot1.bk_buf[l].data(), slot2.bk_buf[l].data(), bk_active) == 0);
            if (!kv8_mode && wire_kv == uint8_t(MK_HYBRID_KV_F16)) {
              const size_t kv_active = size_t(info1.n_pos) * fx.geom.nkv * fx.geom.hd * sizeof(uint16_t);
              assert(std::memcmp(slot1.Kc_buf[l].data(), slot2.Kc_buf[l].data(), kv_active) == 0);
              assert(std::memcmp(slot1.Vc_buf[l].data(), slot2.Vc_buf[l].data(), kv_active) == 0);
            }
          }
          if (fx.geom.is_ple[l]) assert(slot1.plehist_buf[l] == slot2.plehist_buf[l]);
        }
        assert(slot1.h_last_row_buf == slot2.h_last_row_buf);
      }
    }
  }
  std::printf("test_mongrelkv (DANKATTN_HAS_MONGRELKV=1): ALL PASS\n");
#else
  assert(!compiled_in());
  const uint8_t dummy[16] = {'M', 'H', 'S', 'P'};
  uint32_t pn = 0;
  std::string err;
  assert(!peek_mhsp_n_pos(dummy, sizeof(dummy), &pn, &err));
  assert(err.find("not compiled") != std::string::npos);
  Qwen4Geometry g;
  Qwen4SlotView v;
  assert(!hydrate_qwen4_slot(g, v, dummy, sizeof(dummy), 0u, 1u, nullptr, &err));
  assert(err.find("not compiled") != std::string::npos);
  std::printf("test_mongrelkv (DANKATTN_HAS_MONGRELKV=0 stub): ALL PASS\n");
#endif
  return 0;
}
