#include "qvision.h"
#include "core/runtime.h"
#include "mm_args.h"
#include <cmath>
#include <sys/mman.h>
#include <sys/stat.h>

namespace qwen {

using dankattn::Lin;
using dankattn::Raw;

bool QVision::load(mtl::Ctx& ctx, const std::string& dir, bool m4_fragments) {
  struct stat st;
  if (stat((dir + "/manifest.json").c_str(), &st) != 0) return false;
  C = &ctx;
  NSDictionary* man = dankattn::jload(dir + "/manifest.json");
  NSDictionary* vc = man[@"vision"];
  if (!vc) mtl::die("vision sub-pack: manifest has no 'vision'");
  nL = [vc[@"layers"] unsignedIntValue];
  H = [vc[@"hidden_size"] unsignedIntValue];
  I = [vc[@"intermediate_size"] unsignedIntValue];
  Ipad = [vc[@"intermediate_padded"] unsignedIntValue];
  nh = [vc[@"num_heads"] unsignedIntValue];
  hd = [vc[@"head_dim"] unsignedIntValue];
  ps = [vc[@"patch_size"] unsignedIntValue];
  tps = [vc[@"temporal_patch_size"] unsignedIntValue];
  merge = [vc[@"spatial_merge_size"] unsignedIntValue];
  side = [vc[@"pos_side"] unsignedIntValue];
  out_H = [vc[@"out_hidden_size"] unsignedIntValue];
  eps = [vc[@"eps"] floatValue];
  theta = [vc[@"rope_theta"] floatValue];
  image_token_id = [vc[@"image_token_id"] unsignedIntValue];
  video_token_id = [vc[@"video_token_id"] unsignedIntValue];
  vision_start_id = [vc[@"vision_start_token_id"] unsignedIntValue];
  vision_end_id = [vc[@"vision_end_token_id"] unsignedIntValue];
  NSArray* ms = vc[@"mrope_section"];
  for (int i = 0; i < 3 && i < (int)ms.count; i++) mrope_section[i] = [ms[i] unsignedIntValue];
  mrope_interleaved = [vc[@"mrope_interleaved"] boolValue];
  if (hd != 72 || merge != 2) mtl::die("vision sub-pack: kernels assume head_dim 72 and spatial_merge_size 2");

  for (NSString* f in man[@"files"]) {
    std::string fn = [f UTF8String];
    mtl::check_pack_filename(fn);
    files.push_back(dankattn::mmap_file(C->dev, dir + "/" + fn, mapped_bytes, MAP_SHARED));
  }
  NSDictionary* T = man[@"tensors"];
  auto lin = [&](const std::string& name) {
    NSDictionary* t = T[@(name.c_str())];
    if (!t) mtl::die(("vision: missing tensor " + name).c_str());
    Lin l;
    l.woff = [t[@"off"] unsignedLongLongValue];
    l.w = mtl::checked_file(files, [t[@"file"] unsignedIntValue], l.woff, 0, name);
    l.soff = [t[@"soff"] unsignedLongLongValue];
    l.s = mtl::checked_file(files, [t[@"sfile"] unsignedIntValue], l.soff, 0, name + ".scales");
    l.N = [t[@"N"] unsignedIntValue];
    l.K = [t[@"K"] unsignedIntValue];
    l.bits = [t[@"bits"] unsignedIntValue];
    l.gs = [t[@"gs"] unsignedIntValue];
    if (l.bits != 8 || (l.gs != 64 && l.gs != 128) || (l.N / 32) % 2) mtl::die(("vision: unsupported shape/format " + name).c_str());
    return l;
  };
  auto raw = [&](const std::string& name) {
    NSDictionary* t = T[@(name.c_str())];
    if (!t) mtl::die(("vision: missing tensor " + name).c_str());
    Raw r;
    r.off = [t[@"off"] unsignedLongLongValue];
    r.bytes = [t[@"bytes"] unsignedLongLongValue];
    r.b = mtl::checked_file(files, [t[@"file"] unsignedIntValue], r.off, r.bytes, name);
    return r;
  };
  patch_w = lin("V.patch.w");
  patch_b = raw("V.patch.b");
  pos_embed = raw("V.pos_embed");
  if (patch_w.K != patch_dim()) mtl::die("vision: patch embed K != 3 * tps * ps * ps");
  B.resize(nL);
  for (uint32_t i = 0; i < nL; i++) {
    const std::string d = "V" + std::to_string(i);
    Block& b = B[i];
    b.ln1_w = raw(d + ".ln1.w"); b.ln1_b = raw(d + ".ln1.b");
    b.ln2_w = raw(d + ".ln2.w"); b.ln2_b = raw(d + ".ln2.b");
    b.qkv = lin(d + ".attn.qkv"); b.qkv_b = raw(d + ".attn.qkv.b");
    b.o = lin(d + ".attn.o"); b.o_b = raw(d + ".attn.o.b");
    b.fc1 = lin(d + ".mlp.fc1"); b.fc1_b = raw(d + ".mlp.fc1.b");
    b.fc2 = lin(d + ".mlp.fc2"); b.fc2_b = raw(d + ".mlp.fc2.b");
  }
  merge_ln_w = raw("V.merge.ln.w");
  merge_ln_b = raw("V.merge.ln.b");
  merge_fc1 = lin("V.merge.fc1"); merge_fc1_b = raw("V.merge.fc1.b");
  merge_fc2 = lin("V.merge.fc2"); merge_fc2_b = raw("V.merge.fc2.b");

  const std::string kdir = mtl::tree_root() + "/engine/kernels/";
  const std::string frag_define = m4_fragments ? "#define DANKATTN_M4_FRAGMENTS 1\n" : "";
  const std::string mm = frag_define + mtl::slurp(kdir + "mm2.metal");
  const std::string vk = frag_define + mtl::slurp(kdir + "qwen_vit.metal");
  for (int gi = 0; gi < 2; gi++)
    k_mmp[gi] = C->pipe(mm, "mmp", {{"XMASK", "1"}, {"WBITS", "8"}, {"GS", gi ? "64" : "128"}, {"EPI", "0"},
                                    {"MMP_CH", "8"}, {"MMP_NF", "2"}, {"MMP_FAST", "1"}});
  k_to_frag = C->pipe(vk, "vit_to_frag");
  k_to_frag_still = C->pipe(vk, "qvit_to_frag_still");
  k_patch_pos = C->pipe(vk, "qvit_patch_pos");
  k_ln_frag = C->pipe(vk, "vit_layernorm_frag");
  k_rope = C->pipe(vk, "qvit_qkv_rope");
  k_attn = C->pipe(vk, "vit_attn_fwd");
  k_attn_mma = C->pipe(vk, "qvit_attn_mma");
  k_res = C->pipe(vk, "vit_bias_res");
  k_gelu_tanh = C->pipe(vk, "qvit_bias_gelu_tanh_frag");
  k_gelu_erf = C->pipe(vk, "vit_bias_gelu_frag");
  k_merge_ln = C->pipe(vk, "qvit_merge_ln_frag");
  k_bias_out = C->pipe(vk, "qvit_bias_out");
  dummy = C->buf(4096);
  zero_bias = C->buf(size_t(3) * H * 4);
  memset(zero_bias.contents, 0, size_t(3) * H * 4);
  ok = true;
  return true;
}

std::vector<float> QVision::encode(const uint16_t* pixels, uint32_t T, uint32_t h, uint32_t w, double* gpu_ms,
                                   bool still_frame, std::string* err) {
  auto fail = [&](const std::string& msg) -> std::vector<float> {
    if (err) { *err = msg; return {}; }
    mtl::die(msg.c_str());
  };
  if (!ok) return fail("encode_vision: no vision sub-pack loaded");
  if (T == 0 || h == 0 || w == 0 || h % merge || w % merge)
    return fail("encode_vision: grid h, w must be positive multiples of 2");
  const uint32_t N = h * w, M = T * N, Mp = (M + 15u) / 16u * 16u;
  const uint32_t Mm = M / 4u, Mmp = (Mm + 15u) / 16u * 16u;
  const uint32_t Kp = patch_dim(), K4 = 4u * H;
  if (still_frame && Kp != 768u * tps) return fail("encode_vision: patch_dim != 768 * temporal_patch_size");
  const size_t slack = 128;  // mmp row blocks of 128: rows past M are never stored, but stay inside the buffer
  mtl::last_use() = mtl::now_s();
  @autoreleasepool {
    auto tmp = [&](size_t bytes) -> id<MTLBuffer> {
      return [C->dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
    };
    const size_t pix_bytes = size_t(M) * (still_frame ? 768u : Kp) * 2u;
    id<MTLBuffer> pix = [C->dev newBufferWithBytes:pixels length:pix_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> x = tmp((size_t(Mp) + slack) * H * 4);
    const size_t fe = std::max({size_t(Mp) * Kp, size_t(Mp) * Ipad, size_t(Mp) * H, size_t(Mmp) * K4}) + slack * K4;
    const size_t ye = std::max({size_t(Mp) * 3u * H, size_t(Mp) * Ipad, size_t(Mmp) * K4}) + slack * K4;
    id<MTLBuffer> frag = tmp(fe * 2), y = tmp(ye * 4), out = tmp(size_t(Mm) * out_H * 4);
    // tensor-op attention (default) reads bf16 per-head Q/K/V written by the rope pass; DANKATTN_VIT_ATTN=scalar
    // keeps hy4's one-query-per-simdgroup kernel (f32 operands)
    static const bool mma = !(getenv("DANKATTN_VIT_ATTN") && std::string(getenv("DANKATTN_VIT_ATTN")) == "scalar");
    id<MTLBuffer> pk = mma ? tmp(size_t(3) * nh * M * 96 * 2) : dummy;
    if (!pix || !x || !frag || !y || !out || !pk)
      return fail("encode_vision: GPU memory allocation failed (image too large for remaining wired memory)");

    dankattn::Rec rc;
    rc.conc = false;
    static const bool prof = getenv("DANKATTN_VIT_PROF") != nullptr;  // per-op GPU ms to stderr
    rc.prof = prof;
    rc.cb = [C->q commandBuffer];
    auto op = [&](const char* name, id<MTLComputePipelineState> p) {
      id<MTLComputeCommandEncoder> e = rc.op(name);
      [e setComputePipelineState:p];
      return e;
    };
    auto mmp = [&](const char* tag, const Lin& l, id<MTLBuffer> X, id<MTLBuffer> Y, uint32_t rows) {
      id<MTLComputeCommandEncoder> e = op(tag, k_mmp[l.gs == 64]);
      MmArgs a{};
      a.N = l.N; a.K = l.K; a.M = rows; a.ksplit = 1; a.sgs = 1; a.xdiv = 1.0f;
      [e setBuffer:l.w offset:l.woff atIndex:0];
      [e setBuffer:l.s offset:l.soff atIndex:1];
      [e setBuffer:X offset:0 atIndex:2];
      [e setBuffer:dummy offset:0 atIndex:3];
      [e setBuffer:Y offset:0 atIndex:4];
      [e setBytes:&a length:sizeof a atIndex:5];
      for (int i : {6, 7, 8, 9, 10, 11}) [e setBuffer:dummy offset:0 atIndex:i];
      [e dispatchThreadgroups:MTLSizeMake(l.N / 64, (rows + 127) / 128, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    };
    auto setr = [](id<MTLComputeCommandEncoder> e, const Raw& r, int i) { [e setBuffer:r.b offset:r.off atIndex:i]; };
    auto ln = [&](const char* tag, const Raw& wt, const Raw& bs) {
      struct { uint32_t M, Mp, H; float eps; } a{M, Mp, H, eps};
      id<MTLComputeCommandEncoder> e = op(tag, k_ln_frag);
      [e setBuffer:x offset:0 atIndex:0];
      setr(e, wt, 1); setr(e, bs, 2);
      [e setBuffer:frag offset:0 atIndex:3];
      [e setBytes:&a length:sizeof a atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(Mp, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    };
    auto res = [&](const char* tag, const Raw& bs) {
      struct { uint32_t M, H; } a{M, H};
      id<MTLComputeCommandEncoder> e = op(tag, k_res);
      [e setBuffer:x offset:0 atIndex:0];
      [e setBuffer:y offset:0 atIndex:1];
      setr(e, bs, 2);
      [e setBytes:&a length:sizeof a atIndex:3];
      [e dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    };

    if (still_frame) {  // patch embed + position (duplicate temporal slices directly on GPU)
      struct { uint32_t M, Mp, tps; } a{M, Mp, tps};
      id<MTLComputeCommandEncoder> e = op("vit.to_frag", k_to_frag_still);
      [e setBuffer:pix offset:0 atIndex:0];
      [e setBuffer:frag offset:0 atIndex:1];
      [e setBytes:&a length:sizeof a atIndex:2];
      [e dispatchThreads:MTLSizeMake(Kp, Mp, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    } else {
      struct { uint32_t M, Mp, K; } a{M, Mp, Kp};
      id<MTLComputeCommandEncoder> e = op("vit.to_frag", k_to_frag);
      [e setBuffer:pix offset:0 atIndex:0];
      [e setBuffer:frag offset:0 atIndex:1];
      [e setBytes:&a length:sizeof a atIndex:2];
      [e dispatchThreads:MTLSizeMake(Kp, Mp, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    }
    mmp("vit.patch", patch_w, frag, x, M);
    {
      struct { uint32_t T, h, w, H, side; } a{T, h, w, H, side};
      id<MTLComputeCommandEncoder> e = op("vit.patch_pos", k_patch_pos);
      [e setBuffer:x offset:0 atIndex:0];
      setr(e, patch_b, 1); setr(e, pos_embed, 2);
      [e setBytes:&a length:sizeof a atIndex:3];
      [e dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    }
    const uint32_t attn_gx = ((N + 15u) / 16u) * 4u;
    for (uint32_t i = 0; i < nL; i++) {
      const Block& b = B[i];
      ln("vit.ln1", b.ln1_w, b.ln1_b);
      mmp("vit.qkv", b.qkv, frag, y, M);
      {
        struct { uint32_t M, h, w, H, nh, hd; float theta; uint32_t pack; } a{M, h, w, H, nh, hd, theta, mma ? 1u : 0u};
        id<MTLComputeCommandEncoder> e = op("vit.rope", k_rope);
        [e setBuffer:y offset:0 atIndex:0];
        setr(e, b.qkv_b, 1);
        [e setBytes:&a length:sizeof a atIndex:2];
        [e setBuffer:pk offset:0 atIndex:3];
        [e dispatchThreads:MTLSizeMake(2u * nh * (hd / 2u) + H, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
      }
      if (mma) {
        struct { uint32_t T, N, M, H, nh, hd; float scale; } a{T, N, M, H, nh, hd, 1.0f / std::sqrt(float(hd))};
        id<MTLComputeCommandEncoder> e = op("vit.attn", k_attn_mma);
        [e setBuffer:pk offset:0 atIndex:0];
        [e setBuffer:frag offset:0 atIndex:1];
        [e setBytes:&a length:sizeof a atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, nh, T) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else {
        struct { uint32_t T, N, Mp, H, nh, hd; float scale; } a{T, N, Mp, H, nh, hd, 1.0f / std::sqrt(float(hd))};
        id<MTLComputeCommandEncoder> e = op("vit.attn", k_attn);
        [e setBuffer:y offset:0 atIndex:0];
        [e setBuffer:zero_bias offset:0 atIndex:1];
        [e setBuffer:frag offset:0 atIndex:2];
        [e setBytes:&a length:sizeof a atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(attn_gx, nh, T) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      mmp("vit.o", b.o, frag, y, M);
      res("vit.o_res", b.o_b);
      ln("vit.ln2", b.ln2_w, b.ln2_b);
      mmp("vit.fc1", b.fc1, frag, y, M);
      {
        struct { uint32_t M, Mp, Nreal, Npad; } a{M, Mp, I, Ipad};
        id<MTLComputeCommandEncoder> e = op("vit.gelu", k_gelu_tanh);
        [e setBuffer:y offset:0 atIndex:0];
        setr(e, b.fc1_b, 1);
        [e setBuffer:frag offset:0 atIndex:2];
        [e setBytes:&a length:sizeof a atIndex:3];
        [e dispatchThreads:MTLSizeMake(Ipad, Mp, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
      }
      mmp("vit.fc2", b.fc2, frag, y, M);
      res("vit.fc2_res", b.fc2_b);
    }
    {  // merger
      struct { uint32_t M, Mp_merge, H; float eps; } a{M, Mmp, H, eps};
      id<MTLComputeCommandEncoder> e = op("vit.merge_ln", k_merge_ln);
      [e setBuffer:x offset:0 atIndex:0];
      setr(e, merge_ln_w, 1); setr(e, merge_ln_b, 2);
      [e setBuffer:frag offset:0 atIndex:3];
      [e setBytes:&a length:sizeof a atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(M + (Mmp - Mm), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    mmp("vit.merge_fc1", merge_fc1, frag, y, Mm);
    {
      struct { uint32_t M, Mp, Nreal, Npad; } a{Mm, Mmp, K4, K4};
      id<MTLComputeCommandEncoder> e = op("vit.merge_gelu", k_gelu_erf);
      [e setBuffer:y offset:0 atIndex:0];
      setr(e, merge_fc1_b, 1);
      [e setBuffer:frag offset:0 atIndex:2];
      [e setBytes:&a length:sizeof a atIndex:3];
      [e dispatchThreads:MTLSizeMake(K4, Mmp, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    }
    mmp("vit.merge_fc2", merge_fc2, frag, y, Mm);
    {
      struct { uint32_t M, N; } a{Mm, out_H};
      id<MTLComputeCommandEncoder> e = op("vit.out", k_bias_out);
      [e setBuffer:y offset:0 atIndex:0];
      setr(e, merge_fc2_b, 1);
      [e setBuffer:out offset:0 atIndex:2];
      [e setBytes:&a length:sizeof a atIndex:3];
      [e dispatchThreads:MTLSizeMake(out_H, Mm, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    }
    if (rc.e) [rc.e endEncoding];
    [rc.cb commit];
    [rc.cb waitUntilCompleted];
    if (rc.cb.error) {
      std::string msg = "encode_vision: command buffer failed: " + std::string(rc.cb.error.localizedDescription.UTF8String);
      return fail(msg);
    }
    if (gpu_ms) *gpu_ms = (rc.cb.GPUEndTime - rc.cb.GPUStartTime) * 1e3;
    if (prof) {
      std::map<std::string, double> ops;
      rc.resolve(ops);
      double tot = 0;
      for (auto& [k, v] : ops) tot += v;
      for (auto& [k, v] : ops) fprintf(stderr, "  %-16s %8.2f ms  %5.1f%%\n", k.c_str(), v, 100.0 * v / tot);
    }
    std::vector<float> r(size_t(Mm) * out_H);
    memcpy(r.data(), out.contents, r.size() * 4);
    return r;
  }
}

}  // namespace qwen
