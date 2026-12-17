#include "vision.h"
#include "dsa_args.h"
#include "../core/pack.h"
#include <cstring>

namespace nemochonk {
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using dankattn::Raw;

struct NcVision {
  struct Block {
    Raw attn_norm, wq, wk, wv, wo, ffn_norm, w1, w3, w2;
  };
  mtl::Ctx* ctx;
  size_t mapped = 0;
  Raw patch_conv, ln_pre, pre_proj_norm, merging_layer, w_in, w_out;
  Block blocks[30];
  Pipeline patch, linear, rms, rope, attn, add, swiglu, merge, gelu;
};

std::shared_ptr<NcVision> nc_vision_load(mtl::Ctx& ctx, const std::string& dir) {
  struct stat st{};
  if (stat((dir + "/manifest.json").c_str(), &st)) return {};
  NSDictionary* man = dankattn::jload(dir + "/manifest.json");
  if (![man[@"engine"] isEqual:@"nemochonk"] || [man[@"format_version"] intValue] != 1)
    mtl::die("Pixtral: incompatible pack");
  NSString* file = man[@"overlays"][@"vision"];
  if (!file || [file isEqual:[NSNull null]]) return {};
  if (![file isEqual:@"pack-vision-00.bin"]) mtl::die("Pixtral: invalid overlay filename");
  std::string name = file.UTF8String;
  mtl::check_pack_filename(name);
  NSArray* files = man[@"files"];
  NSUInteger index = [files indexOfObject:file];
  if (!files || index == NSNotFound) mtl::die("Pixtral: missing overlay file entry");
  auto v = std::make_shared<NcVision>();
  v->ctx = &ctx;
  std::vector<Buffer> mapped{dankattn::mmap_file(ctx.dev, dir + "/" + name, v->mapped, MAP_SHARED)};
  std::map<std::string, NSDictionary*> desc;
  for (NSDictionary* d in man[@"tensors"]) {
    if (![d[@"name"] hasPrefix:@"vit."]) continue;
    if (!d[@"file"] || [d[@"file"] unsignedLongLongValue] != index ||
        !desc.emplace([d[@"name"] UTF8String], d).second)
      mtl::die("Pixtral: duplicate or misplaced tensor");
  }
  auto raw = [&](const std::string& key, std::initializer_list<uint32_t> dims) -> Raw {
    auto it = desc.find(key);
    if (it == desc.end()) mtl::die(("Pixtral: missing tensor " + key).c_str());
    NSDictionary* d = it->second;
    NSArray* shape = d[@"shape"];
    if ([d[@"bits"] intValue] != 16 || ![d[@"dtype"] isEqual:@"bf16"] || shape.count != dims.size())
      mtl::die(("Pixtral: invalid tensor " + key).c_str());
    size_t bytes = 2, i = 0;
    for (auto dim : dims) {
      if ([shape[i++] unsignedLongLongValue] != dim) mtl::die(("Pixtral: wrong shape " + key).c_str());
      bytes *= dim;
    }
    size_t off = [d[@"off"] unsignedLongLongValue];
    if (!off || off % 16 || [d[@"bytes"] unsignedLongLongValue] != bytes ||
        off > v->mapped || bytes > v->mapped - off)
      mtl::die(("Pixtral: invalid range " + key).c_str());
    return {mtl::checked_file(mapped, 0, off, bytes, key), off, bytes};
  };
  v->patch_conv = raw("vit.patch_conv", {2048,3,14,14});
  v->ln_pre = raw("vit.ln_pre", {2048});
  for (unsigned i = 0; i < 30; ++i) {
    std::string p = std::string("vit.l") + (i < 10 ? "0" : "") + std::to_string(i) + ".";
    v->blocks[i] = {raw(p+"attn_norm",{2048}), raw(p+"wq",{2048,2048}), raw(p+"wk",{2048,2048}),
                    raw(p+"wv",{2048,2048}), raw(p+"wo",{2048,2048}), raw(p+"ffn_norm",{2048}),
                    raw(p+"w1",{6144,2048}), raw(p+"w3",{6144,2048}), raw(p+"w2",{2048,6144})};
  }
  v->pre_proj_norm = raw("vit.pre_proj_norm", {2048});
  v->merging_layer = raw("vit.merging_layer", {2048,8192});
  v->w_in = raw("vit.w_in", {3072,2048});
  v->w_out = raw("vit.w_out", {3072,3072});

  // Ctx::pipe pins Metal 4, MTLMathModeSafe and precise FP functions.
  auto src = mtl::slurp(mtl::tree_root() + "/engine/kernels/nemochonk_vit.metal");
  v->patch = ctx.pipe(src, "nc_vit_patch");
  v->linear = ctx.pipe(src, "nc_vit_linear");
  v->rms = ctx.pipe(src, "nc_vit_rms");
  v->rope = ctx.pipe(src, "nc_vit_rope");
  v->attn = ctx.pipe(src, "nc_vit_attn");
  v->add = ctx.pipe(src, "nc_vit_add");
  v->swiglu = ctx.pipe(src, "nc_vit_swiglu");
  v->merge = ctx.pipe(src, "nc_vit_merge");
  v->gelu = ctx.pipe(src, "nc_vit_gelu");
  return v;
}

std::vector<float> nc_vision_encode_images(const NcVision& v, const std::vector<NcImage>& images,
                                           std::string* error) {
  if (error) error->clear();
  auto fail = [&](const std::string& msg) -> std::vector<float> {
    if (!error) mtl::die(msg.c_str());
    *error = msg;
    return {};
  };
  std::vector<float> result;
  // Independent dispatches implement a block-diagonal mask even for unequal grids.
  for (const auto& image : images) {
    if (!image.pixels || !image.height || !image.width || image.height > 1540 || image.width > 1540 ||
        image.height % 28 || image.width % 28)
      return fail("Pixtral: expected RGB CHW, sides divisible by 28 and at most 1540");
    @autoreleasepool {
      mtl::Ctx& ctx = *v.ctx;
      NcVitArgs grid{image.height / 14, image.width / 14};
      const uint32_t M = grid.rows * grid.cols, R = M / 4;
      const size_t bytes = size_t(M) * 2048 * sizeof(float), pix = size_t(M) * 588 * sizeof(float);
      mtl::check_wired_limit(v.mapped + 9 * bytes + pix, ctx.dev);
      // Direct tracked buffers, serial compute encoder. Reuse gate/up for Q/K.
      const auto opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked;
      auto tmp = [&](size_t n) -> Buffer { return [ctx.dev newBufferWithLength:n options:opts]; };
      Buffer pixels = [ctx.dev newBufferWithBytes:image.pixels length:pix options:opts];
      Buffer x = tmp(bytes), a = tmp(bytes), b = tmp(bytes), gate = tmp(3 * bytes), up = tmp(3 * bytes);
      if (!pixels || !x || !a || !b || !gate || !up) return fail("Pixtral: GPU allocation failed");
      id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      if (!e) return fail("Pixtral: cannot create encoder");
      auto bind = [&](Pipeline pipe, std::initializer_list<Buffer> buffers) {
        [e setComputePipelineState:pipe];
        NSUInteger i = 0;
        for (Buffer buf : buffers) [e setBuffer:buf offset:0 atIndex:i++];
      };
      auto threads = [&](uint32_t count, uint32_t rows = 1) {
        [e dispatchThreads:MTLSizeMake(count,rows,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
      };
      auto spatial = [&](Pipeline pipe, Buffer src, Buffer dst, uint32_t width) {
        bind(pipe, {src,dst});
        [e setBytes:&grid length:sizeof(grid) atIndex:2];
        threads(width, M);
      };
      auto linear = [&](Buffer src, const Raw& wt, Buffer dst, uint32_t rows, uint32_t N, uint32_t K) {
        NcLinearArgs args{rows,N,K};
        bind(v.linear, {src});
        [e setBuffer:wt.b offset:wt.off atIndex:1];
        [e setBuffer:dst offset:0 atIndex:2];
        [e setBytes:&args length:sizeof(args) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(N / 32,(rows + 15) / 16,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
      };
      auto rms = [&](Buffer src, const Raw& wt, Buffer dst) {
        bind(v.rms, {src});
        [e setBuffer:wt.b offset:wt.off atIndex:1];
        [e setBuffer:dst offset:0 atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(M,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
      };
      spatial(v.patch, pixels, a, 588);
      linear(a, v.patch_conv, b, M, 2048, 588);
      rms(b, v.ln_pre, x);
      for (const auto& block : v.blocks) {
        rms(x, block.attn_norm, a);
        linear(a, block.wq, gate, M, 2048, 2048);
        linear(a, block.wk, up, M, 2048, 2048);
        linear(a, block.wv, b, M, 2048, 2048);
        spatial(v.rope, gate, up, 1024);
        bind(v.attn, {gate,up,b,a});
        [e setBytes:&M length:sizeof(M) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((M + 15) / 16,16,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        linear(a, block.wo, b, M, 2048, 2048);
        bind(v.add, {x,b});
        threads(M * 2048);
        rms(x, block.ffn_norm, a);
        linear(a, block.w1, gate, M, 6144, 2048);
        linear(a, block.w3, up, M, 6144, 2048);
        bind(v.swiglu, {gate,up});
        threads(M * 6144);
        linear(gate, block.w2, b, M, 2048, 6144);
        bind(v.add, {x,b});
        threads(M * 2048);
      }
      rms(x, v.pre_proj_norm, a);
      spatial(v.merge, a, b, 2048);
      linear(b, v.merging_layer, a, R, 2048, 8192);
      linear(a, v.w_in, b, R, 3072, 2048);
      bind(v.gelu, {b});
      threads(R * 3072);
      linear(b, v.w_out, a, R, 3072, 3072);
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) return fail(std::string("Pixtral: ") + cb.error.localizedDescription.UTF8String);
      const float* out = static_cast<const float*>(a.contents);
      result.insert(result.end(), out, out + R * 3072);
    }
  }
  return result;
}

static bool matches(const uint32_t* ids, size_t M, const std::vector<float>& images) {
  if ((!ids && M) || images.size() % 3072) return false;
  size_t count = 0;
  for (size_t i = 0; i < M; ++i) count += ids[i] == 10;
  return count == images.size() / 3072;
}

bool nc_vision_splice_embeddings(const uint32_t* ids, size_t M, const std::vector<float>& images,
                                 float* embeddings) {
  if ((!embeddings && M) || !matches(ids, M, images)) return false;
  for (size_t i = 0, j = 0; i < M; ++i)
    if (ids[i] == 10) std::memcpy(embeddings + i * 3072, images.data() + j++ * 3072, 3072 * sizeof(float));
  return true;
}

bool nc_vision_splice_embeddings(const uint32_t* ids, size_t M, const std::vector<float>& images,
                                 uint16_t* streams) {
  if ((!streams && M) || !matches(ids, M, images)) return false;
  size_t j = 0;
  for (size_t i = 0; i < M; ++i) if (ids[i] == 10) {
    uint16_t* row = streams + i * 3 * 3072;
    for (size_t d = 0; d < 3072; ++d) {
      uint32_t bits;
      std::memcpy(&bits, images.data() + j++, sizeof(bits));
      row[d] = uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    }
    for (int s = 1; s < 3; ++s) std::memcpy(row + s * 3072, row, 3072 * sizeof(uint16_t));
  }
  return true;
}
} // namespace nemochonk
