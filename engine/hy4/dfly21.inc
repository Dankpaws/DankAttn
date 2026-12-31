// Included inside namespace hy4. Build an in-memory view of the RC1 pack and
// its separate DFly2.1 weights. A sidecar never rewrites the target manifest,
// changes a target tensor index, or changes the target KV fingerprint.
static NSDictionary* attach_dfly21(NSDictionary* target, const std::string& root) {
  NSDictionary* s = jload(root + "/manifest.json");
  NSDictionary* c = s[@"dfly_config"];
  NSArray* tl = @[@25, @29, @33, @37, @41];
  NSDictionary* tc = target[@"config"];
  if (target[@"dfly"] || ![s[@"format"] isEqual:@"dankattn-hy41-dfly21-sidecar-v1"] ||
      ![s[@"source"][@"repo"] isEqual:@"tencent/Hy4.1-flash"] ||
      ![s[@"source"][@"repo"] isEqual:target[@"source"][@"repo"]] ||
      ![s[@"source"][@"revision"] isEqual:target[@"source"][@"revision"]] ||
      ![s[@"files"] isEqual:@[@"pack-00.bin"]] ||
      ![s[@"shared_target_tensors"] isEqual:@{@"lm_head":@"lm_head", @"embed_tokens":@"embed"}] ||
      ![tc[@"num_hidden_layers"] isEqual:@42] || ![tc[@"hidden_size"] isEqual:@3072] ||
      ![tc[@"vocab_size"] isEqual:@120832] || [tc[@"rms_norm_eps"] floatValue] != 1e-5f ||
      ![c[@"dfly_num_hidden_layers"] isEqual:@5] || ![c[@"dfly_target_kv_layers"] isEqual:tl] ||
      ![c[@"dfly_target_index_layer"] isEqual:tl] || ![c[@"dfly_target_index_topk"] isEqual:@2048] ||
      ![c[@"dfly_sample_from_anchor"] boolValue] || ![c[@"dfly_attn_causal"] boolValue] ||
      [c[@"dfly_has_own_lm_head"] boolValue] || ![c[@"dfly_enable_logit_correction"] boolValue] ||
      ![c[@"dfly_attn_post_proj_norm"] boolValue] || ![c[@"dfly_mtp_fusion"] isEqual:@"fuse012"] ||
      ![c[@"dfly_mlp_type"] isEqual:@"dense"] || ![c[@"dfly_intermediate_size"] isEqual:@9216] ||
      ![c[@"dfly_logit_correction_rank"] isEqual:@128] || ![c[@"dfly_logit_correction_num_slots"] isEqual:@7] ||
      ![c[@"dfly_logit_correction_intermediate_size"] isEqual:@3072] || ![c[@"dfly_block_size"] isEqual:@8] ||
      ![c[@"dfly_mask_token_id"] isEqual:@120009] || [c[@"dfly_rms_norm_eps"] floatValue] != 1e-5f)
    mtl::die("DFly2.1: incompatible target, architecture or sidecar version");

  NSMutableDictionary* dst = [target[@"tensors"] mutableCopy];
  NSDictionary* src = s[@"tensors"];
  const auto index = @([target[@"files"] count]);
  const std::string path = root + "/pack-00.bin";
  struct stat st{};
  if (stat(path.c_str(), &st) || st.st_size <= 0) mtl::die("DFly2.1: missing shard");
  auto span = [&](NSDictionary* t, bool scale, uint64_t bytes) {
    NSNumber* off = t[scale ? @"soff" : @"off"];
    if (!off || ![t[scale ? @"sfile" : @"file"] isEqual:@0] ||
        [t[scale ? @"sbytes" : @"bytes"] unsignedLongLongValue] != bytes ||
        bytes > uint64_t(st.st_size) || [off unsignedLongLongValue] > uint64_t(st.st_size) - bytes)
      mtl::die("DFly2.1: invalid tensor span");
  };
  auto tensor = [&](const std::string& name, uint32_t N, uint32_t K = 0, uint32_t slots = 1, uint32_t gs = 128) {
    NSString* key = @(name.c_str());
    NSMutableDictionary* t = [src[key] mutableCopy];
    if (!t || dst[key]) mtl::die(("DFly2.1: missing or duplicate " + name).c_str());
    span(t, false, K ? size_t(N) * K * slots : size_t(N) * 4);
    if (K) {
      if (![t[@"kind"] isEqual:@"w"] || ![t[@"bits"] isEqual:@8] ||
          ![t[@"N"] isEqual:@(N)] || ![t[@"K"] isEqual:@(K)] ||
          ![t[@"gs"] isEqual:@(gs)] || ![t[@"experts"] isEqual:@(slots)])
        mtl::die(("DFly2.1: wrong W8 layout for " + name).c_str());
      span(t, true, size_t(N) * (K / gs) * slots * 2);
      t[@"sfile"] = index;
    } else if (![t[@"kind"] isEqual:@"raw"] || ![t[@"dtype"] isEqual:@"f32"]) {
      mtl::die(("DFly2.1: expected FP32 " + name).c_str());
    }
    t[@"file"] = index;
    dst[key] = t;
  };
  for (int i = 0; i < 5; ++i) {
    const std::string n = "D" + std::to_string(i) + ".";
    tensor(n+"attn.in", 1600, 3072);
    if (![dst[@((n+"attn.in").c_str())][@"rows"][@"kva"] isEqual:@[@1024, @1600]])
      mtl::die("DFly2.1: invalid KV row layout");
    tensor(n+"attn.gate", 8192, 3072);
    tensor(n+"attn.qb", 8192, 1024);
    tensor(n+"attn.kb", 512, 192, 32, 64);
    tensor(n+"attn.vb", 256, 512, 32);
    tensor(n+"attn.o", 3072, 8192);
    tensor(n+"attn.qa_norm", 1024);
    tensor(n+"attn.kva_norm", 512);
    tensor(n+"attn.sinks", 32);
    tensor(n+"attn.post_norm", 3072);
    tensor(n+"in_norm", 3072);
    tensor(n+"post_ln", 3072);
    tensor(n+"mlp.gu", 18432, 3072);
    tensor(n+"mlp.dn", 3072, 9216);
  }
  tensor("DF.eh", 3072, 6144);
  for (auto name : {"DF.enorm", "DF.hnorm", "DF.norm", "DF.gate", "DF.gate1", "DF.gate2", "DF.lc.hnorm", "DF.lc.enorm"})
    tensor(name, 3072);
  tensor("DF.lc.gu", 6144, 6144);
  tensor("DF.lc.dn", 128, 3072);
  tensor("DF.lc.out", 120832, 128);
  tensor("DF.lc.slot_scale", 7);
  tensor("DF.confidence.weight", 3200);
  tensor("DF.confidence.bias", 1);

  NSMutableDictionary* result = [target mutableCopy];
  result[@"files"] = [target[@"files"] arrayByAddingObject:@"pack-00.bin"];
  result[@"tensors"] = dst;
  result[@"dfly"] = @{@"block":@8, @"layers":@5, @"target_layers":tl, @"mask_token_id":@120009,
                      @"intermediate":@9216, @"correction_intermediate":@3072};
  return result;
}
