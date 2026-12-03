"""Reference logits from transformers itself for a Qwen4-family checkpoint (text path).

  python -P tools/golden_hf.py CKPT IDS.bin OUT.f16 [T]

Needs a transformers with Qwen4 (merged in huggingface/transformers#51678, merge commit
e5f7ee3; 5.26.0.dev0). Runs f32 on CPU with eager attention, the whole prompt as one
sequence, so QSA selection follows transformers' own indexer loop. Writes f16 [T][V]
logits, the format tools/compare.py and the engine's logit dumps use.
Weights load strictly: a tensor the model lacks, or a parameter the checkpoint lacks, fails.
"""
import json, os, sys, time
import numpy as np
import torch
from safetensors import safe_open

torch.set_grad_enabled(False)
ckpt, ids_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
T = int(sys.argv[4]) if len(sys.argv) > 4 else None
cfg = json.load(open(os.path.join(ckpt, "config.json")))
tc = dict(cfg["text_config"])
mt = tc.pop("model_type")
import transformers as tf
cls = {"qwen4_text": (tf.Qwen4TextConfig, tf.Qwen4ForCausalLM),
       "qwen4_moe_text": (tf.Qwen4MoeTextConfig, tf.Qwen4MoeForCausalLM),
       "qwen4_exp_text": (tf.Qwen4ExpTextConfig, tf.Qwen4ExpForCausalLM)}[mt]
conf = cls[0](**tc)
conf._attn_implementation = "eager"
with torch.device("meta"):
    model = cls[1](conf)
idx = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
sd, handles = {}, {}
for k, f in idx.items():
    if k.startswith("mtp."):
        continue  # transformers ignores the MTP head (_keys_to_ignore_on_load_unexpected)
    if f not in handles:
        handles[f] = safe_open(os.path.join(ckpt, f), framework="pt")
    name = k.replace("model.language_model.", "model.", 1)
    sd[name] = handles[f].get_tensor(k).float()
# buffers that are computed, not stored (rotary inv_freq etc.) come from a real init
missing = [k for k, _ in model.named_parameters() if k not in sd]
extra = [k for k in sd if k not in dict(model.named_parameters())]
if missing or extra:
    sys.exit(f"weights do not match {cls[1].__name__}: missing {missing[:8]} extra {extra[:8]}")
model = cls[1](conf).float()  # real (cpu) init for buffers, then the fixture's weights
model.load_state_dict(sd, strict=False)
model.eval()
print(f"{cls[1].__name__} gate={conf.output_gate_type or conf.hidden_act} transformers {tf.__version__}", flush=True)

ids = torch.from_numpy(np.fromfile(ids_path, dtype=np.uint32).astype(np.int64))
if T:
    ids = ids[:T]
t0 = time.time()
torch.set_num_threads(os.cpu_count())
o = model(input_ids=ids[None], use_cache=False, logits_to_keep=0)
lg = o.logits[0]
lg.half().numpy().tofile(out)
print(f"T={len(ids)} V={lg.shape[-1]} -> {out} ({time.time() - t0:.0f}s)")
