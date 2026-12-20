"""Overlay pack: re-quantize selected tensors of an existing pack from BF16 into one extra
file and write a new manifest that points everything else at the base pack's files.
  python3 convert/overlay.py <bf16> <base_pack> <out_pack> <calib.pt> <bits> <gs> <regex> [--sidecar NAME]
Optional sidecars live under base_pack/overlays and reference shards relative to base_pack.
The out dir gets manifest.json + pack-ovl-00.bin; the base files are referenced by path
(relative paths in manifest "files"), so nothing is copied.
"""
import json, os, re, sys
from pathlib import Path
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import convert.pack as P
from tools.check_pack import check
from tools.pack_install import conversion
from convert.manifest import write_overlay_manifest

args = sys.argv[1:]
sidecar_name = None
if "--sidecar" in args:
    si = args.index("--sidecar")
    if si + 1 >= len(args) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", args[si + 1]):
        sys.exit("--sidecar requires a simple overlay name")
    sidecar_name = args[si + 1]
    del args[si:si + 2]
src, base, out, calib, bits, gs, pat = args[:7]
bits, gs = int(bits), int(gs)
rx = re.compile(pat)
man = json.load(open(os.path.join(base, "manifest.json")))
idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
P.IMP = torch.load(calib, weights_only=True)
if Path(base).resolve() == Path(out).resolve():
    sys.exit("Overlay output must differ from the base pack")
handles = {}


def T(name):
    f = idx[name]
    if f not in handles:
        handles[f] = safe_open(os.path.join(src, f), framework="pt")
    return handles[f].get_tensor(name).float()


pre = "model.language_model."
SRC = {  # pack tensor -> (bf16 tensors concatenated in order)
    "gdn.in": ["linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight"],
    "gdn.out": ["linear_attn.out_proj.weight"],
    "attn.in": ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.indexer.index_qk_proj.weight"],
    "attn.o": ["self_attn.o_proj.weight"],
    "moe.sdown": ["mlp.shared_expert.down_proj.weight"],
}


class Ovl(P.Writer):
    def _open(self):
        if self.cur:
            self.cur.close()
        name = f"pack-ovl-{len(self.files):02d}.bin"
        self.files.append(name)
        self.cur = open(os.path.join(self.out, name), "wb")
        self.size = 0


selected = []
for name, t in man["tensors"].items():
    if not rx.fullmatch(name):
        continue
    m = re.fullmatch(r"L(\d+)\.(.+)", name)
    if not m or m[2] not in SRC:
        sys.exit(f"Unsupported overlay tensor: {name}")
    keys = [f"{pre}layers.{int(m[1])}.{suffix}" for suffix in SRC[m[2]]]
    for key in keys:
        if key not in idx:
            sys.exit(f"Missing source for {name}: {key}")
    selected.append((name, t, keys))
if not selected:
    sys.exit(f"No overlay tensors match {pat!r}")

with conversion(out, check) as stage:
    W = Ovl(stage)
    rel = {}
    try:
        for name, t, keys in selected:
            w = torch.cat([T(key) for key in keys], 0)
            rel[name] = W.linear(name, w, bits, gs, n_pad=t["N"], rows=t.get("rows", {}))
            print(name, f"{rel[name]:.2e}", flush=True)
    finally:
        W.close()
    paths = [os.path.join(os.path.relpath(base, out), f) for f in man["files"]]
    for k, t in W.tensors.items():
        man["tensors"][k] = dict(t, file=t["file"] + len(paths), sfile=t["sfile"] + len(paths))
    man["files"] = paths + W.files
    man["rel_mse"].update(rel)
    man["precision"] += f"; overlay: /{pat}/ at W{bits} g{gs}"
    (stage / "manifest.json").write_text(json.dumps(man, indent=1))

if sidecar_name:
    files = [os.path.relpath(Path(out) / f, base) for f in W.files]
    write_overlay_manifest(base, sidecar_name, "quantization", files, W.tensors,
                           meta={"precision": f"W{bits} g{gs}", "pattern": pat})
print("overlay", W.files)
