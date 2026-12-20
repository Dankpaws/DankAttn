"""Re-quantize selected Qwen tensors and publish a standalone pack.
  python3 convert/overlay.py <bf16> <base_pack> <out_pack> <calib.pt> <bits> <gs> <regex> [--sidecar NAME]
Optional sidecars live under base_pack/overlays with shards in base_pack.
"""
from contextlib import ExitStack, contextmanager, nullcontext
import errno
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from uuid import uuid4

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tools.check_pack import check
from tools.pack_install import conversion
from convert.manifest import write_overlay_manifest

# engine/model.mm::mm dispatches grouped experts only to W4/W8 kernels.
# Native dense FP16 has no scales and Writer.linear records gs=32.
QUANTIZED = ((4, 64), (4, 128), (8, 64), (8, 128))
SUPPORTED = {
    ("qwen", "dense"): QUANTIZED + ((16, 32),),
    ("qwen", "expert"): QUANTIZED,
}


def layout(family, role, bits, gs, source):
    supported = SUPPORTED[family, role]
    try:
        pair = int(str(bits)), int(str(gs))
    except ValueError:
        pair = None
    if pair not in supported:
        choices = ", ".join(f"W{b}g{g}" for b, g in supported)
        sys.exit(f"{source}: unsupported {family} {role} layout W{bits}g{gs}. Supported: {choices}")
    return pair


def validate_weights(man):
    for name, t in man["tensors"].items():
        if t.get("kind") == "w" or "bits" in t:
            expert = t.get("experts", 1) > 1 or name.endswith((".moe.gu", ".moe.dn"))
            layout("qwen", "expert" if expert else "dense", t.get("bits"), t.get("gs"), name)


def validate_files(files):
    # Match mtl::check_pack_filename, including ASCII controls and DEL.
    for name in files:
        if (not isinstance(name, str) or name in ("", ".") or ".." in name
                or re.search(r"[/\\\x00-\x1f\x7f]", name)):
            raise ValueError(f"invalid manifest filename: {name!r}")


def link_or_copy(src, dst):
    src = Path(src).resolve(strict=True)
    try:
        os.link(src, dst)
    except OSError as exc:
        if exc.errno not in (errno.EXDEV, errno.ENOTSUP, errno.EPERM, errno.EMLINK):
            raise
        with src.open("rb") as reader:
            writer = Path(dst).open("xb")
            try:
                with writer:
                    shutil.copyfileobj(reader, writer)
            except BaseException:
                Path(dst).unlink(missing_ok=True)
                raise


@contextmanager
def sidecar_transaction(base, name):
    # Prepare everything on the base filesystem. Keep the old manifest until
    # conversion() has validated and exchanged the standalone pack.
    with tempfile.TemporaryDirectory(dir=base, prefix=".sidecar-") as tmp, \
            (base / "manifest.json").open("rb") as lock, ExitStack() as rollback:
        scratch = Path(tmp)

        def publish(stage, writer, meta):
            generation = uuid4().hex
            files = [f"pack-sidecar-{generation}-{i:02d}.bin" for i in range(len(writer.files))]
            manifest = write_overlay_manifest(scratch, name, "quantization", files, writer.tensors, meta=meta)
            for shard, local in zip(writer.files, files):
                link_or_copy(stage / shard, base / local)
                rollback.callback((base / local).unlink, missing_ok=True)
            target = base / "overlays" / manifest.name
            target.parent.mkdir(exist_ok=True)
            # Serialize the manifest swap and possible rollback for concurrent writers.
            fcntl.flock(lock, fcntl.LOCK_EX)
            previous = scratch / "previous"
            if target.exists():
                link_or_copy(target, previous)
            manifest.replace(target)
            if previous.exists():
                rollback.callback(previous.replace, target)
            else:
                rollback.callback(target.unlink, missing_ok=True)

        yield publish
        rollback.pop_all()


def stage_base(base, stage, files):
    validate_files(files)
    assets = set(files)
    for pattern in ("tokenizer*.json", "*.jinja", "ngram*.bin"):
        assets.update(p.name for p in base.glob(pattern))

    # BF16 n-grams can point into a checkpoint. Older overlay sidecars also
    # used relative paths outside the pack. Localize each shared file once.
    external = {}

    def localize(name):
        if isinstance(name, str) and "/" in name:
            src = (base / name).resolve(strict=True)
            if src not in external:
                local = f"asset-{len(external):04d}.bin"
                link_or_copy(src, stage / local)
                external[src] = local
            return external[src]
        validate_files([name])
        assets.add(name)
        return name

    manifests = [*base.glob("*_manifest.json"), *base.glob("overlays/*.manifest.json")]
    if (base / "ngram.json").is_file():
        manifests.append(base / "ngram.json")
    for path in manifests:
        doc = json.loads(path.read_text())
        if path.name == "ngram.json":
            for shard in doc.get("shards", []):
                shard["file"] = localize(shard["file"])
        elif "files" in doc:
            doc["files"] = [localize(name) for name in doc["files"]]
            validate_files(doc["files"])
        target = stage / path.relative_to(base)
        target.parent.mkdir(exist_ok=True)
        with target.open("x") as f:
            json.dump(doc, f)

    validate_files(assets)
    if "manifest.json" in assets:
        raise ValueError("manifest.json cannot be a shard")
    for name in assets:
        link_or_copy(base / name, stage / name)
    if (base / "vision").is_dir():
        shutil.copytree(base / "vision", stage / "vision", copy_function=link_or_copy)


pre = "model.language_model."
SRC = {  # pack tensor -> (bf16 tensors concatenated in order)
    "gdn.in": ["linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight"],
    "gdn.out": ["linear_attn.out_proj.weight"],
    "attn.in": ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.indexer.index_qk_proj.weight"],
    "attn.o": ["self_attn.o_proj.weight"],
    "moe.sdown": ["mlp.shared_expert.down_proj.weight"],
}


def main(args):
    sidecar_name = None
    if "--sidecar" in args:
        si = args.index("--sidecar")
        if si + 1 >= len(args) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", args[si + 1]):
            sys.exit("--sidecar requires a simple overlay name")
        sidecar_name = args[si + 1]
        validate_files([sidecar_name + ".manifest.json"])
        del args[si:si + 2]
    src, base, out, calib, bits, gs, pat = args
    bits, gs = layout("qwen", "dense", bits, gs, "overlay bits/gs")
    base, out = Path(base), Path(out)
    if base.resolve() == out.resolve():
        sys.exit("Overlay output must differ from the base pack")
    rx = re.compile(pat)
    man = json.loads((base / "manifest.json").read_text())
    idx = json.loads((Path(src) / "model.safetensors.index.json").read_text())["weight_map"]

    import torch
    from safetensors import safe_open
    import convert.pack as P

    P.IMP = torch.load(calib, weights_only=True)
    handles = {}

    def T(name):
        f = idx[name]
        if f not in handles:
            handles[f] = safe_open(os.path.join(src, f), framework="pt")
        return handles[f].get_tensor(name).float()

    class Ovl(P.Writer):
        def _open(self):
            if self.cur:
                self.cur.close()
            # A previous overlay can itself be the base. Never truncate its links.
            i = len(self.files)
            while (stage / (name := f"pack-ovl-{i:02d}.bin")).exists() or (out / name).exists():
                i += 1
            self.cur = (stage / name).open("xb")
            self.files.append(name)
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

    validate_weights(man)

    def validate(stage):
        check(stage)
        if publish:
            publish(stage, W, {"precision": f"W{bits} g{gs}", "pattern": pat})

    transaction = sidecar_transaction(base, sidecar_name) if sidecar_name else nullcontext()
    with transaction as publish, conversion(out, validate) as stage:
        stage_base(base, stage, man["files"])
        W = Ovl(stage)
        rel = {}
        try:
            for name, t, keys in selected:
                w = torch.cat([T(key) for key in keys], 0)
                rel[name] = W.linear(name, w, bits, gs, n_pad=t["N"], rows=t.get("rows", {}))
                print(name, f"{rel[name]:.2e}", flush=True)
        finally:
            W.close()
        offset = len(man["files"])
        for k, t in W.tensors.items():
            man["tensors"][k] = dict(t, file=t["file"] + offset, sfile=t["sfile"] + offset)
        man["files"].extend(W.files)
        validate_files(man["files"])
        man["rel_mse"].update(rel)
        man["precision"] += f"; overlay: /{pat}/ at W{bits} g{gs}"
        if bits == 16 and "w16" not in man.setdefault("requires", []):
            man["requires"].append("w16")
        with (stage / "manifest.json").open("x") as f:
            json.dump(man, f, indent=1)
    print("overlay", W.files)


if __name__ == "__main__":
    main(sys.argv[1:])
