"""Re-quantize selected Qwen tensors and publish a standalone pack.
  python3 convert/overlay.py <bf16> <base_pack> <out_pack> <calib.pt> <bits> <gs> <regex> [--sidecar NAME]
Optional sidecars live under base_pack/overlays with shards in base_pack.
"""
from contextlib import ExitStack, contextmanager
import errno
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from uuid import uuid4

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tools.check_pack import check, check_ngram
from tools import pack_install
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
def replacement(out, base=None, generation=None, sidecar=False):
    """Publish complete replacements. Never merge in the previous output."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with pack_install.publication_lock(out):
        before = pack_install.guard(out)
    with ExitStack() as stack:
        def staging(path):
            return Path(stack.enter_context(tempfile.TemporaryDirectory(dir=path.parent, prefix=".convert-")))

        stage = staging(out)
        updated = staging(base) if sidecar else None
        yield stage, updated
        check(stage)
        # One lock per parent in a stable order, including for sibling packs.
        parents = {path.parent.resolve(): path for path in (out, base) if path is not None}
        for parent in sorted(parents):
            stack.enter_context(pack_install.publication_lock(parents[parent]))
        if pack_install.guard(out) != before:
            raise RuntimeError("Output changed during conversion")
        if base is not None and pack_install.guard(base) != generation:
            raise RuntimeError("Base changed during conversion")
        if before[0] == "absent":
            stage.rename(out)
        else:
            pack_install.exchange(stage, out)
        # The standalone pack is independently usable after a crash here.
        # Rerunning with --sidecar completes publication. Roll back normal failures.
        if updated:
            try:
                pack_install.exchange(updated, base)
            except OSError:
                if before[0] == "absent":
                    out.rename(stage)
                else:
                    pack_install.exchange(stage, out)
                raise


def references(root):
    names = set()
    for path in [root / "manifest.json", *root.glob("*_manifest.json"), *root.glob("overlays/*.manifest.json")]:
        names.update(json.loads(path.read_text()).get("files", []))
    if (root / "ngram.json").exists():
        names.update(s["file"] for s in json.loads((root / "ngram.json").read_text())["shards"])
    return {Path(name).name for name in names}


def stage_sidecar(base, updated, stage, writer, name, meta):
    # Exchange the whole base so in-flight converters observe a generation change.
    if (base / "overlays").is_symlink():
        raise ValueError("Unsafe overlays directory")
    shutil.copytree(base, updated, symlinks=True, copy_function=os.link, dirs_exist_ok=True)
    generation = uuid4().hex
    files = [f"pack-sidecar-{generation}-{i:02d}.bin" for i in range(len(writer.files))]
    for shard, local in zip(writer.files, files):
        link_or_copy(stage / shard, updated / local)
    # The helper's temporary file must never truncate a copied hard link.
    (updated / "overlays" / f".{name}.manifest.json.tmp").unlink(missing_ok=True)
    manifest = write_overlay_manifest(updated, name, "quantization", files, writer.tensors, meta=meta)
    check(updated)
    check(updated, manifest.relative_to(updated))
    live = references(updated)
    for path in updated.glob("pack-sidecar-*.bin"):
        if re.fullmatch(r"pack-sidecar-[0-9a-f]{32}-[0-9]+[.]bin", path.name) and path.name not in live:
            path.unlink()


def compact(man):
    used = sorted({t[k] for t in man["tensors"].values() for k in ("file", "sfile") if k in t})
    indices = {old: new for new, old in enumerate(used)}
    man["files"] = [man["files"][i] for i in used]
    for t in man["tensors"].values():
        for key in ("file", "sfile"):
            if key in t:
                t[key] = indices[t[key]]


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
                with src.open("rb") as reader, (stage / local).open("xb") as dst:
                    shutil.copyfileobj(reader, dst)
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
            json.dump(doc, f, allow_nan=False)

    validate_files(assets)
    if "manifest.json" in assets:
        raise ValueError("manifest.json cannot be a shard")
    for name in assets:
        # Only immutable pack shards can safely share inodes. Other tools
        # may overwrite tokenizer, n-gram and vision assets in place.
        if name in files or name.startswith("pack-sidecar-"):
            link_or_copy(base / name, stage / name)
        else:
            with (base / name).open("rb") as reader, (stage / name).open("xb") as dst:
                shutil.copyfileobj(reader, dst)
    if (base / "vision").is_dir():
        shutil.copytree(base / "vision", stage / "vision")


pre = "model.language_model."
SRC = {  # pack tensor -> (bf16 tensors concatenated in order)
    "gdn.in": ["linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight"],
    "gdn.out": ["linear_attn.out_proj.weight"],
    "attn.in": ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.indexer.index_qk_proj.weight"],
    "attn.o": ["self_attn.o_proj.weight"],
    "moe.sdown": ["mlp.shared_expert.down_proj.weight"],
}


def validate_shapes(name, t, shapes, cfg):
    kind = name.split(".", 1)[1]
    K, N = t["K"], t["N"]
    if t.get("experts", 1) != 1 or K <= 0 or N <= 0 or N % 32:
        raise ValueError(f"{name}: invalid base dimensions")
    if kind.endswith(".in"):
        labels = ("qg", "k", "v", "idx") if kind == "attn.in" else ("qkv", "z", "b", "a")
        rows = {}
        end = 0
        for label, shape in zip(labels, shapes, strict=True):
            if len(shape) != 2 or shape[1] != K or shape[0] <= 0:
                raise ValueError(f"{name}: incompatible component shape {shape}")
            rows[label] = [end, end + shape[0]]
            end += shape[0]
        if rows != t.get("rows") or (end + 31) // 32 * 32 != N or cfg.get("hidden_size", K) != K:
            raise ValueError(f"{name}: incompatible row boundaries")
        if kind == "attn.in" and "head_dim" in cfg:
            hd = cfg["head_dim"]
            kv = cfg["num_key_value_heads"] * hd
            expected = [2 * cfg["num_attention_heads"] * hd, kv, kv,
                        (cfg["indexer_n_heads"] + 1) * cfg["indexer_head_dim"]]
        elif kind == "gdn.in" and "linear_num_value_heads" in cfg:
            nv = cfg["linear_num_value_heads"]
            v = nv * cfg["linear_value_head_dim"]
            expected = [2 * cfg["linear_num_key_heads"] * cfg["linear_key_head_dim"] + v, v, nv, nv]
        else:
            return
        if [shape[0] for shape in shapes] != expected:
            raise ValueError(f"{name}: incompatible head dimensions")
    else:
        width = K
        if kind == "attn.o" and "head_dim" in cfg:
            width = cfg["num_attention_heads"] * cfg["head_dim"]
        elif kind == "gdn.out" and "linear_num_value_heads" in cfg:
            width = cfg["linear_num_value_heads"] * cfg["linear_value_head_dim"]
        elif kind == "moe.sdown":
            width = cfg.get("shared_expert_intermediate_size", cfg.get("moe_intermediate_size", K))
        if shapes != [[N, K]] or cfg.get("hidden_size", N) != N or K != width:
            raise ValueError(f"{name}: expected {[N, K]}, got {shapes}")


def main(args):
    allow_missing = "--allow-missing-stats" in args
    if allow_missing:
        args.remove("--allow-missing-stats")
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
    if base.resolve().is_relative_to(out.resolve()) or out.resolve().is_relative_to(base.resolve()):
        sys.exit("Overlay output must differ from the base pack")
    rx = re.compile(pat)
    with pack_install.publication_lock(base):
        generation = pack_install.guard(base)
        man = json.loads((base / "manifest.json").read_text())
        check(base)
        if man["format"] != "opus-pack-v0":
            raise ValueError("expected Qwen pack")
    idx = json.loads((Path(src) / "model.safetensors.index.json").read_text())["weight_map"]

    import torch
    from safetensors import safe_open
    import convert.pack as P

    handles = {}

    def handle(name):
        f = idx[name]
        if f not in handles:
            handles[f] = safe_open(os.path.join(src, f), framework="pt")
        return handles[f]

    class Ovl(P.Writer):
        def _open(self):
            if self.cur:
                self.cur.close()
            # A previous overlay can itself be the base. Never truncate its links.
            i = len(self.files)
            while (stage / (name := f"pack-ovl-{i:02d}.bin")).exists():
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

    for name, t, keys in selected:
        validate_shapes(name, t, [handle(k).get_slice(k).get_shape() for k in keys], man["config"])
        if t["K"] % gs:
            raise ValueError(f"{name}: K must be divisible by {gs}")

    stats = P.load_calibration(calib, allow_missing)
    with replacement(out, base, generation, bool(sidecar_name)) as (stage, updated):
        inherited = man["files"].copy()
        stage_base(base, stage, inherited)
        for path in [*stage.glob("*_manifest.json"), *stage.glob("overlays/*.manifest.json")]:
            check(stage, path.relative_to(stage))
            if path.name == "dflash2_manifest.json":
                draft = json.loads(path.read_text())
                if (draft["dflash2_config"]["hidden_size"] != man["config"]["hidden_size"]
                        or draft["vocab_valid"] != man["config"]["vocab_size"]):
                    raise ValueError("incompatible DFlash2 sidecar")
        if (stage / "ngram.json").exists():
            check_ngram(stage, man, local=True)
        W = Ovl(stage, stats=stats)
        rel = {}
        try:
            for name, t, keys in selected:
                w = torch.cat([handle(key).get_tensor(key).float() for key in keys], 0)
                rel[name] = W.linear(name, w, bits, gs, n_pad=t["N"], rows=t.get("rows", {}))
                print(name, f"{rel[name]:.2e}", flush=True)
        finally:
            W.close()
        offset = len(man["files"])
        for k, t in W.tensors.items():
            man["tensors"][k] = dict(t, file=t["file"] + offset, sfile=t["sfile"] + offset)
        man["files"].extend(W.files)
        compact(man)
        validate_files(man["files"])
        man["rel_mse"].update(rel)
        man["precision"] += f"; overlay: /{pat}/ at W{bits} g{gs}"
        if bits == 16 and "w16" not in man.setdefault("requires", []):
            man["requires"].append("w16")
        with (stage / "manifest.json").open("x") as f:
            json.dump(man, f, indent=1, allow_nan=False)
        for unused in set(inherited) - references(stage):
            (stage / unused).unlink()
        if updated:
            stage_sidecar(base, updated, stage, W, sidecar_name, {"precision": f"W{bits} g{gs}", "pattern": pat})
    print("overlay", W.files)


if __name__ == "__main__":
    main(sys.argv[1:])
