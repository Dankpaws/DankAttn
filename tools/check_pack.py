"""Check conversion extents or validate a pack for launch and atomic installation."""

from dataclasses import dataclass
import argparse
import json
import math
import os
from pathlib import Path
import re
import struct
import sys


def read_object(path):
    try:
        item = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"invalid {path.name}: {exc}") from exc
    if not isinstance(item, dict):
        raise ValueError(f"invalid {path.name}")
    return item


def flat_name(name):
    if (not isinstance(name, str) or not name or name == "." or name != name.strip()
            or any(s in name for s in ("/", "\\", ".."))
            or any(ord(c) < 32 or ord(c) == 127 for c in name)):
        raise ValueError(f"invalid shard name {name!r}")


def file_size(path, kind):
    if not path.is_file():
        raise ValueError(f"missing {kind} {path.name}")
    size = path.stat().st_size
    if not size:
        raise ValueError(f"empty {kind} {path.name}")
    return size


def check(directory, manifest="manifest.json"):
    """Conversion hook for intermediate packs without server assets."""
    check_extents(directory, read_object(directory / manifest))


def check_extents(directory, item, *, launch=False):
    files = item.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("manifest has no shard list")
    sizes = []
    for name in files:
        flat_name(name)
        sizes.append(file_size(directory / name, "shard"))
    tensors = item.get("tensors")
    if not isinstance(tensors, dict) or not tensors:
        raise ValueError("manifest has no tensors")
    for key, tensor in tensors.items():
        if not isinstance(tensor, dict):
            raise ValueError(f"invalid tensor {key}")
        for prefix in ("", "s"):
            if prefix and "sfile" not in tensor:
                continue
            index, start, length = (tensor.get(prefix + k) for k in ("file", "off", "bytes"))
            if not all(type(v) is int and v >= 0 for v in (index, start, length)) or index >= len(sizes):
                raise ValueError(f"invalid shard range for tensor {key}")
            if not prefix and not length:
                raise ValueError(f"empty weight for tensor {key}")
            if start + length > sizes[index]:
                raise ValueError(f"short shard {files[index]} for tensor {key}")


        if launch:
            check_tensor(key, tensor)


def check_tensor(key, tensor):
    if "sfile" not in tensor and (tensor.get("soff", 0) != 0 or tensor.get("sbytes", 0) != 0):
        raise ValueError(f"missing scale file for tensor {key}")
    if tensor.get("kind") == "w":
        positive(tensor, "N K bits experts")
        bits = tensor["bits"]
        # Special WBITS tags for SYM2, NVFP4 and MXFP8.
        width = {20: 2, 40: 4, 80: 8}.get(bits, bits)
        elements = tensor["N"] * tensor["K"] * tensor["experts"]
        if width not in (2, 4, 6, 8, 16) or tensor["bytes"] * 8 < elements * width:
            raise ValueError(f"invalid weight layout for tensor {key}")
        if bits != 16:
            gs = tensor.get("gs")
            if (type(gs) is not int or gs <= 0 or tensor["K"] % gs or "sfile" not in tensor
                    or tensor["sbytes"] < 2 * (elements // gs)):
                raise ValueError(f"invalid scales for tensor {key}")
    else:
        shape = tensor.get("shape")
        if (tensor.get("kind") not in ("raw", "r") or not isinstance(shape, list)
                or any(type(v) is not int or v <= 0 for v in shape)
                or not isinstance(tensor.get("dtype"), str) or not tensor["dtype"]):
            raise ValueError(f"invalid tensor metadata for {key}")
        width = {"bf16": 2, "f16": 2, "f32": 4, "i32": 4, "u32": 4}.get(tensor["dtype"], 1)
        if tensor["bytes"] < width * math.prod(shape):
            raise ValueError(f"short tensor {key}")


def positive(obj, keys):
    for key in keys.split():
        if not isinstance(obj, dict) or type(obj.get(key)) is not int or not 0 < obj[key] < 2**32:
            raise ValueError(f"missing or invalid {key}")


def requirements(item, known):
    required = item.get("requires", [])
    if not isinstance(required, list) or any(r not in known for r in required):
        raise ValueError(f"unsupported requirements {required!r}")


def check_config(item, family):
    requirements(item, ("w16", "act_fp16") if family == "qwen" else ())
    if family == "ernie55":
        positive(item, "H HC nL vocab E topk nh hd")
        return
    key = "text_config" if family == "inkling2" else "config"
    cfg = item.get(key)
    if not isinstance(cfg, dict):
        raise ValueError(f"missing or invalid {key}")
    positive(cfg, "hidden_size num_hidden_layers vocab_size")
    if family == "hy4":
        positive(cfg, "hc_mult n_routed_experts num_experts_per_tok moe_intermediate_size")
        return
    positive(cfg, "num_attention_heads num_key_value_heads head_dim")
    if family != "qwen":
        return
    types = cfg.get("layer_types")
    if (not isinstance(types, list) or len(types) != cfg["num_hidden_layers"]
            or any(not isinstance(kind, str) or not kind for kind in types)):
        raise ValueError("invalid layer_types")
    rope = cfg.get("rope_parameters")
    for field in ("rope_theta", "partial_rotary_factor"):
        if not isinstance(rope, dict) or type(rope.get(field)) not in (float, int) or not rope[field] > 0:
            raise ValueError(f"invalid rope_parameters.{field}")
    positive(cfg, "hc_count hc_lowrank indexer_n_heads indexer_head_dim indexer_compress_ratio indexer_budget "
                  "linear_num_key_heads linear_num_value_heads linear_key_head_dim linear_value_head_dim")
    if 16 % cfg["indexer_n_heads"] or cfg["indexer_head_dim"] % 8:
        raise ValueError("invalid indexer dimensions")
    gate = cfg.get("output_gate_type")
    if (cfg.get("hidden_act") if gate is None else gate) not in ("sigmoid", "silu"):
        raise ValueError("unsupported GDN output gate")
    if item.get("act_dtype", "bf16") not in ("fp16", "bf16"):
        raise ValueError("unsupported act_dtype")
    layers = cfg.get("ple_layer_ids", [])
    if not isinstance(layers, list) or any(type(n) is not int or not 1 <= n <= cfg["num_hidden_layers"] for n in layers):
        raise ValueError("invalid ple_layer_ids")
    if "num_experts" in cfg:
        positive(cfg, "num_experts num_experts_per_tok moe_intermediate_size")
        if cfg["num_experts_per_tok"] > cfg["num_experts"]:
            raise ValueError("invalid expert count")
    else:
        positive(cfg, "intermediate_size")
        layout = item.get("layout")
        if (layers or "MTP.attn.in" in item["tensors"] or cfg["intermediate_size"] % 32 or not isinstance(layout, dict)
                or layout.get("ffn_gu") != "gate_then_up"):
            raise ValueError("unsupported dense layout")

    check_qwen_tensors(item["tensors"], cfg)


def check_qwen_tensors(tensors, cfg):
    def need(prefix, weights, raw):
        for names, linear in ((weights, True), (raw, False)):
            for suffix in names.split():
                key = prefix + suffix
                if key not in tensors or (tensors[key]["kind"] == "w") != linear:
                    raise ValueError(f"missing or invalid tensor {key}")

    need("", "mix.dn mix.up lm_head", "mix.norm embed")
    layers = [("L" + str(i), kind) for i, kind in enumerate(cfg["layer_types"])]
    if "MTP.attn.in" in tensors:
        layers.append(("MTP", "full_attention"))
        need("MTP.", "mix.dn mix.up fc_emb fc_hid", "mix.norm norm_emb norm_hid")
    for i, (layer, kind) in enumerate(layers):
        p = layer + "."
        need(p, "ahc.dn ahc.up mhc.dn mhc.up", "ahc.norm mhc.norm")
        if kind == "linear_attention":
            need(p, "gdn.in gdn.out", "gdn.conv gdn.A_log gdn.dt_bias gdn.norm")
        else:
            need(p, "attn.in attn.o", "attn.q_norm attn.k_norm attn.indexer.q_layernorm attn.indexer.k_layernorm")
        if "num_experts" in cfg:
            need(p, "moe.in moe.sdown moe.gu moe.dn", "")
        else:
            need(p, "ffn.gu ffn.dn", "")
            size = cfg["intermediate_size"]
            if tensors[p + "ffn.gu"]["N"] != 2 * size or tensors[p + "ffn.dn"]["K"] != size:
                raise ValueError("invalid dense FFN dimensions")
        if i + 1 in cfg.get("ple_layer_ids", []):
            need(p, "ple.kv", "ple.norm_key ple.norm_query ple.norm_conv ple.conv")


def check_engram(directory, item, local):
    table = item.get("engram_table")
    if not (item.get("engram") or item["config"].get("engram_layer_ids") or "engram_table" in item):
        return
    if not isinstance(table, dict):
        raise ValueError("missing or invalid engram_table")
    name = table.get("path")
    if not (local and isinstance(name, str) and Path(name).is_absolute()):
        flat_name(name)
    dtype = table.get("dtype", "f8_e4m3")
    width = 60 if dtype == "u4_g32" else 96
    offset, rows = table.get("offset"), table.get("rows")
    if (dtype not in ("u4_g32", "f8_e4m3") or table.get("row_bytes", width) != width
            or table.get("dim", 96) != 96 or type(offset) is not int or offset < 0
            or type(rows) is not int or rows <= 0):
        raise ValueError("invalid engram_table layout")
    if offset + rows * width > file_size(directory / name, "Engram table"):
        raise ValueError(f"short Engram table {name}")
    layers = item.get("engram")
    if not isinstance(layers, dict):
        raise ValueError("invalid Engram layer metadata")
    for layer, meta in layers.items():
        for key, count in (("mult", 3), ("primes", 16), ("offsets", 16)):
            values = meta.get(key) if isinstance(meta, dict) else None
            if (not isinstance(values, list) or len(values) != count
                    or any(type(v) is not int or v < (0 if key == "offsets" else 1) for v in values)):
                raise ValueError(f"invalid Engram {key} in {layer}")
        if any(start + size > rows for start, size in zip(meta["offsets"], meta["primes"])):
            raise ValueError(f"Engram range exceeds table in {layer}")


def check_ngram(directory, item, local):
    config = item["config"]
    path = directory / "ngram.json"
    if any(meta.get("ple_layer_ids") or meta.get("ngram") for meta in (item, config)):
        file_size(path, "PLE table")
    elif not path.exists() and not path.is_symlink():
        return
    table = read_object(path)
    requirements(table, ("ngram_bf16", "ngram_q8", "ngram_inline"))
    positive(table, "ngram_size heads_per_ngram dim group")
    n = table["ngram_size"]
    heads = (n - 1) * table["heads_per_ngram"]
    if not 2 <= n <= 8 or type(table.get("eos")) is not int or table["eos"] < 0:
        raise ValueError("invalid ngram hash configuration")
    for key, value in (("ngram_size", n), ("heads_per_ngram", table["heads_per_ngram"]),
                       ("ple_embed_dim", heads * table["dim"])):
        if key in config and config[key] != value:
            raise ValueError(f"ngram mismatch: {key}")
    for key, count in (("mult", n), ("head_sizes", heads), ("head_offsets", heads)):
        values = table.get(key)
        if (not isinstance(values, list) or len(values) != count
                or any(type(v) is not int or not (0 if key == "head_offsets" else 1) <= v < 2**63 for v in values)):
            raise ValueError(f"invalid ngram {key}")
    shards = table.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError("missing ngram shards")
    bits, dim, group = table.get("bits", 4), table.get("dim"), table.get("group")
    inline = table.get("layout") == "inline"
    if (type(bits) is not int or dim % 8 or bits not in (4, 8, 16)
            or (inline and bits != 8)
            or table.get("layout", "regions") not in ("regions", "inline") or dim % group
            or (bits == 8 and dim // group > 16)):
        raise ValueError("invalid ngram layout")
    # engine/ngram.mm reads separate BF16 scales and biases unless stored inline.
    widths = {"w": dim * bits // 8}
    if bits != 16:
        if inline:
            widths["w"] += 4 * (dim // group)
        else:
            widths.update(s=2 * (dim // group), b=2 * (dim // group))
    for shard in shards:
        name = shard.get("file") if isinstance(shard, dict) else None
        if not (local and bits == 16 and isinstance(name, str) and Path(name).is_absolute()):
            flat_name(name)
        size = file_size(directory / name, "ngram shard")
        rows = shard.get("rows")
        if type(rows) is not int or rows <= 0:
            raise ValueError(f"invalid row count in {name}")
        if rows != shards[0]["rows"]:
            raise ValueError("non-uniform ngram shards")
        for key, width in widths.items():
            offset = shard.get(key)
            if type(offset) is not int or offset < 0 or offset + rows * width > size:
                raise ValueError(f"invalid {key} range in {name}")

    for start, count in zip(table["head_offsets"], table["head_sizes"]):
        if start + count > rows * len(shards):
            raise ValueError("ngram hash range exceeds table")


def check_nemochonk(directory, _item):
    # Reuse the native descriptor, overlay and provenance checks.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
    try:
        from nemochonk_pack import check_pack
    finally:
        sys.path.pop(0)
    try:
        check_pack(directory)
    except (KeyError, TypeError, AttributeError, struct.error) as exc:
        raise ValueError(f"invalid NemoChonk pack: {exc}") from exc


@dataclass(frozen=True)
class Contract:
    family: str
    required: tuple
    sidecars: tuple = ()


CHAT = ("tokenizer.json", "chat_template.jinja")
DFLASH = ("dflash2_manifest.json", "dflash2_config")
MTP = ("mtp_manifest.json", "mtp_config")
CONTRACTS = {
    "opus-pack-v0": Contract("qwen", CHAT, (DFLASH,)),
    "opus-hy4-pack-v0": Contract("hy4", CHAT),
    "dankattn-inkling2-v1": Contract("inkling2", CHAT, (DFLASH, MTP)),
    "dankattn-ernie55-v1": Contract("ernie55", ("tokenizer.json",)),
    "nemochonk": Contract("nemochonk", ("tekken.json",)),
}


def runtime_assets(directory, contract):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
    try:
        for name in contract.required:
            path = directory / name
            file_size(path, "runtime file")
            if name == "tekken.json":
                from nemochonk_chat import Tekken
                Tekken(path)
            elif name == "tokenizer.json":
                from tokenizers import Tokenizer
                Tokenizer.from_file(str(path))
            else:
                from engine_frontend import make_jinja_env
                source = path.read_text(encoding="utf-8")
                if contract.family == "inkling2":
                    source = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", source)
                make_jinja_env().from_string(source)
    except Exception as exc:
        raise ValueError(f"{name}: {exc}") from exc
    finally:
        sys.path.pop(0)


def check_launch(directory, family="auto", *, local=True):
    if not local and any(p.is_symlink() for p in directory.rglob("*")):
        raise ValueError("download contains symlinks")
    item = read_object(directory / "manifest.json")
    fmt = item.get("format") or item.get("engine")
    contract = CONTRACTS.get(fmt) if isinstance(fmt, str) else None
    if not contract or family not in ("auto", contract.family):
        raise ValueError(f"unsupported pack format {fmt!r} for {family}")
    runtime_assets(directory, contract)
    if contract.family == "nemochonk":
        return check_nemochonk(directory, item)
    check_extents(directory, item, launch=True)
    check_config(item, contract.family)
    if contract.family == "hy4":
        check_engram(directory, item, local)
    if contract.family == "qwen":
        check_ngram(directory, item, local)
        vision = directory / "vision" / "manifest.json"
        if vision.exists() or vision.is_symlink():
            sub = read_object(vision)
            vc = sub.get("vision")
            positive(vc, "layers hidden_size intermediate_size num_heads head_dim spatial_merge_size")
            if vc["head_dim"] != 72 or vc["spatial_merge_size"] != 2:
                raise ValueError("unsupported vision layout")
            check_extents(vision.parent, sub, launch=True)
            cfg = item["config"]
            sections = vc.get("mrope_section")
            rot = int(cfg["head_dim"] * cfg["rope_parameters"]["partial_rotary_factor"])
            if (vc.get("out_hidden_size") != cfg["hidden_size"] or not vc.get("mrope_interleaved")
                    or not isinstance(sections, list) or len(sections) != 3
                    or any(type(n) is not int or n < 0 for n in sections) or sum(sections) != rot // 2):
                raise ValueError("incompatible vision subpack")
    for name, config_key in contract.sidecars:
        path = directory / name
        if not path.exists() and not path.is_symlink():
            continue
        sidecar = read_object(path)
        config = sidecar.get(config_key)
        if not isinstance(config, dict) or not config:
            raise ValueError(f"{name}: missing or invalid {config_key}")
        try:
            check_extents(directory, sidecar, launch=True)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc


def router_targets(root, args):
    # Mirror router discovery before it filters out missing engine binaries.
    sys.path.insert(0, str(root / "server"))
    import router
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--models-dir", default=str(root / "models"))
    parser.add_argument("--config")
    opts, _ = parser.parse_known_args(args)
    models = Path(opts.models_dir).expanduser()
    specs = router.discover_models(str(models), opts.config) if opts.config else router.DEFAULT_SPECS
    targets = set()
    for spec in specs:
        if opts.config:
            pack = Path(spec["pack"])
        else:
            pack = next((models / n for n in spec["pack_candidates"] if (models / n).is_dir()), None)
            if pack is None:
                continue
        engine = Path(spec["engine"]).absolute()
        family = "qwen" if engine.name == "dankattn" else engine.name.removeprefix("dankattn-")
        if engine.parent == root / "build" and family in {c.family for c in CONTRACTS.values()}:
            check_launch(pack, family)
            targets.add(family)
        else:
            check_launch(pack)
            if not os.access(engine, os.X_OK):
                raise ValueError(f"missing custom engine {engine}")
    print(" ".join(sorted(targets)))


if __name__ == "__main__":
    try:
        if sys.argv[1] == "--router":
            router_targets(Path(sys.argv[2]), sys.argv[3:])
        else:
            check_launch(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "auto", local="--download" not in sys.argv[3:])
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
