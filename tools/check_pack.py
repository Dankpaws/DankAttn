"""Check conversion extents or validate a pack for launch and atomic installation."""

from dataclasses import dataclass
import json
from pathlib import Path
import struct
import sys
from typing import Callable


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


def check_extents(directory, item):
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
            if start + length > sizes[index]:
                raise ValueError(f"short shard {files[index]} for tensor {key}")


def check_ngram(directory, item):
    config = item.get("config", {})
    if not isinstance(config, dict):
        raise ValueError("invalid config")
    path = directory / "ngram.json"
    required = item.get("requires", [])
    if not isinstance(required, list):
        raise ValueError("invalid pack requirements")
    if (any(meta.get("ple_layer_ids") or meta.get("ngram") for meta in (item, config))
            or "ngram.json" in required or "ngram" in required):
        file_size(path, "PLE table")
    elif not path.exists() and not path.is_symlink():
        return
    table = read_object(path)
    shards = table.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError("missing ngram shards")
    bits, dim, group = table.get("bits", 4), table.get("dim"), table.get("group")
    inline = table.get("layout") == "inline"
    if (bits not in (4, 8, 16) or type(dim) is not int or dim <= 0
            or (inline and bits != 8)
            or type(group) is not int or group <= 0 or dim % group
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
        flat_name(name)
        size = file_size(directory / name, "ngram shard")
        rows = shard.get("rows")
        if type(rows) is not int or rows <= 0:
            raise ValueError(f"invalid row count in {name}")
        for key, width in widths.items():
            offset = shard.get(key)
            if type(offset) is not int or offset < 0 or offset + rows * width > size:
                raise ValueError(f"invalid {key} range in {name}")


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
    layout: Callable = check_extents
    extra: tuple = ()


CHAT = ("tokenizer.json", "chat_template.jinja")
DFLASH = ("dflash2_manifest.json", "dflash2_config")
MTP = ("mtp_manifest.json", "mtp_config")
CONTRACTS = {
    "opus-pack-v0": Contract("qwen", CHAT, (DFLASH,), extra=(check_ngram,)),
    "opus-hy4-pack-v0": Contract("hy4", CHAT),
    "dankattn-inkling2-v1": Contract("inkling2", CHAT, (DFLASH, MTP)),
    "dankattn-ernie55-v1": Contract("ernie55", ("tokenizer.json",)),
    "nemochonk": Contract("nemochonk", ("tekken.json",), layout=check_nemochonk),
}


def check_launch(directory, family="auto"):
    item = read_object(directory / "manifest.json")
    fmt = item.get("format") or item.get("engine")
    contract = CONTRACTS.get(fmt) if isinstance(fmt, str) else None
    if not contract or family not in ("auto", contract.family):
        raise ValueError(f"unsupported pack format {fmt!r} for {family}")
    for name in contract.required:
        file_size(directory / name, "runtime file")
    contract.layout(directory, item)
    for validate in contract.extra:
        validate(directory, item)
    for name, config_key in contract.sidecars:
        path = directory / name
        if not path.exists() and not path.is_symlink():
            continue
        sidecar = read_object(path)
        config = sidecar.get(config_key)
        if not isinstance(config, dict) or not config:
            raise ValueError(f"{name}: missing or invalid {config_key}")
        try:
            check_extents(directory, sidecar)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc


if __name__ == "__main__":
    try:
        check_launch(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "auto")
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
