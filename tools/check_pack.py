"""Check the manifest and declared shard extents without reading model weights."""

import json
from pathlib import Path
import sys


def check(directory, manifest="manifest.json"):
    item = json.loads((directory / manifest).read_text(encoding="utf-8"))
    if not isinstance(item, dict) or not isinstance(item.get("files"), list) or not item["files"]:
        raise ValueError("manifest.json has no shard list")
    files = item["files"]
    sizes = []
    for name in files:
        if not isinstance(name, str) or not name:
            raise ValueError("invalid shard name")
        f = directory / name
        if not f.is_file():
            raise ValueError(f"missing shard {name}")
        size = f.stat().st_size
        if not size:
            raise ValueError(f"empty shard {name}")
        sizes.append(size)
    tensors = item.get("tensors")
    if not isinstance(tensors, dict) or not tensors:
        raise ValueError("manifest.json has no tensors")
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


if __name__ == "__main__":
    try:
        check(Path(sys.argv[1]))
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
