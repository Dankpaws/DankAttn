"""Check native v1 metadata without reading the weight payloads or importing torch."""
import json
import math
from pathlib import Path
import struct
import sys

HEADER = struct.Struct("<8sIIQQ")
DESC = struct.Struct("<64sIIII4I6Q")
RANGES = ("off", "bytes", "soff", "sbytes", "aux_off", "aux_bytes")


def check_pack(path):
    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text())
    if (manifest.get("engine") != "nemochonk" or manifest.get("format_version") != 1
            or manifest.get("n_blocks") != 40 or not 1 <= manifest["n_layers_packed"] <= 40):
        raise ValueError("expected a NemoChonk v1 text pack")
    files = manifest["files"]
    if not isinstance(files, list) or not files or len(set(files)) != len(files):
        raise ValueError("invalid shard list")
    overlays = set()
    for kind in ("vision", "mtp"):
        name = manifest["overlays"].get(kind)
        expected = f"pack-{kind}-00.bin"
        if name != (expected if expected in files else None):
            raise ValueError(f"inconsistent {kind} overlay")
        if name:
            overlays.add(name)
    trunk = [name for name in files if name not in overlays]
    if not trunk or trunk != [f"pack-{i:02}.bin" for i in range(len(trunk))]:
        raise ValueError("invalid trunk shards")
    groups = [[] for _ in files]
    for tensor in manifest["tensors"]:
        i = tensor["file"]
        if type(i) is not int or not 0 <= i < len(files) or tensor.get("sfile", i) != i:
            raise ValueError("invalid shard index")
        groups[i].append(tensor)
    seen = set()
    for name, tensors in zip(files, groups):
        shard = root / name
        if shard.is_symlink() or not shard.is_file() or not tensors:
            raise ValueError(f"missing or invalid shard {name}")
        with shard.open("rb") as f:
            magic, version, count, table, size = HEADER.unpack(f.read(HEADER.size))
            if (magic != b"NEMOPK01" or version != 1 or count != len(tensors)
                    or table < HEADER.size or table % 16 or size != shard.stat().st_size
                    or table + count * DESC.size != size):
                raise ValueError(f"invalid header in {name}")
            f.seek(table)
            spans = []
            for t in tensors:
                key = t["name"]
                shape = t["shape"]
                ranges = tuple(t[k] for k in RANGES)
                rec = DESC.unpack(f.read(DESC.size))
                if (key in seen or not 1 <= len(shape) <= 4 or min(shape) < 1
                        or rec[0] != key.encode("ascii").ljust(64, b"\0") or rec[0][-1]
                        or rec[1:5] != (t["bits"], t["gs"], len(shape), t["experts"])
                        or rec[5:9] != tuple(shape + [0] * (4 - len(shape))) or rec[9:] != ranges
                        or not t["bytes"]):
                    raise ValueError(f"invalid tensor descriptor {key}")
                n = math.prod(shape)
                bits = t["bits"]
                width = {16: 16, 32: 32, 41: 4, 80: 8}.get(bits)
                if (not width or t["bytes"] * 8 != n * width or "\0" in key
                        or key.startswith("vit.") != (name == "pack-vision-00.bin")
                        or key.startswith("mtp.") != (name == "pack-mtp-00.bin")):
                    raise ValueError(f"invalid tensor layout for {key}")
                if bits in (41, 80) and (t["sbytes"] * 16 != n or t["aux_bytes"] * 32 != n):
                    raise ValueError(f"invalid MX scale lengths for {key}")
                seen.add(key)
                for off, length in zip(ranges[::2], ranges[1::2]):
                    if off == length == 0:
                        continue
                    if off < HEADER.size or off % 16 or not length or off + length > table:
                        raise ValueError(f"invalid range for {key}")
                    spans.append((off, off + length))
            spans.sort()
            if any(end > start for (_, end), (start, _) in zip(spans, spans[1:])):
                raise ValueError(f"overlapping payloads in {name}")
    return manifest


if __name__ == "__main__":
    try:
        check_pack(sys.argv[1])
    except (OSError, ValueError, KeyError, TypeError, AttributeError, struct.error) as exc:
        sys.exit(f"invalid NemoChonk pack: {exc}")
