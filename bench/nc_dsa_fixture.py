"""Tokenize a source-review prompt using the checkout's code, without user data."""
import array
from pathlib import Path
import sys

from nemochonk_chat import Tekken

tok = Tekken(Path(sys.argv[1]) / "tekken.json")
prompt = "Review the following DankAttn implementation. Identify numerical and performance tradeoffs.\n"
ids = tok.encode(prompt).ids
for directory in ("engine/nemochonk", "engine/kernels"):
    for path in sorted(Path(directory).iterdir()):
        if path.suffix in {".mm", ".h", ".inc", ".metal"}:
            ids.extend(tok.encode(f"\nFile {path}\n{path.read_text()}\n").ids)
        if len(ids) >= 132096:
            break
    if len(ids) >= 132096:
        break
assert len(ids) >= 132096
Path("source.bin").write_bytes(array.array("I", ids[:132096]).tobytes())
