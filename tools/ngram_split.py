"""Split a pack's single-file PLE table (ngram.bin) into one file per shard, byte for byte.

  python3 tools/ngram_split.py PACK_DIR [OUT_DIR]

Writes ngram-000.bin ... and a new ngram.json into OUT_DIR (default PACK_DIR). Each shard's code, scale and bias
regions are copied unchanged (same page-aligned layout as tools/ngram_pack.py writes), so the engine fetches
identical rows; only the faults spread across files (see ngram_pack.py for why that matters on macOS). Afterwards
ngram.bin is no longer read and can be deleted. Needs no torch. Refuses BF16 (in-checkpoint) tables.
"""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tools import pack_install

pack = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else pack
with pack_install.in_place(out):
    j = json.load(open(os.path.join(pack, "ngram.json")))
    if j.get("bits", 4) != 4:
        sys.exit("only 4-bit tables live in ngram.bin; this one is read in place from the checkpoint")
    sh = j["shards"]
    files = {s["file"] for s in sh}
    if len(files) != 1:
        sys.exit(f"already split: {len(files)} files")
    src = os.path.join(pack, files.pop())
    size = os.path.getsize(src)
    os.makedirs(out, exist_ok=True)
    with open(src, "rb") as f:
        for i, s in enumerate(sh):
            # regions as laid out: codes [w, s), scales [s, b), biases [b, next shard's w or end of file)
            end = sh[i + 1]["w"] if i + 1 < len(sh) else size
            assert s["w"] < s["s"] < s["b"] < end, (i, s)
            f.seek(s["w"])
            data = f.read(end - s["w"])
            name = f"ngram-{i:03d}.bin"
            with open(os.path.join(out, name) + ".tmp", "wb") as o:
                o.write(data)
            os.replace(os.path.join(out, name) + ".tmp", os.path.join(out, name))
            s.update(file=name, w=0, s=s["s"] - s["w"], b=s["b"] - s["w"])
    tmp = os.path.join(out, "ngram.json.tmp")
    json.dump(j, open(tmp, "w"))
    os.replace(tmp, os.path.join(out, "ngram.json"))
    print(f"split {len(sh)} shards of {src} into {out}")
