"""Run from a built DankAttn checkout. Supply two same-shape Qwen4 packs with different weights."""
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def run(label, pack, cache, count, warm=False, pool=False, tree=None, tile_splits=False):
    def packet(rid, n):
        prompt = Path("tests/data/ids8k.bin").read_bytes()[:4*n]
        return (struct.pack("<III", 0x5355504F, rid, n) + prompt
                + struct.pack("<IIIffIQI", 1, 136, 0, 0., 1., 0, 42, 3))
    data = (packet(2, 4096) if warm else b"") + packet(1, count)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DANKATTN_", "OPUS_"))}
    env.update(DANKATTN_WARM="0", DANKATTN_KV8="1", DANKATTN_CKPT_KEEP="0")
    if tile_splits:
        env["DANKATTN_ATTN_TILE_SPLITS"] = "1"
    if cache is not None:
        env["DANKATTN_PCACHE"] = str(cache)
    if tree:
        env["DANKATTN_ROOT"] = str(tree)
    if pool:
        # The 4097-token restore must take slot 0. The short request goes
        # to a lane and stays active across the restore.
        env.update(DANKATTN_POOL="1", DANKATTN_LANES="1", DANKATTN_LANE_CAP="3072",
                   DANKATTN_SLOT_KEEP="0", DANKATTN_SLOT_PROTECT_S="999999")
        data = struct.pack("<9I", 0x5355504F, 3, 3, 110, 111, 112, 96, 8, 0) + struct.pack("<ffIQ", 0., 1., 0, 42) + data
    engine = os.getenv("REVIEW_ENGINE", "build/dankattn")
    p = subprocess.run([engine, pack, "serve", "8192"], input=data, env=env,
                       capture_output=True, timeout=240)
    if p.returncode:
        raise RuntimeError(p.stderr.decode(errors="replace")[-1000:])
    for line in p.stderr.decode(errors="replace").splitlines():
        if "pcache" in line:
            print(line)
    f = io.BytesIO(p.stdout)

    def read(fmt):
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))

    assert read("<II") == (0, 0xFFFFFFFD)
    lp, tokens, lane = [], [], []
    result = None
    while f.tell() < len(p.stdout):
        rid, tag = read("<II")
        assert rid == 1 or (warm and rid == 2) or (pool and rid == 3)
        if tag == 0xffffffff:
            reused, n, gen, *_ = read("<6I2f")
            if rid == 2:
                lp.clear()
                tokens.clear()
                continue
            if rid == 3:
                assert gen == len(lane) and gen
                continue
            assert n == count and tokens and lp
            print(label, "prompt", n, "reused", reused, "output", tokens, "scores", lp, flush=True)
            result = reused, (tokens, lp)
        elif tag == 0xfffffffb:
            t, logp, m = read("<IfI")
            lp.append((t, logp, [read("<If") for _ in range(m)]))
        elif tag == 0xfffffff8:
            read("<III")
        elif tag == 0xfffffffe:
            raise RuntimeError(f.read(read("<I")[0]))
        elif rid == 3:
            lane.append(tag)
        else:
            tokens.append(tag)
    assert result is not None and (not pool or lane)
    return result


if __name__ == "__main__":
    # python tests/qwen_cache.py W4_PACK E8_PACK (same model dimensions)
    a, b = map(Path, sys.argv[1:])
    with tempfile.TemporaryDirectory() as root:
        # Redirect the engine tree so default-mode tests cannot touch a live cache.
        tree = Path(root) / "tree"
        tree.mkdir()
        (tree / "engine").symlink_to(Path("engine").resolve())
        default = tree / "pcache_q4"
        run("disabled", a, "0", 4096, tree=tree)
        assert not default.exists()
        run("below threshold", a, None, 4095, tree=tree)
        assert not list(default.glob("dankattn.q4p/*.q4p"))
        run("default save", a, None, 4096, tree=tree)
        saved, = (default / "dankattn.q4p").glob("*.q4p")
        stamp = saved.stat().st_mtime_ns
        assert run("disabled with snapshot", a, "0", 4097, tree=tree)[0] == 0
        assert saved.stat().st_mtime_ns == stamp
        baseline = run("resident W4", a, "0", 4097, warm=True, tree=tree)
        assert baseline[0] == 4096
        # Restoring also saves 4097 tokens and prunes the shorter prefix.
        # Give both policies the same eligible 4096-token snapshot.
        split_cache = Path(root) / "tile-splits"
        shutil.copytree(default, split_cache)
        assert run("default restore", a, None, 4097, tree=tree) == baseline
        # Switching split policy changes the floating-point reduction order.
        # A different result is possible, but reusing the old state is always wrong.
        assert run("changed tile splits", a, split_cache, 4097, tree=tree, tile_splits=True)[0] == 0
        cache = os.path.join(root, "shared")
        cold, reference = run("fresh", b, "0", 4097)
        assert cold == 0
        run("W4 save", a, cache, 4096)
        assert list(Path(cache).glob("dankattn.q4p/*.q4p")), "no prefix saved"
        # Switch between packs in the same directory and then replace one
        # mapped shard at the same path. Use APFS clonefile to avoid a full copy.
        alias = Path(root) / "pack"
        alias.mkdir()
        for f in b.iterdir():
            (alias / f.name).symlink_to(f.resolve())
        reused, lp = run("different weights", alias, cache, 4097)
        assert reused == 0 and lp == reference
        reused, resident = run("resident", alias, "0", 4097, warm=True)
        assert reused == 4096
        same = os.path.join(root, "same")
        run("E8 save", alias, same, 4096)
        replacement = os.path.join(root, "replacement")
        shutil.copytree(same, replacement)  # keep a 4096-token candidate before LRU pruning
        reused, lp = run("same weights", alias, same, 4097)
        assert reused == 4096 and lp == resident
        for case in ("concurrent", "truncated", "corrupted"):
            copy = Path(root) / case
            shutil.copytree(replacement, copy)
            snapshot, = (copy / "dankattn.q4p").glob("*.q4p")
            assert snapshot.stat().st_mode & 0o077 == 0
            if case == "truncated":
                os.truncate(snapshot, snapshot.stat().st_size - 1)
            elif case == "corrupted":
                with snapshot.open("r+b") as f:
                    f.seek(-16, 2)
                    damaged = f.read(1)[0] ^ 1
                    f.seek(-1, 1)
                    f.write(bytes([damaged]))
            result = run(case, alias, copy, 4097, pool=True)
            assert result == ((4096, resident) if case == "concurrent" else (0, reference))
        shard = json.loads((b / "manifest.json").read_text())["files"][0]
        (alias / shard).unlink()
        subprocess.run(["cp", "-c", str(b / shard), str(alias / shard)], check=True)
        reused, lp = run("replaced shard", alias, replacement, 4097)
        assert reused == 0 and lp == reference
