"""Opt-in Metal regression. Run on an idle host with a Qwen4 pack and raw uint32 IDs."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile


def check(engine, pack, ids, full):
    def run(mode, cap, init, *args):
        env = dict(os.environ, DANKATTN_KV8="1", DANKATTN_DRAFTER="dflash2",
                   DANKATTN_CLI_CAP=str(cap), DANKATTN_LAZY_KV=str(int(bool(init))),
                   DANKATTN_KV_INIT_CAP=str(init or cap), TMPDIR=tmp)
        proc = subprocess.run([engine, pack, mode, ids, *map(str, args)], env=env,
                              capture_output=True, text=True, timeout=240)
        growth = re.findall(r"lazy KV grew (\d+) -> (\d+)", proc.stderr)
        print(pack.name, mode, init, growth, proc.stdout.strip(), flush=True)
        if proc.returncode or "DFlash2 overlay loaded" not in proc.stderr:
            raise RuntimeError(proc.stderr[-1500:])
        expected = []
        while init and init < cap:
            expected.append((str(init), str(min(2 * init, cap))))
            init = min(2 * init, cap)
        if growth != expected:
            raise AssertionError((growth, expected))
        return proc.stdout

    with tempfile.TemporaryDirectory() as tmp:
        # Save just below 4096, extend past it, evict, restore and replay
        # against the uninterrupted continuation in the same process.
        replay = run("pcachetest", 8192, 2048, 4032, 32, 1)
        if "BIT-IDENTICAL" not in replay or "PARTIAL REUSE" in replay:
            raise AssertionError(replay)
        for edge in ([262144, 524288] if full else [8192]):
            hashes = []
            for initial in (0, min(edge, 262144)):
                # Two single rows reach the boundary. The next four cross it.
                out = run("qsatest", 2 * edge, initial, edge - 2)
                digest = re.search(r"hash ([0-9a-f]{16})", out)
                if not digest:
                    raise AssertionError(out)
                hashes.append(digest[1])
            if hashes[0] != hashes[1]:
                raise AssertionError((edge, hashes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("ids", type=Path)
    parser.add_argument("--full", action="store_true", help="test 256K and 512K boundaries with 524350+ IDs")
    args = parser.parse_args()
    if args.ids.stat().st_size < 4 * ((524288 if args.full else 8192) + 62):
        parser.error("insufficient token IDs")
    check(args.engine.resolve(), args.pack, args.ids, args.full)
