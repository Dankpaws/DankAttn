"""Mac only. Run three independent serve processes using an RC1 environment."""
import argparse
import json
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import tempfile
import time


def run(args, env, prompt, mode):
    n = len(prompt)
    packet = (struct.pack("<4sII", b"OPUS", 1, n) + struct.pack(f"<{n}I", *prompt)
              + struct.pack("<IIIffIQ", 32, 1, 0, 0., 1., 0, 42))
    with tempfile.TemporaryFile() as log, subprocess.Popen(
        [args.engine, args.pack, "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=log, env=dict(env, HY4_SSD_PCACHE=str(int(mode != "off"))),
    ) as worker:
        try:
            if worker.stdout.read(8) != struct.pack("<II", 0, 0xfffffffd):
                raise RuntimeError("no READY")
            start = time.monotonic()
            worker.stdin.write(packet)
            worker.stdin.flush()
            tokens = []
            while True:
                rid, word = struct.unpack("<II", worker.stdout.read(8))
                if rid != 1:
                    raise RuntimeError(f"unexpected request {rid}")
                if word == 0xffffffff:
                    reused, count, generated, *rest = struct.unpack("<6I2f", worker.stdout.read(32))
                    break
                if word >= 0xfffffff0:
                    raise RuntimeError(f"unexpected control {word:x}")
                if not tokens:
                    ttft = time.monotonic() - start
                tokens.append(word)
            worker.stdin.close()
            if worker.wait(timeout=120) or not tokens or count != n or generated < 1:
                raise RuntimeError("worker failed or returned no tokens")
            log.seek(0)
            trace = log.read()
            digest, = re.findall(rb"FP32 prompt SHA256 ([0-9a-f]{64})", trace)
            if reused != (n if mode == "restart" else 0):
                raise RuntimeError(f"unexpected reuse {reused}")
            print(mode, "reused", reused, "TTFT ms", round(ttft * 1000, 1), digest.decode())
            return tokens, digest
        except BaseException:
            worker.kill()
            log.seek(0)
            print(log.read().decode(errors="replace")[-3000:])
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path, help="rc1-served.json")
    parser.add_argument("pack")
    parser.add_argument("--engine", default="build/dankattn-hy4")
    parser.add_argument("--tokens", type=int, default=35000)
    args = parser.parse_args()
    env = {**os.environ, **json.loads(args.profile.read_text())["env"]}
    rng = random.Random(41)
    ids = [rng.randrange(1000, 20000) for _ in range(args.tokens)]
    with tempfile.TemporaryDirectory(dir=env["HY4_KV_PAGER_DIR"]) as root:
        env.update(DANKATTN_PCACHE="0", HY4_PCACHE="0", HY4_SSD_PCACHE_DIR=root,
                   HY4_SSD_PCACHE_VERIFY="1")
        off, cold, warm = [run(args, env, ids, mode) for mode in ("off", "cold", "restart")]
        if off != cold or cold != warm:
            raise SystemExit("FP32 prompt logits or generated tokens differ")
        print("Exact restart replay passed")
