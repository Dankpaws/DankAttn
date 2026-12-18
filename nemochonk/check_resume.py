"""Exercise real OPUS requests and check the reported prompt reuse boundary."""
import json
import os
import signal
import struct
import subprocess
import sys

from check_spec import run


def check(binary, pack, enabled):
    env = dict(os.environ, DANKATTN_NC_RESUME=str(int(enabled)))
    with subprocess.Popen([binary, pack, "serve"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, env=env) as worker:
        try:
            if worker.stdout.read(8) != struct.pack("<II", 0, 0xFFFFFFFD):
                raise RuntimeError("worker startup failed")
            prefix = list(range(1000, 9192))
            extended = prefix + list(range(5000, 5275))
            changed = extended.copy()
            changed[10] += 1
            cases = [
                ("warmup", prefix[:32], False, 0),
                ("prefix", prefix, True, 0),
                ("append", extended, True, 8192),
                ("replace", extended + [1234], True, 8467),
                ("edit", changed + [1234, 2345], True, 0),
                ("retry", changed + [1234, 2345], True, 0),
                ("shorter", prefix[:16], True, 0),
                ("mode", prefix[:17], False, 0),
                ("ar", prefix[:18], False, 17),
            ]
            for rid, (name, ids, spec, expected) in enumerate(cases, 1):
                stats = dict(case=name, enabled=enabled)
                tokens, scores = run(worker, ids, rid, spec, stats=stats)
                print(json.dumps(stats), flush=True)
                if (stats["prompt"] != len(ids) or not tokens or not scores
                        or stats["reused"] != (expected if enabled else 0)):
                    raise RuntimeError(f"unexpected result for {name}")
        finally:
            worker.terminate()


if __name__ == "__main__":
    signal.alarm(300)
    for enabled in (False, True):
        check(*sys.argv[1:], enabled)
