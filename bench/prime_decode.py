"""Compare single-stream Qwen4 decode over the binary serving protocol."""
import argparse
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import time


def words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def read(pipe, fmt):
    size = struct.calcsize("<" + fmt)
    return struct.unpack("<" + fmt, pipe.read(size))


def request(proc, rid, prompt, temperature, count):
    # Zero flags disables speculation. Measure first to last token, excluding prefill.
    packet = words(0x5355504F, rid, len(prompt) // 4) + prompt + words(count, 0, 0)
    proc.stdin.write(packet + struct.pack("<ffIQ", temperature, .95, 20, 42))
    proc.stdin.flush()
    tokens = []
    while True:
        reply, token = read(proc.stdout, "II")
        if reply != rid:
            raise ValueError(f"unexpected request id {reply}")
        if token == 0xFFFFFFFF:
            _, _, generated, rounds, *_ = read(proc.stdout, "6I2f")
            if generated != count or len(tokens) != count or rounds != count - 1:
                raise ValueError(f"expected {count} tokens in {count - 1} rounds, got {generated} in {rounds}")
            return tokens, end - start
        if token == 0xFFFFFFF8:
            read(proc.stdout, "3I")
            continue
        if token >= 0xFFFFFF00:
            raise ValueError(f"unexpected response {token:#x}")
        end = time.perf_counter()
        if not tokens:
            start = end
        tokens.append(token)


def measure(engine, pack, enabled):
    data = (Path(__file__).resolve().parents[1] / "tests/data/ids8k.bin").read_bytes()
    env = dict(os.environ, DANKATTN_MM_ONE=str(enabled), DANKATTN_KV8="1",
               DANKATTN_WARM="0", DANKATTN_PCACHE="0", DANKATTN_SLOT_KEEP="0",
               DANKATTN_POOL="0", DANKATTN_LANES="0", DANKATTN_SLOTS="1")
    proc = subprocess.Popen([engine, pack, "serve", "8192"], env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    outputs = []
    seconds = {0: 0., 1: 0.}
    try:
        if read(proc.stdout, "II") != (0, 0xFFFFFFFD):
            raise ValueError("engine did not become ready")
        for rid, temp in enumerate([0, 0, 1, 1, 0, 1, 0], 1):
            tokens, elapsed = request(proc, rid, data[(rid - 1) * 4096:rid * 4096],
                                      temp, 64 if rid == 1 else 320)
            outputs.append(tokens)
            if rid == 1:
                continue
            seconds[temp] += elapsed
            digest = hashlib.sha256(words(*tokens)).hexdigest()
            print(f"one={enabled} request={rid} T={temp} tok/s={319 / elapsed:.2f} sha256={digest}", flush=True)
    finally:
        proc.stdin.close()
        proc.wait(timeout=30)
    if proc.returncode:
        raise RuntimeError(f"engine exited with status {proc.returncode}")
    for temp, duration in seconds.items():
        print(f"one={enabled} T={temp} aggregate={957 / duration:.2f} tok/s", flush=True)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack")
    parser.add_argument("--engine", default="build/dankattn")
    parser.add_argument("--baseline", help="optional separate reference binary")
    args = parser.parse_args()
    old = measure(args.baseline or args.engine, args.pack, 0)
    new = measure(args.engine, args.pack, 1)
    if old != new:
        raise SystemExit("FAIL: generated token IDs changed")
    print("PASS: identical token IDs on all requests")
