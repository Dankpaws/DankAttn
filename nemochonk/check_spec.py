"""Exercise the real NemoChonk sampler and incremental mask protocol in one worker."""
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys


def run(worker, ids, rid, spec, controls=None, *, stats=None):
    def read(fmt):
        return struct.unpack(fmt, worker.stdout.read(struct.calcsize(fmt)))

    def send(data):
        worker.stdin.write(data)
        worker.stdin.flush()

    def control(pos):
        jump, tokens = controls[pos]
        tag = b"OPFF" if jump else b"OPMK"
        send(struct.pack(f"<4sII{len(tokens)}I", tag, rid, len(tokens), *tokens))
        return pos + (len(tokens) if jump else 1)

    flags = int(spec) | 128 | (64 if controls else 0)
    count = len(controls) if controls else 48
    send(struct.pack(f"<4sII{len(ids)}IIIIffIQI", b"OPUS", rid, len(ids), *ids,
                     count, flags, 0, 0.75, 0.95, 32, 74092, 3))
    boundary = control(0) if controls else count
    tokens, scores = [], []
    while True:
        owner, tag = read("<II")
        if owner != rid:
            raise RuntimeError("unexpected response ID")
        if tag == 0xFFFFFFFF:
            reused, prompt, generated, rounds, accepted, _, prefill, wall = read("<6I2f")
            if stats is not None:
                stats.update(reused=reused, prompt=prompt, prefill_ms=prefill, wall_ms=wall)
            if generated != len(tokens) or (spec and not rounds):
                raise RuntimeError(f"unexpected statistics {generated=} {rounds=}")
            print(f"{rid=} {generated=} {rounds=} {accepted=}")
            return tokens, scores
        if tag == 0xFFFFFFFE:
            raise RuntimeError(worker.stdout.read(read("<I")[0]))
        if tag == 0xFFFFFFFB:
            token, lp, n = read("<IfI")
            scores.append((token, lp, worker.stdout.read(8*n)))
            continue
        tokens.append(tag)
        if controls and len(tokens) == boundary and boundary < count:
            boundary = control(boundary)


def main(binary, pack, prompt, greedy):
    ids = json.loads(Path(prompt).read_text())
    if isinstance(ids, dict):
        ids = ids["tokens"]
    expected = list(map(int, Path(greedy).read_text().split()))
    if len(expected) < 16:
        raise ValueError("need at least 16 greedy tokens")
    controls = [(False, [t]) for t in expected[:16]]
    controls[2] = (True, expected[2:5])
    controls[9] = (False, [1001, 1002, 1003])
    env = dict(os.environ, DANKATTN_NC_CONSTRAINED="1", DANKATTN_NC_ADAPTIVE="1")
    env.pop("DANKATTN_MTP_DEPTH", None)
    with subprocess.Popen([binary, pack, "serve"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, env=env) as worker:
        try:
            if worker.stdout.read(8) != struct.pack("<II", 0, 0xFFFFFFFD):
                raise RuntimeError("worker startup failed")
            for i, masks in enumerate([None, controls]):
                ref = run(worker, ids, 2*i+1, False, masks)
                trial = run(worker, ids, 2*i+2, True, masks)
                if ref != trial or not ref[1]:
                    raise RuntimeError("speculative tokens or logprobs differ from AR")
                if masks and (len(ref[0]) != len(masks) or ref[0][:9] != expected[:9]
                              or ref[0][9] not in controls[9][1] or ref[0][10:] != expected[10:16]):
                    raise RuntimeError("mask or jump ignored")
        finally:
            worker.terminate()
    print("sampled and constrained parity PASS")


if __name__ == "__main__":
    signal.alarm(180)
    main(*sys.argv[1:])
