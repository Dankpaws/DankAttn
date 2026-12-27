"""Compare seeded Qwen4 and DFlash2 across delayed and mixed mask transitions.

Run python3 tests/qwen_constrained.py ENGINE PACK with a DFlash2 pack.
"""
import os
import signal
import struct
import subprocess
import sys
import time

from qwen_pool_exact import words


def mask(allowed):
    return words(len(allowed), *allowed)


def drive(proc, rid, seed, temp, spec, transition, delayed=False):
    # A two-way restriction keeps the real sampler active after the switch.
    def allowed(i):
        return (401, 402) if i >= transition else ()

    def send(data):
        proc.stdin.write(data)
        proc.stdin.flush()

    def read(fmt):
        return struct.unpack("<" + fmt, proc.stdout.read(struct.calcsize("<" + fmt)))

    limit = 6
    prompt = list(range(1200, 1264))
    header = b"OPUS" + words(rid, len(prompt), *prompt, limit, 64 | int(spec), 0)
    packet = header + struct.pack("<ffIQ", temp, 1., 20, seed)
    control = b"OPMK" + words(rid)
    send(packet + b"".join(control + mask(allowed(i)) for i in range(1 if spec or delayed else limit)))
    answer = []
    skip = probes = 0
    while True:
        who, tag = read("II")
        assert who == rid
        if tag == 0xFFFFFFFF:
            metrics = read("6I2f")
            assert metrics[1] == len(prompt) and len(answer) == limit, (metrics, answer)
            return answer, probes
        if tag == 0xFFFFFFFE:
            raise RuntimeError(proc.stdout.read(read("I")[0]).decode())
        if tag == 0xFFFFFFFA:
            drafts = read(f"{read('I')[0]}I")
            probes += 1
            pieces = []
            for i, token in enumerate(drafts):
                prior = allowed(len(answer) + i)
                if prior and token not in prior:
                    break
                pieces.append(mask(allowed(len(answer) + i + 1)))
            send(b"OPSM" + words(rid, len(pieces)) + b"".join(pieces))
            continue
        if tag == 0xFFFFFFF9:
            skip += read("I")[0]
            continue
        assert tag < 0xFFFFFF00, hex(tag)
        legal = allowed(len(answer))
        assert not legal or tag in legal, (answer, tag, legal)
        answer.append(tag)
        if skip:
            skip -= 1
        elif len(answer) < limit and (spec or delayed):
            if delayed:
                time.sleep(.05)
            send(control + mask(allowed(len(answer))))


def check(engine, pack, fuse):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DANKATTN_", "_DANKATTN_"))}
    env.update(DANKATTN_LANES="0", DANKATTN_POOL="0", DANKATTN_WARM="0", DANKATTN_KV8="1",
               DANKATTN_SPEC_CONSTRAINED="1", DANKATTN_TOL="0", DANKATTN_PCACHE="0",
               DANKATTN_CONSTRAINED_FUSE=str(fuse))
    with subprocess.Popen([engine, pack, "serve", "8192"], env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            assert proc.stdout.read(8) == words(0, 0xFFFFFFFD)
            cases = [(1, 0., 8), (1, 0., 1)] + [(s, 1.7, t) for s in range(1, 5) for t in (1, 3, 8)]
            probes = 0
            for i, (seed, temp, transition) in enumerate(cases):
                rid = 1 + 3 * i
                exact, _ = drive(proc, rid, seed, temp, False, transition)
                spec, count = drive(proc, rid + 1, seed, temp, True, transition)
                probes += count
                assert exact == spec, (fuse, seed, temp, transition, exact, spec)
                if transition == 3:
                    late, _ = drive(proc, rid + 2, seed, temp, False, transition, delayed=True)
                    assert exact == late, (fuse, seed, exact, late)
            assert probes, "no speculative probe observed"
            print(f"PASS fuse={fuse} {len(cases)} sequences, {probes} speculative probes")
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                raise
        assert proc.returncode == 0


if __name__ == "__main__":
    signal.alarm(300)
    for active in (0, 1):
        check(*sys.argv[1:], active)
