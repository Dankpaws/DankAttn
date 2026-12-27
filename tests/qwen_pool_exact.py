"""Run against a built Qwen engine and pack. No HTTP service or tokenizer required."""
import argparse
import hashlib
import os
from pathlib import Path
import signal
import struct
import subprocess
import time


def words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def request(rid, i, flags, temp=1., minimum=0., k=20, n=32, unrestricted=False):
    ids = [1200 + i * 80 + j for j in range(64)]
    packet = words(0x5355504F, rid, len(ids), *ids, n, flags, 0)
    packet += struct.pack("<ffIQ", temp, .95, k, 42 + i)
    if flags & 2:
        packet += words(55, 4, i)
    if flags & 4:
        packet += words(3, 900, 2, 901, 900)
    if flags & 16:
        packet += struct.pack("<f", minimum)
    if flags & 128:
        packet += words(2)
    if flags & 256:
        packet += struct.pack("<fffI", .15, .2, 1.1, 0)
    if flags & 64:
        mask = words(0x4B4D504F, rid, 0) if unrestricted else words(0x4B4D504F, rid, 4, 110, 111, 112, 113)
        packet += mask + words(0x4646504F, rid, 2, 400, 401) + mask * (n - 3)
    return packet


def run(args, pool, cases):
    env = dict(os.environ, DANKATTN_POOL=str(int(pool)), DANKATTN_LANES="4" if pool else "0",
               DANKATTN_SLOT_KEEP="0", DANKATTN_SLOT_PROTECT_S="999999", DANKATTN_WARM="0", DANKATTN_PCACHE="0")
    proc = subprocess.Popen([args.engine, args.pack, "serve", "8192"], env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def read(fmt):
        return struct.unpack("<" + fmt, proc.stdout.read(struct.calcsize("<" + fmt)))

    try:
        assert read("II") == (0, 0xFFFFFFFD)
        for batch, rows in enumerate(cases):
            ids = [batch * 10 + j + 1 for j in range(len(rows))]
            results = {rid: [[], [], None] for rid in ids}
            start = time.monotonic()
            proc.stdin.write(b"".join(request(rid, *row) for rid, row in zip(ids, rows)))
            proc.stdin.flush()
            left = len(ids)
            ends = []
            while left:
                rid, t = read("II")
                tokens, lps, _ = results[rid]
                if t == 0xFFFFFFFF:
                    read("6I2f")
                    ends.append(time.monotonic() - start)
                    left -= 1
                elif t == 0xFFFFFFFE:
                    results[rid][2] = proc.stdout.read(read("I")[0]).decode()
                    left -= 1
                elif t == 0xFFFFFFFB:
                    token, lp, count = read("IfI")
                    lps.append((token, lp, proc.stdout.read(count * 8)))
                elif t == 0xFFFFFFF8:
                    read("3I")
                else:
                    assert t < 0xFFFFFF00, hex(t)
                    tokens.append(t)
            if ends:
                digest = hashlib.sha256(b"".join(words(*r[0]) for r in results.values())).hexdigest()
                print(f"pool={pool} batch={batch} mean={sum(ends)/len(ends):.4f}s last={max(ends):.4f}s "
                      f"tok/s={sum(len(r[0]) for r in results.values()) / max(ends):.1f} sha256={digest}", flush=True)
            yield list(results.values())
    finally:
        proc.stdin.close()
        if proc.wait(timeout=30):
            raise RuntimeError("engine exited unsuccessfully")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--bench", action="store_true", help="compare four full-sampler lanes across builds")
    args = parser.parse_args()
    signal.alarm(600)
    if args.bench:
        rows = [(0, 64), (1, 192), (2, 256), (3, 256)]
        results = list(run(args, True, [rows] * 5))
        assert all(batch == results[0] for batch in results)
        assert all(len(t) == 32 and not error for t, _, error in results[0])
        return
    rows = [(0, 64), (1, 128), (2, 256), (3, 16, 1., .25)]
    solo = list(run(args, False, [[r] for r in rows] + [
        [(3, 0, 0.)], [(3, 16, 1., 1.)], [(3, 144, 1., .25)], [(3, 17, 1., .25)], [(3, 145, 1., .25)]]))
    ref = [s[0] for s in solo[:4]]
    assert all(len(tokens) == 32 and not err for tokens, _, err in ref)
    assert ref[0][0][1:3] == [400, 401] and len(ref[1][1]) == 32
    assert solo[4][0][0] == solo[5][0][0], "min_p=1 differs from greedy"
    assert solo[6][0][0] == solo[7][0][0] == solo[8][0][0] == ref[3][0], "min_p differs with logprobs/spec"
    grouped = [(i, flags | 2, *rest) for i, flags, *rest in rows]
    budgets = [(i, flags | 2 | 4, 1., 0., 20, 8) for i, flags in enumerate((0, 128, 256, 384))]
    duplicates = [budgets[0]] * 4
    *batches, forced, refused = list(run(args, True, [rows, rows, rows, grouped, budgets, duplicates]))
    for i, (tokens, lps, err) in enumerate(forced):
        assert not err and tokens[3:5] == [901, 900], (i, tokens, err)
        if i in (1, 3):
            assert [lp[0] for lp in lps] == tokens
    assert all(error and "duplicate" in error and not tokens for tokens, _, error in refused)
    for results in batches:
        for j, (a, b) in enumerate(zip(results, ref)):
            if a != b:
                print("lane", j, "tokens", a[0], b[0], "lp count", len(a[1]), len(b[1]))
        assert results == ref, "joint and solo token/logprob mismatch"
    # Every lane jumps while later rows are still pending. The first and
    # last rows alternate as the driver across the two batch orders.
    empty = [(i, 64, t, 0., 20, 8, True) for i, t in enumerate((0., 1., 0., 1.5))]
    reference = [result[0] for result in run(args, False, [[r] for r in empty])]
    assert all(not err and len(t) == 8 and t[1:3] == [400, 401] for t, _, err in reference)
    grouped = [(i, flags | 2, *rest) for i, flags, *rest in empty]
    for result, expected in zip(run(args, True, [grouped, grouped[::-1]]), (reference, reference[::-1])):
        assert result == expected, ("unrestricted joint and solo mismatch", result, expected)
    print("PASS")


if __name__ == "__main__":
    main()
