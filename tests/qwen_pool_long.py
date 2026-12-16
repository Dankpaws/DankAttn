"""Targeted Qwen4 pool regression and paired latency check. Run on an idle Mac.
python3 tests/qwen_pool_long.py --pack /path/to/pack --base /path/to/base/build/dankattn
No network, downloaded prompt data, tokenizer or SSD snapshots required.
"""
import argparse
import json
import os
import random
import signal
import struct
import subprocess
import time
from hashlib import sha256
from pathlib import Path

END = 0xFFFFFFFF
READY = 0xFFFFFFFD
REQUEST = 0x5355504F
CANCEL = 0x5843504F


def words(*vals):
    return struct.pack(f"<{len(vals)}I", *vals)


def prompt(seed, count):
    rng = random.Random(seed)
    return [rng.randrange(1000, 50000) for _ in range(count)]


class Engine:
    def __init__(self, binary, args, borrow):
        self.capture = getattr(args, "record_arrivals", False)
        self.temp = args.temperature
        env = {k: v for k, v in os.environ.items() if not k.startswith(("DANKATTN_", "OPUS_"))}
        env.update(DANKATTN_KV8="1", DANKATTN_PCACHE="0", DANKATTN_CKPT_KEEP="4",
                   DANKATTN_CKPT_FAR="16384", DANKATTN_POOL="1", DANKATTN_LANES=str(args.lanes),
                   DANKATTN_LANE_CAP="32768", DANKATTN_LANE_BORROW=str(int(borrow)))
        self.proc = subprocess.Popen([binary, args.pack, "serve", str(args.cap)], env=env,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.rows = {}
        self.time = {}
        self.pending = set()
        try:
            assert self.read("2I") == (0, READY)
        except BaseException:
            self.close()
            raise

    def close(self):
        try:
            self.proc.stdin.close()
            rc = self.proc.wait(timeout=30)
            if rc:
                raise RuntimeError(f"engine exited {rc}")
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait()

    def read(self, fmt):
        size = struct.calcsize("<" + fmt)
        signal.alarm(300)
        try:
            buf = self.proc.stdout.read(size)
        finally:
            signal.alarm(0)
        if len(buf) != size:
            raise RuntimeError(f"short engine reply, return code {self.proc.poll()}")
        return struct.unpack("<" + fmt, buf)

    def send(self, rid, ids, limit=96, flags=9, group=()):
        assert rid not in self.rows
        packet = words(REQUEST, rid, len(ids), *ids, limit, flags, 0)
        packet += struct.pack("<ffIQ", self.temp, .95, 20, 12345 + rid % 100)
        packet += words(*group)
        self.rows[rid] = {"prompt": len(ids), "tokens": []}
        if self.capture:
            self.rows[rid].update(prompt_sha256=sha256(words(*ids)).hexdigest(), arrival_ms=[])
        self.pending.add(rid)
        self.time[rid] = time.monotonic()
        self.proc.stdin.write(packet)
        self.proc.stdin.flush()

    def cancel(self, rid):
        self.proc.stdin.write(words(CANCEL, rid))
        self.proc.stdin.flush()

    def next(self):
        rid, t = self.read("2I")
        assert rid in self.pending, (rid, t)
        row = self.rows[rid]
        elapsed = round(time.monotonic() - self.time[rid], 4)
        if t == END:
            reused, n, gen, rounds, accepted, flags, pre, _wall = self.read("6I2f")
            assert n == row["prompt"] or gen == 0
            self.pending.remove(rid)
            row.update(reused=reused, gen=gen, rounds=rounds, accepted=accepted,
                       length=bool(flags & 1), prefill_ms=round(pre, 1), elapsed=elapsed)
            print("end", rid, {k: v for k, v in row.items() if k not in ("tokens", "arrival_ms")}, flush=True)
        elif t == 0xFFFFFFFE:
            raise RuntimeError(self.proc.stdout.read(self.read("I")[0]).decode())
        elif t == 0xFFFFFFF8:
            self.read("3I")
        else:
            assert t < 0xFFFFFF00
            row.setdefault("first", elapsed)
            row["gap"] = max(row.get("gap", 0), round(elapsed - row.get("last", elapsed), 4))
            row["last"] = elapsed
            if self.capture:
                row["arrival_ms"].append(round(elapsed * 1000, 1))
            row["tokens"].append(t)
        return rid, t

    def drain(self):
        while self.pending:
            self.next()


def conversations(args):
    if args.text:
        buf = Path(__file__).with_name("data").joinpath("ids_long.bin").read_bytes()
        ids = list(struct.unpack(f"<{len(buf) // 4}I", buf))
        def segment(i, n):
            start = 6491 * i
            return (ids * ((start + n) // len(ids) + 1))[start:start + n]
    else:
        segment = prompt
    return {i: segment(i, n) for i, n in enumerate([args.lead, *args.workers], 1)}


def follow(ids, row, i):
    tail = prompt(17, 29) if i == 1 else prompt(i + 10, 37)
    return ids + row["tokens"] + tail


def edit(ids, i):
    # Replace more than the scheduler's 256-token extension allowance.
    return ids[:-384] + prompt(80 + i, 410)


def branch_floor(ids):
    # A standalone prefill saves at tile ends, up to 4096 rows apart.
    return (len(ids) - 384) // 4096 * 4096


def edges(e, args, borrow):
    # Mix both K/V scale strides in one batch.
    for i, n in enumerate((2400, 35013, 4223, 34129), 9):
        e.send(i, prompt(i, n), 128)
    e.drain()
    # Full budget on a short prompt. Reclaim while it is still active,
    # write into the former loan and queue a later prompt behind it.
    e.send(13, prompt(28, 5217), 32768)
    while not e.rows[13]["tokens"]:
        e.next()
    e.send(14, prompt(29, args.cap // 4 + 4096), args.cap)
    e.send(15, prompt(15, 35040), 96)
    e.cancel(13)
    while not e.rows[14]["tokens"]:
        e.next()
    e.cancel(14)
    e.drain()
    # Lend again after the slot shrinks. Exercise an explicit group too.
    for i, n in enumerate((38272, 2222), 16):
        e.send(i, prompt(i, n), 96)
    e.drain()
    for j in range(args.lanes):
        e.send(18 + j, prompt(20, 2288) + prompt(25 + j, 16), 48, 11, (200, args.lanes, j))
    e.drain()
    # All wide lanes occupied, one more long worker waiting. Short work
    # must still run. Cancellation of a later prefill must also be prompt.
    if borrow:
        for i in range(26, 30):
            e.send(i, prompt(50 + i, 35200))
    e.send(30, prompt(50, 222))
    if borrow:
        while not e.rows[30]["tokens"]:
            e.next()
        e.cancel(28)
        while 28 in e.pending:
            e.next()
        assert not any(e.rows[i]["tokens"] for i in range(26, 30))
        for i in (26, 27, 29):
            e.cancel(i)
    e.drain()
    if borrow:
        for i in range(26, 30):
            assert not e.rows.pop(i)["tokens"]


def run(binary, args, borrow, control=False):
    e = Engine(binary, args, borrow)
    try:
        rows = e.rows
        ids = conversations(args)
        if args.stale:
            # An unrelated chat still has slot protection when the new
            # lead arrives. Three workers must not evict the new lead.
            e.send(90, prompt(90, 35011), 32)
            e.drain()
        e.send(1, ids[1], 32)
        e.drain()
        main = follow(ids[1], rows[1], 1)
        start = time.monotonic()
        for i in (2, 3, 4):
            e.send(i, ids[i], args.tokens)
        while e.pending and not any(len(rows[i]["tokens"]) >= 4 for i in (2, 3, 4)):
            e.next()
        assert e.pending, "workers finished before the interruption"
        e.send(5, main, 32)
        e.drain()
        duration = round(time.monotonic() - start, 4)
        for i in (2, 3, 4):
            e.send(i + 4, follow(ids[i], rows[i], i), 64)
        e.drain()
        if borrow:
            for i in (1, 2, 3, 4):
                assert rows[i + 4]["reused"] >= rows[i]["prompt"], ("lost conversation", i)
        if args.edges:
            for i in (2, 4, 3):
                e.send(30 + i, edit(ids[i], i), 32)
            e.drain()
            if borrow:
                for i in (2, 3, 4):
                    assert rows[30 + i]["reused"] >= branch_floor(ids[i]), ("lost branch", i)
            edges(e, args, borrow)
        if control:
            # Replaying an evicted history can use prefill instead of decode
            # for the prior answer. Compare each retained turn to the original
            # engine running that same conversation alone with the same seed.
            for i, head in ids.items():
                e.send(100 + i, head, 32 if i == 1 else args.tokens)
                e.drain()
                e.send(104 + i, follow(head, rows[100 + i], i), 32 if i == 1 else 64)
                e.drain()
                assert rows[104 + i]["reused"] >= len(head), ("control evicted", i)
                if args.edges and i > 1:
                    e.send(130 + i, edit(head, i), 32)
                    e.drain()
                    assert rows[130 + i]["reused"] >= branch_floor(head), ("control lost branch", i)
        for i, row in rows.items():
            tokens = row.pop("tokens")
            # Cancellation is asynchronous. Only the first token is guaranteed.
            if i in (13, 14):
                tokens = tokens[:1]
            assert tokens, i
            row["sha256"] = sha256(words(*tokens)).hexdigest()
        return {"seconds": duration, "requests": rows}
    finally:
        e.close()


def timeout(signum, frame):
    raise TimeoutError("no engine packet for five minutes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="build/dankattn")
    ap.add_argument("--pack", required=True)
    ap.add_argument("--base")
    ap.add_argument("--cap", type=int, default=1048576)
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--lead", type=int, default=40013)
    ap.add_argument("--workers", type=int, nargs=3, default=[35011, 38413, 41903])
    ap.add_argument("--temperature", type=float, default=.7)
    ap.add_argument("--text", action="store_true")
    ap.add_argument("--edges", action="store_true")
    ap.add_argument("--stale", action="store_true")
    ap.add_argument("--opt-out", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--record-arrivals", action="store_true",
                    help="include delivery times and prompt hashes for check_stream_gaps.py")
    args = ap.parse_args()
    if args.record_arrivals and not args.out:
        ap.error("--record-arrivals requires --out")
    if args.edges and args.lanes != 8:
        ap.error("--edges exercises exactly eight lanes")
    signal.signal(signal.SIGALRM, timeout)
    res = {}
    if args.record_arrivals:
        res["workload"] = dict(cap=args.cap, lanes=args.lanes, temperature=args.temperature,
                               tokens=args.tokens, borrow=not args.opt_out, edges=args.edges,
                               stale=args.stale, manifest=sha256((Path(args.pack) / "manifest.json").read_bytes()).hexdigest())
    if args.base:
        res["base"] = run(args.base, args, False, control=not args.opt_out)
    res["candidate"] = run(args.engine, args, not args.opt_out)
    if args.base:
        base, actual = (res[k]["requests"] for k in ("base", "candidate"))
        diff = [i for i, row in actual.items() if base[i]["sha256"] != row["sha256"]]
        bad = [i for i, row in actual.items() if base.get(i + 100, base[i])["sha256"] != row["sha256"]]
        print("replay differences", diff, "control differences", bad)
        res.update(replay_diff=diff, control_diff=bad)
    if args.out:
        args.out.write_text(json.dumps(res, indent=2) + "\n")
    if args.base:
        assert not bad, ("different replies", bad)
    print("QWEN LONG POOL PASSED", flush=True)


if __name__ == "__main__":
    main()
