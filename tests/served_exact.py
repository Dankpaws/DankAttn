"""Raw Qwen4 serve-mode check. No HTTP ports, remote services or existing daemons.
DANKATTN_PACK=/path/to/pack python3 tests/served_exact.py
python3 tests/served_exact.py --fixture  # protocol harness only
"""
import argparse
import hashlib
import io
import os
from pathlib import Path
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
IDS = struct.unpack("<300I", (ROOT / "tests/data/ids300.bin").read_bytes())


CASES = 8


def packet(i, spec):
    # Two plain samples followed by min_p, wide top_k and budget cases.
    ids = IDS[i * 23:i * 23 + 96]
    k = 128 if i == 3 else 20
    flags = 8 | int(spec) | (16 if i == 2 else 0) | (4 if i >= 4 else 0)
    if i in (5, 7):
        flags |= 128
    if i == 7:
        flags |= 256
    header = struct.pack("<III", 0x5355504F, i + 1, len(ids))
    payload = struct.pack(f"<{len(ids)}I", *ids)
    tail = struct.pack("<IIIffIQ", 4 if i == 6 else 12, flags, 0, 0.9, 0.95, k, 101 + i)
    if i == 2:
        tail += struct.pack("<f", 0.45)
    if i >= 4:
        # Exercise budget cut and forced tokens, independent of chat templates.
        tail += struct.pack("<IIIII", 3, 900, 2, 901, 900)
    if flags & 128:
        tail += struct.pack("<I", 2)
    if flags & 256:
        tail += struct.pack("<fffI", .15, .2, 1.1, 0)
    return header + payload + tail


def parse(raw, count, fixture):
    f = io.BytesIO(raw)
    def read(fmt):
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))
    if read("<II") != (0, 0xFFFFFFFD):
        raise RuntimeError("missing READY")
    output = {i: [] for i in range(1, count+1)}
    final = {}
    reported = {i: [] for i in output}
    while f.tell() < len(raw):
        rid, tag = read("<II")
        if rid not in output or rid in final:
            raise RuntimeError(f"unexpected request id {rid}")
        if tag == 0xFFFFFFFF:
            reused, prompt, generated, rounds, accepted, flags, pf, wall = read("<6I2f")
            if prompt != 96 or not output[rid] or len(output[rid]) - generated not in (0, 1):
                raise RuntimeError(f"invalid stats for {rid}")
            if not fixture and rid in (6, 8) and reported[rid] != output[rid]:
                raise RuntimeError(f"logprob token mismatch for {rid}")
            final[rid] = (tuple(output[rid]), generated, flags)
        elif tag == 0xFFFFFFFE:
            raise RuntimeError(f.read(read("<I")[0]).decode())
        elif tag == 0xFFFFFFF8:
            read("<III")
        elif tag == 0xFFFFFFFB:
            token, _, n = read("<IfI")
            reported[rid].append(token)
            read(f"<{n * 2}I")
        elif tag >= 0xFFFFFFF0:
            raise RuntimeError(f"unexpected control {tag}")
        else:
            output[rid].append(tag)
    if len(final) != count:
        raise RuntimeError("missing terminal packet")
    return final


def run(pack, fixture, lanes, spec, engine):
    cmd = ([sys.executable, str(ROOT / "tests/fake/fake_engine.py")] if fixture
           else [str(engine)])
    env = {k: v for k, v in os.environ.items() if not k.startswith(("FAKE_", "DANKATTN_", "OPUS_"))}
    env.update(DANKATTN_KV8="1", DANKATTN_POOL=str(int(bool(lanes))), DANKATTN_LANES=str(lanes),
               DANKATTN_LANE_CAP="4096", DANKATTN_WARM="0", DANKATTN_PCACHE="0",
               DANKATTN_SLOT_PROTECT_S="0", DANKATTN_TOL="0")
    data = b"".join(packet(i, spec) for i in range(CASES))
    proc = subprocess.run(cmd + [pack, "serve", "8192"], input=data, capture_output=True,
                          timeout=600, env=env, cwd=ROOT)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors="replace")[-1500:])
    if not fixture and lanes and b"dankattn: lane " not in proc.stderr:
        raise RuntimeError("no observed lane traffic; scheduling coverage inconclusive")
    result = parse(proc.stdout, CASES, fixture)
    if not fixture:
        for rid in (5, 6, 7, 8):
            expected = (901,) if rid == 7 else (901, 900)
            if result[rid][0][3:5] != expected:
                raise RuntimeError(f"rid {rid} missed budget close: {result[rid]}")
    if not fixture and all(len(t[0]) < 4 for t in result.values()):
        raise RuntimeError("no multi-step reply; coverage inconclusive")
    print(f"lanes={lanes} spec={spec} digest=" +
          hashlib.sha256(repr(sorted(result.items())).encode()).hexdigest())
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--pack", default=os.getenv("DANKATTN_PACK"))
    p.add_argument("--engine", type=Path, default=ROOT / "build/dankattn")
    args = p.parse_args()
    if not args.fixture and not args.pack:
        p.error("--pack or DANKATTN_PACK required")
    pack = str(Path(args.pack or ".").resolve())
    ref = run(pack, args.fixture, 0, False, args.engine.resolve())
    for lanes, spec in [(0, True), (2, False), (2, True)]:
        got = run(pack, args.fixture, lanes, spec, args.engine.resolve())
        for rid, expected in ref.items():
            if got[rid] != expected:
                a, b = expected[0], got[rid][0]
                idx = next((i for i, pair in enumerate(zip(a,b)) if pair[0] != pair[1]), min(len(a),len(b)))
                raise RuntimeError(f"rid {rid} differs at token {idx} or terminal stats: "
                                   f"{a[idx:idx+3]} vs {b[idx:idx+3]}, {expected[1:]} vs {got[rid][1:]}")
    print("HARNESS PASSED (fake engine only)" if args.fixture else "SERVED TOKEN COMPARISON PASSED")


if __name__ == "__main__":
    main()
