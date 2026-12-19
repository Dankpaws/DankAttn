"""Studio regression. Run python3 tests/nemochonk_pressure.py PACK on an idle GPU."""
import os
from pathlib import Path
import struct
import subprocess
import sys


def check(pack):
    # Three two-page prompts fit, with two spare pages for one to finish.
    # Each jump crosses two page boundaries. A fourth request must queue.
    env = dict(os.environ, DANKATTN_NC_LANES="4", DANKATTN_CAP="1024",
               DANKATTN_NC_POOL_TOKENS="2048")
    env.pop("_DANKATTN_NC_REPORT", None)
    exe = Path(__file__).resolve().parents[1] / "build/dankattn-nemochonk"
    commands = bytearray()
    for rid in range(1, 6):
        prompt = [1] + [1000 + rid] * 256
        commands += struct.pack("<4sII257I3IffIQ", b"OPUS", rid, len(prompt), *prompt,
                                2048, 64, 0, 0., 1., 0, 42)
    commands += struct.pack("<4sI", b"OPCX", 4)
    for rid in (1, 2, 3, 5):
        for count in (600, 200):
            commands += struct.pack("<4sII", b"OPFF", rid, count)
            commands += struct.pack("<I", 3000 + rid) * count
    out = subprocess.run([exe, pack, "serve"], input=commands, stdout=subprocess.PIPE,
                         check=True, env=env, timeout=120).stdout
    assert struct.unpack_from("<II", out) == (0, 0xFFFFFFFD)
    offset, ended = 8, set()
    outputs = {rid: [] for rid in range(1, 6)}
    while offset < len(out):
        rid, value = struct.unpack_from("<II", out, offset)
        offset += 8
        assert rid in outputs and rid not in ended
        if value == 0xFFFFFFFF:
            _, prompt, generated, _, _, flags, _, _ = struct.unpack_from("<6I2f", out, offset)
            offset += 32
            assert prompt == 257 and generated == len(outputs[rid])
            assert bool(flags & 1) == (rid != 4)
            ended.add(rid)
        else:
            assert value == 3000 + rid, (rid, value)
            outputs[rid].append(value)
    assert ended == set(outputs)
    assert [len(x) for x in outputs.values()] == [767, 767, 767, 0, 767]
    print("pressure PASS (4 context stops, 1 queued cancellation, 8 pages)")


if __name__ == "__main__":
    check(sys.argv[1])
