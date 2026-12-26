"""Run scored OPUS requests in an isolated NemoChonk test worker."""
from io import BytesIO
import struct
import subprocess


def run_scored(pack, env, cases, *, spec=False, invalid_slot=None):
    """Each case is an adapter slot, a prompt, a generation limit and optional masks."""
    lanes = int(env["DANKATTN_NC_LANES"])
    commands = bytearray()
    for rid, (slot, ids, count, masks) in enumerate(cases, 1):
        flags = 32768 | 128 | int(spec) | (64 if masks else 0)
        commands.extend(struct.pack(f"<4sII{len(ids)}I3IffIQII", b"OPUS", rid, len(ids),
                                    *ids, count, flags, 0, 0., 1., 20, 123, 3, slot))
        for allowed in masks:
            commands.extend(struct.pack(f"<4sII{len(allowed)}I", b"OPMK", rid, len(allowed), *allowed))
    proc = subprocess.run(["build/dankattn-nemochonk", pack, "serve"], env=env, input=commands,
                          stdout=subprocess.PIPE, timeout=180, check=True)
    stream = BytesIO(proc.stdout)

    def read(fmt):
        return struct.unpack("<" + fmt, stream.read(struct.calcsize("<" + fmt)))

    assert read("II") == (lanes, 0xFFFFFFFD)
    tokens = [[] for _ in cases]
    scores = [[] for _ in cases]
    reused = [None] * len(cases)
    while stream.tell() < len(proc.stdout):
        rid, word = read("II")
        i = rid - 1
        assert 0 <= i < len(cases) and reused[i] is None
        if word == 0xFFFFFFFF:
            reused[i], n, generated, *_ = read("6I2f")
            assert n == len(cases[i][1]) and generated == len(tokens[i]) == cases[i][2]
            assert [x[0] for x in scores[i]] == tokens[i]
        elif word == 0xFFFFFFFB:
            tok, lp, k = read("IfI")
            scores[i].append((tok, lp, tuple(read("If") for _ in range(k))))
        elif word == 0xFFFFFFFE:
            error = stream.read(read("I")[0])
            assert invalid_slot is not None and cases[i][0] == invalid_slot and b"invalid adapter slot" in error, error
            reused[i] = -1
        else:
            tokens[i].append(word)
    assert None not in reused
    return scores, reused
