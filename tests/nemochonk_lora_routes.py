"""Studio check. Run python3 tests/nemochonk_lora_routes.py PACK from the build root.

Exercise two synthetic Q/K/V-only adapters. Pass --wo to isolate the MQA output
or --gdp-gates to compile and exercise the GDP gate adapter specialization.
All weights and disk checkpoints created by this test live in a temporary directory.
"""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile


def adapter(path, seed, wo=False, gdp_gates=False):
    path.mkdir()
    rng = random.Random(seed)
    rank = 8
    header, data = {}, bytearray()
    sites = (("wo", 3072, 4096),) if wo else (("wq", 4096, 3072), ("wk", 256, 3072), ("wv", 256, 3072))
    if gdp_gates:
        sites = (("w_decay", 24, 3072), ("w_beta", 72, 3072))
    prefix = "b00.gdp" if gdp_gates else "b03.mqa"
    for target, n, k in sites:
        for side, shape in (("A", (rank, k)), ("B", (n, rank))):
            start, count = len(data), shape[0] * shape[1]
            data.extend(struct.pack(f"<{count}f", *(rng.uniform(-0.22, 0.22) for _ in range(count))))
            header[f"{prefix}.{target}.lora_{side}.weight"] = dict(
                shape=shape, dtype="F32", data_offsets=[start, len(data)])
    meta = json.dumps(header).encode()
    meta += b" " * (-len(meta) % 8)
    (path / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(meta)) + meta + data)
    (path / "adapter_config.json").write_text(json.dumps(dict(r=rank, lora_alpha=rank)))


def check(pack, root, wo=False, gdp_gates=False):
    adapter(root / "red", 41, wo, gdp_gates)
    adapter(root / "blue", 42, wo, gdp_gates)
    prompt = [1] + [1000 + (i * 131 + 17) % 40000 for i in range(511)]

    def run(cases, *, lanes=2, full=False, resume=False, disk=False, parallel=False,
            adapters=("red", "blue")):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("DANKATTN_", "_DANKATTN_", "NEMOCHONK_"))}
        env.update(DANKATTN_CAP="4096", DANKATTN_NC_LANES=str(lanes),
                   DANKATTN_NC_RESUME=str(int(resume)), _DANKATTN_NC_REPORT="1",
                   DANKATTN_NC_ADMIT_MAX=str(lanes if parallel else 1),
                   DANKATTN_NC_LORAS=",".join(f"{name}={root / name}" for name in adapters))
        if full:
            env["DANKATTN_NC_LORA_DECODE_ONLY"] = "0"
        if disk:
            env.update(DANKATTN_NC_KV_DIR=str(root / "cache"), DANKATTN_NC_KV_MIN_TOKENS="128")
        commands = bytearray()
        for rid, (slot, ids, count, masks) in enumerate(cases, 1):
            flags = 32768 | 128 | (64 if masks else 0)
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
                assert cases[i][0] == 9 and b"invalid adapter slot" in error, error
                reused[i] = -1
            else:
                tokens[i].append(word)
        assert None not in reused
        return scores, reused

    # Without cache hits, every adapter must affect both short and large prefill.
    cold, _ = run([(s, prompt[:n], 1, ()) for n in (16, 17, 512) for s in range(3)], full=True)
    for i in (0, 3, 6):
        assert len({tuple(row) for row in cold[i:i+3]}) == 3
    cases = [(s, prompt, 1, ()) for s in (1, 1, 0, 2)]
    warm, reused = run(cases, full=True, resume=True, disk=True)
    assert reused == [0, 512, 0, 0] and warm == [cold[6+c[0]] for c in cases]
    again, reused = run(cases, full=True, resume=True, disk=True)
    assert reused == [512] * 4 and again == warm
    # Persistent entries must follow the actual weights even when slot
    # numbers are reused after restart. Returning to the first profile stays warm.
    swapped, reused = run(cases, full=True, resume=True, disk=True, adapters=("blue", "red"))
    assert reused == [0, 512, 0, 0] and swapped == [warm[3], warm[3], warm[2], warm[0]]
    restored, reused = run(cases, full=True, resume=True, disk=True)
    assert reused == [512] * 4 and restored == warm

    # Multiple adapters default to decode-only. Empty OPMK records permit all IDs.
    controls = [(s, prompt[:48], 4, masks) for s in range(3) for masks in ((), [()] * 4)]
    solo, _ = run(controls, lanes=1)
    assert solo[::2] == solo[1::2]
    assert len({row[0] for row in solo}) == 1 and len({tuple(row) for row in solo}) == 3
    batched, _ = run(controls[::2] + controls[1::2], parallel=True)
    assert batched == solo[::2] * 2

    # A new base turn can use only the original base prompt, even after a
    # masked assistant turn with exactly the same generated token IDs.
    reply = [1302, 1911, 2578, 1704, 5014]
    first = prompt[:160]
    follow = (0, first + reply + [1629], 3, ())
    scores, reused = run([(9, first, 1, ()), (1, first, 5, [[t] for t in reply]), follow], resume=True)
    assert reused == [-1, 0, len(first)]
    assert [row[0] for row in scores[1]] == reply
    ref, _ = run([(0, first, 1, ()), follow], resume=True)
    assert scores[-1] == ref[-1]
    print("NemoChonk LoRA routing, masks, projection widths and cache restart PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack")
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--wo", action="store_true", help="exercise MQA output only")
    targets.add_argument("--gdp-gates", action="store_true", help="exercise GDP decay and beta gates")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        check(args.pack, Path(temp), args.wo, args.gdp_gates)
