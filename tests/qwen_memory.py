"""Real W4 + DFlash2 smoke at the 32 GiB profile, including warm-up and two long prompts.
Run from the checkout with python tests/qwen_memory.py PACK [ENGINE] [--long].
"""
import argparse
import os
from pathlib import Path
import struct
import subprocess


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("pack")
parser.add_argument("engine", nargs="?", default="build/dankattn")
parser.add_argument("--long", action="store_true", help="also fill the context to 65,504 tokens")
args = parser.parse_args()
ids = Path("tests/data/ids8k.bin").read_bytes()
env = {k: v for k, v in os.environ.items() if not k.startswith(("DANKATTN_", "OPUS_"))}
env.update(DANKATTN_KV8="1", DANKATTN_LANES="0", DANKATTN_PCACHE="0")
prompts = [ids[:96*4], ids, ids[4:] + ids[:4], ids[:96*4]]
if args.long:
    prompts.insert(-1, (ids * 8)[:65504 * 4])
packets = []
for rid, prompt in enumerate(prompts, 1):
    packets.append(struct.pack("<III", 0x5355504F, rid, len(prompt)//4) + prompt
                   + struct.pack("<IIIffIQ", 12, 9, 0, .9, .95, 20, 101))
p = subprocess.run([args.engine, args.pack, "serve", "65536"], env=env,
                   input=b"".join(packets), stdout=subprocess.PIPE, timeout=600, check=True)
raw = memoryview(p.stdout)
assert struct.unpack_from("<II", raw) == (0, 0xFFFFFFFD)
raw = raw[8:]
for rid, prompt in enumerate(prompts, 1):
    output = []
    while True:
        tag, token = struct.unpack_from("<II", raw)
        raw = raw[8:]
        assert tag == rid
        if token == 0xFFFFFFFF:
            _, n, generated, *_ = struct.unpack_from("<6I2f", raw)
            raw = raw[32:]
            assert n == len(prompt)//4 and generated == 12 and len(output) == 12, (rid, n, generated)
            print("PASS", rid, n, generated, flush=True)
            break
        if token == 0xFFFFFFF8:
            raw = raw[12:]
        else:
            assert token < 0xFFFFFFF0, hex(token)
            output.append(token)
assert not raw
