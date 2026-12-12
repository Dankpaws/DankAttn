"""Full-vocabulary logits of an MLX Qwen4 pack through oMLX 0.8.6rc1's own model stack, in compare.py's format.

  <app python> dump_omlx_logits.py <model_dir> <ids_dir> <out_dir> [--chunks N]

Loads the pack with oMLX's VLMBatchedEngine.start() (the same pre-load patches, Qwen4 loader and
VLMModelAdapter the server uses), then feeds each 512-token wikitext chunk through the adapter:

  eNN-dec.f16    every position as a one-token decode step on the running cache (all 512 rows)
  eNN-pf256.f16  positions 0-255 as one prefill call, then 256-511 as decode steps; rows 0-255 are zeros

Rows hold the logits for the next token, float16, the full 248,320 vocabulary, like DankAttn's `score`.
This measures the pack through oMLX's model code; it does not go through oMLX's scheduler/batch generator,
and it is not mlx-serve's Zig kernels.
"""
import argparse, asyncio, glob, json, os, sys, time

import numpy as np
import mlx.core as mx

V = 248320
T = 512


def as_logits(out):
    if isinstance(out, mx.array):
        return out
    for k in ("logits",):
        if hasattr(out, k):
            return getattr(out, k)
    if isinstance(out, (tuple, list)):
        return out[0]
    raise TypeError(f"unknown adapter output {type(out)}")


def run_chunk(ad, ids, prefill):
    cache = ad.make_cache()
    out = np.zeros((T, V), np.float16)
    pos = 0
    if prefill:
        lg = as_logits(ad(mx.array(ids[None, :prefill]), cache=cache))
        mx.eval(lg)
        pos = prefill
    for t in range(pos, T):
        lg = as_logits(ad(mx.array(ids[None, t:t + 1]), cache=cache))
        row = lg[0, -1, :V].astype(mx.float32)
        mx.eval(row)
        out[t] = np.array(row).astype(np.float16)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir"); ap.add_argument("ids_dir"); ap.add_argument("out_dir")
    ap.add_argument("--chunks", type=int, default=24)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    from omlx.engine.vlm import VLMBatchedEngine
    try:
        from omlx.model_settings import ModelSettings
        ms = ModelSettings()
        for k, v in dict(trust_remote_code=True, mtp_enabled=False, dflash_enabled=False,
                         qwen4_ple_ssd_offload=False).items():
            if hasattr(ms, k):
                setattr(ms, k, v)
    except Exception as e:  # noqa: BLE001
        print(f"ModelSettings unavailable ({e}); loading with None", file=sys.stderr)
        ms = None
    t0 = time.time()
    eng = VLMBatchedEngine(a.model_dir, trust_remote_code=True, model_settings=ms)
    asyncio.run(eng.start())
    ad = eng._adapter
    print(f"loaded {a.model_dir} in {time.time() - t0:.1f} s; adapter {type(ad).__name__}", flush=True)

    meta = {"model_dir": os.path.realpath(a.model_dir), "omlx_file": __import__("omlx").__file__,
            "omlx_version": getattr(__import__("omlx"), "__version__", None), "mlx": mx.__version__,
            "chunks": []}
    chunks = sorted(glob.glob(os.path.join(a.ids_dir, "c*.bin")))[: a.chunks]
    for c in chunks:
        k = os.path.basename(c)[1:3]
        ids = np.fromfile(c, dtype=np.int32)
        assert ids.size == T, (c, ids.size)
        for name, prefill in (("dec", 0), ("pf256", 256)):
            t1 = time.time()
            arr = run_chunk(ad, ids, prefill)
            arr.tofile(os.path.join(a.out_dir, f"e{k}-{name}.f16"))
            print(f"scored c{k} {name} in {time.time() - t1:.1f} s", flush=True)
        meta["chunks"].append(k)
    json.dump(meta, open(os.path.join(a.out_dir, "dump_meta.json"), "w"), indent=1)
    print("DUMP DONE", flush=True)


if __name__ == "__main__":
    main()
