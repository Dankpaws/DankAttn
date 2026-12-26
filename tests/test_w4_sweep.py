"""Model-free tests for tools/w4_sweep.py on a toy pack and a fake engine (no GPU, no weights)."""
import contextlib
import hashlib
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import w4_sweep as ws  # noqa: E402
from layout import dequant, pack_codes, pack_scales, quantize  # noqa: E402  (w4_sweep put convert/ on the path)

PAGE = ws.PAGE
FAKE_ENGINE = """#!{py}
import json, sys
man = json.load(open(sys.argv[1] + "/manifest.json"))
k = sum(t.get("bits") == 4 and t.get("experts") == 1 for t in man["tensors"].values())
print(f"nll {{2.0 + 0.01 * k:.4f}} over 4095 tokens")
"""


def w8(rng, N, K, gs):
    q, s = quantize(rng.standard_normal((N, K)).astype(np.float32), 8, gs)
    return pack_codes(q, 8).tobytes(), pack_scales(s).tobytes(), dequant(q, s, gs)


def make_pack(root: Path, trailing: bytes = b""):
    """pack-00.bin: embed (raw), L0.attn.in and L0.gdn.in (dense W8); pack-01.bin: an expert tensor."""
    rng = np.random.default_rng(0)
    pack = root / "pack"
    pack.mkdir()
    ten, blobs, weights = {}, [], {}
    embed = rng.standard_normal(64).astype(np.float32).tobytes()
    blobs.append(("embed", "codes", embed))
    ten["embed"] = dict(kind="raw", dtype="f32", shape=[64], file=0)
    for name, N, K, gs in (("L0.attn.in", 64, 128, 128), ("L0.gdn.in", 32, 64, 64)):
        codes, scales, weights[name] = w8(rng, N, K, gs)
        ten[name] = dict(kind="w", N=N, K=K, bits=8, gs=gs, experts=1, file=0, sfile=0)
        blobs += [(name, "codes", codes), (name, "scales", scales)]
    with open(pack / "pack-00.bin", "wb") as fh:
        for name, what, data in blobs:
            fh.write(b"\0" * (-fh.tell() % PAGE))
            key = ("off", "bytes") if what == "codes" else ("soff", "sbytes")
            ten[name][key[0]], ten[name][key[1]] = fh.tell(), len(data)
            fh.write(data)
        fh.write(trailing)
    (pack / "pack-01.bin").write_bytes(b"\1" * 256)
    ten["L0.moe.ex"] = dict(kind="w", N=32, K=64, bits=4, gs=64, experts=4, file=1, off=0, bytes=128, sfile=1,
                            soff=128, sbytes=128)
    (pack / "tokenizer.json").write_text("{}")
    man = dict(format="opus-pack-v0", precision="toy", files=["pack-00.bin", "pack-01.bin"], tensors=ten)
    (pack / "manifest.json").write_text(json.dumps(man))
    return pack, weights


def digest(d: Path):
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(d.iterdir())}


class TestW4Sweep(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="w4 sweep ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_groups(self):
        self.assertEqual(ws.parse_groups("gdnin,ple"), ["gdnin", "ple"])
        self.assertEqual(ws.parse_groups("all"), list(ws.GROUPS))
        with self.assertRaises(SystemExit):
            ws.parse_groups("attn,nope")
        pack, _ = make_pack(self.root)
        man = json.loads((pack / "manifest.json").read_text())
        self.assertEqual(ws.dense_w8(man, ["attn"]), ["L0.attn.in"])
        self.assertEqual(sorted(ws.dense_w8(man, ["gdn", "attn"])), ["L0.attn.in", "L0.gdn.in"])
        self.assertEqual(ws.dense_w8(man, ["shared"]), [])  # the expert tensor is never chosen

    def test_unpack8_round_trip(self):
        q = np.random.default_rng(1).integers(-128, 128, (64, 96)).astype(np.int8)
        self.assertTrue(np.array_equal(ws.unpack8(pack_codes(q, 8).tobytes(), 64, 96), q))

    def test_build_variant(self):
        pack, weights = make_pack(self.root)
        before = digest(pack)
        out = self.root / "variant"
        mse = ws.build(pack, out, ["attn"], log=lambda *x: None)
        self.assertEqual(digest(pack), before)  # source pack untouched
        self.assertEqual(list(mse), ["L0.attn.in"])
        self.assertLess(mse["L0.attn.in"], 0.02)
        man0 = json.loads((pack / "manifest.json").read_text())
        man = json.loads((out / "manifest.json").read_text())
        t = man["tensors"]["L0.attn.in"]
        self.assertEqual((t["bits"], t["gs"], t["bytes"], t["sbytes"]), (4, 64, 64 * 128 // 2, 64 * 2 * 2))
        self.assertEqual(man["w4_sweep"]["groups"], ["attn"])
        self.assertTrue(os.path.islink(out / "pack-01.bin") and os.path.islink(out / "tokenizer.json"))
        self.assertFalse(os.path.islink(out / "pack-00.bin"))
        old, new = (pack / "pack-00.bin").read_bytes(), (out / "pack-00.bin").read_bytes()
        for name in ("embed", "L0.gdn.in"):  # untouched tensors keep their bytes, at page-aligned offsets
            a, b = man0["tensors"][name], man["tensors"][name]
            self.assertEqual(b["off"] % PAGE, 0)
            self.assertEqual(new[b["off"]:b["off"] + b["bytes"]], old[a["off"]:a["off"] + a["bytes"]])
        self.assertEqual(man["tensors"]["L0.moe.ex"], man0["tensors"]["L0.moe.ex"])
        # the W4 tensor decodes close to the W8 weights it came from
        codes = np.frombuffer(new[t["off"]:t["off"] + t["bytes"]], np.uint8)
        q4 = self._unpack4(codes, 64, 128)
        s4 = np.frombuffer(new[t["soff"]:t["soff"] + t["sbytes"]], np.float16).reshape(2, 2, 32).transpose(0, 2, 1)
        w4 = dequant(q4, s4.reshape(64, 2).astype(np.float32), 64)
        w = weights["L0.attn.in"]
        self.assertAlmostEqual(float(((w4 - w) ** 2).sum() / (w ** 2).sum()), mse["L0.attn.in"], places=6)
        with self.assertRaises(FileExistsError):
            ws.build(pack, out, ["attn"], log=lambda *x: None)

    @staticmethod
    def _unpack4(codes, N, K):
        """Inverse of layout.pack_codes(q, 4)."""
        u = codes.reshape(N // 32, K // 32, 32, 4, 4)  # 4 words of 8 nibbles per lane: j low, j + 4 high
        e = np.concatenate([u & 0x0F, u >> 4], axis=-1).astype(np.int8) - 8
        e = e.reshape(N // 32, K // 32, 32, 32)
        q = np.empty_like(e)
        q[:, :, ws.RN, ws.RK] = e
        return q.transpose(0, 2, 1, 3).reshape(N, K)

    def test_refuses_unknown_bytes(self):
        pack, _ = make_pack(self.root, trailing=b"\7" * (2 * PAGE))
        with self.assertRaises(SystemExit):
            ws.build(pack, self.root / "variant", ["attn"], log=lambda *x: None)
        self.assertFalse((self.root / "variant").exists())

    def test_sweep_with_fake_engine(self):
        pack, _ = make_pack(self.root)
        eng = self.root / "dankattn"
        eng.write_text(FAKE_ENGINE.format(py=sys.executable))
        eng.chmod(eng.stat().st_mode | stat.S_IXUSR)
        ids = self.root / "ids.bin"
        ids.write_bytes(np.arange(5000, dtype=np.uint32).tobytes())
        work, js = self.root / "work", self.root / "res.json"
        args = [str(eng), str(pack), str(ids), str(work), "attn", "gdn,attn", "ple"]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            ws.main(["sweep", *args, "--dry-run"])
        variant = work / "pack-w4-gdn-attn"
        self.assertIn(f"gdn,attn: 2 tensors -> {variant}", out.getvalue().splitlines())
        self.assertFalse(work.exists())
        with contextlib.redirect_stdout(io.StringIO()) as out:
            ws.main(["sweep", *args, "--json", str(js)])
        res = json.loads(js.read_text())
        self.assertEqual((res["tokens"], res["base_nll"]), (4096, 2.0))
        self.assertEqual({g: r["delta_nll"] for g, r in res["groups"].items()}, {"attn": 0.01, "gdn,attn": 0.02})
        self.assertIn("ple: no dense W8 tensors, skipped", out.getvalue())
        self.assertEqual(list(work.iterdir()), [])  # variants and the ids slice are removed
        with self.assertRaises(SystemExit):
            ws.main(["sweep", *args[:4], "bogus"])


if __name__ == "__main__":
    unittest.main()
