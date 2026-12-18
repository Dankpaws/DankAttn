"""Local CPU tests for the optional v1 draft head."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import nemochonk_pack as pack


def fixture(root, peak=6):
    values = np.zeros((2, 64), dtype="<f4")
    values[:, ::32] = [peak, peak / 2]
    values[:, 1::32] = -values[:, ::32]
    values[1, 32:] = 0
    raw = (values.view("<u4") >> 16).astype("<u2").tobytes()
    table = 32 + len(raw)
    data = pack.HEADER.pack(b"NEMOPK01", 1, 1, table, table + 144) + raw
    data += pack.DESC.pack(b"output.weight", 16, 0, 2, 1, 2, 64, 0, 0, 32, len(raw), 0, 0, 0, 0)
    name = "pack-00.bin"
    (root / name).write_bytes(data)
    src = dict(name="output.weight", shape=[2, 64], bits=16, gs=0, experts=1, file=0,
               off=32, bytes=len(raw), soff=0, sbytes=0, aux_off=0, aux_bytes=0)
    m = dict(engine="nemochonk", format_version=1, n_blocks=40, n_layers_packed=1,
             files=[name], overlays=dict(mtp=None, vision=None), tensors=[src],
             provenance=dict(source_sha256={}, pack_sha256={name: hashlib.sha256(data).hexdigest()}))
    (root / "manifest.json").write_text(json.dumps(m))
    return m, raw


class ShadowHead(unittest.TestCase):
    def test_roundtrip(self):
        for fmt, bits, peak, pair, zero in (("mxfp4", 42, 6, 0xf7, 0),
                                             ("nf4", 43, 1, 0x0f, 0x77),
                                             ("w4", 44, 7, 0x1f, 0x88)):
            with self.subTest(fmt=fmt), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                old, raw = fixture(root, peak)
                self.assertEqual(pack.check_pack(root), old)
                trunk = root / "pack-00.bin"
                before = trunk.stat().st_mtime_ns
                pack.add_mtp_lmhead(root, fmt)
                m = pack.check_pack(root)
                self.assertEqual(trunk.stat().st_mtime_ns, before)
                self.assertEqual(m["tensors"][:-1], old["tensors"])
                self.assertEqual(m["files"], ["pack-00.bin", "pack-mtp-lmhead-00.bin"])
                self.assertEqual(m["overlays"]["mtp_lmhead"], m["files"][1])
                t = m["tensors"][-1]
                self.assertEqual((t["name"], t["shape"], t["gs"], t["bits"], t["dtype"]),
                                 ("mtp.output_q4", [2, 64], 32, bits, fmt))
                data = (root / m["files"][1]).read_bytes()
                self.assertEqual(data[32:96], (bytes([pair]) + bytes([zero])*15)*3 + bytes([zero])*16)
                expected = bytes([127, 126, 127, 1]) if bits == 42 else struct.pack("<4e", 1, .5, 1, 1)
                self.assertEqual(data[96:96+t["sbytes"]], expected)
                p = m["provenance"]
                self.assertEqual(p["mtp_lmhead"]["source_sha256"], hashlib.sha256(raw).hexdigest())
                for name in m["files"]:
                    self.assertEqual(p["pack_sha256"][name], hashlib.sha256((root/name).read_bytes()).hexdigest())
                with self.assertRaises(ValueError):
                    pack.add_mtp_lmhead(root, fmt)
                self.assertEqual(pack.check_pack(root), m)

    def test_existing_overlays(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m, _ = fixture(root)
            for index, (kind, key) in enumerate((("mtp", "mtp.norm_e"), ("vision", "vit.wq")), 1):
                name = f"pack-{kind}-00.bin"
                data = pack.HEADER.pack(b"NEMOPK01", 1, 1, 48, 192) + bytes(16)
                data += pack.DESC.pack(key.encode(), 16, 0, 1, 1, 8, 0, 0, 0, 32, 16, 0, 0, 0, 0)
                (root / name).write_bytes(data)
                m["files"].append(name)
                m["overlays"][kind] = name
                m["tensors"].append(dict(m["tensors"][0], name=key, shape=[8], file=index, bytes=16))
                m["provenance"]["pack_sha256"][name] = hashlib.sha256(data).hexdigest()
            (root / "manifest.json").write_text(json.dumps(m))
            pack.add_mtp_lmhead(root, "w4")
            updated = pack.check_pack(root)
            self.assertEqual(updated["files"][:-1], m["files"])
            self.assertEqual(updated["tensors"][:-1], m["tensors"])
            self.assertEqual(updated["tensors"][-1]["file"], 3)
            for name in m["files"]:
                self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(),
                                 updated["provenance"]["pack_sha256"][name])

    def test_reject_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old, _ = fixture(root, float("inf"))
            with self.assertRaises(ValueError):
                pack.add_mtp_lmhead(root, "mxfp4")
            self.assertEqual(pack.check_pack(root), old)
            self.assertFalse((root / pack.HEAD).exists())
            fixture(root)
            pack.add_mtp_lmhead(root, "nf4")
            m = pack.check_pack(root)
            m["tensors"][-1]["dtype"] = "w4"
            (root / "manifest.json").write_text(json.dumps(m))
            with self.assertRaises(ValueError):
                pack.check_pack(root)


if __name__ == "__main__":
    unittest.main()
