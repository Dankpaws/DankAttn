import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nemochonk.convert import strip_mx_fp16_scales as strip


TRUNK = "pack-00.bin"
MTP = "pack-mtp-00.bin"
RANGES = ("off", "bytes", "soff", "sbytes", "aux_off", "aux_bytes")
EXACT = bytes(range(32))
CODES = bytes(range(256)) * 4


def mx_shard(path, index, key):
    # One 32x32 tile, with the same contiguous scale layout as MTP MXFP8.
    scales = b"\x00\x3c" * len(EXACT)
    off = strip.HEADER.size
    soff = off + len(CODES)
    aux = soff + len(scales)
    table = aux + len(EXACT)
    ranges = (off, len(CODES), soff, len(scales), aux, len(EXACT))
    path.write_bytes(
        strip.HEADER.pack(b"NEMOPK01", 1, 1, table, table + strip.DESC.size)
        + CODES + scales + EXACT
        + strip.DESC.pack(key.encode(), 80, 32, 2, 1, 32, 32, 0, 0, *ranges)
    )
    return dict(name=key, file=index, sfile=index, bits=80, gs=32, experts=1,
                shape=[32, 32], **dict(zip(RANGES, ranges)))


class StripScalesTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "src"
        self.src.mkdir()
        self.dst = self.root / "dst"
        for name in ("params.json", "tekken.json"):
            (self.src / name).write_text("{}")
        self.manifest = dict(
            engine="nemochonk", format_version=1, n_blocks=40, n_layers_packed=1,
            files=[TRUNK, MTP],
            overlays={"mtp": MTP},
            tensors=[mx_shard(self.src / TRUNK, 0, "b00.dense.w1"),
                     mx_shard(self.src / MTP, 1, "mtp.linear")],
            provenance={"pack_sha256": {n: strip.sha256_file(self.src / n) for n in (TRUNK, MTP)},
                        "source_sha256": {n: strip.sha256_file(self.src / n) for n in ("params.json", "tekken.json")}},
        )
        self.write_manifest()

    def write_manifest(self):
        (self.src / "manifest.json").write_text(json.dumps(self.manifest))

    def test_only_trunk_loses_half_scales(self):
        self.assertEqual(strip.convert(self.src, self.dst), 2 * len(EXACT))
        out = json.loads((self.dst / "manifest.json").read_text())
        trunk, overlay = out["tensors"]
        raw = (self.dst / TRUNK).read_bytes()
        _, _, _, table, size = strip.HEADER.unpack_from(raw)
        self.assertEqual(size, len(raw))
        self.assertEqual(strip.DESC.unpack_from(raw, table)[9:], tuple(trunk[k] for k in RANGES))
        self.assertEqual((trunk["soff"], trunk["sbytes"]), (0, 0))
        for offset in (trunk["off"], trunk["aux_off"], table):
            self.assertEqual(offset % 16, 0)
        self.assertEqual(raw[trunk["off"]:trunk["aux_off"]], CODES)
        self.assertEqual(raw[trunk["aux_off"]:table], EXACT)
        self.assertEqual(overlay, self.manifest["tensors"][1])
        self.assertEqual(overlay["sbytes"], 2 * (overlay["bytes"] // overlay["gs"]))
        self.assertEqual((self.dst / MTP).read_bytes(), (self.src / MTP).read_bytes())
        for name in out["files"]:
            digest = hashlib.sha256((self.dst / name).read_bytes()).hexdigest()
            self.assertEqual(out["provenance"]["pack_sha256"][name], digest)

    def test_native_gdp_round_trip(self):
        from server import nemochonk_pack as native
        # Keep the native GDP generator, metadata checks and standalone verifier,
        # scaling only the projection sizes down to two tiles.
        shard = "pack-01.bin"
        source = self.src / shard
        key = "b00.gdp.wqkv"
        ranges = (32, 4096, 0, 0, 0, 0)
        source.write_bytes(strip.HEADER.pack(b"NEMOPK01", 1, 1, 4128, 4128 + strip.DESC.size)
                           + bytes(4096) + strip.DESC.pack(key.encode(), 16, 0, 2, 1, 32, 64, 0, 0, *ranges))
        self.manifest["files"].append(shard)
        self.manifest["tensors"].append(dict(name=key, bits=16, gs=0, file=2, experts=1, shape=[32, 64],
                                             **dict(zip(RANGES, ranges))))
        self.manifest["provenance"]["pack_sha256"][shard] = strip.sha256_file(source)
        self.write_manifest()
        with patch.object(native, "GDP_SHAPES", {"wqkv": [32, 64]}):
            native.add_gdp_q8(self.src, "mxfp8")
            strip.convert(self.src, self.dst)
            native.verify_pack(self.dst)
        self.assertEqual((self.src / native.GDP).read_bytes(), (self.dst / native.GDP).read_bytes())

    def test_unrecognized_shard_rejected(self):
        self.manifest["files"].extend(["pack-future-00.bin", "pack-01.bin"])
        self.manifest["overlays"]["future"] = "pack-01.bin"
        for name in self.manifest["files"][2:]:
            (self.src / name).write_bytes(b"opaque")
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "invalid trunk shards"):
            strip.convert(self.src, self.dst)
        self.assertFalse(self.dst.exists())

    def test_required_provenance(self):
        hashes = self.manifest["provenance"]["pack_sha256"]
        digest = hashes.pop(TRUNK)
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "missing hash"):
            strip.convert(self.src, self.dst)
        hashes[TRUNK] = digest
        self.write_manifest()
        (self.src / "params.json").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "params.json"):
            strip.convert(self.src, self.dst)
        self.assertFalse(self.dst.exists())

    def test_exponent_255_rejected_even_with_hash(self):
        for index, name in enumerate((TRUNK, MTP)):
            path = self.src / name
            data = path.read_bytes()
            with path.open("r+b") as f:
                f.seek(self.manifest["tensors"][index]["aux_off"])
                f.write(bytes([255]))
            hashes = self.manifest["provenance"]["pack_sha256"]
            hashes[name] = strip.sha256_file(path)
            self.write_manifest()
            with self.assertRaisesRegex(ValueError, "exponent 255"):
                strip.convert(self.src, self.dst)
            self.assertFalse(self.dst.exists())
            path.write_bytes(data)
            hashes[name] = strip.sha256_file(path)

    def test_mxfp4_boundary_exponents(self):
        t = self.manifest["tensors"][0]
        t.update(bits=41, bytes=512, soff=544, aux_off=608)
        exact = bytes([0, 101, 102, 103, 142, 143, 200, 254]) * 4
        table = 640
        path = self.src / TRUNK
        path.write_bytes(strip.HEADER.pack(b"NEMOPK01", 1, 1, table, table + strip.DESC.size)
                         + CODES[:512] + bytes([255]) * 64 + exact
                         + strip.DESC.pack(t["name"].encode(), 41, 32, 2, 1, 32, 32, 0, 0,
                                           *(t[k] for k in RANGES)))
        self.manifest["provenance"]["pack_sha256"][TRUNK] = strip.sha256_file(path)
        self.write_manifest()
        self.assertEqual(strip.convert(self.src, self.dst), 64)
        self.assertEqual((self.dst / TRUNK).read_bytes()[32:576], CODES[:512] + exact)

    def test_corrupt_source_rejected(self):
        for name in (TRUNK, MTP):
            path = self.src / name
            data = path.read_bytes()
            self.manifest["provenance"]["pack_sha256"][name] = hashlib.sha256(data).hexdigest()
            self.write_manifest()
            with path.open("r+b") as f:
                f.seek(strip.HEADER.size)
                f.write(b"X")
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "source SHA-256 mismatch"):
                strip.convert(self.src, self.dst)
            self.assertFalse(self.dst.exists())
            path.write_bytes(data)

    def test_descriptor_and_scale_length(self):
        self.manifest["tensors"][0]["aux_bytes"] -= 1
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "invalid tensor descriptor"):
            strip.convert(self.src, self.dst)
        path = self.src / TRUNK
        data = bytearray(path.read_bytes())
        table = strip.HEADER.unpack_from(data)[3]
        desc = list(strip.DESC.unpack_from(data, table))
        desc[-1] -= 1
        strip.DESC.pack_into(data, table, *desc)
        path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "invalid MX scale lengths"):
            strip.convert(self.src, self.dst)
        self.assertFalse(self.dst.exists())

    def test_existing_destination_refused(self):
        self.dst.mkdir()
        original = {"manifest.json": b"old manifest", TRUNK: b"old shard"}
        for name, data in original.items():
            (self.dst / name).write_bytes(data)
        with self.assertRaises(FileExistsError):
            strip.convert(self.src, self.dst)
        self.assertEqual({p.name: p.read_bytes() for p in self.dst.iterdir()}, original)

    def test_second_shard_failure_removes_stage(self):
        copy = strip.copy_synced

        def fail_copy(src, dst):
            if src.name != MTP:
                return copy(src, dst)
            self.assertTrue((dst.parent / TRUNK).is_file())
            self.assertFalse(self.dst.exists())
            dst.write_bytes(b"partial")
            raise OSError("copy failed")

        with patch.object(strip, "copy_synced", side_effect=fail_copy):
            with self.assertRaisesRegex(OSError, "copy failed"):
                strip.convert(self.src, self.dst)
        self.assertEqual(list(self.root.iterdir()), [self.src])

    def test_partial_manifest_never_published(self):
        def fail_dump(obj, stream, **kwargs):
            stream.write("{")
            raise OSError("manifest failed")

        with patch.object(strip.json, "dump", side_effect=fail_dump):
            with self.assertRaisesRegex(OSError, "manifest failed"):
                strip.convert(self.src, self.dst)
        self.assertEqual(list(self.root.iterdir()), [self.src])


if __name__ == "__main__":
    unittest.main()
