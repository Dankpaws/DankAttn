"""CPU coverage for the optional GDP overlay, without checkpoint dependencies."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "server"))
import nemochonk_pack as pack


@pytest.fixture
def trunk(tmp_path, monkeypatch):
    # Exercise multiple tiles and a short final chunk on a partial v1 pack.
    shapes = {"wqkv": [288, 128], "wo_gate": [32, 64], "wo": [64, 64]}
    monkeypatch.setattr(pack, "GDP_SHAPES", shapes)
    m = dict(engine="nemochonk", format_version=1, n_blocks=40, n_layers_packed=1,
             files=[], overlays=dict(mtp=None, vision=None), tensors=[],
             provenance=dict(pack_sha256={}, source_sha256={}))
    for i, (suffix, (n, k)) in enumerate({**shapes, "w_decay": [24, 64]}.items()):
        key = "b00.gdp." + suffix
        name = f"pack-{i:02}.bin"
        x = np.zeros((n, k), "<f4")
        x[:, ::32] = 448
        x[:, 1::32] = -1
        x[:, 2::32] = 1.0625  # tie to even
        x[:, 3::32] = 1.1875
        x[:, 4::32] = 2**-9
        x[::2, 32:] *= .5
        x[-1, :] *= 2**-30
        raw = (x.view("<u4") >> 16).astype("<u2").tobytes()
        table = 32 + 2 * len(raw)
        t = dict(name=key, file=i, shape=[n, k], bits=16, gs=32, experts=1,
                 off=32, bytes=len(raw), soff=0, sbytes=0, aux_off=32+len(raw), aux_bytes=len(raw))
        data = pack.HEADER.pack(b"NEMOPK01", 1, 1, table, table + 144) + raw + bytes(len(raw))
        data += pack.DESC.pack(key.encode(), 16, 32, 2, 1, n, k, 0, 0, *(t[j] for j in pack.RANGES))
        (tmp_path / name).write_bytes(data)
        m["files"].append(name)
        m["tensors"].append(t)
        m["provenance"]["pack_sha256"][name] = hashlib.sha256(data).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    return tmp_path, m


@pytest.mark.parametrize("fmt", ["w8", "mxfp8"])
def test_gdp_overlay(trunk, fmt):
    root, old = trunk
    assert pack.check_pack(root) == old
    pack.main(["--add-gdp-q8", str(root), "--format", fmt])
    m = pack.check_pack(root)
    assert m["files"] == old["files"] + [pack.GDP]
    assert m["overlays"]["gdp_q8"] == pack.GDP
    assert m["tensors"][:-3] == old["tensors"]
    info = m["provenance"]["gdp_q8"]
    assert (info["format"], info["gs"]) == (fmt, 64 if fmt == "w8" else 32)
    assert len(info["source_sha256"]) == 3
    for name in m["files"]:
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == m["provenance"]["pack_sha256"][name]
    data = (root / pack.GDP).read_bytes()
    for src, t in zip(old["tensors"], m["tensors"][-3:]):
        assert t["source"] == src["name"]
        raw = (root/m["files"][src["file"]]).read_bytes()[32:32+src["bytes"]]
        assert info["source_sha256"][src["name"]] == hashlib.sha256(raw).hexdigest()
        n, k = t["shape"]
        if fmt == "w8":
            assert (t["bits"], t["gs"], t["aux_dtype"], t["aux_off"], t["aux_bytes"]) == (8, 64, None, 0, 0)
            x = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").reshape(n, k//64, 64)
            peak = abs(x).max(axis=-1)
            scales = np.where(peak == 0, 1., np.maximum(peak/127, 2**-24)).astype("<f2")
            codes = np.round(x / scales[..., None].astype("f4")).clip(-127, 127).astype("i1")
            assert data[t["off"]:t["soff"]] == codes.tobytes()
            assert data[t["soff"]:t["soff"]+t["sbytes"]] == scales.tobytes()
            continue
        assert (t["bits"], t["gs"], t["aux_dtype"]) == (80, 32, "ue8m0")
        # Decode register lanes independently using the mm2 N/K bit mapping.
        codes = np.frombuffer(data, "u1", n*k, t["off"]).reshape(n//32, k//32, 32, 32)
        lane, i = np.indices((32, 32))
        col = 4*(lane & 1) + (lane & 8) + (i & 3) + (i & 16)
        expected = np.array([126, 184, 56, 58, 1] + [0]*27, "u1")
        assert np.all(codes == expected[col])
        e = np.full((n, k//32), 127)
        e[::2, 1:] -= 1
        e[-1] -= 30
        e = e.reshape(n//32, 32, -1).transpose(0, 2, 1).flatten()
        assert np.array_equal(np.frombuffer(data, "u1", len(e), t["aux_off"]), e)
        assert np.array_equal(np.frombuffer(data, "<f2", len(e), t["soff"]), np.exp2(e-127).astype("<f2"))
    with pytest.raises(ValueError, match="already exists"):
        pack.add_gdp_q8(root)


@pytest.mark.parametrize("name", [pack.GDP, "pack-00.bin"])
@pytest.mark.parametrize("fmt", ["w8", "mxfp8"])
def test_gdp_sha256(trunk, name, fmt):
    root, _ = trunk
    pack.add_gdp_q8(root, fmt)
    with (root/name).open("r+b") as f:
        f.seek(32)
        f.write(b"\xff")
    pack.check_pack(root, verify_gdp=False)
    with pytest.raises(ValueError, match="SHA-256"):
        pack.check_pack(root)


def test_gdp_failure_is_atomic(trunk):
    root, old = trunk
    with (root/"pack-02.bin").open("r+b") as f:
        f.seek(32)
        f.write(b"\x80\x7f")
    with pytest.raises(ValueError, match="non-finite"):
        pack.add_gdp_q8(root)
    assert not (root / pack.GDP).exists()
    assert pack.check_pack(root) == old


def test_w8_zero_floor_and_ties():
    x = np.zeros((3, 64), "<f4")
    x[1, :5] = [-127, .5, 1.5, -2.5, -3.5]
    x[2, :2] = [2**-24, -2**-23]
    raw = (x.view("<u4") >> 16).astype("<u2").tobytes()
    codes, scales, aux = pack.quantize_gdp(raw, 64, "w8")
    expected = np.zeros_like(x, dtype="i1")
    expected[1, :5] = [-127, 0, 2, -2, -4]
    expected[2, :2] = [1, -2]
    assert codes == expected.tobytes()
    assert scales == np.array([1, 1, 2**-24], "<f2").tobytes()
    assert aux == b""


def test_full_size():
    tensors = [dict(name=f"b{b:02}.gdp.{suffix}", shape=shape, file=0, bits=16, experts=1)
               for b in pack.GDP_BLOCKS for suffix, shape in pack.GDP_SHAPES.items()]
    m = dict(n_layers_packed=40, files=["pack-00.bin"], overlays={}, tensors=tensors)
    pairs, table = pack.gdp_layout(m, 1, "mxfp8")
    assert len(pairs) == 96
    assert table + len(pairs)*pack.DESC.size == 2_146_973_216
    pairs, table = pack.gdp_layout(m, 1, "w8")
    assert len(pairs) == 96
    assert sum(t["bytes"] for _, t in pairs) == 1_962_934_272
    assert sum(t["sbytes"] for _, t in pairs) == 61_341_696
    assert table + len(pairs)*pack.DESC.size == 2_024_289_824


def test_disabled_keeps_v1_and_skips_payload_hashes(trunk, monkeypatch):
    root, old = trunk
    assert pack.check_pack(root, verify_gdp=False) == old
    pack.add_gdp_q8(root)
    monkeypatch.setattr(pack, "sha256_range", lambda *_: pytest.fail("unexpected payload read"))
    assert pack.check_pack(root, verify_gdp=False)["tensors"][:4] == old["tensors"]


def test_reject_retargeted_overlay(trunk):
    root, _ = trunk
    pack.add_gdp_q8(root)
    m = pack.check_pack(root)
    m["tensors"][-1]["source"] = "b00.gdp.w_decay"
    (root/"manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="GDP overlay metadata"):
        pack.check_pack(root)


def test_gdp_lane_rows():
    x = np.zeros((32, 32), "<f4")
    np.fill_diagonal(x, 448)
    codes, _, _ = pack.quantize_gdp((x.view("<u4") >> 16).astype("<u2").tobytes(), 32, "mxfp8")
    lane, i = np.indices((32, 32))
    row = ((lane >> 1) & 3) + 4*(lane >> 4) + 8*((i >> 2) & 3)
    col = 4*(lane & 1) + (lane & 8) + (i & 3) + (i & 16)
    assert np.array_equal(np.frombuffer(codes, "u1").reshape(32, 32), 126*(row == col))


@pytest.fixture
def day_zero(trunk):
    root, m = trunk
    for name in ("params.json", "tekken.json", "LICENSE.md"):
        (root / name).write_bytes(b"{}")
        m["provenance"]["source_sha256"][name] = hashlib.sha256(b"{}").hexdigest()
    for kind, key in (("mtp", "mtp.norm_e"), ("vision", "vit.ln_pre")):
        name = f"pack-{kind}-00.bin"
        t = dict(m["tensors"][-1], name=key, file=len(m["files"]))
        data = bytearray((root / m["files"][3]).read_bytes())
        data[-144:-80] = key.encode().ljust(64, b"\0")
        (root / name).write_bytes(data)
        m["files"].append(name)
        m["tensors"].append(t)
        m["overlays"][kind] = name
        m["provenance"]["pack_sha256"][name] = hashlib.sha256(data).hexdigest()
    (root / "manifest.json").write_text(json.dumps(m))
    return root, m


def test_prime(day_zero, monkeypatch):
    root, old = day_zero
    dest = root / "prime"
    assert pack.verify_pack(root) == old
    # Force a boundary, and compare standalone bytes with the validated overlay.
    monkeypatch.setattr(pack, "SHARD_LIMIT", 40 << 10)
    pack.add_gdp_q8(root)
    before = pack.check_pack(root)
    pack.main([str(root), "--prime", str(dest)])
    assert pack.check_pack(root) == before
    m = pack.verify_pack(dest)
    assert m["requires"] == ["gdp_w8a16"]
    assert m["files"] == ["pack-00.bin", "pack-01.bin", *old["files"][-2:]]
    assert set(m["provenance"]["pack_sha256"]) == set(m["files"])
    assert "gdp_q8" not in m["provenance"] and not (dest / pack.GDP).exists()
    for name in ("params.json", "tekken.json", "LICENSE.md", *old["files"][-2:]):
        assert (root / name).read_bytes() == (dest / name).read_bytes()
    assert [t["name"] for t in m["tensors"]] == [t["name"] for t in old["tensors"]]
    overlay = (root / pack.GDP).read_bytes()
    for t, ref in zip(m["tensors"][:3], before["tensors"][-3:], strict=True):
        assert (t["bits"], t["gs"], t["aux_bytes"]) == (8, 64, 0)
        data = (dest / m["files"][t["file"]]).read_bytes()
        assert data[t["off"]:t["soff"]+t["sbytes"]] == overlay[ref["off"]:ref["soff"]+ref["sbytes"]]
    t = m["tensors"][3]
    data = (dest / m["files"][t["file"]]).read_bytes()
    assert data[t["off"]:t["aux_off"]+t["aux_bytes"]] == (root / "pack-03.bin").read_bytes()[32:-144]
    with pytest.raises(ValueError, match="already exists"):
        pack.repack_prime(root, dest)
    with (dest / "pack-00.bin").open("r+b") as f:
        f.seek(32)
        f.write(b"\x80")
    with pytest.raises(ValueError, match="SHA-256"):
        pack.verify_pack(dest)


def test_prime_bad_metadata(day_zero):
    root, _ = day_zero
    dest = root / "prime"
    pack.repack_prime(root, dest)
    m = pack.check_pack(dest)
    for required in ([], ["unknown"]):
        (dest / "manifest.json").write_text(json.dumps(dict(m, requires=required)))
        with pytest.raises(ValueError, match="W8|requirements"):
            pack.check_pack(dest)
    m["tensors"][0]["scale_dtype"] = "bf16"
    (dest / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="standalone GDP"):
        pack.check_pack(dest)


def test_prime_failed_conversion(day_zero):
    root, old = day_zero
    dest = root / "prime"
    path = root / "pack-02.bin"
    with path.open("r+b") as f:
        f.seek(32)
        f.write(b"\x80\x7f")
    old["provenance"]["pack_sha256"][path.name] = pack.file_hash(path)
    (root / "manifest.json").write_text(json.dumps(old))
    with pytest.raises(ValueError, match="non-finite"):
        pack.repack_prime(root, dest)
    assert not dest.exists()


def test_prime_w8_lmhead(day_zero, monkeypatch):
    root, m = day_zero
    monkeypatch.setattr(pack, "LMHEAD_SHAPE", [32, 64])
    x = np.linspace(-2.0, 2.0, 32 * 64, dtype="<f4").reshape(32, 64)
    raw = (x.view("<u4") >> 16).astype("<u2").tobytes()
    trunk_idx = len([f for f in m["files"] if f not in m["overlays"].values()])
    name = f"pack-{trunk_idx:02}.bin"
    table = 32 + len(raw)
    t = dict(name="output.weight", file=trunk_idx, shape=[32, 64], bits=16, gs=0, experts=1,
             off=32, bytes=len(raw), soff=0, sbytes=0, aux_off=0, aux_bytes=0)
    data = pack.HEADER.pack(b"NEMOPK01", 1, 1, table, table + 144) + raw
    data += pack.DESC.pack(b"output.weight", 16, 0, 2, 1, 32, 64, 0, 0, *(t[j] for j in pack.RANGES))
    (root / name).write_bytes(data)
    # Insert before overlays so trunk shard ordering remains pack-00..pack-NN.
    m["files"].insert(trunk_idx, name)
    for tensor in m["tensors"]:
        if tensor["file"] >= trunk_idx:
            tensor["file"] += 1
            if "sfile" in tensor:
                tensor["sfile"] += 1
    m["tensors"].insert(trunk_idx, t)
    m["provenance"]["pack_sha256"][name] = hashlib.sha256(data).hexdigest()
    (root / "manifest.json").write_text(json.dumps(m))

    dest = root / "prime_lmhead"
    pack.repack_prime(root, dest)
    out_m = pack.verify_pack(dest)
    assert out_m["requires"] == [pack.PRIME, pack.LMHEAD_W8]
    lm = next(x for x in out_m["tensors"] if x["name"] == "output.weight")
    assert (lm["bits"], lm["gs"], lm["bytes"], lm["sbytes"], lm["aux_bytes"]) == (8, 64, 32 * 64, 32 * 2, 0)
    # Reject invalid requirement order / missing lmhead_w8a16.
    (dest / "manifest.json").write_text(json.dumps(dict(out_m, requires=[pack.PRIME])))
    with pytest.raises(ValueError, match="unexpected W8"):
        pack.check_pack(dest)


def test_prime_v2_latent(day_zero, monkeypatch):
    root, m = day_zero
    monkeypatch.setattr(pack, "LMHEAD_SHAPE", [32, 64])
    monkeypatch.setattr(pack, "LATENT_SHAPES", {"down_proj": [32, 64], "up_proj": [64, 64]})
    monkeypatch.setattr(pack, "MOE_BLOCKS", (0,))
    extra = [
        ("output.weight", [32, 64]),
        ("b00.moe.down_proj", [32, 64]),
        ("b00.moe.up_proj", [64, 64]),
    ]
    for key, (n, k) in extra:
        x = np.linspace(-1.5, 1.5, n * k, dtype="<f4").reshape(n, k)
        raw = (x.view("<u4") >> 16).astype("<u2").tobytes()
        trunk_idx = len([f for f in m["files"] if f not in m["overlays"].values()])
        name = f"pack-{trunk_idx:02}.bin"
        table = 32 + len(raw)
        t = dict(name=key, file=trunk_idx, shape=[n, k], bits=16, gs=0, experts=1,
                 off=32, bytes=len(raw), soff=0, sbytes=0, aux_off=0, aux_bytes=0)
        data = pack.HEADER.pack(b"NEMOPK01", 1, 1, table, table + 144) + raw
        data += pack.DESC.pack(key.encode(), 16, 0, 2, 1, n, k, 0, 0, *(t[j] for j in pack.RANGES))
        (root / name).write_bytes(data)
        m["files"].insert(trunk_idx, name)
        for tensor in m["tensors"]:
            if tensor["file"] >= trunk_idx:
                tensor["file"] += 1
                if "sfile" in tensor:
                    tensor["sfile"] += 1
        m["tensors"].insert(trunk_idx, t)
        m["provenance"]["pack_sha256"][name] = hashlib.sha256(data).hexdigest()
    (root / "manifest.json").write_text(json.dumps(m))

    dest = root / "prime_v2"
    pack.repack_prime(root, dest)
    out_m = pack.verify_pack(dest)
    assert out_m["requires"] == [pack.PRIME, pack.LMHEAD_W8, pack.LATENT_W8]
    for key, (n, k) in extra:
        t = next(x for x in out_m["tensors"] if x["name"] == key)
        assert (t["bits"], t["gs"], t["bytes"], t["sbytes"], t["aux_bytes"]) == (8, 64, n * k, n * k // 32, 0)
    (dest / "manifest.json").write_text(json.dumps(dict(out_m, requires=[pack.PRIME, pack.LMHEAD_W8])))
    with pytest.raises(ValueError, match="unexpected W8"):
        pack.check_pack(dest)
