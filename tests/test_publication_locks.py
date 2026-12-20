"""Exercise the real parent-directory flock without large model fixtures."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import runpy
import sys
import struct
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from convert.manifest import write_overlay_manifest
from convert.ngram_consts import ngram_meta
from nemochonk.convert import strip_mx_fp16_scales as strip
from tools import pack_install

ROOT = Path(__file__).resolve().parents[1]


def probe(dest):
    fd = os.open(dest.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(fd)


def assert_locked(dest):
    with pytest.raises(BlockingIOError):
        probe(dest)


def script(path, *args):
    with patch.object(sys, "argv", [path, *map(str, args)]), patch.object(sys, "path", sys.path.copy()):
        try:
            runpy.run_path(str(ROOT / path), run_name="__main__")
        except SystemExit as exc:
            assert exc.code == 0


def test_nested_sibling_writer_keeps_outer_lock(tmp_path):
    dest = tmp_path / "pack"
    # Fail promptly if a nested open ever attempts a blocking flock again.
    flock = fcntl.flock
    with patch.object(fcntl, "flock", lambda fd, op: flock(fd, op | fcntl.LOCK_NB)):
        with pack_install.publication_lock(tmp_path / "sibling"):
            write_overlay_manifest(dest, "test", "quantization", [], {})
            assert_locked(dest)
    probe(dest)


def test_overlay_excludes_ngram_split_until_replace(tmp_path, monkeypatch):
    dest = tmp_path / "pack"
    dest.mkdir()
    (dest / "ngram.bin").write_bytes(b"abc")
    (dest / "ngram.json").write_text(json.dumps(dict(shards=[dict(file="ngram.bin", w=0, s=1, b=2)])))
    flock, replace = fcntl.flock, os.replace
    # Make contention observable without sleeps or an unbounded wait.
    monkeypatch.setattr(fcntl, "flock", lambda fd, op: flock(fd, op | fcntl.LOCK_NB))

    def checked_replace(src, dst):
        if Path(dst).name == "test.manifest.json":
            with ThreadPoolExecutor(1) as pool:
                with pytest.raises(BlockingIOError):
                    pool.submit(script, "tools/ngram_split.py", dest).result()
            assert not (dest / "ngram-000.bin").exists()
        assert_locked(dest)
        return replace(src, dst)

    monkeypatch.setattr(os, "replace", checked_replace)
    write_overlay_manifest(dest, "test", "quantization", [], {})
    script("tools/ngram_split.py", dest)
    assert (dest / "ngram-000.bin").read_bytes() == b"abc"
    probe(dest)


def test_strip_rechecks_destination_under_lock(tmp_path, monkeypatch):
    dest = tmp_path / "pack"

    def stage(src, tmp):
        dest.mkdir()  # competing publisher won while stripping
        (tmp / "manifest.json").write_text("{}")

    monkeypatch.setattr(strip, "write_pack", stage)
    with pytest.raises(FileExistsError):
        strip.convert(tmp_path / "src", dest)
    assert not list(dest.iterdir())
    dest.rmdir()
    rename = Path.rename

    def checked_rename(src, dst):
        assert_locked(dst)
        return rename(src, dst)

    monkeypatch.setattr(Path, "rename", checked_rename)
    monkeypatch.setattr(strip, "write_pack", lambda src, tmp: 1)
    assert strip.convert(tmp_path / "src", dest) == 1
    probe(dest)


@pytest.mark.parametrize("path", [
    "convert/pack_vision.py", "hy4/convert/pack_vision.py", "hy4/convert/pack_hy4.py",
    "hy4/convert/pack_dfly.py", "hy4/convert/pack_dfly2_b6.py", "hy4/convert/repack_w6.py",
    "hy4/convert/engram_link.py", "ernie55/convert/pack_ernie55.py",
    "inkling2/convert/pack_inkling2.py", "inkling2/convert/pack_dflash2.py", "inkling2/convert/pack_mtp.py",
])
def test_converter_holds_destination_lock_on_entry_and_releases_on_error(path, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setitem(sys.modules, "gguf", SimpleNamespace(GGUFReader=None))
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    with torch.no_grad():
        main = runpy.run_path(str(ROOT / path))["main"]
    dest = tmp_path / "nested" / "pack"
    if path.endswith("pack_vision.py"):
        dest /= "vision"

    def fail(*args):
        assert_locked(dest)
        if dest.name == "vision":
            assert_locked(dest.parent)
        raise RuntimeError("stop before loading weights")

    monkeypatch.setitem(main.__globals__, "_write", fail)
    args = ["src", str(dest)]
    if path.endswith(("pack_dfly2_b6.py", "repack_w6.py")):
        args.insert(1, "base")
    elif path.endswith("engram_link.py"):
        args = [str(dest), "table", "engine"]
    elif path.startswith(("ernie55/", "inkling2/")):
        monkeypatch.setattr(sys, "argv", [path, *args])
        args = []
    with pytest.raises(RuntimeError, match="stop before loading"):
        main(*args)
    probe(dest)


@pytest.mark.parametrize("flags", [[], ["--bf16"]])
def test_ngram_pack_writes_under_lock(tmp_path, flags):
    torch = pytest.importorskip("torch")
    save = pytest.importorskip("safetensors.torch").save_file
    dest = tmp_path / "pack"
    tc = dict(ngram_size=2, heads_per_ngram=1, ple_embed_dim=32, ple_layer_ids=[1],
              ngram_vocab_size_base=2, vocab_size=8, eos_token_id=1)
    sizes, offsets, mult = ngram_meta(tc, 0)
    prefix = "model.language_model.layers.0.ple.ple_embedding."
    tensors = {prefix + "layer_multipliers": torch.tensor(mult),
               prefix + "ngram_heads_offsets": torch.tensor(offsets),
               prefix + "ngram_heads_vocab_sizes": torch.tensor(sizes),
               prefix + "ngram_embedding.shard_0": torch.ones(2, 32, dtype=torch.bfloat16)}
    save(tensors, str(tmp_path / "weights"))
    (tmp_path / "config.json").write_text(json.dumps(dict(text_config=tc)))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=dict.fromkeys(tensors, "weights"))))
    expected = ["ngram.json"] if flags else ["ngram-000.bin", "ngram.json"]
    check_writes("tools/ngram_pack.py", dest, expected, tmp_path, dest, *flags)


def check_writes(script_path, dest, expected, *args):
    opened = []
    real_open = open

    def checked_open(path, mode="r", *args, **kwargs):
        if "w" in mode and Path(path).parent == dest:
            assert_locked(dest)
            opened.append(Path(path).name)
        return real_open(path, mode, *args, **kwargs)

    with patch("builtins.open", checked_open):
        script(script_path, *args)
    assert opened == expected
    probe(dest)


def test_ngram_index_locks_pack_containing_json(tmp_path):
    dest = tmp_path / "pack"
    dest.mkdir()
    prefix = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0."
    header = {prefix + part: dict(shape=[2, 20], dtype="U32", data_offsets=[offset, offset + 4])
              for offset, part in enumerate(("weight", "scales", "biases"))}
    data = json.dumps(header).encode()
    (tmp_path / "weights").write_bytes(struct.pack("<Q", len(data)) + data)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=dict.fromkeys(header, "weights"))))
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(dict(text_config=dict(ngram_size=2, heads_per_ngram=1, ngram_vocab_size_base=2,
                                                  vocab_size=8, eos_token_id=1))))
    check_writes("tools/ngram_index.py", dest, ["ngram.json"], tmp_path, dest / "ngram.json", cfg)


def test_engram_table_and_manifest_share_lock(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    dest = tmp_path / "pack"
    dest.mkdir()
    (dest / "manifest.json").write_text('{"engram": {}}')
    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map": {}}')
    check_writes("hy4/convert/build_engram.py", dest, ["engram.bin", "manifest.json"], tmp_path, dest)


def test_sweep_locks_build_and_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    from tools import w4_sweep

    dest = tmp_path / "work" / "pack-w4-attn"
    src = tmp_path / "pack"
    src.mkdir()
    (src / "manifest.json").write_text('{"tensors": {}}')
    ids = tmp_path / "ids"
    ids.write_bytes(bytes(8))
    monkeypatch.setattr(w4_sweep, "dense_w8", lambda *args: ["test"])
    monkeypatch.setattr(w4_sweep, "nll", lambda *args: 1.0)
    rmtree = w4_sweep.shutil.rmtree

    def build(src, out, names, log):
        assert_locked(out)
        out.mkdir()
        return {"test": 0.0}

    def cleanup(out):
        assert_locked(out)
        rmtree(out)

    monkeypatch.setattr(w4_sweep, "_build", build)
    monkeypatch.setattr(w4_sweep.shutil, "rmtree", cleanup)
    w4_sweep.main(["sweep", "bin", str(src), str(ids), str(dest.parent), "attn"])
    assert not dest.exists()
    probe(dest)
