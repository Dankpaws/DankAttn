"""Offline converter transactions. Full fixtures require torch and safetensors."""
import errno
import json
import os
import runpy
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from convert.overlay import layout, stage_base, validate_files, validate_weights
from tools.check_pack import check
from tools.pack_install import conversion, replace_overlay

try:
    import torch
    from safetensors.torch import save_file
except ImportError:
    if os.environ.get("DANKATTN_CI_REQUIRE_CONVERT") == "1":
        raise
    torch = None


class PackConversion(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "installed pack"
        self.out.mkdir()
        self.manifest = self.out / "manifest.json"

    def snapshot(self):
        return {p.name: p.read_bytes() for p in self.out.iterdir()}

    def test_flat_shards(self):
        for name in ("", ".", "../base.bin", "a/b", r"a\b", "a..b", "a\n", "a\x7f", None):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "invalid manifest filename"):
                validate_files([name])
        stage = self.root / "stage"
        stage.mkdir()
        (self.out / "base.bin").write_bytes(b"weights")
        with patch("os.link", side_effect=OSError(errno.EXDEV, "cross-device")):
            stage_base(self.out, stage, ["base.bin"])
        self.assertEqual((stage / "base.bin").read_bytes(), b"weights")
        self.assertFalse((stage / "base.bin").samefile(self.out / "base.bin"))

    def test_external_sidecar_assets(self):
        stage = self.root / "stage"
        stage.mkdir()
        checkpoint = self.root / "weights.safetensors"
        checkpoint.write_bytes(b"weights")
        (self.out / "ngram.json").write_text(json.dumps({"shards": [{"file": str(checkpoint), "w": 2}]}))
        (self.out / "overlays").mkdir()
        sidecar = Path("overlays/old.manifest.json")
        (self.out / sidecar).write_text(json.dumps({"files": ["../weights.safetensors"]}))
        stage_base(self.out, stage, [])
        shard = json.loads((stage / "ngram.json").read_text())["shards"][0]
        self.assertEqual(shard["w"], 2)
        validate_files([shard["file"]])
        self.assertEqual(json.loads((stage / sidecar).read_text())["files"], [shard["file"]])
        checkpoint.unlink()
        self.assertEqual((stage / shard["file"]).read_bytes(), b"weights")

    def test_qwen_layouts(self):
        for role in ("dense", "expert"):
            for bits in (4, 8):
                for gs in (64, 128):
                    self.assertEqual(layout("qwen", role, str(bits), str(gs), "test"), (bits, gs))
        self.assertEqual(layout("qwen", "dense", 16, 32, "test"), (16, 32))
        with self.assertRaisesRegex(SystemExit, "unsupported qwen expert"):
            layout("qwen", "expert", 16, 32, "test")
        with self.assertRaisesRegex(SystemExit, "L0.attn.o"):
            validate_weights({"tensors": {"L0.attn.o": dict(kind="w", bits=4, gs=32)}})

    def test_unsupported_overlay_layout(self):
        for bits, gs in (("4", "32"), ("6", "128"), ("8", "bad")):
            dest = self.root / "overlay"
            result = subprocess.run([sys.executable, ROOT / "convert/overlay.py", self.root, self.out,
                                     dest, "missing.pt", bits, gs, ".*"], text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Supported: W4g64, W4g128, W8g64, W8g128", result.stderr)
            self.assertFalse(dest.exists())

    @unittest.skipUnless(torch, "requires conversion dependencies")
    def test_unsupported_mtp_layout(self):
        for bits, gs in (("4", "32"), ("6", "128"), ("16", "32")):
            env = dict(os.environ, DANKATTN_MTP_EXPERT_BITS=bits, DANKATTN_EXPERT_GS=gs)
            result = subprocess.run([sys.executable, ROOT / "convert/pack_mtp.py", self.root, self.out],
                                    env=env, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("MTP_EXPERT_BITS/EXPERT_GS", result.stderr)
            self.assertIn("Supported: W4g64, W4g128, W8g64, W8g128", result.stderr)
            self.assertEqual(self.snapshot(), {})

    @unittest.skipUnless(torch, "requires conversion dependencies")
    def test_overlay_cli(self):
        name = "L0.attn.o"
        weight = "model.language_model.layers.0.self_attn.o_proj.weight"
        save_file({weight: torch.ones(32, 128)}, self.root / "weights.safetensors")
        (self.root / "model.safetensors.index.json").write_text(json.dumps(
            {"weight_map": {weight: "weights.safetensors"}}))
        torch.save({"s": {}}, self.root / "calib.pt")
        (self.out / "base.bin").write_bytes(b"base")
        dest = self.root / "overlay"
        cmd = [sys.executable, ROOT / "convert/overlay.py", self.root, self.out, dest,
               self.root / "calib.pt", "4", "64"]
        for bad in ("embed", "L0.unknown"):
            t = dict(file=0, off=0, bytes=4, N=32)
            self.manifest.write_text(json.dumps(dict(format="opus-pack-v0", files=["base.bin"], config={},
                tensors={name: t, bad: t}, rel_mse={}, precision="base")))
            result = subprocess.run([*cmd, ".*"], text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(bad, result.stderr)
            self.assertFalse(dest.exists())
        assets = {"tokenizer.json": "{}", "chat_template.jinja": "template",
                  "ngram.json": json.dumps({"shards": [{"file": "table.bin"}]}), "table.bin": "data",
                  "dflash2_manifest.json": json.dumps({"files": ["draft.bin"]}), "draft.bin": "draft"}
        for path, data in assets.items():
            (self.out / path).write_text(data)
        before = self.manifest.read_bytes()
        result = subprocess.run([*cmd, name, "--sidecar", "test"], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        check(dest)
        check(self.out, "overlays/test.manifest.json")
        self.assertEqual(self.manifest.read_bytes(), before)
        side = json.loads((self.out / "overlays/test.manifest.json").read_text())
        man = json.loads((dest / "manifest.json").read_text())
        for pack, doc in ((dest, man), (self.out, side)):
            for shard in doc["files"]:
                self.assertNotRegex(shard, r"[/\\]|\.\.")
                self.assertTrue((pack / shard).is_file())
        self.assertEqual(man["tensors"][name]["gs"], 64)
        self.assertTrue((dest / "base.bin").samefile(self.out / "base.bin"))
        for path, data in assets.items():
            self.assertEqual((dest / path).read_text(), data)
        self.assertEqual(side["tensors"][name]["file"], 0)
        self.assertTrue((self.out / side["files"][0]).samefile(dest / "pack-ovl-00.bin"))

        chained = self.root / "chained"
        original = (dest / "pack-ovl-00.bin").read_bytes()
        subprocess.run([*cmd[:3], dest, chained, cmd[5], "8", "128", name],
                       check=True, capture_output=True)
        check(chained)
        self.assertEqual((dest / "pack-ovl-00.bin").read_bytes(), original)
        self.assertTrue((chained / "pack-ovl-01.bin").is_file())

        # A second conversion into the same directory must preserve the first sidecar.
        from convert import overlay
        args = [str(x) for x in [*cmd[2:6], "8", "128", name, "--sidecar", "second"]]
        overlay.main(args.copy())
        self.assertEqual((self.out / side["files"][0]).read_bytes(), original)
        self.assertEqual((dest / "pack-ovl-00.bin").read_bytes(), original)
        second = json.loads((self.out / "overlays/second.manifest.json").read_text())
        self.assertNotEqual(side["files"], second["files"])
        self.assertEqual(second["tensors"][name]["bits"], 8)

        def snapshot():
            return {p: p.read_bytes() for root in (self.out, dest) for p in root.rglob("*") if p.is_file()}

        before = snapshot()
        for target in ("convert.overlay.write_overlay_manifest", "tools.pack_install.exchange"):
            with patch(target, side_effect=OSError("publish failed")), self.assertRaisesRegex(OSError, "publish failed"):
                overlay.main(args.copy())
            self.assertEqual(snapshot(), before)

    def test_overlay_ownership(self):
        man = dict(files=["base.bin", "pack-mtp-00.bin", "pack-dh-00.bin"],
                   tensors={"MTP.old": dict(file=1), "MTP.lm_head_sub": dict(file=2, sfile=2)},
                   rel_mse={"MTP.old": 1, "MTP.lm_head_sub": 2})
        writer = SimpleNamespace(files=["pack-mtp-00.bin"], tensors={"MTP.new": dict(file=0, sfile=0)})
        replace_overlay(man, "pack-mtp-", writer, {"MTP.new": 3})
        self.assertEqual(man["tensors"], {"MTP.lm_head_sub": dict(file=1, sfile=1),
                                          "MTP.new": dict(file=2, sfile=2)})
        self.assertEqual(man["rel_mse"], {"MTP.lm_head_sub": 2, "MTP.new": 3})

    def test_commit_failures(self):
        self.manifest.write_text(json.dumps(dict(format="opus-pack-v0", files=["a"],
                                               tensors={"w": dict(file=0, off=0, bytes=3)})))
        (self.out / "a").write_bytes(b"old")
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "short shard"):
            with conversion(self.out, check) as stage:
                (stage / "a").write_bytes(b"x")
        self.assertEqual(before, self.snapshot())
        with patch("tools.pack_install.exchange", side_effect=OSError("swap failed")):
            with self.assertRaisesRegex(OSError, "swap failed"):
                with conversion(self.out, check) as stage:
                    (stage / "a").write_bytes(b"new")
        self.assertEqual(before, self.snapshot())
        self.assertEqual(list(self.root.iterdir()), [self.out])

    def test_aborted_first_conversion(self):
        dest = self.root / "new"
        with self.assertRaises(KeyboardInterrupt):
            with conversion(dest, check) as stage:
                (stage / "pack-00.bin").write_bytes(b"partial")
                raise KeyboardInterrupt
        self.assertEqual(list(self.root.iterdir()), [self.out])

    def test_concurrent_manifest_change(self):
        self.manifest.write_text(json.dumps(dict(format="opus-pack-v0")))
        concurrent = json.dumps(dict(format="opus-pack-v0", generation=2)).encode()
        with self.assertRaisesRegex(RuntimeError, "changed during conversion"):
            with conversion(self.out, lambda stage: None) as stage:
                (stage / "manifest.json").write_bytes(b"staged")
                self.manifest.write_bytes(concurrent)
        self.assertEqual(self.manifest.read_bytes(), concurrent)

    def qwen(self, script, keys, missing=None):
        tensors = {key: torch.randn((1, 32, 128) if ".experts." in key else (32, 128)) for key in keys}
        save_file(tensors, self.root / "model.safetensors")
        index = {key: "model.safetensors" for key in keys}
        (self.root / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=index)))
        before = self.snapshot()
        result = subprocess.run([sys.executable, ROOT / "convert" / script, self.root, self.out],
                                capture_output=True, text=True, timeout=60)
        if missing:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(missing, result.stderr)
            self.assertEqual(self.snapshot(), before)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
        check(self.out)

    @unittest.skipUnless(torch, "requires conversion dependencies")
    def test_qwen_reruns(self):
        cfg = dict(hidden_size=128, hc_count=1, hc_lowrank=32, vocab_size=128)
        (self.out / "base.bin").write_bytes(b"base")
        self.manifest.write_text(json.dumps(dict(format="opus-pack-v0", files=["base.bin"], config=cfg,
                                               tensors={"base": dict(file=0, off=0, bytes=4)}, rel_mse={})))
        p = "mtp.layers.0."
        keys = []
        for prefix in [p + "attn_hyper_connection.", p + "mlp_hyper_connection.", "mtp.hyper_connection_mixer."]:
            keys += [prefix + k + ".weight" for k in ("input_mix_weight_down", "input_mix_weight_up", "hc_norm")]
        keys += [p + "self_attn." + k + ".weight" for k in (
            "q_proj", "k_proj", "v_proj", "indexer.index_qk_proj", "o_proj", "q_norm", "k_norm",
            "indexer.q_layernorm", "indexer.k_layernorm")]
        keys += [p + "mlp." + k + ".weight" for k in (
            "gate", "shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert_gate", "shared_expert.down_proj")]
        keys += [p + "mlp.experts." + k for k in ("gate_up_proj", "down_proj")]
        keys += [k + ".weight" for k in ("mtp.fc_embedding", "mtp.fc_hidden", "mtp.pre_fc_norm_embedding",
                                        "lm_head", "mtp.pre_fc_norm_hidden")]
        self.qwen("pack_mtp.py", keys)
        self.qwen("pack_mtp.py", keys[:1], keys[1])

        cfg.update(num_hidden_layers=0, num_attention_heads=1, num_key_value_heads=1,
                   intermediate_size=128, head_dim=128, sliding_window=128,
                   dflash_config=dict(block_size=1, mask_token_id=1, conv_kernel_size=1,
                                      conv_group_size=1, target_layer_ids=[0]))
        (self.root / "config.json").write_text(json.dumps(cfg))
        self.qwen("pack_dflash2.py", ["fc.weight", "hidden_norm.weight", "norm.weight"])
        self.qwen("pack_dflash2.py", ["fc.weight"], "hidden_norm.weight")
        overlay = (self.out / "pack-df2-00.bin").read_bytes()
        self.qwen("pack_mtp.py", keys)
        self.assertEqual(json.loads(self.manifest.read_text())["files"], ["base.bin", "pack-mtp-00.bin"])
        self.assertEqual((self.out / "pack-df2-00.bin").read_bytes(), overlay)
        check(self.out, "dflash2_manifest.json")

        # Draft heads share the MTP namespace but own different shards.
        from tokenizers import Tokenizer, models
        from convert.pack import Writer
        Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>")).save(str(self.root / "tokenizer.json"))
        draft = ROOT / "convert/draft_head.py"
        args = [str(draft), str(self.root), str(self.out), "32"]
        for _ in range(2):
            subprocess.run([sys.executable, *args], check=True, capture_output=True, timeout=60)
        before = self.snapshot()
        with patch.object(sys, "argv", args), patch.object(Writer, "raw", side_effect=OSError("ID write")):
            with self.assertRaisesRegex(OSError, "ID write"):
                runpy.run_path(str(draft))
        self.assertEqual(before, self.snapshot())

        subprocess.run([sys.executable, ROOT / "convert/pack_mtp.py", self.root, self.out],
                       check=True, capture_output=True, timeout=60)
        check(self.out)
        man = json.loads(self.manifest.read_text())
        self.assertEqual(man["files"], ["base.bin", "pack-dh-00.bin", "pack-mtp-00.bin"])
        self.assertEqual((self.out / "pack-dh-00.bin").read_bytes(), before["pack-dh-00.bin"])
        for key in ("MTP.lm_head_sub", "MTP.lm_head_sub_ids"):
            self.assertEqual(man["tensors"][key]["file"], 1)
        self.assertEqual(man["tensors"]["MTP.lm_head_sub"]["sfile"], 1)
        self.assertIn("MTP.lm_head_sub", man["rel_mse"])

    @unittest.skipUnless(torch, "requires conversion dependencies")
    def test_stripped_mx_half_loss(self):
        import io
        from nemochonk.convert import verify_pack as verify

        source = SimpleNamespace(info={"weight": (None, None, [32, 32])})
        scale = torch.full((32, 1), 2.0 ** -26)
        ck = SimpleNamespace(get=lambda key, *_: scale if key == "qscale_weight" else torch.ones(32, 32))
        ref = SimpleNamespace(mxfp8_weight=lambda x, s: x * s)
        d = dict(bits=80, K=32, source="weight", experts=1, shape=[32, 32],
                 off=0, aux_off=1024, soff=1056, sbytes=0)
        raw = bytes([56]) * 1024 + bytes([101]) * 32
        self.assertEqual(verify.check_tensor(io.BytesIO(raw), d, source, ref, ck), 1024)
        d["sbytes"] = 64
        self.assertEqual(verify.check_tensor(io.BytesIO(raw + bytes(64)), d, source, ref, ck), 1024)
        with self.assertRaises(AssertionError):
            verify.check_tensor(io.BytesIO(raw + bytes([1]) * 64), d, source, ref, ck)

    @unittest.skipUnless(torch, "requires conversion dependencies")
    def test_nemochonk_rerun(self):
        from nemochonk.convert import pack_nemochonk as nc, pack_vision as vision

        class Source:
            table = [{}] * 40
            shards = []
            info = {"w": (None, None, [32])}
            value = 1.0

            def read(self, *args):
                return torch.full((32,), self.value)

        source = Source()
        source.root = self.root
        for name in (nc.INDEX, "params.json", "tekken.json"):
            (self.root / name).write_text("{}")
        with patch.object(nc, "trunk", return_value=[("w", "w", 32)]), \
                patch.object(vision, "vision", return_value=[("vit.w", "w", 32)]):
            nc.pack(source, self.out, 1, False)
            vision.pack_vision(source, self.out)
            before = self.snapshot()
            source.value = 2.0
            (self.root / "params.json").write_text('{"changed":true}')
            with self.assertRaisesRegex(KeyError, "mtp_norm_e"):
                nc.pack(source, self.out, 1, True)
            self.assertEqual(self.snapshot(), before)
            with patch.object(nc, "save", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    vision.pack_vision(source, self.out)
            self.assertEqual(self.snapshot(), before)
            nc.pack(source, self.out, 1, False)
            m = nc.check_pack(self.out)
            self.assertNotEqual(before["pack-00.bin"], (self.out / "pack-00.bin").read_bytes())
            self.assertEqual(m["overlays"]["vision"], "pack-vision-00.bin")
            self.assertEqual(before["pack-vision-00.bin"], (self.out / "pack-vision-00.bin").read_bytes())

            shard = self.out / m["overlays"]["vision"]
            with shard.open("r+b") as f:
                f.seek(nc.HEADER.size)
                f.write(b"X")
            corrupted = self.snapshot()
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                nc.pack(source, self.out, 1, False)
            self.assertEqual(self.snapshot(), corrupted)

            # Replacing vision must also authenticate a retained MTP shard.
            with patch.object(nc, "draft", return_value=[("mtp.w", "w", 32)]):
                shard.write_bytes(before["pack-vision-00.bin"])
                m = nc.pack(source, self.out, 1, True)
            with (self.out / m["overlays"]["mtp"]).open("r+b") as f:
                f.seek(nc.HEADER.size)
                f.write(b"X")
            corrupted = self.snapshot()
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                vision.pack_vision(source, self.out)
            self.assertEqual(self.snapshot(), corrupted)


if __name__ == "__main__":
    unittest.main(verbosity=2)
