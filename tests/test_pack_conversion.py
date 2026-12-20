"""Offline converter transactions. Full fixtures require torch and safetensors."""
import json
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
from tools.check_pack import check
from tools.pack_install import conversion, replace_overlay

try:
    import torch
    from safetensors.torch import save_file
except ImportError:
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
               self.root / "calib.pt", "4", "32"]
        for bad in ("embed", "L0.unknown"):
            t = dict(file=0, off=0, bytes=4, N=32)
            self.manifest.write_text(json.dumps(dict(format="opus-pack-v0", files=["base.bin"], config={},
                tensors={name: t, bad: t}, rel_mse={}, precision="base")))
            result = subprocess.run([*cmd, ".*"], text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(bad, result.stderr)
            self.assertFalse(dest.exists())
        before = self.manifest.read_bytes()
        result = subprocess.run([*cmd, name, "--sidecar", "test"], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        check(dest)
        check(self.out, "overlays/test.manifest.json")
        self.assertEqual(self.manifest.read_bytes(), before)
        side = json.loads((self.out / "overlays/test.manifest.json").read_text())
        self.assertEqual(side["tensors"][name]["file"], 0)
        self.assertTrue((self.out / side["files"][0]).samefile(dest / "pack-ovl-00.bin"))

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
        with self.assertRaisesRegex(RuntimeError, "Manifest changed"):
            with conversion(self.out, lambda stage: None) as stage:
                (stage / "manifest.json").write_bytes(b"staged")
                self.manifest.write_bytes(b"concurrent")
        self.assertEqual(self.manifest.read_bytes(), b"concurrent")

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
