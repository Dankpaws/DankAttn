"""Offline CLI regression tests for an interrupted download with its manifest already present."""

import base64
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

SRC = Path(os.environ.get("SOURCE", Path(__file__).resolve().parent.parent))
NAME = "pack-qwen4-35b-w4g64-cal"


class PackCheck(unittest.TestCase):
    def setUp(self):
        sandbox = tempfile.TemporaryDirectory(prefix="pack check ")
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)
        self.env = dict(
            HOME=str(self.root), DANKATTN_HOME=str(self.root), PYTHON=sys.executable, PATH=os.environ["PATH"]
        )
        self.pack = self.root / "models" / NAME
        self.pack.mkdir(parents=True)
        self.manifest = self.pack / "manifest.json"
        weight = dict(kind="w", N=1, K=6, bits=4, gs=6, experts=1,
                      file=0, off=1, bytes=3, sfile=1, soff=0, sbytes=2)
        raw = dict(kind="raw", shape=[1], dtype="bf16", file=0, off=0, bytes=2)
        tensors = dict.fromkeys(("mix.dn", "mix.up", "lm_head"), weight)
        tensors.update(dict.fromkeys(("mix.norm", "embed"), raw))
        for prefix in ("L0.", "L1."):
            for name in "ahc.dn ahc.up mhc.dn mhc.up attn.in attn.o moe.in moe.sdown moe.gu moe.dn ple.kv".split():
                tensors[prefix + name] = weight
            for name in ("ahc.norm mhc.norm attn.q_norm attn.k_norm attn.indexer.q_layernorm "
                         "attn.indexer.k_layernorm ple.norm_key ple.norm_query ple.norm_conv ple.conv").split():
                tensors[prefix + name] = raw
        self.manifest.write_text(
            json.dumps(
                {
                    "format": "opus-pack-v0",
                    "config": dict(hidden_size=32, num_hidden_layers=2, vocab_size=32,
                                   hc_count=2, hc_lowrank=8, layer_types=["full_attention"] * 2,
                                   rope_parameters=dict(rope_theta=10000, partial_rotary_factor=0.5),
                                   num_attention_heads=1, num_key_value_heads=1, head_dim=32,
                                   indexer_n_heads=1, indexer_head_dim=8, indexer_compress_ratio=2,
                                   indexer_budget=32, linear_num_key_heads=1, linear_num_value_heads=1,
                                   linear_key_head_dim=8, linear_value_head_dim=8, hidden_act="silu",
                                   num_experts=2, num_experts_per_tok=1, moe_intermediate_size=32),
                    "files": ["shard.bin", "scale.bin"],
                    "tensors": tensors,
                }
            )
        )
        (self.pack / "tokenizer.json").write_text(json.dumps({
            "version": "1.0", "model": {"type": "WordLevel", "vocab": {"<unk>": 0}, "unk_token": "<unk>"}
        }))
        (self.pack / "chat_template.jinja").write_text("{{ messages[0].content }}")
        self.shard = self.pack / "shard.bin"
        self.scale = self.pack / "scale.bin"
        self.shard.write_bytes(b"abcd")
        (self.root / "tools").mkdir()
        if (SRC / "tools/check_pack.py").exists():
            (self.root / "tools/check_pack.py").symlink_to(SRC / "tools/check_pack.py")
        (self.root / "tools/pack_install.py").symlink_to(SRC / "tools/pack_install.py")
        (self.root / "fixture.json").write_bytes(self.manifest.read_bytes())
        (self.root / ".venv/bin").mkdir(parents=True)
        (self.root / ".venv/bin/python").symlink_to(sys.executable)
        (self.root / "server").mkdir()
        (self.root / "server/selfcheck.py").touch()
        assets = self.root / "assets"
        assets.mkdir()
        for name in ("tokenizer.json", "chat_template.jinja"):
            (assets / name).write_bytes((self.pack / name).read_bytes())
        # The fake engine and downloader stay in this test's home and never make requests.
        for filename, code in [
            (
                ".venv/bin/hf",
                '#!/bin/sh\necho fetch >> "$HOME/calls"\n'
                'cp "$HOME/fixture.json" "$4/manifest.json"\n'
                'cp "$HOME/assets/"* "$4/"\n'
                'printf wxyz > "$4/shard.bin"\n'
                'if [ "$REPAIR" = fail ]; then exit 73; fi\n'
                'if [ "$REPAIR" = 1 ]; then printf xy > "$4/scale.bin"; fi\n',
            ),
            ("build/dankattn", "#!/bin/sh\nexit 2\n"),
            ("server/dankattn_server.py", 'print("simulated start")\n'),
        ]:
            p = self.root / filename
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(code)
            p.chmod(0o700)

    def cli(self, *args, repair="0"):
        return subprocess.run(
            ["sh", SRC / "bin/dankattn", *args],
            cwd=self.root,
            env={**self.env, "REPAIR": repair},
            capture_output=True,
            text=True,
            timeout=15,
        )

    def test_bad_runtime_assets_preserve_install(self):
        self.scale.write_bytes(b"ab")
        assets = self.root / "assets"
        for name in ("tokenizer.json", "chat_template.jinja", "dflash2_manifest.json"):
            with self.subTest(name=name):
                path = assets / name
                path.write_text("{%" if name.endswith(".jinja") else "{")
                result = self.cli("pull", "qwen4", repair="1")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(name, result.stderr)
                self.assertEqual(self.shard.read_bytes(), b"abcd")
                self.assertEqual(len(list(self.pack.parent.glob(".pull-*"))), 1)
                path.unlink()
                if (self.pack / name).exists():
                    path.write_bytes((self.pack / name).read_bytes())

    def test_config_and_weight_contract(self):
        self.scale.write_bytes(b"ab")
        valid = json.loads(self.manifest.read_text())
        for change in (dict(config={}), dict(requires=["future"]), dict(act_dtype="fp8")):
            self.manifest.write_text(json.dumps({**valid, **change}))
            self.assertNotEqual(self.cli("doctor").returncode, 0)
        t = valid["tensors"]["lm_head"]
        for change in (dict(bytes=0), dict(sbytes=0), dict(bits=16, K=1, sbytes=0)):
            self.manifest.write_text(json.dumps({**valid, "tensors": {**valid["tensors"], "lm_head": {**t, **change}}}))
            self.assertEqual(self.cli("doctor").returncode == 0, "bits" in change)

    def test_engram_extents(self):
        self.scale.write_bytes(b"ab")
        pack = self.pack.rename(self.pack.parent / "pack-v4-h128-w6")
        man = json.loads((pack / "manifest.json").read_text())
        man.update(format="opus-hy4-pack-v0", engram={"L0": dict(mult=[1, 3, 5], primes=[2] * 16, offsets=[0] * 16)})
        man["config"].update(hc_mult=2, n_routed_experts=2)
        (pack / "manifest.json").write_text(json.dumps(man))
        self.assertIn("engram_table", self.cli("doctor").stdout)
        for dtype, width in (("u4_g32", 60), ("f8_e4m3", 96)):
            man["engram_table"] = dict(path="engram.bin", offset=1, rows=2, dtype=dtype)
            (pack / "manifest.json").write_text(json.dumps(man))
            (pack / "engram.bin").write_bytes(bytes(2 * width))
            self.assertIn("short Engram", self.cli("doctor").stdout)
            (pack / "engram.bin").write_bytes(bytes(2 * width + 1))
            self.assertEqual(self.cli("doctor").returncode, 0)

    def test_family_assets(self):
        self.scale.write_bytes(b"ab")
        manifest = json.loads(self.manifest.read_text())
        (self.pack / "chat_template.jinja").unlink()
        for fmt in ("opus-hy4-pack-v0", "dankattn-inkling2-v1", "dankattn-ernie55-v1"):
            with self.subTest(fmt=fmt):
                manifest["format"] = fmt
                manifest.update(H=32, HC=2, nL=2, vocab=32, E=2, topk=1, nh=1, hd=32)
                self.manifest.write_text(json.dumps(manifest))
                result = subprocess.run([sys.executable, SRC / "tools/check_pack.py", self.pack],
                                        capture_output=True, text=True)
                if fmt == "dankattn-ernie55-v1":
                    self.assertEqual(result.returncode, 0, result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("chat_template.jinja", result.stderr)

    def test_nonempty_invalid_assets(self):
        manifest = json.loads(self.manifest.read_text())
        for fmt in ("opus-hy4-pack-v0", "dankattn-inkling2-v1", "dankattn-ernie55-v1", "nemochonk"):
            manifest["format"] = fmt
            self.manifest.write_text(json.dumps(manifest))
            names = ["tekken.json"] if fmt == "nemochonk" else ["tokenizer.json"]
            if fmt in ("opus-hy4-pack-v0", "dankattn-inkling2-v1"):
                names.append("chat_template.jinja")
            for name in names:
                asset = self.pack / name
                asset.write_text("{%" if name.endswith(".jinja") else "{}")
                result = subprocess.run([sys.executable, SRC / "tools/check_pack.py", self.pack],
                                        capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(name, result.stderr)
                if name != "tekken.json":
                    asset.write_bytes((self.root / "assets" / name).read_bytes())

    def test_flat_shards_only(self):
        self.scale.write_bytes(b"ab")
        base = self.pack.parent / "base"
        base.mkdir()
        (base / "pack-00.bin").write_bytes(b"abcd")
        manifest = json.loads(self.manifest.read_text())
        for name in ("../base/pack-00.bin", "nested/a", "a\\b", "a..b", "", ".", " x", "x ", "a\tb"):
            with self.subTest(name=name):
                manifest["files"][0] = name
                self.manifest.write_text(json.dumps(manifest))
                self.assertIn("invalid shard name", self.cli("doctor").stdout)

    def test_dflash2_sidecar(self):
        self.scale.write_bytes(b"ab")
        side = self.pack / "dflash2_manifest.json"
        data = dict(files=["draft.bin"], tensors={"draft": dict(kind="raw", dtype="bf16", shape=[1], file=0, off=0, bytes=2)})
        side.write_text(json.dumps(data))
        self.assertIn("dflash2_config", self.cli("doctor").stdout)
        data["dflash2_config"] = {"block_size": 8, "num_hidden_layers": 1}
        side.write_text(json.dumps(data))
        self.assertIn("missing shard draft.bin", self.cli("doctor").stdout)
        (self.pack / "draft.bin").write_bytes(b"x")
        self.assertIn("short shard draft.bin", self.cli("doctor").stdout)
        (self.pack / "draft.bin").write_bytes(b"xy")
        self.assertEqual(self.cli("doctor").returncode, 0)

    def test_ple_table(self):
        self.scale.write_bytes(b"ab")
        manifest = json.loads(self.manifest.read_text())
        manifest["config"]["ple_layer_ids"] = [2]
        self.manifest.write_text(json.dumps(manifest))
        self.assertIn("ngram.json", self.cli("doctor").stdout)
        table = dict(dim=8, group=8, ngram_size=2, heads_per_ngram=1, head_sizes=[1],
                     head_offsets=[0], mult=[1, 3], eos=0,
                     shards=[dict(file="ngram.bin", rows=1, w=0, s=4, b=6)])
        (self.pack / "ngram.json").write_text(json.dumps(table))
        self.assertIn("missing ngram shard ngram.bin", self.cli("doctor").stdout)
        (self.pack / "ngram.bin").write_bytes(bytes(7))
        self.assertIn("invalid b range", self.cli("doctor").stdout)
        (self.pack / "ngram.bin").write_bytes(bytes(8))
        self.assertEqual(self.cli("doctor").returncode, 0)

        external = self.root / "checkpoint.safetensors"
        external.write_bytes(bytes(16))
        table.update(bits=16, requires=["ngram_bf16"], shards=[dict(file=str(external), rows=1, w=0)])
        (self.pack / "ngram.json").write_text(json.dumps(table))
        self.assertEqual(self.cli("doctor").returncode, 0)
        (self.root / "assets/ngram.json").write_text(json.dumps(table))
        self.assertIn("invalid shard name", self.cli("pull", "qwen4", repair="1").stderr)
        for bad in (dict(mult=[]), dict(head_sizes=[2]), dict(requires=["future"])):
            (self.pack / "ngram.json").write_text(json.dumps({**table, **bad}))
            self.assertNotEqual(self.cli("doctor").returncode, 0)

    def test_nemochonk_assets_and_overlay(self):
        pack = self.pack.rename(self.pack.parent / "nemochonk-pack")
        tensor = dict(name="final.norm", bits=16, gs=0, experts=1, shape=[8], file=0,
                      off=32, bytes=16, soff=0, sbytes=0, aux_off=0, aux_bytes=0)
        data = struct.pack("<8sIIQQ", b"NEMOPK01", 1, 1, 48, 192) + bytes(16)
        data += struct.pack("<64sIIII4I6Q", b"final.norm", 16, 0, 1, 1, 8, 0, 0, 0, 32, 16, 0, 0, 0, 0)
        (pack / "pack-00.bin").write_bytes(data)
        m = dict(engine="nemochonk", format_version=1, n_blocks=40, n_layers_packed=40,
                 files=["pack-00.bin"], tensors=[tensor], overlays={})
        (pack / "manifest.json").write_text(json.dumps(m))
        self.assertIn("tekken.json", self.cli("doctor").stdout)
        (pack / "tekken.json").write_text(json.dumps(dict(
            config=dict(version="v15", default_vocab_size=320, default_num_special_tokens=64, pattern="(?s).+"),
            special_tokens=[dict(rank=0, token_str="<unk>")],
            vocab=[dict(rank=i, token_bytes=base64.b64encode(bytes([i])).decode()) for i in range(256)])))
        self.assertEqual(self.cli("doctor").returncode, 0)
        m["overlays"]["mtp"] = "pack-mtp-00.bin"
        (pack / "manifest.json").write_text(json.dumps(m))
        self.assertIn("inconsistent mtp overlay", self.cli("doctor").stdout)

    def test_setup_failure_blocks_existing_binary(self):
        self.scale.write_bytes(b"ab")
        (self.root / "build/.setup-incomplete").touch()
        p = self.cli("run", "qwen4-35b")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("Rerun dankattn update", p.stderr)
        self.assertNotIn("simulated start", p.stdout)

    def test_relative_pack_survives_chdir(self):
        self.scale.write_bytes(b"ab")
        (self.root / "server/dankattn_server.py").write_text(
            "import sys, pathlib\nprint(pathlib.Path(sys.argv[sys.argv.index('--pack')+1]).resolve())\n")
        p = subprocess.run(["sh", SRC / "bin/dankattn", "run", "qwen4-35b", "--pack", NAME],
                           cwd=self.pack.parent, env=self.env, text=True, capture_output=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn(str(self.pack.resolve()), p.stdout)

    def test_support_labels_and_legacy_alias(self):
        for command in ("models", "doctor", "help"):
            packs = self.cli(command).stdout.split("Active packs", 1)[1]
            active, legacy = packs.split("Legacy packs", 1)
            for name in ("qwen4-35b-prime", "qwen4-35b", "nemochonk"):
                self.assertRegex(active, rf"(?m)^  {name}[: ]")
            for name in ("qwen4-35b-w8", "hy4", "inkling2", "ernie55"):
                self.assertIn(name, legacy)
                self.assertNotIn(name, active)
        self.scale.write_bytes(b"ab")
        self.pack.rename(self.pack.parent / "pack-qwen4-35b-e8m8-dh64")
        for name in ("qwen4-w8", "qwen4-35b-w8"):
            result = self.cli("run", name)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("simulated start", result.stdout)
            self.assertEqual(result.stderr.count("is a legacy pack"), 1)

    def test_doctor_partial_and_complete(self):
        p = self.cli("doctor")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("missing shard scale.bin", p.stdout)
        self.assertIn("dankattn pull qwen4-35b", p.stdout)
        self.assertNotIn(": installed (", self.cli("models").stdout)
        self.scale.write_bytes(b"ab")
        p = self.cli("doctor")
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertIn(": installed (", p.stdout)

    def test_detect_short_weight_and_scale(self):
        self.scale.write_bytes(b"a")
        self.assertIn("short shard scale.bin", self.cli("doctor").stdout)
        self.scale.write_bytes(b"ab")
        self.shard.write_bytes(b"abc")
        self.assertIn("short shard shard.bin", self.cli("doctor").stdout)

    def test_malformed_manifest(self):
        for text in ["{", "[]", '{"files":["shard.bin"],"tensors":{"t":{"file":-1,"off":0,"bytes":4}}}']:
            self.manifest.write_text(text)
            self.assertIn("incomplete (", self.cli("models").stdout)

    def test_pull_requires_complete_files(self):
        p = self.cli("pull", "qwen4")
        self.assertNotEqual(p.returncode, 0)
        self.assertNotIn("Ready:", p.stdout)
        p = self.cli("pull", "qwen4", repair="1")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("Ready:", p.stdout)

    def test_failed_pull_preserves_install(self):
        self.scale.write_bytes(b"ab")
        for mode, status in (("fail", 73), ("0", 1)):
            with self.subTest(mode=mode):
                result = self.cli("pull", "org/repo", "--dir", self.pack, repair=mode)
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertEqual(self.shard.read_bytes(), b"abcd")
                self.assertEqual(self.scale.read_bytes(), b"ab")
                self.assertEqual(len(list(self.pack.parent.glob(".pull-*"))), 1)

    def test_resume_is_scoped_to_repo_and_revision(self):
        dest = self.root / "target"
        for repo, revision, count in (("org/a", "one", 1), ("org/a", "one", 1),
                                      ("org/b", "one", 2), ("org/b", "two", 3)):
            result = self.cli("pull", repo, "--dir", dest, "--revision", revision, repair="fail")
            self.assertEqual(result.returncode, 73)
            self.assertEqual(len(list(self.root.glob(".pull-*"))), count)

    def test_path_and_python_downloaders(self):
        hf = self.root / ".venv/bin/hf"
        hf.rename(self.root / "hf")
        self.env["PATH"] = str(self.root) + os.pathsep + os.environ["PATH"]
        result = self.cli("pull", "qwen4", repair="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.shard.read_bytes(), b"wxyz")
        (self.root / "hf").unlink()
        self.env["PATH"] = "/usr/bin:/bin"
        self.env["PYTHONPATH"] = str(self.root)
        (self.root / "huggingface_hub.py").write_text(
            "from pathlib import Path\n"
            "def snapshot_download(repo_id, local_dir):\n"
            "    (Path(local_dir) / 'shard.bin').write_bytes(b'x')\n"
            "    raise SystemExit(73)\n"
        )
        result = self.cli("pull", "qwen4")
        self.assertEqual(result.returncode, 73, result.stderr)
        self.assertEqual(self.shard.read_bytes(), b"wxyz")

    def test_exchange_failure_preserves_install(self):
        self.scale.write_bytes(b"ab")
        # Simulate a filesystem without atomic directory exchange.
        self.env["PYTHONPATH"] = str(self.root / "tools")
        (self.root / "tools/ctypes.py").write_text("def CDLL(*args, **kwargs): return object()\n")
        result = self.cli("pull", "qwen4", repair="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Atomic pack exchange unavailable", result.stderr)
        self.assertEqual(self.shard.read_bytes(), b"abcd")
        self.assertEqual(len(list(self.pack.parent.glob(".pull-*"))), 1)

    def test_fresh_pull_and_replacement(self):
        dest = self.root / "custom packs" / "test"
        args = ("pull", "org/repo", "--dir", dest)
        self.assertEqual(self.cli(*args, repair="fail").returncode, 73)
        stage, = dest.parent.glob(".pull-*")
        self.assertTrue((stage / "shard.bin").exists())
        for _ in range(2):
            result = self.cli(*args, repair="1")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((dest / "shard.bin").read_bytes(), b"wxyz")
            self.assertFalse((dest / "stale.bin").exists())
            self.assertEqual(list(dest.parent.iterdir()), [dest])
            (dest / "stale.bin").touch()

    def test_pull_refuses_unrelated_directory_and_symlink(self):
        custom = self.root / "custom"
        custom.mkdir()
        (custom / "manifest.json").write_text("{}")
        link = self.root / "link"
        link.symlink_to(self.pack)
        for dest in (custom, link):
            result = self.cli("pull", "qwen4", "--dir", dest, repair="1")
            self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "calls").exists())
        self.assertEqual((custom / "manifest.json").read_text(), "{}")
        self.assertTrue(link.is_symlink())

    def test_managed_recovery_preserves_partial_pack(self):
        for index, content in enumerate((None, b'{"format":', b"\xff"), 1):
            if content is None:
                self.manifest.unlink()
            else:
                self.manifest.write_bytes(content)
            self.shard.write_text(str(index))
            failed = self.cli("pull", "qwen4")
            self.assertNotEqual(failed.returncode, 0)
            self.assertEqual(self.shard.read_text(), str(index))
            result = self.cli("run", "qwen4", "--pull", repair="1")
            self.assertEqual(result.returncode, 0, result.stderr)
            backups = list(self.pack.parent.glob("." + NAME + ".backup-*"))
            self.assertEqual(len(backups), index)
            backup, = [path for path in backups if path.name in result.stderr]
            self.assertEqual((backup / "shard.bin").read_text(), str(index))
            old = backup / "manifest.json"
            self.assertEqual(old.read_bytes() if old.exists() else None, content)
            self.assertEqual(self.shard.read_bytes(), b"wxyz")

            self.assertEqual(self.cli("run").returncode, 0)
            self.assertEqual(self.cli("doctor").returncode, 0)

    def test_custom_partial_pack_refused(self):
        custom = self.pack.rename(self.root / "custom")
        manifest = custom / "manifest.json"
        manifest.unlink()
        for content in (None, "{"):
            if content:
                manifest.write_text(content)
            result = self.cli("pull", "qwen4", "--dir", custom, repair="1")
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((self.root / "calls").exists())

    def test_concurrent_publication_aborts_pull(self):
        hf = self.root / ".venv/bin/hf"
        original = hf.read_text()
        self.env["DEST"] = str(self.pack)
        for change in (":", 'printf " " >> "$DEST/manifest.json"',
                       'mv "$DEST" "$HOME/old" && cp -R "$HOME/old" "$DEST"',
                       'mkdir "$DEST" && cp "$HOME/fixture.json" "$DEST/manifest.json"'):
            if change.startswith("mkdir"):
                self.pack.rename(self.root / "previous")
            hf.write_text(original + change + '\nprintf newer > "$DEST/shard.bin"\n')
            result = self.cli("pull", "qwen4", repair="1")
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn("changed during download", result.stderr)
            self.assertEqual(self.shard.read_bytes(), b"newer")
            self.assertEqual(len(list(self.pack.parent.glob(".pull-*"))), 1)

    def test_nemochonk_prime_repository(self):
        result = self.cli("pull", "nemochonk", repair="fail")
        self.assertEqual(result.returncode, 73)
        self.assertIn("Dankpaws/NemoChonk-Nano-95B-A7B-Preview-DankAttn-Prime", result.stdout + result.stderr)

    def test_run_pull_repairs_once(self):
        p = self.cli("run", "qwen4")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("dankattn pull", p.stderr)
        for _ in range(2):
            p = self.cli("run", "qwen4", "--pull", repair="1")
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("simulated start", p.stdout)
        self.assertEqual((self.root / "calls").read_text(), "fetch\n")

    def test_local_pack_never_overwritten(self):
        custom = self.root / "custom"
        self.pack.rename(custom)
        p = self.cli("run", "qwen4", "--pack", custom, "--pull", repair="1")
        self.assertNotEqual(p.returncode, 0)
        self.assertFalse((self.root / "calls").exists())

    def assert_hy4_download(self, variant, *command):
        # Capture the actual downloader arguments, then stop before any transfer or server launch.
        hf = self.root / ".venv/bin/hf"
        hf.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$HOME/args"\nexit 73\n')
        args = self.root / "args"
        args.unlink(missing_ok=True)
        result = self.cli(*command)
        self.assertEqual(result.returncode, 73, result.stderr)
        dest = self.root / "models" / ("pack-" + variant)
        *actual, stage = args.read_text().splitlines()
        self.assertEqual(actual, ["download", "Dankpaws/Hy4-flash-DankAttn-" + variant, "--local-dir"])
        self.assertEqual(Path(stage).parent, dest.parent.resolve())
        self.assertTrue(Path(stage).name.startswith(".pull-"))
        self.assertTrue(Path(stage).is_dir())

    def test_hy4_download_keeps_requested_version(self):
        for name, variant in (("hy4-v3", "g64-gptq-v3"), ("hy4", "v4-h128-w6"), ("hy4-v4", "v4-h128-w6")):
            for command in (("pull", name), ("run", name, "--pull"), ("serve", name, "start", "--pull")):
                with self.subTest(command=command):
                    self.assert_hy4_download(variant, *command)

    def test_incomplete_hy4_v3_retries_v3(self):
        dest = self.root / "models/pack-g64-gptq-v3"
        dest.mkdir()
        manifest = json.loads(self.manifest.read_text())
        manifest["format"] = "opus-hy4-pack-v0"
        (dest / "manifest.json").write_text(json.dumps(manifest))
        for verb in ("run", "serve"):
            with self.subTest(verb=verb):
                result = self.cli(verb, "hy4-v3")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("dankattn pull hy4-v3", result.stderr)
                self.assert_hy4_download("g64-gptq-v3", verb, "hy4-v3", "--pull")

    def test_local_discovery_and_setup(self):
        self.scale.write_bytes(b"ab")
        pack = self.pack.rename(self.pack.parent / "My [Pack]*")
        for key in ("DANKATTN_PACK", "OPUS_PACK"):
            self.assertEqual(self.cli("run").returncode, 0)
            self.env[key] = str(pack)
            self.assertEqual(self.cli("run").returncode, 0)
            self.assertEqual(self.cli("models").stdout.count(": installed ("), 1)
            del self.env[key]
        self.assertEqual(self.cli("doctor").returncode, 0)
        (self.root / "server/selfcheck.py").write_text("raise SystemExit(1)")
        self.assertNotEqual(self.cli("doctor").returncode, 0)
        (self.root / "build/.setup-incomplete").touch()
        self.assertIn("Rerun dankattn update", self.cli("router").stderr)

    def test_vision_and_router(self):
        self.scale.write_bytes(b"ab")
        (self.root / "server/router.py").write_text(
            'DEFAULT_SPECS=[dict(engine=' + repr(str(self.root / "build/dankattn"))
            + ', pack_candidates=[' + repr(NAME) + '])]\nif __name__=="__main__": print("started")\n')
        self.assertIn("started", self.cli("router").stdout)
        vision = self.pack / "vision"
        vision.mkdir()
        meta = dict(vision=dict(layers=1, hidden_size=72, intermediate_size=32, num_heads=1,
                                head_dim=72, spatial_merge_size=2), files=["image.bin"],
                    tensors={"image": dict(kind="raw", dtype="bf16", shape=[1], file=0, off=0, bytes=2)})
        (vision / "manifest.json").write_text(json.dumps(meta))
        self.assertIn("missing shard image.bin", self.cli("router").stderr)
        (vision / "image.bin").write_bytes(b"x")
        self.assertIn("short shard image.bin", self.cli("doctor").stdout)

    def test_nested_conversion(self):
        sys.path.insert(0, str(SRC / "tools"))
        try:
            from pack_install import conversion
        finally:
            sys.path.pop(0)
        assets = self.pack / "overlays"
        assets.mkdir()
        side = assets / "old.json"
        side.write_text("one")
        with conversion(self.pack, lambda _: None) as stage:
            (stage / "overlays").mkdir()
            (stage / "overlays/new.json").touch()
        self.assertEqual(side.read_text(), "one")
        with self.assertRaisesRegex(RuntimeError, "changed"):
            with conversion(self.pack, lambda _: None):
                side.write_text("two")
        with conversion(self.pack, lambda _: None, preserve_existing=False) as stage:
            (stage / "replacement").touch()
        self.assertFalse(assets.exists())

    def test_symlink_pack(self):
        target = self.root / "scale"
        target.write_bytes(b"ab")
        self.scale.symlink_to(target)
        self.assertEqual(self.cli("doctor").returncode, 0)
        target.unlink()
        self.assertNotEqual(self.cli("doctor").returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
