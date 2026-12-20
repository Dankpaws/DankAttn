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
        self.manifest.write_text(
            json.dumps(
                {
                    "format": "opus-pack-v0",
                    "files": ["shard.bin", "scale.bin"],
                    "tensors": {"proj": dict(file=0, off=1, bytes=3, sfile=1, soff=0, sbytes=2)},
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
                if path.exists():
                    path.unlink()
                else:
                    path.write_text("{")
                result = self.cli("pull", "qwen4", repair="1")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(name, result.stderr)
                self.assertEqual(self.shard.read_bytes(), b"abcd")
                self.assertEqual(list(self.pack.parent.iterdir()), [self.pack])
                if (self.pack / name).exists():
                    path.write_bytes((self.pack / name).read_bytes())

    def test_family_assets(self):
        self.scale.write_bytes(b"ab")
        manifest = json.loads(self.manifest.read_text())
        (self.pack / "chat_template.jinja").unlink()
        for fmt in ("opus-hy4-pack-v0", "dankattn-inkling2-v1", "dankattn-ernie55-v1"):
            with self.subTest(fmt=fmt):
                manifest["format"] = fmt
                self.manifest.write_text(json.dumps(manifest))
                result = subprocess.run([sys.executable, SRC / "tools/check_pack.py", self.pack],
                                        capture_output=True, text=True)
                if fmt == "dankattn-ernie55-v1":
                    self.assertEqual(result.returncode, 0, result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("chat_template.jinja", result.stderr)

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
        data = dict(files=["draft.bin"], tensors={"draft": dict(file=0, off=0, bytes=2)})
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
        manifest["config"] = {"ple_layer_ids": [2]}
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
            for name in ("qwen4-35b-prime", "qwen4-35b", "hy4"):
                self.assertRegex(active, rf"(?m)^  {name}[: ]")
            for name in ("qwen4-35b-w8", "inkling2", "ernie55"):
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
                self.assertEqual(list(self.pack.parent.iterdir()), [self.pack])

    def test_path_and_python_downloaders(self):
        hf = self.root / ".venv/bin/hf"
        hf.rename(self.root / "hf")
        self.env["PATH"] = str(self.root) + os.pathsep + os.environ["PATH"]
        result = self.cli("pull", "qwen4", repair="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.shard.read_bytes(), b"wxyz")
        (self.root / "hf").unlink()
        self.env["PATH"] = "/usr/bin:/bin"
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
        self.assertEqual(list(self.pack.parent.iterdir()), [self.pack])

    def test_fresh_pull_and_replacement(self):
        dest = self.root / "custom packs" / "test"
        args = ("pull", "org/repo", "--dir", dest)
        self.assertEqual(self.cli(*args, repair="fail").returncode, 73)
        self.assertEqual(list(dest.parent.iterdir()), [])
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
            backups = list(self.pack.parent.glob(NAME + ".backup-*"))
            self.assertEqual(len(backups), index)
            backup, = [path for path in backups if path.name in result.stderr]
            self.assertEqual((backup / "shard.bin").read_text(), str(index))
            old = backup / "manifest.json"
            self.assertEqual(old.read_bytes() if old.exists() else None, content)
            self.assertEqual(self.shard.read_bytes(), b"wxyz")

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
        for change in ('printf " " >> "$DEST/manifest.json"',
                       'mv "$DEST" "$HOME/old" && cp -R "$HOME/old" "$DEST"',
                       'mkdir "$DEST" && cp "$HOME/fixture.json" "$DEST/manifest.json"'):
            if change.startswith("mkdir"):
                self.pack.rename(self.root / "previous")
            hf.write_text(original + change + '\nprintf newer > "$DEST/shard.bin"\n')
            result = self.cli("pull", "qwen4", repair="1")
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn("changed during download", result.stderr)
            self.assertEqual(self.shard.read_bytes(), b"newer")
            self.assertEqual(list(self.pack.parent.iterdir()), [self.pack])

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
        self.assertFalse(Path(stage).exists())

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

    def test_symlink_pack(self):
        target = self.root / "scale"
        target.write_bytes(b"ab")
        self.scale.symlink_to(target)
        self.assertEqual(self.cli("doctor").returncode, 0)
        target.unlink()
        self.assertNotEqual(self.cli("doctor").returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
