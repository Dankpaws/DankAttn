"""Offline CLI regression tests for an interrupted download with its manifest already present."""

import json
import os
from pathlib import Path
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
        self.shard = self.pack / "shard.bin"
        self.scale = self.pack / "scale.bin"
        self.shard.write_bytes(b"abcd")
        (self.root / "tools").mkdir()
        if (SRC / "tools/check_pack.py").exists():
            (self.root / "tools/check_pack.py").symlink_to(SRC / "tools/check_pack.py")
        (self.root / "tools/pack_install.py").symlink_to(SRC / "tools/pack_install.py")
        (self.root / "fixture.json").write_bytes(self.manifest.read_bytes())
        # The fake engine and downloader stay in this test's home and never make requests.
        for filename, code in [
            (
                ".venv/bin/hf",
                '#!/bin/sh\necho fetch >> "$HOME/calls"\n'
                'cp "$HOME/fixture.json" "$4/manifest.json"\n'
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
