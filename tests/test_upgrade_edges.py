"""Network-free regression tests for a checkout's release scripts. Run on macOS or Linux."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SRC = Path(os.environ.get("SOURCE", ".")).resolve()


class NemoChonkLaunch(unittest.TestCase):
    def test_lane_precedence(self):
        with tempfile.TemporaryDirectory(prefix="lane tests ") as tmp:
            root = Path(tmp)
            server = root / "server"
            server.mkdir()
            (server / "nemochonk_pack.py").touch()
            (server / "nemochonk_server.py").write_text(
                'import os\nprint("run", os.environ.get("DANKATTN_NC_LANES", "unset"))\n'
            )
            (server / "nemochonk_serve.sh").write_text('echo "$1" "${DANKATTN_NC_LANES-unset}"\n')
            engine = root / "build/dankattn-nemochonk"
            engine.parent.mkdir()
            engine.touch(mode=0o700)
            pack = root / "models/nemochonk-pack"
            pack.mkdir(parents=True)
            (pack / "manifest.json").write_text("{}")
            env = dict(PATH=os.environ["PATH"], HOME=tmp, DANKATTN_HOME=tmp, PYTHON=sys.executable)
            for command in (["run", "nemochonk"], ["serve", "nemochonk", "start"]):
                for inherited, flags, expected in (
                    ({}, [], "unset"),
                    ({"DANKATTN_NC_LANES": "3"}, [], "3"),
                    ({"DANKATTN_NC_LANES": "3"}, ["--lanes", "1"], "1"),
                    ({}, ["--lanes", "4"], "4"),
                ):
                    with self.subTest(command=command, inherited=inherited, flags=flags):
                        output = subprocess.check_output(
                            ["sh", SRC / "bin/dankattn", *command, *flags],
                            env={**env, **inherited}, cwd=root, text=True, timeout=10,
                        )
                        action = "run" if command[0] == "run" else "start"
                        self.assertEqual(output.strip(), f"{action} {expected}")


class Updates(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="release tests ")
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.origin = self.home / "origin"
        self.origin.mkdir()
        self.root = self.home / ".dankattn"
        self.env = dict(
            PATH=os.environ["PATH"],
            HOME=str(self.home),
            PYTHON=sys.executable,
            GIT_CONFIG_NOSYSTEM="1",
            GIT_TERMINAL_PROMPT="0",
            DANKATTN_REPO=self.origin.as_uri(),
            LC_ALL="C",
        )
        self.git(self.origin, "init", "-q", "-b", "main")
        # Stub compilation and dependency installation. Exercise the actual git and CLI paths.
        for rel in ("install.sh", "update.sh", ".gitignore", "bin/dankattn"):
            p = self.origin / rel
            p.parent.mkdir(exist_ok=True)
            shutil.copy2(SRC / rel, p)
        for rel, text in [
            ("engine/inkling2/inkling2.mm", ""),
            ("README.md", "old\n"),
            ("tools/setup_venv.sh", 'exit "$SETUP_RESULT"\n'),
            ("build.sh", 'exit "$BUILD_RESULT"\n'),
        ]:
            p = self.origin / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        self.env.update(SETUP_RESULT="0", BUILD_RESULT="0")
        ignores = self.origin / ".gitignore"
        new_ignores = ignores.read_text()
        ignores.write_text("build/\n.venv/\n__pycache__/\n")
        self.old = self.commit(self.origin, "old")
        self.git(self.origin, "tag", "v1")
        self.git(
            self.home, "clone", "-q", "--branch", "v1", "--single-branch", self.origin.as_uri(), self.root
        )
        ignores.write_text(new_ignores)
        self.new = self.commit(self.origin, "new")
        self.git(self.origin, "tag", "v2", self.new)

    def git(self, cwd, *args):
        return subprocess.check_output(
            ["git", *args], cwd=cwd, env=self.env, stderr=subprocess.PIPE, text=True
        ).strip()

    def commit(self, repo, word):
        (repo / "README.md").write_text(word + "\n")
        self.git(repo, "add", "README.md" if repo == self.root else ".")
        self.git(
            repo,
            "-c",
            "user.name=release-test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            word,
        )
        return self.git(repo, "rev-parse", "HEAD")

    def cmd(self, *args, install=False, **override):
        command = (
            ["sh", SRC / "install.sh", "--skip-build"]
            if install
            else ["sh", self.root / "bin/dankattn", "update"]
        )
        return subprocess.run(
            [*command, *args],
            cwd=self.home,
            env={**self.env, **override},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=30,
        )

    def head(self):
        return self.git(self.root, "rev-parse", "HEAD")

    def test_retained_model(self):
        model = self.root / "models/pack-qwen4-35b-w4g64-cal/manifest.json"
        model.parent.mkdir(parents=True)
        model.write_text("keep")
        p = self.cmd()
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertEqual(self.head(), self.new)
        self.assertEqual(model.read_text(), "keep")

    def test_old_installer_recovery(self):
        # Simulate the old tag's missing runtime ignores, including prior environments.
        for name in ["models/mod/manifest.json", ".venv.prev/pyvenv.cfg", "pcache_q4/old.q4p"]:
            p = self.root / name
            p.parent.mkdir(parents=True)
            p.write_text("keep")
        self.git(self.root, "checkout", "--detach", "v1")
        p = self.cmd(install=True)
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertEqual(self.head(), self.new, p.stdout)
        self.assertEqual((self.root / "models/mod/manifest.json").read_text(), "keep")

    def test_installer_local_changes(self):
        f = self.root / "README.md"
        f.write_text("keep")
        p = self.cmd(install=True)
        self.assertNotEqual(p.returncode, 0, p.stdout)
        self.assertEqual(self.head(), self.old)
        self.assertEqual(f.read_text(), "keep")

    def test_tracked_and_untracked_guards(self):
        f = self.root / "notes"
        f.write_text("keep")
        for extra in ([], ["--main"], ["--ref", "v2"]):
            p = self.cmd(*extra)
            self.assertNotEqual(p.returncode, 0, p.stdout)
            self.assertEqual(self.head(), self.old)
            self.assertEqual(f.read_text(), "keep")

    def test_main_advances_after_tag_switch(self):
        self.assertEqual(self.cmd("--main").returncode, 0)
        self.assertEqual(self.head(), self.new)
        tip = self.commit(self.origin, "after")
        p = self.cmd()
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertEqual(self.head(), tip, p.stdout)

    def test_existing_branch_preserved(self):
        self.git(self.root, "checkout", "-qb", "main")
        local = self.commit(self.root, "local-only")
        self.git(self.root, "checkout", "-q", "--detach", "v1")
        p = self.cmd("--main")
        self.assertEqual(self.git(self.root, "rev-parse", "refs/heads/main"), local, p.stdout)
        self.assertNotEqual(p.returncode, 0, p.stdout)

    def test_unknown_release(self):
        p = self.cmd("--ref", "v404")
        self.assertNotEqual(p.returncode, 0, p.stdout)
        self.assertEqual(self.head(), self.old)

    def test_detached_commit_preserved(self):
        local = self.commit(self.root, "local-only")
        for args in ([], ["--main"], ["--ref", "v2"]):
            p = self.cmd(*args)
            self.assertNotEqual(p.returncode, 0, p.stdout)
            self.assertEqual(self.head(), local, p.stdout)

    def test_versioned_interpreter(self):
        # The Apple system Python can predate 3.11 even on a Mac with python3.12 on PATH.
        (self.home / "python3.12").symlink_to(sys.executable)
        old = self.home / "python3"
        old.write_text("#!/bin/sh\nexit 1\n")
        old.chmod(0o755)
        p = self.cmd(install=True, PYTHON="", PATH=str(self.home) + os.pathsep + self.env["PATH"])
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertNotIn("Using Python: " + str(old) + " (", p.stdout)
        self.assertEqual(self.head(), self.new)

    def test_custom_home_from_outside(self):
        custom = self.home / "installation with spaces"
        self.root.rename(custom)
        self.root = custom
        p = self.cmd(install=True, DANKATTN_HOME=str(custom))
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertEqual(self.head(), self.new, p.stdout)
        self.assertTrue((self.home / ".local/bin/dankattn").samefile(custom / "bin/dankattn"))

    def installed(self, name="dankattn"):
        exe = self.root / "build" / name
        exe.parent.mkdir(exist_ok=True)
        exe.write_text("old binary")
        exe.chmod(0o755)
        return exe

    def test_targeted_update_invalidates_other_engines(self):
        other = self.installed("dankattn-hy4")
        p = self.cmd("qwen4")
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertFalse(other.exists())

    def test_failed_setup_is_visible(self):
        exe = self.installed()
        (self.root / ".venv").mkdir()
        p = self.cmd(SETUP_RESULT="1")
        self.assertFalse(exe.exists())
        self.assertTrue((exe.parent / ".setup-incomplete").exists())
        self.assertNotEqual(p.returncode, 0, p.stdout)
        self.assertNotIn("DankAttn updated:", p.stdout)

    def test_build_failure_reported(self):
        exe = self.installed()
        p = self.cmd("qwen4", BUILD_RESULT="1")
        self.assertFalse(exe.exists())
        retry = self.cmd(BUILD_RESULT="1")
        self.assertNotEqual(retry.returncode, 0, retry.stdout)
        self.assertNotEqual(p.returncode, 0, p.stdout)
        self.assertNotIn("DankAttn updated:", p.stdout)

    def test_tag_lookup_error_no_channel_switch(self):
        # A short outage on release discovery must not silently select the development branch.
        self.commit(self.origin, "unreleased")
        (self.home / "bin").mkdir()
        g = self.home / "bin/git"
        g.write_text(
            '#!/bin/sh\nif [ "$1" = ls-remote ]; then exit 128; fi\nexec "' + shutil.which("git") + '" "$@"\n'
        )
        g.chmod(0o700)
        p = self.cmd(PATH=str(self.home / "bin") + ":" + self.env["PATH"])
        self.assertNotEqual(p.returncode, 0, p.stdout)
        self.assertEqual(self.head(), self.old)

    def test_version_order_and_idempotence(self):
        self.git(self.origin, "tag", "v10", self.new)
        self.git(self.origin, "tag", "v9", self.old)
        for _ in range(2):
            p = self.cmd()
            self.assertEqual(p.returncode, 0, p.stdout)
            self.assertEqual(self.head(), self.new)

    def test_tracked_changes_in_runtime_directory(self):
        model = self.root / "models/file"
        model.parent.mkdir()
        model.write_text("ours")
        self.git(self.root, "add", "-f", "models/file")
        p = self.cmd()
        self.assertNotEqual(p.returncode, 0, p.stdout)
        self.assertEqual(model.read_text(), "ours")
        self.assertEqual(self.head(), self.old)

    def test_rollback_then_default(self):
        for flags, target in (([], self.new), (["--ref", "v1"], self.old), ([], self.new)):
            p = self.cmd(*flags)
            self.assertEqual(p.returncode, 0, p.stdout)
            self.assertEqual(self.head(), target)

    def test_name_collision(self):
        self.assertEqual(self.cmd().returncode, 0)
        dest = "models/my/file"
        for repo, content in ((self.root, "our data"), (self.origin, "upstream")):
            (repo / dest).parent.mkdir(parents=True)
            (repo / dest).write_text(content)
        self.git(self.origin, "add", "-f", dest)
        self.commit(self.origin, "collision")
        self.git(self.origin, "tag", "v3")
        p = self.cmd()
        self.assertNotEqual(p.returncode, 0, p.stdout)
        self.assertEqual((self.root / dest).read_text(), "our data")
        self.assertEqual(self.head(), self.new)


if __name__ == "__main__":
    unittest.main(verbosity=2)
