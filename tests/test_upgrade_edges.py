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
            (root / "tools").mkdir()
            (root / "tools/check_pack.py").touch()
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
        for rel in ("build.sh", "install.sh", "update.sh", ".gitignore", "bin/dankattn"):
            p = self.origin / rel
            p.parent.mkdir(exist_ok=True)
            shutil.copy2(SRC / rel, p)
        for rel, text in [
            ("engine/inkling2/inkling2.mm", ""),
            ("README.md", "old\n"),
            ("tools/setup_venv.sh", 'exit "$SETUP_RESULT"\n'),
            ("tools/check_pack.py", ""),
            ("server/dankattn_server.py", 'print("started")\n'),
        ]:
            p = self.origin / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        compiler = self.home / "compiler" / "mock-cxx"
        compiler.parent.mkdir()
        compiler.write_text("""#!/bin/sh
set -e
while [ "$1" != -o ]; do shift; done
case "$2" in
  */dankattn) echo qwen4 ;;
  *) basename "$2" | cut -d- -f2 ;;
esac >> "$HOME/builds"
[ "$BUILD_RESULT" = 0 ] || exit "$BUILD_RESULT"
echo rebuilt > "$2"
chmod +x "$2"
""")
        compiler.chmod(0o755)
        self.env.update(SETUP_RESULT="0", BUILD_RESULT="0", CXX="mock-cxx",
                        PATH=str(compiler.parent) + os.pathsep + self.env["PATH"])
        ignores = self.origin / ".gitignore"
        new_ignores = ignores.read_text()
        ignores.write_text("build/\n.venv/\n__pycache__/\n")
        build = self.origin / "build.sh"
        current = build.read_text()
        build.write_text(current.replace("  nemochonk)", "  unavailable)"))
        self.old = self.commit(self.origin, "old")
        build.write_text(current)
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

    def test_activated_environment_replacement(self):
        venv = self.root / ".venv"
        subprocess.check_call([sys.executable, "-m", "venv", "--without-pip", venv])
        (self.root / "requirements.lock").touch()
        (self.root / "server/selfcheck.py").touch()
        shutil.copy2(SRC / "tools/setup_venv.sh", self.root / "tools")
        uv = self.home / "uv"
        uv.write_text("""#!/bin/sh
set -e
if [ "$1" = venv ]; then
  "$4" -m venv --without-pip "$5"
fi
""")
        uv.chmod(0o755)
        env = dict(self.env, PYTHON=str(venv / "bin/python"),
                   PATH=str(self.home) + os.pathsep + self.env["PATH"])
        subprocess.check_call(["sh", "tools/setup_venv.sh", "--force"], cwd=self.root, env=env)
        self.assertTrue((venv / ".dankattn-requirements").exists())
        self.assertTrue((self.root / ".venv.prev/bin/python").exists())

    def test_sync_without_remote_command(self):
        rsync = self.home / "rsync"
        rsync.write_text('#!/bin/sh\nprintf "%s\\n" "$@" >> "$HOME/args"\n')
        rsync.chmod(0o755)
        env = dict(self.env, DANKATTN_HOST="example", PATH=str(self.home) + os.pathsep + self.env["PATH"])
        subprocess.check_call(["sh", SRC / "sync.sh"], env=env)
        args = (self.home / "args").read_text()
        for pattern in ("/.venv*/", "/models/", "/pcache*/", ".source-revision"):
            self.assertIn(pattern, args)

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
        stamp = other.with_name("dankattn-hy4.revision")
        stamp.write_text(self.old)
        p = self.cmd("qwen4")
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertFalse(other.exists())
        self.assertFalse(stamp.exists())
        self.assertEqual((other.parent / "dankattn.revision").read_text().strip(), self.new)

    def test_legacy_targeted_upgrade_rebuilds_on_launch(self):
        # Run the tagged script when available, with the same targeted path in shallow CI clones.
        tagged = subprocess.run(["git", "show", "v2026.12.18:update.sh"], cwd=SRC,
                                text=True, capture_output=True)
        legacy = tagged.stdout if tagged.returncode == 0 else """#!/bin/sh
set -e
cd "$(dirname "$0")"
main() {
    sh install.sh --sync-checkout "$2"
    sh build.sh "$3"
}
main "$@"
"""
        self.git(self.origin, "checkout", "-q", "--detach", "v1")
        (self.origin / "update.sh").write_text(legacy)
        self.commit(self.origin, "legacy updater")
        self.git(self.origin, "tag", "v2026.12.18")
        self.git(self.root, "fetch", "origin", "tag", "v2026.12.18")
        self.git(self.root, "checkout", "-q", "--detach", "v2026.12.18")
        exe = self.installed()
        stamp = exe.with_name("dankattn.revision")
        result = self.cmd("--ref", "v2", "nemochonk")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.head(), self.new)
        self.assertFalse(stamp.exists())
        self.assertEqual(exe.read_text(), "old binary")
        pack = self.root / "models/pack-qwen4-35b-w4g64-cal"
        pack.mkdir(parents=True)
        (pack / "manifest.json").touch()

        def launch(status="0"):
            return subprocess.run(["sh", self.root / "bin/dankattn", "run", "qwen4"], cwd=self.home,
                                  env={**self.env, "BUILD_RESULT": status}, capture_output=True, text=True)

        failed = launch("1")
        self.assertNotEqual(failed.returncode, 0)
        self.assertNotIn("started", failed.stdout)
        self.assertFalse(stamp.exists())
        for _ in range(2):
            result = launch()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("started", result.stdout)
            self.assertEqual(exe.read_text().strip(), "rebuilt")
            self.assertEqual(stamp.read_text().strip(), self.new)
        stamp.write_text(self.old)
        self.assertEqual(launch().returncode, 0)
        self.assertEqual(stamp.read_text().strip(), self.new)
        self.assertEqual((self.home / "builds").read_text().splitlines(),
                         ["nemochonk", "qwen4", "qwen4", "qwen4"])

    def check_late_sync_failure(self, install):
        exe = self.installed()
        wrapper = self.home / "git"
        wrapper.write_text(
            '#!/bin/sh\nif [ "$1" = branch ]; then exit 77; fi\nexec "' + shutil.which("git") + '" "$@"\n'
        )
        wrapper.chmod(0o755)
        failed = self.cmd("--main", install=install, PATH=str(self.home) + ":" + self.env["PATH"])
        self.assertNotEqual(failed.returncode, 0, failed.stdout)
        self.assertEqual(self.head(), self.new)
        self.assertFalse(exe.exists())
        marker = exe.parent / ".setup-incomplete"
        self.assertTrue(marker.exists())
        pack = self.root / "models/pack-qwen4-35b-w4g64-cal"
        pack.mkdir(parents=True)
        (pack / "manifest.json").touch()
        result = subprocess.run(["sh", self.root / "bin/dankattn", "run", "qwen4"],
                                env=self.env, cwd=self.home, capture_output=True, text=True)
        self.assertIn("Rerun dankattn update", result.stderr)
        self.assertFalse((self.home / "builds").exists())
        retry = self.cmd("--main", install=install)
        self.assertEqual(retry.returncode, 0, retry.stdout)
        self.assertFalse(marker.exists())

    def test_update_late_sync_failure(self):
        self.check_late_sync_failure(False)

    def test_install_late_sync_failure(self):
        self.check_late_sync_failure(True)

    def test_install_reconciles_all_engines(self):
        engines = [self.installed("dankattn" + suffix)
                   for suffix in ("", "-inkling2", "-hy4", "-ernie55", "-nemochonk")]
        for exe in engines:
            exe.with_suffix(".revision").write_text(self.old)
        failed = self.cmd(install=True, SETUP_RESULT="1")
        self.assertNotEqual(failed.returncode, 0)
        marker = self.root / "build/.setup-incomplete"
        self.assertTrue(marker.exists())
        for exe in engines:
            self.assertFalse(exe.exists())
            self.assertFalse(exe.with_suffix(".revision").exists())
            self.assertTrue(exe.with_suffix(".rebuild").exists())
        for name, code in (("uname", 'case "$1" in -s) echo Darwin;; *) echo arm64;; esac'),
                           ("sysctl", "echo 0"), ("xcode-select", "exit 0"), ("clang++", "exit 0")):
            stub = self.home / name
            stub.write_text("#!/bin/sh\n" + code + "\n")
            stub.chmod(0o755)
        for status in ("1", "0"):
            result = subprocess.run(["sh", SRC / "install.sh"], cwd=self.home, capture_output=True,
                                    env={**self.env, "PATH": str(self.home) + ":" + self.env["PATH"],
                                         "BUILD_RESULT": status})
            self.assertEqual(result.returncode, int(status), result.stderr)
            self.assertEqual(marker.exists(), status == "1")
        for exe in engines:
            self.assertTrue(exe.exists())
            self.assertEqual(exe.with_suffix(".revision").read_text().strip(), self.new)
            self.assertFalse(exe.with_suffix(".rebuild").exists())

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

    def test_older_target_support(self):
        self.assertEqual(self.cmd("all").returncode, 0)
        exe = self.root / "build/dankattn-nemochonk"
        result = self.cmd("--ref", "v1", "nemochonk")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unsupported", result.stdout)
        self.assertEqual(self.head(), self.new)
        self.assertTrue(exe.exists())
        result = self.cmd("--ref", "v1")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("Skipping nemochonk", result.stdout)
        self.assertTrue((exe.parent / "dankattn").exists())

    def test_manual_build_and_concurrent_launch(self):
        cmd = ["sh", "build.sh"]
        subprocess.check_call(cmd + ["qwen4", "-DCUSTOM"], cwd=self.root, env=self.env)
        ensure = cmd + ["--ensure", "qwen4"]
        subprocess.check_call(ensure, cwd=self.root, env=self.env)
        (self.root / "build/dankattn").write_text("changed")
        children = [subprocess.Popen(ensure, cwd=self.root, env=self.env) for _ in range(3)]
        self.assertEqual([child.wait() for child in children], [0] * 3)
        self.assertEqual((self.home / "builds").read_text().splitlines(), ["qwen4"] * 2)

    def test_relative_install(self):
        result = self.cmd(install=True, DANKATTN_HOME="./.dankattn", DANKATTN_BIN="./commands")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertTrue((self.home / "commands/dankattn").samefile(self.root / "bin/dankattn"))

    def test_version_order_and_idempotence(self):
        self.installed()
        self.git(self.origin, "tag", "v10", self.new)
        self.git(self.origin, "tag", "v9", self.old)
        for _ in range(2):
            p = self.cmd()
            self.assertEqual(p.returncode, 0, p.stdout)
            self.assertEqual(self.head(), self.new)

        self.assertEqual((self.home / "builds").read_text().splitlines(), ["qwen4"])
        self.assertEqual(self.cmd("qwen4").returncode, 0)
        self.assertEqual((self.home / "builds").read_text().splitlines(), ["qwen4"] * 2)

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
