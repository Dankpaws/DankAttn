"""Exercise the CLI with stubbed JSON responses and disposable files."""
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import dankattn_parallel as cli


class WriterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "project"
        self.base.mkdir()
        self.file = self.base / "a"
        self.file.write_text("[[EDIT:x]]")
        self.write = ["write", "--dir", str(self.base), "--prompt", "test"]
        self.infill = ["infill", "--file", str(self.file)]

    def invoke(self, args, *responses, success=False):
        out, err = io.StringIO(), io.StringIO()
        with patch.object(cli, "_post_json", side_effect=responses), \
             patch.object(sys, "argv", ["cli", *args]), \
             patch.object(sys, "stdout", out), patch.object(sys, "stderr", err):
            status = cli.main()
        if success:
            self.assertEqual(status, 0, err.getvalue())
            self.assertTrue(json.loads(out.getvalue())["ok"])
        else:
            self.assertNotEqual(status, 0)
            self.assertTrue(err.getvalue())
            self.assertEqual(out.getvalue(), "")
        return err.getvalue()

    def test_response_validation(self):
        for bad in (None, [], {}, {"regions": []}, {"regions": {"b": "other"}},
                    {"regions": {"a": "valid", "b": "extra"}}, {"regions": {"a": 42}},
                    {"regions": {"a": "  "}}, {"regions": {"a": None}}):
            self.invoke(self.write + ["--file", "a::test"], bad)
            self.assertEqual(self.file.read_text(), "[[EDIT:x]]")
        for bad in ({}, {"regions": {"x": "ok"}}, {"code": "ok", "regions": {}},
                    {"code": "", "regions": {"x": "ok"}}, {"code": 42, "regions": {"x": "ok"}}):
            self.invoke(self.infill, bad)
            self.assertEqual(self.file.read_text(), "[[EDIT:x]]")

    def test_late_batch_failure(self):
        args = self.write + [arg for name in "abcde" for arg in ("--file", name + "::test")]
        self.invoke(args, {"regions": dict.fromkeys("abcd", "new")}, {"regions": {}})
        self.assertEqual(self.file.read_text(), "[[EDIT:x]]")
        self.assertEqual(list(self.base.iterdir()), [self.file])

    def test_symlinks(self):
        other = self.root / "other"
        other.write_text("original")
        (self.base / "link").symlink_to(other)
        (self.base / "parent").symlink_to(self.root, target_is_directory=True)
        for path in ("link", "parent/other", "../other", str(other)):
            self.invoke(self.write + ["--file", path + "::test"], {"regions": {path: "new"}})
            self.assertEqual(other.read_text(), "original")
        for path in ("link", "parent/other"):
            self.invoke(self.infill + ["--out", str(self.base / path)],
                        {"code": "new", "regions": {"x": "new"}})
            self.assertEqual(other.read_text(), "original")

    def test_destination_aliases(self):
        args = self.write + ["--file", "Model.py::one", "--file", "model.py::two"]
        response = {"regions": {"Model.py": "one", "model.py": "two"}}
        with patch.object(cli, "_case_insensitive", return_value=True):
            self.assertIn("duplicate output", self.invoke(args, response))
        self.assertEqual(list(self.base.iterdir()), [self.file])
        os.link(self.file, self.base / "b")
        args = self.write + ["--file", "a::one", "--file", "b::two"]
        self.assertIn("duplicate output", self.invoke(args, {"regions": {"a": "one", "b": "two"}}))
        self.assertEqual(self.file.read_text(), "[[EDIT:x]]")

    def test_native_case_sensitivity(self):
        args = self.write + ["--file", "Model.py::one", "--file", "model.py::two"]
        response = {"regions": {"Model.py": "one", "model.py": "two"}}
        if (self.base / "A").exists():
            self.assertIn("duplicate output", self.invoke(args, response))
            self.assertFalse((self.base / "Model.py").exists())
        else:
            self.invoke(args, response, success=True)
            self.assertEqual((self.base / "Model.py").read_text(), "one\n")
            self.assertEqual((self.base / "model.py").read_text(), "two\n")

    def test_rollback(self):
        args = self.write + [arg for name in "abc" for arg in ("--file", name + "::test")]
        replace = os.replace

        def fail_last(src, dst, **kwargs):
            if dst == "c":
                raise OSError("injected publish failure")
            replace(src, dst, **kwargs)

        with patch.object(os, "replace", fail_last):
            msg = self.invoke(args, {"regions": dict.fromkeys("abc", "new")})
        self.assertIn("injected", msg)
        self.assertEqual(self.file.read_text(), "[[EDIT:x]]")
        self.assertEqual(list(self.base.iterdir()), [self.file])

    def test_failed_restore_retains_original(self):
        replace = os.replace

        def fail_publish_and_restore(src, dst, **kwargs):
            if dst == "b" or src.endswith(".old"):
                raise OSError("injected failure")
            replace(src, dst, **kwargs)

        with patch.object(os, "replace", fail_publish_and_restore):
            msg = self.invoke(self.write + ["--file", "a::one", "--file", "b::two"],
                              {"regions": {"a": "first", "b": "second"}})
        backup, = self.base.glob(".dankattn-*.old")
        self.assertIn(str(backup), msg)
        self.assertEqual(backup.read_text(), "[[EDIT:x]]")

    def test_infill_conflicts(self):
        for replace in (False, True):
            self.file.write_text("[[EDIT:x]]")
            def edit(*args):
                if replace:
                    other = self.base / "save"
                    other.write_bytes(self.file.read_bytes())
                    other.replace(self.file)
                else:
                    self.file.write_text("editor")
                return {"code": "generated", "regions": {"x": "ok"}}
            with patch.object(cli, "_post_json", side_effect=edit), patch.object(sys, "argv", ["cli", *self.infill]), \
                 patch.object(sys, "stderr", io.StringIO()) as err:
                self.assertNotEqual(cli.main(), 0)
                self.assertIn("conflict", err.getvalue())
            self.assertEqual(self.file.read_text(), "[[EDIT:x]]" if replace else "editor")

    def test_success_and_dry_run(self):
        self.file.chmod(0o750)
        response = {"code": "done", "regions": {"x": "done"}}
        self.invoke(self.infill + ["--dry-run"], response, success=True)
        self.assertEqual(self.file.read_text(), "[[EDIT:x]]")
        self.invoke(self.infill, response, success=True)
        self.assertEqual(self.file.read_text(), "done\n")
        self.assertEqual(self.file.stat().st_mode & 0o777, 0o750)
        args = self.write + ["--file", "a::test", "--file", "sub/b::test"]
        response = {"regions": {"a": "one", "sub/b": "two\n"}}
        self.invoke(args + ["--dry-run"], response, success=True)
        self.assertFalse((self.base / "sub").exists())
        self.invoke(args, response, success=True)
        self.assertEqual(self.file.read_text(), "one\n")
        self.assertEqual((self.base / "sub/b").read_text(), "two\n")


if __name__ == "__main__":
    unittest.main()
