import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from native_transform import BadRequest, apply_rename


class RenameTests(unittest.TestCase):
    def job(self, *sources, new="bar"):
        j = SimpleNamespace(tool="transform", inputs=sources, schema=None, meta={},
                            body={"rename": {"old": "foo", "new": new}})
        apply_rename(j)
        return j

    def test_bulk(self):
        j = self.job("def foo(foo): return foo  # foo\r\n", "from m import foo\nfoo('foo')", "food = 'foo'")
        self.assertEqual(j.candidates, ["def bar(bar): return bar  # foo\r\n", "from m import bar\nbar('foo')", "food = 'foo'"])
        self.assertEqual(j.meta["replacements"], [3, 2, 0])
        self.assertFalse(j.meta["verified"])

    def test_invalid(self):
        for sources in [(), ("x=2",), ("foo=2", "bar=3"), ("foo(",), ("foo=1", "del )")]:
            with self.assertRaises(BadRequest):
                self.job(*sources)
        for target in ["foo", "for", "x y", False]:
            with self.assertRaises(BadRequest):
                self.job("foo=1", new=target)


if __name__ == "__main__":
    unittest.main()
