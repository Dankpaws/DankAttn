#!/usr/bin/env python3
"""Unit tests for server/parallel_2d.py (no GPU or model pack required)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))

import parallel_2d as p2d
from engine_frontend import BadRequest


class TestParallel2DHelpers(unittest.TestCase):
    def test_strip_fences(self):
        self.assertEqual(p2d._strip_fences("```python\nx = 1\n```"), "x = 1")
        self.assertEqual(p2d._strip_fences("  ```\na\nb\n```  "), "a\nb")
        self.assertEqual(p2d._strip_fences("plain code"), "plain code")

    def test_sse_format(self):
        msg = p2d._sse("region_delta", {"id": "h1", "delta": "hi"})
        self.assertTrue(msg.startswith("event: region_delta\ndata: "))
        self.assertTrue(msg.endswith("\n\n"))
        self.assertIn('"id": "h1"', msg)

    def test_extract_holes_auto_order_and_dedup(self):
        code = "def a():\n    [[EDIT:first]]\n\ndef b():\n    [[MASK:second]]\n    [[EDIT:first]]\n"
        holes = p2d._extract_holes(code, None)
        self.assertEqual([h["id"] for h in holes], ["first", "second"])
        self.assertEqual(holes[0]["marker"], "[[EDIT:first]]")
        self.assertEqual(holes[1]["marker"], "[[MASK:second]]")

    def test_extract_holes_explicit_list(self):
        code = "[[MASK:alpha]]\n[[EDIT:beta]]\n"
        holes = p2d._extract_holes(code, [
            {"id": "alpha", "instruction": "do alpha"},
            "beta",
        ])
        self.assertEqual(holes[0]["id"], "alpha")
        self.assertEqual(holes[0]["instruction"], "do alpha")
        self.assertEqual(holes[0]["marker"], "[[MASK:alpha]]")
        self.assertEqual(holes[1]["id"], "beta")
        self.assertEqual(holes[1]["marker"], "[[EDIT:beta]]")

    def test_extract_holes_errors(self):
        with self.assertRaises(BadRequest):
            p2d._extract_holes("no markers here", None)
        with self.assertRaises(BadRequest):
            p2d._extract_holes("[[EDIT:a]]", [])
        with self.assertRaises(BadRequest):
            p2d._extract_holes("[[EDIT:a]]", [123])

    def test_normalize_block_indent_fixes_line1_quirk(self):
        # Line 1 at col 0, lines 2+ indented by 4 spaces -> normalized cleanly to target_indent
        raw = "x = 1\n    if x:\n        return x\n"
        got = p2d._normalize_block_indent(raw, "    ")
        self.assertEqual(got, "    x = 1\n    if x:\n        return x")

    def test_normalize_block_indent_empty(self):
        self.assertEqual(p2d._normalize_block_indent("\n\n", "    "), "")

    def test_stitch_code_preserves_indent_and_strips_fences(self):
        code = "def f():\n    [[EDIT:body]]\n"
        holes = p2d._extract_holes(code, None)
        stitched = p2d._stitch_code(code, holes, {"body": "```python\nreturn 42\n```"})
        self.assertEqual(stitched, "def f():\n    return 42\n")

    def test_stitch_code_infers_python_indent_after_colon(self):
        code = "def f():\n[[EDIT:body]]\n"
        holes = p2d._extract_holes(code, None)
        stitched = p2d._stitch_code(code, holes, {"body": "return 7"})
        self.assertEqual(stitched, "def f():\n    return 7\n")

    def test_stitch_code_inline_marker(self):
        code = "x = [[MASK:val]] + 1"
        holes = p2d._extract_holes(code, None)
        stitched = p2d._stitch_code(code, holes, {"val": "41\n"})
        self.assertEqual(stitched, "x = 41 + 1")


if __name__ == "__main__":
    unittest.main()
