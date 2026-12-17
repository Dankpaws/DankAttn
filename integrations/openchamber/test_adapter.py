"""Run from this directory with python -B -m unittest."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import adapter


class AdapterTests(unittest.TestCase):
    def test_local_origin(self):
        url = "http://127.0.0.1:1234/v1"
        self.assertEqual(adapter.endpoint(url + "/"), url)
        for invalid in (
            url + "?target=a",
            url + "/other",
            url.replace("127.0.0.1", "example.org"),
            url.replace("127.", "x@127."),
        ):
            with self.assertRaises(ValueError):
                adapter.endpoint(invalid)

    def test_catalog(self):
        tools = {t["name"]: t["inputSchema"]["properties"] for t in adapter.catalog()}
        self.assertEqual(
            set(tools), {"plan", "parallel", "transform", "solve", "repair", "verify", "compare"}
        )
        for tool, fields in tools.items():
            self.assertEqual("rename" in fields, tool == "transform")
            self.assertEqual("jobs" in fields, tool == "parallel")
            self.assertNotIn("tests", fields)
            self.assertEqual("tests" in adapter.fields(tool, allow_code=True), tool in {"solve", "verify", "repair"})
        self.assertEqual(tools["transform"]["rename"]["required"], ["old", "new"])

    def test_verify_requires_sources(self):
        catalog = {t["name"]: t["inputSchema"] for t in adapter.catalog()}
        self.assertEqual(catalog["verify"]["required"], ["prompt", "candidates"])
        sources = catalog["verify"]["properties"]["candidates"]
        self.assertEqual((sources["minItems"], sources["maxItems"]), (1, 8))
        self.assertEqual(catalog["solve"]["required"], ["prompt"])

    def test_user_controls_search_limits(self):
        keys = {"mode", "max_tokens", "budget_ms"}
        for tool in adapter.catalog(controlled=True):
            props = tool["inputSchema"]["properties"]
            self.assertTrue(keys.isdisjoint(props))
            self.assertTrue(keys.issubset(adapter.fields(tool["name"])))

    def test_optional_fields(self):
        supplied = {"prompt": "task", "tests": "  ", "schema": {}}
        self.assertEqual(adapter.normalized_arguments(supplied), {"prompt": "task"})
        self.assertIn("tests", supplied)
        real = {"tests": "assert f(1)", "schema": {"type": "integer"}}
        self.assertEqual(adapter.normalized_arguments(real), real)
        self.assertEqual(set(adapter.fields("solve", True)), {"prompt"})
        self.assertEqual(set(adapter.fields("solve", True, allow_code=True)), {"prompt", "tests"})
        self.assertIn("schema", adapter.fields("verify", True))
        self.assertIn("schema", adapter.fields("solve"))

    def test_shared_deadline(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(adapter.time, "monotonic") as now:
            state = Path(tmp)
            marker = state / Path.cwd().name
            marker.write_text(json.dumps({"turn_budget_ms": 40000}))
            now.return_value = 1000
            first = {"mode": "auto"}
            adapter.limit_turn(state, first)
            self.assertEqual(first["budget_ms"], 30000)
            now.return_value = 1039
            second = {"mode": "max", "budget_ms": 100000}
            adapter.limit_turn(state, second)
            self.assertEqual(second["budget_ms"], 1000)
            now.return_value = 1041
            with self.assertRaises(TimeoutError):
                adapter.limit_turn(state, {"mode": "max"})
            marker.write_text(json.dumps({"turn_budget_ms": 40000}))
            fresh = {"mode": "max", "budget_ms": 77}
            adapter.limit_turn(state, fresh)
            self.assertEqual(fresh["budget_ms"], 77)

    def test_session_boundary_and_override(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(adapter.time, "monotonic") as now:
            state = Path(tmp)
            db = state / "test.db"
            with closing(sqlite3.connect(db)) as conn:
                conn.execute("create table session_message (session_id, id, type, data, seq)")
                for sid, mid, text in [
                    ("ses_a", "one", "[dankattn mode=direct budget_ms=5000]\nprivate body"),
                    ("ses_b", "two", "[dankattn mode=max budget_ms=90000]"),
                ]:
                    conn.execute(
                        "insert into session_message values(?,?,'user',?,1)",
                        (sid, mid, json.dumps({"text": text})),
                    )
                for sid, directive in (("ses_long", "mode=max budget_ms=120000 max_tokens=4096"),
                                       ("ses_auto", "mode=auto max_tokens=4096"),
                                       ("ses_large", "mode=max max_tokens=8193")):
                    conn.execute("insert into session_message values(?, 'msg', 'user', ?, 1)",
                                 (sid, json.dumps({"text": "[dankattn " + directive + "]"})))
                conn.commit()
                now.return_value = 50
                long = {"mode": "auto"}
                adapter.limit_turn(state, long, adapter.session_limits(db, "ses_long", 120000))
                self.assertEqual(long, {"mode": "max", "max_tokens": 4096, "budget_ms": 120000})
                for sid in ("ses_auto", "ses_large"):
                    with self.assertRaises(ValueError):
                        adapter.session_limits(db, sid, 120000)
                first = {"mode": "max"}
                session = adapter.session_limits(db, "ses_a", 15000)
                adapter.limit_turn(state, first, session)
                self.assertEqual(first, {"mode": "direct", "budget_ms": 5000})
                self.assertNotIn("private body", (state / session["key"]).read_text())
                now.return_value = 56
                with self.assertRaises(TimeoutError):
                    adapter.limit_turn(state, first, adapter.session_limits(db, "ses_a", 15000))
                other = {"mode": "auto"}
                adapter.limit_turn(state, other, adapter.session_limits(db, "ses_b", 15000))
                self.assertEqual(other, {"mode": "max", "budget_ms": 15000})
                conn.execute("insert into session_message values('ses_a','three','user','{}',2)")
                conn.commit()
                fresh = {"mode": "auto"}
                adapter.limit_turn(state, fresh, adapter.session_limits(db, "ses_a", 15000))
                self.assertEqual(fresh["budget_ms"], 15000)
                for bad in ("ses_absent", None, "ses_../"):
                    with self.assertRaises(ValueError):
                        adapter.session_limits(db, bad, 15000)


class DiscoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_optional_discovery(self):
        from unittest.mock import MagicMock
        client = MagicMock()
        response = client.get.return_value.__aenter__.return_value
        response.status = 200
        for enabled in (False, True):
            response.json.return_value = {"data": [{"capabilities": {"native_intelligence": enabled}}]}
            self.assertEqual(await adapter.available(client, "http://localhost/v1"), enabled)
        response.status = 503
        self.assertFalse(await adapter.available(client, "http://localhost/v1"))

    async def test_recovery_notifies_once_then_stops(self):
        with patch.object(adapter, "available", side_effect=[False, False, True]), \
             patch.object(adapter.asyncio, "sleep") as sleep, patch.object(adapter, "send") as send:
            await adapter.notify_recovery(None, "http://localhost/v1")
            self.assertEqual([c.args[0] for c in sleep.await_args_list], [2, 4, 8])
            send.assert_called_once_with(method="notifications/tools/list_changed")
