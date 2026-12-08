"""Prometheus /metrics and JSON /v1/metrics exposition tests for server/engine_frontend.py.

  python3 -m unittest tests/test_metrics.py -v
"""
from __future__ import annotations

import os
import re
import sys
import threading
import time
import unittest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ROOT, "server"))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import engine_frontend as ef  # noqa: E402


class _StubTok:
    def get_vocab_size(self, with_added_tokens=True):
        return 1000

    def encode(self, s, add_special_tokens=False):
        class _Enc:
            ids = [1, 2, 3]
        return _Enc()


class _MeteredStubEng:
    """Stub engine reusing the real EngineProc.metered() accounting logic without spawning a subprocess."""

    def __init__(self):
        self.load_lock = threading.Lock()
        self.state = {"state": "up", "restarts": 1, "pid": 4242, "since": time.time() - 12.5, "idle_unload_s": 0.0}
        self.load = {"instance": "test-inst", "running": 0, "waiting": 0, "decode": 0, "prefill": 0, "prefill_us": 0}
        self.metrics = {
            "requests_total": 0, "requests_errors": 0,
            "prompt_tokens_total": 0, "reused_prompt_tokens_total": 0,
            "generated_tokens_total": 0, "spec_rounds_total": 0, "accepted_drafts_total": 0,
            "prefill_ms_total": 0.0, "wall_ms_total": 0.0,
            "last_decode_tps": 0.0, "last_prefill_tps": 0.0,
            "requests_resumed_total": 0,
            "burst_tokens_total": 0, "burst_chunks_total": 0, "burst_rollbacks_total": 0,
        }

    metered = ef.EngineProc.metered


class TestPrometheusMetrics(unittest.TestCase):
    def _make_app(self, model_id="qwen4-35b-a3b", lanes=4):
        eng = _MeteredStubEng()
        app = FastAPI()
        ef.register_common_routes(
            app, eng, model_id, 1048576, lambda: lanes, lambda body: "", _StubTok()
        )
        return app, eng

    def test_prometheus_exposition_format_and_headers(self):
        app, eng = self._make_app(lanes=4)
        client = TestClient(app)

        r = client.get("/metrics")
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/plain", r.headers["content-type"])
        self.assertIn("version=0.0.4", r.headers["content-type"])

        lines = [ln for ln in r.text.splitlines() if ln.strip()]
        helps, types, samples = {}, {}, {}
        sample_re = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)\{model="([^"]*)"\}\s+([0-9eE.+\-]+)$')
        for ln in lines:
            if ln.startswith("# HELP "):
                _, _, rest = ln.partition("# HELP ")
                name, _, desc = rest.partition(" ")
                self.assertTrue(desc.strip())
                helps[name] = desc
            elif ln.startswith("# TYPE "):
                _, _, rest = ln.partition("# TYPE ")
                name, _, mtype = rest.partition(" ")
                self.assertIn(mtype, ("counter", "gauge"))
                types[name] = mtype
            else:
                m = sample_re.match(ln)
                self.assertIsNotNone(m, f"malformed Prometheus sample line: {ln!r}")
                samples[m.group(1)] = float(m.group(3))

        # Every emitted sample must have both # HELP and # TYPE
        self.assertEqual(set(samples.keys()), set(helps.keys()))
        self.assertEqual(set(samples.keys()), set(types.keys()))
        for req_metric in (
            "dankattn_up", "dankattn_lanes_capacity", "dankattn_lane_utilization",
            "dankattn_prefix_reuse_ratio", "dankattn_spec_acceptance_per_round",
            "dankattn_prefill_seconds_total", "dankattn_wall_seconds_total",
            "dankattn_burst_tokens_total",
        ):
            self.assertIn(req_metric, samples)
        self.assertEqual(samples["dankattn_up"], 1.0)
        self.assertEqual(samples["dankattn_lanes_capacity"], 4.0)
        self.assertEqual(samples["dankattn_lane_utilization"], 0.0)
        self.assertEqual(samples["dankattn_spec_acceptance_per_round"], 0.0)
        self.assertEqual(samples["dankattn_prefix_reuse_ratio"], 0.0)

    def test_metered_updates_counters_gauges_and_json_negotiation(self):
        app, eng = self._make_app(lanes=4)
        client = TestClient(app)

        seen = []
        cb = eng.metered(seen.append)
        # First token transitions request from waiting -> running
        cb(101)
        snap_mid = client.get("/v1/metrics").json()
        self.assertEqual(snap_mid["requests_running"], 1)
        self.assertEqual(snap_mid["requests_waiting"], 0)
        self.assertAlmostEqual(snap_mid["lane_utilization"], 0.25)

        # Complete request with prefix reuse, spec acceptance, and burst stats
        cb({
            "prompt": 1000, "reused": 750, "generated": 100,
            "rounds": 40, "accepted": 88, "prefill_ms": 25.0, "wall_ms": 525.0,
            "burst_tokens": 32, "burst_chunks": 4, "burst_rollbacks": 1,
        })
        # Also record an error request
        cb_err = eng.metered(seen.append)
        cb_err({"error": "oom"})

        snap = client.get("/v1/metrics").json()
        self.assertEqual(snap["requests_total"], 1)
        self.assertEqual(snap["requests_errors"], 1)
        self.assertEqual(snap["requests_running"], 0)
        self.assertEqual(snap["lane_utilization"], 0.0)
        self.assertEqual(snap["prompt_tokens_total"], 1000)
        self.assertEqual(snap["reused_prompt_tokens_total"], 750)
        self.assertAlmostEqual(snap["prefix_reuse_ratio"], 0.75)
        self.assertAlmostEqual(snap["spec_acceptance_per_round"], 2.2)
        self.assertAlmostEqual(snap["prefill_seconds_total"], 0.025)
        self.assertAlmostEqual(snap["wall_seconds_total"], 0.525)
        self.assertEqual(snap["burst_tokens_total"], 32)
        self.assertEqual(snap["burst_chunks_total"], 4)
        self.assertEqual(snap["burst_rollbacks_total"], 1)
        self.assertAlmostEqual(snap["last_decode_tps"], 200.0)
        self.assertAlmostEqual(snap["last_prefill_tps"], 10000.0)

        # Content negotiation on /metrics
        r_q = client.get("/metrics?format=json")
        self.assertEqual(r_q.status_code, 200)
        self.assertEqual(r_q.json()["requests_total"], 1)
        r_h = client.get("/metrics", headers={"Accept": "application/json"})
        self.assertEqual(r_h.status_code, 200)
        self.assertEqual(r_h.json()["burst_tokens_total"], 32)

    def test_label_escaping_and_sleeping_state(self):
        app, eng = self._make_app(model_id='my"model\\v1', lanes=0)
        eng.state["state"] = "sleeping"
        client = TestClient(app)
        r = client.get("/metrics")
        self.assertEqual(r.status_code, 200)
        self.assertIn(r'dankattn_up{model="my\"model\\v1"} 0', r.text)
        self.assertIn(r'dankattn_lane_utilization{model="my\"model\\v1"} 0.0', r.text)


if __name__ == "__main__":
    unittest.main()
