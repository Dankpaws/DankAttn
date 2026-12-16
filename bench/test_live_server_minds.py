#!/usr/bin/env python3
"""Exercise the Thousand Minds FastAPI routes on a Mac Studio with a Qwen4 pack.

    python3 bench/test_live_server_minds.py --pack PACK --engine build/dankattn --port 18399
    python3 bench/test_live_server_minds.py --self-test

Live mode needs the server's Python dependencies. The offline check uses only
the standard library and never starts the model or opens a network socket.
"""
import argparse
from contextlib import closing, suppress
from http.client import HTTPConnection, HTTPException
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
COMPLETIONS = "/v1/minds/completions"
CASES = (
    ("unconstrained", COMPLETIONS,
     dict(prompt="The capital of France is", n=16, max_tokens=16, seed=42)),
    ("decision_spec", COMPLETIONS,
     dict(prompt="Select eight projects. Return a JSON selection of eight bits.\n",
          n=256, max_tokens=32, seed=42, pool_slots=256, temperature=1.5, top_p=1.0,
          decision_spec=dict(steps=8, choices=["0", "1"], prefix='{"selection": "', suffix='"}'))),
    ("enum_choices", COMPLETIONS,
     dict(prompt="Choose a color.\n", n=64, max_tokens=16, seed=42,
          enum_choices=["red", "green", "blue"])),
    ("chat", "/v1/minds/chat/completions",
     dict(messages=[dict(role="user", content="Name a planet in our solar system.")],
          n=16, max_tokens=16, seed=42, reasoning_effort="off")),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def request(port, path, body=None, timeout=600):
    with closing(HTTPConnection(HOST, port, timeout=timeout)) as conn:
        if body is None:
            conn.request("GET", path)
        else:
            headers = {"Content-Type": "application/json"}
            key = os.environ.get("DANKATTN_API_KEY", os.environ.get("OPUS_API_KEY"))
            if key:
                headers["Authorization"] = "Bearer " + key
            conn.request("POST", path, json.dumps(body).encode(), headers)
        response = conn.getresponse()
        raw = response.read()
        if response.status != 200:
            raise ValueError(f"{path} HTTP {response.status}: {raw[:512].decode(errors='replace')}")
        return json.loads(raw)


def wait_ready(proc, port):
    deadline = time.monotonic() + 300
    last_error = "no response"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise ValueError(f"server exited during startup (exit {proc.returncode})")
        try:
            request(port, "/health", timeout=2)
            return
        except (OSError, HTTPException, ValueError) as exc:
            last_error = str(exc)
            time.sleep(0.5)
    raise ValueError(f"timed out waiting for /health on port {port}: {last_error}")


def validate(body, result):
    n = body["n"]
    choices, mapping, stats = result["choices"], result["seed_to_choice"], result["minds_stats"]
    require(isinstance(choices, list) and 1 <= len(choices) <= n, "invalid or empty choices")
    require(isinstance(mapping, list) and len(mapping) == n, f"expected {n} seed_to_choice entries")
    # A single returned trajectory can stand for many seeds. Check both directions.
    members = [[] for _ in choices]
    for seed, index in enumerate(mapping):
        require(type(index) is int and 0 <= index < len(choices), f"seed {seed} has invalid choice {index}")
        members[index].append(seed)
    constrained = "decision_spec" in body or "enum_choices" in body
    reasons = ("stop",) if constrained else ("stop", "length")
    for i, choice in enumerate(choices):
        indices = members[i]
        require(indices and choice["index"] == i and choice["seed_indices"] == indices,
                f"choice {i} disagrees with seed_to_choice")
        require(choice["count"] == len(indices) and choice["probability"] == len(indices) / n,
                f"incorrect count or probability for choice {i}")
        ids, text = choice["token_ids"], choice["text"]
        require(isinstance(ids, list) and 0 < len(ids) <= body["max_tokens"]
                and all(type(t) is int and t >= 0 for t in ids), f"invalid token_ids for choice {i}")
        require(isinstance(text, str), f"missing text for choice {i}")
        require(choice["finish_reason"] in reasons,
                f"unexpected finish_reason for choice {i}: {choice['finish_reason']}")
        if "decision_spec" in body:
            # Match the entire JSON document, including the forced prefix and suffix.
            require(re.fullmatch(r'\{"selection": "[01]{8}"\}', text),
                    f"invalid 8-bit selection for seed {indices[0]}: {text!r}")
        if "enum_choices" in body:
            require(text in body["enum_choices"], f"out-of-enum choice {i}: {text!r}")
    require(any(c["text"].strip() for c in choices), "no visible completion text")

    for key in ("num_seeds", "independent_evals", "shared_evals", "replay_evals",
                "max_active_branches", "distinct_leaves", "state_copies", "pool_slots_used"):
        require(type(stats[key]) is int and stats[key] >= 0, f"invalid minds_stats.{key}")
    for key in ("prefill_ms", "decode_ms", "sample_ms", "copy_ms", "wall_ms",
                "reduction_factor", "effective_tok_s"):
        v = stats[key]
        require(type(v) in (int, float) and math.isfinite(v) and v >= 0, f"invalid minds_stats.{key}")
    require(stats["num_seeds"] == n and stats["distinct_leaves"] == len(choices),
            "minds_stats does not match the seed or choice count")
    independent = sum(len(c["token_ids"]) * c["count"] for c in choices)
    require(stats["independent_evals"] == independent and stats["shared_evals"] > 0,
            "model evaluation counts disagree with generated tokens")
    require(stats["wall_ms"] > 0 and stats["effective_tok_s"] > 0, "expected positive wall_ms and effective_tok_s")
    require(math.isclose(stats["reduction_factor"], independent / stats["shared_evals"]),
            "reduction_factor disagrees with evaluation counts")
    require(math.isclose(stats["effective_tok_s"], 1000 * independent / stats["wall_ms"]),
            "effective_tok_s disagrees with token count and wall_ms")
    if "decision_spec" in body:
        require(stats["reduction_factor"] > 5.0, f"expected reduction_factor > 5.0, got {stats['reduction_factor']}")
    return stats


def run_live(pack, engine, port):
    cmd = [sys.executable, "-B", str(ROOT / "server/dankattn_server.py"), "--pack", str(pack),
           "--engine", str(engine), "--port", str(port), "--cap", "4096", "--idle-unload", "0"]
    # Keep one short-context slot and use the same full head and KV format as the minds CLI.
    env = dict(os.environ, DANKATTN_MTL4="1", DANKATTN_SLOTS="1", DANKATTN_LANES="0",
               DANKATTN_KV4="0", DANKATTN_KV8="1", DANKATTN_LM_PRUNE="0", DANKATTN_DRAFTER="none")
    proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        wait_ready(proc, port)
        failures = []
        for name, path, body in CASES:
            try:
                stats = validate(body, request(port, path, body))
            except (OSError, HTTPException, ValueError, KeyError, TypeError) as exc:
                failures.append(f"{name}: {exc}")
                continue
            print(f"PASS {name}  seeds={stats['num_seeds']}  choices={stats['distinct_leaves']}  "
                  f"reduction={stats['reduction_factor']:.2f}x  effective_tok_s={stats['effective_tok_s']:.1f}",
                  flush=True)
        if failures:
            raise ValueError("\n".join(failures))
    finally:
        # The front end supervises a separate engine process in this private group.
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def self_test():
    from contextlib import redirect_stdout
    from io import StringIO
    from unittest.mock import Mock, patch

    def fixture(n, texts):
        choices = []
        for i, text in enumerate(texts):
            indices = list(range(i, n, len(texts)))
            choices.append(dict(index=i, text=text, token_ids=list(text.encode()), finish_reason="stop",
                                seed_indices=indices, count=len(indices), probability=len(indices) / n))
        independent = sum(len(texts[i % len(texts)]) for i in range(n))
        shared = len({s[:i] for s in texts for i in range(len(s))})
        stats = dict(num_seeds=n, distinct_leaves=len(choices), independent_evals=independent,
                     shared_evals=shared, replay_evals=0, max_active_branches=len(choices),
                     state_copies=1, pool_slots_used=2, prefill_ms=1, decode_ms=9, sample_ms=0,
                     copy_ms=0, wall_ms=10, reduction_factor=independent / shared, effective_tok_s=100 * independent)
        return dict(choices=choices, seed_to_choice=[i % len(choices) for i in range(n)], minds_stats=stats)

    def response(data, status=200):
        return Mock(status=status, read=lambda: json.dumps(data).encode())

    replies = [fixture(16, [" Paris"]), fixture(256, ['{"selection": "10101010"}', '{"selection": "00000001"}']),
               fixture(64, ["red", "blue"]), fixture(16, ["Mars"])]
    with patch(__name__ + ".HTTPConnection") as connect, patch("subprocess.Popen") as launch, \
            patch("os.killpg") as stop, patch("time.sleep"):
        proc = launch.return_value
        proc.poll.return_value = None
        http = connect.return_value
        http.getresponse.side_effect = [response({}, 503), response({"state": "up"}), *map(response, replies)]
        with redirect_stdout(StringIO()):  # Fixture timings are not benchmark results.
            run_live("pack", "engine", 18399)
        cmd = launch.call_args.args[0]
        require(str(ROOT / "server/dankattn_server.py") in cmd and
                [cmd[cmd.index(opt) + 1] for opt in ("--pack", "--engine", "--port")] == ["pack", "engine", "18399"],
                "incorrect server launch arguments")
        calls = [c.args for c in http.request.call_args_list]
        require(calls[:2] == [("GET", "/health")] * 2, "did not retry health check")
        require([c[:2] for c in calls[2:]] == [("POST", COMPLETIONS)] * 3 +
                [("POST", "/v1/minds/chat/completions")], "wrong endpoint")
        bodies = [json.loads(c[2]) for c in calls[2:]]
        require(bodies[0]["seed"] == 42 and bodies[0]["max_tokens"] == 16 and
                bodies[1]["decision_spec"] == dict(steps=8, choices=["0", "1"], prefix='{"selection": "', suffix='"}')
                and bodies[2]["enum_choices"] and bodies[3]["messages"] and bodies[3]["max_tokens"] == 16,
                "incorrect request payload")
        stop.assert_called_once_with(proc.pid, signal.SIGTERM)
        proc.wait.assert_called_once()

        # Replay all four requests with failures, including a bad noninitial choice.
        replies[0]["seed_to_choice"][-1] = -1
        replies[1]["choices"][-1]["text"] = '{"selection": "00000002"}'
        replies[2]["choices"][-1]["text"] = "blue "
        replies[3]["minds_stats"]["effective_tok_s"] = 0
        http.getresponse.side_effect = [response({"state": "up"}), *map(response, replies)]
        try:
            run_live("pack", "engine", 18399)
        except ValueError as exc:
            require(all(name in str(exc) for name, _, _ in CASES), f"missed a negative case: {exc}")
        else:
            raise AssertionError("accepted invalid replies")
        require(stop.call_count == proc.wait.call_count == 2, "failed to clean up after a bad reply")

    decision = fixture(256, ['{"selection": "01010101"}'])
    decision["minds_stats"]["shared_evals"] = decision["minds_stats"]["independent_evals"] // 5
    decision["minds_stats"]["reduction_factor"] = 5.0
    try:
        validate(bodies[1], decision)
    except ValueError as exc:
        require("reduction_factor" in str(exc), str(exc))
    else:
        raise AssertionError("accepted a reduction of exactly 5x")
    print("PASS offline self-test of all four requests, invalid replies, reduction threshold and server cleanup")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pack", type=Path, help="Qwen4 pack directory")
    p.add_argument("--engine", type=Path, default=ROOT / "build/dankattn")
    p.add_argument("--port", type=int, default=18399)
    p.add_argument("--self-test", action="store_true", help="run offline HTTP fixtures")
    args = p.parse_args()
    if args.self_test:
        return self_test()
    if not args.pack or not args.pack.is_dir():
        p.error("provide a Qwen4 pack directory with --pack")
    if not args.engine.is_file() or not os.access(args.engine, os.X_OK):
        p.error(f"engine is missing or not executable: {args.engine}")
    if not 1 <= args.port <= 65535:
        p.error("--port must be in 1..65535")
    # Never run the suite against an existing service on the requested port.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((HOST, args.port))
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    print(f"Starting Thousand Minds server on {HOST}:{args.port}", flush=True)
    run_live(args.pack.resolve(), args.engine.resolve(), args.port)
    print("PASS all four live Thousand Minds checks")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(f"Live Minds verification failed: {exc}")
