#!/usr/bin/env python3
"""Synthetic NemoChonk streaming benchmark. See bench/nc_concurrent.md for protocol and metrics."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import plistlib
import random
import subprocess
import sys
import threading
from time import monotonic
import urllib.request


CASES = ("independent", "shared", "warm-fork", "parent", "tools", "arrival", "reserve")
TASK = ("Write a detailed audit of these synthetic sensor readings. Include a numbered "
        "list of 100 possible anomalies, with a justification for each.")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def distribution(values):
    if not values:
        return None
    ordered = sorted(values)
    return {f"p{p}": round(ordered[math.ceil(len(values) * p / 100) - 1], 3)
            for p in (50, 95, 99, 100)}


def ratio(n, d):
    return round(n / d, 4) if n is not None and d else None


def read_reply(lines, start, ready):
    stamps, content, reasoning = [], [], []
    usage = finish = None
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        item = json.loads(payload)
        if "error" in item:
            raise ValueError("server returned a stream error")
        usage = item.get("usage") or usage
        for choice in item.get("choices", []):
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta", {})
            if delta.get("content") or delta.get("reasoning_content"):
                stamps.append(monotonic())
                ready.set()
                content.append(delta.get("content") or "")
                reasoning.append(delta.get("reasoning_content") or "")
    else:
        raise ValueError("missing [DONE]")
    end = monotonic()
    if not usage or finish not in ("stop", "length") or not stamps:
        raise ValueError("missing usage, text or valid finish reason")
    n, prompt = usage["completion_tokens"], usage["prompt_tokens"]
    extra = usage.get("dankattn", {})
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", extra.get("reused_prompt_tokens"))
    if n <= 0 or prompt <= 0 or (cached is not None and not 0 <= cached <= prompt):
        raise ValueError("invalid usage")
    gaps = extra.get("token_gaps_ms")
    if gaps is not None and (len(gaps) != n - 1 or any(not math.isfinite(g) or g < 0 for g in gaps)):
        raise ValueError("inconsistent token timings")
    rounds, accepted = extra.get("spec_rounds"), extra.get("accepted_drafts")
    message = dict(role="assistant", content="".join(content), reasoning_content="".join(reasoning))
    row = dict(
        seconds=end - start, first_chunk_ms=1000 * (stamps[0] - start), chunks=len(stamps),
        last_chunk_ms=1000 * (stamps[-1] - start),
        chunk_gap_ms=distribution([1000 * (b - a) for a, b in zip(stamps, stamps[1:])]),
        finish=finish, output_sha256=digest(message), generated=n, prompt=prompt, cached=cached,
        computed=prompt - cached if cached is not None else None, tokens_s=ratio(n, end - start),
        decode_tokens_s=ratio(1000 * (n - 1), sum(gaps or [])), token_gap_ms=distribution(gaps),
        acceptance=ratio(accepted, extra.get("draft_tokens")), accepted_per_round=ratio(accepted, rounds),
        tokens_per_verification=ratio(extra.get("verified_tokens"), extra.get("verify_passes")),
        decode_ms=sum(gaps) if gaps is not None else None,
        **{k: extra.get(k) for k in ("queue_ms", "first_token_ms", "prefill_ms", "wall_ms",
                                    "first_token_monotonic_ms", "spec_rounds", "accepted_drafts",
                                    "draft_tokens", "verify_passes", "verified_tokens")})
    return row, message


class Client:
    def __init__(self, args):
        self.url = f"http://127.0.0.1:{args.port}"
        self.timeout = args.timeout

    def request(self, path, body=None):
        req = urllib.request.Request(self.url + path, body, {"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=self.timeout)

    def calibrate(self):
        # Estimate tokens per record once, outside the timed trials.
        def count(size):
            body = dict(messages=messages("calibration", size, 0), reasoning_effort="low")
            with self.request("/tokenize", json.dumps(body).encode()) as reply:
                return json.load(reply)
        sample, base = count(128), count(0)
        self.cap = base["max_model_len"]
        self.overhead = base["count"]
        self.cost = (sample["count"] - self.overhead) / 128
        if self.cost <= 0:
            raise ValueError("invalid calibration")

    def records(self, context):
        return max(1, round((context - self.overhead) / self.cost))


def records(seed, size):
    rng = random.Random(seed)
    return "".join(f"Sensor {rng.randrange(100, 1000)}: pressure {rng.randrange(100, 1000)}, "
                   f"temperature {rng.randrange(10, 100)}.\n" for _ in range(size))


def messages(seed, size, worker):
    return [dict(role="system", content=f"Dataset {seed}\n" + records(seed, size)),
            dict(role="user", content=f"Reviewer {worker}. {TASK}")]


def tool_result(step, seed, size):
    call = dict(id=f"call_{step}", type="function",
                function=dict(name="read_sensors", arguments=json.dumps({"page": step})))
    return [dict(role="assistant", content="", tool_calls=[call]),
            dict(role="tool", tool_call_id=call["id"], content=records(f"{seed}.{step}", size))]


def aggregate_decode(rows):
    # Count each interval with active decode just once, even for a full batch.
    intervals = []
    for row in rows:
        start = row["first_token_monotonic_ms"]
        if start is None or row["decode_ms"] is None:
            return None
        intervals.append((start, start + row["decode_ms"]))
    elapsed = end = 0.0
    for first, last in sorted(intervals):
        elapsed += max(0.0, last - max(end, first))
        end = max(end, last)
    return ratio(1000 * sum(row["generated"] - 1 for row in rows), elapsed)


def trial(client, args, case, context, width):
    tag = f"{case}.{context}.{width}"
    size = client.records(context)
    if case == "warm-fork":
        root_size = max(1, size // 4)
        histories = [messages(tag, root_size, 0)]
        histories[0][-1]["content"] = "Acknowledge receipt by replying only OK."
        extension = records(tag + ".more", size - root_size)
    else:
        histories = [messages(tag if case == "shared" else f"{tag}.{i}",
                              1 if case == "arrival" and i < width - 1 else size, i)
                     for i in range(width)]
    if case == "reserve":
        for history in histories:
            history[-1]["content"] = "Ignore the readings. Reply with exactly OK and nothing else."
    events = [threading.Event() for _ in range(width)]
    rows = []

    def run(i):
        try:
            for step in range(args.rounds if case == "tools" else 1):
                if case == "tools":
                    histories[i].extend(tool_result(step, f"{tag}.{i}", args.tool_records))
                generate(i, str(step))
        finally:
            events[i].set()  # An early failure must also release the arrival request.

    def generate(i, step):
        limit = args.reserve if case == "reserve" else args.tokens
        if case != "reserve" and i % 2:
            limit = max(1, limit // 2)
        body = dict(model="nemochonk", messages=histories[i], stream=True, temperature=0,
                    stream_options=dict(include_usage=True), reasoning_effort="low",
                    max_tokens=limit, seed=1)
        if step == "prime":
            limit = body["max_tokens"] = 32
        if case == "reserve" or step == "prime":
            body["thinking_budget"] = 8
        packed = json.dumps(body).encode()
        start = monotonic()
        with client.request("/v1/chat/completions", packed) as reply:
            row, message = read_reply(reply, start, events[i])
        row.update(id=f"{i}.{step}", start_s=start - zero, request_sha256=digest(body), limit=limit)
        if case == "reserve":
            row["correct"] = message["content"].strip() == "OK" and row["finish"] == "stop"
        rows.append(row)
        histories[i].append(message)

    zero = monotonic()
    if case == "warm-fork":
        generate(0, "prime")
        # Keep the complete assistant turn between user turns. The template
        # merges consecutive user messages, which could break prefix reuse.
        root = histories[0]
        histories = [root + [dict(role="user", content=f"{extension}Reviewer {i}. {TASK}")]
                     for i in range(width)]
    if case == "parent":
        generate(0, "initial")
    with ThreadPoolExecutor(max_workers=1 if args.serial else width) as pool:
        jobs = []
        for i in range(int(case == "parent"), width):
            if case == "arrival" and i == width - 1:
                for event in events[:-1]:
                    event.wait()
            jobs.append(pool.submit(run, i))
        for job in jobs:
            job.result()
    if case == "parent":
        histories[0].append(dict(role="user", content="Resume the audit with the next 100 items."))
        generate(0, "resume")
    wall = monotonic() - zero
    rows.sort(key=lambda row: row["id"])
    result = dict(trial=tag, serial=args.serial, seconds=wall, requests=rows,
                  aggregate_decode_tokens_s=aggregate_decode(rows),
                  aggregate_tokens_s=ratio(sum(r["generated"] for r in rows), wall))
    if case == "warm-fork":
        workers = [r for r in rows if r["id"] != "0.prime"]
        result["workers_seconds"] = (max(r["start_s"] + r["seconds"] for r in workers)
                                     - min(r["start_s"] for r in workers))
    if case == "arrival":
        at = next(r["start_s"] for r in rows if r["id"] == f"{width - 1}.0")
        result["active_at_arrival"] = sum(
            r["start_s"] + r["first_chunk_ms"] / 1000 <= at < r["start_s"] + r["last_chunk_ms"] / 1000
            for r in rows if r["id"] != f"{width - 1}.0")
    return result


def sample_resources(pid, stop, samples):
    while not stop.is_set():
        sample = {}
        if pid:
            try:
                rss = subprocess.check_output(["ps", "-o", "rss=", "-p", str(int(pid))],
                                              timeout=2, stderr=subprocess.DEVNULL)
                sample["rss_mib"] = int(rss) / 1024
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
        if sys.platform == "darwin":
            try:
                raw = subprocess.check_output(["ioreg", "-a", "-r", "-c", "AGXAccelerator", "-d", "1"],
                                              timeout=2, stderr=subprocess.DEVNULL)
                devices = plistlib.loads(raw)
                if len(devices) == 1:
                    pct = float(devices[0]["PerformanceStatistics"]["Device Utilization %"])
                    if 0 <= pct <= 100:
                        sample["gpu_pct"] = pct
            except (OSError, ValueError, TypeError, KeyError, plistlib.InvalidFileException,
                    subprocess.SubprocessError):
                pass
        if not stop.is_set():
            samples.append(sample)
        stop.wait(0.5)


def measured_trial(client, args, case, context, width):
    if not args.sample:
        return trial(client, args, case, context, width)
    with client.request("/v1/metrics") as reply:
        pid = json.load(reply).get("pid")
    stop, samples = threading.Event(), []
    sampler = threading.Thread(target=sample_resources, args=(pid, stop, samples))
    sampler.start()
    try:
        result = trial(client, args, case, context, width)
    finally:
        stop.set()
        sampler.join()
    rss = [s["rss_mib"] for s in samples if "rss_mib" in s]
    gpu = [s["gpu_pct"] for s in samples if "gpu_pct" in s]
    result.update(peak_rss_mib=max(rss, default=None), rss_samples=len(rss),
                  mean_gpu_pct=ratio(sum(gpu), len(gpu)), gpu_samples=len(gpu))
    return result


def signature(result):
    return {row["id"]: [row[k] for k in ("request_sha256", "output_sha256", "finish", "generated", "prompt")]
            for row in result["requests"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8345)
    parser.add_argument("--contexts", nargs="+", type=int, default=[8192])
    parser.add_argument("--streams", nargs="+", type=int, default=[1, 2, 3, 4, 8])
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--reserve", type=int, default=65536)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--tool-records", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if min(*args.contexts, *args.streams, args.tokens, args.reserve, args.rounds,
           args.tool_records, args.timeout) <= 0:
        parser.error("sizes and timeout must be positive")
    references = {}
    if args.reference:
        for line in args.reference.read_text().splitlines():
            result = json.loads(line)
            if result["trial"] in references:
                parser.error("duplicate reference trial")
            references[result["trial"]] = signature(result)
    client = Client(args)
    client.calibrate()
    failed = False
    ran = 0
    for context in args.contexts:
        for width in args.streams:
            for case in args.cases:
                if width == 1 and case in ("shared", "parent", "arrival"):
                    continue
                if context >= client.cap:
                    print(f"Skipping {case}.{context}.{width} (cap {client.cap})", file=sys.stderr)
                    continue
                result = measured_trial(client, args, case, context, width)
                if args.reference:
                    result["match"] = references.get(result["trial"]) == signature(result)
                    failed |= not result["match"]
                failed |= any(not r.get("correct", True) for r in result["requests"])
                print(json.dumps(result, allow_nan=False), flush=True)
                ran += 1
    return int(failed or not ran)


if __name__ == "__main__":
    sys.exit(main())
