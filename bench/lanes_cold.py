#!/usr/bin/env python3
"""A cold long prompt arriving while other requests decode, against a running server (stdlib only).

    lanes_cold.py <port> <corpus.txt> <slice> <evict_cmd...>

Starts 3 streaming decode requests, waits until they stream, runs <evict_cmd> (drops the PLE table from the page
cache), then sends a ~60 KB slice of <corpus.txt> (slice k = chars [k*60000, (k+1)*60000)) as one prompt with
max_tokens 1. Prints one JSON line: the cold request's time to first token, and for the decode streams their token
rate before and during the cold request plus their longest gap between streamed chunks while it ran.
"""
import json, subprocess, sys, threading, time, urllib.request

port, corpus, k = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
evict = sys.argv[4:]
URL = f"http://127.0.0.1:{port}/v1/chat/completions"
text = open(corpus, encoding="utf-8", errors="replace").read()[k * 60000:(k + 1) * 60000]


def stream(body, times, stop):
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            if stop.is_set():
                break
            if line.startswith(b"data: ") and b'"content"' in line:
                times.append(time.monotonic())


stop = threading.Event()
dec = [[] for _ in range(3)]
ths = []
for i in range(3):
    body = {"model": "qwen4-35b-a3b", "stream": True, "max_tokens": 3000, "temperature": 0.8, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": f"Write a very long, detailed story (number {i}) about a lighthouse "
                                                     "keeper who collects clocks. Keep going for many pages."}]}
    t = threading.Thread(target=stream, args=(body, dec[i], stop), daemon=True)
    t.start()
    ths.append(t)
t_wait = time.monotonic()
while any(len(d) < 20 for d in dec) and time.monotonic() - t_wait < 60:
    time.sleep(0.1)
time.sleep(2.0)
ev = subprocess.run(evict, capture_output=True, text=True).stdout.strip()
cold = []
body = {"model": "qwen4-35b-a3b", "stream": True, "max_tokens": 1, "temperature": 0, "reasoning_effort": "none",
        "messages": [{"role": "user", "content": "Summarize this source code in one sentence:\n\n" + text}]}
t0 = time.monotonic()
stream(body, cold, threading.Event())
t1 = time.monotonic()
time.sleep(1.0)
stop.set()


def rate(ts, a, b):
    n = sum(1 for x in ts if a <= x < b)
    return n / (b - a) if b > a else 0.0


before = sum(rate(d, t0 - 3.0, t0) for d in dec)
during = sum(rate(d, t0, t1) for d in dec)
gap = 0.0
for d in dec:
    w = [x for x in d if t0 - 0.5 <= x <= t1 + 0.5]
    for a, b in zip(w, w[1:]):
        gap = max(gap, b - a)
print(json.dumps({"slice": k, "evict": ev, "ttft_ms": round(((cold[0] if cold else t1) - t0) * 1000),
                  "cold_ms": round((t1 - t0) * 1000), "decode_tok_s_before": round(before, 1),
                  "decode_tok_s_during": round(during, 1), "decode_max_gap_ms": round(gap * 1000)}))
