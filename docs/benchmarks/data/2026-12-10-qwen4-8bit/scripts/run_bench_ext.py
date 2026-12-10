#!/usr/bin/env python3
"""Protocol client: drives an OpenAI-compatible streaming server, records wall-clock timing.

Copy of bench/protocol/run_bench.py for outside engines (2026-12-10 cross-engine 8-bit comparison). Two changes,
neither is used for DankAttn runs: requests ask for usage in the stream (stream_options.include_usage, for engines that
only send completion_tokens when asked), and a reasoning delta is also read from `reasoning` (not only
`reasoning_content`), so timing starts at the first thinking token on engines that use that field name.

  python run_bench.py --prompts prompts.json --phase PHASE --runs N --temp T --label NAME --out requests.jsonl
      [--base http://127.0.0.1:8342] [--max-tokens N] [--extra-runs N --spread F]

Phases: warmup · first (one request right after launch) · speed · exact · ladder · streams ·
turns (a reply, then a follow-up that reuses it) · drift (speed set with the same tag every run).
Stdlib only (runs in any Python 3.10+ next to the server). One JSON line per request, raw fields
only; summarize.py does the statistics. Timing is taken at this client, on the server's machine.
"""
import argparse, hashlib, http.client, json, subprocess, sys, threading, time
from urllib.parse import urlparse


def wired_gb():
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        page = int(out.split("page size of ")[1].split(" ")[0])
        for line in out.splitlines():
            if line.startswith("Pages wired down"):
                return round(int(line.split(":")[1].strip(" .")) * page / 1e9, 2)
    except Exception:
        return None


def seed_of(qid):
    return int(hashlib.sha256(qid.encode()).hexdigest()[:8], 16)


def tag(nonce):
    # opaque per-run tag so no earlier prompt's cache is reused; hex so the model doesn't read it as words
    return hashlib.sha256(nonce.encode()).hexdigest()[:8]


def one(base, prompt, nonce, temp, max_tokens, model, messages=None):
    u = urlparse(base)
    msgs = messages or [{"role": "user", "content": f"[{tag(nonce)}]\n{prompt['text']}"}]
    body = json.dumps({"model": model, "stream": True, "max_tokens": max_tokens, "temperature": temp,
                       "top_p": 1.0, "seed": seed_of(prompt["id"]), "messages": msgs,
                       "stream_options": {"include_usage": True}})
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=3600)
    t0 = time.perf_counter()
    c.request("POST", "/v1/chat/completions", body, {"content-type": "application/json"})
    r = c.getresponse()
    rec = {"status": r.status, "t_first": None, "t_last": None, "text": "", "reasoning": "", "content": "",
           "usage": None, "finish": None}
    if r.status != 200:
        rec["error"] = r.read().decode(errors="replace")[:500]
        return rec
    while True:
        line = r.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        now = time.perf_counter() - t0
        d = json.loads(data)
        if d.get("usage"):
            rec["usage"] = d["usage"]
        for ch in d.get("choices") or []:
            delta = ch.get("delta") or {}
            rs, ct = delta.get("reasoning_content") or delta.get("reasoning") or "", delta.get("content") or ""
            if rs or ct:
                if rec["t_first"] is None:
                    rec["t_first"] = now
                rec["t_last"] = now
                rec["reasoning"] += rs
                rec["content"] += ct
                rec["text"] += rs + ct
            if ch.get("finish_reason"):
                rec["finish"] = ch["finish_reason"]
    rec["t_end"] = time.perf_counter() - t0
    c.close()
    return rec


FAILED = None  # set in main: writes a failed attempt as its own row before the retry


def health_up(base, timeout=300):
    u = urlparse(base)
    t = time.time()
    while time.time() - t < timeout:
        try:
            c = http.client.HTTPConnection(u.hostname, u.port, timeout=5)
            c.request("GET", "/health")
            st = json.loads(c.getresponse().read() or b"{}")
            c.close()
            if st.get("state") == "up":
                return st
        except Exception:
            pass
        time.sleep(1)
    return None


def one_retry(base, prompt, nonce, temp, max_tokens, model, messages=None):
    """one(), and if it failed or was cut short (no finish reason: the engine exited mid-reply), record the
    attempt, wait for the engine to come back, and run the same request once more."""
    rec = one(base, prompt, nonce, temp, max_tokens, model, messages)
    if rec["status"] == 200 and rec.get("finish") is not None and not rec.get("error"):
        return rec
    if FAILED:
        FAILED(id=prompt.get("id"), attempt_failed=True, **rec)
    st = health_up(base)
    print(f"request {prompt.get('id')} failed (status {rec['status']}, finish {rec.get('finish')}); "
          f"engine {'back, restarts ' + str(st.get('restarts')) if st else 'not back after 300 s'}; retrying once",
          file=sys.stderr, flush=True)
    rec = one(base, prompt, nonce, temp, max_tokens, model, messages)
    rec["retry"] = 1
    return rec


def rate(rec):
    n = (rec.get("usage") or {}).get("completion_tokens") or 0
    if n > 1 and rec.get("t_first") is not None and rec["t_last"] > rec["t_first"]:
        return (n - 1) / (rec["t_last"] - rec["t_first"])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8342")
    ap.add_argument("--model", default="inkling-2-mini")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--phase", required=True, choices=["warmup", "first", "speed", "exact", "ladder", "streams", "turns", "drift"])
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--extra-runs", type=int, default=0, help="speed: runs to add if the run spread exceeds --spread")
    ap.add_argument("--spread", type=float, default=0.03, help="speed: (max-min)/median of per-run decode medians")
    ap.add_argument("--temp", type=float, required=True)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--label", required=True, help="e.g. spec-on / spec-off")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = json.load(open(a.prompts))
    f = open(a.out, "a")
    common = dict(label=a.label, phase=a.phase, temp=a.temp)
    emit = lambda **kw: (f.write(json.dumps({**common, **kw}) + "\n"), f.flush())
    global FAILED
    FAILED = emit
    log = lambda s: print(s, file=sys.stderr, flush=True)

    if a.phase == "warmup":
        for i, p in enumerate(P["speed"][:2]):
            one(a.base, p, f"warmup-{time.time_ns()}-{i}", a.temp, 64, a.model)
        return

    if a.phase == "first":  # the first request after the server came up
        p = P["speed"][0]
        rec = one_retry(a.base, p, f"first-{time.time_ns()}", a.temp, a.max_tokens or 32, a.model)
        emit(run=0, id=p["id"], category=p["category"], max_tokens=a.max_tokens or 32, **rec)
        return

    if a.phase in ("speed", "exact", "drift"):
        mt = a.max_tokens or 256
        per_run, run, target = [], 0, a.runs
        while run < target:
            rates = []
            for i, p in enumerate(P["speed"]):
                if a.phase == "exact":    # same prompt in both server modes, per temperature
                    nonce = f"exact-t{a.temp:g}-{i}"
                elif a.phase == "drift":  # same prompt every run: tests whether run-to-run text causes drift
                    nonce = f"drift-{i}"
                else:
                    nonce = f"{a.label}-{a.phase}-r{run}-{i}"
                rec = one_retry(a.base, p, nonce, a.temp, mt, a.model)
                emit(run=run, id=p["id"], category=p["category"], max_tokens=mt, **rec)
                r = rate(rec)
                if r:
                    rates.append(r)
                log(f"{a.label} {a.phase} t{a.temp:g} r{run} {i+1}/{len(P['speed'])}")
            rates.sort()
            per_run.append(rates[len(rates) // 2] if rates else 0)
            run += 1
            if run == a.runs and a.extra_runs and len(per_run) > 1:
                med = sorted(per_run)[len(per_run) // 2]
                spread = (max(per_run) - min(per_run)) / med if med else 1
                log(f"{a.label} {a.phase} spread {spread:.4f} over {len(per_run)} runs")
                if spread > a.spread:
                    target += a.extra_runs

    elif a.phase == "ladder":
        mt = a.max_tokens or 128
        for step, ps in P["ladder"].items():
            for run in range(a.runs):
                for i, p in enumerate(ps):
                    w0 = wired_gb()
                    rec = one_retry(a.base, p, f"{a.label}-ladder-{step}-r{run}-{i}", a.temp, mt, a.model)
                    emit(run=run, step=step, id=p["id"], category=p["category"], max_tokens=mt,
                         wired_before_gb=w0, wired_after_gb=wired_gb(), **rec)
                    log(f"{a.label} ladder {step} r{run} {i+1}/{len(ps)}")

    elif a.phase == "streams":
        mt = a.max_tokens or 256
        for n in (1, 2, 4, 8):
            for run in range(a.runs):
                ps = P["streams"][:n]
                res = [None] * n
                gate = threading.Barrier(n)

                def go(k):
                    gate.wait()
                    t = time.perf_counter()
                    res[k] = (t, one_retry(a.base, ps[k], f"{a.label}-streams{n}-r{run}-{k}", a.temp, mt, a.model))

                th = [threading.Thread(target=go, args=(k,)) for k in range(n)]
                [t.start() for t in th]
                [t.join() for t in th]
                t_start = min(r[0] for r in res)
                for k, (t, rec) in enumerate(res):
                    emit(run=run, streams=n, lane=k, id=ps[k]["id"], max_tokens=mt, t_start_offset=t - t_start, **rec)
                log(f"{a.label} streams {n} r{run}")

    elif a.phase == "turns":
        # two prompts per category: turn 1 cold, then a follow-up carrying the reply back, as a chat client does
        mt = a.max_tokens or 256
        cats = {}
        for p in P["speed"]:
            cats.setdefault(p["category"], []).append(p)
        picks = [p for c in sorted(cats) for p in cats[c][:2]]
        for run in range(a.runs):
            for i, p in enumerate(picks):
                user1 = {"role": "user", "content": f"[{tag(f'{a.label}-turns-r{run}-{i}')}]\n{p['text']}"}
                r1 = one_retry(a.base, p, None, a.temp, mt, a.model, messages=[user1])
                emit(run=run, turn=1, id=p["id"], category=p["category"], max_tokens=mt, **r1)
                asst = {"role": "assistant", "content": r1["content"], "reasoning_content": r1["reasoning"]}
                follow = {"role": "user", "content": "Thanks. Now give me the short version in two sentences."}
                r2 = one_retry(a.base, p, None, a.temp, 64, a.model, messages=[user1, asst, follow])
                emit(run=run, turn=2, id=p["id"], category=p["category"], max_tokens=64, **r2)
                log(f"{a.label} turns r{run} {i+1}/{len(picks)}")


if __name__ == "__main__":
    main()
