"""Loopback OpenAI, Anthropic and Responses front end for the NemoChonk engine."""
import argparse
import asyncio
import math
import os
from pathlib import Path
import re
import struct
import sys
import time
from types import SimpleNamespace
import uuid

import uvicorn
from fastapi import FastAPI, Request

from engine_frontend import (
    BadRequest, ConstrainedDriver, EngineProc, PayloadTooLarge, Unavailable, add_security_args, bad_request,
    effective_tools, get_vocab_masker_async, install_security_middleware, json_body, parse_chat_params, payload_too_large,
    queue_callback, register_common_routes, run_chat_completion_n, unavailable,
)
from json_schema_dfa import JsonSchemaDFA
from nemochonk_pack import check_pack
from nemochonk_chat import MIN_P, Reply, Tekken, TekkenStreamToolParser, encode_chat


class NemoEngine(EngineProc):
    """Keep EngineProc's protocol, resume and idle watchdog with explicit POSIX pipes."""

    no_spec = False

    def _submit(self, ids, max_new, spec, *args, **kwargs):
        # The shared legacy completions route requests speculation by default.
        return super()._submit(ids, max_new, spec and not self.no_spec, *args, **kwargs)

    def metered(self, cb):
        deliver = super().metered(cb)
        if self.env.get("DANKATTN_NC_TIMINGS") != "1":
            return deliver
        # Timestamp raw committed token IDs before detokenization, including
        # hidden reasoning and tokens coalesced into a single SSE chunk.
        start = time.monotonic()
        stamps = []

        def timed(item):
            if isinstance(item, int):
                stamps.append(time.monotonic())
            elif isinstance(item, dict) and stamps and len(stamps) == item.get("generated"):
                item.setdefault("timings", {}).update(
                    first_token_ms=1000 * (stamps[0] - start),
                    first_token_monotonic_ms=1000 * stamps[0],
                    token_gaps_ms=[round(1000 * (b-a), 4) for a, b in zip(stamps, stamps[1:])])
            deliver(item)

        timed.reject = deliver.reject
        return timed

    def _spawn(self):
        reader, writer = os.pipe()
        try:
            out, child_out = os.pipe()
            try:
                # Python pipes are close-on-exec. Only the duplicated stdio survives.
                pid = os.posix_spawn(self.cmd[0], self.cmd, self.env, file_actions=[
                    (os.POSIX_SPAWN_DUP2, reader, 0), (os.POSIX_SPAWN_DUP2, child_out, 1)])
            except OSError:
                os.close(out)
                raise
            finally:
                os.close(child_out)
        except OSError:
            os.close(writer)
            raise
        finally:
            os.close(reader)
        return SimpleNamespace(pid=pid, stdin=os.fdopen(writer, "wb"), stdout=os.fdopen(out, "rb"))

    def _supervise(self):
        exits = []
        while True:
            with self.state_cv:
                self.state.update(state="starting", since=time.time())
                self.state_cv.notify_all()
            try:
                self.engine = proc = self._spawn()
            except OSError as exc:
                print(f"engine launch failed: {exc}", file=sys.stderr, flush=True)
                os._exit(1)
            self.state["pid"] = proc.pid
            with proc.stdin, proc.stdout:
                self._demux(proc)
            _, status = os.waitpid(proc.pid, 0)
            with self.state_cv:
                if self._sleep_req:
                    self._sleep_req = False
                    self.state.update(state="sleeping", pid=0, since=time.time())
                    self.state_cv.notify_all()
                    self.state_cv.wait_for(lambda: self._wake_req)
                    self._wake_req = False
                    continue
            now = time.monotonic()
            exits = [t for t in exits if now - t < self.CRASH_WINDOW_S] + [now]
            print(f"engine exited with {os.waitstatus_to_exitcode(status)}", file=sys.stderr, flush=True)
            if len(exits) >= self.CRASH_MAX:
                os._exit(1)
            self.state["restarts"] += 1
            time.sleep(2)


def constrained_callback(driver, deliver):
    # Forward speculative mask probes/accepts (OPSM overlap) alongside committed tokens.
    def track(item):
        if isinstance(item, tuple) and item and item[0] in ("spec_probe", "spec_accept"):
            (driver.on_spec_probe if item[0] == "spec_probe" else driver.on_spec_accept)(item[1])
            return
        if isinstance(item, int):
            driver.on_token(item)
        elif isinstance(item, dict):
            driver.close()
        deliver(item)
    return track


def _valid_lora_scale(text):
    # Parse the same decimal syntax and FP32 range as the native loader.
    match = re.fullmatch(r"([+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+))(?:[eE][+-]?[0-9]+)?", text)
    if not match:
        return False
    try:
        value, = struct.unpack("<f", struct.pack("<f", float(text)))
    except OverflowError:
        return False
    # A literal zero disables a slot. Underflow is a configuration error.
    return math.isfinite(value) and (value != 0 or not re.search("[1-9]", match[1]))


def lora_slots(spec, model_id):
    """Mirror the engine's positional slots. Never drop a bad entry and renumber the rest."""
    if not spec:
        return {}
    slots = {}
    base = f"{model_id}-base"
    space = " \t\n\r\f\v"
    for index, item in enumerate(spec.split(","), 1):
        if index > 15:
            raise ValueError("DANKATTN_NC_LORAS supports at most 15 adapters")
        alias, eq, path = item.partition("=")
        if not eq:
            alias, path = f"lora{index}", item
        alias, path = alias.strip(space), path.strip(space)
        if "@" in path:
            path, scale = path.rsplit("@", 1)
            scale = scale.strip(space)
            if not _valid_lora_scale(scale):
                raise ValueError(f"invalid DANKATTN_NC_LORAS scale at slot {index}")
        if not alias or not path.strip(space):
            raise ValueError(f"empty DANKATTN_NC_LORAS alias or path at slot {index}")
        if alias in slots or alias in (base, model_id):
            raise ValueError(f"duplicate or reserved DANKATTN_NC_LORAS alias {alias!r}")
        slots[alias] = index
    slots[base] = 0
    return slots


def create_app(args):
    slots = lora_slots(os.environ.get("DANKATTN_NC_LORAS"), args.model_id)

    def resolve_model(body):
        name = body.get("model") or args.model_id
        if not slots or name == args.model_id:
            return args.model_id, None  # engine default
        if not isinstance(name, str) or name not in slots:
            raise BadRequest("unknown model, see /v1/models")
        return name, slots[name]

    pack = Path(args.pack)
    tok = Tekken(pack / "tekken.json")
    quant = os.getenv("DANKATTN_NC_GDP_QUANT", "0")
    vision = bool(check_pack(pack, verify_gdp=quant in ("1", "auto", "w8", "mxfp8"))["overlays"].get("vision"))
    end = tok.special("[/THINK]")
    eng = NemoEngine([args.engine, args.pack, "serve"],
                     env=dict(os.environ, _DANKATTN_NC_REPORT="1", NEMOCHONK_CAP=str(args.cap), DANKATTN_CAP=str(args.cap)),
                     default_stops=[tok.special("</s>")], think_end=end, think_force=[end],
                     idle_unload_s=args.idle_unload)

    eng.no_spec = args.no_spec

    def encode(body):
        return encode_chat(tok, body, vision=vision, allow_local_media=args.allow_local_media)

    app = FastAPI()
    install_security_middleware(app, allow_hosts=args.allow_host, api_key=args.api_key,
                                max_body_mb=args.max_body_mb)
    try:
        lanes_cap = max(1, min(16, int(os.environ.get("DANKATTN_NC_LANES", "1"))))
    except ValueError:
        lanes_cap = 1
    register_common_routes(app, eng, args.model_id, args.cap, lambda: getattr(eng, "reported_lanes", lanes_cap), None, tok,
                           encode_fn=lambda body: encode(body)[0],
                           extra_model_fields={"capabilities": {"vision": vision, "max_group": 1}},
                           extra_models=slots.keys(), resolve_model=resolve_model)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        lanes, drivers = [], []
        try:
            body = await json_body(request)
            if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
                return bad_request("messages must be a non-empty list")
            model_id, lora_id = resolve_model(body)
            p = parse_chat_params(body, default_temp=1.0, default_top_p=1.0, default_min_p=MIN_P)
            ids, images = await asyncio.to_thread(encode, body)
            if len(ids) >= args.cap:
                return bad_request("prompt exceeds context capacity")
            tools = effective_tools(body)[1]
            rf = p["response_format"]
            if rf:
                try:
                    template = JsonSchemaDFA(rf["schema"])
                except (TypeError, ValueError, KeyError) as exc:
                    raise BadRequest(f"invalid response_format schema: {exc}") from exc
            masker = await get_vocab_masker_async(tok) if rf else None
            # The prompt ends outside [THINK]. JSON starts immediately, so a
            # forced [/THINK] at the budget boundary would corrupt the grammar.
            budget = 0 if rf else (p["thinking_budget"] or 0)
            await asyncio.to_thread(eng.ensure_awake)
            loop = asyncio.get_running_loop()
            for i in range(p["n"]):
                q = asyncio.Queue()
                cb = queue_callback(loop, q)
                if rf:
                    try:
                        driver = ConstrainedDriver(eng, tok, rf, tuple(eng.default_stops),
                                                   allow_ff=p["top_logprobs"] is None, masker=masker, dfa=template)
                    except (TypeError, ValueError, KeyError) as exc:
                        raise BadRequest(f"invalid response_format schema: {exc}") from exc
                    drivers.append(driver)
                    cb = constrained_callback(driver, cb)
                eid = await eng.submit_async(
                    ids, p["max_new"], not args.no_spec, p["temp"], p["top_p"], p["top_k"],
                    (p["seed"] + i) % (1 << 64), eng.metered(cb),
                    constrained=bool(rf), think_budget=budget, min_p=p["min_p"], vision_imgs=images,
                    top_logprobs=p["top_logprobs"], penalties=p["penalties"], lora_id=lora_id)
                lanes.append((eid, q, Reply(tok, tools)))
                if rf:
                    driver.start(eid)
        except PayloadTooLarge as exc:
            return payload_too_large(str(exc))
        except (BadRequest, Unavailable, struct.error, asyncio.CancelledError) as exc:
            for driver in drivers:
                driver.close()
            for eid, _, _ in lanes:
                eng.cancel(eid)
            if isinstance(exc, asyncio.CancelledError):
                raise
            return unavailable(str(exc)) if isinstance(exc, Unavailable) else bad_request(str(exc))
        return await run_chat_completion_n(
            request, body, eng, lanes, rid="chatcmpl-" + uuid.uuid4().hex[:16], created=int(time.time()),
            model_id=model_id, max_new=p["max_new"], stop_strs=p["stop_strs"],
            parse_tools_for_sp=Reply.parse, tools_take_truncated=True, use_tools=tools,
            tool_stream_parser_factory=TekkenStreamToolParser if body.get("stream") and tools else None,
            tool_start=Reply.START, tool_strip_re=re.compile(Reply.START + ".*", re.S),
            stream_usage_mode=p["stream_usage_mode"], response_format=rf)

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--engine", default=str(Path(__file__).resolve().parents[1] / "build/dankattn-nemochonk"))
    ap.add_argument("--cap", type=int, default=1048576)
    ap.add_argument("--port", type=int, default=8345)
    ap.add_argument("--model-id", default="nemochonk")
    ap.add_argument("--no-spec", action="store_true")
    ap.add_argument("--idle-unload", type=float, default=os.getenv("DANKATTN_IDLE_UNLOAD", "0"))
    ap.add_argument("--allow-local-media", default=os.getenv("DANKATTN_ALLOW_LOCAL_MEDIA", ""))
    add_security_args(ap)
    args = ap.parse_args()
    if not 1 <= args.cap <= 1048576:
        ap.error("--cap must be between 1 and 1048576")
    uvicorn.run(create_app(args), host="127.0.0.1", port=args.port, log_level="warning")
