"""OpenAI-compatible HTTP front end for DankAttn Hy4 (Hy4-flash on DankAttn, Mac Studio).

Uses server/engine_frontend.py for engine supervision, binary framing, prefix splicing, and common routes;
this module carries Hy4's chat template (reasoning_effort high | no_think; max -> high, enable_thinking: false -> no_think), <think:opensource> reasoning
split, <tool_call:opensource> tool parsing, and user stop sequences.

  python3 server/hy4_server.py --pack ./pack-g64-gptq-v3 --port 8341
"""
import argparse, asyncio, itertools, json, os, re, struct, sys, time, uuid

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import jinja2
from tokenizers import Tokenizer
from fastapi import FastAPI, Request
import uvicorn

from engine_frontend import (
    BadRequest, ConstrainedDriver, EngineProc, Hy4StreamToolParser, PayloadTooLarge, PrefixSplicer, Splitter, Unavailable,
    add_security_args, bad_request, effective_tools, env_alias, get_vocab_masker_async, install_security_middleware,
    is_prediction_workset, json_body, make_jinja_env, normalize_messages, parse_chat_params, parse_prediction, payload_too_large,
    register_common_routes, run_chat_completion_n, safe_template_kwargs, unavailable,
)
from vision_preproc import MAX_IMAGES, extract_image_urls, preprocess_image
from parallel_2d import register_2d_routes
from tool_grammar import hy4_tool_grammar, wants_tool_grammar

ap = argparse.ArgumentParser()
ap.add_argument("--pack", required=True)
ap.add_argument("--engine", default=os.path.abspath(os.path.join(_HERE, "..", "build", "dankattn-hy4")))
ap.add_argument("--cap", type=int, default=262144)
ap.add_argument("--port", type=int, default=8341)
ap.add_argument("--model-id", default="hy4-flash")
ap.add_argument("--no-spec", action="store_true")
ap.add_argument("--thinking-budget", type=int,
                default=int(os.environ.get("DANKATTN_THINK_BUDGET", "0")),
                help="default cap on thinking tokens (0: none); a request's thinking_budget overrides it")
ap.add_argument("--idle-unload", type=float,
                default=float(os.environ.get("DANKATTN_IDLE_UNLOAD", "0")),
                help="stop engine to release GPU RAM after N idle seconds (0: stay loaded; wakes via pcache)")
ap.add_argument("--allow-local-media", default=os.environ.get("DANKATTN_ALLOW_LOCAL_MEDIA", ""),
                help="optional directory from which file:// or local image paths may be loaded (default: disabled)")
add_security_args(ap)
args = ap.parse_args()

tok = Tokenizer.from_file(os.path.join(args.pack, "tokenizer.json"))
template = make_jinja_env().from_string(open(os.path.join(args.pack, "chat_template.jinja")).read())
HY_END = "<｜hy_end:opensource｜>"
IMAGE_PAD = "<｜hy_image▁pad:opensource｜>"
THINK_OPEN, THINK_CLOSE = "<think:opensource>", "</think:opensource>"
STOPS = [tok.token_to_id(HY_END)]
IMAGE_PAD_ID = tok.token_to_id(IMAGE_PAD)
THINK_END = tok.token_to_id(THINK_CLOSE)
THINK_FORCE = tok.encode("\n\n" + THINK_CLOSE, add_special_tokens=False).ids
# Upstream tencent/Hy4-flash (b2498eba, 2026-11-19) dropped 'max' from chat_template.jinja;
# map legacy 'max' -> 'high' and OpenAI-style 'none'/'off' -> 'no_think'.
EFFORT_MAP = {"max": "high", "high": "high", "no_think": "no_think", "none": "no_think", "off": "no_think"}

eng = EngineProc(
    [args.engine, args.pack, "serve"],
    env=dict(os.environ, HY4_CAP=str(args.cap)),
    default_stops=STOPS,
    think_end=THINK_END,
    think_force=THINK_FORCE,
    idle_unload_s=args.idle_unload,
)
splicer = PrefixSplicer(tok, max_held=16)


def render(body):
    kw = safe_template_kwargs(body)
    msgs = normalize_messages(body, keep_vision=True)
    eff_tools, _, _, _ = effective_tools(body)
    et_kw = kw.pop("enable_thinking", None)
    et_top = body.get("enable_thinking", None)
    et = et_kw if et_kw is not None else et_top
    if "reasoning_effort" in kw:
        if kw["reasoning_effort"] in EFFORT_MAP:
            kw["reasoning_effort"] = EFFORT_MAP[kw["reasoning_effort"]]
    else:
        eff = body.get("reasoning_effort")
        if eff in EFFORT_MAP:
            kw["reasoning_effort"] = EFFORT_MAP[eff]
    if et is False and "reasoning_effort" not in kw:
        kw["reasoning_effort"] = "no_think"
    return template.render(messages=msgs, tools=eff_tools, add_generation_prompt=True, **kw)


TOOL_RE = re.compile(r"<tool_call:opensource>\s*([^<\s]+)\s*(.*?)</tool_call:opensource>", re.S)
PARAM_RE = re.compile(r"<arg_key:opensource>(.*?)</arg_key:opensource>\s*<arg_value:opensource>(.*?)</arg_value:opensource>", re.S)
CALLS_RE = re.compile(r"<tool_calls:opensource>.*?(</tool_calls:opensource>|$)", re.S)
TOOL_START = "<tool_calls:opensource>"


def parse_tools(text, enabled=True):
    calls = []
    if not enabled:
        return text.strip(), calls
    for m in TOOL_RE.finditer(text):
        a = {}
        for p in PARAM_RE.finditer(m.group(2)):
            k, v = p.group(1).strip(), p.group(2)
            try:
                a[k] = json.loads(v)
            except Exception:
                a[k] = v
        calls.append({"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
                      "function": {"name": m.group(1), "arguments": json.dumps(a, ensure_ascii=False)}})
    content = CALLS_RE.sub("", text).strip() if calls else text.strip()
    return content, calls


def _hy4_lanes():
    side_cap = int(env_alias("DANKATTN_SIDE_CAP", "HY4_SIDE_CAP", "32768") or "0")
    n_side = int(env_alias("DANKATTN_SIDE_LANES", "HY4_SIDE_LANES", "3") or "0") if side_cap > 0 else 0
    return 1 + max(0, n_side)


app = FastAPI()
install_security_middleware(app, allow_hosts=args.allow_host, api_key=args.api_key, max_body_mb=args.max_body_mb)
_gids = itertools.count(1)
_HAS_VISION = os.path.exists(os.path.join(args.pack, "vision", "manifest.json")) or os.path.exists(os.path.join(args.pack, "vit.bin"))
register_common_routes(
    app, eng, args.model_id, args.cap, _hy4_lanes, render, tok,
    extra_model_fields={"capabilities": {"synchronized_start": _hy4_lanes() > 1, "max_group": _hy4_lanes(), "vision": _HAS_VISION, "parallel_2d": _hy4_lanes() >= 2}},
)
register_2d_routes(
    app, eng, tok, lambda body: (splicer.splice(render(body)), render(body).endswith(THINK_OPEN)),
    lambda: next(_gids), _hy4_lanes, args.model_id,
    think_end=THINK_END, no_spec=args.no_spec, think_close=THINK_CLOSE, stop_markers=(HY_END, THINK_OPEN),
)


@app.post("/v1/chat/completions")
async def chat(request: Request):
    try:
        body = await json_body(request)
    except PayloadTooLarge as e:
        return payload_too_large(str(e))
    if body is None:
        return bad_request("the request body must be JSON")
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
        return bad_request("messages must be a non-empty list")
    from mongrel_kv_bridge import has_mongrel_kv_fields
    if has_mongrel_kv_fields(body):
        return bad_request("MongrelKV is not supported on Hy4")
    try:
        p = parse_chat_params(body, default_max_new=4096, default_temp=0.9, default_top_p=1.0, default_top_k=0)
    except BadRequest as e:
        return bad_request(str(e))
    max_new, temp, top_p, top_k, min_p, seed, tb, stop_strs = (
        p["max_new"], p["temp"], p["top_p"], p["top_k"], p["min_p"], p["seed"], p["thinking_budget"], p["stop_strs"]
    )
    try:
        prompt = render(body)
        img_urls = extract_image_urls(body["messages"])
    except (BadRequest, ValueError) as e:
        return bad_request(str(e))
    except jinja2.exceptions.TemplateError as e:
        return bad_request(f"chat template: {e}")
    vision_imgs = None
    if img_urls:
        if len(img_urls) > MAX_IMAGES:
            return bad_request(f"too many images ({len(img_urls)} > {MAX_IMAGES})")
        try:
            vision_imgs = await asyncio.to_thread(
                lambda: [preprocess_image(u, allow_local_media=args.allow_local_media) for u in img_urls]
            )
        except Exception as e:
            return bad_request(f"image preprocessing failed: {e}")
    raw_ids = await asyncio.to_thread(splicer.splice, prompt)
    try:
        await asyncio.to_thread(eng.ensure_awake)
    except Unavailable as e:
        return unavailable(str(e))
    if vision_imgs:
        ids = []
        img_i = 0
        for tid in raw_ids:
            if tid == IMAGE_PAD_ID and img_i < len(vision_imgs):
                im = vision_imgs[img_i]
                im["tok_off"] = len(ids)
                ids.extend([IMAGE_PAD_ID] * im["n_tokens"])
                img_i += 1
            else:
                ids.append(tid)
        if img_i != len(vision_imgs):
            return bad_request(f"image placeholder mismatch: template emitted {img_i}, request had {len(vision_imgs)}")
    else:
        ids = raw_ids
    extra_stops = []
    for s in stop_strs:
        sids = tok.encode(s, add_special_tokens=False).ids
        if len(sids) == 1:
            extra_stops.append(sids[0])
    thinking = prompt.endswith(THINK_OPEN)
    eff_tools, use_tools, _, _ = effective_tools(body)
    spec = not args.no_spec
    budget = (tb if tb is not None else args.thinking_budget) if thinking else 0
    rid, created = "chatcmpl-" + uuid.uuid4().hex[:16], int(time.time())
    loop = asyncio.get_running_loop()

    rf = p["response_format"]
    tc_mode, tc_name = p["tool_choice_mode"], p["tool_choice_name"]
    top_lp = p["top_logprobs"]
    penalties = p["penalties"]
    n_choices = p["n"]
    tool_dfa = None
    if use_tools and wants_tool_grammar(eff_tools, tc_mode):
        try:
            tool_dfa = hy4_tool_grammar(eff_tools, tc_mode, tc_name)
        except ValueError as e:
            return bad_request(str(e))
        budget = 0
    need_constrained = (tool_dfa is not None) or (rf is not None)
    masker = await get_vocab_masker_async(tok) if need_constrained else None
    pred_ids = parse_prediction(body, tok)
    pred_ws = is_prediction_workset(body)
    lanes = []
    cdrvs = []
    try:
        for i in range(n_choices):
            q: asyncio.Queue = asyncio.Queue()
            held_ids = list(ids)
            cdrv = (
                ConstrainedDriver(
                    eng, tok, {} if tool_dfa is not None else rf,
                    tuple(eng.default_stops) + tuple(extra_stops), thinking, THINK_CLOSE,
                    allow_ff=(top_lp is None), masker=masker,
                    dfa=tool_dfa,
                )
                if need_constrained else None
            )

            def _make_track(q_ref, h_ref, c_ref):
                def track(item):
                    if isinstance(item, tuple) and item:
                        tag = item[0]
                        if tag == "spec_probe":
                            if c_ref is not None:
                                c_ref.on_spec_probe(item[1])
                            return
                        if tag == "spec_accept":
                            if c_ref is not None:
                                c_ref.on_spec_accept(item[1])
                            return
                    if isinstance(item, int):
                        h_ref.append(item)
                        if c_ref is not None:
                            c_ref.on_token(item)
                    elif isinstance(item, dict):
                        if c_ref is not None:
                            c_ref.close()
                        if "error" not in item:
                            splicer.hold(h_ref)
                    loop.call_soon_threadsafe(q_ref.put_nowait, item)
                return track

            cb = eng.metered(_make_track(q, held_ids, cdrv))
            c_seed = (seed + i) & ((1 << 64) - 1)
            eid = await eng.submit_async(ids, max_new, spec, temp, top_p, top_k, c_seed, cb,
                                         think_budget=budget, min_p=min_p, extra_stops=extra_stops, vision_imgs=vision_imgs,
                                         constrained=(cdrv is not None), top_logprobs=top_lp, penalties=penalties,
                                         prediction=pred_ids, prediction_workset=pred_ws)
            if cdrv is not None:
                cdrvs.append(cdrv)
                cdrv.start(eid)
            sp = Splitter(tok, thinking, THINK_CLOSE, (HY_END, THINK_OPEN))
            lanes.append((eid, q, sp))
    except asyncio.CancelledError:
        for c in cdrvs:
            c.close()
        for eid, _, _ in lanes:
            eng.cancel(eid)
        raise
    except Unavailable as e:
        for c in cdrvs:
            c.close()
        for eid, _, _ in lanes:
            eng.cancel(eid)
        return unavailable(str(e))
    except struct.error as e:
        for c in cdrvs:
            c.close()
        for eid, _, _ in lanes:
            eng.cancel(eid)
        return bad_request(f"request does not fit the engine protocol: {e}")
    return await run_chat_completion_n(
        request, body, eng, lanes,
        rid=rid, created=created, model_id=args.model_id, max_new=max_new,
        stop_strs=stop_strs, parse_tools_for_sp=lambda sp_i: parse_tools(sp_i.content, use_tools),
        use_tools=use_tools, tool_start=TOOL_START, tool_strip_re=CALLS_RE, tool_lookback=24,
        tool_stream_parser_factory=Hy4StreamToolParser,
        stream_usage_mode=p["stream_usage_mode"], response_format=rf,
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
