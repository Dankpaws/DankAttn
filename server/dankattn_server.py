"""OpenAI-compatible HTTP front end for DankAttn's Qwen engine (build/dankattn): Qwen4 (MoE and dense)
and Qwen3.8-Flash-Next packs.

Uses server/engine_frontend.py for engine supervision, binary framing, and common routes;
this module carries the prompt encoding (Qwen's token-space encoder for Qwen4 packs, the Jinja
template otherwise), fanout start_group support, <think> split, and tool-call parsing.

  python3 server/dankattn_server.py --pack ./pack --port 8340
"""
import argparse, asyncio, itertools, json, os, re, struct, sys, time, uuid

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import jinja2
from tokenizers import Tokenizer
from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
import uvicorn

from engine_frontend import (
    BadRequest, ClientGone, ConstrainedDriver, EngineProc, ModelOutputError, is_prediction_workset,
    parse_chat_params, parse_prediction, PayloadTooLarge, Splitter, Unavailable,
    add_security_args, bad_request, effective_tools, install_security_middleware,
    get_vocab_masker, json_body, make_jinja_env, MAX_MASK_IDS, minds_prune_mode, normalize_messages, num, payload_too_large,
    queue_callback, register_common_routes, run_chat_completion_n, safe_template_kwargs, unavailable,
)
from json_schema_dfa import JsonSchemaDFA, exact_dumps, parse_response_format, schema_validator, valid_json_text
from minds_grammar import MindsGrammarDriver, compile_decisions, compile_enum
import minds_solve
from mongrel_kv_bridge import (
    MongrelKVRequestError,
    MongrelKVServerPolicy,
    enforce_chat_thinking_disabled,
    has_mongrel_kv_fields,
    prepare_mongrel_kv_request,
    reject_unsupported_mongrel_kv_fields,
)
import native_intelligence as native
from parallel_2d import register_2d_routes

ap = argparse.ArgumentParser()
ap.add_argument("--pack", required=True)
ap.add_argument("--engine", default=os.path.abspath(os.path.join(_HERE, "..", "build", "dankattn")))
ap.add_argument("--cap", type=int, default=131072)
ap.add_argument("--port", type=int, default=8340)
ap.add_argument("--model-id", default=None, help="id in /v1/models (default: from the pack's source repo)")
ap.add_argument("--no-spec", action="store_true")
ap.add_argument("--thinking-budget", type=int,
                default=int(os.environ.get("DANKATTN_THINK_BUDGET", "0")),
                help="default cap on thinking tokens (0: none); a request's thinking_budget or reasoning_effort overrides it")
ap.add_argument("--idle-unload", type=float, default=float(os.environ.get("DANKATTN_IDLE_UNLOAD", "0")),
                help="stop the engine after N idle seconds to release its memory (0: stay loaded); the next request "
                     "restarts it and prefills its prompt again")
ap.add_argument("--allow-local-media", default=os.environ.get("DANKATTN_ALLOW_LOCAL_MEDIA", ""),
                help="optional directory from which file:// or local image paths may be loaded (default: disabled)")
add_security_args(ap)
args = ap.parse_args()


def default_model_id(pack):
    """Hub repo name of the checkpoint the pack was converted from (manifest source.repo), lowercased:
    Qwen/Qwen4-35B-A3B -> qwen4-35b-a3b. Packs without one keep the old default."""
    try:
        with open(os.path.join(pack, "manifest.json"), encoding="utf-8") as manifest:
            repo = (json.load(manifest).get("source") or {}).get("repo") or ""
    except (OSError, ValueError):
        repo = ""
    return repo.rsplit("/", 1)[-1].lower() if "/" in repo else "qwen38-flash-next"


if args.model_id is None:
    args.model_id = default_model_id(args.pack)

tok = Tokenizer.from_file(os.path.join(args.pack, "tokenizer.json"))
with open(os.path.join(args.pack, "chat_template.jinja"), encoding="utf-8") as template_file:
    template_src = template_file.read()
template = make_jinja_env().from_string(template_src)
STOPS = [tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")]
THINK_END = tok.token_to_id("</think>")
THINK_FORCE = tok.encode("\n\n</think>\n\n", add_special_tokens=False).ids
EFFORT_BUDGET = {"low": 2048, "medium": 8192}

LANES = int(os.environ.get("DANKATTN_LANES", "0"))
if not 0 <= LANES <= 16:
    ap.error("DANKATTN_LANES must be between 0 and 16")
groups = {}
gids = itertools.count(1)

eng = EngineProc(
    [args.engine, args.pack, "serve", str(args.cap)],
    default_stops=STOPS,
    think_end=THINK_END,
    think_force=THINK_FORCE,
    idle_unload_s=args.idle_unload,
)


def group_of(body):
    g = body.get("start_group")
    if g is None:
        return None
    count, index = g["count"], g["index"]
    if type(count) is not int or type(index) is not int or not 2 <= count <= 16:
        raise ValueError("invalid group")
    key = str(g["id"])
    if key not in groups:
        if len(groups) > 1024:
            groups.pop(next(iter(groups)))
        groups[key] = next(gids)
    return groups[key], count, index


# Qwen4 templates take reasoning_effort in {xhigh, high, low, off} and fail on anything else; map the
# OpenAI top-level field onto that scale (an explicit chat_template_kwargs value wins)
QWEN4_EFFORT = "Supported efforts are xhigh, high, low and off" in template_src
# Qwen4 packs build prompts in token space with Qwen's reference encoder (server/qwen4_chat.py), so
# message text can't become a control token; DANKATTN_QWEN4_ENCODER=0 falls back to the Jinja template
QWEN4 = None
if QWEN4_EFFORT and os.environ.get("DANKATTN_QWEN4_ENCODER", "1") != "0":
    from qwen4_chat import EFFORT_ALIASES, Qwen4Prompt, Qwen4Reply
    import qwen4_tools
    QWEN4 = Qwen4Prompt(os.path.join(args.pack, "tokenizer.json"))
    EFFORT_QWEN4 = EFFORT_ALIASES
    # tool calls are delimited by these control tokens only (server/qwen4_tools.py)
    TOOL_MARKERS = {tok.token_to_id("<tool_call>"): qwen4_tools.CALL_OPEN,
                    tok.token_to_id("</tool_call>"): qwen4_tools.CALL_CLOSE}
    # constrained decoding (strict / required / named tool calls, JSON response formats): server/qwen4_grammar.py
    import qwen4_grammar
    Q4VIEW = qwen4_grammar.TokView(QWEN4.tok.full, QWEN4.tok.plain)
    Q4MASKER = qwen4_grammar.Q4Masker(Q4VIEW)
else:
    EFFORT_QWEN4 = {"none": "off", "minimal": "off", "off": "off", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh"}

# Images: a pack with a vision tower (<pack>/vision, convert/pack_vision.py) on the Qwen4 encoder path.
# Text-only packs must never answer as if they saw an image.
VISION = QWEN4 is not None and os.path.exists(os.path.join(args.pack, "vision", "manifest.json")) and \
    os.environ.get("DANKATTN_VISION", "1") != "0"
if VISION:
    from vision_preproc import MAX_IMAGES, extract_image_specs, preprocess_images_qwen
    IMAGE_PAD_ID = tok.token_to_id("<|image_pad|>")
    VIDEO_PAD_ID = tok.token_to_id("<|video_pad|>")


def encode_with_vision(body):
    """Request body -> (prompt ids, starts inside thinking, vision_imgs or None).

    Expands <|image_pad|> runs using the exact normalized/reordered messages rendered by Qwen4ChatEncoder,
    so /v1/chat/completions, /tokenize, and /v1/messages/count_tokens all agree on token counts and order."""
    if not VISION:
        for m in body.get("messages", []):
            parts = m.get("content") if isinstance(m, dict) else None
            if isinstance(parts, list) and any(isinstance(p, dict) and (
                p.get("type") in ("image", "image_url", "video", "video_url")
                or any(k in p for k in ("image", "image_url", "video", "video_url"))
            ) for p in parts):
                raise BadRequest("this pack has no active vision tower; use a vision-enabled pack")
    if QWEN4 is None:
        prompt = render(body)
        return tok.encode(prompt, add_special_tokens=False).ids, prompt.rstrip().endswith("<think>"), None
    ids, thinking, norm_msgs = QWEN4.encode_with_messages(body, keep_vision=VISION)
    if not VISION:
        return ids, thinking, None
    if VIDEO_PAD_ID is not None and VIDEO_PAD_ID in ids:
        raise BadRequest("video input is not supported yet; pass still images instead")
    if IMAGE_PAD_ID not in ids:
        return ids, thinking, None
    try:
        specs = extract_image_specs(norm_msgs)
    except ValueError as e:
        raise BadRequest(str(e))
    if len(specs) > MAX_IMAGES:
        raise BadRequest(f"too many images ({len(specs)} > {MAX_IMAGES})")
    if ids.count(IMAGE_PAD_ID) != len(specs):
        raise BadRequest(f"image placeholder mismatch: encoder emitted {ids.count(IMAGE_PAD_ID)}, request had {len(specs)}")
    try:
        vision_imgs = preprocess_images_qwen(specs, allow_local_media=args.allow_local_media)
    except Exception as e:
        raise BadRequest(f"image preprocessing failed: {e}")
    out, k = [], 0
    for t in ids:
        if t == IMAGE_PAD_ID:
            vision_imgs[k]["tok_off"] = len(out)
            out.extend([IMAGE_PAD_ID] * vision_imgs[k]["n_tokens"])
            k += 1
        else:
            out.append(t)
    return out, thinking, vision_imgs


def encode(body):
    """Request body -> (prompt ids, whether generation starts inside a thinking block)."""
    ids, thinking, _ = encode_with_vision(body)
    return ids, thinking


def render(body):
    kw = safe_template_kwargs(body)
    if QWEN4_EFFORT and "reasoning_effort" not in kw and "enable_thinking" not in kw:
        e = body.get("reasoning_effort")
        if e is not None:
            if e not in EFFORT_QWEN4:
                raise BadRequest(f"reasoning_effort must be one of {sorted(EFFORT_QWEN4)}")
            kw["reasoning_effort"] = EFFORT_QWEN4[e]
    msgs = normalize_messages(body)
    eff_tools, _, _, _ = effective_tools(body)
    return template.render(messages=msgs, tools=eff_tools, add_generation_prompt=True, **kw)


TOOL_RE = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def parse_tools(text, enabled=True):
    calls = []
    if not enabled:
        return text.strip(), calls
    for m in TOOL_RE.finditer(text):
        a = {}
        for p in PARAM_RE.finditer(m.group(2)):
            v = p.group(2)
            try:
                a[p.group(1)] = json.loads(v)
            except Exception:
                a[p.group(1)] = v
        calls.append({"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
                      "function": {"name": m.group(1), "arguments": json.dumps(a, ensure_ascii=False)}})
    content = TOOL_RE.sub("", text).strip() if calls else text.strip()
    return content, calls


app = FastAPI()
install_security_middleware(app, allow_hosts=args.allow_host, api_key=args.api_key, max_body_mb=args.max_body_mb)
try:
    MONGREL_KV_POLICY = MongrelKVServerPolicy.from_cli(
        allowed_dir=args.enable_mongrel_kv_dir,
        hmac_key=args.mongrel_kv_hmac_key,
        hmac_key_file=args.mongrel_kv_hmac_key_file,
        supported_arch="qwen4",
        pack_dir=args.pack,
        cap=args.cap,
    )
except ValueError as _mk_exc:
    ap.error(str(_mk_exc))
register_common_routes(
    app, eng, args.model_id, args.cap, lambda: max(LANES, 1), render, tok,
    extra_model_fields={"capabilities": {"native_intelligence": True, "synchronized_start": LANES > 1, "max_group": LANES, "vision": VISION, "parallel_2d": LANES >= 2,
                                           "infill": LANES >= 1, "max_choices": 16,
                                           "structured_outputs": QWEN4 is not None}},
    encode_fn=lambda body: encode(body)[0],
    mongrel_kv_policy=MONGREL_KV_POLICY,
    mongrel_kv_policy_fn=lambda: MONGREL_KV_POLICY,
)
register_2d_routes(
    app, eng, tok, encode, lambda: next(gids), lambda: LANES, args.model_id,
    think_end=THINK_END, no_spec=args.no_spec,
)


def _minds_seeds(body):
    """Expand the base seed once. Explicit lists preserve duplicates and input order."""
    if "seeds" in body:
        seeds = body["seeds"]
        if "seed" in body or not isinstance(seeds, list) or not 1 <= len(seeds) <= 1024:
            raise BadRequest("provide seed or a list of 1..1024 seeds")
        if num(body, "n", int, len(seeds), 1, 1024) != len(seeds):
            raise BadRequest("n must match the number of seeds")
        if any(type(s) is not int or not 0 <= s < 1 << 64 for s in seeds):
            raise BadRequest("seeds must be unsigned 64-bit integers")
        return seeds
    n = num(body, "n", int, 1, 1, 1024)
    base = body.get("seed", uuid.uuid4().int & ((1 << 64) - 1))
    if type(base) is not int or not 0 <= base < 1 << 64:
        raise BadRequest("seed must be an unsigned 64-bit integer")
    return [(base + i) & ((1 << 64) - 1) for i in range(n)]


def _minds_grammar(body, rf):
    choices, spec = body.get("enum_choices"), body.get("decision_spec")
    if sum(x is not None for x in (choices, spec, rf)) > 1:
        raise BadRequest("use only one of enum_choices, decision_spec or response_format")
    eos = tuple(t for t in STOPS if t is not None)
    encoder = QWEN4.tok.plain if QWEN4 is not None else tok
    if rf:
        schema = rf["schema"]
        if not isinstance(rf.get("strict", False), bool):
            raise BadRequest("response_format.json_schema.strict must be a boolean")
        try:
            schema_validator(schema)
        except ValueError as e:
            raise BadRequest(f"invalid response_format schema: {e}") from e
        # A string DFA alone doesn't restrict enum values. Compile finite top-level
        # values as their JSON literals, including quotes and escapes.
        if "enum" in schema or "const" in schema:
            values = [schema["const"]] if "const" in schema else schema["enum"]
            choices = [exact_dumps(v) for v in values]
        else:
            view, masker = (Q4VIEW, Q4MASKER) if QWEN4 is not None else (tok, get_vocab_masker(tok))
            return MindsGrammarDriver(JsonSchemaDFA(schema), tokenizer=view, masker=masker, eos_ids=eos)
    if spec is not None:
        if not isinstance(spec, dict):
            raise BadRequest("decision_spec must be an object with steps and optional choices, prefix and suffix")
        steps = spec.get("steps", spec.get("depth"))
        if type(steps) is not int or not 1 <= steps <= args.cap:
            raise BadRequest(f"decision_spec.steps must be an integer in 1..{args.cap}")
        grammar = compile_decisions(steps, spec.get("choices", ["0", "1"]), tokenizer=encoder,
                                    prefix=spec.get("prefix", ()), suffix=spec.get("suffix", ()),
                                    max_tokens=MAX_MASK_IDS)
    elif choices is not None:
        grammar = compile_enum(choices, tokenizer=encoder, eos_id=eos[0] if eos else None, max_tokens=MAX_MASK_IDS)
    else:
        return None
    vocab = tok.get_vocab_size()
    for state in grammar.states:
        if any(t >= vocab for t in itertools.chain(state.forced_ids, state.edges)):
            raise BadRequest("grammar token ID outside the vocabulary")
    return MindsGrammarDriver(grammar, eos_ids=eos)


def _minds_prompt(body, is_chat):
    if not is_chat:
        prompt = body.get("prompt")
        if "messages" in body:
            raise BadRequest("use the Minds chat endpoint for messages")
        if isinstance(prompt, str):
            return tok.encode(prompt, add_special_tokens=False).ids
        vocab = tok.get_vocab_size()
        if isinstance(prompt, list) and all(type(t) is int and 0 <= t < vocab for t in prompt):
            return prompt
        raise BadRequest("prompt must be text or a list of token IDs")
    messages = body.get("messages")
    if "prompt" in body or not isinstance(messages, list) or not messages:
        raise BadRequest("provide messages as a non-empty list")
    for m in messages:
        parts = m.get("content") if isinstance(m, dict) else None
        if isinstance(parts, list) and any(not isinstance(p, dict) or p.get("type") != "text" for p in parts):
            raise BadRequest("Minds chat supports text only")
    # Apply the grammar from the very first generated token.
    body.setdefault("reasoning_effort", "off")
    if not QWEN4_EFFORT:
        body["chat_template_kwargs"] = {"enable_thinking": False, **safe_template_kwargs(body)}
    ids, thinking, _ = encode_with_vision(body)
    if thinking and (body.get("decision_spec") is not None or body.get("enum_choices") is not None
                     or parse_response_format(body)):
        raise BadRequest("constrained Minds chat requires reasoning_effort off")
    return ids


def _minds_params(body, is_chat):
    if not isinstance(body, dict):
        raise BadRequest("the request body must be a JSON object")
    if has_mongrel_kv_fields(body):
        raise BadRequest("MongrelKV injection is not supported on /v1/minds endpoints")
    if any(body.get(key) for key in ("stream", "start_group", "prediction", "logprobs")):
        raise BadRequest("Minds does not support streaming, start_group, prediction or logprobs")
    seeds = _minds_seeds(body)
    params = dict(max_new=num(body, "max_tokens", int, 64, 1, 0xFFFFFFFF),
                  temp=num(body, "temperature", float, 0.8, 0.0, 100.0),
                  top_p=num(body, "top_p", float, 0.95, 0.0, 1.0),
                  top_k=num(body, "top_k", int, 64, 0, 0xFFFFFFFF),
                  min_p=num(body, "min_p", float, None, 0.0, 1.0),
                  pool_slots=num(body, "pool_slots", int, 0, 0, 0xFFFFFFFF),
                  batch_width=num(body, "batch_width", int, 0, 0, 16),
                  prune_beam=num(body, "prune_beam", int, 0, 0, 0xFFFFFFFF))
    if "prune_mode" in body or "confidence_threshold" in body:
        params.update(prune_mode=minds_prune_mode(body.get("prune_mode", "multiplicity")),
                      confidence_threshold=num(body, "confidence_threshold", float, 0.0, 0.0, 1.0))
    rf = parse_response_format(body)
    raw = body.get("response_format")
    if raw is not None and rf is None and not (isinstance(raw, dict) and raw.get("type") == "text"):
        raise BadRequest("response_format must specify text, json_object or json_schema with a schema")
    ids = _minds_prompt(body, is_chat)
    if not ids or len(ids) + 8 >= args.cap:
        raise BadRequest("prompt must be nonempty and leave room for generation")
    params["grammar_driver"] = _minds_grammar(body, rf)
    return ids, seeds, params, rf


def _minds_output(result, rf):
    # Leaf IDs may be sparse and arrive in any order. Merge identical outputs
    # while retaining the stop/length/cancelled distinction and seed positions.
    choices, by_output, by_leaf = [], {}, {}
    # The incremental DFA handles a subset of JSON Schema. Validate each unique
    # output against the full schema locally, without fetching remote references.
    validator = rf["schema"].validator if rf else None
    for leaf in result["leaves"]:
        ids, reason = leaf["tokens"], leaf["finish_reason"]
        key = (tuple(ids), reason)
        if key not in by_output:
            index = by_output[key] = len(choices)
            # Keep the exact native trajectory in token_ids, including any final stop ID.
            visible = ids[:-1] if reason == "stop" and ids and ids[-1] in STOPS else ids
            text = tok.decode(visible, skip_special_tokens=False)
            choice = dict(index=index, text=text, token_ids=ids, finish_reason=reason, seed_indices=[])
            if "sum_logprob" in leaf:
                choice.update(sum_logprob=leaf["sum_logprob"], mean_logprob=leaf["mean_logprob"])
            if validator is not None:
                choice["schema"] = {"valid": valid_json_text(text, validator)}
            choices.append(choice)
        by_leaf[leaf["leaf_id"]] = by_output[key]
    seed_to_choice = [by_leaf[lid] if lid is not None else None for lid in result["seed_to_leaf"]]
    for i, index in enumerate(seed_to_choice):
        if index is not None:
            choices[index]["seed_indices"].append(i)
    for choice in choices:
        count = len(choice["seed_indices"])
        choice.update(count=count, probability=count / len(seed_to_choice))
    return dict(choices=choices, seed_to_choice=seed_to_choice,
                minds_stats=dict(result["stats"], distinct_leaves=len(choices)))


async def _minds(request, is_chat):
    try:
        body = await json_body(request)
        ids, seeds, params, rf = await asyncio.to_thread(_minds_params, body, is_chat)
    except PayloadTooLarge as e:
        return payload_too_large(str(e))
    except (BadRequest, ValueError, TypeError, RecursionError, jinja2.exceptions.TemplateError) as e:
        return bad_request(str(e))
    try:
        result = await eng.run_minds(ids, seeds, request=request, **params)
    except ClientGone:
        return Response(status_code=499)
    except Unavailable as e:
        return unavailable(str(e))
    except struct.error as e:
        return bad_request(f"request does not fit the engine protocol: {e}")
    return await asyncio.to_thread(_minds_output, result, rf)


@app.post("/v1/minds/completions")
async def minds_completions(request: Request):
    """One prompt, up to 1024 seeds. decision_spec accepts steps, choices, prefix and suffix."""
    return await _minds(request, False)


@app.post("/v1/minds/chat/completions")
async def minds_chat_completions(request: Request):
    """Render one chat prompt and return the unique generated trajectories."""
    return await _minds(request, True)


@app.get("/minds-ui")
async def minds_ui():
    path = os.path.join(_HERE, "minds_ui.html")
    if not os.path.isfile(path):
        return Response(status_code=404)
    return FileResponse(path, media_type="text/html")


async def _smart_serve(request, body, *, as_chat=False):
    try:
        options = minds_solve.solve_options(body)
        if options["strategy"] in ("verify_code", "code_vote", "code_judge"):
            if os.getenv("DANKATTN_MINDS_ALLOW_CODE") != "1":
                raise BadRequest("Python execution is disabled on this server")
            if options["timeout_s"] > 10:
                raise BadRequest("timeout_s cannot exceed 10 seconds")
        ids, seeds, params, _ = await asyncio.to_thread(_minds_params, options, "messages" in options)
        result = await minds_solve.solve(eng, ids, seeds, params, options, tokenizer=tok,
                                         stops=STOPS, request=request, minds_params=_minds_params)
    except (BadRequest, ValueError, TypeError, RecursionError, jinja2.exceptions.TemplateError) as e:
        return bad_request(str(e))
    except ClientGone:
        return Response(status_code=499)
    except (Unavailable, minds_solve.VerifierUnavailable) as e:
        return unavailable(str(e))
    except struct.error as e:
        return bad_request(f"request does not fit the engine protocol: {e}")
    if not as_chat:
        return result
    # Count all sampled trajectories just as chat n counts all generated choices.
    generated = result["minds_stats"].get("independent_evals", 0)
    meta = {k: v for k, v in result.items() if k not in ("answer", "raw_text", "finish_reason")}
    return dict(id="chatcmpl-" + uuid.uuid4().hex[:16], object="chat.completion",
                created=int(time.time()), model=args.model_id,
                choices=[dict(index=0, message=dict(role="assistant", content=result["answer"]),
                              finish_reason=result["finish_reason"])],
                usage=dict(prompt_tokens=len(ids), completion_tokens=generated, total_tokens=len(ids) + generated),
                minds_meta=meta)


@app.post("/v1/minds/solve")
async def minds_solve_request(request: Request):
    try:
        body = await json_body(request)
    except PayloadTooLarge as e:
        return payload_too_large(str(e))
    return await _smart_serve(request, body)


async def _native(request, tool, body, *, chat_body=None, chat_params=None, http_response=None):
    try:
        reject_unsupported_mongrel_kv_fields(body, endpoint="/v1/native")
        job = native.Job(tool, body, engine=eng, encode=_minds_params, decode=_minds_output,
                         cap=args.cap, request=request)
        if job.tests is not None and os.getenv("DANKATTN_MINDS_ALLOW_CODE") != "1":
            raise BadRequest("Python execution is disabled on this server")
        result = await job.run()
    except asyncio.TimeoutError:
        return JSONResponse({"error": {"message": "native time budget exhausted", "code": "native_timeout"},
                             "native_meta": job.meta, "usage": job.usage}, status_code=504)
    except ClientGone:
        return Response(status_code=499)
    except (Unavailable, minds_solve.VerifierUnavailable) as exc:
        return unavailable(str(exc))
    except (BadRequest, ValueError, TypeError, RecursionError, struct.error, jinja2.exceptions.TemplateError) as exc:
        return bad_request(str(exc))
    if chat_params is None:
        return result
    if result["tool"] == "direct":
        response = await _linear_chat(request, chat_body, chat_params)
        if isinstance(response, dict):
            response["native_meta"] = result["metadata"]
        target = response if isinstance(response, Response) else http_response
        if target is not None:
            target.headers["X-DankAttn-Native"] = result["metadata"]["mode"] + ":direct"
            target.headers["X-DankAttn-Router-Ms"] = str(result["metadata"]["elapsed_ms"])
        return response
    return native.chat_result(result, args.model_id, stream=bool(chat_body.get("stream")),
                              usage_mode=chat_params["stream_usage_mode"])


@app.post("/v1/native/{tool}")
async def native_tool(tool: str, request: Request):
    try:
        body = await json_body(request)
    except PayloadTooLarge as exc:
        return payload_too_large(str(exc))
    return await _native(request, tool, body)


@app.post("/v1/chat/completions")
async def chat(request: Request, response: Response = None):
    try:
        body = await json_body(request)
    except PayloadTooLarge as e:
        return payload_too_large(str(e))
    if body is None:
        return bad_request("the request body must be JSON")
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
        return bad_request("messages must be a non-empty list")
    if "minds" in body:
        if has_mongrel_kv_fields(body):
            return bad_request("MongrelKV injection cannot be combined with minds mode")
        options = body.pop("minds")
        if not isinstance(options, dict) or "messages" in options or "prompt" in options:
            return bad_request("minds must be an options object, with messages at the top level")
        body.update(options)
        if body.get("strategy", "weighted_vote") not in ("weighted_vote", "adaptive", "code_vote", "code_judge"):
            return bad_request("Minds chat supports weighted_vote, adaptive, code_vote or code_judge")
        return await _smart_serve(request, body, as_chat=True)
    try:
        p = parse_chat_params(body, default_temp=1.0, default_top_p=0.95, default_top_k=20)
        body = native.remaining_tools(body, p)
        route, job = native.chat_options(body, p)
    except BadRequest as e:
        return bad_request(str(e))
    if job is None:
        result = await _linear_chat(request, body, p)
    else:
        if has_mongrel_kv_fields(body):
            return bad_request("MongrelKV injection cannot be combined with native tool routing")
        result = await _native(request, *job, chat_body=body, chat_params=p, http_response=response)
    # The Responses and Anthropic adapters call this handler directly. They
    # translate dictionaries and pass JSONResponse errors through unchanged.
    target = result if isinstance(result, Response) else response
    if target is not None:
        target.headers.setdefault("X-DankAttn-Native", route)
    return result


async def _linear_chat(request, body, p):
    max_new = p["max_new"]
    temp, top_p = p["temp"], p["top_p"]
    top_k = p["top_k"] if p["top_k"] > 0 else 64
    min_p, seed, tb = p["min_p"], p["seed"], p["thinking_budget"]
    top_lp, penalties = p["top_logprobs"], p["penalties"]
    stop_strs, stream_usage_mode = p["stop_strs"], p["stream_usage_mode"]
    tc_mode, tc_name, rf = p["tool_choice_mode"], p["tool_choice_name"], p["response_format"]
    mk_active = has_mongrel_kv_fields(body)
    if mk_active:
        if p["n"] != 1:
            return bad_request("MongrelKV injection requires n=1")
        try:
            enforce_chat_thinking_disabled(body)
        except MongrelKVRequestError as e:
            return bad_request(str(e))
        # Ensure chat templates never enter <think> implicitly on MongrelKV requests.
        body = dict(body)
        body["reasoning_effort"] = "off"
        body["enable_thinking"] = False
        ctk = dict(body.get("chat_template_kwargs") or {}) if isinstance(body.get("chat_template_kwargs"), dict) else {}
        ctk["enable_thinking"] = False
        ctk["reasoning_effort"] = "off"
        body["chat_template_kwargs"] = ctk
    try:
        eff_tools, use_tools, _, _ = effective_tools(body)
        validators = {}
        if QWEN4 is not None and eff_tools:
            strict_only = os.getenv("DANKATTN_STRICT_TOOL_VALIDATION", "0") != "1"
            validators = await asyncio.to_thread(qwen4_tools.validators_for, eff_tools, strict_only=strict_only)
        ids, thinking, vision_imgs = await asyncio.to_thread(encode_with_vision, body)
    except BadRequest as e:
        return bad_request(str(e))
    except jinja2.exceptions.TemplateError as e:
        return bad_request(f"chat template: {e}")

    prepared_mk = None
    if mk_active:
        if thinking:
            return bad_request("MongrelKV pages require enable_thinking=false")
        if vision_imgs:
            return bad_request("MongrelKV injection cannot be combined with multimodal media inputs")
        try:
            prepared_mk = await asyncio.to_thread(
                prepare_mongrel_kv_request,
                body,
                MONGREL_KV_POLICY,
                model_key=args.model_id,
                messages=body.get("messages"),
                num_prompt_tokens=len(ids),
                is_chat=True,
                page_store=getattr(app.state, "mongrel_kv_page_store", None),
                tenant_header=request.headers.get("X-Tenant-Id"),
            )
        except MongrelKVRequestError as e:
            return bad_request(str(e))
    spec = (not args.no_spec) and (prepared_mk is None)
    budget = 0
    if thinking and prepared_mk is None:
        if tb is not None:
            budget = tb
        elif not QWEN4_EFFORT and body.get("reasoning_effort") in EFFORT_BUDGET:
            budget = EFFORT_BUDGET[body["reasoning_effort"]]
        else:
            budget = args.thinking_budget
    rid, created = "chatcmpl-" + uuid.uuid4().hex[:16], int(time.time())
    loop = asyncio.get_running_loop()
    try:
        grp = group_of(body)
    except (TypeError, ValueError, KeyError, AttributeError):
        return bad_request("start_group must be {id, count, index} with integer count (2 to 16) and index")
    if grp and (p["n"] != 1 or not 0 <= grp[2] < grp[1]):
        return bad_request("start_group requires n=1 and 0 <= index < count")
    n_choices = p["n"]
    extra_stops = []
    for s in stop_strs:
        sids = tok.encode(s, add_special_tokens=False).ids
        if len(sids) == 1:
            extra_stops.append(sids[0])
    dfa = None
    if QWEN4 is not None:
        try:
            if use_tools and qwen4_grammar.wants_tool_grammar(body, eff_tools, tc_mode):
                dfa = qwen4_grammar.tool_grammar(body, eff_tools, tc_mode, tc_name)
            elif rf is not None:
                dfa = JsonSchemaDFA(rf.get("schema"))
        except (BadRequest, ValueError) as e:
            return bad_request(str(e))
        if dfa is not None:
            if tb and budget:
                return bad_request("explicit thinking_budget cannot force tokens inside a grammar")
            budget = 0  # forced closing tokens would bypass the grammar

    if grp and vision_imgs:
        return bad_request("start_group does not support images")
    pred_ids = await asyncio.to_thread(parse_prediction, body, tok)
    pred_ws = is_prediction_workset(body)
    strict = body.get("dankattn_strict", body.get("opus_strict")) is True
    fp, pp, rp, lb = penalties
    can_continue = not (grp or n_choices > 1 or dfa is not None or strict or top_lp is not None
                        or fp or pp or rp != 1.0 or lb or pred_ids or prepared_mk is not None)
    lanes = []
    cdrvs = []
    try:
        for i in range(n_choices):
            q: asyncio.Queue = asyncio.Queue()
            cdrv = ConstrainedDriver(eng, Q4VIEW, {}, tuple(eng.default_stops) + tuple(extra_stops), thinking, qwen4_grammar.THINK_END,
                                     allow_ff=(top_lp is None), masker=Q4MASKER, dfa=dfa) if dfa is not None else None

            def _make_track(q_ref, c_ref):
                deliver = queue_callback(loop, q_ref)

                def track(item):
                    if c_ref is not None:
                        if isinstance(item, tuple) and item and item[0] in ("spec_probe", "spec_accept"):
                            (c_ref.on_spec_probe if item[0] == "spec_probe" else c_ref.on_spec_accept)(item[1])
                            return
                        if isinstance(item, int):
                            c_ref.on_token(item)
                        elif isinstance(item, dict):
                            c_ref.close()
                    deliver(item)
                return track

            cb = eng.metered(_make_track(q, cdrv))
            c_seed = (seed + i) & ((1 << 64) - 1)
            eid = await eng.submit_async(ids, max_new, spec, temp, top_p, top_k, c_seed, cb,
                                         group=grp, think_budget=budget, strict=strict,
                                         min_p=min_p, extra_stops=extra_stops, constrained=cdrv is not None, top_logprobs=top_lp, penalties=penalties,
                                         vision_imgs=vision_imgs, prediction=pred_ids, prediction_workset=pred_ws,
                                         mongrel_kv=(prepared_mk.pos_offset, prepared_mk.wire_bytes) if prepared_mk is not None else None)
            if cdrv is not None:
                cdrvs.append(cdrv)
                cdrv.start(eid)
            if QWEN4 is not None:
                sp = Qwen4Reply(tok, thinking, THINK_END, STOPS, TOOL_MARKERS if use_tools else None)
            else:
                sp = Splitter(tok, thinking, "</think>", ("<|im_end|>", "<|endoftext|>"))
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
    if QWEN4 is not None:
        async def on_end(choice, stats):
            async def submit(prefix, left):
                # The enclosing completion watches the connection while
                # submitting a continuation and owns the ASGI receive call.
                cb = eng.metered(_make_track(choice.queue, None))
                try:
                    return await eng.submit_async(prefix, left, spec, temp, top_p, top_k, seed, cb,
                                                  min_p=min_p, vision_imgs=vision_imgs, extra_stops=extra_stops)
                except Unavailable as exc:
                    raise ModelOutputError("engine_unavailable", str(exc)) from exc

            limit = min(max_new, args.cap - len(ids) - 8)
            return await choice.sp.end(choice, stats, ids, limit, submit if can_continue else None, extra_stops)

        return await run_chat_completion_n(
            request, body, eng, lanes,
            rid=rid, created=created, model_id=args.model_id, max_new=max_new, stop_strs=stop_strs,
            parse_tools_for_sp=lambda sp_i, truncated=False: qwen4_tools.parse_content(
                sp_i.content, eff_tools, enabled=use_tools, truncated=truncated, validators=validators),
            use_tools=use_tools, tool_start=qwen4_tools.CALL_OPEN, tool_strip_re=qwen4_tools.STRIP_RE,
            tool_lookback=0, stream_usage_mode=stream_usage_mode, tools_take_truncated=True,
            on_end=on_end if thinking else None,
        )
    return await run_chat_completion_n(
        request, body, eng, lanes,
        rid=rid, created=created, model_id=args.model_id, max_new=max_new,
        stop_strs=stop_strs, parse_tools_for_sp=lambda sp_i: parse_tools(sp_i.content, use_tools),
        use_tools=use_tools, tool_start="<tool_call>", tool_strip_re=TOOL_RE, tool_lookback=12,
        stream_usage_mode=stream_usage_mode,
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
