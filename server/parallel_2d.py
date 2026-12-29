"""2D Multi-Region Parallel Generation & Multi-Hole Infill for DankAttn (Qwen4 Split-KV/GDN Lanes).

Exposes two non-1D endpoints on top of Qwen4's synchronized `start_group` lane forking
(shared prefix prefilled once on Lane 0, KV + GDN state forked to Lanes 1..K-1, all K
regions decoded simultaneously in lockstep via `forward_lanes`):

  POST /v1/infill
      In-place multi-hole code surgery. Pass `code` containing `[[EDIT:id]]` or `[[MASK:id]]`
      markers plus optional per-hole `instructions`. All holes fill simultaneously and stream
      over a 2D multi-cursor SSE protocol (`init`, `region_delta`, `region_done`, `done`),
      then stitch cleanly back into the file.

  POST /v1/parallel
      Parallel multi-region / multi-file generation. Either pass explicit `regions`
      (`[{"id": "parser.py", "spec": "..."}, ...]`) or omit `regions` for Auto-Skeleton mode
      (fast 1-lane JSON contract -> K parallel forked writers).
"""
import asyncio, json, re, textwrap, time, uuid
from contextlib import aclosing
from fastapi import Request
from fastapi.responses import JSONResponse, Response

from engine_frontend import (
    BadRequest, Splitter, Unavailable, bad_request, json_body, num, payload_too_large, unavailable,
    ClientGone, OwnedEventStream, PayloadTooLarge, while_connected,
)

_HOLE_RE = re.compile(r"\[\[(?:EDIT|MASK):([A-Za-z0-9_.\-]+)\]\]")
_FENCE_OPEN_RE = re.compile(r"^\s*```[A-Za-z0-9_+-]*\n")
_FENCE_CLOSE_RE = re.compile(r"\n```\s*$")


def _strip_fences(text: str) -> str:
    s = _FENCE_OPEN_RE.sub("", text)
    s = _FENCE_CLOSE_RE.sub("", s)
    return s


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _extract_holes(code: str, holes_in):
    """Return ordered list of {'id': str, 'instruction': str, 'marker': str}."""
    found_markers = {}
    ordered_ids = []
    for m in _HOLE_RE.finditer(code):
        hid = m.group(1)
        if hid not in found_markers:
            found_markers[hid] = m.group(0)
            ordered_ids.append(hid)

    if holes_in is None:
        if not ordered_ids:
            raise BadRequest("code must contain [[EDIT:id]] or [[MASK:id]] markers (or provide `holes`)")
        return [{"id": hid, "instruction": "Implement this region cleanly to fit the surrounding code.", "marker": found_markers[hid]}
                for hid in ordered_ids]

    if not isinstance(holes_in, list) or not holes_in:
        raise BadRequest("holes must be a non-empty list")

    out = []
    for i, h in enumerate(holes_in):
        if isinstance(h, str):
            hid, instr = h, "Implement this region cleanly to fit the surrounding code."
        elif isinstance(h, dict):
            hid = str(h.get("id") or f"hole_{i + 1}")
            instr = str(h.get("instruction") or h.get("spec") or "Implement this region cleanly.")
        else:
            raise BadRequest("each hole must be an object {id, instruction} or string")
        if hid not in found_markers:
            raise BadRequest(f"no marker for hole {hid!r}")
        if any(h["id"] == hid for h in out):
            raise BadRequest(f"duplicate hole {hid!r}")
        marker = found_markers[hid]
        out.append({"id": hid, "instruction": instr, "marker": marker})
    return out


def _normalize_block_indent(rep: str, target_indent: str) -> str:
    """Normalize a generated infill block to `target_indent`, fixing dropped leading spaces on line 1."""
    lines = rep.strip("\n").splitlines()
    if not lines:
        return ""
    # Classic LLM quirk: line 1 starts at col 0 while lines 2+ are indented (e.g. by 4 spaces).
    if len(lines) >= 2 and lines[0] and not lines[0][0].isspace():
        other_indents = [len(ln) - len(ln.lstrip(" \t")) for ln in lines[1:] if ln.strip()]
        if other_indents:
            min_other = min(other_indents)
            if min_other > 0 and not lines[0].rstrip().endswith((":", "{", "(", "[")):
                lines[0] = (" " * min_other) + lines[0]
    dedented = textwrap.dedent("\n".join(lines))
    if not target_indent:
        return dedented
    return "\n".join((target_indent + ln) if ln.strip() else "" for ln in dedented.splitlines())


def _stitch_code(code: str, holes: list[dict], filled: dict[str, str]) -> str:
    """Apply one edit per original occurrence. Generated text is never scanned for holes."""
    selected = {h["id"] for h in holes}
    blocks, cursor = [], 0
    for m in _HOLE_RE.finditer(code):
        hid = m.group(1)
        if hid not in selected:
            continue
        raw = _strip_fences(filled[hid])
        start, end = m.span()
        line = code.rfind("\n", 0, start) + 1
        eol = code.find("\n", end)
        if eol < 0:
            eol = len(code)
        indent = code[line:start]
        if not indent.strip(" \t") and not code[end:eol].strip(" \t\r"):
            start, end = line, eol
            if end > start and code[end-1] == "\r":
                end -= 1
            if not indent and line:
                prev = code[code.rfind("\n", 0, line-1)+1:line-1]
                if prev.rstrip().endswith(":"):
                    indent = prev[:len(prev)-len(prev.lstrip(" \t"))] + "    "
            rep = _normalize_block_indent(raw, indent)
            if code[end:end+2] == "\r\n":
                rep = rep.replace("\n", "\r\n")
        else:
            rep = raw.rstrip("\r\n")
        blocks.extend((code[cursor:start], rep))
        cursor = end
    blocks.append(code[cursor:])
    return "".join(blocks)


async def _serialize(events):
    async with aclosing(events):
        async for name, data in events:
            yield _sse(name, data)


def register_2d_routes(app, eng, tok, encode_fn, next_gid_fn, max_lanes_fn, model_id,
                       think_end=None, no_spec=False, think_close="</think>",
                       stop_markers=("<|im_end|>", "<|endoftext|>"), use_group=True):
    """Attach /v1/infill and /v1/parallel routes to the FastAPI app."""

    async def _group_events(region_meta: list[dict], prompts_ids: list[list[int]],
                            thinkings: list[bool], max_new: int, temp: float, top_p: float,
                            top_k: int, seed: int, init_payload: dict, stitch_fn=None):
        K = len(region_meta)
        loop = asyncio.get_running_loop()
        merged_q: asyncio.Queue = asyncio.Queue()
        splitters = [
            Splitter(tok, thinkings[i], think_close, stop_markers, think_close_id=think_end)
            for i in range(K)
        ]
        gid = next_gid_fn()
        t0 = time.monotonic()

        def make_cb(idx: int):
            def on_item(item):
                loop.call_soon_threadsafe(merged_q.put_nowait, (idx, item))
            return eng.metered(on_item)

        def _submit_all():
            ids = []
            try:
                for idx in range(K):
                    grp = (gid, K, idx) if (use_group and K > 1) else None
                    ids.append(eng.submit(
                        prompts_ids[idx], max_new, not no_spec, temp, top_p, top_k,
                        (seed + idx) & ((1 << 64) - 1), make_cb(idx), group=grp,
                    ))
                return ids
            except Exception:
                for eid in ids:
                    eng.cancel(eid)
                raise

        # Cancelling to_thread does not stop a submission already writing a packet.
        # Ensure the eventual owner always cancels every abandoned request.
        task = asyncio.create_task(asyncio.to_thread(_submit_all))
        try:
            eids = await asyncio.shield(task)
        except asyncio.CancelledError:
            def abandon(t):
                if not t.cancelled() and t.exception() is None:
                    for eid in t.result():
                        eng.cancel(eid)
            task.add_done_callback(abandon)
            raise

        async def event_gen():
            done_set = set()
            tok_counts = [0] * K
            texts = [""] * K
            try:
                yield "init", init_payload
                while len(done_set) < K:
                    idx, item = await merged_q.get()
                    if isinstance(item, int):
                        tok_counts[idx] += 1
                        _, d_content = splitters[idx].push(item)
                        if d_content:
                            texts[idx] += d_content
                            yield ("region_delta", {
                                "id": region_meta[idx]["id"],
                                "index": idx,
                                "delta": d_content,
                            })
                    elif isinstance(item, dict):
                        done_set.add(idx)
                        if "error" in item or item.get("length"):
                            yield "error", {"id": region_meta[idx]["id"], "index": idx,
                                            "error": item.get("error", "region reached its token limit")}
                            return
                        tok_counts[idx] = item.get("generated", tok_counts[idx])
                        yield ("region_done", {
                            "id": region_meta[idx]["id"],
                            "index": idx,
                            "tokens": tok_counts[idx],
                            "text": _strip_fences(texts[idx]),
                        })
                wall_s = max(1e-6, time.monotonic() - t0)
                total_toks = sum(tok_counts)
                filled = {region_meta[i]["id"]: _strip_fences(texts[i]) for i in range(K)}
                done_obj = {
                    "regions": filled,
                    "stats": {
                        "lanes": K,
                        "total_tokens": total_toks,
                        "per_lane_tokens": tok_counts,
                        "wall_s": round(wall_s, 3),
                        "aggregate_tok_s": round(total_toks / wall_s, 1),
                    },
                }
                if stitch_fn is not None:
                    done_obj["code"] = stitch_fn(filled)
                yield "done", done_obj
            finally:
                for i, eid in enumerate(eids):
                    if i not in done_set:
                        eng.cancel(eid)

        return event_gen()

    async def _collect_group(request: Request, region_meta: list[dict], prompts_ids: list[list[int]],
                             thinkings: list[bool], max_new: int, temp: float, top_p: float,
                             top_k: int, seed: int, stitch_fn=None):
        async def collect():
            gen = await _group_events(
                region_meta, prompts_ids, thinkings, max_new, temp, top_p, top_k, seed, {}, stitch_fn,
            )
            async with aclosing(gen):
                async for name, payload in gen:
                    if name == "error":
                        raise Unavailable(payload["error"])
                    if name == "done":
                        return payload
            raise Unavailable("region generation interrupted")

        return await while_connected(request.receive, collect())

    @app.post("/v1/infill")
    async def v1_infill(request: Request):
        try:
            body = await json_body(request)
            if not isinstance(body, dict):
                raise BadRequest("the request body must be a JSON object")
        except PayloadTooLarge as e:
            return payload_too_large(str(e))
        except BadRequest as e:
            return bad_request(str(e))
        from mongrel_kv_bridge import MongrelKVRequestError, reject_unsupported_mongrel_kv_fields
        try:
            reject_unsupported_mongrel_kv_fields(body, endpoint="/v1/infill")
        except MongrelKVRequestError as e:
            return bad_request(str(e))

        code = body.get("code")
        if not isinstance(code, str) or not code.strip():
            return bad_request("`code` must be a non-empty string containing [[EDIT:id]] or [[MASK:id]] markers")
        try:
            holes = _extract_holes(code, body.get("holes"))
            max_lanes = int(max_lanes_fn())
            if len(holes) > max_lanes:
                return bad_request(f"requested {len(holes)} parallel holes, but server has DANKATTN_LANES={max_lanes}")
            max_new = num(body, "max_tokens", int, 512, 1, 16384)
            temp = num(body, "temperature", float, 0.0, 0.0, 2.0)
            top_p = num(body, "top_p", float, 1.0, 0.0, 1.0)
            top_k = num(body, "top_k", int, 0, 0, 64)
            seed = num(body, "seed", int, 42, 0, (1 << 63) - 1)
        except BadRequest as e:
            return bad_request(str(e))

        global_instr = str(body.get("instructions") or "").strip()
        effort = str(body.get("reasoning_effort") or "off")
        stream = bool(body.get("stream", False))

        # Shared prefix across ALL K lanes (prefilled once on Lane 0, forked via KV+GDN blit!)
        hole_index = "\n".join(f"- {h['marker']}: {h['instruction']}" for h in holes)
        shared_prefix = (
            "You are a precision in-place code editor. Below is a source file with marked edit holes.\n"
            + (f"Global instructions: {global_instr}\n" if global_instr else "")
            + f"Edit holes:\n{hole_index}\n\n"
            + f"Source file:\n```\n{code}\n```\n\n"
        )

        prompts_ids, thinkings = [], []
        for h in holes:
            user_msg = (
                shared_prefix
                + f"Task: Output ONLY the exact replacement code for {h['marker']} ({h['instruction']}). "
                + "Preserve surrounding indentation. Do not include markdown fences, markers, or any other part of the file."
            )
            sub_body = {
                "messages": [{"role": "user", "content": user_msg}],
                "reasoning_effort": effort,
            }
            enc = encode_fn(sub_body)
            ids, thinking = enc[0], enc[1]
            prompts_ids.append(ids)
            thinkings.append(thinking)

        init_payload = {
            "id": "infill-" + uuid.uuid4().hex[:12],
            "model": model_id,
            "code": code,
            "holes": [{"id": h["id"], "marker": h["marker"], "instruction": h["instruction"], "index": i}
                      for i, h in enumerate(holes)],
        }
        stitch_fn = lambda filled: _stitch_code(code, holes, filled)

        try:
            if stream:
                gen = await _group_events(
                    holes, prompts_ids, thinkings, max_new, temp, top_p, top_k, seed, init_payload, stitch_fn,
                )
                return await OwnedEventStream.with_initial_event(_serialize(gen))
            res = await _collect_group(
                request, holes, prompts_ids, thinkings, max_new, temp, top_p, top_k, seed, stitch_fn,
            )
            return JSONResponse({"id": init_payload["id"], "model": model_id, **res})
        except ClientGone:
            return Response(status_code=499)
        except Unavailable as e:
            return unavailable(str(e))

    @app.post("/v1/parallel")
    async def v1_parallel(request: Request):
        try:
            body = await json_body(request)
            if not isinstance(body, dict):
                raise BadRequest("the request body must be a JSON object")
        except PayloadTooLarge as e:
            return payload_too_large(str(e))
        except BadRequest as e:
            return bad_request(str(e))
        from mongrel_kv_bridge import MongrelKVRequestError, reject_unsupported_mongrel_kv_fields
        try:
            reject_unsupported_mongrel_kv_fields(body, endpoint="/v1/parallel")
        except MongrelKVRequestError as e:
            return bad_request(str(e))

        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            return bad_request("`prompt` must be a non-empty string")
        try:
            max_lanes = int(max_lanes_fn())
            if max_lanes < 2:
                raise BadRequest("parallel generation requires at least two lanes")
            max_new = num(body, "max_tokens", int, 768, 1, 16384)
            temp = num(body, "temperature", float, 0.2, 0.0, 2.0)
            top_p = num(body, "top_p", float, 0.95, 0.0, 1.0)
            top_k = num(body, "top_k", int, 0, 0, 64)
            seed = num(body, "seed", int, 42, 0, (1 << 63) - 1)
            n_lanes = num(body, "lanes", int, min(4, max_lanes), 2, max_lanes)
        except BadRequest as e:
            return bad_request(str(e))

        effort = str(body.get("reasoning_effort") or "off")
        stream = bool(body.get("stream", False))
        regions_in = body.get("regions")

        regions = []
        if regions_in is not None:
            if not isinstance(regions_in, list) or not (1 <= len(regions_in) <= max_lanes):
                return bad_request(f"regions must be a list of 1..{max_lanes} objects")
            for i, r in enumerate(regions_in):
                if not isinstance(r, dict) or not r.get("id"):
                    return bad_request("each region must have an `id` and `spec`")
                regions.append({"id": str(r["id"]), "spec": str(r.get("spec") or r["id"])})
        else:
            # Phase 1: fast 1-lane skeleton plan -> JSON list of independent regions + shared contract
            skel_prompt = (
                f"Decompose this task into exactly {n_lanes} independent modules/sections that can be written in parallel "
                f"against one shared interface contract. Return ONLY valid JSON with the shape:\n"
                f'{{"contract": "<shared types/signatures>", "regions": [{{"id": "<name>", "spec": "<what to write>"}}]}}\n\n'
                f"Task: {prompt}"
            )
            s_enc = encode_fn({"messages": [{"role": "user", "content": skel_prompt}], "reasoning_effort": "off"})
            s_ids, s_th = s_enc[0], s_enc[1]
            try:
                skel_res = await _collect_group(
                    request, [{"id": "skeleton"}], [s_ids], [s_th], 512, 0.0, 1.0, 0, seed,
                )
            except ClientGone:
                return Response(status_code=499)
            except Unavailable as e:
                return unavailable(str(e))
            raw = _strip_fences(skel_res["regions"].get("skeleton", "")).strip()
            try:
                obj = json.loads(raw[raw.find("{"):raw.rfind("}") + 1])
                contract = str(obj.get("contract") or "")
                for r in (obj.get("regions") or [])[:max_lanes]:
                    if isinstance(r, dict) and r.get("id"):
                        regions.append({"id": str(r["id"]), "spec": str(r.get("spec") or r["id"])})
                if contract:
                    prompt = f"{prompt}\n\nShared interface contract:\n{contract}"
            except Exception:
                return bad_request(f"auto-skeleton failed to produce valid JSON: {raw[:200]}")
            if not regions:
                return bad_request("auto-skeleton produced 0 regions")

        if len({r["id"] for r in regions}) != len(regions):
            return bad_request("region IDs must be unique")
        region_list = "\n".join(f"- {r['id']}: {r['spec']}" for r in regions)
        shared_prefix = (
            f"Project task:\n{prompt}\n\n"
            f"All parallel regions (shared context across parallel writers):\n{region_list}\n\n"
        )

        prompts_ids, thinkings = [], []
        for r in regions:
            user_msg = (
                shared_prefix
                + f"Write ONLY region `{r['id']}` ({r['spec']}). Output complete, clean code/content directly with no other regions."
            )
            enc = encode_fn({"messages": [{"role": "user", "content": user_msg}], "reasoning_effort": effort})
            ids, thinking = enc[0], enc[1]
            prompts_ids.append(ids)
            thinkings.append(thinking)

        init_payload = {
            "id": "par2d-" + uuid.uuid4().hex[:12],
            "model": model_id,
            "regions": [{"id": r["id"], "spec": r["spec"], "index": i} for i, r in enumerate(regions)],
        }
        try:
            if stream:
                gen = await _group_events(
                    regions, prompts_ids, thinkings, max_new, temp, top_p, top_k, seed, init_payload,
                )
                return await OwnedEventStream.with_initial_event(_serialize(gen))
            res = await _collect_group(
                request, regions, prompts_ids, thinkings, max_new, temp, top_p, top_k, seed,
            )
            return JSONResponse({"id": init_payload["id"], "model": model_id, **res})
        except ClientGone:
            return Response(status_code=499)
        except Unavailable as e:
            return unavailable(str(e))
