"""Tekken v15 prompts and reply controls. Only the formatter can insert special IDs."""
import base64
from collections import OrderedDict
import hashlib
import io
import json
import re
import threading
import uuid
from types import SimpleNamespace

import numpy as np
from PIL import Image

from engine_frontend import (BadRequest, Splitter, ToolCallError, effective_tools,
                             normalize_messages, safe_template_kwargs)
from vision_preproc import MAX_IMAGES, _f32_to_bf16_bytes, extract_image_urls, load_image_bytes

MIN_P = 0.005


class Tekken:
    def __init__(self, path, *, fallback=False, cache_max_entries=4096, cache_max_chars=2_000_000):
        self._cache = OrderedDict()
        self._cache_chars = 0
        self._cache_max_entries = cache_max_entries
        self._cache_max_chars = cache_max_chars
        self._cache_lock = threading.Lock()
        self.native = None
        if not fallback:
            try:
                from mistral_common.tokens.tokenizers.tekken import Tekkenizer
            except ImportError:
                pass
            else:
                self.native = Tekkenizer.from_file(path)
                if self.native.version.value != "v15":
                    raise ValueError("expected Tekken v15")
                self.special = self.native.get_special_token
                self.size = self.native.n_words
                self.offset = self.native.num_special_tokens
                return

        # Tekken ranks are byte strings. token_str is lossy for partial UTF-8.
        import tiktoken
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        cfg = data["config"]
        if cfg["version"] != "v15":
            raise ValueError("expected Tekken v15")
        self.size = cfg["default_vocab_size"]
        self.offset = cfg["default_num_special_tokens"]
        self.controls = {x["rank"]: x["token_str"] for x in data["special_tokens"]}
        self.special = {s: i for i, s in self.controls.items()}.__getitem__
        ranks = {base64.b64decode(x["token_bytes"]): x["rank"]
                 for x in data["vocab"] if x["rank"] < self.size - self.offset}
        self.bpe = tiktoken.Encoding("tekken-v15", pat_str=cfg["pattern"], mergeable_ranks=ranks,
                                     special_tokens={}, explicit_n_vocab=self.size - self.offset)

    def get_vocab_size(self, **kwargs):
        return self.size

    def byte_piece(self, tid):
        if tid >= self.offset:
            return self.native.id_to_byte_piece(tid) if self.native else self.bpe.decode_single_token_bytes(tid - self.offset)

    def get_vocab(self):
        # VocabMasker should only sample ordinary text. Byte keys keep distinct
        # UTF-8 fragments from collapsing to the same replacement character.
        if self.native:
            return {self.native.id_to_byte_piece(i): i for i in range(self.offset, self.size)}
        return {self.bpe.decode_single_token_bytes(i): i + self.offset
                for i in range(self.size - self.offset)}

    def encode(self, text, add_special_tokens=False):
        if not text:
            ids = [self.special("<s>")] if add_special_tokens else []
            return SimpleNamespace(ids=ids)
        key = (bool(add_special_tokens), text)
        with self._cache_lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return SimpleNamespace(ids=list(hit))
        if self.native:
            ids = self.native.encode(text, bos=add_special_tokens, eos=False)
        else:
            ids = [i + self.offset for i in self.bpe.encode_ordinary(text)]
            if add_special_tokens:
                ids.insert(0, self.special("<s>"))
        ids_t = tuple(ids)
        if self._cache_max_entries > 0 and len(text) <= self._cache_max_chars:
            with self._cache_lock:
                if key in self._cache:
                    self._cache.move_to_end(key)
                else:
                    self._cache[key] = ids_t
                    self._cache_chars += len(text)
                    while len(self._cache) > self._cache_max_entries or self._cache_chars > self._cache_max_chars:
                        (_, old_text), _ = self._cache.popitem(last=False)
                        self._cache_chars -= len(old_text)
        return SimpleNamespace(ids=list(ids_t))

    def decode(self, ids, skip_special_tokens=False):
        if self.native:
            return self.native.decode(ids, special_token_policy="ignore" if skip_special_tokens else "keep")
        return b"".join(self.bpe.decode_single_token_bytes(i - self.offset) if i >= self.offset
                        else self.controls[i].encode() for i in ids
                        if i >= self.offset or not skip_special_tokens).decode(errors="replace")


def preprocess_image(url, allow_local_media=""):
    import cv2
    with Image.open(io.BytesIO(load_image_bytes(url, allow_local_media))) as image:
        w, h = image.size
        ratio = max(w, h, 1540) / 1540
        cols, rows = ((max(1, round(n / ratio)) + 27) // 28 for n in (w, h))
        if image.mode != "RGB":
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, "white")
            image.paste(rgba, mask=rgba)
        pixels = cv2.resize(np.asarray(image, dtype=np.float32), (cols * 28, rows * 28),
                            interpolation=cv2.INTER_AREA)
    pixels /= 255
    pixels -= np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
    pixels /= np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
    patches = pixels.reshape(rows * 2, 14, cols * 2, 14, 3).transpose(0, 2, 4, 1, 3)
    # OPUS VisImg reserves 768 values per patch. The engine reads the
    # contiguous 588-value CHW patches first, followed by whole-frame padding.
    buf = _f32_to_bf16_bytes(patches).ljust(rows * cols * 4 * 768 * 2, b"\0")
    ids = ([10] * cols + [12]) * rows
    ids[-1] = 13
    return ids, dict(T=1, h=rows * 2, w=cols * 2, pixels_bf16=buf,
                     hash_u64=int.from_bytes(hashlib.sha256(buf).digest()[:8], "little"))


def encode_chat(tok, body, *, vision=True, allow_local_media=""):
    effort = safe_template_kwargs(body).get("reasoning_effort", body.get("reasoning_effort", "high"))
    if effort not in ("low", "high", "max"):
        raise BadRequest("reasoning_effort must be low, high or max")
    ids, images = [tok.special("<s>")], []

    def control(name):
        ids.append(tok.special(name))

    def text(value):
        if not isinstance(value, str):
            raise BadRequest("expected text")
        ids.extend(tok.encode(value).ids)

    def block(name, value):
        control(f"[{name}]")
        parts = value if isinstance(value, list) else [dict(type="text", text=value)]
        for part in parts:
            if part.get("type") == "text":
                text(part["text"])
                continue
            urls = extract_image_urls([{"content": [part]}])
            if not vision or not urls or len(images) >= min(MAX_IMAGES, 256):
                raise BadRequest("unsupported media, missing vision overlay or too many images")
            try:
                tokens, image = preprocess_image(urls[0], allow_local_media)
            except Exception as e:
                raise BadRequest(f"image preprocessing failed: {e}") from e
            images.append(dict(image, tok_off=len(ids)))
            ids.extend(tokens)
        control(f"[/{name}]")

    try:
        messages = normalize_messages(body, keep_vision=True, object_arguments=True)
        tools = effective_tools(body)[0]
        # Tekken combines adjacent text turns from the same user into one INST.
        turns = []
        for msg in messages:
            if (turns and msg["role"] == turns[-1]["role"] == "user"
                    and isinstance(msg.get("content"), str) and isinstance(turns[-1].get("content"), str)):
                turns[-1]["content"] += "\n\n" + msg["content"]
            else:
                turns.append(msg)
        first = True
        for msg in turns:
            role, content = msg["role"], msg.get("content")
            if role in ("system", "developer"):
                block("SYSTEM_PROMPT", content)
            elif role == "user":
                if first:
                    if tools:
                        specs = []
                        for tool in tools:
                            f = tool["function"]
                            spec = dict(name=f["name"], description=f.get("description", ""),
                                        parameters=f.get("parameters", {}))
                            specs.append(dict(type="function", function=spec))
                        block("AVAILABLE_TOOLS", json.dumps(specs, ensure_ascii=False))
                    block("MODEL_SETTINGS", json.dumps({"reasoning_effort": effort}))
                    first = False
                block("INST", content)
            elif role == "assistant":
                if msg.get("reasoning_content"):
                    block("THINK", msg["reasoning_content"])
                text(content or "")
                for call in msg.get("tool_calls") or []:
                    f = call["function"]
                    control("[TOOL_CALLS]")
                    text(f["name"])
                    control("[ARGS]")
                    text(json.dumps(f.get("arguments", {}), ensure_ascii=False))
                control("</s>")
            elif role == "tool":
                block("TOOL_RESULTS", content)
            else:
                raise BadRequest("unsupported message role")
        if first:
            raise BadRequest("a user message is required")
    except (KeyError, TypeError, AttributeError, ValueError) as e:
        raise BadRequest(f"invalid messages or tools: {e}") from e
    return ids, images


def _marker():
    # The shared stop matcher sees these strings. Hex UUIDs collide with
    # ordinary stops like "a" or "0" and can leak a partial UUID to SSE.
    return "".join(chr(0xe000 + b) for b in uuid.uuid4().bytes)


class Reply(Splitter):
    # Private delimiters prevent quoted [TOOL_CALLS] text from invoking a tool.
    START = _marker()
    ARGS = _marker()

    def __init__(self, tok, tools=False):
        self.open_id = tok.special("[THINK]")
        self.eos = tok.special("</s>")
        self.tool_ids = {tok.special("[TOOL_CALLS]"): self.START, tok.special("[ARGS]"): self.ARGS}
        markers = self.tool_ids if tools else {}
        super().__init__(tok, False, "[/THINK]", think_close_id=tok.special("[/THINK]"), markers=markers)

    def push(self, token):
        self.channel = None
        if token == self.eos:
            return "", ""
        if token == self.think_close_id and not self.think:
            return "", ""
        if token in self.tool_ids and not self.think and not self.markers:
            raise ToolCallError("malformed_tool_call", "unexpected tool control without tools")
        if token == self.open_id:
            pending = self._flush_at(token)
            if self.think:
                self.reasoning += pending
                self.n_reasoning += 1
                return pending, ""
            self.content += pending
            self.think = True
            self.n_reasoning += 1
            return "", pending
        if not self.think and self.markers.get(token) == self.ARGS and self.START not in self.content:
            raise ToolCallError("malformed_tool_call", "unexpected [ARGS] before [TOOL_CALLS]")
        return super().push(token)

    def parse(self, truncated=False):
        content, *blocks = self.content.split(self.START)
        calls = []
        for block in blocks:
            name, _, raw = block.partition(self.ARGS)
            try:
                _validate_call(name, raw)
            except ToolCallError:
                if truncated:
                    return content, []
                raise
            calls.append(dict(id=uuid.uuid4().hex[:9], type="function",
                              function=dict(name=name.strip(), arguments=raw.strip())))
        return content, calls


def _validate_call(name, raw):
    try:
        args = json.loads(raw)
        if not name.strip() or not isinstance(args, dict) or Reply.ARGS in raw:
            raise ValueError
        # Reject nonfinite numbers and unpaired Unicode surrogates.
        json.dumps(args, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except (ValueError, RecursionError):
        raise ToolCallError("malformed_tool_call", "expected name[ARGS] followed by a JSON object")


class TekkenStreamToolParser:
    """Stream Reply's private controls. Only a new call or EOS ends the JSON."""

    BLOCK_OPEN = Reply.START
    match_stops = True
    _controls = re.compile(f"({Reply.START}|{Reply.ARGS})")
    _prefixes = {m[:i] for m in (Reply.START, Reply.ARGS) for i in range(1, len(m))}

    def __init__(self):
        self.closed_calls = 0
        self.pending = ""
        self.name = None
        self.args = None
        self.space = ""
        self.started = False
        self.error = None

    def _close(self):
        _validate_call(self.name, "".join(self.args or []))
        self.closed_calls += 1

    def _arguments(self, text, out):
        # Match raw.strip() without changing whitespace inside strings.
        self.args.append(text)
        text = self.space + text
        if not self.started:
            text = text.lstrip()
        chunk = text.rstrip()
        self.space = text[len(chunk):]
        if chunk:
            self.started = True
            out.append(dict(index=self.closed_calls, function=dict(arguments=chunk)))

    def feed(self, text):
        out = []
        if self.error:
            return out
        parts = self._controls.split(self.pending + text)
        text = parts[-1]
        self.pending = ""
        # Splitter normally sends whole controls. Hold only possible split suffixes.
        for n in range(min(len(text), len(Reply.START) - 1), 0, -1):
            if text[-n:] in self._prefixes:
                parts[-1], self.pending = text[:-n], text[-n:]
                break
        try:
            for part in parts:
                if not part:
                    continue
                if part == Reply.START:
                    if self.name is not None:
                        self._close()
                    self.name, self.args, self.space = "", None, ""
                elif part == Reply.ARGS:
                    if not self.name or not self.name.strip() or self.args is not None:
                        raise ToolCallError("malformed_tool_call", "unexpected [ARGS]")
                    self.started = False
                    self.args = []
                    out.append(dict(index=self.closed_calls, id=uuid.uuid4().hex[:9], type="function",
                                    function=dict(name=self.name.strip(), arguments="")))
                elif self.args is not None:
                    self._arguments(part, out)
                elif self.name is not None:
                    self.name += part
        except ToolCallError as exc:
            # Only Choice.finish knows if the engine stopped at the length limit.
            self.error = exc
        return out

    def finish(self):
        if self.error:
            raise self.error
        if self.pending:
            raise ToolCallError("malformed_tool_call", "incomplete tool control")
        if self.name is not None:
            self._close()
        return []
