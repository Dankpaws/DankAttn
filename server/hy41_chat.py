"""HY4.1-only chat continuity. No native state or hidden reasoning is synthesized."""
import re
import sys
import threading
from array import array
from collections import OrderedDict
from concurrent.futures import Future

from engine_frontend import BadRequest, normalize_messages


def messages(body):
    # Keep structured tool-search results for Tencent's render_tool_response macro.
    # normalize_messages may prepend a system hint, so align turns from the end.
    out = normalize_messages(body, keep_vision=True, object_arguments=True)
    for original, msg in zip(reversed(body["messages"]), reversed(out)):
        if msg.get("role") == "tool" and isinstance(original.get("content"), list):
            msg["content"] = original["content"]
        for call in msg.get("tool_calls") or []:
            fn = call.get("function", call)
            if not isinstance(fn.get("name"), str) or not fn["name"]:
                raise BadRequest("a prior tool call must specify a function name")
            fn.setdefault("arguments", {})
    return out


def image_turns(messages):
    """Match the chat template's tool-call order when binding pixels to image pads."""
    result = []
    i = 0
    while i < len(messages):
        msg = messages[i]
        i += 1
        result.append(msg)
        if msg.get("role") != "assistant" or not msg.get("tool_calls"):
            continue
        j = i
        while j < len(messages) and messages[j].get("role") == "tool":
            j += 1
        replies = messages[i:j]
        ids = [c.get("id") or c.get("tool_call_id") for c in msg["tool_calls"]]
        if len(replies) == len(ids) and all(ids):
            ordered = []
            for key in ids:
                matches = [r for r in replies if r.get("tool_call_id", r.get("id")) == key]
                if len(matches) != 1:
                    break
                ordered.append(matches[0])
            else:
                replies = ordered
        result.extend(replies)
        i = j
    return result


def string_fields(tools):
    # Tencent serializes string arguments verbatim. Numeric-looking strings,
    # JSON documents, true, false and null must round-trip as strings.
    out = set()
    for tool in tools or ():
        fn = tool.get("function", tool)
        params = fn.get("parameters")
        props = params.get("properties") if isinstance(params, dict) else None
        if isinstance(props, dict) and isinstance(fn.get("name"), str):
            for key, schema in props.items():
                if isinstance(schema, dict) and schema.get("type") == "string":
                    out.add((fn["name"], key))
    return frozenset(out)


class LineTokenCache:
    """Share the BPE work for long, almost-identical agent prompts.

    Only the pinned RC1 tokenizer qualifies. It has no normalization,
    prefix space, dropout, or added token spanning LF. Its regexes cannot
    merge a newline with following non-space ASCII. Keep all whitespace
    runs together and use this boundary even on a cache miss. The LRU
    keeps exact text keys and token IDs in memory up to its byte budget.
    Native KV reuse is evaluated independently.
    """
    SHA256 = "2e3f3d22065c2be5765ce99ab2410411ae338b32ce809ea20dcdb61d00198e83"
    BREAK = re.compile(r"\n(?=[!-~])")

    @classmethod
    def for_pack(cls, tok, path):
        import hashlib
        with open(path, "rb") as src:
            if hashlib.sha256(src.read()).hexdigest() != cls.SHA256:
                return None
        return cls(tok)

    def __init__(self, tok, chunk=4096, capacity=16 << 20):
        self.tok, self.chunk, self.capacity = tok, chunk, capacity
        self.lock = threading.Lock()
        self.cache = OrderedDict()
        self.active = {}
        self.bytes = 0

    def _tokens(self, text):
        with self.lock:
            if text in self.cache:
                self.cache.move_to_end(text)
                return self.cache[text][0]
            job = self.active.get(text)
            owner = job is None
            if owner:
                job = self.active[text] = Future()
        if not owner:
            return job.result()
        try:
            ids = array("I", self.tok.encode(text, add_special_tokens=False).ids)
            size = sys.getsizeof(text) + sys.getsizeof(ids) + 128
            if size <= self.capacity:
                with self.lock:
                    while self.bytes + size > self.capacity:
                        self.bytes -= self.cache.popitem(last=False)[1][1]
                    self.cache[text] = (ids, size)
                    self.bytes += size
            job.set_result(ids)
            return ids
        except BaseException as err:
            job.set_exception(err)
            raise
        finally:
            with self.lock:
                self.active.pop(text, None)

    def encode(self, text, *, packed=False):
        if len(text) < self.chunk:
            return self.tok.encode(text, add_special_tokens=False).ids
        ids, start = (array("I") if packed else []), 0
        while start < len(text):
            cut = self.BREAK.search(text, start + self.chunk - 1)
            stop = cut.end() if cut else len(text)
            block = text[start:stop]
            if len(block) >= self.chunk:
                ids.extend(self._tokens(block))
            else:
                ids.extend(self.tok.encode(block, add_special_tokens=False).ids)
            start = stop
        return ids


class PromptCache:
    """Reuse exact prompt IDs, then an exact emitted assistant turn if present.

    Extension only crosses atomic template delimiters. Never splice in a
    partially matching assistant, a missing reasoning trace, or image tokens.
    The native prefix match determines KV credit independently.
    """

    END = "<｜hy_end:opensource｜>"
    BOUNDARIES = ("<think:opensource>", "</think:opensource>", END)

    def __init__(self, tok, max_tokens=1 << 20, max_entries=16, lines=None, packed=False):
        self.packed = packed
        self.lines = lines
        self.tok = tok
        self.max_tokens = max_tokens
        self.max_entries = max_entries
        self.lock = threading.Lock()
        self.held = []
        self.boundaries = tuple(s for s in self.BOUNDARIES
                                if self.encode(s) == [self.tok.token_to_id(s)])

    def encode(self, text):
        if self.lines is not None:
            return self.lines.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def remember(self, prompt, ids, generated):
        # Native completion emits its stop ID. The next prompt renders the
        # same delimiter after the assistant text. Encode that delimiter once.
        if generated and generated[-1] == self.tok.token_to_id(self.END):
            generated = generated[:-1]
        n = len(ids) + len(generated)
        if n > self.max_tokens or len(prompt) > 8 * self.max_tokens:
            return
        tail = self.tok.decode(generated, skip_special_tokens=False) if generated else ""
        if not tail or "\ufffd" in tail or self.END in tail:
            tail, generated = "", ()
        elif self.encode(tail) != list(generated):
            # Decoding can merge adjacent token pieces. Retain only the
            # canonical prompt when a fresh encoding would split the reply differently.
            tail, generated = "", ()
        item = (prompt, array("I", ids), tail, array("I", generated))
        with self.lock:
            keep = [item]
            tokens = n
            chars = len(prompt) + len(tail)
            for entry in self.held:
                if len(keep) >= self.max_entries:
                    break
                text, previous, reply, emitted = entry
                if text == prompt and reply == tail:
                    continue
                if tokens + len(previous) + len(emitted) > self.max_tokens:
                    continue
                if chars + len(text) + len(reply) > 8 * self.max_tokens:
                    continue
                keep.append(entry)
                tokens += len(previous) + len(emitted)
                chars += len(text) + len(reply)
            self.held = keep

    def splice(self, prompt):
        with self.lock:
            candidates = self.held
        best = None
        matched = 0
        for text, ids, tail, generated in candidates:
            if not prompt.startswith(text):
                continue
            if text == prompt:
                return (ids[:] if self.packed else ids.tolist()), len(ids), 0
            # A raw last assistant may end inside a BPE token.
            if not text.endswith(self.boundaries):
                continue
            end = len(text)
            full = (tail and prompt.startswith(tail, end)
                    and prompt.startswith(self.END, end + len(tail)))
            if full:
                end += len(tail)
            if end > matched:
                matched = end
                best = ids, generated if full else ()
        if best is None:
            if self.packed and self.lines is not None:
                return self.lines.encode(prompt, packed=True), 0, 0
            fresh = self.encode(prompt)
            return (array('I', fresh) if self.packed and len(fresh) >= 4096 else fresh), 0, 0
        ids, generated = best
        out = ids[:] if self.packed else ids.tolist()
        out.extend(generated)
        suffix = prompt[matched:]
        if self.packed and self.lines is not None:
            out.extend(self.lines.encode(suffix, packed=True))
        else:
            out.extend(self.encode(suffix))
        return out, len(ids), len(generated)
