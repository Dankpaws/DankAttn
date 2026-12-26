"""Constrained decoding for Qwen4: tool calls in Qwen4's own XML format, and JSON response formats.

Used through engine_frontend.ConstrainedDriver (OPMK masks, OPFF jump-forward spans, SPEC_PROBE masks), with
two Qwen4-specific pieces:

- TokView: a tokenizer view in which the control tokens the grammar needs decode to single noncharacters
  (<tool_call> -> CALL_OPEN, </tool_call> -> CALL_CLOSE, </think> -> THINK_END, the same markers as
  qwen4_tools) and every other added token to REJECT. A grammar literal for <tool_call> can then only be
  met by the control token, never by `<` `tool` `_call` `>` in ordinary tokens, which the parser would not
  read as a call. Its encode() turns markers back into control token ids, so jump-forward spans can carry them.
- Q4Masker: allowed token ids for a grammar state. Free-text states (content before a call under
  tool_choice auto, raw string parameter values, parameter names of non-strict tools) are computed from
  precomputed token classes instead of simulating the 248K-token vocabulary, and cached across requests.

ToolGrammar is the call grammar after the reasoning block:

    lead / free text   (tool_choice required or named: nothing before the first call; auto: any text, or end)
    CALL_OPEN \\n<function=NAME>\\n
      ( <parameter=KEY>\\nVALUE\\n</parameter>\\n )*
    </function>\\n CALL_CLOSE
    ( \\n* next call )*  end

NAME is one of the request's tools (the named one for a named tool_choice). For a tool with "strict": true,
KEY is a declared parameter not yet given, every required parameter must be given before </function>, and
VALUE follows the parameter's schema the way Qwen4 writes it: a string as raw text (an enum string: one of
its values), anything else as JSON. Other tools' keys and values are free text. VALUE never contains
"\\n</parameter>".
"""
from __future__ import annotations

import codecs
import re
from types import MappingProxyType, SimpleNamespace

from json_schema_dfa import (
    JsonSchemaDFA, MaskIds, VocabMasker, _JSON_BOUNDARY, _JSON_CHARS, _grammar_cache_enabled,
    _init_grammar, _json_program, _mask_ids, _scan_runs, _token_tables, token_bytes,
)
from qwen4_tools import CALL_CLOSE, CALL_OPEN, _parameter_schema, _schema_type

THINK_END = "\ufdd2"
REJECT = "\ufdd3"
MARKERS = (CALL_OPEN, CALL_CLOSE, THINK_END)
VALUE_END = "\n</parameter>"
_NAME_STOP = set(">\n<" + CALL_OPEN + CALL_CLOSE + THINK_END + REJECT)
_JSON_KEY_BOUNDARY = re.compile(_JSON_BOUNDARY.pattern + "|[" + "".join(MARKERS) + "]")
# characters JSON can take outside a string (whitespace, structure, numbers, true / false / null)
JSON_CHARS = list(_JSON_CHARS)


class TokView:
    """tokenizers.Tokenizer seen with the grammar's control tokens as single marker characters."""

    def __init__(self, full, plain):
        self.full, self.plain = full, plain  # plain: the same tokenizer without its added tokens (data)
        self.marker_of = {full.token_to_id("<tool_call>"): CALL_OPEN, full.token_to_id("</tool_call>"): CALL_CLOSE,
                          full.token_to_id("</think>"): THINK_END}
        self.id_of = {v: k for k, v in self.marker_of.items()}
        vocab = full.get_vocab()
        plain_vocab = plain.get_vocab()
        # added tokens: in the full vocabulary but not reachable as plain text pieces
        self.added = {i for s, i in vocab.items() if s not in plain_vocab}
        self._vocab = vocab

    def get_vocab(self):
        return self._vocab

    def decode(self, ids, skip_special_tokens=False):
        out, run = [], []
        for t in ids:
            if t in self.marker_of or t in self.added:
                if run:
                    out.append(self.full.decode(run, skip_special_tokens=False))
                    run = []
                out.append(self.marker_of.get(t, REJECT))
            else:
                run.append(t)
        if run:
            out.append(self.full.decode(run, skip_special_tokens=False))
        return "".join(out)

    def encode(self, text, add_special_tokens=False):
        ids, seg = [], []
        for ch in text:
            if ch in self.id_of:
                if seg:
                    ids += self.plain.encode("".join(seg), add_special_tokens=False).ids
                    seg = []
                ids.append(self.id_of[ch])
            elif ch == REJECT:
                raise ValueError("cannot encode a rejected token")
            else:
                seg.append(ch)
        if seg:
            ids += self.plain.encode("".join(seg), add_special_tokens=False).ids
        return SimpleNamespace(ids=ids)


def _kmp(p: str) -> list[int]:
    f, k = [0] * len(p), 0
    for i in range(1, len(p)):
        while k and p[i] != p[k]:
            k = f[k - 1]
        if p[i] == p[k]:
            k += 1
        f[i] = k
    return f


_VE_FAIL = _kmp(VALUE_END)


def _ve_step(j: int, ch: str) -> int:
    while j and ch != VALUE_END[j]:
        j = _VE_FAIL[j - 1]
    return j + 1 if ch == VALUE_END[j] else 0


class Q4Masker:
    """Allowed token ids for ToolGrammar / JsonSchemaDFA states over a TokView."""

    def __init__(self, view: TokView):
        self.view = view
        vocab = view.get_vocab()
        self.size = max(vocab.values()) + 1
        self.id_to_str = [""] * self.size
        self.by_first: dict[str, list[tuple[int, str]]] = {}
        self.text_ids, self.safe_ids, self.unsafe = [], [], []
        self.jsafe_ids, self.junsafe = [], []  # inside a JSON string: always fine / needs the state
        self.marker_ids = {}
        self.fragments = {}
        self.fragments_by_byte = {}
        for s, tid in vocab.items():
            d = view.decode([tid])
            self.id_to_str[tid] = d
            if "\ufffd" in d:
                raw = token_bytes(view, tid, d, s)
                if raw and raw != d.encode():
                    self.fragments[tid] = raw
                    self.fragments_by_byte.setdefault(raw[0], []).append((tid, raw))
            if not d or REJECT in d:
                continue
            if d in MARKERS:
                self.marker_ids[d] = tid
                self.by_first.setdefault(d, []).append((tid, d))
                continue
            self.by_first.setdefault(d[0], []).append((tid, d))
            self.text_ids.append(tid)
            if any(c in d for c in "\n<>"):
                self.unsafe.append((tid, d))
            else:
                self.safe_ids.append(tid)
            if any(c in '"\\' or ord(c) < 0x20 for c in d):
                self.junsafe.append((tid, d))
            else:
                self.jsafe_ids.append(tid)
        self.gcache: dict = {}
        self._q4free_base_set: frozenset[int] | None = None
        self._q4free_extras: list[tuple] = []
        # second level: first char -> second char -> [(id, text)], so one test rejects a whole group
        self.by_two: dict[str, dict[str, list[tuple[int, str]]]] = {}
        for ch, items in self.by_first.items():
            g = self.by_two.setdefault(ch, {})
            for tid, s in items:
                g.setdefault(s[1] if len(s) > 1 else "", []).append((tid, s))
        self._vstr: dict[int, tuple[list[int], list[tuple[int, str]]]] = {}
        self._names: tuple[list[int], list[tuple[int, str]]] | None = None
        self._tables = None
        if _grammar_cache_enabled():
            self._prepare_tables()

    def _prepare_tables(self):
        # Match scan()'s bucket order, including its exclusion of control IDs in keys.
        def items():
            return ((tid, s) for groups in self.by_two.values() for group in groups.values()
                    for tid, s in group if s not in MARKERS)

        kind = ("qwen4", tuple(self.marker_ids.items()))
        self._fingerprint, self._tables = _token_tables(
            self, kind, items, _JSON_KEY_BOUNDARY, order=self.text_ids)

    def vstr_classes(self, j: int):
        """From string-value state j: (ids that stay inside the value, [(id, text after the value ended)])."""
        got = self._vstr.get(j)
        if got is None:
            stay, ends = [], []
            for tid, s in self.unsafe:
                k, done = j, -1
                for i, ch in enumerate(s):
                    if ch in MARKERS or ch == REJECT:
                        k = -1
                        break
                    k = _ve_step(k, ch)
                    if k == len(VALUE_END):
                        done = i
                        break
                if k == -1:
                    continue
                if done >= 0:
                    ends.append((tid, s[done + 1:]))
                else:
                    stay.append(tid)
            got = self._vstr[j] = (stay, ends)
        return got

    def name_classes(self):
        """Free parameter names (non-strict tools): (ids that only extend the name, [(id, text)] whose first stop
        character is the ">" that may close it). Every other token is refused in any such state."""
        if self._names is None:
            extend, close = [], []
            for items in self.by_first.values():
                for tid, s in items:
                    stop = next((ch for ch in s if ch in _NAME_STOP), None)
                    if stop is None:
                        extend.append(tid)
                    elif stop == ">":
                        close.append((tid, s))
            self._names = extend, close
        return self._names

    def scan(self, dfa, chars=None) -> list[int]:
        """Generic: every token whose text the state accepts (only the buckets of `chars` when given)."""
        out = []
        keys = chars if chars is not None else self.by_two.keys()
        for ch in keys:
            groups = self.by_two.get(ch)
            if not groups or not dfa.accepts_token(ch):
                continue
            for c2, items in groups.items():
                if c2 == "":
                    out.extend(tid for tid, _ in items)
                    continue
                if not dfa.accepts_token(ch + c2):
                    continue
                for tid, s in items:
                    if len(s) == 2 or dfa.accepts_token(s):
                        out.append(tid)
        return out

    def json_allowed(self, dfa, outer=None) -> list[int]:
        """A JSON state (outer: the grammar holding it, which decides acceptance of whole tokens)."""
        top = outer if outer is not None else dfa
        if dfa.pending:
            candidates = []
        elif dfa.plain_string():
            candidates = self.jsafe_ids + [t for t, s in self.junsafe if top.accepts_token(s)]
        elif dfa.mode.startswith("str"):
            use_runs = False
            chars = None
            if self._tables is not None and getattr(top, "_grammar_id", None) is not None and not top.dead:
                if dfa.mode == "string" and dfa.str_is_key:
                    starts = dfa._string_starts()
                    if starts is None:
                        use_runs = True
                    else:
                        chars = (ch for ch in self.by_two if ch in starts)
                elif dfa.mode != "string":
                    starts = dfa._string_starts()
                    if starts is not None:
                        chars = (ch for ch in self.by_two if ch in starts)
            if use_runs:
                candidates = _scan_runs(self._tables[0], top)
            else:
                candidates = [t for t in self.scan(top, chars) if self.id_to_str[t] not in MARKERS]
        else:
            candidates = self.scan(top, JSON_CHARS)
        if not self.fragments:
            return candidates
        # Fragment tokens must never be tested as literal replacement characters.
        return ([t for t in candidates if t not in self.fragments]
                + [t for t, raw in self.fragments.items() if top.accepts_token(raw)])

    @staticmethod
    def remember(cache, key, out):
        if len(out) > VocabMasker.MAX_CACHED_IDS:
            return
        if len(cache) >= VocabMasker.MAX_STATES or sum(map(len, cache.values())) + len(out) > VocabMasker.MAX_CACHED_IDS:
            cache.clear()
        cache[key] = out

    def allowed_ids(self, dfa, eos_ids=(), cache=None) -> list[int]:
        return _mask_ids(self, dfa, eos_ids, cache)

    def _allowed_ids(self, dfa, eos_ids, cache):
        complete = dfa.is_complete()
        if complete and not (isinstance(dfa, JsonSchemaDFA) and dfa.can_extend()):
            return MaskIds(self.size, eos_ids), False
        if isinstance(dfa, ToolGrammar):
            if dfa.mode == "free":
                base = self.gcache.get(("q4free",))
                hit = base is not None
                if base is None:
                    base = self.gcache[("q4free",)] = MaskIds(self.size, self.text_ids + [self.marker_ids[CALL_OPEN]])
                    self._q4free_base_set = frozenset(base)
                elif self._q4free_base_set is None:
                    self._q4free_base_set = frozenset(base)
                if not eos_ids:
                    return base, hit
                canon_eos = tuple(dict.fromkeys(eos_ids))
                extra = tuple(e for e in canon_eos if e not in self._q4free_base_set)
                if not extra:
                    return base, hit
                key = ("q4free", extra)
                out = self.gcache.get(key)
                if out is not None:
                    return out, True
                if cache is not None:
                    out = cache.get(key)
                    if out is not None:
                        return out, True
                out = MaskIds(self.size, base + list(extra))
                # Cap process-global free-text variants so varying per-request stop tokens
                # cannot retain unbounded multi-MiB masks across the server's lifetime.
                if len(self._q4free_extras) < 8:
                    self._q4free_extras.append(key)
                    self.gcache[key] = out
                elif cache is not None:
                    self.remember(cache, key, out)
                return out, False
            if cache is not None:
                ekey = ("q4eos", dfa.cache_key(), tuple(eos_ids))
                cached = cache.get(ekey)
                if cached is not None:
                    return cached, True
            out, hit = dfa._allowed(self, cache)
            if (complete or (getattr(dfa, "accepts_eos", None) and dfa.accepts_eos())) and eos_ids:
                out_set = set(out)
                extra = [e for e in eos_ids if e not in out_set]
                if extra:
                    out = MaskIds(self.size, out + extra)
            if not isinstance(out, MaskIds):
                out = MaskIds(self.size, out)
            if cache is not None:
                self.remember(cache, ekey, out)
            return out, hit
        if hasattr(dfa, "allowed"):
            out = dfa.allowed(self, cache)
            hit = False
        else:  # JsonSchemaDFA: no markers inside JSON
            out = None
            if cache is not None:
                key = ("json", dfa.cache_key())
                out = cache.get(key)
            hit = out is not None
            if out is None:
                out = MaskIds(self.size, self.json_allowed(dfa))
                if cache is not None:
                    self.remember(cache, key, out)
        if (complete or (getattr(dfa, "accepts_eos", None) and dfa.accepts_eos())) and eos_ids:
            out_set = set(out)
            extra = [e for e in eos_ids if e not in out_set]
            if extra:
                out = MaskIds(self.size, out + extra)
        return out, hit


def _value_program(cached, raw, sch, root):
    kind = _schema_type(sch) if sch else None
    if sch and "const" in sch and isinstance(sch["const"], str):
        return "venum", (sch["const"],) if cached else [sch["const"]]
    if kind == "string" and isinstance(sch.get("enum"), list) and all(isinstance(v, str) for v in sch["enum"]):
        return "venum", tuple(sch["enum"]) if cached else list(sch["enum"])
    if sch is None or kind in (None, "string"):
        return "vstr", None
    return "vjson", _json_program(cached, raw if raw is not None else sch, root)


def _tool_program(cached, tools, required, only, parallel):
    fns = {}
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"]:
            fns[fn["name"]] = fn
    if only is not None:
        fns = {only: fns[only]} if only in fns else {}
    if not fns:
        raise ValueError("no tools to call")
    names = sorted(fns)
    if not cached:
        return fns, names, None
    values = {}
    for name, fn in fns.items():
        root = fn.get("parameters")
        if fn.get("strict") is True and isinstance(root, dict):
            for key, raw in (root.get("properties") or {}).items():
                sch = _parameter_schema(raw or {}, root)
                values[name, key] = _value_program(True, raw, sch, root)
    return MappingProxyType(fns), tuple(names), MappingProxyType(values)


class ToolGrammar:
    """Character state machine for Qwen4 tool calls (see the module docstring)."""

    def __init__(self, tools: list, *, required: bool, only: str | None = None, parallel: bool = True):
        self.fns, self.names, self._values = _init_grammar(
            self, "qwen4", (tools, required, only, parallel), _tool_program)
        self.parallel = parallel and only is None
        self.required = required or only is not None
        self.mode = "lead" if self.required else "free"
        self.buf = ""          # literal / trie progress
        self.pending = b""    # incomplete UTF-8 in a name, key or enum
        self.lit = ""          # literal target (mode lit)
        self.then = ""         # mode after the literal
        self.fn = None         # current function name
        self.seen: tuple = ()  # parameters given in the current call
        self.key = ""
        self.j = 0             # VALUE_END progress (vstr)
        self.sub = None        # JsonSchemaDFA (vjson)
        self.calls = 0
        self.dead = False

    # -- schema helpers ------------------------------------------------------------------------------
    def _params(self):
        p = self.fns[self.fn].get("parameters") or {}
        return p if isinstance(p, dict) else {}

    def _strict(self):
        return self.fns[self.fn].get("strict") is True

    def _keys_left(self):
        props = self._params().get("properties") or {}
        return [k for k in props if k not in self.seen]

    def _can_close(self):
        if not self._strict():
            return True
        return all(k in self.seen for k in (self._params().get("required") or []))

    def _can_param(self):
        return not self._strict() or bool(self._keys_left())

    def _value_schema(self):
        if not self._strict():
            return None
        root = self._params()
        return _parameter_schema((root.get("properties") or {}).get(self.key) or {}, root)

    # -- state machine -------------------------------------------------------------------------------
    def clone(self):
        c = ToolGrammar.__new__(ToolGrammar)
        c.__dict__.update(self.__dict__)
        c.sub = self.sub.clone() if self.sub is not None else None
        return c

    def _goto_lit(self, lit, then):
        self.mode, self.lit, self.buf, self.then = "lit", lit, "", then

    def _enter(self, mode):
        if mode == "endval":
            self._end_value()
            return
        self.mode, self.buf = mode, ""
        if mode == "value":
            if self._values is None:
                root = self._params()
                sch = self._value_schema()
                original = (root.get("properties") or {}).get(self.key, sch)
                self.mode, data = _value_program(False, original, sch, root)
            else:
                self.mode, data = self._values.get((self.fn, self.key), ("vstr", None))
            if self.mode == "venum":
                self.choices = data
            elif self.mode == "vstr":
                self.j = 0
            else:
                self.sub = JsonSchemaDFA(_embedded=data)

    def _end_value(self):
        self.seen = self.seen + (self.key,)
        self.sub = None
        self._goto_lit("\n", "ptag")

    def feed_char(self, ch: str) -> bool:
        if self.dead or self.pending:
            return False
        ok = self._feed(ch)
        if not ok:
            self.dead = True
        return ok

    def _feed(self, ch: str) -> bool:
        m = self.mode
        if ch == REJECT or ch == THINK_END:
            return False
        if m == "lead":
            if ch != CALL_OPEN:
                return False
            self._goto_lit("\n<function=", "name")
            return True
        if m == "free":
            if ch == CALL_OPEN:
                self._goto_lit("\n<function=", "name")
                return True
            return ch != CALL_CLOSE
        if m == "after":
            if ch == "\n" and len(self.buf) < 2:
                self.buf += ch
                return True
            if ch == CALL_OPEN and self.parallel:
                self._goto_lit("\n<function=", "name")
                return True
            return False
        if m == "lit":
            if ch != self.lit[len(self.buf)]:
                return False
            self.buf += ch
            if len(self.buf) == len(self.lit):
                self._enter(self.then)
            return True
        if m == "name":
            if ch == ">":
                if self.buf not in self.fns:
                    return False
                self.fn, self.seen = self.buf, ()
                self._goto_lit("\n", "ptag")
                return True
            nb = self.buf + ch
            if not any(n.startswith(nb) for n in self.names):
                return False
            self.buf = nb
            return True
        if m == "ptag":
            nb = self.buf + ch
            cands = []
            if self._can_param():
                cands.append("<parameter=")
            if self._can_close():
                cands.append("</function>")
            if not any(c.startswith(nb) for c in cands):
                return False
            self.buf = nb
            if nb == "<parameter=":
                self._enter("key")
            elif nb == "</function>":
                self.calls += 1
                self._goto_lit("\n" + CALL_CLOSE, "after")
            return True
        if m == "key":
            if self._strict():
                left = self._keys_left()
                if ch == ">":
                    if self.buf not in left:
                        return False
                    self.key = self.buf
                    self._goto_lit("\n", "value")
                    return True
                nb = self.buf + ch
                if not any(k.startswith(nb) for k in left):
                    return False
                self.buf = nb
                return True
            if ch == ">":
                if not self.buf or self.buf in self.seen:
                    return False
                self.key = self.buf
                self._goto_lit("\n", "value")
                return True
            if ch in _NAME_STOP:
                return False
            self.buf += ch
            return True
        if m == "vstr":
            if ch in MARKERS:
                return False
            self.j = _ve_step(self.j, ch)
            if self.j == len(VALUE_END):
                self._end_value()
            return True
        if m == "venum":
            if ch == "\n" and self.buf in self.choices:
                self._goto_lit(VALUE_END[1:], "endval")
                return True
            nb = self.buf + ch
            if not any(c.startswith(nb) for c in self.choices):
                return False
            self.buf = nb
            return True
        if m == "vjson":
            if ch == "\n":
                c = self.sub.clone()
                if c.feed(" ") and c.is_complete():
                    self._goto_lit(VALUE_END[1:], "endval")
                    return True
            if ch in MARKERS:
                return False
            return self.sub.feed_char(ch)
        return False

    @property
    def accepts_bytes(self):
        # Free text and non-strict keys use precomputed token classes.
        return self.mode == "vjson" or self.next_chars() is not None

    def feed(self, text: str | bytes) -> bool:
        if self.dead:
            return False
        # The JSON cursor owns pending bytes inside a value, but a single
        # piece can finish a code point, close JSON and enter the delimiter.
        # Route decoded text through the enclosing grammar in every mode.
        owner = self.sub if self.mode == "vjson" else self
        tail = b""
        if owner.pending or isinstance(text, bytes):
            raw = owner.pending + (text if isinstance(text, bytes) else text.encode("utf-8", "surrogatepass"))
            try:
                text, used = codecs.utf_8_decode(raw, "strict", False)
            except UnicodeDecodeError:
                self.dead = True
                return False
            # Only an actual control token may stand for a tool delimiter.
            if any(ch in MARKERS for ch in text):
                self.dead = True
                return False
            owner.pending, tail = b"", raw[used:]
        for ch in text:
            if not self.feed_char(ch):
                return False
        if tail:
            if self.mode == "vjson":
                self.dead = not self.sub._feed_tail(tail)
                return not self.dead
            if not any(ch not in MARKERS and ch.encode("utf-8", "surrogatepass").startswith(tail)
                       for ch in self.next_chars() or ()):
                self.dead = True
                return False
            self.pending = tail
        return not self.dead

    def accepts_token(self, s: str | bytes) -> bool:
        return self.clone().feed(s)

    def is_complete(self) -> bool:
        # nothing more may follow: a named call is done, or a call ended and parallel calls are off
        return not self.dead and self.mode == "after" and not self.parallel and self.calls > 0

    def accepts_eos(self) -> bool:
        return not self.dead and (self.mode == "free" or (self.mode == "after" and self.calls > 0))

    def next_chars(self):
        """The characters this state can take next, when it is a short list (None: free text)."""
        m = self.mode
        if m == "lead":
            return [CALL_OPEN]
        if m == "lit":
            return [self.lit[len(self.buf)]]
        if m == "after":
            return (["\n"] if len(self.buf) < 2 else []) + ([CALL_OPEN] if self.parallel else [])
        if m == "name":
            nxt = {n[len(self.buf)] for n in self.names if n.startswith(self.buf) and len(n) > len(self.buf)}
            return sorted(nxt | ({">"} if self.buf in self.fns else set()))
        if m == "ptag":
            cands = (["<parameter="] if self._can_param() else []) + (["</function>"] if self._can_close() else [])
            return sorted({c[len(self.buf)] for c in cands if c.startswith(self.buf) and len(c) > len(self.buf)})
        if m == "key" and self._strict():
            left = self._keys_left()
            nxt = {k[len(self.buf)] for k in left if k.startswith(self.buf) and len(k) > len(self.buf)}
            return sorted(nxt | ({">"} if self.buf in left else set()))
        if m == "venum":
            nxt = {c[len(self.buf)] for c in self.choices if c.startswith(self.buf) and len(c) > len(self.buf)}
            return sorted(nxt | ({"\n"} if self.buf in self.choices else set()))
        return None

    def forced_prefix(self, max_chars: int = 128) -> str:
        if self.dead or self.pending or self.accepts_eos():
            return ""
        c, out = self.clone(), []
        while len(out) < max_chars:
            nx = c.next_chars()
            if nx is None or len(nx) != 1 or c.accepts_eos():
                break
            if not c.feed_char(nx[0]):
                break
            out.append(nx[0])
        return "".join(out)

    def cache_key(self):
        return (self.mode, self.buf, self.pending, self.lit, self.then, self.fn, self.seen, self.key, self.j, self.calls,
                self.sub.cache_key() if self.sub is not None else None, self.dead)

    def allowed(self, m: Q4Masker, cache):
        return self._allowed(m, cache)[0]

    def _allowed(self, m: Q4Masker, cache):
        mode = self.mode
        if mode == "free":
            key = ("q4free",)
            out = m.gcache.get(key)
            hit = out is not None
            if out is None:
                out = m.gcache[key] = MaskIds(m.size, m.text_ids + [m.marker_ids[CALL_OPEN]])
            return out, hit
        if cache is not None:
            key = self.cache_key()
            if key in cache:
                return cache[key], True
        if mode == "vstr":
            stay, ends = m.vstr_classes(self.j)
            done = self.clone()
            for ch in VALUE_END[self.j:]:
                done.feed_char(ch)  # the state right after the value ends
            out = MaskIds(m.size, m.safe_ids)
            out.extend(stay)
            out.extend(tid for tid, rest in ends if not rest or done.clone().feed(rest))
            if cache is not None:
                m.remember(cache, key, out)
            return out, False
        nx = self.next_chars()
        if nx is not None:
            # A split token decodes to U+FFFD in isolation. Probe its bytes
            # only in the buckets that can extend a permitted code point.
            out = MaskIds(m.size)
            if not self.pending:
                out.extend(t for t in m.scan(self, nx) if t not in m.fragments)
            if m.fragments:
                starts = {raw[len(self.pending)] for ch in nx if ch not in MARKERS
                          if (raw := ch.encode("utf-8", "surrogatepass")).startswith(self.pending)}
                for byte in sorted(starts):
                    out.extend(t for t, raw in m.fragments_by_byte.get(byte, ()) if self.accepts_token(raw))
        elif mode == "key":
            # a full-vocabulary scan here cost 0.4 s per mask, several times per tool call
            extend, close = m.name_classes()
            out = MaskIds(m.size, extend)
            out.extend(t for t, s in close if self.accepts_token(s))
        elif mode == "vjson":
            out = MaskIds(m.size, m.json_allowed(self.sub, outer=self))
        else:
            out = MaskIds(m.size, (t for t in m.scan(self) if m.id_to_str[t] not in MARKERS))
        if cache is not None:
            m.remember(cache, key, out)
        return out, False


def wants_tool_grammar(body: dict, tools, mode: str) -> bool:
    """Constrain tool calls when the request requires one (required / named) or gives a strict tool."""
    if not tools or mode == "none":
        return False
    if mode in ("required", "function"):
        return True
    return any(isinstance(t, dict) and isinstance(t.get("function"), dict) and t["function"].get("strict") is True
               for t in tools)


def tool_grammar(body: dict, tools, mode: str, name: str | None) -> ToolGrammar:
    parallel = body.get("parallel_tool_calls", True) is not False
    return ToolGrammar(tools, required=mode == "required", only=name if mode == "function" else None, parallel=parallel)
