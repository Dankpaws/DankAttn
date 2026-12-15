"""Zero-dependency incremental JSON & JSON-Schema DFA and vocabulary masker for DankAttn.

Supports OpenAI `response_format`:
  - {"type": "json_object"}
  - {"type": "json_schema", "json_schema": {"name": "...", "schema": {...}, "strict": true}}

Provides:
  1. `JsonSchemaDFA`: character-level incremental parser/validator that accepts valid JSON
     prefixes matching the schema and can test any candidate token string in O(len(token)).
  2. `VocabMasker`: caches decoded token strings and computes allowed token ID sets / bitmasks
     for any DFA state.
  3. `validate_json_schema(obj, schema)`: full post-parse schema validation.
  4. `schema_system_hint(response_format)`: concise schema instruction for prompt guidance.

Grammar caching (shared read-only compiled programs, token classes, and masks) is on
by default; set DANKATTN_GRAMMAR_CACHE=0 to disable it.
Set DANKATTN_GRAMMAR_PROF=1 for one stderr timing record when a request releases its cursors.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
from array import array
from collections import OrderedDict
from dataclasses import dataclass, field
from time import perf_counter_ns
from types import MappingProxyType
from typing import Any, NamedTuple


class _LRU:
    """Process-local. Never hold the lock while compiling a schema or scanning tokens."""

    def __init__(self, capacity, max_ids=None):
        self.capacity, self.max_ids = capacity, max_ids
        self.entries = OrderedDict()
        self.ids = 0
        self.lock = threading.Lock()

    def get(self, key):
        with self.lock:
            value = self.entries.get(key)
            if value is not None:
                self.entries.move_to_end(key)
            return value

    def put(self, key, value):
        with self.lock:
            if key in self.entries:  # another worker published it first
                self.entries.move_to_end(key)
                return self.entries[key]
            self.entries[key] = value
            if self.max_ids is not None:
                self.ids += len(value)
            while len(self.entries) > self.capacity or (self.max_ids is not None and self.ids > self.max_ids):
                _, evicted = self.entries.popitem(last=False)
                if self.max_ids is not None:
                    self.ids -= len(evicted)
            return value


_GRAMMARS = _LRU(64)
_MASKS = _LRU(4096, max_ids=8 * 1024 * 1024)  # also bound the many 248K-entry free-text masks
_TOKEN_CLASSES = _LRU(4)


class _GrammarProfile:
    """One lifetime per request, shared by its choices and speculative cursors only."""

    def __init__(self):
        self.lock = threading.Lock()
        self.first_start = None
        self.hit = self.compile_ns = self.first = self.total = self.calls = self.hits = 0

    def record(self, started, hit):
        elapsed = perf_counter_ns() - started
        with self.lock:
            if self.first_start is None or started < self.first_start:
                self.first_start = started
                self.first = elapsed
            self.total += elapsed
            self.calls += 1
            self.hits += hit

    def __del__(self):
        # EOS may never be fed (cancellation, length, or parallel tool calls). The
        # last cursor's release also covers these cases and outstanding probes.
        stream = getattr(sys, "stderr", None)
        if stream is not None and not stream.closed:
            stream.write("grammar_prof cache_hit=%d compile_ms=%.2f first_mask_ms=%.2f total_mask_ms=%.2f "
                         "mask_calls=%d mask_cache_hits=%d\n" %
                         (self.hit, self.compile_ns / 1e6, self.first / 1e6, self.total / 1e6, self.calls, self.hits))
            stream.flush()


def _readonly(*args, **kwargs):
    raise TypeError("compiled grammar is read-only")


# Retain isinstance(..., dict/list) and JSON encoding for existing schema helpers.
class _FrozenDict(dict):
    __slots__ = ()
    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _readonly


class _FrozenList(list):
    __slots__ = ()
    __setitem__ = __delitem__ = __iadd__ = __imul__ = append = clear = extend = insert = _readonly
    pop = remove = reverse = sort = _readonly


def _freeze(value):
    if isinstance(value, (_FrozenDict, _FrozenList)):
        return value
    if isinstance(value, dict):
        return _FrozenDict((k, _freeze(v)) for k, v in value.items())
    if isinstance(value, list):
        return _FrozenList(map(_freeze, value))
    if isinstance(value, tuple):
        return tuple(map(_freeze, value))
    return value


def _grammar_cache_enabled() -> bool:
    return os.environ.get("DANKATTN_GRAMMAR_CACHE", "1") != "0"


def _json_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return len(a) == len(b) and all(k in b and _json_equal(v, b[k]) for k, v in a.items())
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if type(a) is not type(b):
        return False
    return a == b


def _init_grammar(cursor, kind, args, build):
    """Intern only tokenizer-independent tables. Bind the vocabulary at mask time."""
    prof = _GrammarProfile() if os.environ.get("DANKATTN_GRAMMAR_PROF") == "1" else None
    started = perf_counter_ns() if prof else 0
    cursor._profile = prof
    cursor._grammar_id = None
    hit = False
    if _grammar_cache_enabled():
        canonical = json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        # Object literal order can affect forced_prefix's serialized const/enum.
        has_literals = any(s in canonical for s in ('"const":{', '"const":[', '"enum":[{', '"enum":[['))
        order = json.dumps(args, ensure_ascii=False) if has_literals else None
        key = (kind, canonical, order)
        entry = _GRAMMARS.get(key)
        hit = entry is not None
        if entry is None:
            tables = build(True, *map(_freeze, args))
            # A unique namespace prevents stale hits after eviction or Python id reuse.
            entry = _GRAMMARS.put(key, (object(), tables))
        cursor._grammar_id, tables = entry
    else:
        tables = build(False, *args)
    if prof:
        prof.hit = hit
        prof.compile_ns = perf_counter_ns() - started
    return tables


_JSON_BOUNDARY = re.compile(r'["\\\x00-\x1f\ud800-\udfff]')
_JSON_CHARS = ' \t\n\r{}[],:"-+.0123456789eEtrufalsn'
_JSON_STARTS = frozenset(_JSON_CHARS)


def _token_runs(items, boundary):
    """Runs of unconditional IDs, interspersed with tokens needing the actual DFA."""
    runs, safe = [], []
    for tid, text in items:
        if boundary.search(text):
            runs.append((tuple(safe), tid, text))
            safe = []
        else:
            safe.append(tid)
    runs.append((tuple(safe), None, None))
    return tuple(runs)


def _scan_runs(runs, dfa):
    out = []
    for safe, tid, text in runs:
        out.extend(safe)
        if tid is not None and dfa.accepts_token(text):
            out.append(tid)
    return out


def _token_tables(masker, kind, items, *boundaries, order=None):
    # Include decoded marker mappings and iteration order, even for tokenizers
    # with identical raw vocabularies but different decoders.
    decoded = json.dumps(masker.id_to_str, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(decoded.encode("utf-8", "surrogatepass"))
    digest.update(array("I", order if order is not None else (tid for tid, _ in items())))
    key = (kind, digest.digest())
    tables = _TOKEN_CLASSES.get(key)
    if tables is None:
        tables = _TOKEN_CLASSES.put(key, tuple(_token_runs(items(), b) for b in boundaries))
    return key, tables


def _mask_ids(masker, dfa, eos_ids, cache):
    prof = getattr(dfa, "_profile", None)
    started = perf_counter_ns() if prof else 0
    grammar_id = getattr(dfa, "_grammar_id", None)
    if grammar_id is None:
        out, hit = masker._allowed_ids(dfa, eos_ids, cache)
    else:
        if masker._tables is None:  # opt-in after masker construction
            masker._prepare_tables()
        eos_ids = tuple(eos_ids)
        key = (masker._fingerprint, grammar_id, dfa.cache_key(), eos_ids)
        ids = _MASKS.get(key)
        hit = ids is not None
        if hit:
            out = list(ids)  # never expose shared storage through the list API
        else:
            out, _ = masker._allowed_ids(dfa, eos_ids, None)
            _MASKS.put(key, tuple(out))
    if prof:
        prof.record(started, hit)
    return out


def _resolve_ref(schema: dict, root: dict, _depth: int = 0, flatten_all_of: bool = True) -> dict:
    if not isinstance(schema, dict) or _depth > 16:
        return schema if isinstance(schema, dict) else {}
    if "$ref" in schema:
        ref = schema["$ref"]
        if isinstance(ref, str) and ref.startswith("#/"):
            cur: Any = root
            for part in ref[2:].split("/"):
                part = part.replace("~1", "/").replace("~0", "~")
                if isinstance(cur, dict) and part in cur:
                    cur = cur[part]
                else:
                    cur = None
                    break
            if isinstance(cur, dict):
                schema = _resolve_ref(cur, root, _depth + 1, flatten_all_of=flatten_all_of)
    if flatten_all_of and isinstance(schema.get("allOf"), list) and schema["allOf"]:
        return _merge_all_of(schema, root, _depth + 1)
    return schema


def _merge_all_of(schema: dict, root: dict, _depth: int = 0) -> dict:
    """Flatten `allOf` subschemas into a single effective schema dict for incremental DFA matching."""
    parts = [s for s in schema.get("allOf", []) if isinstance(s, dict)]
    if not parts:
        return schema
    merged: dict[str, Any] = {k: v for k, v in schema.items() if k != "allOf"}
    allowed_types: set[str] | None = None
    if "type" in merged:
        t0 = merged["type"]
        allowed_types = {t0} if isinstance(t0, str) else (set(t0) if isinstance(t0, list) else None)
    props: dict[str, Any] = dict(merged.get("properties") or {})
    req: list[str] = list(merged.get("required") or [])
    req_seen = set(req)
    addl = merged.get("additionalProperties", True)
    for raw_sub in parts:
        sub = _resolve_ref(raw_sub, root, _depth)
        if "type" in sub:
            st = sub["type"]
            st_set = {st} if isinstance(st, str) else (set(st) if isinstance(st, list) else set())
            allowed_types = st_set if allowed_types is None else (allowed_types & st_set)
        if "properties" in sub and isinstance(sub["properties"], dict):
            for k, v in sub["properties"].items():
                if k in props and isinstance(props[k], dict) and isinstance(v, dict):
                    props[k] = _merge_all_of({"allOf": [props[k], v]}, root, _depth + 1)
                else:
                    props[k] = v
        for r in sub.get("required") or []:
            if r not in req_seen:
                req.append(r)
                req_seen.add(r)
        if "additionalProperties" in sub:
            if sub["additionalProperties"] is False:
                addl = False
            elif addl is not False and isinstance(sub["additionalProperties"], dict):
                addl = sub["additionalProperties"]
        for k in ("const", "enum", "items", "minLength", "maxLength", "minItems", "maxItems", "anyOf", "oneOf"):
            if k in sub and k not in merged:
                merged[k] = sub[k]
    if allowed_types is not None:
        if len(allowed_types) == 1:
            merged["type"] = next(iter(allowed_types))
        else:
            merged["type"] = sorted(allowed_types)
    if props:
        merged["properties"] = props
    if req:
        merged["required"] = req
    if addl is not True:
        merged["additionalProperties"] = addl
    return merged


def validate_json_schema(val: Any, schema: dict | None, root: dict | None = None) -> tuple[bool, str]:
    """Validate a parsed JSON value against a JSON Schema subset (object/array/string/number/integer/boolean/null/enum/anyOf/oneOf)."""
    if not schema:
        return True, ""
    if root is None:
        root = schema
    schema = _resolve_ref(schema, root, flatten_all_of=False)

    if isinstance(schema.get("allOf"), list):
        for sub in schema["allOf"]:
            ok, err = validate_json_schema(val, sub, root)
            if not ok:
                return False, f"allOf: {err}"

    if "const" in schema:
        if not _json_equal(val, schema["const"]):
            return False, f"expected const {schema['const']!r}"
        return True, ""

    if "enum" in schema:
        if not any(_json_equal(val, e) for e in schema["enum"]):
            return False, f"value {val!r} not in enum {schema['enum']!r}"
        return True, ""

    for comb in ("anyOf", "oneOf"):
        if comb in schema:
            hits = [validate_json_schema(val, sub, root)[0] for sub in schema[comb]]
            ok = sum(hits) >= 1 if comb == "anyOf" else sum(hits) == 1
            return (True, "") if ok else (False, f"value did not satisfy {comb}")

    t = schema.get("type")
    if isinstance(t, list):
        for st in t:
            ok, _ = validate_json_schema(val, dict(schema, type=st), root)
            if ok:
                return True, ""
        return False, f"value did not match any type in {t}"

    if t == "null":
        return (val is None, "expected null")
    if t == "boolean":
        return (isinstance(val, bool), "expected boolean")
    if t == "integer":
        return (isinstance(val, int) and not isinstance(val, bool), "expected integer")
    if t == "number":
        return (isinstance(val, (int, float)) and not isinstance(val, bool), "expected number")
    if t == "string":
        if not isinstance(val, str):
            return False, "expected string"
        if "minLength" in schema and len(val) < schema["minLength"]:
            return False, "string shorter than minLength"
        if "maxLength" in schema and len(val) > schema["maxLength"]:
            return False, "string longer than maxLength"
        return True, ""
    if t == "array":
        if not isinstance(val, list):
            return False, "expected array"
        if "minItems" in schema and len(val) < schema["minItems"]:
            return False, "array shorter than minItems"
        if "maxItems" in schema and len(val) > schema["maxItems"]:
            return False, "array longer than maxItems"
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, el in enumerate(val):
                ok, err = validate_json_schema(el, item_schema, root)
                if not ok:
                    return False, f"[{idx}]: {err}"
        return True, ""
    if t == "object" or "properties" in schema:
        if not isinstance(val, dict):
            return False, "expected object"
        props = schema.get("properties") or {}
        req = schema.get("required") or []
        for k in req:
            if k not in val:
                return False, f"missing required key {k!r}"
        addl = schema.get("additionalProperties", True)
        for k, v in val.items():
            if k in props:
                ok, err = validate_json_schema(v, props[k], root)
                if not ok:
                    return False, f".{k}: {err}"
            elif addl is False:
                return False, f"unexpected additional property {k!r}"
            elif isinstance(addl, dict):
                ok, err = validate_json_schema(v, addl, root)
                if not ok:
                    return False, f".{k}: {err}"
        return True, ""
    return True, ""


_WS = frozenset(" \t\r\n")
_DIGITS = frozenset("0123456789")
_HEX = frozenset("0123456789abcdefABCDEF")
_ESCAPES = frozenset('"\\/bfnrtu')
_EMPTY = _FrozenDict()


def _json_program(cached, schema, root=None):
    root = root or schema or {}
    if not cached:
        return root, _resolve_ref(schema or {}, root), None
    root = root or _EMPTY

    # Keep all resolved nodes (including allOf products and the implicit empty
    # schema) alive for the program's lifetime. Thus the node identities used
    # by cache_key are stable even through $refs, array items and extra keys.
    nodes = {}
    pending = [schema or _EMPTY, _EMPTY]
    while pending:
        raw = pending.pop()
        if id(raw) in nodes:
            continue
        sch = _freeze(_resolve_ref(raw, root))
        nodes[id(raw)] = (sch, frozenset(JsonSchemaDFA._schema_types(sch, root)))
        if sch is not raw:
            pending.append(sch)
        props = sch.get("properties")
        if isinstance(props, dict):
            pending.extend(p for p in props.values() if isinstance(p, dict))
        for key in ("items", "additionalProperties"):
            if isinstance(sch.get(key), dict):
                pending.append(sch[key])
    return root, nodes[id(schema or _EMPTY)][0], MappingProxyType(nodes)


@dataclass
class _Frame:
    kind: str  # "obj" | "arr"
    schema: dict
    expect: str  # obj: "key_or_end"|"key"|"colon"|"val"|"comma_or_end"; arr: "val_or_end"|"val"|"comma_or_end"
    cur_key: str = ""
    seen_keys: set[str] = field(default_factory=set)

    def clone(self) -> "_Frame":
        return _Frame(self.kind, self.schema, self.expect, self.cur_key, set(self.seen_keys))


class _CachedFrame(NamedTuple):
    kind: str
    schema: dict
    expect: str
    cur_key: str = ""
    seen_keys: frozenset[str] = frozenset()


class JsonSchemaDFA:
    """Character-by-character incremental JSON + JSON-Schema state machine.

    Tracks exact JSON syntax plus object property names / required keys / value types so any
    candidate token string can be checked for prefix validity in microseconds without C deps.
    """

    def __init__(self, schema: dict | None = None, root: dict | None = None, *, _embedded=None):
        if _embedded is None:
            program = _init_grammar(self, "json", (schema, root), _json_program)
        else:
            # A tool parameter belongs to the enclosing grammar and profile.
            self._grammar_id = self._profile = None
            program = _embedded
        self.root, self.schema, self._nodes = program
        # Cached cursors fork in O(1), including mid-generation spec probes. Only
        # structural transitions need to replace a frame or change the stack.
        self.stack = () if self._nodes is not None else []
        self.mode: str = "value"  # "value"|"string"|"str_esc"|"str_u1".."str_u4"|"num_sign"|"num_zero"|"num_int"|"num_dot"|"num_frac"|"num_e"|"num_esign"|"num_exp"|"lit"|"done"
        self.cur_schema: dict = self.schema
        self.str_buf: str = ""
        self.str_is_key: bool = False
        self.lit_target: str = ""
        self.lit_pos: int = 0
        self.num_is_int: bool = False
        self.dead: bool = False

    def cache_key(self) -> tuple:
        """Exact, lossless state key for VocabMasker caching (scoped to one live schema tree)."""
        need_str_buf = False
        if self.str_is_key and self.stack:
            top_sch = _resolve_ref(self.stack[-1].schema, self.root)
            need_str_buf = (
                top_sch.get("additionalProperties", True) is False
                or bool(top_sch.get("properties"))
                or bool(top_sch.get("required"))
            )
        stack_key = []
        for f in self.stack:
            if f.kind == "obj":
                fsch = _resolve_ref(f.schema, self.root)
                has_key_rules = (
                    fsch.get("additionalProperties", True) is False
                    or bool(fsch.get("required"))
                    or bool(fsch.get("properties"))
                )
                stack_key.append((
                    f.kind,
                    id(f.schema),
                    f.expect,
                    frozenset(f.seen_keys) if has_key_rules else (),
                    f.cur_key if has_key_rules else "",
                ))
            else:
                stack_key.append((f.kind, id(f.schema), f.expect, (), ""))
        return (
            self.dead,
            self.mode,
            id(self.cur_schema),
            self.str_is_key,
            self.str_buf if need_str_buf else "",
            self.lit_target,
            self.lit_pos,
            self.num_is_int,
            tuple(stack_key),
        )

    def clone(self) -> "JsonSchemaDFA":
        c = JsonSchemaDFA.__new__(JsonSchemaDFA)
        c._grammar_id, c._profile, c._nodes = self._grammar_id, self._profile, self._nodes
        c.root = self.root
        c.schema = self.schema
        c.stack = self.stack if self._nodes is not None else [f.clone() for f in self.stack]
        c.mode = self.mode
        c.cur_schema = self.cur_schema
        c.str_buf = self.str_buf
        c.str_is_key = self.str_is_key
        c.lit_target = self.lit_target
        c.lit_pos = self.lit_pos
        c.num_is_int = self.num_is_int
        c.dead = self.dead
        return c

    @staticmethod
    def _schema_types(sch: dict, root: dict) -> set[str]:
        if "const" in sch:
            v = sch["const"]
            if v is None: return {"null"}
            if isinstance(v, bool): return {"boolean"}
            if isinstance(v, int): return {"integer"}
            if isinstance(v, float): return {"number"}
            if isinstance(v, str): return {"string"}
            if isinstance(v, list): return {"array"}
            if isinstance(v, dict): return {"object"}
        if "enum" in sch:
            out: set[str] = set()
            for v in sch["enum"]:
                if v is None: out.add("null")
                elif isinstance(v, bool): out.add("boolean")
                elif isinstance(v, int): out.add("integer")
                elif isinstance(v, float): out.add("number")
                elif isinstance(v, str): out.add("string")
                elif isinstance(v, list): out.add("array")
                elif isinstance(v, dict): out.add("object")
            return out
        if "anyOf" in sch or "oneOf" in sch:
            out = set()
            for sub in sch.get("anyOf") or sch.get("oneOf") or ():
                out |= JsonSchemaDFA._schema_types(_resolve_ref(sub, root), root)
            return out
        t = sch.get("type")
        if isinstance(t, str):
            return {t}
        if isinstance(t, list):
            return set(t)
        if "properties" in sch:
            return {"object"}
        return {"object", "array", "string", "number", "integer", "boolean", "null"}

    def _resolve(self, sch):
        if self._nodes is None:
            return _resolve_ref(sch, self.root)
        return self._nodes[id(sch if isinstance(sch, dict) and sch else _EMPTY)][0]

    def _allowed_types(self, sch):
        if self._nodes is not None and id(sch) in self._nodes:
            return self._nodes[id(sch)][1]
        return self._schema_types(_resolve_ref(sch, self.root), self.root)

    def _string_starts(self):
        """Possible first characters in a constrained string, or None for open text."""
        if self.mode == "str_esc":
            return _ESCAPES
        if self.mode.startswith("str_u"):
            return _HEX
        if self.str_is_key:
            top = self.stack[-1]
            sch = _resolve_ref(top.schema, self.root)
            if sch.get("additionalProperties") is False:
                n = len(self.str_buf)
                return {'"', '\\'} | {k[n] for k in sch.get("properties") or ()
                                      if k not in top.seen_keys and len(k) > n and k.startswith(self.str_buf)}
        return None

    def _push(self, kind, expect):
        sch = self._resolve(self.cur_schema)
        if self._nodes is None:
            self.stack.append(_Frame(kind, sch, expect))
        else:
            self.stack += (_CachedFrame(kind, sch, expect),)
        self.mode = "container"

    def _pop(self):
        if self._nodes is None:
            self.stack.pop()
        else:
            self.stack = self.stack[:-1]
        self._finish_value()

    def _expect(self, expect):
        top = self.stack[-1]
        if self._nodes is None:
            top.expect = expect
        else:
            self.stack = self.stack[:-1] + (top._replace(expect=expect),)

    def _finish_value(self):
        if not self.stack:
            self.mode = "done"
            return
        self._expect("comma_or_end")
        self.mode = "container"

    def _allowed_key_prefix(self, sch: dict, seen: set[str] | frozenset[str], prefix: str, closed: bool) -> bool:
        sch = _resolve_ref(sch, self.root)
        addl = sch.get("additionalProperties", True)
        if addl is not False:
            return True
        props = sch.get("properties") or {}
        if closed:
            return prefix in props and prefix not in seen
        return any(k not in seen and k.startswith(prefix) for k in props)

    def feed_char(self, ch: str) -> bool:
        if self.dead:
            return False

        if self.mode == "done":
            if ch in _WS:
                return True
            self.dead = True
            return False

        if self.mode == "string":
            if ch == '"':
                if self.str_is_key:
                    top = self.stack[-1]
                    if not self._allowed_key_prefix(top.schema, top.seen_keys, self.str_buf, closed=True):
                        self.dead = True
                        return False
                    if self._nodes is None:
                        top.cur_key = self.str_buf
                        top.seen_keys.add(self.str_buf)
                        top.expect = "colon"
                    else:
                        updated = top._replace(cur_key=self.str_buf, seen_keys=top.seen_keys | {self.str_buf},
                                               expect="colon")
                        self.stack = self.stack[:-1] + (updated,)
                    self.mode = "container"
                else:
                    self._finish_value()
                self.str_buf = ""
                return True
            if ch == "\\":
                self.mode = "str_esc"
                return True
            if ord(ch) < 0x20 or (0xD800 <= ord(ch) <= 0xDFFF):
                self.dead = True
                return False
            self.str_buf += ch
            if self.str_is_key:
                top = self.stack[-1]
                if not self._allowed_key_prefix(top.schema, top.seen_keys, self.str_buf, closed=False):
                    self.dead = True
                    return False
            return True

        if self.mode == "str_esc":
            if ch not in _ESCAPES:
                self.dead = True
                return False
            self.mode = "str_u1" if ch == "u" else "string"
            return True

        if self.mode.startswith("str_u"):
            if ch not in _HEX:
                self.dead = True
                return False
            step = int(self.mode[-1])
            self.mode = "string" if step == 4 else f"str_u{step + 1}"
            return True

        if self.mode == "lit":
            if self.lit_pos < len(self.lit_target) and ch == self.lit_target[self.lit_pos]:
                self.lit_pos += 1
                if self.lit_pos == len(self.lit_target):
                    self._finish_value()
                return True
            self.dead = True
            return False

        if self.mode.startswith("num_"):
            if self.mode == "num_sign":
                if ch == "0":
                    self.mode = "num_zero"
                    return True
                if ch in "123456789":
                    self.mode = "num_int"
                    return True
                self.dead = True
                return False
            if self.mode == "num_zero":
                if ch == "." and not self.num_is_int:
                    self.mode = "num_dot"
                    return True
                if ch in "eE" and not self.num_is_int:
                    self.mode = "num_e"
                    return True
                self._finish_value()
                return self.feed_char(ch)
            if self.mode == "num_int":
                if ch in _DIGITS:
                    return True
                if ch == "." and not self.num_is_int:
                    self.mode = "num_dot"
                    return True
                if ch in "eE" and not self.num_is_int:
                    self.mode = "num_e"
                    return True
                self._finish_value()
                return self.feed_char(ch)
            if self.mode == "num_dot":
                if ch in _DIGITS:
                    self.mode = "num_frac"
                    return True
                self.dead = True
                return False
            if self.mode == "num_frac":
                if ch in _DIGITS:
                    return True
                if ch in "eE":
                    self.mode = "num_e"
                    return True
                self._finish_value()
                return self.feed_char(ch)
            if self.mode == "num_e":
                if ch in "+-":
                    self.mode = "num_esign"
                    return True
                if ch in _DIGITS:
                    self.mode = "num_exp"
                    return True
                self.dead = True
                return False
            if self.mode == "num_esign":
                if ch in _DIGITS:
                    self.mode = "num_exp"
                    return True
                self.dead = True
                return False
            if self.mode == "num_exp":
                if ch in _DIGITS:
                    return True
                self._finish_value()
                return self.feed_char(ch)

        if ch in _WS:
            return True

        if self.mode == "container":
            top = self.stack[-1]
            if top.kind == "obj":
                if top.expect in ("key_or_end", "comma_or_end") and ch == "}":
                    req = top.schema.get("required") or []
                    if any(k not in top.seen_keys for k in req):
                        self.dead = True
                        return False
                    self._pop()
                    return True
                if top.expect in ("key_or_end", "key") and ch == '"':
                    self.mode = "string"
                    self.str_is_key = True
                    self.str_buf = ""
                    return True
                if top.expect == "colon" and ch == ":":
                    props = top.schema.get("properties") or {}
                    addl = top.schema.get("additionalProperties", True)
                    sub = props.get(top.cur_key) if top.cur_key in props else (addl if isinstance(addl, dict) else {})
                    self.cur_schema = self._resolve(sub or {})
                    self._expect("val")
                    self.mode = "value"
                    return True
                if top.expect == "comma_or_end" and ch == ",":
                    self._expect("key")
                    return True
                self.dead = True
                return False
            else:
                if top.expect in ("val_or_end", "comma_or_end") and ch == "]":
                    self._pop()
                    return True
                if top.expect == "comma_or_end" and ch == ",":
                    item_s = top.schema.get("items") if isinstance(top.schema.get("items"), dict) else {}
                    self.cur_schema = self._resolve(item_s)
                    self._expect("val")
                    self.mode = "value"
                    return True
                if top.expect == "val_or_end":
                    item_s = top.schema.get("items") if isinstance(top.schema.get("items"), dict) else {}
                    self.cur_schema = self._resolve(item_s)
                    self.mode = "value"
                    return self.feed_char(ch)
                self.dead = True
                return False

        # self.mode == "value"
        allowed = self._allowed_types(self.cur_schema)
        if ch == "{" and "object" in allowed:
            self._push("obj", "key_or_end")
            return True
        if ch == "[" and "array" in allowed:
            self._push("arr", "val_or_end")
            return True
        if ch == '"' and "string" in allowed:
            self.mode = "string"
            self.str_is_key = False
            self.str_buf = ""
            return True
        if ch == "t" and "boolean" in allowed:
            self.mode, self.lit_target, self.lit_pos = "lit", "true", 1
            return True
        if ch == "f" and "boolean" in allowed:
            self.mode, self.lit_target, self.lit_pos = "lit", "false", 1
            return True
        if ch == "n" and "null" in allowed:
            self.mode, self.lit_target, self.lit_pos = "lit", "null", 1
            return True
        if (ch == "-" or ch in _DIGITS) and ("number" in allowed or "integer" in allowed):
            self.num_is_int = "number" not in allowed
            if ch == "-":
                self.mode = "num_sign"
            elif ch == "0":
                self.mode = "num_zero"
            else:
                self.mode = "num_int"
            return True
        self.dead = True
        return False

    def feed(self, text: str) -> bool:
        for ch in text:
            if not self.feed_char(ch):
                return False
        return True

    def is_complete(self) -> bool:
        if self.dead:
            return False
        if self.mode == "done":
            return True
        return not self.stack and self.mode in ("num_zero", "num_int", "num_frac", "num_exp")

    def accepts_token(self, tok_str: str) -> bool:
        c = self.clone()
        return c.feed(tok_str)

    def _next_forced_chunk(self) -> str:
        """Return the next uniquely-determined JSON syntax/key/const chunk, or '' if branching."""
        if self.dead or self.mode == "done":
            return ""
        if self.mode == "lit":
            return self.lit_target[self.lit_pos:]
        if self.mode == "string" and self.str_is_key:
            top = self.stack[-1]
            sch = _resolve_ref(top.schema, self.root)
            if sch.get("additionalProperties", True) is False:
                props = sch.get("properties") or {}
                cands = [k for k in props if k not in top.seen_keys and k.startswith(self.str_buf)]
                if len(cands) == 1:
                    return cands[0][len(self.str_buf):] + '"'
                if len(cands) > 1:
                    lcp = cands[0]
                    for k in cands[1:]:
                        i = 0
                        lim = min(len(lcp), len(k))
                        while i < lim and lcp[i] == k[i]:
                            i += 1
                        lcp = lcp[:i]
                    if len(lcp) > len(self.str_buf):
                        return lcp[len(self.str_buf):]
            return ""
        if self.mode == "value":
            sch = _resolve_ref(self.cur_schema, self.root)
            if "const" in sch:
                return json.dumps(sch["const"], ensure_ascii=False, separators=(",", ":"))
            if "enum" in sch and len(sch["enum"]) == 1:
                return json.dumps(sch["enum"][0], ensure_ascii=False, separators=(",", ":"))
            allowed = self._allowed_types(sch)
            if allowed == {"object"}:
                return "{"
            if allowed == {"array"}:
                return "["
            if allowed == {"string"}:
                return '"'
            if allowed == {"null"}:
                return "null"
            return ""
        if self.mode == "container":
            top = self.stack[-1]
            if top.kind == "obj":
                if top.expect == "colon":
                    return ":"
                sch = _resolve_ref(top.schema, self.root)
                addl = sch.get("additionalProperties", True)
                props = sch.get("properties") or {}
                req = sch.get("required") or []
                unseen_props = [k for k in props if k not in top.seen_keys]
                unseen_req = [k for k in req if k not in top.seen_keys]
                if top.expect in ("key_or_end", "key"):
                    if addl is False:
                        if not unseen_props and top.expect == "key_or_end":
                            return "}"
                        if len(unseen_props) == 1 and (top.expect == "key" or unseen_props[0] in unseen_req):
                            return json.dumps(unseen_props[0], ensure_ascii=False)
                        if len(unseen_props) >= 1 and (top.expect == "key" or len(unseen_req) >= 1):
                            return '"'
                    elif top.expect == "key":
                        return '"'
                    return ""
                if top.expect == "comma_or_end":
                    if addl is False and not unseen_props:
                        return "}"
                    if len(unseen_req) >= 1:
                        return ","
                    return ""
        return ""

    def forced_prefix(self, max_chars: int = 128) -> str:
        """Compute the maximal deterministic JSON prefix forced by the schema from the current state."""
        if self.dead or self.mode == "done":
            return ""
        c = self.clone()
        out: list[str] = []
        total = 0
        while total < max_chars:
            chunk = c._next_forced_chunk()
            if not chunk or total + len(chunk) > max_chars:
                break
            if not c.feed(chunk):
                break
            out.append(chunk)
            total += len(chunk)
        return "".join(out)


class VocabMasker:
    """Computes allowed token IDs for any JsonSchemaDFA state over a HuggingFace Tokenizer."""

    def __init__(self, tok):
        vocab = tok.get_vocab()
        self.size = max(vocab.values()) + 1 if vocab else 0
        self.id_to_str: list[str] = [""] * self.size
        self.by_first: dict[str, list[tuple[int, str]]] = {}
        for s, tid in vocab.items():
            dec = tok.decode([tid], skip_special_tokens=False)
            self.id_to_str[tid] = dec
            if dec:
                self.by_first.setdefault(dec[0], []).append((tid, dec))
        self._tables = None
        if _grammar_cache_enabled():
            self._prepare_tables()

    def _prepare_tables(self):
        def items():
            return (pair for group in self.by_first.values() for pair in group)

        self._fingerprint, self._tables = _token_tables(self, "generic", items, _JSON_BOUNDARY)

    def allowed_ids(
        self,
        dfa: JsonSchemaDFA,
        eos_ids: tuple[int, ...] = (),
        cache: dict[tuple, list[int]] | None = None,
    ) -> list[int]:
        return _mask_ids(self, dfa, eos_ids, cache)

    def _allowed_ids(self, dfa, eos_ids, cache):
        if dfa.is_complete():
            return list(eos_ids), False
        if cache is not None:
            key = (dfa.cache_key(), eos_ids)
            cached = cache.get(key)
            if cached is not None:
                return cached, True
        starts = None
        if isinstance(dfa, JsonSchemaDFA) and dfa._grammar_id is not None and not dfa.dead:
            if dfa.mode == "string" or dfa.mode.startswith("str_"):
                starts = dfa._string_starts()
                if starts is None:
                    return _scan_runs(self._tables[0], dfa), False
            else:
                starts = _JSON_STARTS
        out: list[int] = []
        for ch, items in self.by_first.items():
            if (starts is not None and ch not in starts) or not dfa.accepts_token(ch):
                continue
            for tid, s in items:
                if len(s) == 1 or dfa.accepts_token(s):
                    out.append(tid)
        if cache is not None:
            if len(cache) >= 256:
                cache.clear()
            cache[key] = out
        return out, False


def parse_response_format(body: dict) -> dict | None:
    """Extract normalized response_format spec from an OpenAI chat request body."""
    rf = body.get("response_format")
    if not isinstance(rf, dict):
        return None
    rtype = rf.get("type")
    if rtype == "json_object":
        return {"type": "json_object", "schema": {"type": "object"}}
    if rtype == "json_schema":
        js = rf.get("json_schema")
        if isinstance(js, dict) and isinstance(js.get("schema"), dict):
            return {"type": "json_schema", "name": js.get("name", "response"), "schema": js["schema"]}
    return None


def schema_system_hint(rf: dict) -> str:
    """Build a concise system instruction enforcing the requested JSON / JSON-Schema output."""
    if rf["type"] == "json_object":
        return "Respond ONLY with a valid JSON object. Do not include markdown fences or extra text."
    schema_txt = json.dumps(rf["schema"], ensure_ascii=False, separators=(",", ":"))
    return (
        f"Respond ONLY with valid JSON conforming strictly to this JSON Schema ({rf.get('name', 'response')}): "
        f"{schema_txt}\nDo not include markdown fences or any text outside the JSON."
    )
