"""Incremental JSON & JSON-Schema DFA and vocabulary masker for DankAttn.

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

import codecs
import hashlib
import json
import os
import re
import struct
import sys
import threading
from array import array
from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass, replace
from decimal import Decimal
from functools import lru_cache
from time import perf_counter_ns
from types import MappingProxyType
from typing import Any

import attrs
import msgspec
import regex
from jsonschema import Draft202012Validator, SchemaError, ValidationError, validators
from referencing import Registry
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT202012


_U32_NATIVE_LE = sys.byteorder == "little" and array("I").itemsize == 4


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
# Each tool can have its own parameters schema. Retain only the digest and
# a success marker, so large tool lists fit without keeping requests alive.
_CHECKED_SCHEMAS = _LRU(512)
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


def _init_grammar(cursor, kind, args, build):
    """Intern only tokenizer-independent tables. Bind the vocabulary at mask time."""
    prof = _GrammarProfile() if os.environ.get("DANKATTN_GRAMMAR_PROF") == "1" else None
    started = perf_counter_ns() if prof else 0
    cursor._profile = prof
    cursor._grammar_id = None
    hit = False
    if _grammar_cache_enabled():
        canonical = exact_dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        # Object literal order can affect forced_prefix's serialized const/enum.
        has_literals = any(s in canonical for s in ('"const":{', '"const":[', '"enum":[{', '"enum":[['))
        order = exact_dumps(args, ensure_ascii=False) if has_literals else None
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
_EMPTY = _FrozenDict()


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


def _scan_runs(runs, dfa, out=None):
    if out is None:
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
    # Distinct partial UTF-8 tokens can have the same decoded replacement
    # character. Hash their actual bytes once when building the vocabulary.
    for tid, raw in masker.fragments.items():
        digest.update(struct.pack("<II", tid, len(raw)))
        digest.update(raw)
    digest.update(struct.pack("<I", len(masker.fragments)))
    key = (kind, digest.digest())
    tables = _TOKEN_CLASSES.get(key)
    if tables is None:
        tables = _TOKEN_CLASSES.put(key, tuple(_token_runs(items(), b) for b in boundaries))
    return key, tables


def _mask_ids(masker, dfa, eos_ids, cache):
    prof = getattr(dfa, "_profile", None)
    started = perf_counter_ns() if prof else 0
    grammar_id = getattr(dfa, "_grammar_id", None)
    if getattr(dfa, "dead", False):
        out, hit = MaskIds(masker.size), False
    elif grammar_id is None:
        out, hit = masker._allowed_ids(dfa, eos_ids, cache)
    else:
        if masker._tables is None:  # opt-in after masker construction
            masker._prepare_tables()
        eos_ids = tuple(eos_ids)
        key = (masker._fingerprint, grammar_id, dfa.cache_key(), eos_ids)
        out = _MASKS.get(key)
        hit = out is not None
        if not hit:
            out, _ = masker._allowed_ids(dfa, eos_ids, None)
            if not isinstance(out, MaskIds):
                out = MaskIds(masker.size, out)
            out = _MASKS.put(key, out)
    if prof:
        prof.record(started, hit)
    return out


_MAX_WORK = 4096
_MAX_DEPTH = 96
_COMPLEXITY = "schema too complex: expansion budget exceeded"


class _Budget:
    def __init__(self):
        self.remaining = _MAX_WORK

    def spend(self, count=1):
        self.remaining -= count
        if self.remaining < 0:
            raise ValueError(_COMPLEXITY)


class _RequestSchema(dict):
    """Normalized request copy. Keep the admission check out of the JSON payload."""
    validator = None
    template = None


# jsonschema evolves validators while descending. Share results only within
# one evaluation, never across choices or concurrent requests.
class _Evaluation(_Budget):
    def __init__(self):
        super().__init__()
        self.results = {}
        self.active = set()


_evaluation = ContextVar("schema_evaluation", default=None)


class _BoundedResolver:
    """Also charge lookups made directly by jsonschema's unevaluated* walks."""

    def __init__(self, resolver):
        self.resolver = resolver

    @property
    def base_uri(self):
        return self.resolver._base_uri

    def lookup(self, ref):
        state = _evaluation.get()
        if state is not None:
            state.spend()
        resolved = self.resolver.lookup(ref)
        return type(resolved)(contents=resolved.contents, resolver=_BoundedResolver(resolved.resolver))

    def in_subresource(self, resource):
        return _BoundedResolver(self.resolver.in_subresource(resource))

    def dynamic_scope(self):
        return self.resolver.dynamic_scope()


def _validate_ref(validator, ref, instance, schema):
    state = _evaluation.get()
    if state is None:
        # Direct calls to schema_validator(...).is_valid() also need a
        # bounded traversal. Reset the context before yielding to the caller.
        state = _Evaluation()
        state.remaining += 16 * _instance_size(instance)
        token = _evaluation.set(state)
        try:
            message = _reference_error(validator, ref, instance, state)
        finally:
            _evaluation.reset(token)
    else:
        message = _reference_error(validator, ref, instance, state)
    if message is not None:
        yield ValidationError(message)


def _reference_error(validator, ref, instance, state):
    results, active = state.results, state.active
    resolved = validator._resolver.lookup(ref)
    # A target may be reached under different dynamic anchor scopes.
    key = (id(resolved.contents), resolved.resolver.base_uri, id(instance),
           tuple(uri for uri, _ in resolved.resolver.dynamic_scope()))
    if key in active or len(active) >= _MAX_DEPTH:
        raise ValueError(_COMPLEXITY)
    if key not in results:
        active.add(key)
        try:
            errors = validator.descend(instance, resolved.contents, resolver=resolved.resolver)
            error = next(errors, None)
            # jsonschema mutates error paths during descent. Cache only the
            # message needed by validate_json_schema, never an exception.
            results[key] = error.message if error is not None else None
        finally:
            active.remove(key)
    return results[key]


class WireFloat(float):
    """Keep ordinary sampling options float-compatible and retain the JSON lexeme."""
    def __new__(cls, text):
        obj = super().__new__(cls, text)
        obj.lexeme = str(text)
        return obj


def exact_dumps(value, *, sort_keys=False, ensure_ascii=False, separators=(",", ":")):
    """Serialize JSON trees without converting Decimal or wire numbers to binary64."""
    comma, colon = separators
    # Schema names and string literals dominate this walk. Use the standard
    # encoder's string primitive directly instead of constructing a JSONEncoder
    # for every key. Keep the number lexeme and ordering rules below.
    quote = json.encoder.encode_basestring_ascii if ensure_ascii else json.encoder.encode_basestring

    def encode(v):
        if isinstance(v, str):
            return quote(v)
        if v is None:
            return "null"
        if v is True:
            return "true"
        if v is False:
            return "false"
        if type(v) is int:
            return str(v)
        if isinstance(v, WireFloat):
            return v.lexeme
        if isinstance(v, Decimal):
            if not v.is_finite():
                raise ValueError("non-finite JSON number")
            return str(v)
        if isinstance(v, dict):
            keys = sorted(v) if sort_keys else v
            return "{" + comma.join((quote(k) if isinstance(k, str) else json.dumps(k, ensure_ascii=ensure_ascii))
                                    + colon + encode(v[k]) for k in keys) + "}"
        if isinstance(v, (list, tuple)):
            return "[" + comma.join(map(encode, v)) + "]"
        return json.dumps(v, allow_nan=False, ensure_ascii=ensure_ascii)
    return encode(value)


def _exact_numbers(value):
    # Keep the wire schema and the caller's ordinary Python objects unchanged.
    if isinstance(value, WireFloat):
        value = Decimal(value.lexeme)
    elif isinstance(value, float):
        value = Decimal(str(value))
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError("non-finite JSON number")
    if isinstance(value, dict):
        return {k: _exact_numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_exact_numbers(v) for v in value]
    return value


def _integer(checker, value):
    if isinstance(value, Decimal):
        return value.is_finite() and value == value.to_integral_value()
    return Draft202012Validator.TYPE_CHECKER.is_type(value, "integer")


def _multiple_of(validator, divisor, instance, schema):
    if not validator.is_type(instance, "number") or not instance:
        return
    # Decimal division and remainder are limited by the current precision.
    # Compare integer coefficients without expanding large exponents.
    def coefficient(value):
        _, digits, exponent = Decimal(str(value)).as_tuple()
        return int(Decimal((0, digits, 0))), exponent

    n, ne = coefficient(instance)
    d, de = coefficient(divisor)
    shift = ne - de
    if shift >= 0:
        valid = (n * pow(10, shift, d)) % d == 0
    else:
        valid = -shift <= n.bit_length() and n % (d * 10 ** -shift) == 0
    if not valid:
        yield ValidationError(f"{instance} is not a multiple of {divisor}")


@lru_cache(maxsize=512)
def _compile_pattern(pattern):
    if len(pattern) > 2048 or any(int(n) > 10000 for n in re.findall(r"(?<=[{,])([0-9]+)", pattern)):
        raise ValueError("schema pattern too complex")
    # A literal or anchored literal needs no regex engine or timeout.
    if re.fullmatch(r"\^?[a-zA-Z0-9_ -]+", pattern):
        return None
    try:
        return regex.compile(pattern, regex.VERSION0)
    except (regex.error, OverflowError, RecursionError) as exc:
        raise ValueError("invalid schema pattern") from exc


def _matches(pattern, text):
    compiled = _compile_pattern(pattern)
    if compiled is None:
        return text.startswith(pattern[1:]) if pattern[0] == "^" else pattern in text
    try:
        # The regex timeout can include time spent waiting to reacquire
        # the GIL. Keep it for this bounded search so other validators
        # cannot exhaust a short match's budget during the handoff.
        return compiled.search(text, concurrent=False, timeout=0.01) is not None
    except TimeoutError as exc:
        raise ValueError("schema pattern timed out") from exc


def _pattern(validator, pattern, instance, schema):
    if isinstance(instance, str) and not _matches(pattern, instance):
        yield ValidationError(f"{instance!r} does not match {pattern!r}")


def _patterns(validator, patterns, instance, schema):
    if isinstance(instance, dict):
        for pattern, sub in patterns.items():
            for name, value in instance.items():
                if _matches(pattern, name):
                    yield from validator.descend(value, sub, path=name, schema_path=pattern)


def _additional(validator, sub, instance, schema):
    if isinstance(instance, dict) and sub is not True:
        for name, value in instance.items():
            if name not in schema.get("properties", {}) and not any(
                    _matches(p, name) for p in schema.get("patternProperties", {})):
                yield from validator.descend(value, sub, path=name)


_Validator = validators.extend(
    Draft202012Validator,
    {"pattern": _pattern, "patternProperties": _patterns, "additionalProperties": _additional,
     "$ref": _validate_ref, "$dynamicRef": _validate_ref, "multipleOf": _multiple_of},
    type_checker=Draft202012Validator.TYPE_CHECKER.redefine("integer", _integer),
)


# Same-dialect resource changes must retain the extended keyword and type checks.
# attrs.evolve preserves the resolver/registry without consulting validator_for.
_Validator.evolve = attrs.evolve

# Draft's default integer test handles int and integral float, but not
# Decimal. Carry the exact checker into nested meta-schema resources too.
_DecimalDraft = validators.extend(Draft202012Validator, type_checker=_Validator.TYPE_CHECKER)
_DecimalDraft.evolve = attrs.evolve


def _has_decimals(value):
    if isinstance(value, dict):
        return any(map(_has_decimals, value.values()))
    if isinstance(value, list):
        return any(map(_has_decimals, value))
    return isinstance(value, (WireFloat, Decimal))


def _check_draft(schema):
    # Before checking e.g. minItems or multipleOf, recover the decimal
    # that may have rounded to an integer or underflowed to zero.
    if not _has_decimals(schema):
        return Draft202012Validator.check_schema(schema)
    meta = _DecimalDraft(_DecimalDraft.META_SCHEMA, format_checker=_DecimalDraft.FORMAT_CHECKER)
    error = next(meta.iter_errors(_exact_numbers(schema)), None)
    if error is not None:
        raise SchemaError.create_from(error)


def _exact_validator(root, schema):
    exact = _exact_numbers(root)
    registry = Registry()
    resolver = registry.resolver_with_root(DRAFT202012.create_resource(exact))
    if schema is not root:
        exact = _exact_numbers(schema)
        resolver = resolver.in_subresource(DRAFT202012.create_resource(exact))
    return _Validator(exact, registry=registry, _resolver=_BoundedResolver(resolver))


def _wire_schema(value):
    # JSON serialization loses distinctions visible to the Draft validator
    # for direct Python callers (e.g. a tuple and an array serialize alike).
    kind = type(value)
    if kind is str or kind is int or value is None or kind is bool:
        return True
    if kind is dict or kind is _RequestSchema:
        return all(type(k) is str and _wire_schema(v) for k, v in value.items())
    if kind is list:
        return all(map(_wire_schema, value))
    if kind is WireFloat or kind is float:
        _exact_numbers(value)  # Also check numbers in schemas used only at admission.
        return True
    return False


def _check_fingerprint(schema):
    # The native encoder can handle ordinary JSON in one pass. Preserve
    # exact wire numbers and Python-only strings with the general encoder.
    try:
        data = msgspec.json.encode(schema, order="sorted")
    except (TypeError, UnicodeEncodeError, OverflowError):
        return _fingerprint(schema)
    return hashlib.sha256(data).digest()


def schema_validator(schema, *, check_only=False):
    """Check all references. Skip building the result validator only for unenforced calls."""
    try:
        budget = _Budget()
        registry = Registry()  # No remote retrieval.
        root = DRAFT202012.create_resource(schema)
        root_resolver = registry.resolver_with_root(root)
        pending = [(root, root_resolver)]
        patterns = unevaluated = False
        while pending:
            resource, resolver = pending.pop()
            obj = resource.contents
            if isinstance(obj, bool):
                continue
            if "$schema" in obj and obj["$schema"].rstrip("#") != "https://json-schema.org/draft/2020-12/schema":
                raise ValueError("only Draft 2020-12 schemas are supported")
            if "pattern" in obj:
                _compile_pattern(obj["pattern"])
            for pattern in obj.get("patternProperties", {}):
                _compile_pattern(pattern)
                patterns = True
            unevaluated |= "unevaluatedProperties" in obj
            # jsonschema's evaluated-key walker calls unbounded re.search directly.
            if patterns and unevaluated:
                raise ValueError("unevaluatedProperties with patternProperties is unsupported")
            for key in ("$ref", "$dynamicRef"):
                if key in obj:
                    ref = obj[key]
                    if not ref.startswith("#"):
                        raise ValueError("only local schema references are supported")
                    target = resolver.lookup(ref).contents
                    if not isinstance(target, (dict, bool)):
                        raise ValueError("reference does not identify a schema")
            for child in resource.subresources():
                budget.spend()
                pending.append((child, resolver.in_subresource(child)))
        # Tool parameters arrive as plain dictionaries. Cache only a
        # successful Draft meta-schema check, for any JSON-shaped schema.
        # The bounded walk and any response validator stay request-local.
        cacheable = _grammar_cache_enabled() and _wire_schema(schema)
        fingerprint = _check_fingerprint(schema) if cacheable else None
        if fingerprint is None or _CHECKED_SCHEMAS.get(fingerprint) is None:
            _check_draft(schema)
            if fingerprint is not None:
                _CHECKED_SCHEMAS.put(fingerprint, True)
        if check_only:
            # Non-strict tool calls need no per-response validator. The
            # wire walk checked numbers already for cacheable schemas.
            if not cacheable:
                _exact_numbers(schema)
            return None
        validator = _exact_validator(schema, schema)
        if isinstance(schema, _RequestSchema):
            schema.validator = validator
        return validator
    except SchemaError as exc:
        raise ValueError(exc.message) from exc
    except (RecursionError, ArithmeticError) as exc:
        raise ValueError(_COMPLEXITY) from exc
    except (Unresolvable, TypeError, KeyError, IndexError, AttributeError) as exc:
        raise ValueError("invalid or unresolved schema reference") from exc


def _instance_size(value):
    if isinstance(value, dict):
        return 1 + sum(map(_instance_size, value.values()))
    if isinstance(value, list):
        return 1 + sum(map(_instance_size, value))
    return 1


_OUTPUT_JSON = msgspec.json.Decoder(float_hook=Decimal)


def valid_json_text(text: str, validator) -> bool:
    """Check one raw model output with the request's prepared Draft validator.

    A tree may return hundreds of leaves. Parse each unique one directly
    into exact numbers and reject non-JSON constants before validation.
    """
    try:
        return validator.is_valid(_OUTPUT_JSON.decode(text))
    except (ValueError, TypeError, ArithmeticError, RecursionError, Unresolvable, re.error):
        return False


def validate_json_schema(val: Any, schema: dict | None, root: dict | None = None) -> tuple[bool, str]:
    """Apply Draft 2020-12 to the original schema, never the DFA approximation."""
    if schema is None:
        return True, ""
    try:
        doc = schema if root is None else root
        validator = doc.validator if isinstance(doc, _RequestSchema) else None
        if validator is None:
            validator = schema_validator(doc)
        if root is not None and schema is not root:
            child = _exact_numbers(schema)
            resolver = validator._resolver.in_subresource(DRAFT202012.create_resource(child))
            validator = validator.evolve(schema=child, _resolver=resolver)
        instance = _exact_numbers(val)
        state = _Evaluation()
        state.remaining += 16 * _instance_size(instance)
        token = _evaluation.set(state)
        try:
            error = next(validator.iter_errors(instance), None)
        finally:
            _evaluation.reset(token)
    except RecursionError:
        return False, f"schema evaluation failed: {_COMPLEXITY}"
    except (Unresolvable, TypeError, ValueError, ArithmeticError, re.error) as exc:
        return False, f"schema evaluation failed: {exc}"
    return (False, error.message) if error else (True, "")


def _type_set(t):
    types = {t} if isinstance(t, str) else set(t)
    if "number" in types:
        types.add("integer")
    return types


_JSON_TYPES = frozenset(("object", "array", "string", "number", "integer", "boolean", "null"))
_VALUE_TYPES = {type(None): "null", bool: "boolean", int: "integer", float: "number",
                str: "string", list: "array", _FrozenList: "array", dict: "object",
                _FrozenDict: "object", _RequestSchema: "object"}


def _value_type(value):
    if isinstance(value, (Decimal, WireFloat)):
        return "integer" if _integer(None, _exact_numbers(value)) else "number"
    if isinstance(value, float) and value.is_integer():
        return "integer"
    return _VALUE_TYPES[type(value)]


class _Expansion:
    """Compile a bounded graph once. Clones only read it during token probes."""

    # Keep ownership explicit. Materializing __dict__ to copy a cursor
    # slows subsequent attribute reads in the token probe loop on CPython.
    _SHARED = ("frozen", "resolver", "root", "lazy_intersections", "root_validator", "impossible", "empty")
    _MAPS = ("nodes", "allowed", "targets", "scoped", "scopes", "node_bases",
             "number_validators", "keys", "sources", "property_rules", "combinations", "members")
    __slots__ = _SHARED + _MAPS + ("budget", "active", "intersection_lock")

    def __init__(self, root, *, frozen: bool = False):
        self.frozen = frozen
        self.resolver = Registry().resolver_with_root(DRAFT202012.create_resource(root))
        self.budget = _Budget()
        self.nodes = {}
        self.allowed = {}
        self.active = set()
        self.targets = {}
        self.scoped = {}
        self.scopes = {}
        self.node_bases = {}
        self.root = root
        self.number_validators = {}
        self.keys = {}
        self.sources = {}
        self.property_rules = {}
        self.lazy_intersections = False
        self.intersection_lock = threading.RLock()
        self.root_validator = getattr(root, "validator", None)
        self.combinations = {}
        self.members = {}
        self.impossible = _FrozenDict(type=_FrozenList()) if frozen else {"type": []}
        self.empty = _EMPTY if frozen else {}
        self.schema_key(self.empty)
        self.schema_key(self.impossible)

    def for_cursor(self):
        """Fork only the maps a lazy property intersection can extend.

        Keep the compiled nodes, resolver and initial cost. Choices get
        independent budgets, while probes of one choice share its memoized
        intersections and cannot repeatedly spend the same work.
        """
        if not self.lazy_intersections:
            return self
        graph = _Expansion.__new__(_Expansion)
        for name in self._SHARED:
            setattr(graph, name, getattr(self, name))
        for name in self._MAPS:
            setattr(graph, name, getattr(self, name).copy())
        graph.budget = _Budget()
        graph.budget.remaining = self.budget.remaining
        graph.active = set()
        graph.intersection_lock = threading.RLock()
        return graph

    def _wrap_node(self, node):
        return _freeze(node) if self.frozen else node

    def valid_number(self, value, schema):
        with self.intersection_lock:
            validator = self.number_validators.get(id(schema))
            if validator is None:
                source = self.sources.get(id(schema), schema)
                if self.root_validator is None:
                    self.root_validator = _exact_validator(self.root, self.root)
                validator = self.root_validator
                if source is not self.root:
                    child = _exact_numbers(source)
                    resolver = validator._resolver.in_subresource(DRAFT202012.create_resource(child))
                    validator = validator.evolve(schema=child, _resolver=resolver)
                self.number_validators[id(schema)] = validator
        token = _evaluation.set(_Evaluation())
        try:
            return validator.is_valid(value)
        except (Unresolvable, TypeError, ValueError, ArithmeticError, RecursionError):
            return False
        finally:
            _evaluation.reset(token)

    def scoped_schema(self, schema, resolver):
        # Intern a shallow copy per resource. Merges can then retain child
        # edges from different bases, even for shared Python schema objects.
        if not isinstance(schema, dict) or not schema or resolver._base_uri == self.resolver._base_uri:
            return schema
        key = (id(schema), resolver._base_uri)
        if key not in self.scoped:
            self.budget.spend()
            copy = _FrozenDict(schema) if self.frozen else dict(schema)
            self.scoped[key] = (schema, copy)
            self.scopes[id(copy)] = resolver
        return self.scoped[key][1]

    def bind_children(self, schema, resolver):
        def bind(child):
            if not isinstance(child, dict):
                return child
            return self.scoped_schema(child, resolver.in_subresource(DRAFT202012.create_resource(child)))

        if resolver is self.resolver:
            # Only edges followed by the DFA need rebinding. In particular,
            # never rescan the whole $defs namespace for each local lookup.
            children = [schema.get("items"), schema.get("additionalProperties")]
            for key in ("properties", "patternProperties"):
                children.extend(schema.get(key, {}).values())
            for key in ("allOf", "anyOf", "oneOf", "prefixItems"):
                children.extend(schema.get(key, ()))
            if not any(isinstance(c, dict) and "$id" in c for c in children):
                return schema
        node = dict(schema)
        for key in ("properties", "patternProperties"):
            if key in node:
                node[key] = {k: bind(v) for k, v in node[key].items()}
        for key in ("allOf", "anyOf", "oneOf", "prefixItems"):
            if key in node:
                node[key] = [bind(v) for v in node[key]]
        for key in ("additionalProperties", "items"):
            if key in node:
                node[key] = bind(node[key])
        return self._wrap_node(node)

    def compile(self, schema):
        if schema is not self.root and isinstance(schema, dict):
            schema = self.scoped_schema(schema, self.resolver.in_subresource(DRAFT202012.create_resource(schema)))
        # Property and item edges consume a value. Visit them after unwinding
        # the current path so a recursive object can point back to itself.
        pending = [schema]
        seen = set()
        while pending:
            raw = pending.pop()
            if id(raw) in seen:
                continue
            seen.add(id(raw))
            node = self.resolve(raw)
            self.types(node)
            self.schema_key(node)
            if node.get("patternProperties") or id(node) in self.property_rules:
                self.lazy_intersections = True
            props = node.get("properties") or {}
            self.budget.spend(len(props) + len(node.get("patternProperties", {}))
                              + len(node.get("prefixItems", ())))
            pending.extend(props.values())
            pending.extend((node.get("patternProperties") or {}).values())
            pending.extend(node.get("prefixItems") or [])
            for key in ("items", "additionalProperties"):
                if key in node:
                    pending.append(node[key])
        return self.resolve(schema)

    def schema_key(self, node):
        key = id(node)
        if key not in self.keys:
            self.keys[key] = self.node_bases.get(key), _fingerprint(self.sources.get(key, node))
        return self.keys[key]

    def resolve(self, schema):
        if schema is False:
            return self.impossible
        if not isinstance(schema, dict) or not schema:
            return self.empty
        key = id(schema)
        if key in self.nodes:
            return self.nodes[key][1]
        if key in self.active:
            return self.impossible
        if len(self.active) >= _MAX_DEPTH:
            raise ValueError(_COMPLEXITY)
        self.budget.spend()
        self.active.add(key)
        try:
            node = self.expand(schema)
            # Retain synthetic nodes as well so Python cannot recycle ids.
            self.nodes[key] = (schema, node)
            if node is not self.impossible and node is not self.empty:
                self.sources.setdefault(id(node), schema)
            self.node_bases.setdefault(id(node), self.scopes.get(key, self.resolver)._base_uri)
            return node
        finally:
            self.active.remove(key)

    def expand(self, schema):
        resolver = self.scopes.get(id(schema), self.resolver)
        # Synthetic intersections already carry bound child edges.
        if id(schema) not in self.members:
            schema = self.bind_children(schema, resolver)
        if "$ref" in schema:
            ref = schema["$ref"]
            key = (resolver._base_uri, ref)
            if key not in self.targets:
                try:
                    resolved = resolver.lookup(ref)
                    self.targets[key] = self.scoped_schema(resolved.contents, resolved.resolver)
                except (Unresolvable, ValueError, TypeError, IndexError):
                    return self.impossible
            target = self.targets[key]
            siblings = {k: v for k, v in schema.items() if k != "$ref"}
            if not siblings:
                return self.resolve(target)
            schema = self._wrap_node({**siblings, "allOf": [target, *siblings.get("allOf", [])]})
        if schema.get("allOf"):
            return self.merge(schema)
        return schema

    def combine(self, left, right):
        # Defer intersecting child properties until the next value. Intern
        # repeated intersections, including recursive pairs of properties.
        if left is False or right is False:
            return False
        if left is True or left == {}:
            return right
        if right is True or right == {} or left is right:
            return left
        parts = (*self.members.get(id(left), (left,)), *self.members.get(id(right), (right,)))
        unique = {id(part): part for part in parts}
        key = tuple(unique)
        if key not in self.combinations:
            self.budget.spend(len(parts))
            node = self._wrap_node({"allOf": list(unique.values())})
            self.combinations[key] = node
            self.members[id(node)] = node["allOf"]
        return self.combinations[key]

    def types(self, sch):
        key = id(sch)
        if key in self.active:
            return frozenset()
        if key in self.allowed:
            return self.allowed[key][1]
        if len(self.active) >= _MAX_DEPTH:
            raise ValueError(_COMPLEXITY)
        self.active.add(key)
        try:
            allowed = frozenset(self.infer_types(sch))
            self.allowed[key] = (sch, allowed)
            return allowed
        finally:
            self.active.remove(key)

    def infer_types(self, sch):
        allowed = set(_JSON_TYPES)
        if "type" in sch:
            allowed &= _type_set(sch["type"])
        # Object keywords such as properties constrain only values that are objects.
        if "const" in sch:
            allowed &= {_value_type(sch["const"])}
        if "enum" in sch:
            allowed &= {_value_type(v) for v in sch["enum"]}
        # Alternatives form a union within each keyword. Sibling keywords must
        # all hold. Exact oneOf cardinality needs the complete value.
        for key in ("anyOf", "oneOf"):
            if key in sch:
                self.budget.spend(len(sch[key]))
                alternatives = set()
                for sub in sch[key]:
                    alternatives.update(self.types(self.resolve(sub)))
                allowed &= alternatives
        return allowed

    def merge(self, schema):
        parts = schema.get("allOf", [])
        if not parts:
            return schema
        merged: dict[str, Any] = {k: v for k, v in schema.items() if k != "allOf"}
        if "patternProperties" in merged:
            merged["patternProperties"] = dict(merged["patternProperties"])
        # Keep branch-local fallbacks. A property matched in one branch may
        # still be additional (even forbidden) in a different branch.
        rules = {}
        if schema.keys() & {"properties", "patternProperties", "additionalProperties"}:
            rules[id(schema)] = schema
        allowed_types = self.infer_types(merged)
        props: dict[str, Any] = dict(merged.get("properties") or {})
        req: list[str] = list(merged.get("required") or [])
        req_seen = set(req)
        addl = merged.get("additionalProperties", True)
        self.budget.spend(len(parts))
        for raw_sub in parts:
            sub = self.resolve(raw_sub)
            allowed_types &= self.types(sub)
            if sub.keys() & {"properties", "patternProperties", "additionalProperties"}:
                rules.update(self.property_rules.get(id(sub), {id(sub): sub}))
            self.budget.spend(len(sub.get("properties") or {}) + len(sub.get("required") or []))
            if "properties" in sub and isinstance(sub["properties"], dict):
                for k, v in sub["properties"].items():
                    if k in props:
                        props[k] = self.combine(props[k], v)
                    else:
                        props[k] = v
            for r in sub.get("required") or []:
                if r not in req_seen:
                    req.append(r)
                    req_seen.add(r)
            addl = self.combine(addl, sub.get("additionalProperties", True))
            if "patternProperties" in sub:
                self.budget.spend(len(sub["patternProperties"]))
                patterns = merged.setdefault("patternProperties", {})
                for pattern, value in sub["patternProperties"].items():
                    patterns[pattern] = self.combine(patterns.get(pattern, True), value)
            if "items" in sub or "prefixItems" in sub:
                left, right = merged.get("prefixItems", ()), sub.get("prefixItems", ())
                lt, rt = merged.get("items", True), sub.get("items", True)
                size = max(len(left), len(right))
                self.budget.spend(size)
                merged["prefixItems"] = [self.combine(left[i] if i < len(left) else lt,
                                                       right[i] if i < len(right) else rt)
                                         for i in range(size)]
                merged["items"] = self.combine(lt, rt)
            for k in ("minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties"):
                if k in sub:
                    choose = max if k.startswith("min") else min
                    merged[k] = choose(merged.get(k, sub[k]), sub[k])
            for k in ("const", "enum", "anyOf", "oneOf"):
                if k in sub and k not in merged:
                    merged[k] = sub[k]
        if allowed_types != _JSON_TYPES:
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
        merged = self._wrap_node(merged)
        if rules:
            self.property_rules[id(merged)] = rules
        self.allowed[id(merged)] = (merged, frozenset(allowed_types))
        return merged


def _resolve_ref(schema, root):
    """Standalone entry point for the tool grammar."""
    graph = _Expansion(root)
    node = graph.compile(schema)
    if "anyOf" in node or "oneOf" in node:
        # A local reference or const inside a nullable union can declare a
        # raw string without a top-level type. Reuse the bounded expansion's
        # inference so the tool parser needn't recursively follow references.
        types = graph.types(node)
        if "string" in types and types <= {"string", "null"}:
            return dict(node, type=sorted(types))
    return node


def _json_program(cached, schema, root=None):
    root_obj = root or schema or (_EMPTY if cached else {})
    graph = _Expansion(root_obj, frozen=cached)
    try:
        compiled = graph.compile(schema)
        root_key = graph.schema_key(root_obj)[1]
    except RecursionError as exc:
        raise ValueError(_COMPLEXITY) from exc
    return root_obj, compiled, graph, root_key


_WS = frozenset(" \t\r\n")
_DIGITS = frozenset("0123456789")
_NUMBER_END = frozenset(("num_zero", "num_int", "num_frac", "num_exp"))
_NUMBER_STEPS = {
    "num_sign": (("0", "num_zero"), ("123456789", "num_int")),
    "num_zero": ((".", "num_dot"), ("eE", "num_e")),
    "num_int": ((_DIGITS, "num_int"), (".", "num_dot"), ("eE", "num_e")),
    "num_dot": ((_DIGITS, "num_frac"),),
    "num_frac": ((_DIGITS, "num_frac"), ("eE", "num_e")),
    "num_e": (("+-", "num_esign"), (_DIGITS, "num_exp")),
    "num_esign": ((_DIGITS, "num_exp"),),
    "num_exp": ((_DIGITS, "num_exp"),),
}
_HEX = frozenset("0123456789abcdefABCDEF")
_ESCAPES = frozenset('"\\/bfnrtu')


@dataclass(frozen=True)
class _Frame:
    kind: str  # "obj" | "arr"
    schema: dict
    expect: str  # obj: "key_or_end"|"key"|"colon"|"val"|"comma_or_end"; arr: "val_or_end"|"val"|"comma_or_end"
    cur_key: str = ""
    seen_keys: frozenset[str] = frozenset()
    index: int = 0
    open_keys: bool | None = None


def _fingerprint(schema: dict) -> bytes:
    # ASCII JSON escapes spell a supplementary character and two explicit
    # surrogate code points identically. Draft's uniqueItems distinguishes them.
    canonical = exact_dumps(schema, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8", "surrogatepass")).digest()


class JsonSchemaDFA:
    """Character-by-character incremental JSON + JSON-Schema state machine.

    Masks syntax, property and item constraints, string bounds and scalar values.
    Full composition (including oneOf cardinality), patterns on string values and
    whole-container constraints still require final Draft 2020-12 validation.
    """

    def __init__(self, schema: dict | None = None, root: dict | None = None, *, _embedded=None):
        template = getattr(schema, "template", None)
        if _embedded is None and template is not None and root is None:
            self.__dict__.update(template.for_choice().__dict__)
            return
        if _embedded is None:
            program = _init_grammar(self, "json", (schema, root), _json_program)
        else:
            # A tool parameter belongs to the enclosing grammar and profile.
            self._grammar_id = self._profile = None
            program = _embedded
        self.root, self.schema, self._graph, self._root_key = program
        if self._graph.frozen and self._graph.lazy_intersections:
            self._graph = self._graph.for_cursor()
            self._graph.root_validator = getattr(schema, "validator", None)
        self.stack: list[_Frame] = []
        self.mode: str = "value"  # "value"|"string"|"str_esc"|"str_u1".."str_u4"|"num_sign"|"num_zero"|"num_int"|"num_dot"|"num_frac"|"num_e"|"num_esign"|"num_exp"|"lit"|"done"
        self.cur_schema: dict = self.schema
        self.str_buf: str = ""
        self.hex_buf = ""
        self.str_is_key: bool = False
        self.lit_target: str = ""
        self.lit_pos: int = 0
        self.num_is_int: bool = False
        self.number = ""
        self.number_schema = self.schema
        self.number_valid = None
        self.dead: bool = False
        self.pending = b""

    def cache_key(self) -> tuple:
        """Include the reference namespace as well as resolved/merged frame schemas."""
        def schema_key(schema):
            if schema is self.root:
                return self._root_key
            return self._graph.schema_key(schema)

        stack_key = tuple((f.kind, schema_key(f.schema), f.expect, f.seen_keys, f.cur_key, f.index)
                          for f in self.stack)
        return (
            self._root_key, self.pending,
            self.dead,
            self.mode,
            schema_key(self.cur_schema),
            self.str_is_key,
            self.str_buf,
            self.hex_buf,
            self.lit_target,
            self.lit_pos,
            self.num_is_int, self.number,
            stack_key,
        )

    def for_choice(self) -> "JsonSchemaDFA":
        cursor = self.clone()
        cursor._graph = self._graph.for_cursor()
        return cursor

    def clone(self) -> "JsonSchemaDFA":
        c = JsonSchemaDFA.__new__(JsonSchemaDFA)
        c._grammar_id = self._grammar_id
        c._profile = self._profile
        c.pending = self.pending
        c.root = self.root
        c._graph = self._graph
        c._root_key = self._root_key
        c.schema = self.schema
        c.stack = self.stack.copy()  # Frames and their seen-key sets are immutable.
        c.mode = self.mode
        c.cur_schema = self.cur_schema
        c.str_buf = self.str_buf
        c.hex_buf = self.hex_buf
        c.str_is_key = self.str_is_key
        c.lit_target = self.lit_target
        c.lit_pos = self.lit_pos
        c.num_is_int = self.num_is_int
        c.number = self.number
        c.number_schema = self.number_schema
        c.number_valid = self.number_valid
        c.dead = self.dead
        return c

    def _allowed_types(self, sch: dict) -> frozenset[str]:
        return self._graph.types(sch)

    def _string_starts(self):
        """Possible first characters in a constrained string, or None for open text."""
        if self.mode == "str_esc":
            return _ESCAPES
        if self.mode.startswith("str_u"):
            return _HEX
        if self.str_is_key:
            top = self.stack[-1]
            sch = top.schema
            if not top.open_keys:
                n = len(self.str_buf)
                return {'"', '\\'} | {k[n] for k in sch.get("properties") or ()
                                      if k not in top.seen_keys and len(k) > n and k.startswith(self.str_buf)}
        return None

    def _finish_value(self):
        if not self.stack:
            self.mode = "done"
            return
        top = self.stack[-1]
        self.stack[-1] = replace(top, expect="comma_or_end", index=top.index + (top.kind == "arr"))
        self.mode = "container"

    def _property(self, sch, name):
        rules = self._graph.property_rules.get(id(sch))
        if rules is None and not sch.get("patternProperties"):
            return self._graph.resolve(sch.get("properties", {}).get(name, sch.get("additionalProperties", True)))
        # Intersections for arbitrary keys are interned lazily across token probes.
        with self._graph.intersection_lock:
            result = True
            for branch in rules.values() if rules else (sch,):
                sub = branch.get("properties", {}).get(name)
                for pattern, rule in branch.get("patternProperties", {}).items():
                    if _matches(pattern, name):
                        sub = rule if sub is None else self._graph.combine(sub, rule)
                if sub is None:
                    sub = branch.get("additionalProperties", True)
                result = self._graph.combine(result, sub)
            node = self._graph.resolve(result)
            self._graph.types(node)
            self._graph.schema_key(node)
            return node

    def _open_keys(self, sch):
        """Whether to defer the name check until the closing quote."""
        if sch.get("maxProperties") == 0:
            return False
        return bool(self._allowed_types(self._graph.resolve(sch.get("additionalProperties", True)))) or any(
            self._allowed_types(self._graph.resolve(v)) for v in sch.get("patternProperties", {}).values())

    def _allowed_key_prefix(self, top, prefix, closed):
        sch, seen = top.schema, top.seen_keys
        if len(seen) >= sch.get("maxProperties", float("inf")):
            return False
        if closed:
            return prefix not in seen and bool(self._allowed_types(self._property(sch, prefix)))
        if top.open_keys:
            return True
        if prefix and 0xD800 <= ord(prefix[-1]) <= 0xDBFF:
            return True
        return any(k not in seen and k.startswith(prefix) and self._allowed_types(self._property(sch, k))
                   for k in sch.get("properties", {}))

    def plain_string(self):
        return (self.mode == "string" and not self.str_is_key and not self.pending
                and not self.cur_schema.keys() & {"const", "enum", "maxLength", "minLength"})

    def _valid_string(self, closed):
        sch, text = self.cur_schema, self.str_buf
        if len(text) > sch.get("maxLength", float("inf")) or (closed and len(text) < sch.get("minLength", 0)):
            return False
        if not closed and text and 0xD800 <= ord(text[-1]) <= 0xDBFF:
            return True
        def matches(s):
            return isinstance(s, str) and (s == text if closed else s.startswith(text))
        return (("const" not in sch or matches(sch["const"]))
                and ("enum" not in sch or any(map(matches, sch["enum"]))))

    def _append_string_char(self, ch):
        if self.plain_string():
            return True
        if (0xDC00 <= ord(ch) <= 0xDFFF and self.str_buf
                and 0xD800 <= ord(self.str_buf[-1]) <= 0xDBFF):
            high = ord(self.str_buf[-1]) - 0xD800
            self.str_buf = self.str_buf[:-1]
            ch = chr(0x10000 + (high << 10) + ord(ch) - 0xDC00)
        self.str_buf += ch
        if not self.str_is_key:
            self.dead = not self._valid_string(False)
            return not self.dead
        top = self.stack[-1]
        # The opening quote already checked maxProperties. Neither the
        # object schema nor the seen names can change before the key closes.
        if not top.open_keys and not self._allowed_key_prefix(top, self.str_buf, closed=False):
            self.dead = True
        return not self.dead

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
                    if not self._allowed_key_prefix(top, self.str_buf, closed=True):
                        self.dead = True
                        return False
                    self.stack[-1] = replace(top, cur_key=self.str_buf,
                                             seen_keys=top.seen_keys | {self.str_buf}, expect="colon")
                    self.mode = "container"
                else:
                    if not self._valid_string(True):
                        self.dead = True
                        return False
                    self._finish_value()
                self.str_buf = ""
                return True
            if ch == "\\":
                if not self.str_is_key and len(self.str_buf) >= self.cur_schema.get("maxLength", float("inf")):
                    if not self.str_buf or not 0xD800 <= ord(self.str_buf[-1]) <= 0xDBFF:
                        self.dead = True
                        return False
                self.mode = "str_esc"
                return True
            if ord(ch) < 0x20 or (0xD800 <= ord(ch) <= 0xDFFF):
                self.dead = True
                return False
            return self._append_string_char(ch)

        if self.mode == "str_esc":
            if ch not in _ESCAPES:
                self.dead = True
                return False
            if ch == "u":
                self.mode = "str_u1"
                return True
            self.mode = "string"
            return self._append_string_char(json.loads('"\\' + ch + '"'))

        if self.mode.startswith("str_u"):
            if ch not in _HEX:
                self.dead = True
                return False
            step = int(self.mode[-1])
            self.mode = "string" if step == 4 else f"str_u{step + 1}"
            if self.str_is_key or self.cur_schema.keys() & {"const", "enum", "maxLength", "minLength"}:
                self.hex_buf += ch
                if step == 4:
                    decoded = chr(int(self.hex_buf, 16))
                    self.hex_buf = ""
                    return self._append_string_char(decoded)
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
            for chars, mode in _NUMBER_STEPS[self.mode]:
                if ch in chars:
                    self.mode = mode
                    self.number += ch
                    self.number_valid = None
                    return True
            if (self.mode in _NUMBER_END and (ch in _WS or ch in ",]}")
                    and self._number_can_end()):
                self.number = ""
                self._finish_value()
                return self.feed_char(ch)
            self.dead = True
            return False

        if ch in _WS:
            return True

        if self.mode == "container":
            top = self.stack[-1]
            if top.kind == "obj":
                if top.expect in ("key_or_end", "comma_or_end") and ch == "}":
                    req = top.schema.get("required") or []
                    if len(top.seen_keys) < top.schema.get("minProperties", 0) or any(k not in top.seen_keys for k in req):
                        self.dead = True
                        return False
                    self.stack.pop()
                    self._finish_value()
                    return True
                if top.expect in ("key_or_end", "key") and ch == '"':
                    # Empty objects need no key rules. Resolving an intersection
                    # can spend part of this choice's schema expansion budget.
                    if top.open_keys is None:
                        top = self.stack[-1] = replace(top, open_keys=self._open_keys(top.schema))
                    if not self._allowed_key_prefix(top, "", False):
                        self.dead = True
                        return False
                    self.mode = "string"
                    self.str_is_key = True
                    self.str_buf = ""
                    return True
                if top.expect == "colon" and ch == ":":
                    self.cur_schema = self._property(top.schema, top.cur_key)
                    self.stack[-1] = replace(top, expect="val")
                    self.mode = "value"
                    return True
                if top.expect == "comma_or_end" and ch == ",":
                    if not self._allowed_key_prefix(top, "", False):
                        self.dead = True
                        return False
                    self.stack[-1] = replace(top, expect="key")
                    return True
                self.dead = True
                return False
            else:
                if top.expect in ("val_or_end", "comma_or_end") and ch == "]":
                    if top.index < top.schema.get("minItems", 0):
                        self.dead = True
                        return False
                    self.stack.pop()
                    self._finish_value()
                    return True
                if top.expect == "val_or_end" or (top.expect == "comma_or_end" and ch == ","):
                    prefix = top.schema.get("prefixItems", ())
                    item = prefix[top.index] if top.index < len(prefix) else top.schema.get("items", True)
                    self.cur_schema = self._graph.resolve(item)
                    if top.index >= top.schema.get("maxItems", float("inf")) or not self._allowed_types(self.cur_schema):
                        self.dead = True
                        return False
                    self.mode = "value"
                    if top.expect == "val_or_end":
                        return self.feed_char(ch)
                    self.stack[-1] = replace(top, expect="val")
                    return True
                self.dead = True
                return False

        # self.mode == "value"
        if ch in "[{" and len(self.stack) >= _MAX_DEPTH:
            self.dead = True
            return False
        allowed = self._allowed_types(self.cur_schema)
        if ch == "{" and "object" in allowed:
            self.stack.append(_Frame("obj", self.cur_schema, "key_or_end"))
            self.mode = "container"
            return True
        if ch == "[" and "array" in allowed:
            self.stack.append(_Frame("arr", self.cur_schema, "val_or_end"))
            self.mode = "container"
            return True
        if ch == '"' and "string" in allowed:
            self.mode = "string"
            self.str_is_key = False
            self.str_buf = ""
            return True
        if ch in ("t", "f") and "boolean" in allowed:
            value = ch == "t"
            if (("const" in self.cur_schema and self.cur_schema["const"] is not value)
                    or ("enum" in self.cur_schema and not any(v is value for v in self.cur_schema["enum"]))):
                self.dead = True
                return False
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
            self.number_valid = None
            self.number = ch
            self.number_schema = self.cur_schema if self.stack else self.number_schema
            if ch == "-":
                self.mode = "num_sign"
            elif ch == "0":
                self.mode = "num_zero"
            else:
                self.mode = "num_int"
            return True
        self.dead = True
        return False

    def feed(self, text: str | bytes) -> bool:
        if self.dead:
            return False
        tail = b""
        if self.pending or isinstance(text, bytes):
            raw = text if isinstance(text, bytes) else text.encode("utf8", "surrogatepass")
            raw = self.pending + raw
            try:
                text, used = codecs.utf_8_decode(raw, "strict", False)
            except UnicodeDecodeError:
                self.dead = True
                return False
            self.pending, tail = b"", raw[used:]
        for ch in text:
            if not self.feed_char(ch):
                return False
        if tail:
            return self._feed_tail(tail)
        return not self.dead

    def _feed_tail(self, tail):
        """Save the incomplete code point left by strict UTF-8 decoding."""
        self.pending = tail
        self.dead = not self._pending_allowed()
        return not self.dead

    def _pending_allowed(self):
        if self.mode != "string":
            return False
        if self.str_is_key:
            top = self.stack[-1]
            if top.open_keys:
                return True
            candidates = (k for k in top.schema.get("properties", {})
                          if k not in top.seen_keys and self._allowed_types(self._property(top.schema, k)))
        else:
            if len(self.str_buf) >= self.cur_schema.get("maxLength", float("inf")):
                return False
            if "const" in self.cur_schema:
                candidates = [self.cur_schema["const"]]
            elif "enum" in self.cur_schema:
                candidates = self.cur_schema["enum"]
            else:
                return True
        prefix = self.str_buf.encode("utf8", "surrogatepass") + self.pending
        return any(isinstance(k, str) and k.encode("utf8", "surrogatepass").startswith(prefix) for k in candidates)

    def _number_can_end(self):
        if not self.number:
            return True
        if self.number_valid is not None:
            return self.number_valid
        try:
            value = Decimal(self.number)
        except ArithmeticError:
            return False
        if self.num_is_int and value != value.to_integral_value():
            return False
        if self.number_schema is None or self.number_schema is self._graph.empty:
            return True
        # Token probes clone this result until another digit changes it.
        self.number_valid = self._graph.valid_number(value, self.number_schema)
        return self.number_valid

    def can_extend(self):
        return not self.dead and self.mode != "done"

    def is_complete(self) -> bool:
        if self.dead:
            return False
        if self.mode == "done":
            return True
        return (not self.stack and self.mode in _NUMBER_END
                and self._number_can_end())

    def accepts_token(self, tok_str: str | bytes) -> bool:
        # A probe does not have to retain the name. Only a boundary token
        # can finish an open key or require escape or UTF-8 handling.
        if (self.mode == "string" and self.str_is_key and self.stack[-1].open_keys
                and not self.pending and isinstance(tok_str, str) and not _JSON_BOUNDARY.search(tok_str)):
            return not self.dead
        return self.clone().feed(tok_str)

    def _next_forced_chunk(self) -> str:
        """Return the next uniquely-determined JSON syntax/key/const chunk, or '' if branching."""
        if self.dead or self.pending or self.mode == "done":
            return ""
        if self.mode == "lit":
            return self.lit_target[self.lit_pos:]
        if self.mode == "string" and self.str_is_key:
            top = self.stack[-1]
            sch = top.schema
            if sch.get("additionalProperties", True) is False and not sch.get("patternProperties"):
                props = sch.get("properties") or {}
                cands = [k for k in props if k not in top.seen_keys and k.startswith(self.str_buf)]
                if len(cands) == 1:
                    return json.dumps(cands[0][len(self.str_buf):])[1:]
                if len(cands) > 1:
                    lcp = cands[0]
                    for k in cands[1:]:
                        i = 0
                        lim = min(len(lcp), len(k))
                        while i < lim and lcp[i] == k[i]:
                            i += 1
                        lcp = lcp[:i]
                    if len(lcp) > len(self.str_buf):
                        return json.dumps(lcp[len(self.str_buf):])[1:-1]
            return ""
        if self.mode == "value":
            sch = self.cur_schema
            if "const" in sch:
                return exact_dumps(sch["const"])
            if "enum" in sch and len(sch["enum"]) == 1:
                return exact_dumps(sch["enum"][0])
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
                sch = top.schema
                addl = sch.get("patternProperties") or sch.get("additionalProperties", True)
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
        if self.dead or self.pending or self.mode == "done":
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


class MaskIds(list):
    """Read-only after publication. Carries lazily packed wire encodings (OPMK/OPMB and raw u32)."""
    __slots__ = ("vocab_size", "wire", "_u32_bytes")

    def __init__(self, vocab_size: int = 0, iterable=()):
        super().__init__(iterable)
        self.vocab_size = vocab_size
        self.wire = None
        self._u32_bytes: bytes | None = None


_MaskIds = MaskIds


def pack_u32_ids(ids) -> bytes:
    """Pack uint32 token IDs into little-endian wire bytes, reusing cached bytes on MaskIds."""
    if isinstance(ids, MaskIds):
        b = ids._u32_bytes
        if b is not None:
            return b
        n = len(ids)
        if not n:
            b = b""
        elif n == 1:
            b = struct.pack("<I", ids[0])
        elif _U32_NATIVE_LE:
            b = array("I", ids).tobytes()
        else:
            b = struct.pack(f"<{n}I", *ids)
        ids._u32_bytes = b
        return b
    n = len(ids)
    if not n:
        return b""
    if n == 1:
        return struct.pack("<I", ids[0])
    if _U32_NATIVE_LE:
        return array("I", ids).tobytes()
    return struct.pack(f"<{n}I", *ids)


_STRING_SPECIAL = _JSON_BOUNDARY


# Invert the ByteLevel alphabet used by HuggingFace BPE tokenizers.
_VISIBLE = [*range(33, 127), *range(161, 173), *range(174, 256)]
_BYTE_MAP = {chr(b): b for b in _VISIBLE}
_BYTE_MAP.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in _VISIBLE)})


def token_bytes(tok, tid, text, piece=None):
    """Recover split byte tokens. Complete Unicode tokens already round-trip."""
    if "\ufffd" not in text:
        return text.encode()
    if piece is None:
        source = getattr(tok, "full", tok)
        if hasattr(source, "id_to_token"):
            piece = source.id_to_token(tid)
        elif hasattr(source, "byte_piece"):
            piece = source.byte_piece(tid)
    if isinstance(piece, bytes):
        return piece
    if isinstance(piece, str):
        if re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", piece):
            return bytes([int(piece[3:5], 16)])
        if all(c in _BYTE_MAP for c in piece):
            raw = bytes(_BYTE_MAP[c] for c in piece)
            if raw.decode("utf8", "replace") == text:
                return raw
    # Some byte tokenizers expose only decode() with identity byte IDs.
    if piece is None and 128 <= tid < 256 and text == "\ufffd":
        try:
            if tok.decode([195, 169], skip_special_tokens=False) == "é":
                return bytes([tid])
        except (KeyError, IndexError):
            pass
    return text.encode()


class VocabMasker:
    """Computes allowed token IDs for any JsonSchemaDFA state over a HuggingFace Tokenizer."""

    # Bound both small states and wide lists (about 32 MiB of ID references).
    MAX_STATES = 256
    MAX_CACHED_IDS = 4 << 20

    def __init__(self, tok):
        self.tokenizer = tok  # keep the frontend's identity key alive
        self._states = OrderedDict()
        self._cached_ids = 0
        self._lock = threading.Lock()
        vocab = tok.get_vocab()
        self.size = max(vocab.values()) + 1 if vocab else 0
        self.id_to_str: list[str] = [""] * self.size
        self.by_first: dict[str, list[tuple[int, str]]] = {}
        self.fragments = {}
        for s, tid in vocab.items():
            dec = tok.decode([tid], skip_special_tokens=False)
            self.id_to_str[tid] = dec
            if "\ufffd" in dec:
                raw = token_bytes(tok, tid, dec, s)
                if raw != dec.encode():
                    self.fragments[tid] = raw
                    continue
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
        if type(dfa) is JsonSchemaDFA:
            prof = getattr(dfa, "_profile", None)
            started = perf_counter_ns() if prof else 0
            out, hit = self._allowed_ids(dfa, eos_ids, cache)
            if prof:
                prof.record(started, hit)
            return out
        return _mask_ids(self, dfa, eos_ids, cache)

    def _allowed_ids(self, dfa, eos_ids, cache):
        # JsonSchemaDFA uses per-masker bounded LRU when grammar cache is on.
        shared = type(dfa) is JsonSchemaDFA and getattr(dfa, "_grammar_id", None) is not None
        if shared:
            if self._tables is None:  # opt-in after masker construction
                self._prepare_tables()
            key = (dfa.cache_key(), tuple(eos_ids))
            with self._lock:
                cached = self._states.get(key)
                if cached is not None:
                    self._states.move_to_end(key)
                    return cached, True
        elif cache is not None:
            key = (dfa.cache_key(), tuple(eos_ids))
            cached = cache.get(key)
            if cached is not None:
                return cached, True

        out = MaskIds(self.size)
        complete = dfa.is_complete()
        if complete:
            out.extend(eos_ids)
        if not complete or (isinstance(dfa, JsonSchemaDFA) and dfa.can_extend()):
            is_json = isinstance(dfa, JsonSchemaDFA)
            if is_json:
                out.extend(t for t, raw in self.fragments.items() if dfa.accepts_token(raw))
            else:
                out.extend(t for t in self.fragments if dfa.accepts_token(self.id_to_str[t]))
            use_runs = False
            starts = None
            if is_json and getattr(dfa, "_grammar_id", None) is not None and not dfa.dead and self._tables is not None:
                if dfa.plain_string():
                    use_runs = True
                elif dfa.mode == "string" or dfa.mode.startswith("str_"):
                    if dfa.str_is_key and not dfa.pending:
                        starts = dfa._string_starts()
                        use_runs = starts is None
                    elif dfa.mode != "string":
                        starts = dfa._string_starts()
                else:
                    starts = _JSON_STARTS
            if use_runs:
                _scan_runs(self._tables[0], dfa, out)
            else:
                # Ordinary string contents cannot change state. Quotes, escapes and
                # invalid code points still need the full token transition.
                plain = is_json and dfa.plain_string()
                for ch, items in self.by_first.items():
                    if (starts is not None and ch not in starts) or not dfa.accepts_token(ch):
                        continue
                    for tid, s in items:
                        if len(s) == 1 or (plain and not _STRING_SPECIAL.search(s)) or dfa.accepts_token(s):
                            out.append(tid)
        if shared:
            # Scan outside the lock so unrelated lanes can hit the cache.
            with self._lock:
                if key in self._states:
                    self._states.move_to_end(key)
                    return self._states[key], False
                self._states[key] = out
                self._cached_ids += len(out)
                while len(self._states) > self.MAX_STATES or self._cached_ids > self.MAX_CACHED_IDS:
                    self._cached_ids -= len(self._states.popitem(last=False)[1])
            return out, False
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
        return {"type": "json_object", "schema": _RequestSchema(type="object")}
    if rtype == "json_schema":
        js = rf.get("json_schema")
        if isinstance(js, dict) and isinstance(js.get("schema"), dict):
            return {"type": "json_schema", "name": js.get("name", "response"),
                    "schema": _RequestSchema(js["schema"]), "strict": js.get("strict", False)}
    return None


def schema_system_hint(rf: dict) -> str:
    """Build a concise system instruction enforcing the requested JSON / JSON-Schema output."""
    if rf["type"] == "json_object":
        return "Respond ONLY with a valid JSON object. Do not include markdown fences or extra text."
    schema_txt = exact_dumps(rf["schema"])
    return (
        f"Respond ONLY with valid JSON conforming strictly to this JSON Schema ({rf.get('name', 'response')}): "
        f"{schema_txt}\nDo not include markdown fences or any text outside the JSON."
    )
