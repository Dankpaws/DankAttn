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
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from jsonschema import Draft202012Validator, SchemaError, ValidationError, validators
from referencing import Registry
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT202012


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


def _exact_numbers(value):
    # Keep the wire schema and the caller's ordinary Python objects unchanged.
    if isinstance(value, float):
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


_Validator = validators.extend(
    Draft202012Validator,
    {"$ref": _validate_ref, "$dynamicRef": _validate_ref, "multipleOf": _multiple_of},
    type_checker=Draft202012Validator.TYPE_CHECKER.redefine("integer", _integer),
)


def _exact_validator(root, schema):
    exact = _exact_numbers(root)
    registry = Registry()
    resolver = registry.resolver_with_root(DRAFT202012.create_resource(exact))
    if schema is not root:
        exact = _exact_numbers(schema)
        resolver = resolver.in_subresource(DRAFT202012.create_resource(exact))
    return _Validator(exact, registry=registry, _resolver=_BoundedResolver(resolver))


def schema_validator(schema):
    """Check even references in branches that successful anyOf could skip."""
    try:
        budget = _Budget()
        registry = Registry()  # No remote retrieval.
        root = DRAFT202012.create_resource(schema)
        root_resolver = registry.resolver_with_root(root)
        pending = [(root, root_resolver)]
        while pending:
            resource, resolver = pending.pop()
            obj = resource.contents
            if isinstance(obj, bool):
                continue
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
        Draft202012Validator.check_schema(schema)
        validator = _exact_validator(schema, schema)
        if isinstance(schema, _RequestSchema):
            schema.validator = validator
        return validator
    except SchemaError as exc:
        raise ValueError(exc.message) from exc
    except RecursionError as exc:
        raise ValueError(_COMPLEXITY) from exc
    except (Unresolvable, TypeError, KeyError, IndexError, AttributeError) as exc:
        raise ValueError("invalid or unresolved schema reference") from exc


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
        token = _evaluation.set(_Evaluation())
        try:
            error = next(validator.iter_errors(_exact_numbers(val)), None)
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
                str: "string", list: "array", dict: "object"}


def _value_type(value):
    if isinstance(value, float) and value.is_integer():
        return "integer"
    return _VALUE_TYPES[type(value)]


class _Expansion:
    """Compile a bounded graph once. Clones only read it during token probes."""

    def __init__(self, root):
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
        self.number_validator = None
        self.combinations = {}
        self.members = {}
        self.impossible = {"type": []}
        self.empty = {}

    def valid_number(self, value, schema):
        if self.number_validator is None:
            self.number_validator = getattr(schema, "validator", None) or _exact_validator(self.root, schema)
        token = _evaluation.set(_Evaluation())
        try:
            return self.number_validator.is_valid(value)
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
            copy = dict(schema)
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
        return node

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
            schema = {**siblings, "allOf": [target, *siblings.get("allOf", [])]}
        if schema.get("allOf"):
            return self.merge(schema)
        return schema

    def combine(self, left, right):
        # Defer intersecting child properties until the next value. Intern
        # repeated intersections, including recursive pairs of properties.
        if left is right:
            return left
        parts = (*self.members.get(id(left), (left,)), *self.members.get(id(right), (right,)))
        self.budget.spend(len(parts))
        unique = {id(part): part for part in parts}
        key = tuple(unique)
        if key not in self.combinations:
            node = {"allOf": list(unique.values())}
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
        allowed_types = self.infer_types(merged)
        props: dict[str, Any] = dict(merged.get("properties") or {})
        req: list[str] = list(merged.get("required") or [])
        req_seen = set(req)
        addl = merged.get("additionalProperties", True)
        self.budget.spend(len(parts))
        for raw_sub in parts:
            sub = self.resolve(raw_sub)
            allowed_types &= self.types(sub)
            self.budget.spend(len(sub.get("properties") or {}) + len(sub.get("required") or []))
            if "properties" in sub and isinstance(sub["properties"], dict):
                for k, v in sub["properties"].items():
                    if k in props and isinstance(props[k], dict) and isinstance(v, dict):
                        props[k] = self.combine(props[k], v)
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
            if "patternProperties" in sub:
                self.budget.spend(len(sub["patternProperties"]))
                merged.setdefault("patternProperties", {}).update(sub["patternProperties"])
            for k in ("const", "enum", "prefixItems", "items", "minLength", "maxLength", "minItems", "maxItems", "anyOf", "oneOf"):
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
        self.allowed[id(merged)] = (merged, frozenset(allowed_types))
        return merged


def _resolve_ref(schema, root):
    """Standalone entry point for the tool grammar."""
    return _Expansion(root).compile(schema)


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


@dataclass
class _Frame:
    kind: str  # "obj" | "arr"
    schema: dict
    expect: str  # obj: "key_or_end"|"key"|"colon"|"val"|"comma_or_end"; arr: "val_or_end"|"val"|"comma_or_end"
    cur_key: str = ""
    seen_keys: set[str] = field(default_factory=set)
    index: int = 0

    def clone(self) -> "_Frame":
        return _Frame(self.kind, self.schema, self.expect, self.cur_key, set(self.seen_keys), self.index)


def _fingerprint(schema: dict) -> bytes:
    canonical = json.dumps(schema, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("ascii")).digest()


class JsonSchemaDFA:
    """Character-by-character incremental JSON + JSON-Schema state machine.

    Tracks exact JSON syntax plus object property names / required keys / value types so any
    candidate token string can be checked for prefix validity in microseconds without C deps.
    """

    def __init__(self, schema: dict | None = None, root: dict | None = None):
        self.root = root or schema or {}
        self._graph = _Expansion(self.root)
        try:
            self.schema = self._graph.compile(schema)
            self._root_key = _fingerprint(self.root)
        except RecursionError as exc:
            raise ValueError(_COMPLEXITY) from exc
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
        self.number_schema = schema
        self.number_valid = None
        self.dead: bool = False

    def cache_key(self) -> tuple:
        """Include the reference namespace as well as resolved/merged frame schemas."""
        def schema_key(schema):
            if schema is self.root:
                return self._root_key
            return self._graph.node_bases.get(id(schema)), _fingerprint(schema)

        need_str_buf = False
        if self.str_is_key and self.stack:
            top_sch = self.stack[-1].schema
            need_str_buf = (
                top_sch.get("additionalProperties", True) is False
                or bool(top_sch.get("patternProperties"))
                or bool(top_sch.get("properties"))
                or bool(top_sch.get("required"))
            )
        stack_key = []
        for f in self.stack:
            if f.kind == "obj":
                fsch = f.schema
                has_key_rules = (
                    fsch.get("additionalProperties", True) is False
                    or bool(fsch.get("required"))
                    or bool(fsch.get("patternProperties"))
                    or bool(fsch.get("properties"))
                )
                stack_key.append((
                    f.kind,
                    schema_key(f.schema),
                    f.expect,
                    frozenset(f.seen_keys) if has_key_rules else (),
                    f.cur_key if has_key_rules else "",
                ))
            else:
                stack_key.append((f.kind, schema_key(f.schema), f.expect, f.index, ""))
        return (
            self._root_key,
            self.dead,
            self.mode,
            schema_key(self.cur_schema),
            self.str_is_key,
            self.str_buf if need_str_buf else "",
            self.hex_buf,
            self.lit_target,
            self.lit_pos,
            self.num_is_int, self.number,
            tuple(stack_key),
        )

    def clone(self) -> "JsonSchemaDFA":
        c = JsonSchemaDFA.__new__(JsonSchemaDFA)
        c.root = self.root
        c._graph = self._graph
        c._root_key = self._root_key
        c.schema = self.schema
        c.stack = [f.clone() for f in self.stack]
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

    def _finish_value(self):
        if not self.stack:
            self.mode = "done"
            return
        top = self.stack[-1]
        if top.kind == "arr" and top.index < len(top.schema.get("prefixItems", ())):
            top.index += 1
        top.expect = "comma_or_end"
        self.mode = "container"

    def _allowed_key_prefix(self, sch: dict, seen: set[str], prefix: str, closed: bool) -> bool:
        addl = sch.get("additionalProperties", True)
        if addl is not False:
            return True
        props = sch.get("properties") or {}
        patterns = sch.get("patternProperties", {})
        if closed:
            return prefix not in seen and (prefix in props or any(re.search(p, prefix) for p in patterns))
        if patterns or (prefix and 0xD800 <= ord(prefix[-1]) <= 0xDBFF):
            return True
        return any(k not in seen and k.startswith(prefix) for k in props)

    def _append_key(self, ch):
        if not self.str_is_key:
            return True
        if (0xDC00 <= ord(ch) <= 0xDFFF and self.str_buf
                and 0xD800 <= ord(self.str_buf[-1]) <= 0xDBFF):
            high = ord(self.str_buf[-1]) - 0xD800
            self.str_buf = self.str_buf[:-1]
            ch = chr(0x10000 + (high << 10) + ord(ch) - 0xDC00)
        self.str_buf += ch
        top = self.stack[-1]
        if not self._allowed_key_prefix(top.schema, top.seen_keys, self.str_buf, closed=False):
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
                    if not self._allowed_key_prefix(top.schema, top.seen_keys, self.str_buf, closed=True):
                        self.dead = True
                        return False
                    top.cur_key = self.str_buf
                    top.seen_keys.add(self.str_buf)
                    top.expect = "colon"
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
            return self._append_key(ch)

        if self.mode == "str_esc":
            if ch not in _ESCAPES:
                self.dead = True
                return False
            if ch == "u":
                self.mode = "str_u1"
                return True
            self.mode = "string"
            return self._append_key(json.loads('"\\' + ch + '"'))

        if self.mode.startswith("str_u"):
            if ch not in _HEX:
                self.dead = True
                return False
            step = int(self.mode[-1])
            self.mode = "string" if step == 4 else f"str_u{step + 1}"
            if self.str_is_key:
                self.hex_buf += ch
                if step == 4:
                    decoded = chr(int(self.hex_buf, 16))
                    self.hex_buf = ""
                    return self._append_key(decoded)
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
                    if self.num_is_int or not self.stack:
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
                    if any(k not in top.seen_keys for k in req):
                        self.dead = True
                        return False
                    self.stack.pop()
                    self._finish_value()
                    return True
                if top.expect in ("key_or_end", "key") and ch == '"':
                    self.mode = "string"
                    self.str_is_key = True
                    self.str_buf = ""
                    return True
                if top.expect == "colon" and ch == ":":
                    props = top.schema.get("properties") or {}
                    addl = top.schema.get("additionalProperties", True)
                    sub = props.get(top.cur_key)
                    if sub is None:
                        patterns = top.schema.get("patternProperties", {})
                        sub = next((v for p, v in patterns.items() if re.search(p, top.cur_key)), addl)
                    self.cur_schema = self._graph.resolve(sub)
                    top.expect = "val"
                    self.mode = "value"
                    return True
                if top.expect == "comma_or_end" and ch == ",":
                    top.expect = "key"
                    return True
                self.dead = True
                return False
            else:
                if top.expect in ("val_or_end", "comma_or_end") and ch == "]":
                    self.stack.pop()
                    self._finish_value()
                    return True
                if top.expect == "val_or_end" or (top.expect == "comma_or_end" and ch == ","):
                    prefix = top.schema.get("prefixItems", ())
                    item = prefix[top.index] if top.index < len(prefix) else top.schema.get("items", True)
                    self.cur_schema = self._graph.resolve(item)
                    self.mode = "value"
                    if top.expect == "val_or_end":
                        return self.feed_char(ch)
                    top.expect = "val"
                    return True
                self.dead = True
                return False

        # self.mode == "value"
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
            self.number = ch if self.num_is_int or not self.stack else ""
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
        if self.stack or not self.number_schema:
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


class MaskIds(list):
    """Read-only after publication. The frontend attaches a rid-independent wire encoding."""
    __slots__ = ("vocab_size", "wire")

    def __init__(self, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size
        self.wire = None


_STRING_SPECIAL = re.compile(r'["\\\x00-\x1f\ud800-\udfff]')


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
        for s, tid in vocab.items():
            dec = tok.decode([tid], skip_special_tokens=False)
            self.id_to_str[tid] = dec
            if dec:
                self.by_first.setdefault(dec[0], []).append((tid, dec))

    def allowed_ids(
        self,
        dfa: JsonSchemaDFA,
        eos_ids: tuple[int, ...] = (),
        cache: dict[tuple, list[int]] | None = None,
    ) -> list[int]:
        # Other grammars may have request-local state keys.
        shared = type(dfa) is JsonSchemaDFA
        if shared or cache is not None:
            key = (dfa.cache_key(), tuple(eos_ids))
            if shared:
                with self._lock:
                    cached = self._states.get(key)
                    if cached is not None:
                        self._states.move_to_end(key)
                        return cached
            elif key in cache:
                return cache[key]

        out = MaskIds(self.size)
        complete = dfa.is_complete()
        if complete:
            out.extend(eos_ids)
        if not complete or (isinstance(dfa, JsonSchemaDFA) and dfa.can_extend()):
            # Ordinary string contents cannot change state. Quotes, escapes and
            # invalid code points still need the full token transition.
            plain = shared and dfa.mode == "string" and not dfa.str_is_key
            for ch, items in self.by_first.items():
                if not dfa.accepts_token(ch):
                    continue
                for tid, s in items:
                    if len(s) == 1 or (plain and not _STRING_SPECIAL.search(s)) or dfa.accepts_token(s):
                        out.append(tid)
        if shared:
            # Scan outside the lock so unrelated lanes can hit the cache.
            with self._lock:
                if key in self._states:
                    self._states.move_to_end(key)
                    return self._states[key]
                self._states[key] = out
                self._cached_ids += len(out)
                while len(self._states) > self.MAX_STATES or self._cached_ids > self.MAX_CACHED_IDS:
                    self._cached_ids -= len(self._states.popitem(last=False)[1])
            return out
        if cache is not None:
            if len(cache) >= 256:
                cache.clear()
            cache[key] = out
        return out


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
    schema_txt = json.dumps(rf["schema"], ensure_ascii=False, separators=(",", ":"))
    return (
        f"Respond ONLY with valid JSON conforming strictly to this JSON Schema ({rf.get('name', 'response')}): "
        f"{schema_txt}\nDo not include markdown fences or any text outside the JSON."
    )
