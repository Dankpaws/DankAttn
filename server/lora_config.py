"""Shared NemoChonk LoRA registration parsing, validation, and serialization.

Stdlib-only so CLI preflight, config resolution, and the HTTP server all enforce
identical slot numbering, alias rules, and FP32 scale constraints.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import struct
from typing import Iterable, Sequence

MAX_LORA_ADAPTERS = 15
_SPACE = " \t\n\r\f\v"
_SCALE_RE = re.compile(r"([+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+))(?:[eE][+-]?[0-9]+)?")


@dataclass(frozen=True)
class LoraEntry:
    name: str
    path: str
    scale: str | None = None  # Preserve original decimal spelling when supplied


def valid_lora_scale(text: str) -> bool:
    """Parse the same decimal syntax and FP32 range as the native loader."""
    match = _SCALE_RE.fullmatch(text)
    if not match:
        return False
    try:
        (value,) = struct.unpack("<f", struct.pack("<f", float(text)))
    except OverflowError:
        return False
    # A literal zero disables a slot. Underflow is a configuration error.
    return math.isfinite(value) and (value != 0 or not re.search("[1-9]", match[1]))


def parse_lora_entries(spec: str | None, model_id: str = "nemochonk") -> list[LoraEntry]:
    """Parse DANKATTN_NC_LORAS into ordered, validated LoraEntry objects."""
    if not spec:
        return []
    entries: list[LoraEntry] = []
    seen: set[str] = set()
    base = f"{model_id}-base"
    for index, item in enumerate(spec.split(","), 1):
        if index > MAX_LORA_ADAPTERS:
            raise ValueError("DANKATTN_NC_LORAS supports at most 15 adapters")
        alias, eq, path = item.partition("=")
        if not eq:
            alias, path = f"lora{index}", item
        alias, path = alias.strip(_SPACE), path.strip(_SPACE)
        scale: str | None = None
        if "@" in path:
            path, raw_scale = path.rsplit("@", 1)
            scale = raw_scale.strip(_SPACE)
            if not valid_lora_scale(scale):
                raise ValueError(f"invalid DANKATTN_NC_LORAS scale at slot {index}")
        path = path.strip(_SPACE)
        if not alias or not path:
            raise ValueError(f"empty DANKATTN_NC_LORAS alias or path at slot {index}")
        if alias in seen or alias in (base, model_id):
            raise ValueError(f"duplicate or reserved DANKATTN_NC_LORAS alias {alias!r}")
        seen.add(alias)
        entries.append(LoraEntry(name=alias, path=path, scale=scale))
    return entries


def lora_slots(spec: str | None, model_id: str) -> dict[str, int]:
    """Mirror the engine's positional slots. Never drop a bad entry and renumber the rest."""
    entries = parse_lora_entries(spec, model_id=model_id)
    if not entries:
        return {}
    slots = {entry.name: idx for idx, entry in enumerate(entries, 1)}
    slots[f"{model_id}-base"] = 0
    return slots


def validate_lora_entries(
    entries: Sequence[LoraEntry],
    model_id: str = "nemochonk",
    *,
    check_paths: bool = False,
) -> list[str]:
    """Validate structured LoraEntry objects; return list of error strings."""
    errors: list[str] = []
    if len(entries) > MAX_LORA_ADAPTERS:
        errors.append(f"loras supports at most {MAX_LORA_ADAPTERS} adapters (got {len(entries)})")
        return errors
    seen: set[str] = set()
    base = f"{model_id}-base"
    for index, entry in enumerate(entries, 1):
        name = entry.name.strip(_SPACE)
        path = entry.path.strip(_SPACE)
        if not name:
            errors.append(f"loras[{index - 1}].name must be non-empty")
            continue
        if any(ch in name for ch in (",", "=", "@")):
            errors.append(f"loras[{index - 1}].name {name!r} cannot contain ',', '=' or '@'")
        if name in seen or name in (base, model_id):
            errors.append(f"loras[{index - 1}].name {name!r} is duplicate or reserved")
        seen.add(name)
        if not path:
            errors.append(f"loras[{index - 1}].path must be non-empty")
        elif any(ch in path for ch in (",", "@")):
            errors.append(f"loras[{index - 1}].path {path!r} cannot contain ',' or '@'")
        elif check_paths and not Path(path).expanduser().exists():
            errors.append(f"loras[{index - 1}].path does not exist: {path}")
        if entry.scale is not None:
            if not valid_lora_scale(entry.scale):
                errors.append(f"loras[{index - 1}].scale {entry.scale!r} is not a valid FP32 scale")
    return errors


def serialize_loras(entries: Iterable[LoraEntry]) -> str:
    """Serialize ordered LoraEntry objects into DANKATTN_NC_LORAS wire syntax."""
    parts: list[str] = []
    for entry in entries:
        item = f"{entry.name}={entry.path}"
        if entry.scale is not None:
            item += f"@{entry.scale}"
        parts.append(item)
    return ",".join(parts)
