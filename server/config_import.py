"""Lossless `.env` -> `dankattn.toml` migration parser and atomic writer.

Stdlib-only. Never executes, sources, or evals the input `.env` file.
"""
from __future__ import annotations

from dataclasses import dataclass
import difflib
import os
from pathlib import Path
import re
import shlex
import shutil
import tempfile
from typing import Any, Mapping

from config import ConfigError, build_launch_plan, load_and_validate_toml, resolve_config
from config_schema import (
    DEAD_ENV_VARS,
    FORBIDDEN_TOML_ENV_VARS,
    NC_AUTO_REDUNDANT_DEFAULTS,
    NC_INTERNAL_BY_ENV,
)
from lora_config import parse_lora_entries

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_UNSUPPORTED_SHELL_RE = re.compile(r"(\$\(|`|\|\||&&|;\s*(if|for|while|case)\b)")
_VAR_EXP_RE = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")


@dataclass(frozen=True)
class ImportIssue:
    line: int
    message: str


@dataclass(frozen=True)
class ImportResult:
    source_path: Path
    toml_text: str
    assignments: dict[str, str]
    unsets: tuple[str, ...]
    external_vars: tuple[str, ...]
    dead_vars: tuple[str, ...]
    normalized_omitted: tuple[str, ...]
    issues: tuple[ImportIssue, ...]
    launch_plan_diffs: tuple[str, ...]


def _expand_vars(raw: str, known: Mapping[str, str], line: int, issues: list[ImportIssue]) -> str:
    def repl(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2)
        if name in known:
            return known[name]
        if name == "HOME":
            return str(Path.home())
        if name in os.environ:
            return os.environ[name]
        issues.append(ImportIssue(line, f"unresolved variable expansion '${name}'"))
        return match.group(0)

    return _VAR_EXP_RE.sub(repl, raw)


def parse_env_file(path: Path) -> tuple[dict[str, str], list[str], list[ImportIssue]]:
    """Parse a shell `.env` file without executing it."""
    assignments: dict[str, str] = {}
    unsets: list[str] = []
    issues: list[ImportIssue] = []

    text = path.read_text(encoding="utf-8")
    for lineno, raw_line in enumerate(text.splitlines(), 1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if _UNSUPPORTED_SHELL_RE.search(stripped):
            issues.append(ImportIssue(lineno, f"unsupported shell construct: {stripped}"))
            continue
        try:
            tokens = shlex.split(stripped, comments=True, posix=True)
        except ValueError as exc:
            issues.append(ImportIssue(lineno, f"shell quoting error: {exc}"))
            continue
        if not tokens:
            continue

        cmd = tokens[0]
        if cmd == "unset":
            for name in tokens[1:]:
                if not _IDENT_RE.match(name):
                    issues.append(ImportIssue(lineno, f"invalid unset identifier {name!r}"))
                    continue
                assignments.pop(name, None)
                if name not in unsets:
                    unsets.append(name)
            continue

        items = tokens[1:] if cmd == "export" else tokens
        for item in items:
            if "=" not in item:
                if cmd == "export" and _IDENT_RE.match(item):
                    continue
                issues.append(ImportIssue(lineno, f"expected KEY=VALUE assignment, got {item!r}"))
                continue
            key, val = item.split("=", 1)
            if not _IDENT_RE.match(key):
                issues.append(ImportIssue(lineno, f"invalid variable name {key!r}"))
                continue
            expanded = _expand_vars(val, assignments, lineno, issues)
            assignments[key] = expanded
            if key in unsets:
                unsets.remove(key)

    return assignments, unsets, issues


def _toml_str(val: str) -> str:
    escaped = val.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _toml_scalar(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return str(int(val)) if val.is_integer() else str(val)
    return _toml_str(str(val))


def _shorten_home(path_str: str) -> str:
    home = str(Path.home())
    if path_str == home:
        return "~"
    if path_str.startswith(home + "/"):
        return "~/" + path_str[len(home) + 1:]
    return path_str


def import_env_to_toml(
    env_path: Path,
    *,
    model: str = "nemochonk",
    normalize_defaults: bool = False,
) -> ImportResult:
    """Translate a `.env` file into validated `dankattn.toml` text and verify launch parity."""
    assignments, unsets, issues = parse_env_file(env_path)

    external_vars: list[str] = []
    dead_vars: list[str] = []
    normalized_omitted: list[str] = []

    model_lines: list[str] = []
    lora_blocks: list[str] = []
    ssd_lines: list[str] = []
    internal_lines: list[str] = []
    raw_env_lines: list[str] = []

    def is_redundant(key: str, val: str) -> str | None:
        if not normalize_defaults:
            return None
        info = NC_AUTO_REDUNDANT_DEFAULTS.get(key)
        if info and info[0] == val:
            return info[1]
        return None

    for key, val in assignments.items():
        if key in DEAD_ENV_VARS:
            dead_vars.append(key)
            continue
        if key in FORBIDDEN_TOML_ENV_VARS or key in ("NC_ROOT",):
            external_vars.append(key)
            continue

        reason = is_redundant(key, val)
        if reason is not None:
            normalized_omitted.append(f"{key}={val} ({reason})")
            continue

        if model == "nemochonk":
            if key == "NEMOCHONK_PACK":
                model_lines.append(f"pack = {_toml_str(_shorten_home(val))}")
            elif key == "NEMOCHONK_PORT":
                model_lines.append(f"port = {int(val)}")
            elif key == "NEMOCHONK_CAP":
                model_lines.append(f"cap = {int(val)}")
            elif key == "DANKATTN_NC_LANES":
                model_lines.append(f"lanes = {int(val)}")
            elif key == "DANKATTN_IDLE_UNLOAD":
                model_lines.append(f"idle_unload = {float(val)}")
            elif key == "DANKATTN_NC_RESUME":
                model_lines.append(f"resume = {_toml_scalar(val not in ('0', 'false', ''))}")
            elif key == "DANKATTN_NC_PREFIX":
                model_lines.append(f"prefix_cache = {_toml_scalar(val not in ('0', 'false', ''))}")
            elif key == "DANKATTN_NC_ADAPTIVE":
                model_lines.append(f"adaptive = {_toml_scalar(val not in ('0', 'false', ''))}")
            elif key == "DANKATTN_NC_LORA_DECODE_ONLY":
                model_lines.append(f"lora_decode_only = {_toml_scalar(val not in ('0', 'false', ''))}")
            elif key == "DANKATTN_NC_LORAS":
                entries = parse_lora_entries(val, model_id="nemochonk")
                for e in entries:
                    blk = [
                        f"[[models.{model}.loras]]",
                        f"name = {_toml_str(e.name)}",
                        f"path = {_toml_str(_shorten_home(e.path))}",
                    ]
                    if e.scale is not None:
                        blk.append(f"scale = {e.scale}")
                    lora_blocks.append("\n".join(blk))
            elif key == "DANKATTN_NC_KV_DIR":
                ssd_lines.append(f"dir = {_toml_str(_shorten_home(val))}")
            elif key == "DANKATTN_NC_KV_DISK_GIB":
                ssd_lines.append(f"disk_gib = {int(val)}")
            elif key == "DANKATTN_NC_KV_MIN_TOKENS":
                ssd_lines.append(f"min_tokens = {int(val)}")
            elif key == "DANKATTN_NC_KV_CODEC":
                ssd_lines.append(f"codec = {_toml_str(val)}")
            elif key == "DANKATTN_CACHE_ENCRYPT":
                enc_b = val.strip().lower() not in ("", "0", "false", "no", "off")
                ssd_lines.append(f"encrypt = {'true' if enc_b else 'false'}")
            elif key in NC_INTERNAL_BY_ENV:
                spec = NC_INTERNAL_BY_ENV[key]
                if spec.kind == "bool":
                    v = val.strip().lower() not in ("", "0", "false", "no", "off")
                elif spec.kind in ("int", "uint32"):
                    v = int(val)
                elif spec.kind == "float":
                    v = float(val)
                else:
                    v = val.lower()
                internal_lines.append(f"{spec.key} = {_toml_scalar(v)}")
            elif key.startswith(("DANKATTN_", "NEMOCHONK_")):
                raw_env_lines.append(f"{key} = {_toml_str(val)}")
            else:
                external_vars.append(key)
        else:
            if key.startswith(("DANKATTN_", "QWEN4_", "INK_", "HY4_", "E5_")):
                raw_env_lines.append(f"{key} = {_toml_str(val)}")
            else:
                external_vars.append(key)

    out: list[str] = [
        f"# Generated from {env_path.name} by `dankattn config import`",
        "version = 1",
        f'default_model = "{model}"',
        "",
        f"[models.{model}]",
    ]
    out.extend(model_lines)
    if normalized_omitted:
        out.append("")
        for note in normalized_omitted:
            out.append(f"# Omitted redundant default: {note}")
    if dead_vars:
        out.append("")
        for dk in dead_vars:
            out.append(f"# Omitted dead variable: {dk} ({DEAD_ENV_VARS[dk]})")

    if lora_blocks:
        out.append("")
        out.append("\n\n".join(lora_blocks))

    if ssd_lines:
        out.append("")
        out.append(f"[models.{model}.ssd_cache]")
        out.extend(ssd_lines)

    if internal_lines:
        out.append("")
        out.append(f"[models.{model}.internal]")
        out.extend(internal_lines)

    if raw_env_lines:
        out.append("")
        out.append(f"[models.{model}.env]")
        out.extend(raw_env_lines)

    toml_text = "\n".join(out) + "\n"

    # Verify effective launch-plan parity (env-only vs. generated TOML-only)
    diffs: list[str] = []
    if not issues:
        with tempfile.TemporaryDirectory() as td:
            tmp_toml = Path(td) / "dankattn.toml"
            tmp_toml.write_text(toml_text, encoding="utf-8")
            # Validate generated TOML strictly
            load_and_validate_toml(tmp_toml)
            env_plan = build_launch_plan(resolve_config(model=model, environ=assignments, no_config=True))
            toml_plan = build_launch_plan(resolve_config(model=model, environ={}, config_path=tmp_toml))
            if env_plan.port != toml_plan.port:
                diffs.append(f"port: env={env_plan.port} vs toml={toml_plan.port}")
            if env_plan.cap != toml_plan.cap:
                diffs.append(f"cap: env={env_plan.cap} vs toml={toml_plan.cap}")
            if env_plan.pack_path != toml_plan.pack_path:
                diffs.append(f"pack: env={env_plan.pack_path} vs toml={toml_plan.pack_path}")
            if env_plan.unset_env != toml_plan.unset_env:
                diffs.append(f"unset_env: env={sorted(env_plan.unset_env)} vs toml={sorted(toml_plan.unset_env)}")
            if not normalize_defaults:
                all_keys = sorted(set(env_plan.engine_env) | set(toml_plan.engine_env))
                for k in all_keys:
                    ev = env_plan.engine_env.get(k)
                    tv = toml_plan.engine_env.get(k)
                    if ev != tv:
                        diffs.append(f"engine_env[{k}]: env={ev!r} vs toml={tv!r}")

    return ImportResult(
        source_path=env_path,
        toml_text=toml_text,
        assignments=assignments,
        unsets=tuple(unsets),
        external_vars=tuple(external_vars),
        dead_vars=tuple(dead_vars),
        normalized_omitted=tuple(normalized_omitted),
        issues=tuple(issues),
        launch_plan_diffs=tuple(diffs),
    )


def write_toml_atomically(dest: Path, content: str) -> Path | None:
    """Validate, back up any existing file, and atomically write with 0600 perms."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(dest.parent, 0o700)
    except OSError:
        pass

    backup_path: Path | None = None
    fd, tmp_name = tempfile.mkstemp(prefix=".dankattn.toml.", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, 0o600)
        load_and_validate_toml(tmp_path)
        if dest.exists():
            backup_path = dest.with_suffix(".toml.bak")
            shutil.copy2(dest, backup_path)
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return backup_path


def format_import_preview(result: ImportResult, dest: Path) -> str:
    """Format a human-readable migration summary + unified diff."""
    lines = [
        f"Source       {result.source_path}",
        f"Destination  {dest}",
        "",
        f"Assignments parsed    {len(result.assignments)}",
        f"Unsets recorded       {len(result.unsets)}",
        f"External vars kept    {len(result.external_vars)}"
        + (f" ({', '.join(result.external_vars)})" if result.external_vars else ""),
        f"Dead vars omitted     {len(result.dead_vars)}"
        + (f" ({', '.join(result.dead_vars)})" if result.dead_vars else ""),
        f"Normalized defaults   {len(result.normalized_omitted)}",
        f"Parser issues         {len(result.issues)}",
        f"Effective launch diff {'none' if not result.launch_plan_diffs else str(len(result.launch_plan_diffs))}",
        "Original file         unchanged",
    ]
    if result.issues:
        lines.append("")
        lines.append("Issues (must resolve before --write):")
        for iss in result.issues:
            lines.append(f"  line {iss.line}: {iss.message}")
    if result.launch_plan_diffs:
        lines.append("")
        lines.append("Launch plan differences:")
        for d in result.launch_plan_diffs:
            lines.append(f"  - {d}")

    old_lines = dest.read_text(encoding="utf-8").splitlines(keepends=True) if dest.is_file() else []
    new_lines = result.toml_text.splitlines(keepends=True)
    diff = list(difflib.unified_diff(old_lines, new_lines, fromfile=str(dest), tofile=str(dest) + " (new)"))
    if diff:
        lines.append("")
        lines.extend(d.rstrip("\n") for d in diff)
    return "\n".join(lines)
