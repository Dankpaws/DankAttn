"""CLI helper for `dankattn config`, `dankattn cache`, launch resolution, and doctor checks.

Stdlib-only entrypoint invoked by `bin/dankattn`.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import sys
from typing import Sequence

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from cache_manage import format_cache_status, inspect_nemochonk_cache, prune_legacy_v1, prune_plaintext_v2
from config import (
    ConfigError,
    build_launch_plan,
    default_config_path,
    discover_config_path,
    load_and_validate_toml,
    resolve_config,
)
from config_import import format_import_preview, import_env_to_toml, write_toml_atomically
from effective_config import format_config_show
from lora_config import validate_lora_entries


def _cmd_config_show(args: argparse.Namespace) -> int:
    cli: dict[str, object] = {}
    if args.cap is not None:
        cli["cap"] = args.cap
    if args.port is not None:
        cli["port"] = args.port
    if args.lanes is not None:
        cli["lanes"] = args.lanes
    if args.profile is not None:
        cli["profile"] = args.profile
    resolved = resolve_config(
        model=args.model,
        cli=cli,
        config_path=args.config,
        no_config=args.no_config,
    )
    print(format_config_show(resolved, overrides_only=args.overrides, as_json=args.json))
    return 0


def _cmd_config_validate(args: argparse.Namespace) -> int:
    cfg = discover_config_path(explicit_path=args.config, no_config=False)
    if cfg is None:
        print("No dankattn.toml found (using automatic profiles).")
        return 0
    load_and_validate_toml(cfg)
    print(f"OK: {cfg}")
    return 0


def _cmd_config_import(args: argparse.Namespace) -> int:
    src = Path(args.env_file).expanduser()
    if not src.is_file():
        print(f"error: env file not found: {src}", file=sys.stderr)
        return 1
    dest = Path(args.dest).expanduser() if args.dest else default_config_path()
    result = import_env_to_toml(src, model=args.model, normalize_defaults=args.normalize_defaults)
    print(format_import_preview(result, dest))
    if not args.write:
        print("\nPreview only. Re-run with --write to save.")
        return 0 if not result.issues else 1
    if result.issues:
        print("\nerror: resolve parser issues before writing.", file=sys.stderr)
        return 1
    if result.launch_plan_diffs and not args.normalize_defaults:
        print("\nerror: refusing to write because effective launch plan differed.", file=sys.stderr)
        return 1
    backup = write_toml_atomically(dest, result.toml_text)
    print(f"\nWrote {dest}" + (f" (backup: {backup})" if backup else ""))
    return 0


def _cmd_cache(args: argparse.Namespace) -> int:
    resolved = resolve_config(model=args.model, config_path=args.config, no_config=args.no_config)
    kv_dir = resolved.settings.get("ssd_cache.dir")
    if kv_dir is None or not kv_dir.value:
        print(f"SSD cache is not configured for {resolved.model}.")
        return 0
    cache_root = Path(str(kv_dir.value))
    if args.cache_action == "status":
        print(format_cache_status(inspect_nemochonk_cache(cache_root)))
        return 0
    if not args.legacy and not args.plaintext:
        print("error: specify --legacy (v1 files) and/or --plaintext (pre-upgrade plaintext v2 dirs).", file=sys.stderr)
        return 2
    if not args.apply:
        stats = inspect_nemochonk_cache(cache_root)
        print(format_cache_status(stats))
        if (args.legacy and stats.v1_files) or (args.plaintext and stats.v2_plaintext_dirs):
            print("\nPreview only. Re-run with --apply to delete the selected cache files above.")
        return 0
    if args.legacy:
        stats, deleted, deleted_bytes = prune_legacy_v1(cache_root, apply=True)
        print(f"Deleted {deleted} legacy v1 file(s) ({deleted_bytes:,} bytes) from {stats.root}.")
    if args.plaintext:
        stats, deleted, deleted_bytes = prune_plaintext_v2(cache_root, apply=True)
        print(f"Deleted {deleted} plaintext v2 file(s) ({deleted_bytes:,} bytes) from {stats.root}.")
    return 0


def _cmd_emit_shell(args: argparse.Namespace) -> int:
    """Resolve config for `bin/dankattn` and emit shell-safe assignments."""
    cli: dict[str, object] = {}
    if args.pack:
        cli["pack"] = args.pack
    if args.port:
        cli["port"] = int(args.port)
    if args.cap:
        cli["cap"] = args.cap
    if args.lanes:
        cli["lanes"] = args.lanes
    if args.side_cap:
        cli["side_cap"] = int(args.side_cap)
    if args.idle_unload:
        cli["idle_unload"] = float(args.idle_unload)
    if args.profile:
        cli["profile"] = args.profile
    if args.no_spec:
        cli["no_spec"] = True
    if args.lora:
        cli["lora"] = args.lora
    if args.lora_mode:
        cli["lora_mode"] = args.lora_mode
    if args.kv_dir:
        cli["kv_dir"] = args.kv_dir
    if args.kv_disk_gib:
        cli["kv_disk_gib"] = int(args.kv_disk_gib)

    resolved = resolve_config(
        model=args.model,
        cli=cli,
        config_path=args.config,
        no_config=args.no_config,
        root=Path(args.root) if args.root else None,
    )
    plan = build_launch_plan(resolved, root=Path(args.root) if args.root else None)

    # Emit POSIX sh assignments for bin/dankattn
    print(f"RES_MODEL={shlex.quote(resolved.model)}")
    print(f"RES_PACK={shlex.quote(str(plan.pack_path))}")
    print(f"RES_PORT={shlex.quote(str(plan.port))}")
    print(f"RES_CAP={shlex.quote(str(plan.cap))}")
    print(f"RES_IDLE={shlex.quote(str(plan.idle_unload))}")
    print(f"RES_NO_SPEC={'1' if not resolved.settings['speculation'].value else '0'}")
    if resolved.config_path is not None:
        print(f"export _DANKATTN_CONFIG_PATH={shlex.quote(str(resolved.config_path))}")
        toml_env_keys: list[str] = []
        for skey, ename in (
            ("pack", "NEMOCHONK_PACK"), ("port", "NEMOCHONK_PORT"), ("cap", "NEMOCHONK_CAP"),
            ("lanes", "DANKATTN_NC_LANES"), ("resume", "DANKATTN_NC_RESUME"),
            ("prefix_cache", "DANKATTN_NC_PREFIX"), ("adaptive", "DANKATTN_NC_ADAPTIVE"),
            ("loras", "DANKATTN_NC_LORAS"), ("lora_decode_only", "DANKATTN_NC_LORA_DECODE_ONLY"),
            ("ssd_cache.dir", "DANKATTN_NC_KV_DIR"), ("ssd_cache.disk_gib", "DANKATTN_NC_KV_DISK_GIB"),
            ("ssd_cache.min_tokens", "DANKATTN_NC_KV_MIN_TOKENS"), ("ssd_cache.codec", "DANKATTN_NC_KV_CODEC"),
            ("ssd_cache.encrypt", "DANKATTN_CACHE_ENCRYPT"),
        ):
            s = resolved.settings.get(skey)
            if s and s.source == "toml":
                toml_env_keys.append(ename)
        from config_schema import NC_INTERNAL_FIELDS
        for ikey, s in resolved.internal.items():
            if s.source == "toml" and ikey in NC_INTERNAL_FIELDS:
                toml_env_keys.append(NC_INTERNAL_FIELDS[ikey].env_var)
        for rk, s in resolved.raw_env.items():
            if s.source == "toml":
                toml_env_keys.append(rk)
        print(f"export _DANKATTN_TOML_ENV_KEYS={shlex.quote(','.join(sorted(set(toml_env_keys))))}")
    else:
        print("unset _DANKATTN_CONFIG_PATH _DANKATTN_TOML_ENV_KEYS")
    for k in sorted(plan.unset_env):
        print(f"unset {k}")
    for k, v in sorted(plan.engine_env.items()):
        print(f"export {k}={shlex.quote(v)}")
    return 0


def _cmd_doctor_config(args: argparse.Namespace) -> int:
    """Print configuration, LoRA preflight, and legacy cache diagnostics for `dankattn doctor`."""
    cfg = discover_config_path(explicit_path=args.config, no_config=args.no_config)
    print("Configuration:")
    if cfg is None:
        print("  File         : none (automatic profiles)")
        return 0
    try:
        load_and_validate_toml(cfg)
    except ConfigError as exc:
        print(f"  File         : {cfg} (INVALID)")
        print(f"  Error        : {exc}")
        return 1
    print(f"  File         : {cfg} (schema v1 OK)")
    resolved = resolve_config(model=args.model, config_path=cfg)
    print(f"  Model        : {resolved.model} ({resolved.profile_name})")
    if resolved.loras:
        errs = validate_lora_entries(resolved.loras, model_id=resolved.model_id, check_paths=True)
        if errs:
            print(f"  LoRA         : INVALID ({errs[0]})")
            return 1
        print(f"  LoRA         : {len(resolved.loras)} configured, paths readable")
    kv_dir = resolved.settings.get("ssd_cache.dir")
    enc_s = resolved.settings.get("ssd_cache.encrypt")
    enc_on = True if enc_s is None else bool(enc_s.value)
    if kv_dir and kv_dir.value:
        stats = inspect_nemochonk_cache(Path(str(kv_dir.value)))
        mode_txt = "encrypted (Keychain)" if enc_on else "plaintext (opt-out)"
        notes: list[str] = []
        if stats.v1_files:
            notes.append(f"{len(stats.v1_files)} legacy v1 file(s) reclaimable (`dankattn cache prune nemochonk --legacy`)")
        if enc_on and stats.v2_plaintext_dirs:
            notes.append(f"{len(stats.v2_plaintext_dirs)} pre-upgrade plaintext v2 dir(s) reclaimable (`dankattn cache prune nemochonk --plaintext`)")
        suffix = (" — " + "; ".join(notes)) if notes else ""
        print(f"  SSD cache    : {kv_dir.value} [{mode_txt}]{suffix}")
        if enc_on and sys.platform == "darwin" and not os.environ.get("DANKATTN_CACHE_KEY_HEX"):
            import subprocess
            try:
                r = subprocess.run(
                    ["security", "show-keychain-info"],
                    capture_output=True, text=True, timeout=2, check=False,
                )
                if r.returncode != 0:
                    print("  [warn] KEYCHAIN_LOCKED: macOS login keychain appears locked. "
                          "Unlock it (`security unlock-keychain`), set DANKATTN_CACHE_KEY_HEX, "
                          "or opt out in dankattn.toml (`ssd_cache.encrypt = false`).")
            except (OSError, subprocess.SubprocessError):
                pass
    for w in resolved.warnings:
        print(f"  [{w.level}] {w.code}: {w.message}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dankattn")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # dankattn config ...
    p_cfg = sub.add_parser("config")
    cfg_sub = p_cfg.add_subparsers(dest="cfg_action", required=True)

    p_show = cfg_sub.add_parser("show")
    p_show.add_argument("model", nargs="?", default=None)
    p_show.add_argument("--config", default=None)
    p_show.add_argument("--no-config", action="store_true")
    p_show.add_argument("--overrides", action="store_true")
    p_show.add_argument("--json", action="store_true")
    p_show.add_argument("--cap", default=None)
    p_show.add_argument("--port", type=int, default=None)
    p_show.add_argument("--lanes", default=None)
    p_show.add_argument("--profile", default=None)

    p_val = cfg_sub.add_parser("validate")
    p_val.add_argument("--config", default=None)

    p_imp = cfg_sub.add_parser("import")
    p_imp.add_argument("env_file")
    p_imp.add_argument("--model", default="nemochonk")
    p_imp.add_argument("--dest", default=None)
    p_imp.add_argument("--normalize-defaults", action="store_true")
    p_imp.add_argument("--write", action="store_true")

    # dankattn cache ...
    p_cache = sub.add_parser("cache")
    p_cache.add_argument("cache_action", choices=("status", "prune"))
    p_cache.add_argument("model", nargs="?", default="nemochonk")
    p_cache.add_argument("--config", default=None)
    p_cache.add_argument("--no-config", action="store_true")
    p_cache.add_argument("--legacy", action="store_true")
    p_cache.add_argument("--plaintext", action="store_true")
    p_cache.add_argument("--apply", action="store_true")

    # Internal launcher helper
    p_emit = sub.add_parser("emit-shell")
    p_emit.add_argument("model")
    p_emit.add_argument("--root", default=None)
    p_emit.add_argument("--config", default=None)
    p_emit.add_argument("--no-config", action="store_true")
    p_emit.add_argument("--pack", default=None)
    p_emit.add_argument("--port", default=None)
    p_emit.add_argument("--cap", default=None)
    p_emit.add_argument("--lanes", default=None)
    p_emit.add_argument("--side-cap", default=None)
    p_emit.add_argument("--idle-unload", default=None)
    p_emit.add_argument("--profile", default=None)
    p_emit.add_argument("--no-spec", action="store_true")
    p_emit.add_argument("--lora", action="append", default=[])
    p_emit.add_argument("--lora-mode", default=None)
    p_emit.add_argument("--kv-dir", default=None)
    p_emit.add_argument("--kv-disk-gib", default=None)

    # Doctor helper
    p_doc = sub.add_parser("doctor-config")
    p_doc.add_argument("model", nargs="?", default=None)
    p_doc.add_argument("--config", default=None)
    p_doc.add_argument("--no-config", action="store_true")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "config":
            if args.cfg_action == "show":
                return _cmd_config_show(args)
            if args.cfg_action == "validate":
                return _cmd_config_validate(args)
            if args.cfg_action == "import":
                return _cmd_config_import(args)
        if args.cmd == "cache":
            return _cmd_cache(args)
        if args.cmd == "emit-shell":
            return _cmd_emit_shell(args)
        if args.cmd == "doctor-config":
            return _cmd_doctor_config(args)
    except (ConfigError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
