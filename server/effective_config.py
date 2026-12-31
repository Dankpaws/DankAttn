"""Effective-configuration startup banner, `config show`, and redacted `/v1/config`.

Stdlib-only. Never prints API keys, raw environment dumps, or full LoRA paths.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from config import ResolvedConfig


def _short_home(path: Path | None) -> str:
    if path is None:
        return "none (auto profile)"
    try:
        rel = path.relative_to(Path.home())
        return f"~/{rel}"
    except ValueError:
        return str(path)


def _fmt_idle(seconds: float) -> str:
    if seconds <= 0:
        return "off"
    if float(seconds).is_integer():
        return f"{int(seconds)}s"
    return f"{seconds:.1f}s"


def _override_counts(resolved: ResolvedConfig) -> tuple[int, int, int, int]:
    cli_n = sum(1 for s in resolved.settings.values() if s.source == "cli")
    env_n = sum(1 for s in resolved.settings.values() if s.source in ("env", "legacy_env"))
    toml_n = sum(1 for s in resolved.settings.values() if s.source == "toml")
    internal_n = (
        sum(1 for s in resolved.internal.values() if s.explicit)
        + sum(1 for s in resolved.raw_env.values() if s.explicit)
    )
    return cli_n, env_n, toml_n, internal_n


def format_startup_banner(
    resolved: ResolvedConfig,
    *,
    runtime_lanes: int | None = None,
) -> str:
    """Format the compact 6-8 line effective-configuration banner for stderr."""
    hw = resolved.hardware
    ram_txt = f"{hw.ram_gb} GiB" if hw.ram_gb > 0 else (hw.chip or "host")
    port = int(resolved.settings["port"].value)
    cap = int(resolved.settings["cap"].value)
    idle = float(resolved.settings["idle_unload"].value)
    lanes_req = resolved.settings["lanes"].value

    if runtime_lanes is not None:
        lanes_txt = f"{runtime_lanes} (auto)" if lanes_req == "auto" else f"{runtime_lanes}"
    else:
        lanes_txt = "auto" if lanes_req == "auto" else str(lanes_req)

    title_family = {
        "nemochonk": f"NemoChonk · {resolved.pack_variant}",
        "qwen": resolved.model,
    }.get(resolved.family, resolved.model)

    lines = [
        f"[dankattn] {title_family} · {ram_txt} · 127.0.0.1:{port}",
        f"  Config     {_short_home(resolved.config_path)} · profile={resolved.profile_name}",
        f"  Context    {cap:,} tokens · lanes={lanes_txt} · idle-unload={_fmt_idle(idle)}",
    ]

    spec_on = bool(resolved.settings["speculation"].value)
    if resolved.family == "nemochonk":
        mtp = resolved.internal.get("mtp_lmhead")
        mtp_txt = f"MTP {mtp.value}" if mtp else "MTP full"
        if not spec_on:
            lines.append("  Draft      off (--no-spec)")
        else:
            adapt = "on" if resolved.settings["adaptive"].value else "off"
            ovl = resolved.internal.get("overlap")
            ovl_txt = " · overlap=on" if (ovl and ovl.value) else ""
            ld = resolved.internal.get("lane_depth")
            ld_txt = f" · lane-depth={ld.value}" if ld else ""
            lines.append(f"  Draft      {mtp_txt} · adaptive={adapt}{ovl_txt}{ld_txt}")

        pref = "on" if resolved.settings["prefix_cache"].value else "off"
        ckpts = resolved.internal.get("ckpt_slots")
        ckpt_txt = f"checkpoints≤{ckpts.value}" if ckpts else "checkpoints=auto"
        ssd_dir = resolved.settings["ssd_cache.dir"].value
        if ssd_dir:
            gib = resolved.settings["ssd_cache.disk_gib"].value
            mtok = resolved.settings["ssd_cache.min_tokens"].value
            enc_s = resolved.settings.get("ssd_cache.encrypt")
            enc_txt = "encrypted" if (enc_s is None or enc_s.value) else "plaintext"
            ssd_txt = f"SSD requested={gib} GiB · min={mtok:,} · {enc_txt}"
        else:
            ssd_txt = "SSD off (RAM only)"
        lines.append(f"  Cache      prefix={pref} · {ckpt_txt} · {ssd_txt}")

        if resolved.loras:
            mode = "decode-only" if resolved.settings["lora_decode_only"].value else "full-prefill"
            lines.append(
                f"  LoRA       {len(resolved.loras)} adapter{'s' if len(resolved.loras) != 1 else ''}"
                f" · default={resolved.loras[0].name} · {mode}"
            )
    elif resolved.family == "qwen":
        kv8 = "on" if resolved.settings.get("kv8") and resolved.settings["kv8"].value else "off"
        lines.append(f"  Draft      {'on' if spec_on else 'off'} · kv8={kv8}")

    cli_n, env_n, toml_n, internal_n = _override_counts(resolved)
    if cli_n == 0 and env_n == 0 and toml_n == 0 and internal_n == 0:
        lines.append("  Overrides  none (recommended profile)")
    else:
        parts = []
        if toml_n:
            parts.append("TOML=active")
        if internal_n:
            parts.append(f"internal={internal_n}")
        if env_n:
            parts.append(f"env={env_n}")
        if cli_n:
            parts.append(f"CLI={cli_n}")
        lines.append("  Overrides  " + " · ".join(parts))

    warn_msgs = [w.message for w in resolved.warnings if w.level == "warn"]
    if warn_msgs:
        lines.append("  Warning    " + " · ".join(warn_msgs[:2]))

    return "\n".join(lines)


def build_http_config_payload(
    resolved: ResolvedConfig,
    *,
    runtime_state: str = "up",
    runtime_lanes: int | None = None,
) -> dict[str, Any]:
    """Build strictly allowlist-redacted JSON payload for GET /v1/config.

    Excludes filesystem paths, config filenames, API keys, raw env vars, and
    arbitrary internal values.
    """
    configured: dict[str, Any] = {
        "cap": int(resolved.settings["cap"].value),
        "lanes": resolved.settings["lanes"].value,
        "idle_unload": float(resolved.settings["idle_unload"].value),
        "speculation": bool(resolved.settings["speculation"].value),
    }
    if resolved.family == "nemochonk":
        configured["prefix_cache"] = bool(resolved.settings["prefix_cache"].value)
        ssd_req = bool(resolved.settings["ssd_cache.dir"].value)
        enc_s = resolved.settings.get("ssd_cache.encrypt")
        configured["ssd_cache"] = {
            "requested": ssd_req,
            "disk_gib": int(resolved.settings["ssd_cache.disk_gib"].value) if ssd_req else None,
            "min_tokens": int(resolved.settings["ssd_cache.min_tokens"].value) if ssd_req else None,
            "encrypted": True if enc_s is None else bool(enc_s.value),
        }
        configured["loras"] = {
            "count": len(resolved.loras),
            "decode_only": bool(resolved.settings["lora_decode_only"].value),
        }
    elif resolved.family == "qwen":
        configured["kv8"] = bool(resolved.settings["kv8"].value)
        configured["side_cap"] = int(resolved.settings["side_cap"].value)

    cli_overrides = sorted(k for k, s in resolved.settings.items() if s.source == "cli")
    env_overrides = sorted(k for k, s in resolved.settings.items() if s.source in ("env", "legacy_env"))
    internal_count = (
        sum(1 for s in resolved.internal.values() if s.explicit)
        + sum(1 for s in resolved.raw_env.values() if s.explicit)
    )

    return {
        "schema_version": 1,
        "model": resolved.model,
        "profile": resolved.pack_variant if resolved.family == "nemochonk" else resolved.profile_name,
        "configured": configured,
        "runtime": {
            "state": runtime_state,
            "lanes": runtime_lanes,
            "checkpoint_slots": None,
            "ssd_cache_active": None,
        },
        "overrides": {
            "cli": cli_overrides,
            "env": env_overrides,
            "internal_count": internal_count,
        },
        "warnings": [w.code for w in resolved.warnings if w.level == "warn"],
    }


def format_config_show(
    resolved: ResolvedConfig,
    *,
    overrides_only: bool = False,
    as_json: bool = False,
) -> str:
    """Format `dankattn config show` output (human table or versioned JSON)."""
    if as_json:
        payload: dict[str, Any] = {
            "schema_version": 1,
            "note": "next-launch configuration (runtime allocations are determined at engine startup)",
            "model": resolved.model,
            "family": resolved.family,
            "config_path": str(resolved.config_path) if resolved.config_path else None,
            "profile": resolved.profile_name,
            "settings": {
                k: {"value": s.value, "source": s.source, "origin": s.origin, "explicit": s.explicit}
                for k, s in resolved.settings.items()
                if not overrides_only or s.explicit
            },
            "internal": {
                k: {"value": s.value, "source": s.source, "origin": s.origin, "explicit": s.explicit}
                for k, s in resolved.internal.items()
                if not overrides_only or s.explicit
            },
            "warnings": [{"code": w.code, "level": w.level, "message": w.message} for w in resolved.warnings],
        }
        return json.dumps(payload, indent=2)

    lines = [
        f"Model       {resolved.model} (next-launch configuration)",
        f"Config      {_short_home(resolved.config_path)}",
        f"Profile     {resolved.profile_name} ({resolved.pack_variant})",
        "",
        f"{'SETTING':<28} {'VALUE':<24} SOURCE",
    ]
    for k, s in resolved.settings.items():
        if overrides_only and not s.explicit:
            continue
        if k == "loras":
            val_txt = f"{len(resolved.loras)} adapter(s)"
        else:
            val_txt = str(s.value) if s.value is not None else "disabled"
        if len(val_txt) > 23:
            val_txt = "…" + val_txt[-22:]
        lines.append(f"{k:<28} {val_txt:<24} {s.source} ({s.origin})")

    for k, s in resolved.internal.items():
        if overrides_only and not s.explicit:
            continue
        lines.append(f"{'internal.' + k:<28} {str(s.value):<24} {s.source} ({s.origin})")

    for k, s in resolved.raw_env.items():
        if overrides_only and not s.explicit:
            continue
        lines.append(f"{'env.' + k:<28} {str(s.value):<24} {s.source} ({s.origin})")

    internal_n = sum(1 for s in resolved.internal.values() if s.explicit) + len(resolved.raw_env)
    lines.append("")
    lines.append(f"{internal_n} internal override(s), {len(resolved.loras)} LoRA adapter(s)")
    if resolved.warnings:
        lines.append("")
        lines.append("Diagnostics:")
        for w in resolved.warnings:
            lines.append(f"  [{w.level}] {w.code}: {w.message}")
    return "\n".join(lines)
