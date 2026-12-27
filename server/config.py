"""Unified DankAttn configuration discovery, validation, and launch-plan resolver.

Stdlib-only (uses Python 3.11+ `tomllib`) so `dankattn config show/validate`
and `dankattn doctor` run without importing FastAPI, tokenizers, or Metal.
"""
from __future__ import annotations

from dataclasses import dataclass
import difflib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import tomllib
from typing import Any, Mapping

from config_schema import (
    ALIAS_TO_MODEL,
    DEAD_ENV_VARS,
    FAMILY_DEFAULTS,
    FAMILY_MODEL_KEYS,
    FORBIDDEN_TOML_ENV_VARS,
    LORA_ITEM_KEYS,
    MODEL_BY_NAME,
    NC_ADMISSION_FIELDS,
    NC_INTERNAL_BY_ENV,
    NC_INTERNAL_FIELDS,
    NC_SSD_CACHE_KEYS,
    PACK_FORMAT_TO_FAMILY,
    QWEN_SSD_CACHE_KEYS,
    ROOT_KEYS,
    ROUTER_KEYS,
    SERVER_KEYS,
    VALID_PROFILES,
    InternalFieldSpec,
    ModelSpec,
)
from lora_config import LoraEntry, parse_lora_entries, serialize_loras, validate_lora_entries


class ConfigError(ValueError):
    """Raised on invalid TOML syntax, unknown keys, type errors, or conflicts."""


@dataclass(frozen=True)
class Diagnostic:
    code: str
    level: str  # "info", "warn", "error"
    message: str


@dataclass(frozen=True)
class HardwareInfo:
    ram_gb: int = 0
    chip: str = ""
    platform_name: str = ""
    wired_limit_mb: int = 0


@dataclass(frozen=True)
class Setting:
    value: Any
    source: str   # "cli", "env", "legacy_env", "toml", "preset", "profile", "engine"
    origin: str   # e.g. "--cap", "NEMOCHONK_CAP", "models.nemochonk.cap", "auto"
    explicit: bool


@dataclass(frozen=True)
class ResolvedConfig:
    model: str
    family: str
    model_id: str
    config_path: Path | None
    profile_name: str
    pack_variant: str
    settings: Mapping[str, Setting]
    internal: Mapping[str, Setting]
    raw_env: Mapping[str, Setting]
    loras: tuple[LoraEntry, ...]
    warnings: tuple[Diagnostic, ...]
    hardware: HardwareInfo


@dataclass(frozen=True)
class LaunchPlan:
    config: ResolvedConfig
    server_script: Path
    engine_binary: Path
    pack_path: Path
    port: int
    cap: int
    idle_unload: float
    frontend_args: tuple[str, ...]
    engine_env: Mapping[str, str]
    unset_env: frozenset[str]


def detect_hardware() -> HardwareInfo:
    sys_name = platform.system()
    machine = platform.machine()
    plat = f"{sys_name}/{machine}"
    if sys_name != "Darwin":
        return HardwareInfo(ram_gb=0, chip=plat, platform_name=plat, wired_limit_mb=0)
    ram_gb = 0
    chip = "Apple Silicon"
    wired_mb = 0
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, stderr=subprocess.DEVNULL).strip()
        ram_gb = int(out) // (1024 ** 3)
    except Exception:
        pass
    try:
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL).strip()
        if out:
            chip = out
    except Exception:
        pass
    try:
        out = subprocess.check_output(["sysctl", "-n", "iogpu.wired_limit_mb"], text=True, stderr=subprocess.DEVNULL).strip()
        wired_mb = int(out)
    except Exception:
        pass
    return HardwareInfo(ram_gb=ram_gb, chip=chip, platform_name=plat, wired_limit_mb=wired_mb)


def default_config_path(environ: Mapping[str, str] | None = None) -> Path:
    env = environ if environ is not None else os.environ
    xdg = env.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "dankattn" / "dankattn.toml"


def discover_config_path(
    *,
    explicit_path: str | Path | None = None,
    no_config: bool = False,
    cwd: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path | None:
    """Discover exactly one dankattn.toml file (first match wins, no merging)."""
    env = environ if environ is not None else os.environ
    if no_config and explicit_path is not None:
        raise ConfigError("--config and --no-config are mutually exclusive")
    if no_config:
        return None
    if explicit_path is not None:
        p = Path(explicit_path).expanduser()
        if not p.is_file():
            raise ConfigError(f"config file not found: {p}")
        return p.resolve()
    env_cfg = env.get("DANKATTN_CONFIG", "").strip()
    if env_cfg:
        p = Path(env_cfg).expanduser()
        if not p.is_file():
            raise ConfigError(f"DANKATTN_CONFIG file not found: {p}")
        return p.resolve()
    work_dir = cwd if cwd is not None else Path.cwd()
    local = work_dir / "dankattn.toml"
    if local.is_file():
        return local.resolve()
    user_cfg = default_config_path(env)
    if user_cfg.is_file():
        return user_cfg.resolve()
    return None


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_number(val: Any) -> bool:
    return (isinstance(val, (int, float)) and not isinstance(val, bool)) and math.isfinite(float(val))


def _check_unknown_keys(table: Mapping[str, Any], allowed: frozenset[str], prefix: str, path: Path) -> None:
    for key in table:
        if key not in allowed:
            dotted = f"{prefix}.{key}" if prefix else key
            matches = difflib.get_close_matches(key, sorted(allowed), n=1, cutoff=0.55)
            hint = f"\n  Did you mean {prefix + '.' if prefix else ''}{matches[0]}?" if matches else ""
            raise ConfigError(f"{path}: unknown key '{dotted}'.{hint}")


def _validate_internal_value(spec: InternalFieldSpec, val: Any, dotted: str, path: Path | str) -> Any:
    if spec.kind == "bool":
        if not isinstance(val, bool):
            raise ConfigError(f"{path}: {dotted} must be a boolean (got {type(val).__name__})")
        return val
    if spec.kind in ("int", "uint32"):
        if not _is_int(val):
            raise ConfigError(f"{path}: {dotted} must be an integer (got {type(val).__name__})")
        if spec.min_val is not None and val < spec.min_val:
            raise ConfigError(f"{path}: {dotted} = {val} must be >= {int(spec.min_val)}")
        if spec.max_val is not None and val > spec.max_val:
            raise ConfigError(f"{path}: {dotted} = {val} must be <= {int(spec.max_val)}")
        return val
    if spec.kind == "float":
        if not _is_number(val):
            raise ConfigError(f"{path}: {dotted} must be a finite number")
        fval = float(val)
        if spec.min_val is not None and fval < spec.min_val:
            raise ConfigError(f"{path}: {dotted} = {val} must be >= {spec.min_val}")
        if spec.max_val is not None and fval > spec.max_val:
            raise ConfigError(f"{path}: {dotted} = {val} must be <= {spec.max_val}")
        return val
    if spec.kind == "enum":
        sval = str(val).lower() if isinstance(val, str) else (str(val) if _is_int(val) else None)
        if sval is None or sval not in spec.choices:
            raise ConfigError(f"{path}: {dotted} = {val!r} must be one of {', '.join(spec.choices)}")
        return sval
    return val


def load_and_validate_toml(path: Path) -> dict[str, Any]:
    """Parse and strictly validate a dankattn.toml file."""
    try:
        raw = path.read_bytes()
        data = tomllib.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"{path}: failed to parse TOML: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top-level TOML document must be a table")
    _check_unknown_keys(data, ROOT_KEYS, "", path)

    ver = data.get("version")
    if not _is_int(ver) or ver != 1:
        raise ConfigError(f"{path}: 'version' must be integer 1 (got {ver!r})")

    if "default_model" in data:
        dm = data["default_model"]
        if not isinstance(dm, str) or not dm.strip():
            raise ConfigError(f"{path}: default_model must be a non-empty string")
        if dm not in ALIAS_TO_MODEL:
            matches = difflib.get_close_matches(dm, sorted(MODEL_BY_NAME), n=1, cutoff=0.5)
            hint = f" Did you mean {matches[0]!r}?" if matches else ""
            raise ConfigError(f"{path}: unknown default_model {dm!r}.{hint}")

    if "server" in data:
        srv = data["server"]
        if not isinstance(srv, dict):
            raise ConfigError(f"{path}: [server] must be a table")
        _check_unknown_keys(srv, SERVER_KEYS, "server", path)
        if "idle_unload" in srv and (not _is_number(srv["idle_unload"]) or float(srv["idle_unload"]) < 0):
            raise ConfigError(f"{path}: server.idle_unload must be a number >= 0")
        if "max_body_mb" in srv and (not _is_int(srv["max_body_mb"]) or srv["max_body_mb"] <= 0):
            raise ConfigError(f"{path}: server.max_body_mb must be a positive integer")
        if "allow_hosts" in srv:
            ah = srv["allow_hosts"]
            if not isinstance(ah, list) or not all(isinstance(x, str) and x.strip() for x in ah):
                raise ConfigError(f"{path}: server.allow_hosts must be an array of non-empty strings")
        if "allow_local_media" in srv and not isinstance(srv["allow_local_media"], str):
            raise ConfigError(f"{path}: server.allow_local_media must be a string path")

    if "router" in data:
        rtr = data["router"]
        if not isinstance(rtr, dict):
            raise ConfigError(f"{path}: [router] must be a table")
        _check_unknown_keys(rtr, ROUTER_KEYS, "router", path)
        if "port" in rtr and (not _is_int(rtr["port"]) or not 1 <= rtr["port"] <= 65535):
            raise ConfigError(f"{path}: router.port must be an integer between 1 and 65535")
        if "models_dir" in rtr and not isinstance(rtr["models_dir"], str):
            raise ConfigError(f"{path}: router.models_dir must be a string path")

    if "models" in data:
        models_tbl = data["models"]
        if not isinstance(models_tbl, dict):
            raise ConfigError(f"{path}: [models] must be a table")
        for mkey, mval in models_tbl.items():
            if mkey not in ALIAS_TO_MODEL:
                matches = difflib.get_close_matches(mkey, sorted(MODEL_BY_NAME), n=1, cutoff=0.5)
                hint = f" Did you mean models.{matches[0]}?" if matches else ""
                raise ConfigError(f"{path}: unknown model section 'models.{mkey}'.{hint}")
            if not isinstance(mval, dict):
                raise ConfigError(f"{path}: [models.{mkey}] must be a table")
            mspec = ALIAS_TO_MODEL[mkey]
            allowed = FAMILY_MODEL_KEYS[mspec.family]
            # Suggest internal.<key> if a user put an internal key at model level
            for k in mval:
                if k not in allowed:
                    if mspec.family == "nemochonk" and k in NC_INTERNAL_FIELDS:
                        raise ConfigError(
                            f"{path}: unknown key 'models.{mkey}.{k}'.\n"
                            f"  Did you mean models.{mkey}.internal.{k}?"
                        )
                    _check_unknown_keys({k: mval[k]}, allowed, f"models.{mkey}", path)
            _validate_model_section(mval, mspec, f"models.{mkey}", path)

    return data


def _validate_model_section(mval: Mapping[str, Any], mspec: ModelSpec, prefix: str, path: Path) -> None:
    if "pack" in mval and (not isinstance(mval["pack"], str) or not mval["pack"].strip()):
        raise ConfigError(f"{path}: {prefix}.pack must be a non-empty string")
    if "model_id" in mval and (not isinstance(mval["model_id"], str) or not mval["model_id"].strip()):
        raise ConfigError(f"{path}: {prefix}.model_id must be a non-empty string")
    if "port" in mval and (not _is_int(mval["port"]) or not 1 <= mval["port"] <= 65535):
        raise ConfigError(f"{path}: {prefix}.port must be an integer between 1 and 65535")
    if "cap" in mval:
        cap = mval["cap"]
        if cap != "auto":
            if not _is_int(cap) or cap < 1:
                raise ConfigError(f"{path}: {prefix}.cap must be 'auto' or a positive integer")
            if mspec.family == "nemochonk" and cap > 1048576:
                raise ConfigError(f"{path}: {prefix}.cap = {cap} exceeds NemoChonk maximum 1048576")
    if "lanes" in mval:
        lanes = mval["lanes"]
        if lanes != "auto":
            if not _is_int(lanes):
                raise ConfigError(f"{path}: {prefix}.lanes must be 'auto' or an integer")
            lo = 1 if mspec.family == "nemochonk" else 0
            if not lo <= lanes <= 16:
                raise ConfigError(f"{path}: {prefix}.lanes = {lanes} must be between {lo} and 16")
    if "profile" in mval:
        if not isinstance(mval["profile"], str) or mval["profile"] not in VALID_PROFILES:
            raise ConfigError(f"{path}: {prefix}.profile must be one of {', '.join(VALID_PROFILES)}")
    if "idle_unload" in mval and (not _is_number(mval["idle_unload"]) or float(mval["idle_unload"]) < 0):
        raise ConfigError(f"{path}: {prefix}.idle_unload must be a number >= 0")
    for bkey in ("speculation", "resume", "prefix_cache", "adaptive", "lora_decode_only", "kv8", "eco_draft"):
        if bkey in mval and not isinstance(mval[bkey], bool):
            raise ConfigError(f"{path}: {prefix}.{bkey} must be a boolean")
    if "side_cap" in mval and (not _is_int(mval["side_cap"]) or mval["side_cap"] < 1):
        raise ConfigError(f"{path}: {prefix}.side_cap must be a positive integer")
    if "thinking_budget" in mval and (not _is_int(mval["thinking_budget"]) or mval["thinking_budget"] < 0):
        raise ConfigError(f"{path}: {prefix}.thinking_budget must be an integer >= 0")
    if "power" in mval and mval["power"] not in ("auto", "performance", "eco"):
        raise ConfigError(f"{path}: {prefix}.power must be auto, performance, or eco")

    if "loras" in mval:
        loras_raw = mval["loras"]
        if not isinstance(loras_raw, list):
            raise ConfigError(f"{path}: {prefix}.loras must be an array of tables ([[{prefix}.loras]])")
        entries: list[LoraEntry] = []
        for idx, item in enumerate(loras_raw):
            if not isinstance(item, dict):
                raise ConfigError(f"{path}: {prefix}.loras[{idx}] must be a table")
            _check_unknown_keys(item, LORA_ITEM_KEYS, f"{prefix}.loras[{idx}]", path)
            name = item.get("name", "")
            lpath = item.get("path", "")
            if not isinstance(name, str) or not isinstance(lpath, str):
                raise ConfigError(f"{path}: {prefix}.loras[{idx}] requires string 'name' and 'path'")
            scale_val = item.get("scale")
            scale_str: str | None = None
            if scale_val is not None:
                if isinstance(scale_val, bool) or not isinstance(scale_val, (int, float, str)):
                    raise ConfigError(f"{path}: {prefix}.loras[{idx}].scale must be a number or numeric string")
                scale_str = str(scale_val)
            entries.append(LoraEntry(name=name, path=lpath, scale=scale_str))
        errs = validate_lora_entries(entries, model_id=mval.get("model_id") or mspec.model_id or mspec.name)
        if errs:
            raise ConfigError(f"{path}: {errs[0]}")

    if "ssd_cache" in mval:
        sc = mval["ssd_cache"]
        if not isinstance(sc, dict):
            raise ConfigError(f"{path}: {prefix}.ssd_cache must be a table")
        if mspec.family == "nemochonk":
            _check_unknown_keys(sc, NC_SSD_CACHE_KEYS, f"{prefix}.ssd_cache", path)
            if "enabled" in sc and not isinstance(sc["enabled"], bool):
                raise ConfigError(f"{path}: {prefix}.ssd_cache.enabled must be a boolean")
            if "dir" in sc and (not isinstance(sc["dir"], str) or not sc["dir"].strip()):
                raise ConfigError(f"{path}: {prefix}.ssd_cache.dir must be a non-empty string")
            if "disk_gib" in sc and (not _is_int(sc["disk_gib"]) or sc["disk_gib"] < 1):
                raise ConfigError(f"{path}: {prefix}.ssd_cache.disk_gib must be a positive integer")
            if "min_tokens" in sc and (not _is_int(sc["min_tokens"]) or sc["min_tokens"] < 1):
                raise ConfigError(f"{path}: {prefix}.ssd_cache.min_tokens must be a positive integer")
            if "codec" in sc and sc["codec"] not in ("lz4", "raw"):
                raise ConfigError(f"{path}: {prefix}.ssd_cache.codec must be 'lz4' or 'raw'")
            # Conflict check: explicitly enabled SSD cache with lanes = 1
            ssd_enabled = sc.get("enabled", "dir" in sc)
            if ssd_enabled and mval.get("lanes") == 1:
                raise ConfigError(
                    f"{path}: {prefix}.ssd_cache cannot be enabled with lanes = 1 "
                    "(NemoChonk SSD cache requires paged multi-lane mode)"
                )
        elif mspec.family == "qwen":
            _check_unknown_keys(sc, QWEN_SSD_CACHE_KEYS, f"{prefix}.ssd_cache", path)
            if "enabled" in sc and not isinstance(sc["enabled"], bool):
                raise ConfigError(f"{path}: {prefix}.ssd_cache.enabled must be a boolean")
            if "dir" in sc and (not isinstance(sc["dir"], str) or not sc["dir"].strip()):
                raise ConfigError(f"{path}: {prefix}.ssd_cache.dir must be a non-empty string")
            if "disk_gb" in sc and (not _is_int(sc["disk_gb"]) or sc["disk_gb"] < 1):
                raise ConfigError(f"{path}: {prefix}.ssd_cache.disk_gb must be a positive integer")
            if "free_gb" in sc and (not _is_int(sc["free_gb"]) or sc["free_gb"] < 0):
                raise ConfigError(f"{path}: {prefix}.ssd_cache.free_gb must be an integer >= 0")

    if "internal" in mval:
        itbl = mval["internal"]
        if not isinstance(itbl, dict):
            raise ConfigError(f"{path}: {prefix}.internal must be a table")
        if mspec.family == "nemochonk":
            _check_unknown_keys(itbl, frozenset(NC_INTERNAL_FIELDS), f"{prefix}.internal", path)
            for k, v in itbl.items():
                _validate_internal_value(NC_INTERNAL_FIELDS[k], v, f"{prefix}.internal.{k}", path)
        else:
            for k, v in itbl.items():
                if not isinstance(v, (str, int, float, bool)):
                    raise ConfigError(f"{path}: {prefix}.internal.{k} must be a scalar value")

    if "env" in mval:
        etbl = mval["env"]
        if not isinstance(etbl, dict):
            raise ConfigError(f"{path}: {prefix}.env must be a table")
        for k, v in etbl.items():
            if not isinstance(v, str):
                raise ConfigError(f"{path}: {prefix}.env.{k} must be a string")
            if k in FORBIDDEN_TOML_ENV_VARS:
                raise ConfigError(f"{path}: {prefix}.env.{k} is forbidden in dankattn.toml (set via process environment)")
            spec = NC_INTERNAL_BY_ENV.get(k)
            if mspec.family == "nemochonk" and spec and spec.key in NC_ADMISSION_FIELDS:
                if spec.key in mval.get("internal", {}):
                    raise ConfigError(f"{path}: {prefix}.env.{k} conflicts with {prefix}.internal.{spec.key}")
                parse_nc_internal_env(spec, v, source=f"{path}: {prefix}.env")


def _expand_path(raw: str, base_dir: Path | None = None) -> Path:
    p = Path(raw).expanduser()
    if not p.is_absolute() and base_dir is not None:
        return (base_dir / p).resolve()
    return p


def _detect_pack_manifest(pack_path: Path | None) -> dict[str, Any]:
    if pack_path is None:
        return {}
    mf = pack_path / "manifest.json"
    if not mf.is_file():
        return {}
    try:
        return json.loads(mf.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _detect_nemochonk_variant(manifest: Mapping[str, Any]) -> str:
    reqs = manifest.get("requires") or ()
    if isinstance(reqs, list):
        if "lmhead_w8a16" in reqs and "latent_w8a16" in reqs:
            return "prime-v2"
        if "gdp_w8a16" in reqs:
            return "prime-v1"
    return "day0" if manifest else "prime-v2"


def _resolve_qwen_auto_cap(model_name: str, ram_gb: int, manifest: Mapping[str, Any]) -> int:
    # Prefer manifest precision when available so custom pack dirs get accurate sizing.
    is_prime_or_w8 = model_name in ("qwen4-35b-prime", "qwen4-35b-w8")
    if manifest:
        src = str(manifest.get("source") or manifest.get("quant") or "").lower()
        if "prime" in src or "w8" in src or "e8m8" in src:
            is_prime_or_w8 = True
    if is_prime_or_w8:
        if ram_gb >= 96:
            return 1048576
        if ram_gb >= 64:
            return 131072
        return 65536
    if ram_gb >= 96:
        return 1048576
    if ram_gb >= 64:
        return 262144
    if ram_gb >= 32:
        return 65536
    return 32768


def _parse_bool_env(val: str) -> bool:
    return val.strip().lower() not in ("", "0", "false", "no", "off")


def parse_nc_internal_env(spec: InternalFieldSpec, raw: str, *, source: str = "environment") -> Any:
    """Use the same conversion for live overrides and .env migration."""
    val = raw.strip().lower()
    if spec.kind == "bool":
        if spec.key in NC_ADMISSION_FIELDS and val not in ("1", "true", "yes", "on", "0", "false", "no", "off"):
            raise ConfigError(f"{source}: {spec.env_var} must be a boolean (0 or 1)")
        return _parse_bool_env(val)
    if spec.kind in ("int", "uint32"):
        try:
            number = int(val)
        except ValueError as exc:
            raise ConfigError(f"{source}: {spec.env_var} must be an integer") from exc
        if spec.key in NC_ADMISSION_FIELDS:
            return _validate_internal_value(spec, number, spec.env_var, source)
        return number
    if spec.kind == "float":
        return float(val)
    return val


def _fmt_bool_env(val: bool) -> str:
    return "1" if val else "0"


def _find_pack_dir(
    model_spec: ModelSpec | None,
    family: str,
    root: Path,
    cwd: Path,
    explicit_pack: Path | None,
    environ: Mapping[str, str],
) -> tuple[Path, str, str]:
    if explicit_pack is not None:
        return explicit_pack, "cli", "--pack"
    env_keys = {
        "nemochonk": ("NEMOCHONK_PACK",),
        "qwen": ("DANKATTN_PACK", "OPUS_PACK"),
        "inkling2": ("INK_PACK",),
        "hy4": ("HY4_PACK",),
        "ernie55": ("E5_PACK",),
    }.get(family, ())
    for idx, k in enumerate(env_keys):
        v = environ.get(k, "").strip()
        if v:
            return Path(v).expanduser(), ("env" if idx == 0 else "legacy_env"), k
    dirname = model_spec.pack_dirname if model_spec else f"pack-{family}"
    for cand in (root / "models" / dirname, root / dirname, Path.home() / dirname, cwd / dirname):
        if (cand / "manifest.json").is_file():
            return cand, "profile", "auto-discovery"
    return root / "models" / dirname, "profile", "default-path"


def resolve_config(
    *,
    model: str | None = None,
    cli: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    root: Path | None = None,
    config_path: str | Path | None = None,
    no_config: bool = False,
    hardware: HardwareInfo | None = None,
    compat_profile: str | None = None,
) -> ResolvedConfig:
    """Resolve effective configuration with full per-setting provenance."""
    env = dict(environ if environ is not None else os.environ)
    cli_args = dict(cli or {})
    work_dir = cwd if cwd is not None else Path.cwd()
    repo_root = root if root is not None else Path(__file__).resolve().parents[1]
    hw = hardware if hardware is not None else detect_hardware()

    cfg_path = discover_config_path(
        explicit_path=config_path, no_config=no_config, cwd=work_dir, environ=env,
    )
    toml_data = load_and_validate_toml(cfg_path) if cfg_path else {}
    toml_dir = cfg_path.parent if cfg_path else None

    # Resolve model identity
    chosen_model = model or toml_data.get("default_model")
    model_spec: ModelSpec | None = None
    pack_override_from_model: Path | None = None
    family = ""
    if chosen_model and chosen_model in ALIAS_TO_MODEL:
        model_spec = ALIAS_TO_MODEL[chosen_model]
        model_name = model_spec.name
        family = model_spec.family
    elif chosen_model:
        # Check if chosen_model is a pack directory path
        for cand in (Path(chosen_model).expanduser(), repo_root / "models" / chosen_model):
            if (cand / "manifest.json").is_file():
                pack_override_from_model = cand.resolve()
                mf = _detect_pack_manifest(pack_override_from_model)
                fmt = mf.get("format") or mf.get("engine") or ""
                if fmt not in PACK_FORMAT_TO_FAMILY:
                    raise ConfigError(f"{cand}: unknown pack format {fmt!r} in manifest.json")
                family = PACK_FORMAT_TO_FAMILY[fmt]
                model_name = pack_override_from_model.name
                break
        else:
            raise ConfigError(f"unknown model {chosen_model!r}")
    else:
        # Default fallback to nemochonk if not specified and no default_model
        model_spec = MODEL_BY_NAME["nemochonk"]
        model_name = model_spec.name
        family = model_spec.family

    # Find matching [models.<key>] table (accept canonical name or alias)
    toml_models = toml_data.get("models", {})
    toml_model: dict[str, Any] = {}
    toml_model_key = model_name
    for k, v in toml_models.items():
        if k == model_name or (model_spec and k in model_spec.aliases):
            toml_model = v
            toml_model_key = k
            break
    toml_server = toml_data.get("server", {})
    toml_env = dict(toml_model.get("env", {}))

    settings: dict[str, Setting] = {}
    internal: dict[str, Setting] = {}
    raw_env_map: dict[str, Setting] = {}
    warnings: list[Diagnostic] = []

    # Check dead env vars
    for dead_k, reason in DEAD_ENV_VARS.items():
        if dead_k in env:
            warnings.append(Diagnostic("DEAD_ENV_VAR", "warn", f"{dead_k} has no consumer ({reason})"))

    # Profile
    if cli_args.get("profile") is not None:
        prof = str(cli_args["profile"])
        if prof not in VALID_PROFILES:
            raise ConfigError(f"invalid --profile {prof!r}; expected {', '.join(VALID_PROFILES)}")
        settings["profile"] = Setting(prof, "cli", "--profile", True)
    elif "profile" in toml_model:
        settings["profile"] = Setting(toml_model["profile"], "toml", f"models.{toml_model_key}.profile", True)
    else:
        settings["profile"] = Setting("default", "profile", "default", False)
    profile_name = str(settings["profile"].value)

    # Pack path
    cli_pack = Path(cli_args["pack"]).expanduser() if cli_args.get("pack") else pack_override_from_model
    if cli_pack is not None:
        settings["pack"] = Setting(str(cli_pack), "cli", "--pack", True)
    else:
        # Check env before TOML
        env_pack_keys = {
            "nemochonk": ("NEMOCHONK_PACK",),
            "qwen": ("DANKATTN_PACK", "OPUS_PACK"),
            "inkling2": ("INK_PACK",),
            "hy4": ("HY4_PACK",),
            "ernie55": ("E5_PACK",),
        }.get(family, ())
        found_env_pack = None
        for idx, k in enumerate(env_pack_keys):
            if env.get(k, "").strip():
                found_env_pack = (Path(env[k]).expanduser(), "env" if idx == 0 else "legacy_env", k)
                break
        if found_env_pack is not None:
            p, src, orig = found_env_pack
            if "pack" in toml_model:
                warnings.append(Diagnostic("ENV_SHADOWS_TOML", "info", f"{orig} shadows models.{toml_model_key}.pack"))
            settings["pack"] = Setting(str(p), src, orig, True)
        elif "pack" in toml_model:
            p = _expand_path(toml_model["pack"], toml_dir)
            settings["pack"] = Setting(str(p), "toml", f"models.{toml_model_key}.pack", True)
        else:
            p, src, orig = _find_pack_dir(model_spec, family, repo_root, work_dir, None, env)
            settings["pack"] = Setting(str(p), src, orig, False)

    manifest = _detect_pack_manifest(Path(settings["pack"].value))
    pack_variant = _detect_nemochonk_variant(manifest) if family == "nemochonk" else model_name

    # Model ID
    default_mid = (model_spec.model_id if model_spec else None) or model_name
    if cli_args.get("model_id"):
        settings["model_id"] = Setting(str(cli_args["model_id"]), "cli", "--model-id", True)
    elif family == "qwen" and env.get("DANKATTN_MODEL_ID", "").strip():
        settings["model_id"] = Setting(env["DANKATTN_MODEL_ID"].strip(), "env", "DANKATTN_MODEL_ID", True)
    elif "model_id" in toml_model:
        settings["model_id"] = Setting(toml_model["model_id"], "toml", f"models.{toml_model_key}.model_id", True)
    else:
        settings["model_id"] = Setting(default_mid, "profile", "default", False)
    model_id = str(settings["model_id"].value)

    # Port (unified precedence across run and serve!)
    default_port = model_spec.default_port if model_spec else FAMILY_DEFAULTS[family]["port"]
    port_env_keys = {
        "nemochonk": ("NEMOCHONK_PORT",),
        "qwen": ("DANKATTN_PORT", "OPUS_PORT"),
        "inkling2": ("INK_PORT",),
        "hy4": ("HY4_PORT",),
        "ernie55": ("E5_PORT",),
    }.get(family, ())
    if cli_args.get("port") is not None:
        settings["port"] = Setting(int(cli_args["port"]), "cli", "--port", True)
    else:
        env_port = None
        for idx, k in enumerate(port_env_keys):
            if env.get(k, "").strip():
                env_port = (int(env[k]), "env" if idx == 0 else "legacy_env", k)
                break
        if env_port is not None:
            val, src, orig = env_port
            if "port" in toml_model:
                warnings.append(Diagnostic("ENV_SHADOWS_TOML", "info", f"{orig} shadows models.{toml_model_key}.port"))
            settings["port"] = Setting(val, src, orig, True)
        elif "port" in toml_model:
            settings["port"] = Setting(int(toml_model["port"]), "toml", f"models.{toml_model_key}.port", True)
        else:
            settings["port"] = Setting(default_port, "profile", "default", False)

    # Context capacity
    cap_env_keys = {
        "nemochonk": ("NEMOCHONK_CAP", "DANKATTN_CAP"),
        "qwen": ("DANKATTN_CAP", "OPUS_CAP"),
        "inkling2": ("INK_CAP", "DANKATTN_CAP"),
        "hy4": ("HY4_CAP",),
        "ernie55": ("E5_CAP",),
    }.get(family, ())
    auto_cap = 1048576 if family == "nemochonk" else (
        1048576 if (family == "qwen" and compat_profile == "qwen4-wrapper")
        else (_resolve_qwen_auto_cap(model_name, hw.ram_gb, manifest) if family == "qwen" else 131072)
    )
    if cli_args.get("cap") is not None and cli_args["cap"] != "auto":
        settings["cap"] = Setting(int(cli_args["cap"]), "cli", "--cap", True)
    else:
        env_cap = None
        for idx, k in enumerate(cap_env_keys):
            if env.get(k, "").strip():
                env_cap = (int(env[k]), "env" if idx == 0 else "legacy_env", k)
                break
        if env_cap is not None:
            val, src, orig = env_cap
            if "cap" in toml_model and toml_model["cap"] != "auto":
                warnings.append(Diagnostic("ENV_SHADOWS_TOML", "info", f"{orig} shadows models.{toml_model_key}.cap"))
            settings["cap"] = Setting(val, src, orig, True)
        elif "cap" in toml_model and toml_model["cap"] != "auto":
            settings["cap"] = Setting(int(toml_model["cap"]), "toml", f"models.{toml_model_key}.cap", True)
        else:
            settings["cap"] = Setting(auto_cap, "profile", "auto", False)

    # Idle unload
    if cli_args.get("idle_unload") is not None:
        settings["idle_unload"] = Setting(float(cli_args["idle_unload"]), "cli", "--idle-unload", True)
    elif env.get("DANKATTN_IDLE_UNLOAD", "").strip():
        settings["idle_unload"] = Setting(float(env["DANKATTN_IDLE_UNLOAD"]), "env", "DANKATTN_IDLE_UNLOAD", True)
    elif "idle_unload" in toml_model:
        settings["idle_unload"] = Setting(float(toml_model["idle_unload"]), "toml", f"models.{toml_model_key}.idle_unload", True)
    elif "idle_unload" in toml_server:
        settings["idle_unload"] = Setting(float(toml_server["idle_unload"]), "toml", "server.idle_unload", True)
    else:
        settings["idle_unload"] = Setting(0.0, "profile", "default", False)

    # Speculation
    if cli_args.get("no_spec") is True:
        settings["speculation"] = Setting(False, "cli", "--no-spec", True)
    elif cli_args.get("spec") is not None:
        settings["speculation"] = Setting(cli_args["spec"] != "off", "cli", "--spec", True)
    elif "speculation" in toml_model:
        settings["speculation"] = Setting(bool(toml_model["speculation"]), "toml", f"models.{toml_model_key}.speculation", True)
    else:
        settings["speculation"] = Setting(True, "profile", "default", False)
    if not settings["speculation"].value:
        warnings.append(Diagnostic("SPEC_DISABLED", "warn", "Speculation is disabled; decode throughput will be lower."))

    # Lanes (CRITICAL: preserve "auto" as genuinely absent for NemoChonk!)
    if family == "nemochonk":
        if cli_args.get("lanes") is not None:
            lval = cli_args["lanes"]
            if lval == "auto":
                settings["lanes"] = Setting("auto", "cli", "--lanes", True)
            else:
                settings["lanes"] = Setting(int(lval), "cli", "--lanes", True)
        elif env.get("DANKATTN_NC_LANES", "").strip():
            settings["lanes"] = Setting(int(env["DANKATTN_NC_LANES"]), "env", "DANKATTN_NC_LANES", True)
        elif "lanes" in toml_model:
            settings["lanes"] = Setting(toml_model["lanes"], "toml", f"models.{toml_model_key}.lanes", True)
        elif profile_name == "single-stream":
            settings["lanes"] = Setting(1, "preset", "profile=single-stream", True)
        else:
            settings["lanes"] = Setting("auto", "profile", "auto", False)
        if settings["lanes"].value != "auto":
            warnings.append(
                Diagnostic(
                    "NC_EXPLICIT_LANES", "info",
                    f"Explicit lanes={settings['lanes'].value} bypasses NemoChonk automatic paged tuning.",
                )
            )
    elif family == "qwen":
        default_q_lanes = 4 if (compat_profile == "qwen4-wrapper" or profile_name == "multi-agent") else 0
        if cli_args.get("lanes") is not None and cli_args["lanes"] != "auto":
            settings["lanes"] = Setting(int(cli_args["lanes"]), "cli", "--lanes", True)
        elif env.get("DANKATTN_LANES", "").strip():
            settings["lanes"] = Setting(int(env["DANKATTN_LANES"]), "env", "DANKATTN_LANES", True)
        elif env.get("OPUS_LANES", "").strip():
            settings["lanes"] = Setting(int(env["OPUS_LANES"]), "legacy_env", "OPUS_LANES", True)
        elif "lanes" in toml_model and toml_model["lanes"] != "auto":
            settings["lanes"] = Setting(int(toml_model["lanes"]), "toml", f"models.{toml_model_key}.lanes", True)
        else:
            settings["lanes"] = Setting(default_q_lanes, "profile", "default", False)

        # Qwen side_cap & kv8
        if cli_args.get("side_cap") is not None:
            settings["side_cap"] = Setting(int(cli_args["side_cap"]), "cli", "--side-cap", True)
        elif env.get("DANKATTN_LANE_CAP", "").strip():
            settings["side_cap"] = Setting(int(env["DANKATTN_LANE_CAP"]), "env", "DANKATTN_LANE_CAP", True)
        elif "side_cap" in toml_model:
            settings["side_cap"] = Setting(int(toml_model["side_cap"]), "toml", f"models.{toml_model_key}.side_cap", True)
        else:
            settings["side_cap"] = Setting(32768, "profile", "default", False)

        if env.get("DANKATTN_KV8", "").strip():
            settings["kv8"] = Setting(_parse_bool_env(env["DANKATTN_KV8"]), "env", "DANKATTN_KV8", True)
        elif "kv8" in toml_model:
            settings["kv8"] = Setting(bool(toml_model["kv8"]), "toml", f"models.{toml_model_key}.kv8", True)
        else:
            settings["kv8"] = Setting(True, "profile", "default", False)
    else:
        settings["lanes"] = Setting(cli_args.get("lanes") or "auto", "profile", "default", False)

    # Family-specific NemoChonk Tier-2 settings (resume, prefix_cache, adaptive, loras, ssd_cache)
    loras: tuple[LoraEntry, ...] = ()
    if family == "nemochonk":
        for key, env_name, default_val in (
            ("resume", "DANKATTN_NC_RESUME", True),
            ("prefix_cache", "DANKATTN_NC_PREFIX", True),
            ("adaptive", "DANKATTN_NC_ADAPTIVE", False),
        ):
            if env.get(env_name, "").strip() != "":
                settings[key] = Setting(_parse_bool_env(env[env_name]), "env", env_name, True)
            elif key in toml_model:
                settings[key] = Setting(bool(toml_model[key]), "toml", f"models.{toml_model_key}.{key}", True)
            else:
                settings[key] = Setting(default_val, "profile", "default", False)

        # LoRAs (CLI > env DANKATTN_NC_LORAS > TOML [[models.nemochonk.loras]])
        if cli_args.get("lora"):
            cli_spec = ",".join(cli_args["lora"]) if isinstance(cli_args["lora"], (list, tuple)) else str(cli_args["lora"])
            loras = tuple(parse_lora_entries(cli_spec, model_id=model_id))
            settings["loras"] = Setting(serialize_loras(loras), "cli", "--lora", True)
        elif env.get("DANKATTN_NC_LORAS", "").strip():
            loras = tuple(parse_lora_entries(env["DANKATTN_NC_LORAS"], model_id=model_id))
            settings["loras"] = Setting(env["DANKATTN_NC_LORAS"], "env", "DANKATTN_NC_LORAS", True)
        elif "loras" in toml_model:
            entries = []
            for item in toml_model["loras"]:
                lpath = str(_expand_path(item["path"], toml_dir))
                sval = str(item["scale"]) if "scale" in item else None
                entries.append(LoraEntry(name=item["name"], path=lpath, scale=sval))
            errs = validate_lora_entries(entries, model_id=model_id)
            if errs:
                raise ConfigError(errs[0])
            loras = tuple(entries)
            settings["loras"] = Setting(serialize_loras(loras), "toml", f"models.{toml_model_key}.loras", True)

        # LoRA decode-only mode
        if cli_args.get("lora_mode") is not None and cli_args["lora_mode"] != "auto":
            settings["lora_decode_only"] = Setting(cli_args["lora_mode"] == "decode-only", "cli", "--lora-mode", True)
        elif env.get("DANKATTN_NC_LORA_DECODE_ONLY", "").strip() != "":
            settings["lora_decode_only"] = Setting(
                _parse_bool_env(env["DANKATTN_NC_LORA_DECODE_ONLY"]), "env", "DANKATTN_NC_LORA_DECODE_ONLY", True,
            )
        elif "lora_decode_only" in toml_model:
            settings["lora_decode_only"] = Setting(
                bool(toml_model["lora_decode_only"]), "toml", f"models.{toml_model_key}.lora_decode_only", True,
            )
        else:
            settings["lora_decode_only"] = Setting(len(loras) >= 2, "profile", "auto", False)

        # SSD cache
        toml_ssd = toml_model.get("ssd_cache", {})
        if cli_args.get("kv_dir"):
            settings["ssd_cache.dir"] = Setting(str(Path(cli_args["kv_dir"]).expanduser()), "cli", "--kv-dir", True)
        elif env.get("DANKATTN_NC_KV_DIR", "").strip():
            settings["ssd_cache.dir"] = Setting(str(Path(env["DANKATTN_NC_KV_DIR"]).expanduser()), "env", "DANKATTN_NC_KV_DIR", True)
        elif toml_ssd.get("enabled", True) and "dir" in toml_ssd:
            settings["ssd_cache.dir"] = Setting(
                str(_expand_path(toml_ssd["dir"], toml_dir)), "toml", f"models.{toml_model_key}.ssd_cache.dir", True,
            )
        else:
            settings["ssd_cache.dir"] = Setting(None, "profile", "disabled", False)

        if cli_args.get("kv_disk_gib") is not None:
            settings["ssd_cache.disk_gib"] = Setting(int(cli_args["kv_disk_gib"]), "cli", "--kv-disk-gib", True)
        elif env.get("DANKATTN_NC_KV_DISK_GIB", "").strip():
            settings["ssd_cache.disk_gib"] = Setting(int(env["DANKATTN_NC_KV_DISK_GIB"]), "env", "DANKATTN_NC_KV_DISK_GIB", True)
        elif "disk_gib" in toml_ssd:
            settings["ssd_cache.disk_gib"] = Setting(int(toml_ssd["disk_gib"]), "toml", f"models.{toml_model_key}.ssd_cache.disk_gib", True)
        else:
            settings["ssd_cache.disk_gib"] = Setting(64, "profile", "default", False)

        if env.get("DANKATTN_NC_KV_MIN_TOKENS", "").strip():
            settings["ssd_cache.min_tokens"] = Setting(int(env["DANKATTN_NC_KV_MIN_TOKENS"]), "env", "DANKATTN_NC_KV_MIN_TOKENS", True)
        elif "min_tokens" in toml_ssd:
            settings["ssd_cache.min_tokens"] = Setting(int(toml_ssd["min_tokens"]), "toml", f"models.{toml_model_key}.ssd_cache.min_tokens", True)
        else:
            settings["ssd_cache.min_tokens"] = Setting(1024, "profile", "default", False)

        if env.get("DANKATTN_NC_KV_CODEC", "").strip():
            settings["ssd_cache.codec"] = Setting(env["DANKATTN_NC_KV_CODEC"].strip(), "env", "DANKATTN_NC_KV_CODEC", True)
        elif "codec" in toml_ssd:
            settings["ssd_cache.codec"] = Setting(str(toml_ssd["codec"]), "toml", f"models.{toml_model_key}.ssd_cache.codec", True)
        else:
            settings["ssd_cache.codec"] = Setting("lz4", "profile", "default", False)

        if settings["ssd_cache.dir"].value and settings["lanes"].value == 1:
            warnings.append(
                Diagnostic("NC_SSD_SINGLE_SLOT", "warn", "SSD cache is inactive when NemoChonk runs in single-slot mode (lanes=1).")
            )

        # Tier-3 internal overrides. Resolve legacy admission entries once, with their original provenance.
        toml_int = toml_model.get("internal", {})
        for ikey, ispec in NC_INTERNAL_FIELDS.items():
            admission = ikey in NC_ADMISSION_FIELDS
            legacy = toml_env.pop(ispec.env_var, None) if admission else None
            raw = env.get(ispec.env_var)
            if raw is not None and (admission or raw.strip()):
                parsed = parse_nc_internal_env(ispec, raw)
                internal[ikey] = Setting(parsed, "env", ispec.env_var, True)
            elif ikey in toml_int:
                internal[ikey] = Setting(toml_int[ikey], "toml", f"models.{toml_model_key}.internal.{ikey}", True)
            elif legacy is not None:
                parsed = parse_nc_internal_env(ispec, legacy)
                internal[ikey] = Setting(parsed, "toml", f"models.{toml_model_key}.env.{ispec.env_var}", True)
            elif ikey == "admit_shared" and settings["lanes"].value != 1:
                internal[ikey] = Setting(True, "engine", "paged default", False)
            elif ikey == "mtp_lmhead" and pack_variant == "prime-v2":
                # Unified Tier-1 serving default for Prime v2 across run/serve/router!
                internal[ikey] = Setting("32k", "profile", "prime-v2-default", False)

        # Emit targeted warnings for specific Tier-3 flags
        for ikey, setting in internal.items():
            ispec = NC_INTERNAL_FIELDS[ikey]
            if setting.explicit and ispec.warn_code and setting.value:
                warnings.append(Diagnostic(ispec.warn_code, "warn", ispec.warn_message or ""))

    # Raw env escape hatch from TOML [models.<m>.env]
    for rk, rv in toml_env.items():
        if rk in env:
            raw_env_map[rk] = Setting(env[rk], "env", rk, True)
        else:
            raw_env_map[rk] = Setting(rv, "toml", f"models.{toml_model_key}.env.{rk}", True)

    return ResolvedConfig(
        model=model_name,
        family=family,
        model_id=model_id,
        config_path=cfg_path,
        profile_name=profile_name,
        pack_variant=pack_variant,
        settings=settings,
        internal=internal,
        raw_env=raw_env_map,
        loras=loras,
        warnings=tuple(warnings),
        hardware=hw,
    )


def build_launch_plan(resolved: ResolvedConfig, *, root: Path | None = None) -> LaunchPlan:
    """Build the immutable LaunchPlan (frontend args + exact engine env/unset_env)."""
    repo_root = root if root is not None else Path(__file__).resolve().parents[1]
    meta = FAMILY_DEFAULTS[resolved.family]
    server_script = repo_root / meta["server_script"]
    engine_binary = repo_root / meta["binary"]
    pack_path = Path(str(resolved.settings["pack"].value))
    port = int(resolved.settings["port"].value)
    cap = int(resolved.settings["cap"].value)
    idle_unload = float(resolved.settings["idle_unload"].value)

    frontend_args: list[str] = [
        "--pack", str(pack_path),
        "--engine", str(engine_binary),
        "--port", str(port),
        "--cap", str(cap),
        "--idle-unload", str(idle_unload),
    ]
    if resolved.model_id:
        frontend_args.extend(["--model-id", resolved.model_id])
    if not resolved.settings["speculation"].value:
        frontend_args.append("--no-spec")

    engine_env: dict[str, str] = {}
    unset_env: set[str] = set()

    if resolved.family == "nemochonk":
        engine_env["NEMOCHONK_CAP"] = str(cap)
        engine_env["DANKATTN_CAP"] = str(cap)
        engine_env["NEMOCHONK_PORT"] = str(port)

        # CRITICAL: never materialize lanes="auto" into DANKATTN_NC_LANES!
        lanes_s = resolved.settings["lanes"]
        if lanes_s.value == "auto":
            unset_env.add("DANKATTN_NC_LANES")
        else:
            engine_env["DANKATTN_NC_LANES"] = str(lanes_s.value)

        for key, env_name in (
            ("resume", "DANKATTN_NC_RESUME"),
            ("prefix_cache", "DANKATTN_NC_PREFIX"),
            ("adaptive", "DANKATTN_NC_ADAPTIVE"),
            ("lora_decode_only", "DANKATTN_NC_LORA_DECODE_ONLY"),
        ):
            s = resolved.settings[key]
            if s.explicit:
                engine_env[env_name] = _fmt_bool_env(bool(s.value))

        if resolved.loras:
            engine_env["DANKATTN_NC_LORAS"] = serialize_loras(resolved.loras)

        ssd_dir = resolved.settings["ssd_cache.dir"]
        if ssd_dir.value:
            engine_env["DANKATTN_NC_KV_DIR"] = str(ssd_dir.value)
            if resolved.settings["ssd_cache.disk_gib"].explicit:
                engine_env["DANKATTN_NC_KV_DISK_GIB"] = str(resolved.settings["ssd_cache.disk_gib"].value)
            if resolved.settings["ssd_cache.min_tokens"].explicit:
                engine_env["DANKATTN_NC_KV_MIN_TOKENS"] = str(resolved.settings["ssd_cache.min_tokens"].value)
            if resolved.settings["ssd_cache.codec"].explicit:
                engine_env["DANKATTN_NC_KV_CODEC"] = str(resolved.settings["ssd_cache.codec"].value)
        elif ssd_dir.explicit:
            unset_env.add("DANKATTN_NC_KV_DIR")

        # Internal overrides + unified Prime v2 mtp_lmhead=32k default
        for ikey, s in resolved.internal.items():
            if s.source == "engine":
                continue  # Leave paged defaults to the engine after automatic lane sizing.
            ispec = NC_INTERNAL_FIELDS[ikey]
            if ispec.kind == "bool":
                engine_env[ispec.env_var] = _fmt_bool_env(bool(s.value))
            elif ispec.kind == "float" and float(s.value).is_integer():
                engine_env[ispec.env_var] = str(int(s.value))
            else:
                engine_env[ispec.env_var] = str(s.value)

    elif resolved.family == "qwen":
        engine_env["DANKATTN_CAP"] = str(cap)
        engine_env["DANKATTN_KV8"] = _fmt_bool_env(bool(resolved.settings["kv8"].value))
        q_lanes = int(resolved.settings["lanes"].value)
        engine_env["DANKATTN_LANES"] = str(q_lanes)
        if q_lanes > 0:
            engine_env["DANKATTN_LANE_CAP"] = str(resolved.settings["side_cap"].value)
            engine_env["DANKATTN_POOL"] = "1"

    for rk, rs in resolved.raw_env.items():
        engine_env[rk] = str(rs.value)

    return LaunchPlan(
        config=resolved,
        server_script=server_script,
        engine_binary=engine_binary,
        pack_path=pack_path,
        port=port,
        cap=cap,
        idle_unload=idle_unload,
        frontend_args=tuple(frontend_args),
        engine_env=engine_env,
        unset_env=frozenset(unset_env),
    )
