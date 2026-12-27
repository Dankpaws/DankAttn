"""Declarative configuration schema, model registry, and tier classification.

Stdlib-only single source of truth shared by config resolution, validation,
`.env` import, `dankattn config show`, `dankattn doctor`, and the HTTP servers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    aliases: tuple[str, ...]
    default_port: int
    pack_dirname: str
    model_id: str | None
    hf_repo: str
    active: bool
    binary: str
    build_target: str
    server_script: str
    log_filename: str


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="qwen4-35b-prime",
        family="qwen",
        aliases=("qwen4-prime", "qwen4-35b-prime", "qwen4-35b-a3b-prime", "prime"),
        default_port=8344,
        pack_dirname="pack-qwen4-35b-prime",
        model_id="qwen4-35b-a3b",
        hf_repo="Dankpaws/Qwen4-35B-A3B-DankAttn-Prime",
        active=True,
        binary="build/dankattn",
        build_target="qwen4",
        server_script="server/dankattn_server.py",
        log_filename="qwen4-server.log",
    ),
    ModelSpec(
        name="qwen4-35b",
        family="qwen",
        aliases=("qwen4", "qwen4-35b", "qwen4-35b-a3b"),
        default_port=8344,
        pack_dirname="pack-qwen4-35b-w4g64-cal",
        model_id="qwen4-35b-a3b",
        hf_repo="Dankpaws/Qwen4-35B-A3B-DankAttn-w4g64",
        active=True,
        binary="build/dankattn",
        build_target="qwen4",
        server_script="server/dankattn_server.py",
        log_filename="qwen4-server.log",
    ),
    ModelSpec(
        name="nemochonk",
        family="nemochonk",
        aliases=("nemochonk", "nemochonk-nano", "mistral-5-nano"),
        default_port=8345,
        pack_dirname="nemochonk-pack",
        model_id="nemochonk",
        hf_repo="Dankpaws/NemoChonk-Nano-95B-A7B-Preview-DankAttn-Prime",
        active=True,
        binary="build/dankattn-nemochonk",
        build_target="nemochonk",
        server_script="server/nemochonk_server.py",
        log_filename="nemochonk-server.log",
    ),
    ModelSpec(
        name="qwen4-35b-w8",
        family="qwen",
        aliases=("qwen4-w8", "qwen4-35b-w8", "qwen4-35b-a3b-w8"),
        default_port=8344,
        pack_dirname="pack-qwen4-35b-e8m8-dh64",
        model_id="qwen4-35b-a3b",
        hf_repo="Dankpaws/Qwen4-35B-A3B-DankAttn-w8",
        active=False,
        binary="build/dankattn",
        build_target="qwen4",
        server_script="server/dankattn_server.py",
        log_filename="qwen4-server.log",
    ),
    ModelSpec(
        name="inkling2",
        family="inkling2",
        aliases=("inkling2", "inkling", "inkling-2-mini", "ink"),
        default_port=8342,
        pack_dirname="pack-inkling2-mini-w8",
        model_id="inkling-2-mini",
        hf_repo="Dankpaws/Inkling-2-Mini-DankAttn-w8",
        active=False,
        binary="build/dankattn-inkling2",
        build_target="inkling2",
        server_script="server/inkling2_server.py",
        log_filename="inkling2-server.log",
    ),
    ModelSpec(
        name="hy4",
        family="hy4",
        aliases=("hy4", "hy4-flash", "hy4-v4"),
        default_port=8341,
        pack_dirname="pack-v4-h128-w6",
        model_id="hy4-flash",
        hf_repo="Dankpaws/Hy4-flash-DankAttn-v4-h128-w6",
        active=False,
        binary="build/dankattn-hy4",
        build_target="hy4",
        server_script="server/hy4_server.py",
        log_filename="hy4-server.log",
    ),
    ModelSpec(
        name="hy4-v3",
        family="hy4",
        aliases=("hy4-v3",),
        default_port=8341,
        pack_dirname="pack-g64-gptq-v3",
        model_id="hy4-flash",
        hf_repo="Dankpaws/Hy4-flash-DankAttn-g64-gptq-v3",
        active=False,
        binary="build/dankattn-hy4",
        build_target="hy4",
        server_script="server/hy4_server.py",
        log_filename="hy4-server.log",
    ),
    ModelSpec(
        name="ernie55",
        family="ernie55",
        aliases=("ernie55", "ernie", "ernie-5.5", "ernie-5.5-flash"),
        default_port=8343,
        pack_dirname="pack-ernie55-w2-g32-w8attn",
        model_id="ernie-5.5-flash",
        hf_repo="Dankpaws/ERNIE-5.5-Flash-Preview-DankAttn-w2-g32",
        active=False,
        binary="build/dankattn-ernie55",
        build_target="ernie55",
        server_script="server/ernie55_server.py",
        log_filename="ernie55-server.log",
    ),
)

MODEL_BY_NAME: dict[str, ModelSpec] = {m.name: m for m in MODELS}
ALIAS_TO_MODEL: dict[str, ModelSpec] = {
    alias: m for m in MODELS for alias in m.aliases
}

FAMILY_DEFAULTS: dict[str, dict[str, Any]] = {
    "qwen": {"port": 8344, "binary": "build/dankattn", "build_target": "qwen4", "server_script": "server/dankattn_server.py", "log": "qwen4-server.log"},
    "nemochonk": {"port": 8345, "binary": "build/dankattn-nemochonk", "build_target": "nemochonk", "server_script": "server/nemochonk_server.py", "log": "nemochonk-server.log"},
    "inkling2": {"port": 8342, "binary": "build/dankattn-inkling2", "build_target": "inkling2", "server_script": "server/inkling2_server.py", "log": "inkling2-server.log"},
    "hy4": {"port": 8341, "binary": "build/dankattn-hy4", "build_target": "hy4", "server_script": "server/hy4_server.py", "log": "hy4-server.log"},
    "ernie55": {"port": 8343, "binary": "build/dankattn-ernie55", "build_target": "ernie55", "server_script": "server/ernie55_server.py", "log": "ernie55-server.log"},
}

PACK_FORMAT_TO_FAMILY: dict[str, str] = {
    "opus-pack-v0": "qwen",
    "dankattn-inkling2-v1": "inkling2",
    "opus-hy4-pack-v0": "hy4",
    "nemochonk": "nemochonk",
    "dankattn-ernie55-v1": "ernie55",
}

VALID_PROFILES = ("default", "single-stream", "multi-agent")

# Top-level TOML keys
ROOT_KEYS = frozenset({"version", "default_model", "server", "router", "models"})
SERVER_KEYS = frozenset({"idle_unload", "max_body_mb", "allow_hosts", "allow_local_media"})
ROUTER_KEYS = frozenset({"port", "models_dir"})

# Per-model public TOML keys by family
COMMON_MODEL_KEYS = frozenset({
    "pack", "model_id", "port", "cap", "lanes", "profile",
    "idle_unload", "speculation", "internal", "env",
})
FAMILY_MODEL_KEYS: dict[str, frozenset[str]] = {
    "nemochonk": COMMON_MODEL_KEYS | frozenset({
        "resume", "prefix_cache", "adaptive", "lora_decode_only",
        "loras", "ssd_cache",
    }),
    "qwen": COMMON_MODEL_KEYS | frozenset({
        "side_cap", "kv8", "thinking_budget", "ssd_cache",
    }),
    "inkling2": COMMON_MODEL_KEYS | frozenset({
        "side_cap", "power", "eco_draft", "thinking_budget",
    }),
    "hy4": COMMON_MODEL_KEYS | frozenset({
        "side_cap", "thinking_budget",
    }),
    "ernie55": COMMON_MODEL_KEYS,
}

NC_SSD_CACHE_KEYS = frozenset({"enabled", "dir", "disk_gib", "min_tokens", "codec"})
QWEN_SSD_CACHE_KEYS = frozenset({"enabled", "dir", "disk_gb", "free_gb"})
LORA_ITEM_KEYS = frozenset({"name", "path", "scale"})


@dataclass(frozen=True)
class InternalFieldSpec:
    key: str
    env_var: str
    kind: str  # "bool", "int", "float", "enum", "uint32"
    min_val: float | None = None
    max_val: float | None = None
    choices: tuple[str, ...] = ()
    warn_code: str | None = None
    warn_message: str | None = None


NC_MTP_LMHEAD_CHOICES = ("0", "bf16", "auto", "1", "mxfp4", "nf4", "w4", "16k", "32k", "64k")

# These scheduler controls were previously only available through [models.nemochonk.env].
NC_ADMISSION_FIELDS: dict[str, InternalFieldSpec] = {
    "admit_max": InternalFieldSpec("admit_max", "DANKATTN_NC_ADMIT_MAX", "int", 1, 16),
    "admit_prefills": InternalFieldSpec("admit_prefills", "DANKATTN_NC_ADMIT_PREFILLS", "int", 1, 16),
    "admit_adaptive": InternalFieldSpec("admit_adaptive", "DANKATTN_NC_ADMIT_ADAPTIVE", "bool"),
    "admit_prefix": InternalFieldSpec("admit_prefix", "DANKATTN_NC_ADMIT_PREFIX", "bool"),
    "admit_shared": InternalFieldSpec("admit_shared", "DANKATTN_NC_ADMIT_SHARED", "bool"),
}

NC_INTERNAL_FIELDS: dict[str, InternalFieldSpec] = {
    "resume_slots": InternalFieldSpec("resume_slots", "DANKATTN_NC_RESUME_SLOTS", "int", 1, 4),
    "overlap": InternalFieldSpec("overlap", "DANKATTN_NC_OVERLAP", "bool"),
    "constrained": InternalFieldSpec(
        "constrained", "DANKATTN_NC_CONSTRAINED", "bool",
        warn_code="NC_PAGED_CONSTRAINED_AR",
        warn_message="Constrained requests fall back to autoregressive decoding in paged mode.",
    ),
    "fourth_margin": InternalFieldSpec("fourth_margin", "DANKATTN_NC_FOURTH_MARGIN", "float", 0.0, None),
    "mtp_lmhead": InternalFieldSpec("mtp_lmhead", "DANKATTN_NC_MTP_LMHEAD", "enum", choices=NC_MTP_LMHEAD_CHOICES),
    "mtp_depth": InternalFieldSpec("mtp_depth", "DANKATTN_MTP_DEPTH", "int", 1, 4),
    "gdp_quant": InternalFieldSpec("gdp_quant", "DANKATTN_NC_GDP_QUANT", "enum", choices=("0", "1", "auto", "bf16", "w8", "mxfp8")),
    "four_keys": InternalFieldSpec("four_keys", "DANKATTN_NC_FOUR_KEYS", "bool"),
    "pair_index": InternalFieldSpec("pair_index", "DANKATTN_NC_PAIR_INDEX", "bool"),
    "w8_pair_mask": InternalFieldSpec("w8_pair_mask", "DANKATTN_NC_W8_PAIR_MASK", "uint32", 0, (1 << 32) - 1),
    "lane_spec_max_b": InternalFieldSpec("lane_spec_max_b", "DANKATTN_NC_LANE_SPEC_MAX_B", "int", 0, 16),
    "lane_depth": InternalFieldSpec("lane_depth", "DANKATTN_NC_LANE_DEPTH", "int", 1, 4),
    "lane_adaptive": InternalFieldSpec("lane_adaptive", "DANKATTN_NC_LANE_ADAPTIVE", "bool"),
    "lane_group_pause": InternalFieldSpec(
        "lane_group_pause", "DANKATTN_NC_LANE_GROUP_PAUSE", "bool",
        warn_code="NC_EXPERIMENTAL_GROUP_PAUSE",
        warn_message="internal.lane_group_pause=true restores the legacy group cooldown policy.",
    ),
    "ckpt_slots": InternalFieldSpec("ckpt_slots", "DANKATTN_NC_CKPT_SLOTS", "int", 0, 64),
    "pf_slice": InternalFieldSpec("pf_slice", "DANKATTN_NC_PF_SLICE", "int", 64, 8192),
    "decode_quanta": InternalFieldSpec("decode_quanta", "DANKATTN_NC_DECODE_QUANTA", "int", 1, 16),
    **NC_ADMISSION_FIELDS,
    "pool_tokens": InternalFieldSpec("pool_tokens", "DANKATTN_NC_POOL_TOKENS", "int", 256, None),
    "side_cap": InternalFieldSpec("side_cap", "DANKATTN_NC_SIDE_CAP", "int", 1, 1048576),
    "lora_think_only": InternalFieldSpec("lora_think_only", "DANKATTN_NC_LORA_THINK_ONLY", "bool"),
    "timings": InternalFieldSpec("timings", "DANKATTN_NC_TIMINGS", "bool"),
    "branch_cache": InternalFieldSpec("branch_cache", "DANKATTN_NC_BRANCH_CACHE", "bool"),
}

NC_INTERNAL_BY_ENV: dict[str, InternalFieldSpec] = {
    spec.env_var: spec for spec in NC_INTERNAL_FIELDS.values()
}

# Dead/retired env vars that have no consumer in the engine
DEAD_ENV_VARS: dict[str, str] = {
    "DANKATTN_NC_LANE_CAP": "No consumer in NemoChonk; single-slot lineage capacity uses DANKATTN_NC_SIDE_CAP.",
}

# Env vars that must never be stored in TOML [models.<m>.env]
FORBIDDEN_TOML_ENV_VARS = frozenset({
    "DANKATTN_API_KEY", "OPUS_API_KEY",
    "PYTHON", "PATH", "HOME", "DANKATTN_HOME",
    "LD_PRELOAD", "DYLD_INSERT_LIBRARIES", "DYLD_LIBRARY_PATH", "PYTHONPATH",
    "_DANKATTN_NC_REPORT",
})

# NemoChonk env vars that are already the automatic Prime v2 default (used by --normalize-defaults)
NC_AUTO_REDUNDANT_DEFAULTS: dict[str, tuple[str, str]] = {
    "NEMOCHONK_CAP": ("1048576", "matches default 1M context"),
    "NEMOCHONK_PORT": ("8345", "matches default NemoChonk port"),
    "DANKATTN_NC_PREFIX": ("1", "enabled by default"),
    "DANKATTN_NC_ADMIT_SHARED": ("1", "enabled by default in paged mode"),
    "DANKATTN_NC_RESUME_SLOTS": ("3", "matches default single-slot resume count"),
    "DANKATTN_NC_FOURTH_MARGIN": ("0", "matches default fourth-token margin"),
    "DANKATTN_NC_LANE_DEPTH": ("1", "matches default lane depth"),
    "DANKATTN_NC_KV_DISK_GIB": ("64", "matches default 64 GiB SSD quota"),
    "DANKATTN_NC_KV_MIN_TOKENS": ("1024", "matches default 1,024-token SSD threshold"),
}
