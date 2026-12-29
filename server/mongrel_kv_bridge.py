# SPDX-License-Identifier: MIT
"""Fail-closed MongrelKV integration for DankAttn HTTP servers.

Consumes the canonical ``mongrelkv`` package (https://github.com/VisorCraft/MongrelKV)
directly with zero duplicated wire codec or security code.
"""

from __future__ import annotations

import json
import os
import re
import stat
import threading
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from mongrelkv import (
        MHSP_LAYER_TYPE_GDN,
        MHSP_LAYER_TYPE_MTP,
        MHSP_LAYER_TYPE_QSA,
        CascadeStatePage,
        LoadedMongrelKVPage,
        MongrelKVError,
        MongrelKVPage,
        Qwen4StatePage,
        compute_mongrelkv_cache_key,
        extract_chat_system_prompt,
        load_mongrelkv_page,
        parse_mongrelkv_page,
        verify_effective_system_prompt,
        verify_local_model_base_fingerprint,
        verify_page_security,
    )
    from mongrelkv.security import (
        MAX_MANIFEST_BYTES,
        MAX_MONGREL_KV_BLOB_BYTES,
        _open_confined_parent_dirfd,
        _read_confined_leaf,
        parse_strict_json_object,
    )

    HAS_MONGRELKV = True
except ImportError:
    HAS_MONGRELKV = False
    MHSP_LAYER_TYPE_GDN = 1
    MHSP_LAYER_TYPE_MTP = 3
    MHSP_LAYER_TYPE_QSA = 2
    CascadeStatePage = None
    LoadedMongrelKVPage = None
    MongrelKVError = ValueError
    MongrelKVPage = None
    Qwen4StatePage = None
    compute_mongrelkv_cache_key = None
    extract_chat_system_prompt = None
    load_mongrelkv_page = None
    parse_mongrelkv_page = None
    verify_effective_system_prompt = None
    verify_local_model_base_fingerprint = None
    verify_page_security = None
    MAX_MANIFEST_BYTES = 4 * 1024 * 1024
    MAX_MONGREL_KV_BLOB_BYTES = 256 * 1024 * 1024
    _open_confined_parent_dirfd = None
    _read_confined_leaf = None
    parse_strict_json_object = None

MONGRELKV_SALT_PREFIX = "mongrelkv:"
STANDARD_SALT_PREFIX = "standard:"
MAX_HMAC_KEY_FILE_BYTES = 4096
_DISABLED_EFFORTS = frozenset({"off", "none"})
_DISABLED_THINKING_MODES = frozenset({"off", "none", "disabled"})

_MONGRELKV_OPTION_KEYS = frozenset(
    {
        "page",
        "page_handle",
        "pos_offset",
        "expected_crc32",
        "expected_sha256",
        "expected_system_prompt_sha256",
        "expected_base_fingerprint",
        "expected_tokenizer_fingerprint",
        "expected_adapter_fingerprint",
        "strict_bolt_geometry",
        "tenant_id",
    }
)
_HANDLE_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_MAX_RESIDENT_PAGES = 64

_MEDIA_BLOCK_TYPES = frozenset(
    {
        "image",
        "image_url",
        "input_image",
        "video",
        "video_url",
        "input_video",
        "audio",
        "audio_url",
        "input_audio",
        "document",
        "file",
    }
)


class MongrelKVRequestError(ValueError):
    """Fail-closed HTTP 400 validation error for MongrelKV requests."""


@dataclass(frozen=True)
class MongrelKVRequestOptions:
    page: str = ""
    page_handle: str | None = None
    pos_offset: int = 0
    expected_crc32: int | str | None = None
    expected_sha256: str | None = None
    expected_system_prompt_sha256: str | None = None
    expected_base_fingerprint: str | None = None
    expected_tokenizer_fingerprint: str | None = None
    expected_adapter_fingerprint: str | None = None
    strict_bolt_geometry: bool = False
    tenant_id: str | None = None


def load_hmac_key_file(path: str | Path) -> bytes:
    """Load an HMAC verification key from a 0600 regular file with O_NOFOLLOW."""
    key_path = str(path).strip()
    if not key_path:
        raise ValueError("--mongrel-kv-hmac-key-file path must be non-empty")
    flags = os.O_RDONLY
    for flag_name in ("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC"):
        flags |= getattr(os, flag_name, 0)
    try:
        fd = os.open(key_path, flags)
    except OSError as exc:
        raise ValueError(
            f"Failed to open --mongrel-kv-hmac-key-file {key_path!r} safely: {exc}"
        ) from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(
                f"--mongrel-kv-hmac-key-file must be a regular file: {key_path!r}"
            )
        if (st.st_mode & 0o077) != 0:
            raise ValueError(
                f"--mongrel-kv-hmac-key-file {key_path!r} must have owner-only permissions (0600)"
            )
        if st.st_size > MAX_HMAC_KEY_FILE_BYTES:
            raise ValueError(
                f"--mongrel-kv-hmac-key-file {key_path!r} exceeds {MAX_HMAC_KEY_FILE_BYTES} bytes"
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, MAX_HMAC_KEY_FILE_BYTES + 1 - total)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_HMAC_KEY_FILE_BYTES:
                raise ValueError(
                    f"--mongrel-kv-hmac-key-file {key_path!r} exceeds {MAX_HMAC_KEY_FILE_BYTES} bytes"
                )
            chunks.append(chunk)
    finally:
        os.close(fd)
    key = b"".join(chunks).rstrip(b"\r\n")
    if not key:
        raise ValueError(f"--mongrel-kv-hmac-key-file {key_path!r} is empty")
    return key


@dataclass(frozen=True)
class MongrelKVServerPolicy:
    """Server-wide MongrelKV policy (disabled by default when allowed_dir is empty)."""

    allowed_dir: str = ""
    hmac_key: bytes | None = None
    supported_arch: str = (
        ""  # "qwen4" for build/dankattn; "" fails closed on all others
    )
    pack_dir: str | None = None
    cap: int = 131072
    pack_config: Mapping[str, Any] | None = None

    @classmethod
    def from_cli(
        cls,
        *,
        allowed_dir: str | None,
        hmac_key: str | bytes | None = None,
        hmac_key_file: str | Path | None = None,
        supported_arch: str,
        pack_dir: str | None = None,
        cap: int = 131072,
    ) -> MongrelKVServerPolicy:
        norm_dir = (allowed_dir or "").strip()
        if norm_dir:
            if not os.path.isdir(norm_dir):
                raise ValueError(
                    f"--enable-mongrel-kv-dir must point to an existing directory: {norm_dir!r}"
                )
            norm_dir = os.path.realpath(norm_dir)
        key_bytes: bytes | None = None
        if isinstance(hmac_key, bytes):
            key_bytes = hmac_key or None
        elif isinstance(hmac_key, str) and hmac_key:
            key_bytes = hmac_key.encode("utf-8")
        key_file_str = str(hmac_key_file).strip() if hmac_key_file is not None else ""
        if key_file_str:
            file_key = load_hmac_key_file(key_file_str)
            if key_bytes is not None and key_bytes != file_key:
                raise ValueError(
                    "--mongrel-kv-hmac-key conflicts with --mongrel-kv-hmac-key-file"
                )
            key_bytes = file_key
        if not norm_dir and key_bytes is not None:
            raise ValueError(
                "--mongrel-kv-hmac-key / --mongrel-kv-hmac-key-file requires --enable-mongrel-kv-dir"
            )
        pack_cfg = _load_pack_config(pack_dir) if pack_dir else None
        return cls(
            allowed_dir=norm_dir,
            hmac_key=key_bytes,
            supported_arch=supported_arch,
            pack_dir=pack_dir,
            cap=int(cap),
            pack_config=pack_cfg,
        )


@dataclass(frozen=True)
class PreparedMongrelKV:
    """Verified MongrelKV page payload ready to transmit over OPUS FLAG_MONGREL_KV."""

    wire_bytes: bytes
    pos_offset: int
    n_pos: int
    page_sha256: str
    cache_salt: str
    page_ref: str
    tenant_id: str | None = None


def _load_pack_config(pack_dir: str) -> dict[str, Any] | None:
    """Load Qwen4 pack config from manifest.json['config'] (fallback config.json) + ngram.json."""
    base = Path(pack_dir)
    cfg: dict[str, Any] | None = None

    manifest_path = base / "manifest.json"
    if manifest_path.is_file():
        try:
            raw_man = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw_man = None
        if isinstance(raw_man, dict) and isinstance(raw_man.get("config"), dict):
            cfg = dict(raw_man["config"])

    if cfg is None:
        cfg_path = base / "config.json"
        if cfg_path.is_file():
            try:
                raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raw_cfg = None
            if isinstance(raw_cfg, dict):
                cfg = dict(raw_cfg)

    if cfg is None:
        return None

    ngram_path = base / "ngram.json"
    ple_ngram = 3
    if ngram_path.is_file():
        try:
            raw_ng = json.loads(ngram_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw_ng = None
        if isinstance(raw_ng, dict):
            ns = raw_ng.get("ngram_size")
            if isinstance(ns, int) and not isinstance(ns, bool) and ns > 0:
                ple_ngram = ns
    cfg["_pack_ple_ngram"] = ple_ngram
    return cfg


def escape_untrusted_cache_salt(cache_salt: str | None) -> str | None:
    """Escape caller-supplied cache salts starting with the MongrelKV namespace prefix."""
    if cache_salt is None:
        return None
    if cache_salt.startswith(MONGRELKV_SALT_PREFIX):
        return f"{STANDARD_SALT_PREFIX}{cache_salt}"
    return cache_salt


def mongrel_kv_capabilities(policy: MongrelKVServerPolicy | None) -> dict[str, Any]:
    """Return dynamic, truthful MongrelKV capability metadata for GET /props (zero hardcoded layers)."""
    if (
        policy is None
        or not policy.allowed_dir
        or policy.supported_arch != "qwen4"
        or not HAS_MONGRELKV
    ):
        return {
            "supports_mongrel_kv": False,
            "supports_mongrel_kv_hybrid": False,
            "mongrel_kv_format": "",
            "mongrel_kv_attn_layers": [],
            "mongrel_kv_recr_layers": [],
            "mongrel_kv_page_cache": False,
        }
    attn_layers: list[int] = []
    recr_layers: list[int] = []
    cfg = policy.pack_config if isinstance(policy.pack_config, Mapping) else {}
    tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), Mapping) else cfg
    raw_lt = tcfg.get("layer_types") if isinstance(tcfg, Mapping) else None
    if isinstance(raw_lt, list):
        for idx, kind in enumerate(raw_lt):
            if str(kind) == "linear_attention":
                recr_layers.append(idx)
            else:
                attn_layers.append(idx)
    has_local_bfp = bool(
        policy.pack_dir
        and (Path(policy.pack_dir) / "mindfall_base_fingerprint.json").exists()
    )
    return {
        "supports_mongrel_kv": True,
        "supports_mongrel_kv_hybrid": True,
        "mongrel_kv_format": "mhsp",
        "mongrel_kv_attn_layers": attn_layers,
        "mongrel_kv_recr_layers": recr_layers,
        "mongrel_kv_page_cache": policy.hmac_key is None and not has_local_bfp,
    }


@dataclass(frozen=True)
class ResidentMongrelKVPage:
    handle: str
    tenant_id: str
    page_format: str
    sha256: str
    crc32: int
    n_pos: int
    wire_bytes: bytes


class MongrelKVPageStore:
    """Bounded, tenant-isolated in-memory resident page cache for /v1/mongrelkv/pages."""

    def __init__(
        self,
        max_bytes: int = MAX_MONGREL_KV_BLOB_BYTES,
        max_pages: int = _MAX_RESIDENT_PAGES,
    ) -> None:
        self._lock = threading.Lock()
        self._max_bytes = max_bytes
        self._max_pages = max_pages
        self._total_bytes = 0
        self._pages: dict[tuple[str, str], ResidentMongrelKVPage] = {}

    def register(
        self,
        wire_bytes: bytes,
        *,
        policy: MongrelKVServerPolicy | None,
        tenant_id: str = "",
        handle: str | None = None,
    ) -> ResidentMongrelKVPage:
        if not HAS_MONGRELKV:
            raise MongrelKVRequestError("MongrelKV requires the 'mongrelkv' Python package")
        if policy is None or not policy.allowed_dir:
            raise MongrelKVRequestError(
                "MongrelKV page cache is disabled; start server with --enable-mongrel-kv-dir"
            )
        if policy.supported_arch != "qwen4":
            raise MongrelKVRequestError(
                f"MongrelKV is not supported on model architecture {policy.supported_arch or 'unknown'!r}"
            )
        has_local_bfp = bool(
            policy.pack_dir
            and (Path(policy.pack_dir) / "mindfall_base_fingerprint.json").exists()
        )
        if policy.hmac_key is not None or has_local_bfp:
            raise MongrelKVRequestError(
                "Resident binary page upload cannot satisfy HMAC/base_fingerprint manifest policy; use disk page_path with authenticated manifest"
            )
        if not isinstance(tenant_id, str) or "\x00" in tenant_id or len(tenant_id) > 256:
            raise MongrelKVRequestError("invalid tenant_id")
        if not wire_bytes or len(wire_bytes) > self._max_bytes:
            raise MongrelKVRequestError("MongrelKV page payload empty or exceeds 256 MiB ceiling")
        try:
            page = parse_mongrelkv_page(wire_bytes)
            sha_hex, crc_val = verify_page_security(wire_bytes, page)
        except MongrelKVError as exc:
            raise MongrelKVRequestError(str(exc)) from exc
        if not isinstance(page, Qwen4StatePage):
            raise MongrelKVRequestError(
                f"Unsupported architecture: {type(page).__name__} pages are not supported on Qwen4 (expected MHSP)"
            )
        _validate_qwen4_pack_geometry(page, policy.pack_config)
        n_pos = int(page.envelope.n_pos)
        if n_pos + 9 > policy.cap:
            raise MongrelKVRequestError(f"MHSP prefix ({n_pos}) exceeds serving context capacity ({policy.cap})")
        if handle is not None:
            if not isinstance(handle, str) or not _HANDLE_RE.match(handle):
                raise MongrelKVRequestError("invalid page handle")
            hid = handle
        else:
            hid = f"mkp_{uuid.uuid4().hex[:24]}"
        entry = ResidentMongrelKVPage(
            handle=hid,
            tenant_id=tenant_id,
            page_format="mhsp",
            sha256=sha_hex,
            crc32=crc_val,
            n_pos=n_pos,
            wire_bytes=bytes(wire_bytes),
        )
        key = (tenant_id, hid)
        with self._lock:
            old = self._pages.get(key)
            delta = len(wire_bytes) - (len(old.wire_bytes) if old else 0)
            if old is None and len(self._pages) >= self._max_pages:
                raise MongrelKVRequestError("resident MongrelKV page cache full (max page count)")
            if self._total_bytes + delta > self._max_bytes:
                raise MongrelKVRequestError("resident MongrelKV page cache full (byte budget)")
            self._pages[key] = entry
            self._total_bytes += delta
        return entry

    def get(self, tenant_id: str, handle: str) -> ResidentMongrelKVPage | None:
        with self._lock:
            return self._pages.get((tenant_id, handle))

    def delete(self, tenant_id: str, handle: str) -> bool:
        with self._lock:
            old = self._pages.pop((tenant_id, handle), None)
            if old is None:
                return False
            self._total_bytes -= len(old.wire_bytes)
            return True


def has_mongrel_kv_fields(body: Any) -> bool:
    """O(1) fast-path check so standard requests incur zero overhead."""
    if not isinstance(body, Mapping):
        return False
    return (
        body.get("mongrel_kv") is not None
        or body.get("mongrel_kv_page") is not None
        or body.get("mongrel_kv_page_handle") is not None
        or body.get("mongrelkv_page_handle") is not None
        or body.get("mongrel_kv_pages") is not None
        or body.get("mongrel_kv_pos_offset") is not None
    )


def reject_unsupported_mongrel_kv_fields(
    body: Any, *, endpoint: str = "/v1/responses"
) -> None:
    """Fail closed when MongrelKV fields are passed to an unsupported endpoint."""
    if has_mongrel_kv_fields(body):
        raise MongrelKVRequestError(
            f"MongrelKV injection is not supported on {endpoint}; "
            "use /v1/chat/completions, /v1/completions, or /v1/messages"
        )


def normalize_mongrel_kv_request(
    body: Mapping[str, Any],
) -> MongrelKVRequestOptions | None:
    """Parse structured and flat MongrelKV request fields, failing closed on errors."""
    if not has_mongrel_kv_fields(body):
        return None
    if body.get("mongrel_kv_pages") is not None:
        raise MongrelKVRequestError(
            "mongrel_kv_pages multi-page composition is not supported; pass a single mongrel_kv.page"
        )
    raw_mk = body.get("mongrel_kv")
    flat_page = body.get("mongrel_kv_page")
    flat_handle = body.get("mongrel_kv_page_handle")
    if flat_handle is None:
        flat_handle = body.get("mongrelkv_page_handle")
    flat_offset = body.get("mongrel_kv_pos_offset")

    if flat_offset is not None and (type(flat_offset) is not int or flat_offset < 0):
        raise MongrelKVRequestError(
            "mongrel_kv_pos_offset must be a non-negative integer"
        )
    if flat_page is not None and (not isinstance(flat_page, str) or not flat_page):
        raise MongrelKVRequestError("mongrel_kv_page must be a non-empty string")
    if flat_handle is not None and (not isinstance(flat_handle, str) or not _HANDLE_RE.match(flat_handle)):
        raise MongrelKVRequestError("mongrel_kv_page_handle must be a valid handle")

    if raw_mk is not None:
        if not isinstance(raw_mk, Mapping):
            raise MongrelKVRequestError("mongrel_kv must be a JSON object")
        unknown = set(raw_mk.keys()) - _MONGRELKV_OPTION_KEYS
        if unknown:
            raise MongrelKVRequestError(
                f"unknown mongrel_kv field(s): {sorted(unknown)}"
            )
        page = raw_mk.get("page")
        handle = raw_mk.get("page_handle")
        if (page is None) == (handle is None):
            raise MongrelKVRequestError("mongrel_kv must specify exactly one of page or page_handle")
        if page is not None and (not isinstance(page, str) or not page):
            raise MongrelKVRequestError("mongrel_kv.page must be a non-empty string")
        if handle is not None and (not isinstance(handle, str) or not _HANDLE_RE.match(handle)):
            raise MongrelKVRequestError("mongrel_kv.page_handle must be a valid handle")
        pos_offset = raw_mk.get("pos_offset", 0)
        if type(pos_offset) is not int or pos_offset < 0:
            raise MongrelKVRequestError(
                "mongrel_kv.pos_offset must be a non-negative integer"
            )
        if flat_page is not None and flat_page != page:
            raise MongrelKVRequestError(
                "mongrel_kv_page conflicts with mongrel_kv.page"
            )
        if flat_handle is not None and flat_handle != handle:
            raise MongrelKVRequestError(
                "mongrel_kv_page_handle conflicts with mongrel_kv.page_handle"
            )
        if flat_offset is not None and flat_offset != pos_offset:
            raise MongrelKVRequestError(
                "mongrel_kv_pos_offset conflicts with mongrel_kv.pos_offset"
            )
        strict_bolt = raw_mk.get("strict_bolt_geometry", False)
        if not isinstance(strict_bolt, bool):
            raise MongrelKVRequestError(
                "mongrel_kv.strict_bolt_geometry must be a boolean"
            )
        exp_crc32 = raw_mk.get("expected_crc32")
        if exp_crc32 is not None and (
            isinstance(exp_crc32, bool) or not isinstance(exp_crc32, (int, str))
        ):
            raise MongrelKVRequestError(
                "mongrel_kv.expected_crc32 must be an integer or hex string"
            )
        for str_key in (
            "expected_sha256",
            "expected_system_prompt_sha256",
            "expected_base_fingerprint",
            "expected_tokenizer_fingerprint",
            "expected_adapter_fingerprint",
        ):
            sval = raw_mk.get(str_key)
            if sval is not None and not isinstance(sval, str):
                raise MongrelKVRequestError(f"mongrel_kv.{str_key} must be a string")
        tenant_id = raw_mk.get("tenant_id")
        if tenant_id is not None:
            if not isinstance(tenant_id, str) or "\x00" in tenant_id or len(tenant_id) > 256:
                raise MongrelKVRequestError("mongrel_kv.tenant_id must be a valid string")
        return MongrelKVRequestOptions(
            page=page or "",
            page_handle=handle,
            pos_offset=pos_offset,
            expected_crc32=exp_crc32,
            expected_sha256=raw_mk.get("expected_sha256"),
            expected_system_prompt_sha256=raw_mk.get("expected_system_prompt_sha256"),
            expected_base_fingerprint=raw_mk.get("expected_base_fingerprint"),
            expected_tokenizer_fingerprint=raw_mk.get("expected_tokenizer_fingerprint"),
            expected_adapter_fingerprint=raw_mk.get("expected_adapter_fingerprint"),
            strict_bolt_geometry=strict_bolt,
            tenant_id=tenant_id,
        )

    if flat_page is not None and flat_handle is not None:
        raise MongrelKVRequestError("specify either mongrel_kv_page or mongrel_kv_page_handle, not both")
    if flat_page is None and flat_handle is None:
        raise MongrelKVRequestError(
            "mongrel_kv_pos_offset requires mongrel_kv, mongrel_kv_page, or mongrel_kv_page_handle"
        )
    flat_tenant = body.get("tenant_id")
    if flat_tenant is not None:
        if not isinstance(flat_tenant, str) or "\x00" in flat_tenant or len(flat_tenant) > 256:
            raise MongrelKVRequestError("tenant_id must be a valid string")
    return MongrelKVRequestOptions(
        page=flat_page or "",
        page_handle=flat_handle,
        pos_offset=0 if flat_offset is None else flat_offset,
        tenant_id=flat_tenant,
    )


def extract_anthropic_system_prompt(system: Any) -> str | None:
    """Strictly extract plain-text Anthropic ``system``; fail closed on non-text blocks."""
    if system is None:
        return None
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts: list[str] = []
        for item in system:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                if item.get("type") != "text" or not isinstance(item.get("text"), str):
                    raise MongrelKVRequestError(
                        "Unsupported non-text or malformed Anthropic system block "
                        "for MongrelKV verification"
                    )
                parts.append(item["text"])
            else:
                raise MongrelKVRequestError(
                    "Malformed Anthropic system block for MongrelKV verification"
                )
        return "\n".join(parts)
    raise MongrelKVRequestError(
        "Unsupported Anthropic system prompt shape for MongrelKV verification"
    )


def _content_contains_media(content: Any) -> bool:
    if content is None or isinstance(content, str):
        return False
    if isinstance(content, Mapping):
        btype = content.get("type")
        if isinstance(btype, str) and btype.lower() in _MEDIA_BLOCK_TYPES:
            return True
        for key in ("image_url", "video_url", "input_audio", "image", "video", "audio"):
            if content.get(key) is not None:
                return True
        nested = content.get("content")
        return _content_contains_media(nested) if nested is not None else False
    if isinstance(content, (list, tuple)):
        return any(_content_contains_media(item) for item in content)
    return False


def messages_contain_multimodal_media(messages: Sequence[Any] | None) -> bool:
    """Return True if any OpenAI or Anthropic message carries multimodal media."""
    if not messages:
        return False
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        for key in ("images", "videos", "audios"):
            if msg.get(key):
                return True
        if _content_contains_media(msg.get("content")):
            return True
    return False


def validate_chat_system_messages(messages: Sequence[Any] | None) -> None:
    """Fail closed if any OpenAI system/developer message contains non-text parts."""
    if not messages:
        return
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        if msg.get("role") not in ("system", "developer"):
            continue
        content = msg.get("content")
        if content is None or isinstance(content, str):
            continue
        if isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    continue
                if (
                    not isinstance(part, Mapping)
                    or part.get("type") != "text"
                    or not isinstance(part.get("text"), str)
                ):
                    raise MongrelKVRequestError(
                        "Unsupported non-text system message content block "
                        "for MongrelKV verification"
                    )
        else:
            raise MongrelKVRequestError(
                "Unsupported system message content shape for MongrelKV verification"
            )


def _check_effort_disabled(val: Any, label: str) -> None:
    if val is None:
        return
    if not isinstance(val, str) or val.strip().lower() not in _DISABLED_EFFORTS:
        raise MongrelKVRequestError(
            f"MongrelKV pages require reasoning/thinking disabled (got {label}={val!r})"
        )


def _check_budget_disabled(val: Any, label: str, *, allow_zero: bool = False) -> None:
    if val is None:
        return
    if allow_zero and type(val) is int and val == 0:
        return
    raise MongrelKVRequestError(
        f"MongrelKV pages cannot be combined with {label}={val!r}"
    )


def enforce_chat_thinking_disabled(body: Mapping[str, Any]) -> bool:
    """Fail closed on ANY thinking/reasoning/budget control or malformed chat_template_kwargs.

    Applied across ``/v1/chat/completions``, ``/v1/messages`` (pre-translation),
    and ``/v1/completions`` so no thinking knob can bypass ``enable_thinking=false``.
    """
    req_et = body.get("enable_thinking")
    if req_et is not None and req_et is not False:
        raise MongrelKVRequestError("MongrelKV pages require enable_thinking=false")
    if body.get("preserve_thinking") not in (None, False):
        raise MongrelKVRequestError(
            "MongrelKV pages cannot be combined with preserve_thinking"
        )

    if "chat_template_kwargs" in body and body.get("chat_template_kwargs") is not None:
        ctk = body.get("chat_template_kwargs")
        if not isinstance(ctk, Mapping):
            raise MongrelKVRequestError(
                "chat_template_kwargs must be a JSON object on MongrelKV requests"
            )
        if "enable_thinking" in ctk and ctk.get("enable_thinking") not in (None, False):
            raise MongrelKVRequestError("MongrelKV pages require enable_thinking=false")
        if ctk.get("preserve_thinking") not in (None, False):
            raise MongrelKVRequestError(
                "MongrelKV pages cannot be combined with chat_template_kwargs.preserve_thinking"
            )
        _check_effort_disabled(
            ctk.get("reasoning_effort"), "chat_template_kwargs.reasoning_effort"
        )
        _check_effort_disabled(ctk.get("effort"), "chat_template_kwargs.effort")
        _check_effort_disabled(ctk.get("effort_name"), "chat_template_kwargs.effort_name")
        tm = ctk.get("thinking_mode")
        if (
            tm is not None
            and tm is not False
            and (
                not isinstance(tm, str)
                or tm.strip().lower() not in _DISABLED_THINKING_MODES
            )
        ):
            raise MongrelKVRequestError(
                f"MongrelKV pages require thinking disabled (got chat_template_kwargs.thinking_mode={tm!r})"
            )
        ct_th = ctk.get("thinking")
        if ct_th is not None and ct_th is not False:
            if isinstance(ct_th, Mapping):
                ttype = ct_th.get("type")
                if not isinstance(ttype, str) or ttype.strip().lower() != "disabled":
                    raise MongrelKVRequestError(
                        f"MongrelKV pages require thinking disabled (got chat_template_kwargs.thinking={ct_th!r})"
                    )
                _check_budget_disabled(
                    ct_th.get("budget_tokens"), "chat_template_kwargs.thinking.budget_tokens"
                )
            elif (
                not isinstance(ct_th, str)
                or ct_th.strip().lower() not in _DISABLED_THINKING_MODES
            ):
                raise MongrelKVRequestError(
                    f"MongrelKV pages require thinking disabled (got chat_template_kwargs.thinking={ct_th!r})"
                )
        ct_rsn = ctk.get("reasoning")
        if ct_rsn is not None and ct_rsn is not False:
            if not isinstance(ct_rsn, Mapping) or not ct_rsn:
                raise MongrelKVRequestError(
                    f"MongrelKV pages require reasoning disabled (got chat_template_kwargs.reasoning={ct_rsn!r})"
                )
            if ct_rsn.get("enabled") not in (None, False):
                raise MongrelKVRequestError(
                    "MongrelKV pages require chat_template_kwargs.reasoning.enabled=false"
                )
            _check_effort_disabled(
                ct_rsn.get("effort"), "chat_template_kwargs.reasoning.effort"
            )
            _check_budget_disabled(
                ct_rsn.get("max_tokens"), "chat_template_kwargs.reasoning.max_tokens"
            )
            _check_budget_disabled(
                ct_rsn.get("budget_tokens"), "chat_template_kwargs.reasoning.budget_tokens"
            )
            ct_sum = ct_rsn.get("summary")
            if ct_sum is not None and (
                not isinstance(ct_sum, str) or ct_sum.strip().lower() != "none"
            ):
                raise MongrelKVRequestError(
                    f"MongrelKV pages require chat_template_kwargs.reasoning.summary disabled (got {ct_sum!r})"
                )
        ct_oc = ctk.get("output_config")
        if ct_oc is not None:
            if not isinstance(ct_oc, Mapping):
                raise MongrelKVRequestError(
                    "chat_template_kwargs.output_config must be a JSON object"
                )
            _check_effort_disabled(
                ct_oc.get("effort"), "chat_template_kwargs.output_config.effort"
            )
        for bkey in (
            "thinking_budget",
            "thinking_token_budget",
            "thinking_budget_tokens",
            "max_thinking_tokens",
            "reasoning_max_tokens",
            "reasoning_budget_tokens",
            "budget_tokens",
        ):
            _check_budget_disabled(
                ctk.get(bkey),
                f"chat_template_kwargs.{bkey}",
                allow_zero=(bkey == "thinking_budget"),
            )

    _check_effort_disabled(body.get("reasoning_effort"), "reasoning_effort")
    _check_effort_disabled(body.get("effort"), "effort")
    _check_effort_disabled(body.get("effort_name"), "effort_name")

    thinking = body.get("thinking")
    if thinking is not None and thinking is not False:
        if not isinstance(thinking, Mapping):
            raise MongrelKVRequestError(
                f"MongrelKV pages require thinking disabled (got thinking={thinking!r})"
            )
        ttype = thinking.get("type")
        if not isinstance(ttype, str) or ttype.strip().lower() != "disabled":
            raise MongrelKVRequestError(
                f"MongrelKV pages require thinking disabled (got thinking.type={ttype!r})"
            )
        _check_budget_disabled(thinking.get("budget_tokens"), "thinking.budget_tokens")

    reasoning = body.get("reasoning")
    if reasoning is not None and reasoning is not False:
        if not isinstance(reasoning, Mapping) or not reasoning:
            raise MongrelKVRequestError(
                f"MongrelKV pages require reasoning disabled (got reasoning={reasoning!r})"
            )
        if reasoning.get("enabled") not in (None, False):
            raise MongrelKVRequestError(
                "MongrelKV pages require reasoning.enabled=false"
            )
        _check_effort_disabled(reasoning.get("effort"), "reasoning.effort")
        _check_budget_disabled(reasoning.get("max_tokens"), "reasoning.max_tokens")
        _check_budget_disabled(
            reasoning.get("budget_tokens"), "reasoning.budget_tokens"
        )
        summary = reasoning.get("summary")
        if summary is not None and (not isinstance(summary, str) or summary.strip().lower() != "none"):
            raise MongrelKVRequestError(
                f"MongrelKV pages require reasoning.summary disabled (got {summary!r})"
            )

    output_cfg = body.get("output_config")
    if output_cfg is not None:
        if not isinstance(output_cfg, Mapping):
            raise MongrelKVRequestError("output_config must be a JSON object")
        _check_effort_disabled(output_cfg.get("effort"), "output_config.effort")

    _check_budget_disabled(
        body.get("thinking_budget"), "thinking_budget", allow_zero=True
    )
    for bkey in (
        "thinking_token_budget",
        "thinking_budget_tokens",
        "max_thinking_tokens",
        "reasoning_max_tokens",
        "reasoning_budget_tokens",
        "budget_tokens",
    ):
        _check_budget_disabled(body.get(bkey), bkey)

    return True


def _validate_qwen4_pack_geometry(
    page: Any, pack_config: Mapping[str, Any] | None
) -> None:
    """Validate MHSP header, layer completeness, and MoE/PLE/layer_types against Qwen4 pack."""
    hdr = page.header
    seen: set[int] = set()
    layer_types_map: dict[int, int] = {}
    for layer in page.layers:
        ltype = layer.row.layer_type
        if ltype == MHSP_LAYER_TYPE_MTP:
            continue
        lid = int(layer.row.layer_id)
        if lid < 0 or lid >= hdr.n_layers or lid in seen:
            raise MongrelKVRequestError(
                f"MHSP layer_id {lid} is out of range or duplicated"
            )
        seen.add(lid)
        layer_types_map[lid] = ltype
        if ltype == MHSP_LAYER_TYPE_QSA:
            if layer.k_bytes is None or layer.v_bytes is None or layer.indexer is None:
                raise MongrelKVRequestError(
                    f"MHSP QSA layer {lid} is missing required KV or indexer state"
                )
        elif ltype == MHSP_LAYER_TYPE_GDN and (
            layer.gdn is None or layer.gdn.conv_state is None or layer.gdn.state is None
        ):
            raise MongrelKVRequestError(
                f"MHSP GDN layer {lid} is missing required conv_state or recurrent state"
            )
    if len(seen) != hdr.n_layers:
        raise MongrelKVRequestError(
            f"MHSP page populates {len(seen)} layers, expected {hdr.n_layers}"
        )

    # DankAttn Qwen4 Metal 4 engine constants (engine/serve.inc:348-350).
    if hdr.gdn_dconv != 4:
        raise MongrelKVRequestError(
            f"MHSP gdn_dconv={hdr.gdn_dconv} mismatches DankAttn Qwen4 engine (expected 4)"
        )
    if hdr.ple_conv_k != 4:
        raise MongrelKVRequestError(
            f"MHSP ple_conv_k={hdr.ple_conv_k} mismatches DankAttn Qwen4 engine (expected 4)"
        )

    if not isinstance(pack_config, Mapping):
        return
    tcfg = (
        pack_config.get("text_config")
        if isinstance(pack_config.get("text_config"), Mapping)
        else pack_config
    )

    # Dense Qwen4 packs have num_experts == None and no PLE layers (engine/model.mm:522).
    if "num_experts" not in tcfg or tcfg.get("num_experts") is None:
        raise MongrelKVRequestError(
            "MHSP requires a MoE Qwen4 pack with PLE support; dense Qwen4 packs are unsupported"
        )

    raw_ple = tcfg.get("ple_layer_ids")
    if not isinstance(raw_ple, list) or len(raw_ple) != 1:
        raise MongrelKVRequestError(
            "Loaded Qwen4 pack must declare a single PLE layer in ple_layer_ids for MHSP hydration"
        )
    pack_ple_idx = int(raw_ple[0]) - 1  # 1-based in manifest.json (engine/model.mm:520)
    if pack_ple_idx != hdr.ple_index:
        raise MongrelKVRequestError(
            f"MHSP ple_index={hdr.ple_index} mismatches loaded Qwen4 pack PLE layer ({pack_ple_idx})"
        )

    pack_ple_ngram = int(pack_config.get("_pack_ple_ngram", 3))
    if hdr.ple_ngram != pack_ple_ngram:
        raise MongrelKVRequestError(
            f"MHSP ple_ngram={hdr.ple_ngram} mismatches loaded Qwen4 pack ({pack_ple_ngram})"
        )

    checks = (
        ("hidden_size", hdr.hidden),
        ("num_hidden_layers", hdr.n_layers),
        ("num_key_value_heads", hdr.n_kv_heads),
        ("head_dim", hdr.head_dim),
        ("vocab_size", hdr.vocab),
        ("hc_count", hdr.hc),
        ("indexer_head_dim", hdr.idx_hd),
        ("indexer_compress_ratio", hdr.idx_kpool),
        ("linear_num_key_heads", hdr.gdn_nk),
        ("linear_num_value_heads", hdr.gdn_nv),
        ("linear_key_head_dim", hdr.gdn_dk),
        ("linear_value_head_dim", hdr.gdn_dv),
        ("linear_conv_kernel_dim", hdr.gdn_dconv),
    )
    for key, expected in checks:
        val = tcfg.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val != expected:
            raise MongrelKVRequestError(
                f"MHSP {key}={expected} mismatches loaded Qwen4 pack ({val})"
            )

    raw_lt = tcfg.get("layer_types")
    if isinstance(raw_lt, list):
        if len(raw_lt) != hdr.n_layers:
            raise MongrelKVRequestError(
                f"MHSP n_layers={hdr.n_layers} mismatches pack layer_types length ({len(raw_lt)})"
            )
        # Matches engine/model.mm:648: l.attn = ![lt[i] isEqualToString:@"linear_attention"]
        is_attn = [str(x) != "linear_attention" for x in raw_lt]
        pack_qsa = sum(1 for a in is_attn if a)
        pack_gdn = hdr.n_layers - pack_qsa
        if hdr.n_qsa != pack_qsa or hdr.n_gdn != pack_gdn:
            raise MongrelKVRequestError(
                f"MHSP QSA/GDN counts ({hdr.n_qsa}/{hdr.n_gdn}) mismatch loaded Qwen4 pack ({pack_qsa}/{pack_gdn})"
            )
        for lid, ltype in layer_types_map.items():
            if is_attn[lid] and ltype != MHSP_LAYER_TYPE_QSA:
                raise MongrelKVRequestError(
                    f"MHSP layer {lid} is non-QSA, but loaded Qwen4 pack layer {lid} is attention"
                )
            if not is_attn[lid] and ltype != MHSP_LAYER_TYPE_GDN:
                raise MongrelKVRequestError(
                    f"MHSP layer {lid} is non-GDN, but loaded Qwen4 pack layer {lid} is linear_attention"
                )


def _load_confined_verified_page_and_raw_bytes(
    page_ref: str,
    *,
    allowed_dir: str,
    opts: MongrelKVRequestOptions,
    hmac_key: bytes | None,
) -> tuple[Any, bytes]:
    """Single-read descriptor-pinned confined load returning (LoadedMongrelKVPage, raw_wire_bytes).

    Uses canonical ``mongrelkv.security`` helpers directly so the exact on-disk
    verified bytes are transmitted verbatim over OPUS without TOCTOU re-reads
    or lossy re-encoding.
    """
    parent_fd, leaf, resolved = _open_confined_parent_dirfd(allowed_dir, page_ref)
    try:
        raw_blob = _read_confined_leaf(
            parent_fd, leaf, MAX_MONGREL_KV_BLOB_BYTES, page_ref, optional=False
        )
        assert raw_blob is not None
        stem = Path(leaf).stem
        raw_sidecar_bytes = _read_confined_leaf(
            parent_fd,
            f"{stem}.raw",
            MAX_MONGREL_KV_BLOB_BYTES,
            f"{stem}.raw",
            optional=True,
        )
        manifest_obj: dict[str, Any] | None = None
        raw_manifest = _read_confined_leaf(
            parent_fd,
            f"{stem}.manifest.json",
            MAX_MANIFEST_BYTES,
            f"{stem}.manifest.json",
            optional=True,
        )
        if raw_manifest is None:
            raw_manifest = _read_confined_leaf(
                parent_fd,
                f"{leaf}.manifest.json",
                MAX_MANIFEST_BYTES,
                f"{leaf}.manifest.json",
                optional=True,
            )
        if raw_manifest is not None:
            manifest_obj = parse_strict_json_object(
                raw_manifest, f"{stem}.manifest.json"
            )
    finally:
        os.close(parent_fd)

    page = parse_mongrelkv_page(
        raw_blob, strict_bolt_geometry=opts.strict_bolt_geometry
    )
    blob_sha256, blob_crc32 = verify_page_security(
        raw_blob,
        page,
        manifest=manifest_obj,
        raw_sidecar_bytes=raw_sidecar_bytes,
        expected_crc32=opts.expected_crc32,
        expected_sha256=opts.expected_sha256,
        expected_system_prompt_sha256=opts.expected_system_prompt_sha256,
        expected_base_fingerprint=opts.expected_base_fingerprint,
        expected_tokenizer_fingerprint=opts.expected_tokenizer_fingerprint,
        expected_adapter_fingerprint=opts.expected_adapter_fingerprint,
        hmac_key=hmac_key,
    )
    loaded = LoadedMongrelKVPage(
        page=page,
        sha256=blob_sha256,
        crc32=blob_crc32,
        nbytes=len(raw_blob),
        manifest=manifest_obj,
        source_path=resolved,
    )
    return loaded, raw_blob


def prepare_mongrel_kv_request(
    body: Mapping[str, Any],
    policy: MongrelKVServerPolicy | None,
    *,
    model_key: str,
    messages: Sequence[Mapping[str, Any]] | None = None,
    anthropic_system: Any = None,
    num_prompt_tokens: int | None = None,
    is_chat: bool = False,
    page_store: MongrelKVPageStore | None = None,
    tenant_header: str | None = None,
) -> PreparedMongrelKV | None:
    """Validate and load a MongrelKV page for a DankAttn HTTP request (fail-closed)."""
    if not has_mongrel_kv_fields(body):
        return None
    opts = normalize_mongrel_kv_request(body)
    if opts is None:
        return None

    if not HAS_MONGRELKV:
        raise MongrelKVRequestError(
            "MongrelKV support requires the 'mongrelkv' Python package "
            "(https://github.com/VisorCraft/MongrelKV)"
        )
    if policy is None or not policy.allowed_dir:
        raise MongrelKVRequestError(
            "MongrelKV disk page loading is disabled; start server with --enable-mongrel-kv-dir"
        )
    if policy.supported_arch != "qwen4":
        raise MongrelKVRequestError(
            f"MongrelKV is not supported on model architecture {policy.supported_arch or 'unknown'!r}"
        )

    # Enforce thinking/reasoning disabled unconditionally across ALL endpoints
    # (chat, Anthropic messages, and /v1/completions).
    enforce_chat_thinking_disabled(body)

    if is_chat:
        if messages_contain_multimodal_media(messages):
            raise MongrelKVRequestError(
                "MongrelKV injection cannot be combined with multimodal media inputs"
            )
        if anthropic_system is None:
            validate_chat_system_messages(messages)
        if body.get("start_group") is not None:
            raise MongrelKVRequestError(
                "MongrelKV injection cannot be combined with start_group"
            )
        if (
            body.get("prediction") is not None
            or body.get("speculate_buffers") is not None
        ):
            raise MongrelKVRequestError(
                "MongrelKV injection cannot be combined with prediction buffers"
            )

    effective_system_prompt: str | None = None
    if anthropic_system is not None:
        effective_system_prompt = extract_anthropic_system_prompt(anthropic_system)
    elif messages is not None and extract_chat_system_prompt is not None:
        effective_system_prompt = extract_chat_system_prompt(messages)

    effective_tenant = opts.tenant_id or ""
    if tenant_header is not None:
        if not isinstance(tenant_header, str) or "\x00" in tenant_header or len(tenant_header) > 256:
            raise MongrelKVRequestError("invalid X-Tenant-Id header")
        if tenant_header:
            if effective_tenant and effective_tenant != tenant_header:
                raise MongrelKVRequestError("X-Tenant-Id header conflicts with mongrel_kv.tenant_id")
            effective_tenant = tenant_header

    try:
        if opts.page_handle is not None:
            if page_store is None:
                raise MongrelKVRequestError("resident MongrelKV page cache is unavailable")
            if policy.hmac_key is not None or opts.expected_system_prompt_sha256 is not None:
                raise MongrelKVRequestError(
                    "resident page handles cannot satisfy HMAC/system_prompt_sha256 manifest policy"
                )
            entry = page_store.get(effective_tenant, opts.page_handle)
            if entry is None:
                raise MongrelKVRequestError("mongrel_kv page_handle not found for this tenant")
            raw_wire_bytes = entry.wire_bytes
            page = parse_mongrelkv_page(raw_wire_bytes, strict_bolt_geometry=opts.strict_bolt_geometry)
            blob_sha256, blob_crc32 = verify_page_security(
                raw_wire_bytes,
                page,
                expected_crc32=opts.expected_crc32,
                expected_sha256=opts.expected_sha256,
                expected_base_fingerprint=opts.expected_base_fingerprint,
                expected_tokenizer_fingerprint=opts.expected_tokenizer_fingerprint,
                expected_adapter_fingerprint=opts.expected_adapter_fingerprint,
            )
            loaded = LoadedMongrelKVPage(
                page=page,
                sha256=blob_sha256,
                crc32=blob_crc32,
                nbytes=len(raw_wire_bytes),
                manifest=None,
                source_path=Path(opts.page_handle),
            )
        else:
            loaded, raw_wire_bytes = _load_confined_verified_page_and_raw_bytes(
                opts.page,
                allowed_dir=policy.allowed_dir,
                opts=opts,
                hmac_key=policy.hmac_key,
            )
        has_sys_binding = (
            loaded.system_prompt_sha256 is not None
            or opts.expected_system_prompt_sha256 is not None
        )
        if has_sys_binding:
            if not is_chat:
                raise MongrelKVRequestError(
                    "MongrelKV pages bound to system_prompt_sha256 are unsupported on "
                    "/v1/completions (no system-role boundary); use /v1/chat/completions or /v1/messages"
                )
            verify_effective_system_prompt(loaded, effective_system_prompt)
        verify_local_model_base_fingerprint(
            loaded,
            policy.pack_dir,
            expected_base_fingerprint=opts.expected_base_fingerprint,
        )
    except MongrelKVError as exc:
        raise MongrelKVRequestError(str(exc)) from exc

    page = loaded.page
    if isinstance(page, (MongrelKVPage, CascadeStatePage)):
        raise MongrelKVRequestError(
            f"Unsupported architecture: {type(page).__name__} pages are not supported on Qwen4 (expected MHSP)"
        )
    if not isinstance(page, Qwen4StatePage):
        raise MongrelKVRequestError(
            f"Unsupported MongrelKV page type: {type(page).__name__}"
        )
    if opts.pos_offset != 0:
        raise MongrelKVRequestError(
            "Non-zero pos_offset is unsupported for MHSP hybrid recurrent-state pages"
        )
    manifest = getattr(loaded, "manifest", None)
    if isinstance(manifest, Mapping) and manifest.get("captured_token_origin") not in (
        None,
        0,
    ):
        raise MongrelKVRequestError(
            "MHSP hybrid-state manifests require captured_token_origin to be unset or 0"
        )
    _validate_qwen4_pack_geometry(page, policy.pack_config)

    n_pos = int(page.envelope.n_pos)
    if (
        num_prompt_tokens is not None
        and n_pos + int(num_prompt_tokens) + 9 > policy.cap
    ):
        raise MongrelKVRequestError(
            f"MHSP prefix ({n_pos}) + prompt ({num_prompt_tokens}) exceeds serving context capacity ({policy.cap})"
        )

    _, cache_salt = compute_mongrelkv_cache_key(
        model_key=model_key,
        page_sha256=loaded.sha256,
        pos_offset=opts.pos_offset,
        system_prompt_sha256=loaded.system_prompt_sha256,
        base_fingerprint=loaded.base_fingerprint,
        tenant_id=effective_tenant or None,
    )
    return PreparedMongrelKV(
        wire_bytes=raw_wire_bytes,
        pos_offset=opts.pos_offset,
        n_pos=n_pos,
        page_sha256=loaded.sha256,
        cache_salt=cache_salt,
        page_ref=opts.page_handle or opts.page,
        tenant_id=effective_tenant or None,
    )
