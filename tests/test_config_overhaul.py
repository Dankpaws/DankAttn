"""Tests for unified dankattn.toml config, .env import, startup banner, /v1/config, and SSD v1 cache pruning."""
from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from cache_manage import MAGIC_CKPT, MAGIC_PAGE, format_cache_status, inspect_nemochonk_cache, prune_legacy_v1, prune_plaintext_v2
from config import ConfigError, HardwareInfo, build_launch_plan, load_and_validate_toml, resolve_config
from config_import import import_env_to_toml, write_toml_atomically
from effective_config import build_http_config_payload, format_config_show, format_startup_banner
from lora_config import LoraEntry, lora_slots, parse_lora_entries, serialize_loras

# Sanitized golden fixture modeled directly on the real 30-variable Studio nemochonk.env
MAINTAINER_ENV = """\
export NC_ROOT="$HOME/nc-kv-lora-build"
export PYTHON="$HOME/DankRelease/.venv/bin/python"
export NEMOCHONK_PACK="$HOME/models/nemochonk-pack-prime-v2-stripped"
export NEMOCHONK_CAP=1048576 NEMOCHONK_PORT=8345

# Core serving + automatic lanes
export DANKATTN_NC_RESUME=1 DANKATTN_NC_RESUME_SLOTS=3 DANKATTN_NC_OVERLAP=1 DANKATTN_NC_PREFIX=1
export DANKATTN_NC_ADAPTIVE=1 DANKATTN_NC_CONSTRAINED=1 DANKATTN_NC_FOURTH_MARGIN=0
export DANKATTN_NC_MTP_LMHEAD=32k
unset DANKATTN_MTP_DEPTH DANKATTN_NC_GDP_QUANT DANKATTN_NC_LANE_CAP DANKATTN_NC_LANES DANKATTN_NC_LORA

# Aggregate / multi-agent tuning
export DANKATTN_NC_FOUR_KEYS=1 DANKATTN_NC_PAIR_INDEX=1
export DANKATTN_NC_W8_PAIR_MASK=92
export DANKATTN_NC_LANE_SPEC_MAX_B=4 DANKATTN_NC_LANE_DEPTH=1 DANKATTN_NC_LANE_ADAPTIVE=1 DANKATTN_NC_LANE_GROUP_PAUSE=1
export DANKATTN_NC_CKPT_SLOTS=64
export DANKATTN_NC_PF_SLICE=1024 DANKATTN_NC_DECODE_QUANTA=6

# Multi-LoRA
export DANKATTN_NC_LORAS="nemochonk-lead=/srv/loras/lead_v1@1.25,nemochonk-agent=/srv/loras/agent_v10@1.0"
export DANKATTN_NC_LORA_DECODE_ONLY=1

# SSD Radix KV pool
export DANKATTN_NC_KV_DIR="$HOME/.local/share/dankattn/nemochonk-kv"
export DANKATTN_NC_KV_DISK_GIB=64
export DANKATTN_NC_KV_MIN_TOKENS=1024
"""


class ConfigOverhaulTests(unittest.TestCase):
    def test_maintainer_env_lossless_import_and_parity(self):
        with tempfile.TemporaryDirectory() as td:
            env_file = Path(td) / "nemochonk.env"
            env_file.write_text(MAINTAINER_ENV, encoding="utf-8")

            res = import_env_to_toml(env_file, model="nemochonk", normalize_defaults=False)
            self.assertEqual(res.issues, ())
            self.assertEqual(res.launch_plan_diffs, ())
            self.assertIn("NC_ROOT", res.external_vars)
            self.assertIn("PYTHON", res.external_vars)
            self.assertIn("DANKATTN_NC_LANES", res.unsets)

            dest = Path(td) / "dankattn.toml"
            write_toml_atomically(dest, res.toml_text)
            self.assertEqual(os.stat(dest).st_mode & 0o777, 0o600)

            resolved = resolve_config(model="nemochonk", environ={}, config_path=dest)
            plan = build_launch_plan(resolved)

            # Critical invariant 1: auto lanes MUST stay unset, never materialized!
            self.assertEqual(resolved.settings["lanes"].value, "auto")
            self.assertIn("DANKATTN_NC_LANES", plan.unset_env)
            self.assertNotIn("DANKATTN_NC_LANES", plan.engine_env)

            # Critical invariant 2: explicit PF_SLICE=1024 MUST stay exported!
            self.assertEqual(plan.engine_env["DANKATTN_NC_PF_SLICE"], "1024")
            self.assertEqual(plan.engine_env["DANKATTN_NC_DECODE_QUANTA"], "6")
            self.assertEqual(plan.engine_env["DANKATTN_NC_CKPT_SLOTS"], "64")
            self.assertEqual(plan.engine_env["DANKATTN_NC_MTP_LMHEAD"], "32k")

            # Critical invariant 3: LoRA order and scales preserved verbatim
            self.assertEqual(
                plan.engine_env["DANKATTN_NC_LORAS"],
                "nemochonk-lead=/srv/loras/lead_v1@1.25,nemochonk-agent=/srv/loras/agent_v10@1.0",
            )
            self.assertEqual(
                lora_slots(plan.engine_env["DANKATTN_NC_LORAS"], "nemochonk"),
                {"nemochonk-lead": 1, "nemochonk-agent": 2, "nemochonk-base": 0},
            )

            # Warnings for paged constrained + group pause
            warn_codes = {w.code for w in resolved.warnings}
            self.assertIn("NC_PAGED_CONSTRAINED_AR", warn_codes)
            self.assertIn("NC_EXPERIMENTAL_GROUP_PAUSE", warn_codes)

    def test_normalize_defaults_omits_redundant_with_comments(self):
        with tempfile.TemporaryDirectory() as td:
            env_file = Path(td) / "nemochonk.env"
            env_file.write_text(MAINTAINER_ENV, encoding="utf-8")
            res = import_env_to_toml(env_file, model="nemochonk", normalize_defaults=True)
            self.assertEqual(res.issues, ())
            self.assertTrue(any("NEMOCHONK_CAP=1048576" in x for x in res.normalized_omitted))
            self.assertIn("# Omitted redundant default: NEMOCHONK_CAP=1048576", res.toml_text)
            # Active non-default tuning is still preserved
            self.assertIn("pf_slice = 1024", res.toml_text)
            self.assertIn("decode_quanta = 6", res.toml_text)

    def test_strict_validation_and_typo_suggestions(self):
        with tempfile.TemporaryDirectory() as td:
            # Suggest moving internal key into .internal
            p1 = Path(td) / "bad1.toml"
            p1.write_text('version = 1\n[models.nemochonk]\nlane_depth = 1\n', encoding="utf-8")
            with self.assertRaises(ConfigError) as ctx:
                load_and_validate_toml(p1)
            self.assertIn("models.nemochonk.internal.lane_depth", str(ctx.exception))

            # Reject bool masquerading as int
            p2 = Path(td) / "bad2.toml"
            p2.write_text('version = 1\n[models.nemochonk]\nport = true\n', encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_and_validate_toml(p2)

            # Reject forbidden secret in TOML env
            p3 = Path(td) / "bad3.toml"
            p3.write_text('version = 1\n[models.nemochonk.env]\nDANKATTN_API_KEY = "secret"\n', encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_and_validate_toml(p3)

            # Reject SSD cache enabled with lanes = 1
            p4 = Path(td) / "bad4.toml"
            p4.write_text(
                'version = 1\n[models.nemochonk]\nlanes = 1\n[models.nemochonk.ssd_cache]\ndir = "/tmp/kv"\n',
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError):
                load_and_validate_toml(p4)

            # Reject reserved LoRA alias
            p5 = Path(td) / "bad5.toml"
            p5.write_text(
                'version = 1\n[[models.nemochonk.loras]]\nname = "nemochonk"\npath = "/tmp/a"\n',
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError):
                load_and_validate_toml(p5)

    def test_precedence_cli_over_env_over_toml(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "dankattn.toml"
            cfg.write_text(
                'version = 1\n[models.nemochonk]\nport = 9001\ncap = 65536\nspeculation = true\n',
                encoding="utf-8",
            )
            # Env beats TOML
            r1 = resolve_config(
                model="nemochonk",
                environ={"NEMOCHONK_PORT": "9002"},
                config_path=cfg,
            )
            self.assertEqual(r1.settings["port"].value, 9002)
            self.assertEqual(r1.settings["port"].source, "env")
            self.assertEqual(r1.settings["cap"].value, 65536)

            # CLI beats Env (including boolean false via --no-spec)
            r2 = resolve_config(
                model="nemochonk",
                cli={"port": 9003, "no_spec": True},
                environ={"NEMOCHONK_PORT": "9002"},
                config_path=cfg,
            )
            self.assertEqual(r2.settings["port"].value, 9003)
            self.assertEqual(r2.settings["port"].source, "cli")
            self.assertIs(r2.settings["speculation"].value, False)
            self.assertEqual(r2.settings["speculation"].source, "cli")

    def test_startup_banner_and_http_config_redaction(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "dankattn.toml"
            cfg.write_text(
                'version = 1\n[models.nemochonk]\npack = "/secret/path/pack"\n'
                '[[models.nemochonk.loras]]\nname = "lead"\npath = "/secret/lora/path"\nscale = 1.25\n'
                '[models.nemochonk.ssd_cache]\ndir = "/secret/kv/dir"\ndisk_gib = 64\n',
                encoding="utf-8",
            )
            resolved = resolve_config(
                model="nemochonk",
                environ={"DANKATTN_API_KEY": "super-secret-token"},
                config_path=cfg,
                hardware=HardwareInfo(ram_gb=96, chip="Apple M5 Ultra"),
            )
            banner = format_startup_banner(resolved, runtime_lanes=8)
            self.assertIn("lanes=8 (auto)", banner)
            self.assertIn("default=lead", banner)
            self.assertNotIn("/secret/lora/path", banner)
            self.assertNotIn("super-secret-token", banner)

            payload = build_http_config_payload(resolved, runtime_state="up", runtime_lanes=8)
            dumped = json.dumps(payload)
            self.assertEqual(payload["schema_version"], 1)
            self.assertEqual(payload["runtime"]["lanes"], 8)
            self.assertEqual(payload["configured"]["loras"]["count"], 1)
            self.assertNotIn("/secret/", dumped)
            self.assertNotIn("super-secret-token", dumped)
            self.assertNotIn("dankattn.toml", dumped)

    def test_ssd_cache_v1_inspection_and_safe_prune(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "nc-kv"
            (root / "pages").mkdir(parents=True)
            (root / "ckpts").mkdir(parents=True)
            (root / "v2-987654321" / "pages").mkdir(parents=True)

            # Valid v1 files (magic + version=1)
            v1_page = root / "pages" / "abc.ncp"
            v1_page.write_bytes(MAGIC_PAGE + struct.pack("<I", 1) + b"\x00" * 64)
            v1_ckpt = root / "ckpts" / "def.ncc"
            v1_ckpt.write_bytes(MAGIC_CKPT + struct.pack("<I", 1) + b"\x00" * 32)

            # Unknown file in pages/ (wrong magic -> must be preserved!)
            other = root / "pages" / "notes.ncp"
            other.write_bytes(b"NOPE" + struct.pack("<I", 1) + b"hello")

            # Symlink target outside cache (must never be unlinked or followed!)
            outside = Path(td) / "outside.ncp"
            outside.write_bytes(MAGIC_PAGE + struct.pack("<I", 1) + b"keep")
            sym = root / "pages" / "link.ncp"
            sym.symlink_to(outside)

            # Active v2 file (must be preserved!)
            v2_file = root / "v2-987654321" / "pages" / "v2.ncp"
            v2_file.write_bytes(MAGIC_PAGE + struct.pack("<I", 2) + b"\x00" * 48)

            stats = inspect_nemochonk_cache(root)
            self.assertEqual(len(stats.v1_files), 2)
            self.assertEqual(stats.v2_files, 1)
            self.assertEqual(stats.unknown_files, 1)
            self.assertEqual(stats.symlinks_skipped, 1)

            # Preview deletes nothing
            _, del_n, _ = prune_legacy_v1(root, apply=False)
            self.assertEqual(del_n, 0)
            self.assertTrue(v1_page.exists())

            # Apply deletes ONLY verified v1 files
            _, del_n, del_b = prune_legacy_v1(root, apply=True)
            self.assertEqual(del_n, 2)
            self.assertGreater(del_b, 0)
            self.assertFalse(v1_page.exists())
            self.assertFalse(v1_ckpt.exists())
            self.assertTrue(other.exists())
            self.assertTrue(outside.exists())
            self.assertTrue(v2_file.exists())

    def test_cli_subcommands_via_bin_dankattn(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "dankattn.toml"
            cfg.write_text('version = 1\n[models.nemochonk]\nport = 8349\n', encoding="utf-8")
            env = dict(os.environ, PYTHON=sys.executable)

            r_val = subprocess.run(
                ["sh", str(ROOT / "bin" / "dankattn"), "config", "validate", "--config", str(cfg)],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_val.returncode, 0, r_val.stderr)
            self.assertIn("OK:", r_val.stdout)

            r_show = subprocess.run(
                ["sh", str(ROOT / "bin" / "dankattn"), "config", "show", "nemochonk", "--config", str(cfg), "--json"],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_show.returncode, 0, r_show.stderr)
            data = json.loads(r_show.stdout)
            self.assertEqual(data["settings"]["port"]["value"], 8349)

            # Verify emit-shell propagates TOML provenance metadata cleanly
            r_emit = subprocess.run(
                [sys.executable, str(ROOT / "server" / "cli_tools.py"), "emit-shell", "nemochonk", "--config", str(cfg)],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_emit.returncode, 0, r_emit.stderr)
            self.assertIn("_DANKATTN_CONFIG_PATH=", r_emit.stdout)
            self.assertIn("_DANKATTN_TOML_ENV_KEYS=", r_emit.stdout)
            self.assertIn("NEMOCHONK_PORT", r_emit.stdout)

    def test_ssd_cache_encrypt_default_and_toml_opt_out(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Default: ssd_cache.encrypt is opt-in (True)
            cfg_default = Path(td) / "default.toml"
            cfg_default.write_text(
                'version = 1\n[models.nemochonk.ssd_cache]\ndir = "/tmp/nc-kv"\n',
                encoding="utf-8",
            )
            res_def = resolve_config(model="nemochonk", config_path=cfg_default, environ={})
            self.assertTrue(res_def.settings["ssd_cache.encrypt"].value)
            self.assertFalse(res_def.settings["ssd_cache.encrypt"].explicit)

            # Per-model TOML opt-out: encrypt = false -> propagates DANKATTN_CACHE_ENCRYPT=0
            cfg_off = Path(td) / "optout.toml"
            cfg_off.write_text(
                'version = 1\n[models.nemochonk.ssd_cache]\ndir = "/tmp/nc-kv"\nencrypt = false\n',
                encoding="utf-8",
            )
            res_off = resolve_config(model="nemochonk", config_path=cfg_off, environ={})
            self.assertFalse(res_off.settings["ssd_cache.encrypt"].value)
            self.assertTrue(res_off.settings["ssd_cache.encrypt"].explicit)
            plan_off = build_launch_plan(res_off)
            self.assertEqual(plan_off.engine_env.get("DANKATTN_CACHE_ENCRYPT"), "0")

            # Env override wins over TOML opt-out
            res_env = resolve_config(model="nemochonk", config_path=cfg_off, environ={"DANKATTN_CACHE_ENCRYPT": "1"})
            self.assertTrue(res_env.settings["ssd_cache.encrypt"].value)
            plan_env = build_launch_plan(res_env)
            self.assertEqual(plan_env.engine_env.get("DANKATTN_CACHE_ENCRYPT"), "1")

            # Raw key hex must be forbidden in TOML [models.<m>.env]
            cfg_bad = Path(td) / "badkey.toml"
            cfg_bad.write_text(
                'version = 1\n[models.nemochonk.env]\nDANKATTN_CACHE_KEY_HEX = "deadbeef"\n',
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError):
                resolve_config(model="nemochonk", config_path=cfg_bad, environ={})

    def test_cache_manage_reports_encrypted_and_plaintext_v2_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "v2-12345-enc-aabbccdd" / "pages").mkdir(parents=True)
            (root / "v2-12345-enc-aabbccdd" / "pages" / "a.ncp").write_bytes(b"x" * 64)
            (root / "v2-12345" / "pages").mkdir(parents=True)
            (root / "v2-12345" / "pages" / "b.ncp").write_bytes(b"y" * 32)
            stats = inspect_nemochonk_cache(root)
            self.assertEqual(len(stats.v2_encrypted_dirs), 1)
            self.assertEqual(len(stats.v2_plaintext_dirs), 1)
            text = format_cache_status(stats)
            self.assertIn("1 encrypted, 1 plaintext", text)
            self.assertIn("--plaintext --apply", text)

            # Dry-run leaves plaintext dir intact
            _, del_dry, _ = prune_plaintext_v2(root, apply=False)
            self.assertEqual(del_dry, 0)
            self.assertTrue((root / "v2-12345" / "pages" / "b.ncp").exists())

            # Apply deletes plaintext v2 dir while keeping encrypted v2 dir untouched
            _, del_apply, del_bytes = prune_plaintext_v2(root, apply=True)
            self.assertEqual(del_apply, 1)
            self.assertEqual(del_bytes, 32)
            self.assertFalse((root / "v2-12345").exists())
            self.assertTrue((root / "v2-12345-enc-aabbccdd" / "pages" / "a.ncp").exists())


if __name__ == "__main__":
    unittest.main()
