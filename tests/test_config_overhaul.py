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

from cache_manage import MAGIC_CKPT, MAGIC_PAGE, inspect_nemochonk_cache, prune_legacy_v1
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
    def test_shared_admission_paged_default_is_engine_owned(self):
        for lanes in ("auto", 4, 1):
            with self.subTest(lanes=lanes):
                resolved = resolve_config(model="nemochonk", cli={"lanes": lanes}, environ={}, no_config=True)
                if lanes == 1:
                    self.assertNotIn("admit_shared", resolved.internal)
                else:
                    setting = resolved.internal["admit_shared"]
                    self.assertIs(setting.value, True)
                    self.assertFalse(setting.explicit)
                    self.assertEqual(setting.source, "engine")
                self.assertNotIn("DANKATTN_NC_ADMIT_SHARED", build_launch_plan(resolved).engine_env)
                self.assertNotIn("admit_shared", format_config_show(resolved, overrides_only=True))
                self.assertEqual(build_http_config_payload(resolved)["overrides"]["internal_count"], 0)

    def test_admission_import_and_normalization(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "admission.env"
            for value in ("0", "1"):
                with self.subTest(value=value):
                    src.write_text(
                        "export DANKATTN_NC_ADMIT_MAX=4 DANKATTN_NC_ADMIT_PREFILLS=2\n"
                        "DANKATTN_NC_ADMIT_ADAPTIVE=1 DANKATTN_NC_ADMIT_PREFIX=0\n"
                        f"DANKATTN_NC_ADMIT_SHARED={value}\n", encoding="utf-8",
                    )
                    result = import_env_to_toml(src)
                    self.assertEqual(result.issues, ())
                    self.assertEqual(result.launch_plan_diffs, ())
                    cfg = Path(td) / "dankattn.toml"
                    cfg.write_text(result.toml_text, encoding="utf-8")
                    model = load_and_validate_toml(cfg)["models"]["nemochonk"]
                    self.assertNotIn("env", model)
                    self.assertEqual(model["internal"], {
                        "admit_max": 4, "admit_prefills": 2, "admit_adaptive": True,
                        "admit_prefix": False, "admit_shared": value == "1",
                    })
                    resolved = resolve_config(model="nemochonk", config_path=cfg, environ={})
                    self.assertEqual(build_launch_plan(resolved).engine_env["DANKATTN_NC_ADMIT_SHARED"], value)
                    normalized = import_env_to_toml(src, normalize_defaults=True)
                    if value == "1":
                        self.assertNotIn("admit_shared =", normalized.toml_text)
                        self.assertIn("Omitted redundant default: DANKATTN_NC_ADMIT_SHARED=1", normalized.toml_text)
                    else:
                        self.assertIn("admit_shared = false", normalized.toml_text)

    def test_shared_admission_precedence_and_redacted_overrides(self):
        key = "DANKATTN_NC_ADMIT_SHARED"
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "dankattn.toml"
            for table, entry in (("internal", "admit_shared = false"), ("env", f'{key} = "0"')):
                with self.subTest(table=table):
                    cfg.write_text(f"version = 1\n[models.nemochonk.{table}]\n{entry}\n", encoding="utf-8")
                    resolved = resolve_config(model="nemochonk", config_path=cfg, environ={})
                    self.assertIs(resolved.internal["admit_shared"].value, False)
                    self.assertIn("internal.admit_shared", format_config_show(resolved))
                    self.assertEqual(build_launch_plan(resolved).engine_env[key], "0")
                    self.assertIn("internal=1", format_startup_banner(resolved, runtime_lanes=4))
                    payload = build_http_config_payload(resolved, runtime_lanes=4)
                    self.assertEqual(payload["overrides"]["internal_count"], 1)
                    self.assertNotIn(key, json.dumps(payload))
                    override = resolve_config(model="nemochonk", config_path=cfg, environ={key: "on"})
                    self.assertEqual(override.internal["admit_shared"].source, "env")
                    self.assertEqual(build_launch_plan(override).engine_env[key], "1")
                    self.assertEqual(build_http_config_payload(override)["overrides"]["internal_count"], 1)

    def test_admission_validation(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "dankattn.toml"
            for entry in ('admit_shared = "false"', "admit_shared = 1", "admit_max = 0", "admit_prefills = 17",
                          'admit_shared = true\n[models.nemochonk.env]\nDANKATTN_NC_ADMIT_SHARED = "0"'):
                with self.subTest(entry=entry):
                    cfg.write_text(f"version = 1\n[models.nemochonk.internal]\n{entry}\n", encoding="utf-8")
                    with self.assertRaisesRegex(ConfigError, "internal.admit_"):
                        load_and_validate_toml(cfg)
            src = Path(td) / "bad.env"
            src.write_text("DANKATTN_NC_ADMIT_SHARED=maybe\n", encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "DANKATTN_NC_ADMIT_SHARED"):
                import_env_to_toml(src)
            with self.assertRaisesRegex(ConfigError, "DANKATTN_NC_ADMIT_SHARED"):
                resolve_config(model="nemochonk", environ={"DANKATTN_NC_ADMIT_SHARED": "2"}, no_config=True)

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
            src = Path(td) / "nemochonk.env"
            src.write_text("NEMOCHONK_PORT=8349\nDANKATTN_NC_ADMIT_SHARED=0\n", encoding="utf-8")
            env = dict(os.environ, PYTHON=sys.executable)
            env.pop("DANKATTN_NC_ADMIT_SHARED", None)
            env.pop("NEMOCHONK_PORT", None)
            r_import = subprocess.run(
                ["sh", str(ROOT / "bin" / "dankattn"), "config", "import", str(src), "--dest", str(cfg), "--write"],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_import.returncode, 0, r_import.stderr)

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
            self.assertEqual(data["internal"]["admit_shared"], {
                "value": False, "source": "toml", "origin": "models.nemochonk.internal.admit_shared", "explicit": True,
            })

            # Verify emit-shell propagates TOML provenance metadata cleanly
            r_emit = subprocess.run(
                [sys.executable, str(ROOT / "server" / "cli_tools.py"), "emit-shell", "nemochonk", "--config", str(cfg)],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_emit.returncode, 0, r_emit.stderr)
            self.assertIn("_DANKATTN_CONFIG_PATH=", r_emit.stdout)
            self.assertIn("_DANKATTN_TOML_ENV_KEYS=", r_emit.stdout)
            self.assertIn("NEMOCHONK_PORT", r_emit.stdout)
            self.assertRegex(r_emit.stdout, r"_DANKATTN_TOML_ENV_KEYS=.*DANKATTN_NC_ADMIT_SHARED")
            self.assertIn("export DANKATTN_NC_ADMIT_SHARED=0", r_emit.stdout)


if __name__ == "__main__":
    unittest.main()
