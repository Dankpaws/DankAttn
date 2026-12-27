"""Exercise the Studio shell commands and archived receipts without a GPU."""
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest


BENCH = Path(__file__).resolve().parents[1] / "bench" / "retention"


class Retention(unittest.TestCase):
    def test_studio_commands(self):
        # Run the actual Bash parser. A broken continuation can pass bash -n.
        with tempfile.TemporaryDirectory(prefix="studio test ") as d:
            work = Path(d)
            script = Path("bench/retention/run_studio.sh")
            (work / script.parent).mkdir(parents=True)
            shutil.copyfile(BENCH / script.name, work / script)
            (work / "tokenizer.json").touch()
            subprocess.run(["bash", "-c", r'''
uname() { echo Darwin; }
stub() {
    printf '#!/bin/sh\nexit 0\n' > "$1"
    chmod +x "$1"
}
xcrun() {
    local args=("$@")
    while [[ $# -gt 0 && $1 != -o ]]; do shift; done
    [[ $# == 2 ]]
    printf '%s\n' "${args[@]}" > "${2##*/}.args"
    stub "$2"
}
sh() {
    [[ $1 == build.sh && $2 == qwen4 ]]
    printf '%s\n' "$@" > engine.args
    stub "$3"
}
PYTHON=true
source bench/retention/run_studio.sh .
''', str(script)], cwd=work, check=True, capture_output=True)
            def units(target):
                args = (work / (target + ".args")).read_text().splitlines()
                self.assertTrue(all(a.strip() for a in args))
                return {Path(a).name for a in args if a.endswith((".cpp", ".mm"))}
            self.assertEqual(units("test_select_v2"), {"select.cpp", "select_v2.cpp", "test_select_v2.cpp"})
            self.assertEqual(units("test_ram_pager"), {"ram_tiered_pager.cpp", "test_ram_pager.cpp"})
            self.assertTrue({"native.mm", "pager.cpp", "select_v2.cpp", "query_first.mm", "swarm_bench.mm",
                             "spec_bench.mm", "capsule.mm", "ram_tiered_pager.cpp"} <= units("engine"))

    def test_missing_vocabulary(self):
        check = runpy.run_path(str(BENCH / "check_native.py"))["check"]
        with tempfile.TemporaryDirectory() as d:
            receipt = Path(d) / "trials.jsonl"
            for policy in ("graph", "symbol", "clean_graph"):
                receipt.write_text(json.dumps(dict(id=0, policy=policy, length=512, budget=128, vocab_size=0)))
                with self.assertRaisesRegex(ValueError, "vocab_size"):
                    check(receipt)

    def test_reuse_receipts_pin_their_sources(self):
        cmd = [sys.executable, str(BENCH / "check_reuse.py")]
        subprocess.run(cmd, check=True, capture_output=True)
        # Only the original receipt can use a historical pager revision.
        with tempfile.TemporaryDirectory() as d:
            control = "native-control.json"
            (Path(d) / control).write_bytes((BENCH / control).read_bytes() + b"\n")
            result = subprocess.run([*cmd, d], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("source mismatch", result.stderr)

    def test_archived_spec_comparisons(self):
        pairs = {"full_dflash2": "full_greedy",
                 "retained_dense_greedy": "retained_greedy",
                 "retained_dense_dflash2": "retained_dense_greedy"}
        compared = 0
        for path in (BENCH / "studio-results/expC").glob("spec-*.jsonl"):
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            by_arm = {(r["id"], r["arm"]): r for r in rows}
            self.assertEqual(len(rows), len(by_arm))
            for row in rows:
                arm = row["arm"]
                self.assertEqual(row["greedy_arm"], pairs.get(arm, arm))
                if arm not in pairs:
                    continue
                ref = by_arm[row["id"], pairs[arm]]
                self.assertEqual(len(row["generated_ids"]), 128)
                self.assertEqual(row["generated_ids"], ref["generated_ids"])
                compared += 1
        self.assertEqual(compared, 36)


if __name__ == "__main__":
    unittest.main()
