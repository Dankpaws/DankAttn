"""Studio check: python tests/nemochonk_shortlist.py PACK raw_code.json"""
import os
import re
import subprocess
import sys


def check(pack, prompt):
    def run(lanes):
        env = dict(os.environ, DANKATTN_NC_LANES=str(lanes),
                   DANKATTN_NC_MTP_LMHEAD="32k", DANKATTN_MTP_DEPTH="3",
                   DANKATTN_NC_FOURTH_MARGIN="0", DANKATTN_NC_ADAPTIVE="0")
        proc = subprocess.run(["build/dankattn-nemochonk", pack, "spec", prompt, "128"],
                              env=env, capture_output=True, text=True, timeout=120)
        if proc.returncode:
            raise RuntimeError(proc.stderr)
        if lanes > 1:
            assert f"paged lanes {lanes}/" in proc.stderr, proc.stderr
        assert "shortlist prefix 32768" in proc.stderr, proc.stderr
        stats = re.search(r"spec mtp rounds (\d+) accepted (\d+)/(\d+)", proc.stderr)
        assert stats and int(stats[2]) > 0, proc.stderr
        # A broken shortlist changes draft yield without changing target tokens.
        return proc.stdout.split(), stats.groups()

    single, paged = run(1), run(8)
    assert single[0] == paged[0], "greedy outputs differ"
    assert single[1] == paged[1], (single[1], paged[1])
    print("shortlist parity PASS (rounds, accepted, proposed)", single[1])


if __name__ == "__main__":
    check(*sys.argv[1:])
