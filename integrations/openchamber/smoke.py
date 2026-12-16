"""End-to-end stock UI regression on synthetic replies, without a model."""

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

import run
from adapter import TOOLS


async def smoke(out):
    with tempfile.TemporaryDirectory(prefix="chamber-fixtures-") as temp:
        root = Path(temp)
        source = root / "sample"
        source.mkdir()
        (source / "before.txt").write_text("original\n")
        cases = [
            {"id": tool, "prompt": f"fixture-{tool}", "overlap": str(i // 3)} for i, tool in enumerate(TOOLS)
        ]
        cases.insert(0, {"id": "group", "prompt": "fixture-group"})
        cases[1]["prompt"] = "[dankattn mode=direct budget_ms=11000]\nfixture-solve"
        cases[2]["prompt"] = "[dankattn mode=max budget_ms=14000]\nfixture-parallel"
        cases += [
            {
                "id": "interrupt",
                "prompt": "fixture-solve",
                "cancel_after_ms": 2000,
                "followups": ["fixture-verify"],
                "overlap": "2",
            },
            {
                "id": "write",
                "prompt": "fixture-write",
                "workspace_dir": str(source),
                "allow_edits": True,
                "overlap": "2",
            },
        ]
        run.save(root / "cases.json", cases)
        run.save(root / "config.json", {"turn_budget_ms": 15000, "session_controls": True, "timeout_s": 45})
        await run.run(
            argparse.Namespace(
                out=out, fixture=True, arm="native", cases=root / "cases.json", config=root / "config.json"
            )
        )
        rows = json.loads((out / "sessions.json").read_text())
        assert len(rows) == len(cases)
        for row in rows:
            assert row["fixture"] and row["status"] == "completed", row
            if row["id"] not in TOOLS:
                continue
            assert row["tools"][0]["name"] == "dankattn_" + row["id"]
            assert row["tools"][0]["state"]["status"] == "completed"
            card = row["cards"][0]
            assert card["input"] and card["verification"] and card["alternatives"]
            evidence = out / row["evidence"]
            details = (evidence / "expanded-0.txt").read_text()
            assert "FIXTURE_ALTERNATIVE" in details and "SYNTHETIC_RESULT" in details
            assert "FIXTURE_ONLY" in details
            turn = json.loads(row["tools"][0]["state"]["content"][0]["text"])["turn"]
            if row["id"] == "solve":
                assert turn["mode"] == "direct" and turn["budget_ms"] == 11000
            elif row["id"] == "parallel":
                assert turn["mode"] == "max" and turn["budget_ms"] == 14000
            else:
                assert turn["mode"] == "auto" and turn["budget_ms"] == 15000
            assert (evidence / "turn-0-running-1.png").stat().st_size > 0
        grouped = rows[0]
        evidence = out / grouped["evidence"]
        assert "Ran 3 commands" in (evidence / "turn-0-final.txt").read_text()
        assert [card["id"] for card in grouped["cards"]] == [tool["id"] for tool in grouped["tools"]]
        for i in range(3):
            details = (evidence / f"expanded-{i}.txt").read_text()
            assert f"fixture-group step {i + 1}" in details and "FIXTURE_ONLY" in details
        stopped = rows[-2]
        assert stopped["cancel"] == "browser"
        assert stopped["tools"][0]["state"]["error"]["type"] == "aborted"
        assert stopped["tools"][1]["state"]["status"] == "completed"
        assert any(
            json.loads(line).get("disconnected") == "solve"
            for line in (out / "fixture.jsonl").read_text().splitlines()
        )
        assert not (source / "new.txt").exists()
        assert "+disposable file" in (out / rows[-1]["evidence"] / "changes.diff").read_text()
        print("Synthetic UI checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    asyncio.run(smoke(parser.parse_args().out))
