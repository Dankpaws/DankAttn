"""On an idle GPU, run python3 tests/nemochonk_prefill_slices.py PRIME_PACK."""
import os
import sys

from nemochonk_scored import run_scored


def check(pack):
    # A short request keeps decoding while independent prompts prefill.
    # At 4096 rows, 2050 tokens belong entirely to wide prefill. At 2048
    # rows the last two tokens really do use verification kernels.
    cases = []
    for i, (length, count) in enumerate([(64, 48), (1026, 6), (2050, 6), (4098, 6)]):
        prompt = [1] + [1000 + (j * 131 + 17 * i) % 40000 for j in range(length - 1)]
        cases.append((0, prompt, count, ()))

    common = cases[1][1][:1024]
    branches = [(0, common + [label, 42], 6, ()) for label in (1234, 5678)]

    def run(spec, active, width=None, *, fork=False, cache=False):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("DANKATTN_", "_DANKATTN_", "NEMOCHONK_"))}
        env.update(DANKATTN_CAP="16384", DANKATTN_NC_LANES="4", DANKATTN_NC_RESUME="0",
                   DANKATTN_NC_GDP_QUANT="w8", _DANKATTN_NC_REPORT="1",
                   DANKATTN_NC_ADMIT_MAX=str(active))
        if width is not None:
            env["DANKATTN_NC_PF_SLICE"] = str(width)
        if fork:
            env.update(DANKATTN_NC_RESUME="1", DANKATTN_NC_BRANCH_CACHE=str(int(cache)))
        scores, reused = run_scored(pack, env, branches if fork else cases, spec=spec)
        if fork and active > 1 and (cache or not spec):
            assert sorted(reused) == [0, 1008], reused
        else:
            assert not any(reused), reused
        return scores

    for spec in (False, True):
        serial = run(spec, 1)
        for width in (None, 256, 1024):
            batch = run(spec, 4, width)
            for case, reference, result in zip(cases, serial, batch, strict=True):
                assert result == reference, (spec, width, len(case[1]), result[0], reference[0])
        separate = run(spec, 1, fork=True)
        for cache in (False, True):
            assert separate == run(spec, 4, fork=True, cache=cache), (spec, cache)
    print("prefill slices PASS (tokens and top-3 logprobs, AR and speculative)")


if __name__ == "__main__":
    check(sys.argv[1])
