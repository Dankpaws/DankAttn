"""Exercise production NemoChonk scheduler and checkpoint code with synthetic CPU logits.

Run from the root of DankAttn (C++20 compiler). Exits 1 for behavioral failures.
Like tests/nemochonk_decoder.py, extracts the production host paths at build time.
"""
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
NC = ROOT / "engine/nemochonk"
HERE = Path(__file__).resolve().parent


def cut(text, first, after):
    start = text.index(first)
    return text[start:text.index(after, start)]


def build(work):
    model = (NC / "nemochonk.mm").read_text()
    header = (NC / "nemochonk.h").read_text()
    config = (NC.parent / "core/config.h").read_text()
    core = (NC.parent / "core/scheduler.h").read_text()
    serve = (NC / "serve.inc").read_text()
    def emit(name, data):
        (work / name).write_text(data.replace("@autoreleasepool", ""))
    emit("config.inc", cut(config, "inline const char* env_raw_alias", "inline bool env_set_alias"))
    start = "inline bool gpu_sample_enabled()" if "inline bool gpu_sample_enabled()" in core else "// Exact single-row sampler"
    emit("sampler.inc", cut(core, start, "#endif").split("// Batched exact GPU sampler")[0])
    emit("model.inc", cut(header, "using Tokens", "} // namespace"))
    emit("impl.inc", cut(model, "struct KV {", "  std::shared_ptr<NcVision> vision;") +
         cut(model, "  struct LoraGpuPair", "  bool dsa_locality ="))
    emit("gate.inc", cut(model, "  in_prefill = pf;", "  uint32_t n=uint32_t(ids.size());"))
    emit("methods.inc",
         cut(model, "struct Model::Lineage {", "Model::Impl::Impl(") +
         cut(model, "void Model::Impl::copy_prompt(", "void Model::shortlist_reset(") +
         cut(model, "void Model::discard_prompt(", "Rows Model::restored_greedy(") +
         cut(model, "void Model::reset()", "void Model::save()") +
         cut(model, "static void validate(Rows", "void Model::step(Rows") +
         cut(model, "uint32_t Model::lane_count()", "Rows Model::step_lanes(") +
         cut(model, "void Model::clear_lane_hidden(", "// Submit all proposal depths") +
         cut(model, "uint32_t Model::fork_shared_prefix(", "// Like step_prefill_with_mtp"))
    emit("serve.inc", serve[:serve.index("static int serve(Model&")])
    exe = work / "scheduler"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O1", "-pthread",
                    *shlex.split(os.environ.get("CXXFLAGS", "")), "-I", ROOT, "-I", work,
                    HERE / "nemochonk_scheduler_cpu.cpp", "-o", exe, *(["-lcompression"] if sys.platform == "darwin" else [])], check=True)
    return exe


def run(exe, mode):
    # Keep the recorded scenarios independent of the caller's engine profile.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DANKATTN_", "_DANKATTN_"))}
    env["DANKATTN_GPU_SAMPLE"] = "0"
    result = subprocess.run([exe, mode], capture_output=True, env=env, timeout=12)
    if result.returncode:
        raise RuntimeError(result.stderr.decode())
    tokens, reuse = {}, {}
    data, off = result.stdout, 0
    while off < len(data):
        rid, token = struct.unpack_from("=II", data, off)
        off += 8
        these = tokens.setdefault(rid, [])
        if token == 0xffffffff:
            reused, n_prompt, n_gen = struct.unpack_from("=III", data, off)
            assert rid not in reuse and n_gen == len(these) and reused <= n_prompt
            reuse[rid] = reused
            off += 32
        elif token == 0xfffffffe:
            n, = struct.unpack_from("=I", data, off)
            message = data[off + 4:off + 4 + n].decode()
            off += 4 + n
            if mode != "priority-bad-id" or rid != 1 or "outside the vocabulary" not in message:
                raise RuntimeError(f"rid {rid} received ERR {message}")
            reuse[rid] = 0
        else:
            these.append(token)
    assert off == len(data) and tokens.keys() == reuse.keys()
    return tokens, reuse


def check(exe):
    fails = 0
    cases = [
        ("control-same", 1, [101], 160),
        ("control-cold", 1, [100], 0),
        ("control-shared-prompt", 1, [100], 160),
        ("paged-adapter-base", 1, [100], 0),
        ("paged-adapter-other", 1, [102], 0),
        ("paged-prefix", 1, [100], 0),
        ("solo-adapter-base", 1, [100], 0),
        ("coalesced-adapter-base", 1, [100], 0),
        ("decode-only-assistant", 1, [100], 160),
        ("solo-decode-control", 1, [100,101,101], 0),
        ("paged-decode-control", 1, [100,101,101], 0),
        ("paged-decode-mask", 1, [100,101,101], 0),
        ("solo-decode-mask", 1, [100,101,101], 0),
        ("coalesce-ar-explicit", 1, [100], 2048),
        ("coalesce-mtp-auto", 1, [100], 2048),
        ("coalesce-mtp-branch", 1, [100], 2048),
        ("coalesce-mtp-exact", 1, [100], 2050),
        ("coalesce-mtp-explicit", 1, [100], 2048),
        ("coalesce-mtp-cancel-leader", 1, [100], 0),
        ("coalesce-mtp-cancel-follower", 0, [100], 0),
        ("control-fifo", 1, [777], 0),
        ("priority-fits", 1, [777], 0),
        ("priority-fallback", 1, [777], 0),
        ("priority-reverse", 1, [100], 0),
        ("priority-bad-id", 1, [], 0),
    ]
    for mode, rid, expect_tokens, max_reuse in cases:
        tokens, reuse = run(exe, mode)
        ok = tokens[rid] == expect_tokens and reuse[rid] <= max_reuse
        if mode in ("control-same", "control-shared-prompt"):
            ok = ok and reuse[rid] == 160
        if mode.startswith("coalesce-"):
            ok = ok and reuse[rid] == max_reuse
            if "-cancel-" in mode:
                assert tokens[1-rid] == []
        if "priority" in mode or mode == "control-fifo":
            assert tokens[0] == [100] and tokens[2] == [100 if mode != "priority-reverse" else 777]
            ok = ok and reuse[2] >= 128
        print("PASS" if ok else "FAIL", mode, f"rid={rid} tokens={tokens[rid]} reused={reuse[rid]}",
              f"expected={expect_tokens} max_reused={max_reuse}")
        fails += not ok
    shared = [
        # mode, first and second sibling's exact reused token counts
        ("shared-off", 512, 512),
        ("shared-on", 512, 512),
        ("shared-default", 512, 512),
        ("shared-growth", 512, 512),
        ("shared-publish", 0, 544),
        ("shared-coalesce", 0, 544),
        ("shared-adapter", 512, 0),
        ("shared-decode-only", 512, 512),
        ("shared-stale", 0, 0),
        ("shared-disk-failure", 0, 0),
        ("shared-mtp-ar", 512, 512),
        ("shared-mtp-tail", 512, 512),
        ("shared-mtp-valid", 544, 544),
        ("shared-retry", 544, 544),
        ("shared-private-fallback", 0, None),
        ("shared-cancel", 512, 512),
    ]
    for mode, first, second in shared:
        tokens, reuse = run(exe, mode)
        count = {"shared-mtp-tail": 1, "shared-mtp-valid": 1, "shared-growth": 24}.get(mode, 5)
        expected = {0: [101] * count, 1: [101] * count}
        expected_reuse = {0: first, 1: second}
        if mode not in ("shared-publish", "shared-coalesce"):
            expected[2] = [101]
            expected_reuse[2] = 0
        if second is None:
            del expected[1], expected_reuse[1]
        if mode == "shared-decode-only":
            expected = {0: [100] + [101]*4, 1: [100] + [102]*4, 2: [100]}
        if mode == "shared-adapter":
            expected[1] = [102]*5
        if mode == "shared-cancel":
            expected[1] = []
        ok = tokens == expected and reuse == expected_reuse
        print("PASS" if ok else "FAIL", mode, f"tokens={tokens} reused={reuse}")
        fails += not ok
    print(f"{len(cases)+len(shared)} scheduler cases, {fails} behavioral failures")
    return int(fails > 0)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        raise SystemExit(check(build(Path(temp))))
