# Contributing to DankAttn

DankAttn develops a [small set of packs](README.md#models) on one Mac Studio.
The [review checklist](docs/REVIEW.md) applies to every pull request, including my own.

## Non-negotiables

- **Bit-exact on the gated machine.** Output doesn't change unless the change is about the output, and then it says so and is measured.
- **No device-specific branches in shared hot paths**, unless the device is detected once at startup and the default path stays as it was.
- **Each model architecture is self-contained.** It doesn't add branches to the other engines.
- **Nothing in the inference path except Objective-C++ and Metal.**

## Before You Code

- **Bug fixes, docs, and small cleanups:** Go straight to a Pull Request.
- For a new architecture, pack, quantization format or major refactor, [open a proposal](https://github.com/Dankpaws/DankAttn/issues/new?template=new-model-or-feature.yml) first. Explain what it replaces or which workload or Mac it makes possible. Include a small, repeatable correctness check.
- [Legacy pack](docs/support.md#legacy-packs) fixes are welcome with a reproducer and results. If you find a shared bug, try to demonstrate it without needing the old weights. A merge doesn't commit anyone to ongoing support.

## AI-Assisted Contributions

Using AI tools to write, port, or optimize code is **welcome and encouraged** here—DankAttn itself is built with heavy AI assistance. That said, you are still the author of your PR:

- **Own the diff:** Understand what the code does and be ready to explain design choices during review.
- **Run it yourself:** Never submit untested AI-generated code or "blind translations."
- **Keep PRs focused:** One logical change per PR. Avoid drive-by rewrites or formatting churn in unrelated files.

## Architecture & Modularity (Keeping It Lean)

DankAttn avoids a heavy "universal framework" layer so each engine stays fast, readable, and easy to tune. Follow the existing separation between shared primitives and per-architecture code:

- **Shared core** (`engine/mtl.h`, `engine/mm_args.h`, `engine/lookup.h`, `engine/kernels/mm2.metal`, `server/engine_frontend.py`): Keep this layer minimal. Check the active paths the change can affect. Keep unrelated engines isolated and call out any compatibility, speed or memory impact.
- **Per-architecture modules:** New model architectures should be self-contained rather than adding branches throughout existing engines:
  - `engine/<arch>/` — model loader, forward pass, CLI driver, config
  - `engine/kernels/<arch>.metal` — architecture-specific Metal kernels (reuse `mm2.metal` where it fits)
  - `<arch>/` — build script (`build_<arch>.sh` producing `build/dankattn-<arch>`), conversion/packing scripts, and reference tests
  - `server/<arch>_server.py` — thin OpenAI-compatible front end reusing `server/engine_frontend.py` (if serving is supported)
- **Zero framework dependencies in the inference path:** Inference stays pure Objective-C++ and Metal Shading Language—no PyTorch, MLX, or llama.cpp in the runtime. Python is for conversion scripts, reference checks, and the HTTP front end.

## Hardware & Verification Requirements

Build and test engine changes on Apple Silicon before requesting a merge. For documentation,
check the examples and links. For CPU-only changes, run the relevant tests and explain what
they cover. Mark inapplicable checks as such.

Run `sh tests/ci_cpu.sh` for the [CPU workflow](.github/workflows/ci-cpu.yml).
CI uses Python 3.12, `requirements.lock`, `tests/requirements-ci.txt`, CPU
PyTorch 2.10.0 and `DANKATTN_CI_REQUIRE_CONVERT=1`. Use a checkout with tags
for the upgrade tests. Register new standalone tests in the runner.

Document the test setup and results in your PR.

- Tested commit SHA, model and pack revision, and any known limitations
- Apple Silicon chip, unified memory, and macOS version
- Exact commands run and their output

**Ongoing testing is voluntary.** Contributing a patch or test results creates no obligation to maintain
a hardware port, track `main`, or benchmark future releases. For hardware outside the Studio gate, we
agree on a release tag as a baseline and record the exact commit you tested. You can decline follow-up
requests. Anyone with the relevant hardware can supply the results.

The maintainer handles integration, release decisions and the M5 Ultra checks on the merge commit.
The workflow posts the result on the PR. [Other hardware](docs/REVIEW.md#7-hardware-the-gate-doesnt-cover)
needs its own results. Detect device-specific paths at startup or make them opt-in. Always reject
unrecognized layouts. The same numerical correctness requirements apply on every device.

### Changes to existing engines
- **Correctness:** Pass the built-in bit-exactness checks (`vtest`, `ntest`, `ctest`, `jtest`, or [the pack-specific checks](docs/development.md#verification--tests), as applicable). A change that alters numerics on purpose re-blesses the golden hash and reports KL / top-1 against the reference.
- **Performance & memory:** If you touch kernels, scheduling, or GPU state/scratch buffers, include before/after benchmark numbers (`bench`, `spec`, or `pprof`) and explain any change in wired GPU memory. Compare like for like on the affected workload. A full public benchmark run is rarely needed for review.

### Adding a new model architecture
Once the scope is agreed, keep the new engine isolated and include the following evidence.
- **Reference verification:** Validate output numerically against a known-good reference (e.g., PyTorch, HuggingFace, or llama.cpp)—greedy token match or logit/KL comparison, not just "it generates text."
- **Self-contained tooling:** Include a build script, checkpoint conversion/packing script (or clear instructions), and at least one repeatable correctness/smoke test.
- **Baseline numbers:** Include prefill/decode tok/s and memory usage on your Apple Silicon machine.
- **No hot-path impact:** Verify the active engines still build and run without regressions. Describe any effect on the cost of future tests.

## Repo Hygiene & Licensing

- **No large binaries or weights:** Never commit model weights, `.bin` packs, calibration dumps, or local machine paths/secrets.
- **Docs & config:** If you add environment variables, CLI flags, or a new architecture, document them alongside the code (e.g., `config.h` and `README.md`).
- **License:** By submitting a PR, you agree that your contribution is licensed under the repository's [MIT License](LICENSE). Do not copy code from projects with incompatible licenses.
