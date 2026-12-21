# Reviewing a pull request

Back to the [README](../README.md). For how to write one, see [CONTRIBUTING](../CONTRIBUTING.md).

Every pull request to `main` goes through these steps, the maintainer's own included. A step that
doesn't apply gets a one-line "n/a" in the review, and a step that was skipped says why.

## 1. Read the whole diff first

Before anything runs on the gate machine. Look hardest at what executes outside the engine: shell
scripts, `build.sh`, `install.sh`, `update.sh`, `sync.sh`, `.github/`, Python, the requirements files,
and Objective-C++ that opens files, sockets or processes. A change to `.github/` or the gate scripts
gets a second read before it is gated.

## 2. Scope

- One logical change. Stacked PRs name the PR they build on and land in order.
- A new architecture, pack, quantization format or major refactor was agreed in an issue first.
  A model proposal says which pack it could replace or what distinct use it covers. Decide
  [active support](support.md) separately from accepting an implementation.
- When two open PRs touch the same files, the review says which lands first; the other rebases and
  is gated again.

## 3. Cost

What does this add to every future change? The review answers it in a sentence or two.

- New paths through the shared core (see `.github/CODEOWNERS`) are a permanent cost to read, test and
  tune. They need a reason that outweighs that.
- Every new environment flag names its exit in the PR: promoted to the default and removed, or
  deleted. A flag that only selects hardware should become detection at startup.
- Nothing new in the inference path except Objective-C++ and Metal.

## 4. The non-negotiables

The PR keeps every rule in [CONTRIBUTING → Non-negotiables](../CONTRIBUTING.md#non-negotiables).

## 5. Correctness on the gated machine

- Check the [CPU runner](../tests/ci_cpu.sh) and its log for failures and skips.
  It runs the OpenChamber, Native and Minds suites, NemoChonk decoder and pack
  checks, and the #124 additions `test_strip_mx_fp16_scales.py` and
  `test_nc_release_fixes.cpp`. Shell syntax checks include `sync.sh` and
  `bin/dankattn`. For affected changes, check `test_nonblocking_ctrl.cpp` and
  `test_publication_locks.py` separately. Neither runs in `ci-cpu`.
- The Studio gate passed on the PR's merge commit, linked in the PR. The maintainer runs it after
  step 1: **Actions → studio-gate → Run workflow**, with the PR number and the "read the full diff" box
  ticked. Select `active` for shared changes or `qwen4` for Qwen-only work. Use `all` to
  investigate a legacy engine. Read the [coverage](development.md#verification--tests)
  and the run log. A skipped pack has no result. The workflow posts back to the PR.
- Check the affected paths beyond the standard tests. A repeatable score can still be wrong.
  When a retired model exposes a shared failure, retain a small regression test in the active gate.
- The golden score hash is unchanged. A change that alters numerics on purpose says so, reports
  KL / top-1 against the reference, and re-blesses the hash in the same PR.
- A new push makes the approval and the gate result stale. Gate again.

## 6. Speed and memory

A PR that touches kernels, scheduling or GPU buffers shows before/after numbers from one machine
(`bench`, `spec` or `pprof`), and wired GPU memory unchanged or explained. A shared-core change made
for one device shows the gated device's numbers unchanged. Use paired runs on the affected workload.
Reserve full protocol runs for meaningful changes to a published claim. Otherwise keep the dated
measurement and link it as such.

## 7. Hardware the gate doesn't cover

Agree on a release tag as the baseline. Record the exact commit tested with the chip, memory, macOS,
pack revision, commands, output and known limitations. The maintainer handles integration and repeats
the Studio gate on the merge commit. A new push requires that gate even when the other device's code
path is unchanged.

An experimental path can land behind an opt-in once it is isolated, rejects unrecognized layouts and
has reproducible correctness results on the target device. Investigate unexplained numerical differences
before accepting the affected path. Enabling it by default or committing to ongoing hardware coverage
is a separate decision.

Record the scope, chip, commit and date in the [hardware table](../README.md#hardware). If a later
change affects that path, explain which checks need repeating and why. Follow-up testing is voluntary.
Without fresh evidence, mark the affected path unverified. If it could silently produce incorrect
output, keep it disabled until the issue is resolved.

## 8. Docs

New flags and settings are documented next to the code and in the README. User-visible changes get a
CHANGELOG entry. A support change updates the [active list](../README.md#models), CLI,
[legacy records](support.md#legacy-packs), install guide and gate coverage together.

## 9. Merge

Squash merge. The PR title becomes the commit title, so it should read as a one-line description of
the change.

## Saying no

A no points at a step above. "Not now" becomes an issue that says what would change the answer.
