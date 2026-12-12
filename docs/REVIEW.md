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
- A new architecture, quantization format or major refactor was agreed in an issue first.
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

- `ci-cpu` is green.
- The Studio gate passed on the PR's merge commit, linked in the PR. The maintainer runs it after
  step 1: **Actions → studio-gate → Run workflow**, with the PR number and the "read the full diff" box
  ticked. The result is posted back to the PR.
- The golden score hash is unchanged. A change that alters numerics on purpose says so, reports
  KL / top-1 against the reference, and re-blesses the hash in the same PR.
- A new push makes the approval and the gate result stale. Gate again.

## 6. Speed and memory

A PR that touches kernels, scheduling or GPU buffers shows before/after numbers from one machine
(`bench`, `spec` or `pprof`), and wired GPU memory unchanged or explained. A shared-core change made
for one device shows the gated device's numbers unchanged.

## 7. Hardware the gate doesn't cover

Code for other hardware is detected at startup or opt-in, and refuses to run on hardware it doesn't
recognize rather than guessing. The PR carries the evidence: chip, memory, macOS, exact commands and
output. The README's hardware table records it by chip, commit and date. Evidence goes stale: a
release that changes the code path without new evidence marks that row unverified.

## 8. Docs

New flags and settings are documented next to the code and in the README. User-visible changes get a
CHANGELOG entry.

## 9. Merge

Squash merge. The PR title becomes the commit title, so it should read as a one-line description of
the change.

## Saying no

A no points at a step above. "Not now" becomes an issue that says what would change the answer.
