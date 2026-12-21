# Model support

The [active list](../README.md#models) is the set of packs I'm willing to hold a release
for. You can use `dankattn models` to find their names on your Mac. Older versions list
everything the CLI recognizes together.

## What active means

I check the paths a change affects and treat regressions in those paths as release issues.
An optimization should preserve the output for the same pack, inputs and settings. If a
change intentionally affects the numbers, I want the quality comparison in the review and
the change called out in the release notes. Quantization itself changes the weights, so
comparing two packs is a separate question.

I try most ideas on Qwen4 Prime first. W4 keeps Qwen4 within reach of a 32 GB Mac.
**NemoChonk Prime** (`nemochonk`, `Dankpaws/NemoChonk-Nano-95B-A7B-Preview-DankAttn-Prime`)
is now a supported active pack as of `v2026.12.20`, exiting experimental status and
replacing **Hy4-flash** (`hy4`).

The [Studio checks](development.md#verification--tests) catch regressions. I use short,
paired benchmarks to decide whether to keep a change and run the full protocol when
there's a meaningful performance or quality claim to publish. [Published runs](https://bench.dankpaws.com/)
stay tied to their build, pack and machine. A new release doesn't refresh them automatically.

## Known hardware issue

[Open issue #11](https://github.com/Dankpaws/DankAttn/issues/11) tracks nondeterministic
Qwen4 routed-MoE prefill on M4 Max. Identical prompts can produce different greedy
output. Qwen4 serving remains disabled by default there. The override in the
[hardware table](../README.md#hardware) is for validation only. A memory profile
doesn't establish correctness on a particular chip.

## When the list changes

I can try a model, publish an experiment or accept a contribution without committing to
test that configuration on future releases. When a new pack does a job better, my starting
point is to replace the one I used for that job. Adding another active pack makes sense
when it serves a different workload or reaches Macs the current ones can't.

**NemoChonk Prime** (`nemochonk`) exited experimental status in `v2026.12.20` and is listed
under “Active packs” in `models` and `doctor`, pulling
[`Dankpaws/NemoChonk-Nano-95B-A7B-Preview-DankAttn-Prime`](https://huggingface.co/Dankpaws/NemoChonk-Nano-95B-A7B-Preview-DankAttn-Prime).
**Hy4-flash** (`hy4`, `pack-v4-h128-w6`, and `hy4-v3`) is **retired** as of `v2026.12.20`
and will no longer be supported going forward. (Note: the default `studio-gate` target still
includes `hy4` until the follow-up CI update retires it from gate builds.)

If you have a candidate, [open a proposal](https://github.com/Dankpaws/DankAttn/issues/new?template=new-model-or-feature.yml)
before doing a port. Tell me what you'd use it for, which pack it could replace or what
it adds, and how we could catch wrong answers without benchmarking the whole model.
A useful result on your Mac doesn't sign you up for future testing.

When I retire a pack, I update the active list, CLI labels and release notes together.
I keep the old results, flag known bad versions and keep small regression tests for
bugs the model exposed in shared code.

## Legacy packs

These packs have left routine testing. Existing names and sources remain available.
I welcome focused fixes with a reproducer, but I can't promise compatibility, new features,
performance work or fixes on a schedule. Please keep reporting [security problems](../SECURITY.md)
and bugs that might affect an active pack.

If you rely on a legacy pack, record `dankattn version`, the pack revision and the settings
you use before updating. Keep a working copy until you've checked your own workload.
The links below identify specific historical checks. They don't certify every feature of a release.

| Pack | Historical release or check | What to know before switching |
| --- | --- | --- |
| Qwen4-35B-A3B original W8 (`qwen4-35b-w8`) | [v2026.12.05, `b3ed4e5`](https://bench.dankpaws.com/run/2026-12-05-qwen4-35b-e8m8-dh64-df2-m5-ultra.html) | For a 64 GB+ Mac, stop the old server and [install Prime](install.md#quick-install-apple-silicon) separately. The CLI still recognizes W8. |
| Inkling-2-Mini (`inkling2`) | [v2026.12.08 run, `b056739`](https://bench.dankpaws.com/run/2026-12-08-inkling2-mini-w8-m5-ultra.html) | W4 is the active choice for 32 GB. [Architecture](../inkling2/ARCHITECTURE_AND_PERF.md) and [paired verification](inkling-verify.md) document the old engine. |
| ERNIE-5.5-Flash-Preview (`ernie55`) | [v2026.12.03 run](https://bench.dankpaws.com/run/2026-12-03-ernie55-w2-g32-w8attn-m5-ultra.html) and [Dec 12 correctness checks](https://github.com/Dankpaws/DankAttn/pull/54) | **Avoid `v2026.12.10` for ERNIE.** See the [architecture notes](../ernie55/ARCHITECTURE_AND_PERF.md) for fast and exact modes. |

ERNIE could silently skip output rows in `v2026.12.10`. The [fix in `5771c17`](https://github.com/Dankpaws/DankAttn/commit/5771c17)
also invalidates affected ERNIE prefix snapshots. The regression affected some non-default
Inkling settings too. The [shared kernel check](../bench/quant_test.mm) compares every row
with a CPU reference even when neither model is installed.

The older Hy4 v3 download (`hy4-v3`) also remains outside the active list.
[Older profiles and settings](install.md#older-installations) are available for existing installs.
