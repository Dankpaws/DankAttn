# Add Opt-In MongrelKV (`MHSP` v1/v2) Hybrid-State Injection for Qwen4

## Summary

Adds opt-in, fail-closed **MongrelKV** binary memory-page hydration (`MHSP` v1/v2 for Qwen4 QSA + GatedDeltaNet + PLE) to DankAttn's Metal 4 engine and FastAPI front end, consuming the canonical [MongrelKV](https://github.com/VisorCraft/MongrelKV) C header (`c/mongrelkv.h`) and Python reference package (`mongrelkv`) directly with **zero duplicated wire codec code**.

- **Zero overhead & disabled by default:** Standard requests without `mongrel_kv*` fields hit an O(1) bypass on both the Python server and the `OPUS` binary IPC stream. Disk page loading is strictly disabled unless started with `--enable-mongrel-kv-dir` (or `DANKATTN_MONGREL_KV_DIR`).
- **Exact DankAttn Metal 4 Qwen4 layouts (`engine/core/mongrelkv.{h,cpp}` -> `engine/core/mongrelkv_impl.cpp`):**
  - Hydrates `MHSP` v1 (`FP32` recurrent) and `MHSP` v2 (`Int8Group32` ~3.22x compression, `BF16`) pages across both `F16` and `Q8_0` page KV payloads into DankAttn's native Qwen4 slot buffers:
    - `Kc` and `vperm(d)`-permuted `Vc` (`(d & ~31) + (d & 7) * 4 + ((d >> 3) & 3)`, matching `engine/kernels/attn.metal:18`) for both **BF16 (`kv8=0`)** and **Q8_0 (`kv8=1`, with FP16 scales at byte stride `kv_cap * nkv * hd`)**.
    - `rawk` (`[n_pos][ihd]` BF16 circular indexer ring tail `p in [max(0, n_pos - 64), n_pos)` -> `ring[p & 63]`) and `bk` (`[n_pool][ihd]` FP32 pooled keys + zeroed tail padding).
    - `S` (`[nv, dv, dk]` FP32 GDN recurrent state), ping-pong `convh` (slot 0 populated, slot 1 zeroed, `conv_par=0`), ping-pong `plehist` (slot 0 populated, slot 1 zeroed, `ple_par=0`), `h_last_row`, and `tok_hist`.
  - **Two-phase atomic staging:** Decodes, verifies geometry, token vocabulary bounds, `SHA-256(le32(tok_hist)) == envelope.prefix_token_sha256`, and finite tensor conversions into host staging buffers before touching any slot buffer — failed hydration leaves target buffers completely unmodified.
  - Wire-validates `MKKV` and `CHSP` payloads fail-closed and rejects them as unsupported architectures on Qwen4 (`expected MHSP`).
- **Engine isolation & IPC (`engine/core/proto.h`, `engine/serve.inc`, `engine/*/serve.inc`, `build.sh`):**
  - Adds `FLAG_MONGREL_KV = 0x10000` (`MAX_MONGREL_KV_BYTES = 256 MiB`) to the `OPUS` packet stream.
  - `serve_mongrel_kv(*slots[0], *q)` runs strictly solo on `slots[0]` (`to_lane() == false`, `full_slot() == true` draining pool lanes), disables speculation/groups/vision/thinking-budget/prediction/LoRA, bypasses SSD `pcache_q4` reads and writes, calls `m.ensure_kv_cap(...)` unconditionally (supporting both `elastic` and `lazy_kv`), checks `q.failure` / `q.invalid_jump` on terminal replies, reports `prompt_tokens = n_pos + suffix` and `reused = n_pos`, and wipes `slots[0]` (including `m.branch_pts`) via RAII `ResetGuard` before returning so zero MongrelKV state leaks into subsequent standard requests.
  - Non-Qwen4 engines (`nemochonk`, `hy4`, `inkling2`, `ernie55`) fail closed on `FLAG_MONGREL_KV`.
  - `build.sh` auto-discovers canonical `<mongrelkv.h>` via `MONGRELKV_INCLUDE_DIR`, `../mongrelkv/c`, or `third_party/mongrelkv/c` (compiles cleanly with `-DDANKATTN_HAS_MONGRELKV=0` fail-closed stub when absent).
- **HTTP server & `spec/SECURITY.md` enforcement (`server/mongrel_kv_bridge.py`, `server/engine_frontend.py`, `server/dankattn_server.py`, `server/router.py`, `server/anthropic_compat.py`, `server/responses_compat.py`, `server/parallel_2d.py`, `server/*_server.py`):**
  - Named `server/mongrel_kv_bridge.py` so `sys.path[0] == server/` never shadows the canonical `mongrelkv` package.
  - Supports `--enable-mongrel-kv-dir` (symlink-safe canonicalized allowlist), `--mongrel-kv-hmac-key-file` (`0600`, `O_NOFOLLOW`), and `--mongrel-kv-hmac-key`, with `server/router.py` forwarding them strictly to Qwen4 (`dankattn_server.py`) child backends (keeping raw HMAC keys off child `argv`).
  - Single-read descriptor-pinned confined load (`_open_confined_parent_dirfd` + `_read_confined_leaf` + `parse_mongrelkv_page` + `verify_page_security`) transmitting exact verified on-disk wire bytes verbatim over `OPUS` with zero TOCTOU and zero lossy re-encoding.
  - Pre-stream HTTP 400 validation across `/v1/chat/completions`, `/v1/completions`, and `/v1/messages`: directory allowlist confinement (`O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, component-wise symlink & FIFO rejection), CRC32/SHA-256/combined checksum/HMAC-SHA256 verification, `system_prompt_sha256` binding (unconditionally blocking `/v1/completions` even for `sha256("")`, and rejecting non-text OpenAI/Anthropic system blocks), local `<pack>/mindfall_base_fingerprint.json` verification, strict `enable_thinking == false` enforcement across all three endpoints (blocking `enable_thinking`, `reasoning_effort`, `thinking`, `reasoning`, `output_config`, all thinking/reasoning budgets, `preserve_thinking`, and malformed/enabling `chat_template_kwargs`), multimodal media rejection, `captured_token_origin in (None, 0)`, and full `<pack>/manifest.json["config"]` + `<pack>/ngram.json` MoE/PLE/`layer_types` validation (rejecting dense packs pre-stream).
  - Fails closed on unsupported endpoints (`/v1/responses`, `/v1/infill`, `/v1/parallel`, `/v1/minds/*`, `/v1/native/*`) and non-Qwen4 servers, escapes untrusted `prompt_cache_key` starting with `mongrelkv:`, and skips `EngineProc.reqs` crash-resume replay for MongrelKV requests.

## Verification Scope (Linux Host vs. Apple Silicon Metal 4)

Verified on an **x86_64 Linux host** (GCC + Clang C++20 with ASan/UBSan and Python FastAPI `TestClient`):

- **C++20 Host & Conformance (`tests/test_mongrelkv.cpp` + `engine/core/mongrelkv_impl.cpp`):**
  - Compiled & executed with **both `g++` and `clang++`** under `-std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -DDANKATTN_HAS_MONGRELKV=1` (**0 warnings, 0 leaks, 0 UB**):
    - `OPUS` `FLAG_MONGREL_KV` framing roundtrip + zero/oversized/truncated rejections.
    - 24-cell Qwen4 Metal 4 layout matrix (`n_pos = 12, 72` circular ring wrap x `F16, Q8_0` KV x `FP32, INT8_G32, BF16` recurrent x `kv8 = false, true`), verifying exact `Kc`, `vperm(d)` `Vc`, `kv8` half scales, `rawk` ring tail, `bk` pooled keys + padding, `S`, ping-pong `convh` & `plehist`, `h_last_row`, and `tok_hist`.
    - Two-phase atomic failure zero-mutation sentinel (`0xA5`) proof across 8 negative cases.
    - Official MongrelKV conformance sweep (**11 positive + 34 negative PASS**) + POSIX `mk_read_file_confined` traversal/symlink/`mkfifo` rejections.
  - Verified `-DDANKATTN_HAS_MONGRELKV=0` fail-closed stub compilation & execution.
  - Verified existing `tests/test_minds_proto.cpp` and `tests/test_qwen_plan.cpp` remain green.
- **Python HTTP & Security (`tests/test_mongrelkv.py` + `tests/test_http_security.py`):**
  - `python -m unittest tests/test_mongrelkv.py tests/test_http_security.py -v`: **13/13 PASS** (incl. canonical 45/45 conformance, `EngineProc._pack`/`_submit` binary cross-check, bit-exact `Int8Group32` passthrough, `manifest.json["config"]` + `ngram.json` + dense-pack checks, `--mongrel-kv-hmac-key-file` + `router.py` forwarding, and live FastAPI `TestClient` across all endpoints & adversarial HTTP 400s).
  - `python -m compileall -q server tests/test_mongrelkv.py` & `ruff check server/mongrel_kv_bridge.py tests/test_mongrelkv.py`: **0 errors**.
- **Apple Silicon Metal 4 runtime note:** Objective-C++ (`build.sh` / `engine/*.mm` / Metal 4 GPU execution on Apple Silicon) was **not** compiled or executed on this Linux host and should be verified with `sh build.sh qwen4` on macOS Apple Silicon before merging.
