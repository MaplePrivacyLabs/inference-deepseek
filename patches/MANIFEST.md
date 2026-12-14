# Verified Patch Bundle — DeepSeek-V4.1-Flash-1214 on vLLM `v0.35.0`

- **Base image / commit:** `vllm/vllm-openai:v0.35.0` (`4cc0dd4cb95e7cbe783e2532778520cfda95b914`), FlashInfer `0.7.6.post1`
- **Target repo:** `MaplePrivacyLabs/inference-deepseek` (branch `deepseek-v4.1-flash-1214`)
- **Verification status:** ALL 16 main `vllm/` patches + optional Wave-4 `0201` verified against clean `v0.35.0` (`4cc0dd4cb9`) with:
  - `git apply --verbose`: **0 errors, 0 offsets, 0 fuzz**
  - `patch --strip=1 --batch --forward --fuzz=0 --no-backup-if-mismatch`: **0 errors, 0 warnings**, byte-for-byte identical to `git apply`
  - Maple's `scripts/apply_tinfoil_patches.py --package-root vllm=...`: **exact pass**, byte-for-byte identical to `git apply` (including `0022`'s `--- /dev/null` new file creation!)
  - `flashinfer/0007` & `flashinfer/0016`: strictly parsed by `apply_tinfoil_patches.parse_unified_diff` under `ALLOWED_ROOTS = ("vllm", "flashinfer")`
  - Python `3.12.16` `ast.parse` + `py_compile`: **37/37** `.py` files passed (main bundle), **39/39** `.py` files passed (main + Wave-4 `0201`)
  - Maple's `scripts/install_metrics_auth.py`: **6/6** `REQUIRED_SOURCE` needles matched with `count == 1`
  - Behavioral unit tests (`verify_bundle.py`): **ALL PASSED** (Tests A, B1–B6, C1, C2, D)

---

## 1. Main Production Bundle (18 patches total: 16 `vllm/` + 2 `flashinfer/`)

Apply in strict lexicographical order. All `vllm/` patches live at the bundle root; FlashInfer patches live in `flashinfer/` (both apply via Maple's `scripts/apply_tinfoil_patches.py` with `--recompile`!).

### A. Tinfoil `v0.35.0` patches for `vllm/` (11 patches, Apache-2.0 — include `LICENSE`)

| # | Patch | Purpose | Files | Notes / Rebase adjustments |
|---|---|---|---|---|
| 1 | `0008-fail-one-request-on-unusable-multimodal-input.patch` | Isolate malformed image/multimodal inputs to 400 per-request instead of crashing worker | 7 `vllm/` files | Kept (Vision / DeepSeek-ViT enabled) |
| 2 | `0011-clear-every-newly-allocated-cache-block.patch` | Zero-fill newly allocated KV cache blocks (CC cross-tenant memory hygiene) | `vllm/v1/kv_cache_interface.py` | Re-emitted at exact `v0.35.0` line 879 (eliminates stale line-1600 offset warning in BSD `patch`) |
| 3 | `0012-encode-each-requests-media-in-a-batch-of-its-own.patch` | Per-request ViT encoding isolation (prevents cross-request media batching side-channels / faults) | 3 `vllm/` files | Kept (Vision / DeepSeek-ViT enabled) |
| 4 | `0013-share-the-tokenizer-pool-when-it-is-deep-copied.patch` | Avoid duplicating tokenizer thread pool on deepcopy | `vllm/tokenizers/hf.py` | Unchanged from Tinfoil |
| 5 | `0014-wait-for-a-graph-captures-stream-before-it-ends.patch` | Wait for CUDA graph capture stream before exiting capture | `vllm/distributed/parallel_state.py` | Unchanged from Tinfoil |
| 6 | `0015-bound-the-time-a-requests-grammar-may-take.patch` | Bound xgrammar compilation / per-request structured-output time (DoS protection) | 4 `vllm/` files | `vllm/envs.py` hunks re-anchored directly on stock `v0.35.0` (after `VLLM_REGEX_COMPILATION_TIMEOUT_S`) without requiring Tinfoil `0001`/`0002` |
| 7 | `0017-time-speculative-steps-with-events-that-stay-timeable.patch` | Keep speculative step CUDA events timeable under CC | `vllm/v1/worker/gpu/async_utils.py` | Required for DSpark MTP under CC |
| 8 | `0021-fail-a-start-that-must-find-its-kernel-choices.patch` | Fail-closed startup via `VLLM_FLASHINFER_REQUIRE_PRECOMPUTED_AUTOTUNE=1` if autotune cache misses | `vllm/envs.py`, `vllm/model_executor/warmup/kernel_warmup.py` | Critical for airgapped CVM autotune enforcement |
| 9 | `0022-replay-recorded-attention-metadata-builds-on-deepseek-v41-decode.patch` | Replay recorded attention metadata builds on DeepSeek-V4.1 decode (cuts CPU overhead per decode step) | `vllm/config/compilation.py`, `vllm/models/deepseek_v41/nvidia/model.py`, **NEW** `vllm/models/deepseek_v41/nvidia/recorded_attn_metadata.py` | Creates 1 new file (`--- /dev/null`); verified cleanly with `apply_tinfoil_patches.py` |
| 10 | `0048-name-the-kernel-in-the-sparse-mla-decode-launch.patch` | Explicitly name FlashInfer sparse-MLA decode kernel launch | `vllm/v1/attention/backends/mla/flashinfer_mla_sparse.py` | Unchanged from Tinfoil |
| 11 | `0054-write-the-mla-prefill-output-in-place.patch` | Write MLA prefill output in-place (cuts activation memory & extra copy) | `vllm/model_executor/layers/attention/mla_attention.py` | Unchanged from Tinfoil |

### B. Upstream `vllm-project/vllm` cherry-picks for `vllm/` (5 patches, `vllm/`-only)

| # | Patch | Upstream PR / Commit | Purpose | Files |
|---|---|---|---|---|
| 12 | `0101-upstream-69945-fix-cuda-fallback-under-cc.patch` | `#69945` (`52c7dea8ab`, merged on `main`) | Pass `memory_format` as keyword-only arg in `conf_compute_utils._cuda()` fallback (prevents `TypeError` under NVIDIA CC!) | `vllm/v1/conf_compute_utils.py` |
| 13 | `0102-upstream-73524-deepseek-dont-stream-unwrapped-wrapper-key.patch` | `#73524` | Hold back streamed tool arguments when only key is an unwrapped `arguments`/`input` wrapper, preventing malformed incremental JSON | `vllm/parser/deepseek_{v32,v4}.py` |
| 14 | `0103-upstream-73288-deepseek-singular-dsml-opener.patch` | `#73288` | Support drifted singular DSML openers (`<｜DSML｜ call>`, `<｜DSML｜ tool_call>`, `<｜DSML｜tool_call>`) via `INVOKE_PREFIX` while keeping standalone prose mentions as content | `vllm/parser/deepseek_{v32,v4,v41}.py` |
| 15 | `0104-upstream-73873-deepseek-v41-guard-orphan-dsml.patch` | `#73873` | Guard genuine orphan DSML closers/params (using `｜DSML｜` token ID + bulk binary-search char-offset isolation) with `RetryableRequestError`; absorb closers in reasoning; preserve quoted prose | 9 `vllm/parser/` & `vllm/tool_parsers/` files |
| 16 | `0105-upstream-73387-bound-deepseek-v41-tool-schema-expansion.patch` | `#73387` | Enforce 4 MiB cap (`_MAX_REFERENCED_TOOL_SCHEMA_BYTES`) on repeated `tool_reference` schema expansion (returns `VLLMValidationError` / HTTP 400 instead of OOM/CPU DoS) | `vllm/entrypoints/openai/chat_completion/{batch_serving,protocol}.py`, `vllm/tokenizers/deepseek_v41{,_encoding}.py` |

### C. Tinfoil FlashInfer `0.7.6.post1` patches (`flashinfer/`, 2 patches)

| # | Patch | Purpose | Files |
|---|---|---|---|
| 17 | `flashinfer/0007-flashinfer-globaltimer-include.patch` | Include `<c10/cuda/CUDAStream.h>` in FlashInfer globaltimer kernel so autotuner compiles in vLLM image | `flashinfer/utils.py` |
| 18 | `flashinfer/0016-keep-the-profiling-graph-pool-in-use-during-a-tuning-pass.patch` | Hold `torch.cuda.MemPool` for duration of tuning pass so PyTorch doesn't reject profiling graph capture | `flashinfer/autotuner/_graph_timing.py` |

---

## 2. Optional Wave-4 Patch (`optional-wave4/`, NOT in baseline Arm A)

| Patch | Upstream PR | Purpose | Dependency & Risk Notes |
|---|---|---|---|
| `optional-wave4/0201-upstream-72729-parallelize-deepseek-v41-tokenization.patch` | `#72729` | Parallelize long plain-text chunk tokenization (`>= 1024` chars) via Rust `tokenizers` batch API for DeepSeek V4/V4.1 | **Requires `0105` applied first** (rebased cleanly on top of `0105`, preserving `_MAX_REFERENCED_TOOL_SCHEMA_BYTES` and `_add_updated_tool_schemas`). Verified bit-for-bit identical token IDs vs serial on >20 KB prompt with embedded special-token spoofing. Hold for Wave 4 A/B testing on Arm B (high-context TTFT win, monitor CPU thread contention under concurrent loads). |

---

## 3. Intentionally Dropped Tinfoil Patches

- **`0020-map-the-high-reasoning-effort-to-the-max-thinking-bu.patch` (DROPPED):** DeepSeek-V4.1-Flash-`1214` natively defines `low: 50, high: 75, xhigh: 75, max: 100` in stock `v0.35.0` (`REASONING_EFFORT_MAPPINGS`). Tinfoil's `0020` was a workaround for an older checkpoint and would break the `high` vs `max` budget separation.
- **`0042-deepseek-v41-enforce-eager.patch` (DROPPED):** `0042` forces eager execution / disables CUDA graphs on DeepSeek-V4.1, which severely degrades decode throughput (TPOT). We rely on full piecewise/full CUDA graphs (`0014` + `0022`) instead.

---

## 4. Semantic Reconciliation Notes

### `#73288` (`0103`) + `#73873` (`0104`) on `vllm/parser/deepseek_v41.py`
Upstream `#73873` originally placed singular `<｜DSML｜ tool_call>` and `<｜DSML｜tool_call>` inside `DSML_TOOL_START_VARIANTS` (`TOOL_START`), which would consume standalone mentions in prose and violate `#73288`'s `test_singular_opener_alone_is_ordinary_content`. In `0103` + `0104`, both invariants are preserved simultaneously:
- `DSML_TOOL_START_VARIANTS = ("<｜DSML｜ tool_calls>", "<｜DSML｜tool_calls>")` (plural drifted wrappers -> `TOOL_START`)
- `DSML_TOOL_END_VARIANTS = ("</｜DSML｜ tool_calls>", "</｜DSML｜tool_calls>", "</｜DSML｜ tool_call>", "</｜DSML｜tool_call>", "</｜DSML｜ call>")` (all drifted closers -> `TOOL_END`, protected by `orphan_guard_token="｜DSML｜"`)
- `INVOKE_PREFIX = _invoke_prefixes(DSML_INVOKE_PREFIX, "<｜DSML｜ call>", "<｜DSML｜ tool_call>", "<｜DSML｜tool_call>")` (singular openers only activate a tool call when immediately followed by `<｜DSML｜ invoke name="`, keeping standalone mentions verbatim `TEXT_CHUNK` content)

---

## 5. Dockerfile Integration & Verification Checksums

Copy `*.patch`, `flashinfer/*.patch`, and `LICENSE` into `patches/` (or `patches/` + `patches/flashinfer/`), and invoke Maple's upgraded `scripts/apply_tinfoil_patches.py`:

```dockerfile
RUN python3 /tmp/apply_tinfoil_patches.py --recompile \
    /tmp/patches/*.patch \
    /tmp/patches/flashinfer/*.patch
```

To verify bundle integrity before copying:
```bash
shasum -a 256 -c SHA256SUMS
```

See [`SHA256SUMS`](./SHA256SUMS) for exact SHA-256 digests of all 20 files (16 main `vllm/`, 2 `flashinfer/`, 1 `optional-wave4/`, and `LICENSE`).
