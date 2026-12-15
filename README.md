# Maple DeepSeek-V4.1-Flash-1214 Confidential Inference

Reproducible Tinfoil Confidential Compute (NVIDIA B300 / SM103) container image
and enclave configurations for **`deepseek-ai/DeepSeek-V4.1-Flash-1214`**.

## Architecture & Provenance

| Component | Pin | Notes |
| --- | --- | --- |
| Model | `deepseek-ai/DeepSeek-V4.1-Flash-1214@8108c1f477ea07125394e8be834696f6f9b13cfe` | Verified Modelwrap schema `2` pack (`noexec`, `a32857a9…_510311346176_04379db7…`) |
| Confidential VM | `0.15.9+gpu@sha256:f027ce7ed11fab97a5ca7bb58ed1398f8b02f519f02af03d92dd2f0e45c0943c` | IGVM `FORMAT_V3`, NVIDIA driver `595.112.13`, `drain_connections: true`, `include-config-in-attestation: true` |
| Base vLLM | `vllm/vllm-openai:v0.35.0@sha256:6c27307dbe2b3a583956105529245b6a5d06c69c8892f538a049468321ca06d2` | Commit `4cc0dd4cb95e7cbe783e2532778520cfda95b914`, CUDA 13.2.1, FlashInfer `0.7.6.post1`, CC V2 runner staging (`#59981`) |
| Sidecar | `ghcr.io/tinfoilsh/inference-sidecar@sha256:65ce23d6560c46a1e8614ede187fcbf9798b267aa33878905b4872404787f47d` | Static `v0.0.1` sidecar preserving Maple's dual-key bearer headers |
| Auth Guard | `maple_metrics_auth.py` (`--middleware maple_metrics_auth.MetricsAuthMiddleware`) | Stdlib-only ASGI guard: `VLLM_API_KEY` on `/v1/*`, `METRICS_API_KEY` on `/metrics`, `shim.authenticated: false`, `VLLM_USE_RUST_FRONTEND=0` |
| Vision (DeepSeek-ViT) | Enabled (`--mm-encoder-tp-mode data`) | Protected by Tinfoil `0008` + `0012` isolation, `--allowed-media-domains disabled.invalid`, and pixel/decode bounds |
| Reasoning Budgets | Upstream `1214` native (`low:50, high:75, xhigh:75, max:100`) | Tinfoil `0020` intentionally dropped; `--reasoning-effort-map '{"minimal":"low","medium":"high"}'` prevents HTTP 400 (`#62220`) |

## Vendored Patch Queue (`patches/MANIFEST.md`)

Applied strictly with zero fuzz, `ast.parse` validation, and unchecked-hash
bytecode precompilation via `scripts/apply_tinfoil_patches.py`:

- **11 Tinfoil `v0.35.0` `vllm/` patches:** `0008` (per-request MM failure isolation), `0011` (unconditional KV cache block zeroing), `0012` (per-request MM encoder batching), `0013` (shared tokenizer pool), `0014` (CUDA graph stream sync), `0015` (bounded grammar compilation time), `0017` (CC-safe spec-decode events), `0021` (fail closed on missing FlashInfer autotune cache when required), `0022` (CUDA-graph-recorded decode attention metadata for stock FlashMLA), `0048` (explicit `trtllm-gen` sparse MLA decode backend), `0054` (in-place MLA prefill output).
- **5 upstream vLLM cherry-picks:** `0101` (`#69945` CC `.cuda()` `memory_format` keyword fix), `0102` (`#73524` unwrapped DSML wrapper-key holdback), `0103` (`#73288` singular DSML openers), `0104` (`#73873` orphan DSML guard), `0105` (`#73387` 4 MiB tool-schema expansion cap).
- **2 Tinfoil FlashInfer `0.7.6.post1` patches:** `flashinfer/0007` (globaltimer include), `flashinfer/0016` (autotuner profiling graph MemPool lifecycle).
- **Rejected experimental patch:** `0201` (`#72729` parallel Rust tokenization) was permanently removed after Wave 4 load testing proved its global Rayon thread-pool fan-out caused a 343s frontend livelock under concurrent 134K agentic prompts at `10 RPS`.

## Configuration Arms

All configurations target Tinfoil `0.15.9+gpu` canonical JSON (`FORMAT_V3`),
with `read_only: true`, omitted `shm_size` (auto 50% RAM = 384 GiB), airgapped
enclave (no egress), and `allow-unencrypted-nvlink: false`:

- **Production Champion (`tinfoil-config.json`, 4x B300 `DEP4`, served as `deepseek-v4-1-flash-1214`):**
  - Based on `configs/arm-w5a-dep4-megamoe.json` with distinct served identity `--served-model-name deepseek-v4-1-flash-1214` (`models[0].name` & `containers[0].name`: `deepseek-v4-1-flash-1214`).
  - `TP1 + DP4 + EP4` (`56` vCPU / `768 GiB` RAM / `4×B300`), `FLASHMLA_MEGA_ATTN_DSV41` + `nvfp4_ds_mla` (`277.3M` aggregate KV tokens, `57.7×` All-DS peak) + `mxfp4` indexer + `deep_gemm_mega_moe` + `--all2all-backend allgather_reducescatter` + `embedding_across_dp: true` + `dspark_fused_markov: true` + `0022` + `swa_bounded_replay=True` + static DSpark `k=5` + `mbt=8192` + `seqs=128/rank` (`512` total) + `--long-prefill-token-threshold 4096` + `--prefill-schedule-interval 4` + `--no-enable-flashinfer-autotune` (clean 18-patch stack without `0201`).
  - Paired with OpenSecret CC-safe sticky `X-data-parallel-rank: hash(account, session) % 4` (stripping untrusted client headers; leaving stateless helpers unpinned for least-loaded `DPLBAsyncMPClient` dispatch). Deployable as `1×DEP4` or N+1 HA `2×DEP4` on an 8x B300 host.
- **Historical Hill-Climb Benchmark Arms (`configs/`):**
  - **Wave 1 (`TP4` Baseline vs Tuned):** `arm-a0-baseline.json` (`FLASHMLA_SPARSE_DSV41`, `fp8_ds_mla`, `seqs=64`), `arm-b1-tuned.json` (historical record of `--no-swa-bounded-replay`, now blocked on all new arms by `check_config.py`).
  - **Wave 2 (`TP4` Attention/KV Ablation):** `arm-w2a-hybrid-sparse.json`, `arm-w2b-mega-nvfp4.json` (`FLASHMLA_MEGA_ATTN_DSV41` + `nvfp4_ds_mla` TP4 winner), `arm-w2c-flashinfer-fp8.json`, `arm-w2d-mega-fp8.json`.
  - **Wave 3 (`TP4` DSpark & Batch):** `arm-w3a-w2b-fused-markov.json`, `arm-w3b-w2b-dynsd-192.json`.
  - **Wave 4A (`TP4` Champion + Pre-Baked SM103a FlashInfer Autotune):** `arm-w4a-tp4-champ-baked.json` (`seqs=144`, 3-tier DynSD `5/3/2`, fail-closed `/opt/maple/autotune/0.7.6.post1/103a`).
  - **Wave 4B/5 (`DEP4` Ablations):** `arm-w5a-dep4-megamoe.json` (**Production Champion**), `arm-w5b-dep4-fallback.json` (non-MegaMoE fallback), `arm-w5b-dep4-v2-k3-mbt16k.json` (`k=3`, `mbt=16384`, `seqs=192`), `arm-w5c-dep4-v3-k5-mbt16k.json` (`k=5`, `mbt=16384`, `seqs=192`).
  - **Wave 5/6 (`8×B300`: `120` vCPU / `1048576` MiB):** `arm-w6a-tp8.json` (`TP8`), `arm-w6b-dep8-megamoe.json` (`DEP8`, `871.3M` KV, `47.7K tok/s` synthetic `kperf`, beaten by `2×DEP4` `1.8–2.0×` on real 134K agentic SLO due to 8-rank lockstep EP barrier).

## Local Validation & Canonicalization

```bash
# Run full unit test suite (metrics auth, patch applier + SHA256SUMS, CC config invariants)
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v

# Validate configs (pass --allow-placeholders before Modelwrap / GHCR digest pinning)
python3 check_config.py --allow-placeholders --config tinfoil-config.json
python3 check_config.py --allow-placeholders --config configs/arm-a0-baseline.json
python3 check_config.py --allow-placeholders --config configs/arm-b1-tuned.json

# Verify RFC 8785 canonical JSON & SEV-SNP HOST_DATA digest with tinfoil CLI v0.19.37+
tinfoil container config configs/arm-a0-baseline.json > /dev/null
```

## Pinning & Releasing (`FORMAT_V3` / `0.15.9+gpu`)

1. **Pin Modelwrap `.mpk` & GHCR image digest:**
   ```bash
   python3 scripts/pin_release.py \
     --mpk "<64-hex>_<bytes>_<uuid>" \
     --image-digest "sha256:<64-hex>" \
     tinfoil-config.json configs/arm-a0-baseline.json configs/arm-b1-tuned.json
   ```
2. **Stage-0 live qualification** (never prints secrets; reads `VLLM_API_KEY` & `METRICS_API_KEY` from env):
   ```bash
   python3 scripts/stage0_qualify.py --base-url "https://<endpoint>" --model deepseek-v4-1-flash-1214
   ```
3. **Production release:** Tag and push `vX.Y.Z` on `main`. `.github/workflows/tinfoil-release.yml`
   builds and pushes the reproducible image (`SOURCE_DATE_EPOCH=0`), publishes a
   GitHub Sigstore build provenance attestation (`actions/attest-build-provenance`),
   pins the digest & matching `provenance.github` metadata, emits the RFC 8785
   canonical `tinfoil-config.canonical.json` (whose SHA-256 equals SEV-SNP
   `HOST_DATA` for `tinfoil-rs` `Trust::EmbeddedConfig`), and attaches both
   configs to the GitHub Release.

Secrets (`VLLM_API_KEY`, `METRICS_API_KEY`) are Tinfoil deployment settings and
must never be committed to this public repository.
