# syntax=docker/dockerfile:1.6
# Reproducible (SOURCE_DATE_EPOCH=0) Tinfoil confidential-compute image for
# deepseek-ai/DeepSeek-V4.1-Flash-1214 on 4x NVIDIA B300 (SM103).
#
# Base image & patch stack:
# - vllm/vllm-openai:v0.35.0 (linux/amd64), VLLM_BUILD_COMMIT=4cc0dd4cb95e7cbe783e2532778520cfda95b914
#   (CUDA 13.2.1, Python 3.14, FlashInfer 0.7.6.post1, NVIDIA CC V2 runner staging #59981,
#   1214-aligned anti-injection tokenization #68468, --reasoning-effort-map, DSpark).
# - Tinfoil static inference-sidecar v0.0.1 at /opt/tinfoil/inference-sidecar (preserves
#   Maple's dual-key bearer auth: VLLM_API_KEY on /v1/*, METRICS_API_KEY on /metrics).
# - Maple's stdlib-only /metrics bearer guard (maple_metrics_auth.py).
# - 19 verified zero-fuzz patches (see patches/MANIFEST.md & patches/SHA256SUMS):
#   - 11 Tinfoil v0.35.0 vllm/ patches: 0008, 0011, 0012, 0013, 0014, 0015, 0017, 0021, 0022, 0048, 0054
#     (0020 intentionally dropped to preserve 1214 native reasoning budgets; 0042 dropped — no CPU KV offload).
#   - 6 upstream vLLM cherry-picks: #69945 (CC .cuda() fix), #73524/#73288/#73873 (DSML parser fixes),
#     #73387 (4 MiB schema cap), #72729 (parallel Rust tokenization under VLLM_USE_RUST_FRONTEND=0).
#   - 2 Tinfoil FlashInfer 0.7.6.post1 patches: 0007, 0016.
# - Pre-baked SM103a (NVIDIA B300) FlashInfer 0.7.6.post1 autotune cache at /opt/maple/autotune/0.7.6.post1/103a/
#   (231 tuned mxfp8_gemm + trtllm_fp4_block_scale_moe ops across all 4 TP ranks; read-only safe).
ARG VLLM_BASE_IMAGE=vllm/vllm-openai:v0.35.0@sha256:6c27307dbe2b3a583956105529245b6a5d06c69c8892f538a049468321ca06d2
ARG VLLM_BASE_COMMIT=4cc0dd4cb95e7cbe783e2532778520cfda95b914
ARG SIDECAR_IMAGE=ghcr.io/tinfoilsh/inference-sidecar@sha256:65ce23d6560c46a1e8614ede187fcbf9798b267aa33878905b4872404787f47d

FROM ${SIDECAR_IMAGE} AS sidecar
FROM ${VLLM_BASE_IMAGE}

ARG VLLM_BASE_COMMIT
RUN test "$VLLM_BUILD_COMMIT" = "$VLLM_BASE_COMMIT"

# /root is a writable exec tmpfs at runtime, so Python must not import user
# site-packages from it (PYTHONNOUSERSITE=1). Disable outbound stats/downloads.
ENV PYTHONNOUSERSITE=1 \
    VLLM_CONFIDENTIAL_COMPUTE=1 \
    VLLM_DISABLE_UVA=1 \
    HF_HUB_OFFLINE=1 \
    FLASHINFER_NO_DOWNLOAD=1 \
    VLLM_NO_USAGE_STATS=1

COPY maple_metrics_auth.py scripts/install_metrics_auth.py scripts/apply_tinfoil_patches.py /tmp/
COPY patches/0008-fail-one-request-on-unusable-multimodal-input.patch \
     patches/0011-clear-every-newly-allocated-cache-block.patch \
     patches/0012-encode-each-requests-media-in-a-batch-of-its-own.patch \
     patches/0013-share-the-tokenizer-pool-when-it-is-deep-copied.patch \
     patches/0014-wait-for-a-graph-captures-stream-before-it-ends.patch \
     patches/0015-bound-the-time-a-requests-grammar-may-take.patch \
     patches/0017-time-speculative-steps-with-events-that-stay-timeable.patch \
     patches/0021-fail-a-start-that-must-find-its-kernel-choices.patch \
     patches/0022-replay-recorded-attention-metadata-builds-on-deepseek-v41-decode.patch \
     patches/0048-name-the-kernel-in-the-sparse-mla-decode-launch.patch \
     patches/0054-write-the-mla-prefill-output-in-place.patch \
     patches/0101-upstream-69945-fix-cuda-fallback-under-cc.patch \
     patches/0102-upstream-73524-deepseek-dont-stream-unwrapped-wrapper-key.patch \
     patches/0103-upstream-73288-deepseek-singular-dsml-opener.patch \
     patches/0104-upstream-73873-deepseek-v41-guard-orphan-dsml.patch \
     patches/0105-upstream-73387-bound-deepseek-v41-tool-schema-expansion.patch \
     patches/optional-wave4/0201-upstream-72729-parallelize-deepseek-v41-tokenization.patch \
     /tmp/patches/
COPY patches/flashinfer/0007-flashinfer-globaltimer-include.patch \
     patches/flashinfer/0016-keep-the-profiling-graph-pool-in-use-during-a-tuning-pass.patch \
     /tmp/patches/flashinfer/

RUN python3 -B /tmp/install_metrics_auth.py && \
    python3 -B /tmp/apply_tinfoil_patches.py --recompile \
      /tmp/patches/0008-fail-one-request-on-unusable-multimodal-input.patch \
      /tmp/patches/0011-clear-every-newly-allocated-cache-block.patch \
      /tmp/patches/0012-encode-each-requests-media-in-a-batch-of-its-own.patch \
      /tmp/patches/0013-share-the-tokenizer-pool-when-it-is-deep-copied.patch \
      /tmp/patches/0014-wait-for-a-graph-captures-stream-before-it-ends.patch \
      /tmp/patches/0015-bound-the-time-a-requests-grammar-may-take.patch \
      /tmp/patches/0017-time-speculative-steps-with-events-that-stay-timeable.patch \
      /tmp/patches/0021-fail-a-start-that-must-find-its-kernel-choices.patch \
      /tmp/patches/0022-replay-recorded-attention-metadata-builds-on-deepseek-v41-decode.patch \
      /tmp/patches/0048-name-the-kernel-in-the-sparse-mla-decode-launch.patch \
      /tmp/patches/0054-write-the-mla-prefill-output-in-place.patch \
      /tmp/patches/0101-upstream-69945-fix-cuda-fallback-under-cc.patch \
      /tmp/patches/0102-upstream-73524-deepseek-dont-stream-unwrapped-wrapper-key.patch \
      /tmp/patches/0103-upstream-73288-deepseek-singular-dsml-opener.patch \
      /tmp/patches/0104-upstream-73873-deepseek-v41-guard-orphan-dsml.patch \
      /tmp/patches/0105-upstream-73387-bound-deepseek-v41-tool-schema-expansion.patch \
      /tmp/patches/0201-upstream-72729-parallelize-deepseek-v41-tokenization.patch \
      /tmp/patches/flashinfer/0007-flashinfer-globaltimer-include.patch \
      /tmp/patches/flashinfer/0016-keep-the-profiling-graph-pool-in-use-during-a-tuning-pass.patch && \
    rm -rf /tmp/install_metrics_auth.py /tmp/apply_tinfoil_patches.py /tmp/maple_metrics_auth.py /tmp/patches

# Bake pre-captured SM103a FlashInfer autotune cache outside /root tmpfs so it stays
# visible on the read_only root filesystem when VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR is set.
COPY autotune/ /opt/maple/autotune/
RUN chmod -R a+rX /opt/maple/autotune

COPY --from=sidecar /inference-sidecar /opt/tinfoil/inference-sidecar
ENTRYPOINT ["/opt/tinfoil/inference-sidecar", "vllm", "serve"]
