# syntax=docker/dockerfile:1.6
# Reproducible (SOURCE_DATE_EPOCH=0) hardened Gen-2 Tinfoil confidential-compute
# image for deepseek-ai/DeepSeek-V4.1-Flash-1214 on 4x NVIDIA B300 (DEP4).
#
# Architecture & security boundary:
# - Gen-2 Maple sidecar built from ./sidecar (Go 1.27.5 static binary, based on
#   tinfoilsh/inference@995511517b32811ff74c358678d82360723ae59a):
#   * Fail-closed dual-key bearer auth (SIDECAR_AUTH_MODE=dual-key):
#       VLLM_API_KEY on /v1/*, METRICS_API_KEY on /metrics, /health exempt.
#     Keys are verified in constant time, stripped from all request headers, and
#     unset from the process environment before spawning the engine or supervisor
#     so untrusted workers never hold credentials and vLLM's fail-open
#     AuthenticationMiddleware never activates.
#   * Strict request policy (SIDECAR_REQUEST_POLICY=strict,
#     SIDECAR_REQUEST_ROUTES=chat-completions) with HMAC cache_salt isolation
#     (fail-closed 401 when a /v1/chat/completions caller omits cache_salt).
#   * Gateway-trusted X-Data-Parallel-Rank (0..3) validated at the sidecar,
#     stripped before untrusted workers, and stamped into fieldDataParallelRank
#     at the Go msgpack handoff gate (forged worker ranks are refused).
#   * Single-use confined workers (SIDECAR_WORKER_IDS=unique, Landlock ABI 5/6,
#     seccomp SINGLE_USE_SECCOMP_REFUSE_UNLISTED=1, MDWE, non-root engine 65534:65534).
#   * Liveness watchdog + SIDECAR_START_LIMIT_MINUTES + SIDECAR_END_PAUSE_SECONDS.
# - Base image: vllm/vllm-openai:v0.35.0 (linux/amd64, VLLM_BUILD_COMMIT=4cc0dd4cb95e7cbe783e2532778520cfda95b914).
# - 23 verified zero-fuzz patches (see patches/MANIFEST.md & patches/SHA256SUMS):
#   * 13 Tinfoil v0.35.0 vllm/ patches: 0008, 0011, 0012, 0013, 0014, 0015, 0017, 0021, 0022, 0048, 0054, 0063, 0067
#   * 8 upstream vLLM cherry-picks: 0101 (#69945), 0102 (#73524), 0103 (#73288), 0104 (#73873), 0105 (#73387), 0107 (#60233 / CVE-2026-154355 ReDoS), 0108 (#69078 image size precheck), 0109 (#69846 decoded image bounds)
#   * 2 Tinfoil FlashInfer 0.7.6.post1 patches: flashinfer/0007, flashinfer/0016
#   (Autotune cache intentionally omitted from DEP4 command: DEP4 runs TP=1 with
#    --no-enable-flashinfer-autotune.)

ARG GO_BUILDER_IMAGE=golang:1.27.5-alpine@sha256:373193bcdbf03ded14f4fce730caddd5fd877bebf719d7829c50a75589e45c8d
ARG VLLM_BASE_IMAGE=vllm/vllm-openai:v0.35.0@sha256:6c27307dbe2b3a583956105529245b6a5d06c69c8892f538a049468321ca06d2
ARG VLLM_BASE_COMMIT=4cc0dd4cb95e7cbe783e2532778520cfda95b914

FROM ${GO_BUILDER_IMAGE} AS sidecar
WORKDIR /src
COPY sidecar/go.mod sidecar/go.sum sidecar/*.go ./
COPY sidecar/policy/ policy/
ENV GOTOOLCHAIN=local
RUN CGO_ENABLED=0 go build -mod=readonly -trimpath -buildvcs=false \
    -ldflags="-s -w -buildid=" -o /inference-sidecar .

FROM ${VLLM_BASE_IMAGE}

ARG VLLM_BASE_COMMIT
RUN test "$VLLM_BUILD_COMMIT" = "$VLLM_BASE_COMMIT"

# /home/model is writable scratch at runtime, so Python must never import user
# site-packages from it (PYTHONNOUSERSITE=1). Disable outbound stats/downloads.
ENV PYTHONNOUSERSITE=1 \
    VLLM_CONFIDENTIAL_COMPUTE=1 \
    VLLM_DISABLE_UVA=1 \
    HF_HUB_OFFLINE=1 \
    FLASHINFER_NO_DOWNLOAD=1 \
    VLLM_NO_USAGE_STATS=1

COPY scripts/apply_tinfoil_patches.py scripts/verify_sanitize_message.py /tmp/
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
     patches/0063-keep-the-type-of-a-tool-argument-its-schema-admits.patch \
     patches/0067-follow-a-reference-to-the-schema-of-a-nested-tool-argument.patch \
     patches/0101-upstream-69945-fix-cuda-fallback-under-cc.patch \
     patches/0102-upstream-73524-deepseek-dont-stream-unwrapped-wrapper-key.patch \
     patches/0103-upstream-73288-deepseek-singular-dsml-opener.patch \
     patches/0104-upstream-73873-deepseek-v41-guard-orphan-dsml.patch \
     patches/0105-upstream-73387-bound-deepseek-v41-tool-schema-expansion.patch \
     patches/0107-upstream-60233-fix-sanitize-message-redos.patch \
     patches/0108-upstream-69078-validate-image-file-sizes-before-loading.patch \
     patches/0109-upstream-69846-harden-decoded-image-size-checks.patch \
     patches/0200-cc-unicast-p2p-specialized-decode.patch \
     patches/0210-upstream-64364-tp4-c1-specialized-decode.patch \
     patches/0211-upstream-64701-mrv2-output-copy-gather-trim.patch \
     patches/0212-wave3-fast-concurrency-and-fastboot.patch \
     /tmp/patches/
COPY patches/flashinfer/0007-flashinfer-globaltimer-include.patch \
     patches/flashinfer/0016-keep-the-profiling-graph-pool-in-use-during-a-tuning-pass.patch \
     /tmp/patches/flashinfer/

RUN python3 -B /tmp/apply_tinfoil_patches.py --recompile \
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
      /tmp/patches/0063-keep-the-type-of-a-tool-argument-its-schema-admits.patch \
      /tmp/patches/0067-follow-a-reference-to-the-schema-of-a-nested-tool-argument.patch \
      /tmp/patches/0101-upstream-69945-fix-cuda-fallback-under-cc.patch \
      /tmp/patches/0102-upstream-73524-deepseek-dont-stream-unwrapped-wrapper-key.patch \
      /tmp/patches/0103-upstream-73288-deepseek-singular-dsml-opener.patch \
      /tmp/patches/0104-upstream-73873-deepseek-v41-guard-orphan-dsml.patch \
      /tmp/patches/0105-upstream-73387-bound-deepseek-v41-tool-schema-expansion.patch \
      /tmp/patches/0107-upstream-60233-fix-sanitize-message-redos.patch \
      /tmp/patches/0108-upstream-69078-validate-image-file-sizes-before-loading.patch \
      /tmp/patches/0109-upstream-69846-harden-decoded-image-size-checks.patch \
      /tmp/patches/0200-cc-unicast-p2p-specialized-decode.patch \
      /tmp/patches/0210-upstream-64364-tp4-c1-specialized-decode.patch \
      /tmp/patches/0211-upstream-64701-mrv2-output-copy-gather-trim.patch \
      /tmp/patches/0212-wave3-fast-concurrency-and-fastboot.patch \
      /tmp/patches/flashinfer/0007-flashinfer-globaltimer-include.patch \
      /tmp/patches/flashinfer/0016-keep-the-profiling-graph-pool-in-use-during-a-tuning-pass.patch && \
    python3 -B /tmp/verify_sanitize_message.py && \
    rm -rf /tmp/apply_tinfoil_patches.py /tmp/verify_sanitize_message.py /tmp/patches

COPY launch.py /opt/tinfoil/launch.py
COPY single_use/ /opt/tinfoil/single_use/

# Pre-compile /opt/tinfoil bytecode and vLLM's model registry cache so read-only
# startups do not spawn a second model-inspection process or write into /opt.
RUN python3 -m compileall -q --invalidation-mode unchecked-hash /opt/tinfoil && \
    VLLM_CACHE_ROOT=/opt/tinfoil/vllm-cache python3 -c \
      "from vllm.model_executor.models.registry import ModelRegistry; ModelRegistry.fill_model_info_cache()" && \
    chmod -R a+rX /opt/tinfoil

COPY --from=sidecar /inference-sidecar /opt/tinfoil/inference-sidecar
ENTRYPOINT ["python3", "-I", "/opt/tinfoil/launch.py"]
