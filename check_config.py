"""Validate Maple's DeepSeek-V4.1-Flash-1214 Tinfoil 0.15.9+gpu JSON config & CC invariants.

Uses only the Python standard library so CI, local benchmarking, and release
workflows run without installing third-party packages.

Modes:
- Default (strict): rejects Modelwrap and zero-digest image placeholders.
- `--allow-placeholders`: permits explicit pre-Modelwrap / pre-GHCR-publish
  placeholders while enforcing every confidential-compute, auth, airgap,
  canonical-JSON, and vLLM CLI invariant.
- `--require-pinned-image`: requires a real non-zero immutable GHCR digest and
  real Modelwrap MPK values (used by release workflows).
- `--require-provenance`: additionally requires `containers[0].provenance.github`
  matching `MaplePrivacyLabs/inference-deepseek` (`repository_id: "1424812196"`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent

GITHUB_REPOSITORY = "MaplePrivacyLabs/inference-deepseek"
GITHUB_REPOSITORY_ID = "1424812196"
IMAGE = "ghcr.io/mapleprivacylabs/inference-deepseek"
UPSTREAM_VLLM_IMAGE = (
    "vllm/vllm-openai:v0.35.0"
    "@sha256:6c27307dbe2b3a583956105529245b6a5d06c69c8892f538a049468321ca06d2"
)
UPSTREAM_VLLM_COMMIT = "4cc0dd4cb95e7cbe783e2532778520cfda95b914"
SIDECAR_IMAGE = (
    "ghcr.io/tinfoilsh/inference-sidecar"
    "@sha256:65ce23d6560c46a1e8614ede187fcbf9798b267aa33878905b4872404787f47d"
)

CVM_VERSION_0159_GPU = (
    "0.15.9+gpu@sha256:f027ce7ed11fab97a5ca7bb58ed1398f8b02f519f02af03d92dd2f0e45c0943c"
)
ALLOWED_CVM_VERSIONS = {CVM_VERSION_0159_GPU}

TARGET_REPO = (
    "deepseek-ai/DeepSeek-V4.1-Flash-1214@8108c1f477ea07125394e8be834696f6f9b13cfe"
)
# Both 1214 commits have byte-identical weights, config.json, tokenizer, and encoding.py
# (1589ebaa only updated a README.md footnote vs 8108c1f4).
ALLOWED_TARGET_REPOS = {
    TARGET_REPO,
    "deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522",
}

PLACEHOLDER_PREFIX = "REPLACE_AFTER_MODELWRAP_"
TARGET_MPK_PLACEHOLDER = "REPLACE_AFTER_MODELWRAP_DEEPSEEK_V41_FLASH_1214_HASH_BYTES_UUID"
TARGET_HASH_PLACEHOLDER = "REPLACE_AFTER_MODELWRAP_DEEPSEEK_V41_FLASH_1214_HASH"
PLACEHOLDER_IMAGE_DIGEST = "sha256:" + ("0" * 64)
PLACEHOLDER_IMAGE = f"{IMAGE}@{PLACEHOLDER_IMAGE_DIGEST}"

IMAGE_RE = re.compile(rf"^{re.escape(IMAGE)}@(?P<digest>sha256:[0-9a-f]{{64}})$")
MPK_RE = re.compile(
    r"^(?P<hash>[0-9a-f]{64})_(?P<bytes>[1-9][0-9]*)_"
    r"(?P<uuid>[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$"
)
WORKFLOW_RE = re.compile(r"^[A-Za-z0-9_.-]+\.ya?ml$")
TAG_REF_RE = re.compile(r"^refs/tags/v[0-9]+\.[0-9]+\.[0-9]+([+-][A-Za-z0-9.-]+)?$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")

MAX_JSON_INTEGER = (1 << 53) - 1

ALLOWED_TOP_LEVEL_KEYS = {
    "cvm-version",
    "cpus",
    "memory",
    "gpus",
    "models",
    "containers",
    "shim",
    "security",
}

# `shm_size` is intentionally forbidden: cvmimage automatically sizes /dev/shm
# to 50% of CVM RAM (384 GiB) when omitted, avoiding small-shm OOMs on 1M ctx.
FORBIDDEN_CONTAINER_KEYS = {
    "cvm_admin",
    "privileged",
    "cap_add",
    "cap_drop",
    "security_opt",
    "pid",
    "devices",
    "networks",
    "ports",
    "shm_size",
    "volumes",
    "persistent_volumes",
    "keys",
}

ALLOWED_CONTAINER_KEYS = {
    "name",
    "image",
    "provenance",
    "runtime",
    "read_only",
    "gpus",
    "restart",
    "secrets",
    "env",
    "command",
    "tmpfs",
    "healthcheck",
}

# Required CC, airgap, media-DoS, and writable-tmpfs cache environment variables.
# Note: VLLM_ALLREDUCE_USE_FLASHINFER=1 with backend=trtllm IS CC-safe on B300
# NVLink P2P for DeepSeek-V4.1 (unlike mnnvl multicast or symm_mem).
REQUIRED_ENV = {
    "VLLM_CONFIDENTIAL_COMPUTE": "1",
    "VLLM_DISABLE_UVA": "1",
    "NCCL_NVLS_ENABLE": "0",
    "VLLM_ALLREDUCE_USE_SYMM_MEM": "0",
    "VLLM_USE_NCCL_SYMM_MEM": "0",
    "VLLM_ALLREDUCE_USE_FLASHINFER": "1",
    "VLLM_FLASHINFER_ALLREDUCE_BACKEND": "trtllm",
    "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC": "0",
    "VLLM_ENABLE_GEMM_RS": "0",
    "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
    "VLLM_USE_RUST_FRONTEND": "0",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
    "PYTORCH_ALLOC_CONF": "expandable_segments:False",
    "HF_HUB_OFFLINE": "1",
    "FLASHINFER_NO_DOWNLOAD": "1",
    "FLASHINFER_AUTOTUNE_TIMER": "cuda_event",
    "VLLM_NO_USAGE_STATS": "1",
    "OMP_NUM_THREADS": "1",
    "VLLM_MAX_IMAGE_PIXELS": "13107200",
    "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES": "209715200",
    "VLLM_CACHE_ROOT": "/root/.cache/vllm",
    "TRITON_CACHE_DIR": "/root/.cache/triton",
    "TORCHINDUCTOR_CACHE_DIR": "/root/.cache/inductor",
    "TORCH_EXTENSIONS_DIR": "/root/.cache/torch-extensions",
    "FLASHINFER_WORKSPACE_BASE": "/root/.cache/flashinfer",
    "NUMBA_CACHE_DIR": "/root/.cache/numba",
    "DG_JIT_CACHE_DIR": "/root/.cache/deep_gemm",
}

OPTIONAL_ALLOWED_ENV_KEYS = {
    "VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE",
    "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR",
    "VLLM_FLASHINFER_ALLREDUCE_BACKEND",
    "VLLM_RANDOMIZE_DP_DUMMY_INPUTS",
    "VLLM_RPC_TIMEOUT",
}

EXPECTED_PUBLIC_PATHS = [
    "/v1/chat/completions",
    "/v1/models",
    "/v1/responses",
    "/health",
    "/metrics",
]

# Explicit DeepSeek-V4.1-Flash-1214 B300 CC landmines:
# - --trust-remote-code: never execute unattested runtime code inside enclave.
# - --language-model-only: Maple keeps DeepSeek-ViT enabled (protected by 0008+0012).
# - --enable-ep-weight-filter: silently zeroes 75%-87.5% of DSpark's 128 draft
#   experts on EP ranks >0 in v0.35.0 (adapt_draft_model_config leaves
#   n_routed_experts=384, so DefaultModelLoader filters mtp.*.ffn.experts.* using
#   target rank ranges instead of 128-expert draft ranges; #70841).
# - --kv-offloading-size / --kv-transfer-config: encrypted PCIe offload penalty.
FORBIDDEN_CLI_FLAGS = {
    "--trust-remote-code",
    "--language-model-only",
    "--enable-ep-weight-filter",
    "--kv-offloading-size",
    "--kv-transfer-config",
}

ALLOWED_ATTENTION_BACKENDS = {
    "FLASHMLA_SPARSE_DSV41",
    "FLASHMLA_MEGA_ATTN_DSV41",
    "FLASHINFER_MLA_SPARSE_DSV41",
}

ALLOWED_KV_CACHE_DTYPES = {"fp8_ds_mla", "fp8", "auto", "nvfp4_ds_mla"}

ALLOWED_SERVED_MODEL_NAMES = {
    "deepseek-v4-1-flash",
    "deepseek-v4-1-flash-1214",
}

VALID_VARIANTS = ("arm-a0", "arm-b1", "dep4-champion", "generic")

VARIANT_SPECS: dict[str, dict[str, Any]] = {
    "arm-a0": {
        "max_model_len": "1048576",
        "max_num_seqs": "64",
        "max_num_batched_tokens": "8192",
        "gpu_memory_utilization": "0.90",
        "prefill_schedule_interval": "4",
        "attention_backend": "FLASHMLA_SPARSE_DSV41",
        "kv_cache_dtype": "fp8_ds_mla",
        "attention_config": None,
        "no_swa_bounded_replay": False,
        "async_scheduling": False,
        "batch_sharded_sampling": False,
        "prefill_capture_sizes": [512, 1024, 2048, 4096, 8192],
        "dspark": {
            "method": "dspark",
            "num_speculative_tokens": 5,
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "block",
            "enable_adaptive_verification": False,
        },
    },
    "arm-b1": {
        "max_model_len": "1048576",
        "max_num_seqs": "256",
        "max_num_batched_tokens": "16384",
        "gpu_memory_utilization": "0.92",
        "prefill_schedule_interval": "4",
        "attention_backend": "FLASHMLA_SPARSE_DSV41",
        "kv_cache_dtype": "fp8_ds_mla",
        "attention_config": {
            "indexer_kv_dtype": "mxfp4",
            "indexer_sparse_logits": True,
        },
        "no_swa_bounded_replay": True,
        "async_scheduling": True,
        "batch_sharded_sampling": True,
        "prefill_capture_sizes": [512, 1024, 2048, 4096, 8192, 16384],
        "dspark": {
            "method": "dspark",
            "num_speculative_tokens": 5,
            "num_speculative_tokens_per_batch_size": [
                [1, 32, 5],
                [33, 96, 3],
                [97, 192, 2],
                [193, 256, 1],
            ],
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "block",
            "enable_adaptive_verification": False,
        },
    },
    "dep4-champion": {
        "served_model_name": "deepseek-v4-1-flash-1214",
        "tp_size": 1,
        "dp_size": 4,
        "expert_parallel": True,
        "max_model_len": "1048576",
        "max_num_seqs": "128",
        "max_num_batched_tokens": "8192",
        "long_prefill_token_threshold": "4096",
        "gpu_memory_utilization": "0.92",
        "prefill_schedule_interval": "4",
        "attention_backend": "FLASHMLA_MEGA_ATTN_DSV41",
        "kv_cache_dtype": "nvfp4_ds_mla",
        "attention_config": {
            "indexer_kv_dtype": "mxfp4",
            "indexer_sparse_logits": True,
        },
        "kernel_config": {
            "moe_backend": "deep_gemm_mega_moe",
            "sparse_indexer_topk_backend": "deep_select",
        },
        "additional_config": {
            "dspark_fused_markov": True,
        },
        "randomize_dp_dummy_inputs": "1",
        "no_swa_bounded_replay": False,
        "async_scheduling": True,
        "batch_sharded_sampling": False,
        "prefill_capture_sizes": [512, 1024, 2048, 4096, 8192],
        "dspark": {
            "method": "dspark",
            "num_speculative_tokens": 5,
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "block",
            "enable_adaptive_verification": False,
        },
    },
}


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        out[key] = val
    return out


def _check_tinfoil_json_types(value: Any, path: str = "$") -> None:
    """Enforce tinfoil-config v0.3.2 JSON rules: no null, integers only (|n| <= 2^53-1)."""
    if value is None:
        raise ValueError(f"JSON null is forbidden by tinfoil-config at {path}")
    if isinstance(value, bool):
        return
    if isinstance(value, int):
        if value > MAX_JSON_INTEGER or value < -MAX_JSON_INTEGER:
            raise ValueError(f"JSON integer out of RFC 8785 exact range at {path}: {value}")
        return
    if isinstance(value, float):
        raise ValueError(
            f"JSON floats are forbidden by tinfoil-config at {path} (got {value!r}); write decimals as strings"
        )
    if isinstance(value, str):
        return
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _check_tinfoil_json_types(item, f"{path}[{idx}]")
        return
    if isinstance(value, dict):
        for k, v in value.items():
            _check_tinfoil_json_types(v, f"{path}.{k}")
        return
    raise ValueError(f"Unsupported JSON value at {path}: {type(value).__name__}")


def load_json_config(config_text: str) -> dict[str, Any]:
    try:
        doc = json.loads(config_text, object_pairs_hook=_no_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON configuration: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError("Top-level JSON configuration must be an object")
    _check_tinfoil_json_types(doc)
    return doc


def canonicalize(doc: dict[str, Any]) -> bytes:
    """Produce RFC 8785 canonical JSON matching `tinfoil container config` byte-for-byte."""
    _check_tinfoil_json_types(doc)
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def canonical_digest(doc: dict[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(canonicalize(doc)).hexdigest()


def _parse_command_flags(command: list[str]) -> tuple[dict[str, list[str]], set[str]]:
    """Parse `--flag [value]` entries from vLLM's argv list."""
    values: dict[str, list[str]] = {}
    booleans: set[str] = set()
    index = 0
    while index < len(command):
        token = command[index]
        if not isinstance(token, str) or not token.startswith("--"):
            raise ValueError(f"Unexpected positional command argument: {token!r}")
        if index + 1 < len(command) and not str(command[index + 1]).startswith("--"):
            values.setdefault(token, []).append(str(command[index + 1]))
            index += 2
        else:
            if token in booleans:
                raise ValueError(f"Duplicate boolean flag: {token}")
            booleans.add(token)
            index += 1
    return values, booleans


def _require_single_flag(values: dict[str, list[str]], flag: str) -> str:
    found = values.get(flag)
    if not found or len(found) != 1:
        raise ValueError(f"Expected exactly one {flag} argument, found {found!r}")
    return found[0]


def _check_mpk(
    mpk: object,
    *,
    allow_placeholders: bool,
    label: str,
) -> str:
    if not isinstance(mpk, str):
        raise ValueError(f"Model {label!r} mpk must be a string")
    if PLACEHOLDER_PREFIX in mpk:
        if not allow_placeholders:
            raise ValueError(
                f"Model {label!r} still contains a Modelwrap placeholder ({mpk!r}); "
                "replace it with real Modelwrap output before release"
            )
        if mpk != TARGET_MPK_PLACEHOLDER:
            raise ValueError(
                f"Model {label!r} placeholder must be {TARGET_MPK_PLACEHOLDER!r}, got {mpk!r}"
            )
        return TARGET_HASH_PLACEHOLDER
    match = MPK_RE.fullmatch(mpk)
    if match is None:
        raise ValueError(
            f"Model {label!r} mpk must match <64-hex>_<bytes>_<uuid>, got {mpk!r}"
        )
    return match.group("hash")


def _check_provenance(provenance: Any, *, required: bool) -> None:
    if provenance is None:
        if required:
            raise ValueError("Release configuration must pin containers[0].provenance.github")
        return
    if not isinstance(provenance, dict) or set(provenance.keys()) != {"github"}:
        raise ValueError(f"containers[0].provenance must contain only 'github', got {provenance!r}")
    gh = provenance["github"]
    expected_keys = {"repository", "repository_id", "workflow", "ref", "commit"}
    if not isinstance(gh, dict) or set(gh.keys()) != expected_keys:
        raise ValueError(f"containers[0].provenance.github must have keys {sorted(expected_keys)}")
    if gh["repository"] != GITHUB_REPOSITORY:
        raise ValueError(
            f"provenance.github.repository must be {GITHUB_REPOSITORY!r}, got {gh['repository']!r}"
        )
    if gh["repository_id"] != GITHUB_REPOSITORY_ID:
        raise ValueError(
            f"provenance.github.repository_id must be {GITHUB_REPOSITORY_ID!r}, got {gh['repository_id']!r}"
        )
    if not isinstance(gh["workflow"], str) or not WORKFLOW_RE.fullmatch(gh["workflow"]):
        raise ValueError(f"Invalid provenance.github.workflow: {gh['workflow']!r}")
    if not isinstance(gh["ref"], str) or not TAG_REF_RE.fullmatch(gh["ref"]):
        raise ValueError(f"provenance.github.ref must be a release tag ref, got {gh['ref']!r}")
    if not isinstance(gh["commit"], str) or not COMMIT_RE.fullmatch(gh["commit"]):
        raise ValueError(f"provenance.github.commit must be 40 lowercase hex chars, got {gh['commit']!r}")


def detect_variant(config_path: Path) -> str:
    name = config_path.name
    mapping = {
        "tinfoil-config.json": "dep4-champion",
        "arm-a0-baseline.json": "arm-a0",
        "arm-b1-tuned.json": "arm-b1",
    }
    return mapping.get(name, "generic")


def check(
    config_text: str,
    *,
    require_pinned_image: bool = False,
    require_provenance: bool = False,
    allow_placeholders: bool = False,
    allow_autotune_capture: bool = False,
    variant: str = "generic",
) -> dict[str, Any]:
    """Raise ValueError unless `config_text` satisfies all DS4.1 B300 CC invariants."""
    if variant not in VALID_VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VALID_VARIANTS}")

    effective_allow_placeholders = (
        allow_placeholders and not require_pinned_image and not require_provenance
    )
    if not effective_allow_placeholders and PLACEHOLDER_PREFIX in config_text:
        raise ValueError(
            "Configuration contains Modelwrap placeholders; substitute real "
            "Modelwrap root/bytes/UUID values (or pass --allow-placeholders for pre-Modelwrap checks)"
        )

    doc = load_json_config(config_text)

    extra_top = set(doc.keys()) - ALLOWED_TOP_LEVEL_KEYS
    if extra_top:
        raise ValueError(f"Disallowed top-level keys (e.g. egress/network): {sorted(extra_top)}")
    missing_top = ALLOWED_TOP_LEVEL_KEYS - set(doc.keys())
    if missing_top:
        raise ValueError(f"Missing required top-level keys: {sorted(missing_top)}")

    if doc["cvm-version"] not in ALLOWED_CVM_VERSIONS:
        raise ValueError(
            f"Expected cvm-version in {sorted(ALLOWED_CVM_VERSIONS)}, got {doc['cvm-version']!r}"
        )

    gpus = doc["gpus"]
    if gpus not in (4, 8):
        raise ValueError(f"Expected gpus in {{4, 8}}, got {gpus!r}")
    if gpus == 4:
        if doc["cpus"] != 56:
            raise ValueError(f"Expected cpus 56 for 4x B300 CVM, got {doc['cpus']!r}")
        if doc["memory"] != 786432:
            raise ValueError(f"Expected memory 786432 (768 GiB) for 4x B300 CVM, got {doc['memory']!r}")
    elif gpus == 8:
        if doc["cpus"] not in (120, 128):
            raise ValueError(f"Expected cpus in {{120, 128}} for 8x B300 CVM, got {doc['cpus']!r}")
        if doc["memory"] not in (524288, 786432, 1048576, 1966080):
            raise ValueError(
                f"Expected memory in {{524288, 786432, 1048576, 1966080}} for 8x B300 CVM, got {doc['memory']!r}"
            )

    # Security block: mandatory for 0.15.9+gpu FORMAT_V3 attestation and encrypted NVLink.
    security = doc["security"]
    if not isinstance(security, dict) or set(security.keys()) != {
        "allow-unencrypted-nvlink",
        "include-config-in-attestation",
    }:
        raise ValueError(f"Unexpected security block: {security!r}")
    if security["allow-unencrypted-nvlink"] is not False:
        raise ValueError("security.allow-unencrypted-nvlink MUST be false under CC")
    if security["include-config-in-attestation"] is not True:
        raise ValueError("security.include-config-in-attestation MUST be true")

    # Models block: single schema: 2 MPK pack pinned to 1214 HF SHA.
    models = doc["models"]
    if not isinstance(models, list) or len(models) != 1:
        raise ValueError("Expected exactly one model entry")
    target_model = models[0]
    if not isinstance(target_model, dict):
        raise ValueError("models[0] must be an object")
    served_model_name = target_model.get("name")
    if (
        served_model_name not in ALLOWED_SERVED_MODEL_NAMES
        or target_model.get("repo") not in ALLOWED_TARGET_REPOS
    ):
        raise ValueError(f"Unexpected target model entry: {target_model!r}")
    if target_model.get("schema") != 2:
        raise ValueError(f"Expected target model schema 2, got {target_model.get('schema')!r}")
    if target_model.get("exec") is True:
        raise ValueError("Model pack must remain noexec")
    target_hash = _check_mpk(
        target_model.get("mpk"),
        allow_placeholders=effective_allow_placeholders,
        label=served_model_name,
    )

    # Containers block.
    containers = doc["containers"]
    if not isinstance(containers, list) or len(containers) != 1:
        raise ValueError("Expected exactly one container entry")
    container = containers[0]
    if not isinstance(container, dict):
        raise ValueError("containers[0] must be an object")

    forbidden_present = set(container.keys()) & FORBIDDEN_CONTAINER_KEYS
    if forbidden_present:
        raise ValueError(f"Forbidden container keys present: {sorted(forbidden_present)}")
    unknown_container = set(container.keys()) - ALLOWED_CONTAINER_KEYS
    if unknown_container:
        raise ValueError(f"Unexpected container keys: {sorted(unknown_container)}")

    if container.get("name") != served_model_name:
        raise ValueError(
            f"Expected container name {served_model_name!r} to match models[0].name, got {container.get('name')!r}"
        )

    image = container.get("image")
    if not isinstance(image, str):
        raise ValueError(f"containers[0].image must be a string, got {image!r}")
    img_match = IMAGE_RE.fullmatch(image)
    if img_match is None:
        raise ValueError(
            f"containers[0].image must be pinned as {IMAGE}@sha256:<64-hex>, got {image!r}"
        )
    if img_match.group("digest") == PLACEHOLDER_IMAGE_DIGEST:
        if not effective_allow_placeholders:
            raise ValueError(
                f"containers[0].image uses placeholder zero digest ({image!r}); "
                "pin the published GHCR digest before release"
            )

    _check_provenance(container.get("provenance"), required=require_provenance)

    if container.get("runtime") != "nvidia":
        raise ValueError(f"Expected runtime 'nvidia', got {container.get('runtime')!r}")
    if container.get("read_only") is not True:
        raise ValueError("Container must set read_only: true")
    if container.get("gpus") != "all":
        raise ValueError(f"Expected gpus 'all', got {container.get('gpus')!r}")
    if container.get("restart") != "always":
        raise ValueError(f"Expected restart 'always', got {container.get('restart')!r}")
    if container.get("secrets") != ["VLLM_API_KEY", "METRICS_API_KEY"]:
        raise ValueError(
            f"Expected secrets ['VLLM_API_KEY', 'METRICS_API_KEY'], got {container.get('secrets')!r}"
        )

    tmpfs = container.get("tmpfs")
    if not isinstance(tmpfs, dict) or set(tmpfs.keys()) != {"/tmp", "/root"}:
        raise ValueError(f"Expected tmpfs mounts for /tmp and /root, got {tmpfs!r}")
    if tmpfs["/tmp"] != "size=16g,mode=1777,exec":
        raise ValueError(f"Unexpected /tmp tmpfs mount options: {tmpfs['/tmp']!r}")
    if tmpfs["/root"] != "size=40g,mode=0700,exec":
        raise ValueError(f"Unexpected /root tmpfs mount options: {tmpfs['/root']!r}")

    healthcheck = container.get("healthcheck")
    if healthcheck != {
        "test": ["CMD", "curl", "-sf", "http://localhost:8001/health"],
        "interval": "30s",
        "timeout": "5s",
        "start_period": "120m",
    }:
        raise ValueError(f"Unexpected healthcheck configuration: {healthcheck!r}")

    # Environment variables.
    raw_env = container.get("env")
    if not isinstance(raw_env, list):
        raise ValueError("Container env must be a list of single-key mappings")
    env_map: dict[str, str] = {}
    for entry in raw_env:
        if not isinstance(entry, dict) or len(entry) != 1:
            raise ValueError(f"Each env entry must be a single-key map, got {entry!r}")
        key, val = next(iter(entry.items()))
        if key in env_map:
            raise ValueError(f"Duplicate env variable {key!r}")
        if not isinstance(val, str):
            raise ValueError(f"Env value for {key!r} must be a string, got {val!r}")
        env_map[key] = val

    missing_or_wrong = {k: (REQUIRED_ENV[k], env_map.get(k)) for k in REQUIRED_ENV if env_map.get(k) != REQUIRED_ENV[k]}
    extra_env = set(env_map.keys()) - set(REQUIRED_ENV.keys()) - OPTIONAL_ALLOWED_ENV_KEYS
    if missing_or_wrong or extra_env:
        raise ValueError(
            f"Env invariant violation: wrong/missing={missing_or_wrong!r}, unexpected={sorted(extra_env)!r}"
        )
    if "VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE" in env_map and env_map[
        "VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE"
    ] not in ("0", "1"):
        raise ValueError("VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE must be '0' or '1'")
    if "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR" in env_map:
        cache_dir = env_map["VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"]
        if not cache_dir.startswith("/opt/maple/autotune/"):
            raise ValueError(
                "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR must live under /opt/maple/autotune/ "
                f"(never /root or /tmp tmpfs which shadow image files), got {cache_dir!r}"
            )
    if "VLLM_RANDOMIZE_DP_DUMMY_INPUTS" in env_map and env_map[
        "VLLM_RANDOMIZE_DP_DUMMY_INPUTS"
    ] not in ("0", "1"):
        raise ValueError("VLLM_RANDOMIZE_DP_DUMMY_INPUTS must be '0' or '1'")
    if "VLLM_RPC_TIMEOUT" in env_map:
        rpc_raw = env_map["VLLM_RPC_TIMEOUT"]
        if not rpc_raw.isdigit() or not (10_000 <= int(rpc_raw) <= 3_600_000):
            raise ValueError(
                f"VLLM_RPC_TIMEOUT must be an integer millisecond string in [10000, 3600000], got {rpc_raw!r}"
            )

    # Command / CLI flags.
    command = container.get("command")
    if not isinstance(command, list) or not command:
        raise ValueError("Container command must be a non-empty list")
    flags, booleans = _parse_command_flags(command)

    for forbidden in FORBIDDEN_CLI_FLAGS:
        if forbidden in flags or forbidden in booleans:
            raise ValueError(f"Forbidden CLI flag present: {forbidden}")

    if "--no-swa-bounded-replay" in booleans and variant != "arm-b1":
        raise ValueError(
            "--no-swa-bounded-replay is forbidden (Wave 1 proved it shrinks block_size 128->32, "
            "causes spurious ct=0 prefix cache misses, and regresses long-ctx prefill by -22% to -35%)"
        )

    if "--all2all-backend" in flags:
        a2a = _require_single_flag(flags, "--all2all-backend")
        if a2a != "allgather_reducescatter":
            raise ValueError(
                f"--all2all-backend {a2a!r} is forbidden under B300 CC; use 'allgather_reducescatter'"
            )
    elif "--enable-expert-parallel" in booleans:
        raise ValueError(
            "--enable-expert-parallel must explicitly pass --all2all-backend allgather_reducescatter under B300 CC"
        )

    expected_target_path = f"/tinfoil/mpk/mpk-{target_hash}"
    if _require_single_flag(flags, "--model") != expected_target_path:
        raise ValueError(
            f"--model must match models[0].mpk ({expected_target_path!r}), "
            f"got {flags.get('--model')!r}"
        )

    universal_value_flags = {
        "--served-model-name": served_model_name,
        "--tokenizer-mode": "deepseek_v41",
        "--safetensors-load-strategy": "prefetch",
        "--mm-encoder-tp-mode": "data",
        "--tool-call-parser": "deepseek_v41",
        "--reasoning-parser": "deepseek_v41",
        "--scheduling-policy": "priority",
        "--allowed-media-domains": "disabled.invalid",
        "--middleware": "maple_metrics_auth.MetricsAuthMiddleware",
        "--port": "8001",
    }
    for flag, expected_val in universal_value_flags.items():
        actual = _require_single_flag(flags, flag)
        if actual != expected_val:
            raise ValueError(f"Expected {flag} {expected_val!r}, got {actual!r}")

    tp_size = int(_require_single_flag(flags, "--tensor-parallel-size"))
    dp_size = int(flags["--data-parallel-size"][0]) if "--data-parallel-size" in flags else 1
    if tp_size * dp_size != gpus:
        raise ValueError(
            f"TP ({tp_size}) * DP ({dp_size}) must equal gpus ({gpus})"
        )
    if tp_size == 1 and "--enable-batch-sharded-sampling" in booleans:
        raise ValueError(
            "--enable-batch-sharded-sampling raises ValueError when tp_size == 1 (vllm.py:3561)"
        )
    if tp_size == 1 and env_map.get("VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE") == "1":
        raise ValueError(
            "VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE=1 is incompatible with tp_size == 1 (DEP4/DEP8) "
            "because world_size==1 selects autotune_v2, which collides with patch 0021; keep --no-enable-flashinfer-autotune"
        )

    attn_backend = _require_single_flag(flags, "--attention-backend")
    if attn_backend not in ALLOWED_ATTENTION_BACKENDS:
        raise ValueError(
            f"Unexpected --attention-backend {attn_backend!r}; expected one of {sorted(ALLOWED_ATTENTION_BACKENDS)}"
        )

    kv_dtype = _require_single_flag(flags, "--kv-cache-dtype")
    if kv_dtype not in ALLOWED_KV_CACHE_DTYPES:
        raise ValueError(f"Unexpected --kv-cache-dtype {kv_dtype!r}")
    if attn_backend == "FLASHINFER_MLA_SPARSE_DSV41" and kv_dtype in ("fp8_ds_mla", "nvfp4_ds_mla"):
        raise ValueError(f"FLASHINFER_MLA_SPARSE_DSV41 rejects {kv_dtype!r} on SM10x; use 'fp8'")
    if kv_dtype == "nvfp4_ds_mla" and attn_backend != "FLASHMLA_MEGA_ATTN_DSV41":
        raise ValueError("kv_cache_dtype='nvfp4_ds_mla' requires FLASHMLA_MEGA_ATTN_DSV41")

    gpu_util = float(_require_single_flag(flags, "--gpu-memory-utilization"))
    if gpu_util <= 0.0 or gpu_util > 0.92:
        raise ValueError(
            f"--gpu-memory-utilization must be in (0, 0.92] with DSpark (vLLM #65907 OOMs at 0.97), got {gpu_util}"
        )

    required_booleans = {
        "--disable-custom-all-reduce",
        "--enable-auto-tool-choice",
        "--enable-force-include-usage",
        "--enable-prompt-tokens-details",
        "--enable-prefix-caching",
    }
    missing_bools = required_booleans - booleans
    if missing_bools:
        raise ValueError(f"Missing required boolean CLI flags: {sorted(missing_bools)}")

    # FlashInfer autotune guard: prevents accidental 75-90m cold autotune inside Prod CVMs.
    if "--no-enable-flashinfer-autotune" not in booleans:
        has_prebaked = (
            env_map.get("VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE") == "1"
            and "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR" in env_map
        )
        if not has_prebaked and not allow_autotune_capture:
            raise ValueError(
                "Omitting --no-enable-flashinfer-autotune requires BOTH "
                "VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE=1 and "
                "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=/opt/maple/autotune/... "
                "(or --allow-autotune-capture for ephemeral --debug capture)"
            )

    # --engram-config: MUST explicitly disable CPU offload (crashes under CC without UVA).
    engram_cfg = json.loads(_require_single_flag(flags, "--engram-config"))
    if engram_cfg.get("cpu_offload") is not False:
        raise ValueError(
            f"--engram-config must set cpu_offload: false under CC (UVA disabled), got {engram_cfg!r}"
        )
    if dp_size > 1 and engram_cfg.get("embedding_across_dp") is not True:
        raise ValueError(
            "DEP configs (dp_size > 1) with cpu_offload: false require engram-config embedding_across_dp: true for HBM fit"
        )

    # --reasoning-effort-map: prevents HTTP 400 on minimal/medium (#62220) while preserving 1214 native tiers.
    effort_map = json.loads(_require_single_flag(flags, "--reasoning-effort-map"))
    if effort_map != {"minimal": "low", "medium": "high"}:
        raise ValueError(
            f"Expected --reasoning-effort-map {{'minimal':'low','medium':'high'}}, got {effort_map!r}"
        )

    # --override-generation-config: 1214 requires temp=1.0, top_p=1.0.
    gen_cfg = json.loads(_require_single_flag(flags, "--override-generation-config"))
    if gen_cfg != {"temperature": 1.0, "top_p": 1.0}:
        raise ValueError(
            f"Expected --override-generation-config {{'temperature':1.0,'top_p':1.0}}, got {gen_cfg!r}"
        )

    # --additional-config: block CC-incompatible latency_specialized decode and mutual-exclusion conflict.
    additional_cfg: dict[str, Any] = {}
    if "--additional-config" in flags:
        additional_cfg = json.loads(_require_single_flag(flags, "--additional-config"))
        if additional_cfg.get("decode_backend") == "latency_specialized":
            raise ValueError(
                "decode_backend='latency_specialized' is incompatible with B300 CC "
                "(requires NVSwitch multicast / custom all-reduce); use patch 0022 instead"
            )
        if additional_cfg.get("dspark_fused_markov") is True and "--enable-batch-sharded-sampling" in booleans:
            raise ValueError(
                "dspark_fused_markov and --enable-batch-sharded-sampling are mutually exclusive"
            )

    # --compilation-config: must keep fuse_allreduce_rms: false and mode: 0.
    comp_cfg = json.loads(_require_single_flag(flags, "--compilation-config"))
    if comp_cfg.get("pass_config", {}).get("fuse_allreduce_rms") is not False:
        raise ValueError("--compilation-config pass_config.fuse_allreduce_rms MUST be false under CC")
    if comp_cfg.get("mode") != 0:
        raise ValueError(f"Expected --compilation-config mode: 0, got {comp_cfg.get('mode')!r}")

    # --speculative-config: if present, enforce DSpark block rejection + adaptive_verification: false.
    if "--speculative-config" in flags:
        spec_cfg = json.loads(_require_single_flag(flags, "--speculative-config"))
        if spec_cfg.get("method") != "dspark":
            raise ValueError(f"Expected DSpark speculative method, got {spec_cfg.get('method')!r}")
        if spec_cfg.get("enable_adaptive_verification") is not False:
            raise ValueError(
                "enable_adaptive_verification must be explicitly false (vLLM #54011 TP rank-desync)"
            )
        if spec_cfg.get("rejection_sample_method") not in ("block", "standard"):
            raise ValueError(f"Unexpected rejection_sample_method: {spec_cfg.get('rejection_sample_method')!r}")
        if "num_speculative_tokens_per_batch_size" in spec_cfg:
            if dp_size > 1:
                raise ValueError(
                    "num_speculative_tokens_per_batch_size is unsupported with dp_size > 1 (vllm.py:1236 MoE DP deadlock)"
                )
            max_seqs = int(_require_single_flag(flags, "--max-num-seqs"))
            tiers = spec_cfg["num_speculative_tokens_per_batch_size"]
            max_k = int(spec_cfg["num_speculative_tokens"])
            if not isinstance(tiers, list) or not tiers:
                raise ValueError("num_speculative_tokens_per_batch_size must be non-empty list")
            prev_hi = 0
            for lo, hi, k in tiers:
                if lo != prev_hi + 1 or hi < lo or k < 0 or k > max_k:
                    raise ValueError(f"Invalid DSpark dynamic tier [{lo}, {hi}, {k}]")
                prev_hi = hi
            if prev_hi < max_seqs:
                raise ValueError(
                    f"DSpark dynamic tiers only cover up to {prev_hi} < max-num-seqs ({max_seqs})"
                )

    # Variant-specific strict assertions (arm-a0 / arm-b1).
    if variant in VARIANT_SPECS:
        spec = VARIANT_SPECS[variant]
        for flag, spec_key in (
            ("--max-model-len", "max_model_len"),
            ("--max-num-seqs", "max_num_seqs"),
            ("--max-num-batched-tokens", "max_num_batched_tokens"),
            ("--gpu-memory-utilization", "gpu_memory_utilization"),
            ("--prefill-schedule-interval", "prefill_schedule_interval"),
            ("--attention-backend", "attention_backend"),
            ("--kv-cache-dtype", "kv_cache_dtype"),
        ):
            actual = _require_single_flag(flags, flag)
            if actual != spec[spec_key]:
                raise ValueError(
                    f"Variant {variant}: expected {flag} {spec[spec_key]!r}, got {actual!r}"
                )
        if spec["attention_config"] is None:
            if "--attention-config" in flags:
                raise ValueError(f"Variant {variant} should not set --attention-config")
        else:
            actual_attn = json.loads(_require_single_flag(flags, "--attention-config"))
            if actual_attn != spec["attention_config"]:
                raise ValueError(
                    f"Variant {variant}: expected --attention-config {spec['attention_config']!r}, got {actual_attn!r}"
                )
        if ("--no-swa-bounded-replay" in booleans) != spec["no_swa_bounded_replay"]:
            raise ValueError(f"Variant {variant}: --no-swa-bounded-replay mismatch")
        if ("--async-scheduling" in booleans) != spec["async_scheduling"]:
            raise ValueError(f"Variant {variant}: --async-scheduling mismatch")
        if ("--enable-batch-sharded-sampling" in booleans) != spec["batch_sharded_sampling"]:
            raise ValueError(f"Variant {variant}: --enable-batch-sharded-sampling mismatch")
        if comp_cfg.get("prefill_cudagraph_capture_token_sizes") != spec["prefill_capture_sizes"]:
            raise ValueError(
                f"Variant {variant}: expected prefill_cudagraph_capture_token_sizes {spec['prefill_capture_sizes']!r}"
            )
        if comp_cfg.get("cudagraph_decode_attn_metadata") is not True:
            raise ValueError(f"Variant {variant}: expected cudagraph_decode_attn_metadata: true (patch 0022)")
        actual_spec = json.loads(_require_single_flag(flags, "--speculative-config"))
        if actual_spec != spec["dspark"]:
            raise ValueError(
                f"Variant {variant}: expected --speculative-config {spec['dspark']!r}, got {actual_spec!r}"
            )
        if "served_model_name" in spec and served_model_name != spec["served_model_name"]:
            raise ValueError(
                f"Variant {variant}: expected served model name {spec['served_model_name']!r}, got {served_model_name!r}"
            )
        if "tp_size" in spec and tp_size != spec["tp_size"]:
            raise ValueError(f"Variant {variant}: expected tp_size {spec['tp_size']}, got {tp_size}")
        if "dp_size" in spec and dp_size != spec["dp_size"]:
            raise ValueError(f"Variant {variant}: expected dp_size {spec['dp_size']}, got {dp_size}")
        if "expert_parallel" in spec and ("--enable-expert-parallel" in booleans) != spec["expert_parallel"]:
            raise ValueError(f"Variant {variant}: --enable-expert-parallel mismatch")
        if "long_prefill_token_threshold" in spec:
            actual_lpt = _require_single_flag(flags, "--long-prefill-token-threshold")
            if actual_lpt != spec["long_prefill_token_threshold"]:
                raise ValueError(
                    f"Variant {variant}: expected --long-prefill-token-threshold {spec['long_prefill_token_threshold']!r}, got {actual_lpt!r}"
                )
        if "kernel_config" in spec:
            actual_kernel = json.loads(_require_single_flag(flags, "--kernel-config"))
            if actual_kernel != spec["kernel_config"]:
                raise ValueError(
                    f"Variant {variant}: expected --kernel-config {spec['kernel_config']!r}, got {actual_kernel!r}"
                )
        if "additional_config" in spec and additional_cfg != spec["additional_config"]:
            raise ValueError(
                f"Variant {variant}: expected --additional-config {spec['additional_config']!r}, got {additional_cfg!r}"
            )
        if "randomize_dp_dummy_inputs" in spec and env_map.get("VLLM_RANDOMIZE_DP_DUMMY_INPUTS") != spec["randomize_dp_dummy_inputs"]:
            raise ValueError(
                f"Variant {variant}: expected VLLM_RANDOMIZE_DP_DUMMY_INPUTS={spec['randomize_dp_dummy_inputs']!r}"
            )

    # Shim block.
    shim = doc["shim"]
    if not isinstance(shim, dict):
        raise ValueError("shim must be an object")
    expected_shim = {
        "upstream-port": 8001,
        "authenticated": False,
        "drain_connections": True,
        "paths": EXPECTED_PUBLIC_PATHS,
    }
    if shim != expected_shim:
        raise ValueError(f"Unexpected shim configuration: expected {expected_shim!r}, got {shim!r}")

    return doc


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate DeepSeek-V4.1-Flash-1214 Tinfoil 0.15.9+gpu JSON config."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "tinfoil-config.json",
        help="Path to the JSON config file to validate.",
    )
    parser.add_argument(
        "--variant",
        choices=VALID_VARIANTS,
        default=None,
        help="Variant to assert (auto-detected from filename if omitted).",
    )
    parser.add_argument(
        "--allow-placeholders",
        action="store_true",
        help="Permit Modelwrap and zero-digest image placeholders (dev/pre-release CI only).",
    )
    parser.add_argument(
        "--require-pinned-image",
        action="store_true",
        help="Require a real immutable GHCR image digest and real Modelwrap MPK.",
    )
    parser.add_argument(
        "--require-provenance",
        action="store_true",
        help="Require pinned containers[0].provenance.github build attestation metadata.",
    )
    parser.add_argument(
        "--allow-autotune-capture",
        action="store_true",
        help="Permit omitting --no-enable-flashinfer-autotune without pre-baked cache (ephemeral --debug capture only).",
    )
    parser.add_argument(
        "--emit-canonical",
        type=Path,
        default=None,
        help="Write RFC 8785 canonical JSON (for HOST_DATA / Trust::EmbeddedConfig) to this path.",
    )
    parser.add_argument(
        "--print-canonical-digest",
        action="store_true",
        help="Print the RFC 8785 canonical JSON SHA-256 digest.",
    )
    args = parser.parse_args(argv)

    variant = args.variant or detect_variant(args.config)
    text = args.config.read_text(encoding="utf-8")
    try:
        doc = check(
            text,
            require_pinned_image=args.require_pinned_image,
            require_provenance=args.require_provenance,
            allow_placeholders=args.allow_placeholders,
            allow_autotune_capture=args.allow_autotune_capture,
            variant=variant,
        )
    except ValueError as err:
        raise SystemExit(f"{args.config}: {err}") from err

    digest = canonical_digest(doc)
    if args.emit_canonical is not None:
        args.emit_canonical.write_bytes(canonicalize(doc))
    if args.print_canonical_digest:
        print(digest)
    else:
        print(f"OK {args.config} (variant={variant}, canonical={digest})")


if __name__ == "__main__":
    main()
