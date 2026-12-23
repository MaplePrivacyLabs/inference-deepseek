"""Validate Maple's Gen-2 DEP4 DeepSeek-V4.1-Flash-1214 Tinfoil JSON config.

Stdlib-only validator enforcing all confidential-compute, Gen-2 sidecar/single-use,
Track 2 DoS hardening, airgap, canonical-JSON (RFC 8785), and vLLM DEP4 invariants.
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
IMAGE = "ghcr.io/mapleprivacylabs/inference-deepseek"
GO_BUILDER_IMAGE = (
    "golang:1.27.5-alpine"
    "@sha256:373193bcdbf03ded14f4fce730caddd5fd877bebf719d7829c50a75589e45c8d"
)
UPSTREAM_VLLM_IMAGE = (
    "vllm/vllm-openai:v0.35.0"
    "@sha256:6c27307dbe2b3a583956105529245b6a5d06c69c8892f538a049468321ca06d2"
)
UPSTREAM_VLLM_COMMIT = "4cc0dd4cb95e7cbe783e2532778520cfda95b914"

CVM_VERSION_0159_GPU = (
    "0.15.9+gpu@sha256:f027ce7ed11fab97a5ca7bb58ed1398f8b02f519f02af03d92dd2f0e45c0943c"
)
ALLOWED_CVM_VERSIONS = {CVM_VERSION_0159_GPU}

TARGET_REPO = (
    "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    "@8108c1f477ea07125394e8be834696f6f9b13cfe"
)
# Both 1214 commits have byte-identical weights, config.json, tokenizer, and encoding.py
# (1589ebaa only updated a README.md footnote vs 8108c1f4).
ALLOWED_TARGET_REPOS = {
    TARGET_REPO,
    "deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522",
}
SERVED_MODEL_NAME = "deepseek-v4-1-flash-1214"

PLACEHOLDER_PREFIX = "REPLACE_AFTER_MODELWRAP_"
TARGET_MPK_PLACEHOLDER = (
    "REPLACE_AFTER_MODELWRAP_DEEPSEEK_V41_FLASH_1214_HASH_BYTES_UUID"
)
TARGET_HASH_PLACEHOLDER = (
    "REPLACE_AFTER_MODELWRAP_DEEPSEEK_V41_FLASH_1214_HASH"
)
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
REPO_ID_RE = re.compile(r"^[1-9][0-9]*$")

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

FORBIDDEN_CONTAINER_KEYS = {
    "cvm_admin",
    "privileged",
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
    "cap_add",
    "secrets",
    "env",
    "command",
    "tmpfs",
    "healthcheck",
}

EXPECTED_CAP_ADD = ["SETUID", "SETGID", "KILL"]

REQUIRED_ENV = {
    "HOME": "/home/model",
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
    # Track 2 hardenings (patch 0015 grammar budgets + n-sequence cap)
    "VLLM_STRUCTURED_OUTPUT_STEP_SECONDS": "0.5",
    "VLLM_STRUCTURED_OUTPUT_MEAN_SECONDS": "0.05",
    "VLLM_MAX_N_SEQUENCES": "8",
    # Gen-2 sidecar & single-use worker confinement
    "SIDECAR_AUTH_MODE": "dual-key",
    "SIDECAR_REQUEST_POLICY": "strict",
    "SIDECAR_REQUEST_ROUTES": "chat-completions",
    "SIDECAR_WORKER_IDS": "unique",
    "SINGLE_USE_SECCOMP_REFUSE_UNLISTED": "1",
    "SIDECAR_START_LIMIT_MINUTES": "60",
    "SIDECAR_END_PAUSE_SECONDS": "60",
    # Writable caches under non-root engine home tmpfs (uid=65534,gid=65534)
    "VLLM_CACHE_ROOT": "/home/model/.cache/vllm",
    "TRITON_CACHE_DIR": "/home/model/.cache/triton",
    "TORCHINDUCTOR_CACHE_DIR": "/home/model/.cache/inductor",
    "TORCH_EXTENSIONS_DIR": "/home/model/.cache/torch-extensions",
    "FLASHINFER_WORKSPACE_BASE": "/home/model/.cache/flashinfer",
    "NUMBA_CACHE_DIR": "/home/model/.cache/numba",
    "DG_JIT_CACHE_DIR": "/home/model/.cache/deep_gemm",
}

DEP4_REQUIRED_ENV = {
    "VLLM_RANDOMIZE_DP_DUMMY_INPUTS": "1",
}

FAST_TP4_REQUIRED_ENV = {
    "VLLM_DSV41_UNICAST_P2P_MHC": "1",
    "VLLM_DSV41_BT_MIN_ROWS": "12",
    "VLLM_DSV41_BT_MIN_FINALIZE_ROWS": "12",
}

OPTIONAL_ALLOWED_ENV_KEYS = {
    "VLLM_RPC_TIMEOUT",
    "SIDECAR_IDLE_WORKERS",
    "SIDECAR_MAX_WORKERS",
    "SIDECAR_FORKERS",
    "SIDECAR_WORKERS_MEMORY_MB",
}

# Unused /v1/responses is removed alongside /tokenize and /v1/messages.
EXPECTED_PUBLIC_PATHS = [
    "/v1/chat/completions",
    "/v1/models",
    "/health",
    "/metrics",
]

FORBIDDEN_CLI_FLAGS = {
    "--trust-remote-code",
    "--language-model-only",
    "--enable-ep-weight-filter",
    "--kv-offloading-size",
    "--kv-transfer-config",
    "--no-swa-bounded-replay",
    "--enable-batch-sharded-sampling",
    "--middleware",
    "--model",
}


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        out[key] = val
    return out


def _check_tinfoil_json_types(value: Any, path: str = "$") -> None:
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
    _check_tinfoil_json_types(doc)
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def canonical_digest(doc: dict[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(canonicalize(doc)).hexdigest()


def _parse_command(command: list[str]) -> tuple[str, dict[str, list[str]], set[str]]:
    """Parse Gen-2 positional model path + `--flag [value]` entries."""
    if not command or not isinstance(command[0], str) or command[0].startswith("-"):
        raise ValueError(
            f"Gen-2 command must begin with positional model path under /tinfoil/, got {command[:1]!r}"
        )
    model_path = command[0]
    values: dict[str, list[str]] = {}
    booleans: set[str] = set()
    index = 1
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
    return model_path, values, booleans


def _require_single_flag(values: dict[str, list[str]], flag: str) -> str:
    found = values.get(flag)
    if not found or len(found) != 1:
        raise ValueError(f"Expected exactly one {flag} argument, found {found!r}")
    return found[0]


def _check_mpk(mpk: object, *, allow_placeholders: bool, label: str) -> str:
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
    if not isinstance(gh["repository_id"], str) or not REPO_ID_RE.fullmatch(gh["repository_id"]):
        raise ValueError(f"Invalid provenance.github.repository_id: {gh['repository_id']!r}")
    if not isinstance(gh["workflow"], str) or not WORKFLOW_RE.fullmatch(gh["workflow"]):
        raise ValueError(f"Invalid provenance.github.workflow: {gh['workflow']!r}")
    if not isinstance(gh["ref"], str) or not TAG_REF_RE.fullmatch(gh["ref"]):
        raise ValueError(f"provenance.github.ref must be a release tag ref, got {gh['ref']!r}")
    if not isinstance(gh["commit"], str) or not COMMIT_RE.fullmatch(gh["commit"]):
        raise ValueError(f"provenance.github.commit must be 40 lowercase hex chars, got {gh['commit']!r}")


def check(
    config_text: str,
    *,
    require_pinned_image: bool = False,
    require_provenance: bool = False,
    allow_placeholders: bool = False,
) -> dict[str, Any]:
    effective_allow_placeholders = (
        allow_placeholders and not require_pinned_image and not require_provenance
    )
    if not effective_allow_placeholders and PLACEHOLDER_PREFIX in config_text:
        raise ValueError(
            "Configuration contains Modelwrap placeholders; pass --allow-placeholders for pre-Modelwrap checks"
        )

    doc = load_json_config(config_text)

    extra_top = set(doc.keys()) - ALLOWED_TOP_LEVEL_KEYS
    missing_top = ALLOWED_TOP_LEVEL_KEYS - set(doc.keys())
    if extra_top or missing_top:
        raise ValueError(f"Top-level keys mismatch: extra={sorted(extra_top)}, missing={sorted(missing_top)}")

    if doc["cvm-version"] not in ALLOWED_CVM_VERSIONS:
        raise ValueError(f"Unexpected cvm-version: {doc['cvm-version']!r}")
    if doc["gpus"] != 4 or doc["cpus"] != 56 or doc["memory"] != 786432:
        raise ValueError(
            f"Expected 4x B300 DEP4 shape (cpus=56, memory=786432, gpus=4), got "
            f"(cpus={doc['cpus']!r}, memory={doc['memory']!r}, gpus={doc['gpus']!r})"
        )

    security = doc["security"]
    if security != {"allow-unencrypted-nvlink": False, "include-config-in-attestation": True}:
        raise ValueError(f"Invalid security block: {security!r}")

    models = doc["models"]
    if not isinstance(models, list) or len(models) != 1 or not isinstance(models[0], dict):
        raise ValueError("Expected exactly one model object")
    model = models[0]
    if model.get("name") != SERVED_MODEL_NAME or model.get("repo") not in ALLOWED_TARGET_REPOS:
        raise ValueError(f"Unexpected target model: {model!r}")
    if model.get("schema") != 2 or model.get("exec") is True:
        raise ValueError(f"Model pack must be schema 2 and noexec: {model!r}")
    target_hash = _check_mpk(
        model.get("mpk"), allow_placeholders=effective_allow_placeholders, label=SERVED_MODEL_NAME
    )

    containers = doc["containers"]
    if not isinstance(containers, list) or len(containers) != 1 or not isinstance(containers[0], dict):
        raise ValueError("Expected exactly one container object")
    container = containers[0]

    forbidden_present = set(container.keys()) & FORBIDDEN_CONTAINER_KEYS
    unknown_container = set(container.keys()) - ALLOWED_CONTAINER_KEYS
    if forbidden_present or unknown_container:
        raise ValueError(
            f"Invalid container keys: forbidden={sorted(forbidden_present)}, unknown={sorted(unknown_container)}"
        )
    if container.get("name") != SERVED_MODEL_NAME:
        raise ValueError(f"Expected container name {SERVED_MODEL_NAME!r}, got {container.get('name')!r}")

    image = container.get("image")
    img_match = IMAGE_RE.fullmatch(image) if isinstance(image, str) else None
    if img_match is None:
        raise ValueError(f"containers[0].image must be pinned as {IMAGE}@sha256:<64-hex>, got {image!r}")
    if img_match.group("digest") == PLACEHOLDER_IMAGE_DIGEST and not effective_allow_placeholders:
        raise ValueError("containers[0].image uses zero placeholder digest")

    _check_provenance(container.get("provenance"), required=require_provenance)

    if container.get("runtime") != "nvidia":
        raise ValueError(f"Expected runtime 'nvidia', got {container.get('runtime')!r}")
    if container.get("read_only") is not True:
        raise ValueError("Container must set read_only: true")
    if container.get("gpus") != "all":
        raise ValueError("Container must set gpus: 'all'")
    if container.get("restart") != "always":
        raise ValueError("Container must set restart: 'always'")
    if container.get("cap_add") != EXPECTED_CAP_ADD:
        raise ValueError(f"Expected cap_add {EXPECTED_CAP_ADD!r}, got {container.get('cap_add')!r}")
    if container.get("secrets") != ["VLLM_API_KEY", "METRICS_API_KEY"]:
        raise ValueError(f"Unexpected secrets: {container.get('secrets')!r}")

    tmpfs = container.get("tmpfs")
    if tmpfs != {
        "/home/model": "size=40g,mode=0700,exec,uid=65534,gid=65534",
        "/tmp": "size=16g,mode=1777,exec",
    }:
        raise ValueError(f"Unexpected tmpfs configuration: {tmpfs!r}")

    if container.get("healthcheck") != {
        "test": ["CMD", "curl", "-sf", "http://localhost:8001/health"],
        "interval": "30s",
        "timeout": "5s",
        "start_period": "120m",
    }:
        raise ValueError(f"Unexpected healthcheck configuration: {container.get('healthcheck')!r}")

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
            raise ValueError(f"Env value for {key!r} must be a string")
        env_map[key] = val

    command = container.get("command")
    if not isinstance(command, list) or not command:
        raise ValueError("Container command must be a non-empty list")
    model_path, flags, booleans = _parse_command(command)

    for forbidden in FORBIDDEN_CLI_FLAGS:
        if forbidden in flags or forbidden in booleans:
            raise ValueError(f"Forbidden CLI flag present: {forbidden}")

    expected_model_path = f"/tinfoil/mpk/mpk-{target_hash}"
    if model_path != expected_model_path:
        raise ValueError(f"Positional model path must be {expected_model_path!r}, got {model_path!r}")

    tp_size = _require_single_flag(flags, "--tensor-parallel-size")
    if tp_size == "1":
        mode_required_env = DEP4_REQUIRED_ENV
    elif tp_size == "4":
        mode_required_env = FAST_TP4_REQUIRED_ENV
    else:
        raise ValueError(f"Expected --tensor-parallel-size '1' (DEP4) or '4' (Fast TP4), got {tp_size!r}")

    required_env = {**REQUIRED_ENV, **mode_required_env}
    missing_or_wrong = {
        k: (required_env[k], env_map.get(k))
        for k in required_env
        if env_map.get(k) != required_env[k]
    }
    extra_env = set(env_map.keys()) - set(required_env.keys()) - OPTIONAL_ALLOWED_ENV_KEYS
    if missing_or_wrong or extra_env:
        raise ValueError(
            f"Env invariant violation: wrong/missing={missing_or_wrong!r}, unexpected={sorted(extra_env)!r}"
        )

    common_flags = {
        "--served-model-name": SERVED_MODEL_NAME,
        "--tokenizer-mode": "deepseek_v41",
        "--safetensors-load-strategy": "prefetch",
        "--mm-encoder-tp-mode": "data",
        "--tool-call-parser": "deepseek_v41",
        "--reasoning-parser": "deepseek_v41",
        "--scheduling-policy": "priority",
        "--allowed-media-domains": "disabled.invalid",
        "--max-model-len": "1048576",
        "--max-num-batched-tokens": "8192",
        "--prefill-schedule-interval": "4",
        "--gpu-memory-utilization": "0.92",
        "--long-prefill-token-threshold": "4096",
        "--port": "8001",
    }
    for flag, want in common_flags.items():
        actual = _require_single_flag(flags, flag)
        if actual != want:
            raise ValueError(f"Expected {flag} {want!r}, got {actual!r}")

    common_booleans = {
        "--enable-auto-tool-choice",
        "--enable-force-include-usage",
        "--enable-prompt-tokens-details",
        "--enable-prefix-caching",
        "--disable-custom-all-reduce",
        "--no-enable-flashinfer-autotune",
        "--async-scheduling",
    }
    if common_booleans - booleans:
        raise ValueError(f"Missing required boolean flags: {sorted(common_booleans - booleans)}")

    if json.loads(_require_single_flag(flags, "--reasoning-effort-map")) != {
        "minimal": "low",
        "medium": "high",
    }:
        raise ValueError("Invalid --reasoning-effort-map")
    if json.loads(_require_single_flag(flags, "--override-generation-config")) != {
        "temperature": 1.0,
        "top_p": 1.0,
        "max_new_tokens": 131072,
    }:
        raise ValueError(
            "--override-generation-config must set temperature=1.0, top_p=1.0, max_new_tokens=131072"
        )
    if json.loads(_require_single_flag(flags, "--attention-config")) != {
        "indexer_kv_dtype": "mxfp4",
        "indexer_sparse_logits": True,
    }:
        raise ValueError("Invalid --attention-config")
    comp_cfg = json.loads(_require_single_flag(flags, "--compilation-config"))
    if comp_cfg.get("mode") != 0 or comp_cfg.get("pass_config", {}).get("fuse_allreduce_rms") is not False:
        raise ValueError("Invalid --compilation-config under CC")
    spec_cfg = json.loads(_require_single_flag(flags, "--speculative-config"))
    if spec_cfg != {
        "method": "dspark",
        "num_speculative_tokens": 5,
        "draft_sample_method": "probabilistic",
        "rejection_sample_method": "block",
        "enable_adaptive_verification": False,
    }:
        raise ValueError(f"Invalid --speculative-config: {spec_cfg!r}")

    if tp_size == "1":
        dep4_flags = {
            "--data-parallel-size": "4",
            "--all2all-backend": "allgather_reducescatter",
            "--attention-backend": "FLASHMLA_MEGA_ATTN_DSV41",
            "--kv-cache-dtype": "nvfp4_ds_mla",
            "--max-num-seqs": "128",
        }
        for flag, want in dep4_flags.items():
            actual = _require_single_flag(flags, flag)
            if actual != want:
                raise ValueError(f"Expected {flag} {want!r}, got {actual!r}")
        if "--enable-expert-parallel" not in booleans:
            raise ValueError("DEP4 config must enable --enable-expert-parallel")
        if json.loads(_require_single_flag(flags, "--engram-config")) != {
            "cpu_offload": False,
            "embedding_across_dp": True,
        }:
            raise ValueError("Invalid --engram-config for DEP4 CC")
        if json.loads(_require_single_flag(flags, "--kernel-config")) != {
            "moe_backend": "deep_gemm_mega_moe",
            "sparse_indexer_topk_backend": "deep_select",
        }:
            raise ValueError("Invalid --kernel-config for DEP4")
        if json.loads(_require_single_flag(flags, "--additional-config")) != {
            "dspark_fused_markov": True,
        }:
            raise ValueError("Invalid --additional-config for DEP4")
    else:
        if "--data-parallel-size" in flags or "--enable-expert-parallel" in booleans:
            raise ValueError("Fast TP4 config must not enable data-parallel or expert-parallel")
        fast_flags = {
            "--attention-backend": "FLASHINFER_MLA_SPARSE_DSV41",
            "--kv-cache-dtype": "fp8",
            "--async-scheduling-depth": "4",
        }
        for flag, want in fast_flags.items():
            actual = _require_single_flag(flags, flag)
            if actual != want:
                raise ValueError(f"Expected {flag} {want!r}, got {actual!r}")
        max_num_seqs = _require_single_flag(flags, "--max-num-seqs")
        if max_num_seqs not in {"4", "6", "8", "16", "32"}:
            raise ValueError(f"Unexpected Fast TP4 --max-num-seqs: {max_num_seqs!r}")
        if json.loads(_require_single_flag(flags, "--engram-config")) != {"cpu_offload": False}:
            raise ValueError("Invalid --engram-config for Fast TP4 CC")
        if json.loads(_require_single_flag(flags, "--kernel-config")) != {
            "sparse_indexer_topk_backend": "auto",
        }:
            raise ValueError("Invalid --kernel-config for Fast TP4")
        if json.loads(_require_single_flag(flags, "--additional-config")) != {
            "decode_backend": "latency_specialized",
            "dspark_fused_markov": True,
        }:
            raise ValueError("Invalid --additional-config for Fast TP4")
        if comp_cfg.get("cudagraph_mode") != "FULL_AND_PIECEWISE":
            raise ValueError("Fast TP4 --compilation-config must use FULL_AND_PIECEWISE")

    shim = doc["shim"]
    if shim != {
        "upstream-port": 8001,
        "authenticated": False,
        "drain_connections": True,
        "paths": EXPECTED_PUBLIC_PATHS,
    }:
        raise ValueError(f"Unexpected shim configuration: {shim!r}")

    return doc


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate Gen-2 DEP4 Tinfoil JSON config.")
    parser.add_argument("config_pos", nargs="?", type=Path, default=None)
    parser.add_argument("--config", dest="config_opt", type=Path, default=None)
    parser.add_argument("--allow-placeholders", action="store_true")
    parser.add_argument("--require-pinned-image", action="store_true")
    parser.add_argument("--require-provenance", action="store_true")
    parser.add_argument("--print-canonical-digest", action="store_true")
    args = parser.parse_args(argv)
    cfg_path = args.config_opt or args.config_pos or (ROOT / "tinfoil-config.json")
    doc = check(
        cfg_path.read_text(encoding="utf-8"),
        allow_placeholders=args.allow_placeholders,
        require_pinned_image=args.require_pinned_image,
        require_provenance=args.require_provenance,
    )
    digest = canonical_digest(doc)
    if args.print_canonical_digest:
        print(digest)
    else:
        print(f"OK {cfg_path} -> {digest}")


if __name__ == "__main__":
    main()
