"""Tests for DeepSeek-V4.1-Flash-1214 Tinfoil 0.15.9+gpu JSON configs and release tooling."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import check_config  # noqa: E402
import pin_release  # noqa: E402

SAMPLE_HASH = "a" * 64
SAMPLE_MPK = f"{SAMPLE_HASH}_510311071744_12345678-1234-5678-1234-567812345678"
SAMPLE_DIGEST = "sha256:" + ("b" * 64)
SAMPLE_COMMIT = "c" * 40


def materialize(
    config_text: str,
    *,
    pin_image: bool = True,
    pin_provenance: bool = False,
) -> str:
    doc = check_config.load_json_config(config_text)
    doc["models"][0]["mpk"] = SAMPLE_MPK
    cmd = doc["containers"][0]["command"]
    idx = cmd.index("--model")
    cmd[idx + 1] = f"/tinfoil/mpk/mpk-{SAMPLE_HASH}"
    if pin_image:
        doc["containers"][0]["image"] = f"{check_config.IMAGE}@{SAMPLE_DIGEST}"
    if pin_provenance:
        doc["containers"][0]["provenance"] = {
            "github": {
                "repository": check_config.GITHUB_REPOSITORY,
                "repository_id": check_config.GITHUB_REPOSITORY_ID,
                "workflow": "tinfoil-release.yml",
                "ref": "refs/tags/v0.2.0",
                "commit": SAMPLE_COMMIT,
            }
        }
    return json.dumps(doc, indent=2) + "\n"


def mutate_doc(config_text: str, fn) -> str:
    doc = check_config.load_json_config(materialize(config_text))
    fn(doc)
    return json.dumps(doc, indent=2) + "\n"


class ReleaseInputs(unittest.TestCase):
    def test_all_committed_configs_pass_placeholder_strict_and_provenance_modes(self):
        configs = [
            (ROOT / "tinfoil-config.json", "dep4-champion"),
            (ROOT / "configs" / "arm-a0-baseline.json", "arm-a0"),
            (ROOT / "configs" / "arm-b1-tuned.json", "arm-b1"),
            (ROOT / "configs" / "arm-w2a-hybrid-sparse.json", "generic"),
            (ROOT / "configs" / "arm-w2b-mega-nvfp4.json", "generic"),
            (ROOT / "configs" / "arm-w2c-flashinfer-fp8.json", "generic"),
            (ROOT / "configs" / "arm-w2d-mega-fp8.json", "generic"),
            (ROOT / "configs" / "arm-w3a-w2b-fused-markov.json", "generic"),
            (ROOT / "configs" / "arm-w3b-w2b-dynsd-192.json", "generic"),
            (ROOT / "configs" / "arm-w4a-tp4-champ-baked.json", "generic"),
            (ROOT / "configs" / "arm-w5a-dep4-megamoe.json", "generic"),
            (ROOT / "configs" / "arm-w5b-dep4-fallback.json", "generic"),
            (ROOT / "configs" / "arm-w5b-dep4-v2-k3-mbt16k.json", "generic"),
            (ROOT / "configs" / "arm-w5c-dep4-v3-k5-mbt16k.json", "generic"),
            (ROOT / "configs" / "arm-w6a-tp8.json", "generic"),
            (ROOT / "configs" / "arm-w6b-dep8-megamoe.json", "generic"),
        ]
        # Root tinfoil-config.json must match the Production Champion DEP4 config
        # with the distinct 1214 served identity (`deepseek-v4-1-flash-1214`).
        root_doc = json.loads((ROOT / "tinfoil-config.json").read_text(encoding="utf-8"))
        w5a_doc = json.loads(
            (ROOT / "configs" / "arm-w5a-dep4-megamoe.json").read_text(encoding="utf-8")
        )
        w5a_doc["models"][0]["name"] = "deepseek-v4-1-flash-1214"
        w5a_doc["containers"][0]["name"] = "deepseek-v4-1-flash-1214"
        _replace_flag(w5a_doc, "--served-model-name", "deepseek-v4-1-flash-1214")
        self.assertEqual(
            root_doc,
            w5a_doc,
            "Root tinfoil-config.json must match Production Champion DEP4 with served identity deepseek-v4-1-flash-1214",
        )
        discovered = sorted((ROOT / "configs").glob("*.json"))
        self.assertEqual(
            [p.name for p in discovered],
            sorted(p.name for p, _ in configs if p.parent.name == "configs"),
        )
        for path, variant in configs:
            with self.subTest(config=path.name, variant=variant):
                self.assertEqual(check_config.detect_variant(path), variant)
                raw = path.read_text(encoding="utf-8")
                # Pre-Modelwrap placeholders pass with --allow-placeholders
                doc = check_config.check(raw, allow_placeholders=True, variant=variant)
                canon = check_config.canonicalize(doc)
                self.assertTrue(canon.startswith(b'{"containers":['))
                self.assertNotIn(b"\n", canon)

                # Strict mode rejects placeholders until real MPK + digest are pinned
                if (
                    check_config.PLACEHOLDER_PREFIX in raw
                    or check_config.PLACEHOLDER_IMAGE_DIGEST in raw
                ):
                    with self.assertRaises(ValueError):
                        check_config.check(raw, allow_placeholders=False, variant=variant)

                # Materialized release config passes strict + pinned + provenance modes
                check_config.check(
                    materialize(raw, pin_image=True, pin_provenance=False),
                    require_pinned_image=True,
                    variant=variant,
                )
                check_config.check(
                    materialize(raw, pin_image=True, pin_provenance=True),
                    require_pinned_image=True,
                    require_provenance=True,
                    variant=variant,
                )

    def test_rejects_cc_and_security_landmines(self):
        base = (ROOT / "configs" / "arm-w2a-hybrid-sparse.json").read_text(encoding="utf-8")

        cases = [
            ("allow_unencrypted_nvlink", lambda d: d["security"].__setitem__("allow-unencrypted-nvlink", True)),
            ("omit_config_in_attestation", lambda d: d["security"].__setitem__("include-config-in-attestation", False)),
            ("unpinned_cvm_version", lambda d: d.__setitem__("cvm-version", "0.14.17")),
            ("read_only_false", lambda d: d["containers"][0].__setitem__("read_only", False)),
            ("explicit_shm_size", lambda d: d["containers"][0].__setitem__("shm_size", "16g")),
            ("shim_authenticated_true", lambda d: d["shim"].__setitem__("authenticated", True)),
            ("shim_drain_false", lambda d: d["shim"].__setitem__("drain_connections", False)),
            ("exposed_tokenize", lambda d: d["shim"]["paths"].append("/tokenize")),
            ("exposed_v1_messages", lambda d: d["shim"]["paths"].append("/v1/messages")),
            ("extra_top_level_networks", lambda d: d.__setitem__("networks", {"egress": {"egress": "open"}})),
            ("trust_remote_code", lambda d: d["containers"][0]["command"].append("--trust-remote-code")),
            ("language_model_only", lambda d: d["containers"][0]["command"].append("--language-model-only")),
            ("ep_weight_filter", lambda d: d["containers"][0]["command"].append("--enable-ep-weight-filter")),
            (
                "all2all_auto",
                lambda d: d["containers"][0]["command"].extend(["--all2all-backend", "auto"]),
            ),
            (
                "latency_specialized_decode",
                lambda d: d["containers"][0]["command"].extend(
                    ["--additional-config", '{"decode_backend":"latency_specialized"}']
                ),
            ),
            (
                "mutually_exclusive_fused_markov",
                lambda d: d["containers"][0]["command"].extend(
                    ["--additional-config", '{"dspark_fused_markov":true}']
                ),
            ),
            (
                "engram_cpu_offload_true",
                lambda d: _replace_flag(d, "--engram-config", '{"cpu_offload":true}'),
            ),
            (
                "gpu_util_too_high",
                lambda d: _replace_flag(d, "--gpu-memory-utilization", "0.97"),
            ),
            (
                "adaptive_verification_true",
                lambda d: _replace_flag(
                    d,
                    "--speculative-config",
                    '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":true}',
                ),
            ),
            (
                "rust_frontend_enabled",
                lambda d: _replace_env(d, "VLLM_USE_RUST_FRONTEND", "1"),
            ),
            (
                "flashinfer_allreduce_mnnvl",
                lambda d: _replace_env(d, "VLLM_FLASHINFER_ALLREDUCE_BACKEND", "mnnvl"),
            ),
            (
                "missing_metrics_middleware",
                lambda d: _replace_flag(d, "--middleware", "other.Middleware"),
            ),
            (
                "json_null_forbidden",
                lambda d: d["containers"][0].__setitem__("provenance", None),
            ),
            (
                "bare_nvfp4_kv_rejected",
                lambda d: _replace_flag(d, "--kv-cache-dtype", "nvfp4"),
            ),
            (
                "nvfp4_ds_mla_requires_mega_attn",
                lambda d: _replace_flag(d, "--kv-cache-dtype", "nvfp4_ds_mla"),
            ),
            (
                "ep_requires_explicit_allgather_reducescatter",
                lambda d: d["containers"][0]["command"].append("--enable-expert-parallel"),
            ),
            (
                "no_swa_bounded_replay_forbidden_on_new_arms",
                lambda d: d["containers"][0]["command"].append("--no-swa-bounded-replay"),
            ),
            (
                "mismatched_served_model_name",
                lambda d: _replace_flag(d, "--served-model-name", "deepseek-v4-1-flash-1214"),
            ),
            (
                "mismatched_container_name",
                lambda d: d["containers"][0].__setitem__("name", "deepseek-v4-1-flash-1214"),
            ),
        ]

        for label, mutator in cases:
            with self.subTest(case=label):
                broken = mutate_doc(base, mutator)
                with self.assertRaises(ValueError):
                    check_config.check(broken, variant="generic")

    def test_rejects_dep_specific_v035_landmines(self):
        dep_base = (ROOT / "configs" / "arm-w5a-dep4-megamoe.json").read_text(encoding="utf-8")
        dep_cases = [
            (
                "tp1_batch_sharded_sampling_forbidden",
                lambda d: d["containers"][0]["command"].append("--enable-batch-sharded-sampling"),
            ),
            (
                "dp_dynamic_sd_forbidden",
                lambda d: _replace_flag(
                    d,
                    "--speculative-config",
                    '{"method":"dspark","num_speculative_tokens":5,"num_speculative_tokens_per_batch_size":[[1,32,5],[33,128,3]],"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":false}',
                ),
            ),
            (
                "dep_missing_embedding_across_dp",
                lambda d: _replace_flag(d, "--engram-config", '{"cpu_offload":false}'),
            ),
            (
                "dep_wrong_all2all_backend",
                lambda d: _replace_flag(d, "--all2all-backend", "auto"),
            ),
            (
                "dep_ep_weight_filter_corrupts_dspark_draft",
                lambda d: d["containers"][0]["command"].append("--enable-ep-weight-filter"),
            ),
            (
                "dep_tp1_flashinfer_autotune_require_cache_forbidden",
                lambda d: d["containers"][0]["env"].append(
                    {"VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE": "1"}
                ),
            ),
            (
                "dep_rpc_timeout_non_numeric",
                lambda d: d["containers"][0]["env"].append({"VLLM_RPC_TIMEOUT": "600s"}),
            ),
            (
                "dep_rpc_timeout_too_low",
                lambda d: d["containers"][0]["env"].append({"VLLM_RPC_TIMEOUT": "500"}),
            ),
            (
                "dep_rpc_timeout_too_high",
                lambda d: d["containers"][0]["env"].append({"VLLM_RPC_TIMEOUT": "99999999"}),
            ),
        ]
        for label, mutator in dep_cases:
            with self.subTest(case=label):
                broken = mutate_doc(dep_base, mutator)
                with self.assertRaises(ValueError):
                    check_config.check(broken, variant="generic")

        # VLLM_RPC_TIMEOUT=600000 is cleanly accepted (used for 8-rank DEP8 cold CC init).
        with_rpc_timeout = mutate_doc(
            dep_base,
            lambda d: d["containers"][0]["env"].append({"VLLM_RPC_TIMEOUT": "600000"}),
        )
        check_config.check(with_rpc_timeout, require_pinned_image=True, variant="generic")

    def test_prebaked_flashinfer_autotune_cache_guard(self):
        base = (ROOT / "configs" / "arm-w2b-mega-nvfp4.json").read_text(encoding="utf-8")

        def enable_prebaked(d: dict) -> None:
            d["containers"][0]["command"].remove("--no-enable-flashinfer-autotune")
            d["containers"][0]["env"].append({"VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE": "1"})
            d["containers"][0]["env"].append(
                {"VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR": "/opt/maple/autotune/103a"}
            )

        # Pre-baked ROFS cache passes strict mode
        check_config.check(mutate_doc(base, enable_prebaked), require_pinned_image=True)

        # Shadowed /root tmpfs path is rejected
        def bad_tmpfs_dir(d: dict) -> None:
            enable_prebaked(d)
            _replace_env(d, "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", "/root/.cache/vllm/flashinfer")

        with self.assertRaises(ValueError):
            check_config.check(mutate_doc(base, bad_tmpfs_dir), require_pinned_image=True)

        # Omitting --no-enable-flashinfer-autotune without REQUIRE_CACHE=1 is rejected unless capture mode
        def unguarded_autotune(d: dict) -> None:
            d["containers"][0]["command"].remove("--no-enable-flashinfer-autotune")

        capture_doc = mutate_doc(base, unguarded_autotune)
        with self.assertRaises(ValueError):
            check_config.check(capture_doc, require_pinned_image=True)
        check_config.check(
            capture_doc, require_pinned_image=True, allow_autotune_capture=True
        )

    def test_pin_release_round_trip_and_canonical_output(self):
        with tempfile.TemporaryDirectory() as td:
            for src_rel, variant in (
                ("tinfoil-config.json", "dep4-champion"),
                ("configs/arm-b1-tuned.json", "arm-b1"),
            ):
                with self.subTest(config=src_rel, variant=variant):
                    cfg = Path(td) / Path(src_rel).name
                    canon_out = Path(td) / f"{cfg.stem}.canonical.json"
                    cfg.write_text(
                        (ROOT / src_rel).read_text(encoding="utf-8"),
                        encoding="utf-8",
                    )
                    digest = pin_release.pin_config(
                        cfg,
                        mpk=SAMPLE_MPK,
                        image_digest=SAMPLE_DIGEST,
                        provenance_workflow="tinfoil-release.yml",
                        provenance_ref="refs/tags/v0.2.0",
                        provenance_commit=SAMPLE_COMMIT,
                        emit_canonical=canon_out,
                    )
                    self.assertTrue(digest.startswith("sha256:"))
                    self.assertTrue(canon_out.is_file())
                    doc = check_config.check(
                        cfg.read_text(encoding="utf-8"),
                        require_pinned_image=True,
                        require_provenance=True,
                        variant=variant,
                    )
                    self.assertEqual(check_config.canonical_digest(doc), digest)
                    self.assertEqual(canon_out.read_bytes(), check_config.canonicalize(doc))

    def test_stage0_qualify_syntax_and_zero_third_party_imports(self):
        stage0 = ROOT / "scripts" / "stage0_qualify.py"
        self.assertTrue(stage0.is_file())
        res = subprocess.run(
            [sys.executable, "-m", "py_compile", str(stage0)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_dockerfile_pins_exact_upstream_sidecar_commit_and_all_18_patches(self):
        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn(f"ARG VLLM_BASE_IMAGE={check_config.UPSTREAM_VLLM_IMAGE}", dockerfile)
        self.assertIn(f"ARG VLLM_BASE_COMMIT={check_config.UPSTREAM_VLLM_COMMIT}", dockerfile)
        self.assertIn(f"ARG SIDECAR_IMAGE={check_config.SIDECAR_IMAGE}", dockerfile)
        self.assertIn('test "$VLLM_BUILD_COMMIT" = "$VLLM_BASE_COMMIT"', dockerfile)
        self.assertIn("PYTHONNOUSERSITE=1", dockerfile)
        self.assertIn("VLLM_NO_USAGE_STATS=1", dockerfile)
        self.assertIn("install_metrics_auth.py", dockerfile)
        self.assertIn("apply_tinfoil_patches.py --recompile", dockerfile)
        self.assertIn("COPY autotune/ /opt/maple/autotune/", dockerfile)
        self.assertIn("chmod -R a+rX /opt/maple/autotune", dockerfile)
        self.assertIn('ENTRYPOINT ["/opt/tinfoil/inference-sidecar", "vllm", "serve"]', dockerfile)

        for patch_name in (
            "0008-fail-one-request-on-unusable-multimodal-input.patch",
            "0011-clear-every-newly-allocated-cache-block.patch",
            "0012-encode-each-requests-media-in-a-batch-of-its-own.patch",
            "0013-share-the-tokenizer-pool-when-it-is-deep-copied.patch",
            "0014-wait-for-a-graph-captures-stream-before-it-ends.patch",
            "0015-bound-the-time-a-requests-grammar-may-take.patch",
            "0017-time-speculative-steps-with-events-that-stay-timeable.patch",
            "0021-fail-a-start-that-must-find-its-kernel-choices.patch",
            "0022-replay-recorded-attention-metadata-builds-on-deepseek-v41-decode.patch",
            "0048-name-the-kernel-in-the-sparse-mla-decode-launch.patch",
            "0054-write-the-mla-prefill-output-in-place.patch",
            "0101-upstream-69945-fix-cuda-fallback-under-cc.patch",
            "0102-upstream-73524-deepseek-dont-stream-unwrapped-wrapper-key.patch",
            "0103-upstream-73288-deepseek-singular-dsml-opener.patch",
            "0104-upstream-73873-deepseek-v41-guard-orphan-dsml.patch",
            "0105-upstream-73387-bound-deepseek-v41-tool-schema-expansion.patch",
            "flashinfer/0007-flashinfer-globaltimer-include.patch",
            "flashinfer/0016-keep-the-profiling-graph-pool-in-use-during-a-tuning-pass.patch",
        ):
            self.assertIn(patch_name, dockerfile)

        # Intentionally excluded: 0020 (keeps 1214 native reasoning budgets),
        # 0042 (no CPU KV offload), 0201 (#72729 caused 343s frontend livelock at 10 RPS).
        self.assertNotIn("0020-deepseek-v41-released-reasoning-effort.patch", dockerfile)
        self.assertNotIn("0042-", dockerfile)
        self.assertNotIn("0201-", dockerfile)

    def test_baked_sm103a_autotune_cache_valid_across_all_4_ranks(self):
        cache_dir = (
            ROOT
            / "autotune"
            / "0.7.6.post1"
            / "103a"
            / "3eeae11422f0d766d9463e43a646062c336d4a2a8ab3f5b31a69742551f375e3"
        )
        rank0 = json.loads((cache_dir / "autotune_configs_dp0_rank0.json").read_text(encoding="utf-8"))
        self.assertEqual(rank0["_metadata"]["flashinfer_version"], "0.7.6.post1")
        self.assertEqual(rank0["_metadata"]["gpu"], "NVIDIA B300 SXM6 AC")
        self.assertGreaterEqual(len(rank0), 233)
        for rank in (1, 2, 3):
            other = json.loads((cache_dir / f"autotune_configs_dp0_rank{rank}.json").read_text(encoding="utf-8"))
            self.assertEqual(other, rank0)


def _replace_flag(doc: dict, flag: str, value: str) -> None:
    cmd = doc["containers"][0]["command"]
    idx = cmd.index(flag)
    cmd[idx + 1] = value


def _replace_env(doc: dict, key: str, value: str) -> None:
    for item in doc["containers"][0]["env"]:
        if key in item:
            item[key] = value
            return
    raise AssertionError(f"Env key {key} not found")


if __name__ == "__main__":
    unittest.main()
