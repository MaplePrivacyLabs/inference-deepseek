"""Tests for Gen-2 DEP4 DeepSeek-V4.1-Flash-1214 config, Dockerfile, and release scripts."""

from __future__ import annotations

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
SAMPLE_MPK = f"{SAMPLE_HASH}_510615000000_12345678-1234-5678-1234-567812345678"
SAMPLE_DIGEST = "sha256:" + ("b" * 64)
SAMPLE_COMMIT = "c" * 40


def materialize(raw: str, *, pin_provenance: bool = False) -> str:
    doc = check_config.load_json_config(raw)
    doc["models"][0]["mpk"] = SAMPLE_MPK
    doc["containers"][0]["command"][0] = f"/tinfoil/mpk/mpk-{SAMPLE_HASH}"
    doc["containers"][0]["image"] = f"{check_config.IMAGE}@{SAMPLE_DIGEST}"
    if pin_provenance:
        doc["containers"][0]["provenance"] = {
            "github": {
                "repository": check_config.GITHUB_REPOSITORY,
                "repository_id": "1999999999",
                "workflow": "tinfoil-release.yml",
                "ref": "refs/tags/v0.1.0",
                "commit": SAMPLE_COMMIT,
            }
        }
    return json.dumps(doc, indent=2) + "\n"


def mutate(raw: str, fn) -> str:
    doc = check_config.load_json_config(materialize(raw))
    fn(doc)
    return json.dumps(doc, indent=2) + "\n"


class ReleaseInputsTests(unittest.TestCase):
    def test_staged_config_passes_placeholder_and_materialized_strict_modes(self):
        raw = (ROOT / "tinfoil-config.json").read_text(encoding="utf-8")
        # Committed tinfoil-config.json pins the real titanium-5 MPK and GHCR digest.
        doc = check_config.check(raw, allow_placeholders=False, require_pinned_image=True)
        canon = check_config.canonicalize(doc)
        self.assertTrue(canon.startswith(b'{"containers":['))
        self.assertNotIn(b"\n", canon)

        # Placeholder MPK/image accepted only when allow_placeholders=True.
        ph_doc = check_config.load_json_config(raw)
        ph_doc["models"][0]["mpk"] = check_config.TARGET_MPK_PLACEHOLDER
        ph_doc["containers"][0]["command"][0] = f"/tinfoil/mpk/mpk-{check_config.TARGET_HASH_PLACEHOLDER}"
        ph_doc["containers"][0]["image"] = check_config.PLACEHOLDER_IMAGE
        ph_raw = json.dumps(ph_doc, indent=2) + "\n"
        check_config.check(ph_raw, allow_placeholders=True)
        with self.assertRaises(ValueError):
            check_config.check(ph_raw, allow_placeholders=False)

        # Materialized config passes strict + pinned + provenance modes.
        check_config.check(materialize(raw), require_pinned_image=True)
        check_config.check(
            materialize(raw, pin_provenance=True),
            require_pinned_image=True,
            require_provenance=True,
        )

    def test_rejects_security_and_dep4_landmines(self):
        raw = (ROOT / "tinfoil-config.json").read_text(encoding="utf-8")
        cases = [
            ("allow_unencrypted_nvlink", lambda d: d["security"].__setitem__("allow-unencrypted-nvlink", True)),
            ("omit_config_in_attestation", lambda d: d["security"].__setitem__("include-config-in-attestation", False)),
            ("read_only_false", lambda d: d["containers"][0].__setitem__("read_only", False)),
            ("missing_cap_add", lambda d: d["containers"][0].__setitem__("cap_add", [])),
            ("extra_cap_sys_admin", lambda d: d["containers"][0]["cap_add"].append("SYS_ADMIN")),
            ("exposed_v1_responses", lambda d: d["shim"]["paths"].append("/v1/responses")),
            ("exposed_tokenize", lambda d: d["shim"]["paths"].append("/tokenize")),
            ("shim_authenticated_true", lambda d: d["shim"].__setitem__("authenticated", True)),
            ("auth_mode_off", lambda d: _set_env(d, "SIDECAR_AUTH_MODE", "off")),
            ("request_policy_off", lambda d: _set_env(d, "SIDECAR_REQUEST_POLICY", "off")),
            ("request_routes_chat", lambda d: _set_env(d, "SIDECAR_REQUEST_ROUTES", "chat")),
            ("seccomp_unlisted_off", lambda d: _set_env(d, "SINGLE_USE_SECCOMP_REFUSE_UNLISTED", "0")),
            ("worker_ids_shared", lambda d: _set_env(d, "SIDECAR_WORKER_IDS", "shared")),
            ("grammar_step_disabled", lambda d: _set_env(d, "VLLM_STRUCTURED_OUTPUT_STEP_SECONDS", "0")),
            ("max_n_sequences_unbounded", lambda d: _set_env(d, "VLLM_MAX_N_SEQUENCES", "16384")),
            ("missing_max_new_tokens", lambda d: _set_flag(d, "--override-generation-config", '{"temperature":1.0,"top_p":1.0}')),
            ("legacy_middleware_flag", lambda d: d["containers"][0]["command"].extend(["--middleware", "x.Y"])),
            ("ep_weight_filter", lambda d: d["containers"][0]["command"].append("--enable-ep-weight-filter")),
            ("no_swa_bounded_replay", lambda d: d["containers"][0]["command"].append("--no-swa-bounded-replay")),
        ]
        for label, mutator in cases:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    check_config.check(mutate(raw, mutator))

    def test_pin_release_round_trip(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "tinfoil-config.json"
            canon_out = Path(td) / "tinfoil-config.canonical.json"
            cfg.write_text((ROOT / "tinfoil-config.json").read_text(encoding="utf-8"), encoding="utf-8")
            digest = pin_release.pin_config(
                cfg,
                mpk=SAMPLE_MPK,
                image_digest=SAMPLE_DIGEST,
                provenance_repository_id="1999999999",
                provenance_workflow="tinfoil-release.yml",
                provenance_ref="refs/tags/v0.1.0",
                provenance_commit=SAMPLE_COMMIT,
                emit_canonical=canon_out,
            )
            self.assertTrue(digest.startswith("sha256:"))
            doc = check_config.check(
                cfg.read_text(encoding="utf-8"),
                require_pinned_image=True,
                require_provenance=True,
            )
            self.assertEqual(doc["containers"][0]["command"][0], f"/tinfoil/mpk/mpk-{SAMPLE_HASH}")
            self.assertEqual(canon_out.read_bytes(), check_config.canonicalize(doc))

    def test_dockerfile_pins_go_1275_v035_all_23_patches_and_gen2_entrypoint(self):
        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn(f"ARG GO_BUILDER_IMAGE={check_config.GO_BUILDER_IMAGE}", dockerfile)
        self.assertIn(f"ARG VLLM_BASE_IMAGE={check_config.UPSTREAM_VLLM_IMAGE}", dockerfile)
        self.assertIn(f"ARG VLLM_BASE_COMMIT={check_config.UPSTREAM_VLLM_COMMIT}", dockerfile)
        self.assertIn("0063-keep-the-type-of-a-tool-argument-its-schema-admits.patch", dockerfile)
        self.assertIn("0067-follow-a-reference-to-the-schema-of-a-nested-tool-argument.patch", dockerfile)
        self.assertIn("0107-upstream-60233-fix-sanitize-message-redos.patch", dockerfile)
        self.assertIn("0108-upstream-69078-validate-image-file-sizes-before-loading.patch", dockerfile)
        self.assertIn("0109-upstream-69846-harden-decoded-image-size-checks.patch", dockerfile)
        self.assertIn("verify_sanitize_message.py", dockerfile)
        self.assertIn('ENTRYPOINT ["python3", "-I", "/opt/tinfoil/launch.py"]', dockerfile)
        self.assertIn("ModelRegistry.fill_model_info_cache()", dockerfile)
        self.assertNotIn("maple_metrics_auth", dockerfile)
        self.assertNotIn("0020-", dockerfile)
        self.assertNotIn("0042-", dockerfile)
        self.assertNotIn("0201-", dockerfile)

    def test_stage0_qualify_compiles_cleanly(self):
        stage0 = ROOT / "scripts" / "stage0_qualify.py"
        res = subprocess.run([sys.executable, "-m", "py_compile", str(stage0)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)


def _set_env(doc: dict, key: str, value: str) -> None:
    for item in doc["containers"][0]["env"]:
        if key in item:
            item[key] = value
            return
    raise AssertionError(f"Env key {key} not found")


def _set_flag(doc: dict, flag: str, value: str) -> None:
    cmd = doc["containers"][0]["command"]
    idx = cmd.index(flag)
    cmd[idx + 1] = value


if __name__ == "__main__":
    unittest.main()
