# Changelog

## Unreleased (`deepseek-v4.1-flash-1214`)

- Upgraded model target from `DeepSeek-V4.1-Flash-1017` to `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`1589ebaad349c28fa53ee02584ff0b48c1728522`).
- Upgraded Tinfoil Confidential VM runtime from `0.14.17` (YAML / `FORMAT_V2`, driver `595.71.05`) to `0.15.9+gpu@sha256:f027ce7e...` (canonical JSON `FORMAT_V3`, NVIDIA driver `595.112.13` with `nvidia-open-failed-allocation-keeps-pages-private.patch`, `drain_connections: true`, `security.include-config-in-attestation: true`, `security.allow-unencrypted-nvlink: false`).
- Built custom reproducible `vllm/vllm-openai:v0.35.0` (`4cc0dd4cb9`) image with `inference-sidecar v0.0.1`, Maple's stdlib-only `maple_metrics_auth.py` `/metrics` bearer guard, and 18 verified zero-fuzz `vllm/` + `flashinfer/` patches (Tinfoil `0007`/`0008`/`0011`–`0017`/`0021`/`0022`/`0048`/`0054` + upstream `#69945`, `#73524`, `#73288`, `#73873`, `#73387`; `0020` intentionally dropped for `1214` native reasoning effort budgets).
- Added Arm A0 (`configs/arm-a0-baseline.json`) and Arm B1 (`configs/arm-b1-tuned.json`) 4x B300 TP4 configurations, strict stdlib config validator (`check_config.py`), release pinning tool (`scripts/pin_release.py`), deterministic Stage-0 qualification suite (`scripts/stage0_qualify.py`), unit test suite (`tests/`), and CI + `actions/attest-build-provenance` release workflows.
- Removed legacy `tinfoil-config.yml` and `tinfoilsh/measure-image-action` `v0.14.0` publish workflow (superseded by `0.15.9+gpu` `FORMAT_V3` + `Trust::EmbeddedConfig`).
