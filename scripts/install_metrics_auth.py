"""Install the metrics guard into the image, after checking what it relies on.

Runs once while the image is built. It refuses to continue if the vLLM build is
not the expected v0.35.0 commit or if the middleware/metrics hooks the guard
relies on have changed, so a changed base image fails the build instead of
shipping a guard that no longer covers /metrics.
"""

import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

# From vllm/vllm-openai:v0.35.0@sha256:6c27307dbe2b3a583956105529245b6a5d06c69c8892f538a049468321ca06d2
EXPECTED_VLLM_VERSION = "0.35.0"
EXPECTED_VLLM_COMMIT = "4cc0dd4cb95e7cbe783e2532778520cfda95b914"
EXPECTED_VLLM_COMMIT_PREFIX = EXPECTED_VLLM_COMMIT[:7]
SOURCE = Path("/tmp/maple_metrics_auth.py")

# Exact text the guard depends on, by file under the installed vllm package.
REQUIRED_SOURCE = {
    # How `--middleware` loads a class: added with add_middleware, no wrapping.
    "entrypoints/serve/middleware/register.py": (
        "for middleware in args.middleware:",
        "if inspect.isclass(imported):",
        "app.add_middleware(imported)",
    ),
    # Where Prometheus is served: every path that starts with /metrics.
    "entrypoints/serve/instrumentator/metrics.py": (
        'Mount("/metrics", make_asgi_app(registry=registry))',
        're.compile("^/metrics(?P<path>.*)$")',
    ),
    # vLLM's own bearer check does not cover /metrics, which is why this exists.
    "entrypoints/serve/middleware/authenticate.py": (
        'GUARDED_PREFIX = ("/v1", "/v2", "/inference", "/cohere")',
    ),
}


def verify_vllm_commit(installed_version: str) -> None:
    """Ensure the installed vLLM matches EXPECTED_VLLM_VERSION and EXPECTED_VLLM_COMMIT."""
    env_commit = os.environ.get("VLLM_BUILD_COMMIT", "")
    if env_commit and env_commit != EXPECTED_VLLM_COMMIT:
        raise SystemExit(
            f"Expected VLLM_BUILD_COMMIT={EXPECTED_VLLM_COMMIT!r}, found {env_commit!r}"
        )

    if not installed_version.startswith(EXPECTED_VLLM_VERSION):
        raise SystemExit(
            f"Expected vllm version {EXPECTED_VLLM_VERSION!r}, found {installed_version!r}"
        )

    if env_commit == EXPECTED_VLLM_COMMIT:
        return
    if f"+g{EXPECTED_VLLM_COMMIT_PREFIX}" in installed_version:
        return
    try:
        version_mod = importlib.import_module("vllm._version")
        commit = getattr(version_mod, "__commit__", "") or getattr(
            version_mod, "commit_id", ""
        )
        if isinstance(commit, str) and commit.startswith(EXPECTED_VLLM_COMMIT_PREFIX):
            return
    except Exception:
        pass
    raise SystemExit(
        f"Expected vllm commit {EXPECTED_VLLM_COMMIT!r} (prefix {EXPECTED_VLLM_COMMIT_PREFIX!r}), "
        f"found version {installed_version!r} without matching VLLM_BUILD_COMMIT or vllm._version"
    )


def main() -> None:
    installed = version("vllm")
    verify_vllm_commit(installed)

    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("The vllm package is not importable by this interpreter")
    package = Path(next(iter(spec.submodule_search_locations)))

    for relative, needles in REQUIRED_SOURCE.items():
        text = (package / relative).read_text(encoding="utf-8")
        for needle in needles:
            if text.count(needle) != 1:
                raise SystemExit(
                    f"{relative} no longer contains exactly one {needle!r}"
                )

    target = package.parent / SOURCE.name
    if target.exists():
        raise SystemExit(f"{target} already exists")
    shutil.copyfile(SOURCE, target)
    target.chmod(0o644)

    # Import it the way the server will: a fresh interpreter that cannot see
    # this script's directory, where the source copy still sits.
    probe = subprocess.run(
        [
            sys.executable,
            "-B",
            "-I",
            "-c",
            "import inspect, maple_metrics_auth as m; "
            "assert inspect.isclass(m.MetricsAuthMiddleware); print(m.__file__)",
        ],
        cwd="/",
        capture_output=True,
        text=True,
        check=False,
    )
    imported = probe.stdout.strip()
    if probe.returncode != 0 or Path(imported).resolve() != target.resolve():
        raise SystemExit(
            f"The installed guard does not import from {target}: "
            f"exit {probe.returncode}, imported {imported!r}, {probe.stderr.strip()!r}"
        )
    print(f"Installed {target} for vllm {installed} ({EXPECTED_VLLM_COMMIT_PREFIX})")


if __name__ == "__main__":
    main()
