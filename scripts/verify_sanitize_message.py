"""Build-time and unit verifier for CVE-2026-154355 (vLLM sanitize_message ReDoS fix).

Confirms that `vllm/entrypoints/serve/exception_handling/utils.py:sanitize_message()`
no longer contains either vulnerable quadratic regex (`(?>/[\\w\\-]+)+/[\\w\\-]+\\.\\w+`
or pre-#52120 `(?:/[\\w\\-]+)+/[\\w\\-]+\\.\\w+`), preserves path/address scrubbing
semantics, and executes in linear time (< 50 ms) on long synthetic path-like inputs
containing `.`.
"""

from __future__ import annotations

import inspect
import sys
import time
from collections.abc import Callable
from pathlib import Path

VULNERABLE_REGEXES = (
    r"(?>/[\w\-]+)+/[\w\-]+\.\w+",
    r"(?:/[\w\-]+)+/[\w\-]+\.\w+",
)

MAX_ELAPSED_SECONDS = 0.05


def verify_source_and_behavior(
    source: str,
    sanitize_fn: Callable[[str], str],
    *,
    max_elapsed_seconds: float = MAX_ELAPSED_SECONDS,
) -> list[tuple[str, float]]:
    """Validate source regexes, path-scrubbing semantics, and linear-time runtime."""
    for bad in VULNERABLE_REGEXES:
        if bad in source:
            raise AssertionError(
                f"Vulnerable CVE-2026-154355 regex still present in sanitize_message(): {bad}"
            )

    semantic_cases = (
        ("multi_segment_ext", "err in /app/src/handler.py:42", "err in <path>:42"),
        ("system_prefix", "open /usr/local/lib/foo failed", "open <path> failed"),
        ("single_segment_dot", "model /foo.bar not found", "model /foo.bar not found"),
        ("memory_address", "bad <Obj at 0x7f1234ab> state", "bad <Obj> state"),
        ("no_ext_run", "val " + "/a" * 20 + " ok.", "val " + "/a" * 20 + " ok."),
    )
    for label, sample, expected in semantic_cases:
        actual = sanitize_fn(sample)
        if actual != expected:
            raise AssertionError(
                f"sanitize_message semantic check {label!r} failed: "
                f"got {actual!r}, expected {expected!r}"
            )

    # Warm regex cache before timing synthetic 20 KB+ ReDoS inputs.
    sanitize_fn("warmup /a/b.py")

    redos_cases = (
        ("sep_dot_20kb", "The role `" + "/a" * 10_000 + "` is invalid.", None),
        ("adj_dot_20kb", "Bad input " + "/a" * 10_000 + ".", None),
        ("ext_end_20kb", "Bad input " + "/a" * 10_000 + ".py", "Bad input <path>"),
        ("no_dot_20kb", "The model `" + "/a" * 10_000 + "` does not exist", None),
    )
    timings: list[tuple[str, float]] = []
    for label, sample, expected in redos_cases:
        t0 = time.perf_counter()
        actual = sanitize_fn(sample)
        elapsed = time.perf_counter() - t0
        if expected is not None and actual != expected:
            raise AssertionError(
                f"sanitize_message ReDoS case {label!r} returned {actual!r}, expected {expected!r}"
            )
        if expected is None and actual != sample.strip():
            raise AssertionError(
                f"sanitize_message ReDoS case {label!r} unexpectedly mutated non-path input"
            )
        if elapsed >= max_elapsed_seconds:
            raise AssertionError(
                f"sanitize_message ReDoS case {label!r} took {elapsed * 1000:.2f} ms "
                f"(limit {max_elapsed_seconds * 1000:.0f} ms)"
            )
        timings.append((label, elapsed))
    return timings


def verify_installed_vllm() -> int:
    from vllm.entrypoints.serve.exception_handling import utils

    source_path = inspect.getsourcefile(utils)
    if not source_path:
        raise RuntimeError("Could not resolve source file for vllm exception_handling.utils")
    source = Path(source_path).read_text(encoding="utf-8")
    timings = verify_source_and_behavior(source, utils.sanitize_message)
    summary = ", ".join(f"{name}={dt * 1000:.2f}ms" for name, dt in timings)
    print(f"OK: CVE-2026-154355 sanitize_message verified ({source_path}): {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(verify_installed_vllm())
