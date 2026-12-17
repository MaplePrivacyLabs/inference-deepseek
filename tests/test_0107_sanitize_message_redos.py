"""Unit tests for Patch 0107: CVE-2026-154355 (vllm#60233) sanitize_message ReDoS fix."""

from __future__ import annotations

import ast
import re as stdlib_re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATCH_0107 = ROOT / "patches" / "0107-upstream-60233-fix-sanitize-message-redos.patch"
sys.path.insert(0, str(ROOT / "scripts"))

import apply_tinfoil_patches  # noqa: E402
import verify_sanitize_message  # noqa: E402

# Verbatim vllm/entrypoints/serve/exception_handling/utils.py from vLLM v0.35.0 (4cc0dd4cb95e).
STOCK_UTILS_PY = '''# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import regex as re


def sanitize_message(message: str) -> str:
    """Strip memory addresses, tracebacks, and file paths from error messages."""
    message = re.sub(r" at 0x[0-9a-fA-F]+>", ">", message)
    message = re.sub(r'\\n?\\s*File "[^"]+", line \\d+, in \\S+(\\n\\s+.*)?', "", message)
    message = re.sub(
        r"/(?:home|usr|opt|var|tmp|root|lib|mnt|srv)(?:/[\\w.\\-]+)+", "<path>", message
    )
    if "." in message:
        message = re.sub(r"(?>/[\\w\\-]+)+/[\\w\\-]+\\.\\w+", "<path>", message)
    return message.strip()
'''


def _load_sanitize_fn(source: str):
    """Execute utils.py source using third-party `regex` if installed, else stdlib `re`."""
    try:
        import regex as regex_mod  # type: ignore[import-not-found]
    except ImportError:
        regex_mod = stdlib_re
    # Remove the `import regex as re` line when falling back to stdlib `re`.
    exec_source = source.replace("import regex as re", "", 1)
    ns = {"re": regex_mod}
    exec(compile(exec_source, "<sanitize_message_test>", "exec"), ns)
    return ns["sanitize_message"]


class Patch0107SanitizeMessageReDoSTests(unittest.TestCase):
    def _patched_source(self) -> str:
        diffs = apply_tinfoil_patches.parse_unified_diff(PATCH_0107.read_text(encoding="utf-8"))
        self.assertEqual(len(diffs), 1)
        self.assertEqual(diffs[0].rel_path, "vllm/entrypoints/serve/exception_handling/utils.py")
        patched = apply_tinfoil_patches.apply_hunks_to_text(
            diffs[0].rel_path, STOCK_UTILS_PY, diffs[0].hunks
        )
        ast.parse(patched)
        return patched

    def test_stock_v035_flagged_as_vulnerable_by_verifier(self):
        with self.assertRaises(AssertionError):
            verify_sanitize_message.verify_source_and_behavior(
                STOCK_UTILS_PY, lambda s: s
            )

    def test_patched_utils_passes_verifier_under_50ms(self):
        patched = self._patched_source()
        fn = _load_sanitize_fn(patched)
        timings = verify_sanitize_message.verify_source_and_behavior(patched, fn)
        self.assertEqual(len(timings), 4)
        for label, elapsed in timings:
            self.assertLess(elapsed, 0.05, f"{label} exceeded 50ms: {elapsed * 1000:.2f}ms")

    def test_patch_0107_applies_atomically_via_apply_patch_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = root / "vllm/entrypoints/serve/exception_handling/utils.py"
            target.parent.mkdir(parents=True)
            target.write_text(STOCK_UTILS_PY, encoding="utf-8")
            written = apply_tinfoil_patches.apply_patch_file(root, PATCH_0107)
            self.assertEqual(written, [target])
            patched = target.read_text(encoding="utf-8")
            for bad in verify_sanitize_message.VULNERABLE_REGEXES:
                self.assertNotIn(bad, patched)
            self.assertIn(r'r"(?:/[\w\-]+)+(\.\w+)?"', patched)


if __name__ == "__main__":
    unittest.main()
