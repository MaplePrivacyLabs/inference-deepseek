"""Tests for the stdlib-only unified-diff patch applier and vendored DS4.1 patch bundle."""

from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATCHES_DIR = ROOT / "patches"
sys.path.insert(0, str(ROOT / "scripts"))

import apply_tinfoil_patches  # noqa: E402

ACTIVE_VLLM_PATCHES = (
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
    "0063-keep-the-type-of-a-tool-argument-its-schema-admits.patch",
    "0067-follow-a-reference-to-the-schema-of-a-nested-tool-argument.patch",
    "0101-upstream-69945-fix-cuda-fallback-under-cc.patch",
    "0102-upstream-73524-deepseek-dont-stream-unwrapped-wrapper-key.patch",
    "0103-upstream-73288-deepseek-singular-dsml-opener.patch",
    "0104-upstream-73873-deepseek-v41-guard-orphan-dsml.patch",
    "0105-upstream-73387-bound-deepseek-v41-tool-schema-expansion.patch",
    "0107-upstream-60233-fix-sanitize-message-redos.patch",
    "0108-upstream-69078-validate-image-file-sizes-before-loading.patch",
    "0109-upstream-69846-harden-decoded-image-size-checks.patch",
    "0200-cc-unicast-p2p-specialized-decode.patch",
    "0210-upstream-64364-tp4-c1-specialized-decode.patch",
    "0211-upstream-64701-mrv2-output-copy-gather-trim.patch",
    "0212-wave3-fast-concurrency-and-fastboot.patch",
)

ACTIVE_FLASHINFER_PATCHES = (
    "flashinfer/0007-flashinfer-globaltimer-include.patch",
    "flashinfer/0016-keep-the-profiling-graph-pool-in-use-during-a-tuning-pass.patch",
)

SAMPLE_MODIFY = """diff --git a/vllm/sample.py b/vllm/sample.py
index 1111111..2222222 100644
--- a/vllm/sample.py
+++ b/vllm/sample.py
@@ -2,2 +2,3 @@ def hello():
     x = 1
-    return x
+    y = 2
+    return x + y
"""

SAMPLE_CREATE = """diff --git a/vllm/new_mod.py b/vllm/new_mod.py
new file mode 100644
index 0000000..1111111
--- /dev/null
+++ b/vllm/new_mod.py
@@ -0,0 +1,2 @@
+def created():
+    return 42
"""

SAMPLE_DELETE = """diff --git a/vllm/old_mod.py b/vllm/old_mod.py
deleted file mode 100644
index 1111111..0000000
--- a/vllm/old_mod.py
+++ /dev/null
@@ -1,2 +0,0 @@
-def gone():
-    return 0
"""

SAMPLE_FLASHINFER = """diff --git a/flashinfer/helper.py b/flashinfer/helper.py
index 1111111..2222222 100644
--- a/flashinfer/helper.py
+++ b/flashinfer/helper.py
@@ -1,2 +1,2 @@
-FLAG = False
+FLAG = True
 VALUE = 1
"""


class TinfoilPatchApplier(unittest.TestCase):
    def test_vendored_sha256sums_match_all_files(self):
        sums_path = PATCHES_DIR / "SHA256SUMS"
        self.assertTrue(sums_path.is_file())
        entries = 0
        for raw_line in sums_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            expected_hash, rel = line.split(None, 1)
            target = PATCHES_DIR / rel
            self.assertTrue(target.is_file(), f"Missing file listed in SHA256SUMS: {rel}")
            actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
            self.assertEqual(actual_hash, expected_hash, f"Checksum mismatch for {rel}")
            entries += 1
        self.assertEqual(entries, 28)

    def test_all_vendored_patches_parse_cleanly(self):
        for rel in ACTIVE_VLLM_PATCHES:
            with self.subTest(patch=rel):
                patch_path = PATCHES_DIR / rel
                self.assertTrue(patch_path.is_file(), f"Missing patch {rel}")
                parsed = apply_tinfoil_patches.parse_unified_diff(
                    patch_path.read_text(encoding="utf-8")
                )
                self.assertTrue(len(parsed) >= 1)
                for diff in parsed:
                    self.assertTrue(diff.rel_path.startswith("vllm/"), diff.rel_path)
                    self.assertTrue(len(diff.hunks) >= 1)

        for rel in ACTIVE_FLASHINFER_PATCHES:
            with self.subTest(patch=rel):
                patch_path = PATCHES_DIR / rel
                self.assertTrue(patch_path.is_file(), f"Missing patch {rel}")
                parsed = apply_tinfoil_patches.parse_unified_diff(
                    patch_path.read_text(encoding="utf-8")
                )
                self.assertTrue(len(parsed) >= 1)
                for diff in parsed:
                    self.assertTrue(diff.rel_path.startswith("flashinfer/"), diff.rel_path)
                    self.assertTrue(len(diff.hunks) >= 1)

        # Verify patch 0022 includes its new-file creation for recorded_attn_metadata.py
        p22 = apply_tinfoil_patches.parse_unified_diff(
            (
                PATCHES_DIR
                / "0022-replay-recorded-attention-metadata-builds-on-deepseek-v41-decode.patch"
            ).read_text(encoding="utf-8")
        )
        created = [d.rel_path for d in p22 if d.kind == "create"]
        self.assertEqual(
            created, ["vllm/models/deepseek_v41/nvidia/recorded_attn_metadata.py"]
        )

    def test_applies_modify_create_delete_and_flashinfer(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "vllm").mkdir()
            (root / "flashinfer").mkdir()

            sample = root / "vllm" / "sample.py"
            sample.write_text("def hello():\n    x = 1\n    return x\n", encoding="utf-8")
            old_mod = root / "vllm" / "old_mod.py"
            old_mod.write_text("def gone():\n    return 0\n", encoding="utf-8")
            fi = root / "flashinfer" / "helper.py"
            fi.write_text("FLAG = False\nVALUE = 1\n", encoding="utf-8")

            p_mod = root / "mod.patch"
            p_mod.write_text(SAMPLE_MODIFY, encoding="utf-8")
            p_new = root / "new.patch"
            p_new.write_text(SAMPLE_CREATE, encoding="utf-8")
            p_del = root / "del.patch"
            p_del.write_text(SAMPLE_DELETE, encoding="utf-8")
            p_fi = root / "fi.patch"
            p_fi.write_text(SAMPLE_FLASHINFER, encoding="utf-8")

            self.assertEqual(apply_tinfoil_patches.apply_patch_file(root, p_mod), [sample])
            self.assertEqual(
                sample.read_text(encoding="utf-8"),
                "def hello():\n    x = 1\n    y = 2\n    return x + y\n",
            )

            created = root / "vllm" / "new_mod.py"
            self.assertEqual(apply_tinfoil_patches.apply_patch_file(root, p_new), [created])
            self.assertEqual(created.read_text(encoding="utf-8"), "def created():\n    return 42\n")
            with self.assertRaises(ValueError):
                apply_tinfoil_patches.apply_patch_file(root, p_new)

            self.assertEqual(apply_tinfoil_patches.apply_patch_file(root, p_del), [old_mod])
            self.assertFalse(old_mod.exists())

            self.assertEqual(apply_tinfoil_patches.apply_patch_file(root, p_fi), [fi])
            self.assertEqual(fi.read_text(encoding="utf-8"), "FLAG = True\nVALUE = 1\n")

    def test_fails_loudly_on_context_drift_bad_syntax_and_unsafe_paths(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "vllm").mkdir()
            target = root / "vllm" / "sample.py"
            target.write_text("def hello():\n    x = 999\n    return x\n", encoding="utf-8")
            p_drift = root / "drift.patch"
            p_drift.write_text(SAMPLE_MODIFY, encoding="utf-8")
            with self.assertRaises(ValueError):
                apply_tinfoil_patches.apply_patch_file(root, p_drift)

            target.write_text("def hello():\n    x = 1\n    return x\n", encoding="utf-8")
            bad_syntax = root / "syntax.patch"
            bad_syntax.write_text(
                SAMPLE_MODIFY.replace("+    y = 2", "+    def broken(:"), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                apply_tinfoil_patches.apply_patch_file(root, bad_syntax)
            self.assertEqual(
                target.read_text(encoding="utf-8"), "def hello():\n    x = 1\n    return x\n"
            )

            for bad_path in ("b/etc/passwd", "b/vllm/../etc/passwd"):
                p_bad = root / "bad.patch"
                p_bad.write_text(
                    SAMPLE_MODIFY.replace("a/vllm/sample.py", bad_path.replace("b/", "a/", 1)).replace(
                        "b/vllm/sample.py", bad_path
                    ),
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    apply_tinfoil_patches.apply_patch_file(root, p_bad)


if __name__ == "__main__":
    unittest.main()
