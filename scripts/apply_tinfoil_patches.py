"""Strictly apply unified-diff patches to installed `vllm` and `flashinfer` packages.

Uses only the Python standard library (zero apt/network dependencies) so the
Docker build stays airgapped and reproducible. Every hunk must match verbatim
(exact context and removals, zero fuzz); supports modifying existing files,
creating new files (`--- /dev/null`), and deleting files (`+++ /dev/null`).
After patching, every created or modified `.py` file is parsed with `ast.parse`
before any file from the patch is written, so syntax errors fail the build
atomically.
"""

from __future__ import annotations

import argparse
import ast
import compileall
import importlib.util
import py_compile
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

ALLOWED_ROOTS = ("vllm", "flashinfer")
HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass(frozen=True)
class FileDiff:
    rel_path: str
    kind: str  # "modify", "create", or "delete"
    hunks: list[tuple[int, list[str]]]


def _strip_diff_path(raw: str, prefix: str) -> str:
    path = raw.strip().split("\t", 1)[0]
    if path == "/dev/null":
        return "/dev/null"
    if not path.startswith(prefix):
        raise ValueError(f"Expected {prefix}<path> or /dev/null header, got {path!r}")
    return path[len(prefix) :]


def _validate_rel_path(rel_path: str) -> str:
    parts = Path(rel_path).parts
    if not parts or parts[0] not in ALLOWED_ROOTS:
        raise ValueError(
            f"Refusing to patch path outside {ALLOWED_ROOTS}: {rel_path!r}"
        )
    if any(part in ("", ".", "..") for part in parts) or Path(rel_path).is_absolute():
        raise ValueError(f"Unsafe relative path in patch: {rel_path!r}")
    return parts[0]


def parse_unified_diff(patch_text: str) -> list[FileDiff]:
    """Parse a git-formatted unified diff into FileDiff records."""
    files: list[FileDiff] = []
    lines = patch_text.splitlines(keepends=True)
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if not line.startswith("--- "):
            idx += 1
            continue
        if idx + 1 >= len(lines) or not lines[idx + 1].startswith("+++ "):
            raise ValueError(f"Malformed diff header near line {idx + 1}: {line!r}")

        old_path = _strip_diff_path(lines[idx][4:], "a/")
        new_path = _strip_diff_path(lines[idx + 1][4:], "b/")
        idx += 2

        if old_path == "/dev/null" and new_path != "/dev/null":
            kind = "create"
            rel_path = new_path
        elif new_path == "/dev/null" and old_path != "/dev/null":
            kind = "delete"
            rel_path = old_path
        elif old_path != "/dev/null" and new_path != "/dev/null":
            if old_path != new_path:
                raise ValueError(
                    f"Unsupported rename diff {old_path!r} -> {new_path!r}"
                )
            kind = "modify"
            rel_path = new_path
        else:
            raise ValueError("Malformed diff header with both paths /dev/null")

        hunks: list[tuple[int, list[str]]] = []
        while idx < len(lines):
            if lines[idx].startswith(("diff --git ", "--- ")):
                break
            match = HUNK_HEADER_RE.match(lines[idx])
            if not match:
                if lines[idx].startswith(
                    ("-- ", "index ", "new file ", "deleted file ", "old mode ", "new mode ")
                ):
                    break
                idx += 1
                continue
            old_start = int(match.group(1))
            old_count = int(match.group(2)) if match.group(2) is not None else 1
            new_count = int(match.group(4)) if match.group(4) is not None else 1
            idx += 1

            hunk_lines: list[str] = []
            seen_old = 0
            seen_new = 0
            while idx < len(lines) and (seen_old < old_count or seen_new < new_count):
                hline = lines[idx]
                if hline.startswith(" "):
                    seen_old += 1
                    seen_new += 1
                elif hline.startswith("-"):
                    seen_old += 1
                elif hline.startswith("+"):
                    seen_new += 1
                elif hline.startswith("\\ No newline at end of file"):
                    if not hunk_lines:
                        raise ValueError(
                            f"Unexpected no-newline marker at start of hunk for {rel_path}"
                        )
                    hunk_lines[-1] = hunk_lines[-1].rstrip("\r\n")
                    idx += 1
                    continue
                else:
                    raise ValueError(
                        f"Unexpected line inside hunk for {rel_path} at line {idx + 1}: {hline!r}"
                    )
                hunk_lines.append(hline)
                idx += 1

            # Handle trailing `\ No newline at end of file` right after the final hunk line.
            if idx < len(lines) and lines[idx].startswith("\\ No newline at end of file"):
                if not hunk_lines:
                    raise ValueError(
                        f"Unexpected no-newline marker in empty hunk for {rel_path}"
                    )
                hunk_lines[-1] = hunk_lines[-1].rstrip("\r\n")
                idx += 1

            if seen_old != old_count or seen_new != new_count:
                raise ValueError(
                    f"Incomplete hunk for {rel_path}: expected (-{old_count}, +{new_count}), "
                    f"got (-{seen_old}, +{seen_new})"
                )
            hunks.append((old_start, hunk_lines))

        if not hunks:
            raise ValueError(f"No hunks found for {rel_path}")
        files.append(FileDiff(rel_path=rel_path, kind=kind, hunks=hunks))

    if not files:
        raise ValueError("Patch contains no file diffs")
    return files


def apply_hunks_to_text(
    rel_path: str, original: str, hunks: list[tuple[int, list[str]]]
) -> str:
    """Apply parsed hunks to `original` using strict exact-line matching."""
    src_lines = original.splitlines(keepends=True)
    out_lines: list[str] = []
    cursor = 0

    for old_start, hunk_lines in hunks:
        expected_old = [line[1:] for line in hunk_lines if line[0] in (" ", "-")]
        replacement_new = [line[1:] for line in hunk_lines if line[0] in (" ", "+")]
        hint = max(cursor, old_start - 1)

        if not expected_old:
            if old_start == 0 and not src_lines:
                out_lines.extend(replacement_new)
                continue
            raise ValueError(
                f"Empty context/removal hunk for non-empty file {rel_path}:{old_start}"
            )

        # Search nearest exact match at or after cursor (allowing line-number offset only,
        # never fuzzy context mismatch).
        window = len(expected_old)
        candidates = [
            pos
            for pos in range(cursor, len(src_lines) - window + 1)
            if src_lines[pos : pos + window] == expected_old
        ]
        if not candidates:
            raise ValueError(
                f"Failed to match hunk at {rel_path}:{old_start} "
                f"(first expected line: {expected_old[0]!r})"
            )
        match_pos = min(candidates, key=lambda pos: abs(pos - hint))
        best_dist = abs(match_pos - hint)
        if sum(1 for pos in candidates if abs(pos - hint) == best_dist) > 1:
            raise ValueError(f"Ambiguous hunk match at {rel_path}:{old_start}")

        out_lines.extend(src_lines[cursor:match_pos])
        out_lines.extend(replacement_new)
        cursor = match_pos + window

    out_lines.extend(src_lines[cursor:])
    return "".join(out_lines)


def _resolve_package_parents(
    explicit_roots: dict[str, Path] | None = None,
) -> dict[str, Path]:
    parents: dict[str, Path] = {}
    if explicit_roots:
        for name, parent in explicit_roots.items():
            if name not in ALLOWED_ROOTS:
                raise ValueError(f"Unsupported package root {name!r}")
            parents[name] = parent
    for name in ALLOWED_ROOTS:
        if name in parents:
            continue
        spec = importlib.util.find_spec(name)
        if spec is not None and spec.submodule_search_locations:
            parents[name] = Path(next(iter(spec.submodule_search_locations))).parent
    return parents


def apply_patch_file(
    package_roots: Path | dict[str, Path], patch_path: Path
) -> list[Path]:
    """Apply one patch file atomically under `package_roots`.

    `package_roots` may be a single parent directory (containing `vllm/` and/or
    `flashinfer/`) or a `{root_name: parent_dir}` mapping.
    """
    if isinstance(package_roots, Path):
        root_map = {name: package_roots for name in ALLOWED_ROOTS}
    else:
        root_map = package_roots

    patch_text = patch_path.read_text(encoding="utf-8")
    file_diffs = parse_unified_diff(patch_text)
    pending_writes: list[tuple[Path, str]] = []
    pending_deletes: list[Path] = []

    for diff in file_diffs:
        root_name = _validate_rel_path(diff.rel_path)
        parent = root_map.get(root_name)
        if parent is None:
            raise ValueError(
                f"Package {root_name!r} is not installed/configured for {diff.rel_path!r}"
            )
        target = parent / diff.rel_path

        if diff.kind == "create":
            if target.exists():
                raise ValueError(f"Refusing to overwrite existing file: {target}")
            if len(diff.hunks) != 1 or diff.hunks[0][0] != 0:
                raise ValueError(
                    f"New file diff for {diff.rel_path!r} must have a single @@ -0,0 +1,N @@ hunk"
                )
            if any(not line.startswith("+") for line in diff.hunks[0][1]):
                raise ValueError(
                    f"New file diff for {diff.rel_path!r} contains non-addition lines"
                )
            patched = "".join(line[1:] for line in diff.hunks[0][1])
            if target.suffix == ".py":
                try:
                    ast.parse(patched, filename=diff.rel_path)
                except SyntaxError as exc:
                    raise ValueError(
                        f"New file {diff.rel_path} has invalid syntax: {exc}"
                    ) from exc
            pending_writes.append((target, patched))
        elif diff.kind == "delete":
            if not target.is_file():
                raise ValueError(f"Expected target file to delete not found: {target}")
            original = target.read_text(encoding="utf-8")
            remainder = apply_hunks_to_text(diff.rel_path, original, diff.hunks)
            if remainder != "":
                raise ValueError(
                    f"Delete diff for {diff.rel_path!r} did not remove entire file"
                )
            pending_deletes.append(target)
        else:
            if not target.is_file():
                raise ValueError(f"Expected target file not found: {target}")
            original = target.read_text(encoding="utf-8")
            patched = apply_hunks_to_text(diff.rel_path, original, diff.hunks)
            if target.suffix == ".py":
                try:
                    ast.parse(patched, filename=diff.rel_path)
                except SyntaxError as exc:
                    raise ValueError(
                        f"Patched {diff.rel_path} has invalid syntax: {exc}"
                    ) from exc
            pending_writes.append((target, patched))

    touched: list[Path] = []
    for target, patched in pending_writes:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(patched, encoding="utf-8")
        touched.append(target)
    for target in pending_deletes:
        target.unlink()
        touched.append(target)
    return touched


def recompile_packages(package_dirs: list[Path]) -> None:
    """Purge stale __pycache__ and emit unchecked-hash bytecode for read-only images."""
    for pkg_dir in package_dirs:
        if not pkg_dir.is_dir():
            continue
        for cache_dir in pkg_dir.rglob("__pycache__"):
            if cache_dir.is_dir():
                shutil.rmtree(cache_dir)
        ok = compileall.compile_dir(
            str(pkg_dir),
            quiet=1,
            invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH,
        )
        if not ok:
            raise ValueError(f"Bytecode compilation failed under {pkg_dir}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Strictly apply unified-diff patches to installed vllm/flashinfer packages."
    )
    parser.add_argument(
        "--package-root",
        action="append",
        default=[],
        metavar="NAME=PARENT_DIR",
        help="Override parent directory for a package root (e.g. vllm=/path/to/repo).",
    )
    parser.add_argument(
        "--recompile",
        action="store_true",
        help="Purge __pycache__ and compile unchecked-hash bytecode for touched packages.",
    )
    parser.add_argument("patches", nargs="+", help="Patch files to apply in order.")
    args = parser.parse_args(argv)

    explicit: dict[str, Path] = {}
    for item in args.package_root:
        if "=" not in item:
            raise SystemExit(f"Invalid --package-root {item!r}; expected NAME=PARENT_DIR")
        name, raw_dir = item.split("=", 1)
        explicit[name] = Path(raw_dir)

    root_map = _resolve_package_parents(explicit)
    if not root_map:
        raise SystemExit("Neither vllm nor flashinfer is importable by this interpreter")

    touched_pkg_dirs: list[Path] = []
    seen_pkg_dirs: set[Path] = set()

    for raw in args.patches:
        patch_path = Path(raw)
        try:
            written = apply_patch_file(root_map, patch_path)
        except (OSError, ValueError) as error:
            raise SystemExit(f"{patch_path.name}: {error}") from error
        for path in written:
            for name, parent in root_map.items():
                pkg_dir = parent / name
                if pkg_dir in path.parents and pkg_dir not in seen_pkg_dirs:
                    seen_pkg_dirs.add(pkg_dir)
                    touched_pkg_dirs.append(pkg_dir)
        print(f"Applied {patch_path.name} ({len(written)} files)")

    if args.recompile and touched_pkg_dirs:
        try:
            recompile_packages(touched_pkg_dirs)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        print(f"Recompiled bytecode for {len(touched_pkg_dirs)} package(s)")


if __name__ == "__main__":
    main()
