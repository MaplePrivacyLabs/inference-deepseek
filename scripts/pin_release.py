#!/usr/bin/env python3
"""Pin Modelwrap MPK, GHCR image digest, and GitHub provenance into JSON configs.

Uses only the Python standard library. Every modified config is validated with
`check_config.check()` before writing and its RFC 8785 canonical SHA-256 digest
(matching `tinfoil container config` / SEV-SNP HOST_DATA) is reported.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import check_config  # noqa: E402


def pin_config(
    config_path: Path,
    *,
    repo: str | None = None,
    mpk: str | None = None,
    image_digest: str | None = None,
    provenance_workflow: str | None = None,
    provenance_ref: str | None = None,
    provenance_commit: str | None = None,
    clear_provenance: bool = False,
    allow_placeholders: bool = False,
    emit_canonical: Path | None = None,
) -> str:
    doc = check_config.load_json_config(config_path.read_text(encoding="utf-8"))

    if repo is not None:
        if repo not in check_config.ALLOWED_TARGET_REPOS:
            raise ValueError(
                f"--repo must be in {sorted(check_config.ALLOWED_TARGET_REPOS)}, got {repo!r}"
            )
        doc["models"][0]["repo"] = repo

    if mpk is not None:
        match = check_config.MPK_RE.fullmatch(mpk)
        if match is None:
            raise ValueError(f"--mpk must match <64-hex>_<bytes>_<uuid>, got {mpk!r}")
        mpk_hash = match.group("hash")
        doc["models"][0]["mpk"] = mpk
        cmd = doc["containers"][0]["command"]
        idx = cmd.index("--model")
        cmd[idx + 1] = f"/tinfoil/mpk/mpk-{mpk_hash}"

    if image_digest is not None:
        if not image_digest.startswith("sha256:") or len(image_digest) != 71:
            raise ValueError(f"--image-digest must be sha256:<64-hex>, got {image_digest!r}")
        doc["containers"][0]["image"] = f"{check_config.IMAGE}@{image_digest}"

    if clear_provenance:
        doc["containers"][0].pop("provenance", None)
    elif any((provenance_workflow, provenance_ref, provenance_commit)):
        if not all((provenance_workflow, provenance_ref, provenance_commit)):
            raise ValueError(
                "All three of --provenance-workflow, --provenance-ref, and "
                "--provenance-commit must be provided together"
            )
        doc["containers"][0]["provenance"] = {
            "github": {
                "repository": check_config.GITHUB_REPOSITORY,
                "repository_id": check_config.GITHUB_REPOSITORY_ID,
                "workflow": provenance_workflow,
                "ref": provenance_ref,
                "commit": provenance_commit,
            }
        }
        doc["security"]["include-config-in-attestation"] = True

    rendered = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
    variant = check_config.detect_variant(config_path)
    validated = check_config.check(
        rendered,
        allow_placeholders=allow_placeholders,
        require_pinned_image=(image_digest is not None and not allow_placeholders),
        require_provenance=(provenance_commit is not None),
        variant=variant,
    )
    config_path.write_text(rendered, encoding="utf-8")
    if emit_canonical is not None:
        emit_canonical.write_bytes(check_config.canonicalize(validated))
    return check_config.canonical_digest(validated)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Pin Modelwrap MPK, GHCR digest, and/or GitHub provenance in Tinfoil JSON configs."
    )
    parser.add_argument("--repo", default=None, help="Pinned Hugging Face repo@commit.")
    parser.add_argument("--mpk", default=None, help="Real Modelwrap <hash>_<bytes>_<uuid>.")
    parser.add_argument(
        "--image-digest", default=None, help="Published GHCR digest (sha256:<64-hex>)."
    )
    parser.add_argument("--provenance-workflow", default=None, help="Workflow filename, e.g. tinfoil-release.yml.")
    parser.add_argument("--provenance-ref", default=None, help="Exact release tag ref, e.g. refs/tags/v0.2.0.")
    parser.add_argument("--provenance-commit", default=None, help="40-char lowercase hex git commit.")
    parser.add_argument("--clear-provenance", action="store_true", help="Remove containers[0].provenance.")
    parser.add_argument(
        "--allow-placeholders",
        action="store_true",
        help="Allow remaining placeholders (e.g. pinning only MPK or only image digest).",
    )
    parser.add_argument(
        "--emit-canonical",
        type=Path,
        default=None,
        help="Write RFC 8785 canonical JSON (only when pinning a single config).",
    )
    parser.add_argument(
        "configs",
        nargs="+",
        type=Path,
        help="One or more JSON config files to update.",
    )
    args = parser.parse_args(argv)

    if args.emit_canonical is not None and len(args.configs) != 1:
        raise SystemExit("--emit-canonical requires exactly one config file")

    for cfg in args.configs:
        try:
            digest = pin_config(
                cfg,
                repo=args.repo,
                mpk=args.mpk,
                image_digest=args.image_digest,
                provenance_workflow=args.provenance_workflow,
                provenance_ref=args.provenance_ref,
                provenance_commit=args.provenance_commit,
                clear_provenance=args.clear_provenance,
                allow_placeholders=args.allow_placeholders,
                emit_canonical=args.emit_canonical,
            )
        except ValueError as err:
            raise SystemExit(f"{cfg}: {err}") from err
        print(f"Pinned {cfg} -> {digest}")


if __name__ == "__main__":
    main()
