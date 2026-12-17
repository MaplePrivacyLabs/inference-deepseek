#!/usr/bin/env python3
"""Pin Modelwrap MPK, GHCR image digest, and GitHub provenance into tinfoil-config.json."""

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
    mpk: str | None = None,
    image_digest: str | None = None,
    provenance_repository_id: str | None = None,
    provenance_workflow: str | None = None,
    provenance_ref: str | None = None,
    provenance_commit: str | None = None,
    clear_provenance: bool = False,
    allow_placeholders: bool = False,
    emit_canonical: Path | None = None,
) -> str:
    doc = check_config.load_json_config(config_path.read_text(encoding="utf-8"))

    if mpk is not None:
        match = check_config.MPK_RE.fullmatch(mpk)
        if match is None:
            raise ValueError(f"--mpk must match <64-hex>_<bytes>_<uuid>, got {mpk!r}")
        mpk_hash = match.group("hash")
        doc["models"][0]["mpk"] = mpk
        doc["containers"][0]["command"][0] = f"/tinfoil/mpk/mpk-{mpk_hash}"

    if image_digest is not None:
        if not image_digest.startswith("sha256:") or len(image_digest) != 71:
            raise ValueError(f"--image-digest must be sha256:<64-hex>, got {image_digest!r}")
        doc["containers"][0]["image"] = f"{check_config.IMAGE}@{image_digest}"

    if clear_provenance:
        doc["containers"][0].pop("provenance", None)
    elif any((provenance_repository_id, provenance_workflow, provenance_ref, provenance_commit)):
        if not all((provenance_repository_id, provenance_workflow, provenance_ref, provenance_commit)):
            raise ValueError(
                "All four of --provenance-repository-id, --provenance-workflow, "
                "--provenance-ref, and --provenance-commit must be provided together"
            )
        doc["containers"][0]["provenance"] = {
            "github": {
                "repository": check_config.GITHUB_REPOSITORY,
                "repository_id": provenance_repository_id,
                "workflow": provenance_workflow,
                "ref": provenance_ref,
                "commit": provenance_commit,
            }
        }
        doc["security"]["include-config-in-attestation"] = True

    rendered = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
    validated = check_config.check(
        rendered,
        allow_placeholders=allow_placeholders,
        require_pinned_image=(image_digest is not None and not allow_placeholders),
        require_provenance=(provenance_commit is not None),
    )
    config_path.write_text(rendered, encoding="utf-8")
    if emit_canonical is not None:
        emit_canonical.write_bytes(check_config.canonicalize(validated))
    return check_config.canonical_digest(validated)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Pin Modelwrap MPK, GHCR digest, and GitHub provenance into tinfoil-config.json."
    )
    parser.add_argument("--mpk", default=None)
    parser.add_argument("--image-digest", default=None)
    parser.add_argument("--provenance-repository-id", default=None)
    parser.add_argument("--provenance-workflow", default=None)
    parser.add_argument("--provenance-ref", default=None)
    parser.add_argument("--provenance-commit", default=None)
    parser.add_argument("--clear-provenance", action="store_true")
    parser.add_argument("--allow-placeholders", action="store_true")
    parser.add_argument("--emit-canonical", type=Path, default=None)
    parser.add_argument("config", nargs="?", type=Path, default=ROOT / "tinfoil-config.json")
    args = parser.parse_args(argv)

    digest = pin_config(
        args.config,
        mpk=args.mpk,
        image_digest=args.image_digest,
        provenance_repository_id=args.provenance_repository_id,
        provenance_workflow=args.provenance_workflow,
        provenance_ref=args.provenance_ref,
        provenance_commit=args.provenance_commit,
        clear_provenance=args.clear_provenance,
        allow_placeholders=args.allow_placeholders,
        emit_canonical=args.emit_canonical,
    )
    print(f"Pinned {args.config} -> {digest}")


if __name__ == "__main__":
    main()
