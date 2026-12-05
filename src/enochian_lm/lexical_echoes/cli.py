"""Standalone command-line interface for lexical-echo source metadata."""

from __future__ import annotations

import argparse
import sys

import yaml

from .acquisition import (
    AcquiredArtifact,
    ArtifactVerificationError,
    fetch_artifact,
    verify_cached_artifact,
)
from .patten_tei import (
    PattenTEIError,
    audit_patten_dataset,
    extract_patten_dataset,
    format_patten_audit,
)
from .sources import (
    ManifestValidationError,
    get_primary_artifact,
    get_source,
    load_source_manifest,
    source_date_label,
    source_to_mapping,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lexical-echoes",
        description="Inspect ENLM historical lexical-source metadata",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    sources = commands.add_parser("sources", help="Inspect external lexical sources")
    source_commands = sources.add_subparsers(dest="sources_command", required=True)
    source_commands.add_parser("list", help="List configured sources")
    show = source_commands.add_parser("show", help="Show all metadata for one source")
    show.add_argument("source_id", metavar="SOURCE_ID")
    source_commands.add_parser("validate", help="Validate the complete source manifest")
    for command, help_text in (
        ("fetch", "Fetch and checksum-verify a source's primary artifact"),
        ("verify", "Verify a cached primary artifact without network access"),
        ("extract", "Extract deterministic raw entries from cached Patten TEI"),
        ("audit", "Audit cached Patten TEI and its raw-entry dataset"),
    ):
        operation = source_commands.add_parser(command, help=help_text)
        operation.add_argument("source_id", metavar="SOURCE_ID")
    return parser


def _format_acquired(action: str, acquired: AcquiredArtifact) -> str:
    return (
        f"{action}: {acquired.source_id}/{acquired.artifact_id}\n"
        f"Version: {acquired.upstream_version}\n"
        f"Path: {acquired.cache_path}\n"
        f"Byte size: {acquired.byte_size}\n"
        f"SHA-256: {acquired.sha256}\n"
    )


def execute(args: argparse.Namespace) -> int:
    manifest = load_source_manifest()
    if args.sources_command == "list":
        headers = ("ID", "YEAR/PERIOD", "CATEGORY", "TITLE")
        rows = [
            (
                source.source_id,
                source_date_label(source),
                source.source_metadata.source_category,
                source.source_metadata.title,
            )
            for source in sorted(manifest.sources, key=lambda item: item.source_id)
        ]
        widths = [
            max(len(headers[index]), *(len(row[index]) for row in rows))
            for index in range(3)
        ]
        print(
            f"{headers[0]:<{widths[0]}}  {headers[1]:<{widths[1]}}  "
            f"{headers[2]:<{widths[2]}}  {headers[3]}"
        )
        for row in rows:
            print(
                f"{row[0]:<{widths[0]}}  {row[1]:<{widths[1]}}  "
                f"{row[2]:<{widths[2]}}  {row[3]}"
            )
        return 0

    if args.sources_command == "show":
        source = get_source(manifest, args.source_id)
        print(
            yaml.safe_dump(
                source_to_mapping(source),
                sort_keys=False,
                allow_unicode=True,
            ),
            end="",
        )
        return 0

    if args.sources_command in {"fetch", "verify", "extract", "audit"}:
        source = get_source(manifest, args.source_id)
        artifact = get_primary_artifact(source)
        if args.sources_command == "fetch":
            print(_format_acquired("Fetched", fetch_artifact(source, artifact)), end="")
            return 0
        if args.sources_command == "verify":
            print(
                _format_acquired(
                    "Verified", verify_cached_artifact(source, artifact)
                ),
                end="",
            )
            return 0
        if args.sources_command == "extract":
            extracted = extract_patten_dataset(source, artifact)
            print(f"Extracted: {source.source_id}/{artifact.artifact_id}")
            print(f"Records: {extracted.record_count}")
            print(f"Path: {extracted.dataset_path}")
            print(f"Byte size: {extracted.byte_size}")
            print(f"SHA-256: {extracted.sha256}")
            return 0
        print(format_patten_audit(audit_patten_dataset(source, artifact)), end="")
        return 0

    print(
        f"Valid source manifest: {len(manifest.sources)} "
        f"{'source' if len(manifest.sources) == 1 else 'sources'} "
        f"(schema version {manifest.schema_version})."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return execute(args)
    except (
        ArtifactVerificationError,
        ManifestValidationError,
        LookupError,
        OSError,
        PattenTEIError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
