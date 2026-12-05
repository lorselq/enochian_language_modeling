"""Package-local manifest and future cache paths."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .models import DigitalArtifact, HistoricalSource


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parents[2]
SOURCE_MANIFEST_PATH = PACKAGE_ROOT / "config" / "sources.yml"
CACHE_ROOT = PROJECT_ROOT / ".cache" / "lexical_echoes"
RUNS_ROOT = PROJECT_ROOT / "runs" / "lexical_echoes"


def _version_slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def artifact_cache_path(source: HistoricalSource, artifact: DigitalArtifact) -> Path:
    """Return an artifact's eventual cache path without creating it."""

    identity_parts: list[str] = []
    if artifact.upstream_version:
        identity_parts.append("version-" + _version_slug(artifact.upstream_version))
    if artifact.checksum:
        algorithm, digest = artifact.checksum.split(":", 1)
        identity_parts.append(f"{algorithm}-{digest}")
    identity = "--".join(identity_parts) if identity_parts else "unversioned"
    return (
        CACHE_ROOT
        / "sources"
        / source.source_id
        / artifact.artifact_id
        / identity
        / artifact.artifact_name
    )


def raw_dataset_path(source: HistoricalSource, artifact: DigitalArtifact) -> Path:
    """Return the derived raw-entry JSONL path without creating it."""

    if artifact.checksum is None:
        raise ValueError("artifact checksum is required for derived dataset identity")
    algorithm, digest = artifact.checksum.split(":", 1)
    return (
        CACHE_ROOT
        / "datasets"
        / source.source_id
        / artifact.artifact_id
        / f"{algorithm}-{digest}"
        / f"importer-v{_version_slug(artifact.importer_version)}"
        / "raw_entries.jsonl"
    )


def reconciliation_report_path(
    source: HistoricalSource,
    primary_artifact: DigitalArtifact,
    secondary_artifact: DigitalArtifact,
    reconciliation_version: str,
) -> Path:
    """Return the TCP/LEME reconciliation path without creating it."""

    if primary_artifact.checksum is None or secondary_artifact.checksum is None:
        raise ValueError("both artifact checksums are required for reconciliation identity")
    primary_digest = primary_artifact.checksum.split(":", 1)[1]
    secondary_digest = secondary_artifact.checksum.split(":", 1)[1]
    return (
        CACHE_ROOT
        / "reconciliations"
        / source.source_id
        / f"{primary_artifact.artifact_id}-sha256-{primary_digest}"
        / f"{secondary_artifact.artifact_id}-sha256-{secondary_digest}"
        / f"reconciliation-v{_version_slug(reconciliation_version)}"
        / "reconciliation.json"
    )


def canonical_snapshot_path(sha256: str) -> Path:
    return (
        CACHE_ROOT
        / "datasets"
        / "enochian_canonical"
        / f"sha256-{sha256}"
        / "canonical_entries.jsonl"
    )


def external_lexeme_dataset_path(sha256: str) -> Path:
    return (
        CACHE_ROOT
        / "datasets"
        / "patten_external_v0"
        / f"sha256-{sha256}"
        / "external_lexemes.jsonl"
    )


def multisource_population_path(
    source_id: str, sha256: str, *, compressed: bool = False
) -> Path:
    return (
        CACHE_ROOT
        / "datasets"
        / "multisource_v1"
        / source_id
        / f"sha256-{sha256}"
        / ("comparison_forms.jsonl.gz" if compressed else "comparison_forms.jsonl")
    )


__all__ = [
    "CACHE_ROOT",
    "PACKAGE_ROOT",
    "PROJECT_ROOT",
    "RUNS_ROOT",
    "SOURCE_MANIFEST_PATH",
    "artifact_cache_path",
    "canonical_snapshot_path",
    "external_lexeme_dataset_path",
    "multisource_population_path",
    "raw_dataset_path",
    "reconciliation_report_path",
]
