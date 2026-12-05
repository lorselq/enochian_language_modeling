"""Load and query tracked external-source metadata."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypeVar

import yaml

from .config import SOURCE_MANIFEST_PATH
from .models import (
    AccessMethod,
    ArtifactFormat,
    CompetenceClassification,
    DigitalArtifact,
    EvidenceTier,
    ExperimentalDesign,
    ExposureClassification,
    FormClassification,
    HistoricalEvidence,
    HistoricalIdentifier,
    HistoricalPeriod,
    HistoricalSource,
    PersonHistoricalEvidence,
    SourceDating,
    SourceManifest,
    SourceMetadata,
    SourceRole,
)


class ManifestValidationError(ValueError):
    """Report a manifest validation failure with its data path."""


EnumT = TypeVar("EnumT")


def _exact_mapping(
    value: object,
    keys: set[str],
    path: str,
) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ManifestValidationError(f"{path} must be a mapping")
    actual = {str(key) for key in value}
    missing = sorted(keys - actual)
    unknown = sorted(actual - keys)
    if missing:
        raise ManifestValidationError(f"{path} is missing required field(s): {', '.join(missing)}")
    if unknown:
        raise ManifestValidationError(f"{path} has unknown field(s): {', '.join(unknown)}")
    return value


def _enum(enum_type: type[EnumT], value: object, path: str) -> EnumT:
    try:
        return enum_type(value)  # type: ignore[call-arg]
    except (TypeError, ValueError) as error:
        allowed = ", ".join(item.value for item in enum_type)  # type: ignore[attr-defined]
        raise ManifestValidationError(
            f"{path} must be one of: {allowed}; got {value!r}"
        ) from error


def _optional_text(value: object, path: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ManifestValidationError(f"{path} must be a string or null")
    return value


def _required_text(value: object, path: str) -> str:
    if not isinstance(value, str):
        raise ManifestValidationError(f"{path} must be a string")
    return value


def _parse_period(value: object, path: str) -> HistoricalPeriod | None:
    if value is None:
        return None
    data = _exact_mapping(value, {"label", "start_year", "end_year"}, path)
    try:
        return HistoricalPeriod(
            label=_required_text(data["label"], f"{path}.label"),
            start_year=data["start_year"],  # type: ignore[arg-type]
            end_year=data["end_year"],  # type: ignore[arg-type]
        )
    except ValueError as error:
        raise ManifestValidationError(f"{path}: {error}") from error


def _parse_dating(value: object, path: str) -> SourceDating:
    data = _exact_mapping(value, {"exact_year", "period"}, path)
    try:
        return SourceDating(
            exact_year=data["exact_year"],  # type: ignore[arg-type]
            period=_parse_period(data["period"], f"{path}.period"),
        )
    except ValueError as error:
        raise ManifestValidationError(f"{path}: {error}") from error


def _parse_source_metadata(value: object, path: str) -> SourceMetadata:
    keys = {
        "title",
        "author",
        "source_category",
        "language",
        "language_variety",
        "dating",
        "identifiers",
        "form_classification",
        "orthography_notes",
    }
    data = _exact_mapping(value, keys, path)
    identifiers = data["identifiers"]
    if not isinstance(identifiers, Mapping):
        raise ManifestValidationError(f"{path}.identifiers must be a mapping")
    try:
        return SourceMetadata(
            title=_required_text(data["title"], f"{path}.title"),
            author=_optional_text(data["author"], f"{path}.author"),
            source_category=_required_text(
                data["source_category"], f"{path}.source_category"
            ),
            language=_required_text(data["language"], f"{path}.language"),
            language_variety=_optional_text(
                data["language_variety"], f"{path}.language_variety"
            ),
            dating=_parse_dating(data["dating"], f"{path}.dating"),
            identifiers=tuple(
                HistoricalIdentifier(
                    scheme=_required_text(scheme, f"{path}.identifiers key"),
                    value=_required_text(value, f"{path}.identifiers.{scheme}"),
                )
                for scheme, value in identifiers.items()
            ),
            form_classification=_enum(
                FormClassification,
                data["form_classification"],
                f"{path}.form_classification",
            ),
            orthography_notes=_optional_text(
                data["orthography_notes"], f"{path}.orthography_notes"
            ),
        )
    except ValueError as error:
        raise ManifestValidationError(f"{path}: {error}") from error


def _parse_artifact(value: object, path: str) -> DigitalArtifact:
    keys = {
        "artifact_id",
        "label",
        "provider",
        "artifact_format",
        "artifact_url",
        "license",
        "upstream_version",
        "artifact_name",
        "checksum",
        "primary_for_import",
        "access_method",
        "importer_version",
        "notes",
    }
    data = _exact_mapping(value, keys, path)
    try:
        return DigitalArtifact(
            artifact_id=_required_text(data["artifact_id"], f"{path}.artifact_id"),
            label=_required_text(data["label"], f"{path}.label"),
            provider=_required_text(data["provider"], f"{path}.provider"),
            artifact_format=_enum(
                ArtifactFormat, data["artifact_format"], f"{path}.artifact_format"
            ),
            artifact_url=_optional_text(data["artifact_url"], f"{path}.artifact_url"),
            license=_optional_text(data["license"], f"{path}.license"),
            upstream_version=_optional_text(
                data["upstream_version"], f"{path}.upstream_version"
            ),
            artifact_name=_required_text(
                data["artifact_name"], f"{path}.artifact_name"
            ),
            checksum=_optional_text(data["checksum"], f"{path}.checksum"),
            primary_for_import=data["primary_for_import"],  # type: ignore[arg-type]
            access_method=_enum(
                AccessMethod, data["access_method"], f"{path}.access_method"
            ),
            importer_version=_required_text(
                data["importer_version"], f"{path}.importer_version"
            ),
            notes=_optional_text(data["notes"], f"{path}.notes"),
        )
    except ValueError as error:
        raise ManifestValidationError(f"{path}: {error}") from error


def _parse_person_evidence(
    value: object,
    path: str,
) -> PersonHistoricalEvidence:
    data = _exact_mapping(value, {"competence", "exposure", "evidence_basis"}, path)
    exposure = data["exposure"]
    basis = data["evidence_basis"]
    if isinstance(exposure, (str, bytes)) or not isinstance(exposure, Sequence):
        raise ManifestValidationError(f"{path}.exposure must be a list")
    if isinstance(basis, (str, bytes)) or not isinstance(basis, Sequence):
        raise ManifestValidationError(f"{path}.evidence_basis must be a list")
    try:
        return PersonHistoricalEvidence(
            competence=_enum(
                CompetenceClassification,
                data["competence"],
                f"{path}.competence",
            ),
            exposure=tuple(
                _enum(ExposureClassification, item, f"{path}.exposure[{index}]")
                for index, item in enumerate(exposure)
            ),
            evidence_basis=tuple(
                _required_text(item, f"{path}.evidence_basis[{index}]")
                for index, item in enumerate(basis)
            ),
        )
    except ValueError as error:
        raise ManifestValidationError(f"{path}: {error}") from error


def _parse_source(value: object, index: int) -> HistoricalSource:
    path = f"sources[{index}]"
    data = _exact_mapping(
        value,
        {
            "source_id",
            "source_metadata",
            "historical_evidence",
            "experimental_design",
            "artifacts",
        },
        path,
    )
    evidence = _exact_mapping(
        data["historical_evidence"], {"dee", "kelley"}, f"{path}.historical_evidence"
    )
    experiment = _exact_mapping(
        data["experimental_design"],
        {"evidence_tier", "source_role", "rationale"},
        f"{path}.experimental_design",
    )
    artifacts = data["artifacts"]
    if isinstance(artifacts, (str, bytes)) or not isinstance(artifacts, Sequence):
        raise ManifestValidationError(f"{path}.artifacts must be a list")
    try:
        return HistoricalSource(
            source_id=_required_text(data["source_id"], f"{path}.source_id"),
            source_metadata=_parse_source_metadata(
                data["source_metadata"], f"{path}.source_metadata"
            ),
            historical_evidence=HistoricalEvidence(
                dee=_parse_person_evidence(
                    evidence["dee"], f"{path}.historical_evidence.dee"
                ),
                kelley=_parse_person_evidence(
                    evidence["kelley"], f"{path}.historical_evidence.kelley"
                ),
            ),
            experimental_design=ExperimentalDesign(
                evidence_tier=_enum(
                    EvidenceTier,
                    experiment["evidence_tier"],
                    f"{path}.experimental_design.evidence_tier",
                ),
                source_role=_enum(
                    SourceRole,
                    experiment["source_role"],
                    f"{path}.experimental_design.source_role",
                ),
                rationale=_required_text(
                    experiment["rationale"], f"{path}.experimental_design.rationale"
                ),
            ),
            artifacts=tuple(
                _parse_artifact(artifact, f"{path}.artifacts[{artifact_index}]")
                for artifact_index, artifact in enumerate(artifacts)
            ),
        )
    except ValueError as error:
        raise ManifestValidationError(f"{path}: {error}") from error


def load_source_manifest(path: Path | None = None) -> SourceManifest:
    """Load and validate the complete tracked source manifest."""

    manifest_path = Path(path) if path is not None else SOURCE_MANIFEST_PATH
    try:
        raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ManifestValidationError(f"{manifest_path}: invalid YAML: {error}") from error

    data = _exact_mapping(raw, {"schema_version", "sources"}, "manifest")
    raw_sources = data["sources"]
    if isinstance(raw_sources, (str, bytes)) or not isinstance(raw_sources, Sequence):
        raise ManifestValidationError("manifest.sources must be a list")
    try:
        return SourceManifest(
            schema_version=data["schema_version"],  # type: ignore[arg-type]
            sources=tuple(
                _parse_source(source, index) for index, source in enumerate(raw_sources)
            ),
        )
    except ValueError as error:
        raise ManifestValidationError(f"manifest: {error}") from error


def get_source(manifest: SourceManifest, source_id: str) -> HistoricalSource:
    """Return one source by stable ID."""

    for source in manifest.sources:
        if source.source_id == source_id:
            return source
    raise LookupError(f"unknown source ID: {source_id}")


def get_artifact(source: HistoricalSource, artifact_id: str) -> DigitalArtifact:
    """Return one digital artifact by its source-local stable ID."""

    for artifact in source.artifacts:
        if artifact.artifact_id == artifact_id:
            return artifact
    raise LookupError(
        f"unknown artifact ID for source {source.source_id}: {artifact_id}"
    )


def get_primary_artifact(source: HistoricalSource) -> DigitalArtifact:
    """Return the source's validated primary import artifact."""

    return next(artifact for artifact in source.artifacts if artifact.primary_for_import)


def source_date_label(source: HistoricalSource) -> str:
    dating = source.source_metadata.dating
    if dating.exact_year is not None:
        return str(dating.exact_year)
    assert dating.period is not None
    return f"{dating.period.label} ({dating.period.start_year}–{dating.period.end_year})"


def source_to_mapping(source: HistoricalSource) -> dict[str, object]:
    """Return the manifest-shaped representation used by human-facing output."""

    dating = source.source_metadata.dating
    period: dict[str, object] | None = None
    if dating.period is not None:
        period = {
            "label": dating.period.label,
            "start_year": dating.period.start_year,
            "end_year": dating.period.end_year,
        }

    def person_mapping(person: PersonHistoricalEvidence) -> dict[str, object]:
        return {
            "competence": person.competence.value,
            "exposure": [item.value for item in person.exposure],
            "evidence_basis": list(person.evidence_basis),
        }

    metadata = source.source_metadata
    return {
        "source_id": source.source_id,
        "source_metadata": {
            "title": metadata.title,
            "author": metadata.author,
            "source_category": metadata.source_category,
            "language": metadata.language,
            "language_variety": metadata.language_variety,
            "dating": {"exact_year": dating.exact_year, "period": period},
            "identifiers": {
                identifier.scheme: identifier.value
                for identifier in metadata.identifiers
            },
            "form_classification": metadata.form_classification.value,
            "orthography_notes": metadata.orthography_notes,
        },
        "historical_evidence": {
            "dee": person_mapping(source.historical_evidence.dee),
            "kelley": person_mapping(source.historical_evidence.kelley),
        },
        "experimental_design": {
            "evidence_tier": source.experimental_design.evidence_tier.value,
            "source_role": source.experimental_design.source_role.value,
            "rationale": source.experimental_design.rationale,
        },
        "artifacts": [
            {
                "artifact_id": artifact.artifact_id,
                "label": artifact.label,
                "provider": artifact.provider,
                "artifact_format": artifact.artifact_format.value,
                "artifact_url": artifact.artifact_url,
                "license": artifact.license,
                "upstream_version": artifact.upstream_version,
                "artifact_name": artifact.artifact_name,
                "checksum": artifact.checksum,
                "primary_for_import": artifact.primary_for_import,
                "access_method": artifact.access_method.value,
                "importer_version": artifact.importer_version,
                "notes": artifact.notes,
            }
            for artifact in source.artifacts
        ],
    }


__all__ = [
    "ManifestValidationError",
    "get_artifact",
    "get_primary_artifact",
    "get_source",
    "load_source_manifest",
    "source_date_label",
    "source_to_mapping",
]
