"""Immutable source-manifest records and validation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from urllib.parse import urlparse


_STABLE_ID_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")
_CHECKSUM_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class FormClassification(StrEnum):
    LEMMA = "lemma"
    SURFACE_FORM = "surface_form"
    MIXED = "mixed"
    UNKNOWN = "unknown"


class CompetenceClassification(StrEnum):
    DOCUMENTED_COMPETENCE = "documented_competence"
    NO_EVIDENCE = "no_evidence"
    UNKNOWN = "unknown"
    NOT_APPLICABLE = "not_applicable"


class ExposureClassification(StrEnum):
    DOCUMENTED_STUDY = "documented_study"
    DOCUMENTED_DIRECT_EXPOSURE = "documented_direct_exposure"
    STRONG_CONTEXTUAL_EXPOSURE = "strong_contextual_exposure"
    PLAUSIBLE_EXPOSURE = "plausible_exposure"
    NO_EVIDENCE = "no_evidence"
    UNKNOWN = "unknown"
    NOT_APPLICABLE = "not_applicable"


class EvidenceTier(StrEnum):
    TIER_1 = "tier_1"
    TIER_2 = "tier_2"
    TIER_3 = "tier_3"
    NEGATIVE_CONTROL = "negative_control"


class SourceRole(StrEnum):
    HISTORICALLY_PROXIMATE = "historically_proximate"
    HISTORICALLY_PLAUSIBLE = "historically_plausible"
    TEXTUAL_TRADITION_PROXY = "textual_tradition_proxy"
    BROAD_LANGUAGE_PROXY = "broad_language_proxy"


class ArtifactFormat(StrEnum):
    TEI_XML = "tei_xml"
    PLAIN_TEXT = "plain_text"
    XML = "xml"
    JSON = "json"
    CSV = "csv"
    ZIP = "zip"
    OTHER = "other"
    UNKNOWN = "unknown"


class AccessMethod(StrEnum):
    DIRECT_DOWNLOAD = "direct_download"
    REPOSITORY_CHECKOUT = "repository_checkout"
    MANUAL_ACQUISITION = "manual_acquisition"
    LOCAL_FILE = "local_file"
    UNKNOWN = "unknown"


def _require_nonempty(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _validate_optional_text(value: str | None, field_name: str) -> None:
    if value is not None:
        _require_nonempty(value, field_name)


def _require_year(value: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer year")


@dataclass(frozen=True, slots=True)
class HistoricalPeriod:
    label: str
    start_year: int
    end_year: int

    def __post_init__(self) -> None:
        _require_nonempty(self.label, "period label")
        _require_year(self.start_year, "period start_year")
        _require_year(self.end_year, "period end_year")
        if self.start_year > self.end_year:
            raise ValueError("period start_year must not exceed end_year")


@dataclass(frozen=True, slots=True)
class SourceDating:
    exact_year: int | None
    period: HistoricalPeriod | None

    def __post_init__(self) -> None:
        if (self.exact_year is None) == (self.period is None):
            raise ValueError("dating must define exactly one of exact_year or period")
        if self.exact_year is not None:
            _require_year(self.exact_year, "exact_year")


@dataclass(frozen=True, slots=True)
class HistoricalIdentifier:
    scheme: str
    value: str

    def __post_init__(self) -> None:
        if not _STABLE_ID_RE.fullmatch(self.scheme):
            raise ValueError("identifier scheme must be a lower-snake-case identifier")
        _require_nonempty(self.value, "identifier value")


@dataclass(frozen=True, slots=True)
class SourceMetadata:
    title: str
    author: str | None
    source_category: str
    language: str
    language_variety: str | None
    dating: SourceDating
    identifiers: tuple[HistoricalIdentifier, ...]
    form_classification: FormClassification
    orthography_notes: str | None

    def __post_init__(self) -> None:
        for field_name in (
            "title",
            "source_category",
            "language",
        ):
            _require_nonempty(getattr(self, field_name), field_name)

        for field_name in (
            "author",
            "language_variety",
            "orthography_notes",
        ):
            _validate_optional_text(getattr(self, field_name), field_name)

        schemes = [identifier.scheme for identifier in self.identifiers]
        if len(set(schemes)) != len(schemes):
            raise ValueError("historical identifier schemes must not be duplicated")


@dataclass(frozen=True, slots=True)
class DigitalArtifact:
    artifact_id: str
    label: str
    provider: str
    artifact_format: ArtifactFormat
    artifact_url: str | None
    license: str | None
    upstream_version: str | None
    artifact_name: str
    checksum: str | None
    primary_for_import: bool
    access_method: AccessMethod
    importer_version: str
    notes: str | None

    def __post_init__(self) -> None:
        if not _STABLE_ID_RE.fullmatch(self.artifact_id):
            raise ValueError("artifact_id must be a stable lower-snake-case identifier")
        for field_name in ("label", "provider", "artifact_name", "importer_version"):
            _require_nonempty(getattr(self, field_name), field_name)
        for field_name in ("license", "upstream_version", "notes"):
            _validate_optional_text(getattr(self, field_name), field_name)

        if self.artifact_url is not None:
            parsed = urlparse(self.artifact_url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError("artifact_url must be an HTTP(S) URL when present")
        if (
            self.access_method
            in {AccessMethod.DIRECT_DOWNLOAD, AccessMethod.REPOSITORY_CHECKOUT}
            and self.artifact_url is None
        ):
            raise ValueError(
                f"artifact_url is required for access_method {self.access_method.value}"
            )

        artifact = self.artifact_name.strip()
        if (
            artifact != self.artifact_name
            or artifact in {".", ".."}
            or Path(artifact).name != artifact
            or "\\" in artifact
        ):
            raise ValueError("artifact_name must be a path-safe filename")

        if self.checksum is not None and not _CHECKSUM_RE.fullmatch(self.checksum):
            raise ValueError("checksum must have the form sha256:<64 lowercase hex digits>")

        if not _VERSION_RE.fullmatch(self.importer_version):
            raise ValueError(
                "importer_version must contain only letters, digits, dots, underscores, or hyphens"
            )
        if not isinstance(self.primary_for_import, bool):
            raise ValueError("primary_for_import must be a boolean")


@dataclass(frozen=True, slots=True)
class RawGap:
    order: int
    reason: str | None
    extent: str | None
    responsibility: str | None
    description: str | None
    attributes: tuple[tuple[str, str], ...]
    raw_xml: str


@dataclass(frozen=True, slots=True)
class RawInlineMarkup:
    order: int
    tag: str
    attributes: tuple[tuple[str, str], ...]
    raw_xml: str


@dataclass(frozen=True, slots=True)
class RawSourceEntry:
    source_id: str
    artifact_id: str
    source_order: int
    structural_locator: str
    page_number: str | None
    page_facs: str | None
    raw_headword: str | None
    headword_has_text: bool
    raw_head_xml: str | None
    raw_entry_xml: str
    gaps: tuple[RawGap, ...]
    inline_markup: tuple[RawInlineMarkup, ...]
    unexpected_inline_tags: tuple[str, ...]

    def __post_init__(self) -> None:
        if isinstance(self.source_order, bool) or self.source_order < 1:
            raise ValueError("source_order must be a positive integer")
        for field_name in ("source_id", "artifact_id", "structural_locator", "raw_entry_xml"):
            _require_nonempty(getattr(self, field_name), field_name)


@dataclass(frozen=True, slots=True)
class DictionarySense:
    definition: str
    confidence: float


@dataclass(frozen=True, slots=True)
class DictionaryAlternate:
    value: str
    confidence: float


@dataclass(frozen=True, slots=True)
class CanonicalLexeme:
    canonical_id: str
    canonical_form: str
    senses: tuple[DictionarySense, ...]
    alternates: tuple[DictionaryAlternate, ...]


@dataclass(frozen=True, slots=True)
class LEMECorrespondence:
    source_order: int
    structural_locator: str
    raw_headword: str
    reconciliation_status: str
    reconciliation_method: str


@dataclass(frozen=True, slots=True)
class ExternalLexeme:
    external_lexeme_id: str
    source_id: str
    artifact_id: str
    raw_source_order: int
    raw_source_locator: str
    source_headword: str
    source_form: str
    segment_index: int
    segment_count: int
    segmentation_rule: str
    segmentation_version: str
    page_number: str | None
    page_facs: str | None
    leme_correspondences: tuple[LEMECorrespondence, ...]
    legibility_status: str
    eligibility_status: str


@dataclass(frozen=True, slots=True)
class RepresentationDerivation:
    rule_source: str
    rule_kind: str
    confidence: str
    direction: str
    start_index: int
    canonical: str | None = None
    alternate: str | None = None
    from_form: str | None = None
    to_form: str | None = None
    applications: int = 1


@dataclass(frozen=True, slots=True)
class EnochianRepresentation:
    canonical_id: str
    canonical_form: str
    representation_form: str
    representation_type: str
    derivations: tuple[RepresentationDerivation, ...]


@dataclass(frozen=True, slots=True)
class ExternalSourceRecord:
    """One source-defined raw form, with occurrence provenance, before views."""

    source_record_id: str
    source_id: str
    artifact_id: str
    form_kind: str
    raw_form: str
    language: str
    script: str
    locators: tuple[str, ...]
    document_ids: tuple[str, ...]
    contexts: tuple[str, ...]
    token_frequency: int = 1
    document_frequency: int = 1
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        for field_name in (
            "source_record_id",
            "source_id",
            "artifact_id",
            "form_kind",
            "raw_form",
            "language",
            "script",
        ):
            _require_nonempty(getattr(self, field_name), field_name)
        if not self.locators or not self.document_ids:
            raise ValueError("source records require locators and document IDs")
        if self.token_frequency < 1 or self.document_frequency < 1:
            raise ValueError("source-record frequencies must be positive")
        if self.document_frequency != len(set(self.document_ids)):
            raise ValueError("document_frequency must equal unique document IDs")


@dataclass(frozen=True, slots=True)
class ExternalComparisonForm:
    """A deduplicated comparison view with complete source-record provenance."""

    comparison_form_id: str
    source_id: str
    form_kind: str
    language: str
    script: str
    view_id: str
    view_version: str
    transformation_method: str
    comparison_form: str
    raw_forms: tuple[str, ...]
    native_forms: tuple[str, ...]
    source_record_ids: tuple[str, ...]
    locators: tuple[str, ...]
    contexts: tuple[str, ...]
    token_frequency: int
    document_frequency: int
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        for field_name in (
            "comparison_form_id",
            "source_id",
            "form_kind",
            "language",
            "script",
            "view_id",
            "view_version",
            "transformation_method",
            "comparison_form",
        ):
            _require_nonempty(getattr(self, field_name), field_name)
        if not self.raw_forms or not self.source_record_ids or not self.locators:
            raise ValueError("comparison forms require raw-form and source provenance")
        if self.token_frequency < 1 or self.document_frequency < 1:
            raise ValueError("comparison-form frequencies must be positive")


@dataclass(frozen=True, slots=True)
class PersonHistoricalEvidence:
    competence: CompetenceClassification
    exposure: tuple[ExposureClassification, ...]
    evidence_basis: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.exposure:
            raise ValueError("exposure must contain at least one classification")
        if len(set(self.exposure)) != len(self.exposure):
            raise ValueError("exposure classifications must not be duplicated")
        singleton_values = {
            ExposureClassification.NO_EVIDENCE,
            ExposureClassification.UNKNOWN,
            ExposureClassification.NOT_APPLICABLE,
        }
        if singleton_values.intersection(self.exposure) and len(self.exposure) != 1:
            raise ValueError(
                "no_evidence, unknown, and not_applicable exposure values must appear alone"
            )
        for item in self.evidence_basis:
            _require_nonempty(item, "evidence_basis item")


@dataclass(frozen=True, slots=True)
class HistoricalEvidence:
    dee: PersonHistoricalEvidence
    kelley: PersonHistoricalEvidence


@dataclass(frozen=True, slots=True)
class ExperimentalDesign:
    evidence_tier: EvidenceTier
    source_role: SourceRole
    rationale: str

    def __post_init__(self) -> None:
        _require_nonempty(self.rationale, "experimental rationale")


@dataclass(frozen=True, slots=True)
class HistoricalSource:
    source_id: str
    source_metadata: SourceMetadata
    historical_evidence: HistoricalEvidence
    experimental_design: ExperimentalDesign
    artifacts: tuple[DigitalArtifact, ...]

    def __post_init__(self) -> None:
        if not _STABLE_ID_RE.fullmatch(self.source_id):
            raise ValueError(
                "source_id must be a stable lower-snake-case identifier"
            )
        if not self.artifacts:
            raise ValueError("artifacts must contain at least one digital artifact")
        artifact_ids = [artifact.artifact_id for artifact in self.artifacts]
        duplicates = sorted(
            artifact_id
            for artifact_id in set(artifact_ids)
            if artifact_ids.count(artifact_id) > 1
        )
        if duplicates:
            raise ValueError("duplicate artifact ID(s): " + ", ".join(duplicates))
        primary_count = sum(artifact.primary_for_import for artifact in self.artifacts)
        if primary_count != 1:
            raise ValueError(
                "source must define exactly one primary_for_import artifact; "
                f"found {primary_count}"
            )


@dataclass(frozen=True, slots=True)
class SourceManifest:
    schema_version: int
    sources: tuple[HistoricalSource, ...]

    def __post_init__(self) -> None:
        if isinstance(self.schema_version, bool) or self.schema_version != 1:
            raise ValueError(
                f"unsupported source manifest schema_version: {self.schema_version!r}"
            )
        source_ids = [source.source_id for source in self.sources]
        duplicates = sorted(
            source_id for source_id in set(source_ids) if source_ids.count(source_id) > 1
        )
        if duplicates:
            raise ValueError("duplicate source ID(s): " + ", ".join(duplicates))


__all__ = [
    "AccessMethod",
    "ArtifactFormat",
    "CompetenceClassification",
    "CanonicalLexeme",
    "DictionaryAlternate",
    "DictionarySense",
    "DigitalArtifact",
    "EvidenceTier",
    "ExperimentalDesign",
    "ExternalLexeme",
    "ExternalComparisonForm",
    "ExternalSourceRecord",
    "ExposureClassification",
    "FormClassification",
    "HistoricalEvidence",
    "HistoricalIdentifier",
    "HistoricalPeriod",
    "HistoricalSource",
    "LEMECorrespondence",
    "PersonHistoricalEvidence",
    "RawGap",
    "RawInlineMarkup",
    "RawSourceEntry",
    "RepresentationDerivation",
    "EnochianRepresentation",
    "SourceDating",
    "SourceManifest",
    "SourceMetadata",
    "SourceRole",
]
