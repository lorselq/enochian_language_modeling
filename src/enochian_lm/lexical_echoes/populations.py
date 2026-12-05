"""Build deterministic experimental lexical-population snapshots."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from enochian_lm.common.config import get_config_paths
from enochian_lm.root_extraction.utils.dictionary_loader import load_dictionary
from enochian_lm.root_extraction.utils.types_lexicon import EntryRecord

from . import config
from .models import (
    CanonicalLexeme,
    DictionaryAlternate,
    DictionarySense,
    DigitalArtifact,
    ExternalLexeme,
    HistoricalSource,
    LEMECorrespondence,
    RawSourceEntry,
)
from .patten_leme import PattenReconciliation, build_patten_reconciliation
from .patten_tei import load_raw_entries_jsonl


SEGMENTATION_RULE = "patten_period_delimited_forms"
SEGMENTATION_VERSION = "1"


@dataclass(frozen=True, slots=True)
class DatasetSnapshot:
    path: Path
    sha256: str
    byte_size: int
    record_count: int


@dataclass(frozen=True, slots=True)
class CanonicalPopulation:
    entries: tuple[CanonicalLexeme, ...]
    unique_form_count: int
    character_inventory: tuple[str, ...]
    length_distribution: tuple[tuple[int, int], ...]
    snapshot: DatasetSnapshot | None = None


@dataclass(frozen=True, slots=True)
class ExternalPopulationAudit:
    raw_source_entries: int
    fully_legible_source_entries: int
    included_source_entries: int
    external_lexeme_count: int
    segmented_source_entries: int
    excluded_partially_legible: int
    excluded_gap_only: int
    excluded_other_unusable: int
    excluded_structurally_ambiguous: int


@dataclass(frozen=True, slots=True)
class ExternalPopulation:
    lexemes: tuple[ExternalLexeme, ...]
    audit: ExternalPopulationAudit
    snapshot: DatasetSnapshot | None = None


def jsonl_bytes(mappings: list[dict[str, object]]) -> bytes:
    return b"".join(
        (
            json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        ).encode("utf-8")
        for item in mappings
    )


def write_content_addressed(path: Path, data: bytes) -> None:
    if path.exists():
        if path.read_bytes() != data:
            raise RuntimeError(f"content-addressed snapshot mismatch: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{path.name}.", suffix=".part", dir=path.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(data)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def canonical_population_from_records(
    records: list[EntryRecord],
) -> CanonicalPopulation:
    entries = tuple(
        sorted(
            (
                CanonicalLexeme(
                    canonical_id=f"enochian_dictionary:{record['canonical']}",
                    canonical_form=record["canonical"],
                    senses=tuple(
                        DictionarySense(
                            definition=sense["definition"],
                            confidence=float(sense.get("confidence", 1.0)),
                        )
                        for sense in record.get("senses", [])
                    ),
                    alternates=tuple(
                        DictionaryAlternate(
                            value=alternate["value"],
                            confidence=float(alternate.get("confidence", 1.0)),
                        )
                        for alternate in record.get("alternates", [])
                    ),
                )
                for record in records
            ),
            key=lambda entry: (entry.canonical_form, entry.canonical_id),
        )
    )
    forms = [entry.canonical_form for entry in entries]
    return CanonicalPopulation(
        entries=entries,
        unique_form_count=len(set(forms)),
        character_inventory=tuple(sorted({character for form in forms for character in form})),
        length_distribution=tuple(sorted(Counter(map(len, forms)).items())),
    )


def _canonical_mapping(entry: CanonicalLexeme) -> dict[str, object]:
    return {
        "canonical_id": entry.canonical_id,
        "canonical_form": entry.canonical_form,
        "senses": [
            {"definition": sense.definition, "confidence": sense.confidence}
            for sense in entry.senses
        ],
        "alternates": [
            {"value": alternate.value, "confidence": alternate.confidence}
            for alternate in entry.alternates
        ],
    }


def create_canonical_snapshot(dictionary_path: Path | None = None) -> CanonicalPopulation:
    """Snapshot the canonical dictionary loader output; Keys are never consulted."""

    path = dictionary_path or get_config_paths()["dictionary"]
    records = load_dictionary(
        str(path), cache_dir=str(config.CACHE_ROOT / "dictionary_loader")
    )
    population = canonical_population_from_records(records)
    data = jsonl_bytes([_canonical_mapping(entry) for entry in population.entries])
    digest = hashlib.sha256(data).hexdigest()
    destination = config.canonical_snapshot_path(digest)
    write_content_addressed(destination, data)
    return CanonicalPopulation(
        entries=population.entries,
        unique_form_count=population.unique_form_count,
        character_inventory=population.character_inventory,
        length_distribution=population.length_distribution,
        snapshot=DatasetSnapshot(destination, digest, len(data), len(population.entries)),
    )


def segment_patten_headword(raw_headword: str | None) -> tuple[str, ...] | None:
    """Apply the conservative, audit-derived period-delimited segmentation rule."""

    source = (raw_headword or "").strip()
    if not source:
        return None
    if "." in source:
        if not source.endswith("."):
            return None
        parts = source[:-1].split(".")
    else:
        parts = [source]
    segments = tuple(part.strip() for part in parts)
    if any(
        not segment
        or not any(character.isalpha() for character in segment)
        or any(
            not (character.isalpha() or character.isspace() or character == "-")
            for character in segment
        )
        for segment in segments
    ):
        return None
    return segments


def _leme_by_tcp_order(
    reconciliation: PattenReconciliation,
) -> dict[int, tuple[LEMECorrespondence, ...]]:
    mappings: dict[int, list[LEMECorrespondence]] = defaultdict(list)
    for row in reconciliation.rows:
        correspondences = tuple(
            LEMECorrespondence(
                source_order=order,
                structural_locator=locator,
                raw_headword=headword,
                reconciliation_status=row.status,
                reconciliation_method=row.method,
            )
            for order, locator, headword in zip(
                row.leme_source_orders,
                row.leme_locators,
                row.leme_raw_heads,
                strict=True,
            )
        )
        for tcp_order in row.tcp_source_orders:
            mappings[tcp_order].extend(correspondences)
    return {
        order: tuple(dict.fromkeys(items))
        for order, items in mappings.items()
    }


def external_population_from_raw_entries(
    entries: tuple[RawSourceEntry, ...],
    reconciliation: PattenReconciliation,
) -> ExternalPopulation:
    leme_by_order = _leme_by_tcp_order(reconciliation)
    lexemes: list[ExternalLexeme] = []
    partially_legible = gap_only = other_unusable = ambiguous = included = segmented = 0
    fully_legible = 0
    for entry in entries:
        if entry.gaps:
            if entry.headword_has_text:
                partially_legible += 1
            else:
                gap_only += 1
            continue
        if not entry.headword_has_text or entry.raw_headword is None:
            other_unusable += 1
            continue
        fully_legible += 1
        segments = segment_patten_headword(entry.raw_headword)
        if segments is None:
            ambiguous += 1
            continue
        included += 1
        segmented += len(segments) > 1
        for segment_index, segment in enumerate(segments, start=1):
            lexemes.append(
                ExternalLexeme(
                    external_lexeme_id=(
                        f"{entry.source_id}:{entry.artifact_id}:"
                        f"{entry.source_order:06d}:{segment_index:02d}"
                    ),
                    source_id=entry.source_id,
                    artifact_id=entry.artifact_id,
                    raw_source_order=entry.source_order,
                    raw_source_locator=entry.structural_locator,
                    source_headword=entry.raw_headword,
                    source_form=segment,
                    segment_index=segment_index,
                    segment_count=len(segments),
                    segmentation_rule=SEGMENTATION_RULE,
                    segmentation_version=SEGMENTATION_VERSION,
                    page_number=entry.page_number,
                    page_facs=entry.page_facs,
                    leme_correspondences=leme_by_order.get(entry.source_order, ()),
                    legibility_status="fully_legible",
                    eligibility_status="included_primary_v0",
                )
            )
    return ExternalPopulation(
        lexemes=tuple(lexemes),
        audit=ExternalPopulationAudit(
            raw_source_entries=len(entries),
            fully_legible_source_entries=fully_legible,
            included_source_entries=included,
            external_lexeme_count=len(lexemes),
            segmented_source_entries=segmented,
            excluded_partially_legible=partially_legible,
            excluded_gap_only=gap_only,
            excluded_other_unusable=other_unusable,
            excluded_structurally_ambiguous=ambiguous,
        ),
    )


def _external_mapping(entry: ExternalLexeme) -> dict[str, object]:
    return {
        "external_lexeme_id": entry.external_lexeme_id,
        "source_id": entry.source_id,
        "artifact_id": entry.artifact_id,
        "raw_source_order": entry.raw_source_order,
        "raw_source_locator": entry.raw_source_locator,
        "source_headword": entry.source_headword,
        "source_form": entry.source_form,
        "segment_index": entry.segment_index,
        "segment_count": entry.segment_count,
        "segmentation_rule": entry.segmentation_rule,
        "segmentation_version": entry.segmentation_version,
        "page_number": entry.page_number,
        "page_facs": entry.page_facs,
        "leme_correspondences": [
            {
                "source_order": item.source_order,
                "structural_locator": item.structural_locator,
                "raw_headword": item.raw_headword,
                "reconciliation_status": item.reconciliation_status,
                "reconciliation_method": item.reconciliation_method,
            }
            for item in entry.leme_correspondences
        ],
        "legibility_status": entry.legibility_status,
        "eligibility_status": entry.eligibility_status,
    }


def create_external_lexeme_snapshot(
    source: HistoricalSource,
    primary_artifact: DigitalArtifact,
    secondary_artifact: DigitalArtifact,
) -> ExternalPopulation:
    raw_entries = load_raw_entries_jsonl(config.raw_dataset_path(source, primary_artifact))
    reconciliation = build_patten_reconciliation(
        source, primary_artifact, secondary_artifact
    )
    population = external_population_from_raw_entries(raw_entries, reconciliation)
    data = jsonl_bytes([_external_mapping(entry) for entry in population.lexemes])
    digest = hashlib.sha256(data).hexdigest()
    destination = config.external_lexeme_dataset_path(digest)
    write_content_addressed(destination, data)
    return ExternalPopulation(
        lexemes=population.lexemes,
        audit=population.audit,
        snapshot=DatasetSnapshot(destination, digest, len(data), len(population.lexemes)),
    )


__all__ = [
    "CanonicalPopulation",
    "DatasetSnapshot",
    "ExternalPopulation",
    "ExternalPopulationAudit",
    "SEGMENTATION_RULE",
    "SEGMENTATION_VERSION",
    "canonical_population_from_records",
    "create_canonical_snapshot",
    "create_external_lexeme_snapshot",
    "external_population_from_raw_entries",
    "segment_patten_headword",
]
