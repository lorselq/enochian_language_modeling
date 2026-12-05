"""Read-only human-inspection views over the frozen exploratory candidates."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from . import config
from .acquisition import sha256_file
from .discovery import consonant_skeleton_view
from .models import DictionarySense, ExternalLexeme, RawSourceEntry
from .patten_leme import LEMERawEntry, parse_patten_leme, patten_leme_explanation
from .patten_tei import load_raw_entries_jsonl, patten_tcp_entry_text
from .sources import get_artifact, get_primary_artifact, get_source, load_source_manifest


INSPECTION_VIEW_VERSION = "1"
_NO_SENSE = "(no canonical dictionary sense recorded)"
_CONFIDENCE_ORDER = {"high": 0, "medium": 1, "low": 2}


@dataclass(frozen=True, slots=True)
class LEMEHistoricalEvidence:
    source_order: int
    structural_locator: str
    raw_headword: str
    explanation: str | None
    reconciliation_status: str
    reconciliation_method: str
    evidence_role: str = "secondary_validation_representation"


@dataclass(frozen=True, slots=True)
class PattenHistoricalEvidence:
    external_lexeme_id: str
    external_form: str
    raw_parent_headword: str
    segment_index: int
    segment_count: int
    tcp_source_order: int
    tcp_structural_locator: str
    tcp_page_number: str | None
    tcp_page_facs: str | None
    tcp_entry_text: str | None
    tcp_raw_entry_xml: str
    leme: tuple[LEMEHistoricalEvidence, ...]
    tcp_evidence_role: str = "primary_tcp_transcription"


@dataclass(frozen=True, slots=True)
class ExistingExploratoryRun:
    manifest_path: Path
    manifest: dict[str, object]
    canonical_candidates_path: Path
    established_variant_candidates_path: Path
    canonical_candidates_sha256: str
    established_variant_candidates_sha256: str


@dataclass(frozen=True, slots=True)
class InspectionSection:
    title: str
    fields: tuple[tuple[str, object], ...]


@dataclass(frozen=True, slots=True)
class PairInspection:
    candidate_id: str
    enochian: InspectionSection
    patten: InspectionSection
    formal_comparison: InspectionSection


def load_existing_exploratory_run(
    manifest_path: Path | None = None,
) -> ExistingExploratoryRun:
    """Load and checksum-verify the existing v0 outputs without rerunning them."""

    path = manifest_path or config.RUNS_ROOT / "exploratory_v0" / "run_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("experiment") != "enochian_patten_exploratory_v0":
        raise ValueError(f"unexpected exploratory run manifest: {path}")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise ValueError(f"run manifest has no outputs mapping: {path}")

    def resolve(key: str, filename: str) -> tuple[Path, str]:
        value = outputs.get(key)
        if not isinstance(value, dict) or not isinstance(value.get("sha256"), str):
            raise ValueError(f"run manifest output {key!r} is malformed")
        candidate_path = path.parent / filename
        digest, _ = sha256_file(candidate_path)
        if digest != value["sha256"]:
            raise ValueError(
                f"candidate output checksum mismatch for {candidate_path}: "
                f"expected {value['sha256']}, found {digest}"
            )
        return candidate_path, digest

    canonical_path, canonical_hash = resolve(
        "canonical_candidates", "canonical_candidates.csv"
    )
    variant_path, variant_hash = resolve(
        "established_variant_candidates", "established_variant_candidates.csv"
    )
    return ExistingExploratoryRun(
        manifest_path=path,
        manifest=manifest,
        canonical_candidates_path=canonical_path,
        established_variant_candidates_path=variant_path,
        canonical_candidates_sha256=canonical_hash,
        established_variant_candidates_sha256=variant_hash,
    )


def format_enochian_gloss(
    senses: str | Sequence[DictionarySense | Mapping[str, object]],
) -> str:
    """Join every canonical sense in source order for display only."""

    values: object = json.loads(senses) if isinstance(senses, str) else senses
    if not isinstance(values, Sequence):
        raise ValueError("dictionary senses must be a sequence or JSON list")
    definitions: list[str] = []
    for sense in values:
        definition = (
            sense.definition
            if isinstance(sense, DictionarySense)
            else sense.get("definition") if isinstance(sense, Mapping) else None
        )
        if not isinstance(definition, str):
            raise ValueError("each dictionary sense must contain a string definition")
        definitions.append(definition)
    return "; ".join(definitions) if definitions else _NO_SENSE


def truncate_display(text: str | None, maximum_length: int = 240) -> str | None:
    if text is None or len(text) <= maximum_length:
        return text
    if maximum_length < 2:
        raise ValueError("maximum display length must be at least 2")
    return text[: maximum_length - 1].rstrip() + "…"


def build_patten_evidence_index(
    external_lexemes: Iterable[ExternalLexeme],
    raw_entries: Iterable[RawSourceEntry],
    leme_entries: Iterable[LEMERawEntry],
) -> dict[str, PattenHistoricalEvidence]:
    raw_by_order = {entry.source_order: entry for entry in raw_entries}
    leme_by_order = {entry.source_order: entry for entry in leme_entries}
    evidence: dict[str, PattenHistoricalEvidence] = {}
    for lexeme in external_lexemes:
        parent = raw_by_order.get(lexeme.raw_source_order)
        if parent is None or parent.structural_locator != lexeme.raw_source_locator:
            raise ValueError(
                f"missing or mismatched TCP parent for {lexeme.external_lexeme_id}"
            )
        leme_evidence = []
        for correspondence in lexeme.leme_correspondences:
            leme_entry = leme_by_order.get(correspondence.source_order)
            if leme_entry is None:
                raise ValueError(
                    f"missing LEME entry {correspondence.source_order} for "
                    f"{lexeme.external_lexeme_id}"
                )
            leme_evidence.append(
                LEMEHistoricalEvidence(
                    source_order=leme_entry.source_order,
                    structural_locator=leme_entry.structural_locator,
                    raw_headword=leme_entry.raw_headword,
                    explanation=patten_leme_explanation(leme_entry),
                    reconciliation_status=correspondence.reconciliation_status,
                    reconciliation_method=correspondence.reconciliation_method,
                )
            )
        evidence[lexeme.external_lexeme_id] = PattenHistoricalEvidence(
            external_lexeme_id=lexeme.external_lexeme_id,
            external_form=lexeme.source_form,
            raw_parent_headword=parent.raw_headword or "",
            segment_index=lexeme.segment_index,
            segment_count=lexeme.segment_count,
            tcp_source_order=parent.source_order,
            tcp_structural_locator=parent.structural_locator,
            tcp_page_number=parent.page_number,
            tcp_page_facs=parent.page_facs,
            tcp_entry_text=patten_tcp_entry_text(parent),
            tcp_raw_entry_xml=parent.raw_entry_xml,
            leme=tuple(leme_evidence),
        )
    return evidence


def load_default_patten_evidence_index(
    external_lexemes: Iterable[ExternalLexeme],
) -> dict[str, PattenHistoricalEvidence]:
    """Join cached TCP/LEME evidence; this function performs no network access."""

    manifest = load_source_manifest()
    source = get_source(manifest, "leme_patten_1575")
    tcp = get_primary_artifact(source)
    leme = get_artifact(source, "leme_representation")
    raw_entries = load_raw_entries_jsonl(config.raw_dataset_path(source, tcp))
    leme_entries = parse_patten_leme(config.artifact_cache_path(source, leme)).entries
    return build_patten_evidence_index(external_lexemes, raw_entries, leme_entries)


def candidate_identifier(row: Mapping[str, object]) -> str:
    identity = "\x1f".join(
        str(row.get(field, ""))
        for field in (
            "experiment_arm",
            "canonical_id",
            "representation_type",
            "representation_form",
            "external_lexeme_id",
        )
    )
    return "lexical_echo_v0:" + hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _json_list(value: object, field: str) -> list[dict[str, object]]:
    parsed = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, list) or not all(isinstance(item, dict) for item in parsed):
        raise ValueError(f"{field} must be a JSON list of objects")
    return parsed


def _rule_text(derivation: Mapping[str, object]) -> str:
    source = str(derivation.get("rule_source", "unknown"))
    if source == "sequence_compressions":
        identity = f"from={derivation.get('from_form')} → to={derivation.get('to_form')}"
    else:
        identity = f"canonical={derivation.get('canonical')} → alternate={derivation.get('alternate')}"
    return (
        f"{source}: {identity}; direction={derivation.get('direction')}; "
        f"confidence={derivation.get('confidence')}; index={derivation.get('start_index')}"
    )


def _rank(value: object) -> int | None:
    if value in {None, ""} or (isinstance(value, float) and math.isnan(value)):
        return None
    return int(float(value))


def enrich_candidate(
    row: Mapping[str, object],
    evidence_by_external_id: Mapping[str, PattenHistoricalEvidence],
) -> dict[str, object]:
    """Attach display evidence without changing any candidate field or ordering."""

    enriched = dict(row)
    external_id = str(row["external_lexeme_id"])
    evidence = evidence_by_external_id[external_id]
    senses = _json_list(row.get("dictionary_senses_json", "[]"), "dictionary senses")
    derivations = _json_list(
        row.get("representation_derivations_json", "[]"), "representation derivations"
    )
    confidences = sorted(
        {str(item.get("confidence")) for item in derivations},
        key=lambda value: (_CONFIDENCE_ORDER.get(value, 99), value),
    )
    leme_explanations = tuple(
        item.explanation for item in evidence.leme if item.explanation is not None
    )
    enochian_form = str(row["representation_form"])
    external_form = str(row["external_form"])
    enriched.update(
        {
            "candidate_id": candidate_identifier(row),
            "inspection_view_version": INSPECTION_VIEW_VERSION,
            "enochian_senses": tuple(dict(item) for item in senses),
            "enochian_gloss_display": format_enochian_gloss(senses),
            "representation_derivations": tuple(dict(item) for item in derivations),
            "representation_type_display": (
                "canonical"
                if row.get("representation_type") == "canonical"
                else "established substitution (one step)"
            ),
            "rule_confidence_display": "; ".join(confidences) or None,
            "rule_display": " | ".join(_rule_text(item) for item in derivations) or None,
            "patten_tcp_entry_text": evidence.tcp_entry_text,
            "patten_leme_explanation": "\n\n".join(leme_explanations) or None,
            "patten_leme_evidence": tuple(asdict(item) for item in evidence.leme),
            "tcp_evidence_role": evidence.tcp_evidence_role,
            "enochian_consonant_skeleton": consonant_skeleton_view(enochian_form).value,
            "external_consonant_skeleton": consonant_skeleton_view(external_form).value,
        }
    )
    return enriched


def compact_candidate_rows(
    rows: Iterable[Mapping[str, object]],
    evidence_by_external_id: Mapping[str, PattenHistoricalEvidence],
    *,
    maximum_explanation_length: int = 240,
) -> list[dict[str, object]]:
    compact = []
    for row in rows:
        item = enrich_candidate(row, evidence_by_external_id)
        compact.append(
            {
                "Candidate ID": item["candidate_id"],
                "Enochian": item["canonical_form"],
                "Enochian meaning": item["enochian_gloss_display"],
                "Representation": item["representation_form"],
                "Representation type": item["representation_type_display"],
                "External form": item["external_form"],
                "Patten TCP entry text": truncate_display(
                    item["patten_tcp_entry_text"], maximum_explanation_length
                ),
                "Patten LEME explanation": truncate_display(
                    item["patten_leme_explanation"], maximum_explanation_length
                ),
                "Edit": item["edit_similarity"],
                "Bigram": item["bigram_similarity"],
                "Trigram": item["trigram_similarity"],
                "Skeleton": item["consonant_similarity"],
                "Enochian skeleton": item["enochian_consonant_skeleton"],
                "External skeleton": item["external_consonant_skeleton"],
                "Exact": item["exact_match"],
                "Rule confidence": item["rule_confidence_display"],
                "Rule": item["rule_display"],
                "Source locator": item["tcp_locator"],
            }
        )
    return compact


def inspect_candidate(
    row: Mapping[str, object],
    evidence_by_external_id: Mapping[str, PattenHistoricalEvidence],
) -> PairInspection:
    item = enrich_candidate(row, evidence_by_external_id)
    evidence = evidence_by_external_id[str(row["external_lexeme_id"])]
    return PairInspection(
        candidate_id=str(item["candidate_id"]),
        enochian=InspectionSection(
            "Enochian",
            (
                ("canonical form", item["canonical_form"]),
                ("dictionary gloss", item["enochian_gloss_display"]),
                ("structured senses", item["enochian_senses"]),
                ("representation form", item["representation_form"]),
                ("representation type", item["representation_type_display"]),
                ("rule confidence", item["rule_confidence_display"]),
                ("derivation path", item["representation_derivations"]),
                ("rule display", item["rule_display"]),
            ),
        ),
        patten=InspectionSection(
            "Patten",
            (
                ("external form", evidence.external_form),
                ("raw parent head", evidence.raw_parent_headword),
                ("segment", f"{evidence.segment_index}/{evidence.segment_count}"),
                ("TCP locator", evidence.tcp_structural_locator),
                ("TCP page", evidence.tcp_page_number),
                ("TCP facs", evidence.tcp_page_facs),
                ("TCP evidence role", evidence.tcp_evidence_role),
                ("TCP entry text", evidence.tcp_entry_text),
                ("LEME secondary evidence", tuple(asdict(value) for value in evidence.leme)),
            ),
        ),
        formal_comparison=InspectionSection(
            "Formal comparison",
            (
                ("raw edit distance", item["edit_distance"]),
                ("normalized edit similarity", item["edit_similarity"]),
                ("edit rank", _rank(item.get("edit_rank"))),
                ("bigram similarity", item["bigram_similarity"]),
                ("bigram rank", _rank(item.get("bigram_rank"))),
                ("trigram similarity", item["trigram_similarity"]),
                ("trigram rank", _rank(item.get("trigram_rank"))),
                ("Enochian consonant skeleton", item["enochian_consonant_skeleton"]),
                ("external consonant skeleton", item["external_consonant_skeleton"]),
                ("consonant-skeleton similarity", item["consonant_similarity"]),
                ("consonant rank", _rank(item.get("consonant_rank"))),
                ("exact match", item["exact_match"]),
                ("Enochian length", item["enochian_length"]),
                ("external length", item["external_length"]),
                ("absolute length difference", item["length_difference"]),
            ),
        ),
    )


def inspect_pair(
    rows: Iterable[Mapping[str, object]],
    evidence_by_external_id: Mapping[str, PattenHistoricalEvidence],
    canonical_form: str,
    external_form: str,
    *,
    representation_form: str | None = None,
    external_lexeme_id: str | None = None,
) -> PairInspection:
    matches = [
        row
        for row in rows
        if str(row.get("canonical_form", "")).casefold() == canonical_form.casefold()
        and str(row.get("external_form", "")).casefold() == external_form.casefold()
        and (
            representation_form is None
            or str(row.get("representation_form", "")).casefold()
            == representation_form.casefold()
        )
        and (
            external_lexeme_id is None
            or row.get("external_lexeme_id") == external_lexeme_id
        )
    ]
    if not matches:
        raise LookupError(
            f"candidate not retained: {canonical_form!r} → {external_form!r}"
        )
    matches.sort(
        key=lambda row: (
            _rank(row.get("edit_rank")) or 10**9,
            _rank(row.get("bigram_rank")) or 10**9,
            _rank(row.get("trigram_rank")) or 10**9,
            _rank(row.get("consonant_rank")) or 10**9,
            str(row.get("representation_form", "")),
            str(row.get("external_lexeme_id", "")),
        )
    )
    return inspect_candidate(matches[0], evidence_by_external_id)


__all__ = [
    "INSPECTION_VIEW_VERSION",
    "ExistingExploratoryRun",
    "InspectionSection",
    "LEMEHistoricalEvidence",
    "PairInspection",
    "PattenHistoricalEvidence",
    "build_patten_evidence_index",
    "candidate_identifier",
    "compact_candidate_rows",
    "enrich_candidate",
    "format_enochian_gloss",
    "inspect_candidate",
    "inspect_pair",
    "load_default_patten_evidence_index",
    "load_existing_exploratory_run",
    "truncate_display",
]
