"""Exploratory Patten candidate retrieval with explicit representation provenance."""

from __future__ import annotations

import csv
import hashlib
import heapq
import json
import os
import subprocess
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable, Iterable

from Levenshtein import distance as levenshtein_distance

from enochian_lm.root_extraction.utils.substitution_rules import (
    EstablishedSubstitutionRules,
    load_established_substitution_rules,
)

from . import config
from .models import (
    CanonicalLexeme,
    EnochianRepresentation,
    ExternalLexeme,
    RepresentationDerivation,
)
from .populations import (
    CanonicalPopulation,
    ExternalPopulation,
    create_canonical_snapshot,
    create_external_lexeme_snapshot,
)
from .sources import get_artifact, get_primary_artifact, get_source, load_source_manifest


VIEW_VERSION = "1"
METRIC_VERSION = "1"
REPRESENTATION_VERSION = "1"
TOP_N = 20
ASCII_VOWELS = frozenset("aeiou")
CANONICAL_ARM = "canonical_only"
VARIANT_ARM = "established_variants_one_step"
_OUT_DIRECTIONS = frozenset({"canon_to_alternate", "both"})


@dataclass(frozen=True, slots=True)
class ComparisonView:
    name: str
    source_form: str
    transformation_version: str
    value: str | tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ComparisonScores:
    edit_distance: int
    edit_similarity: float
    bigram_similarity: float
    trigram_similarity: float
    consonant_similarity: float
    exact_match: bool
    enochian_length: int
    external_length: int
    length_difference: int


@dataclass(frozen=True, slots=True)
class Candidate:
    experiment_arm: str
    canonical: CanonicalLexeme
    representation: EnochianRepresentation
    external: ExternalLexeme
    scores: ComparisonScores
    edit_rank: int | None
    bigram_rank: int | None
    trigram_rank: int | None
    consonant_rank: int | None


@dataclass(frozen=True, slots=True)
class RepresentationAudit:
    canonical_forms: int
    canonical_forms_with_variants: int
    representation_records: int
    unique_representation_forms: int
    derived_representation_records: int
    confidence_distribution: tuple[tuple[str, int], ...]
    character_rule_representations: int
    sequence_rule_representations: int


@dataclass(frozen=True, slots=True)
class ArmResult:
    experiment_arm: str
    representations: tuple[EnochianRepresentation, ...]
    representation_audit: RepresentationAudit
    logical_pair_comparisons: int
    computed_unique_form_comparisons: int
    exact_pair_matches: int
    candidates: tuple[Candidate, ...]
    score_histograms: tuple[tuple[str, tuple[tuple[str, int], ...]], ...]


@dataclass(frozen=True, slots=True)
class ExportedRun:
    output_directory: Path
    canonical_candidates_path: Path
    variant_candidates_path: Path
    run_manifest_path: Path
    canonical_candidates_sha256: str
    variant_candidates_sha256: str
    run_manifest_sha256: str
    canonical_result: ArmResult
    variant_result: ArmResult


@dataclass(frozen=True, slots=True)
class _PreparedForm:
    casefolded: str
    bigrams: frozenset[str]
    trigrams: frozenset[str]
    skeleton: str


@dataclass(frozen=True, slots=True)
class _RankedExternal:
    index: int
    scores: ComparisonScores
    edit_rank: int | None
    bigram_rank: int | None
    trigram_rank: int | None
    consonant_rank: int | None


@dataclass(frozen=True, slots=True)
class _FormRetrieval:
    candidates: tuple[_RankedExternal, ...]
    exact_matches: int
    histograms: tuple[tuple[str, tuple[tuple[str, int], ...]], ...]


def casefold_view(source_form: str) -> ComparisonView:
    return ComparisonView("casefold", source_form, VIEW_VERSION, source_form.casefold())


def character_ngram_view(source_form: str, n: int) -> ComparisonView:
    if n not in {2, 3}:
        raise ValueError("only bigram and trigram views are supported")
    value = source_form.casefold()
    return ComparisonView(
        f"character_{n}gram",
        source_form,
        VIEW_VERSION,
        tuple(value[index : index + n] for index in range(max(0, len(value) - n + 1))),
    )


def consonant_skeleton_view(source_form: str) -> ComparisonView:
    folded = source_form.casefold()
    return ComparisonView(
        "ascii_vowel_removed_skeleton",
        source_form,
        VIEW_VERSION,
        "".join(character for character in folded if character not in ASCII_VOWELS),
    )


def normalized_levenshtein(left: str, right: str) -> tuple[int, float]:
    distance = levenshtein_distance(left, right)
    denominator = max(len(left), len(right))
    return distance, 1.0 if denominator == 0 else 1.0 - distance / denominator


def ngram_jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    left_set, right_set = frozenset(left), frozenset(right)
    union = left_set | right_set
    return 0.0 if not union else len(left_set & right_set) / len(union)


def _prepare(form: str) -> _PreparedForm:
    folded = casefold_view(form).value
    assert isinstance(folded, str)
    bigrams = character_ngram_view(form, 2).value
    trigrams = character_ngram_view(form, 3).value
    skeleton = consonant_skeleton_view(form).value
    assert isinstance(bigrams, tuple) and isinstance(trigrams, tuple)
    assert isinstance(skeleton, str)
    return _PreparedForm(folded, frozenset(bigrams), frozenset(trigrams), skeleton)


def score_forms(enochian_form: str, external_form: str) -> ComparisonScores:
    return _score_prepared(_prepare(enochian_form), _prepare(external_form))


def _score_prepared(left: _PreparedForm, right: _PreparedForm) -> ComparisonScores:
    edit_distance, edit_similarity = normalized_levenshtein(
        left.casefolded, right.casefolded
    )
    _, consonant_similarity = normalized_levenshtein(left.skeleton, right.skeleton)
    if not left.skeleton and not right.skeleton:
        consonant_similarity = 0.0
    return ComparisonScores(
        edit_distance=edit_distance,
        edit_similarity=edit_similarity,
        bigram_similarity=ngram_jaccard(left.bigrams, right.bigrams),
        trigram_similarity=ngram_jaccard(left.trigrams, right.trigrams),
        consonant_similarity=consonant_similarity,
        exact_match=left.casefolded == right.casefolded,
        enochian_length=len(left.casefolded),
        external_length=len(right.casefolded),
        length_difference=abs(len(left.casefolded) - len(right.casefolded)),
    )


def _replacement_results(text: str, source: str, target: str):
    start = 0
    while (index := text.find(source, start)) >= 0:
        yield index, text[:index] + target + text[index + len(source) :]
        start = index + 1


def canonical_representations(
    population: CanonicalPopulation,
) -> tuple[EnochianRepresentation, ...]:
    return tuple(
        EnochianRepresentation(
            canonical_id=entry.canonical_id,
            canonical_form=entry.canonical_form,
            representation_form=entry.canonical_form,
            representation_type="canonical",
            derivations=(),
        )
        for entry in population.entries
    )


def established_one_step_representations(
    population: CanonicalPopulation,
    rules: EstablishedSubstitutionRules,
) -> tuple[EnochianRepresentation, ...]:
    """Generate canonical plus direct canonical-to-alternate forms, never recursively."""

    output: list[EnochianRepresentation] = []
    for entry in population.entries:
        derivations_by_form: dict[str, list[RepresentationDerivation]] = defaultdict(list)
        base = entry.canonical_form.casefold()
        for rule in rules.character_rules:
            if rule.direction not in _OUT_DIRECTIONS:
                continue
            for index, result in _replacement_results(
                base, rule.canonical.casefold(), rule.alternate.casefold()
            ):
                if result != base:
                    derivations_by_form[result].append(
                        RepresentationDerivation(
                            rule_source="substitution_map",
                            rule_kind="character",
                            confidence=rule.confidence,
                            direction=rule.direction,
                            start_index=index,
                            canonical=rule.canonical,
                            alternate=rule.alternate,
                        )
                    )
        for rule in rules.sequence_rules:
            if rule.direction not in _OUT_DIRECTIONS:
                continue
            # The established sequence resource records surface/from -> canonical/to.
            for index, result in _replacement_results(
                base, rule.to_form.casefold(), rule.from_form.casefold()
            ):
                if result != base:
                    derivations_by_form[result].append(
                        RepresentationDerivation(
                            rule_source="sequence_compressions",
                            rule_kind="sequence",
                            confidence=rule.confidence,
                            direction=rule.direction,
                            start_index=index,
                            from_form=rule.from_form,
                            to_form=rule.to_form,
                        )
                    )

        output.append(
            EnochianRepresentation(
                canonical_id=entry.canonical_id,
                canonical_form=entry.canonical_form,
                representation_form=entry.canonical_form,
                representation_type="canonical",
                derivations=(),
            )
        )
        for form, paths in sorted(derivations_by_form.items()):
            output.append(
                EnochianRepresentation(
                    canonical_id=entry.canonical_id,
                    canonical_form=entry.canonical_form,
                    representation_form=form,
                    representation_type="established_substitution_one_step",
                    derivations=tuple(
                        sorted(
                            set(paths),
                            key=lambda path: (
                                path.rule_source,
                                path.start_index,
                                path.canonical or path.to_form or "",
                                path.alternate or path.from_form or "",
                                path.confidence,
                                path.direction,
                            ),
                        )
                    ),
                )
            )
    return tuple(output)


def representation_audit(
    population: CanonicalPopulation,
    representations: tuple[EnochianRepresentation, ...],
) -> RepresentationAudit:
    derived = tuple(item for item in representations if item.derivations)
    confidence = Counter(
        level
        for item in derived
        for level in {derivation.confidence for derivation in item.derivations}
    )
    canonical_with_variants = len({item.canonical_id for item in derived})
    return RepresentationAudit(
        canonical_forms=len(population.entries),
        canonical_forms_with_variants=canonical_with_variants,
        representation_records=len(representations),
        unique_representation_forms=len({item.representation_form for item in representations}),
        derived_representation_records=len(derived),
        confidence_distribution=tuple(sorted(confidence.items())),
        character_rule_representations=sum(
            any(path.rule_kind == "character" for path in item.derivations)
            for item in derived
        ),
        sequence_rule_representations=sum(
            any(path.rule_kind == "sequence" for path in item.derivations)
            for item in derived
        ),
    )


_METRICS: tuple[tuple[str, Callable[[ComparisonScores], float]], ...] = (
    ("edit", lambda scores: scores.edit_similarity),
    ("bigram", lambda scores: scores.bigram_similarity),
    ("trigram", lambda scores: scores.trigram_similarity),
    ("consonant", lambda scores: scores.consonant_similarity),
)


def _retrieve_form(
    representation_form: str,
    external: tuple[ExternalLexeme, ...],
    prepared_external: tuple[_PreparedForm, ...],
    top_n: int,
) -> _FormRetrieval:
    prepared = _prepare(representation_form)
    scored = tuple(_score_prepared(prepared, item) for item in prepared_external)
    ranks: dict[int, dict[str, int]] = defaultdict(dict)
    for metric_name, value in _METRICS:
        indices = heapq.nsmallest(
            min(top_n, len(external)),
            range(len(external)),
            key=lambda index: (
                -value(scored[index]),
                scored[index].length_difference,
                external[index].source_form.casefold(),
                external[index].external_lexeme_id,
            ),
        )
        for rank, index in enumerate(indices, start=1):
            ranks[index][metric_name] = rank
    candidate_rows = tuple(
        _RankedExternal(
            index=index,
            scores=scored[index],
            edit_rank=metric_ranks.get("edit"),
            bigram_rank=metric_ranks.get("bigram"),
            trigram_rank=metric_ranks.get("trigram"),
            consonant_rank=metric_ranks.get("consonant"),
        )
        for index, metric_ranks in sorted(ranks.items())
    )
    histograms = tuple(
        (
            name,
            tuple(
                sorted(
                    Counter(f"{value(item):.2f}" for item in scored).items(),
                    key=lambda item: float(item[0]),
                )
            ),
        )
        for name, value in _METRICS
    )
    return _FormRetrieval(
        candidates=candidate_rows,
        exact_matches=sum(item.exact_match for item in scored),
        histograms=histograms,
    )


def retrieve_candidates(
    experiment_arm: str,
    population: CanonicalPopulation,
    external_population: ExternalPopulation,
    representations: tuple[EnochianRepresentation, ...],
    *,
    top_n: int = TOP_N,
    form_cache: dict[str, _FormRetrieval] | None = None,
) -> ArmResult:
    if top_n < 1:
        raise ValueError("top_n must be positive")
    canonical_by_id = {item.canonical_id: item for item in population.entries}
    prepared_external = tuple(_prepare(item.source_form) for item in external_population.lexemes)
    cache = form_cache if form_cache is not None else {}
    candidates: list[Candidate] = []
    aggregate_histograms: dict[str, Counter[str]] = defaultdict(Counter)
    exact_matches = 0
    for representation in representations:
        retrieval = cache.get(representation.representation_form)
        if retrieval is None:
            retrieval = _retrieve_form(
                representation.representation_form,
                external_population.lexemes,
                prepared_external,
                top_n,
            )
            cache[representation.representation_form] = retrieval
        exact_matches += retrieval.exact_matches
        for metric_name, histogram in retrieval.histograms:
            aggregate_histograms[metric_name].update(dict(histogram))
        canonical = canonical_by_id[representation.canonical_id]
        for ranked in retrieval.candidates:
            candidates.append(
                Candidate(
                    experiment_arm=experiment_arm,
                    canonical=canonical,
                    representation=representation,
                    external=external_population.lexemes[ranked.index],
                    scores=ranked.scores,
                    edit_rank=ranked.edit_rank,
                    bigram_rank=ranked.bigram_rank,
                    trigram_rank=ranked.trigram_rank,
                    consonant_rank=ranked.consonant_rank,
                )
            )
    candidates.sort(
        key=lambda item: (
            item.canonical.canonical_form,
            item.representation.representation_form,
            item.representation.representation_type,
            item.external.source_form.casefold(),
            item.external.external_lexeme_id,
        )
    )
    unique_forms = {item.representation_form for item in representations}
    return ArmResult(
        experiment_arm=experiment_arm,
        representations=representations,
        representation_audit=representation_audit(population, representations),
        logical_pair_comparisons=len(representations) * len(external_population.lexemes),
        computed_unique_form_comparisons=len(unique_forms) * len(external_population.lexemes),
        exact_pair_matches=exact_matches,
        candidates=tuple(candidates),
        score_histograms=tuple(
            (name, tuple(sorted(counts.items(), key=lambda item: float(item[0]))))
            for name, counts in sorted(aggregate_histograms.items())
        ),
    )


def load_default_populations() -> tuple[CanonicalPopulation, ExternalPopulation]:
    manifest = load_source_manifest()
    source = get_source(manifest, "leme_patten_1575")
    return (
        create_canonical_snapshot(),
        create_external_lexeme_snapshot(
            source,
            get_primary_artifact(source),
            get_artifact(source, "leme_representation"),
        ),
    )


_CSV_FIELDS = (
    "experiment_arm", "canonical_id", "canonical_form", "dictionary_senses_json",
    "dictionary_alternates_json", "representation_form", "representation_type",
    "representation_derivations_json", "external_lexeme_id", "external_form",
    "source_id", "artifact_id", "tcp_locator", "tcp_source_order",
    "source_headword", "segment_index", "segment_count", "segmentation_rule",
    "segmentation_version", "page_number", "page_facs", "leme_correspondences_json",
    "edit_distance", "edit_similarity", "edit_rank", "bigram_similarity",
    "bigram_rank", "trigram_similarity", "trigram_rank", "consonant_similarity",
    "consonant_rank", "exact_match", "enochian_length", "external_length",
    "length_difference", "human_interest", "human_relationship", "human_notes",
)


def _candidate_mapping(candidate: Candidate) -> dict[str, object]:
    return {
        "experiment_arm": candidate.experiment_arm,
        "canonical_id": candidate.canonical.canonical_id,
        "canonical_form": candidate.canonical.canonical_form,
        "dictionary_senses_json": json.dumps(
            [asdict(item) for item in candidate.canonical.senses],
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ),
        "dictionary_alternates_json": json.dumps(
            [asdict(item) for item in candidate.canonical.alternates],
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ),
        "representation_form": candidate.representation.representation_form,
        "representation_type": candidate.representation.representation_type,
        "representation_derivations_json": json.dumps(
            [asdict(item) for item in candidate.representation.derivations],
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ),
        "external_lexeme_id": candidate.external.external_lexeme_id,
        "external_form": candidate.external.source_form,
        "source_id": candidate.external.source_id,
        "artifact_id": candidate.external.artifact_id,
        "tcp_locator": candidate.external.raw_source_locator,
        "tcp_source_order": candidate.external.raw_source_order,
        "source_headword": candidate.external.source_headword,
        "segment_index": candidate.external.segment_index,
        "segment_count": candidate.external.segment_count,
        "segmentation_rule": candidate.external.segmentation_rule,
        "segmentation_version": candidate.external.segmentation_version,
        "page_number": candidate.external.page_number or "",
        "page_facs": candidate.external.page_facs or "",
        "leme_correspondences_json": json.dumps(
            [asdict(item) for item in candidate.external.leme_correspondences],
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ),
        "edit_distance": candidate.scores.edit_distance,
        "edit_similarity": f"{candidate.scores.edit_similarity:.12g}",
        "edit_rank": candidate.edit_rank or "",
        "bigram_similarity": f"{candidate.scores.bigram_similarity:.12g}",
        "bigram_rank": candidate.bigram_rank or "",
        "trigram_similarity": f"{candidate.scores.trigram_similarity:.12g}",
        "trigram_rank": candidate.trigram_rank or "",
        "consonant_similarity": f"{candidate.scores.consonant_similarity:.12g}",
        "consonant_rank": candidate.consonant_rank or "",
        "exact_match": str(candidate.scores.exact_match).lower(),
        "enochian_length": candidate.scores.enochian_length,
        "external_length": candidate.scores.external_length,
        "length_difference": candidate.scores.length_difference,
        "human_interest": "",
        "human_relationship": "",
        "human_notes": "",
    }


def _atomic_write(path: Path, data: bytes) -> str:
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
    return hashlib.sha256(data).hexdigest()


def serialize_candidates(candidates: tuple[Candidate, ...]) -> bytes:
    import io

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=_CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(_candidate_mapping(item) for item in candidates)
    return stream.getvalue().encode("utf-8")


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=config.PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_exploratory_v0(
    canonical_population: CanonicalPopulation,
    external_population: ExternalPopulation,
    *,
    rules: EstablishedSubstitutionRules | None = None,
    output_directory: Path | None = None,
    timestamp: str | None = None,
    git_commit: str | None = None,
    top_n: int = TOP_N,
) -> ExportedRun:
    if canonical_population.snapshot is None or external_population.snapshot is None:
        raise ValueError("content-addressed population snapshots are required for export")
    rules = rules or load_established_substitution_rules()
    cache: dict[str, _FormRetrieval] = {}
    canonical_result = retrieve_candidates(
        CANONICAL_ARM,
        canonical_population,
        external_population,
        canonical_representations(canonical_population),
        top_n=top_n,
        form_cache=cache,
    )
    variant_result = retrieve_candidates(
        VARIANT_ARM,
        canonical_population,
        external_population,
        established_one_step_representations(canonical_population, rules),
        top_n=top_n,
        form_cache=cache,
    )

    destination = output_directory or config.RUNS_ROOT / "exploratory_v0"
    canonical_path = destination / "canonical_candidates.csv"
    variant_path = destination / "established_variant_candidates.csv"
    manifest_path = destination / "run_manifest.json"
    canonical_hash = _atomic_write(
        canonical_path, serialize_candidates(canonical_result.candidates)
    )
    variant_hash = _atomic_write(
        variant_path, serialize_candidates(variant_result.candidates)
    )
    manifest = {
        "schema_version": 1,
        "experiment": "enochian_patten_exploratory_v0",
        "methodological_status": "exploratory_discovery_not_confirmation",
        "generated_at": timestamp or datetime.now(UTC).isoformat(),
        "git_commit": git_commit or _git_commit(),
        "datasets": {
            "enochian_canonical": {
                "sha256": canonical_population.snapshot.sha256,
                "records": canonical_population.snapshot.record_count,
                "path": str(canonical_population.snapshot.path),
            },
            "patten_external_v0": {
                "sha256": external_population.snapshot.sha256,
                "records": external_population.snapshot.record_count,
                "path": str(external_population.snapshot.path),
            },
        },
        "configuration": {
            "top_n_per_metric": top_n,
            "representation_version": REPRESENTATION_VERSION,
            "maximum_substitution_applications": 1,
            "substitution_confidences": ["high", "medium", "low"],
            "view_version": VIEW_VERSION,
            "metric_version": METRIC_VERSION,
            "edit_similarity_formula": "1 - distance / max(len(left), len(right))",
            "ngram_similarity": "set_jaccard",
            "ngram_sizes": [2, 3],
            "consonant_similarity": "normalized_levenshtein",
            "consonant_vowels_removed": "aeiou",
        },
        "arms": {
            CANONICAL_ARM: _arm_manifest(canonical_result),
            VARIANT_ARM: _arm_manifest(variant_result),
        },
        "outputs": {
            "canonical_candidates": {
                "path": str(canonical_path), "sha256": canonical_hash,
            },
            "established_variant_candidates": {
                "path": str(variant_path), "sha256": variant_hash,
            },
        },
    }
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    manifest_hash = _atomic_write(manifest_path, manifest_bytes)
    return ExportedRun(
        output_directory=destination,
        canonical_candidates_path=canonical_path,
        variant_candidates_path=variant_path,
        run_manifest_path=manifest_path,
        canonical_candidates_sha256=canonical_hash,
        variant_candidates_sha256=variant_hash,
        run_manifest_sha256=manifest_hash,
        canonical_result=canonical_result,
        variant_result=variant_result,
    )


def _arm_manifest(result: ArmResult) -> dict[str, object]:
    return {
        "experiment_arm": result.experiment_arm,
        "representation_audit": asdict(result.representation_audit),
        "logical_pair_comparisons": result.logical_pair_comparisons,
        "computed_unique_form_comparisons": result.computed_unique_form_comparisons,
        "exact_pair_matches": result.exact_pair_matches,
        "candidate_rows": len(result.candidates),
        "score_histograms": dict(result.score_histograms),
    }


__all__ = [
    "ASCII_VOWELS",
    "CANONICAL_ARM",
    "METRIC_VERSION",
    "REPRESENTATION_VERSION",
    "TOP_N",
    "VARIANT_ARM",
    "VIEW_VERSION",
    "ArmResult",
    "Candidate",
    "ComparisonScores",
    "ComparisonView",
    "ExportedRun",
    "RepresentationAudit",
    "canonical_representations",
    "casefold_view",
    "character_ngram_view",
    "consonant_skeleton_view",
    "established_one_step_representations",
    "load_default_populations",
    "ngram_jaccard",
    "normalized_levenshtein",
    "representation_audit",
    "retrieve_candidates",
    "run_exploratory_v0",
    "score_forms",
    "serialize_candidates",
]
