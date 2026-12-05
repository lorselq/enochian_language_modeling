"""Independent-source exploratory retrieval for Milestone 3."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein as RapidLevenshtein
from sklearn.feature_extraction.text import CountVectorizer

from enochian_lm.root_extraction.utils.substitution_rules import (
    load_established_substitution_rules,
)

from . import config
from .acquisition import sha256_file
from .discovery import (
    CANONICAL_ARM,
    METRIC_VERSION,
    REPRESENTATION_VERSION,
    TOP_N,
    VARIANT_ARM,
    canonical_representations,
    established_one_step_representations,
    representation_audit,
    score_forms,
)
from .external_sources import SourcePopulation, load_default_source_population
from .models import CanonicalLexeme, EnochianRepresentation, ExternalComparisonForm
from .populations import CanonicalPopulation, create_canonical_snapshot
from .sources import load_source_manifest


MULTISOURCE_RUN_ID = "multisource_exploratory_v1"
RETRIEVAL_VERSION = "1"
RECURRENCE_EDIT_THRESHOLD = 0.80
RECURRENCE_MIN_LENGTH = 4
CANDIDATE_CONTEXT_DISPLAY_LIMIT = 1000
SOURCE_IDS = (
    "leme_patten_1575",
    "eebo_tcp_pre1584_english",
    "leme_salesbury_1547",
    "stephanus_tr_1550_greek",
    "vulgate_latin_proxy_v1",
    "oshb_hebrew_proxy_v1",
)


@dataclass(frozen=True, slots=True)
class MultisourceCandidate:
    candidate_id: str
    experiment_arm: str
    source_id: str
    source_role: str
    language: str
    canonical_id: str
    canonical_form: str
    dictionary_senses_json: str
    enochian_gloss_display: str
    representation_form: str
    representation_type: str
    derivations_json: str
    rule_confidences: str
    rule_sources: str
    external_comparison_form_id: str
    external_raw_forms_json: str
    external_native_forms_json: str
    external_comparison_form: str
    external_form_kind: str
    comparison_view_id: str
    comparison_view_version: str
    external_locators_json: str
    external_contexts_json: str
    external_metadata_json: str
    token_frequency: int
    document_frequency: int
    raw_edit_distance: int
    edit_similarity: float
    bigram_similarity: float
    trigram_similarity: float
    consonant_skeleton_similarity: float
    exact_match: bool
    enochian_length: int
    external_length: int
    length_difference: int
    edit_rank: int | None
    bigram_rank: int | None
    trigram_rank: int | None
    retrieved_by: str


@dataclass(frozen=True, slots=True)
class SourceRetrievalResult:
    source_id: str
    canonical_candidates: tuple[MultisourceCandidate, ...]
    variant_candidates: tuple[MultisourceCandidate, ...]
    computed_representation_forms: int
    external_forms: int
    logical_canonical_comparisons: int
    logical_variant_comparisons: int
    exact_canonical_matches: int
    exact_variant_matches: int


def _top_jaccard_indices(
    query_forms: tuple[str, ...],
    external_forms: tuple[str, ...],
    n: int,
    top_n: int,
) -> list[tuple[tuple[int, float], ...]]:
    vectorizer = CountVectorizer(
        analyzer="char", ngram_range=(n, n), lowercase=False, binary=True,
        dtype=np.uint8,
    )
    if not any(len(form) >= n for form in external_forms):
        return [
            tuple((index, 0.0) for index in range(min(top_n, len(external_forms))))
            for _ in query_forms
        ]
    external_matrix = vectorizer.fit_transform(external_forms).tocsr()
    external_counts = np.asarray(external_matrix.sum(axis=1)).ravel()
    external_transpose = external_matrix.transpose().tocsc()
    output: list[tuple[tuple[int, float], ...]] = []
    for start in range(0, len(query_forms), 32):
        query_matrix = vectorizer.transform(query_forms[start : start + 32]).tocsr()
        query_counts = np.asarray(query_matrix.sum(axis=1)).ravel()
        intersections = (query_matrix @ external_transpose).tocsr()
        for local_index in range(query_matrix.shape[0]):
            row = intersections.getrow(local_index)
            indices = row.indices
            if indices.size:
                values = row.data.astype(float)
                scores = values / (
                    query_counts[local_index] + external_counts[indices] - values
                )
                if len(indices) > top_n:
                    selected = np.argpartition(scores, -top_n)[-top_n:]
                    threshold = scores[selected].min()
                    selected = np.flatnonzero(scores >= threshold)
                    indices, scores = indices[selected], scores[selected]
                ranked = sorted(
                    zip(indices.tolist(), scores.tolist()),
                    key=lambda item: (-item[1], external_forms[item[0]], item[0]),
                )[:top_n]
            else:
                ranked = []
            if len(ranked) < min(top_n, len(external_forms)):
                present = {index for index, _ in ranked}
                for index in range(len(external_forms)):
                    if index not in present:
                        ranked.append((index, 0.0))
                    if len(ranked) == min(top_n, len(external_forms)):
                        break
            output.append(tuple(ranked))
    return output


def _ranked_external_indices(
    representation_forms: tuple[str, ...],
    external: tuple[ExternalComparisonForm, ...],
    top_n: int,
) -> tuple[dict[int, tuple[int | None, int | None, int | None, tuple[str, ...]]], ...]:
    choices = tuple(form.comparison_form for form in external)
    edit_lists = _top_edit_indices(representation_forms, choices, top_n)
    bigram_lists = _top_jaccard_indices(representation_forms, choices, 2, top_n)
    trigram_lists = _top_jaccard_indices(representation_forms, choices, 3, top_n)
    outputs = []
    for edit, bigram, trigram in zip(edit_lists, bigram_lists, trigram_lists, strict=True):
        ranks: dict[int, list[object]] = {}
        for metric, items in (("edit", edit), ("bigram", bigram), ("trigram", trigram)):
            for rank, (index, _) in enumerate(items, start=1):
                record = ranks.setdefault(index, [None, None, None, []])
                position = {"edit": 0, "bigram": 1, "trigram": 2}[metric]
                record[position] = rank
                record[3].append(metric)
        outputs.append({
            index: (
                int(values[0]) if values[0] is not None else None,
                int(values[1]) if values[1] is not None else None,
                int(values[2]) if values[2] is not None else None,
                tuple(values[3]),
            )
            for index, values in sorted(ranks.items())
        })
    return tuple(outputs)


def _top_edit_indices(
    query_forms: tuple[str, ...],
    external_forms: tuple[str, ...],
    top_n: int,
    *,
    workers: int | None = None,
) -> list[tuple[tuple[int, float], ...]]:
    """Return exact top edit matches; cdist is only a lossless batched accelerator."""

    if not external_forms:
        return [() for _ in query_forms]
    worker_count = workers or min(8, os.cpu_count() or 1)
    output = []
    for start in range(0, len(query_forms), 64):
        queries = query_forms[start : start + 64]
        matrix = process.cdist(
            queries,
            external_forms,
            scorer=RapidLevenshtein.normalized_similarity,
            workers=worker_count,
            dtype=np.float32,
        )
        for query, row in zip(queries, matrix, strict=True):
            count = min(top_n, len(row))
            threshold = np.partition(row, -count)[-count]
            # float32 cdist only selects a safe superset; final ordering is rescored.
            indices = np.flatnonzero(row >= threshold - 1e-6)
            exact = [
                (
                    int(index),
                    float(RapidLevenshtein.normalized_similarity(
                        query, external_forms[int(index)]
                    )),
                )
                for index in indices
            ]
            output.append(tuple(sorted(
                exact,
                key=lambda item: (-item[1], external_forms[item[0]], item[0]),
            )[:count]))
    return output


def _candidate_id(
    arm: str,
    representation: EnochianRepresentation,
    external: ExternalComparisonForm,
) -> str:
    identity = "\x1f".join((
        MULTISOURCE_RUN_ID, arm, representation.canonical_id,
        representation.representation_form, external.source_id,
        external.view_id, external.comparison_form_id,
    ))
    return "lexical_echo_multisource_v1:" + hashlib.sha256(identity.encode()).hexdigest()


def _candidate(
    arm: str,
    source_role: str,
    entry: CanonicalLexeme,
    representation: EnochianRepresentation,
    external: ExternalComparisonForm,
    ranks: tuple[int | None, int | None, int | None, tuple[str, ...]],
) -> MultisourceCandidate:
    scores = score_forms(representation.representation_form, external.comparison_form)
    derivations = [asdict(item) for item in representation.derivations]
    senses = [asdict(item) for item in entry.senses]
    return MultisourceCandidate(
        candidate_id=_candidate_id(arm, representation, external),
        experiment_arm=arm,
        source_id=external.source_id,
        source_role=source_role,
        language=external.language,
        canonical_id=entry.canonical_id,
        canonical_form=entry.canonical_form,
        dictionary_senses_json=json.dumps(senses, ensure_ascii=False, sort_keys=True),
        enochian_gloss_display="; ".join(item.definition for item in entry.senses),
        representation_form=representation.representation_form,
        representation_type=representation.representation_type,
        derivations_json=json.dumps(derivations, ensure_ascii=False, sort_keys=True),
        rule_confidences="|".join(sorted({item.confidence for item in representation.derivations})),
        rule_sources="|".join(sorted({item.rule_source for item in representation.derivations})),
        external_comparison_form_id=external.comparison_form_id,
        external_raw_forms_json=json.dumps(external.raw_forms, ensure_ascii=False),
        external_native_forms_json=json.dumps(external.native_forms, ensure_ascii=False),
        external_comparison_form=external.comparison_form,
        external_form_kind=external.form_kind,
        comparison_view_id=external.view_id,
        comparison_view_version=external.view_version,
        external_locators_json=json.dumps(external.locators, ensure_ascii=False),
        external_contexts_json=json.dumps(tuple(
            context
            if len(context) <= CANDIDATE_CONTEXT_DISPLAY_LIMIT
            else context[: CANDIDATE_CONTEXT_DISPLAY_LIMIT - 1].rstrip() + "…"
            for context in external.contexts
        ), ensure_ascii=False),
        external_metadata_json=json.dumps(dict(external.metadata), ensure_ascii=False, sort_keys=True),
        token_frequency=external.token_frequency,
        document_frequency=external.document_frequency,
        raw_edit_distance=scores.edit_distance,
        edit_similarity=scores.edit_similarity,
        bigram_similarity=scores.bigram_similarity,
        trigram_similarity=scores.trigram_similarity,
        consonant_skeleton_similarity=scores.consonant_similarity,
        exact_match=scores.exact_match,
        enochian_length=scores.enochian_length,
        external_length=scores.external_length,
        length_difference=scores.length_difference,
        edit_rank=ranks[0],
        bigram_rank=ranks[1],
        trigram_rank=ranks[2],
        retrieved_by="|".join(ranks[3]),
    )


def retrieve_source_arm(
    canonical: CanonicalPopulation,
    representations: tuple[EnochianRepresentation, ...],
    population: SourcePopulation,
    source_role: str,
    top_n: int = TOP_N,
) -> SourceRetrievalResult:
    """Rank one source independently; meanings and frequency never enter scoring."""

    forms = tuple(sorted({item.representation_form.casefold() for item in representations}))
    ranked_by_form = dict(zip(
        forms,
        _ranked_external_indices(forms, population.comparison_forms, top_n),
        strict=True,
    ))
    entries = {entry.canonical_id: entry for entry in canonical.entries}
    canonical_candidates, variant_candidates = [], []
    for representation in representations:
        ranks = ranked_by_form[representation.representation_form.casefold()]
        for external_index, metric_ranks in ranks.items():
            external = population.comparison_forms[external_index]
            variant_candidates.append(_candidate(
                VARIANT_ARM, source_role, entries[representation.canonical_id],
                representation, external, metric_ranks,
            ))
            if representation.representation_type == "canonical":
                canonical_candidates.append(_candidate(
                    CANONICAL_ARM, source_role, entries[representation.canonical_id],
                    representation, external, metric_ranks,
                ))
    ordering = lambda item: (
        item.canonical_form, item.representation_form, item.external_comparison_form,
        item.external_comparison_form_id,
    )
    canonical_candidates.sort(key=ordering)
    variant_candidates.sort(key=ordering)
    return SourceRetrievalResult(
        source_id=population.source_id,
        canonical_candidates=tuple(canonical_candidates),
        variant_candidates=tuple(variant_candidates),
        computed_representation_forms=len(forms),
        external_forms=len(population.comparison_forms),
        logical_canonical_comparisons=len(canonical.entries) * len(population.comparison_forms),
        logical_variant_comparisons=len(representations) * len(population.comparison_forms),
        exact_canonical_matches=sum(item.exact_match for item in canonical_candidates),
        exact_variant_matches=sum(item.exact_match for item in variant_candidates),
    )


def _gzip_csv(path: Path, rows: Iterable[Mapping[str, object]], fieldnames: list[str]) -> tuple[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    count = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{path.name}.", suffix=".part", dir=path.parent,
            delete=False,
        ) as raw:
            temporary_path = Path(raw.name)
            with gzip.GzipFile(
                filename="", fileobj=raw, mode="wb", mtime=0
            ) as compressed:
                with __import__("io").TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
                    writer = csv.DictWriter(text, fieldnames=fieldnames, lineterminator="\n")
                    writer.writeheader()
                    for row in rows:
                        writer.writerow(row)
                        count += 1
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return sha256_file(path)[0], count


def _plain_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return sha256_file(path)[0]


def _git_commit() -> str | None:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=config.PROJECT_ROOT,
        check=False, capture_output=True, text=True,
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def _git_dirty() -> bool | None:
    completed = subprocess.run(
        ["git", "status", "--porcelain"], cwd=config.PROJECT_ROOT,
        check=False, capture_output=True, text=True,
    )
    return bool(completed.stdout) if completed.returncode == 0 else None


def run_multisource_experiment(
    output_directory: Path | None = None,
    source_ids: tuple[str, ...] = SOURCE_IDS,
) -> dict[str, object]:
    output = output_directory or config.RUNS_ROOT / MULTISOURCE_RUN_ID
    output.mkdir(parents=True, exist_ok=True)
    canonical = create_canonical_snapshot()
    rules = load_established_substitution_rules()
    representations = established_one_step_representations(canonical, rules)
    manifest = load_source_manifest()
    source_by_id = {source.source_id: source for source in manifest.sources}
    summary_rows: list[dict[str, object]] = []
    canonical_index: list[dict[str, object]] = []
    variant_index: list[dict[str, object]] = []
    recurrence: dict[str, dict[str, tuple[str, float]]] = defaultdict(dict)
    started = datetime.now(UTC)
    for source_id in source_ids:
        population = load_default_source_population(source_id)
        source = source_by_id[source_id]
        result = retrieve_source_arm(
            canonical, representations, population,
            source.experimental_design.source_role.value,
        )
        fieldnames = [field.name for field in fields(MultisourceCandidate)]
        canonical_path = output / f"{source_id}_canonical_candidates.csv.gz"
        variant_path = output / f"{source_id}_variant_candidates.csv.gz"
        canonical_hash, canonical_rows = _gzip_csv(
            canonical_path, (asdict(item) for item in result.canonical_candidates), fieldnames
        )
        variant_hash, variant_rows = _gzip_csv(
            variant_path, (asdict(item) for item in result.variant_candidates), fieldnames
        )
        summary_rows.append({
            "source_id": source_id,
            "language": source.source_metadata.language,
            "source_role": source.experimental_design.source_role.value,
            "raw_records": population.raw_record_count,
            "raw_tokens": population.raw_token_count,
            "clean_comparison_forms": len(population.comparison_forms),
            "excluded": population.excluded_count,
            "comparison_views": json.dumps(population.comparison_views),
            "character_inventory": "".join(sorted({c for form in population.comparison_forms for c in form.comparison_form})),
            "length_distribution": json.dumps(Counter(len(form.comparison_form) for form in population.comparison_forms), sort_keys=True),
            "population_sha256": population.snapshot.sha256,
            "population_path": str(population.snapshot.path),
            "audit": json.dumps(dict(population.audit), sort_keys=True),
            "canonical_comparisons": result.logical_canonical_comparisons,
            "canonical_candidate_rows": canonical_rows,
            "canonical_exact_matches": result.exact_canonical_matches,
            "canonical_forms_ge_0_80": len({item.canonical_id for item in result.canonical_candidates if item.edit_similarity >= .80}),
            "variant_comparisons": result.logical_variant_comparisons,
            "variant_candidate_rows": variant_rows,
            "variant_exact_matches": result.exact_variant_matches,
            "variant_forms_ge_0_80": len({item.canonical_id for item in result.variant_candidates if item.edit_similarity >= .80}),
        })
        for index, path, digest, row_count in (
            (canonical_index, canonical_path, canonical_hash, canonical_rows),
            (variant_index, variant_path, variant_hash, variant_rows),
        ):
            index.append({"source_id": source_id, "path": str(path), "sha256": digest, "rows": row_count})
        for item in result.canonical_candidates:
            if item.enochian_length >= RECURRENCE_MIN_LENGTH and item.edit_similarity >= RECURRENCE_EDIT_THRESHOLD:
                current = recurrence[item.canonical_form].get(source_id)
                candidate = (item.external_comparison_form, item.edit_similarity)
                if current is None or (-candidate[1], candidate[0]) < (-current[1], current[0]):
                    recurrence[item.canonical_form][source_id] = candidate
    summary_path = output / "source_population_summary.csv"
    _plain_csv(summary_path, summary_rows, list(summary_rows[0]))
    canonical_index_path = output / "canonical_candidates_by_source.csv"
    variant_index_path = output / "variant_candidates_by_source.csv"
    _plain_csv(canonical_index_path, canonical_index, list(canonical_index[0]))
    _plain_csv(variant_index_path, variant_index, list(variant_index[0]))
    recurrence_rows = [
        {
            "canonical_form": form,
            "source_count": len(matches),
            "matches_json": json.dumps(matches, ensure_ascii=False, sort_keys=True),
            "status": "descriptive_cross_source_recurrence",
        }
        for form, matches in sorted(recurrence.items()) if len(matches) > 1
    ]
    recurrence_path = output / "cross_source_recurrence.csv"
    _plain_csv(
        recurrence_path, recurrence_rows,
        ["canonical_form", "source_count", "matches_json", "status"],
    )
    inspection_paths = build_multisource_inspection_tables(output)
    root_config = config.PROJECT_ROOT / "src/enochian_lm/root_extraction/data"
    run_manifest = {
        "experiment": MULTISOURCE_RUN_ID,
        "scientific_status": "exploratory_discovery_not_confirmation",
        "generated_at": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit(),
        "git_worktree_dirty": _git_dirty(),
        "canonical_snapshot_sha256": canonical.snapshot.sha256,
        "canonical_count": len(canonical.entries),
        "substitution_resource_hashes": {
            name: sha256_file(root_config / name)[0]
            for name in ("substitution_map.json", "sequence_compressions.json")
        },
        "maximum_substitutions": 1,
        "representation_version": REPRESENTATION_VERSION,
        "representation_audit": asdict(representation_audit(canonical, representations)),
        "metric_version": METRIC_VERSION,
        "retrieval_version": RETRIEVAL_VERSION,
        "metrics": ["normalized_levenshtein", "bigram_jaccard", "trigram_jaccard"],
        "diagnostic_metric": "consonant_skeleton_normalized_levenshtein",
        "top_n_per_source_view_metric": TOP_N,
        "candidate_context_display_limit": CANDIDATE_CONTEXT_DISPLAY_LIMIT,
        "source_ids": list(source_ids),
        "source_artifacts": {
            source_id: [
                {
                    "artifact_id": artifact.artifact_id,
                    "provider": artifact.provider,
                    "format": artifact.artifact_format.value,
                    "url": artifact.artifact_url,
                    "version": artifact.upstream_version,
                    "license": artifact.license,
                    "checksum": artifact.checksum,
                    "filename": artifact.artifact_name,
                    "access_method": artifact.access_method.value,
                    "importer_version": artifact.importer_version,
                }
                for artifact in source_by_id[source_id].artifacts
            ]
            for source_id in source_ids
        },
        "runtime_seconds": (datetime.now(UTC) - started).total_seconds(),
        "lingpy_version": _lingpy_version(),
        "lingpy_affects_ranking": False,
        "lingrex_used": False,
        "outputs": {},
    }
    for path in (
        summary_path, canonical_index_path, variant_index_path, recurrence_path,
        *inspection_paths.values(),
        *(Path(row["path"]) for row in canonical_index),
        *(Path(row["path"]) for row in variant_index),
    ):
        run_manifest["outputs"][path.name] = {
            "path": str(path), "sha256": sha256_file(path)[0],
        }
    manifest_path = output / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(run_manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    run_manifest["run_manifest_path"] = str(manifest_path)
    run_manifest["run_manifest_sha256"] = sha256_file(manifest_path)[0]
    return run_manifest


def _lingpy_version() -> str:
    from .lingpy_adapter import _lingpy
    return str(_lingpy().__version__)


def load_multisource_candidates(
    canonical_form: str,
    *,
    arm: str = CANONICAL_ARM,
    output_directory: Path | None = None,
) -> dict[str, list[dict[str, str]]]:
    """Return source-separated rows for one canonical form; ranks never pool."""

    output = output_directory or config.RUNS_ROOT / MULTISOURCE_RUN_ID
    csv.field_size_limit(sys.maxsize)
    suffix = "canonical" if arm == CANONICAL_ARM else "variant"
    result = {}
    for source_id in SOURCE_IDS:
        path = output / f"{source_id}_{suffix}_candidates.csv.gz"
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if row["canonical_form"].casefold() == canonical_form.casefold()]
        result[source_id] = sorted(
            rows,
            key=lambda row: (-float(row["edit_similarity"]), row["external_comparison_form"]),
        )
    return result


def show_multisource_pair(
    candidate_id: str,
    output_directory: Path | None = None,
) -> dict[str, object]:
    output = output_directory or config.RUNS_ROOT / MULTISOURCE_RUN_ID
    csv.field_size_limit(sys.maxsize)
    for path in sorted(output.glob("*_candidates.csv.gz")):
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["candidate_id"] == candidate_id:
                    return {
                        "enochian": {
                            "canonical_form": row["canonical_form"],
                            "meaning": row["enochian_gloss_display"],
                            "representation": row["representation_form"],
                            "derivation": json.loads(row["derivations_json"]),
                        },
                        "external": {
                            "source_id": row["source_id"],
                            "native_forms": json.loads(row["external_native_forms_json"]),
                            "comparison_form": row["external_comparison_form"],
                            "view_id": row["comparison_view_id"],
                            "locators": json.loads(row["external_locators_json"]),
                            "contexts": json.loads(row["external_contexts_json"]),
                            "metadata": json.loads(row["external_metadata_json"]),
                        },
                        "formal": {
                            key: row[key] for key in (
                                "raw_edit_distance", "edit_similarity", "bigram_similarity",
                                "trigram_similarity", "consonant_skeleton_similarity",
                                "exact_match", "edit_rank", "bigram_rank", "trigram_rank",
                            )
                        },
                    }
    raise KeyError(candidate_id)


def build_multisource_inspection_tables(
    output_directory: Path | None = None,
    *,
    seed: int = 93,
) -> dict[str, Path]:
    """Derive compact browsing tables without recomputing any comparison score."""

    csv.field_size_limit(sys.maxsize)
    output = output_directory or config.RUNS_ROOT / MULTISOURCE_RUN_ID
    canonical = create_canonical_snapshot()
    known = {"PRG", "MADRID", "NAZARTH", "BABALON", "LONDOH", "EMNA"}
    random_forms = set(random.Random(seed).sample(
        sorted(entry.canonical_form.upper() for entry in canonical.entries), 12
    ))
    compact_fields = [
        "candidate_id", "experiment_arm", "source_id", "source_role", "language",
        "canonical_form", "enochian_gloss_display", "representation_form",
        "representation_type", "derivations_json", "rule_confidences", "rule_sources",
        "external_native_forms_json", "external_comparison_form", "comparison_view_id",
        "external_locators_json", "external_contexts_json", "token_frequency",
        "document_frequency", "raw_edit_distance", "edit_similarity",
        "bigram_similarity", "trigram_similarity", "consonant_skeleton_similarity",
        "exact_match", "edit_rank", "bigram_rank", "trigram_rank",
    ]
    known_rows: list[dict[str, str]] = []
    random_rows: list[dict[str, str]] = []
    unexpected_rows: list[dict[str, str]] = []
    for arm in ("canonical", "variant"):
        for source_id in SOURCE_IDS:
            path = output / f"{source_id}_{arm}_candidates.csv.gz"
            best: dict[tuple[str, str], tuple[tuple[object, ...], dict[str, str]]] = {}
            unexpected = []
            with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    canonical_form = row["canonical_form"].upper()
                    representation_class = (
                        "canonical" if row["representation_type"] == "canonical" else "derived"
                    )
                    if canonical_form in known | random_forms:
                        key = (
                            -float(row["edit_similarity"]),
                            int(row["edit_rank"]) if row["edit_rank"] else 10**9,
                            row["external_comparison_form"],
                        )
                        identity = canonical_form, representation_class
                        if identity not in best or key < best[identity][0]:
                            best[identity] = (key, row)
                    if (
                        row["edit_rank"] == "1"
                        and int(row["enochian_length"]) >= 4
                        and canonical_form not in known
                        and (arm == "canonical" or representation_class == "derived")
                    ):
                        unexpected.append(row)
            for (canonical_form, _), (_, row) in sorted(best.items()):
                compact = {field: row[field] for field in compact_fields}
                compact["example_status"] = (
                    "known_before_analysis" if canonical_form in known else "seed_93_quality_control"
                )
                (known_rows if canonical_form in known else random_rows).append(compact)
            unexpected.sort(key=lambda row: (
                -float(row["edit_similarity"]), -int(row["enochian_length"]),
                row["canonical_form"], row["representation_form"],
                row["external_comparison_form"],
            ))
            for row in unexpected[:25]:
                compact = {field: row[field] for field in compact_fields}
                compact["example_status"] = "unexpected_high_ranking_exploratory_candidate"
                unexpected_rows.append(compact)
    fieldnames = compact_fields + ["example_status"]
    paths = {
        "known": output / "known_before_analysis.csv",
        "random": output / "seed_93_quality_control.csv",
        "unexpected": output / "unexpected_high_ranking_candidates.csv",
    }
    _plain_csv(paths["known"], known_rows, fieldnames)
    _plain_csv(paths["random"], random_rows, fieldnames)
    _plain_csv(paths["unexpected"], unexpected_rows, fieldnames)
    return paths


__all__ = [
    "MULTISOURCE_RUN_ID", "MultisourceCandidate", "SOURCE_IDS",
    "SourceRetrievalResult", "load_multisource_candidates", "retrieve_source_arm",
    "build_multisource_inspection_tables", "run_multisource_experiment",
    "show_multisource_pair",
]
