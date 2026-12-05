"""Canonical Enochian calibration against the frozen pre-1584 EEBO target."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein as RapidLevenshtein

from . import config
from .acquisition import sha256_file
from .discovery import METRIC_VERSION, VIEW_VERSION, casefold_view
from .external_sources import LATIN_VIEW_ID, LATIN_VIEW_VERSION
from .higher_order_null import (
    GENERATOR_VERSION,
    MODEL_ID as SECOND_ORDER_MODEL_ID,
    fit_second_order_markov,
    generate_second_order_markov,
)
from .null_calibration import (
    MASTER_SEED,
    _atomic_write,
    _csv_bytes,
    _git_commit,
    _npz_bytes,
    manifest_bytes,
)
from .null_sensitivity import (
    calibration_rows,
    length_sensitivity_rows,
    model_tail_probabilities,
    same_length_fwer_probabilities,
    sensitivity_statistics,
    structural_diagnostics,
)
from .populations import CanonicalPopulation, create_canonical_snapshot


EXPERIMENT_ID = "eebo_english_null_v1"
SOURCE_ID = "eebo_tcp_pre1584_english"
DEFAULT_REPLICATES = 1_000
PRIMARY_STATISTICS = (
    "exact_match_word_count",
    "tail_count_ge_0_80",
    "tail_count_ge_0_85",
    "tail_count_ge_0_90",
    "mean_nearest_similarity",
    "median_nearest_similarity",
    "exact_match_count_length_ge_5",
)
OBSERVED_BEFORE_NULL = frozenset({"ARTABAS", "MADRID", "LONDOH", "PRG"})


@dataclass(frozen=True, slots=True)
class FrozenEnglishTarget:
    comparison_strings: tuple[str, ...]
    snapshot_path: Path
    snapshot_sha256: str
    view_id: str
    view_version: str
    multisource_manifest_path: Path
    multisource_manifest_sha256: str
    source_artifacts: tuple[dict[str, object], ...]


@dataclass(frozen=True, slots=True)
class ExactSearchIndex:
    targets: tuple[str, ...]
    buckets: tuple[tuple[int, tuple[int, ...], tuple[str, ...]], ...]


@dataclass(frozen=True, slots=True)
class ExactSearchResult:
    best_similarity: np.ndarray
    best_target_index: np.ndarray
    evaluated_pairs: int


@dataclass(frozen=True, slots=True)
class EnglishNullArtifacts:
    manifest_path: Path
    real_baseline_path: Path
    replicate_summaries_path: Path
    candidate_calibration_path: Path
    global_summary_path: Path
    length_summary_path: Path
    maxima_path: Path
    manifest_sha256: str
    manifest: dict[str, object]


@dataclass(frozen=True, slots=True)
class LoadedEnglishNull:
    manifest_path: Path
    manifest: dict[str, object]
    real_baseline_path: Path
    replicate_summaries_path: Path
    candidate_calibration_path: Path
    global_summary_path: Path
    length_summary_path: Path
    maxima_path: Path
    maxima: np.ndarray
    word_lengths: np.ndarray


def _default_paths() -> tuple[Path, Path]:
    run = config.RUNS_ROOT / "multisource_exploratory_v1" / "run_manifest.json"
    index = (
        config.CACHE_ROOT
        / "datasets"
        / "multisource_v1"
        / SOURCE_ID
        / "population_index.json"
    )
    return run, index


def load_frozen_english_target(
    *,
    multisource_manifest_path: Path | None = None,
    population_index_path: Path | None = None,
) -> FrozenEnglishTarget:
    """Load only frozen comparison strings and verify Milestone 3 provenance."""

    default_run, default_index = _default_paths()
    run_path = multisource_manifest_path or default_run
    index_path = population_index_path or default_index
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if run.get("experiment") != "multisource_exploratory_v1":
        raise ValueError(f"unexpected multisource manifest: {run_path}")
    run_hash, _ = sha256_file(run_path)
    summary_output = run["outputs"]["source_population_summary.csv"]
    summary_path = Path(summary_output["path"])
    if sha256_file(summary_path)[0] != summary_output["sha256"]:
        raise ValueError("Milestone 3 source-population summary checksum mismatch")
    with summary_path.open(encoding="utf-8", newline="") as stream:
        row = next(
            (item for item in csv.DictReader(stream) if item["source_id"] == SOURCE_ID),
            None,
        )
    if row is None:
        raise ValueError("Milestone 3 has no frozen English source arm")

    index = json.loads(index_path.read_text(encoding="utf-8"))
    snapshot = index["snapshot"]
    snapshot_path = Path(snapshot["path"])
    view = tuple(tuple(item) for item in index["comparison_views"])
    if view != ((LATIN_VIEW_ID, LATIN_VIEW_VERSION),):
        raise ValueError(f"unexpected frozen English comparison view: {view}")
    expected_count = int(snapshot["record_count"])
    if (
        row["population_sha256"] != snapshot["sha256"]
        or int(row["clean_comparison_forms"]) != expected_count
        or json.loads(row["comparison_views"]) != [list(view[0])]
    ):
        raise ValueError("English population index differs from Milestone 3 summary")
    if sha256_file(snapshot_path)[0] != snapshot["sha256"]:
        raise ValueError("frozen English population checksum mismatch")

    strings: list[str] = []
    with gzip.open(snapshot_path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            item = json.loads(line)
            if (
                item["source_id"] != SOURCE_ID
                or item["view_id"] != LATIN_VIEW_ID
                or item["view_version"] != LATIN_VIEW_VERSION
            ):
                raise ValueError(f"English view provenance mismatch at line {line_number}")
            strings.append(item["comparison_form"])
    values = tuple(strings)
    if len(values) != expected_count or len(values) != len(set(values)):
        raise ValueError("English target count/uniqueness differs from frozen snapshot")
    if values != tuple(sorted(values)) or any(not value for value in values):
        raise ValueError("English target must be sorted non-empty comparison strings")
    return FrozenEnglishTarget(
        values,
        snapshot_path,
        snapshot["sha256"],
        LATIN_VIEW_ID,
        LATIN_VIEW_VERSION,
        run_path,
        run_hash,
        tuple(run["source_artifacts"][SOURCE_ID]),
    )


def build_exact_search_index(targets: Sequence[str]) -> ExactSearchIndex:
    values = tuple(targets)
    if not values or any(not value for value in values):
        raise ValueError("targets must be non-empty strings")
    grouped: dict[int, list[tuple[int, str]]] = {}
    for index, value in enumerate(values):
        grouped.setdefault(len(value), []).append((index, value))
    return ExactSearchIndex(
        values,
        tuple(
            (
                length,
                tuple(index for index, _ in items),
                tuple(value for _, value in items),
            )
            for length, items in sorted(grouped.items())
        ),
    )


def exact_nearest_english(
    queries: Sequence[str],
    index: ExactSearchIndex,
    *,
    workers: int = -1,
    batch_size: int = 128,
) -> ExactSearchResult:
    """Find exact normalized-Levenshtein maxima with safe length-bound pruning."""

    values = tuple(queries)
    if not values or any(not value for value in values):
        raise ValueError("queries must be non-empty strings")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    scores = np.zeros(len(values), dtype=np.float64)
    chosen = np.full(len(values), -1, dtype=np.int32)
    evaluated = 0
    for query_length in sorted(set(map(len, values))):
        query_indices = tuple(
            index for index, value in enumerate(values) if len(value) == query_length
        )
        ordered_buckets = sorted(
            index.buckets,
            key=lambda item: (
                -min(query_length, item[0]) / max(query_length, item[0]),
                item[0],
            ),
        )
        for start in range(0, len(query_indices), batch_size):
            global_indices = query_indices[start : start + batch_size]
            query_batch = tuple(values[item] for item in global_indices)
            best = np.zeros(len(query_batch), dtype=np.float64)
            picks = np.full(len(query_batch), -1, dtype=np.int32)
            for target_length, target_indices, target_values in ordered_buckets:
                upper_bound = min(query_length, target_length) / max(
                    query_length, target_length
                )
                active = np.flatnonzero(upper_bound >= best - 1e-15)
                if active.size == 0:
                    continue
                matrix = process.cdist(
                    tuple(query_batch[item] for item in active),
                    target_values,
                    scorer=RapidLevenshtein.distance,
                    workers=workers,
                    dtype=np.int16,
                )
                local = matrix.argmin(axis=1)
                distances = matrix[np.arange(active.size), local]
                candidate_scores = 1.0 - distances.astype(np.float64) / max(
                    query_length, target_length
                )
                evaluated += int(matrix.size)
                for active_index, local_index, candidate_score in zip(
                    active, local, candidate_scores, strict=True
                ):
                    target_index = target_indices[int(local_index)]
                    if (
                        candidate_score > best[active_index] + 1e-15
                        or (
                            abs(candidate_score - best[active_index]) <= 1e-15
                            and (
                                picks[active_index] < 0
                                or index.targets[target_index]
                                < index.targets[int(picks[active_index])]
                            )
                        )
                    ):
                        best[active_index] = candidate_score
                        picks[active_index] = target_index
            scores[list(global_indices)] = best
            chosen[list(global_indices)] = picks
    if np.any(chosen < 0):
        raise RuntimeError("exact English search failed to choose a target")
    return ExactSearchResult(scores, chosen, evaluated)


def reference_nearest_scores(
    queries: Sequence[str], targets: Sequence[str], *, workers: int = -1
) -> np.ndarray:
    """Lossless exhaustive reference used by benchmarks and tests."""

    output: list[float] = []
    for start in range(0, len(queries), 64):
        query_batch = tuple(queries[start : start + 64])
        matrix = process.cdist(
            query_batch,
            targets,
            scorer=RapidLevenshtein.normalized_similarity,
            workers=workers,
            dtype=np.float32,
        )
        for query, target_index in zip(query_batch, matrix.argmax(axis=1), strict=True):
            output.append(
                float(
                    RapidLevenshtein.normalized_similarity(
                        query, targets[int(target_index)]
                    )
                )
            )
    return np.asarray(output, dtype=np.float64)


def load_selected_target_records(
    target: FrozenEnglishTarget, forms: Sequence[str]
) -> dict[str, dict[str, object]]:
    wanted = set(forms)
    output: dict[str, dict[str, object]] = {}
    with gzip.open(target.snapshot_path, "rt", encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            if item["comparison_form"] in wanted:
                output[item["comparison_form"]] = item
                if len(output) == len(wanted):
                    break
    return output


def _target_hash(strings: Sequence[str]) -> str:
    return hashlib.sha256(("\n".join(strings) + "\n").encode()).hexdigest()


def _candidate_id(canonical_id: str, comparison_form_id: str) -> str:
    value = f"{EXPERIMENT_ID}\0{canonical_id}\0{comparison_form_id}"
    return f"lexical_echo:{EXPERIMENT_ID}:" + hashlib.sha256(value.encode()).hexdigest()


def _real_rows(
    population: CanonicalPopulation,
    target: FrozenEnglishTarget,
    search: ExactSearchResult,
    records: Mapping[str, Mapping[str, object]],
) -> tuple[dict[str, object], ...]:
    rows = []
    for entry, similarity, target_index in zip(
        population.entries,
        search.best_similarity,
        search.best_target_index,
        strict=True,
    ):
        form = str(casefold_view(entry.canonical_form).value)
        external = target.comparison_strings[int(target_index)]
        record = records[external]
        metadata = dict(record["metadata"])
        rows.append(
            {
                "candidate_id": _candidate_id(
                    entry.canonical_id, str(record["comparison_form_id"])
                ),
                "canonical_id": entry.canonical_id,
                "canonical_form": entry.canonical_form,
                "enochian_gloss_display": "; ".join(
                    sense.definition for sense in entry.senses
                ),
                "dictionary_senses_json": json.dumps(
                    [asdict(sense) for sense in entry.senses],
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                "word_length": len(form),
                "best_english_form": external,
                "best_comparison_form_id": record["comparison_form_id"],
                "raw_english_forms_json": json.dumps(
                    record["raw_forms"], ensure_ascii=False
                ),
                "edit_distance": int(RapidLevenshtein.distance(form, external)),
                "best_edit_similarity": float(similarity),
                "exact_match": float(similarity) == 1.0,
                "token_frequency": int(record["token_frequency"]),
                "document_frequency": int(record["document_frequency"]),
                "source_locators_json": json.dumps(record["locators"]),
                "source_context": (record["contexts"] or [None])[0],
                "tcp_id": metadata.get("tcp_id"),
                "title": metadata.get("title"),
                "author": metadata.get("author"),
                "publication_year": metadata.get("publication_year"),
                "status": (
                    "observed_before_english_null"
                    if entry.canonical_form.upper() in OBSERVED_BEFORE_NULL
                    else "calibrated_after_frozen_retrieval"
                ),
                "annotation_status": "",
                "candidate_class": "",
                "transmission_family_id": "",
                "notes": "",
            }
        )
    return tuple(rows)


def _identity(
    canonical_hash: str,
    target_hash: str,
    multisource_manifest_hash: str,
    replicate_count: int,
    master_seed: int,
) -> str:
    payload = {
        "canonical_hash": canonical_hash,
        "generator_version": GENERATOR_VERSION,
        "master_seed": master_seed,
        "metric_version": METRIC_VERSION,
        "model_id": SECOND_ORDER_MODEL_ID,
        "multisource_manifest_hash": multisource_manifest_hash,
        "replicate_count": replicate_count,
        "target_hash": target_hash,
        "view_id": LATIN_VIEW_ID,
        "view_version": LATIN_VIEW_VERSION,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def run_english_null(
    canonical: CanonicalPopulation,
    target: FrozenEnglishTarget,
    *,
    replicate_count: int = DEFAULT_REPLICATES,
    master_seed: int = MASTER_SEED,
    workers: int = -1,
    batch_size: int = 128,
    output_directory: Path | None = None,
    cache_root: Path | None = None,
    timestamp: str | None = None,
    git_commit: str | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> EnglishNullArtifacts:
    if replicate_count < 1:
        raise ValueError("replicate_count must be positive")
    if canonical.snapshot is None:
        raise ValueError("content-addressed canonical snapshot is required")
    canonical_forms = tuple(
        str(casefold_view(entry.canonical_form).value) for entry in canonical.entries
    )
    lengths = np.asarray(tuple(map(len, canonical_forms)), dtype=np.int16)
    target_hash = _target_hash(target.comparison_strings)
    index_started = time.perf_counter()
    search_index = build_exact_search_index(target.comparison_strings)
    index_seconds = time.perf_counter() - index_started

    reference_started = time.perf_counter()
    reference_real = reference_nearest_scores(
        canonical_forms, target.comparison_strings, workers=workers
    )
    reference_seconds = time.perf_counter() - reference_started
    optimized_started = time.perf_counter()
    real_search = exact_nearest_english(
        canonical_forms, search_index, workers=workers, batch_size=batch_size
    )
    optimized_seconds = time.perf_counter() - optimized_started
    if not np.array_equal(reference_real, real_search.best_similarity):
        raise RuntimeError("optimized English search differs from exhaustive reference")

    model = fit_second_order_markov(canonical_forms)
    benchmark_count = min(10, replicate_count)
    benchmark_started = time.perf_counter()
    benchmark_lexicons = tuple(
        generate_second_order_markov(
            canonical_forms, model, index, master_seed=master_seed
        )
        for index in range(benchmark_count)
    )
    benchmark_generation_seconds = time.perf_counter() - benchmark_started
    benchmark_unique = tuple(
        sorted({form for lexicon in benchmark_lexicons for form in lexicon.forms})
    )
    benchmark_started = time.perf_counter()
    benchmark_search = exact_nearest_english(
        benchmark_unique, search_index, workers=workers, batch_size=batch_size
    )
    benchmark_matching_seconds = time.perf_counter() - benchmark_started

    generation_started = time.perf_counter()
    generated = []
    structural_rows = []
    for replicate_index in range(replicate_count):
        lexicon = generate_second_order_markov(
            canonical_forms, model, replicate_index, master_seed=master_seed
        )
        generated.append(lexicon)
        structural_rows.append(structural_diagnostics(canonical_forms, lexicon.forms))
        if progress is not None:
            progress("generate", replicate_index + 1, replicate_count)
    generation_seconds = time.perf_counter() - generation_started
    unique_forms = tuple(sorted({form for lexicon in generated for form in lexicon.forms}))
    matching_started = time.perf_counter()
    unique_search = exact_nearest_english(
        unique_forms, search_index, workers=workers, batch_size=batch_size
    )
    matching_seconds = time.perf_counter() - matching_started
    score_by_form = dict(zip(unique_forms, unique_search.best_similarity, strict=True))
    maxima = np.asarray(
        [[score_by_form[form] for form in lexicon.forms] for lexicon in generated],
        dtype=np.float64,
    )
    if progress is not None:
        progress("match", replicate_count, replicate_count)

    selected = {
        target.comparison_strings[int(index)] for index in real_search.best_target_index
    } | {"purg", "purge", "londo", "artabas", "madrid"}
    records = load_selected_target_records(target, tuple(selected))
    if not selected.issubset(records):
        raise ValueError("frozen English provenance is missing selected forms")
    baseline_rows = _real_rows(canonical, target, real_search, records)
    real_scores = real_search.best_similarity
    real_statistics = sensitivity_statistics(real_scores, lengths)
    replicate_rows = []
    for index_value, (lexicon, scores, diagnostics) in enumerate(
        zip(generated, maxima, structural_rows, strict=True)
    ):
        replicate_rows.append(
            {
                "replicate_index": index_value,
                "child_seed": lexicon.child_seed,
                "collision_rejections": lexicon.collision_rejections,
                **sensitivity_statistics(scores, lengths),
                **diagnostics,
            }
        )
    global_rows = tuple(
        row
        for row in calibration_rows(
            SECOND_ORDER_MODEL_ID, real_statistics, replicate_rows
        )
        if row["statistic"] in PRIMARY_STATISTICS
    )
    length_rows = length_sensitivity_rows(
        SECOND_ORDER_MODEL_ID, real_scores, lengths, maxima
    )
    tails = model_tail_probabilities(
        real_scores, lengths, maxima, slot_specific=False
    )
    fwer = same_length_fwer_probabilities(real_scores, lengths, maxima)
    candidate_rows = tuple(
        {
            **row,
            "length_conditioned_tail_probability": float(tail),
            "same_length_fwer_probability": float(familywise),
        }
        for row, tail, familywise in zip(baseline_rows, tails, fwer, strict=True)
    )

    output = output_directory or config.RUNS_ROOT / EXPERIMENT_ID
    identity = _identity(
        canonical.snapshot.sha256,
        target_hash,
        target.multisource_manifest_sha256,
        replicate_count,
        master_seed,
    )
    cache = (cache_root or config.CACHE_ROOT / "nulls") / EXPERIMENT_ID / f"sha256-{identity}"
    maxima_path = cache / "english_null_maxima.npz"
    baseline_path = output / "english_real_baseline.csv"
    replicate_path = output / "english_null_replicate_summaries.csv"
    candidate_path = output / "english_candidate_calibration.csv"
    global_path = output / "english_global_summary.csv"
    length_path = output / "english_length_summary.csv"
    maxima_hash = _atomic_write(
        maxima_path,
        _npz_bytes(
            best_similarity=maxima,
            word_lengths=lengths,
            child_seeds=np.asarray(
                [lexicon.child_seed for lexicon in generated], dtype=np.uint64
            ),
            collision_rejections=np.asarray(
                [lexicon.collision_rejections for lexicon in generated], dtype=np.int32
            ),
        ),
        immutable=True,
    )
    output_hashes = {
        "real_baseline": _atomic_write(baseline_path, _csv_bytes(baseline_rows)),
        "replicate_summaries": _atomic_write(replicate_path, _csv_bytes(replicate_rows)),
        "candidate_calibration": _atomic_write(candidate_path, _csv_bytes(candidate_rows)),
        "global_summary": _atomic_write(global_path, _csv_bytes(global_rows)),
        "length_summary": _atomic_write(length_path, _csv_bytes(length_rows)),
        "maxima": maxima_hash,
    }
    performance = {
        "target_index_seconds": index_seconds,
        "real_exhaustive_reference_seconds": reference_seconds,
        "real_optimized_seconds": optimized_seconds,
        "real_logical_comparisons": len(canonical_forms) * len(target.comparison_strings),
        "real_evaluated_pairs_after_length_bounds": real_search.evaluated_pairs,
        "benchmark_replicates": benchmark_count,
        "benchmark_unique_synthetic_forms": len(benchmark_unique),
        "benchmark_generation_seconds": benchmark_generation_seconds,
        "benchmark_matching_seconds": benchmark_matching_seconds,
        "benchmark_total_seconds": benchmark_generation_seconds + benchmark_matching_seconds,
        "benchmark_evaluated_pairs": benchmark_search.evaluated_pairs,
        "projected_1000_seconds_without_cross_replicate_reuse": (
            (benchmark_generation_seconds + benchmark_matching_seconds)
            / benchmark_count
            * 1000
        ),
        "full_generation_seconds": generation_seconds,
        "full_matching_seconds": matching_seconds,
        "full_runtime_seconds_excluding_target_load": (
            index_seconds + reference_seconds + optimized_seconds
            + generation_seconds + matching_seconds
        ),
        "synthetic_slots": replicate_count * len(canonical_forms),
        "unique_synthetic_forms_scored": len(unique_forms),
        "cross_replicate_reuse_fraction": 1 - len(unique_forms) / maxima.size,
        "full_evaluated_pairs_after_length_bounds_and_reuse": unique_search.evaluated_pairs,
        "workers": workers if workers != -1 else os.cpu_count(),
        "batch_size": batch_size,
    }
    manifest: dict[str, object] = {
        "schema_version": 1,
        "experiment": EXPERIMENT_ID,
        "methodological_status": "source_specific_canonical_only_null_calibration",
        "generated_at": timestamp or datetime.now(UTC).isoformat(),
        "git_commit": git_commit or _git_commit(),
        "master_seed": master_seed,
        "replicate_count": replicate_count,
        "completed": True,
        "canonical": {
            "snapshot_sha256": canonical.snapshot.sha256,
            "word_count": len(canonical_forms),
            "population": "canonical_dictionary_only",
        },
        "english_target": {
            "source_id": SOURCE_ID,
            "snapshot_path": str(target.snapshot_path),
            "snapshot_sha256": target.snapshot_sha256,
            "comparison_string_sha256": target_hash,
            "unique_count": len(target.comparison_strings),
            "view_id": target.view_id,
            "view_version": target.view_version,
            "multisource_manifest_path": str(target.multisource_manifest_path),
            "multisource_manifest_sha256": target.multisource_manifest_sha256,
            "artifacts": list(target.source_artifacts),
            "post_hoc_frequency_filter": False,
        },
        "generator": {
            "model_id": SECOND_ORDER_MODEL_ID,
            "version": GENERATOR_VERSION,
            "smoothing": "none",
            "backoff": "none",
            "length_conditioning": "exact",
            "fixed": ["word count", "canonical length multiset", "within-replicate uniqueness"],
            "external_information_used": False,
            "total_collision_rejections": int(
                sum(lexicon.collision_rejections for lexicon in generated)
            ),
        },
        "search": {
            "design": "full_exact_maxima",
            "metric": "normalized_levenshtein_similarity",
            "formula": "1 - edit_distance / max(len(left), len(right))",
            "metric_version": METRIC_VERSION,
            "enochian_view_id": "casefold",
            "enochian_view_version": VIEW_VERSION,
            "implementation": "RapidFuzz exact distance cdist; exact length upper-bound pruning; cross-replicate query deduplication",
            "reference_agreement": True,
            "threshold_only_fallback_used": False,
        },
        "primary_statistics": list(PRIMARY_STATISTICS),
        "real_statistics": real_statistics,
        "global_calibration": list(global_rows),
        "length_calibration": list(length_rows),
        "performance": performance,
        "deferred": {
            "established_variant_english_null": (
                "must reproduce rule-derived representation counts, lengths, confidence, "
                "directionality, overlaps, and multiple derivations"
            ),
        },
        "outputs": {
            "real_baseline": {"path": str(baseline_path), "sha256": output_hashes["real_baseline"]},
            "replicate_summaries": {"path": str(replicate_path), "sha256": output_hashes["replicate_summaries"]},
            "candidate_calibration": {"path": str(candidate_path), "sha256": output_hashes["candidate_calibration"]},
            "global_summary": {"path": str(global_path), "sha256": output_hashes["global_summary"]},
            "length_summary": {"path": str(length_path), "sha256": output_hashes["length_summary"]},
            "maxima": {"path": str(maxima_path), "sha256": maxima_hash, "shape": list(maxima.shape)},
        },
    }
    manifest_path = output / "english_null_manifest.json"
    manifest_hash = _atomic_write(manifest_path, manifest_bytes(manifest))
    return EnglishNullArtifacts(
        manifest_path,
        baseline_path,
        replicate_path,
        candidate_path,
        global_path,
        length_path,
        maxima_path,
        manifest_hash,
        manifest,
    )


def run_default_english_null(**kwargs: object) -> EnglishNullArtifacts:
    return run_english_null(
        create_canonical_snapshot(), load_frozen_english_target(), **kwargs
    )


def load_english_null_run(
    manifest_path: Path | None = None,
) -> LoadedEnglishNull:
    path = manifest_path or config.RUNS_ROOT / EXPERIMENT_ID / "english_null_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("experiment") != EXPERIMENT_ID:
        raise ValueError(f"unexpected English-null manifest: {path}")

    def verified(name: str) -> Path:
        item = manifest["outputs"][name]
        output = Path(item["path"])
        if sha256_file(output)[0] != item["sha256"]:
            raise ValueError(f"English-null output checksum mismatch: {output}")
        return output

    baseline = verified("real_baseline")
    replicates = verified("replicate_summaries")
    candidates = verified("candidate_calibration")
    global_summary = verified("global_summary")
    length_summary = verified("length_summary")
    maxima_path = verified("maxima")
    with np.load(maxima_path, allow_pickle=False) as arrays:
        maxima = arrays["best_similarity"].copy()
        lengths = arrays["word_lengths"].copy()
    return LoadedEnglishNull(
        path,
        manifest,
        baseline,
        replicates,
        candidates,
        global_summary,
        length_summary,
        maxima_path,
        maxima,
        lengths,
    )


__all__ = [
    "DEFAULT_REPLICATES",
    "EXPERIMENT_ID",
    "EnglishNullArtifacts",
    "ExactSearchIndex",
    "ExactSearchResult",
    "FrozenEnglishTarget",
    "LoadedEnglishNull",
    "OBSERVED_BEFORE_NULL",
    "PRIMARY_STATISTICS",
    "SOURCE_ID",
    "build_exact_search_index",
    "exact_nearest_english",
    "load_english_null_run",
    "load_frozen_english_target",
    "load_selected_target_records",
    "reference_nearest_scores",
    "run_default_english_null",
    "run_english_null",
]
