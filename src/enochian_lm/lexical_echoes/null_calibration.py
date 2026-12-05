"""Exact canonical-unigram null calibration against Patten comparison strings."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein as RapidLevenshtein

from . import config
from .acquisition import sha256_file
from .discovery import (
    METRIC_VERSION,
    VIEW_VERSION,
    casefold_view,
    load_default_populations,
    normalized_levenshtein,
)
from .models import CanonicalLexeme, ExternalLexeme
from .populations import CanonicalPopulation, ExternalPopulation


NULL_MODEL_ID = "canonical_unigram_null_v0"
NULL_MODEL_VERSION = "0"
NULL_GENERATOR_VERSION = "1"
MASTER_SEED = 93
DEFAULT_REPLICATES = 1_000
TAIL_THRESHOLDS = (0.80, 0.85, 0.90, 0.95)
SURVIVAL_GRID = tuple(float(value) for value in np.linspace(0.50, 1.00, 21))
_STATISTIC_FIELDS = (
    "exact_match_word_count",
    "tail_count_ge_0_80",
    "tail_count_ge_0_85",
    "tail_count_ge_0_90",
    "tail_count_ge_0_95",
    "mean_nearest_similarity",
    "median_nearest_similarity",
    "percentile_95_nearest_similarity",
)


@dataclass(frozen=True, slots=True)
class PattenComparisonTarget:
    comparison_strings: tuple[str, ...]
    external_ids_by_string: tuple[tuple[str, ...], ...]
    external_record_count: int


@dataclass(frozen=True, slots=True)
class SyntheticLexicon:
    replicate_index: int
    child_seed: int
    forms: tuple[str, ...]
    repair_attempts: int
    restart_count: int


@dataclass(frozen=True, slots=True)
class LexiconSummary:
    exact_match_word_count: int
    tail_count_ge_0_80: int
    tail_count_ge_0_85: int
    tail_count_ge_0_90: int
    tail_count_ge_0_95: int
    mean_nearest_similarity: float
    median_nearest_similarity: float
    percentile_95_nearest_similarity: float


@dataclass(frozen=True, slots=True)
class NullRunArtifacts:
    manifest_path: Path
    real_baseline_path: Path
    replicate_summaries_path: Path
    maxima_path: Path
    manifest_sha256: str
    real_baseline_sha256: str
    replicate_summaries_sha256: str
    maxima_sha256: str
    manifest: dict[str, object]


@dataclass(frozen=True, slots=True)
class LoadedNullRun:
    manifest_path: Path
    manifest: dict[str, object]
    real_baseline_path: Path
    replicate_summaries_path: Path
    maxima_path: Path
    best_similarity: np.ndarray
    word_lengths: np.ndarray
    child_seeds: np.ndarray
    repair_attempts: np.ndarray
    restart_counts: np.ndarray
    survival_grid: np.ndarray


def build_patten_comparison_target(
    lexemes: Iterable[ExternalLexeme],
) -> PattenComparisonTarget:
    """Deduplicate only the casefold comparison strings, retaining provenance."""

    ids_by_string: dict[str, list[str]] = {}
    record_count = 0
    for lexeme in lexemes:
        value = casefold_view(lexeme.source_form).value
        assert isinstance(value, str)
        if not value:
            raise ValueError("Patten comparison strings must be non-empty")
        ids_by_string.setdefault(value, []).append(lexeme.external_lexeme_id)
        record_count += 1
    strings = tuple(sorted(ids_by_string))
    if not strings:
        raise ValueError("Patten comparison target must not be empty")
    return PattenComparisonTarget(
        comparison_strings=strings,
        external_ids_by_string=tuple(
            tuple(sorted(ids_by_string[value])) for value in strings
        ),
        external_record_count=record_count,
    )


def derive_child_seed(
    replicate_index: int,
    *,
    master_seed: int = MASTER_SEED,
    generator_version: str = NULL_GENERATOR_VERSION,
) -> int:
    if replicate_index < 0:
        raise ValueError("replicate_index must be non-negative")
    payload = (
        f"{NULL_MODEL_ID}\0{generator_version}\0{master_seed}\0{replicate_index}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _partition(pool: Sequence[str], lengths: Sequence[int]) -> list[list[str]]:
    words: list[list[str]] = []
    offset = 0
    for length in lengths:
        words.append(list(pool[offset : offset + length]))
        offset += length
    if offset != len(pool):
        raise ValueError("word lengths do not account for the complete character multiset")
    return words


def _collision_excess(words: Sequence[Sequence[str]]) -> int:
    rendered = tuple("".join(word) for word in words)
    return len(rendered) - len(set(rendered))


def generate_synthetic_lexicon(
    canonical_forms: Sequence[str],
    replicate_index: int,
    *,
    master_seed: int = MASTER_SEED,
    generator_version: str = NULL_GENERATOR_VERSION,
    max_repair_attempts: int = 10_000,
    max_restarts: int = 100,
) -> SyntheticLexicon:
    """Shuffle exact characters, partition by real lengths, then repair collisions.

    Duplicate repair swaps two characters in different word slots and accepts a
    swap only when it reduces the number of duplicate forms. Every accepted swap
    therefore preserves global character counts and every slot length. If no
    improving swap is found within the limit, the complete shuffle is restarted
    from the same deterministic child RNG stream.
    """

    forms = tuple(canonical_forms)
    if not forms or any(not form for form in forms):
        raise ValueError("canonical forms must be a non-empty sequence of non-empty strings")
    if len(forms) != len(set(forms)):
        raise ValueError("canonical forms must be unique")
    if max_repair_attempts < 1 or max_restarts < 0:
        raise ValueError("repair limits must be positive")

    lengths = tuple(map(len, forms))
    characters = list("".join(forms))
    child_seed = derive_child_seed(
        replicate_index,
        master_seed=master_seed,
        generator_version=generator_version,
    )
    rng = random.Random(child_seed)
    total_attempts = 0

    for restart_count in range(max_restarts + 1):
        pool = characters.copy()
        rng.shuffle(pool)
        words = _partition(pool, lengths)
        collisions = _collision_excess(words)

        for _ in range(max_repair_attempts):
            if collisions == 0:
                rendered = tuple("".join(word) for word in words)
                return SyntheticLexicon(
                    replicate_index,
                    child_seed,
                    rendered,
                    total_attempts,
                    restart_count,
                )
            rendered = tuple("".join(word) for word in words)
            counts = Counter(rendered)
            duplicate_slots = [
                index for index, word in enumerate(rendered) if counts[word] > 1
            ]
            left = duplicate_slots[rng.randrange(len(duplicate_slots))]
            right = rng.randrange(len(words) - 1)
            right += right >= left
            left_position = rng.randrange(len(words[left]))
            right_position = rng.randrange(len(words[right]))
            total_attempts += 1
            if words[left][left_position] == words[right][right_position]:
                continue
            words[left][left_position], words[right][right_position] = (
                words[right][right_position],
                words[left][left_position],
            )
            candidate_collisions = _collision_excess(words)
            if candidate_collisions < collisions:
                collisions = candidate_collisions
            else:
                words[left][left_position], words[right][right_position] = (
                    words[right][right_position],
                    words[left][left_position],
                )

        if collisions == 0:
            rendered = tuple("".join(word) for word in words)
            return SyntheticLexicon(
                replicate_index,
                child_seed,
                rendered,
                total_attempts,
                restart_count,
            )
    raise RuntimeError(
        f"could not produce a unique synthetic lexicon for replicate {replicate_index} "
        f"after {max_restarts + 1} complete shuffles"
    )


def exact_nearest_similarities(
    queries: Sequence[str],
    targets: Sequence[str],
    *,
    workers: int = 1,
) -> np.ndarray:
    """Return true maximum frozen edit similarity for every query."""

    query_values, target_values = tuple(queries), tuple(targets)
    if not query_values or any(not value for value in query_values):
        raise ValueError("queries must be non-empty strings")
    if not target_values or any(not value for value in target_values):
        raise ValueError("targets must be non-empty strings")
    matrix = process.cdist(
        query_values,
        target_values,
        scorer=RapidLevenshtein.normalized_similarity,
        dtype=np.float64,
        workers=workers,
    )
    return matrix.max(axis=1)


def real_nearest_neighbor_rows(
    entries: Sequence[CanonicalLexeme],
    target: PattenComparisonTarget,
    *,
    workers: int = 1,
) -> tuple[dict[str, object], ...]:
    forms = tuple(
        str(casefold_view(entry.canonical_form).value) for entry in entries
    )
    matrix = process.cdist(
        forms,
        target.comparison_strings,
        scorer=RapidLevenshtein.normalized_similarity,
        dtype=np.float64,
        workers=workers,
    )
    rows: list[dict[str, object]] = []
    for entry, form, scores in zip(entries, forms, matrix, strict=True):
        maximum = float(scores.max())
        tied_indices = np.flatnonzero(np.isclose(scores, maximum, rtol=0, atol=1e-15))
        tied_strings = tuple(target.comparison_strings[index] for index in tied_indices)
        chosen_index = int(tied_indices[0])
        chosen = target.comparison_strings[chosen_index]
        distance, similarity = normalized_levenshtein(form, chosen)
        if not np.isclose(similarity, maximum, rtol=0, atol=1e-15):
            raise RuntimeError("RapidFuzz result differs from the frozen edit formula")
        provenance = {
            target.comparison_strings[index]: target.external_ids_by_string[index]
            for index in tied_indices
        }
        rows.append(
            {
                "canonical_id": entry.canonical_id,
                "canonical_form": entry.canonical_form,
                "dictionary_senses_json": json.dumps(
                    [asdict(sense) for sense in entry.senses],
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                "word_length": len(form),
                "best_patten_form": chosen,
                "tied_best_patten_forms_json": json.dumps(
                    tied_strings, ensure_ascii=False, separators=(",", ":")
                ),
                "best_external_lexeme_id": target.external_ids_by_string[
                    chosen_index
                ][0],
                "tied_external_provenance_json": json.dumps(
                    provenance,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                "edit_distance": distance,
                "best_edit_similarity": similarity,
                "exact_match": similarity == 1.0,
            }
        )
    return tuple(rows)


def summarize_lexicon(best_similarities: Sequence[float]) -> LexiconSummary:
    scores = np.asarray(best_similarities, dtype=np.float64)
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("best similarities must be a non-empty one-dimensional array")
    tail_counts = [int(np.count_nonzero(scores >= value)) for value in TAIL_THRESHOLDS]
    return LexiconSummary(
        exact_match_word_count=int(np.count_nonzero(scores == 1.0)),
        tail_count_ge_0_80=tail_counts[0],
        tail_count_ge_0_85=tail_counts[1],
        tail_count_ge_0_90=tail_counts[2],
        tail_count_ge_0_95=tail_counts[3],
        mean_nearest_similarity=float(scores.mean()),
        median_nearest_similarity=float(np.median(scores)),
        percentile_95_nearest_similarity=float(np.percentile(scores, 95)),
    )


def empirical_probability(real_value: float, null_values: Sequence[float]) -> float:
    values = np.asarray(null_values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("null values must be a non-empty one-dimensional array")
    return float((1 + np.count_nonzero(values >= real_value)) / (1 + values.size))


def statistic_calibration(
    real: LexiconSummary,
    null: Sequence[LexiconSummary],
) -> tuple[dict[str, object], ...]:
    if not null:
        raise ValueError("null summaries must not be empty")
    rows = []
    for field in _STATISTIC_FIELDS:
        real_value = float(getattr(real, field))
        values = np.asarray([getattr(item, field) for item in null], dtype=np.float64)
        rows.append(
            {
                "statistic": field,
                "real_value": real_value,
                "null_mean": float(values.mean()),
                "null_median": float(np.median(values)),
                "null_standard_deviation": float(values.std(ddof=0)),
                "null_percentile_2_5": float(np.percentile(values, 2.5)),
                "null_percentile_97_5": float(np.percentile(values, 97.5)),
                "empirical_probability": empirical_probability(real_value, values),
            }
        )
    return tuple(rows)


def length_conditioned_tail_probabilities(
    real_scores: Sequence[float],
    word_lengths: Sequence[int],
    null_maxima: np.ndarray,
) -> np.ndarray:
    scores = np.asarray(real_scores, dtype=np.float64)
    lengths = np.asarray(word_lengths, dtype=np.int16)
    null = np.asarray(null_maxima, dtype=np.float64)
    if null.ndim != 2 or null.shape[1] != scores.size or scores.size != lengths.size:
        raise ValueError("real scores, lengths, and null maxima have incompatible shapes")
    output = np.empty(scores.size, dtype=np.float64)
    for length in np.unique(lengths):
        mask = lengths == length
        pooled = null[:, mask].reshape(-1)
        for index in np.flatnonzero(mask):
            output[index] = (
                1 + np.count_nonzero(pooled >= scores[index])
            ) / (1 + pooled.size)
    return output


def length_stratification(
    real_scores: Sequence[float],
    word_lengths: Sequence[int],
    null_maxima: np.ndarray,
) -> tuple[dict[str, object], ...]:
    real = np.asarray(real_scores, dtype=np.float64)
    lengths = np.asarray(word_lengths, dtype=np.int16)
    null = np.asarray(null_maxima, dtype=np.float64)
    if null.ndim != 2 or null.shape[1] != real.size or real.size != lengths.size:
        raise ValueError("real scores, lengths, and null maxima have incompatible shapes")
    rows = []
    for length in np.unique(lengths):
        mask = lengths == length
        real_values = real[mask]
        pooled = null[:, mask].reshape(-1)
        replicate_exact_counts = np.count_nonzero(null[:, mask] == 1.0, axis=1)
        rows.append(
            {
                "length": int(length),
                "real_word_count": int(mask.sum()),
                "null_mean_nearest_similarity": float(pooled.mean()),
                "null_median_nearest_similarity": float(np.median(pooled)),
                "null_percentile_95_nearest_similarity": float(
                    np.percentile(pooled, 95)
                ),
                "real_mean_nearest_similarity": float(real_values.mean()),
                "real_median_nearest_similarity": float(np.median(real_values)),
                "real_exact_match_count": int(np.count_nonzero(real_values == 1.0)),
                "null_expected_exact_match_count": float(
                    replicate_exact_counts.mean()
                ),
            }
        )
    return tuple(rows)


def survival_curves(
    real_scores: Sequence[float],
    null_maxima: np.ndarray,
    grid: Sequence[float] = SURVIVAL_GRID,
) -> tuple[dict[str, object], ...]:
    real = np.asarray(real_scores, dtype=np.float64)
    null = np.asarray(null_maxima, dtype=np.float64)
    thresholds = np.asarray(grid, dtype=np.float64)
    null_fractions = np.asarray(
        [(null >= threshold).mean(axis=1) for threshold in thresholds]
    ).T
    return tuple(
        {
            "threshold": float(threshold),
            "real_fraction": float(np.mean(real >= threshold)),
            "null_median_fraction": float(np.median(null_fractions[:, index])),
            "null_percentile_2_5_fraction": float(
                np.percentile(null_fractions[:, index], 2.5)
            ),
            "null_percentile_97_5_fraction": float(
                np.percentile(null_fractions[:, index], 97.5)
            ),
        }
        for index, threshold in enumerate(thresholds)
    )


def _summary_mapping(
    summary: LexiconSummary,
    *,
    replicate_index: int,
    child_seed: int,
    repair_attempts: int,
    restart_count: int,
) -> dict[str, object]:
    return {
        "replicate_index": replicate_index,
        "child_seed": child_seed,
        "repair_attempts": repair_attempts,
        "restart_count": restart_count,
        **asdict(summary),
    }


def _csv_bytes(rows: Sequence[Mapping[str, object]]) -> bytes:
    if not rows:
        raise ValueError("cannot serialize an empty CSV")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _npz_bytes(**arrays: np.ndarray) -> bytes:
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    return stream.getvalue()


def _atomic_write(path: Path, data: bytes, *, immutable: bool = False) -> str:
    digest = hashlib.sha256(data).hexdigest()
    if immutable and path.exists():
        existing, _ = sha256_file(path)
        if existing != digest:
            raise RuntimeError(f"immutable null cache mismatch: {path}")
        return existing
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{path.name}.",
            suffix=".part",
            dir=path.parent,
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
    return digest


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


def _run_identity(
    canonical_sha256: str,
    external_sha256: str,
    target_count: int,
    replicate_count: int,
    master_seed: int,
) -> str:
    data = json.dumps(
        {
            "canonical_sha256": canonical_sha256,
            "external_sha256": external_sha256,
            "generator_version": NULL_GENERATOR_VERSION,
            "master_seed": master_seed,
            "metric_version": METRIC_VERSION,
            "null_model": NULL_MODEL_ID,
            "replicate_count": replicate_count,
            "target_count": target_count,
            "view_version": VIEW_VERSION,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def manifest_bytes(manifest: Mapping[str, object]) -> bytes:
    return (
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def run_null_calibration(
    canonical_population: CanonicalPopulation,
    external_population: ExternalPopulation,
    *,
    replicate_count: int = DEFAULT_REPLICATES,
    master_seed: int = MASTER_SEED,
    workers: int = 1,
    output_directory: Path | None = None,
    cache_directory: Path | None = None,
    timestamp: str | None = None,
    git_commit: str | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> NullRunArtifacts:
    """Run and persist canonical_unigram_null_v0 without full pair matrices."""

    if replicate_count < 1:
        raise ValueError("replicate_count must be positive")
    if canonical_population.snapshot is None or external_population.snapshot is None:
        raise ValueError("content-addressed population snapshots are required")

    canonical_forms = tuple(
        str(casefold_view(entry.canonical_form).value)
        for entry in canonical_population.entries
    )
    if len(canonical_forms) != len(set(canonical_forms)):
        raise ValueError("canonical comparison forms must be unique")
    word_lengths = np.asarray(tuple(map(len, canonical_forms)), dtype=np.int16)
    character_counts = dict(sorted(Counter("".join(canonical_forms)).items()))
    target = build_patten_comparison_target(external_population.lexemes)
    identity = _run_identity(
        canonical_population.snapshot.sha256,
        external_population.snapshot.sha256,
        len(target.comparison_strings),
        replicate_count,
        master_seed,
    )
    cache = cache_directory or (
        config.CACHE_ROOT
        / "nulls"
        / NULL_MODEL_ID
        / f"sha256-{identity}"
    )
    output = output_directory or config.RUNS_ROOT / "null_v0"
    maxima_path = cache / "null_word_maxima.npz"
    baseline_path = output / "real_baseline.csv"
    summaries_path = output / "null_replicate_summaries.csv"
    manifest_path = output / "null_manifest.json"

    baseline_rows = list(
        real_nearest_neighbor_rows(
            canonical_population.entries, target, workers=workers
        )
    )
    real_scores = np.asarray(
        [row["best_edit_similarity"] for row in baseline_rows], dtype=np.float64
    )
    maxima = np.empty((replicate_count, len(canonical_forms)), dtype=np.float64)
    child_seeds = np.empty(replicate_count, dtype=np.uint64)
    repair_attempts = np.empty(replicate_count, dtype=np.int32)
    restart_counts = np.empty(replicate_count, dtype=np.int16)
    benchmark_count = min(10, replicate_count)
    benchmark_elapsed = 0.0
    started = time.perf_counter()

    for replicate_index in range(replicate_count):
        synthetic = generate_synthetic_lexicon(
            canonical_forms,
            replicate_index,
            master_seed=master_seed,
        )
        maxima[replicate_index] = exact_nearest_similarities(
            synthetic.forms, target.comparison_strings, workers=workers
        )
        child_seeds[replicate_index] = synthetic.child_seed
        repair_attempts[replicate_index] = synthetic.repair_attempts
        restart_counts[replicate_index] = synthetic.restart_count
        if replicate_index + 1 == benchmark_count:
            benchmark_elapsed = time.perf_counter() - started
        if progress is not None:
            progress(replicate_index + 1, replicate_count)
    runtime = time.perf_counter() - started

    null_summaries = tuple(summarize_lexicon(row) for row in maxima)
    real_summary = summarize_lexicon(real_scores)
    tail_probabilities = length_conditioned_tail_probabilities(
        real_scores, word_lengths, maxima
    )
    for row, probability in zip(baseline_rows, tail_probabilities, strict=True):
        row["length_conditioned_tail_probability"] = float(probability)

    summary_rows = tuple(
        _summary_mapping(
            summary,
            replicate_index=index,
            child_seed=int(child_seeds[index]),
            repair_attempts=int(repair_attempts[index]),
            restart_count=int(restart_counts[index]),
        )
        for index, summary in enumerate(null_summaries)
    )
    maxima_hash = _atomic_write(
        maxima_path,
        _npz_bytes(
            best_similarity=maxima,
            word_lengths=word_lengths,
            child_seeds=child_seeds,
            repair_attempts=repair_attempts,
            restart_counts=restart_counts,
            survival_grid=np.asarray(SURVIVAL_GRID, dtype=np.float64),
        ),
        immutable=True,
    )
    baseline_hash = _atomic_write(baseline_path, _csv_bytes(baseline_rows))
    summaries_hash = _atomic_write(summaries_path, _csv_bytes(summary_rows))

    calibrations = statistic_calibration(real_summary, null_summaries)
    length_rows = length_stratification(real_scores, word_lengths, maxima)
    survival_rows = survival_curves(real_scores, maxima)
    benchmark_projected = benchmark_elapsed / benchmark_count * replicate_count
    comparisons_per_replicate = len(canonical_forms) * len(target.comparison_strings)
    manifest: dict[str, object] = {
        "schema_version": 1,
        "experiment": "enochian_patten_null_calibration_v0",
        "methodological_status": "first_null_calibration_not_final_confirmation",
        "null_model": {
            "id": NULL_MODEL_ID,
            "version": NULL_MODEL_VERSION,
            "generator_version": NULL_GENERATOR_VERSION,
            "preserves": [
                "word_count",
                "word_length_multiset",
                "character_inventory",
                "exact_global_character_counts",
                "within_replicate_form_uniqueness",
            ],
            "destroys": [
                "actual_words",
                "within_word_letter_order",
                "bigram_structure",
                "trigram_structure",
                "morphological_structure",
                "lexical_semantics",
            ],
            "generator_algorithm": (
                "shuffle exact concatenated character multiset; partition in canonical "
                "slot order; repair duplicate forms with collision-reducing cross-slot "
                "character swaps; restart the complete shuffle only if repair is exhausted"
            ),
        },
        "generated_at": timestamp or datetime.now(UTC).isoformat(),
        "git_commit": git_commit or _git_commit(),
        "run_identity_sha256": identity,
        "configuration": {
            "master_seed": master_seed,
            "replicate_count": replicate_count,
            "completed_replicates": replicate_count,
            "all_requested_replicates_completed": True,
            "workers": workers,
            "comparison_view": "casefold",
            "comparison_view_version": VIEW_VERSION,
            "metric": "normalized_levenshtein_similarity",
            "metric_version": METRIC_VERSION,
            "metric_formula": "1 - edit_distance / max(len(left), len(right))",
            "tail_thresholds": list(TAIL_THRESHOLDS),
            "survival_grid": list(SURVIVAL_GRID),
            "percentile_method": "numpy_linear",
        },
        "datasets": {
            "enochian_canonical": {
                "sha256": canonical_population.snapshot.sha256,
                "path": str(canonical_population.snapshot.path),
                "word_count": len(canonical_forms),
                "unique_form_count": len(set(canonical_forms)),
                "character_inventory": sorted(character_counts),
                "global_character_counts": character_counts,
                "word_length_distribution": {
                    str(length): count
                    for length, count in sorted(Counter(word_lengths).items())
                },
            },
            "patten_external_v0": {
                "sha256": external_population.snapshot.sha256,
                "path": str(external_population.snapshot.path),
                "external_lexeme_records": target.external_record_count,
                "unique_casefold_comparison_strings": len(
                    target.comparison_strings
                ),
            },
        },
        "performance": {
            "benchmark_replicates": benchmark_count,
            "benchmark_elapsed_seconds": benchmark_elapsed,
            "projected_full_runtime_seconds": benchmark_projected,
            "full_runtime_seconds": runtime,
            "seconds_per_replicate": runtime / replicate_count,
            "exact_comparisons_per_replicate": comparisons_per_replicate,
            "exact_search": "rapidfuzz.process.cdist normalized Levenshtein",
            "parallelism": (
                "RapidFuzz all available native workers" if workers == -1 else workers
            ),
        },
        "uniqueness_repair": {
            "replicates_requiring_repair": int(
                np.count_nonzero(repair_attempts)
            ),
            "total_repair_attempts": int(repair_attempts.sum()),
            "replicates_requiring_restart": int(np.count_nonzero(restart_counts)),
            "total_restarts": int(restart_counts.sum()),
            "failure_count": 0,
            "failure_rate": 0.0,
        },
        "real_summary": asdict(real_summary),
        "statistic_calibration": list(calibrations),
        "length_stratification": list(length_rows),
        "survival_curve": list(survival_rows),
        "outputs": {
            "real_baseline": {
                "path": str(baseline_path),
                "sha256": baseline_hash,
            },
            "null_replicate_summaries": {
                "path": str(summaries_path),
                "sha256": summaries_hash,
            },
            "null_word_maxima": {
                "path": str(maxima_path),
                "sha256": maxima_hash,
                "shape": list(maxima.shape),
                "dtype": str(maxima.dtype),
            },
        },
    }
    manifest_hash = _atomic_write(manifest_path, manifest_bytes(manifest))
    return NullRunArtifacts(
        manifest_path,
        baseline_path,
        summaries_path,
        maxima_path,
        manifest_hash,
        baseline_hash,
        summaries_hash,
        maxima_hash,
        manifest,
    )


def run_default_null_calibration(**kwargs: object) -> NullRunArtifacts:
    canonical, external = load_default_populations()
    return run_null_calibration(canonical, external, **kwargs)


def load_null_run(manifest_path: Path | None = None) -> LoadedNullRun:
    path = manifest_path or config.RUNS_ROOT / "null_v0" / "null_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("experiment") != "enochian_patten_null_calibration_v0":
        raise ValueError(f"unexpected null-run manifest: {path}")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise ValueError("null-run manifest has no outputs mapping")

    def verified_path(key: str) -> Path:
        value = outputs.get(key)
        if not isinstance(value, dict):
            raise ValueError(f"null-run output {key!r} is malformed")
        output_path = Path(str(value.get("path", "")))
        digest, _ = sha256_file(output_path)
        if digest != value.get("sha256"):
            raise ValueError(f"null-run output checksum mismatch: {output_path}")
        return output_path

    baseline = verified_path("real_baseline")
    summaries = verified_path("null_replicate_summaries")
    maxima = verified_path("null_word_maxima")
    with np.load(maxima, allow_pickle=False) as arrays:
        loaded = {name: arrays[name].copy() for name in arrays.files}
    return LoadedNullRun(
        path,
        manifest,
        baseline,
        summaries,
        maxima,
        loaded["best_similarity"],
        loaded["word_lengths"],
        loaded["child_seeds"],
        loaded["repair_attempts"],
        loaded["restart_counts"],
        loaded["survival_grid"],
    )


__all__ = [
    "DEFAULT_REPLICATES",
    "MASTER_SEED",
    "NULL_GENERATOR_VERSION",
    "NULL_MODEL_ID",
    "NULL_MODEL_VERSION",
    "SURVIVAL_GRID",
    "TAIL_THRESHOLDS",
    "LexiconSummary",
    "LoadedNullRun",
    "NullRunArtifacts",
    "PattenComparisonTarget",
    "SyntheticLexicon",
    "build_patten_comparison_target",
    "derive_child_seed",
    "empirical_probability",
    "exact_nearest_similarities",
    "generate_synthetic_lexicon",
    "length_conditioned_tail_probabilities",
    "length_stratification",
    "load_null_run",
    "manifest_bytes",
    "real_nearest_neighbor_rows",
    "run_default_null_calibration",
    "run_null_calibration",
    "statistic_calibration",
    "summarize_lexicon",
    "survival_curves",
]
