"""Shared exact calibration engine for canonical Enochian source arms."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .discovery import casefold_view
from .english_null import (
    ExactSearchResult,
    build_exact_search_index,
    exact_nearest_english,
    reference_nearest_scores,
)
from .higher_order_null import fit_second_order_markov, generate_second_order_markov
from .null_calibration import MASTER_SEED
from .null_sensitivity import (
    calibration_rows,
    length_sensitivity_rows,
    model_tail_probabilities,
    same_length_fwer_probabilities,
    sensitivity_statistics,
    structural_diagnostics,
)
from .populations import CanonicalPopulation


PRIMARY_STATISTICS = (
    "exact_match_word_count",
    "tail_count_ge_0_80",
    "tail_count_ge_0_85",
    "tail_count_ge_0_90",
    "mean_nearest_similarity",
    "median_nearest_similarity",
    "exact_match_count_length_ge_5",
)


@dataclass(frozen=True, slots=True)
class CanonicalSourceCalibration:
    canonical_forms: tuple[str, ...]
    word_lengths: np.ndarray
    real_search: ExactSearchResult
    null_maxima: np.ndarray
    child_seeds: np.ndarray
    collision_rejections: np.ndarray
    replicate_rows: tuple[dict[str, object], ...]
    global_rows: tuple[dict[str, object], ...]
    length_rows: tuple[dict[str, object], ...]
    tail_probabilities: np.ndarray
    same_length_fwer: np.ndarray
    real_statistics: dict[str, float | int]
    performance: dict[str, object]
    structural_validation: dict[str, float]


def calibrate_canonical_source(
    canonical: CanonicalPopulation,
    target_strings: Sequence[str],
    *,
    replicate_count: int = 1_000,
    master_seed: int = MASTER_SEED,
    workers: int = -1,
    batch_size: int = 128,
    previous_child_seeds: np.ndarray | None = None,
    previous_collision_rejections: np.ndarray | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> CanonicalSourceCalibration:
    """Run the frozen second-order null against one exact external target."""

    if replicate_count < 1:
        raise ValueError("replicate_count must be positive")
    if canonical.snapshot is None:
        raise ValueError("content-addressed canonical snapshot is required")
    targets = tuple(target_strings)
    if not targets or len(targets) != len(set(targets)):
        raise ValueError("target strings must be nonempty and unique")
    canonical_forms = tuple(
        str(casefold_view(entry.canonical_form).value) for entry in canonical.entries
    )
    lengths = np.asarray(tuple(map(len, canonical_forms)), dtype=np.int16)

    started = time.perf_counter()
    search_index = build_exact_search_index(targets)
    index_seconds = time.perf_counter() - started
    started = time.perf_counter()
    reference_real = reference_nearest_scores(canonical_forms, targets, workers=workers)
    reference_seconds = time.perf_counter() - started
    started = time.perf_counter()
    real_search = exact_nearest_english(
        canonical_forms, search_index, workers=workers, batch_size=batch_size
    )
    optimized_seconds = time.perf_counter() - started
    if not np.array_equal(reference_real, real_search.best_similarity):
        raise RuntimeError("optimized exact search differs from exhaustive reference")

    model = fit_second_order_markov(canonical_forms)
    benchmark_count = min(10, replicate_count)
    started = time.perf_counter()
    benchmark_lexicons = tuple(
        generate_second_order_markov(
            canonical_forms, model, index, master_seed=master_seed
        )
        for index in range(benchmark_count)
    )
    benchmark_generation_seconds = time.perf_counter() - started
    benchmark_unique = tuple(
        sorted({form for lexicon in benchmark_lexicons for form in lexicon.forms})
    )
    started = time.perf_counter()
    benchmark_search = exact_nearest_english(
        benchmark_unique, search_index, workers=workers, batch_size=batch_size
    )
    benchmark_matching_seconds = time.perf_counter() - started

    started = time.perf_counter()
    generated = []
    for replicate_index in range(replicate_count):
        generated.append(
            generate_second_order_markov(
                canonical_forms, model, replicate_index, master_seed=master_seed
            )
        )
        if progress is not None:
            progress("generate", replicate_index + 1, replicate_count)
    generation_seconds = time.perf_counter() - started
    child_seeds = np.asarray(
        [lexicon.child_seed for lexicon in generated], dtype=np.uint64
    )
    collision_rejections = np.asarray(
        [lexicon.collision_rejections for lexicon in generated], dtype=np.int32
    )
    if previous_child_seeds is not None and not np.array_equal(
        child_seeds, previous_child_seeds
    ):
        raise RuntimeError("child seeds differ from the frozen synthetic reference")
    if previous_collision_rejections is not None and not np.array_equal(
        collision_rejections, previous_collision_rejections
    ):
        raise RuntimeError("collision rejections differ from the frozen synthetic reference")

    unique_forms = tuple(sorted({form for lexicon in generated for form in lexicon.forms}))
    started = time.perf_counter()
    unique_search = exact_nearest_english(
        unique_forms, search_index, workers=workers, batch_size=batch_size
    )
    matching_seconds = time.perf_counter() - started
    score_by_form = dict(zip(unique_forms, unique_search.best_similarity, strict=True))
    maxima = np.asarray(
        [[score_by_form[form] for form in lexicon.forms] for lexicon in generated],
        dtype=np.float64,
    )
    if progress is not None:
        progress("match", replicate_count, replicate_count)

    real_statistics = sensitivity_statistics(real_search.best_similarity, lengths)
    replicate_rows = tuple(
        {
            "replicate_index": index,
            "child_seed": lexicon.child_seed,
            "collision_rejections": lexicon.collision_rejections,
            **sensitivity_statistics(scores, lengths),
        }
        for index, (lexicon, scores) in enumerate(zip(generated, maxima, strict=True))
    )
    global_rows = tuple(
        row
        for row in calibration_rows(
            "second_order_markov_null_v1", real_statistics, replicate_rows
        )
        if row["statistic"] in PRIMARY_STATISTICS
    )
    length_rows = length_sensitivity_rows(
        "second_order_markov_null_v1", real_search.best_similarity, lengths, maxima
    )
    tails = model_tail_probabilities(
        real_search.best_similarity, lengths, maxima, slot_specific=False
    )
    fwer = same_length_fwer_probabilities(
        real_search.best_similarity, lengths, maxima
    )
    validation = tuple(
        structural_diagnostics(canonical_forms, lexicon.forms)
        for lexicon in benchmark_lexicons
    )
    performance: dict[str, object] = {
        "target_index_seconds": index_seconds,
        "real_exhaustive_reference_seconds": reference_seconds,
        "real_optimized_seconds": optimized_seconds,
        "real_logical_comparisons": len(canonical_forms) * len(targets),
        "real_evaluated_pairs_after_length_bounds": real_search.evaluated_pairs,
        "benchmark_replicates": benchmark_count,
        "benchmark_generation_seconds": benchmark_generation_seconds,
        "benchmark_matching_seconds": benchmark_matching_seconds,
        "benchmark_total_seconds": benchmark_generation_seconds
        + benchmark_matching_seconds,
        "benchmark_evaluated_pairs": benchmark_search.evaluated_pairs,
        "projected_1000_seconds_without_cross_replicate_reuse": (
            (benchmark_generation_seconds + benchmark_matching_seconds)
            / benchmark_count
            * 1000
        ),
        "full_generation_seconds": generation_seconds,
        "full_matching_seconds": matching_seconds,
        "full_runtime_seconds_excluding_target_load": index_seconds
        + reference_seconds
        + optimized_seconds
        + generation_seconds
        + matching_seconds,
        "synthetic_slots": maxima.size,
        "unique_synthetic_forms_scored": len(unique_forms),
        "cross_replicate_reuse_fraction": 1 - len(unique_forms) / maxima.size,
        "full_evaluated_pairs_after_length_bounds_and_reuse": unique_search.evaluated_pairs,
        "workers": workers if workers != -1 else os.cpu_count(),
        "batch_size": batch_size,
    }
    structural_validation = {
        key: float(np.mean([row[key] for row in validation])) for key in validation[0]
    }
    return CanonicalSourceCalibration(
        canonical_forms,
        lengths,
        real_search,
        maxima,
        child_seeds,
        collision_rejections,
        replicate_rows,
        global_rows,
        length_rows,
        tails,
        fwer,
        real_statistics,
        performance,
        structural_validation,
    )


__all__ = [
    "CanonicalSourceCalibration",
    "PRIMARY_STATISTICS",
    "calibrate_canonical_source",
]
