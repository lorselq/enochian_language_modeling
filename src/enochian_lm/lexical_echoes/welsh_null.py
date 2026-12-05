"""Canonical Enochian calibration against frozen Salesbury 1547 Welsh."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from rapidfuzz.distance import Levenshtein as RapidLevenshtein

from . import config
from .acquisition import sha256_file
from .discovery import METRIC_VERSION, VIEW_VERSION, casefold_view
from .english_null import (
    build_exact_search_index,
    exact_nearest_english,
    reference_nearest_scores,
)
from .external_sources import (
    LATIN_VIEW_ID,
    LATIN_VIEW_VERSION,
    load_comparison_snapshot,
)
from .higher_order_null import (
    GENERATOR_VERSION,
    MODEL_ID as SECOND_ORDER_MODEL_ID,
    fit_second_order_markov,
    generate_second_order_markov,
)
from .models import ExternalComparisonForm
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
from .sources import get_primary_artifact, get_source, load_source_manifest


EXPERIMENT_ID = "salesbury_welsh_null_v1"
SOURCE_ID = "leme_salesbury_1547"
GREEK_SOURCE_ID = "stephanus_tr_1550_greek"
DEFAULT_REPLICATES = 1_000
FREEZE_MIN_LENGTH = 4
FREEZE_MIN_EDIT_SIMILARITY = 0.80
SEARCH_IMPLEMENTATION_VERSION = "exact_length_bucket_rapidfuzz_v1"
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
class FrozenWelshTarget:
    records: tuple[ExternalComparisonForm, ...]
    comparison_strings: tuple[str, ...]
    snapshot_path: Path
    snapshot_sha256: str
    view_id: str
    view_version: str
    raw_record_count: int
    excluded_count: int
    audit: tuple[tuple[str, int], ...]
    multisource_manifest_path: Path
    multisource_manifest_sha256: str
    source_artifacts: tuple[dict[str, object], ...]


@dataclass(frozen=True, slots=True)
class WelshNullArtifacts:
    manifest_path: Path
    real_baseline_path: Path
    replicate_summaries_path: Path
    global_summary_path: Path
    length_summary_path: Path
    candidate_calibration_path: Path
    maxima_path: Path
    observed_before_null_path: Path
    target_audit_path: Path
    manifest_sha256: str
    manifest: dict[str, object]


@dataclass(frozen=True, slots=True)
class LoadedWelshNull:
    manifest_path: Path
    manifest: dict[str, object]
    real_baseline_path: Path
    replicate_summaries_path: Path
    global_summary_path: Path
    length_summary_path: Path
    candidate_calibration_path: Path
    maxima_path: Path
    observed_before_null_path: Path
    target_audit_path: Path
    maxima: np.ndarray
    word_lengths: np.ndarray


def _default_paths() -> tuple[Path, Path]:
    return (
        config.RUNS_ROOT / "multisource_exploratory_v1" / "run_manifest.json",
        config.CACHE_ROOT
        / "datasets"
        / "multisource_v1"
        / SOURCE_ID
        / "population_index.json",
    )


def comparison_string_sha256(strings: Sequence[str]) -> str:
    return hashlib.sha256(("\n".join(strings) + "\n").encode()).hexdigest()


def load_frozen_welsh_target(
    *,
    multisource_manifest_path: Path | None = None,
    population_index_path: Path | None = None,
) -> FrozenWelshTarget:
    """Load and verify the exact Salesbury strings searched in Milestone 3."""

    default_run, default_index = _default_paths()
    run_path = multisource_manifest_path or default_run
    index_path = population_index_path or default_index
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if run.get("experiment") != "multisource_exploratory_v1":
        raise ValueError(f"unexpected multisource manifest: {run_path}")
    run_hash, _ = sha256_file(run_path)
    summary_item = run["outputs"]["source_population_summary.csv"]
    summary_path = Path(summary_item["path"])
    if sha256_file(summary_path)[0] != summary_item["sha256"]:
        raise ValueError("Milestone 3 source-population summary checksum mismatch")
    with summary_path.open(encoding="utf-8", newline="") as stream:
        summary = next(
            (row for row in csv.DictReader(stream) if row["source_id"] == SOURCE_ID),
            None,
        )
    if summary is None:
        raise ValueError("Milestone 3 has no frozen Salesbury source arm")

    index = json.loads(index_path.read_text(encoding="utf-8"))
    snapshot = index["snapshot"]
    snapshot_path = Path(snapshot["path"])
    view = tuple(tuple(item) for item in index["comparison_views"])
    expected_view = ((LATIN_VIEW_ID, LATIN_VIEW_VERSION),)
    if view != expected_view:
        raise ValueError(f"unexpected frozen Salesbury comparison view: {view}")
    if (
        summary["population_sha256"] != snapshot["sha256"]
        or int(summary["clean_comparison_forms"]) != int(snapshot["record_count"])
        or json.loads(summary["comparison_views"]) != [list(expected_view[0])]
    ):
        raise ValueError("Salesbury population index differs from Milestone 3 summary")
    if sha256_file(snapshot_path)[0] != snapshot["sha256"]:
        raise ValueError("frozen Salesbury population checksum mismatch")

    records = load_comparison_snapshot(snapshot_path)
    strings = tuple(record.comparison_form for record in records)
    if (
        len(records) != int(snapshot["record_count"])
        or len(strings) != len(set(strings))
        or strings != tuple(sorted(strings))
        or any(
            record.source_id != SOURCE_ID
            or record.view_id != LATIN_VIEW_ID
            or record.view_version != LATIN_VIEW_VERSION
            for record in records
        )
    ):
        raise ValueError("Salesbury target differs from frozen snapshot")
    return FrozenWelshTarget(
        records=records,
        comparison_strings=strings,
        snapshot_path=snapshot_path,
        snapshot_sha256=str(snapshot["sha256"]),
        view_id=LATIN_VIEW_ID,
        view_version=LATIN_VIEW_VERSION,
        raw_record_count=int(index["raw_record_count"]),
        excluded_count=int(index["excluded_count"]),
        audit=tuple((str(key), int(value)) for key, value in index["audit"]),
        multisource_manifest_path=run_path,
        multisource_manifest_sha256=run_hash,
        source_artifacts=tuple(run["source_artifacts"][SOURCE_ID]),
    )


def salesbury_artifact_path() -> Path:
    source = get_source(load_source_manifest(), SOURCE_ID)
    return config.artifact_cache_path(source, get_primary_artifact(source))


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def audit_salesbury_target(
    target: FrozenWelshTarget, artifact_path: Path
) -> dict[str, object]:
    """Describe frozen source structure without creating a different target."""

    root = ET.parse(artifact_path).getroot()
    entries = tuple(item for item in root.iter() if _local(item.tag) == "wordentry")
    forms = tuple(
        next((child for child in entry if _local(child.tag) == "form"), None)
        for entry in entries
    )
    explanations = tuple(
        next((child for child in entry if _local(child.tag) == "xpln"), None)
        for entry in entries
    )
    raw_forms = tuple("".join(form.itertext()) if form is not None else "" for form in forms)
    inline_headword_tags = Counter(
        _local(child.tag)
        for form in forms
        if form is not None
        for child in form.iter()
        if child is not form
    )
    inline_explanation_tags = Counter(
        _local(child.tag)
        for explanation in explanations
        if explanation is not None
        for child in explanation.iter()
        if child is not explanation
    )
    duplicate_records = tuple(
        record for record in target.records if len(record.source_record_ids) > 1
    )
    return {
        "artifact_path": str(artifact_path),
        "artifact_sha256": sha256_file(artifact_path)[0],
        "structural_wordentries": len(entries),
        "one_form_per_wordentry": all(
            sum(_local(child.tag) == "form" for child in entry) == 1
            for entry in entries
        ),
        "empty_headword_forms": sum(not value.strip() for value in raw_forms),
        "usable_source_records": target.raw_record_count,
        "unique_comparison_forms": len(target.records),
        "comparison_forms_with_multiple_source_records": len(duplicate_records),
        "extra_source_records_collapsed_by_deduplication": sum(
            len(record.source_record_ids) - 1 for record in duplicate_records
        ),
        "headwords_with_whitespace": sum(
            any(character.isspace() for character in value.strip())
            for value in raw_forms
        ),
        "headwords_with_newlines": sum("\n" in value for value in raw_forms),
        "headwords_with_punctuation": sum(
            any(not (character.isalpha() or character.isspace()) for character in value)
            for value in raw_forms
        ),
        "headwords_with_apparent_ne_or_slash_alternatives": sum(
            " ne " in f" {value.casefold()} " or "/" in value for value in raw_forms
        ),
        "headwords_with_inline_markup": sum(
            bool(tuple(form)) for form in forms if form is not None
        ),
        "inline_headword_tags": dict(sorted(inline_headword_tags.items())),
        "inline_explanation_tags": dict(sorted(inline_explanation_tags.items())),
        "headwords_with_damage_markup": inline_headword_tags["damage"],
        "headwords_with_expansion_markup": inline_headword_tags["expan"],
        "headwords_with_non_welsh_lang": sum(
            form is not None and form.get("lang") != "we" for form in forms
        ),
        "explanations_with_non_english_lang": sum(
            explanation is not None and explanation.get("lang") != "en"
            for explanation in explanations
        ),
        "entries_without_explanation_text": sum(
            explanation is None or not "".join(explanation.itertext()).strip()
            for explanation in explanations
        ),
        "xref_or_ref_elements": sum(
            _local(item.tag) in {"xref", "ref"} for item in root.iter()
        ),
        "minimum_comparison_length": min(map(len, target.comparison_strings)),
        "maximum_comparison_length": max(map(len, target.comparison_strings)),
        "target_correction_required": False,
        "decision": (
            "retain the exact Milestone 3 target; source-defined multiword and "
            "alternative headword strings remain grouped under the frozen view"
        ),
    }


def freeze_milestone3_candidates(
    source_id: str,
    output_path: Path,
    *,
    multisource_manifest_path: Path | None = None,
    minimum_length: int = FREEZE_MIN_LENGTH,
    minimum_edit_similarity: float = FREEZE_MIN_EDIT_SIMILARITY,
) -> tuple[dict[str, str], ...]:
    """Freeze qualifying canonical rows before source-specific null scoring."""

    run_path = multisource_manifest_path or _default_paths()[0]
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run_hash = sha256_file(run_path)[0]
    filename = f"{source_id}_canonical_candidates.csv.gz"
    item = run["outputs"][filename]
    source_path = Path(item["path"])
    if sha256_file(source_path)[0] != item["sha256"]:
        raise ValueError(f"Milestone 3 candidate checksum mismatch: {source_path}")
    with gzip.open(source_path, "rt", encoding="utf-8", newline="") as stream:
        rows = [
            {
                **row,
                "candidate_state": f"observed_before_{'welsh' if source_id == SOURCE_ID else 'greek'}_null",
                "freeze_criterion": (
                    f"enochian_length>={minimum_length};edit_similarity>="
                    f"{minimum_edit_similarity:.2f}"
                ),
                "source_export_sha256": str(item["sha256"]),
                "multisource_manifest_sha256": run_hash,
            }
            for row in csv.DictReader(stream)
            if int(row["enochian_length"]) >= minimum_length
            and float(row["edit_similarity"]) >= minimum_edit_similarity
        ]
    if not rows:
        raise ValueError(f"candidate freeze is empty for {source_id}")
    rows.sort(
        key=lambda row: (
            row["canonical_form"],
            -float(row["edit_similarity"]),
            row["external_comparison_form"],
            row["candidate_id"],
        )
    )
    _atomic_write(output_path, _csv_bytes(rows), immutable=True)
    return tuple(rows)


def _primary_metadata(record: ExternalComparisonForm) -> dict[str, object]:
    values = [json.loads(value) for _, value in record.metadata]
    return min(values, key=lambda item: int(item.get("source_order", 10**9)))


def _candidate_id(canonical_id: str, comparison_form_id: str) -> str:
    value = f"{EXPERIMENT_ID}\0{canonical_id}\0{comparison_form_id}"
    return f"lexical_echo:{EXPERIMENT_ID}:" + hashlib.sha256(value.encode()).hexdigest()


def _real_rows(
    population: CanonicalPopulation,
    target: FrozenWelshTarget,
    similarities: np.ndarray,
    target_indices: np.ndarray,
    observed_pairs: set[tuple[str, str]],
) -> tuple[dict[str, object], ...]:
    rows = []
    for entry, similarity, target_index in zip(
        population.entries, similarities, target_indices, strict=True
    ):
        form = str(casefold_view(entry.canonical_form).value)
        record = target.records[int(target_index)]
        metadata = _primary_metadata(record)
        rows.append(
            {
                "candidate_id": _candidate_id(entry.canonical_id, record.comparison_form_id),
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
                "best_welsh_form": record.comparison_form,
                "best_comparison_form_id": record.comparison_form_id,
                "raw_welsh_headwords_json": json.dumps(
                    record.raw_forms, ensure_ascii=False
                ),
                "salesbury_explanations_json": json.dumps(
                    record.contexts, ensure_ascii=False
                ),
                "salesbury_explanation": record.contexts[0] if record.contexts else None,
                "raw_entry_xml": metadata.get("raw_entry_xml"),
                "source_order": metadata.get("source_order"),
                "word_group": metadata.get("word_group"),
                "page": metadata.get("page"),
                "source_locators_json": json.dumps(record.locators),
                "comparison_view_id": record.view_id,
                "comparison_view_version": record.view_version,
                "raw_edit_distance": int(
                    RapidLevenshtein.distance(form, record.comparison_form)
                ),
                "best_edit_similarity": float(similarity),
                "exact_match": float(similarity) == 1.0,
                "status": (
                    "observed_before_welsh_null"
                    if (entry.canonical_form.casefold(), record.comparison_form)
                    in observed_pairs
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


def run_welsh_null(
    canonical: CanonicalPopulation,
    target: FrozenWelshTarget,
    *,
    observed_before_null_path: Path,
    artifact_path: Path,
    replicate_count: int = DEFAULT_REPLICATES,
    master_seed: int = MASTER_SEED,
    workers: int = -1,
    batch_size: int = 128,
    output_directory: Path | None = None,
    timestamp: str | None = None,
    git_commit: str | None = None,
    verify_english_reference: bool = True,
    progress: Callable[[str, int, int], None] | None = None,
) -> WelshNullArtifacts:
    if replicate_count < 1:
        raise ValueError("replicate_count must be positive")
    if canonical.snapshot is None:
        raise ValueError("content-addressed canonical snapshot is required")
    observed_hash = sha256_file(observed_before_null_path)[0]
    with observed_before_null_path.open(encoding="utf-8", newline="") as stream:
        observed_rows = tuple(csv.DictReader(stream))
    observed_pairs = {
        (row["canonical_form"].casefold(), row["external_comparison_form"])
        for row in observed_rows
    }
    canonical_forms = tuple(
        str(casefold_view(entry.canonical_form).value) for entry in canonical.entries
    )
    lengths = np.asarray(tuple(map(len, canonical_forms)), dtype=np.int16)
    target_hash = comparison_string_sha256(target.comparison_strings)
    target_audit = audit_salesbury_target(target, artifact_path)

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
        raise RuntimeError("optimized Welsh search differs from exhaustive reference")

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
    for replicate_index in range(replicate_count):
        generated.append(
            generate_second_order_markov(
                canonical_forms, model, replicate_index, master_seed=master_seed
            )
        )
        if progress is not None:
            progress("generate", replicate_index + 1, replicate_count)
    generation_seconds = time.perf_counter() - generation_started

    reference_verification: dict[str, object] = {"performed": False}
    english_manifest_path = config.RUNS_ROOT / "eebo_english_null_v1" / "english_null_manifest.json"
    if verify_english_reference and english_manifest_path.is_file():
        english_manifest = json.loads(english_manifest_path.read_text(encoding="utf-8"))
        maxima_item = english_manifest["outputs"]["maxima"]
        with np.load(Path(maxima_item["path"]), allow_pickle=False) as arrays:
            old_seeds = arrays["child_seeds"]
            old_rejections = arrays["collision_rejections"]
        compatible = (
            english_manifest["canonical"]["snapshot_sha256"] == canonical.snapshot.sha256
            and english_manifest["generator"]["model_id"] == SECOND_ORDER_MODEL_ID
            and english_manifest["generator"]["version"] == GENERATOR_VERSION
            and english_manifest["master_seed"] == master_seed
            and english_manifest["replicate_count"] == replicate_count
        )
        if compatible:
            seeds = np.asarray([item.child_seed for item in generated], dtype=np.uint64)
            rejections = np.asarray(
                [item.collision_rejections for item in generated], dtype=np.int32
            )
            if not np.array_equal(seeds, old_seeds) or not np.array_equal(
                rejections, old_rejections
            ):
                raise RuntimeError("Welsh run did not regenerate the frozen synthetic reference")
            reference_verification = {
                "performed": True,
                "english_manifest_path": str(english_manifest_path),
                "english_manifest_sha256": sha256_file(english_manifest_path)[0],
                "child_seeds_identical": True,
                "collision_rejections_identical": True,
            }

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

    baseline_rows = _real_rows(
        canonical,
        target,
        real_search.best_similarity,
        real_search.best_target_index,
        observed_pairs,
    )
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
            SECOND_ORDER_MODEL_ID, real_statistics, replicate_rows
        )
        if row["statistic"] in PRIMARY_STATISTICS
    )
    length_rows = length_sensitivity_rows(
        SECOND_ORDER_MODEL_ID, real_search.best_similarity, lengths, maxima
    )
    tails = model_tail_probabilities(
        real_search.best_similarity, lengths, maxima, slot_specific=False
    )
    fwer = same_length_fwer_probabilities(
        real_search.best_similarity, lengths, maxima
    )
    candidate_rows = tuple(
        {
            **row,
            "length_conditioned_tail_probability": float(tail),
            "same_length_fwer_probability": float(familywise),
        }
        for row, tail, familywise in zip(baseline_rows, tails, fwer, strict=True)
    )

    output = output_directory or config.RUNS_ROOT / EXPERIMENT_ID
    output.mkdir(parents=True, exist_ok=True)
    identity = _identity(
        canonical.snapshot.sha256,
        target_hash,
        target.multisource_manifest_sha256,
        replicate_count,
        master_seed,
    )
    baseline_path = output / "welsh_real_baseline.csv"
    replicate_path = output / "welsh_null_replicate_summaries.csv"
    global_path = output / "welsh_global_summary.csv"
    length_path = output / "welsh_length_summary.csv"
    candidate_path = output / "welsh_candidate_calibration.csv"
    maxima_path = output / "welsh_null_maxima.npz"
    observed_output_path = output / "observed_before_welsh_null.csv"
    audit_path = output / "salesbury_target_audit.json"
    output_hashes = {
        "real_baseline": _atomic_write(baseline_path, _csv_bytes(baseline_rows)),
        "replicate_summaries": _atomic_write(
            replicate_path, _csv_bytes(replicate_rows)
        ),
        "global_summary": _atomic_write(global_path, _csv_bytes(global_rows)),
        "length_summary": _atomic_write(length_path, _csv_bytes(length_rows)),
        "candidate_calibration": _atomic_write(
            candidate_path, _csv_bytes(candidate_rows)
        ),
        "maxima": _atomic_write(
            maxima_path,
            _npz_bytes(
                best_similarity=maxima,
                word_lengths=lengths,
                child_seeds=np.asarray(
                    [lexicon.child_seed for lexicon in generated], dtype=np.uint64
                ),
                collision_rejections=np.asarray(
                    [lexicon.collision_rejections for lexicon in generated],
                    dtype=np.int32,
                ),
            ),
            immutable=True,
        ),
        "observed_before_null": _atomic_write(
            observed_output_path, observed_before_null_path.read_bytes(), immutable=True
        ),
        "target_audit": _atomic_write(
            audit_path, manifest_bytes(target_audit), immutable=True
        ),
    }
    validation_rows = tuple(
        structural_diagnostics(canonical_forms, item.forms)
        for item in benchmark_lexicons
    )
    performance = {
        "target_index_seconds": index_seconds,
        "real_exhaustive_reference_seconds": reference_seconds,
        "real_optimized_seconds": optimized_seconds,
        "real_logical_comparisons": len(canonical_forms)
        * len(target.comparison_strings),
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
        "full_runtime_seconds_excluding_target_load": (
            index_seconds
            + reference_seconds
            + optimized_seconds
            + generation_seconds
            + matching_seconds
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
        "run_identity_sha256": identity,
        "master_seed": master_seed,
        "replicate_count": replicate_count,
        "completed": True,
        "canonical": {
            "snapshot_sha256": canonical.snapshot.sha256,
            "word_count": len(canonical_forms),
            "population": "canonical_dictionary_only",
        },
        "salesbury_target": {
            "source_id": SOURCE_ID,
            "snapshot_path": str(target.snapshot_path),
            "snapshot_sha256": target.snapshot_sha256,
            "comparison_string_sha256": target_hash,
            "raw_record_count": target.raw_record_count,
            "excluded_count": target.excluded_count,
            "unique_count": len(target.comparison_strings),
            "view_id": target.view_id,
            "view_version": target.view_version,
            "multisource_manifest_path": str(target.multisource_manifest_path),
            "multisource_manifest_sha256": target.multisource_manifest_sha256,
            "artifacts": list(target.source_artifacts),
            "target_correction_required": False,
        },
        "candidate_freeze": {
            "path": str(observed_before_null_path),
            "sha256": observed_hash,
            "row_count": len(observed_rows),
            "minimum_enochian_length": FREEZE_MIN_LENGTH,
            "minimum_edit_similarity": FREEZE_MIN_EDIT_SIMILARITY,
            "created_before_null_scoring": True,
        },
        "generator": {
            "model_id": SECOND_ORDER_MODEL_ID,
            "version": GENERATOR_VERSION,
            "smoothing": "none",
            "backoff": "none",
            "length_conditioning": "exact",
            "fixed": [
                "word count",
                "canonical length multiset",
                "within-replicate uniqueness",
            ],
            "external_information_used": False,
            "total_collision_rejections": int(
                sum(lexicon.collision_rejections for lexicon in generated)
            ),
            "previous_reference_verification": reference_verification,
            "benchmark_structural_diagnostics": {
                key: float(np.mean([row[key] for row in validation_rows]))
                for key in validation_rows[0]
            },
        },
        "search": {
            "design": "full_exact_maxima",
            "metric": "normalized_levenshtein_similarity",
            "formula": "1 - edit_distance / max(len(left), len(right))",
            "metric_version": METRIC_VERSION,
            "enochian_view_id": "casefold",
            "enochian_view_version": VIEW_VERSION,
            "implementation": SEARCH_IMPLEMENTATION_VERSION,
            "reference_agreement": True,
            "semantic_or_context_inputs_used": False,
            "substitution_variants_used": False,
            "lingpy_used": False,
        },
        "primary_statistics": list(PRIMARY_STATISTICS),
        "real_statistics": real_statistics,
        "global_calibration": list(global_rows),
        "length_calibration": list(length_rows),
        "performance": performance,
        "outputs": {
            "real_baseline": {
                "path": str(baseline_path),
                "sha256": output_hashes["real_baseline"],
            },
            "replicate_summaries": {
                "path": str(replicate_path),
                "sha256": output_hashes["replicate_summaries"],
            },
            "global_summary": {
                "path": str(global_path),
                "sha256": output_hashes["global_summary"],
            },
            "length_summary": {
                "path": str(length_path),
                "sha256": output_hashes["length_summary"],
            },
            "candidate_calibration": {
                "path": str(candidate_path),
                "sha256": output_hashes["candidate_calibration"],
            },
            "maxima": {
                "path": str(maxima_path),
                "sha256": output_hashes["maxima"],
                "shape": list(maxima.shape),
            },
            "observed_before_null": {
                "path": str(observed_output_path),
                "sha256": output_hashes["observed_before_null"],
            },
            "target_audit": {
                "path": str(audit_path),
                "sha256": output_hashes["target_audit"],
            },
        },
    }
    manifest_path = output / "welsh_null_manifest.json"
    manifest_hash = _atomic_write(manifest_path, manifest_bytes(manifest))
    return WelshNullArtifacts(
        manifest_path,
        baseline_path,
        replicate_path,
        global_path,
        length_path,
        candidate_path,
        maxima_path,
        observed_output_path,
        audit_path,
        manifest_hash,
        manifest,
    )


def run_default_welsh_null(**kwargs: object) -> WelshNullArtifacts:
    return run_welsh_null(
        create_canonical_snapshot(),
        load_frozen_welsh_target(),
        artifact_path=salesbury_artifact_path(),
        **kwargs,
    )


def load_welsh_null_run(manifest_path: Path | None = None) -> LoadedWelshNull:
    """Load the completed Welsh run and verify every declared output hash."""

    path = manifest_path or config.RUNS_ROOT / EXPERIMENT_ID / "welsh_null_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("experiment") != EXPERIMENT_ID or not manifest.get("completed"):
        raise ValueError(f"unexpected or incomplete Welsh-null manifest: {path}")

    def verified(name: str) -> Path:
        item = manifest["outputs"][name]
        output = Path(item["path"])
        if sha256_file(output)[0] != item["sha256"]:
            raise ValueError(f"Welsh-null output checksum mismatch: {output}")
        return output

    baseline = verified("real_baseline")
    replicates = verified("replicate_summaries")
    global_summary = verified("global_summary")
    length_summary = verified("length_summary")
    candidates = verified("candidate_calibration")
    maxima_path = verified("maxima")
    observed = verified("observed_before_null")
    audit = verified("target_audit")
    with np.load(maxima_path, allow_pickle=False) as arrays:
        maxima = arrays["best_similarity"].copy()
        lengths = arrays["word_lengths"].copy()
    return LoadedWelshNull(
        path,
        manifest,
        baseline,
        replicates,
        global_summary,
        length_summary,
        candidates,
        maxima_path,
        observed,
        audit,
        maxima,
        lengths,
    )


__all__ = [
    "DEFAULT_REPLICATES",
    "EXPERIMENT_ID",
    "FREEZE_MIN_EDIT_SIMILARITY",
    "FREEZE_MIN_LENGTH",
    "FrozenWelshTarget",
    "GREEK_SOURCE_ID",
    "LoadedWelshNull",
    "PRIMARY_STATISTICS",
    "SOURCE_ID",
    "WelshNullArtifacts",
    "audit_salesbury_target",
    "comparison_string_sha256",
    "freeze_milestone3_candidates",
    "load_frozen_welsh_target",
    "load_welsh_null_run",
    "run_default_welsh_null",
    "run_welsh_null",
    "salesbury_artifact_path",
]
