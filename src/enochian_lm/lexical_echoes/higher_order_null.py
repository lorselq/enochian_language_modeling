"""Second-order Patten sensitivity for the two frozen longer-form endpoints."""

from __future__ import annotations

import csv
import functools
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from . import config
from .acquisition import sha256_file
from .discovery import METRIC_VERSION, VIEW_VERSION, casefold_view, load_default_populations
from .null_calibration import (
    MASTER_SEED,
    _atomic_write,
    _csv_bytes,
    _git_commit,
    _npz_bytes,
    build_patten_comparison_target,
    exact_nearest_similarities,
    generate_synthetic_lexicon,
    load_null_run,
    manifest_bytes,
    real_nearest_neighbor_rows,
)
from .null_sensitivity import (
    END,
    MARKOV_MODEL,
    GeneratedLexicon,
    _simulate_model,
    calibration_rows,
    derive_sensitivity_seed,
    fit_first_order_markov,
    generate_first_order_markov,
    length_sensitivity_rows,
    load_sensitivity_run,
    sensitivity_statistics,
    structural_diagnostics,
)
from .populations import CanonicalPopulation, ExternalPopulation


MODEL_ID = "second_order_markov_null_v1"
GENERATOR_VERSION = "1"
DEFAULT_REPLICATES = 1_000
START_1 = "<START1>"
START_2 = "<START2>"
PRIMARY_STATISTICS = (
    "exact_match_count_length_ge_5",
    "count_length_7_similarity_ge_0_80",
)
PERMUTATION_AUDIT_FORMS = ("NAZARTH", "BABALON", "NAHATH", "SALMAN", "ZAMRAN")

EXACT_BIGRAM_FEASIBILITY_MEMO = """# Exact bigram-preserving null feasibility

Decision: rejected for inferential use in this milestone.

The desired state space is the set of ordered 937-word lexicons whose slots
have the canonical lengths, whose words are unique, and whose boundary-aware
directed edge multiset is exactly the observed multiset. Boundary edges are
`<START> -> first character` and `last character -> <END>`; internal edges are
the within-word directed bigrams.

A uniform target would give equal mass to every valid lexicon in that state
space. An Euler-trail shuffle samples decompositions of one concatenated graph,
not fixed-length word paths, and therefore does not target this state space.
Local edge-switch MCMC could preserve edge counts, but a reversible irreducible
chain under the simultaneous fixed-length, word-boundary, and uniqueness
constraints has not been established here. Neither its stationary distribution
nor adequate mixing across independently initialized chains is currently
demonstrated.

Consequently no exact-bigram Monte Carlo probabilities are reported. The
predeclared fallback, `second_order_markov_null_v1`, has an explicit
maximum-likelihood probability model and an exact length-conditioned sampler.
"""


@dataclass(frozen=True, slots=True)
class SecondOrderMarkovModel:
    alphabet: tuple[str, ...]
    transition_counts: tuple[tuple[str, str, str, int], ...]
    transition_probabilities: tuple[tuple[str, str, str, float], ...]
    backward_probabilities: tuple[tuple[str, str, int, float], ...]
    supported_lengths: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class HigherOrderRunArtifacts:
    manifest_path: Path
    replicate_summaries_path: Path
    maxima_path: Path
    permutation_audit_path: Path
    primary_summary_path: Path
    structural_diagnostics_path: Path
    feasibility_memo_path: Path
    manifest_sha256: str
    manifest: dict[str, object]


@dataclass(frozen=True, slots=True)
class LoadedHigherOrderRun:
    manifest_path: Path
    manifest: dict[str, object]
    replicate_summaries_path: Path
    maxima_path: Path
    permutation_audit_path: Path
    primary_summary_path: Path
    structural_diagnostics_path: Path
    feasibility_memo_path: Path
    maxima: np.ndarray
    word_lengths: np.ndarray


def fit_second_order_markov(canonical_forms: Sequence[str]) -> SecondOrderMarkovModel:
    forms = tuple(canonical_forms)
    if not forms or any(not form for form in forms):
        raise ValueError("canonical forms must be non-empty")
    counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for form in forms:
        left, right = START_1, START_2
        for character in form:
            counts[left, right][character] += 1
            left, right = right, character
        counts[left, right][END] += 1

    probabilities: dict[tuple[str, str], dict[str, float]] = {}
    for context, destinations in counts.items():
        total = sum(destinations.values())
        probabilities[context] = {
            target: count / total for target, count in sorted(destinations.items())
        }

    supported_lengths = tuple(sorted(set(map(len, forms))))
    maximum = max(supported_lengths)
    contexts = tuple(sorted(probabilities))
    backward: dict[tuple[str, str, int], float] = {
        (left, right, 0): probabilities[left, right].get(END, 0.0)
        for left, right in contexts
    }
    for remaining in range(1, maximum + 1):
        for left, right in contexts:
            backward[left, right, remaining] = sum(
                probability
                * backward.get((right, target, remaining - 1), 0.0)
                for target, probability in probabilities[left, right].items()
                if target != END
            )
    missing = [
        length
        for length in supported_lengths
        if backward.get((START_1, START_2, length), 0.0) <= 0
    ]
    if missing:
        raise RuntimeError(f"second-order model has no path for lengths: {missing}")
    return SecondOrderMarkovModel(
        alphabet=tuple(sorted({character for form in forms for character in form})),
        transition_counts=tuple(
            (left, right, target, count)
            for (left, right), destinations in sorted(counts.items())
            for target, count in sorted(destinations.items())
        ),
        transition_probabilities=tuple(
            (left, right, target, probability)
            for (left, right), destinations in sorted(probabilities.items())
            for target, probability in sorted(destinations.items())
        ),
        backward_probabilities=tuple(
            (left, right, remaining, probability)
            for (left, right, remaining), probability in sorted(
                backward.items(), key=lambda item: (item[0][2], item[0][0], item[0][1])
            )
        ),
        supported_lengths=supported_lengths,
    )


@functools.lru_cache(maxsize=8)
def _second_order_tables(
    model: SecondOrderMarkovModel,
) -> tuple[
    dict[tuple[str, str], tuple[tuple[str, float], ...]],
    dict[tuple[str, str, int], float],
]:
    transitions: dict[tuple[str, str], list[tuple[str, float]]] = defaultdict(list)
    for left, right, target, probability in model.transition_probabilities:
        transitions[left, right].append((target, probability))
    backward = {
        (left, right, remaining): probability
        for left, right, remaining, probability in model.backward_probabilities
    }
    return {context: tuple(values) for context, values in transitions.items()}, backward


def _weighted_choice(candidates: Sequence[tuple[str, float]], rng: random.Random) -> str:
    total = sum(weight for _, weight in candidates)
    if total <= 0:
        raise RuntimeError("second-order sampler reached a zero-weight state")
    draw = rng.random() * total
    cumulative = 0.0
    for value, weight in candidates:
        cumulative += weight
        if draw < cumulative:
            return value
    return candidates[-1][0]


def sample_length_conditioned_second_order_word(
    model: SecondOrderMarkovModel,
    length: int,
    rng: random.Random,
) -> str:
    """Sample exactly from the unsmoothed model conditional on target length."""

    if length not in model.supported_lengths:
        raise ValueError(f"unsupported second-order word length: {length}")
    transitions, backward = _second_order_tables(model)
    left, right = START_1, START_2
    output: list[str] = []
    for remaining in range(length, 0, -1):
        candidates = [
            (
                target,
                probability * backward.get((right, target, remaining - 1), 0.0),
            )
            for target, probability in transitions[left, right]
            if target != END
            and backward.get((right, target, remaining - 1), 0.0) > 0
        ]
        target = _weighted_choice(candidates, rng)
        output.append(target)
        left, right = right, target
    if not any(target == END and probability > 0 for target, probability in transitions[left, right]):
        raise RuntimeError("second-order sample cannot terminate at requested length")
    return "".join(output)


def generate_second_order_markov(
    canonical_forms: Sequence[str],
    model: SecondOrderMarkovModel,
    replicate_index: int,
    *,
    master_seed: int = MASTER_SEED,
    max_rejections: int = 1_000_000,
) -> GeneratedLexicon:
    forms = tuple(canonical_forms)
    if not forms or len(forms) != len(set(forms)) or any(not form for form in forms):
        raise ValueError("canonical forms must be non-empty and unique")
    seed = derive_sensitivity_seed(
        MODEL_ID,
        replicate_index,
        master_seed=master_seed,
        generator_version=GENERATOR_VERSION,
    )
    rng = random.Random(seed)
    output: list[str] = []
    seen_by_length: dict[int, set[str]] = defaultdict(set)
    rejected_by_length: Counter[int] = Counter()
    for canonical in forms:
        length = len(canonical)
        while True:
            candidate = sample_length_conditioned_second_order_word(model, length, rng)
            if candidate not in seen_by_length[length]:
                seen_by_length[length].add(candidate)
                output.append(candidate)
                break
            rejected_by_length[length] += 1
            if sum(rejected_by_length.values()) >= max_rejections:
                raise RuntimeError("second-order uniqueness rejection limit exceeded")
    if len(output) != len(set(output)):
        raise RuntimeError("second-order sampler failed to preserve lexicon uniqueness")
    return GeneratedLexicon(
        MODEL_ID,
        replicate_index,
        seed,
        tuple(output),
        collision_rejections=sum(rejected_by_length.values()),
        diagnostics=tuple(
            (f"length:{length}", count)
            for length, count in sorted(rejected_by_length.items())
        ),
    )


def distinct_multiset_permutations(word: str) -> Iterator[str]:
    """Yield every distinct character permutation in lexical order."""

    if not word:
        raise ValueError("word must not be empty")
    counts = Counter(word)
    characters = tuple(sorted(counts))
    output: list[str] = []

    def visit() -> Iterator[str]:
        if len(output) == len(word):
            yield "".join(output)
            return
        for character in characters:
            if counts[character] == 0:
                continue
            counts[character] -= 1
            output.append(character)
            yield from visit()
            output.pop()
            counts[character] += 1

    yield from visit()


def exact_permutation_audit(
    forms: Sequence[str],
    target_strings: Sequence[str],
    real_baseline_rows: Sequence[Mapping[str, object]],
    *,
    workers: int = 1,
) -> tuple[dict[str, object], ...]:
    baseline = {
        str(row["canonical_form"]).upper(): row for row in real_baseline_rows
    }
    rows = []
    for requested in forms:
        name = requested.upper()
        if name not in baseline:
            raise KeyError(f"canonical form is absent from frozen baseline: {name}")
        permutations = tuple(distinct_multiset_permutations(name.casefold()))
        expected = math.factorial(len(name))
        for count in Counter(name).values():
            expected //= math.factorial(count)
        if len(permutations) != expected or name.casefold() not in permutations:
            raise RuntimeError(f"permutation enumeration failed for {name}")
        scores = exact_nearest_similarities(permutations, target_strings, workers=workers)
        real_score = float(baseline[name]["best_edit_similarity"])
        extreme = int(np.count_nonzero(scores >= real_score - 1e-15))
        rows.append(
            {
                "canonical_form": name,
                "distinct_permutation_count": len(permutations),
                "actual_best_patten_form": baseline[name]["best_patten_form"],
                "actual_best_similarity": real_score,
                "permutations_ge_actual": extreme,
                "exact_permutation_tail_probability": extreme / len(permutations),
                "status": (
                    "known_before_analysis" if name == "NAZARTH" else "previously_frozen_candidate"
                ),
            }
        )
    return tuple(rows)


def _target_hash(strings: Sequence[str]) -> str:
    return hashlib.sha256(("\n".join(strings) + "\n").encode("utf-8")).hexdigest()


def _run_identity(
    canonical_hash: str,
    target_hash: str,
    prior_manifest_hash: str,
    replicate_count: int,
    master_seed: int,
) -> str:
    payload = json.dumps(
        {
            "canonical_hash": canonical_hash,
            "generator_version": GENERATOR_VERSION,
            "master_seed": master_seed,
            "metric_version": METRIC_VERSION,
            "model_id": MODEL_ID,
            "prior_manifest_hash": prior_manifest_hash,
            "replicate_count": replicate_count,
            "target_hash": target_hash,
            "view_version": VIEW_VERSION,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _structural_summary(
    canonical_forms: tuple[str, ...],
    second_order_rows: Sequence[Mapping[str, object]],
    second_order_model: SecondOrderMarkovModel,
    replicate_count: int,
    master_seed: int,
) -> tuple[tuple[dict[str, object], ...], dict[str, float]]:
    first_order_model = fit_first_order_markov(canonical_forms)
    diagnostics: dict[str, list[dict[str, float]]] = {
        "canonical_unigram_null_v0": [],
        MARKOV_MODEL: [],
        MODEL_ID: [
            {
                field: float(row[field])
                for field in (
                    "global_character_tv",
                    "initial_character_tv",
                    "final_character_tv",
                    "length_position_character_tv",
                    "character_bigram_tv",
                    "character_trigram_tv",
                )
            }
            for row in second_order_rows
        ],
    }
    started = time.perf_counter()
    for index in range(replicate_count):
        diagnostics["canonical_unigram_null_v0"].append(
            structural_diagnostics(
                canonical_forms,
                generate_synthetic_lexicon(
                    canonical_forms, index, master_seed=master_seed
                ).forms,
            )
        )
        diagnostics[MARKOV_MODEL].append(
            structural_diagnostics(
                canonical_forms,
                generate_first_order_markov(
                    canonical_forms,
                    first_order_model,
                    index,
                    master_seed=master_seed,
                ).forms,
            )
        )
    elapsed = time.perf_counter() - started
    rows = []
    for model_id, values in diagnostics.items():
        for field in values[0]:
            distribution = np.asarray([row[field] for row in values])
            rows.append(
                {
                    "model_id": model_id,
                    "diagnostic": field,
                    "replicates": len(values),
                    "mean": float(distribution.mean()),
                    "median": float(np.median(distribution)),
                    "percentile_2_5": float(np.percentile(distribution, 2.5)),
                    "percentile_97_5": float(np.percentile(distribution, 97.5)),
                }
            )
    return tuple(rows), {"prior_generator_diagnostics_seconds": elapsed}


def run_higher_order_null(
    canonical_population: CanonicalPopulation,
    external_population: ExternalPopulation,
    *,
    replicate_count: int = DEFAULT_REPLICATES,
    master_seed: int = MASTER_SEED,
    workers: int = -1,
    output_directory: Path | None = None,
    cache_root: Path | None = None,
    timestamp: str | None = None,
    git_commit: str | None = None,
    progress=None,
) -> HigherOrderRunArtifacts:
    if replicate_count < 1:
        raise ValueError("replicate_count must be positive")
    if canonical_population.snapshot is None or external_population.snapshot is None:
        raise ValueError("content-addressed snapshots are required")

    null_v0 = load_null_run()
    sensitivity = load_sensitivity_run()
    prior_manifest_hash, _ = sha256_file(sensitivity.manifest_path)
    canonical_forms = tuple(
        str(casefold_view(entry.canonical_form).value)
        for entry in canonical_population.entries
    )
    word_lengths = np.asarray(tuple(map(len, canonical_forms)), dtype=np.int16)
    target = build_patten_comparison_target(external_population.lexemes)
    target_hash = _target_hash(target.comparison_strings)
    datasets = sensitivity.manifest["datasets"]
    if canonical_population.snapshot.sha256 != datasets["canonical_snapshot_sha256"]:
        raise ValueError("canonical snapshot differs from frozen sensitivity suite")
    if external_population.snapshot.sha256 != datasets["patten_external_snapshot_sha256"]:
        raise ValueError("Patten snapshot differs from frozen sensitivity suite")
    if target_hash != datasets["patten_unique_target_sha256"]:
        raise ValueError("Patten target differs from frozen sensitivity suite")
    if replicate_count != sensitivity.manifest["replicates_per_model"]:
        raise ValueError("replicate count must match the prior sensitivity suite")

    with null_v0.real_baseline_path.open(encoding="utf-8", newline="") as stream:
        frozen_baseline = tuple(csv.DictReader(stream))
    real_rows = real_nearest_neighbor_rows(
        canonical_population.entries, target, workers=workers
    )
    real_scores = np.asarray(
        [row["best_edit_similarity"] for row in real_rows], dtype=np.float64
    )
    frozen_scores = np.asarray(
        [float(row["best_edit_similarity"]) for row in frozen_baseline],
        dtype=np.float64,
    )
    if [row["canonical_form"] for row in frozen_baseline] != list(canonical_forms):
        raise ValueError("frozen baseline word order differs")
    if not np.array_equal(real_scores, frozen_scores):
        raise ValueError("real baseline differs numerically from null_v0")
    real_statistics = sensitivity_statistics(real_scores, word_lengths)
    for statistic in PRIMARY_STATISTICS:
        if real_statistics[statistic] != sensitivity.manifest["real_statistics"][statistic]:
            raise ValueError(f"frozen primary statistic differs: {statistic}")

    model = fit_second_order_markov(canonical_forms)
    simulation = _simulate_model(
        MODEL_ID,
        canonical_forms,
        word_lengths,
        target.comparison_strings,
        replicate_count,
        workers,
        lambda index: generate_second_order_markov(
            canonical_forms, model, index, master_seed=master_seed
        ),
        progress,
    )
    primary_rows = tuple(
        row
        for row in calibration_rows(MODEL_ID, real_statistics, simulation.replicate_rows)
        if row["statistic"] in PRIMARY_STATISTICS
    )
    secondary_rows = tuple(
        row
        for row in calibration_rows(MODEL_ID, real_statistics, simulation.replicate_rows)
        if row["statistic"] not in PRIMARY_STATISTICS
    )
    length_rows = length_sensitivity_rows(
        MODEL_ID, real_scores, word_lengths, simulation.maxima
    )
    permutation_rows = exact_permutation_audit(
        PERMUTATION_AUDIT_FORMS,
        target.comparison_strings,
        frozen_baseline,
        workers=workers,
    )
    structural_rows, structural_performance = _structural_summary(
        canonical_forms,
        simulation.replicate_rows,
        model,
        replicate_count,
        master_seed,
    )

    output = output_directory or config.RUNS_ROOT / "higher_order_null_v1"
    identity = _run_identity(
        canonical_population.snapshot.sha256,
        target_hash,
        prior_manifest_hash,
        replicate_count,
        master_seed,
    )
    cache = (cache_root or config.CACHE_ROOT / "nulls") / MODEL_ID / f"sha256-{identity}"
    maxima_path = cache / "higher_order_maxima.npz"
    replicate_path = output / "higher_order_replicate_summaries.csv"
    permutation_path = output / "exact_permutation_audit.csv"
    primary_path = output / "higher_order_primary_summary.csv"
    structural_path = output / "higher_order_structural_diagnostics.csv"
    feasibility_path = output / "exact_bigram_feasibility.md"
    maxima_hash = _atomic_write(
        maxima_path,
        _npz_bytes(
            best_similarity=simulation.maxima,
            word_lengths=word_lengths,
            child_seeds=simulation.child_seeds,
            collision_rejections=simulation.collision_rejections,
        ),
        immutable=True,
    )
    replicate_hash = _atomic_write(replicate_path, _csv_bytes(simulation.replicate_rows))
    permutation_hash = _atomic_write(permutation_path, _csv_bytes(permutation_rows))
    primary_hash = _atomic_write(primary_path, _csv_bytes(primary_rows))
    structural_hash = _atomic_write(structural_path, _csv_bytes(structural_rows))
    feasibility_hash = _atomic_write(
        feasibility_path, EXACT_BIGRAM_FEASIBILITY_MEMO.encode("utf-8")
    )
    null_v0_manifest_hash, _ = sha256_file(null_v0.manifest_path)
    baseline_hash, _ = sha256_file(null_v0.real_baseline_path)

    with sensitivity.global_summary_path.open(encoding="utf-8", newline="") as stream:
        prior_global_rows = tuple(csv.DictReader(stream))
    prior_primary = [
        row
        for row in prior_global_rows
        if row["statistic"] in PRIMARY_STATISTICS
        and row["model_id"] in {"canonical_unigram_null_v0", MARKOV_MODEL}
    ]
    manifest: dict[str, object] = {
        "schema_version": 1,
        "experiment": "enochian_patten_higher_order_sensitivity_v1",
        "methodological_status": "surgical_follow_up_with_two_frozen_primary_endpoints",
        "generated_at": timestamp or datetime.now(UTC).isoformat(),
        "git_commit": git_commit or _git_commit(),
        "model_id": MODEL_ID,
        "generator_version": GENERATOR_VERSION,
        "master_seed": master_seed,
        "replicate_count": replicate_count,
        "datasets": {
            "canonical_snapshot_sha256": canonical_population.snapshot.sha256,
            "canonical_word_count": len(canonical_forms),
            "patten_external_snapshot_sha256": external_population.snapshot.sha256,
            "patten_unique_target_sha256": target_hash,
            "patten_unique_target_count": len(target.comparison_strings),
            "real_baseline_sha256": baseline_hash,
        },
        "previous_sensitivity": {
            "manifest_path": str(sensitivity.manifest_path),
            "manifest_sha256": prior_manifest_hash,
            "null_v0_manifest_sha256": null_v0_manifest_hash,
            "real_baseline_recomputed_identically": True,
            "prior_primary_rows": prior_primary,
        },
        "metric": {
            "name": "normalized_levenshtein_similarity",
            "formula": "1 - edit_distance / max(len(left), len(right))",
            "version": METRIC_VERSION,
            "comparison_view": "casefold",
            "comparison_view_version": VIEW_VERSION,
        },
        "exact_bigram_feasibility": {
            "accepted": False,
            "state_space": "ordered unique fixed-length word paths with exact boundary-aware directed edge multiset",
            "desired_distribution": "uniform over valid lexicons",
            "reason_rejected": "no justified exact sampler or demonstrably mixed reversible MCMC for the simultaneous constraints",
            "inferential_results_reported": False,
        },
        "model_definition": {
            "fixed": ["word count", "exact canonical word-length multiset", "lexicon uniqueness"],
            "modeled": ["maximum-likelihood second-order character transitions", "explicit start and end boundaries"],
            "destroyed": ["actual word identities", "semantics", "exact aggregate character counts", "exact aggregate bigram and trigram counts", "morphology"],
            "smoothing": "none",
            "backoff": "none",
            "boundary_states": [START_1, START_2, END],
            "length_conditioning": "exact dynamic-programming backward probabilities including END transition",
            "uniqueness": "duplicate slots resampled from the same length-conditioned distribution",
            "transition_counts": [list(row) for row in model.transition_counts],
            "supported_lengths": list(model.supported_lengths),
        },
        "primary_endpoints": [
            {
                "statistic": "exact_match_count_length_ge_5",
                "definition": "exact Patten nearest-neighbor match for canonical length >= 5",
                "status": "frozen_before_higher_order_simulation",
            },
            {
                "statistic": "count_length_7_similarity_ge_0_80",
                "definition": "canonical length == 7 and nearest Patten edit similarity >= 0.80",
                "status": "frozen_before_higher_order_simulation",
            },
        ],
        "real_statistics": real_statistics,
        "primary_inference": list(primary_rows),
        "secondary_descriptive_diagnostics": list(secondary_rows),
        "length_diagnostics": list(length_rows),
        "exact_permutation_audit": list(permutation_rows),
        "structural_diagnostics": list(structural_rows),
        "performance": {**simulation.performance, **structural_performance},
        "generator_summary": simulation.generator_summary,
        "outputs": {
            "higher_order_replicate_summaries": {"path": str(replicate_path), "sha256": replicate_hash},
            "higher_order_maxima": {"path": str(maxima_path), "sha256": maxima_hash, "shape": list(simulation.maxima.shape)},
            "exact_permutation_audit": {"path": str(permutation_path), "sha256": permutation_hash},
            "higher_order_primary_summary": {"path": str(primary_path), "sha256": primary_hash},
            "structural_diagnostics": {"path": str(structural_path), "sha256": structural_hash},
            "exact_bigram_feasibility": {"path": str(feasibility_path), "sha256": feasibility_hash},
        },
    }
    manifest_path = output / "higher_order_manifest.json"
    manifest_hash = _atomic_write(manifest_path, manifest_bytes(manifest))
    return HigherOrderRunArtifacts(
        manifest_path,
        replicate_path,
        maxima_path,
        permutation_path,
        primary_path,
        structural_path,
        feasibility_path,
        manifest_hash,
        manifest,
    )


def run_default_higher_order_null(**kwargs: object) -> HigherOrderRunArtifacts:
    canonical, external = load_default_populations()
    return run_higher_order_null(canonical, external, **kwargs)


def load_higher_order_run(
    manifest_path: Path | None = None,
) -> LoadedHigherOrderRun:
    path = manifest_path or config.RUNS_ROOT / "higher_order_null_v1" / "higher_order_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("experiment") != "enochian_patten_higher_order_sensitivity_v1":
        raise ValueError(f"unexpected higher-order manifest: {path}")
    outputs = manifest["outputs"]

    def verified(name: str) -> Path:
        value = outputs[name]
        output_path = Path(value["path"])
        digest, _ = sha256_file(output_path)
        if digest != value["sha256"]:
            raise ValueError(f"higher-order output checksum mismatch: {output_path}")
        return output_path

    replicate_path = verified("higher_order_replicate_summaries")
    maxima_path = verified("higher_order_maxima")
    permutation_path = verified("exact_permutation_audit")
    primary_path = verified("higher_order_primary_summary")
    structural_path = verified("structural_diagnostics")
    feasibility_path = verified("exact_bigram_feasibility")
    with np.load(maxima_path, allow_pickle=False) as arrays:
        maxima = arrays["best_similarity"].copy()
        word_lengths = arrays["word_lengths"].copy()
    return LoadedHigherOrderRun(
        path,
        manifest,
        replicate_path,
        maxima_path,
        permutation_path,
        primary_path,
        structural_path,
        feasibility_path,
        maxima,
        word_lengths,
    )


__all__ = [
    "DEFAULT_REPLICATES",
    "EXACT_BIGRAM_FEASIBILITY_MEMO",
    "GENERATOR_VERSION",
    "HigherOrderRunArtifacts",
    "LoadedHigherOrderRun",
    "MODEL_ID",
    "PERMUTATION_AUDIT_FORMS",
    "PRIMARY_STATISTICS",
    "START_1",
    "START_2",
    "SecondOrderMarkovModel",
    "distinct_multiset_permutations",
    "exact_permutation_audit",
    "fit_second_order_markov",
    "generate_second_order_markov",
    "load_higher_order_run",
    "run_default_higher_order_null",
    "run_higher_order_null",
    "sample_length_conditioned_second_order_word",
]
