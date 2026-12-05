"""Structured-null sensitivity analysis for canonical Enochian against Patten."""

from __future__ import annotations

import csv
import functools
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from . import config
from .acquisition import sha256_file
from .discovery import METRIC_VERSION, VIEW_VERSION, casefold_view, load_default_populations
from .null_calibration import (
    MASTER_SEED,
    SURVIVAL_GRID,
    LoadedNullRun,
    _atomic_write,
    _csv_bytes,
    _git_commit,
    _npz_bytes,
    build_patten_comparison_target,
    derive_child_seed,
    exact_nearest_similarities,
    generate_synthetic_lexicon,
    load_null_run,
    manifest_bytes,
    real_nearest_neighbor_rows,
    summarize_lexicon,
    survival_curves,
)
from .populations import CanonicalPopulation, ExternalPopulation


WITHIN_WORD_MODEL = "within_word_permutation_null_v1"
POSITION_MODEL = "length_position_shuffle_null_v1"
MARKOV_MODEL = "first_order_markov_null_v1"
REPAIR_SENSITIVITY_MODEL = "canonical_unigram_null_v0_repair_sensitivity"
GENERATOR_VERSION = "1"
DEFAULT_REPLICATES = 1_000
START = "<START>"
END = "<END>"
PRIMARY_MODELS = (
    "canonical_unigram_null_v0",
    WITHIN_WORD_MODEL,
    POSITION_MODEL,
    MARKOV_MODEL,
)
GLOBAL_STATISTICS = (
    "exact_match_word_count",
    "tail_count_ge_0_80",
    "tail_count_ge_0_85",
    "tail_count_ge_0_90",
    "tail_count_ge_0_95",
    "mean_nearest_similarity",
    "median_nearest_similarity",
    "percentile_95_nearest_similarity",
    "exact_match_count_length_ge_5",
    "count_length_7_similarity_ge_0_80",
)


@dataclass(frozen=True, slots=True)
class GeneratedLexicon:
    model_id: str
    replicate_index: int
    child_seed: int
    forms: tuple[str, ...]
    collision_rejections: int = 0
    repair_attempts: int = 0
    restart_count: int = 0
    diagnostics: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True, slots=True)
class FirstOrderMarkovModel:
    alphabet: tuple[str, ...]
    transition_counts: tuple[tuple[str, str, int], ...]
    transition_probabilities: tuple[tuple[str, str, float], ...]
    backward_probabilities: tuple[tuple[str, int, float], ...]
    supported_lengths: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SimulatedModel:
    model_id: str
    maxima: np.ndarray
    child_seeds: np.ndarray
    collision_rejections: np.ndarray
    repair_attempts: np.ndarray
    restart_counts: np.ndarray
    replicate_rows: tuple[dict[str, object], ...]
    performance: dict[str, object]
    generator_summary: dict[str, object]


@dataclass(frozen=True, slots=True)
class SensitivityRunArtifacts:
    manifest_path: Path
    global_summary_path: Path
    candidate_path: Path
    structural_diagnostics_path: Path
    repair_associations_path: Path
    manifest_sha256: str
    manifest: dict[str, object]


@dataclass(frozen=True, slots=True)
class LoadedSensitivityRun:
    manifest_path: Path
    manifest: dict[str, object]
    global_summary_path: Path
    candidate_path: Path
    structural_diagnostics_path: Path
    repair_associations_path: Path
    replicate_paths: dict[str, Path]
    maxima_paths: dict[str, Path]
    maxima_by_model: dict[str, np.ndarray]


def derive_sensitivity_seed(
    model_id: str,
    replicate_index: int,
    *,
    master_seed: int = MASTER_SEED,
    generator_version: str = GENERATOR_VERSION,
) -> int:
    if replicate_index < 0:
        raise ValueError("replicate_index must be non-negative")
    payload = (
        f"{model_id}\0{generator_version}\0{master_seed}\0{replicate_index}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def distinct_permutation_count(word: str) -> int:
    result = math.factorial(len(word))
    for count in Counter(word).values():
        result //= math.factorial(count)
    return result


def anagram_group_diagnostics(forms: Sequence[str]) -> dict[str, object]:
    groups: dict[str, list[str]] = defaultdict(list)
    for form in forms:
        groups["".join(sorted(form))].append(form)
    spaces = [distinct_permutation_count(form) for form in forms]
    multi = [values for values in groups.values() if len(values) > 1]
    return {
        "anagram_groups": len(groups),
        "multi_word_anagram_groups": len(multi),
        "slots_in_multi_word_anagram_groups": sum(map(len, multi)),
        "invariant_slots": sum(value == 1 for value in spaces),
        "slots_with_permutation_space_le_10": sum(value <= 10 for value in spaces),
        "permutation_space_distribution": {
            str(space): count for space, count in sorted(Counter(spaces).items())
        },
        "multi_word_groups": [sorted(values) for values in sorted(multi)],
    }


def generate_within_word_permutation(
    canonical_forms: Sequence[str],
    replicate_index: int,
    *,
    master_seed: int = MASTER_SEED,
) -> GeneratedLexicon:
    forms = tuple(canonical_forms)
    if not forms or len(forms) != len(set(forms)) or any(not form for form in forms):
        raise ValueError("canonical forms must be non-empty and unique")
    seed = derive_sensitivity_seed(WITHIN_WORD_MODEL, replicate_index, master_seed=master_seed)
    rng = random.Random(seed)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, form in enumerate(forms):
        groups["".join(sorted(form))].append(index)
    output = [""] * len(forms)
    rejections = 0
    rejections_by_group: Counter[str] = Counter()
    for signature, indices in sorted(groups.items()):
        used: set[str] = set()
        if distinct_permutation_count(forms[indices[0]]) < len(indices):
            raise RuntimeError(f"anagram group has insufficient distinct permutations: {signature}")
        for index in indices:
            while True:
                letters = list(forms[index])
                rng.shuffle(letters)
                candidate = "".join(letters)
                if candidate not in used:
                    used.add(candidate)
                    output[index] = candidate
                    break
                rejections += 1
                rejections_by_group[signature] += 1
    if len(output) != len(set(output)):
        raise RuntimeError("within-word permutation failed to preserve lexicon uniqueness")
    return GeneratedLexicon(
        WITHIN_WORD_MODEL,
        replicate_index,
        seed,
        tuple(output),
        collision_rejections=rejections,
        diagnostics=tuple(
            (f"anagram:{signature}", count)
            for signature, count in sorted(rejections_by_group.items())
        ),
    )


def position_stratum_diagnostics(forms: Sequence[str]) -> tuple[dict[str, object], ...]:
    by_length: dict[int, list[str]] = defaultdict(list)
    for form in forms:
        by_length[len(form)].append(form)
    rows = []
    for length, words in sorted(by_length.items()):
        configurations = 1
        for position in range(length):
            counts = Counter(word[position] for word in words)
            choices = math.factorial(len(words))
            for count in counts.values():
                choices //= math.factorial(count)
            configurations *= choices
        rows.append(
            {
                "length": length,
                "slots": len(words),
                "raw_column_configuration_count": str(configurations),
                "invariant": configurations == 1,
            }
        )
    return tuple(rows)


def _collision_excess(rows: Sequence[str]) -> int:
    return len(rows) - len(set(rows))


def generate_length_position_shuffle(
    canonical_forms: Sequence[str],
    replicate_index: int,
    *,
    master_seed: int = MASTER_SEED,
    max_repair_attempts: int = 100_000,
) -> GeneratedLexicon:
    forms = tuple(canonical_forms)
    if not forms or len(forms) != len(set(forms)) or any(not form for form in forms):
        raise ValueError("canonical forms must be non-empty and unique")
    seed = derive_sensitivity_seed(POSITION_MODEL, replicate_index, master_seed=master_seed)
    rng = random.Random(seed)
    by_length: dict[int, list[int]] = defaultdict(list)
    for index, form in enumerate(forms):
        by_length[len(form)].append(index)
    output = [""] * len(forms)
    repair_attempts = 0
    repairs_by_length: Counter[int] = Counter()

    for length, indices in sorted(by_length.items()):
        columns = [[forms[index][position] for index in indices] for position in range(length)]
        for column in columns:
            rng.shuffle(column)
        rows = [
            "".join(columns[position][row] for position in range(length))
            for row in range(len(indices))
        ]
        collisions = _collision_excess(rows)
        while collisions:
            if repair_attempts >= max_repair_attempts:
                raise RuntimeError("position-null uniqueness repair limit exceeded")
            counts = Counter(rows)
            duplicates = [index for index, word in enumerate(rows) if counts[word] > 1]
            left = duplicates[rng.randrange(len(duplicates))]
            right = rng.randrange(len(rows) - 1)
            right += right >= left
            position = rng.randrange(length)
            repair_attempts += 1
            repairs_by_length[length] += 1
            if columns[position][left] == columns[position][right]:
                continue
            columns[position][left], columns[position][right] = (
                columns[position][right],
                columns[position][left],
            )
            candidate = [
                "".join(columns[column][row] for column in range(length))
                for row in range(len(indices))
            ]
            candidate_collisions = _collision_excess(candidate)
            if candidate_collisions < collisions:
                rows, collisions = candidate, candidate_collisions
            else:
                columns[position][left], columns[position][right] = (
                    columns[position][right],
                    columns[position][left],
                )
        for index, word in zip(indices, rows, strict=True):
            output[index] = word

    if len(output) != len(set(output)):
        raise RuntimeError("position shuffle failed to preserve lexicon uniqueness")
    return GeneratedLexicon(
        POSITION_MODEL,
        replicate_index,
        seed,
        tuple(output),
        repair_attempts=repair_attempts,
        diagnostics=tuple(
            (f"length:{length}", count)
            for length, count in sorted(repairs_by_length.items())
        ),
    )


def fit_first_order_markov(canonical_forms: Sequence[str]) -> FirstOrderMarkovModel:
    forms = tuple(canonical_forms)
    if not forms or any(not form for form in forms):
        raise ValueError("canonical forms must be non-empty")
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for form in forms:
        previous = START
        for character in form:
            counts[previous][character] += 1
            previous = character
        counts[previous][END] += 1
    alphabet = tuple(sorted({character for form in forms for character in form}))
    probabilities: dict[str, dict[str, float]] = {}
    for source, destinations in counts.items():
        total = sum(destinations.values())
        probabilities[source] = {
            target: value / total for target, value in sorted(destinations.items())
        }

    supported_lengths = tuple(sorted(set(map(len, forms))))
    maximum = max(supported_lengths)
    backward: dict[tuple[str, int], float] = {}
    for state in alphabet:
        backward[state, 0] = probabilities.get(state, {}).get(END, 0.0)
    backward[START, 0] = probabilities.get(START, {}).get(END, 0.0)
    for remaining in range(1, maximum + 1):
        for state in (START, *alphabet):
            backward[state, remaining] = sum(
                probability * backward.get((target, remaining - 1), 0.0)
                for target, probability in probabilities.get(state, {}).items()
                if target != END
            )
    missing = [length for length in supported_lengths if backward[START, length] <= 0]
    if missing:
        raise RuntimeError(f"Markov model has no supported path for lengths: {missing}")
    return FirstOrderMarkovModel(
        alphabet=alphabet,
        transition_counts=tuple(
            (source, target, value)
            for source, destinations in sorted(counts.items())
            for target, value in sorted(destinations.items())
        ),
        transition_probabilities=tuple(
            (source, target, probability)
            for source, destinations in sorted(probabilities.items())
            for target, probability in sorted(destinations.items())
        ),
        backward_probabilities=tuple(
            (state, remaining, probability)
            for (state, remaining), probability in sorted(
                backward.items(), key=lambda item: (item[0][1], item[0][0])
            )
        ),
        supported_lengths=supported_lengths,
    )


def _weighted_choice(
    candidates: Sequence[tuple[str, float]], rng: random.Random
) -> str:
    total = sum(weight for _, weight in candidates)
    if total <= 0:
        raise RuntimeError("conditioned Markov sampler reached a zero-weight state")
    draw = rng.random() * total
    cumulative = 0.0
    for value, weight in candidates:
        cumulative += weight
        if draw < cumulative:
            return value
    return candidates[-1][0]


def sample_length_conditioned_markov_word(
    model: FirstOrderMarkovModel,
    length: int,
    rng: random.Random,
) -> str:
    if length not in model.supported_lengths:
        raise ValueError(f"unsupported Markov word length: {length}")
    transitions, backward = _markov_tables(model)
    output: list[str] = []
    state = START
    for remaining in range(length, 0, -1):
        candidates = [
            (target, probability * backward.get((target, remaining - 1), 0.0))
            for target, probability in transitions[state]
            if target != END and backward.get((target, remaining - 1), 0.0) > 0
        ]
        state = _weighted_choice(candidates, rng)
        output.append(state)
    if not any(target == END and probability > 0 for target, probability in transitions[state]):
        raise RuntimeError("conditioned Markov sample cannot terminate at requested length")
    return "".join(output)


@functools.lru_cache(maxsize=8)
def _markov_tables(
    model: FirstOrderMarkovModel,
) -> tuple[dict[str, tuple[tuple[str, float], ...]], dict[tuple[str, int], float]]:
    transitions: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for source, target, probability in model.transition_probabilities:
        transitions[source].append((target, probability))
    return (
        {source: tuple(values) for source, values in transitions.items()},
        {
            (state, remaining): probability
            for state, remaining, probability in model.backward_probabilities
        },
    )


def generate_first_order_markov(
    canonical_forms: Sequence[str],
    model: FirstOrderMarkovModel,
    replicate_index: int,
    *,
    master_seed: int = MASTER_SEED,
    max_rejections: int = 1_000_000,
) -> GeneratedLexicon:
    forms = tuple(canonical_forms)
    seed = derive_sensitivity_seed(MARKOV_MODEL, replicate_index, master_seed=master_seed)
    rng = random.Random(seed)
    output: list[str] = []
    seen_by_length: dict[int, set[str]] = defaultdict(set)
    rejections = 0
    by_length: Counter[int] = Counter()
    for canonical in forms:
        length = len(canonical)
        while True:
            candidate = sample_length_conditioned_markov_word(model, length, rng)
            if candidate not in seen_by_length[length]:
                seen_by_length[length].add(candidate)
                output.append(candidate)
                break
            rejections += 1
            by_length[length] += 1
            if rejections >= max_rejections:
                raise RuntimeError("Markov uniqueness rejection limit exceeded")
    if len(output) != len(set(output)):
        raise RuntimeError("Markov sampler failed to preserve lexicon uniqueness")
    return GeneratedLexicon(
        MARKOV_MODEL,
        replicate_index,
        seed,
        tuple(output),
        collision_rejections=rejections,
        diagnostics=tuple(
            (f"length:{length}", count) for length, count in sorted(by_length.items())
        ),
    )


def _collision_delta(
    counts: Counter[str], old: tuple[str, str], new: tuple[str, str]
) -> int:
    touched = set((*old, *new))
    before = sum(max(counts[value] - 1, 0) for value in touched)
    local = {value: counts[value] for value in touched}
    for value in old:
        local[value] -= 1
    for value in new:
        local[value] = local.get(value, 0) + 1
    after = sum(max(local[value] - 1, 0) for value in touched)
    return after - before


def generate_unigram_repair_sensitivity(
    canonical_forms: Sequence[str],
    replicate_index: int,
    *,
    master_seed: int = MASTER_SEED,
    batch_size: int = 256,
    max_batches: int = 10_000,
) -> GeneratedLexicon:
    """Reuse v0's initial shuffle, then choose among batches of valid swaps."""

    forms = tuple(canonical_forms)
    lengths = tuple(map(len, forms))
    pool = list("".join(forms))
    initial_rng = random.Random(
        derive_child_seed(replicate_index, master_seed=master_seed)
    )
    initial_rng.shuffle(pool)
    words: list[list[str]] = []
    offset = 0
    for length in lengths:
        words.append(pool[offset : offset + length])
        offset += length
    rows = ["".join(word) for word in words]
    counts = Counter(rows)
    collisions = sum(max(value - 1, 0) for value in counts.values())
    seed = derive_sensitivity_seed(
        REPAIR_SENSITIVITY_MODEL, replicate_index, master_seed=master_seed
    )
    rng = random.Random(seed)
    proposals = accepted = batches = 0
    while collisions:
        left = next(index for index, value in enumerate(rows) if counts[value] > 1)
        valid: list[tuple[int, int, int, str, str]] = []
        old_left = rows[left]
        for _ in range(batch_size):
            right = rng.randrange(len(words) - 1)
            right += right >= left
            left_position = rng.randrange(len(words[left]))
            right_position = rng.randrange(len(words[right]))
            proposals += 1
            left_character = words[left][left_position]
            right_character = words[right][right_position]
            if left_character == right_character:
                continue
            old_right = rows[right]
            new_left = (
                old_left[:left_position]
                + right_character
                + old_left[left_position + 1 :]
            )
            new_right = (
                old_right[:right_position]
                + left_character
                + old_right[right_position + 1 :]
            )
            if _collision_delta(counts, (old_left, old_right), (new_left, new_right)) < 0:
                valid.append(
                    (right, left_position, right_position, new_left, new_right)
                )
        batches += 1
        if batches > max_batches:
            raise RuntimeError("repair-sensitivity valid-swap search exhausted")
        if not valid:
            continue
        right, left_position, right_position, new_left, new_right = rng.choice(valid)
        old_right = rows[right]
        counts[old_left] -= 1
        counts[old_right] -= 1
        counts[new_left] += 1
        counts[new_right] += 1
        words[left][left_position], words[right][right_position] = (
            words[right][right_position],
            words[left][left_position],
        )
        rows[left], rows[right] = new_left, new_right
        collisions = sum(max(value - 1, 0) for value in counts.values())
        accepted += 1
    return GeneratedLexicon(
        REPAIR_SENSITIVITY_MODEL,
        replicate_index,
        seed,
        tuple(rows),
        repair_attempts=proposals,
        diagnostics=(("accepted_swaps", accepted), ("proposal_batches", batches)),
    )


def _counter_total_variation(left: Counter[object], right: Counter[object]) -> float:
    left_total, right_total = sum(left.values()), sum(right.values())
    if left_total == 0 or right_total == 0:
        return 0.0 if left_total == right_total else 1.0
    return 0.5 * sum(
        abs(left[key] / left_total - right[key] / right_total)
        for key in left.keys() | right.keys()
    )


def structural_diagnostics(
    real_forms: Sequence[str], synthetic_forms: Sequence[str]
) -> dict[str, float]:
    if len(real_forms) != len(synthetic_forms):
        raise ValueError("structural diagnostic lexicons must have equal word counts")

    def bigrams(forms: Sequence[str]) -> Counter[str]:
        return Counter(
            word[index : index + 2]
            for word in forms
            for index in range(len(word) - 1)
        )

    def trigrams(forms: Sequence[str]) -> Counter[str]:
        return Counter(
            word[index : index + 3]
            for word in forms
            for index in range(len(word) - 2)
        )

    def positions(forms: Sequence[str]) -> Counter[tuple[int, int, str]]:
        return Counter(
            (len(word), position, character)
            for word in forms
            for position, character in enumerate(word)
        )

    return {
        "global_character_tv": _counter_total_variation(
            Counter("".join(real_forms)), Counter("".join(synthetic_forms))
        ),
        "initial_character_tv": _counter_total_variation(
            Counter(word[0] for word in real_forms),
            Counter(word[0] for word in synthetic_forms),
        ),
        "final_character_tv": _counter_total_variation(
            Counter(word[-1] for word in real_forms),
            Counter(word[-1] for word in synthetic_forms),
        ),
        "length_position_character_tv": _counter_total_variation(
            positions(real_forms), positions(synthetic_forms)
        ),
        "character_bigram_tv": _counter_total_variation(
            bigrams(real_forms), bigrams(synthetic_forms)
        ),
        "character_trigram_tv": _counter_total_variation(
            trigrams(real_forms), trigrams(synthetic_forms)
        ),
    }


def sensitivity_statistics(
    scores: Sequence[float], word_lengths: Sequence[int]
) -> dict[str, float | int]:
    values = np.asarray(scores, dtype=np.float64)
    lengths = np.asarray(word_lengths, dtype=np.int16)
    if values.ndim != 1 or values.size != lengths.size:
        raise ValueError("scores and word lengths must be aligned vectors")
    summary = asdict(summarize_lexicon(values))
    summary.update(
        {
            "exact_match_count_length_ge_5": int(
                np.count_nonzero((values == 1.0) & (lengths >= 5))
            ),
            "count_length_7_similarity_ge_0_80": int(
                np.count_nonzero((values >= 0.80) & (lengths == 7))
            ),
        }
    )
    return summary


def calibration_rows(
    model_id: str,
    real_statistics: Mapping[str, float | int],
    replicate_rows: Sequence[Mapping[str, object]],
) -> tuple[dict[str, object], ...]:
    rows = []
    for statistic in GLOBAL_STATISTICS:
        real_value = float(real_statistics[statistic])
        values = np.asarray(
            [float(row[statistic]) for row in replicate_rows], dtype=np.float64
        )
        rows.append(
            {
                "statistic": statistic,
                "model_id": model_id,
                "real_value": real_value,
                "null_mean": float(values.mean()),
                "null_median": float(np.median(values)),
                "null_standard_deviation": float(values.std(ddof=0)),
                "null_percentile_2_5": float(np.percentile(values, 2.5)),
                "null_percentile_97_5": float(np.percentile(values, 97.5)),
                "empirical_probability": float(
                    (1 + np.count_nonzero(values >= real_value)) / (1 + len(values))
                ),
            }
        )
    return tuple(rows)


def model_tail_probabilities(
    real_scores: Sequence[float],
    word_lengths: Sequence[int],
    null_maxima: np.ndarray,
    *,
    slot_specific: bool,
) -> np.ndarray:
    real = np.asarray(real_scores, dtype=np.float64)
    lengths = np.asarray(word_lengths, dtype=np.int16)
    null = np.asarray(null_maxima, dtype=np.float64)
    if null.ndim != 2 or null.shape[1] != real.size or lengths.size != real.size:
        raise ValueError("tail-calibration arrays have incompatible shapes")
    if slot_specific:
        return (1 + np.count_nonzero(null >= real[None, :], axis=0)) / (
            1 + null.shape[0]
        )
    output = np.empty(real.size, dtype=np.float64)
    for length in np.unique(lengths):
        mask = lengths == length
        pool = null[:, mask].reshape(-1)
        for index in np.flatnonzero(mask):
            output[index] = (1 + np.count_nonzero(pool >= real[index])) / (
                1 + pool.size
            )
    return output


def same_length_fwer_probabilities(
    real_scores: Sequence[float],
    word_lengths: Sequence[int],
    null_maxima: np.ndarray,
) -> np.ndarray:
    real = np.asarray(real_scores, dtype=np.float64)
    lengths = np.asarray(word_lengths, dtype=np.int16)
    null = np.asarray(null_maxima, dtype=np.float64)
    output = np.empty(real.size, dtype=np.float64)
    for length in np.unique(lengths):
        mask = lengths == length
        replicate_maxima = null[:, mask].max(axis=1)
        for index in np.flatnonzero(mask):
            output[index] = (
                1 + np.count_nonzero(replicate_maxima >= real[index])
            ) / (1 + null.shape[0])
    return output


def _pooled_leave_one_out_minima(
    word_lengths: np.ndarray, null: np.ndarray
) -> np.ndarray:
    replicate_minima = np.ones(null.shape[0], dtype=np.float64)
    for length in np.unique(word_lengths):
        mask = word_lengths == length
        block = null[:, mask]
        flat_sorted = np.sort(block.reshape(-1))
        denominator = 1 + (null.shape[0] - 1) * block.shape[1]
        for replicate_index, row in enumerate(block):
            row_sorted = np.sort(row)
            total_ge = flat_sorted.size - np.searchsorted(
                flat_sorted, row, side="left"
            )
            within_ge = row_sorted.size - np.searchsorted(
                row_sorted, row, side="left"
            )
            probabilities = (1 + total_ge - within_ge) / denominator
            replicate_minima[replicate_index] = min(
                replicate_minima[replicate_index], float(probabilities.min())
            )
    return replicate_minima


def global_candidate_extremeness(
    model_id: str,
    real_scores: Sequence[float],
    word_lengths: Sequence[int],
    null_maxima: np.ndarray,
    *,
    slot_specific: bool,
) -> dict[str, object]:
    real_probabilities = model_tail_probabilities(
        real_scores, word_lengths, null_maxima, slot_specific=slot_specific
    )
    null = np.asarray(null_maxima, dtype=np.float64)
    if slot_specific:
        null_probabilities = np.empty_like(null)
        for column in range(null.shape[1]):
            values = null[:, column]
            sorted_values = np.sort(values)
            total_ge = len(values) - np.searchsorted(
                sorted_values, values, side="left"
            )
            null_probabilities[:, column] = total_ge / len(values)
        null_minima = null_probabilities.min(axis=1)
    else:
        null_minima = _pooled_leave_one_out_minima(
            np.asarray(word_lengths, dtype=np.int16), null
        )
    real_minimum = float(real_probabilities.min())
    return {
        "model_id": model_id,
        "tail_reference": "slot_specific" if slot_specific else "pooled_same_length",
        "real_minimum_tail_probability": real_minimum,
        "real_minimum_slot_indices": np.flatnonzero(
            np.isclose(real_probabilities, real_minimum, rtol=0, atol=1e-15)
        ).tolist(),
        "null_minimum_mean": float(null_minima.mean()),
        "null_minimum_median": float(np.median(null_minima)),
        "null_minimum_percentile_2_5": float(np.percentile(null_minima, 2.5)),
        "null_minimum_percentile_97_5": float(np.percentile(null_minima, 97.5)),
        "global_min_tail_empirical_p": float(
            (1 + np.count_nonzero(null_minima <= real_minimum))
            / (1 + null.shape[0])
        ),
    }


def length_sensitivity_rows(
    model_id: str,
    real_scores: Sequence[float],
    word_lengths: Sequence[int],
    null_maxima: np.ndarray,
) -> tuple[dict[str, object], ...]:
    real = np.asarray(real_scores, dtype=np.float64)
    lengths = np.asarray(word_lengths, dtype=np.int16)
    null = np.asarray(null_maxima, dtype=np.float64)
    rows = []
    for length in np.unique(lengths):
        mask = lengths == length
        real_block = real[mask]
        null_block = null[:, mask]
        pooled = null_block.reshape(-1)
        replicate_means = null_block.mean(axis=1)
        exact_counts = np.count_nonzero(null_block == 1.0, axis=1)
        tail_counts = np.count_nonzero(null_block >= 0.80, axis=1)
        rows.append(
            {
                "model_id": model_id,
                "length": int(length),
                "word_count": int(mask.sum()),
                "real_exact_match_count": int(np.count_nonzero(real_block == 1.0)),
                "null_expected_exact_match_count": float(exact_counts.mean()),
                "null_exact_count_percentile_2_5": float(np.percentile(exact_counts, 2.5)),
                "null_exact_count_percentile_97_5": float(np.percentile(exact_counts, 97.5)),
                "real_mean_nearest_similarity": float(real_block.mean()),
                "null_mean_nearest_similarity": float(pooled.mean()),
                "null_median_nearest_similarity": float(np.median(pooled)),
                "null_replicate_mean_percentile_2_5": float(np.percentile(replicate_means, 2.5)),
                "null_replicate_mean_percentile_97_5": float(np.percentile(replicate_means, 97.5)),
                "real_count_ge_0_80": int(np.count_nonzero(real_block >= 0.80)),
                "null_expected_count_ge_0_80": float(tail_counts.mean()),
                "null_tail_count_percentile_2_5": float(np.percentile(tail_counts, 2.5)),
                "null_tail_count_percentile_97_5": float(np.percentile(tail_counts, 97.5)),
            }
        )
    return tuple(rows)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2
        start = end
    return ranks


def repair_count_associations(
    repair_attempts: Sequence[float],
    statistic_values: Mapping[str, Sequence[float]],
) -> tuple[dict[str, object], ...]:
    repairs = np.asarray(repair_attempts, dtype=np.float64)
    rows = []
    for statistic, raw_values in statistic_values.items():
        values = np.asarray(raw_values, dtype=np.float64)
        ranked_repairs, ranked_values = _average_ranks(repairs), _average_ranks(values)
        rows.append(
            {
                "statistic": statistic,
                "pearson_correlation": (
                    None
                    if repairs.std() == 0 or values.std() == 0
                    else float(np.corrcoef(repairs, values)[0, 1])
                ),
                "spearman_correlation": (
                    None
                    if ranked_repairs.std() == 0 or ranked_values.std() == 0
                    else float(np.corrcoef(ranked_repairs, ranked_values)[0, 1])
                ),
            }
        )
    return tuple(rows)


def _two_sample_ks(left: Sequence[float], right: Sequence[float]) -> float:
    left_values, right_values = np.sort(left), np.sort(right)
    points = np.unique(np.concatenate((left_values, right_values)))
    left_cdf = np.searchsorted(left_values, points, side="right") / len(left_values)
    right_cdf = np.searchsorted(right_values, points, side="right") / len(right_values)
    return float(np.max(np.abs(left_cdf - right_cdf)))


def _simulate_model(
    model_id: str,
    canonical_forms: tuple[str, ...],
    word_lengths: np.ndarray,
    target_strings: tuple[str, ...],
    replicate_count: int,
    workers: int,
    generator: Callable[[int], GeneratedLexicon],
    progress: Callable[[str, int, int], None] | None,
) -> SimulatedModel:
    maxima = np.empty((replicate_count, len(canonical_forms)), dtype=np.float64)
    seeds = np.empty(replicate_count, dtype=np.uint64)
    rejections = np.empty(replicate_count, dtype=np.int32)
    repairs = np.empty(replicate_count, dtype=np.int32)
    restarts = np.empty(replicate_count, dtype=np.int16)
    generator_details: Counter[str] = Counter()
    structural_rows: list[dict[str, float]] = []
    generation_elapsed = matching_elapsed = diagnostics_elapsed = 0.0
    benchmark_generation = benchmark_matching = 0.0
    benchmark_count = min(10, replicate_count)
    started = time.perf_counter()
    for index in range(replicate_count):
        stage = time.perf_counter()
        generated = generator(index)
        generation_elapsed += time.perf_counter() - stage
        if index + 1 == benchmark_count:
            benchmark_generation = generation_elapsed
        stage = time.perf_counter()
        maxima[index] = exact_nearest_similarities(
            generated.forms, target_strings, workers=workers
        )
        matching_elapsed += time.perf_counter() - stage
        if index + 1 == benchmark_count:
            benchmark_matching = matching_elapsed
        stage = time.perf_counter()
        structural_rows.append(structural_diagnostics(canonical_forms, generated.forms))
        diagnostics_elapsed += time.perf_counter() - stage
        seeds[index] = generated.child_seed
        rejections[index] = generated.collision_rejections
        repairs[index] = generated.repair_attempts
        restarts[index] = generated.restart_count
        generator_details.update(dict(generated.diagnostics))
        if progress is not None:
            progress(model_id, index + 1, replicate_count)
    runtime = time.perf_counter() - started

    replicate_rows = []
    for index in range(replicate_count):
        replicate_rows.append(
            {
                "replicate_index": index,
                "child_seed": int(seeds[index]),
                "collision_rejections": int(rejections[index]),
                "repair_attempts": int(repairs[index]),
                "restart_count": int(restarts[index]),
                **sensitivity_statistics(maxima[index], word_lengths),
                **structural_rows[index],
            }
        )
    structural_fields = tuple(structural_rows[0])
    return SimulatedModel(
        model_id,
        maxima,
        seeds,
        rejections,
        repairs,
        restarts,
        tuple(replicate_rows),
        {
            "benchmark_replicates": benchmark_count,
            "benchmark_generation_seconds": benchmark_generation,
            "benchmark_matching_seconds": benchmark_matching,
            "benchmark_total_seconds": benchmark_generation + benchmark_matching,
            "projected_1000_seconds": (
                (benchmark_generation + benchmark_matching) / benchmark_count * 1000
            ),
            "full_generation_seconds": generation_elapsed,
            "full_matching_seconds": matching_elapsed,
            "full_structural_diagnostics_seconds": diagnostics_elapsed,
            "full_runtime_seconds": runtime,
            "seconds_per_replicate": runtime / replicate_count,
            "exact_comparisons_per_replicate": len(canonical_forms) * len(target_strings),
        },
        {
            "replicates_requiring_collision_rejection": int(np.count_nonzero(rejections)),
            "total_collision_rejections": int(rejections.sum()),
            "replicates_requiring_repair": int(np.count_nonzero(repairs)),
            "total_repair_attempts": int(repairs.sum()),
            "replicates_requiring_restart": int(np.count_nonzero(restarts)),
            "total_restarts": int(restarts.sum()),
            "failure_count": 0,
            "details": dict(sorted(generator_details.items())),
            "structural_diagnostic_means": {
                field: float(np.mean([row[field] for row in structural_rows]))
                for field in structural_fields
            },
        },
    )


def _model_identity(
    model_id: str,
    canonical_hash: str,
    target_hash: str,
    replicate_count: int,
    master_seed: int,
) -> str:
    payload = json.dumps(
        {
            "canonical_hash": canonical_hash,
            "generator_version": GENERATOR_VERSION,
            "master_seed": master_seed,
            "metric_version": METRIC_VERSION,
            "model_id": model_id,
            "replicate_count": replicate_count,
            "target_hash": target_hash,
            "view_version": VIEW_VERSION,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def run_null_sensitivity_suite(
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
    progress: Callable[[str, int, int], None] | None = None,
    frozen_v0: LoadedNullRun | None = None,
) -> SensitivityRunArtifacts:
    if replicate_count < 1:
        raise ValueError("replicate_count must be positive")
    if canonical_population.snapshot is None or external_population.snapshot is None:
        raise ValueError("content-addressed snapshots are required")
    frozen_v0 = frozen_v0 or load_null_run()
    if frozen_v0.best_similarity.shape[0] != replicate_count:
        raise ValueError(
            "sensitivity replicate count must equal frozen null_v0 replicate count"
        )
    canonical_forms = tuple(
        str(casefold_view(entry.canonical_form).value)
        for entry in canonical_population.entries
    )
    word_lengths = np.asarray(tuple(map(len, canonical_forms)), dtype=np.int16)
    target = build_patten_comparison_target(external_population.lexemes)
    target_bytes = ("\n".join(target.comparison_strings) + "\n").encode("utf-8")
    target_hash = hashlib.sha256(target_bytes).hexdigest()
    real_rows = real_nearest_neighbor_rows(
        canonical_population.entries, target, workers=workers
    )
    real_scores = np.asarray(
        [row["best_edit_similarity"] for row in real_rows], dtype=np.float64
    )
    if not np.array_equal(word_lengths, frozen_v0.word_lengths):
        raise ValueError("frozen null_v0 word slots do not match canonical snapshot")
    with frozen_v0.real_baseline_path.open(encoding="utf-8", newline="") as stream:
        frozen_baseline = tuple(csv.DictReader(stream))
    frozen_scores = np.asarray(
        [float(row["best_edit_similarity"]) for row in frozen_baseline]
    )
    if [row["canonical_form"] for row in frozen_baseline] != list(canonical_forms):
        raise ValueError("frozen null_v0 baseline order differs from canonical snapshot")
    if not np.allclose(real_scores, frozen_scores, rtol=0, atol=1e-12):
        raise ValueError("real nearest-neighbor scores differ from frozen null_v0")

    markov = fit_first_order_markov(canonical_forms)
    generators: tuple[tuple[str, Callable[[int], GeneratedLexicon]], ...] = (
        (
            WITHIN_WORD_MODEL,
            lambda index: generate_within_word_permutation(
                canonical_forms, index, master_seed=master_seed
            ),
        ),
        (
            POSITION_MODEL,
            lambda index: generate_length_position_shuffle(
                canonical_forms, index, master_seed=master_seed
            ),
        ),
        (
            MARKOV_MODEL,
            lambda index: generate_first_order_markov(
                canonical_forms, markov, index, master_seed=master_seed
            ),
        ),
        (
            REPAIR_SENSITIVITY_MODEL,
            lambda index: generate_unigram_repair_sensitivity(
                canonical_forms, index, master_seed=master_seed
            ),
        ),
    )
    simulations = {
        model_id: _simulate_model(
            model_id,
            canonical_forms,
            word_lengths,
            target.comparison_strings,
            replicate_count,
            workers,
            generator,
            progress,
        )
        for model_id, generator in generators
    }

    output = output_directory or config.RUNS_ROOT / "null_sensitivity_v1"
    cache_base = cache_root or config.CACHE_ROOT / "nulls"
    output_records: dict[str, dict[str, object]] = {}
    filename_stems = {
        WITHIN_WORD_MODEL: "within_word_permutation",
        POSITION_MODEL: "length_position",
        MARKOV_MODEL: "first_order_markov",
        REPAIR_SENSITIVITY_MODEL: "unigram_repair_sensitivity",
    }
    for model_id, simulation in simulations.items():
        identity = _model_identity(
            model_id,
            canonical_population.snapshot.sha256,
            target_hash,
            replicate_count,
            master_seed,
        )
        stem = filename_stems[model_id]
        maxima_path = (
            cache_base / model_id / f"sha256-{identity}" / f"{stem}_maxima.npz"
        )
        replicate_path = output / f"{stem}_replicates.csv"
        maxima_hash = _atomic_write(
            maxima_path,
            _npz_bytes(
                best_similarity=simulation.maxima,
                word_lengths=word_lengths,
                child_seeds=simulation.child_seeds,
                collision_rejections=simulation.collision_rejections,
                repair_attempts=simulation.repair_attempts,
                restart_counts=simulation.restart_counts,
            ),
            immutable=True,
        )
        replicate_hash = _atomic_write(
            replicate_path, _csv_bytes(simulation.replicate_rows)
        )
        output_records[model_id] = {
            "run_identity_sha256": identity,
            "replicate_summaries": {
                "path": str(replicate_path),
                "sha256": replicate_hash,
            },
            "word_maxima": {
                "path": str(maxima_path),
                "sha256": maxima_hash,
                "shape": list(simulation.maxima.shape),
            },
        }

    real_statistics = sensitivity_statistics(real_scores, word_lengths)
    v0_rows = tuple(
        {
            "replicate_index": index,
            **sensitivity_statistics(frozen_v0.best_similarity[index], word_lengths),
        }
        for index in range(replicate_count)
    )
    primary_maxima = {
        "canonical_unigram_null_v0": frozen_v0.best_similarity,
        WITHIN_WORD_MODEL: simulations[WITHIN_WORD_MODEL].maxima,
        POSITION_MODEL: simulations[POSITION_MODEL].maxima,
        MARKOV_MODEL: simulations[MARKOV_MODEL].maxima,
    }
    primary_rows = {
        "canonical_unigram_null_v0": v0_rows,
        WITHIN_WORD_MODEL: simulations[WITHIN_WORD_MODEL].replicate_rows,
        POSITION_MODEL: simulations[POSITION_MODEL].replicate_rows,
        MARKOV_MODEL: simulations[MARKOV_MODEL].replicate_rows,
    }
    global_rows = tuple(
        row
        for model_id in PRIMARY_MODELS
        for row in calibration_rows(model_id, real_statistics, primary_rows[model_id])
    )
    length_rows = tuple(
        row
        for model_id in PRIMARY_MODELS
        for row in length_sensitivity_rows(
            model_id, real_scores, word_lengths, primary_maxima[model_id]
        )
    )
    survival = {
        model_id: list(survival_curves(real_scores, maxima, SURVIVAL_GRID))
        for model_id, maxima in primary_maxima.items()
    }

    tail_probabilities = {
        model_id: model_tail_probabilities(
            real_scores,
            word_lengths,
            maxima,
            slot_specific=model_id == WITHIN_WORD_MODEL,
        )
        for model_id, maxima in primary_maxima.items()
    }
    fwer_probabilities = {
        model_id: same_length_fwer_probabilities(
            real_scores, word_lengths, maxima
        )
        for model_id, maxima in primary_maxima.items()
    }
    global_extremeness = tuple(
        global_candidate_extremeness(
            model_id,
            real_scores,
            word_lengths,
            primary_maxima[model_id],
            slot_specific=model_id == WITHIN_WORD_MODEL,
        )
        for model_id in PRIMARY_MODELS
    )

    candidate_rows = []
    for index, (real_row, frozen_row) in enumerate(zip(real_rows, frozen_baseline, strict=True)):
        row = dict(real_row)
        row["null_v0_length_tail_probability"] = float(
            tail_probabilities["canonical_unigram_null_v0"][index]
        )
        row["within_word_permutation_slot_tail_probability"] = float(
            tail_probabilities[WITHIN_WORD_MODEL][index]
        )
        row["position_length_tail_probability"] = float(
            tail_probabilities[POSITION_MODEL][index]
        )
        row["markov_length_tail_probability"] = float(
            tail_probabilities[MARKOV_MODEL][index]
        )
        for model_id in PRIMARY_MODELS:
            row[f"{model_id}_same_length_fwer"] = float(
                fwer_probabilities[model_id][index]
            )
        row["descriptive_worst_case_tail_probability"] = max(
            row["null_v0_length_tail_probability"],
            row["within_word_permutation_slot_tail_probability"],
            row["position_length_tail_probability"],
            row["markov_length_tail_probability"],
        )
        if not np.isclose(
            float(frozen_row["length_conditioned_tail_probability"]),
            row["null_v0_length_tail_probability"],
            rtol=0,
            atol=1e-15,
        ):
            raise ValueError("recomputed null_v0 candidate tail differs from frozen baseline")
        candidate_rows.append(row)

    with frozen_v0.replicate_summaries_path.open(encoding="utf-8", newline="") as stream:
        v0_summary_csv = tuple(csv.DictReader(stream))
    association_statistics = {
        field: [float(row[field]) for row in v0_summary_csv]
        for field in (
            "mean_nearest_similarity",
            "tail_count_ge_0_80",
            "tail_count_ge_0_85",
            "exact_match_word_count",
        )
    }
    repair_associations = repair_count_associations(
        [float(row["repair_attempts"]) for row in v0_summary_csv],
        association_statistics,
    )

    alternative_rows = simulations[REPAIR_SENSITIVITY_MODEL].replicate_rows
    repair_policy_comparison = []
    for statistic in GLOBAL_STATISTICS:
        original = np.asarray([float(row[statistic]) for row in v0_rows])
        alternative = np.asarray([float(row[statistic]) for row in alternative_rows])
        repair_policy_comparison.append(
            {
                "statistic": statistic,
                "original_mean": float(original.mean()),
                "alternative_mean": float(alternative.mean()),
                "mean_difference_alternative_minus_original": float(
                    alternative.mean() - original.mean()
                ),
                "two_sample_ks_distance": _two_sample_ks(original, alternative),
            }
        )

    structural_rows = []
    v0_structural = [
        structural_diagnostics(
            canonical_forms,
            generate_synthetic_lexicon(
                canonical_forms, index, master_seed=master_seed
            ).forms,
        )
        for index in range(10)
    ]
    for model_id, rows in (
        ("canonical_unigram_null_v0", v0_structural),
        *(
            (
                model_id,
                [
                    {
                        field: float(row[field])
                        for field in (
                            "global_character_tv",
                            "initial_character_tv",
                            "final_character_tv",
                            "length_position_character_tv",
                            "character_bigram_tv",
                        )
                    }
                    for row in simulations[model_id].replicate_rows
                ],
            )
            for model_id in (WITHIN_WORD_MODEL, POSITION_MODEL, MARKOV_MODEL)
        ),
    ):
        for field in rows[0]:
            values = np.asarray([row[field] for row in rows])
            structural_rows.append(
                {
                    "model_id": model_id,
                    "diagnostic": field,
                    "replicates": len(rows),
                    "mean": float(values.mean()),
                    "median": float(np.median(values)),
                    "percentile_2_5": float(np.percentile(values, 2.5)),
                    "percentile_97_5": float(np.percentile(values, 97.5)),
                }
            )

    global_path = output / "sensitivity_global_summary.csv"
    candidate_path = output / "candidate_sensitivity.csv"
    structural_path = output / "sensitivity_structural_diagnostics.csv"
    repair_path = output / "null_v0_repair_associations.csv"
    global_hash = _atomic_write(global_path, _csv_bytes(global_rows))
    candidate_hash = _atomic_write(candidate_path, _csv_bytes(candidate_rows))
    structural_hash = _atomic_write(structural_path, _csv_bytes(structural_rows))
    repair_hash = _atomic_write(repair_path, _csv_bytes(repair_associations))
    frozen_manifest_hash, _ = sha256_file(frozen_v0.manifest_path)
    frozen_baseline_hash, _ = sha256_file(frozen_v0.real_baseline_path)

    manifest: dict[str, object] = {
        "schema_version": 1,
        "experiment": "enochian_patten_null_sensitivity_v1",
        "methodological_status": "structured_null_sensitivity_analysis",
        "generated_at": timestamp or datetime.now(UTC).isoformat(),
        "git_commit": git_commit or _git_commit(),
        "master_seed": master_seed,
        "replicates_per_model": replicate_count,
        "metric": {
            "name": "normalized_levenshtein_similarity",
            "formula": "1 - edit_distance / max(len(left), len(right))",
            "version": METRIC_VERSION,
            "comparison_view": "casefold",
            "comparison_view_version": VIEW_VERSION,
        },
        "datasets": {
            "canonical_snapshot_sha256": canonical_population.snapshot.sha256,
            "canonical_word_count": len(canonical_forms),
            "patten_external_snapshot_sha256": external_population.snapshot.sha256,
            "patten_unique_target_sha256": target_hash,
            "patten_unique_target_count": len(target.comparison_strings),
            "real_baseline_sha256": frozen_baseline_hash,
        },
        "frozen_null_v0": {
            "manifest_path": str(frozen_v0.manifest_path),
            "manifest_sha256": frozen_manifest_hash,
            "maxima_path": str(frozen_v0.maxima_path),
            "maxima_sha256": frozen_v0.manifest["outputs"]["null_word_maxima"]["sha256"],
            "regenerated": False,
        },
        "null_v0_derived_hypotheses": [
            {
                "statistic": "exact_match_count_length_ge_5",
                "status": "null_v0_derived_hypothesis",
                "frozen_definition": "exact match and canonical length >= 5",
            },
            {
                "statistic": "count_length_7_similarity_ge_0_80",
                "status": "null_v0_derived_hypothesis",
                "frozen_definition": "canonical length == 7 and edit similarity >= 0.80",
            },
        ],
        "model_definitions": {
            WITHIN_WORD_MODEL: {
                "generator_version": GENERATOR_VERSION,
                "fixed": ["word slots", "per-slot length", "per-slot character multiset", "global character multiset", "lexicon uniqueness"],
                "randomized": ["within-word character order"],
                "uniqueness": "uniform multiset permutations sampled without replacement within each anagram group",
                "diagnostics": anagram_group_diagnostics(canonical_forms),
            },
            POSITION_MODEL: {
                "generator_version": GENERATOR_VERSION,
                "fixed": ["word count by length", "exact length-position character counts", "global character counts", "lexicon uniqueness"],
                "randomized": ["cross-position associations within words"],
                "uniqueness": "collision-reducing swaps between rows within one position column",
                "strata": list(position_stratum_diagnostics(canonical_forms)),
            },
            MARKOV_MODEL: {
                "generator_version": GENERATOR_VERSION,
                "fixed": ["word count by length", "exact length multiset", "first-order transition model", "lexicon uniqueness"],
                "randomized": ["word identities", "higher-order character dependencies", "global character counts"],
                "uniqueness": "length-conditioned model sampling without replacement by rejection",
                "smoothing": "none",
                "boundary_states": [START, END],
                "transition_counts": [list(value) for value in markov.transition_counts],
                "supported_lengths": list(markov.supported_lengths),
            },
            REPAIR_SENSITIVITY_MODEL: {
                "generator_version": GENERATOR_VERSION,
                "fixed": ["same initial v0 shuffle", "word lengths", "global character multiset", "lexicon uniqueness"],
                "uniqueness": "uniform choice among a 256-proposal batch of collision-reducing swaps for the first duplicate slot",
                "limitation": "independent swap-selection policy, but still in the same local character-swap repair family as null_v0",
            },
        },
        "performance": {
            model_id: simulation.performance
            for model_id, simulation in simulations.items()
        },
        "generator_summaries": {
            model_id: simulation.generator_summary
            for model_id, simulation in simulations.items()
        },
        "real_statistics": real_statistics,
        "global_candidate_extremeness": list(global_extremeness),
        "length_sensitivity": list(length_rows),
        "survival_curves": survival,
        "null_v0_repair_associations": list(repair_associations),
        "repair_policy_comparison": repair_policy_comparison,
        "outputs": {
            **output_records,
            "sensitivity_global_summary": {"path": str(global_path), "sha256": global_hash},
            "candidate_sensitivity": {"path": str(candidate_path), "sha256": candidate_hash},
            "structural_diagnostics": {"path": str(structural_path), "sha256": structural_hash},
            "null_v0_repair_associations": {"path": str(repair_path), "sha256": repair_hash},
        },
    }
    manifest_path = output / "sensitivity_manifest.json"
    manifest_hash = _atomic_write(manifest_path, manifest_bytes(manifest))
    return SensitivityRunArtifacts(
        manifest_path,
        global_path,
        candidate_path,
        structural_path,
        repair_path,
        manifest_hash,
        manifest,
    )


def run_default_null_sensitivity_suite(**kwargs: object) -> SensitivityRunArtifacts:
    canonical, external = load_default_populations()
    return run_null_sensitivity_suite(canonical, external, **kwargs)


def load_sensitivity_run(
    manifest_path: Path | None = None,
) -> LoadedSensitivityRun:
    path = manifest_path or config.RUNS_ROOT / "null_sensitivity_v1" / "sensitivity_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("experiment") != "enochian_patten_null_sensitivity_v1":
        raise ValueError(f"unexpected sensitivity manifest: {path}")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise ValueError("sensitivity manifest has no outputs mapping")

    def verified(value: Mapping[str, object]) -> Path:
        output_path = Path(str(value["path"]))
        digest, _ = sha256_file(output_path)
        if digest != value.get("sha256"):
            raise ValueError(f"sensitivity output checksum mismatch: {output_path}")
        return output_path

    global_path = verified(outputs["sensitivity_global_summary"])
    candidate_path = verified(outputs["candidate_sensitivity"])
    structural_path = verified(outputs["structural_diagnostics"])
    repair_path = verified(outputs["null_v0_repair_associations"])
    replicate_paths: dict[str, Path] = {}
    maxima_paths: dict[str, Path] = {}
    maxima: dict[str, np.ndarray] = {}
    for model_id in (WITHIN_WORD_MODEL, POSITION_MODEL, MARKOV_MODEL, REPAIR_SENSITIVITY_MODEL):
        model_outputs = outputs[model_id]
        replicate_paths[model_id] = verified(model_outputs["replicate_summaries"])
        maxima_paths[model_id] = verified(model_outputs["word_maxima"])
        with np.load(maxima_paths[model_id], allow_pickle=False) as arrays:
            maxima[model_id] = arrays["best_similarity"].copy()
    return LoadedSensitivityRun(
        path,
        manifest,
        global_path,
        candidate_path,
        structural_path,
        repair_path,
        replicate_paths,
        maxima_paths,
        maxima,
    )


__all__ = [
    "DEFAULT_REPLICATES",
    "END",
    "GENERATOR_VERSION",
    "GLOBAL_STATISTICS",
    "MARKOV_MODEL",
    "POSITION_MODEL",
    "PRIMARY_MODELS",
    "REPAIR_SENSITIVITY_MODEL",
    "START",
    "WITHIN_WORD_MODEL",
    "FirstOrderMarkovModel",
    "GeneratedLexicon",
    "LoadedSensitivityRun",
    "SensitivityRunArtifacts",
    "anagram_group_diagnostics",
    "calibration_rows",
    "derive_sensitivity_seed",
    "distinct_permutation_count",
    "fit_first_order_markov",
    "generate_first_order_markov",
    "generate_length_position_shuffle",
    "generate_unigram_repair_sensitivity",
    "generate_within_word_permutation",
    "global_candidate_extremeness",
    "length_sensitivity_rows",
    "load_sensitivity_run",
    "model_tail_probabilities",
    "position_stratum_diagnostics",
    "repair_count_associations",
    "run_default_null_sensitivity_suite",
    "run_null_sensitivity_suite",
    "same_length_fwer_probabilities",
    "sample_length_conditioned_markov_word",
    "sensitivity_statistics",
    "structural_diagnostics",
]
