from __future__ import annotations

import random
from collections import Counter

import pytest

from enochian_lm.lexical_echoes.higher_order_null import (
    END,
    START_1,
    START_2,
    distinct_multiset_permutations,
    exact_permutation_audit,
    fit_second_order_markov,
    generate_second_order_markov,
    sample_length_conditioned_second_order_word,
)
from enochian_lm.lexical_echoes.null_sensitivity import (
    calibration_rows,
    sensitivity_statistics,
    structural_diagnostics,
)


FORMS = ("ab", "ac", "ba", "bca", "cab")


def test_second_order_fit_preserves_start_end_and_observed_transitions() -> None:
    model = fit_second_order_markov(FORMS)
    counts = {
        (left, right, target): count
        for left, right, target, count in model.transition_counts
    }

    assert counts[START_1, START_2, "a"] == 2
    assert counts[START_1, START_2, "b"] == 2
    assert counts["a", "b", END] == 2
    assert model.supported_lengths == (2, 3)


def test_second_order_conditioning_uses_only_supported_paths_and_exact_length() -> None:
    model = fit_second_order_markov(FORMS)
    supported = {
        (left, right, target)
        for left, right, target, _ in model.transition_counts
    }
    samples = [
        sample_length_conditioned_second_order_word(model, 3, random.Random(seed))
        for seed in range(20)
    ]

    assert all(len(word) == 3 for word in samples)
    for word in samples:
        path = (START_1, START_2, *word, END)
        assert all(
            (path[index], path[index + 1], path[index + 2]) in supported
            for index in range(len(word) + 1)
        )
    with pytest.raises(ValueError, match="unsupported"):
        sample_length_conditioned_second_order_word(model, 9, random.Random(1))


def test_second_order_lexicon_is_deterministic_unique_and_length_preserving() -> None:
    model = fit_second_order_markov(FORMS)
    generated = generate_second_order_markov(FORMS, model, 0)

    assert generated == generate_second_order_markov(FORMS, model, 0)
    assert Counter(map(len, generated.forms)) == Counter(map(len, FORMS))
    assert len(generated.forms) == len(set(generated.forms)) == len(FORMS)
    assert generated.collision_rejections > 0


def test_frozen_primary_statistics_and_empirical_probability() -> None:
    real = sensitivity_statistics((1.0, 0.8, 0.9, 0.7), (5, 7, 7, 3))
    null = (
        {**real, "exact_match_count_length_ge_5": 0, "count_length_7_similarity_ge_0_80": 1},
        {**real, "exact_match_count_length_ge_5": 1, "count_length_7_similarity_ge_0_80": 2},
        {**real, "exact_match_count_length_ge_5": 2, "count_length_7_similarity_ge_0_80": 2},
    )
    rows = {row["statistic"]: row for row in calibration_rows("fixture", real, null)}

    assert real["exact_match_count_length_ge_5"] == 1
    assert real["count_length_7_similarity_ge_0_80"] == 2
    assert rows["exact_match_count_length_ge_5"]["empirical_probability"] == 3 / 4
    assert rows["count_length_7_similarity_ge_0_80"]["empirical_probability"] == 3 / 4


def test_distinct_permutations_and_exact_audit() -> None:
    permutations = tuple(distinct_multiset_permutations("nazarth"))
    baseline = ({
        "canonical_form": "nazarth",
        "best_patten_form": "nazareth",
        "best_edit_similarity": 0.875,
    },)
    audit = exact_permutation_audit(
        ("NAZARTH",), ("nazareth", "random"), baseline
    )[0]

    assert len(permutations) == len(set(permutations)) == 2520
    assert "nazarth" in permutations
    assert audit["distinct_permutation_count"] == 2520
    assert audit["permutations_ge_actual"] >= 1
    assert audit["exact_permutation_tail_probability"] == (
        audit["permutations_ge_actual"] / 2520
    )


def test_structural_diagnostics_include_bigram_and_trigram_distance() -> None:
    diagnostics = structural_diagnostics(("abcd", "bcda"), ("abdc", "bdca"))

    assert 0 <= diagnostics["character_bigram_tv"] <= 1
    assert 0 <= diagnostics["character_trigram_tv"] <= 1
    assert diagnostics["character_trigram_tv"] > 0


def test_generator_fit_is_isolated_from_external_data_and_semantics() -> None:
    first = fit_second_order_markov(FORMS)
    same_forms_from_unrelated_metadata = tuple(value for value in FORMS)
    second = fit_second_order_markov(same_forms_from_unrelated_metadata)

    assert first == second
    assert generate_second_order_markov(FORMS, first, 3) == generate_second_order_markov(
        same_forms_from_unrelated_metadata, second, 3
    )
