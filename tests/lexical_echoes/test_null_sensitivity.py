from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from enochian_lm.lexical_echoes.models import ExternalLexeme
from enochian_lm.lexical_echoes.null_calibration import (
    exact_nearest_similarities,
    load_null_run,
    run_null_calibration,
)
from enochian_lm.lexical_echoes.null_sensitivity import (
    MARKOV_MODEL,
    POSITION_MODEL,
    WITHIN_WORD_MODEL,
    fit_first_order_markov,
    generate_first_order_markov,
    generate_length_position_shuffle,
    generate_unigram_repair_sensitivity,
    generate_within_word_permutation,
    global_candidate_extremeness,
    load_sensitivity_run,
    model_tail_probabilities,
    run_null_sensitivity_suite,
    same_length_fwer_probabilities,
    sample_length_conditioned_markov_word,
    sensitivity_statistics,
)
from enochian_lm.lexical_echoes.populations import (
    CanonicalPopulation,
    DatasetSnapshot,
    ExternalPopulation,
    ExternalPopulationAudit,
    canonical_population_from_records,
)


def _canonical(*forms: str, gloss: str = "fixture gloss") -> CanonicalPopulation:
    population = canonical_population_from_records(
        [
            {
                "canonical": form,
                "senses": [{"definition": gloss, "confidence": 1.0}],
                "alternates": [],
            }
            for form in forms
        ]
    )
    return replace(
        population,
        snapshot=DatasetSnapshot(Path("fixture-canonical.jsonl"), "a" * 64, 0, len(forms)),
    )


def _external(*forms: str) -> ExternalPopulation:
    lexemes = tuple(
        ExternalLexeme(
            external_lexeme_id=f"fixture:{index}",
            source_id="fixture",
            artifact_id="fixture",
            raw_source_order=index,
            raw_source_locator=f"fixture:{index}",
            source_headword=form,
            source_form=form,
            segment_index=1,
            segment_count=1,
            segmentation_rule="fixture",
            segmentation_version="1",
            page_number=None,
            page_facs=None,
            leme_correspondences=(),
            legibility_status="fully_legible",
            eligibility_status="included_primary_v0",
        )
        for index, form in enumerate(forms, 1)
    )
    audit = ExternalPopulationAudit(
        raw_source_entries=len(lexemes),
        fully_legible_source_entries=len(lexemes),
        included_source_entries=len(lexemes),
        external_lexeme_count=len(lexemes),
        segmented_source_entries=0,
        excluded_partially_legible=0,
        excluded_gap_only=0,
        excluded_other_unusable=0,
        excluded_structurally_ambiguous=0,
    )
    return ExternalPopulation(
        lexemes,
        audit,
        DatasetSnapshot(Path("fixture-external.jsonl"), "b" * 64, 0, len(lexemes)),
    )


def _position_counts(forms: tuple[str, ...]) -> Counter[tuple[int, int, str]]:
    return Counter(
        (len(word), position, character)
        for word in forms
        for position, character in enumerate(word)
    )


def test_within_word_null_preserves_slot_multisets_and_anagram_uniqueness() -> None:
    forms = ("ab", "ba", "aab", "abc", "zz")
    first = generate_within_word_permutation(forms, 4)
    repeated = generate_within_word_permutation(forms, 4)

    assert first == repeated
    assert first.model_id == WITHIN_WORD_MODEL
    assert len(set(first.forms)) == len(forms)
    assert [sorted(value) for value in first.forms] == [sorted(value) for value in forms]
    assert Counter("".join(first.forms)) == Counter("".join(forms))
    assert generate_within_word_permutation(("a", "b"), 0).forms == ("a", "b")


def test_position_null_preserves_every_length_position_column() -> None:
    forms = ("aa", "ab", "ba", "bb", "abc", "bca", "cab")
    first = generate_length_position_shuffle(forms, 5)

    assert first == generate_length_position_shuffle(forms, 5)
    assert first.model_id == POSITION_MODEL
    assert len(set(first.forms)) == len(forms)
    assert Counter(map(len, first.forms)) == Counter(map(len, forms))
    assert _position_counts(first.forms) == _position_counts(forms)


def test_markov_fit_conditioning_boundaries_and_determinism() -> None:
    forms = ("ab", "ac", "ba", "bca")
    model = fit_first_order_markov(forms)
    counts = {(left, right): count for left, right, count in model.transition_counts}
    probabilities = {
        (left, right): value for left, right, value in model.transition_probabilities
    }

    assert counts[('<START>', 'a')] == 2
    assert counts[('a', '<END>')] == 2
    assert probabilities[('c', 'a')] > 0
    rng = random.Random(10)
    samples = [sample_length_conditioned_markov_word(model, 3, rng) for _ in range(30)]
    assert all(len(value) == 3 for value in samples)
    assert all(
        (left, right) in probabilities
        for value in samples
        for left, right in zip(("<START>", *value), (*value, "<END>"), strict=True)
    )
    with pytest.raises(ValueError, match="unsupported"):
        sample_length_conditioned_markov_word(model, 9, rng)

    generated = generate_first_order_markov(forms, model, 8)
    assert generated == generate_first_order_markov(forms, model, 8)
    assert generated.model_id == MARKOV_MODEL
    assert len(set(generated.forms)) == len(forms)
    assert Counter(map(len, generated.forms)) == Counter(map(len, forms))


def test_sensitivity_statistics_keep_frozen_and_prior_derived_fields() -> None:
    stats = sensitivity_statistics((1.0, 0.8, 0.9, 0.7), (5, 7, 7, 3))

    assert stats["exact_match_word_count"] == 1
    assert stats["tail_count_ge_0_80"] == 3
    assert stats["exact_match_count_length_ge_5"] == 1
    assert stats["count_length_7_similarity_ge_0_80"] == 2


def test_tail_fwer_and_leave_one_out_global_calibration() -> None:
    real = np.asarray((0.9, 0.7, 0.8))
    lengths = np.asarray((2, 2, 3))
    null = np.asarray(((0.8, 0.6, 0.9), (0.9, 0.8, 0.7), (0.7, 0.7, 0.8)))

    pooled = model_tail_probabilities(real, lengths, null, slot_specific=False)
    slot = model_tail_probabilities(real, lengths, null, slot_specific=True)
    fwer = same_length_fwer_probabilities(real, lengths, null)
    global_result = global_candidate_extremeness(
        "fixture", real, lengths, null, slot_specific=False
    )

    assert pooled.tolist() == pytest.approx((2 / 7, 6 / 7, 3 / 4))
    assert slot.tolist() == pytest.approx((2 / 4, 3 / 4, 3 / 4))
    assert fwer.tolist() == pytest.approx((2 / 4, 4 / 4, 3 / 4))
    assert 0 < global_result["global_min_tail_empirical_p"] <= 1
    assert global_result["real_minimum_tail_probability"] == pytest.approx(2 / 7)
    assert global_result["global_min_tail_empirical_p"] == 0.5
    assert global_result["tail_reference"] == "pooled_same_length"


def test_alternative_unigram_repair_preserves_defining_constraints() -> None:
    forms = ("a", "b", "abba", "cdef", "ghijk")
    first = generate_unigram_repair_sensitivity(forms, 7)

    assert first == generate_unigram_repair_sensitivity(forms, 7)
    assert Counter(map(len, first.forms)) == Counter(map(len, forms))
    assert Counter("".join(first.forms)) == Counter("".join(forms))
    assert len(set(first.forms)) == len(forms)


def test_copy_and_invariant_fixtures_have_expected_permutation_behavior() -> None:
    copy_forms = ("abcdef", "ghijkl", "mnopqr", "stuvwx")
    copy_real = exact_nearest_similarities(copy_forms, copy_forms)
    copy_null = np.asarray(
        [
            exact_nearest_similarities(
                generate_within_word_permutation(copy_forms, index).forms,
                copy_forms,
            )
            for index in range(100)
        ]
    )
    assert model_tail_probabilities(
        copy_real, tuple(map(len, copy_forms)), copy_null, slot_specific=True
    ).min() <= 2 / 101

    invariant = ("aaaa", "bbbb")
    invariant_null = np.asarray(
        [
            exact_nearest_similarities(
                generate_within_word_permutation(invariant, index).forms, invariant
            )
            for index in range(10)
        ]
    )
    assert np.all(invariant_null == 1.0)
    assert np.all(
        model_tail_probabilities(
            np.ones(2), (4, 4), invariant_null, slot_specific=True
        )
        == 1.0
    )


def test_position_and_bigram_driven_fixtures_are_absorbed_by_matching_nulls() -> None:
    position_forms = ("ax", "ay", "bx", "by")
    position_scores = np.asarray(
        [
            exact_nearest_similarities(
                generate_length_position_shuffle(position_forms, index).forms,
                position_forms,
            )
            for index in range(20)
        ]
    )
    assert np.all(position_scores == 1.0)

    bigram_forms = ("abab", "baba")
    model = fit_first_order_markov(bigram_forms)
    markov_scores = np.asarray(
        [
            exact_nearest_similarities(
                generate_first_order_markov(bigram_forms, model, index).forms,
                bigram_forms,
            )
            for index in range(20)
        ]
    )
    assert np.all(markov_scores == 1.0)


def test_generators_are_isolated_from_glosses_and_patten() -> None:
    first = _canonical("abcd", "efgh", gloss="one")
    second = _canonical("abcd", "efgh", gloss="unrelated")
    first_forms = tuple(entry.canonical_form for entry in first.entries)
    second_forms = tuple(entry.canonical_form for entry in second.entries)

    assert generate_within_word_permutation(first_forms, 2) == generate_within_word_permutation(second_forms, 2)
    assert generate_length_position_shuffle(first_forms, 2) == generate_length_position_shuffle(second_forms, 2)
    assert generate_first_order_markov(first_forms, fit_first_order_markov(first_forms), 2) == generate_first_order_markov(second_forms, fit_first_order_markov(second_forms), 2)


def test_sensitivity_persistence_and_npz_reload(tmp_path: Path) -> None:
    canonical = _canonical("abcd", "efgh", "ijkl", "mnop")
    external = _external("abcd", "abce", "wxyz", "mnop")
    v0 = run_null_calibration(
        canonical,
        external,
        replicate_count=5,
        output_directory=tmp_path / "v0-run",
        cache_directory=tmp_path / "v0-cache",
        timestamp="2000-01-01T00:00:00+00:00",
        git_commit="fixture",
    )
    artifacts = run_null_sensitivity_suite(
        canonical,
        external,
        replicate_count=5,
        output_directory=tmp_path / "sensitivity-run",
        cache_root=tmp_path / "sensitivity-cache",
        timestamp="2000-01-01T00:00:00+00:00",
        git_commit="fixture",
        frozen_v0=load_null_run(v0.manifest_path),
    )
    loaded = load_sensitivity_run(artifacts.manifest_path)

    assert loaded.manifest["datasets"]["canonical_snapshot_sha256"] == "a" * 64
    assert loaded.manifest["datasets"]["patten_external_snapshot_sha256"] == "b" * 64
    assert set(loaded.maxima_by_model) == {
        WITHIN_WORD_MODEL,
        POSITION_MODEL,
        MARKOV_MODEL,
        "canonical_unigram_null_v0_repair_sensitivity",
    }
    assert all(values.shape == (5, 4) for values in loaded.maxima_by_model.values())
