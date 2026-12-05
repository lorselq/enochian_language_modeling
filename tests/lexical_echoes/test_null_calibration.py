from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from enochian_lm.lexical_echoes.discovery import normalized_levenshtein
from enochian_lm.lexical_echoes.models import (
    CanonicalLexeme,
    DictionarySense,
    ExternalLexeme,
)
from enochian_lm.lexical_echoes.null_calibration import (
    build_patten_comparison_target,
    derive_child_seed,
    empirical_probability,
    exact_nearest_similarities,
    generate_synthetic_lexicon,
    length_conditioned_tail_probabilities,
    length_stratification,
    load_null_run,
    manifest_bytes,
    real_nearest_neighbor_rows,
    run_null_calibration,
    statistic_calibration,
    summarize_lexicon,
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


def test_synthetic_lexicon_preserves_every_declared_constraint() -> None:
    forms = ("a", "b", "abba", "cdef", "ghijk")
    synthetic = generate_synthetic_lexicon(forms, 7)

    assert len(synthetic.forms) == len(forms)
    assert Counter(map(len, synthetic.forms)) == Counter(map(len, forms))
    assert Counter("".join(synthetic.forms)) == Counter("".join(forms))
    assert len(set(synthetic.forms)) == len(forms)


def test_generation_is_seeded_distinct_and_allows_real_or_target_overlap() -> None:
    forms = ("ab", "cd", "ef", "gh")
    first = generate_synthetic_lexicon(forms, 3)
    repeated = generate_synthetic_lexicon(forms, 3)
    different = generate_synthetic_lexicon(forms, 4)

    assert first == repeated
    assert first.child_seed == derive_child_seed(3)
    assert first.forms != different.forms
    assert generate_synthetic_lexicon(("a", "b"), 0).forms in {
        ("a", "b"),
        ("b", "a"),
    }


def test_exact_matching_agrees_with_brute_force_and_worker_count() -> None:
    queries = ("abc", "kitten", "zz")
    targets = ("abd", "sitting", "abc", "z")
    actual = exact_nearest_similarities(queries, targets, workers=1)
    parallel = exact_nearest_similarities(queries, targets, workers=2)
    expected = np.asarray(
        [
            max(normalized_levenshtein(query, target)[1] for target in targets)
            for query in queries
        ]
    )

    assert np.array_equal(actual, parallel)
    assert actual == pytest.approx(expected)


def test_duplicate_targets_do_not_change_scores_and_ties_are_deterministic() -> None:
    assert exact_nearest_similarities(("abc",), ("abd",))[0] == pytest.approx(
        exact_nearest_similarities(("abc",), ("abd", "abd"))[0]
    )
    entries = (
        CanonicalLexeme("canonical:ad", "ad", (DictionarySense("gloss", 1.0),), ()),
    )
    target = build_patten_comparison_target(_external("ac", "ab", "AB").lexemes)
    row = real_nearest_neighbor_rows(entries, target)[0]

    assert target.comparison_strings == ("ab", "ac")
    assert row["best_patten_form"] == "ab"
    assert row["tied_best_patten_forms_json"] == '["ab","ac"]'
    assert row["best_edit_similarity"] == 0.5


def test_frozen_statistics_and_empirical_probability() -> None:
    summary = summarize_lexicon((1.0, 0.95, 0.90, 0.85, 0.80, 0.70))

    assert summary.exact_match_word_count == 1
    assert summary.tail_count_ge_0_80 == 5
    assert summary.tail_count_ge_0_85 == 4
    assert summary.tail_count_ge_0_90 == 3
    assert summary.tail_count_ge_0_95 == 2
    assert summary.mean_nearest_similarity == pytest.approx(0.8666666667)
    assert summary.median_nearest_similarity == pytest.approx(0.875)
    assert empirical_probability(2, (1, 2, 3)) == 0.75

    calibration = statistic_calibration(summary, (summary, summary))
    assert {row["statistic"] for row in calibration} >= {
        "exact_match_word_count",
        "mean_nearest_similarity",
    }
    assert all(row["empirical_probability"] == 1.0 for row in calibration)


def test_length_conditioning_and_stratification() -> None:
    real = np.asarray((0.9, 0.5, 1.0))
    lengths = np.asarray((2, 3, 2))
    null = np.asarray(((0.9, 0.2, 0.7), (0.8, 0.6, 1.0)))

    probabilities = length_conditioned_tail_probabilities(real, lengths, null)
    rows = {row["length"]: row for row in length_stratification(real, lengths, null)}

    assert probabilities[0] == pytest.approx(3 / 5)
    assert probabilities[1] == pytest.approx(2 / 3)
    assert probabilities[2] == pytest.approx(2 / 5)
    assert rows[2]["real_word_count"] == 2
    assert rows[2]["real_exact_match_count"] == 1
    assert rows[2]["null_expected_exact_match_count"] == 0.5


def test_run_persistence_is_checksum_verified_and_reproducible(tmp_path: Path) -> None:
    canonical = _canonical("abcd", "efgh", "ijkl", "mnop")
    external = _external("abcd", "abce", "wxyz", "mnop")
    output = tmp_path / "run"
    cache = tmp_path / "cache"
    first = run_null_calibration(
        canonical,
        external,
        replicate_count=5,
        output_directory=output,
        cache_directory=cache,
        timestamp="2000-01-01T00:00:00+00:00",
        git_commit="fixture",
    )
    loaded = load_null_run(first.manifest_path)
    second = run_null_calibration(
        canonical,
        external,
        replicate_count=5,
        output_directory=output,
        cache_directory=cache,
        timestamp="2000-01-01T00:00:00+00:00",
        git_commit="fixture",
    )

    assert loaded.best_similarity.shape == (5, 4)
    assert loaded.word_lengths.tolist() == [4, 4, 4, 4]
    assert first.maxima_sha256 == second.maxima_sha256
    assert first.real_baseline_sha256 == second.real_baseline_sha256
    assert first.replicate_summaries_sha256 == second.replicate_summaries_sha256
    assert first.manifest["datasets"]["enochian_canonical"]["sha256"] == "a" * 64
    assert first.manifest["datasets"]["patten_external_v0"]["sha256"] == "b" * 64
    assert manifest_bytes({"b": 1, "a": 2}) == manifest_bytes({"a": 2, "b": 1})


def test_glosses_and_source_metadata_are_isolated_from_generation_and_scoring() -> None:
    first = _canonical("abcd", "efgh", gloss="first gloss")
    second = _canonical("abcd", "efgh", gloss="unrelated replacement")
    target = build_patten_comparison_target(_external("abce", "efgh").lexemes)

    assert generate_synthetic_lexicon(
        tuple(item.canonical_form for item in first.entries), 9
    ) == generate_synthetic_lexicon(
        tuple(item.canonical_form for item in second.entries), 9
    )
    first_rows = real_nearest_neighbor_rows(first.entries, target)
    second_rows = real_nearest_neighbor_rows(second.entries, target)
    assert [row["best_edit_similarity"] for row in first_rows] == [
        row["best_edit_similarity"] for row in second_rows
    ]
    assert first_rows[0]["dictionary_senses_json"] != second_rows[0][
        "dictionary_senses_json"
    ]


def test_copied_target_fixture_is_extreme_under_the_null() -> None:
    forms = ("abcdef", "ghijkl", "mnopqr", "stuvwx")
    targets = forms
    real = summarize_lexicon(exact_nearest_similarities(forms, targets))
    null = tuple(
        summarize_lexicon(
            exact_nearest_similarities(
                generate_synthetic_lexicon(forms, index).forms, targets
            )
        )
        for index in range(100)
    )

    assert real.exact_match_word_count == len(forms)
    assert empirical_probability(
        real.exact_match_word_count,
        [item.exact_match_word_count for item in null],
    ) <= 2 / 101


def test_null_generated_fixture_is_not_systematically_extreme() -> None:
    slots = ("abcdef", "ghijkl", "mnopqr", "stuvwx")
    targets = ("abcdef", "abqdef", "ghijxx", "mnoprr", "stuvzz", "zzzzzz")
    reference = [
        summarize_lexicon(
            exact_nearest_similarities(
                generate_synthetic_lexicon(slots, index).forms, targets
            )
        ).mean_nearest_similarity
        for index in range(100)
    ]
    probabilities = [
        empirical_probability(
            summarize_lexicon(
                exact_nearest_similarities(
                    generate_synthetic_lexicon(slots, index).forms, targets
                )
            ).mean_nearest_similarity,
            reference,
        )
        for index in range(100, 120)
    ]

    assert 0.2 < float(np.mean(probabilities)) < 0.8

