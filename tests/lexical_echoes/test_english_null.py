from __future__ import annotations

import csv
import gzip
import json
from collections import Counter

import numpy as np

from enochian_lm.lexical_echoes.acquisition import sha256_file
from enochian_lm.lexical_echoes.english_null import (
    PRIMARY_STATISTICS,
    build_exact_search_index,
    exact_nearest_english,
    load_frozen_english_target,
    reference_nearest_scores,
)
from enochian_lm.lexical_echoes.higher_order_null import (
    fit_second_order_markov,
    generate_second_order_markov,
)
from enochian_lm.lexical_echoes.null_sensitivity import (
    calibration_rows,
    length_sensitivity_rows,
    sensitivity_statistics,
)


def test_frozen_english_target_reuses_manifest_population_without_filtering(tmp_path) -> None:
    snapshot = tmp_path / "comparison_forms.jsonl.gz"
    records = [
        {
            "source_id": "eebo_tcp_pre1584_english",
            "view_id": "latin_alphabetic_casefold",
            "view_version": "1",
            "comparison_form": value,
        }
        for value in ("a", "purg", "rareword")
    ]
    with gzip.GzipFile(filename="", fileobj=snapshot.open("wb"), mode="wb", mtime=0) as stream:
        for record in records:
            stream.write((json.dumps(record, sort_keys=True) + "\n").encode())
    snapshot_hash, size = sha256_file(snapshot)
    summary = tmp_path / "source_population_summary.csv"
    with summary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "source_id", "population_sha256", "clean_comparison_forms",
                "comparison_views",
            ),
        )
        writer.writeheader()
        writer.writerow({
            "source_id": "eebo_tcp_pre1584_english",
            "population_sha256": snapshot_hash,
            "clean_comparison_forms": 3,
            "comparison_views": json.dumps([["latin_alphabetic_casefold", "1"]]),
        })
    summary_hash, _ = sha256_file(summary)
    index = tmp_path / "population_index.json"
    index.write_text(json.dumps({
        "comparison_views": [["latin_alphabetic_casefold", "1"]],
        "snapshot": {
            "path": str(snapshot), "sha256": snapshot_hash,
            "record_count": 3, "byte_size": size,
        },
    }), encoding="utf-8")
    manifest = tmp_path / "run_manifest.json"
    manifest.write_text(json.dumps({
        "experiment": "multisource_exploratory_v1",
        "outputs": {"source_population_summary.csv": {
            "path": str(summary), "sha256": summary_hash,
        }},
        "source_artifacts": {"eebo_tcp_pre1584_english": []},
    }), encoding="utf-8")

    target = load_frozen_english_target(
        multisource_manifest_path=manifest, population_index_path=index
    )

    assert target.comparison_strings == ("a", "purg", "rareword")
    assert target.snapshot_sha256 == snapshot_hash
    assert target.view_id == "latin_alphabetic_casefold"
    assert target.view_version == "1"


def test_exact_length_bounded_search_agrees_with_brute_force_and_ties() -> None:
    targets = ("ab", "ac", "abc", "kitten", "sitting", "zzzzzzzz")
    queries = ("ab", "ad", "sittin", "z")
    index = build_exact_search_index(targets)
    optimized = exact_nearest_english(queries, index, workers=1, batch_size=2)
    brute = reference_nearest_scores(queries, targets, workers=1)

    assert np.array_equal(optimized.best_similarity, brute)
    assert optimized.best_similarity[0] == 1.0
    assert targets[optimized.best_target_index[1]] == "ab"  # lexical tie over ac
    assert optimized.evaluated_pairs < len(queries) * len(targets)


def test_frozen_thresholds_and_length_statistics() -> None:
    real_scores = np.asarray((1.0, 0.9, 0.85, 0.8, 0.79))
    lengths = np.asarray((6, 5, 5, 4, 7))
    null = np.asarray(((0.8, 0.8, 0.8, 0.8, 0.8), (1.0, 0.9, 0.7, 0.8, 0.7)))
    real = sensitivity_statistics(real_scores, lengths)
    replicates = tuple(sensitivity_statistics(row, lengths) for row in null)
    calibration = {
        row["statistic"]: row
        for row in calibration_rows("fixture", real, replicates)
        if row["statistic"] in PRIMARY_STATISTICS
    }
    length_rows = {row["length"]: row for row in length_sensitivity_rows(
        "fixture", real_scores, lengths, null
    )}

    assert real["exact_match_word_count"] == 1
    assert real["tail_count_ge_0_80"] == 4
    assert real["tail_count_ge_0_85"] == 3
    assert real["tail_count_ge_0_90"] == 2
    assert real["exact_match_count_length_ge_5"] == 1
    assert calibration["exact_match_word_count"]["empirical_probability"] == 2 / 3
    assert length_rows[5]["real_count_ge_0_80"] == 2


def test_english_null_reuses_deterministic_second_order_generator() -> None:
    forms = ("ab", "ac", "ba", "bca", "cab")
    model = fit_second_order_markov(forms)
    first = generate_second_order_markov(forms, model, 4, master_seed=93)
    second = generate_second_order_markov(forms, model, 4, master_seed=93)

    assert first == second
    assert len(first.forms) == len(set(first.forms)) == len(forms)
    assert Counter(map(len, first.forms)) == Counter(map(len, forms))


def test_search_is_isolated_from_gloss_frequency_variants_and_lingpy() -> None:
    targets = ("artabas", "madrid", "purg", "purge")
    queries = ("artabas", "madrid", "prg")
    baseline = exact_nearest_english(queries, build_exact_search_index(targets), workers=1)
    unrelated_display_metadata = {
        "gloss": "changed", "frequency": 10**9, "lingpy": "unused",
        "derived_variant": "purg",
    }
    repeated = exact_nearest_english(queries, build_exact_search_index(targets), workers=1)

    assert unrelated_display_metadata
    assert np.array_equal(baseline.best_similarity, repeated.best_similarity)
    assert baseline.best_similarity[2] < 1.0  # canonical PRG, not derived PURG
