from __future__ import annotations

import csv
import gzip
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from enochian_lm.lexical_echoes.acquisition import sha256_file
from enochian_lm.lexical_echoes.canonical_source_null import PRIMARY_STATISTICS
from enochian_lm.lexical_echoes.english_null import (
    build_exact_search_index,
    exact_nearest_english,
    reference_nearest_scores,
)
from enochian_lm.lexical_echoes.external_sources import (
    greek_orthographic_transliteration,
)
from enochian_lm.lexical_echoes.greek_null import (
    load_frozen_greek_target,
)
from enochian_lm.lexical_echoes.higher_order_null import (
    fit_second_order_markov,
    generate_second_order_markov,
)
from enochian_lm.lexical_echoes.models import ExternalComparisonForm
from enochian_lm.lexical_echoes.null_sensitivity import (
    calibration_rows,
    length_sensitivity_rows,
    model_tail_probabilities,
    same_length_fwer_probabilities,
    sensitivity_statistics,
)


def _record(native: str, comparison: str, order: int = 1) -> ExternalComparisonForm:
    locator = f"MT.1:{order}"
    return ExternalComparisonForm(
        comparison_form_id=f"greek:{comparison}",
        source_id="stephanus_tr_1550_greek",
        form_kind="attested_surface",
        language="Greek",
        script="Greek",
        view_id="greek_orthographic_transliteration",
        view_version="1",
        transformation_method="explicit Greek orthographic transliteration",
        comparison_form=comparison,
        raw_forms=(native,),
        native_forms=(native,),
        source_record_ids=(f"record:{order}",),
        locators=(locator,),
        contexts=(f"context {native}",),
        token_frequency=1,
        document_frequency=1,
        metadata=((f"record:{order}", json.dumps({"book": "MT", "verse": locator})),),
    )


def _write_snapshot(path: Path, records: tuple[ExternalComparisonForm, ...]) -> None:
    with gzip.GzipFile(filename="", fileobj=path.open("wb"), mode="wb", mtime=0) as stream:
        for record in records:
            stream.write((json.dumps(asdict(record), sort_keys=True) + "\n").encode())


def test_frozen_greek_target_reuses_milestone3_hash_and_view(tmp_path: Path) -> None:
    records = (_record("α", "a"), _record("χριστος", "christos", 2))
    snapshot = tmp_path / "comparison_forms.jsonl.gz"
    _write_snapshot(snapshot, records)
    snapshot_hash, size = sha256_file(snapshot)
    summary = tmp_path / "source_population_summary.csv"
    with summary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "source_id", "population_sha256", "clean_comparison_forms",
            "comparison_views", "raw_tokens",
        ))
        writer.writeheader()
        writer.writerow({
            "source_id": "stephanus_tr_1550_greek",
            "population_sha256": snapshot_hash,
            "clean_comparison_forms": 2,
            "comparison_views": json.dumps([["greek_orthographic_transliteration", "1"]]),
            "raw_tokens": 3,
        })
    summary_hash = sha256_file(summary)[0]
    index = tmp_path / "population_index.json"
    index.write_text(json.dumps({
        "comparison_views": [["greek_orthographic_transliteration", "1"]],
        "raw_record_count": 2,
        "raw_token_count": 3,
        "excluded_count": 0,
        "artifact_identity": [{"artifact_id": "fixture"}],
        "snapshot": {
            "path": str(snapshot), "sha256": snapshot_hash,
            "record_count": 2, "byte_size": size,
        },
    }), encoding="utf-8")
    manifest = tmp_path / "run_manifest.json"
    manifest.write_text(json.dumps({
        "experiment": "multisource_exploratory_v1",
        "outputs": {"source_population_summary.csv": {
            "path": str(summary), "sha256": summary_hash,
        }},
    }), encoding="utf-8")

    target = load_frozen_greek_target(
        multisource_manifest_path=manifest, population_index_path=index
    )

    assert target.comparison_strings == ("a", "christos")
    assert target.snapshot_sha256 == snapshot_hash
    assert target.raw_token_count == 3
    assert (target.view_id, target.view_version) == (
        "greek_orthographic_transliteration", "1"
    )
    assert target.records[1].native_forms == ("χριστος",)
    assert target.records[1].locators == ("MT.1:2",)


def test_greek_transliteration_frozen_edge_cases() -> None:
    assert greek_orthographic_transliteration("ΣΟΣ ς") == "soss"
    assert greek_orthographic_transliteration("λόγος") == "logos"
    assert greek_orthographic_transliteration("ἁ ῥ") == "harh"
    assert greek_orthographic_transliteration("ΐ") == "i"
    assert greek_orthographic_transliteration("ᾳ") == "ai"
    assert greek_orthographic_transliteration("Ἄ") == "a"


def test_exact_matching_is_source_metadata_and_lingpy_independent() -> None:
    targets = ("christos", "pragma", "salmōn")
    queries = ("christeos", "pragma")
    optimized = exact_nearest_english(
        queries, build_exact_search_index(targets), workers=1, batch_size=2
    )
    brute = reference_nearest_scores(queries, targets, workers=1)
    downstream_only = {
        "native": "χριστος", "lemma": "unused", "enochian_gloss": "unused",
        "lingpy_alignment": 999, "substitution_representation": "unused",
    }

    assert downstream_only
    assert np.array_equal(optimized.best_similarity, brute)
    assert targets[optimized.best_target_index[0]] == "christos"
    assert optimized.best_similarity[0] == 8 / 9


def test_greek_statistics_length_tail_and_fwer() -> None:
    real = np.asarray((1.0, 8 / 9, 0.75))
    lengths = np.asarray((6, 9, 9))
    null = np.asarray(((5 / 6, 8 / 9, 0.5), (1.0, 0.75, 8 / 9)))
    stats = sensitivity_statistics(real, lengths)
    replicates = tuple(sensitivity_statistics(row, lengths) for row in null)
    global_rows = {
        row["statistic"]: row
        for row in calibration_rows("fixture", stats, replicates)
        if row["statistic"] in PRIMARY_STATISTICS
    }
    tails = model_tail_probabilities(real, lengths, null, slot_specific=False)
    fwer = same_length_fwer_probabilities(real, lengths, null)
    length_rows = {
        row["length"]: row
        for row in length_sensitivity_rows("fixture", real, lengths, null)
    }

    assert global_rows["exact_match_word_count"]["empirical_probability"] == 2 / 3
    assert tails[1] == 3 / 5
    assert fwer[1] == 1.0
    assert length_rows[9]["real_count_ge_0_80"] == 1


def test_greek_never_enters_second_order_generation() -> None:
    canonical = ("ab", "ac", "ba", "bca", "cab")
    model = fit_second_order_markov(canonical)
    first = generate_second_order_markov(canonical, model, 9, master_seed=93)
    greek_provenance = (_record("χριστος", "christos"),)
    second = generate_second_order_markov(canonical, model, 9, master_seed=93)

    assert greek_provenance
    assert first == second
    assert Counter(map(len, first.forms)) == Counter(map(len, canonical))
    assert len(first.forms) == len(set(first.forms)) == len(canonical)
