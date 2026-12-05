from __future__ import annotations

import gzip
from collections import Counter
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from enochian_lm.lexical_echoes.eebo_quality import (
    ABBREVIATION,
    CLEAN_TARGET_ID,
    LINE_BREAK,
    MULTIDOC_TARGET_ID,
    ORDINARY,
    OTHER,
    UNCERTAIN,
    classify_eebo_text,
    eligible_quality_targets,
    paired_target_change_rows,
    target_document_coverage,
)
from enochian_lm.lexical_echoes.english_null import (
    build_exact_search_index,
    exact_nearest_english,
)


def test_occurrence_quality_uses_actual_tcp_markup_and_characters() -> None:
    text = ET.fromstring(
        "<TEXT>plain purg∣eth Londo&#x304; <ABBR>abbr</ABBR> "
        "<SUP>sup</SUP> <UNCLEAR>dim</UNCLEAR> gap<GAP/>lost "
        "<ADD>added</ADD></TEXT>"
    )

    occurrences = classify_eebo_text(text, tcp_id="A00001", year="1575")
    by_token = {item.raw_token: item for item in occurrences}

    assert by_token["plain"].quality_class == ORDINARY
    assert by_token["purg"].quality_class == LINE_BREAK
    assert by_token["purg"].raw_source_span == "purg∣eth"
    assert by_token["eth"].quality_class == LINE_BREAK
    assert by_token["Londo"].quality_class == ABBREVIATION
    assert by_token["Londo"].raw_source_span == "Londo\u0304"
    assert by_token["abbr"].quality_class == ABBREVIATION
    assert by_token["sup"].quality_class == ABBREVIATION
    assert by_token["dim"].quality_class == UNCERTAIN
    assert not by_token["dim"].frozen_included
    assert by_token["lost"].quality_class == UNCERTAIN
    assert not by_token["lost"].frozen_included
    assert by_token["added"].quality_class == OTHER


def test_type_eligibility_keeps_mixed_provenance_and_uses_clean_documents() -> None:
    forms = ("mixed", "flagged", "once", "twice")
    clean_tokens = (1, 0, 100, 2)
    clean_documents = (1, 0, 1, 2)

    clean, multidoc = eligible_quality_targets(forms, clean_tokens, clean_documents)

    assert clean == ("mixed", "once", "twice")
    assert multidoc == ("twice",)
    assert CLEAN_TARGET_ID == "eebo_clean_attested_v1"
    assert MULTIDOC_TARGET_ID == "eebo_clean_multidoc_v1"


def test_classifier_is_deterministic_and_candidate_isolated() -> None:
    text = ET.fromstring("<TEXT>Artabas Londo&#x304; purge</TEXT>")
    first = classify_eebo_text(text, tcp_id="A00002", year="1571")
    unrelated = {"Enochian": "ARTABAS", "score": 1.0, "meaning": "that govern"}
    second = classify_eebo_text(text, tcp_id="A00002", year="1571")

    assert unrelated
    assert first == second
    assert Counter(item.quality_class for item in first) == Counter({ORDINARY: 2, ABBREVIATION: 1})


def test_quality_targets_use_the_same_exact_search() -> None:
    full = exact_nearest_english(("abcd",), build_exact_search_index(("abcd", "abce")))
    clean = exact_nearest_english(("abcd",), build_exact_search_index(("abce",)))

    assert full.best_similarity.tolist() == [1.0]
    assert clean.best_similarity.tolist() == [0.75]


def test_paired_target_changes_and_empirical_probabilities() -> None:
    full_real = np.asarray((1.0, 0.9))
    clean_real = np.asarray((0.5, 0.8))
    full_null = np.asarray(((0.9, 0.8), (0.8, 0.8)))
    clean_null = np.asarray(((0.8, 0.8), (0.7, 0.7)))

    rows, summary = paired_target_change_rows(
        full_real, clean_real, full_null, clean_null, change_id="full_to_clean"
    )
    by_stat = {row["statistic"]: row for row in summary}

    assert rows[0]["delta_mean_best_similarity"] == pytest.approx(0.05)
    assert rows[1]["delta_count_ge_0_80"] == 2
    assert by_stat["delta_mean_best_similarity"]["real_value"] == pytest.approx(0.3)
    assert by_stat["delta_mean_best_similarity"]["empirical_probability"] == 1 / 3


def test_document_coverage_uses_only_clean_frozen_occurrences(tmp_path) -> None:
    path = tmp_path / "occurrences.tsv.gz"
    rows = (
        "raw_source_span\traw_token\tcomparison_form\ttcp_id\tyear\tlocator\t"
        "quality_class\treason_codes\tfrozen_included\n",
        "word\tword\tword\tA1\t1570\tA1:token:1\tordinary_surface\t\t1\n",
        "word\tword\tword\tA2\t1571\tA2:token:1\tline_break_fragment\tline_break_character\t1\n",
        "other\tother\tother\tA3\t1572\tA3:token:1\tordinary_surface\t\t1\n",
    )
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.writelines(rows)

    assert target_document_coverage(path, ("word",)) == 1
