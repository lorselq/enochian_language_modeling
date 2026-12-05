from __future__ import annotations

import json
from pathlib import Path

from enochian_lm.lexical_echoes.inspection import (
    build_patten_evidence_index,
    candidate_identifier,
    compact_candidate_rows,
    enrich_candidate,
    format_enochian_gloss,
    inspect_pair,
    truncate_display,
)
from enochian_lm.lexical_echoes.models import DictionarySense, RawSourceEntry
from enochian_lm.lexical_echoes.patten_leme import (
    LEMERawEntry,
    PattenReconciliation,
    ReconciliationRow,
    ReconciliationSummary,
    parse_patten_leme,
    patten_leme_explanation,
)
from enochian_lm.lexical_echoes.patten_tei import (
    parse_patten_tei,
    patten_tcp_entry_text,
)
from enochian_lm.lexical_echoes.populations import external_population_from_raw_entries


FIXTURES = Path(__file__).parent / "fixtures"
TCP_FIXTURE = FIXTURES / "patten_minimal.xml"
LEME_FIXTURE = FIXTURES / "leme_patten_minimal.txt"


def _reconciliation(tcp: tuple[RawSourceEntry, ...], leme: tuple[LEMERawEntry, ...]):
    tcp_entry, leme_entry = tcp[1], leme[1]
    row = ReconciliationRow(
        tcp_source_orders=(tcp_entry.source_order,),
        tcp_locators=(tcp_entry.structural_locator,),
        tcp_raw_heads=(tcp_entry.raw_headword,),
        leme_source_orders=(leme_entry.source_order,),
        leme_locators=(leme_entry.structural_locator,),
        leme_raw_heads=(leme_entry.raw_headword,),
        status="exact_match",
        method="raw_head_equality",
        cause=None,
        notes="fixture",
    )
    return PattenReconciliation(
        reconciliation_version="fixture",
        source_id="leme_patten_1575",
        tcp_artifact_id="eebo_tcp_tei_xml",
        tcp_sha256="0" * 64,
        leme_artifact_id="leme_representation",
        leme_sha256="1" * 64,
        summary=ReconciliationSummary(1, 1, len(tcp), len(leme), 1, 0, 0, 0, 0, 0, 0, 0),
        rows=(row,),
    )


def _fixture_evidence():
    tcp = parse_patten_tei(TCP_FIXTURE).entries
    leme = parse_patten_leme(LEME_FIXTURE).entries
    external = external_population_from_raw_entries(tcp, _reconciliation(tcp, leme))
    evidence = build_patten_evidence_index(external.lexemes, tcp, leme)
    return external, evidence


def _candidate(
    external_id: str,
    external_form: str,
    *,
    derived: bool = False,
) -> dict[str, object]:
    derivations = (
        [
            {
                "rule_source": "sequence_compressions",
                "rule_kind": "sequence",
                "confidence": "high",
                "direction": "both",
                "start_index": 0,
                "canonical": None,
                "alternate": None,
                "from_form": "purg",
                "to_form": "prg",
                "applications": 1,
            }
        ]
        if derived
        else []
    )
    return {
        "experiment_arm": (
            "established_variants_one_step" if derived else "canonical_only"
        ),
        "canonical_id": "enochian_dictionary:prg" if derived else "enochian_dictionary:test",
        "canonical_form": "prg" if derived else "test",
        "dictionary_senses_json": json.dumps(
            [
                {"definition": "first", "confidence": 1.0},
                {"definition": "second", "confidence": 0.8},
            ]
        ),
        "representation_form": "purg" if derived else "test",
        "representation_type": (
            "established_substitution_one_step" if derived else "canonical"
        ),
        "representation_derivations_json": json.dumps(derivations),
        "external_lexeme_id": external_id,
        "external_form": external_form,
        "tcp_locator": "fixture",
        "edit_distance": 1,
        "edit_similarity": 0.75,
        "edit_rank": 2,
        "bigram_similarity": 0.5,
        "bigram_rank": 3,
        "trigram_similarity": 0.25,
        "trigram_rank": 4,
        "consonant_similarity": 1.0,
        "consonant_rank": 1,
        "exact_match": False,
        "enochian_length": 4,
        "external_length": len(external_form),
        "length_difference": abs(4 - len(external_form)),
    }


def test_gloss_display_preserves_all_structured_senses_in_order() -> None:
    senses = (
        DictionarySense("sense one", 1.0),
        DictionarySense("sense two", 0.5),
    )
    before = tuple(senses)

    assert format_enochian_gloss((senses[0],)) == "sense one"
    assert format_enochian_gloss(senses) == "sense one; sense two"
    assert format_enochian_gloss(()) == "(no canonical dictionary sense recorded)"
    assert senses == before


def test_tcp_and_leme_expose_source_text_without_invented_definition() -> None:
    tcp_entry = parse_patten_tei(TCP_FIXTURE).entries[0]
    leme_entry = parse_patten_leme(LEME_FIXTURE).entries[0]

    assert patten_tcp_entry_text(tcp_entry) == (
        "Hebraicum. Arquerius. Maxilla: A cheek bone."
    )
    assert patten_leme_explanation(leme_entry) == (
        "Hebraicum. Arquerius. Maxilla: A cheek bone."
    )


def test_missing_historical_explanation_remains_none() -> None:
    entry = RawSourceEntry(
        source_id="fixture",
        artifact_id="fixture",
        source_order=1,
        structural_locator="fixture:1",
        page_number=None,
        page_facs=None,
        raw_headword="Only.",
        headword_has_text=True,
        raw_head_xml="<head>Only.</head>",
        raw_entry_xml='<div xmlns="http://www.tei-c.org/ns/1.0"><head>Only.</head></div>',
        gaps=(),
        inline_markup=(),
        unexpected_inline_tags=(),
    )
    leme = LEMERawEntry(1, 1, 1, "leme:1", "Only.", "Only.")

    assert patten_tcp_entry_text(entry) is None
    assert patten_leme_explanation(leme) is None


def test_segmented_lexemes_share_the_correct_parent_not_adjacent_text() -> None:
    external, evidence = _fixture_evidence()
    segments = [item for item in external.lexemes if item.raw_source_order == 2]

    assert [item.source_form for item in segments] == ["Aalee", "Aalac"]
    first, second = (evidence[item.external_lexeme_id] for item in segments)
    assert first.segment_index == 1
    assert second.segment_index == 2
    assert first.tcp_source_order == second.tcp_source_order == 2
    assert first.raw_parent_headword == second.raw_parent_headword == "Aalee. Aalac."
    assert first.tcp_entry_text == second.tcp_entry_text == "Heb. Mille: A thousand."
    assert "deliberately separate" not in first.tcp_entry_text
    assert first.leme[0].evidence_role == "secondary_validation_representation"
    assert first.leme[0].explanation == "Heb. Arque. Mille: A thousand."


def test_enrichment_preserves_metrics_ranks_order_and_stable_identity() -> None:
    external, evidence = _fixture_evidence()
    lexeme = next(item for item in external.lexemes if item.source_form == "Aalee")
    row = _candidate(lexeme.external_lexeme_id, lexeme.source_form)
    original = dict(row)

    enriched = enrich_candidate(row, evidence)

    for field in (
        "edit_distance", "edit_similarity", "edit_rank", "bigram_similarity",
        "bigram_rank", "trigram_similarity", "trigram_rank",
        "consonant_similarity", "consonant_rank",
    ):
        assert enriched[field] == original[field]
    assert row == original
    assert enriched["candidate_id"] == candidate_identifier(row)
    assert enriched["enochian_gloss_display"] == "first; second"

    rows = [row, {**row, "canonical_id": "enochian_dictionary:second"}]
    compact = compact_candidate_rows(rows, evidence)
    assert [item["Candidate ID"] for item in compact] == [
        candidate_identifier(item) for item in rows
    ]


def test_inspect_pair_shows_canonical_and_complete_formal_provenance() -> None:
    external, evidence = _fixture_evidence()
    lexeme = next(item for item in external.lexemes if item.source_form == "Aalee")
    row = _candidate(lexeme.external_lexeme_id, lexeme.source_form)

    inspection = inspect_pair([row], evidence, "TEST", "aalee")
    enochian = dict(inspection.enochian.fields)
    patten = dict(inspection.patten.fields)
    formal = dict(inspection.formal_comparison.fields)

    assert enochian["representation type"] == "canonical"
    assert enochian["rule confidence"] is None
    assert patten["raw parent head"] == "Aalee. Aalac."
    assert patten["TCP entry text"] == "Heb. Mille: A thousand."
    assert patten["LEME secondary evidence"][0]["evidence_role"] == (
        "secondary_validation_representation"
    )
    assert formal["raw edit distance"] == 1
    assert formal["edit rank"] == 2
    assert formal["consonant-skeleton similarity"] == 1.0


def test_inspect_pair_shows_derived_rule_provenance() -> None:
    external, evidence = _fixture_evidence()
    lexeme = next(item for item in external.lexemes if item.source_form == "Aalac")
    row = _candidate(lexeme.external_lexeme_id, lexeme.source_form, derived=True)

    inspection = inspect_pair(
        [row], evidence, "PRG", "Aalac", representation_form="PURG"
    )
    enochian = dict(inspection.enochian.fields)

    assert enochian["representation type"] == "established substitution (one step)"
    assert enochian["rule confidence"] == "high"
    assert enochian["derivation path"][0]["from_form"] == "purg"
    assert "direction=both" in enochian["rule display"]


def test_compact_display_truncates_but_detailed_pair_keeps_full_text() -> None:
    external, evidence = _fixture_evidence()
    lexeme = next(item for item in external.lexemes if item.source_form == "Aalee")
    row = _candidate(lexeme.external_lexeme_id, lexeme.source_form)

    compact = compact_candidate_rows(
        [row], evidence, maximum_explanation_length=12
    )[0]
    detailed = inspect_pair([row], evidence, "test", "Aalee")

    assert compact["Patten TCP entry text"].endswith("…")
    assert len(compact["Patten TCP entry text"]) <= 12
    assert dict(detailed.patten.fields)["TCP entry text"] == "Heb. Mille: A thousand."
    assert truncate_display("short", 12) == "short"
