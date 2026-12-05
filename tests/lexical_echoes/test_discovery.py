from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from enochian_lm.lexical_echoes import config
from enochian_lm.lexical_echoes.discovery import (
    CANONICAL_ARM,
    VARIANT_ARM,
    canonical_representations,
    casefold_view,
    character_ngram_view,
    consonant_skeleton_view,
    established_one_step_representations,
    ngram_jaccard,
    normalized_levenshtein,
    retrieve_candidates,
    run_exploratory_v0,
    score_forms,
)
from enochian_lm.lexical_echoes.models import (
    CanonicalLexeme,
    DictionarySense,
    ExternalLexeme,
    RawGap,
    RawSourceEntry,
)
from enochian_lm.lexical_echoes.patten_leme import (
    PattenReconciliation,
    ReconciliationSummary,
)
from enochian_lm.lexical_echoes.populations import (
    DatasetSnapshot,
    ExternalPopulation,
    ExternalPopulationAudit,
    canonical_population_from_records,
    create_canonical_snapshot,
    external_population_from_raw_entries,
)
from enochian_lm.root_extraction.utils.substitution_rules import (
    CharacterSubstitutionRule,
    EstablishedSubstitutionRules,
    SequenceSubstitutionRule,
    load_established_substitution_rules,
)


def _reconciliation() -> PattenReconciliation:
    return PattenReconciliation(
        reconciliation_version="fixture",
        source_id="leme_patten_1575",
        tcp_artifact_id="eebo_tcp_tei_xml",
        tcp_sha256="0" * 64,
        leme_artifact_id="leme_representation",
        leme_sha256="1" * 64,
        summary=ReconciliationSummary(1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        rows=(),
    )


def _raw(
    order: int,
    head: str | None,
    *,
    gaps: tuple[RawGap, ...] = (),
) -> RawSourceEntry:
    return RawSourceEntry(
        source_id="leme_patten_1575",
        artifact_id="eebo_tcp_tei_xml",
        source_order=order,
        structural_locator=f"tcp:{order}",
        page_number="1",
        page_facs="tcp:1",
        raw_headword=head,
        headword_has_text=bool(head and any(character.isalpha() for character in head)),
        raw_head_xml=f"<head>{head or ''}</head>",
        raw_entry_xml=f"<subentry><head>{head or ''}</head></subentry>",
        gaps=gaps,
        inline_markup=(),
        unexpected_inline_tags=(),
    )


def _canonical(*forms: str):
    return canonical_population_from_records(
        [
            {
                "canonical": form,
                "senses": [{"definition": f"gloss {form}", "confidence": 1.0}],
                "alternates": [],
            }
            for form in forms
        ]
    )


def _external(*forms: str) -> ExternalPopulation:
    lexemes = tuple(
        ExternalLexeme(
            external_lexeme_id=f"external:{index}",
            source_id="fixture",
            artifact_id="fixture_text",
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
    return ExternalPopulation(
        lexemes=lexemes,
        audit=ExternalPopulationAudit(
            raw_source_entries=len(lexemes),
            fully_legible_source_entries=len(lexemes),
            included_source_entries=len(lexemes),
            external_lexeme_count=len(lexemes),
            segmented_source_entries=0,
            excluded_partially_legible=0,
            excluded_gap_only=0,
            excluded_other_unusable=0,
            excluded_structurally_ambiguous=0,
        ),
    )


def test_canonical_snapshot_uses_dictionary_loader_merge_deterministically(
    tmp_path: Path, monkeypatch,
) -> None:
    dictionary = tmp_path / "dictionary.json"
    dictionary.write_text(
        json.dumps(
            [
                {"word": " AAI ", "definition": "one", "canon_word": True},
                {"word": "AAI", "definition": "two", "canon_word": True},
                {"word": "KEY-ONLY", "definition": "skip", "canon_word": False},
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "CACHE_ROOT", tmp_path / "cache")

    first = create_canonical_snapshot(dictionary)
    second = create_canonical_snapshot(dictionary)

    assert [entry.canonical_form for entry in first.entries] == ["aai"]
    assert [sense.definition for sense in first.entries[0].senses] == ["one", "two"]
    assert first.snapshot == second.snapshot
    assert first.snapshot.path.read_bytes() == second.snapshot.path.read_bytes()
    assert hashlib.sha256(first.snapshot.path.read_bytes()).hexdigest() == first.snapshot.sha256


def test_external_lexemes_include_legible_segmented_forms_and_preserve_provenance() -> None:
    gap = RawGap(1, "illegible", "1 letter", None, None, (), "<gap/>")
    population = external_population_from_raw_entries(
        (
            _raw(1, "Abel."),
            _raw(2, "Aalee. Aalac."),
            _raw(3, "Ab⟦gap⟧.", gaps=(gap,)),
            _raw(4, None, gaps=(gap,)),
            _raw(5, "Baal, vocabulum Tyrium."),
            _raw(6, "Aën."),
        ),
        _reconciliation(),
    )

    assert [item.source_form for item in population.lexemes] == ["Abel", "Aalee", "Aalac", "Aën"]
    assert population.lexemes[1].raw_source_locator == "tcp:2"
    assert population.lexemes[1].segment_index == 1
    assert population.lexemes[2].segment_index == 2
    assert population.lexemes[1].segmentation_rule == "patten_period_delimited_forms"
    assert population.audit.segmented_source_entries == 1
    assert population.audit.excluded_partially_legible == 1
    assert population.audit.excluded_gap_only == 1
    assert population.audit.excluded_structurally_ambiguous == 1


def test_views_and_metrics_are_explicit_and_handle_short_forms() -> None:
    assert casefold_view("NAZARTH").value == "nazarth"
    assert character_ngram_view("Abba", 2).value == ("ab", "bb", "ba")
    assert character_ngram_view("A", 3).value == ()
    assert consonant_skeleton_view("BAbAlOn!").value == "bbln!"
    assert normalized_levenshtein("abc", "adc") == (1, pytest.approx(2 / 3))
    assert normalized_levenshtein("", "") == (0, 1.0)
    assert ngram_jaccard((), ()) == 0.0
    assert ngram_jaccard(("ab",), ()) == 0.0
    assert score_forms("A", "I").consonant_similarity == 0.0
    scores = score_forms("NAZARTH", "Nazareth")
    assert scores.edit_distance == 1
    assert scores.edit_similarity == 0.875
    assert scores.consonant_similarity == 1.0
    assert not scores.exact_match
    assert score_forms("A", "a").exact_match


def test_one_step_representations_preserve_direction_confidence_and_all_paths() -> None:
    population = _canonical("prg", "cc", "x")
    rules = EstablishedSubstitutionRules(
        character_rules=(
            CharacterSubstitutionRule("p", "pi", "medium", "both", None),
            CharacterSubstitutionRule("c", "k", "low", "canon_to_alternate", None),
            CharacterSubstitutionRule("x", "z", "high", "alternate_to_canon", None),
            CharacterSubstitutionRule("z", "x", "high", "canon_to_alternate", None),
        ),
        sequence_rules=(
            SequenceSubstitutionRule("pirg", "prg", "high", "both", None),
            SequenceSubstitutionRule("purg", "prg", "low", "canon_to_alternate", None),
        ),
    )

    representations = established_one_step_representations(population, rules)
    by_word = {}
    for item in representations:
        by_word.setdefault(item.canonical_form, []).append(item)
    prg = {item.representation_form: item for item in by_word["prg"]}

    assert {"prg", "pirg", "purg"} <= set(prg)
    assert len(prg["pirg"].derivations) == 2
    assert {item.confidence for item in prg["pirg"].derivations} == {"high", "medium"}
    assert {item.rule_kind for item in prg["pirg"].derivations} == {"character", "sequence"}
    assert {item.representation_form for item in by_word["cc"]} == {"cc", "ck", "kc"}
    assert "kk" not in {item.representation_form for item in by_word["cc"]}
    assert {item.representation_form for item in by_word["x"]} == {"x"}


def test_authoritative_rules_expose_prg_sequence_forms() -> None:
    representations = established_one_step_representations(
        _canonical("prg"), load_established_substitution_rules()
    )
    forms = {item.representation_form: item for item in representations}

    assert {"pirg", "purg"} <= set(forms)
    assert any(path.rule_source == "sequence_compressions" for path in forms["pirg"].derivations)
    assert any(path.rule_source == "sequence_compressions" for path in forms["purg"].derivations)


def test_candidate_top_n_union_is_deterministic_and_gloss_independent() -> None:
    canonical = _canonical("abba")
    external = _external("Abba", "Aba", "Bbba", "Xyz")
    representations = canonical_representations(canonical)

    first = retrieve_candidates(CANONICAL_ARM, canonical, external, representations, top_n=1)
    changed_gloss = replace(
        canonical,
        entries=(replace(canonical.entries[0], senses=(DictionarySense("unrelated", 1.0),)),),
    )
    second = retrieve_candidates(
        CANONICAL_ARM,
        changed_gloss,
        external,
        canonical_representations(changed_gloss),
        top_n=1,
    )

    assert [(item.external.external_lexeme_id, item.edit_rank, item.bigram_rank) for item in first.candidates] == [
        (item.external.external_lexeme_id, item.edit_rank, item.bigram_rank)
        for item in second.candidates
    ]
    assert any(item.scores.exact_match for item in first.candidates)
    assert first.candidates == retrieve_candidates(
        CANONICAL_ARM, canonical, external, representations, top_n=1
    ).candidates


def test_candidate_union_keeps_rows_surfaced_by_different_metrics() -> None:
    canonical = _canonical("abca")
    result = retrieve_candidates(
        CANONICAL_ARM,
        canonical,
        _external("Abda", "Caab", "Xyz"),
        canonical_representations(canonical),
        top_n=1,
    )

    surfaced = {item.external.source_form: item for item in result.candidates}
    assert surfaced["Abda"].edit_rank == 1
    assert surfaced["Caab"].bigram_rank == 1


def test_exports_are_ordered_and_manifest_records_hashes_and_configuration(
    tmp_path: Path,
) -> None:
    canonical = replace(
        _canonical("abba", "nazarth"),
        snapshot=DatasetSnapshot(tmp_path / "canonical.jsonl", "a" * 64, 10, 2),
    )
    external = replace(
        _external("Abba", "Nazareth"),
        snapshot=DatasetSnapshot(tmp_path / "external.jsonl", "b" * 64, 20, 2),
    )
    rules = EstablishedSubstitutionRules(character_rules=(), sequence_rules=())

    first = run_exploratory_v0(
        canonical,
        external,
        rules=rules,
        output_directory=tmp_path / "first",
        timestamp="2000-01-01T00:00:00+00:00",
        git_commit="fixture",
        top_n=1,
    )
    second = run_exploratory_v0(
        canonical,
        external,
        rules=rules,
        output_directory=tmp_path / "second",
        timestamp="2000-01-01T00:00:00+00:00",
        git_commit="fixture",
        top_n=1,
    )

    assert first.canonical_candidates_sha256 == second.canonical_candidates_sha256
    assert first.variant_candidates_sha256 == second.variant_candidates_sha256
    assert first.canonical_candidates_path.read_bytes() == second.canonical_candidates_path.read_bytes()
    manifest = json.loads(first.run_manifest_path.read_text(encoding="utf-8"))
    assert manifest["datasets"]["enochian_canonical"]["sha256"] == "a" * 64
    assert manifest["datasets"]["patten_external_v0"]["sha256"] == "b" * 64
    assert manifest["configuration"]["maximum_substitution_applications"] == 1
    assert manifest["arms"][VARIANT_ARM]["candidate_rows"] > 0
    assert manifest["outputs"]["canonical_candidates"]["sha256"] == first.canonical_candidates_sha256
