from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import pytest

from enochian_lm.lexical_echoes.discovery import canonical_representations
from enochian_lm.lexical_echoes.external_sources import (
    GREEK_VIEW_ID,
    HEBREW_VIEW_ID,
    LATIN_VIEW_ID,
    SourcePopulation,
    greek_orthographic_transliteration,
    hebrew_written_transliteration,
    latin_alphabetic_casefold,
    parse_eebo_archives,
    parse_oshb_zip,
    parse_salesbury_xml,
    parse_stephanus_zip,
    parse_vulgate_usfm_zip,
    records_to_comparison_forms,
    unpoint_hebrew,
)
from enochian_lm.lexical_echoes.models import ExternalComparisonForm
from enochian_lm.lexical_echoes.multisource_discovery import (
    _top_edit_indices,
    retrieve_source_arm,
)
from enochian_lm.lexical_echoes.populations import canonical_population_from_records


def _zip(path: Path, files: dict[str, str]) -> Path:
    with ZipFile(path, "w") as archive:
        for name, value in files.items():
            archive.writestr(name, value)
    return path


def _canonical(gloss: str = "fixed gloss"):
    return canonical_population_from_records([
        {"canonical": "purge", "senses": [{"definition": gloss}], "alternates": []}
    ])


def _form(source: str, value: str, *, frequency: int = 1) -> ExternalComparisonForm:
    return ExternalComparisonForm(
        comparison_form_id=f"{source}:{value}",
        source_id=source,
        form_kind="attested_surface",
        language="English",
        script="Latin",
        view_id=LATIN_VIEW_ID,
        view_version="1",
        transformation_method="fixture",
        comparison_form=value,
        raw_forms=(value,),
        native_forms=(value,),
        source_record_ids=(f"record:{value}",),
        locators=(f"locator:{value}",),
        contexts=(f"context {value}",),
        token_frequency=frequency,
        document_frequency=1,
    )


def _population(source: str, *forms: ExternalComparisonForm) -> SourcePopulation:
    return SourcePopulation(source, tuple(forms), len(forms), len(forms), 0, ((LATIN_VIEW_ID, "1"),))


def test_salesbury_preserves_headword_explanation_and_excludes_empty_form(tmp_path: Path) -> None:
    path = tmp_path / "salesbury.xml"
    path.write_text(
        "<root><wordgroup1><pb n='A1'/><wordentry><form lang='we'>Arglwydd</form>"
        "<xpln lang='en'>A lorde</xpln></wordentry><wordentry><form/>"
        "<xpln>Missing headword</xpln></wordentry></wordgroup1></root>",
        encoding="utf-8",
    )

    records = parse_salesbury_xml(path)

    assert len(records) == 1
    assert records[0].raw_form == "Arglwydd"
    assert records[0].contexts == ("A lorde",)
    assert dict(records[0].metadata)["raw_entry_xml"].startswith("<wordentry>")


def test_surface_deduplication_preserves_frequency_and_provenance(tmp_path: Path) -> None:
    path = _zip(
        tmp_path / "latin.zip",
        {"01-GENlatVUC.usfm": "\\id GEN\n\\c 1\n\\v 1 Purge purge PVRGE.\n"},
    )
    records = parse_vulgate_usfm_zip(path)
    forms = records_to_comparison_forms(
        records, view_id=LATIN_VIEW_ID, view_version="1", transformation_method="fixture"
    )
    by_form = {item.comparison_form: item for item in forms}

    assert by_form["purge"].token_frequency == 2
    assert set(by_form["purge"].raw_forms) == {"Purge", "purge"}
    assert by_form["pvrge"].contexts
    assert by_form["purge"].locators == ("GEN.1.1",)


def test_stephanus_native_forms_and_orthographic_transliteration(tmp_path: Path) -> None:
    files = {f"repo/textonly/unicode/B{i:02d}.txt": "" for i in range(27)}
    files["repo/textonly/unicode/B00.txt"] = "1:1 Ἰησοῦς Ῥώμη\n"
    records = parse_stephanus_zip(_zip(tmp_path / "greek.zip", files))
    forms = records_to_comparison_forms(
        records, view_id=GREEK_VIEW_ID, view_version="1", transformation_method="fixture"
    )

    assert {item.raw_form for item in records} == {"Ἰησοῦς", "Ῥώμη"}
    assert {item.comparison_form for item in forms} == {"iēsoys", "rhōmē"}
    assert greek_orthographic_transliteration("ἁ ᾳ") == "haai"


def test_oshb_preserves_pointing_unpointing_morphology_and_locator(tmp_path: Path) -> None:
    xml = """<osis xmlns='http://www.bibletechnologies.net/2003/OSIS/namespace'>
      <osisText><verse osisID='Gen.1.1'><w lemma='b/7225' morph='HR/Ncfsa'
      id='w1'>בְּ/רֵאשִׁית</w></verse></osisText></osis>"""
    records = parse_oshb_zip(_zip(tmp_path / "oshb.zip", {"OSHB/Gen.xml": xml}))
    forms = records_to_comparison_forms(
        records, view_id=HEBREW_VIEW_ID, view_version="1", transformation_method="fixture"
    )

    assert records[0].raw_form == "בְּ/רֵאשִׁית"
    assert unpoint_hebrew(records[0].raw_form) == "ב/ראשית"
    assert hebrew_written_transliteration(records[0].raw_form) == "brʾshyt"
    assert forms[0].native_forms == ("בְּ/רֵאשִׁית",)
    assert dict(records[0].metadata)["morphology"] == "HR/Ncfsa"
    assert records[0].locators == ("Gen.1.1#w1",)


def test_eebo_reader_filters_date_and_language_and_counts_frequency(tmp_path: Path) -> None:
    index = tmp_path / "TCP.csv"
    with index.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["TCP", "Status", "Date", "Title", "Author", "STC"]
        )
        writer.writeheader()
        writer.writerow({"TCP": "A00001", "Status": "Free", "Date": "1583", "Title": "One"})
        writer.writerow({"TCP": "A00002", "Status": "Free", "Date": "1584", "Title": "Late"})
        writer.writerow({"TCP": "A00003", "Status": "Free", "Date": "1580", "Title": "Welsh"})
    english = (
        "<ETS><HEADER><LANGUSAGE ID='eng'/></HEADER><TEXT LANG='eng'>"
        "Purge purge Pur<GAP/>ge <UNCLEAR>maybe</UNCLEAR>.</TEXT></ETS>"
    )
    welsh = "<ETS><HEADER><LANGUSAGE ID='wel'/></HEADER><TEXT LANG='wel'>purge</TEXT></ETS>"
    archive = _zip(tmp_path / "eebo.zip", {
        "A00001.headed.xml": english,
        "A00002.headed.xml": english,
        "A00003.headed.xml": welsh,
    })

    records, audit = parse_eebo_archives(index, (archive,))

    assert len(records) == 2  # diplomatic case variants remain separate raw records
    assert sum(record.token_frequency for record in records) == 2
    assert audit["metadata_eligible_documents"] == 2
    assert audit["english_documents"] == 1
    assert audit["non_english_documents"] == 1
    assert audit["damaged_token_exclusions"] == 3
    assert all(record.contexts for record in records)


def test_basic_latin_view_does_not_modernize_historical_spelling() -> None:
    assert latin_alphabetic_casefold("Vſe, Iudge!") == "vseiudge"
    assert latin_alphabetic_casefold("Vſe") != latin_alphabetic_casefold("Use")


def test_source_specific_ranking_is_deterministic_and_metadata_is_isolated() -> None:
    canonical = _canonical("semantic A")
    representations = canonical_representations(canonical)
    first = retrieve_source_arm(
        canonical,
        representations,
        _population("one", _form("one", "purge", frequency=1), _form("one", "purg", frequency=99)),
        "historically_plausible",
        top_n=1,
    )
    changed = _canonical("unrelated semantic B")
    second = retrieve_source_arm(
        changed,
        canonical_representations(changed),
        _population("one", _form("one", "purge", frequency=999), _form("one", "purg", frequency=1)),
        "historically_plausible",
        top_n=1,
    )
    other = retrieve_source_arm(
        canonical,
        representations,
        _population("two", _form("two", "xurge"), _form("two", "zzzzz")),
        "textual_tradition_proxy",
        top_n=1,
    )

    assert first.canonical_candidates[0].external_comparison_form == "purge"
    assert second.canonical_candidates[0].external_comparison_form == "purge"
    assert first.canonical_candidates[0].edit_rank == second.canonical_candidates[0].edit_rank == 1
    assert other.canonical_candidates[0].source_id == "two"
    assert other.canonical_candidates[0].edit_rank == 1
    assert first.canonical_candidates[0].source_id == "one"


def test_comparison_form_requires_raw_and_locator_provenance() -> None:
    with pytest.raises(ValueError, match="provenance"):
        replace(_form("source", "word"), raw_forms=(), locators=())


def test_exact_edit_batches_match_brute_force_and_worker_count() -> None:
    queries = ("purge", "abba")
    choices = ("purg", "purge", "ab", "abba", "xabba")
    one = _top_edit_indices(queries, choices, 3, workers=1)
    many = _top_edit_indices(queries, choices, 3, workers=2)

    assert one == many
    assert [index for index, _ in one[0]] == [1, 0, 2]
    assert [index for index, _ in one[1]][0] == 3
