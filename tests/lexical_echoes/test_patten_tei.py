from __future__ import annotations

import hashlib
import io
from dataclasses import replace
from pathlib import Path

import pytest

from enochian_lm.lexical_echoes import acquisition, cli, config
from enochian_lm.lexical_echoes.patten_tei import (
    PattenTEIError,
    audit_patten_dataset,
    extract_patten_dataset,
    load_raw_entries_jsonl,
    parse_patten_tei,
    raw_entry_from_mapping,
    raw_entry_to_mapping,
    serialize_raw_entries,
)
from enochian_lm.lexical_echoes.sources import (
    get_primary_artifact,
    get_source,
    load_source_manifest,
)


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "patten_minimal.xml"


def _write_changed_fixture(tmp_path: Path, old: str, new: str) -> Path:
    path = tmp_path / "changed.xml"
    path.write_text(
        FIXTURE_PATH.read_text(encoding="utf-8").replace(old, new),
        encoding="utf-8",
    )
    return path


def _source_for_fixture():
    data = FIXTURE_PATH.read_bytes()
    manifest = load_source_manifest()
    source = get_source(manifest, "leme_patten_1575")
    artifact = replace(
        get_primary_artifact(source),
        artifact_url="https://example.invalid/A09165.xml",
        upstream_version="fixture",
        checksum="sha256:" + hashlib.sha256(data).hexdigest(),
    )
    source = replace(
        source,
        artifacts=tuple(
            artifact if item.primary_for_import else item for item in source.artifacts
        ),
    )
    return replace(manifest, sources=(source,)), source, artifact


def test_valid_patten_tei_is_accepted() -> None:
    parsed = parse_patten_tei(FIXTURE_PATH)

    assert parsed.metadata.tcp_id == "A09165"
    assert parsed.metadata.stc_id == "19476"
    assert parsed.metadata.historical_year == "1575"
    assert parsed.lexical_group_count == 1
    assert parsed.lexical_subentry_count == 5


def test_wrong_tcp_id_is_rejected(tmp_path: Path) -> None:
    path = _write_changed_fixture(tmp_path, ">A09165<", ">A00000<")

    with pytest.raises(PattenTEIError, match="wrong TCP ID"):
        parse_patten_tei(path)


def test_malformed_xml_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "malformed.xml"
    path.write_text("<TEI>", encoding="utf-8")

    with pytest.raises(PattenTEIError, match="malformed Patten XML"):
        parse_patten_tei(path)


def test_missing_lexical_structure_is_rejected(tmp_path: Path) -> None:
    path = _write_changed_fixture(
        tmp_path,
        'type="subentry"',
        'type="definition"',
    )

    with pytest.raises(PattenTEIError, match="entry/subentry lexical structure"):
        parse_patten_tei(path)


def test_one_subentry_becomes_one_ordered_raw_entry() -> None:
    entries = parse_patten_tei(FIXTURE_PATH).entries

    assert len(entries) == 5
    assert [entry.source_order for entry in entries] == [1, 2, 3, 4, 5]
    assert entries[0].structural_locator.endswith(
        "div[@type='entry'][1]/div[@type='subentry'][1]"
    )
    assert entries[0].page_number == "1"
    assert entries[0].page_facs == "tcp:14584:5"


def test_grouped_and_duplicate_headwords_are_not_split_or_merged() -> None:
    entries = parse_patten_tei(FIXTURE_PATH).entries

    assert entries[1].raw_headword == "Aalee. Aalac."
    assert entries[2].raw_headword == "Aalee. Aalac."
    assert entries[1].source_order != entries[2].source_order


def test_gap_and_unexpected_markup_are_preserved() -> None:
    entry = parse_patten_tei(FIXTURE_PATH).entries[3]

    assert len(entry.gaps) == 1
    gap = entry.gaps[0]
    assert gap.reason == "illegible"
    assert gap.extent == "1+ letters"
    assert gap.responsibility == "#APEX"
    assert gap.description == "•…"
    assert dict(gap.attributes)["data-extra"] == "kept"
    assert "<gap" in gap.raw_xml
    assert gap.raw_xml.endswith("</gap>")
    assert "don." not in gap.raw_xml
    assert "⟦gap:" in entry.raw_headword
    assert entry.unexpected_inline_tags == ("mystery",)
    assert "<mystery" in entry.raw_head_xml
    assert {markup.tag for markup in entry.inline_markup} == {"g", "mystery"}


def test_no_normalization_and_unicode_survives() -> None:
    entries = parse_patten_tei(FIXTURE_PATH).entries

    assert entries[0].raw_headword == "AAbaoth."
    assert entries[4].raw_headword == "Aën."
    assert "Græc." in entries[4].raw_entry_xml


def test_raw_record_serialization_round_trip() -> None:
    entry = parse_patten_tei(FIXTURE_PATH).entries[3]

    assert raw_entry_from_mapping(raw_entry_to_mapping(entry)) == entry


def test_repeated_extraction_is_byte_identical(tmp_path: Path) -> None:
    _, source, artifact = _source_for_fixture()
    first_path = tmp_path / "first.jsonl"
    second_path = tmp_path / "second.jsonl"

    first = extract_patten_dataset(source, artifact, FIXTURE_PATH, first_path)
    second = extract_patten_dataset(source, artifact, FIXTURE_PATH, second_path)

    assert first.record_count == second.record_count == 5
    assert first.sha256 == second.sha256
    assert first_path.read_bytes() == second_path.read_bytes()
    assert load_raw_entries_jsonl(first_path) == parse_patten_tei(FIXTURE_PATH).entries
    assert first_path.read_bytes() == serialize_raw_entries(parse_patten_tei(FIXTURE_PATH).entries)


def test_raw_dataset_path_tracks_checksum_and_importer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, source, artifact = _source_for_fixture()
    monkeypatch.setattr(config, "CACHE_ROOT", tmp_path / "cache")
    digest = artifact.checksum.split(":", 1)[1]

    assert config.raw_dataset_path(source, artifact) == (
        tmp_path
        / "cache"
        / "datasets"
        / "leme_patten_1575"
        / "eebo_tcp_tei_xml"
        / f"sha256-{digest}"
        / "importer-v1"
        / "raw_entries.jsonl"
    )


def test_audit_reports_structural_diagnostics(tmp_path: Path) -> None:
    _, source, artifact = _source_for_fixture()
    dataset_path = tmp_path / "raw.jsonl"
    extract_patten_dataset(source, artifact, FIXTURE_PATH, dataset_path)

    audit = audit_patten_dataset(
        source,
        artifact,
        source_path=FIXTURE_PATH,
        dataset_path=dataset_path,
    )

    assert audit.lexical_subentry_count == audit.raw_entry_count == 5
    assert audit.gap_headword_count == audit.headword_gap_count == 1
    assert audit.duplicate_raw_headword_strings == 1
    assert audit.unexpected_headword_tags == (("mystery", 1),)
    assert len(audit.first_entries) == len(audit.last_entries) == 5


def test_cli_fetch_verify_extract_and_audit_are_offline_testable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest, source, artifact = _source_for_fixture()
    monkeypatch.setattr(cli, "load_source_manifest", lambda: manifest)
    monkeypatch.setattr(config, "CACHE_ROOT", tmp_path / "cache")
    monkeypatch.setattr(
        acquisition,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(FIXTURE_PATH.read_bytes()),
    )

    assert cli.main(["sources", "fetch", source.source_id]) == 0
    fetch_output = capsys.readouterr().out
    assert "Fetched: leme_patten_1575/eebo_tcp_tei_xml" in fetch_output
    assert artifact.checksum.split(":", 1)[1] in fetch_output

    monkeypatch.setattr(
        acquisition,
        "urlopen",
        lambda *args, **kwargs: pytest.fail("verify/extract/audit must stay offline"),
    )
    assert cli.main(["sources", "verify", source.source_id]) == 0
    assert "Verified:" in capsys.readouterr().out

    assert cli.main(["sources", "extract", source.source_id]) == 0
    extract_output = capsys.readouterr().out
    assert "Records: 5" in extract_output
    assert "raw_entries.jsonl" in extract_output

    assert cli.main(["sources", "audit", source.source_id]) == 0
    audit_output = capsys.readouterr().out
    assert "TEI lexical subentries: 5" in audit_output
    assert "Unexpected inline headword tags: mystery=1" in audit_output
