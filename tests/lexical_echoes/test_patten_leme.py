from __future__ import annotations

from pathlib import Path

import pytest

from enochian_lm.lexical_echoes.models import RawSourceEntry
from enochian_lm.lexical_echoes.patten_leme import (
    LEMERawEntry,
    PattenLEMEError,
    parse_patten_leme,
    reconcile_patten_entries,
    serialize_reconciliation,
    write_patten_reconciliation,
)
from enochian_lm.lexical_echoes.sources import (
    get_artifact,
    get_primary_artifact,
    get_source,
    load_source_manifest,
)


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "leme_patten_minimal.txt"


def _tcp(order: int, head: str, raw_xml: str | None = None) -> RawSourceEntry:
    return RawSourceEntry(
        source_id="leme_patten_1575",
        artifact_id="eebo_tcp_tei_xml",
        source_order=order,
        structural_locator=f"tcp:{order}",
        page_number=None,
        page_facs=None,
        raw_headword=head,
        headword_has_text=True,
        raw_head_xml=f"<head>{head}</head>",
        raw_entry_xml=raw_xml or f"<subentry><head>{head}</head></subentry>",
        gaps=(),
        inline_markup=(),
        unexpected_inline_tags=(),
    )


def _leme(order: int, head: str) -> LEMERawEntry:
    return LEMERawEntry(
        source_order=order,
        group_order=1,
        group_entry_order=order,
        structural_locator=f"leme:wordgroup[1]/wordentry[{order}]",
        raw_headword=head,
        raw_entry_text=f"{head} Heb. explanation",
    )


def _reconcile(tcp_heads: list[str], leme_heads: list[str]):
    return reconcile_patten_entries(
        tuple(_tcp(index, head) for index, head in enumerate(tcp_heads, 1)),
        tuple(_leme(index, head) for index, head in enumerate(leme_heads, 1)),
        1,
        1,
    )


def test_patten_leme_groups_entries_order_and_raw_text_are_preserved() -> None:
    parsed = parse_patten_leme(FIXTURE_PATH)

    assert parsed.stc_id == "19476"
    assert parsed.version == "1.0 (2019)"
    assert [group.label for group in parsed.groups] == ["Aa.", "Ab."]
    assert [entry.source_order for entry in parsed.entries] == [1, 2, 3, 4]
    assert [entry.raw_headword for entry in parsed.entries] == [
        "A Abaoth.",
        "Aalee. Aalac.",
        "Abacuc. Habacuc.",
        "Aën.",
    ]
    assert parsed.entries[1].raw_entry_text.startswith("Aalee. Aalac. Heb.")
    assert "Aën. Græc." in parsed.entries[3].raw_entry_text
    assert parsed.groups[0].raw_group_text.startswith("Aa.\n\nA Abaoth.")


def test_patten_leme_rejects_malformed_or_wrong_source(tmp_path: Path) -> None:
    path = tmp_path / "wrong.txt"
    path.write_text("not Patten", encoding="utf-8")

    with pytest.raises(PattenLEMEError, match="STC 19476"):
        parse_patten_leme(path)


def test_empty_alpha_boundaries_form_distinct_groups(tmp_path: Path) -> None:
    path = tmp_path / "silent-groups.txt"
    path.write_text(
        FIXTURE_PATH.read_text(encoding="utf-8").replace(
            "\nAb.\n",
            (
                "\nELIZABETH. Hebr. explanation.\n\n"
                "A non-glossary section entirely in Latin is not included in this text.\n\n"
                "Ellasar. Hebr. explanation.\n\nAb.\n"
            ),
        ),
        encoding="utf-8",
    )

    parsed = parse_patten_leme(path)

    assert [group.label for group in parsed.groups] == ["Aa.", None, None, "Ab."]
    assert [group.boundary_method for group in parsed.groups[1:3]] == [
        "empty_alpha_boundary",
        "empty_alpha_boundary",
    ]
    assert [entry.raw_headword for entry in parsed.entries[2:4]] == [
        "ELIZABETH.",
        "Ellasar.",
    ]


def test_reconciliation_exact_alignment() -> None:
    result = _reconcile(["Abel."], ["Abel."])

    assert result.summary.exact_matches == 1
    assert result.rows[0].status == "exact_match"


def test_reconciliation_segmentation_mismatch() -> None:
    result = _reconcile(["damaged", "Tail."], ["Ceilo.", "Κείραι", "Tail."])

    assert result.summary.segmentation_discrepancies == 1
    assert result.rows[0].status == "segmentation_difference"


def test_reconciliation_embedded_form_is_segmentation_not_leme_only() -> None:
    tcp = (
        _tcp(1, "DAbai.", "<subentry><head>DAbai.</head><p>Dabath.</p></subentry>"),
        _tcp(2, "Tail."),
    )
    leme = (_leme(1, "DAbai."), _leme(2, "Dabath."), _leme(3, "Tail."))

    result = reconcile_patten_entries(tcp, leme, 1, 1)

    assert result.summary.segmentation_discrepancies == 1
    assert any(row.method == "leme_promotes_embedded_tcp_form" for row in result.rows)


def test_reconciliation_tcp_only_and_leme_only() -> None:
    tcp_only = _reconcile(["A.", "TCP only.", "Z."], ["A.", "Z."])
    leme_only = _reconcile(["A.", "Z."], ["A.", "LEME only.", "Z."])

    assert tcp_only.summary.tcp_only_items == 1
    assert any(row.status == "tcp_only" for row in tcp_only.rows)
    assert leme_only.summary.leme_only_items == 1
    assert any(row.status == "leme_only" for row in leme_only.rows)


def test_reconciliation_preserves_ambiguous_unequal_block() -> None:
    result = _reconcile(["Alpha.", "Beta.", "Tail."], ["One.", "Two.", "Three.", "Tail."])

    assert result.summary.ambiguous_items == 1
    assert result.rows[0].status == "ambiguous"


def test_reconciliation_identifies_repeated_leme_page() -> None:
    result = _reconcile(
        ["Gabua.", "Galgal. Galgala. Galgalis."],
        [
            "Gabua.",
            "Galgal. Galgala. Galgalis.",
            "Gabua.",
            "Galgal. Galgala. Galgalis.",
        ],
    )

    duplicate_rows = [row for row in result.rows if row.method == "leme_repeated_page"]
    assert len(duplicate_rows) == 2
    assert result.summary.leme_only_items == 2
    assert result.summary.unresolved_discrepancies == 0


def test_reconciliation_report_is_deterministic(tmp_path: Path) -> None:
    result = _reconcile(["Abel."], ["Abel."])
    source = get_source(load_source_manifest(), "leme_patten_1575")
    tcp = get_primary_artifact(source)
    leme = get_artifact(source, "leme_representation")

    first = write_patten_reconciliation(source, tcp, leme, result, tmp_path / "first.json")
    second = write_patten_reconciliation(source, tcp, leme, result, tmp_path / "second.json")

    assert serialize_reconciliation(result) == (tmp_path / "first.json").read_bytes()
    assert first.sha256 == second.sha256
    assert (tmp_path / "first.json").read_bytes() == (tmp_path / "second.json").read_bytes()
