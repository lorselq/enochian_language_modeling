"""Check the actual provider boundary, not agreement with a known translation."""

import json
import sqlite3
from contextlib import closing

import pytest

from translation import blind_test, cli


@pytest.fixture
def paths(tmp_path, monkeypatch):
    paths = {name: tmp_path / name for name in ("dictionary", "solo", "debate", "substitution_map")}
    paths["substitution_map"].write_text(json.dumps({"Z": {"alternates": [
        {"direction": "both", "value": "S"}]}}))
    (tmp_path / "enochian_keys.json").write_text(json.dumps({"K1": {
        "ench_inv": "NAZ NAZPSAD NAZPSSAD NASPSAD PSAD NAZARTH NAZAVABH NAZTOR NAZTAG",
        "ctmp_inv": "sword copied from the parallel sentence",
    }}))
    for source in ("solo", "debate"):
        with closing(sqlite3.connect(paths[source])) as db:
            db.execute("CREATE TABLE raw_defs(source_word, definition)")
            db.executemany("INSERT INTO raw_defs VALUES(?,?)", [
                ("NAZ", "rectangular prism"), ("NAZPSAD", "sword"), ("NAZPSSAD", "blade"),
                ("NASPSAD", "sabre"), ("PSAD", "sharp"), ("NAZARTH", "pillars of gladness"),
                ("NAZAVABH", "hyacinth pillars"), ("NAZTOR", "unknown"),
                ("NAZTAG", "from NAZPSAD"), ("NAZBOGUS", "extraneous"),
            ])
            db.commit()
    monkeypatch.setattr(blind_test, "get_config_paths", lambda: paths)
    monkeypatch.setattr(cli, "get_config_paths", lambda: paths)
    return paths


def test_holdout_and_aliases_are_invisible_even_after_poisoning(paths, monkeypatch):
    sent = []

    def model(prompt, remote, usage, *, system):
        sent.append((system, prompt))
        request = json.loads(prompt)
        roles = [[piece, None, []] for piece in request["parses"]["P1"]]
        return json.dumps(dict(prediction="deliberately wrong", support=["E1"], note="control",
                               parse="P1", roles=roles))

    monkeypatch.setattr(blind_test, "ask", model)
    segments = cli.resolve_required_segment_specs("NAZPSAD", ["NAZ@0"], phrase=False)
    for _ in range(2):
        report = blind_test.run("NAZPSAD", segments, ["solo", "debate"], generate=True)
        assert report["prediction"] == "deliberately wrong"
        assert report["status"] == "conjecture"
        assert {r["word"] for r in report["donors"].values()} == {"NAZARTH", "NAZAVABH"}
        assert report["donors"]["E1"]["sources"] == ["debate", "solo"]
        assert sent[-1] == (report["system"], report["prompt"])
        assert json.loads(report["prompt"])["fixed_spans"] == [[0, 3]]
        for value in ("NAZ", "sword", "blade", "sabre", "sharp", "prism", "poison"):
            assert value not in str(sent[-1])
        with closing(sqlite3.connect(paths["solo"])) as db:
            db.execute("UPDATE raw_defs SET definition='poison' WHERE source_word LIKE '%S%AD'")
            db.commit()
    assert sent[0] == sent[1]


@pytest.mark.parametrize("raw,status", [
    ('{"prediction":null,"support":[]}', "abstained"),
    ('{"prediction":"guess","support":["E999"]}', "invalid response"),
    ('{"prediction":"guess","support":[]}', "invalid response"),
    ("not json", "invalid response"),
])
def test_no_lookup_on_abstention_or_failure(paths, monkeypatch, raw, status):
    monkeypatch.setattr(blind_test, "ask", lambda *args, **kwargs: raw)
    result = blind_test.run("NAZ", [], ["solo"], generate=True)
    assert result["prediction"] is None and result["status"] == status
    assert result["raw_response"] == raw
    assert "prism" not in result["prompt"] and "NAZ" not in result["prompt"]
    assert "sword" in result["prompt"]


def test_cli_bypasses_service_preflight_and_network(paths, monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("preview must bypass ordinary translation and generation")

    monkeypatch.setattr(cli, "_preflight_required_segments_from_config", unexpected)
    monkeypatch.setattr(cli.AgenticTranslationService, "from_config", unexpected)
    monkeypatch.setattr(blind_test, "ask", unexpected)
    args = cli.build_parser().parse_args([
        "agentic-translate", "NAZPSAD", "--analysis-source", "debate", "--blind-test",
        "--require-segment", "NAZ@0", "--format", "json", "--llm", "--max-llm-calls", "0",
    ])
    assert cli.agentic_translate_from_args(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "preview" and report["sources"] == ["debate"]
    assert "sword" not in report["prompt"]
    assert blind_test.run("XYZ", [], ["debate"], generate=True)["status"] == "no examples"
    args.text = "NAZ PSAD"
    args.require_segment = []
    assert cli.agentic_translate_from_args(args) == 0
    passage = json.loads(capsys.readouterr().out)
    assert passage["request"]["evaluation_mode"] == "blind_phrase"
    assert passage["usage"]["calls"] == 0
    args.kind = "word"
    assert cli.agentic_translate_from_args(args) == 2


def test_check_exposes_a_copied_gloss_and_a_longer_possible_prefix():
    donors = {"E1": {"word": "OADRIAX", "gloss": "lower heavens"}}
    checks = blind_test.cross_check("MADRIAX", donors, "lower heavens", ["E1"])
    assert checks["same_gloss_as"] == ["E1"]
    assert checks["matches"]["E1"] == dict(identical=False, longest_match="ADRIAX",
                                          target_start=1, example_start=1, shared_prefix="")
    donors = {"E1": {"word": "NAZARTH", "gloss": "pillars of gladness"},
              "E2": {"word": "NAZAVABH", "gloss": "hyacinth pillars"}}
    checks = blind_test.cross_check("NAZ", donors, "pillars", ["E1", "E2"])
    assert checks["common_prefix_of_cited_forms"] == "NAZA"
    assert checks["same_gloss_as"] == []


def test_spelling_mask_is_invariant_to_letter_names():
    assert blind_test.packet("BAR", [], [{"word": "BARB", "gloss": "oak"}]) == (
        blind_test.packet("XYZ", [], [{"word": "XYZX", "gloss": "oak"}])
    )


def test_filter_excludes_doubled_alias_and_conflicting_sources(paths):
    with closing(sqlite3.connect(paths["solo"])) as db:
        db.execute("INSERT INTO raw_defs VALUES('NAZAVABH', 'other')")
        db.commit()
    rows = blind_test.examples("NAZPSAD", [], ["solo", "debate"])
    assert [row["word"] for row in rows] == ["NAZARTH"]
