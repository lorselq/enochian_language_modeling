from __future__ import annotations

import json
import os
import sqlite3
import sys
from io import StringIO
from pathlib import Path

import pytest

from translation import enochianify_cli
from translation.enochianify import Enochianify, render
from translation.enochianify_evidence import load_evidence


@pytest.fixture
def insights(tmp_path: Path) -> Path:
    path = tmp_path / "insights #1.sqlite3"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE dictionary (
                word TEXT, normalized TEXT, definition TEXT, sense_id INTEGER,
                citations TEXT, is_original_canon INTEGER
            );
            CREATE TABLE glosses (
                root TEXT, source_cluster_id INTEGER, evaluation TEXT, definition TEXT,
                semantic_core TEXT, attachment_prefix_likelihood REAL,
                attachment_suffix_likelihood REAL, attachment_exceptions TEXT
            );
            CREATE VIEW root_glosses AS SELECT * FROM glosses;
            CREATE TABLE examples (
                source_cluster_id INTEGER, evidence_word TEXT, role TEXT,
                effect TEXT, sense_alignment REAL
            );
            CREATE VIEW root_evidence_examples AS SELECT * FROM examples;
        """)
        for form, gloss, location, context, canon in [
            ("NAZPSAD", "sword", "1.15", "the sun is as a sword", 1),
            ("NAP", "sword", "", "", 0),
            ("I", "is", "1.13", "the sun is as a sword", 1),
            ("CHIS", "are", "2.24", "stronger are your feet", 1),
            ("GCHIS", "are", "", "", 1),
            ("ZIROP", "was", "10.77", "is, was, and shall be great", 1),
            ("OIAS", "was, is, and shall be", "", "", 0),
            ("PAEB", "oak, an oak", "10.8", "an oak whose branches are 22 nests", 1),
            ("ESIASCH", "brothers", "5.26", "they are the brothers of the first and second", 1),
            ("TAL", "companions", "", "", 1),
            ("TALHO", "cups", "2.16", "prepared as cups for a wedding", 1),
            ("ZUMVI", "seas", "9.48", "from their mouths run seas of blood", 1),
            ("ZIZOP", "vessels", "5.20", "gave them vessels to water the earth", 1),
            ("DE", "of", "3.47", "the corners of your governments", 1),
        ]:
            citations = json.dumps([{"location": location, "context": context}]) if location else None
            db.execute("INSERT INTO dictionary VALUES (?, ?, ?, 1, ?, ?)", (form, form.lower(), gloss, citations, canon))
        db.executemany("INSERT INTO glosses VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [
            ("naz", 1, "accepted", "elongated prismatic shape", '["shape"]', 0.9, 0, None),
            ("ps", 2, "accepted", "piercing radiance", '["brilliance"]', 0, 0, None),
            ("ad", 3, "accepted", "separation through cutting", '["cutting"]', 0, 0.8, None),
            ("ad", 4, "accepted", "the potency to act", '["potency"]', 0, 0.8, None),
            ("co", 5, "accepted", "the acoustic phenomenon of thunders", '["thunders"]', 0.9, 0, None),
            ("go", 6, "accepted", "voice; vocalizing", '["speech", "voice"]', 0, 0.9, None),
            ("te", 7, "accepted", "transfer", '["transmission"]', 0.9, 0, None),
            ("za", 8, "rejected", "speech", '["speech"]', 0.9, 0, None),
            ("u", 9, "accepted", "speech from afar", '["speech"]', 0.9, 0, '["never a prefix"]'),
            ("a", 10, "accepted", "relational presence or accompaniment", '["presence"]', 0.9, 0, None),
            ("ee", 11, "accepted", "Top residuals: voice", '["voice"]', 1, 1, None),
        ])
        db.executemany("INSERT INTO examples VALUES (?, ?, ?, ?, ?)", [
            (1, "NAZPSAD", "prefix", "contributes the straight prismatic shape", 1),
            (2, "NAZPSAD", "infix", "contributes sharp brilliance", 1),
            (3, "NAZPSAD", "suffix", "defines the cutting function", 0.95),
            (4, "NAZPSAD", "suffix", "adds the potency to cut", 0.8),
        ])
    return path


def _sense(meaning, *terms, features=None, images=None, kennings=None):
    return {
        "meaning": meaning, "dictionary_terms": list(terms),
        "features": features or [{"meaning": meaning, "terms": list(terms)}],
        "images": images or [],
        "kennings": kennings or [],
    }


def _kenning(head, relation, complement, explanation):
    return {"head": head, "relation": relation, "complement": complement, "explanation": explanation}


def _reviews(payload, *, order=None, partial=()):
    candidates = payload["candidates"]
    if order:
        candidates = sorted(candidates, key=lambda candidate: order.index(candidate["form"]))
    return {
        "reviews": [
            {
                "candidate_id": item["id"],
                "fit": "approximate" if item["form"] in partial else "full",
                "notes": [
                    {"source_id": part[0]["id"], "explanation": f"Uses the sense '{part[0]['gloss']}'."}
                    for part in item["parts_in_order"]
                ],
                "explanation": "This image links the familiar form to the requested meaning.",
                "gap": "The device itself remains implicit." if item["form"] in partial else "",
            }
            for item in candidates
        ],
    }


@pytest.mark.parametrize(("target", "form", "key"), [
    ("sword", "NAZPSAD", "1.15"), ("is", "I", "1.13"),
    ("are", "CHIS", "2.24"), ("was", "ZIROP", "10.77"),
])
def test_canonical_word_wins_with_its_citations(insights, target, form, key):
    def model(stage, payload, schema):
        if stage == "interpret":
            return json.dumps({"senses": [_sense(target, target)]})
        assert stage == "review"
        assert [item["form"] for item in payload["candidates"]] == [form]
        return json.dumps(_reviews(payload))

    evidence = load_evidence(insights)
    result = Enochianify(evidence, model).translate(target)
    output = render(result, evidence)
    assert f"Recommendation — {form}" in output
    assert f"Key {key}" in output
    if form == "NAZPSAD":
        assert all(f"  {root} — " in output for root in ("NAZ", "PS", "AD"))
        assert "adds the potency to cut" in output
        assert "root_glosses cluster 4" in output


def test_contextual_was_keeps_the_extension_explicit(insights):
    def model(stage, payload, schema):
        if stage == "interpret":
            assert payload["sense_hint"] == "singular past tense of to be"
            return json.dumps({"senses": [_sense("past state of being", "was", features=[
                {"meaning": "copula", "terms": ["is", "was", "and shall be"]},
            ])]})
        if stage == "compose":
            assert payload["canonical_form"] == "ZIROP"
            assert payload["proposal_count"] == 2
            return json.dumps({"candidates": [
                {"kind": "extension", "words": [["D:zirop:1"]], "literal": "was"},
                {"kind": "extension", "words": [["D:i:1"]], "literal": "was"},
                {"kind": "extension", "words": [["D:oias:1"]], "literal": "was"},
                {"kind": "extension", "words": [["D:as:1"]], "literal": "was"},
            ]})
        assert [item["form"] for item in payload["candidates"]] == ["ZIROP", "I"]
        return json.dumps(_reviews(payload, order=["I", "ZIROP"], partial={"I"}))

    evidence = load_evidence(insights)
    results = Enochianify(evidence, model).translate("was", sense_hint="singular past tense of to be", alt_proposals=2)
    output = render(results, evidence)
    assert "Recommendation — ZIROP" in output
    assert "Alternative 1 — I (Proposed extension, approximate)" in output
    assert "Literal reading — is" in output
    assert "Alternative 2" not in output


def test_metaphor_can_win_after_review_and_invalid_parts_are_excluded(insights):
    stages = []

    def model(stage, payload, schema):
        stages.append(stage)
        if stage == "interpret":
            return json.dumps({"senses": [_sense(
                "device carrying a voice over a distance", "telephone",
                features=[{"meaning": "voice transmission", "terms": ["voice", "transfer", "speech"]}],
                images=[{
                    "meaning": "electric speech",
                    "comparison": "Mandarin diànhuà evokes speech carried by electricity.",
                    "components": [
                        {"meaning": "electricity", "nearby_terms": ["lightning", "thunder"]},
                        {"meaning": "speech", "terms": ["voice"]},
                    ],
                }],
            )]})
        if stage == "compose":
            assert {item["id"] for item in payload["evidence"]}.isdisjoint({"C:8", "C:11"})
            image = payload["compound_candidates"][0]
            assert image["parts"] == [["C:5"], ["C:6"]]
            assert image["approximation"] == "Indirect support for: electricity"
            return json.dumps({"candidates": [
                {"kind": "compound", "words": [["C:7", "C:6"]], "literal": "transfer voice"},
                {"kind": "compound", "words": [["C:6", "C:5"]], "literal": "voice thunder"},
                {"kind": "compound", "words": [["C:9", "C:6"]], "literal": "afar speech"},
                {"kind": "compound", "words": [["C:999", "C:6"]], "literal": "unfound voice"},
            ]})
        assert {item["form"] for item in payload["candidates"]} == {"COGO", "TEGO"}
        return json.dumps(_reviews(payload, order=["COGO", "TEGO"], partial={"COGO", "TEGO"}))

    evidence = load_evidence(insights)
    results = Enochianify(evidence, model).translate("telephone", alt_proposals=1)
    output = render(results, evidence)
    assert stages == ["interpret", "compose", "review"]
    assert "Recommendation — COGO (Proposed metaphor, approximate)" in output
    assert "Literal reading — thunders + speech" in output
    assert "Mandarin diànhuà evokes speech carried by electricity." in output
    assert "Meaning gap — The device itself remains implicit" in output
    assert "Alternative 1 — TEGO" in output


@pytest.mark.parametrize("target", ["tree", "a tree", "the tree", "trees", "two trees"])
def test_oak_kennings_use_attested_words_and_explicit_order(insights, target):
    def model(stage, payload, schema):
        if stage == "interpret":
            features = [{"meaning": "woody plant", "terms": ["oak"]}]
            if target == "two trees":
                features.append({"meaning": "exactly two", "terms": ["two", "pair"]})
            return json.dumps({"senses": [_sense(
                "woody perennial plant", features=features,
                kennings=[_kenning("brothers", "of", "oak", "Kinship with a representative tree.")],
            )]})
        if stage == "compose":
            assert [candidate["words"] for candidate in payload["linked_kenning_candidates"]] == [
                [["D:esiasch:1"], ["D:de:1"], ["D:paeb:1"]],
            ]
            return json.dumps({"candidates": [
                {"kind": "kenning", "words": [["D:paeb:1"], ["D:esiasch:1"]], "literal": "oak brothers",
                 "image": "This order has no supporting pattern."},
            ]})
        assert [item["form"] for item in payload["candidates"]] == ["ESIASCH DE PAEB"]
        result = _reviews(payload)
        if target == "two trees":
            assert payload["sense"]["features"][-1]["meaning"] == "exactly two"
            for review in result["reviews"]:
                review.update(fit="approximate", gap="The exact number remains unspecified.")
        return json.dumps(result)

    evidence = load_evidence(insights)
    output = render(Enochianify(evidence, model).translate(target, alt_proposals=1), evidence)
    assert "Recommendation — ESIASCH DE PAEB" in output
    assert "MIINOAG DE GNETAAB (Key 3.47)" in output
    assert "Literal reading — brothers of oak" in output
    assert "PAEB — “oak, an oak”" in output
    assert ("Meaning gap — The exact number" in output) == (target == "two trees")


@pytest.mark.parametrize("connector_available", [True, False])
def test_linked_kennings_combine_senses_from_selected_database(insights, connector_available):
    with sqlite3.connect(insights) as db:
        if not connector_available:
            db.execute("DELETE FROM dictionary WHERE normalized = 'de'")
        db.executemany("INSERT INTO dictionary VALUES (?, ?, ?, 1, NULL, 1)", [
            (word, word.lower(), gloss)
            for word, gloss in [("ZET", "weaver"), ("MOL", "weaver"), ("SER", "ice")]
        ])
        db.execute("INSERT INTO glosses VALUES ('nat', 100, 'accepted', 'weaver', '[\"weaver\"]', 1, 0, NULL)")

    stages = []

    def model(stage, payload, schema):
        stages.append(stage)
        if stage == "interpret":
            assert ("of" in payload["attested_relations"]) == connector_available
            return json.dumps({"senses": [_sense(
                "hard frost", kennings=[_kenning("weaver", "of", "ice", "Frost leaves patterns in ice.")],
            )]})
        if stage == "compose":
            assert len(payload["linked_kenning_candidates"]) == (2 if connector_available else 0)
            return "{}"
        assert {item["form"] for item in payload["candidates"]} == {"MOL DE SER", "ZET DE SER"}
        reviews = _reviews(payload)
        reviews["reviews"][0].update(fit="reject", notes=[])
        return json.dumps(reviews)

    results = Enochianify(load_evidence(insights), model).translate("frost", alt_proposals=1)
    forms = [item.form for item, _ in results[0].results]
    assert forms == (["ZET DE SER"] if connector_available else [])
    assert stages == (["interpret", "compose", "review"] if connector_available else ["interpret", "compose"])


@pytest.mark.parametrize("sense_hint", ["", "data structure"])
def test_tree_input_does_not_get_a_preselected_kenning(insights, sense_hint):
    def model(stage, payload, schema):
        if stage == "interpret":
            assert payload["sense_hint"] == sense_hint
            meaning = "hierarchical data structure" if sense_hint else "woody perennial plant"
            return json.dumps({"senses": [_sense(meaning, "tree")]})
        assert stage == "compose"
        assert not payload["linked_kenning_candidates"]
        return '{"candidates": []}'

    result = Enochianify(load_evidence(insights), model).translate("tree", sense_hint=sense_hint)
    assert not result[0].results


@pytest.mark.parametrize(("flags", "expected_mode"), [
    ([], "local"),
    (["--local"], "local"),
    (["--remote"], "remote"),
    (["--llm-mode", "local"], "local"),
    (["--llm-mode", "remote"], "remote"),
])
def test_cli_selects_model_backend(insights, monkeypatch, flags, expected_mode):
    selected = []

    def model_for_mode(mode, progress):
        selected.append(mode)

        def model(stage, payload, schema):
            if stage == "interpret":
                return json.dumps({"senses": [_sense("sword", "sword")]})
            assert stage == "review"
            return json.dumps(_reviews(payload))

        return model

    monkeypatch.setattr(enochianify_cli, "_model_for_mode", model_for_mode)
    assert enochianify_cli.main(["sword", "--db", str(insights), *flags]) == 0
    assert selected == [expected_mode]


@pytest.mark.parametrize("flags", [
    ["--local", "--remote"],
    ["--local", "--llm-mode", "remote"],
    ["--remote", "--llm-mode", "local"],
])
def test_cli_rejects_conflicting_backend_selectors(monkeypatch, capsys, flags):
    monkeypatch.setattr(enochianify_cli, "_model_for_mode", lambda *_: pytest.fail("model backend contacted"))
    with pytest.raises(SystemExit) as error:
        enochianify_cli.main(["sword", *flags])
    assert error.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--altsenses", "--altproposals"])
def test_cli_rejects_negative_alternative_counts(capsys, flag):
    with pytest.raises(SystemExit) as error:
        enochianify_cli.main(["sword", flag, "-1"])
    assert error.value.code == 2
    assert "must be zero or a positive integer" in capsys.readouterr().err


@pytest.mark.parametrize(("flags", "sense_count", "proposal_count"), [
    ([], 1, 1),
    (["--altsenses", "2"], 3, 1),
    (["--altproposals", "1"], 1, 2),
    (["--altsenses", "3", "--altproposals", "2"], 4, 3),
    (["--sense", "spoken language", "--altsenses", "2", "--altproposals", "2"], 1, 3),
])
def test_cli_controls_senses_and_proposals_independently(
    insights, monkeypatch, capsys, flags, sense_count, proposal_count,
):
    meanings = ["spoken language", "formal address", "manner of speaking", "ability to speak"]
    composed = []

    def model(stage, payload, schema):
        if stage == "interpret":
            assert payload["max_senses"] == sense_count
            assert payload["alt_proposals"] == proposal_count - 1
            # Always return all senses to test enforcement of the requested limit.
            return json.dumps({"senses": [
                _sense(meaning, features=[{"meaning": meaning, "terms": ["thunder", "transfer", "presence", "voice"]}])
                for meaning in meanings
            ]})
        if stage == "compose":
            assert payload["proposal_count"] == proposal_count
            composed.append(payload["sense"]["meaning"])
            return json.dumps({"candidates": [
                {"kind": "compound", "words": [[root, "C:6"]], "literal": literal}
                for root, literal in [("C:5", "thunder voice"), ("C:7", "transfer voice"), ("C:10", "presence of voice")]
            ]})
        return json.dumps(_reviews(payload))

    monkeypatch.setattr(enochianify_cli, "_model_for_mode", lambda *_: model)
    assert enochianify_cli.main(["speech", "--db", str(insights), *flags]) == 0
    stdout = capsys.readouterr().out
    assert composed == meanings[:sense_count]
    assert stdout.count("English sense —") == sense_count
    assert stdout.count("Recommendation — COGO") == sense_count
    assert stdout.count("Alternative 1 — TEGO") == (sense_count if proposal_count >= 2 else 0)
    assert stdout.count("Alternative 2 — AGO") == (sense_count if proposal_count == 3 else 0)


@pytest.fixture
def sword_model(monkeypatch):
    def model(stage, payload, schema):
        if stage == "interpret":
            return json.dumps({"senses": [_sense("sword", "sword")]})
        assert stage == "review"
        return json.dumps(_reviews(payload))

    monkeypatch.setattr(enochianify_cli, "_model_for_mode", lambda *_: model)


@pytest.mark.parametrize("replace_existing", [False, True], ids=["create", "replace"])
def test_cli_saves_the_report_it_prints(insights, tmp_path, monkeypatch, capsys, sword_model, replace_existing):
    output = tmp_path / "reports" / "sword report.txt"
    if replace_existing:
        output.parent.mkdir()
        output.write_text("Previous report\n", encoding="utf-8")
        destination = output
    else:
        monkeypatch.chdir(tmp_path)
        destination = output.relative_to(tmp_path)

    assert enochianify_cli.main(["sword", "--db", str(insights), "--output", str(destination)]) == 0

    stdout, stderr = capsys.readouterr()
    assert "Recommendation — NAZPSAD" in stdout
    assert "Reading accepted glosses and dictionary entries" in stderr
    assert stdout.endswith("\n")
    assert output.read_bytes() == stdout.encode("utf-8")


def test_cli_preserves_prior_report_when_replacement_fails(insights, tmp_path, monkeypatch, capsys, sword_model):
    output = tmp_path / "sword.txt"
    output.write_text("Previous report\n", encoding="utf-8")

    def fail_replace(staged, destination):
        assert destination == output
        assert "Recommendation — NAZPSAD" in staged.read_text(encoding="utf-8")
        raise OSError("replacement failed")

    monkeypatch.setattr(Path, "replace", fail_replace)
    assert enochianify_cli.main(["sword", "--db", str(insights), "--output", str(output)]) == 2

    stdout, stderr = capsys.readouterr()
    assert "Recommendation — NAZPSAD" in stdout
    assert f"Could not save report to {output}" in stderr
    assert "replacement failed" in stderr
    assert output.read_text(encoding="utf-8") == "Previous report\n"
    assert set(tmp_path.iterdir()) == {insights, output}


@pytest.mark.parametrize("alias", [False, True], ids=["database", "hard-link"])
def test_cli_protects_the_database_from_output(insights, tmp_path, capsys, sword_model, alias):
    output = insights
    if alias:
        output = tmp_path / "database alias"
        output.hardlink_to(insights)
    before = insights.read_bytes()

    assert enochianify_cli.main(["sword", "--db", str(insights), "--output", str(output)]) == 2

    stdout, stderr = capsys.readouterr()
    assert "Recommendation — NAZPSAD" in stdout
    assert "the output path is the selected insights database" in stderr
    assert output.read_bytes() == insights.read_bytes() == before


@pytest.mark.parametrize("is_tty", [False, True], ids=["redirected", "terminal"])
def test_cli_reports_progress_without_mixing_it_with_results(insights, monkeypatch, capsys, is_tty):
    from enochian_lm.root_extraction.tools import query_model_tool

    class StubModelTool:
        def __init__(self, *, name, **kwargs):
            self.stage = name.split()[-1]

        def _run(self, prompt, *, print_chunks, progress_callback):
            payload = json.loads(prompt.split("\n\nInput data\n", 1)[1])

            def report(state, elapsed, **details):
                progress_callback({
                    "state": state, "elapsed_seconds": elapsed,
                    "source": "local", "attempt": 1, "max_attempts": 1, **details,
                })

            report("connecting", 0)
            report("queued request with provider", 0)
            report("waiting for first token", 0)
            report("waiting for first token", 5, heartbeat=True)
            report("streaming reasoning", 6)
            report("waiting for first token", 7, heartbeat=True)
            report("streaming reasoning", 10, heartbeat=True)
            report("streaming reasoning", 15, heartbeat=True)
            report("stream interrupted", 16, warning="timed out")
            report("starting streamed recovery", 16, recovery_attempt=1)
            report("waiting for recovery stream", 17, recovery_attempt=1)
            report("streaming response", 18, recovery_attempt=1)
            report("streaming response", 19, recovery_attempt=1)
            report("response complete", 20, recovery_attempt=1)
            if self.stage == "interpret":
                result = {"senses": [_sense("sword", "sword")]}
            elif self.stage == "compose":
                result = {}
            else:
                result = _reviews(payload)
            return {"response_text": json.dumps(result)}

    monkeypatch.setattr(query_model_tool, "QueryModelTool", StubModelTool)
    monkeypatch.setattr(enochianify_cli, "find_dotenv", lambda *args, **kwargs: "")
    monkeypatch.setenv("LOCAL_OPENAI_API_BASE", "http://localhost/v1")
    monkeypatch.setenv("LOCAL_OPENAI_API_KEY", "test")
    monkeypatch.setenv("LOCAL_MODEL_NAME", "test")
    monkeypatch.setenv("COLUMNS", "120")
    monkeypatch.setattr(sys.stderr, "isatty", lambda: is_tty)
    assert enochianify_cli.main(["sword", "--altproposals", "1", "--db", str(insights)]) == 0

    stdout, stderr = capsys.readouterr()
    stages = [
        "Reading accepted glosses and dictionary entries",
        "Interpreting the English input",
        "Checking canonical matches for sense 1 of 1",
        "Searching accepted roots for sense 1 of 1",
        "Composing candidate forms",
        "Reviewing candidates and citations",
        "Done.",
    ]
    assert stderr.endswith("\n")
    lines = stderr.removesuffix("\n").split("\n")
    if is_tty:
        redraw = "\r\033[2K"
        assert all(line.startswith(redraw) for line in lines)
        reasoning_frames = [line.split(redraw)[1:] for line in lines if "streaming reasoning" in line]
        assert [[frame.rsplit("elapsed ", 1)[1] for frame in row] for row in reasoning_frames] == [
            ["00:06", "00:10", "00:15"]
        ] * 3
        lines = [line.rsplit(redraw, 1)[-1] for line in lines]
        interpret_lines = [line for line in lines if line.startswith(f"{stages[1]} | ")]
        statuses = [
            "connecting", "queued request with provider", "waiting for first token", "streaming reasoning",
            "stream interrupted", "starting streamed recovery", "waiting for recovery stream",
            "streaming response", "response complete",
        ]
        assert len(interpret_lines) == len(statuses)
        assert all(f" | {status}" in line for status, line in zip(statuses, interpret_lines))
    else:
        assert "\r" not in stderr and "\x1b" not in stderr
        assert sum("streaming reasoning" in line for line in lines) == 9

    labels = [line.split("elapsed ", 1)[0].rstrip(" |") for line in lines]
    assert [label for label in labels if " | " not in label] == stages
    assert sum("streaming response" in line for line in lines) == 3
    assert sum("stream interrupted" in line for line in lines) == 3
    waiting = [line.rsplit("elapsed ", 1)[1] for line in lines if "waiting for first token" in line]
    assert waiting == (["00:05"] if is_tty else ["00:00", "00:05"]) * 3
    assert stdout.startswith("English sense")
    assert "Recommendation — NAZPSAD" in stdout
    assert all(stage not in stdout for stage in stages)


def test_interactive_progress_fits_terminal_width(monkeypatch):
    from translation import cli

    class Terminal(StringIO):
        def isatty(self):
            return True

        def fileno(self):
            return 2

    stream = Terminal()
    monkeypatch.setattr(cli.shutil, "get_terminal_size", lambda **_: os.terminal_size((120, 24)))
    monkeypatch.setattr(cli.os, "get_terminal_size", lambda fd: os.terminal_size((80, 24)))
    renderer = cli.TranslationCLIProgressRenderer(stream=stream)
    renderer.llm_status({
        "label": "Reviewing candidates and citations (retry)",
        "state": "streaming response",
        "source": "local", "attempt": 1, "max_attempts": 1,
        "chunk_count": 659, "char_count": 2554, "elapsed_seconds": 71,
    })
    renderer.end_line()
    line = stream.getvalue().removeprefix("\r\033[2K").removesuffix("\n")
    assert len(line) < 80
    assert line.startswith("Reviewing candidates and citations")
    assert line.endswith("elapsed 01:11")


def test_ambiguous_targets_and_noninteractive_clarification(insights, tmp_path, monkeypatch, capsys):
    def model(stage, payload, schema):
        if stage == "interpret":
            if payload["target"] == "???":
                return json.dumps({"clarification": "What concept should I translate?"})
            return json.dumps({"senses": [_sense("marine mammal"), _sense("official stamp")]})
        assert stage == "compose"
        return "{}"

    monkeypatch.setattr(enochianify_cli, "_model_for_mode", lambda mode, progress: model)
    output = tmp_path / "seal.txt"
    flags = ["--db", str(insights), "--output", str(output)]
    assert enochianify_cli.main(["seal", "--altsenses", "1", *flags]) == 1
    out = capsys.readouterr().out
    assert "English sense — marine mammal" in out and "English sense — official stamp" in out
    assert output.read_text(encoding="utf-8") == out
    assert enochianify_cli.main(["???", *flags]) == 2
    assert "--sense" in capsys.readouterr().err
    assert output.read_text(encoding="utf-8") == out


def test_missing_database_is_not_created_and_invalid_review_is_an_error(insights, tmp_path, monkeypatch, capsys):
    missing = tmp_path / "missing.sqlite3"
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    assert enochianify_cli.main(["sword", "--db", str(missing)]) == 2
    assert not missing.exists()
    assert "\nenochianify —" in capsys.readouterr().err

    before = insights.read_bytes()

    def model(stage, payload, schema):
        if stage == "interpret":
            return json.dumps({"senses": [_sense("sword", "sword")]})
        result = _reviews(payload)
        result["reviews"][0]["notes"][0]["source_id"] = "C:999"
        return json.dumps(result)

    monkeypatch.setattr(enochianify_cli, "_model_for_mode", lambda mode, progress: model)
    assert enochianify_cli.main(["sword", "--db", str(insights)]) == 2
    assert "notes[0].source_id" in capsys.readouterr().err
    assert insights.read_bytes() == before


def test_review_retries_only_invalid_candidates_and_keeps_valid_results(insights, monkeypatch, capsys):
    calls = []

    def model(stage, payload, schema):
        if stage == "interpret":
            return json.dumps({"senses": [_sense("woodland", features=[
                {"meaning": "oak and its kin", "terms": ["oak", "brothers", "companions"]},
            ])]})
        if stage == "compose":
            return json.dumps({"candidates": [
                {"kind": "kenning", "words": words,
                 "literal": "brothers of oak", "image": "kinship with oak"}
                for words in (
                    ["D:esiasch:1", "D:de:1", "D:paeb:1"],
                    ["D:tal:1", "D:de:1", "D:paeb:1"],
                )
            ]})
        calls.append([entry["id"] for entry in payload["candidates"]])
        result = _reviews(payload)
        if len(calls) == 1:
            result["reviews"][1]["notes"][0]["source_id"] = "C:999"
        else:
            assert "Candidate 2 — notes[0].source_id" in payload["retry"]
            result["reviews"][0]["notes"] = []
        return json.dumps(result)

    monkeypatch.setattr(enochianify_cli, "_model_for_mode", lambda mode, progress: model)
    assert enochianify_cli.main(["woodland", "--altproposals", "1", "--db", str(insights)]) == 0
    stdout, stderr = capsys.readouterr()
    assert calls == [["1", "2"], ["2"]]
    assert "Recommendation — ESIASCH DE PAEB" in stdout
    assert "TAL DE PAEB" not in stdout
    assert "Incomplete model review" in stderr and "expected 3 notes" in stderr


def test_failed_later_sense_preserves_earlier_recommendation(insights, monkeypatch, capsys):
    def model(stage, payload, schema):
        if stage == "interpret":
            return json.dumps({"senses": [_sense("sword", "sword"), _sense("is", "is")]})
        assert stage == "review"
        if payload["sense"]["meaning"] == "is":
            raise ValueError("The local model failed during review (ReadTimeout).")
        return json.dumps(_reviews(payload))

    monkeypatch.setattr(enochianify_cli, "_model_for_mode", lambda mode, progress: model)
    assert enochianify_cli.main(["example", "--altsenses", "1", "--db", str(insights)]) == 0
    stdout, stderr = capsys.readouterr()
    assert "Recommendation — NAZPSAD" in stdout
    assert "English sense — is" in stdout and "Closest database matches" in stdout
    assert "Incomplete model review" in stderr and "ReadTimeout" in stderr


@pytest.mark.parametrize(("kenning_approximate", "form"), [
    (False, "ESIASCH DE PAEB"),
    (True, "COGO"),
])
def test_kennings_rank_ahead_of_other_proposals_with_comparable_fit(insights, kenning_approximate, form):
    def model(stage, payload, schema):
        if stage == "interpret":
            return json.dumps({"senses": [_sense("figurative target", features=[
                {"meaning": "voice or kinship", "terms": ["thunder", "voice", "oak", "brothers"]},
            ])]})
        if stage == "compose":
            return json.dumps({"candidates": [
                {"kind": "compound", "words": [["C:5", "C:6"]], "literal": "thunder voice"},
                {"kind": "kenning", "words": ["D:esiasch:1", "D:de:1", "D:paeb:1"],
                 "literal": "brothers of oak", "image": "kinship with oak"},
            ]})
        result = _reviews(payload)
        if kenning_approximate:
            result["reviews"][1].update(fit="approximate", gap="Leaves the voice implicit.")
        return json.dumps(result)

    result = Enochianify(load_evidence(insights), model).translate("figurative target", alt_proposals=1)
    assert result[0].results[0][0].form == form


@pytest.mark.parametrize("accept_approximation", [True, False])
def test_water_cup_explores_related_meanings_and_lists_closest_components(insights, accept_approximation):
    def model(stage, payload, schema):
        if stage == "interpret":
            assert payload["input_word_matches"]["cup"]["form"] == "TALHO"
            return json.dumps({"senses": [_sense(
                "a cup for drinking water",
                features=[
                    {"meaning": "drinking vessel", "terms": ["cup", "vessel"]},
                    {"meaning": "drinking water", "terms": ["water"], "nearby_terms": ["sea"]},
                ],
                kennings=[_kenning("cup", "of", "water", "Names the vessel by its contents.")],
            )]})
        if stage == "compose":
            assert payload["linked_kenning_candidates"][0]["words"] == [
                ["D:talho:1"], ["D:de:1"], ["D:zumvi:1"],
            ]
            assert all("position_examples" not in entry and "decoding_guide" not in entry for entry in payload["evidence"])
            return "{}"
        assert [candidate["form"] for candidate in payload["candidates"]] == ["TALHO DE ZUMVI"]
        candidate = payload["candidates"][0]
        assert "'sea' is related to 'drinking water'" in candidate["approximation"]
        assert candidate["parts_in_order"][0][0]["citations"][0]["location"] == "2.16"
        result = _reviews(payload)
        if accept_approximation:
            if "retry" not in payload:
                return json.dumps(result)
            assert "mark the related wording as approximate" in payload["retry"]
            result["reviews"][0].update(fit="approximate", gap="Seas evoke water. Drinkability remains unspecified.")
        else:
            result["reviews"][0].update(fit="reject", notes=[])
        return json.dumps(result)

    evidence = load_evidence(insights)
    result = Enochianify(evidence, model).translate("water cup", alt_proposals=2)
    output = render(result, evidence)
    assert "Closest database matches" in output
    assert "TALHO — “cups”" in output
    assert "ZUMVI — “seas”" in output
    assert "ZIZOP — “vessels”" in output or accept_approximation
    if accept_approximation:
        assert "Recommendation — TALHO DE ZUMVI (Proposed kenning, approximate)" in output
        assert "Drinkability remains unspecified." in output
    else:
        assert "TALHO DE ZUMVI" not in output
        assert "Related term — sea. Search feature — drinking water." in output
        assert "Meaning still to express — drinking water, drinking vessel." in output


def test_closest_matches_include_input_words_the_model_omits(insights):
    def model(stage, payload, schema):
        if stage == "interpret":
            return json.dumps({"senses": [_sense(
                "a personal utensil", features=[{"meaning": "personal utensil", "terms": ["utensil"]}],
            )]})
        assert stage == "compose"
        return "{}"

    evidence = load_evidence(insights)
    output = render(Enochianify(evidence, model).translate("water cup"), evidence)
    assert "Closest database matches" in output and "TALHO — “cups”" in output
    assert "Meaning still to express — personal utensil." in output


def test_interpret_recovers_a_kenning_in_optional_images(insights):
    calls = []

    def model(stage, payload, schema):
        calls.append(stage)
        if stage == "interpret":
            device = _sense("a device for transmitting speech", "device")
            abstract = {
                **_sense("communication over distance", "communication"),
                "images": [
                    _kenning("sound", "over", "distance", "A voice carrying across a gap."),
                    {"unusable": "optional image"},
                ],
            }
            return json.dumps({"senses": [device, abstract, {"meaning": "incomplete sibling"}]})
        assert stage == "compose"
        if payload["sense"]["meaning"] == "communication over distance":
            assert payload["sense"]["kennings"][0]["complement"] == "distance"
            assert payload["sense"]["images"] == []
        return "{}"

    results = Enochianify(load_evidence(insights), model).translate("telephone", alt_senses=1)
    assert [result.meaning for result in results] == ["a device for transmitting speech", "communication over distance"]
    assert calls == ["interpret", "compose", "compose"]


def test_interpret_reports_the_bad_field_when_all_senses_are_invalid(insights):
    attempts = []

    def model(stage, payload, schema):
        assert stage == "interpret"
        attempts.append(payload)
        return '{"senses":[{"meaning":"device","features":[]}]}'

    with pytest.raises(ValueError, match=r"senses\[0\]\.features"):
        Enochianify(load_evidence(insights), model).translate("telephone")
    assert "senses[0].features" in attempts[1]["retry"]


def test_assembles_three_distinct_features_using_attested_positions(insights):
    with sqlite3.connect(insights) as db:
        db.executemany("INSERT INTO glosses VALUES (?, ?, 'accepted', ?, ?, ?, ?, NULL)", [
            ("xe", 201, "weaving", '["weaving"]', 1, 0),
            ("ra", 202, "stone", '["stone"]', 0, 0),
            ("hud", 203, "sound", '["sound"]', 0, 1),
        ])
        db.execute("INSERT INTO examples VALUES (202, 'XERAHUD', 'infix', 'internal position', 1)")

    def model(stage, payload, schema):
        if stage == "interpret":
            features = [{"meaning": term} for term in ("weaving", "stone", "sound")]
            return json.dumps({"senses": [_sense("sound that weaves stone", features=features)]})
        if stage == "compose":
            assert payload["compound_candidates"][0]["form"] == "XERAHUD"
            return "{}"
        result = _reviews(payload)
        for packet, review in zip(payload["candidates"], result["reviews"], strict=True):
            if packet["form"] != "XERAHUD":
                review.update(fit="reject", notes=[])
        return json.dumps(result)

    result = Enochianify(load_evidence(insights), model).translate("sound that weaves stone")
    candidate, _ = result[0].results[0]
    assert candidate.form == "XERAHUD"
    assert candidate.parts == [["C:201"], ["C:202"], ["C:203"]]


def test_compose_normalizes_safe_spellings_and_retains_ambiguous_ones(insights):
    engine = Enochianify(load_evidence(insights), lambda *_: "{}")
    proposals, _, problems = engine._compose_response(json.dumps({"candidates": [
        {"kind": "compound", "words": [["TE"], ["GO"]], "literal": "transfer voice"},
        {"kind": "compound", "words": [["AD"], ["GO"]], "literal": "unspecified sense of AD"},
    ]}), {"C:3", "C:4", "C:6", "C:7"})
    assert not problems
    assert proposals[0].words == [["C:7", "C:6"]]
    assert proposals[1].words == [["AD", "C:6"]]
    assert engine._candidate(proposals[1], {"C:3", "C:4", "C:6", "C:7"}) is None


def test_no_compound_shows_a_lead_for_each_supported_feature(insights):
    def model(stage, payload, schema):
        if stage == "interpret":
            return json.dumps({"senses": [_sense("vessels and seas", features=[
                {"meaning": "vessel"}, {"meaning": "sea"},
            ])]})
        assert stage == "compose"
        return "{}"

    evidence = load_evidence(insights)
    result = Enochianify(evidence, model).translate("vessels and seas")
    assert not result[0].results
    assert [evidence[lead.ref].form for lead in result[0].leads] == ["ZIZOP", "ZUMVI"]


def test_followup_can_find_accepted_subtraction_evidence(insights):
    with sqlite3.connect(insights) as db:
        db.executescript("""
            CREATE TABLE residuals (
                root TEXT, target_residual TEXT, host_word TEXT, host_cluster_id INTEGER,
                updated_at TEXT, evaluation TEXT, definition TEXT, semantic_core TEXT,
                attachment_free_likelihood REAL
            );
            INSERT INTO residuals VALUES
                ('kai', 'kai', 'ZKAI', 11, '2025-01-01', 'accepted', 'solace', '["consolation"]', 1),
                ('taz', 'taz', 'ZTAZ', 11, '2025-01-01', 'rejected', 'solace', '["consolation"]', 1);
            CREATE VIEW roots_via_subtraction_glosses AS SELECT * FROM residuals;
        """)
    stages = []

    def model(stage, payload, schema):
        stages.append(stage)
        if stage == "interpret":
            return json.dumps({"senses": [_sense("feeling of comfort", "comfort")]})
        if stage == "compose":
            if "follow_up_matches" not in payload:
                return json.dumps({"follow_up": ["solace"]})
            assert payload["follow_up_matches"] == {"solace": ["R:1"]}
            return json.dumps({"candidates": [{"kind": "direct", "words": [["R:1"]]}]})
        return json.dumps(_reviews(payload))

    evidence = load_evidence(insights)
    output = render(Enochianify(evidence, model).translate("comfort"), evidence)
    assert stages == ["interpret", "compose", "compose", "review"]
    assert "Recommendation — KAI" in output
    assert "roots_via_subtraction_glosses ZKAI → kai, host cluster 11" in output


def test_model_failure_has_cli_error_status(insights, monkeypatch, capsys):
    def model(stage, payload, schema):
        raise ValueError("The model failed during interpret.")

    monkeypatch.setattr(enochianify_cli, "_model_for_mode", lambda mode, progress: model)
    assert enochianify_cli.main(["sword", "--db", str(insights)]) == 2
    assert "model failed during interpret" in capsys.readouterr().err


def test_compose_keeps_flat_kennings_when_other_candidates_fail(insights, monkeypatch, capsys):
    attempts = []

    def model(stage, payload, schema):
        if stage == "interpret":
            return json.dumps({"senses": [_sense("woodland", "woodland", features=[
                {"meaning": "oak and its kin", "terms": ["oak", "brothers", "companions"]},
            ])]})
        if stage == "compose":
            attempts.append(payload)
            ambiguous = {
                "kind": "kenning", "words": ["D:esiasch:1", "D:paeb:1"],
                "literal": "oak brothers", "image": "kinship with oak",
            }
            if len(attempts) == 2:
                assert "candidates[2].words" in payload["retry"]
                assert "follow_up" in payload["retry"]
                assert payload["prior_forms"] == ["ESIASCH DE PAEB", "TAL DE PAEB"]
                return json.dumps({"candidates": [ambiguous]})
            return json.dumps({
                "candidates": [
                    {**ambiguous, "words": ["D:esiasch:1", "D:de:1", "D:paeb:1"]},
                    {**ambiguous, "words": ["D:tal:1", "D:de:1", "D:paeb:1"]},
                    ambiguous,
                    {**ambiguous, "words": [["D:esiasch:1"], ["D:de:1"], 5]},
                ],
                "follow_up": "more roots",
            })
        assert stage == "review"
        assert [candidate["form"] for candidate in payload["candidates"]] == ["ESIASCH DE PAEB", "TAL DE PAEB"]
        return json.dumps(_reviews(payload))

    monkeypatch.setattr(enochianify_cli, "_model_for_mode", lambda mode, progress: model)
    assert enochianify_cli.main(["woodland", "--altproposals", "2", "--db", str(insights)]) == 0
    stdout, stderr = capsys.readouterr()
    assert len(attempts) == 2
    assert "Recommendation — ESIASCH DE PAEB" in stdout
    assert "Alternative 1 — TAL DE PAEB" in stdout
    assert "Some alternatives were unavailable" in stderr
    assert "candidates[0].words" in stderr


@pytest.mark.parametrize(("target", "expected_forms"), [
    ("two trees", ["ESIASCH DE PAEB"]),
    ("sword", ["NAZPSAD"]),
    ("telephone", []),
])
def test_failed_compose_repair_uses_supported_forms_when_available(
    insights, monkeypatch, capsys, target, expected_forms,
):
    stages = []

    def model(stage, payload, schema):
        stages.append(stage)
        if stage == "interpret":
            images = [_kenning("brothers", "of", "oak", "Kinship with a tree.")] if target == "two trees" else []
            return json.dumps({"senses": [_sense(target, target, kennings=images)]})
        if stage == "compose":
            if "retry" in payload:
                assert "candidates[0].words" in payload["retry"]
                return '{"candidates":'
            return json.dumps({"candidates": [{"kind": "compound", "words": "wrong"}]})
        assert stage == "review" and expected_forms
        assert [item["form"] for item in payload["candidates"]] == expected_forms
        return json.dumps(_reviews(payload))

    monkeypatch.setattr(enochianify_cli, "_model_for_mode", lambda mode, progress: model)
    expected_status = 0 if expected_forms else 2
    assert enochianify_cli.main(["--db", str(insights), target, "--altproposals", "2"]) == expected_status
    stdout, stderr = capsys.readouterr()
    assert stages.count("compose") == 2
    assert "Invalid JSON" in stderr
    if expected_forms:
        assert "Some alternatives were unavailable" in stderr
        assert all(form in stdout for form in expected_forms)
    else:
        assert "Could not compose a form" in stderr
        assert "No supported form" in stdout


def test_model_can_repair_a_compound_that_collides_with_a_dictionary_form(insights):
    with sqlite3.connect(insights) as db:
        db.execute("INSERT INTO dictionary VALUES ('COGO', 'cogo', 'an unrelated word', 1, NULL, 1)")

    def model(stage, payload, schema):
        if stage == "interpret":
            return json.dumps({"senses": [_sense(
                "transmitted speech", "telephone",
                features=[{"meaning": "speech transmission", "terms": ["thunder", "voice", "transfer"]}],
            )]})
        if stage == "compose":
            rejected = payload.get("unsupported_proposals")
            if rejected:
                assert rejected[0]["spelling"] == "COGO" and rejected[0]["existing_dictionary_form"]
                return json.dumps({"candidates": [
                    {"kind": "compound", "words": [["C:7", "C:6"]], "literal": "transfer voice"},
                ]})
            return json.dumps({"candidates": [
                {"kind": "compound", "words": [["C:5", "C:6"]], "literal": "thunder voice"},
            ]})
        assert [item["form"] for item in payload["candidates"]] == ["TEGO"]
        return json.dumps(_reviews(payload))

    evidence = load_evidence(insights)
    output = render(Enochianify(evidence, model).translate("telephone"), evidence)
    assert "Recommendation — TEGO" in output
