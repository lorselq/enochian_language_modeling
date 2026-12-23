"""Synthetic controls only. No live provider or user holdout definitions."""

from contextlib import closing
import csv
import json
import sqlite3
from types import SimpleNamespace

import pytest

from translation import blind_test, cli, composition, composition_benchmark as bench
from translation.agentic_service import AgenticTranslationService
from translation.segment_constraints import resolve_required_segment_specs


@pytest.fixture
def sample(tmp_path, monkeypatch):
    paths = {k: tmp_path / k for k in ("dictionary", "solo", "substitution_map")}
    paths["substitution_map"].write_text("{}")
    (tmp_path / "enochian_keys.json").write_text(json.dumps({
        "K1": {"ench_inv": "RA KAT RON. KA. T. RON. RA. KARA. RAKA. KALI. TK.",
               "ctmp_inv": "This contains the hidden answer."}
    }))
    entries = {"KA": "fire", "T": "red", "KAT": "secret", "RA": "sky", "RON": "ox",
               "KARA": "fire sky", "RAKA": "sky fire", "KALI": "fire light", "TK": "town"}
    paths["dictionary"].write_text(json.dumps([
        dict(word=w, definition=g, canon_word=True) for w, g in entries.items()
    ]))
    with closing(sqlite3.connect(paths["solo"])) as db:
        db.execute("CREATE TABLE raw_defs (source_word, definition)")
        db.executemany("INSERT INTO raw_defs VALUES (?, ?)", entries.items())
        db.commit()
    monkeypatch.setattr(blind_test, "get_config_paths", lambda: paths)
    monkeypatch.setattr(cli, "get_config_paths", lambda: paths)
    return paths


def fixed():
    return resolve_required_segment_specs("KAT", ["KA@0", "T@2"], phrase=False)


def answer(prompt, prediction="red fire"):
    req = json.loads(prompt)
    pieces = req["parses"]["P1"]
    roles = []
    for piece in pieces:
        entry = req["components"][piece]
        ref = entry.get("standalone")
        roles.append([piece, req["examples"][ref]["gloss"] if ref else None, [ref] if ref else []])
    return json.dumps(dict(prediction=prediction, support=["E1"], note="trial", parse="P1", roles=roles))


def test_short_standalone_components_subtraction_and_source_context(sample):
    r = blind_test.run("KAT", fixed(), ["solo"])
    table = r["analysis"]
    assert table["parses"] == {"P1": ["0-2", "2-3"]}
    assert table["neighbors"] == [[None, "sky", "ox", None]]
    assert "secret" not in r["prompt"] and "hidden" not in r["prompt"]
    assert r["donors"][table["components"]["2-3"]["standalone"]]["word"] == "T"
    family = table["components"]["0-2"]
    assert {r["donors"][s["whole"]]["word"] for s in family["subtractions"]} == {"RAKA", "KARA"}
    assert all(s["remainder"] == "fire" for s in family["subtractions"])
    assert "fire" in family["recurring_terms"]
    assert "0-3" in table["components"]


def test_review_keeps_valid_draft_on_bad_citation_and_never_fills_from_reference(sample):
    def model(prompt):
        raw = answer(prompt, "blue stone")
        if "draft" in json.loads(prompt):
            reply = json.loads(raw)
            reply["roles"][-1][2] = ["E1"]
            return json.dumps(reply)
        return raw

    r = blind_test.run("KAT", fixed(), ["solo"], calls=2, generate=True, model=model)
    assert r["usage"]["calls"] == 2 and r["selected_attempt"] == 1
    assert "citation" in r["attempts"][1]["error"]
    assert r["prediction"] == "blue stone"
    assert "secret" not in blind_test.markdown(r, full=True)


def test_review_can_reject_a_whole_but_preserve_components(sample):
    def model(prompt):
        return answer(prompt, None if "draft" in json.loads(prompt) else "blue fire")
    result = blind_test.run("KAT", fixed(), ["solo"], calls=2, generate=True, model=model)
    assert result["status"] == "abstained" and result["prediction"] is None
    assert result["selected_attempt"] == 2 and "fire" in blind_test.markdown(result)
    assert "blue fire" in result["attempts"][0]["raw_response"]


def test_extrapolated_sense_removed_and_legacy_spelling_control_kept(sample):
    rows = json.loads(sample["dictionary"].read_text())
    rows[0]["senses"] = [{"commentary": "extrapolation from a compound"}]
    sample["dictionary"].write_text(json.dumps(rows))
    result = blind_test.run("KAT", fixed(), ["solo"], dictionary=True)
    assert "standalone" not in result["analysis"]["components"]["0-2"]
    old = blind_test.run("KAT", [], ["solo"], baseline=True)
    assert old["method"] == "spelling" and old["status"] == "no examples"


def test_prepared_weights_cannot_include_target(sample):
    corpus = composition.evidence(sample, ["solo"], [])
    with pytest.raises(ValueError, match="exclude"):
        blind_test.run("KAT", [], ["solo"], prepared=(corpus, *composition.train(corpus)))


def test_unknowns_in_passage_share_budget_and_keep_known_readings(sample):
    service = AgenticTranslationService(word_service=SimpleNamespace())
    def model(prompt):
        if "groups" in json.loads(prompt):
            return '{"1":"The red fire above the ox lights the sky."}'
        return answer(prompt)

    result = service.build_dossier("RA KATU KATU RON KARAQ", analysis_source="solo",
                                   compose_unknown=True, allow_dictionary=False, llm=True,
                                   max_llm_calls=2, model=model)
    assert result["usage"]["calls"] == 2
    assert result["readings"]["interpretive"] == "The red fire above the ox lights the sky."
    assert result["readings"]["grounded"] == "sky KATU KATU ox KARAQ"
    assert result["alignments"][1]["meaning"] == result["alignments"][2]["meaning"] == "red fire"
    assert result["compositions"]["4"]["status"] == "preview"
    compact = service.compact_dossier(result)
    assert "attempts" not in compact["compositions"]["1"]
    assert "red fire" in service.render_markdown(compact)


def test_review_is_separate_and_rejects_overwrite(sample, tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "get_config_paths", lambda: sample)
    bench.write(tmp_path / "manifest.json", {"stage": "test", "cases": [
        dict(target="KA", length="short", stratum="random")]})
    for method in ("composition", "spelling"):
        bench.write(tmp_path / f"KA-{method}.json", dict(prediction="fire", status="conjecture",
                                                      donors={"E1": {"gloss": "water"}}))
    bench.review(tmp_path)
    with pytest.raises(FileExistsError):
        bench.review(tmp_path)
    with (tmp_path / "review.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert all(r["references"] == "fire" and "method" not in r for r in rows)
    assert sum(r["exact"] for r in json.loads((tmp_path / "review-key.json").read_text())) == 2


def test_training_has_a_grouped_check_and_only_saves_structural_features():
    words = [f"{a}{b}XO" for a in "ABCDEFGH" for b in "KLMNOPQR"]
    lexicon = {w: dict(gloss="river" if w.startswith("A") else "rock") for w in words}
    corpus = composition.Corpus(lexicon, {}, {w: {w} for w in words}, (), set())
    weights, report = composition.train(corpus)
    assert len(weights) == len(composition.FEATURES)
    assert report["validation_words"] == len(words)
    assert set(report["features"]) == set(composition.FEATURES)
    assert all(w not in json.dumps(report) for w in words)


def test_holdout_manifest_has_no_reserved_spellings_or_references():
    from enochian_lm.common.config import get_config_paths
    from translation.substitution_aliases import load_lookup_substitution_rules
    from translation.word_witnesses import spelling_key

    paths = get_config_paths()
    result = bench.split(paths)
    assert result == bench.split(paths)
    blocked = composition.masked(composition.RESERVED, load_lookup_substitution_rules(paths["substitution_map"]))
    assert len(result["cases"]) == 40
    assert sum(c["length"] == "short" for c in result["cases"]) == 20
    assert all("reference" not in c and spelling_key(c["target"]) not in blocked for c in result["cases"])
    assert all(c["target"] in result["excluded"] for c in result["cases"])


def test_cli_blind_standard_and_quick_call_limits(sample, monkeypatch, capsys):
    monkeypatch.setattr(cli, "find_dotenv", lambda *_: "")
    monkeypatch.setattr(blind_test, "ask", lambda prompt, *a, **kw: answer(prompt))
    for depth, limit in [("standard", 2), ("quick", 1)]:
        args = cli.build_parser().parse_args([
            "agentic-translate", "KAT", "--require-segment", "KA@0", "T@2", "--analysis-source", "solo",
            "--blind-test", "--no-dictionary", "--llm", "--format", "json", "--research-depth", depth,
        ])
        assert cli.agentic_translate_from_args(args) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["usage"]["calls"] == limit
        assert result["checks"]["support_band"] == "complete"
        assert all("secret" not in a["prompt"] for a in result["attempts"])


def test_known_constrained_word_keeps_gloss_and_boundaries(sample):
    service = AgenticTranslationService(word_service=SimpleNamespace())
    result = service.build_dossier("KAT", analysis_source="solo", compose_unknown=True,
                                   allow_dictionary=False, required_segments=fixed(), llm=True, model=answer)
    assert result["alignments"][0]["morphs"] == ["KA", "T"]
    assert result["readings"]["grounded"] == "secret"
    assert "secret" not in result["compositions"]["0"]["prompt"]


def test_competing_bisections_survive_a_narrow_beam():
    lexicon = {"PU", "LAN", "TO", "LANTO", "ULANTO"}
    paths = composition.divisions("PULANTO", [], {}, lexicon, limit=1)
    assert [(0, 2), (2, 7)] in paths
    assert [(0, 1), (1, 7)] in paths
    fixed_pu = resolve_required_segment_specs("PULANTO", ["PU@0"], phrase=False)
    assert [(0, 1), (1, 7)] not in composition.divisions("PULANTO", fixed_pu, {}, lexicon)


def test_blind_comparison_supplies_only_the_observed_changes(sample):
    with closing(sqlite3.connect(sample["solo"])) as db:
        db.executemany("INSERT INTO raw_defs VALUES (?, ?)", [
            ("KALU", "blue bird"), ("TALU", "green bird"), ("KARI", "blue fish"), ("TARI", "secret"),
        ])
        db.commit()
    (sample["dictionary"].parent / "enochian_keys.json").write_text(json.dumps({
        "K1": {"ench_inv": "KALU TALU KARI TARI."}
    }))
    report = blind_test.run("TARI", [], ["solo"])
    change, = report["analysis"]["matched_changes"]
    assert change["cuts"] == [1, 2]
    assert [report["donors"][k]["word"] for k in change["examples"]] == ["KALU", "TALU", "KARI"]
    assert all(text not in report["prompt"] for text in ("secret", "TARI", "green fish"))


def test_blind_review_rejects_definition_essay(sample):
    def model(prompt):
        if "draft" in json.loads(prompt):
            return answer(prompt)
        return answer(prompt, "This word represents the abstract quality of some stored potential")

    result = blind_test.run("KAT", fixed(), ["solo"], calls=2, generate=True, model=model)
    assert "concrete translation" in result["attempts"][0]["error"]
    assert result["prediction"] == "red fire"


def test_blind_phrase_holds_out_all_windows_and_masks_prose(sample, monkeypatch):
    from translation import blind_phrase

    prompts = []
    trained = []
    original_train = composition.train

    def train(corpus):
        trained.append(set(corpus.lexicon))
        return original_train(corpus)

    def model(prompt):
        prompts.append(prompt)
        request = json.loads(prompt)
        if "groups" in request:
            return json.dumps({k: "The fire burns brightly " * len(group)
                               for k, group in request["groups"].items()})
        return answer(prompt)

    monkeypatch.setattr(composition, "train", train)
    text = "KAT " * 640 + "KARA."
    with closing(sqlite3.connect(sample["solo"])) as db:
        db.execute("INSERT INTO raw_defs VALUES ('KAAT', 'forbidden')")
        db.commit()
    path = sample["dictionary"].parent / "enochian_keys.json"
    keys = json.loads(path.read_text())
    keys["K1"]["ench_inv"] += " KAAT."
    path.write_text(json.dumps(keys))
    for i in range(2):
        prompts.clear()
        result = blind_phrase.run(text, [], ["solo"], generate=True, model=model)
        assert not {"KAT", "KAAT", "KARA"} & trained[i]
        assert all(s not in str(prompts) for s in ("KAT", "KARA", "KAAT", "secret", "forbidden",
                                                   "hidden answer", "poison", "fire sky"))
        if i == 0:
            first = prompts.copy()
            with closing(sqlite3.connect(sample["solo"])) as db:
                db.execute("UPDATE raw_defs SET definition='poison' WHERE source_word IN ('KAT','KAAT','KARA')")
                db.commit()
        else:
            assert first == prompts
    assert len(trained) == 2
    rows = [a for window in result["windows"] for a in window["alignments"]]
    assert len(rows) == result["coverage"]["tokens"] == 641
    assert rows[-1]["surface"] == "KARA" and rows[-1]["index"] == 640
    assert {r["status"] for r in rows} == {"conjectured"}
    assert result["coverage"]["grounded"] == 0
    assert result["usage"]["word_calls"] == 4
    assert result["usage"]["prose_calls"] == 2 * len(result["windows"])
    assert result["readings"]["interpretive"].count("burns brightly") == 641
    assert result["readings"]["interpretive"].endswith(".")
    assert "W2" in prompts[-1] and "W1" in prompts[-1]
    assert "## Masked sentence requests" in blind_phrase.markdown(result, full=True)


def test_blind_phrase_cli_constraints_budget_and_preview(sample, monkeypatch, capsys):
    monkeypatch.setattr(cli, "find_dotenv", lambda *_: "")
    calls = []

    def model(prompt, remote, usage, *, system, phrase):
        assert phrase and not remote
        calls.append(json.loads(prompt))
        if "groups" in calls[-1]:
            return '{"1":"The red fire burns."}'
        return answer(prompt)

    monkeypatch.setattr(blind_test, "ask", model)
    common = ["agentic-translate", "KAT KAT KAT.", "--kind", "phrase", "--analysis-source", "solo",
              "--require-segment", "1:KA@0", "--blind-test", "--no-dictionary", "--format", "json",
              "--speculative", "--llm-mode", "local"]
    for extra in ([], ["--llm", "--max-llm-calls", "0"], ["--llm", "--reading", "grounded"]):
        assert cli.agentic_translate_from_args(cli.build_parser().parse_args(common + extra)) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["status"] == "preview" and not calls
        assert report["coverage"]["grounded"] == 0
        assert report["request"]["evaluation_mode"] == "blind_phrase"
    args = cli.build_parser().parse_args(common + ["--llm", "--max-llm-calls", "3"])
    assert cli.agentic_translate_from_args(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["usage"]["calls"] == len(calls) == 3
    assert calls[0]["fixed_spans"] == [] and calls[1]["fixed_spans"] == [[0, 2]]
    assert calls[2]["source"] == "W1 W2 W1."
    assert report["readings"]["interpretive"] == "The red fire burns."
    assert report["coverage"]["grounded"] == 0 and report["coverage"]["proposed"] == 3


def test_blind_phrase_cli_auto_markdown_no_source_lookup(sample, monkeypatch, capsys):
    monkeypatch.setattr(cli, "find_dotenv", lambda *_: "")
    monkeypatch.setattr(AgenticTranslationService, "from_config", lambda **kwargs: pytest.fail("normal service"))

    def model(prompt, *args, **kwargs):
        if "groups" in json.loads(prompt):
            return '{"1":"We light the fire."}'
        return answer(prompt)

    monkeypatch.setattr(blind_test, "ask", model)
    args = cli.build_parser().parse_args(["agentic-translate", "KAT KARA.", "--analysis-source", "solo",
        "--llm", "--blind-test", "--no-dictionary", "--format", "markdown", "--detail", "full"])
    assert cli.agentic_translate_from_args(args) == 0
    text = capsys.readouterr().out
    assert "# Blind phrase reconstruction" in text and "We light the fire." in text
    assert "2 source words · 0 grounded" in text and "| 2 | KARA | red fire | conjectured" in text
    assert "secret" not in text and "source_gloss" not in text and "fire sky" not in text


def test_blind_phrase_failed_prose_never_passes_raw_fallback_forward(sample):
    from translation import blind_phrase

    calls = []

    def model(prompt):
        request = json.loads(prompt)
        if "groups" not in request:
            return answer(prompt)
        calls.append(request)
        return '{"1":"W1 and W2 and W1"}' if len(calls) == 1 else '{"1":"We light the fire."}'

    text = "KAT " * 31 + "KAT. KARA KAT."
    report = blind_phrase.run(text, [], ["solo"], generate=True, model=model, depth="quick")
    assert calls[1]["previous_english"] == ""
    assert report["windows"][0]["usage"]["render"] == "aligned words"
    assert report["readings"]["interpretive"].endswith("We light the fire.")
    assert "W1" not in report["readings"]["interpretive"]


def test_blind_phrase_excludes_independent_word_even_when_it_is_a_component(sample):
    from translation import blind_phrase

    report = blind_phrase.run("KA KAT", [], ["solo"])
    assert "standalone" not in report["compositions"]["W2"]["analysis"]["components"]["0-2"]
    for word in report["compositions"].values():
        assert all(v["word"] not in {"KA", "KAT"} for v in word["donors"].values())
    assert report["status"] == "preview" and not report["usage"]["calls"]


def test_blind_leaf_uses_joint_exclusions_and_respects_block(sample, monkeypatch, capsys):
    from translation import research_corpus

    monkeypatch.setattr(research_corpus, "read_leaf", lambda *args: ["KAT.", "KARA KAT."])
    args = cli.build_parser().parse_args(["agentic-translate", "--leaf", "1a", "--analysis-source", "solo",
                                          "--blind-test", "--no-dictionary", "--format", "json"])
    assert cli.agentic_translate_from_args(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["coverage"]["tokens"] == 3
    assert set(r["target"] for r in report["compositions"].values()) == {"KARA", "KAT"}
    args.block = 2
    assert cli.agentic_translate_from_args(args) == 0
    assert json.loads(capsys.readouterr().out)["request"]["text"] == "KARA KAT."
    args.block = 3
    assert cli.agentic_translate_from_args(args) == 2
