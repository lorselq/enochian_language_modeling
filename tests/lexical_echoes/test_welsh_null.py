from __future__ import annotations

import csv
import gzip
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from enochian_lm.lexical_echoes.acquisition import sha256_file
from enochian_lm.lexical_echoes.english_null import (
    build_exact_search_index,
    exact_nearest_english,
    reference_nearest_scores,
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
from enochian_lm.lexical_echoes.welsh_null import (
    FrozenWelshTarget,
    PRIMARY_STATISTICS,
    audit_salesbury_target,
    freeze_milestone3_candidates,
    load_frozen_welsh_target,
)


def _record(
    form: str,
    *,
    raw: str | None = None,
    explanation: str = "Explanation",
    order: int = 1,
) -> ExternalComparisonForm:
    return ExternalComparisonForm(
        comparison_form_id=f"welsh:{form}",
        source_id="leme_salesbury_1547",
        form_kind="dictionary_headword",
        language="Welsh",
        script="Latin",
        view_id="latin_alphabetic_casefold",
        view_version="1",
        transformation_method="NFC; Unicode casefold; retain alphabetic characters",
        comparison_form=form,
        raw_forms=(raw or form.title(),),
        native_forms=(raw or form.title(),),
        source_record_ids=(f"record:{order}",),
        locators=(f"wordentry:{order}",),
        contexts=(explanation,) if explanation else (),
        token_frequency=1,
        document_frequency=1,
        metadata=((
            f"record:{order}",
            json.dumps({
                "source_order": str(order),
                "page": "a1r",
                "explanation": explanation,
                "raw_entry_xml": f"<wordentry><form>{raw or form.title()}</form></wordentry>",
            }),
        ),),
    )


def _write_snapshot(path: Path, records: tuple[ExternalComparisonForm, ...]) -> None:
    with gzip.GzipFile(filename="", fileobj=path.open("wb"), mode="wb", mtime=0) as stream:
        for record in records:
            stream.write((json.dumps(asdict(record), sort_keys=True) + "\n").encode())


def test_frozen_salesbury_target_reuses_milestone3_hash_and_view(tmp_path) -> None:
    records = (_record("alar"), _record("pildin", order=2))
    snapshot = tmp_path / "comparison_forms.jsonl.gz"
    _write_snapshot(snapshot, records)
    snapshot_hash, size = sha256_file(snapshot)
    summary = tmp_path / "source_population_summary.csv"
    with summary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "source_id", "population_sha256", "clean_comparison_forms",
            "comparison_views",
        ))
        writer.writeheader()
        writer.writerow({
            "source_id": "leme_salesbury_1547",
            "population_sha256": snapshot_hash,
            "clean_comparison_forms": len(records),
            "comparison_views": json.dumps([["latin_alphabetic_casefold", "1"]]),
        })
    summary_hash, _ = sha256_file(summary)
    index = tmp_path / "population_index.json"
    index.write_text(json.dumps({
        "comparison_views": [["latin_alphabetic_casefold", "1"]],
        "raw_record_count": 2,
        "excluded_count": 0,
        "audit": [["structural_wordentries", 2]],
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
        "source_artifacts": {"leme_salesbury_1547": []},
    }), encoding="utf-8")

    target = load_frozen_welsh_target(
        multisource_manifest_path=manifest, population_index_path=index
    )

    assert target.comparison_strings == ("alar", "pildin")
    assert target.snapshot_sha256 == snapshot_hash
    assert (target.view_id, target.view_version) == ("latin_alphabetic_casefold", "1")


def test_salesbury_audit_and_provenance_preserve_source_structure(tmp_path) -> None:
    xml = tmp_path / "salesbury.xml"
    xml.write_text(
        "<leme><wordentry><form lang='we'>Pildin</form><xpln lang='en'>Gall</xpln>"
        "</wordentry><wordentry><form lang='we'>Afal ne affall<expan>en</expan>"
        "</form><xpln lang='en'>A apple tre</xpln></wordentry>"
        "<wordentry><form lang='we'>Kleddyf<damage> </damage>ddol</form>"
        "<xpln lang='en'/></wordentry><wordentry><form lang='we'/><xpln lang='en'/>"
        "</wordentry></leme>",
        encoding="utf-8",
    )
    records = (_record("afalneaffallen", raw="Afal ne affallen"), _record("pildin", raw="Pildin"))
    target = FrozenWelshTarget(
        records=records,
        comparison_strings=tuple(record.comparison_form for record in records),
        snapshot_path=tmp_path / "unused",
        snapshot_sha256="0" * 64,
        view_id="latin_alphabetic_casefold",
        view_version="1",
        raw_record_count=3,
        excluded_count=1,
        audit=(("structural_wordentries", 4),),
        multisource_manifest_path=tmp_path / "manifest",
        multisource_manifest_sha256="1" * 64,
        source_artifacts=(),
    )

    audit = audit_salesbury_target(target, xml)

    assert audit["structural_wordentries"] == 4
    assert audit["empty_headword_forms"] == 1
    assert audit["headwords_with_expansion_markup"] == 1
    assert audit["headwords_with_damage_markup"] == 1
    assert audit["target_correction_required"] is False
    assert records[1].raw_forms == ("Pildin",)
    assert records[1].contexts == ("Explanation",)
    assert records[1].locators == ("wordentry:1",)


def test_candidate_freeze_is_programmatic_and_checksum_verified(tmp_path) -> None:
    source = tmp_path / "leme_salesbury_1547_canonical_candidates.csv.gz"
    fields = (
        "candidate_id", "source_id", "canonical_form", "external_comparison_form",
        "enochian_length", "edit_similarity",
    )
    with gzip.GzipFile(filename="", fileobj=source.open("wb"), mode="wb", mtime=0) as binary:
        text = "\n".join((
            ",".join(fields),
            "a,leme_salesbury_1547,pilzin,pildin,6,0.8333333333333334",
            "b,leme_salesbury_1547,prg,pra,3,0.8",
            "c,leme_salesbury_1547,other,word,5,0.79",
            "",
        ))
        binary.write(text.encode())
    source_hash, _ = sha256_file(source)
    manifest = tmp_path / "run_manifest.json"
    manifest.write_text(json.dumps({
        "outputs": {source.name: {"path": str(source), "sha256": source_hash}}
    }), encoding="utf-8")
    frozen = tmp_path / "observed.csv"

    rows = freeze_milestone3_candidates(
        "leme_salesbury_1547", frozen, multisource_manifest_path=manifest
    )

    assert [(row["canonical_form"], row["external_comparison_form"]) for row in rows] == [
        ("pilzin", "pildin")
    ]
    assert rows[0]["candidate_state"] == "observed_before_welsh_null"


def test_exact_matching_is_deterministic_and_ignores_duplicate_source_metadata() -> None:
    targets = ("alar", "pildin", "pilin")
    queries = ("alar", "pilzin")
    optimized = exact_nearest_english(
        queries, build_exact_search_index(targets), workers=1, batch_size=2
    )
    brute = reference_nearest_scores(queries, targets, workers=1)
    unrelated = {"explanation": "changed", "enochian_gloss": "changed", "lingpy": 999}
    repeated = exact_nearest_english(
        queries, build_exact_search_index(targets), workers=1, batch_size=2
    )

    assert unrelated
    assert np.array_equal(optimized.best_similarity, brute)
    assert np.array_equal(optimized.best_similarity, repeated.best_similarity)
    assert targets[optimized.best_target_index[1]] == "pildin"


def test_welsh_statistics_tail_fwer_and_length_rows() -> None:
    real = np.asarray((1.0, 5 / 6, 0.75))
    lengths = np.asarray((4, 6, 6))
    null = np.asarray(((0.75, 5 / 6, 0.5), (1.0, 0.75, 5 / 6)))
    stats = sensitivity_statistics(real, lengths)
    replicate_rows = tuple(sensitivity_statistics(row, lengths) for row in null)
    global_rows = {
        row["statistic"]: row
        for row in calibration_rows("fixture", stats, replicate_rows)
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
    assert length_rows[6]["real_count_ge_0_80"] == 1


def test_welsh_does_not_enter_second_order_generation() -> None:
    canonical = ("ab", "ac", "ba", "bca", "cab")
    model = fit_second_order_markov(canonical)
    first = generate_second_order_markov(canonical, model, 9, master_seed=93)
    salesbury_metadata = (_record("alar"), _record("pildin", explanation="Gall"))
    second = generate_second_order_markov(canonical, model, 9, master_seed=93)

    assert salesbury_metadata
    assert first == second
    assert Counter(map(len, first.forms)) == Counter(map(len, canonical))
    assert len(first.forms) == len(set(first.forms)) == len(canonical)
