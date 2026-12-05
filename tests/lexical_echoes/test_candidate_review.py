from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from enochian_lm.lexical_echoes.candidate_review import (
    REVIEW_POLICY_VERSION,
    _assign_families,
    _preserve_review_history,
    _review_observation,
    load_candidate_review,
)


def _family_row(
    observation_id: str, source_id: str, form: str, canonical: str = "nazarth"
) -> dict[str, object]:
    return {
        "candidate_observation_id": observation_id,
        "enochian_form": canonical,
        "source_id": source_id,
        "external_comparison_form": form,
        "comparison_view_id": "view",
        "representation_type": "canonical",
    }


def test_review_outputs_preserve_inclusion_provenance_and_stable_ids() -> None:
    manifest, outputs = load_candidate_review()
    observations = outputs["candidate_observations"]
    followup = outputs["calibrated_followup_set"]

    assert manifest["review_policy_version"] == REVIEW_POLICY_VERSION
    assert observations["candidate_observation_id"].is_unique
    assert set(observations.loc[observations.machine_known_before_analysis, "enochian_form"]) == {
        "prg", "madrid", "nazarth", "babalon", "londoh", "emna"
    }
    fwer = pd.to_numeric(observations.machine_p_length_fwer, errors="coerce")
    extreme_ids = set(
        observations.loc[
            fwer.notna() & (fwer <= 0.05),
            "candidate_observation_id",
        ]
    )
    assert extreme_ids <= set(followup["candidate_observation_id"])
    assert set(observations["source_manifest_hash"]) <= {
        item["sha256"] for item in manifest["consumed_experiment_manifests"].values()
    }


def test_transmission_families_collapse_only_defensible_members() -> None:
    rows = [
        _family_row("a", "leme_patten_1575", "nazareth"),
        _family_row("b", "eebo_tcp_pre1584_english", "nazareth"),
        _family_row("c", "stephanus_tr_1550_greek", "nazaret"),
        _family_row("d", "vulgate_latin_proxy_v1", "nazareth"),
    ]
    families, reviewed = _assign_families(rows)

    assert len(families) == 1
    assert families[0].family_id == "transmission_family:nazareth"
    assert len(families[0].member_observation_ids) == 4
    assert {row["independence_status"] for row in reviewed} == {
        "same_transmission_family"
    }

    similar = [
        _family_row("e", "leme_patten_1575", "artaba", canonical="artabas"),
        _family_row("f", "eebo_tcp_pre1584_english", "artabas", canonical="artabas"),
    ]
    separate, _ = _assign_families(similar)
    assert len(separate) == 2


def test_christens_is_separate_from_christos_family() -> None:
    _, outputs = load_candidate_review()
    observations = outputs["candidate_observations"]
    rows = observations[observations.enochian_form == "christeos"]
    christos = set(
        rows.loc[
            rows.external_comparison_form.isin(["christos", "christvs"]),
            "transmission_family_id",
        ]
    )
    christens = set(
        rows.loc[rows.external_comparison_form == "christens", "transmission_family_id"]
    )

    assert christos == {"transmission_family:christos_christus"}
    assert christens == {"transmission_family:christen_verb"}
    assert christos.isdisjoint(christens)


def test_semantic_review_cannot_change_formal_class() -> None:
    base = {
        "enochian_form": "christeos",
        "source_role": "historically_plausible",
        "external_comparison_form": "christos",
        "representation_type": "canonical",
        "machine_p_length": 0.001,
        "machine_p_length_fwer": 0.02,
        "machine_patten_residual_memberships_json": "[]",
        "machine_calibration_id": "fixture",
        "machine_known_before_analysis": False,
    }
    first = _review_observation(dict(base), "2026-01-01T00:00:00+00:00")
    second = _review_observation(
        {**base, "review_semantic_evidence": "clear_semantic_parallel"},
        "2026-01-01T00:00:00+00:00",
    )

    assert first["machine_formal_evidence"] == second["machine_formal_evidence"]
    assert first["machine_formal_evidence"] == "familywise_extreme"


def test_variant_observations_remain_uncalibrated() -> None:
    _, outputs = load_candidate_review()
    observations = outputs["candidate_observations"]
    variants = observations[observations.representation_type == "established_variant_one_step"]

    assert set(variants.external_comparison_form) == {"purg", "purge"}
    assert set(variants.machine_formal_evidence) == {"uncalibrated"}
    assert (variants.machine_calibration_id == "").all()
    assert (variants.machine_p_length_fwer == "").all()


def test_candidate_summary_aggregates_source_and_family_counts() -> None:
    _, outputs = load_candidate_review()
    summary = outputs["enochian_candidate_summary"].set_index("enochian_form")
    recurrence = outputs["source_family_recurrence"].set_index("enochian_form")

    assert summary.loc["christeos", "machine_observation_count"] == 5
    assert summary.loc["christeos", "machine_distinct_transmission_family_count"] == 2
    assert recurrence.loc["christeos", "machine_source_recurrence_count"] == 4
    assert recurrence.loc["christeos", "machine_family_recurrence_count"] == 2


def test_review_history_is_preserved_and_appended(tmp_path: Path) -> None:
    previous = tmp_path / "candidate_observations.csv"
    history = [{
        "review_status": ["routine_formal_match"],
        "review_reason": "first",
        "review_timestamp": "2025-01-01T00:00:00+00:00",
        "review_version": "v0",
        "reviewer": "reviewer",
    }]
    pd.DataFrame([{
        "candidate_observation_id": "id",
        "review_history_json": json.dumps(history),
    }]).to_csv(previous, index=False)
    unchanged = [{
        "candidate_observation_id": "id",
        "review_timestamp": "new",
        "review_history_json": json.dumps([history[0]]),
    }]
    _preserve_review_history(unchanged, previous)
    assert json.loads(unchanged[0]["review_history_json"]) == history
    assert unchanged[0]["review_timestamp"] == history[0]["review_timestamp"]

    changed_decision = {**history[0], "review_reason": "changed", "review_timestamp": "new"}
    changed = [{
        "candidate_observation_id": "id",
        "review_timestamp": "new",
        "review_history_json": json.dumps([changed_decision]),
    }]
    _preserve_review_history(changed, previous)
    assert len(json.loads(changed[0]["review_history_json"])) == 2
