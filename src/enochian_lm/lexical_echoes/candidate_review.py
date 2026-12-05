"""Deterministic consolidation of frozen lexical-echo candidate evidence."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config
from .acquisition import sha256_file
from .null_calibration import _atomic_write, _csv_bytes, _git_commit, manifest_bytes
from .null_sensitivity import global_candidate_extremeness
from .populations import create_canonical_snapshot


EXPERIMENT_ID = "candidate_review_v1"
REVIEW_SCHEMA_VERSION = "1"
REVIEW_POLICY_VERSION = "candidate_review_policy_v1"
TRANSMISSION_FAMILY_SCHEMA_VERSION = "1"
REVIEWER = "human_guided_project_review"
MOTIVATING_FORMS = frozenset({"prg", "madrid", "nazarth", "babalon", "londoh", "emna"})
PATTEN_NOTABLE_FORMS = frozenset({"nazarth", "babalon", "nahath", "salman", "zamran"})
EXPLICIT_NEGATIVE_FORMS = frozenset({"pilzin", "babalon", "artabas"})

SOURCE_ROLES = {
    "leme_patten_1575": "historically_proximate",
    "leme_salesbury_1547": "historically_proximate",
    "eebo_tcp_pre1584_english": "historically_plausible",
    "stephanus_tr_1550_greek": "historically_plausible",
    "vulgate_latin_proxy_v1": "textual_tradition_proxy",
    "oshb_hebrew_proxy_v1": "textual_tradition_proxy",
}
SOURCE_COLUMNS = {
    "leme_patten_1575": "Patten",
    "eebo_tcp_pre1584_english": "English",
    "leme_salesbury_1547": "Welsh",
    "stephanus_tr_1550_greek": "Greek",
}
SOURCE_LANGUAGES = {
    "leme_patten_1575": "English/Latin source apparatus",
    "eebo_tcp_pre1584_english": "English",
    "leme_salesbury_1547": "Welsh",
    "stephanus_tr_1550_greek": "Greek",
    "vulgate_latin_proxy_v1": "Latin",
    "oshb_hebrew_proxy_v1": "Hebrew",
}


@dataclass(frozen=True, slots=True)
class TransmissionFamily:
    family_id: str
    canonical_family_label: str
    family_type: str
    member_observation_ids: tuple[str, ...]
    source_languages: tuple[str, ...]
    historical_basis: str
    independence_notes: str
    review_status: str


@dataclass(frozen=True, slots=True)
class CandidateReviewArtifacts:
    manifest_path: Path
    output_paths: dict[str, Path]
    manifest_sha256: str
    manifest: dict[str, object]


def _paths() -> dict[str, Path]:
    runs = config.RUNS_ROOT
    return {
        "patten_exploratory": runs / "exploratory_v0" / "run_manifest.json",
        "patten_null_v0": runs / "null_v0" / "null_manifest.json",
        "patten_sensitivity": runs / "null_sensitivity_v1" / "sensitivity_manifest.json",
        "patten_higher_order": runs / "higher_order_null_v1" / "higher_order_manifest.json",
        "multisource": runs / "multisource_exploratory_v1" / "run_manifest.json",
        "english_null": runs / "eebo_english_null_v1" / "english_null_manifest.json",
        "english_quality": runs / "eebo_source_quality_v1" / "eebo_quality_manifest.json",
        "welsh_null": runs / "salesbury_welsh_null_v1" / "welsh_null_manifest.json",
        "greek_null": runs / "stephanus_greek_null_v1" / "greek_null_manifest.json",
    }


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False)


def _as_json(value: object, fallback: object) -> object:
    if value is None or value == "":
        return fallback
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return fallback
    return value


def _number(value: object) -> float | None:
    if value in (None, "") or pd.isna(value):
        return None
    return float(value)


def _boolean(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).casefold() == "true"


def _stable_id(prefix: str, *parts: object) -> str:
    payload = "\x1f".join(str(part) for part in parts)
    return f"{prefix}:" + hashlib.sha256(payload.encode()).hexdigest()


def _manifest_hashes() -> tuple[dict[str, str], dict[str, dict[str, object]]]:
    hashes: dict[str, str] = {}
    manifests: dict[str, dict[str, object]] = {}
    for name, path in _paths().items():
        hashes[name] = sha256_file(path)[0]
        manifests[name] = json.loads(path.read_text(encoding="utf-8"))
    return hashes, manifests


def _source_files() -> dict[str, Path]:
    root = config.RUNS_ROOT / "multisource_exploratory_v1"
    return {
        source_id: root / f"{source_id}_canonical_candidates.csv.gz"
        for source_id in SOURCE_ROLES
    }


def _source_index() -> dict[tuple[str, str, str], dict[str, object]]:
    index: dict[tuple[str, str, str], dict[str, object]] = {}
    for source_id, path in _source_files().items():
        data = _read_csv(path)
        for row in data.to_dict("records"):
            key = (
                str(row["canonical_form"]).casefold(),
                source_id,
                str(row["external_comparison_form"]),
            )
            index.setdefault(key, row)
    return index


def _all_senses() -> dict[str, tuple[str, str, int]]:
    population = create_canonical_snapshot()
    return {
        entry.canonical_form.casefold(): (
            json.dumps(
                [
                    {
                        "confidence": sense.confidence,
                        "definition": sense.definition,
                    }
                    for sense in entry.senses
                ],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
            "; ".join(sense.definition for sense in entry.senses),
            len(entry.canonical_form),
        )
        for entry in population.entries
    }


def _source_details(
    index: dict[tuple[str, str, str], dict[str, object]],
    canonical: str,
    source_id: str,
    comparison: str,
) -> dict[str, object]:
    row = index.get((canonical, source_id, comparison), {})
    native = _as_json(row.get("external_native_forms_json"), [])
    raw = _as_json(row.get("external_raw_forms_json"), [])
    locators = _as_json(row.get("external_locators_json"), [])
    contexts = _as_json(row.get("external_contexts_json"), [])
    return {
        "external_native_form": (native or raw or [comparison])[0],
        "external_raw_forms_json": json.dumps(raw, ensure_ascii=False),
        "external_locator_json": json.dumps(locators, ensure_ascii=False),
        "external_locator": str(locators[0]) if locators else "",
        "external_context_json": json.dumps(contexts, ensure_ascii=False),
        "external_source_evidence": "\n\n".join(str(item) for item in contexts),
        "external_form_kind": row.get("external_form_kind", "attested_surface"),
        "comparison_view_id": row.get("comparison_view_id", ""),
        "comparison_view_version": row.get("comparison_view_version", ""),
        "machine_token_frequency": int(float(row.get("token_frequency", 0) or 0)),
        "machine_document_frequency": int(float(row.get("document_frequency", 0) or 0)),
    }


def _blank_observation(
    *,
    canonical: str,
    source_id: str,
    comparison: str,
    native: str,
    senses: dict[str, tuple[str, str, int]],
    details: dict[str, object],
    calibration_id: str,
    calibration_hash: str,
    calibration_view: str,
    representation_form: str | None = None,
    representation_type: str = "canonical",
) -> dict[str, object]:
    senses_json, gloss, length = senses[canonical]
    representation = representation_form or canonical
    observation_id = _stable_id(
        "candidate_observation",
        canonical,
        source_id,
        native,
        comparison,
        details.get("comparison_view_id", ""),
        calibration_view,
        representation,
        representation_type,
    )
    return {
        "candidate_observation_id": observation_id,
        "enochian_form": canonical,
        "enochian_senses_json": senses_json,
        "enochian_gloss_display": gloss,
        "enochian_length": length,
        "representation_form": representation,
        "representation_type": representation_type,
        "representation_provenance_json": "[]",
        "source_id": source_id,
        "source_role": SOURCE_ROLES[source_id],
        "external_native_form": native,
        "external_comparison_form": comparison,
        **details,
        "machine_edit_similarity": None,
        "machine_raw_edit_distance": None,
        "machine_exact_match": False,
        "machine_p_length": None,
        "machine_p_length_fwer": None,
        "machine_global_candidate_p": None,
        "machine_calibration_id": calibration_id,
        "machine_calibration_view": calibration_view,
        "machine_calibration_manifest_sha256": calibration_hash,
        "machine_inclusion_rules_json": "[]",
        "machine_patten_residual_memberships_json": "[]",
        "machine_known_before_analysis": canonical in MOTIVATING_FORMS,
        "machine_observed_before_source_null": False,
        "machine_formal_evidence": "uncalibrated",
        "machine_queue_tier": 5,
        "machine_source_quality_json": "{}",
        "transmission_family_id": "",
        "independence_status": "independent_source_not_established",
        "review_historical_evidence_json": "[]",
        "review_semantic_evidence": "insufficient_source_evidence",
        "review_status_json": "[]",
        "review_reason": "",
        "review_historical_research_priority": "none",
        "review_requires_historical_research": False,
        "review_timestamp": "",
        "review_version": REVIEW_POLICY_VERSION,
        "reviewer": REVIEWER,
        "review_history_json": "[]",
        "source_manifest_hash": calibration_hash,
    }


def _family_spec(canonical: str, comparison: str, representation_type: str) -> tuple[str, str, str, str]:
    form = comparison.casefold()
    if canonical == "nazarth" and form in {"nazareth", "nazaret"}:
        return "nazareth", "Nazareth", "proper_name_transmission", "Nazareth/Nazaret source forms"
    if canonical == "christeos" and form in {"christos", "christvs"}:
        return "christos_christus", "Christos/Christus", "biblical_transmission", "Greek Christos and Latinized Christvs"
    if canonical == "christeos" and form == "christens":
        return "christen_verb", "christen(s)", "same_lexeme", "English christen verb; not merged with Christos"
    if canonical == "babalon" and form in {"babylon", "babilon"}:
        return "babylon", "Babylon/Babilon", "biblical_transmission", "Biblical place-name spelling variants"
    if canonical in {"salman", "isalman"} and form in {"salman", "salmōn", "salmana"}:
        return "salman_salmon", "Salman/Salmon", "proper_name_transmission", "Genealogical proper-name transmission variants"
    if canonical == "pragma" and form == "pragma":
        return "pragma_lexical", "pragma", "possible_related_family", "Identical learned form; precise transmission requires research"
    if canonical == "prg" and representation_type != "canonical" and form in {"purg", "purge"}:
        return "purge", "purg/purge", "inflectional_variant", "EEBO purg and purge attestations from the purge lexical family"
    token = _stable_id("singleton", canonical, form)[:32]
    return token, f"{comparison} ({canonical})", "uncertain", "No cross-source identity established"


SEMANTIC_REVIEW = {
    "ananael": "semantic_difference",
    "casasam": "possible_semantic_parallel",
    "ednas": "semantic_difference",
    "iadoias": "possible_semantic_parallel",
    "isalman": "semantic_difference",
    "maasi": "semantic_difference",
    "nahath": "semantic_difference",
    "salman": "semantic_difference",
    "zamran": "possible_semantic_parallel",
    "nazarth": "semantic_difference",
    "christeos": "semantic_difference",
    "pragma": "insufficient_source_evidence",
    "pilzin": "semantic_difference",
    "artabas": "no_interpretable_parallel",
    "babalon": "possible_semantic_parallel",
    "prg": "no_interpretable_parallel",
    "madrid": "semantic_difference",
    "londoh": "no_interpretable_parallel",
    "emna": "no_interpretable_parallel",
}


def _semantic_review(row: dict[str, object]) -> str:
    if (
        row["enochian_form"] == "prg"
        and row["representation_type"] == "established_variant_one_step"
    ):
        return "possible_semantic_parallel"
    return SEMANTIC_REVIEW.get(
        str(row["enochian_form"]), "insufficient_source_evidence"
    )


def _review_observation(row: dict[str, object], timestamp: str) -> dict[str, object]:
    canonical = str(row["enochian_form"])
    p_fwer = _number(row["machine_p_length_fwer"])
    p_length = _number(row["machine_p_length"])
    residuals = _as_json(row["machine_patten_residual_memberships_json"], [])
    if p_fwer is not None and p_fwer <= 0.05:
        formal = "familywise_extreme"
    elif (p_length is not None and p_length <= 0.05) or residuals:
        formal = "descriptively_unusual_only"
    elif row["machine_calibration_id"]:
        formal = "null_like"
    else:
        formal = "uncalibrated"
    semantic = _semantic_review(row)
    history = [
        f"{row['source_role']}_source"
        if not str(row["source_role"]).endswith("source")
        else str(row["source_role"]),
        "unknown_exposure",
    ]
    statuses: list[str] = []
    if formal == "familywise_extreme":
        statuses.append("priority_followup_candidate")
        if semantic in {"clear_semantic_parallel", "possible_semantic_parallel"}:
            statuses.append("formally_unusual_semantically_interesting")
        elif semantic in {"semantic_difference", "no_interpretable_parallel"}:
            statuses.append("formally_unusual_semantically_unrelated")
        else:
            statuses.append("requires_historical_research")
    elif formal == "descriptively_unusual_only":
        statuses.extend(["routine_formal_match", "requires_historical_research"])
    elif formal == "uncalibrated":
        statuses.append("requires_historical_research")
    else:
        statuses.append("routine_formal_match")
    if canonical == "londoh" and str(row["external_comparison_form"]) == "londo":
        statuses.append("source_representation_issue")
    family_label, _, family_type, _ = _family_spec(
        canonical,
        str(row["external_comparison_form"]),
        str(row["representation_type"]),
    )
    if family_type in {"biblical_transmission", "proper_name_transmission"}:
        statuses.append("shared_transmission_family")
        history.append("shared_transmission")
    priority = (
        "high" if canonical in {"nazarth", "christeos", "pragma"}
        else "medium" if formal in {"familywise_extreme", "descriptively_unusual_only"}
        or (canonical == "prg" and row["representation_type"] != "canonical")
        else "low" if row["machine_known_before_analysis"] or canonical in EXPLICIT_NEGATIVE_FORMS
        else "none"
    )
    reason = (
        f"Formal class={formal}; semantic class={semantic}; source role={row['source_role']}. "
        "No semantic or historical field affected scoring."
    )
    decision = {
        "review_status": statuses,
        "review_reason": reason,
        "review_timestamp": timestamp,
        "review_version": REVIEW_POLICY_VERSION,
        "reviewer": REVIEWER,
    }
    row.update(
        machine_formal_evidence=formal,
        review_historical_evidence_json=json.dumps(sorted(set(history))),
        review_semantic_evidence=semantic,
        review_status_json=json.dumps(statuses),
        review_reason=reason,
        review_historical_research_priority=priority,
        review_requires_historical_research=priority in {"high", "medium"},
        review_timestamp=timestamp,
        review_history_json=json.dumps([decision], sort_keys=True),
    )
    return row


def _add_rule(row: dict[str, object], rule: str) -> None:
    rules = set(_as_json(row["machine_inclusion_rules_json"], []))
    rules.add(rule)
    row["machine_inclusion_rules_json"] = json.dumps(sorted(rules))


def _build_observations(
    manifest_hashes: dict[str, str],
    manifests: dict[str, dict[str, object]],
    timestamp: str,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    senses = _all_senses()
    source_index = _source_index()
    patten = _read_csv(config.RUNS_ROOT / "null_sensitivity_v1" / "candidate_sensitivity.csv")
    english = _read_csv(config.RUNS_ROOT / "eebo_english_null_v1" / "english_candidate_calibration.csv")
    quality = _read_csv(config.RUNS_ROOT / "eebo_source_quality_v1" / "source_quality_candidate_calibration.csv")
    welsh = _read_csv(config.RUNS_ROOT / "salesbury_welsh_null_v1" / "welsh_candidate_calibration.csv")
    greek = _read_csv(config.RUNS_ROOT / "stephanus_greek_null_v1" / "greek_candidate_calibration.csv")
    greek_baseline = _read_csv(config.RUNS_ROOT / "stephanus_greek_null_v1" / "greek_real_baseline.csv")
    with np.load(
        config.RUNS_ROOT / "stephanus_greek_null_v1" / "greek_null_maxima.npz",
        allow_pickle=False,
    ) as arrays:
        greek_maxima = arrays["best_similarity"].copy()
    greek_global = global_candidate_extremeness(
        "second_order_markov_null_v1",
        greek_baseline["best_edit_similarity"].to_numpy(),
        greek_baseline["word_length"].to_numpy(),
        greek_maxima,
        slot_specific=False,
    )
    greek_global_forms = set(
        greek_baseline.iloc[greek_global["real_minimum_slot_indices"]]["canonical_form"]
    )
    permutations = _read_csv(config.RUNS_ROOT / "higher_order_null_v1" / "exact_permutation_audit.csv")
    known = _read_csv(config.RUNS_ROOT / "multisource_exploratory_v1" / "known_before_analysis.csv")
    recurrence = _read_csv(config.RUNS_ROOT / "multisource_exploratory_v1" / "cross_source_recurrence.csv")
    observations: dict[tuple[str, str, str, str, str], dict[str, object]] = {}

    patten_fwer = patten["first_order_markov_null_v1_same_length_fwer"].astype(float) <= 0.05
    residual_a = patten["exact_match"].map(_boolean) & (patten["word_length"].astype(int) >= 5)
    residual_b = (patten["word_length"].astype(int) == 7) & (patten["best_edit_similarity"].astype(float) >= 0.80)
    patten_forms = set(patten.loc[patten_fwer | residual_a | residual_b, "canonical_form"])
    patten_forms |= set(permutations["canonical_form"].str.casefold()) | set(MOTIVATING_FORMS)
    seed_forms = set(patten_forms) | {"pragma", "pilzin"}

    patten_global = manifests["patten_sensitivity"]["global_candidate_extremeness"][-1]
    patten_global_indices = set(patten_global["real_minimum_slot_indices"])
    for index, source in patten.iterrows():
        canonical = str(source["canonical_form"])
        if canonical not in patten_forms:
            continue
        comparison = str(source["best_patten_form"])
        details = _source_details(source_index, canonical, "leme_patten_1575", comparison)
        row = _blank_observation(
            canonical=canonical,
            source_id="leme_patten_1575",
            comparison=comparison,
            native=str(details["external_native_form"]),
            senses=senses,
            details=details,
            calibration_id="first_order_markov_null_v1",
            calibration_hash=manifest_hashes["patten_sensitivity"],
            calibration_view="patten_unique_casefold_target_v0",
        )
        row.update(
            machine_edit_similarity=float(source["best_edit_similarity"]),
            machine_raw_edit_distance=int(source["edit_distance"]),
            machine_exact_match=_boolean(source["exact_match"]),
            machine_p_length=float(source["markov_length_tail_probability"]),
            machine_p_length_fwer=float(source["first_order_markov_null_v1_same_length_fwer"]),
            machine_global_candidate_p=(
                float(patten_global["global_min_tail_empirical_p"])
                if index in patten_global_indices else None
            ),
            machine_observed_before_source_null=True,
        )
        residuals = []
        if bool(residual_a.loc[index]):
            residuals.append("exact_match_count_length_ge_5")
            _add_rule(row, "patten_exact_match_length_ge_5")
        if bool(residual_b.loc[index]):
            residuals.append("count_length_7_similarity_ge_0_80")
            _add_rule(row, "patten_length_7_similarity_ge_0_80")
        if bool(patten_fwer.loc[index]):
            _add_rule(row, "source_same_length_fwer_le_0_05")
        if canonical in PATTEN_NOTABLE_FORMS:
            _add_rule(row, "patten_higher_order_preexisting_notable")
        if canonical in MOTIVATING_FORMS:
            _add_rule(row, "known_before_analysis_motivating_form")
        if canonical in EXPLICIT_NEGATIVE_FORMS and float(row["machine_p_length_fwer"]) > 0.20:
            _add_rule(row, "deterministic_negative_control")
        row["machine_patten_residual_memberships_json"] = json.dumps(residuals)
        observations[(canonical, "leme_patten_1575", comparison, "canonical", "base")] = row

    # Source-specific calibrated observations used for recurrence or controls.
    recurrence_by_form = {
        str(row["canonical_form"]): _as_json(row["matches_json"], {})
        for row in recurrence.to_dict("records")
    }
    required_by_source: dict[str, set[str]] = defaultdict(set)
    for canonical in seed_forms:
        matches = recurrence_by_form.get(canonical, {})
        for source_id in matches:
            required_by_source[source_id].add(canonical)
    required_by_source["eebo_tcp_pre1584_english"] |= set(MOTIVATING_FORMS) | {"artabas", "pragma", "pilzin", "christeos"}
    required_by_source["leme_salesbury_1547"] |= set(MOTIVATING_FORMS) | {"pilzin"}
    required_by_source["stephanus_tr_1550_greek"] |= set(MOTIVATING_FORMS) | {"christeos", "pragma"}

    def add_calibrated(
        data: pd.DataFrame,
        source_id: str,
        form_column: str,
        native_column: str | None,
        similarity_column: str,
        distance_column: str,
        p_column: str,
        fwer_column: str,
        status_column: str,
        manifest_name: str,
        view: str,
    ) -> None:
        for source in data.to_dict("records"):
            canonical = str(source["canonical_form"])
            if canonical not in required_by_source[source_id]:
                continue
            comparison = str(source[form_column])
            details = _source_details(source_index, canonical, source_id, comparison)
            native = str(source[native_column]) if native_column else str(details["external_native_form"])
            row = _blank_observation(
                canonical=canonical,
                source_id=source_id,
                comparison=comparison,
                native=native,
                senses=senses,
                details=details,
                calibration_id="second_order_markov_null_v1",
                calibration_hash=manifest_hashes[manifest_name],
                calibration_view=view,
            )
            row.update(
                machine_edit_similarity=float(source[similarity_column]),
                machine_raw_edit_distance=int(float(source[distance_column])),
                machine_exact_match=_boolean(source.get("exact_match", source.get("full_exact", False))),
                machine_p_length=float(source[p_column]),
                machine_p_length_fwer=float(source[fwer_column]),
                machine_observed_before_source_null=str(source.get(status_column, "")).startswith("observed_before"),
            )
            if source_id == "stephanus_tr_1550_greek" and canonical in greek_global_forms:
                row["machine_global_candidate_p"] = float(
                    greek_global["global_min_tail_empirical_p"]
                )
            if canonical in MOTIVATING_FORMS:
                _add_rule(row, "known_before_analysis_motivating_form")
            if canonical in EXPLICIT_NEGATIVE_FORMS and float(row["machine_p_length_fwer"]) > 0.20:
                _add_rule(row, "deterministic_negative_control")
            if float(row["machine_p_length_fwer"]) <= 0.05:
                _add_rule(row, "source_same_length_fwer_le_0_05")
            if canonical in recurrence_by_form:
                _add_rule(row, "frozen_cross_source_recurrence_context")
            key = (canonical, source_id, comparison, "canonical", view)
            observations.setdefault(key, row)

    add_calibrated(
        english, "eebo_tcp_pre1584_english", "best_english_form", None,
        "best_edit_similarity", "edit_distance", "length_conditioned_tail_probability",
        "same_length_fwer_probability", "status", "english_null", "eebo_full_frozen_v1",
    )
    add_calibrated(
        welsh, "leme_salesbury_1547", "best_welsh_form", None,
        "best_edit_similarity", "raw_edit_distance", "length_conditioned_tail_probability",
        "same_length_fwer_probability", "status", "welsh_null", "salesbury_frozen_milestone3",
    )
    add_calibrated(
        greek, "stephanus_tr_1550_greek", "best_greek_transliteration", "best_native_greek_form",
        "best_edit_similarity", "edit_distance", "length_conditioned_tail_probability",
        "same_length_fwer_probability", "candidate_status", "greek_null", "greek_orthographic_transliteration_v1",
    )

    # English source-quality view that independently crosses the frozen FWER rule.
    for source in quality.to_dict("records"):
        p_fwer = float(source["multidoc_same_length_fwer_probability"])
        if p_fwer > 0.05:
            continue
        canonical = str(source["canonical_form"])
        comparison = str(source["multidoc_best_form"])
        details = _source_details(source_index, canonical, "eebo_tcp_pre1584_english", comparison)
        row = _blank_observation(
            canonical=canonical,
            source_id="eebo_tcp_pre1584_english",
            comparison=comparison,
            native=str(details["external_native_form"]),
            senses=senses,
            details=details,
            calibration_id="second_order_markov_null_v1",
            calibration_hash=manifest_hashes["english_quality"],
            calibration_view="eebo_clean_multidoc_v1",
        )
        row.update(
            machine_edit_similarity=float(source["multidoc_best_similarity"]),
            machine_raw_edit_distance=1,
            machine_exact_match=_boolean(source["multidoc_exact"]),
            machine_p_length=float(source["multidoc_length_tail_probability"]),
            machine_p_length_fwer=p_fwer,
            machine_observed_before_source_null=True,
            machine_source_quality_json=json.dumps({
                "category": source["multidoc_source_quality_category"],
                "clean_document_frequency": source["multidoc_clean_document_frequency"],
            }, sort_keys=True),
        )
        _add_rule(row, "source_same_length_fwer_le_0_05")
        observations[(canonical, "eebo_tcp_pre1584_english", comparison, "canonical", "eebo_clean_multidoc_v1")] = row

    # Frozen Latin/Hebrew recurrence and motivating rows are context only.
    known_canonical = known[known["experiment_arm"] == "canonical_only"]
    for source in known_canonical.to_dict("records"):
        source_id = str(source["source_id"])
        if source_id not in {"vulgate_latin_proxy_v1", "oshb_hebrew_proxy_v1"}:
            continue
        canonical = str(source["canonical_form"])
        comparison = str(source["external_comparison_form"])
        details = _source_details(source_index, canonical, source_id, comparison)
        row = _blank_observation(
            canonical=canonical, source_id=source_id, comparison=comparison,
            native=str(details["external_native_form"]), senses=senses, details=details,
            calibration_id="", calibration_hash=manifest_hashes["multisource"],
            calibration_view="uncalibrated_multisource_context",
        )
        row.update(
            machine_edit_similarity=float(source["edit_similarity"]),
            machine_raw_edit_distance=int(float(source["raw_edit_distance"])),
            machine_exact_match=_boolean(source["exact_match"]),
            machine_observed_before_source_null=False,
        )
        _add_rule(row, "known_before_analysis_motivating_form")
        observations[(canonical, source_id, comparison, "canonical", "context")] = row

    # Additional Latin recurrence for selected non-motivating forms.
    for canonical in seed_forms:
        for source_id, value in recurrence_by_form.get(canonical, {}).items():
            if source_id not in {"vulgate_latin_proxy_v1", "oshb_hebrew_proxy_v1"}:
                continue
            comparison, similarity = value
            key = (canonical, source_id, str(comparison), "canonical", "context")
            if key in observations:
                continue
            details = _source_details(source_index, canonical, source_id, str(comparison))
            row = _blank_observation(
                canonical=canonical, source_id=source_id, comparison=str(comparison),
                native=str(details["external_native_form"]), senses=senses, details=details,
                calibration_id="", calibration_hash=manifest_hashes["multisource"],
                calibration_view="uncalibrated_multisource_context",
            )
            row.update(machine_edit_similarity=float(similarity))
            _add_rule(row, "frozen_cross_source_recurrence_context")
            observations[key] = row

    # Motivating established PRG representation: two source-quality-distinct forms.
    variants = _read_csv(
        config.RUNS_ROOT / "multisource_exploratory_v1" /
        "eebo_tcp_pre1584_english_variant_candidates.csv.gz"
    )
    quality_types = _read_csv(
        config.RUNS_ROOT / "eebo_source_quality_v1" / "eebo_type_quality_summary.csv.gz"
    ).set_index("comparison_form")
    for comparison in ("purg", "purge"):
        source = variants[
            (variants["canonical_form"] == "prg")
            & (variants["representation_form"] == "purg")
            & (variants["external_comparison_form"] == comparison)
        ].iloc[0]
        details = _source_details(source_index, "prg", "eebo_tcp_pre1584_english", comparison)
        row = _blank_observation(
            canonical="prg", source_id="eebo_tcp_pre1584_english",
            comparison=comparison, native=str(details["external_native_form"]),
            senses=senses, details=details, calibration_id="",
            calibration_hash=manifest_hashes["multisource"],
            calibration_view="uncalibrated_established_variant_one_step",
            representation_form="purg", representation_type="established_variant_one_step",
        )
        row.update(
            representation_provenance_json=source["derivations_json"],
            machine_edit_similarity=float(source["edit_similarity"]),
            machine_raw_edit_distance=int(float(source["raw_edit_distance"])),
            machine_exact_match=_boolean(source["exact_match"]),
            machine_known_before_analysis=True,
            machine_observed_before_source_null=False,
            machine_source_quality_json=json.dumps(
                quality_types.loc[comparison].to_dict(), sort_keys=True, default=str
            ),
        )
        _add_rule(row, "uncalibrated_variant_observation")
        _add_rule(row, "known_before_analysis_motivating_form")
        observations[("prg", "eebo_tcp_pre1584_english", comparison, "variant", "context")] = row

    # Remove context-only calibrated rows that carry no actual inclusion reason.
    filtered = [
        row for row in observations.values()
        if _as_json(row["machine_inclusion_rules_json"], [])
    ]
    for row in filtered:
        rules = set(_as_json(row["machine_inclusion_rules_json"], []))
        if "source_same_length_fwer_le_0_05" in rules:
            row["machine_queue_tier"] = 1
        elif _as_json(row["machine_patten_residual_memberships_json"], []):
            row["machine_queue_tier"] = 2
        elif row["machine_known_before_analysis"]:
            row["machine_queue_tier"] = 3
        elif "deterministic_negative_control" in rules:
            row["machine_queue_tier"] = 4
        row.update(_review_observation(row, timestamp))
    metadata = {
        "patten_seed_forms": sorted(patten_forms),
        "seed_forms": sorted(seed_forms),
        "patten_residual_form_count": int((residual_a | residual_b).sum()),
        "candidate_level_fwer_form_count": len({
            row["enochian_form"] for row in filtered
            if _number(row["machine_p_length_fwer"]) is not None
            and float(row["machine_p_length_fwer"]) <= 0.05
        }),
        "greek_global_candidate_extremeness": greek_global,
    }
    return filtered, metadata


def _assign_families(
    observations: list[dict[str, object]],
) -> tuple[list[TransmissionFamily], list[dict[str, object]]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    specs: dict[str, tuple[str, str, str]] = {}
    for row in observations:
        label, display, family_type, basis = _family_spec(
            str(row["enochian_form"]),
            str(row["external_comparison_form"]),
            str(row["representation_type"]),
        )
        family_id = (
            f"transmission_family:{label}"
            if family_type != "uncertain"
            else _stable_id(
                "transmission_family",
                row["enochian_form"], row["source_id"],
                row["external_comparison_form"], row["comparison_view_id"],
            )
        )
        row["transmission_family_id"] = family_id
        groups[family_id].append(row)
        specs[family_id] = (display, family_type, basis)
    families = []
    for family_id, members in sorted(groups.items()):
        display, family_type, basis = specs[family_id]
        sources = sorted({str(row["source_id"]) for row in members})
        languages = sorted({SOURCE_LANGUAGES[source] for source in sources})
        shared = len(sources) > 1
        independence = (
            "likely_dependent" if family_type == "possible_related_family"
            else "same_transmission_family" if shared
            else "independent_source_not_established"
        )
        for row in members:
            row["independence_status"] = independence
        families.append(
            TransmissionFamily(
                family_id=family_id,
                canonical_family_label=display,
                family_type=family_type,
                member_observation_ids=tuple(sorted(str(row["candidate_observation_id"]) for row in members)),
                source_languages=tuple(languages),
                historical_basis=basis,
                independence_notes=(
                    "Multiple source observations are not treated as independent."
                    if shared else "No independent second source is established."
                ),
                review_status="shared_transmission_family" if shared else "insufficient_evidence",
            )
        )
    return families, observations


def _sort_observations(observations: list[dict[str, object]]) -> list[dict[str, object]]:
    def key(row: dict[str, object]) -> tuple[object, ...]:
        fwer = _number(row["machine_p_length_fwer"])
        similarity = _number(row["machine_edit_similarity"])
        return (
            int(row["machine_queue_tier"]),
            fwer if fwer is not None else float("inf"),
            -(similarity if similarity is not None else -1),
            row["enochian_form"], row["source_id"],
            row["external_comparison_form"], row["candidate_observation_id"],
        )
    return sorted(observations, key=key)


def _preserve_review_history(
    observations: list[dict[str, object]], previous_path: Path
) -> None:
    if not previous_path.exists():
        return
    previous = {
        str(row["candidate_observation_id"]): row
        for row in _read_csv(previous_path).to_dict("records")
    }
    for row in observations:
        old = previous.get(str(row["candidate_observation_id"]))
        if not old:
            continue
        history = list(_as_json(old.get("review_history_json"), []))
        current = _as_json(row["review_history_json"], [])[0]
        comparable = ("review_status", "review_reason", "review_version", "reviewer")
        if history and all(history[-1].get(key) == current.get(key) for key in comparable):
            row["review_timestamp"] = history[-1]["review_timestamp"]
        else:
            history.append(current)
        row["review_history_json"] = json.dumps(history, sort_keys=True)


def _derived_tables(
    observations: list[dict[str, object]],
    families: list[TransmissionFamily],
) -> dict[str, list[dict[str, object]]]:
    family_by_id = {family.family_id: family for family in families}
    followup = [
        row for row in observations
        if (_number(row["machine_p_length_fwer"]) is not None
            and float(row["machine_p_length_fwer"]) <= 0.05)
        or bool(_as_json(row["machine_patten_residual_memberships_json"], []))
    ]
    demoted = [
        {
            **row,
            "why_initially_interesting": (
                "Exact or near-exact frozen exploratory match highlighted before calibration."
            ),
            "demotion_reason": (
                "Same-length familywise calibration is ordinary or the source form is representation-sensitive."
            ),
            "current_status": "routine_formal_match",
        }
        for row in observations
        if row["enochian_form"] in EXPLICIT_NEGATIVE_FORMS
        and str(row["representation_type"]) == "canonical"
        and (_number(row["machine_p_length_fwer"]) or 1) > 0.20
    ]
    by_enochian: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in observations:
        by_enochian[str(row["enochian_form"])].append(row)
    summaries = []
    recurrence_rows = []
    matrix_rows = []
    queue_rows = []
    for canonical, rows in sorted(by_enochian.items()):
        calibrated = [row for row in rows if row["machine_calibration_id"]]
        fwers = [float(row["machine_p_length_fwer"]) for row in calibrated if _number(row["machine_p_length_fwer"]) is not None]
        extreme = [row for row in calibrated if _number(row["machine_p_length_fwer"]) is not None and float(row["machine_p_length_fwer"]) <= 0.05]
        family_ids = sorted({str(row["transmission_family_id"]) for row in rows})
        sources = sorted({str(row["source_id"]) for row in rows})
        best = min(
            calibrated,
            key=lambda row: float(row["machine_p_length_fwer"])
            if _number(row["machine_p_length_fwer"]) is not None else float("inf"),
            default=None,
        )
        statuses = sorted({status for row in rows for status in _as_json(row["review_status_json"], [])})
        summaries.append({
            "enochian_form": canonical,
            "enochian_senses_json": rows[0]["enochian_senses_json"],
            "enochian_gloss_display": rows[0]["enochian_gloss_display"],
            "machine_observation_count": len(rows),
            "machine_distinct_source_count": len(sources),
            "machine_distinct_transmission_family_count": len(family_ids),
            "machine_best_calibrated_source": best["source_id"] if best else "",
            "machine_minimum_p_length_fwer": min(fwers) if fwers else None,
            "machine_familywise_extreme_observation_count": len(extreme),
            "machine_known_before_analysis": canonical in MOTIVATING_FORMS,
            "review_overall_status_json": json.dumps(statuses),
            "review_summary": (
                f"{len(rows)} observations across {len(sources)} sources collapse to "
                f"{len(family_ids)} external families; {len(extreme)} familywise-extreme observations."
            ),
        })
        recurrence_rows.append({
            "enochian_form": canonical,
            "machine_source_observation_count": len(rows),
            "machine_source_recurrence_count": len(sources),
            "machine_family_recurrence_count": len(family_ids),
            "machine_calibrated_extreme_observation_count": len(extreme),
            "machine_family_ids_json": json.dumps(family_ids),
            "review_collapse_note": (
                "Source recurrence collapses under shared transmission review."
                if len(sources) > len(family_ids) else "No source-count collapse established."
            ),
        })
        matrix = {"enochian_form": canonical, "enochian_gloss_display": rows[0]["enochian_gloss_display"]}
        for source_id, column in SOURCE_COLUMNS.items():
            source_rows = [row for row in rows if row["source_id"] == source_id and row["representation_type"] == "canonical"]
            if source_rows:
                chosen = min(source_rows, key=lambda row: int(row["machine_queue_tier"]))
                matrix[column] = (
                    f"{chosen['external_native_form']} / {chosen['external_comparison_form']} | "
                    f"edit={_number(chosen['machine_edit_similarity'])} | "
                    f"{chosen['machine_formal_evidence']} | {chosen['transmission_family_id']}"
                )
            else:
                matrix[column] = ""
        matrix_rows.append(matrix)
        priority_order = {"high": 0, "medium": 1, "low": 2, "none": 3}
        priority = min((str(row["review_historical_research_priority"]) for row in rows), key=priority_order.get)
        queue_rows.append({
            "enochian_form": canonical,
            "historical_research_priority": priority,
            "machine_minimum_p_length_fwer": min(fwers) if fwers else None,
            "machine_distinct_transmission_family_count": len(family_ids),
            "review_reason": next(
                row["review_reason"] for row in rows
                if row["review_historical_research_priority"] == priority
            ),
        })
    family_rows = [
        {
            "family_id": family.family_id,
            "canonical_family_label": family.canonical_family_label,
            "family_type": family.family_type,
            "member_observation_ids_json": json.dumps(family.member_observation_ids),
            "source_languages_json": json.dumps(family.source_languages),
            "member_observation_count": len(family.member_observation_ids),
            "historical_basis": family.historical_basis,
            "independence_notes": family.independence_notes,
            "review_status": family.review_status,
        }
        for family in families
    ]
    queue_rows.sort(key=lambda row: (
        {"high": 0, "medium": 1, "low": 2, "none": 3}[row["historical_research_priority"]],
        row["machine_minimum_p_length_fwer"] if row["machine_minimum_p_length_fwer"] is not None else float("inf"),
        row["enochian_form"],
    ))
    return {
        "calibrated_followup_set": _sort_observations(followup),
        "demoted_candidates": _sort_observations(demoted),
        "transmission_families": family_rows,
        "enochian_candidate_summary": summaries,
        "source_family_recurrence": recurrence_rows,
        "candidate_matrix": matrix_rows,
        "historical_followup_queue": queue_rows,
    }


def _recurrence_audit() -> dict[str, object]:
    data = _read_csv(config.RUNS_ROOT / "multisource_exploratory_v1" / "cross_source_recurrence.csv")
    obvious = {"nazarth", "christeos", "babalon", "salman", "isalman", "grsam", "abramg"}
    multiple = {"christeos"}
    present_obvious = set(data["canonical_form"]) & obvious
    present_multiple = set(data["canonical_form"]) & multiple
    return {
        "recurrent_enochian_forms_before_family_review": len(data),
        "represented_by_obvious_shared_transmission_families": len(present_obvious),
        "retaining_more_than_one_plausibly_distinct_family": len(present_multiple),
        "unresolved_recurrence_rows": len(data) - len(present_obvious | present_multiple),
        "obvious_family_forms": sorted(present_obvious),
        "multiple_family_forms": sorted(present_multiple),
        "method": "conservative named-family review; all unreviewed recurrence rows remain unresolved",
    }


def _lingrex_readiness(
    observations: list[dict[str, object]], families: list[TransmissionFamily]
) -> dict[str, object]:
    extreme = [
        row for row in observations
        if _number(row["machine_p_length_fwer"]) is not None
        and float(row["machine_p_length_fwer"]) <= 0.05
    ]
    phenomena = {(row["enochian_form"], row["transmission_family_id"]) for row in extreme}
    proper = {
        family.family_id for family in families
        if family.family_type in {"proper_name_transmission", "biblical_transmission"}
    }
    proper_count = sum(family_id in proper for _, family_id in phenomena)
    return {
        "assessment": "not_ready",
        "usable_familywise_extreme_observations": len(extreme),
        "usable_pairs_after_transmission_family_collapse": len(phenomena),
        "represented_enochian_forms": len({form for form, _ in phenomena}),
        "represented_external_families": len({family for _, family in phenomena}),
        "proper_name_or_biblical_family_pairs": proper_count,
        "recurring_correspondence_evidence": "not established by reviewed independent pairs",
        "train_heldout_assessment": (
            "A split would leave too few Enochian forms and external families for meaningful coverage."
        ),
        "reason": (
            "The familywise set collapses to a few isolated phenomena and is partly dominated by shared biblical/proper-name transmission."
        ),
        "recommended_path": "focused_historical_philological_investigation",
    }


def run_candidate_review(
    *,
    output_directory: Path | None = None,
    policy_path: Path | None = None,
    timestamp: str | None = None,
    git_commit: str | None = None,
) -> CandidateReviewArtifacts:
    """Build and persist review registries from frozen experiment artifacts."""

    reviewed_at = timestamp or datetime.now(UTC).isoformat()
    policy = policy_path or (
        config.PROJECT_ROOT / "investigations" / "lexical_echoes" /
        "candidate_review_policy_v1.md"
    )
    policy_hash = sha256_file(policy)[0]
    manifest_hashes, manifests = _manifest_hashes()
    observations, inclusion_metadata = _build_observations(
        manifest_hashes, manifests, reviewed_at
    )
    families, observations = _assign_families(observations)
    observations = _sort_observations(observations)
    if len({row["candidate_observation_id"] for row in observations}) != len(observations):
        raise RuntimeError("candidate observation IDs are not unique")
    output = output_directory or config.RUNS_ROOT / EXPERIMENT_ID
    _preserve_review_history(observations, output / "candidate_observations.csv")
    derived = _derived_tables(observations, families)
    recurrence_audit = _recurrence_audit()
    lingrex = _lingrex_readiness(observations, families)
    output.mkdir(parents=True, exist_ok=True)
    filenames = {
        "candidate_observations": "candidate_observations.csv",
        "transmission_families": "transmission_families.csv",
        "enochian_candidate_summary": "enochian_candidate_summary.csv",
        "calibrated_followup_set": "calibrated_followup_set.csv",
        "demoted_candidates": "demoted_candidates.csv",
        "source_family_recurrence": "source_family_recurrence.csv",
        "candidate_matrix": "candidate_matrix.csv",
        "historical_followup_queue": "historical_followup_queue.csv",
        "lingrex_readiness": "lingrex_readiness.json",
    }
    output_paths = {name: output / filename for name, filename in filenames.items()}
    payloads = {
        "candidate_observations": _csv_bytes(observations),
        "transmission_families": _csv_bytes(derived["transmission_families"]),
        "enochian_candidate_summary": _csv_bytes(derived["enochian_candidate_summary"]),
        "calibrated_followup_set": _csv_bytes(derived["calibrated_followup_set"]),
        "demoted_candidates": _csv_bytes(derived["demoted_candidates"]),
        "source_family_recurrence": _csv_bytes(derived["source_family_recurrence"]),
        "candidate_matrix": _csv_bytes(derived["candidate_matrix"]),
        "historical_followup_queue": _csv_bytes(derived["historical_followup_queue"]),
        "lingrex_readiness": manifest_bytes(lingrex),
    }
    output_hashes = {
        name: _atomic_write(output_paths[name], payload)
        for name, payload in payloads.items()
    }
    semantic_counts = pd.Series(
        [row["review_semantic_evidence"] for row in observations]
    ).value_counts().sort_index().to_dict()
    manifest: dict[str, object] = {
        "schema_version": 1,
        "experiment": EXPERIMENT_ID,
        "generated_at": reviewed_at,
        "git_commit": git_commit or _git_commit(),
        "review_schema_version": REVIEW_SCHEMA_VERSION,
        "review_policy_version": REVIEW_POLICY_VERSION,
        "review_policy_path": str(policy),
        "review_policy_sha256": policy_hash,
        "transmission_family_schema_version": TRANSMISSION_FAMILY_SCHEMA_VERSION,
        "reviewer": REVIEWER,
        "methodological_status": "frozen_evidence_synthesis_and_human_guided_review",
        "consumed_experiment_manifests": {
            name: {"path": str(_paths()[name]), "sha256": digest}
            for name, digest in manifest_hashes.items()
        },
        "candidate_inclusion_rules": [
            "source same-length FWER <= 0.05",
            "Patten exact length >= 5",
            "Patten length 7 and similarity >= 0.80",
            "Patten higher-order preexisting notable set",
            "known-before-analysis motivating forms",
            "deterministic negative controls",
            "uncalibrated PRG established-variant context",
        ],
        "negative_control_rule": (
            "explicit pre-null highlight with same-length FWER > .20; required controls PILZIN, BABALON, ARTABAS"
        ),
        "inclusion_metadata": inclusion_metadata,
        "counts": {
            "candidate_observations": len(observations),
            "distinct_enochian_forms": len({row["enochian_form"] for row in observations}),
            "distinct_sources": len({row["source_id"] for row in observations}),
            "transmission_families": len(families),
            "familywise_extreme_observations": sum(
                row["machine_formal_evidence"] == "familywise_extreme" for row in observations
            ),
            "known_before_analysis_observations": sum(
                bool(row["machine_known_before_analysis"]) for row in observations
            ),
            "known_before_analysis_forms": len({
                row["enochian_form"] for row in observations
                if bool(row["machine_known_before_analysis"])
            }),
            "calibrated_followup_observations": len(derived["calibrated_followup_set"]),
            "demoted_observations": len(derived["demoted_candidates"]),
        },
        "semantic_review_counts": semantic_counts,
        "cross_source_recurrence_audit": recurrence_audit,
        "lingrex_readiness": lingrex,
        "outputs": {
            name: {"path": str(output_paths[name]), "sha256": output_hashes[name]}
            for name in output_paths
        },
    }
    manifest_path = output / "review_manifest.json"
    manifest_hash = _atomic_write(manifest_path, manifest_bytes(manifest))
    return CandidateReviewArtifacts(manifest_path, output_paths, manifest_hash, manifest)


def load_candidate_review(
    manifest_path: Path | None = None,
) -> tuple[dict[str, object], dict[str, pd.DataFrame | dict[str, object]]]:
    path = manifest_path or config.RUNS_ROOT / EXPERIMENT_ID / "review_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("experiment") != EXPERIMENT_ID:
        raise ValueError(f"unexpected candidate-review manifest: {path}")
    outputs: dict[str, pd.DataFrame | dict[str, object]] = {}
    for name, item in manifest["outputs"].items():
        output = Path(item["path"])
        if sha256_file(output)[0] != item["sha256"]:
            raise ValueError(f"candidate-review checksum mismatch: {output}")
        outputs[name] = (
            json.loads(output.read_text(encoding="utf-8"))
            if output.suffix == ".json" else _read_csv(output)
        )
    return manifest, outputs


__all__ = [
    "CandidateReviewArtifacts",
    "EXPERIMENT_ID",
    "MOTIVATING_FORMS",
    "REVIEW_POLICY_VERSION",
    "TransmissionFamily",
    "load_candidate_review",
    "run_candidate_review",
]
