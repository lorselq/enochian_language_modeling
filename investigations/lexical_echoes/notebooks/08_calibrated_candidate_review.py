# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Calibrated candidate review and transmission-family consolidation
#
# ## 1. Why synthesis is needed now
#
# Patten, EEBO English, Salesbury Welsh, and Stephanus Greek now have frozen,
# source-specific canonical calibrations. This notebook does **not** retrieve a
# new candidate, rerun a null, or create a universal echo score. It asks which
# already-observed formal matches merit follow-up after source-specific search
# opportunity is respected, and how many apparently recurrent matches remain
# after historically dependent transmission forms are consolidated.
#
# Formal measurement remains upstream. Dictionary senses, historical source
# text, semantic review, and family adjudication are attached afterward.

# %%
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from enochian_lm.lexical_echoes import config
from enochian_lm.lexical_echoes.acquisition import sha256_file
from enochian_lm.lexical_echoes.candidate_review import (
    EXPERIMENT_ID,
    load_candidate_review,
)

pd.set_option("display.max_columns", 60)
pd.set_option("display.max_colwidth", 180)
pd.set_option("display.width", 280)

manifest, outputs = load_candidate_review()
observations = outputs["candidate_observations"].copy()
families = outputs["transmission_families"].copy()
summaries = outputs["enochian_candidate_summary"].copy()
followup = outputs["calibrated_followup_set"].copy()
demoted = outputs["demoted_candidates"].copy()
recurrence = outputs["source_family_recurrence"].copy()
candidate_matrix = outputs["candidate_matrix"].copy()
historical_queue = outputs["historical_followup_queue"].copy()
lingrex = outputs["lingrex_readiness"]

numeric_columns = (
    "machine_edit_similarity", "machine_raw_edit_distance", "machine_p_length",
    "machine_p_length_fwer", "machine_global_candidate_p",
)
for frame in (observations, followup, demoted):
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
for frame in (observations, followup, demoted):
    frame["machine_known_before_analysis"] = (
        frame["machine_known_before_analysis"].astype(str).str.casefold() == "true"
    )

assert manifest["experiment"] == EXPERIMENT_ID
assert observations.candidate_observation_id.is_unique
assert set(observations.loc[observations.machine_known_before_analysis, "enochian_form"]) == {
    "prg", "madrid", "nazarth", "babalon", "londoh", "emna",
}
assert not observations.query("representation_type != 'canonical'").machine_calibration_id.any()

review_manifest_path = config.RUNS_ROOT / EXPERIMENT_ID / "review_manifest.json"
print("Review manifest:", review_manifest_path)
print("Manifest SHA-256:", sha256_file(review_manifest_path)[0])
print("Policy SHA-256:", manifest["review_policy_sha256"])
display(pd.Series(manifest["counts"], name="review registry"))

# %% [markdown]
# ## 2. Frozen calibrated experiments
#
# Every prior experiment is treated as immutable evidence. The table below is
# the exact manifest ledger consumed by the review run. Candidate probabilities
# come from those files; they are not silently recomputed with current code.
# The one optional Greek global minimum-tail diagnostic is deterministically
# reconstructed from the frozen Greek baseline and maxima, and its value agrees
# with notebook 07.

# %%
manifest_ledger = pd.DataFrame([
    {"experiment": name, **item}
    for name, item in manifest["consumed_experiment_manifests"].items()
])
manifest_ledger["current_sha256"] = manifest_ledger.path.map(
    lambda path: sha256_file(Path(path))[0]
)
manifest_ledger["verified"] = manifest_ledger.sha256 == manifest_ledger.current_sha256
assert manifest_ledger.verified.all()
display(manifest_ledger[["experiment", "path", "sha256", "verified"]])

# %% [markdown]
# ## 3. Candidate inclusion rules
#
# The tracked `candidate_review_policy_v1` was frozen before adjudication. The
# deterministic universe includes: source-specific same-length FWER ≤ .05;
# both frozen Patten residual sets; the Patten higher-order pre-existing notable
# set; all six motivating forms; and predetermined negative controls that were
# salient before calibration but later had FWER > .20. The established PRG
# representation is retained only as uncalibrated context.

# %%
display(pd.DataFrame({"frozen_inclusion_rule": manifest["candidate_inclusion_rules"]}))
print("Negative-control rule:", manifest["negative_control_rule"])
print("Included Enochian forms:", ", ".join(sorted(observations.enochian_form.unique())))

# %% [markdown]
# ## 4. Machine-generated review universe
#
# This is the formal-first view. It intentionally omits meanings and human
# review classifications. `null` means that a source did not compute that
# statistic; it is not replaced with a comparable-looking surrogate.

# %%
machine_columns = [
    "enochian_form", "source_id", "external_native_form",
    "external_comparison_form", "comparison_view_id", "machine_edit_similarity",
    "machine_raw_edit_distance", "machine_p_length", "machine_p_length_fwer",
    "machine_global_candidate_p", "machine_known_before_analysis",
    "machine_observed_before_source_null", "machine_inclusion_rules_json",
    "transmission_family_id",
]
display(observations[machine_columns].head(40))

# %% [markdown]
# ## 5. Formal evidence layer
#
# `familywise_extreme` means only source-specific same-length FWER ≤ .05.
# `descriptively_unusual_only` includes low uncorrected same-length tails and
# frozen Patten lexicon-level residual membership. Exact values remain visible;
# `.05` is an organizational threshold, not a metaphysical divide.

# %%
formal_counts = observations.machine_formal_evidence.value_counts().rename_axis(
    "formal_evidence"
).reset_index(name="observation_count")
display(formal_counts)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
formal_counts.plot.bar(x="formal_evidence", y="observation_count", ax=axes[0], legend=False)
survivors_by_source = (
    observations.query("machine_formal_evidence == 'familywise_extreme'")
    .source_id.value_counts().rename_axis("source").reset_index(name="observations")
)
survivors_by_source.plot.bar(x="source", y="observations", ax=axes[1], legend=False)
axes[0].set_title("Review observations by formal class")
axes[1].set_title("Familywise-extreme observations by source/view")
for axis in axes:
    axis.tick_params(axis="x", rotation=45)
plt.tight_layout()

# %% [markdown]
# ## 6. Transmission-family methodology
#
# One observation is one Enochian → external-form → view → source-calibration
# record. A family is a historically defensible shared external item. Nazareth
# spellings and Greek `χριστος` / Latinized Patten `Christvs` may consolidate;
# English `christens` remains a separate formal-neighbor family. Mere string
# resemblance never creates a family.

# %%
shared_families = families[families.member_observation_count > 1].sort_values(
    ["member_observation_count", "canonical_family_label"], ascending=[False, True]
)
display(shared_families[[
    "family_id", "canonical_family_label", "family_type",
    "member_observation_count", "source_languages_json", "historical_basis",
    "independence_notes", "review_status",
]])

collapse = pd.Series({
    "candidate observations": len(observations),
    "transmission families": len(families),
    "observations collapsed by family review": len(observations) - len(families),
})
display(collapse.to_frame("count"))

# %% [markdown]
# ## 7. Human-review methodology
#
# Human fields are categorical and provenance-bearing. All Enochian senses are
# preserved as structured JSON; source-authentic text or contexts are retained
# separately. Semantic/historical annotations cannot change score, rank,
# probability, inclusion rule, or formal class. Every decision includes policy
# version, reviewer, timestamp, reason, and append-only history.

# %%
review_schema = observations[[
    "candidate_observation_id", "machine_formal_evidence",
    "review_historical_evidence_json", "review_semantic_evidence",
    "review_status_json", "review_reason", "review_timestamp",
    "review_version", "reviewer", "review_history_json",
]].head(12)
display(review_schema)

# %% [markdown]
# ## 8. Calibrated follow-up set
#
# This table contains every source/view observation with same-length FWER ≤ .05
# plus every member of the two frozen Patten residual sets. It is a follow-up
# queue, **not** a set of proven lexical echoes.

# %%
survivor_columns = [
    "enochian_form", "enochian_gloss_display", "source_id",
    "external_native_form", "external_comparison_form",
    "machine_edit_similarity", "machine_p_length", "machine_p_length_fwer",
    "machine_global_candidate_p", "machine_formal_evidence",
    "transmission_family_id", "machine_known_before_analysis",
    "review_semantic_evidence", "review_status_json",
]
display(followup[survivor_columns])

# %% [markdown]
# ## 9. Demoted comparison cases
#
# Attractive spelling alone did not survive source-specific calibration. The
# deterministic registry retains all relevant demoted observations; the compact
# table selects the required source/form instances without semantic cherry-picking.

# %%
demoted_keys = {
    ("pilzin", "leme_salesbury_1547", "pildin"),
    ("babalon", "leme_patten_1575", "babylon"),
    ("artabas", "eebo_tcp_pre1584_english", "artabas"),
}
demoted_compact = demoted[
    demoted.apply(
        lambda row: (
            row.enochian_form, row.source_id, row.external_comparison_form
        ) in demoted_keys,
        axis=1,
    )
]
display(demoted_compact[[
    "enochian_form", "enochian_gloss_display", "source_id",
    "external_native_form", "external_comparison_form",
    "machine_edit_similarity", "machine_p_length", "machine_p_length_fwer",
    "why_initially_interesting", "demotion_reason", "current_status",
]])

# %% [markdown]
# ## 10–12. NAZARTH, CHRISTEOS, and PRAGMA
#
# The helper below displays all dictionary senses first, then each already-frozen
# observation and its exact statistical/source provenance. Long source material
# is shown after the compact table; no generated definition is inserted.

# %%
def show_review(form: str) -> None:
    rows = observations[observations.enochian_form == form].copy()
    if rows.empty:
        raise KeyError(form)
    display(Markdown(f"### {form.upper()}"))
    display(Markdown(f"**All canonical senses:** {rows.iloc[0].enochian_gloss_display}"))
    display(rows[[
        "source_id", "external_native_form", "external_comparison_form",
        "comparison_view_id", "external_locator", "machine_edit_similarity",
        "machine_p_length", "machine_p_length_fwer", "machine_global_candidate_p",
        "machine_formal_evidence", "transmission_family_id",
        "review_semantic_evidence", "review_status_json",
    ]])
    for row in rows.itertuples():
        evidence = str(row.external_source_evidence).strip()
        if evidence:
            display(Markdown(
                f"**{row.source_id} — `{row.external_native_form}` source evidence**\n\n{evidence}"
            ))

show_review("nazarth")

# %%
show_review("christeos")
display(Markdown(
    "`χριστος`/`Christvs` belong to the same transmitted Christos/Christus "
    "family. English `christens` is retained as a separate formal neighbor. "
    "Their probabilities are source-specific and are never combined."
))

# %%
show_review("pragma")
display(Markdown(
    "The exact orthographic match does not establish semantic or historical "
    "derivation. The frozen source provides Greek contexts but no review-layer "
    "lexical definition, so the semantic classification remains insufficient."
))

# %% [markdown]
# ## 13. Patten residual candidates
#
# All contributors to the two frozen higher-order Patten endpoints appear—not
# just famous forms. The higher-order experiment calibrated those lexicon-level
# counts; the candidate-level FWER below remains the completed first-order
# candidate calibration and must be read separately.

# %%
patten_residual = observations[
    observations.machine_patten_residual_memberships_json != "[]"
].sort_values(["enochian_length", "enochian_form"])
display(patten_residual[[
    "enochian_form", "enochian_gloss_display", "external_native_form",
    "external_source_evidence", "machine_edit_similarity", "machine_exact_match",
    "machine_p_length", "machine_p_length_fwer",
    "machine_patten_residual_memberships_json", "machine_known_before_analysis",
    "review_semantic_evidence", "review_status_json",
]])

# %% [markdown]
# ## 14–15. Cross-source transmission and source recurrence versus family recurrence
#
# Within this review registry, source counts often shrink after family
# consolidation. The broader Milestone 3 recurrence audit is intentionally more
# conservative: only obvious named families are adjudicated; 185 recurrence rows
# remain unresolved rather than being grouped by string similarity.

# %%
display(recurrence.sort_values(
    ["machine_source_recurrence_count", "machine_family_recurrence_count"],
    ascending=False,
))
display(pd.Series(manifest["cross_source_recurrence_audit"], name="Milestone 3 recurrence audit"))

fig, axis = plt.subplots(figsize=(7, 5))
axis.scatter(
    recurrence.machine_source_recurrence_count,
    recurrence.machine_family_recurrence_count,
    alpha=.75,
)
limit = max(recurrence.machine_source_recurrence_count.max(), 1)
axis.plot([0, limit], [0, limit], linestyle="--", color="grey")
axis.set(
    xlabel="Distinct source arms",
    ylabel="Distinct reviewed transmission families",
    title="Source recurrence versus family recurrence",
)
for row in recurrence.itertuples():
    if row.machine_source_recurrence_count > row.machine_family_recurrence_count:
        axis.annotate(row.enochian_form.upper(), (
            row.machine_source_recurrence_count,
            row.machine_family_recurrence_count,
        ), fontsize=8)
plt.tight_layout()

# %% [markdown]
# ## 16. Semantic review
#
# Counts below are observations, not significance tests. A form may contribute
# several observations. No observation was assigned `clear_semantic_parallel`;
# that zero is retained rather than relaxing the category. Strong formal evidence
# and semantic difference coexist for CHRISTEOS and NAZARTH.

# %%
semantic_order = [
    "clear_semantic_parallel", "possible_semantic_parallel", "semantic_difference",
    "no_interpretable_parallel", "insufficient_source_evidence",
]
semantic_counts = observations.review_semantic_evidence.value_counts().reindex(
    semantic_order, fill_value=0
)
display(semantic_counts.to_frame("observation_count"))

formal_semantic = pd.crosstab(
    observations.machine_formal_evidence,
    observations.review_semantic_evidence,
).reindex(columns=semantic_order, fill_value=0)
display(formal_semantic)
formal_semantic.plot.bar(stacked=True, figsize=(9, 5), title="Formal class and semantic review remain separate")
plt.ylabel("Candidate observations")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()

# %% [markdown]
# ## 17. Historical-evidence review
#
# Source role, exposure uncertainty, and shared transmission are independent
# annotations. A period source is not evidence that Dee or Kelley used it.

# %%
historical_counts = Counter(
    item
    for encoded in observations.review_historical_evidence_json
    for item in json.loads(encoded)
)
display(pd.Series(historical_counts, name="observation_count").sort_values(ascending=False))
display(historical_queue)

# %% [markdown]
# ## 18. Uncalibrated variant and contextual observations
#
# Latin/Hebrew recurrence can clarify a transmission family but cannot promote
# formal evidence. The PRG → PURG arm remains a motivating, established
# one-step representation with no substitution-aware null. Both `purg` and
# `purge` retained clean EEBO attestations in the source-quality run; `purg`
# also had line-break-affected occurrences. Neither is calibrated here.

# %%
uncalibrated = observations[observations.machine_formal_evidence == "uncalibrated"]
display(uncalibrated[[
    "enochian_form", "enochian_gloss_display", "representation_form",
    "representation_type", "representation_provenance_json", "source_id",
    "external_native_form", "external_comparison_form", "machine_edit_similarity",
    "machine_source_quality_json", "machine_inclusion_rules_json",
    "review_status_json",
]])

# %% [markdown]
# ## 19. Candidate matrix
#
# Empty cells mean that no observation entered this frozen review universe; they
# are not evidence that the source was absent or unsearched. Cell probabilities
# retain their source-specific meaning.

# %%
display(candidate_matrix)

# %% [markdown]
# ## 20. LingRex readiness assessment
#
# Familywise calibration leaves five source/view observations. After collapsing
# the Christos/Christus duplication, they represent four Enochian–external-family
# phenomena across only three Enochian forms. Two phenomena are biblical/proper-
# name transmission. No recurring segment correspondence has been established,
# and a train/held-out split would leave no meaningful coverage. LingRex is
# therefore not justified at this point.

# %%
display(pd.Series(lingrex, name="LingRex readiness"))

# %% [markdown]
# ## 21. Remaining research priorities
#
# The highest-information next step is focused historical/philological work on
# the small surviving set—especially source exposure, the PRAGMA lexical history,
# and transmission dependence—rather than fitting a correspondence model to four
# collapsed phenomena. Additional source/null expansion or a substitution-aware
# null can be reconsidered after this focused review.

# %%
display(historical_queue)

# %% [markdown]
# ## 22. Reproducibility
#
# The registry stores stable observation/family IDs, structured senses, source
# manifest hashes, review histories, all policy/schema versions, and hashes for
# every output. Rebuilding uses only frozen artifacts plus the tracked policy.
# No Latin/Hebrew calibration, substitution-aware null, LingRex run, or new
# retrieval was performed.

# %%
output_audit = pd.DataFrame([
    {"output": name, **item, "current_sha256": sha256_file(Path(item["path"]))[0]}
    for name, item in manifest["outputs"].items()
])
output_audit["verified"] = output_audit.sha256 == output_audit.current_sha256
assert output_audit.verified.all()
display(output_audit[["output", "path", "sha256", "verified"]])
display(pd.Series({
    "review schema": manifest["review_schema_version"],
    "review policy": manifest["review_policy_version"],
    "transmission-family schema": manifest["transmission_family_schema_version"],
    "reviewer": manifest["reviewer"],
    "git commit": manifest["git_commit"],
    "generated at": manifest["generated_at"],
}, name="review provenance"))
