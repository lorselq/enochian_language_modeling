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
# # EEBO English source-quality sensitivity
#
# ## 1. Why this analysis exists
#
# Notebook 05 found a modest canonical Enochian resemblance excess against the
# complete frozen pre-1584 EEBO vocabulary. Some conspicuous target strings,
# however, arise from diplomatic or transcription phenomena (`purg∣eth`,
# `Londō`). This prospective sensitivity asks whether the two previously
# non-ordinary global endpoints survive source-internal quality restrictions.
# It does not alter the original target or candidate run and does not calibrate
# established Enochian variants.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from enochian_lm.lexical_echoes.eebo_quality import (
    CLEAN_TARGET_ID,
    EXPERIMENT_ID,
    FROZEN_CANDIDATES,
    FULL_TARGET_ID,
    MULTIDOC_TARGET_ID,
    load_source_quality_run,
)
from enochian_lm.lexical_echoes.english_null import load_english_null_run

pd.set_option("display.max_columns", 60)
pd.set_option("display.max_colwidth", 140)
pd.set_option("display.width", 260)

run = load_source_quality_run()
manifest = run.manifest
notebook05 = load_english_null_run()
global_summary = pd.read_csv(run.global_summary_path)
candidates = pd.read_csv(run.candidate_calibration_path)
paired = pd.read_csv(run.paired_deltas_path)
lengths = pd.read_csv(run.length_summary_path)
categories = pd.read_csv(run.category_summary_path)
types = pd.read_csv(run.type_summary_path, compression="gzip")
samples_path = Path(manifest["outputs"]["audit_samples"]["path"])
samples = pd.read_csv(samples_path)

assert manifest["experiment"] == EXPERIMENT_ID
assert manifest["quality_policy"]["frozen_before_scoring"]
assert manifest["generator"]["identical_to_notebook05"]
assert manifest["generator"]["child_seeds_verified"]
assert manifest["generator"]["collision_rejections_verified"]

print("Run:", run.manifest_path)
print("Policy SHA-256:", manifest["quality_policy"]["sha256"])
print("Notebook-05 manifest SHA-256:", manifest["frozen_inputs"]["notebook05_manifest_sha256"])

# %% [markdown]
# ## 2. Frozen notebook-05 result
#
# The full `latin_alphabetic_casefold_v1` target remains an immutable input.
# The two primary endpoints here are exactly those that were non-ordinary in
# notebook 05: mean nearest similarity and count at or above 0.80.

# %%
display(global_summary[
    (global_summary.target_id == FULL_TARGET_ID)
    & (global_summary.inference_role == "primary")
][[
    "statistic", "real_value", "null_mean", "null_percentile_2_5",
    "null_percentile_97_5", "empirical_probability",
]])

# %% [markdown]
# ## 3. Prospective policy boundary
#
# TCP markup, raw characters, token boundaries, document metadata, and
# occurrence/document frequency are the only classifier inputs. Enochian forms,
# meanings, scores, candidate ranks, motivating examples, and null outcomes are
# prohibited. The tracked policy was hashed before either restricted target was
# scored.

# %%
policy_path = Path(manifest["quality_policy"]["path"])
display(Markdown(policy_path.read_text(encoding="utf-8")))

# %% [markdown]
# ## 4. TCP transcription and diplomatic inventory
#
# The inventory below comes from the acquired 1,933-document TCP subset. `GAP`
# and `UNCLEAR` were already excluded at ingestion; occurrence classification
# additionally identifies line-break fragments, abbreviations/suspensions, and
# other transcription-affected material that remained in the frozen target.

# %%
inventory = categories[categories.kind.isin(["markup", "codepoint"])]
interesting = {
    "GAP", "UNCLEAR", "ABBR", "SUP", "LB", "PB", "MILESTONE", "ADD",
    "U+2223", "U+00A6", "U+0304", "U+00AF", "U+0301", "U+0332", "U+0308",
}
display(inventory[inventory.name.isin(interesting)].sort_values(["kind", "name"]))

# %% [markdown]
# ## 5. Deterministic classifier audit
#
# Fixed-seed reservoir examples were sampled from every quality class before any
# Enochian scoring. These examples audit the classifier, not lexical matches.

# %%
display(samples.groupby("quality_class", sort=False).head(8)[[
    "quality_class", "raw_source_span", "raw_token", "comparison_form",
    "tcp_id", "year", "locator", "reason_codes", "frozen_included",
]])
display(categories[categories.kind.isin([
    "occurrence_class", "frozen_occurrence_class", "reason", "type_exclusion"
])])

# %% [markdown]
# ## 6. Full and restricted targets
#
# `clean-attested` requires one ordinary occurrence. `clean-multidoc` requires
# ordinary occurrences in at least two TCP documents. Rare and singleton forms
# remain eligible for the primary clean target; rarity is not treated as error.

# %%
target_rows = pd.DataFrame([
    {"target_id": target_id, **values}
    for target_id, values in manifest["targets"].items()
])
display(target_rows)

fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(target_rows.target_id, target_rows.unique_forms, color=["#728da8", "#739d78", "#a98870"])
ax.set(ylabel="unique comparison forms", title="Prospectively defined EEBO target sizes")
ax.tick_params(axis="x", rotation=15)
plt.tight_layout()
plt.show()

length_table = pd.DataFrame({
    target_id: types.loc[mask, "comparison_form"].str.len().value_counts().sort_index()
    for target_id, mask in {
        FULL_TARGET_ID: pd.Series(True, index=types.index),
        CLEAN_TARGET_ID: types.included_clean_attested,
        MULTIDOC_TARGET_ID: types.included_clean_multidoc,
    }.items()
}).fillna(0).astype(int)
display(length_table)

# %% [markdown]
# ## 7. Identical Enochian null lexicons
#
# All three targets use the same 1,000 `second_order_markov_null_v1` lexicons,
# seed 93, and replicate indices 0–999. Child seeds and uniqueness-rejection
# counts were checked against notebook 05. The only experimental variable is
# the external target.

# %%
display(pd.Series(manifest["generator"], name="paired null design"))
display(pd.Series(manifest["structural_validation"], name="validation"))

# %% [markdown]
# ## 8. Primary global sensitivity
#
# Results for both frozen primary endpoints are shown for all three target
# definitions. Secondary thresholds remain diagnostics and are not promoted.

# %%
primary = global_summary[global_summary.inference_role == "primary"]
display(primary[[
    "target_id", "statistic", "real_value", "null_mean", "null_median",
    "null_standard_deviation", "null_percentile_2_5", "null_percentile_97_5",
    "empirical_probability",
]])

with np.load(notebook05.maxima_path, allow_pickle=False) as data:
    maxima = {FULL_TARGET_ID: data["best_similarity"].copy()}
with np.load(run.clean_maxima_path, allow_pickle=False) as data:
    maxima[CLEAN_TARGET_ID] = data["best_similarity"].copy()
with np.load(run.multidoc_maxima_path, allow_pickle=False) as data:
    maxima[MULTIDOC_TARGET_ID] = data["best_similarity"].copy()

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for column, target_id in enumerate((FULL_TARGET_ID, CLEAN_TARGET_ID, MULTIDOC_TARGET_ID)):
    mean_values = maxima[target_id].mean(axis=1)
    count_values = (maxima[target_id] >= 0.80).sum(axis=1)
    real_mean = float(primary[(primary.target_id == target_id) & (primary.statistic == "mean_nearest_similarity")].real_value.iloc[0])
    real_count = float(primary[(primary.target_id == target_id) & (primary.statistic == "tail_count_ge_0_80")].real_value.iloc[0])
    axes[0, column].hist(mean_values, bins=25, color="#7895b2")
    axes[0, column].axvline(real_mean, color="black", lw=2)
    axes[0, column].set(title=target_id, xlabel="mean nearest similarity")
    axes[1, column].hist(count_values, bins=25, color="#9a7bb0")
    axes[1, column].axvline(real_count, color="black", lw=2)
    axes[1, column].set(xlabel="count ≥ 0.80")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 9. Paired target-change analysis
#
# Positive deltas measure score/count lost by source restriction. The corrected
# empirical probability asks whether real Enochian loses at least this much more
# often than paired null lexicons. This is a predeclared secondary sensitivity,
# not a replacement primary test.

# %%
paired_summary = pd.DataFrame(manifest["paired_calibration"])
display(paired_summary[[
    "target_id", "statistic", "real_value", "null_mean",
    "null_percentile_2_5", "null_percentile_97_5", "empirical_probability",
]])

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
full_clean = paired[paired.change_id == f"{FULL_TARGET_ID}_to_{CLEAN_TARGET_ID}"]
for ax, statistic in zip(axes, ("delta_mean_best_similarity", "delta_count_ge_0_80"), strict=True):
    row = paired_summary[(paired_summary.target_id == f"{FULL_TARGET_ID}_to_{CLEAN_TARGET_ID}") & (paired_summary.statistic == statistic)].iloc[0]
    ax.hist(full_clean[statistic], bins=25, color="#aa8b70")
    ax.axvline(row.real_value, color="black", lw=2)
    ax.set(title="Full → clean-attested", xlabel=statistic)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 10. Length diagnostics
#
# Short words remain in every target. These strata describe where target
# cleaning changes accidental match opportunity; they are not new optimized
# endpoints.

# %%
display(lengths[[
    "target_id", "length", "word_count", "real_exact_match_count",
    "null_expected_exact_match_count", "real_count_ge_0_80",
    "null_expected_count_ge_0_80", "real_mean_nearest_similarity",
    "null_mean_nearest_similarity",
]])

# %% [markdown]
# ## 11. Candidate-level sensitivity
#
# Every canonical form is rescored. The table records whether its target
# survives unchanged, changes, loses score, or loses an exact match, alongside
# same-length descriptive and familywise calibration. Meanings and contexts are
# attached only after scoring.

# %%
candidates["full_to_clean_change"] = candidates.full_best_form != candidates.clean_best_form
candidates["clean_to_multidoc_change"] = candidates.clean_best_form != candidates.multidoc_best_form
algorithmic = candidates.sort_values(
    ["clean_length_tail_probability", "clean_best_similarity", "word_length"],
    ascending=[True, False, False],
).head(25)
display(algorithmic[[
    "canonical_form", "enochian_gloss_display", "word_length",
    "full_best_form", "full_best_similarity", "full_source_quality_category",
    "clean_best_form", "clean_best_similarity", "clean_length_tail_probability",
    "clean_same_length_fwer_probability", "multidoc_best_form",
    "multidoc_best_similarity", "multidoc_length_tail_probability",
]])

# %% [markdown]
# ## 12. `purg`, `purge`, and `londo`
#
# These are source-quality probes fixed after the policy. They validate how the
# prospective rules treat diplomatic fragments; they do not train the rules.
# Canonical `PRG` is shown, but derived `PURG` remains outside this null.

# %%
probes = types[types.comparison_form.isin([
    "purg", "purge", "londo", "madrid", "nazareth", "artabas", "christens", "luciferian"
])]
display(probes)

probe_candidates = candidates[candidates.canonical_form.str.upper().isin(["PRG", "LONDOH"])]
display(probe_candidates[[
    "canonical_form", "enochian_gloss_display", "full_best_form",
    "full_best_similarity", "full_source_quality_category", "clean_best_form",
    "clean_best_similarity", "multidoc_best_form", "multidoc_best_similarity",
    "clean_source_context",
]])

# %% [markdown]
# ## 13. Frozen pre-existing candidates
#
# These forms were observed before source-quality sensitivity. They cannot be
# reported as blind discoveries under this analysis.

# %%
frozen = candidates[candidates.canonical_form.str.upper().isin(FROZEN_CANDIDATES)].copy()
display(frozen[[
    "canonical_form", "enochian_gloss_display", "word_length",
    "full_best_form", "full_best_similarity", "full_source_quality_category",
    "full_clean_token_frequency", "full_clean_document_frequency",
    "clean_best_form", "clean_best_similarity", "clean_length_tail_probability",
    "clean_same_length_fwer_probability", "multidoc_best_form",
    "multidoc_best_similarity", "multidoc_length_tail_probability",
]])

fig, ax = plt.subplots(figsize=(11, 5))
positions = np.arange(len(frozen))
width = 0.25
for offset, (label, column) in enumerate((
    ("full", "full_best_similarity"),
    ("clean", "clean_best_similarity"),
    ("multidoc", "multidoc_best_similarity"),
)):
    ax.bar(positions + (offset - 1) * width, frozen[column], width, label=label)
ax.set_xticks(positions, frozen.canonical_form.str.upper())
ax.set_ylim(0, 1.05)
ax.set(ylabel="best edit similarity", title="Frozen candidate score movement")
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 14. Interpretation and limits
#
# The cells below report whether the two primary effects survive each frozen
# target. They do not establish borrowing or source use. Clean-attested removes
# only provenance-defined transcription phenomena; clean-multidoc separately
# tests dependence on vocabulary restricted to one surviving document.

# %%
def primary_result(target_id, statistic):
    return primary[(primary.target_id == target_id) & (primary.statistic == statistic)].iloc[0]

interpretation = []
for target_id in (CLEAN_TARGET_ID, MULTIDOC_TARGET_ID):
    mean_row = primary_result(target_id, "mean_nearest_similarity")
    count_row = primary_result(target_id, "tail_count_ge_0_80")
    interpretation.append(
        f"- **{target_id}**: mean p={mean_row.empirical_probability:.4f}; "
        f"count ≥0.80 p={count_row.empirical_probability:.4f}."
    )
display(Markdown("\n".join(interpretation)))

# %% [markdown]
# ## 15. Consequences and reproducibility
#
# The original multisource outputs remain unchanged. No frequency filter,
# substitution arm, LingPy/LingRex score, or Welsh experiment is introduced.
# The natural next step, unless this audit reveals a material unresolved English
# source problem, is the frozen Salesbury 1547 canonical null calibration.

# %%
display(pd.Series({
    "run manifest": str(run.manifest_path),
    "canonical snapshot": manifest["frozen_inputs"]["canonical_snapshot_sha256"],
    "full English snapshot": manifest["frozen_inputs"]["milestone3_english_snapshot_sha256"],
    "policy SHA-256": manifest["quality_policy"]["sha256"],
    "classifier version": manifest["quality_policy"]["classifier_version"],
    "generator": manifest["generator"]["model_id"],
    "generator version": manifest["generator"]["version"],
    "seed": manifest["generator"]["master_seed"],
    "replicates": manifest["generator"]["replicate_count"],
    "metric version": manifest["search"]["metric_version"],
    "clean target SHA-256": manifest["targets"][CLEAN_TARGET_ID]["sha256"],
    "multidoc target SHA-256": manifest["targets"][MULTIDOC_TARGET_ID]["sha256"],
    "runtime seconds": manifest["performance"]["total_runtime_seconds_excluding_quality_target_build"],
}, name="reproducibility"))
