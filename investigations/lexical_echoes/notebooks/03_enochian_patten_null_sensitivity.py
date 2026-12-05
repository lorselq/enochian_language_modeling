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
# # Enochian–Patten null sensitivity suite
#
# ## 1. Research question
#
# The first calibration found that canonical Enochian had a stronger formal
# resemblance landscape against Patten than globally shuffled letter soup on
# several—but not all—frozen statistics. This notebook asks whether that excess
# remains when three complementary nulls preserve more internal Enochian
# orthographic structure.
#
# This is a sensitivity analysis of the same historical source, canonical forms,
# unique Patten casefold strings, and normalized Levenshtein score. It does not
# use substitutions, meanings, context, other metrics, or another corpus. Its
# results concern robustness against specified random models, not borrowing,
# construction, cognacy, etymology, or historical source use.

# %%
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from enochian_lm.lexical_echoes.discovery import casefold_view, load_default_populations
from enochian_lm.lexical_echoes.inspection import (
    format_enochian_gloss,
    load_default_patten_evidence_index,
    truncate_display,
)
from enochian_lm.lexical_echoes.null_calibration import (
    generate_synthetic_lexicon,
    load_null_run,
)
from enochian_lm.lexical_echoes.null_sensitivity import (
    MARKOV_MODEL,
    POSITION_MODEL,
    REPAIR_SENSITIVITY_MODEL,
    WITHIN_WORD_MODEL,
    fit_first_order_markov,
    generate_first_order_markov,
    generate_length_position_shuffle,
    generate_within_word_permutation,
    load_sensitivity_run,
)

pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 110)
pd.set_option("display.width", 240)

MODEL_LABELS = {
    "canonical_unigram_null_v0": "global unigram v0",
    WITHIN_WORD_MODEL: "within-word permutation",
    POSITION_MODEL: "length-position shuffle",
    MARKOV_MODEL: "first-order Markov",
}

sensitivity = load_sensitivity_run()
manifest = sensitivity.manifest
null_v0 = load_null_run()
canonical, external = load_default_populations()
patten_evidence = load_default_patten_evidence_index(external.lexemes)
candidate_sensitivity = pd.read_csv(sensitivity.candidate_path)
global_summary = pd.read_csv(sensitivity.global_summary_path)
structural = pd.read_csv(sensitivity.structural_diagnostics_path)
repair_associations = pd.read_csv(sensitivity.repair_associations_path)
real_baseline_v0 = pd.read_csv(null_v0.real_baseline_path)
canonical_forms = tuple(str(casefold_view(item.canonical_form).value) for item in canonical.entries)
word_lengths = np.asarray(tuple(map(len, canonical_forms)), dtype=np.int16)

print("Sensitivity manifest:", sensitivity.manifest_path)
print("Frozen null_v0 manifest:", null_v0.manifest_path)
print("Canonical words:", len(canonical_forms))
print("Unique Patten target:", manifest["datasets"]["patten_unique_target_count"])
print("Replicates per model:", manifest["replicates_per_model"])
print("Master seed:", manifest["master_seed"])

# %% [markdown]
# ## 2. Why null_v0 may be too permissive
#
# `canonical_unigram_null_v0` holds the lexicon's lengths and total character
# counts fixed but destroys all word-level ordering. Real Enochian could beat
# that null merely because it has ordinary word-like structure. The three new
# controls preserve different structures and are complementary rather than a
# universal strong-to-weak sequence.

# %%
preserve_destroy = pd.DataFrame(
    [
        ["word count", "exact", "exact", "exact", "exact"],
        ["length distribution", "exact", "exact", "exact", "exact"],
        ["global character counts", "exact", "exact", "exact", "model-derived"],
        ["per-word character multiset", "no", "exact", "no", "no"],
        ["length × position counts", "no", "no", "exact", "no"],
        ["bigram structure", "no", "no", "no", "modeled"],
        ["lexicon uniqueness", "enforced", "enforced", "enforced", "enforced"],
        ["semantics", "no", "no", "no", "no"],
    ],
    columns=["Property", "null_v0", "within-word", "position", "Markov"],
).set_index("Property")
display(preserve_destroy)

# %% [markdown]
# ## 3. Frozen real baseline and frozen null_v0
#
# The sensitivity run checksum-verifies and loads the completed v0 files; it
# does not regenerate them. The real baseline is recomputed against the same
# unique target, and its slot order and scores must exactly recover notebook 02.

# %%
recovery = candidate_sensitivity.merge(
    real_baseline_v0[["canonical_form", "best_edit_similarity"]],
    on="canonical_form",
    suffixes=("_sensitivity", "_v0"),
)
recovery["absolute_delta"] = (
    recovery.best_edit_similarity_sensitivity - recovery.best_edit_similarity_v0
).abs()
print("Recovered slots:", len(recovery))
print("Score differences > 1e-12:", int((recovery.absolute_delta > 1e-12).sum()))
print("Maximum score delta:", recovery.absolute_delta.max())
print("Frozen null_v0 regenerated:", manifest["frozen_null_v0"]["regenerated"])
display(pd.Series(manifest["real_statistics"], name="Fixed real value").to_frame())

# %% [markdown]
# ## 4. Null definitions
#
# - **Within-word permutation:** each slot keeps exactly its own character
#   multiset. Distinct multiset permutations are sampled uniformly, without
#   replacement inside anagram groups. It asks whether actual within-word order
#   is unusually Patten-like.
# - **Length-position shuffle:** each position column is shuffled only among
#   words of the same length. Duplicate rows are repaired by swaps in one such
#   column. It asks whether cross-position associations explain the result after
#   exact positional counts are held fixed.
# - **First-order Markov:** an unsmoothed START/END transition model fitted only
#   to canonical Enochian is sampled exactly conditional on each required word
#   length. Duplicate forms are resampled within that length. It asks whether
#   observed adjacent-character behavior explains the result.

# %%
definitions = manifest["model_definitions"]
display(pd.DataFrame([
    {
        "Model": MODEL_LABELS.get(model, model),
        "Fixed": "; ".join(value["fixed"]),
        "Randomized": "; ".join(value.get("randomized", [])),
        "Uniqueness": value["uniqueness"],
    }
    for model, value in definitions.items()
    if model != REPAIR_SENSITIVITY_MODEL
]))

# %% [markdown]
# ## 5. Within-word permutation null
#
# Invariant forms and very small permutation spaces remain in the experiment.
# Identical-character-multiset slots are coordinated solely to keep the complete
# synthetic lexicon unique.

# %%
anagrams = definitions[WITHIN_WORD_MODEL]["diagnostics"]
display(pd.Series({key: value for key, value in anagrams.items() if key not in {
    "permutation_space_distribution", "multi_word_groups"
}}, name="Value").to_frame())
display(pd.DataFrame({
    "Canonical anagram group": [" / ".join(group) for group in anagrams["multi_word_groups"]]
}).head(30))

# %% [markdown]
# ## 6. Length-position shuffle null
#
# Length strata with a single possible column arrangement are retained rather
# than smoothed or pooled. Collision repair cannot change any length-position
# character count and never consults Patten.

# %%
display(pd.DataFrame(definitions[POSITION_MODEL]["strata"]))

# %% [markdown]
# ## 7. First-order Markov null
#
# The sampler includes explicit START and END states, uses observed maximum-
# likelihood transitions without smoothing, and conditions by dynamic
# programming on the requested length. Unsupported transitions remain
# impossible.

# %%
print("Boundary states:", definitions[MARKOV_MODEL]["boundary_states"])
print("Supported lengths:", definitions[MARKOV_MODEL]["supported_lengths"])
print("Smoothing:", definitions[MARKOV_MODEL]["smoothing"])
display(pd.DataFrame(
    definitions[MARKOV_MODEL]["transition_counts"],
    columns=["From", "To", "Observed count"],
).sort_values("Observed count", ascending=False).head(30))

# %% [markdown]
# ## 8. Generator validation and structural diagnostics
#
# Replicate 0 is regenerated through package APIs. The assertions below validate
# each model's defining constraints without consulting Patten. Fixed slot
# indices are shown for intuition; they were not selected for their match scores.

# %%
markov_model = fit_first_order_markov(canonical_forms)
examples = {
    "real canonical": canonical_forms,
    "null_v0": generate_synthetic_lexicon(canonical_forms, 0).forms,
    "within-word": generate_within_word_permutation(canonical_forms, 0).forms,
    "position": generate_length_position_shuffle(canonical_forms, 0).forms,
    "Markov": generate_first_order_markov(canonical_forms, markov_model, 0).forms,
}

def position_counts(forms):
    return Counter(
        (len(word), index, character)
        for word in forms
        for index, character in enumerate(word)
    )

validation = {
    "within-word slot multisets exact": all(
        sorted(real) == sorted(fake)
        for real, fake in zip(canonical_forms, examples["within-word"], strict=True)
    ),
    "within-word lexicon unique": len(set(examples["within-word"])) == len(canonical_forms),
    "position columns exact": position_counts(examples["position"]) == position_counts(canonical_forms),
    "position lexicon unique": len(set(examples["position"])) == len(canonical_forms),
    "Markov lengths exact": Counter(map(len, examples["Markov"])) == Counter(map(len, canonical_forms)),
    "Markov lexicon unique": len(set(examples["Markov"])) == len(canonical_forms),
}
display(pd.Series(validation, name="Replicate 0 validation").to_frame())
assert all(validation.values())
display(pd.DataFrame({label: values[:24] for label, values in examples.items()}))

# %%
structural_display = structural.copy()
structural_display["Model"] = structural_display.model_id.map(MODEL_LABELS)
display(structural_display.pivot(index="diagnostic", columns="Model", values="mean"))

# %% [markdown]
# Total variation confirms the claims: global characters are exact for the
# shuffling nulls; initial, final, and every length-position distribution are
# exact only for the position null; and the Markov null is closest on empirical
# bigrams while allowing model-derived marginal character counts.

# %% [markdown]
# ## 9. Runtime and reproducibility
#
# Every replicate performs 937 × 5,968 exact RapidFuzz searches and stores only
# per-word maxima. Seeds are derived independently from model ID, master seed,
# generator version, and replicate index, so execution order cannot couple the
# models.

# %%
performance = pd.DataFrame(manifest["performance"]).T
performance.index = performance.index.map(lambda value: MODEL_LABELS.get(value, "unigram repair sensitivity"))
display(performance[[
    "benchmark_replicates", "benchmark_total_seconds", "projected_1000_seconds",
    "full_generation_seconds", "full_matching_seconds", "full_runtime_seconds",
    "seconds_per_replicate", "exact_comparisons_per_replicate",
]])
display(pd.DataFrame(manifest["generator_summaries"]).T)

# %% [markdown]
# ## 10. Global sensitivity results
#
# Empirical probabilities are `(1 + # null >= real) / 1001`. The first eight
# rows are the frozen v0 statistics. The final two are explicitly labeled
# hypotheses observed after null_v0 and frozen before these new results.

# %%
global_table = global_summary.copy()
global_table["model"] = global_table.model_id.map(MODEL_LABELS)
comparison = global_table.pivot(
    index=["statistic", "real_value"],
    columns="model",
    values=["null_mean", "null_percentile_2_5", "null_percentile_97_5", "empirical_probability"],
)
display(comparison)

# %%
replicates = {
    MODEL_LABELS[WITHIN_WORD_MODEL]: pd.read_csv(sensitivity.replicate_paths[WITHIN_WORD_MODEL]),
    MODEL_LABELS[POSITION_MODEL]: pd.read_csv(sensitivity.replicate_paths[POSITION_MODEL]),
    MODEL_LABELS[MARKOV_MODEL]: pd.read_csv(sensitivity.replicate_paths[MARKOV_MODEL]),
}
v0_replicates = pd.read_csv(null_v0.replicate_summaries_path)
v0_replicates["exact_match_count_length_ge_5"] = np.count_nonzero(
    (null_v0.best_similarity == 1.0) & (word_lengths[None, :] >= 5), axis=1
)
v0_replicates["count_length_7_similarity_ge_0_80"] = np.count_nonzero(
    (null_v0.best_similarity >= 0.80) & (word_lengths[None, :] == 7), axis=1
)
replicates[MODEL_LABELS["canonical_unigram_null_v0"]] = v0_replicates

def plot_null_statistic(statistic, title):
    real = manifest["real_statistics"][statistic]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.7), sharey=True)
    for axis, (label, frame) in zip(axes, replicates.items(), strict=True):
        axis.hist(frame[statistic], bins=30, alpha=0.8)
        axis.axvline(real, color="crimson", linewidth=2, label="real")
        axis.set_title(label)
        axis.set_xlabel(statistic)
    axes[0].set_ylabel("replicates")
    axes[0].legend()
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()

plot_null_statistic("mean_nearest_similarity", "Global mean nearest-neighbor similarity")
plot_null_statistic("tail_count_ge_0_80", "Lexicon count with nearest score ≥ 0.80")
plot_null_statistic("exact_match_count_length_ge_5", "Exact matches of length ≥ 5")
plot_null_statistic("count_length_7_similarity_ge_0_80", "Length-7 forms with score ≥ 0.80")

# %% [markdown]
# The broad mean and 0.80-tail excess survives the within-word and positional
# controls, but weakens to empirical p ≈ 0.056 and 0.068 under the first-order
# Markov null. Median and exact-match count are ordinary under Markov. The two
# prior-derived longer-form statistics remain beyond or near the upper tails of
# every tested null, though the long-exact probability attenuates to ≈ 0.024.

# %% [markdown]
# ## 11. Survival-curve comparison
#
# These frozen-grid curves are descriptive; no new threshold is selected from
# them.

# %%
fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
for axis, model in zip(axes.flat, MODEL_LABELS, strict=True):
    curves = pd.DataFrame(manifest["survival_curves"][model])
    axis.fill_between(
        curves.threshold,
        curves.null_percentile_2_5_fraction,
        curves.null_percentile_97_5_fraction,
        alpha=0.25,
        label="null 95% envelope",
    )
    axis.plot(curves.threshold, curves.null_median_fraction, label="null median")
    axis.plot(curves.threshold, curves.real_fraction, linewidth=2, label="real")
    axis.set_title(MODEL_LABELS[model])
    axis.set_xlabel("nearest edit similarity threshold")
    axis.set_ylabel("fraction at or above threshold")
axes.flat[0].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 12. Length-stratified sensitivity
#
# Short words remain visible. The table contrasts real and null exact-match,
# mean-score, and ≥0.80 behavior separately for every represented length.

# %%
length_sensitivity = pd.DataFrame(manifest["length_sensitivity"])
length_sensitivity["Model"] = length_sensitivity.model_id.map(MODEL_LABELS)
display(length_sensitivity)

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for model, frame in length_sensitivity.groupby("Model", sort=False):
    axes[0].plot(frame.length, frame.null_mean_nearest_similarity, marker="o", label=model)
    axes[1].plot(frame.length, frame.null_expected_exact_match_count, marker="o", label=model)
real_by_length = length_sensitivity[length_sensitivity.model_id == "canonical_unigram_null_v0"]
axes[0].plot(real_by_length.length, real_by_length.real_mean_nearest_similarity, color="black", linewidth=2.5, label="real")
axes[1].plot(real_by_length.length, real_by_length.real_exact_match_count, color="black", linewidth=2.5, label="real")
axes[0].set(title="Mean nearest score by length", xlabel="length", ylabel="similarity")
axes[1].set(title="Exact-match count by length", xlabel="length", ylabel="count")
axes[0].legend()
axes[1].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 13. null_v0-derived sensitivity hypotheses
#
# These two definitions were observed after notebook 02, then fixed before the
# structured-null results were inspected. They are not presented as originally
# preregistered outcomes, and no alternative length threshold is searched here.

# %%
display(pd.DataFrame(manifest["null_v0_derived_hypotheses"]))
display(global_table[global_table.statistic.isin({
    "exact_match_count_length_ge_5", "count_length_7_similarity_ge_0_80"
})][[
    "statistic", "model", "real_value", "null_mean", "null_percentile_2_5",
    "null_percentile_97_5", "empirical_probability",
]])

# %% [markdown]
# ## 14. Candidate-level calibration and familywise diagnostics
#
# Individual pooled/slot tail probabilities ask how often one comparable null
# word scores at least this well. Same-length FWER instead asks how often an
# entire null lexicon contains at least one length-matched word scoring this
# well. The global minimum-tail diagnostic goes further and calibrates the most
# extreme inspected candidate across all 937 slots using leave-one-replicate-out
# null references.

# %%
display(pd.DataFrame(manifest["global_candidate_extremeness"]))

# %% [markdown]
# The minimum-tail candidate is `NAZARTH` in all four models. Its same-length
# FWER ranges from about 0.004 to 0.030; the lexicon-wide minimum-tail empirical
# probability ranges from about 0.001 to 0.034. These are distinct diagnostics,
# not interchangeable corrected discoveries and not adjusted across the four
# model choices.

# %% [markdown]
# ## 15. Candidate robustness table
#
# Meanings and Patten wording are joined only after all formal scores and
# probabilities are frozen. `worst-case tail` is a descriptive sorting field,
# not a new inferential probability.

# %%
candidate_sensitivity["Enochian meaning"] = candidate_sensitivity.dictionary_senses_json.map(format_enochian_gloss)
candidate_sensitivity["Patten entry text full"] = candidate_sensitivity.best_external_lexeme_id.map(
    lambda external_id: patten_evidence[external_id].tcp_entry_text
)
candidate_sensitivity["Patten historical explanation"] = candidate_sensitivity["Patten entry text full"].map(
    lambda text: truncate_display(text, 260)
)

review_columns = [
    "canonical_form", "Enochian meaning", "word_length", "best_patten_form",
    "Patten historical explanation", "best_edit_similarity",
    "null_v0_length_tail_probability",
    "within_word_permutation_slot_tail_probability",
    "position_length_tail_probability", "markov_length_tail_probability",
    "canonical_unigram_null_v0_same_length_fwer",
    "within_word_permutation_null_v1_same_length_fwer",
    "length_position_shuffle_null_v1_same_length_fwer",
    "first_order_markov_null_v1_same_length_fwer",
    "descriptive_worst_case_tail_probability",
]

def review_table(frame, limit=30):
    return frame[review_columns].head(limit).rename(columns={
        "canonical_form": "Enochian",
        "word_length": "Length",
        "best_patten_form": "Patten comparison form",
        "best_edit_similarity": "Edit similarity",
        "null_v0_length_tail_probability": "null_v0 tail",
        "within_word_permutation_slot_tail_probability": "Permutation-slot tail",
        "position_length_tail_probability": "Position-length tail",
        "markov_length_tail_probability": "Markov-length tail",
        "canonical_unigram_null_v0_same_length_fwer": "null_v0 length FWER",
        "within_word_permutation_null_v1_same_length_fwer": "Permutation length FWER",
        "length_position_shuffle_null_v1_same_length_fwer": "Position length FWER",
        "first_order_markov_null_v1_same_length_fwer": "Markov length FWER",
        "descriptive_worst_case_tail_probability": "Worst-case tail (descriptive)",
    })

robust_order = candidate_sensitivity.sort_values(
    ["descriptive_worst_case_tail_probability", "word_length", "best_edit_similarity", "canonical_form"],
    ascending=[True, False, False, True],
)
display(review_table(robust_order, 40))

# %% [markdown]
# ## 16. Known-before-analysis examples
#
# Only canonical spellings are evaluated. In particular, `PRG → PURG` remains
# outside this suite. No generator was tuned around these six forms.

# %%
motivating = ["PRG", "MADRID", "NAZARTH", "BABALON", "LONDOH", "EMNA"]
known = candidate_sensitivity[candidate_sensitivity.canonical_form.str.upper().isin(motivating)].copy()
known["order"] = known.canonical_form.str.upper().map({form: index for index, form in enumerate(motivating)})
known["known_before_analysis"] = True
display(review_table(known.sort_values("order"), len(motivating)))

# %% [markdown]
# ## 17. Unexpected candidates observed after null_v0
#
# These forms were highlighted by notebook 02's frozen null-extreme ordering.
# They are carried forward to test robustness, not used to tune a generator.

# %%
unexpected_forms = ["NAHATH", "SALMAN", "ZAMRAN", "CHRISTEOS", "PARACLEDA", "ANANAEL"]
prior_order = candidate_sensitivity.sort_values(
    ["null_v0_length_tail_probability", "word_length", "best_edit_similarity", "canonical_form"],
    ascending=[True, False, False, True],
)
prior_order = prior_order[~prior_order.canonical_form.str.upper().isin(motivating)].head(20)
unexpected = pd.concat([
    prior_order,
    candidate_sensitivity[candidate_sensitivity.canonical_form.str.upper().isin(unexpected_forms)],
]).drop_duplicates("canonical_form")
unexpected["order"] = unexpected.canonical_form.map(
    {form: index for index, form in enumerate(prior_order.canonical_form)}
).fillna(len(prior_order)).astype(int)
unexpected["observed_after_null_v0"] = True
display(review_table(unexpected.sort_values(["order", "canonical_form"]), len(unexpected)))

# %% [markdown]
# `CHRISTEOS`, `PARACLEDA`, and the three six-letter exact matches retain small
# descriptive tails across models. Same-length FWER is materially larger than
# those individual tails: Markov FWER is ≈0.049 for `CHRISTEOS`, ≈0.080 for
# `PARACLEDA`, and ≈0.166 for each six-letter exact match. `ANANAEL` is less
# robust after familywise calibration.

# %% [markdown]
# ## 18. null_v0 uniqueness-repair sensitivity
#
# Every frozen v0 replicate needed repair. Repair-attempt associations are
# descriptive, and a separate 1,000-replicate policy chooses uniformly among a
# batch of collision-reducing swaps rather than accepting the first proposal.
# It preserves the defining v0 constraints and never inspects Patten, but remains
# in the same local character-swap repair family; it is not claimed to be a
# wholly independent sampler.

# %%
display(repair_associations)
repair_comparison = pd.DataFrame(manifest["repair_policy_comparison"])
display(repair_comparison)

v0_summary = pd.read_csv(null_v0.replicate_summaries_path)
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for axis, statistic in zip(
    axes.flat,
    ["mean_nearest_similarity", "tail_count_ge_0_80", "tail_count_ge_0_85", "exact_match_word_count"],
    strict=True,
):
    axis.scatter(v0_summary.repair_attempts, v0_summary[statistic], alpha=0.4, s=18)
    axis.set(xlabel="v0 repair attempts", ylabel=statistic)
plt.tight_layout()
plt.show()

# %% [markdown]
# The repair-attempt correlations are small (absolute Pearson and Spearman below
# 0.09). The alternate policy's statistic means differ only slightly, and its
# empirical distribution distances are at most about 0.024. This supplies no
# visible evidence of a material repair effect, while not proving that all valid
# lexicons are sampled uniformly.

# %% [markdown]
# ## 19. Interpretation
#
# The outcome is model-sensitive. The broad lexicon-wide mean and 0.80/0.85
# excess survives exact per-word composition and exact positional controls, but
# mostly disappears into the first-order Markov range. This identifies ordinary
# adjacent-character structure as an important explanation of the original
# global shift.
#
# Two longer-form patterns remain unusual under all tested controls: five exact
# matches of length at least five (Markov empirical p ≈ 0.024) and seven
# length-seven forms at similarity at least 0.80 (p ≈ 0.001). Candidate-level
# calibration is more selective: `NAZARTH` remains the most robust inspected
# canonical form, while many individually small tails become ordinary after
# same-length familywise inspection.
#
# These are properties of formal similarity under four specified nulls. They do
# not establish why any string resembles Patten.

# %% [markdown]
# ## 20. Remaining limitations and next methodological question
#
# The controls are complementary, not exhaustive. The Markov model captures only
# first-order adjacency, conditions on length but not exact marginals, and its
# uniqueness rejection changes the independent-draw distribution. The suite
# also inspects several global statistics and four null specifications without a
# unified model-selection correction.
#
# The next statistical question should focus narrowly on the surviving longer
# tail: predeclare a higher-order orthographic control (for example, a
# length-conditioned second-order model or an exact bigram-preserving null), and
# calibrate the already frozen long-exact and length-seven statistics without
# adding metrics or sources. That would test whether structure beyond adjacent
# character pairs explains the residual pattern.

# %% [markdown]
# ## Reproducibility and provenance

# %%
provenance = {
    "experiment": manifest["experiment"],
    "master seed": manifest["master_seed"],
    "replicates per model": manifest["replicates_per_model"],
    "canonical snapshot SHA-256": manifest["datasets"]["canonical_snapshot_sha256"],
    "Patten snapshot SHA-256": manifest["datasets"]["patten_external_snapshot_sha256"],
    "Patten target SHA-256": manifest["datasets"]["patten_unique_target_sha256"],
    "real baseline SHA-256": manifest["datasets"]["real_baseline_sha256"],
    "frozen null_v0 manifest SHA-256": manifest["frozen_null_v0"]["manifest_sha256"],
    "metric version": manifest["metric"]["version"],
    "comparison-view version": manifest["metric"]["comparison_view_version"],
    "Git commit": manifest["git_commit"],
    "generation timestamp": manifest["generated_at"],
}
display(pd.DataFrame(provenance.items(), columns=["Provenance field", "Value"]))
