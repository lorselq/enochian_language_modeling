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
# # Enochian–Patten higher-order sensitivity
#
# ## 1. Why this follow-up exists
#
# The first-order Markov sensitivity weakened the broad excess originally seen
# against a globally shuffled unigram null. This surgical follow-up therefore
# tests only two longer-form residuals frozen before the present simulation:
#
# 1. exact Patten matches among canonical forms of length at least five;
# 2. length-seven canonical forms whose best Patten edit similarity is at least
#    0.80.
#
# It uses canonical Enochian only, the frozen unique Patten casefold target, and
# the frozen normalized-Levenshtein metric. It does not use substitutions,
# meanings, another source, LingPy, or semantic evidence.

# %%
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from enochian_lm.lexical_echoes.discovery import casefold_view, load_default_populations
from enochian_lm.lexical_echoes.higher_order_null import (
    END,
    MODEL_ID,
    START_1,
    START_2,
    fit_second_order_markov,
    generate_second_order_markov,
    load_higher_order_run,
)
from enochian_lm.lexical_echoes.null_calibration import load_null_run
from enochian_lm.lexical_echoes.null_sensitivity import (
    MARKOV_MODEL,
    load_sensitivity_run,
)

pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 120)
pd.set_option("display.width", 240)

run = load_higher_order_run()
sensitivity = load_sensitivity_run()
null_v0 = load_null_run()
canonical, external = load_default_populations()
manifest = run.manifest
replicates = pd.read_csv(run.replicate_summaries_path)
primary = pd.read_csv(run.primary_summary_path)
permutations = pd.read_csv(run.permutation_audit_path)
structural = pd.read_csv(run.structural_diagnostics_path)
baseline = pd.read_csv(null_v0.real_baseline_path)
canonical_forms = tuple(str(casefold_view(entry.canonical_form).value) for entry in canonical.entries)

assert manifest["model_id"] == MODEL_ID
assert manifest["replicate_count"] == 1000
assert manifest["previous_sensitivity"]["real_baseline_recomputed_identically"]
assert len(canonical_forms) == manifest["datasets"]["canonical_word_count"]

print("Manifest:", run.manifest_path)
print("Canonical snapshot:", manifest["datasets"]["canonical_snapshot_sha256"])
print("Canonical words:", len(canonical_forms))
print("Unique Patten target:", manifest["datasets"]["patten_unique_target_count"])
print("Replicates:", manifest["replicate_count"], "seed:", manifest["master_seed"])

# %% [markdown]
# ## 2. Frozen residual hypotheses
#
# These definitions were inherited unchanged from notebook `03`. No alternative
# length or score threshold is tested as a primary outcome here.

# %%
display(pd.DataFrame(manifest["primary_endpoints"])[
    ["statistic", "definition", "status"]
])
display(pd.Series({
    "real exact matches, length ≥5": manifest["real_statistics"]["exact_match_count_length_ge_5"],
    "real length-7 scores ≥0.80": manifest["real_statistics"]["count_length_7_similarity_ge_0_80"],
}, name="frozen real values"))

# %% [markdown]
# ## 3. Frozen real baseline
#
# The baseline was recomputed against the same unique Patten target and verified
# numerically against notebook `02`. The previous baseline file itself is not
# rewritten.

# %%
long_exact = baseline[(baseline.word_length >= 5) & baseline.exact_match]
length_seven_tail = baseline[(baseline.word_length == 7) & (baseline.best_edit_similarity >= 0.80)]
display(long_exact[["canonical_form", "best_patten_form", "word_length", "best_edit_similarity"]])
display(length_seven_tail[["canonical_form", "best_patten_form", "word_length", "best_edit_similarity"]])

# %% [markdown]
# ## 4. Exact-bigram null feasibility analysis

# %%
display(Markdown(run.feasibility_memo_path.read_text(encoding="utf-8")))

# %% [markdown]
# ## 5. Accepted higher-order null definition
#
# `second_order_markov_null_v1` fits unsmoothed maximum-likelihood transitions
# from canonical Enochian alone using `<START1>`, `<START2>`, and `<END>`.
# Dynamic-programming backward probabilities sample exactly from that model
# conditional on each requested canonical length. Duplicates are resampled from
# the same conditioned distribution. There is no smoothing and no backoff.

# %%
definition = manifest["model_definition"]
display(pd.Series({
    "fixed": "; ".join(definition["fixed"]),
    "modeled": "; ".join(definition["modeled"]),
    "destroyed": "; ".join(definition["destroyed"]),
    "smoothing": definition["smoothing"],
    "backoff": definition["backoff"],
    "length conditioning": definition["length_conditioning"],
    "uniqueness": definition["uniqueness"],
}, name="second-order model"))

# %% [markdown]
# ## 6. Generator validation
#
# The fixed sample below is selected by replicate/slot index only, never by its
# Patten score.

# %%
model = fit_second_order_markov(canonical_forms)
example = generate_second_order_markov(canonical_forms, model, 0)
supported = {
    (left, right, target)
    for left, right, target, _ in model.transition_counts
}

def supported_path(word):
    path = (START_1, START_2, *word, END)
    return all(
        (path[index], path[index + 1], path[index + 2]) in supported
        for index in range(len(word) + 1)
    )

validation = pd.Series({
    "word count preserved": len(example.forms) == len(canonical_forms),
    "length multiset preserved": Counter(map(len, example.forms)) == Counter(map(len, canonical_forms)),
    "all forms unique": len(example.forms) == len(set(example.forms)),
    "all transitions observed in training": all(map(supported_path, example.forms)),
    "duplicate resamples": example.collision_rejections,
    "backoff events": 0,
}, name="replicate 0")
display(validation)
display(pd.DataFrame({"slot": range(20), "real": canonical_forms[:20], "synthetic": example.forms[:20]}))

# %% [markdown]
# ## 7. Structural comparison with first-order Markov
#
# Total-variation distance is zero for identical empirical distributions and
# increases as they differ. The comparison is independent of Patten matching.

# %%
structure_focus = structural[structural.diagnostic.isin([
    "global_character_tv", "initial_character_tv", "final_character_tv",
    "character_bigram_tv", "character_trigram_tv",
])]
display(structure_focus.pivot(index="diagnostic", columns="model_id", values="mean"))

plot_data = structure_focus[structure_focus.diagnostic.isin([
    "character_bigram_tv", "character_trigram_tv",
])].pivot(index="diagnostic", columns="model_id", values="mean")
plot_data.plot(kind="bar", figsize=(10, 4), ylabel="Mean total-variation distance", rot=0)
plt.title("Real-to-null n-gram structure distance")
plt.tight_layout()
plt.show()

# %% [markdown]
# The second-order model is not an exact bigram/trigram-preserving shuffle. It
# has nearly the same aggregate bigram distance as the first-order model, but a
# much smaller trigram distance, demonstrating the intended higher-order gain.

# %% [markdown]
# ## 8. Runtime and reproducibility

# %%
performance = manifest["performance"]
display(pd.Series({
    "10-replicate generation seconds": performance["benchmark_generation_seconds"],
    "10-replicate matching seconds": performance["benchmark_matching_seconds"],
    "10-replicate total seconds": performance["benchmark_total_seconds"],
    "projected 1000 seconds": performance["projected_1000_seconds"],
    "full generation seconds": performance["full_generation_seconds"],
    "full matching seconds": performance["full_matching_seconds"],
    "full primary runtime seconds": performance["full_runtime_seconds"],
    "prior structural regeneration seconds": performance["prior_generator_diagnostics_seconds"],
    "comparisons per replicate": performance["exact_comparisons_per_replicate"],
    "total duplicate resamples": manifest["generator_summary"]["total_collision_rejections"],
    "failures/restarts": manifest["generator_summary"]["failure_count"],
}, name="performance"))

# %% [markdown]
# ## 9. Frozen outcome A: exact matches at length ≥5

# %%
row_a = primary[primary.statistic == "exact_match_count_length_ge_5"].iloc[0]
fig, ax = plt.subplots(figsize=(8, 4))
bins = np.arange(replicates.exact_match_count_length_ge_5.max() + 2) - 0.5
ax.hist(replicates.exact_match_count_length_ge_5, bins=bins, color="#718096", edgecolor="white")
ax.axvline(row_a.real_value, color="#c53030", linewidth=2, label=f"real = {row_a.real_value:g}")
ax.set(xlabel="Exact-match count, canonical length ≥5", ylabel="Replicates")
ax.legend()
plt.tight_layout()
plt.show()
display(row_a)

# %% [markdown]
# ## 10. Frozen outcome B: length-seven similarity ≥0.80

# %%
row_b = primary[primary.statistic == "count_length_7_similarity_ge_0_80"].iloc[0]
fig, ax = plt.subplots(figsize=(8, 4))
bins = np.arange(replicates.count_length_7_similarity_ge_0_80.max() + 2) - 0.5
ax.hist(replicates.count_length_7_similarity_ge_0_80, bins=bins, color="#4a5568", edgecolor="white")
ax.axvline(row_b.real_value, color="#c53030", linewidth=2, label=f"real = {row_b.real_value:g}")
ax.set(xlabel="Length-seven count with similarity ≥0.80", ylabel="Replicates")
ax.legend()
plt.tight_layout()
plt.show()
display(row_b)

# %% [markdown]
# ## 11. Comparison with prior nulls

# %%
prior_global = pd.read_csv(sensitivity.global_summary_path)
comparison_rows = []
for statistic in ("exact_match_count_length_ge_5", "count_length_7_similarity_ge_0_80"):
    prior = prior_global[prior_global.statistic == statistic]
    current = primary[primary.statistic == statistic].iloc[0]
    comparison_rows.append({
        "outcome": statistic,
        "real": current.real_value,
        "null_v0 p": prior[prior.model_id == "canonical_unigram_null_v0"].empirical_probability.iloc[0],
        "first-order Markov p": prior[prior.model_id == MARKOV_MODEL].empirical_probability.iloc[0],
        "second-order Markov p": current.empirical_probability,
    })
display(pd.DataFrame(comparison_rows))

# %% [markdown]
# ## 12. Exact finite-permutation audit
#
# This audit asks a different conditional question: given each fixed multiset of
# letters, how often does another ordering score at least as well? It is not a
# replacement for the complete-lexicon null and adds no new candidates.

# %%
display(permutations[[
    "canonical_form", "distinct_permutation_count", "actual_best_patten_form",
    "actual_best_similarity", "permutations_ge_actual",
    "exact_permutation_tail_probability", "status",
]])

# %% [markdown]
# ## 13. NAZARTH diagnostic
#
# `NAZARTH` was known before analysis. Its exact finite proportion is therefore
# not the probability that the project would have discovered Nazareth by
# chance. It means only: under this fixed Patten target, one of 2,520 orderings
# of the exact letters in `NAZARTH` obtains an edit match at least as high as the
# actual ordering.

# %%
display(permutations[permutations.canonical_form == "NAZARTH"].T)

# %% [markdown]
# ## 14. Interpretation
#
# Both predeclared residuals survive the tested second-order control. The long
# exact-match count is 5 versus a null mean of 1.823 (empirical p ≈0.031); the
# length-seven ≥0.80 count is 7 versus a null mean of 1.138 (empirical
# p = 1/1001). Thus neither first-order nor this unsmoothed second-order model
# explains these two longer-form Patten residuals.
#
# This does **not** establish construction, borrowing, cognacy, etymology,
# intentional encoding, or Patten source use. The broad lexicon-wide shift is
# not reinstated: secondary global diagnostics remain descriptive only.

# %% [markdown]
# ## 15. Consequences for multisource Milestone 3
#
# Milestone 3 remains an exploratory, source-separated discovery experiment.
# Its populations, views, transliterations, top-N, metrics, canonical forms,
# and one-step substitution policy are unchanged. The correct carried-forward
# state is:
#
# - broad Patten `null_v0` excess: largely explained by first-order structure;
# - Patten residual: two pre-frozen longer-form tails survive the tested
#   second-order control;
# - other source arms: uncalibrated and requiring their own matched nulls;
# - repeated biblical forms across sources: potentially shared transmission,
#   not independent confirmations.

# %% [markdown]
# ## 16. Remaining limitations
#
# The accepted null models transitions rather than preserving exact aggregate
# bigram/trigram counts. Its uniqueness rejection conditions the generated
# lexicon on distinct forms. The two p-values are sensitivity results for
# thresholds selected after `null_v0` but frozen before this second-order run;
# they are not a general multiple-corpus confirmation. No further threshold is
# selected here.

# %%
display(pd.Series({
    "experiment": manifest["experiment"],
    "model": manifest["model_id"],
    "git_commit": manifest["git_commit"],
    "canonical_snapshot_sha256": manifest["datasets"]["canonical_snapshot_sha256"],
    "Patten_target_sha256": manifest["datasets"]["patten_unique_target_sha256"],
    "previous_sensitivity_manifest_sha256": manifest["previous_sensitivity"]["manifest_sha256"],
    "metric_version": manifest["metric"]["version"],
    "comparison_view_version": manifest["metric"]["comparison_view_version"],
    "master_seed": manifest["master_seed"],
    "replicates": manifest["replicate_count"],
}, name="provenance"))
