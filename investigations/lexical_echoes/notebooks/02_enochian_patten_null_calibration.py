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
# # Enochian–Patten null calibration v0
#
# ## 1. Research question
#
# Given the size, word lengths, and global character composition of the
# canonical Enochian lexicon, how strong would its nearest formal resemblances
# to Patten's 1575 vocabulary be if the Enochian word forms were random?
#
# This is the project's **first null calibration**, not a final confirmatory
# model. `canonical_unigram_null_v0` tests only canonical Enochian casefold forms
# against unique casefold Patten strings using normalized Levenshtein
# similarity. It does not test established substitutions, bigrams, trigrams,
# consonant skeletons, semantics, or context.
#
# A result rare under this null means only that canonical Enochian produces a
# stronger edit-similarity landscape than expected from this particular
# length- and unigram-preserving random model. It does not establish borrowing,
# construction, cognacy, intentional encoding, or historical influence.

# %%
from collections import Counter
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from enochian_lm.lexical_echoes.discovery import load_default_populations
from enochian_lm.lexical_echoes.inspection import (
    format_enochian_gloss,
    load_default_patten_evidence_index,
    load_existing_exploratory_run,
    truncate_display,
)
from enochian_lm.lexical_echoes.null_calibration import (
    NULL_GENERATOR_VERSION,
    NULL_MODEL_ID,
    empirical_probability,
    exact_nearest_similarities,
    generate_synthetic_lexicon,
    load_null_run,
    summarize_lexicon,
)

pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 110)
pd.set_option("display.width", 210)

run = load_null_run()
manifest = run.manifest
real_baseline = pd.read_csv(run.real_baseline_path)
null_summaries = pd.read_csv(run.replicate_summaries_path)
canonical, external = load_default_populations()
patten_evidence = load_default_patten_evidence_index(external.lexemes)

print("Manifest:", run.manifest_path)
print("Null model:", manifest["null_model"]["id"])
print("Replicates:", manifest["configuration"]["replicate_count"])
print("Master seed:", manifest["configuration"]["master_seed"])
print("Null maxima shape:", run.best_similarity.shape)

# %% [markdown]
# ## 2. What null_v0 preserves and destroys
#
# Each replicate concatenates the exact characters from all 937 casefold
# canonical forms, shuffles that exact multiset using its deterministic child
# seed, and partitions it using the canonical word-slot lengths. Duplicate
# forms are repaired only by swapping characters between slots; a swap is kept
# only if it reduces collisions. This preserves every character count and slot
# length. It deliberately destroys real words, within-word order, higher-order
# orthography, morphology, and semantics.
#
# Because short slots collide readily—especially the twelve one-character
# slots—repair is expected. Repair is a constraint operation, never a filter on
# resemblance to Patten or real Enochian.

# %%
display(pd.DataFrame({
    "Held fixed": pd.Series(manifest["null_model"]["preserves"]),
    "Randomized/destroyed": pd.Series(manifest["null_model"]["destroys"]),
}))
print("Generator algorithm:", manifest["null_model"]["generator_algorithm"])

# %% [markdown]
# ## 3. Frozen Enochian and Patten populations
#
# The Enochian population comes from the existing canonical dictionary snapshot.
# Keys occurrences, occurrence counts, inferred roots, and `root_glosses` are
# not consulted. Patten's 6,419 source-provenanced `ExternalLexeme` records are
# retained upstream; only identical casefold strings are deduplicated for this
# nearest-neighbor target.

# %%
enochian_metadata = manifest["datasets"]["enochian_canonical"]
patten_metadata = manifest["datasets"]["patten_external_v0"]
print("Canonical snapshot SHA-256:", enochian_metadata["sha256"])
print("Canonical words:", enochian_metadata["word_count"])
print("Character inventory:", " ".join(enochian_metadata["character_inventory"]))
print("Word-length distribution:", enochian_metadata["word_length_distribution"])
print("Global character counts:", enochian_metadata["global_character_counts"])
print("Patten ExternalLexeme records:", patten_metadata["external_lexeme_records"])
print("Unique casefold Patten strings:", patten_metadata["unique_casefold_comparison_strings"])
print("Patten snapshot SHA-256:", patten_metadata["sha256"])

# %% [markdown]
# ## 4. Real canonical baseline
#
# Every canonical word is compared exhaustively with the same 5,968-string
# target used for every synthetic word. Tied best strings are retained in the
# baseline CSV; the display chooses the first casefold string deterministically.

# %%
real_summary = pd.Series(manifest["real_summary"], name="Real canonical Enochian")
display(real_summary.to_frame())
display(real_baseline.head(20))

# %% [markdown]
# ### Real-data recovery sanity check
#
# The exploratory CSV searched duplicate source instances, while null_v0
# searches unique comparison strings. Deduplication cannot change a true
# nearest score, so the recomputed baseline should recover each frozen
# exploratory edit-rank-1 score.

# %%
exploratory_rank_one = pd.read_csv(
    load_existing_exploratory_run().canonical_candidates_path,
    usecols=["canonical_form", "edit_similarity", "edit_rank"],
)
exploratory_rank_one = (
    exploratory_rank_one[exploratory_rank_one.edit_rank == 1]
    .groupby("canonical_form", as_index=False)
    .edit_similarity.max()
)
recovery = real_baseline.merge(exploratory_rank_one, on="canonical_form", how="left")
recovery["absolute_delta"] = (
    recovery.best_edit_similarity - recovery.edit_similarity
).abs()
print("Recovered words:", recovery.edit_similarity.notna().sum())
print("Differences greater than 1e-12:", int((recovery.absolute_delta > 1e-12).sum()))
print("Maximum absolute delta:", recovery.absolute_delta.max())

# %% [markdown]
# ## 5. Synthetic lexicon generator
#
# Child seeds are SHA-256-derived from the master seed, replicate index, model
# ID, and generator version. Python and NumPy global random state are not used.
# The example below regenerates replicate 0 independently of the cached scores.

# %%
canonical_forms = tuple(item.canonical_form.casefold() for item in canonical.entries)
example = generate_synthetic_lexicon(canonical_forms, 0)
print("Replicate index:", example.replicate_index)
print("Child seed:", example.child_seed)
print("Repair attempts:", example.repair_attempts)
print("Complete-shuffle restarts:", example.restart_count)
display(pd.DataFrame({"synthetic_form": example.forms[:30], "length": list(map(len, example.forms[:30]))}))

# %% [markdown]
# ## 6. Generator validation and sanity fixtures
#
# The assertions demonstrate the properties the null claims to preserve. The
# differing bigram lists are descriptive confirmation that higher-order
# structure is not constrained.

# %%
validation = {
    "word count identical": len(example.forms) == len(canonical_forms),
    "length histogram identical": Counter(map(len, example.forms)) == Counter(map(len, canonical_forms)),
    "global character counts identical": Counter("".join(example.forms)) == Counter("".join(canonical_forms)),
    "all synthetic forms unique": len(set(example.forms)) == len(example.forms),
}
display(pd.Series(validation, name="Replicate 0 validation").to_frame())
assert all(validation.values())

def bigram_counts(forms):
    return Counter(
        form[index : index + 2]
        for form in forms
        for index in range(len(form) - 1)
    )

display(pd.DataFrame({
    "real bigram": [item for item, _ in bigram_counts(canonical_forms).most_common(15)],
    "real count": [count for _, count in bigram_counts(canonical_forms).most_common(15)],
    "null bigram": [item for item, _ in bigram_counts(example.forms).most_common(15)],
    "null count": [count for _, count in bigram_counts(example.forms).most_common(15)],
}))

# %%
fixture_forms = ("abcdef", "ghijkl", "mnopqr", "stuvwx")
fixture_null = [
    summarize_lexicon(
        exact_nearest_similarities(
            generate_synthetic_lexicon(fixture_forms, index).forms,
            fixture_forms,
        )
    ).exact_match_word_count
    for index in range(100)
]
copied_target_exact = len(fixture_forms)
print(
    "Copied-target exact-count empirical probability:",
    empirical_probability(copied_target_exact, fixture_null),
)
print(
    "A null-generated fixture is evaluated by the same API; the offline test suite "
    "checks that multiple such draws are not systematically extreme."
)

# %% [markdown]
# ## 7. Runtime benchmark and run configuration
#
# RapidFuzz computes every normalized Levenshtein score exactly in native code.
# No approximate neighbor, embedding, or score prefilter is used. Only each
# word's maximum is retained.

# %%
display(pd.Series(manifest["performance"], name="Value").to_frame())
display(pd.Series(manifest["uniqueness_repair"], name="Value").to_frame())

# %% [markdown]
# ## 8. Null simulation results
#
# Empirical probabilities use `(1 + # null >= real) / (1 + replicates)`.
# They are neither FDR-corrected nor a license to select a favorable statistic
# after inspecting the results.

# %%
calibration = pd.DataFrame(manifest["statistic_calibration"])
display(calibration)

# %% [markdown]
# ## 9. Global nearest-neighbor calibration

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].hist(null_summaries.exact_match_word_count, bins=np.arange(1.5, 23.5, 1), alpha=0.8)
axes[0].axvline(real_summary["exact_match_word_count"], color="crimson", linewidth=2, label="real")
axes[0].set(title="Exact-match word count under null_v0", xlabel="exact-match words", ylabel="replicates")
axes[0].legend()

axes[1].hist(null_summaries.mean_nearest_similarity, bins=30, alpha=0.8)
axes[1].axvline(real_summary["mean_nearest_similarity"], color="crimson", linewidth=2, label="real")
axes[1].set(title="Mean nearest-neighbor similarity", xlabel="lexicon mean", ylabel="replicates")
axes[1].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# The real mean, median, and counts at 0.80 and 0.85 are more extreme than the
# corresponding null-v0 distributions. Exact-match count, counts at 0.90 and
# 0.95, and the within-lexicon 95th percentile remain inside or near the null
# range. This mixed pattern is reported statistic by statistic; no composite is
# formed.

# %% [markdown]
# ## 10. Tail/survival analysis
#
# This curve is descriptive. No new test is selected from whichever threshold
# happens to look most separated.

# %%
survival = pd.DataFrame(manifest["survival_curve"])
plt.figure(figsize=(9, 5))
plt.fill_between(
    survival.threshold,
    survival.null_percentile_2_5_fraction,
    survival.null_percentile_97_5_fraction,
    alpha=0.25,
    label="null 95% envelope",
)
plt.plot(survival.threshold, survival.null_median_fraction, label="null median")
plt.plot(survival.threshold, survival.real_fraction, linewidth=2, label="real Enochian")
plt.xlabel("nearest Patten edit similarity threshold")
plt.ylabel("fraction of lexicon at or above threshold")
plt.title("Nearest-neighbor survival curve")
plt.legend()
plt.tight_layout()
plt.show()
display(survival)

# %% [markdown]
# ## 11. Length effects
#
# Length is shown rather than controlled away. Short forms have much higher
# accidental exact-match expectations; longer exact matches are rare under
# null_v0.

# %%
lengths = pd.DataFrame(manifest["length_stratification"])
display(lengths)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(lengths.length, lengths.null_mean_nearest_similarity, marker="o", label="null pooled mean")
axes[0].plot(lengths.length, lengths.null_percentile_95_nearest_similarity, marker="o", label="null pooled 95th percentile")
axes[0].plot(lengths.length, lengths.real_mean_nearest_similarity, marker="o", linewidth=2, label="real mean")
axes[0].set(xlabel="word length", ylabel="nearest similarity", title="Nearest-neighbor behavior by length")
axes[0].legend()

axes[1].bar(lengths.length - 0.17, lengths.null_expected_exact_match_count, width=0.34, label="null expected")
axes[1].bar(lengths.length + 0.17, lengths.real_exact_match_count, width=0.34, label="real")
axes[1].set(xlabel="word length", ylabel="exact-match words per lexicon", title="Exact matches by word length")
axes[1].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# Most accidental exact matches arise at lengths 2–4. The real lexicon's three
# six-letter exact matches occur where null_v0 expects only about 0.031 per
# replicate. The global exact-match count alone therefore hides substantial
# length heterogeneity.

# %% [markdown]
# ## 12. Individual length-conditioned candidate calibration
#
# `length_conditioned_tail_probability` compares each real word with every
# synthetic word in slots of the same length. It is descriptive and is not a
# multiple-comparison-corrected discovery probability.

# %%
real_baseline["Enochian meaning"] = real_baseline.dictionary_senses_json.map(format_enochian_gloss)
real_baseline["Patten TCP entry text full"] = real_baseline.best_external_lexeme_id.map(
    lambda external_id: patten_evidence[external_id].tcp_entry_text
)
real_baseline["Patten source form"] = real_baseline.best_external_lexeme_id.map(
    lambda external_id: patten_evidence[external_id].external_form
)
real_baseline["Patten historical explanation"] = real_baseline["Patten TCP entry text full"].map(
    lambda text: truncate_display(text, 260)
)

review_columns = [
    "canonical_form", "Enochian meaning", "word_length", "best_patten_form",
    "Patten source form", "Patten historical explanation", "best_edit_similarity",
    "edit_distance", "exact_match", "length_conditioned_tail_probability",
]

def review_table(frame, limit=30):
    return frame[review_columns].head(limit).rename(columns={
        "canonical_form": "Enochian",
        "word_length": "Length",
        "best_patten_form": "Patten comparison string",
        "Patten source form": "Best Patten source form",
        "best_edit_similarity": "Edit similarity",
        "edit_distance": "Edit distance",
        "exact_match": "Exact",
        "length_conditioned_tail_probability": "Length-conditioned tail probability",
    })

extreme_order = real_baseline.sort_values(
    ["length_conditioned_tail_probability", "word_length", "best_edit_similarity", "canonical_form"],
    ascending=[True, False, False, True],
)
display(Markdown("### Most null-extreme real candidates"))
display(review_table(extreme_order, 40))

# %% [markdown]
# ## 13. Known-before-analysis examples
#
# Only canonical forms are evaluated here. In particular, `PRG → PURG` belongs
# to a future substitution-aware null and is outside null_v0.

# %%
motivating = ["PRG", "MADRID", "NAZARTH", "BABALON", "LONDOH", "EMNA"]
known_before = real_baseline[
    real_baseline.canonical_form.str.upper().isin(motivating)
].copy()
known_before["known_before_analysis"] = True
known_before["order"] = known_before.canonical_form.str.upper().map(
    {form: index for index, form in enumerate(motivating)}
)
display(review_table(known_before.sort_values("order"), limit=len(motivating)))

# %% [markdown]
# ## 14. Human-review candidate tables
#
# Meanings and source text are attached only after scoring. They did not enter
# the generator, nearest-neighbor calculation, or probability estimates.

# %%
long_exact = real_baseline[(real_baseline.exact_match) & (real_baseline.word_length >= 4)].sort_values(
    ["word_length", "canonical_form"], ascending=[False, True]
)
strong_nonexact = real_baseline[~real_baseline.exact_match].sort_values(
    ["length_conditioned_tail_probability", "best_edit_similarity", "word_length", "canonical_form"],
    ascending=[True, False, False, True],
)
display(Markdown("### Long exact matches (length ≥ 4)"))
display(review_table(long_exact, 100))
display(Markdown("### Strong non-exact candidates (length ≥ 4)"))
display(review_table(strong_nonexact[strong_nonexact.word_length >= 4], 50))
display(Markdown("### Strong non-exact candidates (length ≥ 5)"))
display(review_table(strong_nonexact[strong_nonexact.word_length >= 5], 50))

# %% [markdown]
# ## 15. Interpretation limits
#
# Under null_v0, canonical Enochian has a higher overall mean and median nearest
# similarity and larger 0.80/0.85 tail counts than the synthetic lexicons. The
# exact-match count and 95th-percentile statistic are not comparably extreme.
# Much of the expected exact-match background is concentrated among short words,
# while several longer real forms are individually rare in their length pools.
#
# These observations are conditional on one simple null. They do not account
# for Enochian substitution search opportunity, other similarity metrics,
# multiple inspected words/statistics, semantic selection, or additional source
# choices. Individual small tail probabilities are browsing aids, not corrected
# discoveries.

# %% [markdown]
# ## 16. Reproducibility and provenance

# %%
provenance = {
    "null model": manifest["null_model"]["id"],
    "null model version": manifest["null_model"]["version"],
    "generator version": NULL_GENERATOR_VERSION,
    "master seed": manifest["configuration"]["master_seed"],
    "replicates": manifest["configuration"]["replicate_count"],
    "canonical snapshot SHA-256": enochian_metadata["sha256"],
    "Patten snapshot SHA-256": patten_metadata["sha256"],
    "comparison-view version": manifest["configuration"]["comparison_view_version"],
    "metric version": manifest["configuration"]["metric_version"],
    "Git commit": manifest["git_commit"],
    "generation timestamp": manifest["generated_at"],
    "run identity SHA-256": manifest["run_identity_sha256"],
    "real baseline SHA-256": manifest["outputs"]["real_baseline"]["sha256"],
    "null summaries SHA-256": manifest["outputs"]["null_replicate_summaries"]["sha256"],
    "null maxima SHA-256": manifest["outputs"]["null_word_maxima"]["sha256"],
}
display(pd.DataFrame(provenance.items(), columns=["Provenance field", "Value"]))
