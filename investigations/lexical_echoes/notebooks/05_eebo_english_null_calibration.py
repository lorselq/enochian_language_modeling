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
# # Canonical Enochian against pre-1584 EEBO English: source-specific null
#
# ## 1. Research question
#
# Against the exact 954,238-form English target searched in Milestone 3, do
# canonical Enochian spellings obtain stronger edit matches than complete
# synthetic lexicons drawn from the already validated unsmoothed,
# length-conditioned second-order Enochian model?
#
# This is a source-specific orthographic calibration, not evidence of borrowing,
# construction, etymology, or source use. Meanings, frequencies, and contexts
# are attached only after formal scoring. Established substitution variants are
# absent.

# %%
import json
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from enochian_lm.lexical_echoes.discovery import casefold_view
from enochian_lm.lexical_echoes.english_null import (
    EXPERIMENT_ID,
    OBSERVED_BEFORE_NULL,
    load_english_null_run,
    load_frozen_english_target,
    load_selected_target_records,
)
from enochian_lm.lexical_echoes.higher_order_null import (
    END,
    START_1,
    START_2,
    fit_second_order_markov,
    generate_second_order_markov,
)
from enochian_lm.lexical_echoes.populations import create_canonical_snapshot

pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 140)
pd.set_option("display.width", 240)

run = load_english_null_run()
manifest = run.manifest
target = load_frozen_english_target()
canonical = create_canonical_snapshot()
baseline = pd.read_csv(run.real_baseline_path)
replicates = pd.read_csv(run.replicate_summaries_path)
candidates = pd.read_csv(run.candidate_calibration_path)
global_summary = pd.read_csv(run.global_summary_path)
length_summary = pd.read_csv(run.length_summary_path)

assert manifest["experiment"] == EXPERIMENT_ID
assert manifest["completed"]
assert len(canonical.entries) == manifest["canonical"]["word_count"]
assert len(target.comparison_strings) == manifest["english_target"]["unique_count"]
assert target.snapshot_sha256 == manifest["english_target"]["snapshot_sha256"]
assert manifest["search"]["reference_agreement"]

print("Run:", run.manifest_path)
print("Canonical snapshot:", manifest["canonical"]["snapshot_sha256"])
print("English snapshot:", manifest["english_target"]["snapshot_sha256"])
print("Milestone 3 manifest:", manifest["english_target"]["multisource_manifest_sha256"])

# %% [markdown]
# ## 2. What Milestone 3 had already shown
#
# The English arm had already surfaced `MADRID → Madrid`, `ARTABAS → Artabas`,
# and `LONDOH → londo`, plus substitution-derived `PRG → PURG` results. They are
# therefore not blind discoveries in this notebook. Only canonical forms are
# calibrated here; `PURG` is deliberately excluded.

# %%
observed = candidates[
    candidates.canonical_form.str.upper().isin(OBSERVED_BEFORE_NULL)
].copy()
observed["Enochian"] = observed.canonical_form.str.upper()
display(observed[[
    "Enochian", "enochian_gloss_display", "word_length", "best_english_form",
    "best_edit_similarity", "exact_match", "token_frequency",
    "document_frequency", "publication_year", "tcp_id",
    "length_conditioned_tail_probability", "same_length_fwer_probability",
]])

# %% [markdown]
# ## 3. Why raw English candidate counts are uninterpretable
#
# The target has almost one million distinct strings. Even a random short form
# has many chances to find a close neighbor, and source instances differ widely
# in frequency. This notebook calibrates the complete frozen search space rather
# than filtering rare spellings or proper names after seeing candidates.

# %%
display(pd.Series({
    "canonical forms": manifest["canonical"]["word_count"],
    "unique English target forms": manifest["english_target"]["unique_count"],
    "logical real comparisons": manifest["performance"]["real_logical_comparisons"],
    "English view": f'{manifest["english_target"]["view_id"]} v{manifest["english_target"]["view_version"]}',
    "frequency filter": manifest["english_target"]["post_hoc_frequency_filter"],
}, name="frozen search space"))

# %% [markdown]
# ## 4. Frozen canonical and EEBO populations
#
# Canonical Enochian comes from the content-addressed dictionary snapshot; Keys,
# occurrences, inferred roots, meanings, and substitutions are not inputs. The
# English strings and their comparison-view version are loaded from the verified
# Milestone 3 population snapshot without re-tokenization.

# %%
artifact_rows = pd.DataFrame(manifest["english_target"]["artifacts"])
display(artifact_rows[[
    "artifact_id", "version", "checksum", "license", "filename"
]])
display(pd.Series({
    "canonical count": len(canonical.entries),
    "canonical length distribution": dict(sorted(Counter(
        len(str(casefold_view(entry.canonical_form).value)) for entry in canonical.entries
    ).items())),
    "target count": len(target.comparison_strings),
    "target snapshot SHA-256": target.snapshot_sha256,
    "target string SHA-256": manifest["english_target"]["comparison_string_sha256"],
}, name="population provenance"))

# %% [markdown]
# ## 5. Search-scale problem and exact benchmark
#
# Exhaustive RapidFuzz scoring is retained as a real-baseline reference. The
# production search is also exact: targets are bucketed by length, buckets whose
# maximum possible normalized score cannot improve a query are skipped, and
# repeated synthetic strings across replicates are scored once. No approximate
# index or fuzzy prefilter is used.

# %%
performance = manifest["performance"]
display(pd.Series({
    "exhaustive real baseline seconds": performance["real_exhaustive_reference_seconds"],
    "optimized exact real seconds": performance["real_optimized_seconds"],
    "10-replicate generation seconds": performance["benchmark_generation_seconds"],
    "10-replicate exact matching seconds": performance["benchmark_matching_seconds"],
    "10-replicate total seconds": performance["benchmark_total_seconds"],
    "projected 1000 seconds without cross-replicate reuse": performance["projected_1000_seconds_without_cross_replicate_reuse"],
    "full generation seconds": performance["full_generation_seconds"],
    "full exact matching seconds": performance["full_matching_seconds"],
    "full runtime seconds (excluding target load)": performance["full_runtime_seconds_excluding_target_load"],
    "synthetic slots": performance["synthetic_slots"],
    "distinct synthetic strings scored": performance["unique_synthetic_forms_scored"],
    "cross-replicate reuse fraction": performance["cross_replicate_reuse_fraction"],
}, name="exact-search benchmark"))

# %% [markdown]
# ## 6. Selected calibration design
#
# Full exact maxima were practical, so the threshold-only fallback was not used.
# The predeclared outcomes are exact count; counts at 0.80, 0.85, and 0.90;
# mean and median nearest similarity; and exact matches at length at least five.

# %%
display(pd.Series(manifest["search"], name="frozen search"))
display(pd.Series({name: manifest["real_statistics"][name]
                   for name in manifest["primary_statistics"]},
                  name="real predeclared statistics"))

# %% [markdown]
# ## 7. Second-order null definition
#
# `second_order_markov_null_v1` models unsmoothed Enochian two-character context
# with explicit start/end boundaries. It samples exactly conditional on each
# canonical slot length and resamples only within-replicate duplicates. English
# never enters generation.

# %%
display(pd.Series(manifest["generator"], name="generator"))

# %% [markdown]
# ## 8. Null validation

# %%
canonical_forms = tuple(
    str(casefold_view(entry.canonical_form).value) for entry in canonical.entries
)
model = fit_second_order_markov(canonical_forms)
example = generate_second_order_markov(canonical_forms, model, 0)
supported = {
    (left, right, value)
    for left, right, value, _ in model.transition_counts
}

def supported_path(word):
    path = (START_1, START_2, *word, END)
    return all(
        (path[index], path[index + 1], path[index + 2]) in supported
        for index in range(len(word) + 1)
    )

display(pd.Series({
    "937 forms": len(example.forms) == len(canonical_forms),
    "exact length multiset": Counter(map(len, example.forms)) == Counter(map(len, canonical_forms)),
    "all unique": len(example.forms) == len(set(example.forms)),
    "all transitions supported": all(map(supported_path, example.forms)),
    "duplicate resamples": example.collision_rejections,
    "backoff events": 0,
}, name="replicate 0 constraints"))
display(pd.DataFrame({"real": canonical_forms[:15], "synthetic": example.forms[:15]}))

structural = replicates[["character_bigram_tv", "character_trigram_tv"]].agg(
    ["mean", "median", lambda values: values.quantile(0.025), lambda values: values.quantile(0.975)]
)
structural.index = ["mean", "median", "2.5%", "97.5%"]
display(structural)

# %% [markdown]
# ## 9. Global English calibration
#
# Two broad summaries are more extreme than this null: the mean nearest score
# and the count at or above 0.80. Exact counts, the 0.85/0.90 tails, the median,
# and long exact matches remain within their null distributions. These outcomes
# are reported together; no composite score is constructed.

# %%
display(global_summary[[
    "statistic", "real_value", "null_mean", "null_median",
    "null_percentile_2_5", "null_percentile_97_5", "empirical_probability",
]])

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(replicates.mean_nearest_similarity, bins=25, color="#7895b2")
axes[0].axvline(manifest["real_statistics"]["mean_nearest_similarity"], color="black", lw=2)
axes[0].set(title="Mean nearest similarity", xlabel="mean", ylabel="null replicates")
axes[1].hist(replicates.tail_count_ge_0_80, bins=25, color="#9a7bb0")
axes[1].axvline(manifest["real_statistics"]["tail_count_ge_0_80"], color="black", lw=2)
axes[1].set(title="Count with best score ≥0.80", xlabel="word count")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 10. Length effects
#
# Lengths one and two match exactly under every real and null lexicon. At length
# five, real exact and ≥0.80 counts are close to null expectations. The clearest
# positive deviations are instead in mean/tail behavior at selected longer
# lengths; these tables are descriptive strata, not newly optimized endpoints.

# %%
display(length_summary[[
    "length", "word_count", "real_exact_match_count",
    "null_expected_exact_match_count", "real_count_ge_0_80",
    "null_expected_count_ge_0_80", "real_mean_nearest_similarity",
    "null_mean_nearest_similarity", "null_replicate_mean_percentile_2_5",
    "null_replicate_mean_percentile_97_5",
]])

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(length_summary.length, length_summary.real_exact_match_count, "o-", label="real")
axes[0].plot(length_summary.length, length_summary.null_expected_exact_match_count, "o-", label="null mean")
axes[0].set(xlabel="length", ylabel="exact-match words", title="Exact matches by length")
axes[0].legend()
axes[1].plot(length_summary.length, length_summary.real_count_ge_0_80, "o-", label="real")
axes[1].plot(length_summary.length, length_summary.null_expected_count_ge_0_80, "o-", label="null mean")
axes[1].set(xlabel="length", ylabel="words", title="Best similarity ≥0.80 by length")
axes[1].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 11. Candidate-level calibration
#
# `length_conditioned_tail_probability` pools null slots of the same length.
# `same_length_fwer_probability` instead asks how often a complete null lexicon
# contains at least one word of that length scoring this well. Neither is pooled
# with Patten or another external source.

# %%
review_columns = [
    "canonical_form", "enochian_gloss_display", "word_length",
    "best_english_form", "best_edit_similarity", "exact_match",
    "token_frequency", "document_frequency", "publication_year", "tcp_id",
    "length_conditioned_tail_probability", "same_length_fwer_probability",
]
algorithmic = candidates.sort_values(
    ["length_conditioned_tail_probability", "word_length", "canonical_form"],
    ascending=[True, False, True],
).head(25)
display(algorithmic[review_columns])

long_exact = candidates[(candidates.exact_match) & (candidates.word_length >= 5)].sort_values(
    ["word_length", "canonical_form"], ascending=[False, True]
)
strong_nonexact = candidates[
    (~candidates.exact_match) & (candidates.word_length >= 5)
].sort_values(
    ["length_conditioned_tail_probability", "best_edit_similarity", "canonical_form"],
    ascending=[True, False, True],
).head(25)
display(Markdown("### Long exact matches"))
display(long_exact[review_columns])
display(Markdown("### Strong non-exact matches, length ≥5"))
display(strong_nonexact[review_columns])

# %% [markdown]
# ## 12. Pre-existing English examples
#
# These pairs were observed before this null. `ARTABAS` is an exact seven-letter
# match with a low pooled same-length tail probability but a much larger
# same-length familywise probability. `MADRID` is an exact contemporary place
# name. `LONDOH` matches `londo`; the source context below is required before
# treating that form as an ordinary word.

# %%
observed = candidates[
    candidates.canonical_form.str.upper().isin(OBSERVED_BEFORE_NULL)
].copy()
observed["Enochian"] = observed.canonical_form.str.upper()
display(observed[["Enochian", *review_columns[1:], "source_context"]])

# %% [markdown]
# ## 13. `purg` / `purge` source inspection
#
# These external strings are retained exactly as Milestone 3 searched them, but
# neither is scored for canonical `PRG` through the substitution `PRG → PURG`.
# The TCP context shows that `purg` commonly occurs as the left fragment of the
# diplomatic line-break form `purg∣eth`; it is therefore not equivalent to an
# independently asserted four-letter dictionary word. `purge` appears as an
# ordinary complete surface form. This source-quality observation does not alter
# the frozen target or any p-value.

# %%
quality_records = load_selected_target_records(target, ("purg", "purge", "londo"))
quality_rows = []
for form, item in quality_records.items():
    metadata = dict(item["metadata"])
    quality_rows.append({
        "form": form,
        "raw forms": ", ".join(item["raw_forms"]),
        "token frequency": item["token_frequency"],
        "document frequency": item["document_frequency"],
        "TCP ID": metadata.get("tcp_id"),
        "year": metadata.get("publication_year"),
        "title": metadata.get("title"),
        "context": item["contexts"][0] if item["contexts"] else None,
    })
display(pd.DataFrame(quality_rows).sort_values("form"))

# %% [markdown]
# `londo` likewise comes from diplomatic `Londō` in the displayed context: an
# abbreviation for London with a combining overbar. The generalized alphabetic
# view removes that combining mark. It is useful retrieval evidence, but it is a
# source/transformation phenomenon rather than proof that plain `londo` was an
# independently written lexical form.

# %% [markdown]
# ## 14. Deterministic null-extreme candidates
#
# Selection below is purely by the frozen formal/null fields. Many high-ranking
# forms are rare names, singletons, or diplomatic forms; frequency and context
# did not affect selection.

# %%
display(algorithmic[[*review_columns, "source_context"]])
display(pd.Series({
    "top-25 singleton token forms": int((algorithmic.token_frequency == 1).sum()),
    "top-25 single-document forms": int((algorithmic.document_frequency == 1).sum()),
    "top-25 token frequency median": float(algorithmic.token_frequency.median()),
    "all real best matches token frequency median": float(candidates.token_frequency.median()),
}, name="descriptive source quality"))

# %% [markdown]
# ## 15. Interpretation
#
# Canonical Enochian is shifted modestly upward against this frozen English
# target under the second-order null: the mean nearest score and count ≥0.80 are
# rare under the 1,000 replicates. The median is identical across all replicates,
# and neither total exact matches nor exact matches at length ≥5 are unusual.
# Thus this is not a broad “everything matches” result and not a long-exact-match
# enrichment. Candidate-level familywise calibration also makes clear that most
# individually striking forms are unsurprising after inspecting every word of
# the same length. Source contexts show that some targets are proper names,
# singletons, abbreviations, or line-break fragments.
#
# This establishes only robustness against `second_order_markov_null_v1` for one
# frozen English surface-form population. It does not establish historical
# causation.

# %% [markdown]
# ## 16. Why variants are deferred
#
# A valid established-variant null must reproduce representation counts per
# canonical form, representation lengths, confidence memberships, rule sources,
# directionality, duplicate strings, multiple derivations, and canonical/derived
# overlap. Feeding `PURG` into this canonical null would grant the real lexicon
# extra search opportunity without granting null lexicons the same opportunity.

# %% [markdown]
# ## 17. Reproducibility and provenance

# %%
display(pd.Series({
    "manifest": str(run.manifest_path),
    "git commit": manifest["git_commit"],
    "canonical SHA-256": manifest["canonical"]["snapshot_sha256"],
    "English snapshot SHA-256": manifest["english_target"]["snapshot_sha256"],
    "English string-target SHA-256": manifest["english_target"]["comparison_string_sha256"],
    "Milestone 3 manifest SHA-256": manifest["english_target"]["multisource_manifest_sha256"],
    "model": manifest["generator"]["model_id"],
    "replicates": manifest["replicate_count"],
    "master seed": manifest["master_seed"],
    "maxima": str(run.maxima_path),
    "maxima SHA-256": manifest["outputs"]["maxima"]["sha256"],
}, name="run provenance"))
