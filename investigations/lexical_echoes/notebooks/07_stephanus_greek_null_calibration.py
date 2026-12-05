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
# # Stephanus 1550 Greek canonical null calibration
#
# ## 1. Research question
#
# Against the exact Stephanus Greek orthographic-transliteration population
# searched in Milestone 3, do canonical Enochian spellings obtain stronger
# normalized-Levenshtein matches than complete synthetic lexicons from the
# established `second_order_markov_null_v1`?
#
# This is source-specific orthographic calibration—not a test of pronunciation,
# cognacy, borrowing, intentional construction, or historical derivation.
# Enochian meanings, native Greek, and verse context are attached only after
# matching and calibration. No substitutions, semantics, lemmas, or LingPy
# scores enter retrieval or inference.

# %%
import json
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from enochian_lm.lexical_echoes.acquisition import sha256_file
from enochian_lm.lexical_echoes.greek_null import (
    EXPERIMENT_ID,
    load_frozen_greek_target,
    load_greek_null_run,
)
from enochian_lm.lexical_echoes.null_sensitivity import global_candidate_extremeness
from enochian_lm.lexical_echoes.populations import create_canonical_snapshot

pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 180)
pd.set_option("display.width", 260)

run = load_greek_null_run()
manifest = run.manifest
target = load_frozen_greek_target()
canonical = create_canonical_snapshot()
baseline = pd.read_csv(run.real_baseline_path)
replicates = pd.read_csv(run.replicate_summaries_path)
global_summary = pd.read_csv(run.global_summary_path)
length_summary = pd.read_csv(run.length_summary_path)
candidates = pd.read_csv(run.candidate_calibration_path)
observed = pd.read_csv(run.observed_before_null_path)
audit = json.loads(run.target_audit_path.read_text())

assert manifest["experiment"] == EXPERIMENT_ID and manifest["completed"]
assert manifest["canonical"]["snapshot_sha256"] == canonical.snapshot.sha256
assert manifest["greek_target"]["snapshot_sha256"] == target.snapshot_sha256
assert len(replicates) == manifest["replicate_count"] == 1000
assert run.maxima.shape == (1000, len(canonical.entries))
assert manifest["search"]["reference_agreement"]
assert not manifest["search"]["substitution_variants_used"]
assert not manifest["search"]["lingpy_used"]

print("Run manifest:", run.manifest_path)
print("Manifest SHA-256:", sha256_file(run.manifest_path)[0])
print("Canonical snapshot:", canonical.snapshot.sha256)
print("Greek snapshot:", target.snapshot_sha256)
print("Greek comparison-string set:", manifest["greek_target"]["comparison_string_sha256"])

# %% [markdown]
# ## 2. State of prior source calibrations
#
# Patten retained a narrow longer-form residual under higher-order controls;
# EEBO showed a small broad effect sensitive to source composition; Salesbury
# was broadly null-like with no long exact match and no candidate-level FWER
# below about .31. These source-specific probabilities are not directly
# comparable measures of language relationship because their target universes
# differ in size, structure, and transmission history.

# %% [markdown]
# ## 3. Frozen Stephanus source
#
# The source is the pinned public-domain Unicode transcription already used in
# Milestone 3. Its 17,269 native surface types map to 17,269 unique comparison
# strings; the null does not reacquire, lemmatize, or filter the target.

# %%
display(pd.Series({
    "title": manifest["greek_target"]["title"],
    "source ID": manifest["greek_target"]["source_id"],
    "artifact ID": manifest["greek_target"]["artifact_id"],
    "resolved commit": manifest["greek_target"]["artifact_version"],
    "artifact license": manifest["greek_target"]["artifact_license"],
    "artifact SHA-256": manifest["greek_target"]["artifact_sha256"],
    "raw tokens": manifest["greek_target"]["raw_token_count"],
    "raw/native types": manifest["greek_target"]["raw_type_count"],
    "unique comparison strings": manifest["greek_target"]["unique_comparison_count"],
    "comparison view": f'{target.view_id} v{target.view_version}',
    "population SHA-256": target.snapshot_sha256,
    "comparison-string SHA-256": manifest["greek_target"]["comparison_string_sha256"],
    "Milestone 3 manifest SHA-256": target.multisource_manifest_sha256,
}, name="frozen source provenance"))

# %% [markdown]
# ## 4. Greek transliteration audit
#
# `greek_orthographic_transliteration_v1` casefolds and decomposes Unicode,
# transliterates alpha–omega through one explicit table, maps both sigma forms
# to `s`, removes accents/smooth breathing/diaeresis, represents rough breathing
# with `h` (`rh` for rho), and preserves iota subscript as appended `i`.
# Punctuation is ignored. Long eta/omega are written `ē`/`ō`; theta, phi, chi,
# and psi are `th`, `ph`, `ch`, and `ps`; upsilon is `y`.
#
# The frozen transcription itself is simpler than the view supports: it is
# lowercase and unaccented, with no combining marks, breathing, diaeresis, iota
# subscript, apostrophe, or token-internal punctuation. Both medial and final
# sigma occur. No implementation bug or target correction was found.

# %%
display(pd.Series({
    "book files": audit["book_file_count"],
    "verse lines": audit["verse_line_count"],
    "uppercase characters": audit["uppercase_character_count"],
    "combining marks": sum(audit["combining_mark_counts"].values()),
    "medial sigma": audit["medial_sigma_count"],
    "final sigma": audit["final_sigma_count"],
    "transliteration collisions": audit["transliteration_collision_count"],
    "implementation bug found": audit["implementation_bug_found"],
}, name="artifact audit"))
display(pd.DataFrame(audit["samples"]))

# %% [markdown]
# ## 5. Frozen observed-before-null candidate set
#
# Milestone 6 froze this tracked table before Greek null scoring: every
# Milestone 3 canonical Greek row with Enochian length at least four and edit
# similarity at least .80. These are not discoveries of notebook 07.

# %%
display(pd.Series({
    "frozen rows": len(observed),
    "distinct canonical forms": observed.canonical_id.nunique(),
    "criterion": manifest["candidate_freeze"]["criterion"],
    "tracked SHA-256": manifest["candidate_freeze"]["sha256"],
    "copied artifact SHA-256": sha256_file(run.observed_before_null_path)[0],
    "created before null scoring": manifest["candidate_freeze"]["created_before_null_scoring"],
}, name="pre-null freeze"))
display(observed[[
    "canonical_form", "enochian_gloss_display", "external_native_forms_json",
    "external_comparison_form", "edit_similarity", "external_locators_json",
    "candidate_state",
]].head(15))

# %% [markdown]
# ## 6. Canonical Enochian population
#
# The population is the same 937-form content-addressed dictionary snapshot.
# Keys, occurrence counts, roots, gloss semantics, and established variants are
# absent from scoring and null generation.

# %%
display(pd.Series({
    "canonical forms": len(canonical.entries),
    "canonical snapshot SHA-256": canonical.snapshot.sha256,
    "length distribution": dict(sorted(Counter(baseline.word_length).items())),
    "substitution representations": 0,
}, name="canonical population"))

# %% [markdown]
# ## 7. Second-order Enochian null
#
# The unchanged unsmoothed generator uses explicit word boundaries and observed
# second-order transitions, conditions exactly on every canonical slot length,
# and resamples duplicates from the same conditioned distribution. Greek never
# enters fitting. Seed 93 and replicate indices 0–999 reproduce the same child
# seeds and collision-rejection counts used for English and Welsh.

# %%
generator = manifest["generator"]
display(pd.Series({
    "model": generator["model_id"],
    "version": generator["version"],
    "smoothing": generator["smoothing"],
    "backoff": generator["backoff"],
    "length conditioning": generator["length_conditioning"],
    "master seed": manifest["master_seed"],
    "replicates": manifest["replicate_count"],
    "synthetic slots": manifest["performance"]["synthetic_slots"],
    "total duplicate rejections": generator["total_collision_rejections"],
    "external information used": generator["external_information_used"],
    "prior child seeds identical": generator["previous_reference_verification"]["child_seeds_identical"],
    "prior rejection counts identical": generator["previous_reference_verification"]["collision_rejections_identical"],
}, name="null definition"))
display(pd.Series(generator["benchmark_structural_diagnostics"], name="10-replicate structural TV means"))

# %% [markdown]
# ## 8. Runtime and validation
#
# Full maxima are exact. The optimized search was checked against exhaustive
# RapidFuzz scoring for the real lexicon; length bounds only exclude targets
# whose maximum possible normalized score cannot improve the current best.
# Synthetic query strings recurring across replicates are scored once.

# %%
performance = manifest["performance"]
with np.load(run.maxima_path, allow_pickle=False) as arrays:
    validation = {
        "maxima matrix": tuple(arrays["best_similarity"].shape),
        "length vector identical": np.array_equal(arrays["word_lengths"], baseline.word_length.to_numpy()),
        "unique child seeds": len(set(arrays["child_seeds"].tolist())),
        "minimum duplicate rejections": int(arrays["collision_rejections"].min()),
        "maximum duplicate rejections": int(arrays["collision_rejections"].max()),
    }
display(pd.Series({
    "logical real comparisons": performance["real_logical_comparisons"],
    "real exhaustive-reference seconds": performance["real_exhaustive_reference_seconds"],
    "real optimized seconds": performance["real_optimized_seconds"],
    "10-replicate total seconds": performance["benchmark_total_seconds"],
    "projected 1000 seconds without reuse": performance["projected_1000_seconds_without_cross_replicate_reuse"],
    "full generation seconds": performance["full_generation_seconds"],
    "full matching seconds": performance["full_matching_seconds"],
    "full runtime seconds": performance["full_runtime_seconds_excluding_target_load"],
    "unique synthetic strings scored": performance["unique_synthetic_forms_scored"],
}, name="exact-search benchmark"))
display(pd.Series(validation, name="persisted validation"))

# %% [markdown]
# ## 9. Global Greek calibration
#
# These seven endpoints were frozen before inspection. Larger values are the
# resemblance direction; empirical probabilities use `(1 + null >= real)/1001`.

# %%
display(global_summary[[
    "statistic", "real_value", "null_mean", "null_median",
    "null_standard_deviation", "null_percentile_2_5",
    "null_percentile_97_5", "empirical_probability",
]])

# %%
plot_specs = [
    ("mean_nearest_similarity", "Mean nearest similarity"),
    ("tail_count_ge_0_80", "Count with similarity ≥ .80"),
    ("exact_match_word_count", "Exact-match word count"),
]
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for axis, (column, title) in zip(axes, plot_specs):
    axis.hist(replicates[column], bins=25, color="#7895b2", alpha=.85)
    real = manifest["real_statistics"][column]
    axis.axvline(real, color="#9b2226", linewidth=2, label=f"real = {real:.4g}")
    axis.set_title(title); axis.set_ylabel("Null lexicons"); axis.legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# The Greek landscape is globally ordinary under this null. The mean is mildly
# above its null mean (`p≈.219`), while all count endpoints, the invariant .60
# median, and the single length-at-least-five exact match remain within their
# null ranges.

# %% [markdown]
# ## 10. Length effects

# %%
display(length_summary[[
    "length", "word_count", "real_exact_match_count",
    "null_expected_exact_match_count", "real_count_ge_0_80",
    "null_expected_count_ge_0_80", "real_mean_nearest_similarity",
    "null_mean_nearest_similarity", "null_replicate_mean_percentile_2_5",
    "null_replicate_mean_percentile_97_5",
]])

# %%
fig, axis = plt.subplots(figsize=(10, 5))
axis.fill_between(
    length_summary.length,
    length_summary.null_replicate_mean_percentile_2_5,
    length_summary.null_replicate_mean_percentile_97_5,
    color="#7895b2", alpha=.22, label="null replicate-mean 95% interval",
)
axis.plot(length_summary.length, length_summary.null_mean_nearest_similarity,
          marker="o", color="#325d79", label="null mean")
axis.plot(length_summary.length, length_summary.real_mean_nearest_similarity,
          marker="o", color="#9b2226", label="real mean")
axis.set(xlabel="Canonical Enochian length", ylabel="Mean nearest Greek similarity",
         title="Length-stratified real and second-order-null resemblance")
axis.legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 11. Candidate-level calibration and same-length FWER
#
# `p_length` pools all synthetic words of the same length. `p_length_fwer`
# instead asks how often a complete null lexicon contains at least one word of
# that length scoring at least this well. The latter accounts for inspecting
# every Enochian word of the same length.

# %%
candidate_columns = [
    "canonical_form", "enochian_gloss_display", "word_length",
    "best_native_greek_form", "best_greek_transliteration", "edit_distance",
    "best_edit_similarity", "length_conditioned_tail_probability",
    "same_length_fwer_probability", "token_frequency", "source_locators_json",
    "candidate_status",
]
lowest_tail = candidates.sort_values([
    "length_conditioned_tail_probability", "same_length_fwer_probability", "canonical_form"
])
lowest_fwer = candidates.sort_values([
    "same_length_fwer_probability", "length_conditioned_tail_probability", "canonical_form"
])
display(Markdown("**Lowest descriptive same-length tails**")); display(lowest_tail[candidate_columns].head(20))
display(Markdown("**Lowest same-length familywise probabilities**")); display(lowest_fwer[candidate_columns].head(20))
display(pd.Series({
    "minimum p_length": candidates.length_conditioned_tail_probability.min(),
    "minimum p_length_fwer": candidates.same_length_fwer_probability.min(),
    "rows with p_length_fwer <= .05": int((candidates.same_length_fwer_probability <= .05).sum()),
}, name="candidate calibration"))

global_extremeness = global_candidate_extremeness(
    "second_order_markov_null_v1",
    baseline.best_edit_similarity.to_numpy(),
    baseline.word_length.to_numpy(),
    run.maxima,
    slot_specific=False,
)
display(pd.Series(global_extremeness, name="optional global minimum-tail diagnostic"))

# %%
fig, axis = plt.subplots(figsize=(8, 5))
axis.scatter(candidates.length_conditioned_tail_probability,
             candidates.same_length_fwer_probability,
             c=candidates.word_length, cmap="viridis", alpha=.7)
axis.set(xlabel="Descriptive same-length tail probability",
         ylabel="Same-length familywise probability",
         title="Individual versus familywise candidate calibration")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 12. `CHRISTEOS → χριστος / christos`
#
# This pair was explicitly frozen before the null. The Stephanus transcription
# supplies the unaccented surface spelling `χριστος`; transliteration v1 gives
# `christos`. The form corresponds to accented `χριστός`, the nominative
# masculine singular title/name, but the digital source provides neither accent
# nor lemma/morphology fields. That source identity is separate from the
# Enochian dictionary gloss `let there be`.

# %%
christ = candidates[candidates.canonical_form.str.upper().eq("CHRISTEOS")].iloc[0]
christ_verses = json.loads(christ.source_locators_json)
display(pd.Series({
    "Enochian": christ.canonical_form.upper(),
    "all Enochian senses": christ.enochian_gloss_display,
    "native Stephanus form": christ.best_native_greek_form,
    "frozen transliteration": christ.best_greek_transliteration,
    "source occurrences": christ.token_frequency,
    "books/documents": christ.document_frequency,
    "verse locators (first 12)": christ_verses[:12],
    "source context": christ.source_context,
    "raw edit distance": christ.edit_distance,
    "normalized similarity": christ.best_edit_similarity,
    "p_length": christ.length_conditioned_tail_probability,
    "p_length_fwer": christ.same_length_fwer_probability,
    "candidate state": christ.candidate_status,
}, name="frozen CHRISTEOS pair"))

# %% [markdown]
# `CHRISTEOS → christos` remains unusual under this source-specific candidate
# calibration: `p_length≈0.000083` and same-length FWER `≈0.001998`. These are
# conditional probabilities under the fixed Greek target/null—not probabilities
# of historical derivation, and not a blind-discovery claim.

# %% [markdown]
# ## 13. Algorithmically extreme Greek candidates
#
# The following selections use only frozen numeric fields. Meanings, native
# forms, and verse contexts are attached afterward.

# %%
long_exact = candidates[(candidates.exact_match) & (candidates.word_length >= 5)]
strong_long = candidates[(~candidates.exact_match) & (candidates.word_length >= 5)].sort_values(
    ["best_edit_similarity", "canonical_form"], ascending=[False, True]
)
unexpected = lowest_fwer[
    lowest_fwer.candidate_status.ne("observed_before_greek_null")
].head(12)
display(Markdown("**Long exact matches**")); display(long_exact[candidate_columns])
display(Markdown("**Strong non-exact matches, length ≥ 5**")); display(strong_long[candidate_columns].head(20))
display(Markdown("**Lowest FWER rows not present in the frozen ≥.80 candidate table**")); display(unexpected[candidate_columns])

# %% [markdown]
# `PRAGMA → πραγμα/pragma` is the sole long exact match and also survives
# same-length FWER (`≈.038`). The lower-ranked “unexpected” rows are selected
# algorithmically but generally have modest absolute similarities; sparse long
# length strata can yield low descriptive tails without a strong lexical match.

# %% [markdown]
# ## 14. Shared biblical/transmission candidates
#
# `χριστος/christos` and Patten `CHRISTVS/christvs` belong to the same historical
# lexical/transmission family. English `Christos`/`christens` belongs to related
# Christian vocabulary. Their appearances are therefore not independent
# confirmations and their source-specific probabilities must not be combined.

# %%
display(pd.DataFrame([
    {"source": "Patten", "Enochian": "CHRISTEOS", "external form": "CHRISTVS / christvs", "status": "shared biblical transmission candidate"},
    {"source": "EEBO English", "Enochian": "CHRISTEOS", "external form": "Christos; canonical nearest tie includes christens", "status": "related transmission vocabulary"},
    {"source": "Stephanus Greek", "Enochian": "CHRISTEOS", "external form": "χριστος / christos", "status": "shared biblical transmission candidate"},
]))

# %% [markdown]
# ## 15. Interpretation
#
# Canonical Enochian does **not** exhibit a globally unusual formal-resemblance
# landscape against the frozen Stephanus transliteration target under the
# second-order null. Global counts, mean, median, and long exact-match count are
# ordinary. Length-stratified means do not support a broad Greek effect.
#
# Two discrete rows remain unusual after same-length inspection opportunity:
# `CHRISTEOS → χριστος/christos` and exact `PRAGMA → πραγμα/pragma`. They are
# suitable for human/transmission-family review, not claims of Greek derivation.
# The principal view caveat is orthographic: transliteration v1 is an explicit
# comparison hypothesis and not reconstructed pronunciation. No post-result
# transliteration sensitivity was added.

# %% [markdown]
# ## 16. Reproducibility and consequences for review

# %%
display(pd.DataFrame([
    {"artifact": name, "path": item["path"], "SHA-256": item["sha256"]}
    for name, item in manifest["outputs"].items()
]))
display(pd.Series({
    "run identity": manifest["run_identity_sha256"],
    "Git commit": manifest["git_commit"],
    "generated at": manifest["generated_at"],
    "metric version": manifest["search"]["metric_version"],
    "matching implementation": manifest["search"]["implementation"],
    "comparison view": f'{target.view_id} v{target.view_version}',
    "replicates complete": manifest["replicate_count"],
}, name="run provenance"))

# %% [markdown]
# Unless a later review identifies a concrete Greek source/view defect, the next
# milestone should be **08_candidate_review_and_transmission_families**: a human-
# reviewed calibrated candidate set spanning Patten, English, Welsh, and Greek.
# Latin/Hebrew expansion, variant-arm nulls, LingPy scoring, and LingRex
# correspondence inference are not begun here.
