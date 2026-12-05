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
# # Multi-source lexical-echo discovery
#
# ## 1. Research question and status
#
# Outside Patten's proper-name-heavy vocabulary, what formal resemblance
# candidates emerge when canonical Enochian and independently established
# one-step Enochian representations are searched against period-constrained
# English, Salesbury Welsh, Stephanus Greek, a Latin textual-tradition proxy,
# and a Hebrew textual-language proxy?
#
# This is **exploratory discovery**, not confirmation. It reports strings worth
# human inspection. It does not establish borrowing, cognacy, etymology,
# intentional construction, historical source use, or statistical significance.
# Meanings, frequency, morphology, and context are attached only after formal
# retrieval and have zero effect on scores or ranks.
#
# Patten is not treated as evidence of a general Enochian tendency to resemble
# historical vocabulary. Its broad `null_v0` shift was largely weakened by the
# first-order Markov control. The separate `03b` sidecar finds that the two
# previously frozen longer-form residuals survive an unsmoothed second-order
# control; that narrower result motivates follow-up but does not establish
# historical causation or calibrate any source arm below.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display

from enochian_lm.lexical_echoes import config
from enochian_lm.lexical_echoes.discovery import (
    METRIC_VERSION,
    REPRESENTATION_VERSION,
    create_canonical_snapshot,
)
from enochian_lm.lexical_echoes.higher_order_null import load_higher_order_run
from enochian_lm.lexical_echoes.multisource_discovery import (
    MULTISOURCE_RUN_ID,
    load_multisource_candidates,
    show_multisource_pair,
)
from enochian_lm.lexical_echoes.sources import load_source_manifest

pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 100)
pd.set_option("display.width", 240)

RUN = config.RUNS_ROOT / MULTISOURCE_RUN_ID
manifest = json.loads((RUN / "run_manifest.json").read_text(encoding="utf-8"))
higher_order = load_higher_order_run()
source_summary = pd.read_csv(RUN / "source_population_summary.csv")
known = pd.read_csv(RUN / "known_before_analysis.csv")
random_qc = pd.read_csv(RUN / "seed_93_quality_control.csv")
unexpected = pd.read_csv(RUN / "unexpected_high_ranking_candidates.csv")
recurrence = pd.read_csv(RUN / "cross_source_recurrence.csv")

assert manifest["scientific_status"] == "exploratory_discovery_not_confirmation"
assert manifest["maximum_substitutions"] == 1
assert manifest["metric_version"] == METRIC_VERSION
assert manifest["representation_version"] == REPRESENTATION_VERSION
assert higher_order.manifest["methodological_status"] == "surgical_follow_up_with_two_frozen_primary_endpoints"

# %% [markdown]
# ## 2. Why source arms remain independent
#
# Each source differs in size, tokenization, orthography, script, and lexical
# function. Top-20 retrieval is therefore performed independently for every
# source arm and comparison view. No global vocabulary or cross-source rank
# exists. Raw candidate counts below are descriptive and must not be read as a
# comparison of languages; matched source-specific nulls are future work.

# %%
display(source_summary[[
    "source_id", "language", "source_role", "raw_records", "raw_tokens",
    "clean_comparison_forms", "comparison_views", "excluded",
]].style.format({"raw_records": "{:,}", "raw_tokens": "{:,}", "clean_comparison_forms": "{:,}"}))

# %% [markdown]
# ## 3. Historical/source-role matrix
#
# `historically_proximate`, `historically_plausible`, and
# `textual_tradition_proxy` are categorical study roles, not numerical claims
# about likelihood. Dee and Kelley evidence remains separately recorded; an
# `unknown` value is not silently upgraded from general plausibility.

# %%
source_manifest = load_source_manifest()
role_rows = []
for source in source_manifest.sources:
    role_rows.append({
        "source_id": source.source_id,
        "title": source.source_metadata.title,
        "year_or_period": source.source_metadata.dating.exact_year or source.source_metadata.dating.period.label,
        "language": source.source_metadata.language,
        "source_role": source.experimental_design.source_role.value,
        "dee_competence": source.historical_evidence.dee.competence.value,
        "dee_exposure": ", ".join(item.value for item in source.historical_evidence.dee.exposure),
        "kelley_competence": source.historical_evidence.kelley.competence.value,
        "kelley_exposure": ", ".join(item.value for item in source.historical_evidence.kelley.exposure),
    })
display(pd.DataFrame(role_rows))

# %% [markdown]
# ## 4. External acquisition provenance
#
# Every acquired artifact is pinned by a release/commit where available and by
# SHA-256. The nine EEBO bulk archives jointly implement one English source
# arm; they are not nine independent corpora.

# %%
artifact_rows = []
for source_id, artifacts in manifest["source_artifacts"].items():
    for artifact in artifacts:
        artifact_rows.append({"source_id": source_id, **artifact})
artifacts = pd.DataFrame(artifact_rows)
display(artifacts)

# %% [markdown]
# ## 5. Source population audits
#
# EEBO's 1,986 metadata-eligible documents resolve to 1,933 English TEI texts;
# 53 are explicitly non-English and remain excluded. Salesbury structurally
# contains 7,019 word entries; three have empty `<form>` elements and cannot
# become comparison forms. No arbitrary source sample is used.

# %%
audit = source_summary[[
    "source_id", "raw_records", "raw_tokens", "clean_comparison_forms",
    "excluded", "character_inventory", "length_distribution", "audit",
]].copy()
display(audit)

fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(source_summary["source_id"], source_summary["clean_comparison_forms"])
ax.set_yscale("log")
ax.set_ylabel("unique comparison forms (log scale)")
ax.set_title("Independent source-arm search-space sizes")
ax.tick_params(axis="x", rotation=40)
plt.tight_layout()
plt.show()

# %% [markdown]
# Corpus frequency is retained as inspection metadata, not as a ranking input.
# The distributions below show how strongly the corpus sources differ before
# any comparison with Enochian.

# %%
frequency_summary = source_summary[[
    "source_id", "raw_tokens", "raw_records", "clean_comparison_forms",
]].copy()
frequency_summary["tokens_per_raw_type"] = (
    frequency_summary["raw_tokens"] / frequency_summary["raw_records"]
)
display(frequency_summary)

# %% [markdown]
# ## 6. Comparison views
#
# Latin-script sources use NFC, Unicode casefolding, and alphabetic-character
# retention only. They do not modernize `u/v`, `i/j`, thorn, yogh, or Welsh
# spelling. Greek uses one explicit orthographic romanization; Hebrew preserves
# pointed and unpointed source forms and searches one explicit written-
# consonant romanization. These are orthographic comparison hypotheses, not
# reconstructed pronunciations. The source form always remains beside the
# derived view.

# %%
view_rows = source_summary[["source_id", "language", "comparison_views", "clean_comparison_forms"]]
display(view_rows)
print("Number of searched views by source:")
display(view_rows.assign(view_count=view_rows["comparison_views"].map(lambda value: len(json.loads(value)))))

# %% [markdown]
# ## 7. Frozen Enochian population
#
# The Enochian side is the same 937-entry canonical dictionary snapshot used by
# the Patten experiments. Keys occurrences, inferred roots, context, and
# frequency are not consulted. The second arm contains canonical forms plus one
# directly applicable established rule, with confidence, direction, source,
# and all duplicate derivation paths preserved.

# %%
canonical = create_canonical_snapshot()
enochian_audit = pd.DataFrame({
    "measure": [
        "canonical entries", "unique canonical forms", "snapshot SHA-256",
        "one-step representation records", "unique representation forms",
        "canonical forms with variants",
    ],
    "value": [
        len(canonical.entries), canonical.unique_form_count, canonical.snapshot.sha256,
        manifest["representation_audit"]["representation_records"],
        manifest["representation_audit"]["unique_representation_forms"],
        manifest["representation_audit"]["canonical_forms_with_variants"],
    ],
})
display(enochian_audit)
display(pd.DataFrame({
    "first_10": [entry.canonical_form for entry in canonical.entries[:10]],
    "last_10": [entry.canonical_form for entry in canonical.entries[-10:]],
}))

# %% [markdown]
# ## 8. Canonical retrieval by source
#
# The same normalized Levenshtein, bigram set-Jaccard, and trigram set-Jaccard
# metrics are frozen across source arms. Consonant-skeleton similarity is
# retained as a diagnostic field but does not add another top-N retrieval list
# here. Scores are never combined.

# %%
canonical_counts = source_summary[[
    "source_id", "canonical_comparisons", "canonical_candidate_rows",
    "canonical_exact_matches", "canonical_forms_ge_0_80",
]].copy()
display(canonical_counts.style.format({
    "canonical_comparisons": "{:,}", "canonical_candidate_rows": "{:,}",
}))

# %% [markdown]
# ## 9. Established one-step representations by source
#
# The variant arm searches 8,193 provenance-bearing representation records
# (8,156 unique strings). It applies at most one authoritative character or
# sequence rule, respects declared direction, and does not recurse. All
# confidence levels remain available for exploratory filtering.

# %%
variant_counts = source_summary[[
    "source_id", "variant_comparisons", "variant_candidate_rows",
    "variant_exact_matches", "variant_forms_ge_0_80",
]].copy()
display(variant_counts.style.format({
    "variant_comparisons": "{:,}", "variant_candidate_rows": "{:,}",
}))
display(pd.DataFrame(
    manifest["representation_audit"]["confidence_distribution"],
    columns=["confidence", "derived representation records"],
))

# %% [markdown]
# ## 10. Human inspection helpers
#
# `load_multisource_candidates()` returns source-separated results and therefore
# cannot pool ranks. `show_multisource_pair()` expands one stable candidate ID
# into Enochian, external-source, and formal-comparison sections. The compact
# demonstration below uses ordinary retrieved `NAZARTH` rows.

# %%
def compact(rows, limit=3):
    selected = []
    for source_id, source_rows in rows.items():
        for row in source_rows[:limit]:
            selected.append({
                "source": source_id,
                "Enochian": row["canonical_form"],
                "meaning": row["enochian_gloss_display"],
                "representation": row["representation_form"],
                "external native": ", ".join(json.loads(row["external_native_forms_json"])[:3]),
                "comparison": row["external_comparison_form"],
                "view": row["comparison_view_id"],
                "edit": float(row["edit_similarity"]),
                "edit rank": row["edit_rank"],
                "context": (json.loads(row["external_contexts_json"]) or [None])[0],
            })
    return pd.DataFrame(selected)

nazarth_by_source = load_multisource_candidates("NAZARTH")
display(compact(nazarth_by_source, limit=1))

# %%
pair_id = known.loc[
    (known["canonical_form"].str.upper() == "NAZARTH")
    & (known["source_id"] == "leme_patten_1575")
    & (known["experiment_arm"] == "canonical_only"),
    "candidate_id",
].iloc[0]
display(show_multisource_pair(pair_id))

# %% [markdown]
# ## 11. Known-before-analysis examples
#
# These six forms remain ordinary retrieval queries. They are not manually
# inserted and are not blind discoveries. The table shows each source's best
# canonical result and best one-step-derived result. A source lacking a desired
# outside form is allowed to say so naturally.

# %%
known_columns = [
    "canonical_form", "enochian_gloss_display", "source_id", "experiment_arm",
    "representation_form", "representation_type", "rule_confidences",
    "external_native_forms_json", "external_comparison_form", "edit_similarity",
    "edit_rank", "bigram_similarity", "trigram_similarity",
    "external_contexts_json",
]
display(known[known_columns].sort_values([
    "canonical_form", "source_id", "experiment_arm", "representation_type",
]))

# %% [markdown]
# The independently established sequence rule exposes `PRG → PURG` at high
# confidence. In the complete English arm, `purge` appears naturally at edit,
# bigram, and trigram rank 5 for that representation; an exact diplomatic
# surface type `purg` ranks first. This is provenance-bearing exploratory
# retrieval, not a semantic or historical claim.

# %%
prg_rows = load_multisource_candidates("PRG", arm="established_variants_one_step")[
    "eebo_tcp_pre1584_english"
]
prg_purg = pd.DataFrame([
    row for row in prg_rows
    if row["representation_form"] == "purg"
    and row["external_comparison_form"] in {"purg", "purge"}
])
display(prg_purg[[
    "canonical_form", "enochian_gloss_display", "representation_form",
    "derivations_json", "external_native_forms_json", "external_comparison_form",
    "edit_similarity", "edit_rank", "bigram_rank", "trigram_rank",
    "external_contexts_json",
]])

# %% [markdown]
# ## 12. Unexpected high-ranking candidates
#
# These rows are selected mechanically from each source's edit-rank-1 results
# (length at least four), excluding the six motivating forms. They are
# high-ranking exploratory candidates, not findings. Source explanations and
# contexts are displayed only after selection.

# %%
unexpected_columns = [
    "source_id", "experiment_arm", "canonical_form", "enochian_gloss_display",
    "representation_form", "rule_confidences", "external_native_forms_json",
    "external_comparison_form", "edit_similarity", "bigram_similarity",
    "trigram_similarity", "external_contexts_json",
]
display(unexpected[unexpected_columns].groupby(
    ["source_id", "experiment_arm"], group_keys=False
).head(8))

# %% [markdown]
# ## 13. Deterministic unsuspected-word quality control
#
# A seed-93 sample of canonical words is shown to resist inspecting only the
# motivating examples. It is a qualitative pipeline check, not a statistical
# sample or inferential test.

# %%
display(random_qc[known_columns].sort_values([
    "canonical_form", "source_id", "experiment_arm", "representation_type",
]))

# %% [markdown]
# ## 14. Descriptive cross-source recurrence
#
# The frozen browsing criterion is canonical length ≥4 and edit similarity
# ≥0.80 in at least two source arms. Shared biblical and learned transmission
# means recurrence is not independent confirmation: `Nazareth`, for example,
# can recur through Greek/Latin/English transmission rather than separate
# origins. No correspondence model or candidate-family clustering is fit here.

# %%
recurrence_display = recurrence.copy()
recurrence_display["matches"] = recurrence_display["matches_json"].map(json.loads)
display(recurrence_display.sort_values(
    ["source_count", "canonical_form"], ascending=[False, True]
).head(40)[["canonical_form", "source_count", "matches", "status"]])

# %% [markdown]
# ## 15. LingPy integration status
#
# LingPy 2.6.14 is available only through a narrow adapter around public
# `ipa2tokens`, `tokens2class`, and `pw_align` APIs for explicitly supplied
# phonetic sequences. No source in this milestone supplies a defensible shared
# phonetic representation, so no diagnostic alignment is manufactured here.
# LingPy has no role in candidate generation or ranking. LingRex is not used;
# correspondence inference requires a reviewed, source-calibrated, frozen
# candidate set and an explicit training/held-out design.

# %%
display(pd.Series({
    "LingPy version": manifest["lingpy_version"],
    "affects primary ranking": manifest["lingpy_affects_ranking"],
    "diagnostic alignments produced": False,
    "LingRex used": manifest["lingrex_used"],
}, name="status"))

# %% [markdown]
# ## 16. Interpretation limits and next use
#
# The current Patten calibration state is narrower than the original unigram
# result: first-order adjacent-character structure explains much of the broad
# similarity shift, while the frozen long-exact and seven-letter ≥.80 tails
# remain unusual under the tested second-order model. This is a Patten-only
# result. It neither predicts a general cross-language effect nor calibrates
# English, Welsh, Greek, Latin, or Hebrew.
#
# This run supplies source-separated candidates and provenance for human review.
# It does not compare candidate counts inferentially across differently sized
# sources, and it does not treat repeated biblical forms as independent
# evidence. A later confirmation stage must reproduce each source's vocabulary,
# each transliteration/view, all top-N opportunities, and the canonical versus
# one-step-representation search space.
#
# The broad English arm is the largest and most productive source for exact and
# near-exact surface matches, but also has the largest accidental-search space
# and visible OCR/transcription noise. It therefore most urgently needs its own
# matched null calibration. Greek and Latin show recurring biblical
# transmission families; transliteration sensitivity should precede any claim
# based on those derived views. Welsh and Hebrew remain useful independent
# descriptive arms with smaller/different search spaces.

# %% [markdown]
# ## 17. Reproducibility

# %%
higher_order_primary = pd.DataFrame(higher_order.manifest["primary_inference"])
display(higher_order_primary[[
    "statistic", "real_value", "null_mean", "null_percentile_2_5",
    "null_percentile_97_5", "empirical_probability",
]])

reproducibility = {
    "run": manifest["experiment"],
    "git_commit": manifest["git_commit"],
    "canonical_snapshot_sha256": manifest["canonical_snapshot_sha256"],
    "substitution_resource_hashes": manifest["substitution_resource_hashes"],
    "metric_version": manifest["metric_version"],
    "representation_version": manifest["representation_version"],
    "maximum_substitutions": manifest["maximum_substitutions"],
    "top_n": manifest["top_n_per_source_view_metric"],
    "runtime_seconds": manifest["runtime_seconds"],
    "output_hash_count": len(manifest["outputs"]),
    "Patten_higher_order_manifest": str(higher_order.manifest_path),
    "Patten_higher_order_model": higher_order.manifest["model_id"],
}
display(pd.Series(reproducibility))
