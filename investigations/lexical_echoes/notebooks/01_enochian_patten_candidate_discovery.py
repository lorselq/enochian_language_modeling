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
# # Enochian–Patten exploratory candidate discovery
#
# This notebook is the human-inspection view of the already completed
# Enochian–Patten exploratory run. It loads the checksum-verified candidate
# CSVs; it does **not** rerun retrieval. Formal scores and ranks remain upstream
# of every dictionary gloss and historical explanation shown here.
#
# The experiment is exploratory discovery, not evidence of significance,
# borrowing, cognacy, construction, or encoding. Keys occurrences, frequency,
# context, inferred roots, and semantic scoring are absent. TCP's pinned TEI is
# primary historical evidence; LEME is displayed separately as a secondary
# validation representation.

# %%
from collections import Counter
import html
import json

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import HTML, Markdown, display

from enochian_lm.lexical_echoes.discovery import load_default_populations
from enochian_lm.lexical_echoes.inspection import (
    INSPECTION_VIEW_VERSION,
    compact_candidate_rows,
    inspect_pair,
    load_default_patten_evidence_index,
    load_existing_exploratory_run,
)

pd.set_option("display.max_colwidth", 100)
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 200)

existing_run = load_existing_exploratory_run()
run_manifest = existing_run.manifest
canonical_candidates = pd.read_csv(existing_run.canonical_candidates_path)
variant_candidates = pd.read_csv(existing_run.established_variant_candidates_path)
canonical, external = load_default_populations()
patten_evidence = load_default_patten_evidence_index(external.lexemes)

print("Loaded frozen run:", existing_run.manifest_path)
print("Canonical candidate SHA-256:", existing_run.canonical_candidates_sha256)
print("Established-variant candidate SHA-256:", existing_run.established_variant_candidates_sha256)
print("Inspection view version:", INSPECTION_VIEW_VERSION)

# %% [markdown]
# ## Inspection helpers
#
# Broad tables shorten long source text mechanically and mark truncation with
# `…`; the underlying evidence remains complete. `show_pair()` displays the
# full TCP text and separate LEME evidence. Neither helper computes or changes a
# score.

# %%
def enriched_table(
    frame,
    *,
    limit=None,
    maximum_explanation_length=240,
    extra_columns=(),
    include_skeleton_forms=False,
):
    selected = frame if limit is None else frame.head(limit)
    records = compact_candidate_rows(
        selected.to_dict("records"),
        patten_evidence,
        maximum_explanation_length=maximum_explanation_length,
    )
    result = pd.DataFrame(records)
    standard = [
        "Enochian", "Enochian meaning", "Representation", "Representation type",
        "External form", "Patten TCP entry text", "Patten LEME explanation",
        "Edit", "Bigram", "Trigram", "Skeleton", "Exact", "Rule confidence",
        "Rule", "Source locator",
    ]
    if include_skeleton_forms:
        insert_at = standard.index("Skeleton") + 1
        standard[insert_at:insert_at] = ["Enochian skeleton", "External skeleton"]
    for column in extra_columns:
        result[column] = selected[column].tolist()
    return result[standard + list(extra_columns)]


def formal_sort(frame):
    """Existing score components in a deterministic display order; no composite."""
    return frame.sort_values(
        [
            "edit_similarity", "bigram_similarity", "trigram_similarity",
            "consonant_similarity", "length_difference", "external_form",
        ],
        ascending=[False, False, False, False, True, True],
    )


def show_candidates(
    form,
    frame=canonical_candidates,
    n=20,
    minimum_enochian_length=0,
    minimum_external_length=0,
    maximum_length_difference=None,
):
    rows = frame[frame.canonical_form.str.casefold() == form.casefold()].copy()
    rows = rows[
        (rows.enochian_length >= minimum_enochian_length)
        & (rows.external_length >= minimum_external_length)
    ]
    if maximum_length_difference is not None:
        rows = rows[rows.length_difference <= maximum_length_difference]
    return enriched_table(formal_sort(rows), limit=n)


def _source_text(label, value):
    display(Markdown(f"**{label}**"))
    if value:
        display(HTML(f"<pre style='white-space:pre-wrap'>{html.escape(str(value))}</pre>"))
    else:
        display(Markdown("*Not available in this representation.*"))


def show_pair(
    canonical_form,
    external_form,
    *,
    frame=canonical_candidates,
    representation_form=None,
    external_lexeme_id=None,
):
    relevant = frame[
        (frame.canonical_form.str.casefold() == canonical_form.casefold())
        & (frame.external_form.str.casefold() == external_form.casefold())
    ]
    inspection = inspect_pair(
        relevant.to_dict("records"),
        patten_evidence,
        canonical_form,
        external_form,
        representation_form=representation_form,
        external_lexeme_id=external_lexeme_id,
    )
    display(Markdown(f"### Enochian\n\nCandidate ID: `{inspection.candidate_id}`"))
    display(pd.DataFrame(inspection.enochian.fields, columns=["Field", "Value"]))
    patten_fields = dict(inspection.patten.fields)
    display(Markdown("### Patten"))
    display(
        pd.DataFrame(
            [
                (name, value)
                for name, value in inspection.patten.fields
                if name not in {"TCP entry text", "LEME secondary evidence"}
            ],
            columns=["Field", "Value"],
        )
    )
    _source_text("TCP historical entry text (primary transcription)", patten_fields["TCP entry text"])
    leme = patten_fields["LEME secondary evidence"]
    if leme:
        display(Markdown("**LEME historical explanation (secondary validation representation)**"))
        display(pd.DataFrame(leme))
    else:
        display(Markdown("**LEME secondary evidence:** *No reconciled entry.*"))
    display(Markdown("### Formal comparison"))
    display(pd.DataFrame(inspection.formal_comparison.fields, columns=["Field", "Value"]))
    return inspection

# %% [markdown]
# ## 1. Canonical Enochian population audit
#
# This is the content-addressed snapshot of `load_dictionary()`, not a new
# dictionary. All canonical senses are retained in source order for inspection;
# they never enter retrieval.

# %%
canonical_table = pd.DataFrame(
    {
        "canonical_id": entry.canonical_id,
        "canonical_form": entry.canonical_form,
        "enochian_gloss": "; ".join(sense.definition for sense in entry.senses),
        "structured_senses": [
            {"definition": sense.definition, "confidence": sense.confidence}
            for sense in entry.senses
        ],
        "dictionary_alternates": "; ".join(item.value for item in entry.alternates),
    }
    for entry in canonical.entries
)
print("Entries:", len(canonical.entries))
print("Unique canonical forms:", canonical.unique_form_count)
print("Character inventory:", " ".join(canonical.character_inventory))
print("Length distribution:", dict(canonical.length_distribution))
print("Snapshot SHA-256:", canonical.snapshot.sha256)
print("First 20:", canonical_table.canonical_form.head(20).tolist())
print("Last 20:", canonical_table.canonical_form.tail(20).tolist())
display(canonical_table.head(25))

# %%
canonical_table.canonical_form.str.len().value_counts().sort_index().plot.bar(
    title="Canonical Enochian form lengths", xlabel="characters", ylabel="entries"
)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 2. Patten `ExternalLexeme` audit
#
# V0 admits fully legible TCP heads only. Mechanical terminal-period
# segmentation retains the parent TCP locator, parent entry body, segment index,
# and any reconciled LEME entry. The sample below demonstrates those joins.

# %%
print(external.audit)
print("Dataset SHA-256:", external.snapshot.sha256)
external_examples = pd.DataFrame(
    {
        "external_lexeme_id": item.external_lexeme_id,
        "source_form": item.source_form,
        "source_headword": item.source_headword,
        "segment": f"{item.segment_index}/{item.segment_count}",
        "tcp_locator": item.raw_source_locator,
        "TCP entry text": patten_evidence[item.external_lexeme_id].tcp_entry_text,
        "LEME heads": "; ".join(x.raw_headword for x in item.leme_correspondences),
    }
    for item in external.lexemes
)
display(external_examples[external_examples.source_headword.str.count(r"\.") >= 2].head(20))

# %% [markdown]
# ## 3. Canonical-only candidate landscape
#
# The original run retained the union of independent top-20 edit, bigram,
# trigram, and consonant-skeleton lists for each canonical form. The complete
# matrix histograms below come from the original run manifest. No composite
# score is introduced.

# %%
canonical_arm = run_manifest["arms"]["canonical_only"]
print("Logical pair comparisons:", canonical_arm["logical_pair_comparisons"])
print("Exact case-insensitive pair matches:", canonical_arm["exact_pair_matches"])
print("Retained union rows:", canonical_arm["candidate_rows"])

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for axis, metric in zip(axes.flat, ["edit", "bigram", "trigram", "consonant"], strict=True):
    bins = canonical_arm["score_histograms"][metric]
    axis.plot([float(score) for score, _ in bins], [count for _, count in bins])
    axis.set(title=metric, xlabel="score", ylabel="pair count")
plt.suptitle("Canonical-only full-matrix score distributions")
plt.tight_layout()
plt.show()

# %%
metric_columns = ["edit_similarity", "bigram_similarity", "trigram_similarity", "consonant_similarity"]
for metric in metric_columns:
    display(Markdown(f"#### Top 20 globally by `{metric}`"))
    rows = canonical_candidates.sort_values(
        [metric, "length_difference", "canonical_form", "external_form"],
        ascending=[False, True, True, True],
    )
    display(enriched_table(rows, limit=20))

# %%
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for axis, metric in zip(axes.flat, metric_columns, strict=True):
    rank_column = metric.replace("_similarity", "_rank")
    nearest = canonical_candidates[canonical_candidates[rank_column] == 1][metric]
    axis.hist(nearest, bins=20)
    axis.set(title=metric, xlabel="nearest score", ylabel="canonical forms")
plt.suptitle("Per-word nearest-neighbor scores")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Browsable per-word and pair inspection
#
# `show_candidates()` defaults to a compact human-facing table.
# `show_pair()` exposes complete provenance and the full historical text without
# automatically judging the pair.

# %%
display(show_candidates("NAZARTH"))

# %%
amma_inspection = show_pair("AMMA", "Amma")

# %% [markdown]
# ### Exact canonical matches with meanings
#
# Length thresholds are browsing views over the unchanged result population.

# %%
exact_matches = canonical_candidates[canonical_candidates.exact_match].sort_values(
    ["enochian_length", "canonical_form", "external_form"],
    ascending=[False, True, True],
)
display(Markdown("#### All exact matches"))
display(enriched_table(exact_matches, extra_columns=("enochian_length",)))
for minimum in (4, 5):
    display(Markdown(f"#### Exact matches: Enochian length ≥ {minimum}"))
    display(enriched_table(exact_matches[exact_matches.enochian_length >= minimum], extra_columns=("enochian_length",)))

# %% [markdown]
# ### Strong canonical near-matches
#
# These tables use the frozen edit score and rank. They do not combine metrics
# or change which rows the run retained.

# %%
canonical_near = formal_sort(
    canonical_candidates[(~canonical_candidates.exact_match) & canonical_candidates.edit_rank.notna()]
)
for minimum in (4, 5):
    display(Markdown(f"#### Canonical edit candidates: Enochian length ≥ {minimum}"))
    display(enriched_table(canonical_near[canonical_near.enochian_length >= minimum], limit=50))

# %% [markdown]
# ## 5. Established-substitution representation audit
#
# This is the original one-step arm: canonical forms are always present, direct
# established rules may apply once, all confidence levels remain available, and
# no generated form recurses. The manifest audit is displayed rather than
# regenerating representations.

# %%
variant_arm = run_manifest["arms"]["established_variants_one_step"]
variant_audit = variant_arm["representation_audit"]
display(pd.DataFrame([variant_audit]))
derived_candidates = variant_candidates[
    variant_candidates.representation_type == "established_substitution_one_step"
].copy()
derived_representations = derived_candidates[
    ["canonical_form", "representation_form", "representation_derivations_json"]
].drop_duplicates()
print("Distinct retained derived representations:", len(derived_representations))
display(derived_representations.head(30))
display(derived_representations[derived_representations.canonical_form.str.casefold() == "prg"])

# %%
variant_counts = derived_representations.groupby("canonical_form").size()
variant_counts.plot.hist(bins=30, title="Retained derived one-step representations per canonical word")
plt.xlabel("derived representations")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Substitution-aware candidate landscape
#
# Canonical and derived representations remain visibly distinct. Provenance is
# decoded only for display; all formal values are loaded from the original CSV.

# %%
print("Representation records:", variant_audit["representation_records"])
print("Logical pair comparisons:", variant_arm["logical_pair_comparisons"])
print("Computed unique-form comparisons:", variant_arm["computed_unique_form_comparisons"])
print("Exact case-insensitive pair matches:", variant_arm["exact_pair_matches"])
print("Retained union rows:", variant_arm["candidate_rows"])
display(enriched_table(formal_sort(derived_candidates), limit=50))

# %% [markdown]
# ### High-confidence substitution-derived candidates

# %%
high_confidence = derived_candidates[
    derived_candidates.representation_derivations_json.str.contains(
        '"confidence":"high"', regex=False
    )
]
display(enriched_table(formal_sort(high_confidence), limit=100))

# %% [markdown]
# ### Longer consonant-skeleton matches
#
# Short ties remain in the underlying output. These views only make longer
# forms easier for a human to inspect.

# %%
skeleton_ranked = canonical_candidates[canonical_candidates.consonant_rank.notna()].sort_values(
    ["consonant_similarity", "edit_similarity", "length_difference", "canonical_form", "external_form"],
    ascending=[False, False, True, True, True],
)
for minimum in (4, 5):
    display(Markdown(f"#### Skeleton candidates: Enochian length ≥ {minimum}"))
    display(
        enriched_table(
            skeleton_ranked[skeleton_ranked.enochian_length >= minimum],
            limit=100,
            extra_columns=("enochian_length", "external_length"),
            include_skeleton_forms=True,
        )
    )

# %% [markdown]
# ## 7. Motivating examples — known before analysis
#
# These six forms are ordinary queries against the retained candidates. They
# may aid exploratory inspection but are not blind discoveries or confirmatory
# evidence. Missing external forms remain missing; no outside data is inserted.

# %%
motivating = ["PRG", "MADRID", "NAZARTH", "BABALON", "LONDOH", "EMNA"]
for form in motivating:
    display(Markdown(f"### {form}"))
    display(Markdown("**Best canonical rows**"))
    display(show_candidates(form, canonical_candidates, n=5))
    display(Markdown("**Best established one-step representation rows**"))
    display(show_candidates(form, derived_candidates, n=5))

# %%
prg_representations = derived_representations[
    (derived_representations.canonical_form.str.casefold() == "prg")
    & (derived_representations.representation_form.str.casefold().isin(["pirg", "purg"]))
]
display(prg_representations)
print(
    "Does Patten v0 contain comparison form 'purge'?",
    any(item.source_form.casefold() == "purge" for item in external.lexemes),
)

# %% [markdown]
# ### Deep views of representative motivating pairs

# %%
nazarth_inspection = show_pair("NAZARTH", "Nazareth")

# %%
babalon_inspection = show_pair("BABALON", "Babylon")

# %%
prg_inspection = show_pair(
    "PRG",
    "Perge",
    frame=derived_candidates,
    representation_form="PURG",
)

# %% [markdown]
# ## 8. High-ranking exploratory candidate curiosities
#
# The original selection logic is retained. The tables now foreground meanings,
# historical wording, formal components, and substitution provenance rather
# than internal JSON.

# %%
canonical_curiosities = canonical_candidates.sort_values(
    ["exact_match", "edit_similarity", "length_difference", "canonical_form", "external_form"],
    ascending=[False, False, True, True, True],
).head(100)
derived_curiosities = derived_candidates.sort_values(
    ["edit_similarity", "enochian_length", "length_difference", "canonical_form", "external_form"],
    ascending=[False, False, True, True, True],
).head(100)
skeleton_curiosities = canonical_candidates.sort_values(
    ["consonant_similarity", "enochian_length", "edit_similarity", "canonical_form", "external_form"],
    ascending=[False, False, False, True, True],
).head(100)

display(Markdown("### Exact/near-exact canonical candidates (first 25 of 100)"))
display(enriched_table(canonical_curiosities, limit=25))
display(Markdown("### Substitution-derived candidates (first 25 of 100)"))
display(enriched_table(derived_curiosities, limit=25))
display(Markdown("### Consonant-skeleton candidates (first 25 of 100)"))
display(enriched_table(skeleton_curiosities, limit=25))

# %% [markdown]
# ## 9. Frozen experiment identity
#
# Presentation enrichment adds only `inspection_view_version`. It does not alter
# the original snapshots, metrics, one-step substitution policy, candidate
# population, scores, or ranks.

# %%
configuration = run_manifest["configuration"]
provenance = {
    "experiment": run_manifest["experiment"],
    "methodological_status": run_manifest["methodological_status"],
    "original_generated_at": run_manifest["generated_at"],
    "original_git_commit": run_manifest["git_commit"],
    "Enochian snapshot SHA-256": run_manifest["datasets"]["enochian_canonical"]["sha256"],
    "Patten dataset SHA-256": run_manifest["datasets"]["patten_external_v0"]["sha256"],
    "canonical candidate CSV SHA-256": existing_run.canonical_candidates_sha256,
    "established-variant candidate CSV SHA-256": existing_run.established_variant_candidates_sha256,
    "metric version": configuration["metric_version"],
    "comparison-view version": configuration["view_version"],
    "representation version": configuration["representation_version"],
    "maximum substitutions": configuration["maximum_substitution_applications"],
    "inspection view version": INSPECTION_VIEW_VERSION,
}
display(pd.DataFrame(provenance.items(), columns=["Provenance field", "Value"]))
print("Candidate scores changed: no")
print("Candidate rankings changed: no")
print("Candidate populations changed: no")
print("Substitution generation changed: no")
