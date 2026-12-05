# Candidate review policy v1

Status: frozen before Milestone 8 adjudication  
Policy version: `candidate_review_policy_v1`  
Review schema version: `1`  
Reviewer: `human_guided_project_review`  

This policy governs synthesis of already frozen lexical-echo results. It does
not authorize new retrieval, scoring, null simulation, source acquisition, or
metric selection. Formal measurements are loaded from completed artifacts;
meanings and historical context are attached only afterward.

## Review-universe inclusion

An observation enters the deterministic review universe if it satisfies at
least one of these rules:

1. Its same-length familywise probability is at most `.05` in a completed
   canonical source calibration. Patten uses the frozen first-order-Markov
   candidate table because that is its completed candidate-level familywise
   calibration; the later second-order Patten experiment contributes its two
   frozen lexicon-level residual sets separately. English uses the full frozen
   target, with the clean/multidocument sensitivity retained as distinct view
   provenance when it crosses `.05`. Welsh and Greek use their frozen canonical
   candidate tables.
2. It is a Patten exact match of Enochian length at least five, or a length-seven
   Patten match with normalized edit similarity at least `.80`.
3. It is one of the forms frozen in the Patten higher-order exact-permutation
   audit (`NAZARTH`, `BABALON`, `NAHATH`, `SALMAN`, `ZAMRAN`).
4. Its Enochian form is one of the motivating forms known before analysis:
   `PRG`, `MADRID`, `NAZARTH`, `BABALON`, `LONDOH`, `EMNA`. Canonical source
   observations come from the frozen multisource known-before table. Latin and
   Hebrew rows remain explicitly uncalibrated context.
5. It was explicitly frozen/highlighted before its source-specific null and its
   same-length FWER is greater than `.20`. The required controls `PILZIN →
   Pildin`, `BABALON → Babylon`, and `ARTABAS → Artabas` are included even when
   another rule already includes the Enochian form.

The Patten residual and negative-control thresholds are not changed after
semantic inspection. The `PRG → PURG → purg/purge` representation is added only
as an `uncalibrated_variant_observation`; it cannot satisfy a calibrated rule.

## Formal evidence

- `familywise_extreme`: calibrated same-length FWER `<= .05`.
- `descriptively_unusual_only`: calibrated descriptive same-length tail `<=
  .05` but FWER `> .05`, or membership in a frozen Patten lexicon-level
  residual without candidate-level FWER `<= .05`.
- `null_like`: calibrated and neither condition above holds.
- `uncalibrated`: no source-specific canonical calibration applies, including
  Latin/Hebrew context and all substitution-derived observations.

Exact values remain primary; `.05` is an organizational class, not a natural
boundary. Semantic, historical, frequency, and source-context fields may not
alter formal class, score, rank, or probability.

## Historical evidence

The machine source role remains unchanged. Review annotations use these
non-numeric descriptors: `historically_proximate_source`,
`historically_plausible_source`, `textual_tradition_proxy`,
`shared_transmission`, and `unknown_exposure`. Multiple descriptors are stored
as JSON lists. No source observation is called statistically independent merely
because it appears in a different file or language.

## Semantic evidence

Allowed values are `clear_semantic_parallel`, `possible_semantic_parallel`,
`semantic_difference`, `no_interpretable_parallel`, and
`insufficient_source_evidence`. Every canonical dictionary sense is retained.
External meanings come only from frozen Patten/Salesbury explanations or frozen
source contexts. Missing lexical explanation is not filled from general
knowledge; it yields `insufficient_source_evidence` or a historical-research
flag.

## Review statuses and history

Allowed descriptors are `priority_followup_candidate`,
`formally_unusual_semantically_interesting`,
`formally_unusual_semantically_unrelated`, `shared_transmission_family`,
`routine_formal_match`, `source_representation_issue`,
`requires_historical_research`, and `insufficient_evidence`. Multiple values
are JSON-serialized. Each review record contains status, reason, UTC timestamp,
policy/review version, and reviewer. Later changes append to review history;
they do not overwrite prior decisions.

Historical-research priority is `high`, `medium`, `low`, or `none`. It is a
human workflow aid, not a probability or combined score.

## Transmission-family grouping

Families are grouped only when the external observations are defensibly the
same lexeme/name or a documented orthographic, transliteration, inflectional,
proper-name, or biblical transmission variant. Stable IDs use labels or content
hashes, never row order.

`Nazareth/Nazaret`, `χριστος/Christvs`, and clear `Babylon/Babilon` or
`Salman/Salmon` transmission variants may be grouped when source records verify
the identities. English `christens` is **not** grouped with `χριστος/Christvs`:
it remains a separate formal-neighbor family. Superficially similar forms such
as `PILZIN/Pildin` do not establish an external transmission relationship.

Independence status is one of `same_transmission_family`, `likely_dependent`,
`possibly_independent`, or `independent_source_not_established`. Uncertainty is
preserved rather than resolved by string resemblance.

## Review queue

Queue order is deterministic:

1. familywise-extreme calibrated observations;
2. frozen Patten residual members;
3. known-before-analysis observations;
4. frozen negative/comparison controls;
5. remaining included observations.

Within a tier: ascending FWER (null last), descending edit similarity, then
Enochian form, source ID, comparison form, and observation ID.

## LingRex readiness

Correspondence modeling is considered only after transmission-family collapse.
The review reports the number of usable calibrated, non-duplicative pairs;
represented Enochian forms and external families; domination by proper-name or
biblical transmission material; recurrence of putative segment
correspondences; and whether a train/held-out split would preserve meaningful
coverage. No arbitrary sample-size threshold is introduced to justify use.

LingRex is not run in this milestone. A small, isolated, transmission-dominated
set favors focused historical/philological work or additional calibration over
correspondence-model preparation.
