# Lexical-echo investigations

Reusable and tested research software belongs in
`src/enochian_lm/lexical_echoes/`. This investigation area is for exploratory
analysis, plots, statistical diagnostics, methodological demonstrations, and
interpretation of concrete results.

| Location | Responsibility |
| --- | --- |
| `src/enochian_lm/lexical_echoes/` | Reusable, tested research software and tracked source configuration |
| `investigations/lexical_echoes/notebooks/` | Exploratory notebooks that call package APIs |
| `.cache/lexical_echoes/` | Reproducible downloaded and generated data |
| `runs/lexical_echoes/` | Concrete experiment outputs |

Reusable algorithms must not live only in notebooks. Notebooks use ordered,
descriptive names such as `00_patten_source_audit.ipynb`,
`01_canonical_lexicon_characteristics.ipynb`,
`02_patten_candidate_distributions.ipynb`, and
`03_null_model_diagnostics.ipynb`.

## Two research tracks

Exploratory discovery and confirmatory analysis answer different questions and
must be reported separately.

Exploratory discovery aims to surface a broad set of plausible lexical echoes
for expert inspection. It may eventually search canonical Enochian words,
independently established Enochian spelling/substitution representations,
proper names, historical spelling variants, and multiple formal comparison
views. Human review may label a candidate interesting, not interesting, or
uncertain and may annotate formal resemblance, semantic relevance,
proper-name reference, possible wordplay, textual context, or another observed
feature. These judgments generate and refine hypotheses; they are not
statistical confirmation.

Confirmatory analysis asks whether a phenomenon defined during discovery is
unusual under a matched null procedure or held-out test. It must reproduce the
search opportunity afforded to the observed data. If an Enochian word can
produce several established representations or be searched with several
metrics, a null form must eventually receive equivalent transformation and
search opportunity.

The intended workflow is:

```text
historically constrained corpora
+ existing Enochian representation evidence
        -> broad automated candidate retrieval
        -> expert human inspection and annotation
        -> explicit pattern or hypothesis
        -> matched null-model or held-out testing
```

## Motivating examples known before analysis

`PRG`, `MADRID`, `NAZARTH`, `BABALON`, `LONDOH`, and `EMNA` motivated this
research but are not gold-standard positive examples. They are
`known_before_analysis = true` / `motivating_example = true` in methodological
terms. They remain eligible for ordinary exploratory retrieval and manual
annotation; no matching code should special-case them. Thus a chain such as
`PRG -> PIRG/PURG -> PURGE` or a retrieval such as `NAZARTH -> Nazareth` may
appear naturally when the relevant representation evidence and corpus forms
are later searched.

Because they were known in advance, these examples must not be reported as
novel blind discoveries. They may inspire hypotheses, but they cannot tune a
confirmatory threshold and then count as independent confirmation of that same
threshold.

## Established Enochian substitutions and provenance

The existing substitution resources remain owned by `root_extraction`:

- `src/enochian_lm/root_extraction/data/substitution_map.json` records
  canonical forms and alternates with confidence and direction;
- `src/enochian_lm/root_extraction/data/sequence_compressions.json` records
  `from`/`to` sequence rules with confidence and direction.

`lexical_echoes` must consume the owner's read API rather than copy either
resource. The current resources distinguish their two storage shapes but do
not explicitly classify rules as orthographic, phonological, letter-name,
whole-form, or another linguistic type. In particular, `pirg -> prg` and
`purg -> prg` are stored as sequence rules and current consumers apply sequence
rules to substrings; their whole-form status must not be inferred here.

The neutral read-only boundary is
`root_extraction.utils.substitution_rules.load_established_substitution_rules()`.
It returns immutable character and sequence rule records with the declared
forms, confidence, direction, and optional upstream `type`; it does not apply,
compose, normalize, or expand any rule.

No general variant generator is fixed at this stage. Recursive application,
cycles, directionality, confidence cutoffs, composition of character and
sequence rules, and unequal representation counts per canonical word require
separate investigation.

When representations are later generated, every candidate must retain a trace
equivalent to:

```text
canonical lexeme ID and canonical form
        -> representation form and representation type
        -> ordered transformation/rule path
           (rule IDs or stable locators, confidence, direction)
        -> external resemblance candidate and comparison evidence
```

The system must not collapse `PRG -> PURG -> PURGE` into an opaque
`PRG ~= PURGE` assertion.

## Exploratory candidate-discovery v0

The first Patten search freezes a deliberately small, inspectable procedure:

- the Enochian population is the complete output of the canonical dictionary
  loader; dictionary glosses and alternates accompany results but never score
  or rank them;
- the primary Patten population excludes every gap-bearing head and segments
  only fully legible heads made entirely of letters, whitespace, and hyphens,
  using a terminal period as the explicit form delimiter; other punctuation
  structures remain in the raw source and are excluded as ambiguous in v0;
- comparison views are casefolding, character bigrams, character trigrams,
  and removal of the declared ASCII vowel set `aeiou` for a structural
  consonant-skeleton heuristic;
- the two search arms are canonical forms alone and canonical forms plus one
  directly applicable established substitution. A derived representation may
  contain exactly one rule application at one position. Rules never recurse,
  and all derivations that yield the same representation are retained;
- retrieval unions the top 20 Patten forms per Enochian representation under
  normalized Levenshtein similarity, bigram set-Jaccard, trigram set-Jaccard,
  and normalized Levenshtein similarity over consonant skeletons.

An empty n-gram union or two empty consonant skeletons score zero: absence of
comparable features is not perfect evidence. Literal equality remains an
independent exact-match flag.

These choices define search opportunity for `exploratory_v0`. They may be
revised in a newly versioned exploratory procedure, but must not be silently
tuned after inspecting favored examples. Any confirmatory null procedure must
receive the same views, rules, ranks, and per-form search opportunities.

## Patten audit artifacts

`notebooks/00_patten_source_audit.ipynb` reconciles the checksum-pinned TCP and
LEME representations and audits raw source characteristics without defining
comparison forms. `patten_normalization_questions.md` records the resulting
decisions that must be made before an `ExternalLexeme` representation is
frozen.

## Multi-source exploratory discovery v1

The multi-source experiment keeps Patten, pre-1584 English print, Salesbury
Welsh, Stephanus Greek, the Clementine Vulgate proxy, and OSHB Hebrew as
independent source arms. Ranks are calculated within a source and comparison
view; population size, tokenization, script, and orthographic convention make
raw candidate counts non-comparable across arms. Patten and Salesbury are
period-proximate sources, the pre-1584 EEBO arm and Stephanus are historically
plausible period corpora, and the selected Latin and Hebrew data are explicitly
textual-tradition proxies. None of these roles asserts Dee/Kelley exposure or
competence.

Every raw form remains available beside a versioned derived comparison view.
Greek and Hebrew romanizations are orthographic search hypotheses, not
reconstructed pronunciations. Each searched view is counted in the run
manifest so a later null can reproduce the same search opportunity. Frequency,
meanings, morphology, and source context are attached only after formal
retrieval and do not alter ranks.

Biblical and learned traditions are shared across these sources. Repeated forms
such as a biblical name in Patten, English, Greek, and Latin are therefore not
independent confirmations. Cross-source recurrence in notebook `04` is a
descriptive browsing aid only.

LingPy is confined to an adapter for caller-supplied phonetic tokens, public
sound-class conversion, and diagnostic pair alignment. It does not convert
ordinary spellings, infer candidates, or affect Milestone 3 rankings. LingRex
is not used; correspondence inference awaits reviewed, source-calibrated,
frozen candidate sets with an explicit held-out design.

## Patten calibration state carried into Milestone 3

Patten does not demonstrate a general Enochian tendency to resemble historical
vocabulary. The broad excess over `canonical_unigram_null_v0` was largely
weakened by the first-order Markov control. Two thresholds frozen before the
higher-order sidecar remain the only primary residual endpoints: exact Patten
matches at canonical length at least five, and length-seven forms with nearest
edit similarity at least 0.80. Notebook `03b` tests those endpoints under an
unsmoothed, exact-length-conditioned second-order Markov model.

That Patten-only calibration neither changes nor calibrates the source list,
views, transliterations, top-N retention, metrics, canonical population, or
one-step substitution arm in notebook `04`. Every additional source still
requires a null that reproduces its own vocabulary size and view/search
opportunity; repetitions carried through shared biblical traditions are not
independent confirmation.
