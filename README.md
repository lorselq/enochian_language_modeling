# Enochian Language Modeling: Experimental Computational Philology

## Overview

This project explores computational approaches to the Enochian corpus and,
eventually, to the much stranger text of _Liber Loagaeth_. It treats the
material as a **small, noisy, low-resource linguistic corpus**: a useful setting
for experiments in character n-grams, morphological segmentation, semantic
clustering, root extraction, semantic subtraction, and evidence-constrained
translation.

The precise linguistic status of _Liber Loagaeth_ remains uncertain. Its
linguistic flavor differs from that of the better-known Enochian Keys, and the
usual scholarly assessment ranges from impossible cryptography to
glossolalia. This project does not claim to overturn that assessment. It asks a
more modest question: if we treat a bounded and irregular corpus as language,
what internally consistent structure can computational methods recover, and
how clearly can they preserve the evidence behind their guesses?

The word “translation” is therefore used experimentally throughout this
repository. Generated roots, residual glosses, phrase readings, and agentic
dossiers are hypotheses, not established historical translations.

## Where the project stands

The repository has grown beyond its original root-extraction experiment. The
current codebase contains several connected, but still independently useful,
layers:

- A checked-in canonical dictionary and Enochian Keys corpus, together with
  spelling substitutions and sequence-compression rules.
- Dictionary enrichment for parts of speech, semantic domains, citation-based
  POS evidence, optional embedding suggestions, and WordNet-assisted fallback.
- A generated SQLite n-gram sidecar with corpus frequencies, dictionary
  membership, morph statistics, adjacency, allomorph suggestions, and cached
  segmentations.
- A generated FastText model over canonical and alternate dictionary forms.
- Interactive root extraction in both multi-agent **debate** mode and
  single-agent **solo** mode.
- Remainder replay and hierarchy-aware semantic subtraction, preserving
  evidence in the form `HOST - DONOR = RESIDUAL`, including recursive donor
  traces and the LLM model responsible for a decision.
- Pre-analysis safeguards plus morph factorization, leave-one-out attribution,
  collocation statistics, residual clustering, and pipeline reports.
- Deterministic single-word translation, global phrase-level parse search,
  opt-in translation memory, optional LLM rendering, Functional-Nature Profile
  diagnostics, root-sense grouping, and bounded speculative decompositions.
- A read-only agentic translation layer which gathers source-aware evidence and
  alternate readings into a researcher-style dossier.
- A separate _Liber Loagaeth_ transcription/ingestion package for prose and
  grid leaves.
- Training-data preparation utilities, but not yet an end-to-end trainable
  language model.

The most mature runnable surfaces are corpus preparation, root/remainder
extraction, analytics, and evidence-based translation. The newer translation
layer is the present center of development. Applying the full method to _Liber
Loagaeth_, freezing a stable speculative lexicon, and validating blind
retranslations of the Keys remain research goals rather than completed claims.

One important practical detail: the large models, indices, logs, reports, and
SQLite insights databases are deliberately ignored by Git. A clean clone has
the source corpora and code, but it does **not** have a completed solo/debate
research run. Those artifacts must be built locally or supplied separately.
The lock file is also ignored at present, so installs are constrained by
`pyproject.toml` rather than by a repository-pinned resolution.

## Method in brief

The core research loop is deliberately bottom-up:

```text
canonical dictionary + Enochian Keys
                 |
                 +--> n-gram index + spelling variants
                 +--> FastText character-subword model
                              |
                              v
             candidate roots and word breaks
                              |
                   debate or solo adjudication
                              |
                SQLite evidence and skip queues
                              |
          residual analysis / semantic subtraction
                              |
       factorization + attribution + collocation priors
                              |
          word, phrase, and agentic translation tools
```

The extraction pipeline looks for recurrent substrings, distributional
neighbors, and semantically coherent clusters without assuming a finished
grammar in advance. Debate mode assigns proposals and objections to a
Linguist, Skeptic, Adjudicator, and Glossator. Solo mode asks one researcher
agent to make the same general decision in a single pass. Both modes persist
run metadata, raw evidence, decisions, skips, residual details, and accepted
gloss material to SQLite.

Semantic subtraction handles the material left unexplained by an accepted
root. Its canonical form is:

```text
NAZPSAD - NAZ = PSAD
```

Donors are preferred in roughly this order: dictionary-attested roots, large
accepted SQLite roots, infix/branching artifacts, and finally recursive
analysis of unresolved artifacts. The pipeline retains the subtraction
equation, word break, hierarchy branch, recursion metadata, and source gloss so
that a residual interpretation can be audited later.

The translation layer then starts from those stored sources. It enumerates
possible decompositions, applies hard evidence filters, scores and reranks the
survivors, and only then—if explicitly requested—asks an LLM to turn the chosen
evidence into readable prose. Phrase translation performs a global search over
token candidates instead of simply concatenating isolated word glosses.

## Repository layout

The project uses four importable packages under `src/`:

- `src/enochian_lm/`
  - `root_extraction/` contains the interactive crews, debate/solo engines,
    semantic-subtraction pipeline, schema bootstrap, n-gram builder, embedding
    helpers, and generated-artifact locations.
  - `analysis/` owns the `enlm` command, analytics algorithms, dictionary n-gram
    lookup, and reports.
  - `common/` contains shared configuration, types, and SQLite bootstrap logic.
- `src/translation/` contains evidence repositories, decomposition, filtering,
  scoring, translation profiles, Functional-Nature Profiles, root groups,
  optional LLM synthesis, phrase search, translation memory, and the agentic
  dossier service.
- `src/loagaeth/` contains the _Liber Loagaeth_ leaf JSON and SQLite ingestion
  tools.
- `src/training/` contains dictionary-enrichment and training-window generation
  utilities. The `models/` and `datasets/` packages are currently scaffolding,
  not a finished training system.

Additional notes live in `docs/`. In particular:

- `docs/dictionary_schema.md` describes the canonical/enriched dictionary.
- `docs/single_word_translation.md` describes the original word-translation
  architecture and output shape.
- `docs/translation_interpretation_schema.md` records the deeper translation
  schema and behavior.
- `docs/translation_interpretation_knobs_to_tweak.md` collects translation
  tuning ideas.
- `docs/token_morph_decomposition.md` describes the decomposition table.
- `docs/semantic_subtraction_step7_audit.md` records segmentation/scoring bias
  instrumentation.
- `docs/analytics_run_checklist.md` is a short analytics checklist, although
  older examples there may still show the pre-subcommand `--db` option in the
  wrong position. The command forms in this README match the current parser.

## Requirements and installation

The package is currently version `0.1.8` and supports Python `>=3.12,<3.14`.
Python 3.12 or 3.13 and a recent Poetry 2.x installation are the expected
environment.

```bash
poetry env use python3.12
poetry install
```

The dependency set includes NumPy, pandas, scikit-learn, gensim, FastText,
sentence-transformers, spaCy, NLTK, CrewAI, the OpenAI-compatible client, and
SQLite compatibility packages. Some commands import the heavier modeling
stack even for `--help`, so startup can take a little while on a cold machine.

Sentence-transformer models are not stored in this repository. Root extraction
uses `paraphrase-MiniLM-L6-v2`, while the semantic inspection path uses
`all-MiniLM-L6-v2`. Their first use may need network access and a writable model
cache.

### Optional linguistic resources

Dictionary enrichment defaults to spaCy citation tagging with
`en_core_web_sm`. The Python package is installed by Poetry, but the language
model is separate:

```bash
poetry run python -m spacy download en_core_web_sm
```

Use `--citation-tagger none` on the enrichment script if you do not want that
dependency. WordNet lookup is attempted automatically for unmapped gloss
headwords. If the corpora are absent, the script attempts a download; they can
also be installed explicitly:

```bash
poetry run python -m nltk.downloader wordnet omw-1.4
```

### LLM environment files

Deterministic interpretation and translation do not need an API key. Root
extraction and any translation command using `--llm` do.

The project expects two ignored dotenv files at the repository root. A typical
local LM Studio configuration is:

```dotenv
LOCAL_OPENAI_API_BASE=http://127.0.0.1:1234/v1
LOCAL_OPENAI_API_KEY=sk-local-testing
LOCAL_MODEL_NAME=the-model-id-loaded-in-lm-studio
PYTHONPATH=src
```

A typical remote OpenAI-compatible/OpenRouter configuration is:

```dotenv
REMOTE_OPENAI_API_BASE=https://openrouter.ai/api/v1
REMOTE_OPENAI_API_KEY=replace-me
REMOTE_MODEL_NAME=provider/model-name
```

The local and remote clients both use the OpenAI-compatible chat-completions
interface. A base URL without `/v1` has `/v1` appended automatically.

`enochian-analysis` is currently opinionated about its original WSL2 + LM
Studio environment. Even when remote mode is selected, startup first expects
`.env_local` to exist, then loads `.env_remote`. In local mode it derives the
Windows host from `ip route`, rewrites the local base URL to port 1234, and
best-effort synchronizes `LOCAL_MODEL_NAME` with LM Studio. Translation-only
commands are less strict: local LLM mode requires `.env_local`; remote LLM mode
requires `.env_remote` and merely uses `.env_local` as an optional fallback.

Both dotenv files are ignored by Git. Do not commit credentials.

## Generated and canonical data

| Path | Role | Tracked? |
| --- | --- | --- |
| `src/enochian_lm/root_extraction/data/dictionary.json` | Authoritative dictionary source | Yes |
| `src/enochian_lm/root_extraction/data/dictionary_enriched.json` | Derived POS/domain dictionary | Yes |
| `src/enochian_lm/root_extraction/data/enochian_keys.txt` / `.json` | Enochian Keys corpus | Yes |
| `src/enochian_lm/root_extraction/data/substitution_map.json` | Letter/sequence lookup aliases | Yes |
| `src/enochian_lm/root_extraction/data/sequence_compressions.json` | Sequence normalization rules | Yes |
| `src/translation/translation_profiles.yml` | Manually curated translation priors | Yes |
| `src/translation/canon_dictionary_profiles.yml` | Generated, human-editable canon profiles | Yes |
| `src/loagaeth/liber_loagaeth_construction/leaves/` | _Liber Loagaeth_ leaf transcriptions | Yes |
| `src/enochian_lm/root_extraction/data/ngram_index.sqlite3` | N-gram/morph sidecar | No; generated |
| `src/enochian_lm/root_extraction/tools/models/enochian_fasttext.model` | FastText model | No; generated |
| `src/enochian_lm/root_extraction/interpretation/` | Insights and translation-memory DBs | No; generated |
| `src/loagaeth/data/liber_loagaeth.sqlite3` | Ingested _Liber Loagaeth_ database | No; generated |
| `runs/`, `logs/`, `experiments/` | Reports, traces, exports, experiments | No; generated/local |

Substitution directions are `canon_to_alternate`, `alternate_to_canon`, or
`both`. In sequence-compression rules, `to` is the canonical form and `from`
is the alternate form; `direction` says which transformation is enabled.

The configured insights paths are:

- Debate: `src/enochian_lm/root_extraction/interpretation/debate_derived_definitions.sqlite3`
- Solo: `src/enochian_lm/root_extraction/interpretation/solo_analysis_derived_definitions.sqlite3`
- Translation memory: `src/enochian_lm/root_extraction/interpretation/translation_memory.sqlite3`

For debate translation, configuration prefers the normal debate filename when
it exists and is populated, then falls back to
`debate_derived_definitions_(extraction_only).sqlite3` when that is the only
usable local artifact.

## Preparing a fresh checkout

The simplest preparation command is:

```bash
poetry run enochian-prep-pipeline
```

It has no parameters. It performs the following operations in order:

1. Rebuilds the n-gram sidecar from the checked-in dictionary and Keys.
2. Trains or reuses the cached FastText model.
3. Creates/migrates the debate and solo insights databases.
4. Runs initial pre-analysis for both databases and subsequent pre-analysis
   when a database already contains a translation-phase run.

This command writes generated artifacts. It does not run an LLM or populate a
finished lexicon.

The same preparation can be performed piecemeal:

```bash
poetry run enochian-build-ngram-index
poetry run enochian-build-fasttext
poetry run python src/enochian_lm/root_extraction/scripts/init_insights_db.py
```

The database initializer creates or migrates both canonical insights files and
loads the checked-in dictionary into each database. It is safe to rerun for
schema migration, but—as with any research database—make a backup before a
large workflow change.

## Poetry command summary

The installed public entry points are:

| Command | Purpose |
| --- | --- |
| `poetry run enochian-prep-pipeline` | Build the index/model, initialize DBs, and seed pre-analysis |
| `poetry run enochian-build-ngram-index` | Build only the SQLite n-gram sidecar |
| `poetry run enochian-build-fasttext` | Train or load the cached FastText model |
| `poetry run enochian-analysis` | Launch interactive root or remainder extraction |
| `poetry run enochian-inspect <word>` | Compare a dictionary word with semantic neighbors |
| `poetry run enochian-interpret ...` | Interpret text or translate words/phrases/dossiers |
| `poetry run enochianify "sword"` | Translate an English word or concept into an Enochian form |
| `poetry run enlm ...` | Run analytics, reports, lookup, and the shared translation commands |
| `poetry run find-ngram <ngram>` | Lightweight dictionary substring lookup |
| `poetry run enochian-apply-analytics` | Preview or apply analytics notes to accepted glosses |

The rest of this README documents their parameters in detail.

## Building the n-gram sidecar

With defaults:

```bash
poetry run enochian-build-ngram-index
```

With every option shown:

```bash
poetry run enochian-build-ngram-index \
  --db src/enochian_lm/root_extraction/data/ngram_index.sqlite3 \
  --keys src/enochian_lm/root_extraction/data/enochian_keys.txt \
  --dict src/enochian_lm/root_extraction/data/dictionary.json \
  --subst src/enochian_lm/root_extraction/data/substitution_map.json \
  --compress src/enochian_lm/root_extraction/data/sequence_compressions.json \
  --min_n 1 \
  --max_n 7 \
  --respect_pauses 1 \
  --variant_map path/to/variant_redirects.json \
  --max_variants 100
```

Parameters:

- `--db`: destination SQLite file.
- `--keys`: plain-text Enochian Keys corpus.
- `--dict`: canonical dictionary JSON.
- `--subst`: letter-level substitution rules.
- `--compress`: multi-character sequence rules.
- `--min_n`, `--max_n`: inclusive character n-gram lengths; defaults are 1
  and 7.
- `--respect_pauses`: integer truth value (`1` or `0`) controlling pause
  handling during corpus tokenization; default `1`.
- `--variant_map`: optional JSON object mapping observed surface strings to
  canonical strings.
- `--max_variants`: optional per-word guardrail on automatically generated
  spelling variants. With no value, only the built-in two-operation expansion
  bound limits generation.

Dictionary forms remain the canonical ground truth. Substitution rules create
surface aliases which redirect corpus observations back to those forms; they do
not rewrite the dictionary itself. Corpus instances supply term frequency,
while dictionary types supply membership/document frequency.

## Training the FastText model

```bash
poetry run enochian-build-fasttext
```

This command currently has no CLI parameters. It reads the configured canonical
dictionary and writes `enochian_fasttext.model` plus a metadata JSON file. The
fixed training parameters are:

| Parameter | Value |
| --- | ---: |
| vector size | 64 |
| context window | 3 |
| minimum count | 1 |
| architecture | skip-gram (`sg=1`) |
| character n-grams | 2 through 7 |
| epochs | 80 |
| alpha | 0.02 |
| seed | 93 |

The metadata records a stable dictionary hash and the parameters. When both
match, a rerun loads the existing model instead of retraining it.

## Interactive root and remainder extraction

Launch the crew with:

```bash
poetry run enochian-analysis
```

The command asks, interactively:

1. Whether to use local LM Studio or the remote provider.
2. Whether to evaluate one n-gram or a batch.
3. Whether the analysis should use debate or solo mode.
4. The target n-gram, or the number of roots to process (`0` means all).

It accepts two command-line options:

- `--remainders [REASON_CODE]`: replay only roots recorded in the `skips`
  table. With no value, all eligible skipped roots are considered. Supplying a
  value filters the replay to that `reason_code`.
- `--no-db-only-logs`: clone the selected insights database into memory, run
  against the clone, and record executed SQL under `logs/sql_preview_*.sql`
  without modifying the on-disk insights database.

Examples:

```bash
# Normal interactive root pass
poetry run enochian-analysis

# Replay all skipped/remainder roots
poetry run enochian-analysis --remainders

# Replay only one skip category
poetry run enochian-analysis --remainders insufficient_evidence

# Exercise the full path without committing DB writes
poetry run enochian-analysis --no-db-only-logs

# Preview a remainder cycle
poetry run enochian-analysis --remainders --no-db-only-logs
```

Root mode uses `RootExtractionCrew`; remainder mode uses
`RemainderExtractionCrew`. Both keep queue cycles and completed/incomplete work
in SQLite. Remainder mode additionally constructs hierarchy-aware donor traces,
persists semantic-subtraction equations, and records subtraction-derived root
leads.

The generated databases use WAL mode for long-running work. Back up the main
`.sqlite3` file together with any active `-wal` file, or use SQLite's backup
command, before moving/copying a live run.

### Inspecting semantic neighbors

```bash
poetry run enochian-inspect NAZ
```

`enochian-inspect` accepts one positional dictionary word and no flags. It
combines FastText similarity (`0.53`) and sentence-level definition similarity
(`0.47`), includes Levenshtein distance and citations, and prints the top 11
neighbors. The query must exist in the canonical dictionary. This command loads
the `all-MiniLM-L6-v2` sentence transformer and can therefore be slow on first
use.

## The `enlm` analysis command

`enlm` owns the analytics and report pipeline. Its global syntax is:

```bash
poetry run enlm [--db DB] [--seed 93] [--verbose] <command> ...
```

**The global options must appear before the subcommand.** For example:

```bash
poetry run enlm --db path/to/insights.sqlite3 --verbose colloc --min-count 3
```

The following older-looking form is rejected by the current `argparse`
layout:

```text
poetry run enlm colloc --db path/to/insights.sqlite3
```

Global options:

- `--db`: target insights database. It defaults to the configured solo
  database.
- `--seed`: global random seed, default `93`.
- `--verbose`: enable debug logging.

The global database is used by analytics and pipeline reports. The translation,
dictionary lookup, and root-group report subcommands resolve their own
configured data sources; passing `--db` does not redirect those commands.

### Pre-analysis safeguards

```bash
poetry run enlm --db <db> preanalyze
poetry run enlm --db <db> preanalyze --stage subsequent --run-id <run-id>
```

Options:

- `--stage {initial,subsequent}`: `initial` creates/reuses the baseline seed
  record; `subsequent` attaches seed state to a translation-phase run.
- `--run-id RUN_ID [RUN_ID ...]`: one or more run IDs. If omitted, subsequent
  mode resolves the latest translation run. Initial mode manages its own
  pre-analysis run.
- `--trusted PATH`: optional JSON array of trusted n-grams. These manual values
  supplement trusted forms derived from the dictionary.
- `--refresh`: refresh seed snapshots even if the corresponding pre-analysis
  record already exists.

Seed rows include occurrence counts and dictionary gloss examples from the
n-gram sidecar. Root/remainder prompts consume them when heavier analytics are
not yet available and mark them as consumed per run.

### Refreshing residual detail rows

```bash
poetry run enlm --db <db> residual refresh
poetry run enlm --db <db> residual refresh --run-id <run-a> <run-b>
```

`poetry run enlm --db <db> refresh ...` is an exact top-level alias. `--run-id`
accepts one or more IDs and defaults to the latest run. This recomputes
`residual_details` from existing cluster data without rerunning the LLM crew.

### Root-independent token decomposition

```bash
poetry run enlm --db <db> morph decompose \
  --run-id <run-id> \
  --source seg_v1 \
  --min-morph-len 2 \
  --min-segments 1
```

Options:

- `--run-id RUN_ID [RUN_ID ...]`: selected runs; defaults to latest.
- `--source`: label written with the segments; default `seg_v1`.
- `--min-morph-len`: minimum normalized morph length; default `2`.
- `--max-segments`: optional maximum number of segments stored per token.
- `--min-segments`: minimum number of segments required from the search path;
  default `1`.
- `--limit`: optional token cap for smoke tests.

This writes ordered `(run_id, token, seg_index)` rows to
`token_morph_decomp`. It needs both the generated n-gram index and FastText
model.

### Backfilling composite reconstructions

```bash
poetry run enlm --db <db> composite backfill
poetry run enlm --db <db> composite backfill --run-id <run-id> --use-token-decomp
```

Options:

- `--run-id RUN_ID [RUN_ID ...]`: selected runs; defaults to latest.
- `--use-token-decomp`: use `token_morph_decomp` rather than uncovered residual
  spans to construct morph lists.
- `--allow-identical-morphs`: retain composites whose multi-piece list collapses
  to one repeated morph. They are skipped by default.

The command builds `composite_reconstruction` and missing FastText-backed
`morph_semantic_vectors` rows from existing residual details. It fails rather
than silently succeeding when no composites can be produced.

### Morph factorization

```bash
poetry run enlm --db <db> morph factorize --out runs/reports/my_factorization
```

It factorizes token gloss vectors over their morph incidence matrix with ridge
regression, updates `morph_semantic_vectors`, and writes
`morph_vectors.csv`, `reconstruction.csv`, and `summary.json` (plus
`alignment.csv` when available).

Options:

- `--alpha`: ridge regularization strength; default `0.05`.
- `--out`: output directory; default `runs/reports/`.
- `--embed {gloss-words,gloss-chars,hashing-words}`: gloss vectorization;
  default `gloss-chars`.
- `--max-features`: optional TF-IDF feature cap.
- `--min-morph-count`: minimum number of occurrences for a morph; default `1`.
- `--min-token-morphs`: minimum morph count per token; default `0`. Single-morph
  backfills are retained regardless.
- `--row-norm`: divide incidence rows by the square root of their morph count.
- `--metric {mse,cosine}`: reconstruction error; default `cosine`.
- `--limit`: optional token cap.
- `--svd-dim`: optional TruncatedSVD output dimension; `512` is the parser's
  suggested working value, but no reduction is applied by default.

### Leave-one-out attribution

```bash
poetry run enlm --db <db> attrib loo
poetry run enlm --db <db> attrib loo --limit 500
```

`--limit` caps the number of composite rows. The command perturbs morphs in
composite reconstructions and populates `attribution_marginals` with directional
leave-one-out deltas and support counts.

### Collocations

```bash
poetry run enlm --db <db> colloc --min-count 2
```

Options:

- `--min-count`: minimum joint support count; default `2`.
- `--limit`: optional cap on attribution pairs processed.

This reads `attribution_marginals` and writes `collocation_stats`, including
PMI, log-likelihood ratio, and an asymmetric dependency score.

### Residual clustering

```bash
poetry run enlm --db <db> residual cluster --k 10 --min-df 1 --pmi-thresh 0.05
```

Options:

- `--k`: desired number of clusters; default `10` and capped to the number of
  available vectors.
- `--min-df`: minimum document frequency; default `1`.
- `--pmi-thresh`: collocation PMI threshold used by residual fallback;
  default `0.05`.

This writes `residual_clusters` and `residual_cluster_membership`. When usable
normalized residual vectors are unavailable, it derives fallback residuals
from morph vectors and collocation neighbors.

### Full analytics driver

The driver can ingest a new composite-parse JSONL file:

```bash
poetry run enlm --db <db> analyze all --parses path/to/parses.jsonl
```

Or reuse composites already stored in the database:

```bash
poetry run enlm --db <db> analyze all --reuse-db-parses
```

The database must already contain non-empty `morph_semantic_vectors`; the
driver checks that prerequisite before analysis. It clears the four derived
attribution/collocation/residual tables, ingests or reuses composites, runs
leave-one-out attribution, collocation, residual clustering, exports their
artifacts, and finally reruns morph factorization.

Because the derived tables are cleared at the start, back up valuable research
databases and verify prerequisites first:

```bash
sqlite3 -readonly <db> "SELECT 'composites', COUNT(*) FROM composite_reconstruction UNION ALL SELECT 'morph_vectors', COUNT(*) FROM morph_semantic_vectors;"
```

Both counts should be greater than zero when using `--reuse-db-parses`.

Driver options:

- `--parses`: JSONL input; required unless `--reuse-db-parses` finds existing
  composites.
- `--reuse-db-parses`: reuse non-empty `composite_reconstruction` rows.
- `--attrib-out`: attribution CSV; default
  `runs/reports/attribution.csv`.
- `--colloc-out`: collocation CSV; default
  `runs/reports/collocations.csv`.
- `--residual-out`: residual JSON; default
  `runs/reports/residual_clusters.json`.
- `--morph-out`: factorization directory; default `runs/reports/`.
- `--min-count`: collocation minimum joint count; default `2`.
- `--k`: residual cluster count; default `10`.
- `--min-df`: residual minimum document frequency; default `1`.
- `--pmi-thresh`: residual fallback PMI threshold; default `0.05`.
- `--alpha`: ridge strength; default `0.05`.
- `--embed {gloss-words,gloss-chars,hashing-words}`: default `gloss-chars`.
- `--max-features`: optional vectorizer feature cap.
- `--min-morph-count`: default `1`.
- `--min-token-morphs`: default `0`.
- `--row-norm`: enable row normalization.
- `--metric {mse,cosine}`: default `cosine`.
- `--svd-dim`: optional TruncatedSVD dimension.

### Recommended analytics order

For a database produced by root/remainder extraction:

```bash
DB=src/enochian_lm/root_extraction/interpretation/debate_derived_definitions.sqlite3

poetry run enlm --db "$DB" residual refresh
poetry run enlm --db "$DB" composite backfill
poetry run enlm --db "$DB" morph factorize --out runs/reports/debate_factorization
poetry run enlm --db "$DB" attrib loo
poetry run enlm --db "$DB" colloc --min-count 2
poetry run enlm --db "$DB" residual cluster
poetry run enlm --db "$DB" report pipeline --out runs/reports/debate_pipeline
```

If you prefer the combined driver after the first factorization:

```bash
poetry run enlm --db "$DB" analyze all \
  --reuse-db-parses \
  --morph-out runs/reports/debate_factorization
```

The next root or remainder run against the same database reads these tables
through the analytics bridge. Attribution deltas, strong collocations,
residual-cluster hot spots, and any available subtraction guidance are rendered
as prompt priors; no separate export/import step is required.

The developer helper
`src/enochian_lm/root_extraction/scripts/refresh_analytics_before_semantic_tests.py`
was written to automate the same precheck/backfill/factorize/analyze/postcheck
sequence:

```bash
PYTHONPATH=src poetry run python \
  src/enochian_lm/root_extraction/scripts/refresh_analytics_before_semantic_tests.py \
  --db "$DB" \
  --out-dir runs/reports/analytics_refresh
```

It accepts `--db` (required), `--out-dir` (default
`artifacts/analytics_refresh`), and `--skip-backfill`. At the present revision,
the helper's internal `enlm` calls still place `--db` after their subcommands,
which does not match the current top-level parser. Use the manual sequence above
if the helper reports “unrecognized arguments.”

### Reports

Pipeline summary:

```bash
poetry run enlm --db <db> report pipeline \
  --out runs/reports/pipeline \
  --baseline path/to/baseline_residuals.jsonl
```

- `--out` defaults to `runs/reports/` and receives HTML/CSV/JSON artifacts.
- `--baseline` optionally supplies residual JSONL for comparison.

Root-sense groups:

```bash
poetry run enlm report root-groups --root IO --variant both
poetry run enlm report root-groups --root IO --format json --pretty
```

Options:

- `--root`: required, case-insensitive root.
- `--variant {solo,debate,both}`: default `both`.
- `--detail {full,compact}`: default `full`.
- `--max-groups`: default `12`.
- `--format {text,json}`: default `text`.
- `--pretty`: indent JSON.
- `--output`: write to a file rather than stdout.

This report is read-only and resolves the configured solo/debate databases; it
does not use the global `--db` value. It groups accepted root glosses and
attachment profiles into diagnostic sense bundles without changing translation
ranking.

### Applying analytics notes to accepted definitions

Always preview first:

```bash
poetry run enochian-apply-analytics --db <db> --dry-run
```

Then, if the decisions are sound:

```bash
poetry run enochian-apply-analytics --db <db>
```

Options:

- `--style {debate,solo}`: configured DB to use when `--db` is omitted;
  default `debate`.
- `--db`: explicit database override.
- `--min-delta-gap`: minimum directional dominance gap; default `0.05`.
- `--min-partner-delta`: minimum partner-given-root delta; default `0.12`.
- `--min-tokens`: minimum supporting token count; default `3`.
- `--max-updates`: optional cap.
- `--dry-run`: show decisions without writing.

The mutating form appends an `ANALYTICS_NOTES` block to accepted definitions
whose attribution/collocation evidence indicates that a partner morph carries
the dominant meaning. It changes the insights database; keep a backup.

## Dictionary n-gram lookup

The lightweight direct command is:

```bash
poetry run find-ngram NAZ
```

The equivalent `enlm` form is:

```bash
poetry run enlm find-ngram NAZ
```

Options on both forms:

- positional `NGRAM`: substring to search for.
- `--dictionary`: dictionary JSON path; defaults to the canonical dictionary.
- `--canon-only`: include only entries explicitly marked `canon_word=true`.
- `--include-alternates`: search alternate spellings as well as primary forms.
- `--citations`: include entry- and sense-level citations in text output.
- `--verbose`: include match surfaces and dictionary metadata.
- `--format {text,json}`: default `text`.
- `--output`: write atomically to a file.

This command is read-only. It exits `0` when matches are found, `1` for no
matches, and `2` for bad input/files. `enlm find-ngram` has a lightweight fast
path, so it avoids importing most of the analytics and translation stack.

## Interpretation and translation

The dedicated entry point is:

```bash
poetry run enochian-interpret <subcommand> ...
```

Its modern subcommands are `interpret-text`, `translate-word`,
`translate-phrase`, and `agentic-translate`. The latter three are also exposed
unchanged under `poetry run enlm`. Prefer `enochian-interpret` when you do not
need analytics; it makes clear that the configured solo/debate databases—not a
global `enlm --db` override—are being used.

`interpret` is accepted as a shorter alias for `interpret-text`.

The translation services combine several grades of evidence rather than
treating every stored gloss equally:

- direct adjudicated clusters and accepted/attested definitions;
- semantic-subtraction residuals and accepted morph hypotheses;
- the canonical dictionary, unless blind mode disables it;
- configured anomalous-spelling aliases from `substitution_map.json`;
- FastText neighbors when stronger evidence is absent;
- optional root-sense groups, Functional-Nature Profiles, and
  head/modifier translation profiles as soft diagnostics or ranking terms.

Placeholder and meta-linguistic glosses are cleaned before human-facing
output. Speculative candidates remain visibly labeled, and optional LLM prose
is downstream of the deterministic evidence packet rather than a replacement
for it.

### Interpreting a span as overlapping n-grams

```bash
poetry run enochian-interpret interpret-text --text "OL SONF VORSG" --pretty
poetry run enochian-interpret interpret-text --input-file passage.txt --output report.json
printf 'OL SONF VORSG' | poetry run enochian-interpret interpret-text --pretty
```

Options:

- `--text`: inline input.
- `--input-file`: UTF-8 input path; `-` means stdin.
- `--variant {solo,debate}`: restrict sources; repeat the flag to select both
  explicitly. With no flag, configured variants are used.
- `--max-ngram`: maximum character n-gram length; default `7` and clamped to at
  least `1`.
- `--output`: JSON output path; stdout by default.
- `--pretty`: indent JSON.

For backward compatibility, these same flags can be passed without the
`interpret-text` subcommand:

```bash
poetry run enochian-interpret --text "OL SONF VORSG" --pretty
```

### Translating one word

```bash
poetry run enochian-interpret translate-word NAZPSAD
poetry run enochian-interpret translate-word NAZPSAD \
  --variant both \
  --strategy prefer-known \
  --top-k 5 \
  --format json \
  --pretty
```

The equivalent shared command is:

```bash
poetry run enlm translate-word NAZPSAD
poetry run enlm translate-word MADRIAX --variant solo \
  --require-segment MAD AX@5
```

Word options:

- `--require-segment SEGMENT[@OFFSET] ...`: require each literal substring to
  remain one standalone morph. Character offsets are zero-based; omit the
  offset when the substring occurs exactly once. The flag accepts multiple
  values and may be repeated.
- `--variant {solo,debate,both}`: evidence DBs to query; default `both`.
- `--strategy {prefer-fewer,prefer-known,prefer-balance}`: final reranking;
  default `prefer-balance`.
  - `prefer-fewer` discourages over-segmentation.
  - `prefer-known` rewards well-attested morphs.
  - `prefer-balance` prefers similarly sized segments.
- `--evidence-mode {all,clusters-only,residuals-only}`: sources allowed during
  scoring/filtering; default `all`.
- `--weight BOOL`: explicitly set weighted scoring using
  `true/false`, `yes/no`, `1/0`, or `on/off`; default true.
- `--no-weight`: disable weighted scoring.
- `--no-dictionary`: suppress exact dictionary matches. Exact DB evidence and
  whole-word decompositions remain possible unless separately disabled.
- `--allow-whole-word`: enable whole-word decompositions; this is the default.
- `--no-whole-word` / `--no-whole-words`: blind-retranslation mode. It also
  suppresses exact dictionary matches and DB whole-word anchors longer than
  four characters. Short DB roots and provisional non-dictionary reads may
  still appear.
- `--top-k`: candidates returned; default `3`.
- `--fallback-top-n`: fallback decompositions retained when hard filters remove
  everything; default `5`.
- `--format {text,json}`: default `text`.
- `--output`: output file; stdout by default.
- `--pretty`: indent JSON.
- `--verbose`: include FastText and decision diagnostics.
- `--trace-filters`: include per-decomposition filter traces in verbose
  diagnostics.
- `--with-root-groups`: attach compact root-group diagnostics without changing
  ranking.
- `--use-root-groups-for-ranking`: experimental small alignment contribution;
  implies `--with-root-groups`.
- `--speculative`: include bounded speculative hypotheses in diagnostics.
  They do not compete with the normal word candidates in this command.
- `--speculative-profile`: speculative heuristic label; default `default`. The
  current implementation has one stable set of heuristic values; other names
  label a profile with those same defaults.
- `--translation-profile`: soft motif/head-modifier profile; default `default`.
  Profiles are loaded from `translation_profiles.yml` and
  `canon_dictionary_profiles.yml`; unknown names fall back to `default`.
- `--llm`: synthesize the top evidence-backed candidate through an LLM.
- `--no-llm`: deterministic mode; this is the default.
- `--llm-mode {local,remote}`: default `remote`, used only with `--llm`.
- `--llm-context`: replace the default historical prose context. The default
  asks for sixteenth-century British Christian prose appropriate to John Dee's
  world and discourages modern concepts.

Word input is stripped, uppercased, and required to contain alphabetic
characters only. Exit status is `0` when direct evidence exists, `1` when the
result is only fallback/heuristic evidence, and `2` for invalid input or missing
files.

### Translating a phrase

```bash
poetry run enochian-interpret translate-phrase "OL SONF VORSG"
poetry run enochian-interpret translate-phrase "OL SONF VORSG" \
  --variant both \
  --top-k 4 \
  --format json \
  --pretty
```

Phrase translation first obtains multiple analyses for each token, then scores
complete parse combinations, grammatical/Functional-Nature Profile sequences,
anchors, unknowns, and local relations. Bounded speculative candidates are
enabled by default at phrase level because context can sometimes rescue a weak
but useful decomposition.

Phrase options shared with word translation have the same meaning:

- `--variant`, `--strategy`, `--evidence-mode`, `--weight BOOL`,
  `--no-weight`, `--no-dictionary`, `--allow-whole-word`,
  `--no-whole-word` / `--no-whole-words`, `--top-k`, `--format`, `--output`,
  `--pretty`, `--verbose`, `--with-root-groups`,
  `--use-root-groups-for-ranking`, `--speculative-profile`,
  `--translation-profile`, `--llm`, `--no-llm`, `--llm-mode`, and
  `--llm-context`.

Phrase-specific options:

- `--speculative` / `--no-speculative`: enable or disable speculative token
  candidates; enabled by default.
- `--llm-unknown-context`: with `--llm`, run an additional refinement pass only
  for unknown tokens after the global parse has been chosen.
- `--memory-db`: alternate translation-memory SQLite path. It is opened only
  when lookup or update is explicitly enabled.
- `--use-memory`: read provisional unknown-word evidence from translation
  memory; disabled by default.
- `--do-not-use-memory`: explicitly keep lookup disabled.
- `--update-memory`: write provisional unknown-word observations; disabled by
  default. If no `--memory-db` is supplied, the configured
  `translation_memory.sqlite3` is used.
- `--no-memory-update`: hidden compatibility flag which explicitly leaves
  memory updates disabled; this is already the default.

`--llm` adds constrained/historical rendering of the chosen parse, including a
lay translation and footnotes. Without it, the parse search and output are
deterministic. Translation memory is separate from the source insights
databases and is intentionally opt-in so prior guesses cannot silently affect
evaluation runs.

### Agentic translation dossier

```bash
poetry run enochian-interpret agentic-translate "OL SONF VORSG"
poetry run enochian-interpret agentic-translate NAZPSAD \
  --kind word \
  --analysis-source both \
  --detail full \
  --format json \
  --pretty
poetry run enlm agentic-translate "OL DORPHAL MADRIAX" --analysis-source solo \
  --require-segment 0:L 2:AX@5
```

For a single word without required segments, the agent looks for independently
glossed pieces, longer forms and substitutions. It compares alternative cuts
and keeps a long initial or final word in consideration even if shorter pieces
score higher. If related forms differ in two independently testable ways,
the report shows which changes support the proposed meaning and which cuts
remain ambiguous. An English modifier found with only one ending does not
automatically carry over to a shared stem.

With other usable comparison evidence, the first model request omits the
exact source entry and doubled-letter equivalents. With a second call available,
the agent checks the proposal against competing divisions and any recorded
meaning. A failed review leaves a valid draft intact. Full JSON retains the
first proposal under `comparative_evidence.first_proposal`. Markdown shows
it when the reading or division changes. Recorded meanings take precedence
over model interpretations. They do not establish the derivation.
Words longer than 32 letters and cases without comparison evidence use the
existing cluster analysis.

For a word with required segments, the dossier compares every contiguous
combination and keeps the supplied boundaries even when the complete word
has a dictionary entry.

```bash
poetry run enlm agentic-translate MADRIAX --kind word --analysis-source solo \
  --require-segment M@0 AD@1 RI@3 AX@5 --research-depth quick
```

To fix only the ending, use the following command. The model can choose
any contiguous division of MADRI, including leaving it intact. When there
is no validated model proposal the report keeps the stem intact.

```bash
poetry run enlm agentic-translate MADRIAX --analysis-source solo \
  --llm --llm-mode local --no-dictionary --format markdown --detail full \
  --speculative --require-segment AX@5
```

To fix a prefix of at least three letters and leave the rest open, supply
only its initial span. The dossier compares words sharing that prefix,
tests longer shared spellings, and labels proposed meanings obtained by
subtracting the common English term. See the [NAZ comparison](reports/naz/README.md).

```bash
poetry run enlm agentic-translate NAZPSAD --analysis-source solo \
  --llm --llm-mode local --no-dictionary --format markdown --detail full \
  --speculative --require-segment NAZ@0
```

For single words, `--no-dictionary` still permits original source glosses
in the selected insights databases. These can include the target word.
Add `--no-whole-word` to suppress direct word anchors, including short words.
The bilingual Keys can still suggest a contextual reading for a constrained
word. Both modes are source-assisted.

Use `--blind-test` for masked compositional reconstruction of a word or passage.
The predictor compares competing divisions, independent short components,
nested groups, related forms and untranslated sentence contexts. It masks
spellings and withholds whole-word answers. Omit `--llm` for a preview.
Quick depth allows one call per word analysis and one per passage window.
Standard and deep allow a second review call for each.
Use `--compose-unknown` to try the same method on gaps in ordinary text or prose
leaves. This remains opt-in pending evaluation.

```bash
poetry run enlm agentic-translate WORD --blind-test --analysis-source solo \
  --no-dictionary --llm --llm-mode local --format markdown --detail full

poetry run enlm agentic-translate "NONCI DSONF BABAGE OD CHIS" --kind phrase \
  --blind-test --analysis-source solo --no-dictionary --llm --llm-mode local \
  --speculative --format markdown --detail full --output key-blind.md
```

For a Key, keep the full quoted input and add `--blind-test` to the existing
phrase command. Give the output a fresh filename for side-by-side comparison.
The set of withheld words covers the entire input before the ranker is fitted,
including short words, doubled spellings and configured aliases. Even if a
word is also a component of another target, its standalone definition stays
hidden. Other Key words can supply evidence. The prose step receives anonymous
word IDs, punctuation and tentative readings. A complete report has zero
grounded words by design. The alignment shows which words received a proposal.
Full Markdown and JSON retain the masked requests for inspection.

Repeated words with the same segment constraints share an analysis across all
windows. `--max-llm-calls` caps the whole invocation, including prose. A small
cap can leave words unresolved or windows without prose. A blind run can also
take `--leaf` and optionally `--block`. It runs without saved research sessions.
The model may still recognize a pattern from pretraining. Withholding source
answers cannot establish accuracy on its own.

See the [experiment guide](reports/composition/README.md) for the 40-word
benchmark, independent review workflow and evidence limits. The
[earlier leakage audit](reports/leakage-audit/README.md) documents the
previous spelling-only method.

A small logistic regression prioritizes related words for comparison.
Run `poetry run python -m translation.component_ranker --report /tmp/ranking.json`
to evaluate on held-out canonical words. Add `--train` to replace the saved
structural coefficients. See [benchmark and example analyses](reports/comparative-translations/no-dictionary/README.md).

The table separates recorded glosses, proposed readings, and underlying
database donors. With speculative research enabled, one comparison action
checks longer forms, substitutions, and other words with the same ending.
An exact word gloss can be well established while its derivation remains
uncertain. Summary and full JSON include `segment_combinations`,
`comparative_evidence`, `compositional_hypotheses`, `proposed_definition`,
`reconstruction`, and `unresolved_questions`. See the
[six-word comparison](reports/comparative-translations/README.md).

The agent compares alternative parses using evidence from the selected insights
databases, enriched dictionary senses and a concordance of the Keys and prose
leaves. It keeps the original spelling and offsets alongside accent-folded
lookup forms. Hyphenated forms occupy one token. Segment offsets refer to the
normalized token. Source databases and ordinary translation memory remain
read-only.

Start with one block offline. To investigate one word with LM Studio, explicitly
select the local backend. Both CLI entry points accept the same options.

```bash
poetry run enlm agentic-translate --leaf 1a --block 1 --research-depth quick
poetry run enochian-interpret agentic-translate SES --llm --llm-mode local --max-llm-calls 1
poetry run enlm agentic-translate --leaf 1b --session prose --research-depth quick --output leaf1b.md
poetry run enlm agentic-translate --leaf 1b --session prose --research-depth quick --resume --output leaf1b.md
```

- Pass text or choose `--leaf 1a` or `--leaf 1b`. With a leaf, `--block` selects
  a one-based block. Prose comes from the ingested SQLite corpus when available,
  with checked-in JSON as fallback. Grids have no assumed reading order.
- For connected English, use `--kind phrase --llm --llm-mode local`. The
  agent translates complete sentences together. Standard and deep research
  check the draft for omitted clauses, inconsistent speakers and awkward
  wording. If the draft is incomplete, the second pass requests only the
  missing sentences. Quick mode uses one pass. Each window sees nearby
  source words and the preceding English reading.
- Phrase Markdown leads with one continuous reading and keeps uncertainty
  in the word alignment table. JSON `--reading both` includes both a grounded
  alignment and an interpretive reading. Use `--reading grounded` for recorded
  evidence alone. Without generation or after a failed request, the report
  labels word-level output and retains unresolved source forms.
- `--research-depth quick` permits one call and four probes per window.
  Standard and deep permit up to 4 calls and 12 probes or 8 calls and 30
  probes, respectively. Long passages batch default-profile baseline lookups.
  `--exploration-budget` overrides the per-window probe count.
- `--llm` opts into generation. The `--llm-mode` default is **remote**.
  Use `--llm-mode local` for LM Studio. `--llm-context` supplies historical
  context. `--max-llm-calls` caps the entire invocation, with first drafts
  prioritized over revisions when the budget is small.
- Phrase prose requests have no elapsed deadline or default read timeout.
  Set `PHRASE_RENDER_READ_TIMEOUT_SECONDS` to bound network inactivity
  explicitly. Connections remain bounded. Other research requests retain
  the 75-second network timeout and 90-second elapsed limit. Repetition
  safeguards and a 1,200-token output limit apply per request. Check
  `warnings` and `usage` for fallback details. A failed window does not
  cancel subsequent windows.
- `--session NAME` stores observations and checkpoints separately under
  `runs/agentic/NAME.sqlite3`. Use `--resume` with the same input and settings.
  A run without a session keeps research in memory. Windows normally cover
  32 words, extending to 48 to finish a sentence. The complete passage
  is checked for missing or duplicated source positions before rendering.
- Text accepts `--kind auto|word|phrase` and `--require-segment SEGMENT[@OFFSET]`
  (prefix with a zero-based `TOKEN:` for phrases). `--analysis-source` selects
  `solo`, `debate` or `both`. `--top-k` defaults to three.
- `--no-dictionary` suppresses dictionary lookups. `--no-whole-word` also
  masks dictionary entries and long exact database anchors. Historical derived
  data may still contain indirect clues. `--no-speculative` disables model
  conjectures and speculative expansion. Existing translation and speculative
  profile flags are supported.
- `--format text|markdown|json`, `--detail summary|full`, `--pretty` and
  `--output` control presentation. Full JSON includes source baselines, scored
  hypotheses, evidence packets and the research trace. Summary retains the
  evidence index, coverage, token decisions, theories and warnings.

Generate 100 word cases, 30 Keys passages, 20 prose blocks and four controls
with `poetry run python -m translation.agentic_benchmark`. Add
`--run --group word --limit 1` for an offline smoke test. This reports lexical
overlap and evidence accounting. It cannot establish semantic accuracy or rule
out leakage from derived databases. Compare readings blind before making
quality claims.

Required roots are checked before decomposition or LLM setup. Each root must
have accepted cluster, residual, or morph-hypothesis evidence in every selected
insights database, or be present in the enabled canonical runtime dictionary.
Raw/non-canon dictionary rows and smaller pieces do not satisfy this check.
Use `--no-dictionary` to require database support exclusively.

## Dictionary enrichment and translation profiles

The canonical source is
`src/enochian_lm/root_extraction/data/dictionary.json`. To regenerate the
enriched dictionary:

```bash
poetry run python src/training/datasets/enrich_dictionary_pos.py \
  --overwrite \
  --report runs/dictionary_enrichment_report.txt
```

Options:

- `--input`: source JSON; defaults to `dictionary.json`.
- `--output`: destination; defaults to `dictionary_enriched.json` beside it.
- `--domains`: semantic-domain YAML; defaults to
  `src/training/config/semantic_domains.yml`.
- `--overwrite`: required when the output already exists.
- `--report`: optional manual-review report path.
- `--citation-tagger {spacy,none}`: default `spacy`.
- `--spacy-model`: default `en_core_web_sm`.
- `--embedding-fallback`: suggest domains for senses still lacking one.
- `--embedding-backend {sentence-transformers,glove}`: default
  `sentence-transformers`.
- `--embedding-model`: default
  `sentence-transformers/all-MiniLM-L6-v2`.
- `--embedding-min-similarity`: default `0.35`.
- `--embedding-similarity-band`: include other domains within this distance of
  the best score; default `0.05`.

Emphasized citation text (`*like this*`) is POS-tagged and can outweigh an
ambiguous gloss heuristic. Semantic domains first use curated headword rules,
then synonyms/hypernyms/lexnames from WordNet, then the optional embedding
fallback. The script prints its review report even when `--report` is omitted.

Regenerate the canon translation profiles after changing either dictionary:

```bash
poetry run python src/training/datasets/generate_canon_translation_profiles.py
```

Options are `--dictionary`, `--enriched`, and `--output`; their defaults are
the canonical dictionary, enriched dictionary, and
`src/translation/canon_dictionary_profiles.yml`. The file is intended as a
generated seed for human curation and as a dictionary-derived profile source
for blind translation modes.

## Generating training windows

The repository does not yet train a language model, but it can export aligned
sliding windows from the Keys:

```bash
poetry run python src/training/tools/generate_key_windows.py \
  --keys src/enochian_lm/root_extraction/data/enochian_keys.txt \
  --dictionary src/enochian_lm/root_extraction/data/dictionary_enriched.json \
  --window-size 5 \
  --stride 1 \
  --format jsonl \
  --output runs/keys_windows.jsonl \
  --max-windows 200
```

Options:

- `--keys`: Keys text path.
- `--dictionary`: enriched dictionary path.
- `--output`: default `keys_windows.jsonl`.
- `--window-size`: default `5`.
- `--stride`: default `1`.
- `--format {jsonl,csv}`: default `jsonl`.
- `--lowercase` / `--no-lowercase`: lowercase normalization; enabled by
  default.
- `--strip-punctuation` / `--no-strip-punctuation`: punctuation stripping;
  enabled by default.
- `--max-windows`: optional output cap for sampling.

Use `--no-strip-punctuation` to retain punctuation; an older module docstring
mentions `--keep-punctuation`, but that is not a parser option.

Each row contains the Enochian token window and parallel definition/citation
tokens and text. These are dataset-preparation records, not model predictions.

## _Liber Loagaeth_ ingestion

The checked-in `leaves/` directory contains JSON transcriptions for prose and
grid artifacts. Ingestion writes the fixed generated database
`src/loagaeth/data/liber_loagaeth.sqlite3`.

The loader creates or upgrades its schema automatically, so the usual command
is simply:

```bash
poetry run python \
  src/loagaeth/liber_loagaeth_construction/ingest_leaves.py \
  src/loagaeth/liber_loagaeth_construction/leaves/leaf01a.json
```

Loader options:

- positional `json`: a prose or grid leaf JSON.
- `--include-blanks-in-traversal`: retain blank grid cells in the row-major
  traversal.
- `--pad-to-meta-width`: right-pad short grid rows to `artifact.meta.width`.
- `--export-prose ARTIFACT_NAME`: after ingestion, print reconstructed prose
  blocks for that artifact.

Supported `artifact.kind` values are `prose`, `square`, `rectangle`, `diamond`,
and `slants`. The loader stores artifacts, word tokens, grapheme-level nodes,
grid geometry, flags such as uncertainty/bold/`[sic]`, and materialized reading
traversals.

There is also a destructive explicit initializer:

```bash
poetry run python \
  src/loagaeth/liber_loagaeth_construction/init_loagaeth_db.py \
  --overwrite
```

It accepts only `--overwrite`, always targets the fixed database path, and
replaces any existing file. The current implementation refuses to proceed
without `--overwrite`, so the self-upgrading ingester is normally more
convenient.

This ingestion package is corpus infrastructure. It is not yet wired into an
end-to-end _Liber Loagaeth_ semantic-extraction run.

## Database migration helper

For an old insights database containing incompatible FTS-era schema, the
repository retains a narrow row-copy helper:

```bash
poetry run python src/enochian_lm/root_extraction/scripts/migrate_no_fts.py \
  /path/to/old.db \
  /path/to/new_initialized.db
```

The destination must already exist. The script copies the shared columns of
`runs`, `clusters`, `raw_defs`, `citations`, `skips`, and `decisions`, then
aligns known autoincrement sequences. It inserts data into the destination; use
a backup and an empty/migration-specific target.

## Testing and development checks

Run the full pytest suite with:

```bash
poetry run pytest
```

Useful narrower runs are:

```bash
poetry run pytest tests/analysis
poetry run pytest tests/root_extraction
poetry run pytest tests/translation
poetry run pytest tests/training
poetry run pytest -m "not optional_dependency"
```

`optional_dependency` marks tests which only apply when heavy optional behavior
is available. Some extraction/translation imports load large scientific or
sentence-transformer dependencies, so collection can be slower than the source
test count suggests.

No project-wide formatter, linter, type-checker, or CI workflow is currently
configured in `pyproject.toml`. Tests are the main automated guardrail.

## Operational cautions

- Generated insights databases are research state, not disposable caches.
  Preview write-heavy work, keep backups, and use `--no-db-only-logs` for LLM
  extraction dry runs.
- Analytics commands initialize/migrate the target schema and generally write
  derived tables. `analyze all` clears its derived tables before rebuilding
  them.
- Translation and root-group commands use configured solo/debate paths. They do
  not currently expose arbitrary database-path overrides.
- `--variant both` doubles database work; with LLM phrase rendering it can also
  multiply remote requests.
- First use of a sentence-transformer or GloVe-backed enrichment path may
  download external model data.
- Local model-name synchronization is best-effort and may rewrite only the
  `LOCAL_MODEL_NAME` entry in `.env_local`; local root extraction may rewrite
  the full local file with the detected WSL host.
- LLM response caching is stored in the insights database. Set
  `ROOT_LLM_DISABLE_CACHE=1` to bypass it for a run. Local interrupted streams
  retry up to three non-stream completions by default; set
  `ROOT_LLM_STREAM_RECOVERY_ATTEMPTS` to override that limit. Set
  `ROOT_LLM_DEBUG=1` for low-level request debugging.
- Root extraction checkpoints each fully persisted cluster. Restarted runs
  reuse exact member-and-definition matches from the same queue cycle while
  re-evaluating clusters whose evidence changed.
- `PHRASE_RENDER_READ_TIMEOUT_SECONDS` can override the phrase-render read
  timeout. These environment knobs are advanced diagnostics rather than normal
  CLI parameters.

## Research priorities

The practical next steps are:

1. Stabilize and provenance-version the solo/debate result sets rather than
   treating large local SQLite files as the only record of a research phase.
2. Continue remainder cycles and semantic-subtraction backfills where accepted
   roots still leave unexplained material.
3. Recompute analytics after meaningful extraction batches and evaluate whether
   attribution/collocation priors improve later decisions rather than merely
   reinforcing earlier glosses.
4. Freeze a speculative lexicon and run reproducible blind retranslations of
   the Enochian Keys, with dictionary and whole-word anchors explicitly
   disabled.
5. Tune and validate segmentation bias using the recorded piece-count,
   coverage, residual, and score-component diagnostics.
6. Connect the _Liber Loagaeth_ ingestion database to the tested extraction and
   translation layers.
7. Turn the current training-data utilities into a real modeling/evaluation
   pipeline, and add repeatable lint/type/CI checks.

## Broader aim

The broader value of the project is methodological. It is an experiment in how
to do computational philology when the corpus is tiny, irregular, historically
fraught, and possibly not language at all: preserve provenance, expose
uncertainty, separate deterministic evidence from LLM prose, and make every
seductive interpretation answerable to the data which produced it.

---

_This project remains experimental and actively evolving. All analyses,
definitions, and translations are speculative computational artifacts, not
definitive linguistic or historical claims._
