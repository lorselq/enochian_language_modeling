# Single-Word Translation CLI

This document explains how to translate a single Enochian word (or a proposed
Enochian word) using the stored solo/debate insights databases. The focus is on
human-readable output and transparent evidence tracing so you can inspect *why*
any given definition is suggested.

## Architecture overview

```text
Input Word (NAZPSAD)
    ↓
[Repository Layer] Query DB for clusters, residuals, morph_hypotheses
    ↓
[Decomposition Layer] Beam-search segmentation (NAZ + PSAD)
    ↓
[Filtering Layer] Hard filters + soft scoring
    ↓
[Ranking Layer] Apply strategy (prefer-fewer/prefer-known/prefer-balance)
    ↓
[Synthesis Layer] Optional LLM reconstitution of meanings
    ↓
Output: Candidate definitions with evidence
```

**Why this design?**
- We start with *evidence* before we propose meaning, so the output is anchored
  in what the database actually contains.
- We separate decomposition, filtering, and ranking to make each decision
  auditable and tunable.
- LLM synthesis is optional and placed last, so it never overrides the evidence;
  it only refines a top-ranked candidate into a more readable phrase.

**Word-break example:** `NAZPSAD - NAZ = PSAD`.
This equation is the canonical subtraction framing used by the semantic-subtraction pipeline and guides downstream residual interpretation.

## Evidence sources

The translation pipeline pulls from several databases tables and fallbacks:

- **Clusters** (`clusters` table): Direct n-gram clusters with adjudicated
  glosses. These are the strongest signals.
- **Semantic subtraction residuals** (`root_residual_semantics`): Residual leftovers from
  prior runs represented as subtraction traces (`HOST - ROOT = RESIDUAL`) that suggest weak or partial evidence.
- **Morph hypotheses** (`morph_hypotheses`, accepted only): Extra hints accepted
  during analysis, used at low weight.
- **FastText neighbors** (fallback): When nothing else exists, we surface the
  closest embedding neighbors as a heuristic so you can still explore related
  forms.

## Strategy selection

Strategies help break ties or guide ranking when multiple decompositions are
plausible:

- **prefer-fewer**: Favors fewer morphs; useful when you believe long splits are
  overfitting the data.
- **prefer-known**: Favors morphs with higher usage counts in the evidence.
- **prefer-balance**: Favors splits with similar-length morphs; often a neutral
  baseline.

## CLI usage

The single-word translation command is available via the main `enlm` CLI and the
translation CLI.

### `enlm` entry point

```bash
poetry run enlm translate-word NAZPSAD
```

```bash
poetry run enlm translate-word NAZPSAD \
  --variant both \
  --strategy prefer-known \
  --top-k 5
```

Require literal decomposition spans with the repeatable `--require-segment`
option. Offsets are zero-based and are only needed when the substring occurs
more than once:

```bash
poetry run enlm translate-word MADRIAX --variant solo \
  --require-segment MAD AX@5
```

Every constrained span must remain one morph: `AX@5` rejects both `A + X` and
larger pieces such as `IAX`. Before decomposition or LLM setup, each required
root must exist in every selected insights database or in the enabled canonical
runtime dictionary. `--no-dictionary` makes accepted database evidence
mandatory. Missing roots terminate with status `2`; smaller substrings and raw
non-canon dictionary rows do not count.

### Translation CLI entry point

```bash
poetry run enochian-interpret translate-word NAZPSAD
```

```bash
poetry run enochian-interpret translate-word NAZPSAD --format json --pretty
```

### English to Enochian with `enochianify`

```bash
poetry run enochianify "sword"
poetry run enochianify "was" --sense "singular past tense of to be" --altproposals 2
poetry run enochianify "telephone"
poetry run enochianify "seal" --altsenses 2
poetry run enochianify "a feeling that is a mixture of joy and sadness" --local
poetry run enochianify "seal" --sense "marine mammal" --altproposals 2 --output "reports/seal.txt"
```

Run `poetry install` after updating an existing checkout to register the command.
The default database is the configured solo insights database. Use `--db PATH`
to select another insights database. The command reads canonical dictionary
entries and accepted root glosses, and uses accepted subtraction glosses when
the view is available. It sends shortlisted glosses and citations to the
selected model. It uses the local model configured in `.env_local` by default.
Use `--local` to select it explicitly or `--remote` to use `.env_remote`.
Existing scripts can use `--llm-mode local` or `--llm-mode remote`.
Use one backend selector per command.

Progress updates go to stderr. They show evidence lookup, the current model
stage, and elapsed time while the model is responding. The result goes to stdout.
Use `--output PATH` to also save the report as UTF-8 text. The command creates
missing parent directories and replaces an existing file at that path. If the
save fails, the report still appears on stdout and the command exits `2`.

An exact canonical match leads the results. For new forms, the model can
compare literal compounds, metaphorical compounds, and kennings. Supported
kennings lead when their meaning fits as well as the alternatives. The model
reviews generated finalists, and the command keeps independently validated
results if another candidate's review fails.

For a linked kenning, the model proposes a figurative image and its English
components. The command searches the selected database for words with those
senses, combines them using a cited connector pattern, and sends the results
through model review. The model can also draw on transparent compounds in
other languages. It glosses their components in English and can suggest
related images when a literal component is missing from the database. The
command tests combinations of accepted roots for these components and for
the target's essential features. Review checks the resulting meaning, the
placement evidence, and any distinctions that remain implicit. Ordinary
English articles and noun inflections carry little weight. An explicit count
like *two trees* remains part of the requested meaning. When there is no full
recommendation, the result can include reviewed approximations and the
closest database matches. Both show what meaning is still missing.

The command defaults to one English sense and one recommended Enochian form.
Use `--altsenses N` to explore up to N additional English senses. Use
`--altproposals N` to see up to N additional evidence-backed forms per sense.
The flags can be combined. `--sense` limits translation to the specified
meaning or usage context. The command asks for clarification in an interactive
terminal only when needed. The exit status is `0` when at least
one recommendation is available, `1` when the search yields none, and `2`
when a command, database, or model error occurs or clarification is required.
If the model's compose reply remains invalid, the command can still review
and return supported forms, with a diagnostic on stderr when proposals
are unavailable.

## Output formats

### Text format (default)

The text format emphasizes readability and wraps lines to 80 columns. It is
best when you want to quickly scan candidate senses in a terminal.

### JSON format

Use `--format json` for structured data, or `--format json --pretty` for a
human-readable JSON report.

#### JSON schema (simplified)

```json
{
  "word": "NAZPSAD",
  "variant": "solo",
  "variants_queried": ["solo"],
  "strategy": "prefer-balance",
  "timestamp": "2025-12-10T14:23:45Z",
  "llm_enabled": false,
  "llm_mode": "remote",
  "senses": [
    {
      "rank": 1,
      "variant": "solo",
      "morphs": ["NAZ", "PSAD"],
      "score": 7.82,
      "breakdown": {
        "coverage_ratio": 1.0,
        "residual_ratio": 0.0
      },
      "meanings": [
        {"morph": "NAZ", "definition": "rectangular prism", "provenance": "cluster"},
        {"morph": "PSAD", "definition": "sharp", "provenance": "residual"}
      ],
      "synthesized_definition": "sword, knife, cutting weapon",
      "concatenated_meanings": "rectangular prism + sharp",
      "confidence": 0.85,
      "warnings": []
    }
  ],
  "evidence": {}
}
```

## Edge cases & exit codes

- **No evidence**: The CLI returns a message that no direct evidence was found
  and shows FastText neighbors. Exit code is `1`.
- **Residual-only evidence**: The output includes
  `"provenance_note": "residual-only (observed as remainder)"` and the
  confidence is reduced by `0.2` to reflect weaker support.
- **Missing DBs / invalid input**: The CLI returns a clear error message and
  exits with code `2`.

## Tips for exploratory workflows

- Start with `--variant both` to compare solo and debate results side-by-side.
- Use `--strategy prefer-known` when exploring new or hypothetical compounds;
  it helps keep the output grounded in well-attested morphs.
- When using `--llm`, ensure `.env_remote` or `.env_local` exists so the
  synthesis step can initialize the chosen LLM backend.
