# EEBO-TCP source-quality policy v1

Status: frozen before construction or Enochian scoring of either quality target.

Policy ID: `eebo_source_quality_policy_v1`

Classifier inputs are restricted to cached TCP XML markup, raw source
characters and token boundaries, TCP document/year metadata, and occurrence or
document frequency. Enochian forms, meanings, candidate files, resemblance
scores, ranks, motivating examples, and prior null outcomes are prohibited
inputs.

## Observed source representation

An exhaustive inventory of the 1,933 eligible English `<TEXT>` trees found the
following directly relevant markup counts:

| Markup | Count | Treatment when a token touches/overlaps it |
| --- | ---: | --- |
| `GAP` | 552,192 | `uncertain_or_damaged` |
| `UNCLEAR` | 658 | `uncertain_or_damaged` |
| `ABBR` | 301,481 | `abbreviation_or_suspension` |
| `SUP` | 337,948 | `abbreviation_or_suspension` |
| `LB` | 4,429 | `line_break_fragment` when the boundary lies inside a token |
| `PB` | 279,414 | `other_transcription_affected` when the boundary lies inside a token |
| `MILESTONE` | 75,373 | `other_transcription_affected` when the boundary lies inside a token |
| `ADD` | 40 | `other_transcription_affected` |

No `EXPAN` or `G` element occurs in the acquired eligible English subset.
Other structural or styling elements, including `HI`, do not by themselves
make an occurrence non-ordinary.

Relevant encountered characters include:

| Character | Count | Treatment when adjacent to an alphabetic token |
| --- | ---: | --- |
| U+2223 `∣` DIVIDES | 1,786,114 | `line_break_fragment` |
| U+00A6 `¦` BROKEN BAR | 238,867 alphabet-internal occurrences | `line_break_fragment` |
| U+0304 COMBINING MACRON | 811,587 | `abbreviation_or_suspension` |
| U+00AF `¯` MACRON | 1 | `abbreviation_or_suspension` |
| U+0301 COMBINING ACUTE | 557 | `other_transcription_affected` |
| U+0332 COMBINING LOW LINE | 27 | `other_transcription_affected` |
| U+0308 COMBINING DIAERESIS | 1 | `other_transcription_affected` |

Ordinary spaces, newlines, apostrophes, commas, full stops, hyphen-minus,
dashes, braces, bullets, and middle dots remain token delimiters under the
frozen Milestone 3 tokenizer. They are not automatically quality flags:
hyphen-minus cannot be prospectively distinguished as lexical punctuation or a
line continuation, while TCP's dedicated `∣`/`¦` characters provide explicit
line-break evidence.

## Occurrence classification

The classifier reproduces the frozen tokenizer before type deduplication and
retains each occurrence's raw lexical span, comparison form, TCP ID, year,
token-order locator, quality class, and reason codes. Precedence affects only
the primary class; all applicable reason codes are retained.

1. `uncertain_or_damaged`: the token overlaps `UNCLEAR`, touches the existing
   `GAP`/`UNCLEAR` uncertainty sentinel, or otherwise contains the uncertainty
   sentinel. Existing Milestone 3 exclusions remain excluded from the full
   target; additionally detected uncertain occurrences cannot establish clean
   attestation.
2. `line_break_fragment`: the token is directly adjacent to `∣` or `¦`, or an
   `LB` boundary lies inside the token assembled by the frozen reader.
3. `abbreviation_or_suspension`: the token overlaps `ABBR` or `SUP`, or is
   directly adjacent to U+0304/U+00AF macron notation.
4. `other_transcription_affected`: the token overlaps `ADD`, crosses a `PB` or
   `MILESTONE` boundary, or is adjacent to another encountered combining mark.
5. `ordinary_surface`: none of the preceding source-internal conditions apply.

The classifier never reconstructs a complete word across `∣`, `¦`, a macron,
or markup. It classifies the exact occurrence form exposed by the frozen
tokenizer.

## Type eligibility

- `eebo_full_frozen_v1` remains the unchanged 954,238-form Milestone 3 target.
- `eebo_clean_attested_v1` includes a comparison form if at least one occurrence
  included by the frozen reader is `ordinary_surface`.
- `eebo_clean_multidoc_v1` includes a clean-attested form only when its ordinary
  occurrences occur in at least two distinct TCP documents.

Singletons and rare forms remain in the primary clean-attested target. No token
frequency threshold and no document-frequency threshold other than the single
predeclared multidocument rule is tested. Rare does not mean erroneous.

Mixed-provenance types retain all clean and flagged counts. A suspicious
occurrence does not exclude a type that has an independent ordinary occurrence.
