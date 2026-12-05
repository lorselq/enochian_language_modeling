# Patten comparison-unit and normalization questions

This memo records decisions that the source audit makes necessary. It is not a
normalization policy. Counts come from the checksum-pinned TCP and LEME
artifacts through package APIs and are reproduced in
`notebooks/00_patten_source_audit.ipynb`.

## What becomes one `ExternalLexeme`?

TCP defines 5,651 lexical subentries in 185 entry groups; LEME defines 5,684
word entries in 187 groups. Most align one-to-one, but source structure alone
does not force every TCP subentry to be one eventual comparison unit. There
are 1,189 TCP heads with at least two period-terminated chunks under a purely
diagnostic punctuation count. The maximum observed count is six. This pattern
includes heads such as `Aalee. Aalac.` and damaged grouped heads.

Decision needed: whether the source-defined TCP subentry remains the stored
lexical object while zero or more separately provenance-linked comparison
views represent its apparent forms, or whether some mechanically demonstrated
source structures warrant several lexical objects.

## Should LEME segmentation influence that decision?

LEME documents two concrete differences from TCP segmentation:

- one damaged TCP subentry corresponds to the two LEME entries `Ceilo.` and
  `Κείραι`;
- `Dabath.` is embedded in the TCP `DAbai.` subentry text but is promoted to a
  LEME word entry.

LEME also excludes one non-glossary Latin record and retains 32 entries from a
repeated page that TCP marks as duplicate. Its two extra groups are empty
`alpha` boundaries before `ELIZABETH.` and `Ellasar.`. This makes LEME strong
editorial evidence but not an automatically superior segmentation.

Decision needed: what evidentiary role LEME segmentation has, and how an
alternate LEME view is recorded without counting the same historical work
twice.

## How should grouped TCP heads be represented?

The period-chunk diagnostic yields 1,038 heads with two apparent forms, 125
with three, 19 with four, five with five, and two with six. It also yields 79
heads with no period-terminated chunk, showing that a simple `split(".")`
policy would be incomplete. Heads contain commas, hyphens, em dashes, colons,
an ampersand, parentheses, and TCP glyph punctuation in addition to periods.

Decision needed: define explicit patterns, exceptions, and a provenance link
from every derived view to the unsplit `RawSourceEntry`. Do not infer the rule
from the motivating Enochian examples.

## Are gap-containing forms eligible for the primary experiment?

TCP has 360 gap-containing heads and 371 headword gap elements. Of those
heads, 357 retain some visible text and three are gap-only/unusable. Gap
metadata records the source uncertainty; the parser never restores letters.
LEME sometimes supplies editorially legible forms where TCP retains a gap,
including the `Ceilo.` / `Κείραι` segmentation case.

Decision needed: whether partially legible heads are excluded, searched only
through surviving fragments, or exposed through an explicitly attributed
secondary editorial representation. Any choice changes search opportunity and
must later be mirrored in confirmatory procedures.

## Are gap-only forms excluded?

Three records have gaps but no usable head text. They remain important source
records and locators, but they provide no uninterpreted character string for
formal comparison.

Decision needed: whether they remain audit-only records outside the candidate
population. If excluded, record the reason rather than deleting them from the
raw dataset.

## How should punctuation be handled?

After removing only explicit gap display markers for diagnostics, TCP heads
contain 6,970 periods, 35 commas, 23 hyphens, 19 em dashes, 13 colons, 12
`▪` glyphs, two ampersands, and one pair of parentheses. Punctuation carries
both entry formatting and potentially source-visible form information.

Decision needed: distinguish source markup/entry delimiters from comparison
views such as punctuation-insensitive strings. Preserve the original form and
the exact transformation path for every view.

## How should capitalization be handled?

The diagnostic categories are 4,388 initial-uppercase, 1,226 mixed-case, 11
all-lowercase, six all-uppercase, and 20 with no visible letters. Mixed case
can reflect grouped forms, initials, or source typography rather than a single
uniform lexical convention.

Decision needed: whether a case-folded comparison view is appropriate and,
if so, how the raw case-bearing form remains available for auditing.

## How should historical characters and inline markup be handled?

Sixteen heads contain non-basic-Latin letters. Observed characters include
`ë`, `è`, `à`, and Greek letters. Head markup contains 371 `gap`, 12 `g`, 11
`hi`, three `unclear`, and one `seg` elements. In this source, these preserve
illegibility, TCP glyph references, emphasis, uncertain readings, and an
inline segment respectively. They do not all imply the same transformation.

Decision needed: specify tag-by-tag source rendering and comparison behavior,
including whether historical characters remain literal, receive an
independent comparison view, or make a form ineligible. Raw XML must remain
the authority.

## Which transformations are source cleanup versus comparison views?

The raw TCP record, TCP locator, source bytes, and markup are immutable source
evidence. LEME grouping is a separately attributed editorial representation.
Case folding, punctuation removal, character substitution, variant splitting,
and any historical-character mapping change the search representation and
therefore the number of search opportunities.

Decision needed: define a narrow boundary between lossless source rendering
and explicitly named comparison views. Each view must retain its source entry,
input representation, ordered transformations, parameters, and output. The
future confirmatory track must grant null forms equivalent transformation and
search opportunity.
