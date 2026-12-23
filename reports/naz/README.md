# NAZ and the shape of a pillar or blade

> Historical source-assisted analysis. The system had access to recorded glosses. See the [masked tests and leakage audit](../leakage-audit/README.md) before interpreting these results.

My trial reading of **NAZ** is **a long, straight-sided object, like a bar**. The solo database gives the more specific “something shaped like a rectangular prism.” I would keep that as the geometric hypothesis and test how much of it the passages actually require.

| Analysis | Recorded translation | What the comparison suggests |
|---|---|---|
| [NAZ + ARTH](NAZARTH.md) | pillars of gladness | If NAZ supplies the pillars, ARTH supplies **gladness**. |
| [NAZ + AVABH](NAZAVABH.md) | hyacinth pillars | Under the same assumption, AVABH supplies **hyacinth**. |
| [NAZ + PSAD](NAZPSAD.md) | sword | A sword blade could share the long, straight outline of a pillar. The word for the whole weapon gives no independent definition of PSAD. |

## Which letters carry “pillar”?

Key 5 counts **19 pillars of gladness**. Key 8 describes a heaven made of **26 hyacinth pillars**. The counts and English nouns support comparing physical objects. The English order changes while the proposed Enochian order remains the same.

The two words have a longer common beginning than the one we supplied. Both of these divisions account for the two translations equally well.

| Candidate common unit | Key 5 | Key 8 |
|---|---|---|
| NAZ | NAZ + ARTH | NAZ + AVABH |
| NAZA | NAZA + RTH | NAZA + VABH |

The [dictionary](../../src/enochian_lm/root_extraction/data/dictionary.json) explicitly describes ARTH and AVABH as extrapolations from the two compounds. Using them to choose the first row would count the same evidence twice. An independent contextual use of ARTH or AVABH would help settle the boundary.

## Why the sword matters

Key 1 compares the sun to **a sword** and the moon to **a through-thrusting fire**. This is where the strict gloss “pillar” runs into trouble. The shape reading offers a way to connect an architectural support and the blade of a weapon. A blade may taper, and a pillar may be round. None of the three passages specifies a rectangular cross section.

Two other words help test the weapon reading. Key 13 addresses **NAPEAI**, “swords of the south.” Key 9 has **NAPTA**, “two-edged swords.” The language already has ways to name swords without NAZ. One possibility is that NAZPSAD highlights the shape of the blade in the solar comparison.

Qwen proposed “longer and narrower” for PSAD. I would not adopt that gloss. A narrow pillar can have the same proportions. **“Edged”** gives a more discriminating trial reading because a cutting edge distinguishes a blade from a pillar. It remains a guess based on the object. A second use of PSAD for a cutting tool, or for an object with no cutting edge, would make the guess testable.

## What if NAZARTH echoes Nazareth?

NAZARTH is NAZARETH with the E omitted. The project's [lexical echo investigation](../../investigations/lexical_echoes/README.md) identifies this as a previously noticed resemblance. The counted objects in Key 5 still need a translation even if the spelling was chosen to echo a name.

Set NAZARTH aside. NAZAVABH and NAZPSAD now agree on exactly **NAZ** at the beginning, but the repeated English noun disappears. The shorter boundary has a spelling argument. Its shape interpretation depends on whether the pillar and the blade were grouped together intentionally. The most useful new example would be another **NAZ followed by a consonant**, with a translation describing its shape independently.

## How the runs were made

All three reports used local Qwen, the solo database, and the prefix constraint below. Only the prefix was fixed. The endings were free. The database already contains the whole-word glosses and the rectangular-prism proposal. These runs test compositional reasoning, not blind discovery. The name comparison is a separate review note excluded from model evidence.

```bash
poetry run enlm agentic-translate NAZARTH --analysis-source solo \
  --llm --llm-mode local --no-dictionary --format markdown --detail full \
  --speculative --require-segment NAZ@0
```

Change the target to NAZAVABH or NAZPSAD to inspect the corresponding analysis. The bilingual contexts come from the [Keys](../../src/enochian_lm/root_extraction/data/enochian_keys.json).
