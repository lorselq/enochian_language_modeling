# What remains when AX is removed?

> Historical source-assisted analysis. The system had access to recorded glosses. See the [masked tests and leakage audit](../leakage-audit/README.md) before interpreting these results.

For the latest local Qwen runs using `--no-dictionary`, see the [open and fixed stem comparison](no-dictionary/README.md). The six reports below retain the earlier dictionary-enabled results.

**PIRIPS gives the clearest result.** Try “heaven” or “the heavens” for PIRIPS. The English sense survives two changes of ending. For MADRI, try “the heavens” and for OADRI try “the lower heavens,” with less confidence. For those two stems we have a contrast in the beginning of the word, but we lack a second uncontested ending.

| Requested pieces | Proposed stem reading | Recorded complete word |
|---|---|---|
| M + AD + RI | [MADRI](MADRI.md) · the heavens | [MADRIAX](MADRIAX.md) · heavens |
| O + AD + RI | [OADRI](OADRI.md) · the lower heavens | [OADRIAX](OADRIAX.md) · lower heavens |
| P + I + RI + PS | [PIRIPS](PIRIPS.md) · heaven, the heavens | [PIRIPSAX](PIRIPSAX.md) · heavens |

The six linked dossiers retain the individual pieces and their nested combinations. The readings in the middle column are hypotheses for testing in a sentence. The following assessment weighs the comparisons separately from the model's suggestions.

## M + (AD + RI) versus O + (AD + RI)

The strongest clue comes from reading the two expressions together. In the charge of Key 30, *MADRIIAX, TORZULP. OADRIAX OROCHA, ABOAPRI* addresses the heavens and then speaks of the lower heavens beneath them. The dictionary identifies MADRIAX as a spelling of MADRIIAX. The doubled I therefore supplies context for MADRIAX, without providing a second witness for an ending IAX.

1. Take MADRIAX as “heavens.” In “O you heavens” at 30.1, the English speaker is addressing the heavens. There is no need to allocate “O you” to a particular piece.
2. Exchange M for O. The dictionary assigns “lower heavens” to OADRIAX at 30.118 and “beneath” separately to OROCHA at 30.119. That leaves a real distinction to explain even after accounting for the following word.
3. Hold AD + RI + AX constant. The common referent is the heavens. **If AX contributes something separate, AD + RI is a candidate for “heavens.”** Under this reading, M + ADRI names the heavens addressed and O + ADRI names the ones below them. A second M/O pair with the same difference would strengthen the case for O contributing “lower.” M need not mean “upper.”
4. There is a competing division. ADRIAX could carry “heavens” as a unit. The pair alone cannot decide how much belongs to ADRI. MADRID “iniquity” (9.38, 10.75) also cautions against assuming that every MADRI spelling contains this same stem.

The alternative grouping MAD + RI deserves a test because MAD occurs independently as “your God” (3.60). But reading MAD that way leaves RI to explain the jump from “your God” to “heavens,” and gives no parallel explanation for OAD + RI. The M/O comparison explains more of the observed contrast. “Except” for M (3.22), “five” for O (11.5), and the noncanonical “in the third” for AD do not reconstruct this pair. I would leave AD and RI individually open.

## (P + I + RI + PS) with three endings

| Attested form | English context | What the comparison tests |
|---|---|---|
| PIRIPS + AX | “let it run with the heavens” (30.59) | The heavens serve as a point of comparison for a course or motion. |
| PIRIPS + OL | “the brightness of the heavens” (5.12, 30.21) | “Heavens” survives replacing AX with OL. Brightness belongs to the surrounding expression. |
| PIRIPS + ON | “the third heaven” (8.3) | The referent survives again. One example cannot establish that ON means “third.” |

This gives a reason to prefer “heaven” over “piercing radiance.” In the OL example, substituting the latter would yield “the brightness of piercing radiance.” It would also leave “the third heaven” unexplained.

PI “she” and I “is” are possible independent readings. Neither explains the three uses here. The database suggests “heavens” for IRI, RIPS, and IRIPS, drawing repeatedly on the same three words. Because P, I, RI, and PS all stay fixed, the comparisons cannot distinguish those proposals. An attested word preserving RIPS while replacing PI would help. Splitting PIR + IPS would cut through the required RI, so it is outside this analysis.

## What might AX contribute?

- **“Surround” or “encircle.”** The noncanonical dictionary entry permits a trial paraphrase, “the heavens that surround us.” It fits a spatial picture, but no cited translation requires that extra action. The motion in Key 30.58 already has its own expression, PARMGI, “let run.”
- **An ending with no separately translated English word in these examples.** This is my working choice. It accounts for PIRIPSAX and PIRIPSOL both being rendered “heavens.” A grammatical distinction could still be present. Finding the same stem in otherwise comparable sentences with and without AX would test it.
- **“Heavens” in AX itself.** This would conveniently explain all three AX words, but the same sense persists in PIRIPSOL and PIRIPSON. BLIORAX “to comfort” (16.9), CAMLIAX “spoke” (11.2), and GIZYAX “earthquakes” (10.43) also show how unreliable final letters alone would be. Their spellings do not prove they share one suffix.

## Evidence and run details

The references use the project's [dictionary and Key citations](../../src/enochian_lm/root_extraction/data/dictionary.json) and [Key texts](../../src/enochian_lm/root_extraction/data/enochian_keys.json). The six reports use solo analysis, quick depth, dictionary evidence, and one local Qwen4 35B A3B response per word. Saved responses were replayed through the final citation checks. A discarded model explanation leaves the comparative evidence intact. Confidence for a recorded gloss applies only to the complete word.
