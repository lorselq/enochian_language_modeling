# Testing AX with the dictionary disabled

> Historical source-assisted analysis. The system had access to recorded glosses. See the [masked tests and leakage audit](../../leakage-audit/README.md) before interpreting these results.

**I would keep the ending fixed and let the model choose the stem analysis.** Both live Qwen runs recover “heavens” from the solo database. Only the open run gives an independent choice of where to divide MADRI.

| Local run | Constraint | Model result |
|---|---|---|
| [Open stem](MADRIAX-open.md) | AX at offset 5 | MADRI + AX. Trial gloss for MADRI is “heavens.” |
| [Fixed stem](MADRIAX-fixed.md) | M + AD + RI + AX | No separate English gloss for the four individual pieces. |

The model saw the source gloss of MADRIAX. The two runs test analysis given the denotation. They do not test whether Qwen could translate the complete word from scratch. The reports separate deterministic reconstruction from the grouping, example and roles proposed by Qwen.

## What the ending might do

**First try MADRI “heavens” with AX left untranslated.** PIRIPSAX and PIRIPSOL are both translated “heavens.” That makes PIRIPS a good candidate for the noun in that family. By analogy, try MADRI in the same position. A competing explanation is that the whole unit ADRIAX carries “heavens.” The M/O contrast on its own cannot choose between those explanations.

There is a useful test beyond those three words. BLIORA, BLIORB, BLIORS and BLIORT are glossed “comfort,” while BLIORAX has “to comfort.” Here the noun and verb differ in English. In the PIRIPS family the same English noun survives. A proposal for AX should explain both patterns or give evidence for treating the endings differently. In particular, English plural nouns alone cannot establish an Enochian plural suffix.

Key 19 also tests the idea that AX marks direct address. MADRIIAX opens “O you heavens, arise,” but PIRIPSAX occurs in “Let her course run with the heavens.” Only one addresses the heavens. Both have the final letters AX.

## Reproduce the live comparison

```bash
poetry run enlm agentic-translate MADRIAX --analysis-source solo --llm --llm-mode local \
  --no-dictionary --format markdown --detail full --speculative --require-segment AX@5
```

For the control, replace `AX@5` with `M@0 AD@1 RI@3 AX@5`. The original logs have been preserved. The live reports use the local Qwen4 35B A3B model. Model choices can vary between runs.

## Six-word regression check

These additional reports use the solo database, the explicit splits, quick depth and no model. They test what evidence survives on its own. Each stem reading remains conjectural.

| Stem | Complete form |
|---|---|
| [MADRI](MADRI.md) | [MADRIAX](MADRIAX.md) |
| [OADRI](OADRI.md) | [OADRIAX](OADRIAX.md) |
| [PIRIPS](PIRIPS.md) | [PIRIPSAX](PIRIPSAX.md) |

## Dictionary benchmark

We trained a comparison ranker, without changing Qwen's weights. In each of five folds the training lexicon supplies both training examples and candidate donors. The test words are absent from both. The benchmark excludes marked spelling variants and assigns doubled-letter spellings to the same fold. It uses no Keys or insights database. Other members of a family can occur in the training lexicon because finding them is the task.

For each held-out word of at least five letters, the ranker selects one other dictionary word with a shared contiguous substring of at least two letters. The model sees structural features such as how much of each word is shared, whether the positions agree, and how often other donors agree about English terms. The benchmark compares the selected donor's definition directly with the hidden target definition.

| Method | Shares an English content term | Matches the entire gloss |
|---|---:|---:|
| Longest shared substring | 217/557 (39.0%) | 23/557 (4.1%) |
| Learned ranking | 227/557 (40.8%) | 32/557 (5.7%) |

The revised method gained 16 overlap hits and lost six. It gained 11 exact matches and lost two. The first fit scored only 209 overlap hits. We revised the weighting to give each training word equal influence and concentrate on plausible competing donors. Those changes were informed by these same folds, so these are development results. They measure retrieval quality, not the accuracy of generated translations or the truth of a segmentation. MADRID, for example, is still a poor semantic match for MADRIIAX despite the long common spelling.

Run `poetry run python -m translation.component_ranker --report /tmp/ranking.json` for the per-word scores and chosen candidates. The saved coefficients contain no words or glosses. They order examples for analysis and do not override a recorded meaning.
