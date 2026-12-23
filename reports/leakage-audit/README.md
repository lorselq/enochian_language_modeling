# What could Qwen reconstruct without the answer?

The old reports cannot establish independent recovery. In a replay using the solo database, required segments and `--no-dictionary`, I replaced Qwen with a function that returned `{"theories":[]}`. The reports still gave **pillars of gladness**, **sword** and **heavens**. The program already had those answers.

## How information reached the report

[Excerpts from the old requests](before-excerpts.json) preserve the instructions and selected evidence from the replay. The definition and the proposed internal analysis had several paths into the output.

| Path | What happened | Treatment now |
|---|---|---|
| Whole word | The insights database retained source definitions even with the canonical dictionary disabled. The instruction asked for a verbatim copy. | Ordinary comparative reports identify the definition's source. The masked test excludes the target before fetching definitions. |
| Components | NAZ already had the prism gloss in both the evidence and ranked comparisons. The program supplied the calculated remainders, explicitly directing the model to use “gladness.” | Removed the family answer packet, open component glosses, geometry cues and remainder instructions from the comparison prompt. |
| Report generation | The program could print its calculated remainder in place of the model's role for a piece. | Model roles and program comparisons appear separately. An ordinary report can still show a recorded definition even if generation fails. |
| Prior idea | A specific NAZARTH–Nazareth comparison came from a [saved proposal](../naz/known_form_comparisons.json). It appeared in the report independently of Qwen. | The proposal is archived outside the translation code. |
| Indirect clues | Parallel English sentences, existing cluster analyses, prior readings and a dictionary-trained ranker can survive lookup restrictions. ARTH and AVABH also have dictionary entries extrapolated from these same compounds. | The masked test bypasses the entire translation service, including the ranker, memory, parallel texts and component analysis. |

## One masked run per case

I ran local `qwen/qwen4-35b-a3b` on the solo data. Each link contains the actual system message, user prompt, unmasked donor key, raw answer and checks computed afterward. The model received only the two messages. I compared the answers with recorded readings after generation and kept the misses.

| Hidden target | Qwen's answer | What the comparison shows |
|---|---|---|
| [NAZ](NAZ.json) | pillars | Two sources have “pillars.” Both begin **NAZA**. The third begins **NAZP** and means “sword.” The three do not establish a rectangular cross section or isolate the boundary. |
| [NAZARTH](NAZARTH.json) | hyacinth | The reference is “pillars of gladness.” Qwen took a word from NAZAVABH and overlooked another example beginning with NAZ. |
| [NAZAVABH](NAZAVABH.json) | pillar of the sword | The reference is “hyacinth pillars.” Qwen combined two donor objects and incorrectly treated NAZPSAD as beginning with NAZA. |
| [NAZPSAD](NAZPSAD.json) | gladness of joy | The reference is “sword.” Qwen cited the gloss “heavens” for “joy.” A valid example ID cannot guarantee that its gloss supports the claim. |
| [MADRIAX](MADRIAX.json) | lower heavens | The reference is “heavens.” Qwen copied OADRIAX and claimed an exact match. Only **ADRIAX** is identical. |
| [Synthetic control](synthetic-control.json) | apples | I kept NAZ's numeric patterns and replaced only the three example glosses with “apples of gold,” “green apples” and “ripe apples.” Qwen followed the replacement glosses. |

**Zero of four complete words matched exactly.** “Heavens” occurs in the MADRIAX guess, so an overlap score could reward a copied answer with a spurious modifier. The NAZ root and the control are separate experiments. The control shows sensitivity to the supplied glosses. It cannot rule out training exposure or show that the model learned morphology.

## Reproduce or inspect

Run from the project root. Omit `--llm` for a preview. The first command tests the proposed unit using translated compounds. The second holds out an entire compound and supplies only a boundary. Substitute the other two NAZ words to repeat their tests.

```bash
poetry run enlm agentic-translate NAZ --blind-test --analysis-source solo --no-dictionary --llm --llm-mode local --format json --pretty
poetry run enlm agentic-translate NAZPSAD --blind-test --require-segment NAZ@0 --analysis-source solo --no-dictionary --llm --llm-mode local --format json --pretty
poetry run enlm agentic-translate MADRIAX --blind-test --require-segment AX@5 --analysis-source solo --no-dictionary --llm --llm-mode local --format json --pretty
```

The test admits up to twelve other words occurring in the source-language Keys. It selects by longest contiguous overlap, using at least three letters for targets that long, or a supplied piece at least two letters long. It excludes the target, repeated-letter equivalents, configured lookup variants and their substrings. It reads short, unambiguous source glosses from the selected databases. It sends consistent letter numbers, any requested span offsets and those example glosses. The report preserves abstentions and invalid output. The checks compare strings, without interpreting the English or correcting predictions.

These are diagnostic cases we had already studied. Related entries can share an editorial origin, masked patterns remain recognizable, and the model's training data are unknown. For a measured evaluation, reserve unseen families before tuning, verify the provenance of each donor, and compare against a baseline that copies the closest form. Score the complete gloss and the individual proposed roles separately. Keep the existing dictionary ranker and lexical-overlap benchmark out of claims of independent discovery.
