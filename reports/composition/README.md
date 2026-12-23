# Running the reconstruction experiment

## Individual predictions

Use one word per invocation. The default depth asks for a proposal and an independent check of its claims against the same evidence. Quick depth makes one call. Omit `--llm` to inspect the masked request before generating. The CLI defaults to a remote provider when generation is enabled, so the examples explicitly select local LM Studio.

```bash
poetry run enlm agentic-translate WORD --blind-test --analysis-source solo \
  --no-dictionary --llm --llm-mode local --format markdown --detail full
```

Replace `WORD` with a target. Leave boundaries open to test segmentation. For a separate experiment supply `--require-segment` with zero-based offsets. The report distinguishes recorded witnesses, trial subtractions, model roles, alternate readings and counterexamples. Full Markdown and JSON retain the exact requests, raw responses, selection and validation failures. An invalid review leaves a valid first answer visible.

The four personal test words are listed by spelling alone in `src/translation/reserved_words.txt`. They remain available as targets. They and their masked variants are excluded from training, benchmark sampling and model evidence. Existing historical analyses of NAZ and AX are development cases.

## Local benchmark

From the project root, choose unused output directories. No background job or automatic provider fallback is involved.

```bash
poetry run python -m translation.composition_benchmark dev runs/composition-dev
poetry run python -m translation.composition_benchmark test runs/composition-test
```

These commands use local LM Studio and the solo database. Pass `--analysis-source debate` or `both` to change sources. Check the loaded model before running. To continue an interrupted experiment use the same command with `--resume`. A changed model, method or evidence manifest requires a fresh directory. The test can make up to 120 calls.

The test draws 20 words of length two through four and 20 longer words. It includes possible compounds, near relatives, random controls and forms whose entire three-letter prefix family is withheld. These strata use spelling alone. They cannot certify a historical compound or etymological family. The ranker excludes all development and test targets together. Individual CLI tests exclude the requested target and reserved forms, so their inputs may differ.

Each case has a spelling comparison and a compositional prediction. Both use masked spellings. The spelling comparison retains the earlier retrieval rule and prompt with the extra experimental exclusions. The nearest baseline copies its first donor, ordered by longest shared substring and then alphabetically. Files include failures and abstentions. No call uses a target's parallel English sentence.

## Review and scoring

After the test finishes, create a shuffled score sheet. It opens the reference dictionary only after reading all prediction files.

```bash
poetry run python -m translation.composition_benchmark review runs/composition-test
```

Score the first answer and best answer among the supplied alternatives in `review.csv` before consulting `review-key.json`. Leave rows without references ungraded. Use the first score again when there are no alternatives.

| Score | Criterion |
|---|---|
| 4 | Faithful equivalent including distinguishing details |
| 3 | Core meaning recovered with a minor difference |
| 2 | A meaningful part recovered |
| 1 | Broad association only |
| 0 | Wrong, missing or unsupported |

Then use each row's ID to inspect the evidence and role claims in `review-key.json` and the associated reports. Count unsupported factual claims, including false matches and invented meanings, in `unsupported_claims`. Enter zero when there are none. Only count independently assessable roles in `judged_roles` and their correct subset in `correct_roles`. A familiar substring alone does not establish a role. These judgments require human review.

```bash
poetry run python -m translation.composition_benchmark score runs/composition-test
```

Compare first-answer scores with both baselines overall and for short and long words. Inspect unsupported claims, abstentions, component accuracy and best-of-three recovery. Reliability groups separate copied glosses, partial analyses and analyses citing witnesses for all pieces. Coverage measures citation availability. A small group cannot establish calibrated probabilities. Keep the feature opt-in pending better scores across lengths and fewer unsupported claims. Once inspected, the test set becomes historical evidence for future development.

## Unseen prose

```bash
poetry run enlm agentic-translate --leaf 1a --block 1 --compose-unknown \
  --analysis-source solo --llm --llm-mode local --max-llm-calls 4 --format markdown
```

This opt-in mode keeps recorded whole-word readings and uses the compositional engine for gaps. Phrase mode reserves calls for connected English prose and shows uncertainty in the word alignment table. Use `--blind-test` for a controlled individual test. Ordinary `--no-dictionary` alone can still reveal a recorded answer.

## Evidence limits

Source definitions are selected from the chosen read-only databases for words occurring in the source-language Keys. With dictionary access enabled, provenance flags further exclude noncanonical or extrapolated forms. With it disabled, independent occurrence, lexical filters and conflicting-source checks apply, but database provenance can be incomplete. The procedure cannot rule out undocumented editorial dependencies or earlier model exposure.

The four-fold structural ranker learns from overlap between English terms in other words. If it fails to beat a fixed heuristic on held-out prefixes, the heuristic is used. No Qwen weights change. A strong donor ranking alone does not demonstrate translation accuracy. A Liber Loagaeth interpretation remains a hypothesis even when a similar construction works on the Keys.
