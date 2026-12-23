"""Rank spelling comparisons by how often similar matches recovered a known gloss.

Train offline with python -m translation.component_ranker --train. Only structural
weights are saved. The CLI never needs training words or dictionary glosses to score.
"""

from collections import defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import zlib

from .word_witnesses import spelling_key

WEIGHTS = Path(__file__).with_name("component_weights.json")
FOLDS = 5
FEATURES = ("length", "target_fraction", "donor_fraction", "same_start", "same_end",
            "standalone", "same_size", "frequency", "agreement")
STOP = set("this that with they their them from which what your into thou thee unto shall have were these those upon will".split())


def terms(text):
    return {w.removesuffix("s") for w in re.findall("[a-z]{4,}", text.lower()) if w not in STOP}


def fold(word):
    return zlib.crc32(spelling_key(word).encode()) % FOLDS


def spans(word):
    return {word[i:j] for i in range(len(word)) for j in range(i + 2, len(word) + 1)}


def build_index(lexicon):
    index = defaultdict(list)
    for form, meaning in sorted(lexicon.items()):
        if terms(meaning):
            for span in spans(form):
                index[span].append((form, meaning))
    return index


def comparisons(word, parts, index):
    """Only complete supplied pieces can participate in a comparison."""
    for span in sorted(parts):
        rows = [(name, gloss) for name, gloss in index.get(span, ())
                if spelling_key(name) != spelling_key(word)]
        if not rows:
            continue
        counts = defaultdict(set)
        for name, gloss in rows:
            for term in terms(gloss):
                counts[term].add(spelling_key(name))
        size = len({spelling_key(name) for name, _ in rows})
        for name, gloss in rows:
            agreement = max(len(counts[t]) for t in terms(gloss)) - 1
            features = (len(span), len(span)/len(word), len(span)/len(name),
                        word.startswith(span) and name.startswith(span),
                        word.endswith(span) and name.endswith(span),
                        name == span, len(word) == len(name), math.log(size),
                        agreement / size)
            yield span, name, gloss, features


def score(features, weights):
    return sum(x * w for x, w in zip(features, weights))


@lru_cache(maxsize=1)
def models():
    return json.loads(WEIGHTS.read_text())["weights"]


def rank(word, groups, lexicon):
    weights = models()[fold(word)]
    pieces = {g["form"] for g in groups if len(g["form"]) >= 2}
    ranked = sorted(comparisons(word, pieces, build_index(lexicon)),
                    key=lambda row: -score(row[3], weights))
    result = []
    seen = set()
    for span, name, gloss, _ in ranked:
        if spelling_key(name) in seen:
            continue
        seen.add(spelling_key(name))
        result.append(dict(group=span, donor=name, gloss=gloss))
        if len(result) == 4:
            break
    return result


def canonical(rows):
    """Exclude marked variants, numeric labels and conflicting duplicates."""
    from .placeholder_glosses import is_numeric_meta_gloss, is_placeholder_gloss
    values = defaultdict(set)
    for row in rows:
        form = row["word"].upper()
        meaning = row.get("definition") or ""
        if (row.get("canon_word") and re.fullmatch("[A-Z]+", form) and terms(meaning)
                and not re.search("spelling|variant|conjectur", str(row.get("commentary")), re.I)
                and not is_numeric_meta_gloss(meaning) and not is_placeholder_gloss(meaning)):
            values[form].add(meaning)
    return {k: next(iter(v)) for k, v in values.items() if len(v) == 1}


def benchmark(lexicon):
    """Fit on training words only, including the vocabulary used to retrieve donors."""
    from sklearn.linear_model import LogisticRegression

    results, weights = [], []
    for test_fold in range(FOLDS):
        training = {k: v for k, v in lexicon.items() if fold(k) != test_fold}
        index = build_index(training)
        x, y, weights_by_word = [], [], []
        for word, meaning in sorted(training.items()):
            if len(word) < 5:
                continue
            # Optimize the choice *between* plausible donors. Thousands of short,
            # accidental matches otherwise dominate the fit for long targets.
            rows = list(comparisons(word, spans(word), index))
            longest = max((len(r[0]) for r in rows), default=0)
            contenders = [r for r in rows if len(r[0]) >= longest - 1]
            for _, _, candidate, features in contenders:
                weights_by_word.append(1 / len(contenders))
                x.append(features)
                y.append(bool(terms(meaning) & terms(candidate)))
        classifier = LogisticRegression(max_iter=500).fit(x, y, sample_weight=weights_by_word)
        coefs = classifier.coef_[0].round(7).tolist()
        weights.append(coefs)
        for word, meaning in sorted(lexicon.items()):
            if fold(word) != test_fold or len(word) < 5:
                continue
            rows = list(comparisons(word, spans(word), index))
            case = dict(word=word, reference=meaning, fold=test_fold)
            for label, key in (("longest", lambda r: len(r[0])),
                               ("learned", lambda r: score(r[3], coefs))):
                best = max(rows, key=key, default=None)
                guess = best[2] if best else ""
                case[label] = dict(span=best[0] if best else None, donor=best[1] if best else None,
                                   guess=guess, overlap=bool(terms(guess) & terms(meaning)),
                                   exact=guess.casefold() == meaning.casefold())
            results.append(case)
    totals = {label: {metric: sum(r[label][metric] for r in results)
                      for metric in ("overlap", "exact")} for label in ("longest", "learned")}
    return dict(features=FEATURES, weights=weights), dict(
        count=len(results), covered=sum(bool(r["learned"]["guess"]) for r in results),
        totals=totals, cases=results)


def main():
    import argparse
    from enochian_lm.common.config import get_config_paths
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Save the fitted structural weights")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    rows = json.loads(Path(get_config_paths()["dictionary"]).read_text())
    coefficients, report = benchmark(canonical(rows))
    if args.train:
        WEIGHTS.write_text(json.dumps(coefficients, indent=2) + "\n")
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k != "cases"})


if __name__ == "__main__":
    main()
