"""Build a source-only lexicon and compare possible divisions of an unseen word."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import zlib

from enochian_lm.common.sqlite_bootstrap import sqlite3

from .research import gloss
from .research_corpus import read_leaf, tokens
from .segment_constraints import span_respects_required_segments
from .substitution_aliases import build_lookup_variants, load_lookup_substitution_rules
from .word_witnesses import spelling_key

RESERVED = frozenset(Path(__file__).with_name("reserved_words.txt").read_text().split())
REFERENCE = re.compile(r"\b[A-Z]{2,}\b|(?i:extrapolat|derived from|variant of|spelling of|conjectur|see also)")
FEATURES = ("length", "coverage", "donor_fraction", "initial", "final", "standalone",
            "ambiguity", "agreement", "context", "other_piece", "contradictions", "single_letter")
UNTRAINED = (0.4, 1.2, 0.7, 0.35, 0.35, 1.4, -0.35, 1.0, 0.5, 0.6, -0.2, -1.0)


@lru_cache(maxsize=8192)
def aliases(word, rules):
    return frozenset(spelling_key(form) for form in build_lookup_variants(word, rules))


def masked(forms, rules):
    return {v for word in forms for v in aliases(word, rules)}


def source_lines(paths):
    keys = json.loads(paths["dictionary"].with_name("enochian_keys.json").read_text(encoding="utf8"))
    for key, sections in keys.items():
        for section, text in sections.items():
            if section.startswith("ench_") and isinstance(text, str):
                for i, sentence in enumerate(re.split(r"[.?!]+", text)):
                    yield f"{key}.{section}.{i+1}", [t["token"] for t in tokens(sentence)]


def evidence(paths, sources, excluded, *, dictionary=False):
    """Filter before querying raw definitions. Never use cluster or residual labels."""
    rules = load_lookup_substitution_rules(paths["substitution_map"])
    excluded = set(excluded) | RESERVED
    hidden = masked(excluded, rules)
    lines = dict(source_lines(paths))
    locations = defaultdict(set)
    for ref, words in lines.items():
        for w in words:
            locations[w].add(ref)
    forbidden = {w for w in locations if spelling_key(w) in hidden}
    names = sorted(locations.keys() - forbidden)
    if dictionary and paths["dictionary"].is_file():
        # Use provenance only. Even a canonical row can be a back-formation.
        rows = json.loads(paths["dictionary"].read_text(encoding="utf8"))
        allowed = set()
        for r in rows:
            word = r["word"].upper()
            if word in forbidden or not r.get("canon_word"):
                continue
            notes = " ".join(str(x.get("commentary", "")) for x in [r, *r.get("senses", [])])
            if not re.search("extrapolat|derived from|conjectur|not used|not occur|spelling|variant", notes, re.I):
                allowed.add(word)
        names = [w for w in names if w in allowed]
    readings = defaultdict(lambda: defaultdict(set))
    for source in sources:
        with closing(sqlite3.connect(paths[source].resolve().as_uri() + "?mode=ro", uri=True)) as db:
            for i in range(0, len(names), 500):
                batch = names[i:i + 500]
                marks = ",".join("?" for _ in batch)
                rows = db.execute("SELECT DISTINCT upper(trim(source_word)), trim(definition) "
                                  f"FROM raw_defs WHERE upper(trim(source_word)) IN ({marks})", batch)
                for word, value in rows:
                    readings[word][value].add(source)
    lexicon = {}
    for word, senses in readings.items():
        if len(senses) != 1:
            continue
        value, origins = next(iter(senses.items()))
        if not value or not re.fullmatch(r"[a-zA-Z'-]+(?:,? [a-zA-Z'-]+){0,9}", value) or not gloss(value):
            continue
        if REFERENCE.search(value) or any(spelling_key(t.upper()) in hidden for t in value.split()):
            continue
        lexicon[word] = dict(word=word, gloss=value, sources=sorted(origins))
    corpus = Corpus(lexicon, lines, locations, rules, hidden)
    # Drop dependent fragments before fitting, as well as during retrieval.
    for word in excluded:
        corpus.lexicon = corpus.eligible(word)
    corpus.spellings = {spelling_key(w) for w in corpus.lexicon}
    return corpus


class Corpus:
    def __init__(self, lexicon, lines, locations, rules, hidden):
        self.lexicon = lexicon
        self.spellings = {spelling_key(w) for w in lexicon}
        self.lines = lines
        self.locations = locations
        self.folded = {w: spelling_key(w) for w in locations}
        self.refs = defaultdict(set)
        for word, refs in locations.items():
            self.refs[self.folded[word]].update(refs)
        self.leaf_context = None
        self.rules = rules
        self.hidden = hidden
        self.neighbors = defaultdict(set)
        for words in lines.values():
            for a, b in zip(words, words[1:]):
                self.neighbors[a].add((1, b))
                self.neighbors[b].add((-1, a))

    def eligible(self, target):
        # A component seen only in the example under investigation cannot
        # independently establish the proposed division.
        blocked = aliases(target, self.rules)
        refs = {ref for form in blocked for ref in self.refs.get(form, ())}
        return {w: r for w, r in self.lexicon.items() if self.folded[w] not in blocked
                and (w not in target or self.locations[w] - refs)}

    def contexts(self, target, paths, lexicon, surrounding=()):
        """Only independent neighboring glosses and anonymous recurrence patterns."""
        hits = []
        lines = [(ref, self.lines[ref]) for ref in sorted(self.locations.get(target, ()))]
        if surrounding:
            lines.insert(0, ("input", surrounding))
        if not self.locations.get(target) and "leaves" in paths:
            if self.leaf_context is None:
                self.leaf_context = defaultdict(list)
                for leaf in ("1a", "1b"):
                    try:
                        for i, text in enumerate(read_leaf(leaf, paths, []), 1):
                            words = [t["token"] for t in tokens(text)]
                            for name in set(words):
                                self.leaf_context[name].append((f"{leaf}.{i}", words))
                    except (ValueError, OSError):
                        continue
            lines.extend(self.leaf_context.get(target, []))
        for ref, words in lines:
            for i, form in enumerate(words):
                if form != target:
                    continue
                window = [words[j] if 0 <= j < len(words) else None for j in (i-2, i-1, i+1, i+2)]
                hits.append(dict(ref=ref, neighbors=window))
        hits.sort(key=lambda h: -sum(w in lexicon for w in h["neighbors"]))
        return hits[:4]


@lru_cache(maxsize=4096)
def terms(text):
    words = re.findall(r"[a-z]+", text.lower())
    content = {t.removesuffix("s") if len(t) > 4 else t for t in words
               if t not in {"a", "the", "an", "of", "to", "and", "in", "with", "for"}}
    return frozenset(content or words)


def spans(word):
    for i in range(len(word)):
        for j in range(i+1, len(word)+1):
            yield i, j, word[i:j]


def index_words(lexicon):
    index = defaultdict(set)
    for word in lexicon:
        for _, _, piece in spans(word):
            if len(piece) > 1 or piece == word:
                index[piece].add(word)
    return index


def comparisons(target, lexicon, corpus, index):
    """One row for each span and eligible witness. Positions are zero based."""
    for i, j, piece in spans(target):
        words = sorted(index.get(piece, set()) & lexicon.keys())
        if not words:
            continue
        counts = Counter(term for _, term in {(spelling_key(w), term)
                         for w in words for term in terms(lexicon[w]["gloss"])})
        for w in words:
            agree = max((counts[t]-1 for t in terms(lexicon[w]["gloss"])), default=0)
            features = (len(piece), len(piece)/len(target), len(piece)/len(w),
                        int(i == 0 and w.startswith(piece)), int(j == len(target) and w.endswith(piece)),
                        int(w == piece), math.log(len(words)), math.log1p(agree),
                        math.log1p(len(corpus.neighbors[target] & corpus.neighbors[w])),
                        int(target[:i] + target[j:] in lexicon),
                        (len(words)-1-agree)/len(words), int(len(piece) == 1))
            yield (i, j), w, features


def score(features, weights):
    return sum(f * w for f, w in zip(features, weights))


def train(corpus):
    """Compare structural donor ranking with a fixed heuristic on held-out groups.

    Labels concern only term recovery. No words, glosses or identifiers are fitted.
    The caller has already removed all evaluation targets and their aliases.
    """
    lex = corpus.lexicon
    if len(lex) < 50:
        return UNTRAINED, dict(method="heuristic", training_words=len(lex))
    from sklearn.linear_model import LogisticRegression

    def fold(w):
        return zlib.crc32(spelling_key(w)[:3].encode()) % 4

    def rows(names, eligible):
        index = index_words(eligible)
        for target in sorted(names):
            pool = {w: r for w, r in corpus.eligible(target).items() if w in eligible}
            expected = terms(lex[target]["gloss"])
            trials = [(f, int(bool(expected & terms(pool[w]["gloss"]))))
                      for _, w, f in comparisons(target, pool, corpus, index)]
            if trials:
                yield trials

    def fit(groups):
        vectors, labels, weights = [], [], []
        for group in groups:
            for vector, label in group:
                vectors.append(vector)
                labels.append(label)
                weights.append(1 / len(group))
        if len(set(labels)) < 2:
            return UNTRAINED
        model = LogisticRegression(max_iter=300).fit(vectors, labels, sample_weight=weights)
        return tuple(model.coef_[0].round(6).tolist())

    learned = heuristic = total = 0
    for k in range(4):
        training = {w: v for w, v in lex.items() if fold(w) != k}
        weights = fit(rows(training, training))
        for group in rows(lex.keys() - training.keys(), training):
            learned += max(group, key=lambda r: score(r[0], weights))[1]
            heuristic += max(group, key=lambda r: score(r[0], UNTRAINED))[1]
            total += 1
    use = learned > heuristic
    weights = fit(rows(lex, lex)) if use else UNTRAINED
    return weights, dict(method="learned" if use else "heuristic", training_words=len(lex),
                         validation_words=total, learned_hits=learned, heuristic_hits=heuristic,
                         features=dict(zip(FEATURES, weights)))


def divisions(target, segments, rows, lexicon, limit=6):
    """Bounded dynamic programming over exact spans, retaining unsupported gaps."""
    n = len(target)
    beam = {0: [(0, [])]}
    for j in range(1, n+1):
        options = []
        for i in range(j):
            piece = target[i:j]
            if not span_respects_required_segments(i, j, piece, segments):
                continue
            donors = rows.get((i, j), [])
            if piece in lexicon:
                value = len(piece) * (1.7 if len(piece) > 1 else 0.8)
            elif donors:
                best, _ = donors[0]
                value = len(piece) * (0.7 + 0.45 * math.tanh(best / 3))
            else:
                value = -0.55 * len(piece)
            for previous, path in beam[i]:
                options.append((previous + value - 0.7, path + [(i, j)]))
        beam[j] = sorted(options, key=lambda x: (-x[0], x[1]))[:limit]
    analyses = [path for _, path in beam[n]]
    # A cut beside a long independent word can lose to many tiny matches.
    # Keep both orientations available even if the beam filled up first.
    if not segments:
        for i in range(1, n):
            left, right = target[:i], target[i:]
            if ((left in lexicon and right in lexicon) or
                    (left in lexicon and len(left) > n / 2) or
                    (right in lexicon and len(right) > n / 2)):
                path = [(0, i), (i, n)]
                if path not in analyses:
                    analyses.append(path)
    if not segments and [(0, n)] not in analyses:
        analyses.append([(0, n)])
    return analyses


def contrast(piece, word, lexicon):
    """Subtract a separately translated prefix or suffix in either direction."""
    if word == piece:
        return
    if word.startswith(piece):
        other = word[len(piece):]
    elif word.endswith(piece):
        other = word[:-len(piece)]
    else:
        return
    if other not in lexicon:
        return
    meaning = lexicon[word]["gloss"]
    for gloss_part in lexicon[other]["gloss"].split(", "):
        match = re.search(rf"\b{re.escape(gloss_part)}\b", meaning, re.I)
        if match:
            rest = (meaning[:match.start()] + meaning[match.end():]).strip()
            rest = re.sub(r"^(?:of|the|a|an) | of$", "", rest, flags=re.I)
            if rest:
                return other, rest


def matched_changes(target, lexicon, cuts):
    """Find AB, XB, AY for unseen XY. Each change must affect a different English word."""
    found = {}
    for cut in cuts:
        x, y = target[:cut], target[cut:]
        left = sorted(w for w in lexicon if w.startswith(x) and len(w) > cut)
        right = sorted(w for w in lexicon if w.endswith(y) and len(w) > len(y))
        for xb in left:
            for ay in right:
                ab = ay[:-len(y)] + xb[cut:]
                if ab not in lexicon or len({spelling_key(w) for w in (ab, xb, ay, target)}) < 4:
                    continue
                base, first, last = [lexicon[w].lower().split() for w in (ab, xb, ay)]
                if not 2 <= len(base) == len(first) == len(last) <= 6:
                    continue
                delta = [[i for i, token in enumerate(row) if base[i] != token]
                         for row in (first, last)]
                if len(delta[0]) != 1 or len(delta[1]) != 1 or delta[0] == delta[1]:
                    continue
                i, j = delta[0][0], delta[1][0]
                if not all(w.isalpha() and len(w) > 2 for w in (first[i], last[j], base[i], base[j])):
                    continue
                base[i], base[j] = first[i], last[j]
                key = (ab, xb, ay)
                if key in found or len(found) < 3:
                    found.setdefault(key, dict(cuts=[], forms=list(key), trial=" ".join(base)))["cuts"].append(cut)
    return list(found.values())


def prepare(target, segments, corpus, weights, paths, surrounding=()):
    lexicon = corpus.eligible(target)
    rows = defaultdict(list)
    for span, w, features in comparisons(target, lexicon, corpus, index_words(lexicon)):
        rows[span].append((score(features, weights), w))
    for group in rows.values():
        group.sort(key=lambda r: (-r[0], r[1]))
    paths_to_try = divisions(target, segments, rows, lexicon)
    if not paths_to_try:
        raise ValueError("No division preserves every required span.")
    cuts = (sorted({j for path in paths_to_try for _, j in path[:-1]})
            if segments else range(1, len(target)))
    changes = matched_changes(target, {k: v["gloss"] for k, v in lexicon.items()}, cuts)
    for cut in sorted({i for change in changes for i in change["cuts"]}):
        path = [(0, cut), (cut, len(target))]
        if not segments and path not in paths_to_try:
            paths_to_try.append(path)
    chosen = {}
    for path in paths_to_try:
        for i, j in path:
            chosen.setdefault((i, j), None)
    # Larger nested spans may explain more than the individual required pieces.
    for path in paths_to_try:
        for start in range(len(path)):
            for end in range(start+1, len(path)):
                span = (path[start][0], path[end][1])
                if segments or span in rows:
                    chosen.setdefault(span, None)
    donors = {}
    links = {}
    def include(w):
        donors.setdefault(w, lexicon[w])

    for change in changes:
        for w in change["forms"]:
            include(w)
    for i, j in chosen:
        if target[i:j] in lexicon:
            include(target[i:j])
    for rank in range(4):
        for i, j in chosen:
            group = rows.get((i, j), [])
            if rank >= len(group) or len(donors) >= 18:
                continue
            w = group[rank][1]
            include(w)
            sub = contrast(target[i:j], w, lexicon)
            if sub:
                include(sub[0])
                links[i, j, w] = sub
    # Keep evidence for a longer shared spelling even when a different split wins.
    for (i, j), group in sorted(rows.items(), key=lambda item: -item[1][0][0]):
        if len(donors) >= 18:
            break
        if j-i >= 2 and group[0][1] not in donors:
            chosen.setdefault((i, j), None)
            include(group[0][1])
    # Show non-identical component spelling comparisons separately. They may
    # raise alternatives but cannot count as exact matches or independent votes.
    variants = {}
    for i, j in chosen:
        piece = target[i:j]
        if piece in lexicon or len(piece) < 2 or piece == target:
            continue
        forms = set(build_lookup_variants(piece, corpus.rules, max_operations=1))
        related = [w for w in lexicon if w in forms or spelling_key(w) == spelling_key(piece)]
        if related:
            other = min(related, key=lambda w: (abs(len(w) - len(piece)), w))
            if other in donors or len(donors) < 22:
                include(other)
                variants[i, j] = other
    ids = {w: f"E{i}" for i, w in enumerate(donors, 1)}
    components = {}
    for i, j in chosen:
        piece = target[i:j]
        matches = [ids[w] for _, w in rows.get((i, j), []) if w in ids]
        entry = dict(span=[i, j], witnesses=matches)
        if (i, j) in variants:
            entry["possible_variant"] = ids[variants[i, j]]
        if piece in ids:
            entry["standalone"] = ids[piece]
        residuals = [dict(whole=ids[w], subtract=ids[other], remainder=rest)
                     for (a, b, w), (other, rest) in links.items() if (a, b) == (i, j)]
        if residuals:
            entry["subtractions"] = residuals
        if len(matches) >= 2:
            freq = Counter(t for _, t in {(spelling_key(w), t) for w in donors
                           if ids[w] in matches for t in terms(lexicon[w]["gloss"])})
            repeated = sorted(t for t, count in freq.items() if count >= 2)
            if repeated:
                entry["recurring_terms"] = repeated
                entry["exceptions"] = [ids[w] for w in donors if ids[w] in matches
                                       and not terms(lexicon[w]["gloss"]).intersection(repeated)]
        components[f"{i}-{j}"] = entry
    parses = {f"P{i}": [f"{a}-{b}" for a, b in path] for i, path in enumerate(paths_to_try, 1)}
    contexts = corpus.contexts(target, paths, lexicon, surrounding)
    anonymous = {}
    def label(word):
        if not word:
            return None
        if word == target:
            return "[target]"
        if word in lexicon:
            return lexicon[word]["gloss"]
        return anonymous.setdefault(word, f"U{len(anonymous)+1}")
    windows = [[label(w) for w in hit["neighbors"]] for hit in contexts]
    # Supply only the three observations. The held-out prediction stays with the model.
    contrasts = [dict(cuts=c["cuts"], examples=[ids[w] for w in c["forms"]]) for c in changes]
    return list(donors.values()), dict(parses=parses, components=components, neighbors=windows,
                                      matched_changes=contrasts), contexts
