"""Source-word evidence for required splits. Keep source glosses distinct from root theories."""

from collections import defaultdict
import re


def spelling_key(form):
    """Use doubled letters to look for possible variants, never to prove identity."""
    return re.sub(r"([A-Z])\1+", r"\1", form)


def donor_glosses(service, forms, sources, gloss, trace):
    """Recover the words used to infer a root, before display limits truncate them."""
    readings = defaultdict(lambda: defaultdict(set))
    hidden = {spelling_key(w) for w in service._blind_targets}
    for source in sources:
        for form in forms:
            if form in service._blind_targets:
                continue
            for cluster in service._safe_fetch_clusters(service.word_service.repository, form, source):
                for raw in cluster.raw_definitions:
                    word = (raw.source_word or "").strip().upper()
                    if not word or spelling_key(word) in hidden or form not in word:
                        continue
                    meaning = (raw.definition or "").strip()
                    if gloss(meaning):
                        readings[word][meaning].add((source, form, cluster.cluster_id))
    trace.append(dict(phase="evidence", tool="source_words", words=len(readings)))
    return readings


def source_entry(form, readings, add):
    """One source word counts once even when many clusters quote its definition."""
    if not readings:
        return None
    alternatives = sorted(readings, key=lambda s: (len(s), s))
    # A longer note repeating a shorter gloss is not a separate sense.
    meaning = alternatives[0]
    conflict = any(not s.lower().startswith(meaning.lower() + ";") and
                   s.lower() != meaning.lower() for s in alternatives[1:])
    packet = dict(packet_type="source_gloss", label=form, summary=" / ".join(alternatives),
                  references={s: sorted(refs) for s, refs in readings.items()})
    add(packet)
    return dict(form=form, meaning=packet["summary"] if conflict else meaning,
                evidence=packet["id"], attested=False, recorded=not conflict,
                sources=sorted({src for refs in readings.values() for src, _, _ in refs}),
                citations=[], variant_of=None)


def contexts(index, form, meaning=""):
    """Find parallel sentences, including possible doubled-letter spellings."""
    pairs = getattr(index, "key_sentences", {})
    terms = {w.rstrip("s") for w in re.findall(r"[a-z]{4,}", meaning.lower())}
    matches = []
    for spelling in pairs:
        if spelling_key(spelling) != spelling_key(form):
            continue
        for pair in pairs[spelling]:
            english = pair["context"].lower()
            if pair["approximate"] and not any(t in english for t in terms):
                continue
            matches.append(dict(pair, spelling=spelling))
    return sorted(matches, key=lambda p: (p["approximate"], len(p["context"])))[:2]


def contextual_reading(index, word, related, add):
    """Test a held-out word using a parallel clause and other forms only.

    Never take a whole sentence as a word translation. A single vocative
    can stand alone. Otherwise require an English head found in a sibling.
    """
    candidates = defaultdict(list)
    clues = " ".join(entry["meaning"] for name, entry in related.items()
                     if name[:3] == word[:3] and entry.get("recorded"))
    for pair in contexts(index, word, clues):
        line = pair["original"].strip('"')
        english = pair["context"].strip('"')
        first = re.split(r"[,;.!?]", line)[0].split()
        phrase = re.split(r"[,;.!?]", english)[0]
        if first == [pair["spelling"]] and re.match(r"^O (?:you|ye) ", phrase, re.I):
            meaning = re.sub(r"^O (?:you|ye) ", "", phrase, flags=re.I)
            if 1 <= len(meaning.split()) <= 3:
                candidates[meaning.lower()].append((pair, None))
            continue
        for sibling, entry in related.items():
            if spelling_key(word) == spelling_key(sibling) or not entry.get("recorded"):
                continue
            # Require the same stem or a single changed letter, not just a suffix.
            common = 0
            for a, b in zip(word, sibling):
                if a != b:
                    break
                common += 1
            if common < 3 and not (len(sibling) == len(word) and
                                  sum(a != b for a, b in zip(word, sibling)) == 1):
                continue
            words = entry["meaning"].split(",")[0].split()
            if not words:
                continue
            head = words[-1].lower()
            if len(head) < 4 or not re.fullmatch("[a-z]+", head):
                continue
            hit = re.search(rf"\b{head.removesuffix('s')}s?\b", english, re.I)
            if not hit:
                continue
            meaning = hit[0]
            if first and first[0] == pair["spelling"]:
                prefix = re.sub(r"^(the|a|an) ", "", english[:hit.end()], flags=re.I)
                if len(prefix.split()) <= 2 and prefix.replace(" ", "").isalpha():
                    meaning = prefix
            candidates[meaning.lower()].append((pair, entry["evidence"]))
    if len(candidates) != 1:
        return None
    meaning, matches = next(iter(candidates.items()))
    pair, _ = matches[0]
    packet = dict(packet_type="parallel_reading", label=word, summary=meaning,
                  context=pair, support=sorted({ref for _, ref in matches if ref}))
    add(packet)
    return dict(form=word, meaning=meaning, evidence=packet["id"], attested=False,
                recorded=False, contextual=True, citations=[pair], variant_of=None)
