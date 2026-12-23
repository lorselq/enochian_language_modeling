"""Read-only comparison of contiguous groups in free and constrained word analyses."""

from collections import defaultdict
import re

from . import prefix_comparison
from .component_ranker import rank
from .word_witnesses import contexts, contextual_reading, donor_glosses, source_entry, spelling_key


def combinations(word, required, baseline=()):
    """Use baseline boundaries only in gaps between mandatory spans."""
    edges = {0, len(word)}
    if "".join(baseline) == word:
        offset = 0
        for part in baseline:
            offset += len(part)
            edges.add(offset)
    for span in required:
        edges.difference_update(range(span.start + 1, span.end))
        edges.update((span.start, span.end))
    edges = sorted(edges)
    pieces = [word[a:b] for a, b in zip(edges, edges[1:])]
    return [
        dict(form=word[a:b], start=a, end=b, parts=pieces[i:i + size])
        for size in range(1, len(edges))
        for i, (a, b) in enumerate(zip(edges, edges[size:]))
    ]


def lexical(text):
    """Reject descriptions of an operation even if a cleaner could shorten them."""
    return isinstance(text, str) and 0 < len(text.split()) <= 10 and not re.search(
        r"\b(semantic|morpheme|marker|specified property|state of|quality of|property of|"
        r"occurrence of|manifestation of|active state|denoting|entity|phenomenon|"
        r"regarding a|abstract|relational set|operation of|the occurrence)\b", text, re.I
    )


def proposed_gloss(text, word):
    """Keep source spellings, templates and explanations out of model definitions."""
    return (lexical(text) and bool(re.search("[a-z]", text, re.I))
            and not re.search(r"[\[\]{}<>\n]|\b(?:short gloss|unknown|unresolved|"
                              r"this (?:word|term|suggests)|could mean|refers to|"
                              r"represents|implies|derived from)\b", text, re.I)
            and text.strip(" .!?\"'").casefold() != word.casefold())


def free_sources(service, word, sources, dictionary, whole_word, index, gloss, trace):
    """Collect independent substrings and Key vocabulary before choosing any cuts."""
    from .composition import aliases, spans
    from .substitution_aliases import load_lookup_substitution_rules

    if len(word) > 32:
        return None  # Keep the bounded baseline for unusually long unbroken strings.
    pieces = {part for _, _, part in spans(word)}
    if dictionary:
        names = {name.upper() for name, row in service._dictionary_by_norm.items()
                 if row.get("canon_word") and gloss(row.get("definition"))}
        donors = {}
    else:
        fetch = getattr(service.word_service.repository, "fetch_source_glosses", None)
        if not fetch:
            return None
        names = pieces | {name for name, hits in index.locations.items()
                          if any(ref.startswith("K") for ref, _ in hits)}
        # A Key may double a letter where the recorded source spelling does not.
        names.update({spelling_key(name) for name in names})
        if not whole_word:
            hidden = aliases(word, load_lookup_substitution_rules())
            names = {name for name in names if spelling_key(name) not in hidden}
        donors = defaultdict(lambda: defaultdict(set))
        for name, value, source in fetch(names, variants=sources):
            if (name in names and gloss(value) and not value.lstrip().startswith("{")
                    and value.strip().upper() != name):
                donors[name][value].add((source, name, None))
        names = set(donors)
        trace.append(dict(phase="evidence", tool="source_words", words=len(names)))
    # With no comparisons, keep the existing cluster research and root report.
    related = pieces - {word}
    if (not names.intersection(related)
            and not any(len(word) >= 2 and name != word and
                        (word[:2] == name[:2] or word[-2:] == name[-2:]) for name in names)
            and (dictionary or word not in names)):
        return None
    return donors


def _free_paths(word, entries, ranked):
    from .composition import divisions, spans

    independent = {k for k, v in entries.items() if k != word and _usable(v)}
    rows = defaultdict(list)
    for i, j, part in spans(word):
        for trial in ranked:
            if trial["group"] == part:
                rows[i, j].append((0, trial["donor"]))
    paths = divisions(word, (), rows, independent)
    return [[word[i:j] for i, j in path] for path in paths]


def _terms(meaning):
    # Small inflection tolerance for comparison only. Never generate English from stems.
    return {w.removesuffix("s") for w in re.findall("[a-z]{3,}", meaning.lower())
            if w not in {"the", "and", "for", "are", "you", "her", "his", "our", "its", "was",
                         "but", "not", "that", "with", "this", "from", "into", "they", "their", "which"}}


def _variant(packet):
    match = re.search(r"(?:alternate|alternative|variant) spelling of\s+([A-Z]+)",
                      packet.get("commentary") or "", re.I)
    return match[1].upper() if match else None


def collect(service, groups, sources, dictionary, expand, trace, index, by_word, add, gloss, attested,
            prefix=None, automatic=None):
    """Collect the primary evidence before the first model request."""
    word = groups[-1]["form"]
    forms = list(dict.fromkeys(g["form"] for g in groups))
    for source in sources if automatic is None else ():
        loaded = {p["morph"] for p in trace if p.get("tool") == "fetch_word_evidence"
                  and p.get("analysis_source") == source}
        missing = [m for m in forms if m not in loaded and m not in service._blind_targets]
        for packet in service._repository_packets_for_morphs(
            source, missing, allow_dictionary=dictionary, trace=trace
        ):
            add(packet)

    for form in forms:
        if form != word and form not in service._blind_targets:
            info = index.context(form)
            if info["count"]:
                add(dict(packet_type="context", label=form, **info,
                         summary=f"{info['count']} occurrences in prose and Keys"))

    entries = {}
    donors = automatic if automatic is not None else (
        donor_glosses(service, forms, sources, gloss, trace) if not dictionary else {})

    def lookup(form):
        if form in entries:
            return
        if not dictionary:
            if form in donors:
                entries[form] = source_entry(form, donors[form], add)
            return
        packet = service._dictionary_packet(sources[0], form)
        if packet is None:
            return
        values = [d for d in packet["definitions"] if gloss(d)]
        if not values:
            return
        add(packet)
        entries[form] = dict(form=form, meaning=values[0], evidence=packet["id"],
                             attested=attested(packet, values[0]), citations=packet["citations"],
                             variant_of=_variant(packet))

    for form in forms:
        lookup(form)
    related = []
    ranked = []
    changes = []
    family = None
    if expand:
        if dictionary:
            lexicon = {k.upper(): v["definition"] for k, v in service._dictionary_by_norm.items()
                       if v.get("canon_word") and gloss(v.get("definition"))}
        else:
            lexicon = {name: next(iter(values)) for name, values in donors.items() if len(values) == 1}
        ranked = rank(word, groups, lexicon)
        for trial in ranked:
            lookup(trial["donor"])
            trial["evidence"] = entries[trial["donor"]]["evidence"]
        if automatic is not None:
            from .composition import matched_changes

            for change in matched_changes(word, lexicon, range(1, len(word))):
                for form in change["forms"]:
                    lookup(form)
                if all(_usable(entries[form]) for form in change["forms"]):
                    changes.append(change)
        if automatic is None and not dictionary and word in service._blind_targets:
            # The parallel text is an independent clue, never an exact database anchor.
            peers = {name: dict(meaning=next(iter(values)), recorded=True)
                     for name, values in donors.items() if len(values) == 1}
            for peer in peers:
                if peer[:3] == word[:3] or (len(peer) == len(word)
                        and sum(a != b for a, b in zip(peer, word)) == 1):
                    lookup(peer)
            provisional = contextual_reading(index, word, entries, add)
            if provisional:
                entries[word] = provisional
        vocab = sorted(k.upper() for k in service._dictionary_by_norm) if dictionary else sorted(
            set(donors) | set(entries)
        )
        parts = groups[-1]["parts"]
        # A prefix that already has an attested extension is a possible stem.
        # Prefer the longest one, so comparison survives removal of the last part.
        prefixes = [g["form"] for g in groups if not g["start"] and len(g["form"]) >= 3]
        stem = prefix or next((p for p in reversed(prefixes)
                     if any(v != p and v.startswith(p) for v in vocab)), word)
        extensions = [v for v in vocab if v != stem and v.startswith(stem)]
        if word != stem and word not in extensions:
            extensions.append(word)
        for v in extensions:
            lookup(v)
        seen_spellings = set()
        for v in sorted(extensions, key=lambda v: (v != word, len(v), v)):
            if v not in entries:
                continue
            spelling = (spelling_key(entries[v]["variant_of"] or v), entries[v]["meaning"])
            if spelling in seen_spellings:
                continue
            seen_spellings.add(spelling)
            ending = v[len(stem):]
            related.append(dict(operation="extension", stem=stem, ending=ending, form=v))
            if prefix:
                continue
            # Test a single change, holding the rest (including the ending) fixed.
            for g in groups:
                if len(g["parts"]) != 1 or g["end"] > len(stem) or len(stem)-len(g["form"]) < 2:
                    continue
                a, b = g["start"], g["end"]
                for other in vocab:
                    if (other != v and len(other) == len(v) and other[:a] == v[:a]
                            and other[b:] == v[b:]):
                        lookup(other)
                        if other in entries:
                            related.append(dict(operation="substitution", base=v, form=other,
                                                old=v[a:b], new=other[a:b], start=a, ending=ending,
                                                unchanged_before=v[:a], unchanged_after=v[b:],
                                                shared_stem_letters=v[:a]+v[b:len(stem)]))
        endings = {r["ending"] for r in related if r["operation"] == "extension"
                   and len(r["ending"]) >= 2 and _usable(entries[r["form"]])}
        if not endings and len(parts[-1]) >= 2 and len(parts) > 1:
            endings.add(parts[-1])
        if prefix:
            endings.clear()
        if automatic is None and not dictionary:
            # An inferred ending may be absent from the input (e.g. a bare stem).
            extra = sorted(endings.difference(forms))
            if extra:
                donors.update(donor_glosses(service, extra, sources, gloss, trace))
                vocab = sorted(set(vocab) | set(donors))
        already_seen = {spelling_key(r["form"]) for r in related}
        for ending in sorted(endings):
            lookup(ending)
            for v in vocab:
                if v.endswith(ending) and v != ending and spelling_key(v) not in already_seen:
                    lookup(v)
                    if v in entries:
                        already_seen.add(spelling_key(v))
                        related.append(dict(operation="shared ending", form=v, ending=ending))
        # A second stem that occurs both with this ending and with another
        # ending can distinguish the stem's sense from the suffix's role.
        for r in list(related):
            if r["operation"] != "shared ending":
                continue
            peer = r["form"]
            base = peer[:-len(r["ending"])]
            if len(base) < 3:
                continue
            for other in vocab:
                if (not other.startswith(base) or len(other) <= len(base)
                        or spelling_key(other) == spelling_key(peer)):
                    continue
                if not (_terms(entries[peer]["meaning"]) & _terms(lexicon.get(other, ""))):
                    continue
                lookup(other)
                if other in entries and _usable(entries[other]):
                    related.append(dict(operation="parallel endings", base=peer,
                                        stem=base, form=other, ending=other[len(base):]))
        if prefix:
            if not dictionary and prefix[:-1] not in forms:
                neighbors = donor_glosses(service, [prefix[:-1]], sources, gloss, trace)
                donors.update(neighbors)
                lexicon.update({name: next(iter(values)) for name, values in neighbors.items()
                                if len(values) == 1})
            family = prefix_comparison.compare(prefix, entries, related, lexicon, lookup)
            if family:
                inferred = {r["tail"] for r in family["rows"] if r["remainder"]}
                ranked = [trial for trial in ranked if trial["donor"] not in inferred]
        for item in list(entries.values()):
            if item["variant_of"]:
                lookup(item["variant_of"])

    for name, entry in entries.items():
        if not entry["citations"] and len(name) >= 3:
            entry["citations"] = contexts(index, name, entry["meaning"])
    for group in groups:
        form = group["form"]
        packets = by_word[form]
        group["evidence"] = [p["id"] for p in packets if p["packet_type"] in {
            "dictionary_entry", "source_gloss", "parallel_reading", "accepted_cluster", "rejected", "residual_semantics",
            "morph_hypotheses", "context", "attested_definitions"}]
        group["senses"] = [
            dict(source=p["analysis_source"], terms=p.get("semantic_core") or [],
                 donors=sorted({r["source_word"] for r in p.get("raw_definitions", [])
                                if r.get("source_word")}), evidence=p["id"])
            for p in packets if p["packet_type"] == "accepted_cluster"
        ]
        group["examples"] = [e for p in packets if p["packet_type"] == "context"
                             for e in p["examples"][:1]]
    table = dict(entries=entries, relations=related, ranked=ranked)
    if automatic is not None:
        table["divisions"] = _free_paths(word, entries, ranked)
        table["matched_changes"] = changes
        for cut in sorted({i for change in changes for i in change["cuts"]}):
            path = [word[:cut], word[cut:]]
            if path not in table["divisions"]:
                table["divisions"].append(path)
    if family:
        table["prefix_family"] = family
    return dict(segment_combinations=groups, comparative_evidence=table)


def _usable(entry):
    return entry["attested"] or entry.get("recorded") or entry.get("contextual")


def infer(data):
    """Test stem readings against distinct endings and matched substitutions."""
    if data["comparative_evidence"].get("prefix_family"):
        return []
    entries = data["comparative_evidence"]["entries"]
    relations = data["comparative_evidence"]["relations"]
    hypotheses = []
    for change in data["comparative_evidence"].get("matched_changes", []):
        word = data["segment_combinations"][-1]["form"]
        paths = [[word[:cut], word[cut:]] for cut in change["cuts"]]
        forms = [entries[name] for name in change["forms"]]
        base, left, right = [f"{v['form']} “{v['meaning']}”" for v in forms]
        reason = (f"Starting from {base}, changing the beginning gives {left}. "
                  f"Changing the end gives {right}. Applying both changes to the same "
                  f"English words predicts “{change['trial']}” for {word}.")
        if len(paths) > 1:
            reason += " The same witnesses fit multiple divisions — " + " or ".join(" + ".join(p) for p in paths) + "."
        hypotheses.append(dict(form=word, meaning=change["trial"], reason=reason,
                               parts=paths[0] if len(paths) == 1 else [word], support=[v["evidence"] for v in forms],
                               against=[], independent_endings=0, status="conjectured"))
    contrasts = []
    # Alternate spellings and repeated DB donors never supply extra votes.
    extensions = {}
    for r in relations:
        item = entries[r["form"]]
        if not _usable(item):
            continue
        if r["operation"] == "extension" and not item.get("contextual"):
            extensions.setdefault(item["variant_of"] or item["form"], r)
        if r["operation"] == "substitution" and _usable(entries[r["base"]]):
            base = entries[r["base"]]
            common = _terms(item["meaning"]) & _terms(base["meaning"])
            if common and item["meaning"] != base["meaning"]:
                contrasts.append(r)
    tested = set()
    for r in extensions.values():
        entry = entries[r["form"]]
        meaning = entry["meaning"].split(",")[0].strip()
        if not lexical(meaning) or not _terms(meaning):
            continue
        same, against = [], []
        for other in extensions.values():
            test = entries[other["form"]]
            (same if _terms(meaning) & _terms(test["meaning"]) else against).append(test)
        pairs = [c for c in contrasts if c["base"] == r["form"]]
        controls = [entries[c["form"]] for c in relations if c["operation"] == "shared ending"
                    and c["ending"] == r["ending"] and _usable(entries[c["form"]])
                    and not _terms(meaning) & _terms(entries[c["form"]]["meaning"])]
        if len(same) < 2 and not (pairs and controls):
            continue
        # A modifier found with just one ending does not transfer to the stem.
        # Keep the common English ending verbatim, never a bag of shared terms.
        if len(same) > 1:
            readings = [x["meaning"].split(",")[0].strip().split() for x in same]
            shared = []
            for column in zip(*(reversed(row) for row in readings)):
                if len({token.casefold().removesuffix("s") for token in column}) != 1:
                    break
                shared.insert(0, column[0])
            if not _terms(" ".join(shared)):
                continue
            meaning = " ".join(shared)
        key = meaning.lower().removesuffix("s")
        if key in tested:
            continue
        tested.add(key)
        verb = "may mean" if entry.get("contextual") else "means"
        reason = (f"{r['form']} {verb} “{entry['meaning']}”. "
                  f"Removing {r['ending']} leaves {r['stem']}.")
        if len(same) > 1:
            reason += f" The sense “{meaning}” recurs with different endings in " + ", ".join(
                x["form"] for x in same) + "."
        nested = {}
        support = list(same)
        for c in pairs:
            peer = entries[c["form"]]
            support.append(peer)
            a = c["start"]
            shared = r["stem"][:a] + r["stem"][a + len(c["old"]):]
            overlap = " ".join(w for w in meaning.split() if w.lower() in peer["meaning"].lower().split())
            reason += (f" Changing {c['old']} to {c['new']} gives {peer['form']} "
                       f"“{peer['meaning']}” while {c['ending']} stays fixed.")
            if overlap and not a:
                nested[shared] = overlap
                nested[shared + c["ending"]] = overlap
                reason += (f" Both retain {shared} + {c['ending']} and “{overlap}”. "
                           f"That makes {shared} a candidate for “{overlap}” if {c['ending']} "
                           "has a separate function.")
                for form, initial in [(entry, c["old"]), (peer, c["new"])]:
                    extra = form["meaning"].replace(overlap, "").strip()
                    if extra and form["meaning"].endswith(overlap):
                        reason += (f" Only the {initial} form adds “{extra}”. A second pair "
                                   f"would help test whether {initial} contributes that distinction.")
        parallels = [c for c in relations if c["operation"] == "parallel endings"
                     and c["base"].endswith(r["ending"]) and
                     entries[c["base"]]["meaning"] == entries[c["form"]]["meaning"] and
                     _terms(meaning) & _terms(entries[c["form"]]["meaning"])]
        if parallels:
            p = parallels[0]
            support.extend([entries[p["base"]], entries[p["form"]]])
            reason += (f"\n\n{p['base']} and {p['form']} both mean “{entries[p['form']]['meaning']}”. "
                       f"That sense survives replacing {r['ending']} with {p['ending']} on "
                       f"{p['stem']}, so try reading {r['stem']} as “{meaning}” before "
                       f"assigning a separate word to {r['ending']}.")
        if controls:
            control = controls[0]
            reason += (f" {control['form']} “{control['meaning']}” also ends in {r['ending']}, "
                       f"so that ending alone cannot reliably predict “{meaning}”.")
        if against:
            reason += "\n\nA possible counterexample is " + ", ".join(
                f"{x['form']} “{x['meaning']}”" for x in against) + ". The shared spelling may be accidental."
        hypotheses.append(dict(form=r["stem"], meaning=meaning, reason=reason, nested=nested,
                               support=[x["evidence"] for x in support + controls[:1]],
                               against=[x["evidence"] for x in against],
                               independent_endings=len(same), status="conjectured"))
    return sorted(hypotheses, key=lambda h: (-h["independent_endings"], len(h["against"])))


def render(dossier):
    data = dossier["comparative_evidence"]
    entries = data["entries"]
    groups = dossier["segment_combinations"]
    word = groups[-1]["form"]
    alignment = dossier["alignments"][0]
    confidence = dossier["uncertainty"]["confidence_label"]
    request = dossier["request"]
    mode = "dictionary" if request["dictionary_enabled"] else "no dictionary"
    if not request["whole_word_enabled"]:
        mode += ", whole-word anchors suppressed"
    calls = dossier["usage"]["calls"]
    lines = [f"# {word} · comparative analysis", "", f"## Definition ({dossier['definition_basis']})", "",
             f"**{dossier['proposed_definition']}** ({alignment['status']}, {confidence} confidence)", "",
             f"{request['analysis_source']} · {mode} · {calls} model call{'s' if calls != 1 else ''}",
             "", "This analysis uses available source readings. It is not a blind prediction.",
             "", "## Reconstruction", "", dossier["reconstruction"], "",
             "## Known meanings and usage", ""]
    controls = defaultdict(list)
    for r in data["relations"]:
        if r["operation"] == "shared ending":
            x = entries[r["form"]]
            controls[r["ending"]].append(f"{x['form']} “{x['meaning']}”")
    shown = set()
    relevant = {word, *(r["form"] for r in data["relations"] if r["operation"] in ("substitution", "extension"))}
    if data.get("prefix_family"):
        relevant.update(row["word"] for row in data["prefix_family"]["controls"])
    for x in sorted(entries.values(), key=lambda e: e["form"] != word):
        form = x["form"]
        key = (spelling_key(form), x["meaning"])
        if form not in relevant or key in shown or not _usable(x):
            continue
        shown.add(key)
        origin = ("parallel text, conjectured" if x.get("contextual") else
                  "source gloss" if x.get("recorded") else "dictionary")
        lines.append(f"- **{form}** — {x['meaning']} ({origin})")
        for cite in x["citations"][:1]:
            source = cite.get("original")
            if source:
                lines.append(f"  - {cite['location']} · {source}")
            lines.append(f"  - {cite['context']}" if source else
                         f"  - Key {cite.get('location')} · {cite.get('context')}")
    if not shown:
        lines.append("No direct reading found in the selected sources.")
    heading = "Requested decomposition"
    if data.get("divisions"):
        heading = "Proposed decomposition"
        trials = []
        for path in data["divisions"]:
            if len(path) < 2:
                continue
            matches = [f"{p} “{entries[p]['meaning']}”" for p in path if p in entries and _usable(entries[p])]
            if matches:
                trials.append(f"- **{' + '.join(path)}** — " + ", ".join(matches))
        if trials:
            lines.extend(["", "## Competing divisions", "",
                          "Each gloss belongs to a separate word. Its role here is provisional.", "", *trials])
    if data.get("open_tail"):
        heading = f"Analysis with {alignment['morphs'][0]} fixed"
    if data.get("open_stem"):
        heading = f"Stem analysis with {alignment['morphs'][-1]} fixed"
    column = "Span (start–end, exclusive)" if data.get("divisions") else "Pieces"
    lines.extend(["", f"## {heading}", "", " + ".join(alignment["morphs"]),
                  "", "## Combinatorial analysis", "",
                  "Standalone senses and database suggestions need testing in this word.",
                  "", f"| {column} | Form | Reading | Derived possibilities and donors |",
                  "|---|---|---|---|"])
    for g in groups:
        if (data.get("divisions") and g["form"] not in alignment["morphs"]
                and g["form"] not in entries and not g.get("interpretation") and not g["senses"]):
            continue
        if data.get("open_tail") and g["start"] == 0 and len(g["parts"]) > 1:
            continue
        if data.get("open_stem") and g["end"] > len(data["open_stem"]) and len(g["parts"]) > 1:
            continue
        x = entries.get(g["form"])
        sense = x["meaning"] if x else "—"
        if data.get("open_stem") == g["form"] and dossier.get("theories"):
            trial = next((h.get("stem_gloss") for h in dossier["compositional_hypotheses"]
                          if h.get("stem_gloss") and h["status"] != "rejected"), None)
            if lexical(trial) and not x:
                sense = f"{trial} (model trial)"
        if not x and sense == "—" and g.get("interpretation"):
            sense = f"{g['interpretation']} (inferred)"
        if g.get("interpretation") and data.get("prefix_family") and g["start"] == len(data["prefix_family"]["prefix"]):
            sense = f"{g['interpretation']} (inferred from the compound)"
        if x and x.get("contextual"):
            sense += " (inferred)"
        if x and not _usable(x) and not g.get("interpretation"):
            sense += " (unattested)"
        derived = []
        for s in g["senses"]:
            clue = ", ".join(s["terms"][:3])
            if clue:
                derived.append(f"{s['source']} · {clue} ({', '.join(s['donors']) or 'no donors listed'})")
        if (data.get("open_stem") or data.get("open_tail")) and sense == "—" and g["form"] not in alignment["morphs"]:
            continue
        span = f"{g['start']}–{g['end']}" if data.get("divisions") else " + ".join(g["parts"])
        lines.append(f"| {span} | {g['form']} | {sense} | "
                     f"{'<br>'.join(derived) or '—'} |")
    if data["relations"]:
        lines.extend(["", "## Comparative analysis", ""])
    for r in data["relations"]:
        if r["operation"] == "shared ending":
            continue
        if r["operation"] == "parallel endings":
            lines.append(f"- {r['base']} “{entries[r['base']]['meaning']}” compared with "
                         f"{r['stem']} + {r['ending']} “{entries[r['form']]['meaning']}”")
            continue
        label = (f"{r['stem']} + {r['ending']}" if r["operation"] == "extension"
                 else f"{r['base']} ({r['old']} → {r['new']})")
        lines.append(f"- {label} → {r['form']} “{entries[r['form']]['meaning']}”")
    for ending, examples in controls.items():
        lines.append(f"- Other words ending in **{ending}** include " + ", ".join(examples[:6]) + ".")
    if data["ranked"]:
        lines.extend(["", "## Comparisons suggested by the dictionary-trained ranking", "",
                      "The ranker selects words to test. Shared letters alone do not establish a sense.", ""])
        for trial in data["ranked"]:
            lines.append(f"- **{trial['group']}** in {trial['donor']} — {trial['gloss']}")
    lines.extend(["", "## Alternative explanations", ""])
    draft = data.get("first_proposal")
    if draft and (draft["meaning"] != dossier["proposed_definition"] or draft["parts"] != alignment["morphs"]):
        mode = "before showing the whole-word gloss" if data.get("withheld_first") else "before review"
        lines.append(f"- Initial proposal {mode} — {' + '.join(draft['parts'])} → "
                     f"“{draft['meaning']}”. {draft['reason']}")
    for h in dossier["compositional_hypotheses"]:
        if h["reason"] not in dossier["reconstruction"]:
            lines.append(f"- {h['form']} “{h['meaning']}” ({h['status']}) — {h['reason']}")
    lines.extend(f"- {a}" for a in dossier["alternatives"])
    lines.extend(["", "## Remaining uncertainties", ""])
    lines.extend(f"- {q}" for q in dossier["unresolved_questions"])
    lines.extend(f"- {w}" for w in dossier["warnings"])
    return "\n".join(lines) + "\n"


def resolve(data, alignment, theories, speculative, grounded_only):
    """Keep lexical attestation separate from confidence in the decomposition."""
    groups = data["segment_combinations"]
    word = groups[-1]["form"]
    pieces = groups[-1]["parts"]
    entries = data["comparative_evidence"]["entries"]
    hypotheses = infer(data) if speculative and not grounded_only else []
    if not grounded_only and speculative:
        for theory in theories:
            hypotheses.append(dict(theory, form=word))
    direct = entries.get(word)
    if direct and not _usable(direct):
        direct = None
    if direct:
        recorded = direct.get("recorded")
        status = "attested" if direct["attested"] else "supported" if recorded else "conjectured"
        alignment.update(meaning=direct["meaning"], status=status,
                         grounded=None if direct.get("contextual") else direct["meaning"],
                         evidence=[direct["evidence"]])
    else:
        alignment.update(meaning=None, grounded=None, evidence=[], status="unknown")
    stem = data["comparative_evidence"].get("open_stem")
    alignment["morphs"] = [stem, pieces[-1]] if stem else pieces
    tail = data["comparative_evidence"].get("open_tail")
    family = data["comparative_evidence"].get("prefix_family")
    if tail:
        alignment["morphs"] = [pieces[0], tail]
    divisions = data["comparative_evidence"].get("divisions")
    if divisions:
        alignment["morphs"] = [word]
    alternatives = []
    questions = []
    for g in groups:
        g["interpretation"] = None
        for h in hypotheses:
            if g["form"] in h.get("nested", {}):
                g["interpretation"] = h["nested"][g["form"]]
                break
            if h["form"] == g["form"] and h["status"] != "rejected":
                g["interpretation"] = h["meaning"]
                break
    candidates = [h for h in hypotheses if h["form"] == word and h["status"] != "rejected"]
    # Prefer independent comparisons over a model's restatement of a donor.
    if not direct and candidates:
        lead = candidates[0]
        if not any(h["meaning"] != lead["meaning"] and
                   bool(h.get("contributions")) == bool(lead.get("contributions")) and
                   h.get("independent_endings", 0) == lead.get("independent_endings", 0)
                   and len(h["against"]) == len(lead["against"]) for h in candidates[1:]):
            alignment.update(meaning=lead["meaning"], evidence=lead["support"], status="conjectured")
    reconstruction = []
    if family and not grounded_only:
        reconstruction.append("**Program comparison of source glosses**\n\n" + prefix_comparison.explain(family, word))
        for row in family["rows"]:
            if row["word"] == word and row["remainder"]:
                for g in groups:
                    if g["start"] == len(family["prefix"]) and g["end"] == len(word):
                        g["interpretation"] = row["remainder"]
    chosen = alignment["meaning"]
    groups[-1]["interpretation"] = chosen
    for h in hypotheses:
        if h["status"] == "rejected":
            continue
        if h["form"] == word and h["meaning"].casefold() != (chosen or "").casefold():
            if chosen:
                h["status"] = "rejected"
                h["reason"] += (f" This fails to recover “{chosen}” from "
                                + ("the recorded translation." if direct else "the comparison of related forms."))
            continue
        if h.get("contributions"):
            if stem or tail or divisions:
                alignment["morphs"] = h["parts"]
            if stem and lexical(h.get("stem_gloss")):
                reconstruction.append(f"**Trial reading of {stem}** — {h['stem_gloss']}")
            reconstruction.append("**Comparison selected by the model** — " + h["reason"])
            if chosen and stem and len(h["parts"]) == 2 and lexical(h.get("stem_gloss")):
                reading = h["stem_gloss"]
                if reading.casefold().replace("(s)", "s").removesuffix("s") == chosen.casefold().removesuffix("s"):
                    reconstruction.append("The English gloss can stay the same with or without the "
                                          "ending. A grammatical difference could still go untranslated.")
                else:
                    reconstruction.append(f"On this reading, adding **{pieces[-1]}** would change "
                                          f"“{reading}” to “{chosen}”. This is a prediction to test "
                                          f"against a separately translated occurrence of {stem}.")
            reconstruction.append("**Model’s proposed roles** (conjectural)")
            if stem:
                questions.append(f"Does {pieces[-1]} recur in the same grammatical context on "
                                 "different stems? Compare the speakers, addressees and verbs "
                                 "in the parallel passages.")
            roles = []
            for m, v in zip(h["parts"], h["contributions"]):
                role = v.removeprefix(m + ":").strip().rstrip(".")
                note = ""
                if divisions and m != word:
                    item = entries.get(m)
                    if item and _usable(item):
                        note = f" (standalone “{item['meaning']}”)"
                    else:
                        note = " (no independent standalone gloss)"
                roles.append(f"- **{m}** — {role}{note}")
            reconstruction.append("\n".join(roles))
        else:
            if divisions and h.get("parts") and h["form"] == word:
                alignment["morphs"] = h["parts"]
            reconstruction.append(h["reason"])
    if direct and direct.get("contextual"):
        quote = direct["citations"][0]
        reconstruction.insert(0, f"The parallel sentence in {quote['location']} suggests "
                                 f"“{chosen}”. The whole-word gloss was withheld. "
                                 "Sentence alignment alone cannot establish a word translation.")
    if direct and not reconstruction:
        basis = "suggested by the parallel text" if direct.get("contextual") else "recorded for the whole word"
        reconstruction.append(f"“{direct['meaning']}” is {basis}. "
                              "Its internal derivation remains unresolved.")
    if chosen and speculative and not grounded_only:
        # Expose circularity where several nested readings come from the same translations.
        donors = defaultdict(list)
        for group in groups[:-1]:
            for sense in group["senses"]:
                if sense["donors"] and any(_terms(chosen) & _terms(t) for t in sense["terms"]):
                    donors[tuple(sense["donors"])].append(group["form"])
        for witnesses, matches in donors.items():
            matches = list(dict.fromkeys(matches))
            if len(matches) > 1:
                reconstruction.append(f"The readings of {', '.join(matches)} all draw on "
                                      f"{', '.join(witnesses)}. Those examples cannot tell us "
                                      "which smaller group carries the meaning.")
                break
    if not direct and not alignment["meaning"]:
        reconstruction.append("The comparisons do not isolate a single translation.")
    if family and not grounded_only:
        questions.append(f"Which additional word starting with {family['prefix']} would "
                         "distinguish the proposed senses? Seek an independent use of the remainder.")
        alternatives.append("The resemblance could come from a longer shared unit or coincidental "
                            "spelling. The remainders inferred above cannot independently confirm the split.")
    elif not grounded_only and speculative:
        for r in data["comparative_evidence"]["relations"]:
            if r["operation"] != "extension" or r["form"] != word:
                continue
            ending = r["ending"]
            hint = entries.get(ending)
            if hint:
                source = "recorded" if _usable(hint) else "noncanonical"
                alternatives.append(f"Reading {ending} as “{hint['meaning']}” uses a {source} "
                                    "standalone sense. No paired translation establishes that function here.")
            questions.append(f"What changes between {r['stem']} and {word}? "
                             f"A separate occurrence of {r['stem']} would test the contribution of {ending}.")
        if hypotheses:
            alternatives.append("The larger group may have a single meaning. Compare another word "
                                "that changes only one of its pieces before assigning each a gloss.")
    if not alternatives and not any(h["status"] == "rejected" for h in hypotheses):
        alternatives.append("No competing reconstruction has sufficient independent evidence.")
    if not questions:
        questions.append("Which pieces can be isolated by changing just one of "
                         + ", ".join(alignment["morphs"]) + " in another translated word?")
    if direct:
        basis = ("parallel text" if direct.get("contextual") else
                 "dictionary" if direct["attested"] else "recorded source gloss")
    elif chosen:
        basis = "model proposal" if lead.get("contributions") else "program inference"
    else:
        basis = "unresolved"
    data.update(compositional_hypotheses=hypotheses, alternatives=alternatives, definition_basis=basis,
                proposed_definition=alignment["meaning"] or "unresolved",
                reconstruction="\n\n".join(reconstruction), unresolved_questions=questions)


def ending_tests(table):
    if table.get("prefix_family"):
        return prefix_comparison.pairs(table["prefix_family"])
    rows = [r for r in table["relations"] if r["operation"] == "parallel endings"]
    return {f"P{i}": [r["base"], table["entries"][r["base"]]["meaning"],
                      r["form"], table["entries"][r["form"]]["meaning"]]
            for i, r in enumerate(rows, 1)}


def bind_example(theory, table):
    """Quotations come from selected records, never from generated prose."""
    if table.get("divisions"):
        return theory
    pairs = ending_tests(table)
    selected = theory.get("comparison_id")
    if not pairs:
        return {**theory, "reason": theory.get("reason") or
                "No independent pair isolates the proposed ending."}
    if not isinstance(selected, str) or selected not in pairs:
        return {**theory, "reason": "No valid comparison pair was selected."}
    a, x, b, y = pairs[selected]
    comparison = f"{a} “{x}” and {b} “{y}”"
    if table.get("prefix_family"):
        comparison += f" both start with {table['prefix_family']['prefix']}."
    elif x.casefold() == y.casefold():
        comparison += " have the same recorded gloss despite the different endings."
    else:
        comparison += " share a sense, but their English renderings differ."
    return {**theory, "reason": comparison,
            "comparison_evidence": [table["entries"][k]["evidence"] for k in (a, b)]}


def withheld_components(table):
    """Do not feed the proposed stem, prefix or residual gloss back as a finding."""
    family = table.get("prefix_family", {})
    hidden = {row["tail"] for row in family.get("rows", [])}
    hidden.update([family.get("prefix"), table.get("open_stem"), table.get("open_tail")])
    if table.get("open_tail"):
        hidden.update(r["stem"] for r in table["relations"] if r["operation"] == "extension")
    return hidden - {None}


def model_task(data, allowed):
    table = data["comparative_evidence"]
    groups = data["segment_combinations"]
    stem = table.get("open_stem")
    pieces = groups[-1]["parts"]
    tail = table.get("open_tail")
    hidden = withheld_components(table)
    if table.get("divisions"):
        return dict(
            divisions=table["divisions"],
            matched_changes=[dict(cuts=c["cuts"], forms=c["forms"]) for c in table["matched_changes"]],
            comparisons=table["relations"],
            primary_support=allowed,
            instruction=(
                "Choose the best division or propose your own exact, ordered spelling. "
                "First test a long standalone word with one remaining piece, then competing cuts. "
                "Compare changes in related words. Prefer the intact word over unsupported cuts. "
                "If the whole meaning is recorded, preserve it and independently test its derivation. "
                "Otherwise give one specific English substitute for the entire word. "
                "State how the parts combine and why the strongest rival is weaker in reason. "
                "Use 'no separate gloss' for an unisolated role. Cite primary_support IDs."),
            theory_template=dict(index=0, parts=["<chosen piece(s)>"],
                                 contributions=["<one role per chosen piece>"],
                                 meaning="short gloss", support=["E..."], against=[],
                                 reason="<one sentence comparing the readings>", status="conjectured"),
        )
    if tail:
        prefix = pieces[0]
        rule = (f"Keep {prefix} first. Use {tail} intact or divide it at supported boundaries. "
                "Compare all the examples. Test whether the same contribution holds across them. "
                "Identify any counterexample. A single example cannot establish a separate gloss.")
        template = dict(parts=[prefix, "<remaining piece(s)>"],
                        contributions=["<prefix role>", "<one role per remaining piece>"])
    elif stem:
        suffix = pieces[-1]
        rule = (f"Keep {suffix} as the final piece. Independently choose whether to leave "
                f"{stem} intact or cut it at any internal positions. Preserve every letter in "
                "order. Prefer fewer cuts unless another translated word supports a cut. "
                "Do not assume the ending has a separate English gloss. Compare the same "
                "ending on different stems and the same stem with other endings.")
        template = dict(parts=["<your stem piece(s)>", suffix],
                        stem_gloss=f"<concrete trial translation of {stem}>",
                        contributions=["<one role per chosen piece>", "<ending role>"])
    else:
        rule = "Keep the supplied pieces in order. Combine adjacent pieces to test larger units."
        template = dict(parts=pieces, contributions=["<English role>" for part in pieces])
    return dict(
        parts=[pieces[0], tail] if tail else [stem, pieces[-1]] if stem else pieces,
        combinations=[g["form"] for g in groups if not stem or g["end"] <= len(stem)],
        comparisons=table["relations"],
        ending_tests=ending_tests(table),
        ranked_comparisons=[{k: r[k] for k in ("group", "donor", "gloss")}
                            for r in table["ranked"] if r["donor"] not in hidden],
        instruction=rule + " Cite at least one "
                    "primary_support ID. Use evidence IDs only in support and against.",
        primary_support=allowed,
        theory_template=dict(index=0, **template, meaning="short gloss", support=["E..."],
                             against=[], comparison_id="pair ID or null",
                             status="conjectured"),
    )


def theory_problem(theory, pieces, allowed, evidence, stem=None, tail=None, free=False):
    if not proposed_gloss(theory.get("meaning"), "".join(pieces)):
        return "expected a concrete English gloss"
    if free:
        proposal = theory.get("parts")
        if (not isinstance(proposal, list) or not all(isinstance(p, str) and p for p in proposal)
                or "".join(proposal) != "".join(pieces)):
            return "chosen pieces must reproduce the complete spelling in order"
        pieces = proposal
    if tail:
        proposal = theory.get("parts")
        if (not isinstance(proposal, list) or len(proposal) < 2 or
                not all(isinstance(p, str) and p for p in proposal) or
                proposal[0] != pieces[0] or "".join(proposal[1:]) != tail):
            return "changed the required prefix or remainder"
        pieces = proposal
    if stem:
        proposal = theory.get("parts")
        if (not isinstance(proposal, list) or len(proposal) < 2 or
                not all(isinstance(p, str) and p for p in proposal) or
                proposal[-1] != pieces[-1] or "".join(proposal[:-1]) != stem):
            return "changed the stem spelling or required ending"
        pieces = proposal
    if theory.get("parts") != pieces:
        return "changed or omitted required pieces"
    roles = theory.get("contributions")
    if not isinstance(roles, list) or len(roles) != len(pieces) or not all(
        isinstance(c, str) and c.strip() for c in roles
    ):
        return "expected one contribution per piece"
    for left, right, common in re.findall(
        r"\b([A-Z]{2,}) (?:and|&) ([A-Z]{2,}) (?:both )?share (?:the (?:stem|root) )?([A-Z]{2,})\b",
        theory["reason"],
    ):
        if common not in left or common not in right:
            return "the proposed shared letters are not in both forms"
    for piece, role in zip(pieces, roles):
        cited = re.findall(r"\bE[0-9]+\b", role)
        if cited and not any(
            evidence.get(k, {}).get("label") == piece or
            (piece in evidence.get(k, {}).get("label", "") and
             evidence[k]["label"] in role.upper().split())
            for k in cited
        ):
            return f"the cited evidence for {piece} describes a different group"
    if not any(k in allowed for k in theory["support"]):
        return "no evidence for the target or a containing form"
    return None


def expand_citations(theory, reverse, evidence):
    cited = {}

    def expand(match):
        code = match[0]
        if code not in evidence:
            return "unverified citation"
        cited[code] = reverse[code]
        item = evidence[code]
        return f"{item['label']} {item['packet_type'].replace('_', ' ')}"

    def rewrite(text):
        return re.sub(r"\bE[0-9]+\b", expand, text)

    return {**theory, "reason": rewrite(theory["reason"]),
            "contributions": [rewrite(v) for v in theory["contributions"]],
            "inline_evidence": cited}
