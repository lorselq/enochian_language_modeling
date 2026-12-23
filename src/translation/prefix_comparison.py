"""Compare a fixed prefix across full words before proposing meanings for the tails."""

from collections import defaultdict
from itertools import combinations
from os.path import commonprefix
import re

from .component_ranker import terms


def compare(prefix, entries, relations, lexicon, lookup):
    """Separate a recurring English word from the more general prefix hypothesis."""
    rows = []
    counts = defaultdict(list)
    for rel in relations:
        if rel["operation"] != "extension" or rel["stem"] != prefix:
            continue
        name = rel["form"]
        entry = entries[name]
        if not (entry["attested"] or entry.get("recorded")):
            continue
        row = dict(word=name, tail=rel["ending"], meaning=entry["meaning"],
                   evidence=entry["evidence"], remainder=None)
        rows.append(row)
        for t in terms(entry["meaning"]):
            counts[t].append(name)
    if len(rows) < 2:
        return None
    rows.sort(key=lambda r: r["word"])
    root = entries.get(prefix)
    root_gloss = root["meaning"] if root and (root["attested"] or root.get("recorded")) else None
    # Only subtract a unique term. A tie gives no reason to prefer one sense.
    maximum = max(map(len, counts.values()), default=0)
    leaders = [term for term, names in counts.items() if len(names) == maximum and maximum >= 2]
    shared = None
    longer = None
    if len(leaders) == 1:
        term = leaders[0]
        for row in rows:
            match = re.search(rf"\b{re.escape(term)}s?\b", row["meaning"], re.I)
            if not match:
                continue
            shared = shared or match[0]
            rest = (row["meaning"][:match.start()] + row["meaning"][match.end():]).strip()
            rest = re.sub(r"^(?:of|the|a|an)\s+|\s+of$", "", rest, flags=re.I)
            row["remainder"] = rest or None
            row["shared"] = match[0]
        longer = commonprefix(counts[term])
    controls = []
    # Look for the outlier's referent outside this prefix. A shared English
    # translation cannot on its own tell us which part names the object.
    if shared:
        for row in rows:
            if row.get("shared"):
                continue
            for name, meaning in sorted(lexicon.items()):
                if not name.startswith(prefix[:-1]) or name.startswith(prefix):
                    continue
                if not terms(row["meaning"]) & terms(meaning):
                    continue
                lookup(name)
                other = entries.get(name)
                if other and (other["attested"] or other.get("recorded")):
                    controls.append(dict(word=name, meaning=other["meaning"], target=row["word"],
                                         evidence=other["evidence"]))
    return dict(prefix=prefix, gloss=root_gloss, rows=rows, shared=shared, controls=controls,
                root_evidence=root["evidence"] if root_gloss else None,
                longer_prefix=longer if longer and longer != prefix else None)


def explain(family, target):
    prefix = family["prefix"]
    rows = family["rows"]
    shared = family["shared"]
    gloss = family["gloss"]
    lines = []
    if gloss:
        lines.append(f"The source gloss for **{prefix}** is “{gloss.strip('()')}”. "
                     "Treat this as a hypothesis about the contribution of the prefix.")
    members = [r for r in rows if r.get("shared")]
    exceptions = [r for r in rows if not r.get("shared")]
    if shared:
        names = " and ".join(r["word"] for r in members)
        lines.append(f"{names} share the English word “{shared}”. "
                     f"Try “{shared}” for {prefix} in these forms.")
        for r in members:
            if r["remainder"]:
                lines.append(f"- **{prefix} + {r['tail']}** → “{r['meaning']}”. "
                             f"This leaves “{r['remainder']}” for **{r['tail']}**.")
        if family["longer_prefix"]:
            lines.append(f"These spellings also share **{family['longer_prefix']}**. "
                         f"The pair alone cannot establish a boundary immediately after {prefix}.")
        for r in exceptions:
            lines.append(f"**{prefix} + {r['tail']}** means “{r['meaning']}”. "
                         f"Taking {prefix} literally as “{shared}” fails here. "
                         f"The complete gloss does not isolate a meaning for {r['tail']}.")
            controls = [f"{c['word']} “{c['meaning']}”" for c in family["controls"]
                        if c["target"] == r["word"]]
            if controls:
                lines.append("Compare " + " and ".join(controls) + f". The sense “{r['meaning']}” "
                             f"also occurs outside the {prefix} family. Look for another occurrence "
                             f"of {r['tail']} before assigning it a standalone gloss.")
    else:
        lines.append("No single English term distinguishes a repeated contribution of this prefix.")
    focus = next((r for r in rows if r["word"] == target), None)
    if focus and shared and focus in members:
        others = [r["word"] for r in members if r != focus]
        if len(others) < 2:
            lines.append(f"Without {target}, only {', '.join(others)} supplies “{shared}”. "
                         "The repeated English term then disappears.")
    elif focus and shared:
        lines.append(f"Without {target}, “{shared}” still recurs. "
                     f"That comparison alone would not predict “{focus['meaning']}”.")
    return "\n\n".join(lines)


def pairs(family):
    rows = family["rows"]
    return {f"P{i}": [a["word"], a["meaning"], b["word"], b["meaning"]]
            for i, (a, b) in enumerate(combinations(rows, 2), 1)}
