"""Concordance for the prose leaves and the Keys. Never open a writable corpus."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
import re
import sqlite3
import unicodedata

from enochian_lm.common.config import get_config_paths

LETTER = r"[^\W\d_][\u0300-\u036f]*"
WORD = re.compile(rf"\[(?:LACUNA|NULL|sic)\]|(?:{LETTER})+(?:-(?:{LETTER})+)*")


def normalize(word):
    return "".join(c for c in unicodedata.normalize("NFD", word) if c.isascii() and c.isalpha()).upper()


def tokens(text):
    return [
        dict(surface=m[0], token=normalize(m[0]), start=m.start(), end=m.end())
        for m in WORD.finditer(text)
        if not m[0].startswith("[")
    ]


def read_leaf(leaf, paths, warnings):
    if leaf not in ("1a", "1b"):
        raise ValueError("Only prose leaves 1a and 1b are supported.")
    db = paths["loagaeth"]
    if db.is_file():
        try:
            from contextlib import closing

            with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as con:
                rows = con.execute(
                    """
                    SELECT block_idx, form, json_extract(attrs_json, '$.trail_punct')
                    FROM word_token JOIN artifact ON artifact.id=artifact_id
                    WHERE artifact.name=? ORDER BY block_idx, pos_in_block
                """,
                    ("Leaf " + leaf,),
                )
                grouped = defaultdict(list)
                for idx, form, trail in rows:
                    grouped[idx].append(form + (trail or ""))
                if grouped:
                    return [" ".join(group) for group in grouped.values()]
                warnings.append(f"Leaf {leaf} missing from SQLite, using JSON.")
        except sqlite3.Error as exc:
            warnings.append(f"Loagaeth SQLite: {exc}, using JSON.")
    path = paths["leaves"] / f"leaf0{leaf}.json"
    data = json.loads(path.read_text(encoding="utf8"))
    blocks = data.get("blocks") if isinstance(data, dict) else None
    if (
        not isinstance(blocks, list)
        or not blocks
        or not all(isinstance(b, str) and tokens(b) for b in blocks)
    ):
        raise ValueError(f"Invalid prose blocks in {path.name}")
    return blocks


class Concordance:
    def __init__(self, paths=None):
        paths = paths or get_config_paths()
        self.warnings = []
        self.leaves = {}
        self.key_sentences = defaultdict(list)
        self.lines = {}
        self.locations = defaultdict(list)
        self.slots = defaultdict(Counter)
        for leaf in ("1a", "1b"):
            try:
                blocks = read_leaf(leaf, paths, self.warnings)
            except (OSError, ValueError) as exc:
                self.warnings.append(f"Leaf {leaf}: {exc}")
                continue
            self.leaves[leaf] = blocks
            for i, block in enumerate(blocks, 1):
                self.add(f"{leaf}.{i}", block)
        try:
            keys = json.loads(paths["dictionary"].with_name("enochian_keys.json").read_text())
            for key, sections in keys.items():
                for section, text in sections.items():
                    if section.startswith("ench_") and isinstance(text, str):
                        ref = f"{key}.{section}"
                        self.add(ref, text)
                        translation = sections.get(section.replace("ench_", "ctmp_", 1))
                        if isinstance(translation, str):
                            self._pair_sentences(ref, text, translation)
        except (OSError, ValueError, AttributeError) as exc:
            self.warnings.append(f"Keys: {exc}")
        self.size = sum(map(len, self.lines.values()))

    def _pair_sentences(self, ref, original, translation):
        """Index parallel contexts. Sentence position is not a word-level gloss."""
        source = re.split(r"(?<=[.?!])\s+", original.strip())
        english = re.split(r"(?<=[.?!])\s+", translation.strip())
        for number, (line, translated) in enumerate(zip(source, english), 1):
            # Sentence counts sometimes diverge later in a Key. In those
            # sections require a matching English clue before displaying a pair.
            pair = dict(location=f"{ref}.{number}", original=line, context=translated,
                        approximate=len(source) != len(english))
            for word in dict.fromkeys(t["token"] for t in tokens(line)):
                self.key_sentences[word].append(pair)

    def add(self, ref, text):
        line = self.lines[ref] = [t["token"] for t in tokens(text)]
        for i, word in enumerate(line):
            self.locations[word].append((ref, i))
            if 0 < i < len(line) - 1:
                self.slots[line[i - 1], line[i + 1]][word] += 1

    def context(self, word, left="", right=""):
        hits = self.locations.get(word, [])
        neighbors = Counter()
        examples = []
        for ref, i in hits:
            line = self.lines[ref]
            neighbors.update(line[max(0, i - 1) : i] + line[i + 1 : i + 2])
            if len(examples) < 6:
                examples.append([ref, i, " ".join(line[max(0, i - 4) : i + 5])])
        associations = {
            w: round(math.log2(n * self.size / (2 * len(hits) * len(self.locations[w]))), 2)
            for w, n in neighbors.most_common(12)
            if n >= 2
        }
        return dict(
            count=len(hits),
            examples=examples,
            associations=associations,
            parallel_slots=self.slots.get((left, right), Counter()).most_common(6),
        )

    def relatives(self, word):
        matches = []
        for other, hits in self.locations.items():
            if other == word:
                continue
            for size in range(min(len(word), len(other)), 2, -1):
                if other.startswith(word[:size]) or other.endswith(word[-size:]):
                    matches.append((size, len(hits), other, hits[0]))
                    break
        return sorted(matches, reverse=True)[:8]


@lru_cache(maxsize=1)
def corpus():
    return Concordance()
