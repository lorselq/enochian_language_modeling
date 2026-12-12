"""Read and shortlist source evidence for English-to-Enochian translation."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path

from enochian_lm.common.config import get_config_paths
from enochian_lm.common.sqlite_bootstrap import sqlite3

from .placeholder_glosses import is_numeric_meta_gloss, normalize_semantic_terms, sanitize_human_gloss

_WORD = re.compile(r"[A-Z]+")
_ARTICLES = {"a", "an", "the"}
_ROLES = ("prefix", "infix", "suffix", "free")
_LINKS = {"of", "in", "with", "from", "and", "as", "like", "on", "through", "for", "under", "over", "among"}


def meaning_key(text: str) -> str:
    """Ignore English articles for lookup while retaining the source gloss for display."""
    words = re.findall(r"[a-z]+(?:'[a-z]+)?|\d+", text.casefold())
    return " ".join(word for word in words if word not in _ARTICLES)


def gloss_keys(gloss: str) -> set[str]:
    # A list of alternatives can supply an exact match. A coordinated
    # expression such as "was, is, and shall be" has a meaning of its own.
    terms = [gloss]
    if not re.search(r"\band\b", gloss, flags=re.I):
        terms.extend(re.split("[,;]", gloss))
    return {key for term in terms if (key := meaning_key(term))}


def _search_key(text: str) -> str:
    # Broaden lexical retrieval for ordinary English noun number. Exact
    # dictionary matches still use the original words.
    def singular(word: str) -> str:
        if len(word) > 4 and word.endswith("ies"):
            return word[:-3] + "y"
        if len(word) > 4 and word.endswith(("ches", "shes", "sses", "xes", "zes")):
            return word[:-2]
        if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            return word[:-1]
        return word

    return " ".join(singular(word) for word in meaning_key(text).split())


def _json_list(value: str | None) -> list:
    try:
        parsed = json.loads(value) if value else []
    except (TypeError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []


def _number(value: object) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


@dataclass(frozen=True)
class Example:
    word: str
    role: str
    effect: str
    alignment: float


@dataclass
class Evidence:
    id: str
    form: str
    gloss: str
    source: str
    canonical: bool | None = None
    citations: list[dict] = field(default_factory=list)
    core: list[str] = field(default_factory=list)
    contrast: list[str] = field(default_factory=list)
    guide: str = ""
    examples: list[Example] = field(default_factory=list)
    observed: set[str] = field(default_factory=set)
    estimated: set[str] = field(default_factory=set)
    excluded: set[str] = field(default_factory=set)
    confidence: float = 0.0
    search_text: str = field(init=False)
    search_tokens: frozenset[str] = field(init=False)
    search_core: set[str] = field(init=False)
    keys: set[str] = field(init=False)

    def __post_init__(self) -> None:
        self.search_text = _search_key(" ".join([*self.core, self.gloss]))
        self.search_tokens = frozenset(self.search_text.split())
        self.keys = gloss_keys(self.gloss) if self.canonical is not None else set()
        self.search_core = {_search_key(term) for term in self.core}
        self.search_core.update(_search_key(term) for term in self.keys)

    def supports(self, role: str) -> bool:
        if role in self.excluded:
            return False
        return (role == "free" and self.canonical is True) or role in self.observed | self.estimated

    def mentions(self, term: str) -> bool:
        key = _search_key(term)
        return bool(key and f" {key} " in f" {self.search_text} ")

    def matches(self, term: str) -> bool:
        key = _search_key(term)
        return bool(key and (key in self.search_core or key == self.search_text))

    def packet(self, *, compact: bool = False) -> dict:
        packet = {
            "id": self.id,
            "form": self.form,
            "gloss": self.gloss,
            "canonical": self.canonical,
            "semantic_core": self.core,
            "observed_positions": sorted(self.observed),
            "estimated_positions": sorted(self.estimated),
            "excluded_positions": sorted(self.excluded),
        }
        if compact:
            return packet
        examples = {}
        for example in self.examples:
            if example.role in _ROLES and example.role not in examples and example.word:
                examples[example.role] = {"form": example.word, "contribution": example.effect[:160]}
        return {
            **packet,
            "source": self.source,
            "citations": self.citations[:2],
            "negative_contrast": self.contrast,
            "decoding_guide": self.guide[:320],
            "position_examples": examples,
        }


def _view_rows(db: sqlite3.Connection, views: set[str], name: str) -> list[dict]:
    if name not in views:
        return []
    # Callers supply known view names, never user or model text.
    return [dict(row) for row in db.execute(f"SELECT * FROM {name}")]


def _residual_key(row: dict) -> tuple:
    return tuple(row.get(key) for key in ("host_word", "target_residual", "host_cluster_id", "updated_at"))


def _excluded_roles(exceptions: object) -> set[str]:
    # Only explicit exclusions override positive observations. General
    # preferences and usage caveats can coexist with multiple positions.
    return set(re.findall(
        r"\b(?:no|never|cannot be|not(?: used as)?)\s+(?:an?\s+)?(prefix|suffix|infix|free)\b",
        str(exceptions or "").casefold(),
    ))


def _accepted_evidence(row: dict, ref: str, source: str, examples: list[dict], profile: dict) -> Evidence | None:
    if str(row.get("evaluation", "")).strip().casefold() != "accepted":
        return None
    form = str(row.get("root") or "").strip().upper()
    gloss = sanitize_human_gloss(row.get("definition"))
    if not _WORD.fullmatch(form) or not gloss or is_numeric_meta_gloss(gloss):
        return None
    records = [
        Example(
            str(example.get("evidence_word") or "").split(" ⭐", 1)[0].strip().upper(),
            str(example.get("role") or "").strip().casefold(),
            str(example.get("effect") or ""),
            _number(example.get("sense_alignment")),
        )
        for example in examples
    ]
    observed = {role for role in _ROLES if _number(profile.get(f"observed_{role}_count")) > 0}
    observed.update(item.role for item in records if item.role in _ROLES)
    return Evidence(
        ref, form, gloss, source,
        core=normalize_semantic_terms(row.get("semantic_core")),
        contrast=normalize_semantic_terms(row.get("negative_contrast")),
        guide=str(row.get("decoding_guide") or ""),
        examples=records,
        observed=observed,
        estimated={role for role in _ROLES if _number(row.get(f"attachment_{role}_likelihood")) > 0},
        excluded=_excluded_roles(row.get("attachment_exceptions")),
        confidence=_number(row.get("confidence_score")),
    )


def load_evidence(path: Path) -> dict[str, Evidence]:
    """Load only the chosen SQLite snapshot, with no updates or index builds."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        views = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'view'")}
        if "root_glosses" not in views:
            raise ValueError(f"{path} has no root_glosses view.")

        evidence = {}
        for row in db.execute("SELECT * FROM dictionary ORDER BY normalized, sense_id"):
            gloss = sanitize_human_gloss(row["definition"])
            if gloss is None or is_numeric_meta_gloss(gloss):
                continue
            ref = f"D:{row['normalized']}:{row['sense_id']}"
            evidence[ref] = Evidence(
                ref, row["word"].strip().upper(), gloss,
                f"dictionary {row['word']} sense {row['sense_id']}",
                canonical=bool(row["is_original_canon"]),
                citations=[item for item in _json_list(row["citations"]) if isinstance(item, dict)],
            )

        examples = defaultdict(list)
        for row in _view_rows(db, views, "root_evidence_examples"):
            examples[row["source_cluster_id"]].append(row)
        profiles = {
            row["source_cluster_id"]: row
            for row in _view_rows(db, views, "root_attachment_profile")
        }
        for row in _view_rows(db, views, "root_glosses"):
            cluster = row["source_cluster_id"]
            ref = f"C:{cluster}"
            item = _accepted_evidence(row, ref, f"root_glosses cluster {cluster}", examples[cluster], profiles.get(cluster, {}))
            if item is not None:
                evidence[ref] = item

        residual_examples = defaultdict(list)
        for row in _view_rows(db, views, "roots_via_subtraction_evidence_examples"):
            residual_examples[_residual_key(row)].append(row)
        for index, row in enumerate(_view_rows(db, views, "roots_via_subtraction_glosses"), 1):
            host, residual, cluster, timestamp = _residual_key(row)
            source = f"roots_via_subtraction_glosses {host} → {residual}"
            if cluster is not None:
                source += f", host cluster {cluster}"
            if timestamp:
                source += f", {timestamp}"
            ref = f"R:{index}"
            item = _accepted_evidence(row, ref, source, residual_examples[_residual_key(row)], {})
            if item is not None:
                evidence[ref] = item
    return evidence


def kenning_patterns(evidence: dict[str, Evidence]) -> dict[str, str]:
    """Find cited canonical link words with an attested word on each side."""
    path = get_config_paths()["dictionary"].with_name("enochian_keys.json")
    keys = json.loads(path.read_text(encoding="utf-8"))
    patterns = {}
    for item in evidence.values():
        if item.canonical is not True or not item.keys & _LINKS:
            continue
        for citation in item.citations:
            location = str(citation.get("location", ""))
            if not re.fullmatch(r"\d+\.\d+", location):
                continue
            key, token = map(int, location.split("."))
            passage = keys.get(f"K{key}", {})
            original = f"{passage.get('ench_inv', '')} {passage.get('ench_chg', '')}"
            tokens = list(_WORD.finditer(original))
            if not 1 < token < len(tokens):
                continue
            before, word, after = tokens[token - 2:token + 1]
            if (
                word.group() == item.form
                and original[before.end():word.start()].isspace()
                and original[word.end():after.start()].isspace()
            ):
                patterns[item.id] = f"{before.group()} {item.form} {after.group()} (Key {location})"
                break
    return patterns


def matching_free_forms(evidence: dict[str, Evidence], term: str, *, limit: int = 2) -> list[str]:
    """Find standalone senses for a lexical component of a proposed image."""
    matches = sorted(
        (
            item for item in evidence.values()
            if item.supports("free") and item.matches(term)
        ),
        key=lambda item: (item.canonical is True, item.confidence),
        reverse=True,
    )
    forms = {}
    for item in matches:
        forms.setdefault(item.form, item.id)
        if len(forms) == limit:
            break
    return list(forms.values())


def shortlist(evidence: dict[str, Evidence], queries: list[str], *, limit: int = 8) -> list[str]:
    """Find relevant accepted senses and dictionary comparisons for each query."""
    phrases = dict.fromkeys(key for query in queries if (key := _search_key(query)))
    lists = []
    for phrase in phrases:
        tokens = set(phrase.split()) - {"and", "or", "is", "are", "of", "to", "that", "for", "in", "at"}
        ranked = []
        for item in evidence.values():
            overlap = len(tokens & item.search_tokens)
            whole = f" {phrase} " in f" {item.search_text} "
            exact = phrase in item.search_core or item.search_text == phrase
            if exact or whole or overlap:
                rank = (exact, whole, overlap, item.canonical is not False, item.confidence)
                ranked.append((rank, item))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        lists.append([item for _, item in ranked])

    # Give each search term room in the shortlist. A common term such as
    # "voice" must not crowd out the roots for "thunder" in the same image.
    selected = []
    seen = set()
    counts: dict[str, int] = defaultdict(int)
    for row in zip_longest(*lists):
        for item in row:
            if item is None or item.id in seen or counts[item.form] >= 2:
                continue
            if item.form not in counts and len(counts) >= limit:
                continue
            counts[item.form] += 1
            seen.add(item.id)
            selected.append(item.id)
        if len(selected) >= 2 * limit:
            break
    return selected
