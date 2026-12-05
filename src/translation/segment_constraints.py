"""Required morph-span constraints shared by translation entry points.

The public CLI syntax is deliberately smaller than a glob or regular-expression
language.  A required segment names one literal morph and may optionally name
its zero-based start offset.  Agentic phrase requests additionally prefix the
zero-based token index (for example ``2:AX@5``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Any

from .tokenization import tokenize_words


_WORD_SPEC_RE = re.compile(r"^(?P<segment>[A-Za-z]+)(?:@(?P<start>[0-9]+))?$")
_PHRASE_SPEC_RE = re.compile(
    r"^(?P<token>[0-9]+):(?P<segment>[A-Za-z]+)(?:@(?P<start>[0-9]+))?$"
)


@dataclass(frozen=True, order=True)
class RequiredSegment:
    """One literal morph that must occupy an exact token span."""

    token_index: int
    segment: str
    start: int
    end: int

    def as_dict(self) -> dict[str, object]:
        return {
            "token_index": self.token_index,
            "segment": self.segment,
            "start": self.start,
            "end": self.end,
        }

    def word_local(self) -> "RequiredSegment":
        """Return the same span rebased for a single-word service call."""

        return RequiredSegment(
            token_index=0,
            segment=self.segment,
            start=self.start,
            end=self.end,
        )


class RequiredRootPreflightError(ValueError):
    """Raised before translation when a required root lacks accepted support."""

    def __init__(
        self,
        missing: Mapping[str, Sequence[str]],
        *,
        dictionary_enabled: bool,
    ) -> None:
        self.missing = {
            root: list(variants) for root, variants in sorted(missing.items())
        }
        self.dictionary_enabled = dictionary_enabled
        details = "; ".join(
            f"{root} missing from {', '.join(variants)}"
            for root, variants in self.missing.items()
        )
        dictionary_note = (
            "Canonical dictionary fallback was enabled, but it did not contain "
            "the missing root(s)"
            if dictionary_enabled
            else "Dictionary support is disabled"
        )
        super().__init__(
            "Required root preflight failed: "
            f"{details}. Each root must exist as a whole in every selected "
            "insights database, or in the canonical runtime dictionary. "
            f"{dictionary_note}. Smaller pieces may exist, but they do not "
            "satisfy the required root. Translation stopped before decomposition "
            "or LLM processing."
        )


def resolve_required_segment_specs(
    text: str,
    specs: Iterable[str] | None,
    *,
    phrase: bool,
) -> list[RequiredSegment]:
    """Parse and resolve CLI specs against their concrete source tokens."""

    raw_specs = [str(spec).strip() for spec in (specs or ()) if str(spec).strip()]
    if not raw_specs:
        return []

    tokens = tokenize_words(text) if phrase else [(text or "").strip()]
    if not tokens or any(not token for token in tokens):
        raise ValueError("Required segments need a non-empty source token.")

    resolved: list[RequiredSegment] = []
    pattern = _PHRASE_SPEC_RE if phrase else _WORD_SPEC_RE
    syntax = "TOKEN:SEGMENT[@OFFSET]" if phrase else "SEGMENT[@OFFSET]"

    for raw_spec in raw_specs:
        match = pattern.fullmatch(raw_spec)
        if match is None:
            raise ValueError(
                f"Invalid required segment {raw_spec!r}; expected {syntax} "
                "with zero-based indexes and alphabetic segment text."
            )

        token_index = int(match.group("token")) if phrase else 0
        if token_index >= len(tokens):
            raise ValueError(
                f"Required segment {raw_spec!r} targets token {token_index}, "
                f"but the input contains {len(tokens)} token(s)."
            )

        token = tokens[token_index].upper()
        segment = match.group("segment").upper()
        raw_start = match.group("start")
        if raw_start is None:
            starts = _literal_starts(token, segment)
            if not starts:
                raise ValueError(
                    f"Required segment {segment} does not occur in token "
                    f"{token_index} ({token})."
                )
            if len(starts) > 1:
                positions = ", ".join(str(start) for start in starts)
                raise ValueError(
                    f"Required segment {segment} occurs more than once in token "
                    f"{token_index} ({token}) at offsets {positions}; use "
                    f"{segment}@OFFSET to choose one."
                )
            start = starts[0]
        else:
            start = int(raw_start)
            end = start + len(segment)
            if end > len(token) or token[start:end] != segment:
                raise ValueError(
                    f"Required segment {segment}@{start} does not match token "
                    f"{token_index} ({token}) at that zero-based offset."
                )

        resolved.append(
            RequiredSegment(
                token_index=token_index,
                segment=segment,
                start=start,
                end=start + len(segment),
            )
        )

    return _dedupe_and_validate_overlaps(resolved)


def validate_word_required_segments(
    word: str,
    constraints: Sequence[RequiredSegment] | None,
    *,
    allow_whole_word: bool,
) -> list[RequiredSegment]:
    """Validate already-resolved constraints at a single-word API boundary."""

    normalized = (word or "").strip().upper()
    validated: list[RequiredSegment] = []
    for constraint in constraints or ():
        if constraint.token_index != 0:
            raise ValueError("Single-word required segments must target token 0.")
        if (
            constraint.start < 0
            or constraint.end != constraint.start + len(constraint.segment)
            or constraint.end > len(normalized)
            or normalized[constraint.start : constraint.end] != constraint.segment
        ):
            raise ValueError(
                f"Required segment {constraint.segment}@{constraint.start} does "
                f"not match {normalized}."
            )
        if (
            not allow_whole_word
            and constraint.start == 0
            and constraint.end == len(normalized)
        ):
            raise ValueError(
                "A full-word required segment conflicts with --no-whole-word."
            )
        validated.append(constraint)
    return _dedupe_and_validate_overlaps(validated)


def constraints_by_token(
    constraints: Sequence[RequiredSegment] | None,
) -> dict[int, list[RequiredSegment]]:
    grouped: dict[int, list[RequiredSegment]] = {}
    for constraint in constraints or ():
        grouped.setdefault(constraint.token_index, []).append(constraint)
    return {
        index: sorted(rows, key=lambda row: (row.start, row.end, row.segment))
        for index, rows in grouped.items()
    }


def serialize_required_segments(
    constraints: Sequence[RequiredSegment] | None,
) -> list[dict[str, object]]:
    return [constraint.as_dict() for constraint in constraints or ()]


def preflight_required_root_support(
    repository: Any,
    constraints: Sequence[RequiredSegment] | None,
    *,
    variants: Sequence[str],
    dictionary_enabled: bool,
    dictionary_entries: object = None,
) -> dict[str, object]:
    """Require every constrained root in every DB or the runtime dictionary."""

    roots = sorted({constraint.segment for constraint in constraints or ()})
    report: dict[str, object] = {
        "enabled": bool(roots),
        "constraints": serialize_required_segments(constraints),
        "roots": {},
    }
    if not roots:
        return report

    repository.require_variants(variants)
    presence = repository.fetch_required_root_presence(roots, variants=variants)
    dictionary_roots = (
        _dictionary_roots(dictionary_entries) if dictionary_enabled else set()
    )
    missing: dict[str, list[str]] = {}
    root_rows: dict[str, object] = {}
    for root in roots:
        in_dictionary = root in dictionary_roots
        variant_rows = {
            variant: list(presence.get(root, {}).get(variant, []))
            for variant in variants
        }
        missing_variants = [
            variant
            for variant, evidence_sources in variant_rows.items()
            if not evidence_sources and not in_dictionary
        ]
        if missing_variants:
            missing[root] = missing_variants
        root_rows[root] = {
            "canonical_dictionary": in_dictionary,
            "variants": variant_rows,
            "missing_variants": missing_variants,
        }
    report["roots"] = root_rows
    if missing:
        raise RequiredRootPreflightError(
            missing,
            dictionary_enabled=dictionary_enabled,
        )
    return report


def segmentation_satisfies_required_segments(
    segmentation: Sequence[str],
    constraints: Sequence[RequiredSegment] | None,
) -> bool:
    spans: set[tuple[int, int, str]] = set()
    cursor = 0
    for raw_segment in segmentation:
        segment = str(raw_segment).upper()
        end = cursor + len(segment)
        spans.add((cursor, end, segment))
        cursor = end
    return all(
        (constraint.start, constraint.end, constraint.segment) in spans
        for constraint in constraints or ()
    )


def span_respects_required_segments(
    start: int,
    end: int,
    segment: str,
    constraints: Sequence[RequiredSegment] | None,
) -> bool:
    """Return whether a proposed morph span preserves every required span."""

    normalized = segment.upper()
    for constraint in constraints or ():
        overlaps = max(start, constraint.start) < min(end, constraint.end)
        if not overlaps:
            continue
        if (
            start == constraint.start
            and end == constraint.end
            and normalized == constraint.segment
        ):
            continue
        return False
    return True


def breakdown_satisfies_required_segments(
    breakdown: object,
    constraints: Sequence[RequiredSegment] | None,
) -> bool:
    if not constraints:
        return True
    if not isinstance(breakdown, Mapping):
        return False
    raw_segments = breakdown.get("segments")
    if not isinstance(raw_segments, Sequence) or isinstance(raw_segments, (str, bytes)):
        return False
    spans: set[tuple[int, int, str]] = set()
    for raw_segment in raw_segments:
        if not isinstance(raw_segment, Mapping):
            continue
        span = _breakdown_segment_span(raw_segment)
        surface = raw_segment.get("ngram") or raw_segment.get("surface")
        if span is not None and isinstance(surface, str):
            spans.add((span[0], span[1], surface.upper()))
    return all(
        (constraint.start, constraint.end, constraint.segment) in spans
        for constraint in constraints
    )


def candidate_satisfies_required_segments(
    candidate: Mapping[str, object],
    constraints: Sequence[RequiredSegment] | None,
) -> bool:
    return breakdown_satisfies_required_segments(
        candidate.get("breakdown"), constraints
    )


def _breakdown_segment_span(
    segment: Mapping[str, object],
) -> tuple[int, int] | None:
    """Read either supported breakdown span representation.

    Translation test doubles and older payloads expose ``start``/``end``
    directly.  Production ``MorphemeCandidateFinder`` breakdowns instead
    expose the same half-open range as ``span: [start, end]``.  Required-morph
    validation sits at their shared boundary, so it must understand both
    without weakening the exact surface-morph check.
    """

    start = segment.get("start")
    end = segment.get("end")
    if isinstance(start, int) and isinstance(end, int):
        return start, end

    raw_span = segment.get("span")
    if (
        isinstance(raw_span, Sequence)
        and not isinstance(raw_span, (str, bytes))
        and len(raw_span) == 2
    ):
        span_start, span_end = raw_span
        if isinstance(span_start, int) and isinstance(span_end, int):
            return span_start, span_end
    return None


def _literal_starts(token: str, segment: str) -> list[int]:
    return [
        start
        for start in range(0, len(token) - len(segment) + 1)
        if token.startswith(segment, start)
    ]


def _dictionary_roots(dictionary_entries: object) -> set[str]:
    """Normalize either loaded dictionary rows or candidate-finder mappings."""

    if isinstance(dictionary_entries, Mapping):
        return {
            str(root).strip().upper()
            for root in dictionary_entries
            if str(root).strip()
        }
    if not isinstance(dictionary_entries, Iterable) or isinstance(
        dictionary_entries, (str, bytes)
    ):
        return set()

    roots: set[str] = set()
    for raw_entry in dictionary_entries:
        if not isinstance(raw_entry, Mapping):
            continue
        value = raw_entry.get("normalized") or raw_entry.get("word")
        if isinstance(value, str) and value.strip():
            roots.add(value.strip().upper())
    return roots


def _dedupe_and_validate_overlaps(
    constraints: Sequence[RequiredSegment],
) -> list[RequiredSegment]:
    unique = sorted(
        set(constraints),
        key=lambda row: (row.token_index, row.start, row.end, row.segment),
    )
    for index, left in enumerate(unique):
        for right in unique[index + 1 :]:
            if left.token_index != right.token_index:
                continue
            if right.start >= left.end:
                break
            raise ValueError(
                "Required segments overlap and cannot both remain standalone: "
                f"token {left.token_index} has {left.segment}@{left.start} and "
                f"{right.segment}@{right.start}."
            )
    return unique
