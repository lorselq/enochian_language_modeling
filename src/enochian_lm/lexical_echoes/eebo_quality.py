"""Prospective EEBO occurrence-quality views and paired null sensitivity."""

from __future__ import annotations

import bisect
import csv
import gzip
import hashlib
import json
import os
import random
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from . import config
from .acquisition import sha256_file, verify_cached_artifact
from .discovery import METRIC_VERSION, VIEW_VERSION, casefold_view
from .english_null import (
    SOURCE_ID,
    ExactSearchResult,
    FrozenEnglishTarget,
    build_exact_search_index,
    exact_nearest_english,
    load_english_null_run,
    load_frozen_english_target,
    load_selected_target_records,
)
from .external_sources import (
    LATIN_VIEW_ID,
    LATIN_VIEW_VERSION,
    _TOKEN_RE,
    _UNCERTAIN_MARKER,
    _local,
    _text,
    eligible_tcp_ids,
    latin_alphabetic_casefold,
)
from .higher_order_null import (
    GENERATOR_VERSION,
    MODEL_ID as SECOND_ORDER_MODEL_ID,
    fit_second_order_markov,
    generate_second_order_markov,
)
from .null_calibration import (
    MASTER_SEED,
    _atomic_write,
    _csv_bytes,
    _git_commit,
    _npz_bytes,
    manifest_bytes,
)
from .null_sensitivity import (
    calibration_rows,
    length_sensitivity_rows,
    model_tail_probabilities,
    same_length_fwer_probabilities,
    sensitivity_statistics,
    structural_diagnostics,
)
from .populations import CanonicalPopulation, create_canonical_snapshot
from .sources import get_source, load_source_manifest


EXPERIMENT_ID = "eebo_source_quality_v1"
POLICY_ID = "eebo_source_quality_policy_v1"
CLASSIFIER_VERSION = "1"
FULL_TARGET_ID = "eebo_full_frozen_v1"
CLEAN_TARGET_ID = "eebo_clean_attested_v1"
MULTIDOC_TARGET_ID = "eebo_clean_multidoc_v1"
PRIMARY_STATISTICS = ("mean_nearest_similarity", "tail_count_ge_0_80")
SECONDARY_STATISTICS = (
    "exact_match_word_count",
    "tail_count_ge_0_85",
    "tail_count_ge_0_90",
    "median_nearest_similarity",
    "exact_match_count_length_ge_5",
)
FROZEN_CANDIDATES = (
    "ARTABAS",
    "MADRID",
    "LONDOH",
    "CHRISTEOS",
    "LUCIFTIAN",
    "NAZARTH",
    "PRG",
)

ORDINARY = "ordinary_surface"
LINE_BREAK = "line_break_fragment"
ABBREVIATION = "abbreviation_or_suspension"
UNCERTAIN = "uncertain_or_damaged"
OTHER = "other_transcription_affected"
QUALITY_CLASSES = (ORDINARY, LINE_BREAK, ABBREVIATION, UNCERTAIN, OTHER)

_MASK_UNCLEAR = 1
_MASK_ABBR = 2
_MASK_SUP = 4
_MASK_ADD = 8
_BOUNDARY_TAGS = frozenset({"LB", "PB", "MILESTONE"})
_LINE_CHARACTERS = frozenset({"\u2223", "\u00a6"})
_ABBREVIATION_CHARACTERS = frozenset({"\u0304", "\u00af"})
_OTHER_COMBINING_CHARACTERS = frozenset({"\u0301", "\u0332", "\u0308"})
_AUDITED_CHARACTERS = (
    _LINE_CHARACTERS | _ABBREVIATION_CHARACTERS | _OTHER_COMBINING_CHARACTERS
)


@dataclass(frozen=True, slots=True)
class QualityOccurrence:
    raw_source_span: str
    raw_token: str
    comparison_form: str
    tcp_id: str
    year: str
    locator: str
    quality_class: str
    reason_codes: tuple[str, ...]
    frozen_included: bool


@dataclass(frozen=True, slots=True)
class LoadedQualityTargets:
    cache_manifest_path: Path
    cache_manifest: dict[str, object]
    full: FrozenEnglishTarget
    clean_attested: tuple[str, ...]
    clean_multidoc: tuple[str, ...]
    total_token_frequency: np.ndarray
    total_document_frequency: np.ndarray
    clean_token_frequency: np.ndarray
    clean_document_frequency: np.ndarray
    class_counts: dict[str, np.ndarray]
    type_summary_path: Path
    occurrence_path: Path
    audit_samples_path: Path


@dataclass(frozen=True, slots=True)
class SourceQualityArtifacts:
    manifest_path: Path
    type_summary_path: Path
    category_summary_path: Path
    global_summary_path: Path
    candidate_calibration_path: Path
    paired_deltas_path: Path
    length_summary_path: Path
    clean_maxima_path: Path
    multidoc_maxima_path: Path
    manifest_sha256: str
    manifest: dict[str, object]


@dataclass(frozen=True, slots=True)
class LoadedSourceQualityRun:
    manifest_path: Path
    manifest: dict[str, object]
    type_summary_path: Path
    category_summary_path: Path
    global_summary_path: Path
    candidate_calibration_path: Path
    paired_deltas_path: Path
    length_summary_path: Path
    clean_maxima_path: Path
    multidoc_maxima_path: Path


def _append_text(parts: list[str], masks: bytearray, value: str, mask: int) -> None:
    parts.append(value)
    masks.extend(bytes((mask,)) * len(value))


def _flatten_with_provenance(
    element: ET.Element,
) -> tuple[str, bytes, tuple[tuple[int, frozenset[str]], ...]]:
    parts: list[str] = []
    masks = bytearray()
    boundaries: dict[int, set[str]] = {}

    def visit(node: ET.Element, active: int = 0) -> None:
        tag = _local(node.tag)
        if tag == "UNCLEAR":
            active |= _MASK_UNCLEAR
            _append_text(parts, masks, _UNCERTAIN_MARKER, active)
        elif tag == "ABBR":
            active |= _MASK_ABBR
        elif tag == "SUP":
            active |= _MASK_SUP
        elif tag == "ADD":
            active |= _MASK_ADD
        elif tag == "GAP":
            _append_text(parts, masks, _UNCERTAIN_MARKER, _MASK_UNCLEAR)
            return
        if node.text:
            _append_text(parts, masks, node.text, active)
        for child in node:
            child_tag = _local(child.tag)
            if child_tag in _BOUNDARY_TAGS:
                boundaries.setdefault(len(masks), set()).add(child_tag)
            visit(child, active)
            if child.tail:
                _append_text(parts, masks, child.tail, active)
        if tag == "UNCLEAR":
            _append_text(parts, masks, _UNCERTAIN_MARKER, active)

    visit(element)
    body = "".join(parts)
    if len(body) != len(masks):
        raise RuntimeError("EEBO quality provenance mask lost character alignment")
    return body, bytes(masks), tuple(
        (offset, frozenset(tags)) for offset, tags in sorted(boundaries.items())
    )


def _raw_span(body: str, start: int, end: int) -> str:
    allowed = _LINE_CHARACTERS | _ABBREVIATION_CHARACTERS | _OTHER_COMBINING_CHARACTERS
    while start and (body[start - 1].isalpha() or body[start - 1] in allowed):
        start -= 1
    while end < len(body) and (body[end].isalpha() or body[end] in allowed):
        end += 1
    return body[start:end]


def _quality_reasons(
    body: str,
    masks: bytes,
    crossed: frozenset[str],
    start: int,
    end: int,
) -> tuple[str, tuple[str, ...]]:
    before = body[start - 1] if start else ""
    after = body[end] if end < len(body) else ""
    token_mask = 0
    for value in masks[start:end]:
        token_mask |= value
    reasons: list[str] = []
    if token_mask & _MASK_UNCLEAR or _UNCERTAIN_MARKER in {before, after}:
        reasons.append("unclear_or_gap")
    if before in _LINE_CHARACTERS or after in _LINE_CHARACTERS:
        reasons.append("line_break_character")
    if "LB" in crossed:
        reasons.append("lb_boundary")
    if token_mask & _MASK_ABBR:
        reasons.append("abbr_markup")
    if token_mask & _MASK_SUP:
        reasons.append("sup_markup")
    if before in _ABBREVIATION_CHARACTERS or after in _ABBREVIATION_CHARACTERS:
        reasons.append("macron_or_overbar")
    if token_mask & _MASK_ADD:
        reasons.append("add_markup")
    for tag in sorted(crossed & {"PB", "MILESTONE"}):
        reasons.append(f"{tag.casefold()}_boundary")
    if before in _OTHER_COMBINING_CHARACTERS or after in _OTHER_COMBINING_CHARACTERS:
        reasons.append("other_combining_mark")
    reason_set = set(reasons)
    if "unclear_or_gap" in reason_set:
        category = UNCERTAIN
    elif reason_set & {"line_break_character", "lb_boundary"}:
        category = LINE_BREAK
    elif reason_set & {"abbr_markup", "sup_markup", "macron_or_overbar"}:
        category = ABBREVIATION
    elif reason_set:
        category = OTHER
    else:
        category = ORDINARY
    return category, tuple(reasons)


def iter_eebo_quality_occurrences(
    text: ET.Element,
    *,
    tcp_id: str,
    year: str,
) -> Iterator[QualityOccurrence]:
    """Classify raw token occurrences without consulting Enochian or candidates."""

    body, masks, boundaries = _flatten_with_provenance(text)
    boundary_offsets = tuple(offset for offset, _ in boundaries)
    included_index = 0
    excluded_index = 0
    for match in _TOKEN_RE.finditer(body):
        before = body[match.start() - 1] if match.start() else ""
        after = body[match.end()] if match.end() < len(body) else ""
        frozen_included = before != _UNCERTAIN_MARKER and after != _UNCERTAIN_MARKER
        if frozen_included:
            included_index += 1
            locator = f"{tcp_id}:token:{included_index}"
        else:
            excluded_index += 1
            locator = f"{tcp_id}:excluded-token:{excluded_index}"
        left = bisect.bisect_right(boundary_offsets, match.start())
        right = bisect.bisect_left(boundary_offsets, match.end())
        crossed = frozenset(
            tag for _, tags in boundaries[left:right] for tag in tags
        )
        category, reasons = _quality_reasons(
            body, masks, crossed, match.start(), match.end()
        )
        yield QualityOccurrence(
            raw_source_span=_raw_span(body, match.start(), match.end()),
            raw_token=match.group(),
            comparison_form=latin_alphabetic_casefold(match.group()),
            tcp_id=tcp_id,
            year=year,
            locator=locator,
            quality_class=category,
            reason_codes=reasons,
            frozen_included=frozen_included,
        )


def classify_eebo_text(
    text: ET.Element,
    *,
    tcp_id: str,
    year: str,
) -> tuple[QualityOccurrence, ...]:
    return tuple(iter_eebo_quality_occurrences(text, tcp_id=tcp_id, year=year))


def eligible_quality_targets(
    forms: Sequence[str],
    clean_tokens: Sequence[int],
    clean_documents: Sequence[int],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if not (len(forms) == len(clean_tokens) == len(clean_documents)):
        raise ValueError("quality arrays must align with forms")
    clean = tuple(form for form, count in zip(forms, clean_tokens, strict=True) if count)
    multidoc = tuple(
        form for form, count in zip(forms, clean_documents, strict=True) if count >= 2
    )
    return clean, multidoc


def _verified_eebo_inputs() -> tuple[Path, tuple[Path, ...]]:
    source = get_source(load_source_manifest(), SOURCE_ID)
    artifacts = {artifact.artifact_id: artifact for artifact in source.artifacts}
    index = verify_cached_artifact(source, artifacts["tcp_metadata_index"]).cache_path
    archives = tuple(
        verify_cached_artifact(source, artifact).cache_path
        for artifact_id, artifact in sorted(artifacts.items())
        if artifact_id.startswith("tcp_phase1_")
    )
    return index, archives


def _iter_eebo_documents(
    index_path: Path,
    archive_paths: Sequence[Path],
) -> Iterator[tuple[str, Mapping[str, str], ET.Element]]:
    eligible = eligible_tcp_ids(index_path)
    for archive_path in archive_paths:
        with ZipFile(archive_path) as archive:
            for name in sorted(item for item in archive.namelist() if item.endswith(".xml")):
                tcp_id = Path(name).name.split(".", 1)[0]
                row = eligible.get(tcp_id)
                if row is None:
                    continue
                root = ET.fromstring(archive.read(name))
                languages = {
                    (
                        element.get("ID")
                        or element.get("LANG")
                        or _text(element)
                        or ""
                    ).casefold()
                    for element in root.iter()
                    if _local(element.tag) in {"LANGUSAGE", "LANGUAGE", "TEXT"}
                }
                if not any(value == "eng" or value.startswith("en") for value in languages):
                    continue
                text = next(
                    (element for element in root.iter() if _local(element.tag) == "TEXT"),
                    None,
                )
                if text is not None:
                    yield tcp_id, row, text


def _frozen_type_metadata(
    target: FrozenEnglishTarget,
) -> tuple[np.ndarray, np.ndarray]:
    tokens = np.zeros(len(target.comparison_strings), dtype=np.int64)
    documents = np.zeros(len(target.comparison_strings), dtype=np.int32)
    with gzip.open(target.snapshot_path, "rt", encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            item = json.loads(line)
            if item["comparison_form"] != target.comparison_strings[index]:
                raise ValueError("frozen EEBO snapshot order changed")
            tokens[index] = int(item["token_frequency"])
            documents[index] = int(item["document_frequency"])
    if np.any(tokens <= 0) or np.any(documents <= 0):
        raise ValueError("frozen EEBO type frequencies must be positive")
    return tokens, documents


@contextmanager
def _atomic_gzip_text(path: Path) -> Iterator[gzip.GzipFile]:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{path.name}.", suffix=".part",
            dir=path.parent, delete=False,
        ) as raw:
            temporary = Path(raw.name)
            with gzip.GzipFile(
                filename="", fileobj=raw, mode="wb", compresslevel=1, mtime=0
            ) as compressed:
                yield compressed
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _target_bytes(forms: Sequence[str]) -> bytes:
    return ("\n".join(forms) + "\n").encode("utf-8")


def _cache_identity(target: FrozenEnglishTarget, policy_sha256: str) -> str:
    payload = {
        "classifier_version": CLASSIFIER_VERSION,
        "frozen_snapshot_sha256": target.snapshot_sha256,
        "policy_id": POLICY_ID,
        "policy_sha256": policy_sha256,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _reservoir_add(
    samples: dict[str, list[dict[str, object]]],
    seen: Counter[str],
    occurrence: QualityOccurrence,
    rng: random.Random,
    sample_size: int,
) -> None:
    category = occurrence.quality_class
    seen[category] += 1
    row = {
        "quality_class": category,
        "raw_source_span": occurrence.raw_source_span,
        "raw_token": occurrence.raw_token,
        "comparison_form": occurrence.comparison_form,
        "tcp_id": occurrence.tcp_id,
        "year": occurrence.year,
        "locator": occurrence.locator,
        "reason_codes": "|".join(occurrence.reason_codes),
        "frozen_included": occurrence.frozen_included,
    }
    bucket = samples[category]
    if len(bucket) < sample_size:
        bucket.append(row)
    else:
        replacement = rng.randrange(seen[category])
        if replacement < sample_size:
            bucket[replacement] = row


def _type_exclusion_reason(class_values: Mapping[str, int]) -> str:
    active = {name for name, count in class_values.items() if name != ORDINARY and count}
    if not active:
        return "no_classified_frozen_occurrence"
    if active == {LINE_BREAK}:
        return "flagged_only_line_break"
    if active == {ABBREVIATION}:
        return "flagged_only_abbreviation"
    if active == {UNCERTAIN}:
        return "flagged_only_uncertain"
    if active == {OTHER}:
        return "flagged_only_other"
    return "flagged_only_mixed"


def _load_quality_cache(
    target: FrozenEnglishTarget,
    manifest_path: Path,
) -> LoadedQualityTargets:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    def verified(name: str) -> Path:
        item = manifest["outputs"][name]
        path = Path(item["path"])
        if sha256_file(path)[0] != item["sha256"]:
            raise ValueError(f"EEBO quality cache checksum mismatch: {path}")
        return path

    counts_path = verified("quality_counts")
    clean_path = verified("clean_attested_target")
    multidoc_path = verified("clean_multidoc_target")
    with np.load(counts_path, allow_pickle=False) as arrays:
        total_tokens = arrays["total_token_frequency"].copy()
        total_docs = arrays["total_document_frequency"].copy()
        clean_tokens = arrays["clean_token_frequency"].copy()
        clean_docs = arrays["clean_document_frequency"].copy()
        class_counts = {
            category: arrays[f"class_{category}"].copy() for category in QUALITY_CLASSES
        }
    clean = tuple(clean_path.read_text(encoding="utf-8").splitlines())
    multidoc = tuple(multidoc_path.read_text(encoding="utf-8").splitlines())
    if clean != tuple(sorted(clean)) or multidoc != tuple(sorted(multidoc)):
        raise ValueError("EEBO quality targets are not sorted")
    return LoadedQualityTargets(
        manifest_path,
        manifest,
        target,
        clean,
        multidoc,
        total_tokens,
        total_docs,
        clean_tokens,
        clean_docs,
        class_counts,
        verified("type_quality_summary"),
        verified("occurrence_quality"),
        verified("audit_samples"),
    )


def build_eebo_quality_targets(
    *,
    target: FrozenEnglishTarget | None = None,
    policy_path: Path | None = None,
    sample_size: int = 20,
    progress: Callable[[int, int], None] | None = None,
) -> LoadedQualityTargets:
    """Build occurrence-first quality views from cached TCP bytes, offline."""

    frozen = target or load_frozen_english_target()
    policy = policy_path or (
        config.PROJECT_ROOT / "investigations" / "lexical_echoes"
        / "eebo_source_quality_policy_v1.md"
    )
    policy_hash, _ = sha256_file(policy)
    identity = _cache_identity(frozen, policy_hash)
    root = config.CACHE_ROOT / "eebo_quality" / POLICY_ID / f"sha256-{identity}"
    stable_index = config.CACHE_ROOT / "eebo_quality" / "quality_index.json"
    if stable_index.is_file():
        index = json.loads(stable_index.read_text(encoding="utf-8"))
        cached_manifest = Path(index["manifest_path"])
        if index.get("identity") == identity and cached_manifest.is_file():
            return _load_quality_cache(frozen, cached_manifest)

    index_path, archives = _verified_eebo_inputs()
    forms = frozen.comparison_strings
    form_index = {form: index for index, form in enumerate(forms)}
    total_tokens, total_docs = _frozen_type_metadata(frozen)
    clean_tokens = np.zeros(len(forms), dtype=np.int64)
    clean_docs = np.zeros(len(forms), dtype=np.int32)
    class_counts = {
        category: np.zeros(len(forms), dtype=np.int64) for category in QUALITY_CLASSES
    }
    occurrence_counts: Counter[str] = Counter()
    frozen_occurrence_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    codepoint_counts: Counter[str] = Counter()
    sampled_seen: Counter[str] = Counter()
    samples = {category: [] for category in QUALITY_CLASSES}
    rng = random.Random(MASTER_SEED)
    document_count = clean_document_coverage = 0
    occurrence_path = root / "eebo_occurrence_quality.tsv.gz"
    started = time.perf_counter()
    header = (
        "raw_source_span\traw_token\tcomparison_form\ttcp_id\tyear\tlocator\t"
        "quality_class\treason_codes\tfrozen_included\n"
    )
    with _atomic_gzip_text(occurrence_path) as stream:
        stream.write(header.encode("utf-8"))
        buffer: list[str] = []
        documents = _iter_eebo_documents(index_path, archives)
        for document_number, (tcp_id, row, text) in enumerate(documents, start=1):
            document_count += 1
            seen_clean: set[int] = set()
            for element in text.iter():
                tag_counts[_local(element.tag)] += 1
                for chunk in (element.text, element.tail):
                    if chunk:
                        for character in chunk:
                            if character in _AUDITED_CHARACTERS:
                                codepoint_counts[f"U+{ord(character):04X}"] += 1
            for occurrence in iter_eebo_quality_occurrences(
                text, tcp_id=tcp_id, year=row.get("Date", "")
            ):
                occurrence_counts[occurrence.quality_class] += 1
                reason_counts.update(occurrence.reason_codes)
                _reservoir_add(samples, sampled_seen, occurrence, rng, sample_size)
                buffer.append("\t".join((
                    occurrence.raw_source_span,
                    occurrence.raw_token,
                    occurrence.comparison_form,
                    occurrence.tcp_id,
                    occurrence.year,
                    occurrence.locator,
                    occurrence.quality_class,
                    "|".join(occurrence.reason_codes),
                    "1" if occurrence.frozen_included else "0",
                )) + "\n")
                if len(buffer) >= 20_000:
                    stream.write("".join(buffer).encode("utf-8"))
                    buffer.clear()
                if not occurrence.frozen_included:
                    continue
                if not occurrence.comparison_form:
                    continue  # Mirrors the frozen reader's empty-view exclusion.
                position = form_index.get(occurrence.comparison_form)
                if position is None:
                    raise ValueError(
                        f"frozen occurrence missing from target: {occurrence.comparison_form!r}"
                    )
                frozen_occurrence_counts[occurrence.quality_class] += 1
                class_counts[occurrence.quality_class][position] += 1
                if occurrence.quality_class == ORDINARY:
                    clean_tokens[position] += 1
                    seen_clean.add(position)
            if seen_clean:
                clean_document_coverage += 1
                clean_docs[list(seen_clean)] += 1
            if progress is not None:
                progress(document_number, 0)
        if buffer:
            stream.write("".join(buffer).encode("utf-8"))

    classified_totals = sum(class_counts.values(), start=np.zeros(len(forms), dtype=np.int64))
    if not np.array_equal(classified_totals, total_tokens):
        mismatches = int(np.count_nonzero(classified_totals != total_tokens))
        raise RuntimeError(f"quality classifier differs from frozen type counts: {mismatches}")
    clean, multidoc = eligible_quality_targets(forms, clean_tokens, clean_docs)

    clean_path = root / "eebo_clean_attested_v1.txt"
    multidoc_path = root / "eebo_clean_multidoc_v1.txt"
    clean_hash = _atomic_write(clean_path, _target_bytes(clean), immutable=True)
    multidoc_hash = _atomic_write(multidoc_path, _target_bytes(multidoc), immutable=True)
    counts_path = root / "quality_counts.npz"
    counts_hash = _atomic_write(counts_path, _npz_bytes(
        total_token_frequency=total_tokens,
        total_document_frequency=total_docs,
        clean_token_frequency=clean_tokens,
        clean_document_frequency=clean_docs,
        **{f"class_{name}": values for name, values in class_counts.items()},
    ), immutable=True)
    type_rows = []
    exclusion_counts: Counter[str] = Counter()
    for index, form in enumerate(forms):
        values = {name: int(counts[index]) for name, counts in class_counts.items()}
        included_clean = int(clean_tokens[index]) > 0
        included_multidoc = int(clean_docs[index]) >= 2
        exclusion = "" if included_clean else _type_exclusion_reason(values)
        if exclusion:
            exclusion_counts[exclusion] += 1
        type_rows.append({
            "comparison_form": form,
            "total_token_frequency": int(total_tokens[index]),
            "total_document_frequency": int(total_docs[index]),
            "clean_token_frequency": int(clean_tokens[index]),
            "clean_document_frequency": int(clean_docs[index]),
            **{f"{name}_count": values[name] for name in QUALITY_CLASSES if name != ORDINARY},
            "included_clean_attested": included_clean,
            "included_clean_multidoc": included_multidoc,
            "exclusion_reason": exclusion,
        })
    type_summary_path = root / "eebo_type_quality_summary.csv.gz"
    with _atomic_gzip_text(type_summary_path) as stream:
        stream.write(_csv_bytes(type_rows))
    sample_rows = tuple(
        row for category in QUALITY_CLASSES for row in samples[category]
    )
    audit_samples_path = root / "eebo_quality_audit_samples.csv"
    audit_hash = _atomic_write(audit_samples_path, _csv_bytes(sample_rows), immutable=True)
    occurrence_hash, occurrence_size = sha256_file(occurrence_path)
    type_hash, type_size = sha256_file(type_summary_path)
    clean_tokens_represented = int(clean_tokens.sum())
    multidoc_mask = clean_docs >= 2
    category_rows = [
        {"kind": "occurrence_class", "name": name, "count": occurrence_counts[name]}
        for name in QUALITY_CLASSES
    ] + [
        {"kind": "frozen_occurrence_class", "name": name, "count": frozen_occurrence_counts[name]}
        for name in QUALITY_CLASSES
    ] + [
        {"kind": "reason", "name": name, "count": count}
        for name, count in sorted(reason_counts.items())
    ] + [
        {"kind": "markup", "name": name, "count": count}
        for name, count in sorted(tag_counts.items())
    ] + [
        {"kind": "codepoint", "name": name, "count": count}
        for name, count in sorted(codepoint_counts.items())
    ] + [
        {"kind": "type_exclusion", "name": name, "count": count}
        for name, count in sorted(exclusion_counts.items())
    ]
    category_path = root / "eebo_quality_category_summary.csv"
    category_hash = _atomic_write(category_path, _csv_bytes(category_rows), immutable=True)
    cache_manifest = {
        "schema_version": 1,
        "policy_id": POLICY_ID,
        "policy_path": str(policy),
        "policy_sha256": policy_hash,
        "classifier_version": CLASSIFIER_VERSION,
        "identity": identity,
        "frozen_target": {
            "snapshot_sha256": frozen.snapshot_sha256,
            "comparison_view_id": frozen.view_id,
            "comparison_view_version": frozen.view_version,
            "unique_forms": len(forms),
            "tokens": int(total_tokens.sum()),
            "documents": document_count,
        },
        "targets": {
            FULL_TARGET_ID: {
                "unique_forms": len(forms),
                "sha256": hashlib.sha256(_target_bytes(forms)).hexdigest(),
            },
            CLEAN_TARGET_ID: {
                "unique_forms": len(clean), "sha256": clean_hash,
                "tokens_represented": clean_tokens_represented,
                "documents_represented": clean_document_coverage,
            },
            MULTIDOC_TARGET_ID: {
                "unique_forms": len(multidoc), "sha256": multidoc_hash,
                "tokens_represented": int(clean_tokens[multidoc_mask].sum()),
                "documents_represented": None,
            },
        },
        "counts": {
            "occurrence_classes": dict(sorted(occurrence_counts.items())),
            "frozen_occurrence_classes": dict(sorted(frozen_occurrence_counts.items())),
            "reason_codes": dict(sorted(reason_counts.items())),
            "type_exclusions": dict(sorted(exclusion_counts.items())),
            "clean_single_document_types": int(np.count_nonzero(clean_docs == 1)),
        },
        "runtime_seconds": time.perf_counter() - started,
        "outputs": {
            "occurrence_quality": {
                "path": str(occurrence_path), "sha256": occurrence_hash,
                "byte_size": occurrence_size,
            },
            "type_quality_summary": {
                "path": str(type_summary_path), "sha256": type_hash,
                "byte_size": type_size,
            },
            "quality_counts": {"path": str(counts_path), "sha256": counts_hash},
            "category_summary": {"path": str(category_path), "sha256": category_hash},
            "audit_samples": {"path": str(audit_samples_path), "sha256": audit_hash},
            "clean_attested_target": {"path": str(clean_path), "sha256": clean_hash},
            "clean_multidoc_target": {"path": str(multidoc_path), "sha256": multidoc_hash},
        },
    }
    cache_manifest_path = root / "eebo_quality_manifest.json"
    cache_manifest_hash = _atomic_write(
        cache_manifest_path, manifest_bytes(cache_manifest), immutable=True
    )
    _atomic_write(stable_index, manifest_bytes({
        "identity": identity,
        "manifest_path": str(cache_manifest_path),
        "manifest_sha256": cache_manifest_hash,
    }))
    return _load_quality_cache(frozen, cache_manifest_path)


def paired_target_change_rows(
    full_real: np.ndarray,
    restricted_real: np.ndarray,
    full_null: np.ndarray,
    restricted_null: np.ndarray,
    *,
    change_id: str,
) -> tuple[tuple[dict[str, object], ...], tuple[dict[str, object], ...]]:
    """Return paired replicate changes plus corrected empirical calibration."""

    if full_real.shape != restricted_real.shape or full_null.shape != restricted_null.shape:
        raise ValueError("paired target arrays must have identical shapes")
    if full_null.ndim != 2 or full_null.shape[1] != full_real.size:
        raise ValueError("paired null matrices must align with real slots")
    real_mean = float(np.mean(full_real) - np.mean(restricted_real))
    null_mean = np.mean(full_null, axis=1) - np.mean(restricted_null, axis=1)
    real_count = int(
        np.count_nonzero(full_real >= 0.80)
        - np.count_nonzero(restricted_real >= 0.80)
    )
    null_count = (
        np.count_nonzero(full_null >= 0.80, axis=1)
        - np.count_nonzero(restricted_null >= 0.80, axis=1)
    )
    replicate_rows = tuple(
        {
            "change_id": change_id,
            "replicate_index": index,
            "delta_mean_best_similarity": float(mean),
            "delta_count_ge_0_80": int(count),
        }
        for index, (mean, count) in enumerate(zip(null_mean, null_count, strict=True))
    )

    def summary(statistic: str, real: float, null: np.ndarray) -> dict[str, object]:
        return {
            "target_id": change_id,
            "statistic": statistic,
            "inference_role": "paired_secondary_sensitivity",
            "real_value": real,
            "null_mean": float(np.mean(null)),
            "null_median": float(np.median(null)),
            "null_standard_deviation": float(np.std(null)),
            "null_percentile_2_5": float(np.percentile(null, 2.5)),
            "null_percentile_97_5": float(np.percentile(null, 97.5)),
            "empirical_probability": float((1 + np.count_nonzero(null >= real)) / (1 + len(null))),
        }

    return replicate_rows, (
        summary("delta_mean_best_similarity", real_mean, null_mean),
        summary("delta_count_ge_0_80", real_count, null_count),
    )


def _quality_state(quality: LoadedQualityTargets, form: str) -> dict[str, object]:
    index = bisect.bisect_left(quality.full.comparison_strings, form)
    if (
        index >= len(quality.full.comparison_strings)
        or quality.full.comparison_strings[index] != form
    ):
        raise KeyError(form)
    clean_tokens = int(quality.clean_token_frequency[index])
    clean_documents = int(quality.clean_document_frequency[index])
    counts = {name: int(values[index]) for name, values in quality.class_counts.items()}
    if clean_documents >= 2:
        category = "multi_document_clean"
    elif clean_tokens:
        category = "cleanly_attested_single_document"
    else:
        category = _type_exclusion_reason(counts)
    return {
        "source_quality_category": category,
        "total_token_frequency": int(quality.total_token_frequency[index]),
        "total_document_frequency": int(quality.total_document_frequency[index]),
        "clean_token_frequency": clean_tokens,
        "clean_document_frequency": clean_documents,
        **{f"{name}_count": counts[name] for name in QUALITY_CLASSES if name != ORDINARY},
    }


def _calibration_for_target(
    target_id: str,
    real_scores: np.ndarray,
    lengths: np.ndarray,
    maxima: np.ndarray,
) -> tuple[dict[str, object], ...]:
    real = sensitivity_statistics(real_scores, lengths)
    null = tuple(sensitivity_statistics(row, lengths) for row in maxima)
    rows = calibration_rows(SECOND_ORDER_MODEL_ID, real, null)
    wanted = set(PRIMARY_STATISTICS) | set(SECONDARY_STATISTICS)
    return tuple({
        "target_id": target_id,
        "inference_role": (
            "primary" if row["statistic"] in PRIMARY_STATISTICS
            else "secondary_sensitivity_diagnostic"
        ),
        **row,
    } for row in rows if row["statistic"] in wanted)


def target_document_coverage(
    occurrence_path: Path,
    allowed_forms: Sequence[str],
) -> int:
    allowed = frozenset(allowed_forms)
    documents: set[str] = set()
    with gzip.open(occurrence_path, "rt", encoding="utf-8") as stream:
        next(stream)
        for line in stream:
            fields = line.rstrip("\n").split("\t")
            if (
                len(fields) == 9
                and fields[8] == "1"
                and fields[6] == ORDINARY
                and fields[2] in allowed
            ):
                documents.add(fields[3])
    return len(documents)


def _source_document_coverage(allowed_forms: Sequence[str]) -> int:
    """Count covered TCP documents, stopping after the first eligible token."""

    allowed = frozenset(allowed_forms)
    index_path, archives = _verified_eebo_inputs()
    covered = 0
    for tcp_id, row, text in _iter_eebo_documents(index_path, archives):
        if any(
            occurrence.frozen_included
            and occurrence.quality_class == ORDINARY
            and occurrence.comparison_form in allowed
            for occurrence in iter_eebo_quality_occurrences(
                text, tcp_id=tcp_id, year=row.get("Date", "")
            )
        ):
            covered += 1
    return covered


def _full_run_rows(path: Path) -> tuple[dict[str, str], ...]:
    with path.open(encoding="utf-8", newline="") as stream:
        return tuple(csv.DictReader(stream))


def _quality_run_identity(
    quality: LoadedQualityTargets,
    english_null_hash: str,
    canonical_hash: str,
) -> str:
    payload = {
        "canonical_sha256": canonical_hash,
        "classifier_version": CLASSIFIER_VERSION,
        "english_null_manifest_sha256": english_null_hash,
        "generator_version": GENERATOR_VERSION,
        "metric_version": METRIC_VERSION,
        "policy_sha256": quality.cache_manifest["policy_sha256"],
        "quality_cache_identity": quality.cache_manifest["identity"],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def run_source_quality_sensitivity(
    canonical: CanonicalPopulation,
    quality: LoadedQualityTargets,
    *,
    output_directory: Path | None = None,
    cache_root: Path | None = None,
    workers: int = -1,
    batch_size: int = 128,
    timestamp: str | None = None,
    git_commit: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> SourceQualityArtifacts:
    """Rescore fixed real/null lexicons against two prospective quality targets."""

    if canonical.snapshot is None:
        raise ValueError("content-addressed canonical snapshot is required")
    frozen_run = load_english_null_run()
    frozen_manifest_hash, _ = sha256_file(frozen_run.manifest_path)
    manifest = frozen_run.manifest
    if (
        manifest["master_seed"] != MASTER_SEED
        or manifest["generator"]["model_id"] != SECOND_ORDER_MODEL_ID
        or manifest["generator"]["version"] != GENERATOR_VERSION
        or manifest["english_target"]["snapshot_sha256"] != quality.full.snapshot_sha256
    ):
        raise ValueError("notebook-05 null provenance differs from quality sensitivity")

    canonical_forms = tuple(
        str(casefold_view(entry.canonical_form).value) for entry in canonical.entries
    )
    lengths = np.asarray(tuple(map(len, canonical_forms)), dtype=np.int16)
    if not np.array_equal(lengths, frozen_run.word_lengths):
        raise ValueError("canonical slots differ from notebook-05 maxima")
    with np.load(frozen_run.maxima_path, allow_pickle=False) as arrays:
        expected_seeds = arrays["child_seeds"].copy()
        expected_rejections = arrays["collision_rejections"].copy()

    model = fit_second_order_markov(canonical_forms)
    generation_started = time.perf_counter()
    generated = tuple(
        generate_second_order_markov(
            canonical_forms, model, replicate_index, master_seed=MASTER_SEED
        )
        for replicate_index in range(int(manifest["replicate_count"]))
    )
    actual_seeds = np.asarray([item.child_seed for item in generated], dtype=np.uint64)
    actual_rejections = np.asarray(
        [item.collision_rejections for item in generated], dtype=np.int32
    )
    if not (
        np.array_equal(actual_seeds, expected_seeds)
        and np.array_equal(actual_rejections, expected_rejections)
    ):
        raise RuntimeError("regenerated lexicons differ from notebook-05 provenance")
    generation_seconds = time.perf_counter() - generation_started
    unique_forms = tuple(sorted({form for item in generated for form in item.forms}))
    if progress:
        progress(f"regenerated {len(generated)} notebook-05 null lexicons")

    target_results: dict[str, tuple[ExactSearchResult, np.ndarray, float]] = {}
    for target_id, strings in (
        (CLEAN_TARGET_ID, quality.clean_attested),
        (MULTIDOC_TARGET_ID, quality.clean_multidoc),
    ):
        started = time.perf_counter()
        index = build_exact_search_index(strings)
        real = exact_nearest_english(
            canonical_forms, index, workers=workers, batch_size=batch_size
        )
        synthetic = exact_nearest_english(
            unique_forms, index, workers=workers, batch_size=batch_size
        )
        score_by_form = dict(zip(unique_forms, synthetic.best_similarity, strict=True))
        maxima = np.asarray([
            [score_by_form[form] for form in lexicon.forms] for lexicon in generated
        ], dtype=np.float64)
        target_results[target_id] = (real, maxima, time.perf_counter() - started)
        if progress:
            progress(f"scored {target_id}")

    clean_real, clean_maxima, clean_seconds = target_results[CLEAN_TARGET_ID]
    multidoc_real, multidoc_maxima, multidoc_seconds = target_results[MULTIDOC_TARGET_ID]
    full_maxima = frozen_run.maxima
    full_candidate_rows = _full_run_rows(frozen_run.candidate_calibration_path)
    full_by_form = {row["canonical_form"].casefold(): row for row in full_candidate_rows}
    full_real = np.asarray(
        [float(full_by_form[form]["best_edit_similarity"]) for form in canonical_forms]
    )

    global_rows: list[dict[str, object]] = []
    for row in _full_run_rows(frozen_run.global_summary_path):
        if row["statistic"] in set(PRIMARY_STATISTICS) | set(SECONDARY_STATISTICS):
            global_rows.append({
                "target_id": FULL_TARGET_ID,
                "inference_role": (
                    "primary" if row["statistic"] in PRIMARY_STATISTICS
                    else "secondary_sensitivity_diagnostic"
                ),
                **row,
            })
    global_rows.extend(_calibration_for_target(
        CLEAN_TARGET_ID, clean_real.best_similarity, lengths, clean_maxima
    ))
    global_rows.extend(_calibration_for_target(
        MULTIDOC_TARGET_ID, multidoc_real.best_similarity, lengths, multidoc_maxima
    ))

    paired_rows_1, paired_summary_1 = paired_target_change_rows(
        full_real, clean_real.best_similarity, full_maxima, clean_maxima,
        change_id=f"{FULL_TARGET_ID}_to_{CLEAN_TARGET_ID}",
    )
    paired_rows_2, paired_summary_2 = paired_target_change_rows(
        clean_real.best_similarity, multidoc_real.best_similarity,
        clean_maxima, multidoc_maxima,
        change_id=f"{CLEAN_TARGET_ID}_to_{MULTIDOC_TARGET_ID}",
    )
    global_rows.extend(paired_summary_1)
    global_rows.extend(paired_summary_2)

    selected_forms = {
        quality.clean_attested[int(value)] for value in clean_real.best_target_index
    } | {
        quality.clean_multidoc[int(value)] for value in multidoc_real.best_target_index
    } | {"purg", "purge", "londo", "madrid", "nazareth", "artabas", "christens", "luciferian"}
    records = load_selected_target_records(quality.full, tuple(selected_forms))
    clean_tails = model_tail_probabilities(
        clean_real.best_similarity, lengths, clean_maxima, slot_specific=False
    )
    clean_fwer = same_length_fwer_probabilities(
        clean_real.best_similarity, lengths, clean_maxima
    )
    multi_tails = model_tail_probabilities(
        multidoc_real.best_similarity, lengths, multidoc_maxima, slot_specific=False
    )
    multi_fwer = same_length_fwer_probabilities(
        multidoc_real.best_similarity, lengths, multidoc_maxima
    )
    candidate_rows = []
    for slot, (entry, form) in enumerate(zip(canonical.entries, canonical_forms, strict=True)):
        base = full_by_form[form]
        clean_form = quality.clean_attested[int(clean_real.best_target_index[slot])]
        multi_form = quality.clean_multidoc[int(multidoc_real.best_target_index[slot])]
        full_form = base["best_english_form"]
        candidate_rows.append({
            "candidate_id": base["candidate_id"],
            "canonical_id": entry.canonical_id,
            "canonical_form": entry.canonical_form,
            "enochian_gloss_display": base["enochian_gloss_display"],
            "word_length": len(form),
            "status": (
                "observed_before_source_quality_sensitivity"
                if entry.canonical_form.upper() in FROZEN_CANDIDATES
                else "calibrated_after_frozen_source_quality_policy"
            ),
            "full_best_form": full_form,
            "full_best_similarity": float(base["best_edit_similarity"]),
            "full_exact": base["exact_match"],
            "full_length_tail_probability": float(base["length_conditioned_tail_probability"]),
            "full_same_length_fwer_probability": float(base["same_length_fwer_probability"]),
            **{f"full_{key}": value for key, value in _quality_state(quality, full_form).items()},
            "clean_best_form": clean_form,
            "clean_best_similarity": float(clean_real.best_similarity[slot]),
            "clean_exact": float(clean_real.best_similarity[slot]) == 1.0,
            "clean_length_tail_probability": float(clean_tails[slot]),
            "clean_same_length_fwer_probability": float(clean_fwer[slot]),
            **{
                f"clean_{key}": value
                for key, value in _quality_state(quality, clean_form).items()
            },
            "clean_source_context": (records[clean_form]["contexts"] or [None])[0],
            "clean_source_locators_json": json.dumps(records[clean_form]["locators"]),
            "multidoc_best_form": multi_form,
            "multidoc_best_similarity": float(multidoc_real.best_similarity[slot]),
            "multidoc_exact": float(multidoc_real.best_similarity[slot]) == 1.0,
            "multidoc_length_tail_probability": float(multi_tails[slot]),
            "multidoc_same_length_fwer_probability": float(multi_fwer[slot]),
            **{
                f"multidoc_{key}": value
                for key, value in _quality_state(quality, multi_form).items()
            },
            "multidoc_source_context": (records[multi_form]["contexts"] or [None])[0],
            "multidoc_source_locators_json": json.dumps(records[multi_form]["locators"]),
            "annotation_status": "",
            "candidate_class": "",
            "transmission_family_id": "",
            "notes": "",
        })

    length_rows = tuple(
        {"target_id": target_id, **row}
        for target_id, real, maxima in (
            (FULL_TARGET_ID, full_real, full_maxima),
            (CLEAN_TARGET_ID, clean_real.best_similarity, clean_maxima),
            (MULTIDOC_TARGET_ID, multidoc_real.best_similarity, multidoc_maxima),
        )
        for row in length_sensitivity_rows(target_id, real, lengths, maxima)
    )
    output = output_directory or config.RUNS_ROOT / EXPERIMENT_ID
    identity = _quality_run_identity(
        quality, frozen_manifest_hash, canonical.snapshot.sha256
    )
    cache = (cache_root or config.CACHE_ROOT / "nulls") / EXPERIMENT_ID / f"sha256-{identity}"
    clean_maxima_path = cache / "clean_attested_maxima.npz"
    multidoc_maxima_path = cache / "clean_multidoc_maxima.npz"
    clean_maxima_hash = _atomic_write(clean_maxima_path, _npz_bytes(
        best_similarity=clean_maxima, word_lengths=lengths,
        child_seeds=expected_seeds, collision_rejections=expected_rejections,
    ), immutable=True)
    multidoc_maxima_hash = _atomic_write(multidoc_maxima_path, _npz_bytes(
        best_similarity=multidoc_maxima, word_lengths=lengths,
        child_seeds=expected_seeds, collision_rejections=expected_rejections,
    ), immutable=True)
    type_summary_path = output / "eebo_type_quality_summary.csv.gz"
    category_summary_path = output / "eebo_quality_category_summary.csv"
    type_bytes = quality.type_summary_path.read_bytes()
    category_bytes = Path(
        quality.cache_manifest["outputs"]["category_summary"]["path"]
    ).read_bytes()
    output_hashes = {
        "type_summary": _atomic_write(type_summary_path, type_bytes),
        "category_summary": _atomic_write(category_summary_path, category_bytes),
        "global": _atomic_write(
            output / "source_quality_global_summary.csv", _csv_bytes(global_rows)
        ),
        "candidates": _atomic_write(
            output / "source_quality_candidate_calibration.csv",
            _csv_bytes(candidate_rows),
        ),
        "paired": _atomic_write(
            output / "source_quality_paired_deltas.csv",
            _csv_bytes((*paired_rows_1, *paired_rows_2)),
        ),
        "length": _atomic_write(
            output / "source_quality_length_summary.csv", _csv_bytes(length_rows)
        ),
    }
    target_manifest = json.loads(json.dumps(quality.cache_manifest["targets"]))
    clean_mask = quality.clean_token_frequency > 0
    multidoc_mask = quality.clean_document_frequency >= 2
    target_manifest[FULL_TARGET_ID]["total_tokens_represented"] = int(
        quality.total_token_frequency.sum()
    )
    target_manifest[FULL_TARGET_ID]["documents_represented"] = int(
        quality.cache_manifest["frozen_target"]["documents"]
    )
    target_manifest[CLEAN_TARGET_ID].update({
        "total_tokens_represented": int(quality.total_token_frequency[clean_mask].sum()),
        "ordinary_tokens_represented": int(quality.clean_token_frequency[clean_mask].sum()),
    })
    target_manifest[MULTIDOC_TARGET_ID].update({
        "total_tokens_represented": int(quality.total_token_frequency[multidoc_mask].sum()),
        "ordinary_tokens_represented": int(quality.clean_token_frequency[multidoc_mask].sum()),
    })
    if target_manifest[MULTIDOC_TARGET_ID]["documents_represented"] is None:
        target_manifest[MULTIDOC_TARGET_ID]["documents_represented"] = (
            _source_document_coverage(quality.clean_multidoc)
        )
    performance = {
        "null_regeneration_seconds": generation_seconds,
        "unique_synthetic_forms": len(unique_forms),
        "clean_attested_scoring_seconds": clean_seconds,
        "clean_multidoc_scoring_seconds": multidoc_seconds,
        "total_runtime_seconds_excluding_quality_target_build": (
            generation_seconds + clean_seconds + multidoc_seconds
        ),
        "workers": workers if workers != -1 else os.cpu_count(),
        "batch_size": batch_size,
    }
    run_manifest: dict[str, object] = {
        "schema_version": 1,
        "experiment": EXPERIMENT_ID,
        "methodological_status": "prospective_source_quality_sensitivity_canonical_only",
        "generated_at": timestamp or datetime.now(UTC).isoformat(),
        "git_commit": git_commit or _git_commit(),
        "quality_policy": {
            "id": POLICY_ID,
            "path": quality.cache_manifest["policy_path"],
            "sha256": quality.cache_manifest["policy_sha256"],
            "classifier_version": CLASSIFIER_VERSION,
            "frozen_before_scoring": True,
            "cache_manifest_path": str(quality.cache_manifest_path),
        },
        "frozen_inputs": {
            "canonical_snapshot_sha256": canonical.snapshot.sha256,
            "milestone3_english_snapshot_sha256": quality.full.snapshot_sha256,
            "milestone3_manifest_sha256": quality.full.multisource_manifest_sha256,
            "notebook05_manifest_path": str(frozen_run.manifest_path),
            "notebook05_manifest_sha256": frozen_manifest_hash,
        },
        "targets": target_manifest,
        "generator": {
            "model_id": SECOND_ORDER_MODEL_ID,
            "version": GENERATOR_VERSION,
            "master_seed": MASTER_SEED,
            "replicate_indices": [0, len(generated) - 1],
            "replicate_count": len(generated),
            "identical_to_notebook05": True,
            "child_seeds_verified": True,
            "collision_rejections_verified": True,
        },
        "search": {
            "metric": "normalized_levenshtein_similarity",
            "metric_version": METRIC_VERSION,
            "comparison_view_id": LATIN_VIEW_ID,
            "comparison_view_version": LATIN_VIEW_VERSION,
            "enochian_view_id": "casefold",
            "enochian_view_version": VIEW_VERSION,
            "implementation": (
                "RapidFuzz exact distance cdist; exact length upper-bound pruning; "
                "cross-replicate query deduplication"
            ),
        },
        "primary_statistics": list(PRIMARY_STATISTICS),
        "secondary_statistics": list(SECONDARY_STATISTICS),
        "global_calibration": global_rows,
        "paired_calibration": [*paired_summary_1, *paired_summary_2],
        "structural_validation": {
            "word_count": len(canonical_forms),
            "length_multiset_identical": True,
            "within_replicate_unique": True,
            "model": structural_diagnostics(canonical_forms, generated[0].forms),
            "external_information_used_in_generation": False,
        },
        "performance": performance,
        "outputs": {
            "type_quality_summary": {
                "path": str(type_summary_path),
                "sha256": output_hashes["type_summary"],
            },
            "quality_category_summary": {
                "path": str(category_summary_path),
                "sha256": output_hashes["category_summary"],
            },
            "global_summary": {
                "path": str(output / "source_quality_global_summary.csv"),
                "sha256": output_hashes["global"],
            },
            "candidate_calibration": {
                "path": str(output / "source_quality_candidate_calibration.csv"),
                "sha256": output_hashes["candidates"],
            },
            "paired_deltas": {
                "path": str(output / "source_quality_paired_deltas.csv"),
                "sha256": output_hashes["paired"],
            },
            "length_summary": {
                "path": str(output / "source_quality_length_summary.csv"),
                "sha256": output_hashes["length"],
            },
            "clean_attested_maxima": {
                "path": str(clean_maxima_path), "sha256": clean_maxima_hash,
                "shape": list(clean_maxima.shape),
            },
            "clean_multidoc_maxima": {
                "path": str(multidoc_maxima_path), "sha256": multidoc_maxima_hash,
                "shape": list(multidoc_maxima.shape),
            },
            "clean_attested_target": quality.cache_manifest["outputs"]["clean_attested_target"],
            "clean_multidoc_target": quality.cache_manifest["outputs"]["clean_multidoc_target"],
            "audit_samples": quality.cache_manifest["outputs"]["audit_samples"],
            "occurrence_quality": quality.cache_manifest["outputs"]["occurrence_quality"],
        },
    }
    manifest_path = output / "eebo_quality_manifest.json"
    run_hash = _atomic_write(manifest_path, manifest_bytes(run_manifest))
    return SourceQualityArtifacts(
        manifest_path,
        type_summary_path,
        category_summary_path,
        output / "source_quality_global_summary.csv",
        output / "source_quality_candidate_calibration.csv",
        output / "source_quality_paired_deltas.csv",
        output / "source_quality_length_summary.csv",
        clean_maxima_path,
        multidoc_maxima_path,
        run_hash,
        run_manifest,
    )


def run_default_source_quality_sensitivity(**kwargs: object) -> SourceQualityArtifacts:
    return run_source_quality_sensitivity(
        create_canonical_snapshot(), build_eebo_quality_targets(), **kwargs
    )


def load_source_quality_run(
    manifest_path: Path | None = None,
) -> LoadedSourceQualityRun:
    path = manifest_path or config.RUNS_ROOT / EXPERIMENT_ID / "eebo_quality_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("experiment") != EXPERIMENT_ID:
        raise ValueError(f"unexpected source-quality manifest: {path}")

    def verified(name: str) -> Path:
        item = manifest["outputs"][name]
        output = Path(item["path"])
        if sha256_file(output)[0] != item["sha256"]:
            raise ValueError(f"source-quality output checksum mismatch: {output}")
        return output

    return LoadedSourceQualityRun(
        path,
        manifest,
        verified("type_quality_summary"),
        verified("quality_category_summary"),
        verified("global_summary"),
        verified("candidate_calibration"),
        verified("paired_deltas"),
        verified("length_summary"),
        verified("clean_attested_maxima"),
        verified("clean_multidoc_maxima"),
    )


__all__ = [
    "ABBREVIATION", "CLASSIFIER_VERSION", "CLEAN_TARGET_ID", "EXPERIMENT_ID",
    "FROZEN_CANDIDATES", "FULL_TARGET_ID", "LINE_BREAK", "LoadedQualityTargets",
    "LoadedSourceQualityRun",
    "MULTIDOC_TARGET_ID", "ORDINARY", "OTHER", "POLICY_ID", "PRIMARY_STATISTICS",
    "QualityOccurrence", "SECONDARY_STATISTICS", "SourceQualityArtifacts", "UNCERTAIN",
    "build_eebo_quality_targets", "classify_eebo_text", "eligible_quality_targets",
    "iter_eebo_quality_occurrences", "paired_target_change_rows",
    "load_source_quality_run", "run_default_source_quality_sensitivity",
    "run_source_quality_sensitivity", "target_document_coverage",
]
