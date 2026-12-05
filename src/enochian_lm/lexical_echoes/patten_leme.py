"""Read and reconcile the checksum-locked LEME Patten plain text."""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import tempfile
import unicodedata
from bisect import bisect_right
from dataclasses import asdict, dataclass
from pathlib import Path

from .acquisition import verify_cached_artifact
from .config import artifact_cache_path, reconciliation_report_path
from .models import DigitalArtifact, HistoricalSource, RawSourceEntry
from .patten_tei import parse_patten_tei


RECONCILIATION_VERSION = "1"
EXPECTED_STC_ID = "19476"
EXPECTED_LEME_VERSION = "1.0 (2019)"


class PattenLEMEError(RuntimeError):
    """The text does not satisfy the observed Patten LEME contract."""


@dataclass(frozen=True, slots=True)
class LEMERawGroup:
    source_order: int
    structural_locator: str
    label: str | None
    boundary_method: str
    raw_group_text: str


@dataclass(frozen=True, slots=True)
class LEMERawEntry:
    source_order: int
    group_order: int
    group_entry_order: int
    structural_locator: str
    raw_headword: str
    raw_entry_text: str


@dataclass(frozen=True, slots=True)
class PattenLEMEResult:
    stc_id: str
    version: str
    groups: tuple[LEMERawGroup, ...]
    entries: tuple[LEMERawEntry, ...]
    header_text: str
    trailer_text: str


@dataclass(frozen=True, slots=True)
class ReconciliationRow:
    tcp_source_orders: tuple[int, ...]
    tcp_locators: tuple[str, ...]
    tcp_raw_heads: tuple[str | None, ...]
    leme_source_orders: tuple[int, ...]
    leme_locators: tuple[str, ...]
    leme_raw_heads: tuple[str, ...]
    status: str
    method: str
    cause: str | None
    notes: str


@dataclass(frozen=True, slots=True)
class ReconciliationSummary:
    tcp_groups: int
    leme_groups: int
    tcp_entries: int
    leme_entries: int
    exact_matches: int
    non_exact_matches: int
    tcp_only_items: int
    leme_only_items: int
    ambiguous_items: int
    segmentation_discrepancies: int
    missing_or_present_discrepancies: int
    unresolved_discrepancies: int


@dataclass(frozen=True, slots=True)
class PattenReconciliation:
    reconciliation_version: str
    source_id: str
    tcp_artifact_id: str
    tcp_sha256: str
    leme_artifact_id: str
    leme_sha256: str
    summary: ReconciliationSummary
    rows: tuple[ReconciliationRow, ...]


@dataclass(frozen=True, slots=True)
class ReconciliationArtifact:
    path: Path
    sha256: str
    byte_size: int
    reconciliation: PattenReconciliation


def patten_leme_explanation(entry: LEMERawEntry) -> str | None:
    """Return LEME's source text after its reconstructed form boundary."""

    if not entry.raw_entry_text.startswith(entry.raw_headword):
        raise PattenLEMEError(
            f"LEME entry text does not begin with its head at {entry.structural_locator}"
        )
    explanation = entry.raw_entry_text[len(entry.raw_headword) :].strip()
    return explanation or None


# These are the first tokens of LEME's <xpln> elements in the archived Patten
# v1 XML. They locate the form/xpln boundary that the plain-text export omits.
_EXPLANATION_MARKERS = tuple(
    sorted(
        {
            "---", "Aduena.", "Aegypt.", "Aegyptiac.", "Afric.", "All",
            "Also", "Also.", "Ampta.", "Arab.", "Arq.", "Arqu.", "Arque.",
            "Arquer.", "As", "Bodin.", "Called", "Chald.", "Chaldaic.",
            "D.", "De", "Dexter:", "Dicens.", "Dub.", "Dubium", "Ex",
            "Excelsum.", "Expellens.", "Frater", "Geaec.", "Græ.", "Græc",
            "Græc.", "Græcia:", "H.", "Hbr.", "He.", "He..", "Heb", "Heb,",
            "Heb.", "Hebr.", "Hebrae.", "Hebraea", "Hebraica", "Hebraicum.",
            "Hebraicè.", "Hebrosyr.", "Hebræ.", "Heh.", "Heque.", "Her.",
            "Htb.", "Hèb.", "Ierobeseth.", "Illuminatrix", "Imperantes.",
            "Is", "Lat.", "Latin.", "Look", "Looke", "Mensura", "Pacificus:",
            "Per", "Persic.", "Phaenic.", "Phoec.", "Plurally", "Plurally.",
            "Pontic.", "Princeps", "Punic.", "Rex", "Scilicet,", "Seditiosus.",
            "See", "Siccitas", "Signum", "Steph.", "Stephe.", "Syb.", "Syr.",
            "Syrhaeb.", "Syriac.", "Syriacè.", "Syro", "Terebinthus.", "The",
            "Though", "Vallis.", "Verius", "Visio.", "Voluntarius", "Xim",
            "Xim.", "Ximen", "Ximen.", "myr.", "Æthiopicè.",
        },
        key=len,
        reverse=True,
    )
)
_GROUP_HEADING = re.compile(r"(?:[A-Z] ?[a-z]{1,2}|Of and Oph|Si\. and Sy)\.")
_PARAGRAPH_BREAK = re.compile(r"\r?\n(?:[ \t]*\r?\n)+")
_PLUS_BREAK = re.compile(r"\r?\n\+\r?\n")
_HEAD_OVERRIDES = (
    "Helchia. Helchias. Hechelias. Heb.",
    "Heles. Steph. Heres.",
    "Hierobaal. Ierobeseth.",
)
_SILENT_GROUPS = {"ELIZABETH.": "Eliz", "Ellasar.": "Ell"}
_PAGE_BREAK_HEAD_EXCEPTIONS = {"Eluzai.", "Esai.", "Mathabeel.", "Sare."}
_ALLOWED_HEAD_PUNCTUATION = frozenset(" .,-:&1")


def _compact(text: str) -> str:
    return " ".join(text.split())


def _paragraphs(text: str, start: int, end: int):
    """Yield exact source spans plus their preceding paragraph separator."""

    body = text[start:end]
    position = 0
    separator = ""
    for match in _PARAGRAPH_BREAK.finditer(body):
        chunk = body[position : match.start()]
        if chunk:
            offset = start + position
            plus = _PLUS_BREAK.search(chunk)
            if plus:
                before = chunk[: plus.start()]
                after = chunk[plus.end() :]
                if before:
                    yield offset, before, separator
                if after:
                    yield offset + plus.end(), after, plus.group()
            else:
                yield offset, chunk, separator
        separator = match.group()
        position = match.end()
    if body[position:]:
        yield start + position, body[position:], separator


def _headword(paragraph: str) -> str | None:
    one_line = _compact(paragraph)
    for headword in _HEAD_OVERRIDES:
        if one_line.startswith(headword + " "):
            return paragraph[: len(paragraph) - len(paragraph.lstrip(" \t"))] + headword

    candidates: list[tuple[int, str]] = []
    for marker in _EXPLANATION_MARKERS:
        pattern = rf"(?<!\S){re.escape(marker)}(?=\s|$)"
        for match in re.finditer(pattern, one_line[:181]):
            headword = one_line[: match.start()].rstrip()
            if not headword or len(headword) > 60:
                continue
            if any(
                not (character.isalpha() or character in _ALLOWED_HEAD_PUNCTUATION)
                for character in headword
            ):
                continue
            if marker == "---" and headword[-1] not in ".:,":
                continue
            candidates.append((match.start(), headword))
    if not candidates:
        return None
    headword = min(candidates)[1]
    return paragraph[: len(paragraph) - len(paragraph.lstrip(" \t"))] + headword


def _letters(text: str) -> str:
    return "".join(character for character in text.casefold() if character.isalpha())


def _group_prefixes(label: str) -> tuple[str, ...]:
    compact = _letters(label)
    if compact == "caa":
        return ("ca",)
    if compact == "ofandoph":
        return ("of", "oph")
    if compact == "siandsy":
        return ("si", "sy")
    return (compact,)


def parse_patten_leme(path: Path) -> PattenLEMEResult:
    """Reconstruct Patten groups and entries from LEME's v1 plain-text export."""

    try:
        with path.open(encoding="utf-8", newline="") as stream:
            text = stream.read()
    except UnicodeDecodeError as error:
        raise PattenLEMEError(f"LEME Patten text is not UTF-8: {path}") from error
    signature = _compact(text[:500])
    if "s t c 1 9 4 7 6" not in signature:
        raise PattenLEMEError("LEME Patten text is missing STC 19476 identification")
    if "v e r . 1 . 0 ( 2 0 1 9 )" not in signature:
        raise PattenLEMEError("LEME Patten text is not the expected version 1.0 (2019)")

    title = "The Calender of Scripture."
    title_position = text.rfind(title)
    body_start = text.find("Aa.", title_position + len(title))
    body_end = text.rfind("Per Summum, Solum")
    if title_position < 0 or body_start < 0 or body_end <= body_start:
        raise PattenLEMEError("LEME Patten text is missing the observed lexical body")

    group_builders: list[dict[str, object]] = []
    entry_builders: list[dict[str, object]] = []
    current_label: str | None = None
    current_group_order = 0
    group_entry_order = 0

    for offset, paragraph, separator in _paragraphs(text, body_start, body_end):
        one_line = _compact(paragraph)
        if _GROUP_HEADING.fullmatch(one_line):
            current_group_order += 1
            group_entry_order = 0
            current_label = one_line
            group_builders.append(
                {
                    "source_order": current_group_order,
                    "label": current_label,
                    "boundary_method": "alpha_heading",
                    "start": offset,
                }
            )
            continue

        headword = _headword(paragraph)
        if headword is None:
            continue
        if headword not in _SILENT_GROUPS:
            first = headword.lstrip()[0]
            if (
                not first.isupper()
                and not unicodedata.name(first, "").startswith("GREEK")
                and headword != "banar. Iebar."
            ):
                continue
            separator_lines = len(re.findall(r"\r?\n", separator))
            if (
                separator_lines > 2
                and current_label is not None
                and not any(
                    _letters(headword).startswith(prefix)
                    for prefix in _group_prefixes(current_label)
                )
                and headword not in _PAGE_BREAK_HEAD_EXCEPTIONS
            ):
                continue
        else:
            current_group_order += 1
            group_entry_order = 0
            current_label = _SILENT_GROUPS[headword]
            group_builders.append(
                {
                    "source_order": current_group_order,
                    "label": None,
                    "boundary_method": "empty_alpha_boundary",
                    "start": offset,
                }
            )

        if current_group_order == 0:
            raise PattenLEMEError("LEME entry encountered before its first group")
        group_entry_order += 1
        entry_builders.append(
            {
                "source_order": len(entry_builders) + 1,
                "group_order": current_group_order,
                "group_entry_order": group_entry_order,
                "raw_headword": headword,
                "start": offset,
            }
        )

    if not group_builders or not entry_builders:
        raise PattenLEMEError("LEME Patten text contains no reconstructed entries")

    boundary_starts = sorted(
        {body_end}
        | {int(item["start"]) for item in group_builders}
        | {int(item["start"]) for item in entry_builders}
    )

    def next_boundary(start: int) -> int:
        return boundary_starts[bisect_right(boundary_starts, start)]

    groups = tuple(
        LEMERawGroup(
            source_order=int(item["source_order"]),
            structural_locator=f"leme:wordgroup[{item['source_order']}]",
            label=item["label"] if isinstance(item["label"], str) else None,
            boundary_method=str(item["boundary_method"]),
            raw_group_text=text[
                int(item["start"]) : (
                    int(group_builders[index + 1]["start"])
                    if index + 1 < len(group_builders)
                    else body_end
                )
            ],
        )
        for index, item in enumerate(group_builders)
    )
    entries = tuple(
        LEMERawEntry(
            source_order=int(item["source_order"]),
            group_order=int(item["group_order"]),
            group_entry_order=int(item["group_entry_order"]),
            structural_locator=(
                f"leme:wordgroup[{item['group_order']}]/"
                f"wordentry[{item['group_entry_order']}]"
            ),
            raw_headword=str(item["raw_headword"]),
            raw_entry_text=text[int(item["start"]) : next_boundary(int(item["start"]))],
        )
        for item in entry_builders
    )
    return PattenLEMEResult(
        stc_id=EXPECTED_STC_ID,
        version=EXPECTED_LEME_VERSION,
        groups=groups,
        entries=entries,
        header_text=text[:body_start],
        trailer_text=text[body_end:],
    )


def _comparison_key(value: str | None) -> str:
    if not value:
        return ""
    text = value.replace("æ", "ae").replace("Æ", "AE").replace("œ", "oe")
    return "".join(
        character
        for character in unicodedata.normalize("NFKD", text).casefold()
        if character.isalpha()
    )


def _row(
    tcp: tuple[RawSourceEntry, ...],
    leme: tuple[LEMERawEntry, ...],
    status: str,
    method: str,
    notes: str,
    cause: str | None = None,
) -> ReconciliationRow:
    return ReconciliationRow(
        tcp_source_orders=tuple(entry.source_order for entry in tcp),
        tcp_locators=tuple(entry.structural_locator for entry in tcp),
        tcp_raw_heads=tuple(entry.raw_headword for entry in tcp),
        leme_source_orders=tuple(entry.source_order for entry in leme),
        leme_locators=tuple(entry.structural_locator for entry in leme),
        leme_raw_heads=tuple(entry.raw_headword for entry in leme),
        status=status,
        method=method,
        cause=cause,
        notes=notes,
    )


def _duplicate_page_entries(
    entries: tuple[LEMERawEntry, ...],
) -> tuple[LEMERawEntry, ...]:
    """Identify the repeated Gabua-through-Galgal page in this Patten export."""

    starts = [index for index, entry in enumerate(entries) if entry.raw_headword == "Gabua."]
    if len(starts) != 2 or not 0 < starts[1] - starts[0] < 100:
        return ()
    first_start, second_start = starts
    ending = "Galgal. Galgala. Galgalis."
    try:
        first_end = next(
            index for index in range(first_start, second_start)
            if entries[index].raw_headword == ending
        )
        second_end = next(
            index for index in range(second_start, min(second_start + 100, len(entries)))
            if entries[index].raw_headword == ending
        )
    except StopIteration:
        return ()
    first_keys = [
        _comparison_key(entry.raw_headword)
        for entry in entries[first_start : first_end + 1]
    ]
    second_keys = [
        _comparison_key(entry.raw_headword)
        for entry in entries[second_start : second_end + 1]
    ]
    if difflib.SequenceMatcher(None, first_keys, second_keys, autojunk=False).ratio() < 0.75:
        return ()
    return entries[second_start : second_end + 1]


def reconcile_patten_entries(
    tcp_entries: tuple[RawSourceEntry, ...],
    leme_entries: tuple[LEMERawEntry, ...],
    tcp_group_count: int,
    leme_group_count: int,
    *,
    source_id: str = "leme_patten_1575",
    tcp_artifact_id: str = "eebo_tcp_tei_xml",
    tcp_sha256: str = "fixture",
    leme_artifact_id: str = "leme_representation",
    leme_sha256: str = "fixture",
) -> PattenReconciliation:
    """Align two representations of Patten with transparent structural rules."""

    duplicate_page = _duplicate_page_entries(leme_entries)
    duplicate_orders = {entry.source_order for entry in duplicate_page}
    aligned_leme = tuple(
        entry for entry in leme_entries if entry.source_order not in duplicate_orders
    )
    matcher = difflib.SequenceMatcher(
        None,
        [_comparison_key(entry.raw_headword) for entry in tcp_entries],
        [_comparison_key(entry.raw_headword) for entry in aligned_leme],
        autojunk=False,
    )
    rows: list[ReconciliationRow] = []
    for tag, tcp_start, tcp_end, leme_start, leme_end in matcher.get_opcodes():
        tcp_block = tcp_entries[tcp_start:tcp_end]
        leme_block = aligned_leme[leme_start:leme_end]
        if tag == "equal":
            for tcp_entry, leme_entry in zip(tcp_block, leme_block, strict=True):
                exact = tcp_entry.raw_headword == leme_entry.raw_headword
                rows.append(
                    _row(
                        (tcp_entry,),
                        (leme_entry,),
                        "exact_match" if exact else "probable_match",
                        "raw_head_equality" if exact else "documented_comparison_key",
                        "Raw heads agree exactly." if exact else (
                            "Raw heads differ but agree after case, punctuation, ligature, "
                            "and combining-mark diagnostics."
                        ),
                    )
                )
        elif tag == "replace" and len(tcp_block) == len(leme_block):
            rows.extend(
                _row(
                    (tcp_entry,),
                    (leme_entry,),
                    "probable_match",
                    "source_order_alignment",
                    "One-to-one replacement block aligned by source order; "
                    "raw values remain preserved.",
                )
                for tcp_entry, leme_entry in zip(tcp_block, leme_block, strict=True)
            )
        elif tag == "replace" and len(tcp_block) == 1 and len(leme_block) == 2:
            rows.append(
                _row(
                    tcp_block,
                    leme_block,
                    "segmentation_difference",
                    "one_tcp_subentry_to_two_leme_entries",
                    "LEME exposes two wordentry records where TCP has one subentry.",
                    "segmentation",
                )
            )
        elif tag == "insert":
            previous_tcp = tcp_entries[tcp_start - 1] if tcp_start else None
            for leme_entry in leme_block:
                if (
                    previous_tcp is not None
                    and leme_entry.raw_headword in previous_tcp.raw_entry_xml
                ):
                    rows.append(
                        _row(
                            (previous_tcp,),
                            (leme_entry,),
                            "segmentation_difference",
                            "leme_promotes_embedded_tcp_form",
                            "LEME promotes a form embedded in the preceding TCP subentry.",
                            "segmentation",
                        )
                    )
                else:
                    rows.append(
                        _row(
                            (),
                            (leme_entry,),
                            "leme_only",
                            "sequence_insertion",
                            "No TCP counterpart was resolved by the structural alignment.",
                            "unresolved",
                        )
                    )
        elif tag == "delete":
            for tcp_entry in tcp_block:
                editorial_exclusion = tcp_entry.raw_headword == "Participem (heu) fieri liceat."
                rows.append(
                    _row(
                        (tcp_entry,),
                        (),
                        "tcp_only",
                        "leme_editorial_exclusion" if editorial_exclusion else "sequence_deletion",
                        (
                            "LEME marks this non-glossary Latin section as excluded."
                            if editorial_exclusion
                            else "No LEME counterpart was resolved by the structural alignment."
                        ),
                        "editorial_exclusion" if editorial_exclusion else "unresolved",
                    )
                )
        else:
            rows.append(
                _row(
                    tcp_block,
                    leme_block,
                    "ambiguous",
                    "unresolved_sequence_block",
                    "Unequal replacement block requires human inspection.",
                    "unresolved",
                )
            )

    rows.extend(
        _row(
            (),
            (entry,),
            "leme_only",
            "leme_repeated_page",
            "LEME retains an entry from the repeated Gabua-through-Galgal "
            "page; TCP marks that page as duplicate.",
            "duplicate_page_material",
        )
        for entry in duplicate_page
    )
    summary = ReconciliationSummary(
        tcp_groups=tcp_group_count,
        leme_groups=leme_group_count,
        tcp_entries=len(tcp_entries),
        leme_entries=len(leme_entries),
        exact_matches=sum(row.status == "exact_match" for row in rows),
        non_exact_matches=sum(row.status == "probable_match" for row in rows),
        tcp_only_items=sum(len(row.tcp_source_orders) for row in rows if row.status == "tcp_only"),
        leme_only_items=sum(
            len(row.leme_source_orders) for row in rows if row.status == "leme_only"
        ),
        ambiguous_items=sum(row.status == "ambiguous" for row in rows),
        segmentation_discrepancies=sum(row.status == "segmentation_difference" for row in rows),
        missing_or_present_discrepancies=sum(
            row.status in {"tcp_only", "leme_only"} for row in rows
        ),
        unresolved_discrepancies=sum(row.cause == "unresolved" for row in rows),
    )
    return PattenReconciliation(
        reconciliation_version=RECONCILIATION_VERSION,
        source_id=source_id,
        tcp_artifact_id=tcp_artifact_id,
        tcp_sha256=tcp_sha256,
        leme_artifact_id=leme_artifact_id,
        leme_sha256=leme_sha256,
        summary=summary,
        rows=tuple(rows),
    )


def build_patten_reconciliation(
    source: HistoricalSource,
    tcp_artifact: DigitalArtifact,
    leme_artifact: DigitalArtifact,
    *,
    tcp_path: Path | None = None,
    leme_path: Path | None = None,
) -> PattenReconciliation:
    """Verify both cached artifacts, parse them, and reconcile their records."""

    verified_tcp = verify_cached_artifact(
        source, tcp_artifact, tcp_path or artifact_cache_path(source, tcp_artifact)
    )
    verified_leme = verify_cached_artifact(
        source, leme_artifact, leme_path or artifact_cache_path(source, leme_artifact)
    )
    tcp = parse_patten_tei(verified_tcp.cache_path, source.source_id, tcp_artifact.artifact_id)
    leme = parse_patten_leme(verified_leme.cache_path)
    return reconcile_patten_entries(
        tcp.entries,
        leme.entries,
        tcp.lexical_group_count,
        len(leme.groups),
        source_id=source.source_id,
        tcp_artifact_id=tcp_artifact.artifact_id,
        tcp_sha256=verified_tcp.sha256,
        leme_artifact_id=leme_artifact.artifact_id,
        leme_sha256=verified_leme.sha256,
    )


def serialize_reconciliation(reconciliation: PattenReconciliation) -> bytes:
    return (
        json.dumps(
            asdict(reconciliation),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def write_patten_reconciliation(
    source: HistoricalSource,
    tcp_artifact: DigitalArtifact,
    leme_artifact: DigitalArtifact,
    reconciliation: PattenReconciliation,
    path: Path | None = None,
) -> ReconciliationArtifact:
    """Atomically write a deterministic reconciliation JSON report."""

    destination = path or reconciliation_report_path(
        source, tcp_artifact, leme_artifact, RECONCILIATION_VERSION
    )
    data = serialize_reconciliation(reconciliation)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{destination.name}.",
            suffix=".part",
            dir=destination.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(data)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return ReconciliationArtifact(
        path=destination,
        sha256=hashlib.sha256(data).hexdigest(),
        byte_size=len(data),
        reconciliation=reconciliation,
    )


__all__ = [
    "LEMERawEntry",
    "LEMERawGroup",
    "PattenLEMEError",
    "PattenLEMEResult",
    "PattenReconciliation",
    "RECONCILIATION_VERSION",
    "ReconciliationArtifact",
    "ReconciliationRow",
    "ReconciliationSummary",
    "build_patten_reconciliation",
    "patten_leme_explanation",
    "parse_patten_leme",
    "reconcile_patten_entries",
    "serialize_reconciliation",
    "write_patten_reconciliation",
]
