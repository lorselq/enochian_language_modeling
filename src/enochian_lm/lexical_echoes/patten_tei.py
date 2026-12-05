"""Validate and loss-preservingly extract Patten's EEBO-TCP TEI."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .acquisition import sha256_file, verify_cached_artifact
from .config import artifact_cache_path, raw_dataset_path
from .models import (
    DigitalArtifact,
    HistoricalSource,
    RawGap,
    RawInlineMarkup,
    RawSourceEntry,
)


TEI_NAMESPACE = "http://www.tei-c.org/ns/1.0"
TEI = f"{{{TEI_NAMESPACE}}}"
XML_ID = "{http://www.w3.org/XML/1998/namespace}id"
EXPECTED_TCP_ID = "A09165"
EXPECTED_STC_ID = "19476"
EXPECTED_YEAR = "1575"
LEME_REFERENCE_ENTRY_COUNT = 5_684
LEME_REFERENCE_GROUP_COUNT = 187
KNOWN_HEAD_INLINE_TAGS = frozenset({"g", "gap", "hi", "seg", "unclear"})

ET.register_namespace("", TEI_NAMESPACE)


class PattenTEIError(RuntimeError):
    """The XML does not satisfy the observed Patten TEI contract."""


@dataclass(frozen=True, slots=True)
class PattenTEIMetadata:
    tcp_id: str
    stc_id: str
    historical_year: str
    title: str
    author: str
    tei_namespace: str
    tei_dialect: str


@dataclass(frozen=True, slots=True)
class PattenParseResult:
    metadata: PattenTEIMetadata
    lexical_group_count: int
    lexical_subentry_count: int
    entries: tuple[RawSourceEntry, ...]


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    dataset_path: Path
    record_count: int
    sha256: str
    byte_size: int


@dataclass(frozen=True, slots=True)
class PattenExtractionAudit:
    source_sha256: str
    source_byte_size: int
    tcp_id: str
    stc_id: str
    historical_year: str
    lexical_group_count: int
    lexical_subentry_count: int
    raw_entry_count: int
    no_usable_head_count: int
    gap_headword_count: int
    headword_gap_count: int
    unexpected_headword_tags: tuple[tuple[str, int], ...]
    duplicate_raw_headword_strings: int
    leme_reference_group_count: int
    leme_reference_entry_count: int
    raw_jsonl_sha256: str
    raw_jsonl_byte_size: int
    first_entries: tuple[tuple[int, str, str | None], ...]
    last_entries: tuple[tuple[int, str, str | None], ...]


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _clean_header_text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return " ".join("".join(element.itertext()).split())


def _fragment_xml(element: ET.Element) -> str:
    tail = element.tail
    element.tail = None
    try:
        return ET.tostring(element, encoding="unicode", short_empty_elements=True)
    finally:
        element.tail = tail


def _attributes(element: ET.Element) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((_local_name(key), value) for key, value in element.attrib.items()))


def _gap_marker(element: ET.Element) -> str:
    details = ";".join(f"{key}={value}" for key, value in _attributes(element))
    return f"⟦gap:{details or 'unspecified'}⟧"


def _render_headword(element: ET.Element) -> str:
    parts = [element.text or ""]
    for child in element:
        tag = _local_name(child.tag)
        if tag == "gap":
            parts.append(_gap_marker(child))
        elif tag == "g":
            parts.append(child.text or f"⟦g:{child.attrib.get('ref', 'unspecified')}⟧")
        else:
            parts.append(_render_headword(child))
        parts.append(child.tail or "")
    return "".join(parts)


def _render_source_text(element: ET.Element) -> str:
    """Render source text while making non-textual uncertainty explicit."""

    parts = [element.text or ""]
    for child in element:
        tag = _local_name(child.tag)
        if tag == "gap":
            parts.append(_gap_marker(child))
        elif tag == "g":
            parts.append(child.text or f"⟦g:{child.attrib.get('ref', 'unspecified')}⟧")
        else:
            parts.append(_render_source_text(child))
        parts.append(child.tail or "")
    return "".join(parts)


def patten_tcp_entry_text(entry: RawSourceEntry) -> str | None:
    """Return the TCP subentry body text, excluding its headword.

    TCP encodes a subentry body rather than a dedicated definition field. XML
    block whitespace is compacted for display; wording and uncertainty markers
    remain source-derived, while ``entry.raw_entry_xml`` stays authoritative.
    """

    try:
        root = ET.fromstring(entry.raw_entry_xml)
    except ET.ParseError as error:
        raise PattenTEIError(
            f"malformed raw TCP entry XML for {entry.structural_locator}: {error}"
        ) from error
    blocks = []
    for child in root:
        if _local_name(child.tag) == "head":
            continue
        text = " ".join(_render_source_text(child).split())
        if text:
            blocks.append(text)
    return "\n\n".join(blocks) or None


def _headword_has_source_text(element: ET.Element) -> bool:
    parts = [element.text or ""]
    for child in element:
        if _local_name(child.tag) != "gap":
            if _local_name(child.tag) == "g":
                parts.append(child.text or "")
            else:
                parts.append(_render_headword(child))
        parts.append(child.tail or "")
    return bool("".join(parts).strip())


def _metadata(root: ET.Element) -> PattenTEIMetadata:
    header = root.find(f"{TEI}teiHeader")
    if header is None:
        raise PattenTEIError("Patten TEI is missing teiHeader")

    idnos: dict[str, list[str]] = {}
    for element in header.findall(f".//{TEI}idno"):
        idnos.setdefault(element.attrib.get("type", ""), []).append(
            _clean_header_text(element)
        )
    tcp_ids = idnos.get("DLPS", [])
    if EXPECTED_TCP_ID not in tcp_ids:
        raise PattenTEIError(
            f"wrong TCP ID: expected {EXPECTED_TCP_ID}, found {tcp_ids or 'none'}"
        )
    stc_values = idnos.get("STC", [])
    stc_id = next(
        (
            value
            for value in stc_values
            if value.removeprefix("STC").strip() == EXPECTED_STC_ID
        ),
        None,
    )
    if stc_id is None:
        raise PattenTEIError(
            f"wrong STC ID: expected {EXPECTED_STC_ID}, found {stc_values or 'none'}"
        )

    title = _clean_header_text(
        header.find(f"./{TEI}fileDesc/{TEI}titleStmt/{TEI}title")
    )
    author = _clean_header_text(
        header.find(f"./{TEI}fileDesc/{TEI}titleStmt/{TEI}author")
    )
    year = _clean_header_text(
        header.find(f"./{TEI}fileDesc/{TEI}editionStmt/{TEI}edition/{TEI}date")
    )
    project_description = _clean_header_text(
        header.find(f"./{TEI}encodingDesc/{TEI}projectDesc")
    )
    if "calender of scripture" not in title.lower():
        raise PattenTEIError(f"unexpected Patten title: {title!r}")
    if "patten" not in author.lower():
        raise PattenTEIError(f"unexpected Patten author: {author!r}")
    if EXPECTED_YEAR not in year:
        raise PattenTEIError(f"wrong historical date: expected {EXPECTED_YEAR}, found {year!r}")
    if "TEI P5" not in project_description:
        raise PattenTEIError("TEI header does not identify the TCP TEI P5 conversion")

    return PattenTEIMetadata(
        tcp_id=EXPECTED_TCP_ID,
        stc_id=EXPECTED_STC_ID,
        historical_year=EXPECTED_YEAR,
        title=title,
        author=author,
        tei_namespace=TEI_NAMESPACE,
        tei_dialect="TEI P5 lossless XML converted by TCP tcp2tei.xsl",
    )


def _page_contexts(
    text_div: ET.Element,
    heads: set[int],
) -> dict[int, tuple[str | None, str | None]]:
    contexts: dict[int, tuple[str | None, str | None]] = {}
    page_number: str | None = None
    page_facs: str | None = None
    for element in text_div.iter():
        if element.tag == f"{TEI}pb":
            page_number = element.attrib.get("n")
            page_facs = element.attrib.get("facs")
        elif id(element) in heads:
            contexts[id(element)] = (page_number, page_facs)
    return contexts


def _raw_gap(element: ET.Element, order: int) -> RawGap:
    description = _clean_header_text(element.find(f"{TEI}desc")) or None
    return RawGap(
        order=order,
        reason=element.attrib.get("reason"),
        extent=element.attrib.get("extent"),
        responsibility=element.attrib.get("resp"),
        description=description,
        attributes=_attributes(element),
        raw_xml=_fragment_xml(element),
    )


def _raw_entry(
    subentry: ET.Element,
    source_id: str,
    artifact_id: str,
    source_order: int,
    group_order: int,
    subgroup_order: int,
    page_context: tuple[str | None, str | None] | None,
) -> RawSourceEntry:
    head = subentry.find(f"{TEI}head")
    page_number, page_facs = page_context or (None, None)
    xml_id = subentry.attrib.get(XML_ID)
    locator = (
        f"xml:id:{xml_id}"
        if xml_id
        else (
            "body/div[@type='text']/"
            f"div[@type='entry'][{group_order}]/"
            f"div[@type='subentry'][{subgroup_order}]"
        )
    )
    if head is None:
        return RawSourceEntry(
            source_id=source_id,
            artifact_id=artifact_id,
            source_order=source_order,
            structural_locator=locator,
            page_number=page_number,
            page_facs=page_facs,
            raw_headword=None,
            headword_has_text=False,
            raw_head_xml=None,
            raw_entry_xml=_fragment_xml(subentry),
            gaps=(),
            inline_markup=(),
            unexpected_inline_tags=(),
        )

    gaps = tuple(
        _raw_gap(gap, order)
        for order, gap in enumerate(head.iter(f"{TEI}gap"), start=1)
    )
    markup: list[RawInlineMarkup] = []
    unexpected: set[str] = set()
    for element in head.iter():
        tag = _local_name(element.tag)
        if element is head or tag in {"gap", "desc"}:
            continue
        markup.append(
            RawInlineMarkup(
                order=len(markup) + 1,
                tag=tag,
                attributes=_attributes(element),
                raw_xml=_fragment_xml(element),
            )
        )
        if tag not in KNOWN_HEAD_INLINE_TAGS:
            unexpected.add(tag)

    return RawSourceEntry(
        source_id=source_id,
        artifact_id=artifact_id,
        source_order=source_order,
        structural_locator=locator,
        page_number=page_number,
        page_facs=page_facs,
        raw_headword=_render_headword(head).strip(),
        headword_has_text=_headword_has_source_text(head),
        raw_head_xml=_fragment_xml(head),
        raw_entry_xml=_fragment_xml(subentry),
        gaps=gaps,
        inline_markup=tuple(markup),
        unexpected_inline_tags=tuple(sorted(unexpected)),
    )


def parse_patten_tei(
    path: Path,
    source_id: str = "leme_patten_1575",
    artifact_id: str = "eebo_tcp_tei_xml",
) -> PattenParseResult:
    """Validate the pinned Patten TEI and return one record per subentry."""

    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as error:
        raise PattenTEIError(f"malformed Patten XML at {path}: {error}") from error
    if root.tag != f"{TEI}TEI":
        raise PattenTEIError(
            f"wrong XML root/namespace: expected {{{TEI_NAMESPACE}}}TEI, found {root.tag}"
        )
    metadata = _metadata(root)
    text_div = root.find(f"./{TEI}text/{TEI}body/{TEI}div[@type='text']")
    if text_div is None:
        raise PattenTEIError("Patten TEI is missing body/div[@type='text']")
    groups = text_div.findall(f"./{TEI}div[@type='entry']")
    subentries = [
        subentry
        for group in groups
        for subentry in group.findall(f"./{TEI}div[@type='subentry']")
    ]
    if not groups or not subentries:
        raise PattenTEIError(
            "Patten TEI has no body entry/subentry lexical structure"
        )

    heads = {
        id(head)
        for subentry in subentries
        if (head := subentry.find(f"{TEI}head")) is not None
    }
    page_contexts = _page_contexts(text_div, heads)
    entries: list[RawSourceEntry] = []
    source_order = 0
    for group_order, group in enumerate(groups, start=1):
        for subgroup_order, subentry in enumerate(
            group.findall(f"./{TEI}div[@type='subentry']"), start=1
        ):
            source_order += 1
            head = subentry.find(f"{TEI}head")
            entries.append(
                _raw_entry(
                    subentry,
                    source_id,
                    artifact_id,
                    source_order,
                    group_order,
                    subgroup_order,
                    page_contexts.get(id(head)) if head is not None else None,
                )
            )

    return PattenParseResult(
        metadata=metadata,
        lexical_group_count=len(groups),
        lexical_subentry_count=len(subentries),
        entries=tuple(entries),
    )


def raw_entry_to_mapping(entry: RawSourceEntry) -> dict[str, object]:
    return {
        "source_id": entry.source_id,
        "artifact_id": entry.artifact_id,
        "source_order": entry.source_order,
        "structural_locator": entry.structural_locator,
        "page_number": entry.page_number,
        "page_facs": entry.page_facs,
        "raw_headword": entry.raw_headword,
        "headword_has_text": entry.headword_has_text,
        "raw_head_xml": entry.raw_head_xml,
        "raw_entry_xml": entry.raw_entry_xml,
        "gaps": [
            {
                "order": gap.order,
                "reason": gap.reason,
                "extent": gap.extent,
                "responsibility": gap.responsibility,
                "description": gap.description,
                "attributes": dict(gap.attributes),
                "raw_xml": gap.raw_xml,
            }
            for gap in entry.gaps
        ],
        "inline_markup": [
            {
                "order": markup.order,
                "tag": markup.tag,
                "attributes": dict(markup.attributes),
                "raw_xml": markup.raw_xml,
            }
            for markup in entry.inline_markup
        ],
        "unexpected_inline_tags": list(entry.unexpected_inline_tags),
    }


def raw_entry_from_mapping(data: dict[str, object]) -> RawSourceEntry:
    gaps = data["gaps"]
    markup = data["inline_markup"]
    if not isinstance(gaps, list) or not isinstance(markup, list):
        raise ValueError("raw entry gaps and inline_markup must be lists")
    return RawSourceEntry(
        source_id=str(data["source_id"]),
        artifact_id=str(data["artifact_id"]),
        source_order=int(data["source_order"]),
        structural_locator=str(data["structural_locator"]),
        page_number=data["page_number"] if isinstance(data["page_number"], str) else None,
        page_facs=data["page_facs"] if isinstance(data["page_facs"], str) else None,
        raw_headword=data["raw_headword"] if isinstance(data["raw_headword"], str) else None,
        headword_has_text=bool(data["headword_has_text"]),
        raw_head_xml=data["raw_head_xml"] if isinstance(data["raw_head_xml"], str) else None,
        raw_entry_xml=str(data["raw_entry_xml"]),
        gaps=tuple(
            RawGap(
                order=int(gap["order"]),
                reason=gap["reason"] if isinstance(gap["reason"], str) else None,
                extent=gap["extent"] if isinstance(gap["extent"], str) else None,
                responsibility=(
                    gap["responsibility"]
                    if isinstance(gap["responsibility"], str)
                    else None
                ),
                description=(
                    gap["description"] if isinstance(gap["description"], str) else None
                ),
                attributes=tuple(sorted(dict(gap["attributes"]).items())),
                raw_xml=str(gap["raw_xml"]),
            )
            for gap in gaps
        ),
        inline_markup=tuple(
            RawInlineMarkup(
                order=int(item["order"]),
                tag=str(item["tag"]),
                attributes=tuple(sorted(dict(item["attributes"]).items())),
                raw_xml=str(item["raw_xml"]),
            )
            for item in markup
        ),
        unexpected_inline_tags=tuple(str(tag) for tag in data["unexpected_inline_tags"]),
    )


def serialize_raw_entries(entries: tuple[RawSourceEntry, ...]) -> bytes:
    return b"".join(
        (
            json.dumps(
                raw_entry_to_mapping(entry),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
        for entry in entries
    )


def load_raw_entries_jsonl(path: Path) -> tuple[RawSourceEntry, ...]:
    try:
        return tuple(
            raw_entry_from_mapping(json.loads(line))
            for line in path.read_text(encoding="utf-8").splitlines()
            if line
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise PattenTEIError(f"invalid raw Patten JSONL at {path}: {error}") from error


def _write_jsonl_atomically(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{path.name}.",
            suffix=".part",
            dir=path.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(data)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def extract_patten_dataset(
    source: HistoricalSource,
    artifact: DigitalArtifact,
    source_path: Path | None = None,
    dataset_path: Path | None = None,
) -> ExtractionResult:
    """Verify cached TEI and atomically write deterministic raw JSONL."""

    xml_path = source_path or artifact_cache_path(source, artifact)
    verify_cached_artifact(source, artifact, xml_path)
    parsed = parse_patten_tei(xml_path, source.source_id, artifact.artifact_id)
    data = serialize_raw_entries(parsed.entries)
    destination = dataset_path or raw_dataset_path(source, artifact)
    _write_jsonl_atomically(destination, data)
    return ExtractionResult(
        dataset_path=destination,
        record_count=len(parsed.entries),
        sha256=hashlib.sha256(data).hexdigest(),
        byte_size=len(data),
    )


def audit_patten_dataset(
    source: HistoricalSource,
    artifact: DigitalArtifact,
    sample_size: int = 10,
    source_path: Path | None = None,
    dataset_path: Path | None = None,
) -> PattenExtractionAudit:
    """Audit cached Patten TEI against its derived raw-entry dataset."""

    xml_path = source_path or artifact_cache_path(source, artifact)
    verified = verify_cached_artifact(source, artifact, xml_path)
    parsed = parse_patten_tei(xml_path, source.source_id, artifact.artifact_id)
    raw_path = dataset_path or raw_dataset_path(source, artifact)
    if not raw_path.is_file():
        raise PattenTEIError(f"raw Patten dataset is missing: {raw_path}; run extract first")
    raw_entries = load_raw_entries_jsonl(raw_path)
    if raw_entries != parsed.entries:
        raise PattenTEIError(
            "raw Patten dataset does not match extraction from the cached XML; run extract again"
        )
    raw_sha256, raw_byte_size = sha256_file(raw_path)
    counts = Counter(
        entry.raw_headword for entry in parsed.entries if entry.raw_headword is not None
    )
    unexpected = Counter(
        tag for entry in parsed.entries for tag in entry.unexpected_inline_tags
    )

    def sample(entry: RawSourceEntry) -> tuple[int, str, str | None]:
        return entry.source_order, entry.structural_locator, entry.raw_headword

    return PattenExtractionAudit(
        source_sha256=verified.sha256,
        source_byte_size=verified.byte_size,
        tcp_id=parsed.metadata.tcp_id,
        stc_id=parsed.metadata.stc_id,
        historical_year=parsed.metadata.historical_year,
        lexical_group_count=parsed.lexical_group_count,
        lexical_subentry_count=parsed.lexical_subentry_count,
        raw_entry_count=len(raw_entries),
        no_usable_head_count=sum(not entry.headword_has_text for entry in parsed.entries),
        gap_headword_count=sum(bool(entry.gaps) for entry in parsed.entries),
        headword_gap_count=sum(len(entry.gaps) for entry in parsed.entries),
        unexpected_headword_tags=tuple(sorted(unexpected.items())),
        duplicate_raw_headword_strings=sum(count > 1 for count in counts.values()),
        leme_reference_group_count=LEME_REFERENCE_GROUP_COUNT,
        leme_reference_entry_count=LEME_REFERENCE_ENTRY_COUNT,
        raw_jsonl_sha256=raw_sha256,
        raw_jsonl_byte_size=raw_byte_size,
        first_entries=tuple(sample(entry) for entry in parsed.entries[:sample_size]),
        last_entries=tuple(sample(entry) for entry in parsed.entries[-sample_size:]),
    )


def format_patten_audit(audit: PattenExtractionAudit) -> str:
    unexpected = (
        ", ".join(f"{tag}={count}" for tag, count in audit.unexpected_headword_tags)
        or "none"
    )
    lines = [
        f"Source artifact SHA-256: {audit.source_sha256}",
        f"Source artifact byte size: {audit.source_byte_size}",
        f"TCP identifier: {audit.tcp_id}",
        f"STC identifier: {audit.stc_id}",
        f"Historical date: {audit.historical_year}",
        f"TEI lexical entry groups: {audit.lexical_group_count}",
        f"TEI lexical subentries: {audit.lexical_subentry_count}",
        f"RawSourceEntry records: {audit.raw_entry_count}",
        f"Entries with no usable head text: {audit.no_usable_head_count}",
        f"Headwords containing gap markup: {audit.gap_headword_count}",
        f"Total gap elements within headwords: {audit.headword_gap_count}",
        f"Unexpected inline headword tags: {unexpected}",
        (
            "Duplicate raw headword strings (distinct repeated values): "
            f"{audit.duplicate_raw_headword_strings}"
        ),
        f"LEME documented word-group count: {audit.leme_reference_group_count}",
        (
            "TCP-vs-LEME group-count difference: "
            f"{audit.lexical_group_count - audit.leme_reference_group_count:+d}"
        ),
        f"LEME documented word-entry count: {audit.leme_reference_entry_count}",
        (
            "TCP-vs-LEME entry-count difference: "
            f"{audit.lexical_subentry_count - audit.leme_reference_entry_count:+d}"
        ),
        f"Raw JSONL SHA-256: {audit.raw_jsonl_sha256}",
        f"Raw JSONL byte size: {audit.raw_jsonl_byte_size}",
        "First entries:",
    ]
    lines.extend(
        f"  {order}: {headword!r} [{locator}]"
        for order, locator, headword in audit.first_entries
    )
    lines.append("Last entries:")
    lines.extend(
        f"  {order}: {headword!r} [{locator}]"
        for order, locator, headword in audit.last_entries
    )
    return "\n".join(lines) + "\n"


__all__ = [
    "EXPECTED_STC_ID",
    "EXPECTED_TCP_ID",
    "EXPECTED_YEAR",
    "ExtractionResult",
    "LEME_REFERENCE_ENTRY_COUNT",
    "LEME_REFERENCE_GROUP_COUNT",
    "PattenExtractionAudit",
    "PattenParseResult",
    "PattenTEIError",
    "PattenTEIMetadata",
    "audit_patten_dataset",
    "extract_patten_dataset",
    "format_patten_audit",
    "load_raw_entries_jsonl",
    "patten_tcp_entry_text",
    "parse_patten_tei",
    "raw_entry_from_mapping",
    "raw_entry_to_mapping",
    "serialize_raw_entries",
]
