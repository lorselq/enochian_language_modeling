"""Concrete readers and comparison views for the Milestone 3 source arms."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from . import config
from .acquisition import sha256_file, verify_cached_artifact
from .inspection import build_patten_evidence_index
from .models import ExternalComparisonForm, ExternalSourceRecord, HistoricalSource
from .patten_leme import parse_patten_leme
from .patten_tei import load_raw_entries_jsonl
from .populations import (
    DatasetSnapshot,
    create_external_lexeme_snapshot,
)
from .sources import get_artifact, get_primary_artifact, get_source, load_source_manifest


LATIN_VIEW_ID = "latin_alphabetic_casefold"
LATIN_VIEW_VERSION = "1"
GREEK_VIEW_ID = "greek_orthographic_transliteration"
GREEK_VIEW_VERSION = "1"
HEBREW_VIEW_ID = "hebrew_written_transliteration"
HEBREW_VIEW_VERSION = "1"
SOURCE_READER_VERSION = "2"
_UNCERTAIN_MARKER = "\ufffc"

_TOKEN_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)
_YEAR_RE = re.compile(r"(?<!\d)(1[0-9]{3})(?!\d)")
_GREEK = {
    "α": "a", "β": "b", "γ": "g", "δ": "d", "ε": "e", "ζ": "z",
    "η": "ē", "θ": "th", "ι": "i", "κ": "k", "λ": "l", "μ": "m",
    "ν": "n", "ξ": "x", "ο": "o", "π": "p", "ρ": "r", "σ": "s",
    "ς": "s", "τ": "t", "υ": "y", "φ": "ph", "χ": "ch", "ψ": "ps",
    "ω": "ō",
}
_HEBREW = {
    "א": "ʾ", "ב": "b", "ג": "g", "ד": "d", "ה": "h", "ו": "w",
    "ז": "z", "ח": "ḥ", "ט": "ṭ", "י": "y", "כ": "k", "ך": "k",
    "ל": "l", "מ": "m", "ם": "m", "נ": "n", "ן": "n", "ס": "s",
    "ע": "ʿ", "פ": "p", "ף": "p", "צ": "ṣ", "ץ": "ṣ", "ק": "q",
    "ר": "r", "ש": "sh", "ת": "t",
}
_USFM_FOOTNOTE_RE = re.compile(r"\\f\b.*?\\f\*", re.DOTALL)
_USFM_MARKER_RE = re.compile(r"\\[a-z0-9+]+\*?(?:\s+)?", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class SourcePopulation:
    source_id: str
    comparison_forms: tuple[ExternalComparisonForm, ...]
    raw_record_count: int
    raw_token_count: int
    excluded_count: int
    comparison_views: tuple[tuple[str, str], ...]
    audit: tuple[tuple[str, int], ...] = ()
    snapshot: DatasetSnapshot | None = None


def latin_alphabetic_casefold(value: str) -> str:
    """NFC + casefold + alphabetic spelling; no historical modernization."""

    return "".join(
        character
        for character in unicodedata.normalize("NFC", value).casefold()
        if character.isalpha()
    )


def greek_orthographic_transliteration(value: str) -> str:
    """Transliterate written Greek; accents are removed and rough breathing is h."""

    output: list[str] = []
    base: str | None = None
    marks: list[str] = []

    def flush() -> None:
        if base is None:
            return
        if base not in _GREEK:
            if base.isalpha():
                raise ValueError(f"unsupported Greek alphabetic character: {base!r}")
            return
        transliteration = _GREEK[base]
        if "\u0314" in marks:  # rough breathing
            transliteration = transliteration + "h" if base == "ρ" else "h" + transliteration
        output.append(transliteration)
        if "\u0345" in marks:  # iota subscript
            output.append("i")

    for character in unicodedata.normalize("NFD", value.casefold()):
        if unicodedata.combining(character):
            marks.append(character)
        else:
            flush()
            base, marks = character, []
    flush()
    return "".join(output)


def unpoint_hebrew(value: str) -> str:
    return "".join(
        character
        for character in unicodedata.normalize("NFD", value)
        if not unicodedata.combining(character)
    )


def hebrew_written_transliteration(value: str) -> str:
    """Transliterate the unpointed written consonants, not a pronunciation."""

    output: list[str] = []
    for character in unpoint_hebrew(value):
        if character in _HEBREW:
            output.append(_HEBREW[character])
        elif character in {"/", "־", " ", "׃", "׀"}:
            continue
        elif character.isalpha():
            raise ValueError(f"unsupported Hebrew alphabetic character: {character!r}")
    return "".join(output)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _text(element: ET.Element | None) -> str | None:
    if element is None:
        return None
    value = "".join(element.itertext()).strip()
    return value or None


def _metadata(**values: object) -> tuple[tuple[str, str], ...]:
    return tuple(
        sorted((key, str(value)) for key, value in values.items() if value not in {None, ""})
    )


def _record_id(source_id: str, *parts: object) -> str:
    identity = "\x1f".join(map(str, (source_id, *parts)))
    return source_id + ":" + hashlib.sha256(identity.encode()).hexdigest()[:24]


def parse_salesbury_xml(path: Path) -> tuple[ExternalSourceRecord, ...]:
    root = ET.parse(path).getroot()
    records: list[ExternalSourceRecord] = []
    page: str | None = None
    group = 0
    order = 0
    for element in root.iter():
        tag = _local(element.tag)
        if tag == "pb":
            page = element.get("n") or element.get("sig") or element.get("facs")
        elif tag.startswith("wordgroup"):
            group += 1
        elif tag == "wordentry":
            order += 1
            form = next((_text(child) for child in element if _local(child.tag) == "form"), None)
            explanation = next(
                (_text(child) for child in element if _local(child.tag) == "xpln"), None
            )
            # LEME explicitly contains one empty <form>; it is a source entry but
            # cannot become a comparison record and is counted as excluded.
            if not form:
                continue
            locator = f"wordentry:{order}"
            records.append(
                ExternalSourceRecord(
                    source_record_id=_record_id("leme_salesbury_1547", order),
                    source_id="leme_salesbury_1547",
                    artifact_id="leme_xml",
                    form_kind="dictionary_headword",
                    raw_form=form,
                    language="Welsh",
                    script="Latin",
                    locators=(locator,),
                    document_ids=("leme_salesbury_1547",),
                    contexts=(explanation,) if explanation else (),
                    metadata=_metadata(
                        source_order=order,
                        word_group=group,
                        page=page,
                        explanation=explanation,
                        raw_entry_xml=ET.tostring(element, encoding="unicode"),
                    ),
                )
            )
    if not records:
        raise ValueError("Salesbury XML contains no wordentry elements")
    return tuple(records)


def _aggregate_surface_records(
    source_id: str,
    artifact_id: str,
    language: str,
    script: str,
    occurrences: list[tuple[str, str, str, str, tuple[tuple[str, str], ...]]],
) -> tuple[ExternalSourceRecord, ...]:
    grouped: dict[str, list[tuple[str, str, str, tuple[tuple[str, str], ...]]]] = defaultdict(list)
    for form, document_id, locator, context, metadata in occurrences:
        grouped[form].append((document_id, locator, context, metadata))
    records = []
    for form, items in sorted(grouped.items()):
        documents = tuple(sorted({item[0] for item in items}))
        locators = tuple(dict.fromkeys(item[1] for item in items))[:5]
        contexts = tuple(dict.fromkeys(item[2] for item in items if item[2]))[:3]
        combined: dict[str, set[str]] = defaultdict(set)
        for *_, metadata in items:
            for key, value in metadata:
                combined[key].add(value)
        records.append(
            ExternalSourceRecord(
                source_record_id=_record_id(source_id, form),
                source_id=source_id,
                artifact_id=artifact_id,
                form_kind="attested_surface",
                raw_form=form,
                language=language,
                script=script,
                locators=locators,
                document_ids=documents,
                contexts=contexts,
                token_frequency=len(items),
                document_frequency=len(documents),
                metadata=tuple(
                    (
                        key,
                        next(iter(values))
                        if len(values) == 1
                        else json.dumps(sorted(values), ensure_ascii=False),
                    )
                    for key, values in sorted(combined.items())
                ),
            )
        )
    return tuple(records)


def parse_stephanus_zip(path: Path) -> tuple[ExternalSourceRecord, ...]:
    occurrences = []
    with ZipFile(path) as archive:
        names = sorted(
            name for name in archive.namelist()
            if "/textonly/unicode/" in name and name.endswith(".txt")
        )
        if len(names) != 27:
            raise ValueError(f"expected 27 Stephanus book files, found {len(names)}")
        for name in names:
            book = Path(name).stem
            for line in archive.read(name).decode("utf-8").splitlines():
                if not line or line.startswith("["):
                    continue
                reference, separator, text = line.partition(" ")
                if not separator or ":" not in reference:
                    raise ValueError(f"malformed Stephanus verse line in {name}: {line!r}")
                locator = f"{book}.{reference}"
                for form in _TOKEN_RE.findall(text):
                    occurrences.append(
                        (form, book, locator, text, _metadata(book=book, verse=locator))
                    )
    return _aggregate_surface_records(
        "stephanus_tr_1550_greek", "stephanus_unicode_zip",
        "Greek", "Greek", occurrences,
    )


def _strip_usfm(value: str) -> str:
    return _USFM_MARKER_RE.sub("", _USFM_FOOTNOTE_RE.sub("", value)).strip()


def parse_vulgate_usfm_zip(path: Path) -> tuple[ExternalSourceRecord, ...]:
    occurrences = []
    with ZipFile(path) as archive:
        names = sorted(name for name in archive.namelist() if name.endswith(".usfm"))
        if not names:
            raise ValueError("Vulgate archive contains no USFM files")
        for name in names:
            book = Path(name).stem.split("latVUC", 1)[0].split("-", 1)[-1]
            chapter: str | None = None
            for line in archive.read(name).decode("utf-8-sig").splitlines():
                if line.startswith("\\c "):
                    chapter = line[3:].strip().split()[0]
                elif line.startswith("\\v "):
                    if chapter is None:
                        raise ValueError(f"verse before chapter in {name}")
                    number, separator, raw_text = line[3:].strip().partition(" ")
                    if not separator:
                        raise ValueError(f"malformed USFM verse in {name}: {line!r}")
                    text = _strip_usfm(raw_text)
                    locator = f"{book}.{chapter}.{number}"
                    for form in _TOKEN_RE.findall(text):
                        occurrences.append(
                            (form, book, locator, text, _metadata(book=book, verse=locator))
                        )
    return _aggregate_surface_records(
        "vulgate_latin_proxy_v1", "ebible_usfm_zip",
        "Latin", "Latin", occurrences,
    )


def parse_oshb_zip(path: Path) -> tuple[ExternalSourceRecord, ...]:
    occurrences = []
    namespace = "{http://www.bibletechnologies.net/2003/OSIS/namespace}"
    with ZipFile(path) as archive:
        names = sorted(
            name for name in archive.namelist()
            if name.endswith(".xml") and not name.startswith("__MACOSX/")
        )
        if not names:
            raise ValueError("OSHB archive contains no OSIS XML files")
        for name in names:
            root = ET.fromstring(archive.read(name))
            book = Path(name).stem
            for verse in root.iter(namespace + "verse"):
                locator = verse.get("osisID")
                if not locator:
                    raise ValueError(f"OSHB verse without osisID in {name}")
                context = " ".join(filter(None, (_text(word) for word in verse.findall(".//" + namespace + "w"))))
                for word in verse.findall(".//" + namespace + "w"):
                    form = _text(word)
                    if not form:
                        continue
                    occurrences.append(
                        (
                            form,
                            book,
                            f"{locator}#{word.get('id') or '?'}",
                            context,
                            _metadata(
                                book=book, verse=locator, source_word_id=word.get("id"),
                                lemma=word.get("lemma"), morphology=word.get("morph"),
                                unpointed_form=unpoint_hebrew(form),
                            ),
                        )
                    )
    return _aggregate_surface_records(
        "oshb_hebrew_proxy_v1", "oshb_v2_2_zip", "Hebrew", "Hebrew", occurrences
    )


def eligible_tcp_ids(index_path: Path, maximum_year: int = 1583) -> dict[str, dict[str, str]]:
    eligible = {}
    with index_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            years = tuple(map(int, _YEAR_RE.findall(row.get("Date", ""))))
            if row.get("Status") == "Free" and years and max(years) <= maximum_year:
                eligible[row["TCP"]] = row
    return eligible


def _eebo_document_metadata(root: ET.Element) -> dict[str, str]:
    values: dict[str, str] = {}
    for element in root.iter():
        tag = _local(element.tag)
        value = _text(element)
        if not value:
            continue
        if tag == "TITLE" and "title" not in values:
            values["title"] = value
        elif tag == "AUTHOR" and "author" not in values:
            values["author"] = value
        elif tag == "PUBPLACE" and "publication_place" not in values:
            values["publication_place"] = value
        elif tag == "IDNO" and element.get("TYPE", "").casefold() == "stc":
            values.setdefault("stc", value)
    return values


def _tei_text_with_uncertainty(element: ET.Element) -> str:
    parts = [element.text or ""]
    for child in element:
        tag = _local(child.tag)
        if tag == "GAP":
            parts.append(_UNCERTAIN_MARKER)
        elif tag == "UNCLEAR":
            parts.extend((
                _UNCERTAIN_MARKER,
                _tei_text_with_uncertainty(child),
                _UNCERTAIN_MARKER,
            ))
        else:
            parts.append(_tei_text_with_uncertainty(child))
        parts.append(child.tail or "")
    return "".join(parts)


def _eebo_visible_tokens(text: ET.Element) -> tuple[str, tuple[re.Match[str], ...], int]:
    body = " ".join(_tei_text_with_uncertainty(text).split())
    matches, excluded = [], 0
    for match in _TOKEN_RE.finditer(body):
        if (
            (match.start() > 0 and body[match.start() - 1] == _UNCERTAIN_MARKER)
            or (match.end() < len(body) and body[match.end()] == _UNCERTAIN_MARKER)
        ):
            excluded += 1
        else:
            matches.append(match)
    return body, tuple(matches), excluded


def parse_eebo_archives(
    index_path: Path,
    archive_paths: tuple[Path, ...],
    maximum_year: int = 1583,
) -> tuple[tuple[ExternalSourceRecord, ...], dict[str, int]]:
    eligible = eligible_tcp_ids(index_path, maximum_year)
    grouped: dict[str, dict[str, object]] = {}
    encountered: set[str] = set()
    non_english = malformed = damaged_excluded = 0
    for archive_path in archive_paths:
        with ZipFile(archive_path) as archive:
            for name in sorted(name for name in archive.namelist() if name.endswith(".xml")):
                tcp_id = Path(name).name.split(".", 1)[0]
                row = eligible.get(tcp_id)
                if row is None:
                    continue
                encountered.add(tcp_id)
                try:
                    root = ET.fromstring(archive.read(name))
                except ET.ParseError:
                    malformed += 1
                    continue
                languages = {
                    ((element.get("ID") or element.get("LANG") or _text(element) or "").casefold())
                    for element in root.iter()
                    if _local(element.tag) in {"LANGUSAGE", "LANGUAGE", "TEXT"}
                }
                if not any(value == "eng" or value.startswith("en") for value in languages):
                    non_english += 1
                    continue
                text = next((element for element in root.iter() if _local(element.tag) == "TEXT"), None)
                if text is None:
                    malformed += 1
                    continue
                body, token_matches, damaged = _eebo_visible_tokens(text)
                damaged_excluded += damaged
                document_metadata = _eebo_document_metadata(root)
                metadata = _metadata(
                    tcp_id=tcp_id, title=row.get("Title") or document_metadata.get("title"),
                    author=row.get("Author") or document_metadata.get("author"),
                    publication_year=row.get("Date"),
                    publication_place=document_metadata.get("publication_place"),
                    stc=row.get("STC") or document_metadata.get("stc"),
                )
                seen_in_document: set[str] = set()
                for token_index, match in enumerate(token_matches, start=1):
                    form = match.group()
                    item = grouped.setdefault(
                        form,
                        {
                            "count": 0, "documents": set(), "locators": [],
                            "contexts": [], "metadata": defaultdict(set),
                        },
                    )
                    item["count"] = int(item["count"]) + 1
                    documents = item["documents"]
                    assert isinstance(documents, set)
                    documents.add(tcp_id)
                    if len(item["locators"]) < 5:
                        item["locators"].append(f"{tcp_id}:token:{token_index}")
                    if len(item["contexts"]) < 3:
                        start, end = max(0, match.start() - 80), min(len(body), match.end() + 80)
                        item["contexts"].append(
                            body[start:end].replace(
                                _UNCERTAIN_MARKER, "⟦uncertain source span⟧"
                            )
                        )
                    if form not in seen_in_document:
                        combined = item["metadata"]
                        assert isinstance(combined, defaultdict)
                        for key, value in metadata:
                            combined[key].add(value)
                        seen_in_document.add(form)
    records = []
    for form, item in sorted(grouped.items()):
        documents = tuple(sorted(item["documents"]))
        combined = item["metadata"]
        records.append(
            ExternalSourceRecord(
                source_record_id=_record_id("eebo_tcp_pre1584_english", form),
                source_id="eebo_tcp_pre1584_english",
                artifact_id="tcp_phase1_bulk",
                form_kind="attested_surface",
                raw_form=form,
                language="English",
                script="Latin",
                locators=tuple(item["locators"]),
                document_ids=documents,
                contexts=tuple(item["contexts"]),
                token_frequency=int(item["count"]),
                document_frequency=len(documents),
                metadata=tuple(
                    (key, json.dumps(sorted(values), ensure_ascii=False))
                    for key, values in sorted(combined.items())
                ),
            )
        )
    records_tuple = tuple(records)
    return records_tuple, {
        "metadata_eligible_documents": len(eligible),
        "archive_documents_found": len(encountered),
        "english_documents": len({document for record in records_tuple for document in record.document_ids}),
        "non_english_documents": non_english,
        "malformed_or_textless_documents": malformed,
        "damaged_token_exclusions": damaged_excluded,
        "token_count": sum(record.token_frequency for record in records_tuple),
    }


def parse_eebo_comparison_forms(
    index_path: Path,
    archive_paths: tuple[Path, ...],
    maximum_year: int = 1583,
) -> tuple[tuple[ExternalComparisonForm, ...], dict[str, int]]:
    """Stream the complete EEBO arm directly into its sole comparison view."""

    eligible = eligible_tcp_ids(index_path, maximum_year)
    grouped: dict[str, dict[str, object]] = {}
    encountered: set[str] = set()
    english_documents: set[str] = set()
    non_english = malformed = raw_tokens = damaged_excluded = 0
    for archive_path in archive_paths:
        with ZipFile(archive_path) as archive:
            for name in sorted(name for name in archive.namelist() if name.endswith(".xml")):
                tcp_id = Path(name).name.split(".", 1)[0]
                row = eligible.get(tcp_id)
                if row is None:
                    continue
                encountered.add(tcp_id)
                try:
                    root = ET.fromstring(archive.read(name))
                except ET.ParseError:
                    malformed += 1
                    continue
                languages = {
                    ((element.get("ID") or element.get("LANG") or _text(element) or "").casefold())
                    for element in root.iter()
                    if _local(element.tag) in {"LANGUSAGE", "LANGUAGE", "TEXT"}
                }
                if not any(value == "eng" or value.startswith("en") for value in languages):
                    non_english += 1
                    continue
                text = next((element for element in root.iter() if _local(element.tag) == "TEXT"), None)
                if text is None:
                    malformed += 1
                    continue
                english_documents.add(tcp_id)
                body, token_matches, damaged = _eebo_visible_tokens(text)
                damaged_excluded += damaged
                document_metadata = _metadata(
                    tcp_id=tcp_id,
                    title=row.get("Title"),
                    author=row.get("Author"),
                    publication_year=row.get("Date"),
                    publication_place=_eebo_document_metadata(root).get("publication_place"),
                    stc=row.get("STC"),
                    archive=archive_path.name,
                )
                for token_index, match in enumerate(token_matches, start=1):
                    raw_tokens += 1
                    raw_form = match.group()
                    value = latin_alphabetic_casefold(raw_form)
                    if not value:
                        continue
                    item = grouped.setdefault(
                        value,
                        {
                            "count": 0, "documents": set(), "raw_forms": set(),
                            "locators": [], "contexts": [], "metadata": None,
                        },
                    )
                    item["count"] = int(item["count"]) + 1
                    item["documents"].add(tcp_id)
                    item["raw_forms"].add(raw_form)
                    if len(item["locators"]) < 3:
                        item["locators"].append(f"{tcp_id}:token:{token_index}")
                    if not item["contexts"]:
                        start, end = max(0, match.start() - 80), min(len(body), match.end() + 80)
                        item["contexts"].append(
                            body[start:end].replace(
                                _UNCERTAIN_MARKER, "⟦uncertain source span⟧"
                            )
                        )
                    if item["metadata"] is None:
                        item["metadata"] = document_metadata
    forms = []
    for value, item in sorted(grouped.items()):
        raw_forms = tuple(sorted(item["raw_forms"]))
        documents = item["documents"]
        forms.append(
            ExternalComparisonForm(
                comparison_form_id=_record_id(
                    "eebo_tcp_pre1584_english", LATIN_VIEW_ID, LATIN_VIEW_VERSION, value
                ),
                source_id="eebo_tcp_pre1584_english",
                form_kind="attested_surface",
                language="English",
                script="Latin",
                view_id=LATIN_VIEW_ID,
                view_version=LATIN_VIEW_VERSION,
                transformation_method="NFC; Unicode casefold; retain alphabetic characters",
                comparison_form=value,
                raw_forms=raw_forms,
                native_forms=raw_forms,
                source_record_ids=tuple(
                    _record_id("eebo_tcp_pre1584_english", raw_form)
                    for raw_form in raw_forms
                ),
                locators=tuple(item["locators"]),
                contexts=tuple(item["contexts"]),
                token_frequency=int(item["count"]),
                document_frequency=len(documents),
                metadata=tuple(item["metadata"] or ()),
            )
        )
    return tuple(forms), {
        "metadata_eligible_documents": len(eligible),
        "archive_documents_found": len(encountered),
        "english_documents": len(english_documents),
        "non_english_documents": non_english,
        "malformed_or_textless_documents": malformed,
        "damaged_token_exclusions": damaged_excluded,
        "token_count": raw_tokens,
        "raw_surface_types": sum(len(item["raw_forms"]) for item in grouped.values()),
    }


def create_eebo_population(
    source: HistoricalSource,
    index_path: Path,
    archive_paths: tuple[Path, ...],
) -> SourcePopulation:
    forms, audit = parse_eebo_comparison_forms(index_path, archive_paths)
    population = SourcePopulation(
        source_id=source.source_id,
        comparison_forms=forms,
        raw_record_count=audit["raw_surface_types"],
        raw_token_count=audit["token_count"],
        excluded_count=0,
        comparison_views=((LATIN_VIEW_ID, LATIN_VIEW_VERSION),),
        audit=tuple(sorted(audit.items())),
        snapshot=_write_comparison_snapshot(source.source_id, forms),
    )
    _write_population_index(source, population)
    return population


def records_to_comparison_forms(
    records: tuple[ExternalSourceRecord, ...],
    *,
    view_id: str,
    view_version: str,
    transformation_method: str,
) -> tuple[ExternalComparisonForm, ...]:
    transforms = {
        LATIN_VIEW_ID: latin_alphabetic_casefold,
        GREEK_VIEW_ID: greek_orthographic_transliteration,
        HEBREW_VIEW_ID: hebrew_written_transliteration,
    }
    transform = transforms.get(view_id)
    if transform is None:
        raise ValueError(f"unknown comparison view: {view_id}")
    grouped: dict[str, list[ExternalSourceRecord]] = defaultdict(list)
    for record in records:
        value = transform(record.raw_form)
        if value:
            grouped[value].append(record)
    forms = []
    for value, items in sorted(grouped.items()):
        source_id = items[0].source_id
        if any(item.source_id != source_id for item in items):
            raise ValueError("comparison views may not merge source arms")
        documents = {document for item in items for document in item.document_ids}
        forms.append(
            ExternalComparisonForm(
                comparison_form_id=_record_id(source_id, view_id, view_version, value),
                source_id=source_id,
                form_kind=items[0].form_kind,
                language=items[0].language,
                script=items[0].script,
                view_id=view_id,
                view_version=view_version,
                transformation_method=transformation_method,
                comparison_form=value,
                raw_forms=tuple(dict.fromkeys(item.raw_form for item in items)),
                native_forms=tuple(dict.fromkeys(item.raw_form for item in items)),
                source_record_ids=tuple(item.source_record_id for item in items),
                locators=tuple(dict.fromkeys(locator for item in items for locator in item.locators))[:10],
                contexts=tuple(dict.fromkeys(context for item in items for context in item.contexts))[:5],
                token_frequency=sum(item.token_frequency for item in items),
                document_frequency=len(documents),
                metadata=tuple(
                    (f"record:{item.source_record_id}", json.dumps(dict(item.metadata), ensure_ascii=False))
                    for item in items[:10]
                ),
            )
        )
    return tuple(forms)


def create_source_population(
    source: HistoricalSource,
    records: tuple[ExternalSourceRecord, ...],
    *,
    view_id: str,
    view_version: str,
    transformation_method: str,
    excluded_count: int = 0,
    audit: dict[str, int] | None = None,
) -> SourcePopulation:
    forms = records_to_comparison_forms(
        records,
        view_id=view_id,
        view_version=view_version,
        transformation_method=transformation_method,
    )
    snapshot = _write_comparison_snapshot(source.source_id, forms)
    population = SourcePopulation(
        source_id=source.source_id,
        comparison_forms=forms,
        raw_record_count=len(records),
        raw_token_count=sum(record.token_frequency for record in records),
        excluded_count=excluded_count,
        comparison_views=((view_id, view_version),),
        audit=tuple(sorted((audit or {}).items())),
        snapshot=snapshot,
    )
    _write_population_index(source, population)
    return population


def _write_comparison_snapshot(
    source_id: str,
    forms: tuple[ExternalComparisonForm, ...],
) -> DatasetSnapshot:
    staging = config.CACHE_ROOT / "datasets" / ".staging"
    staging.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{source_id}.", suffix=".jsonl.gz.part",
            dir=staging, delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            with gzip.GzipFile(
                filename="", fileobj=temporary, mode="wb", mtime=0
            ) as compressed:
                for form in forms:
                    compressed.write(
                        (json.dumps(
                            asdict(form), ensure_ascii=False, sort_keys=True,
                            separators=(",", ":"),
                        ) + "\n").encode()
                    )
            temporary.flush()
            os.fsync(temporary.fileno())
        digest, _ = sha256_file(temporary_path)
        destination = config.multisource_population_path(
            source_id, digest, compressed=True
        )
        if destination.exists():
            if sha256_file(destination)[0] != digest:
                raise RuntimeError(f"content-addressed snapshot mismatch: {destination}")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(temporary_path, destination)
            temporary_path = None
        return DatasetSnapshot(destination, digest, destination.stat().st_size, len(forms))
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def create_patten_comparison_population(source: HistoricalSource) -> SourcePopulation:
    primary = get_primary_artifact(source)
    secondary = get_artifact(source, "leme_representation")
    population = create_external_lexeme_snapshot(source, primary, secondary)
    raw_entries = load_raw_entries_jsonl(config.raw_dataset_path(source, primary))
    leme_entries = parse_patten_leme(config.artifact_cache_path(source, secondary)).entries
    evidence = build_patten_evidence_index(population.lexemes, raw_entries, leme_entries)
    records = tuple(
        ExternalSourceRecord(
            source_record_id=lexeme.external_lexeme_id,
            source_id=lexeme.source_id,
            artifact_id=lexeme.artifact_id,
            form_kind="dictionary_headword",
            raw_form=lexeme.source_form,
            language="English",
            script="Latin",
            locators=(lexeme.raw_source_locator,),
            document_ids=(lexeme.source_id,),
            contexts=tuple(
                value for value in (
                    evidence[lexeme.external_lexeme_id].tcp_entry_text,
                    *(item.explanation for item in evidence[lexeme.external_lexeme_id].leme),
                ) if value
            ),
            metadata=_metadata(
                raw_parent_headword=lexeme.source_headword,
                segment_index=lexeme.segment_index,
                segment_count=lexeme.segment_count,
                page_number=lexeme.page_number,
                page_facs=lexeme.page_facs,
                leme_correspondence=json.dumps(
                    [asdict(item) for item in evidence[lexeme.external_lexeme_id].leme],
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            ),
        )
        for lexeme in population.lexemes
    )
    return create_source_population(
        source,
        records,
        view_id=LATIN_VIEW_ID,
        view_version=LATIN_VIEW_VERSION,
        transformation_method="NFC; Unicode casefold; retain alphabetic characters",
        excluded_count=(
            population.audit.excluded_partially_legible
            + population.audit.excluded_gap_only
            + population.audit.excluded_other_unusable
            + population.audit.excluded_structurally_ambiguous
        ),
        audit={key: int(value) for key, value in asdict(population.audit).items()},
    )


def _population_index_path(source_id: str) -> Path:
    return config.CACHE_ROOT / "datasets" / "multisource_v1" / source_id / "population_index.json"


def _artifact_identity(source: HistoricalSource) -> list[dict[str, str | None]]:
    return [
        {
            "artifact_id": artifact.artifact_id,
            "version": artifact.upstream_version,
            "checksum": artifact.checksum,
            "importer_version": artifact.importer_version,
        }
        for artifact in source.artifacts
    ]


def _write_population_index(source: HistoricalSource, population: SourcePopulation) -> None:
    if population.snapshot is None:
        raise ValueError("source population has no snapshot")
    path = _population_index_path(source.source_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_id": source.source_id,
        "source_reader_version": SOURCE_READER_VERSION,
        "artifact_identity": _artifact_identity(source),
        "snapshot": asdict(population.snapshot),
        "raw_record_count": population.raw_record_count,
        "raw_token_count": population.raw_token_count,
        "excluded_count": population.excluded_count,
        "comparison_views": population.comparison_views,
        "audit": population.audit,
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def load_comparison_snapshot(path: Path) -> tuple[ExternalComparisonForm, ...]:
    opener = gzip.open if path.suffix == ".gz" else open
    forms = []
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                item = json.loads(line)
                for field in (
                    "raw_forms", "native_forms", "source_record_ids", "locators",
                    "contexts", "metadata",
                ):
                    item[field] = tuple(
                        tuple(value) if field == "metadata" else value
                        for value in item[field]
                    )
                forms.append(ExternalComparisonForm(**item))
            except (TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
                raise ValueError(f"malformed comparison snapshot line {line_number}: {path}") from exc
    return tuple(forms)


def load_cached_source_population(source: HistoricalSource) -> SourcePopulation | None:
    index_path = _population_index_path(source.source_id)
    if not index_path.is_file():
        return None
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    if (
        payload.get("source_reader_version") != SOURCE_READER_VERSION
        or payload.get("artifact_identity") != _artifact_identity(source)
    ):
        return None
    snapshot_data = payload["snapshot"]
    snapshot_path = Path(snapshot_data["path"])
    if not snapshot_path.is_file() or sha256_file(snapshot_path)[0] != snapshot_data["sha256"]:
        return None
    forms = load_comparison_snapshot(snapshot_path)
    snapshot = DatasetSnapshot(
        snapshot_path,
        snapshot_data["sha256"],
        int(snapshot_data["byte_size"]),
        int(snapshot_data["record_count"]),
    )
    if len(forms) != snapshot.record_count:
        raise ValueError(f"comparison snapshot count mismatch: {snapshot_path}")
    return SourcePopulation(
        source_id=source.source_id,
        comparison_forms=forms,
        raw_record_count=int(payload["raw_record_count"]),
        raw_token_count=int(payload["raw_token_count"]),
        excluded_count=int(payload["excluded_count"]),
        comparison_views=tuple(tuple(item) for item in payload["comparison_views"]),
        audit=tuple((key, int(value)) for key, value in payload["audit"]),
        snapshot=snapshot,
    )


def load_default_source_population(source_id: str) -> SourcePopulation:
    """Build one source arm from checksum-verified cached artifacts, offline."""

    manifest = load_source_manifest()
    source = get_source(manifest, source_id)
    cached = load_cached_source_population(source)
    if cached is not None:
        return cached
    if source_id == "leme_patten_1575":
        for artifact in source.artifacts:
            verify_cached_artifact(source, artifact)
        return create_patten_comparison_population(source)
    if source_id == "eebo_tcp_pre1584_english":
        index = get_primary_artifact(source)
        index_path = verify_cached_artifact(source, index).cache_path
        archive_paths = tuple(
            verify_cached_artifact(source, artifact).cache_path
            for artifact in source.artifacts
            if artifact.artifact_id.startswith("tcp_phase1_")
        )
        return create_eebo_population(source, index_path, archive_paths)
    artifact_path = verify_cached_artifact(
        source, get_primary_artifact(source)
    ).cache_path
    if source_id == "leme_salesbury_1547":
        return create_source_population(
            source, parse_salesbury_xml(artifact_path),
            view_id=LATIN_VIEW_ID, view_version=LATIN_VIEW_VERSION,
            transformation_method="NFC; Unicode casefold; retain alphabetic characters",
            excluded_count=3,
            audit={"structural_wordentries": 7019, "empty_form_entries": 3},
        )
    if source_id == "stephanus_tr_1550_greek":
        return create_source_population(
            source, parse_stephanus_zip(artifact_path),
            view_id=GREEK_VIEW_ID, view_version=GREEK_VIEW_VERSION,
            transformation_method=(
                "NFD; explicit Greek-letter romanization; final sigma=s; rough breathing=h; "
                "iota subscript=i; accents/smooth breathing/diaeresis removed"
            ),
        )
    if source_id == "vulgate_latin_proxy_v1":
        return create_source_population(
            source, parse_vulgate_usfm_zip(artifact_path),
            view_id=LATIN_VIEW_ID, view_version=LATIN_VIEW_VERSION,
            transformation_method="NFC; Unicode casefold; retain alphabetic characters",
        )
    if source_id == "oshb_hebrew_proxy_v1":
        return create_source_population(
            source, parse_oshb_zip(artifact_path),
            view_id=HEBREW_VIEW_ID, view_version=HEBREW_VIEW_VERSION,
            transformation_method=(
                "NFD; strip Hebrew combining marks; explicit written-consonant romanization; "
                "strip morpheme separators"
            ),
        )
    raise ValueError(f"no Milestone 3 reader for source: {source_id}")


def load_default_source_populations() -> tuple[SourcePopulation, ...]:
    return tuple(
        load_default_source_population(source_id)
        for source_id in (
            "leme_patten_1575", "eebo_tcp_pre1584_english", "leme_salesbury_1547",
            "stephanus_tr_1550_greek", "vulgate_latin_proxy_v1",
            "oshb_hebrew_proxy_v1",
        )
    )


__all__ = [
    "GREEK_VIEW_ID", "GREEK_VIEW_VERSION", "HEBREW_VIEW_ID", "HEBREW_VIEW_VERSION",
    "LATIN_VIEW_ID", "LATIN_VIEW_VERSION", "SourcePopulation", "create_source_population",
    "create_eebo_population", "create_patten_comparison_population",
    "load_cached_source_population", "load_comparison_snapshot",
    "load_default_source_population", "load_default_source_populations",
    "parse_eebo_comparison_forms",
    "eligible_tcp_ids", "greek_orthographic_transliteration",
    "hebrew_written_transliteration", "latin_alphabetic_casefold", "parse_eebo_archives",
    "parse_oshb_zip", "parse_salesbury_xml", "parse_stephanus_zip",
    "parse_vulgate_usfm_zip", "records_to_comparison_forms", "unpoint_hebrew",
]
