"""Canonical Enochian calibration against frozen Stephanus 1550 Greek."""

from __future__ import annotations

import csv
import hashlib
import json
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from rapidfuzz.distance import Levenshtein as RapidLevenshtein

from . import config
from .acquisition import sha256_file
from .canonical_source_null import PRIMARY_STATISTICS, calibrate_canonical_source
from .discovery import METRIC_VERSION, VIEW_VERSION, casefold_view
from .external_sources import (
    GREEK_VIEW_ID,
    GREEK_VIEW_VERSION,
    greek_orthographic_transliteration,
    load_comparison_snapshot,
)
from .higher_order_null import GENERATOR_VERSION, MODEL_ID as SECOND_ORDER_MODEL_ID
from .models import ExternalComparisonForm
from .null_calibration import (
    MASTER_SEED,
    _atomic_write,
    _csv_bytes,
    _git_commit,
    _npz_bytes,
    manifest_bytes,
)
from .populations import CanonicalPopulation, create_canonical_snapshot
from .sources import get_primary_artifact, get_source, load_source_manifest


EXPERIMENT_ID = "stephanus_greek_null_v1"
SOURCE_ID = "stephanus_tr_1550_greek"
DEFAULT_REPLICATES = 1_000
SEARCH_IMPLEMENTATION_VERSION = "exact_length_bucket_rapidfuzz_v1"


@dataclass(frozen=True, slots=True)
class FrozenGreekTarget:
    records: tuple[ExternalComparisonForm, ...]
    comparison_strings: tuple[str, ...]
    snapshot_path: Path
    snapshot_sha256: str
    raw_record_count: int
    raw_token_count: int
    excluded_count: int
    view_id: str
    view_version: str
    multisource_manifest_path: Path
    multisource_manifest_sha256: str
    artifact_identity: tuple[dict[str, object], ...]


@dataclass(frozen=True, slots=True)
class GreekNullArtifacts:
    manifest_path: Path
    real_baseline_path: Path
    replicate_summaries_path: Path
    global_summary_path: Path
    length_summary_path: Path
    candidate_calibration_path: Path
    maxima_path: Path
    observed_before_null_path: Path
    target_audit_path: Path
    manifest_sha256: str
    manifest: dict[str, object]


@dataclass(frozen=True, slots=True)
class LoadedGreekNull:
    manifest_path: Path
    manifest: dict[str, object]
    real_baseline_path: Path
    replicate_summaries_path: Path
    global_summary_path: Path
    length_summary_path: Path
    candidate_calibration_path: Path
    maxima_path: Path
    observed_before_null_path: Path
    target_audit_path: Path
    maxima: np.ndarray
    word_lengths: np.ndarray


def comparison_string_sha256(strings: tuple[str, ...]) -> str:
    return hashlib.sha256(("\n".join(strings) + "\n").encode()).hexdigest()


def _default_paths() -> tuple[Path, Path]:
    return (
        config.RUNS_ROOT / "multisource_exploratory_v1" / "run_manifest.json",
        config.CACHE_ROOT
        / "datasets"
        / "multisource_v1"
        / SOURCE_ID
        / "population_index.json",
    )


def load_frozen_greek_target(
    *,
    multisource_manifest_path: Path | None = None,
    population_index_path: Path | None = None,
) -> FrozenGreekTarget:
    """Load and verify the exact Greek transliteration strings from Milestone 3."""

    default_run, default_index = _default_paths()
    run_path = multisource_manifest_path or default_run
    index_path = population_index_path or default_index
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if run.get("experiment") != "multisource_exploratory_v1":
        raise ValueError(f"unexpected multisource manifest: {run_path}")
    run_hash = sha256_file(run_path)[0]
    summary_item = run["outputs"]["source_population_summary.csv"]
    summary_path = Path(summary_item["path"])
    if sha256_file(summary_path)[0] != summary_item["sha256"]:
        raise ValueError("Milestone 3 source-population summary checksum mismatch")
    with summary_path.open(encoding="utf-8", newline="") as stream:
        summary = next(
            (row for row in csv.DictReader(stream) if row["source_id"] == SOURCE_ID),
            None,
        )
    if summary is None:
        raise ValueError("Milestone 3 has no frozen Greek source arm")

    index = json.loads(index_path.read_text(encoding="utf-8"))
    snapshot = index["snapshot"]
    snapshot_path = Path(snapshot["path"])
    expected_view = ((GREEK_VIEW_ID, GREEK_VIEW_VERSION),)
    views = tuple(tuple(item) for item in index["comparison_views"])
    if views != expected_view:
        raise ValueError(f"unexpected frozen Greek comparison view: {views}")
    if (
        summary["population_sha256"] != snapshot["sha256"]
        or int(summary["clean_comparison_forms"]) != int(snapshot["record_count"])
        or json.loads(summary["comparison_views"]) != [list(expected_view[0])]
    ):
        raise ValueError("Greek population index differs from Milestone 3 summary")
    if sha256_file(snapshot_path)[0] != snapshot["sha256"]:
        raise ValueError("frozen Greek population checksum mismatch")
    records = load_comparison_snapshot(snapshot_path)
    strings = tuple(record.comparison_form for record in records)
    if (
        len(records) != int(snapshot["record_count"])
        or len(strings) != len(set(strings))
        or strings != tuple(sorted(strings))
        or any(
            record.source_id != SOURCE_ID
            or record.view_id != GREEK_VIEW_ID
            or record.view_version != GREEK_VIEW_VERSION
            for record in records
        )
    ):
        raise ValueError("frozen Greek comparison records violate their contract")
    if int(index["raw_token_count"]) != int(summary["raw_tokens"]):
        raise ValueError("Greek token count differs from Milestone 3 summary")
    return FrozenGreekTarget(
        records,
        strings,
        snapshot_path,
        str(snapshot["sha256"]),
        int(index["raw_record_count"]),
        int(index["raw_token_count"]),
        int(index["excluded_count"]),
        GREEK_VIEW_ID,
        GREEK_VIEW_VERSION,
        run_path,
        run_hash,
        tuple(index["artifact_identity"]),
    )


def stephanus_artifact_path() -> Path:
    source = get_source(load_source_manifest(), SOURCE_ID)
    return config.artifact_cache_path(source, get_primary_artifact(source))


def audit_greek_target(
    target: FrozenGreekTarget, artifact_path: Path
) -> dict[str, object]:
    """Audit native source characters independently of Enochian resemblance."""

    character_counts: Counter[str] = Counter()
    nonalphabetic_counts: Counter[str] = Counter()
    combining_counts: Counter[str] = Counter()
    uppercase = verse_lines = 0
    with ZipFile(artifact_path) as archive:
        names = sorted(
            name
            for name in archive.namelist()
            if "/textonly/unicode/" in name and name.endswith(".txt")
        )
        for name in names:
            for line in archive.read(name).decode("utf-8").splitlines():
                if not line or line.startswith("["):
                    continue
                _, separator, text = line.partition(" ")
                if not separator:
                    continue
                verse_lines += 1
                for character in text:
                    if character.isalpha():
                        character_counts[character.lower()] += 1
                        uppercase += int(character.isupper())
                    elif unicodedata.combining(character):
                        combining_counts[f"U+{ord(character):04X}"] += 1
                    else:
                        nonalphabetic_counts[
                            f"U+{ord(character):04X} {unicodedata.name(character, 'UNKNOWN')}"
                        ] += 1
    sample_indices = (0, len(target.records) // 4, len(target.records) // 2,
                      3 * len(target.records) // 4, len(target.records) - 1)
    samples = [
        {
            "native_greek": record.native_forms[0],
            "normalized_greek": unicodedata.normalize("NFD", record.native_forms[0].casefold()),
            "comparison_transliteration": record.comparison_form,
            "source_locator": record.locators[0],
        }
        for record in (target.records[index] for index in sample_indices)
    ]
    return {
        "audit_selection": "fixed quartile indices; independent of Enochian scoring",
        "book_file_count": len(names),
        "verse_line_count": verse_lines,
        "raw_token_count": target.raw_token_count,
        "native_type_count": target.raw_record_count,
        "comparison_type_count": len(target.comparison_strings),
        "transliteration_collision_count": target.raw_record_count
        - len(target.comparison_strings),
        "native_character_counts": dict(sorted(character_counts.items())),
        "combining_mark_counts": dict(sorted(combining_counts.items())),
        "nonalphabetic_source_counts": dict(sorted(nonalphabetic_counts.items())),
        "uppercase_character_count": uppercase,
        "final_sigma_count": character_counts.get("ς", 0),
        "medial_sigma_count": character_counts.get("σ", 0),
        "samples": samples,
        "view_definition": {
            "view_id": GREEK_VIEW_ID,
            "version": GREEK_VIEW_VERSION,
            "normalization": "NFD after Unicode casefold",
            "accents": "removed",
            "smooth_breathing": "removed",
            "rough_breathing": "h; rho uses rh",
            "diaeresis": "removed",
            "iota_subscript": "retained as appended i",
            "final_sigma": "s, identical to medial sigma",
            "punctuation": "ignored",
            "pronunciation_claim": False,
        },
        "implementation_bug_found": False,
    }


def _metadata_values(record: ExternalComparisonForm, key: str) -> tuple[str, ...]:
    values: list[str] = []
    for _, raw in record.metadata:
        value = json.loads(raw).get(key)
        if value is None:
            continue
        decoded = json.loads(value) if isinstance(value, str) and value.startswith("[") else value
        values.extend(decoded if isinstance(decoded, list) else [decoded])
    return tuple(sorted({str(item) for item in values}))


def _candidate_id(canonical_id: str, comparison_form_id: str) -> str:
    payload = f"{EXPERIMENT_ID}\0{canonical_id}\0{comparison_form_id}"
    return f"lexical_echo:{EXPERIMENT_ID}:" + hashlib.sha256(payload.encode()).hexdigest()


def _real_rows(
    canonical: CanonicalPopulation,
    target: FrozenGreekTarget,
    scores: np.ndarray,
    target_indices: np.ndarray,
    observed_pairs: set[tuple[str, str]],
) -> tuple[dict[str, object], ...]:
    rows = []
    for entry, score, target_index in zip(
        canonical.entries, scores, target_indices, strict=True
    ):
        enochian = str(casefold_view(entry.canonical_form).value)
        record = target.records[int(target_index)]
        verses = _metadata_values(record, "verse") or record.locators
        books = _metadata_values(record, "book")
        rows.append(
            {
                "candidate_id": _candidate_id(entry.canonical_id, record.comparison_form_id),
                "canonical_id": entry.canonical_id,
                "canonical_form": entry.canonical_form,
                "enochian_gloss_display": "; ".join(
                    sense.definition for sense in entry.senses
                ),
                "dictionary_senses_json": json.dumps(
                    [asdict(sense) for sense in entry.senses],
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                "word_length": len(enochian),
                "best_native_greek_form": record.native_forms[0],
                "best_greek_transliteration": record.comparison_form,
                "best_comparison_form_id": record.comparison_form_id,
                "raw_greek_forms_json": json.dumps(record.raw_forms, ensure_ascii=False),
                "native_greek_forms_json": json.dumps(record.native_forms, ensure_ascii=False),
                "edit_distance": int(
                    RapidLevenshtein.distance(enochian, record.comparison_form)
                ),
                "best_edit_similarity": float(score),
                "exact_match": float(score) == 1.0,
                "token_frequency": record.token_frequency,
                "document_frequency": record.document_frequency,
                "source_locators_json": json.dumps(verses),
                "source_books_json": json.dumps(books),
                "source_contexts_json": json.dumps(record.contexts, ensure_ascii=False),
                "source_context": record.contexts[0] if record.contexts else None,
                "comparison_view_id": record.view_id,
                "comparison_view_version": record.view_version,
                "candidate_status": (
                    "observed_before_greek_null"
                    if (enochian, record.comparison_form) in observed_pairs
                    else "algorithmic_post_calibration"
                ),
                "human_review_status": "",
                "candidate_class": "",
                "transmission_family_id": "",
                "source_specific_calibration": EXPERIMENT_ID,
                "notes": "",
            }
        )
    return tuple(rows)


def _identity(
    canonical_hash: str,
    target_hash: str,
    multisource_hash: str,
    freeze_hash: str,
    replicate_count: int,
    seed: int,
) -> str:
    payload = {
        "canonical_hash": canonical_hash,
        "target_hash": target_hash,
        "multisource_hash": multisource_hash,
        "freeze_hash": freeze_hash,
        "model": SECOND_ORDER_MODEL_ID,
        "generator_version": GENERATOR_VERSION,
        "metric_version": METRIC_VERSION,
        "view": [GREEK_VIEW_ID, GREEK_VIEW_VERSION],
        "replicate_count": replicate_count,
        "seed": seed,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def run_greek_null(
    canonical: CanonicalPopulation,
    target: FrozenGreekTarget,
    *,
    observed_before_null_path: Path,
    artifact_path: Path,
    replicate_count: int = DEFAULT_REPLICATES,
    master_seed: int = MASTER_SEED,
    workers: int = -1,
    batch_size: int = 128,
    output_directory: Path | None = None,
    timestamp: str | None = None,
    git_commit: str | None = None,
    progress: object | None = None,
) -> GreekNullArtifacts:
    """Run and persist the frozen canonical Greek calibration."""

    if canonical.snapshot is None:
        raise ValueError("content-addressed canonical snapshot is required")
    freeze_hash = sha256_file(observed_before_null_path)[0]
    with observed_before_null_path.open(encoding="utf-8", newline="") as stream:
        observed_rows = tuple(csv.DictReader(stream))
    if len(observed_rows) != 53 or len({row["canonical_id"] for row in observed_rows}) != 39:
        raise ValueError("unexpected pre-null Greek candidate freeze")
    observed_pairs = {
        (row["canonical_form"].casefold(), row["external_comparison_form"])
        for row in observed_rows
    }
    prior_seeds = prior_rejections = None
    english_manifest_path = (
        config.RUNS_ROOT / "eebo_english_null_v1" / "english_null_manifest.json"
    )
    prior_reference: dict[str, object] = {"performed": False}
    if english_manifest_path.is_file():
        english = json.loads(english_manifest_path.read_text(encoding="utf-8"))
        compatible = (
            english["canonical"]["snapshot_sha256"] == canonical.snapshot.sha256
            and english["generator"]["model_id"] == SECOND_ORDER_MODEL_ID
            and english["generator"]["version"] == GENERATOR_VERSION
            and english["master_seed"] == master_seed
            and english["replicate_count"] == replicate_count
        )
        if compatible:
            with np.load(Path(english["outputs"]["maxima"]["path"]), allow_pickle=False) as arrays:
                prior_seeds = arrays["child_seeds"].copy()
                prior_rejections = arrays["collision_rejections"].copy()
            prior_reference = {
                "performed": True,
                "manifest_path": str(english_manifest_path),
                "manifest_sha256": sha256_file(english_manifest_path)[0],
                "child_seeds_identical": True,
                "collision_rejections_identical": True,
            }
    callback = progress if callable(progress) else None
    calibration = calibrate_canonical_source(
        canonical,
        target.comparison_strings,
        replicate_count=replicate_count,
        master_seed=master_seed,
        workers=workers,
        batch_size=batch_size,
        previous_child_seeds=prior_seeds,
        previous_collision_rejections=prior_rejections,
        progress=callback,
    )
    baseline_rows = _real_rows(
        canonical,
        target,
        calibration.real_search.best_similarity,
        calibration.real_search.best_target_index,
        observed_pairs,
    )
    candidate_rows = tuple(
        {
            **row,
            "length_conditioned_tail_probability": float(tail),
            "same_length_fwer_probability": float(fwer),
        }
        for row, tail, fwer in zip(
            baseline_rows,
            calibration.tail_probabilities,
            calibration.same_length_fwer,
            strict=True,
        )
    )
    target_hash = comparison_string_sha256(target.comparison_strings)
    audit = audit_greek_target(target, artifact_path)
    output = output_directory or config.RUNS_ROOT / EXPERIMENT_ID
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "real_baseline": output / "greek_real_baseline.csv",
        "replicate_summaries": output / "greek_null_replicate_summaries.csv",
        "global_summary": output / "greek_global_summary.csv",
        "length_summary": output / "greek_length_summary.csv",
        "candidate_calibration": output / "greek_candidate_calibration.csv",
        "maxima": output / "greek_null_maxima.npz",
        "observed_before_null": output / "observed_before_greek_null.csv",
        "target_audit": output / "greek_target_audit.json",
    }
    hashes = {
        "real_baseline": _atomic_write(paths["real_baseline"], _csv_bytes(baseline_rows)),
        "replicate_summaries": _atomic_write(
            paths["replicate_summaries"], _csv_bytes(calibration.replicate_rows)
        ),
        "global_summary": _atomic_write(
            paths["global_summary"], _csv_bytes(calibration.global_rows)
        ),
        "length_summary": _atomic_write(
            paths["length_summary"], _csv_bytes(calibration.length_rows)
        ),
        "candidate_calibration": _atomic_write(
            paths["candidate_calibration"], _csv_bytes(candidate_rows)
        ),
        "maxima": _atomic_write(
            paths["maxima"],
            _npz_bytes(
                best_similarity=calibration.null_maxima,
                word_lengths=calibration.word_lengths,
                child_seeds=calibration.child_seeds,
                collision_rejections=calibration.collision_rejections,
            ),
            immutable=True,
        ),
        "observed_before_null": _atomic_write(
            paths["observed_before_null"], observed_before_null_path.read_bytes(), immutable=True
        ),
        "target_audit": _atomic_write(
            paths["target_audit"], manifest_bytes(audit), immutable=True
        ),
    }
    source = get_source(load_source_manifest(), SOURCE_ID)
    artifact = get_primary_artifact(source)
    manifest: dict[str, object] = {
        "schema_version": 1,
        "experiment": EXPERIMENT_ID,
        "methodological_status": "source_specific_canonical_only_orthographic_null_calibration",
        "generated_at": timestamp or datetime.now(UTC).isoformat(),
        "git_commit": git_commit or _git_commit(),
        "run_identity_sha256": _identity(
            canonical.snapshot.sha256,
            target_hash,
            target.multisource_manifest_sha256,
            freeze_hash,
            replicate_count,
            master_seed,
        ),
        "master_seed": master_seed,
        "replicate_count": replicate_count,
        "completed": True,
        "canonical": {
            "snapshot_sha256": canonical.snapshot.sha256,
            "word_count": len(canonical.entries),
            "population": "canonical_dictionary_only",
        },
        "greek_target": {
            "source_id": SOURCE_ID,
            "title": source.source_metadata.title,
            "artifact_id": artifact.artifact_id,
            "artifact_url": artifact.artifact_url,
            "artifact_version": artifact.upstream_version,
            "artifact_sha256": artifact.checksum.split(":", 1)[1] if artifact.checksum else None,
            "artifact_license": artifact.license,
            "artifact_path": str(artifact_path),
            "snapshot_path": str(target.snapshot_path),
            "snapshot_sha256": target.snapshot_sha256,
            "comparison_string_sha256": target_hash,
            "raw_token_count": target.raw_token_count,
            "raw_type_count": target.raw_record_count,
            "unique_comparison_count": len(target.comparison_strings),
            "excluded_count": target.excluded_count,
            "view_id": target.view_id,
            "view_version": target.view_version,
            "multisource_manifest_path": str(target.multisource_manifest_path),
            "multisource_manifest_sha256": target.multisource_manifest_sha256,
            "artifact_identity": list(target.artifact_identity),
            "target_correction_required": False,
        },
        "candidate_freeze": {
            "path": str(observed_before_null_path),
            "sha256": freeze_hash,
            "row_count": len(observed_rows),
            "distinct_canonical_count": len({row["canonical_id"] for row in observed_rows}),
            "criterion": "Enochian length >= 4 and edit similarity >= 0.80",
            "created_before_null_scoring": True,
        },
        "generator": {
            "model_id": SECOND_ORDER_MODEL_ID,
            "version": GENERATOR_VERSION,
            "smoothing": "none",
            "backoff": "none",
            "length_conditioning": "exact",
            "fixed": ["word count", "canonical length multiset", "within-replicate uniqueness"],
            "external_information_used": False,
            "total_collision_rejections": int(calibration.collision_rejections.sum()),
            "previous_reference_verification": prior_reference,
            "benchmark_structural_diagnostics": calibration.structural_validation,
        },
        "search": {
            "design": "full_exact_maxima",
            "metric": "normalized_levenshtein_similarity",
            "formula": "1 - edit_distance / max(len(left), len(right))",
            "metric_version": METRIC_VERSION,
            "enochian_view_id": "casefold",
            "enochian_view_version": VIEW_VERSION,
            "external_view_id": GREEK_VIEW_ID,
            "external_view_version": GREEK_VIEW_VERSION,
            "implementation": SEARCH_IMPLEMENTATION_VERSION,
            "reference_agreement": True,
            "semantic_or_lemma_inputs_used": False,
            "substitution_variants_used": False,
            "lingpy_used": False,
        },
        "primary_statistics": list(PRIMARY_STATISTICS),
        "real_statistics": calibration.real_statistics,
        "global_calibration": list(calibration.global_rows),
        "length_calibration": list(calibration.length_rows),
        "performance": calibration.performance,
        "outputs": {
            name: {
                "path": str(path),
                "sha256": hashes[name],
                **({"shape": list(calibration.null_maxima.shape)} if name == "maxima" else {}),
            }
            for name, path in paths.items()
        },
    }
    manifest_path = output / "greek_null_manifest.json"
    manifest_hash = _atomic_write(manifest_path, manifest_bytes(manifest))
    return GreekNullArtifacts(
        manifest_path,
        paths["real_baseline"],
        paths["replicate_summaries"],
        paths["global_summary"],
        paths["length_summary"],
        paths["candidate_calibration"],
        paths["maxima"],
        paths["observed_before_null"],
        paths["target_audit"],
        manifest_hash,
        manifest,
    )


def run_default_greek_null(**kwargs: object) -> GreekNullArtifacts:
    return run_greek_null(
        create_canonical_snapshot(),
        load_frozen_greek_target(),
        observed_before_null_path=(
            config.PROJECT_ROOT
            / "investigations"
            / "lexical_echoes"
            / "observed_before_greek_null.csv"
        ),
        artifact_path=stephanus_artifact_path(),
        **kwargs,
    )


def load_greek_null_run(manifest_path: Path | None = None) -> LoadedGreekNull:
    path = manifest_path or config.RUNS_ROOT / EXPERIMENT_ID / "greek_null_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("experiment") != EXPERIMENT_ID or not manifest.get("completed"):
        raise ValueError(f"unexpected or incomplete Greek-null manifest: {path}")

    def verified(name: str) -> Path:
        item = manifest["outputs"][name]
        output = Path(item["path"])
        if sha256_file(output)[0] != item["sha256"]:
            raise ValueError(f"Greek-null output checksum mismatch: {output}")
        return output

    baseline = verified("real_baseline")
    replicates = verified("replicate_summaries")
    global_summary = verified("global_summary")
    length_summary = verified("length_summary")
    candidates = verified("candidate_calibration")
    maxima_path = verified("maxima")
    observed = verified("observed_before_null")
    audit = verified("target_audit")
    with np.load(maxima_path, allow_pickle=False) as arrays:
        maxima = arrays["best_similarity"].copy()
        lengths = arrays["word_lengths"].copy()
    return LoadedGreekNull(
        path, manifest, baseline, replicates, global_summary, length_summary,
        candidates, maxima_path, observed, audit, maxima, lengths
    )


__all__ = [
    "DEFAULT_REPLICATES",
    "EXPERIMENT_ID",
    "FrozenGreekTarget",
    "GreekNullArtifacts",
    "LoadedGreekNull",
    "SOURCE_ID",
    "audit_greek_target",
    "comparison_string_sha256",
    "load_frozen_greek_target",
    "load_greek_null_run",
    "run_default_greek_null",
    "run_greek_null",
    "stephanus_artifact_path",
]
