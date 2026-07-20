from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping

from enochian_lm.common.sqlite_bootstrap import sqlite3


def _field(entry: object, name: str, default: object = "") -> object:
    if isinstance(entry, Mapping):
        return entry.get(name, default)
    return getattr(entry, name, default)


def cluster_signature(entries: Iterable[object] | None) -> str:
    """Fingerprint the exact words and definitions supplied to one analysis."""

    members: list[tuple[str, str, str]] = []
    for entry in entries or []:
        normalized = str(
            _field(entry, "normalized")
            or _field(entry, "source_word")
            or _field(entry, "word")
            or ""
        ).strip().lower()
        definition = str(_field(entry, "definition") or "").strip()
        enhanced = str(
            _field(entry, "enhanced_definition")
            or _field(entry, "enhanced_def")
            or ""
        ).strip()
        if normalized or definition or enhanced:
            members.append((normalized, definition, enhanced))

    serialized = json.dumps(
        sorted(members),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def load_completed_cluster_checkpoints(
    db: sqlite3.Connection,
    *,
    root: str,
    queue_cycle: int,
) -> dict[str, dict[str, object]]:
    """Load completed fingerprints, deriving them for pre-upgrade rows."""

    cursor = db.cursor()
    try:
        rows = cursor.execute(
            """
            SELECT c.cluster_id,
                   c.run_id,
                   c.cluster_index,
                   c.cluster_signature,
                   c.created_at
            FROM clusters AS c
            JOIN runs AS r ON r.run_id = c.run_id
            WHERE lower(c.ngram) = ?
              AND COALESCE(r.queue_cycle, 0) = ?
            ORDER BY c.created_at ASC, c.cluster_id ASC
            """,
            (str(root or "").strip().lower(), int(queue_cycle)),
        ).fetchall()
    except sqlite3.Error:
        return {}

    checkpoints: dict[str, dict[str, object]] = {}
    for row in rows:
        cluster_id = int(row[0])
        signature = str(row[3] or "").strip()
        if not signature:
            try:
                raw_rows = cursor.execute(
                    """
                    SELECT source_word, definition, enhanced_def
                    FROM raw_defs
                    WHERE cluster_id = ?
                    ORDER BY source_word, definition, enhanced_def
                    """,
                    (cluster_id,),
                ).fetchall()
            except sqlite3.Error:
                raw_rows = []
            if raw_rows:
                signature = cluster_signature(
                    [
                        {
                            "normalized": raw[0],
                            "definition": raw[1],
                            "enhanced_definition": raw[2],
                        }
                        for raw in raw_rows
                    ]
                )
        if not signature:
            continue
        checkpoints[signature] = {
            "cluster_id": cluster_id,
            "run_id": str(row[1]),
            "cluster_index": int(row[2]),
            "created_at": str(row[4] or ""),
        }
    return checkpoints
