#!/usr/bin/env python3
"""
init_insights_db.py

Initializes (or gently migrates) the insights database used by the ELM debate/solo pipelines.

Design choices per request:
- **No FTS** anywhere (SQLite 3.37.2; json1 may or may not be present).
- Keep the column name **cohesion** (do not rename to semantic_cohesion).
- Provide a **clusters_processed VIEW** that mirrors `clusters` and filters to rows
  whose `glossator_def` is non-empty and (ideally) valid JSON. If JSON1 is available,
  we require `json_valid(glossator_def)=1`; otherwise we fall back to a conservative
  heuristic (starts with '{' and not an error prefix).
- Create schemas for both **solo** and **debate** variants; we infer the variant from
  the DB pathname (contains "solo" → solo; otherwise debate).

The script is idempotent and safe to re-run.
"""
from __future__ import annotations
from os import PathLike
import json
import os
from pathlib import Path

from enochian_lm.common.sqlite_bootstrap import sqlite3
from enochian_lm.common.config import get_config_paths

INTERPRETATION_DIR = Path(__file__).resolve().parents[1] / "interpretation"

# -------------------------
# Paths
# -------------------------


def DB_PATH(file_name: str = "debate_derived_definitions.sqlite3") -> str:
    """Build an absolute path into your repo's data/ directory.

    Example overrides:
        DB_PATH("raw_solo_analysis_derived_definitions.sqlite3")
        DB_PATH("processed_debate_derived_definitions.sqlite3")
    """
    return str((INTERPRETATION_DIR / file_name).resolve())


# -------------------------
# Helpers
# -------------------------


def _open(db_path: str | PathLike[str]) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    return conn


def _table_or_view_exists(conn: sqlite3.Connection, name: str) -> bool:
    cur = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name = ? LIMIT 1;",
        (name,),
    )
    return cur.fetchone() is not None


def _index_exists(conn: sqlite3.Connection, name: str) -> bool:
    cur = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ? LIMIT 1;",
        (name,),
    )
    return cur.fetchone() is not None


def _columns(
    conn: sqlite3.Connection, table: str
) -> dict[str, tuple[int, str, int, int, str]]:
    """Return PRAGMA table_info columns mapping: {name: (cid, name, type, notnull, dflt_value, pk)}"""
    rows = conn.execute(f"PRAGMA table_info({table});").fetchall()
    return {r[1]: r for r in rows}


def _add_column_if_missing(
    conn: sqlite3.Connection, table: str, col: str, decl: str
) -> None:
    cols = _columns(conn, table)
    if col not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl};")


def _create_index_if_missing(conn: sqlite3.Connection, name: str, ddl: str) -> None:
    if not _index_exists(conn, name):
        conn.execute(ddl)


def _has_json1(conn: sqlite3.Connection) -> bool:
    try:
        row = conn.execute("SELECT json_valid('{\"a\":1}')").fetchone()
        return bool(row and row[0] == 1)
    except sqlite3.Error:
        return False


def _load_dictionary_entries() -> list[tuple[str, str, str, int, str | None, int]]:
    dict_path = get_config_paths()["dictionary"]
    if not dict_path.exists():
        raise FileNotFoundError(f"dictionary.json not found at {dict_path}")
    raw = json.loads(dict_path.read_text())
    if not isinstance(raw, list):
        raise ValueError("dictionary.json must be a list of entries")
    rows: list[tuple[str, str, str, int, str | None, int]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        word = (entry.get("word") or "").strip()
        normalized = (entry.get("normalized") or word).strip()
        if not word or not normalized:
            continue
        is_original_canon = 1 if entry.get("canon_word") else 0
        senses = entry.get("senses") or []
        if not senses:
            definition = (entry.get("definition") or "").strip()
            if definition:
                citations = entry.get("key_citations")
                rows.append(
                    (
                        word,
                        normalized,
                        definition,
                        1,
                        json.dumps(citations) if citations else None,
                        is_original_canon,
                    )
                )
            continue
        for idx, sense in enumerate(senses, start=1):
            if not isinstance(sense, dict):
                continue
            definition = (
                sense.get("definition") or entry.get("definition") or ""
            ).strip()
            if not definition:
                continue
            sense_id = sense.get("sense_id") or idx
            citations = sense.get("key_citations") or entry.get("key_citations")
            rows.append(
                (
                    word,
                    normalized,
                    definition,
                    int(sense_id),
                    json.dumps(citations) if citations else None,
                    is_original_canon,
                )
            )
    return rows


# -------------------------
# Schema DDL (fresh create)
# -------------------------

CLUSTERS_DEBATE = """
CREATE TABLE IF NOT EXISTS clusters (
  cluster_id            INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id                TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
  ngram                 TEXT NOT NULL,
  cluster_index         INTEGER NOT NULL,
  cluster_size          INTEGER,
  sem_count             INTEGER,
  idx_count             INTEGER,
  overlap_count         INTEGER,
  action                TEXT,
  reason                TEXT,
  model                 TEXT,
  proposal              TEXT,
  critique              TEXT,
  defense               TEXT,
  adjudicator_rounds    TEXT,
  skeptic_rounds        TEXT,
  linguist_rounds       TEXT,
  glossator_prompt      TEXT,
  glossator_def         TEXT,
  verdict               TEXT,
  derivational_validity REAL,
  rebuttal_resilience   REAL,
  semantic_cohesion     REAL,
  cohesion              REAL,
  semantic_coverage     REAL,
  best_config           TEXT,
  cluster_signature     TEXT,
  residual_explained    REAL,
  residual_ratio        REAL,
  residual_headline     TEXT,
  residual_focus_prompt TEXT,
  created_at            TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  UNIQUE (run_id, ngram, cluster_index)
);

CREATE TABLE IF NOT EXISTS root_residual_semantics (
  run_id         TEXT NOT NULL,
  residual       TEXT NOT NULL,
  parent_word    TEXT NOT NULL,
  group_idx      INTEGER NOT NULL,
  group_size     INTEGER NOT NULL,
  sem_count             INTEGER,
  idx_count             INTEGER,
  overlap_count         INTEGER,
  model                 TEXT,
  proposal              TEXT,
  critique              TEXT,
  defense               TEXT,
  adjudicator_rounds    TEXT,
  skeptic_rounds        TEXT,
  linguist_rounds       TEXT,
  glossator_prompt      TEXT,
  glossator_def         TEXT,
  derivational_validity REAL,
  rebuttal_resilience   REAL,
  semantic_cohesion     REAL,
  cohesion              REAL,
  semantic_coverage     REAL,
  residual_explained    REAL,
  residual_ratio        REAL,
  residual_headline     TEXT,
  residual_focus_prompt TEXT,
  created_at            TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
"""

CLUSTERS_SOLO = """
CREATE TABLE IF NOT EXISTS clusters (
  cluster_id            INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id                TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
  ngram                 TEXT NOT NULL,
  cluster_index         INTEGER NOT NULL,
  cluster_size          INTEGER,
  sem_count             INTEGER,
  idx_count             INTEGER,
  overlap_count         INTEGER,
  action                TEXT,
  reason                TEXT,
  model                 TEXT,
  glossator_prompt      TEXT,
  glossator_def         TEXT,
  verdict               TEXT,
  cohesion              REAL,
  semantic_coverage     REAL,
  best_config           TEXT,
  cluster_signature     TEXT,
  residual_explained    REAL,
  residual_ratio        REAL,
  residual_headline     TEXT,
  residual_focus_prompt TEXT,
  created_at            TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  UNIQUE (run_id, ngram, cluster_index)
);

CREATE TABLE IF NOT EXISTS root_residual_semantics (
  run_id         TEXT NOT NULL,
  residual       TEXT NOT NULL,
  parent_word    TEXT NOT NULL,
  group_idx      INTEGER NOT NULL,
  group_size     INTEGER NOT NULL,
  sem_count             INTEGER,
  idx_count             INTEGER,
  overlap_count         INTEGER,
  model                 TEXT,
  glossator_prompt      TEXT,
  glossator_def         TEXT,
  derivational_validity REAL,
  rebuttal_resilience   REAL,
  semantic_cohesion     REAL,
  cohesion              REAL,
  semantic_coverage     REAL,
  residual_explained    REAL,
  residual_ratio        REAL,
  residual_headline     TEXT,
  residual_focus_prompt TEXT,
  created_at            TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
"""

SCHEMA_CREATE = f"""
PRAGMA foreign_keys = ON;

-- 0) Runs: batch-level metadata
CREATE TABLE IF NOT EXISTS runs (
  run_id        TEXT PRIMARY KEY,
  run_name      TEXT,
  engine        TEXT CHECK (engine IN ('debate','solo')) NOT NULL DEFAULT 'debate',
  embedder      TEXT,
  env_json      TEXT,
  phase         TEXT NOT NULL DEFAULT 'translation',
  queue_cycle   INTEGER NOT NULL DEFAULT 0,
  created_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

-- 1) Clusters per variant
[[[CLUSTERS_BLOCK]]]

-- 2) Raw definitions (optional, kept for provenance)
CREATE TABLE IF NOT EXISTS raw_defs (
  def_id        INTEGER PRIMARY KEY AUTOINCREMENT,
  cluster_id    INTEGER NOT NULL REFERENCES clusters(cluster_id) ON DELETE CASCADE,
  source_word   TEXT    NOT NULL,
  variant       TEXT    NOT NULL,
  definition    TEXT    NOT NULL,
  enhanced_def  TEXT,
  fasttext      REAL,
  similarity    REAL,
  tier          TEXT,
  created_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  UNIQUE (cluster_id, source_word, definition)
);

CREATE TABLE IF NOT EXISTS residual_details (
  residual_id        INTEGER PRIMARY KEY AUTOINCREMENT,
  cluster_id         INTEGER NOT NULL REFERENCES clusters(cluster_id) ON DELETE CASCADE,
  residual_span      TEXT,
  normalized         TEXT    NOT NULL,
  definition         TEXT,
  coverage_ratio     REAL,
  residual_ratio     REAL,
  avg_confidence     REAL,
  uncovered_json     TEXT,
  low_conf_json      TEXT,
  created_at         TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE TABLE IF NOT EXISTS roots_via_subtraction (
  host_word                TEXT NOT NULL,
  host_definition          TEXT,
  host_source              TEXT,
  host_cluster_id          INTEGER REFERENCES clusters(cluster_id) ON DELETE SET NULL,
  target_residual          TEXT NOT NULL,
  known_roots              TEXT,
  known_root_cluster_ids   TEXT,
  residual_definition      TEXT,
  confidence               REAL,
  manual_notes             TEXT,
  model                    TEXT,
  proposal                 TEXT,
  critique                 TEXT,
  defense                  TEXT,
  adjudicator_rounds       TEXT,
  skeptic_rounds           TEXT,
  linguist_rounds          TEXT,
  glossator_prompt         TEXT,
  glossator_def            TEXT,
  verdict                  TEXT,
  updated_at               TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE TABLE IF NOT EXISTS dictionary (
  word       TEXT NOT NULL,
  normalized TEXT NOT NULL,
  definition TEXT NOT NULL,
  sense_id   INTEGER NOT NULL,
  citations  TEXT,
  is_original_canon INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (normalized, sense_id)
);

CREATE TABLE IF NOT EXISTS citations (
  citation_id   INTEGER PRIMARY KEY AUTOINCREMENT,
  def_id        INTEGER NOT NULL REFERENCES raw_defs(def_id) ON DELETE CASCADE,
  location      TEXT,
  context       TEXT
);


CREATE TABLE IF NOT EXISTS skips (
  skip_id       INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id        TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
  ngram         TEXT NOT NULL,
  cluster_index INTEGER,
  reason_code   TEXT,
  sem_count     INTEGER,
  idx_count     INTEGER,
  overlap_count INTEGER,
  created_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE TABLE IF NOT EXISTS preanalysis_runs (
  preanalysis_id   INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id           TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
  stage            TEXT NOT NULL CHECK(stage IN ('initial','subsequent')),
  trusted_count    INTEGER NOT NULL DEFAULT 0,
  notes            TEXT,
  created_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE TABLE IF NOT EXISTS preanalysis_seeds (
  seed_id          INTEGER PRIMARY KEY AUTOINCREMENT,
  preanalysis_id   INTEGER NOT NULL REFERENCES preanalysis_runs(preanalysis_id) ON DELETE CASCADE,
  ngram            TEXT NOT NULL,
  status           TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','completed','skipped')),
  analytics_payload TEXT,
  last_run_id      TEXT,
  created_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  updated_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  UNIQUE(preanalysis_id, ngram)
);


-- llm jobs
CREATE TABLE IF NOT EXISTS llm_job (
  job_id       INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id       TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
  prompt_hash  TEXT UNIQUE,
  role         TEXT,               -- Glossator | Adjudicator | Skeptic | etc
  model        TEXT,
  base_url     TEXT,
  temperature  REAL,
  system_prompt TEXT,
  user_prompt  TEXT,
  request_json TEXT,               -- full request payload (safe to store)
  response_text TEXT,              -- final text (non-streamed we’d use usage JSON too)
  tokens_in    INTEGER,
  tokens_out   INTEGER,
  cost_usd     REAL,
  status       TEXT,               -- queued|ok|cached|failed
  error        TEXT,
  created_at   TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  finished_at  TEXT
);

CREATE TABLE IF NOT EXISTS morph_hypotheses (
  hyp_id           INTEGER PRIMARY KEY AUTOINCREMENT,
  morph            TEXT NOT NULL,          -- the residual (e.g., PSAD)
  source_word      TEXT NOT NULL,          -- the composite word that revealed it (e.g., NAZPSAD)
  anchor           TEXT,                   -- chosen anchor morph inside source_word (e.g., NAZ)
  seed_glosses     TEXT,                   -- JSON array of NN seed gloss labels (optional)
  proposed_gloss   TEXT,                   -- model-proposed 1-line gloss
  rationale        TEXT,                   -- model rationale (optional)
  delta_cosine     REAL,                   -- similarity quality metric for Δ→seed (optional)
  residual_before  REAL,                   -- from residual_details
  residual_after   REAL,                   -- recomputed after injecting morph temporarily
  accepted         INTEGER,                -- 0/1 gate
  created_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  UNIQUE(morph, source_word)
);

-- Helpful indexes (no FTS)
CREATE INDEX IF NOT EXISTS idx_clusters_ngram       ON clusters(ngram);
CREATE INDEX IF NOT EXISTS idx_clusters_run_ngram   ON clusters(run_id, ngram);
CREATE INDEX IF NOT EXISTS idx_raw_defs_cluster     ON raw_defs(cluster_id);
CREATE INDEX IF NOT EXISTS idx_raw_defs_source      ON raw_defs(source_word);
CREATE INDEX IF NOT EXISTS idx_residual_details_cluster ON residual_details(cluster_id);
CREATE INDEX IF NOT EXISTS idx_citations_def        ON citations(def_id);
CREATE INDEX IF NOT EXISTS idx_skips_run_ngram      ON skips(run_id, ngram);
CREATE INDEX IF NOT EXISTS idx_llm_job_run          ON llm_job(run_id);
CREATE INDEX IF NOT EXISTS idx_rvs_target_residual  ON roots_via_subtraction(target_residual);
CREATE INDEX IF NOT EXISTS idx_rvs_host_word        ON roots_via_subtraction(host_word);
CREATE INDEX IF NOT EXISTS idx_rvs_host_cluster_id  ON roots_via_subtraction(host_cluster_id);
CREATE INDEX IF NOT EXISTS idx_rvs_verdict          ON roots_via_subtraction(verdict);

-- Convenience view of rows that have a non-empty definition (regardless of verdict)
CREATE VIEW IF NOT EXISTS accepted_clusters AS
SELECT cluster_id, ngram, glossator_def
FROM clusters
WHERE TRIM(COALESCE(glossator_def, '')) <> '';
"""

# -------------------------
# VIEW builders (JSON-valid filter if available)
# -------------------------

_DEF_VIEW_SOLO_JSON = """
CREATE VIEW IF NOT EXISTS clusters_processed AS
SELECT
  cluster_id,
  run_id,
  ngram,
  cluster_index,
  cluster_size,
  sem_count,
  idx_count,
  overlap_count,
  action,
  reason,
  model,
  glossator_prompt,
  glossator_def,
  LOWER(COALESCE(json_extract(glossator_def, '$.EVALUATION'), '')) AS verdict,
  cohesion,
  semantic_coverage,
  best_config,
  residual_explained,
  residual_ratio,
  residual_headline,
  residual_focus_prompt,
  created_at
FROM clusters
WHERE TRIM(COALESCE(glossator_def, '')) <> ''
  AND json_valid(glossator_def) = 1;
"""

_DEF_VIEW_DEBATE_JSON = """
CREATE VIEW IF NOT EXISTS clusters_processed AS
SELECT
  cluster_id,
  run_id,
  ngram,
  cluster_index,
  cluster_size,
  sem_count,
  idx_count,
  overlap_count,
  action,
  reason,
  model,
  proposal,
  critique,
  defense,
  adjudicator_rounds,
  skeptic_rounds,
  linguist_rounds,
  glossator_prompt,
  glossator_def,
  LOWER(COALESCE(json_extract(glossator_def, '$.EVALUATION'), '')) AS verdict,
  derivational_validity,
  rebuttal_resilience,
  semantic_cohesion,
  cohesion,
  semantic_coverage,
  best_config,
  residual_explained,
  residual_ratio,
  residual_headline,
  residual_focus_prompt,
  created_at
FROM clusters
WHERE TRIM(COALESCE(glossator_def, '')) <> ''
  AND json_valid(glossator_def) = 1;
"""

# Fallback when JSON1 is not available.
# Heuristic: leading '{' and not an error prefix.
_DEF_VIEW_SOLO_HEUR = """
CREATE VIEW IF NOT EXISTS clusters_processed AS
SELECT
  cluster_id,
  run_id,
  ngram,
  cluster_index,
  cluster_size,
  sem_count,
  idx_count,
  overlap_count,
  action,
  reason,
  model,
  glossator_prompt,
  glossator_def,
  LOWER(COALESCE(verdict, '')) AS verdict,
  cohesion,
  semantic_coverage,
  best_config,
  residual_explained,
  residual_ratio,
  residual_headline,
  residual_focus_prompt,
  created_at
FROM clusters
WHERE TRIM(COALESCE(glossator_def, '')) <> ''
  AND TRIM(glossator_def) GLOB '{*}'
  AND glossator_def NOT LIKE '[ERROR]%'
  AND glossator_def NOT LIKE 'ERROR%';
"""

_DEF_VIEW_DEBATE_HEUR = """
CREATE VIEW IF NOT EXISTS clusters_processed AS
SELECT
  cluster_id,
  run_id,
  ngram,
  cluster_index,
  cluster_size,
  sem_count,
  idx_count,
  overlap_count,
  action,
  reason,
  model,
  proposal,
  critique,
  defense,
  adjudicator_rounds,
  skeptic_rounds,
  linguist_rounds,
  glossator_prompt,
  glossator_def,
  LOWER(COALESCE(verdict, '')) AS verdict,
  derivational_validity,
  rebuttal_resilience,
  semantic_cohesion,
  cohesion,
  semantic_coverage,
  best_config,
  residual_explained,
  residual_ratio,
  residual_headline,
  residual_focus_prompt,
  created_at
FROM clusters
WHERE TRIM(COALESCE(glossator_def, '')) <> ''
  AND TRIM(glossator_def) GLOB '{*}'
  AND glossator_def NOT LIKE '[ERROR]%'
  AND glossator_def NOT LIKE 'ERROR%';
"""

_ROOT_GLOSSES_VIEW = """
-- Drop dependents first (avoid broken view references)
DROP VIEW IF EXISTS root_attachment_profile;
DROP VIEW IF EXISTS root_evidence_examples;
DROP VIEW IF EXISTS roots_via_subtraction_accepted_roots;
DROP VIEW IF EXISTS root_glosses;

CREATE VIEW root_glosses AS
SELECT
  LOWER(TRIM(COALESCE(
    json_extract(glossator_def, '$.ROOT'),
    json_extract(glossator_def, '$.root')
  ))) AS root,

  LOWER(TRIM(COALESCE(
    json_extract(glossator_def, '$.EVALUATION'),
    json_extract(glossator_def, '$.evaluation'),
    json_extract(glossator_def, '$.VERDICT'),
    json_extract(glossator_def, '$.verdict'),
    ''
  ))) AS evaluation,

  COALESCE(
    json_extract(glossator_def, '$.DEFINITION'),
    json_extract(glossator_def, '$.definition')
  ) AS definition,

  COALESCE(
    json_extract(glossator_def, '$.REASON'),
    json_extract(glossator_def, '$.reason')
  ) AS reason,

  COALESCE(
    json_extract(glossator_def, '$.DECODING_GUIDE'),
    json_extract(glossator_def, '$.decoding_guide')
  ) AS decoding_guide,

  COALESCE(
    json_extract(glossator_def, '$.SEMANTIC_CORE'),
    json_extract(glossator_def, '$.semantic_core')
  ) AS semantic_core,

  COALESCE(
    json_extract(glossator_def, '$.NEGATIVE_CONTRAST'),
    json_extract(glossator_def, '$.negative_contrast')
  ) AS negative_contrast,

  -- Optional but useful to have
  COALESCE(
    json_extract(glossator_def, '$.EXAMPLE'),
    json_extract(glossator_def, '$.example')
  ) AS examples_json,

  COALESCE(
    json_extract(glossator_def, '$.CONTRIBUTION'),
    json_extract(glossator_def, '$.contribution')
  ) AS contribution_json,

  -- POS_BIAS: your JSON uses nounness/modifier/verbness (lowercase)
  COALESCE(
    json_extract(glossator_def, '$.POS_BIAS.nounness'),
    json_extract(glossator_def, '$.pos_bias.nounness'),
    json_extract(glossator_def, '$.POS_BIAS.NOUNNESS'),
    json_extract(glossator_def, '$.pos_bias.NOUNNESS')
  ) AS pos_bias_nounness,

  COALESCE(
    json_extract(glossator_def, '$.POS_BIAS.modifier'),
    json_extract(glossator_def, '$.pos_bias.modifier'),
    json_extract(glossator_def, '$.POS_BIAS.MODIFIER'),
    json_extract(glossator_def, '$.pos_bias.MODIFIER')
  ) AS pos_bias_modifier,

  COALESCE(
    json_extract(glossator_def, '$.POS_BIAS.verbness'),
    json_extract(glossator_def, '$.pos_bias.verbness'),
    json_extract(glossator_def, '$.POS_BIAS.VERBNESS'),
    json_extract(glossator_def, '$.pos_bias.VERBNESS')
  ) AS pos_bias_verbness,

  -- ATTACHMENT: your JSON uses {prefix:{prob}, suffix:{prob}, free:{prob}}
  COALESCE(
    json_extract(glossator_def, '$.ATTACHMENT.prefix.prob'),
    json_extract(glossator_def, '$.ATTACHMENT.PREFIX.prob'),
    json_extract(glossator_def, '$.ATTACHMENT.PREFIX_LIKELIHOOD')
  ) AS attachment_prefix_likelihood,

  COALESCE(
    json_extract(glossator_def, '$.ATTACHMENT.suffix.prob'),
    json_extract(glossator_def, '$.ATTACHMENT.SUFFIX.prob'),
    json_extract(glossator_def, '$.ATTACHMENT.SUFFIX_LIKELIHOOD')
  ) AS attachment_suffix_likelihood,

  COALESCE(
    json_extract(glossator_def, '$.ATTACHMENT.free.prob'),
    json_extract(glossator_def, '$.ATTACHMENT.FREE.prob'),
    json_extract(glossator_def, '$.ATTACHMENT.FREE_LIKELIHOOD')
  ) AS attachment_free_likelihood,

  COALESCE(
    json_extract(glossator_def, '$.ATTACHMENT.productivity'),
    json_extract(glossator_def, '$.ATTACHMENT.PRODUCTIVITY')
  ) AS attachment_productivity,

  COALESCE(
    json_extract(glossator_def, '$.ATTACHMENT.exceptions'),
    json_extract(glossator_def, '$.ATTACHMENT.EXCEPTIONS')
  ) AS attachment_exceptions,

  -- CONFIDENCE: your JSON uses score/drivers/risks (lowercase)
  COALESCE(
    json_extract(glossator_def, '$.CONFIDENCE.score'),
    json_extract(glossator_def, '$.CONFIDENCE.SCORE')
  ) AS confidence_score,

  COALESCE(
    json_extract(glossator_def, '$.CONFIDENCE.drivers'),
    json_extract(glossator_def, '$.CONFIDENCE.DRIVERS')
  ) AS confidence_drivers,

  COALESCE(
    json_extract(glossator_def, '$.CONFIDENCE.risks'),
    json_extract(glossator_def, '$.CONFIDENCE.RISKS')
  ) AS confidence_risks,

  -- n_examples: lives under RESIDUAL_IMPACT in your sample
  COALESCE(
    json_extract(glossator_def, '$.RESIDUAL_IMPACT.n_examples'),
    json_extract(glossator_def, '$.RESIDUAL_IMPACT.N_EXAMPLES'),
    json_extract(glossator_def, '$.N_EXAMPLES'),
    json_extract(glossator_def, '$.n_examples')
 ) AS examples_in_cluster,

  cluster_id AS source_cluster_id,
  glossator_def AS raw_glossator_json

FROM clusters
WHERE TRIM(COALESCE(glossator_def, '')) <> ''
  AND json_valid(glossator_def) = 1
  AND LOWER(COALESCE(
        json_extract(glossator_def, '$.EVALUATION'),
        json_extract(glossator_def, '$.evaluation'),
        json_extract(glossator_def, '$.VERDICT'),
        json_extract(glossator_def, '$.verdict'),
        ''
      )) = 'accepted';
"""

_ROOT_EVIDENCE_EXAMPLES_VIEW = """
CREATE VIEW IF NOT EXISTS root_evidence_examples AS
SELECT
  LOWER(TRIM(json_extract(c.glossator_def, '$.ROOT'))) AS root,
  json_extract(evidence.value, '$.word') AS evidence_word,
  json_extract(evidence.value, '$.sense') AS evidence_definition,
  json_extract(evidence.value, '$.loc') AS evidence_loc,
  json_extract(evidence.value, '$.note.role') AS role,
  json_extract(evidence.value, '$.note.effect') AS effect,
  json_extract(evidence.value, '$.note.sense_alignment') AS sense_alignment,
  json_extract(evidence.value, '$.note.confidence') AS confidence,
  json_extract(evidence.value, '$.note.note') AS note,
  c.cluster_id AS source_cluster_id,
  evidence.value AS raw_evidence_json
FROM clusters c
JOIN json_each(c.glossator_def, '$.EVIDENCE') AS evidence
WHERE TRIM(COALESCE(c.glossator_def, '')) <> ''
  AND json_valid(c.glossator_def) = 1
  AND LOWER(COALESCE(json_extract(c.glossator_def, '$.EVALUATION'), '')) = 'accepted';
"""

_ROOT_ATTACHMENT_PROFILE_VIEW = """
CREATE VIEW IF NOT EXISTS root_attachment_profile AS
WITH evidence_counts AS (
  SELECT
    e.root AS root,
    e.source_cluster_id AS source_cluster_id,
    SUM(
      CASE
        WHEN LOWER(COALESCE(e.role, '')) = 'prefix' THEN 1
        ELSE 0
      END
    ) AS observed_prefix_count,
    SUM(
      CASE
        WHEN LOWER(COALESCE(e.role, '')) = 'suffix' THEN 1
        ELSE 0
      END
    ) AS observed_suffix_count,
    SUM(
      CASE
        WHEN LOWER(COALESCE(e.role, '')) = 'infix' THEN 1
        ELSE 0
      END
    ) AS observed_infix_count,
    SUM(
      CASE
        WHEN LOWER(COALESCE(e.role, '')) = 'free' THEN 1
        ELSE 0
      END
    ) AS observed_free_count
  FROM root_evidence_examples AS e
  GROUP BY root, source_cluster_id
)
SELECT
  glosses.root AS root,
  COALESCE(evidence.observed_prefix_count, 0) AS observed_prefix_count,
  COALESCE(evidence.observed_suffix_count, 0) AS observed_suffix_count,
  COALESCE(evidence.observed_infix_count, 0) AS observed_infix_count,
  COALESCE(evidence.observed_free_count, 0) AS observed_free_count,
  CASE
    WHEN
      (COALESCE(evidence.observed_prefix_count, 0) + COALESCE(glosses.attachment_prefix_likelihood, 0))
        > (COALESCE(evidence.observed_suffix_count, 0) + COALESCE(glosses.attachment_suffix_likelihood, 0))
      AND (COALESCE(evidence.observed_prefix_count, 0) + COALESCE(glosses.attachment_prefix_likelihood, 0))
        > COALESCE(evidence.observed_infix_count, 0)
      AND (COALESCE(evidence.observed_prefix_count, 0) + COALESCE(glosses.attachment_prefix_likelihood, 0))
        > (COALESCE(evidence.observed_free_count, 0) + COALESCE(glosses.attachment_free_likelihood, 0))
      THEN 'prefix-heavy'
    WHEN
      (COALESCE(evidence.observed_suffix_count, 0) + COALESCE(glosses.attachment_suffix_likelihood, 0))
        > (COALESCE(evidence.observed_prefix_count, 0) + COALESCE(glosses.attachment_prefix_likelihood, 0))
      AND (COALESCE(evidence.observed_suffix_count, 0) + COALESCE(glosses.attachment_suffix_likelihood, 0))
        > COALESCE(evidence.observed_infix_count, 0)
      AND (COALESCE(evidence.observed_suffix_count, 0) + COALESCE(glosses.attachment_suffix_likelihood, 0))
        > (COALESCE(evidence.observed_free_count, 0) + COALESCE(glosses.attachment_free_likelihood, 0))
      THEN 'suffix-heavy'
    WHEN
      COALESCE(evidence.observed_infix_count, 0)
        > (COALESCE(evidence.observed_prefix_count, 0) + COALESCE(glosses.attachment_prefix_likelihood, 0))
      AND COALESCE(evidence.observed_infix_count, 0)
        > (COALESCE(evidence.observed_suffix_count, 0) + COALESCE(glosses.attachment_suffix_likelihood, 0))
      AND COALESCE(evidence.observed_infix_count, 0)
        > (COALESCE(evidence.observed_free_count, 0) + COALESCE(glosses.attachment_free_likelihood, 0))
      THEN 'infix-heavy'
    WHEN
      (COALESCE(evidence.observed_free_count, 0) + COALESCE(glosses.attachment_free_likelihood, 0))
        > (COALESCE(evidence.observed_prefix_count, 0) + COALESCE(glosses.attachment_prefix_likelihood, 0))
      AND (COALESCE(evidence.observed_free_count, 0) + COALESCE(glosses.attachment_free_likelihood, 0))
        > (COALESCE(evidence.observed_suffix_count, 0) + COALESCE(glosses.attachment_suffix_likelihood, 0))
      AND (COALESCE(evidence.observed_free_count, 0) + COALESCE(glosses.attachment_free_likelihood, 0))
        > COALESCE(evidence.observed_infix_count, 0)
      THEN 'free'
    ELSE 'mixed'
  END AS estimated_profile,
  glosses.source_cluster_id AS source_cluster_id
FROM root_glosses AS glosses
LEFT JOIN evidence_counts AS evidence
  ON evidence.root = glosses.root
  AND evidence.source_cluster_id = glosses.source_cluster_id;
"""

_ROOTS_VIA_SUBTRACTION_VIEW = """
DROP VIEW IF EXISTS roots_via_subtraction_accepted_roots;
DROP VIEW IF EXISTS roots_via_subtraction_processed;
DROP VIEW IF EXISTS roots_via_subtraction_glosses;
DROP VIEW IF EXISTS roots_via_subtraction_evidence_examples;

CREATE VIEW roots_via_subtraction_processed AS
SELECT
  host_word,
  host_definition,
  host_source,
  host_cluster_id,
  target_residual,
  known_roots,
  known_root_cluster_ids,
  residual_definition,
  confidence,
  manual_notes,
  model,
  proposal,
  critique,
  defense,
  adjudicator_rounds,
  skeptic_rounds,
  linguist_rounds,
  glossator_prompt,
  glossator_def,
  verdict AS stored_verdict,
  LOWER(TRIM(COALESCE(
    json_extract(glossator_def, '$.EVALUATION'),
    json_extract(glossator_def, '$.evaluation'),
    json_extract(glossator_def, '$.VERDICT'),
    json_extract(glossator_def, '$.verdict'),
    verdict,
    ''
  ))) AS verdict,
  updated_at
FROM roots_via_subtraction
WHERE TRIM(COALESCE(glossator_def, '')) <> ''
  AND json_valid(glossator_def) = 1;

CREATE VIEW roots_via_subtraction_glosses AS
SELECT
  LOWER(TRIM(COALESCE(
    json_extract(glossator_def, '$.ROOT'),
    json_extract(glossator_def, '$.root'),
    target_residual
  ))) AS root,
  target_residual,
  host_word,
  host_definition,
  host_source,
  host_cluster_id,
  LOWER(TRIM(COALESCE(
    json_extract(glossator_def, '$.EVALUATION'),
    json_extract(glossator_def, '$.evaluation'),
    json_extract(glossator_def, '$.VERDICT'),
    json_extract(glossator_def, '$.verdict'),
    verdict,
    ''
  ))) AS evaluation,
  COALESCE(
    json_extract(glossator_def, '$.DEFINITION'),
    json_extract(glossator_def, '$.definition'),
    residual_definition
  ) AS definition,
  COALESCE(
    json_extract(glossator_def, '$.REASON'),
    json_extract(glossator_def, '$.reason')
  ) AS reason,
  COALESCE(
    json_extract(glossator_def, '$.DECODING_GUIDE'),
    json_extract(glossator_def, '$.decoding_guide')
  ) AS decoding_guide,
  COALESCE(
    json_extract(glossator_def, '$.SEMANTIC_CORE'),
    json_extract(glossator_def, '$.semantic_core')
  ) AS semantic_core,
  COALESCE(
    json_extract(glossator_def, '$.NEGATIVE_CONTRAST'),
    json_extract(glossator_def, '$.negative_contrast')
  ) AS negative_contrast,
  COALESCE(
    json_extract(glossator_def, '$.EXAMPLE'),
    json_extract(glossator_def, '$.example')
  ) AS examples_json,
  COALESCE(
    json_extract(glossator_def, '$.CONTRIBUTION'),
    json_extract(glossator_def, '$.contribution')
  ) AS contribution_json,
  COALESCE(
    json_extract(glossator_def, '$.POS_BIAS.nounness'),
    json_extract(glossator_def, '$.pos_bias.nounness'),
    json_extract(glossator_def, '$.POS_BIAS.NOUNNESS'),
    json_extract(glossator_def, '$.pos_bias.NOUNNESS')
  ) AS pos_bias_nounness,
  COALESCE(
    json_extract(glossator_def, '$.POS_BIAS.modifier'),
    json_extract(glossator_def, '$.pos_bias.modifier'),
    json_extract(glossator_def, '$.POS_BIAS.MODIFIER'),
    json_extract(glossator_def, '$.pos_bias.MODIFIER')
  ) AS pos_bias_modifier,
  COALESCE(
    json_extract(glossator_def, '$.POS_BIAS.verbness'),
    json_extract(glossator_def, '$.pos_bias.verbness'),
    json_extract(glossator_def, '$.POS_BIAS.VERBNESS'),
    json_extract(glossator_def, '$.pos_bias.VERBNESS')
  ) AS pos_bias_verbness,
  COALESCE(
    json_extract(glossator_def, '$.ATTACHMENT.prefix.prob'),
    json_extract(glossator_def, '$.ATTACHMENT.PREFIX.prob'),
    json_extract(glossator_def, '$.ATTACHMENT.PREFIX_LIKELIHOOD')
  ) AS attachment_prefix_likelihood,
  COALESCE(
    json_extract(glossator_def, '$.ATTACHMENT.suffix.prob'),
    json_extract(glossator_def, '$.ATTACHMENT.SUFFIX.prob'),
    json_extract(glossator_def, '$.ATTACHMENT.SUFFIX_LIKELIHOOD')
  ) AS attachment_suffix_likelihood,
  COALESCE(
    json_extract(glossator_def, '$.ATTACHMENT.free.prob'),
    json_extract(glossator_def, '$.ATTACHMENT.FREE.prob'),
    json_extract(glossator_def, '$.ATTACHMENT.FREE_LIKELIHOOD')
  ) AS attachment_free_likelihood,
  COALESCE(
    json_extract(glossator_def, '$.ATTACHMENT.productivity'),
    json_extract(glossator_def, '$.ATTACHMENT.PRODUCTIVITY')
  ) AS attachment_productivity,
  COALESCE(
    json_extract(glossator_def, '$.ATTACHMENT.exceptions'),
    json_extract(glossator_def, '$.ATTACHMENT.EXCEPTIONS')
  ) AS attachment_exceptions,
  COALESCE(
    json_extract(glossator_def, '$.CONFIDENCE.score'),
    json_extract(glossator_def, '$.CONFIDENCE.SCORE'),
    confidence
  ) AS confidence_score,
  COALESCE(
    json_extract(glossator_def, '$.CONFIDENCE.drivers'),
    json_extract(glossator_def, '$.CONFIDENCE.DRIVERS')
  ) AS confidence_drivers,
  COALESCE(
    json_extract(glossator_def, '$.CONFIDENCE.risks'),
    json_extract(glossator_def, '$.CONFIDENCE.RISKS')
  ) AS confidence_risks,
  glossator_def AS raw_glossator_json,
  updated_at
FROM roots_via_subtraction
WHERE TRIM(COALESCE(glossator_def, '')) <> ''
  AND json_valid(glossator_def) = 1
  AND LOWER(TRIM(COALESCE(
    json_extract(glossator_def, '$.EVALUATION'),
    json_extract(glossator_def, '$.evaluation'),
    json_extract(glossator_def, '$.VERDICT'),
    json_extract(glossator_def, '$.verdict'),
    verdict,
    ''
  ))) = 'accepted';

CREATE VIEW roots_via_subtraction_evidence_examples AS
SELECT
  LOWER(TRIM(COALESCE(
    json_extract(r.glossator_def, '$.ROOT'),
    json_extract(r.glossator_def, '$.root'),
    r.target_residual
  ))) AS root,
  r.target_residual,
  r.host_word,
  r.host_cluster_id,
  json_extract(evidence.value, '$.word') AS evidence_word,
  json_extract(evidence.value, '$.sense') AS evidence_definition,
  json_extract(evidence.value, '$.loc') AS evidence_loc,
  json_extract(evidence.value, '$.note.role') AS role,
  json_extract(evidence.value, '$.note.effect') AS effect,
  json_extract(evidence.value, '$.note.sense_alignment') AS sense_alignment,
  json_extract(evidence.value, '$.note.confidence') AS confidence,
  json_extract(evidence.value, '$.note.note') AS note,
  evidence.value AS raw_evidence_json,
  r.updated_at
FROM roots_via_subtraction r
JOIN json_each(r.glossator_def, '$.EVIDENCE') AS evidence
WHERE TRIM(COALESCE(r.glossator_def, '')) <> ''
  AND json_valid(r.glossator_def) = 1
  AND LOWER(TRIM(COALESCE(
    json_extract(r.glossator_def, '$.EVALUATION'),
    json_extract(r.glossator_def, '$.evaluation'),
    json_extract(r.glossator_def, '$.VERDICT'),
    json_extract(r.glossator_def, '$.verdict'),
    r.verdict,
    ''
  ))) = 'accepted';

CREATE VIEW roots_via_subtraction_accepted_roots AS
WITH subtraction_rows AS (
  SELECT
    r.*,
    LOWER(TRIM(COALESCE(
      json_extract(r.glossator_def, '$.EVALUATION'),
      json_extract(r.glossator_def, '$.evaluation'),
      json_extract(r.glossator_def, '$.VERDICT'),
      json_extract(r.glossator_def, '$.verdict'),
      r.verdict,
      ''
    ))) AS subtraction_verdict,
    COALESCE(
      json_extract(r.glossator_def, '$.DEFINITION'),
      json_extract(r.glossator_def, '$.definition'),
      r.residual_definition
    ) AS subtraction_definition,
    COALESCE(
      json_extract(r.glossator_def, '$.REASON'),
      json_extract(r.glossator_def, '$.reason')
    ) AS subtraction_reason,
    COALESCE(
      json_extract(r.glossator_def, '$.SEMANTIC_CORE'),
      json_extract(r.glossator_def, '$.semantic_core')
    ) AS subtraction_semantic_core,
    COALESCE(
      json_extract(r.glossator_def, '$.CONFIDENCE.score'),
      json_extract(r.glossator_def, '$.CONFIDENCE.SCORE'),
      r.confidence
    ) AS subtraction_confidence
  FROM roots_via_subtraction r
)
SELECT
  s.host_word,
  s.host_definition,
  s.host_source,
  s.host_cluster_id,
  s.target_residual,
  s.known_roots,
  s.known_root_cluster_ids,
  s.residual_definition,
  s.confidence,
  s.manual_notes,
  s.model,
  s.proposal,
  s.critique,
  s.defense,
  s.adjudicator_rounds,
  s.skeptic_rounds,
  s.linguist_rounds,
  s.glossator_prompt,
  s.glossator_def,
  s.verdict AS stored_verdict,
  s.subtraction_verdict,
  s.subtraction_definition,
  s.subtraction_reason,
  s.subtraction_semantic_core,
  s.subtraction_confidence,
  s.updated_at,
  cluster_ids.value AS known_root_cluster_id,
  roots_json.value AS known_root,
  glosses.definition AS known_root_definition,
  glosses.reason AS known_root_reason,
  glosses.semantic_core AS known_root_semantic_core,
  glosses.decoding_guide AS known_root_decoding_guide,
  glosses.confidence_score AS known_root_confidence,
  glosses.source_cluster_id AS source_cluster_id
FROM subtraction_rows s
JOIN json_each(s.known_root_cluster_ids) AS cluster_ids
JOIN json_each(s.known_roots) AS roots_json
  ON roots_json.key = cluster_ids.key
LEFT JOIN root_glosses AS glosses
  ON glosses.source_cluster_id = cluster_ids.value
WHERE s.subtraction_verdict = 'accepted';
"""

_CLUSTER_MEMBERS_VIEW = """
CREATE VIEW cluster_members AS
WITH dict_by_word AS (
  SELECT
    UPPER(TRIM(word)) AS word_key,
    MIN(normalized) AS normalized
  FROM dictionary
  GROUP BY UPPER(TRIM(word))
),
dict_by_normalized AS (
  SELECT
    LOWER(TRIM(normalized)) AS normalized_key,
    MIN(normalized) AS normalized
  FROM dictionary
  GROUP BY LOWER(TRIM(normalized))
),
base AS (
  SELECT DISTINCT
    rd.cluster_id,
    rd.source_word,
    COALESCE(
      dw.normalized,
      dn.normalized,
      LOWER(TRIM(rd.source_word))
    ) AS normalized
  FROM raw_defs rd
  LEFT JOIN dict_by_word dw
    ON dw.word_key = UPPER(TRIM(rd.source_word))
  LEFT JOIN dict_by_normalized dn
    ON dn.normalized_key = LOWER(TRIM(rd.source_word))
  WHERE TRIM(COALESCE(rd.source_word, '')) <> ''
)
SELECT
  cluster_id,
  source_word,
  normalized,
  ROW_NUMBER() OVER (
    PARTITION BY cluster_id
    ORDER BY normalized, source_word
  ) AS source_ord
FROM base;
"""

# -------------------------
# Public API
# -------------------------


def _infer_variant_from_path(path: str | PathLike[str]) -> str:
    path_l = os.fspath(path).lower()
    return "solo" if "solo" in path_l else "debate"


def _migrate_roots_via_subtraction_schema(conn: sqlite3.Connection) -> None:
    if not _table_or_view_exists(conn, "roots_via_subtraction"):
        return

    cols = _columns(conn, "roots_via_subtraction")
    required_columns = {
        "model",
        "proposal",
        "critique",
        "defense",
        "adjudicator_rounds",
        "skeptic_rounds",
        "linguist_rounds",
        "glossator_prompt",
        "glossator_def",
        "verdict",
    }
    if required_columns.issubset(set(cols.keys())):
        return

    conn.executescript(
        """
        PRAGMA foreign_keys = OFF;
        BEGIN;

        DROP VIEW IF EXISTS roots_via_subtraction_accepted_roots;
        DROP VIEW IF EXISTS roots_via_subtraction_processed;
        DROP VIEW IF EXISTS roots_via_subtraction_glosses;
        DROP VIEW IF EXISTS roots_via_subtraction_evidence_examples;

        ALTER TABLE roots_via_subtraction RENAME TO roots_via_subtraction__old;

        CREATE TABLE roots_via_subtraction (
          host_word                TEXT NOT NULL,
          host_definition          TEXT,
          host_source              TEXT,
          host_cluster_id          INTEGER REFERENCES clusters(cluster_id) ON DELETE SET NULL,
          target_residual          TEXT NOT NULL,
          known_roots              TEXT,
          known_root_cluster_ids   TEXT,
          residual_definition      TEXT,
          confidence               REAL,
          manual_notes             TEXT,
          model                    TEXT,
          proposal                 TEXT,
          critique                 TEXT,
          defense                  TEXT,
          adjudicator_rounds       TEXT,
          skeptic_rounds           TEXT,
          linguist_rounds          TEXT,
          glossator_prompt         TEXT,
          glossator_def            TEXT,
          verdict                  TEXT,
          updated_at               TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
        );

        INSERT INTO roots_via_subtraction (
          host_word,
          host_definition,
          host_source,
          host_cluster_id,
          target_residual,
          known_roots,
          known_root_cluster_ids,
          residual_definition,
          confidence,
          manual_notes,
          model,
          proposal,
          critique,
          defense,
          adjudicator_rounds,
          skeptic_rounds,
          linguist_rounds,
          glossator_prompt,
          glossator_def,
          verdict,
          updated_at
        )
        SELECT
          host_word,
          host_definition,
          host_source,
          host_cluster_id,
          target_residual,
          known_roots,
          known_root_cluster_ids,
          residual_definition,
          confidence,
          manual_notes,
          NULL AS model,
          NULL AS proposal,
          NULL AS critique,
          NULL AS defense,
          NULL AS adjudicator_rounds,
          NULL AS skeptic_rounds,
          NULL AS linguist_rounds,
          NULL AS glossator_prompt,
          NULL AS glossator_def,
          NULL AS verdict,
          updated_at
        FROM roots_via_subtraction__old;

        DROP TABLE roots_via_subtraction__old;

        CREATE INDEX IF NOT EXISTS idx_rvs_target_residual
          ON roots_via_subtraction(target_residual);
        CREATE INDEX IF NOT EXISTS idx_rvs_host_word
          ON roots_via_subtraction(host_word);
        CREATE INDEX IF NOT EXISTS idx_rvs_host_cluster_id
          ON roots_via_subtraction(host_cluster_id);
        CREATE INDEX IF NOT EXISTS idx_rvs_verdict
          ON roots_via_subtraction(verdict);

        COMMIT;
        PRAGMA foreign_keys = ON;
        """
    )


def init_db(path: str | PathLike[str]) -> None:
    """Initialize (or migrate) a database at `path`."""
    variant = _infer_variant_from_path(path)
    with _open(path) as conn:
        try:
            if _table_or_view_exists(conn, "canon_words") and not _table_or_view_exists(
                conn, "dictionary"
            ):
                conn.execute("ALTER TABLE canon_words RENAME TO dictionary;")

            schema = SCHEMA_CREATE.replace(
                "[[[CLUSTERS_BLOCK]]]",
                CLUSTERS_SOLO if variant == "solo" else CLUSTERS_DEBATE,
            )
            conn.executescript(schema)
            _migrate_roots_via_subtraction_schema(conn)

            # Rebuild the processed VIEW to ensure the latest filter logic
            if _table_or_view_exists(conn, "clusters_processed"):
                conn.execute("DROP VIEW IF EXISTS clusters_processed;")
            if _table_or_view_exists(conn, "root_glosses"):
                conn.execute("DROP VIEW IF EXISTS root_glosses;")
            if _table_or_view_exists(conn, "root_evidence_examples"):
                conn.execute("DROP VIEW IF EXISTS root_evidence_examples;")
            if _table_or_view_exists(conn, "root_attachment_profile"):
                conn.execute("DROP VIEW IF EXISTS root_attachment_profile;")
            if _table_or_view_exists(conn, "cluster_members"):
                conn.execute("DROP VIEW IF EXISTS cluster_members;")
            if _table_or_view_exists(conn, "roots_via_subtraction_accepted_roots"):
                conn.execute(
                    "DROP VIEW IF EXISTS roots_via_subtraction_accepted_roots;"
                )
            if _table_or_view_exists(conn, "roots_via_subtraction_processed"):
                conn.execute("DROP VIEW IF EXISTS roots_via_subtraction_processed;")
            if _table_or_view_exists(conn, "roots_via_subtraction_glosses"):
                conn.execute("DROP VIEW IF EXISTS roots_via_subtraction_glosses;")
            if _table_or_view_exists(conn, "roots_via_subtraction_evidence_examples"):
                conn.execute(
                    "DROP VIEW IF EXISTS roots_via_subtraction_evidence_examples;"
                )

            # Ensure newly introduced columns exist for older databases
            shared_columns = {
                "action": "TEXT",
                "verdict": "TEXT",
                "residual_explained": "REAL",
                "residual_ratio": "REAL",
                "residual_headline": "TEXT",
                "residual_focus_prompt": "TEXT",
                "cluster_signature": "TEXT",
            }
            for column, decl in shared_columns.items():
                _add_column_if_missing(conn, "clusters", column, decl)

            _add_column_if_missing(conn, "residual_details", "residual_span", "TEXT")
            try:
                conn.execute(
                    """
                    UPDATE residual_details
                    SET residual_span = COALESCE(residual_span, normalized)
                    WHERE residual_span IS NULL OR TRIM(residual_span) = ''
                    """
                )
            except sqlite3.OperationalError:
                # Table may not exist yet; safe to ignore during bootstrap.
                pass

            if _table_or_view_exists(conn, "composite_reconstruction"):
                _add_column_if_missing(
                    conn,
                    "composite_reconstruction",
                    "vector_source",
                    "TEXT",
                )

            if variant == "debate":
                debate_columns = {
                    "semantic_cohesion": "REAL",
                }
                for column, decl in debate_columns.items():
                    _add_column_if_missing(conn, "clusters", column, decl)

            _add_column_if_missing(
                conn, "runs", "phase", "TEXT NOT NULL DEFAULT 'translation'"
            )
            _add_column_if_missing(
                conn, "runs", "queue_cycle", "INTEGER NOT NULL DEFAULT 0"
            )

            if _has_json1(conn):
                ddl = (
                    _DEF_VIEW_SOLO_JSON if variant == "solo" else _DEF_VIEW_DEBATE_JSON
                )
            else:
                ddl = (
                    _DEF_VIEW_SOLO_HEUR if variant == "solo" else _DEF_VIEW_DEBATE_HEUR
                )
            conn.executescript(ddl)
            if _has_json1(conn):
                conn.executescript(_ROOT_GLOSSES_VIEW)
                conn.executescript(_ROOT_EVIDENCE_EXAMPLES_VIEW)
                conn.executescript(_ROOT_ATTACHMENT_PROFILE_VIEW)
                conn.executescript(_ROOTS_VIA_SUBTRACTION_VIEW)

            # Analytics tables are intentionally omitted from the core insights DB.
            try:
                dictionary_rows = _load_dictionary_entries()
            except (FileNotFoundError, ValueError) as exc:
                raise RuntimeError(f"Failed to load dictionary.json: {exc}") from exc
            conn.execute("DELETE FROM dictionary;")
            if dictionary_rows:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO dictionary (
                      word,
                      normalized,
                      definition,
                      sense_id,
                      citations,
                      is_original_canon
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    dictionary_rows,
                )

        except sqlite3.Error as e:
            raise RuntimeError(f"Database initialization failed: {e}") from e

    print(
        f"Initialized insights DB at {path} (variant={variant}, no FTS; json1={'yes' if _has_json1(_open(path)) else 'no'})"
    )


# -------------------------
# CLI
# -------------------------
if __name__ == "__main__":
    dbs = [
        "debate_derived_definitions.sqlite3",
        "solo_analysis_derived_definitions.sqlite3",
    ]
    for name in dbs:
        init_db(DB_PATH(name))
