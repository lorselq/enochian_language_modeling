from __future__ import annotations

import importlib.util
import sqlite3
import sys
import types
from pathlib import Path

from enochian_lm.root_extraction.utils.cluster_checkpoints import (
    cluster_signature,
    load_completed_cluster_checkpoints,
)


def _load_root_pipeline(monkeypatch):
    """Load orchestration with lightweight stand-ins for model dependencies."""

    stubs: dict[str, dict[str, object]] = {
        "enochian_lm.root_extraction.utils.logger": {"save_log": lambda *a, **k: None},
        "enochian_lm.root_extraction.tools.debate_engine": {
            "debate_ngram": lambda **k: {}
        },
        "enochian_lm.root_extraction.tools.solo_analysis_engine": {
            "solo_agent_ngram_analysis": lambda **k: {}
        },
        "enochian_lm.common.config": {"get_config_paths": lambda: {}},
        "enochian_lm.root_extraction.utils.semantic_search": {
            "find_semantically_similar_words": lambda **k: [],
            "compute_cluster_cohesion": lambda *a, **k: 0.0,
            "cluster_definitions": lambda *a, **k: {"clusters": [], "config": {}},
        },
        "enochian_lm.root_extraction.utils.candidate_finder": {
            "MorphemeCandidateFinder": object
        },
        "enochian_lm.root_extraction.utils.dictionary_loader": {
            "load_dictionary": lambda *a, **k: []
        },
        "enochian_lm.root_extraction.utils.types_lexicon": {"EntryRecord": dict},
        "enochian_lm.root_extraction.utils.embeddings": {
            "get_fasttext_model": lambda *a, **k: object(),
            "get_sentence_transformer": lambda *a, **k: object(),
            "stream_text": lambda *a, **k: None,
        },
        "enochian_lm.root_extraction.utils.residual_analysis": {
            "exclude_root_segments": lambda *a, **k: []
        },
        "enochian_lm.root_extraction.utils.analytics_bridge": {
            "gather_morph_evidence": lambda *a, **k: {}
        },
        "enochian_lm.root_extraction.utils.preanalysis": {
            "fetch_preanalysis_summary": lambda *a, **k: {},
            "mark_preanalysis_consumed": lambda *a, **k: None,
            "load_trusted_ngrams": lambda *a, **k: [],
        },
        "enochian_lm.root_extraction.utils.sql_preview": {
            "connect_preview_db": lambda *a, **k: (None, None)
        },
    }
    for name, attrs in stubs.items():
        module = types.ModuleType(name)
        for attr, value in attrs.items():
            setattr(module, attr, value)
        monkeypatch.setitem(sys.modules, name, module)

    module_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "enochian_lm"
        / "root_extraction"
        / "pipeline"
        / "run_root_extraction.py"
    )
    spec = importlib.util.spec_from_file_location(
        "root_checkpoint_pipeline_actual",
        module_path,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _RecordingCursor:
    def __init__(self, db) -> None:
        self.db = db
        self.lastrowid = 0

    def execute(self, sql, params=()):
        self.db.statements.append((str(sql), tuple(params)))
        self.db.lastrowid += 1
        self.lastrowid = self.db.lastrowid
        return self

    def executemany(self, sql, rows):
        for row in rows:
            self.execute(sql, row)
        return self


class _RecordingDB:
    def __init__(self) -> None:
        self.statements: list[tuple[str, tuple[object, ...]]] = []
        self.lastrowid = 0

    def cursor(self):
        return _RecordingCursor(self)

    def commit(self):
        return None

    def close(self):
        return None


def test_cluster_signature_is_order_independent_and_content_sensitive() -> None:
    first = {
        "normalized": "INOAS",
        "definition": "are become",
        "enhanced_definition": "they are become living dwellings",
    }
    second = {
        "normalized": "NOAS",
        "definition": "to become",
        "enhanced_definition": "became the house of death",
    }

    signature = cluster_signature([first, second])

    assert cluster_signature([second, first]) == signature
    assert cluster_signature([{**first, "definition": "changed"}, second]) != signature
    assert cluster_signature([first]) != signature


def test_load_checkpoints_scopes_cycle_and_recovers_legacy_rows() -> None:
    db = sqlite3.connect(":memory:")
    db.executescript(
        """
        CREATE TABLE runs (
            run_id TEXT PRIMARY KEY,
            queue_cycle INTEGER
        );
        CREATE TABLE clusters (
            cluster_id INTEGER PRIMARY KEY,
            run_id TEXT NOT NULL,
            ngram TEXT NOT NULL,
            cluster_index INTEGER NOT NULL,
            cluster_signature TEXT,
            created_at TEXT
        );
        CREATE TABLE raw_defs (
            cluster_id INTEGER NOT NULL,
            source_word TEXT,
            definition TEXT,
            enhanced_def TEXT
        );
        """
    )

    direct_entries = [
        {
            "normalized": "NOAS",
            "definition": "to become",
            "enhanced_definition": "became the house of death",
        },
        {
            "normalized": "INOAS",
            "definition": "are become",
            "enhanced_definition": "they are become living dwellings",
        },
    ]
    legacy_entries = [
        {
            "normalized": "CASASAM",
            "definition": "abiding",
            "enhanced_definition": "an enduring condition",
        },
        {
            "normalized": "AS",
            "definition": "root candidate",
            "enhanced_definition": "manifested transition",
        },
    ]
    direct_signature = cluster_signature(direct_entries)
    other_cycle_signature = cluster_signature(
        [{"normalized": "OTHER", "definition": "not this cycle"}]
    )

    db.executemany(
        "INSERT INTO runs (run_id, queue_cycle) VALUES (?, ?)",
        [("direct-run", 1), ("legacy-run", 1), ("other-cycle", 2)],
    )
    db.executemany(
        """
        INSERT INTO clusters (
            cluster_id, run_id, ngram, cluster_index, cluster_signature, created_at
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (1, "direct-run", "AS", 11, direct_signature, "2026-07-19T01:00:00Z"),
            (2, "legacy-run", "AS", 4, None, "2026-07-19T00:00:00Z"),
            (3, "other-cycle", "AS", 0, other_cycle_signature, "2026-07-19T02:00:00Z"),
        ],
    )
    db.executemany(
        """
        INSERT INTO raw_defs (
            cluster_id, source_word, definition, enhanced_def
        ) VALUES (?, ?, ?, ?)
        """,
        [
            (
                2,
                entry["normalized"],
                entry["definition"],
                entry["enhanced_definition"],
            )
            for entry in legacy_entries
        ],
    )

    checkpoints = load_completed_cluster_checkpoints(
        db,
        root="as",
        queue_cycle=1,
    )

    assert set(checkpoints) == {
        direct_signature,
        cluster_signature(legacy_entries),
    }
    assert checkpoints[direct_signature]["cluster_index"] == 11
    assert other_cycle_signature not in checkpoints


def test_pipeline_schema_upgrade_adds_checkpoint_column(monkeypatch) -> None:
    pipeline = _load_root_pipeline(monkeypatch)
    crew = pipeline.RootExtractionCrew.__new__(pipeline.RootExtractionCrew)
    db = sqlite3.connect(":memory:")
    db.executescript(
        """
        CREATE TABLE runs (run_id TEXT PRIMARY KEY);
        CREATE TABLE clusters (cluster_id INTEGER PRIMARY KEY);
        """
    )
    crew.new_definitions_db = db

    crew._upgrade_run_schema()

    run_columns = {row[1] for row in db.execute("PRAGMA table_info(runs)")}
    cluster_columns = {row[1] for row in db.execute("PRAGMA table_info(clusters)")}
    assert "queue_cycle" in run_columns
    assert "cluster_signature" in cluster_columns


def test_evaluation_parser_uses_only_the_exact_validated_field(monkeypatch) -> None:
    pipeline = _load_root_pipeline(monkeypatch)
    crew = pipeline.RootExtractionCrew.__new__(pipeline.RootExtractionCrew)

    assert crew._extract_evaluation(
        '{"EVALUATION":"rejected","REASON":"The prior proposal was accepted."}'
    ) == "rejected"
    assert crew._extract_evaluation('{"EVALUATION":"accepted"}') == "accepted"
    assert crew._extract_evaluation('{"evaluation":"accepted"}') is None
    assert crew._extract_evaluation('prefix {"EVALUATION":"accepted"}') is None


def test_process_ngrams_skips_exact_checkpoint_without_llm(monkeypatch) -> None:
    pipeline = _load_root_pipeline(monkeypatch)
    crew = pipeline.RootExtractionCrew.__new__(pipeline.RootExtractionCrew)
    db = _RecordingDB()

    def candidate(word: str, definition: str) -> dict[str, object]:
        return {
            "word": word.upper(),
            "normalized": word,
            "definition": definition,
            "enhanced_definition": definition,
            "source": "semantic",
            "citations": [],
        }

    first_cluster = [
        candidate("asone", "first saved sense"),
        candidate("astwo", "second saved sense"),
    ]
    second_cluster = [
        candidate("asthree", "new third sense"),
        candidate("asfour", "new fourth sense"),
    ]
    all_candidates = first_cluster + second_cluster

    crew._normalize_root = lambda value: str(value or "").strip().lower()
    crew._refresh_ngram_inventory = lambda: None
    crew._load_queue_order = lambda: []
    crew._get_current_cycle = lambda: 1
    crew._is_root_processed = lambda *a, **k: False
    crew._should_skip_single_occurrence = lambda *a, **k: False
    crew._insert_skip = lambda *a, **k: None
    crew._mark_root_complete = lambda *a, **k: None
    crew._record_preanalysis_consumed = lambda *a, **k: None
    crew.is_ngram_in_variants = lambda *a, **k: True
    crew.get_matching_variant = lambda *a, **k: None
    crew._build_stats_summary = lambda *a, **k: "summary"
    crew.prejudge_cluster = lambda *a, **k: {
        "needs_llm": True,
        "action": "escalate",
        "reason": "test",
    }
    crew._load_completed_cluster_checkpoints = lambda *a, **k: {
        cluster_signature(first_cluster): {"cluster_index": 7}
    }
    crew.entries = []
    crew.fasttext = object()
    crew.sentence_model = object()
    crew.subst_map = {}
    crew.new_definitions_db = db
    crew.ngram_db = db
    crew.run_id = "resume-run"

    class _Finder:
        def get_all_ngram_candidates(self, *args, **kwargs):
            return all_candidates

    crew.candidate_finder = _Finder()

    monkeypatch.setattr(
        pipeline,
        "find_semantically_similar_words",
        lambda **kwargs: all_candidates,
    )
    monkeypatch.setattr(
        pipeline,
        "cluster_definitions",
        lambda *args, **kwargs: {
            "clusters": [first_cluster, second_cluster],
            "config": "stable-test-config",
        },
    )
    monkeypatch.setattr(pipeline, "compute_cluster_cohesion", lambda *a, **k: 0.8)
    monkeypatch.setattr(pipeline, "stream_text", lambda *a, **k: None)
    monkeypatch.setattr(pipeline.time, "sleep", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "save_log", lambda *a, **k: None)

    evaluated_words: list[list[str]] = []

    def evaluate(*args, **kwargs):
        evaluated_words.append([str(item["normalized"]) for item in kwargs["cluster"]])
        return {
            "Glossator": '{"EVALUATION":"accepted"}',
            "Glossator_Prompt": "prompt",
            "Glossator_Model": "test-model",
            "Archivist": "audit",
            "raw_output": {
                "Glossator": '{"EVALUATION":"accepted"}',
                "Glossator_Model": "test-model",
            },
        }

    crew.evaluate_ngram = evaluate

    crew.process_ngrams(single_ngram="AS", style="solo", max_words=1)

    assert evaluated_words == [["ASTHREE", "ASFOUR"]]
    checkpoint_updates = [
        params
        for sql, params in db.statements
        if "UPDATE clusters SET cluster_signature" in sql
    ]
    assert len(checkpoint_updates) == 1
    assert checkpoint_updates[0][0] == cluster_signature(second_cluster)


def test_structured_gloss_exhaustion_leaves_root_resumable(monkeypatch) -> None:
    pipeline = _load_root_pipeline(monkeypatch)
    crew = pipeline.RootExtractionCrew.__new__(pipeline.RootExtractionCrew)
    db = _RecordingDB()

    def candidate(word: str, definition: str) -> dict[str, object]:
        return {
            "word": word.upper(),
            "normalized": word,
            "definition": definition,
            "enhanced_definition": definition,
            "source": "semantic",
            "citations": [],
        }

    cluster = [
        candidate("asone", "first sense"),
        candidate("astwo", "second sense"),
    ]
    skip_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    completion_calls: list[str] = []
    consumed_calls: list[str] = []

    crew._normalize_root = lambda value: str(value or "").strip().lower()
    crew._refresh_ngram_inventory = lambda: None
    crew._load_queue_order = lambda: []
    crew._get_current_cycle = lambda: 1
    crew._is_root_processed = lambda *a, **k: False
    crew._should_skip_single_occurrence = lambda *a, **k: False
    crew._insert_skip = lambda *a, **k: skip_calls.append((a, k))
    crew._mark_root_complete = lambda root: completion_calls.append(root)
    crew._record_preanalysis_consumed = lambda root: consumed_calls.append(root)
    crew.is_ngram_in_variants = lambda *a, **k: True
    crew.get_matching_variant = lambda *a, **k: None
    crew._build_stats_summary = lambda *a, **k: "summary"
    crew.prejudge_cluster = lambda *a, **k: {
        "needs_llm": True,
        "action": "escalate",
        "reason": "test",
    }
    crew._load_completed_cluster_checkpoints = lambda *a, **k: {}
    crew.entries = []
    crew.fasttext = object()
    crew.sentence_model = object()
    crew.subst_map = {}
    crew.new_definitions_db = db
    crew.ngram_db = db
    crew.run_id = "resume-run"

    class _Finder:
        def get_all_ngram_candidates(self, *args, **kwargs):
            return cluster

    crew.candidate_finder = _Finder()
    monkeypatch.setattr(
        pipeline,
        "find_semantically_similar_words",
        lambda **kwargs: cluster,
    )
    monkeypatch.setattr(
        pipeline,
        "cluster_definitions",
        lambda *args, **kwargs: {
            "clusters": [cluster],
            "config": "stable-test-config",
        },
    )
    monkeypatch.setattr(pipeline, "compute_cluster_cohesion", lambda *a, **k: 0.8)
    monkeypatch.setattr(pipeline, "stream_text", lambda *a, **k: None)
    monkeypatch.setattr(pipeline.time, "sleep", lambda *a, **k: None)

    def exhaust(*args, **kwargs):
        raise pipeline.StructuredOutputExhausted(
            source="local",
            model="test-model",
            attempts=5,
            last_response="not json",
        )

    crew.evaluate_ngram = exhaust

    crew.process_ngrams(single_ngram="AS", style="solo", max_words=1)

    assert completion_calls == []
    assert consumed_calls == []
    assert len(skip_calls) == 1
    assert skip_calls[0][1]["reason_code"] == (
        "GLOSSATOR_STRUCTURED_OUTPUT_EXHAUSTED"
    )
    assert skip_calls[0][1]["cluster_index"] is None
    assert not any("INSERT INTO clusters" in sql for sql, _params in db.statements)
