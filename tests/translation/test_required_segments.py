from __future__ import annotations

import json
import sqlite3
import sys
import types
from pathlib import Path

import numpy as np
import pytest


# Keep decomposition imports lightweight and independent of optional models.
gensim_module = types.ModuleType("gensim")
gensim_utils = types.ModuleType("gensim.utils")
gensim_utils.simple_preprocess = lambda text: [str(text)]  # type: ignore[attr-defined]
gensim_models = types.ModuleType("gensim.models")


class _DummyFastText:
    def __init__(self, *_args, **_kwargs):
        self.wv = self


gensim_models.FastText = _DummyFastText  # type: ignore[attr-defined]
gensim_module.utils = gensim_utils  # type: ignore[attr-defined]
gensim_module.models = gensim_models  # type: ignore[attr-defined]
sys.modules.setdefault("gensim", gensim_module)
sys.modules.setdefault("gensim.utils", gensim_utils)
sys.modules.setdefault("gensim.models", gensim_models)

sentence_module = sys.modules.setdefault(
    "sentence_transformers",
    types.ModuleType("sentence_transformers"),
)
sentence_module.SentenceTransformer = object  # type: ignore[attr-defined]
sentence_module.util = types.SimpleNamespace(  # type: ignore[attr-defined]
    cos_sim=lambda *_args, **_kwargs: np.asarray([[1.0]])
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from translation.decomposition import enumerate_attested_segmentations_with_diagnostics
from translation.repository import InsightsRepository
from translation.segment_constraints import (
    RequiredRootPreflightError,
    RequiredSegment,
    candidate_satisfies_required_segments,
    preflight_required_root_support,
    resolve_required_segment_specs,
)


def test_word_specs_resolve_unique_and_zero_based_offsets() -> None:
    constraints = resolve_required_segment_specs(
        "MADRIAX",
        ["MAD", "AX@5"],
        phrase=False,
    )
    lowercase_constraint = resolve_required_segment_specs(
        "MADRIAX",
        ["ax@5"],
        phrase=False,
    )

    assert constraints == [
        RequiredSegment(token_index=0, segment="MAD", start=0, end=3),
        RequiredSegment(token_index=0, segment="AX", start=5, end=7),
    ]
    assert lowercase_constraint == [
        RequiredSegment(token_index=0, segment="AX", start=5, end=7)
    ]


def test_phrase_specs_use_zero_based_token_and_character_indexes() -> None:
    constraints = resolve_required_segment_specs(
        "OL DORPHAL MADRIAX",
        ["0:L", "1:HAL", "2:AX@5"],
        phrase=True,
    )

    assert [(row.token_index, row.segment, row.start) for row in constraints] == [
        (0, "L", 1),
        (1, "HAL", 4),
        (2, "AX", 5),
    ]


def test_repeated_positionless_segment_requires_an_offset() -> None:
    with pytest.raises(ValueError, match="occurs more than once"):
        resolve_required_segment_specs("MADRIAX", ["A"], phrase=False)


def test_overlapping_required_segments_are_rejected() -> None:
    with pytest.raises(ValueError, match="overlap"):
        resolve_required_segment_specs(
            "MADRIAX",
            ["DRI", "RIA"],
            phrase=False,
        )


def test_attested_enumerator_preserves_required_segment_as_one_morph() -> None:
    constraints = resolve_required_segment_specs("MADRIAX", ["AX"], phrase=False)

    segmentations, _diagnostics = enumerate_attested_segmentations_with_diagnostics(
        "MADRIAX",
        {"MAD", "M", "A", "D", "R", "I", "IA", "AX", "X"},
        max_partial_per_index=100,
        max_full_segmentations=100,
        required_segments=constraints,
    )

    assert ["MAD", "R", "I", "AX"] in segmentations
    assert segmentations
    assert all("AX" in path for path in segmentations)
    assert all("X" not in path for path in segmentations)


def test_candidate_matching_supports_legacy_start_end_breakdown_span() -> None:
    constraint = RequiredSegment(token_index=0, segment="AX", start=5, end=7)
    maintained = {
        "breakdown": {
            "segments": [
                {"start": 0, "end": 5, "ngram": "MADRI"},
                {"start": 5, "end": 7, "ngram": "AX"},
            ]
        }
    }
    absorbed = {
        "breakdown": {
            "segments": [
                {"start": 0, "end": 4, "ngram": "MADR"},
                {"start": 4, "end": 7, "ngram": "IAX"},
            ]
        }
    }

    assert candidate_satisfies_required_segments(maintained, [constraint])
    assert not candidate_satisfies_required_segments(absorbed, [constraint])


def test_candidate_matching_checks_production_breakdown_span() -> None:
    constraint = RequiredSegment(token_index=0, segment="AX", start=5, end=7)
    maintained = {
        "breakdown": {
            "segments": [
                {"span": [0, 3], "text": "MAD", "ngram": "MAD"},
                {"span": [3, 5], "text": "RI", "ngram": "RI"},
                {"span": [5, 7], "text": "AX", "ngram": "AX"},
            ]
        }
    }
    absorbed = {
        "breakdown": {
            "segments": [
                {"span": [0, 4], "text": "MADR", "ngram": "MADR"},
                {"span": [4, 7], "text": "IAX", "ngram": "IAX"},
            ]
        }
    }
    malformed = {
        "breakdown": {
            "segments": [
                {"span": [5], "text": "AX", "ngram": "AX"},
                {"span": "5:7", "text": "AX", "ngram": "AX"},
            ]
        }
    }

    assert candidate_satisfies_required_segments(maintained, [constraint])
    assert not candidate_satisfies_required_segments(absorbed, [constraint])
    assert not candidate_satisfies_required_segments(malformed, [constraint])


class _PresenceRepository:
    variants = ["solo", "debate"]

    def __init__(self, presence: dict[str, dict[str, list[str]]]) -> None:
        self.presence = presence

    def require_variants(self, variants) -> None:
        assert list(variants) == ["solo", "debate"]

    def fetch_required_root_presence(self, roots, *, variants=None):
        return {
            root: {
                variant: list(self.presence.get(root, {}).get(variant, []))
                for variant in variants or []
            }
            for root in roots
        }


def test_preflight_requires_each_selected_database() -> None:
    repository = _PresenceRepository(
        {"AX": {"solo": ["cluster"], "debate": []}}
    )
    constraint = RequiredSegment(token_index=0, segment="AX", start=5, end=7)

    with pytest.raises(RequiredRootPreflightError, match="AX missing from debate"):
        preflight_required_root_support(
            repository,
            [constraint],
            variants=["solo", "debate"],
            dictionary_enabled=False,
        )


def test_required_root_presence_uses_accepted_root_gloss_not_cluster_ngram(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "debate.sqlite3"
    conn = sqlite3.connect(db_path)
    with conn:
        conn.executescript(
            """
            CREATE TABLE clusters (
                cluster_id INTEGER PRIMARY KEY,
                run_id TEXT,
                ngram TEXT NOT NULL,
                cluster_index INTEGER,
                glossator_def TEXT,
                action TEXT,
                verdict TEXT
            );
            CREATE VIEW root_glosses AS
            SELECT
                LOWER(TRIM(json_extract(glossator_def, '$.ROOT'))) AS root,
                json_extract(glossator_def, '$.DEFINITION') AS definition,
                json_extract(glossator_def, '$.CONFIDENCE.score') AS confidence_score,
                cluster_id AS source_cluster_id
            FROM clusters
            WHERE json_valid(glossator_def) = 1
              AND LOWER(json_extract(glossator_def, '$.EVALUATION')) = 'accepted';
            CREATE TABLE residual_details (
                residual_id INTEGER,
                cluster_id INTEGER
            );
            CREATE TABLE raw_defs (
                def_id INTEGER,
                cluster_id INTEGER,
                source_word TEXT,
                definition TEXT
            );
            CREATE TABLE root_residual_semantics (
                residual TEXT,
                group_idx INTEGER,
                glossator_def TEXT
            );
            CREATE TABLE morph_hypotheses (
                hyp_id INTEGER,
                morph TEXT,
                accepted INTEGER
            );
            """
        )
        conn.execute(
            "INSERT INTO clusters VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                4942,
                "new-run",
                "X",
                16,
                json.dumps(
                    {
                        "ROOT": "AX",
                        "EVALUATION": "accepted",
                        "DEFINITION": "celestial or divine domain suffix",
                        "CONFIDENCE": {"score": 0.85},
                    }
                ),
                "escalate",
                "True",
            ),
        )
        conn.execute(
            "INSERT INTO clusters VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                3436,
                "old-run",
                "AX",
                0,
                json.dumps(
                    {
                        "ROOT": "AX",
                        "EVALUATION": "rejected",
                    }
                ),
                "escalate",
                "False",
            ),
        )
    conn.close()

    repository = InsightsRepository(solo_path=None, debate_path=db_path)
    try:
        presence = repository.fetch_required_root_presence(
            ["AX"],
            variants=["debate"],
        )
    finally:
        repository.close()

    assert presence == {"AX": {"debate": ["root_glosses"]}}


def test_cluster_evidence_uses_root_glosses_as_the_semantic_lookup_key(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "debate.sqlite3"
    conn = sqlite3.connect(db_path)
    with conn:
        conn.executescript(
            """
            CREATE TABLE clusters (
                cluster_id INTEGER PRIMARY KEY,
                run_id TEXT,
                ngram TEXT NOT NULL,
                cluster_index INTEGER,
                glossator_def TEXT,
                action TEXT,
                verdict TEXT
            );
            CREATE VIEW root_glosses AS
            SELECT
                LOWER(TRIM(json_extract(glossator_def, '$.ROOT'))) AS root,
                json_extract(glossator_def, '$.DEFINITION') AS definition,
                json_extract(glossator_def, '$.CONFIDENCE.score') AS confidence_score,
                cluster_id AS source_cluster_id
            FROM clusters
            WHERE json_valid(glossator_def) = 1
              AND LOWER(json_extract(glossator_def, '$.EVALUATION')) = 'accepted';
            CREATE TABLE residual_details (
                residual_id INTEGER,
                cluster_id INTEGER
            );
            CREATE TABLE raw_defs (
                def_id INTEGER,
                cluster_id INTEGER,
                source_word TEXT,
                definition TEXT
            );
            CREATE TABLE root_residual_semantics (
                residual TEXT,
                group_idx INTEGER,
                glossator_def TEXT
            );
            CREATE TABLE morph_hypotheses (
                hyp_id INTEGER,
                morph TEXT,
                accepted INTEGER
            );
            """
        )
        conn.executemany(
            "INSERT INTO clusters VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    3436,
                    "old-run",
                    "AX",
                    0,
                    json.dumps({"ROOT": "AX", "EVALUATION": "rejected"}),
                    "escalate",
                    "False",
                ),
                (
                    4942,
                    "new-run",
                    "X",
                    16,
                    json.dumps(
                        {
                            "ROOT": "AX",
                            "EVALUATION": "accepted",
                            "DEFINITION": "celestial or divine domain suffix",
                            "CONFIDENCE": {"score": 0.85},
                        }
                    ),
                    "escalate",
                    "True",
                ),
            ],
        )
    conn.close()

    repository = InsightsRepository(solo_path=None, debate_path=db_path)
    try:
        clusters = repository.fetch_clusters("AX", variants=["debate"])
        rejected_grouping_key = repository.fetch_clusters("X", variants=["debate"])
        counts = repository.fetch_accepted_definition_counts(
            ["AX"], variants=["debate"]
        )
        glosses = repository.fetch_accepted_definition_glosses(
            ["AX"], variants=["debate"], include_residuals=False
        )
        diagnostics = repository.word_lookup_diagnostics(
            "AX", variants=["debate"]
        )
    finally:
        repository.close()

    assert [(row.cluster_id, row.ngram) for row in clusters] == [(4942, "AX")]
    assert rejected_grouping_key == []
    assert counts == {"AX": 1}
    assert glosses == {"AX": [("celestial or divine domain suffix", 0.85)]}
    assert diagnostics["counts"]["clusters"]["debate"] == 1


def test_canonical_dictionary_can_satisfy_all_selected_databases() -> None:
    repository = _PresenceRepository(
        {"L": {"solo": [], "debate": []}}
    )
    constraint = RequiredSegment(token_index=0, segment="L", start=1, end=2)

    report = preflight_required_root_support(
        repository,
        [constraint],
        variants=["solo", "debate"],
        dictionary_enabled=True,
        dictionary_entries=[{"word": "L", "canon_word": True}],
    )

    assert report["roots"]["L"]["canonical_dictionary"] is True
