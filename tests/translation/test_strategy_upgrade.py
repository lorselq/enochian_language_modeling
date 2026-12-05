"""Regression tests for the translation strategy upgrade work.

These tests focus on the new behavior introduced for single-word and
phrase-level translation:

- debate DB path selection prefers the populated extraction-only artifact;
- nested glossator payloads are parsed correctly;
- rejected residual pieces are treated as negative evidence;
- exact-word and provisional analyses are surfaced explicitly;
- phrase parsing uses global scoring rather than a greedy left-to-right read;
- provisional phrase observations accumulate in translation memory.
"""

from __future__ import annotations

import argparse
import copy
import json
import sqlite3
import sys
import types
from pathlib import Path

import pytest


def _install_dependency_shims() -> None:
    """Install lightweight import shims for optional heavy dependencies.

    The translation stack imports NumPy, gensim, sentence-transformers,
    RapidFuzz, and the query-model wrapper at module import time. These tests
    only exercise the orchestration logic, so small stand-ins keep the unit
    suite focused and runnable in minimal environments.
    """

    if "numpy" not in sys.modules:
        numpy_module = types.ModuleType("numpy")
        numpy_module.ndarray = list  # type: ignore[attr-defined]
        numpy_module.array = lambda values, dtype=None: list(values)  # type: ignore[attr-defined]
        numpy_module.asarray = lambda values, dtype=None: list(values)  # type: ignore[attr-defined]
        numpy_module.zeros = lambda size, dtype=float: [0.0] * int(size)  # type: ignore[attr-defined]
        numpy_module.dot = lambda left, right: sum(  # type: ignore[attr-defined]
            float(a) * float(b) for a, b in zip(left, right, strict=False)
        )
        numpy_module.linalg = types.SimpleNamespace(
            norm=lambda values: sum(float(value) ** 2 for value in values) ** 0.5
        )
        sys.modules["numpy"] = numpy_module

    gensim_module = sys.modules.setdefault("gensim", types.ModuleType("gensim"))
    gensim_utils = sys.modules.setdefault(
        "gensim.utils",
        types.ModuleType("gensim.utils"),
    )
    gensim_utils.simple_preprocess = lambda text, deacc=True, min_len=1: [  # type: ignore[attr-defined]
        str(text)
    ]

    gensim_models = sys.modules.setdefault(
        "gensim.models",
        types.ModuleType("gensim.models"),
    )

    class _DummyFastText:
        """Provide the minimal FastText surface used by embeddings helpers."""

        def __init__(self, *args, **kwargs) -> None:
            self.wv = self

        @classmethod
        def load(cls, _path: str) -> "_DummyFastText":
            return cls()

        def get_vector(self, _token: str) -> list[float]:
            return [0.0, 0.0, 0.0, 0.0]

        def similar_by_word(self, _word: str, topn: int = 5) -> list[tuple[str, float]]:
            return []

    gensim_models.FastText = _DummyFastText  # type: ignore[attr-defined]
    gensim_module.models = gensim_models  # type: ignore[attr-defined]
    gensim_module.utils = gensim_utils  # type: ignore[attr-defined]

    sentence_module = sys.modules.setdefault(
        "sentence_transformers",
        types.ModuleType("sentence_transformers"),
    )
    sentence_module.util = getattr(  # type: ignore[attr-defined]
        sentence_module,
        "util",
        types.SimpleNamespace(cos_sim=lambda *_args, **_kwargs: [[1.0]]),
    )

    class _DummySentenceTransformer:
        """Return a predictable embedding vector for definition clustering."""

        def __init__(self, *args, **kwargs) -> None:
            pass

        def encode(self, _text: str, normalize_embeddings: bool = True) -> list[float]:
            return [0.0, 0.0, 0.0, 0.0]

    sentence_module.SentenceTransformer = _DummySentenceTransformer  # type: ignore[attr-defined]

    rapidfuzz_module = sys.modules.setdefault(
        "rapidfuzz",
        types.ModuleType("rapidfuzz"),
    )
    rapidfuzz_module.process = types.SimpleNamespace(extract=lambda *args, **kwargs: [])  # type: ignore[attr-defined]
    rapidfuzz_module.fuzz = types.SimpleNamespace(ratio=lambda *args, **kwargs: 0)  # type: ignore[attr-defined]

    query_tool_module = types.ModuleType(
        "enochian_lm.root_extraction.tools.query_model_tool"
    )

    class _DummyQueryModelTool:
        """Return empty JSON so rendering code can fall back deterministically."""

        def __init__(self, *args, **kwargs) -> None:
            pass

        def _run(self, *args, **kwargs) -> dict[str, str]:
            return {"response_text": "{}"}

    query_tool_module.QueryModelTool = _DummyQueryModelTool  # type: ignore[attr-defined]
    sys.modules.setdefault(
        "enochian_lm.root_extraction.tools.query_model_tool",
        query_tool_module,
    )

    pydantic_module = sys.modules.setdefault("pydantic", types.ModuleType("pydantic"))

    class _DummyBaseModel:
        """Satisfy the dictionary loader's lightweight model declarations."""

        def __init__(self, *args, **kwargs) -> None:
            pass

    pydantic_module.BaseModel = _DummyBaseModel  # type: ignore[attr-defined]
    pydantic_module.Field = lambda default=None, **kwargs: default  # type: ignore[attr-defined]
    pydantic_module.field_validator = (  # type: ignore[attr-defined]
        lambda *args, **kwargs: (lambda func: func)
    )

    dotenv_module = sys.modules.setdefault("dotenv", types.ModuleType("dotenv"))
    dotenv_module.find_dotenv = lambda *args, **kwargs: ""  # type: ignore[attr-defined]
    dotenv_module.load_dotenv = lambda *args, **kwargs: False  # type: ignore[attr-defined]


_install_dependency_shims()
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from enochian_lm.common.config import get_config_paths
from enochian_lm.root_extraction.utils import candidate_finder as root_candidate_finder_module
from translation.decomposition import Decomposition
from translation.fnp import (
    RootFNPObservation,
    RootFNPProfile,
    aggregate_root_fnp_profile,
    analyze_candidate_fnp,
)
from translation.llm_synthesis import (
    _build_phrase_bundle_prompt,
    PhraseRenderBundleResult,
    PhraseRenderResult,
    _build_phrase_bundle_prompt,
    _build_phrase_footnote_fallback,
    _build_phrase_lay_render_prompt,
    _build_phrase_render_prompt,
    _compact_lay_gloss,
    _parse_phrase_bundle_response,
    _parse_phrase_lay_render_response,
    render_phrase_bundle,
    render_phrase_lay_translation,
    render_phrase_translation,
)
from translation import strategies as translation_strategies
from translation import scoring as translation_scoring
from translation import service as translation_service_module
from translation.memory import TranslationMemoryRepository
from translation.placeholder_glosses import (
    _definition_span_candidates,
    clean_translation_gloss,
    is_diagnostic_metalanguage,
    root_term_fallback_gloss,
    translation_surface_has_diagnostic_metalanguage,
)
from translation.phrase_service import (
    PhraseParseCandidate,
    PhraseTokenCandidate,
    PhraseTranslationService,
)
from translation import cli as translation_cli
from translation.repository import (
    AttestedDefinition,
    ClusterRecord,
    DictionaryMorph,
    InsightsRepository,
    ResidualSemanticRecord,
    WordEvidence,
    _parse_glossator_definition,
)
from translation.profiles import (
    analyze_head_modifier,
    load_translation_profile,
    score_decomposition_profile,
)
from translation.strategies import (
    compose_semantic_bundle,
    compute_complementarity_band_similarity,
    extract_definition_candidates,
)
from translation.service import SingleWordTranslationService
from translation.segment_constraints import resolve_required_segment_specs


class FakeCandidateFinder:
    """Expose the tiny candidate-finder interface the services need.

    These tests target translation orchestration, not n-gram search quality, so
    a small in-memory stub keeps the service under test while avoiding the
    heavyweight real candidate-finder setup.
    """

    def __init__(self, dictionary: dict[str, dict[str, object]] | None = None) -> None:
        self.dictionary = dictionary or {}
        self.min_n = 1
        self.max_n = 7
        self.beam_width = 5
        self.fasttext_model = None

    def close(self) -> None:
        """Mirror the real candidate-finder cleanup surface."""


class FakeDecompositionEngine:
    """Return a deterministic list of decompositions for one test scenario."""

    def __init__(self, decompositions: list[Decomposition]) -> None:
        self._decompositions = decompositions

    def generate_decompositions(
        self,
        word: str,
        evidence: WordEvidence,
        **_kwargs: object,
    ) -> tuple[list[Decomposition], dict[str, object]]:
        """Act like the beam-search layer without invoking real segmentation."""
        return copy.deepcopy(self._decompositions), {"decomposition_count": len(self._decompositions)}


class FakeRepository:
    """Supply deterministic evidence to the translation services.

    The upgrade work is mainly about how the services rank and combine evidence,
    so the repository fake focuses on returning clean, pre-shaped evidence
    payloads while still exposing the same public API as the real repository.
    """

    def __init__(
        self,
        *,
        evidence_by_word: dict[str, WordEvidence],
        support_clusters: dict[str, ClusterRecord] | None = None,
        rejected_morphs: set[str] | None = None,
        root_fnp_profiles: dict[str, RootFNPProfile] | None = None,
    ) -> None:
        self.variants = ["solo"]
        self._evidence_by_word = {
            word.upper(): copy.deepcopy(evidence)
            for word, evidence in evidence_by_word.items()
        }
        self._support_clusters = {
            morph.upper(): copy.deepcopy(record)
            for morph, record in (support_clusters or {}).items()
        }
        self._rejected_morphs = {morph.upper() for morph in (rejected_morphs or set())}
        self._root_fnp_profiles = {
            morph.upper(): copy.deepcopy(profile)
            for morph, profile in (root_fnp_profiles or {}).items()
        }
        self.fnp_prewarm_calls: list[set[str]] = []

    def close(self) -> None:
        """Mirror the real repository cleanup surface."""

    def require_variants(self, variants: list[str] | tuple[str, ...]) -> None:
        """Accept requested variants so service setup can proceed."""

    def fetch_word_evidence(
        self,
        word: str,
        variants=None,
        **_kwargs: object,
    ) -> WordEvidence:
        """Return a fresh evidence object so service mutation stays isolated."""
        normalized = word.upper()
        if normalized in self._evidence_by_word:
            return copy.deepcopy(self._evidence_by_word[normalized])
        return WordEvidence(word=normalized, variants_queried=["solo"])

    def fetch_morph_support(self, morphs, variants=None):
        """Return only accepted support records for the requested morphs."""
        clusters = []
        for morph in morphs:
            cluster = self._support_clusters.get(str(morph).upper())
            if cluster is not None:
                clusters.append(copy.deepcopy(cluster))
        return clusters, [], []

    def fetch_rejected_morphs(self, morphs, variants=None) -> set[str]:
        """Return the subset of requested morphs that are explicitly rejected."""
        return {
            str(morph).upper()
            for morph in morphs
            if str(morph).upper() in self._rejected_morphs
        }

    def fetch_accepted_definition_counts(self, morphs, variants=None) -> dict[str, int]:
        """Keep ambiguity scoring inert so tests stay focused on ranking policy."""
        return {}

    def fetch_accepted_definition_glosses(
        self,
        morphs,
        variants=None,
        include_clusters: bool = True,
        include_residuals: bool = True,
    ) -> dict[str, list[tuple[str, float | None]]]:
        """Keep definition clustering inert for these orchestration tests."""
        return {}

    def fetch_root_fnp_profiles(self, morphs, variants=None) -> dict[str, RootFNPProfile]:
        """Return requested deterministic FNP profiles for service integration tests."""
        requested = {str(morph).upper() for morph in morphs if morph}
        return {
            morph: copy.deepcopy(profile)
            for morph, profile in self._root_fnp_profiles.items()
            if morph in requested
        }

    def prewarm_root_fnp_profiles(self, morphs, variants=None) -> None:
        """Record phrase-service FNP prewarm calls without touching SQLite."""
        self.fnp_prewarm_calls.append({str(morph).upper() for morph in morphs if morph})

    def fasttext_diagnostics(self) -> dict[str, object]:
        """Return empty model diagnostics for stable assertions."""
        return {}

    def path_diagnostics(self) -> dict[str, object]:
        """Return empty path diagnostics for stable assertions."""
        return {}

    def word_lookup_diagnostics(self, word: str, variants=None) -> dict[str, object]:
        """Return a minimal lookup diagnostic payload."""
        return {"word": word, "variants": list(variants or self.variants)}


class FakeWordService:
    """Provide predictable token analyses to the phrase translation service."""

    def __init__(
        self,
        *,
        results_by_word: dict[str, dict[str, object]],
        dictionary: dict[str, dict[str, object]] | None = None,
    ) -> None:
        self._results_by_word = {
            word.upper(): copy.deepcopy(result)
            for word, result in results_by_word.items()
        }
        self.candidate_finder = types.SimpleNamespace(dictionary=dictionary or {})
        self.repository = types.SimpleNamespace(variants=["solo"])
        self.active_variants = ["solo"]
        self.llm_enabled = False
        self.llm_use_remote = False

    def translate_word(self, word: str, **_kwargs: object) -> dict[str, object]:
        """Return the prebuilt single-word result for the requested token."""
        return copy.deepcopy(self._results_by_word[word.upper()])

    def close(self) -> None:
        """Mirror the real word-service cleanup surface."""


def _cluster_record(
    morph: str,
    definition: str,
    *,
    cluster_id: int = 1,
    semantic_core: list[str] | None = None,
    negative_contrast: list[str] | None = None,
) -> ClusterRecord:
    """Build a compact accepted cluster record for a target morph."""
    glossator_payload: dict[str, object] = {"DEFINITION": definition, "REJECTED": False}
    if semantic_core:
        glossator_payload["SEMANTIC_CORE"] = list(semantic_core)
    if negative_contrast:
        glossator_payload["NEGATIVE_CONTRAST"] = list(negative_contrast)
    return ClusterRecord(
        variant="solo",
        cluster_id=cluster_id,
        run_id="run-1",
        ngram=morph,
        cluster_index=0,
        glossator_def=json.dumps(glossator_payload),
        residual_explained=None,
        residual_ratio=None,
        residual_headline=None,
        residual_focus_prompt=None,
        semantic_coverage=None,
        cohesion=None,
        semantic_cohesion=None,
        best_config=None,
        residual_details=[],
        raw_definitions=[],
    )


def _residual_record(
    residual: str,
    definition: str,
    *,
    parent_word: str | None = None,
) -> ResidualSemanticRecord:
    """Build a residual-semantic record for placeholder-anchor regressions.

    The placeholder demotion tests need the same raw residual headline shape the
    production pipeline sees when a whole-word anchor is derived from residual
    evidence rather than a grounded dictionary or cluster gloss.
    """

    normalized_parent = parent_word or residual
    return ResidualSemanticRecord(
        variant="solo",
        run_id="run-1",
        residual=residual,
        parent_word=normalized_parent,
        group_index=0,
        group_size=1,
        glossator_def=json.dumps({"DEFINITION": definition, "REJECTED": False}),
        glossator_prompt=None,
        residual_headline=definition,
        residual_focus_prompt=None,
        semantic_coverage=None,
        cohesion=None,
        semantic_cohesion=None,
        residual_explained=None,
        residual_ratio=None,
        derivational_validity=None,
        rebuttal_resilience=None,
        created_at=None,
    )


def _fnp_profile(
    root: str,
    *,
    nounness: float,
    modifier: float,
    verbness: float,
    definition: str,
    confidence: float = 0.9,
    prefix: float = 0.2,
    suffix: float = 0.2,
    free: float = 0.6,
    observed_prefix_count: int = 0,
    observed_suffix_count: int = 0,
    observed_infix_count: int = 0,
    observed_free_count: int = 1,
    semantic_core: list[str] | None = None,
    decoding_guide: str | None = None,
) -> RootFNPProfile:
    """Build a compact root FNP profile for service-level tests.

    The production repository aggregates these profiles from SQLite. Tests use
    this helper to supply the same typed shape without depending on the large
    debate database.
    """

    profile = aggregate_root_fnp_profile(
        root,
        [
            RootFNPObservation(
                root=root,
                variant="solo",
                source_cluster_id=1,
                nounness=nounness,
                modifier=modifier,
                verbness=verbness,
                confidence=confidence,
                definition=definition,
                semantic_core_terms=list(semantic_core or [definition]),
                decoding_guide=decoding_guide,
                attachment_prefix_likelihood=prefix,
                attachment_suffix_likelihood=suffix,
                attachment_free_likelihood=free,
                observed_prefix_count=observed_prefix_count,
                observed_suffix_count=observed_suffix_count,
                observed_infix_count=observed_infix_count,
                observed_free_count=observed_free_count,
            )
        ],
    )
    assert profile is not None
    return profile


def _word_candidate(
    definition: str | None,
    *,
    analysis_type: str,
    score: float,
    confidence: float,
    morphs: list[str] | None = None,
    definitions: list[str] | None = None,
    warnings: list[str] | None = None,
    provenance: str | None = None,
    definition_trace: dict[str, object] | None = None,
    semantic_core: list[str] | None = None,
    negative_contrast: list[str] | None = None,
    surface_gloss_strategy: str | None = None,
    meanings: list[dict[str, object]] | None = None,
    semantic_bundle: list[dict[str, object]] | None = None,
    bundle_surface_gloss: str | None = None,
    bundle_head_gloss: str | None = None,
    bundle_function_profile: str | None = None,
    bundle_coherence_score: float | None = None,
    blind_mode_whole_word_rescue: bool = False,
    blind_mode_rescue_note: str | None = None,
    concatenated_meanings: str | None = None,
    root_fnp_profiles: dict[str, object] | None = None,
    candidate_fnp_profile: dict[str, float] | None = None,
    candidate_function_hypotheses: list[dict[str, object]] | None = None,
    inferred_word_function: str | None = None,
    fnp_confidence: float | None = None,
    head_analysis: dict[str, object] | None = None,
    fnp_evidence: list[str] | None = None,
    fnp_warnings: list[str] | None = None,
) -> dict[str, object]:
    """Build a translation candidate payload in the service's public schema."""
    surface = morphs or ["TOKEN"]
    normalized_definitions = []
    if definition is not None:
        normalized_definitions.append(definition)
    if definitions:
        normalized_definitions.extend(definitions)
    unique_definitions = list(dict.fromkeys(normalized_definitions))
    candidate_meanings = meanings
    if candidate_meanings is None:
        candidate_meanings = [
            {
                "morph": surface[0],
                "canonical": surface[0],
                "definition": definition,
                "definitions": unique_definitions,
                "provenance": provenance or analysis_type,
                "anchor_strength": 1.0,
                "semantic_core": list(semantic_core or []),
                "semantic_core_terms": list(semantic_core or []),
                "negative_contrast": list(negative_contrast or []),
                "surface_gloss": definition,
                "surface_gloss_strategy": surface_gloss_strategy or "cleaned_definition",
                "definition_trace": definition_trace
                or {
                    "selected_definition": definition,
                    "raw_selected_definition": definition,
                    "selected_source": provenance or analysis_type,
                    "selected_quality": 1.0,
                    "selected_semantic_core": list(semantic_core or []),
                    "selected_negative_contrast": list(negative_contrast or []),
                    "surface_gloss": definition,
                    "surface_gloss_strategy": surface_gloss_strategy or "cleaned_definition",
                    "runner_ups": [],
                    "suppressed": [],
                    "blind_dictionary_fallback": False,
                    "negative_contrast_penalties": [],
                    "meta_linguistic_rejections": [],
                },
            }
        ]
    candidate: dict[str, object] = {
        "rank": 1,
        "analysis_type": analysis_type,
        "morphs": list(surface),
        "score": score,
        "confidence": confidence,
        "meanings": candidate_meanings,
        "warnings": list(warnings or []),
        "semantic_bundle": list(semantic_bundle or []),
        "bundle_surface_gloss": bundle_surface_gloss,
        "bundle_head_gloss": bundle_head_gloss,
        "bundle_function_profile": bundle_function_profile,
        "bundle_coherence_score": bundle_coherence_score,
        "blind_mode_whole_word_rescue": blind_mode_whole_word_rescue,
        "blind_mode_rescue_note": blind_mode_rescue_note,
        "concatenated_meanings": concatenated_meanings,
    }
    if candidate_fnp_profile is not None:
        candidate["root_fnp_profiles"] = dict(root_fnp_profiles or {})
        candidate["candidate_fnp_profile"] = dict(candidate_fnp_profile)
        candidate["candidate_function_hypotheses"] = list(
            candidate_function_hypotheses or []
        )
        candidate["inferred_word_function"] = inferred_word_function or "mixed_or_uncertain"
        candidate["fnp_confidence"] = fnp_confidence if fnp_confidence is not None else 0.0
        candidate["head_analysis"] = dict(head_analysis or {})
        candidate["fnp_evidence"] = list(fnp_evidence or [])
        candidate["fnp_warnings"] = list(fnp_warnings or [])
    return candidate


def _word_result(
    word: str,
    *candidates: dict[str, object],
    fallback_morphs: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Wrap candidate payloads in the single-word result schema."""
    return {
        "word": word,
        "variants_queried": ["solo"],
        "strategy": "prefer-balance",
        "evidence_mode": "all",
        "weighting_enabled": True,
        "llm_enabled": False,
        "llm_mode": None,
        "llm_context": None,
        "timestamp": "2026-03-29T00:00:00Z",
        "candidates": list(candidates),
        "evidence": {},
        "fallback_morphs": list(fallback_morphs or []),
        "diagnostics": {},
    }


def _phrase_meaning(
    morph: str,
    definition: str,
    *,
    provenance: str = "cluster",
    semantic_core: list[str] | None = None,
) -> dict[str, object]:
    """Build a phrase candidate meaning row for focused renderer regressions.

    The phrase-service tests below need precise morph-by-morph payloads without
    invoking the full decomposition stack. This helper mirrors the public
    meaning schema enough for bundle selection, numeric suppression, and
    footnote fallback assertions to exercise the production code paths.
    """

    terms = list(semantic_core or ([] if provenance == "dictionary" else [definition]))
    return {
        "morph": morph,
        "canonical": morph,
        "definition": definition,
        "definitions": [definition],
        "raw_definition": definition,
        "provenance": provenance,
        "anchor_strength": 1.0,
        "semantic_core": terms,
        "semantic_core_terms": terms,
        "negative_contrast": [],
        "surface_gloss": definition,
        "surface_gloss_strategy": "cleaned_definition",
        "definition_trace": {
            "selected_definition": definition,
            "raw_selected_definition": definition,
            "selected_source": provenance,
            "selected_quality": 1.0,
            "selected_semantic_core": terms,
            "selected_negative_contrast": [],
            "surface_gloss": definition,
            "surface_gloss_strategy": "cleaned_definition",
            "runner_ups": [],
            "suppressed": [],
            "blind_dictionary_fallback": False,
            "negative_contrast_penalties": [],
            "meta_linguistic_rejections": [],
        },
    }


def _phrase_candidate_for_gloss(
    token: str,
    gloss: str,
    *,
    morphs: list[str] | None = None,
    meanings: list[dict[str, object]] | None = None,
    score: float = 10.0,
) -> dict[str, object]:
    """Create a word-service candidate with bundle fields aligned to one gloss.

    These regressions focus on phrase assembly rather than candidate discovery,
    so this helper supplies the bundle head explicitly when a test needs the
    phrase layer to choose the semantic focus of a multi-morph token.
    """

    candidate_meanings = meanings or [_phrase_meaning(token, gloss)]
    return _word_candidate(
        gloss,
        analysis_type="compositional",
        score=score,
        confidence=0.82,
        morphs=morphs or [token],
        meanings=candidate_meanings,
        semantic_bundle=[
            {
                "morph": str(meaning["morph"]),
                "surface_gloss": str(meaning["definition"]),
                "semantic_core_terms": list(meaning.get("semantic_core_terms") or []),
                "negative_contrast": [],
                "provenance": str(meaning.get("provenance") or "cluster"),
                "function_profile": None,
                "kind": "content",
                "head_gloss": str(meaning["definition"]),
                "quality": 1.0,
                "raw_definition": str(meaning["definition"]),
            }
            for meaning in candidate_meanings
        ],
        bundle_surface_gloss=gloss,
        bundle_head_gloss=gloss,
        bundle_function_profile="content",
        bundle_coherence_score=0.9,
        semantic_core=[gloss],
    )


def test_config_prefers_populated_debate_database() -> None:
    """Keep debate translation pointed at whichever on-disk SQLite file is populated.

    The repo has carried both a canonical debate path and, at times, an
    extraction-only fallback. This regression should follow the current
    workspace truth instead of hard-coding which filename happens to be
    populated in one snapshot.
    """
    paths = get_config_paths()

    assert paths["debate_primary"].exists()
    populated_candidates = [
        path
        for path in (paths["debate_primary"], paths["debate_extraction_only"])
        if path.exists() and path.stat().st_size > 0
    ]
    assert populated_candidates
    assert paths["debate"] in populated_candidates


def test_debate_repository_opens_the_selected_extraction_only_database() -> None:
    """Verify the configured debate path is immediately usable by translation."""
    paths = get_config_paths()
    repository = InsightsRepository(solo_path=None, debate_path=paths["debate"])
    try:
        assert repository.variants == ["debate"]
    finally:
        repository.close()


def test_parse_glossator_definition_reads_nested_raw_text_payload() -> None:
    """Recover accepted definitions even when the payload is nested in RAW_TEXT."""
    payload = json.dumps(
        {
            "RAW_TEXT": "```json\n"
            '{"DEFINITION":"sword","REJECTED":false}'
            "\n```"
        }
    )

    assert _parse_glossator_definition(payload) == ("sword", False)


def test_fetch_rejected_morphs_uses_nested_rejected_payload(tmp_path: Path) -> None:
    """Surface rejected residual pieces so translation can penalize them."""
    db_path = tmp_path / "rejected.sqlite3"
    conn = sqlite3.connect(db_path)
    with conn:
        conn.execute(
            """
            CREATE TABLE root_residual_semantics (
                residual TEXT,
                glossator_def TEXT,
                group_idx INTEGER
            );
            """
        )
        conn.execute(
            """
            INSERT INTO root_residual_semantics (residual, glossator_def, group_idx)
            VALUES (?, ?, ?);
            """,
            (
                "PSAD",
                json.dumps(
                    {
                        "RAW_TEXT": "```json\n"
                        '{"DEFINITION":"","REJECTED":true}'
                        "\n```"
                    }
                ),
                0,
            ),
        )
    conn.close()

    repository = InsightsRepository(solo_path=db_path, debate_path=None)
    try:
        assert repository.fetch_rejected_morphs(["PSAD"], variants=["solo"]) == {"PSAD"}
    finally:
        repository.close()


def test_root_fnp_aggregation_keeps_stable_and_noisy_profiles_distinct() -> None:
    """Aggregate FNP axes without collapsing mixed roots into hard POS labels."""

    clean = aggregate_root_fnp_profile(
        "CAOS",
        [
            RootFNPObservation(
                root="CAOS",
                variant="solo",
                nounness=0.92,
                modifier=0.16,
                verbness=0.08,
                confidence=0.9,
                definition="place of governance",
                semantic_core_terms=["place", "governance"],
                observed_free_count=3,
            ),
            RootFNPObservation(
                root="CAOS",
                variant="solo",
                nounness=0.88,
                modifier=0.20,
                verbness=0.11,
                confidence=0.85,
                definition="seat",
                semantic_core_terms=["seat"],
                observed_free_count=2,
            ),
        ],
    )
    noisy = aggregate_root_fnp_profile(
        "D",
        [
            RootFNPObservation(
                root="D",
                variant="solo",
                nounness=0.95,
                modifier=0.05,
                verbness=0.10,
                confidence=0.8,
                definition="thing",
                observed_prefix_count=4,
            ),
            RootFNPObservation(
                root="D",
                variant="solo",
                nounness=0.10,
                modifier=0.90,
                verbness=0.10,
                confidence=0.75,
                definition="of",
                observed_suffix_count=5,
            ),
            RootFNPObservation(
                root="D",
                variant="solo",
                nounness=0.10,
                modifier=0.15,
                verbness=0.92,
                confidence=0.7,
                definition="do",
                observed_infix_count=3,
            ),
        ],
    )

    assert clean is not None
    assert clean.profile["nounness"] > 0.88
    assert clean.instability < 0.04
    assert clean.authority_weight > 0.45
    axis_total = (
        clean.profile["nounness"]
        + clean.profile["modifier"]
        + clean.profile["verbness"]
    )
    assert abs(axis_total - 1.0) > 0.01
    assert noisy is not None
    assert noisy.instability > clean.instability
    assert noisy.ambiguity_score > clean.ambiguity_score
    assert any("short" in warning.lower() for warning in noisy.warnings)


def test_repository_fetch_root_fnp_profiles_batches_accepted_rows_and_examples(
    tmp_path: Path,
) -> None:
    """Build root FNP profiles from accepted SQLite rows plus evidence snippets."""

    db_path = tmp_path / "fnp.sqlite3"
    conn = sqlite3.connect(db_path)
    with conn:
        conn.execute(
            """
            CREATE TABLE root_glosses (
                root TEXT,
                evaluation TEXT,
                definition TEXT,
                semantic_core TEXT,
                decoding_guide TEXT,
                pos_bias_nounness REAL,
                pos_bias_modifier REAL,
                pos_bias_verbness REAL,
                attachment_prefix_likelihood REAL,
                attachment_suffix_likelihood REAL,
                attachment_free_likelihood REAL,
                attachment_productivity REAL,
                confidence_score REAL,
                source_cluster_id INTEGER
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE root_attachment_profile (
                root TEXT,
                observed_prefix_count INTEGER,
                observed_suffix_count INTEGER,
                observed_infix_count INTEGER,
                observed_free_count INTEGER,
                estimated_profile TEXT,
                source_cluster_id INTEGER
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE root_evidence_examples (
                root TEXT,
                evidence_word TEXT,
                evidence_definition TEXT,
                evidence_loc TEXT,
                role TEXT,
                effect TEXT,
                sense_alignment TEXT,
                confidence REAL,
                note TEXT,
                source_cluster_id INTEGER
            );
            """
        )
        conn.execute(
            """
            INSERT INTO root_glosses
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                "caos",
                "accepted",
                "place of governance",
                json.dumps(["place", "governance"]),
                "Functions as a stable nominal head.",
                0.91,
                0.18,
                0.08,
                0.12,
                0.22,
                0.86,
                0.74,
                0.9,
                10,
            ),
        )
        conn.execute(
            """
            INSERT INTO root_glosses
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                "caos",
                "rejected",
                "spurious action",
                json.dumps(["noise"]),
                "Should not participate.",
                0.05,
                0.05,
                0.95,
                0.0,
                0.0,
                0.0,
                0.0,
                0.99,
                11,
            ),
        )
        conn.execute(
            """
            INSERT INTO root_attachment_profile
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            ("caos", 1, 2, 0, 5, "free nominal", 10),
        )
        conn.execute(
            """
            INSERT INTO root_evidence_examples
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                "caos",
                "CAOSG",
                "seat of governance",
                "loc-1",
                "free",
                "head",
                "strong",
                0.88,
                "nominal context",
                10,
            ),
        )
    conn.close()

    repository = InsightsRepository(solo_path=db_path, debate_path=None)
    try:
        first = repository.fetch_root_fnp_profiles(["CAOS", "missing"], variants=["solo"])
        second = repository.fetch_root_fnp_profiles(["caos"], variants=["solo"])
    finally:
        repository.close()

    assert set(first) == {"CAOS"}
    profile = first["CAOS"]
    assert second["CAOS"].profile == profile.profile
    assert profile.profile["nounness"] > 0.9
    assert profile.profile["verbness"] < 0.2
    assert profile.attachment_profile["observed_free_count"] == 5
    assert any("CAOSG" in example for example in profile.representative_evidence_examples)


def test_repository_root_fnp_profiles_fall_back_when_views_are_missing(
    tmp_path: Path,
) -> None:
    """Keep FNP optional for older or minimal SQLite fixtures."""

    db_path = tmp_path / "minimal-fnp.sqlite3"
    conn = sqlite3.connect(db_path)
    with conn:
        conn.execute(
            """
            CREATE TABLE root_glosses (
                root TEXT,
                evaluation TEXT,
                definition TEXT
            );
            """
        )
        conn.execute(
            "INSERT INTO root_glosses VALUES (?, ?, ?);",
            ("CAOS", "accepted", "place"),
        )
    conn.close()

    repository = InsightsRepository(solo_path=db_path, debate_path=None)
    try:
        assert repository.fetch_root_fnp_profiles(["CAOS"], variants=["solo"]) == {}
    finally:
        repository.close()


def test_translate_word_prioritizes_dictionary_exact_candidates() -> None:
    """Expose exact dictionary items as the lead non-provisional reading."""
    evidence = WordEvidence(
        word="OD",
        variants_queried=["solo"],
        dictionary_morphs={
            "OD": DictionaryMorph(
                morph="OD",
                definition="self",
                senses=["self", "the selfsame"],
                part_of_speech="pronoun",
            )
        },
    )
    repository = FakeRepository(evidence_by_word={"OD": evidence})
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(
            {"od": {"canonical": "OD", "pos": "pronoun"}}
        ),
        repository=repository,
        llm_enabled=False,
    )
    service._decomposition_engine = FakeDecompositionEngine([])

    result = service.translate_word("od", llm=False, use_beam_search=True)

    assert result["candidates"]
    lead = result["candidates"][0]
    assert lead["analysis_type"] == "dictionary_exact"
    assert lead["meanings"][0]["definition"] == "self"
    assert float(lead["confidence"]) >= 0.98


def test_translate_word_drops_constraint_violations_before_llm() -> None:
    evidence = WordEvidence(
        word="MADRIAX",
        variants_queried=["solo"],
        direct_clusters=[
            _cluster_record("MADR", "foundation", cluster_id=930),
            _cluster_record("IAX", "celestial field", cluster_id=931),
            _cluster_record("AX", "surround", cluster_id=932),
        ],
    )
    repository = FakeRepository(evidence_by_word={"MADRIAX": evidence})
    repository.fetch_required_root_presence = lambda roots, variants=None: {
        root: {variant: ["cluster"] for variant in variants or []}
        for root in roots
    }
    llm_calls: list[object] = []
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=True,
        llm_adapter=lambda *args, **kwargs: llm_calls.append((args, kwargs)),
    )
    service._decomposition_engine = FakeDecompositionEngine(
        [
            Decomposition(
                morphs=["MADR", "IAX"],
                canonicals=["MADR", "IAX"],
                beam_score=1.0,
                breakdown={
                    "segments": [
                        {"start": 0, "end": 4, "ngram": "MADR"},
                        {"start": 4, "end": 7, "ngram": "IAX"},
                    ],
                    "uncovered": [],
                    "coverage_ratio": 1.0,
                    "residual_ratio": 0.0,
                },
            )
        ]
    )
    constraints = resolve_required_segment_specs(
        "MADRIAX",
        ["AX@5"],
        phrase=False,
    )

    result = service.translate_word(
        "MADRIAX",
        variants=["solo"],
        use_beam_search=True,
        required_segments=constraints,
        llm=True,
    )

    assert result["candidates"] == []
    assert result["required_segments"] == [constraints[0].as_dict()]
    assert llm_calls == []


def test_translate_word_keeps_required_segment_in_production_breakdown_span() -> None:
    evidence = WordEvidence(
        word="MADRIAX",
        variants_queried=["solo"],
        direct_clusters=[
            _cluster_record("MAD", "divine purity", cluster_id=933),
            _cluster_record("RI", "celestial authority", cluster_id=934),
            _cluster_record("AX", "heavenly domain", cluster_id=935),
        ],
    )
    repository = FakeRepository(evidence_by_word={"MADRIAX": evidence})
    repository.fetch_required_root_presence = lambda roots, variants=None: {
        root: {variant: ["cluster"] for variant in variants or []}
        for root in roots
    }
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=False,
    )
    service._decomposition_engine = FakeDecompositionEngine(
        [
            Decomposition(
                morphs=["MAD", "RI", "AX"],
                canonicals=["MAD", "RI", "AX"],
                beam_score=1.0,
                breakdown={
                    "segments": [
                        {"span": [0, 3], "text": "MAD", "ngram": "MAD"},
                        {"span": [3, 5], "text": "RI", "ngram": "RI"},
                        {"span": [5, 7], "text": "AX", "ngram": "AX"},
                    ],
                    "uncovered": [],
                    "coverage_ratio": 1.0,
                    "residual_ratio": 0.0,
                },
            )
        ]
    )
    constraints = resolve_required_segment_specs(
        "MADRIAX",
        ["AX@5"],
        phrase=False,
    )

    result = service.translate_word(
        "MADRIAX",
        variants=["solo"],
        allow_dictionary=False,
        use_beam_search=True,
        required_segments=constraints,
        llm=False,
    )

    assert [candidate["morphs"] for candidate in result["candidates"]] == [
        ["MAD", "RI", "AX"]
    ]
    assert result["diagnostics"]["decomposition"]["selected"] == 1
    assert result["required_segments"] == [constraints[0].as_dict()]


def test_translate_word_no_dictionary_suppresses_only_dictionary_exact() -> None:
    """Allow DB whole-word anchors while removing the exact dictionary answer.

    `--no-dictionary` is intentionally less strict than blind retranslation:
    it should remove the canonical dictionary exact match without disabling
    exact accepted database evidence for the same surface word.
    """

    evidence = WordEvidence(
        word="OD",
        variants_queried=["solo"],
        direct_clusters=[_cluster_record("OD", "joining force", cluster_id=910)],
        dictionary_morphs={
            "OD": DictionaryMorph(
                morph="OD",
                definition="self",
                senses=["self", "the selfsame"],
                part_of_speech="pronoun",
            )
        },
    )
    repository = FakeRepository(evidence_by_word={"OD": evidence})
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(
            {"od": {"canonical": "OD", "pos": "pronoun"}}
        ),
        repository=repository,
        llm_enabled=False,
    )
    service._decomposition_engine = FakeDecompositionEngine([])

    result = service.translate_word(
        "od",
        llm=False,
        allow_dictionary=False,
        use_beam_search=True,
    )

    assert result["dictionary_enabled"] is False
    assert result["candidates"]
    lead = result["candidates"][0]
    assert lead["analysis_type"] == "whole_word_anchor"
    assert lead["meanings"][0]["provenance"] == "cluster"
    assert lead["meanings"][0]["definition"] == "joining force"
    assert all(
        candidate["analysis_type"] != "dictionary_exact"
        for candidate in result["candidates"]
    )
    assert result["evidence"]["dictionary_morphs"] == 0
    assert any(
        "Suppressed exact dictionary match for OD" in note
        for note in result["diagnostics"]["dictionary"]["suppressed"]
    )


def test_translate_word_no_whole_word_suppresses_dictionary_exact_and_prefers_split() -> None:
    """Blind retranslation should not let exact dictionary entries short-circuit parsing.

    The broadened `--no-whole-word(s)` mode is meant for blind retranslations,
    where dictionary exact matches would otherwise leak the canonical answer.
    This regression proves the exact dictionary read is removed and the
    productive decomposition can win instead.
    """

    evidence = WordEvidence(
        word="MICAOLZ",
        variants_queried=["solo"],
        dictionary_morphs={
            "MICAOLZ": DictionaryMorph(
                morph="MICAOLZ",
                definition="mighty",
                senses=["mighty"],
                part_of_speech="adjective",
            )
        },
    )
    repository = FakeRepository(
        evidence_by_word={"MICAOLZ": evidence},
        support_clusters={
            "MI": _cluster_record("MI", "force", cluster_id=10),
            "CA": _cluster_record("CA", "center", cluster_id=11),
            "OLZ": _cluster_record("OLZ", "brightness", cluster_id=12),
        },
    )
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=False,
    )
    service._decomposition_engine = FakeDecompositionEngine(
        [
            Decomposition(
                morphs=["MI", "CA", "OLZ"],
                canonicals=["MI", "CA", "OLZ"],
                beam_score=8.5,
                breakdown={
                    "segments": [
                        {"start": 0, "end": 2, "ngram": "MI", "canonical": "MI"},
                        {"start": 2, "end": 4, "ngram": "CA", "canonical": "CA"},
                        {"start": 4, "end": 7, "ngram": "OLZ", "canonical": "OLZ"},
                    ],
                    "uncovered": [],
                    "coverage_ratio": 1.0,
                    "residual_ratio": 0.0,
                },
                morph_support={"MI": "cluster", "CA": "cluster", "OLZ": "cluster"},
            )
        ]
    )

    result = service.translate_word(
        "micaolz",
        llm=False,
        allow_whole_word=False,
        use_beam_search=True,
    )

    assert result["candidates"]
    assert result["candidates"][0]["analysis_type"] == "compositional"
    assert all(
        candidate["analysis_type"] != "dictionary_exact"
        for candidate in result["candidates"]
    )
    blind = result["diagnostics"]["blind_retranslation"]
    assert blind["enabled"] is True
    assert blind["short_root_max_len"] == 4
    assert any(
        "suppressed exact dictionary match for MICAOLZ" in note
        for note in blind["suppressed"]
    )


def test_translate_word_compositional_meanings_preserve_cluster_provenance() -> None:
    """Keep each selected morph gloss traceable to its accepted cluster row.

    Debugging GOHO/OHIO-style cases requires knowing which accepted cluster
    supplied the gloss after definition selection. This regression proves the
    selected meaning and its definition trace keep the cluster ID, variant, and
    run metadata that the repository already fetched.
    """

    go_cluster = _cluster_record("GO", "authoritative vocal utterance", cluster_id=3050)
    ho_cluster = _cluster_record(
        "HO",
        "sacred authority",
        cluster_id=3069,
        semantic_core=["sacred authority"],
        negative_contrast=["lamentation"],
    )
    go_cluster.semantic_coverage = 0.94
    go_cluster.cohesion = 0.91
    ho_cluster.semantic_coverage = 0.97
    ho_cluster.cohesion = 0.96
    repository = FakeRepository(
        evidence_by_word={"GOHO": WordEvidence(word="GOHO", variants_queried=["solo"])},
        support_clusters={"GO": go_cluster, "HO": ho_cluster},
    )
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=False,
    )
    service._decomposition_engine = FakeDecompositionEngine(
        [
            Decomposition(
                morphs=["GO", "HO"],
                canonicals=["GO", "HO"],
                beam_score=1.0,
                breakdown={
                    "segments": [],
                    "uncovered": [],
                    "coverage_ratio": 1.0,
                    "residual_ratio": 0.0,
                },
                morph_support={"GO": "cluster", "HO": "cluster"},
            )
        ]
    )

    result = service.translate_word(
        "goho",
        llm=False,
        use_beam_search=True,
        top_k=1,
    )

    meanings = result["candidates"][0]["meanings"]
    ho_meaning = next(meaning for meaning in meanings if meaning["morph"] == "HO")
    assert ho_meaning["cluster_id"] == 3069
    assert ho_meaning["source_cluster_id"] == 3069
    assert ho_meaning["source_variant"] == "solo"
    assert ho_meaning["source_run_id"] == "run-1"
    assert ho_meaning["source_cluster_index"] == 0
    assert ho_meaning["definition_trace"]["selected_source_detail"]["cluster_id"] == 3069
    assert ho_meaning["definition_trace"]["selected_negative_contrast"] == ["lamentation"]


def test_translate_word_no_whole_word_keeps_short_db_root_anchor() -> None:
    """Blind retranslation still allows very short DB-backed root anchors.

    The new mode should remain usable for root-like tokens such as `NA`, where
    exact dictionary suppression should not force an unnecessary decomposition
    if the DB already strongly supports the short form itself.
    """

    evidence = WordEvidence(
        word="NA",
        variants_queried=["solo"],
        direct_clusters=[_cluster_record("NA", "divine essence", cluster_id=20)],
    )
    repository = FakeRepository(evidence_by_word={"NA": evidence})
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=False,
    )
    service._decomposition_engine = FakeDecompositionEngine([])

    result = service.translate_word(
        "na",
        llm=False,
        allow_whole_word=False,
        use_beam_search=True,
    )

    assert result["candidates"]
    assert result["candidates"][0]["analysis_type"] == "whole_word_anchor"
    assert result["candidates"][0]["meanings"][0]["definition"] == "divine essence"
    assert result["diagnostics"]["blind_retranslation"]["suppressed"] == []


def test_translate_word_no_whole_word_suppresses_long_db_anchor() -> None:
    """Blind retranslation should drop long DB-backed whole-word anchors.

    Long exact DB anchors such as `OVOARS` are precisely the kind of
    pre-solved readings that make blind retranslations feel like cheating. This
    regression proves those anchors disappear when the broadened flag is used.
    """

    evidence = WordEvidence(
        word="OVOARS",
        variants_queried=["solo"],
        direct_clusters=[_cluster_record("OVOARS", "center", cluster_id=30)],
    )
    repository = FakeRepository(evidence_by_word={"OVOARS": evidence})
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=False,
    )
    service._decomposition_engine = FakeDecompositionEngine([])

    result = service.translate_word(
        "ovoars",
        llm=False,
        allow_whole_word=False,
        use_beam_search=True,
    )

    assert result["candidates"] == []
    assert any(
        "suppressed long whole-word DB anchor for OVOARS" in note
        for note in result["diagnostics"]["blind_retranslation"]["suppressed"]
    )


def test_translate_word_rejected_piece_does_not_survive_split_filter() -> None:
    """Prefer a supported whole-word anchor over a split containing rejected evidence."""
    whole_word_cluster = _cluster_record("NAZPSAD", "sword", cluster_id=10)
    supported_piece = _cluster_record("NAZ", "pillar", cluster_id=11)
    evidence = WordEvidence(
        word="NAZPSAD",
        variants_queried=["solo"],
        direct_clusters=[whole_word_cluster],
        rejected_morphs={"PSAD"},
    )
    repository = FakeRepository(
        evidence_by_word={"NAZPSAD": evidence},
        support_clusters={"NAZ": supported_piece},
        rejected_morphs={"PSAD"},
    )
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=False,
    )
    service._decomposition_engine = FakeDecompositionEngine(
        [
            Decomposition(
                morphs=["NAZ", "PSAD"],
                canonicals=["NAZ", "PSAD"],
                beam_score=5.0,
                breakdown={
                    "segments": [
                        {"start": 0, "end": 3, "ngram": "NAZ", "canonical": "NAZ"},
                        {"start": 3, "end": 7, "ngram": "PSAD", "canonical": "PSAD"},
                    ],
                    "uncovered": [],
                    "coverage_ratio": 1.0,
                    "residual_ratio": 0.0,
                },
                morph_support={"NAZ": "cluster", "PSAD": "unknown"},
            )
        ]
    )

    result = service.translate_word("NAZPSAD", llm=False, use_beam_search=True)

    assert result["candidates"][0]["analysis_type"] == "whole_word_anchor"
    assert all(
        candidate["analysis_type"] != "compositional"
        for candidate in result["candidates"]
    )
    assert result["evidence"]["rejected_morphs"] == ["PSAD"]


def test_translate_word_returns_provisional_fallback_when_support_is_missing() -> None:
    """Return an explicit provisional reading instead of failing silently."""
    evidence = WordEvidence(
        word="GAMFABURO",
        variants_queried=["solo"],
        attested_definitions=[
            AttestedDefinition(
                variant="solo",
                source_word="GAMFABURO",
                definition="banner of arising",
                cluster_id=5,
                root_ngram="GAM",
            )
        ],
    )
    repository = FakeRepository(evidence_by_word={"GAMFABURO": evidence})
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=False,
    )
    service._decomposition_engine = FakeDecompositionEngine([])

    result = service.translate_word("GAMFABURO", llm=False, use_beam_search=True)

    assert result["candidates"]
    lead = result["candidates"][0]
    assert lead["analysis_type"] == "provisional"
    assert lead["meanings"][0]["definition"] == "banner of arising"
    assert any(
        "Provisional whole-word reading" in warning
        for warning in lead.get("warnings", [])
    )
    assert float(lead["confidence"]) <= 0.55


def test_translate_word_no_dictionary_suppresses_raw_attested_whole_word_fallback() -> None:
    """Keep blind dictionary-off runs from using dictionary-like raw attestations.

    Raw attested whole-token glosses are useful diagnostics, but in
    `--no-dictionary` mode they leak the same kind of pre-solved answer as an
    exact dictionary entry. This preserves the middle ground: accepted DB
    anchors may still win, but provisional raw-attestation whole-word anchors
    must not be translated as if they were decompositions.
    """

    evidence = WordEvidence(
        word="DSBRIN",
        variants_queried=["debate"],
        attested_definitions=[
            AttestedDefinition(
                variant="debate",
                source_word="DSBRIN",
                definition="which have",
                cluster_id=44,
                root_ngram="DS",
            )
        ],
    )
    repository = FakeRepository(evidence_by_word={"DSBRIN": evidence})
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=False,
    )
    service._decomposition_engine = FakeDecompositionEngine([])

    result = service.translate_word(
        "dsbrin",
        llm=False,
        allow_dictionary=False,
        use_beam_search=True,
    )

    assert result["dictionary_enabled"] is False
    assert result["candidates"] == []
    assert any(
        "suppressed provisional raw-attestation whole-word fallback for DSBRIN"
        in note
        for note in result["diagnostics"]["dictionary"]["suppressed"]
    )
    assert result["diagnostics"]["blind_retranslation"]["suppressed"] == []


def test_translate_word_no_whole_word_allows_provisional_without_dictionary_collision() -> None:
    """Blind retranslation may still surface provisional exact reads for unknown words.

    `ELO`-style cases should stay available when the system has raw attestation
    but no exact dictionary entry. This keeps blind mode from becoming an
    artificial decomposition-only failure mode for genuinely unknown forms.
    """

    evidence = WordEvidence(
        word="ELO",
        variants_queried=["solo"],
        attested_definitions=[
            AttestedDefinition(
                variant="solo",
                source_word="ELO",
                definition="shining being",
                cluster_id=6,
                root_ngram="EL",
            )
        ],
    )
    repository = FakeRepository(evidence_by_word={"ELO": evidence})
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=False,
    )
    service._decomposition_engine = FakeDecompositionEngine([])

    result = service.translate_word(
        "elo",
        llm=False,
        allow_whole_word=False,
        use_beam_search=True,
    )

    assert result["candidates"]
    assert result["candidates"][0]["analysis_type"] == "provisional"
    assert result["candidates"][0]["meanings"][0]["definition"] == "shining being"
    assert result["diagnostics"]["blind_retranslation"]["suppressed"] == []


def test_translate_word_no_whole_word_blocks_provisional_when_dictionary_entry_exists() -> None:
    """Blind retranslation should not smuggle back a blocked exact read via provisional fallback.

    If an exact dictionary entry exists for the token, blind mode must suppress
    both the exact dictionary candidate and any provisional whole-word fallback
    that would effectively restore the same shortcut.
    """

    evidence = WordEvidence(
        word="MICAOLZ",
        variants_queried=["solo"],
        dictionary_morphs={
            "MICAOLZ": DictionaryMorph(
                morph="MICAOLZ",
                definition="mighty",
                senses=["mighty"],
                part_of_speech="adjective",
            )
        },
        attested_definitions=[
            AttestedDefinition(
                variant="solo",
                source_word="MICAOLZ",
                definition="strong one",
                cluster_id=7,
                root_ngram="MI",
            )
        ],
    )
    repository = FakeRepository(evidence_by_word={"MICAOLZ": evidence})
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=False,
    )
    service._decomposition_engine = FakeDecompositionEngine([])

    result = service.translate_word(
        "micaolz",
        llm=False,
        allow_whole_word=False,
        use_beam_search=True,
    )

    assert result["candidates"] == []
    blind = result["diagnostics"]["blind_retranslation"]["suppressed"]
    assert any(
        "suppressed exact dictionary match for MICAOLZ" in note
        for note in blind
    )
    assert any(
        "suppressed provisional full-word fallback for MICAOLZ" in note
        for note in blind
    )


def test_extract_definition_candidates_blind_mode_excludes_dictionary_provenance() -> None:
    """Blind mode should keep compositional definition pools dictionary-blind.

    Exact whole-word suppression is not enough for retranslations if the
    decomposition selector can still quietly pull dictionary definitions back
    in at the morph level. This regression keeps richer non-dictionary evidence
    in play while dropping dictionary provenance from the candidate pool.
    """

    evidence = WordEvidence(
        word="BLIORS",
        variants_queried=["solo"],
        direct_clusters=[_cluster_record("BLIORS", "comfort", cluster_id=80)],
        dictionary_morphs={
            "BLIORS": DictionaryMorph(
                morph="BLIORS",
                definition="state",
                senses=["state"],
                part_of_speech="noun",
            )
        },
    )

    candidates = extract_definition_candidates(
        ["BLIORS"],
        evidence,
        max_per_morph=5,
        allow_dictionary=False,
    )

    assert candidates["BLIORS"]
    assert all(
        candidate["source"] != "dictionary"
        for candidate in candidates["BLIORS"]
    )
    assert candidates["BLIORS"][0]["definition"] == "comfort"


def test_extract_definition_candidates_blind_mode_reintroduces_dictionary_as_last_resort() -> None:
    """Blind mode may reintroduce dictionary evidence only when nothing else survives."""

    evidence = WordEvidence(
        word="CAOSGO",
        variants_queried=["solo"],
        dictionary_morphs={
            "CAOSGO": DictionaryMorph(
                morph="CAOSGO",
                definition="earth",
                senses=["earth"],
                part_of_speech="noun",
            )
        },
    )

    candidates = extract_definition_candidates(
        ["CAOSGO"],
        evidence,
        max_per_morph=5,
        allow_dictionary=False,
    )

    assert candidates["CAOSGO"]
    assert candidates["CAOSGO"][0]["source"] == "dictionary"
    assert candidates["CAOSGO"][0]["blind_dictionary_fallback"] is True


def test_extract_definition_candidates_returns_all_senses_by_default() -> None:
    """Definition extraction should not truncate root senses unless asked."""

    evidence = WordEvidence(
        word="SA",
        variants_queried=["debate"],
        direct_clusters=[
            _cluster_record("SA", f"sense {idx}", cluster_id=200 + idx)
            for idx in range(6)
        ],
    )

    candidates = extract_definition_candidates(["SA"], evidence)
    capped = extract_definition_candidates(["SA"], evidence, max_per_morph=3)

    assert len(candidates["SA"]) == 6
    assert len(capped["SA"]) == 3


def test_head_modifier_profile_rewards_distributed_separation_motif() -> None:
    """Repeated modifier agreement should be visible as a profile signal."""

    profile = load_translation_profile("separation_artifact")
    definition_candidates = {
        "NAZ": [
            {"definition": "linear geometric pillar form", "source": "cluster"}
        ],
        "P": [
            {"definition": "separation and division", "source": "cluster"}
        ],
        "SA": [
            {"definition": "to mark as distinct or set apart", "source": "cluster"}
        ],
        "D": [
            {"definition": "disturbance and force", "source": "cluster"}
        ],
        "AD": [
            {"definition": "divine justice", "source": "cluster"}
        ],
    }

    distributed = score_decomposition_profile(
        ["NAZ", "P", "SA", "D"],
        definition_candidates,
        profile=profile,
    )
    single = score_decomposition_profile(
        ["NAZ", "P", "SA", "AD"],
        definition_candidates,
        profile=profile,
    )

    assert distributed["head_roots"] == ["NAZ"]
    assert distributed["modifier_roots"] == ["P", "SA", "D"]
    assert distributed["distributed_motif_count"] == 3
    assert distributed["score"] > single["score"]
    assert "sword-like artifact" in str(distributed["transformational_gloss"])


def test_head_modifier_analysis_marks_leading_long_root_as_head() -> None:
    """A leading three-letter root should act as the semantic head."""

    profile = load_translation_profile("separation_artifact")
    analysis = analyze_head_modifier(
        ["NAZ", "P", "SA", "D"],
        [
            {"morph": "NAZ", "definition": "linear geometric pillar form"},
            {"morph": "P", "definition": "separation"},
            {"morph": "SA", "definition": "distinct separation"},
            {"morph": "D", "definition": "force"},
        ],
        profile=profile,
    )

    assert analysis["head_roots"] == ["NAZ"]
    assert analysis["modifier_roots"] == ["P", "SA", "D"]
    assert analysis["distributed_motif_roots"] == ["P", "SA", "D"]


def test_extract_definition_candidates_prefers_semantic_core_over_verbose_definition() -> None:
    """Human-facing morph glosses should prefer semantic_core over prose scaffolding.

    The selected candidate may carry a rich explanatory definition, but the
    translation surface should use the lexical `semantic_core` when it is
    available. This keeps CAOS/BLI-family outputs aligned to meaning in speech
    instead of meta-linguistic commentary.
    """

    evidence = WordEvidence(
        word="CAOSGO",
        variants_queried=["solo"],
        direct_clusters=[
            _cluster_record(
                "CAOSGO",
                "CAOS signifies the physical earth as a governable entity walked upon, watered, visited, and possessing moss, creatures, and a center.",
                cluster_id=91,
                semantic_core=["earth", "ground"],
                negative_contrast=["govern", "making"],
            )
        ],
    )

    candidates = extract_definition_candidates(
        ["CAOSGO"],
        evidence,
        max_per_morph=5,
        allow_dictionary=False,
    )

    assert candidates["CAOSGO"]
    assert candidates["CAOSGO"][0]["definition"] == "earth"
    assert candidates["CAOSGO"][0]["surface_gloss_strategy"] == "semantic_core"
    assert candidates["CAOSGO"][0]["semantic_core_terms"] == ["earth", "ground"]
    assert candidates["CAOSGO"][0]["negative_contrast"] == ["govern", "making"]
    assert candidates["CAOSGO"][0]["negative_contrast_penalties"] == []


def test_extract_definition_candidates_fall_back_when_semantic_core_is_meta_linguistic() -> None:
    """Meta-linguistic semantic cores should not block lexical fallback glosses.

    Cluster payloads can carry useful lexical quotes in the definition text
    even when `semantic_core` itself is analysis language like `relativizer`.
    This regression keeps those lexical quotes reachable for user-facing glosses.
    """

    evidence = WordEvidence(
        word="DS",
        variants_queried=["solo"],
        direct_clusters=[
            _cluster_record(
                "DS",
                (
                    "DS is a derivational morpheme that functions as a relativizer. "
                    "As an independent word, it means 'which' or 'that' in relative clauses."
                ),
                cluster_id=94,
                semantic_core=["relativizer"],
            )
        ],
    )

    candidates = extract_definition_candidates(
        ["DS"],
        evidence,
        max_per_morph=5,
        allow_dictionary=False,
    )

    assert candidates["DS"]
    assert candidates["DS"][0]["definition"] == "which"
    assert candidates["DS"][0]["surface_gloss_strategy"] == "cleaned_definition"


def test_definition_span_candidates_prioritize_first_sentence_fragment() -> None:
    """Definition span extraction should place sentence one ahead of later commentary."""

    candidates = _definition_span_candidates(
        "I am. Forms denote being in temporal relation and grammatical context.",
        token="ZIRDO",
    )

    assert candidates
    assert candidates[0] == "I am"


def test_extract_definition_candidates_can_promote_specific_definition_span() -> None:
    """A semantically aligned definition span may outrank the bare semantic core.

    `semantic_core` should stay authoritative, but when the full definition
    contains a short, more specific lexical phrase that clearly tracks that
    core, the surface gloss may use the richer phrase instead.
    """

    evidence = WordEvidence(
        word="NACRO",
        variants_queried=["solo"],
        direct_clusters=[
            _cluster_record(
                "NACRO",
                "The divine source or godly essence underlying lordship and spirit.",
                cluster_id=95,
                semantic_core=["source"],
            )
        ],
    )

    candidates = extract_definition_candidates(
        ["NACRO"],
        evidence,
        max_per_morph=5,
        allow_dictionary=False,
    )

    assert candidates["NACRO"]
    assert candidates["NACRO"][0]["definition"] == "divine source"
    assert candidates["NACRO"][0]["surface_gloss_strategy"] == "semantic_core_guided_definition"


def test_extract_definition_candidates_keeps_semantic_core_when_specific_span_hits_negative_contrast() -> None:
    """Negative contrast should block an over-specific upgrade that conflicts."""

    evidence = WordEvidence(
        word="CAOSGO",
        variants_queried=["solo"],
        direct_clusters=[
            _cluster_record(
                "CAOSGO",
                "Burning earth as a scourged land.",
                cluster_id=96,
                semantic_core=["earth"],
                negative_contrast=["burning"],
            )
        ],
    )

    candidates = extract_definition_candidates(
        ["CAOSGO"],
        evidence,
        max_per_morph=5,
        allow_dictionary=False,
    )

    assert candidates["CAOSGO"]
    assert candidates["CAOSGO"][0]["definition"] == "earth"
    assert candidates["CAOSGO"][0]["surface_gloss_strategy"] == "semantic_core"
    assert candidates["CAOSGO"][0]["negative_contrast_penalties"] == []


def test_extract_definition_candidates_penalizes_negative_contrast_overlap() -> None:
    """Negative contrast should demote candidates that echo their own exclusions."""

    evidence = WordEvidence(
        word="OIAD",
        variants_queried=["solo"],
        direct_clusters=[
            _cluster_record(
                "OIAD",
                "The proximate sacred referent; this.",
                cluster_id=101,
                semantic_core=["this"],
                negative_contrast=["this"],
            ),
            _cluster_record(
                "OIAD",
                "The proximate sacred referent; presence.",
                cluster_id=102,
                semantic_core=["presence"],
                negative_contrast=["eternal god"],
            ),
        ],
    )

    candidates = extract_definition_candidates(
        ["OIAD"],
        evidence,
        max_per_morph=5,
        allow_dictionary=False,
    )

    assert candidates["OIAD"]
    penalties_by_cluster = {
        int(candidate["cluster_id"]): list(candidate["negative_contrast_penalties"])
        for candidate in candidates["OIAD"]
    }
    assert penalties_by_cluster[101] == ["this"]
    assert penalties_by_cluster[102] == []


def test_compute_complementarity_band_similarity_stays_offline_safe(monkeypatch) -> None:
    """Definition scoring should degrade gracefully when embeddings are unavailable.

    Phrase/token trace generation must still work in offline or sandboxed
    environments. If the sentence-transformer loader fails, the selector should
    return a neutral score instead of crashing the translation flow.
    """

    monkeypatch.setattr(
        translation_strategies,
        "get_sentence_transformer_if_available",
        lambda _name, *, local_files_only=False: None,
    )

    assert compute_complementarity_band_similarity(["comfort", "earth"]) == 0.0


def test_compact_lay_gloss_prefers_meaning_over_meta_linguistic_scaffolding() -> None:
    """Gloss compaction should recover meaning, not the analysis label."""

    assert (
        _compact_lay_gloss(
            "A prefixal deictic morpheme meaning 'this', used to specify a particular entity.",
            token="OIAD",
        )
        == "this"
    )
    assert (
        _compact_lay_gloss(
            "CAOS signifies the physical earth as a governable entity walked upon, watered, visited, and possessing moss, creatures, and a center.",
            token="CAOSGO",
        )
        == "earth"
    )
    assert (
        _compact_lay_gloss(
            "BLI encodes the state or provision of comfort as solace, reassurance, or supportive consolation.",
            token="BLIORS",
        )
        == "comfort"
    )
    assert (
        _compact_lay_gloss(
            "DS is a derivational morpheme that functions as a relativizing prefix, combining with verb stems to form compound relative pronouns meaning 'which [verb]'. As an independent word, it means 'which' or 'that' in relative clauses.",
            token="DS",
        )
        == "which"
    )


def test_translation_surface_safety_extracts_root_terms_from_diagnostics() -> None:
    """Diagnostic grammar prose may preserve trace value but not translation text."""

    existential = "Invariant copular base expressing existence"
    deictic = "A deictic/demonstrative marker meaning 'this', used for reference."
    negative = "A negative morpheme expressing negation or prohibition."

    assert is_diagnostic_metalanguage(existential) is True
    assert clean_translation_gloss(existential) == "existence"
    assert clean_translation_gloss(deictic) == "this"
    assert clean_translation_gloss(negative) in {
        "negation",
        "prohibition",
        "negation prohibition",
    }
    assert clean_translation_gloss("Invariant copular base") is None
    assert is_diagnostic_metalanguage("predicate-integrator") is True
    assert is_diagnostic_metalanguage("relational operator") is True
    assert clean_translation_gloss("predicate-integrator") is None
    assert clean_translation_gloss("relational operator") is None
    assert root_term_fallback_gloss(["being", "copular base"]) == "being"


def test_phrase_translation_uses_root_terms_instead_of_diagnostic_metalanguage(
    tmp_path: Path,
) -> None:
    """No-dictionary phrase output should render root signal, not analysis labels."""

    diagnostic_definition = "Invariant copular base expressing existence"
    word_service = FakeWordService(
        results_by_word={
            "IO": _word_result(
                "IO",
                _word_candidate(
                    diagnostic_definition,
                    analysis_type="compositional",
                    score=8.2,
                    confidence=0.51,
                    morphs=["IO"],
                    semantic_core=[],
                    semantic_bundle=[
                        {
                            "morph": "IO",
                            "surface_gloss": diagnostic_definition,
                            "semantic_core_terms": [],
                            "negative_contrast": [],
                            "provenance": "cluster",
                            "kind": "content",
                            "function_profile": None,
                            "head_gloss": diagnostic_definition,
                            "quality": 0.5,
                            "raw_definition": diagnostic_definition,
                        }
                    ],
                    bundle_surface_gloss=diagnostic_definition,
                    bundle_head_gloss=diagnostic_definition,
                    bundle_function_profile="content",
                    bundle_coherence_score=0.3,
                ),
            ),
        },
        dictionary={},
    )
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=TranslationMemoryRepository(tmp_path / "phrase-metalanguage.sqlite3"),
    )

    result = service.translate_phrase("io", top_k=1, llm=False, allow_dictionary=False)

    assert result["rendered_translation"] == "existence"
    assert result["lay_translation"] == "existence"
    assert result["translation_footnotes"][0]["rendered_text"] == "existence"
    assert result["chosen_parse"]["token_choices"][0]["translation_gloss"] == "existence"
    rendered_fields = [
        result["rendered_translation"],
        result["lay_translation"],
        result["footnoted_translation"],
    ]
    assert not any(
        translation_surface_has_diagnostic_metalanguage(field)
        for field in rendered_fields
    )


def test_phrase_render_payload_separates_translation_gloss_from_diagnostics() -> None:
    """LLM surface fields should receive safe glosses, not diagnostic definitions."""

    diagnostic_definition = "Invariant copular base expressing existence"
    candidate = PhraseTokenCandidate(
        token="IO",
        rank=1,
        analysis_type="compositional",
        definition=diagnostic_definition,
        raw_definition=diagnostic_definition,
        alternates=[],
        confidence=0.5,
        score=8.0,
        role_hint="unknown",
        translation_gloss="existence",
        bundle_surface_gloss=diagnostic_definition,
        bundle_head_gloss=diagnostic_definition,
        semantic_bundle=[
            {
                "morph": "IO",
                "surface_gloss": diagnostic_definition,
                "semantic_core_terms": [],
                "negative_contrast": [],
                "head_gloss": diagnostic_definition,
            }
        ],
    )
    parse = PhraseParseCandidate(
        rank=1,
        score=8.0,
        token_choices=[candidate],
        translation_skeleton="existence",
    )

    payload = PhraseTranslationService._phrase_render_payload("io", parse)
    token_choice = payload["token_choices"][0]

    assert token_choice["translation_gloss"] == "existence"
    assert token_choice["definition"] == "existence"
    assert token_choice["surface_gloss"] == "existence"
    assert token_choice["bundle_surface_gloss"] == "existence"
    assert token_choice["bundle_head_gloss"] == "existence"
    assert not translation_surface_has_diagnostic_metalanguage(
        token_choice["definition"]
    )


def test_translation_surface_guard_repairs_contaminated_renderer_output() -> None:
    """Final phrase payload cleanup should catch renderer metalanguage leakage."""

    candidate = PhraseTokenCandidate(
        token="IO",
        rank=1,
        analysis_type="compositional",
        definition="Invariant copular base expressing existence",
        raw_definition="Invariant copular base expressing existence",
        alternates=[],
        confidence=0.5,
        score=8.0,
        role_hint="unknown",
        translation_gloss="existence",
    )
    parse = PhraseParseCandidate(
        rank=1,
        score=8.0,
        token_choices=[candidate],
        translation_skeleton="existence",
    )
    payload: dict[str, object] = {
        "chosen_parse": {
            "translation_skeleton": "existence",
            "token_choices": [{"token": "IO", "translation_gloss": "existence"}],
        },
        "rendered_translation": "Invariant copular base expressing existence",
        "lay_translation": "copular base",
        "poetic_translation": "",
        "contextual_lay_translation": "semantic core of being",
        "contextual_poetic_translation": "",
        "interpretive_translation": "",
        "translation_footnotes": [
            {
                "index": 1,
                "source_token": "IO",
                "rendered_text": "copular base",
                "explanation": "Renderer leaked diagnostic language.",
            }
        ],
        "footnoted_translation": "copular base [^1]",
        "render_warnings": [],
    }

    PhraseTranslationService._apply_translation_surface_guard(
        payload,
        chosen_parse=parse,
    )

    assert payload["rendered_translation"] == "existence"
    assert payload["lay_translation"] == "existence"
    assert payload["contextual_lay_translation"] == "existence"
    assert payload["translation_footnotes"][0]["rendered_text"] == "existence"
    assert payload["footnoted_translation"] == "existence [^1]"
    assert payload["translation_surface_guard_warnings"]


def test_phrase_footnote_fallback_prefers_selected_trace_over_shorter_alternates() -> None:
    """Keep family-consistent token glosses instead of chasing shorter alternates.

    BLIORS/CAOSGO-style failures showed the old fallback happily swapping in
    shorter alternates like `state` or `act` even when the chosen surviving
    definition trace already pointed at `comfort` and `earth`.
    """

    parse_payload = {
        "phrase": "bliors caosgo",
        "translation_skeleton": "comfort earth",
        "token_choices": [
            {
                "token": "BLIORS",
                "definition": "comfort",
                "raw_definition": "comfort",
                "analysis_type": "compositional",
                "role_hint": "noun",
                "selected_source": "cluster",
                "alternates": ["darkness", "state"],
                "definition_trace": {
                    "selected_definition": "comfort",
                    "selected_source": "cluster",
                    "selected_quality": 0.93,
                    "runner_ups": [
                        {"definition": "state", "source": "attested", "quality": 0.20},
                        {"definition": "darkness", "source": "hypothesis", "quality": 0.10},
                    ],
                    "suppressed": [
                        "Blind mode suppressed dictionary-backed definition candidates for BLIORS."
                    ],
                    "blind_dictionary_fallback": False,
                    "relation_context": {
                        "right": {
                            "neighbor_token": "CAOSGO",
                            "relation": "coordination/apposition",
                            "direction": "left_to_right",
                            "score": 0.4,
                        }
                    },
                    "selection_reason": "Selected cluster-backed evidence survived for this token.",
                },
            },
            {
                "token": "CAOSGO",
                "definition": "earth",
                "raw_definition": "earth",
                "analysis_type": "compositional",
                "role_hint": "noun",
                "selected_source": "cluster",
                "alternates": ["act", "govern"],
                "definition_trace": {
                    "selected_definition": "earth",
                    "selected_source": "cluster",
                    "selected_quality": 0.89,
                    "runner_ups": [
                        {"definition": "govern", "source": "attested", "quality": 0.18},
                        {"definition": "act", "source": "hypothesis", "quality": 0.11},
                    ],
                    "suppressed": [
                        "Blind mode suppressed dictionary-backed definition candidates for CAOSGO."
                    ],
                    "blind_dictionary_fallback": False,
                },
            },
        ],
        "relations": [],
        "score": 1.0,
    }

    translation, notes = _build_phrase_footnote_fallback(parse_payload)

    assert translation == "comfort [^1] earth [^2]"
    assert notes[0]["rendered_text"] == "comfort"
    assert notes[1]["rendered_text"] == "earth"
    assert "cluster-backed" in notes[0]["explanation"]
    assert "dictionary-backed definition candidates for BLIORS" in notes[0]["explanation"]
    assert 'alternative "state"' in notes[0]["explanation"]


def test_phrase_translation_surfaces_definition_trace_in_json_payload(tmp_path: Path) -> None:
    """Phrase JSON should expose the token-level evidence trace for inspection."""

    word_service = FakeWordService(
        results_by_word={
            "BLIORS": _word_result(
                "BLIORS",
                _word_candidate(
                    "comfort",
                    analysis_type="compositional",
                    score=12.0,
                    confidence=0.86,
                    morphs=["BLIORS"],
                    definitions=["comfort", "state", "darkness"],
                    provenance="cluster",
                    definition_trace={
                        "selected_definition": "comfort",
                        "selected_source": "cluster",
                        "selected_quality": 0.86,
                        "runner_ups": [
                            {"definition": "state", "source": "attested", "quality": 0.20},
                        ],
                        "suppressed": [
                            "Blind mode suppressed dictionary-backed definition candidates for BLIORS."
                        ],
                        "blind_dictionary_fallback": False,
                    },
                ),
            ),
        },
        dictionary={"bliors": {"canonical": "BLIORS", "pos": "noun"}},
    )
    memory = TranslationMemoryRepository(tmp_path / "phrase-trace.sqlite3")
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
    )

    result = service.translate_phrase("bliors", top_k=1, llm=False)

    candidate = result["token_analyses"][0]["candidates"][0]
    assert candidate["chosen_in_parse"] is True
    assert candidate["definition_trace"]["selected_source"] == "cluster"
    assert candidate["definition_trace"]["runner_ups"][0]["definition"] == "state"
    assert "Blind mode suppressed dictionary-backed definition candidates for BLIORS." in (
        candidate["definition_trace"]["suppressed"][0]
    )
    assert "selection_reason" in candidate["definition_trace"]


def test_phrase_translation_surfaces_all_morph_source_clusters(tmp_path: Path) -> None:
    """Phrase token analyses should keep every morph's selected source cluster.

    A phrase candidate may render one compact token gloss even when the token
    decomposes into several roots. This regression keeps L + AN + SH-style
    diagnostics from showing only the token-level source and losing the AN/SH
    cluster IDs needed for audit.
    """

    meanings = [
        {
            "morph": "L",
            "canonical": "L",
            "definition": "primacy, origin",
            "raw_definition": "Denoting primacy, origin, or initial state.",
            "provenance": "cluster",
            "semantic_core_terms": ["first", "origin"],
            "negative_contrast": [],
            "surface_gloss_strategy": "semantic_core_guided_definition",
            "source_cluster_id": 4447,
            "source_variant": "debate",
            "source_run_id": "run-lansh",
            "source_cluster_index": 0,
            "definition_trace": {
                "selected_source": "cluster",
                "selected_source_detail": {
                    "source_cluster_id": 4447,
                    "source_variant": "debate",
                    "source_run_id": "run-lansh",
                    "source_cluster_index": 0,
                },
                "selected_quality": 0.91,
            },
        },
        {
            "morph": "AN",
            "canonical": "AN",
            "definition": "interior relation",
            "raw_definition": "A relational root marking withinness.",
            "provenance": "cluster",
            "semantic_core_terms": ["within"],
            "negative_contrast": [],
            "surface_gloss_strategy": "semantic_core",
            "source_cluster_id": 4452,
            "source_variant": "debate",
            "source_run_id": "run-lansh",
            "source_cluster_index": 0,
            "definition_trace": {
                "selected_source": "cluster",
                "selected_source_detail": {
                    "source_cluster_id": 4452,
                    "source_variant": "debate",
                    "source_run_id": "run-lansh",
                    "source_cluster_index": 0,
                },
                "selected_quality": 0.73,
            },
        },
        {
            "morph": "SH",
            "canonical": "SH",
            "definition": "completion",
            "raw_definition": "A root marking completion or terminal force.",
            "provenance": "cluster",
            "semantic_core_terms": ["completion"],
            "negative_contrast": [],
            "surface_gloss_strategy": "semantic_core",
            "source_cluster_id": 4460,
            "source_variant": "debate",
            "source_run_id": "run-lansh",
            "source_cluster_index": 0,
            "definition_trace": {
                "selected_source": "cluster",
                "selected_source_detail": {
                    "source_cluster_id": 4460,
                    "source_variant": "debate",
                    "source_run_id": "run-lansh",
                    "source_cluster_index": 0,
                },
                "selected_quality": 0.69,
            },
        },
    ]
    word_service = FakeWordService(
        results_by_word={
            "LANSH": _word_result(
                "LANSH",
                _word_candidate(
                    "primacy, origin",
                    analysis_type="compositional",
                    score=8.0,
                    confidence=0.74,
                    morphs=["L", "AN", "SH"],
                    meanings=meanings,
                    bundle_surface_gloss="primacy, origin",
                    bundle_head_gloss="primacy, origin",
                    bundle_function_profile="content",
                ),
            ),
        }
    )
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=TranslationMemoryRepository(tmp_path / "phrase-morph-sources.sqlite3"),
    )

    result = service.translate_phrase("lansh", top_k=1, llm=False)

    candidate = result["token_analyses"][0]["candidates"][0]
    assert [source["morph"] for source in candidate["morph_sources"]] == ["L", "AN", "SH"]
    assert [source["source_cluster_id"] for source in candidate["morph_sources"]] == [
        4447,
        4452,
        4460,
    ]
    assert candidate["morph_sources"][1]["definition"] == "interior relation"
    assert candidate["chosen_in_parse"] is True


def test_compose_semantic_bundle_keeps_ordered_morph_cores_in_one_word_reading() -> None:
    """Preserve ordered morph semantics instead of collapsing to one flat core.

    The decomposition-first phrase work needs the word layer to remember that a
    token can carry several morph meanings at once. This regression proves the
    bundle model preserves order while still choosing one usable lexical head
    for downstream phrase assembly.
    """

    meanings = [
        {
            "morph": "CAOS",
            "definition": "earth",
            "raw_definition": "The terrestrial ground or planet; earth.",
            "surface_gloss": "earth",
            "semantic_core_terms": ["earth", "ground"],
            "negative_contrast": ["celestial"],
            "provenance": "cluster",
            "anchor_strength": 1.0,
            "definition_trace": {"selected_quality": 0.92},
        },
        {
            "morph": "GA",
            "definition": "relation",
            "raw_definition": (
                "Bound morpheme marking relational reference in subordinate clauses."
            ),
            "surface_gloss": "relation",
            "semantic_core_terms": ["relation", "subordination"],
            "negative_contrast": ["concrete-noun"],
            "provenance": "cluster",
            "anchor_strength": 1.0,
            "definition_trace": {"selected_quality": 0.61},
        },
    ]

    bundle = compose_semantic_bundle(meanings)

    assert [entry["morph"] for entry in bundle["semantic_bundle"]] == ["CAOS", "GA"]
    assert bundle["bundle_head_gloss"] == "earth"
    assert bundle["bundle_surface_candidates"][0] == "earth"
    assert bundle["bundle_function_profile"] == "content"
    assert bundle["bundle_coherence_score"] > 0.3


def test_compose_semantic_bundle_avoids_function_false_positive_from_substring_hints() -> None:
    """Do not classify lexical glosses as function words via substring collisions.

    Raw-definition matching should use token boundaries so `her` inside
    `inherent` does not incorrectly collapse a content gloss to the feminine
    possessive function profile.
    """

    meanings = [
        {
            "morph": "ZOR",
            "definition": "inherent radiance",
            "raw_definition": "The inherent radiance and force of presence.",
            "surface_gloss": "inherent radiance",
            "semantic_core_terms": ["radiance", "presence"],
            "negative_contrast": [],
            "provenance": "cluster",
            "anchor_strength": 1.0,
            "definition_trace": {"selected_quality": 0.82},
        }
    ]

    bundle = compose_semantic_bundle(meanings)

    assert bundle["bundle_function_profile"] == "content"
    assert bundle["bundle_head_gloss"] == "inherent radiance"


def test_bundle_head_gloss_deprioritizes_stopword_class_candidates() -> None:
    """Prefer lexical content heads even when stopword glosses have higher quality."""

    head = translation_strategies._bundle_head_gloss(
        content_entries=[
            {"head_gloss": "in", "quality": 0.95},
            {"head_gloss": "existence", "quality": 0.40},
        ],
        function_entries=[],
    )

    assert head == "existence"


def test_translate_word_blind_mode_reserves_whole_word_reads_when_bundle_is_usable() -> None:
    """Keep blind mode decomposition-first when a lexical bundle already works.

    `--no-whole-word(s)` is meant to stress-test decomposition quality. This
    regression proves that even when an attested whole-word gloss exists, the
    word result stays compositional-first as long as the decomposition yields a
    usable lexical bundle.
    """

    evidence = WordEvidence(
        word="CAFOD",
        variants_queried=["solo"],
        direct_clusters=[
            _cluster_record(
                "CAFOD",
                "Shortcut governing phrase.",
                cluster_id=200,
                semantic_core=["shortcut"],
            )
        ],
        attested_definitions=[
            AttestedDefinition(
                variant="solo",
                source_word="CAFOD",
                definition="shortcut whole-word reading",
                cluster_id=200,
                root_ngram="CAFOD",
            )
        ],
    )
    repository = FakeRepository(
        evidence_by_word={"CAFOD": evidence},
        support_clusters={
            "CAF": _cluster_record(
                "CAF",
                "To govern or rule a domain.",
                cluster_id=201,
                semantic_core=["govern", "rule"],
            ),
            "OD": _cluster_record(
                "OD",
                "A conjunction meaning and.",
                cluster_id=202,
                semantic_core=["and", "conjunction"],
            ),
        },
    )
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=False,
    )
    service._decomposition_engine = FakeDecompositionEngine(
        [
            Decomposition(
                morphs=["CAF", "OD"],
                canonicals=["CAF", "OD"],
                beam_score=0.9,
                breakdown={
                    "coverage_ratio": 1.0,
                    "residual_ratio": 0.0,
                    "segments": [],
                    "uncovered": [],
                },
                morph_support={"CAF": "cluster", "OD": "cluster"},
            )
        ]
    )

    result = service.translate_word(
        "cafod",
        llm=False,
        allow_whole_word=False,
        use_beam_search=True,
    )

    assert result["candidates"]
    assert all(
        candidate["analysis_type"] == "compositional"
        for candidate in result["candidates"]
    )
    assert any(
        "reserved whole-word readings for CAFOD" in note
        for note in result["diagnostics"]["blind_retranslation"]["suppressed"]
    )


def test_translate_word_blind_mode_keeps_whole_word_rescue_suppressed_when_bundle_fails() -> None:
    """Keep blind mode decomposition-only even when the first bundle is weak.

    The updated blind-mode contract no longer reintroduces whole-word rescue
    once decomposition has been attempted. If the surviving compositional read
    is still weak, the word result should report that bug diagnostically rather
    than sneaking an exact whole-word reading back into the user-facing pool.
    """

    placeholder_cluster = ClusterRecord(
        variant="solo",
        cluster_id=300,
        run_id="run-1",
        ngram="ZI",
        cluster_index=0,
        glossator_def=None,
        residual_explained=None,
        residual_ratio=None,
        residual_headline="Top residuals: zi:1.00",
        residual_focus_prompt=None,
        semantic_coverage=None,
        cohesion=None,
        semantic_cohesion=None,
        best_config=None,
        residual_details=[],
        raw_definitions=[],
    )
    placeholder_cluster_lna = ClusterRecord(
        variant="solo",
        cluster_id=301,
        run_id="run-1",
        ngram="LNA",
        cluster_index=0,
        glossator_def=None,
        residual_explained=None,
        residual_ratio=None,
        residual_headline="Top residuals: lna:1.00",
        residual_focus_prompt=None,
        semantic_coverage=None,
        cohesion=None,
        semantic_cohesion=None,
        best_config=None,
        residual_details=[],
        raw_definitions=[],
    )
    evidence = WordEvidence(
        word="ZILNA",
        variants_queried=["solo"],
        attested_definitions=[
            AttestedDefinition(
                variant="solo",
                source_word="ZILNA",
                definition="within itself",
                cluster_id=302,
                root_ngram="ZILNA",
            )
        ],
    )
    repository = FakeRepository(
        evidence_by_word={"ZILNA": evidence},
        support_clusters={
            "ZI": placeholder_cluster,
            "LNA": placeholder_cluster_lna,
        },
    )
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=False,
    )
    service._decomposition_engine = FakeDecompositionEngine(
        [
            Decomposition(
                morphs=["ZI", "LNA"],
                canonicals=["ZI", "LNA"],
                beam_score=0.8,
                breakdown={
                    "coverage_ratio": 1.0,
                    "residual_ratio": 0.0,
                    "segments": [],
                    "uncovered": [],
                },
                morph_support={"ZI": "cluster", "LNA": "cluster"},
            )
        ]
    )

    result = service.translate_word(
        "zilna",
        llm=False,
        allow_whole_word=False,
        use_beam_search=True,
    )

    assert not any(
        candidate.get("blind_mode_whole_word_rescue")
        for candidate in result["candidates"]
    )
    assert any(
        "kept whole-word readings suppressed for ZILNA" in note
        for note in result["diagnostics"]["blind_retranslation"]["suppressed"]
    )


def test_translate_word_whole_word_enabled_still_allows_whole_word_candidates() -> None:
    """Keep default translation mode whole-word friendly outside blind mode.

    The new decomposition-first behavior is only for `--no-whole-word(s)`. This
    regression proves the default mode still lets exact whole-word evidence
    compete when the user is translating novel material.
    """

    evidence = WordEvidence(
        word="CAFOD",
        variants_queried=["solo"],
        direct_clusters=[
            _cluster_record(
                "CAFOD",
                "Whole-word governing phrase.",
                cluster_id=400,
                semantic_core=["governance"],
            )
        ],
        attested_definitions=[
            AttestedDefinition(
                variant="solo",
                source_word="CAFOD",
                definition="whole-word shortcut",
                cluster_id=400,
                root_ngram="CAFOD",
            )
        ],
    )
    repository = FakeRepository(
        evidence_by_word={"CAFOD": evidence},
        support_clusters={
            "CAF": _cluster_record(
                "CAF",
                "To govern or rule a domain.",
                cluster_id=401,
                semantic_core=["govern", "rule"],
            ),
            "OD": _cluster_record(
                "OD",
                "A conjunction meaning and.",
                cluster_id=402,
                semantic_core=["and", "conjunction"],
            ),
        },
    )
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=False,
    )
    service._decomposition_engine = FakeDecompositionEngine(
        [
            Decomposition(
                morphs=["CAF", "OD"],
                canonicals=["CAF", "OD"],
                beam_score=0.9,
                breakdown={
                    "coverage_ratio": 1.0,
                    "residual_ratio": 0.0,
                    "segments": [],
                    "uncovered": [],
                },
                morph_support={"CAF": "cluster", "OD": "cluster"},
            )
        ]
    )

    result = service.translate_word(
        "cafod",
        llm=False,
        allow_whole_word=True,
        use_beam_search=True,
    )

    assert any(
        candidate["analysis_type"] == "whole_word_anchor"
        for candidate in result["candidates"]
    )


def test_decision_tie_break_prefers_fewer_morphs_without_clear_singleton_margin() -> None:
    """Prefer chunkier decompositions when singleton-heavy candidates are near ties.

    The context-weighted decision function allows singletons, but near-tied
    rankings should still default to fewer morphs to avoid confetti-like parses
    unless the singleton-heavy path wins by a clear margin.
    """

    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=FakeRepository(evidence_by_word={}),
        llm_enabled=False,
    )
    singleton_heavy = Decomposition(
        morphs=["A", "B", "C", "DEFG"],
        canonicals=["A", "B", "C", "DEFG"],
        beam_score=0.0,
        breakdown={"coverage_ratio": 1.0, "residual_ratio": 0.0, "segments": [], "uncovered": []},
    )
    compact = Decomposition(
        morphs=["AB", "CDEFG"],
        canonicals=["AB", "CDEFG"],
        beam_score=0.0,
        breakdown={"coverage_ratio": 1.0, "residual_ratio": 0.0, "segments": [], "uncovered": []},
    )

    reordered = service._apply_fewer_morph_tie_breaks(
        [
            {
                "decomposition": singleton_heavy,
                "morphs": list(singleton_heavy.morphs),
                "decision_score": 2.00,
                "morph_count": 4,
                "singleton_count": 3,
                "tie_break_applied": False,
                "tie_break_reason": None,
            },
            {
                "decomposition": compact,
                "morphs": list(compact.morphs),
                "decision_score": 1.95,
                "morph_count": 2,
                "singleton_count": 0,
                "tie_break_applied": False,
                "tie_break_reason": None,
            },
        ]
    )

    assert reordered[0]["morphs"] == ["AB", "CDEFG"]
    assert reordered[0]["tie_break_applied"] is True
    assert "fewer morphs" in str(reordered[0]["tie_break_reason"]).lower()


def test_decision_tie_break_preserves_singleton_winner_with_clear_margin() -> None:
    """Keep singleton-heavy winners when they beat alternatives by a clear margin."""

    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=FakeRepository(evidence_by_word={}),
        llm_enabled=False,
    )
    singleton_heavy = Decomposition(
        morphs=["A", "B", "C", "DEFG"],
        canonicals=["A", "B", "C", "DEFG"],
        beam_score=0.0,
        breakdown={"coverage_ratio": 1.0, "residual_ratio": 0.0, "segments": [], "uncovered": []},
    )
    compact = Decomposition(
        morphs=["AB", "CDEFG"],
        canonicals=["AB", "CDEFG"],
        beam_score=0.0,
        breakdown={"coverage_ratio": 1.0, "residual_ratio": 0.0, "segments": [], "uncovered": []},
    )

    reordered = service._apply_fewer_morph_tie_breaks(
        [
            {
                "decomposition": singleton_heavy,
                "morphs": list(singleton_heavy.morphs),
                "decision_score": 2.30,
                "morph_count": 4,
                "singleton_count": 3,
                "tie_break_applied": False,
                "tie_break_reason": None,
            },
            {
                "decomposition": compact,
                "morphs": list(compact.morphs),
                "decision_score": 2.05,
                "morph_count": 2,
                "singleton_count": 0,
                "tie_break_applied": False,
                "tie_break_reason": None,
            },
        ]
    )

    assert reordered[0]["morphs"] == ["A", "B", "C", "DEFG"]
    assert reordered[0]["tie_break_applied"] is False


def test_phrase_translation_context_can_flip_same_token_candidate(tmp_path: Path) -> None:
    """Allow neighboring tokens to flip which decomposition wins for one token.

    Phrase ranking should remain context-sensitive. The same token decomposition
    can legitimately win in noun-heavy context and lose in verb-heavy context.
    """

    middle_verb = _word_candidate(
        "to bind",
        analysis_type="compositional",
        score=10.0,
        confidence=0.72,
        morphs=["MI", "RX"],
    )
    middle_noun = _word_candidate(
        "light",
        analysis_type="compositional",
        score=10.0,
        confidence=0.72,
        morphs=["MIR", "X"],
    )
    middle_verb["decision_trace"] = {
        "decision_score": 2.11,
        "runner_up_score_delta": 0.12,
        "selection_reason": "Verb decomposition won in noun-heavy relation context.",
    }
    middle_noun["decision_trace"] = {
        "decision_score": 1.99,
        "rejection_reason": "Lost in noun-heavy context.",
    }

    word_service = FakeWordService(
        results_by_word={
            "NODA": _word_result(
                "NODA",
                _word_candidate(
                    "stone",
                    analysis_type="dictionary_exact",
                    score=9.0,
                    confidence=0.9,
                    morphs=["NODA"],
                ),
            ),
            "NODB": _word_result(
                "NODB",
                _word_candidate(
                    "earth",
                    analysis_type="dictionary_exact",
                    score=9.0,
                    confidence=0.9,
                    morphs=["NODB"],
                ),
            ),
            "VERA": _word_result(
                "VERA",
                _word_candidate(
                    "to call",
                    analysis_type="dictionary_exact",
                    score=9.0,
                    confidence=0.9,
                    morphs=["VERA"],
                ),
            ),
            "VERB": _word_result(
                "VERB",
                _word_candidate(
                    "to bind",
                    analysis_type="dictionary_exact",
                    score=9.0,
                    confidence=0.9,
                    morphs=["VERB"],
                ),
            ),
            "MIRX": _word_result("MIRX", middle_verb, middle_noun),
        },
        dictionary={
            "noda": {"canonical": "NODA", "pos": "noun"},
            "nodb": {"canonical": "NODB", "pos": "noun"},
            "vera": {"canonical": "VERA", "pos": "verb"},
            "verb": {"canonical": "VERB", "pos": "verb"},
        },
    )
    memory = TranslationMemoryRepository(tmp_path / "phrase-context-flip.sqlite3")
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
    )

    noun_context = service.translate_phrase("noda mirx nodb", top_k=2, llm=False)
    verb_context = service.translate_phrase("vera mirx verb", top_k=2, llm=False)

    noun_middle = noun_context["chosen_parse"]["token_choices"][1]["morphs"]
    verb_middle = verb_context["chosen_parse"]["token_choices"][1]["morphs"]
    assert noun_middle == ["MI", "RX"]
    assert verb_middle == ["MIR", "X"]


def test_phrase_fnp_grammar_prior_prefers_modifier_to_noun_sequence(
    tmp_path: Path,
) -> None:
    """Use FNP sequence plausibility to choose among close phrase parses."""

    modifier_candidate = _word_candidate(
        "holy",
        analysis_type="compositional",
        score=10.0,
        confidence=0.76,
        morphs=["MAD"],
        candidate_fnp_profile={"nounness": 0.18, "modifier": 0.86, "verbness": 0.08},
        candidate_function_hypotheses=[
            {"label": "modifier_operator", "score": 0.82}
        ],
        inferred_word_function="modifier_operator",
        fnp_confidence=0.82,
        head_analysis={"modifier_roots": ["MAD"], "head_roots": []},
    )
    noun_candidate = _word_candidate(
        "sanctuary",
        analysis_type="compositional",
        score=10.0,
        confidence=0.76,
        morphs=["MAD"],
        candidate_fnp_profile={"nounness": 0.82, "modifier": 0.20, "verbness": 0.06},
        candidate_function_hypotheses=[
            {"label": "nominal_head_with_modification", "score": 0.78}
        ],
        inferred_word_function="nominal_head_with_modification",
        fnp_confidence=0.78,
        head_analysis={"head_roots": ["MAD"]},
    )
    word_service = FakeWordService(
        results_by_word={
            "MAD": _word_result("MAD", modifier_candidate, noun_candidate),
            "CAF": _word_result(
                "CAF",
                _word_candidate(
                    "law",
                    analysis_type="dictionary_exact",
                    score=10.0,
                    confidence=0.82,
                    morphs=["CAF"],
                    candidate_fnp_profile={
                        "nounness": 0.88,
                        "modifier": 0.12,
                        "verbness": 0.10,
                    },
                    candidate_function_hypotheses=[
                        {"label": "nominal_head_with_modification", "score": 0.84}
                    ],
                    inferred_word_function="nominal_head_with_modification",
                    fnp_confidence=0.84,
                    head_analysis={"head_roots": ["CAF"]},
                ),
            ),
        },
        dictionary={},
    )
    memory = TranslationMemoryRepository(tmp_path / "phrase-fnp-prior.sqlite3")
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
    )

    result = service.translate_phrase("mad caf", top_k=2, llm=False)
    chosen = result["chosen_parse"]
    parses = result["parse_candidates"]

    assert chosen["token_choices"][0]["definition"] == "holy"
    assert chosen["phrase_function_sequence"][0]["label"] == "modifier_like"
    assert chosen["grammar_score"] > 0.7
    assert any("modifier-like -> noun-like" in note for note in chosen["grammar_evidence"])
    assert parses[0]["grammar_score"] > parses[1]["grammar_score"]


def test_translate_word_exposes_decision_rows_and_candidate_traces_in_json() -> None:
    """Expose decision-function artifacts for manual decomposition debugging."""

    evidence = WordEvidence(
        word="CAFOD",
        variants_queried=["solo"],
    )
    repository = FakeRepository(
        evidence_by_word={"CAFOD": evidence},
        support_clusters={
            "CA": _cluster_record("CA", "center", cluster_id=801),
            "FOD": _cluster_record("FOD", "found", cluster_id=802),
            "CAF": _cluster_record("CAF", "to govern", cluster_id=803),
            "OD": _cluster_record("OD", "and", cluster_id=804),
        },
    )
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=False,
    )
    service._decomposition_engine = FakeDecompositionEngine(
        [
            Decomposition(
                morphs=["CA", "FOD"],
                canonicals=["CA", "FOD"],
                beam_score=1.1,
                breakdown={
                    "coverage_ratio": 1.0,
                    "residual_ratio": 0.0,
                    "segments": [],
                    "uncovered": [],
                },
                morph_support={"CA": "cluster", "FOD": "cluster"},
            ),
            Decomposition(
                morphs=["CAF", "OD"],
                canonicals=["CAF", "OD"],
                beam_score=1.0,
                breakdown={
                    "coverage_ratio": 1.0,
                    "residual_ratio": 0.0,
                    "segments": [],
                    "uncovered": [],
                },
                morph_support={"CAF": "cluster", "OD": "cluster"},
            ),
        ]
    )

    result = service.translate_word(
        "cafod",
        llm=False,
        allow_whole_word=False,
        use_beam_search=True,
        top_k=2,
    )

    assert "decision_function" in result["diagnostics"]
    assert len(result["diagnostics"]["decision_rows"]) >= 2
    assert "decision_trace" in result["candidates"][0]
    assert result["candidates"][0]["decision_trace"]["selection_reason"]
    assert isinstance(
        result["candidates"][0]["decision_trace"]["runner_up_score_delta"],
        float,
    )


def test_candidate_fnp_analysis_prefers_nominal_head_over_operator_prefix() -> None:
    """Keep operator-like prefixes from becoming lexical heads by size alone."""

    profiles = {
        "DS": _fnp_profile(
            "DS",
            nounness=0.12,
            modifier=0.82,
            verbness=0.08,
            definition="relative marker",
            prefix=0.92,
            suffix=0.05,
            free=0.10,
            observed_prefix_count=8,
            semantic_core=["relative", "marker"],
        ),
        "NAZ": _fnp_profile(
            "NAZ",
            nounness=0.88,
            modifier=0.18,
            verbness=0.10,
            definition="temple",
            prefix=0.08,
            suffix=0.12,
            free=0.84,
            observed_free_count=7,
            semantic_core=["temple"],
        ),
    }

    analysis = analyze_candidate_fnp(
        word="DSNAZ",
        morphs=["DS", "NAZ"],
        root_profiles=profiles,
        morph_support={"DS": "cluster", "NAZ": "cluster"},
        meaning_quality={"DS": 0.62, "NAZ": 0.94},
    )

    assert "NAZ" in analysis.head_analysis["head_roots"]
    assert "DS" in analysis.head_analysis["operator_roots"]
    assert analysis.inferred_word_function == "nominal_head_with_modification"
    assert analysis.candidate_fnp_profile["nounness"] > analysis.candidate_fnp_profile["verbness"]
    assert analysis.fnp_confidence > 0.45


def test_translate_word_adds_fnp_payload_and_soft_decision_component() -> None:
    """Attach FNP diagnostics to word candidates without replacing semantics."""

    evidence = WordEvidence(word="DSNAZ", variants_queried=["solo"])
    repository = FakeRepository(
        evidence_by_word={"DSNAZ": evidence},
        support_clusters={
            "DS": _cluster_record("DS", "relative marker", cluster_id=901),
            "NAZ": _cluster_record("NAZ", "temple", cluster_id=902),
        },
        root_fnp_profiles={
            "DS": _fnp_profile(
                "DS",
                nounness=0.10,
                modifier=0.84,
                verbness=0.08,
                definition="relative marker",
                prefix=0.90,
                free=0.10,
                observed_prefix_count=6,
            ),
            "NAZ": _fnp_profile(
                "NAZ",
                nounness=0.90,
                modifier=0.12,
                verbness=0.08,
                definition="temple",
                free=0.88,
                observed_free_count=6,
            ),
        },
    )
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=False,
    )
    service._decomposition_engine = FakeDecompositionEngine(
        [
            Decomposition(
                morphs=["DS", "NAZ"],
                canonicals=["DS", "NAZ"],
                beam_score=1.0,
                breakdown={
                    "coverage_ratio": 1.0,
                    "residual_ratio": 0.0,
                    "segments": [],
                    "uncovered": [],
                },
                morph_support={"DS": "cluster", "NAZ": "cluster"},
            )
        ]
    )

    result = service.translate_word(
        "dsnaz",
        llm=False,
        allow_whole_word=False,
        use_beam_search=True,
        top_k=1,
    )
    candidate = result["candidates"][0]

    assert abs(result["diagnostics"]["decision_function"]["fnp_weight"] - 0.08) < 0.001
    assert "fnp_component" in candidate["decision_trace"]
    assert candidate["candidate_fnp_profile"]["nounness"] > 0.5
    assert candidate["inferred_word_function"] == "nominal_head_with_modification"
    assert candidate["head_analysis"]["head_roots"] == ["NAZ"]
    assert "DS" in candidate["head_analysis"]["operator_roots"]


def test_phrase_report_verbose_includes_token_decision_table() -> None:
    """Render a compact token decision table alongside the verbose phrase trace."""

    payload = {
        "phrase": "noda mirx nodb",
        "variant": "solo",
        "strategy": "prefer-balance",
        "llm_enabled": False,
        "token_analyses": [
            {
                "token": "mirx",
                "candidates": [
                    {
                        "rank": 1,
                        "analysis_type": "compositional",
                        "morphs": ["MI", "RX"],
                        "definition": "to bind",
                        "role_hint": "verb",
                        "chosen_in_parse": True,
                        "definition_trace": {},
                        "fnp_function": "predicate_like",
                        "fnp_confidence": 0.74,
                        "fnp_warnings": ["mixed predicate/operator evidence"],
                    },
                    {
                        "rank": 2,
                        "analysis_type": "compositional",
                        "morphs": ["MIR", "X"],
                        "definition": "light",
                        "role_hint": "noun",
                        "chosen_in_parse": False,
                        "definition_trace": {},
                    },
                ],
                "word_result": {
                    "candidates": [
                        {
                            "rank": 1,
                            "analysis_type": "compositional",
                            "morphs": ["MI", "RX"],
                            "decision_trace": {
                                "decision_score": 2.110,
                                "runner_up_score_delta": 0.120,
                                "selection_reason": "Top decision score 2.110 beat runner-up by 0.120.",
                            },
                        },
                        {
                            "rank": 2,
                            "analysis_type": "compositional",
                            "morphs": ["MIR", "X"],
                            "decision_trace": {
                                "decision_score": 1.990,
                                "rejection_reason": "Lower decision score by 0.120.",
                            },
                        },
                    ]
                },
            }
        ],
        "chosen_parse": {
            "relations": [],
            "grammar_score": 0.81,
            "grammar_evidence": ["MIRX -> NODB: predicate-like -> argument-like transition is plausible."],
            "grammar_warnings": ["MIRX remains mixed."],
        },
        "parse_candidates": [],
        "memory_updates": [],
        "render_warnings": [],
        "lay_warnings": [],
    }

    report = translation_cli._format_phrase_report(payload, verbose=True)

    assert "Token decision table:" in report
    assert "Winner rationale:" in report
    assert "Runner-up rejection:" in report
    assert "FNP: predicate_like (0.74)" in report
    assert "FNP grammar score: 0.81" in report
    assert "FNP grammar warnings: MIRX remains mixed." in report


def test_phrase_translation_known_sentence_uses_clause_like_blind_rendering_in_solo(
    tmp_path: Path,
) -> None:
    """Render the known Dee sentence with compact clause English in solo mode.

    The deterministic phrase path should now sound much more like a modernized
    clause and much less like a glossary dump. This synthetic regression
    focuses on the wording quality of the clause assembler rather than the live
    database contents.
    """

    word_service = FakeWordService(
        results_by_word={
            "CAOSGA": _word_result(
                "CAOSGA",
                _word_candidate(
                    "earth",
                    analysis_type="compositional",
                    score=12.0,
                    confidence=0.88,
                    morphs=["CAOS", "GA"],
                    semantic_core=["earth", "ground"],
                    provenance="cluster",
                    semantic_bundle=[
                        {
                            "morph": "CAOS",
                            "surface_gloss": "earth",
                            "semantic_core_terms": ["earth", "ground"],
                            "negative_contrast": ["celestial"],
                            "provenance": "cluster",
                            "kind": "content",
                            "head_gloss": "earth",
                            "quality": 0.9,
                        },
                        {
                            "morph": "GA",
                            "surface_gloss": "that",
                            "semantic_core_terms": ["relation", "subordination"],
                            "negative_contrast": ["concrete-noun"],
                            "provenance": "cluster",
                            "kind": "function",
                            "function_profile": "relative",
                            "head_gloss": "that",
                            "quality": 0.5,
                        },
                    ],
                    bundle_surface_gloss="earth",
                    bundle_head_gloss="earth",
                    bundle_function_profile="content",
                    bundle_coherence_score=0.92,
                ),
            ),
            "TABAORD": _word_result(
                "TABAORD",
                _word_candidate(
                    "govern",
                    analysis_type="compositional",
                    score=11.8,
                    confidence=0.86,
                    morphs=["TABA", "ORD"],
                    definitions=["govern", "governor"],
                    semantic_core=["govern", "rule"],
                    provenance="cluster",
                    surface_gloss_strategy="semantic_core_guided_definition",
                ),
            ),
            "SAANIR": _word_result(
                "SAANIR",
                _word_candidate(
                    "parts",
                    analysis_type="compositional",
                    score=10.9,
                    confidence=0.8,
                    morphs=["SAAN", "IR"],
                    semantic_core=["parts", "members"],
                    provenance="cluster",
                ),
            ),
            "OD": _word_result(
                "OD",
                _word_candidate(
                    "additive conjunction that links",
                    analysis_type="whole_word_anchor",
                    score=150.0,
                    confidence=0.92,
                    morphs=["OD"],
                    semantic_core=["and", "conjunction"],
                    provenance="cluster",
                    semantic_bundle=[
                        {
                            "morph": "OD",
                            "surface_gloss": "and",
                            "semantic_core_terms": ["and", "conjunction"],
                            "negative_contrast": [],
                            "provenance": "cluster",
                            "kind": "function",
                            "function_profile": "conjunction",
                            "head_gloss": "and",
                            "quality": 1.0,
                        }
                    ],
                    bundle_surface_gloss="and",
                    bundle_head_gloss="and",
                    bundle_function_profile="conjunction",
                    bundle_coherence_score=1.0,
                ),
            ),
            "CHRISTEOS": _word_result(
                "CHRISTEOS",
                _word_candidate(
                    "let there be",
                    analysis_type="provisional",
                    score=41.0,
                    confidence=0.55,
                    morphs=["CHRISTEOS"],
                    provenance="attested",
                    semantic_bundle=[
                        {
                            "morph": "CHRISTEOS",
                            "surface_gloss": "let there be",
                            "semantic_core_terms": ["let there be"],
                            "negative_contrast": [],
                            "provenance": "attested",
                            "kind": "function",
                            "function_profile": "imperative_existential",
                            "head_gloss": "let there be",
                            "quality": 1.0,
                        }
                    ],
                    bundle_surface_gloss="let there be",
                    bundle_head_gloss="let there be",
                    bundle_function_profile="imperative_existential",
                    bundle_coherence_score=1.0,
                ),
            ),
            "IRPOIL": _word_result(
                "IRPOIL",
                _word_candidate(
                    "division",
                    analysis_type="provisional",
                    score=41.0,
                    confidence=0.55,
                    morphs=["IRPOIL"],
                    provenance="attested",
                    semantic_core=["division"],
                ),
            ),
            "TIOBL": _word_result(
                "TIOBL",
                _word_candidate(
                    "possession",
                    analysis_type="compositional",
                    score=9.5,
                    confidence=0.77,
                    morphs=["TI", "OBL"],
                    provenance="cluster",
                    semantic_core=["possession", "locative relation"],
                    semantic_bundle=[
                        {
                            "morph": "TI",
                            "surface_gloss": "her",
                            "semantic_core_terms": ["possession", "locative relation"],
                            "negative_contrast": ["copular function"],
                            "provenance": "cluster",
                            "kind": "function",
                            "function_profile": "feminine_locative_possessive",
                            "head_gloss": "her",
                            "quality": 0.9,
                        }
                    ],
                    bundle_surface_gloss="her",
                    bundle_head_gloss="her",
                    bundle_function_profile="feminine_locative_possessive",
                    bundle_coherence_score=0.88,
                ),
            ),
            "BUSDIRTILB": _word_result(
                "BUSDIRTILB",
                _word_candidate(
                    "her glory",
                    analysis_type="provisional",
                    score=41.0,
                    confidence=0.55,
                    morphs=["BUSDIRTILB"],
                    provenance="attested",
                ),
            ),
            "NOALN": _word_result(
                "NOALN",
                _word_candidate(
                    "always",
                    analysis_type="compositional",
                    score=9.4,
                    confidence=0.76,
                    morphs=["NOA", "LN"],
                    semantic_core=["always", "continually"],
                    provenance="cluster",
                ),
            ),
            "PAID": _word_result(
                "PAID",
                _word_candidate(
                    "drunken",
                    analysis_type="compositional",
                    score=9.2,
                    confidence=0.75,
                    morphs=["PAI", "D"],
                    semantic_core=["drunken", "inebriated"],
                    provenance="cluster",
                ),
            ),
            "ORSBA": _word_result(
                "ORSBA",
                _word_candidate(
                    "vexed",
                    analysis_type="compositional",
                    score=9.1,
                    confidence=0.74,
                    morphs=["ORS", "BA"],
                    semantic_core=["vexed", "troubled"],
                    provenance="cluster",
                ),
            ),
            "DODRMNI": _word_result(
                "DODRMNI",
                _word_candidate(
                    "vexing",
                    analysis_type="compositional",
                    score=8.9,
                    confidence=0.72,
                    morphs=["DOD", "RMNI"],
                    semantic_core=["vexing", "torment"],
                    provenance="cluster",
                ),
            ),
            "ZILNA": _word_result(
                "ZILNA",
                _word_candidate(
                    "within itself",
                    analysis_type="provisional",
                    score=41.0,
                    confidence=0.55,
                    morphs=["ZILNA"],
                    provenance="attested",
                    semantic_bundle=[
                        {
                            "morph": "ZILNA",
                            "surface_gloss": "within itself",
                            "semantic_core_terms": ["within itself"],
                            "negative_contrast": [],
                            "provenance": "attested",
                            "kind": "function",
                            "function_profile": "within_self",
                            "head_gloss": "within itself",
                            "quality": 1.0,
                        }
                    ],
                    bundle_surface_gloss="within itself",
                    bundle_head_gloss="within itself",
                    bundle_function_profile="within_self",
                    bundle_coherence_score=1.0,
                ),
            ),
        },
    )
    memory = TranslationMemoryRepository(tmp_path / "phrase-known-solo.sqlite3")
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
    )

    result = service.translate_phrase(
        "CAOSGA TABAORD SAANIR OD CHRISTEOS IRPOIL TIOBL BUSDIRTILB NOALN PAID ORSBA OD DODRMNI ZILNA",
        top_k=2,
        llm=False,
        allow_whole_word=False,
    )

    translation = result["rendered_translation"]
    assert "earth govern parts and let there be division" in translation
    assert "in her glory" in translation
    assert "within itself" in translation
    assert "additive conjunction" not in translation
    assert "parallel elements" not in translation


def test_phrase_translation_known_sentence_normalizes_debate_function_words(
    tmp_path: Path,
) -> None:
    """Use bundle/function metadata to avoid debate-mode glossary fragments.

    The debate path was especially prone to abstract nouns like `parallel
    elements` or `possession`. This regression keeps the deterministic phrase
    render pinned to concise English function words and lexical heads.
    """

    word_service = FakeWordService(
        results_by_word={
            "CAOSGA": _word_result(
                "CAOSGA",
                _word_candidate(
                    "relation",
                    analysis_type="compositional",
                    score=9.0,
                    confidence=0.78,
                    morphs=["CAOS", "GA"],
                    provenance="cluster",
                    semantic_bundle=[
                        {
                            "morph": "CAOS",
                            "surface_gloss": "earth",
                            "semantic_core_terms": ["earth", "ground"],
                            "negative_contrast": ["celestial"],
                            "provenance": "cluster",
                            "kind": "content",
                            "head_gloss": "earth",
                            "quality": 0.8,
                        },
                        {
                            "morph": "GA",
                            "surface_gloss": "relation",
                            "semantic_core_terms": ["relation", "subordination"],
                            "negative_contrast": ["concrete-noun"],
                            "provenance": "cluster",
                            "kind": "function",
                            "function_profile": "relative",
                            "head_gloss": "that",
                            "quality": 0.5,
                        },
                    ],
                    bundle_surface_gloss="earth",
                    bundle_head_gloss="earth",
                    bundle_function_profile="content",
                    bundle_coherence_score=0.86,
                ),
            ),
            "OD": _word_result(
                "OD",
                _word_candidate(
                    "parallel elements",
                    analysis_type="whole_word_anchor",
                    score=150.0,
                    confidence=0.92,
                    morphs=["OD"],
                    provenance="cluster",
                    semantic_bundle=[
                        {
                            "morph": "OD",
                            "surface_gloss": "parallel elements",
                            "semantic_core_terms": ["and", "conjunction"],
                            "negative_contrast": [],
                            "provenance": "cluster",
                            "kind": "function",
                            "function_profile": "conjunction",
                            "head_gloss": "and",
                            "quality": 1.0,
                        }
                    ],
                    bundle_surface_gloss="and",
                    bundle_head_gloss="and",
                    bundle_function_profile="conjunction",
                    bundle_coherence_score=1.0,
                ),
            ),
            "CHRISTEOS": _word_result(
                "CHRISTEOS",
                _word_candidate(
                    "let there be",
                    analysis_type="provisional",
                    score=41.0,
                    confidence=0.55,
                    morphs=["CHRISTEOS"],
                    provenance="attested",
                ),
            ),
            "IRPOIL": _word_result(
                "IRPOIL",
                _word_candidate(
                    "division",
                    analysis_type="provisional",
                    score=41.0,
                    confidence=0.55,
                    morphs=["IRPOIL"],
                    provenance="attested",
                ),
            ),
            "TIOBL": _word_result(
                "TIOBL",
                _word_candidate(
                    "possession",
                    analysis_type="compositional",
                    score=9.2,
                    confidence=0.75,
                    morphs=["TI", "OBL"],
                    provenance="cluster",
                    semantic_bundle=[
                        {
                            "morph": "TI",
                            "surface_gloss": "possession",
                            "semantic_core_terms": ["possession", "locative relation"],
                            "negative_contrast": ["copular function"],
                            "provenance": "cluster",
                            "kind": "function",
                            "function_profile": "feminine_locative_possessive",
                            "head_gloss": "her",
                            "quality": 0.9,
                        }
                    ],
                    bundle_surface_gloss="her",
                    bundle_head_gloss="her",
                    bundle_function_profile="feminine_locative_possessive",
                    bundle_coherence_score=0.88,
                ),
            ),
            "BUSDIRTILB": _word_result(
                "BUSDIRTILB",
                _word_candidate(
                    "her glory",
                    analysis_type="provisional",
                    score=41.0,
                    confidence=0.55,
                    morphs=["BUSDIRTILB"],
                    provenance="attested",
                ),
            ),
            "DODRMNI": _word_result(
                "DODRMNI",
                _word_candidate(
                    "vexing",
                    analysis_type="compositional",
                    score=8.7,
                    confidence=0.72,
                    morphs=["DOD", "RMNI"],
                    semantic_core=["vexing", "torment"],
                    provenance="cluster",
                ),
            ),
            "ZILNA": _word_result(
                "ZILNA",
                _word_candidate(
                    "within itself",
                    analysis_type="provisional",
                    score=41.0,
                    confidence=0.55,
                    morphs=["ZILNA"],
                    provenance="attested",
                    semantic_bundle=[
                        {
                            "morph": "ZILNA",
                            "surface_gloss": "within itself",
                            "semantic_core_terms": ["within itself"],
                            "negative_contrast": [],
                            "provenance": "attested",
                            "kind": "function",
                            "function_profile": "within_self",
                            "head_gloss": "within itself",
                            "quality": 1.0,
                        }
                    ],
                    bundle_surface_gloss="within itself",
                    bundle_head_gloss="within itself",
                    bundle_function_profile="within_self",
                    bundle_coherence_score=1.0,
                ),
            ),
        },
        dictionary={},
    )
    memory = TranslationMemoryRepository(tmp_path / "phrase-known-debate.sqlite3")
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
    )

    result = service.translate_phrase(
        "CAOSGA OD CHRISTEOS IRPOIL TIOBL BUSDIRTILB OD DODRMNI ZILNA",
        top_k=2,
        llm=False,
        allow_whole_word=False,
    )

    translation = result["rendered_translation"]
    assert translation == "earth and let there be division in her glory and vexing within itself"
    assert "parallel elements" not in translation
    assert "possession" not in translation
    assert "relation" not in translation


def test_phrase_translation_uses_global_parse_scores_across_tokens(tmp_path: Path) -> None:
    """Let neighboring token roles tip the winning parse away from greedy local choice."""
    word_service = FakeWordService(
        results_by_word={
            "MIRC": _word_result(
                "MIRC",
                _word_candidate(
                    "stone",
                    analysis_type="dictionary_exact",
                    score=10.0,
                    confidence=0.6,
                    morphs=["MIRC"],
                ),
                _word_candidate(
                    "to strike",
                    analysis_type="compositional",
                    score=9.5,
                    confidence=0.6,
                    morphs=["MIRC"],
                ),
            ),
            "CICASB": _word_result(
                "CICASB",
                _word_candidate(
                    "enemy",
                    analysis_type="dictionary_exact",
                    score=10.0,
                    confidence=0.8,
                    morphs=["CICASB"],
                ),
            ),
        },
        dictionary={
            "cicasb": {"canonical": "CICASB", "pos": "noun"},
        },
    )
    memory = TranslationMemoryRepository(tmp_path / "phrase-memory.sqlite3")
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
    )

    result = service.translate_phrase("mirc cicasb", top_k=2, llm=False)

    assert result["chosen_parse"] is not None
    chosen = result["chosen_parse"]
    assert chosen["token_choices"][0]["definition"] == "to strike"
    assert chosen["relations"][0]["relation"] == "predicate-argument"
    assert result["rendered_translation"] == "to strike enemy"
    assert result["lay_translation"] == "to strike enemy"


def test_phrase_translation_without_llm_skips_all_phrase_renderers(tmp_path: Path) -> None:
    """Honor `--no-llm` by keeping phrase translation fully deterministic.

    Phrase translation still performs algorithmic token analysis and parse
    scoring when LLM rendering is disabled. This regression proves the service
    does not call either the constrained renderer, the lay renderer, or the
    bundled renderer when `llm=False`.
    """
    word_service = FakeWordService(
        results_by_word={
            "MIRC": _word_result(
                "MIRC",
                _word_candidate(
                    "to strike",
                    analysis_type="compositional",
                    score=9.5,
                    confidence=0.6,
                    morphs=["MIRC"],
                ),
            ),
            "CICASB": _word_result(
                "CICASB",
                _word_candidate(
                    "enemy",
                    analysis_type="dictionary_exact",
                    score=10.0,
                    confidence=0.8,
                    morphs=["CICASB"],
                ),
            ),
        },
        dictionary={
            "cicasb": {"canonical": "CICASB", "pos": "noun"},
        },
    )
    memory = TranslationMemoryRepository(tmp_path / "phrase-memory.sqlite3")

    def _unexpected_phrase_renderer(*args, **kwargs) -> PhraseRenderResult:
        raise AssertionError("Phrase LLM renderers should stay disabled when llm=False.")

    def _unexpected_bundle_renderer(*args, **kwargs) -> PhraseRenderBundleResult:
        raise AssertionError("Bundled phrase renderer should stay disabled when llm=False.")

    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
        llm_renderer=_unexpected_phrase_renderer,
        lay_renderer=_unexpected_phrase_renderer,
        bundle_renderer=_unexpected_bundle_renderer,
    )

    result = service.translate_phrase("mirc cicasb", top_k=2, llm=False)

    assert result["llm_enabled"] is False
    assert result["rendered_translation"] == "to strike enemy"
    assert result["lay_translation"] == "to strike enemy"
    assert result["lay_confidence"] == result["render_confidence"]
    assert (
        result["lay_reasoning"]
        == "Lay translation fell back to the algorithmic phrase skeleton."
    )
    assert result["lay_translation_mode"] is None
    assert result["footnoted_translation"] == "strike [^1] enemy [^2]"
    assert result["translation_footnotes"][0]["source_token"] == "MIRC"
    assert result["translation_footnotes"][1]["source_token"] == "CICASB"


def test_phrase_translation_unknown_context_refiner_stays_disabled_when_flag_is_off(
    tmp_path: Path,
) -> None:
    """Do not run unknown-token context refinement unless explicitly requested."""

    word_service = FakeWordService(
        results_by_word={
            "ZORGE": _word_result(
                "ZORGE",
                _word_candidate(
                    "mystery term",
                    analysis_type="compositional",
                    score=9.0,
                    confidence=0.41,
                    morphs=["ZORGE"],
                    provenance="unknown",
                ),
            )
        }
    )
    word_service.llm_enabled = True
    memory = TranslationMemoryRepository(tmp_path / "phrase-unknown-context-off.sqlite3")
    refiner_calls: list[dict[str, object]] = []

    def _unknown_refiner(
        parse_payload: dict[str, object],
        context: dict[str, object],
    ) -> dict[str, object]:
        refiner_calls.append({"payload": parse_payload, "context": context})
        return {
            "refinements": [
                {
                    "index": 1,
                    "token": "ZORGE",
                    "replacement": "hidden counsel",
                    "confidence": 0.72,
                    "reasoning": "Neighbor context supports counsel-like reading.",
                }
            ]
        }

    def _stub_renderer(
        parse_payload: dict[str, object],
        _context: dict[str, object],
    ) -> PhraseRenderResult:
        skeleton = str(parse_payload.get("translation_skeleton") or "").strip()
        return PhraseRenderResult(
            rendered_translation=skeleton,
            confidence=0.65,
            reasoning="Stub renderer.",
        )

    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
        llm_renderer=_stub_renderer,
        lay_renderer=_stub_renderer,
        bundle_renderer=None,
        unknown_token_refiner=_unknown_refiner,
    )

    result = service.translate_phrase(
        "zorge",
        top_k=1,
        llm=True,
        llm_unknown_context=False,
    )

    assert refiner_calls == []
    assert result["llm_unknown_context_enabled"] is False
    assert result["llm_unknown_context_applied"] is False
    assert result["chosen_parse"]["token_choices"][0]["definition"] == "mystery term"


def test_phrase_translation_unknown_context_refiner_merges_valid_replacement(
    tmp_path: Path,
) -> None:
    """Apply unknown-token context replacements only when lexical validation passes."""

    word_service = FakeWordService(
        results_by_word={
            "ZORGE": _word_result(
                "ZORGE",
                _word_candidate(
                    "mystery term",
                    analysis_type="compositional",
                    score=9.0,
                    confidence=0.41,
                    morphs=["ZORGE"],
                    provenance="unknown",
                ),
            )
        }
    )
    word_service.llm_enabled = True
    memory = TranslationMemoryRepository(tmp_path / "phrase-unknown-context-on.sqlite3")
    refiner_calls: list[dict[str, object]] = []

    def _unknown_refiner(
        parse_payload: dict[str, object],
        context: dict[str, object],
    ) -> dict[str, object]:
        refiner_calls.append({"payload": parse_payload, "context": context})
        return {
            "refinements": [
                {
                    "index": 1,
                    "token": "ZORGE",
                    "replacement": "hidden counsel",
                    "confidence": 0.72,
                    "reasoning": "Neighbor context supports counsel-like reading.",
                }
            ],
            "reasoning": "Applied contextual unknown-token refinement.",
        }

    def _stub_renderer(
        parse_payload: dict[str, object],
        _context: dict[str, object],
    ) -> PhraseRenderResult:
        skeleton = str(parse_payload.get("translation_skeleton") or "").strip()
        return PhraseRenderResult(
            rendered_translation=skeleton,
            confidence=0.65,
            reasoning="Stub renderer.",
        )

    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
        llm_renderer=_stub_renderer,
        lay_renderer=_stub_renderer,
        bundle_renderer=None,
        unknown_token_refiner=_unknown_refiner,
    )

    result = service.translate_phrase(
        "zorge",
        top_k=1,
        llm=True,
        llm_unknown_context=True,
    )

    assert len(refiner_calls) == 1
    assert result["llm_unknown_context_enabled"] is True
    assert result["llm_unknown_context_applied"] is True
    assert result["llm_unknown_context_updates"][0]["replacement"] == "hidden counsel"
    assert result["chosen_parse"]["token_choices"][0]["definition"] == "hidden counsel"
    assert result["rendered_translation"] == "hidden counsel"
    assert result["lay_translation"] == "hidden counsel"


def test_phrase_translation_unknown_context_refiner_skips_when_no_unknown_tokens(
    tmp_path: Path,
) -> None:
    """Do not call unknown-token refinement when chosen parse has no unknown sources."""

    word_service = FakeWordService(
        results_by_word={
            "MAD": _word_result(
                "MAD",
                _word_candidate(
                    "holy",
                    analysis_type="dictionary_exact",
                    score=10.0,
                    confidence=0.9,
                    morphs=["MAD"],
                    provenance="cluster",
                ),
            )
        },
        dictionary={"mad": {"canonical": "MAD", "pos": "adj"}},
    )
    word_service.llm_enabled = True
    memory = TranslationMemoryRepository(tmp_path / "phrase-unknown-context-skip.sqlite3")

    def _unexpected_refiner(
        _parse_payload: dict[str, object],
        _context: dict[str, object],
    ) -> dict[str, object]:
        raise AssertionError("Unknown-token refiner should not run without unknown-source tokens.")

    def _stub_renderer(
        parse_payload: dict[str, object],
        _context: dict[str, object],
    ) -> PhraseRenderResult:
        skeleton = str(parse_payload.get("translation_skeleton") or "").strip()
        return PhraseRenderResult(
            rendered_translation=skeleton,
            confidence=0.65,
            reasoning="Stub renderer.",
        )

    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
        llm_renderer=_stub_renderer,
        lay_renderer=_stub_renderer,
        bundle_renderer=None,
        unknown_token_refiner=_unexpected_refiner,
    )

    result = service.translate_phrase(
        "mad",
        top_k=1,
        llm=True,
        llm_unknown_context=True,
    )

    assert result["llm_unknown_context_enabled"] is True
    assert result["llm_unknown_context_applied"] is False
    assert result["chosen_parse"]["token_choices"][0]["definition"] == "holy"


def test_phrase_translation_unknown_context_refiner_rejects_invalid_replacements(
    tmp_path: Path,
) -> None:
    """Keep deterministic glosses when unknown-token replacements fail lexical checks."""

    word_service = FakeWordService(
        results_by_word={
            "ZORGE": _word_result(
                "ZORGE",
                _word_candidate(
                    "mystery term",
                    analysis_type="compositional",
                    score=9.0,
                    confidence=0.41,
                    morphs=["ZORGE"],
                    provenance="unknown",
                ),
            )
        }
    )
    word_service.llm_enabled = True
    memory = TranslationMemoryRepository(tmp_path / "phrase-unknown-context-invalid.sqlite3")

    def _invalid_refiner(
        _parse_payload: dict[str, object],
        _context: dict[str, object],
    ) -> dict[str, object]:
        return {
            "refinements": [
                {"index": 1, "token": "ZORGE", "replacement": "[ZORGE]"},
            ]
        }

    def _stub_renderer(
        parse_payload: dict[str, object],
        _context: dict[str, object],
    ) -> PhraseRenderResult:
        skeleton = str(parse_payload.get("translation_skeleton") or "").strip()
        return PhraseRenderResult(
            rendered_translation=skeleton,
            confidence=0.65,
            reasoning="Stub renderer.",
        )

    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
        llm_renderer=_stub_renderer,
        lay_renderer=_stub_renderer,
        bundle_renderer=None,
        unknown_token_refiner=_invalid_refiner,
    )

    result = service.translate_phrase(
        "zorge",
        top_k=1,
        llm=True,
        llm_unknown_context=True,
    )

    assert result["llm_unknown_context_enabled"] is True
    assert result["llm_unknown_context_applied"] is False
    assert result["chosen_parse"]["token_choices"][0]["definition"] == "mystery term"
    assert any(
        "did not pass lexical validation" in warning
        for warning in result["llm_unknown_context_warnings"]
    )


def test_translate_word_no_llm_only_uses_local_only_embedding_loader(monkeypatch) -> None:
    """Deterministic translation should never trigger network-backed embedder loads."""

    loader_calls: list[bool] = []

    def _fake_loader(_model_name: str, *, local_files_only: bool = False):
        loader_calls.append(local_files_only)
        return None

    monkeypatch.setattr(
        translation_service_module,
        "get_sentence_transformer_if_available",
        _fake_loader,
    )
    monkeypatch.setattr(
        translation_strategies,
        "get_sentence_transformer_if_available",
        _fake_loader,
    )
    monkeypatch.setattr(
        translation_scoring,
        "get_sentence_transformer_if_available",
        _fake_loader,
    )

    evidence = WordEvidence(
        word="CAOSGO",
        variants_queried=["solo"],
        direct_clusters=[
            _cluster_record(
                "CAOSGO",
                "CAOS signifies the physical earth as a governable entity.",
                cluster_id=120,
                semantic_core=["earth"],
            )
        ],
    )
    repository = FakeRepository(evidence_by_word={"CAOSGO": evidence})
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=False,
    )
    service._decomposition_engine = FakeDecompositionEngine([])

    result = service.translate_word(
        "caosgo",
        llm=False,
        allow_whole_word=True,
        use_beam_search=True,
    )

    assert result["candidates"]
    assert loader_calls
    assert all(loader_calls)


def test_phrase_translation_reuses_repeated_token_results_and_prewarms_evidence(
    tmp_path: Path,
) -> None:
    """Phrase translation should avoid redoing identical token work inside one run."""

    class _CountingWordService(FakeWordService):
        def __init__(self) -> None:
            super().__init__(
                results_by_word={
                    "MIRC": _word_result(
                        "MIRC",
                        _word_candidate(
                            "watchman",
                            analysis_type="dictionary_exact",
                            score=10.0,
                            confidence=0.9,
                            morphs=["MIRC"],
                        ),
                    ),
                },
                dictionary={"mirc": {"canonical": "MIRC", "pos": "noun"}},
            )
            self.translate_calls: list[str] = []
            self.prewarm_calls: list[set[str]] = []

            class _Repository:
                variants = ["solo"]

                def __init__(repo_self, outer: "_CountingWordService") -> None:
                    repo_self.outer = outer

                def prewarm_translation_morphs(
                    repo_self,
                    morphs,
                    *,
                    variants=None,
                    include_clusters: bool = True,
                    include_residuals: bool = True,
                ) -> None:
                    repo_self.outer.prewarm_calls.append(
                        {str(morph).upper() for morph in morphs}
                    )

            self.repository = _Repository(self)
            self._substring_candidates = lambda word, include_singletons=False: {
                word.upper()
            }
            self.EvidenceMode = SingleWordTranslationService.EvidenceMode

        def translate_word(self, word: str, **kwargs: object) -> dict[str, object]:
            self.translate_calls.append(word.upper())
            return super().translate_word(word, **kwargs)

    word_service = _CountingWordService()
    memory = TranslationMemoryRepository(tmp_path / "phrase-prewarm.sqlite3")
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
    )

    result = service.translate_phrase("mirc mirc", top_k=2, llm=False)

    assert result["rendered_translation"] == "watchman watchman"
    assert word_service.translate_calls == ["MIRC"]
    assert len(word_service.prewarm_calls) == 1
    assert "MIRC" in word_service.prewarm_calls[0]


def test_phrase_required_segments_route_per_occurrence_and_split_cache_keys(
    tmp_path: Path,
) -> None:
    class _ConstraintAwareWordService(FakeWordService):
        def __init__(self) -> None:
            super().__init__(
                results_by_word={
                    "MADRIAX": _word_result(
                        "MADRIAX",
                        _word_candidate(
                            "heavens",
                            analysis_type="compositional",
                            score=5.0,
                            confidence=0.8,
                            morphs=["MAD", "RI", "AX"],
                        ),
                    )
                },
                dictionary={"mad": {}, "ax": {}},
            )
            self.calls: list[list[object]] = []

            class _Repository:
                variants = ["solo"]

                @staticmethod
                def require_variants(variants) -> None:
                    assert list(variants) == ["solo"]

                @staticmethod
                def fetch_required_root_presence(roots, *, variants=None):
                    return {
                        root: {variant: ["cluster"] for variant in variants or []}
                        for root in roots
                    }

            self.repository = _Repository()

        def translate_word(self, word: str, **kwargs: object) -> dict[str, object]:
            self.calls.append(list(kwargs.get("required_segments") or []))
            return super().translate_word(word, **kwargs)

    word_service = _ConstraintAwareWordService()
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=TranslationMemoryRepository(
            tmp_path / "required-segment-cache.sqlite3"
        ),
    )
    constraints = resolve_required_segment_specs(
        "MADRIAX MADRIAX",
        ["0:AX@5", "1:MAD"],
        phrase=True,
    )

    service.translate_phrase(
        "MADRIAX MADRIAX",
        required_segments=constraints,
        llm=False,
    )

    assert len(word_service.calls) == 2
    assert [row.segment for row in word_service.calls[0]] == ["AX"]
    assert [row.segment for row in word_service.calls[1]] == ["MAD"]
    assert all(row.token_index == 0 for call in word_service.calls for row in call)


def test_phrase_required_segments_rebase_across_clause_boundaries() -> None:
    constraints = resolve_required_segment_specs(
        "OL; DORPHAL: MADRIAX",
        ["0:L", "1:HAL", "2:AX@5"],
        phrase=True,
    )

    grouped = PhraseTranslationService._required_segments_by_clause(
        ["OL", "DORPHAL", "MADRIAX"],
        constraints,
    )

    assert [[row.token_index for row in clause] for clause in grouped] == [
        [0],
        [0],
        [0],
    ]
    assert [[row.segment for row in clause] for clause in grouped] == [
        ["L"],
        ["HAL"],
        ["AX"],
    ]


def test_phrase_translation_memory_accumulates_repeated_provisional_reads(tmp_path: Path) -> None:
    """Persist cautious unknown-word evidence across repeated phrase runs."""
    word_service = FakeWordService(
        results_by_word={
            "GITHULCAG": _word_result(
                "GITHULCAG",
                _word_candidate(
                    "storm-born",
                    analysis_type="provisional",
                    score=5.0,
                    confidence=0.4,
                    morphs=["GITHULCAG"],
                    definitions=["storm-born", "wind-made"],
                ),
            ),
            "MIRC": _word_result(
                "MIRC",
                _word_candidate(
                    "watchman",
                    analysis_type="dictionary_exact",
                    score=10.0,
                    confidence=0.9,
                    morphs=["MIRC"],
                ),
            ),
        },
        dictionary={
            "githulcag": {"canonical": "GITHULCAG", "pos": "adjective"},
            "mirc": {"canonical": "MIRC", "pos": "noun"},
        },
    )
    memory = TranslationMemoryRepository(tmp_path / "translation-memory.sqlite3")
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
    )

    first = service.translate_phrase(
        "githulcag mirc",
        top_k=2,
        llm=False,
        memory_update=True,
    )
    second = service.translate_phrase(
        "githulcag mirc",
        top_k=2,
        llm=False,
        memory_update=True,
    )
    entry = memory.fetch_entry("GITHULCAG")

    assert first["memory_updates"][0]["evidence_count"] == 1
    assert second["memory_updates"][0]["evidence_count"] == 2
    assert entry is not None
    assert entry.best_gloss == "storm-born"
    assert entry.evidence_count == 2
    assert "githulcag mirc" in entry.examples


def test_phrase_translation_does_not_update_memory_by_default(tmp_path: Path) -> None:
    """Keep evaluation runs from learning provisional guesses unless requested."""

    word_service = FakeWordService(
        results_by_word={
            "GITHULCAG": _word_result(
                "GITHULCAG",
                _word_candidate(
                    "storm-born",
                    analysis_type="provisional",
                    score=5.0,
                    confidence=0.4,
                    morphs=["GITHULCAG"],
                ),
            )
        }
    )
    memory = TranslationMemoryRepository(tmp_path / "translation-memory-default.sqlite3")
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
    )

    result = service.translate_phrase("githulcag", top_k=1, llm=False)

    assert result["translation_memory_update_enabled"] is False
    assert result["memory_updates"] == []
    assert memory.fetch_entry("GITHULCAG") is None


def test_phrase_translation_does_not_read_memory_by_default(tmp_path: Path) -> None:
    """Stored provisional memory must not influence parses unless opted in."""

    memory = TranslationMemoryRepository(tmp_path / "translation-memory-read.sqlite3")
    memory.record_observation(
        word="ARDZA",
        phrase="ardza",
        role_hint="noun",
        glosses=["saved gloss"],
        confidence=0.7,
        left_neighbor=None,
        right_neighbor=None,
    )
    word_service = FakeWordService(
        results_by_word={
            "ARDZA": _word_result("ARDZA"),
        }
    )
    service_without_memory = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
    )

    with pytest.raises(
        RuntimeError,
        match="could not resolve token ARDZA through decomposition",
    ):
        service_without_memory.translate_phrase("ardza", top_k=1, llm=False)

    service_with_memory = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
        use_memory=True,
    )
    result = service_with_memory.translate_phrase("ardza", top_k=1, llm=False)

    assert result["translation_memory_enabled"] is True
    assert result["rendered_translation"] == "saved gloss"


def test_phrase_render_prompt_forbids_unsupported_semantics() -> None:
    """Keep the phrase renderer pinned to the chosen parse payload."""
    prompt = _build_phrase_render_prompt(
        {
            "phrase": "ol sonf vorsg",
            "translation_skeleton": "I reign among",
            "token_choices": [],
            "relations": [],
            "score": 1.0,
        },
        {"llm_context": "Use only the supplied parse."},
    )

    assert "Use ONLY the supplied token choices and relations." in prompt
    assert "Do not add, remove, or replace meanings." in prompt
    assert "Do not infer extra syntax" in prompt


def test_phrase_lay_render_prompt_requires_plain_english_without_new_claims() -> None:
    """Ground the lay translation prompt in the chosen parse instead of freewheeling."""
    prompt = _build_phrase_lay_render_prompt(
        {
            "phrase": "ol sonf vorsg",
            "translation_skeleton": "I reign among",
            "token_choices": [],
            "relations": [],
            "score": 1.0,
        },
        {"llm_context": "Use only the supplied parse."},
    )

    assert "lay reader" in prompt
    assert "Keep the same core meaning" in prompt
    assert "Do not add any new actors, actions, objects, or claims." in prompt


def test_translation_cli_progress_renderer_shows_elapsed_and_honest_token_eta() -> None:
    """Render elapsed time and token ETA for deterministic phrase analysis.

    Token analysis is one of the few stages where we genuinely know how much
    work remains. This regression keeps the CLI renderer honest by showing an
    elapsed timer plus a moving average and ETA only for that deterministic
    loop.
    """

    class _Buffer:
        def __init__(self) -> None:
            self.parts: list[str] = []

        def write(self, value: str) -> None:
            self.parts.append(value)

        def flush(self) -> None:
            return None

        def isatty(self) -> bool:
            return False

        def getvalue(self) -> str:
            return "".join(self.parts)

    timeline = iter([0.0, 0.0, 5.0, 14.0, 26.0])
    buffer = _Buffer()
    renderer = translation_cli.TranslationCLIProgressRenderer(
        stream=buffer,
        clock=lambda: next(timeline),
    )

    renderer.stage(
        "Starting variant solo (1/2)...",
        stage_id="variant_start",
        variant="solo",
        variant_index=1,
        variant_total=2,
    )
    renderer.stage(
        "Analyzing token 1/3: ILS",
        stage_id="token_analysis",
        variant="solo",
        variant_index=1,
        variant_total=2,
        current=1,
        total=3,
    )
    renderer.stage(
        "Analyzing token 2/3: MICAOLZ",
        stage_id="token_analysis",
        current=2,
        total=3,
    )
    renderer.llm_status(
        {
            "label": "Rendering phrase translations and footnotes",
            "stage_id": "render_bundle",
            "state": "waiting for first token",
            "source": "remote",
            "attempt": 1,
            "max_attempts": 5,
            "elapsed_seconds": 12.0,
        }
    )

    rendered = buffer.getvalue()

    assert "Starting variant solo (1/2)... | solo 1/2 | elapsed 00:00" in rendered
    assert "Analyzing token 1/3: ILS | solo 1/2 | elapsed 00:00 | avg 0.0s/token | eta 00:00" in rendered
    assert "Analyzing token 2/3: MICAOLZ | solo 1/2 | elapsed 00:09 | avg 4.5s/token | eta 00:04" in rendered
    assert (
        "Rendering phrase translations and footnotes | waiting for first token | "
        "solo 1/2 | remote attempt 1/5 | elapsed 00:12"
    ) in rendered


def test_parse_phrase_lay_render_response_accepts_structured_footnotes() -> None:
    """Preserve structured lay footnotes when the renderer returns valid JSON.

    The final phrase report now depends on a token-aligned footnote payload in
    addition to the plain lay translation. This regression keeps the parser from
    discarding valid structured explanations when the LLM follows the new
    schema.
    """

    parse_payload = {
        "phrase": "ol sonf vorsg",
        "translation_skeleton": "I reign above",
        "token_choices": [
            {
                "token": "OL",
                "definition": "I",
                "raw_definition": "I",
                "analysis_type": "dictionary_exact",
                "role_hint": "noun",
            },
            {
                "token": "SONF",
                "definition": "rule",
                "raw_definition": "rule",
                "analysis_type": "compositional",
                "role_hint": "verb",
            },
            {
                "token": "VORSG",
                "definition": "above",
                "raw_definition": "above",
                "analysis_type": "compositional",
                "role_hint": "relational",
            },
        ],
        "relations": [],
        "score": 1.0,
    }

    parsed = _parse_phrase_lay_render_response(
        json.dumps(
            {
                "rendered_translation": "I rule above",
                "footnoted_translation": "I [^1] rule [^2] above [^3]",
                "translation_footnotes": [
                    {
                        "index": 1,
                        "source_token": "OL",
                        "rendered_text": "I",
                        "explanation": "OL contributes the first-person subject.",
                    },
                    {
                        "index": 2,
                        "source_token": "SONF",
                        "rendered_text": "rule",
                        "explanation": "SONF supplies the governing action.",
                    },
                    {
                        "index": 3,
                        "source_token": "VORSG",
                        "rendered_text": "above",
                        "explanation": "VORSG keeps the upward relational sense.",
                    },
                ],
                "confidence": 0.81,
                "reasoning": "Simplified the phrase while keeping the same parse.",
            }
        ),
        fallback="I reign above",
        parse_payload=parse_payload,
    )

    assert parsed["rendered_translation"] == "I rule above"
    assert parsed["footnoted_translation"] == "I [^1] rule [^2] above [^3]"
    assert parsed["translation_footnotes"][1]["rendered_text"] == "rule"
    assert parsed["translation_footnotes"][2]["explanation"] == (
        "VORSG keeps the upward relational sense."
    )


def test_parse_phrase_lay_render_response_rebuilds_missing_footnotes() -> None:
    """Fall back to deterministic token notes when structured footnotes are absent.

    The lay renderer may return valid JSON without the new footnote fields. The
    CLI still needs a stable closing section, so the parser must reconstruct the
    token-aligned output directly from the chosen parse in that case.
    """

    parse_payload = {
        "phrase": "mirc cicasb",
        "translation_skeleton": "to strike enemy",
        "token_choices": [
            {
                "token": "MIRC",
                "definition": "to strike",
                "raw_definition": "to strike",
                "analysis_type": "compositional",
                "role_hint": "verb",
            },
            {
                "token": "CICASB",
                "definition": "enemy",
                "raw_definition": "enemy",
                "analysis_type": "dictionary_exact",
                "role_hint": "noun",
            },
        ],
        "relations": [],
        "score": 1.0,
    }

    parsed = _parse_phrase_lay_render_response(
        json.dumps(
            {
                "rendered_translation": "hit the enemy",
                "confidence": 0.82,
                "reasoning": "Smoothed the phrase for a lay reader.",
            }
        ),
        fallback="to strike enemy",
        parse_payload=parse_payload,
    )

    assert parsed["rendered_translation"] == "hit the enemy"
    assert parsed["footnoted_translation"] == "strike [^1] enemy [^2]"
    assert parsed["translation_footnotes"][0]["source_token"] == "MIRC"
    assert "chosen parse" not in parsed["translation_footnotes"][0]["explanation"].lower()


def test_parse_phrase_lay_render_response_keeps_long_grammatical_sentence() -> None:
    """Preserve coherent lay prose even when it runs longer than twelve words.

    Long phrases can still yield good English sentences. The lay parser should
    not demote those sentences back into stripped footnote text just because
    they exceed a tiny word-count budget.
    """

    parse_payload = {
        "phrase": "ol sonf vorsg",
        "translation_skeleton": "I reign among",
        "token_choices": [
            {
                "token": "OL",
                "definition": "I",
                "raw_definition": "I",
                "analysis_type": "dictionary_exact",
                "role_hint": "pronoun",
            },
            {
                "token": "SONF",
                "definition": "to reign",
                "raw_definition": "to reign",
                "analysis_type": "compositional",
                "role_hint": "verb",
            },
            {
                "token": "VORSG",
                "definition": "among them",
                "raw_definition": "among them",
                "analysis_type": "compositional",
                "role_hint": "adverbial",
            },
        ],
        "relations": [],
        "score": 1.0,
    }

    parsed = _parse_phrase_lay_render_response(
        json.dumps(
            {
                "rendered_translation": (
                    "I rule among them, holding the middle place where their shared "
                    "order is kept together"
                ),
                "footnoted_translation": "I [^1] rule [^2] among them [^3]",
                "translation_footnotes": [
                    {
                        "index": 1,
                        "source_token": "OL",
                        "rendered_text": "I",
                        "explanation": "Keeps the first-person speaker.",
                    },
                    {
                        "index": 2,
                        "source_token": "SONF",
                        "rendered_text": "rule",
                        "explanation": "Keeps the governing sense.",
                    },
                    {
                        "index": 3,
                        "source_token": "VORSG",
                        "rendered_text": "among them",
                        "explanation": "Keeps the relational setting.",
                    },
                ],
                "confidence": 0.78,
                "reasoning": "Chooses one coherent lay reading.",
            }
        ),
        fallback="I reign among",
        parse_payload=parse_payload,
    )

    assert parsed["rendered_translation"] == (
        "I rule among them, holding the middle place where their shared order is kept together"
    )
    assert parsed["footnoted_translation"] == "I [^1] rule [^2] among them [^3]"


def test_parse_phrase_lay_render_response_compacts_overlong_lay_chunks() -> None:
    """Fall back to the deterministic skeleton for glossary-like lay dumps.

    The lay renderer should return actual sentence-level prose. When remote
    output drifts into a comma-heavy mini-glossary, the parser should keep the
    grounded footnotes but prefer the deterministic skeleton as the visible lay
    sentence instead of collapsing everything to token salad.
    """

    parse_payload = {
        "phrase": "gamph caf",
        "translation_skeleton": "that which is not to rule",
        "token_choices": [
            {
                "token": "GAMPH",
                "definition": "that which is not",
                "raw_definition": "that which is not",
                "analysis_type": "provisional",
                "role_hint": "modifier",
                "alternates": [],
            },
            {
                "token": "CAF",
                "definition": "to rule, as a law that rules the holy ones",
                "raw_definition": "to rule, as a law that rules the holy ones",
                "analysis_type": "compositional",
                "role_hint": "verb",
                "alternates": [],
            },
        ],
        "relations": [],
        "score": 1.0,
    }

    parsed = _parse_phrase_lay_render_response(
        json.dumps(
            {
                "rendered_translation": (
                    "That which is not, including absence, to rule, as a law "
                    "that rules the holy ones"
                ),
                "footnoted_translation": (
                    "That which is not, including absence [^1] to rule, as a law "
                    "that rules the holy ones [^2]"
                ),
                "translation_footnotes": [
                    {
                        "index": 1,
                        "source_token": "GAMPH",
                        "rendered_text": "That which is not, including absence",
                        "explanation": "Keeps the negating sense.",
                    },
                    {
                        "index": 2,
                        "source_token": "CAF",
                        "rendered_text": "to rule, as a law that rules the holy ones",
                        "explanation": "Keeps the governing sense.",
                    },
                ],
                "confidence": 0.67,
                "reasoning": "Compressed the phrase for a lay reader.",
            }
        ),
        fallback="that which is not to rule",
        parse_payload=parse_payload,
    )

    assert parsed["rendered_translation"] == "that which is not to rule"
    assert parsed["footnoted_translation"] == "not [^1] rule [^2]"
    assert parsed["translation_footnotes"][0]["rendered_text"] == "not"
    assert parsed["translation_footnotes"][1]["rendered_text"] == "rule"


def test_phrase_footnote_fallback_prefers_specific_supported_gloss_over_generic_core() -> None:
    """Keep richer token-level detail when the serialized payload already supports it.

    Phrase footnotes should not flatten a vivid supported gloss such as
    `ornaments of brightness` down to a weaker abstraction like `brightness`
    when the token record already carries the more specific phrasing.
    """

    parse_payload = {
        "phrase": "luciftian",
        "translation_skeleton": "brightness",
        "token_choices": [
            {
                "token": "LUCIFTIAN",
                "definition": "brightness, ornaments of brightness",
                "raw_definition": "brightness, ornaments of brightness",
                "semantic_core": ["brightness"],
                "analysis_type": "compositional",
                "role_hint": "noun",
                "alternates": [],
            }
        ],
        "relations": [],
        "score": 1.0,
    }

    _footnoted, notes = _build_phrase_footnote_fallback(parse_payload)

    assert notes[0]["rendered_text"] != "brightness"
    assert "ornaments of brightness" in notes[0]["rendered_text"]


def test_phrase_bundle_prompt_requests_grammatical_hypothetical_reading() -> None:
    """Spell out the new lay-render contract in the bundled prompt itself.

    The model quality here is prompt-sensitive. This regression locks in the
    requirement that bundle rendering aim for a plausible English reading and
    preserve semantically rich glosses instead of flattening them.
    """

    prompt = _build_phrase_bundle_prompt(
        {
            "phrase": "mad caf prac",
            "translation_skeleton": "holy rule abides",
            "token_choices": [],
            "relations": [],
            "score": 1.0,
        },
        {},
    )

    assert "rank-1 parse data only (`rank1_parse_payload`)" in prompt
    assert "contextual_parse_options" in prompt
    assert "contextual_selected_parse_rank" in prompt
    assert "must read like normal prose english" in prompt.lower()
    assert "helper/filler words" in prompt.lower()
    assert "ornaments of brightness" in prompt.lower()


def test_phrase_report_includes_technical_and_lay_translations() -> None:
    """Show both translation styles clearly in CLI text output."""
    report = translation_cli._format_phrase_report(
        {
            "phrase": "ol sonf vorsg",
            "variant": "solo",
            "strategy": "prefer-balance",
            "llm_enabled": False,
            "lay_translation_mode": "remote",
            "rendered_translation": "I reign among",
            "render_confidence": 0.72,
            "render_reasoning": "Algorithmic phrase rendering only.",
            "lay_translation": "I rule in the middle of them",
            "lay_confidence": 0.88,
            "lay_reasoning": "Simplified the phrasing for a modern reader.",
            "interpretive_translation": "I hold the center of their order.",
            "interpretive_confidence": 0.81,
            "interpretive_reasoning": "Pushes the line into a more expressive idiom.",
        }
    )

    assert "Technical translation: I reign among" in report
    assert "Lay translation: I rule in the middle of them" in report
    assert "Poetic translation: I hold the center of their order." in report
    assert "Constrained render enabled: False" in report
    assert "Lay translation mode: remote" in report


def test_phrase_report_appends_markdown_style_footnotes_last() -> None:
    """Print the new footnoted closing translation after all summary sections.

    The final phrase report should still show the existing technical and lay
    translations, but now end with a token-aligned markdown-style explanation
    block so readers can inspect how each source token contributed to the final
    wording.
    """

    report = translation_cli._format_phrase_report(
        {
            "phrase": "ol sonf vorsg",
            "variant": "solo",
            "strategy": "prefer-balance",
            "llm_enabled": False,
            "rendered_translation": "I reign above",
            "render_confidence": 0.72,
            "render_reasoning": "Algorithmic phrase rendering only.",
            "lay_translation": "I rule above",
            "lay_confidence": 0.88,
            "lay_reasoning": "Simplified the phrasing for a modern reader.",
            "footnoted_translation": "I [^1] rule [^2] above [^3]",
            "translation_footnotes": [
                {
                    "index": 1,
                    "source_token": "OL",
                    "rendered_text": "I",
                    "explanation": "OL supplies the first-person subject.",
                },
                {
                    "index": 2,
                    "source_token": "SONF",
                    "rendered_text": "rule",
                    "explanation": "SONF contributes the governing action.",
                },
                {
                    "index": 3,
                    "source_token": "VORSG",
                    "rendered_text": "above",
                    "explanation": "VORSG keeps the upward relational reading.",
                },
            ],
        }
    )

    assert "Final translation: I [^1] rule [^2] above [^3]" in report
    assert '[^1]: "OL" rendered as "I". OL supplies the first-person subject.' in report
    assert report.rfind("Final translation:") > report.rfind("Lay reasoning:")
    assert report.strip().endswith(
        '[^3]: "VORSG" rendered as "above". VORSG keeps the upward relational reading.'
    )


def test_phrase_report_verbose_includes_definition_trace_details() -> None:
    """Verbose phrase output should expose token-level evidence traces."""

    report = translation_cli._format_phrase_report(
        {
            "phrase": "bliors caosgo",
            "variant": "solo",
            "strategy": "prefer-balance",
            "llm_enabled": False,
            "token_analyses": [
                {
                    "token": "bliors",
                    "candidates": [
                        {
                            "rank": 1,
                            "analysis_type": "compositional",
                            "role_hint": "noun",
                            "definition": "comfort",
                            "morphs": ["BLI", "ORS"],
                            "morph_sources": [
                                {
                                    "morph": "BLI",
                                    "provenance": "cluster",
                                    "definition": "comfort",
                                    "source_cluster_id": 3069,
                                    "source_variant": "solo",
                                    "source_run_id": "run-1",
                                    "selected_quality": 0.92,
                                },
                                {
                                    "morph": "ORS",
                                    "provenance": "cluster",
                                    "definition": "solace",
                                    "source_cluster_id": 3072,
                                    "source_variant": "solo",
                                    "source_run_id": "run-1",
                                    "selected_quality": 0.81,
                                },
                            ],
                            "chosen_in_parse": True,
                            "definition_trace": {
                                "surface_gloss": "comfort",
                                "surface_gloss_strategy": "semantic_core",
                                "raw_selected_definition": (
                                    "BLI encodes the state or provision of comfort as solace."
                                ),
                                "selected_semantic_core": ["comfort", "solace"],
                                "selected_negative_contrast": ["darkness"],
                                "selected_source": "cluster",
                                "selected_source_detail": {
                                    "source_cluster_id": 3069,
                                    "source_variant": "solo",
                                    "source_run_id": "run-1",
                                },
                                "runner_ups": [
                                    {
                                        "definition": "state",
                                        "source": "attested",
                                        "quality": 0.20,
                                        "source_cluster_id": 3070,
                                    }
                                ],
                                "suppressed": [
                                    "Blind mode suppressed dictionary-backed definition candidates for BLIORS."
                                ],
                                "negative_contrast_penalties": ["darkness"],
                                "meta_linguistic_rejections": [
                                    "A root denoting comfort as solace."
                                ],
                                "selection_reason": (
                                    "Selected cluster-backed evidence survived for this token. "
                                    "Candidate score 12.00 beat runner-up 8.00."
                                ),
                            },
                        }
                    ],
                }
            ],
        },
        verbose=True,
    )

    assert "definition=comfort [chosen parse]" in report
    assert "Selected source: cluster (cluster #3069; variant=solo; run=run-1)" in report
    assert "Surface gloss: comfort (semantic_core)" in report
    assert "Raw selected definition:" in report
    normalized_report = " ".join(report.split())
    assert "BLI encodes the state or provision of comfort as solace." in normalized_report
    assert "Semantic core: comfort; solace" in report
    assert "Negative contrast: darkness" in report
    assert "Runner-ups: state (attested; cluster #3070, q=0.20)" in report
    assert "Suppressed: Blind mode suppressed dictionary-backed definition" in report
    assert "Negative-contrast penalties: darkness" in report
    assert "Meta-linguistic rejections: A root denoting comfort as solace." in report
    assert "BLIORS" in report
    assert "Decomposition: BLI + ORS" in report
    assert "Morph sources:" in report
    assert "BLI (cluster; cluster #3069; variant=solo; run=run-1; q=0.92): comfort" in report
    assert "ORS (cluster; cluster #3072; variant=solo; run=run-1; q=0.81): solace" in report
    assert "Why this won: Selected cluster-backed evidence survived for this token." in report


def test_word_report_verbose_includes_meaning_cluster_provenance() -> None:
    """Verbose word output should show which cluster supplied each morph gloss."""

    report = translation_cli._format_text_report(
        {
            "word": "GOHO",
            "variant": "debate",
            "strategy": "prefer-balance",
            "evidence_mode": "all",
            "weighting_enabled": True,
            "dictionary_enabled": False,
            "llm_enabled": False,
            "llm_mode": None,
            "evidence": {
                "direct_clusters": 2,
                "residual_semantics": 0,
                "morph_hypotheses": 0,
                "attested_definitions": 0,
                "dictionary_morphs": 0,
            },
            "senses": [
                {
                    "rank": 1,
                    "morphs": ["GO", "HO"],
                    "analysis_type": "compositional",
                    "score": 2.07,
                    "breakdown": {"coverage_ratio": 1.0, "residual_ratio": 0.0},
                    "meanings": [
                        {
                            "morph": "GO",
                            "provenance": "cluster",
                            "definition": "authoritative vocal utterance",
                            "source_cluster_id": 3050,
                            "source_variant": "debate",
                            "source_run_id": "run-a",
                            "source_cluster_index": 0,
                        },
                        {
                            "morph": "HO",
                            "provenance": "cluster",
                            "definition": "sacred authority",
                            "source_cluster_id": 3069,
                            "source_variant": "debate",
                            "source_run_id": "run-a",
                            "source_cluster_index": 1,
                            "definition_trace": {
                                "selected_source": "cluster",
                                "selected_source_detail": {
                                    "source_cluster_id": 3069,
                                    "source_variant": "debate",
                                    "source_run_id": "run-a",
                                    "source_cluster_index": 1,
                                },
                                "selected_quality": 0.96,
                                "selected_semantic_core": ["sacred authority"],
                                "selected_negative_contrast": ["lamentation"],
                                "runner_ups": [
                                    {
                                        "definition": "commanding voice",
                                        "source": "cluster",
                                        "source_cluster_id": 3071,
                                        "quality": 0.44,
                                    }
                                ],
                            },
                        },
                    ],
                }
            ],
        },
        verbose=True,
    )

    assert "GO (cluster; cluster #3050; variant=debate; run=run-a;" in report
    assert "HO (cluster; cluster #3069; variant=debate; run=run-a;" in report
    assert "Selected definition: source=cluster; cluster #3069;" in report
    assert "Semantic core: sacred authority" in report
    assert "Negative contrast: lamentation" in report
    assert "Definition runner-ups: commanding voice (cluster, cluster #3071, q=0.44)" in report


def test_phrase_report_verbose_includes_bundle_and_blind_rescue_details() -> None:
    """Show bundle selection and blind rescue notes in verbose phrase output."""

    report = translation_cli._format_phrase_report(
        {
            "phrase": "zilna",
            "variant": "solo",
            "strategy": "prefer-balance",
            "llm_enabled": False,
            "token_analyses": [
                {
                    "token": "zilna",
                    "candidates": [
                        {
                            "rank": 1,
                            "analysis_type": "provisional",
                            "role_hint": "relational",
                            "definition": "within itself",
                            "chosen_in_parse": True,
                            "definition_trace": {
                                "surface_gloss": "within itself",
                                "surface_gloss_strategy": "whole_word",
                                "raw_selected_definition": "within itself",
                                "selected_semantic_core": [],
                                "selected_negative_contrast": [],
                                "selected_source": "attested",
                                "bundle_surface_candidates": ["within itself"],
                                "bundle_selection_reason": (
                                    "Ordered bundle normalized 1 morph reading(s) into the function gloss "
                                    "\"within itself\"."
                                ),
                                "blind_mode_rescue_note": (
                                    "Blind mode whole-word rescue activated because no usable "
                                    "decomposition-level lexical bundle survived."
                                ),
                                "runner_ups": [],
                                "suppressed": [],
                                "negative_contrast_penalties": [],
                                "meta_linguistic_rejections": [],
                                "selection_reason": "Selected attested-backed evidence survived for this token.",
                            },
                        }
                    ],
                }
            ],
        },
        verbose=True,
    )

    assert "Bundle surface candidates: within itself" in report
    assert "Bundle selection: Ordered bundle normalized 1 morph reading(s)" in report
    assert "Blind-mode rescue: Blind mode whole-word rescue activated" in report


def test_translate_phrase_cli_emits_progress_updates_to_stderr(
    capsys,
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Expose deterministic phrase-stage progress lines during CLI translation.

    Phrase translation can take noticeable time even without LLM rendering
    because token analysis and parse search still run. This regression proves
    the CLI now tells the user where it is in that longer workflow.
    """

    word_service = FakeWordService(
        results_by_word={
            "MIRC": _word_result(
                "MIRC",
                _word_candidate(
                    "to strike",
                    analysis_type="compositional",
                    score=9.5,
                    confidence=0.7,
                    morphs=["MIRC"],
                ),
            ),
            "CICASB": _word_result(
                "CICASB",
                _word_candidate(
                    "enemy",
                    analysis_type="dictionary_exact",
                    score=10.0,
                    confidence=0.8,
                    morphs=["CICASB"],
                ),
            ),
        },
        dictionary={
            "mirc": {"canonical": "MIRC", "pos": "verb"},
            "cicasb": {"canonical": "CICASB", "pos": "noun"},
        },
    )
    memory = TranslationMemoryRepository(tmp_path / "phrase-progress.sqlite3")

    def _unexpected_phrase_renderer(*args, **kwargs) -> PhraseRenderResult:
        raise AssertionError("Phrase renderers should not run when --no-llm is used.")

    def _unexpected_bundle_renderer(*args, **kwargs) -> PhraseRenderBundleResult:
        raise AssertionError("Bundled phrase renderer should not run when --no-llm is used.")

    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
        llm_renderer=_unexpected_phrase_renderer,
        lay_renderer=_unexpected_phrase_renderer,
        bundle_renderer=_unexpected_bundle_renderer,
    )

    monkeypatch.setattr(
        translation_cli.PhraseTranslationService,
        "from_config",
        classmethod(lambda cls, **_kwargs: service),
    )
    monkeypatch.setattr(translation_cli, "_missing_db_paths", lambda _variants: [])
    monkeypatch.setattr(translation_cli, "_configure_llm_env", lambda _mode: None)

    args = translation_cli.build_parser().parse_args(
        ["translate-phrase", "mirc cicasb", "--no-llm"]
    )

    exit_code = translation_cli.translate_phrase_from_args(args)
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Translating phrase for variant solo..." in captured.err
    assert "Preparing phrase translation..." in captured.err
    assert "Analyzing token 1/2: MIRC" in captured.err
    assert "Building and scoring parse candidates..." in captured.err
    assert "Rendering lay translation and footnotes..." not in captured.err
    assert "Done." in captured.err


def test_configure_llm_env_local_syncs_and_reloads(monkeypatch) -> None:
    """Auto-sync local model ids every time local LLM env is configured.

    Local phrase/word translation now depends on a best-effort sync pass that
    refreshes `LOCAL_MODEL_NAME` from LM Studio before requests are issued.
    """
    dotenv_calls: list[tuple[str, bool]] = []
    sync_calls: list[dict[str, object]] = []

    monkeypatch.setattr(
        translation_cli,
        "find_dotenv",
        lambda name: "/tmp/.env_local" if name == ".env_local" else "",
    )
    monkeypatch.setattr(
        translation_cli,
        "load_dotenv",
        lambda path, override=True: dotenv_calls.append((str(path), bool(override))) or True,
    )
    monkeypatch.setattr(
        translation_cli,
        "sync_local_model_name",
        lambda **kwargs: sync_calls.append(kwargs) or {"ok": True, "updated": True},
    )

    translation_cli._configure_llm_env("local")

    assert sync_calls == [{"env_path": "/tmp/.env_local"}]
    assert dotenv_calls == [
        ("/tmp/.env_local", True),
        ("/tmp/.env_local", True),
    ]


def test_configure_llm_env_remote_syncs_only_when_env_local_exists(monkeypatch) -> None:
    """Sync local fallback model only when remote mode can see `.env_local`.

    Remote mode still loads `.env_local` to support local fallback after remote
    failures; this regression locks the new sync hook to that same condition.
    """
    dotenv_calls: list[tuple[str, bool]] = []
    sync_calls: list[dict[str, object]] = []

    monkeypatch.setattr(
        translation_cli,
        "find_dotenv",
        lambda name: {
            ".env_remote": "/tmp/.env_remote",
            ".env_local": "/tmp/.env_local",
        }.get(name, ""),
    )
    monkeypatch.setattr(
        translation_cli,
        "load_dotenv",
        lambda path, override=True: dotenv_calls.append((str(path), bool(override))) or True,
    )
    monkeypatch.setattr(
        translation_cli,
        "sync_local_model_name",
        lambda **kwargs: sync_calls.append(kwargs) or {"ok": True, "updated": False},
    )

    translation_cli._configure_llm_env("remote")

    assert sync_calls == [{"env_path": "/tmp/.env_local"}]
    assert dotenv_calls == [
        ("/tmp/.env_remote", True),
        ("/tmp/.env_local", True),
        ("/tmp/.env_local", True),
    ]

    sync_calls.clear()
    dotenv_calls.clear()
    monkeypatch.setattr(
        translation_cli,
        "find_dotenv",
        lambda name: "/tmp/.env_remote" if name == ".env_remote" else "",
    )

    translation_cli._configure_llm_env("remote")

    assert sync_calls == []
    assert dotenv_calls == [
        ("/tmp/.env_remote", True),
    ]


def test_translate_word_cli_emits_progress_updates_to_stderr(capsys, monkeypatch) -> None:
    """Expose word-translation progress in no-LLM mode for long deterministic work.

    Users previously only saw spinner-style progress for phrase translation. This
    regression ensures the single-word CLI now emits the same stage boundaries in
    no-LLM mode so the command no longer looks frozen while it runs.
    """

    class _FakeWordService:
        def __enter__(self) -> "_FakeWordService":
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def translate_word(self, word: str, **kwargs) -> dict[str, object]:
            result = {
                **_word_result(
                    word.upper(),
                    _word_candidate(
                        "I",
                        analysis_type="dictionary_exact",
                        score=1.0,
                        confidence=1.0,
                        morphs=[word.upper()],
                    ),
                ),
                "variants_queried": [kwargs["variants"][0]],
            }
            result["evidence"] = {"attested_definitions": 1}
            return result

    monkeypatch.setattr(
        translation_cli.SingleWordTranslationService,
        "from_config",
        classmethod(lambda cls, **_kwargs: _FakeWordService()),
    )
    monkeypatch.setattr(translation_cli, "_missing_db_paths", lambda _variants: [])
    monkeypatch.setattr(translation_cli, "_configure_llm_env", lambda _mode: None)

    args = translation_cli.build_parser().parse_args(
        ["translate-word", "ol", "--variant", "solo", "--no-llm"]
    )

    exit_code = translation_cli.translate_word_from_args(args)
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Starting variant solo (1/1)..." in captured.err
    assert "Translating word OL for variant solo..." in captured.err
    assert "Completed variant solo (1/1)." in captured.err
    assert "Done." in captured.err
    assert "Preparing LLM synthesis..." not in captured.err


def test_translate_word_cli_reports_variant_boundaries_once(capsys, monkeypatch) -> None:
    """Show explicit variant boundaries for default dual-variant word translation.

    `translate-word` runs both insight variants by default. This keeps that loop
    visibly structured and ensures a single final completion line is emitted
    after both variants finish in no-LLM mode.
    """

    class _FakeWordService:
        def __enter__(self) -> "_FakeWordService":
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def translate_word(self, word: str, **kwargs) -> dict[str, object]:
            variant = kwargs["variants"][0]
            result = {
                **_word_result(
                    word.upper(),
                    _word_candidate(
                        f"{variant} gloss",
                        analysis_type="dictionary_exact",
                        score=1.0,
                        confidence=1.0,
                        morphs=[word.upper()],
                    ),
                ),
                "variants_queried": [variant],
            }
            result["evidence"] = {"attested_definitions": 1}
            return result

    monkeypatch.setattr(
        translation_cli.SingleWordTranslationService,
        "from_config",
        classmethod(lambda cls, **_kwargs: _FakeWordService()),
    )
    monkeypatch.setattr(translation_cli, "_missing_db_paths", lambda _variants: [])
    monkeypatch.setattr(translation_cli, "_configure_llm_env", lambda _mode: None)

    args = translation_cli.build_parser().parse_args(
        ["translate-word", "ol", "--no-llm"]
    )

    exit_code = translation_cli.translate_word_from_args(args)
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Running 2 translation variants: solo, debate" in captured.err
    assert "Starting variant solo (1/2)..." in captured.err
    assert "Translating word OL for variant solo..." in captured.err
    assert "Completed variant solo (1/2)." in captured.err
    assert "Starting variant debate (2/2)..." in captured.err
    assert "Completed variant debate (2/2)." in captured.err
    assert captured.err.count("Done.") == 1


def test_translate_phrase_cli_reports_variant_boundaries_once(
    capsys,
    monkeypatch,
) -> None:
    """Explain the built-in solo/debate loop instead of looking like a rerun.

    `translate-phrase` defaults to running both insight variants. The CLI should
    announce those boundaries explicitly and emit a single final completion line
    so the second pass does not look like the command restarted from scratch.
    """

    class _FakePhraseService:
        def __enter__(self) -> "_FakePhraseService":
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def translate_phrase(self, phrase: str, **kwargs) -> dict[str, object]:
            reporter = kwargs.get("progress_reporter")
            if reporter is not None:
                reporter.stage(f"Preparing phrase translation for {phrase.upper()}...")
            return {
                "phrase": phrase.upper(),
                "variant": kwargs["variants"][0],
                "strategy": kwargs["strategy"],
                "llm_enabled": kwargs["llm"],
                "rendered_translation": "technical",
                "render_confidence": 0.5,
                "render_reasoning": "stub",
                "lay_translation": "plain",
                "lay_confidence": 0.5,
                "lay_reasoning": "stub",
                "chosen_parse": {"score": 1.0},
                "translation_footnotes": [],
                "footnoted_translation": "",
            }

    monkeypatch.setattr(
        translation_cli.PhraseTranslationService,
        "from_config",
        classmethod(lambda cls, **_kwargs: _FakePhraseService()),
    )
    monkeypatch.setattr(translation_cli, "_missing_db_paths", lambda _variants: [])
    monkeypatch.setattr(translation_cli, "_configure_llm_env", lambda _mode: None)

    args = translation_cli.build_parser().parse_args(
        ["translate-phrase", "ol sonf", "--no-llm"]
    )

    exit_code = translation_cli.translate_phrase_from_args(args)
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Running 2 translation variants: solo, debate" in captured.err
    assert "Starting variant solo (1/2)..." in captured.err
    assert "Translating phrase for variant solo..." in captured.err
    assert "Completed variant solo (1/2)." in captured.err
    assert "Starting variant debate (2/2)..." in captured.err
    assert "Completed variant debate (2/2)." in captured.err
    assert captured.err.count("Done.") == 1


def test_phrase_renderers_report_wait_and_validation_steps(monkeypatch) -> None:
    """Expose extra detail during the long technical and lay render phases.

    The phrase service now surfaces coarse stage boundaries, but the slow part
    is often the remote render itself. These regressions prove the renderers now
    announce the wait-for-model and validation sub-steps that happen inside
    those longer phases.
    """

    class _FakeTool:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def _run(self, *args, **kwargs) -> dict[str, str]:
            return {
                "response_text": json.dumps(
                    {
                        "rendered_translation": "holy rule",
                        "footnoted_translation": "holy [^1] rule [^2]",
                        "translation_footnotes": [
                            {
                                "index": 1,
                                "source_token": "MAD",
                                "rendered_text": "holy",
                                "explanation": "Sacred sense.",
                            },
                            {
                                "index": 2,
                                "source_token": "CAF",
                                "rendered_text": "rule",
                                "explanation": "Governing sense.",
                            },
                        ],
                        "confidence": 0.74,
                        "reasoning": "Compact everyday phrasing.",
                    }
                )
            }

    class _StageReporter:
        def __init__(self) -> None:
            self.messages: list[str] = []

        def stage(self, message: str) -> None:
            self.messages.append(message)

    monkeypatch.setattr("translation.llm_synthesis.QueryModelTool", _FakeTool)
    parse_payload = {
        "phrase": "mad caf",
        "translation_skeleton": "holy rule",
        "token_choices": [
            {
                "token": "MAD",
                "definition": "holy",
                "raw_definition": "holy",
                "analysis_type": "dictionary_exact",
                "role_hint": "modifier",
                "alternates": [],
            },
            {
                "token": "CAF",
                "definition": "to rule",
                "raw_definition": "to rule",
                "analysis_type": "compositional",
                "role_hint": "verb",
                "alternates": [],
            },
        ],
        "relations": [],
        "score": 1.0,
    }

    technical_reporter = _StageReporter()
    render_phrase_translation(
        parse_payload,
        {
            "use_remote": True,
            "progress_reporter": technical_reporter,
            "progress_label": "Rendering technical translation",
        },
    )

    lay_reporter = _StageReporter()
    render_phrase_lay_translation(
        parse_payload,
        {
            "use_remote": True,
            "progress_reporter": lay_reporter,
            "progress_label": "Rendering lay translation and footnotes",
        },
    )

    assert technical_reporter.messages == [
        "Rendering technical translation... waiting for remote model response",
        "Rendering technical translation... validating renderer response",
    ]
    assert lay_reporter.messages == [
        "Rendering lay translation and footnotes... waiting for remote model response",
        "Rendering lay translation and footnotes... validating renderer response",
    ]


def test_render_phrase_bundle_returns_both_outputs_from_one_model_call(monkeypatch) -> None:
    """Bundle technical and lay phrase rendering into one remote request.

    The phrase CLI used to spend two model calls per variant just to get the
    technical and lay views of the same chosen parse. This regression keeps the
    new bundled renderer honest by proving it can return both outputs, plus the
    final footnote block, from a single tool invocation.
    """

    calls: list[dict[str, object]] = []
    init_kwargs: list[dict[str, object]] = []

    class _FakeTool:
        def __init__(self, *args, **kwargs) -> None:
            init_kwargs.append(dict(kwargs))

        def attach_logging(self, db, run_id) -> None:
            calls.append({"db": db, "run_id": run_id, "attached": True})

        def _run(self, *args, **kwargs) -> dict[str, str]:
            calls.append({"progress_callback": kwargs.get("progress_callback")})
            return {
                "response_text": json.dumps(
                    {
                        "lay_translation": "holy rule endures",
                        "lay_confidence": 0.72,
                        "lay_reasoning": "Compact everyday phrasing.",
                        "poetic_translation": "the sacred law holds firm",
                        "poetic_confidence": 0.8,
                        "poetic_reasoning": "More expressive paraphrase.",
                        "footnoted_translation": "holy [^1] rule [^2] endures [^3]",
                        "translation_footnotes": [
                            {
                                "index": 1,
                                "source_token": "MAD",
                                "rendered_text": "holy",
                                "explanation": "Sacred sense.",
                            },
                            {
                                "index": 2,
                                "source_token": "CAF",
                                "rendered_text": "rule",
                                "explanation": "Governing sense.",
                            },
                            {
                                "index": 3,
                                "source_token": "PRAC",
                                "rendered_text": "endures",
                                "explanation": "Abiding sense.",
                            },
                        ],
                    }
                )
            }

    monkeypatch.setattr("translation.llm_synthesis.QueryModelTool", _FakeTool)
    parse_payload = {
        "phrase": "mad caf prac",
        "translation_skeleton": "holy rule abides",
        "token_choices": [
            {
                "token": "MAD",
                "definition": "holy",
                "raw_definition": "holy",
                "analysis_type": "dictionary_exact",
                "role_hint": "modifier",
                "alternates": [],
            },
            {
                "token": "CAF",
                "definition": "to rule",
                "raw_definition": "to rule",
                "analysis_type": "compositional",
                "role_hint": "verb",
                "alternates": [],
            },
            {
                "token": "PRAC",
                "definition": "to abide",
                "raw_definition": "to abide",
                "analysis_type": "compositional",
                "role_hint": "verb",
                "alternates": [],
            },
        ],
        "relations": [],
        "score": 1.0,
    }

    bundled = render_phrase_bundle(
        parse_payload,
        {
            "use_remote": True,
            "progress_label": "Rendering phrase translations and footnotes",
            "llm_query_db": object(),
            "llm_query_run_id": "run-123",
        },
    )

    assert bundled.technical_translation == "holy rule abides"
    assert bundled.technical_reasoning == "Technical translation kept deterministic from the chosen parse."
    assert bundled.lay_translation == "holy rule endures"
    assert bundled.poetic_translation == "the sacred law holds firm"
    assert bundled.interpretive_translation == "the sacred law holds firm"
    assert bundled.footnoted_translation == "holy [^1] rule [^2] endures [^3]"
    assert len(calls) == 2
    assert calls[0]["attached"] is True
    assert callable(calls[1]["progress_callback"])
    assert init_kwargs[0]["remote_attempts"] == 2
    assert init_kwargs[0]["read_timeout_seconds"] == 300.0
    assert init_kwargs[0]["local_fallback_enabled"] is False
    assert init_kwargs[0]["stream_response"] is False


def test_phrase_render_payload_compacts_heavy_root_group_context() -> None:
    """Phrase LLM payloads should not dump full root-group diagnostics."""

    heavy_text = "x" * 5000
    candidate = PhraseTokenCandidate(
        token="MAD",
        rank=1,
        analysis_type="compositional",
        definition="holy",
        raw_definition="holy",
        alternates=["sacred", "blessed", "pure", "extra"],
        confidence=0.8,
        score=1.0,
        role_hint="modifier",
        translation_gloss="holy",
        definition_trace={
            "selected_semantic_core": ["sacred", "set apart", "bright", "clean", "lawful", "overflow"],
            "selected_negative_contrast": ["profane", "common", "dark", "excess"],
        },
        morphs=["MAD"],
        root_group_alignments=[
            {
                "root": "MAD",
                "summary": heavy_text,
                "packets": [{"raw": heavy_text}],
            },
            {"root": "M", "definition": "measure", "details": heavy_text},
            {"root": "AD", "definition": "excess"},
        ],
    )
    parse = PhraseParseCandidate(
        rank=1,
        score=1.0,
        token_choices=[candidate],
        translation_skeleton="holy",
    )

    payload = PhraseTranslationService._phrase_bundle_payload(
        "mad",
        parse,
        parse_candidates=[parse],
    )
    choice = payload["token_choices"][0]

    assert "packets" not in choice["root_group_alignments"][0]
    assert len(choice["root_group_alignments"]) == 2
    assert len(choice["root_group_alignments"][0]["summary"]) <= 160
    assert len(choice["semantic_core"]) == 5
    assert "morph_sources" not in choice
def test_parse_phrase_bundle_response_allows_poetic_copy_of_technical() -> None:
    """Allow the poetic line to stay close when the sentence is already coherent.

    The redesigned poetic track is free to diverge, but it is not required to
    invent a second phrasing when the grounded or technical line already reads
    well. The parser should therefore preserve a valid poetic line even when it
    matches the technical sentence exactly.
    """

    rank1_payload = {
        "phrase": "mad caf prac",
        "translation_skeleton": "holy rule abides",
        "token_choices": [
            {
                "token": "MAD",
                "definition": "holy",
                "raw_definition": "holy",
                "analysis_type": "dictionary_exact",
                "role_hint": "modifier",
                "alternates": [],
            },
            {
                "token": "CAF",
                "definition": "to rule",
                "raw_definition": "to rule",
                "analysis_type": "compositional",
                "role_hint": "verb",
                "alternates": [],
            },
            {
                "token": "PRAC",
                "definition": "to abide",
                "raw_definition": "to abide",
                "analysis_type": "compositional",
                "role_hint": "verb",
                "alternates": [],
            },
        ],
        "relations": [],
        "score": 1.0,
    }
    parse_payload = {
        **rank1_payload,
        "rank1_parse_payload": rank1_payload,
        "contextual_parse_options": [
            {"parse_rank": 1, **rank1_payload},
            {
                "parse_rank": 2,
                "phrase": "mad caf prac",
                "translation_skeleton": "sacred ordinance endures",
                "token_choices": [
                    {
                        "token": "MAD",
                        "definition": "sacred",
                        "raw_definition": "sacred",
                        "analysis_type": "dictionary_exact",
                        "role_hint": "modifier",
                        "alternates": [],
                    },
                    {
                        "token": "CAF",
                        "definition": "ordinance",
                        "raw_definition": "ordinance",
                        "analysis_type": "compositional",
                        "role_hint": "noun",
                        "alternates": [],
                    },
                    {
                        "token": "PRAC",
                        "definition": "endures",
                        "raw_definition": "endures",
                        "analysis_type": "compositional",
                        "role_hint": "verb",
                        "alternates": [],
                    },
                ],
                "relations": [],
                "score": 0.95,
            },
        ],
    }

    parsed = _parse_phrase_bundle_response(
        json.dumps(
            {
                "lay_translation": "the holy law still stands",
                "lay_confidence": 0.74,
                "lay_reasoning": "Keeps a grounded English reading.",
                "interpretive_translation": "holy rule abides",
                "interpretive_confidence": 0.71,
                "interpretive_reasoning": "Copied the technical skeleton.",
                "footnoted_translation": "holy [^1] law [^2] still stands [^3]",
                "translation_footnotes": [
                    {
                        "index": 1,
                        "source_token": "MAD",
                        "rendered_text": "holy",
                        "explanation": "Sacred quality.",
                    },
                    {
                        "index": 2,
                        "source_token": "CAF",
                        "rendered_text": "law",
                        "explanation": "Grounded governing sense.",
                    },
                    {
                        "index": 3,
                        "source_token": "PRAC",
                        "rendered_text": "still stands",
                        "explanation": "Abiding sense in plain English.",
                    },
                ],
            }
        ),
        fallback="holy rule abides",
        parse_payload=parse_payload,
    )

    assert parsed["lay_translation"] == "the holy law still stands"
    assert parsed["poetic_translation"] == "holy rule abides"
    assert parsed["interpretive_translation"] == "holy rule abides"
    assert parsed["contextual_selected_parse_rank"] == 1
    assert parsed["contextual_lay_translation"] == "the holy law still stands"
    assert parsed["contextual_poetic_translation"] == "holy rule abides"


def test_parse_phrase_bundle_response_replaces_raw_token_placeholders() -> None:
    """Strip raw `[TOKEN]` placeholders back to grounded glosses.

    Even if the remote renderer misbehaves and echoes source tokens in bracket
    form, the phrase parser should replace them with the best grounded glosses
    already present in the parse payload before the CLI prints the line.
    """

    rank1_payload = {
        "phrase": "vansax naz",
        "translation_skeleton": "circle of stars and rectangular prism",
        "token_choices": [
            {
                "token": "VANSAX",
                "definition": "power",
                "dictionary_rescue_gloss": "circle of stars",
                "alternates": ["circle of stars"],
                "analysis_type": "compositional",
                "role_hint": "noun",
            },
            {
                "token": "NAZ",
                "definition": "shape",
                "dictionary_rescue_gloss": "rectangular prism",
                "alternates": ["rectangular prism"],
                "analysis_type": "compositional",
                "role_hint": "noun",
            },
        ],
        "relations": [],
        "score": 1.0,
    }
    parse_payload = {
        **rank1_payload,
        "rank1_parse_payload": rank1_payload,
        "contextual_parse_options": [{"parse_rank": 1, **rank1_payload}],
    }

    parsed = _parse_phrase_bundle_response(
        json.dumps(
            {
                "lay_translation": "In [VANSAX] and in [NAZ].",
                "lay_confidence": 0.8,
                "lay_reasoning": "Remote renderer left raw tokens in place.",
                "interpretive_translation": "Within [VANSAX] and [NAZ], the image abides.",
                "interpretive_confidence": 0.77,
                "interpretive_reasoning": "Remote renderer left raw tokens in place.",
                "footnoted_translation": "circle of stars [^1] rectangular prism [^2]",
                "translation_footnotes": [
                    {
                        "index": 1,
                        "source_token": "VANSAX",
                        "rendered_text": "circle of stars",
                        "explanation": "Exact dictionary rescue keeps the stellar sense.",
                    },
                    {
                        "index": 2,
                        "source_token": "NAZ",
                        "rendered_text": "rectangular prism",
                        "explanation": "Exact dictionary rescue keeps the geometric sense.",
                    },
                ],
            }
        ),
        fallback="circle of stars and rectangular prism",
        parse_payload=parse_payload,
    )

    assert "[VANSAX]" not in parsed["lay_translation"]
    assert "[NAZ]" not in parsed["lay_translation"]
    assert "circle of stars" in parsed["lay_translation"]
    assert "rectangular prism" in parsed["lay_translation"]
    assert "[VANSAX]" not in parsed["interpretive_translation"]
    assert "[NAZ]" not in parsed["interpretive_translation"]


def test_parse_phrase_bundle_response_selects_contextual_parse_rank_and_fallbacks() -> None:
    """Parse contextual fields and keep rank-1 fallback when contextual fields are missing."""

    rank1_payload = {
        "phrase": "mad caf",
        "translation_skeleton": "holy law",
        "token_choices": [
            {
                "token": "MAD",
                "definition": "holy",
                "raw_definition": "holy",
                "analysis_type": "dictionary_exact",
                "role_hint": "modifier",
                "alternates": [],
            },
            {
                "token": "CAF",
                "definition": "law",
                "raw_definition": "law",
                "analysis_type": "compositional",
                "role_hint": "noun",
                "alternates": [],
            },
        ],
        "relations": [],
        "score": 1.0,
    }
    rank2_payload = {
        "phrase": "mad caf",
        "translation_skeleton": "sacred ordinance",
        "token_choices": [
            {
                "token": "MAD",
                "definition": "sacred",
                "raw_definition": "sacred",
                "analysis_type": "dictionary_exact",
                "role_hint": "modifier",
                "alternates": [],
            },
            {
                "token": "CAF",
                "definition": "ordinance",
                "raw_definition": "ordinance",
                "analysis_type": "compositional",
                "role_hint": "noun",
                "alternates": [],
            },
        ],
        "relations": [],
        "score": 0.98,
    }
    parse_payload = {
        **rank1_payload,
        "rank1_parse_payload": rank1_payload,
        "contextual_parse_options": [
            {"parse_rank": 1, **rank1_payload},
            {"parse_rank": 2, **rank2_payload},
        ],
    }

    contextual = _parse_phrase_bundle_response(
        json.dumps(
            {
                "lay_translation": "the holy law",
                "lay_confidence": 0.72,
                "lay_reasoning": "Rank-1 prose.",
                "poetic_translation": "the holy law stands",
                "poetic_confidence": 0.79,
                "poetic_reasoning": "Rank-1 poetic prose.",
                "contextual_selected_parse_rank": 2,
                "contextual_lay_translation": "the [CAF] remains",
                "contextual_lay_confidence": 0.76,
                "contextual_lay_reasoning": "Rank 2 fits nearby phrasing.",
                "contextual_poetic_translation": "the [CAF] endures in sacred force",
                "contextual_poetic_confidence": 0.83,
                "contextual_poetic_reasoning": "Rank 2 keeps coherence and tone.",
                "footnoted_translation": "holy [^1] law [^2]",
                "translation_footnotes": [
                    {
                        "index": 1,
                        "source_token": "MAD",
                        "rendered_text": "holy",
                        "explanation": "Rank-1 sacred sense.",
                    },
                    {
                        "index": 2,
                        "source_token": "CAF",
                        "rendered_text": "law",
                        "explanation": "Rank-1 governing sense.",
                    },
                ],
            }
        ),
        fallback="holy law",
        parse_payload=parse_payload,
    )

    assert contextual["contextual_selected_parse_rank"] == 2
    assert "ordinance" in contextual["contextual_lay_translation"]
    assert "ordinance" in contextual["contextual_poetic_translation"]
    assert contextual["translation_footnotes"][1]["rendered_text"] == "law"

    fallback = _parse_phrase_bundle_response(
        json.dumps(
            {
                "lay_translation": "the holy law",
                "lay_confidence": 0.72,
                "lay_reasoning": "Rank-1 prose.",
                "poetic_translation": "the holy law stands",
                "poetic_confidence": 0.79,
                "poetic_reasoning": "Rank-1 poetic prose.",
                "contextual_selected_parse_rank": 9,
                "footnoted_translation": "holy [^1] law [^2]",
                "translation_footnotes": [
                    {
                        "index": 1,
                        "source_token": "MAD",
                        "rendered_text": "holy",
                        "explanation": "Rank-1 sacred sense.",
                    },
                    {
                        "index": 2,
                        "source_token": "CAF",
                        "rendered_text": "law",
                        "explanation": "Rank-1 governing sense.",
                    },
                ],
            }
        ),
        fallback="holy law",
        parse_payload=parse_payload,
    )

    assert fallback["contextual_selected_parse_rank"] == 1
    assert fallback["contextual_lay_translation"] == "the holy law"
    assert fallback["contextual_poetic_translation"] == "the holy law stands"


def test_translate_phrase_uses_bundle_renderer_once_when_llm_enabled(
    tmp_path: Path,
) -> None:
    """Use one bundled render call instead of separate technical and lay calls.

    The new bundle renderer is the main API-call reduction for `translate-phrase`
    when `--llm` is enabled. This regression proves the phrase service consumes
    the bundled result directly and does not fall back to the legacy two-call
    render path in that mode.
    """

    word_service = FakeWordService(
        results_by_word={
            "MAD": _word_result(
                "MAD",
                _word_candidate(
                    "holy",
                    analysis_type="dictionary_exact",
                    score=10.0,
                    confidence=0.9,
                    morphs=["MAD"],
                ),
            ),
            "CAF": _word_result(
                "CAF",
                _word_candidate(
                    "to rule",
                    analysis_type="compositional",
                    score=9.7,
                    confidence=0.82,
                    morphs=["CAF"],
                ),
            ),
        },
        dictionary={
            "mad": {"canonical": "MAD", "pos": "adj"},
            "caf": {"canonical": "CAF", "pos": "verb"},
        },
    )
    word_service.llm_enabled = True
    memory = TranslationMemoryRepository(tmp_path / "phrase-bundle.sqlite3")
    bundle_calls: list[dict[str, object]] = []

    def _fail_renderer(*args, **kwargs) -> PhraseRenderResult:
        raise AssertionError("legacy renderer should not be used when bundle renderer is active")

    def _fake_bundle_renderer(
        parse_payload: dict[str, object],
        context: dict[str, object],
    ) -> PhraseRenderBundleResult:
        bundle_calls.append({"payload": parse_payload, "context": context})
        return PhraseRenderBundleResult(
            technical_translation="holy rule",
            technical_confidence=0.8,
            technical_reasoning="Close render.",
            lay_translation="holy rule",
            lay_confidence=0.78,
            lay_reasoning="Compact render.",
            poetic_translation="the sacred order stands firm",
            poetic_confidence=0.83,
            poetic_reasoning="Expressive render.",
            contextual_lay_translation="the sacred ordinance stands",
            contextual_lay_confidence=0.79,
            contextual_lay_reasoning="Rank 2 reads more coherently.",
            contextual_poetic_translation="the sacred ordinance endures in power",
            contextual_poetic_confidence=0.86,
            contextual_poetic_reasoning="Rank 2 gives stronger flow.",
            contextual_selected_parse_rank=2,
            interpretive_translation="the sacred order stands firm",
            interpretive_confidence=0.83,
            interpretive_reasoning="Expressive render.",
            footnoted_translation="holy [^1] rule [^2]",
            translation_footnotes=[
                {
                    "index": 1,
                    "source_token": "MAD",
                    "rendered_text": "holy",
                    "explanation": "Sacred sense.",
                },
                {
                    "index": 2,
                    "source_token": "CAF",
                    "rendered_text": "rule",
                    "explanation": "Governing sense.",
                },
            ],
        )

    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
        llm_renderer=_fail_renderer,
        lay_renderer=_fail_renderer,
        bundle_renderer=_fake_bundle_renderer,
    )

    result = service.translate_phrase(
        "mad caf",
        variants=["solo"],
        top_k=2,
        llm=True,
    )

    assert len(bundle_calls) == 1
    assert result["rendered_translation"] == "holy rule"
    assert result["lay_translation"] == "holy rule"
    assert result["poetic_translation"] == "the sacred order stands firm"
    assert result["contextual_lay_translation"] == "the sacred ordinance stands"
    assert result["contextual_poetic_translation"] == "the sacred ordinance endures in power"
    assert result["contextual_selected_parse_rank"] == 2
    assert result["interpretive_translation"] == "the sacred order stands firm"
    assert result["footnoted_translation"] == "holy [^1] rule [^2]"
    payload = bundle_calls[0]["payload"]
    assert isinstance(payload, dict)
    assert "rank1_parse_payload" in payload
    assert "contextual_parse_options" in payload
    assert payload["token_choices"] == payload["rank1_parse_payload"]["token_choices"]


def test_phrase_bundle_prompt_requests_grounded_and_poetic_renders() -> None:
    """Spell out the grounded-plus-poetic contract in the bundle prompt."""

    prompt = _build_phrase_bundle_prompt(
        {
            "phrase": "mad caf prac",
            "translation_skeleton": "holy rule abides",
            "token_choices": [],
            "relations": [],
            "score": 1.0,
        },
        {},
    )

    lowered = prompt.lower()
    assert "poetic_translation" in prompt
    assert "rank1_parse_payload" in prompt
    assert "contextual_parse_options" in prompt
    assert "contextual_selected_parse_rank" in prompt
    assert "must read like normal prose english" in lowered
    assert "helper/filler words" in lowered
    assert "never emit raw source tokens or bracket placeholders" in lowered
    assert "do not emit `unresolved term`" in lowered
    assert "repair awkward fragment chains" in lowered
    assert "reorder aggressively" in lowered
    assert "do not need to differ" in lowered
    assert "functional-nature profile" in lowered
    assert "reduce poetic compression" in lowered
    assert "do not create new fnp claims" in lowered


def test_phrase_report_prints_rank1_and_contextual_tracks() -> None:
    """Render both rank-1 and contextual sections in phrase text output."""

    report = translation_cli._format_phrase_report(
        {
            "phrase": "mad caf",
            "variant": "solo",
            "strategy": "prefer-balance",
            "llm_enabled": True,
            "lay_translation_mode": "bundle",
            "rendered_translation": "holy law",
            "render_confidence": 0.72,
            "render_reasoning": "Deterministic skeleton.",
            "lay_translation": "the holy law",
            "lay_confidence": 0.79,
            "lay_reasoning": "Rank-1 prose.",
            "poetic_translation": "the holy law endures",
            "poetic_confidence": 0.83,
            "poetic_reasoning": "Rank-1 poetic prose.",
            "contextual_selected_parse_rank": 2,
            "contextual_lay_translation": "the sacred ordinance stands",
            "contextual_lay_confidence": 0.81,
            "contextual_lay_reasoning": "Rank 2 gave clearer coherence.",
            "contextual_poetic_translation": "the sacred ordinance endures in power",
            "contextual_poetic_confidence": 0.86,
            "contextual_poetic_reasoning": "Rank 2 chosen for stronger prose flow.",
        }
    )

    assert "Lay translation: the holy law" in report
    assert "Poetic translation: the holy law endures" in report
    assert "Contextual parse selection (rank 1..3): 2" in report
    assert "Contextual lay translation: the sacred ordinance stands" in report
    assert "Contextual poetic translation: the sacred ordinance endures in power" in report


def test_translate_word_demotes_residual_placeholder_anchor_below_composition() -> None:
    """Prefer grounded full-cover decomposition over residual-only whole-word text.

    NACRO and ASCLAD both showed that raw residual headlines can surface as
    high-scoring whole-word anchors even when the word already has complete
    compositional analyses. This regression targets the shared merge/enrichment
    path that now demotes those anchors before final ranking and confidence
    reporting.
    """

    evidence = WordEvidence(
        word="NACRO",
        variants_queried=["solo"],
        residual_semantics=[
            _residual_record("NACRO", "Top residuals: nacro:1.00", parent_word="NACRO")
        ],
    )
    repository = FakeRepository(evidence_by_word={"NACRO": evidence})
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=False,
    )
    placeholder_anchor = service._build_single_morph_candidate(
        "NACRO",
        definition="Top residuals: nacro:1.00",
        definitions=["Top residuals: nacro:1.00"],
        provenance="residual",
        score=150.0,
        analysis_type="whole_word_anchor",
        warnings=[],
    )
    compositional_candidate = {
        "rank": 1,
        "analysis_type": "compositional",
        "morphs": ["NA", "CRO"],
        "canonicals": ["NA", "CRO"],
        "score": 1.5,
        "breakdown": {
            "segments": [
                {"start": 0, "end": 2, "ngram": "NA", "canonical": "NA"},
                {"start": 2, "end": 5, "ngram": "CRO", "canonical": "CRO"},
            ],
            "uncovered": [],
            "coverage_ratio": 1.0,
            "residual_ratio": 0.0,
        },
        "score_breakdown": None,
        "meanings": [
            {
                "morph": "NA",
                "canonical": "NA",
                "definition": "divine essence",
                "definitions": ["divine essence"],
                "provenance": "cluster",
                "anchor_strength": 1.0,
            },
            {
                "morph": "CRO",
                "canonical": "CRO",
                "definition": "origin",
                "definitions": ["origin"],
                "provenance": "cluster",
                "anchor_strength": 1.0,
            },
        ],
        "warnings": [],
    }

    merged = service._merge_candidate_pool(
        [placeholder_anchor],
        [compositional_candidate],
        top_k=3,
    )
    enriched = service._enrich_candidates(
        merged,
        evidence=evidence,
        strategy="prefer-balance",
        llm_enabled=False,
        llm_context=None,
    )

    assert merged[0]["analysis_type"] == "compositional"
    assert merged[0]["morphs"] == ["NA", "CRO"]
    placeholder = next(
        candidate
        for candidate in enriched
        if candidate["analysis_type"] == "whole_word_anchor"
    )
    assert float(placeholder["score"]) < float(merged[0]["score"])
    assert float(placeholder["confidence"]) <= 0.2
    assert any(
        "Residual-only whole-word placeholder anchor demoted" in warning
        for warning in placeholder.get("warnings", [])
    )


def test_translate_word_demotes_opaque_placeholder_anchor_below_composition() -> None:
    """Treat bracket placeholders like `[ASCLAD]` as unresolved, not preferred.

    Solo analysis for ASCLAD was still ranking an opaque whole-word placeholder
    above grounded compositional readings because the old demotion logic only
    recognized residual headlines. This regression keeps unresolved bracket
    anchors from winning once a full-cover compositional candidate exists.
    """

    evidence = WordEvidence(word="ASCLAD", variants_queried=["solo"])
    repository = FakeRepository(evidence_by_word={"ASCLAD": evidence})
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=False,
    )
    placeholder_anchor = service._build_single_morph_candidate(
        "ASCLAD",
        definition="[ASCLAD]",
        definitions=["[ASCLAD]"],
        provenance="cluster",
        score=150.0,
        analysis_type="whole_word_anchor",
        warnings=[],
    )
    compositional = {
        "word": "ASCLAD",
        "rank": 1,
        "analysis_type": "compositional",
        "morphs": ["AS", "CL", "AD"],
        "meanings": [
            {
                "morph": "AS",
                "definition": "living spirit",
                "definitions": ["living spirit"],
                "provenance": "cluster",
            },
            {
                "morph": "CL",
                "definition": "word",
                "definitions": ["word"],
                "provenance": "dictionary",
            },
            {
                "morph": "AD",
                "definition": "before",
                "definitions": ["before"],
                "provenance": "cluster",
            },
        ],
        "score": 91.0,
        "warnings": [],
        "breakdown": {
            "segments": [
                {"start": 0, "end": 2, "ngram": "AS", "canonical": "AS"},
                {"start": 2, "end": 4, "ngram": "CL", "canonical": "CL"},
                {"start": 4, "end": 6, "ngram": "AD", "canonical": "AD"},
            ],
            "uncovered": [],
            "coverage_ratio": 1.0,
            "residual_ratio": 0.0,
        },
    }

    merged = service._merge_candidate_pool(
        [placeholder_anchor],
        [compositional],
        [],
        top_k=5,
    )
    enriched = service._enrich_candidates(
        merged,
        evidence=evidence,
        strategy="prefer-balance",
        llm_enabled=False,
        llm_context=None,
    )

    placeholder = next(
        candidate
        for candidate in enriched
        if candidate["analysis_type"] == "whole_word_anchor"
    )
    assert enriched[0]["analysis_type"] == "compositional"
    assert float(placeholder["score"]) < float(merged[0]["score"])
    assert float(placeholder["confidence"]) <= 0.25
    assert any(
        "Opaque whole-word placeholder anchor demoted" in warning
        for warning in placeholder.get("warnings", [])
    )


def test_phrase_translation_hides_placeholder_leftovers_when_no_clean_gloss_exists(
    tmp_path: Path,
) -> None:
    """Treat placeholder-only phrase output as a bug instead of faking a gloss."""

    word_service = FakeWordService(
        results_by_word={
            "NACRO": _word_result(
                "NACRO",
                _word_candidate(
                    "Top residuals: nacro:1.00",
                    analysis_type="whole_word_anchor",
                    score=10.0,
                    confidence=0.92,
                    morphs=["NACRO"],
                    warnings=["Raw residual placeholder surfaced."],
                ),
            ),
        },
        dictionary={"nacro": {"canonical": "NACRO", "pos": "noun"}},
    )
    memory = TranslationMemoryRepository(tmp_path / "phrase-placeholder.sqlite3")
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
    )

    with pytest.raises(
        RuntimeError,
        match="reached clause rendering without a grounded gloss",
    ):
        service.translate_phrase("nacro", top_k=1, llm=False)


def test_phrase_translation_includes_speculative_word_hypotheses(
    tmp_path: Path,
) -> None:
    """Phrase parsing should see speculative token branches beyond top-k."""

    regular = _word_candidate(
        "heavenly pillars",
        analysis_type="compositional",
        score=9.0,
        confidence=0.9,
        morphs=["NAZ", "PS", "AD"],
        bundle_surface_gloss="heavenly pillars",
    )
    speculative = _word_candidate(
        "pillars separation distinction disturbance",
        analysis_type="speculative_compositional",
        score=4.0,
        confidence=0.62,
        morphs=["NAZ", "P", "SA", "D"],
        bundle_surface_gloss="pillars separation distinction disturbance",
        bundle_coherence_score=0.4,
    )
    word_result = _word_result("NAZPSAD", regular)
    word_result["speculative_hypotheses"] = [speculative]
    word_service = FakeWordService(results_by_word={"NAZPSAD": word_result})
    memory = TranslationMemoryRepository(tmp_path / "phrase-speculative.sqlite3")
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
    )

    result = service.translate_phrase(
        "nazpsad",
        top_k=1,
        llm=False,
        speculative=True,
    )

    candidates = result["token_analyses"][0]["candidates"]
    assert any(
        candidate["analysis_type"] == "speculative_compositional"
        and candidate["morphs"] == ["NAZ", "P", "SA", "D"]
        for candidate in candidates
    )


def test_phrase_translation_raises_for_missing_token_candidates_without_memory(
    tmp_path: Path,
) -> None:
    """Fail fast when a token has no decomposition candidates and no memory gloss.

    Phrase translation should never emit synthetic unresolved placeholders in
    user-visible output. If the word pipeline cannot supply any candidates and
    translation memory has no surviving gloss, this must raise with diagnostics.
    """

    word_service = FakeWordService(
        results_by_word={
            "ARDZA": _word_result("ARDZA"),
        },
        dictionary={},
    )
    memory = TranslationMemoryRepository(tmp_path / "phrase-unresolved-fallback.sqlite3")
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
    )

    with pytest.raises(
        RuntimeError,
        match="could not resolve token ARDZA through decomposition",
    ):
        service.translate_phrase(
            "ardza",
            top_k=1,
            llm=False,
            memory_update=False,
        )


def test_translate_word_beam_search_uses_attested_enumerator_when_beam_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fall back to attested enumeration when beam search yields no decompositions.

    Phrase translation forces beam search for token analysis. This regression
    proves that when beam generation is empty, the word service still recovers
    decomposition candidates from the singleton-capable attested enumerator.
    """

    evidence = WordEvidence(word="ARDZA", variants_queried=["solo"])
    repository = FakeRepository(
        evidence_by_word={"ARDZA": evidence},
        support_clusters={
            "A": _cluster_record("A", "in", cluster_id=11),
            "RD": _cluster_record("RD", "comfort", cluster_id=12),
            "ZA": _cluster_record("ZA", "path", cluster_id=13),
        },
    )
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=False,
    )
    service._decomposition_engine = FakeDecompositionEngine([])

    fallback_decomposition = Decomposition(
        morphs=["A", "RD", "ZA"],
        canonicals=["A", "RD", "ZA"],
        beam_score=1.0,
        breakdown={
            "segments": [
                {"start": 0, "end": 1, "ngram": "A", "canonical": "A"},
                {"start": 1, "end": 3, "ngram": "RD", "canonical": "RD"},
                {"start": 3, "end": 5, "ngram": "ZA", "canonical": "ZA"},
            ],
            "uncovered": [],
            "coverage_ratio": 1.0,
            "residual_ratio": 0.0,
        },
        morph_support={"A": "cluster", "RD": "cluster", "ZA": "cluster"},
    )

    def _fake_enumerator_fallback(
        _word: str,
        **_kwargs: object,
    ) -> tuple[list[Decomposition], dict[str, object]]:
        return (
            [copy.deepcopy(fallback_decomposition)],
            {
                "enumerator_enabled": True,
                "enumerator_params": {
                    "max_partial_per_index": 500,
                    "max_full_segmentations": 100,
                    "min_piece_len": 1,
                },
                "enumerated_full_count": 1,
                "enumerated_full_returned": 1,
                "enumerated_partial_pruned_count": 0,
                "decomposition_count": 1,
            },
        )

    monkeypatch.setattr(
        service,
        "_enumerate_attested_full_cover_decompositions",
        _fake_enumerator_fallback,
    )

    result = service.translate_word(
        "ardza",
        llm=False,
        use_beam_search=True,
        top_k=3,
        evidence_mode=service.EvidenceMode.ALL,
        allow_whole_word=True,
    )

    assert result["candidates"]
    assert result["candidates"][0]["analysis_type"] == "compositional"
    assert "beam_empty_fallback" in result["diagnostics"]
    assert result["diagnostics"]["beam_empty_fallback"]["enumerator_enabled"] is True
    assert result["diagnostics"]["decomposition"]["generated"] == 1


def test_translate_word_blind_mode_uses_attested_piece_support_for_aqlo() -> None:
    """Allow AQLO-style blind decomposition when attested root pieces exist.

    Blind mode used to crash on tokens like AQLO even though attested evidence
    included root pieces such as A, Q, and LO. This regression keeps the
    fallback enumerator and hard filters aligned with attested root support.
    """

    evidence = WordEvidence(
        word="AQLO",
        variants_queried=["solo"],
        attested_definitions=[
            AttestedDefinition(
                variant="solo",
                source_word="AQLO",
                definition="in",
                cluster_id=900,
                root_ngram="A",
            ),
            AttestedDefinition(
                variant="solo",
                source_word="AQLO",
                definition="or",
                cluster_id=901,
                root_ngram="Q",
            ),
            AttestedDefinition(
                variant="solo",
                source_word="AQLO",
                definition="the first",
                cluster_id=902,
                root_ngram="LO",
            ),
        ],
        dictionary_morphs={
            "A": DictionaryMorph(
                morph="A",
                definition="in, on, with",
                senses=["in, on, with"],
                part_of_speech=None,
            ),
            "Q": DictionaryMorph(
                morph="Q",
                definition="or",
                senses=["or"],
                part_of_speech=None,
            ),
            "LO": DictionaryMorph(
                morph="LO",
                definition="the first",
                senses=["the first"],
                part_of_speech=None,
            ),
        },
    )
    repository = FakeRepository(
        evidence_by_word={"AQLO": evidence},
        support_clusters={},
    )
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=False,
    )
    service._decomposition_engine = FakeDecompositionEngine([])

    result = service.translate_word(
        "aqlo",
        llm=False,
        allow_whole_word=False,
        use_beam_search=True,
        top_k=3,
    )

    assert result["candidates"]
    assert any(
        tuple(candidate.get("morphs", [])) == ("A", "Q", "LO")
        for candidate in result["candidates"]
    )
    assert result["diagnostics"]["beam_empty_fallback"]["decomposition_count"] >= 1
    assert result["diagnostics"]["decomposition"]["generated"] >= 1


def test_phrase_translation_raises_for_unresolved_blind_mode_token(
    tmp_path: Path,
) -> None:
    """Raise a blind-mode bug when decomposition still cannot resolve a token."""

    word_service = FakeWordService(
        results_by_word={
            "TIOBL": _word_result(
                "TIOBL",
                _word_candidate(
                    "Top residuals: tiobl:1.00",
                    analysis_type="compositional",
                    score=9.5,
                    confidence=0.42,
                    morphs=["TI", "OBL"],
                    warnings=["Raw residual placeholder surfaced."],
                    definition_trace={
                        "selected_definition": None,
                        "raw_selected_definition": "Top residuals: tiobl:1.00",
                        "selected_source": "cluster",
                        "selected_quality": 0.2,
                        "selected_semantic_core": [],
                        "selected_negative_contrast": [],
                        "surface_gloss": None,
                        "surface_gloss_strategy": "unresolved",
                        "runner_ups": [],
                        "suppressed": [],
                        "blind_dictionary_fallback": False,
                        "negative_contrast_penalties": [],
                        "meta_linguistic_rejections": [],
                    },
                ),
            ),
        },
        dictionary={
            "tiobl": {
                "canonical": "TIOBL",
                "definition": "(within) her",
                "senses": [{"definition": "(within) her"}],
                "pos": "pronoun",
            }
        },
    )
    memory = TranslationMemoryRepository(tmp_path / "phrase-dictionary-rescue.sqlite3")
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
    )

    with pytest.raises(
        RuntimeError,
        match="could not resolve token TIOBL through decomposition",
    ):
        service.translate_phrase(
            "tiobl",
            top_k=1,
            llm=False,
            allow_whole_word=False,
        )


def test_phrase_translation_uses_stronger_lexical_gloss_for_weak_function_bundle_in_blind_mode(
    tmp_path: Path,
) -> None:
    """Prefer the lexical meaning over a generic bundle-profile shorthand."""

    word_service = FakeWordService(
        results_by_word={
            "ZIRDO": _word_result(
                "ZIRDO",
                _word_candidate(
                    "I am",
                    analysis_type="compositional",
                    score=9.5,
                    confidence=0.56,
                    morphs=["ZIR", "DO"],
                    semantic_core=["being", "existence"],
                    provenance="cluster",
                    semantic_bundle=[
                        {
                            "morph": "ZIR",
                            "surface_gloss": None,
                            "semantic_core_terms": ["being", "existence", "identity"],
                            "negative_contrast": [],
                            "provenance": "cluster",
                            "kind": "function",
                            "function_profile": "locative",
                            "head_gloss": "in",
                            "quality": 0.2,
                        }
                    ],
                    bundle_surface_gloss=None,
                    bundle_head_gloss="in",
                    bundle_function_profile="locative",
                    bundle_coherence_score=0.22,
                ),
            ),
        },
        dictionary={
            "zirdo": {
                "canonical": "ZIRDO",
                "definition": "I am",
                "senses": [{"definition": "I am"}],
                "pos": "verb",
            }
        },
    )
    memory = TranslationMemoryRepository(tmp_path / "phrase-zirdo-rescue.sqlite3")
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
    )

    result = service.translate_phrase(
        "zirdo",
        top_k=1,
        llm=False,
        allow_whole_word=False,
    )

    assert result["rendered_translation"] == "I am"
    assert result["lay_translation"] == "I am"
    assert result["translation_footnotes"][0]["rendered_text"] == "I am"
    assert result["chosen_parse"]["token_choices"][0]["dictionary_rescue_gloss"] is None


def test_phrase_translation_uses_specific_lexical_gloss_when_semantic_core_beats_generic_gloss(
    tmp_path: Path,
) -> None:
    """Prefer a specific lexical gloss over a generic abstraction in blind mode."""

    word_service = FakeWordService(
        results_by_word={
            "PIRIPSOL": _word_result(
                "PIRIPSOL",
                _word_candidate(
                    "heavens",
                    analysis_type="compositional",
                    score=9.4,
                    confidence=0.58,
                    morphs=["PIRI", "PSOL"],
                    semantic_core=["heavens", "celestial tiers", "stratification"],
                    provenance="cluster",
                    semantic_bundle=[
                        {
                            "morph": "PIRI",
                            "surface_gloss": "heavens",
                            "semantic_core_terms": [
                                "heavens",
                                "celestial tiers",
                                "stratification",
                            ],
                            "negative_contrast": [],
                            "provenance": "cluster",
                            "kind": "content",
                            "head_gloss": "heavens",
                            "quality": 0.9,
                        }
                    ],
                    bundle_surface_gloss="heavens",
                    bundle_head_gloss="heavens",
                    bundle_function_profile="content",
                    bundle_coherence_score=0.91,
                ),
            ),
        },
        dictionary={
            "piripsol": {
                "canonical": "PIRIPSOL",
                "definition": "heavens",
                "senses": [{"definition": "heavens"}],
                "pos": "noun",
            }
        },
    )
    memory = TranslationMemoryRepository(tmp_path / "phrase-piripsol-rescue.sqlite3")
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
    )

    result = service.translate_phrase(
        "piripsol",
        top_k=1,
        llm=False,
        allow_whole_word=False,
    )

    assert result["rendered_translation"] == "heavens"
    assert result["lay_translation"] == "heavens"
    assert result["translation_footnotes"][0]["rendered_text"] == "heavens"
    assert result["chosen_parse"]["token_choices"][0]["dictionary_rescue_gloss"] is None


def test_phrase_translation_prefers_definition_when_bundle_head_is_misleading(
    tmp_path: Path,
) -> None:
    """Prefer the candidate's lexical definition over a misleading bundle head."""

    word_service = FakeWordService(
        results_by_word={
            "VANSAX": _word_result(
                "VANSAX",
                _word_candidate(
                    "the circle of stars",
                    analysis_type="compositional",
                    score=9.8,
                    confidence=0.72,
                    morphs=["VA", "NS", "AX"],
                    semantic_core=["circle", "stars", "celestial ring"],
                    provenance="cluster",
                    semantic_bundle=[
                        {
                            "morph": "VA",
                            "surface_gloss": None,
                            "semantic_core_terms": ["circle", "stars", "celestial ring"],
                            "negative_contrast": ["non-descriptive", "non-ordinary noun"],
                            "provenance": "cluster",
                            "kind": "function",
                            "function_profile": "locative",
                            "head_gloss": "angel",
                            "quality": 0.98,
                        },
                        {
                            "morph": "NS",
                            "surface_gloss": "holy pentagram",
                            "semantic_core_terms": ["pentagram", "holy symbol", "divine emblem"],
                            "negative_contrast": [],
                            "provenance": "cluster",
                            "kind": "function",
                            "function_profile": "locative",
                            "head_gloss": "holy pentagram",
                            "quality": 1.04,
                        },
                        {
                            "morph": "AX",
                            "surface_gloss": "surround",
                            "semantic_core_terms": ["surround", "encircle", "enclose"],
                            "negative_contrast": [
                                "non-penetrative",
                                "non-dispersive",
                                "non-internal",
                            ],
                            "provenance": "cluster",
                            "kind": "function",
                            "function_profile": "locative",
                            "head_gloss": "surround",
                            "quality": 0.85,
                        },
                    ],
                    bundle_surface_gloss=None,
                    bundle_head_gloss="angel",
                    bundle_function_profile="locative",
                    bundle_coherence_score=1.0,
                    definition_trace={
                        "selected_definition": "the circle of stars",
                        "raw_selected_definition": "the circle of stars",
                        "selected_source": "cluster",
                        "selected_quality": 0.98,
                        "selected_semantic_core": ["circle", "stars", "celestial ring"],
                        "selected_negative_contrast": [],
                        "surface_gloss": None,
                        "surface_gloss_strategy": "cleaned_definition",
                        "runner_ups": [],
                        "suppressed": [],
                        "blind_dictionary_fallback": False,
                        "negative_contrast_penalties": [],
                        "meta_linguistic_rejections": [],
                        "bundle_selection_reason": (
                            'Ordered bundle normalized 3 morph reading(s) into the '
                            'function gloss "angel".'
                        ),
                    },
                ),
            ),
        },
        dictionary={
            "vansax": {
                "canonical": "VANSAX",
                "definition": "the circle of stars",
                "senses": [{"definition": "the circle of stars"}],
                "pos": "noun",
            }
        },
    )
    memory = TranslationMemoryRepository(tmp_path / "phrase-vansax-rescue.sqlite3")
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
    )

    result = service.translate_phrase(
        "vansax",
        top_k=1,
        llm=False,
        allow_whole_word=False,
    )

    assert result["rendered_translation"] == "circle of stars"
    assert result["lay_translation"] == "circle of stars"
    assert result["translation_footnotes"][0]["rendered_text"] == "circle of stars"
    assert result["chosen_parse"]["token_choices"][0]["dictionary_rescue_gloss"] is None


def test_phrase_translation_uses_semantic_bundle_fallback_before_unresolved_term(
    tmp_path: Path,
) -> None:
    """Build a weak gloss from surviving bundle evidence before giving up.

    Some blind decompositions do not have an exact dictionary rescue, but they
    still preserve enough semantic-bundle detail to say something better than
    `unresolved term`. This keeps the phrase layer grounded in surviving morph
    evidence even when no single clean head gloss survives.
    """

    word_service = FakeWordService(
        results_by_word={
            "QVX": _word_result(
                "QVX",
                _word_candidate(
                    None,
                    analysis_type="compositional",
                    score=7.2,
                    confidence=0.44,
                    morphs=["QV", "X"],
                    meanings=[
                        {
                            "morph": "QV",
                            "canonical": "QV",
                            "definition": None,
                            "definitions": [],
                            "provenance": "cluster",
                            "anchor_strength": 0.7,
                            "semantic_core": ["throne"],
                            "semantic_core_terms": ["throne"],
                            "negative_contrast": [],
                            "surface_gloss": None,
                            "surface_gloss_strategy": "semantic_core",
                            "definition_trace": {
                                "selected_definition": None,
                                "raw_selected_definition": None,
                                "selected_source": "cluster",
                                "selected_quality": 0.7,
                                "selected_semantic_core": ["throne"],
                                "selected_negative_contrast": [],
                                "surface_gloss": None,
                                "surface_gloss_strategy": "semantic_core",
                                "runner_ups": [],
                                "suppressed": [],
                                "blind_dictionary_fallback": False,
                                "negative_contrast_penalties": [],
                                "meta_linguistic_rejections": [],
                            },
                        },
                        {
                            "morph": "X",
                            "canonical": "X",
                            "definition": None,
                            "definitions": [],
                            "provenance": "cluster",
                            "anchor_strength": 0.66,
                            "semantic_core": ["flame"],
                            "semantic_core_terms": ["flame"],
                            "negative_contrast": [],
                            "surface_gloss": None,
                            "surface_gloss_strategy": "semantic_core",
                            "definition_trace": {
                                "selected_definition": None,
                                "raw_selected_definition": None,
                                "selected_source": "cluster",
                                "selected_quality": 0.66,
                                "selected_semantic_core": ["flame"],
                                "selected_negative_contrast": [],
                                "surface_gloss": None,
                                "surface_gloss_strategy": "semantic_core",
                                "runner_ups": [],
                                "suppressed": [],
                                "blind_dictionary_fallback": False,
                                "negative_contrast_penalties": [],
                                "meta_linguistic_rejections": [],
                            },
                        },
                    ],
                    semantic_bundle=[
                        {
                            "morph": "QV",
                            "surface_gloss": "throne",
                            "semantic_core_terms": ["throne"],
                            "negative_contrast": [],
                            "provenance": "cluster",
                            "kind": "content",
                            "head_gloss": "throne",
                            "quality": 0.7,
                        },
                        {
                            "morph": "X",
                            "surface_gloss": "flame",
                            "semantic_core_terms": ["flame"],
                            "negative_contrast": [],
                            "provenance": "cluster",
                            "kind": "content",
                            "head_gloss": "flame",
                            "quality": 0.66,
                        },
                    ],
                    bundle_surface_gloss=None,
                    bundle_head_gloss=None,
                    bundle_function_profile="content",
                    bundle_coherence_score=0.31,
                ),
            ),
        },
        dictionary={},
    )
    memory = TranslationMemoryRepository(tmp_path / "phrase-semantic-bundle-fallback.sqlite3")
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
    )

    result = service.translate_phrase(
        "qvx",
        top_k=1,
        llm=False,
        allow_whole_word=False,
    )

    assert result["rendered_translation"] == "throne flame"
    assert result["lay_translation"] == "throne flame"
    assert result["translation_footnotes"][0]["rendered_text"] == "throne flame"


def test_phrase_translation_no_whole_word_inherits_blind_dictionary_suppression(
    tmp_path: Path,
) -> None:
    """Phrase translation should inherit blind-mode whole-word suppression from word analysis.

    The phrase pipeline delegates token analysis to the single-word service, so
    the broadened `--no-whole-word(s)` behavior must remove dictionary-backed
    exact reads there as well. This regression proves a dictionary-heavy token
    like `MICAOLZ` no longer surfaces its exact match inside phrase analysis.
    """

    evidence_by_word = {
        "MICAOLZ": WordEvidence(
            word="MICAOLZ",
            variants_queried=["solo"],
            dictionary_morphs={
                "MICAOLZ": DictionaryMorph(
                    morph="MICAOLZ",
                    definition="mighty",
                    senses=["mighty"],
                    part_of_speech="adjective",
                )
            },
        ),
        "ELO": WordEvidence(
            word="ELO",
            variants_queried=["solo"],
            attested_definitions=[
                AttestedDefinition(
                    variant="solo",
                    source_word="ELO",
                    definition="shining being",
                    cluster_id=8,
                    root_ngram="EL",
                )
            ],
        ),
    }
    repository = FakeRepository(
        evidence_by_word=evidence_by_word,
        support_clusters={
            "MI": _cluster_record("MI", "force", cluster_id=40),
            "CA": _cluster_record("CA", "center", cluster_id=41),
            "OLZ": _cluster_record("OLZ", "brightness", cluster_id=42),
        },
    )
    word_service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=repository,
        llm_enabled=False,
    )
    word_service._decomposition_engine = FakeDecompositionEngine(
        [
            Decomposition(
                morphs=["MI", "CA", "OLZ"],
                canonicals=["MI", "CA", "OLZ"],
                beam_score=8.2,
                breakdown={
                    "segments": [
                        {"start": 0, "end": 2, "ngram": "MI", "canonical": "MI"},
                        {"start": 2, "end": 4, "ngram": "CA", "canonical": "CA"},
                        {"start": 4, "end": 7, "ngram": "OLZ", "canonical": "OLZ"},
                    ],
                    "uncovered": [],
                    "coverage_ratio": 1.0,
                    "residual_ratio": 0.0,
                },
                morph_support={"MI": "cluster", "CA": "cluster", "OLZ": "cluster"},
            )
        ]
    )
    memory = TranslationMemoryRepository(tmp_path / "phrase-blind.sqlite3")
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
    )

    result = service.translate_phrase(
        "micaolz elo",
        top_k=2,
        llm=False,
        allow_whole_word=False,
    )

    micaolz = next(
        token_payload
        for token_payload in result["token_analyses"]
        if str(token_payload["token"]).upper() == "MICAOLZ"
    )
    assert all(
        candidate["analysis_type"] != "dictionary_exact"
        for candidate in micaolz["word_result"]["candidates"]
    )
    assert micaolz["candidates"][0]["definition"] != "mighty"


def test_phrase_translation_passes_no_dictionary_to_word_analysis(
    tmp_path: Path,
) -> None:
    """Phrase `--no-dictionary` should delegate the narrower flag per token.

    Phrase translation relies on single-word analysis for each token, so the
    CLI/service flag must flow through without also disabling whole-word DB
    anchors or other phrase-level mechanics.
    """

    class CapturingWordService(FakeWordService):
        """Record token-analysis kwargs while returning stable phrase candidates."""

        def __init__(self) -> None:
            super().__init__(
                results_by_word={
                    "OD": _word_result(
                        "OD",
                        _word_candidate(
                            "joining force",
                            analysis_type="whole_word_anchor",
                            score=12.0,
                            confidence=0.91,
                            morphs=["OD"],
                            provenance="cluster",
                        ),
                    )
                }
            )
            self.calls: list[dict[str, object]] = []

        def translate_word(self, word: str, **kwargs: object) -> dict[str, object]:
            self.calls.append(dict(kwargs))
            return super().translate_word(word, **kwargs)

    word_service = CapturingWordService()
    memory = TranslationMemoryRepository(tmp_path / "phrase-no-dictionary.sqlite3")
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=memory,
    )

    result = service.translate_phrase(
        "od",
        top_k=1,
        llm=False,
        allow_dictionary=False,
    )

    assert result["dictionary_enabled"] is False
    assert word_service.calls
    assert word_service.calls[0]["allow_dictionary"] is False
    assert word_service.calls[0]["allow_whole_word"] is True
    assert result["token_analyses"][0]["candidates"][0]["analysis_type"] == "whole_word_anchor"


def test_affa_phrase_suppresses_numeric_shortcut_and_focuses_fa(
    tmp_path: Path,
) -> None:
    """Keep ``AF = digits 19`` diagnostic while rendering ``FA`` as boundedness."""

    numeric = "(the Enochian word for the digits 19)"
    focused_meanings = [
        _phrase_meaning("A", "being with or in", semantic_core=["being"]),
        _phrase_meaning("F", "arrival", semantic_core=["arrival"]),
        _phrase_meaning("FA", "boundedness", semantic_core=["boundedness"]),
    ]
    focused_candidate = _phrase_candidate_for_gloss(
        "AFFA",
        "boundedness",
        morphs=["A", "F", "FA"],
        meanings=focused_meanings,
        score=12.0,
    )
    numeric_shortcut = _phrase_candidate_for_gloss(
        "AFFA",
        numeric,
        morphs=["AF", "FA"],
        meanings=[
            _phrase_meaning("AF", numeric, provenance="dictionary"),
            _phrase_meaning("FA", "boundedness", semantic_core=["boundedness"]),
        ],
        score=11.0,
    )
    numeric_shortcut["bundle_surface_gloss"] = numeric
    numeric_shortcut["bundle_head_gloss"] = numeric
    word_service = FakeWordService(
        results_by_word={
            "AFFA": _word_result("AFFA", focused_candidate, numeric_shortcut),
        },
    )
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=TranslationMemoryRepository(tmp_path / "affa.sqlite3"),
    )

    result = service.translate_phrase(
        "AFFA",
        top_k=2,
        llm=False,
        allow_whole_word=False,
    )

    assert result["rendered_translation"] == "boundedness"
    assert result["chosen_parse"]["token_choices"][0]["morphs"] == ["A", "F", "FA"]
    shortcut_payload = next(
        candidate
        for candidate in result["token_analyses"][0]["candidates"]
        if candidate["morphs"] == ["AF", "FA"]
    )
    assert shortcut_payload["definition"] == "boundedness"
    combined = " ".join(
        [
            str(result["rendered_translation"]),
            str(result["footnoted_translation"]),
            json.dumps(result["translation_footnotes"]),
        ]
    )
    assert "boundedness" in combined
    assert "digits 19" not in combined


def test_numeric_meta_shortcut_expands_to_singletons_when_supported() -> None:
    """Let ``A + F + FA`` compete when beam search stops at numeric ``AF``."""

    numeric = "(the Enochian word for the digits 19)"
    evidence = WordEvidence(
        word="AFFA",
        variants_queried=["solo"],
        direct_clusters=[
            _cluster_record("A", "being with or in", semantic_core=["being"]),
            _cluster_record("F", "arrival", semantic_core=["arrival"]),
            _cluster_record("FA", "boundedness", semantic_core=["boundedness"]),
        ],
        dictionary_morphs={
            "AF": DictionaryMorph("AF", numeric, [numeric]),
        },
    )
    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=FakeRepository(evidence_by_word={"AFFA": evidence}),
        llm_enabled=False,
    )
    service._decomposition_engine = FakeDecompositionEngine(
        [
            Decomposition(
                morphs=["AF", "FA"],
                canonicals=["AF", "FA"],
                beam_score=8.0,
                breakdown={
                    "segments": [
                        {"start": 0, "end": 2, "ngram": "AF", "canonical": "AF"},
                        {"start": 2, "end": 4, "ngram": "FA", "canonical": "FA"},
                    ],
                    "uncovered": [],
                    "coverage_ratio": 1.0,
                    "residual_ratio": 0.0,
                },
                morph_support={"AF": "dictionary", "FA": "cluster"},
            )
        ]
    )

    result = service.translate_word(
        "AFFA",
        llm=False,
        allow_whole_word=False,
        use_beam_search=True,
        top_k=3,
    )

    assert result["diagnostics"]["numeric_meta_expansion"]["enabled"] is True
    assert result["candidates"][0]["morphs"] == ["A", "F", "FA"]
    assert result["candidates"][0]["bundle_head_gloss"] == "boundedness"


def test_numeric_meta_exact_word_allowed_but_length_mismatch_suppressed(
    tmp_path: Path,
) -> None:
    """Allow exact number words only when digit count equals token length."""

    numeric = "(the Enochian word for the digits 19)"

    exact = PhraseTranslationService._human_facing_definition(
        numeric,
        token="AF",
        exact_token=True,
    )
    mismatched = PhraseTranslationService._human_facing_definition(
        numeric,
        token="AFFA",
        exact_token=True,
    )

    assert exact == numeric
    assert mismatched is None

    word_service = FakeWordService(
        results_by_word={
            "AF": _word_result(
                "AF",
                _phrase_candidate_for_gloss(
                    "AF",
                    numeric,
                    morphs=["AF"],
                    meanings=[
                        _phrase_meaning("AF", numeric, provenance="dictionary"),
                    ],
                ),
            ),
        },
    )
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=TranslationMemoryRepository(tmp_path / "numeric.sqlite3"),
    )

    result = service.translate_phrase("AF", top_k=1, llm=False)

    assert result["rendered_translation"] == numeric


def test_numeric_singleton_can_render_quantity_compound(
    tmp_path: Path,
) -> None:
    """Preserve legitimate one-digit quantity compounds like ``5 swords``."""

    meanings = [
        _phrase_meaning(
            "O",
            "(the Enochian word for the digit 5)",
            provenance="dictionary",
        ),
        _phrase_meaning("NAZPSAD", "swords", semantic_core=["swords"]),
    ]
    candidate = _phrase_candidate_for_gloss(
        "ONAZPSAD",
        "swords",
        morphs=["O", "NAZPSAD"],
        meanings=meanings,
    )
    word_service = FakeWordService(
        results_by_word={"ONAZPSAD": _word_result("ONAZPSAD", candidate)},
    )
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=TranslationMemoryRepository(tmp_path / "quantity.sqlite3"),
    )

    result = service.translate_phrase("ONAZPSAD", top_k=1, llm=False)

    assert result["rendered_translation"] == "5 swords"
    assert "5 swords" in result["footnoted_translation"]


def test_multiclause_phrase_translates_clauses_independently(
    tmp_path: Path,
) -> None:
    """Split semicolon/colon/comma clauses before parse search and offset footnotes."""

    word_service = FakeWordService(
        results_by_word={
            "AL": _word_result("AL", _phrase_candidate_for_gloss("AL", "first")),
            "BE": _word_result("BE", _phrase_candidate_for_gloss("BE", "second")),
            "GA": _word_result("GA", _phrase_candidate_for_gloss("GA", "third")),
            "DE": _word_result("DE", _phrase_candidate_for_gloss("DE", "fourth")),
        },
    )
    service = PhraseTranslationService(
        word_service=word_service,
        memory_repository=TranslationMemoryRepository(tmp_path / "clauses.sqlite3"),
    )

    result = service.translate_phrase("AL BE, GA DE: AL GA", top_k=1, llm=False)

    assert result["tokens"] == ["AL", "BE", "GA", "DE", "AL", "GA"]
    assert len(result["clause_translations"]) == 3
    assert [
        clause["clause_phrase"]
        for clause in result["clause_translations"]
    ] == ["AL BE", "GA DE", "AL GA"]
    assert [
        (relation["left_index"], relation["right_index"])
        for relation in result["chosen_parse"]["relations"]
    ] == [(0, 1), (2, 3), (4, 5)]
    assert all(
        (relation["left_index"], relation["right_index"]) not in {(1, 2), (3, 4)}
        for relation in result["chosen_parse"]["relations"]
    )
    assert [note["index"] for note in result["translation_footnotes"]] == [
        1,
        2,
        3,
        4,
        5,
        6,
    ]
    assert "[^6]" in result["footnoted_translation"]
    assert result["rendered_translation"] == "first second; third fourth; first third"


def test_translation_cli_registers_translate_phrase_command() -> None:
    """Expose the new phrase-translation command through the public CLI parser."""
    parser = translation_cli.build_parser()
    args = parser.parse_args(["translate-phrase", "ol sonf vorsg"])

    assert args.command == "translate-phrase"
    assert args.phrase == "ol sonf vorsg"
    assert args.handler == translation_cli._run_translate_phrase
    assert args.use_memory is False
    assert args.update_memory is False


def test_translation_cli_memory_flags_are_opt_in_for_phrase() -> None:
    """Require explicit phrase flags before memory can read or write."""

    parser = translation_cli.build_parser()
    default_args = parser.parse_args(["translate-phrase", "ol sonf vorsg"])
    memory_args = parser.parse_args(
        [
            "translate-phrase",
            "ol sonf vorsg",
            "--use-memory",
            "--update-memory",
        ]
    )

    assert default_args.use_memory is False
    assert default_args.update_memory is False
    assert memory_args.use_memory is True
    assert memory_args.update_memory is True


def test_translation_cli_accepts_plural_no_whole_words_alias_for_phrase() -> None:
    """Support the more natural plural alias for the phrase-level whole-word flag."""
    parser = translation_cli.build_parser()
    args = parser.parse_args(
        ["translate-phrase", "ol sonf vorsg", "--no-whole-words"]
    )

    assert args.allow_whole_word is False


def test_translation_cli_accepts_llm_unknown_context_flag_for_phrase() -> None:
    """Expose the optional unknown-token context refinement switch on phrase CLI."""

    parser = translation_cli.build_parser()
    args = parser.parse_args(
        ["translate-phrase", "ol sonf vorsg", "--llm-unknown-context"]
    )

    assert args.llm_unknown_context is True


def test_translation_cli_accepts_plural_no_whole_words_alias_for_word() -> None:
    """Keep the single-word parser aligned with the phrase parser's flag alias."""
    parser = translation_cli.build_parser()
    args = parser.parse_args(["translate-word", "OL", "--no-whole-words"])

    assert args.allow_whole_word is False


def test_translation_cli_accepts_multiple_required_word_segments() -> None:
    parser = translation_cli.build_parser()

    args = parser.parse_args(
        [
            "translate-word",
            "MADRIAX",
            "--require-segment",
            "MAD",
            "AX@5",
        ]
    )

    assert args.require_segment == [["MAD", "AX@5"]]


def test_translate_word_required_root_failure_stops_before_service_or_llm(
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setattr(translation_cli, "_missing_db_paths", lambda _variants: [])
    monkeypatch.setattr(
        translation_cli,
        "_preflight_required_segments_from_config",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ValueError("Required root AX is missing")
        ),
    )
    monkeypatch.setattr(
        translation_cli,
        "_configure_llm_env",
        lambda *_args, **_kwargs: pytest.fail("LLM setup must not run"),
    )
    monkeypatch.setattr(
        translation_cli.SingleWordTranslationService,
        "from_config",
        classmethod(
            lambda cls, **_kwargs: pytest.fail(
                "Word service construction must not run"
            )
        ),
    )

    args = translation_cli.build_parser().parse_args(
        [
            "translate-word",
            "MADRIAX",
            "--require-segment",
            "AX@5",
            "--llm",
        ]
    )
    exit_code = translation_cli.translate_word_from_args(args)

    assert exit_code == 2
    assert "Required root AX is missing" in capsys.readouterr().err


def test_translation_cli_accepts_no_dictionary_for_word_and_phrase() -> None:
    """Expose the narrower dictionary-exact suppression switch on both CLIs."""
    parser = translation_cli.build_parser()

    word_args = parser.parse_args(["translate-word", "OL", "--no-dictionary"])
    phrase_args = parser.parse_args(
        ["translate-phrase", "ol sonf vorsg", "--no-dictionary"]
    )

    assert word_args.allow_dictionary is False
    assert word_args.allow_whole_word is True
    assert phrase_args.allow_dictionary is False
    assert phrase_args.allow_whole_word is True


def test_translation_cli_help_describes_blind_retranslation_semantics() -> None:
    """Document the broadened flag semantics for both word and phrase workflows.

    Once `--no-whole-word(s)` grows into the blind-retranslation switch, the
    CLI help text needs to spell out the new behavior so users understand why
    exact dictionary matches and long whole-word anchors disappear.
    """

    parser = translation_cli.build_parser()
    subparsers = next(
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    word_help = subparsers.choices["translate-word"].format_help()
    phrase_help = subparsers.choices["translate-phrase"].format_help()

    assert "Blind retranslation mode" in word_help
    assert "suppress exact dictionary" in word_help
    assert "Suppress exact dictionary matches" in word_help
    assert "Short 1-4 character DB roots" in word_help
    assert "Blind retranslation mode" in phrase_help
    assert "whole-word DB anchors longer than 4" in phrase_help
    assert "Suppress exact dictionary matches" in phrase_help


def test_candidate_finder_segment_target_uses_precomputed_definition_counts_without_reclustering(
    tmp_path: Path,
) -> None:
    """Trust precomputed clustered counts instead of reclustering inside beam search.

    Phrase translation already computes clustered definition counts upstream.
    This regression keeps `segment_target` from re-running semantic clustering
    for the same gloss buckets once those counts are available.
    """

    ngram_db = tmp_path / "ngrams.sqlite3"
    conn = sqlite3.connect(ngram_db)
    conn.execute("CREATE TABLE ngrams (ngram TEXT, total_occurrences INTEGER)")
    conn.execute("CREATE TABLE ngram_membership (ngram TEXT, canonical TEXT)")
    conn.commit()
    conn.close()

    finder = root_candidate_finder_module.MorphemeCandidateFinder(
        ngram_db_path=ngram_db,
        fasttext_model_path=tmp_path / "dummy.fasttext",
        dictionary_entries=[],
        min_n=1,
        max_n=2,
        beam_width=5,
    )

    original_cluster_definitions = root_candidate_finder_module.cluster_definitions
    root_candidate_finder_module.cluster_definitions = lambda *args, **kwargs: (_ for _ in ()).throw(  # type: ignore[assignment]
        AssertionError("segment_target should reuse provided definition counts")
    )
    try:
        parses = finder.segment_target(
            "AB",
            extra_ngrams={
                "a": [("A", 1, 1)],
                "b": [("B", 1, 1)],
            },
            restrict_to_attested=True,
            min_n=1,
            definition_counts={"A": 1, "B": 1},
            definition_glosses={
                "A": [("alpha", 0.9)],
                "B": [("beta", 0.9)],
            },
        )
    finally:
        root_candidate_finder_module.cluster_definitions = original_cluster_definitions  # type: ignore[assignment]
        finder.close()

    assert parses
    assert parses[0][0]


def test_single_word_service_caches_clustered_definition_counts_between_calls() -> None:
    """Reuse semantic cluster counts for identical gloss buckets across tokens.

    The phrase layer revisits the same morph gloss families many times. This
    cache regression keeps semantic deduplication from reclustering identical
    gloss buckets every time a token requests them.
    """

    service = SingleWordTranslationService(
        candidate_finder=FakeCandidateFinder(),
        repository=FakeRepository(evidence_by_word={}),
        llm_enabled=False,
    )
    calls: list[dict[str, list[tuple[str, float | None]]]] = []
    original_cluster_counts = translation_service_module.cluster_definition_counts

    def _fake_cluster_counts(glosses, embedder, **_kwargs):
        calls.append(copy.deepcopy(glosses))
        return {str(morph).upper(): 1 for morph in glosses}

    translation_service_module.cluster_definition_counts = _fake_cluster_counts
    try:
        first = service._cluster_definition_counts_cached(
            {"CAOS": [("earth", 0.9), ("ground", 0.8)]},
            embedder=object(),
        )
        second = service._cluster_definition_counts_cached(
            {"CAOS": [("earth", 0.9), ("ground", 0.8)]},
            embedder=object(),
        )
    finally:
        translation_service_module.cluster_definition_counts = original_cluster_counts
        service.close()

    assert first == {"CAOS": 1}
    assert second == {"CAOS": 1}
    assert len(calls) == 1


def test_repository_prewarm_translation_morphs_batches_phrase_cache_warming(
    tmp_path: Path,
) -> None:
    """Warm phrase caches in bulk so later token fetches stay query-free.

    This regression protects the new phrase-prewarm path from sliding back to
    one-query-per-morph behavior. The exact query count is less important than
    the two guarantees we care about: the warm step stays compact, and later
    fetches are true cache hits.
    """

    db_path = tmp_path / "insights.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE clusters (
            cluster_id INTEGER,
            run_id TEXT,
            ngram TEXT,
            cluster_index INTEGER,
            glossator_def TEXT,
            residual_explained REAL,
            residual_ratio REAL,
            residual_headline TEXT,
            residual_focus_prompt TEXT,
            semantic_coverage REAL,
            cohesion REAL,
            semantic_cohesion REAL,
            best_config TEXT,
            action TEXT,
            verdict TEXT
        );
        CREATE TABLE residual_details (
            residual_id INTEGER,
            cluster_id INTEGER,
            normalized TEXT,
            definition TEXT,
            coverage_ratio REAL,
            residual_ratio REAL,
            avg_confidence REAL,
            uncovered_json TEXT,
            low_conf_json TEXT
        );
        CREATE TABLE raw_defs (
            def_id INTEGER,
            cluster_id INTEGER,
            source_word TEXT,
            variant TEXT,
            definition TEXT,
            enhanced_def TEXT,
            fasttext REAL,
            similarity REAL,
            tier TEXT
        );
        CREATE TABLE root_residual_semantics (
            run_id TEXT,
            residual TEXT,
            parent_word TEXT,
            group_idx INTEGER,
            group_size INTEGER,
            glossator_def TEXT,
            glossator_prompt TEXT,
            residual_headline TEXT,
            residual_focus_prompt TEXT,
            semantic_coverage REAL,
            cohesion REAL,
            semantic_cohesion REAL,
            residual_explained REAL,
            residual_ratio REAL,
            derivational_validity REAL,
            rebuttal_resilience REAL,
            created_at TEXT
        );
        CREATE TABLE morph_hypotheses (
            hyp_id INTEGER,
            morph TEXT,
            source_word TEXT,
            anchor TEXT,
            seed_glosses TEXT,
            proposed_gloss TEXT,
            rationale TEXT,
            delta_cosine REAL,
            residual_before REAL,
            residual_after REAL,
            created_at TEXT,
            accepted INTEGER
        );
        """
    )
    accepted_payload = json.dumps(
        {
            "DEFINITION": "earth",
            "SEMANTIC_CORE": ["earth", "ground"],
            "REJECTED": False,
        }
    )
    residual_payload = json.dumps(
        {
            "DEFINITION": "earth-related",
            "SEMANTIC_CORE": ["earth"],
            "REJECTED": False,
        }
    )
    for offset, morph in enumerate(("CA", "OS"), start=1):
        conn.execute(
            """INSERT INTO clusters
               (cluster_id, run_id, ngram, cluster_index, glossator_def, residual_explained,
                residual_ratio, residual_headline, residual_focus_prompt, semantic_coverage,
                cohesion, semantic_cohesion, best_config, action, verdict)
               VALUES (?, 'run-1', ?, 0, ?, NULL, NULL, NULL, NULL, 0.9, 0.8, 0.8,
                       NULL, 'escalate', 'True')""",
            (offset, morph, accepted_payload),
        )
        conn.execute(
            """INSERT INTO root_residual_semantics
               (run_id, residual, parent_word, group_idx, group_size, glossator_def,
                glossator_prompt, residual_headline, residual_focus_prompt, semantic_coverage,
                cohesion, semantic_cohesion, residual_explained, residual_ratio,
                derivational_validity, rebuttal_resilience, created_at)
               VALUES ('run-1', ?, 'CAOS', 0, 1, ?, NULL, NULL, NULL, 0.7, 0.6, 0.6,
                       NULL, NULL, 0.5, 0.5, NULL)""",
            (morph, residual_payload),
        )
        conn.execute(
            """INSERT INTO morph_hypotheses
               (hyp_id, morph, source_word, anchor, seed_glosses, proposed_gloss,
                rationale, delta_cosine, residual_before, residual_after, created_at, accepted)
               VALUES (?, ?, 'CAOS', NULL, '[]', 'earth', NULL, 0.8, NULL, NULL, NULL, 1)""",
            (offset, morph),
        )
    conn.commit()
    conn.close()

    repository = InsightsRepository(solo_path=db_path, debate_path=None)
    statements: list[str] = []
    repository._connections["solo"].set_trace_callback(statements.append)

    repository.prewarm_translation_morphs(["CA", "OS"], variants=["solo"])

    warm_query_count = len(statements)
    statements.clear()
    repository.fetch_morph_support(["CA", "OS"], variants=["solo"])
    repository.fetch_rejected_morphs(["CA", "OS"], variants=["solo"])
    repository.fetch_accepted_definition_counts(["CA", "OS"], variants=["solo"])
    repository.fetch_accepted_definition_glosses(["CA", "OS"], variants=["solo"])
    cache_hit_query_count = len(statements)
    repository.close()

    assert warm_query_count <= 10
    assert cache_hit_query_count == 0
