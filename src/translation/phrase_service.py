from __future__ import annotations

"""Phrase-level translation built on top of the single-word translator.

This module upgrades translation from isolated word glossing to a global,
phrase-level search. Each token first receives one or more algorithmic
single-word analyses; the phrase layer then scores combinations of those
analyses jointly so anchors, unknown words, and local structure can constrain
each other before any optional LLM rendering happens.
"""

import copy
import re
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Protocol

from enochian_lm.common.config import get_config_paths

from .llm_synthesis import (
    DEFAULT_LLM_CONTEXT,
    PhraseRenderBundleResult,
    PhraseRenderResult,
    _build_footnoted_translation,
    _build_phrase_footnote_fallback,
    refine_unknown_phrase_tokens,
    render_phrase_bundle,
    render_phrase_lay_translation,
    render_phrase_translation,
)
from .fnp import (
    PhraseFNPAnalysis,
    analyze_phrase_fnp_sequence,
    phrase_fnp_analysis,
    role_hint_from_fnp,
)
from .memory import NullTranslationMemoryRepository, TranslationMemoryRepository
from .placeholder_glosses import (
    clean_translation_gloss,
    is_meta_linguistic_gloss,
    is_numeric_meta_gloss,
    numeric_meta_digits,
    normalize_semantic_terms,
    numeric_meta_gloss_matches_token,
    root_term_fallback_gloss,
    sanitize_human_gloss,
    specific_gloss_from_definition_and_semantic_core,
    translation_surface_has_diagnostic_metalanguage,
    unresolved_token_gloss,
)
from .repository import WordEvidence
from .segment_constraints import (
    RequiredSegment,
    constraints_by_token,
    preflight_required_root_support,
    serialize_required_segments,
)
from .service import SingleWordTranslationService
from .strategies import compose_semantic_bundle, extract_definition_candidates


_BLIND_DICTIONARY_RESCUE_NOTE = (
    "Blind mode dictionary rescue used the exact dictionary entry because the "
    "surviving decomposition gloss stayed too weak for human-facing output."
)

_FUNCTION_PROFILE_CANONICAL_GLOSSES: dict[str, str] = {
    "conjunction": "and",
    "relative": "that",
    "within_self": "within itself",
    "locative": "in",
    "imperative_existential": "let there be",
    "feminine_locative_possessive": "her",
}

_GLOSS_ALIGNMENT_STOPWORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "into",
    "is",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "there",
    "to",
    "upon",
    "with",
}

_WEAK_PRIMARY_RESCUE_GLOSSES = {
    "and",
    "being",
    "brightness",
    "entity",
    "existence",
    "her",
    "identity",
    "in",
    "light",
    "position",
    "power",
    "source",
    "state",
    "that",
    "thing",
    "transformation",
}


def _safe_number(value: object, *, default: float) -> float:
    """Coerce payload values into floats at phrase-service boundaries.

    Phrase translation consumes real word-service payloads and compact test
    doubles. This helper keeps optional FNP fields tolerant of missing or
    stringified numeric values without spreading try/except blocks through the
    parser.
    """

    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return default
    return default


class PhraseProgressReporter(Protocol):
    """Describe the phrase-stage status interface used by the CLI renderer.

    Phrase translation performs several deterministic steps around the optional
    LLM calls. Keeping those stage updates behind a small protocol lets the
    service report progress without depending on the CLI implementation.
    """

    def stage(self, message: str, **metadata: object) -> None: ...

    def llm_status(self, event: dict[str, object]) -> None: ...

    def done(self) -> None: ...
from .tokenization import tokenize_words


@dataclass(slots=True)
class PhraseTokenCandidate:
    """Represent one phrase-level lexical reading for a token."""

    token: str
    rank: int
    analysis_type: str
    definition: str | None
    raw_definition: str | None
    alternates: list[str]
    confidence: float
    score: float
    role_hint: str
    translation_gloss: str | None = None
    selected_source: str = "unknown"
    definition_trace: dict[str, object] = field(default_factory=dict)
    decision_trace: dict[str, object] = field(default_factory=dict)
    chosen_in_parse: bool = False
    morphs: list[str] = field(default_factory=list)
    morph_sources: list[dict[str, object]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    semantic_bundle: list[dict[str, object]] = field(default_factory=list)
    bundle_surface_gloss: str | None = None
    bundle_head_gloss: str | None = None
    bundle_function_profile: str = "unknown"
    bundle_coherence_score: float = 0.0
    blind_mode_whole_word_rescue: bool = False
    blind_mode_rescue_note: str | None = None
    dictionary_rescue_gloss: str | None = None
    dictionary_rescue_note: str | None = None
    weak_fallback_gloss: str | None = None
    weak_fallback_note: str | None = None
    fnp_profile: dict[str, float] = field(default_factory=dict)
    fnp_function: str = "unknown"
    fnp_function_hypotheses: list[dict[str, object]] = field(default_factory=list)
    fnp_confidence: float = 0.0
    fnp_warnings: list[str] = field(default_factory=list)
    head_analysis: dict[str, object] = field(default_factory=dict)
    root_group_alignments: list[dict[str, object]] = field(default_factory=list)


@dataclass(slots=True)
class PhraseRelation:
    """Describe a lightweight structural relation between adjacent tokens."""

    left_index: int
    right_index: int
    relation: str
    direction: str
    score: float


@dataclass(slots=True)
class PhraseParseCandidate:
    """Carry one globally scored candidate parse for an input phrase."""

    rank: int
    score: float
    token_choices: list[PhraseTokenCandidate] = field(default_factory=list)
    relations: list[PhraseRelation] = field(default_factory=list)
    translation_skeleton: str = ""
    phrase_function_sequence: list[dict[str, object]] = field(default_factory=list)
    grammar_score: float = 0.0
    grammar_evidence: list[str] = field(default_factory=list)
    grammar_warnings: list[str] = field(default_factory=list)


class PhraseTranslationService:
    """Coordinate token analysis, global phrase search, and memory updates."""

    def __init__(
        self,
        *,
        word_service: SingleWordTranslationService,
        memory_repository: TranslationMemoryRepository | NullTranslationMemoryRepository | None = None,
        use_memory: bool = False,
        llm_renderer: Callable[[dict[str, object], dict[str, object]], PhraseRenderResult] = render_phrase_translation,
        lay_renderer: Callable[[dict[str, object], dict[str, object]], PhraseRenderResult] = render_phrase_lay_translation,
        bundle_renderer: Callable[[dict[str, object], dict[str, object]], PhraseRenderBundleResult] | None = None,
        unknown_token_refiner: Callable[[dict[str, object], dict[str, object]], dict[str, object]] | None = refine_unknown_phrase_tokens,
    ) -> None:
        self.word_service = word_service
        self.memory_repository = memory_repository or NullTranslationMemoryRepository()
        self.use_memory = bool(use_memory)
        self.llm_renderer = llm_renderer
        self.lay_renderer = lay_renderer
        self.unknown_token_refiner = unknown_token_refiner
        if bundle_renderer is not None:
            self.bundle_renderer = bundle_renderer
        elif (
            llm_renderer is render_phrase_translation
            and lay_renderer is render_phrase_lay_translation
        ):
            self.bundle_renderer = render_phrase_bundle
        else:
            self.bundle_renderer = None

    @classmethod
    def from_config(
        cls,
        *,
        variants: Iterable[str] | None = None,
        llm_enabled: bool = False,
        llm_use_remote: bool = False,
        memory_db: Path | None = None,
        use_memory: bool = False,
        update_memory: bool = False,
    ) -> "PhraseTranslationService":
        """Build a phrase service without opening memory unless explicitly enabled.

        Translation memory is deliberately opt-in so evaluation runs are not
        influenced by provisional guesses from earlier experiments. A persistent
        repository is opened only for memory lookup or memory update requests.
        """
        paths = get_config_paths()
        memory_enabled = bool(use_memory or update_memory)
        memory_repository = (
            TranslationMemoryRepository(memory_db or Path(paths["translation_memory"]))
            if memory_enabled
            else NullTranslationMemoryRepository()
        )
        return cls(
            word_service=SingleWordTranslationService.from_config(
                variants=variants,
                llm_enabled=llm_enabled,
                llm_use_remote=llm_use_remote,
            ),
            memory_repository=memory_repository,
            use_memory=bool(use_memory),
        )

    def close(self) -> None:
        self.word_service.close()
        self.memory_repository.close()

    def __enter__(self) -> "PhraseTranslationService":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def translate_phrase(
        self,
        phrase: str,
        *,
        variants: Iterable[str] | None = None,
        strategy: str = "prefer-balance",
        top_k: int = 3,
        llm: bool | None = None,
        llm_context: str | None = None,
        llm_unknown_context: bool = False,
        use_memory: bool | None = None,
        memory_update: bool = False,
        evidence_mode: SingleWordTranslationService.EvidenceMode = SingleWordTranslationService.EvidenceMode.ALL,
        weight_enabled: bool = True,
        allow_whole_word: bool = True,
        allow_dictionary: bool = True,
        with_root_groups: bool = False,
        use_root_groups_for_ranking: bool = False,
        speculative: bool = True,
        speculative_profile: str = "default",
        translation_profile: str = "default",
        progress_reporter: PhraseProgressReporter | None = None,
        required_segments: Sequence[RequiredSegment] | None = None,
    ) -> dict[str, object]:
        """Translate one phrase, splitting semicolon/colon clauses first.

        Semicolons and colons mark strong clause boundaries in the source
        material. Translating each clause independently prevents long phrases
        from inventing relations across those boundaries, then this wrapper
        composes the clause results back into the existing top-level payload.
        """

        normalized_phrase = (phrase or "").strip()
        if not normalized_phrase:
            raise ValueError("Phrase must be a non-empty string.")
        active_required_segments = list(required_segments or ())
        source_tokens = tokenize_words(normalized_phrase)
        self._validate_phrase_required_segments(
            source_tokens,
            active_required_segments,
            allow_whole_word=allow_whole_word,
        )
        active_variants = list(variants) if variants else self.word_service.active_variants
        if active_required_segments:
            preflight_required_root_support(
                self.word_service.repository,
                active_required_segments,
                variants=active_variants or self.word_service.repository.variants,
                dictionary_enabled=allow_dictionary,
                dictionary_entries=self.word_service.candidate_finder.dictionary,
            )
        clauses = self._split_phrase_clauses(normalized_phrase)
        if len(clauses) > 1:
            clause_required_segments = self._required_segments_by_clause(
                clauses,
                active_required_segments,
            )
            clause_results = [
                self._translate_phrase_single_clause(
                    clause,
                    variants=variants,
                    strategy=strategy,
                    top_k=top_k,
                    llm=llm,
                    llm_context=llm_context,
                    llm_unknown_context=llm_unknown_context,
                    use_memory=use_memory,
                    memory_update=memory_update,
                    evidence_mode=evidence_mode,
                    weight_enabled=weight_enabled,
                    allow_whole_word=allow_whole_word,
                    allow_dictionary=allow_dictionary,
                    with_root_groups=with_root_groups,
                    use_root_groups_for_ranking=use_root_groups_for_ranking,
                    speculative=speculative,
                    speculative_profile=speculative_profile,
                    translation_profile=translation_profile,
                    progress_reporter=progress_reporter,
                    required_segments=clause_required_segments[index],
                )
                for index, clause in enumerate(clauses)
            ]
            composed = self._compose_clause_results(
                normalized_phrase,
                clauses,
                clause_results,
            )
            composed["required_segments"] = serialize_required_segments(
                active_required_segments
            )
            return composed
        return self._translate_phrase_single_clause(
            normalized_phrase,
            variants=variants,
            strategy=strategy,
            top_k=top_k,
            llm=llm,
            llm_context=llm_context,
            llm_unknown_context=llm_unknown_context,
            use_memory=use_memory,
            memory_update=memory_update,
            evidence_mode=evidence_mode,
            weight_enabled=weight_enabled,
            allow_whole_word=allow_whole_word,
            allow_dictionary=allow_dictionary,
            with_root_groups=with_root_groups,
            use_root_groups_for_ranking=use_root_groups_for_ranking,
            speculative=speculative,
            speculative_profile=speculative_profile,
            translation_profile=translation_profile,
            progress_reporter=progress_reporter,
            required_segments=active_required_segments,
        )

    def _translate_phrase_single_clause(
        self,
        phrase: str,
        *,
        variants: Iterable[str] | None = None,
        strategy: str = "prefer-balance",
        top_k: int = 3,
        llm: bool | None = None,
        llm_context: str | None = None,
        llm_unknown_context: bool = False,
        use_memory: bool | None = None,
        memory_update: bool = False,
        evidence_mode: SingleWordTranslationService.EvidenceMode = SingleWordTranslationService.EvidenceMode.ALL,
        weight_enabled: bool = True,
        allow_whole_word: bool = True,
        allow_dictionary: bool = True,
        with_root_groups: bool = False,
        use_root_groups_for_ranking: bool = False,
        speculative: bool = True,
        speculative_profile: str = "default",
        translation_profile: str = "default",
        progress_reporter: PhraseProgressReporter | None = None,
        required_segments: Sequence[RequiredSegment] | None = None,
    ) -> dict[str, object]:
        """Translate a phrase and expose both technical and layman-readable outputs.

        The phrase parser still chooses candidates through deterministic token
        analysis and global parse scoring. Once that source-of-truth parse is
        selected, this method can optionally add a constrained render and now
        always tries to add a separate lay translation so downstream consumers
        can inspect the technical read and the plain-English paraphrase side by
        side.
        """
        normalized_phrase = (phrase or "").strip()
        if not normalized_phrase:
            raise ValueError("Phrase must be a non-empty string.")

        tokens = tokenize_words(normalized_phrase)
        if not tokens:
            raise ValueError("Phrase must contain at least one alphabetic token.")
        required_by_token = constraints_by_token(required_segments)

        llm_enabled = self.word_service.llm_enabled if llm is None else bool(llm)
        memory_lookup_enabled = self.use_memory if use_memory is None else bool(use_memory)
        active_variants = list(variants) if variants else self.word_service.active_variants
        candidate_matrix: list[list[PhraseTokenCandidate]] = []
        token_payloads: list[dict[str, object]] = []
        footnoted_translation = ""
        translation_footnotes: list[dict[str, object]] = []
        word_result_cache: dict[
            tuple[str, tuple[tuple[str, int, int], ...]],
            dict[str, object],
        ] = {}

        self._prewarm_phrase_evidence(
            tokens=tokens,
            variants=active_variants,
            evidence_mode=evidence_mode,
        )

        self._report_progress(
            progress_reporter,
            "Preparing phrase translation...",
            stage_id="prepare",
        )
        for token_index, token in enumerate(tokens):
            token_required_segments = [
                constraint.word_local()
                for constraint in required_by_token.get(token_index, [])
            ]
            self._report_progress(
                progress_reporter,
                f"Analyzing token {token_index + 1}/{len(tokens)}: {token.upper()}",
                stage_id="token_analysis",
                current=token_index + 1,
                total=len(tokens),
                token=token.upper(),
            )
            cache_key = (
                token.upper(),
                tuple(
                    (constraint.segment, constraint.start, constraint.end)
                    for constraint in token_required_segments
                ),
            )
            cached_result = word_result_cache.get(cache_key)
            if cached_result is None:
                cached_result = self.word_service.translate_word(
                    token,
                    variants=active_variants,
                    strategy=strategy,
                    top_k=top_k,
                    llm=False,
                    llm_context=llm_context,
                    evidence_mode=evidence_mode,
                    weight_enabled=weight_enabled,
                    allow_whole_word=allow_whole_word,
                    allow_dictionary=allow_dictionary,
                    use_beam_search=True,
                    with_root_groups=bool(use_root_groups_for_ranking),
                    use_root_groups_for_ranking=bool(use_root_groups_for_ranking),
                    speculative=bool(speculative),
                    speculative_compete=bool(speculative),
                    speculative_profile=speculative_profile,
                    translation_profile=translation_profile,
                    required_segments=token_required_segments,
                )
                word_result_cache[cache_key] = copy.deepcopy(cached_result)
            word_result = copy.deepcopy(cached_result)
            token_candidates = self._token_candidates_from_word_result(
                token,
                word_result,
                top_k=top_k,
                allow_whole_word=allow_whole_word,
            )
            if not token_candidates:
                fallback_candidates = (
                    self._fallback_token_candidates(token)
                    if memory_lookup_enabled and not token_required_segments
                    else []
                )
                if fallback_candidates:
                    token_candidates = fallback_candidates
                else:
                    diagnostics = word_result.get("diagnostics")
                    mode = "Blind phrase translation" if not allow_whole_word else "Phrase translation"
                    raise RuntimeError(
                        f"{mode} could not resolve token "
                        f"{token.upper()} through decomposition. Diagnostics: {diagnostics!r}"
                    )
            candidate_matrix.append(token_candidates)
            token_payloads.append(
                {
                    "token": token,
                    "candidates": [asdict(candidate) for candidate in token_candidates],
                    "word_result": word_result,
                }
            )

        self._report_progress(
            progress_reporter,
            "Building and scoring parse candidates...",
            stage_id="parse_search",
        )
        parse_candidates = self._build_parse_candidates(
            tokens,
            candidate_matrix,
            top_k=max(3, top_k),
        )
        chosen_parse = parse_candidates[0] if parse_candidates else None
        if chosen_parse is not None:
            self._annotate_chosen_parse_traces(
                tokens=tokens,
                token_payloads=token_payloads,
                chosen_parse=chosen_parse,
            )
            if with_root_groups or use_root_groups_for_ranking:
                self._attach_root_group_context_to_chosen_parse(
                    chosen_parse=chosen_parse,
                    token_payloads=token_payloads,
                    variants=active_variants,
                    use_for_ranking=use_root_groups_for_ranking,
                )
        llm_logging_context = self._llm_logging_context(active_variants)
        unknown_context_enabled = llm_enabled and bool(llm_unknown_context)
        unknown_context_applied = False
        unknown_context_updates: list[dict[str, object]] = []
        unknown_context_warnings: list[str] = []
        if (
            unknown_context_enabled
            and chosen_parse is not None
            and self.unknown_token_refiner is not None
        ):
            self._report_progress(
                progress_reporter,
                "Refining unknown token glosses with phrase context...",
                stage_id="unknown_context_refine",
            )
            refinement = self._apply_unknown_token_context_refinement(
                phrase=normalized_phrase,
                chosen_parse=chosen_parse,
                llm_context=llm_context,
                progress_reporter=progress_reporter,
                llm_logging_context=llm_logging_context,
            )
            unknown_context_applied = bool(refinement.get("applied"))
            raw_updates = refinement.get("updates")
            if isinstance(raw_updates, list):
                unknown_context_updates = [
                    dict(update) for update in raw_updates if isinstance(update, Mapping)
                ]
            raw_warnings = refinement.get("warnings")
            if isinstance(raw_warnings, list):
                unknown_context_warnings = [
                    str(warning).strip()
                    for warning in raw_warnings
                    if isinstance(warning, str) and warning.strip()
                ]

        rendered_translation = chosen_parse.translation_skeleton if chosen_parse else ""
        render_reasoning = "Algorithmic phrase rendering only."
        render_confidence = 0.0
        render_warnings: list[str] = []
        lay_translation = rendered_translation
        lay_reasoning = "Lay translation fell back to the algorithmic phrase skeleton."
        lay_confidence = 0.0
        poetic_translation = ""
        poetic_reasoning = ""
        poetic_confidence: float | None = None
        interpretive_translation = ""
        interpretive_reasoning = ""
        interpretive_confidence: float | None = None
        lay_warnings: list[str] = []
        contextual_lay_translation = lay_translation
        contextual_lay_reasoning = lay_reasoning
        contextual_lay_confidence = lay_confidence
        contextual_poetic_translation = poetic_translation
        contextual_poetic_reasoning = poetic_reasoning
        contextual_poetic_confidence: float | None = poetic_confidence
        contextual_selected_parse_rank = 1
        if chosen_parse is not None:
            render_confidence = self._parse_confidence(chosen_parse)
            lay_confidence = render_confidence
        render_payload = (
            self._phrase_bundle_payload(
                normalized_phrase,
                chosen_parse,
                parse_candidates=parse_candidates,
            )
            if chosen_parse is not None
            else None
        )
        if llm_enabled and render_payload is not None and self.bundle_renderer is not None:
            self._report_progress(
                progress_reporter,
                "Rendering phrase translations and footnotes...",
                stage_id="render_bundle",
            )
            bundle_context = {
                "phrase": normalized_phrase,
                "llm_context": llm_context or DEFAULT_LLM_CONTEXT,
                "use_remote": self.word_service.llm_use_remote,
                "confidence": render_confidence,
                "progress_reporter": progress_reporter,
                "progress_label": "Rendering phrase translations and footnotes",
                "progress_stage_id": "render_bundle",
                **llm_logging_context,
            }
            bundled = self.bundle_renderer(render_payload, bundle_context)
            rendered_translation = (
                bundled.technical_translation or rendered_translation
            )
            render_reasoning = bundled.technical_reasoning
            render_confidence = bundled.technical_confidence
            render_warnings = list(bundled.warnings)
            lay_translation = bundled.lay_translation or rendered_translation
            lay_reasoning = bundled.lay_reasoning
            lay_confidence = bundled.lay_confidence
            poetic_translation = bundled.poetic_translation or bundled.interpretive_translation or ""
            poetic_reasoning = bundled.poetic_reasoning or bundled.interpretive_reasoning
            poetic_confidence = bundled.poetic_confidence or bundled.interpretive_confidence
            interpretive_translation = bundled.interpretive_translation or poetic_translation
            interpretive_reasoning = bundled.interpretive_reasoning or poetic_reasoning
            interpretive_confidence = bundled.interpretive_confidence or poetic_confidence
            contextual_lay_translation = (
                bundled.contextual_lay_translation or lay_translation
            )
            contextual_lay_reasoning = (
                bundled.contextual_lay_reasoning or lay_reasoning
            )
            contextual_lay_confidence = (
                bundled.contextual_lay_confidence
                if bundled.contextual_lay_confidence is not None
                else lay_confidence
            )
            contextual_poetic_translation = (
                bundled.contextual_poetic_translation
                or bundled.contextual_interpretive_translation
                or poetic_translation
            )
            contextual_poetic_reasoning = (
                bundled.contextual_poetic_reasoning
                or bundled.contextual_interpretive_reasoning
                or poetic_reasoning
            )
            contextual_poetic_confidence = (
                bundled.contextual_poetic_confidence
                or bundled.contextual_interpretive_confidence
                or poetic_confidence
            )
            contextual_selected_parse_rank = (
                int(bundled.contextual_selected_parse_rank)
                if isinstance(bundled.contextual_selected_parse_rank, int)
                and bundled.contextual_selected_parse_rank > 0
                else 1
            )
            lay_warnings = list(bundled.warnings)
            footnoted_translation = bundled.footnoted_translation or ""
            raw_footnotes = bundled.translation_footnotes
            translation_footnotes = (
                list(raw_footnotes)
                if isinstance(raw_footnotes, list)
                else []
            )
        else:
            if llm_enabled and chosen_parse is not None:
                self._report_progress(
                    progress_reporter,
                    "Rendering technical translation...",
                    stage_id="technical_render",
                )
                render_context = {
                    "phrase": normalized_phrase,
                    "llm_context": llm_context or DEFAULT_LLM_CONTEXT,
                    "use_remote": self.word_service.llm_use_remote,
                    "confidence": render_confidence,
                    "progress_reporter": progress_reporter,
                    "progress_label": "Rendering technical translation",
                    "progress_stage_id": "technical_render",
                    **llm_logging_context,
                }
                rendered = self.llm_renderer(
                    render_payload,
                    render_context,
                )
                rendered_translation = rendered.rendered_translation or rendered_translation
                render_reasoning = rendered.reasoning
                render_confidence = rendered.confidence
                render_warnings = list(rendered.warnings)
        if (
            llm_enabled
            and render_payload is not None
            and not (self.bundle_renderer is not None)
        ):
            self._report_progress(
                progress_reporter,
                "Rendering lay translation and footnotes...",
                stage_id="lay_render",
            )
            lay_context = {
                "phrase": normalized_phrase,
                "llm_context": llm_context or DEFAULT_LLM_CONTEXT,
                "use_remote": self.word_service.llm_use_remote,
                "confidence": render_confidence,
                "progress_reporter": progress_reporter,
                "progress_label": "Rendering lay translation and footnotes",
                "progress_stage_id": "lay_render",
                **llm_logging_context,
            }
            lay_rendered = self.lay_renderer(
                render_payload,
                lay_context,
            )
            lay_translation = lay_rendered.rendered_translation or rendered_translation
            lay_reasoning = lay_rendered.reasoning
            lay_confidence = lay_rendered.confidence
            lay_warnings = list(lay_rendered.warnings)
            footnoted_translation = lay_rendered.footnoted_translation or ""
            raw_footnotes = lay_rendered.translation_footnotes
            translation_footnotes = (
                list(raw_footnotes)
                if isinstance(raw_footnotes, list)
                else []
            )

        if render_payload is not None and (
            not footnoted_translation.strip() or not translation_footnotes
        ):
            footnoted_translation, translation_footnotes = _build_phrase_footnote_fallback(
                render_payload
            )

        memory_updates: list[dict[str, object]] = []
        if memory_update and chosen_parse is not None:
            self._report_progress(
                progress_reporter,
                "Recording provisional memory updates...",
                stage_id="memory_updates",
            )
            for index, candidate in enumerate(chosen_parse.token_choices):
                if candidate.analysis_type != "provisional":
                    continue
                glosses = [
                    gloss for gloss in [candidate.definition, *candidate.alternates]
                    if isinstance(gloss, str) and gloss.strip()
                ]
                update = self.memory_repository.record_observation(
                    word=candidate.token,
                    phrase=normalized_phrase,
                    role_hint=candidate.role_hint,
                    glosses=glosses,
                    confidence=candidate.confidence,
                    left_neighbor=tokens[index - 1] if index > 0 else None,
                    right_neighbor=tokens[index + 1] if index + 1 < len(tokens) else None,
                )
                if (
                    update.get("best_gloss") is None
                    and isinstance(candidate.weak_fallback_gloss, str)
                    and candidate.weak_fallback_gloss.strip()
                ):
                    update["display_gloss"] = candidate.weak_fallback_gloss
                    if (
                        isinstance(candidate.weak_fallback_note, str)
                        and candidate.weak_fallback_note.strip()
                    ):
                        update["display_note"] = candidate.weak_fallback_note
                memory_updates.append(update)

        result_payload = {
            "phrase": normalized_phrase,
            "tokens": tokens,
            "required_segments": serialize_required_segments(required_segments),
            "variants_queried": active_variants or self.word_service.repository.variants,
            "strategy": strategy,
            "evidence_mode": evidence_mode.value,
            "weighting_enabled": weight_enabled,
            "dictionary_enabled": allow_dictionary,
            "translation_profile": translation_profile,
            "llm_enabled": llm_enabled,
            "llm_mode": (
                "remote"
                if llm_enabled and self.word_service.llm_use_remote
                else "local"
                if llm_enabled
                else None
            ),
            "llm_context": llm_context or DEFAULT_LLM_CONTEXT,
            "llm_unknown_context_enabled": unknown_context_enabled,
            "llm_unknown_context_applied": unknown_context_applied,
            "llm_unknown_context_updates": unknown_context_updates,
            "llm_unknown_context_warnings": unknown_context_warnings,
            "translation_memory_enabled": memory_lookup_enabled,
            "translation_memory_update_enabled": bool(memory_update),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "token_analyses": token_payloads,
            "parse_candidates": [asdict(candidate) for candidate in parse_candidates],
            "chosen_parse": asdict(chosen_parse) if chosen_parse is not None else None,
            "rendered_translation": rendered_translation,
            "render_reasoning": render_reasoning,
            "render_confidence": render_confidence,
            "render_warnings": render_warnings,
            "lay_translation": lay_translation,
            "lay_reasoning": lay_reasoning,
            "lay_confidence": lay_confidence,
            "poetic_translation": poetic_translation,
            "poetic_reasoning": poetic_reasoning,
            "poetic_confidence": poetic_confidence,
            "contextual_lay_translation": contextual_lay_translation or lay_translation,
            "contextual_lay_reasoning": contextual_lay_reasoning or lay_reasoning,
            "contextual_lay_confidence": (
                contextual_lay_confidence
                if contextual_lay_confidence is not None
                else lay_confidence
            ),
            "contextual_poetic_translation": (
                contextual_poetic_translation or poetic_translation
            ),
            "contextual_poetic_reasoning": (
                contextual_poetic_reasoning or poetic_reasoning
            ),
            "contextual_poetic_confidence": (
                contextual_poetic_confidence
                if contextual_poetic_confidence is not None
                else poetic_confidence
            ),
            "contextual_selected_parse_rank": contextual_selected_parse_rank,
            "interpretive_translation": interpretive_translation,
            "interpretive_reasoning": interpretive_reasoning,
            "interpretive_confidence": interpretive_confidence,
            "lay_warnings": lay_warnings,
            "footnoted_translation": footnoted_translation,
            "translation_footnotes": translation_footnotes,
            "lay_translation_mode": (
                "remote"
                if llm_enabled and chosen_parse is not None and self.word_service.llm_use_remote
                else "local"
                if llm_enabled and chosen_parse is not None
                else None
            ),
            "memory_updates": memory_updates,
        }
        self._apply_translation_surface_guard(
            result_payload,
            chosen_parse=chosen_parse,
        )
        return result_payload

    @staticmethod
    def _validate_phrase_required_segments(
        tokens: Sequence[str],
        constraints: Sequence[RequiredSegment],
        *,
        allow_whole_word: bool,
    ) -> None:
        """Validate resolved global token spans before phrase prewarming."""

        for constraint in constraints:
            if constraint.token_index < 0 or constraint.token_index >= len(tokens):
                raise ValueError(
                    f"Required segment targets missing token {constraint.token_index}."
                )
            token = tokens[constraint.token_index].upper()
            if (
                constraint.start < 0
                or constraint.end != constraint.start + len(constraint.segment)
                or constraint.end > len(token)
                or token[constraint.start : constraint.end] != constraint.segment
            ):
                raise ValueError(
                    f"Required segment {constraint.segment}@{constraint.start} "
                    f"does not match token {constraint.token_index} ({token})."
                )
            if (
                not allow_whole_word
                and constraint.start == 0
                and constraint.end == len(token)
            ):
                raise ValueError(
                    "A full-token required segment conflicts with --no-whole-word."
                )

    @staticmethod
    def _required_segments_by_clause(
        clauses: Sequence[str],
        constraints: Sequence[RequiredSegment],
    ) -> list[list[RequiredSegment]]:
        """Rebase global token indexes for independently translated clauses."""

        grouped: list[list[RequiredSegment]] = []
        token_offset = 0
        for clause in clauses:
            token_count = len(tokenize_words(clause))
            clause_end = token_offset + token_count
            grouped.append(
                [
                    replace(
                        constraint,
                        token_index=constraint.token_index - token_offset,
                    )
                    for constraint in constraints
                    if token_offset <= constraint.token_index < clause_end
                ]
            )
            token_offset = clause_end
        return grouped

    @staticmethod
    def _apply_translation_surface_guard(
        payload: dict[str, object],
        *,
        chosen_parse: PhraseParseCandidate | None,
    ) -> None:
        """Scrub rendered translation fields after deterministic/LLM rendering.

        LLMs and weak fallback paths can still echo diagnostic prose even after
        candidate selection has preserved it only as trace data. This final
        guard replaces contaminated rendered fields with the deterministic
        skeleton or token-level translation glosses while leaving provenance
        fields untouched.
        """

        warnings: list[str] = []
        fallback = PhraseTranslationService._surface_guard_fallback(
            payload,
            chosen_parse=chosen_parse,
        )
        translation_fields = (
            "rendered_translation",
            "lay_translation",
            "poetic_translation",
            "contextual_lay_translation",
            "contextual_poetic_translation",
            "interpretive_translation",
        )
        for field in translation_fields:
            value = payload.get(field)
            if not isinstance(value, str) or not value.strip():
                continue
            if not translation_surface_has_diagnostic_metalanguage(value):
                continue
            payload[field] = fallback or ""
            warnings.append(
                f"Replaced diagnostic metalanguage in {field} with safe token glosses."
            )

        footnotes = payload.get("translation_footnotes")
        if isinstance(footnotes, list):
            replacements = PhraseTranslationService._surface_guard_token_glosses(
                payload,
                chosen_parse=chosen_parse,
            )
            changed = False
            for note in footnotes:
                if not isinstance(note, dict):
                    continue
                rendered = note.get("rendered_text")
                if not isinstance(rendered, str) or not rendered.strip():
                    continue
                if not translation_surface_has_diagnostic_metalanguage(rendered):
                    continue
                token = str(note.get("source_token") or "").upper()
                note["rendered_text"] = replacements.get(token) or fallback or "unresolved"
                changed = True
                warnings.append(
                    f"Replaced diagnostic metalanguage in footnote for {token or 'token'}."
                )
            if changed:
                payload["footnoted_translation"] = _build_footnoted_translation(
                    [note for note in footnotes if isinstance(note, Mapping)]
                )

        if not warnings:
            return
        existing = payload.get("translation_surface_guard_warnings")
        merged = [
            str(item)
            for item in existing
            if isinstance(item, str)
        ] if isinstance(existing, Sequence) and not isinstance(existing, (str, bytes)) else []
        for warning in warnings:
            if warning not in merged:
                merged.append(warning)
        payload["translation_surface_guard_warnings"] = merged
        render_warnings = payload.setdefault("render_warnings", [])
        if isinstance(render_warnings, list):
            for warning in warnings:
                if warning not in render_warnings:
                    render_warnings.append(warning)

    @staticmethod
    def _surface_guard_fallback(
        payload: Mapping[str, object],
        *,
        chosen_parse: PhraseParseCandidate | None,
    ) -> str | None:
        """Return the safest whole-phrase replacement for contaminated output."""

        if chosen_parse is not None and chosen_parse.translation_skeleton.strip():
            skeleton = chosen_parse.translation_skeleton.strip()
            if not translation_surface_has_diagnostic_metalanguage(skeleton):
                return skeleton
        chosen_payload = payload.get("chosen_parse")
        if isinstance(chosen_payload, Mapping):
            skeleton = str(chosen_payload.get("translation_skeleton") or "").strip()
            if skeleton and not translation_surface_has_diagnostic_metalanguage(skeleton):
                return skeleton
        token_glosses = PhraseTranslationService._surface_guard_token_glosses(
            payload,
            chosen_parse=chosen_parse,
        )
        joined = " ".join(gloss for gloss in token_glosses.values() if gloss).strip()
        if joined and not translation_surface_has_diagnostic_metalanguage(joined):
            return joined
        return None

    @staticmethod
    def _surface_guard_token_glosses(
        payload: Mapping[str, object],
        *,
        chosen_parse: PhraseParseCandidate | None,
    ) -> dict[str, str]:
        """Return token-to-safe-gloss mappings for surface guard repairs."""

        glosses: dict[str, str] = {}
        if chosen_parse is not None:
            for candidate in chosen_parse.token_choices:
                gloss = (
                    candidate.translation_gloss
                    or PhraseTranslationService._translation_gloss_for_candidate(candidate)
                    or PhraseTranslationService._human_facing_candidate_gloss(candidate)
                )
                if gloss:
                    glosses[candidate.token.upper()] = gloss
            return glosses

        chosen_payload = payload.get("chosen_parse")
        token_choices = (
            chosen_payload.get("token_choices")
            if isinstance(chosen_payload, Mapping)
            else None
        )
        if not isinstance(token_choices, Sequence) or isinstance(token_choices, (str, bytes)):
            return glosses
        for choice in token_choices:
            if not isinstance(choice, Mapping):
                continue
            token = str(choice.get("token") or "").upper()
            if not token:
                continue
            gloss = clean_translation_gloss(choice.get("translation_gloss"), token=token)
            if gloss is None:
                gloss = root_term_fallback_gloss(
                    choice.get("semantic_bundle"),
                    choice.get("root_group_alignments"),
                    semantic_core=choice.get("semantic_core"),
                    negative_contrast=choice.get("negative_contrast"),
                    token=token,
                )
            if gloss:
                glosses[token] = gloss
        return glosses

    @staticmethod
    def _split_phrase_clauses(phrase: str) -> list[str]:
        """Split phrase text on punctuation currently treated as clause breaks.

        The phrase parser scores adjacent tokens as possible relations. Treating
        semicolons, colons, and commas as hard boundaries prevents unrelated
        long-clause segments from influencing one another until the translator
        grows a punctuation-free sentence-boundary inference layer.
        """

        clauses = [
            part.strip()
            for part in re.split(r"[;:,]", phrase)
            if tokenize_words(part)
        ]
        return clauses or [phrase.strip()]

    @staticmethod
    def _compose_clause_results(
        phrase: str,
        clauses: Sequence[str],
        clause_results: Sequence[Mapping[str, object]],
    ) -> dict[str, object]:
        """Compose independently translated clauses into one phrase payload.

        Single-clause output remains unchanged, but multi-clause phrases need a
        backward-compatible top-level result. This aggregator concatenates the
        visible translations, offsets token relation indices and footnotes, and
        keeps each clause payload under ``clause_translations`` for diagnostics.
        """

        if not clause_results:
            raise ValueError("At least one clause result is required.")

        combined = copy.deepcopy(dict(clause_results[0]))
        tokens: list[str] = []
        token_analyses: list[dict[str, object]] = []
        token_choices: list[dict[str, object]] = []
        relations: list[dict[str, object]] = []
        phrase_function_sequence: list[dict[str, object]] = []
        grammar_evidence: list[str] = []
        grammar_warnings: list[str] = []
        score = 0.0
        grammar_score = 0.0
        token_offset = 0
        footnote_offset = 0
        footnotes: list[dict[str, object]] = []
        footnoted_parts: list[str] = []
        clause_payloads: list[dict[str, object]] = []

        for clause_index, result in enumerate(clause_results, start=1):
            clause_result = copy.deepcopy(dict(result))
            clause_result["clause_index"] = clause_index
            clause_result["clause_phrase"] = clauses[clause_index - 1]
            clause_payloads.append(clause_result)

            clause_tokens = [
                str(token)
                for token in result.get("tokens", [])
                if isinstance(token, str)
            ]
            tokens.extend(clause_tokens)

            raw_token_analyses = result.get("token_analyses")
            if isinstance(raw_token_analyses, Sequence) and not isinstance(
                raw_token_analyses,
                (str, bytes),
            ):
                token_analyses.extend(
                    copy.deepcopy(
                        [
                            dict(analysis)
                            for analysis in raw_token_analyses
                            if isinstance(analysis, Mapping)
                        ]
                    )
                )

            chosen_parse = result.get("chosen_parse")
            if isinstance(chosen_parse, Mapping):
                score += _safe_number(chosen_parse.get("score"), default=0.0)
                grammar_score += _safe_number(
                    chosen_parse.get("grammar_score"),
                    default=0.0,
                )
                raw_choices = chosen_parse.get("token_choices")
                if isinstance(raw_choices, Sequence) and not isinstance(
                    raw_choices,
                    (str, bytes),
                ):
                    token_choices.extend(
                        copy.deepcopy(
                            [
                                dict(choice)
                                for choice in raw_choices
                                if isinstance(choice, Mapping)
                            ]
                        )
                    )
                raw_relations = chosen_parse.get("relations")
                if isinstance(raw_relations, Sequence) and not isinstance(
                    raw_relations,
                    (str, bytes),
                ):
                    for relation in raw_relations:
                        if not isinstance(relation, Mapping):
                            continue
                        shifted = dict(relation)
                        shifted["left_index"] = int(
                            _safe_number(shifted.get("left_index"), default=0.0)
                        ) + token_offset
                        shifted["right_index"] = int(
                            _safe_number(shifted.get("right_index"), default=0.0)
                        ) + token_offset
                        relations.append(shifted)
                raw_sequence = chosen_parse.get("phrase_function_sequence")
                if isinstance(raw_sequence, Sequence) and not isinstance(
                    raw_sequence,
                    (str, bytes),
                ):
                    phrase_function_sequence.extend(
                        copy.deepcopy(
                            [
                                dict(item)
                                for item in raw_sequence
                                if isinstance(item, Mapping)
                            ]
                        )
                    )
                grammar_evidence.extend(
                    str(item)
                    for item in chosen_parse.get("grammar_evidence", [])
                    if isinstance(item, str) and item.strip()
                )
                grammar_warnings.extend(
                    str(item)
                    for item in chosen_parse.get("grammar_warnings", [])
                    if isinstance(item, str) and item.strip()
                )

            clause_notes = PhraseTranslationService._renumber_clause_footnotes(
                result.get("translation_footnotes"),
                offset=footnote_offset,
            )
            if clause_notes:
                footnotes.extend(clause_notes)
                footnoted_parts.append(_build_footnoted_translation(clause_notes))
                footnote_offset += len(clause_notes)

            token_offset += len(clause_tokens)

        translation_skeleton = PhraseTranslationService._join_clause_texts(
            [
                str(
                    (result.get("chosen_parse") or {}).get("translation_skeleton")
                    if isinstance(result.get("chosen_parse"), Mapping)
                    else ""
                )
                for result in clause_results
            ]
        )
        aggregate_parse = {
            "rank": 1,
            "score": score,
            "token_choices": token_choices,
            "relations": relations,
            "translation_skeleton": translation_skeleton,
            "phrase_function_sequence": phrase_function_sequence,
            "grammar_score": grammar_score,
            "grammar_evidence": PhraseTranslationService._unique_strings(
                grammar_evidence
            ),
            "grammar_warnings": PhraseTranslationService._unique_strings(
                grammar_warnings
            ),
        }

        combined.update(
            {
                "phrase": phrase,
                "tokens": tokens,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "token_analyses": token_analyses,
                "parse_candidates": [aggregate_parse],
                "chosen_parse": aggregate_parse,
                "rendered_translation": PhraseTranslationService._join_clause_field(
                    clause_results,
                    "rendered_translation",
                ),
                "render_reasoning": (
                    f"Composed from {len(clause_results)} independently translated "
                    "clauses; no parse relations cross semicolon/colon boundaries."
                ),
                "render_confidence": PhraseTranslationService._average_clause_confidence(
                    clause_results,
                    "render_confidence",
                ),
                "render_warnings": PhraseTranslationService._unique_strings(
                    PhraseTranslationService._flatten_clause_list_field(
                        clause_results,
                        "render_warnings",
                    )
                ),
                "lay_translation": PhraseTranslationService._join_clause_field(
                    clause_results,
                    "lay_translation",
                ),
                "lay_reasoning": (
                    f"Composed from {len(clause_results)} independently rendered "
                    "lay clauses."
                ),
                "lay_confidence": PhraseTranslationService._average_clause_confidence(
                    clause_results,
                    "lay_confidence",
                ),
                "poetic_translation": PhraseTranslationService._join_clause_field(
                    clause_results,
                    "poetic_translation",
                ),
                "poetic_reasoning": (
                    f"Composed from {len(clause_results)} independently rendered "
                    "poetic clauses."
                ),
                "poetic_confidence": PhraseTranslationService._average_clause_confidence(
                    clause_results,
                    "poetic_confidence",
                ),
                "contextual_lay_translation": PhraseTranslationService._join_clause_field(
                    clause_results,
                    "contextual_lay_translation",
                ),
                "contextual_lay_reasoning": (
                    f"Composed from {len(clause_results)} independently translated "
                    "contextual clauses."
                ),
                "contextual_lay_confidence": PhraseTranslationService._average_clause_confidence(
                    clause_results,
                    "contextual_lay_confidence",
                ),
                "contextual_poetic_translation": PhraseTranslationService._join_clause_field(
                    clause_results,
                    "contextual_poetic_translation",
                ),
                "contextual_poetic_reasoning": (
                    f"Composed from {len(clause_results)} independently translated "
                    "contextual poetic clauses."
                ),
                "contextual_poetic_confidence": PhraseTranslationService._average_clause_confidence(
                    clause_results,
                    "contextual_poetic_confidence",
                ),
                "contextual_selected_parse_rank": 1,
                "interpretive_translation": PhraseTranslationService._join_clause_field(
                    clause_results,
                    "interpretive_translation",
                ),
                "interpretive_reasoning": (
                    f"Composed from {len(clause_results)} independently translated "
                    "interpretive clauses."
                ),
                "interpretive_confidence": PhraseTranslationService._average_clause_confidence(
                    clause_results,
                    "interpretive_confidence",
                ),
                "lay_warnings": PhraseTranslationService._unique_strings(
                    PhraseTranslationService._flatten_clause_list_field(
                        clause_results,
                        "lay_warnings",
                    )
                ),
                "footnoted_translation": PhraseTranslationService._join_clause_texts(
                    footnoted_parts
                ),
                "translation_footnotes": footnotes,
                "llm_unknown_context_applied": any(
                    bool(result.get("llm_unknown_context_applied"))
                    for result in clause_results
                ),
                "llm_unknown_context_updates": PhraseTranslationService._flatten_clause_list_field(
                    clause_results,
                    "llm_unknown_context_updates",
                ),
                "llm_unknown_context_warnings": PhraseTranslationService._unique_strings(
                    PhraseTranslationService._flatten_clause_list_field(
                        clause_results,
                        "llm_unknown_context_warnings",
                    )
                ),
                "memory_updates": PhraseTranslationService._flatten_clause_list_field(
                    clause_results,
                    "memory_updates",
                ),
                "clause_translations": clause_payloads,
            }
        )
        PhraseTranslationService._apply_translation_surface_guard(
            combined,
            chosen_parse=None,
        )
        return combined

    @staticmethod
    def _join_clause_field(
        results: Sequence[Mapping[str, object]],
        field: str,
    ) -> str:
        """Join a text field from clause payloads using phrase-level separators."""

        return PhraseTranslationService._join_clause_texts(
            [
                str(result.get(field) or "").strip()
                for result in results
                if str(result.get(field) or "").strip()
            ]
        )

    @staticmethod
    def _join_clause_texts(parts: Sequence[str]) -> str:
        """Join non-empty clause text fragments in a stable display form."""

        return "; ".join(part.strip() for part in parts if part.strip())

    @staticmethod
    def _average_clause_confidence(
        results: Sequence[Mapping[str, object]],
        field: str,
    ) -> float | None:
        """Average numeric confidence fields across independently rendered clauses."""

        values = [
            float(value)
            for result in results
            for value in [result.get(field)]
            if isinstance(value, (int, float))
        ]
        if not values:
            return None
        return sum(values) / len(values)

    @staticmethod
    def _flatten_clause_list_field(
        results: Sequence[Mapping[str, object]],
        field: str,
    ) -> list[object]:
        """Flatten list-valued diagnostic fields from all clause payloads."""

        flattened: list[object] = []
        for result in results:
            value = result.get(field)
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                flattened.extend(copy.deepcopy(list(value)))
        return flattened

    @staticmethod
    def _unique_strings(values: Sequence[object]) -> list[str]:
        """Deduplicate diagnostic strings without changing their first-seen order."""

        seen: set[str] = set()
        unique: list[str] = []
        for value in values:
            if not isinstance(value, str):
                continue
            normalized = value.strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            unique.append(normalized)
        return unique

    @staticmethod
    def _renumber_clause_footnotes(
        notes: object,
        *,
        offset: int,
    ) -> list[dict[str, object]]:
        """Offset one clause's footnote indices into the aggregate phrase space."""

        if not isinstance(notes, Sequence) or isinstance(notes, (str, bytes)):
            return []
        renumbered: list[dict[str, object]] = []
        for local_index, note in enumerate(notes, start=1):
            if not isinstance(note, Mapping):
                continue
            copied = copy.deepcopy(dict(note))
            copied["index"] = offset + local_index
            renumbered.append(copied)
        return renumbered

    def _prewarm_phrase_evidence(
        self,
        *,
        tokens: Sequence[str],
        variants: Sequence[str] | None,
        evidence_mode: SingleWordTranslationService.EvidenceMode,
    ) -> None:
        """Warm repository caches for the full phrase before token analysis.

        Phrase translation asks for overlapping substring evidence across many
        tokens. Priming that cache once reduces repeated repository work while
        keeping the shared single-word translator as the source of truth.
        """

        repository = getattr(self.word_service, "repository", None)
        prewarm = getattr(repository, "prewarm_translation_morphs", None)
        substring_candidates = getattr(self.word_service, "_substring_candidates", None)
        prewarm_clustered_counts = getattr(
            self.word_service,
            "_prewarm_clustered_definition_counts",
            None,
        )
        prewarm_fnp = getattr(repository, "prewarm_root_fnp_profiles", None)
        if not callable(prewarm) or not callable(substring_candidates):
            return

        morphs: set[str] = set()
        for token in tokens:
            morphs.add(token.upper())
            morphs.update(substring_candidates(token, include_singletons=True))
        prewarm(
            morphs,
            variants=variants,
            include_clusters=evidence_mode != self.word_service.EvidenceMode.RESIDUALS_ONLY,
            include_residuals=evidence_mode != self.word_service.EvidenceMode.CLUSTERS_ONLY,
        )
        if callable(prewarm_clustered_counts):
            prewarm_clustered_counts(
                morphs,
                variants=variants,
                evidence_mode=evidence_mode,
            )
        if callable(prewarm_fnp):
            prewarm_fnp(morphs, variants=variants)

    def _token_candidates_from_word_result(
        self,
        token: str,
        result: dict[str, object],
        *,
        top_k: int,
        allow_whole_word: bool,
    ) -> list[PhraseTokenCandidate]:
        """Convert single-word results into phrase-level candidate objects."""
        candidates_raw = result.get("candidates")
        candidates = candidates_raw if isinstance(candidates_raw, list) else []
        speculative_raw = result.get("speculative_hypotheses")
        speculative_candidates = speculative_raw if isinstance(speculative_raw, list) else []
        converted: list[PhraseTokenCandidate] = []
        selected_candidates = list(candidates[: max(1, top_k)])
        for candidate in [*candidates, *speculative_candidates]:
            if not isinstance(candidate, dict):
                continue
            if candidate in selected_candidates:
                continue
            if str(candidate.get("analysis_type") or "") == "speculative_compositional":
                selected_candidates.append(candidate)
        for candidate in selected_candidates:
            if not isinstance(candidate, dict):
                continue
            meanings = candidate.get("meanings", [])
            meaning_list = meanings if isinstance(meanings, list) else []
            selected_trace = self._candidate_definition_trace(meaning_list)
            bundle = self._candidate_bundle(candidate, meaning_list)
            selected_trace = {
                **selected_trace,
                "bundle_semantic_cores": [
                    list(entry.get("semantic_core_terms") or [])
                    for entry in bundle.get("semantic_bundle", [])
                    if isinstance(entry, Mapping)
                ],
                "bundle_negative_contrast": [
                    list(entry.get("negative_contrast") or [])
                    for entry in bundle.get("semantic_bundle", [])
                    if isinstance(entry, Mapping)
                ],
                "bundle_surface_candidates": list(
                    bundle.get("bundle_surface_candidates") or []
                ),
                "bundle_selection_reason": str(
                    bundle.get("bundle_selection_reason")
                    or selected_trace.get("bundle_selection_reason")
                    or ""
                ).strip(),
            }
            primary_definition = self._candidate_definition(
                token,
                candidate,
                meaning_list,
                bundle,
            )
            raw_definition = self._candidate_raw_definition(meaning_list)
            alternates = self._candidate_alternates(
                meaning_list,
                selected_trace=selected_trace,
            )
            warnings = [
                str(warning)
                for warning in candidate.get("warnings", [])
                if isinstance(warning, str)
            ]
            if primary_definition is None and raw_definition is not None:
                warnings.append(
                    "Suppressed placeholder residual gloss in phrase output."
                )
            blind_mode_rescue_note = str(
                candidate.get("blind_mode_rescue_note") or ""
            ).strip() or None
            if blind_mode_rescue_note and blind_mode_rescue_note not in warnings:
                warnings.append(blind_mode_rescue_note)
            dictionary_rescue_gloss = self._dictionary_rescue_gloss(
                candidate,
            )
            dictionary_rescue_note = str(
                candidate.get("dictionary_rescue_note")
                or selected_trace.get("dictionary_rescue_note")
                or ""
            ).strip() or None
            fnp_profile = self._candidate_fnp_profile(candidate)
            fnp_confidence = _safe_number(candidate.get("fnp_confidence"), default=0.0)
            fnp_function = str(candidate.get("inferred_word_function") or "unknown")
            fnp_function_hypotheses = self._candidate_fnp_hypotheses(candidate)
            fnp_warnings = [
                str(warning)
                for warning in candidate.get("fnp_warnings", [])
                if isinstance(warning, str)
            ]
            head_analysis_raw = candidate.get("head_analysis")
            head_analysis = (
                dict(head_analysis_raw)
                if isinstance(head_analysis_raw, Mapping)
                else {}
            )
            role_hint = self._infer_role_hint(
                token,
                candidate,
                primary_definition or raw_definition,
                bundle=bundle,
                meanings=meaning_list,
            )
            phrase_candidate = PhraseTokenCandidate(
                token=token,
                rank=int(candidate.get("rank") or 0),
                analysis_type=str(candidate.get("analysis_type") or "compositional"),
                definition=primary_definition,
                raw_definition=raw_definition,
                alternates=alternates,
                confidence=float(candidate.get("confidence") or 0.0),
                score=float(candidate.get("score") or 0.0),
                role_hint=role_hint,
                selected_source=self._candidate_selected_source(meaning_list),
                definition_trace=selected_trace,
                decision_trace=(
                    dict(candidate.get("decision_trace"))
                    if isinstance(candidate.get("decision_trace"), Mapping)
                    else {}
                ),
                morphs=[
                    str(morph)
                    for morph in candidate.get("morphs", [])
                    if isinstance(morph, str)
                ],
                morph_sources=self._candidate_morph_sources(meaning_list),
                warnings=warnings,
                semantic_bundle=list(bundle.get("semantic_bundle") or []),
                bundle_surface_gloss=(
                    str(bundle.get("bundle_surface_gloss") or "").strip() or None
                ),
                bundle_head_gloss=(
                    str(bundle.get("bundle_head_gloss") or "").strip() or None
                ),
                bundle_function_profile=str(
                    bundle.get("bundle_function_profile") or "unknown"
                ),
                bundle_coherence_score=float(
                    bundle.get("bundle_coherence_score") or 0.0
                ),
                blind_mode_whole_word_rescue=bool(
                    candidate.get("blind_mode_whole_word_rescue")
                ),
                blind_mode_rescue_note=blind_mode_rescue_note,
                dictionary_rescue_gloss=dictionary_rescue_gloss,
                dictionary_rescue_note=dictionary_rescue_note,
                fnp_profile=fnp_profile,
                fnp_function=fnp_function,
                fnp_function_hypotheses=fnp_function_hypotheses,
                fnp_confidence=fnp_confidence,
                fnp_warnings=fnp_warnings,
                head_analysis=head_analysis,
            )
            phrase_candidate.translation_gloss = self._translation_gloss_for_candidate(
                phrase_candidate
            )
            if (
                not allow_whole_word
                and phrase_candidate.blind_mode_whole_word_rescue
            ):
                continue
            if (
                not allow_whole_word
                and self._human_facing_candidate_gloss(phrase_candidate) is None
            ):
                continue
            converted.append(phrase_candidate)
        return converted

    @staticmethod
    def _candidate_morph_sources(
        meanings: Sequence[object],
    ) -> list[dict[str, object]]:
        """Preserve per-morph evidence provenance for phrase verbose output.

        Phrase rendering chooses one surface gloss for a whole token, but a
        compositional token may have several morphs whose definitions came from
        different accepted clusters. This compact projection keeps each morph's
        selected source identifiers available after the word candidate becomes
        a phrase candidate.
        """

        sources: list[dict[str, object]] = []
        for meaning in meanings:
            if not isinstance(meaning, Mapping):
                continue
            morph = str(meaning.get("morph") or "").strip()
            if not morph:
                continue
            trace_raw = meaning.get("definition_trace")
            trace = dict(trace_raw) if isinstance(trace_raw, Mapping) else {}
            source_detail_raw = trace.get("selected_source_detail")
            source_detail = (
                dict(source_detail_raw)
                if isinstance(source_detail_raw, Mapping)
                else {}
            )
            payload: dict[str, object] = {
                "morph": morph,
                "canonical": str(meaning.get("canonical") or "").strip() or morph,
                "definition": meaning.get("definition"),
                "raw_definition": meaning.get("raw_definition"),
                "provenance": str(meaning.get("provenance") or "unknown"),
                "semantic_core": list(
                    meaning.get("semantic_core_terms")
                    or meaning.get("semantic_core")
                    or []
                ),
                "negative_contrast": list(meaning.get("negative_contrast") or []),
                "surface_gloss_strategy": meaning.get("surface_gloss_strategy"),
                "selected_quality": trace.get("selected_quality"),
            }
            for key in (
                "cluster_id",
                "source_cluster_id",
                "source_variant",
                "source_run_id",
                "source_cluster_index",
                "source_root_ngram",
                "source_parent_word",
                "source_group_index",
                "source_hypothesis_id",
                "source_anchor",
            ):
                value = meaning.get(key)
                if value is None:
                    value = source_detail.get(key)
                if value is not None:
                    payload[key] = value
            sources.append(payload)
        return sources

    def _dictionary_rescue_gloss(
        self,
        candidate: Mapping[str, object],
    ) -> str | None:
        """Preserve any already-selected diagnostic rescue gloss without recomputing it."""

        raw_rescue = candidate.get("dictionary_rescue_gloss")
        if not isinstance(raw_rescue, str) or not raw_rescue.strip():
            return None
        normalized = self._normalize_dictionary_rescue_gloss(raw_rescue.strip())
        return normalized or None

    @classmethod
    def _should_use_dictionary_rescue(
        cls,
        *,
        token: str,
        primary_definition: str | None,
        rescue_gloss: str,
        bundle: Mapping[str, object],
        selected_trace: Mapping[str, object],
    ) -> bool:
        """Decide when an exact dictionary gloss beats a weak compositional gloss.

        The rescue path should stay conservative: if the surviving gloss is
        already strong, we leave it alone. We only promote the exact dictionary
        entry when the current gloss is missing, just a normalized function
        label like ``in``, or obviously aligns worse with the selected semantic
        core than the exact dictionary reading does.
        """

        cleaned_primary = cls._human_facing_definition(primary_definition, token=token)
        if cleaned_primary is None:
            return True

        normalized_primary = cleaned_primary.strip().lower()
        normalized_rescue = rescue_gloss.strip().lower()
        if not normalized_rescue or normalized_primary == normalized_rescue:
            return False

        bundle_profile = str(bundle.get("bundle_function_profile") or "").strip()
        canonical_gloss = _FUNCTION_PROFILE_CANONICAL_GLOSSES.get(bundle_profile)
        if canonical_gloss and normalized_primary == canonical_gloss:
            return normalized_rescue != canonical_gloss

        primary_content_tokens = cls._meaningful_gloss_token_count(cleaned_primary)
        rescue_content_tokens = cls._meaningful_gloss_token_count(rescue_gloss)
        bundle_selection_reason = str(
            selected_trace.get("bundle_selection_reason") or ""
        ).strip().lower()
        semantic_bundle = bundle.get("semantic_bundle")
        semantic_bundle_count = (
            len(semantic_bundle)
            if isinstance(semantic_bundle, Sequence)
            and not isinstance(semantic_bundle, (str, bytes))
            else 0
        )
        if "function gloss" in bundle_selection_reason:
            if rescue_content_tokens > primary_content_tokens:
                return True
            if (
                semantic_bundle_count > 1
                and len(rescue_gloss.split()) > len(cleaned_primary.split())
            ):
                return True

        if normalized_primary in _WEAK_PRIMARY_RESCUE_GLOSSES:
            if rescue_content_tokens >= primary_content_tokens:
                return True
            if len(rescue_gloss.split()) > len(cleaned_primary.split()):
                return True

        semantic_terms = normalize_semantic_terms(
            selected_trace.get("selected_semantic_core")
        )
        if semantic_terms:
            primary_score = cls._semantic_alignment_score(cleaned_primary, semantic_terms)
            rescue_score = cls._semantic_alignment_score(rescue_gloss, semantic_terms)
            if rescue_score > primary_score + 0.15:
                return True
            if (
                rescue_score + 0.05 >= primary_score
                and len(rescue_gloss.split()) > len(cleaned_primary.split())
            ):
                return True

        return float(bundle.get("bundle_coherence_score") or 0.0) < 0.35

    @staticmethod
    def _meaningful_gloss_token_count(text: str) -> int:
        """Count content-bearing gloss tokens after discarding stopword filler.

        Render-only dictionary rescue should promote exact word entries when the
        surviving decomposition has collapsed into a tiny function-like label.
        Comparing only content-bearing tokens gives the phrase layer a cheap
        way to notice that `circle of stars` carries more lexical substance
        than `angel` or `in`, even if the raw word counts are noisy.
        """

        return len(PhraseTranslationService._gloss_alignment_tokens(text))

    @staticmethod
    def _semantic_alignment_score(gloss: str, semantic_terms: Sequence[str]) -> float:
        """Estimate whether a gloss points at the same idea as the semantic core."""

        gloss_tokens = PhraseTranslationService._gloss_alignment_tokens(gloss)
        if not gloss_tokens:
            return 0.0
        semantic_tokens: set[str] = set()
        for term in semantic_terms:
            semantic_tokens.update(PhraseTranslationService._gloss_alignment_tokens(term))
        if not semantic_tokens:
            return 0.0
        overlap = gloss_tokens & semantic_tokens
        if not overlap:
            return 0.0
        return len(overlap) / float(len(gloss_tokens | semantic_tokens))

    @classmethod
    def _weak_compositional_gloss(cls, candidate: Mapping[str, object]) -> str | None:
        """Build a best-effort gloss from concatenated morph meanings.

        Some blind-mode candidates still carry readable submorph meanings even
        when no single clean head gloss survives. This helper turns the word
        layer's surviving semantic bundle into a compact weak fallback so
        phrase output can say something grounded before giving up entirely.
        """

        cleaned_parts: list[str] = []
        seen: set[str] = set()

        def add_piece(raw_piece: object) -> None:
            if not isinstance(raw_piece, str) or not raw_piece.strip():
                return
            cleaned = clean_translation_gloss(raw_piece.strip())
            if cleaned is None:
                return
            lowered = cleaned.lower()
            if lowered in seen:
                return
            seen.add(lowered)
            cleaned_parts.append(cleaned)

        semantic_bundle = candidate.get("semantic_bundle")
        if isinstance(semantic_bundle, Sequence) and not isinstance(
            semantic_bundle,
            (str, bytes),
        ):
            for entry in semantic_bundle:
                if not isinstance(entry, Mapping):
                    continue
                add_piece(entry.get("head_gloss") or entry.get("surface_gloss"))

        meanings = candidate.get("meanings")
        if isinstance(meanings, Sequence) and not isinstance(meanings, (str, bytes)):
            for meaning in meanings:
                if not isinstance(meaning, Mapping):
                    continue
                add_piece(meaning.get("surface_gloss") or meaning.get("definition"))

        raw_concatenation = candidate.get("concatenated_meanings")
        if isinstance(raw_concatenation, str) and raw_concatenation.strip():
            for piece in raw_concatenation.split("+"):
                add_piece(piece.strip())

        if not cleaned_parts:
            return None
        if len(cleaned_parts) == 1:
            return cleaned_parts[0]
        return " ".join(cleaned_parts[:3]).strip()

    @staticmethod
    def _gloss_alignment_tokens(text: str) -> set[str]:
        """Tokenize a gloss for lightweight lexical alignment checks."""

        return {
            token.lower()
            for token in re.findall(r"[a-zA-Z][a-zA-Z'-]*", text)
            if token.lower() not in _GLOSS_ALIGNMENT_STOPWORDS
        }

    @staticmethod
    def _normalize_dictionary_rescue_gloss(gloss: str) -> str:
        """Flatten exact-dictionary gloss punctuation into readable phrase text.

        Exact dictionary entries are the most honest rescue source for blind
        mode, but some are written with editorial parentheses such as
        ``(within) her``. Phrase output should keep that meaning while removing
        the punctuation noise that would otherwise distract from the explicit
        rescue note.
        """

        normalized = re.sub(r"\(([^()]*)\)", r"\1", gloss)
        return " ".join(normalized.split()).strip(" ,;-")

    @staticmethod
    def _human_facing_unresolved_gloss() -> str:
        """Return the phrase-safe fallback when no grounded gloss survives.

        The final translation already carries source-token visibility in the
        parse report and footnotes. Surfacing bracketed raw tokens in the
        English line itself makes the sentence look broken, so the phrase layer
        uses one explicit generic label instead.
        """

        return "unresolved term"

    def _fallback_token_candidates(self, token: str) -> list[PhraseTokenCandidate]:
        """Return memory-backed fallback candidates when lexical analysis is empty.

        Phrase rendering should stay decomposition-first and avoid synthetic
        unresolved placeholders. The only allowed fallback here is recovered
        translation-memory evidence that already has a human-facing gloss.
        """
        dictionary_rescue_gloss: str | None = None
        dictionary_rescue_note: str | None = None
        weak_fallback_gloss: str | None = None
        weak_fallback_note: str | None = None
        memory_entry = self.memory_repository.fetch_entry(token)
        if memory_entry is not None:
            warnings = ["Recovered from translation memory."]
            if dictionary_rescue_note and dictionary_rescue_note not in warnings:
                warnings.append(dictionary_rescue_note)
            if weak_fallback_note and weak_fallback_note not in warnings:
                warnings.append(weak_fallback_note)
            return [
                PhraseTokenCandidate(
                    token=token,
                    rank=1,
                    analysis_type="provisional",
                    definition=memory_entry.best_gloss,
                    raw_definition=memory_entry.best_gloss,
                    alternates=list(memory_entry.alternates),
                    confidence=memory_entry.confidence,
                    score=30.0 + memory_entry.evidence_count,
                    role_hint=memory_entry.role_hint or "unknown",
                    selected_source="memory",
                    definition_trace={
                        "selected_definition": memory_entry.best_gloss,
                        "selected_source": "memory",
                        "selected_quality": memory_entry.confidence,
                        "runner_ups": [
                            {
                                "definition": alternate,
                                "source": "memory",
                                "quality": memory_entry.confidence,
                            }
                            for alternate in memory_entry.alternates[:3]
                        ],
                        "suppressed": [],
                        "blind_dictionary_fallback": False,
                        "dictionary_rescue_gloss": dictionary_rescue_gloss,
                        "dictionary_rescue_note": dictionary_rescue_note,
                        "weak_fallback_gloss": weak_fallback_gloss,
                        "weak_fallback_note": weak_fallback_note,
                    },
                    morphs=[token],
                    warnings=warnings,
                    dictionary_rescue_gloss=dictionary_rescue_gloss,
                    dictionary_rescue_note=dictionary_rescue_note,
                    weak_fallback_gloss=weak_fallback_gloss,
                    weak_fallback_note=weak_fallback_note,
                    fnp_profile={},
                    fnp_function="unknown",
                    fnp_function_hypotheses=[],
                    fnp_confidence=0.0,
                    fnp_warnings=[],
                    head_analysis={},
                )
            ]
        return []

    def _build_parse_candidates(
        self,
        tokens: Sequence[str],
        candidate_matrix: Sequence[Sequence[PhraseTokenCandidate]],
        *,
        top_k: int,
        aligned_glosses: bool = False,
    ) -> list[PhraseParseCandidate]:
        """Beam-search whole-phrase candidate parses from token analyses."""
        beams: list[dict[str, object]] = [
            {
                "score": 0.0,
                "token_choices": [],
                "relations": [],
                "grammar_score": 0.0,
                "grammar_evidence": [],
                "grammar_warnings": [],
            }
        ]
        beam_width = max(6, top_k * 4)

        for index, token_candidates in enumerate(candidate_matrix):
            next_beams: list[dict[str, object]] = []
            for beam in beams:
                chosen = beam["token_choices"]
                previous = chosen[-1] if chosen else None
                for candidate in token_candidates:
                    relations = list(beam["relations"])
                    grammar_evidence = list(beam.get("grammar_evidence") or [])
                    grammar_warnings = list(beam.get("grammar_warnings") or [])
                    grammar_score = float(beam.get("grammar_score") or 0.0)
                    score = (
                        float(beam["score"])
                        + candidate.score
                        + (candidate.confidence * 5.0)
                        + (candidate.bundle_coherence_score * 2.0)
                    )
                    singleton_count = sum(1 for morph in candidate.morphs if len(morph) == 1)
                    if singleton_count > 2:
                        score -= 0.45 * (singleton_count - 2)
                    if previous is not None:
                        relation = self._relation_between(previous, candidate, index - 1, index)
                        relations.append(relation)
                        score += relation.score
                        transition = analyze_phrase_fnp_sequence(
                            [
                                self._phrase_fnp_for_candidate(previous),
                                self._phrase_fnp_for_candidate(candidate),
                            ]
                        )
                        grammar_score += transition.grammar_score
                        score += transition.grammar_score
                        grammar_evidence.extend(transition.grammar_evidence)
                        grammar_warnings.extend(transition.grammar_warnings)
                    if candidate.analysis_type == "provisional" and not candidate.definition:
                        score -= 2.0
                    if candidate.blind_mode_whole_word_rescue:
                        score -= 0.35
                    next_beams.append(
                        {
                            "score": score,
                            "token_choices": [*chosen, candidate],
                            "relations": relations,
                            "grammar_score": grammar_score,
                            "grammar_evidence": grammar_evidence,
                            "grammar_warnings": grammar_warnings,
                        }
                    )
            next_beams.sort(key=lambda item: float(item["score"]), reverse=True)
            beams = next_beams[:beam_width]

        parses: list[PhraseParseCandidate] = []
        for idx, beam in enumerate(beams[: max(1, top_k)], start=1):
            token_choices = list(beam["token_choices"])
            relations = list(beam["relations"])
            score = float(beam["score"])
            unresolved = sum(
                1 for candidate in token_choices
                if candidate.analysis_type == "provisional" and not candidate.definition
            )
            score -= unresolved * 1.5
            if aligned_glosses:
                skeleton = " ".join(c.translation_gloss or f"[{c.token}]" for c in token_choices)
            else:
                skeleton = self._translation_skeleton(tokens, token_choices, relations)
            sequence_analysis = analyze_phrase_fnp_sequence(
                [self._phrase_fnp_for_candidate(candidate) for candidate in token_choices]
            )
            parses.append(
                PhraseParseCandidate(
                    rank=idx,
                    score=score,
                    token_choices=token_choices,
                    relations=relations,
                    translation_skeleton=skeleton,
                    phrase_function_sequence=sequence_analysis.phrase_function_sequence,
                    grammar_score=sequence_analysis.grammar_score,
                    grammar_evidence=sequence_analysis.grammar_evidence,
                    grammar_warnings=sequence_analysis.grammar_warnings,
                )
            )
        parses.sort(key=lambda item: item.score, reverse=True)
        for idx, parse in enumerate(parses, start=1):
            parse.rank = idx
        return parses

    def _relation_between(
        self,
        left: PhraseTokenCandidate,
        right: PhraseTokenCandidate,
        left_index: int,
        right_index: int,
    ) -> PhraseRelation:
        """Infer a lightweight relation between adjacent token candidates."""
        if left.bundle_function_profile == "conjunction":
            relation = "coordination/apposition"
            direction = "left_to_right"
            score = 0.9
        elif right.bundle_function_profile in {
            "relative",
            "locative",
            "within_self",
            "feminine_locative_possessive",
        }:
            relation = "relational_attachment"
            direction = "left_to_right"
            score = 1.3
        elif left.bundle_function_profile == "imperative_existential":
            relation = "predicate-argument"
            direction = "left_to_right"
            score = 1.4
        elif "relational" in {left.role_hint, right.role_hint}:
            relation = "relational_attachment"
            direction = "left_to_right" if left.role_hint == "relational" else "right_to_left"
            score = 1.2
        elif left.role_hint == "modifier" and right.role_hint in {"noun", "verb"}:
            relation = "head-modifier"
            direction = "left_to_right"
            score = 0.9
        elif left.role_hint == "verb" and right.role_hint in {"noun", "unknown"}:
            relation = "predicate-argument"
            direction = "left_to_right"
            score = 1.1
        elif left.role_hint in {"noun", "unknown"} and right.role_hint == "verb":
            relation = "predicate-argument"
            direction = "right_to_left"
            score = 0.8
        elif left.role_hint == right.role_hint == "noun":
            relation = "coordination/apposition"
            direction = "left_to_right"
            score = 0.4
        else:
            relation = "coordination/apposition"
            direction = "left_to_right"
            score = 0.1
        return PhraseRelation(
            left_index=left_index,
            right_index=right_index,
            relation=relation,
            direction=direction,
            score=score,
        )

    def _infer_role_hint(
        self,
        token: str,
        candidate: dict[str, object],
        primary_definition: str | None,
        *,
        bundle: Mapping[str, object],
        meanings: Sequence[object],
    ) -> str:
        """Infer a coarse syntactic role for a token candidate."""
        analysis_type = str(candidate.get("analysis_type") or "")
        dictionary_entry = self.word_service.candidate_finder.dictionary.get(token.lower())
        if dictionary_entry is not None and analysis_type == "dictionary_exact":
            pos = dictionary_entry.get("pos")
            normalized = self._normalize_role_from_pos(pos)
            if normalized is not None:
                return normalized

        fnp_role = role_hint_from_fnp(
            str(candidate.get("inferred_word_function") or ""),
            _safe_number(candidate.get("fnp_confidence"), default=0.0),
        )
        if fnp_role is not None:
            return fnp_role

        if dictionary_entry is not None:
            pos = dictionary_entry.get("pos")
            normalized = self._normalize_role_from_pos(pos)
            if normalized is not None:
                return normalized

        bundle_profile = str(bundle.get("bundle_function_profile") or "").strip()
        if bundle_profile == "conjunction":
            return "relational"
        if bundle_profile in {
            "relative",
            "locative",
            "within_self",
            "feminine_locative_possessive",
        }:
            return "relational"
        if bundle_profile == "imperative_existential":
            return "verb"

        definition = (primary_definition or "").strip().lower()
        if not definition:
            for meaning in meanings:
                if not isinstance(meaning, Mapping):
                    continue
                raw_definition = meaning.get("raw_definition")
                if isinstance(raw_definition, str) and raw_definition.strip().lower().startswith("to "):
                    return "verb"
            return "unknown"
        if definition.startswith("to "):
            return "verb"
        for meaning in meanings:
            if not isinstance(meaning, Mapping):
                continue
            raw_definition = meaning.get("raw_definition")
            if isinstance(raw_definition, str) and raw_definition.strip().lower().startswith("to "):
                return "verb"
        if definition.startswith(("in ", "on ", "with ", "from ", "unto ", "among", "between ", "through ")):
            return "relational"
        if any(marker in definition for marker in (" of ", " among", " within", " between", " through")):
            return "relational"
        if any(marker in definition for marker in ("-like", "able ", "ing ", "ed ")):
            return "modifier"
        if analysis_type == "dictionary_exact":
            return "noun"
        return "noun"

    @staticmethod
    def _normalize_role_from_pos(pos: object) -> str | None:
        if not isinstance(pos, str):
            return None
        normalized = pos.strip().lower()
        if not normalized:
            return None
        if "verb" in normalized or normalized == "v":
            return "verb"
        if "adj" in normalized or "adv" in normalized or "mod" in normalized:
            return "modifier"
        if "prep" in normalized or "rel" in normalized or "conj" in normalized:
            return "relational"
        if "noun" in normalized or normalized in {"n", "pronoun", "pron"}:
            return "noun"
        return None

    @staticmethod
    def _candidate_bundle(
        candidate: Mapping[str, object],
        meanings: Sequence[object],
    ) -> dict[str, object]:
        """Return bundle metadata for one serialized token candidate.

        Phrase translation consumes real word-service payloads and lightweight
        test doubles. Deriving bundle data on the fly when it is absent keeps
        the phrase layer compatible with both shapes while still relying on the
        same ordered semantic-bundle model.
        """

        semantic_bundle = candidate.get("semantic_bundle")
        if isinstance(semantic_bundle, Sequence) and not isinstance(semantic_bundle, (str, bytes)):
            return {
                "semantic_bundle": list(semantic_bundle),
                "bundle_surface_gloss": candidate.get("bundle_surface_gloss"),
                "bundle_head_gloss": candidate.get("bundle_head_gloss"),
                "bundle_function_profile": candidate.get("bundle_function_profile"),
                "bundle_coherence_score": candidate.get("bundle_coherence_score"),
                "bundle_surface_candidates": candidate.get("bundle_surface_candidates"),
                "bundle_selection_reason": candidate.get("bundle_selection_reason"),
            }
        normalized_meanings = [
            meaning for meaning in meanings if isinstance(meaning, Mapping)
        ]
        return compose_semantic_bundle(normalized_meanings)

    @staticmethod
    def _candidate_definition(
        token: str,
        candidate: Mapping[str, object],
        meanings: Sequence[object],
        bundle: Mapping[str, object],
    ) -> str | None:
        quantity_gloss = PhraseTranslationService._candidate_numeric_quantity_gloss(
            token,
            candidate,
            meanings,
        )
        if quantity_gloss is not None:
            return quantity_gloss
        exact_token = PhraseTranslationService._is_exact_token_candidate(token, candidate)
        bundle_profile = str(bundle.get("bundle_function_profile") or "").strip()
        if not exact_token and bundle_profile not in _FUNCTION_PROFILE_CANONICAL_GLOSSES:
            bundled_definition = PhraseTranslationService._candidate_bundle_definition(
                token,
                bundle,
                exact_token=exact_token,
            )
            if bundled_definition is not None:
                return bundled_definition
        for meaning in meanings:
            if not isinstance(meaning, dict):
                continue
            semantic_core = meaning.get("semantic_core") or meaning.get(
                "semantic_core_terms"
            )
            negative_contrast = meaning.get("negative_contrast")
            surface_gloss = meaning.get("surface_gloss")
            if isinstance(surface_gloss, str) and surface_gloss.strip():
                specific = specific_gloss_from_definition_and_semantic_core(
                    semantic_core=semantic_core,
                    definition=surface_gloss,
                    negative_contrast=negative_contrast,
                )
                cleaned = clean_translation_gloss(
                    specific or surface_gloss,
                    semantic_core=semantic_core,
                    negative_contrast=negative_contrast,
                    token=token,
                )
                if cleaned is not None:
                    return cleaned
            definition = meaning.get("definition")
            if isinstance(definition, str) and definition.strip():
                specific = specific_gloss_from_definition_and_semantic_core(
                    semantic_core=semantic_core,
                    definition=definition,
                    negative_contrast=negative_contrast,
                )
                cleaned = clean_translation_gloss(
                    specific or definition,
                    semantic_core=semantic_core,
                    negative_contrast=negative_contrast,
                    token=token,
                )
                if cleaned is not None:
                    return cleaned
        bundled_definition = PhraseTranslationService._candidate_bundle_definition(
            token,
            bundle,
            exact_token=exact_token,
        )
        if bundled_definition is not None:
            return bundled_definition
        weak_concatenation = PhraseTranslationService._weak_compositional_gloss(candidate)
        if weak_concatenation is not None:
            return weak_concatenation
        return None

    @staticmethod
    def _candidate_bundle_definition(
        token: str,
        bundle: Mapping[str, object],
        *,
        exact_token: bool,
    ) -> str | None:
        """Prefer the bundle's selected head when a token has multiple morphs.

        Morph-order fallbacks are useful diagnostics, but phrase translation
        needs the semantic head of a decomposition. This lets ``A + F + FA`` use
        ``FA``'s boundedness as the token gloss instead of the first support
        morph.
        """

        for key in ("bundle_surface_gloss", "bundle_head_gloss"):
            value = bundle.get(key)
            if not isinstance(value, str) or not value.strip():
                continue
            cleaned = PhraseTranslationService._human_facing_definition(
                value,
                token=token,
                exact_token=exact_token,
            )
            if cleaned is not None:
                return cleaned
        return None

    @staticmethod
    def _candidate_numeric_quantity_gloss(
        token: str,
        candidate: Mapping[str, object],
        meanings: Sequence[object],
    ) -> str | None:
        """Render one-digit quantity compounds without accepting numeric shortcuts.

        A token like ``ONAZPSAD`` may legitimately read as a one-digit numeral
        plus a lexical head (``5 swords``). By requiring exactly one singleton
        numeric morph and a separate non-numeric gloss, this path still rejects
        ``AF = digits 19`` as a shortcut inside ``AFFA`` and lets ``FA`` carry
        the human-facing meaning.
        """

        morphs = candidate.get("morphs")
        if not isinstance(morphs, Sequence) or isinstance(morphs, (str, bytes)):
            return None
        cleaned_morphs = [
            str(morph).upper()
            for morph in morphs
            if isinstance(morph, str) and morph.strip()
        ]
        if len(cleaned_morphs) <= 1:
            return None

        numeric_values: list[tuple[str, str]] = []
        lexical_heads: list[str] = []
        for meaning in meanings:
            if not isinstance(meaning, Mapping):
                continue
            morph = str(meaning.get("morph") or "").upper()
            definitions = meaning.get("definitions")
            raw_values = [
                meaning.get("surface_gloss"),
                meaning.get("definition"),
                *(
                    definitions
                    if isinstance(definitions, list)
                    else []
                ),
            ]
            numeric_value = next(
                (
                    numeric_meta_digits(value)
                    for value in raw_values
                    if is_numeric_meta_gloss(value)
                ),
                None,
            )
            if numeric_value is not None:
                numeric_values.append((morph, numeric_value))
                continue

            semantic_core = meaning.get("semantic_core") or meaning.get(
                "semantic_core_terms"
            )
            negative_contrast = meaning.get("negative_contrast")
            for value in raw_values:
                if not isinstance(value, str) or not value.strip():
                    continue
                specific = specific_gloss_from_definition_and_semantic_core(
                    semantic_core=semantic_core,
                    definition=value,
                    negative_contrast=negative_contrast,
                )
                cleaned = clean_translation_gloss(
                    specific or value,
                    semantic_core=semantic_core,
                    negative_contrast=negative_contrast,
                    token=token,
                )
                if cleaned is not None:
                    lexical_heads.append(cleaned)
                    break

        if len(numeric_values) != 1 or not lexical_heads:
            return None
        numeric_morph, digits = numeric_values[0]
        if len(digits) != 1 or len(numeric_morph) != 1:
            return None
        if sum(1 for morph in cleaned_morphs if len(morph) == 1) != 1:
            return None
        head = lexical_heads[-1]
        return f"{digits} {head}".strip()

    @staticmethod
    def _candidate_raw_definition(meanings: Sequence[object]) -> str | None:
        for meaning in meanings:
            if not isinstance(meaning, dict):
                continue
            raw_definition = meaning.get("raw_definition")
            if isinstance(raw_definition, str) and raw_definition.strip():
                return raw_definition.strip()
        return None

    @classmethod
    def _candidate_alternates(
        cls,
        meanings: Sequence[object],
        *,
        selected_trace: Mapping[str, object] | None = None,
    ) -> list[str]:
        alternates: list[str] = []
        seen: set[str] = set()
        trace = dict(selected_trace or cls._candidate_definition_trace(meanings))
        selected_definition = trace.get("selected_definition")
        runner_ups = trace.get("runner_ups")
        if isinstance(runner_ups, Sequence) and not isinstance(runner_ups, (str, bytes)):
            for runner_up in runner_ups:
                if not isinstance(runner_up, Mapping):
                    continue
                definition = clean_translation_gloss(runner_up.get("definition"))
                if not definition or definition == selected_definition or definition in seen:
                    continue
                seen.add(definition)
                alternates.append(definition)
        for meaning in meanings:
            if not isinstance(meaning, dict):
                continue
            definitions = meaning.get("definitions")
            if not isinstance(definitions, list):
                continue
            for definition in definitions:
                if not isinstance(definition, str):
                    continue
                normalized = clean_translation_gloss(definition)
                if (
                    not normalized
                    or normalized == selected_definition
                    or normalized in seen
                ):
                    continue
                seen.add(normalized)
                alternates.append(normalized)
        return alternates

    @staticmethod
    def _candidate_selected_source(meanings: Sequence[object]) -> str:
        for meaning in meanings:
            if not isinstance(meaning, Mapping):
                continue
            provenance = meaning.get("provenance")
            if isinstance(provenance, str) and provenance.strip():
                return provenance.strip()
        return "unknown"

    @staticmethod
    def _candidate_fnp_profile(candidate: Mapping[str, object]) -> dict[str, float]:
        """Normalize word-level FNP axes for phrase-token payloads."""

        raw_profile = candidate.get("candidate_fnp_profile")
        if not isinstance(raw_profile, Mapping):
            return {}
        profile: dict[str, float] = {}
        for key in ("nounness", "modifier", "verbness"):
            if key in raw_profile:
                profile[key] = _safe_number(raw_profile.get(key), default=0.0)
        return profile

    @staticmethod
    def _candidate_fnp_hypotheses(
        candidate: Mapping[str, object],
    ) -> list[dict[str, object]]:
        """Normalize ranked FNP hypotheses from a word candidate."""

        raw_hypotheses = candidate.get("candidate_function_hypotheses")
        if not isinstance(raw_hypotheses, Sequence) or isinstance(
            raw_hypotheses,
            (str, bytes),
        ):
            return []
        normalized: list[dict[str, object]] = []
        for hypothesis in raw_hypotheses:
            if not isinstance(hypothesis, Mapping):
                continue
            label = str(hypothesis.get("label") or "").strip()
            if not label:
                continue
            normalized.append(
                {
                    "label": label,
                    "score": _safe_number(hypothesis.get("score"), default=0.0),
                }
            )
        return normalized

    @staticmethod
    def _candidate_definition_trace(meanings: Sequence[object]) -> dict[str, object]:
        for meaning in meanings:
            if not isinstance(meaning, Mapping):
                continue
            trace = meaning.get("definition_trace")
            if isinstance(trace, Mapping):
                return dict(trace)
        return {}

    @staticmethod
    def _human_facing_definition(
        definition: str | None,
        *,
        token: str | None = None,
        exact_token: bool = False,
    ) -> str | None:
        """Filter raw diagnostic residue out of phrase-facing token glosses.

        The word translator still surfaces raw residual headlines for debugging,
        but the phrase layer should only pass through glosses a human can read
        as translations. Centralizing that cleanup here keeps the chosen parse
        explicit when evidence is weak instead of echoing diagnostic strings.
        """
        cleaned = sanitize_human_gloss(definition, token=token)
        if cleaned is None:
            return None
        if is_numeric_meta_gloss(cleaned):
            if exact_token and numeric_meta_gloss_matches_token(cleaned, token=token):
                return cleaned
            return None
        return clean_translation_gloss(cleaned, token=token)

    @staticmethod
    def _is_phrase_meta_gloss(definition: str) -> bool:
        """Filter lexicographic/meta senses out of phrase-facing token output.

        Phrase translation needs meanings that can participate in a sentence.
        Definitions like "the Enochian word for the digits 24" may be useful
        dictionary diagnostics, but they should not outrank lexical senses in
        normal phrase rendering.
        """

        lowered = " ".join(definition.lower().split())
        if is_meta_linguistic_gloss(lowered):
            return True
        return is_numeric_meta_gloss(lowered)

    @staticmethod
    def _human_facing_candidate_gloss(candidate: PhraseTokenCandidate) -> str | None:
        """Return the best phrase-safe gloss already carried by a token candidate."""

        for value in (
            candidate.translation_gloss,
            candidate.definition,
            candidate.bundle_surface_gloss,
            candidate.bundle_head_gloss,
            candidate.dictionary_rescue_gloss,
            candidate.weak_fallback_gloss,
            *candidate.alternates,
        ):
            cleaned = PhraseTranslationService._human_facing_definition(
                value,
                token=candidate.token,
                exact_token=PhraseTranslationService._is_exact_phrase_candidate(candidate),
            )
            if cleaned is not None:
                return cleaned
        for entry in candidate.semantic_bundle:
            if not isinstance(entry, Mapping):
                continue
            semantic_gloss = specific_gloss_from_definition_and_semantic_core(
                semantic_core=entry.get("semantic_core_terms"),
                definition=entry.get("surface_gloss") or entry.get("head_gloss"),
                negative_contrast=entry.get("negative_contrast"),
            )
            cleaned = PhraseTranslationService._human_facing_definition(
                semantic_gloss
                or (
                    str(entry.get("surface_gloss") or entry.get("head_gloss") or "").strip()
                    or None
                ),
                token=candidate.token,
                exact_token=PhraseTranslationService._is_exact_phrase_candidate(candidate),
            )
            if cleaned is not None:
                return cleaned
        fallback = root_term_fallback_gloss(
            candidate.semantic_bundle,
            candidate.root_group_alignments,
            semantic_core=candidate.definition_trace.get("selected_semantic_core"),
            negative_contrast=candidate.definition_trace.get("selected_negative_contrast"),
            token=candidate.token,
        )
        if fallback is not None:
            return fallback
        return None

    @staticmethod
    def _translation_gloss_for_candidate(
        candidate: PhraseTokenCandidate,
    ) -> str | None:
        """Derive the token's render-only gloss from safe lexical evidence.

        Phrase candidates deliberately keep raw definitions for traceability.
        This field is the separate surface contract consumed by deterministic
        rendering and LLM payloads so diagnostic metalanguage cannot escape into
        translations.
        """

        trace = candidate.definition_trace
        semantic_core = trace.get("selected_semantic_core")
        negative_contrast = trace.get("selected_negative_contrast")
        for value in (
            candidate.definition,
            trace.get("surface_gloss"),
            trace.get("selected_definition"),
            candidate.bundle_surface_gloss,
            candidate.bundle_head_gloss,
            candidate.dictionary_rescue_gloss,
            candidate.weak_fallback_gloss,
            trace.get("raw_selected_definition"),
            candidate.raw_definition,
            *candidate.alternates,
        ):
            cleaned = clean_translation_gloss(
                value,
                semantic_core=semantic_core,
                negative_contrast=negative_contrast,
                token=candidate.token,
            )
            if cleaned is not None:
                return cleaned
        return root_term_fallback_gloss(
            semantic_core,
            candidate.semantic_bundle,
            candidate.root_group_alignments,
            negative_contrast=negative_contrast,
            token=candidate.token,
        )

    @staticmethod
    def _is_exact_token_candidate(
        token: str,
        candidate: Mapping[str, object],
    ) -> bool:
        """Return whether a serialized candidate is an exact whole-token read.

        Numeric dictionary diagnostics are safe to display only when the chosen
        evidence describes the complete source token, not a submorph inside a
        larger decomposition. This predicate keeps that distinction local to
        phrase-facing cleanup.
        """

        normalized_token = token.upper()
        morphs = candidate.get("morphs")
        if not isinstance(morphs, Sequence) or isinstance(morphs, (str, bytes)):
            return False
        cleaned_morphs = [
            str(morph).upper()
            for morph in morphs
            if isinstance(morph, str) and morph.strip()
        ]
        return cleaned_morphs == [normalized_token]

    @staticmethod
    def _is_exact_token_meaning(
        token: str,
        candidate: Mapping[str, object],
        meaning: Mapping[str, object],
    ) -> bool:
        """Return whether one meaning row belongs to an exact-token candidate."""

        if not PhraseTranslationService._is_exact_token_candidate(token, candidate):
            return False
        morph = str(meaning.get("morph") or "").upper()
        return morph == token.upper()

    @staticmethod
    def _is_exact_phrase_candidate(candidate: PhraseTokenCandidate) -> bool:
        """Return whether a phrase candidate represents one whole token."""

        return [morph.upper() for morph in candidate.morphs] == [candidate.token.upper()]

    def _annotate_chosen_parse_traces(
        self,
        *,
        tokens: Sequence[str],
        token_payloads: list[dict[str, object]],
        chosen_parse: PhraseParseCandidate,
    ) -> None:
        """Attach parse-aware trace context to the winning token candidates.

        Token analysis happens before the phrase beam search picks a winner, so
        the raw token payloads do not yet know which candidate survived or what
        local relation structure helped it win. This pass stitches that context
        back onto the chosen candidates for verbose output and footnotes.
        """

        for index, candidate in enumerate(chosen_parse.token_choices):
            relation_context = self._relation_context_for_index(
                chosen_parse=chosen_parse,
                tokens=tokens,
                index=index,
            )
            trace = dict(candidate.definition_trace)
            trace["relation_context"] = relation_context
            trace["selection_reason"] = self._selection_reason_for_candidate(
                candidate=candidate,
                token_payload=token_payloads[index] if index < len(token_payloads) else None,
                relation_context=relation_context,
            )
            candidate.definition_trace = trace
            candidate.chosen_in_parse = True

            if index >= len(token_payloads):
                continue
            token_candidates = token_payloads[index].get("candidates")
            if not isinstance(token_candidates, list):
                continue
            for token_candidate in token_candidates:
                if not isinstance(token_candidate, dict):
                    continue
                token_candidate["chosen_in_parse"] = self._candidate_matches_choice(
                    token_candidate,
                    candidate,
                )
                if not token_candidate["chosen_in_parse"]:
                    continue
                token_trace = token_candidate.get("definition_trace")
                merged_trace = dict(token_trace) if isinstance(token_trace, Mapping) else {}
                merged_trace["relation_context"] = relation_context
                merged_trace["selection_reason"] = trace["selection_reason"]
                token_candidate["definition_trace"] = merged_trace

    @staticmethod
    def _candidate_matches_choice(
        token_candidate: Mapping[str, object],
        choice: PhraseTokenCandidate,
    ) -> bool:
        """Match a serialized token candidate to the chosen parse candidate."""

        rank = token_candidate.get("rank")
        if isinstance(rank, int) and rank != choice.rank:
            return False
        analysis_type = str(token_candidate.get("analysis_type") or "")
        morphs = token_candidate.get("morphs")
        serialized_morphs = [
            str(morph) for morph in morphs
        ] if isinstance(morphs, Sequence) and not isinstance(morphs, (str, bytes)) else []
        return (
            analysis_type == choice.analysis_type
            and serialized_morphs == list(choice.morphs)
        )

    @staticmethod
    def _relation_context_for_index(
        *,
        chosen_parse: PhraseParseCandidate,
        tokens: Sequence[str],
        index: int,
    ) -> dict[str, object]:
        """Summarize the adjacent parse relations for one chosen token."""

        context: dict[str, object] = {}
        if index > 0 and index - 1 < len(chosen_parse.relations):
            relation = chosen_parse.relations[index - 1]
            context["left"] = {
                "neighbor_token": tokens[index - 1].upper(),
                "relation": relation.relation,
                "direction": relation.direction,
                "score": relation.score,
            }
        if index < len(chosen_parse.relations):
            relation = chosen_parse.relations[index]
            if index + 1 < len(tokens):
                context["right"] = {
                    "neighbor_token": tokens[index + 1].upper(),
                    "relation": relation.relation,
                    "direction": relation.direction,
                    "score": relation.score,
                }
        return context

    @staticmethod
    def _selection_reason_for_candidate(
        *,
        candidate: PhraseTokenCandidate,
        token_payload: Mapping[str, object] | None,
        relation_context: Mapping[str, object],
    ) -> str:
        """Summarize why the chosen parse preferred this token reading."""

        parts: list[str] = []
        trace = candidate.definition_trace
        selected_source = str(trace.get("selected_source") or candidate.selected_source or "unknown")
        surface_gloss_strategy = str(trace.get("surface_gloss_strategy") or "").strip()
        selected_semantic_core = trace.get("selected_semantic_core")
        if isinstance(selected_semantic_core, Sequence) and not isinstance(
            selected_semantic_core, (str, bytes)
        ):
            semantic_terms = [str(term).strip() for term in selected_semantic_core if str(term).strip()]
            if semantic_terms:
                parts.append(
                    "Surface gloss came from semantic_core: "
                    + ", ".join(semantic_terms[:3])
                    + "."
                )
        elif surface_gloss_strategy == "cleaned_definition":
            parts.append("Surface gloss came from the cleaned lexical definition.")
        elif surface_gloss_strategy == "subroot_estimate":
            parts.append("Surface gloss came from the best surviving subroot estimate.")
        if selected_source != "unknown":
            parts.append(f"Selected {selected_source}-backed evidence survived for this token.")
        bundle_selection_reason = str(trace.get("bundle_selection_reason") or "").strip()
        if bundle_selection_reason:
            parts.append(bundle_selection_reason)
        negative_contrast_penalties = trace.get("negative_contrast_penalties")
        if isinstance(negative_contrast_penalties, Sequence) and not isinstance(
            negative_contrast_penalties, (str, bytes)
        ):
            penalties = [str(item).strip() for item in negative_contrast_penalties if str(item).strip()]
            if penalties:
                parts.append(
                    "Negative contrast penalized overlap with: "
                    + ", ".join(penalties[:3])
                    + "."
                )
        suppressed = trace.get("suppressed")
        if isinstance(suppressed, Sequence) and not isinstance(suppressed, (str, bytes)):
            for note in suppressed:
                if isinstance(note, str) and note.strip():
                    parts.append(note.strip())
                    break
        blind_mode_rescue_note = str(
            trace.get("blind_mode_rescue_note") or candidate.blind_mode_rescue_note or ""
        ).strip()
        if blind_mode_rescue_note:
            parts.append(blind_mode_rescue_note)
        runner_up = PhraseTranslationService._runner_up_candidate(token_payload, candidate)
        decision_trace = (
            dict(candidate.decision_trace)
            if isinstance(candidate.decision_trace, Mapping)
            else {}
        )
        decision_score = decision_trace.get("decision_score")
        runner_up_delta = decision_trace.get("runner_up_score_delta")
        selection_reason = decision_trace.get("selection_reason")
        if isinstance(decision_score, (int, float)):
            if isinstance(runner_up_delta, (int, float)):
                parts.append(
                    "Decision score "
                    f"{float(decision_score):.3f} (delta {float(runner_up_delta):.3f} "
                    "vs runner-up)."
                )
            else:
                parts.append(f"Decision score {float(decision_score):.3f}.")
        if isinstance(selection_reason, str) and selection_reason.strip():
            parts.append(selection_reason.strip())
        if runner_up is not None:
            parts.append(
                "Candidate score "
                f"{candidate.score:.2f} beat runner-up {float(runner_up.get('score') or 0.0):.2f}."
            )
        relation_bits: list[str] = []
        left = relation_context.get("left")
        if isinstance(left, Mapping):
            relation_bits.append(
                f"left relation {left.get('relation')} with {left.get('neighbor_token')}"
            )
        right = relation_context.get("right")
        if isinstance(right, Mapping):
            relation_bits.append(
                f"right relation {right.get('relation')} with {right.get('neighbor_token')}"
            )
        if relation_bits:
            parts.append("Parse context: " + "; ".join(relation_bits) + ".")
        return " ".join(parts).strip()

    @staticmethod
    def _runner_up_candidate(
        token_payload: Mapping[str, object] | None,
        candidate: PhraseTokenCandidate,
    ) -> Mapping[str, object] | None:
        if token_payload is None:
            return None
        candidates = token_payload.get("candidates")
        if not isinstance(candidates, list):
            return None
        for token_candidate in candidates:
            if not isinstance(token_candidate, Mapping):
                continue
            if PhraseTranslationService._candidate_matches_choice(token_candidate, candidate):
                continue
            return token_candidate
        return None

    @staticmethod
    def _report_progress(
        progress_reporter: PhraseProgressReporter | None,
        message: str,
        **metadata: object,
    ) -> None:
        """Emit a phrase-stage status update when a reporter is available.

        Phrase translation now exposes deterministic stage boundaries so the CLI
        can tell the user where a long-running request currently is. This helper
        keeps the service logic focused on translation while isolating the
        reporter's optional nature.
        """

        if progress_reporter is None:
            return
        progress_reporter.stage(message, **metadata)

    def _llm_logging_context(
        self,
        active_variants: Sequence[str] | None,
    ) -> dict[str, object]:
        """Resolve cache/logging metadata for phrase-level LLM render requests.

        Phrase renders operate on one insight variant at a time. Reusing that
        variant's SQLite connection and latest run id lets the render path share
        the existing prompt-hash cache without introducing a second store.
        """

        if not active_variants:
            return {}
        variant = str(active_variants[0])
        repository = getattr(self.word_service, "repository", None)
        llm_logging_target = getattr(repository, "llm_logging_target", None)
        if not callable(llm_logging_target):
            return {}
        conn, run_id = llm_logging_target(variant)
        context: dict[str, object] = {}
        if conn is not None:
            context["llm_query_db"] = conn
        if run_id is not None:
            context["llm_query_run_id"] = run_id
        return context

    @staticmethod
    def _translation_skeleton(
        tokens: Sequence[str],
        token_choices: Sequence[PhraseTokenCandidate],
        relations: Sequence[PhraseRelation],
    ) -> str:
        """Render a deterministic clause draft from chosen bundle-aware reads.

        The no-LLM path still needs to stay explainable and deterministic, but
        a flat token join is too weak for decomposition stress tests. This
        renderer therefore uses bundle heads and normalized function-word
        profiles to build the clause-shaped draft that both the CLI and the LLM
        refinement path consume.
        """

        chunks: list[str] = []
        for index, (token, candidate) in enumerate(zip(tokens, token_choices, strict=False)):
            left_relation = relations[index - 1] if index > 0 and index - 1 < len(relations) else None
            right_relation = relations[index] if index < len(relations) else None
            previous = token_choices[index - 1] if index > 0 else None
            following = token_choices[index + 1] if index + 1 < len(token_choices) else None
            chunk = PhraseTranslationService._clause_chunk_for_candidate(
                token=token,
                candidate=candidate,
                previous=previous,
                following=following,
                left_relation=left_relation,
                right_relation=right_relation,
            )
            if not chunk:
                continue
            if chunks and chunks[-1] in {"her", "in her"} and chunk.startswith("her "):
                chunk = chunk[4:].strip()
                if not chunk:
                    continue
            if chunks and chunks[-1] == chunk and chunk in {"and", "that", "in", "her"}:
                continue
            chunks.append(chunk)
        return " ".join(chunks).strip()

    @staticmethod
    def _clause_chunk_for_candidate(
        *,
        token: str,
        candidate: PhraseTokenCandidate,
        previous: PhraseTokenCandidate | None,
        following: PhraseTokenCandidate | None,
        left_relation: PhraseRelation | None,
        right_relation: PhraseRelation | None,
    ) -> str:
        """Choose a deterministic clause chunk for one token candidate.

        Clause composition only does local normalization. It should preserve the
        decomposition-led meaning while keeping function words compact and human
        readable instead of repeating abstract grammar labels.
        """

        profile = candidate.bundle_function_profile
        human_facing = PhraseTranslationService._human_facing_candidate_gloss(candidate)
        canonical_function_gloss = _FUNCTION_PROFILE_CANONICAL_GLOSSES.get(profile)
        if profile == "conjunction":
            return "and"
        if profile == "relative":
            return "that"
        if profile == "within_self":
            return "within itself"
        if (
            human_facing is not None
            and canonical_function_gloss is not None
            and not PhraseTranslationService._should_collapse_to_function_gloss(
                profile=profile,
                human_facing=human_facing,
                canonical_gloss=canonical_function_gloss,
            )
        ):
            return human_facing
        if profile == "locative":
            return "in"
        if profile == "imperative_existential":
            return "let there be"
        if profile == "feminine_locative_possessive":
            next_gloss = str(
                (
                    following.translation_gloss
                    or following.bundle_surface_gloss
                    or following.definition
                    or ""
                )
                if following is not None
                else ""
            ).strip().lower()
            if next_gloss.startswith("her "):
                return "in her"
            if left_relation is not None and left_relation.relation == "relational_attachment":
                return "in her"
            return "her"

        if human_facing is not None:
            return human_facing
        raise RuntimeError(
            f"Phrase token {token.upper()} reached clause rendering without a grounded gloss."
        )

    @staticmethod
    def _should_collapse_to_function_gloss(
        *,
        profile: str,
        human_facing: str,
        canonical_gloss: str,
    ) -> bool:
        """Prefer compact function words when the lexical gloss is still scaffolding.

        Phrase rendering wants lexical meanings like `I am` to beat generic
        function-profile shorthand such as `in`, but it should still collapse
        verbose scaffolding like `additive conjunction that links` back to
        compact English function words.
        """

        normalized = " ".join(human_facing.strip().lower().split())
        if not normalized:
            return True
        if normalized == canonical_gloss:
            return True
        if is_meta_linguistic_gloss(normalized):
            return True
        if normalized in _WEAK_PRIMARY_RESCUE_GLOSSES:
            return True
        if profile == "conjunction":
            return "conjunction" in normalized or normalized.startswith("and ")
        if profile == "relative":
            return normalized in {"relation", "subordination", "reference"}
        if profile == "locative":
            return normalized in {"place", "position", "location", "state", "being", "existence"}
        if profile == "feminine_locative_possessive":
            return normalized in {"her", "possession", "locative relation"}
        return False

    @staticmethod
    def _parse_confidence(parse: PhraseParseCandidate) -> float:
        if not parse.token_choices:
            return 0.0
        return sum(candidate.confidence for candidate in parse.token_choices) / float(
            len(parse.token_choices)
        )

    @staticmethod
    def _phrase_fnp_for_candidate(candidate: PhraseTokenCandidate) -> PhraseFNPAnalysis:
        """Return the compact FNP token summary used by phrase grammar scoring."""

        return phrase_fnp_analysis(
            token=candidate.token,
            label=candidate.fnp_function,
            confidence=candidate.fnp_confidence,
            profile=candidate.fnp_profile,
            warnings=candidate.fnp_warnings,
        )

    def _apply_unknown_token_context_refinement(
        self,
        *,
        phrase: str,
        chosen_parse: PhraseParseCandidate,
        llm_context: str | None,
        progress_reporter: PhraseProgressReporter | None,
        llm_logging_context: Mapping[str, object] | None,
    ) -> dict[str, object]:
        """Refine unknown-source token glosses with neighboring phrase context.

        Some tokens survive parse selection with only ``source=unknown``
        evidence. This optional pass asks the LLM for a constrained lexical
        gloss using immediate neighbors and then merges only replacements that
        pass the same lexical-cleanliness gates as deterministic glosses.
        """

        unknown_indices = [
            index
            for index, candidate in enumerate(chosen_parse.token_choices)
            if self._is_unknown_source_candidate(candidate)
        ]
        if not unknown_indices:
            return {"applied": False, "updates": [], "warnings": []}

        payload = self._unknown_context_refinement_payload(
            phrase=phrase,
            chosen_parse=chosen_parse,
            unknown_indices=unknown_indices,
        )
        context = {
            "phrase": phrase,
            "llm_context": llm_context or DEFAULT_LLM_CONTEXT,
            "use_remote": self.word_service.llm_use_remote,
            "confidence": self._parse_confidence(chosen_parse),
            "progress_reporter": progress_reporter,
            "progress_label": "Refining unknown token glosses",
            "progress_stage_id": "unknown_context_refine",
            **dict(llm_logging_context or {}),
        }

        warnings: list[str] = []
        try:
            raw_refinement = self.unknown_token_refiner(payload, context)
        except Exception as exc:
            warnings.append(
                "Unknown-token context refinement unavailable; keeping deterministic glosses. "
                f"({exc})"
            )
            return {"applied": False, "updates": [], "warnings": warnings}

        refinements = (
            raw_refinement.get("refinements")
            if isinstance(raw_refinement, Mapping)
            else None
        )
        if not isinstance(refinements, Sequence) or isinstance(refinements, (str, bytes)):
            warnings.append(
                "Unknown-token context refinement returned no valid replacements."
            )
            return {"applied": False, "updates": [], "warnings": warnings}

        allowed_indexes = {index + 1 for index in unknown_indices}
        used_indexes: set[int] = set()
        updates: list[dict[str, object]] = []

        for entry in refinements:
            if not isinstance(entry, Mapping):
                continue
            raw_index = entry.get("index")
            try:
                index = int(raw_index)
            except (TypeError, ValueError):
                continue
            if (
                index not in allowed_indexes
                or index in used_indexes
                or index <= 0
                or index > len(chosen_parse.token_choices)
            ):
                continue

            candidate = chosen_parse.token_choices[index - 1]
            token = (candidate.token or "").strip().upper()
            replacement = self._normalize_unknown_context_replacement(
                entry.get("replacement"),
                token=token,
            )
            if replacement is None:
                continue

            previous_definition = candidate.definition
            if (
                isinstance(previous_definition, str)
                and previous_definition.strip()
                and previous_definition.strip() != replacement
                and previous_definition.strip() not in candidate.alternates
            ):
                candidate.alternates = [previous_definition.strip(), *candidate.alternates]

            candidate.definition = replacement
            candidate.translation_gloss = replacement
            if candidate.raw_definition is None:
                candidate.raw_definition = replacement

            trace = dict(candidate.definition_trace)
            trace["unknown_context_refined"] = True
            trace["unknown_context_original_definition"] = previous_definition
            trace["unknown_context_replacement"] = replacement
            reasoning = entry.get("reasoning")
            if isinstance(reasoning, str) and reasoning.strip():
                trace["unknown_context_reasoning"] = reasoning.strip()
            confidence_raw = entry.get("confidence")
            if isinstance(confidence_raw, (int, float)):
                trace["unknown_context_confidence"] = float(confidence_raw)
            candidate.definition_trace = trace

            updates.append(
                {
                    "index": index,
                    "token": token,
                    "replacement": replacement,
                    "previous_definition": previous_definition,
                }
            )
            used_indexes.add(index)

        if not updates:
            warnings.append(
                "Unknown-token context refinement returned replacements that did not pass lexical validation."
            )
            return {"applied": False, "updates": [], "warnings": warnings}

        chosen_parse.translation_skeleton = self._translation_skeleton(
            tokenize_words(phrase),
            chosen_parse.token_choices,
            chosen_parse.relations,
        )
        return {"applied": True, "updates": updates, "warnings": warnings}

    @classmethod
    def _unknown_context_refinement_payload(
        cls,
        *,
        phrase: str,
        chosen_parse: PhraseParseCandidate,
        unknown_indices: Sequence[int],
    ) -> dict[str, object]:
        """Build the constrained unknown-token payload for contextual refinement."""

        unknown_tokens: list[dict[str, object]] = []
        for index in unknown_indices:
            candidate = chosen_parse.token_choices[index]
            left_candidate = (
                chosen_parse.token_choices[index - 1]
                if index > 0
                else None
            )
            right_candidate = (
                chosen_parse.token_choices[index + 1]
                if index + 1 < len(chosen_parse.token_choices)
                else None
            )
            token = (candidate.token or "").strip().upper()
            current_gloss = cls._human_facing_candidate_gloss(candidate)
            unknown_tokens.append(
                {
                    "index": index + 1,
                    "token": token,
                    "current_gloss": current_gloss or unresolved_token_gloss(token),
                    "left_neighbor_gloss": (
                        cls._human_facing_candidate_gloss(left_candidate)
                        if left_candidate is not None
                        else None
                    ),
                    "right_neighbor_gloss": (
                        cls._human_facing_candidate_gloss(right_candidate)
                        if right_candidate is not None
                        else None
                    ),
                    "alternates": list(candidate.alternates[:3]),
                    "role_hint": candidate.role_hint,
                }
            )
        return {
            "phrase": phrase,
            "translation_skeleton": chosen_parse.translation_skeleton,
            "unknown_tokens": unknown_tokens,
            "token_count": len(chosen_parse.token_choices),
        }

    @staticmethod
    def _normalize_unknown_context_replacement(
        value: object,
        *,
        token: str,
    ) -> str | None:
        """Normalize candidate unknown-token replacements through lexical gates."""

        if not isinstance(value, str) or not value.strip():
            return None
        cleaned = clean_translation_gloss(value, token=token)
        if cleaned is None:
            return None
        normalized = cleaned.strip()
        if not normalized:
            return None
        lowered = normalized.lower()
        if lowered in {"unresolved term", token.lower()}:
            return None
        if normalized.upper() == unresolved_token_gloss(token):
            return None
        return normalized

    @staticmethod
    def _is_unknown_source_candidate(candidate: PhraseTokenCandidate) -> bool:
        """Return whether a phrase candidate still depends on unknown provenance."""

        selected_source = (
            str(candidate.selected_source or "").strip().lower()
            or str(candidate.definition_trace.get("selected_source") or "").strip().lower()
        )
        return selected_source in {"", "unknown"}

    def _attach_root_group_context_to_chosen_parse(
        self,
        *,
        chosen_parse: PhraseParseCandidate,
        token_payloads: list[dict[str, object]],
        variants: Iterable[str] | None,
        use_for_ranking: bool,
    ) -> None:
        """Attach Phase 3 root-group diagnostics to chosen phrase tokens.

        Why:
        phrase translation should expose root sense inventories only after the
        deterministic parse has been chosen, so diagnostics explain the chosen
        read without creating substring noise across every possible token parse.

        How:
        the method reuses the word service's live root-group report helpers and
        aligns each chosen token's morph provenance to compact root group
        summaries.

        Responsibility:
        enrich chosen token diagnostics and LLM render payloads without
        changing parse selection unless the caller already enabled Phase 4.
        """

        morphs = {
            morph
            for candidate in chosen_parse.token_choices
            for morph in candidate.morphs
            if isinstance(morph, str) and morph.strip()
        }
        reports = self.word_service._root_group_reports_for_morphs(
            morphs,
            variants=variants,
            cache={},
        )
        for candidate in chosen_parse.token_choices:
            proxy = {
                "morphs": list(candidate.morphs),
                "meanings": [
                    {
                        "morph": source.get("morph"),
                        "canonical": source.get("canonical"),
                        "definition": source.get("definition"),
                        "raw_definition": source.get("raw_definition"),
                        "semantic_core": source.get("semantic_core") or [],
                        "negative_contrast": source.get("negative_contrast") or [],
                        "source_cluster_id": source.get("source_cluster_id")
                        or source.get("cluster_id"),
                        "cluster_id": source.get("cluster_id"),
                        "definition_trace": {
                            "selected_source_detail": source,
                        },
                    }
                    for source in candidate.morph_sources
                ],
                "bundle_surface_gloss": candidate.bundle_surface_gloss,
                "bundle_head_gloss": candidate.bundle_head_gloss,
            }
            candidate.root_group_alignments = (
                self.word_service._candidate_root_group_alignments(
                    proxy,
                    reports_by_morph=reports,
                    evidence_word=candidate.token.upper(),
                )
            )
            candidate.translation_gloss = self._translation_gloss_for_candidate(candidate)

        for token_payload in token_payloads:
            token = str(token_payload.get("token") or "").upper()
            matching = [
                candidate
                for candidate in chosen_parse.token_choices
                if candidate.token.upper() == token
            ]
            if not matching:
                continue
            diagnostics = token_payload.setdefault("diagnostics", {})
            if isinstance(diagnostics, dict):
                diagnostics["root_groups"] = {
                    "enabled": True,
                    "used_for_ranking": use_for_ranking,
                    "alignments": list(matching[0].root_group_alignments),
                }

    @staticmethod
    def _phrase_render_payload(
        phrase: str,
        chosen_parse: PhraseParseCandidate,
    ) -> dict[str, object]:
        """Convert the chosen parse into a slim lay-render payload.

        Phrase rendering only needs the chosen token glosses, nearby
        alternatives, and relation structure. Keeping raw diagnostic prose out
        of the LLM payload reduces latency and avoids nudging the model back
        toward glossary-dump output.
        """

        token_choices: list[dict[str, object]] = []
        for candidate in chosen_parse.token_choices:
            trace = candidate.definition_trace
            translation_gloss = (
                candidate.translation_gloss
                or PhraseTranslationService._translation_gloss_for_candidate(candidate)
            )
            token_choices.append(
                {
                    "token": candidate.token,
                    "selected_source": candidate.selected_source,
                    "translation_gloss": translation_gloss,
                    "definition": translation_gloss,
                    "surface_gloss": translation_gloss,
                    "bundle_surface_gloss": clean_translation_gloss(
                        candidate.bundle_surface_gloss,
                        token=candidate.token,
                    ),
                    "bundle_head_gloss": clean_translation_gloss(
                        candidate.bundle_head_gloss,
                        token=candidate.token,
                    ),
                    "bundle_function_profile": candidate.bundle_function_profile,
                    "blind_mode_whole_word_rescue": candidate.blind_mode_whole_word_rescue,
                    "blind_mode_rescue_note": candidate.blind_mode_rescue_note,
                    "dictionary_rescue_gloss": clean_translation_gloss(
                        candidate.dictionary_rescue_gloss,
                        token=candidate.token,
                    ),
                    "weak_fallback_gloss": clean_translation_gloss(
                        candidate.weak_fallback_gloss,
                        token=candidate.token,
                    ),
                    "semantic_core": [
                        str(item)
                        for item in list(trace.get("selected_semantic_core") or [])[:5]
                    ],
                    "negative_contrast": [
                        str(item)
                        for item in list(trace.get("selected_negative_contrast") or [])[:4]
                    ],
                    "morphs": list(candidate.morphs),
                    "alternates": list(candidate.alternates[:3]),
                    "analysis_type": candidate.analysis_type,
                    "role_hint": candidate.role_hint,
                    "fnp_function": candidate.fnp_function,
                    "fnp_confidence": candidate.fnp_confidence,
                    "fnp_warnings": list(candidate.fnp_warnings[:3]),
                    "root_group_alignments": (
                        PhraseTranslationService._compact_root_group_alignments(
                            candidate.root_group_alignments
                        )
                    ),
                }
            )
        return {
            "phrase": phrase,
            "translation_skeleton": chosen_parse.translation_skeleton,
            "token_choices": token_choices,
            "relations": [asdict(relation) for relation in chosen_parse.relations],
            "phrase_function_sequence": list(chosen_parse.phrase_function_sequence),
            "grammar_score": chosen_parse.grammar_score,
            "grammar_evidence": list(chosen_parse.grammar_evidence),
            "grammar_warnings": list(chosen_parse.grammar_warnings),
            "score": chosen_parse.score,
        }

    @staticmethod
    def _compact_root_group_alignments(
        alignments: Sequence[Mapping[str, object]],
    ) -> list[dict[str, object]]:
        """Keep root-group render hints bounded for LLM phrase prompts."""

        compact: list[dict[str, object]] = []
        for alignment in list(alignments)[:2]:
            if not isinstance(alignment, Mapping):
                continue
            root = str(alignment.get("root") or alignment.get("morph") or "").strip()
            summary = str(
                alignment.get("summary")
                or alignment.get("label")
                or alignment.get("selected_definition")
                or alignment.get("definition")
                or ""
            ).strip()
            if len(summary) > 160:
                summary = summary[:157].rstrip() + "..."
            row: dict[str, object] = {}
            if root:
                row["root"] = root
            if summary:
                row["summary"] = summary
            score = alignment.get("score") or alignment.get("similarity")
            if isinstance(score, (int, float)):
                row["score"] = round(float(score), 4)
            if row:
                compact.append(row)
        return compact

    @staticmethod
    def _phrase_bundle_payload(
        phrase: str,
        chosen_parse: PhraseParseCandidate,
        *,
        parse_candidates: Sequence[PhraseParseCandidate],
    ) -> dict[str, object]:
        """Build the dual-track payload used by bundled phrase LLM rendering.

        The LLM bundle now serves two related but distinct render tasks:
        1) rank-1 strict phrasing that stays locked to the chosen parse; and
        2) contextual phrasing that may choose among top-ranked parse options.
        Keeping both tracks in one payload lets one model request produce both
        outputs while preserving deterministic footnotes on the rank-1 parse.
        """

        rank1_payload = PhraseTranslationService._phrase_render_payload(
            phrase,
            chosen_parse,
        )
        contextual_options: list[dict[str, object]] = []
        for candidate in list(parse_candidates)[:3]:
            if not isinstance(candidate, PhraseParseCandidate):
                continue
            option_payload = PhraseTranslationService._phrase_render_payload(
                phrase,
                candidate,
            )
            contextual_options.append(
                {
                    "parse_rank": int(candidate.rank),
                    **option_payload,
                }
            )
        if not contextual_options:
            contextual_options.append(
                {
                    "parse_rank": 1,
                    **rank1_payload,
                }
            )
        return {
            **rank1_payload,
            "rank1_parse_payload": rank1_payload,
            "contextual_parse_options": contextual_options,
        }
