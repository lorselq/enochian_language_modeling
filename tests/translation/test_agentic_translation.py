from __future__ import annotations

import argparse
import sys
import types
from types import SimpleNamespace

import pytest


def _install_fasttext_shim() -> None:
    """Install minimal gensim shims before importing translation CLI modules.

    The broader translation tests install similar optional-dependency shims at
    module import time. These tests also import the public CLI, so they need the
    same lightweight FastText surface to avoid order-dependent real model loads.
    """

    gensim_module = sys.modules.setdefault("gensim", types.ModuleType("gensim"))
    gensim_utils = sys.modules.setdefault(
        "gensim.utils",
        types.ModuleType("gensim.utils"),
    )
    gensim_utils.simple_preprocess = lambda text, deacc=True, min_len=1: [str(text)]
    gensim_models = sys.modules.setdefault(
        "gensim.models",
        types.ModuleType("gensim.models"),
    )

    class _DummyFastText:
        """Provide the minimal FastText surface used by candidate lookups."""

        def __init__(self, *args, **kwargs) -> None:
            self.wv = self

        @classmethod
        def load(cls, _path: str) -> "_DummyFastText":
            return cls()

        def get_vector(self, _token: str) -> list[float]:
            return [0.0, 0.0, 0.0, 0.0]

        def similar_by_word(self, _word: str, topn: int = 5) -> list[tuple[str, float]]:
            return []

    gensim_models.FastText = _DummyFastText
    gensim_module.models = gensim_models
    gensim_module.utils = gensim_utils


_install_fasttext_shim()

from translation import cli as translation_cli
from translation.agentic_service import AgenticTranslationService
from translation.segment_constraints import resolve_required_segment_specs


class StubRepository:
    """Provide read-only evidence fixtures for the agentic harness tests.

    The production service talks to the large solo/debate SQLite databases.
    These fixtures keep unit tests fast while preserving the same curated tool
    shape: word evidence, accepted clusters, and FNP profile lookups.
    """

    variants = ["solo", "debate"]

    def require_variants(self, variants) -> None:
        assert all(variant in self.variants for variant in variants)

    def fetch_required_root_presence(self, roots, *, variants=None):
        return {
            root: {variant: ["cluster"] for variant in variants or []}
            for root in roots
        }

    def fetch_word_evidence(self, word: str, *, variants=None, **_kwargs):
        """Return empty residual support unless a test fixture overrides it."""

        return SimpleNamespace(
            word=word,
            variants_queried=list(variants or []),
            residual_semantics=[],
        )

    def fetch_clusters(self, morph: str, *, variants=None):
        """Return one compact accepted-cluster fixture for follow-up evidence."""

        source = list(variants or ["solo"])[0]
        return [
            SimpleNamespace(
                variant=source,
                cluster_id=101,
                run_id="run-1",
                ngram=morph,
                cluster_index=0,
                glossator_def=f"{morph} fixture gloss",
                residual_explained=None,
                residual_ratio=None,
                residual_headline=None,
                residual_focus_prompt=None,
                semantic_coverage=1.0,
                cohesion=0.8,
                semantic_cohesion=0.75,
                best_config=None,
                semantic_core=["fixture"],
                negative_contrast=["non-fixture"],
                residual_details=[],
                raw_definitions=[],
            )
        ]

    def fetch_root_fnp_profiles(self, morphs, *, variants=None):
        """Return no FNP profiles so tests focus on dossier orchestration."""

        return {}


class StubWordService:
    """Expose source-specific baseline translations to the harness.

    The harness must not merge solo and debate evidence. This stub returns
    intentionally different lower-ranked candidates so tests can assert source
    comparison and otherwise exploration behavior.
    """

    def __init__(self) -> None:
        self.repository = StubRepository()
        self.candidate_finder = SimpleNamespace(dictionary={"nazpsad": "dictionary-entry"})
        self.closed = False
        self.calls: list[dict[str, object]] = []

    def translate_word(self, word: str, **kwargs):
        """Return a source-aware word baseline with dictionary and compositional rows."""

        call = dict(kwargs)
        call["dictionary_snapshot"] = dict(self.candidate_finder.dictionary)
        self.calls.append(call)
        source = list(kwargs.get("variants") or ["solo"])[0]
        if word.upper() == "XNON":
            return {
                "word": word.upper(),
                "evidence": {"direct_clusters": 1, "residual_semantics": 0, "attested_definitions": 0},
                "candidates": [
                    {
                        "rank": 1,
                        "analysis_type": "whole_word_anchor",
                        "morphs": ["XNON"],
                        "confidence": 0.72,
                        "score": 1.0,
                        "synthesized_definition": "non-canonical object",
                        "concatenated_meanings": "non-canon fixture",
                        "meanings": [
                            {
                                "morph": "XNON",
                                "definition": "non-canon fixture",
                                "provenance": "cluster",
                            }
                        ],
                    }
                ],
            }
        compositional = {
            "rank": 2,
            "analysis_type": "compositional",
            "morphs": ["NAZ", "PS", "AD"],
            "confidence": 0.84,
            "score": 1.8 if source == "debate" else 1.7,
            "synthesized_definition": "radiant judgment",
            "concatenated_meanings": "radiant justice",
            "score_breakdown": {"definition_counts": {"AD": 60, "PS": 2}},
            "decision_trace": {"selection_reason": "Compositional fixture retained."},
            "meanings": [
                {"morph": "NAZ", "definition": "linear form", "provenance": "cluster"},
                {
                    "morph": "PS",
                    "definition": "celestial",
                    "provenance": "cluster",
                    "definition_trace": {
                        "bundle_selection_reason": "Fixture selected the dominant PS bundle.",
                        "runner_ups": [
                            {
                                "definition": "divisive",
                                "source": "cluster",
                                "quality": "medium",
                                "cluster_id": 202,
                            }
                        ],
                    },
                },
                {
                    "morph": "AD",
                    "definition": "divine justice",
                    "provenance": "cluster",
                    "definition_trace": {
                        "bundle_selection_reason": "Fixture selected the dominant AD bundle.",
                        "runner_ups": [
                            {
                                "definition": "power",
                                "source": "cluster",
                                "quality": "high",
                                "cluster_id": 303,
                            }
                        ],
                    },
                },
            ],
        }
        result = {
            "word": word.upper(),
            "evidence": {
                "direct_clusters": 2,
                "residual_semantics": 0,
                "attested_definitions": 1,
                "rejected_morphs": ["AZP"] if source == "solo" else [],
            },
            "candidates": [
                {
                    "rank": 1,
                    "analysis_type": "dictionary_exact",
                    "morphs": [word.upper()],
                    "confidence": 0.98,
                    "score": 2.0,
                    "synthesized_definition": "cutting weapon"
                    if source == "solo"
                    else "edged weapon",
                    "concatenated_meanings": "sword" if source == "solo" else "blade",
                    "meanings": [
                        {
                            "morph": word.upper(),
                            "definition": "sword" if source == "solo" else "blade",
                            "provenance": "dictionary",
                        }
                    ],
                },
                compositional,
                {
                    "rank": 3,
                    "analysis_type": "compositional",
                    "morphs": ["PS", "AD"],
                    "confidence": 0.73,
                    "score": 1.5,
                    "synthesized_definition": "divisive power",
                    "concatenated_meanings": "divisive power",
                    "decision_trace": {"selection_reason": "Alternate PS/AD fixture retained."},
                    "meanings": [
                        {"morph": "PS", "definition": "divisive", "provenance": "cluster"},
                        {"morph": "AD", "definition": "power", "provenance": "cluster"},
                    ],
                },
            ],
        }
        if kwargs.get("speculative"):
            result["speculative_hypotheses"] = [
                {
                    "rank": 1,
                    "analysis_type": "speculative_compositional",
                    "morphs": ["NAZ", "P", "SA", "D"],
                    "confidence": 0.61,
                    "score": 1.25,
                    "bundle_surface_gloss": "pillars separation distinction disturbance",
                    "concatenated_meanings": "pillars + separation + distinction + disturbance",
                    "decision_trace": {
                        "selection_reason": "Speculative split retained by shared separation motifs.",
                        "head_modifier_analysis": {
                            "head_roots": ["NAZ"],
                            "modifier_roots": ["P", "SA", "D"],
                            "distributed_motif_count": 3,
                            "transformational_gloss": (
                                "NAZ + P + SA + D: rigid/linear head + "
                                "separative modifiers => sword-like artifact"
                            ),
                        },
                    },
                    "head_modifier_analysis": {
                        "head_roots": ["NAZ"],
                        "modifier_roots": ["P", "SA", "D"],
                        "distributed_motif_count": 3,
                        "transformational_gloss": (
                            "NAZ + P + SA + D: rigid/linear head + "
                            "separative modifiers => sword-like artifact"
                        ),
                    },
                    "meanings": [
                        {"morph": "NAZ", "definition": "pillars", "provenance": "cluster"},
                        {"morph": "P", "definition": "separation", "provenance": "cluster"},
                        {"morph": "SA", "definition": "distinction", "provenance": "cluster"},
                        {"morph": "D", "definition": "disturbance", "provenance": "cluster"},
                    ],
                }
            ]
        return result

    def close(self) -> None:
        """Record close calls without touching external resources."""

        self.closed = True


class StubPhraseService:
    """Return a compact phrase baseline for kind=phrase tests."""

    def __init__(self) -> None:
        self.closed = False
        self.calls: list[dict[str, object]] = []

    def translate_phrase(self, phrase: str, **kwargs):
        """Return a chosen parse shaped like the production phrase service."""

        self.calls.append(dict(kwargs))
        source = list(kwargs.get("variants") or ["solo"])[0]
        return {
            "phrase": phrase,
            "evidence": {"direct_clusters": 1, "residual_semantics": 0, "attested_definitions": 1},
            "rendered_translation": f"{source} technical phrase",
            "lay_translation": f"{source} whole phrase reading",
            "lay_confidence": 0.76,
            "chosen_parse": {
                "rank": 1,
                "translation_skeleton": f"{source} phrase skeleton",
                "score": 1.6,
                "confidence": 0.8,
                "token_choices": [
                    {
                        "rank": 1,
                        "token": "OL",
                        "translation_gloss": "I",
                        "morphs": ["OL"],
                        "confidence": 0.8,
                    },
                    {
                        "rank": 1,
                        "token": "SONF",
                        "translation_gloss": "reign",
                        "morphs": ["SO", "N", "F"],
                        "confidence": 0.7,
                    }
                ],
            },
        }

    def close(self) -> None:
        """Record close calls without touching external resources."""

        self.closed = True


class StubAgenticService:
    """Act as a CLI-safe context manager for command tests.

    CLI tests should verify parser/renderer behavior without opening the real
    insights databases, so this object supplies the two service methods the CLI
    needs.
    """

    def __enter__(self):
        """Return the service stub as the context payload."""

        return self

    def __exit__(self, *_args):
        """Leave the stub context without side effects."""

        return None

    def build_dossier(self, text: str, **kwargs):
        """Return the requested fields so tests can assert CLI propagation."""

        return {
            "request": {
                "text": text,
                "kind": kwargs["kind"],
                "analysis_source": kwargs["analysis_source"],
                "dictionary_enabled": kwargs["allow_dictionary"],
                "whole_word_enabled": kwargs["allow_whole_word"],
            },
            "final_recommendation": {"translation": "stub reading"},
        }

    def render_markdown(self, dossier):
        """Render a stable Markdown line for CLI text assertions."""

        return f"# Agentic Translation Dossier: {dossier['request']['text']}\n"

    def compact_dossier(self, dossier):
        """Mirror the production summary hook used by JSON CLI output."""

        return dossier


def _service() -> AgenticTranslationService:
    """Build a harness fixture with canon and non-canon dictionary metadata."""

    return AgenticTranslationService(
        word_service=StubWordService(),
        phrase_service=StubPhraseService(),
        raw_dictionary_entries=[
            {
                "word": "NAZPSAD",
                "normalized": "nazpsad",
                "canon_word": True,
                "definition": "sword",
            },
            {
                "word": "XNON",
                "normalized": "xnon",
                "canon_word": False,
                "definition": "non-canon fixture",
            },
        ],
    )


def test_agentic_service_preserves_source_specific_baselines() -> None:
    """Keep solo/debate baselines separate in the public dossier contract."""

    dossier = _service().build_dossier(
        "NAZPSAD",
        kind="word",
        analysis_source="both",
        top_k=2,
        exploration_budget=4,
    )

    assert set(dossier["baseline_by_source"]) == {"solo", "debate"}
    assert dossier["source_comparison"]["disagreements"]
    assert any(
        packet["analysis_source"] == "solo"
        for packet in dossier["evidence_packets"]
    )
    assert any(
        exploration["trigger"] == "dictionary-vs-compositional conflict"
        for exploration in dossier["otherwise_explorations"]
    )
    assert dossier["translation_summary"]["final_definition"] == "sword"
    assert dossier["final_recommendation"]["translation"] == "sword"
    considerations = dossier["translation_summary"]["root_considerations"]
    considered_morphs = {row["morph"] for row in considerations}
    assert {"NAZPSAD", "NAZ", "PS", "AD"}.issubset(considered_morphs)
    ps = next(row for row in considerations if row["morph"] == "PS")
    ad = next(row for row in considerations if row["morph"] == "AD")
    assert ps["candidate_role"] == "alternate_candidate"
    assert ps["alternate_definitions"][0]["definition"] == "divisive"
    assert ad["alternate_definitions"][0]["definition"] == "power"
    assert ad["definition_counts"] == {"AD": 60}


def test_agentic_root_considerations_dedupe_repeated_morphs() -> None:
    """Repeated morphs across top candidates should aggregate, not spam rows."""

    dossier = _service().build_dossier(
        "NAZPSAD",
        kind="word",
        analysis_source="solo",
        top_k=3,
        exploration_budget=4,
    )

    considerations = dossier["translation_summary"]["root_considerations"]
    ps_rows = [row for row in considerations if row["morph"] == "PS"]
    ad_rows = [row for row in considerations if row["morph"] == "AD"]

    assert len(ps_rows) == 1
    assert len(ad_rows) == 1
    assert len(ps_rows[0]["candidate_occurrences"]) == 2


def test_agentic_markdown_is_bounded_but_shows_roots_considered() -> None:
    """Default text output should answer the root-tuning questions directly."""

    service = _service()
    dossier = service.build_dossier(
        "NAZPSAD",
        kind="word",
        analysis_source="solo",
        top_k=2,
        exploration_budget=4,
    )

    rendered = service.render_markdown(dossier)

    assert "## Final Definition" in rendered
    assert "## Etymological Breakdown" in rendered
    assert "## Roots Considered" in rendered
    assert "`PS`: celestial [solo rank 2; alternate_candidate]" in rendered
    assert "Other possibilities: divisive" in rendered
    assert "`AD`: divine justice [solo rank 2; alternate_candidate]" in rendered


def test_agentic_markdown_shows_exploratory_hypotheses() -> None:
    """Speculative branches should be readable without replacing the winner."""

    service = _service()
    dossier = service.build_dossier(
        "NAZPSAD",
        kind="word",
        analysis_source="solo",
        top_k=2,
        exploration_budget=4,
        speculative=True,
    )

    rendered = service.render_markdown(dossier)

    assert "## Exploratory Hypotheses" in rendered
    assert "`NAZ + P + SA + D`" in rendered
    assert "pillars separation distinction disturbance" in rendered
    assert "Head/modifiers: head=NAZ; modifiers=P+SA+D" in rendered
    assert "Distributed motif roots: 3" in rendered
    assert "sword-like artifact" in rendered
    assert dossier["translation_summary"]["final_definition"] == "sword"


def test_agentic_compact_json_summarizes_trace_instead_of_dumping_it() -> None:
    """Summary JSON should stay small while preserving tool-use accounting."""

    service = _service()
    dossier = service.build_dossier(
        "NAZPSAD",
        kind="word",
        analysis_source="solo",
        top_k=2,
        exploration_budget=4,
    )

    compact = service.compact_dossier(dossier)

    assert "research_trace" not in compact
    assert compact["research_trace_summary"]["event_count"] > 0


def test_agentic_service_labels_non_canon_dictionary_support() -> None:
    """Expose solo/non-canon support instead of treating it as canon evidence."""

    dossier = _service().build_dossier(
        "XNON",
        kind="word",
        analysis_source="solo",
        exploration_budget=2,
    )

    dictionary_packets = [
        packet
        for packet in dossier["evidence_packets"]
        if packet["packet_type"] == "dictionary_entry"
    ]
    assert dictionary_packets
    assert dictionary_packets[0]["canon_status"] == "non_canon"


def test_agentic_service_suppresses_dictionary_packets_and_labels_when_disabled() -> None:
    """Blind dossiers must not leak dictionary packets or dictionary labels."""

    service = _service()
    dossier = service.build_dossier(
        "NAZPSAD",
        kind="word",
        analysis_source="solo",
        exploration_budget=2,
        allow_dictionary=False,
    )

    assert dossier["request"]["dictionary_enabled"] is False
    assert dossier["request"]["blind_mode_enabled"] is True
    assert service.word_service.calls[0]["allow_dictionary"] is False
    assert service.word_service.calls[0]["dictionary_snapshot"] == {}
    assert service.word_service.candidate_finder.dictionary == {
        "nazpsad": "dictionary-entry"
    }
    assert not any(
        packet["packet_type"] == "dictionary_entry"
        for packet in dossier["evidence_packets"]
    )
    assert any(
        packet.get("canon_status") == "unclassified_without_dictionary"
        for packet in dossier["evidence_packets"]
        if packet["packet_type"] != "baseline_summary"
    )


def test_agentic_service_supports_phrase_kind_with_stubbed_phrase_service() -> None:
    """Route phrase dossiers through the phrase baseline tool."""

    dossier = _service().build_dossier(
        "OL SONF",
        kind="phrase",
        analysis_source="debate",
        exploration_budget=1,
    )

    assert list(dossier["baseline_by_source"]) == ["debate"]
    assert dossier["hypotheses"][0]["analysis_source"] == "debate"
    assert dossier["final_recommendation"]["translation"] == dossier["readings"]["interpretive"]
    assert dossier["final_recommendation"]["translation"] != "I"
    assert dossier["hypotheses"][0]["morphs"] == ["OL", "SO", "N", "F"]


def test_agentic_service_passes_blind_flags_to_phrase_baseline() -> None:
    """Phrase dossiers should reuse the same blind controls as word dossiers."""

    service = _service()
    dossier = service.build_dossier(
        "OL SONF",
        kind="phrase",
        analysis_source="debate",
        allow_dictionary=False,
        allow_whole_word=False,
    )

    assert dossier["request"]["whole_word_enabled"] is False
    assert dossier["request"]["blind_mode_enabled"] is True
    assert service.phrase_service.calls[0]["allow_dictionary"] is False
    assert service.phrase_service.calls[0]["allow_whole_word"] is False


def test_agentic_service_routes_required_segments_to_phrase_baselines() -> None:
    word_service = StubWordService()
    phrase_service = StubPhraseService()
    service = AgenticTranslationService(
        word_service=word_service,
        phrase_service=phrase_service,
    )
    constraints = resolve_required_segment_specs(
        "OL DORPHAL MADRIAX",
        ["0:L", "1:HAL", "2:AX@5"],
        phrase=True,
    )

    dossier = service.build_dossier(
        "OL DORPHAL MADRIAX",
        kind="phrase",
        analysis_source="solo",
        required_segments=constraints,
    )

    assert phrase_service.calls[0]["required_segments"] == constraints
    assert dossier["request"]["required_segments"] == [
        constraint.as_dict() for constraint in constraints
    ]


def test_translation_cli_registers_agentic_translate_command() -> None:
    """Expose agentic-translate through the translation CLI parser."""

    parser = translation_cli.build_parser()
    args = parser.parse_args(
        [
            "agentic-translate",
            "NAZPSAD",
            "--analysis-source",
            "solo",
            "--no-dictionary",
            "--no-whole-words",
        ]
    )

    assert args.command == "agentic-translate"
    assert args.text == "NAZPSAD"
    assert args.analysis_source == "solo"
    assert args.allow_dictionary is False
    assert args.allow_whole_word is False
    assert args.handler == translation_cli._run_agentic_translate


def test_translation_cli_accepts_agentic_markdown_format_alias() -> None:
    """Make the Markdown renderer discoverable as an explicit format."""

    parser = translation_cli.build_parser()
    args = parser.parse_args(
        ["agentic-translate", "NAZPSAD", "--format", "markdown"]
    )

    assert args.format == "markdown"


def test_agentic_cli_accepts_speculative_toggle() -> None:
    """Expose speculative exploration controls on the dossier command."""

    parser = translation_cli.build_parser()
    args = parser.parse_args(
        [
            "agentic-translate",
            "NAZPSAD",
            "--no-speculative",
            "--translation-profile",
            "separation_artifact",
        ]
    )

    assert args.speculative is False
    assert args.translation_profile == "separation_artifact"


def test_agentic_cli_accepts_zero_based_phrase_required_segments() -> None:
    parser = translation_cli.build_parser()

    args = parser.parse_args(
        [
            "agentic-translate",
            "OL DORPHAL MADRIAX",
            "--require-segment",
            "0:L",
            "1:HAL",
            "2:AX@5",
        ]
    )

    assert args.require_segment == [["0:L", "1:HAL", "2:AX@5"]]


def test_agentic_required_segment_help_shows_complete_piripsax_split() -> None:
    from enochian_lm.analysis import cli as enlm_cli

    for parser in (translation_cli.build_parser(), enlm_cli._build_parser()):
        subparsers = next(
            action
            for action in parser._actions
            if isinstance(action, argparse._SubParsersAction)
        )
        command = subparsers.choices["agentic-translate"]
        help_text = command.format_help()

        assert "PIRIPS -> PIR | IPS" in help_text
        assert (
            f"poetry run {command.prog} PIRIPSAX \\\n"
            "      --require-segment PIR@0 IPS@3 AX@6 \\\n"
            "      --format json --detail full --pretty"
        ) in help_text
        assert "--require-segment AX@6" in help_text
        assert "--require-segment 1:AX@6" in help_text

        args = parser.parse_args(
            [
                "agentic-translate",
                "PIRIPSAX",
                "--require-segment",
                "PIR@0",
                "IPS@3",
                "AX@6",
            ]
        )
        constraints = resolve_required_segment_specs(
            args.text, args.require_segment[0], phrase=False
        )
        assert [(part.segment, part.start, part.end) for part in constraints] == [
            ("PIR", 0, 3),
            ("IPS", 3, 6),
            ("AX", 6, 8),
        ]


def test_agentic_required_root_failure_stops_before_service_or_llm(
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
        translation_cli.AgenticTranslationService,
        "from_config",
        classmethod(
            lambda cls, **_kwargs: pytest.fail(
                "Agentic service construction must not run"
            )
        ),
    )

    args = translation_cli.build_parser().parse_args(
        [
            "agentic-translate",
            "MADRIAX",
            "--require-segment",
            "AX@5",
            "--llm",
        ]
    )
    exit_code = translation_cli.agentic_translate_from_args(args)

    assert exit_code == 2
    assert "Required root AX is missing" in capsys.readouterr().err


def test_agentic_translate_from_args_renders_markdown(monkeypatch, capsys) -> None:
    """Render Markdown-oriented text without opening real databases in CLI tests."""

    monkeypatch.setattr(translation_cli, "_missing_db_paths", lambda _variants: [])
    monkeypatch.setattr(
        translation_cli.AgenticTranslationService,
        "from_config",
        classmethod(lambda cls, **_kwargs: StubAgenticService()),
    )

    args = translation_cli.build_parser().parse_args(
        ["agentic-translate", "NAZPSAD", "--kind", "word", "--analysis-source", "solo"]
    )
    exit_code = translation_cli.agentic_translate_from_args(args)
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "# Agentic Translation Dossier: NAZPSAD" in captured.out


def test_agentic_translate_from_args_renders_json(monkeypatch, capsys) -> None:
    """Keep JSON output available as the stable machine-readable contract."""

    monkeypatch.setattr(translation_cli, "_missing_db_paths", lambda _variants: [])
    monkeypatch.setattr(
        translation_cli.AgenticTranslationService,
        "from_config",
        classmethod(lambda cls, **_kwargs: StubAgenticService()),
    )

    args = translation_cli.build_parser().parse_args(
        ["agentic-translate", "NAZPSAD", "--format", "json", "--pretty"]
    )
    exit_code = translation_cli.agentic_translate_from_args(args)
    captured = capsys.readouterr()

    assert exit_code == 0
    assert '"final_recommendation"' in captured.out
    assert '"translation": "stub reading"' in captured.out


def test_agentic_translate_output_file_prints_done(
    monkeypatch,
    capsys,
    tmp_path,
) -> None:
    """Confirm successful file output with a short human-facing notice."""

    monkeypatch.setattr(translation_cli, "_missing_db_paths", lambda _variants: [])
    monkeypatch.setattr(
        translation_cli.AgenticTranslationService,
        "from_config",
        classmethod(lambda cls, **_kwargs: StubAgenticService()),
    )

    output_path = tmp_path / "dossier.md"
    args = translation_cli.build_parser().parse_args(
        [
            "agentic-translate",
            "NAZPSAD",
            "--output",
            str(output_path),
        ]
    )
    exit_code = translation_cli.agentic_translate_from_args(args)
    captured = capsys.readouterr()

    assert exit_code == 0
    assert output_path.read_text(encoding="utf-8").startswith(
        "# Agentic Translation Dossier: NAZPSAD"
    )
    assert captured.out == f"Done. Wrote dossier to {output_path}\n"


def test_enlm_parser_registers_agentic_translate_command() -> None:
    """Expose the dossier command through `poetry run enlm agentic-translate`."""

    from enochian_lm.analysis import cli as enlm_cli

    args = enlm_cli._build_parser().parse_args(
        ["agentic-translate", "NAZPSAD", "--analysis-source", "debate"]
    )

    assert args.command == "agentic-translate"
    assert args.analysis_source == "debate"


def test_research_preserves_transcription_and_indexes_repeated_forms():
    from translation.research_corpus import corpus, tokens
    from translation.research_session import windows

    text = "zu-resch [sic] gón go\u0301n? [LACUNA] " + "ses " * 78
    assert [t["token"] for t in tokens(text)[:4]] == ["ZURESCH", "GON", "GON", "SES"]
    assert "".join(w[2] for w in windows(text)) == text
    assert sum(end - start for start, end, _, _ in windows(text)) == 81
    assert len(corpus().context("SES")["examples"]) >= 2
    assert any(ref.startswith("K") for ref, _ in corpus().locations["OD"])


def test_model_can_investigate_and_revise_without_inventing_evidence():
    import json

    prompts = []

    def model(prompt):
        request = json.loads(prompt)
        prompts.append(request)
        key = next(
            k
            for k, p in request["evidence"].items()
            if p["packet_type"] == "context" and p["label"] == "XNON"
        )
        return json.dumps(
            dict(
                actions=[dict(tool="root", root="NON", index=0), dict(tool="query", index=0)],
                theories=[
                    dict(index=0, meaning="movement", reason="context", support=[key]),
                    dict(index=0, meaning="false", reason="bad", support=["invalid"]),
                ],
                interpretation="[movement]",
            )
        )

    service = _service()
    d = service.build_dossier("XNON", llm=True, model=model, max_llm_calls=2, exploration_budget=1)
    assert d["usage"]["calls"] == 2
    assert d["usage"]["actions"] == 1
    assert all(not c["llm"] for c in service.word_service.calls)
    assert prompts[1]["previous"][0]["meaning"] == "movement"
    assert any(p["label"] == "NON" for p in prompts[1]["evidence"].values())
    assert d["readings"] == {"grounded": "[XNON]", "interpretive": "[movement]"}
    assert d["final_recommendation"]["translation"] == d["translation_summary"]["final_definition"]
    assert [t["meaning"] for t in d["theories"]] == ["movement"]
    assert all(k in d["evidence_index"] for t in d["theories"] for k in t["support"])


def test_research_fallback_and_blind_mode():
    d = _service().build_dossier(
        "NAZPSAD", llm=True, model=lambda _: "invalid", max_llm_calls=1, allow_whole_word=False
    )
    assert d["warnings"] and d["usage"]["calls"] == 1
    assert not any(p["packet_type"] == "dictionary_entry" for p in d["evidence_packets"])
    assert not any(e.get("morph") == "NAZPSAD" for e in d["research_trace"])
    assert d["usage"]["render"] == "deterministic"


def test_agentic_preserves_alternative_parses_and_their_own_text():
    parses = [dict(rank=i, token_choices=[], translation_skeleton=str(i)) for i in (1, 2, 3, 4)]
    rows = _service()._candidate_rows(dict(parse_candidates=parses, rendered_translation="first"))
    assert [r["synthesized_definition"] for r in rows] == ["first", "2", "3", "4"]


def test_session_isolated_resume_and_invocation_budget(tmp_path, monkeypatch):
    from translation.research_session import translate_passage

    monkeypatch.chdir(tmp_path)
    service = _service()
    calls = []

    def model(prompt):
        calls.append(prompt)
        return "{}"

    opts = dict(session="trial", llm=True, model=model, max_llm_calls=1)
    first = translate_passage(service, "OL SONF " * 24, **opts)
    assert first["coverage"]["tokens"] == 48
    assert len(calls) == 1
    count = len(service.phrase_service.calls)
    again = translate_passage(service, "OL SONF " * 24, resume=True, **opts)
    assert again["readings"] == first["readings"]
    assert len(service.phrase_service.calls) == count
    with pytest.raises(ValueError):
        translate_passage(service, "SES", session="../unsafe")


@pytest.mark.parametrize("field", ["content", "reasoning_content", "reasoning"])
def test_generation_loop_stops_across_chunk_boundaries(field):
    from translation.research import GenerationStopped, read_stream

    chunks = (
        SimpleNamespace(
            choices=[SimpleNamespace(finish_reason=None, delta=SimpleNamespace(**{field: part}))]
        )
        for part in ["same ", "phrase repeated "] * 10
    )
    with pytest.raises(GenerationStopped, match="repetitive"):
        read_stream(chunks, {}, float("inf"))


def test_stopped_generation_only_falls_back_for_its_window():
    from translation.research import GenerationStopped
    from translation.research_session import translate_passage

    calls = []

    def interrupted(prompt):
        calls.append(prompt)
        raise GenerationStopped("output token limit")

    result = translate_passage(_service(), "OL SONF " * 23, llm=True, model=interrupted)
    assert len(calls) == result["usage"]["calls"] == len(result["windows"])
    assert "output token limit" in str(result["windows"][0]["warnings"])


def test_attested_status_requires_direct_sense():
    from translation.research import attested

    entry = dict(
        canon_status="canon",
        senses=[dict(definition="arrow", commentary="not used explicitly, derived from compounds")],
    )
    assert not attested(entry, "arrow")
    assert attested(entry, "and")


def test_quick_phrase_preserves_gaps_and_long_dictionary_senses():
    from translation.phrase_service import PhraseTranslationService

    service = _service()
    service.phrase_service = PhraseTranslationService(word_service=service.word_service)
    service._dictionary_by_norm["geno"] = dict(definition="from the Lord of Hosts", canon_word=False)
    service.word_service.repository.fetch_accepted_definition_glosses = lambda *a, **kw: {}
    service.word_service.repository.fetch_rejected_morphs = lambda *a, **kw: set()
    service.word_service.repository.fetch_clusters = lambda *a, **kw: []
    d = service.build_dossier("GENO XYZ", research_depth="quick", analysis_source="solo")
    assert d["readings"]["interpretive"] == "from the Lord of Hosts XYZ"
    assert d["coverage"] == {"tokens": 2, "grounded": 0, "proposed": 1}


def test_research_rejects_letter_metadata_and_decodes_cluster_json():
    from translation.research import gloss

    assert gloss("(enochian word for the letter 'N')") is None
    assert gloss("(the Enochian word for the digits 31)") is None
    assert gloss('{"DEFINITION":"movement"}') == "movement"
    assert gloss('{"DEFINITION":"movement","REJECTED":true}') is None


def test_benchmark_has_fixed_case_counts():
    from collections import Counter
    from translation.agentic_benchmark import cases

    assert Counter(c["group"] for c in cases()) == dict(word=100, phrase=30, prose=20, control=4)


def test_agentic_cli_leaf_and_research_options():
    parser = argparse.ArgumentParser()
    translation_cli.configure_agentic_translate_parser(parser)
    args = parser.parse_args(
        [
            "--leaf",
            "1a",
            "--block",
            "1",
            "--research-depth",
            "quick",
            "--max-llm-calls",
            "1",
            "--llm-mode",
            "local",
            "--session",
            "demo",
            "--resume",
        ]
    )
    assert (args.text, args.leaf, args.block, args.research_depth, args.max_llm_calls) == (
        None,
        "1a",
        1,
        "quick",
        1,
    )
    assert args.session == "demo" and args.resume


def test_zero_model_budget_never_invokes_model():
    d = _service().build_dossier(
        "XNON", llm=True, model=lambda _: pytest.fail("over budget"), max_llm_calls=0
    )
    assert d["usage"]["calls"] == 0


def _compare(parts, entries, **options):
    service = AgenticTranslationService(
        word_service=StubWordService(),
        raw_dictionary_entries=[
            dict(word=word, definition=value, canon_word=True) if isinstance(value, str)
            else dict(word=word, **value) for word, value in entries.items()
        ],
    )
    word = "".join(parts)
    required = resolve_required_segment_specs(
        word, [f"{m}@{len(''.join(parts[:i]))}" for i, m in enumerate(parts)], phrase=False
    )
    dossier = service.build_dossier(word, kind="word", required_segments=required, **options)
    summary = service.compact_dossier(dossier)
    assert summary["alignments"][0]["morphs"] == parts
    assert summary["proposed_definition"] == dossier["translation_summary"]["final_definition"]
    assert service.render_markdown(summary) == service.render_markdown(dossier)
    assert summary["proposed_definition"] in service.render_markdown(summary)
    return dossier


_FAMILY = {
    "MADRIAX": dict(definition="heavens", canon_word=True, commentary="alternate spelling of MADRIIAX"),
    "MADRIIAX": "heavens", "MADRID": "iniquity", "OADRIAX": "lower heavens",
    "PIRIPSAX": "heavens", "PIRIPSON": "heaven, third heaven", "PIRIPSOL": "heavens",
    "BLIORAX": "to comfort", "AX": dict(definition="surround", canon_word=False),
}


@pytest.mark.parametrize("parts, expected", [
    ("M AD RI", "heavens"), ("M AD RI AX", "heavens"),
    ("O AD RI", "lower heavens"), ("O AD RI AX", "lower heavens"),
    ("P I RI PS", "heavens"), ("P I RI PS AX", "heavens"),
])
def test_comparative_word_preserves_spans_and_distinguishes_inference(parts, expected):
    parts = parts.split()
    d = _compare(parts, _FAMILY)
    groups = d["segment_combinations"]
    assert len(groups) == len(parts) * (len(parts) + 1) // 2
    assert all("".join(parts)[g["start"]:g["end"]] == "".join(g["parts"]) for g in groups)
    assert d["proposed_definition"] == expected
    assert d["coverage"]["grounded"] == int(parts[-1] == "AX")
    assert d["usage"]["actions"] > 0
    h = d["compositional_hypotheses"][0]
    assert h["independent_endings"] == (3 if parts[0] == "P" else 1)
    if parts[0] != "P":
        assert next(g for g in groups if g["form"] == "ADRI")["interpretation"] == "heavens"
    if parts[0] == "M":
        assert d["comparative_evidence"]["entries"]["MADRID"]["evidence"] in h["against"]
    if parts[0] == "P":
        assert not {"PIR", "IPS"} & {g["form"] for g in groups}


def test_comparison_requires_independent_evidence_and_respects_blind_flags():
    parts = ["KA", "TU"]
    one = {"KATUL": "river"}
    assert _compare(parts, one)["proposed_definition"] == "unresolved"
    two = {**one, "KATUN": "river"}
    assert _compare(parts, two)["proposed_definition"] == "river"
    for opt in (dict(allow_dictionary=False), dict(allow_whole_word=False),
                dict(speculative=False), dict(exploration_budget=0), dict(reading="grounded")):
        d = _compare(parts, two, **opt)
        assert d["proposed_definition"] == "unresolved"
        assert not d["compositional_hypotheses"]
        if "allow_dictionary" in opt or "allow_whole_word" in opt:
            assert not d["comparative_evidence"]["entries"]


def test_constrained_model_must_cite_the_right_group_and_cannot_replace_the_parse():
    import json

    def model(prompt):
        request = json.loads(prompt)
        assert request["parts"] == ["KA", "TU"]
        assert "KATU" in request["combinations"]
        key = next(k for k, v in request["evidence"].items() if v["label"] == "KATUL")
        theory = dict(index=0, meaning="river", parts=["KA", "TU"], support=[key],
                      reason="The larger word names a river.", contributions=["unknown", "unknown"])
        return json.dumps(dict(theories=[
            theory, dict(theory, contributions=[f"river ({key})", "unknown"]),
            dict(theory, meaning="the semantic operation of absence")
        ], interpretation="[absence]"))

    d = _compare(["KA", "TU"], {"KATUL": "river"}, llm=True, model=model, max_llm_calls=1)
    assert d["readings"]["interpretive"] == "[river]"
    assert len(d["theories"]) == 1
    assert d["theories"][0]["support"][0] in d["evidence_index"]
    assert any("different group" in w for w in d["warnings"])
    assert any("concrete English" in w for w in d["warnings"])


def test_comparison_survives_model_failure_and_keeps_repeated_spans():
    d = _compare(["KA", "KA"], {"KAKA": "river"}, llm=True, model=lambda _: "invalid")
    assert d["readings"]["grounded"] == "river"
    assert [g["start"] for g in d["segment_combinations"]] == [0, 2, 0]
    assert d["warnings"]


def _source_service(monkeypatch):
    """Make the family visible only through the raw donors of accepted roots."""
    service = _service()
    repo = service.word_service.repository
    original = repo.fetch_clusters

    def fetch(root, **kwargs):
        rows = original(root, **kwargs)
        rows[0].raw_definitions = [
            SimpleNamespace(source_word=name, definition=meaning, tier="fixture")
            for name, meaning in [
                ("MADRID", "iniquity"), ("MADRIAX", "heavens"), ("MADRIIAX", "heavens"),
                ("OADRIAX", "lower heavens"), ("PIRIPSAX", "heavens"),
                ("PIRIPSOL", "heavens"), ("PIRIPSON", "heaven, third heaven"),
                ("BLIORAX", "to comfort"), ("P", "(the Enochian word for the digit 8)"),
            ] if root in name
        ]
        return rows

    monkeypatch.setattr(repo, "fetch_clusters", fetch)
    monkeypatch.setattr(service, "_dictionary_packet", lambda *_: pytest.fail("dictionary lookup"))
    return service


@pytest.mark.parametrize("form, split, expected", [
    ("MADRI", "M@0 AD@1 RI@3", "heavens"),
    ("MADRIAX", "M@0 AD@1 RI@3 AX@5", "heavens"),
    ("OADRI", "O@0 AD@1 RI@3", "lower heavens"),
    ("OADRIAX", "O@0 AD@1 RI@3 AX@5", "lower heavens"),
    ("PIRIPS", "P@0 I@1 RI@2 PS@4", "heavens"),
    ("PIRIPSAX", "P@0 I@1 RI@2 PS@4 AX@6", "heavens"),
])
@pytest.mark.parametrize("whole", [False, True])
def test_required_word_without_dictionary(monkeypatch, form, split, expected, whole):
    service = _source_service(monkeypatch)
    d = service.build_dossier(
        form, analysis_source="solo", allow_dictionary=False, allow_whole_word=whole,
        required_segments=resolve_required_segment_specs(form, split.split(), phrase=False),
    )
    assert d["proposed_definition"] == expected
    assert d["coverage"]["grounded"] == int(whole and form.endswith("AX"))
    assert not any(p["packet_type"] == "dictionary_entry" for p in d["evidence_packets"])
    if not whole:
        assert not any(p["label"] == form and p["packet_type"] == "source_gloss"
                       for p in d["evidence_packets"])
    assert "no dictionary" in service.render_markdown(d)
    assert d["comparative_evidence"]["relations"]
    assert not any(
        r["operation"] == "parallel endings" and {r["base"], r["form"]} == {"MADRIAX", "MADRIIAX"}
        for r in d["comparative_evidence"]["relations"]
    )


def test_open_stem_model_can_choose_boundaries_but_cannot_change_suffix(monkeypatch):
    import json

    def model(raw):
        prompt = json.loads(raw)
        assert prompt["parts"] == ["MADRI", "AX"]
        assert {"MADRI", "ADRI", "MA", "DRI"} <= set(prompt["combinations"])
        pair = next(k for k, v in prompt["ending_tests"].items() if "PIRIPSOL" in v)
        theory = dict(index=0, meaning="heavens", parts=["M", "ADRI", "AX"],
                      stem_gloss="heavenly", contributions=["unknown", "heaven", "unknown"],
                      support=prompt["primary_support"], comparison_id=pair,
                      reason="a fabricated quotation")
        return json.dumps(dict(theories=[theory, dict(theory, parts=["M", "ADR", "IAX"]),
                                          dict(theory, parts=["M", "ADIR", "AX"])]))

    service = _source_service(monkeypatch)
    d = service.build_dossier(
        "MADRIAX", llm=True, model=model, analysis_source="solo", allow_dictionary=False,
        required_segments=resolve_required_segment_specs("MADRIAX", ["AX@5"], phrase=False),
    )
    assert len(d["theories"]) == 1
    assert d["alignments"][0]["morphs"] == ["M", "ADRI", "AX"]
    report = service.render_markdown(d)
    assert "M + ADRI + AX" in report
    assert "PIRIPSOL “heavens”" in report and "a fabricated quotation" not in report


def test_component_ranking_never_uses_target_or_doubled_spelling():
    from translation.component_ranker import fold, rank

    assert fold("MADRIAX") == fold("MADRIIAX")
    ranked = rank("MADRIAX", [dict(form="ADRI"), dict(form="MA")],
                  {"MADRIAX": "heavens", "MADRIIAX": "heavens", "OADRIAX": "lower heavens"})
    assert ranked == [dict(group="ADRI", donor="OADRIAX", gloss="lower heavens")]


_NAZ_FAMILY = {
    "NAZ": "(something shaped like a rectangular prism)",
    "NAZARTH": "pillars of gladness",
    "NAZAVABH": "hyacinth pillars",
    "NAZPSAD": "sword",
    "NAPEAI": "swords",
    "NAPTA": "(two-edged) swords",
    "ARTH": "gladness",
    "AVABH": "hyacinth",
}


@pytest.mark.parametrize("word", ["NAZARTH", "NAZAVABH", "NAZPSAD"])
@pytest.mark.parametrize("dictionary", [False, True])
def test_prefix_family_contrasts_object_and_shape(monkeypatch, word, dictionary):
    import json

    service = AgenticTranslationService(
        word_service=StubWordService(),
        raw_dictionary_entries=[
            dict(word=k, definition=v, canon_word=True) for k, v in _NAZ_FAMILY.items()
        ],
    )
    if not dictionary:
        repo = service.word_service.repository
        original = repo.fetch_clusters

        def clusters(root, **kwargs):
            rows = original(root, **kwargs)
            rows[0].raw_definitions = [
                SimpleNamespace(source_word=k, definition=v, tier="test")
                for k, v in _NAZ_FAMILY.items() if root in k
            ]
            return rows

        monkeypatch.setattr(repo, "fetch_clusters", clusters)
        monkeypatch.setattr(service, "_dictionary_packet", lambda *_: pytest.fail("dictionary lookup"))

    def model(raw):
        prompt = json.loads(raw)
        assert prompt["parts"] == ["NAZ", word[3:]]
        assert "Nazareth" not in raw
        assert "rectangular prism" not in raw
        assert "prefix_family" not in prompt
        assert "gladness" not in prompt["instruction"]
        assert "visible" not in prompt["instruction"]
        assert not {"ARTH", "AVABH"} & {x["label"] for x in prompt["evidence"].values()}
        theory = dict(index=0, meaning=_NAZ_FAMILY[word], parts=["NAZ", word[3:]],
                      contributions=["prism-shaped", "abstract quality"], comparison_id="P1",
                      support=prompt["primary_support"])
        return json.dumps(dict(theories=[theory, dict(theory, parts=["NA", word[2:]])]))

    d = service.build_dossier(
        word, llm=True, model=model, analysis_source="solo", allow_dictionary=dictionary,
        required_segments=resolve_required_segment_specs(word, ["NAZ@0"], phrase=False),
    )
    assert d["proposed_definition"] == _NAZ_FAMILY[word]
    family = d["comparative_evidence"]["prefix_family"]
    assert family["longer_prefix"] == "NAZA"
    assert family["shared"] == "pillars"
    assert {r["tail"]: r["remainder"] for r in family["rows"]} == {
        "ARTH": "gladness", "AVABH": "hyacinth", "PSAD": None,
    }
    assert {r["word"] for r in family["controls"]} == {"NAPTA", "NAPEAI"}
    assert all(r["evidence"] in d["evidence_index"] for r in family["rows"])
    assert d["alignments"][0]["morphs"] == ["NAZ", word[3:]]
    assert len(d["theories"]) == 1
    report = service.render_markdown(service.compact_dossier(d))
    assert "NAZARETH" not in report
    assert "abstract quality" in report  # Never substitute the program's subtraction for a model role.
    assert "Program comparison" in report
    assert d["definition_basis"] == ("dictionary" if dictionary else "recorded source gloss")
    assert ("Without " + word) in report


def test_prefix_comparison_does_not_force_lexical_subtraction_on_ties():
    d = _compare(["TOR", "AN"], {"TORAN": "bright star", "TORIR": "bright star"})
    family = d["comparative_evidence"]["prefix_family"]
    assert family["shared"] is None
    assert not any(r["remainder"] for r in family["rows"])


def test_extrapolated_dictionary_entry_is_not_direct_attestation():
    from translation.research import attested

    assert not attested(dict(canon_status="canon", senses=[
        dict(definition="gladness", commentary="an extrapolation from NAZARTH")
    ]), "gladness")


def test_first_key_window_boundaries_preserve_invocation_and_charge():
    """Check source positions only. Never read a reference translation into a prompt."""
    import json
    from enochian_lm.common.config import get_config_paths
    from translation.research_corpus import tokens
    from translation.research_session import windows

    key = json.loads(get_config_paths()["dictionary"].with_name("enochian_keys.json").read_text())["K1"]
    text = " ".join(key[k] for k in ("ench_inv", "ench_chg"))
    parts = list(windows(text))
    assert "".join(p[2] for p in parts) == text
    forms = [entry["token"] for p in parts for entry in tokens(p[2])]
    assert len(forms) == 85
    assert forms[26:30] == ["NOBLOH", "ZIEN", "SOBA", "THIL"]
    assert forms[-4:] == ["NOCO", "MAD", "HOATH", "IAIDA"]


def test_phrase_641_words_timeout_then_continue_and_preserve_last_word():
    import json
    from translation.research import GenerationStopped

    service = _service()
    service.word_service.repository.fetch_source_glosses = lambda words, **kw: (
        (w, {"KEL": "light", "PEL": "wind", "TER": "end"}[w], "solo") for w in words
    )
    prompts = []

    def model(prompt):
        request = json.loads(prompt)
        prompts.append(request)
        if len(prompts) == 1:
            raise GenerationStopped("time limit")
        return json.dumps({k: "Then comes " + " ".join(a[1] for a in group)
                           for k, group in request["groups"].items()})

    text = "KEL PEL " * 320 + "TER."
    dossier = service.build_dossier(text, kind="phrase", analysis_source="solo", llm=True,
                                     model=model, allow_dictionary=False, research_depth="quick")
    assert dossier["coverage"]["tokens"] == 641
    assert len(prompts) == len(dossier["windows"]) == 20
    assert prompts[1]["previous_english"].endswith("light wind")
    assert dossier["usage"]["failed_windows"] == [dossier["windows"][0]["location"]]
    expected = "light wind " * 16 + ("Then comes " + "light wind " * 16) * 19 + "end."
    assert dossier["readings"]["interpretive"] == dossier["final_recommendation"]["translation"] == expected
    for data in (dossier, service.compact_dossier(dossier)):
        md = service.render_markdown(data)
        assert md.startswith("# Passage translation\n\n" + expected)
        assert "| 641 | TER | end |" in md
        assert md.count("# Passage translation") == 1
        assert "time limit" in md


def test_partial_model_output_keeps_successful_groups_and_fills_the_tail():
    import json

    service = _service()
    service.word_service.repository.fetch_source_glosses = lambda words, **kw: (
        (w, {"KEL": "light", "PEL": "wind", "TER": "end"}[w], "solo") for w in words
    )

    def model(prompt):
        payload = json.loads(prompt)
        assert len(payload["groups"]) == 3
        assert "evidence" not in payload
        return '{"1": "The light shines", "2": "[the wind blows]"}'

    d = service.build_dossier("KEL. PEL. TER.", kind="phrase", llm=True, model=model, max_llm_calls=1,
                              analysis_source="solo", allow_dictionary=False)
    assert d["readings"] == {"grounded": "light. wind. end.",
                             "interpretive": "The light shines. the wind blows. end."}
    assert d["translation_summary"]["final_definition"] == d["readings"]["interpretive"]
    assert d["usage"]["aligned_groups"] == 1
    assert d["alignments"][-1]["status"] == "supported"
    assert any("groups 3" in w for w in d["warnings"])


def test_phrase_honors_whole_word_suppression_and_grounded_reading():
    service = _service()
    service.word_service.repository.fetch_source_glosses = lambda *a, **kw: pytest.fail("whole-word lookup")
    d = service.build_dossier("KEL PEL", kind="phrase", allow_whole_word=False, llm=True,
                              reading="grounded", model=lambda *_: pytest.fail("generation"))
    assert list(d["readings"]) == ["grounded"]
    assert "[" not in d["final_recommendation"]["translation"]
    assert d["usage"]["calls"] == 0


def test_phrase_keeps_unknown_words_and_punctuation_without_brackets():
    from translation.phrase_reading import translate
    from translation.research_corpus import tokens

    text = "AAA, BBB CCC!"
    rows = [dict(**t, meaning=None, status="unknown") for t in tokens(text)]
    usage = {"calls": 0}
    result = translate(text, rows, {}, "", lambda p: '{"1":"AAA","2":"BBB"}', usage, [])
    assert result == text
    assert usage["aligned_groups"] == 1


def test_second_key_keeps_the_opening_question_together():
    import json
    from enochian_lm.common.config import get_config_paths
    from translation.research_session import windows

    key = json.loads(get_config_paths()["dictionary"].with_name("enochian_keys.json").read_text())["K2"]
    text = " ".join(key[k] for k in ("ench_inv", "ench_chg"))
    parts = list(windows(text))
    assert parts[0][2].rstrip().endswith("?")
    assert parts[0][1] == 22
    assert "".join(p[2] for p in parts) == text


def test_phrase_revises_a_gloss_list_without_replacing_a_complete_sentence():
    import json
    from translation.phrase_reading import translate
    from translation.research_corpus import tokens

    text = "ALA, ARA ZEZ ZA? RU XI."
    rows = [dict(**t, meaning=g, status="conjectured") for t, g in zip(
        tokens(text), ("flight", "perceive", "hidden", "sound", "listen", "again"))]
    prompts = []

    def model(prompt):
        request = json.loads(prompt)
        prompts.append(request)
        if len(prompts) == 1:
            return json.dumps({"1": "flight perceive hidden sound", "2": "Listen once more."})
        return json.dumps({"1": "Can those who fly hear the hidden sound?", "2": "Ignore this."})

    usage = {"calls": 0}
    reading = translate(text, rows, {}, "", model, usage, [], calls=2)
    assert reading == "Can those who fly hear the hidden sound? Listen once more."
    assert len(prompts[0]["groups"]["1"]) == 4
    assert list(prompts[1]["groups"]) == ["1"]
    assert usage["aligned_groups"] == 0


def test_repository_batches_exact_phrase_words_across_sources(tmp_path):
    import sqlite3
    from contextlib import closing
    from translation.repository import InsightsRepository

    path = tmp_path / "solo.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE raw_defs(source_word TEXT, definition TEXT)")
        db.executemany("INSERT INTO raw_defs VALUES(?, ?)", [
            (" AAA ", "wind"), ("aaa", "wind"), ("BBB", "light"), ("CCC", "unwanted")])
        db.commit()
    with closing(InsightsRepository(solo_path=path, debate_path=None)) as repo:
        assert list(repo.fetch_source_glosses(["AAA", "BBB"], variants=["solo"])) == [
            ("AAA", "wind", "solo"), ("BBB", "light", "solo")]


def test_phrase_review_can_improve_prose_and_cannot_erase_a_good_tail():
    import json
    from translation.phrase_reading import translate
    from translation.research_corpus import tokens

    text = "BA LA? ZEL VON."
    rows = [dict(**t, meaning=None, status="unknown") for t in tokens(text)]
    usage = {"calls": 0}
    prompts = []

    def model(prompt):
        req = json.loads(prompt)
        prompts.append(req)
        if req["phase"] == "draft":
            return '{"1":"Do you hear", "2":"The river answers"}'
        return '{"1":"Can you hear it"}'

    output = translate(text, rows, {"previous_english": "Listen."}, "", model, usage, [], calls=2)
    assert output == "Can you hear it? The river answers."
    assert usage["phases"] == ["draft", "review"]
    assert prompts[1]["draft"] == {"1": "Do you hear", "2": "The river answers"}
    assert prompts[1]["previous_english"] == "Listen."


def test_phrase_stream_has_no_elapsed_deadline_or_default_read_timeout(monkeypatch):
    import openai
    from translation import research

    seen = []

    class Client:
        def __init__(self, **kwargs):
            seen.append(kwargs["timeout"])
            self.chat = SimpleNamespace(completions=self)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def create(self, **options):
            from contextlib import nullcontext
            return nullcontext(iter([SimpleNamespace(choices=[SimpleNamespace(
                finish_reason="stop", delta=SimpleNamespace(content="finished"))])]))

    monkeypatch.setenv("LOCAL_OPENAI_API_BASE", "http://localhost.invalid/v1")
    monkeypatch.setenv("LOCAL_OPENAI_API_KEY", "test")
    monkeypatch.setenv("LOCAL_MODEL_NAME", "fixture")
    monkeypatch.delenv("PHRASE_RENDER_READ_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setattr(openai, "OpenAI", Client)
    monkeypatch.setattr(research, "time", SimpleNamespace(monotonic=lambda: pytest.fail("elapsed deadline")))
    assert research.ask("x", False, {}, phrase=True) == "finished"
    assert seen[0].read is None
    monkeypatch.setenv("PHRASE_RENDER_READ_TIMEOUT_SECONDS", "420")
    assert research.ask("x", False, {}, phrase=True) == "finished"
    assert seen[1].read == 420


def test_limited_phrase_calls_reach_the_last_window():
    import json

    phases = []
    def model(prompt):
        phases.append(json.loads(prompt)["phase"])
        return json.dumps({"1": "I hear the wind " * 8})

    d = _service().build_dossier("KEL PEL " * 48, kind="phrase", llm=True,
                                 model=model, max_llm_calls=3, analysis_source="solo")
    assert phases == ["draft"] * 3
    assert d["usage"]["calls"] == 3
    assert all(w["usage"]["render"] == "model" for w in d["windows"])


def _free_word_service(monkeypatch, entries):
    """The input glossary mimics source records, independent of the baseline fixture."""
    from translation import research

    service = _service()
    reads = []

    def fetch(words, *, variants):
        reads.append((set(words), list(variants)))
        for word, value in entries.items():
            if word in words:
                for variant in variants:
                    yield word, value, variant

    service.word_service.repository.fetch_source_glosses = fetch
    index = SimpleNamespace(
        warnings=[], locations={w: [("K1.ench_inv", i)] for i, w in enumerate(entries)},
        context=lambda *args: dict(count=0, examples=[], parallel_slots=[]),
    )
    monkeypatch.setattr(research, "corpus", lambda: index)
    return service, reads


def test_free_word_recovers_stem_without_copying_one_ending(monkeypatch):
    service, reads = _free_word_service(monkeypatch, {
        "KATUL": "wide river", "KATUN": "deep river", "KATUP": "stone",
    })
    dossier = service.build_dossier("KATU", allow_dictionary=False, analysis_source="both")
    assert dossier["proposed_definition"] == "river"
    assert dossier["alignments"][0]["status"] == "conjectured"
    assert dossier["definition_basis"] == "program inference"
    assert len(reads) == 1 and set(reads[0][1]) == {"solo", "debate"}
    assert len(dossier["alignments"][0]["evidence"]) == 2
    assert "stone" in dossier["reconstruction"]
    assert "Requested decomposition" not in service.render_markdown(dossier)
    assert service.render_markdown(service.compact_dossier(dossier)) == service.render_markdown(dossier)
    grounded = service.build_dossier("KATU", allow_dictionary=False, reading="grounded")
    assert grounded["proposed_definition"] == "unresolved"


def test_free_word_compares_long_suffix_and_accepts_cited_composition(monkeypatch):
    import json

    service, _ = _free_word_service(monkeypatch, {
        "PU": "to bring", "LANTO": "food", "ULANTO": "to eat", "LAN": "path", "TO": "water",
    })
    prompts = []

    def model(prompt):
        request = json.loads(prompt)
        prompts.append(request)
        refs = [k for k, e in request["evidence"].items() if e["label"] in ("PU", "LANTO")]
        return json.dumps(dict(theories=[dict(index=0, parts=["PU", "LANTO"], support=refs,
            meaning="to feed", contributions=["to bring", "food"],
            reason="Bringing food accounts for both pieces and leaves no unexplained initial.")],
            interpretation="[PULANTO]"))

    d = service.build_dossier("PULANTO", allow_dictionary=False, llm=True, model=model)
    assert ["PU", "LANTO"] in prompts[0]["divisions"]
    assert ["P", "ULANTO"] in prompts[0]["divisions"]
    assert d["alignments"][0]["morphs"] == ["PU", "LANTO"]
    assert d["final_recommendation"]["translation"] == d["translation_summary"]["final_definition"] == "to feed"
    assert "Bringing food" in d["reconstruction"]
    assert "PU + LANTO" in service.render_markdown(d)
    assert d["readings"]["interpretive"] == "[to feed]"


@pytest.mark.parametrize("bad,parts", [
    ("KAT", ["KA", "T"]), ("a quality of being", ["KA", "T"]),
    ("This is a long discussion of every possible derivation of this root", ["KA", "T"]),
    ("blue fire", ["KA", "R"]),
])
def test_free_word_repairs_invalid_proposals_without_leaking_short_targets(monkeypatch, bad, parts):
    import json

    service, reads = _free_word_service(monkeypatch, {
        "KA": "fire", "T": "red", "KAT": "secret", "KAAT": "hidden",
    })
    prompts = []

    def model(prompt):
        request = json.loads(prompt)
        prompts.append(request)
        return json.dumps(dict(theories=[dict(index=0, parts=parts if len(prompts) == 1 else ["KA", "T"],
            meaning=bad if len(prompts) == 1 else "red fire", contributions=["fire", "red"],
            support=request["primary_support"], reason="Both pieces occur separately.")]))

    d = service.build_dossier("KAT", allow_whole_word=False, llm=True, model=model, max_llm_calls=2)
    assert not {"KAT", "KAAT"}.intersection(reads[0][0])
    assert "secret" not in str(prompts) and "hidden" not in str(prompts)
    assert len(prompts) == 2 and "correction" in prompts[1]["context"]
    assert d["proposed_definition"] == "red fire"
    assert d["coverage"]["grounded"] == 0


def test_free_word_exact_source_wins_even_if_model_fails(monkeypatch):
    service, _ = _free_word_service(monkeypatch, {"KAT": "torch", "KA": "fire"})
    d = service.build_dossier("KAT", allow_dictionary=False, analysis_source="solo",
                              llm=True, model=lambda _: "bad JSON")
    assert d["proposed_definition"] == d["readings"]["grounded"] == "torch"
    assert d["definition_basis"] == "recorded source gloss"
    assert d["comparative_evidence"]["entries"]["KAT"]["sources"] == ["solo"]
    assert d["alignments"][0]["morphs"] == ["KAT"]


def test_free_word_matched_changes_predict_new_combination_without_target(monkeypatch):
    service, _ = _free_word_service(monkeypatch, {
        "KALU": "blue bird", "TALU": "green bird", "KARI": "blue fish",
    })
    d = service.build_dossier("TARI", allow_dictionary=False)
    assert d["proposed_definition"] == "green fish"
    assert d["alignments"][0]["morphs"] == ["TARI"]
    assert "T + ARI or TA + RI" in d["reconstruction"]
    assert len(d["compositional_hypotheses"]) == 1
    assert len(d["alignments"][0]["evidence"]) == 3
    assert d["alignments"][0]["status"] == "conjectured"


def test_free_word_hides_recorded_gloss_until_review_and_preserves_draft(monkeypatch):
    import json

    service, _ = _free_word_service(monkeypatch, {
        "KAT": "torch", "KAAT": "torch", "KA": "fire", "T": "red",
    })
    prompts = []

    def model(prompt):
        request = json.loads(prompt)
        prompts.append(request)
        direct = any(e["label"] == "KAT" for e in request["evidence"].values())
        return json.dumps(dict(theories=[dict(
            index=0, meaning="torch" if direct else "red fire", parts=["KA", "T"],
            contributions=["fire", "possible color"], support=request["primary_support"],
            reason="The color is uncertain.",
        )]))

    d = service.build_dossier("KAT", allow_dictionary=False, llm=True, model=model)
    assert len(prompts) == 2 and "torch" not in str(prompts[0])
    assert "torch" in str(prompts[1]) and prompts[1]["previous"][0]["meaning"] == "red fire"
    assert d["comparative_evidence"]["first_proposal"]["meaning"] == "red fire"
    assert d["proposed_definition"] == "torch" and d["definition_basis"] == "recorded source gloss"
    assert "before showing the whole-word gloss" in service.render_markdown(d)


def test_free_word_detects_controls_when_key_doubles_a_letter(monkeypatch):
    from translation import research

    service, _ = _free_word_service(monkeypatch, {
        "KATUEN": "river", "LATUEN": "wide river", "SIMEN": "earth",
    })
    index = research.corpus()
    index.locations["KATUUEN"] = index.locations.pop("KATUEN")
    d = service.build_dossier("KATU", allow_dictionary=False)
    assert d["proposed_definition"] == "river"
    assert d["compositional_hypotheses"][0]["nested"]["ATU"] == "river"


def test_free_dictionary_and_failed_review_keep_valid_composition():
    import json

    service = AgenticTranslationService(
        word_service=StubWordService(),
        raw_dictionary_entries=[dict(word=k, canon_word=True, definition=v)
                                for k, v in {"LU": "blue", "TOR": "bird"}.items()],
    )

    def model(prompt):
        request = json.loads(prompt)
        if request["previous"]:
            return "unusable review"
        return json.dumps(dict(theories=[dict(index=0, parts=["LU", "TOR"], meaning="blue bird",
            support=request["primary_support"], contributions=["blue", "bird"],
            reason="The first unit describes the second.")]))

    d = service.build_dossier("LUTOR", llm=True, model=model)
    assert d["usage"]["calls"] == 2
    assert d["proposed_definition"] == "blue bird" and d["definition_basis"] == "model proposal"
    assert d["coverage"]["grounded"] == 0


@pytest.mark.parametrize("draft", ["[XNON]", "[movement] followed by an explanation of the root"])
def test_word_summary_cannot_be_replaced_by_free_text(draft):
    import json

    def model(prompt):
        evidence = json.loads(prompt)["evidence"]
        ref = next(k for k, p in evidence.items() if p["label"] == "XNON")
        return json.dumps(dict(theories=[dict(index=0, meaning="movement", reason="context",
                                              support=[ref])], interpretation=draft))

    d = _service().build_dossier("XNON", llm=True, model=model, max_llm_calls=1)
    assert d["translation_summary"]["final_definition"] == "movement"
    assert d["readings"]["interpretive"] == "[movement]"


def test_free_word_compares_short_english_glosses_and_counts_one_spelling_once(monkeypatch):
    service, _ = _free_word_service(monkeypatch, {
        "LUVAX": "sky", "LUVAAX": "sky", "LUVEN": "sky",
    })
    d = service.build_dossier("LUV", allow_dictionary=False)
    assert d["proposed_definition"] == "sky"
    assert len(d["alignments"][0]["evidence"]) == 2
