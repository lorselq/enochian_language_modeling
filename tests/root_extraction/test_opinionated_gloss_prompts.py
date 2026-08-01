from __future__ import annotations

import pathlib
import sys
import types

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class _Task:
    """Provide the tiny Task surface needed to render engine prompts.

    Why: prompt regression tests should not depend on CrewAI being installed.
    How: the engines only read description and expected_output in this path.
    Responsibility: keep imports lightweight while exercising real prompt text.
    """

    def __init__(self, description: str = "", expected_output: str = ""):
        self.description = description
        self.expected_output = expected_output


class _CapturingQueryModelTool:
    """Capture rendered prompts while avoiding real LLM calls.

    Why: this suite validates prompt wording, not model behavior.
    How: engine calls are allowed to proceed until _run, where this fake stores
    the prompt and returns deterministic JSON.
    Responsibility: make solo prompt rendering testable without network access.
    """

    calls: list[dict[str, str]] = []

    def __init__(self, *args, **kwargs):
        self.system_prompt = str(kwargs.get("system_prompt", ""))

    def attach_logging(self, *_args, **_kwargs) -> None:
        """Ignore logging attachment in prompt-only tests.

        Why: production tools can attach SQLite logging, but these tests use no
        run database.
        How: accept the call and do nothing.
        Responsibility: preserve the engine call contract for lightweight tests.
        """

    def _run(self, prompt: str, **_kwargs) -> dict[str, str]:
        """Return deterministic JSON after recording the prompt.

        Why: solo engines expect a model-shaped response after prompt assembly.
        How: store the prompt and return a minimal accepted JSON payload.
        Responsibility: stop execution before any external model call.
        """

        self.calls.append({"system_prompt": self.system_prompt, "prompt": prompt})
        return {
            "response_text": '{"ROOT":"SA","EVALUATION":"accepted","DEFINITION":"to gather"}',
            "gloss_model": "test-model",
        }

def _install_lightweight_stubs() -> None:
    """Install import stubs for optional prompt-engine dependencies.

    Why: the prompt engines import CrewAI, embeddings, and model tooling at
    module import time.
    How: register minimal modules before importing the engine modules.
    Responsibility: isolate prompt tests from heavyweight runtime packages.
    """

    crewai_stub = types.ModuleType("crewai")
    crewai_stub.Task = _Task
    crewai_stub.Agent = type("_Agent", (), {"__init__": lambda self, *a, **k: None})
    crewai_stub.Crew = type("_Crew", (), {"__init__": lambda self, *a, **k: None})
    sys.modules["crewai"] = crewai_stub

    st_stub = types.ModuleType("sentence_transformers")
    st_stub.util = types.SimpleNamespace(cos_sim=lambda *_a, **_k: [[1.0]])
    sys.modules["sentence_transformers"] = st_stub

    tool_stub = types.ModuleType("enochian_lm.root_extraction.tools.query_model_tool")
    tool_stub.QueryModelTool = _CapturingQueryModelTool
    sys.modules["enochian_lm.root_extraction.tools.query_model_tool"] = tool_stub

    lex_stub = types.ModuleType("enochian_lm.root_extraction.utils.types_lexicon")
    lex_stub.AltRecord = dict
    lex_stub.EntryRecord = dict
    lex_stub.SenseRecord = dict
    sys.modules["enochian_lm.root_extraction.utils.types_lexicon"] = lex_stub

    embeddings_stub = types.ModuleType("enochian_lm.root_extraction.utils.embeddings")
    embeddings_stub.get_sentence_transformer = lambda *a, **k: object()
    embeddings_stub.select_definitions = lambda defs, max_words=300: defs
    embeddings_stub.stream_text = lambda *a, **k: None
    embeddings_stub.get_fasttext_model = lambda *a, **k: object()
    embeddings_stub.get_sentence_transformer_if_available = lambda *a, **k: object()
    embeddings_stub.cluster_definitions = lambda *a, **k: []
    embeddings_stub.cluster_definition_counts = lambda *a, **k: {}
    sys.modules["enochian_lm.root_extraction.utils.embeddings"] = embeddings_stub

    for name in (
        "enochian_lm.root_extraction.tools.solo_analysis_engine",
        "enochian_lm.root_extraction.tools.solo_semantic_subtraction_engine",
    ):
        sys.modules.pop(name, None)


_install_lightweight_stubs()

from enochian_lm.root_extraction.tools.solo_analysis_engine import (  # noqa: E402
    solo_agent_ngram_analysis,
)
from enochian_lm.root_extraction.tools.solo_semantic_subtraction_engine import (  # noqa: E402
    solo_semantic_subtraction,
)

TOOLS_ROOT = SRC_ROOT / "enochian_lm" / "root_extraction" / "tools"
PROMPT_FILES = [
    TOOLS_ROOT / "solo_analysis_engine.py",
    TOOLS_ROOT / "solo_semantic_subtraction_engine.py",
    TOOLS_ROOT / "debate_engine.py",
    TOOLS_ROOT / "debate_semantic_subtraction_engine.py",
]


def _neutral_candidate() -> dict[str, object]:
    """Return a neutral candidate that exposes prompt-supplied readings.

    Why: static gloss examples can bias analyses even when absent from INPUT.
    How: provide a candidate whose evidence contains none of the old precedent's
    terminology.
    Responsibility: distinguish evidence copied from INPUT from prompt leakage.
    """

    return {
        "word": "SAVA",
        "normalized": "sava",
        "definition": "to gather",
        "enhanced_definition": "to gather. usage: `gather the prepared things.`",
        "fasttext": 0.91,
        "semantic": 0.84,
        "tier": "Very strong connection",
    }


def _assert_evidence_bound_prompt(prompt: str) -> None:
    """Assert that rendered prompt text does not seed a candidate meaning.

    Why: the regression is a named precedent and its stock glosses appearing in
    unrelated analyses.
    How: check the new policy and exclude every distinctive old prompt phrase.
    Responsibility: make INPUT the sole source of semantic candidates.
    """

    assert "EVIDENCE-BOUND GLOSS STYLE" in prompt
    assert "Derive every semantic term from the supplied INPUT" in prompt
    assert "must not supply or privilege a possible reading" in prompt
    assert "Do not import a named precedent or stock gloss" in prompt
    assert "concrete effect of SA on SAVA" in prompt
    assert "INPUT-supported" in prompt
    assert "OHIO" not in prompt
    assert "woe-manifestation" not in prompt
    assert "manifested distress" not in prompt
    assert "vocalized judgment" not in prompt
    assert "suffered condition" not in prompt
    assert "MARINE" not in prompt
    assert "ABLOV" not in prompt
    assert "no negatives" not in prompt
    assert "non-negative definition" not in prompt


def test_solo_residual_prompt_uses_only_input_for_semantic_candidates() -> None:
    """Render the residual solo prompt and verify the evidence-bound policy.

    Why: residual analysis must not inherit a reading from a prior named case.
    How: run the real prompt assembly with fake model tooling and inspect the
    persisted Glossator_Prompt.
    Responsibility: ensure the prompt asks for concrete, evidence-led glosses.
    """

    _CapturingQueryModelTool.calls.clear()
    result = solo_semantic_subtraction(
        root="SA",
        candidates=[_neutral_candidate()],
        stats_summary="SAVA has strong morphological and semantic support.",
        use_remote=False,
    )

    _assert_evidence_bound_prompt(str(result["Glossator_Prompt"]))


def test_classic_solo_prompt_uses_only_input_for_semantic_candidates() -> None:
    """Render the classic solo prompt and verify matching gloss policy.

    Why: classic solo and residual solo should not diverge in definition style.
    How: run the real classic solo prompt assembly with fake model tooling.
    Responsibility: keep non-residual solo glosses concrete and evidence-bound.
    """

    _CapturingQueryModelTool.calls.clear()
    result = solo_agent_ngram_analysis(
        root="SA",
        candidates=[_neutral_candidate()],
        stats_summary="SAVA has strong morphological and semantic support.",
        use_remote=False,
    )

    _assert_evidence_bound_prompt(str(result["Glossator_Prompt"]))


def test_debate_prompt_files_include_evidence_bound_gloss_policy() -> None:
    """Verify active debate prompt files carry the same evidence-bound rule.

    Why: debate prompts are expensive to render fully, but the source strings are
    the prompt contract the engines pass to the model.
    How: read the two debate engine files and assert the direct policy appears.
    Responsibility: ensure solo and debate modes stay stylistically aligned.
    """

    for file_name in ("debate_engine.py", "debate_semantic_subtraction_engine.py"):
        source = (TOOLS_ROOT / file_name).read_text()
        assert "EVIDENCE-BOUND GLOSS STYLE" in source
        assert "must not supply or privilege a possible reading" in source
        assert "INPUT-supported" in source
        assert "value derived only from INPUT evidence" in source
        assert "OHIO =" not in source
        assert "OHIO-style" not in source
        assert "woe-manifestation" not in source
        assert '"ROOT": "MARINE"' not in source
        assert '"ROOT": "ABLOV"' not in source


def test_regular_debate_final_glossator_uses_streamed_model_call() -> None:
    source = (TOOLS_ROOT / "debate_engine.py").read_text()

    assert "gloss_dict = agent_tool._run(" in source
    assert "_run_structured(" not in source
    assert "RootGlossGeneration" not in source


def test_active_prompt_files_do_not_use_old_negative_suppression() -> None:
    """Guard active prompt files against the old negative-suppression wording.

    Why: phrases like "no negatives" caused evidence-backed hardship meanings to
    be softened away.
    How: scan only active prompt files, excluding archived scratch material.
    Responsibility: catch future regressions in prompt wording.
    """

    for prompt_file in PROMPT_FILES:
        source = prompt_file.read_text()
        assert "no negatives" not in source
        assert "non-negative definition" not in source
