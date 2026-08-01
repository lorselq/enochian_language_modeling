"""Regression coverage for QueryModelTool transport selection.

These tests protect the non-stream completion path used by short JSON-only
jobs. They intentionally load the real module under a private name so other
test files can keep their lightweight dependency stubs without hiding the
transport logic we want to exercise here.
"""

from __future__ import annotations

import importlib.util
import sqlite3
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest


def _load_query_model_tool_module():
    """Load the real query-model module with tiny import-time stubs.

    What: import the production module directly from disk.
    Why: other translation tests intentionally register lightweight shims in
    ``sys.modules`` and this regression needs the real transport code instead.
    Big picture: protects the phrase-render transport contract from being
    masked by collection-time test scaffolding elsewhere in the suite.
    """

    module_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "enochian_lm"
        / "root_extraction"
        / "tools"
        / "query_model_tool.py"
    )
    spec = importlib.util.spec_from_file_location(
        "query_model_tool_non_stream_actual",
        module_path,
    )
    assert spec is not None and spec.loader is not None

    openai_module = sys.modules.setdefault("openai", types.ModuleType("openai"))
    openai_module.OpenAI = getattr(openai_module, "OpenAI", object)  # type: ignore[attr-defined]

    crewai_module = sys.modules.setdefault("crewai", types.ModuleType("crewai"))
    crewai_tools_module = types.ModuleType("crewai.tools")

    class _BaseTool:
        """Provide the tiny BaseTool surface QueryModelTool needs in tests."""

        def __init__(self, *args, **kwargs) -> None:
            self.name = kwargs.get("name", "Query LLM")
            self.description = kwargs.get("description", "")

    crewai_tools_module.BaseTool = _BaseTool  # type: ignore[attr-defined]
    crewai_module.tools = crewai_tools_module  # type: ignore[attr-defined]
    sys.modules["crewai.tools"] = crewai_tools_module

    pydantic_module = sys.modules.setdefault("pydantic", types.ModuleType("pydantic"))
    pydantic_module.PrivateAttr = lambda default=None, **_kwargs: default  # type: ignore[attr-defined]

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_query_model_tool_uses_non_stream_completion_when_requested(
    monkeypatch,
) -> None:
    """Use a plain completion when local callers explicitly opt out of streaming.

    Phrase bundle rendering only needs the final JSON payload, not token-by-
    token output. This regression proves the tool sends ``stream=False``,
    returns the final content, and avoids the first-token wait states used by
    the streaming transport.
    """

    calls: list[dict[str, object]] = []
    events: list[dict[str, object]] = []

    class _FakeCompletions:
        def create(self, **kwargs):
            calls.append(dict(kwargs))
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content='{"answer":"ok"}')
                    )
                ]
            )

    class _FakeOpenAI:
        def __init__(self, *args, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    query_model_tool_module = _load_query_model_tool_module()
    monkeypatch.setattr(query_model_tool_module, "OpenAI", _FakeOpenAI)
    monkeypatch.setenv("LOCAL_OPENAI_API_BASE", "http://localhost:1234")
    monkeypatch.setenv("LOCAL_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("LOCAL_MODEL_NAME", "test-model")

    tool = query_model_tool_module.QueryModelTool(
        system_prompt="Return JSON only.",
        use_remote=False,
        progress_style="silent",
        stream_response=False,
    )

    response = tool._run(
        prompt="Say ok.",
        progress_callback=lambda event: events.append(dict(event)),
    )

    assert response["response_text"] == '{"answer":"ok"}'
    assert calls[0]["stream"] is False
    assert any(event.get("state") == "waiting for full response" for event in events)
    assert not any(event.get("state") == "waiting for first token" for event in events)


def test_query_model_tool_compact_stream_keeps_first_chunk(monkeypatch) -> None:
    """Do not discard one-chunk streamed responses in compact/silent mode."""

    calls: list[dict[str, object]] = []
    events: list[dict[str, object]] = []

    class _OneChunkStream:
        def __init__(self) -> None:
            self._chunks = iter(
                [
                    SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(content='{"answer":"ok"}'),
                                finish_reason="stop",
                            )
                        ]
                    )
                ]
            )

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._chunks)

    class _FakeCompletions:
        def create(self, **kwargs):
            calls.append(dict(kwargs))
            if kwargs.get("stream") is False:
                raise AssertionError("non-stream fallback should not be called")
            return _OneChunkStream()

    class _FakeOpenAI:
        def __init__(self, *args, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    query_model_tool_module = _load_query_model_tool_module()
    monkeypatch.setattr(query_model_tool_module, "OpenAI", _FakeOpenAI)
    monkeypatch.setenv("LOCAL_OPENAI_API_BASE", "http://localhost:1234")
    monkeypatch.setenv("LOCAL_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("LOCAL_MODEL_NAME", "test-model")

    tool = query_model_tool_module.QueryModelTool(
        system_prompt="Return JSON only.",
        use_remote=False,
        progress_style="silent",
        stream_response=True,
    )

    response = tool._run(
        prompt="Say ok.",
        progress_callback=lambda event: events.append(dict(event)),
    )

    assert response["response_text"] == '{"answer":"ok"}'
    assert len(calls) == 1
    assert calls[0]["stream"] is True
    assert any(
        event.get("state") == "streaming response" and event.get("char_count") == 15
        for event in events
    )


def test_query_model_tool_recovers_from_midstream_provider_error(monkeypatch) -> None:
    """Discard a partial stream and retry the prompt once without streaming."""

    calls: list[dict[str, object]] = []
    events: list[dict[str, object]] = []

    class _InterruptedStream:
        def __init__(self) -> None:
            self._step = 0

        def __iter__(self):
            return self

        def __next__(self):
            self._step += 1
            if self._step == 1:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content='{"answer":'),
                            finish_reason=None,
                        )
                    ]
                )
            raise RuntimeError(
                "The model produced output that does not match the expected "
                "Content-only format"
            )

    class _FakeCompletions:
        def create(self, **kwargs):
            calls.append(dict(kwargs))
            if kwargs.get("stream") is True:
                return _InterruptedStream()
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content='{"answer":"recovered"}')
                    )
                ]
            )

    class _FakeOpenAI:
        def __init__(self, *args, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    query_model_tool_module = _load_query_model_tool_module()
    monkeypatch.setattr(query_model_tool_module, "OpenAI", _FakeOpenAI)
    monkeypatch.setenv("LOCAL_OPENAI_API_BASE", "http://localhost:1234")
    monkeypatch.setenv("LOCAL_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("LOCAL_MODEL_NAME", "test-model")

    tool = query_model_tool_module.QueryModelTool(
        system_prompt="Return JSON only.",
        use_remote=False,
        progress_style="silent",
        stream_response=True,
    )

    response = tool._run(
        prompt="Say ok.",
        progress_callback=lambda event: events.append(dict(event)),
    )

    assert response["response_text"] == '{"answer":"recovered"}'
    assert [call["stream"] for call in calls] == [True, False]
    assert any(
        event.get("state") == "stream interrupted"
        and event.get("partial_char_count") == 10
        for event in events
    )
    assert any(
        event.get("state") == "recovered with non-stream response"
        and event.get("char_count") == 22
        for event in events
    )


def _install_fake_instructor(monkeypatch, create_with_completion):
    """Install the narrow Instructor surface used by structured-call tests."""

    class _ModeValue:
        def __init__(self, value: str) -> None:
            self.value = value

    class _Mode:
        JSON_SCHEMA = _ModeValue("json_schema")
        OPENROUTER_STRUCTURED_OUTPUTS = _ModeValue("openrouter_structured_outputs")

    class _InstructorRetryException(Exception):
        def __init__(self, *, last_completion=None, n_attempts=5) -> None:
            super().__init__("structured validation exhausted")
            self.last_completion = last_completion
            self.n_attempts = n_attempts

    class _InstructorValidationError(Exception):
        pass

    class _IncompleteOutputException(Exception):
        pass

    class _HookName:
        PARSE_ERROR = "parse_error"

    class _Hooks:
        def __init__(self) -> None:
            self.handlers = {}

        def on(self, name, handler) -> None:
            self.handlers[name] = handler

    instructor_module = types.ModuleType("instructor")
    instructor_module.Mode = _Mode
    instructor_module.from_openai = lambda _client, mode: SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create_with_completion=create_with_completion
            )
        )
    )
    core_module = types.ModuleType("instructor.core")
    exceptions_module = types.ModuleType("instructor.core.exceptions")
    exceptions_module.InstructorRetryException = _InstructorRetryException
    exceptions_module.ValidationError = _InstructorValidationError
    exceptions_module.IncompleteOutputException = _IncompleteOutputException
    hooks_module = types.ModuleType("instructor.core.hooks")
    hooks_module.HookName = _HookName
    hooks_module.Hooks = _Hooks

    monkeypatch.setitem(sys.modules, "instructor", instructor_module)
    monkeypatch.setitem(sys.modules, "instructor.core", core_module)
    monkeypatch.setitem(sys.modules, "instructor.core.exceptions", exceptions_module)
    monkeypatch.setitem(sys.modules, "instructor.core.hooks", hooks_module)
    return _InstructorRetryException


def test_structured_call_is_non_streaming_and_canonical(monkeypatch) -> None:
    calls: list[dict[str, object]] = []

    class _ResponseModel:
        @classmethod
        def model_json_schema(cls):
            return {"type": "object", "properties": {"ROOT": {"type": "string"}}}

    class _Parsed:
        def model_dump_json(self, *, by_alias: bool, indent: int) -> str:
            assert by_alias is True
            assert indent == 2
            return '{\n  "ROOT": "IO"\n}'

    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"ROOT":"IO"}'))]
    )

    def create_with_completion(**kwargs):
        calls.append(dict(kwargs))
        return _Parsed(), completion

    _install_fake_instructor(monkeypatch, create_with_completion)
    query_model_tool_module = _load_query_model_tool_module()

    class _FakeOpenAI:
        def __init__(self, *args, **kwargs) -> None:
            pass

    monkeypatch.setattr(query_model_tool_module, "OpenAI", _FakeOpenAI)
    monkeypatch.setenv("LOCAL_OPENAI_API_BASE", "http://localhost:1234")
    monkeypatch.setenv("LOCAL_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("LOCAL_MODEL_NAME", "test-model")

    tool = query_model_tool_module.QueryModelTool(
        system_prompt="Return a root gloss.",
        use_remote=False,
        progress_style="silent",
    )
    tool._db = None
    tool._run_id = None

    result = tool._run_structured(
        prompt="Analyze IO.",
        response_model=_ResponseModel,
        validation_context={"expected_root": "IO"},
    )

    assert result == {
        "response_text": '{\n  "ROOT": "IO"\n}',
        "gloss_model": "test-model",
    }
    assert calls[0]["stream"] is False
    assert calls[0]["strict"] is True
    assert calls[0]["max_tokens"] == 2048
    assert calls[0]["validation_context"] == {"expected_root": "IO"}
    assert calls[0]["max_retries"].stop.max_attempt_number == 5


def test_structured_validation_exhaustion_is_not_multiplied_by_transport_retries(
    monkeypatch,
) -> None:
    calls = 0
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="not json"))]
    )

    retry_exception_type = None

    def create_with_completion(**_kwargs):
        nonlocal calls
        calls += 1
        raise retry_exception_type(last_completion=completion, n_attempts=5)

    retry_exception_type = _install_fake_instructor(
        monkeypatch,
        create_with_completion,
    )
    query_model_tool_module = _load_query_model_tool_module()

    class _FakeOpenAI:
        def __init__(self, *args, **kwargs) -> None:
            pass

    class _ResponseModel:
        @classmethod
        def model_json_schema(cls):
            return {"type": "object"}

    monkeypatch.setattr(query_model_tool_module, "OpenAI", _FakeOpenAI)
    monkeypatch.setenv("LOCAL_OPENAI_API_BASE", "http://localhost:1234")
    monkeypatch.setenv("LOCAL_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("LOCAL_MODEL_NAME", "test-model")

    tool = query_model_tool_module.QueryModelTool(
        system_prompt="Return a root gloss.",
        use_remote=False,
        progress_style="silent",
        remote_attempts=5,
    )
    audit_db = sqlite3.connect(":memory:")
    audit_db.execute(
        """
        CREATE TABLE llm_job (
            job_id INTEGER PRIMARY KEY,
            run_id TEXT,
            prompt_hash TEXT UNIQUE,
            role TEXT,
            model TEXT,
            base_url TEXT,
            temperature REAL,
            system_prompt TEXT,
            user_prompt TEXT,
            request_json TEXT,
            response_text TEXT,
            tokens_in INTEGER,
            tokens_out INTEGER,
            cost_usd REAL,
            status TEXT,
            error TEXT,
            finished_at TEXT
        )
        """
    )
    tool._db = audit_db
    tool._run_id = "structured-test-run"

    with pytest.raises(query_model_tool_module.StructuredOutputExhausted) as raised:
        tool._run_structured(
            prompt="Analyze IO.",
            response_model=_ResponseModel,
        )

    assert calls == 1
    assert raised.value.attempts == 5
    assert raised.value.last_response == "not json"
    status, raw_response, error = audit_db.execute(
        "SELECT status, response_text, error FROM llm_job"
    ).fetchone()
    assert status == "failed"
    assert raw_response == "not json"
    assert "structured validation exhausted" in error


def test_query_model_tool_reraises_stream_error_when_recovery_fails(
    monkeypatch,
) -> None:
    """Do not return or persist a truncated response after failed recovery."""

    calls: list[dict[str, object]] = []

    class _InterruptedStream:
        def __init__(self) -> None:
            self._step = 0

        def __iter__(self):
            return self

        def __next__(self):
            self._step += 1
            if self._step == 1:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content='{"truncated":'),
                            finish_reason=None,
                        )
                    ]
                )
            raise RuntimeError("stream parser rejected model output")

    class _FakeCompletions:
        def create(self, **kwargs):
            calls.append(dict(kwargs))
            if kwargs.get("stream") is True:
                return _InterruptedStream()
            raise RuntimeError("non-stream recovery also failed")

    class _FakeOpenAI:
        def __init__(self, *args, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    query_model_tool_module = _load_query_model_tool_module()
    monkeypatch.setattr(query_model_tool_module, "OpenAI", _FakeOpenAI)
    monkeypatch.setenv("LOCAL_OPENAI_API_BASE", "http://localhost:1234")
    monkeypatch.setenv("LOCAL_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("LOCAL_MODEL_NAME", "test-model")
    monkeypatch.setenv("ROOT_LLM_STREAM_RECOVERY_ATTEMPTS", "3")

    tool = query_model_tool_module.QueryModelTool(
        system_prompt="Return JSON only.",
        use_remote=False,
        progress_style="silent",
        stream_response=True,
    )

    with pytest.raises(RuntimeError, match="stream parser rejected model output"):
        tool._run(prompt="Say ok.")

    assert [call["stream"] for call in calls] == [True, False, False, False]


def test_query_model_tool_local_recovery_can_succeed_on_third_attempt(
    monkeypatch,
) -> None:
    """Keep a long local extraction alive across repeated LM Studio failures."""

    calls: list[dict[str, object]] = []
    non_stream_attempts = 0

    class _InterruptedStream:
        def __iter__(self):
            return self

        def __next__(self):
            raise RuntimeError("Content-only format")

    class _FakeCompletions:
        def create(self, **kwargs):
            nonlocal non_stream_attempts
            calls.append(dict(kwargs))
            if kwargs.get("stream") is True:
                return _InterruptedStream()
            non_stream_attempts += 1
            if non_stream_attempts < 3:
                raise RuntimeError("LM Studio parser rejected retry")
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content='{"answer":"third try"}')
                    )
                ]
            )

    class _FakeOpenAI:
        def __init__(self, *args, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    query_model_tool_module = _load_query_model_tool_module()
    monkeypatch.setattr(query_model_tool_module, "OpenAI", _FakeOpenAI)
    monkeypatch.setenv("LOCAL_OPENAI_API_BASE", "http://localhost:1234")
    monkeypatch.setenv("LOCAL_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("LOCAL_MODEL_NAME", "test-model")
    monkeypatch.setenv("ROOT_LLM_STREAM_RECOVERY_ATTEMPTS", "3")

    tool = query_model_tool_module.QueryModelTool(
        system_prompt="Return JSON only.",
        use_remote=False,
        progress_style="silent",
        stream_response=True,
    )

    response = tool._run(prompt="Say ok.")

    assert response["response_text"] == '{"answer":"third try"}'
    assert [call["stream"] for call in calls] == [True, False, False, False]


def test_query_model_tool_non_stream_returns_full_response(monkeypatch) -> None:
    """Allow remote phrase rendering to skip first-token waits with one call.

    Phrase bundle rendering uses ``stream_response=False`` so short JSON
    payloads do not sit around waiting for the first streamed content delta.
    This regression proves the transport sends ``stream=False`` and returns the
    full message body without trying to iterate a streaming object.
    """

    client_inits: list[dict[str, object]] = []
    request_calls: list[dict[str, object]] = []
    progress_events: list[dict[str, object]] = []

    class _FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            client_inits.append(dict(kwargs))

            def _create(**request_kwargs):
                request_calls.append(dict(request_kwargs))
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content='{"lay_translation":"plain english"}'
                            )
                        )
                    ]
                )

            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=_create)
            )

    query_model_tool_module = _load_query_model_tool_module()
    monkeypatch.setattr(query_model_tool_module, "OpenAI", _FakeOpenAI)
    monkeypatch.setenv("REMOTE_OPENAI_API_BASE", "https://example.test")
    monkeypatch.setenv("REMOTE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("REMOTE_MODEL_NAME", "test-model")

    tool = query_model_tool_module.QueryModelTool(
        system_prompt="You are terse.",
        use_remote=True,
        progress_style="silent",
        local_fallback_enabled=False,
        stream_response=False,
    )
    tool._db = None
    tool._run_id = None
    tool._progress_callback = None
    tool._current_attempt = 0
    tool._current_source = "remote"
    tool._heartbeat_stop = None
    tool._heartbeat_thread = None

    result = tool._run(
        prompt="translate this",
        progress_callback=lambda event: progress_events.append(dict(event)),
    )

    assert result["response_text"] == '{"lay_translation":"plain english"}'
    assert client_inits
    assert request_calls[0]["stream"] is False
    assert request_calls[0]["model"] == "test-model"
    assert [event["state"] for event in progress_events] == [
        "queued remote request",
        "connecting",
        "queued request with provider",
        "waiting for full response",
        "received full response",
        "response complete",
    ]


def test_query_model_tool_non_retryable_remote_error_fails_fast(monkeypatch) -> None:
    """Skip retry sleeps for deterministic remote failures like HTTP 404."""

    query_model_tool_module = _load_query_model_tool_module()
    monkeypatch.setenv("REMOTE_OPENAI_API_BASE", "https://example.test")
    monkeypatch.setenv("REMOTE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("REMOTE_MODEL_NAME", "retired-model")

    class _ModelNotFoundError(RuntimeError):
        status_code = 404

    attempts = {"count": 0}
    sleep_calls: list[float] = []

    tool = query_model_tool_module.QueryModelTool(
        system_prompt="Return JSON only.",
        use_remote=True,
        progress_style="silent",
        remote_attempts=2,
        local_fallback_enabled=False,
        stream_response=False,
    )

    def _raise_not_found(*_args, **_kwargs):
        attempts["count"] += 1
        raise _ModelNotFoundError("404 model not found")

    monkeypatch.setattr(tool, "_try_remote_once", _raise_not_found)
    monkeypatch.setattr(query_model_tool_module.time, "sleep", lambda seconds: sleep_calls.append(float(seconds)))

    with pytest.raises(_ModelNotFoundError):
        tool._run_remote_with_policy("translate this")

    assert attempts["count"] == 1
    assert sleep_calls == []
