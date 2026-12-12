"""Regression coverage for QueryModelTool transport selection.

These tests protect the non-stream completion path used by short JSON-only
jobs. They intentionally load the real module under a private name so other
test files can keep their lightweight dependency stubs without hiding the
transport logic we want to exercise here.
"""

from __future__ import annotations

import importlib.util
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


def test_query_model_tool_recovers_from_midstream_provider_error(monkeypatch, caplog) -> None:
    """Discard a partial stream and retry the prompt with another stream."""

    calls: list[dict[str, object]] = []
    events: list[dict[str, object]] = []
    streamed_output: list[str] = []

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
            if len(calls) == 1:
                return _InterruptedStream()
            return iter(
                [
                    SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(
                                    content='{"answer":"recovered"}'
                                ),
                                finish_reason="stop",
                            )
                        ]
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
        stream_callback=lambda _role, content: streamed_output.append(content),
        progress_callback=lambda event: events.append(dict(event)),
    )

    assert response["response_text"] == '{"answer":"recovered"}'
    assert [call["stream"] for call in calls] == [True, True]
    assert any(
        event.get("state") == "stream interrupted"
        and event.get("partial_char_count") == 10
        for event in events
    )
    assert "Streaming response failed after" not in caplog.text
    assert any(
        event.get("state") == "recovered with streamed response"
        and event.get("char_count") == 22
        for event in events
    )
    visible_output = "".join(streamed_output)
    assert '{"answer":' in visible_output
    assert "Content-only format" in visible_output
    assert "starting streamed recovery 1/5" in visible_output
    assert '{"answer":"recovered"}' in visible_output


def test_query_model_tool_retries_non_text_stream_content(monkeypatch) -> None:
    """Discard a stream containing a non-text content value and retry it."""

    calls: list[dict[str, object]] = []
    events: list[dict[str, object]] = []

    class _MalformedStream:
        def __init__(self) -> None:
            self._step = 0

        def __iter__(self):
            return self

        def __next__(self):
            self._step += 1
            if self._step == 1:
                content: object = '{"partial":'
            elif self._step == 2:
                content = {"unexpected": "non-text content"}
            else:
                raise StopIteration
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content=content),
                        finish_reason=None,
                    )
                ]
            )

    class _FakeCompletions:
        def create(self, **kwargs):
            calls.append(dict(kwargs))
            if len(calls) == 1:
                return _MalformedStream()
            return iter(
                [
                    SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(
                                    content='{"answer":"retried"}'
                                ),
                                finish_reason="stop",
                            )
                        ]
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

    assert response["response_text"] == '{"answer":"retried"}'
    assert [call["stream"] for call in calls] == [True, True]
    assert any(
        event.get("state") == "stream interrupted"
        and "NonTextStreamContentError" in str(event.get("warning"))
        and event.get("partial_char_count") == 11
        for event in events
    )


def test_query_model_tool_reraises_stream_error_when_recovery_fails(
    monkeypatch,
) -> None:
    """Cap streamed recovery at five attempts and reject partial output."""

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
            return _InterruptedStream()

    class _FakeOpenAI:
        def __init__(self, *args, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    query_model_tool_module = _load_query_model_tool_module()
    monkeypatch.setattr(query_model_tool_module, "OpenAI", _FakeOpenAI)
    monkeypatch.setenv("LOCAL_OPENAI_API_BASE", "http://localhost:1234")
    monkeypatch.setenv("LOCAL_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("LOCAL_MODEL_NAME", "test-model")
    monkeypatch.setenv("ROOT_LLM_STREAM_RECOVERY_ATTEMPTS", "99")

    tool = query_model_tool_module.QueryModelTool(
        system_prompt="Return JSON only.",
        use_remote=False,
        progress_style="silent",
        stream_response=True,
    )

    with pytest.raises(RuntimeError, match="stream parser rejected model output"):
        tool._run(prompt="Say ok.")

    assert [call["stream"] for call in calls] == [True] * 6


def test_query_model_tool_local_recovery_can_succeed_on_third_attempt(
    monkeypatch,
) -> None:
    """Keep a long local extraction alive across repeated LM Studio failures."""

    calls: list[dict[str, object]] = []
    stream_attempts = 0

    class _InterruptedStream:
        def __iter__(self):
            return self

        def __next__(self):
            raise RuntimeError("Content-only format")

    class _FakeCompletions:
        def create(self, **kwargs):
            nonlocal stream_attempts
            calls.append(dict(kwargs))
            stream_attempts += 1
            if stream_attempts < 4:
                return _InterruptedStream()
            return iter(
                [
                    SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(
                                    content='{"answer":"third try"}'
                                ),
                                finish_reason="stop",
                            )
                        ]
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
    assert [call["stream"] for call in calls] == [True, True, True, True]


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
