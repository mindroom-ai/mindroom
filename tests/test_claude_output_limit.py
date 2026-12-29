"""A Claude response cut off at its output limit never ends a run silently or runs a partial tool call."""

from __future__ import annotations

import json
from dataclasses import replace
from itertools import chain, repeat
from typing import TYPE_CHECKING, Any

import httpx
import httpx2
import pytest
from structlog.testing import capture_logs

from mindroom.agent_loop.output_limit import _CUT_OFF_TOOL_CALL_RESULT, OutputLimitPolicy
from mindroom.ai import ai_response
from mindroom.ai_runtime import queued_message_signal_context, queued_notice_after_tool_batch
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import CompactionConfig, DefaultsConfig, ModelConfig, RouterConfig
from mindroom.llm.errors import ModelOutputLimitError
from mindroom.llm.messages import Message
from mindroom.loop_hooks import _answer_tool_calls
from mindroom.providers.model_http_client import MODEL_HTTP_CLIENT
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.fakes.summary_model import formatted_summary
from tests.providers.golden_support import httpx2_transport
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for, test_runtime_paths
from tests.support.turn_mocks import make_turn_context
from tests.tool_job_helpers import NewerMessageWaits

if TYPE_CHECKING:
    from pathlib import Path

_OUTPUT_LIMIT = 32768
# A script whose stored call input alone outgrows the compacting agent's replay window, about 7,500 tokens.
_LARGE_SCRIPT = "".join(f"print({number})\n" for number in range(700))


def _message(content: list[dict[str, Any]], *, stop_reason: str, output_tokens: int = 10) -> dict[str, Any]:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-6",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": output_tokens},
    }


def _cut_off_write(contents: str = "print(1)\n") -> dict[str, Any]:
    """The model spent its whole output budget inside one large file write of ``contents``."""
    return _message(
        [
            {"type": "text", "text": "Writing the script now."},
            {
                "type": "tool_use",
                "id": "toolu_cut",
                "name": "write_file",
                "input": {"path": "big.py", "content": contents},
            },
        ],
        stop_reason="max_tokens",
        output_tokens=_OUTPUT_LIMIT,
    )


def _small_write() -> dict[str, Any]:
    """The model splits the work and writes the first part in a call of normal size."""
    return _message(
        [
            {
                "type": "tool_use",
                "id": "toolu_part",
                "name": "write_file",
                "input": {"path": "part1.py", "content": "print(1)\n"},
            },
        ],
        stop_reason="tool_use",
    )


def _answer(text: str) -> dict[str, Any]:
    return _message([{"type": "text", "text": text}], stop_reason="end_turn")


def _event(kind: str, **fields: object) -> str:
    return f"event: {kind}\ndata: {json.dumps({'type': kind, **fields})}\n\n"


def _stream(message: dict[str, Any]) -> str:
    """Render a Messages API response as the SSE events Anthropic streams for it."""
    events = _event(
        "message_start",
        message={**message, "content": [], "stop_reason": None, "usage": {**message["usage"], "output_tokens": 1}},
    )
    for index, block in enumerate(message["content"]):
        if block["type"] == "text":
            events += _event("content_block_start", index=index, content_block={"type": "text", "text": ""})
            delta = {"type": "text_delta", "text": block["text"]}
        else:
            events += _event("content_block_start", index=index, content_block={**block, "input": {}})
            cut_off = message["stop_reason"] == "max_tokens" and index == len(message["content"]) - 1
            input_json = json.dumps(block["input"])
            # Anthropic streams tool input one complete key and value at a time, so a call cut off before its last
            # argument ends with the arguments finished before the cut, which parse into a runnable call.
            delta = {"type": "input_json_delta", "partial_json": input_json[:-1] if cut_off else input_json}
        events += _event("content_block_delta", index=index, delta=delta)
        events += _event("content_block_stop", index=index)
    events += _event(
        "message_delta",
        delta={"stop_reason": message["stop_reason"], "stop_sequence": None},
        usage={"output_tokens": message["usage"]["output_tokens"]},
    )
    return events + _event("message_stop")


def _coder_config(
    tmp_path: Path,
    *,
    context_window: int | None = None,
    compaction: CompactionConfig | None = None,
) -> Config:
    """A Claude coding agent whose file tool writes into its workspace below the test directory."""
    return bind_runtime_paths(
        Config(
            agents={
                "coder": AgentConfig(display_name="Coder", model="claude", tools=["file"], memory_backend="file"),
            },
            models={
                "claude": ModelConfig(
                    provider="anthropic",
                    id="claude-sonnet-5-6",
                    context_window=context_window,
                    extra_kwargs={"api_key": "dummy", "max_tokens": _OUTPUT_LIMIT},
                ),
            },
            defaults=DefaultsConfig(compaction=compaction),
            memory="none",
            router=RouterConfig(model="claude"),
        ),
        test_runtime_paths(tmp_path),
    )


@pytest.fixture
def config(tmp_path: Path) -> Config:
    """A Claude coding agent whose file tool writes into its workspace below the test directory."""
    return _coder_config(tmp_path)


@pytest.fixture
def compacting_config(tmp_path: Path) -> Config:
    """The same agent with a replay window that one large cut-off call overfills, so the retry that resends it is compacted.

    The replay window caps the request at 10,000 - 4,096 tokens, while the summary input uses the model's whole
    window, so one summary covers the call. Naming the summary model keeps compaction in MindRoom instead of
    Claude's native compaction.
    """
    return _coder_config(
        tmp_path,
        context_window=30_000,
        compaction=CompactionConfig(model="claude", reserve_tokens=4096, replay_window_tokens=10_000),
    )


def _http_response(body: dict[str, Any], message: dict[str, Any]) -> httpx.Response:
    """Answer a Messages API request with ``message``, streamed when the request asked for a stream."""
    if body.get("stream"):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=_stream(message))
    return httpx.Response(200, json=message)


def _is_compaction_request(body: dict[str, Any]) -> bool:
    """Return whether ``body`` is a compaction summary request (tool-less XML or cache-warm fork)."""
    if "tools" not in body:
        return True
    return "SYSTEM DIRECTIVE — CONTEXT COMPACTION" in json.dumps(body["messages"][-1]["content"], ensure_ascii=False)


def _fake_claude(monkeypatch: pytest.MonkeyPatch, responses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Serve scripted Messages API responses to every Claude model MindRoom builds; return the request bodies.

    The last response repeats for every further request, as a model that keeps doing the same thing would.
    Compaction requests (either tool-less XML or cache-warm forks) get a summary instead.
    """
    bodies: list[dict[str, Any]] = []
    pending = chain(responses, repeat(responses[-1]))

    def handle(request: httpx2.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        message = (
            _answer(formatted_summary("The agent started writing big.py in one call."))
            if _is_compaction_request(body)
            else next(pending)
        )
        return _http_response(body, message)

    monkeypatch.setattr(MODEL_HTTP_CLIENT, "send", httpx2.AsyncClient(transport=httpx2_transport(handle)).send)
    return bodies


def _tool_results(body: dict[str, Any]) -> list[dict[str, Any]]:
    return [block for block in body["messages"][-1]["content"] if block["type"] == "tool_result"]


async def _reply(config: Config, prompt: str) -> str:
    """Answer one prompt the way the OpenAI-compatible endpoint does."""
    identity = ToolExecutionIdentity(
        channel="openai_compat",
        agent_name="coder",
        requester_id=None,
        room_id=None,
        thread_id=None,
        resolved_thread_id=None,
        session_id="session-1",
    )
    turn = replace(
        make_turn_context("coder", session_id="session-1"),
        prompt=prompt,
        show_tool_calls=False,
        execution_identity=identity,
        include_interactive_questions=False,
    )
    return (await ai_response(turn, runtime_paths_for(config), config)).text


@pytest.mark.asyncio
async def test_cut_off_tool_call_is_answered_instead_of_run(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cut-off call never runs; the model is told why and gets another request instead of the run ending."""
    bodies = _fake_claude(monkeypatch, [_cut_off_write(), _answer("Wrote big.py in two parts.")])

    response = await _reply(config, "Write the full simulation script to big.py.")

    assert not list(tmp_path.rglob("big.py"))
    assert "Wrote big.py in two parts." in response
    assert len(bodies) == 2
    [result] = _tool_results(bodies[1])
    assert result["tool_use_id"] == "toolu_cut"
    assert "hit the output limit" in json.dumps(result["content"])


@pytest.mark.asyncio
async def test_run_that_keeps_cutting_off_its_tool_calls_fails_visibly(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two corrective retries per run, then a clear error instead of a silent or endless run."""
    bodies = _fake_claude(monkeypatch, [_cut_off_write()])

    response = await _reply(config, "Write the full simulation script to big.py.")

    assert not list(tmp_path.rglob("big.py"))
    assert len(bodies) == 3
    assert "⚠️" in response
    assert "output limit" in response
    assert "smaller steps" in response


@pytest.mark.asyncio
async def test_complete_responses_between_cut_offs_do_not_renew_the_retries(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model that keeps returning to its oversized call between small ones still ends at its third cut-off."""
    bodies = _fake_claude(
        monkeypatch,
        [_cut_off_write(), _small_write(), _cut_off_write(), _small_write(), _cut_off_write(), _answer("Wrote it.")],
    )

    response = await _reply(config, "Write the full simulation script to big.py.")

    assert len(bodies) == 5
    assert "Wrote it." not in response
    assert "output limit" in response
    assert [path.name for path in tmp_path.rglob("*.py")] == ["part1.py"]


@pytest.mark.asyncio
async def test_compaction_between_cut_offs_does_not_renew_the_retries(
    compacting_config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compaction folds the earlier cut-off responses into its summary, and the third one still ends the run."""
    bodies = _fake_claude(
        monkeypatch,
        [*repeat(_cut_off_write(_LARGE_SCRIPT), 3), _answer("Wrote big.py in two parts.")],
    )

    response = await _reply(compacting_config, "Write the full simulation script to big.py.")

    requests = [body for body in bodies if not _is_compaction_request(body)]
    assert len(requests) == 3
    # Both retries were compacted first, so neither carried an earlier cut-off response.
    assert len(bodies) - len(requests) == 2
    assert not [
        block
        for body in requests[1:]
        for message in body["messages"]
        for block in message["content"]
        if block["type"] == "tool_use"
    ]
    assert not list(tmp_path.rglob("big.py"))
    assert "Wrote big.py in two parts." not in response
    assert "output limit" in response
    assert "smaller steps" in response


def _cut_off_call() -> Message:
    call = {"id": "toolu_cut", "type": "function", "function": {"name": "save_file", "arguments": "{}"}}
    return Message(role="assistant", tool_calls=[call])


def test_each_run_gets_its_own_cut_off_retries() -> None:
    """A loop that continues a finished loop's messages, as the skill review's fork does, has two retries of its own.

    Two runs that share one model count their cut-offs apart, so neither spends the other's retries.
    """
    first, second = OutputLimitPolicy().answer_tool_calls, OutputLimitPolicy().answer_tool_calls
    for _ in range(2):
        [result] = first([_cut_off_call()], "output_limit") or []
        assert (result.role, result.tool_call_id, result.tool_name, result.content, result.tool_call_error) == (
            "tool",
            "toolu_cut",
            "save_file",
            _CUT_OFF_TOOL_CALL_RESULT,
            True,
        )
        assert second([_cut_off_call()], "output_limit")
    assert first([_cut_off_call()], "tool_use") is None
    with pytest.raises(ModelOutputLimitError, match="smaller steps"):
        first([_cut_off_call()], "output_limit")


@pytest.mark.asyncio
async def test_a_cut_off_response_after_the_pause_notice_ends_the_run() -> None:
    """A response the output limit cut off after the model read the pause notice ends the run, as any calls would.

    Cut-off answers would send the model another request, though the notice asked it to end its turn.
    """
    messages = [Message(role="user", content="Save the file.")]
    with queued_message_signal_context(NewerMessageWaits()):
        await queued_notice_after_tool_batch("Pause and answer the newer message.")(messages, ())
        [result] = (
            _answer_tool_calls(OutputLimitPolicy().answer_tool_calls)([*messages, _cut_off_call()], "output_limit")
            or []
        )
    assert "newer message" in str(result.content)
    assert result.stop_after_tool_call


@pytest.mark.asyncio
async def test_cut_off_text_is_delivered_as_is_and_logged(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text cut off at the output limit is already visible, so it is kept without another request."""
    cut_off_text = _message(
        [{"type": "text", "text": "Chapter one of the report, which goes on and"}],
        stop_reason="max_tokens",
        output_tokens=_OUTPUT_LIMIT,
    )
    bodies = _fake_claude(monkeypatch, [cut_off_text])

    with capture_logs() as logs:
        response = await _reply(config, "Write the whole report inline.")

    assert response == "Chapter one of the report, which goes on and"
    assert len(bodies) == 1
    assert [log for log in logs if log["event"] == "claude_output_limit_reached"] == [
        {
            "event": "claude_output_limit_reached",
            "log_level": "warning",
            "model_id": "claude-sonnet-5-6",
            "stop_reason": "max_tokens",
            "tool_calls": 0,
        },
    ]
