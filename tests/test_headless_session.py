"""Headless turn budgets and session controls at the model and tool boundaries."""

from __future__ import annotations

import asyncio
import json
import re
from typing import TYPE_CHECKING

import pytest

from mindroom import headless, logging_config
from mindroom.delegation.steering import MAX_PENDING_STEERS
from mindroom.headless import HeadlessConfigError, run_turn
from mindroom.llm.errors import ProviderUnavailable
from mindroom.llm.provider import UsageReported
from mindroom.response_turn import PausedAttempt, ResponsePausedForApproval
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.tool_function import ToolOutcome
from tests.conftest import install_model_providers
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.test_headless import _config, _last_tool_result, _sent

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _restore_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(logging_config, "_library_logging", False)


@pytest.mark.asyncio
@pytest.mark.parametrize("prose", [None, "Writing the file."])
async def test_budget_keeps_settled_tool_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prose: str | None,
) -> None:
    """A model budget stop must preserve even a tool-only reply."""
    model = ScriptedModel([calls(tool_call("write_file", "write", path="note.txt", content="saved"), content=prose)])
    install_model_providers(monkeypatch, {"default": model})
    result = await run_turn(
        _config(),
        agent="coder",
        prompt="Save a note",
        storage=tmp_path,
        workdir=tmp_path,
        max_model_calls=1,
    )

    assert (result.stop_reason, result.model_calls, result.tool_calls) == ("max_model_calls", 1, 1)
    assert result.completed
    assert not result.failed
    assert result.error is None
    assert result.text == (prose or "")
    assert (tmp_path / "note.txt").read_text() == "saved"
    assert len(model.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1, 2])
async def test_empty_reply_retry_spends_the_same_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    limit: int,
) -> None:
    """An empty attempt spends its started request even when the response driver discards its reply."""
    model = ScriptedModel([answer(""), answer("Recovered")])
    install_model_providers(monkeypatch, {"default": model})
    result = await run_turn(_config(tools=[]), agent="coder", prompt="Hello", storage=tmp_path, max_model_calls=limit)

    assert result.completed
    assert not result.failed
    assert result.error is None
    assert (result.stop_reason, result.text) == (("max_model_calls", "") if limit == 1 else ("completed", "Recovered"))
    assert result.model_calls == len(model.requests) == limit


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1, 2])
async def test_model_switch_continuation_keeps_the_turn_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    limit: int,
) -> None:
    """A tool that starts another attempt neither resets the budget nor disappears at the limit."""

    def thread_model() -> ToolOutcome:
        return ToolOutcome(
            content=json.dumps(
                {
                    "tool": "thread_model",
                    "action": "switch",
                    "status": "ok",
                    "when": "after-toolcall",
                    "model": "large",
                },
            ),
            stop_after_call=True,
        )

    toolkit = Toolkit(name="model_switch", tools=[thread_model])
    first = ScriptedModel([calls(tool_call("thread_model", "switch"))])
    second = ScriptedModel([answer("Continued")])
    install_model_providers(monkeypatch, {"default": first, "large": second})
    config = _config(tools=[toolkit.name])
    config["models"]["large"] = {"provider": "openai", "id": "large"}
    result = await run_turn(
        config,
        agent="coder",
        prompt="Switch models",
        storage=tmp_path,
        toolkits=[toolkit],
        max_model_calls=limit,
    )

    assert result.completed
    assert result.error is None
    assert result.model_calls == len(first.requests) + len(second.requests) == limit
    if limit == 1:
        assert (result.stop_reason, result.text, result.tool_calls) == ("max_model_calls", "", 1)
    else:
        assert (result.stop_reason, result.text) == ("completed", "Continued")


@pytest.mark.asyncio
async def test_tool_budget_reports_why_the_loop_stopped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The existing tool-call guard still ends looping requests without over-executing tools."""
    model = ScriptedModel([calls(tool_call("write_file", str(i), path="note.txt", content=str(i))) for i in range(3)])
    install_model_providers(monkeypatch, {"default": model})
    result = await run_turn(
        _config(max_tool_calls_per_turn=1),
        agent="coder",
        prompt="Save it",
        storage=tmp_path,
        workdir=tmp_path,
    )

    assert (result.stop_reason, result.model_calls, result.tool_calls) == ("max_tool_calls", 3, 3)
    assert (tmp_path / "note.txt").read_text() == "0"


@pytest.mark.asyncio
@pytest.mark.parametrize(("boundary", "limit"), [("tool", 2), ("text", 2), ("text", 1)])
async def test_pending_steering_uses_the_next_request_when_budget_allows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
    limit: int,
) -> None:
    """Steering joins the next request after a tool batch or a text answer; the budget wins otherwise."""
    started, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        started.set()
        await release.wait()

    async def render() -> str:
        await hold()
        return "rendered"

    toolkit = Toolkit(name="drawing", tools=[render])
    first = calls(tool_call("render", "render")) if boundary == "tool" else [Await(hold), *answer("First answer")]
    turns = [first, answer("Second answer")] if limit == 2 else [first]
    model = ScriptedModel([*turns, answer("Later answer")])
    install_model_providers(monkeypatch, {"default": model})
    note = "Use the shorter version"

    async with headless.HeadlessSession(
        _config(tools=["drawing"]),
        agent="coder",
        storage=str(tmp_path),
        toolkits=[toolkit],
        max_model_calls=1,
    ) as session:
        send = asyncio.create_task(session.send("Draw it", max_model_calls=limit))
        await started.wait()
        session.steer(note)
        release.set()
        result = await send
        assert result.completed
        assert not result.failed
        assert result.error is None
        assert result.model_calls == limit
        if limit == 1:
            assert result.stop_reason == "max_model_calls"
            assert result.text == "First answer"
            assert result.undelivered_steers == (note,)
        else:
            assert result.stop_reason == "completed"
            assert result.undelivered_steers == ()
            assert note in _sent(model.requests[-1], "user")
            if boundary == "tool":
                assert "rendered" in _last_tool_result(model.requests[-1])
            else:
                assert "First answer" in result.text
            assert "Second answer" in result.text
        assert (await session.send("New question")).text == "Later answer"
        if limit == 1:
            assert note not in _sent(model.requests[-1])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("boundary", "reason"),
    [("tool", "interrupted"), ("stream", "interrupted"), ("stream", "error")],
)
async def test_interruption_and_failure_leave_the_session_ready_for_another_send(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
    reason: str,
) -> None:
    """A tool settles before interrupt; a pre-output stream closes promptly and keeps usage but not assistant text."""
    started, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        started.set()
        await release.wait()
        if reason == "error":
            msg = "Test provider unavailable"
            raise ProviderUnavailable(msg, provider="scripted", status_code=503)

    async def render() -> str:
        await hold()
        return "rendered"

    toolkit = Toolkit(name="drawing", tools=[render])
    first = (
        calls(tool_call("render", "render"))
        if boundary == "tool"
        else [UsageReported(usage(12, 0)), Await(hold), *answer("Uncommitted answer")]
    )
    model = ScriptedModel([answer("Earlier answer"), first, answer("Later answer")])
    install_model_providers(monkeypatch, {"default": model})
    note = "Use the shorter version"

    async with headless.HeadlessSession(
        _config(tools=["drawing"]),
        agent="coder",
        storage=tmp_path,
        toolkits=[toolkit],
    ) as session:
        assert re.fullmatch(r"headless:[0-9a-f]{32}", session.session_id)
        assert (await session.send("First question")).text == "Earlier answer"
        send = asyncio.create_task(session.send("Second question"))
        await started.wait()
        session.steer(note)
        if reason == "interrupted":
            assert session.interrupt()
        if (boundary, reason) != ("stream", "interrupted"):
            release.set()
        result = await send
        assert not session.interrupt()
        assert (result.stop_reason, result.model_calls, result.undelivered_steers) == (reason, 1, (note,))
        assert (result.completed, result.failed) == (reason != "error", reason == "error")
        if reason == "error":
            assert isinstance(result.error, headless.HeadlessError)
            assert result.error.type == "provider_unavailable"
            assert result.error.message == result.run_metadata["io.mindroom.ai_run"]["error"]["summary"]
        else:
            assert result.error is None
            assert result.text == ""
            assert result.tool_calls == (1 if boundary == "tool" else 0)
        if boundary == "stream":
            assert result.run_metadata["io.mindroom.ai_run"]["usage"]["input_tokens"] == 12

        assert (await session.send("Third question")).text == "Later answer"
        request = model.requests[-1]
        assert "Earlier answer" in _sent(request, "assistant")
        assert "Uncommitted answer" not in _sent(request, "assistant")
        assert note not in _sent(request)
        if boundary == "tool":
            assert "rendered" in _last_tool_result(request)


@pytest.mark.asyncio
async def test_session_guards_and_external_cancellation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only one send may run on the owning loop; cancelling it does not close the session."""
    started = asyncio.Event()

    async def hold() -> None:
        started.set()
        await asyncio.Future()

    model = ScriptedModel([[Await(hold)], answer("Still open")])
    install_model_providers(monkeypatch, {"default": model})
    session = headless.HeadlessSession(_config(tools=[]), agent="coder", storage=tmp_path)
    with pytest.raises(RuntimeError, match="open"):
        await session.send("Too soon")
    async with session:
        with pytest.raises(RuntimeError, match="active"):
            session.steer("Idle")
        for wrong_loop_call in (session.send("Wrong loop"), session.__aexit__(None, None, None)):
            with pytest.raises(RuntimeError, match="event loop"):
                await asyncio.to_thread(asyncio.run, wrong_loop_call)
        send = asyncio.create_task(session.send("Wait"))
        await started.wait()
        with pytest.raises(RuntimeError, match="active"):
            await session.send("Overlap")

        async def steer_on_another_loop() -> None:
            session.steer("Wrong loop")

        with pytest.raises(RuntimeError, match="event loop"):
            await asyncio.to_thread(asyncio.run, steer_on_another_loop())
        with pytest.raises(ValueError, match="blank"):
            session.steer("   ")
        for i in range(MAX_PENDING_STEERS):
            session.steer(f"Note {i}")
        with pytest.raises(ValueError, match="steering limit"):
            session.steer("One too many")
        send.cancel()
        with pytest.raises(asyncio.CancelledError):
            await send
        assert (await session.send("After cancellation")).text == "Still open"
    with pytest.raises(RuntimeError, match="open"):
        await session.send("Too late")
    assert not session.interrupt()


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [False, True, 0, -1, 1.5, "2"])
async def test_invalid_model_budgets_are_preflight_errors(tmp_path: Path, invalid: int) -> None:
    """All budget entry points reject non-positive or non-integer limits, including bools."""
    arguments = {"agent": "coder", "storage": tmp_path}
    with pytest.raises(HeadlessConfigError, match="max_model_calls"):
        await run_turn(_config(), **arguments, prompt="Hello", max_model_calls=invalid)
    with pytest.raises(HeadlessConfigError, match="max_model_calls"):
        async with headless.HeadlessSession(_config(), **arguments, max_model_calls=invalid):
            pytest.fail("opened a session with an invalid budget")
    async with headless.HeadlessSession(_config(), **arguments) as session:
        with pytest.raises(HeadlessConfigError, match="max_model_calls"):
            await session.send("Hello", max_model_calls=invalid)


@pytest.mark.asyncio
async def test_approval_pause_propagates_through_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pause is not a terminal result, even when the paused stream used the last model request."""
    async with headless.HeadlessSession(_config(tools=[]), agent="coder", storage=tmp_path) as session:
        pause = ResponsePausedForApproval(PausedAttempt(session.session_id, "pending-run", (), {}))

        async def suspend() -> None:
            raise pause

        model = ScriptedModel([[Await(suspend)]])
        install_model_providers(monkeypatch, {"default": model})
        with pytest.raises(ResponsePausedForApproval) as raised:
            await session.send("Waiting for approval", max_model_calls=1)
        assert raised.value is pause
        assert not session.interrupt()
