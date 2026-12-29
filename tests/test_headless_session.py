"""Headless turn budgets and session controls at the model and tool boundaries."""

from __future__ import annotations

import asyncio
import json
import re
import threading
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest

from mindroom import ai, headless, logging_config
from mindroom.agent_cli.lifetime import CliTurnLifetime
from mindroom.constants import AGENT_STATE_MIGRATION_RECEIPT
from mindroom.delegation.steering import MAX_PENDING_STEERS, MAX_STEERING_CHARS
from mindroom.file_locks import file_lock_is_held, release_file_lock, try_exclusive_file_lock
from mindroom.headless import HeadlessConfigError, run_turn
from mindroom.llm.errors import ProviderUnavailable
from mindroom.llm.messages import Message
from mindroom.llm.provider import TurnCompleted, UsageReported
from mindroom.providers.anthropic.wire import format_claude_messages
from mindroom.response_turn import PausedAttempt, ResponsePausedForApproval
from mindroom.runtime_env_policy import SESSION_STORAGE_PATH_ENV
from mindroom.shell.supervisor import background_script_supervision_supported
from mindroom.storage_format import StorageFormatError
from mindroom.timing import timing_scope
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.tool_function import ToolOutcome
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.fakes.summary_model import formatted_summary
from tests.support.turn_mocks import install_model_providers
from tests.test_headless import _config, _last_tool_result, _sent
from tests.test_headless_workflow import _inline_write

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.llm.provider import ModelRequest


@pytest.fixture(autouse=True)
def _restore_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(logging_config, "_library_logging", False)


@pytest.mark.asyncio
@pytest.mark.parametrize(("entry", "limit"), [("configured", 1), ("run_turn", 2), ("session", 2), ("send", 3)])
async def test_headless_budget_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
    limit: int,
) -> None:
    """An explicit send limit wins over the session limit, which wins over config."""
    config = _config(max_model_calls_per_turn=1)
    model = ScriptedModel(
        [calls(tool_call("write_file", str(i), path="note.txt", content=str(i))) for i in range(limit)],
    )
    install_model_providers(monkeypatch, {"default": model})
    if entry in {"configured", "run_turn"}:
        result = await run_turn(
            config,
            agent="coder",
            prompt="Write the note",
            storage=tmp_path,
            workdir=tmp_path,
            max_model_calls=2 if entry == "run_turn" else None,
        )
    else:
        async with headless.HeadlessSession(
            config,
            agent="coder",
            storage=tmp_path,
            workdir=tmp_path,
            max_model_calls=2,
        ) as session:
            result = await session.send("Write the note", max_model_calls=3 if entry == "send" else None)
    assert (result.stop_reason, result.model_calls, result.tool_calls) == ("max_model_calls", limit, limit)


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", [False, True])
async def test_headless_session_reopens_the_stopped_conversation_from_disk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interrupt: bool,
) -> None:
    """A new session can reopen a settled conversation with the same ID and storage."""
    started = asyncio.Event()

    async def wait_for_interrupt() -> None:
        started.set()
        await asyncio.Future()

    first = (
        [Await(wait_for_interrupt)]
        if interrupt
        else calls(tool_call("write_file", "save", path="note.txt", content="hi"))
    )
    model = ScriptedModel([first, answer("Continued")])
    install_model_providers(monkeypatch, {"default": model})
    config = _config(max_model_calls_per_turn=1)
    async with headless.HeadlessSession(config, agent="coder", storage=tmp_path, workdir=tmp_path) as original:
        session_id = original.session_id
        send = asyncio.create_task(original.send("Remember this request"))
        if interrupt:
            await asyncio.wait_for(started.wait(), timeout=5)
            assert original.interrupt()
        result = await send
        assert result.stop_reason == ("interrupted" if interrupt else "max_model_calls")

    async with headless.HeadlessSession(config, agent="coder", storage=tmp_path, session_id=session_id) as reopened:
        assert reopened.session_id == session_id
        assert (await reopened.send("Continue")).text == "Continued"
    assert "Remember this request" in _sent(model.requests[-1], "user")
    if not interrupt:
        assert "note.txt" in _sent(model.requests[-1], "tool")


@pytest.mark.asyncio
async def test_headless_session_relocates_v1_history_under_runtime_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reopen a real SQLite conversation from its v1 location without holding the runtime lock for the session."""
    model = ScriptedModel([answer("Persisted answer"), answer("Continued")])
    install_model_providers(monkeypatch, {"default": model})
    config = _config(tools=[])
    session_id = f"headless:{uuid4().hex}"
    seed = tmp_path / "seed"
    async with headless.HeadlessSession(config, agent="coder", storage=seed, session_id=session_id) as original:
        assert (await original.send("Remember this v1 request")).text == "Persisted answer"

    storage = tmp_path / "storage"
    v2 = storage / "agent_state/agents/coder/sessions"
    v1 = storage / "agents/coder/sessions"
    v1.parent.mkdir(parents=True)
    (seed / "agent_state/agents/coder/sessions").rename(v1)
    assert (v1 / "coder.db").is_file()
    lock_path = storage / "tracking/runtime.lock"
    lock = try_exclusive_file_lock(lock_path)
    assert lock is not None
    (lock_path.parent / "storage_format.json").write_text('{"format_version": 1}', encoding="utf-8")
    try:
        with pytest.raises(StorageFormatError, match="another MindRoom process holds"):
            async with headless.HeadlessSession(config, agent="coder", storage=storage, session_id=session_id):
                pytest.fail("opened the conversation while the runtime lock was held")
        assert (v1 / "coder.db").exists()
        assert not v2.exists()
    finally:
        release_file_lock(lock)

    async with headless.HeadlessSession(config, agent="coder", storage=storage, session_id=session_id) as reopened:
        assert not v1.exists()
        assert (v2 / "coder.db").is_file()
        assert not file_lock_is_held(lock_path)
        assert (await reopened.send("Continue")).text == "Continued"
    assert "Remember this v1 request" in _sent(model.requests[-1], "user")
    assert "Persisted answer" in _sent(model.requests[-1], "assistant")


@pytest.mark.asyncio
async def test_headless_rejects_a_dangling_storage_symlink(tmp_path: Path) -> None:
    """The format gate sees the dangling link, not a supposedly fresh target."""
    storage = tmp_path / "storage"
    target = tmp_path / "missing"
    storage.symlink_to(target, target_is_directory=True)
    with pytest.raises(StorageFormatError, match="failed storage format validation"):
        async with headless.HeadlessSession(_config(tools=[]), agent="coder", storage=storage):
            pytest.fail("opened a session on a dangling storage link")
    assert not target.exists()


@pytest.mark.asyncio
async def test_fresh_persistent_headless_session_seals_before_first_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second session must never import state planted after the first one starts writing."""
    install_model_providers(monkeypatch, {"default": ScriptedModel([answer("First"), answer("Second")])})
    config = _config(tools=[])
    storage = tmp_path / "storage"
    async with headless.HeadlessSession(config, agent="coder", storage=storage) as session:
        assert (storage / AGENT_STATE_MIGRATION_RECEIPT).is_file()
        assert (await session.send("Start")).text == "First"

    planted = storage / "agents/coder/sessions/planted.db"
    planted.parent.mkdir(parents=True)
    planted.write_bytes(b"untrusted state from a legacy workspace mount")
    async with headless.HeadlessSession(config, agent="coder", storage=storage) as session:
        assert (await session.send("Start another")).text == "Second"
    assert planted.is_file()
    assert not (storage / "agent_state" / planted.relative_to(storage)).exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("shared_database", [False, True], ids=["symlink", "storage-override"])
async def test_only_one_headless_session_can_open_the_same_resolved_conversation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shared_database: bool,
) -> None:
    """Only one writer may open the same session database at a time, however it resolves there."""
    storage = tmp_path / "storage"
    storage.mkdir()
    other_storage = tmp_path / "other-storage"
    if shared_database:
        other_storage.mkdir()
        monkeypatch.setenv(SESSION_STORAGE_PATH_ENV, str(tmp_path / "shared-db-root"))
    else:
        other_storage.symlink_to(storage, target_is_directory=True)
    config = _config(tools=[])
    model = ScriptedModel([answer("First answer"), answer("Continued")])
    install_model_providers(monkeypatch, {"default": model})
    async with headless.HeadlessSession(config, agent="coder", storage=storage) as original:
        session_id = original.session_id
        assert (await original.send("Remember this prompt")).text == "First answer"
        with pytest.raises(RuntimeError, match="HeadlessSession is already open"):
            async with headless.HeadlessSession(config, agent="coder", storage=other_storage, session_id=session_id):
                pytest.fail("opened another writer for the same conversation")

    async with headless.HeadlessSession(
        config,
        agent="coder",
        storage=other_storage,
        session_id=session_id,
    ) as reopened:
        assert (await reopened.send("Continue")).text == "Continued"
    assert "Remember this prompt" in _sent(model.requests[-1], "user")
    assert "First answer" in _sent(model.requests[-1], "assistant")


@pytest.mark.parametrize("session_id", ["", "ordinary-session", "headless:" + "a" * 31, "headless:" + "A" * 32])
def test_headless_session_rejects_non_durable_ids(tmp_path: Path, session_id: str) -> None:
    """Resuming only accepts the same durable session IDs as headless execution."""
    with pytest.raises(ValueError, match=r"session_id.*lowercase hexadecimal"):
        headless.HeadlessSession(_config(), agent="coder", storage=tmp_path, session_id=session_id)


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
async def test_empty_reply_retry_keeps_steering_from_its_discarded_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty attempt does not discard steering that its request already read."""
    preparing, proceed = asyncio.Event(), asyncio.Event()

    async def turn_start_context() -> tuple[Message, ...]:
        preparing.set()
        await proceed.wait()
        return ()

    monkeypatch.setattr(ai, "turn_start_job_context_messages", turn_start_context)
    model = ScriptedModel([answer(""), answer("Recovered")])
    install_model_providers(monkeypatch, {"default": model})
    note = "Keep it short."
    async with headless.HeadlessSession(_config(tools=[]), agent="coder", storage=tmp_path) as session:
        send = asyncio.create_task(session.send("Hello", max_model_calls=2))
        await asyncio.wait_for(preparing.wait(), timeout=5)
        session.steer(note)
        proceed.set()
        result = await send

    assert (result.text, result.stop_reason, result.model_calls) == ("Recovered", "completed", 2)
    first, retry = model.requests
    assert _sent(first, "user").count(note) == 1
    assert _sent(retry, "user").count(note) == 1
    assert result.undelivered_steers == ()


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


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1, 2])
async def test_empty_reply_budget_does_not_hide_retry_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    limit: int,
) -> None:
    """Only a budget that actually refused an eligible retry produces a clean stop."""
    model = ScriptedModel([*(answer("") for _ in range(limit)), answer("Continued")])
    install_model_providers(monkeypatch, {"default": model})
    async with headless.HeadlessSession(_config(tools=[]), agent="coder", storage=tmp_path) as session:
        result = await session.send("Keep this prompt", max_model_calls=limit)
        assert result.model_calls == limit
        if limit == 2:
            assert result.stop_reason == "error"
            assert (result.completed, result.failed) == (False, True)
            assert result.error is not None
            assert result.error.type == "provider_unavailable"
            assert result.text
        else:
            assert (result.stop_reason, result.text, result.error) == ("max_model_calls", "", None)
            assert (result.completed, result.failed) == (True, False)
            assert (await session.send("Continue")).text == "Continued"
            replay = model.requests[-1]
            assert "Keep this prompt" in _sent(replay, "user")
            assert not any(message.role == "assistant" for message in replay.messages)


@pytest.mark.asyncio
async def test_pre_output_interrupt_replays_the_prompt_without_an_empty_assistant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request stopped before output still belongs to the conversation."""
    started = asyncio.Event()

    async def hold() -> None:
        started.set()
        await asyncio.Future()

    model = ScriptedModel([[Await(hold)], answer("Continued")])
    install_model_providers(monkeypatch, {"default": model})
    async with headless.HeadlessSession(_config(tools=[]), agent="coder", storage=tmp_path) as session:
        send = asyncio.create_task(session.send("Remember the first question"))
        await started.wait()
        assert session.interrupt()
        assert (await send).stop_reason == "interrupted"
        assert (await session.send("Continue")).text == "Continued"
    replay = model.requests[-1]
    assert "Remember the first question" in _sent(replay, "user")
    assert not any(message.role == "assistant" for message in replay.messages)


@pytest.mark.asyncio
async def test_interrupt_after_prose_does_not_admit_the_next_tool_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep committed prose, but don't run or replay unstarted tool calls."""
    committed, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        committed.set()
        await release.wait()

    prose = "I can write that note."
    first = calls(tool_call("write_file", "unstarted", path="note.txt", content="saved"), content=prose)
    terminal = first[-1]
    assert isinstance(terminal, TurnCompleted)
    terminal.message.provider_data = {
        "claude_blocks": [
            {"type": "text", "text": prose},
            {
                "type": "tool_use",
                "id": "unstarted",
                "name": "write_file",
                "input": {"path": "note.txt", "content": "saved"},
            },
        ],
    }
    model = ScriptedModel([[first[0], Await(hold), *first[1:]], answer("Continued")])
    install_model_providers(monkeypatch, {"default": model})
    async with headless.HeadlessSession(_config(), agent="coder", storage=tmp_path, workdir=tmp_path) as session:
        send = asyncio.create_task(session.send("Write it"))
        await committed.wait()
        assert session.interrupt()
        release.set()
        result = await send
        assert (result.stop_reason, result.text, result.tool_calls) == ("interrupted", prose, 0)
        assert not (tmp_path / "note.txt").exists()
        assert (await session.send("Continue")).text == "Continued"
    replay = model.requests[-1]
    assert prose in _sent(replay, "assistant")
    assert not any(message.tool_calls or message.role == "tool" for message in replay.messages)
    native = format_claude_messages(
        replay.messages,
        append_trailing_user_message=False,
        earlier_thinking=True,
        provider="Anthropic",
    )
    assert {"role": "assistant", "content": [{"type": "text", "text": prose}]} in native.messages
    assert not {"tool_use", "tool_result"}.intersection(
        block["type"] for message in native.messages for block in message["content"]
    )


@pytest.mark.asyncio
async def test_settled_turn_does_not_accept_interrupts_or_steering_during_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Settlement closes the control window before awaitable retirement of the attempt."""
    retiring, finish = asyncio.Event(), asyncio.Event()
    original = CliTurnLifetime.retire_attempt

    async def retire(lifetime: CliTurnLifetime) -> None:
        retiring.set()
        await finish.wait()
        await original(lifetime)

    monkeypatch.setattr(CliTurnLifetime, "retire_attempt", retire)
    install_model_providers(monkeypatch, {"default": ScriptedModel([answer("Done")])})
    async with headless.HeadlessSession(_config(tools=[]), agent="coder", storage=tmp_path) as session:
        send = asyncio.create_task(session.send("Hello"))
        await retiring.wait()
        try:
            assert not session.interrupt()
            with pytest.raises(RuntimeError, match="no longer accepts steering"):
                session.steer("Too late")
        finally:
            finish.set()
            result = await send
        assert (result.stop_reason, result.undelivered_steers) == ("completed", ())


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt_before_request", [False, True])
async def test_steering_is_sized_with_the_next_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interrupt_before_request: bool,
) -> None:
    """Steering received during a tool batch is kept verbatim by the next request's sizing pass."""
    started, finish, sizing = asyncio.Event(), asyncio.Event(), asyncio.Event()
    release_sizer = threading.Event()
    loop = asyncio.get_running_loop()

    async def draw() -> str:
        started.set()
        await finish.wait()
        return "picture"

    toolkit = Toolkit(name="drawing", tools=[draw])
    draw_turn = calls(tool_call("draw", "drawing"))
    turns = (
        [draw_turn, answer("Done")]
        if interrupt_before_request
        else [draw_turn, answer(formatted_summary("The drawing was produced.")), answer("Done")]
    )
    model = ScriptedModel(turns)
    size = model.request_tokens
    note = "Keep the caption brief."

    def record_size(request: ModelRequest, *, start: int = 0) -> int:
        if note in _sent(request) and any(message.role == "tool" for message in request.messages):
            assert any(
                message.meta.parent_steering and note in message.get_content_string() for message in request.messages
            )
            if not interrupt_before_request:
                return 32_000
            loop.call_soon_threadsafe(sizing.set)
            assert release_sizer.wait(timeout=10)
        return size(request, start=start)

    monkeypatch.setattr(model, "request_tokens", record_size)
    summary = ScriptedModel([answer(formatted_summary("The drawing was produced."))])
    install_model_providers(monkeypatch, {"default": model, "summary": summary})
    config = _config(tools=[toolkit.name])
    config["models"]["default"]["context_window"] = 32_000
    config["models"]["summary"] = {"provider": "openai", "id": "summary", "context_window": 100_000}
    config["defaults"]["compaction"] = {"enabled": True, "model": "summary", "reserve_tokens": 500}
    async with headless.HeadlessSession(config, agent="coder", storage=tmp_path, toolkits=[toolkit]) as session:
        send = asyncio.create_task(session.send("Draw a picture", max_model_calls=2))
        await started.wait()
        with pytest.raises(ValueError, match="characters"):
            session.steer("x" * (MAX_STEERING_CHARS + 1))
        session.steer(note)
        finish.set()
        if interrupt_before_request:
            await sizing.wait()
            try:
                assert session.interrupt()
            finally:
                release_sizer.set()
            result = await send
            assert (result.stop_reason, result.model_calls, result.undelivered_steers) == ("interrupted", 1, (note,))
            assert (await session.send("Continue")).text == "Done"
            assert note not in _sent(model.requests[-1])
        else:
            result = await send
            assert (result.stop_reason, result.text, result.model_calls) == ("completed", "Done", 2)
            # The warm fork summarized one tool exchange without spending a lead request.
            assert len(model.requests) == 3
            assert note in _sent(model.requests[-1], "user")
            assert all(message.role != "tool" for message in model.requests[-1].messages)


@pytest.mark.asyncio
async def test_session_exit_before_enter_reports_that_the_session_was_not_entered(tmp_path: Path) -> None:
    """An unentered session has no owning event loop to compare against."""
    session = headless.HeadlessSession(_config(tools=[]), agent="coder", storage=tmp_path)
    with pytest.raises(RuntimeError, match="HeadlessSession was not entered"):
        await session.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_session_exit_does_not_wait_for_the_send_callers_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The send's caller may depend on the session closing after its send was cancelled."""
    started, model_closed, session_closed = (asyncio.Event() for _ in range(3))

    async def hold() -> None:
        started.set()
        try:
            await asyncio.Future()
        finally:
            model_closed.set()

    install_model_providers(monkeypatch, {"default": ScriptedModel([[Await(hold)]])})
    session = headless.HeadlessSession(_config(tools=[]), agent="coder", storage=tmp_path)

    async def worker() -> None:
        try:
            await session.send("Wait")
        finally:
            # Bound the wait so a regression surfaces as a failed assertion rather than hanging pytest.
            async with asyncio.timeout(5):
                await session_closed.wait()

    task: asyncio.Task[None] | None = None
    try:
        async with session:
            task = asyncio.create_task(worker())
            await started.wait()
        assert model_closed.is_set()
        assert not task.done()
    finally:
        session_closed.set()
        if task is not None:
            [outcome] = await asyncio.gather(task, return_exceptions=True)
    assert isinstance(outcome, asyncio.CancelledError)


@pytest.mark.asyncio
async def test_interrupt_during_warm_compaction_does_not_commit_unsent_steering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A warm fork summarizes the tool exchange without seeing the steer staged for the next lead request."""
    drawing, finish_drawing, forking, finish_fork = (asyncio.Event() for _ in range(4))
    note = "Make the caption rhyme."
    summary = Message(role="assistant", content=formatted_summary("The requested drawing was produced."))

    async def draw() -> str:
        drawing.set()
        await finish_drawing.wait()
        return "picture"

    async def summarize() -> None:
        # The summary echoes the note if the fork has read it, exposing a durable leak on replay.
        if note in _sent(model.requests[-1]):
            summary.content = f"{summary.content} {note}"
        forking.set()
        await finish_fork.wait()

    toolkit = Toolkit(name="drawing", tools=[draw])
    model = ScriptedModel(
        [
            calls(tool_call("draw", "drawing")),
            [Await(summarize), TurnCompleted(message=summary, stop_reason="end")],
            answer("Continued"),
        ],
    )
    size = model.request_tokens

    def size_for_fold(request: ModelRequest, *, start: int = 0) -> int:
        if note in _sent(request) and any(message.role == "tool" for message in request.messages):
            return 32_000
        return size(request, start=start)

    monkeypatch.setattr(model, "request_tokens", size_for_fold)
    install_model_providers(monkeypatch, {"default": model, "summary": ScriptedModel([])})
    config = _config(tools=[toolkit.name])
    config["models"]["default"]["context_window"] = 32_000
    config["models"]["summary"] = {"provider": "openai", "id": "summary", "context_window": 100_000}
    config["defaults"]["compaction"] = {"enabled": True, "model": "summary", "reserve_tokens": 500}
    async with headless.HeadlessSession(config, agent="coder", storage=tmp_path, toolkits=[toolkit]) as session:
        send = asyncio.create_task(session.send("Draw a picture"))
        await drawing.wait()
        session.steer(note)
        finish_drawing.set()
        await asyncio.wait_for(forking.wait(), timeout=10)
        assert session.interrupt()
        finish_fork.set()
        stopped = await send
        assert (stopped.stop_reason, stopped.model_calls, stopped.undelivered_steers) == ("interrupted", 1, (note,))
        assert (await session.send("Continue")).text == "Continued"

    _, fork, replay = model.requests
    [compacted] = [message for message in replay.messages if message.meta.compaction_summary == "scope"]
    assert "The requested drawing was produced." in compacted.get_content_string()
    assert note not in compacted.get_content_string()
    assert note not in _sent(fork)
    assert note not in _sent(replay)


@pytest.mark.asyncio
async def test_send_and_run_turn_restore_the_callers_timing_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model sees the turn's scope while the calling task keeps its own scope."""
    seen: list[str | None] = []

    async def observe() -> None:
        seen.append(timing_scope.get())

    turn = [Await(observe), *answer("Done")]
    install_model_providers(monkeypatch, {"default": ScriptedModel([turn, turn])})
    config = _config(tools=[])
    token = timing_scope.set("caller")
    try:
        async with headless.HeadlessSession(config, agent="coder", storage=tmp_path / "session") as session:
            assert (await session.send("Hello")).text == "Done"
            assert timing_scope.get() == "caller"
            assert seen == [session.session_id[:20]]
        assert (await run_turn(config, agent="coder", prompt="Hi", storage=tmp_path / "single")).text == "Done"
        assert timing_scope.get() == "caller"
        assert seen[1] is not None
        assert seen[1].startswith("headless:")
    finally:
        timing_scope.reset(token)


@pytest.mark.asyncio
@pytest.mark.skipif(not background_script_supervision_supported(), reason="Requires process supervision.")
async def test_session_owns_model_started_workflows_across_sends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expose the toolkit to the model but not Monty, and scope its operations to the exact owner."""
    source = 'from mindroom.workflow import agent\ndef main(args): return agent("Answer", name="review")'
    config = _config(tools=["workflow", "code_mode"])
    config["agents"]["other"] = {"display_name": "Other", "tools": ["workflow"]}
    config["background_tool_jobs"] = {"enabled": True}
    model = ScriptedModel(
        [
            calls(_inline_write("start", "start", source=source)),
            answer("node report"),
            answer("Started"),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})

    async def ask(session: headless.HeadlessSession, *tool_calls: dict[str, object]) -> list[str]:
        model.turns.extend([calls(*tool_calls), answer("Done")])
        assert (await session.send("Inspect workflows")).text == "Done"
        return [
            str(message.content)
            for message in model.requests[-1].messages[-len(tool_calls) :]
            if message.role == "tool"
        ]

    async with headless.HeadlessSession(config, agent="coder", storage=tmp_path) as session:
        assert (await session.send("Start a workflow")).text == "Started"
        start = json.loads(_last_tool_result(model.requests[-1]))
        run_id = start["run_id"]
        assert (start["status"], start["report"], start["node_count"]) == ("completed", "node report", 1)
        assert "error" not in start
        assert "background_after" in next(
            spec.parameters["properties"] for spec in model.requests[0].tools if spec.name == "workflow_write"
        )
        get, listed, node = map(
            json.loads,
            await ask(
                session,
                tool_call("workflow_read", "get", action="get", run_id=run_id, nodes="all"),
                tool_call("workflow_read", "list", action="list"),
                tool_call("workflow_read", "node", action="node", run_id=run_id, node_id="n1"),
            ),
        )
        assert get["result"] == node["result"] == "node report"
        assert [run["run_id"] for run in listed["runs"]] == [run_id]
        saved, cancelled = map(
            json.loads,
            await ask(
                session,
                tool_call("workflow_write", "save", action="save", run_id=run_id, name="review"),
                tool_call("workflow_write", "cancel", action="cancel", run_id=run_id),
            ),
        )
        assert saved["path"] == "workflows/review.py"
        assert cancelled["status"] == "completed"
        [resumed] = await ask(
            session,
            _inline_write(
                "resume",
                "resume",
                run_id=run_id,
                source="def main(args): return 42",
            ),
        )
        resumed = json.loads(resumed)
        assert (resumed["run_id"], resumed["status"], resumed["report"]) == (run_id, "completed", 42)
        assert "error" not in resumed
        [blocked] = await ask(
            session,
            tool_call("code_mode", "monty", code="print(tool('workflow.workflow_read', action='help'))"),
        )
        assert "This tool is not available to Code Mode" in blocked
        assert "workflow.workflow_read" in blocked
        previous_session_id = session.session_id

    for agent, session_id in [("coder", None), ("other", previous_session_id)]:
        async with headless.HeadlessSession(config, agent=agent, storage=tmp_path, session_id=session_id) as foreign:
            listed, *refused = await ask(
                foreign,
                tool_call("workflow_read", "list-foreign", action="list"),
                tool_call("workflow_read", "get-foreign", action="get", run_id=run_id),
                tool_call("workflow_write", "resume-foreign", action="resume", run_id=run_id),
                tool_call("workflow_write", "cancel-foreign", action="cancel", run_id=run_id),
                tool_call("workflow_write", "save-foreign", action="save", run_id=run_id, name="foreign"),
            )
        assert json.loads(listed)["runs"] == []
        assert all(f"No workflow run {run_id} in your runs." in response for response in refused)
