"""Kill the detached-run owner at durable boundaries and recover in a fresh process."""

from __future__ import annotations

import asyncio
import signal
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import pytest

from mindroom import run_storage
from mindroom.api import run_approvals
from mindroom.api.openai_compat import api_execution_identity
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig
from mindroom.constants import resolve_runtime_paths, subagent_sessions_dir
from mindroom.event_journal.api_runs import ApiRunStore
from mindroom.event_journal.store import EventJournalStore
from mindroom.history import run_checkpoint
from mindroom.llm.messages import Message
from mindroom.llm.provider import TurnCompleted
from mindroom.llm.runs import RunStatus, joined_texts
from mindroom.llm.usage import Decoded
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.store import ConversationStore
from mindroom.session_storage.store import persist_to as store_persist_to
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.usage.stats import collect_admin_usage
from mindroom.usage.turn import predecessor_run_ids
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.providers.golden_support import pipeline_provider
from tests.scripted_agent_helpers import registered_toolkit
from tests.support.crash_process import finish_script, launch_script, stop_at_barrier
from tests.support.crash_process import hold_for_kill as _hold
from tests.support.turn_mocks import install_model_providers
from tests.test_api_run_service import (
    IDENTITY,
    PERSON,
    api_run_runtime,
    gated_run_config,
    run_config,
    wait_approvals,
    wait_ended,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.event_journal.api_runs import ApiRun
    from mindroom.llm.runs import AnyRunRecord


_IN_FLIGHT_APPROVALS = {"approval_running", "approval_failed_checkpoint"}
_CHILD_MODES = {"child", "child_term", "child_cancel"}


class _AppendTool(Toolkit):
    """A real tool whose effects are visible outside the killed process."""

    name = "run_probe"
    path: ClassVar[Path]
    hold_second: ClassVar[bool] = False
    inside_second: ClassVar[asyncio.Event]
    mode: ClassVar[str]

    @tool
    async def append_line(self, text: str) -> str:
        """Append one line, then optionally wait while the call is still in flight."""
        with self.path.open("a") as stream:
            stream.write(text + "\n")
        if text == "second" and self.hold_second:
            self.inside_second.set()
            if self.mode in _IN_FLIGHT_APPROVALS | {"during"} or self.mode in _CHILD_MODES - {"child_cancel"}:
                await _hold()
            else:
                await asyncio.Event().wait()
        return f"Wrote {text}"


def _model(mode: str, restart: bool) -> ScriptedModel:
    prose = "I will append two lines." if mode == "answer" else None
    first = calls(tool_call("append_line", "one", text="first"), content=prose, metrics=usage(100, 20))
    second = calls(tool_call("append_line", "two", text="second"), metrics=usage(200, 30))
    final = answer("Both lines written.", usage(300, 40))
    if mode in _CHILD_MODES | {"cost"}:
        delegate = calls(
            tool_call("run_subagent", "child", agent_name="child", task="Append a line"),
            metrics=usage(100, 20),
        )
        if restart:
            return ScriptedModel([final], identity=IDENTITY)
        child = [second] if mode in _CHILD_MODES else [answer("Child completed.", usage(200, 30)), [Await(_hold)]]
        return ScriptedModel([delegate, *child], identity=IDENTITY)
    if restart:
        scripts = {
            "before": [first, second, final],
            "between": [second, final],
            "during": [final],
            "answer": [],
            "cancel": [],
        }
        return ScriptedModel(scripts[mode], identity=IDENTITY)
    if mode == "before":
        return ScriptedModel([[Await(_hold)]], identity=IDENTITY)
    return ScriptedModel([first, [Await(_hold)] if mode == "between" else second, final], identity=IDENTITY)


def _pause_after_session_answer(patch: pytest.MonkeyPatch) -> None:
    def persist(*args: Any, **kwargs: Any) -> Callable[[AnyRunRecord], Awaitable[None]]:  # noqa: ANN401
        save = store_persist_to(*args, **kwargs)

        async def saved(record: AnyRunRecord) -> None:
            await save(record)
            if record.status is RunStatus.completed:
                await _hold()

        return saved

    patch.setattr(run_storage, "persist_to", persist)


async def _child(root: Path, mode: str, *, restart: bool) -> None:  # noqa: C901, PLR0912, PLR0915 - explicit crash barriers
    paths = resolve_runtime_paths(config_path=root / "config.yaml", storage_path=root / "data")
    config = run_config()
    config.agents["general"].tools = ["run_probe"]
    requester = "@caller:example.org" if mode in _CHILD_MODES | {"cost"} else None
    if requester:
        access = ResponderAccessConfig(users=[requester])
        config.agents["general"].access = access
        config.agents["general"].delegate_to = ["child"]
        config.agents["child"] = AgentConfig(display_name="Child", tools=["run_probe"], access=access)
    _AppendTool.path = root / "lines"
    _AppendTool.hold_second = not restart and mode in _CHILD_MODES | {"during", "cancel"}
    _AppendTool.inside_second = asyncio.Event()
    _AppendTool.mode = mode
    model = _model(mode, restart)
    stop = asyncio.Event()
    if mode == "child_term" and not restart:
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)
    with pytest.MonkeyPatch.context() as patch, registered_toolkit("run_probe", _AppendTool):
        async with api_run_runtime(root, paths, config=config) as (_, store, service):
            install_model_providers(patch, {"default": model})
            if mode == "answer" and not restart:
                _pause_after_session_answer(patch)
            if mode == "cancel" and not restart:
                original_cancel = ApiRunStore.cancel

                async def save_cancel(self: ApiRunStore, run_id: str, owner: str, caller: str) -> ApiRun | None:
                    saved = await original_cancel(self, run_id, owner, caller)
                    assert saved is not None
                    assert saved.cancel_requested
                    await _hold()
                    return saved

                patch.setattr(ApiRunStore, "cancel", save_cancel)
            await service.start()
            if restart:
                row = await store.api_runs.get((root / "id").read_text(), "caller")
                assert row is not None
                await wait_ended(store.api_runs, row)
                assert not model.turns
                if mode in _CHILD_MODES:
                    (handle,) = subagent_sessions_dir(paths).glob("*.json")
                    prompt = "\n".join(m.get_content_string() for m in model.requests[0].messages)
                    assert handle.stem in prompt
                    assert "Continue one with continue_subagent" in prompt
                    status = "cancelled" if mode == "child_term" else "failed"
                    assert f'"status":"{status}"' in handle.read_text().replace(" ", "")
                if mode == "before":
                    prompt = model.requests[0].messages[-1].get_content_string()
                    assert "Append two lines" in prompt
                    assert "<interrupted_task>" not in prompt
                if mode in {"between", "during"}:
                    messages = model.requests[0].messages
                    assert any(m.role == "tool" and "Wrote first" in m.get_content_string() for m in messages)
                    if mode == "during":
                        assert any(
                            "may" in m.get_content_string() and "append_line" in m.get_content_string()
                            for m in messages
                        )
            else:
                row, _ = await service.submit("caller", requester, "restart-key", "general", "Append two lines")
                (root / "id").write_text(row.id)
                if mode == "cancel":
                    await _AppendTool.inside_second.wait()
                    await service.cancel(row)
                if mode == "child_cancel":
                    await _AppendTool.inside_second.wait()
                    ended = await service.cancel(row)
                    assert (ended.state, ended.cost_usd) == ("cancelled", None)
                else:
                    await stop.wait()


async def _kill_at_barrier(root: Path, mode: str, stage: str) -> None:
    process = await launch_script("tests.test_api_run_crash", root, mode, stage)
    sig = signal.SIGTERM if mode == "child_term" else signal.SIGKILL
    assert await stop_at_barrier(process, sig) == (0 if mode == "child_term" else -signal.SIGKILL)


async def _finish_process(root: Path, mode: str) -> None:
    await finish_script(await launch_script("tests.test_api_run_crash", root, mode, "restart"))


async def _crash_and_restart(tmp_path: Path, mode: str) -> None:
    async with asyncio.timeout(90):
        await _kill_at_barrier(tmp_path, mode, "start")
        if mode in {"answer", "approval_idle"}:
            # Neither a retained final answer nor a retained pause may trigger a seventh attempt.
            journal = EventJournalStore.open_sqlite(tmp_path / "journal.sqlite3")
            try:
                for _ in range(5):
                    await journal.api_runs.take_over("idle-owner")
            finally:
                await journal.close()
        await _finish_process(tmp_path, mode)


async def _ledger_child(root: Path, stage: str, mode: str) -> None:
    paths = resolve_runtime_paths(config_path=root / "config.yaml", storage_path=root / "data")
    approval = mode == "ledger_approval"
    config = gated_run_config("append_line") if approval else run_config()
    caller = PERSON if approval else "caller"
    if approval:
        config.agents["general"].access = ResponderAccessConfig(users=[PERSON])
    config.agents["general"].tools = ["run_probe"]
    _AppendTool.path = root / "lines"
    first = answer("", usage(100, 20))
    if mode == "ledger_unknown":
        first = [TurnCompleted(message=Message(role="assistant"), stop_reason="end")]
    if stage == "again":
        first = calls(tool_call("append_line", "one", text="once"), metrics=usage(200, 30))
    turns = [answer("Done.", usage(200, 30))] if stage == "restart" else [first, [Await(_hold)]]
    model = ScriptedModel(turns, identity=IDENTITY)
    with pytest.MonkeyPatch.context() as patch, registered_toolkit("run_probe", _AppendTool):
        async with api_run_runtime(root, paths, config=config) as (_, store, service):
            install_model_providers(patch, {"default": pipeline_provider(model)})
            if approval and stage == "again":
                # Simulate an older owner reaching the pause without discovering the empty leg.
                patch.setattr(ConversationStore, "ledger_only_run_usage", lambda *_: Decoded(({}, ())))
            await service.start()
            if stage == "start":
                row, _ = await service.submit(
                    caller,
                    PERSON if approval else None,
                    "restart-key",
                    "general",
                    "Answer this",
                )
                (root / "id").write_text(row.id)
            if stage == "start" or (stage == "again" and not approval):
                await asyncio.Event().wait()  # Killed on the first dispatch of the empty-answer retry.
            row = await store.api_runs.get((root / "id").read_text(), caller)
            assert row is not None
            if approval:
                (pending,) = await wait_approvals(store.api_runs, row)
                if stage == "again":
                    identity = api_execution_identity(row.agent, row.requester_id, row.session_id, paths)
                    (paused,) = create_session_storage(row.agent, config, paths, identity).list_runs(row.session_id)
                    assert not predecessor_run_ids(paused.metadata)
                    await _hold()
                assert await service.decide(row, pending["approval_id"], "approved", None) == "accepted"
            ended = await wait_ended(store.api_runs, row)
            assert ended.output == "Done.", ended.error
            assert len(model.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "kills"),
    [("ledger", 1), ("ledger", 2), ("ledger_unknown", 1), ("ledger_approval", 2)],
)
async def test_recovery_counts_a_ledger_only_empty_retry(tmp_path: Path, mode: str, kills: int) -> None:
    """Count each recorded empty leg once, without guessing what the killed dispatch spent."""
    approval = mode == "ledger_approval"
    caller = PERSON if approval else "caller"
    async with asyncio.timeout(90):
        await _kill_at_barrier(tmp_path, mode, "start")
        journal = EventJournalStore.open_sqlite(tmp_path / "journal.sqlite3")
        try:
            run_id = (tmp_path / "id").read_text()
            row = await journal.api_runs.get(run_id, caller)
            assert row is not None
            paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
            config = run_config()
            identity = api_execution_identity(row.agent, row.requester_id, row.session_id, paths)
            assert not create_session_storage(row.agent, config, paths, identity).list_runs(row.session_id)
            assert collect_admin_usage(config=config, runtime_paths=paths).totals.input_tokens == (
                0 if mode == "ledger_unknown" else 100
            )
            if kills == 2:
                await _kill_at_barrier(tmp_path, mode, "again")
                assert (tmp_path / "lines").exists() is not approval
            await _finish_process(tmp_path, mode)
            ended = await journal.api_runs.get(run_id, caller)
            assert ended is not None
            assert (ended.state, ended.restarts) == ("completed", kills - int(approval))
            assert ended.cost_usd == (
                None if mode == "ledger_unknown" else pytest.approx(0.00040 if kills == 1 else 0.00066)
            )
            if kills == 2:
                assert (tmp_path / "lines").read_text().splitlines() == ["once"]
        finally:
            await journal.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["before", "between", "during", "answer", "cancel"])
async def test_a_fresh_process_recovers_the_run_after_sigkill(tmp_path: Path, mode: str) -> None:
    """Recovery consumes no already-run tool, preserves cost, and leaves an unbroken replay cursor."""
    await _crash_and_restart(tmp_path, mode)
    assert (tmp_path / "lines").read_text().splitlines() == ["first", "second"]
    store = EventJournalStore.open_sqlite(tmp_path / "journal.sqlite3")
    try:
        run_id = (tmp_path / "id").read_text()
        row = await store.api_runs.get(run_id, "caller")
        assert row is not None
        events = await store.api_runs.events(run_id, 0)
        assert row.restarts == (6 if mode == "answer" else 1)
        assert [event.number for event in events] == list(range(1, row.last_event + 1))
        assert events[-1].kind == "ended"
        started = [event for event in events if event.kind == "tool_started"]
        finished = [event for event in events if event.kind == "tool_finished"]
        assert len(started) == 2
        assert len(finished) == (1 if mode in {"during", "cancel"} else 2)
        if mode == "cancel":
            assert row.state == "cancelled"
            assert row.output is None
            assert row.cost_usd == pytest.approx(0.0004)
        else:
            assert row.state == "completed"
            messages = ["I will append two lines."] if mode == "answer" else []
            messages.append("Both lines written.")
            assert row.output == joined_texts(messages)
            assert row.cost_usd == pytest.approx(0.00078)
            (restart_event,) = [event for event in events if event.kind == "restarted"]
            unknown = [{key: started[-1].data[key] for key in ("call_id", "tool")}] if mode == "during" else []
            assert restart_event.data == {"unknown_calls": unknown}
            assert [e.data["text"] for e in events if e.kind == "message"] == messages
    finally:
        await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["child", "child_term", "cost"])
async def test_lead_recovery_preserves_subagent_handles_and_received_cost(tmp_path: Path, mode: str) -> None:
    """A lost child handle is named to the lead; a received child's cost carries exactly once."""
    await _crash_and_restart(tmp_path, mode)
    journal = EventJournalStore.open_sqlite(tmp_path / "journal.sqlite3")
    try:
        row = await journal.api_runs.get((tmp_path / "id").read_text(), "caller")
        assert row is not None
        assert row.state == "completed", row.error
        if mode == "cost":
            assert row.cost_usd == pytest.approx(0.00078)
        else:
            assert (tmp_path / "lines").read_text().splitlines() == ["second"]
            assert await journal.api_runs.unknown_calls(row)
            assert row.cost_usd is None
    finally:
        await journal.close()


@pytest.mark.asyncio
async def test_cancel_while_a_subagent_works_reports_unknown_cost(tmp_path: Path) -> None:
    """A child expense not received by the lead is not part of an exact total."""
    await _child(tmp_path, "child_cancel", restart=False)


async def _approval_child(root: Path, mode: str, stage: str) -> None:
    paths = resolve_runtime_paths(config_path=root / "config.yaml", storage_path=root / "data")
    config = gated_run_config("append_line")
    config.agents["general"].access = ResponderAccessConfig(users=[PERSON])
    config.agents["general"].tools = ["run_probe"]
    _AppendTool.path = root / "lines"
    _AppendTool.hold_second = mode in _IN_FLIGHT_APPROVALS and stage == "start"
    _AppendTool.inside_second, _AppendTool.mode = asyncio.Event(), mode
    first = [calls(tool_call("append_line", "one", text="second"), content="Before.")] if stage == "start" else []
    final = [] if stage != "start" and mode in {"approval_answer", "approval_idle"} else [answer("Done")]
    model = ScriptedModel([*first, *final], identity=IDENTITY)

    async def stop_before_call(*_args: object, **_kwargs: object) -> tuple[str, ...]:
        await _hold()
        raise AssertionError

    async def fail_checkpoint(*_args: object) -> None:
        (root / "checkpoint-refused").touch()
        msg = "Checkpoint write refused"
        raise OSError(msg)

    with pytest.MonkeyPatch.context() as patch, registered_toolkit("run_probe", _AppendTool):
        async with api_run_runtime(root, paths, config=config) as (_, _, service):
            install_model_providers(patch, {"default": model})
            if mode in {"approval_saved", "approval_idle"} and stage != "restart":
                patch.setattr(run_approvals, "required_approval_tool_names", stop_before_call)
            if mode == "approval_answer" and stage == "start":
                _pause_after_session_answer(patch)
            await service.start()
            if stage == "start":
                row, _ = await service.submit(PERSON, PERSON, "key", "general", "Append a line")
                (root / "id").write_text(row.id)
            else:
                row = await service.store.get((root / "id").read_text(), PERSON)
                assert row is not None
            if stage == "start" or mode == "approval_waiting":
                (approval,) = await wait_approvals(service.store, row)
                if mode == "approval_waiting" and stage == "start":
                    await _hold()
                if mode == "approval_failed_checkpoint" and stage == "start":
                    patch.setattr(run_checkpoint, "save_run_checkpoint", fail_checkpoint)
                assert await service.decide(row, approval["approval_id"], "approved", None) == "accepted"
            ended = await wait_ended(service.store, row)
            if mode == "approval_idle":
                assert ended.state == "failed"
                assert ended.idle_restarts == 6
                assert ended.error == "Stopped after 5 restarts in which no call finished"
            else:
                assert ended.output == "Before.\n\nDone", ended.error
            assert len(model.requests) == (0 if mode in {"approval_answer", "approval_idle"} else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "restarts"),
    [("approval_waiting", 0), ("approval_saved", 2), ("approval_running", 1), ("approval_failed_checkpoint", 1)],
)
async def test_exact_approval_survives_sigkill(tmp_path: Path, mode: str, restarts: int) -> None:
    """One saved answer runs once; a call in flight at a crash stays unknown instead of being replayed."""
    async with asyncio.timeout(90):
        await _kill_at_barrier(tmp_path, mode, "start")
        if mode == "approval_saved":
            assert not (tmp_path / "lines").exists()
            await _kill_at_barrier(tmp_path, mode, "again")
            assert not (tmp_path / "lines").exists()
        await _finish_process(tmp_path, mode)
    assert (tmp_path / "lines").read_text().splitlines() == ["second"]
    assert (tmp_path / "checkpoint-refused").exists() is (mode == "approval_failed_checkpoint")
    journal = EventJournalStore.open_sqlite(tmp_path / "journal.sqlite3")
    try:
        row = await journal.api_runs.get((tmp_path / "id").read_text(), PERSON)
        assert row is not None
        assert (row.state, row.restarts) == ("completed", restarts)
        events = await journal.api_runs.events(row.id, 0)
        assert [e.kind for e in events if e.kind.startswith("approval_")] == ["approval_requested", "approval_decided"]
        assert [e.kind for e in events if e.kind.startswith("tool_")] == (
            ["tool_started"] if mode in _IN_FLIGHT_APPROVALS else ["tool_started", "tool_finished"]
        )
        assert [call["tool"] for call in await journal.api_runs.unknown_calls(row)] == (
            ["append_line"] if mode in _IN_FLIGHT_APPROVALS else []
        )
    finally:
        await journal.close()


@pytest.mark.asyncio
async def test_saved_approval_obeys_idle_restart_limit(tmp_path: Path) -> None:
    """An answered pause cannot restart forever without dispatching a call."""
    await _crash_and_restart(tmp_path, "approval_idle")
    assert not (tmp_path / "lines").exists()


@pytest.mark.asyncio
async def test_restart_after_approved_final_answer_does_not_repeat_prose(tmp_path: Path) -> None:
    """Replaying the retained final answer must consume the prose before its approval pause too."""
    await _crash_and_restart(tmp_path, "approval_answer")
    assert (tmp_path / "lines").read_text().splitlines() == ["second"]


if __name__ == "__main__":
    root, mode, stage = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    asyncio.run(
        _ledger_child(root, stage, mode)
        if mode.startswith("ledger")
        else _approval_child(root, mode, stage)
        if mode.startswith("approval_")
        else _child(root, mode, restart=stage == "restart"),
    )
