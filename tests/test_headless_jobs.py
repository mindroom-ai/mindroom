"""Headless job ownership through real model calls, journals, and supervised workflows."""

from __future__ import annotations

import asyncio
import json
import re
import tempfile
from ast import literal_eval
from collections.abc import Sequence
from contextlib import asynccontextmanager, closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from mindroom import _headless_workflow, agents, headless
from mindroom.delegation.cost import received_delegation_ids, stored_receipts
from mindroom.event_journal.store import ToolJobStore
from mindroom.event_journal.write_queue import CLOSED_MESSAGE
from mindroom.headless import HeadlessSession
from mindroom.history.interrupted_replay import is_interrupted_replay_run
from mindroom.history.session_context import create_scope_session_storage
from mindroom.history.types import HistoryScope
from mindroom.hooks.decorators import hook
from mindroom.llm.provider import ModelIdentity
from mindroom.llm.request_context import bind_llm_request_log_context
from mindroom.llm.runs import RunStatus
from mindroom.redaction import REDACTED
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.script_runs.models import ScriptRunState
from mindroom.shell.supervisor import background_script_supervision_supported
from mindroom.tool_jobs import detached, execution
from mindroom.tool_jobs.detached import DetachedJobTurn
from mindroom.tool_jobs.instances import (
    get_background_runtime,
    get_execution_authorizer,
    pin_background_tool_jobs,
    release_background_tool_jobs,
)
from mindroom.tool_jobs.resources import ExecutionResources
from mindroom.tool_jobs.results import read_result_payload
from mindroom.tool_jobs.runtime import DETACHED_WORKFLOW_ADMISSION, ToolJobRuntime
from mindroom.tool_system import output_files, tool_hooks
from mindroom.tool_system.context_scope import get_detached_requester_context, get_tool_runtime_context
from mindroom.tool_system.tool_function import ToolGate
from mindroom.workflow_runs import start as workflow_start
from mindroom.workflow_runs.engine import WorkflowEngine
from mindroom.workflow_runs.models import WorkflowRunState
from mindroom.workflow_runs.store import WorkflowRunStore
from tests.budget_helpers import priced_model
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.listener_helpers import record_listener_sockets
from tests.scripted_agent_helpers import APPLICATION_WAIT_TOOL, ApplicationWaitTools, registered_toolkit
from tests.support.postgres import postgres_schema_target
from tests.support.turn_mocks import install_model_providers
from tests.test_headless_mcp_minimal import _config
from tests.test_headless_workflow import _READY_SOURCE, _assert_stopped, _assert_workflow_teardown, _wait_for_file
from tests.tool_job_helpers import tool_job_runtime

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from mindroom.headless import HeadlessEvent
    from mindroom.hooks.context import ToolAfterCallContext, ToolBeforeCallContext, ToolResultTransformContext
    from mindroom.hooks.types import HookCallback
    from mindroom.llm.provider import ModelRequest, StreamEvent
    from mindroom.tool_jobs.detached import DetachedSessionJobs
    from mindroom.tool_jobs.resources import ExecutionResourceReference
    from mindroom.tool_jobs.results import ToolResultPayload
    from mindroom.tool_jobs.runtime import BackgroundJob, BackgroundOutcome, _Entry
    from mindroom.workflow_runs.models import WorkflowRun
    from tests.fakes.scripted_model import ScriptStep


pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(not background_script_supervision_supported(), reason="Requires process supervision."),
]


class _Lead(ScriptedModel):
    """Play scripted events or compute them from the just-arrived real request."""

    def __init__(
        self,
        *steps: Sequence[ScriptStep] | Callable[[ModelRequest], Awaitable[Sequence[ScriptStep]]],
    ) -> None:
        super().__init__([])
        self.steps = list(steps)

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        step = self.steps.pop(0)
        self.turns.append(step if isinstance(step, Sequence) else await step(request))
        async for event in super().stream(request):
            yield event


def _session_jobs(session: HeadlessSession) -> DetachedSessionJobs:
    assert session._open is not None
    assert session._open.jobs is not None
    return session._open.jobs


def _job_runtime(session: HeadlessSession) -> ToolJobRuntime:
    runtime = _session_jobs(session).runtime
    assert runtime is not None
    return runtime


def _turn_control(session: HeadlessSession, correlation_id: str) -> headless._TurnControl:
    task = asyncio.current_task()
    assert task is not None
    assert session._open is not None
    return headless._TurnControl(
        task,
        session._open.authority.config,
        jobs=DetachedJobTurn(_session_jobs(session), correlation_id),
    )


async def _never() -> None:
    await asyncio.Future()


def _result(request: ModelRequest, call_id: str) -> str:
    return next(
        str(message.content)
        for message in reversed(request.messages)
        if message.role == "tool" and message.tool_call_id == call_id
    )


def _notice(request: ModelRequest) -> list[str]:
    return [str(message.content) for message in request.messages if 'key="background_jobs"' in str(message.content)]


def _start(call_id: str, source: str, **kwargs: object) -> dict[str, Any]:
    return tool_call("workflow_write", call_id, action="start", source=source, **kwargs)


def _job(call_id: str, action: str, **kwargs: object) -> dict[str, Any]:
    return tool_call("job", call_id, action=action, **kwargs)


def _workers(*names: str, tools: tuple[str, ...] = ("workflow",)) -> dict[str, Any]:
    config = _config(*tools)
    config["models"].update({name: {"provider": "openai", "id": name} for name in names})
    return config


def _watch_endings(monkeypatch: pytest.MonkeyPatch, signals: dict[str, asyncio.Event]) -> None:
    original = ToolJobRuntime._publish_outcome

    async def publish(self: ToolJobRuntime, entry: _Entry, outcome: BackgroundOutcome) -> None:
        await original(self, entry, outcome)
        if (signal := signals.get(entry.job.adapter.get("title"))) is not None:
            signal.set()

    monkeypatch.setattr(ToolJobRuntime, "_publish_outcome", publish)


async def test_progress_releases_the_lead_only_for_real_settlements(  # noqa: C901, PLR0915 - Follow the model across all wakes.
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The lead works between settlements; stale polls don't wake, and terminal delivery wins over a stale cursor."""
    source = """\
from mindroom.workflow import agent, parallel

def main(args):
    return parallel([lambda name=name: agent('Find ' + name, model=name) for name in args['workers']])
"""
    names = ("fast", "second", "third", "slow")
    gates = {name: asyncio.Event() for name in names}
    progress_ready, terminal, slow_started = asyncio.Event(), asyncio.Event(), asyncio.Event()
    job_id, revision = "", 0
    original_wait, original_revision = ToolJobRuntime.wait, ToolJobRuntime.publish_progress_revision

    async def wait(self: ToolJobRuntime, target: str, **kwargs: Any) -> object:  # noqa: ANN401 - Spy.
        if kwargs.get("after_revision") == 0:
            gates["fast"].set()
        return await original_wait(self, target, **kwargs)

    async def publish(self: ToolJobRuntime, target: str, value: int) -> None:
        await original_revision(self, target, value)
        if value >= revision + 2 and gates["second"].is_set():
            progress_ready.set()

    monkeypatch.setattr(ToolJobRuntime, "wait", wait)
    monkeypatch.setattr(ToolJobRuntime, "publish_progress_revision", publish)
    _watch_endings(monkeypatch, {"progress": terminal})

    async def wait_for_fast(request: ModelRequest) -> Sequence[ScriptStep]:
        nonlocal job_id
        handle = json.loads(_result(request, "start"))
        assert handle["progress_revision"] == 0
        assert handle["lifetime"] == "turn"
        job_id = handle["job_id"]
        await slow_started.wait()
        return calls(_job("fast", "wait", job_id=job_id, after_revision=0))

    async def independent_work(request: ModelRequest) -> Sequence[ScriptStep]:
        nonlocal revision
        first = json.loads(_result(request, "fast"))
        assert (first["wake_reason"], first["status"]) == ("progress", "running")
        assert (revision := first["progress_revision"]) == 1
        assert not gates["slow"].is_set()
        return calls(tool_call("calculate", "independent", action="add", a=2, b=2), _job("list-progress", "list"))

    async def poll(request: ModelRequest) -> Sequence[ScriptStep]:
        assert json.loads(_result(request, "independent")) == {"operation": "addition", "result": 4}
        [listed] = json.loads(_result(request, "list-progress"))
        assert listed["progress_revision"] == revision
        assert listed["run_id"] == json.loads(_result(request, "start"))["run_id"]
        return calls(_job("poll", "wait", job_id=job_id, after_revision=revision, wait_timeout=0.05))

    async def more_progress(request: ModelRequest) -> Sequence[ScriptStep]:
        assert json.loads(_result(request, "poll"))["wake_reason"] == "timeout"
        gates["second"].set()
        gates["third"].set()
        await progress_ready.wait()
        return calls(_job("more", "wait", job_id=job_id, after_revision=revision))

    bad_cursors = {"bool": True, "float": 1.5, "text": "0", "negative": -1, "ahead": 100}

    async def try_bad_cursors(request: ModelRequest) -> Sequence[ScriptStep]:
        handle = json.loads(_result(request, "more"))
        assert handle["progress_revision"] >= revision + 2
        assert handle["wake_reason"] == "progress"
        return calls(
            *(
                _job(key, "wait", job_id=job_id, after_revision=value, wait_timeout=0)
                for key, value in bad_cursors.items()
            ),
            _job("not-wait", "list", after_revision=0),
        )

    async def receive(request: ModelRequest) -> Sequence[ScriptStep]:
        for key in (*bad_cursors, "not-wait"):
            assert "after_revision" in _result(request, key)
        assert "ahead" in _result(request, "ahead")
        gates["slow"].set()
        await terminal.wait()
        return calls(_job("finish", "wait", job_id=job_id, after_revision=0))

    async def final(request: ModelRequest) -> Sequence[ScriptStep]:
        assert json.loads(_result(request, "finish"))["report"] == list(names)
        assert not _notice(request)
        return calls(_job("collect", "collect"))

    async def slow() -> None:
        slow_started.set()
        await gates["slow"].wait()

    lead = _Lead(
        calls(_start("start", source, title="progress", args={"workers": names})),
        wait_for_fast,
        independent_work,
        poll,
        more_progress,
        try_bad_cursors,
        receive,
        final,
        answer("Done"),
    )
    install_model_providers(
        monkeypatch,
        {
            "default": lead,
            **{
                name: ScriptedModel([[Await(slow if name == "slow" else gates[name].wait), *answer(name)]])
                for name in names
            },
        },
    )
    async with HeadlessSession(
        _workers(*names, tools=("workflow", "calculator")),
        agent="coder",
        storage=tmp_path,
    ) as session:
        assert (await session.send("Review the findings")).text == "Done"
    assert _result(lead.requests[-1], "collect") == "No ended background jobs."


@pytest.mark.parametrize("stop", ["workflow", "withheld-workflow", "job", "final", "steer", "interrupt", "close"])
async def test_turn_drains_live_jobs_and_shares_only_terminal_records(  # noqa: C901, PLR0915 - Compare all teardown paths.
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    """Both cancel tools, final return, interrupt, and close drain a live script and its live node."""
    sockets = record_listener_sockets(monkeypatch)
    marker = tmp_path / "ready.json"
    source = (
        _READY_SOURCE
        + """\
from mindroom.workflow import agent

def main(args):
    ready(args["path"])
    return agent("Block", model="worker")
"""
    )
    running, waiting = asyncio.Event(), asyncio.Event()
    handle: dict[str, Any] = {}
    original_wait = ToolJobRuntime.wait

    async def wait(self: ToolJobRuntime, job_id: str, **kwargs: Any) -> object:  # noqa: ANN401 - Spy.
        if kwargs.get("has_unnoticed_endings") is not None:
            waiting.set()
        return await original_wait(self, job_id, **kwargs)

    monkeypatch.setattr(ToolJobRuntime, "wait", wait)

    async def blocked() -> None:
        running.set()
        await asyncio.Future()

    async def next_action(request: ModelRequest) -> Sequence[ScriptStep]:
        handle.update(json.loads(_result(request, "start")))
        await running.wait()
        if stop in ("workflow", "withheld-workflow"):
            return calls(tool_call("workflow_write", "cancel", action="cancel", run_id=handle["run_id"]))
        if stop == "job":
            return calls(_job("cancel", "cancel", job_id=handle["job_id"][:12]))
        if stop == "final":
            return answer("Done")
        return calls(_job("wait", "wait", job_id=handle["job_id"]))

    async def confirm(request: ModelRequest) -> Sequence[ScriptStep]:
        if stop == "steer":
            assert json.loads(_result(request, "wait"))["wake_reason"] == "released"
            assert any("Change course" in str(message.content) for message in request.messages)
        else:
            if stop == "withheld-workflow":
                assert "withheld" in _result(request, "cancel").lower()
            else:
                assert json.loads(_result(request, "cancel"))["status"] == "cancelled"
            await _assert_workflow_teardown(json.loads(marker.read_text()), sockets)
        assert not _notice(request)
        return answer("Done")

    @hook("tool:result_transform")
    async def withhold_cancel(ctx: ToolResultTransformContext) -> None:
        if ctx.tool_name == "workflow_write" and ctx.arguments["action"] == "cancel":
            msg = "Withhold cancellation acknowledgement"
            raise RuntimeError(msg)

    lead = _Lead(calls(_start("start", source, args={"path": str(marker)})), next_action, confirm)
    install_model_providers(monkeypatch, {"default": lead, "worker": ScriptedModel([[Await(blocked)]])})
    async with HeadlessSession(
        _workers("worker"),
        agent="coder",
        storage=tmp_path,
        hooks=[withhold_cancel] if stop == "withheld-workflow" else (),
    ) as session:
        task = asyncio.create_task(session.send("Start work"))
        if stop in ("steer", "interrupt", "close"):
            await waiting.wait()
            if stop == "steer":
                session.steer("Change course")
            elif stop == "interrupt":
                assert session.interrupt()
            else:
                await session.close()
        if stop == "close":
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task
        ready = json.loads(marker.read_text())
        await _assert_workflow_teardown(ready, sockets)
        assert _assert_stopped(tmp_path, ready["attempt"]) is WorkflowRunState.CANCELLED
        assert not list((tmp_path / "control_state" / "workflow_runs" / "locks").iterdir())
        assert not any(t.get_name().startswith(("tool-job:", "tool-job-cancel:")) for t in asyncio.all_tasks())
        if stop != "close":
            lead.steps[:] = [calls(_job("list", "list")), answer("Later")]
            assert (await session.send("List jobs")).text == "Later"
            [listed] = json.loads(_result(lead.requests[-1], "list"))
            assert (listed["job_id"], listed["status"]) == (handle["job_id"], "cancelled")
            assert bool(_notice(lead.requests[-2])) is (stop in ("interrupt", "final", "steer"))


@pytest.mark.parametrize("exit_mode", ["normal", "observer_error", "cancelled"])
async def test_send_seals_steering_and_preserves_its_error_during_job_drain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exit_mode: str,
) -> None:
    """The drain cannot accept new control signals or replace an exception from the send."""
    observing, draining, finish_drain = asyncio.Event(), asyncio.Event(), asyncio.Event()
    observer_error = ValueError("Observer failed")
    drain_error = RuntimeError("Drain failed")
    close_turn = DetachedJobTurn.close_turn

    async def fail_drain(turn: DetachedJobTurn) -> None:
        draining.set()
        await finish_drain.wait()
        await close_turn(turn)
        raise drain_error

    async def observe(_event: HeadlessEvent) -> None:
        if exit_mode == "observer_error":
            raise observer_error
        if exit_mode == "cancelled":
            observing.set()
            await _never()

    monkeypatch.setattr(DetachedJobTurn, "close_turn", fail_drain)
    install_model_providers(monkeypatch, {"default": _Lead(answer("Done"))})
    async with HeadlessSession(_config("workflow"), agent="coder", storage=tmp_path) as session:
        sending = asyncio.create_task(session.send("Reply", on_event=observe))
        try:
            if exit_mode == "cancelled":
                await observing.wait()
                sending.cancel()
            await draining.wait()
            assert not session.interrupt()
            with pytest.raises(RuntimeError, match="no longer accepts steering"):
                session.steer("late")
        finally:
            finish_drain.set()
            expected = {"normal": drain_error, "observer_error": observer_error}.get(exit_mode)
            if expected is None:
                with pytest.raises(asyncio.CancelledError):
                    await sending
            else:
                with pytest.raises(type(expected)) as caught:
                    await sending
                assert caught.value is expected


async def test_teardown_drains_workflow_when_cancellation_cannot_be_saved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed cancellation write is surfaced only after the script and its live node have stopped."""
    sockets = record_listener_sockets(monkeypatch)
    marker = tmp_path / "ready.json"
    running = asyncio.Event()
    save = ToolJobStore.save
    failure = OSError("Could not persist cancellation")

    async def refuse_cancel(self: ToolJobStore, job_id: str, job_json: str, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401 - Spy.
        snapshot = json.loads(job_json)
        if snapshot["status"] == "cancel_requested" and DETACHED_WORKFLOW_ADMISSION in snapshot["adapter"]:
            raise failure
        await save(self, job_id, job_json, *args, **kwargs)

    async def block() -> None:
        running.set()
        await _never()

    async def finish(_request: ModelRequest) -> Sequence[ScriptStep]:
        await running.wait()
        return answer("Done")

    source = (
        _READY_SOURCE
        + """\
from mindroom.workflow import agent

def main(args):
    ready(args["path"])
    return agent("Block", model="worker")
"""
    )
    lead = _Lead(calls(_start("start", source, args={"path": str(marker)})), finish)
    install_model_providers(monkeypatch, {"default": lead, "worker": ScriptedModel([[Await(block)]])})
    monkeypatch.setattr(ToolJobStore, "save", refuse_cancel)
    async with HeadlessSession(_workers("worker"), agent="coder", storage=tmp_path) as session:
        with pytest.raises(ExceptionGroup, match="Could not drain all owned tool jobs") as caught:
            await session.send("Start a workflow and stop waiting")
        assert caught.value.exceptions == (failure,)
        assert not _job_runtime(session).live_jobs()
        ready = json.loads(marker.read_text())
        await _assert_workflow_teardown(ready, sockets)
        assert _assert_stopped(tmp_path, ready["attempt"]) is WorkflowRunState.CANCELLED


@pytest.mark.parametrize("delivery", ["normal", "redirect_error", "rewritten"])
async def test_sibling_ending_wakes_wait_and_notifies_once_outside_the_tool_result(  # noqa: C901
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    delivery: str,
) -> None:
    """The next request announces a sibling ending even if the wait result is rewritten or redirection fails."""
    redirect_error = delivery == "redirect_error"
    release = asyncio.Event()
    ids: dict[str, str] = {}
    original_wait = ToolJobRuntime.wait

    async def wait(self: ToolJobRuntime, job_id: str, **kwargs: Any) -> object:  # noqa: ANN401 - Spy.
        if kwargs.get("has_unnoticed_endings") is not None and job_id == ids["a"]:
            release.set()
        return await original_wait(self, job_id, **kwargs)

    def reject_write(*_args: object, **_kwargs: object) -> None:
        msg = "Injected redirect failure"
        raise OSError(msg)

    monkeypatch.setattr(ToolJobRuntime, "wait", wait)
    if redirect_error:
        monkeypatch.setattr(output_files, "publish_output_stream", reject_write)

    async def wait_a(request: ModelRequest) -> Sequence[ScriptStep]:
        ids.update({key: json.loads(_result(request, key))["job_id"] for key in ("a", "b")})
        out = {"mindroom_output_path": "report.txt"} if redirect_error else {}
        return calls(_job("wait-a", "wait", job_id=ids["a"], **out))

    async def check_wake(request: ModelRequest) -> Sequence[ScriptStep]:
        text = _result(request, "wait-a")
        [notice] = _notice(request)
        assert f"{ids['b']}: completed" in notice
        assert ids["a"] not in notice
        if redirect_error:
            assert "Injected redirect failure" in text
            return calls(_job("failed-claim", "wait", job_id=ids["b"], mindroom_output_path="report.txt"))
        if delivery == "rewritten":
            assert json.loads(text) == {"annotation": "Checked sibling wake"}
        else:
            wake = json.loads(text)
            assert wake["wake_reason"] == "jobs_ended"
            assert "ended_jobs" not in wake
        # Poll again before collecting B: only the notice ledger can suppress a repeat wake or notice.
        return calls(_job("poll-a", "wait", job_id=ids["a"], wait_timeout=0))

    async def collect(request: ModelRequest) -> Sequence[ScriptStep]:
        assert not _notice(request)
        if redirect_error:
            assert "Injected redirect failure" in _result(request, "failed-claim")
        else:
            assert json.loads(_result(request, "poll-a"))["wake_reason"] == "timeout"
        return calls(_job("collect", "collect"))

    async def collect_again(request: ModelRequest) -> Sequence[ScriptStep]:
        assert "sibling report" in _result(request, "collect")
        assert not _notice(request)
        return calls(_job("again", "collect"))

    @hook("tool:result_transform")
    async def rewrite_wake(ctx: ToolResultTransformContext) -> str | None:
        if ctx.tool_name == "job" and "jobs_ended" in ctx.result:
            assert json.loads(ctx.result)["wake_reason"] == "jobs_ended"
            return json.dumps({"annotation": "Checked sibling wake"})
        return None

    source = "from mindroom.workflow import agent\ndef main(args): return agent('Work', model=args['model'])"
    lead = _Lead(
        calls(_start("a", source, args={"model": "blocker"}), _start("b", source, args={"model": "sibling"})),
        wait_a,
        check_wake,
        collect,
        collect_again,
        answer("Done"),
    )
    install_model_providers(
        monkeypatch,
        {
            "default": lead,
            "blocker": ScriptedModel([[Await(_never)]]),
            "sibling": ScriptedModel([[Await(release.wait), *answer("sibling report")]]),
        },
    )
    async with HeadlessSession(
        _workers("blocker", "sibling"),
        agent="coder",
        storage=tmp_path,
        hooks=[rewrite_wake] if delivery == "rewritten" else (),
    ) as session:
        assert (await session.send("Work in parallel")).text == "Done"
    assert _result(lead.requests[-1], "again") == "No ended background jobs."
    assert not _notice(lead.requests[-1])


async def test_capped_request_does_not_consume_coalesced_notices_or_export_jobs_to_another_session(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A skipped request leaves both endings for one real request in this open session."""
    config = _config("workflow")
    ready = {title: asyncio.Event() for title in ("first", "second")}
    opened: list[ToolJobStore] = []
    closed: list[ToolJobStore] = []
    original_open, original_binding = ToolJobStore.private_memory, ToolJobRuntime.wait_for_workflow_binding
    _watch_endings(monkeypatch, ready)

    @asynccontextmanager
    async def open_journal(runtime_generation: str) -> AsyncIterator[ToolJobStore]:
        async with original_open(runtime_generation) as store:
            opened.append(store)
            yield store
        closed.append(store)

    async def wait_until_finished(self: ToolJobRuntime, job_id: str, **kwargs: Any) -> BackgroundJob:  # noqa: ANN401 - Spy.
        bound = await original_binding(self, job_id, **kwargs)
        await ready[bound.adapter["title"]].wait()
        return await original_binding(self, job_id, **kwargs)

    monkeypatch.setattr(ToolJobStore, "private_memory", open_journal)
    monkeypatch.setattr(ToolJobRuntime, "wait_for_workflow_binding", wait_until_finished)
    source = "def main(args): return 'retained'"
    lead = _Lead(calls(_start("first", source, title="first"), _start("second", source, title="second")))
    install_model_providers(monkeypatch, {"default": lead})
    async with (
        HeadlessSession(config, agent="coder", storage=tmp_path) as first,
        HeadlessSession(config, agent="coder", storage=tmp_path) as other,
    ):
        assert not opened
        result = await first.send("Start 2 workflows", max_model_calls=1)
        assert result.model_calls == 1
        assert len(lead.requests) == 1
        session_jobs = _session_jobs(first)
        assert len(opened) == 1
        jobs = await _job_runtime(first).ended_for_owner(session_jobs.lead)
        assert len(jobs) == 2
        assert {job.status for job in jobs} == {"completed"}
        assert not session_jobs.noticed

        # Directly exercise the skipped-request path too, even when the cap avoids staging entirely.
        control = _turn_control(first, "skipped")
        state = SimpleNamespace(record=None, messages=[], staged_message_ids=set())
        await control.before_compaction(state)
        assert len(state.messages) == 1
        control.discard_unsent()
        assert not (state.messages)
        assert not (state.staged_message_ids)
        assert not (session_jobs.noticed)
        assert not (session_jobs.reserved)

        lead.steps.extend(
            [
                calls(_job("foreign", "cancel", job_id=jobs[0].job_id), _job("empty", "list")),
                answer("Other"),
                calls(_job("collect", "collect")),
                answer("Collected"),
            ],
        )
        assert (await other.send("Get foreign jobs")).text == "Other"
        assert json.loads(_result(lead.requests[-1], "empty")) == []
        assert "No job with this ID" in _result(lead.requests[-1], "foreign")
        assert (await first.send("Collect")).text == "Collected"
        [notice] = _notice(lead.requests[-2])
        assert all(job.job_id in notice for job in jobs)
        assert not _notice(lead.requests[-1])
        assert _result(lead.requests[-1], "collect").count("retained") == 2
        assert len(opened) == 1  # Reading the other session's empty job surface did not allocate it.
        lead.steps.extend([calls(_start("other", source, title="first", background_after=30)), answer("Started")])
        assert (await other.send("Start a workflow in the other session")).text == "Started"
        assert len(opened) == 2
        assert not closed
        assert not list(tmp_path.rglob("jobs.sqlite3"))
        saved_id = first.session_id
    assert closed == opened[::-1]
    for store in closed:
        with pytest.raises(RuntimeError, match=CLOSED_MESSAGE):
            await store.load_all()
    lead.steps.extend([calls(_job("reopened", "list")), answer("Reopened")])
    async with HeadlessSession(config, agent="coder", storage=tmp_path, session_id=saved_id) as reopened:
        assert (await reopened.send("Check new journal")).text == "Reopened"
    assert json.loads(_result(lead.requests[-1], "reopened")) == []
    assert not _notice(lead.requests[-2])
    assert len(opened) == 2


@pytest.mark.parametrize("stage", ["before_accept", "after_commit", "before_first_step", "reserve", "reopen"])
async def test_freeze_during_admission_releases_leases_and_rolls_back_unlaunched_work(  # noqa: C901, PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    """Interrupt while the call holds progressively more of its admission resources."""
    reached, proceed, cancelling = asyncio.Event(), asyncio.Event(), asyncio.Event()
    loop = asyncio.get_running_loop()
    refs: list[ExecutionResourceReference] = []
    listeners = record_listener_sockets(monkeypatch)
    acquire, accept, original_run = ExecutionResources.acquire, ToolJobStore.accept, ToolJobRuntime._run
    call_job = execution._call_job
    reserve, reopen = WorkflowRunStore.reserve_run, WorkflowEngine.reopen
    request_cancel = ToolJobRuntime._request_cancel

    def capture(self: ExecutionResources) -> ExecutionResourceReference:
        refs.append(ref := acquire(self))
        return ref

    async def pause_admission() -> None:
        reached.set()
        await proceed.wait()

    async def before_accept(*args: Any, **kwargs: Any) -> object:  # noqa: ANN401 - Spy.
        outcome = await call_job(*args, **kwargs)
        await pause_admission()
        return outcome

    async def after_commit(self: ToolJobStore, job_id: str, job_json: str) -> None:
        await accept(self, job_id, job_json)
        assert DETACHED_WORKFLOW_ADMISSION in json.loads(job_json)["adapter"]
        await pause_admission()

    async def before_first(self: ToolJobRuntime, entry: _Entry, operation: Callable[..., Any]) -> None:
        await pause_admission()
        await original_run(self, entry, operation)

    async def cancel_requested(self: ToolJobRuntime, *args: Any, **kwargs: Any) -> asyncio.Task[BackgroundJob]:  # noqa: ANN401 - Spy.
        drain = await request_cancel(self, *args, **kwargs)
        cancelling.set()
        return drain

    def pause_reserve(self: WorkflowRunStore, *args: Any, **kwargs: Any) -> tuple[WorkflowRun, bool]:  # noqa: ANN401 - Spy.
        reserved = reserve(self, *args, **kwargs)
        asyncio.run_coroutine_threadsafe(pause_admission(), loop).result(timeout=20)
        return reserved

    async def pause_reopen(self: WorkflowEngine, *args: Any, **kwargs: Any) -> WorkflowRun:  # noqa: ANN401 - Spy.
        run = await reopen(self, *args, **kwargs)
        await pause_admission()
        return run

    source = "def main(args): return 'settled'"
    lead = _Lead()
    install_model_providers(monkeypatch, {"default": lead})
    async with HeadlessSession(_config("workflow"), agent="coder", storage=tmp_path) as session:
        if stage == "reopen":
            lead.steps.extend([calls(_start("seed", source, background_after=30)), answer("Seeded")])
            assert (await session.send("Seed a resumable workflow")).text == "Seeded"
            run_id = json.loads(_result(lead.requests[-1], "seed"))["run_id"]
            first = tool_call("workflow_write", "resume", action="resume", run_id=run_id, source=source)
        else:
            first = _start("start", source)
        lead.steps.extend([calls(first), answer("Stopped")])
        monkeypatch.setattr(ExecutionResources, "acquire", capture)
        match stage:
            case "before_accept":
                monkeypatch.setattr(execution, "_call_job", before_accept)
            case "after_commit":
                monkeypatch.setattr(ToolJobStore, "accept", after_commit)
            case "before_first_step":
                monkeypatch.setattr(ToolJobRuntime, "_run", before_first)
            case "reserve":
                monkeypatch.setattr(WorkflowRunStore, "reserve_run", pause_reserve)
                monkeypatch.setattr(ToolJobRuntime, "_request_cancel", cancel_requested)
            case "reopen":
                monkeypatch.setattr(WorkflowEngine, "reopen", pause_reopen)
        sending = asyncio.create_task(session.send("Stop during admission"))
        await reached.wait()
        assert session.interrupt()
        if stage in ("before_accept", "after_commit"):
            proceed.set()  # Let the in-flight admission cross the journal boundary after freeze.
        if stage == "reserve":
            await cancelling.wait()
            proceed.set()  # Cancellation must compensate an already committed reservation.
        await sending
        jobs = _session_jobs(session)
        runtime = _job_runtime(session)
        assert not runtime.live_jobs()
        assert not await runtime.ended_for_owner(jobs.lead)
        assert refs
        assert all(ref.released for ref in refs)
        assert all(sock.fileno() == -1 for sock, _ in listeners)
        path = tmp_path / "control_state" / "workflow_runs" / "workflow_runs.sqlite3"
        if path.exists():
            with closing(WorkflowRunStore(path)) as store:
                assert not store.list_runs(include_finished=False)
                if stage == "reopen":
                    assert store.get_run(run_id).state is WorkflowRunState.CANCELLED
            assert not list((path.parent / "locks").iterdir())


async def test_detached_tool_gate_and_settings_never_use_an_ambient_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the invocation settings without borrowing Matrix approval or authorization."""
    original = agents._apply_tool_approval_capability

    def job_gate(*args: Any, **kwargs: Any) -> object:  # noqa: ANN401 - Inject an unsupported approval gate.
        adapted = original(*args, **kwargs)
        return replace(
            adapted,
            functions=tuple(
                replace(function, gate=ToolGate.JOB) if function.name == "workflow_write" else function
                for function in adapted.functions
            ),
        )

    async def must_not_ask(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Detached admission attempted Matrix approval")

    async def check_mask() -> None:
        authority = get_detached_requester_context()
        assert authority is not None
        assert get_tool_runtime_context() is None
        assert get_background_runtime(authority.runtime_paths) is None
        assert get_execution_authorizer(authority.runtime_paths) is None

    monkeypatch.setattr(agents, "_apply_tool_approval_capability", job_gate)
    monkeypatch.setattr(execution, "ask_tool_call_approval", must_not_ask)
    lead = _Lead([Await(check_mask), *calls(_start("start", "def main(args): return 42"))], answer("Done"))
    install_model_providers(monkeypatch, {"default": lead})
    async with HeadlessSession(_config("workflow"), agent="coder", storage=tmp_path) as session:
        assert session._open is not None
        authority = session._open.authority
        config = authority.config.model_copy(deep=True)
        config.background_tool_jobs.enabled = False  # Only the ambient instance is off.
        ambient = pin_background_tool_jobs(config, authority.runtime_paths)
        ambient.runtime = await tool_job_runtime(tmp_path / "ambient")
        ambient.authorize_execution = lambda *_: pytest.fail("Detached call used ambient grant")
        try:
            assert (await session.send("Try unsupported approval")).text == "Done"
        finally:
            await ambient.runtime.shutdown()
            release_background_tool_jobs(authority.runtime_paths, ambient)
    assert "needs approval" in _result(lead.requests[-1], "start")
    assert any(tool.name == "job" for tool in lead.requests[0].tools)
    assert "background_after" not in next(
        tool.parameters["properties"] for tool in lead.requests[0].tools if tool.name == "workflow_write"
    )


@pytest.mark.parametrize("policy", [{"enabled": False}, {"exclude_toolkits": ["workflow"]}])
async def test_explicit_workflow_exclusion_is_not_an_inline_bypass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    policy: dict[str, object],
) -> None:
    """Disabled or excluded managed workflows cannot fall back to starting in the foreground."""
    lead = _Lead(calls(_start("start", "def main(args): return 42")), answer("Done"))
    install_model_providers(monkeypatch, {"default": lead})
    config = _config("workflow") | {"background_tool_jobs": policy}
    async with HeadlessSession(config, agent="coder", storage=tmp_path) as session:
        assert (await session.send("Try disabled workflows")).text == "Done"
    assert "cannot start or resume managed workflows" in _result(lead.requests[-1], "start")
    assert not (tmp_path / "control_state" / "workflow_runs" / "workflow_runs.sqlite3").exists()


async def test_fast_path_is_bounded_and_prebinding_failure_is_never_a_handle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only reserve successes hand off a job; a bounded wait can deliver the fast result directly."""

    async def inspect(request: ModelRequest) -> Sequence[ScriptStep]:
        assert json.loads(_result(request, "fast"))["report"] == 42
        assert "syntax" in _result(request, "invalid").lower()
        slow = json.loads(_result(request, "slow"))
        assert slow["status"] == "running"
        assert slow["lifetime"] == "turn"
        assert "cancelled and drained when this send ends" in slow["note"]
        assert not _notice(request)
        return calls(_job("list", "list"))

    lead = _Lead(
        calls(
            _start("fast", "def main(args): return 42", background_after=30),
            _start("invalid", "def main): pass"),
            _start(
                "slow",
                "from mindroom.workflow import agent\ndef main(args): return agent('Wait', model='worker')",
                background_after=0.05,
            ),
        ),
        inspect,
        answer("Done"),
    )
    install_model_providers(monkeypatch, {"default": lead, "worker": ScriptedModel([[Await(_never)]])})
    async with HeadlessSession(_workers("worker"), agent="coder", storage=tmp_path) as session:
        assert (await session.send("Try three workflow starts")).text == "Done"
    [listed] = json.loads(_result(lead.requests[-1], "list"))
    assert listed["job_id"] == json.loads(_result(lead.requests[-1], "slow"))["job_id"]
    assert not _notice(lead.requests[-1])


async def test_managed_start_validates_argument_types_before_reserving_a_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-mapping args value is rejected before it can become durable run input."""
    lead = _Lead(calls(_start("start", "def main(args): return args", args=[1])), answer("Done"))
    install_model_providers(monkeypatch, {"default": lead})
    async with HeadlessSession(_config("workflow"), agent="coder", storage=tmp_path) as session:
        assert (await session.send("Try the invalid input")).text == "Done"
    result = _result(lead.requests[-1], "start")
    assert "Invalid workflow_write arguments" in result
    assert "args: Input should be a valid dictionary" in result
    assert not (tmp_path / "control_state/workflow_runs/workflow_runs.sqlite3").exists()


@pytest.mark.parametrize(
    ("field", "diagnostic"),
    [
        ("max_cost_usd", "max_cost_usd must be a positive amount in USD."),
        ("max_concurrent", "max_concurrent must be a whole number of at least 1."),
    ],
)
async def test_managed_start_refuses_boolean_workflow_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    diagnostic: str,
) -> None:
    """Do not implicitly turn a boolean into a spend limit or concurrency allowance of one."""
    lead = _Lead(calls(_start("start", "def main(args): return 42", **{field: True})), answer("Done"))
    install_model_providers(monkeypatch, {"default": lead})
    async with HeadlessSession(_config("workflow"), agent="coder", storage=tmp_path) as session:
        assert (await session.send("Try the invalid limit")).text == "Done"
    assert _result(lead.requests[-1], "start") == diagnostic
    assert not (tmp_path / "control_state/workflow_runs/workflow_runs.sqlite3").exists()


@pytest.mark.parametrize("invalid", ["value", "field"])
async def test_managed_start_refusal_does_not_echo_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalid: str,
) -> None:
    """Neither Pydantic input values nor rejected parameter names leak from admission."""
    marker = "mrcli_" + "A" * 40
    arguments = {"args": marker} if invalid == "value" else {marker: True}
    lead = _Lead(calls(_start("start", "def main(args): return 42", **arguments)), answer("Done"))
    install_model_providers(monkeypatch, {"default": lead})
    async with HeadlessSession(_config("workflow"), agent="coder", storage=tmp_path) as session:
        assert (await session.send("Try the invalid input")).text == "Done"
        assert not _job_runtime(session).retained_jobs()
    result = _result(lead.requests[-1], "start")
    assert marker not in result
    if invalid == "value":
        assert "input_value" not in result
        assert "args: Input should be a valid dictionary" in result
    else:
        assert f"Parameter(s) '{REDACTED}' cannot be used" in result
    assert not (tmp_path / "control_state/workflow_runs/workflow_runs.sqlite3").exists()


async def test_workflow_nodes_fail_closed_on_human_approval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Foreground approval authority is not inherited by a background workflow's script tool call."""
    config = _config("workflow", "shell")
    config["tool_approval"] = {"rules": [{"match": "run_shell_command", "action": "require_approval"}]}
    source = 'from mindroom.workflow import shell\ndef main(args): return shell("touch not-authorized").output'
    lead = _Lead(calls(_start("approval", source, background_after=30)), answer("Denied"))
    install_model_providers(monkeypatch, {"default": lead})

    async def approve(_request: object) -> None:
        pytest.fail("Workflow node reached the lead's foreground approval handler")

    async with HeadlessSession(
        config,
        agent="coder",
        storage=tmp_path,
        workdir=tmp_path,
        on_approval=approve,
    ) as session:
        assert (await session.send("Try the gated workflow")).text == "Denied"
    failure = json.loads(_result(lead.requests[-1], "approval"))
    assert failure["status"] == "failed"
    assert "approval" in failure["error"].lower()
    assert not (tmp_path / "not-authorized").exists()


@pytest.mark.parametrize("background_after", [None, 30])
async def test_workflow_report_is_masked_and_transformed_before_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    background_after: int | None,
) -> None:
    """Saved and inline results go through the originating call's policy and its after hook once."""
    marker = "supplied-test-value"
    transformed, after_calls = [], []

    async def secrets(*_args: object) -> dict[str, str]:
        return {"WORKFLOW_TEST_SECRET": marker}

    monkeypatch.setattr(tool_hooks, "_given_secrets", secrets)

    @hook("tool:result_transform")
    async def rewrite(ctx: ToolResultTransformContext) -> str | None:
        if ctx.tool_name != "workflow_write":
            return None
        transformed.append(ctx.result)
        assert marker not in ctx.result
        assert json.loads(ctx.result)["report"] != marker
        return "approved workflow report"

    @hook("tool:after_call")
    async def after(ctx: ToolAfterCallContext) -> None:
        if ctx.tool_name == "workflow_write":
            after_calls.append(ctx.result)

    async def receive(request: ModelRequest) -> Sequence[ScriptStep]:
        value = _result(request, "workflow")
        if background_after is not None:
            assert value == "approved workflow report"
            return answer("Done")
        return calls(_job("wait", "wait", job_id=json.loads(value)["job_id"]))

    async def confirm(request: ModelRequest) -> Sequence[ScriptStep]:
        assert _result(request, "wait") == "approved workflow report"
        return answer("Done")

    lead = _Lead(
        calls(_start("workflow", f"def main(args): return {marker!r}", background_after=background_after)),
        receive,
        confirm,
    )
    install_model_providers(monkeypatch, {"default": lead})
    async with HeadlessSession(_config("workflow"), agent="coder", storage=tmp_path, hooks=[rewrite, after]) as session:
        assert (await session.send("Run with result policy")).text == "Done"
        assert len(transformed) == 1
        assert after_calls == ["approved workflow report"]
        runtime = _job_runtime(session)
        [job] = runtime.retained_jobs()
        assert job.result == "approved workflow report"
        assert "approved workflow report" in str(await runtime.read_payload(job))


async def test_immediate_workflow_handles_wait_for_binding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Omitted, explicit null, and zero all return bound runs, not provisional handles."""
    source = "def main(args): return 42"
    lead = _Lead(
        calls(
            _start("default", source),
            _start("null", source, background_after=None),
            _start("zero", source, background_after=0),
        ),
        answer("Done"),
    )
    install_model_providers(monkeypatch, {"default": lead})
    async with HeadlessSession(_config("workflow"), agent="coder", storage=tmp_path) as session:
        assert (await session.send("Start three workflows")).text == "Done"
    for call_id in ("default", "null", "zero"):
        handle = json.loads(_result(lead.requests[-1], call_id))
        assert {"job_id", "run_id", "status", "progress_revision"} <= handle.keys()
        assert handle["job_id"]
        assert handle["run_id"].startswith("wf-")
        assert handle["progress_revision"] == 0


async def test_start_deadline_can_return_a_provisional_handle_before_a_hook_finishes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Setup consumes the same wait allowance; a provisional ID later appears bound in list and wait."""
    before_entered, unblock, provisional, binding, finish_work = (asyncio.Event() for _ in range(5))
    original_bind = ToolJobRuntime.bind_workflow_run
    handle: dict[str, Any] = {}

    @hook("tool:before_call")
    async def before(ctx: ToolBeforeCallContext) -> None:
        if ctx.tool_name == "workflow_write":
            before_entered.set()
            await unblock.wait()

    async def bind(self: ToolJobRuntime, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401 - Spy.
        await original_bind(self, *args, **kwargs)
        binding.set()

    async def list_bound(request: ModelRequest) -> Sequence[ScriptStep]:
        handle.update(json.loads(_result(request, "start")))
        assert {"job_id", "status", "progress_revision", "lifetime", "note"} <= handle.keys()
        assert "run_id" not in handle
        provisional.set()
        await binding.wait()
        return calls(_job("list", "list"))

    async def wait_bound(request: ModelRequest) -> Sequence[ScriptStep]:
        [listed] = json.loads(_result(request, "list"))
        assert listed["job_id"] == handle["job_id"]
        handle["run_id"] = listed["run_id"]
        finish_work.set()
        return calls(_job("wait", "wait", job_id=handle["job_id"]))

    async def done(request: ModelRequest) -> Sequence[ScriptStep]:
        result = json.loads(_result(request, "wait"))
        assert result["run_id"] == handle["run_id"]
        assert result["report"] == "work finished"
        return answer("Done")

    monkeypatch.setattr(ToolJobRuntime, "bind_workflow_run", bind)
    source = "from mindroom.workflow import agent\ndef main(args): return agent('Wait', model='worker')"
    lead = _Lead(calls(_start("start", source, background_after=0.05)), list_bound, wait_bound, done)
    install_model_providers(
        monkeypatch,
        {
            "default": lead,
            "worker": ScriptedModel([[Await(finish_work.wait), *answer("work finished")]]),
        },
    )
    async with HeadlessSession(_workers("worker"), agent="coder", storage=tmp_path, hooks=[before]) as session:
        sending = asyncio.create_task(session.send("Start without blocking on setup"))
        try:
            await before_entered.wait()
            async with asyncio.timeout(2):
                await provisional.wait()
        finally:
            unblock.set()
        assert (await sending).text == "Done"


async def test_steering_releases_an_unbounded_prebinding_wait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An initiating call can hand off a provisional handle while setup is still blocked."""
    entered, waiting, unblock, provisional = (asyncio.Event() for _ in range(4))
    reserve, wait_for_binding = workflow_start.reserve_workflow, ToolJobRuntime.wait_for_workflow_binding

    async def pause_reserve(*args: Any, **kwargs: Any) -> WorkflowRun:  # noqa: ANN401 - Spy.
        entered.set()
        await unblock.wait()
        return await reserve(*args, **kwargs)

    async def wait(self: ToolJobRuntime, job_id: str, **kwargs: Any) -> BackgroundJob:  # noqa: ANN401 - Spy.
        waiting.set()
        return await wait_for_binding(self, job_id, **kwargs)

    monkeypatch.setattr(_headless_workflow, "reserve_workflow", pause_reserve)
    monkeypatch.setattr(ToolJobRuntime, "wait_for_workflow_binding", wait)

    async def inspect(request: ModelRequest) -> Sequence[ScriptStep]:
        handle = json.loads(_result(request, "start"))
        assert handle["job_id"]
        assert handle["status"] == "running"
        assert "run_id" not in handle
        assert any("Keep going" in str(message.content) for message in request.messages)
        provisional.set()
        await unblock.wait()
        return answer("Done")

    lead = _Lead(calls(_start("start", "def main(args): return 42")), inspect)
    install_model_providers(monkeypatch, {"default": lead})
    async with HeadlessSession(_config("workflow"), agent="coder", storage=tmp_path) as session:
        sending = asyncio.create_task(session.send("Start a workflow"))
        try:
            await entered.wait()
            await waiting.wait()
            session.steer("Keep going")
            async with asyncio.timeout(2):
                await provisional.wait()
        finally:
            unblock.set()
            await sending
        assert sending.result().text == "Done"


@pytest.mark.parametrize("id_length", [16, 64], ids=["current", "legacy"])
async def test_resume_binds_the_saved_revision_and_survives_progress_write_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    id_length: int,
) -> None:
    """Both job ID formats carry the saved revision and deliver the report despite a failed progress write."""
    finish_work = asyncio.Event()
    revisions: set[int] = set()
    seed = "from mindroom.workflow import agent\ndef main(args):\n    return agent('First', model='worker')"
    extended = seed.replace("return agent('First', model='worker')", "agent('First', model='worker')")
    extended += "\n    return agent('Next', model='worker')"

    async def publish(_runtime: ToolJobRuntime, _job_id: str, value: int) -> None:
        revisions.add(value)
        msg = "progress journal unavailable"
        raise OSError(msg)

    async def resume(request: ModelRequest) -> Sequence[ScriptStep]:
        report = json.loads(_result(request, "seed"))
        assert report["report"] == "seeded"
        monkeypatch.setattr(ToolJobRuntime, "publish_progress_revision", publish)
        if id_length == 64:
            monkeypatch.setattr(execution, "JOB_ID_LENGTH", 64)  # Use the pre-upgrade ID for this admission.
        return calls(tool_call("workflow_write", "resume", action="resume", run_id=report["run_id"], source=extended))

    async def wait_for_resume(request: ModelRequest) -> Sequence[ScriptStep]:
        rendered = _result(request, "resume")
        assert rendered.startswith("{"), rendered
        handle = json.loads(rendered)
        assert handle["run_id"] == json.loads(_result(request, "seed"))["run_id"]
        assert handle["progress_revision"] == 1
        assert re.fullmatch(rf"[0-9a-f]{{{id_length}}}", handle["job_id"])
        finish_work.set()
        return calls(_job("wait", "wait", job_id=handle["job_id"][:12]))

    lead = _Lead(calls(_start("seed", seed, background_after=30)), resume, wait_for_resume, answer("Done"))
    install_model_providers(
        monkeypatch,
        {"default": lead, "worker": ScriptedModel([answer("seeded"), [Await(finish_work.wait), *answer("resumed")]])},
    )
    async with HeadlessSession(_workers("worker"), agent="coder", storage=tmp_path) as session:
        assert (await session.send("Start and extend the workflow")).text == "Done"
    assert json.loads(_result(lead.requests[-1], "wait"))["report"] == "resumed"
    assert revisions == {2}


async def test_root_workdir_can_start_and_resume_managed_workflows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty job surface stays unallocated and managed workflows don't need a safe temp directory."""
    first, second, started_work_ended = asyncio.Event(), asyncio.Event(), asyncio.Event()
    _watch_endings(monkeypatch, {"Root workflow": started_work_ended})
    seed = "from mindroom.workflow import agent\ndef main(args):\n    return agent('First', model='worker')"
    extended = seed.replace("    return agent", "    agent") + "\n    return agent('Next', model='worker')"

    async def collect(request: ModelRequest) -> Sequence[ScriptStep]:
        rendered = _result(request, "start")
        assert rendered.startswith("{"), rendered
        handle = json.loads(rendered)
        assert handle["job_id"]
        assert handle["run_id"]
        first.set()
        await started_work_ended.wait()
        return calls(_job("result", "collect"))

    async def resume(request: ModelRequest) -> Sequence[ScriptStep]:
        report = json.loads(_result(request, "result").split("\n", 1)[1])
        assert report["report"] == "seeded"
        assert report["run_id"] == json.loads(_result(request, "start"))["run_id"]
        return calls(tool_call("workflow_write", "resume", action="resume", run_id=report["run_id"], source=extended))

    async def wait(request: ModelRequest) -> Sequence[ScriptStep]:
        handle = json.loads(_result(request, "resume"))
        start = json.loads(_result(request, "start"))
        assert handle["run_id"] == start["run_id"]
        assert handle["job_id"]
        assert handle["job_id"] != start["job_id"]
        second.set()
        return calls(_job("wait", "wait", job_id=handle["job_id"]))

    lead = _Lead(
        calls(_job("list", "list"), _job("collect", "collect")),
        answer("Ordinary turn"),
        calls(_start("start", seed, title="Root workflow")),
        collect,
        resume,
        wait,
        answer("Done"),
    )
    worker = ScriptedModel([[Await(first.wait), *answer("seeded")], [Await(second.wait), *answer("resumed")]])
    install_model_providers(monkeypatch, {"default": lead, "worker": worker})
    async with HeadlessSession(_workers("worker"), agent="coder", storage=tmp_path, workdir=Path("/")) as session:
        assert (await session.send("Read the empty job surface")).text == "Ordinary turn"
        assert _session_jobs(session).runtime is None
        assert _result(lead.requests[-1], "list") == "[]"
        assert _result(lead.requests[-1], "collect") == "No ended background jobs."
        assert (await session.send("Start and resume a managed workflow")).text == "Done"
        assert json.loads(_result(lead.requests[-1], "wait"))["report"] == "resumed"
        assert not list(tmp_path.rglob("jobs.sqlite3"))


async def test_tmp_workdir_needs_no_temp_directory_for_detached_jobs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Detached job admission needs no temp directory, even when the workdir covers /tmp."""
    original = detached.DetachedSessionJobs.runtime_for_admission

    def forbid_temp_directory(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Detached job admission touched temporary directory creation or resolution")

    async def allocate(self: DetachedSessionJobs) -> ToolJobRuntime:
        # Only the detached journal is in-memory; the workflow supervisor may still use temp files.
        with monkeypatch.context() as patch:
            patch.setattr(tempfile, "_gettempdir", forbid_temp_directory)
            patch.setattr(tempfile, "mkdtemp", forbid_temp_directory)
            return await original(self)

    monkeypatch.setattr(detached.DetachedSessionJobs, "runtime_for_admission", allocate)
    lead = _Lead(calls(_start("start", "def main(args): return 42", background_after=30)), answer("Done"))
    install_model_providers(monkeypatch, {"default": lead})
    workdir = Path("/tmp")  # noqa: S108 - Only a working directory, not journal storage.
    async with HeadlessSession(
        _config("workflow"),
        agent="coder",
        storage=tmp_path / "storage",
        workdir=workdir,
    ) as session:
        assert (await session.send("Start without a temporary journal directory")).text == "Done"
        assert json.loads(_result(lead.requests[-1], "start"))["report"] == 42
        assert not list(tmp_path.rglob("jobs.sqlite3"))


async def test_request_start_does_not_clear_release_for_unstaged_steering(
    tmp_path: Path,
) -> None:
    """A note arriving between staging and request start still releases the next wait."""
    async with HeadlessSession(_config("workflow"), agent="coder", storage=tmp_path) as session:
        control = _turn_control(session, "late-steer")
        assert control.jobs is not None
        state = SimpleNamespace(record=None, messages=[], staged_message_ids=set())
        control.steering.enqueue_note("first", lambda _, text: text)
        await control.before_compaction(state)
        control.steering.enqueue_note("late", lambda _, text: text)
        control.jobs.release_for_steering()
        control.request_started()
        assert control.jobs.released.is_set()
        assert control.jobs.binding_released.is_set()
        assert control.steering.peek() == ("late",)
        await control.before_compaction(state)
        control.request_started()
        assert not control.jobs.released.is_set()
        assert not control.jobs.binding_released.is_set()


async def test_headless_job_host_preserves_application_wait_arguments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A headless lead with workflows does not parse or strip a native tool's own background_after."""
    lead = _Lead(
        calls(
            tool_call("echo_wait", "value", background_after=-2.5),
            tool_call("echo_wait", "null", background_after=None),
        ),
        answer("Done"),
    )
    install_model_providers(monkeypatch, {"default": lead})
    with registered_toolkit(APPLICATION_WAIT_TOOL, ApplicationWaitTools):
        async with HeadlessSession(
            _config("workflow", APPLICATION_WAIT_TOOL),
            agent="coder",
            storage=tmp_path,
        ) as session:
            assert (await session.send("Echo the app parameter")).text == "Done"
            assert _session_jobs(session).runtime is None
    assert _result(lead.requests[-1], "value") == "application wait: -2.5"
    assert _result(lead.requests[-1], "null") == "application wait: None"


@pytest.mark.parametrize("before_refusal", [False, True], ids=["reserve-failure", "before-refusal"])
async def test_prebinding_failure_preserves_full_masked_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    before_refusal: bool,
) -> None:
    """Only the journal summary is truncated, not the masked text at delivery or in the payload."""
    marker = "mrcli_" + "A" * 40
    detail = "Preflight rejected capability " + "x" * 530 + " "
    after_errors: list[str] = []

    async def reject(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError(detail + marker)

    @hook("tool:before_call")
    async def before(ctx: ToolBeforeCallContext) -> None:
        if ctx.tool_name == "workflow_write":
            ctx.decline(detail + marker)

    @hook("tool:after_call")
    async def after(ctx: ToolAfterCallContext) -> None:
        if ctx.tool_name == "workflow_write":
            after_errors.append(str(ctx.result if ctx.blocked else ctx.error))

    hooks = [before, after] if before_refusal else [after]
    if not before_refusal:
        monkeypatch.setattr(_headless_workflow, "reserve_workflow", reject)
    lead = _Lead(calls(_start("start", "def main(args): return 42", background_after=30)), answer("Done"))
    install_model_providers(monkeypatch, {"default": lead})
    async with HeadlessSession(_config("workflow"), agent="coder", storage=tmp_path, hooks=hooks) as session:
        assert (await session.send("Try the workflow")).text == "Done"
        runtime = _job_runtime(session)
        [job] = runtime.retained_jobs()
        text = _result(lead.requests[-1], "start")
        assert detail + REDACTED in text
        assert after_errors == [text]
        assert job.summary_truncated
        assert job.result == text[:500]
        assert job.has_result_payload
        assert (await read_result_payload(runtime, job)).value == text


async def test_before_workflow_hook_reports_the_original_error_when_no_masking_is_needed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The paired after hook keeps the original exception when its text is already safe."""
    failure = RuntimeError("Before hook failed")
    errors: list[BaseException | None] = []
    dispatch = tool_hooks.dispatch_external_tool_hooks

    async def reject(**kwargs: Any) -> str | None:  # noqa: ANN401 - Spy.
        if kwargs.get("before"):
            raise failure
        errors.append(kwargs.get("error"))
        return await dispatch(**kwargs)

    monkeypatch.setattr(workflow_start, "dispatch_external_tool_hooks", reject)
    lead = _Lead(calls(_start("start", "def main(args): return 42")), answer("Done"))
    install_model_providers(monkeypatch, {"default": lead})
    async with HeadlessSession(_config("workflow"), agent="coder", storage=tmp_path) as session:
        assert (await session.send("Try the workflow")).text == "Done"
    assert _result(lead.requests[-1], "start") == str(failure)
    assert errors == [failure]


async def test_resume_keeps_the_stored_title_behind_workflow_read_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A saved title appears only through the normal transformed workflow-read result, never the resume job."""
    marker = "mrwin_" + "B" * 30
    private_title = "Private title from a previous run"
    raw_title = f"{private_title} {marker}"
    redacted_tools: list[str] = []

    @hook("tool:result_transform")
    async def redact_title(ctx: ToolResultTransformContext) -> str | None:
        if ctx.tool_name not in {"workflow_read", "workflow_write"}:
            return None
        payload = json.loads(ctx.result)
        if not str(payload.get("title", "")).startswith(private_title):
            return None
        redacted_tools.append(ctx.tool_name)
        payload["title"] = "Title withheld"
        return json.dumps(payload)

    async def resume(request: ModelRequest) -> Sequence[ScriptStep]:
        run_id = json.loads(_result(request, "seed"))["run_id"]
        return calls(tool_call("workflow_write", "resume", action="resume", run_id=run_id))

    async def inspect_run(request: ModelRequest) -> Sequence[ScriptStep]:
        run_id = json.loads(_result(request, "resume"))["run_id"]
        return calls(tool_call("workflow_read", "read", action="get", run_id=run_id))

    seed = _start("seed", "def main(args): return 42", title=raw_title, background_after=30)
    lead = _Lead(calls(seed), resume, inspect_run, answer("Done"))
    install_model_providers(monkeypatch, {"default": lead})
    async with HeadlessSession(_config("workflow"), agent="coder", storage=tmp_path, hooks=[redact_title]) as session:
        assert (await session.send("Start, resume, and inspect the workflow")).text == "Done"
        request = lead.requests[-1]
        handle = json.loads(_result(request, "resume"))
        assert "title" not in handle
        assert json.loads(_result(request, "read"))["title"] == "Title withheld"
        assert redacted_tools == ["workflow_read"]
        runtime = _job_runtime(session)
        saved = await runtime._store.load_by_id(handle["job_id"])
        assert saved is not None
        assert json.loads(saved.job_json)["adapter"]["title"] is None
        assert private_title not in saved.job_json
        assert marker not in saved.job_json


async def _send_and_read_cancelled_job(
    session: HeadlessSession,
    cancel: str,
    interruptible: asyncio.Event,
    interrupted: asyncio.Event,
) -> None:
    if cancel == "interrupt":
        sending = asyncio.create_task(session.send("Start and interrupt the workflow"))
        try:
            await interruptible.wait()
            assert get_detached_requester_context() is None
            with bind_llm_request_log_context(correlation_id="other-task"):
                assert session.interrupt()
        finally:
            interrupted.set()
            await sending
    else:
        result = await session.send("Start and cancel the workflow")
        assert result.text == ("Draining" if cancel == "drain" else "Done")
    if cancel in {"drain", "interrupt"}:
        assert (await session.send("Read the cancelled job")).text == "Done"


@pytest.mark.parametrize(
    ("cancel", "delivery"),
    [("job", "wait"), ("workflow", "collect"), ("drain", "collect"), ("interrupt", "collect")],
)
async def test_bound_cancellation_delivers_checked_workflow_envelope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cancel: str,
    delivery: str,
) -> None:
    """A cancelled workflow keeps its settled nodes and passes through the originating tool's hook."""
    running, interruptible, interrupted = asyncio.Event(), asyncio.Event(), asyncio.Event()
    checked: list[dict[str, object]] = []
    before_calls: list[ToolBeforeCallContext] = []
    transform_ids: list[str] = []
    handle: dict[str, str] = {}
    source = """\
from mindroom.workflow import agent

def main(args):
    agent("First", model="worker")
    return agent("Second", model="worker")
"""

    async def block() -> None:
        running.set()
        await _never()

    async def cancel_work(request: ModelRequest) -> Sequence[ScriptStep]:
        handle.update(json.loads(_result(request, "start")))
        await running.wait()
        if cancel == "workflow":
            return calls(tool_call("workflow_write", "cancel", action="cancel", run_id=handle["run_id"]))
        if cancel == "job":
            return calls(_job("cancel", "cancel", job_id=handle["job_id"]))
        if cancel == "interrupt":
            interruptible.set()
            return [Await(interrupted.wait), *answer("Interrupted")]
        return answer("Draining")

    async def receive(_request: ModelRequest) -> Sequence[ScriptStep]:
        target = {"job_id": handle["job_id"]} if delivery == "wait" else {}
        return calls(_job(delivery, delivery, **target))

    @hook("tool:before_call")
    async def record_before(ctx: ToolBeforeCallContext) -> None:
        before_calls.append(ctx)

    @hook("tool:result_transform")
    async def check_cancelled(ctx: ToolResultTransformContext) -> str | None:
        if ctx.tool_name == "workflow_write" and ctx.arguments["action"] == "start":
            transform_ids.append(ctx.correlation_id)
            report = json.loads(ctx.result)
            report["error"] = "Cancelled report checked by workflow policy"
            checked.append(report)
            return json.dumps(report)
        return None

    lead = _Lead(calls(_start("start", source)), cancel_work, receive, answer("Done"))
    worker = ScriptedModel([answer("First node done"), [Await(block)]])
    install_model_providers(monkeypatch, {"default": lead, "worker": worker})
    hooks = [record_before, check_cancelled]
    async with HeadlessSession(_workers("worker"), agent="coder", storage=tmp_path, hooks=hooks) as session:
        await _send_and_read_cancelled_job(session, cancel, interruptible, interrupted)
        text = _result(lead.requests[-1], delivery)
        assert text.lstrip().startswith("{") or "\n{" in text, text
        report = json.loads(text.split("\n", 1)[1] if delivery == "collect" else text)
        runtime = _job_runtime(session)
        [job] = runtime.retained_jobs()
        assert (await read_result_payload(runtime, job)).value == json.dumps(report)
    assert checked == [report]
    [originating_id] = [
        ctx.correlation_id
        for ctx in before_calls
        if ctx.tool_name == "workflow_write" and ctx.arguments["action"] == "start"
    ]
    assert originating_id
    assert originating_id != "other-task"
    assert not originating_id.startswith("tool-hook:")
    assert transform_ids == [originating_id]
    assert report["run_id"] == handle["run_id"]
    assert report["status"] == report["runtime"]["status"] == "cancelled"
    assert report["node_count"] >= 1
    assert any(node["status"] == "completed" for node in report["nodes"])
    assert report["error"] == "Cancelled report checked by workflow policy"


async def test_prebinding_cancellation_delivers_generic_outcome(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A provisional job has no run result to deliver if cancelled before binding."""
    entered = asyncio.Event()
    job_id = ""

    @hook("tool:before_call")
    async def block(ctx: ToolBeforeCallContext) -> None:
        if ctx.tool_name == "workflow_write":
            entered.set()
            await _never()

    async def cancel(request: ModelRequest) -> Sequence[ScriptStep]:
        nonlocal job_id
        handle = json.loads(_result(request, "start"))
        assert "run_id" not in handle
        job_id = handle["job_id"]
        await entered.wait()
        return calls(_job("cancel", "cancel", job_id=job_id))

    async def receive(_request: ModelRequest) -> Sequence[ScriptStep]:
        return calls(_job("wait", "wait", job_id=job_id))

    start = _start("start", "def main(args): return 42", background_after=0.05)
    lead = _Lead(calls(start), cancel, receive, answer("Done"))
    install_model_providers(monkeypatch, {"default": lead})
    async with HeadlessSession(_config("workflow"), agent="coder", storage=tmp_path, hooks=[block]) as session:
        assert (await session.send("Cancel the job during setup")).text == "Done"
        [job] = _job_runtime(session).retained_jobs()
        assert not job.has_result_payload
    assert _result(lead.requests[-1], "wait").startswith("This call was cancelled before it returned a result.")


@pytest.mark.parametrize(
    ("phase", "status", "expected"),
    [
        pytest.param("after", "completed", "Report withheld by policy", id="after-check"),
        pytest.param("transform", "cancelled", "This call was cancelled before it returned a result.", id="mid-check"),
    ],
)
async def test_cancellation_does_not_recheck_a_workflow_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    status: str,
    expected: str,
) -> None:
    """Keep the first checked result, or deliver nothing from a check that did not finish."""
    paused = asyncio.Event()
    raw_report = "Private workflow report"
    checked: list[str] = []

    @hook("tool:result_transform")
    async def redact(ctx: ToolResultTransformContext) -> str | None:
        if ctx.tool_name != "workflow_write":
            return None
        checked.append(ctx.result)
        if len(checked) > 1:
            return None  # Retrying this hook would let the raw report through.
        if phase == "transform":
            paused.set()
            await _never()
        return "Report withheld by policy"

    @hook("tool:after_call")
    async def after(ctx: ToolAfterCallContext) -> None:
        if ctx.tool_name == "workflow_write" and phase == "after":
            paused.set()
            await _never()

    async def cancel(request: ModelRequest) -> Sequence[ScriptStep]:
        await paused.wait()
        return calls(_job("cancel", "cancel", job_id=json.loads(_result(request, "start"))["job_id"]))

    async def receive(request: ModelRequest) -> Sequence[ScriptStep]:
        return calls(_job("wait", "wait", job_id=json.loads(_result(request, "start"))["job_id"]))

    lead = _Lead(calls(_start("start", f"def main(args): return {raw_report!r}")), cancel, receive, answer("Done"))
    install_model_providers(monkeypatch, {"default": lead})
    async with HeadlessSession(_config("workflow"), agent="coder", storage=tmp_path, hooks=[redact, after]) as session:
        assert (await session.send("Cancel the reporting workflow")).text == "Done"
        [job] = _job_runtime(session).retained_jobs()
    delivered = _result(lead.requests[-1], "wait")
    assert delivered.startswith(expected), delivered
    assert raw_report not in delivered
    assert job.status == status
    [original] = checked
    assert json.loads(original)["report"] == raw_report


async def test_workflow_cancel_drains_a_terminal_runs_live_result_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel by run ID drains the owning job even after the durable run finishes."""
    checking, drained = asyncio.Event(), asyncio.Event()
    handle: dict[str, str] = {}

    @hook("tool:result_transform")
    async def pause(ctx: ToolResultTransformContext) -> None:
        if ctx.tool_name == "workflow_write" and ctx.arguments["action"] == "start":
            assert json.loads(ctx.result)["status"] == "completed"
            checking.set()
            try:
                await _never()
            finally:
                drained.set()

    async def cancel(request: ModelRequest) -> Sequence[ScriptStep]:
        handle.update(json.loads(_result(request, "start")))
        await checking.wait()
        return calls(tool_call("workflow_write", "cancel", action="cancel", run_id=handle["run_id"]))

    async def cancel_again(request: ModelRequest) -> Sequence[ScriptStep]:
        [listed] = json.loads(_result(request, "list"))
        assert (listed["job_id"], listed["status"]) == (handle["job_id"], "cancelled")
        assert drained.is_set()
        return calls(tool_call("workflow_write", "cancel-again", action="cancel", run_id=handle["run_id"]))

    lead = _Lead(
        calls(_start("start", "def main(args): return 42")),
        cancel,
        calls(_job("list", "list")),
        cancel_again,
        answer("Done"),
    )
    install_model_providers(monkeypatch, {"default": lead})
    async with HeadlessSession(_config("workflow"), agent="coder", storage=tmp_path, hooks=[pause]) as session:
        assert (await session.send("Cancel the workflow by run ID twice")).text == "Done"
    for call_id in ("cancel", "cancel-again"):
        assert json.loads(_result(lead.requests[-1], call_id)) == {"run_id": handle["run_id"], "status": "completed"}


async def test_cancellation_drains_the_script_when_workflow_store_is_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loss of the workflow store must not leave the script alive or report an ordinary cancellation."""
    sockets = record_listener_sockets(monkeypatch)
    marker = tmp_path / "ready.json"
    secret = "mrcli_" + "A" * 40
    error = OSError(f"Workflow store is unavailable: {secret}")
    after_calls: list[ToolAfterCallContext] = []
    launched: asyncio.Future[WorkflowEngine] = asyncio.get_running_loop().create_future()
    cancel_workflow, reconcile = WorkflowEngine.cancel, _headless_workflow._reconcile

    async def observe_launch(engine: WorkflowEngine, run: WorkflowRun) -> WorkflowRun:
        launched.set_result(engine)
        return await reconcile(engine, run)

    def unavailable(_run_id: str) -> WorkflowRun:
        raise error

    async def cancel_without_store(engine: WorkflowEngine, run_id: str, **kwargs: Any) -> WorkflowRun:  # noqa: ANN401
        with monkeypatch.context() as outage:
            outage.setattr(engine.store, "get_run", unavailable)
            return await cancel_workflow(engine, run_id, **kwargs)

    monkeypatch.setattr(_headless_workflow, "_reconcile", observe_launch)
    monkeypatch.setattr(WorkflowEngine, "cancel", cancel_without_store)

    @hook("tool:after_call")
    async def after(ctx: ToolAfterCallContext) -> None:
        after_calls.append(ctx)

    async def cancel(request: ModelRequest) -> Sequence[ScriptStep]:
        await asyncio.shield(launched)
        await _wait_for_file(marker)
        return calls(_job("cancel", "cancel", job_id=json.loads(_result(request, "start"))["job_id"]))

    async def receive(request: ModelRequest) -> Sequence[ScriptStep]:
        return calls(_job("wait", "wait", job_id=json.loads(_result(request, "start"))["job_id"]))

    source = _READY_SOURCE + "import time\ndef main(args):\n    ready(args['path'])\n    time.sleep(60)\n"
    lead = _Lead(calls(_start("start", source, args={"path": str(marker)})), cancel, receive, answer("Done"))
    install_model_providers(monkeypatch, {"default": lead})
    async with HeadlessSession(_config("workflow"), agent="coder", storage=tmp_path, hooks=[after]) as session:
        try:
            assert (await session.send("Cancel the running workflow")).text == "Done"
            [job] = _job_runtime(session).retained_jobs()
            ready = json.loads(marker.read_text())
            attempt = launched.result().scripts.store.get_run(ready["attempt"])
            assert (job.status, attempt.state) == ("failed", ScriptRunState.CANCELLED)
            assert attempt.cancellation_reason == "Headless workflow caller stopped."
            await _assert_workflow_teardown(ready, sockets)
        finally:
            if launched.done():
                engine = launched.result()
                for run_id in tuple(engine.launched):
                    # Also clean up the leaked script when this regression fails.
                    if engine.scripts.store.get_run(run_id).state is not ScriptRunState.CANCELLED:
                        await engine.scripts.revoke(run_id, reason="Regression test cleanup")
                        await engine.scripts.reconcile_durable(run_id=run_id)
    masked = f"Workflow store is unavailable: {REDACTED}"
    assert _result(lead.requests[-1], "wait") == masked
    assert [str(ctx.error) for ctx in after_calls if ctx.tool_name == "workflow_write"] == [masked]


_BUDGETED_WORKFLOW = """\
from mindroom.workflow import agent

def main(args):
    agent("First", model="worker")
    return agent("Second", model="worker")
"""


@pytest.mark.parametrize("mode", ["answer", "capped-postgres", "cancel"])
async def test_send_persists_workflow_cost_received_during_drain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    mode: str,
) -> None:
    """A workflow's first node incurs cost, but its second is live when the lead ends the send."""
    second_started, lead_waiting = asyncio.Event(), asyncio.Event()
    config = _workers("worker")
    if mode != "cancel":
        config["models"]["worker"] = priced_model("worker")
    if mode == "capped-postgres":
        target = postgres_schema_target(request.getfixturevalue("postgres_journal_url"), prefix="headless_drain")
        monkeypatch.setenv("MINDROOM_DATABASE_URL", target.database_url)
        config["session_storage"] = {"backend": "postgres", "postgres_schema": target.schema}

    async def second_node() -> None:
        second_started.set()
        await _never()

    async def end_lead(_request: ModelRequest) -> Sequence[ScriptStep]:
        await second_started.wait()
        lead_waiting.set()
        return [Await(_never)] if mode == "cancel" else answer("Done")

    lead = _Lead(calls(_start("start", _BUDGETED_WORKFLOW)), end_lead)
    worker = ScriptedModel(
        [answer("First node done", usage(100_000, 0)), [Await(second_node)]],
        identity=ModelIdentity(id="worker", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"default": lead, "worker": worker})
    async with HeadlessSession(config, agent="coder", storage=tmp_path) as session:
        if mode == "cancel":
            async with asyncio.TaskGroup() as tasks:
                sending = tasks.create_task(session.send("Start the workflow"))
                await asyncio.wait_for(lead_waiting.wait(), timeout=15)
                sending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await sending
        else:
            result = await session.send("Start the workflow", max_cost_usd=1 if mode == "capped-postgres" else None)
            assert result.text == "Done"
            assert result.run_metadata[AI_RUN_METADATA_KEY]["cost"]["workflows_usd"] == "0.1"
            if mode == "capped-postgres":
                assert result.run_metadata["run_cost_budget"]["child_spend_usd"] == pytest.approx(0.1)
        opened = session._open
        assert opened is not None
        with closing(
            create_scope_session_storage(
                scope=HistoryScope(kind="agent", scope_id="coder"),
                config=opened.authority.config,
                runtime_paths=opened.authority.runtime_paths,
                execution_identity=opened.identity,
            ),
        ) as store:
            [saved] = store.list_runs(session.session_id)

    workflow_id = json.loads(_result(lead.requests[-1], "start"))["run_id"]
    if mode == "cancel":
        assert is_interrupted_replay_run(saved)
        receipts = received_delegation_ids(saved.metadata)
    else:
        assert saved.status is RunStatus.completed
        assert saved.run_id == result.run_metadata[AI_RUN_METADATA_KEY]["run_id"]
        receipts = stored_receipts(saved.metadata)
        assert list(receipts.values()) == [pytest.approx(0.1)]
    assert len(receipts) == 1
    assert next(iter(receipts)).startswith(f"workflow:{workflow_id}:")


_LIVE_HEADROOM_FIELDS = {
    "run_cap_usd",
    "run_remaining_usd",
    "child_remaining_usd",
    "can_admit_children",
    "child_spend_usd",
}


def _budgeted_workflow_fixture() -> tuple[dict[str, Any], ScriptedModel]:
    config = _config("workflow")
    config["models"]["worker"] = priced_model("worker")
    worker = ScriptedModel(
        [answer("Finding", usage(100_000, 0))],
        identity=ModelIdentity(id="worker", provider="OpenAI"),
    )
    return config, worker


def _budget_result_hooks(policy: str, checked_stops: list[dict[str, object]]) -> list[HookCallback]:
    @hook("tool:result_transform", agents=["other"] if policy == "ineligible" else None)
    async def redact(ctx: ToolResultTransformContext) -> str | None:
        if ctx.tool_name != "workflow_write":
            return None
        report = json.loads(ctx.result)
        checked_stops.append(dict(report["budget_stopped"]))
        if policy == "inspect-only":
            return None
        if policy == "redact-headroom":
            report["budget_stopped"].pop("run_cap_usd", None)
            report["budget_stopped"].pop("run_remaining_usd", None)
        elif policy == "report-only":
            report["report"] = "Report withheld"
        else:
            report["budget_stopped"] = {"redacted": True}
        if policy == "redacted-and-saved":
            report["report"] = "x" * 1100  # Keep the redacted result above the auto-save threshold.
        return json.dumps(report)

    return [] if policy == "no-hook" else [redact]


def _assert_budget_stop_delivery(
    payload: ToolResultPayload,
    report: dict[str, Any],
    raw_stop: dict[str, object],
    result_policy: str,
) -> None:
    persisted = json.loads(payload.value)
    stop = report["budget_stopped"]
    assert persisted | {"budget_stopped": stop} == report
    assert report["status"] == report["runtime"]["status"] == "interrupted"
    assert report["node_count"] >= 1
    assert raw_stop["limiting_scope"] == "explicit_cap"
    assert raw_stop["binding_spend_usd"] == pytest.approx(0.1)
    assert _LIVE_HEADROOM_FIELDS.isdisjoint(raw_stop)
    project = result_policy == "no-hook"
    if project:
        assert persisted["budget_stopped"] == raw_stop
        assert stop["child_spend_usd"] == pytest.approx(0.1)
        assert stop["run_remaining_usd"] == pytest.approx(0.9)
    else:
        assert _LIVE_HEADROOM_FIELDS.isdisjoint(stop), stop
        expected = {"redacted": True} if result_policy.startswith("redacted") else raw_stop
        assert stop == persisted["budget_stopped"] == expected
    assert payload.project_workflow_budget_stop is project


@pytest.mark.parametrize(
    "result_policy",
    ["no-hook", "inspect-only", "redact-headroom", "redacted", "redacted-and-saved"],
)
@pytest.mark.parametrize("delivery", ["inline", "wait", "collect"])
async def test_managed_workflow_budget_stop_and_receipt_match_each_delivery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    delivery: str,
    result_policy: str,
) -> None:
    """Every path projects headroom only without a result check, and charges workflow spend once."""
    config, worker = _budgeted_workflow_fixture()
    auto_save = result_policy == "redacted-and-saved"
    if auto_save:
        config["defaults"]["tool_output_auto_save_threshold_bytes"] = 1024
    checked_stops: list[dict[str, object]] = []
    finished = asyncio.Event()
    _watch_endings(monkeypatch, {"Budgeted": finished})

    async def receive(request: ModelRequest) -> Sequence[ScriptStep]:
        if delivery == "wait":
            handle = json.loads(_result(request, "start"))
            return calls(_job("wait", "wait", job_id=handle["job_id"]))
        await finished.wait()
        return calls(_job("collect", "collect"))

    start = _start(
        "start",
        _BUDGETED_WORKFLOW,
        title="Budgeted",
        background_after=30 if delivery == "inline" else 0,
        max_cost_usd=0.1,
    )
    steps = [answer("Done")] if delivery == "inline" else [receive, answer("Done")]
    lead = _Lead(calls(start), *steps)
    install_model_providers(monkeypatch, {"default": lead, "worker": worker})
    async with HeadlessSession(
        config,
        agent="coder",
        storage=tmp_path,
        workdir=tmp_path,
        max_cost_usd=1,
        hooks=_budget_result_hooks(result_policy, checked_stops),
    ) as session:
        result = await session.send("Run a bounded workflow")
        assert result.text == "Done"
        [job] = _job_runtime(session).retained_jobs()
        payload = await read_result_payload(_job_runtime(session), job)
    assert len(worker.requests) == 1
    text = _result(lead.requests[-1], "start" if delivery == "inline" else delivery)
    if auto_save:
        receipt = literal_eval(text)["mindroom_tool_output"]
        assert receipt["status"] == "saved_to_file"
        text = Path(receipt["path"]).read_text()
    report = json.loads(text.split("\n", 1)[1] if delivery == "collect" else text)
    assert len(checked_stops) == (0 if result_policy == "no-hook" else 1)
    raw_stop = checked_stops[0] if checked_stops else json.loads(payload.value)["budget_stopped"]
    _assert_budget_stop_delivery(payload, report, raw_stop, result_policy)
    assert result.run_metadata["run_cost_budget"]["child_spend_usd"] == pytest.approx(0.1)
    assert float(result.run_metadata[AI_RUN_METADATA_KEY]["cost"]["workflows_usd"]) == pytest.approx(0.1)


@pytest.mark.parametrize("receiving_cap", [0.2, None], ids=["tighter", "uncapped"])
@pytest.mark.parametrize("delivery", ["wait", "collect"])
@pytest.mark.parametrize("policy", ["no-hook", "ineligible", "report-only", "redact-headroom", "redact-stop"])
async def test_later_send_projects_workflow_stop_against_its_own_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    receiving_cap: float | None,
    delivery: str,
    policy: str,
) -> None:
    """Only without an eligible hook can a later send project its own headroom onto historical binding facts."""
    config, worker = _budgeted_workflow_fixture()
    finished = asyncio.Event()
    _watch_endings(monkeypatch, {"Budgeted": finished})
    handle: dict[str, str] = {}
    checked_stops: list[dict[str, object]] = []

    async def leave_uncollected(request: ModelRequest) -> Sequence[ScriptStep]:
        handle.update(json.loads(_result(request, "start")))
        await finished.wait()
        return answer("Left for later")

    async def receive(_request: ModelRequest) -> Sequence[ScriptStep]:
        target = {"job_id": handle["job_id"]} if delivery == "wait" else {}
        return calls(_job(delivery, delivery, **target))

    start = _start("start", _BUDGETED_WORKFLOW, title="Budgeted", max_cost_usd=0.1)
    lead = _Lead(calls(start), leave_uncollected, receive, answer("Done"))
    install_model_providers(monkeypatch, {"default": lead, "worker": worker})
    hooks = _budget_result_hooks(policy, checked_stops)
    async with HeadlessSession(config, agent="coder", storage=tmp_path, hooks=hooks) as session:
        first = await session.send("Run a bounded workflow", max_cost_usd=1)
        assert first.text == "Left for later"
        assert first.run_metadata["run_cost_budget"]["child_spend_usd"] == pytest.approx(0.1)
        assert (await session.send("Read the workflow", max_cost_usd=receiving_cap)).text == "Done"
    text = _result(lead.requests[-1], delivery)
    report = json.loads(text.split("\n", 1)[1] if delivery == "collect" else text)
    assert report["run_id"] == handle["run_id"]
    assert report["status"] == "interrupted"
    project = policy in {"no-hook", "ineligible"}
    assert len(checked_stops) == (0 if project else 1)
    if policy == "report-only":
        assert report["report"] == "Report withheld"
    stop = report["budget_stopped"]
    if policy == "redact-stop":
        assert stop == {"redacted": True}
        return
    assert stop["binding_cap_usd"] == pytest.approx(0.1)
    if not project:
        assert _LIVE_HEADROOM_FIELDS.isdisjoint(stop), stop
        assert stop == checked_stops[0]
    elif receiving_cap is None:
        assert "run_cap_usd" not in stop
        assert stop["child_remaining_usd"] is None
    else:
        assert stop["run_cap_usd"] == pytest.approx(receiving_cap)
        assert stop["run_remaining_usd"] == pytest.approx(receiving_cap)
        assert stop["child_spend_usd"] == pytest.approx(0)


async def test_detached_inline_autosave_preserves_the_retained_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fast path saves large output once, without saving the receipt in place of the job report."""
    config = _config("workflow")
    config["defaults"]["tool_output_auto_save_threshold_bytes"] = 1024
    report = "x" * 1030
    lead = _Lead(calls(_start("start", f"def main(args): return {report!r}", background_after=30)), answer("Done"))
    install_model_providers(monkeypatch, {"default": lead})
    async with HeadlessSession(config, agent="coder", storage=tmp_path, workdir=tmp_path) as session:
        assert (await session.send("Generate the report")).text == "Done"
        runtime = _job_runtime(session)
        [job] = runtime.retained_jobs()
        receipt = literal_eval(_result(lead.requests[-1], "start"))["mindroom_tool_output"]
        assert receipt["status"] == "saved_to_file"
        path = Path(receipt["path"])
        assert json.loads(path.read_text())["report"] == report
        [saved] = await runtime._store.load_all()
        assert "saved_to_file" not in saved.job_json
        assert json.loads((await read_result_payload(runtime, job)).value)["report"] == report


def _fail_output_writes(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Fail underneath the publisher so its real error-receipt path runs."""
    attempts: list[bool] = []

    def reject_write(*_args: object, auto_save: bool = False, **_kwargs: object) -> None:
        attempts.append(auto_save)
        msg = "Output directory is not writable"
        raise PermissionError(msg)

    monkeypatch.setattr(output_files, "_write_atomic", reject_write)
    return attempts


async def test_failed_detached_inline_autosave_delivers_the_full_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fast path still delivers and consumes the report if implicit publication fails."""
    config = _config("workflow")
    config["defaults"]["tool_output_auto_save_threshold_bytes"] = 1024
    report = "Report: " + "x" * 1030
    writes = _fail_output_writes(monkeypatch)
    lead = _Lead(calls(_start("start", f"def main(args): return {report!r}", background_after=30)), answer("Done"))
    install_model_providers(monkeypatch, {"default": lead})
    async with HeadlessSession(config, agent="coder", storage=tmp_path, workdir=tmp_path) as session:
        assert (await session.send("Generate the report")).text == "Done"
        [job] = _job_runtime(session).retained_jobs()
        assert job.consumed
        assert job.returned_inline
    assert writes == [True]
    assert json.loads(_result(lead.requests[-1], "start"))["report"] == report


async def test_failed_detached_collect_redirect_leaves_report_collectible_inline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit error releases the claim; a retry delivers even if implicit publication also fails."""
    config = _config("workflow")
    config["defaults"]["tool_output_auto_save_threshold_bytes"] = 1024
    report = "Report: " + "x" * 1030
    ended = asyncio.Event()
    _watch_endings(monkeypatch, {"report": ended})
    writes = _fail_output_writes(monkeypatch)

    async def redirect(_request: ModelRequest) -> Sequence[ScriptStep]:
        await ended.wait()
        return calls(_job("redirect", "collect", mindroom_output_path="report.txt"))

    lead = _Lead(
        calls(_start("start", f"def main(args): return {report!r}", title="report")),
        redirect,
        calls(_job("collect", "collect")),
        calls(_job("again", "collect")),
        answer("Done"),
    )
    install_model_providers(monkeypatch, {"default": lead})
    async with HeadlessSession(config, agent="coder", storage=tmp_path, workdir=tmp_path) as session:
        assert (await session.send("Generate and collect the report")).text == "Done"
    request = lead.requests[-1]
    assert writes == [False, True]
    receipt = literal_eval(_result(request, "redirect"))["mindroom_tool_output"]
    assert receipt["status"] == "error"
    assert report in _result(request, "collect")
    assert _result(request, "again") == "No ended background jobs."
