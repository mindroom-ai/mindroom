"""Headless job ownership through real model calls, journals, and supervised workflows."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from contextlib import AsyncExitStack, closing
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from mindroom import agents, headless
from mindroom.event_journal.store import EventJournalStore, ToolJobStore
from mindroom.headless import HeadlessSession
from mindroom.shell.supervisor import background_script_supervision_supported
from mindroom.tool_jobs import execution
from mindroom.tool_jobs.detached import DetachedJobTurn
from mindroom.tool_jobs.instances import (
    get_background_runtime,
    get_execution_authorizer,
    pin_background_tool_jobs,
    release_background_tool_jobs,
)
from mindroom.tool_jobs.resources import ExecutionResources
from mindroom.tool_jobs.runtime import DETACHED_WORKFLOW_ADMISSION, ToolJobRuntime
from mindroom.tool_system import output_files
from mindroom.tool_system.context_scope import get_detached_requester_context, get_tool_runtime_context
from mindroom.tool_system.tool_function import ToolGate
from mindroom.workflow_runs.engine import WorkflowEngine
from mindroom.workflow_runs.models import WorkflowRunState
from mindroom.workflow_runs.store import WorkflowRunStore
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.listener_helpers import record_listener_sockets
from tests.support.turn_mocks import install_model_providers
from tests.test_headless_mcp_minimal import _config
from tests.test_headless_workflow import _READY_SOURCE, _assert_stopped, _assert_workflow_teardown

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    from mindroom.llm.provider import ModelRequest, StreamEvent
    from mindroom.tool_jobs.resources import ExecutionResourceReference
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
        assert (revision := first["progress_revision"]) > 0
        assert not gates["slow"].is_set()
        return calls(tool_call("calculate", "independent", expression="2+2"))

    async def poll(request: ModelRequest) -> Sequence[ScriptStep]:
        assert "4" in _result(request, "independent")
        return calls(_job("poll", "wait", job_id=job_id, after_revision=revision, wait_timeout=0.05))

    async def more_progress(request: ModelRequest) -> Sequence[ScriptStep]:
        assert json.loads(_result(request, "poll"))["wake_reason"] == "timeout"
        gates["second"].set()
        gates["third"].set()
        await progress_ready.wait()
        return calls(_job("more", "wait", job_id=job_id, after_revision=revision))

    async def bad_cursors(request: ModelRequest) -> Sequence[ScriptStep]:
        handle = json.loads(_result(request, "more"))
        assert handle["progress_revision"] >= revision + 2
        assert handle["wake_reason"] == "progress"
        return calls(
            *(
                _job(key, "wait", job_id=job_id, after_revision=value, wait_timeout=0)
                for key, value in {"bool": True, "float": 1.5, "text": "0", "negative": -1, "ahead": 100}.items()
            ),
            _job("not-wait", "list", after_revision=0),
        )

    async def receive(request: ModelRequest) -> Sequence[ScriptStep]:
        for key in ("bool", "float", "text", "negative", "ahead", "not-wait"):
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
        bad_cursors,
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


@pytest.mark.parametrize("stop", ["workflow", "job", "final", "steer", "interrupt", "close"])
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
        if kwargs.get("reserve_endings") is not None:
            waiting.set()
        return await original_wait(self, job_id, **kwargs)

    monkeypatch.setattr(ToolJobRuntime, "wait", wait)

    async def blocked() -> None:
        running.set()
        await asyncio.Future()

    async def next_action(request: ModelRequest) -> Sequence[ScriptStep]:
        handle.update(json.loads(_result(request, "start")))
        await running.wait()
        if stop == "workflow":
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
            assert json.loads(_result(request, "cancel"))["status"] == "cancelled"
            await _assert_workflow_teardown(json.loads(marker.read_text()), sockets)
        assert not _notice(request)
        return answer("Done")

    lead = _Lead(calls(_start("start", source, args={"path": str(marker)})), next_action, confirm)
    install_model_providers(monkeypatch, {"default": lead, "worker": ScriptedModel([[Await(blocked)]])})
    async with HeadlessSession(_workers("worker"), agent="coder", storage=tmp_path) as session:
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
        await _assert_workflow_teardown(json.loads(marker.read_text()), sockets)
        assert _assert_stopped(tmp_path, json.loads(marker.read_text())["attempt"]) is WorkflowRunState.CANCELLED
        assert not list((tmp_path / "control_state" / "workflow_runs" / "locks").iterdir())
        assert not any(t.get_name().startswith(("tool-job:", "tool-job-cancel:")) for t in asyncio.all_tasks())
        if stop != "close":
            lead.steps[:] = [calls(_job("list", "list")), answer("Later")]
            assert (await session.send("List jobs")).text == "Later"
            [listed] = json.loads(_result(lead.requests[-1], "list"))
            assert (listed["job_id"], listed["status"]) == (handle["job_id"], "cancelled")
            assert bool(_notice(lead.requests[-2])) is (stop in ("interrupt", "final", "steer"))


@pytest.mark.parametrize("redirect_error", [False, True])
async def test_wait_reports_a_sibling_once_or_releases_its_notice_on_redirect_error(  # noqa: C901
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    redirect_error: bool,
) -> None:
    """Only a finalized sibling wake acknowledges the notice; collection also consumes the result."""
    release = asyncio.Event()
    ids: dict[str, str] = {}
    original_wait = ToolJobRuntime.wait

    async def wait(self: ToolJobRuntime, job_id: str, **kwargs: Any) -> object:  # noqa: ANN401 - Spy.
        if kwargs.get("reserve_endings") is not None and job_id == ids["a"]:
            release.set()
        return await original_wait(self, job_id, **kwargs)

    def reject_write(*_args: object, **_kwargs: object) -> None:
        msg = "Injected redirect failure"
        raise OSError(msg)

    monkeypatch.setattr(ToolJobRuntime, "wait", wait)
    if redirect_error:
        monkeypatch.setattr(output_files, "publish_output_stream", reject_write)

    async def never() -> None:
        await asyncio.Future()

    async def wait_a(request: ModelRequest) -> Sequence[ScriptStep]:
        ids.update({key: json.loads(_result(request, key))["job_id"] for key in ("a", "b")})
        out = {"mindroom_output_path": "report.txt"} if redirect_error else {}
        return calls(_job("wait-a", "wait", job_id=ids["a"], **out))

    async def collect(request: ModelRequest) -> Sequence[ScriptStep]:
        text = _result(request, "wait-a")
        if redirect_error:
            assert "Injected redirect failure" in text
            [notice] = _notice(request)
            assert ids["b"] in notice
            return calls(_job("failed-claim", "wait", job_id=ids["b"], mindroom_output_path="report.txt"))
        assert json.loads(text)["ended_jobs"] == [{"job_id": ids["b"], "status": "completed"}]
        assert json.loads(text)["wake_reason"] == "jobs_ended"
        assert not _notice(request)
        return calls(_job("collect", "collect"))

    async def retry_claim(request: ModelRequest) -> Sequence[ScriptStep]:
        assert "Injected redirect failure" in _result(request, "failed-claim")
        assert not _notice(request)
        return calls(_job("collect", "collect"))

    async def collect_again(request: ModelRequest) -> Sequence[ScriptStep]:
        assert "sibling report" in _result(request, "collect")
        assert not _notice(request)
        return calls(_job("again", "collect"))

    source = "from mindroom.workflow import agent\ndef main(args): return agent('Work', model=args['model'])"
    lead = _Lead(
        calls(_start("a", source, args={"model": "blocker"}), _start("b", source, args={"model": "sibling"})),
        wait_a,
        collect,
        *((retry_claim,) if redirect_error else ()),
        collect_again,
        answer("Done"),
    )
    install_model_providers(
        monkeypatch,
        {
            "default": lead,
            "blocker": ScriptedModel([[Await(never)]]),
            "sibling": ScriptedModel([[Await(release.wait), *answer("sibling report")]]),
        },
    )
    async with HeadlessSession(_workers("blocker", "sibling"), agent="coder", storage=tmp_path) as session:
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
    journal_paths: list[Path] = []
    original_open, original_binding = EventJournalStore.open_sqlite, ToolJobRuntime.wait_for_workflow_binding
    _watch_endings(monkeypatch, ready)

    def open_journal(path: Path) -> EventJournalStore:
        if path.name == "jobs.sqlite3":
            journal_paths.append(path)
        return original_open(path)

    async def wait_until_finished(self: ToolJobRuntime, job_id: str) -> BackgroundJob:
        bound = await original_binding(self, job_id)
        await ready[bound.adapter["title"]].wait()
        return await original_binding(self, job_id)

    monkeypatch.setattr(EventJournalStore, "open_sqlite", open_journal)
    monkeypatch.setattr(ToolJobRuntime, "wait_for_workflow_binding", wait_until_finished)
    source = "def main(args): return 'retained'"
    lead = _Lead(calls(_start("first", source, title="first"), _start("second", source, title="second")))
    install_model_providers(monkeypatch, {"default": lead})
    async with AsyncExitStack() as stack:
        first = await stack.enter_async_context(HeadlessSession(config, agent="coder", storage=tmp_path))
        other = await stack.enter_async_context(HeadlessSession(config, agent="coder", storage=tmp_path))
        assert len(journal_paths) == 2
        assert journal_paths[0].parent != journal_paths[1].parent
        assert all(path.is_file() and not path.is_relative_to(tmp_path) for path in journal_paths)
        result = await first.send("Start 2 workflows", max_model_calls=1)
        assert result.model_calls == 1
        assert len(lead.requests) == 1
        assert first._open is not None
        assert first._open.jobs is not None
        session_jobs = first._open.jobs
        jobs = await session_jobs.runtime.ended_for_owner(session_jobs.lead)
        assert len(jobs) == 2
        assert {job.status for job in jobs} == {"completed"}
        assert not session_jobs.noticed

        # Directly exercise the skipped-request path too, even when the cap avoids staging entirely.
        control = headless._TurnControl(asyncio.current_task(), first._open.authority.config)
        control.jobs = DetachedJobTurn(session_jobs, "skipped")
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
        saved_id = first.session_id
    assert all(not path.parent.exists() for path in journal_paths)
    lead.steps.extend([calls(_job("reopened", "list")), answer("Reopened")])
    async with HeadlessSession(config, agent="coder", storage=tmp_path, session_id=saved_id) as reopened:
        assert (await reopened.send("Check new journal")).text == "Reopened"
    assert json.loads(_result(lead.requests[-1], "reopened")) == []
    assert not _notice(lead.requests[-2])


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
    original_prepare = execution._call_job
    reserve, reopen = WorkflowRunStore.reserve_run, WorkflowEngine.reopen
    request_cancel = ToolJobRuntime._request_cancel

    def capture(self: ExecutionResources) -> ExecutionResourceReference:
        refs.append(ref := acquire(self))
        return ref

    async def before_accept(*args: Any, **kwargs: Any) -> object:  # noqa: ANN401 - Spy.
        outcome = await original_prepare(*args, **kwargs)
        reached.set()
        await proceed.wait()
        return outcome

    async def after_commit(self: ToolJobStore, job_id: str, job_json: str) -> None:
        await accept(self, job_id, job_json)
        assert DETACHED_WORKFLOW_ADMISSION in json.loads(job_json)["adapter"]
        reached.set()
        await proceed.wait()

    async def before_first(self: ToolJobRuntime, entry: _Entry, operation: Callable[..., Any]) -> None:
        reached.set()
        await proceed.wait()
        await original_run(self, entry, operation)

    async def cancel_requested(self: ToolJobRuntime, *args: Any, **kwargs: Any) -> asyncio.Task[BackgroundJob]:  # noqa: ANN401 - Spy.
        drain = await request_cancel(self, *args, **kwargs)
        cancelling.set()
        return drain

    async def hold_writer() -> None:
        reached.set()
        await proceed.wait()

    def pause_reserve(self: WorkflowRunStore, *args: Any, **kwargs: Any) -> tuple[WorkflowRun, bool]:  # noqa: ANN401 - Spy.
        reserved = reserve(self, *args, **kwargs)
        asyncio.run_coroutine_threadsafe(hold_writer(), loop).result(timeout=20)
        return reserved

    async def pause_reopen(self: WorkflowEngine, *args: Any, **kwargs: Any) -> WorkflowRun:  # noqa: ANN401 - Spy.
        run = await reopen(self, *args, **kwargs)
        reached.set()
        await proceed.wait()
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
        assert session._open is not None
        assert session._open.jobs is not None
        jobs = session._open.jobs
        assert not jobs.runtime.live_jobs()
        assert not await jobs.runtime.ended_for_owner(jobs.lead)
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
        assert session._open.jobs is not None
        authority = session._open.authority
        config = authority.config.model_copy(deep=True)
        config.background_tool_jobs.enabled = False  # Only the ambient instance is off.
        ambient = pin_background_tool_jobs(config, authority.runtime_paths)
        ambient.runtime = session._open.jobs.runtime
        ambient.authorize_execution = lambda *_: pytest.fail("Detached call used ambient grant")
        try:
            assert (await session.send("Try unsupported approval")).text == "Done"
        finally:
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

    async def blocked() -> None:
        await asyncio.Future()

    async def inspect(request: ModelRequest) -> Sequence[ScriptStep]:
        assert json.loads(_result(request, "fast"))["report"] == 42
        assert "syntax" in _result(request, "invalid").lower()
        slow = json.loads(_result(request, "slow"))
        assert slow["status"] == "running"
        assert slow["lifetime"] == "turn"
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
    install_model_providers(monkeypatch, {"default": lead, "worker": ScriptedModel([[Await(blocked)]])})
    async with HeadlessSession(_workers("worker"), agent="coder", storage=tmp_path) as session:
        assert (await session.send("Try three workflow starts")).text == "Done"
    [listed] = json.loads(_result(lead.requests[-1], "list"))
    assert listed["job_id"] == json.loads(_result(lead.requests[-1], "slow"))["job_id"]
    assert not _notice(lead.requests[-1])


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
