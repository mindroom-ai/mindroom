"""A running reply hears once about its conversation's background jobs that ended, and is asked to collect them."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Never
from unittest.mock import AsyncMock, call

import pytest
import pytest_asyncio

from mindroom import ai
from mindroom.ai_runtime import queued_message_signal_context
from mindroom.attachments.storage import register_local_attachment
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.delegation.parent_updates import (
    PARENT_CHANNEL_KEY,
    ParentChannelState,
    record_parent_update,
    render_parent_handoff,
    serialize_parent_channel,
)
from mindroom.dispatch_source import SILENT_SCHEDULE_SOURCE_KIND
from mindroom.history.summary_input import build_summary_input
from mindroom.history.turn_recorder import TurnRecorder
from mindroom.llm.messages import Message, is_continuation_notice
from mindroom.llm.runs import RunRecord
from mindroom.mid_turn import MidTurnGate, MidTurnMode, MidTurnOutcome
from mindroom.prompts import BACKGROUND_JOBS_ENDED_NOTICE
from mindroom.response_lifecycle import _Conversation as HumanQueue
from mindroom.response_turn import TurnContinuationRunState
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.token_counting.counts import utf8_byte_bound
from mindroom.tool_jobs.consumption import set_consumption_storage
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.execution_scope import owned_tool_execution
from mindroom.tool_jobs.instances import pin_background_tool_jobs
from mindroom.tool_jobs.notices import (
    JobNotices,
    _job_notice_text,
    clear_turn_start_job_notes,
    job_notice_context,
    job_notice_hook,
    turn_start_job_context_messages,
)
from mindroom.tool_jobs.runtime import (
    FOLLOW_UP_ID_PREFIX,
    BackgroundJob,
    BackgroundOutcome,
    call_job_id,
    register_background_runtime,
)
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.toolkits import adapt_callable
from mindroom.turn_origin import TurnIntent
from tests.conftest import make_turn_context
from tests.delegation_helpers import _delegate_runtime_context, _runtime_paths
from tests.fakes.scripted_model import Await, ScriptedModel, ScriptStep, answer, calls, tool_call
from tests.reply_span_helpers import reply_span
from tests.scripted_agent_helpers import registered_toolkit
from tests.test_agent_turn_runtime import EVENT_ID, REQUESTER_ID, ROOM_ID, THREAD_ID, _Reply, _reply, _stored, _stream
from tests.tool_job_helpers import (
    ProcessRuntime,
    always_owned,
    job_actor,
    job_tool,
    lookup,
    run_job_turn,
    start_job,
    tool_job_runtime,
    wait_for_status,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from contextlib import AbstractAsyncContextManager
    from pathlib import Path
    from typing import Literal

    from mindroom.agent_modes import AgentMode
    from mindroom.judgment.state import JudgmentRequest
    from mindroom.reply_scope import SpanHandle
    from mindroom.response_turn import ResponseTurnContext
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_jobs.runtime import ToolJobRuntime
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


class _Conversation:
    """One agent's conversation with alice, its runtime, and jobs it can end on demand."""

    def __init__(self, runtime: ToolJobRuntime, context: ToolRuntimeContext) -> None:
        self.runtime = runtime
        self.context = context
        self.owner = context.execution_identity
        self._releases: dict[str, asyncio.Event] = {}

    async def start(self, job_id: str, *, owner: ToolExecutionIdentity | None = None) -> None:
        """Start a job that runs until `end` completes it."""
        release = self._releases[job_id] = asyncio.Event()

        async def operation() -> BackgroundOutcome:
            await release.wait()
            return BackgroundOutcome("completed", f"result of {job_id}")

        await start_job(
            self.runtime,
            job_id,
            tool_name=f"tool_{job_id}",
            depth=0,
            adapter={},
            owner=owner or self.owner,
            operation=operation,
        )

    async def end(self, *job_ids: str) -> str:
        """Complete jobs, as work finishing while a tool runs; returns the tool's own result."""
        for job_id in job_ids:
            self._releases[job_id].set()
        for job_id in job_ids:
            await wait_for_status(self.runtime, job_id, "completed")
        return "ended"

    async def cancel(self, job_id: str) -> None:
        """Cancel a job from outside the reply, as the jobs bar does."""
        await self.runtime.request_cancel(job_id)
        await wait_for_status(self.runtime, job_id, "cancelled")


async def _conversation(tmp_path: Path) -> _Conversation:
    paths = _runtime_paths(tmp_path)
    context = _delegate_runtime_context(Config(agents={"leader": AgentConfig(display_name="Leader")}), paths)
    runtime = await tool_job_runtime(tmp_path)
    pin_background_tool_jobs(context.config, paths)
    register_background_runtime(paths, runtime)
    return _Conversation(runtime, context)


async def _run(
    conversation: _Conversation,
    turns: Sequence[Sequence[ScriptStep]],
    *,
    notices: bool = True,
    entity_name: str = "leader",
) -> RunRecord:
    """Run one model of the reply, the leader's unless `entity_name` names a team member, whose tools can end jobs."""

    async def end_jobs(job_ids: list[str]) -> str:
        """End background jobs."""
        return await conversation.end(*job_ids)

    async def noop() -> str:
        """Do nothing."""
        return "nothing"

    generated = tuple(adapt_callable(tool) for tool in (end_jobs, noop))
    model = ScriptedModel(list(turns))
    with tool_runtime_context(conversation.context):
        if not notices:
            return await run_job_turn(job_actor(name=entity_name), model, "work", generated=generated)
        with job_notice_context(JobNotices()):
            return await run_job_turn(job_actor(name=entity_name), model, "work", generated=generated)


def _tool_results(record: RunRecord) -> list[str]:
    return [str(message.content) for message in record.messages or [] if message.role == "tool"]


async def _after_tool_batch_notice(context: ToolRuntimeContext) -> str:
    """Return the notice appended to a tool result in a fresh notice scope."""
    result = Message(role="tool", content="tool output")
    with tool_runtime_context(context), job_notice_context(JobNotices()):
        await job_notice_hook(context.recipient)([result], [result])
    return result.get_content_string()


@pytest_asyncio.fixture
async def nudge_runtime(tmp_path: Path) -> AsyncIterator[ProcessRuntime]:
    """Own the runtime for the test's reply and settle any jobs left running when it ends."""
    runtime = await tool_job_runtime(tmp_path)
    try:
        yield runtime
    finally:
        await runtime.shutdown()


def _nudge_span(reply: _Reply, runtime: ProcessRuntime) -> AbstractAsyncContextManager[SpanHandle]:
    pin_background_tool_jobs(reply.config, reply.runtime_paths)
    register_background_runtime(reply.runtime_paths, runtime)
    return reply_span(
        runtime.journal.principal("assistant"),
        source_event_id=reply.runtime.membership_turn_id or EVENT_ID,
        room_id=ROOM_ID,
        thread_id=THREAD_ID,
        entity_name="assistant",
    )


async def _stay_running() -> BackgroundOutcome:
    await asyncio.Event().wait()
    raise AssertionError


async def _seed_running_job(
    runtime: ToolJobRuntime,
    owner: ToolExecutionIdentity,
    reply_id: str,
    *,
    silent: bool = False,
    job_id: str = "running",
) -> None:
    await start_job(
        runtime,
        job_id,
        tool_name="probe",
        depth=0,
        adapter={},
        owner=owner,
        operation=_stay_running,
        reply_id=reply_id,
        silent=silent,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("wait", "model_calls_left"),
    [(True, 2), (False, 2), (True, 1)],
    ids=["wait-in-same-reply", "decline-once", "no-room-to-read-result"],
)
async def test_prose_gets_one_chance_to_wait_for_its_background_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    nudge_runtime: ProcessRuntime,
    *,
    wait: bool,
    model_calls_left: int,
) -> None:
    """A nudge lets the model wait or stop, but never spend its last request consuming an unread result."""
    wait_requested = asyncio.Event()

    async def report() -> str:
        """Finish only after the explicit job(wait) call claims this running job."""
        await wait_requested.wait()
        async with asyncio.timeout(5):
            while job_id not in nudge_runtime.awaited_job_ids():  # noqa: ASYNC110 - Claims do not signal an event.
                await asyncio.sleep(0)
        return "Report says healthy."

    class ReportTools(Toolkit):
        def __init__(self) -> None:
            super().__init__(name="report_probe", tools=[report])

    turns = [calls(tool_call("report", "start", background_after=0)), answer("Report is running.")]
    with registered_toolkit("report_probe", ReportTools):
        reply = _reply(tmp_path, monkeypatch, turns, tools=("report_probe",), background_jobs=True)
        reply.config.agents["assistant"].max_model_calls_per_turn = len(turns) + model_calls_left
        job_id = call_job_id(reply.identity, "run-1", "start")

        async def before_wait() -> None:
            assert (await lookup(nudge_runtime, job_id, owner=reply.identity, depth=0)).status == "running"
            assert job_id not in nudge_runtime.awaited_job_ids()
            wait_requested.set()

        if wait:
            read = calls(tool_call("job", "read", action="wait", job_id=job_id))
            reply.model.turns.append([Await(before_wait), *read])
        final = "Report is healthy." if wait else "The report can finish later."
        reply.model.turns.append(answer(final))
        async with _nudge_span(reply, nudge_runtime) as span:
            await _stream(reply)
        job = await lookup(nudge_runtime, job_id, owner=reply.identity, depth=0)
    record = _stored(reply)
    notices = [message for message in record.messages if is_continuation_notice(message)]
    if model_calls_left == 1:
        assert len(reply.model.requests) == 2
        assert not notices
        assert record.content == "Report is running."
        assert job.status == "running"
        assert not job.consumed
        return
    [notice] = notices
    assert f"`{job_id}` (report)" in notice.get_content_string()
    assert 'job(action="wait", job_id=...)' in notice.get_content_string()
    assert record.content == f"Report is running.\n\n{final}"
    assert not reply.model.turns
    assert job.reply_id == span.reply_id
    assert job.status == ("completed" if wait else "running")
    assert job.consumed is wait
    if wait:
        assert _tool_results(record)[-1] == "Report says healthy."


@pytest.mark.asyncio
@pytest.mark.parametrize("during_nudge", [False, True], ids=["during-prose", "during-nudge"])
async def test_late_blocker_does_not_get_stuck_behind_a_nudge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    nudge_runtime: ProcessRuntime,
    *,
    during_nudge: bool,
) -> None:
    """Let a pending blocker wake the parent, or return it from a wait when it arrives after the nudge."""

    async def send_blocker() -> None:
        update = await nudge_runtime.record_parent_update(
            "running",
            delegation_id="child",
            message="Need the report destination.",
            attachment_ids=(),
            kind="blocker",
        )
        assert update is not None

    prose = answer("Still working.")
    if during_nudge:
        wait = calls(tool_call("job", "read", action="wait", job_id="running"))
        turns = [prose, [Await(send_blocker), *wait], answer("Where should the report go?")]
    else:
        turns = [[*prose[:-1], Await(send_blocker), prose[-1]], answer("Unexpected continuation.")]
    reply = _reply(tmp_path, monkeypatch, turns, tools=(), background_jobs=True)
    async with _nudge_span(reply, nudge_runtime) as span:
        await start_job(
            nudge_runtime,
            "running",
            owner=reply.identity,
            depth=0,
            kind="delegation",
            tool_name="helper",
            adapter={"child": {"delegation_id": "child", "subagent_id": "helper-id"}},
            operation=_stay_running,
            reply_id=span.reply_id,
        )
        if not during_nudge:
            # Waiting on this sibling would still hide the child's blocker until another request or the reply ends.
            await _seed_running_job(nudge_runtime, reply.identity, span.reply_id, job_id="sibling")
        async with asyncio.timeout(5):
            await _stream(reply)
    key = ConversationKey("assistant", ROOM_ID, THREAD_ID, REQUESTER_ID, silent=False)
    record = _stored(reply)
    if during_nudge:
        assert len(reply.model.requests) == 3
        [result] = _tool_results(record)
        handle = json.loads(result)
        assert handle["status"] == "running"
        assert [update["message"] for update in handle["parent_updates"]] == ["Need the report destination."]
        assert record.content == "Still working.\n\nWhere should the report go?"
        assert not await nudge_runtime.active_blocker_jobs(key)
        assert key not in nudge_runtime.blocker_follow_up_candidate_keys()
    else:
        assert len(reply.model.requests) == 1
        assert record.content == "Still working."
        assert key in nudge_runtime.blocker_follow_up_candidate_keys()


@pytest.mark.asyncio
async def test_unwaitable_jobs_do_not_extend_the_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    nudge_runtime: ProcessRuntime,
) -> None:
    """Approval, cancellation and detached workflows do not give the model a reason to wait."""
    reply = _reply(tmp_path, monkeypatch, [answer("Done.")], tools=(), background_jobs=True)
    cleanup = asyncio.Event()

    async def finish_cancelling(_job: BackgroundJob) -> None:
        await cleanup.wait()

    async with _nudge_span(reply, nudge_runtime) as span:
        options = {
            "tool_name": "probe",
            "depth": 0,
            "owner": reply.identity,
            "operation": _stay_running,
            "reply_id": span.reply_id,
        }
        await start_job(nudge_runtime, "approval", adapter={}, **options)
        await nudge_runtime.set_awaiting_approval("approval", awaiting=True)
        await start_job(nudge_runtime, "workflow", adapter={}, kind="workflow", **options)
        await start_job(nudge_runtime, "cancelling", adapter={}, cancel=finish_cancelling, **options)
        try:
            await nudge_runtime.request_cancel("cancelling")
            await _stream(reply)
        finally:
            cleanup.set()
    assert _stored(reply).content == "Done."
    assert len(reply.model.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("narrowed", [True, False], ids=["no-job-tool", "no-tool-budget"])
async def test_running_job_requires_an_offered_job_tool_and_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    nudge_runtime: ProcessRuntime,
    *,
    narrowed: bool,
) -> None:
    """A narrowed surface or already-spent tool budget leaves the accepted prose as the ending."""
    turns = [answer("Done.")]
    if not narrowed:
        turns.insert(0, calls(tool_call("job", "list", action="list")))
    reply = _reply(tmp_path, monkeypatch, turns, tools=(), background_jobs=True, max_tool_calls_per_turn=1)
    async with _nudge_span(reply, nudge_runtime) as span:
        await _seed_running_job(nudge_runtime, reply.identity, span.reply_id)
        await _stream(reply, tool_names=() if narrowed else None)
    assert len(reply.model.requests) == len(turns)
    assert any(tool.name == "job" for tool in reply.model.requests[0].tools) is not narrowed
    assert _stored(reply).content == "Done."


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [MidTurnMode.QUEUE, MidTurnMode.AUTO])
async def test_a_waiting_human_takes_precedence_over_the_jobs_nudge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    nudge_runtime: ProcessRuntime,
    mode: MidTurnMode,
) -> None:
    """Even Queue and Auto judged WAIT keep optional job notices from extending a reply."""

    async def can_wait(_request: JudgmentRequest) -> bool:
        return True

    reply = _reply(tmp_path, monkeypatch, [answer("Done.")], tools=(), background_jobs=True)
    queue = HumanQueue()
    queue.bind_active_requester(REQUESTER_ID)
    queue.add_waiting_human_message("$new", text="New question", requester_id=REQUESTER_ID, mode=mode)
    gate = MidTurnGate(active_text="Check the report", evaluate=can_wait, requester_id=REQUESTER_ID)
    if mode is MidTurnMode.AUTO:
        assert await gate.decide(queue.interrupting_snapshot(), current=lambda: True) is MidTurnOutcome.WAIT
    async with _nudge_span(reply, nudge_runtime) as span:
        await _seed_running_job(nudge_runtime, reply.identity, span.reply_id)
        with queued_message_signal_context(queue, mid_turn_gate=gate):
            await _stream(reply)
    assert len(reply.model.requests) == 1
    assert _stored(reply).content == "Done."
    assert [message.event_id for message in queue.pending_message_snapshot()] == ["$new"]


@pytest.mark.asyncio
async def test_silent_schedule_does_not_nudge_after_no_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    nudge_runtime: ProcessRuntime,
) -> None:
    """The quiet result does not change just because this reply has a running job."""
    turns = [answer("NO_REPLY"), answer("Unexpected visible report.")]
    reply = _reply(tmp_path, monkeypatch, turns, tools=(), background_jobs=True)
    reply.runtime = replace(reply.runtime, source_kind=SILENT_SCHEDULE_SOURCE_KIND, silent=True)
    async with _nudge_span(reply, nudge_runtime) as span:
        await _seed_running_job(nudge_runtime, reply.identity, span.reply_id, silent=True)
        await _stream(reply, allow_no_report_response=True)
    assert len(reply.model.requests) == 1
    assert _stored(reply).content == "NO_REPLY"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("follow_up", "silent", "nudged"),
    [(False, False, False), (True, False, True), (True, True, False)],
    ids=["human-turn-ignores-old-job", "follow-up-sees-sibling", "silent-follow-up"],
)
async def test_only_visible_follow_ups_get_nudged_about_an_earlier_replys_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    nudge_runtime: ProcessRuntime,
    *,
    follow_up: bool,
    silent: bool,
    nudged: bool,
) -> None:
    """A visible follow-up can wait on prior jobs not held by another open reply."""
    turns = [answer("Done.")]
    if nudged:
        turns.append(answer("The other job can finish later."))
    reply = _reply(tmp_path, monkeypatch, turns, tools=(), background_jobs=True)
    if follow_up:
        reply.runtime = replace(
            reply.runtime,
            automation_origin=TurnIntent.JOB_FOLLOW_UP.value,
            membership_turn_id=f"{FOLLOW_UP_ID_PREFIX}sibling-ended",
            silent=silent,
        )
    async with _nudge_span(reply, nudge_runtime) as span:
        await _seed_running_job(nudge_runtime, reply.identity, "earlier-reply", silent=silent)
        if nudged:
            async with reply_span(
                span.runtime.store,
                source_event_id="$other-open-reply",
                room_id=ROOM_ID,
                thread_id=THREAD_ID,
                runtime=span.runtime,
            ) as other:
                await _seed_running_job(nudge_runtime, reply.identity, other.reply_id, job_id="held")
            # The span fixture leaves the other reply open in the journal.
        await _stream(reply)
    notices = [message for message in _stored(reply).messages if is_continuation_notice(message)]
    assert len(notices) == int(nudged)
    if nudged:
        text = notices[0].get_content_string()
        assert "`running` (probe)" in text
        assert "`held`" not in text
    assert not reply.model.turns


@pytest.mark.asyncio
async def test_jobs_that_end_between_steps_are_reported_once_together(tmp_path: Path) -> None:
    """Two jobs ending during one tool call make one notice on its result, and the next result has none."""
    conversation = await _conversation(tmp_path)
    try:
        await conversation.start("job_a")
        await conversation.start("job_b")
        response = await _run(
            conversation,
            [
                calls(tool_call("end_jobs", "end", job_ids=["job_a", "job_b"])),
                calls(tool_call("noop", "noop")),
                answer("done"),
            ],
        )
        first, second = _tool_results(response)
        assert first.startswith("ended")
        assert first.count(BACKGROUND_JOBS_ENDED_NOTICE) == 1
        assert "`job_a`" in first
        assert "`job_b`" in first
        assert second == "nothing"
    finally:
        await conversation.runtime.shutdown()


def test_the_notice_asks_to_acknowledge_with_collect() -> None:
    """The notice asks for one collect call, even for jobs whose output is not needed."""
    assert 'job(action="collect")' in BACKGROUND_JOBS_ENDED_NOTICE
    assert "even" in BACKGROUND_JOBS_ENDED_NOTICE


@pytest.mark.asyncio
async def test_a_tool_call_that_ends_the_reply_leaves_its_ended_jobs_for_the_next_reply(tmp_path: Path) -> None:
    """No request reads the result of a call that ends the reply, so a job cancelled meanwhile is told next time."""
    conversation = await _conversation(tmp_path)

    async def switch_away(job_id: str) -> str:
        """Cancel a background job and end the reply.

        Args:
            job_id: The job to cancel.

        """
        await conversation.cancel(job_id)
        return "switched"

    stopping = replace(adapt_callable(switch_away), stop_after_call=True)
    model = ScriptedModel([calls(tool_call("switch_away", "switch", job_id="job_a"))])
    try:
        await conversation.start("job_a")
        with tool_runtime_context(conversation.context), job_notice_context(JobNotices()):
            response = await run_job_turn(job_actor(), model, "work", generated=(stopping,))
        assert _tool_results(response) == ["switched"]
        assert not (await lookup(conversation.runtime, "job_a", owner=conversation.owner, depth=0)).consumed
        with tool_runtime_context(conversation.context), job_notice_context(JobNotices()):
            [note] = await turn_start_job_context_messages()
            assert "`job_a` (tool_job_a) cancelled" in note.get_content_string()
    finally:
        await conversation.runtime.shutdown()


@pytest.mark.asyncio
async def test_the_notice_names_each_job_and_how_it_ended(tmp_path: Path) -> None:
    """Each ended job gets one line with its ID, tool, and status."""
    conversation = await _conversation(tmp_path)
    try:
        await conversation.start("job_a")
        await conversation.end("job_a")
        job = await lookup(conversation.runtime, "job_a", owner=conversation.owner, depth=0)
        assert _job_notice_text([job], "Collect.") == "`job_a` (tool_job_a) completed\nCollect."
    finally:
        await conversation.runtime.shutdown()


@pytest.mark.asyncio
async def test_a_team_member_does_not_hear_the_teams_notices(tmp_path: Path) -> None:
    """Only the entity answering the conversation hears its jobs ended; a member's tool batch leaves them to it."""
    conversation = await _conversation(tmp_path)
    try:
        await conversation.start("job_a")
        response = await _run(
            conversation,
            [calls(tool_call("end_jobs", "end", job_ids=["job_a"])), answer("done")],
            entity_name="member",
        )
        assert _tool_results(response) == ["ended"]
        context = conversation.context
        key = ConversationKey(
            context.recipient,
            context.room_id,
            context.resolved_thread_id,
            context.requester_id,
            silent=False,
        )
        assert [job.job_id for job in await conversation.runtime.ended_jobs(key)] == ["job_a"]
    finally:
        await conversation.runtime.shutdown()


@pytest.mark.asyncio
async def test_a_reply_is_not_told_that_its_own_finished_call_ended(tmp_path: Path) -> None:
    """A managed call that returns inside its reply's wait is the reply's own result, not a job to collect."""
    paths = _runtime_paths(tmp_path)
    config = Config(agents={"leader": AgentConfig(display_name="Leader")})
    context = replace(_delegate_runtime_context(config, paths), membership_turn_id="$request")
    owner = context.execution_identity
    runtime = await tool_job_runtime(tmp_path)
    pin_background_tool_jobs(context.config, paths)
    register_background_runtime(paths, runtime)

    def storage_factory() -> ConversationStore:
        return create_session_storage("leader", config, paths, owner)

    async def fast_tool() -> str:
        return "actual result"

    async def second_tool() -> str:
        return "second result"

    model = ScriptedModel(
        [calls(tool_call("fast_tool", "call-1")), calls(tool_call("second_tool", "call-2")), answer("done")],
    )
    storage = storage_factory()
    actor = job_actor(job_tool(fast_tool), job_tool(second_tool))

    @owned_tool_execution(enabled=always_owned)
    async def reply() -> RunRecord:
        set_consumption_storage(storage_factory)
        return await run_job_turn(actor, model, session_id=context.session_id, store=storage)

    try:
        with tool_runtime_context(context):
            response = await reply()
        results = _tool_results(response)
        assert results[0].startswith("actual result")
        assert all(BACKGROUND_JOBS_ENDED_NOTICE not in result for result in results), results
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_another_requesters_jobs_are_not_noticed(tmp_path: Path) -> None:
    """In a shared room, bob's job ending during alice's reply is not noticed there."""
    conversation = await _conversation(tmp_path)
    try:
        await conversation.start("bobs_job", owner=replace(conversation.owner, requester_id="@bob:example.org"))
        response = await _run(
            conversation,
            [calls(tool_call("end_jobs", "end", job_ids=["bobs_job"])), answer("done")],
        )
        assert _tool_results(response) == ["ended"]
    finally:
        await conversation.runtime.shutdown()


@pytest.mark.asyncio
async def test_a_turn_starts_with_a_note_for_jobs_that_ended_before_it(tmp_path: Path) -> None:
    """Jobs that ended between turns, cancelled ones included, open the next turn, once per reply."""
    conversation = await _conversation(tmp_path)
    try:
        await conversation.start("finished")
        await conversation.end("finished")
        await conversation.start("cancelled")
        await conversation.cancel("cancelled")
        notices = JobNotices()
        with tool_runtime_context(conversation.context), job_notice_context(notices):
            [note] = await turn_start_job_context_messages()
            assert "`finished`" in note.get_content_string()
            assert "`cancelled` (tool_cancelled) cancelled" in note.get_content_string()
            # Every attempt of the reply opens with the same note, which its tool results then do not repeat.
            [retry] = await turn_start_job_context_messages()
            assert retry.content == note.content
        assert notices.noticed == {"finished", "cancelled"}
    finally:
        await conversation.runtime.shutdown()


@pytest.mark.asyncio
async def test_background_job_handoffs_survive_an_oversized_summary_input_in_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Oversized routine updates cannot bury a later blocker or reorder the parent's notices."""
    conversation = await _conversation(tmp_path)
    context = replace(conversation.context, storage_path=tmp_path)
    try:
        await conversation.start("finished")
        await conversation.end("finished")
        job = await lookup(conversation.runtime, "finished", owner=conversation.owner, depth=0)
        report_path = tmp_path / "report.txt"
        report_path.write_text("Work in progress", encoding="utf-8")
        report = register_local_attachment(
            tmp_path,
            report_path,
            kind="file",
            room_id=context.room_id,
            thread_id=context.resolved_thread_id,
        )
        assert report is not None
        progress = [f"Progress {index}: ".ljust(4_000, "x") for index in range(4)]
        blockers = ("Need permission to proceed.", "Please choose a destination.", "Missing input file.")
        later_update = "Prepared everything else."
        channels: tuple[list[tuple[Literal["update", "blocker"], str]], ...] = (
            [*(("update", line) for line in progress), *(("blocker", line) for line in blockers[:2])],
            [("blocker", blockers[2]), ("update", later_update)],
        )
        subagents = []
        for index, updates in enumerate(channels, start=1):
            state = ParentChannelState()
            for kind, text in updates:
                state, _ = record_parent_update(
                    state,
                    message=text,
                    attachment_ids=[report.attachment_id] if text == blockers[0] else [],
                    kind=kind,
                    created_at="now",
                )
            assert render_parent_handoff(state.updates, []).splitlines()[1:] == [
                f"- {kind}: {text}" for kind, text in updates
            ]
            subagents.append(
                replace(
                    job,
                    job_id=f"job_{index}",
                    adapter={
                        "child": {"subagent_id": f"child_{index}"},
                        PARENT_CHANNEL_KEY: serialize_parent_channel(state),
                    },
                ),
            )
        runtime = SimpleNamespace(
            active_parent_update_jobs=AsyncMock(return_value=subagents),
            acknowledge_parent_updates=AsyncMock(),
            stopped_by_restart=lambda _key: (),
        )
        monkeypatch.setattr("mindroom.tool_jobs.notices.current_conversation", lambda: (runtime, None))

        with tool_runtime_context(context), job_notice_context(JobNotices()):
            handoffs = await turn_start_job_context_messages()

        ended = "`finished` (tool_finished) completed"
        expected = (ended, "\n".join(f"- update: {line}" for line in progress), *blockers, later_update)
        handoff_texts = [handoff.get_content_string() for handoff in handoffs]
        assert len(handoff_texts) == len(expected)
        assert all(text in handoff for handoff, text in zip(handoff_texts, expected))
        assert [i for i, text in enumerate(handoff_texts) if report.attachment_id in text] == [2]
        assert context.runtime_attachment_ids == [report.attachment_id]
        assert runtime.acknowledge_parent_updates.await_args_list == [call("job_1", 6), call("job_2", 2)]

        # When the same unread updates arrive mid-turn, each subagent instead has one heading on the tool result.
        text = await _after_tool_batch_notice(context)
        assert [line for line in text.splitlines() if line.startswith("Running subagent")] == [
            "Running subagent `child_1`, job `job_1` (tool_finished):",
            "Running subagent `child_2`, job `job_2` (tool_finished):",
        ]

        # Mid-turn compaction snapshots each folded message in a separate run and sizes as many as fit at a time.
        pending = [RunRecord(run_id=f"folded-{i}", messages=[handoff]) for i, handoff in enumerate(handoffs)]
        history_settings = context.config.resolve_scope("leader").history_settings
        chunks = []
        while pending:
            chunk, included = build_summary_input(
                previous_summary=None,
                compacted_runs=pending,
                max_input_tokens=4096,
                history_settings=history_settings,
                token_estimator=utf8_byte_bound,
            )
            assert included
            chunks.append(chunk)
            del pending[: len(included)]
        summary = "\n".join(chunks)
        assert "Run truncated to fit compaction budget." in summary
        assert BACKGROUND_JOBS_ENDED_NOTICE in summary
        offsets = [summary.index(text) for text in (ended, "Progress 0:", *blockers, later_update)]
        assert offsets == sorted(offsets)
    finally:
        await conversation.runtime.shutdown()


@pytest.mark.asyncio
async def test_an_interrupted_job_is_noted_as_one_that_may_have_partly_run(tmp_path: Path) -> None:
    """A job a restart interrupted is reported like a finished one, warning that it may have partly run."""
    conversation = await _conversation(tmp_path)

    async def interrupted() -> BackgroundOutcome:
        return BackgroundOutcome("interrupted", "Restart interrupted the job.")

    try:
        await start_job(
            conversation.runtime,
            "work",
            tool_name="tool_work",
            depth=0,
            adapter={},
            owner=conversation.owner,
            operation=interrupted,
        )
        await wait_for_status(conversation.runtime, "work", "interrupted")
        with tool_runtime_context(conversation.context), job_notice_context(JobNotices()):
            [note] = await turn_start_job_context_messages()
        assert "`work` (tool_work) interrupted; it may have partly run" in note.get_content_string()
    finally:
        await conversation.runtime.shutdown()


@pytest.mark.asyncio
async def test_a_noticed_cancellation_waits_for_collect_like_a_finished_job(tmp_path: Path) -> None:
    """Being told of a cancellation acknowledges nothing: like a finished job, it waits for collect to report it.

    The note asks for that collect without exempting the cancelled job.
    """
    conversation = await _conversation(tmp_path)
    try:
        await conversation.start("finished")
        await conversation.end("finished")
        await conversation.start("cancelled")
        await conversation.cancel("cancelled")
        with tool_runtime_context(conversation.context), job_notice_context(JobNotices()):
            [note] = await turn_start_job_context_messages()
        assert 'job(action="collect")' in note.get_content_string()
        assert "cancelled jobs" not in note.get_content_string().lower()
        assert not (await lookup(conversation.runtime, "cancelled", owner=conversation.owner, depth=0)).consumed
        assert not (await lookup(conversation.runtime, "finished", owner=conversation.owner, depth=0)).consumed
    finally:
        await conversation.runtime.shutdown()


@pytest.mark.asyncio
async def test_no_notice_without_a_running_turn_context(tmp_path: Path) -> None:
    """A model run outside a reply's notice context, such as a background job's own run, adds no notice."""
    conversation = await _conversation(tmp_path)
    try:
        await conversation.start("job_a")
        response = await _run(
            conversation,
            [calls(tool_call("end_jobs", "end", job_ids=["job_a"])), answer("done")],
            notices=False,
        )
        assert _tool_results(response) == ["ended"]
        with tool_runtime_context(conversation.context):
            assert await turn_start_job_context_messages() == ()
    finally:
        await conversation.runtime.shutdown()


@pytest.mark.asyncio
async def test_every_attempt_of_a_reply_opens_with_the_same_note(tmp_path: Path) -> None:
    """A reply's own scope keeps its note across attempts, whether it streams or not."""
    conversation = await _conversation(tmp_path)
    try:
        await conversation.start("finished")
        await conversation.end("finished")

        @owned_tool_execution(enabled=always_owned)
        async def blocking() -> list[tuple[Message, ...]]:
            return [await turn_start_job_context_messages() for _attempt in range(2)]

        @owned_tool_execution(enabled=always_owned)
        async def streaming() -> AsyncIterator[tuple[Message, ...]]:
            for _attempt in range(2):
                yield await turn_start_job_context_messages()

        with tool_runtime_context(conversation.context):
            [first], [retry] = await blocking()
            streamed = [items async for items in streaming()]
        assert first.is_turn_context
        assert first.meta.runtime_event == "handoff"
        assert 'key="background_jobs"' in str(first.content)
        assert "`finished`" in str(first.content)
        # Another reply is told again: only collecting the job acknowledges it.
        assert retry.content == first.content
        assert [[note.content for note in attempt] for attempt in streamed] == [[first.content]] * 2
    finally:
        await conversation.runtime.shutdown()


class _PreparationStoppedError(Exception):
    """Stops a reply's preparation once the test has seen what it was given."""


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_mode", ["standard", "minimal"])
async def test_only_a_standard_reply_opens_with_the_job_note(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agent_mode: AgentMode,
) -> None:
    """A minimal-mode reply cannot collect jobs, so it leaves them to the agent's next standard reply."""
    conversation = await _conversation(tmp_path)
    seen: list[tuple[Message, ...]] = []

    async def prepare(turn: ResponseTurnContext, **_kwargs: object) -> Never:
        seen.append(turn.runtime_context_messages)
        raise _PreparationStoppedError

    monkeypatch.setattr(ai, "_prepare_agent_and_prompt", prepare)
    try:
        await conversation.start("job_a")
        await conversation.end("job_a")
        with (
            tool_runtime_context(conversation.context),
            job_notice_context(JobNotices()),
            pytest.raises(_PreparationStoppedError),
        ):
            await ai._prepare_agent_run_context(
                replace(make_turn_context("leader"), agent_mode=agent_mode),
                TurnContinuationRunState.initial(
                    prompt="hello",
                    model_prompt=None,
                    current_timestamp_ms=None,
                    current_prompt_is_structured=False,
                    current_event_id=None,
                    run_id=None,
                    continuation_model_prompt_tail="",
                ),
                session_id=conversation.context.session_id,
                runtime_paths=conversation.context.runtime_paths,
                config=conversation.context.config,
                scope_context=None,
                turn_recorder=TurnRecorder(),
            )
        assert [msg.meta.runtime_event for msg in seen[0]] == (["handoff"] if agent_mode == "standard" else [])
    finally:
        await conversation.runtime.shutdown()


@pytest.mark.asyncio
async def test_a_new_notice_scope_reads_jobs_after_a_previous_handoff_folded(tmp_path: Path) -> None:
    """A committed fold clears only the current notice scope and does not open that scope again."""
    conversation = await _conversation(tmp_path)
    try:
        await conversation.start("job_a")
        await conversation.start("job_b")
        await conversation.end("job_a")
        with tool_runtime_context(conversation.context):
            with job_notice_context(JobNotices()):
                [first] = await turn_start_job_context_messages()
                assert "`job_a`" in first.get_content_string()
                clear_turn_start_job_notes()
                await conversation.end("job_b")
                assert await turn_start_job_context_messages() == ()
            waited = await conversation.runtime.wait("job_a", owner=conversation.owner, depth=0)
            await conversation.runtime.acknowledge_wait("job_a", waited.claim)
            with job_notice_context(JobNotices()):
                [resumed] = await turn_start_job_context_messages()
                assert "`job_b`" in resumed.get_content_string()
                assert "`job_a`" not in resumed.get_content_string()
    finally:
        await conversation.runtime.shutdown()
