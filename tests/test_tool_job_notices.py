"""A running reply hears once about its conversation's background jobs that ended, and is asked to collect them."""

from __future__ import annotations

import asyncio
import json
from ast import literal_eval
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Never
from unittest.mock import AsyncMock, call

import pytest

from mindroom import ai
from mindroom.attachments.storage import register_local_attachment
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.custom_tools.job import JobTools
from mindroom.delegation.parent_updates import (
    PARENT_CHANNEL_KEY,
    ParentChannelState,
    record_parent_update,
    render_parent_handoff,
    serialize_parent_channel,
)
from mindroom.history.summary_input import build_summary_input
from mindroom.history.tool_output_lookup import bind_tool_output_reader
from mindroom.history.turn_recorder import TurnRecorder
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord
from mindroom.prompts import BACKGROUND_JOBS_ENDED_NOTICE
from mindroom.response_turn import TurnContinuationRunState, TurnRunState, TurnSinks
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.token_counting.counts import utf8_byte_bound
from mindroom.tool_jobs import runtime as job_runtime
from mindroom.tool_jobs.consumption import (
    ConsumptionOwner,
    consumption_context,
    finalize_consumption,
    set_consumption_storage,
)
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
from mindroom.tool_jobs.resources import execution_resources
from mindroom.tool_jobs.runtime import BackgroundOutcome, register_background_runtime
from mindroom.tool_system.owner_tools import tool_output_offer
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.toolkits import adapt_callable
from tests.delegation_helpers import _delegate_runtime_context, _runtime_paths
from tests.fakes.scripted_model import ScriptedModel, ScriptStep, answer, calls, tool_call
from tests.support.turn_mocks import make_turn_context
from tests.tool_job_helpers import (
    always_owned,
    job_actor,
    job_tool,
    lookup,
    run_job_turn,
    start_job,
    tool_job_runtime,
    toolkit_job_tools,
    wait_for_status,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path
    from typing import Literal

    from mindroom.agent_modes import AgentMode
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

    async def start(
        self,
        job_id: str,
        *,
        owner: ToolExecutionIdentity | None = None,
        silent: bool = False,
        kind: str = "tool",
        adapter: dict[str, object] | None = None,
    ) -> None:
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
            adapter=adapter or {},
            owner=owner or self.context.execution_identity,
            operation=operation,
            silent=silent,
            kind=kind,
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
    with_lookup: bool = False,
    team: bool = False,
) -> RunRecord:
    """Run one model of the reply, the leader's unless `entity_name` names a team member, whose tools can end jobs."""

    async def end_jobs(job_ids: list[str]) -> str:
        """End background jobs."""
        return await conversation.end(*job_ids)

    async def noop() -> str:
        """Do nothing."""
        return "nothing"

    generated = tuple(adapt_callable(tool) for tool in (end_jobs, noop))
    reader = bind_tool_output_reader(None) if with_lookup else None
    if with_lookup:
        generated += tool_output_offer().project().functions
    model = ScriptedModel(list(turns))
    async with execution_resources():
        with (
            tool_runtime_context(conversation.context),
            job_notice_context(JobNotices()) if notices else nullcontext(),
            consumption_context(ConsumptionOwner()),
        ):
            tools = toolkit_job_tools(JobTools(conversation.context.runtime_paths), authored_name="job")
            actor = job_actor(*tools.values(), name=entity_name, team=team)
            try:
                return await run_job_turn(actor, model, "work", generated=generated, tool_output_reader=reader)
            finally:
                await finalize_consumption()


def _tool_results(record: RunRecord) -> list[str]:
    return [str(message.content) for message in record.messages or [] if message.role == "tool"]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["during", "before", "team", "together"])
async def test_wait_wakes_for_an_unnoticed_ending(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """The reply learns which job ended once, without losing an awaited result that is also ready."""
    conversation = await _conversation(tmp_path)
    parked, settled = asyncio.Event(), asyncio.Event()
    original_wait = job_runtime._changed_or_released

    async def park(
        changed: asyncio.Event,
        message: asyncio.Future[None] | None,
        *,
        timeout: float | None,  # noqa: ASYNC109 - Match the wrapped function.
        endings: asyncio.Event | None = None,
        release: asyncio.Event | None = None,
    ) -> bool:
        parked.set()
        if case == "together":
            await settled.wait()
        return await original_wait(changed, message, timeout=timeout, endings=endings, release=release)

    monkeypatch.setattr(job_runtime, "_changed_or_released", park)
    owner = replace(conversation.owner, agent_name="member") if case == "team" else conversation.owner
    try:
        await conversation.start("wanted")
        await conversation.start("other", owner=owner)
        if case in {"before", "team"}:
            await conversation.end("other")
        steps = [calls(tool_call("job", "wait", action="wait", job_id="wanted"))]
        if case != "together":
            steps.append(calls(tool_call("job", "again", action="wait", job_id="wanted", wait_timeout=0)))
        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            reply = group.create_task(_run(conversation, [*steps, answer("done")], team=case == "team"))
            if case in {"during", "together"}:
                await parked.wait()
                await conversation.end(*(("other", "wanted") if case == "together" else ("other",)))
                settled.set()
        first, *rest = _tool_results(reply.result())
        if case == "together":
            assert first.startswith("result of wanted")
            notice = first
        else:
            raw, _, notice = first.partition("\n\n")
            handle = json.loads(raw)
            assert (handle.get("wake_reason"), handle["job_id"], handle["status"]) == (
                "jobs_ended",
                "wanted",
                "running",
            )
            [again] = map(json.loads, rest)
            assert again["status"] == "running"
            assert {"wake_reason", "notices"}.isdisjoint(again)
        assert "`other` (tool_other) completed" in notice
        assert BACKGROUND_JOBS_ENDED_NOTICE in notice
        assert "`wanted`" not in notice
        assert not (await lookup(conversation.runtime, "other", owner=owner, depth=0)).consumed
    finally:
        await conversation.runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("hidden", ["silent", "service", "workflow_node", "claimed", "other_requester", "team_member"])
async def test_wait_does_not_wake_for_jobs_its_model_will_not_hear_about(tmp_path: Path, hidden: str) -> None:
    """A reply must not wake repeatedly for a result the notice cannot name."""
    conversation = await _conversation(tmp_path)
    adapter: dict[str, object] = {}
    if hidden == "service":
        adapter = {"service": True}
    if hidden == "workflow_node":
        adapter = {"child": {"workflow_run_id": "workflow"}}
    owners = {
        "other_requester": replace(conversation.owner, requester_id="@bob:example.org"),
        "team_member": replace(conversation.owner, agent_name="member"),
    }
    try:
        if hidden == "team_member":
            conversation.context = replace(conversation.context, agent_name="member", transport_agent_name="leader")
        await conversation.start("wanted")
        await conversation.start(
            "other",
            owner=owners.get(hidden),
            silent=hidden == "silent",
            kind="delegation" if hidden == "workflow_node" else "tool",
            adapter=adapter,
        )
        await conversation.end("other")
        if hidden == "claimed":
            assert (await conversation.runtime.wait("other", owner=conversation.owner, depth=0)).claim is not None
        response = await _run(
            conversation,
            [calls(tool_call("job", "wait", action="wait", job_id="wanted", wait_timeout=0)), answer("done")],
            entity_name="member" if hidden == "team_member" else "leader",
        )
        [handle] = map(json.loads, _tool_results(response))
        assert handle["status"] == "running"
        assert {"wake_reason", "notices"}.isdisjoint(handle)
    finally:
        await conversation.runtime.shutdown()


async def _after_tool_batch_notice(context: ToolRuntimeContext) -> str:
    """Return the notice appended to a tool result in a fresh notice scope."""
    result = Message(role="tool", content="tool output")
    with tool_runtime_context(context), job_notice_context(JobNotices()):
        await job_notice_hook(context.recipient)([result], [result])
    return result.get_content_string()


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
                calls(
                    tool_call("read_tool_output", "exact", tool_call_id="end"),
                    tool_call("read_tool_output", "query", query="ended"),
                ),
                answer("done"),
            ],
            with_lookup=True,
        )
        first, second, exact, query = _tool_results(response)
        assert first.startswith("ended")
        assert first.count(BACKGROUND_JOBS_ENDED_NOTICE) == 1
        assert "`job_a`" in first
        assert "`job_b`" in first
        assert second == "nothing"
        assert exact.splitlines()[-1] == query.splitlines()[-1] == "ended"
    finally:
        await conversation.runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_name", "envelope"),
    [
        pytest.param(
            "workflow_write",
            {
                "run_id": "workflow-1",
                "status": "completed",
                "report": '{"ok": true}',
                "runtime": {"status": "completed"},
                "nodes": [],
                "notice": "1 call failed, handled by script (n1)",
            },
            id="workflow-with-caught-failure",
        ),
        pytest.param(
            "workflow_write",
            {"run_id": "workflow-2", "status": "completed", "report": {"ok": True}, "runtime": {}},
            id="headless-workflow",
        ),
        pytest.param(
            "workflow_write",
            {"run_id": "workflow-3", "status": "failed", "error": "Workflow failed", "runtime": {}},
            id="failed-headless-workflow",
        ),
        pytest.param(
            "run_subagent",
            {
                "result": '{"ok": true}',
                "runtime": {"status": "completed"},
                "receipt": "Subagent ID: child-1",
                "handoff": "Subagent notes:\n- update: Check the second file.",
            },
            id="delegation",
        ),
        pytest.param(
            "continue_subagent",
            {
                "mindroom_tool_output": {
                    "status": "saved_to_file",
                    "path": "report.txt",
                    "bytes": 12,
                    "format": "text",
                    "runtime": {"status": "completed"},
                    "subagent_receipt": "Subagent ID: child-1",
                    "handoff": "Subagent artifacts (use attachment to open):\n- att_example: diagram.png",
                },
            },
            id="delegation-file",
        ),
        pytest.param(
            "write_report",
            {"mindroom_tool_output": {"status": "saved_to_file", "path": "report.txt", "bytes": 12, "format": "text"}},
            id="ordinary-file",
        ),
    ],
)
async def test_background_notice_keeps_structured_delivery_json(
    tmp_path: Path,
    tool_name: str,
    envelope: dict[str, object],
) -> None:
    """A separate job ending does not alter a structured report, receipt, or child's handoff."""
    conversation = await _conversation(tmp_path)

    async def deliver() -> str | dict[str, object]:
        """Deliver a result after an unrelated job finishes."""
        await conversation.end("job_a")
        return envelope if tool_name == "write_report" else json.dumps(envelope)

    find = tool_call("read_tool_output", "find", tool_call_id="structured")
    model = ScriptedModel([calls(tool_call(tool_name, "structured")), calls(find), answer("done")])
    generated = (replace(adapt_callable(deliver), name=tool_name), *tool_output_offer().project().functions)
    reader = bind_tool_output_reader(None)
    try:
        await conversation.start("job_a")
        with tool_runtime_context(conversation.context), job_notice_context(JobNotices()):
            response = await run_job_turn(job_actor(), model, "work", generated=generated, tool_output_reader=reader)
        message, lookup_reply = _tool_results(response)
        assert lookup_reply.startswith("No retained tool output")
        delivery = literal_eval(message) if tool_name == "write_report" else json.loads(message)
        notice = delivery.get("mindroom_tool_output", delivery).pop("notices")
        assert "`job_a`" in notice
        assert BACKGROUND_JOBS_ENDED_NOTICE in notice
        assert delivery == envelope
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
            chunk, included, _ = build_summary_input(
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
                TurnRunState(record=TurnRecorder()),
                TurnSinks(),
                TurnContinuationRunState(active_run_id=None),
                session_id=conversation.context.session_id,
                runtime_paths=conversation.context.runtime_paths,
                config=conversation.context.config,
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
