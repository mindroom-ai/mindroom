"""A running reply hears once about its conversation's background jobs that ended, and is asked to collect them."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mindroom import ai
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.history.turn_recorder import TurnRecorder
from mindroom.hooks import EnrichmentItem, render_enrichment_block, render_transient_context
from mindroom.llm.messages import is_ephemeral_turn_context
from mindroom.prompts import BACKGROUND_JOBS_ENDED_NOTICE
from mindroom.response_turn import TurnContinuationRunState
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_jobs.consumption import set_consumption_storage
from mindroom.tool_jobs.conversation import ConversationKey
from mindroom.tool_jobs.execution_scope import owned_tool_execution
from mindroom.tool_jobs.instances import pin_background_tool_jobs
from mindroom.tool_jobs.notices import (
    JobNotices,
    _job_notice_text,
    _turn_start_job_note,
    job_notice_context,
    turn_start_job_context_message,
)
from mindroom.tool_jobs.runtime import BackgroundOutcome, register_background_runtime
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.toolkits import adapt_callable
from tests.conftest import install_model_providers, make_turn_context
from tests.delegation_helpers import _delegate_runtime_context, _runtime_paths
from tests.fakes.scripted_model import ScriptedModel, ScriptStep, answer, calls, estimate_only_model, tool_call
from tests.identity_helpers import persist_entity_accounts
from tests.test_background_delegation import _prepared_child
from tests.tool_job_helpers import (
    always_owned,
    job_actor,
    job_tool,
    lookup,
    run_job_turn,
    start_delegation_job,
    start_job,
    tool_job_runtime,
    wait_for_status,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

    from mindroom.agent_modes import AgentMode
    from mindroom.llm.messages import Message
    from mindroom.llm.runs import RunRecord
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
            assert "`job_a` (tool_job_a) cancelled" in str(await _turn_start_job_note())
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
            note = await _turn_start_job_note()
            assert note is not None
            assert "`finished`" in note
            assert "`cancelled` (tool_cancelled) cancelled" in note
            # Every attempt of the reply opens with the same note, which its tool results then do not repeat.
            assert await _turn_start_job_note() == note
        assert notices.noticed == {"finished", "cancelled"}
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
            note = await _turn_start_job_note()
        assert note is not None
        assert "`work` (tool_work) interrupted; it may have partly run" in note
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
            note = str(await _turn_start_job_note())
        assert 'job(action="collect")' in note
        assert "cancelled jobs" not in note.lower()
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
            assert await _turn_start_job_note() is None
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
        async def blocking() -> list[Message | None]:
            return [await turn_start_job_context_message() for _attempt in range(2)]

        @owned_tool_execution(enabled=always_owned)
        async def streaming() -> AsyncIterator[Message | None]:
            for _attempt in range(2):
                yield await turn_start_job_context_message()

        with tool_runtime_context(conversation.context):
            first, retry = await blocking()
            # Another reply is told again: only collecting the job acknowledges it.
            streamed_first, streamed_retry = [message async for message in streaming()]
        assert first is not None
        assert "`finished`" in first.get_content_string()
        for message in (retry, streamed_first, streamed_retry):
            assert message is not None
            assert message.content == first.content
    finally:
        await conversation.runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("agent_mode", "blocker"),
    [("standard", None), ("standard", "Waiting for the reviewer's approval."), ("minimal", None)],
    ids=["ended-job", "parent-update", "minimal"],
)
async def test_only_a_standard_reply_opens_with_the_job_note(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agent_mode: AgentMode,
    blocker: str | None,
) -> None:
    """A minimal-mode reply cannot collect jobs, so it leaves them to the agent's next standard reply."""
    conversation = await _conversation(tmp_path)
    install_model_providers(monkeypatch, {"default": estimate_only_model()})
    config, paths = conversation.context.config, conversation.context.runtime_paths
    config.agents["leader"].memory_backend = "none"
    persist_entity_accounts(config, paths)
    item = EnrichmentItem("background_jobs", "Plugin's standing hint", persist=False, minimal_required=True)
    turn = make_turn_context("leader", transient_enrichment_items=(item,))
    try:
        with tool_runtime_context(conversation.context), job_notice_context(JobNotices()):
            assert await turn_start_job_context_message() is None
        if blocker is None:
            await conversation.start("job_a")
            await conversation.end("job_a")
        else:
            _, owner, child = _prepared_child(paths)
            runtime = conversation.runtime
            parked: asyncio.Future[BackgroundOutcome] = asyncio.Future()
            job = await start_delegation_job(runtime, child, owner=owner, operation=lambda: parked)
            await runtime.record_parent_update(
                job.job_id,
                delegation_id=child.delegation_id,
                message=blocker,
                attachment_ids=(),
                kind="blocker",
            )
        with tool_runtime_context(conversation.context), job_notice_context(JobNotices()):
            run = await ai._prepare_agent_run_context(
                replace(turn, agent_mode=agent_mode),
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
                runtime_paths=paths,
                config=config,
                scope_context=None,
                turn_recorder=TurnRecorder(),
            )
            retained, *notices = run.prepared_run.turn.transient
            assert retained.is_turn_context
            assert not is_ephemeral_turn_context(retained)
            assert retained.content == render_transient_context((render_enrichment_block([item]),))
            assert len(notices) == int(agent_mode == "standard")
            if notices:
                [notice] = notices
                assert is_ephemeral_turn_context(notice)
                assert '<item key="background_jobs" cache_policy="volatile">' in notice.get_content_string()
                assert (blocker or "`job_a` (tool_job_a) completed") in notice.get_content_string()
                retry = await turn_start_job_context_message()
                assert retry is not None
                assert retry.content == notice.content
        if blocker is not None:
            with tool_runtime_context(conversation.context), job_notice_context(JobNotices()):
                assert await turn_start_job_context_message() is None  # The previous reply acknowledged it.
    finally:
        await conversation.runtime.shutdown()
