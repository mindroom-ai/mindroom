"""Workflow decisions enter the ordinary reply journal in the original owner's conversation."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from unittest.mock import Mock

import nio
import pytest

from mindroom import reply_lifecycle as rl
from mindroom.event_journal.models import EventKind
from mindroom.message_target import MessageTarget
from mindroom.reply_presentation import decode_presentation, render_body
from mindroom.tool_jobs.follow_ups import next_follow_up_id, workflow_control_follow_up_id
from mindroom.tool_jobs.runtime import BackgroundOutcome
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, UNATTENDED_TURN_RESTRICTIONS, TurnRestrictions
from mindroom.workflow_runs.models import Amendment, WorkflowRunState
from tests.access_schema_support import joined_members_response, with_responder_access
from tests.bot_helpers import unique_room_send_responses
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.journal_membership_helpers import admit_room_membership
from tests.response_runner_helpers import _bot, _noop_typing
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_mocks import install_model_providers, patch_response_runner_module
from tests.test_tool_job_follow_ups import (
    _claim_reply,
    _end_span_for_replay,
    _ended,
    _runner_key,
    _runner_owner,
    _runner_runtime,
    _wait_for_next_turn,
)
from tests.test_workflow_run_store import _run

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.event_journal.replies import AppliedTransition, ReplyStore
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.orchestration.workflow_runtime import WorkflowRuntimeLifecycle
    from mindroom.tool_jobs.conversation_key import ConversationKey
    from mindroom.workflow_runs.models import ControlDecision, WorkflowRun
    from mindroom.workflow_runs.store import WorkflowRunStore


def _seed_decision(store: WorkflowRunStore, key: ConversationKey) -> tuple[WorkflowRun, Amendment]:
    run, _ = store.reserve_run(
        _run(
            agent_name=key.recipient,
            owner_user_id=key.requester_id,
            room_id=key.room_id,
            thread_root_event_id=key.thread_id,
            execution_identity=serialize_tool_execution_identity(_runner_owner(key)),
            owner="different-conversation-resume-job",
            state=WorkflowRunState.RUNNING,
            attempt=2,
            turn_restrictions=TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY})),
        ),
    )
    proposal = Amendment("owner:proposal", run.epoch, key.requester_id, "private reason", "old", "new")
    store.propose_amendment(run.run_id, proposal, "private source", available=True)
    store.decide_amendment(run, proposal.id, "validating", lambda: "private diagnostic")
    return run, proposal


async def _park_goal(bot: AgentBot, key: ConversationKey, *, max_wakes: int) -> None:
    bot.config.defaults.max_automatic_wakes = max_wakes
    goals = bot.orchestrator.event_journal_store().goals
    goal = await goals.start(
        key.room_id,
        key.thread_id,
        owner_entity=key.recipient,
        owner_entity_kind="agent",
        requester_id=key.requester_id,
        objective="finish the original work",
        invocation="earlier",
        reply_id="start",
    )
    assert goal is not None
    assert await goals.change(goal, "wait", "waiting for the workflow")


@pytest.mark.asyncio
async def test_control_follow_up_handoff_survives_interruption_and_runs_without_jobs(  # noqa: PLR0915 - Follow the same decision through admission, replay and delivery.
    tmp_path: Path,
    journal_database: Callable[[], EventJournalStore],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pending journal event, not a job or a particular process, owes this independent turn."""
    bot = _bot(tmp_path, journal_store=journal_database())
    bot.config.agents["general"].tools = ["workflow"]
    unique_room_send_responses(bot.client)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    key = _runner_key(bot)
    runtime = bot.orchestrator._workflow_runtime
    resolver = runtime.script_runtime.resolver
    monkeypatch.setattr(type(resolver), "serving_bot", lambda *_: bot)
    standings = iter([None, True, True])
    monkeypatch.setattr(type(resolver), "is_authorized", lambda *_, **__: next(standings))
    store = runtime.engine.store
    run, proposal = _seed_decision(store, key)
    principal = bot.journal_principal()

    def fail_retirement(_store: object, _decision: ControlDecision) -> None:
        msg = "interrupted after journal admission"
        raise RuntimeError(msg)

    try:
        await runtime._handoff_control_decisions()
        assert not (await principal.pending())
        assert len(store.pending_control_decisions()) == 1
        with monkeypatch.context() as interruption:
            interruption.setattr(type(store), "retire_control_decision", fail_retirement)
            with pytest.raises(RuntimeError, match="after journal admission"):
                await runtime._handoff_control_decisions()
        [event] = await principal.pending()
        assert event.kind is EventKind.JOB_FOLLOW_UP
        assert (event.room_id, event.thread_id, event.source["requester_id"]) == (
            key.room_id,
            key.thread_id,
            key.requester_id,
        )
        assert "silent" not in event.source
        assert "private" not in repr(event.source)
        await runtime._handoff_control_decisions()
        assert (await principal.pending()) == (event,)
        assert store.pending_control_decisions() == []
        assert store.get_run(run.run_id).finished_at is None
    finally:
        store.close()

    await _park_goal(bot, key, max_wakes=0)
    interrupted, span = await _claim_reply(principal, key, event.event_id)
    await _end_span_for_replay(principal, span)
    await bot._take_over_replies()
    model = ScriptedModel([answer("The amendment was rejected.")])
    install_model_providers(monkeypatch, {"default": model})
    _wait_for_next_turn(runner, key, requester_id=key.requester_id)
    with patch_response_runner_module(typing_indicator=_noop_typing):
        await runner._run_job_follow_up(event)
        await runner._run_job_follow_up(event)
    [request] = model.requests
    assert not request.tools
    assert any(
        all(text in msg.get_content_string() for text in ("rejected", run.run_id, proposal.id))
        for msg in request.messages
    )
    reply = await principal.replies.for_sources((event.event_id,))
    assert reply is not None
    assert (reply.reply_id, reply.state) == (interrupted.reply_id, rl.ReplyState.COMPLETED)
    assert decode_presentation(reply.presentation).turn_restrictions == TurnRestrictions(
        UNATTENDED_TURN_RESTRICTIONS.denied | run.turn_restrictions.denied,
        no_tools=True,
    )
    assert not await principal.is_pending(event.event_id)
    goal = await bot.orchestrator.event_journal_store().goals.get(key.room_id, key.thread_id)
    assert goal is not None
    assert (goal.status, goal.auto_wake_count, goal.bound_reply_id) == ("waiting", 0, "start")


@pytest.mark.asyncio
@pytest.mark.parametrize("revocation", ["before-admission", "after-admission", "stop"])
async def test_control_follow_up_does_not_answer_after_revocation_or_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    revocation: str,
) -> None:
    """A durably queued result is not permission to start a new reply."""
    bot = _bot(tmp_path)
    bot.config.agents["general"].tools = ["workflow"]
    await bot._take_over_replies()
    runtime = bot.orchestrator._workflow_runtime
    resolver = runtime.script_runtime.resolver
    monkeypatch.setattr(type(resolver), "serving_bot", lambda *_: bot)
    monkeypatch.setattr(type(resolver), "is_authorized", lambda *_, **__: True)
    principal = bot.journal_principal()
    key = _runner_key(bot)
    try:
        _seed_decision(runtime.engine.store, key)
        if revocation == "before-admission":
            bot.config.agents["general"].tools = []
        await runtime._handoff_control_decisions()
        assert runtime.engine.store.pending_control_decisions() == []
    finally:
        runtime.engine.store.close()
    if revocation == "before-admission":
        assert not await principal.pending()
        return
    [event] = await principal.pending()
    if revocation == "stop":
        reply, span = await _claim_reply(principal, key, event.event_id)
        await principal.replies.decide(
            reply_id=reply.reply_id,
            span_id=span.span_id,
            decide=lambda row, owner: rl.stop(row, owner, rl.StopFacts(99, span_live=False), now_ns=100),
        )
    else:
        bot.config.agents["general"].tools = []
    runner = unwrap_extracted_collaborator(bot._response_runner)
    stream = Mock(side_effect=AssertionError("No model turn may run"))
    with patch_response_runner_module(stream_agent_response=stream, typing_indicator=_noop_typing):
        await runner._run_job_follow_up(event)
    stream.assert_not_called()
    assert not await principal.is_pending(event.event_id)


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("rejoin", [False, True], ids=["departed", "rejoined"])
async def test_departure_retires_a_control_report_before_it_can_claim(
    tmp_path: Path,
    journal_database: Callable[[], EventJournalStore],
    monkeypatch: pytest.MonkeyPatch,
    *,
    rejoin: bool,
) -> None:
    """An explicit requester grant cannot carry a decision across the bot's room membership."""
    bot = _bot(tmp_path, journal_store=journal_database())
    bot.config.agents["general"].tools = ["workflow"]
    key = _runner_key(bot)
    with_responder_access(bot.config, key.recipient, users=[key.requester_id])
    await bot._take_over_replies()
    unique_room_send_responses(bot.client)
    principal = bot.journal_principal()
    await admit_room_membership(principal, key.room_id, "join")
    decision_id = workflow_control_follow_up_id("run", "proposal")
    await bot.admit_job_follow_up(key, decision_id, workflow_control="The amendment was rejected.")
    await bot.admit_job_follow_up(key, "job-follow-up:ordinary")
    decision = await principal.load_event(decision_id)
    assert decision is not None
    claim = type(principal.replies).claim
    pending_after_departure: list[bool] = []

    async def depart_before_claim(
        replies: ReplyStore,
        request: rl.ClaimRequest,
        *,
        existing_event_id: str | None = None,
        memory_claim: tuple[str, frozenset[str]] | None = None,
    ) -> AppliedTransition:
        await admit_room_membership(principal, key.room_id, "leave")
        pending_after_departure.append(await principal.is_pending(decision_id))
        if rejoin:
            await admit_room_membership(principal, key.room_id, "join")
        return await claim(replies, request, existing_event_id=existing_event_id, memory_claim=memory_claim)

    monkeypatch.setattr(type(principal.replies), "claim", depart_before_claim)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    stream = Mock(side_effect=AssertionError("A departed decision cannot start a model turn"))
    with patch_response_runner_module(stream_agent_response=stream, typing_indicator=_noop_typing):
        await runner._run_job_follow_up(decision)
    assert await principal.replies.for_sources((decision_id,)) is None
    stream.assert_not_called()
    assert pending_after_departure == [False]
    assert await principal.is_pending("job-follow-up:ordinary")


@pytest.mark.asyncio
@pytest.mark.parametrize("max_wakes", [0, 1], ids=["exhausted", "available"])
async def test_control_report_leaves_the_ordinary_job_wake_for_a_waiting_goal(  # noqa: PLR0915 - Follow both sources into the same conversation.
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    max_wakes: int,
) -> None:
    """A racing report delivers its decision but never consumes another wake's work or budget."""
    bot = _bot(tmp_path)
    bot.config.agents["general"].tools = ["workflow"]
    await bot._take_over_replies()
    unique_room_send_responses(bot.client)
    principal, key = bot.journal_principal(), _runner_key(bot)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    jobs = await _runner_runtime(bot, tmp_path)
    runtime = bot.orchestrator._workflow_runtime
    resolver = runtime.script_runtime.resolver
    monkeypatch.setattr(type(resolver), "serving_bot", lambda *_: bot)
    monkeypatch.setattr(type(resolver), "is_authorized", lambda *_, **__: True)
    try:
        _seed_decision(runtime.engine.store, key)
        await runtime._handoff_control_decisions()
        [decision] = await principal.pending()
        owner = bot.tool_runtime_support.build_execution_identity(
            target=MessageTarget.resolve(key.room_id, key.thread_id, None),
            user_id=key.requester_id,
        )
        await _ended(jobs, "ordinary-job-id", BackgroundOutcome("completed", "ordinary job report"), owner=owner)
        ended = await jobs.ended_jobs(key)
        ordinary_id = next_follow_up_id(key, ended)
        await bot.admit_job_follow_up(key, ordinary_id)
        ordinary = await principal.load_event(ordinary_id)
        assert ordinary is not None
        await _park_goal(bot, key, max_wakes=max_wakes)
        model = ScriptedModel(
            [
                answer("The proposal was rejected."),
                calls(tool_call("job", "collect-ended", action="collect")),
                *([calls(tool_call("complete_goal", "finish", status="achieved"))] if max_wakes else []),
                answer("The other job finished."),
            ],
        )
        install_model_providers(monkeypatch, {"default": model})
        goals = bot.orchestrator.event_journal_store().goals
        with patch_response_runner_module(typing_indicator=_noop_typing):
            await runner._run_job_follow_up(decision)
            [report] = model.requests
            assert not report.tools
            assert any("amendment" in msg.get_content_string() for msg in report.messages)
            assert all(ended[0].job_id not in msg.get_content_string() for msg in report.messages)
            assert await principal.approvals.approval_continuation_for_source(decision.event_id) is None
            delivered = await principal.replies.for_sources((decision.event_id,))
            assert delivered is not None
            assert delivered.confirmed
            assert render_body(decode_presentation(delivered.presentation))[0] == "The proposal was rejected."
            assert [job.job_id for job in await jobs.ended_jobs(key)] == [ended[0].job_id]
            waiting = await goals.get(key.room_id, key.thread_id)
            assert waiting is not None
            assert (waiting.status, waiting.auto_wake_count, waiting.bound_reply_id) == ("waiting", 0, "start")
            await runner._run_job_follow_up(ordinary)
        goal = await goals.get(key.room_id, key.thread_id)
        reply = await principal.replies.for_sources((ordinary_id,))
        assert goal is not None
        assert reply is not None
        assert decode_presentation(reply.presentation).turn_restrictions == UNATTENDED_TURN_RESTRICTIONS
        if max_wakes:
            assert "complete_goal" in {tool.name for tool in model.requests[1].tools}
            assert (goal.status, goal.auto_wake_count, goal.bound_reply_id) == ("completed", 1, reply.reply_id)
        else:
            assert len(model.requests) == 1
            assert (goal.status, goal.reason, goal.auto_wake_count) == ("paused", "wake_limit", 0)
            assert [job.job_id for job in await jobs.ended_jobs(key)] == [ended[0].job_id]
            # Once paused, a later ordinary wake can report both jobs without continuing the goal.
            await _ended(jobs, "later-job", BackgroundOutcome("completed", "another result"), owner=owner)
            await bot.admit_job_follow_up(key, next_follow_up_id(key, await jobs.ended_jobs(key)))
            [later] = await principal.pending()
            with patch_response_runner_module(typing_indicator=_noop_typing):
                await runner._run_job_follow_up(later)
        assert any(
            msg.tool_call_id == "collect-ended" and "ordinary job report" in msg.get_content_string()
            for msg in model.requests[-1].messages
        )
        assert await jobs.ended_jobs(key) == ()
        assert not await principal.pending()
    finally:
        runtime.engine.store.close()
        await jobs.shutdown()


async def _publish_room_access(
    bot: AgentBot,
    key: ConversationKey,
    pending: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orchestrator = bot.orchestrator
    if pending == "first-sync":
        bot._first_sync_done = True
        await orchestrator.handle_bot_ready(bot)
        return
    client = bot.client
    assert client is not None
    monkeypatch.setattr(client.joined_rooms, "return_value", nio.JoinedRoomsResponse(rooms=[key.room_id]))
    monkeypatch.setattr(client.joined_members, "return_value", joined_members_response(key.room_id, key.requester_id))
    membership_sync = orchestrator.agent_reply_membership_sync
    membership_sync.observer_loop_started(bot.config, client.user_id)
    membership_sync.observer_frame_settled(client.user_id)
    assert await orchestrator.refresh_agent_reply_memberships() == "published"


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("pending", ["decision", "first-sync", "reply-grant"])
async def test_workflow_feedback_runs_when_decision_and_room_access_are_ready(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pending: str,
) -> None:
    """Handoff needs both the durable decision and current room access, whichever becomes ready last."""
    bot = _bot(tmp_path)
    bot.config.agents["general"].tools = ["workflow"]
    orchestrator = bot.orchestrator
    orchestrator._runtime_ready_event.clear()  # Startup still holds journal dispatch.
    runtime = orchestrator._workflow_runtime
    scripts = runtime.script_runtime
    key = _runner_key(bot)
    bot.running = True
    bot._first_sync_done = pending != "first-sync"
    client = bot.client
    assert client is not None
    client.rooms[key.room_id] = nio.MatrixRoom(key.room_id, client.user_id)
    if pending != "reply-grant":
        with_responder_access(bot.config, key.recipient, users=[key.requester_id])
    runtime.views = None
    scripts._started = True  # Only drive the existing maintenance coroutine; no worker or gateway is needed.
    scripts.reconcile_interval_seconds = 3600
    store = runtime.engine.store
    drained: asyncio.Queue[None] = asyncio.Queue()
    handoff = type(runtime)._handoff_control_decisions

    async def confirm_pass(runtime: WorkflowRuntimeLifecycle) -> None:
        await handoff(runtime)
        drained.put_nowait(None)

    monkeypatch.setattr(type(runtime), "_handoff_control_decisions", confirm_pass)
    task = asyncio.create_task(scripts._maintenance_loop())
    try:
        if pending != "decision":
            run, _ = await asyncio.to_thread(_seed_decision, store, key)
        await runtime.start()
        await asyncio.wait_for(drained.get(), timeout=SETTLE_TIMEOUT_SECONDS)
        assert not await bot.journal_principal().pending()
        if pending == "decision":
            run, _ = await asyncio.to_thread(_seed_decision, store, key)
        else:
            assert len(store.pending_control_decisions()) == 1
            await _publish_room_access(bot, key, pending, monkeypatch)
        await asyncio.wait_for(drained.get(), timeout=SETTLE_TIMEOUT_SECONDS)
        [event] = await bot.journal_principal().pending()
        assert event.kind is EventKind.JOB_FOLLOW_UP
        assert event.source["workflow_control"].startswith(f"Workflow {run.run_id}, amendment ")
        assert store.get_run(run.run_id).state == WorkflowRunState.RUNNING
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        scripts._started = False
        await runtime.shutdown()
        await runtime.close_store()
