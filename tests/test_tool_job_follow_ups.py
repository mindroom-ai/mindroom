"""Background jobs a reply did not collect get a follow-up turn of their own, which posts a new message."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import nio
import pytest

from mindroom import reply_lifecycle as rl
from mindroom.attachments.storage import register_local_attachment
from mindroom.coalescing.batch import PreparedTurn, active_follow_up_coalescing_key, build_prepared_turn
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.contacts import ContactsConfig
from mindroom.config.main import Config
from mindroom.config.personal_agents import PersonalAgentInstance
from mindroom.constants import EXACT_MENTIONS_KEY, TURN_RESTRICTIONS_KEY
from mindroom.contacts.store import ContactParty, ContactRecord, ContactSide, update_contacts
from mindroom.custom_tools.job import JobTools
from mindroom.delegation.parent_updates import undelivered_updates
from mindroom.dispatch_handoff import PreparedIngress
from mindroom.dispatch_source import (
    ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND,
    MESSAGE_SOURCE_KIND,
    REACTIVE_TRIGGER_SOURCE_KIND,
    SILENT_SCHEDULE_SOURCE_KIND,
)
from mindroom.entity_resolution import current_entity_id
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.event_journal.store import EventJournalStore
from mindroom.history.session_context import ScopeSessionContext
from mindroom.history.types import HistoryScope
from mindroom.llm.messages import Message
from mindroom.matrix.provenance import stamped
from mindroom.matrix_content_keys import CONVERSATION_CONTENT_KEY
from mindroom.reply_presentation import Presentation, encode_presentation
from mindroom.reply_scope import SpanHandle, SpanSlot, _current_slot
from mindroom.response_lifecycle import ResponseLifecycleCoordinator, _Conversation
from mindroom.response_sources import Owned, ResponseSources, Unclaimed, UnclaimedReason
from mindroom.response_turn import (
    AttemptResolved,
    CompletedAttempt,
    TurnAdapter,
    TurnContinuationRunState,
    TurnSinks,
    stream_response_turn,
)
from mindroom.session_storage.store import ConversationStore
from mindroom.thread_utils import history_mentioned_user_ids
from mindroom.tool_jobs.client_cancel import JobCancelRequest, cancel_jobs_command, cancel_room_jobs
from mindroom.tool_jobs.conversation import current_source_turn
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.follow_ups import (
    _FOLLOW_UP_LIMIT,
    _follow_up_event_id,
    _follow_up_streak,
    follow_up_envelope,
    follow_up_event,
    follow_up_key,
)
from mindroom.tool_jobs.instances import pin_background_tool_jobs
from mindroom.tool_jobs.notices import JobNotices, job_notice_context, job_notice_hook, turn_start_job_context_messages
from mindroom.tool_jobs.runtime import (
    JOB_TURN_RESTRICTIONS_KEY,
    BackgroundOutcome,
    JobUnavailableError,
    parent_channel,
    register_background_runtime,
)
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.turn_origin import TurnIntent
from mindroom.turn_policy import DispatchPlan, ResponseAction, TurnPolicy
from mindroom.turn_record import TurnRecord
from mindroom.turn_restrictions import (
    AUTOMATION_WRITE_CAPABILITY,
    SCRIPT_CHECK_WRITE_CAPABILITY,
    SLACK_WRITE_CAPABILITY,
    TurnRestrictions,
)
from mindroom.turn_store import TurnClaim
from mindroom.workers.runtime import idle_worker_cleanup_owner
from tests.access_schema_support import with_current_room_member_access
from tests.auxiliary_shell_helpers import route_scratch, scratch_config, scratch_runtime_paths
from tests.bot_helpers import unique_room_send_responses
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import persist_entity_accounts
from tests.response_runner_helpers import _bot, _envelope, _noop_typing, _target
from tests.runtime_fixture_helpers import bind_runtime_paths, test_runtime_paths
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_inputs import make_pending_event, message_origin
from tests.support.turn_mocks import install_model_providers, make_turn_context, patch_response_runner_module
from tests.test_named_workers import _FakeBackend, _retired
from tests.test_sandbox_proxy import _recording_client_class
from tests.tool_job_helpers import (
    awaiting_approval,
    completed_delegation_job,
    intercept_job_saves,
    job_context,
    job_coordinator,
    job_owner,
    start_job,
    tool_job_runtime,
    wait_for_status,
)
from tests.turn_dispatch_helpers import nothing_else_queued

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.event_journal.models import JournalEvent
    from mindroom.event_journal.store import PrincipalStore
    from mindroom.response_lifecycle import QueuedHumanNoticeReservation
    from mindroom.response_runner import ResponseRunner
    from mindroom.response_turn import ResponseTurnContext, TurnRunState
    from mindroom.tool_jobs.runtime import ToolJobRuntime
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

pytestmark = pytest.mark.asyncio

_AUTOMATION = TurnRestrictions(denied=frozenset({AUTOMATION_WRITE_CAPABILITY}))
_SLACK = TurnRestrictions(denied=frozenset({SLACK_WRITE_CAPABILITY}))
_BOTH = TurnRestrictions.combine((_AUTOMATION, _SLACK))
_NONE = TurnRestrictions()
_SCRIPT_CHECK = TurnRestrictions(frozenset({SCRIPT_CHECK_WRITE_CAPABILITY}))


def _mock_scope() -> ScopeSessionContext:
    return ScopeSessionContext(
        scope=HistoryScope(kind="agent", scope_id="general"),
        storage=MagicMock(spec=ConversationStore),
        session=None,
        session_id="session-1",
        storage_factory=lambda: MagicMock(spec=ConversationStore),
    )


async def _drive_jobs_turn(
    attempt: Callable[[TurnRunState, TurnContinuationRunState], AsyncIterator[AttemptResolved]],
    *,
    prompt: str = "hello",
    load_scope: Callable[[], ScopeSessionContext] = _mock_scope,
    **ctx_overrides: object,
) -> str:
    """Run one background-jobs turn of ``attempt`` through the turn driver and return its text."""
    adapter = TurnAdapter[str](
        load_scope=load_scope,
        run_attempt=attempt,
        make_text_chunk=str,
        user_message=prompt,
        unexpected_error_text=str,
    )
    ctx = replace(make_turn_context(**ctx_overrides), background_tool_jobs=True, run_id="run-1")
    return "".join(
        [chunk async for chunk in stream_response_turn(ctx, adapter, TurnSinks())],
    )


def _key(owner: ToolExecutionIdentity) -> ConversationKey:
    assert owner.room_id is not None
    assert owner.requester_id is not None
    return ConversationKey(
        recipient=owner.recipient,
        room_id=owner.room_id,
        thread_id=owner.resolved_thread_id,
        requester_id=owner.requester_id,
        silent=False,
    )


async def _ended(
    runtime: ToolJobRuntime,
    job_id: str,
    outcome: BackgroundOutcome,
    *,
    owner: ToolExecutionIdentity | None = None,
    source_event_id: str | None = None,
    reply_id: str | None = None,
    tool_name: str | None = None,
    kind: str = "tool",
    adapter: dict[str, object] | None = None,
    source_kind: str = MESSAGE_SOURCE_KIND,
    silent: bool = False,
) -> None:
    """Start a job that ends with ``outcome`` at once, as the turn ``source_event_id`` started it."""

    async def operation() -> BackgroundOutcome:
        return outcome

    await start_job(
        runtime,
        job_id,
        tool_name=tool_name or f"tool_{job_id}",
        depth=0,
        kind=kind,
        adapter={} if adapter is None else adapter,
        owner=owner or job_owner(),
        operation=operation,
        source_event_id=source_event_id,
        reply_id=reply_id,
        source_kind=source_kind,
        silent=silent,
    )
    await wait_for_status(runtime, job_id, outcome.status)


def _admitting_bot() -> MagicMock:
    bot = MagicMock()
    bot.admit_job_follow_up = AsyncMock()
    return bot


async def test_jobs_ending_together_share_one_follow_up(tmp_path: Path) -> None:
    """Two jobs that ended in one conversation make one follow-up."""
    runtime = await tool_job_runtime(tmp_path)
    bot = _admitting_bot()
    coordinator = job_coordinator(tmp_path, runtime, bot)
    try:
        await _ended(runtime, "job_a", BackgroundOutcome("completed", "a"))
        await _ended(runtime, "job_b", BackgroundOutcome("failed", "b"))
        await coordinator._admit_follow_ups(runtime)
        key, follow_up_id = bot.admit_job_follow_up.await_args.args
        assert key == _key(job_owner())
        jobs = [job for job in runtime.retained_jobs() if job.job_id in {"job_a", "job_b"}]
        assert follow_up_id == _follow_up_event_id(key, jobs, 1)
        assert _follow_up_streak(follow_up_id) == 1
    finally:
        await runtime.shutdown()


@pytest.mark.parametrize("restart", [False, True])
async def test_services_never_enter_follow_up_or_held_queue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    restart: bool,
) -> None:
    """Neither clean exit nor crash recovery queues services, even those started at the follow-up limit."""
    runtime = await tool_job_runtime(tmp_path)
    key = _key(job_owner())

    def lose_outcome(job: dict[str, object], _payload: object) -> None:
        if restart and job["status"] == "completed":
            msg = "process died before saving outcome"
            raise OSError(msg)

    with monkeypatch.context() as patch_save:
        intercept_job_saves(patch_save, before=lose_outcome)
        for streak in (0, _FOLLOW_UP_LIMIT):
            await _ended(
                runtime,
                f"service-{streak}",
                BackgroundOutcome("completed", "server exited"),
                source_event_id=_follow_up_event_id(key, [], streak),
                adapter={"service": True},
            )
    if restart:
        await runtime.close_journal()
        runtime = await tool_job_runtime(tmp_path)
        await runtime.recover()
    try:
        status = "interrupted" if restart else "completed"
        assert [(job.status, job.is_service) for job in runtime.retained_jobs()] == [(status, True)] * 2
        assert runtime.follow_up_candidate_revisions() == {}
        bot = _admitting_bot()
        with patch(_SEND, AsyncMock()) as send:
            await job_coordinator(tmp_path, runtime, bot)._admit_follow_ups(runtime)
            bot.admit_job_follow_up.assert_not_awaited()
            send.assert_not_awaited()
    finally:
        await runtime.shutdown()


@pytest.mark.parametrize("route", ["jobs_bar", "cancel_all", "stop", "agent_left"])
async def test_no_cancel_starts_a_follow_up(tmp_path: Path, route: str) -> None:
    """Whoever cancelled already knows, so no cancel starts a model turn; the next notice or turn tells the agent.

    The routes: the jobs bar's ✕, its Stop all or `!cancel_job all`, a Stop or regenerating edit of the reply that
    started the jobs, and the agent leaving the room.
    """
    runtime = await tool_job_runtime(tmp_path)
    bot = _admitting_bot()
    coordinator = job_coordinator(tmp_path, runtime, bot)
    owner = job_owner()
    assert owner.room_id is not None
    try:
        for job_id in ("job_a", "job_b"):
            await start_job(
                runtime,
                job_id,
                tool_name=f"tool_{job_id}",
                depth=0,
                adapter={},
                owner=owner,
                operation=partial(awaiting_approval, runtime, job_id),
                reply_id="reply",
            )
            await wait_for_status(runtime, job_id, "awaiting_approval")
        if route == "jobs_bar":
            await runtime.request_cancel("job_a")
            await runtime.request_cancel("job_b")
        elif route == "cancel_all":
            await cancel_jobs_command(
                runtime,
                room_id=owner.room_id,
                request=JobCancelRequest(job_id=None, thread_id=None),
                may_cancel=lambda _job: True,
            )
        elif route == "stop":
            await runtime.cancel_stopped_reply("reply")
        else:
            await cancel_room_jobs(runtime, agent_name=owner.recipient, room_id=owner.room_id)
        for job_id in ("job_a", "job_b"):
            await wait_for_status(runtime, job_id, "cancelled")
        await coordinator._admit_follow_ups(runtime)
        bot.admit_job_follow_up.assert_not_awaited()
    finally:
        await runtime.shutdown()


async def test_a_silent_triggers_jobs_get_a_silent_follow_up(tmp_path: Path) -> None:
    """Work a silent trigger started gets a silent follow-up that does not yield to a waiting human message."""
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    key = replace(_runner_key(bot), silent=True)
    owner = _runner_owner(key)
    runtime = await _runner_runtime(bot, tmp_path)
    admitting = _admitting_bot()
    admitting.journal_principal.return_value = bot.journal_principal()
    coordinator = job_coordinator(tmp_path, runtime, admitting)
    try:
        await _ended(
            runtime,
            "job_a",
            BackgroundOutcome("completed", "a"),
            owner=owner,
            source_kind=REACTIVE_TRIGGER_SOURCE_KIND,
            silent=True,
        )
        await coordinator._admit_follow_ups(runtime)
        admitting.admit_job_follow_up.assert_awaited_once()
        admitted_key, follow_up_id = admitting.admit_job_follow_up.await_args.args
        assert admitted_key == key
        assert follow_up_id != _follow_up_event_id(replace(key, silent=False), await runtime.ended_jobs(key), 1)
        event = await _follow_up(bot.journal_principal(), key, follow_up_id)
        assert follow_up_key(event, key.recipient) == key
        # Replay of pre-change journal rows without ``silent`` defaults to non-silent.
        legacy = replace(event, source={"requester_id": key.requester_id})
        assert follow_up_key(legacy, key.recipient) == replace(key, silent=False)
        request = runner._job_follow_up_request(key, follow_up_id)
        assert request.response_envelope.origin.silent
        assert request.response_envelope.origin.intent is TurnIntent.JOB_FOLLOW_UP
        assert request.allows_no_report
        assert request.prompt == bot.config.get_prompt("BACKGROUND_JOBS_SILENT_FOLLOW_UP_PROMPT")
        _wait_for_next_turn(runner, key, requester_id=key.requester_id)
        assert await runner._follow_up_due(request)
    finally:
        await runtime.shutdown()


async def test_silent_follow_ups_stop_at_the_limit_without_posting_a_held_notice(tmp_path: Path) -> None:
    """Silent follow-ups share the streak cap but never post a visible pause notice."""
    runtime = await tool_job_runtime(tmp_path)
    bot = _admitting_bot()
    coordinator = job_coordinator(tmp_path, runtime, bot)
    key = replace(_key(job_owner()), silent=True)
    try:
        with patch(_SEND, AsyncMock()) as send:
            await _ended(
                runtime,
                "capped_silent",
                BackgroundOutcome("completed", "a"),
                source_event_id=_follow_up_event_id(key, [], _FOLLOW_UP_LIMIT),
                source_kind=SILENT_SCHEDULE_SOURCE_KIND,
            )
            await coordinator._admit_follow_ups(runtime)
            bot.admit_job_follow_up.assert_not_awaited()
            send.assert_not_awaited()
    finally:
        await runtime.shutdown()


async def test_jobs_the_requester_may_no_longer_access_get_no_follow_up(tmp_path: Path) -> None:
    """A job whose requester lost access to the agent is reported to nobody."""
    allowed = True
    runtime = await tool_job_runtime(tmp_path, grant=lambda _job: "allowed" if allowed else "denied")
    bot = _admitting_bot()
    coordinator = job_coordinator(tmp_path, runtime, bot)
    try:
        await _ended(runtime, "job_a", BackgroundOutcome("completed", "a"))
        allowed = False
        await coordinator._admit_follow_ups(runtime)
        bot.admit_job_follow_up.assert_not_awaited()
    finally:
        await runtime.shutdown()


async def test_follow_ups_stop_after_twenty_in_a_row_without_a_human_message(tmp_path: Path) -> None:
    """Work a follow-up turn started counts one more in a row; work a human message started starts over."""
    runtime = await tool_job_runtime(tmp_path)
    bot = _admitting_bot()
    coordinator = job_coordinator(tmp_path, runtime, bot)
    assert coordinator._journal is not None
    principal = coordinator._journal.principal("@mindroom_parent:test")
    bot.journal_principal = MagicMock(return_value=principal)
    owner = job_owner()
    key = _key(owner)
    try:
        last = _follow_up_event_id(key, [], _FOLLOW_UP_LIMIT)
        await _ended(runtime, "from_the_last", BackgroundOutcome("completed", "a"), source_event_id=last)
        await coordinator._admit_follow_ups(runtime)
        bot.admit_job_follow_up.assert_not_awaited()

        before = _follow_up_event_id(key, [], _FOLLOW_UP_LIMIT - 1)
        other = replace(owner, requester_id="@bob:example.org")
        await _ended(
            runtime,
            "from_the_one_before",
            BackgroundOutcome("completed", "b"),
            owner=other,
            source_event_id=before,
        )
        await _ended(
            runtime,
            "from_a_human",
            BackgroundOutcome("completed", "c"),
            owner=replace(owner, requester_id="@carol:example.org"),
            source_event_id="$human",
        )
        await coordinator._admit_follow_ups(runtime)
        streaks = {
            call.args[0].requester_id: _follow_up_streak(call.args[1])
            for call in bot.admit_job_follow_up.await_args_list
        }
        assert streaks == {"@bob:example.org": _FOLLOW_UP_LIMIT, "@carol:example.org": 1}
    finally:
        await runtime.shutdown()


async def test_a_job_a_finished_follow_up_started_gets_its_own_follow_up(tmp_path: Path) -> None:
    """A follow-up's turn that started work and settled still counts once, so that work is followed up in turn."""
    runtime = await tool_job_runtime(tmp_path)
    bot = _admitting_bot()
    coordinator = job_coordinator(tmp_path, runtime, bot)
    assert coordinator._journal is not None
    principal = coordinator._journal.principal("@mindroom_parent:test")
    bot.journal_principal = MagicMock(return_value=principal)
    try:
        await _ended(runtime, "first", BackgroundOutcome("completed", "a"), source_event_id="$human")
        await coordinator._admit_follow_ups(runtime)
        first_key, first_id, *_ = bot.admit_job_follow_up.await_args.args
        await principal.admit(follow_up_event(first_key, first_id, sender_id="@mindroom_parent:test", now_ms=1))
        collected = await runtime.wait("first", owner=job_owner(), depth=0, timeout=0)
        await runtime.acknowledge_wait("first", collected.claim)
        await principal.settle(first_id)
        await _ended(runtime, "second", BackgroundOutcome("completed", "b"), source_event_id=first_id)
        await coordinator._admit_follow_ups(runtime)
        assert bot.admit_job_follow_up.await_count == 2
        _key_arg, second_id = bot.admit_job_follow_up.await_args.args
        assert _follow_up_streak(second_id) == 2
    finally:
        await runtime.shutdown()


async def test_a_capped_job_does_not_hold_back_a_later_one(tmp_path: Path) -> None:
    """A job past the follow-up limit waits for a human message; a job a human message started is still followed up."""
    runtime = await tool_job_runtime(tmp_path)
    bot = _admitting_bot()
    coordinator = job_coordinator(tmp_path, runtime, bot)
    assert coordinator._journal is not None
    principal = coordinator._journal.principal("@mindroom_parent:test")
    bot.journal_principal = MagicMock(return_value=principal)
    key = _key(job_owner())
    try:
        last = _follow_up_event_id(key, [], _FOLLOW_UP_LIMIT)
        await _ended(runtime, "capped", BackgroundOutcome("completed", "a"), source_event_id=last)
        await _ended(runtime, "fresh", BackgroundOutcome("completed", "b"), source_event_id="$human")
        await coordinator._admit_follow_ups(runtime)
        bot.admit_job_follow_up.assert_awaited_once()
        _key_arg, follow_up_id = bot.admit_job_follow_up.await_args.args
        fresh = [job for job in runtime.retained_jobs() if job.job_id == "fresh"]
        assert follow_up_id == _follow_up_event_id(key, fresh, 1)
    finally:
        await runtime.shutdown()


_SEND = "mindroom.orchestration.tool_job_runtime.send_message_result"


async def test_jobs_the_limit_holds_get_one_notice_of_the_agent(tmp_path: Path) -> None:
    """Jobs only the limit holds post one notice, which later passes of the process do not post again."""
    runtime = await tool_job_runtime(tmp_path)
    bot = _admitting_bot()
    coordinator = job_coordinator(tmp_path, runtime, bot)
    key = _key(job_owner())
    last = _follow_up_event_id(key, [], _FOLLOW_UP_LIMIT)
    try:
        with patch(_SEND, AsyncMock()) as send:
            await _ended(
                runtime,
                "capped",
                BackgroundOutcome("completed", "a"),
                source_event_id=last,
                adapter={JOB_TURN_RESTRICTIONS_KEY: _BOTH.to_dict()},
            )
            await _ended(runtime, "cancelled", BackgroundOutcome("cancelled"), source_event_id=last)
            await coordinator._admit_follow_ups(runtime)
            await coordinator._admit_follow_ups(runtime)
            bot.admit_job_follow_up.assert_not_awaited()
            send.assert_awaited_once()
            client, room_id, content = send.await_args.args
            assert (client, room_id) == (bot.client, key.room_id)
            assert send.await_args.kwargs["operation"] == "send_job_hold"
            assert send.await_args.kwargs["transaction_id"] == _follow_up_event_id(
                key,
                [job for job in runtime.retained_jobs() if job.job_id == "capped"],
                0,
            )
            assert content["msgtype"] == "m.text"
            assert content[CONVERSATION_CONTENT_KEY] is True
            assert content[EXACT_MENTIONS_KEY] is True
            assert stamped(content, send.await_args.kwargs["provenance"])[TURN_RESTRICTIONS_KEY] == _BOTH.to_dict()
            assert content["m.mentions"] == {"user_ids": [key.requester_id]}
            assert content["m.relates_to"]["event_id"] == key.thread_id
            assert content["body"] == (
                f"{key.requester_id} ⏸️ 1 background job finished while I was paused after "
                "20 automatic follow-ups in a row without a message from you: `tool_capped` (capped). "
                "Reply here to let me continue."
            )
            assert (
                f'<a href="https://matrix.to/#/{key.requester_id}">{key.requester_id}</a>' in content["formatted_body"]
            )
    finally:
        await runtime.shutdown()


async def test_a_room_level_hold_is_a_conversation_notice(tmp_path: Path) -> None:
    """Outside a thread the notice is marked as a conversation, so thread lists show it, and counts every held job."""
    runtime = await tool_job_runtime(tmp_path)
    bot = _admitting_bot()
    coordinator = job_coordinator(tmp_path, runtime, bot)
    owner = replace(job_owner(), resolved_thread_id=None)
    last = _follow_up_event_id(_key(owner), [], _FOLLOW_UP_LIMIT)
    try:
        with patch(_SEND, AsyncMock()) as send:
            for job_id in ("capped_a", "capped_b"):
                await _ended(runtime, job_id, BackgroundOutcome("completed", "a"), owner=owner, source_event_id=last)
            await coordinator._admit_follow_ups(runtime)
            content = send.await_args.args[2]
            assert "m.relates_to" not in content
            assert content[CONVERSATION_CONTENT_KEY] is True
            assert content["body"].startswith(f"{owner.requester_id} ⏸️ 2 background jobs finished")
            assert "`tool_capped_a` (capped_a), `tool_capped_b` (capped_b)" in content["body"]
    finally:
        await runtime.shutdown()


async def test_a_job_the_requester_may_not_access_does_not_hide_the_notice(tmp_path: Path) -> None:
    """A below-limit job whose grant went after its follow-up was admitted leaves the held job's notice to be sent."""
    allowed = True
    runtime = await tool_job_runtime(
        tmp_path,
        grant=lambda job: "allowed" if allowed or job.job_id == "capped" else "denied",
    )
    bot = _admitting_bot()
    coordinator = job_coordinator(tmp_path, runtime, bot)
    key = _key(job_owner())
    try:
        with patch(_SEND, AsyncMock()) as send:
            await _ended(runtime, "denied", BackgroundOutcome("completed", "b"), source_event_id="$human")
            await coordinator._admit_follow_ups(runtime)
            bot.admit_job_follow_up.assert_awaited_once()
            allowed = False
            last = _follow_up_event_id(key, [], _FOLLOW_UP_LIMIT)
            await _ended(runtime, "capped", BackgroundOutcome("completed", "a"), source_event_id=last)
            await coordinator._admit_follow_ups(runtime)
            await coordinator._admit_follow_ups(runtime)
            bot.admit_job_follow_up.assert_awaited_once()
            send.assert_awaited_once()
    finally:
        await runtime.shutdown()


async def test_a_notice_is_not_sent_again_after_its_jobs_were_out_of_reach_for_a_while(tmp_path: Path) -> None:
    """A held job that is briefly out of reach, as while a waiter claims it, keeps its sent notice from repeating."""
    denied: set[str] = set()
    runtime = await tool_job_runtime(tmp_path, grant=lambda job: "denied" if job.job_id in denied else "allowed")
    bot = _admitting_bot()
    coordinator = job_coordinator(tmp_path, runtime, bot)
    last = _follow_up_event_id(_key(job_owner()), [], _FOLLOW_UP_LIMIT)
    try:
        with patch(_SEND, AsyncMock()) as send:
            await _ended(runtime, "capped", BackgroundOutcome("completed", "a"), source_event_id=last)
            await _ended(runtime, "unreachable", BackgroundOutcome("completed", "c"), source_event_id=last)
            denied.add("unreachable")
            await coordinator._admit_follow_ups(runtime)
            denied.add("capped")
            await coordinator._admit_follow_ups(runtime)
            denied.discard("capped")
            await coordinator._admit_follow_ups(runtime)
            send.assert_awaited_once()
    finally:
        await runtime.shutdown()


async def test_a_human_reply_collects_held_jobs_and_ends_their_notice(tmp_path: Path) -> None:
    """A reply that collects held jobs leaves no notice to repeat; a job a human message started gets a follow-up."""
    runtime = await tool_job_runtime(tmp_path)
    bot = _admitting_bot()
    coordinator = job_coordinator(tmp_path, runtime, bot)
    key = _key(job_owner())
    try:
        with patch(_SEND, AsyncMock()) as send:
            await _ended(
                runtime,
                "capped",
                BackgroundOutcome("completed", "a"),
                source_event_id=_follow_up_event_id(key, [], _FOLLOW_UP_LIMIT),
            )
            await coordinator._admit_follow_ups(runtime)
            send.assert_awaited_once()
            collected = await runtime.wait("capped", owner=job_owner(), depth=0, timeout=0)
            await runtime.acknowledge_wait("capped", collected.claim)
            await _ended(runtime, "fresh", BackgroundOutcome("completed", "b"), source_event_id="$human")
            await coordinator._admit_follow_ups(runtime)
            send.assert_awaited_once()
            bot.admit_job_follow_up.assert_awaited_once()
            assert _follow_up_streak(bot.admit_job_follow_up.await_args.args[1]) == 1
    finally:
        await runtime.shutdown()


async def test_no_notice_while_a_follow_up_reports_the_jobs(tmp_path: Path) -> None:
    """Below the limit, and beside a job a follow-up reports, whose turn hears of the held one too, nothing is posted."""
    runtime = await tool_job_runtime(tmp_path)
    bot = _admitting_bot()
    coordinator = job_coordinator(tmp_path, runtime, bot)
    key = _key(job_owner())
    try:
        with patch(_SEND, AsyncMock()) as send:
            before = _follow_up_event_id(key, [], _FOLLOW_UP_LIMIT - 1)
            await _ended(runtime, "below", BackgroundOutcome("completed", "a"), source_event_id=before)
            last = _follow_up_event_id(key, [], _FOLLOW_UP_LIMIT)
            await _ended(runtime, "capped", BackgroundOutcome("completed", "b"), source_event_id=last)
            await coordinator._admit_follow_ups(runtime)
            bot.admit_job_follow_up.assert_awaited_once()
            send.assert_not_awaited()
    finally:
        await runtime.shutdown()


async def test_an_admitted_follow_up_is_not_admitted_again(tmp_path: Path) -> None:
    """Later passes over the same ended jobs leave the journal alone."""
    runtime = await tool_job_runtime(tmp_path)
    bot = _admitting_bot()
    coordinator = job_coordinator(tmp_path, runtime, bot)
    try:
        await _ended(runtime, "job_a", BackgroundOutcome("completed", "a"))
        await coordinator._admit_follow_ups(runtime)
        await coordinator._admit_follow_ups(runtime)
        bot.admit_job_follow_up.assert_awaited_once()
    finally:
        await runtime.shutdown()


async def test_later_passes_do_not_recheck_access_for_jobs_already_followed_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ended jobs waiting on an admitted follow-up, or on nothing, cost later passes no access checks."""
    runtime = await tool_job_runtime(tmp_path)
    bot = _admitting_bot()
    coordinator = job_coordinator(tmp_path, runtime, bot)
    try:
        await _ended(runtime, "job_a", BackgroundOutcome("completed", "a"))
        await _ended(
            runtime,
            "job_b",
            BackgroundOutcome("cancelled"),
            owner=replace(job_owner(), requester_id="@bob:test"),
        )
        await coordinator._admit_follow_ups(runtime)
        checks = AsyncMock(wraps=runtime.ended_jobs)
        monkeypatch.setattr(runtime, "ended_jobs", checks)
        await coordinator._admit_follow_ups(runtime)
        checks.assert_not_awaited()
        bot.admit_job_follow_up.assert_awaited_once()
    finally:
        await runtime.shutdown()


async def test_the_admission_memo_forgets_follow_ups_whose_jobs_were_collected(tmp_path: Path) -> None:
    """A long-running process keeps only the follow-ups of jobs still waiting to be reported."""
    runtime = await tool_job_runtime(tmp_path)
    bot = _admitting_bot()
    coordinator = job_coordinator(tmp_path, runtime, bot)
    try:
        await _ended(runtime, "job_a", BackgroundOutcome("completed", "a"))
        await coordinator._admit_follow_ups(runtime)
        assert coordinator._admitted_follow_ups
        collected = await runtime.wait("job_a", owner=job_owner(), depth=0, timeout=0)
        await runtime.acknowledge_wait("job_a", collected.claim)
        await coordinator._admit_follow_ups(runtime)
        assert coordinator._admitted_follow_ups == set()
    finally:
        await runtime.shutdown()


def _runner_key(bot: AgentBot) -> ConversationKey:
    return ConversationKey(
        recipient=bot.agent_name,
        room_id="!room:localhost",
        thread_id="$thread",
        requester_id="@user:localhost",
        silent=False,
    )


def _runner_owner(key: ConversationKey) -> ToolExecutionIdentity:
    return replace(
        job_owner(),
        agent_name=key.recipient,
        requester_id=key.requester_id,
        room_id=key.room_id,
        thread_id=key.thread_id,
        resolved_thread_id=key.thread_id,
    )


async def _follow_up(principal: PrincipalStore, key: ConversationKey, follow_up_id: str) -> JournalEvent:
    await principal.admit(
        follow_up_event(key, follow_up_id, sender_id="@mindroom_general:localhost", now_ms=1),
    )
    event = await principal.load_event(follow_up_id)
    assert event is not None
    return event


async def _admit_message(principal: PrincipalStore, key: ConversationKey, source: str) -> None:
    await principal.admit(
        InboundEvent(
            event_id=source,
            room_id=key.room_id,
            thread_id=key.thread_id,
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender=key.requester_id,
            origin_server_ts=1,
            source={"content": {"msgtype": "m.text", "body": "hello"}},
        ),
    )


async def _claim_reply(
    principal: PrincipalStore,
    key: ConversationKey,
    source: str,
    *,
    generation: str = "gen-1",
) -> tuple[rl.Reply, rl.Span]:
    await principal.replies.write_generation(generation)
    claimed = (
        await principal.replies.claim(
            rl.ClaimRequest(
                span_id=f"{source}:{generation}",
                delivery_id=source,
                sources=ResponseSources((source,), (source,)),
                bot_generation=generation,
                now_ns=10,
                new_reply_id=f"reply:{source}",
                entity_name=key.recipient,
                room_id=key.room_id,
                thread_id=key.thread_id,
                membership_epoch=0,
                empty_presentation=encode_presentation(Presentation()),
            ),
        )
    ).transition
    assert claimed.reply is not None
    assert claimed.claimed is not None
    return claimed.reply, claimed.claimed


async def _end_span_for_replay(
    principal: PrincipalStore,
    span: rl.Span,
    outcome: Literal[rl.SpanOutcome.LOST, rl.SpanOutcome.RELEASED, rl.SpanOutcome.SUPERSEDED] = rl.SpanOutcome.LOST,
) -> None:
    if outcome is rl.SpanOutcome.LOST:
        await principal.replies.write_generation("gen-2")
        await principal.replies.owner_lost("gen-2", now_ns=20)
    else:
        await principal.replies.decide(
            reply_id=span.reply_id,
            span_id=span.span_id,
            decide=lambda reply, live: rl.release(reply, live, now_ns=20, outcome=outcome),
        )
    ended = await principal.replies.span(span.span_id)
    assert ended is not None
    assert ended.outcome is outcome
    reply = await principal.replies.load(span.reply_id)
    assert reply is not None
    assert reply.state is rl.ReplyState.ACTIVE
    assert reply.current_span_id is None
    assert await principal.is_pending(span.sources.pending_event_ids[0])


async def _runner_runtime(bot: AgentBot, tmp_path: Path) -> ToolJobRuntime:
    runtime = await tool_job_runtime(tmp_path, source_turn=current_source_turn)
    pin_background_tool_jobs(bot.config, bot.runtime_paths)
    register_background_runtime(bot.runtime_paths, runtime)
    return runtime


def _wait_for_next_turn(runner: ResponseRunner, key: ConversationKey, *, requester_id: str) -> None:
    """Leave a message of ``requester_id`` waiting in ``key``'s conversation, as one that arrived while a reply ran."""
    lifecycle = runner.lifecycle_coordinator
    target = _target(thread_id=key.thread_id, reply_to_event_id="$waiting")
    signal = lifecycle._conversation_for(target)
    signal.begin_response_turn()
    envelope = replace(
        _envelope(target, source_event_id="$waiting"),
        origin=message_origin(sender_id=requester_id, requester_id=requester_id),
    )
    assert lifecycle.reserve_waiting_human_message(target=target, response_envelope=envelope) is not None
    signal.finish_response_turn()


async def test_a_job_ending_with_no_reply_running_posts_one_follow_up(tmp_path: Path) -> None:
    """A follow-up runs an ordinary turn that posts a new reply, asking the model to collect what ended."""
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    key = _runner_key(bot)
    runtime = await _runner_runtime(bot, tmp_path)
    try:
        await _ended(runtime, "work", BackgroundOutcome("completed", "done"), owner=_runner_owner(key))
        await _follow_up(bot.journal_principal(), key, "job-follow-up:1")
        request = runner._job_follow_up_request(key, "job-follow-up:1")
        assert request.existing_event_id is None
        assert request.sources.pending_event_ids == ("job-follow-up:1",)
        assert await runner._follow_up_due(request)
        # The turn's start note lists the jobs; its prompt asks for one collect.
        assert request.prompt == bot.config.get_prompt("BACKGROUND_JOBS_FOLLOW_UP_PROMPT")
        assert 'job(action="collect")' in request.prompt
        assert request.response_envelope.body == request.prompt
    finally:
        await runtime.shutdown()


@pytest.mark.parametrize("deny_tools", [False, True])
async def test_job_follow_up_can_run_and_retire_auxiliary_scratch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    deny_tools: bool,
) -> None:
    """The follow-up owns its scratch, and restrictions inherited from the job still control access."""
    paths = scratch_runtime_paths(tmp_path)
    config = with_current_room_member_access(scratch_config())
    config.agents["general"] = config.agents.pop("code")
    config.agents["general"].rooms = ["!room:localhost"]
    config = bind_runtime_paths(config, paths)
    config.defaults.allow_shell_without_worker = True
    bot = _bot(tmp_path, config=config, runtime_paths=paths)
    await bot._take_over_replies()
    unique_room_send_responses(bot.client)
    key = _runner_key(bot)
    runtime = await _runner_runtime(bot, tmp_path)
    coordinator = bot.orchestrator._tool_job_runtime
    coordinator.publish_authorizer()
    register_background_runtime(paths, runtime)
    backend = _FakeBackend()
    route_scratch(monkeypatch, backend)
    posts = []
    monkeypatch.setattr(httpx, "Client", _recording_client_class(captured_calls=posts))
    model = ScriptedModel(
        [calls(tool_call("run_worker_command", "named", worker="build", args="true")), answer("Done")],
    )
    install_model_providers(monkeypatch, {"default": model})
    try:
        owner = _runner_owner(key)
        with tool_runtime_context(
            replace(job_context(tmp_path, owner), turn_restrictions=TurnRestrictions(no_tools=deny_tools)),
        ):
            await _ended(runtime, "work", BackgroundOutcome("completed", "done"), owner=owner)
        event = await _follow_up(bot.journal_principal(), key, "job-follow-up:1")
        with (
            idle_worker_cleanup_owner(auxiliary_scratch=True),
            patch_response_runner_module(
                should_use_streaming=AsyncMock(return_value=True),
                typing_indicator=_noop_typing,
            ),
        ):
            await unwrap_extracted_collaborator(bot._response_runner)._run_job_follow_up(event)
        reply = await bot.journal_principal().replies.for_sources((event.event_id,))
        assert reply is not None
        assert len(posts) == (0 if deny_tools else 1), model.requests
        assert await _retired(backend) == [spec.worker_key for spec in backend.specs]
    finally:
        coordinator.release_instance()
        await runtime.shutdown()


@pytest.mark.parametrize(
    ("job_policies", "late_policy", "admitted_policy", "turn_policy"),
    [
        pytest.param([_NONE], None, _NONE, _NONE, id="unrestricted"),
        pytest.param([_NONE, _AUTOMATION, _SLACK], None, _BOTH, _BOTH, id="admitted-union"),
        pytest.param([_AUTOMATION], _SLACK, _AUTOMATION, _BOTH, id="late-slack"),
    ],
)
async def test_a_follow_up_runs_a_model_turn_that_posts_its_reply(
    tmp_path: Path,
    job_policies: list[TurnRestrictions],
    late_policy: TurnRestrictions | None,
    admitted_policy: TurnRestrictions,
    turn_policy: TurnRestrictions,
) -> None:
    """The reply inherits restrictions from both the admitted jobs and jobs that finish while it is queued."""
    bot = _bot(tmp_path)
    await bot._take_over_replies()
    unique_room_send_responses(bot.client)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    key = _runner_key(bot)
    runtime = await _runner_runtime(bot, tmp_path)
    admitting = _admitting_bot()
    principal = bot.journal_principal()
    admitting.journal_principal.return_value = principal
    admitting.admit_job_follow_up.side_effect = bot.admit_job_follow_up
    coordinator = job_coordinator(tmp_path, runtime, admitting)
    owner = _runner_owner(key)
    context = job_context(tmp_path, owner)
    turns: list[tuple[str, TurnRestrictions]] = []

    async def stream(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> AsyncIterator[str]:
        tool_context = get_tool_runtime_context()
        assert tool_context is not None
        turns.append((ctx.prompt, tool_context.turn_restrictions))
        yield "The job finished."

    try:
        for index, policy in enumerate(job_policies):
            with tool_runtime_context(replace(context, turn_restrictions=policy)):
                await _ended(runtime, f"work-{index}", BackgroundOutcome("completed", "done"), owner=owner)
        await coordinator._admit_follow_ups(runtime)
        _, follow_up_id = admitting.admit_job_follow_up.await_args.args
        event = await principal.load_event(follow_up_id)
        assert event is not None
        assert event.source.get("turn_restrictions") == admitted_policy.to_dict()
        if late_policy is not None:
            with tool_runtime_context(replace(context, turn_restrictions=late_policy)):
                await _ended(runtime, "late", BackgroundOutcome("completed", "done"), owner=owner)
        with patch_response_runner_module(
            stream_agent_response=stream,
            should_use_streaming=AsyncMock(return_value=True),
            typing_indicator=_noop_typing,
        ):
            await runner._run_job_follow_up(event)
        assert turns == [
            (
                bot.config.get_prompt("BACKGROUND_JOBS_FOLLOW_UP_PROMPT"),
                TurnRestrictions.combine((turn_policy, _SCRIPT_CHECK)),
            ),
        ]
        reply = await principal.replies.for_sources((follow_up_id,))
        assert reply is not None
        assert reply.state is rl.ReplyState.COMPLETED
    finally:
        await runtime.shutdown()


@pytest.mark.parametrize("streak", [0, _FOLLOW_UP_LIMIT], ids=["ordinary", "capped"])
async def test_follow_up_inherits_provenance_from_unread_parent_update(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streak: int,
) -> None:
    """A regular child update tightens a human job's follow-up before the notice acknowledges it."""
    bot = _bot(tmp_path)
    await bot._take_over_replies()
    unique_room_send_responses(bot.client)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    principal, key = bot.journal_principal(), _runner_key(bot)
    owner = _runner_owner(key)
    runtime = await _runner_runtime(bot, tmp_path)
    follow_up_id = "job-follow-up:1"

    async def child() -> BackgroundOutcome:
        await asyncio.Event().wait()
        raise AssertionError

    acknowledge = runtime.acknowledge_parent_updates

    async def check_before_ack(job_id: str, up_to_seq: int) -> None:
        tool_context = get_tool_runtime_context()
        assert tool_context is not None
        assert tool_context.turn_restrictions == TurnRestrictions.combine((_BOTH, _SCRIPT_CHECK))
        stored = await principal.load_event(follow_up_id)
        assert stored is not None
        assert stored.source.get("turn_restrictions") == tool_context.turn_restrictions.to_dict()
        await acknowledge(job_id, up_to_seq)

    try:
        with tool_runtime_context(replace(job_context(tmp_path, owner), turn_restrictions=_BOTH)):
            await start_job(
                runtime,
                "running",
                owner=owner,
                depth=0,
                kind="delegation",
                tool_name="helper",
                adapter={"child": {"delegation_id": "child", "subagent_id": "helper-id"}},
                operation=child,
                source_event_id=_follow_up_event_id(key, (), streak),
            )
        await runtime.record_parent_update(
            "running",
            delegation_id="child",
            message="Work in progress",
            attachment_ids=(),
            kind="update",
        )
        assert await runtime.active_blocker_jobs(key) == ()
        await _ended(runtime, "work", BackgroundOutcome("completed", "done"), owner=owner)
        event = await _follow_up(principal, key, follow_up_id)
        model = ScriptedModel([answer("The job finished.")])
        install_model_providers(monkeypatch, {"default": model})
        with (
            patch.object(runtime, "acknowledge_parent_updates", side_effect=check_before_ack) as observed,
            patch_response_runner_module(typing_indicator=_noop_typing),
        ):
            await runner._run_job_follow_up(event)
        observed.assert_awaited_once_with("running", 1)
        prompt = str([m.content for m in model.requests[0].messages])
        assert "Work in progress" in prompt
        assert "A still-running subagent sent a blocker" not in prompt
        assert await runtime.active_parent_update_jobs(key) == ()
    finally:
        await runtime.shutdown()


async def test_settled_follow_up_does_not_hide_sibling_blocker(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A settled uncollected job leaves room for the sibling's blocker, whose turn opens the handed-off file."""
    bot = _bot(tmp_path)
    bot.config.agents[bot.agent_name].tools = ["attachments"]
    await bot._take_over_replies()
    unique_room_send_responses(bot.client)
    principal = bot.journal_principal()
    runner = unwrap_extracted_collaborator(bot._response_runner)
    key = _runner_key(bot)
    owner = _runner_owner(key)
    runtime = await _runner_runtime(bot, tmp_path)
    admitting = _admitting_bot()
    admitting.has_active_response_for_target.return_value = False
    admitting.journal_principal.return_value = principal
    admitting.admit_job_follow_up.side_effect = bot.admit_job_follow_up
    coordinator = job_coordinator(tmp_path, runtime, admitting)
    file = tmp_path / "handoff.txt"
    file.write_text("work so far")
    record = register_local_attachment(
        bot.storage_path,
        file,
        kind="file",
        room_id=key.room_id,
        thread_id=key.thread_id,
    )
    assert record is not None
    finish = asyncio.Event()

    async def run_child() -> BackgroundOutcome:
        await finish.wait()
        return BackgroundOutcome("completed", "done")

    try:
        await _ended(runtime, "ended", BackgroundOutcome("completed", "uncollected"), owner=owner)
        await coordinator._admit_follow_ups(runtime)
        ordinary_id = admitting.admit_job_follow_up.await_args.args[1]
        assert await principal.is_pending(ordinary_id)
        with tool_runtime_context(replace(job_context(tmp_path, owner), turn_restrictions=_BOTH)):
            await start_job(
                runtime,
                "running",
                owner=owner,
                depth=0,
                kind="delegation",
                tool_name="helper",
                adapter={"child": {"delegation_id": "child", "subagent_id": "helper-id"}},
                operation=run_child,
            )
        await runtime.record_parent_update(
            "running",
            delegation_id="child",
            message="Need input on the report",
            attachment_ids=(record.attachment_id,),
            kind="blocker",
        )
        await coordinator._admit_follow_ups(runtime)
        admitting.admit_job_follow_up.assert_awaited_once()
        await principal.settle(ordinary_id)
        await coordinator._admit_follow_ups(runtime)
        assert admitting.admit_job_follow_up.await_count == 2
        blocker_id = admitting.admit_job_follow_up.await_args.args[1]
        event = await principal.load_event(blocker_id)
        assert event is not None
        assert event.source.get("subagent_update") is True
        assert event.source.get("turn_restrictions") == _BOTH.to_dict()
        model = ScriptedModel(
            [
                calls(tool_call("attachment", "open-handoff", action="get", attachment_id=record.attachment_id)),
                answer("I read the report"),
            ],
        )
        install_model_providers(monkeypatch, {"default": model})
        with patch_response_runner_module(typing_indicator=_noop_typing):
            await runner._run_job_follow_up(event)
        prompt = str([m.content for m in model.requests[0].messages])
        assert "A still-running subagent sent a blocker" in prompt
        assert "Need input on the report" in prompt
        assert record.attachment_id in prompt
        opened = next(str(m.content) for m in model.requests[1].messages if m.tool_call_id == "open-handoff")
        assert json.loads(opened)["status"] == "ok"
        assert await runtime.active_blocker_jobs(key) == ()
        running = next(job for job in runtime.live_jobs() if job.job_id == "running")
        assert not undelivered_updates(parent_channel(running))
        assert [job.job_id for job in await runtime.ended_jobs(key)] == ["ended"]
    finally:
        await runtime.shutdown()


async def test_a_teams_follow_up_runs_as_the_team(tmp_path: Path) -> None:
    """A configured team answers its follow-up with its members and mode, as the entity that owns their jobs."""
    bot = _bot(tmp_path)
    bot.config.teams["crew"] = TeamConfig(display_name="Crew", role="Crew", agents=["general"], mode="collaborate")
    persist_entity_accounts(bot.config, bot.runtime_paths)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    runner.locked.deps = replace(runner.deps, agent_name="crew")
    team_response = AsyncMock(return_value=Owned())
    key = replace(_runner_key(bot), recipient="crew")
    request = runner._job_follow_up_request(key, "job-follow-up:1")
    with patch.object(runner, "generate_team_response_helper", team_response):
        assert await runner.generate_owner_response(request) == Owned()
    team_response.assert_awaited_once()
    assert team_response.await_args.args == (request,)
    assert team_response.await_args.kwargs["member_names"] == ["general"]
    assert team_response.await_args.kwargs["team_mode"] == "collaborate"


async def test_a_follow_up_waits_for_the_running_reply_and_skips_what_it_collected(tmp_path: Path) -> None:
    """Under the conversation lock the follow-up runs nothing once the reply before it collected the jobs.

    A job cancelled meanwhile, which that reply did not collect, gets no model turn of its own either.
    """
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    key = _runner_key(bot)
    owner = _runner_owner(key)
    runtime = await _runner_runtime(bot, tmp_path)
    try:
        await _ended(runtime, "work", BackgroundOutcome("completed", "done"), owner=owner)
        event = await _follow_up(bot.journal_principal(), key, "job-follow-up:1")
        await _ended(runtime, "dropped", BackgroundOutcome("cancelled"), owner=owner)
        collected = await runtime.wait("work", owner=owner, depth=0, timeout=0)
        await runtime.acknowledge_wait("work", collected.claim)
        request = runner._job_follow_up_request(key, "job-follow-up:1")
        # Nothing claimed a reply for it, so its source settles.
        assert await runner.generate_owner_response(request) == Unclaimed(UnclaimedReason.NOT_DUE)
        await runner._run_job_follow_up(event)
        assert await bot._reply_runtime.store.replies.for_sources(("job-follow-up:1",)) is None
        assert not await bot.journal_principal().is_pending("job-follow-up:1")
    finally:
        await runtime.shutdown()


async def test_a_follow_up_gives_way_to_a_message_already_waiting(tmp_path: Path) -> None:
    """A follow-up posts nothing while a message waits for its conversation, whose reply reports the jobs instead."""
    bot = _bot(tmp_path)
    await bot._take_over_replies()
    unique_room_send_responses(bot.client)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    key = _runner_key(bot)
    owner = _runner_owner(key)
    runtime = await _runner_runtime(bot, tmp_path)
    prompts: list[str] = []

    async def stream(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> AsyncIterator[str]:
        prompts.append(ctx.prompt)
        yield "The job finished."

    try:
        await _ended(runtime, "work", BackgroundOutcome("completed", "done"), owner=owner)
        event = await _follow_up(bot.journal_principal(), key, "job-follow-up:1")
        _wait_for_next_turn(runner, key, requester_id=key.requester_id)
        with patch_response_runner_module(
            stream_agent_response=stream,
            should_use_streaming=AsyncMock(return_value=True),
            typing_indicator=_noop_typing,
        ):
            await runner._run_job_follow_up(event)
        assert prompts == []
        assert await bot._reply_runtime.store.replies.for_sources(("job-follow-up:1",)) is None
        assert not await bot.journal_principal().is_pending("job-follow-up:1")
        # The jobs wait for the waiting message's reply to collect them.
        assert [job.job_id for job in await runtime.ended_jobs(key)] == ["work"]
    finally:
        await runtime.shutdown()


@pytest.mark.parametrize("capped", [False, True])
@pytest.mark.parametrize("outcome", [rl.SpanOutcome.LOST, rl.SpanOutcome.RELEASED, rl.SpanOutcome.SUPERSEDED])
async def test_an_open_reply_holds_its_ended_jobs_until_it_ends(  # noqa: PLR0915 - Trace one reply through replay and settlement.
    tmp_path: Path,
    outcome: Literal[rl.SpanOutcome.LOST, rl.SpanOutcome.RELEASED, rl.SpanOutcome.SUPERSEDED],
    *,
    capped: bool,
) -> None:
    """A reply awaiting replay holds only its own jobs, even from the follow-up limit notice."""
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    key = _runner_key(bot)
    principal = bot.journal_principal()
    admitting = _admitting_bot()
    admitting.journal_principal.return_value = principal
    source = _follow_up_event_id(key, [], _FOLLOW_UP_LIMIT) if capped else "$human"
    if capped:
        await _follow_up(principal, key, source)
    else:
        await _admit_message(principal, key, source)
    reply, span = await _claim_reply(principal, key, source)
    runtime = await _runner_runtime(bot, tmp_path)
    coordinator = job_coordinator(tmp_path, runtime, admitting)
    owner = _runner_owner(key)
    try:
        for job in ("a", "b"):
            await _ended(
                runtime,
                job,
                BackgroundOutcome("completed", job),
                owner=owner,
                source_event_id=source,
                reply_id=reply.reply_id,
            )
        await _end_span_for_replay(principal, span, outcome)
        parent_jobs = await runtime.ended_jobs(key)
        assert [job.job_id for job in parent_jobs] == ["a", "b"]
        with patch(_SEND, AsyncMock()) as send:
            await coordinator._admit_follow_ups(runtime)
            assert admitting.admit_job_follow_up.await_count == 0
            send.assert_not_awaited()
            if not capped:
                event = await _follow_up(principal, key, "job-follow-up:already-admitted")
                request = runner._job_follow_up_request(key, event.event_id)
                assert await runner.generate_owner_response(request) == Unclaimed(UnclaimedReason.NOT_DUE)

                await _ended(
                    runtime,
                    "orphan",
                    BackgroundOutcome("completed", "done"),
                    owner=owner,
                    reply_id="missing-reply",
                )
                assert await principal.replies.load("missing-reply") is None
                orphan = next(job for job in await runtime.ended_jobs(key) if job.job_id == "orphan")
                await coordinator._admit_follow_ups(runtime)
                admitting.admit_job_follow_up.assert_awaited_once_with(
                    key,
                    _follow_up_event_id(key, (orphan,), 1),
                    turn_restrictions=_NONE,
                )
                collected = await runtime.wait("orphan", owner=owner, depth=0, timeout=0)
                await runtime.acknowledge_wait("orphan", collected.claim)

            replay, live = await _claim_reply(principal, key, source, generation="gen-2")
            assert replay.reply_id == reply.reply_id
            await coordinator._admit_follow_ups(runtime)
            assert admitting.admit_job_follow_up.await_count == (0 if capped else 1)
            send.assert_not_awaited()
            ended = await principal.replies.decide(
                reply_id=replay.reply_id,
                span_id=live.span_id,
                decide=lambda row, current: rl.suppress(row, current, reason="suppressed", now_ns=30),
            )
            assert ended.transition.reply is not None
            assert ended.transition.reply.terminal
            await coordinator._admit_follow_ups(runtime)
            if capped:
                send.assert_awaited_once()
                admitting.admit_job_follow_up.assert_not_awaited()
            else:
                assert admitting.admit_job_follow_up.await_count == 2
                assert admitting.admit_job_follow_up.await_args.args == (key, _follow_up_event_id(key, parent_jobs, 1))
                send.assert_not_awaited()
    finally:
        await runtime.shutdown()


@pytest.mark.parametrize("viewer", ["replay", "other", "no_span", "no_store"])
async def test_ended_jobs_of_a_lost_reply_are_visible_to_its_replay(tmp_path: Path, viewer: str) -> None:
    """Other turns with a reply store neither announce nor batch-collect a reply's held jobs."""
    bot = _bot(tmp_path)
    key = _runner_key(bot)
    principal = bot.journal_principal()
    owner = _runner_owner(key)
    await _admit_message(principal, key, "$human")
    reply, span = await _claim_reply(principal, key, "$human")
    runtime = await _runner_runtime(bot, tmp_path)
    try:
        await _ended(
            runtime,
            "work",
            BackgroundOutcome("completed", "the result"),
            owner=owner,
            reply_id=reply.reply_id,
        )
        await _end_span_for_replay(principal, span)
        context = replace(
            job_context(tmp_path, owner),
            runtime_paths=bot.runtime_paths,
            membership=None if viewer == "no_store" else principal,
        )
        if viewer in {"other", "no_span"}:
            await _start_wait_target(runtime, owner)
        async with bot._reply_runtime.span_scope() as slot:
            if viewer in {"replay", "other"}:
                source = "$human" if viewer == "replay" else "$other"
                if viewer == "other":
                    await _admit_message(principal, key, source)
                current, live = await _claim_reply(principal, key, source, generation="gen-2")
                assert (current.reply_id == reply.reply_id) == (viewer == "replay")
                slot.handle = SpanHandle(bot._reply_runtime, live, current, Presentation())
            with tool_runtime_context(context), job_notice_context(JobNotices()):
                if viewer in {"other", "no_span"}:
                    await _assert_wait_does_not_wake(context)
                notes = await turn_start_job_context_messages()
                result = await JobTools(bot.runtime_paths).job(action="collect")
        if viewer in {"replay", "no_store"}:
            [note] = notes
            assert "work" in note.get_content_string()
            assert 'job(action="collect")' in note.get_content_string()
            assert "the result" in result
        else:
            assert notes == ()
            assert result == "No ended background jobs."
    finally:
        await runtime.shutdown()


async def test_a_paused_parent_reply_does_not_hold_its_ended_jobs(tmp_path: Path) -> None:
    """A reply waiting on approval still lets a follow-up report its jobs."""
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    key = _runner_key(bot)
    principal = bot.journal_principal()
    admitting = _admitting_bot()
    admitting.journal_principal.return_value = principal
    await _admit_message(principal, key, "$human")
    reply, span = await _claim_reply(principal, key, "$human")
    paused = await principal.replies.decide(
        reply_id=reply.reply_id,
        span_id=span.span_id,
        decide=lambda row, live: rl.pause(
            row,
            live,
            rl.PauseWrite(row.presentation, row.revision, None),
            in_place=True,
            now_ns=20,
        ),
    )
    assert paused.transition.reply is not None
    assert paused.transition.reply.state is rl.ReplyState.PAUSED
    runtime = await _runner_runtime(bot, tmp_path)
    try:
        await _ended(
            runtime,
            "work",
            BackgroundOutcome("completed", "done"),
            owner=_runner_owner(key),
            reply_id=reply.reply_id,
        )
        await job_coordinator(tmp_path, runtime, admitting)._admit_follow_ups(runtime)
        admitting.admit_job_follow_up.assert_awaited_once()
        request = runner._job_follow_up_request(key, admitting.admit_job_follow_up.await_args.args[1])
        assert await runner._follow_up_due(request)
    finally:
        await runtime.shutdown()


async def test_a_follow_up_does_not_give_way_to_another_persons_message(tmp_path: Path) -> None:
    """Another person's waiting message gets a reply that lists only their jobs, so the follow-up still reports these."""
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    key = _runner_key(bot)
    runtime = await _runner_runtime(bot, tmp_path)
    try:
        await _ended(runtime, "work", BackgroundOutcome("completed", "done"), owner=_runner_owner(key))
        _wait_for_next_turn(runner, key, requester_id="@other:localhost")
        request = runner._job_follow_up_request(key, "job-follow-up:1")
        assert await runner._follow_up_due(request)
    finally:
        await runtime.shutdown()


async def test_a_follow_up_is_not_due_for_jobs_past_the_limit(tmp_path: Path) -> None:
    """Under the lock, a follow-up whose own job was collected does not report jobs the limit holds back."""
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    key = _runner_key(bot)
    runtime = await _runner_runtime(bot, tmp_path)
    try:
        await _ended(
            runtime,
            "capped",
            BackgroundOutcome("completed", "done"),
            owner=_runner_owner(key),
            source_event_id=_follow_up_event_id(key, [], _FOLLOW_UP_LIMIT),
        )
        request = runner._job_follow_up_request(key, "job-follow-up:1")
        assert not await runner._follow_up_due(request)
    finally:
        await runtime.shutdown()


@pytest.mark.parametrize("waiting", [False, True])
async def test_a_follow_up_a_restart_cut_short_answers_again(tmp_path: Path, *, waiting: bool) -> None:
    """A follow-up can resume its own reply even when no jobs are available for a new reply."""
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    key = _runner_key(bot)
    owner = _runner_owner(key)
    runtime = await _runner_runtime(bot, tmp_path)
    principal = bot.journal_principal()
    try:
        await _ended(runtime, "work", BackgroundOutcome("completed", "done"), owner=owner)
        legacy = follow_up_event(key, "job-follow-up:1", sender_id=bot.matrix_id.full_id, now_ms=1)
        await principal.admit(replace(legacy, source={**legacy.source, "hook_source": "event_source:github:gh"}))
        _, span = await _claim_reply(principal, key, "job-follow-up:1")
        if not waiting:
            await _ended(
                runtime,
                "own",
                BackgroundOutcome("completed", "done"),
                owner=owner,
                source_event_id="job-follow-up:1",
                reply_id=span.reply_id,
            )
        await _end_span_for_replay(principal, span)
        collected = await runtime.wait("work", owner=owner, depth=0, timeout=0)
        await runtime.acknowledge_wait("work", collected.claim)
        if waiting:
            _wait_for_next_turn(runner, key, requester_id=key.requester_id)
            assert await runtime.ended_jobs(key) == ()
        else:
            assert [job.job_id for job in await runtime.ended_jobs(key)] == ["own"]
            another = runner._job_follow_up_request(key, "job-follow-up:2")
            assert not await runner._follow_up_due(another)
        request = runner._job_follow_up_request(key, "job-follow-up:1")
        assert (
            runner.lifecycle_coordinator.has_waiting_messages_from(
                request.response_envelope.target,
                key.requester_id,
            )
            is waiting
        )
        assert await runner._follow_up_due(request)
        restored = await runner._tighten_follow_up_request(request)
        assert restored.response_envelope.origin.restrictions == TurnRestrictions.combine((_AUTOMATION, _SCRIPT_CHECK))
    finally:
        await runtime.shutdown()


@pytest.mark.parametrize(
    ("streak", "status"),
    [
        pytest.param(0, "completed", id="ordinary"),
        pytest.param(_FOLLOW_UP_LIMIT, "completed", id="capped"),
        pytest.param(0, "cancelled", id="cancelled"),
    ],
)
async def test_follow_up_replay_keeps_tighter_restrictions_from_a_collected_late_job(
    tmp_path: Path,
    streak: int,
    status: Literal["completed", "cancelled"],
) -> None:
    """A job finishing after admission tightens a follow-up even after collection and a process restart."""
    database = tmp_path / "follow-up-journal.sqlite3"
    first = EventJournalStore.open_sqlite(database)
    bot = _bot(tmp_path, journal_store=first)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    key = _runner_key(bot)
    owner = _runner_owner(key)
    principal = bot.journal_principal()
    source_id = "job-follow-up:1"
    runtime = await _runner_runtime(bot, tmp_path)

    try:
        await _ended(runtime, "human", BackgroundOutcome("completed", "done"), owner=owner)
        await bot.admit_job_follow_up(key, source_id, turn_restrictions=_AUTOMATION)
        _, span = await _claim_reply(principal, key, source_id)
        with tool_runtime_context(replace(job_context(tmp_path, owner), turn_restrictions=_SLACK)):
            await _ended(
                runtime,
                "late",
                BackgroundOutcome(status, "done"),
                owner=owner,
                source_event_id=_follow_up_event_id(key, (), streak),
                kind="delegation" if status == "cancelled" else "tool",
            )
        request = runner._job_follow_up_request(key, source_id)
        tightened = await runner._tighten_follow_up_request(request)
        assert tightened.response_envelope.origin.restrictions == TurnRestrictions.combine((_BOTH, _SCRIPT_CHECK))
        for job_id in ("late", "human"):
            collected = await runtime.wait(job_id, owner=owner, depth=0, timeout=0)
            await runtime.acknowledge_wait(job_id, collected.claim)
        await _end_span_for_replay(principal, span)
    finally:
        await runtime.shutdown()
        await first.close()

    reopened = EventJournalStore.open_sqlite(database)
    try:
        restarted = _bot(tmp_path, journal_store=reopened)
        replay_runner = unwrap_extracted_collaborator(restarted._response_runner)
        recovered_jobs = await _runner_runtime(restarted, tmp_path)
        try:
            await recovered_jobs.recover()
            assert await recovered_jobs.ended_jobs(key) == ()
            event = await restarted.journal_principal().load_event(source_id)
            assert event is not None
            assert event.source == {
                "requester_id": key.requester_id,
                "turn_restrictions": TurnRestrictions.combine((_BOTH, _SCRIPT_CHECK)).to_dict(),
            }
            assert await replay_runner._follow_up_due(request)
            replay = await replay_runner._tighten_follow_up_request(request)
            assert replay.response_envelope.origin.restrictions == TurnRestrictions.combine((_BOTH, _SCRIPT_CHECK))
        finally:
            await recovered_jobs.shutdown()
    finally:
        await reopened.close()


async def _start_wait_target(runtime: ToolJobRuntime, owner: ToolExecutionIdentity) -> None:
    async def blocked() -> BackgroundOutcome:
        await asyncio.Event().wait()
        raise AssertionError

    await start_job(runtime, "pending", tool_name="pending", depth=0, adapter={}, owner=owner, operation=blocked)


async def _assert_wait_does_not_wake(context: ToolRuntimeContext) -> None:
    result = await JobTools(context.runtime_paths).job(action="wait", job_id="pending", wait_timeout=0)
    message = Message(role="tool", content=str(result), tool_name="job")
    await job_notice_hook(context.recipient)([message], [message])
    handle = json.loads(message.get_content_string())
    assert handle["status"] == "running"
    assert {"wake_reason", "notices"}.isdisjoint(handle)


async def test_running_follow_up_leaves_a_newly_stricter_job_unread(tmp_path: Path) -> None:
    """After the turn's policy is bound, a new stricter job waits for a future turn rather than leaking results."""
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    key = _runner_key(bot)
    owner = _runner_owner(key)
    runtime = await _runner_runtime(bot, tmp_path)
    source_id = "job-follow-up:1"
    try:
        await _follow_up(bot.journal_principal(), key, source_id)
        request = await runner._tighten_follow_up_request(runner._job_follow_up_request(key, source_id))
        # The job becomes readable only after the follow-up fixed its execution context.
        await _ended(
            runtime,
            "late",
            BackgroundOutcome("completed", "private summary"),
            owner=owner,
            adapter={JOB_TURN_RESTRICTIONS_KEY: _BOTH.to_dict()},
        )
        await _start_wait_target(runtime, owner)
        context = replace(job_context(tmp_path, owner), membership_turn_id=source_id)
        tools = JobTools(bot.runtime_paths)
        with tool_runtime_context(context), job_notice_context(JobNotices()):
            await _assert_wait_does_not_wake(context)
            assert await turn_start_job_context_messages() == ()
            assert await tools.job(action="collect") == "No ended background jobs."
            with pytest.raises(JobUnavailableError):
                await runtime.wait("late", owner=owner, depth=0, timeout=0)
        retry = await runner._tighten_follow_up_request(request)
        assert retry.response_envelope.origin.restrictions == TurnRestrictions.combine((_BOTH, _SCRIPT_CHECK))
        with tool_runtime_context(context.with_turn_restrictions(_BOTH)), job_notice_context(JobNotices()):
            assert await turn_start_job_context_messages()
    finally:
        await runtime.shutdown()


async def test_an_interrupted_job_gets_a_follow_up_saying_it_may_have_partly_run(tmp_path: Path) -> None:
    """A job a restart interrupted gets a follow-up like a finished one."""
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    key = _runner_key(bot)
    runtime = await _runner_runtime(bot, tmp_path)
    try:
        await _ended(
            runtime,
            "work",
            BackgroundOutcome("interrupted", "Restart interrupted the job."),
            owner=_runner_owner(key),
        )
        await _follow_up(bot.journal_principal(), key, "job-follow-up:1")
        request = runner._job_follow_up_request(key, "job-follow-up:1")
        # The follow-up's start note says the interrupted job may have partly run.
        assert await runner._follow_up_due(request)
    finally:
        await runtime.shutdown()


@pytest.mark.parametrize("turn", ["follow_up", "scheduled"])
async def test_only_a_human_message_releases_a_running_wait(turn: str) -> None:
    """A follow-up or a scheduled turn queued behind a running reply leaves its tool waits alone."""
    coordinator = ResponseLifecycleCoordinator()
    queued = _Conversation()
    queued.begin_response_turn()
    key = ConversationKey("general", "!room:localhost", "$thread", "@user:localhost", silent=False)
    envelope = (
        follow_up_envelope(key, follow_up_id="job-follow-up:1", sender_id="@mindroom_general:localhost", prompt="")
        if turn == "follow_up"
        else _envelope(_target(thread_id="$thread"))
    )
    notice = coordinator._begin_response_turn_notice(
        conversation=queued,
        response_envelope=envelope,
        # A scheduled turn is no human message for the running reply to hear about.
        signal_queued_message=turn == "follow_up",
    )
    assert notice is None
    assert not queued.has_pending_human_messages()


async def test_a_reply_never_waits(tmp_path: Path) -> None:
    """A reply leaving running work behind ends normally: its span records no work to wait for."""
    owner = completed_delegation_job().owner
    runtime = await tool_job_runtime(tmp_path)
    context = job_context(tmp_path, owner)
    pin_background_tool_jobs(context.config, context.runtime_paths)
    register_background_runtime(context.runtime_paths, runtime)

    async def forever() -> BackgroundOutcome:
        await asyncio.Event().wait()
        raise AssertionError

    try:
        await start_job(runtime, "running", tool_name="tool", depth=0, adapter={}, owner=owner, operation=forever)
        handle = MagicMock(spec=SpanHandle)
        handle.leaves_work = None
        token = _current_slot.set(SpanSlot(handle=handle))

        async def attempt(
            _run: TurnRunState,
            _continuation: TurnContinuationRunState,
        ) -> AsyncIterator[AttemptResolved]:
            yield AttemptResolved(
                CompletedAttempt(response_text="answer", replayable_text="answer", has_visible_content=True),
            )

        try:
            with tool_runtime_context(context):
                text = await _drive_jobs_turn(attempt)
        finally:
            _current_slot.reset(token)
        assert text == "answer"
        assert handle.leaves_work is None
    finally:
        await runtime.shutdown()


async def test_a_ready_result_at_the_boundary_does_not_continue_the_turn(tmp_path: Path) -> None:
    """A job that ended before the reply finished leaves the reply as it is; its follow-up reports it."""
    owner = completed_delegation_job().owner
    runtime = await tool_job_runtime(tmp_path)
    context = job_context(tmp_path, owner)
    pin_background_tool_jobs(context.config, context.runtime_paths)
    register_background_runtime(context.runtime_paths, runtime)
    bot = _admitting_bot()
    coordinator = job_coordinator(tmp_path, runtime, bot)
    attempts = 0

    async def attempt(_run: TurnRunState, _continuation: TurnContinuationRunState) -> AsyncIterator[AttemptResolved]:
        nonlocal attempts
        attempts += 1
        yield AttemptResolved(
            CompletedAttempt(response_text="answer", replayable_text="answer", has_visible_content=True),
        )

    try:
        await _ended(runtime, "ready", BackgroundOutcome("completed", "done"), owner=owner)
        with tool_runtime_context(context):
            text = await _drive_jobs_turn(attempt)
        assert (text, attempts) == ("answer", 1)
        await coordinator._admit_follow_ups(runtime)
        bot.admit_job_follow_up.assert_awaited_once()
    finally:
        await runtime.shutdown()


async def _claimed_human_follow_up_turn(
    bot: AgentBot,
    runner: ResponseRunner,
    key: ConversationKey,
) -> tuple[PreparedTurn, QueuedHumanNoticeReservation]:
    """Reserve and claim one active-follow-up human turn as if a prior reply just finished."""
    room = nio.MatrixRoom(key.room_id, bot.matrix_id.full_id)
    room.users[key.requester_id] = MagicMock()
    room.users[bot.matrix_id.full_id] = MagicMock()
    assert bot.client is not None
    bot.client.rooms[key.room_id] = room
    target = _target(thread_id=key.thread_id, reply_to_event_id="$human")
    lifecycle = runner.lifecycle_coordinator
    conversation = lifecycle._conversation_for(target)
    conversation.begin_response_turn()
    human_envelope = replace(
        _envelope(target, source_event_id="$human"),
        dispatch_policy_source_kind=ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND,
        origin=message_origin(sender_id=key.requester_id, requester_id=key.requester_id),
    )
    notice = lifecycle.reserve_waiting_human_message(target=target, response_envelope=human_envelope)
    assert notice is not None
    conversation.finish_response_turn()
    human_event = PreparedIngress(
        sender=key.requester_id,
        event_id="$human",
        body="Please continue",
        source={
            "event_id": "$human",
            "sender": key.requester_id,
            "origin_server_ts": 1_000,
            "content": {
                "msgtype": "m.text",
                "body": "Please continue",
                "m.relates_to": {
                    "rel_type": "m.thread",
                    "event_id": key.thread_id,
                    "is_falling_back": True,
                    "m.in_reply_to": {"event_id": key.thread_id},
                },
            },
        },
        active_follow_up=True,
    )
    pending_event = make_pending_event(
        human_event,
        room,
        source_kind=MESSAGE_SOURCE_KIND,
        requester_user_id=key.requester_id,
        active_follow_up=True,
        notice=notice,
    )
    turn = build_prepared_turn(
        active_follow_up_coalescing_key(key.room_id, key.thread_id),
        [pending_event],
        queues_other_run=nothing_else_queued,
    )
    claim = await bot._turn_dispatcher.deps.turn_store.claim(TurnRecord.create(("$human",), completed=False))
    assert isinstance(claim, TurnClaim)
    return replace(turn, claims=(claim,)), notice


@pytest.mark.parametrize("blocker", [False, True])
async def test_follow_up_yields_while_human_turn_prepares_before_lock(tmp_path: Path, blocker: bool) -> None:  # noqa: PLR0915
    """A human follow-up keeps its notice across pre-lock prep so a racing job follow-up yields instead of stealing the lock."""
    bot = _bot(tmp_path)
    await bot._take_over_replies()
    unique_room_send_responses(bot.client)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    lifecycle = runner.lifecycle_coordinator
    key = _runner_key(bot)
    runtime = await _runner_runtime(bot, tmp_path)
    target = _target(thread_id=key.thread_id, reply_to_event_id="$human")
    conversation = lifecycle._conversation_for(target)
    prompts: list[str] = []
    run_observations: list[tuple[bool, int, bool]] = []
    prep_entered, resume_prep, human_done = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def stream(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> AsyncIterator[str]:
        prompts.append(ctx.prompt)
        run_observations.append(
            (
                lifecycle.has_waiting_messages_from(target, key.requester_id),
                conversation.pending_human_messages,
                notice.stopped_reply,
            ),
        )
        yield "Human reply"
        human_done.set()

    async def running_child() -> BackgroundOutcome:
        await never_finishes.wait()
        return BackgroundOutcome("completed", "done")

    never_finishes = asyncio.Event()
    try:
        if blocker:
            await start_job(
                runtime,
                "work",
                tool_name="helper",
                depth=0,
                kind="delegation",
                owner=_runner_owner(key),
                adapter={"child": {"delegation_id": "child", "subagent_id": "child"}},
                operation=running_child,
            )
            await runtime.record_parent_update(
                "work",
                delegation_id="child",
                message="Need input",
                attachment_ids=(),
                kind="blocker",
            )
            assert await runner._follow_up_due(runner._job_follow_up_request(key, "job-follow-up:1", blocker=True))
        else:
            await _ended(runtime, "work", BackgroundOutcome("completed", "done"), owner=_runner_owner(key))
        await _follow_up(bot.journal_principal(), key, "job-follow-up:1")
        turn, notice = await _claimed_human_follow_up_turn(bot, runner, key)
        real_prepare = bot._turn_dispatcher._prepare_text_dispatch

        async def paused_prepare(*args: object, **kwargs: object) -> object:
            prep_entered.set()
            await resume_prep.wait()
            return await real_prepare(*args, **kwargs)

        with (
            patch.object(bot._turn_dispatcher, "_prepare_text_dispatch", side_effect=paused_prepare),
            patch.object(
                TurnPolicy,
                "plan_turn",
                new=AsyncMock(
                    return_value=DispatchPlan(kind="respond", response_action=ResponseAction(kind="individual")),
                ),
            ),
            patch_response_runner_module(
                stream_agent_response=stream,
                should_use_streaming=AsyncMock(return_value=True),
                typing_indicator=_noop_typing,
            ),
        ):
            human_task = asyncio.create_task(bot._turn_dispatcher.handle_prepared_turn(turn))
            await asyncio.wait_for(prep_entered.wait(), timeout=2.0)
            try:
                # While the human turn is paused in pre-lock dispatch prep, its notice is still active.
                assert notice.active
                assert lifecycle.has_waiting_messages_from(target, key.requester_id)
                follow_up_request = runner._job_follow_up_request(key, "job-follow-up:1", blocker=blocker)
                assert not await runner._follow_up_due(follow_up_request)
                assert await runner.generate_owner_response(follow_up_request) == Unclaimed(UnclaimedReason.NOT_DUE)
                assert prompts == []
                assert notice.active
            finally:
                resume_prep.set()
            await asyncio.wait_for(human_task, timeout=5.0)
            await asyncio.wait_for(human_done.wait(), timeout=5.0)
            await asyncio.gather(*list(runner.inbox._inbox_response_tasks))

        assert (prompts, run_observations) == (["Please continue"], [(False, 0, False)])
        assert not notice.active
        assert not conversation.has_pending_human_messages()
    finally:
        await runtime.shutdown()


async def _post_held_jobs(
    tmp_path: Path,
    specs: list[tuple[str, str, str | None]],
    *,
    owner: ToolExecutionIdentity | None = None,
    config: Config | None = None,
) -> dict[str, object]:
    runtime = await tool_job_runtime(tmp_path)
    coordinator = job_coordinator(tmp_path, runtime, _admitting_bot())
    if config is not None:
        coordinator.config_provider = lambda: config
    job_owner_id = owner or job_owner()
    last = _follow_up_event_id(_key(job_owner_id), [], _FOLLOW_UP_LIMIT)
    try:
        with patch(_SEND, AsyncMock()) as send:
            for job_id, tool_name, title in specs:
                kind = "delegation" if title is not None else "tool"
                adapter = {"child": {"title": title}} if title is not None else None
                await _ended(
                    runtime,
                    job_id,
                    BackgroundOutcome("completed", "done"),
                    owner=job_owner_id,
                    source_event_id=last,
                    tool_name=tool_name,
                    kind=kind,
                    adapter=adapter,
                )
            await coordinator._admit_follow_ups(runtime)
            send.assert_awaited_once()
            return send.await_args.args[2]
    finally:
        await runtime.shutdown()


async def test_held_notice_names_subagent_title_caps_list_and_keeps_mentions_exact(tmp_path: Path) -> None:
    """Held notices list titles or tool names + 8-char IDs, cap at 5, and mention only a human requester."""
    config, paths = Config(agents={"general": AgentConfig(display_name="General")}), test_runtime_paths(tmp_path)
    persist_entity_accounts(config, paths)
    general_id = current_entity_id("general", paths).full_id
    title = f"Review @general and [{general_id}](https://matrix.to/#/{general_id}) design"
    specs = [
        ("c6256cac" + "1" * 56, "research", title),
        ("d4e5f607" + "2" * 56, "research", ""),
        *((f"{idx:08x}" + "a" * 56, f"run_tool_{idx}", None) for idx in range(5)),
    ]
    requester = job_owner().requester_id
    content = await _post_held_jobs(tmp_path, specs, config=config)
    assert (content["msgtype"], content[EXACT_MENTIONS_KEY], content["m.mentions"]) == (
        "m.text",
        True,
        {"user_ids": [requester]},
    )
    assert f"`{title}` (c6256cac), `research` (d4e5f607)" in str(content["body"])
    assert ", and 2 more." in str(content["body"])
    assert history_mentioned_user_ids(content, config, paths) == [requester]


async def test_held_notice_escapes_markdown_html_and_backticks_in_titles(tmp_path: Path) -> None:
    """Markdown, HTML, and backticks in job titles render as literal code spans without links or formatting."""
    tricky = "**x** [a](https://e.x) <b>y</b> [@general](https://matrix.to/#/@mindroom_general:example.org) ``tick``"
    formatted = str((await _post_held_jobs(tmp_path, [("a1b2c3d4" + "0" * 56, "research", tricky)]))["formatted_body"])
    requester = job_owner().requester_id
    pill = f'<p><a href="https://matrix.to/#/{requester}">{requester}</a> '
    assert formatted.startswith(pill)
    assert not any(tag in formatted.removeprefix(pill) for tag in ("<a ", "<strong>", "<b>"))
    assert (
        "<code>**x** [a](https://e.x) &lt;b&gt;y&lt;/b&gt; "
        "[@general](https://matrix.to/#/@mindroom_general:example.org) ``tick``</code>"
    ) in formatted


@pytest.mark.parametrize(
    "case",
    ["managed_agent", "bot_account", "remote_agent", "team_remote_agent", "contact_room", "team_human"],
)
async def test_held_notice_mention_policy(tmp_path: Path, case: str) -> None:
    """Only human requesters outside contact rooms get an m.text mention; agents, bots, remotes, and contacts stay m.notice."""
    paths = test_runtime_paths(tmp_path)
    config = Config(
        agents={
            "parent": AgentConfig(
                display_name="Parent",
                contacts=ContactsConfig(remote_agents=["@mindroom_*:other.org"]),
            ),
            "general": AgentConfig(display_name="General"),
        },
        teams={"squad": TeamConfig(display_name="Squad", role="Lead", agents=["parent"])},
        bot_accounts=["@ci_bot:test"],
    )
    persist_entity_accounts(config, paths)
    owner = job_owner()
    if case == "managed_agent":
        owner = replace(owner, requester_id=current_entity_id("general", paths).full_id)
    elif case == "bot_account":
        owner = replace(owner, requester_id="@ci_bot:test")
    elif case == "remote_agent":
        owner = replace(owner, requester_id="@mindroom_dana:other.org")
    elif case == "team_remote_agent":
        owner = replace(owner, transport_agent_name="squad", requester_id="@mindroom_dana:other.org")
    elif case == "contact_room":
        config._personal_agent_instances = {
            "parent": PersonalAgentInstance(template="mind", user_id="@alice:test", matrix_username=None),
        }
        assert owner.room_id is not None
        update_contacts(
            paths,
            lambda book: book.contacts.append(
                ContactRecord(
                    id="c1",
                    status="active",
                    requester=ContactParty(kind="agent", id="parent", owner="@alice:test"),
                    target=ContactParty(kind="person", id="@bob:test", owner="@bob:test"),
                    reason="Chat",
                    requester_side=ContactSide(),
                    target_side=ContactSide(),
                    origin_room_id="!origin:test",
                    origin_thread_id=None,
                    room_id=owner.room_id,
                ),
            ),
        )
    elif case == "team_human":
        owner = replace(owner, transport_agent_name="squad")

    content = await _post_held_jobs(tmp_path, [("a1b2c3d4" + "0" * 56, "research", None)], owner=owner, config=config)
    expected_msgtype = "m.text" if case == "team_human" else "m.notice"
    expected_mentions = [owner.requester_id] if case == "team_human" else []
    assert (content["msgtype"], content[EXACT_MENTIONS_KEY], content["m.mentions"]) == (
        expected_msgtype,
        True,
        {"user_ids": expected_mentions},
    )
    assert str(content["body"]).startswith(f"{owner.requester_id} ⏸️" if case == "team_human" else "⏸️")
