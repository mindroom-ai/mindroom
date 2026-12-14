"""Startup and deleted-source cleanup share normal visible-delivery ownership."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest

from mindroom import reply_lifecycle as rl
from mindroom.authorization import ReplyMembershipPendingError
from mindroom.bot_runtime_view import RunPhase
from mindroom.coalescing.batch import build_prepared_turn, requester_coalescing_key
from mindroom.conversation_resolver import MessageContext
from mindroom.dispatch_callback_outcome import TurnDispatchOutcome
from mindroom.dispatch_source import EDIT_SOURCE_KIND, MESSAGE_SOURCE_KIND
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.event_journal.replies import PreparedReplyRow, ReplyRowRequest
from mindroom.matrix.thread_history_result import ThreadHistoryResult
from mindroom.message_target import MessageTarget
from mindroom.reply_lifecycle import WriteStage as DeliveryStage
from mindroom.reply_presentation import INTERRUPTED_RESPONSE_NOTE, Presentation, Segment, encode_presentation
from mindroom.reply_scope import ReplyRuntime
from mindroom.reply_turn.inbox import InboxResponses
from mindroom.response_payload_preparation import DispatchPayloadInputs
from mindroom.response_sources import ResponseSources
from mindroom.turn_policy import PreparedDispatch, ResponseAction
from mindroom.turn_record import RevisionSnapshotChangedError, TurnRecord
from mindroom.turn_store import TurnClaim
from mindroom.turns.dispatch import _PreparedTextDispatch
from mindroom.visible_response_reconciliation import VisibleResponseReconciler
from tests.journal_helpers import admit_dispatch_event, answer_journal_source
from tests.matrix_room_events import (
    BOT_USER_ID,
)
from tests.reply_span_helpers import no_reply_jobs, reply_span
from tests.reply_turn_helpers import runner_for
from tests.response_runner_helpers import _bot, _envelope, _noop_typing
from tests.support.turn_deps import unwrap_extracted_collaborator, update_turn_owner_deps
from tests.support.turn_inputs import make_ingress_facts, make_pending_event
from tests.support.turn_mocks import make_visible_message, patch_response_runner_module
from tests.test_edit_regenerator import _edit_event, _harness, _turn_record
from tests.test_orderly_shutdown_recovery import _dispatcher
from tests.test_response_delivery_gateway import TestTurnDeliveryGoesThroughTheOutbox as _DeliveryTestHooks
from tests.test_response_delivery_gateway import _gateway
from tests.test_response_redaction_recovery import _message, _redaction
from tests.test_turn_store import _store
from tests.turn_dispatch_helpers import nothing_else_queued

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.delivery_gateway import DeliveryGateway
    from mindroom.event_journal.store import EventJournalStore, PrincipalStore
    from mindroom.response_runner import ResponseRunner

pytestmark = pytest.mark.asyncio
SOURCE = "$deleted"
INITIAL = "$initial"


def _runner_on(
    bot: AgentBot,
    gateway: DeliveryGateway,
    principal: PrincipalStore,
) -> ResponseRunner:
    """Return the bot's response runner, with its replies and deliveries on the test's stores.

    The runner's gateway runs its replies' effects, as the bot wires them.
    """
    deps = unwrap_extracted_collaborator(bot._response_runner).deps
    replies = replace(deps.replies, store=principal)
    return runner_for(
        replace(
            deps,
            delivery_gateway=replace(gateway, deps=replace(gateway.deps, reply_effects=replies.run_effects)),
            approval_store=principal.approvals,
            replies=replies,
        ),
    )


@pytest.mark.parametrize("scenario", ["retry", "setup_failure", "source_deleted", "deleted_after_model"])
async def test_preparation_outcomes_reach_dispatch_and_journal_owners(  # noqa: C901, PLR0915
    journal_store: EventJournalStore,
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    scenario: str,
) -> None:
    """Stale live context retries full preparation; deletion suppresses; real setup failure completes visibly."""
    principal = journal_store.principal("general@alice")
    store = await _store(journal_store, agent_name="general")
    bot = _bot(tmp_path)
    gateway = _gateway(
        tmp_path,
        principal,
        turn_handoff=lambda ids: dispatcher.release_delivered_turn_sources(ids),
    )
    gateway = replace(
        gateway,
        deps=replace(
            gateway.deps,
            agent_name="general",
            response_hooks=_DeliveryTestHooks._hooks(),
        ),
    )
    runner = _runner_on(bot, gateway, principal)
    turn_dispatcher = bot._turn_dispatcher
    gateway.deps.response_hooks._emit_cancelled_response = AsyncMock()

    async def settle_ignored(sources: tuple[str, ...]) -> None:
        for source in sources:
            await principal.settle(source)

    visible_responses = VisibleResponseReconciler(
        replace(
            turn_dispatcher.deps.visible_responses.deps,
            turn_store=store,
            delivery_gateway=gateway,
            settle_ignored_sources=settle_ignored,
        ),
    )
    update_turn_owner_deps(
        bot,
        response_runner=runner,
        delivery_gateway=gateway,
        turn_store=store,
        visible_responses=visible_responses,
    )
    room_id = "!room:localhost"
    room = nio.MatrixRoom(room_id, BOT_USER_ID)
    target = MessageTarget.resolve(room_id, "$thread", SOURCE)
    record = TurnRecord.create([SOURCE], completed=False, conversation_target=target)
    await store.record_pending_turn(record)
    await store.record_pending_turn(TurnRecord.create(["$context"], completed=False, conversation_target=target))
    visible = {}
    sends = []

    async def transport(*_args: object, **kwargs: object) -> nio.RoomSendResponse:
        content = kwargs["content"]
        sends.append(content)
        body = content.get("m.new_content", content)["body"]
        visible[INITIAL] = body
        return nio.RoomSendResponse("$final" if "m.new_content" in content else INITIAL, room_id)

    async def redact(_room_id: str, event_id: str, **_kwargs: object) -> nio.RoomRedactResponse:
        visible.pop(event_id, None)
        return nio.RoomRedactResponse("$redaction", room_id)

    gateway.deps.runtime.client.room_send.side_effect = transport
    gateway.deps.runtime.client.room_redact.side_effect = redact
    captured, release = asyncio.Event(), asyncio.Event()
    reads = 0

    async def history(*_args: object, **_kwargs: object) -> ThreadHistoryResult:
        nonlocal reads
        reads += 1
        if scenario == "deleted_after_model":
            return ThreadHistoryResult(
                [make_visible_message(event_id=SOURCE, body="surviving request")],
                is_full_history=True,
            )
        if reads == 1:
            snapshot = ThreadHistoryResult(
                [
                    make_visible_message(event_id="$context", body="PRIVATE_CONTEXT_TO_DELETE"),
                    make_visible_message(event_id=SOURCE, body="surviving request"),
                ],
                is_full_history=True,
            )
            captured.set()
            await release.wait()
            if scenario == "setup_failure":
                runner.deps.request_preparer.normalizer.build_dispatch_payload_with_attachments = AsyncMock(
                    side_effect=RuntimeError("history provider setup failed"),
                )
            return snapshot
        return ThreadHistoryResult(
            [make_visible_message(event_id=SOURCE, body="surviving request")],
            is_full_history=True,
        )

    runner.deps.resolver.fetch_thread_history = AsyncMock(side_effect=history)
    tasks = []
    response_started = asyncio.Event()

    async def callback(callback_room: nio.MatrixRoom, event: nio.RoomMessageFormatted) -> TurnDispatchOutcome:
        dispatch = PreparedDispatch(
            requester_user_id="@user:localhost",
            context=MessageContext(
                am_i_mentioned=True,
                is_thread=True,
                thread_id="$thread",
                thread_history=(),
                mentioned_agents=[],
                has_non_agent_mentions=False,
            ),
            target=target,
            correlation_id=SOURCE,
            envelope=_envelope(target, source_event_id=SOURCE),
        )
        task = runner.inbox.track_inbox_response(
            turn_dispatcher._execute_response_action(
                callback_room,
                event,
                dispatch,
                ResponseAction(kind="individual"),
                DispatchPayloadInputs((), (), ()),
                dispatch_started_at=0.0,
                handled_turn=await store.get_turn_record(SOURCE),
            ),
            name="inbox_response:preparation",
            recovery_proof_ready=lambda: True,
            source_event_ids=(SOURCE,),
            room_id=callback_room.room_id,
        )
        tasks.append(task)
        response_started.set()
        return TurnDispatchOutcome.DEFERRED

    dispatcher = _dispatcher(principal, callback)
    # A finished inbox task hands its sources back to this test's journal dispatcher.
    runner.inbox.retry_approval_sources = dispatcher.retry_turn_sources
    model_requests = []

    def model(*args: object, **kwargs: object) -> AsyncIterator[str]:
        model_requests.append((args, kwargs))

        async def answer() -> AsyncIterator[str]:
            if scenario == "deleted_after_model":
                captured.set()
                await release.wait()
            yield "survivor answer"

        return answer()

    await admit_dispatch_event(
        dispatcher,
        room,
        _message(body="surviving request"),
        EventKind.MESSAGE,
        EventClass.ACTIONABLE,
    )
    with patch_response_runner_module(
        stream_agent_response=model,
        should_use_streaming=AsyncMock(return_value=False),
        typing_indicator=_noop_typing,
        apply_post_response_effects=AsyncMock(),
    ):
        assert await dispatcher.drain_once() == 1
        await captured.wait()
        if scenario != "setup_failure":
            deleted = SOURCE if scenario in {"source_deleted", "deleted_after_model"} else "$context"
            await admit_dispatch_event(
                dispatcher,
                room,
                _redaction(deleted),
                EventKind.REDACTION,
                EventClass.ACTIONABLE,
            )
        if scenario == "deleted_after_model":
            assert (await principal.replies.for_sources((SOURCE,))).event_id == INITIAL
            assert (await gateway.recover_deliveries()).complete
            assert visible == {}
            assert (await store.get_turn_record(SOURCE)).response_event_id is None
        release.set()
        results = await asyncio.gather(tasks[-1], return_exceptions=True)
        if scenario != "retry":
            tasks[-1].result()
        if scenario == "retry":
            assert isinstance(results[0], RevisionSnapshotChangedError)
            assert await principal.is_pending(SOURCE)
            assert await principal.load_matrix_delivery(delivery_id=SOURCE, stage=DeliveryStage.FINAL) is None
            assert (await principal.replies.for_sources((SOURCE,))).event_id == INITIAL
            assert model_requests == []
            response_started.clear()
            await dispatcher.drain_once()
            dispatcher.start()
            try:
                await asyncio.wait_for(response_started.wait(), timeout=5)
                await tasks[-1]
            finally:
                await dispatcher.stop()
            assert len(model_requests) == 1
            assert "PRIVATE_CONTEXT_TO_DELETE" not in str(model_requests)
            assert visible == {INITIAL: "survivor answer"}
            assert (await store.get_turn_record(SOURCE)).completed
            assert not await principal.is_pending(SOURCE)
            assert len([content for content in sends if "m.new_content" not in content]) == 1
        elif scenario == "deleted_after_model":
            assert results == [None]
            assert len(model_requests) == 1
            assert visible == {}
            assert len(sends) == 1, "Deleted INITIAL received a late fallback edit"
            for reopened in (False, True):
                if reopened:
                    journal_store = journal_database()
                    principal = journal_store.principal("general@alice")
                    store = await _store(journal_store, agent_name="general")
                # The deletion ended the reply gone and its placeholder was removed; no answer row exists.
                reply = await principal.replies.for_sources((SOURCE,))
                assert reply is not None
                assert reply.state is rl.ReplyState.GONE
                assert not reply.redaction_pending
                assert await principal.load_matrix_delivery(delivery_id=SOURCE, stage=DeliveryStage.FINAL) is None
        elif scenario == "source_deleted":
            assert results == [None]
            assert model_requests == []
            assert visible == {}
            assert (await store.get_turn_record(SOURCE)).response_event_id is None
            assert not (await store.get_turn_record(SOURCE)).completed
        else:
            assert results == [None]
            assert model_requests == []
            assert "history provider setup failed" in visible[INITIAL]
            assert (await store.get_turn_record(SOURCE)).completed


@pytest.mark.parametrize(
    ("error", "retriable"),
    [
        (RevisionSnapshotChangedError("Conversation revision changed before locked response preparation"), True),
        (ReplyMembershipPendingError(), True),
        (RuntimeError("unexpected inbox failure"), False),
    ],
    ids=["revision_snapshot_changed", "reply_membership_pending", "unexpected_runtime_error"],
)
async def test_inbox_response_task_logs_retriable_handoff_errors_at_info(
    error: Exception,
    retriable: bool,
) -> None:
    """Retriable handoff exceptions log info and retry sources without logging inbox_response_task_failed."""
    logger = MagicMock()
    replies = MagicMock()
    replies.waits_to_claim.return_value = False
    retried: list[tuple[str, tuple[str, ...]]] = []
    claim = MagicMock()
    inbox = InboxResponses(
        logger=logger,
        replies=replies,
        retry_approval_sources=lambda room_id, event_ids: retried.append((room_id, event_ids)),
        runtime=MagicMock(phase=RunPhase.ACCEPTING),
    )

    async def failing_response() -> None:
        raise error

    task = inbox.track_inbox_response(
        failing_response(),
        name="inbox_response:test",
        room_id="!room:localhost",
        recovery_proof_ready=lambda: True,
        claim=claim,
        source_event_ids=("$event",),
    )

    results = await asyncio.gather(task, return_exceptions=True)

    assert results == [error]
    claim.release.assert_called_once_with()
    assert retried == [("!room:localhost", ("$event",))]
    if retriable:
        logger.info.assert_called_once_with(
            "inbox_response_task_retrying",
            task_name="inbox_response:test",
            exception_type=error.__class__.__name__,
            error=str(error),
        )
        logger.error.assert_not_called()
    else:
        logger.error.assert_called_once_with(
            "inbox_response_task_failed",
            task_name="inbox_response:test",
            exception_type=error.__class__.__name__,
            error=str(error),
        )
        logger.info.assert_not_called()


async def _assert_supersession_cleanup_is_durable(
    principal: PrincipalStore,
    sources: ResponseSources,
    *,
    placeholder_only: bool,
) -> None:
    """Read the terminal reply and its pending Matrix cleanup from the reopened journal."""
    reply = await principal.replies.for_sources(sources.logical_source_event_ids)
    assert reply is not None
    assert reply.terminal is True
    if placeholder_only:
        assert reply.redaction_pending == ("$reply",)
    else:
        assert await principal.unresolved_reply_rows(reply.reply_id) == ((sources.delivery_id, DeliveryStage.FINAL),)


@pytest.mark.parametrize("placeholder_only", [True, False], ids=["placeholder", "progress"])
@pytest.mark.parametrize("shutdown", [False, True], ids=["delivery", "shutdown"])
async def test_supersede_replay_releases_deferred_sources_without_lost_owner_warning(  # noqa: PLR0915
    journal_store: EventJournalStore,
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    *,
    placeholder_only: bool,
    shutdown: bool,
) -> None:
    """A newer FINAL ends the old reply before claim, even if shutdown interrupts Matrix cleanup."""
    principal = journal_store.principal("general@alice")
    room_id = "!room:localhost"
    room = nio.MatrixRoom(room_id, BOT_USER_ID)
    source_ids = ("$event-1", "$event-2")
    sources = ResponseSources(pending_event_ids=source_ids, logical_source_event_ids=source_ids)
    owned: set[str] = set()

    async def defer_replay(_callback_room: nio.MatrixRoom, event: nio.RoomMessageFormatted) -> TurnDispatchOutcome:
        owned.add(event.event_id)
        return TurnDispatchOutcome.DEFERRED

    dispatcher = _dispatcher(principal, defer_replay, source_has_live_owner=owned.__contains__)
    replies = ReplyRuntime(
        store=principal,
        entity_name="general",
        generation="gen-2",
        retry_sources=dispatcher.retry_turn_sources,
        approval_ended=lambda _reply_id: None,
        reply_stopped=no_reply_jobs,
        release_sources=dispatcher.release_delivered_turn_sources,
    )
    gateway = _gateway(
        tmp_path,
        principal,
        turn_handoff=dispatcher.release_delivered_turn_sources,
    )
    gateway = replace(
        gateway,
        deps=replace(gateway.deps, agent_name="general", reply_effects=replies.run_effects),
    )
    gateway.deps.runtime.client.room_redact = AsyncMock(return_value=nio.RoomRedactResponse("$redaction", room_id))
    gateway.deps.runtime.client.room_send = AsyncMock(return_value=nio.RoomSendResponse("$interrupted-note", room_id))

    events = [_message(event_id=event_id, body=f"prompt {event_id}") for event_id in source_ids]
    for event in events:
        event.source["content"]["m.relates_to"] = {"rel_type": "m.thread", "event_id": "$thread"}
        await admit_dispatch_event(
            dispatcher,
            room,
            event,
            EventKind.MESSAGE,
            EventClass.ACTIONABLE,
        )

    # An earlier bot generation claimed a reply and showed a placeholder or some progress before restarting.
    await principal.replies.write_generation("gen-1")
    claimed = (
        await principal.replies.claim(
            rl.ClaimRequest(
                span_id="span-1",
                delivery_id=sources.delivery_id,
                sources=sources,
                bot_generation="gen-1",
                now_ns=10,
                membership_epoch=await principal.membership_epoch(room_id),
                new_reply_id="reply-1",
                entity_name="general",
                room_id=room_id,
                thread_id="$thread",
                empty_presentation="{}",
            ),
        )
    ).transition
    assert claimed.reply is not None
    assert claimed.claimed is not None
    shown = Presentation(segments=() if placeholder_only else (Segment(kind="answer", text="Partial answer"),))
    await principal.enqueue_reply_row(
        ReplyRowRequest(
            reply_id=claimed.reply.reply_id,
            span_id=claimed.claimed.span_id,
            decide=lambda reply, span: rl.enqueue_initial(
                reply,
                span,
                shown=encode_presentation(shown),
                placeholder_only=placeholder_only,
                prepared_revision=reply.revision,
                now_ns=20,
            ),
            placeholder_only=placeholder_only,
        ),
        PreparedReplyRow(payload={"body": "Thinking..."}),
    )
    assert await principal.claim_matrix_delivery(delivery_id=sources.delivery_id, stage=DeliveryStage.INITIAL)
    await principal.acknowledge_matrix_delivery(
        delivery_id=sources.delivery_id,
        stage=DeliveryStage.INITIAL,
        event_id="$reply",
        delivered_projections=(),
    )

    # Restart takes ownership (losing the interrupted span), and startup replay defers both sources.
    await replies.start()
    assert await dispatcher.drain_once() == len(source_ids)
    assert set(dispatcher._worker._deferred) == set(source_ids)

    bot = _bot(tmp_path, journal_store=journal_store)
    runner = runner_for(
        replace(unwrap_extracted_collaborator(bot._response_runner).deps, replies=replies, delivery_gateway=gateway),
    )
    dispatch = bot._turn_dispatcher
    store = await _store(journal_store, agent_name="general")
    reconciler = VisibleResponseReconciler(
        replace(dispatch.deps.visible_responses.deps, turn_store=store, delivery_gateway=gateway, replies=replies),
    )
    dispatch.deps = replace(
        dispatch.deps,
        response_runner=runner,
        pending_turns=principal,
        visible_responses=reconciler,
        turn_store=store,
    )
    requester = events[-1].sender
    target = MessageTarget.resolve(room_id, "$thread", source_ids[-1])
    turn = build_prepared_turn(
        requester_coalescing_key(room_id, "$thread", requester),
        [
            replace(make_pending_event(event, room, source_kind=MESSAGE_SOURCE_KIND), admitted_thread_id="$thread")
            for event in events
        ],
        queues_other_run=nothing_else_queued,
    )
    envelope = dispatch.deps.resolver.build_envelope(event=turn.event, facts=turn.facts, target=target)
    prepared = _PreparedTextDispatch(
        turn,
        turn.handled_turn,
        PreparedDispatch(
            requester,
            MessageContext(True, True, "$thread", [], [], False),
            target,
            source_ids[-1],
            envelope,
        ),
        0.0,
    )
    assert await dispatch._blocked_before_plan(prepared) is False
    turn_claim = await store.claim(prepared.handled_turn)
    assert isinstance(turn_claim, TurnClaim)
    waiting = asyncio.Event()

    @asynccontextmanager
    async def observe_lock_wait() -> AsyncIterator[None]:
        waiting.set()
        yield

    async def finish_newer_while_replay_waits() -> None:
        group.create_task(
            dispatch._handoff_pending_response(
                prepared,
                ResponseAction(kind="individual"),
                DispatchPayloadInputs((), (), ()),
                prepared.handled_turn,
                fixed=False,
                take_claim=lambda: turn_claim,
                detach_notices=lambda: None,
            ),
        )
        await asyncio.wait_for(waiting.wait(), timeout=5)
        newer = _message(event_id="$newer", body="Newer question")
        newer.source["content"]["m.relates_to"] = {"m.in_reply_to": {"event_id": source_ids[-1]}}
        newer.server_timestamp = newer.source["origin_server_ts"] = 2000
        await admit_dispatch_event(dispatcher, room, newer, EventKind.MESSAGE, EventClass.ACTIONABLE)
        await answer_journal_source(
            principal,
            journal_store.turn_records("general"),
            event_id=newer.event_id,
            room_id=room_id,
            thread_id="$thread",
            requester_id=requester,
            generation=replies.generation,
        )

    matrix_started, release_matrix = asyncio.Event(), asyncio.Event()
    if shutdown:
        client = gateway.deps.runtime.client
        transport = client.room_redact if placeholder_only else client.room_send

        async def blocked_matrix_call(
            *_args: object,
            **_kwargs: object,
        ) -> nio.RoomRedactResponse | nio.RoomSendResponse:
            matrix_started.set()
            await release_matrix.wait()
            return transport.return_value

        transport.side_effect = blocked_matrix_call

    # An interrupted replay is owned by the task waiting on the lock, not by the old deferred worker.
    owned.clear()
    with (
        patch.object(runner, "_lock_wait_indicator", return_value=observe_lock_wait),
        patch.object(replies, "claim", new=AsyncMock(wraps=replies.claim)) as claim,
    ):
        async with asyncio.TaskGroup() as group:
            await runner.lifecycle_coordinator.run_locked(target, runner.deps.runtime, finish_newer_while_replay_waits)
        try:
            if shutdown:
                await asyncio.wait_for(matrix_started.wait(), timeout=5)
                [task] = runner.inbox._inbox_response_tasks
                runner.inbox.begin_process_shutdown()
                assert await runner.inbox.finish_process_shutdown_recovery(timeout_seconds=1)
                assert task.cancelled()
                assert await store.response_recovery_ready(prepared.handled_turn)
                await _assert_supersession_cleanup_is_durable(
                    journal_database().principal("general@alice"),
                    sources,
                    placeholder_only=placeholder_only,
                )
        finally:
            release_matrix.set()
            await runner.inbox.wait_for_source_owned_inbox_responses()
    claim.assert_not_awaited()
    for event_id in source_ids:
        assert not await principal.is_pending(event_id)
    assert dispatcher._worker._deferred == {}
    if placeholder_only:
        gateway.deps.runtime.client.room_redact.assert_awaited_once()
        gateway.deps.runtime.client.room_send.assert_not_awaited()
    else:
        gateway.deps.runtime.client.room_redact.assert_not_awaited()
        gateway.deps.runtime.client.room_send.assert_awaited_once()
        content = gateway.deps.runtime.client.room_send.await_args.kwargs["content"]
        assert "Partial answer" in content["m.new_content"]["body"]
        assert INTERRUPTED_RESPONSE_NOTE in content["m.new_content"]["body"]

    with patch("mindroom.pending_event_worker.logger.warning") as mock_warning:
        dispatcher._worker._queue_lost_owners()
        assert await dispatcher.drain_once() == 0

    lost_owner_warnings = [
        call
        for call in mock_warning.call_args_list
        if call.args and call.args[0] == "pending_event_deferral_owner_lost"
    ]
    assert lost_owner_warnings == []


async def test_supersede_replay_defers_batch_with_an_extra_pending_source(
    journal_store: EventJournalStore,
    tmp_path: Path,
) -> None:
    """An interrupted reply must not leave a coalesced replay only partly settled at shutdown."""
    bot = _bot(tmp_path, journal_store=journal_store)
    principal = bot.journal_principal()
    reconciler = bot._visible_responses
    store = reconciler.deps.turn_store
    inbox = unwrap_extracted_collaborator(bot._response_runner).inbox
    room_id, thread_id = "!room:localhost", "$thread"
    source_ids = ("$event-1", "$event-2")
    async with reply_span(
        principal,
        source_event_id=source_ids[0],
        room_id=room_id,
        thread_id=thread_id,
        entity_name="general",
        placeholder_event_id="$reply",
    ):
        pass  # The old generation went away after showing its placeholder.
    room = nio.MatrixRoom(room_id, BOT_USER_ID)
    extra = _message(event_id=source_ids[1], body="Follow-up prompt")
    extra.source["content"]["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread_id}
    await admit_dispatch_event(bot._journal_dispatcher, room, extra, EventKind.MESSAGE, EventClass.ACTIONABLE)
    assert await bot._reply_runtime.start() == frozenset({source_ids[0]})

    record = TurnRecord.create(
        source_ids,
        completed=False,
        conversation_target=MessageTarget.resolve(room_id, thread_id, source_ids[-1]),
    )
    assert await store.response_recovery_ready(record)
    waiting = asyncio.Event()

    async def wait_for_shutdown(*_args: object, **_kwargs: object) -> None:
        waiting.set()
        await asyncio.Future[None]()

    client = bot.client
    assert client is not None
    redact = client.room_redact = AsyncMock(side_effect=wait_for_shutdown)
    send = client.room_send = AsyncMock(side_effect=wait_for_shutdown)
    superseded: bool | None = None

    async def replay() -> None:
        nonlocal superseded
        superseded = await reconciler.settle_superseded_turn(record)
        await wait_for_shutdown()

    task = inbox.track_inbox_response(
        replay(),
        name="inbox_response:coalesced_replay",
        room_id=room_id,
        recovery_proof_ready=lambda: store.response_recovery_ready(record),
        source_event_ids=source_ids,
    )
    try:
        # Without the guard the replay blocks in Matrix cleanup instead of reaching its normal continuation.
        await asyncio.wait_for(waiting.wait(), timeout=5)
    finally:
        inbox.begin_process_shutdown()
        recovered = await inbox.finish_process_shutdown_recovery(timeout_seconds=1)

    assert recovered
    assert task.cancelled()
    assert superseded is False
    assert await principal.pending_among(source_ids) == frozenset(source_ids)
    reply = await principal.replies.for_sources(source_ids)
    assert reply is not None
    assert not reply.terminal
    assert await store.response_recovery_ready(record)
    redact.assert_not_awaited()
    send.assert_not_awaited()


async def test_agent_bot_wires_reply_runtime_release_sources(tmp_path: Path) -> None:
    """AgentBot wires ReplyRuntime.release_sources to JournalDispatcher.release_delivered_turn_sources."""
    bot = _bot(tmp_path)
    assert bot._reply_runtime.release_sources == bot._journal_dispatcher.release_delivered_turn_sources


@pytest.mark.parametrize(
    ("error", "retriable"),
    [
        (ReplyMembershipPendingError(), True),
        (RevisionSnapshotChangedError("Conversation revision changed before locked response preparation"), True),
        (RuntimeError("unexpected edit failure"), False),
    ],
    ids=["reply_membership_pending", "revision_snapshot_changed", "unexpected_runtime_error"],
)
async def test_edit_regeneration_retriable_handoff_keeps_edit_pending_and_logs_info(
    journal_store: EventJournalStore,
    tmp_path: Path,
    error: Exception,
    retriable: bool,
) -> None:
    """Pre-claim retriable handoff errors leave the edit pending in the journal and log info without failing."""
    principal = journal_store.principal("assistant@alice")
    harness = _harness(tmp_path, turn_record=_turn_record())
    event, event_info = _edit_event()
    await principal.admit(
        InboundEvent(
            event_id=event.event_id,
            room_id=harness.room.room_id,
            thread_id=None,
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender=event.sender,
            origin_server_ts=event.server_timestamp,
            source=event.source,
        ),
    )
    assert await principal.is_pending(event.event_id)

    logger = MagicMock()
    replies = MagicMock()
    replies.waits_to_claim.return_value = False
    retried: list[tuple[str, tuple[str, ...]]] = []
    inbox = InboxResponses(
        logger=logger,
        replies=replies,
        retry_approval_sources=lambda room_id, event_ids: retried.append((room_id, event_ids)),
        runtime=MagicMock(phase=RunPhase.ACCEPTING),
    )
    settle_sources = AsyncMock(side_effect=principal.settle_many)
    harness.regenerator.deps = replace(
        harness.regenerator.deps,
        response_runner=MagicMock(inbox=inbox),
        settle_sources=settle_sources,
    )

    with patch.object(harness.regenerator, "_run_regeneration", AsyncMock(side_effect=error)):
        assert (
            await harness.regenerator.handle_message_edit(
                harness.room,
                event,
                event_info,
                make_ingress_facts(event.sender, source_kind=EDIT_SOURCE_KIND, requester_user_id=event.sender),
            )
            is True
        )
        (task,) = tuple(inbox._inbox_response_tasks)
        results = await asyncio.gather(task, return_exceptions=True)

    assert results == [error]
    assert retried == [(harness.room.room_id, (event.event_id,))]
    if retriable:
        settle_sources.assert_not_awaited()
        assert await principal.is_pending(event.event_id)
        logger.info.assert_called_once_with(
            "inbox_response_task_retrying",
            task_name=f"edit_regeneration:{event.event_id}",
            exception_type=error.__class__.__name__,
            error=str(error),
        )
        logger.error.assert_not_called()
    else:
        settle_sources.assert_awaited_once_with((event.event_id,))
        assert not await principal.is_pending(event.event_id)
        logger.error.assert_called_once_with(
            "inbox_response_task_failed",
            task_name=f"edit_regeneration:{event.event_id}",
            exception_type=error.__class__.__name__,
            error=str(error),
        )
        logger.info.assert_not_called()
