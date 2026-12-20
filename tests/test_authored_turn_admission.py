"""Ingress and routing tests for the admitted authored-turn hook."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import nio
import pytest

from mindroom import plugin_api
from mindroom.authorization import ReplyMembershipPendingError
from mindroom.cancellation import classify_cancel_source, request_task_cancel
from mindroom.config.cold_cache import ColdCacheConfig
from mindroom.config.models import ModelConfig
from mindroom.dispatch_recovery_context import turn_dispatch_recovery_active
from mindroom.event_journal.models import (
    EventClass,
    EventKind,
    IngestionBatchAdmission,
    IngestionRecordAdmission,
    IngestionRecordDisposition,
)
from mindroom.hooks import authored as authored_hooks
from mindroom.matrix.client_visible_messages import RawRoomEventResponse
from mindroom.matrix.journal_ingress import _inbound_event, _projected_event
from mindroom.matrix.room_membership import capture_room_dispatch_evidence, observe_sync_room_changes
from mindroom.matrix_content_keys import STREAM_STATUS_KEY, STREAM_STATUS_PENDING
from mindroom.plugin_api import (
    EVENT_MESSAGE_AFTER_RESPONSE,
    EVENT_MESSAGE_CANCELLED,
    EVENT_TURN_AUTHORED,
    EVENT_TURN_RESOLVE_PLAN,
    AuthoredReply,
    hook,
)
from mindroom.reply_lifecycle import SpanOutcome
from mindroom.reply_scope import current_span
from mindroom.response_sources import Owned
from tests.access_schema_support import (
    OBSERVER_USER_ID,
    joined_members_response,
    member_event,
    membership_index,
    refresh_memberships,
    with_responder_access,
)
from tests.authored_turn_helpers import (
    _authored_bot,
    _human_event,
    _human_request,
    _live_request,
    install_authored_hooks,
)
from tests.bot_helpers import unique_room_send_responses
from tests.fakes.scripted_model import ScriptedModel, answer
from tests.response_runner_helpers import _bot, _config, _noop_typing
from tests.runtime_fixture_helpers import make_matrix_client_mock, runtime_paths_for
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_inputs import drain_coalescing
from tests.support.turn_mocks import install_model_providers, patch_response_runner_module
from tests.test_reply_records_turns import _reply, _span_outcomes, _stop, _streaming_bot

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.plugin_api import (
        AfterResponseContext,
        AuthoredTurn,
        AuthoredTurnContext,
        CancelledResponseContext,
        TurnPlanContext,
    )
    from mindroom.reply_scope import SpanHandle
    from mindroom.reply_turn.locked_turn import LockedTurns


async def _publish_reply_room_grant(bot: AgentBot, room_id: str, grant_room: str) -> None:
    if grant_room == "current":
        observer = make_matrix_client_mock()
        observer.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[room_id])
        observer.joined_members.return_value = joined_members_response(room_id, "@user:localhost")
        await refresh_memberships(bot.orchestrator.agent_reply_memberships, bot.config, bot.runtime_paths, observer)
    elif grant_room == "cross":
        bot.orchestrator.agent_reply_memberships = await membership_index(bot.config, {"grant": {"@user:localhost"}})
        # Process parsed evidence on the control account without publishing a new grant snapshot yet.
        grant_room_id = "!grant:example.com"
        observer = make_matrix_client_mock(user_id=OBSERVER_USER_ID)
        observer.rooms = {grant_room_id: nio.MatrixRoom(grant_room_id, OBSERVER_USER_ID)}
        observed = capture_room_dispatch_evidence(observer, grant_room_id)
        assert observed is not None
        assert observed()
        observe_sync_room_changes(
            observer,
            grant_room_id,
            state=[member_event("@user:localhost", "leave", previous="join")],
            timeline=[],
        )
        assert not observed()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize(
    ("room_grant", "grant"),
    [
        ("current", "none"),
        ("cross", "none"),
        ("none", "users"),
        ("none", "admin"),
        ("current", "users"),
        ("cross", "users"),
        ("current", "revoked_during_planning"),
    ],
)
async def test_only_explicit_reply_access_offers_an_authored_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    room_grant: str,
    grant: str,
) -> None:
    """Membership alone still gets an ordinary answer, without even running the optional source proof."""
    bot = _bot(tmp_path)
    request, _ = _human_request(bot)
    unique_room_send_responses(bot.client)
    with_responder_access(
        bot.config,
        bot.agent_name,
        current_room_members=room_grant == "current",
        members_of_rooms=["grant"] if room_grant == "cross" else [],
        users=["@us*:localhost"] if grant in {"users", "revoked_during_planning"} else [],
    )
    if grant == "admin":
        bot.config.administrators = ["@user:localhost"]
    await _publish_reply_room_grant(bot, request.room_id, room_grant)

    runner = unwrap_extracted_collaborator(bot._response_runner)
    assert await runner.locked.request_remains_authorized(request)
    read = AsyncMock(wraps=authored_hooks._read_unedited_source)
    monkeypatch.setattr(authored_hooks, "_read_unedited_source", read)
    model = ScriptedModel([answer("Ordinary answer")])
    install_model_providers(monkeypatch, {"default": model})
    offered: list[AuthoredTurn] = []
    answers: list[tuple[str, AuthoredTurn | None]] = []

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> None:
        offered.append(ctx.turn)

    @hook(EVENT_MESSAGE_AFTER_RESPONSE)
    async def after(ctx: AfterResponseContext) -> None:
        answers.append((ctx.result.response_text, ctx.authored_turn))

    @hook(EVENT_TURN_RESOLVE_PLAN)
    async def revoke(_ctx: TurnPlanContext) -> None:
        span = current_span()
        assert span is not None
        assert span.reply_model is None  # The early registry admitted the offer.
        live = bot.config.model_copy(deep=True)
        with_responder_access(live, bot.agent_name, current_room_members=True)
        bot.orchestrator.config = live

    hooks = [authored, after, revoke] if grant == "revoked_during_planning" else [authored, after]
    install_authored_hooks(bot, hooks)
    with (
        _live_request(request),
        patch_response_runner_module(typing_indicator=_noop_typing, should_use_streaming=AsyncMock(return_value=False)),
    ):
        assert isinstance(await runner.generate_response(request), Owned)
    assert len(model.requests) == 1
    if grant in {"users", "admin"}:
        [turn] = offered
        assert answers == [("Ordinary answer", turn)]
    else:
        assert offered == []
        read.assert_not_awaited()
        assert answers == [("Ordinary answer", None)]


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("stage", ["declined", "unavailable", "fixed"])
async def test_revoked_reply_access_after_authored_attempt_never_reaches_title_or_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    """A claimed reply settles quietly when its grant is revoked with the offer still in flight."""
    bot = _bot(tmp_path)
    assert bot.client is not None
    unique_room_send_responses(bot.client)
    with_responder_access(bot.config, bot.agent_name, users=["@user:localhost"])
    request, _ = _human_request(bot)
    title = Mock()
    request = replace(request, queue_prompt_title=title)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    model = ScriptedModel([answer("Ordinary answer")])
    install_model_providers(monkeypatch, {"default": model})
    entered, release = asyncio.Event(), asyncio.Event()
    handles: list[SpanHandle] = []
    offered: list[str] = []

    async def hold() -> None:
        handle = current_span()
        assert handle is not None
        handles.append(handle)
        entered.set()
        await release.wait()

    async def unavailable(_locked: LockedTurns, _room_id: str, _event_id: str) -> ResolvedVisibleMessage | None:
        await hold()
        raise OSError

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply | None:
        offered.append(ctx.turn.turn_id)
        await hold()
        return AuthoredReply("Public reply") if stage == "fixed" else None

    if stage == "unavailable":
        monkeypatch.setattr(authored_hooks, "_read_unedited_source", unavailable)
    install_authored_hooks(bot, [authored])
    with (
        _live_request(request),
        patch_response_runner_module(typing_indicator=_noop_typing, should_use_streaming=AsyncMock(return_value=False)),
    ):
        async with asyncio.timeout(10), asyncio.TaskGroup() as tasks:
            turn = tasks.create_task(runner.generate_response(request))
            await entered.wait()
            live = bot.config.model_copy(deep=True)
            with_responder_access(live, bot.agent_name)
            bot.orchestrator.config = live
            release.set()

    assert isinstance(turn.result(), Owned)
    assert offered == ([] if stage == "unavailable" else [request.turn_id])
    title.assert_not_called()
    assert not model.requests
    [handle] = handles
    assert handle.exited
    assert [call.kwargs["content"].get(STREAM_STATUS_KEY) for call in bot.client.room_send.await_args_list] == [
        STREAM_STATUS_PENDING,
    ]
    assert [call.args[1] for call in bot.client.room_redact.await_args_list] == ["$sent1"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("claimed", [False, True], ids=["declined", "claimed"])
@pytest.mark.parametrize("pending", [False, True], ids=["joined", "pending-membership"])
async def test_room_only_reload_cannot_retry_or_generate_after_a_claim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    claimed: bool,
    pending: bool,
) -> None:
    """Only a decline can continue as an ordinary answer after losing the explicit grant."""
    bot = _bot(tmp_path)
    assert bot.client is not None
    unique_room_send_responses(bot.client)
    with_responder_access(bot.config, bot.agent_name, users=["@user:localhost"])
    request, _ = _human_request(bot)
    title = Mock()
    request = replace(request, queue_prompt_title=title)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    model = ScriptedModel([answer("Ordinary answer")])
    install_model_providers(monkeypatch, {"default": model})
    prepared = AsyncMock(wraps=runner.prepare_response_runtime)
    monkeypatch.setattr(runner, "prepare_response_runtime", prepared)
    offers: list[str] = []
    answers: list[str] = []

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply | None:
        offers.append(ctx.turn.turn_id)
        live = bot.config.model_copy(deep=True)
        with_responder_access(live, bot.agent_name, current_room_members=True)
        bot.orchestrator.config = live
        if not pending:
            await _publish_reply_room_grant(bot, request.room_id, "current")
        return AuthoredReply("Claimed answer") if claimed else None

    @hook(EVENT_MESSAGE_AFTER_RESPONSE)
    async def after(ctx: AfterResponseContext) -> None:
        answers.append(ctx.result.response_text)

    install_authored_hooks(bot, [authored, after])
    with (
        _live_request(request),
        patch_response_runner_module(typing_indicator=_noop_typing, should_use_streaming=AsyncMock(return_value=False)),
    ):
        if pending and not claimed:
            with pytest.raises(ReplyMembershipPendingError):
                await runner.generate_response(request)
            prepared.assert_not_awaited()
            title.assert_not_called()
            await _publish_reply_room_grant(bot, request.room_id, "current")
        assert isinstance(await runner.generate_response(request), Owned)

    assert offers == [request.turn_id]
    if claimed:
        assert not answers
        prepared.assert_not_awaited()
        title.assert_not_called()
        assert not model.requests
    else:
        assert answers == ["Ordinary answer"]
        prepared.assert_awaited_once()
        title.assert_called_once()
        assert len(model.requests) == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("stage", ["declined", "claimed", "final-check"])
async def test_stop_latched_during_authored_turn_prevents_either_kind_of_answer(  # noqa: PLR0915 - one real Stop flow
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    """A real Stop survives swallowed cancellation in either the callback or the fixed reply's final read."""
    bot = await _streaming_bot(tmp_path)
    bot.config.defaults.show_stop_button = True
    with_responder_access(bot.config, bot.agent_name, users=["@user:localhost"])
    request, _ = _human_request(bot)
    bot.client.get_presence.return_value = nio.PresenceGetResponse("@user:localhost", "online", None, True, None)
    title = Mock()
    request = replace(request, queue_prompt_title=title)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    settle_fixed = AsyncMock(wraps=runner._settle_fixed_reply)
    monkeypatch.setattr(runner, "_settle_fixed_reply", settle_fixed)
    gateway = runner.deps.delivery_gateway
    deliver = AsyncMock(wraps=gateway.deliver_final)
    monkeypatch.setattr(type(gateway), "deliver_final", deliver)
    model = ScriptedModel([answer("Ordinary answer")])
    install_model_providers(monkeypatch, {"default": model})
    entered = asyncio.Event()
    swallowed = []
    cancelled: list[str | None] = []

    async def wait_for_stop() -> None:
        entered.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError as exc:
            swallowed.append(classify_cancel_source(exc))
            task = asyncio.current_task()
            assert task is not None
            task.uncancel()

    @hook(EVENT_TURN_AUTHORED)
    async def authored(_ctx: AuthoredTurnContext) -> AuthoredReply | None:
        if stage != "final-check":
            await wait_for_stop()
            return AuthoredReply("Public reply") if stage == "claimed" else None
        relations = bot.client.room_get_event_relations

        async def final_read(*args: object, **kwargs: object) -> AsyncIterator[nio.RoomMessageText]:
            await wait_for_stop()
            async for relation in relations(*args, **kwargs):
                yield relation

        bot.client.room_get_event_relations = final_read
        return AuthoredReply("Public reply")

    @hook(EVENT_MESSAGE_CANCELLED)
    async def on_cancelled(ctx: CancelledResponseContext) -> None:
        cancelled.append(ctx.info.failure_reason)

    install_authored_hooks(bot, [authored, on_cancelled])
    with (
        _live_request(request),
        patch_response_runner_module(typing_indicator=_noop_typing, should_use_streaming=AsyncMock(return_value=False)),
    ):
        async with asyncio.timeout(10), asyncio.TaskGroup() as tasks:
            turn = tasks.create_task(runner.generate_response(request))
            await entered.wait()
            while (reply := await _reply(bot)).stop_button_event_id is None:  # noqa: ASYNC110 - await the sent button
                await asyncio.sleep(0.01)
            assert reply.event_id == "$sent1"
            assert await (await _stop(bot, reply.event_id, 7))

    assert isinstance(turn.result(), Owned)
    assert swallowed == ["user_stop"]
    title.assert_not_called()
    if stage == "final-check":
        settle_fixed.assert_awaited_once()
        [span] = await bot.journal_principal().replies.spans(reply.reply_id)
        assert span.authored_claimed
    else:
        settle_fixed.assert_not_awaited()
    deliver.assert_not_awaited()
    assert not model.requests
    assert cancelled == ["cancelled_by_user"]
    assert await _span_outcomes(bot, reply) == [SpanOutcome.CANCELLED]


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("exit_path", ["shutdown", "takeover", "release", "no-placeholder", "decline"])
async def test_accepted_authored_turn_is_never_replayed_as_generation(  # noqa: C901, PLR0915
    tmp_path: Path,
    journal_database: Callable[[], EventJournalStore],
    monkeypatch: pytest.MonkeyPatch,
    exit_path: str,
) -> None:
    """Interrupt after the hook returns, then let a successor find any pending source on the same database."""
    bot = _authored_bot(tmp_path, journal_store=journal_database())
    successor = _authored_bot(tmp_path, journal_store=journal_database())
    client = bot.client
    assert client is not None
    assert successor.client is not None
    unique_room_send_responses(client)
    unique_room_send_responses(successor.client)
    await bot._reply_runtime.start()
    mentions = {"m.mentions": {"user_ids": [bot.matrix_id.full_id]}}
    request, _ = _human_request(bot, **mentions)
    title = Mock()
    request = replace(request, queue_prompt_title=title)
    source_id = request.response_envelope.source_event_id
    event = _human_event(source_id, mentions)
    successor.client.rooms = {request.room_id: nio.MatrixRoom(request.room_id, successor.matrix_id.full_id)}
    successor.client._send = AsyncMock(return_value=RawRoomEventResponse(event))
    principal = bot.journal_principal()
    await principal.admit(
        _inbound_event(request.room_id, event, EventKind.MESSAGE, EventClass.ACTIONABLE),
        _projected_event(request.room_id, event, EventKind.MESSAGE, self_sender=bot.matrix_id.full_id),
    )
    model = ScriptedModel([answer("Ordinary answer")])
    install_model_providers(monkeypatch, {"default": model})
    runner = unwrap_extracted_collaborator(bot._response_runner)
    replay = unwrap_extracted_collaborator(successor._response_runner)
    if exit_path == "no-placeholder":
        monkeypatch.setattr(runner, "_has_queued_forced_compaction", AsyncMock(return_value=True))
    paused = asyncio.Event()
    offers: list[str] = []
    relations = client.room_get_event_relations

    async def block(*_args: object, **_kwargs: object) -> None:
        paused.set()
        await asyncio.Future()

    async def final_read(*args: object, **kwargs: object) -> AsyncIterator[nio.RoomMessageText]:
        await block()
        async for relation in relations(*args, **kwargs):
            yield relation

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply | None:
        offers.append(ctx.turn.source_event_id)
        if exit_path == "decline":
            return None
        client.room_get_event_relations = final_read
        return AuthoredReply("Claimed answer")

    if exit_path == "decline":
        monkeypatch.setattr(runner, "prepare_response_runtime", block)
    install_authored_hooks(bot, [authored])
    install_authored_hooks(successor, [authored])
    with patch_response_runner_module(
        typing_indicator=_noop_typing,
        should_use_streaming=AsyncMock(return_value=False),
    ):
        with _live_request(request):
            async with asyncio.timeout(10):
                turn = asyncio.create_task(runner.generate_response(request))
                try:
                    await paused.wait()
                finally:
                    orderly = exit_path in {"shutdown", "takeover", "decline"}
                    request_task_cancel(turn, process_shutdown=orderly)
                    if orderly:
                        with pytest.raises(asyncio.CancelledError):
                            await turn
                    else:
                        assert isinstance(await turn, Owned)
        assert not model.requests
        assert await principal.is_pending(source_id) is (exit_path in {"shutdown", "takeover", "decline"})
        if exit_path == "takeover":
            # The replacement has claimed the generation but startup has not swept the old current span yet.
            await successor._reply_runtime.take_ownership()
            await replay.generate_response(request)
        else:
            await successor._take_over_replies()
            if exit_path == "shutdown":
                await successor._journal_dispatcher.drain_once()
                await drain_coalescing(successor)
            elif await principal.is_pending(source_id):
                await replay.generate_response(request)

    assert not await principal.is_pending(source_id)
    assert offers == [source_id]
    if exit_path == "decline":
        assert len(model.requests) == 1
        assert title.call_count == 2
    else:
        assert not model.requests
        title.assert_not_called()
        successor.client.room_send.assert_not_awaited()
        assert await _span_outcomes(bot, await _reply(bot)) == [SpanOutcome.SUPPRESSED]
        assert client.room_send.await_count == int(exit_path != "no-placeholder")


@pytest.mark.asyncio
async def test_authored_hook_timeout_still_runs_the_ordinary_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The optional hook's own deadline must not latch a user Stop."""
    bot = _authored_bot(tmp_path)
    request, _ = _human_request(bot)
    title = Mock()
    request = replace(request, queue_prompt_title=title)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    model = ScriptedModel([answer("Ordinary answer")])
    install_model_providers(monkeypatch, {"default": model})
    timed_out = asyncio.Event()

    @hook(EVENT_TURN_AUTHORED, timeout_ms=10)
    async def authored(_ctx: AuthoredTurnContext) -> AuthoredReply:
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            timed_out.set()
        return AuthoredReply("Too late")

    install_authored_hooks(bot, [authored])
    with (
        _live_request(request),
        patch_response_runner_module(typing_indicator=_noop_typing, should_use_streaming=AsyncMock(return_value=False)),
    ):
        assert isinstance(await runner.generate_response(request), Owned)
    assert timed_out.is_set()
    title.assert_called_once_with()
    assert len(model.requests) == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_after_response_projects_authored_authority_again_for_each_observer(tmp_path: Path) -> None:
    """A later observer still sees the public reply, without an authored capability revoked by the first."""
    bot = _authored_bot(tmp_path)
    unique_room_send_responses(bot.client)
    request, _ = _human_request(bot)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    seen: list[tuple[str, AuthoredTurn | None]] = []

    @hook(EVENT_TURN_AUTHORED)
    async def authored(_ctx: AuthoredTurnContext) -> AuthoredReply:
        return AuthoredReply("Public reply")

    @hook(EVENT_MESSAGE_AFTER_RESPONSE, priority=10)
    async def revoke(ctx: AfterResponseContext) -> None:
        seen.append((ctx.result.response_text, ctx.authored_turn))
        live = bot.config.model_copy(deep=True)
        with_responder_access(live, bot.agent_name)
        bot.orchestrator.config = live

    @hook(EVENT_MESSAGE_AFTER_RESPONSE, priority=20)
    async def observe(ctx: AfterResponseContext) -> None:
        seen.append((ctx.result.response_text, ctx.authored_turn))

    install_authored_hooks(bot, [authored, revoke, observe])
    with _live_request(request), patch_response_runner_module(typing_indicator=_noop_typing):
        assert isinstance(await runner.generate_response(request), Owned)

    first, later = seen
    assert first[0] == "Public reply"
    assert first[1] is not None
    assert later == ("Public reply", None)


@pytest.mark.asyncio
async def test_journal_offers_only_the_first_live_admission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Dispatch a live event, its redelivery, and pending journal work without a live admission."""
    bot = _authored_bot(tmp_path)
    assert bot.client is not None
    unique_room_send_responses(bot.client)
    room = nio.MatrixRoom("!room:localhost", bot.matrix_id.full_id)
    bot.client.rooms = {room.room_id: room}
    mentions = {"m.mentions": {"user_ids": [room.own_user_id]}}
    fresh = _human_event("$fresh", mentions)
    pending = _human_event("$pending", mentions)
    restarted = _human_event("$restarted", mentions)
    bot.client._send = AsyncMock(return_value=RawRoomEventResponse(fresh))
    model = ScriptedModel([answer("Ordinary answer to the replay"), answer("Ordinary answer after restart")])
    install_model_providers(monkeypatch, {"default": model})
    offered: list[str] = []
    recovering: list[bool] = []

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply:
        offered.append(ctx.turn.source_event_id)
        recovering.append(turn_dispatch_recovery_active())
        return AuthoredReply("Public reply")

    install_authored_hooks(bot, [authored])
    journal = bot._journal_dispatcher
    principal = bot.journal_principal()
    generation, stream_id = uuid4(), uuid4()
    await principal.load_or_create_ingestion_consumer(new_generation=generation)
    await principal.bind_ingestion_stream(generation=generation, stream_id=stream_id)

    async def ingest(event: nio.RoomMessageText, sequence: int, live_generation: str | None) -> None:
        admission = IngestionRecordAdmission(
            IngestionRecordDisposition.SEMANTIC_EVENT,
            event=_inbound_event(room.room_id, event, EventKind.MESSAGE, EventClass.ACTIONABLE),
            live_turn_generation=live_generation,
            projected=_projected_event(room.room_id, event, EventKind.MESSAGE, self_sender=room.own_user_id),
        )
        await principal.admit_ingestion_batch(IngestionBatchAdmission(stream_id, sequence, (admission,)))
        # Draining can start immediately when the receipt commits, before any after-admission callback.
        journal.wake()

    await ingest(fresh, 1, journal.runtime_generation)
    with patch_response_runner_module(
        typing_indicator=_noop_typing,
        should_use_streaming=AsyncMock(return_value=False),
    ):
        assert await journal.drain_once() == 1
        await drain_coalescing(bot)
        assert offered == [fresh.event_id]
        await ingest(fresh, 2, journal.runtime_generation)
        assert await journal.drain_once() == 0
        bot.client._send = AsyncMock(return_value=RawRoomEventResponse(pending))
        await ingest(pending, 3, None)
        assert await journal.drain_once() == 1
        await drain_coalescing(bot)
        bot.client._send = AsyncMock(return_value=RawRoomEventResponse(restarted))
        await ingest(restarted, 4, "earlier-runtime-generation")
        assert await journal.drain_once() == 1
        await drain_coalescing(bot)
    assert offered == [fresh.event_id]
    assert len(model.requests) == 2
    assert recovering == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("html", "body", "mentioned", "offers"),
    [
        pytest.param(
            '<p><a href="https://matrix.to/#/@mindroom_general:localhost">@General</a>\u00a0!approve</p>',
            "@General\u00a0!approve",
            "@mindroom_general:localhost",
            True,
            id="nbsp-mention",
        ),
        pytest.param(
            '<p><a href="https://matrix.to/#/@mindroom_general:localhost">@General</a> !approve</p>',
            "@General !approve",
            "@mindroom_general:localhost",
            True,
            id="stock-mention",
        ),
        pytest.param(
            '<p><a href="https://matrix.to/#/@mindroom_general:localhost">@General</a>  !approve</p>',
            "@General  !approve",
            "@mindroom_general:localhost",
            False,
            id="collapsed-pill-space",
        ),
        pytest.param("<p><strong>!approve</strong></p>", "!approve", None, True, id="lossless-emphasis"),
        pytest.param("<code>!approve</code>", "!approve", None, False, id="code"),
        pytest.param('<a href="https://example.org">!approve</a>', "!approve", None, False, id="unrelated-link"),
        pytest.param(
            '<a href="https://matrix.to/#/@other:localhost">@General</a>\u00a0!approve',
            "@General\u00a0!approve",
            "@mindroom_general:localhost",
            False,
            id="wrong-pill",
        ),
        pytest.param(
            '<a href="https://matrix.to/#/@mindroom_general:localhost">@General</a>\u00a0!approve',
            "@General\u00a0!approve",
            "@other:localhost",
            False,
            id="wrong-structured-id",
        ),
        pytest.param("<blockquote>!approve</blockquote>", "!approve", None, False, id="quoted"),
        pytest.param("<s>!approve</s>", "!approve", None, False, id="strike"),
        pytest.param("<span data-mx-spoiler>!approve</span>", "!approve", None, False, id="spoiler"),
        pytest.param("<p>!approve\nnow</p>", "!approve\nnow", None, False, id="collapsed-whitespace"),
        pytest.param("<p>!approve<br>\nnow</p>", "!approve\nnow", None, True, id="explicit-line-break"),
        pytest.param("<p>!cancel</p>", "!approve", None, False, id="divergent"),
        pytest.param("<strong>!approve", "!approve", None, False, id="unbalanced"),
        pytest.param('<strong style="display:none">!approve</strong>', "!approve", None, False, id="unsafe"),
    ],
)
async def test_rich_authority_matches_the_original_plain_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    html: str,
    body: str,
    mentioned: str | None,
    *,
    offers: bool,
) -> None:
    """The stock leading pill has a structured responder ID; other links and hidden text are not authority."""
    bot = _authored_bot(tmp_path)
    assert bot.client is not None
    unique_room_send_responses(bot.client)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    model = ScriptedModel([answer("Ordinary")])
    install_model_providers(monkeypatch, {"default": model})
    content = {"m.mentions": {"user_ids": [mentioned]}} if mentioned else {}
    request, _ = _human_request(bot, body=body, format="org.matrix.custom.html", formatted_body=html, **content)
    seen: list[str] = []

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply:
        if await ctx.turn.source_is_current():
            seen.append(ctx.turn.text)
        return AuthoredReply("Approved")

    install_authored_hooks(bot, [authored])
    with _live_request(request), patch_response_runner_module(typing_indicator=_noop_typing):
        await runner.generate_response(request)

    assert seen == ([body] if offers else [])
    assert len(model.requests) == int(not offers)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mentions", "expected"),
    [
        pytest.param({"user_ids": ["@mindroom_general:localhost"]}, ("@mindroom_general:localhost",), id="responder"),
        pytest.param({"user_ids": ["@other:localhost"]}, ("@other:localhost",), id="other-user"),
        pytest.param(
            {"user_ids": ["@other:localhost", "@mindroom_general:localhost"]},
            ("@other:localhost", "@mindroom_general:localhost"),
            id="multiple",
        ),
        pytest.param({"user_ids": ["@other:localhost", "@other:localhost"]}, None, id="duplicate"),
        pytest.param({"user_ids": ["@other:localhost"], "room": True}, None, id="room-wide"),
        pytest.param({"user_ids": ["@other:localhost"], "room": 0}, None, id="malformed-room"),
        pytest.param({"user_ids": ["@other:localhost"], "room": False}, ("@other:localhost",), id="not-room-wide"),
        pytest.param({"user_ids": ["@other:localhost", "@display name:localhost"]}, None, id="malformed-id"),
        pytest.param({"user_ids": ["@other:localhost", "@missing-domain"]}, None, id="missing-domain"),
        pytest.param({"user_ids": "@other:localhost"}, None, id="not-an-array"),
        pytest.param(None, None, id="no-structured-mentions"),
    ],
)
async def test_authored_turn_uses_only_verified_structured_mentions(
    tmp_path: Path,
    mentions: object,
    expected: tuple[str, ...] | None,
) -> None:
    """The exact structured IDs are distinct from the turn's display prefix and responder."""
    bot = _authored_bot(tmp_path)
    unique_room_send_responses(bot.client)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    content = {} if mentions is None else {"m.mentions": mentions}
    request, _ = _human_request(bot, body="@General Question", **content)
    observed: list[tuple[str, tuple[str, ...] | None]] = []

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply:
        observed.append((ctx.turn.text, ctx.turn.mention_user_ids))
        return AuthoredReply("Fixed answer")

    install_authored_hooks(bot, [authored])
    with _live_request(request), patch_response_runner_module(typing_indicator=_noop_typing):
        await runner.generate_response(request)

    assert observed == [("@General Question", expected)]


@pytest.mark.asyncio
@pytest.mark.parametrize("rich", [False, True])
async def test_authored_turn_rechecks_structured_mentions_and_rich_authority(tmp_path: Path, *, rich: bool) -> None:
    """Changing only the structured mentions or rich body invalidates the source on recheck."""
    bot = _authored_bot(tmp_path)
    assert bot.client is not None
    client = bot.client
    unique_room_send_responses(client)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    if rich:
        content = {"format": "org.matrix.custom.html", "body": "!approve", "formatted_body": "<b>!approve</b>"}
        request, timestamp = _human_request(bot, **content)
        changed = _human_event("$event", {**content, "formatted_body": "<code>!approve</code>"})
    else:
        request, timestamp = _human_request(bot, **{"m.mentions": {"user_ids": ["@other:localhost"]}})
        changed = _human_event("$event", {"m.mentions": {"user_ids": [bot.matrix_id.full_id]}})
    changed.source["origin_server_ts"] = timestamp
    changed.server_timestamp = timestamp
    checks: list[bool] = []

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply:
        checks.append(await ctx.turn.source_is_current())
        client._send = AsyncMock(return_value=RawRoomEventResponse(changed))
        checks.append(await ctx.turn.source_is_current())
        return AuthoredReply("Must not be published")

    install_authored_hooks(bot, [authored])
    with _live_request(request), patch_response_runner_module(typing_indicator=_noop_typing):
        await runner.generate_response(request)

    assert checks == [True, False]


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_model", [True, False])
async def test_authored_turn_never_runs_after_cold_cache_judging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    explicit_model: bool,
) -> None:
    """A known model can settle a fixed answer, but a model-assisted route never offers the hook."""
    bot = _authored_bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    unique_room_send_responses(bot.client)
    request, _ = _human_request(bot, thread_id="$event")
    request = replace(request, scheduled_model="default" if explicit_model else None)
    config = runner.deps.runtime.config
    config.models["cheap"] = ModelConfig(provider="openai", id="cheap-model")
    config.agents["general"].cheap_model = "cheap"
    config.defaults.cold_cache = ColdCacheConfig()
    judge = AsyncMock(return_value="cheap")
    model = ScriptedModel([answer("Ordinary answer")])
    install_model_providers(monkeypatch, {"default": model, "cheap": model})
    offered: list[str] = []

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply:
        offered.append(ctx.turn.model_name)
        return AuthoredReply("Fixed answer")

    install_authored_hooks(bot, [authored])
    with (
        _live_request(request),
        patch_response_runner_module(typing_indicator=_noop_typing, select_cold_cache_model=judge),
    ):
        await runner.generate_response(request)

    assert offered == (["default"] if explicit_model else [])
    assert judge.await_count == len(model.requests) == (0 if explicit_model else 1)


def test_isolated_route_uses_effective_configured_endpoint(tmp_path: Path) -> None:
    """Resolve an operator choice before constructing a turn or authenticating to a provider."""
    config = _config(tmp_path)
    runtime_paths = runtime_paths_for(config)
    config.models["default"] = ModelConfig(
        provider="llama_cpp",
        id="fixture",
        extra_kwargs={"base_url": "http://127.0.0.1:1/v1", "client_params": {"base_url": "http://localhost:2/v1/"}},
    )
    assert plugin_api.isolated_route(config, runtime_paths, "default") == plugin_api.IsolatedModelRoute(
        model_name="default",
        provider="llama_cpp",
        model_id="fixture",
        api="chat_completions",
        endpoint="http://localhost:2/v1/chat/completions",
    )
    assert plugin_api.isolated_route(config, runtime_paths, "missing") is None
