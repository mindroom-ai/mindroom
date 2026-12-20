"""A live authored turn shares the existing admission and final Matrix delivery owners."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, Mock

import nio
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from fastapi import FastAPI, HTTPException, Request
from nio.durable import RecordKind, SyncRecord

from mindroom import plugin_http
from mindroom.ai import stream_agent_response
from mindroom.api.app_state import EmbeddedRuntime, ensure_app_state
from mindroom.api.client_sessions import client_session_store
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.models import ModelConfig, ModelPricing, ReasoningConfig
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.dispatch_recovery_context import turn_dispatch_recovery_scope
from mindroom.dispatch_source import TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.hooks import authored as authored_hooks
from mindroom.hooks.registry import HookRegistry
from mindroom.matrix.client_visible_messages import RawRoomEventResponse
from mindroom.matrix.room_membership import invalidate_membership_lookups
from mindroom.matrix.state import MatrixState
from mindroom.matrix_content_keys import STREAM_STATUS_KEY
from mindroom.plugin_api import (
    EVENT_MESSAGE_AFTER_RESPONSE,
    EVENT_MESSAGE_BEFORE_RESPONSE,
    EVENT_TURN_AUTHORED,
    EVENT_TURN_ENDED,
    EVENT_TURN_RESOLVE_PLAN,
    AuthoredReply,
    IsolatedCompletionError,
    TurnPlan,
    hook,
    isolated_route,
)
from mindroom.providers.isolated import IsolatedHttpClient
from mindroom.reply_lifecycle import WriteStage
from mindroom.reply_scope import current_span
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.turn_origin import TurnIntent
from mindroom.turn_record import SourceDisposition
from mindroom.turn_restrictions import TurnRestrictions
from mindroom.usage.stats import collect_admin_usage
from tests.access_schema_support import (
    joined_members_response,
    member_event,
    refresh_memberships,
    with_responder_access,
)
from tests.bot_helpers import _hook_plugin, unique_room_send_responses
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.matrix_state_helpers import save_matrix_state
from tests.response_runner_helpers import _bot, _noop_typing, _plain_request, _target
from tests.runtime_fixture_helpers import make_matrix_client_mock, readable_text_sidecar
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_mocks import install_model_providers, patch_response_runner_module
from tests.test_response_payload_preparation import _preparation

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from contextlib import AbstractContextManager
    from pathlib import Path

    import httpx2

    from mindroom.bot import AgentBot
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.hooks.context import BeforeResponseContext
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.plugin_api import (
        AfterResponseContext,
        AuthoredTurn,
        AuthoredTurnContext,
        TurnLifecycleContext,
        TurnPlanContext,
    )
    from mindroom.reply_turn.locked_turn import LockedTurns
    from mindroom.reply_turn.request import ResponseRequest


_GRANT_ROOM = "!grant:localhost"
_UNRELATED_ROOM = "!unrelated:localhost"


async def _requester_grants(bot: AgentBot, request: ResponseRequest, mode: str = "current") -> AsyncMock:
    """Publish real ready rows independently of the replying client's roster and source evidence."""
    config, paths = bot.config, bot.runtime_paths
    rooms = [request.room_id]
    if mode != "current":
        with_responder_access(
            config,
            bot.agent_name,
            current_room_members=mode == "either_room",
            members_of_rooms=["mirror" if mode == "mirror" else "grant"],
            users=["@us*:localhost"] if mode == "static" else [],
        )
        state = MatrixState.load(runtime_paths=paths)
        state.add_room("grant", _GRANT_ROOM, "#grant:localhost", "Grant")
        if mode == "mirror":
            with_responder_access(config, ROUTER_AGENT_NAME, current_room_members=True, members_of_rooms=["grant"])
            state.add_room("mirror", _GRANT_ROOM, "#mirror:localhost", "Mirror")
        save_matrix_state(state, paths)
        rooms.extend([_GRANT_ROOM, _UNRELATED_ROOM])
    observer = make_matrix_client_mock()
    observer.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=rooms)
    observer.joined_members.side_effect = lambda room_id: joined_members_response(room_id, request.user_id)
    await refresh_memberships(bot.orchestrator.agent_reply_memberships, config, paths, observer)
    return observer


def _leave_grant(bot: AgentBot, observer_id: str, user_id: str, room_id: str, *, rejoin: bool = False) -> None:
    """Apply observed membership transitions without changing the reply client's view."""
    for membership in ("leave", "join") if rejoin else ("leave",):
        assert bot.orchestrator.agent_reply_memberships.apply_member_event(
            bot.config,
            room_id,
            member_event(user_id, membership),
            control_user_id=observer_id,
        )


def _human_event(event_id: str, content: dict[str, object], *, room_id: str = "!room:localhost") -> nio.RoomMessageText:
    return nio.RoomMessageText.from_dict(
        {
            "type": "m.room.message",
            "room_id": room_id,
            "event_id": event_id,
            "sender": "@user:localhost",
            "origin_server_ts": time.time_ns() // 1_000_000 + 1,
            "content": {"msgtype": "m.text", "body": "A standalone help question", **content},
        },
    )


def _source_edit() -> nio.RoomMessageText:
    return _human_event(
        "$edit",
        {
            "body": "* Edited question",
            "m.new_content": {"msgtype": "m.text", "body": "Edited question"},
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$event"},
        },
    )


def _human_request(
    bot: AgentBot,
    *,
    thread_id: str | None = None,
    **extra_content: object,
) -> tuple[ResponseRequest, int]:
    request = _plain_request(_target(thread_id=thread_id))
    envelope = request.response_envelope
    request = replace(
        request,
        response_envelope=replace(envelope, origin=replace(envelope.origin, _human_authored=True)),
    )
    source = _human_event("$event", extra_content, room_id=request.room_id)
    assert bot.client is not None
    bot.client._send = AsyncMock(return_value=RawRoomEventResponse(source))
    return request, source.server_timestamp


def _live_request(request: ResponseRequest) -> AbstractContextManager[None]:
    return turn_dispatch_recovery_scope(
        active=True,
        live_source=(request.room_id, request.response_envelope.source_event_id),
    )


def _routed_request(request: ResponseRequest) -> ResponseRequest:
    steward_text = "The steward's distinct prompt"
    origin = replace(
        request.response_envelope.origin,
        intent=TurnIntent.ROUTER_HANDOFF,
        _human_authored=False,
        source_kind=TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
        transport_sender_id="@steward:localhost",
    )
    envelope = replace(request.response_envelope, origin=origin, body=steward_text, source_event_id="$route")
    preparation = _preparation(_target(), prompt=steward_text)
    return replace(
        request,
        response_envelope=envelope,
        sources=replace(
            request.sources,
            pending_event_ids=("$route",),
            logical_source_event_ids=("$route",),
            discovery_event_ids=("$event",),
        ),
        prompt=steward_text,
        prompt_source_event_ids=("$event",),
        payload_preparation=replace(
            preparation,
            dispatch=replace(preparation.dispatch, envelope=envelope),
            human_route=True,
            authored_route_sender="@user:localhost",
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["ordinary", "reload", "other-agent", "other-room", "sidecar-source"])
async def test_ordinary_live_placeholder_keeps_its_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """No authored offer may start once the first Matrix write names the ordinary model."""
    bot = _bot(tmp_path)
    assert bot.client is not None
    client = bot.client
    unique_room_send_responses(client)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    raw = readable_text_sidecar(client, "A standalone help question") if case == "sidecar-source" else {}
    request, _ = _human_request(bot, **raw)
    model = ScriptedModel([answer("Ordinary answer")])
    install_model_providers(monkeypatch, {"default": model})
    offers: list[str] = []

    agents = ["other"] if case == "other-agent" else None
    rooms = ["!other:localhost"] if case == "other-room" else None

    @hook(EVENT_TURN_AUTHORED, agents=agents, rooms=rooms)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply:
        offers.append(ctx.turn.text)
        return AuthoredReply("Unexpected fixed reply")

    if case in {"other-agent", "other-room", "sidecar-source"}:
        bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("aid", [authored])])

    send = client.room_send.side_effect

    def publish_after_placeholder(*args: object, **kwargs: object) -> nio.RoomSendResponse:
        response = cast("nio.RoomSendResponse", send(*args, **kwargs))
        if case == "reload" and client.room_send.await_count == 1:
            bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("aid", [authored])])
        return response

    client.room_send.side_effect = publish_after_placeholder
    with _live_request(request), patch_response_runner_module(typing_indicator=_noop_typing):
        await runner.generate_response(request)

    assert offers == []
    assert len(model.requests) == 1
    first = client.room_send.call_args_list[0].kwargs["content"]
    if case != "sidecar-source":
        assert first[AI_RUN_METADATA_KEY]["model"]["config"] == "default"
    if case in {"other-agent", "other-room"}:
        client._send.assert_not_awaited()
    if case == "sidecar-source":
        client.send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("handled", "routed", "mode", "thread_id"),
    [
        pytest.param(True, False, None, None, id="fixed"),
        pytest.param(False, False, None, None, id="generated"),
        pytest.param(True, True, None, None, id="routed"),
        pytest.param(True, False, "auto", None, id="chat-root"),
        pytest.param(True, False, "queue", "$thread", id="chat-thread-queue"),
        pytest.param(True, False, "steer", "$thread", id="chat-thread-steer"),
    ],
)
async def test_authored_turn_binds_to_the_acknowledged_final_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    handled: bool,
    routed: bool,
    mode: str | None,
    thread_id: str | None,
) -> None:
    """A fixed answer skips the normal model, while either answer exposes its real Matrix event."""
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    unique_room_send_responses(bot.client)
    content: dict[str, object] = {}
    if mode is not None:
        content = {"io.mindroom.mid_turn": mode, "m.mentions": {"user_ids": [bot.matrix_id.full_id]}}
    if thread_id is not None:
        content["m.relates_to"] = {
            "rel_type": "m.thread",
            "event_id": thread_id,
            "is_falling_back": True,
            "m.in_reply_to": {"event_id": thread_id},
        }
    request, timestamp = _human_request(bot, thread_id=thread_id, **content)
    if routed:
        request = _routed_request(request)
    queued_titles: list[bool] = []
    request = replace(request, queue_prompt_title=lambda: queued_titles.append(True))
    model = ScriptedModel([answer("Normal answer")])
    install_model_providers(monkeypatch, {"default": model})
    admitted: list[tuple[AuthoredTurnContext, bool, str | None]] = []
    delivered: list[tuple[AfterResponseContext, bool]] = []

    @hook(EVENT_TURN_AUTHORED, agents=["general"], rooms=[request.room_id])
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply | None:
        span = current_span()
        assert span is not None
        admitted.append((ctx, await ctx.turn.source_is_current(), span.reply_model))
        return AuthoredReply("Public acknowledgement") if handled else None

    @hook(EVENT_MESSAGE_AFTER_RESPONSE)
    async def after(ctx: AfterResponseContext) -> None:
        delivered.append((ctx, ctx.authored_turn is not None and await ctx.authored_turn.source_is_current()))

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("aid", [authored, after])])
    with (
        _live_request(request),
        patch_response_runner_module(
            typing_indicator=_noop_typing,
            should_use_streaming=AsyncMock(return_value=False),
        ),
    ):
        await runner.generate_response(request)
    assert queued_titles == ([] if handled else [True])

    [(seen, admitted_current, placeholder_model)] = admitted
    [(final, delivered_current)] = delivered
    assert admitted_current
    assert delivered_current
    assert placeholder_model is None
    assert final.authored_turn is seen.turn
    assert final.turn_id == seen.turn.turn_id == request.turn_id
    assert seen.turn.source_event_id == "$event"
    assert seen.turn.author_id == "@user:localhost"
    assert seen.turn.server_timestamp_ms == timestamp
    assert seen.turn.revision == (0, "$event")
    assert seen.turn.thread_id == thread_id
    assert seen.turn.text == "A standalone help question"
    assert seen.turn.model_name == "default"
    assert final.result.response_text == ("Public acknowledgement" if handled else "Normal answer")
    assert final.result.response_event_id == "$sent1"
    assert final.result.response_event_revision_id == "$sent2"
    assert len(model.requests) == (0 if handled else 1)
    assert not await seen.turn.source_is_current()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("mutation", ["invite", "grant_leave", "grant_aba", "recover_recorded"])
async def test_authored_authority_only_vetoes_the_first_terminal_enqueue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    journal_store: EventJournalStore,
    mutation: str,
) -> None:
    """Observed revocation vetoes an unrecorded answer, not a frozen answer's recovery."""
    bot = _bot(tmp_path, journal_store=journal_store)
    request, _ = _human_request(bot)
    cross_room = mutation != "invite"
    observer = await _requester_grants(bot, request, "cross_room" if cross_room else "current")
    memberships = bot.orchestrator.agent_reply_memberships
    runner = unwrap_extracted_collaborator(bot._response_runner)
    model = ScriptedModel([answer("Ordinary fallback")])
    install_model_providers(monkeypatch, {"default": model})
    deliveries: list[str] = []
    attempts: list[object] = []

    async def revoke() -> None:
        if cross_room:
            _leave_grant(bot, observer.user_id, request.user_id, _GRANT_ROOM, rejoin=mutation == "grant_aba")
            assert await runner.locked.request_remains_authorized(request) is (mutation == "grant_aba")
            assert memberships.is_current_room_member(request.user_id, request.room_id, bot.config, bot.runtime_paths)
        else:
            invite = {"type": "m.room.member", "state_key": "@guest:localhost", "content": {"membership": "invite"}}
            invalidate_membership_lookups(
                [SyncRecord(RecordKind.TIMELINE, request.room_id, invite)],
                account_id=bot.matrix_id.full_id,
            )

    @hook(EVENT_TURN_AUTHORED, agents=["general"], rooms=[request.room_id])
    async def authored(_ctx: AuthoredTurnContext) -> AuthoredReply:
        return AuthoredReply("Public acknowledgement")

    @hook(EVENT_MESSAGE_BEFORE_RESPONSE)
    async def before(_ctx: BeforeResponseContext) -> None:
        span = current_span()
        assert span is not None
        deliveries.append(span.span.delivery_id)
        if mutation != "recover_recorded":
            assert await runner.locked.request_remains_authorized(request)
            await asyncio.sleep(0)
            await revoke()

    async def send(
        *,
        room_id: str,
        content: dict[str, object],
        **kwargs: object,
    ) -> nio.RoomSendResponse | nio.RoomSendError:
        if content.get(STREAM_STATUS_KEY) == "completed":
            attempts.append(kwargs.get("tx_id"))
            if len(attempts) == 1 and mutation == "recover_recorded":
                await revoke()
                return nio.RoomSendError(message="No response", status_code="M_UNKNOWN")
            return nio.RoomSendResponse(event_id="$answer", room_id=room_id)
        return nio.RoomSendResponse(event_id="$placeholder", room_id=room_id)

    assert bot.client is not None
    bot.client.room_send.side_effect = send
    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("aid", [authored, before])])
    with (
        _live_request(request),
        patch_response_runner_module(typing_indicator=_noop_typing, should_use_streaming=AsyncMock(return_value=False)),
    ):
        await runner.generate_response(request)

    [delivery_id] = deliveries
    principal = bot.journal_principal()
    row = await principal.load_matrix_delivery(delivery_id=delivery_id, stage=WriteStage.FINAL)
    if mutation != "recover_recorded":
        assert row is None
        assert not attempts
    else:
        assert row is not None
        assert (await bot._delivery_gateway.recover_deliveries()).recovered == 1
        assert len(attempts) == 2
        assert attempts[0] == attempts[1] is not None
    assert not model.requests


def _reply_lookup_app(bot: AgentBot) -> FastAPI:
    app = FastAPI()
    state = ensure_app_state(app)
    state.embedded = Mock(spec=EmbeddedRuntime)
    state.room_bots = {bot.agent_name: bot}
    return app


def _as_reply_reader(app: FastAPI, user_id: str) -> Request:
    token = client_session_store(app).create(user_id).token.encode()
    return Request({"type": "http", "app": app, "headers": [(b"authorization", b"Bearer " + token)]})


async def _assert_reply_lookup_vetoes(
    app: FastAPI,
    turn: AuthoredTurn,
    span_id: str,
    *,
    expected: tuple[str, str] | None,
    body: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lookup = partial(
        plugin_http.acknowledged_authored_reply,
        room_id=turn.room_id,
        sender_id=turn.agent_user_id,
        source_event_id=turn.source_event_id,
        source_timestamp_ms=turn.server_timestamp_ms,
        span_id=span_id,
        thread_id=turn.thread_id,
    )
    read = partial(lookup, _as_reply_reader(app, turn.author_id))
    assert await read(expected_body=body) == expected
    assert await read(expected_body="Wrong answer.") is None
    assert await read(source_timestamp_ms=turn.server_timestamp_ms + 1) is None
    assert await read(span_id=turn.turn_id) is None
    assert await read(thread_id="$other") is None
    assert await read(sender_id="@other:localhost") is None
    assert await read(source_event_id="$different") is None
    assert await lookup(_as_reply_reader(app, "@other:localhost")) is None
    with pytest.raises(HTTPException, match="expired client session"):
        await lookup(Request({"type": "http", "app": app, "headers": []}))
    if expected is None:
        return

    async def observe_after_read(
        room_id: str,
        reader: Callable[[], Awaitable[tuple[str, str] | None]],
        _failure: str,
    ) -> tuple[str, str] | None:
        result = await reader()
        assert result == expected
        invite = {"type": "m.room.member", "state_key": "@guest:localhost", "content": {"membership": "invite"}}
        invalidate_membership_lookups([SyncRecord(RecordKind.TIMELINE, room_id, invite)], account_id=turn.agent_user_id)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(plugin_http, "bounded_room_read", observe_after_read)
        assert await read() is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("split", [False, True], ids=["one-event", "split"])
async def test_acknowledged_authored_reply_after_owed_delivery(
    tmp_path: Path,
    journal_store: EventJournalStore,
    monkeypatch: pytest.MonkeyPatch,
    split: bool,
) -> None:
    """The read uses the actual authored span and recovered FINAL without replaying the live hooks."""
    bot = _bot(tmp_path, journal_store=journal_store)
    bot.running = True
    bot.config.defaults.large_message_strategy = "split"
    request, timestamp = _human_request(bot)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    assert bot.client is not None
    bot.client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[request.room_id])
    bot.client.joined_members.return_value = joined_members_response(request.room_id, request.user_id)
    await refresh_memberships(runner.deps.runtime.agent_reply_memberships, bot.config, bot.runtime_paths, bot.client)
    principal = bot.journal_principal()
    await principal.admit(
        InboundEvent(
            "$event",
            request.room_id,
            None,
            EventKind.MESSAGE,
            EventClass.ACTIONABLE,
            request.user_id,
            timestamp,
            {},
        ),
    )
    body = "A finding.\n\n" * 8_000 + "Last finding." if split else "A public finding."
    offered: list[tuple[AuthoredTurn, str]] = []
    after_calls: list[AfterResponseContext] = []

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply:
        span = current_span()
        assert span is not None
        offered.append((ctx.turn, span.span_id))
        return AuthoredReply(body)

    @hook(EVENT_MESSAGE_AFTER_RESPONSE)
    async def after(ctx: AfterResponseContext) -> None:
        after_calls.append(ctx)

    failed = False

    async def send(
        *,
        room_id: str,
        content: dict[str, object],
        **_kwargs: object,
    ) -> nio.RoomSendResponse | nio.RoomSendError:
        nonlocal failed
        if content.get(STREAM_STATUS_KEY) == "completed":
            if not failed:
                failed = True
                return nio.RoomSendError(message="No response", status_code="M_UNKNOWN")
            event_id = "$answer"
        else:
            event_id = "$part" if failed else "$placeholder"
        return nio.RoomSendResponse(event_id=event_id, room_id=room_id)

    bot.client.room_send.side_effect = send
    plugin = _hook_plugin("fixture", [authored, after])
    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([plugin])
    with _live_request(request), patch_response_runner_module(typing_indicator=_noop_typing):
        await runner.generate_response(request)
    [(turn, span_id)] = offered
    assert turn.span_id == span_id
    assert turn.turn_id != span_id
    row = await principal.load_matrix_delivery(delivery_id=turn.source_event_id, stage=WriteStage.FINAL)
    assert row is not None
    assert row.acknowledged_event_id is None

    app = _reply_lookup_app(bot)
    assert (
        await plugin_http.acknowledged_authored_reply(
            _as_reply_reader(app, turn.author_id),
            turn.room_id,
            sender_id=turn.agent_user_id,
            source_event_id=turn.source_event_id,
            source_timestamp_ms=turn.server_timestamp_ms,
            span_id=span_id,
            thread_id=turn.thread_id,
        )
        is None
    )
    assert (await bot._delivery_gateway.recover_deliveries()).recovered == 1
    await _assert_reply_lookup_vetoes(
        app,
        turn,
        span_id,
        expected=None if split else ("$placeholder", "$answer"),
        body=body,
        monkeypatch=monkeypatch,
    )
    assert not after_calls


def _unproven_request(request: ResponseRequest, case: str) -> ResponseRequest:
    origin = request.response_envelope.origin
    match case:
        case "automated":
            origin = replace(origin, automation_origin="fixture")
        case "delegated":
            origin = replace(origin, acts_for_requester=True)
        case "edited":
            origin = replace(origin, source_kind="edit")
        case "goal":
            request = replace(request, disposition=SourceDisposition.GOAL_USAGE)
        case "mixed":
            request = replace(request, sources=replace(request.sources, logical_source_event_ids=("$other", "$event")))
        case "relayed":
            origin = replace(origin, intent=TurnIntent.ROUTER_HANDOFF, source_kind="trusted_internal_relay")
        case "rerun":
            request = replace(request, rerun_of_event_id="$previous")
    return replace(request, response_envelope=replace(request.response_envelope, origin=origin))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "automated",
        "delegated",
        "edited",
        "extra-field",
        "forwarded",
        "goal",
        "malformed-relation",
        "mixed",
        "non-string-mode",
        "recovery",
        "relayed",
        "rerun",
        "team",
        "unknown-mode",
    ],
)
async def test_unproven_turns_cannot_offer_a_fixed_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Never let the authored hook create effects from ordinary but ineligible sources."""
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    unique_room_send_responses(bot.client)
    rejected_content: dict[str, dict[str, object]] = {
        "forwarded": {"m.forwarded": "$elsewhere"},
        "extra-field": {"io.mindroom.mid_turn": "auto", "io.example.unknown": True},
        "malformed-relation": {"io.mindroom.mid_turn": "auto", "m.relates_to": {"rel_type": []}},
        "unknown-mode": {"io.mindroom.mid_turn": "unknown"},
        "non-string-mode": {"io.mindroom.mid_turn": {"mode": "auto"}},
    }
    request, _ = _human_request(bot, **rejected_content.get(case, {}))
    request = _unproven_request(request, case)
    offered: list[AuthoredTurnContext] = []
    delivered: list[str] = []

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply:
        offered.append(ctx)
        return AuthoredReply("Unexpected")

    @hook(EVENT_MESSAGE_AFTER_RESPONSE)
    async def after(ctx: AfterResponseContext) -> None:
        delivered.append(ctx.result.response_text)

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("aid", [authored, after])])
    install_model_providers(monkeypatch, {"default": ScriptedModel([answer("Normal answer")])})
    with (
        patch_response_runner_module(typing_indicator=_noop_typing, should_use_streaming=AsyncMock(return_value=False)),
        turn_dispatch_recovery_scope(active=True) if case == "recovery" else _live_request(request),
    ):
        if case == "team":
            await runner.generate_team_response_helper(request, member_names=("general",), team_mode="collaborate")
        else:
            await runner.generate_response(request)
    assert not offered
    if case == "malformed-relation":
        assert delivered == ["Normal answer"]


@pytest.mark.asyncio
@pytest.mark.parametrize("active_goal", [True, False], ids=["goal_follow_up", "no_tools"])
async def test_model_owned_turn_is_not_offered_to_authored_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    active_goal: bool,
) -> None:
    """A model-owned turn still activates and settles through the normal model path."""
    bot = _bot(tmp_path)
    unique_room_send_responses(bot.client)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    request, timestamp = _human_request(bot)
    principal = bot.journal_principal()
    await principal.admit(
        InboundEvent(
            "$event",
            request.room_id,
            None,
            EventKind.MESSAGE,
            EventClass.ACTIONABLE,
            request.user_id,
            timestamp,
            {},
        ),
    )
    goal = None
    if active_goal:
        goal = await principal.goals.start(
            request.room_id,
            request.thread_id,
            owner_entity="general",
            owner_entity_kind="agent",
            requester_id=request.user_id,
            objective="Review the report",
            invocation="earlier",
            reply_id="earlier",
        )
        assert goal is not None
        assert not request.requires_model_loop
    else:
        envelope = request.response_envelope
        origin = replace(envelope.origin, restrictions=TurnRestrictions(no_tools=True))
        request = replace(request, response_envelope=replace(envelope, origin=origin))
    offered, delivered = [], []

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply:
        offered.append(ctx.turn.source_event_id)
        return AuthoredReply("Unexpected fixed answer")

    @hook(EVENT_MESSAGE_AFTER_RESPONSE)
    async def after(ctx: AfterResponseContext) -> None:
        delivered.append(ctx.result.response_text)

    async def observe_active_run() -> None:
        assert request.thread_id in bot._active_runs.active_thread_ids_for_room(request.room_id)
        span = current_span()
        assert span is not None
        assert span.reply_model is not None
        assert span.reply_model["id"] == "test-model"

    normal_answer = answer("Report reviewed.")
    turns = (
        [calls(tool_call("complete_goal", "finish", status="achieved")), normal_answer]
        if active_goal
        else [normal_answer]
    )
    turns[0].insert(0, Await(observe_active_run))
    model = ScriptedModel(turns)
    install_model_providers(monkeypatch, {"default": model})
    plugin = _hook_plugin("fixture", [authored, after])
    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([plugin])
    with _live_request(request), patch_response_runner_module(typing_indicator=_noop_typing):
        await runner.generate_response(request)
    assert not offered
    [text] = delivered
    assert text.endswith("Report reviewed.")
    assert await principal.is_settled("$event")
    if active_goal:
        assert goal is not None
        assert len(model.requests) == 2
        assert "complete_goal" in {tool.name for tool in model.requests[0].tools}
        settled = await principal.goals.get(request.room_id, request.thread_id)
        assert settled is not None
        assert (settled.goal_id, settled.status, settled.outcome) == (goal.goal_id, "completed", "achieved")
    else:
        [normal] = model.requests
        assert not normal.tools


def _chat_stream(model: str, finish_reason: str | None = "stop") -> str:
    choice: dict[str, object] = {"index": 0, "delta": {"content": "Isolated answer"}}
    if finish_reason is not None:
        choice["finish_reason"] = finish_reason
    chunk = {
        "id": "completion",
        "object": "chat.completion.chunk",
        "model": model,
        "created": 1,
        "choices": [choice],
        "usage": {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13},
    }
    return f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "success",
        "error",
        "redirect",
        "changed_endpoint",
        "revoked",
        "changed_source",
        "relations_unavailable",
        "policy",
        "reload",
        "cancel",
        "plugin_revoked",
        "plugin_error",
        "plugin_cancel",
        "legacy_boolean",
        "predicate_truthy",
        "predicate_error",
        "predicate_awaitable",
        "predicate_cancel",
        "budget",
        "length",
        "no_finish_reason",
    ],
)
async def test_isolated_completion_wire(  # noqa: C901, PLR0915 - one wire flow, including dispatch-time races
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: str,
) -> None:
    """A real SDK request never falls through to retries, redirects, history or the normal agent provider."""
    caplog.set_level(logging.DEBUG)
    sentinel = "isolated-body-sentinel-492"
    received: list[dict[str, object]] = []
    active_hook: asyncio.Task[object] | None = None
    cancelled = False
    budgeted = case in {"budget", "length", "no_finish_reason"}

    async def wire(req: web.Request) -> web.Response:
        received.append(await req.json())
        if case == "cancel":
            assert active_hook is not None
            active_hook.cancel()
        if case == "error":
            return web.json_response({"error": {"message": sentinel}}, status=503)
        if case == "redirect":
            return web.Response(status=307, headers={"Location": "/v1/other"})
        finish = {"length": "length", "no_finish_reason": None}.get(case, "stop")
        return web.Response(text=_chat_stream("fixture", finish), content_type="text/event-stream")

    app = web.Application()
    app.router.add_post("/{tail:.*}", wire)
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    request, _ = _human_request(bot)
    config = runner.deps.runtime.config
    config.debug.log_llm_requests = True
    model = ScriptedModel([answer("Unexpected fallback")])
    install_model_providers(monkeypatch, {"default": model})
    successes: list[str] = []
    refused: list[IsolatedCompletionError] = []

    send = IsolatedHttpClient.send
    plugin_consent = True
    edit_seen = False

    async def replacements(*_args: object, **_kwargs: object) -> AsyncIterator[nio.RoomMessageText]:
        if edit_seen:
            if case == "relations_unavailable":
                raise nio.RemoteProtocolError
            yield _source_edit()

    assert bot.client is not None
    bot.client.room_get_event_relations = replacements

    async def change_at_dispatch(client: IsolatedHttpClient, req: httpx2.Request, *, stream: bool) -> httpx2.Response:
        nonlocal plugin_consent, edit_seen
        if case == "changed_endpoint":
            config.models["default"].extra_kwargs = {"base_url": "http://127.0.0.1:1/v1"}
        if case == "revoked":
            monkeypatch.setattr(runner.locked, "request_remains_authorized", AsyncMock(return_value=False))
        if case in {"changed_source", "relations_unavailable"}:
            edit_seen = True
        if case in {"plugin_revoked", "plugin_error"}:
            plugin_consent = False
        if case == "reload":
            bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([])
        return await send(client, req, stream=stream)

    monkeypatch.setattr(IsolatedHttpClient, "send", change_at_dispatch)

    async def invalid_predicate() -> bool:
        return True

    def still_consents() -> bool:
        if case == "predicate_truthy":
            return cast("bool", 1)
        if case == "predicate_error":
            raise RuntimeError(sentinel)
        if case == "predicate_cancel":
            raise asyncio.CancelledError
        return plugin_consent

    async def authorize() -> Callable[[], bool] | None:
        if case == "plugin_cancel":
            raise asyncio.CancelledError
        if not plugin_consent and case == "plugin_error":
            raise RuntimeError(sentinel)
        if case == "legacy_boolean":
            return cast("Callable[[], bool]", True)
        if case == "predicate_awaitable":
            return cast("Callable[[], bool]", invalid_predicate)
        return still_consents if plugin_consent else None

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply:
        nonlocal active_hook, cancelled
        active_hook = asyncio.current_task()
        assert route is not None
        assert ctx.turn.model_route() == route
        assert route.endpoint == f"{endpoint}/chat/completions"

        if case in {"plugin_revoked", "plugin_error"}:
            assert (check := await authorize()) is not None
            assert check() is True
        for _ in range(2 if budgeted else 1):
            try:
                completion = await ctx.turn.complete(
                    sentinel,
                    route=route,
                    authorize=authorize,
                    instructions=("Translate this text",),
                )
                successes.append(completion)
            except IsolatedCompletionError as error:
                refused.append(error)
            except asyncio.CancelledError:
                cancelled = True
                raise
        return AuthoredReply("Public acknowledgement")

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("aid", [authored])])
    async with TestServer(app) as server:
        endpoint = str(server.make_url("/v1"))
        config.models["default"] = ModelConfig(
            provider="llama_cpp",
            id="fixture",
            extra_kwargs={"base_url": "http://127.0.0.1:1/v1", "client_params": {"base_url": endpoint}},
            fallbacks=["fallback"],
        )
        config.models["fallback"] = ModelConfig(provider="llama_cpp", id="other", extra_kwargs={"base_url": endpoint})
        if budgeted:
            config.models["default"].pricing = ModelPricing(input=10, output=10)
            config.budgets = BudgetsConfig(fallback_model="fallback", monthly_limit_usd=0.0001)
            await bot.orchestrator.budgets._scan(requested=True)
        if case == "policy":
            config.ai_policy = AIPolicyConfig(default=["blocked"])
        route = isolated_route(config, runner.deps.runtime_paths, "default")
        with _live_request(request), patch_response_runner_module(typing_indicator=_noop_typing):
            await runner.generate_response(request)

    assert successes == (["Isolated answer"] if case in {"success", "budget"} else [])
    cancelled_cases = {"cancel", "plugin_cancel", "predicate_cancel"}
    assert cancelled is (case in cancelled_cases)
    expected_refusals = int(case != "success" and case not in cancelled_cases)
    assert len(refused) == expected_refusals + (case in {"length", "no_finish_reason"})
    assert all(error.__context__ is None and sentinel not in str(error) for error in refused)
    if budgeted or case in {"success", "redirect", "error", "cancel"}:
        [body] = received
        assert body["model"] == "fixture"
        assert "tools" not in body
        assert "previous_response_id" not in body
        assert body["messages"] == [
            {"role": "system", "content": "Translate this text"},
            {"role": "user", "content": sentinel},
        ]
    else:
        assert received == []
    assert model.requests == []
    if budgeted or case == "success":
        usage = collect_admin_usage(config=config, runtime_paths=runner.deps.runtime_paths, include_requests=True)
        assert usage.totals.total_tokens == 13
        assert usage.session_count == 0
    assert sentinel not in caplog.text
    assert all(sentinel.encode() not in path.read_bytes() for path in tmp_path.rglob("*") if path.is_file())


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["model_choice", "replace_config", "same_alias"])
async def test_ordinary_answer_resolves_the_live_model_after_authored_declines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """A long-running callback cannot lock in a stale ordinary model or export its old proof."""
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    unique_room_send_responses(bot.client)
    request, _ = _human_request(bot, thread_id="$event")
    config = runner.deps.runtime.config
    config.models["previous"] = ModelConfig(provider="openai", id="previous-model")
    config.models["new"] = ModelConfig(provider="openai", id="new-model")
    config.agents["general"].model = "previous"
    original, alternative = ScriptedModel([answer("Original answer")]), ScriptedModel([answer("Live answer")])
    install_model_providers(monkeypatch, {"previous": original, "new": alternative})
    observed: list[tuple[str, bool]] = []

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> None:
        assert ctx.turn.model_name == "previous"
        if change == "model_choice":
            config.agents["general"].model = "new"
            return
        live = config.model_copy(deep=True)
        if change == "replace_config":
            live.agents["general"].model = "new"
            live.models.pop("previous")
        bot.orchestrator.config = live

    @hook(EVENT_MESSAGE_AFTER_RESPONSE)
    async def after(ctx: AfterResponseContext) -> None:
        observed.append((ctx.result.response_text, ctx.authored_turn is None))

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("aid", [authored, after])])
    with _live_request(request), patch_response_runner_module(typing_indicator=_noop_typing):
        await runner.generate_response(request)

    same_alias = change == "same_alias"
    assert len(original.requests) == same_alias
    assert len(alternative.requests) == (not same_alias)
    assert observed == [("Original answer" if same_alias else "Live answer", True)]


@pytest.mark.asyncio
@pytest.mark.parametrize("remove_old_model", [False, True])
@pytest.mark.parametrize("planned", [False, True])
async def test_authored_proof_withheld_after_reload_does_not_pin_the_old_model(  # noqa: PLR0915 - one real runner barrier
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    remove_old_model: bool,
    planned: bool,
) -> None:
    """A config replacement during the Matrix proof withholds the hook and selects the live ordinary model."""
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    unique_room_send_responses(bot.client)
    request, _ = _human_request(bot, thread_id="$event")
    config = runner.deps.runtime.config
    config.models["previous"] = ModelConfig(
        provider="openai",
        id="previous-model",
        reasoning=ReasoningConfig(levels=["low", "high"], default="low"),
    )
    if not planned:
        config.agents["general"].model = "previous"
    live = config.model_copy(deep=True)
    live.agents["general"].model = "default"
    if remove_old_model:
        live.models.pop("previous")
    old, current = ScriptedModel([answer("Old answer")]), ScriptedModel([answer("Live answer")])
    install_model_providers(monkeypatch, {"previous": old, "previous@high": old, "default": current})
    # Observe the locked mode without needing the minimal-mode backend to run the scripted model.
    stream = Mock(
        side_effect=lambda ctx, paths, config, **kwargs: stream_agent_response(
            replace(ctx, agent_mode="standard"),
            paths,
            config,
            **kwargs,
        ),
    )
    judge = AsyncMock()
    monkeypatch.setattr(runner, "_cold_cache_model", judge)
    monkeypatch.setattr("mindroom.turn_plan.minimal_mode_problems", lambda *_args: [])

    reading, release = asyncio.Event(), asyncio.Event()
    read_original = authored_hooks._read_unedited_source

    async def paused_read(locked: LockedTurns, room_id: str, event_id: str) -> ResolvedVisibleMessage | None:
        reading.set()
        await release.wait()
        return await read_original(locked, room_id, event_id)

    monkeypatch.setattr(authored_hooks, "_read_unedited_source", paused_read)
    offers: list[str] = []
    replies: list[tuple[str, bool]] = []
    plans: list[TurnPlanContext] = []
    ended: list[TurnLifecycleContext] = []

    @hook(EVENT_TURN_RESOLVE_PLAN)
    async def plan(ctx: TurnPlanContext) -> TurnPlan:
        plans.append(ctx)
        return TurnPlan(model_name="previous@high", agent_mode="minimal", routing_metadata={"branch": "planned"})

    @hook(EVENT_TURN_ENDED)
    async def observe(ctx: TurnLifecycleContext) -> None:
        ended.append(ctx)

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> None:
        offers.append(ctx.turn.model_name)

    @hook(EVENT_MESSAGE_AFTER_RESPONSE)
    async def after(ctx: AfterResponseContext) -> None:
        replies.append((ctx.result.response_text, ctx.authored_turn is None))

    hooks = [authored, after, observe, plan] if planned else [authored, after, observe]
    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("aid", hooks)])
    with (
        _live_request(request),
        patch_response_runner_module(typing_indicator=_noop_typing, stream_agent_response=stream),
    ):
        async with asyncio.timeout(10), asyncio.TaskGroup() as tasks:
            tasks.create_task(runner.generate_response(request))
            await reading.wait()
            bot.orchestrator.config = live
            release.set()

    assert offers == []
    keeps_plan = planned and not remove_old_model
    assert len(old.requests) == int(keeps_plan)
    assert len(current.requests) == int(not keeps_plan)
    assert replies == [("Old answer" if keeps_plan else "Live answer", True)]
    [end] = ended
    assert end.run is not None
    assert end.run.model_name == ("previous@high" if keeps_plan else "default")
    stream.assert_called_once()
    judge.assert_not_awaited()
    if planned:
        assert stream.call_args.args[0].agent_mode == "minimal"
        assert end.routing_metadata == {"aid": {"branch": "planned"}}
        assert len(plans) == 1
