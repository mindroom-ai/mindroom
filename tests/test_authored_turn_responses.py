"""Actual provider-body coverage for the delivered authored-turn callback."""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from contextvars import copy_context
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import nio
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from nio.durable import DurableSync, RecordKind, SyncBatch, SyncRecord

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.config.models import ModelConfig
from mindroom.delivery_gateway import DeliveryGateway
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.event_journal.projection import ProjectedEvent
from mindroom.hooks.registry import HookRegistry
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.durable_ingestion import _consume_one_ingestion_batch
from mindroom.matrix.room_membership import ensure_room_membership_synced
from mindroom.plugin_api import (
    EVENT_MESSAGE_AFTER_RESPONSE,
    EVENT_TURN_AUTHORED,
    AuthoredReply,
    IsolatedCompletionError,
    hook,
)
from mindroom.providers.isolated import IsolatedHttpClient
from mindroom.usage.stats import collect_admin_usage
from tests.access_schema_support import joined_members_response, member_event, refresh_memberships
from tests.bot_helpers import _hook_plugin, unique_room_send_responses
from tests.response_runner_helpers import _bot, _noop_typing
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_mocks import patch_response_runner_module
from tests.test_authored_turn import (
    _GRANT_ROOM,
    _UNRELATED_ROOM,
    _chat_stream,
    _human_request,
    _leave_grant,
    _live_request,
    _requester_grants,
    _source_edit,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping
    from pathlib import Path
    from typing import Literal

    import httpx2

    from mindroom.event_journal.store import PrincipalStore
    from mindroom.llm.provider import ModelProvider, ModelRequest, StreamEvent
    from mindroom.plugin_api import AfterResponseContext, AuthoredTurn, AuthoredTurnContext
    from mindroom.reply_scope import SpanHandle


async def _admit_source_redaction(store: PrincipalStore, *, room_id: str, sender: str, target: str) -> None:
    """Commit the sync projection while the homeserver still serves the original and no replacements."""
    redaction = InboundEvent(
        event_id="$redaction",
        room_id=room_id,
        thread_id=None,
        kind=EventKind.REDACTION,
        event_class=EventClass.ACTIONABLE,
        sender=sender,
        origin_server_ts=1_000,
        source={"redacts": target},
    )
    await store.admit(
        redaction,
        ProjectedEvent(
            event_id=redaction.event_id,
            room_id=room_id,
            thread_id=None,
            sender=sender,
            origin_server_ts=redaction.origin_server_ts,
            content={},
            replaces_event_id=None,
            redacts_event_id=target,
            event_type="m.room.redaction",
        ),
    )
    assert await store.deleted_event_ids(room_id, (target,)) == {target}


async def _observe_room_change(
    client: nio.AsyncClient,
    store: PrincipalStore,
    room_id: str,
    mutation: str,
) -> None:
    """Apply real durable sync records before letting the waiting provider body continue."""
    if mutation == "room_lost":
        del client.rooms[room_id]
        return
    if mutation == "room_replaced":
        client.rooms[room_id] = nio.MatrixRoom(room_id, client.user_id)
        return
    if mutation == "other_room_invite":
        room_id = "!unrelated:localhost"
        client.rooms[room_id] = nio.MatrixRoom(room_id, client.user_id)
    await _sync_records(store, client.user_id, _room_change_record(room_id, mutation))


def _room_change_record(room_id: str, mutation: str) -> SyncRecord:
    """Build raw changes shared by the parsed and durable observation tests."""
    if mutation == "lost_sync":
        record = SyncRecord(RecordKind.LOSS, room_id, {})
    elif mutation in {"source_replacement", "unrelated_replacement", "encrypted_replacement", "history_replacement"}:
        record = SyncRecord(
            RecordKind.TIMELINE,
            room_id,
            {
                "type": "m.room.message",
                "sender": "@user:localhost",
                "event_id": "$edit",
                "origin_server_ts": 1001,
                "content": {
                    "msgtype": "m.text",
                    "body": "* edited",
                    "m.new_content": {"msgtype": "m.text", "body": "edited"},
                    "m.relates_to": {
                        "rel_type": "m.replace",
                        "event_id": "$other" if mutation == "unrelated_replacement" else "$event",
                    },
                },
            },
            provenance=nio.TimelineEventProvenance.LIVE,
        )
    elif mutation == "policy_redaction":
        record = SyncRecord(
            RecordKind.TIMELINE,
            room_id,
            {
                "type": "m.room.redaction",
                "sender": "@user:localhost",
                "event_id": "$redaction",
                "origin_server_ts": 1001,
                "redacts": "$policy",
                "content": {},
            },
            provenance=nio.TimelineEventProvenance.LIVE,
        )
    else:
        policy = mutation == "privacy_state"
        repeat = mutation == "repeated_join"
        record = SyncRecord(
            RecordKind.STATE,
            room_id,
            {
                "type": "org.example.policy" if policy else "m.room.member",
                "state_key": "@user:localhost" if policy or repeat else "@new:localhost",
                "sender": "@user:localhost",
                "event_id": "$observed",
                "origin_server_ts": 1001,
                "content": {"membership": "join" if repeat or policy else "invite"},
            },
        )
    if mutation == "history_replacement":
        record = replace(record, provenance=nio.TimelineEventProvenance.HISTORY)
    if mutation == "encrypted_replacement":
        record.source["type"] = "m.room.encrypted"
        record.source["content"] = {
            "algorithm": "m.megolm.v1.aes-sha2",
            "sender_key": "key",
            "device_id": "DEVICE",
            "ciphertext": "opaque",
            "session_id": "session",
            "m.relates_to": record.source["content"]["m.relates_to"],
        }
    return record


def _parse_room_change(client: MindRoomAsyncClient, adapter: str, record: SyncRecord) -> None:
    """Run the real parser and synchronous observation hook without admitting a batch."""
    state = [record.source] if record.kind is RecordKind.STATE else []
    timeline = [record.source] if record.kind is RecordKind.TIMELINE else []
    if adapter == "classic":
        response = nio.SyncResponse.from_dict(
            {
                "next_batch": "next",
                "rooms": {"join": {record.room_id: {"state": {"events": state}, "timeline": {"events": timeline}}}},
            },
        )
        assert isinstance(response, nio.SyncResponse)
    else:
        response = nio.SlidingSyncResponse.from_dict(
            {
                "pos": "next",
                "rooms": {
                    record.room_id: {
                        "required_state": state,
                        "timeline": timeline,
                        "num_live": 0 if record.provenance is nio.TimelineEventProvenance.HISTORY else len(timeline),
                    },
                },
            },
        )
        assert isinstance(response, nio.SlidingSyncResponse)
        if record.source.get("type") == "m.room.encrypted":
            [event] = response.rooms[record.room_id].timeline
            assert isinstance(event, nio.MegolmEvent)
            assert event.source["content"]["m.relates_to"] == {"rel_type": "m.replace", "event_id": "$event"}
    assert not list(client._iter_to_device(response))


async def _sync_records(store: PrincipalStore, account_id: str, *records: SyncRecord) -> None:
    stream = uuid4()
    consumer = await store.load_or_create_ingestion_consumer(new_generation=uuid4())
    await store.bind_ingestion_stream(generation=consumer.generation, stream_id=stream)
    session = AsyncMock()
    batch = SyncBatch(stream, 1, records)
    session.next_batch.return_value = batch
    await _consume_one_ingestion_batch(session, store, account_id=account_id)
    session.ack.assert_awaited_once_with(batch)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutation",
    ["observed_invite", "source_replacement", "unrelated_replacement", "registry_reload"],
)
async def test_callback_observed_authority_is_safe_in_a_worker(
    tmp_path: Path,
    mutation: str,
) -> None:
    """A callback-local capture can gate a worker effect without consulting the asyncio task there."""
    bot = _bot(tmp_path)
    assert bot.client is not None
    client = bot.client
    unique_room_send_responses(client)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    request, _ = _human_request(bot)
    observed: list[bool] = []
    captured: list[Callable[[], bool]] = []
    escaped: list[Callable[[], bool]] = []
    after_observed: list[bool] = []

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply:
        predicate = ctx.turn.capture_authority()
        assert predicate is not None
        captured.append(predicate)
        inherited = copy_context()
        escaped.append(lambda: inherited.run(predicate))
        observed.append(await asyncio.to_thread(predicate))
        if mutation == "registry_reload":
            bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([])
        else:
            await _observe_room_change(client, runner.deps.replies.store, request.room_id, mutation)
        observed.append(await asyncio.to_thread(predicate))
        return AuthoredReply("Fixed response")

    @hook(EVENT_MESSAGE_AFTER_RESPONSE)
    async def after(ctx: AfterResponseContext) -> None:
        turn = ctx.authored_turn
        predicate = turn.capture_authority() if turn is not None else None
        after_observed.append(not captured[0]() and predicate is not None and await asyncio.to_thread(predicate))

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("aid", [authored, after])])
    with _live_request(request), patch_response_runner_module(typing_indicator=_noop_typing):
        await runner.generate_response(request)

    allowed = mutation == "unrelated_replacement"
    assert observed == [True, allowed]
    assert after_observed == ([True] if allowed else [])
    [escaped_predicate] = escaped
    assert not await asyncio.to_thread(escaped_predicate)


@pytest.mark.asyncio
async def test_fixed_reply_drops_observed_invite_during_final_check(tmp_path: Path) -> None:
    """An invite observed during settlement vetoes the generated fixed answer even when remote reads look unchanged."""
    bot = _bot(tmp_path)
    assert bot.client is not None
    client = bot.client
    unique_room_send_responses(client)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    request, _ = _human_request(bot)
    observed: list[bool] = []
    relations = client.room_get_event_relations

    @hook(EVENT_TURN_AUTHORED)
    async def authored(_ctx: AuthoredTurnContext) -> AuthoredReply:
        async def before_final_check(*args: object, **kwargs: object) -> AsyncIterator[nio.RoomMessageText]:
            await _observe_room_change(client, runner.deps.replies.store, request.room_id, "observed_invite")
            observed.append(True)
            async for related in relations(*args, **kwargs):
                yield related

        client.room_get_event_relations = before_final_check
        return AuthoredReply("Generated answer that must not be published")

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("aid", [authored])])
    with _live_request(request), patch_response_runner_module(typing_indicator=_noop_typing):
        await runner.generate_response(request)

    assert observed == [True]
    assert all(
        "Generated answer" not in send.kwargs["content"].get("body", "") for send in client.room_send.call_args_list
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("api", ["chat_completions", "responses"])
@pytest.mark.parametrize(
    ("barrier", "mutation"),
    [
        pytest.param(None, None, id="None"),
        pytest.param(None, "output_limit", id="output_limit"),
        pytest.param(None, "stop_cleanup", id="stop_cleanup"),
        pytest.param("authorize", "edit", id="edit"),
        pytest.param("authorize", "requester", id="requester"),
        pytest.param("source", "consent", id="source"),
        pytest.param("observer", "consent", id="observer"),
        pytest.param("observer", "cancel", id="observer_cancel"),
        pytest.param("headers", "consent", id="headers"),
        pytest.param("headers", "edit", id="headers_edit"),
        pytest.param("headers", "requester", id="headers_requester"),
        pytest.param("headers_source", "consent", id="headers_source"),
        pytest.param("headers", "invite", id="headers_audience"),
        pytest.param("headers_source", "observed_invite", id="observed_invite_during_final_source"),
        pytest.param("headers_source", "other_room_invite", id="unrelated_invite_during_final_source"),
        pytest.param("headers_source", "privacy_state", id="policy_during_final_source"),
        pytest.param("headers_source", "policy_redaction", id="policy_redaction_during_final_source"),
        pytest.param("headers_source", "lost_sync", id="sync_loss_during_final_source"),
        pytest.param("headers_source", "room_lost", id="room_loss_during_final_source"),
        pytest.param("headers_source", "room_replaced", id="room_replaced_during_final_source"),
        pytest.param("headers_source", "original_veto", id="headers_original_veto"),
        pytest.param("headers_source", "redact", id="redacted_while_waiting_for_relations"),
        pytest.param("headers_source", "classic:observed_invite", id="parsed_classic_invite"),
        pytest.param("headers_source", "classic:source_replacement", id="parsed_classic_edit"),
        pytest.param("headers_source", "sliding:privacy_state", id="parsed_sliding_policy"),
        pytest.param("headers_source", "sliding:policy_redaction", id="parsed_sliding_redaction"),
        pytest.param("headers_source", "sliding:encrypted_replacement", id="parsed_sliding_encrypted_edit"),
        pytest.param("headers_source", "sliding:repeated_join", id="parsed_sliding_repeat"),
        pytest.param("headers_source", "sliding:history_replacement", id="parsed_sliding_history"),
        pytest.param(None, "sliding:stop_cleanup", id="parsed_sliding_stop_cleanup"),
        pytest.param("grant_body", "grant_leave", id="cross_room_leave"),
        pytest.param("grant_body", "grant_aba", id="cross_room_aba"),
        pytest.param("grant_body", "grant_index_replaced", id="grant_index_replaced"),
        pytest.param("grant_body", "grant_healthy", id="healthy_cross_room"),
        pytest.param("grant_body", "grant_static", id="static_survives_leave"),
        pytest.param("grant_body", "grant_static_replaced", id="static_survives_index_replacement"),
        pytest.param("grant_body", "grant_unrelated", id="unrelated_grant_room_update_and_refresh"),
        pytest.param("grant_body", "grant_either_room", id="current_room_grant_survives_cross_room_leave"),
        pytest.param("grant_body", "grant_current_leave", id="cross_room_grant_survives_current_room_leave"),
        pytest.param("grant_body", "grant_current_aba", id="current_room_aba"),
    ],
)
async def test_isolated_after_response_wire_is_stateless(  # noqa: C901, PLR0912, PLR0915 - one wire flow across dispatch stages
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    api: Literal["chat_completions", "responses"],
    barrier: str | None,
    mutation: str | None,
) -> None:
    """A live callback sends no private body if either owner loses proof before the body handoff."""
    bot = _bot(tmp_path)
    assert bot.client is not None
    matrix = bot.client
    unique_room_send_responses(matrix)
    adapter = None
    parsed_client = None
    session = MagicMock(spec=DurableSync)
    if mutation is not None and ":" in mutation:
        adapter, mutation = mutation.split(":")
        parsed_client = MindRoomAsyncClient("https://unused.invalid", matrix.user_id)
        parsed_client.user_id = matrix.user_id
        parsed_client.device_id = matrix.device_id
        parsed_client._durable_session = session
        for name in ("room_send", "room_redact", "room_get_event", "joined_members", "get_presence", "room_put_state"):
            monkeypatch.setattr(parsed_client, name, getattr(matrix, name))
        opened = SimpleNamespace(client=parsed_client, session=session)
        monkeypatch.setattr("mindroom.bot.login_agent_owned_session", AsyncMock(return_value=opened))
        assert await bot._open_owned_matrix_client() is parsed_client
    runner = unwrap_extracted_collaborator(bot._response_runner)
    config = runner.deps.runtime.config
    request, _ = _human_request(bot)
    paths = runner.deps.runtime_paths
    memberships = runner.deps.runtime.agent_reply_memberships
    grant_modes = {
        "grant_static": "static",
        "grant_static_replaced": "static",
        "grant_unrelated": "mirror",
        "grant_either_room": "either_room",
        "grant_current_leave": "either_room",
        "grant_current_aba": "current",
    }
    mode = grant_modes.get(mutation or "", "cross_room" if barrier == "grant_body" else "current")
    observer = await _requester_grants(bot, request, mode)
    assert await runner.locked.request_remains_authorized(request)
    operation = "responses" if api == "responses" else "chat/completions"
    received = bytearray()
    wire_started, wire_finished = asyncio.Event(), asyncio.Event()
    completions: list[str] = []
    refused: list[IsolatedCompletionError] = []
    offered: list[AuthoredTurn] = []
    callback_authority: list[bool] = []
    cancelled = False
    paused, resume = asyncio.Event(), asyncio.Event()
    expect_headers = barrier in {"headers", "headers_source", "grant_body"}
    headers_written = False
    authorizations, consent, edited = 0, True, False
    invited = False

    async def pause(stage: str) -> None:
        if stage == barrier:
            paused.set()
            await resume.wait()

    async def replacements(*_args: object, **_kwargs: object) -> AsyncIterator[nio.RoomMessageText]:
        if authorizations:
            await pause("headers_source" if headers_written else "source")
        if edited:
            yield _source_edit()

    assert bot.client is not None
    source_client = bot.client
    source_client.rooms = {request.room_id: nio.MatrixRoom(request.room_id, source_client.user_id)}
    source_client.room_get_event_relations = replacements
    if mutation in {"privacy_state", "repeated_join"}:
        source_client.joined_members.return_value = joined_members_response(request.room_id, request.user_id)
        assert await ensure_room_membership_synced(
            source_client,
            source_client.rooms[request.room_id],
            sender_id=request.user_id,
        )

    stream_once = IsolatedHttpClient.stream_once

    def observe(client: IsolatedHttpClient, inner: ModelProvider, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        async def on_send(body: Mapping[str, object]) -> None:
            await request.on_send(body)
            # A collaborator returning from this await must not clear the host's cancellation guard.
            with suppress(asyncio.CancelledError):
                await pause("observer")

        return stream_once(client, inner, replace(request, on_send=on_send))

    if barrier == "observer":
        monkeypatch.setattr(IsolatedHttpClient, "stream_once", observe)

    send = IsolatedHttpClient.send

    async def trace(event: str, _info: Mapping[str, object]) -> None:
        nonlocal headers_written
        if event == "http11.send_request_headers.complete":
            headers_written = True
            await pause("headers")

    async def traced_send(client: IsolatedHttpClient, request: httpx2.Request, *, stream: bool) -> httpx2.Response:
        if barrier == "grant_body":
            prepare = client._prepare_dispatch

            async def after_grant_check() -> Callable[[], bool] | None:
                check = await prepare()
                if headers_written:
                    assert check is not None
                    assert check()
                    await pause("grant_body")
                return check

            client._prepare_dispatch = after_grant_check
        request.extensions["trace"] = trace
        return await send(client, request, stream=stream)

    if expect_headers:
        monkeypatch.setattr(IsolatedHttpClient, "send", traced_send)

    async def wire(req: web.Request) -> web.Response:
        wire_started.set()
        try:
            async for chunk in req.content.iter_any():
                received.extend(chunk)
        except ConnectionError:
            return web.Response(status=400)
        finally:
            wire_finished.set()
        if api == "chat_completions":
            finish = "length" if mutation == "output_limit" else "stop"
            return web.Response(text=_chat_stream("fixture", finish), content_type="text/event-stream")
        status = "incomplete" if mutation == "output_limit" else "completed"
        response = {
            "id": "fixture-response",
            "status": status,
            "model": "fixture",
            "usage": {"input_tokens": 11, "output_tokens": 2, "total_tokens": 13},
            "output": [
                {
                    "type": "message",
                    "id": "msg-fixture",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "Translated answer", "annotations": []},
                    ],
                },
            ],
        }
        if status == "incomplete":
            response["incomplete_details"] = {"reason": "max_output_tokens"}
        frame = json.dumps({"type": f"response.{status}", "response": response})
        delta = json.dumps({"type": "response.output_text.delta", "delta": "Translated answer"})
        return web.Response(text=f"data: {delta}\n\ndata: {frame}\n\n", content_type="text/event-stream")

    stop_recorded = asyncio.Event()
    if mutation == "stop_cleanup":
        config.defaults.show_stop_button = True
        source_client.get_presence.return_value = nio.PresenceGetResponse(request.user_id, "online", None, True, None)
        add_stop = DeliveryGateway.add_reply_stop_button

        async def record_stop(gateway: DeliveryGateway, handle: SpanHandle, event_id: str) -> None:
            await add_stop(gateway, handle, event_id)
            assert handle.reply.stop_button_event_id == "$stop"
            stop_recorded.set()

        monkeypatch.setattr(DeliveryGateway, "add_reply_stop_button", record_stop)

        async def send_reply(
            *,
            room_id: str,
            message_type: str,
            content: Mapping[str, object],
            **_kwargs: object,
        ) -> nio.RoomSendResponse:
            if message_type == "m.reaction":
                assert content["m.relates_to"] == {"rel_type": "m.annotation", "event_id": "$sent1", "key": "🛑"}
                event_id = "$stop"
            else:
                event_id = "$final" if "m.new_content" in content else "$sent1"
            return nio.RoomSendResponse(event_id=event_id, room_id=room_id)

        async def cleanup(room_id: str, event_id: str, **_kwargs: object) -> nio.RoomRedactResponse:
            assert event_id == "$stop"
            observed = SyncRecord(
                RecordKind.TIMELINE,
                room_id,
                {
                    "type": "m.room.redaction",
                    "sender": source_client.user_id,
                    "event_id": "$cleanup",
                    "origin_server_ts": 2_000,
                    "content": {"redacts": event_id},
                },
                provenance=nio.TimelineEventProvenance.LIVE,
            )
            if parsed_client is not None:
                _parse_room_change(parsed_client, adapter, observed)
            await _sync_records(runner.deps.replies.store, source_client.user_id, observed, observed)
            return nio.RoomRedactResponse(event_id="$cleanup", room_id=room_id)

        source_client.room_send.side_effect = send_reply
        source_client.room_redact.side_effect = cleanup

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply:
        offered.append(ctx.turn)
        if mutation == "stop_cleanup":
            await stop_recorded.wait()
        return AuthoredReply("Public answer")

    def still_consents() -> bool:
        return consent

    async def authorize() -> Callable[[], bool] | None:
        nonlocal authorizations
        await pause("authorize")
        authorizations += 1
        if invited:
            return None
        if mutation == "original_veto" and authorizations == 2:
            return lambda: True
        return still_consents

    @hook(EVENT_MESSAGE_AFTER_RESPONSE)
    async def after(ctx: AfterResponseContext) -> None:
        nonlocal cancelled
        turn = ctx.authored_turn
        assert turn is not None
        [origin] = offered
        assert turn is origin
        predicate = turn.capture_authority() if barrier == "grant_body" else None
        if barrier == "grant_body":
            assert predicate is not None
            assert await asyncio.to_thread(predicate)
        route = turn.model_route()
        assert route is not None
        assert route.api == api
        assert ctx.result.response_event_id == "$sent1"
        if mutation == "stop_cleanup":
            assert ctx.result.response_event_revision_id == "$final"
        try:
            translated = await turn.complete(ctx.result.response_text, route=route, authorize=authorize)
        except IsolatedCompletionError as error:
            refused.append(error)
        except asyncio.CancelledError:
            cancelled = True
            raise
        else:
            completions.append(translated)
        if predicate is not None:
            callback_authority.append(await asyncio.to_thread(predicate))

    plugin = _hook_plugin("fixture", [authored, after])
    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([plugin])
    app = web.Application()
    app.router.add_post(f"/v1/{operation}", wire)
    async with TestServer(app) as server:
        config.models["default"] = ModelConfig(
            id="fixture",
            provider="openai",
            api=api,
            api_key="fixture",
            extra_kwargs={"base_url": str(server.make_url("/v1")), "store": True},
        )
        with _live_request(request), patch_response_runner_module(typing_indicator=_noop_typing):
            async with asyncio.timeout(10), asyncio.TaskGroup() as tasks:
                ingestion_blocked = asyncio.Event()

                async def wait_for_batch() -> None:
                    ingestion_blocked.set()
                    await asyncio.Future()

                if parsed_client is not None:
                    session.next_batch = AsyncMock(side_effect=wait_for_batch)
                    pump = tasks.create_task(
                        _consume_one_ingestion_batch(session, runner.deps.replies.store, account_id=matrix.user_id),
                    )
                    await ingestion_blocked.wait()
                turn = tasks.create_task(runner.generate_response(request))
                if barrier is not None:
                    await paused.wait()
                    if expect_headers:
                        await wire_started.wait()
                    if barrier == "grant_body":
                        assert authorizations == 2
                        assert mutation is not None
                        if mutation in {"grant_index_replaced", "grant_static_replaced"}:
                            replacement = AgentReplyMembershipIndex()
                            await refresh_memberships(replacement, config, paths, observer)
                            bot.orchestrator.agent_reply_memberships = replacement
                        elif mutation == "grant_unrelated":
                            assert memberships.mark_room_unready(
                                config,
                                paths,
                                _UNRELATED_ROOM,
                                observer_user_id=observer.user_id,
                                reason="sync_lost",
                            )
                            await refresh_memberships(memberships, config, paths, observer)
                        elif mutation != "grant_healthy":
                            room_id = request.room_id if mutation.startswith("grant_current_") else _GRANT_ROOM
                            _leave_grant(
                                bot,
                                observer.user_id,
                                request.user_id,
                                room_id,
                                rejoin=mutation.endswith("aba"),
                            )
                        assert await runner.locked.request_remains_authorized(request) is (mutation != "grant_leave")
                    elif mutation == "edit":
                        edited = True
                    elif mutation == "requester":
                        assert memberships.apply_member_event(
                            config,
                            request.room_id,
                            member_event(request.user_id, "leave", previous="join"),
                            control_user_id=observer.user_id,
                        )
                        assert not await runner.locked.request_remains_authorized(request)
                    elif mutation == "cancel":
                        turn.cancel()
                    elif mutation == "invite":
                        invited = True
                        assert still_consents()
                        assert await runner.locked.request_remains_authorized(request)
                    elif parsed_client is not None:
                        assert authorizations == 2
                        _parse_room_change(parsed_client, adapter, _room_change_record(request.room_id, mutation))
                        assert still_consents()
                        assert not pump.done()
                    elif mutation in {
                        "observed_invite",
                        "other_room_invite",
                        "privacy_state",
                        "policy_redaction",
                        "lost_sync",
                        "room_lost",
                        "room_replaced",
                    }:
                        assert authorizations == 2
                        await _observe_room_change(source_client, runner.deps.replies.store, request.room_id, mutation)
                        assert still_consents()
                        assert await runner.locked.request_remains_authorized(request)
                    elif mutation == "redact":
                        await _admit_source_redaction(
                            runner.deps.replies.store,
                            room_id=request.room_id,
                            sender=request.user_id,
                            target=request.response_envelope.source_event_id,
                        )
                        assert still_consents()
                    else:
                        consent = False
                    resume.set()
                    if expect_headers:
                        await wire_finished.wait()
                if parsed_client is not None:
                    await turn
                    session.ack.assert_not_called()
                    pump.cancel()

    if mutation == "stop_cleanup":
        source_client.room_redact.assert_awaited_once_with(request.room_id, "$stop", reason="Reply removed")
        assert source_client.room_send.await_count == 3
    assert cancelled is (mutation == "cancel")
    allowed_at_barrier = {
        "other_room_invite",
        "repeated_join",
        "history_replacement",
        "grant_healthy",
        "grant_static",
        "grant_static_replaced",
        "grant_unrelated",
        "grant_either_room",
        "grant_current_leave",
    }
    if barrier is not None and mutation not in allowed_at_barrier:
        assert received == b""
        if barrier == "grant_body":
            assert callback_authority == [False]
        assert wire_started.is_set() is expect_headers
        assert completions == []
        assert len(refused) == (mutation != "cancel")
        # A grant lost before the second preparation vetoes before calling the plugin again.
        assert authorizations == (2 if expect_headers and mutation != "requester" else 1)
        return
    assert authorizations == 2
    if barrier == "grant_body":
        assert callback_authority == [True]
    assert len(refused) == (mutation == "output_limit")
    body = json.loads(received)
    assert body.get("store") is (False if api == "responses" else None)
    assert "tools" not in body
    assert "previous_response_id" not in body
    assert "Public answer" in json.dumps(body["input" if api == "responses" else "messages"])
    expected = "Translated answer" if api == "responses" else "Isolated answer"
    assert completions == ([] if mutation == "output_limit" else [expected])
    usage = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True)
    assert usage.totals.total_tokens == 13
    assert usage.session_count == 0
