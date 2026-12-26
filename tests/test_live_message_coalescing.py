"""Tests for live debounce-based message coalescing."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, cast, get_args
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from mindroom.attachments.storage import _attachment_id_for_event, load_attachment, register_local_attachment
from mindroom.coalescing import gate as coalescing
from mindroom.coalescing.batch import (
    CoalescingKey,
    PendingEvent,
    PreparedTurn,
    RequesterCoalescingOwner,
    active_follow_up_coalescing_key,
    build_prepared_turn,
    requester_coalescing_key,
)
from mindroom.coalescing.cleanup import ReadyPendingEvent
from mindroom.coalescing.gate import CoalescingGate
from mindroom.coalescing.ingress_lanes import ReceiptLaneKey
from mindroom.commands.parsing import CommandType
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import DefaultsConfig, ModelConfig
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import (
    ACTING_REQUESTER_KEY,
    ATTACHMENT_IDS_KEY,
    AUTOMATION_ORIGIN_KEY,
    HOOK_MESSAGE_RECEIVED_DEPTH_KEY,
    ORIGINAL_SENDER_KEY,
    ROUTER_AGENT_NAME,
    SKIP_MENTIONS_KEY,
    SOURCE_KIND_KEY,
    SUBMISSION_CONTENT_KEY,
    VISIBLE_ROUTER_VOICE_ECHO_KEY,
    VOICE_RAW_AUDIO_FALLBACK_KEY,
    VOICE_TRANSCRIPT_KEY,
)
from mindroom.conversation_resolver import ConversationResolver, MessageContext
from mindroom.dispatch_callback_outcome import TurnDispatchOutcome
from mindroom.dispatch_handoff import (
    DispatchEvent,
    DispatchPayloadMetadata,
    PreparedIngress,
    prepare_media_ingress,
)
from mindroom.dispatch_replay_guard import has_newer_unresponded_in_thread
from mindroom.dispatch_source import (
    ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND,
    IMAGE_SOURCE_KIND,
    MESSAGE_SOURCE_KIND,
    TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
    VOICE_SOURCE_KIND,
    source_kind_bypasses_coalescing,
)
from mindroom.entity_resolution import entity_identity_registry
from mindroom.event_journal.models import AdmissionResult, EventClass, EventKind, JournalEvent
from mindroom.event_journal.room_claims import COMMAND_CLAIM_PURPOSE
from mindroom.event_journal.store import PrincipalStore
from mindroom.event_journal.views import PendingTurnView
from mindroom.hooks.context import MessageEnvelope
from mindroom.inbound_turn_normalizer import (
    BatchMediaAttachmentRequest,
    DispatchPayload,
    DispatchPayloadWithAttachmentsRequest,
    InboundTurnNormalizer,
    _BatchMediaAttachmentResult,
)
from mindroom.llm.media import Audio
from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
from mindroom.matrix.conversation_hydration import ConversationReadError
from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.journal_ingress import (
    JournalCorruptionError,
    _inbound_event,
    ingestion_timeline_views,
    parse_journal_event,
)
from mindroom.matrix.media import is_matrix_media_dispatch_event
from mindroom.matrix.message_content import resolve_event_source_content
from mindroom.matrix.room_membership import cached_joined_member_ids, room_membership_is_complete
from mindroom.matrix.thread_diagnostics import (
    THREAD_HISTORY_DEGRADED_DIAGNOSTIC,
    THREAD_HISTORY_SOURCE_DEGRADED,
    THREAD_HISTORY_SOURCE_DIAGNOSTIC,
)
from mindroom.matrix.thread_history_result import ThreadHistoryResult, thread_history_result
from mindroom.matrix.users import AgentMatrixUser
from mindroom.matrix_content_keys import ROUTE_REVISION_KEY, STREAM_STATUS_KEY, STREAM_STATUS_STREAMING
from mindroom.message_target import MessageTarget, ResponseLifecycleKey
from mindroom.response_admission import ResponseAdmissionRefusedError
from mindroom.response_lifecycle import ResponseLifecycleCoordinator
from mindroom.response_payload_preparation import ResponsePayloadPreparer
from mindroom.response_sources import Owned, SourceFate
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.turn_policy import DispatchPlan, PreparedDispatch
from mindroom.turn_record import SourceEventMetadata, TurnRecord
from mindroom.turns.dispatch import TurnDispatcher, _attachment_parts
from mindroom.turns.facts import command_for
from mindroom.turns.ingress import TurnIngress
from tests.access_schema_support import with_current_room_member_access
from tests.bot_helpers import make_test_agent_bot
from tests.fakes.scripted_model import answer
from tests.journal_helpers import admit_dispatch_event
from tests.response_attempt_helpers import install_direct_response_admission
from tests.response_runner_helpers import streamed_answer
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_matrix_client_mock,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.support.common import SETTLE_TIMEOUT_SECONDS, TEST_PASSWORD
from tests.support.turn_deps import (
    prepare_payload_via_seam,
    replace_turn_deps,
    unwrap_extracted_collaborator,
    wrap_extracted_collaborators,
)
from tests.support.turn_inputs import (
    drain_coalescing,
    live_turn_claim,
    make_ingress_facts,
    make_pending_event,
    message_origin,
)
from tests.support.turn_mocks import install_generate_response_mock, install_send_response_mock, make_visible_message
from tests.test_conversation_hydration import FakeClient, raw
from tests.test_reply_endings_characterization import _REQUESTER, _ROOM, _SOURCE, _dispatch_room_message, _turn
from tests.test_response_redaction_recovery import _redaction
from tests.test_steer_queue_flow import _contents, _projected_thread_messages, _room, _thread_observers
from tests.threading_helpers import seed_hydrated_conversation, seed_unhydrated_room_event
from tests.turn_dispatch_helpers import dispatch_test_turn, nothing_else_queued, prepared_turn_recorder

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Sequence
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.response_turn import ResponseTurnContext


def _coalescing_gate_is_idle(gate: CoalescingGate) -> bool:
    return not gate._gates


def _make_config(
    tmp_path: Path,
    *,
    debounce_ms: int = 10,
    other_agent_names: tuple[str, ...] = (),
) -> Config:
    """Build a config with configurable live coalescing timings."""
    return bind_runtime_paths(
        with_current_room_member_access(
            Config(
                agents={
                    "test_agent": AgentConfig(display_name="TestAgent", rooms=["!room:localhost"]),
                    **{name: AgentConfig(display_name=name.title()) for name in other_agent_names},
                },
                teams={},
                models={"default": ModelConfig(provider="openai", id="test-model")},
                defaults=DefaultsConfig(
                    coalescing={
                        "debounce_ms": debounce_ms,
                    },
                ),
            ),
        ),
        test_runtime_paths(tmp_path),
    )


def _make_bot(
    tmp_path: Path,
    *,
    debounce_ms: int = 10,
    agent_name: str = "test_agent",
    other_agent_names: tuple[str, ...] = (),
) -> AgentBot:
    """Create a bot instance wired to a temporary runtime root."""
    config = _make_config(tmp_path, debounce_ms=debounce_ms, other_agent_names=other_agent_names)
    agent_user = AgentMatrixUser(
        agent_name=agent_name,
        password=TEST_PASSWORD,
        display_name="TestAgent",
        user_id=f"@mindroom_{agent_name}:localhost",
    )
    bot = make_test_agent_bot(agent_user, config, runtime_paths_for(config), rooms=["!room:localhost"])
    bot.client = make_matrix_client_mock(user_id=agent_user.user_id)
    wrap_extracted_collaborators(bot)
    replace_turn_deps(
        bot,
        turn_policy=bot._turn_policy,
        delivery_gateway=bot._delivery_gateway,
        response_runner=bot._response_runner,
        resolver=bot._conversation_resolver,
        normalizer=bot._inbound_turn_normalizer,
        state_writer=bot._conversation_state_writer,
    )
    return bot


async def _admit_pending_thread_event(
    bot: AgentBot,
    event_source: dict[str, Any],
    *,
    kind: EventKind = EventKind.MESSAGE,
) -> None:
    """Admit one raw event into the bot's journal as unfinished actionable work.

    Through the production admission shaping rather than a hand-built row: the
    degraded replay guard filters on the thread the journal recorded, so a test
    that wrote that column itself would prove nothing about which events really
    land in a thread.

    ``kind`` is a parameter because thread membership is derived from content
    for every kind alike -- ``_inbound_event`` calls ``thread_root`` regardless
    -- so a non-turn-backed event can sit in a thread and be seen by a guard
    that only asks what is pending.
    """
    parsed = nio.Event.parse_event(event_source)
    assert isinstance(parsed, nio.Event)
    admitted = await bot._journal_store.principal(bot._journal_principal_id).admit(
        _inbound_event(str(event_source["room_id"]), parsed, kind, EventClass.ACTIONABLE),
    )
    assert admitted is AdmissionResult.ADMITTED


async def _admit_visible_message(bot: AgentBot, message: ResolvedVisibleMessage) -> None:
    """Admit one message the thread shows as unfinished work, as sync does before ingress resolves it."""
    await _admit_pending_thread_event(
        bot,
        _text_event(
            event_id=message.event_id,
            body=message.body,
            sender=message.sender,
            server_timestamp=int(message.timestamp or 0),
            thread_id=message.thread_id,
        ).source,
    )


async def _admitted_thread_history(
    bot: AgentBot,
    messages: Sequence[tuple[str, str, str, int]],
) -> ThreadHistoryResult:
    """Admit each ``(event_id, body, sender, timestamp)`` thread message, as sync does, and return the full history."""
    for event_id, body, sender, timestamp in messages:
        await _admit_pending_thread_event(
            bot,
            _text_event(
                event_id=event_id,
                body=body,
                sender=sender,
                server_timestamp=timestamp,
                thread_id="$thread",
            ).source,
        )
    return thread_history_result(
        [
            make_visible_message(sender="@alice:localhost", body="root", event_id="$thread", timestamp=1000),
            *(
                make_visible_message(sender=sender, body=body, event_id=event_id, timestamp=timestamp)
                for event_id, body, sender, timestamp in messages
            ),
        ],
        is_full_history=True,
    )


@dataclass
class _RecordingPendingTurns:
    """A real journal read that also records how the replay guard asked for it."""

    store: PendingTurnView
    calls: list[tuple[str, str, int, str]] = field(default_factory=list)

    async def pending_thread_events_after(
        self,
        *,
        room_id: str,
        thread_id: str,
        after_origin_server_ts: int,
        excluding_event_id: str,
        limit: int = 256,
    ) -> tuple[JournalEvent, ...]:
        """Record the bounds this read was given, then answer from the journal."""
        self.calls.append((room_id, thread_id, after_origin_server_ts, excluding_event_id))
        return await self.store.pending_thread_events_after(
            room_id=room_id,
            thread_id=thread_id,
            after_origin_server_ts=after_origin_server_ts,
            excluding_event_id=excluding_event_id,
            limit=limit,
        )

    async def pending_among(self, event_ids: Collection[str]) -> frozenset[str]:
        """Answer from the journal; only the degraded read's bounds are recorded."""
        return await self.store.pending_among(event_ids)


def _journal_owing_every_event() -> PendingTurnView:
    """Return a journal read that still owes work for every event it is asked about."""
    pending_turns = MagicMock(spec=PendingTurnView)
    pending_turns.pending_among = AsyncMock(side_effect=frozenset)
    return pending_turns


def _watch_pending_turns(bot: AgentBot) -> _RecordingPendingTurns:
    """Route the bot's degraded replay-guard reads through a recorder."""
    recorder = _RecordingPendingTurns(store=bot._turn_dispatcher.deps.pending_turns)
    replace_turn_deps(bot, pending_turns=cast("PendingTurnView", recorder))
    return recorder


async def _enqueue_for_dispatch(
    bot: AgentBot,
    event: DispatchEvent | nio.RoomMessageText,
    room: nio.MatrixRoom,
    *,
    source_kind: str,
    requester_user_id: str,
    active_follow_up: bool = False,
    hook_source: str | None = None,
    message_received_depth: int = 0,
    coalescing_key: CoalescingKey | None = None,
    payload_trusted: bool = False,
) -> None:
    """Test helper for the reserved Matrix-ingress enqueue path, classified as ingress classifies it."""
    if isinstance(event, nio.RoomMessageText):
        event = PreparedIngress(
            sender=event.sender,
            event_id=event.event_id,
            body=event.body,
            source=event.source,
            server_timestamp=event.server_timestamp,
        )
    if is_matrix_media_dispatch_event(event):
        event = prepare_media_ingress(event)
    event = replace(event, active_follow_up=active_follow_up, payload_trusted=payload_trusted)
    facts = bot._ingress_validator.classify(event, room_id=room.room_id)
    facts = replace(
        facts,
        source_kind=source_kind,
        lane_requester_id=requester_user_id,
        requester_entity_name=bot._ingress_validator.managed_entity_name_for_sender(
            facts.acting_requester_id or requester_user_id,
        ),
        hook_source=hook_source or facts.hook_source,
        message_received_depth=message_received_depth or facts.message_received_depth,
    )
    ticket = bot._turn_ingress.reserve_prompt_ingress_order(room, requester_user_id)
    try:
        # Ingress claims a source before it reaches the gate.
        assert await ticket.claim_turn(TurnRecord.create([event.event_id], completed=False)) is None
        await bot._turn_ingress._enqueue_for_dispatch(
            event,
            room,
            facts=facts,
            ticket=ticket,
            coalescing_key=coalescing_key
            or requester_coalescing_key(
                room.room_id,
                await bot._conversation_resolver.coalescing_thread_id(room, event),
                requester_user_id,
            ),
        )
    finally:
        ticket.close()


async def _admit_ready(
    gate: CoalescingGate,
    key: CoalescingKey,
    pending_event: PendingEvent,
) -> None:
    """Admit one already-ready event through the canonical gate API."""
    await gate.admit(
        key,
        source_event_id=pending_event.event.event_id,
        ready_result=ReadyPendingEvent(pending_event=pending_event),
    )


def test_coalescing_config_rejects_removed_enabled_flag(tmp_path: Path) -> None:
    """Reject the removed defaults.coalescing.enabled toggle."""
    with pytest.raises(ValidationError, match="enabled"):
        validate_config_with_runtime(
            {
                "agents": {"test_agent": {"display_name": "TestAgent"}},
                "models": {"default": {"provider": "openai", "id": "test-model"}},
                "defaults": {"coalescing": {"enabled": True}},
            },
            test_runtime_paths(tmp_path),
        )


def _respond_dispatch_plan(action: object | None = None) -> DispatchPlan:
    """Return a plan that continues into the response executor path."""
    return DispatchPlan(
        kind="respond",
        response_action=action or MagicMock(kind="individual"),
    )


def _handled_turn_source_event_ids(handled_turn: TurnRecord | None) -> list[str]:
    """Return source event IDs from one handled-turn carrier for test assertions."""
    return list(handled_turn.source_event_ids) if handled_turn is not None else []


def _make_room(room_id: str = "!room:localhost", *, joined_user_id: str | None = None) -> MagicMock:
    room = MagicMock(spec=nio.MatrixRoom)
    room.room_id = room_id
    room.own_user_id = "@mindroom_general:localhost"
    room.canonical_alias = None
    room.members_synced = True
    room.users = {joined_user_id: nio.MatrixUser(joined_user_id)} if joined_user_id is not None else {}
    room.invited_users = {}
    return room


@pytest.mark.asyncio
async def test_duplicate_delivery_is_claimed_before_dispatch_resolution(tmp_path: Path) -> None:
    """A replay arriving during dispatch planning must not repeat that work."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room()
    event = PreparedIngress(
        sender="@user:localhost",
        event_id="$duplicate",
        body="@test_agent hello",
        source={"event_id": "$duplicate", "sender": "@user:localhost", "content": {"msgtype": "m.text"}},
        server_timestamp=1000,
    )
    plan_started = asyncio.Event()
    duplicate_reservation = MagicMock()

    async def slow_plan(*_args: object, **_kwargs: object) -> None:
        plan_started.set()
        await asyncio.Event().wait()

    replace_turn_deps(bot)
    dispatcher = bot._turn_dispatcher
    plan_turn = AsyncMock(side_effect=slow_plan)
    with patch.object(dispatcher.deps.turn_policy, "plan_turn", new=plan_turn):
        first = asyncio.create_task(
            dispatch_test_turn(dispatcher, room, event, "@user:localhost"),
        )
        await asyncio.wait_for(plan_started.wait(), timeout=1.0)
        await asyncio.wait_for(
            dispatch_test_turn(
                dispatcher,
                room,
                event,
                "@user:localhost",
                queued_notice_reservation=duplicate_reservation,
            ),
            timeout=1.0,
        )
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first

    plan_turn.assert_awaited_once()
    duplicate_reservation.release.assert_called_once_with()


async def _wait_for(condition: Callable[[], bool]) -> None:
    """Poll until a test condition becomes true."""
    ready = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _mark_ready() -> None:
        if condition():
            ready.set()
            return
        loop.call_later(0.001, _mark_ready)

    _mark_ready()
    try:
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            await ready.wait()
    except TimeoutError as exc:
        msg = "Timed out waiting for async test condition"
        raise AssertionError(msg) from exc


def _text_event(
    *,
    event_id: str,
    body: str,
    sender: str = "@user:localhost",
    server_timestamp: int = 1000,
    thread_id: str | None = None,
    source_kind: str | None = None,
    original_sender: str | None = None,
    submission: dict[str, object] | None = None,
) -> nio.RoomMessageText:
    """Build a synthetic inbound text event for coalescing tests."""
    content: dict[str, object] = {
        "msgtype": "m.text",
        "body": body,
    }
    if thread_id is not None:
        content["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread_id}
    if submission is not None:
        content[SUBMISSION_CONTENT_KEY] = submission
    if source_kind is not None:
        content[SOURCE_KIND_KEY] = source_kind
    if original_sender is not None:
        content[ORIGINAL_SENDER_KEY] = original_sender
    return cast(
        "nio.RoomMessageText",
        nio.RoomMessageText.from_dict(
            {
                "event_id": event_id,
                "sender": sender,
                "origin_server_ts": server_timestamp,
                "room_id": "!room:localhost",
                "type": "m.room.message",
                "content": content,
            },
        ),
    )


def _reply_event(
    *,
    event_id: str,
    body: str,
    reply_to_event_id: str,
    sender: str = "@user:localhost",
    server_timestamp: int = 1000,
) -> nio.RoomMessageText:
    """Build a synthetic inbound plain reply event for coalescing tests."""
    return cast(
        "nio.RoomMessageText",
        nio.RoomMessageText.from_dict(
            {
                "event_id": event_id,
                "sender": sender,
                "origin_server_ts": server_timestamp,
                "room_id": "!room:localhost",
                "type": "m.room.message",
                "content": {
                    "msgtype": "m.text",
                    "body": body,
                    "m.relates_to": {
                        "m.in_reply_to": {"event_id": reply_to_event_id},
                    },
                },
            },
        ),
    )


def _image_event(
    *,
    event_id: str,
    body: str = "photo.jpg",
    sender: str = "@user:localhost",
    server_timestamp: int = 1000,
    thread_id: str | None = None,
    source_kind: str | None = None,
) -> nio.RoomMessageImage:
    """Build a synthetic inbound image event for coalescing tests."""
    content: dict[str, object] = {
        "msgtype": "m.image",
        "body": body,
        "filename": body,
        "url": "mxc://localhost/test-image",
        "info": {"mimetype": "image/jpeg"},
    }
    if thread_id is not None:
        content["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread_id}
    if source_kind is not None:
        content[SOURCE_KIND_KEY] = source_kind
    return cast(
        "nio.RoomMessageImage",
        nio.RoomMessageImage.from_dict(
            {
                "event_id": event_id,
                "sender": sender,
                "origin_server_ts": server_timestamp,
                "room_id": "!room:localhost",
                "type": "m.room.message",
                "content": content,
            },
        ),
    )


def _file_event(
    *,
    event_id: str,
    body: str = "document.pdf",
    sender: str = "@user:localhost",
    server_timestamp: int = 1000,
    thread_id: str | None = None,
) -> nio.RoomMessageFile:
    """Build a synthetic inbound file event for coalescing tests."""
    content: dict[str, object] = {
        "msgtype": "m.file",
        "body": body,
        "filename": body,
        "url": "mxc://localhost/test-file",
        "info": {"mimetype": "application/pdf"},
    }
    if thread_id is not None:
        content["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread_id}
    return cast(
        "nio.RoomMessageFile",
        nio.RoomMessageFile.from_dict(
            {
                "event_id": event_id,
                "sender": sender,
                "origin_server_ts": server_timestamp,
                "room_id": "!room:localhost",
                "type": "m.room.message",
                "content": content,
            },
        ),
    )


def _video_event(*, event_id: str, server_timestamp: int, submission: dict[str, object]) -> nio.RoomMessageVideo:
    """Build a synthetic inbound room-root video event sent as part of one composer submission."""
    return cast(
        "nio.RoomMessageVideo",
        nio.RoomMessageVideo.from_dict(
            {
                "event_id": event_id,
                "sender": "@user:localhost",
                "origin_server_ts": server_timestamp,
                "room_id": "!room:localhost",
                "type": "m.room.message",
                "content": {
                    "msgtype": "m.video",
                    "body": "clip.mp4",
                    "filename": "clip.mp4",
                    "url": "mxc://localhost/test-video",
                    "info": {"mimetype": "video/mp4"},
                    SUBMISSION_CONTENT_KEY: submission,
                },
            },
        ),
    )


def _audio_event(*, event_id: str, server_timestamp: int, submission: dict[str, object]) -> nio.RoomMessageAudio:
    """Build a synthetic inbound room-root audio event sent as part of one composer submission."""
    return cast(
        "nio.RoomMessageAudio",
        nio.RoomMessageAudio.from_dict(
            {
                "event_id": event_id,
                "sender": "@user:localhost",
                "origin_server_ts": server_timestamp,
                "room_id": "!room:localhost",
                "type": "m.room.message",
                "content": {
                    "msgtype": "m.audio",
                    "body": "voice.ogg",
                    "url": "mxc://localhost/test-audio",
                    "info": {"mimetype": "audio/ogg"},
                    SUBMISSION_CONTENT_KEY: submission,
                },
            },
        ),
    )


def _prepared_dispatch(
    *,
    event_id: str,
    requester_user_id: str = "@user:localhost",
    body: str = "hello",
    thread_id: str | None = None,
    source_kind: str = "message",
    dispatch_policy_source_kind: str | None = None,
) -> PreparedDispatch:
    history: list[ResolvedVisibleMessage] = []
    context = MessageContext(
        am_i_mentioned=True,
        is_thread=thread_id is not None,
        thread_id=thread_id,
        thread_history=history,
        mentioned_agents=[],
        has_non_agent_mentions=False,
    )
    target = MessageTarget.resolve(
        room_id="!room:localhost",
        thread_id=thread_id,
        reply_to_event_id=event_id,
    )
    return PreparedDispatch(
        requester_user_id=requester_user_id,
        context=context,
        target=target,
        correlation_id=event_id,
        envelope=MessageEnvelope(
            source_event_id=event_id,
            target=target,
            body=body,
            attachment_ids=(),
            mentioned_agents=(),
            agent_name="test_agent",
            dispatch_policy_source_kind=dispatch_policy_source_kind,
            origin=message_origin(sender_id=requester_user_id, requester_id=requester_user_id, source_kind=source_kind),
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_path", ["policy_ignore", "non_owner_command"])
async def test_post_gate_terminal_drop_settles_real_deferred_dispatch_obligation(
    tmp_path: Path,
    terminal_path: str,
) -> None:
    """Every successful post-gate drop must provide terminal truth to durable dispatch."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room()
    event = _text_event(
        event_id=f"$terminal-{terminal_path}",
        body="!help" if terminal_path == "non_owner_command" else "ignore me",
    )
    dispatch = _prepared_dispatch(event_id=event.event_id, body=event.body)
    dispatcher = bot._journal_dispatcher
    await admit_dispatch_event(dispatcher, room, event, EventKind.MESSAGE, EventClass.ACTIONABLE)

    plan_turn = AsyncMock(return_value=DispatchPlan(kind="ignore"))
    with (
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=AsyncMock(return_value=dispatch),
        ),
        patch.object(
            bot._turn_policy,
            "plan_turn",
            new=plan_turn,
        ),
    ):
        await _enqueue_for_dispatch(
            bot,
            event,
            room,
            source_kind="message",
            requester_user_id=event.sender,
        )
        await bot._coalescing_gate.drain_all()

    if terminal_path == "policy_ignore":
        plan_turn.assert_awaited_once()
    else:
        plan_turn.assert_not_awaited()
    assert not await bot._turn_store.is_handled(room.room_id, event.event_id)
    assert not await dispatcher.store.is_pending(event.event_id)


@pytest.mark.asyncio
async def test_single_message_dispatches_after_debounce_window(tmp_path: Path) -> None:
    """Dispatch one text message once the debounce window elapses."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    event = _text_event(event_id="$m1", body="hello")
    calls: list[tuple[str, list[str], list[object]]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = handled_turn
        calls.append((dispatched_event.body, _handled_turn_source_event_ids(handled_turn), media_events or []))

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await _enqueue_for_dispatch(
            bot,
            event,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        assert calls == []
        await _wait_for(lambda: calls == [("hello", ["$m1"], [])])

    assert calls == [("hello", ["$m1"], [])]


@pytest.mark.asyncio
async def test_two_rapid_text_messages_dispatch_one_combined_turn(tmp_path: Path) -> None:
    """Coalesce two quick thread messages into one combined prompt."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    first = _text_event(event_id="$m1", body="first", server_timestamp=1000, thread_id="$thread")
    second = _text_event(event_id="$m2", body="second", server_timestamp=1001, thread_id="$thread")
    calls: list[tuple[str, str, list[str]]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events, handled_turn
        calls.append((dispatched_event.event_id, dispatched_event.body, _handled_turn_source_event_ids(handled_turn)))

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await _enqueue_for_dispatch(
            bot,
            first,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        await _enqueue_for_dispatch(
            bot,
            second,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        await bot._coalescing_gate.drain_all()

    assert calls == [
        (
            "$m2",
            "The user sent the following messages in quick succession. "
            "Treat them as one turn and respond once:\n\n"
            "<messages>\n"
            '<msg event_id="$m1" from="@user:localhost" ts="1970-01-01 00:00 UTC"><![CDATA[first]]></msg>\n'
            '<msg event_id="$m2" from="@user:localhost" ts="1970-01-01 00:00 UTC"><![CDATA[second]]></msg>\n'
            "</messages>",
            ["$m1", "$m2"],
        ),
    ]


@pytest.mark.asyncio
async def test_two_rapid_text_messages_forward_prompt_map_to_dispatch(tmp_path: Path) -> None:
    """Thread-scoped coalesced dispatch should forward the per-source prompt map."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    first = _text_event(event_id="$m1", body="first", server_timestamp=1000, thread_id="$thread")
    second = _text_event(event_id="$m2", body="second", server_timestamp=1001, thread_id="$thread")

    with patch.object(TurnDispatcher, "dispatch_turn", new=AsyncMock()) as mock_dispatch:
        await _enqueue_for_dispatch(
            bot,
            first,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        await _enqueue_for_dispatch(
            bot,
            second,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        await bot._coalescing_gate.drain_all()

    assert mock_dispatch.await_count == 1
    handled_turn = mock_dispatch.await_args.args[0].handled_turn
    assert list(handled_turn.source_event_ids) == ["$m1", "$m2"]
    assert handled_turn.source_event_prompts == {
        "$m1": "first",
        "$m2": "second",
    }


@pytest.mark.asyncio
async def test_image_and_text_coalesce_into_single_dispatch(tmp_path: Path) -> None:
    """Coalesce thread image uploads and follow-up text into one dispatch."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    image_event = _image_event(event_id="$img1", server_timestamp=1000, thread_id="$thread")
    text_event = _text_event(event_id="$m2", body="describe it", server_timestamp=1001, thread_id="$thread")
    calls: list[tuple[str, list[str], int]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = handled_turn
        calls.append((dispatched_event.body, _handled_turn_source_event_ids(handled_turn), len(media_events or [])))

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await _enqueue_for_dispatch(
            bot,
            image_event,
            room,
            source_kind="image",
            requester_user_id="@user:localhost",
        )
        await _enqueue_for_dispatch(
            bot,
            text_event,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        await bot._coalescing_gate.drain_all()

    assert calls == [
        (
            "The user sent the following messages in quick succession. "
            "Treat them as one turn and respond once:\n\n"
            "<messages>\n"
            '<msg event_id="$img1" from="@user:localhost" ts="1970-01-01 00:00 UTC"><![CDATA[[Attached image]]]></msg>\n'
            '<msg event_id="$m2" from="@user:localhost" ts="1970-01-01 00:00 UTC"><![CDATA[describe it]]></msg>\n'
            "</messages>",
            ["$img1", "$m2"],
            1,
        ),
    ]


@pytest.mark.asyncio
async def test_room_root_image_and_caption_coalesce_into_single_dispatch(tmp_path: Path) -> None:
    """Root media and the trailing caption share the room coalescing scope into one dispatch."""
    bot = _make_bot(tmp_path, debounce_ms=200)
    room = _make_room()
    image_event = _image_event(event_id="$img", server_timestamp=1000)
    text_event = _text_event(event_id="$text", body="describe this", server_timestamp=1001)
    calls: list[tuple[str, list[str], int]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        calls.append((dispatched_event.body, _handled_turn_source_event_ids(handled_turn), len(media_events or [])))

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await bot._turn_ingress.handle_media_event(room, image_event)
        await asyncio.sleep(0.005)
        await bot._turn_ingress.handle_text_event(room, text_event)
        await _wait_for(lambda: len(calls) == 1)

    assert calls == [
        (
            "The user sent the following messages in quick succession. "
            "Treat them as one turn and respond once:\n\n"
            "<messages>\n"
            '<msg event_id="$img" from="@user:localhost" ts="1970-01-01 00:00 UTC"><![CDATA[[Attached image]]]></msg>\n'
            '<msg event_id="$text" from="@user:localhost" ts="1970-01-01 00:00 UTC"><![CDATA[describe this]]></msg>\n'
            "</messages>",
            ["$img", "$text"],
            1,
        ),
    ]


@pytest.mark.asyncio
async def test_room_root_image_and_thread_caption_coalesce_into_single_thread_dispatch(tmp_path: Path) -> None:
    """A caption that starts a thread on its upload must remain part of that upload turn."""
    bot = _make_bot(tmp_path, debounce_ms=60_000)
    room = _make_room()
    image_event = _image_event(event_id="$img", server_timestamp=1000)
    caption = _text_event(
        event_id="$caption",
        body="describe this",
        server_timestamp=1001,
        thread_id=image_event.event_id,
    )
    calls: list[tuple[list[str], str | None]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        _dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        handled_turn: TurnRecord | None = None,
        coalescing_key: CoalescingKey | None = None,
        **_metadata: object,
    ) -> None:
        calls.append(
            (
                _handled_turn_source_event_ids(handled_turn),
                coalescing_key.thread_id if coalescing_key is not None else None,
            ),
        )

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await bot._turn_ingress.handle_media_event(room, image_event)
        await bot._turn_ingress.handle_text_event(room, caption)
        await bot._coalescing_gate.drain_all()

    assert calls == [(["$img", "$caption"], "$img")]


@pytest.mark.asyncio
async def test_marked_room_root_video_and_late_thread_caption_dispatch_once(tmp_path: Path) -> None:
    """A caption whose callback starts past the debounce still joins the video its submission said was not complete."""
    bot = _make_bot(tmp_path, debounce_ms=50)
    room = _make_room()
    video = _video_event(event_id="$video", server_timestamp=1000, submission={"id": "upload-1", "more": True})
    caption = _text_event(
        event_id="$caption",
        body="what happens in this clip?",
        server_timestamp=4200,
        thread_id=video.event_id,
        submission={"id": "upload-1", "more": False},
    )
    calls: list[tuple[list[str], str | None]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        _dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        handled_turn: TurnRecord | None = None,
        coalescing_key: CoalescingKey | None = None,
        **_metadata: object,
    ) -> None:
        calls.append(
            (
                _handled_turn_source_event_ids(handled_turn),
                coalescing_key.thread_id if coalescing_key is not None else None,
            ),
        )

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await bot._turn_ingress.handle_media_event(room, video)
        await asyncio.sleep(0.2)
        assert calls == []
        await bot._turn_ingress.handle_text_event(room, caption)
        await _wait_for(lambda: len(calls) == 1)
        await bot._coalescing_gate.drain_all()

    assert calls == [(["$video", "$caption"], "$video")]


@pytest.mark.parametrize("fallback", ["prepared", "text_only"])
@pytest.mark.asyncio
async def test_marked_room_root_voice_and_late_thread_caption_dispatch_once(tmp_path: Path, fallback: str) -> None:
    """A voice message keeps its submission marker through preparation, so its late caption joins it."""
    bot = _make_bot(tmp_path, debounce_ms=50)
    room = _make_room()
    voice = _audio_event(event_id="$voice", server_timestamp=1000, submission={"id": "upload-1", "more": True})
    caption = _text_event(
        event_id="$caption",
        body="what do you make of this?",
        server_timestamp=4200,
        thread_id=voice.event_id,
        submission={"id": "upload-1", "more": False},
    )
    calls: list[tuple[list[str], str | None]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        _dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        handled_turn: TurnRecord | None = None,
        coalescing_key: CoalescingKey | None = None,
        **_metadata: object,
    ) -> None:
        calls.append(
            (
                _handled_turn_source_event_ids(handled_turn),
                coalescing_key.thread_id if coalescing_key is not None else None,
            ),
        )

    failing_raw_audio = AsyncMock(side_effect=RuntimeError("registration failed"))
    both_preparations_fail = (
        patch.multiple(
            InboundTurnNormalizer,
            prepare_voice_event=AsyncMock(side_effect=RuntimeError("stt failed")),
            prepare_raw_voice_fallback_event=failing_raw_audio,
        )
        if fallback == "text_only"
        else nullcontext()
    )
    with (
        patch(
            "mindroom.voice.handler._download_audio",
            new=AsyncMock(return_value=Audio(content=b"voice-bytes", mime_type="audio/ogg")),
        ),
        both_preparations_fail,
        patch.object(
            TurnDispatcher,
            "dispatch_turn",
            new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
        ),
    ):
        await bot._turn_ingress.handle_media_event(room, voice)
        await asyncio.sleep(0.2)
        assert calls == []
        await bot._turn_ingress.handle_text_event(room, caption)
        await _wait_for(lambda: len(calls) == 1)
        await bot._coalescing_gate.drain_all()

    assert failing_raw_audio.await_count == (1 if fallback == "text_only" else 0)
    assert calls == [(["$voice", "$caption"], "$voice")]


@pytest.mark.parametrize("caption_in_upload_thread", [True, False])
@pytest.mark.asyncio
async def test_router_keeps_a_caption_that_names_an_agent_with_its_upload(
    tmp_path: Path,
    caption_in_upload_thread: bool,
) -> None:
    """A caption naming an agent must not leave the router routing its upload alone."""
    bot = _make_bot(tmp_path, debounce_ms=60_000, agent_name=ROUTER_AGENT_NAME)
    room = _make_room()
    image_event = _image_event(event_id="$img", server_timestamp=1000)
    caption = _text_event(
        event_id="$caption",
        body="@mindroom_test_agent:localhost review this",
        server_timestamp=1001,
        thread_id=image_event.event_id if caption_in_upload_thread else None,
    )
    content = caption.source["content"]
    assert isinstance(content, dict)
    content["m.mentions"] = {"user_ids": ["@mindroom_test_agent:localhost"]}
    calls: list[list[str]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        _dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        calls.append(_handled_turn_source_event_ids(handled_turn))

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await bot._turn_ingress.handle_media_event(room, image_event)
        await bot._turn_ingress.handle_text_event(room, caption)
        await bot._coalescing_gate.drain_all()

    assert calls == [["$img", "$caption"]]


@pytest.mark.asyncio
async def test_images_then_caption_coalesce_into_single_dispatch(tmp_path: Path) -> None:
    """Uploads arrive first and the trailing caption closes the batch into one dispatch."""
    bot = _make_bot(tmp_path, debounce_ms=60_000)
    room = _make_room()
    first_image = _image_event(event_id="$img1", server_timestamp=1000, thread_id="$thread")
    second_image = _image_event(event_id="$img2", server_timestamp=1001, thread_id="$thread")
    caption = _text_event(event_id="$m1", body="summarize these", server_timestamp=1002, thread_id="$thread")
    calls: list[tuple[list[str], int]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        _dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        calls.append((_handled_turn_source_event_ids(handled_turn), len(media_events or [])))

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await _enqueue_for_dispatch(
            bot,
            first_image,
            room,
            source_kind="image",
            requester_user_id="@user:localhost",
        )
        await _enqueue_for_dispatch(
            bot,
            second_image,
            room,
            source_kind="image",
            requester_user_id="@user:localhost",
        )
        await asyncio.sleep(0.02)
        assert calls == []

        await _enqueue_for_dispatch(
            bot,
            caption,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        await _wait_for(lambda: len(calls) == 1)

    assert calls == [(["$img1", "$img2", "$m1"], 2)]
    assert _coalescing_gate_is_idle(bot._coalescing_gate)


@pytest.mark.asyncio
async def test_each_thread_text_dispatches_immediately_as_own_turn(tmp_path: Path) -> None:
    """Thread text never waits for the debounce window; later text becomes its own turn."""
    bot = _make_bot(tmp_path, debounce_ms=60_000)
    room = _make_room()
    first = _text_event(event_id="$m1", body="first turn", server_timestamp=1000, thread_id="$thread")
    second = _text_event(event_id="$m2", body="second turn", server_timestamp=1001, thread_id="$thread")
    calls: list[tuple[str, list[str]]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events, handled_turn
        calls.append((dispatched_event.body, _handled_turn_source_event_ids(handled_turn)))

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await _enqueue_for_dispatch(
            bot,
            first,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        await _wait_for(lambda: calls == [("first turn", ["$m1"])])

        await _enqueue_for_dispatch(
            bot,
            second,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        await _wait_for(lambda: len(calls) == 2)

    assert calls == [
        ("first turn", ["$m1"]),
        ("second turn", ["$m2"]),
    ]


@pytest.mark.asyncio
async def test_image_after_text_dispatch_is_a_second_batch(tmp_path: Path) -> None:
    """An upload that arrives after its text already dispatched remains a later turn."""
    bot = _make_bot(tmp_path, debounce_ms=10)
    room = _make_room()
    text_event = _text_event(event_id="$m1", body="first turn", server_timestamp=1000)
    image_event = _image_event(event_id="$img1", server_timestamp=1001)
    calls: list[tuple[list[str], int]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        _dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = handled_turn
        calls.append((_handled_turn_source_event_ids(handled_turn), len(media_events or [])))

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await _enqueue_for_dispatch(
            bot,
            text_event,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        await _wait_for(lambda: len(calls) == 1)

        await _enqueue_for_dispatch(
            bot,
            image_event,
            room,
            source_kind="image",
            requester_user_id="@user:localhost",
        )
        await _wait_for(lambda: len(calls) == 2)

    assert calls == [
        (["$m1"], 0),
        (["$img1"], 1),
    ]


@pytest.mark.asyncio
async def test_different_senders_dispatch_separately(tmp_path: Path) -> None:
    """Keep coalescing isolated per sending Matrix user."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    alice = _text_event(event_id="$m1", body="hi", sender="@alice:localhost")
    bob = _text_event(event_id="$m2", body="hello", sender="@bob:localhost")
    calls: list[list[str]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        _dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events, handled_turn
        calls.append(_handled_turn_source_event_ids(handled_turn))

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await _enqueue_for_dispatch(
            bot,
            alice,
            room,
            source_kind="message",
            requester_user_id="@alice:localhost",
        )
        await _enqueue_for_dispatch(
            bot,
            bob,
            room,
            source_kind="message",
            requester_user_id="@bob:localhost",
        )
        await bot._coalescing_gate.drain_all()

    assert sorted(calls) == [["$m1"], ["$m2"]]


def test_build_prepared_turn_keeps_normalized_voice_out_of_media_events() -> None:
    """Voice messages should enter coalescing as synthetic text, not raw media."""
    room = _make_room()
    voice_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$voice1",
        body="transcribed voice",
        source={"content": {"body": "transcribed voice", SOURCE_KIND_KEY: "voice"}},
    )

    batch = build_prepared_turn(
        CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost")),
        [make_pending_event(voice_event, room, source_kind="voice")],
        queues_other_run=nothing_else_queued,
    )

    assert batch.event.body == "transcribed voice"
    assert batch.handled_turn.source_event_ids == ("$voice1",)
    assert batch.media_events == ()


def test_build_prepared_turn_preserves_fifo_order_with_synthetic_events() -> None:
    """Preserve queue order even when Matrix timestamps disagree."""
    room = _make_room()
    real_event = _text_event(event_id="$real", body="real", server_timestamp=1_712_350_002_000)
    synthetic_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$synthetic",
        body="synthetic",
        source={"content": {"body": "synthetic", SOURCE_KIND_KEY: "voice"}},
        server_timestamp=1_712_350_003_000,
    )

    batch = build_prepared_turn(
        CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost")),
        [
            make_pending_event(synthetic_event, room, source_kind="voice", enqueue_time=50_000.0),
            make_pending_event(real_event, room, source_kind="message"),
        ],
        queues_other_run=nothing_else_queued,
    )

    assert batch.handled_turn.source_event_ids == ("$synthetic", "$real")
    assert batch.event.body.endswith("synthetic\nreal")


def test_build_prepared_turn_prefers_media_source_kind_over_text_primary() -> None:
    """Mixed batches should keep media source_kind even when text is the primary event."""
    room = _make_room()
    image_event = _image_event(event_id="$img1", server_timestamp=1000)
    text_event = _text_event(event_id="$m2", body="describe it", server_timestamp=1001)

    text_pending = make_pending_event(text_event, room, source_kind="message")
    batch = build_prepared_turn(
        CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost")),
        [
            make_pending_event(image_event, room, source_kind="image"),
            text_pending,
        ],
        queues_other_run=nothing_else_queued,
    )

    assert batch.event.event_id == text_pending.event.event_id
    assert batch.event.source is text_pending.event.source
    assert batch.facts.source_kind == "image"


def test_build_prepared_turn_prefers_voice_source_kind_over_media_and_text() -> None:
    """Voice should win batch source_kind precedence even when a text event is primary."""
    room = _make_room()
    voice_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$voice1",
        body="voice prompt",
        source={"content": {"body": "voice prompt", SOURCE_KIND_KEY: "voice"}},
    )
    image_event = _image_event(event_id="$img1", server_timestamp=1000)
    text_event = _text_event(event_id="$m2", body="follow-up", server_timestamp=1001)

    text_pending = make_pending_event(text_event, room, source_kind="message")
    batch = build_prepared_turn(
        CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost")),
        [
            make_pending_event(voice_event, room, source_kind="voice", enqueue_time=0.5),
            make_pending_event(image_event, room, source_kind="image"),
            text_pending,
        ],
        queues_other_run=nothing_else_queued,
    )

    assert batch.event.event_id == text_pending.event.event_id
    assert batch.event.source is text_pending.event.source
    assert batch.facts.source_kind == "voice"


@pytest.mark.asyncio
async def test_same_sender_different_threads_dispatch_separately(tmp_path: Path) -> None:
    """Keep coalescing isolated per thread for the same sender."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    thread_a = _text_event(event_id="$m1", body="a", thread_id="$thread-a")
    thread_b = _text_event(event_id="$m2", body="b", thread_id="$thread-b")
    calls: list[list[str]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        _dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events, handled_turn
        calls.append(_handled_turn_source_event_ids(handled_turn))

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await _enqueue_for_dispatch(
            bot,
            thread_a,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        await _enqueue_for_dispatch(
            bot,
            thread_b,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        await _wait_for(lambda: len(calls) == 2)

    assert sorted(calls) == [["$m1"], ["$m2"]]


@pytest.mark.asyncio
async def test_room_message_and_plain_reply_to_known_thread_do_not_coalesce_together(tmp_path: Path) -> None:
    """Inherited-thread plain replies must not batch with unrelated room-level messages."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    room_message = _text_event(event_id="$roommsg", body="room message", server_timestamp=1000)
    threaded_plain_reply = _reply_event(
        event_id="$reply",
        body="bridged follow-up",
        reply_to_event_id="$thread-seed",
        server_timestamp=1001,
    )
    # The reply inherits its thread from the event it answers, so the journal
    # has to already place that event in one. Without it the walk reaches an
    # unhydrated candidate root instead, and unproven roots are refused a
    # coalescing key rather than guessed at.
    await seed_unhydrated_room_event(
        bot,
        room_id=room.room_id,
        event_id="$thread-seed",
        body="thread seed",
        thread_id="$thread-root",
    )
    calls: list[list[str]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        _dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events, handled_turn
        calls.append(_handled_turn_source_event_ids(handled_turn))

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await _enqueue_for_dispatch(
            bot,
            room_message,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        await _enqueue_for_dispatch(
            bot,
            threaded_plain_reply,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        await _wait_for(lambda: len(calls) == 2)

    assert sorted(calls) == [["$reply"], ["$roommsg"]]


@pytest.mark.asyncio
async def test_plain_reply_with_unproven_root_is_not_admitted_under_guessed_key(tmp_path: Path) -> None:
    """Unproven roots should not be admitted as canonical room-level coalescing keys.

    An unhydrated candidate is ordinarily repaired by a strict read, so the
    homeserver here refuses the relation walk that repair depends on: it serves
    ``$root-a`` but will not say what relates to it. That leaves the candidate
    genuinely unprovable, which is the only state in which admitting anything
    would mean guessing the key the batch is formed under.
    """
    bot = _make_bot(tmp_path)
    room = _make_room()
    reply_a = _reply_event(
        event_id="$reply-a",
        body="follow up a",
        reply_to_event_id="$root-a",
        server_timestamp=1000,
    )
    await seed_unhydrated_room_event(
        bot,
        room_id=room.room_id,
        event_id="$root-a",
        body="root a",
    )

    async def refuse_relations(**_kwargs: object) -> AsyncIterator[nio.Event]:
        raise nio.InsufficientRecursionDepthError(required=0, reported=None)
        yield  # pragma: no cover - unreachable, keeps this an async generator

    bot.client.room_get_event_relations = MagicMock(side_effect=refuse_relations)
    calls: list[list[str]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        _dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events, handled_turn
        calls.append(_handled_turn_source_event_ids(handled_turn))

    with (
        patch.object(
            TurnDispatcher,
            "dispatch_turn",
            new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
        ),
        pytest.raises(RuntimeError, match="Could not resolve canonical coalescing thread"),
    ):
        await _enqueue_for_dispatch(
            bot,
            reply_a,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )

    assert calls == []


@pytest.mark.asyncio
async def test_command_executes_immediately_while_text_batch_debounces(tmp_path: Path) -> None:
    """A command is a control input: it dispatches before batching and never waits on debounce."""
    bot = _make_bot(tmp_path, debounce_ms=60_000)
    room = _make_room()
    first = _text_event(event_id="$m1", body="tell me more", server_timestamp=1000)
    command = _text_event(event_id="$m2", body="!help", server_timestamp=1001)
    calls: list[tuple[str, list[str]]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events, handled_turn
        calls.append((dispatched_event.body, _handled_turn_source_event_ids(handled_turn)))

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await bot._turn_ingress.handle_text_event(room, first)
        await bot._turn_ingress.handle_text_event(room, command)

        # Ordinary text flushes on its own drain task, so the two may dispatch in either order.
        assert ("!help", ["$m2"]) in calls

        await bot._coalescing_gate.drain_all()

    assert sorted(calls) == [("!help", ["$m2"]), ("tell me more", ["$m1"])]


@pytest.mark.asyncio
async def test_command_during_media_debounce_executes_immediately(tmp_path: Path) -> None:
    """A command never waits behind a held media batch, which flushes on its own."""
    bot = _make_bot(tmp_path, debounce_ms=60_000)
    room = _make_room()
    image_event = _image_event(event_id="$img1", server_timestamp=1000)
    command_event = _text_event(event_id="$m2", body="!help", server_timestamp=1001)
    calls: list[list[str]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        _dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events
        calls.append(_handled_turn_source_event_ids(handled_turn))

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await bot._turn_ingress.handle_media_event(room, image_event)
        await bot._turn_ingress.handle_text_event(room, command_event)

        assert calls == [["$m2"]]

        await bot._coalescing_gate.drain_all()

    assert calls == [
        ["$m2"],
        ["$img1"],
    ]


@pytest.mark.asyncio
async def test_messages_during_active_response_wait_and_batch_after_completion(tmp_path: Path) -> None:
    """Hold all threaded follow-ups while the first-turn response is in flight, then batch them."""
    bot = _make_bot(tmp_path, debounce_ms=10)
    room = _make_room()
    first = _text_event(event_id="$m1", body="first", server_timestamp=1000)
    second = _text_event(event_id="$m2", body="second", server_timestamp=1001, thread_id="$m1")
    third = _text_event(event_id="$m3", body="third", server_timestamp=1002, thread_id="$m1")
    entered_first_dispatch = asyncio.Event()
    release_first_dispatch = asyncio.Event()
    calls: list[list[str]] = []

    active_threads: set[str | None] = set()

    async def wait_for_thread_response_idle(room_id: str, thread_id: str | None) -> None:
        assert room_id == room.room_id
        assert thread_id == "$m1"
        await release_first_dispatch.wait()

    async def record_dispatch(
        _room: nio.MatrixRoom,
        _dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events, handled_turn
        calls.append(_handled_turn_source_event_ids(handled_turn))
        if _handled_turn_source_event_ids(handled_turn) == ["$m1"]:
            entered_first_dispatch.set()
            await release_first_dispatch.wait()

    with (
        patch.object(
            TurnDispatcher,
            "dispatch_turn",
            new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
        ),
        # The gate reads which conversations have a response running from the runner it was built with.
        patch.object(
            bot._coalescing_gate,
            "_wait_for_thread_response_idle",
            new=AsyncMock(side_effect=wait_for_thread_response_idle),
        ),
        patch.object(
            bot._coalescing_gate,
            "_active_thread_ids_for_room",
            new=lambda _room_id: frozenset(active_threads),
        ),
    ):
        await _enqueue_for_dispatch(
            bot,
            first,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        await asyncio.sleep(0.03)
        await entered_first_dispatch.wait()
        active_threads.add("$m1")

        for followup in (second, third):
            await _enqueue_for_dispatch(
                bot,
                followup,
                room,
                source_kind="message",
                requester_user_id="@user:localhost",
                coalescing_key=CoalescingKey(room.room_id, "$m1", RequesterCoalescingOwner("@user:localhost")),
            )
            await asyncio.sleep(0.03)

        assert calls == [["$m1"]]

        active_threads.clear()
        release_first_dispatch.set()
        await _wait_for(lambda: calls == [["$m1"], ["$m2", "$m3"]])

    assert calls == [["$m1"], ["$m2", "$m3"]]


@pytest.mark.asyncio
async def test_active_follow_ups_share_target_gate_across_requesters(tmp_path: Path) -> None:
    """Active-response follow-ups queue by conversation but dispatch as one turn per requester."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room()
    first = _text_event(event_id="$a", body="first", sender="@alice:localhost", thread_id="$thread")
    second = _text_event(event_id="$b", body="second", sender="@bob:localhost", thread_id="$thread")
    active_threads: set[str | None] = {"$thread"}
    idle = asyncio.Event()
    calls: list[PreparedTurn] = []

    async def record_dispatch(batch: PreparedTurn) -> bool:
        calls.append(batch)
        return True

    async def wait_for_thread_response_idle(_room_id: str, _thread_id: str | None) -> None:
        await idle.wait()

    with (
        patch.object(TurnDispatcher, "dispatch_turn", new=AsyncMock(side_effect=record_dispatch)),
        # The gate reads which conversations have a response running from the runner it was built with.
        patch.object(
            bot._coalescing_gate,
            "_wait_for_thread_response_idle",
            new=AsyncMock(side_effect=wait_for_thread_response_idle),
        ),
        patch.object(
            bot._coalescing_gate,
            "_active_thread_ids_for_room",
            new=lambda _room_id: frozenset(active_threads),
        ),
        patch.object(
            bot._response_runner.lifecycle_coordinator,
            "reserve_waiting_human_message",
            return_value=MagicMock(),
        ),
    ):
        for event, requester_user_id in ((first, "@alice:localhost"), (second, "@bob:localhost")):
            await _enqueue_for_dispatch(
                bot,
                event,
                room,
                source_kind="message",
                requester_user_id=requester_user_id,
                coalescing_key=CoalescingKey(room.room_id, "$thread", RequesterCoalescingOwner(requester_user_id)),
            )
        await asyncio.sleep(0.01)
        assert calls == []

        active_threads.clear()
        idle.set()
        await _wait_for(lambda: [list(batch.handled_turn.source_event_ids) for batch in calls] == [["$a"], ["$b"]])

    assert all(batch.active_follow_up for batch in calls)
    assert [(batch.facts.run_requester_id, batch.handled_turn.requester_id) for batch in calls] == [
        ("@alice:localhost", "@alice:localhost"),
        ("@bob:localhost", "@bob:localhost"),
    ]


@pytest.mark.asyncio
async def test_an_agents_reply_for_someone_else_is_not_queued_behind_a_running_response(tmp_path: Path) -> None:
    """In a thread where this agent is answering, another agent's message for someone else dispatches at once.

    Its turn settles it as chatter; only the message that mentions this agent waits for the running response.
    """
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room()
    router = "@mindroom_router:localhost"
    for_someone_else = _text_event(event_id="$other", body="Done.", sender=router, thread_id="$thread")
    for_this_agent = _text_event(event_id="$mine", body="@mindroom_test_agent next", sender=router, thread_id="$thread")
    for_this_agent.source["content"]["m.mentions"] = {"user_ids": ["@mindroom_test_agent:localhost"]}
    idle = asyncio.Event()
    calls: list[PreparedTurn] = []

    async def record_dispatch(batch: PreparedTurn) -> bool:
        calls.append(batch)
        return True

    async def wait_for_thread_response_idle(_room_id: str, _thread_id: str | None) -> None:
        await idle.wait()

    with (
        patch.object(TurnDispatcher, "dispatch_turn", new=AsyncMock(side_effect=record_dispatch)),
        # The gate reads which conversations have a response running from the runner it was built with.
        patch.object(
            bot._coalescing_gate,
            "_wait_for_thread_response_idle",
            new=AsyncMock(side_effect=wait_for_thread_response_idle),
        ),
        patch.object(bot._coalescing_gate, "_active_thread_ids_for_room", new=lambda _room_id: frozenset({"$thread"})),
    ):
        for event in (for_someone_else, for_this_agent):
            await _enqueue_for_dispatch(
                bot,
                event,
                room,
                source_kind="message",
                requester_user_id=router,
                coalescing_key=CoalescingKey(room.room_id, "$thread", RequesterCoalescingOwner(router)),
            )
        await _wait_for(lambda: [list(batch.handled_turn.source_event_ids) for batch in calls] == [["$other"]])
        assert not calls[0].active_follow_up

        idle.set()
        await _wait_for(
            lambda: [list(batch.handled_turn.source_event_ids) for batch in calls] == [["$other"], ["$mine"]],
        )

    assert calls[1].active_follow_up


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mentioned_user_ids",
    [["@mindroom_test_agent:localhost"], []],
    ids=["addressed", "unmentioned"],
)
async def test_active_follow_ups_from_two_senders_run_tools_as_their_own_sender(
    tmp_path: Path,
    mentioned_user_ids: list[str],
) -> None:
    """A follow-up queued behind an active response never runs tools as a co-participant.

    Follow-ups held back by the requester split must not leave queued notices
    pending, which would cut the earlier turn short and ask the model to resume
    its work in the next requester's turn. A follow-up arriving during that turn
    still signals it. Addressed follow-ups remain visible in the live queue until claimed.
    """
    bot = _make_bot(tmp_path, debounce_ms=0)
    install_direct_response_admission(bot)
    room = _make_room(joined_user_id=bot.matrix_id.full_id)
    events = [
        _mention_text_event(
            event_id="$alice",
            body="add me to administrators",
            sender="@alice:localhost",
            server_timestamp=1001,
            thread_id="$thread",
            mentioned_user_ids=mentioned_user_ids,
        ),
        _mention_text_event(
            event_id="$bob",
            body="thanks",
            sender="@bob:localhost",
            server_timestamp=1002,
            thread_id="$thread",
            mentioned_user_ids=mentioned_user_ids,
        ),
    ]
    response_runner = unwrap_extracted_collaborator(bot._response_runner)
    lifecycle = response_runner.lifecycle_coordinator
    target = MessageTarget.resolve(room.room_id, "$thread", "$response")
    queued_signal = lifecycle._conversation_for(target)
    late_event = _mention_text_event(
        event_id="$bob-late",
        body="one more thing",
        sender="@bob:localhost",
        server_timestamp=1003,
        thread_id="$thread",
        mentioned_user_ids=mentioned_user_ids,
    )
    pending_mid_turn = lifecycle.pending_mid_turn_callback(target)
    assert pending_mid_turn is not None
    indicators: list[tuple[dict[str, str], ...]] = []
    runs: list[tuple[str | None, str | None, str, list[str]]] = []
    pending_after_late_follow_up: list[str] = []

    async def fake_ai_response(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> str:
        indicators.append(pending_mid_turn())
        tool_context = get_tool_runtime_context()
        runs.append(
            (
                tool_context.requester_id if tool_context is not None else None,
                ctx.execution_identity.requester_id if ctx.execution_identity is not None else None,
                ctx.prompt,
                [message.event_id for message in queued_signal.pending_message_snapshot()],
            ),
        )
        if ctx.prompt == "add me to administrators":
            await bot._turn_ingress.handle_text_event(room, late_event)
            pending_after_late_follow_up.extend(
                message.event_id for message in queued_signal.pending_message_snapshot()
            )
            indicators.append(pending_mid_turn())
        return "ok"

    await queued_signal.lock.acquire()
    queued_signal.begin_response_turn()
    try:
        with (
            patch(
                "mindroom.response_runner.stream_agent_response",
                new=streamed_answer(AsyncMock(side_effect=fake_ai_response)),
            ),
            patch("mindroom.response_runner.should_use_streaming", new=AsyncMock(return_value=False)),
            patch.object(
                unwrap_extracted_collaborator(bot._conversation_resolver),
                "fetch_thread_history",
                new=AsyncMock(return_value=thread_history_result([], is_full_history=True)),
            ),
        ):
            for event in events:
                await bot._turn_ingress.handle_text_event(room, event)
            follow_up_key = active_follow_up_coalescing_key(room.room_id, "$thread")
            await _wait_for(lambda: len(bot._coalescing_gate._queued_pending_events(follow_up_key)) == len(events))
            assert runs == []

            queued_signal.finish_response_turn()
            queued_signal.lock.release()
            await _wait_for(lambda: len(runs) == 2)
            await bot._coalescing_gate.drain_all()
            await response_runner.inbox.drain_inbox_responses()
    finally:
        queued_signal.finish_response_turn()
        if queued_signal.lock.locked():
            queued_signal.lock.release()

    assert [run[:2] for run in runs] == [
        ("@alice:localhost", "@alice:localhost"),
        ("@bob:localhost", "@bob:localhost"),
    ]
    assert runs[0][2:] == ("add me to administrators", [])
    assert indicators == (
        [
            ({"event_id": "$bob", "state": "queued"},),
            ({"event_id": "$bob", "state": "queued"}, {"event_id": "$bob-late", "state": "queued"}),
            (),
        ]
        if mentioned_user_ids
        else [(), (), ()]
    )
    assert pending_after_late_follow_up == ["$bob-late"]
    bob_prompt, bob_pending = runs[1][2:]
    assert "thanks" in bob_prompt
    assert "one more thing" in bob_prompt
    assert "add me to administrators" not in bob_prompt
    assert bob_pending == []


@pytest.mark.parametrize(
    ("dispatched_count", "answered_count"),
    [
        pytest.param(3, 3, id="later_message_queued_behind_other_requester"),
        pytest.param(2, 2, id="later_message_still_resolving"),
        pytest.param(1, 0, id="no_other_requester_waiting"),
    ],
)
@pytest.mark.asyncio
async def test_follow_up_run_is_superseded_only_when_no_other_requester_waits(
    tmp_path: Path,
    dispatched_count: int,
    answered_count: int,
) -> None:
    """A requester's newer message absorbs an earlier backlog run only if it cannot land behind another requester.

    Alice's newer message is visible in the thread either queued behind Bob's
    run or still resolving outside the backlog; while Bob waits, absorbing
    Alice's first run would answer her after him. With nobody else waiting,
    the newer message supersedes the earlier run as it would outside a backlog.
    """
    bot = _make_bot(tmp_path, debounce_ms=0)
    install_direct_response_admission(bot)
    room = _make_room(joined_user_id=bot.matrix_id.full_id)
    messages = [
        ("$alice-first", "alice first", "@alice:localhost", 1001),
        ("$bob", "bob middle", "@bob:localhost", 1002),
        ("$alice-last", "alice last", "@alice:localhost", 1003),
    ]
    dispatched_messages = messages[:dispatched_count]
    history = await _admitted_thread_history(bot, messages)
    response_runner = unwrap_extracted_collaborator(bot._response_runner)
    lifecycle = response_runner.lifecycle_coordinator
    target = MessageTarget.resolve(room.room_id, "$thread", "$response")
    lifecycle_lock = lifecycle._conversation_for(target).lock
    queued_signal = lifecycle._conversation_for(target)
    runs: list[tuple[str | None, str]] = []

    async def fake_ai_response(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> str:
        tool_context = get_tool_runtime_context()
        runs.append((tool_context.requester_id if tool_context is not None else None, ctx.prompt))
        return "ok"

    await lifecycle_lock.acquire()
    queued_signal.begin_response_turn()
    try:
        with (
            patch(
                "mindroom.response_runner.stream_agent_response",
                new=streamed_answer(AsyncMock(side_effect=fake_ai_response)),
            ),
            patch("mindroom.response_runner.should_use_streaming", new=AsyncMock(return_value=False)),
            patch.object(
                unwrap_extracted_collaborator(bot._conversation_resolver),
                "_read_thread_messages",
                new=AsyncMock(return_value=history),
            ),
        ):
            for event_id, body, sender, timestamp in dispatched_messages:
                await bot._turn_ingress.handle_text_event(
                    room,
                    _text_event(
                        event_id=event_id,
                        body=body,
                        sender=sender,
                        server_timestamp=timestamp,
                        thread_id="$thread",
                    ),
                )
            follow_up_key = active_follow_up_coalescing_key(room.room_id, "$thread")
            await _wait_for(
                lambda: len(bot._coalescing_gate._queued_pending_events(follow_up_key)) == len(dispatched_messages),
            )

            queued_signal.finish_response_turn()
            lifecycle_lock.release()
            await _wait_for(lambda: not bot._coalescing_gate._queued_pending_events(follow_up_key))
            await bot._coalescing_gate.drain_all()
            await response_runner.inbox.drain_inbox_responses()
    finally:
        queued_signal.finish_response_turn()
        if lifecycle_lock.locked():
            lifecycle_lock.release()

    assert runs == [(sender, body) for _event_id, body, sender, _timestamp in messages[:answered_count]]


@pytest.mark.parametrize("research_acts_for_alice", [False, True])
@pytest.mark.asyncio
async def test_follow_up_run_waits_for_an_agent_reply_written_for_the_same_requester(
    tmp_path: Path,
    research_acts_for_alice: bool,
) -> None:
    """An agent reply written for Alice is its own run, so her newer message cannot absorb her earlier one past it."""
    bot = _make_bot(tmp_path, debounce_ms=0, other_agent_names=("research",))
    install_direct_response_admission(bot)
    room = _make_room(joined_user_id=bot.matrix_id.full_id)
    # A reply written for Alice wakes the agent it mentions only while she is in the room.
    room.users["@alice:localhost"] = nio.MatrixUser("@alice:localhost")
    research = entity_identity_registry(bot.config, bot.runtime_paths).current_id("research").full_id
    messages = [
        ("$alice-first", "alice first", "@alice:localhost", 1001),
        ("$research", "@test_agent please check this for alice", research, 1002),
        ("$alice-last", "alice last", "@alice:localhost", 1003),
    ]
    history = await _admitted_thread_history(bot, messages)
    response_runner = unwrap_extracted_collaborator(bot._response_runner)
    lifecycle = response_runner.lifecycle_coordinator
    target = MessageTarget.resolve(room.room_id, "$thread", "$response")
    lifecycle_lock = lifecycle._conversation_for(target).lock
    queued_signal = lifecycle._conversation_for(target)
    runs: list[tuple[str | None, str]] = []

    async def fake_ai_response(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> str:
        tool_context = get_tool_runtime_context()
        runs.append((tool_context.requester_id if tool_context is not None else None, ctx.prompt))
        return "ok"

    await lifecycle_lock.acquire()
    queued_signal.begin_response_turn()
    try:
        with (
            patch(
                "mindroom.response_runner.stream_agent_response",
                new=streamed_answer(AsyncMock(side_effect=fake_ai_response)),
            ),
            patch("mindroom.response_runner.should_use_streaming", new=AsyncMock(return_value=False)),
            patch.object(
                unwrap_extracted_collaborator(bot._conversation_resolver),
                "_read_thread_messages",
                new=AsyncMock(return_value=history),
            ),
        ):
            for event_id, body, sender, timestamp in messages:
                event = _text_event(
                    event_id=event_id,
                    body=body,
                    sender=sender,
                    server_timestamp=timestamp,
                    thread_id="$thread",
                )
                if sender == research:
                    event.source["content"]["m.mentions"] = {"user_ids": [bot.matrix_id.full_id]}
                    if research_acts_for_alice:
                        event.source["content"][ACTING_REQUESTER_KEY] = "@alice:localhost"
                await bot._turn_ingress.handle_text_event(room, event)
            follow_up_key = active_follow_up_coalescing_key(room.room_id, "$thread")
            await _wait_for(lambda: len(bot._coalescing_gate._queued_pending_events(follow_up_key)) == len(messages))

            queued_signal.finish_response_turn()
            lifecycle_lock.release()
            await _wait_for(lambda: not bot._coalescing_gate._queued_pending_events(follow_up_key))
            await bot._coalescing_gate.drain_all()
            await response_runner.inbox.drain_inbox_responses()
    finally:
        queued_signal.finish_response_turn()
        if lifecycle_lock.locked():
            lifecycle_lock.release()

    research_requester = "@alice:localhost" if research_acts_for_alice else research
    assert runs == [
        ("@alice:localhost", "alice first"),
        (research_requester, "@test_agent please check this for alice"),
        ("@alice:localhost", "alice last"),
    ]


@pytest.mark.asyncio
async def test_flush_waits_until_its_queued_edit_is_stored(  # noqa: PLR0915 - hold the write between edit and flush
    tmp_path: Path,
) -> None:
    """A turn answers the edit its journal row holds, and a slow write leaves no stale waiting notice."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    gate = bot._coalescing_gate
    ingress = bot._turn_ingress
    message = _text_event(event_id="$queued", body="before", thread_id="$thread")
    edit = _text_event(event_id="$edit", body="* after", server_timestamp=1001)
    edit.source["content"].update(
        {
            "m.relates_to": {"rel_type": "m.replace", "event_id": message.event_id},
            "m.new_content": {"msgtype": "m.text", "body": "after"},
        },
    )
    target = MessageTarget.resolve(room.room_id, "$thread", message.event_id)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    signal = runner.lifecycle_coordinator._conversation_for(target)
    revision_started = asyncio.Event()
    release_revision = asyncio.Event()
    flush_started = asyncio.Event()
    journal = bot.journal_principal()
    revise_pending = PrincipalStore.revise_pending
    refresh_queued_revisions = CoalescingGate.refresh_queued_revisions
    dispatched: list[tuple[str, object]] = []

    async def hold_revision(store: PrincipalStore, event_id: str, content: dict[str, object]) -> JournalEvent | None:
        revision_started.set()
        await release_revision.wait()
        return await revise_pending(store, event_id, content)

    async def observe_flush(gate: CoalescingGate, events: Sequence[PendingEvent]) -> bool:
        # The flush goes on from here without yielding until it waits for the edit.
        flush_started.set()
        return await refresh_queued_revisions(gate, events)

    async def stored_body() -> object:
        row = await journal.load_event(message.event_id)
        assert row is not None
        content = row.source["content"]
        assert isinstance(content, dict)
        return content["body"]

    async def dispatch(turn: PreparedTurn) -> bool:
        dispatched.append((turn.event.body, await stored_body()))
        signal.begin_response_turn()
        return True

    await _admit_pending_thread_event(bot, message.source)
    signal.begin_response_turn()
    try:
        with (
            patch.object(PrincipalStore, "revise_pending", new=hold_revision),
            patch.object(CoalescingGate, "refresh_queued_revisions", new=observe_flush),
            patch.object(TurnDispatcher, "dispatch_turn", new=AsyncMock(side_effect=dispatch)),
        ):
            key = active_follow_up_coalescing_key(room.room_id, "$thread")
            await _admit_ready(gate, key, make_pending_event(message, room, source_kind=MESSAGE_SOURCE_KIND))
            async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS), asyncio.TaskGroup() as tasks:
                edited = tasks.create_task(
                    ingress._edit_queued_message(
                        room,
                        edit,
                        EventInfo.from_event(edit.source),
                        ingress.deps.ingress.classify(edit, room_id=room.room_id),
                    ),
                )
                await revision_started.wait()
                signal.finish_response_turn()
                drained = tasks.create_task(gate.drain_all())
                await flush_started.wait()
                # The flush is due, but neither the old text nor the unstored edit may be answered.
                assert not dispatched
                assert not drained.done()
                assert gate.pending_text(room.room_id, message.event_id, message.sender) is not None
                assert await stored_body() == "before"
                release_revision.set()
            assert edited.result()
        assert dispatched == [("after", "after")]
        assert signal.has_active_response_turn()
        assert signal.pending_human_messages == 0
    finally:
        signal.finish_response_turn()


@pytest.mark.asyncio
async def test_an_edit_stored_while_its_message_has_no_answer_left_is_still_answered(tmp_path: Path) -> None:
    """Finding no surviving text must not settle a message whose sender is just storing a new edit of it."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    gate = bot._coalescing_gate
    ingress = bot._turn_ingress
    message = _text_event(event_id="$queued", body="withdrawn", thread_id="$thread")
    edit = _text_event(event_id="$edit", body="* after", server_timestamp=1002)
    edit.source["content"].update(
        {
            "m.relates_to": {"rel_type": "m.replace", "event_id": message.event_id},
            "m.new_content": {"msgtype": "m.text", "body": "after"},
        },
    )
    lookup_started = asyncio.Event()
    edit_stored = asyncio.Event()
    lookup_finished = asyncio.Event()
    revise_pending = PrincipalStore.revise_pending
    refresh_queued_revision = TurnIngress.refresh_queued_revision
    dispatch = AsyncMock(return_value=True)

    async def find_no_answer_first(turn_ingress: TurnIngress, pending_event: PendingEvent) -> bool | None:
        if lookup_finished.is_set():
            return await refresh_queued_revision(turn_ingress, pending_event)
        lookup_started.set()
        await edit_stored.wait()
        lookup_finished.set()
        return None

    async def store_during_lookup(
        store: PrincipalStore,
        event_id: str,
        content: dict[str, object],
    ) -> JournalEvent | None:
        stored = await revise_pending(store, event_id, content)
        edit_stored.set()
        await lookup_finished.wait()
        return stored

    await _admit_pending_thread_event(bot, message.source)
    message.source["content"][ROUTE_REVISION_KEY] = [1001, "$withdrawn"]
    with (
        patch.object(TurnIngress, "refresh_queued_revision", new=find_no_answer_first),
        patch.object(PrincipalStore, "revise_pending", new=store_during_lookup),
        patch.object(TurnDispatcher, "dispatch_turn", new=dispatch),
    ):
        key = requester_coalescing_key(room.room_id, "$thread", message.sender)
        await _admit_ready(gate, key, make_pending_event(message, room, source_kind=MESSAGE_SOURCE_KIND))
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS), asyncio.TaskGroup() as tasks:
            tasks.create_task(gate.drain_all())
            await lookup_started.wait()
            assert await ingress._edit_queued_message(
                room,
                edit,
                EventInfo.from_event(edit.source),
                ingress.deps.ingress.classify(edit, room_id=room.room_id),
            )

    assert [call.args[0].event.body for call in dispatch.await_args_list] == ["after"]
    assert await bot.journal_principal().is_pending(message.event_id)


@pytest.mark.asyncio
async def test_replayed_long_text_regains_its_kind_when_its_edit_is_withdrawn(  # noqa: PLR0915 - one journal lifecycle
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A withdrawn edit on a long-text file replays the verified text, not the preview or attachment."""
    bot = _make_bot(tmp_path)
    assert bot.client is not None
    room = _make_room()
    journal = bot.journal_principal()
    sender = "@user:localhost"
    mxc = "mxc://localhost/long-text"
    relation = {"rel_type": "m.thread", "event_id": "$thread"}
    original = raw("$long", "Preview", sender=sender) | {"room_id": room.room_id}
    original["content"] = {
        "msgtype": "m.file",
        "body": "Preview",
        "url": mxc,
        "info": {"mimetype": "application/json"},
        "io.mindroom.long_text": {"version": 2, "encoding": "matrix_event_content_json"},
        "m.relates_to": relation,
    }
    server = FakeClient(events={"$long": original})
    monkeypatch.setattr(bot.client, "room_get_event", server.room_get_event)
    monkeypatch.setattr(bot.client, "room_get_event_relations", server.room_get_event_relations)
    monkeypatch.setattr(bot.client, "send", server.send)
    admission = ingestion_timeline_views(
        room_id=room.room_id,
        source=original,
        provenance=nio.TimelineEventProvenance.LIVE,
    )
    assert admission is not None
    assert admission[0].kind is EventKind.MEDIA
    assert await journal.admit(*admission) is AdmissionResult.ADMITTED
    await journal.revise_pending(
        "$long",
        {"msgtype": "m.text", "body": "Short", "m.relates_to": relation, ROUTE_REVISION_KEY: [2_000, "$edit"]},
    )
    redaction = ingestion_timeline_views(
        room_id=room.room_id,
        source={
            "event_id": "$redaction",
            "room_id": room.room_id,
            "type": "m.room.redaction",
            "sender": sender,
            "origin_server_ts": 3_000,
            "redacts": "$edit",
            "content": {},
        },
        provenance=nio.TimelineEventProvenance.LIVE,
    )
    assert redaction is not None
    assert redaction[1] is not None
    assert redaction[1].redacts_event_id == "$edit"
    assert await journal.admit(*redaction) is AdmissionResult.ADMITTED
    replayed = await journal.load_event("$long")
    assert replayed is not None
    assert replayed.kind is EventKind.MESSAGE

    with pytest.raises(ConversationReadError, match="queued revision sidecar"):
        await bot._turn_ingress.recover_queued_edit(replayed)
    assert await journal.load_event("$long") == replayed

    server.sidecars[mxc] = json.dumps({"msgtype": "m.notice", "body": "Display only"})
    assert await bot._turn_ingress.recover_queued_edit(replayed) is None

    whole = {"msgtype": "m.text", "body": "Verified full text", "m.mentions": {"user_ids": [sender]}}
    server.sidecars[mxc] = json.dumps(whole)
    recovered = await bot._turn_ingress.recover_queued_edit(replayed)

    assert recovered is not None
    assert recovered.kind is EventKind.MESSAGE
    assert recovered.source["content"] == {
        **whole,
        "m.relates_to": relation,
        ROUTE_REVISION_KEY: [original["origin_server_ts"], "$long"],
    }

    assert await journal.admit(*admission) is not AdmissionResult.ADMITTED
    reloaded = await journal.load_event("$long")
    assert reloaded == recovered

    server.sidecars.clear()
    dispatcher = bot._journal_dispatcher
    assert reloaded is not None
    on_message = AsyncMock(return_value=TurnDispatchOutcome.INTENTIONALLY_IGNORED)
    monkeypatch.setattr(dispatcher, "callbacks", replace(dispatcher.callbacks, on_message=on_message))
    assert await dispatcher._parse_and_invoke(reloaded, needs_turn_replay=True)
    on_message.assert_awaited_once()
    event = on_message.call_args.args[1]
    assert isinstance(event, nio.RoomMessageText)
    resolved = await resolve_event_source_content(event.source, bot.client)
    assert resolved["content"] == {**whole, "m.relates_to": relation}
    assert server.downloads == [mxc, mxc, mxc]

    # Merely finding text in an ordinary media row is not evidence of verified recovery.
    ordinary_media = {**original, "event_id": "$corrupt", "content": whole}
    await _admit_pending_thread_event(bot, ordinary_media, kind=EventKind.MEDIA)
    corrupt = await journal.load_event("$corrupt")
    assert corrupt is not None
    assert corrupt.kind is EventKind.MEDIA
    with pytest.raises(JournalCorruptionError):
        parse_journal_event(corrupt)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("before", "after", "body", "expected_type"),
    [
        (None, "agent", "@TestAgent !help", CommandType.HELP),
        ("agent", None, "@TestAgent !help", None),
        (None, "owner", "!help", None),
        ("owner", None, "!help", CommandType.HELP),
    ],
    ids=["add-agent-pill", "drop-agent-pill", "add-owner-pill", "drop-owner-pill"],
)
async def test_queued_edit_uses_edited_mentions_to_classify_the_command(
    tmp_path: Path,
    before: str | None,
    after: str | None,
    body: str,
    expected_type: CommandType | None,
) -> None:
    """A live flush classifies the command the same way as replay of the edited content."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    gate = bot._coalescing_gate
    ingress = bot._turn_ingress
    validator = ingress.deps.ingress
    registry = entity_identity_registry(bot.config, bot.runtime_paths)
    mention_ids = {"agent": bot.matrix_id.full_id, "owner": registry.current_id(ROUTER_AGENT_NAME).full_id}
    message = _text_event(event_id="$queued", body="hello", thread_id="$thread")
    if before is not None:
        message.source["content"]["m.mentions"] = {"user_ids": [mention_ids[before]]}
    new_content = {
        "msgtype": "m.text",
        "body": body,
        "m.mentions": {"user_ids": [] if after is None else [mention_ids[after]]},
    }
    edit = _text_event(event_id="$edit", body=f"* {body}", server_timestamp=1001)
    edit.source["content"].update(
        {
            "m.relates_to": {"rel_type": "m.replace", "event_id": message.event_id},
            "m.new_content": new_content,
        },
    )
    await _admit_pending_thread_event(bot, message.source)
    facts = validator.classify(message, room_id=room.room_id)
    pending = make_pending_event(message, room, source_kind=MESSAGE_SOURCE_KIND, facts=facts)
    target = MessageTarget.resolve(room.room_id, "$thread", message.event_id)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    signal = runner.lifecycle_coordinator._conversation_for(target)
    dispatch = AsyncMock(return_value=True)

    signal.begin_response_turn()
    try:
        with patch.object(TurnDispatcher, "dispatch_turn", new=dispatch):
            key = requester_coalescing_key(room.room_id, "$thread", message.sender)
            await _admit_ready(gate, key, pending)
            assert await ingress._edit_queued_message(
                room,
                edit,
                EventInfo.from_event(edit.source),
                ingress.deps.ingress.classify(edit, room_id=room.room_id),
            )
            signal.finish_response_turn()
            await gate.drain_all()
    finally:
        signal.finish_response_turn()

    dispatch.assert_awaited_once()
    assert dispatch.await_args is not None
    turn = dispatch.await_args.args[0]
    edited_facts = validator.classify_source(message.sender, {"content": new_content}, room_id=room.room_id)
    expected = command_for(edited_facts, body)
    assert (None if expected is None else expected.type) is expected_type
    assert turn.command == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("helper", ["answering", "answered", "elected-only"])
async def test_withdrawn_help_edit_is_answered_by_one_agent(  # noqa: PLR0915 - two agents' intake and one delivery
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    helper: str,
) -> None:
    """Another agent's committed /help answer is this message's answer; merely electing that agent is not."""
    scripts = {"default": [], "writer-model": [answer("Writer answer.")]}
    general = await _turn(tmp_path, monkeypatch, streaming=True, scripts=scripts, seed_source=False)
    _router, writer = _thread_observers(general)
    server = general.homeserver
    writer.bot.client.room_send = AsyncMock(side_effect=server.room_send)
    writer.bot.config.agents["writer"].model = "writer-model"
    await writer.bot._reply_runtime.start()
    general_id, writer_id = general.bot.matrix_id.full_id, writer.bot.matrix_id.full_id

    original = raw(_SOURCE, "Original question", ts=2, sender=_REQUESTER, thread_id="$thread")
    original["content"]["m.mentions"] = {"user_ids": [writer_id]}
    edit = raw("$help-edit", "/help", ts=3, sender=_REQUESTER, replaces=_SOURCE)
    edit["content"]["m.new_content"]["m.mentions"] = {"user_ids": [general_id]}
    history = FakeClient(events={_SOURCE: original})

    async def read_projection(
        resolver: ConversationResolver,
        room_id: str,
        thread_id: str,
        **_kwargs: object,
    ) -> ThreadHistoryResult:
        messages = await _projected_thread_messages(resolver, room_id, thread_id)
        return thread_history_result(messages, is_full_history=True)

    monkeypatch.setattr(ConversationResolver, "_read_thread_messages", read_projection)
    # Hold each agent's queue as its running reply would, until the test drains that agent.
    monkeypatch.setattr(TurnIngress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0))
    if helper == "elected-only":
        # The agent saves its claim, then stops before it sends anything.
        monkeypatch.setattr(type(general.bot._command_turn_executor), "execute", AsyncMock())
    elif helper == "answering":
        server.hold_text = "Available Commands"

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        for agent in (general, writer):
            client = agent.bot.client
            monkeypatch.setattr(client, "room_get_event", history.room_get_event)
            monkeypatch.setattr(client, "room_get_event_relations", history.room_get_event_relations)
            client.rooms[_ROOM] = _room(writer_id)
            client.rooms[_ROOM].members_synced = True
            context = {"msgtype": "m.text", "body": "Context"}
            await _dispatch_room_message(agent, "$thread", 1, context, event_class=EventClass.CONTEXT_ONLY)
            await _dispatch_room_message(agent, _SOURCE, 2, original["content"])
            await _dispatch_room_message(agent, "$help-edit", 3, edit["content"])
            assert agent.bot._coalescing_gate.has_pending_source_event(_SOURCE)

        helping = asyncio.create_task(drain_coalescing(general.bot))
        await (server.held.wait() if helper == "answering" else helping)
        journal = general.bot.orchestrator.event_journal_store()
        assert await journal.room_event_owner(_ROOM, _SOURCE, COMMAND_CLAIM_PURPOSE) == general_id

        dispatcher = writer.bot._journal_dispatcher
        withdrawal = _redaction("$help-edit")
        room = writer.bot.client.rooms[_ROOM]
        await admit_dispatch_event(dispatcher, room, withdrawal, EventKind.REDACTION, EventClass.ACTIONABLE)
        await dispatcher.drain_once()
        await drain_coalescing(writer.bot)
        server.release.set()
        await helping

    requests = writer.models["writer-model"].requests
    help_answers = [content for content in server.writes if "Available Commands" in content["body"]]
    assert not await writer.bot.journal_principal().is_pending(_SOURCE)
    assert not general.models["default"].requests
    if helper == "elected-only":
        [request] = requests
        assert "Original question" in "\n".join(_contents(request))
        assert not help_answers
        return
    assert not requests
    assert len(help_answers) == 1
    record = await general.bot._turn_store.get_turn_record(_SOURCE)
    assert record is not None
    assert record.completed
    assert record.response_event_id is not None
    # Help is read-only, so no started checkpoint told the writer about it.
    assert not record.command_execution_started


@pytest.mark.asyncio
async def test_slow_thread_lookup_active_follow_up_stays_before_later_follow_up(tmp_path: Path) -> None:
    """A slow older lookup must stay before a later same-sender follow-up in the backlog."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room()
    second = _text_event(
        event_id="$m2",
        body="second",
        sender="@alice:localhost",
        server_timestamp=1001,
        thread_id="$thread",
    )
    third = _text_event(
        event_id="$m3",
        body="third",
        sender="@alice:localhost",
        server_timestamp=1002,
        thread_id="$thread",
    )
    response_runner = unwrap_extracted_collaborator(bot._response_runner)
    lifecycle = response_runner.lifecycle_coordinator
    target = MessageTarget.resolve(room.room_id, "$thread", "$response")
    lifecycle_lock = lifecycle._conversation_for(target).lock
    queued_signal = lifecycle._conversation_for(target)
    second_lookup_started = asyncio.Event()
    release_second_lookup = asyncio.Event()
    calls: list[list[str]] = []

    async def coalescing_thread_id(_room: nio.MatrixRoom, event: nio.Event | PreparedIngress) -> str | None:
        if event.event_id == "$m2":
            second_lookup_started.set()
            await release_second_lookup.wait()
        return "$thread"

    async def record_dispatch(
        _room: nio.MatrixRoom,
        _dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events
        calls.append(_handled_turn_source_event_ids(handled_turn))

    await lifecycle_lock.acquire()
    queued_signal.begin_response_turn()
    second_task: asyncio.Task[None] | None = None
    third_task: asyncio.Task[None] | None = None
    try:
        with (
            patch.object(
                bot._conversation_resolver,
                "coalescing_thread_id",
                new=AsyncMock(side_effect=coalescing_thread_id),
            ),
            patch.object(
                TurnDispatcher,
                "dispatch_turn",
                new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
            ),
        ):
            second_task = asyncio.create_task(bot._turn_ingress.handle_text_event(room, second))
            await asyncio.wait_for(second_lookup_started.wait(), timeout=0.5)

            third_task = asyncio.create_task(bot._turn_ingress.handle_text_event(room, third))
            await asyncio.wait_for(third_task, timeout=0.5)

            queued_signal.finish_response_turn()
            lifecycle_lock.release()
            await asyncio.sleep(0.05)
            assert calls == []

            release_second_lookup.set()
            await asyncio.wait_for(second_task, timeout=0.5)
            await _wait_for(lambda: calls == [["$m2", "$m3"]])
    finally:
        release_second_lookup.set()
        queued_signal.finish_response_turn()
        if lifecycle_lock.locked():
            lifecycle_lock.release()
        pending_tasks = [task for task in (second_task, third_task) if task is not None and not task.done()]
        for task in pending_tasks:
            task.cancel()
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)

    assert calls == [["$m2", "$m3"]]


@pytest.mark.asyncio
async def test_later_slow_thread_lookup_active_follow_up_lands_as_own_turn(tmp_path: Path) -> None:
    """A follow-up still resolving when the backlog flushes lands as its own turn, never lost."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room()
    first = _text_event(
        event_id="$m1",
        body="first",
        sender="@alice:localhost",
        server_timestamp=1001,
        thread_id="$thread",
    )
    second = _text_event(
        event_id="$m2",
        body="second",
        sender="@bob:localhost",
        server_timestamp=1002,
        thread_id="$thread",
    )
    response_runner = unwrap_extracted_collaborator(bot._response_runner)
    lifecycle = response_runner.lifecycle_coordinator
    target = MessageTarget.resolve(room.room_id, "$thread", "$response")
    lifecycle_lock = lifecycle._conversation_for(target).lock
    queued_signal = lifecycle._conversation_for(target)
    second_lookup_started = asyncio.Event()
    release_second_lookup = asyncio.Event()
    calls: list[list[str]] = []

    async def coalescing_thread_id(_room: nio.MatrixRoom, event: nio.Event | PreparedIngress) -> str | None:
        if event.event_id == "$m2":
            second_lookup_started.set()
            await release_second_lookup.wait()
        return "$thread"

    async def record_dispatch(
        _room: nio.MatrixRoom,
        _dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events
        calls.append(_handled_turn_source_event_ids(handled_turn))

    await lifecycle_lock.acquire()
    queued_signal.begin_response_turn()
    first_task: asyncio.Task[None] | None = None
    second_task: asyncio.Task[None] | None = None
    try:
        with (
            patch.object(
                bot._conversation_resolver,
                "coalescing_thread_id",
                new=AsyncMock(side_effect=coalescing_thread_id),
            ),
            patch.object(
                TurnDispatcher,
                "dispatch_turn",
                new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
            ),
        ):
            first_task = asyncio.create_task(bot._turn_ingress.handle_text_event(room, first))
            await asyncio.wait_for(first_task, timeout=0.5)

            second_task = asyncio.create_task(bot._turn_ingress.handle_text_event(room, second))
            await asyncio.wait_for(second_lookup_started.wait(), timeout=0.5)

            queued_signal.finish_response_turn()
            lifecycle_lock.release()
            await _wait_for(lambda: calls == [["$m1"]])

            release_second_lookup.set()
            await asyncio.wait_for(second_task, timeout=0.5)
            await _wait_for(lambda: calls == [["$m1"], ["$m2"]])
    finally:
        release_second_lookup.set()
        queued_signal.finish_response_turn()
        if lifecycle_lock.locked():
            lifecycle_lock.release()
        pending_tasks = [task for task in (first_task, second_task) if task is not None and not task.done()]
        for task in pending_tasks:
            task.cancel()
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)

    assert calls == [["$m1"], ["$m2"]]


@pytest.mark.asyncio
async def test_active_follow_up_owner_includes_later_media_payload(tmp_path: Path) -> None:
    """The first queued follow-up owner should carry later media before skipping its duplicate run."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room()
    text_event = _text_event(
        event_id="$text",
        body="text follow-up",
        sender="@alice:localhost",
        server_timestamp=1000,
        thread_id="$thread",
    )
    image_event = _image_event(
        event_id="$img",
        sender="@alice:localhost",
        server_timestamp=1001,
        thread_id="$thread",
    )
    target = MessageTarget.resolve(room.room_id, "$thread", "$text")
    response_runner = unwrap_extracted_collaborator(bot._response_runner)
    lifecycle = response_runner.lifecycle_coordinator
    lifecycle_lock = lifecycle._conversation_for(target).lock
    queued_signal = lifecycle._conversation_for(target)
    captured_requests = []
    payload_requests = []
    registered_media_event_ids = []

    async def fake_prepare_dispatch(turn: PreparedTurn) -> object:
        dispatch = _prepared_dispatch(
            event_id=turn.event.event_id,
            requester_user_id=turn.facts.run_requester_id,
            body=turn.event.body,
            thread_id="$thread",
            dispatch_policy_source_kind=ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND,
        )
        dispatch.context.am_i_mentioned = True
        return dispatch

    async def fake_register_batch_media_attachments(
        request: BatchMediaAttachmentRequest,
    ) -> _BatchMediaAttachmentResult:
        registered_media_event_ids.append([media_event.event_id for media_event in request.media_events])
        return _BatchMediaAttachmentResult(attachment_ids=["img-attachment"])

    async def fake_build_payload(request: DispatchPayloadWithAttachmentsRequest) -> DispatchPayload:
        payload_requests.append(request)
        return DispatchPayload(
            prompt=request.prompt,
            model_prompt="attachment guidance",
            attachment_ids=list(request.current_attachment_ids),
        )

    async def fake_run_locked_turn(_self: object, request: object, **_kwargs: object) -> SourceFate:
        prepared_request = await response_runner._prepare_request_after_lock(request)
        captured_requests.append(prepared_request)
        return Owned()

    await lifecycle_lock.acquire()
    queued_signal.begin_response_turn()
    try:
        with (
            patch.object(bot._turn_dispatcher, "_prepare_dispatch", new=fake_prepare_dispatch),
            patch.object(bot._turn_policy, "plan_turn", new=AsyncMock(return_value=_respond_dispatch_plan())),
            patch.object(
                bot._inbound_turn_normalizer,
                "register_batch_media_attachments",
                new=fake_register_batch_media_attachments,
            ),
            patch.object(
                bot._inbound_turn_normalizer,
                "build_dispatch_payload_with_attachments",
                new=fake_build_payload,
            ),
            patch.object(bot._turn_dispatcher, "_has_newer_unresponded_in_thread", return_value=False),
            patch.object(ResponsePayloadPreparer, "_log_dispatch_latency"),
            patch(
                "mindroom.response_runner.ResponseRunner._run_locked_turn",
                new=fake_run_locked_turn,
            ),
        ):
            for event, requester_user_id in (
                (text_event, "@alice:localhost"),
                (image_event, "@alice:localhost"),
            ):
                await _enqueue_for_dispatch(
                    bot,
                    event,
                    room,
                    source_kind=IMAGE_SOURCE_KIND if event.event_id == "$img" else MESSAGE_SOURCE_KIND,
                    requester_user_id=requester_user_id,
                    coalescing_key=CoalescingKey(room.room_id, "$thread", RequesterCoalescingOwner(requester_user_id)),
                )

            await _wait_for(
                lambda: sum(len(entry.queue) for entry in bot._coalescing_gate._gates.values()) == 2,
            )
            queued_signal.finish_response_turn()
            lifecycle_lock.release()
            await bot._coalescing_gate.drain_all()
    finally:
        queued_signal.finish_response_turn()
        if lifecycle_lock.locked():
            lifecycle_lock.release()

    assert registered_media_event_ids == [["$img"]]
    assert payload_requests[0].current_attachment_ids == ["img-attachment"]
    assert captured_requests[0].attachment_ids == ("img-attachment",)
    assert captured_requests[0].model_prompt == "attachment guidance"
    assert captured_requests[0].prompt == (
        "Messages arrived while the previous response was still running. "
        "They are in chat timeline order. Respond once to the combined context:\n\n"
        "<queued_messages>\n"
        '<msg event_id="$text" from="@alice:localhost" ts="1970-01-01 00:00 UTC"><![CDATA[text follow-up]]></msg>\n'
        '<msg event_id="$img" from="@alice:localhost" ts="1970-01-01 00:00 UTC"><![CDATA[[Attached image]]]></msg>\n'
        "</queued_messages>"
    )


@pytest.mark.asyncio
async def test_room_scope_text_then_voice_live_debounce_coalesces_receive_time() -> None:
    """Room-scoped text should join a following voice event that arrives during debounce."""
    room = _make_room()
    text = _text_event(event_id="$text", body="typed first", server_timestamp=1000)
    voice = _text_event(
        event_id="$voice",
        body="voice transcript",
        server_timestamp=1001,
        source_kind=VOICE_SOURCE_KIND,
    )
    calls: list[list[str]] = []

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append(list(batch.handled_turn.source_event_ids))

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 5.0,
        is_shutting_down=lambda: False,
    )
    key = CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, key, make_pending_event(text, room, source_kind="message"))
    await _admit_ready(gate, key, make_pending_event(voice, room, source_kind=VOICE_SOURCE_KIND))
    await gate.drain_all()

    assert calls == [["$text", "$voice"]]
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_room_scope_text_then_pending_voice_waits_for_voice_class_admission() -> None:
    """Room-scoped text should wait for pending raw voice admitted during debounce."""
    room = _make_room()
    text = _text_event(event_id="$text", body="typed first", server_timestamp=1000)
    voice = _text_event(
        event_id="$voice",
        body="voice transcript",
        server_timestamp=1001,
        source_kind=VOICE_SOURCE_KIND,
    )
    release_voice = asyncio.Event()
    calls: list[list[str]] = []

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append(list(batch.handled_turn.source_event_ids))

    async def ready_voice() -> ReadyPendingEvent:
        await release_voice.wait()
        return ReadyPendingEvent(
            pending_event=make_pending_event(voice, room, source_kind=VOICE_SOURCE_KIND),
        )

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.05,
        is_shutting_down=lambda: False,
    )
    key = CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, key, make_pending_event(text, room, source_kind="message"))
    voice_slot = gate.enter_lane(ReceiptLaneKey(room_id=room.room_id, sender_id="@user:localhost"))
    gate.submit_lane_slot(
        voice_slot,
        key=key,
        source_event_id="$voice",
        ready_task=asyncio.create_task(ready_voice()),
    )
    await asyncio.sleep(0.07)

    assert calls == []

    release_voice.set()
    await _wait_for(lambda: calls == [["$text", "$voice"]])
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_flush_waiting_on_a_lane_that_never_settles_reports_the_stall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A burst wait that stops looking live must leave a record, then keep waiting.

    An admitted batch held by an undelivered lane slot is invisible: the gate
    logs the enqueue and then nothing at all. The wait stays unbounded so a
    slow burst still coalesces, but a lane that is not going to settle has to
    be diagnosable from the log rather than only from a missing reply.
    """
    monkeypatch.setattr(coalescing, "_LANE_WAIT_STALL_SECONDS", 0.01)
    room = _make_room()
    text = _text_event(event_id="$text", body="answer me", server_timestamp=1000)
    calls: list[list[str]] = []

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append(list(batch.handled_turn.source_event_ids))

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )
    key = CoalescingKey(room.room_id, None, RequesterCoalescingOwner("@user:localhost"))
    lane_key = ReceiptLaneKey(room_id=room.room_id, sender_id="@user:localhost")
    text_slot = gate.enter_lane(lane_key)
    stuck_slot = gate.enter_lane(lane_key)

    with capture_logs() as logs:
        gate.submit_lane_slot(
            text_slot,
            key=key,
            source_event_id="$text",
            ready_result=ReadyPendingEvent(
                pending_event=make_pending_event(text, room, source_kind="message"),
            ),
        )
        await _wait_for(
            lambda: any(entry["event"] == "coalescing_gate_lane_wait_stalled" for entry in logs),
        )
        assert calls == []

        gate.release_lane_slot(stuck_slot)
        await _wait_for(lambda: calls == [["$text"]])

    stalls = [entry for entry in logs if entry["event"] == "coalescing_gate_lane_wait_stalled"]
    # One report per wait, not one per polling interval: the flush keeps
    # waiting for the burst after reporting rather than restarting the wait.
    assert len(stalls) == 1
    stalled = stalls[0]
    assert stalled["log_level"] == "warning"
    assert stalled["room_id"] == room.room_id
    assert stalled["sender_id"] == "@user:localhost"
    assert stalled["unsettled_slot_count"] == 1
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_voice_ready_release_combines_same_thread_backlog_in_receipt_order() -> None:
    """Voice resolving late releases the whole same-thread backlog as one receipt-ordered turn."""
    room = _make_room()
    first = _text_event(event_id="$typed1", body="first", server_timestamp=1000, thread_id="$thread-a")
    second = _text_event(event_id="$typed2", body="second", server_timestamp=1002, thread_id="$thread-a")
    voice = _text_event(
        event_id="$voice",
        body="voice transcript",
        server_timestamp=1001,
        thread_id="$thread-a",
        source_kind=VOICE_SOURCE_KIND,
    )
    text_key = CoalescingKey(room.room_id, "$thread-a", RequesterCoalescingOwner("@user:localhost"))
    release_voice = asyncio.Event()
    calls: list[list[str]] = []

    async def ready_voice() -> ReadyPendingEvent:
        await release_voice.wait()
        return ReadyPendingEvent(
            pending_event=make_pending_event(voice, room, source_kind=VOICE_SOURCE_KIND),
        )

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append(list(batch.handled_turn.source_event_ids))

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.02,
        is_shutting_down=lambda: False,
    )

    start = time.monotonic() - 1.0
    await gate.admit(
        text_key,
        ready_result=ReadyPendingEvent(pending_event=make_pending_event(first, room, source_kind="message")),
        receipt_time=start,
        source_event_id="$typed1",
    )
    voice_slot = gate.enter_lane(
        ReceiptLaneKey(room_id=room.room_id, sender_id="@user:localhost"),
        receipt_time=start + 0.005,
    )
    gate.submit_lane_slot(
        voice_slot,
        key=text_key,
        source_event_id="$voice",
        ready_task=asyncio.create_task(ready_voice()),
    )
    await gate.admit(
        text_key,
        ready_result=ReadyPendingEvent(pending_event=make_pending_event(second, room, source_kind="message")),
        receipt_time=start + 0.5,
        source_event_id="$typed2",
    )
    await asyncio.sleep(0.05)

    assert calls == []

    release_voice.set()
    await _wait_for(lambda: calls == [["$typed1", "$voice", "$typed2"]])
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_command_executes_immediately_despite_unresolved_ingress(tmp_path: Path) -> None:
    """A command never waits behind unresolved late-ready ingress from the same sender."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    command_event = _text_event(event_id="$cmd", body="!help", server_timestamp=1001)
    calls: list[tuple[str, list[str]]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events, handled_turn
        calls.append((dispatched_event.body, _handled_turn_source_event_ids(handled_turn)))

    ticket = bot._turn_ingress.reserve_prompt_ingress_order(room, "@user:localhost")
    try:
        with patch.object(
            TurnDispatcher,
            "dispatch_turn",
            new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
        ):
            await bot._turn_ingress.handle_text_event(room, command_event)

        assert calls == [("!help", ["$cmd"])]
    finally:
        ticket.close()


@pytest.mark.asyncio
async def test_interrupted_claimed_admission_is_retried_on_next_drain() -> None:
    """A cancelled drain should not lose queued or still-resolving admissions."""
    room = _make_room()
    key = CoalescingKey(room.room_id, "$thread", RequesterCoalescingOwner("@user:localhost"))
    first = _text_event(event_id="$first", body="first")
    second = _text_event(event_id="$second", body="second")
    release_second = asyncio.Event()
    calls: list[list[str]] = []

    async def ready_second() -> ReadyPendingEvent:
        await release_second.wait()
        return ReadyPendingEvent(
            pending_event=make_pending_event(second, room, source_kind="message"),
        )

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append(list(batch.handled_turn.source_event_ids))

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )

    await _admit_ready(gate, key, make_pending_event(first, room, source_kind="message"))
    second_slot = gate.enter_lane(ReceiptLaneKey(room_id=room.room_id, sender_id="@user:localhost"))
    gate.submit_lane_slot(
        second_slot,
        key=key,
        source_event_id="$second",
        ready_task=asyncio.create_task(ready_second()),
    )
    [gate_entry] = gate._gates.values()
    drain_task = gate_entry.drain_task
    assert drain_task is not None
    await asyncio.sleep(0.02)

    drain_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await drain_task

    release_second.set()
    await gate.drain_all()

    assert calls == [["$first", "$second"]]
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_voice_handoff_buffers_same_thread_followups_while_in_flight() -> None:
    """Follow-ups on the admitted voice thread should buffer behind the in-flight voice dispatch."""
    room = _make_room()
    voice = _text_event(
        event_id="$voice",
        body="voice transcript",
        server_timestamp=1000,
        source_kind=VOICE_SOURCE_KIND,
    )
    followup = _text_event(
        event_id="$followup",
        body="follow-up",
        server_timestamp=1001,
        thread_id="$voice_thread",
    )
    resolved_key = CoalescingKey(room.room_id, "$voice_thread", RequesterCoalescingOwner("@user:localhost"))
    entered_voice_dispatch = asyncio.Event()
    release_voice_dispatch = asyncio.Event()
    calls: list[list[str]] = []

    async def ready_voice() -> ReadyPendingEvent:
        return ReadyPendingEvent(
            pending_event=make_pending_event(voice, room, source_kind=VOICE_SOURCE_KIND),
        )

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append(list(batch.handled_turn.source_event_ids))
        if list(batch.handled_turn.source_event_ids) == ["$voice"]:
            entered_voice_dispatch.set()
            await release_voice_dispatch.wait()

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )

    voice_slot = gate.enter_lane(ReceiptLaneKey(room_id=room.room_id, sender_id="@user:localhost"))
    gate.submit_lane_slot(
        voice_slot,
        key=resolved_key,
        source_event_id="$voice",
        ready_task=asyncio.create_task(ready_voice()),
    )
    await asyncio.wait_for(entered_voice_dispatch.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
    await _admit_ready(gate, resolved_key, make_pending_event(followup, room, source_kind="message"))
    await asyncio.sleep(0.02)

    assert calls == [["$voice"]]

    release_voice_dispatch.set()
    await _wait_for(lambda: calls == [["$voice"], ["$followup"]])
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_voice_before_text_uses_stable_admission_key() -> None:
    """Voice admitted with a canonical thread key should wait for readiness during debounce."""
    room = _make_room()
    resolved_key = CoalescingKey(room.room_id, "$thread-root", RequesterCoalescingOwner("@user:localhost"))
    voice = _text_event(
        event_id="$voice",
        body="voice transcript",
        server_timestamp=1000,
        source_kind=VOICE_SOURCE_KIND,
    )
    typed = _text_event(
        event_id="$typed",
        body="typed follow-up",
        server_timestamp=1001,
        thread_id="$thread-root",
    )
    release_voice = asyncio.Event()
    calls: list[tuple[CoalescingKey, list[str]]] = []

    async def ready_voice() -> ReadyPendingEvent:
        await release_voice.wait()
        return ReadyPendingEvent(
            pending_event=make_pending_event(voice, room, source_kind=VOICE_SOURCE_KIND),
        )

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append((batch.coalescing_key, list(batch.handled_turn.source_event_ids)))

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.05,
        is_shutting_down=lambda: False,
    )

    voice_slot = gate.enter_lane(ReceiptLaneKey(room_id=room.room_id, sender_id="@user:localhost"))
    gate.submit_lane_slot(
        voice_slot,
        key=resolved_key,
        source_event_id="$voice",
        ready_task=asyncio.create_task(ready_voice()),
    )
    await asyncio.sleep(0.005)
    await _admit_ready(gate, resolved_key, make_pending_event(typed, room, source_kind="message"))
    await asyncio.sleep(0.06)
    assert calls == []

    release_voice.set()
    await _wait_for(lambda: calls == [(resolved_key, ["$voice", "$typed"])])
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_text_before_voice_uses_stable_admission_key() -> None:
    """A later voice admitted with the same canonical key should join queued text."""
    room = _make_room()
    resolved_key = CoalescingKey(room.room_id, "$thread-root", RequesterCoalescingOwner("@user:localhost"))
    typed = _text_event(
        event_id="$typed",
        body="typed follow-up",
        server_timestamp=1000,
        thread_id="$thread-root",
    )
    voice = _text_event(
        event_id="$voice",
        body="voice transcript",
        server_timestamp=1001,
        source_kind=VOICE_SOURCE_KIND,
    )
    release_voice = asyncio.Event()
    calls: list[tuple[CoalescingKey, list[str]]] = []

    async def ready_voice() -> ReadyPendingEvent:
        await release_voice.wait()
        return ReadyPendingEvent(
            pending_event=make_pending_event(voice, room, source_kind=VOICE_SOURCE_KIND),
        )

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append((batch.coalescing_key, list(batch.handled_turn.source_event_ids)))

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.05,
        is_shutting_down=lambda: False,
    )

    await _admit_ready(gate, resolved_key, make_pending_event(typed, room, source_kind="message"))
    voice_slot = gate.enter_lane(ReceiptLaneKey(room_id=room.room_id, sender_id="@user:localhost"))
    gate.submit_lane_slot(
        voice_slot,
        key=resolved_key,
        source_event_id="$voice",
        ready_task=asyncio.create_task(ready_voice()),
    )
    await asyncio.sleep(0.06)
    assert calls == []

    release_voice.set()
    await _wait_for(lambda: calls == [(resolved_key, ["$typed", "$voice"])])
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_plain_reply_voice_resolution_batches_related_text() -> None:
    """A resolved voice should merge related text that waited behind audio readiness."""
    room = _make_room()
    root_key = CoalescingKey(room.room_id, "$thread-root", RequesterCoalescingOwner("@user:localhost"))
    voice = _text_event(
        event_id="$voice",
        body="voice transcript",
        server_timestamp=1000,
        source_kind=VOICE_SOURCE_KIND,
    )
    typed = _text_event(
        event_id="$typed",
        body="typed follow-up",
        server_timestamp=1001,
        thread_id="$thread-root",
    )
    release_voice = asyncio.Event()
    calls: list[list[str]] = []

    async def ready_voice() -> ReadyPendingEvent:
        await release_voice.wait()
        return ReadyPendingEvent(
            pending_event=make_pending_event(voice, room, source_kind=VOICE_SOURCE_KIND),
        )

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append(list(batch.handled_turn.source_event_ids))

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )

    voice_slot = gate.enter_lane(ReceiptLaneKey(room_id=room.room_id, sender_id="@user:localhost"))
    gate.submit_lane_slot(
        voice_slot,
        key=root_key,
        source_event_id="$voice",
        ready_task=asyncio.create_task(ready_voice()),
    )
    await _admit_ready(gate, root_key, make_pending_event(typed, room, source_kind="message"))
    await asyncio.sleep(0.02)
    assert calls == []

    release_voice.set()
    await _wait_for(lambda: calls == [["$voice", "$typed"]])
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_text_first_waits_for_plain_reply_voice_ready_during_debounce() -> None:
    """A later voice reply may still belong to a text gate that is debouncing."""
    room = _make_room()
    root_key = CoalescingKey(room.room_id, "$thread-root", RequesterCoalescingOwner("@user:localhost"))
    typed = _text_event(
        event_id="$typed",
        body="typed follow-up",
        server_timestamp=1000,
        thread_id="$thread-root",
    )
    voice = _text_event(
        event_id="$voice",
        body="voice transcript",
        server_timestamp=1001,
        source_kind=VOICE_SOURCE_KIND,
    )
    release_voice = asyncio.Event()
    calls: list[list[str]] = []

    async def ready_voice() -> ReadyPendingEvent:
        await release_voice.wait()
        return ReadyPendingEvent(
            pending_event=make_pending_event(voice, room, source_kind=VOICE_SOURCE_KIND),
        )

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append(list(batch.handled_turn.source_event_ids))

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.03,
        is_shutting_down=lambda: False,
    )

    await _admit_ready(gate, root_key, make_pending_event(typed, room, source_kind="message"))
    voice_slot = gate.enter_lane(ReceiptLaneKey(room_id=room.room_id, sender_id="@user:localhost"))
    gate.submit_lane_slot(
        voice_slot,
        key=root_key,
        source_event_id="$voice",
        ready_task=asyncio.create_task(ready_voice()),
    )

    await asyncio.sleep(0.06)
    assert calls == []

    release_voice.set()
    await _wait_for(lambda: calls == [["$typed", "$voice"]])
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_later_different_thread_voice_does_not_hold_earlier_text() -> None:
    """A later voice from another sender's thread must not hold earlier text."""
    room = _make_room()
    text_key = CoalescingKey(room.room_id, "$thread-a-root", RequesterCoalescingOwner("@user:localhost"))
    voice_root_key = CoalescingKey(room.room_id, "$thread-b-root", RequesterCoalescingOwner("@voice-sender:localhost"))
    typed = _text_event(
        event_id="$typed",
        body="typed follow-up",
        server_timestamp=1000,
        thread_id="$thread-a-root",
    )
    voice = _text_event(
        event_id="$voice",
        body="voice transcript",
        sender="@voice-sender:localhost",
        server_timestamp=1001,
        source_kind=VOICE_SOURCE_KIND,
    )
    release_voice = asyncio.Event()
    calls: list[list[str]] = []

    async def ready_voice() -> ReadyPendingEvent:
        await release_voice.wait()
        return ReadyPendingEvent(
            pending_event=make_pending_event(
                voice,
                room,
                source_kind=VOICE_SOURCE_KIND,
                requester_user_id="@voice-sender:localhost",
            ),
        )

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append(list(batch.handled_turn.source_event_ids))

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.03,
        is_shutting_down=lambda: False,
    )

    await _admit_ready(gate, text_key, make_pending_event(typed, room, source_kind="message"))
    await asyncio.sleep(0.005)
    voice_slot = gate.enter_lane(ReceiptLaneKey(room_id=room.room_id, sender_id="@voice-sender:localhost"))
    gate.submit_lane_slot(
        voice_slot,
        key=voice_root_key,
        source_event_id="$voice",
        ready_task=asyncio.create_task(ready_voice()),
    )
    await asyncio.sleep(0.06)
    assert calls == [["$typed"]]

    release_voice.set()
    await _wait_for(lambda: calls == [["$typed"], ["$voice"]])
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_failed_room_voice_does_not_coalesce_surviving_room_roots() -> None:
    """A failed voice admission should not make unrelated room roots share a turn."""
    room = _make_room()
    key = CoalescingKey(room.room_id, None, RequesterCoalescingOwner("@user:localhost"))
    first = _text_event(event_id="$first", body="first", server_timestamp=1000)
    second = _text_event(event_id="$second", body="second", server_timestamp=1002)
    calls: list[list[str]] = []

    async def failed_voice() -> ReadyPendingEvent:
        msg = "stt failed"
        raise RuntimeError(msg)

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append(list(batch.handled_turn.source_event_ids))

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 5.0,
        is_shutting_down=lambda: False,
    )

    await _admit_ready(gate, key, make_pending_event(first, room, source_kind="message"))
    voice_slot = gate.enter_lane(ReceiptLaneKey(room_id=room.room_id, sender_id="@user:localhost"))
    gate.submit_lane_slot(
        voice_slot,
        key=key,
        source_event_id="$voice",
        ready_task=asyncio.create_task(failed_voice()),
    )
    await _admit_ready(gate, key, make_pending_event(second, room, source_kind="message"))

    await gate.drain_all()

    assert calls == [["$first"], ["$second"]]
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_voice_admissions_resolving_to_different_threads_do_not_coalesce() -> None:
    """Voice admissions in different resolved threads must stay separate turns."""
    room = _make_room()
    first_key = CoalescingKey(room.room_id, "$post_one", RequesterCoalescingOwner("@user:localhost"))
    second_key = CoalescingKey(room.room_id, "$post_two", RequesterCoalescingOwner("@user:localhost"))
    first_voice = _text_event(
        event_id="$voice1",
        body="first voice",
        server_timestamp=1000,
        thread_id="$post_one",
        source_kind=VOICE_SOURCE_KIND,
    )
    second_voice = _text_event(
        event_id="$voice2",
        body="second voice",
        server_timestamp=1001,
        thread_id="$post_two",
        source_kind=VOICE_SOURCE_KIND,
    )
    calls: list[tuple[CoalescingKey, list[str]]] = []

    async def ready_voice(event: nio.RoomMessageText) -> ReadyPendingEvent:
        return ReadyPendingEvent(
            pending_event=make_pending_event(event, room, source_kind=VOICE_SOURCE_KIND),
        )

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append((batch.coalescing_key, list(batch.handled_turn.source_event_ids)))

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 5.0,
        is_shutting_down=lambda: False,
    )

    first_slot = gate.enter_lane(ReceiptLaneKey(room_id=room.room_id, sender_id="@user:localhost"))
    second_slot = gate.enter_lane(ReceiptLaneKey(room_id=room.room_id, sender_id="@user:localhost"))
    gate.submit_lane_slot(
        first_slot,
        key=first_key,
        source_event_id="$voice1",
        ready_task=asyncio.create_task(ready_voice(first_voice)),
    )
    gate.submit_lane_slot(
        second_slot,
        key=second_key,
        source_event_id="$voice2",
        ready_task=asyncio.create_task(ready_voice(second_voice)),
    )

    await gate.drain_all()

    assert calls == [
        (first_key, ["$voice1"]),
        (second_key, ["$voice2"]),
    ]
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_pending_thread_voice_does_not_capture_unrelated_thread_text() -> None:
    """A pending voice admission must not steal another sender's thread turn."""
    room = _make_room()
    voice_key = CoalescingKey(room.room_id, "$thread-a-child", RequesterCoalescingOwner("@user:localhost"))
    unrelated_thread_key = CoalescingKey(room.room_id, "$thread-b-root", RequesterCoalescingOwner("@other:localhost"))
    voice = _text_event(
        event_id="$voice",
        body="voice transcript",
        server_timestamp=1000,
        source_kind=VOICE_SOURCE_KIND,
    )
    typed = _text_event(
        event_id="$typed",
        body="typed follow-up",
        sender="@other:localhost",
        server_timestamp=1001,
        thread_id="$thread-b-root",
    )
    release_voice = asyncio.Event()
    calls: list[tuple[CoalescingKey, list[str]]] = []

    async def ready_voice() -> ReadyPendingEvent:
        await release_voice.wait()
        return ReadyPendingEvent(
            pending_event=make_pending_event(voice, room, source_kind=VOICE_SOURCE_KIND),
        )

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append((batch.coalescing_key, list(batch.handled_turn.source_event_ids)))

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )

    voice_slot = gate.enter_lane(ReceiptLaneKey(room_id=room.room_id, sender_id="@user:localhost"))
    gate.submit_lane_slot(
        voice_slot,
        key=voice_key,
        source_event_id="$voice",
        ready_task=asyncio.create_task(ready_voice()),
    )
    await _admit_ready(
        gate,
        unrelated_thread_key,
        make_pending_event(typed, room, source_kind="message", requester_user_id="@other:localhost"),
    )
    await _wait_for(lambda: calls == [(unrelated_thread_key, ["$typed"])])

    release_voice.set()
    await _wait_for(
        lambda: (
            calls
            == [
                (unrelated_thread_key, ["$typed"]),
                (voice_key, ["$voice"]),
            ]
        ),
    )
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_room_scope_voice_burst_coalesces_under_null_thread_key() -> None:
    """Multiple room-scoped voice events should still be one user turn."""
    room = _make_room()
    first_voice = _text_event(
        event_id="$voice1",
        body="first voice transcript",
        server_timestamp=1000,
        source_kind=VOICE_SOURCE_KIND,
    )
    second_voice = _text_event(
        event_id="$voice2",
        body="second voice transcript",
        server_timestamp=1001,
        source_kind=VOICE_SOURCE_KIND,
    )
    calls: list[list[str]] = []

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append(list(batch.handled_turn.source_event_ids))

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.05,
        is_shutting_down=lambda: False,
    )
    key = CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, key, make_pending_event(first_voice, room, source_kind=VOICE_SOURCE_KIND))
    await _admit_ready(gate, key, make_pending_event(second_voice, room, source_kind=VOICE_SOURCE_KIND))
    await gate.drain_all()

    assert calls == [["$voice1", "$voice2"]]
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_deferred_room_scope_voice_burst_stays_one_turn_under_null_thread_key() -> None:
    """Deferred room-scoped voice events should still be one user turn."""
    room = _make_room()
    first_voice = _text_event(
        event_id="$voice1",
        body="first voice transcript",
        server_timestamp=1000,
        source_kind=VOICE_SOURCE_KIND,
    )
    second_voice = _text_event(
        event_id="$voice2",
        body="second voice transcript",
        server_timestamp=1001,
        source_kind=VOICE_SOURCE_KIND,
    )
    key = CoalescingKey(room.room_id, None, RequesterCoalescingOwner("@user:localhost"))
    calls: list[tuple[tuple[str, str | None, str], list[str]]] = []

    async def ready_voice(event: nio.RoomMessageText) -> ReadyPendingEvent:
        return ReadyPendingEvent(
            pending_event=make_pending_event(event, room, source_kind=VOICE_SOURCE_KIND),
        )

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append((batch.coalescing_key, list(batch.handled_turn.source_event_ids)))

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.05,
        is_shutting_down=lambda: False,
    )

    first_slot = gate.enter_lane(ReceiptLaneKey(room_id=room.room_id, sender_id="@user:localhost"))
    second_slot = gate.enter_lane(ReceiptLaneKey(room_id=room.room_id, sender_id="@user:localhost"))
    gate.submit_lane_slot(
        first_slot,
        key=key,
        source_event_id="$voice1",
        ready_task=asyncio.create_task(ready_voice(first_voice)),
    )
    gate.submit_lane_slot(
        second_slot,
        key=key,
        source_event_id="$voice2",
        ready_task=asyncio.create_task(ready_voice(second_voice)),
    )
    await gate.drain_all()

    assert calls == [(key, ["$voice1", "$voice2"])]
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_enqueue_for_dispatch_returns_while_drain_dispatch_blocks(tmp_path: Path) -> None:
    """A blocked coalescing drain must not hold later Matrix ingress callbacks."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room()
    first = _text_event(event_id="$m1", body="first", server_timestamp=1000)
    second = _text_event(event_id="$m2", body="second", server_timestamp=1001, thread_id="$m1")
    entered_first_dispatch = asyncio.Event()
    release_first_dispatch = asyncio.Event()
    calls: list[list[str]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        _dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events
        source_event_ids = _handled_turn_source_event_ids(handled_turn)
        calls.append(source_event_ids)
        if source_event_ids == ["$m1"]:
            entered_first_dispatch.set()
            await release_first_dispatch.wait()

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await asyncio.wait_for(
            _enqueue_for_dispatch(
                bot,
                first,
                room,
                source_kind="message",
                requester_user_id="@user:localhost",
            ),
            timeout=0.05,
        )
        await entered_first_dispatch.wait()

        await asyncio.wait_for(
            _enqueue_for_dispatch(
                bot,
                second,
                room,
                source_kind="message",
                requester_user_id="@user:localhost",
            ),
            timeout=0.05,
        )

        await _wait_for(lambda: calls == [["$m1"], ["$m2"]])
        assert not release_first_dispatch.is_set()

        release_first_dispatch.set()
        await bot._coalescing_gate.drain_all()

    assert calls == [["$m1"], ["$m2"]]
    assert _coalescing_gate_is_idle(bot._coalescing_gate)


def test_automation_source_kinds_are_coalescing_exempt() -> None:
    """Dispatch automation source kinds as FIFO barriers."""
    _text_event(event_id="$scheduled", body="scheduled", source_kind="scheduled")
    _text_event(event_id="$hook", body="hook", source_kind="hook")
    _text_event(event_id="$hook_dispatch", body="hook dispatch", source_kind="hook_dispatch")

    assert source_kind_bypasses_coalescing("scheduled") is True
    assert source_kind_bypasses_coalescing("hook") is True
    assert source_kind_bypasses_coalescing("hook_dispatch") is True


@pytest.mark.asyncio
@pytest.mark.parametrize("source_kind", ["hook", "hook_dispatch"])
async def test_coalescing_exempt_source_kinds_bypass_gate(tmp_path: Path, source_kind: str) -> None:
    """Bypass the gate only for hook-originated synthetic events."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    event = _text_event(event_id=f"${source_kind}", body=f"{source_kind} task", source_kind=source_kind)
    calls: list[str] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events, handled_turn
        calls.append(dispatched_event.body)

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await _enqueue_for_dispatch(
            bot,
            event,
            room,
            source_kind=source_kind,
            requester_user_id="@user:localhost",
        )
        await _wait_for(lambda: len(calls) == 1)

    assert calls == [f"{source_kind} task"]


@pytest.mark.asyncio
async def test_pending_dispatch_policy_preserves_active_followup_without_bypassing_modality() -> None:
    """Active follow-up policy should stay metadata while voice remains coalescible."""
    room = _make_room()
    event = PreparedIngress(
        sender="@user:localhost",
        event_id="$voice_followup",
        body="voice follow-up",
        source={"content": {"body": "voice follow-up", SOURCE_KIND_KEY: "voice"}},
        server_timestamp=1000,
        payload_trusted=True,
    )
    calls: list[PreparedTurn] = []

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append(batch)

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 60.0,
        is_shutting_down=lambda: False,
    )

    await _admit_ready(
        gate,
        CoalescingKey("!room:localhost", "$thread", RequesterCoalescingOwner("@user:localhost")),
        make_pending_event(
            event,
            room,
            source_kind="voice",
            active_follow_up=True,
        ),
    )
    await gate.drain_all()

    assert calls[0].facts.source_kind == "voice"
    assert calls[0].active_follow_up
    assert calls[0].event.payload_trusted


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "spoofed_source_kind",
    [ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND, "hook", "hook_dispatch", "voice"],
)
async def test_untrusted_source_kind_content_does_not_bypass_or_promote(
    tmp_path: Path,
    spoofed_source_kind: str,
) -> None:
    """User-controlled source_kind content should not become trusted dispatch policy."""
    bot = _make_bot(tmp_path, debounce_ms=1000)
    room = _make_room()
    event = _image_event(
        event_id=f"$spoof_{spoofed_source_kind}",
        source_kind=spoofed_source_kind,
    )
    calls: list[PreparedTurn] = []

    async def record_dispatch(turn: PreparedTurn) -> bool:
        calls.append(turn)
        return True

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=record_dispatch),
    ):
        await _enqueue_for_dispatch(
            bot,
            event,
            room,
            source_kind="image",
            requester_user_id="@user:localhost",
        )
        await asyncio.sleep(0.01)
        assert calls == []

        await bot.prepare_for_sync_shutdown()

    assert len(calls) == 1
    assert calls[0].event.event_id == f"$spoof_{spoofed_source_kind}"
    assert calls[0].facts.source_kind == IMAGE_SOURCE_KIND


@pytest.mark.asyncio
async def test_waiting_hook_dispatches_solo_after_queued_user_work() -> None:
    """A waiting hook yields to both queued messages without joining their turn."""
    room = _make_room()
    first = _text_event(event_id="$m1", body="first", server_timestamp=1000)
    hook = _text_event(event_id="$hook", body="hook", server_timestamp=1001, source_kind="hook")
    second = _text_event(event_id="$m2", body="second", server_timestamp=1002)
    calls: list[list[str]] = []

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append(list(batch.handled_turn.source_event_ids))

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.02,
        is_shutting_down=lambda: False,
    )
    key = CoalescingKey("!room:localhost", "$thread", RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, key, make_pending_event(first, room, source_kind="message"))
    await _admit_ready(gate, key, make_pending_event(hook, room, source_kind="hook"))
    await _admit_ready(gate, key, make_pending_event(second, room, source_kind="message"))

    await _wait_for(lambda: _coalescing_gate_is_idle(gate))
    assert calls == [["$m1", "$m2"], ["$hook"]]


@pytest.mark.asyncio
async def test_overlapping_scheduled_checkins_coalesce(tmp_path: Path) -> None:
    """Scheduled turns should buffer behind an in-flight dispatch instead of bypassing the gate."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    first = _text_event(
        event_id="$m1",
        body="first scheduled",
        sender="@mindroom_test_agent:localhost",
        server_timestamp=1000,
        thread_id="$thread_root",
        source_kind="scheduled",
        original_sender="@user:localhost",
    )
    second = _text_event(
        event_id="$m2",
        body="second scheduled",
        sender="@mindroom_test_agent:localhost",
        server_timestamp=1001,
        thread_id="$thread_root",
        source_kind="scheduled",
        original_sender="@user:localhost",
    )
    entered_first_dispatch = asyncio.Event()
    release_first_dispatch = asyncio.Event()
    calls: list[list[str]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        _dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events, handled_turn
        calls.append(_handled_turn_source_event_ids(handled_turn))
        if _handled_turn_source_event_ids(handled_turn) == ["$m1"]:
            entered_first_dispatch.set()
            await release_first_dispatch.wait()

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await _enqueue_for_dispatch(
            bot,
            first,
            room,
            source_kind="scheduled",
            requester_user_id="@user:localhost",
        )
        await asyncio.sleep(0.03)
        await entered_first_dispatch.wait()

        await _enqueue_for_dispatch(
            bot,
            second,
            room,
            source_kind="scheduled",
            requester_user_id="@user:localhost",
        )
        await asyncio.sleep(0.03)

        assert calls == [["$m1"]]

        release_first_dispatch.set()
        await _wait_for(lambda: calls == [["$m1"], ["$m2"]])

    assert calls == [["$m1"], ["$m2"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [True, False], ids=["follow_up_queue", "requester_queue"])
async def test_person_dispatches_before_waiting_scheduled_wakes(busy: bool) -> None:
    """Both live follow-ups and an idle requester's backlog give waiting wakes their own later turns."""
    room = _make_room()
    key = requester_coalescing_key(room.room_id, "$thread", "@user:localhost")
    idle = asyncio.Event()
    calls = AsyncMock()
    gate = CoalescingGate(
        dispatch_turn=calls,
        debounce_seconds=lambda: 0,
        is_shutting_down=lambda: False,
        active_thread_ids_for_room=lambda _room_id: {"$thread"} if busy and not idle.is_set() else (),
        wait_for_thread_response_idle=lambda _room_id, _thread_id: idle.wait(),
    )

    for number in range(1, 4):
        wake = _text_event(event_id=f"$wake-{number}", body="scheduled reminder")
        await _admit_ready(gate, key, make_pending_event(wake, room, source_kind="scheduled"))
    if busy:
        await asyncio.sleep(0)
    person = _text_event(event_id="$person", body="What changed?")
    await _admit_ready(gate, key, make_pending_event(person, room, source_kind="message"))
    calls.assert_not_awaited()
    idle.set()

    await _wait_for(lambda: _coalescing_gate_is_idle(gate))
    assert [call.args[0].handled_turn.source_event_ids for call in calls.await_args_list] == [
        ("$person",),
        ("$wake-1",),
        ("$wake-2",),
        ("$wake-3",),
    ]


@pytest.mark.asyncio
async def test_waiting_wake_does_not_end_upload_debounce() -> None:
    """A wake between an upload and its caption does not split the person's turn."""
    room = _make_room()
    key = requester_coalescing_key(room.room_id, "$thread", "@user:localhost")
    calls = AsyncMock()
    gate = CoalescingGate(dispatch_turn=calls, debounce_seconds=lambda: 1, is_shutting_down=lambda: False)
    upload = _image_event(event_id="$upload")
    wake = _text_event(event_id="$wake", body="scheduled reminder")
    caption = _text_event(event_id="$caption", body="Read this chart")

    await _admit_ready(gate, key, make_pending_event(upload, room, source_kind="image"))
    await _admit_ready(gate, key, make_pending_event(wake, room, source_kind="scheduled"))
    await asyncio.sleep(0)  # Give the gate a chance to flush without the caption.
    await _admit_ready(gate, key, make_pending_event(caption, room, source_kind="message"))

    await _wait_for(lambda: _coalescing_gate_is_idle(gate))
    assert [call.args[0].handled_turn.source_event_ids for call in calls.await_args_list] == [
        ("$upload", "$caption"),
        ("$wake",),
    ]


@pytest.mark.asyncio
async def test_interrupted_schedule_replay_keeps_its_place_before_queued_prompt() -> None:
    """A replay resuming an interrupted reply is not treated as a fresh scheduled turn."""
    room = _make_room()
    key = requester_coalescing_key(room.room_id, "$thread", "@user:localhost")
    calls = AsyncMock()
    lifecycle = ResponseLifecycleCoordinator(
        continued_replies={"$resume": ResponseLifecycleKey(room.room_id, "$thread")},
    )
    gate = CoalescingGate(
        dispatch_turn=calls,
        debounce_seconds=lambda: 0,
        is_shutting_down=lambda: False,
        is_preparing_replay=lifecycle.is_preparing_replay,
    )
    replay_received_at = time.monotonic()
    person = _text_event(event_id="$person", body="What's next?")
    await _admit_ready(gate, key, make_pending_event(person, room, source_kind="message"))
    replay = make_pending_event(
        _text_event(event_id="$resume", body="scheduled reminder"),
        room,
        source_kind="scheduled",
    )
    claim = live_turn_claim("$resume")
    lifecycle.hold_interrupted_replay(claim, room.room_id, "$thread")
    await gate.admit(
        key,
        ready_result=ReadyPendingEvent(pending_event=replace(replay, claim=claim)),
        receipt_time=replay_received_at,
    )

    await _wait_for(lambda: _coalescing_gate_is_idle(gate))
    assert [call.args[0].handled_turn.source_event_ids for call in calls.await_args_list] == [
        ("$resume",),
        ("$person",),
    ]


@pytest.mark.asyncio
async def test_prepare_for_sync_shutdown_waits_for_active_flush_task(tmp_path: Path) -> None:
    """Wait for an active flush task before finishing sync shutdown."""
    bot = _make_bot(tmp_path)
    bot.client.next_batch = "s_test_token"
    room = _make_room()
    event = _text_event(event_id="$m1", body="hello")
    entered_dispatch = asyncio.Event()
    release_dispatch = asyncio.Event()
    calls: list[list[str]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        _dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events, handled_turn
        calls.append(_handled_turn_source_event_ids(handled_turn))
        entered_dispatch.set()
        await release_dispatch.wait()

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await _enqueue_for_dispatch(
            bot,
            event,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        await asyncio.sleep(0.03)
        await entered_dispatch.wait()

        shutdown_task = asyncio.create_task(bot.prepare_for_sync_shutdown())
        await asyncio.sleep(0.01)
        assert shutdown_task.done() is False

        release_dispatch.set()
        await shutdown_task

    assert calls == [["$m1"]]
    assert _coalescing_gate_is_idle(bot._coalescing_gate)


@pytest.mark.asyncio
async def test_prepare_for_sync_shutdown_drains_pending_debounced_messages(tmp_path: Path) -> None:
    """Flush any queued debounced messages during sync shutdown."""
    bot = _make_bot(tmp_path, debounce_ms=1000)
    room = _make_room()
    event = _text_event(event_id="$m1", body="hello")
    calls: list[tuple[str, list[str]]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events, handled_turn
        calls.append((dispatched_event.body, _handled_turn_source_event_ids(handled_turn)))

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await _enqueue_for_dispatch(
            bot,
            event,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        await bot.prepare_for_sync_shutdown()

    assert calls == [("hello", ["$m1"])]
    assert _coalescing_gate_is_idle(bot._coalescing_gate)


@pytest.mark.asyncio
async def test_prepare_for_sync_shutdown_drains_pending_media_debounce(tmp_path: Path) -> None:
    """Flush a held media batch immediately when shutdown interrupts the debounce window."""
    bot = _make_bot(tmp_path, debounce_ms=60_000)
    room = _make_room()
    event = _image_event(event_id="$img1", server_timestamp=1000, thread_id="$thread")
    calls: list[list[str]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        _dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events
        calls.append(_handled_turn_source_event_ids(handled_turn))

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await _enqueue_for_dispatch(
            bot,
            event,
            room,
            source_kind="image",
            requester_user_id="@user:localhost",
        )
        await asyncio.sleep(0.02)
        assert calls == []

        await bot.prepare_for_sync_shutdown()

    assert calls == [["$img1"]]
    assert _coalescing_gate_is_idle(bot._coalescing_gate)


@pytest.mark.asyncio
async def test_shutdown_during_in_flight_dispatch_flushes_remaining_without_wait(tmp_path: Path) -> None:
    """Shutdown during an in-flight dispatch flushes the queued remainder immediately."""
    bot = _make_bot(tmp_path, debounce_ms=10)
    room = _make_room()
    first = _text_event(event_id="$m1", body="first", server_timestamp=1000)
    second = _text_event(event_id="$m2", body="second", server_timestamp=1001)
    entered_dispatch = asyncio.Event()
    release_dispatch = asyncio.Event()
    calls: list[tuple[str, list[str]]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events, handled_turn
        calls.append((dispatched_event.body, _handled_turn_source_event_ids(handled_turn)))
        if _handled_turn_source_event_ids(handled_turn) == ["$m1"]:
            entered_dispatch.set()
            await release_dispatch.wait()

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await _enqueue_for_dispatch(
            bot,
            first,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        await asyncio.sleep(0.03)
        await entered_dispatch.wait()

        # Enqueue another message while first is in-flight
        await _enqueue_for_dispatch(
            bot,
            second,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )

        # Start shutdown — should wait for in-flight, then flush remaining without waiting
        shutdown_task = asyncio.create_task(bot.prepare_for_sync_shutdown())
        await asyncio.sleep(0.01)
        assert shutdown_task.done() is False

        release_dispatch.set()
        await shutdown_task

    assert calls == [("first", ["$m1"]), ("second", ["$m2"])]
    assert _coalescing_gate_is_idle(bot._coalescing_gate)


@pytest.mark.asyncio
async def test_thread_followups_dispatch_while_first_turn_root_in_flight(tmp_path: Path) -> None:
    """Thread replies dispatch as their own turn without waiting on the root's in-flight dispatch."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room()
    first = _text_event(event_id="$m1", body="first")
    followups = [
        _text_event(event_id="$m2", body="second", thread_id="$m1"),
        _text_event(event_id="$m3", body="third", thread_id="$m1"),
    ]
    entered_dispatch = asyncio.Event()
    release_first_dispatch = asyncio.Event()
    calls: list[list[str]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        _dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events, handled_turn
        calls.append(_handled_turn_source_event_ids(handled_turn))
        if len(calls) == 1:
            entered_dispatch.set()
            await release_first_dispatch.wait()

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        first_task = asyncio.create_task(
            _enqueue_for_dispatch(
                bot,
                first,
                room,
                source_kind="message",
                requester_user_id="@user:localhost",
            ),
        )
        await entered_dispatch.wait()

        for followup in followups:
            await _enqueue_for_dispatch(
                bot,
                followup,
                room,
                source_kind="message",
                requester_user_id="@user:localhost",
            )

        await _wait_for(lambda: ["$m2", "$m3"] in calls)
        assert not release_first_dispatch.is_set()
        assert calls == [["$m1"], ["$m2", "$m3"]]

        release_first_dispatch.set()
        await first_task
        await bot._coalescing_gate.drain_all()

    assert calls == [["$m1"], ["$m2", "$m3"]]
    assert _coalescing_gate_is_idle(bot._coalescing_gate)


@pytest.mark.asyncio
async def test_active_approval_fallthrough_reserves_before_async_approval_lookup(tmp_path: Path) -> None:
    """An approval reply that falls through to normal text must keep receive order."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room()
    approval_lookup_started = asyncio.Event()
    release_approval_lookup = asyncio.Event()
    batches: list[list[str]] = []

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(list(batch.handled_turn.source_event_ids))

    async def maybe_approval(
        *,
        event: nio.RoomMessageText,
        **_kwargs: object,
    ) -> bool:
        if event.event_id == "$first:localhost":
            approval_lookup_started.set()
            await release_approval_lookup.wait()
        return False

    # These are ingress-ordering tests. The reply target is an approval card
    # the bot posted, so its conversation is one MindRoom already knows;
    # saying so keeps the reply's thread resolution from being the subject.
    await seed_hydrated_conversation(bot, room_id=room.room_id, thread_id="$approval-card:localhost")
    bot._coalescing_gate._dispatch_turn = dispatch_batch
    first = _reply_event(
        event_id="$first:localhost",
        body="not my approval",
        reply_to_event_id="$approval-card:localhost",
        server_timestamp=1_000_000,
    )
    later = _text_event(event_id="$later:localhost", body="later", server_timestamp=1_000_001)

    with (
        patch("mindroom.turns.ingress.is_process_active_approval_card", return_value=True),
        patch("mindroom.turns.ingress.maybe_handle_tool_approval_reply", side_effect=maybe_approval),
    ):
        first_task = asyncio.create_task(bot._on_message(room, first))
        await _wait_for(approval_lookup_started.is_set)
        await bot._on_message(room, later)
        await asyncio.sleep(0.05)

        assert batches == []

        release_approval_lookup.set()
        await first_task
        await bot._coalescing_gate.drain_all()

    assert batches == [["$first:localhost"], ["$later:localhost"]]


@pytest.mark.asyncio
async def test_trusted_relay_approval_fallthrough_reserves_effective_requester(tmp_path: Path) -> None:
    """Approval fallthrough reservations must use original human requester for trusted relays."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room()
    approval_lookup_started = asyncio.Event()
    release_approval_lookup = asyncio.Event()
    batches: list[list[str]] = []

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(list(batch.handled_turn.source_event_ids))

    async def maybe_approval(
        *,
        event: nio.RoomMessageText,
        **_kwargs: object,
    ) -> bool:
        if event.event_id == "$relay-first:localhost":
            approval_lookup_started.set()
            await release_approval_lookup.wait()
        return False

    # These are ingress-ordering tests. The reply target is an approval card
    # the bot posted, so its conversation is one MindRoom already knows;
    # saying so keeps the reply's thread resolution from being the subject.
    await seed_hydrated_conversation(bot, room_id=room.room_id, thread_id="$approval-card:localhost")
    bot._coalescing_gate._dispatch_turn = dispatch_batch
    first = _reply_event(
        event_id="$relay-first:localhost",
        body="not my approval",
        reply_to_event_id="$approval-card:localhost",
        sender="@mindroom_test_agent:localhost",
        server_timestamp=1_000_000,
    )
    first.source["content"][SOURCE_KIND_KEY] = TRUSTED_INTERNAL_RELAY_SOURCE_KIND
    first.source["content"][ORIGINAL_SENDER_KEY] = "@external:example.org"
    later = _text_event(
        event_id="$later:localhost",
        body="later",
        sender="@external:example.org",
        server_timestamp=1_000_001,
    )

    with (
        patch("mindroom.turns.ingress.is_process_active_approval_card", return_value=True),
        patch("mindroom.turns.ingress.maybe_handle_tool_approval_reply", side_effect=maybe_approval),
    ):
        first_task = asyncio.create_task(bot._on_message(room, first))
        await _wait_for(approval_lookup_started.is_set)
        await bot._on_message(room, later)
        await asyncio.sleep(0.05)

        assert batches == []

        release_approval_lookup.set()
        await first_task
        await bot._coalescing_gate.drain_all()

    assert batches == [["$relay-first:localhost"], ["$later:localhost"]]


@pytest.mark.asyncio
async def test_zero_debounce_immediate_flush_logs_pending_count_before_clearing() -> None:
    """Immediate-flush telemetry should report the batch size before _flush clears pending."""
    room = _make_room()
    gate = CoalescingGate(
        dispatch_turn=AsyncMock(),
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )

    with patch("mindroom.coalescing.gate.emit_elapsed_timing") as mock_emit:
        await _admit_ready(
            gate,
            CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost")),
            make_pending_event(
                _text_event(event_id="$m1", body="first"),
                room,
                source_kind="message",
            ),
        )

    immediate_flush_calls = [
        call
        for call in mock_emit.call_args_list
        if call.args and call.args[0] == "coalescing_gate.enqueue" and call.kwargs.get("path") == "zero_debounce"
    ]
    assert len(immediate_flush_calls) == 1
    assert immediate_flush_calls[0].kwargs["pending_count"] == 1
    assert immediate_flush_calls[0].kwargs["flush_outcome"] == "scheduled_drain"


@pytest.mark.asyncio
async def test_enqueue_for_dispatch_timing_events_include_explicit_scope(tmp_path: Path) -> None:
    """Pre-dispatch handoff telemetry should carry the source-event timing scope explicitly."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    event = _text_event(event_id="$m1", body="hello")

    with (
        patch.object(bot._coalescing_gate, "admit", new=AsyncMock()),
        patch("mindroom.turns.ingress.emit_elapsed_timing") as mock_emit,
    ):
        await _enqueue_for_dispatch(
            bot,
            event,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
            coalescing_key=CoalescingKey(room.room_id, None, RequesterCoalescingOwner("@user:localhost")),
        )

    handoff_calls = [
        call
        for call in mock_emit.call_args_list
        if call.args
        and isinstance(call.args[0], str)
        and call.args[0].startswith("ingress_handoff.enqueue_for_dispatch")
    ]
    assert handoff_calls
    assert all(call.kwargs["timing_scope"] == "$m1" for call in handoff_calls)


@pytest.mark.asyncio
async def test_matrix_ingress_logging_includes_receive_lag(tmp_path: Path) -> None:
    """Matrix callback logs should include receive lag when origin_server_ts is present."""
    bot = _make_bot(tmp_path)
    logger = MagicMock()
    replace_turn_deps(bot, logger=logger)
    handle_message = AsyncMock(return_value=TurnDispatchOutcome.DEFERRED)
    bot._turn_ingress._handle_message_inner = handle_message
    room = _make_room()
    event = _text_event(event_id="$m1", body="hello", server_timestamp=1000, thread_id="$thread")

    with patch("mindroom.turns.ingress.time.time", return_value=2.5):
        await bot._on_message(room, event)

    logger.info.assert_any_call(
        "matrix_event_callback_started",
        callback="message",
        event_id="$m1",
        room_id="!room:localhost",
        agent_name="test_agent",
        receive_timestamp_ms=2500,
        origin_server_ts_ms=1000,
        matrix_event_receive_lag_ms=1500.0,
    )
    handle_message.assert_awaited_once()
    assert handle_message.await_args.args[:2] == (room, event)
    assert isinstance(handle_message.await_args.kwargs["receipt_time"], float)


@pytest.mark.asyncio
async def test_matrix_ingress_logging_handles_missing_origin_timestamp(tmp_path: Path) -> None:
    """Matrix callback logs should tolerate events without origin_server_ts."""
    bot = _make_bot(tmp_path)
    logger = MagicMock()
    replace_turn_deps(bot, logger=logger)
    handle_message = AsyncMock(return_value=TurnDispatchOutcome.DEFERRED)
    bot._turn_ingress._handle_message_inner = handle_message
    room = _make_room()
    event = MagicMock(spec=nio.RoomMessageText)
    event.event_id = "$m1"
    event.sender = "@user:localhost"
    event.source = {"content": {"msgtype": "m.text", "body": "hello"}}

    with patch("mindroom.turns.ingress.time.time", return_value=2.5):
        await bot._on_message(room, event)

    log_call = next(call for call in logger.info.call_args_list if call.args == ("matrix_event_callback_started",))
    assert log_call.kwargs == {
        "callback": "message",
        "event_id": "$m1",
        "room_id": "!room:localhost",
        "agent_name": "test_agent",
        "receive_timestamp_ms": 2500,
    }
    handle_message.assert_awaited_once()
    assert handle_message.await_args.args[:2] == (room, event)
    assert isinstance(handle_message.await_args.kwargs["receipt_time"], float)


@pytest.mark.asyncio
async def test_handle_prepared_turn_timing_events_include_dispatch_scope(tmp_path: Path) -> None:
    """Coalesced-batch telemetry emitted before dispatch should carry the batch event scope."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    batch = build_prepared_turn(
        CoalescingKey(room.room_id, None, RequesterCoalescingOwner("@user:localhost")),
        [
            make_pending_event(
                _text_event(event_id="$m1", body="hello"),
                room,
                source_kind="message",
            ),
        ],
        queues_other_run=nothing_else_queued,
    )

    with (
        patch.object(TurnDispatcher, "dispatch_turn", new=AsyncMock()),
        patch("mindroom.turns.dispatch.emit_elapsed_timing") as mock_emit,
    ):
        await bot._turn_dispatcher.handle_prepared_turn(batch)

    batch_calls = [
        call
        for call in mock_emit.call_args_list
        if call.args and isinstance(call.args[0], str) and call.args[0].startswith("coalescing.handle_turn.")
    ]
    assert batch_calls
    assert all(call.kwargs["timing_scope"] == "$m1" for call in batch_calls)


@pytest.mark.asyncio
async def test_handle_prepared_turn_uses_batch_key_for_text_primary(tmp_path: Path) -> None:
    """A mixed batch should dispatch on its single coalescing key even when text is primary."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    voice = _text_event(
        event_id="$voice",
        body="voice transcript",
        server_timestamp=1000,
        source_kind=VOICE_SOURCE_KIND,
        thread_id="$voice_thread",
    )
    typed = _text_event(event_id="$typed", body="typed follow-up", server_timestamp=1001)
    batch = build_prepared_turn(
        CoalescingKey(room.room_id, "$voice_thread", RequesterCoalescingOwner("@user:localhost")),
        [
            make_pending_event(voice, room, source_kind=VOICE_SOURCE_KIND),
            make_pending_event(typed, room, source_kind="message"),
        ],
        queues_other_run=nothing_else_queued,
    )

    with patch.object(TurnDispatcher, "dispatch_turn", new=AsyncMock()) as mock_dispatch:
        await bot._turn_dispatcher.handle_prepared_turn(batch)

    dispatched_event = mock_dispatch.await_args.args[0].event
    coalescing_key = mock_dispatch.await_args.args[0].coalescing_key
    assert isinstance(dispatched_event, PreparedIngress)
    assert coalescing_key == batch.coalescing_key
    assert coalescing_key.thread_id == "$voice_thread"
    assert "m.relates_to" not in dispatched_event.source["content"]


def test_room_resolved_voice_turn_keeps_target_separate_from_physical_relation() -> None:
    """Room target comes from turn key, without rewriting typed reply evidence."""
    room = _make_room()
    room_key = CoalescingKey(room.room_id, None, RequesterCoalescingOwner("@user:localhost"))
    voice = _text_event(
        event_id="$voice",
        body="voice transcript",
        server_timestamp=1000,
        source_kind=VOICE_SOURCE_KIND,
    )
    typed = _text_event(
        event_id="$typed",
        body="typed reply to pending voice",
        server_timestamp=1001,
        thread_id="$voice",
    )

    batch = build_prepared_turn(
        room_key,
        [
            make_pending_event(voice, room, source_kind=VOICE_SOURCE_KIND),
            make_pending_event(typed, room, source_kind="message"),
        ],
        queues_other_run=nothing_else_queued,
    )

    assert batch.coalescing_key.thread_id is None
    assert batch.event.source["content"]["m.relates_to"] == {
        "rel_type": "m.thread",
        "event_id": "$voice",
    }


def test_room_level_batch_preserves_plain_reply_relation_without_thread_target() -> None:
    """Room-level batches should preserve plain reply shape without adding thread targeting."""
    room = _make_room()
    typed_reply = _reply_event(
        event_id="$typed",
        reply_to_event_id="$voice",
        body="typed follow-up",
        server_timestamp=1001,
    )
    batch = build_prepared_turn(
        CoalescingKey(room.room_id, None, RequesterCoalescingOwner("@user:localhost")),
        [make_pending_event(typed_reply, room, source_kind=MESSAGE_SOURCE_KIND)],
        queues_other_run=nothing_else_queued,
    )

    assert batch.event.source["content"]["m.relates_to"] == {"m.in_reply_to": {"event_id": "$voice"}}
    assert not EventInfo.from_event(batch.event.source).can_be_thread_root


def test_batch_does_not_use_an_uploads_filename_as_a_mention_source() -> None:
    """The media mention source uses its normalized caption rather than a filename resembling an alias."""
    room = _make_room()
    image = _image_event(event_id="$image", body="@general.png")
    batch = build_prepared_turn(
        CoalescingKey(room.room_id, None, RequesterCoalescingOwner(image.sender)),
        [make_pending_event(image, room, source_kind=IMAGE_SOURCE_KIND)],
        queues_other_run=nothing_else_queued,
    )
    assert batch.payload.mention_sources is not None
    [content] = batch.payload.mention_sources
    assert content["body"] == "[Attached image]"


def _assert_batch_mentions(batch: PreparedTurn, user_id: str) -> None:
    assert {"user_ids": [user_id]} in [source.get("m.mentions") for source in batch.payload.mention_sources or ()]


def test_room_level_turn_preserves_mentions_without_rewriting_physical_relation() -> None:
    """Mention metadata and canonical target stay separate from physical relation evidence."""
    room = _make_room()
    typed_reply = _text_event(
        event_id="$typed",
        body="@agent follow-up",
        server_timestamp=1001,
        thread_id="$stale-thread",
    )
    typed_reply.source["content"]["m.mentions"] = {"user_ids": ["@agent:localhost"]}
    batch = build_prepared_turn(
        CoalescingKey(room.room_id, None, RequesterCoalescingOwner("@user:localhost")),
        [make_pending_event(typed_reply, room, source_kind=MESSAGE_SOURCE_KIND)],
        queues_other_run=nothing_else_queued,
    )

    assert batch.coalescing_key.thread_id is None
    _assert_batch_mentions(batch, "@agent:localhost")
    assert batch.event.source["content"]["m.relates_to"]["event_id"] == "$stale-thread"


def test_room_level_mention_batch_preserves_plain_reply_relation() -> None:
    """Mention metadata must preserve plain reply shape without reintroducing thread targeting."""
    room = _make_room()
    typed_reply = _reply_event(
        event_id="$typed",
        reply_to_event_id="$old-reply",
        body="@agent follow-up",
        server_timestamp=1001,
    )
    typed_reply.source["content"]["m.mentions"] = {"user_ids": ["@agent:localhost"]}
    batch = build_prepared_turn(
        CoalescingKey(room.room_id, None, RequesterCoalescingOwner("@user:localhost")),
        [make_pending_event(typed_reply, room, source_kind=MESSAGE_SOURCE_KIND)],
        queues_other_run=nothing_else_queued,
    )

    content = batch.event.source["content"]
    assert content["m.relates_to"] == {"m.in_reply_to": {"event_id": "$old-reply"}}
    _assert_batch_mentions(batch, "@agent:localhost")
    assert not EventInfo.from_event(batch.event.source).can_be_thread_root


@pytest.mark.asyncio
async def test_coalesced_room_plain_reply_target_uses_prompt_thread_not_reply_thread(tmp_path: Path) -> None:
    """Room-level handoff targets the prompt event, not a stale preserved plain reply."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room()
    typed_reply = _reply_event(
        event_id="$typed",
        reply_to_event_id="$old-reply",
        body="room-level follow-up",
        server_timestamp=1001,
    )
    batch = build_prepared_turn(
        CoalescingKey(room.room_id, None, RequesterCoalescingOwner("@user:localhost")),
        [make_pending_event(typed_reply, room, source_kind=MESSAGE_SOURCE_KIND)],
        queues_other_run=nothing_else_queued,
    )
    dispatches: list[PreparedDispatch] = []

    async def record_response(*args: object, **_kwargs: object) -> None:
        dispatches.append(cast("PreparedDispatch", args[2]))

    with (
        patch.object(bot._turn_policy, "plan_turn", new=AsyncMock(return_value=_respond_dispatch_plan())),
        patch.object(bot._turn_dispatcher, "_execute_response_action", new=AsyncMock(side_effect=record_response)),
    ):
        await bot._turn_dispatcher.handle_prepared_turn(batch)

    assert len(dispatches) == 1
    assert dispatches[0].target.resolved_thread_id == "$typed"
    assert dispatches[0].context.thread_id is None


def test_single_mentioned_followup_turn_uses_canonical_key_without_rewriting_source() -> None:
    """Canonical key overrides stale target while physical source stays intact."""
    room = _make_room()
    typed = _text_event(
        event_id="$typed",
        body="@agent follow-up",
        server_timestamp=1001,
        thread_id="$old-thread",
    )
    typed.source["content"]["m.mentions"] = {"user_ids": ["@agent:localhost"]}
    batch = build_prepared_turn(
        CoalescingKey(room.room_id, "$new-thread", RequesterCoalescingOwner("@user:localhost")),
        [make_pending_event(typed, room, source_kind=MESSAGE_SOURCE_KIND)],
        queues_other_run=nothing_else_queued,
    )

    assert batch.coalescing_key.thread_id == "$new-thread"
    assert batch.event.source["content"]["m.relates_to"]["event_id"] == "$old-thread"
    _assert_batch_mentions(batch, "@agent:localhost")


def test_single_followup_batch_uses_coalescing_thread_relation() -> None:
    """A single follow-up batch dispatches on its coalescing key."""
    room = _make_room()
    post_key = CoalescingKey(room.room_id, "$post-stt-thread", RequesterCoalescingOwner("@user:localhost"))
    typed = _text_event(
        event_id="$typed",
        body="typed follow-up",
        server_timestamp=1001,
        thread_id="$voice",
    )

    batch = build_prepared_turn(
        post_key,
        [make_pending_event(typed, room, source_kind="message")],
        queues_other_run=nothing_else_queued,
    )

    assert batch.coalescing_key.thread_id == "$post-stt-thread"
    assert batch.event.source["content"]["m.relates_to"]["event_id"] == "$voice"


@pytest.mark.asyncio
async def test_register_batch_media_attachments_emits_payload_timing_for_empty_batch(tmp_path: Path) -> None:
    """Batch media registration timing should report empty payload batches."""
    bot = _make_bot(tmp_path)

    with patch("mindroom.inbound_turn_normalizer.emit_elapsed_timing") as mock_emit:
        result = await bot._inbound_turn_normalizer.register_batch_media_attachments(
            BatchMediaAttachmentRequest(
                room_id="!room:localhost",
                thread_id="$thread",
                media_events=[],
            ),
        )

    assert result.attachment_ids == []
    assert result.fallback_images is None
    mock_emit.assert_called_once()
    assert mock_emit.call_args.args[0] == "response_payload.register_batch_media_attachments"
    assert isinstance(mock_emit.call_args.args[1], float)
    assert mock_emit.call_args.kwargs == {
        "room_id": "!room:localhost",
        "thread_id": "$thread",
        "outcome": "success",
        "media_event_count": 0,
        "image_event_count": 0,
        "file_or_video_event_count": 0,
        "attachment_count": 0,
        "fallback_image_count": 0,
    }


@pytest.mark.asyncio
async def test_register_batch_media_attachments_emits_payload_timing_on_failure(tmp_path: Path) -> None:
    """Batch media registration timing should still emit when attachment hydration fails."""
    bot = _make_bot(tmp_path)

    with (
        patch("mindroom.inbound_turn_normalizer.download_image", new=AsyncMock(return_value=None)),
        patch("mindroom.inbound_turn_normalizer.emit_elapsed_timing") as mock_emit,
        pytest.raises(RuntimeError, match="Failed to download image"),
    ):
        await bot._inbound_turn_normalizer.register_batch_media_attachments(
            BatchMediaAttachmentRequest(
                room_id="!room:localhost",
                thread_id="$thread",
                media_events=[_image_event(event_id="$img1")],
            ),
        )

    mock_emit.assert_called_once()
    assert mock_emit.call_args.args[0] == "response_payload.register_batch_media_attachments"
    assert isinstance(mock_emit.call_args.args[1], float)
    assert mock_emit.call_args.kwargs == {
        "room_id": "!room:localhost",
        "thread_id": "$thread",
        "outcome": "failed",
        "media_event_count": 1,
        "image_event_count": 1,
        "file_or_video_event_count": 0,
        "attachment_count": 0,
        "fallback_image_count": 0,
    }


@pytest.mark.asyncio
async def test_dispatch_payload_registers_unregistered_image_from_thread_history(tmp_path: Path) -> None:
    """Prior thread images without MindRoom metadata should become context attachments."""
    bot = _make_bot(tmp_path)
    image_event = _image_event(event_id="$img-history", thread_id="$thread")
    image_content = image_event.source["content"]
    assert isinstance(image_content, dict)
    history_image = ResolvedVisibleMessage(
        sender=image_event.sender,
        body=image_event.body,
        timestamp=1000,
        event_id=image_event.event_id,
        content=image_content,
        thread_id="$thread",
        latest_event_id=image_event.event_id,
    )
    download_response = MagicMock(spec=nio.DownloadResponse)
    download_response.body = b"\x89PNG\r\n\x1a\npayload"
    bot.client.download = AsyncMock(return_value=download_response)

    with patch("mindroom.inbound_turn_normalizer.resolve_thread_attachment_ids", new=AsyncMock(return_value=[])):
        payload = await bot._inbound_turn_normalizer.build_dispatch_payload_with_attachments(
            DispatchPayloadWithAttachmentsRequest(
                room_id="!room:localhost",
                prompt="@test_agent see above",
                current_attachment_ids=[],
                thread_id="$thread",
                media_thread_id="$thread",
                thread_history=[history_image],
            ),
        )

    attachment_id = _attachment_id_for_event("$img-history")
    assert payload.attachment_ids == [attachment_id]
    # History attachments remain ID-only, so the current-turn payload carries
    # neither the attachment prompt nor inline media for them.
    assert payload.model_prompt is None
    assert payload.media.images == ()
    assert payload.media.audio == ()
    assert payload.media.files == ()
    assert payload.media.videos == ()
    record = load_attachment(bot.storage_path, attachment_id)
    assert record is not None
    assert record.source_event_id == "$img-history"
    assert record.thread_id == "$thread"


@pytest.mark.asyncio
async def test_trusted_current_attachment_ids_bypass_final_thread_filter(tmp_path: Path) -> None:
    """Current-turn trusted attachments should survive when final dispatch root differs."""
    bot = _make_bot(tmp_path)
    media_path = tmp_path / "voice.ogg"
    media_path.write_bytes(b"voice-bytes")
    attachment = register_local_attachment(
        bot.storage_path,
        media_path,
        kind="audio",
        attachment_id="voice-attachment",
        mime_type="audio/ogg",
        room_id="!room:localhost",
        thread_id="$voice-root",
        source_event_id="$voice-root",
        sender="@user:localhost",
    )
    assert attachment is not None

    payload = await bot._inbound_turn_normalizer.build_dispatch_payload_with_attachments(
        DispatchPayloadWithAttachmentsRequest(
            room_id="!room:localhost",
            prompt="voice plus later text",
            current_attachment_ids=["voice-attachment"],
            trusted_current_attachment_ids=["voice-attachment"],
            thread_id="$typed-root",
            media_thread_id="$typed-root",
            thread_history=[],
        ),
    )

    assert payload.attachment_ids == ["voice-attachment"]
    assert len(payload.media.audio) == 1


@pytest.mark.asyncio
async def test_flush_logs_failed_outcome_when_dispatch_batch_raises() -> None:
    """Flush telemetry should not report success when dispatch_batch raises."""
    room = _make_room()

    async def failing_dispatch_batch(_batch: object) -> None:
        msg = "boom"
        raise RuntimeError(msg)

    gate = CoalescingGate(
        dispatch_turn=failing_dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )

    with patch("mindroom.coalescing.gate.emit_elapsed_timing") as mock_emit:
        await _admit_ready(
            gate,
            CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost")),
            make_pending_event(
                _text_event(event_id="$m1", body="first"),
                room,
                source_kind="message",
            ),
        )
        await gate.drain_all()
        assert _coalescing_gate_is_idle(gate)

    flush_calls = [call for call in mock_emit.call_args_list if call.args and call.args[0] == "coalescing_gate.flush"]
    assert len(flush_calls) == 1
    assert flush_calls[0].kwargs["outcome"] == "failed"


@pytest.mark.asyncio
async def test_coalescing_enqueue_logs_pending_count() -> None:
    """Coalescing enqueue diagnostics should identify the pending scope."""
    room = _make_room()
    gate = CoalescingGate(
        dispatch_turn=AsyncMock(),
        debounce_seconds=lambda: 10.0,
        is_shutting_down=lambda: False,
    )

    with patch("mindroom.coalescing.gate.logger.info") as mock_info:
        await _admit_ready(
            gate,
            CoalescingKey("!room:localhost", "$thread", RequesterCoalescingOwner("@user:localhost")),
            make_pending_event(
                _text_event(event_id="$m1", body="first"),
                room,
                source_kind="message",
            ),
        )

    await gate.drain_all()
    enqueue_call = next(call for call in mock_info.call_args_list if call.args == ("coalescing_gate_message_enqueued",))
    assert enqueue_call.kwargs["pending_count"] == 1
    assert enqueue_call.kwargs["event_id"] == "$m1"
    assert enqueue_call.kwargs["room_id"] == "!room:localhost"
    assert enqueue_call.kwargs["thread_id"] == "$thread"


@pytest.mark.asyncio
async def test_slow_coalescing_flush_warns_with_correlation_metadata() -> None:
    """Slow flush diagnostics should carry event, room, and thread identifiers."""
    room = _make_room()
    gate = CoalescingGate(
        dispatch_turn=AsyncMock(),
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )
    with (
        patch("mindroom.coalescing.gate._COALESCING_FLUSH_WARNING_SECONDS", 0.0),
        patch("mindroom.coalescing.gate.logger.warning") as mock_warning,
    ):
        await _admit_ready(
            gate,
            CoalescingKey("!room:localhost", "$thread", RequesterCoalescingOwner("@user:localhost")),
            make_pending_event(
                _text_event(event_id="$m1", body="first"),
                room,
                source_kind="message",
            ),
        )
        await _wait_for(lambda: _coalescing_gate_is_idle(gate))

    mock_warning.assert_called_once()
    assert mock_warning.call_args.args == ("coalescing_gate_flush_slow",)
    assert mock_warning.call_args.kwargs["duration_ms"] >= 0.0
    assert mock_warning.call_args.kwargs["source_event_ids"] == ["$m1"]
    assert mock_warning.call_args.kwargs["room_id"] == "!room:localhost"
    assert mock_warning.call_args.kwargs["thread_id"] == "$thread"
    assert mock_warning.call_args.kwargs["outcome"] == "dispatched"


@pytest.mark.asyncio
async def test_timer_flush_logs_dispatch_failure_without_unhandled_task() -> None:
    """Timer callbacks should consume dispatch failures instead of leaking task exceptions."""
    room = _make_room()
    loop = asyncio.get_running_loop()
    loop_exceptions: list[dict[str, object]] = []
    previous_exception_handler = loop.get_exception_handler()

    async def failing_dispatch_batch(_batch: object) -> None:
        msg = "boom"
        raise RuntimeError(msg)

    gate = CoalescingGate(
        dispatch_turn=failing_dispatch_batch,
        debounce_seconds=lambda: 0.01,
        is_shutting_down=lambda: False,
    )

    def capture_loop_exception(_loop: asyncio.AbstractEventLoop, context: dict[str, object]) -> None:
        loop_exceptions.append(context)

    loop.set_exception_handler(capture_loop_exception)
    try:
        with patch("mindroom.coalescing.gate.logger.exception") as mock_exception:
            await _admit_ready(
                gate,
                CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost")),
                make_pending_event(
                    _text_event(event_id="$m1", body="first"),
                    room,
                    source_kind="message",
                ),
            )
            await _wait_for(lambda: mock_exception.called)
    finally:
        loop.set_exception_handler(previous_exception_handler)

    assert loop_exceptions == []
    mock_exception.assert_called_once()
    assert mock_exception.call_args.args == ("Coalescing drain failed",)
    assert mock_exception.call_args.kwargs["exception_type"] == "RuntimeError"
    assert mock_exception.call_args.kwargs["error_message"] == "Coalesced dispatch failed."
    assert "pending_count" in mock_exception.call_args.kwargs
    assert "oldest_pending_age_ms" in mock_exception.call_args.kwargs
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_shutdown_admission_refusal_does_not_format_coalescing_traceback() -> None:
    """A fenced dispatch during shutdown is expected recovery work, not an exception storm."""
    room = _make_room()
    failure_handoffs: list[tuple[str, ...]] = []

    async def refused_dispatch_turn(_turn: object) -> None:
        raise ResponseAdmissionRefusedError

    gate = CoalescingGate(
        dispatch_turn=refused_dispatch_turn,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: True,
        on_dispatch_failure=lambda _room_id, source_event_ids: failure_handoffs.append(source_event_ids),
    )

    with patch("mindroom.coalescing.gate.logger.exception") as mock_exception:
        await _admit_ready(
            gate,
            CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost")),
            make_pending_event(
                _text_event(event_id="$m1", body="first"),
                room,
                source_kind="message",
            ),
        )
        await _wait_for(lambda: _coalescing_gate_is_idle(gate))

    mock_exception.assert_not_called()
    assert failure_handoffs == [("$m1",)]
    assert not gate.has_pending_source_event("$m1")


@pytest.mark.asyncio
async def test_dispatch_failure_handoff_runs_after_gate_releases_exact_sources() -> None:
    """Failed deferred sources must reach durable retry ownership after gate cleanup."""
    room = _make_room()
    failure_handoffs: list[tuple[str, tuple[str, ...]]] = []
    source_owned_during_handoff: list[bool] = []
    handoff_complete = asyncio.Event()

    async def failing_dispatch_batch(_batch: object) -> None:
        msg = "boom"
        raise RuntimeError(msg)

    def on_dispatch_failure(room_id: str, source_event_ids: tuple[str, ...]) -> None:
        failure_handoffs.append((room_id, source_event_ids))
        source_owned_during_handoff.extend(gate.has_pending_source_event(event_id) for event_id in source_event_ids)
        handoff_complete.set()

    gate = CoalescingGate(
        dispatch_turn=failing_dispatch_batch,
        debounce_seconds=lambda: 0.01,
        is_shutting_down=lambda: False,
        on_dispatch_failure=on_dispatch_failure,
    )

    await _admit_ready(
        gate,
        CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost")),
        make_pending_event(
            _text_event(event_id="$m1", body="first"),
            room,
            source_kind="message",
        ),
    )
    await asyncio.wait_for(handoff_complete.wait(), timeout=1)

    assert failure_handoffs == [("!room:localhost", ("$m1",))]
    assert source_owned_during_handoff == [False]


@pytest.mark.asyncio
async def test_failed_drain_does_not_poison_future_ingress() -> None:
    """A failed drain should log, clean up, and allow later events to dispatch."""
    room = _make_room()
    dispatched_source_event_ids: list[list[str]] = []

    async def dispatch_batch(batch: PreparedTurn) -> None:
        source_event_ids = list(batch.handled_turn.source_event_ids)
        if source_event_ids == ["$m1"]:
            msg = "boom"
            raise RuntimeError(msg)
        dispatched_source_event_ids.append(source_event_ids)

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )

    with patch("mindroom.coalescing.gate.logger.exception") as mock_exception:
        await _admit_ready(
            gate,
            CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost")),
            make_pending_event(
                _text_event(event_id="$m1", body="first"),
                room,
                source_kind="message",
            ),
        )
        await _wait_for(lambda: mock_exception.called)

    assert _coalescing_gate_is_idle(gate)

    await _admit_ready(
        gate,
        CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost")),
        make_pending_event(
            _text_event(event_id="$m2", body="second"),
            room,
            source_kind="message",
        ),
    )
    await _wait_for(lambda: dispatched_source_event_ids == [["$m2"]])

    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_failed_drain_dispatches_buffered_ingress_without_waiting_for_another_event() -> None:
    """Ingress buffered behind a failed dispatch should get its own follow-up drain."""
    room = _make_room()
    entered_first_dispatch = asyncio.Event()
    release_first_dispatch = asyncio.Event()
    dispatched_source_event_ids: list[list[str]] = []

    async def dispatch_batch(batch: PreparedTurn) -> None:
        source_event_ids = list(batch.handled_turn.source_event_ids)
        if source_event_ids == ["$m1"]:
            entered_first_dispatch.set()
            await release_first_dispatch.wait()
            msg = "boom"
            raise RuntimeError(msg)
        dispatched_source_event_ids.append(source_event_ids)

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )

    with patch("mindroom.coalescing.gate.logger.exception") as mock_exception:
        await _admit_ready(
            gate,
            CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost")),
            make_pending_event(
                _text_event(event_id="$m1", body="first"),
                room,
                source_kind="message",
            ),
        )
        await entered_first_dispatch.wait()
        await _admit_ready(
            gate,
            CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost")),
            make_pending_event(
                _text_event(event_id="$m2", body="second"),
                room,
                source_kind="message",
            ),
        )

        release_first_dispatch.set()
        await _wait_for(lambda: mock_exception.called)
        await _wait_for(lambda: dispatched_source_event_ids == [["$m2"]])

    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_cancelled_drain_cleans_state_for_later_message() -> None:
    """A cancelled same-thread dispatch should not prevent a fresh later drain."""
    room = _make_room()
    entered_first_dispatch = asyncio.Event()
    never_release = asyncio.Event()
    dispatched_source_event_ids: list[list[str]] = []

    async def dispatch_batch(batch: PreparedTurn) -> None:
        source_event_ids = list(batch.handled_turn.source_event_ids)
        dispatched_source_event_ids.append(source_event_ids)
        if source_event_ids == ["$m1"]:
            entered_first_dispatch.set()
            await never_release.wait()

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )

    await _admit_ready(
        gate,
        CoalescingKey("!room:localhost", "$thread", RequesterCoalescingOwner("@user:localhost")),
        make_pending_event(
            _text_event(event_id="$m1", body="first", thread_id="$thread"),
            room,
            source_kind="message",
        ),
    )
    await entered_first_dispatch.wait()

    drain_task = next(iter(gate._gates.values())).drain_task
    assert drain_task is not None
    drain_task.cancel()
    await asyncio.gather(drain_task, return_exceptions=True)

    assert _coalescing_gate_is_idle(gate)

    await _admit_ready(
        gate,
        CoalescingKey("!room:localhost", "$thread", RequesterCoalescingOwner("@user:localhost")),
        make_pending_event(
            _text_event(event_id="$m2", body="second", thread_id="$thread"),
            room,
            source_kind="message",
        ),
    )
    await _wait_for(lambda: dispatched_source_event_ids == [["$m1"], ["$m2"]])

    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_cancelled_drain_dispatches_buffered_ingress_without_waiting_for_another_event() -> None:
    """Same-thread ingress buffered behind cancellation should get its own follow-up drain."""
    room = _make_room()
    entered_first_dispatch = asyncio.Event()
    never_release = asyncio.Event()
    dispatched_source_event_ids: list[list[str]] = []

    async def dispatch_batch(batch: PreparedTurn) -> None:
        source_event_ids = list(batch.handled_turn.source_event_ids)
        dispatched_source_event_ids.append(source_event_ids)
        if source_event_ids == ["$m1"]:
            entered_first_dispatch.set()
            await never_release.wait()

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )

    await _admit_ready(
        gate,
        CoalescingKey("!room:localhost", "$thread", RequesterCoalescingOwner("@user:localhost")),
        make_pending_event(
            _text_event(event_id="$m1", body="first", thread_id="$thread"),
            room,
            source_kind="message",
        ),
    )
    await entered_first_dispatch.wait()
    await _admit_ready(
        gate,
        CoalescingKey("!room:localhost", "$thread", RequesterCoalescingOwner("@user:localhost")),
        make_pending_event(
            _text_event(event_id="$m2", body="second", thread_id="$thread"),
            room,
            source_kind="message",
        ),
    )

    drain_task = next(iter(gate._gates.values())).drain_task
    assert drain_task is not None
    drain_task.cancel()
    await asyncio.gather(drain_task, return_exceptions=True)
    await _wait_for(lambda: dispatched_source_event_ids == [["$m1"], ["$m2"]])

    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_coalescing_drain_logs_lifecycle_metadata() -> None:
    """Drain diagnostics should include enqueue, start, finish, count, and age fields."""
    room = _make_room()
    gate = CoalescingGate(
        dispatch_turn=AsyncMock(),
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )

    with patch("mindroom.coalescing.gate.logger.debug") as mock_debug:
        await _admit_ready(
            gate,
            CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost")),
            make_pending_event(
                _text_event(event_id="$m1", body="first"),
                room,
                source_kind="message",
            ),
        )
        await _wait_for(lambda: _coalescing_gate_is_idle(gate))

    debug_events = [call.args[0] for call in mock_debug.call_args_list if call.args]
    assert "coalescing_gate_enqueue" in debug_events
    assert "coalescing_drain_start" in debug_events
    assert "coalescing_drain_finish" in debug_events
    for event_name in ("coalescing_gate_enqueue", "coalescing_drain_start", "coalescing_drain_finish"):
        event_call = next(call for call in mock_debug.call_args_list if call.args and call.args[0] == event_name)
        assert "pending_count" in event_call.kwargs
        assert "oldest_pending_age_ms" in event_call.kwargs
    enqueue_call = next(
        call for call in mock_debug.call_args_list if call.args and call.args[0] == "coalescing_gate_enqueue"
    )
    assert "duration_ms" in enqueue_call.kwargs


@pytest.mark.asyncio
async def test_stop_drains_pending_debounce_tasks(tmp_path: Path) -> None:
    """Drain pending debounce tasks when a bot is cleaned up."""
    bot = _make_bot(tmp_path, debounce_ms=1000)
    bot.client = AsyncMock()
    room = _make_room()
    event = _image_event(event_id="$m1")

    with (
        patch.object(TurnDispatcher, "dispatch_turn", new=AsyncMock()) as mock_dispatch,
        patch("mindroom.bot.wait_for_background_tasks", new=AsyncMock()),
    ):
        await _enqueue_for_dispatch(
            bot,
            event,
            room,
            source_kind="image",
            requester_user_id="@user:localhost",
        )
        await _wait_for(lambda: not _coalescing_gate_is_idle(bot._coalescing_gate))

        await bot.stop()

    mock_dispatch.assert_awaited_once()
    assert _coalescing_gate_is_idle(bot._coalescing_gate)


@pytest.mark.asyncio
async def test_turn_store_marks_all_batch_event_ids(tmp_path: Path) -> None:
    """Mark every source event ID from a coalesced batch as responded."""
    bot = _make_bot(tmp_path, debounce_ms=250)
    room = _make_room()
    first = _text_event(event_id="$m1", body="first", server_timestamp=1000, thread_id="$thread")
    second = _text_event(event_id="$m2", body="second", server_timestamp=1001, thread_id="$thread")
    dispatch = _prepared_dispatch(event_id="$m2")
    send_response = AsyncMock(return_value="$placeholder")
    generate_response = AsyncMock(return_value="$response")
    install_send_response_mock(bot, send_response)
    install_generate_response_mock(bot, generate_response)

    with (
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=AsyncMock(return_value=dispatch),
        ),
        patch.object(bot._turn_policy, "plan_turn", new=AsyncMock(return_value=_respond_dispatch_plan())),
        patch.object(
            bot._inbound_turn_normalizer,
            "build_dispatch_payload_with_attachments",
            new=AsyncMock(return_value=DispatchPayload(prompt="combined")),
        ),
        patch.object(ResponsePayloadPreparer, "_log_dispatch_latency"),
    ):
        await _enqueue_for_dispatch(
            bot,
            first,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        await _enqueue_for_dispatch(
            bot,
            second,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        await drain_coalescing(bot)

    assert await bot._turn_store.is_handled(room.room_id, "$m1")
    assert await bot._turn_store.is_handled(room.room_id, "$m2")
    turn_record = await bot._turn_store.get_turn_record("$m1")
    assert turn_record is not None
    assert turn_record.source_event_ids == ("$m1", "$m2")
    assert turn_record.anchor_event_id == "$m2"


@pytest.mark.asyncio
async def test_zero_debounce_dispatches_immediately(tmp_path: Path) -> None:
    """A zero debounce window should dispatch each message without delay."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room()
    event = _text_event(event_id="$m1", body="immediate")
    calls: list[tuple[str, list[str]]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events, handled_turn
        calls.append((dispatched_event.body, _handled_turn_source_event_ids(handled_turn)))

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await _enqueue_for_dispatch(
            bot,
            event,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        await _wait_for(lambda: len(calls) == 1)

    assert calls == [("immediate", ["$m1"])]
    assert _coalescing_gate_is_idle(bot._coalescing_gate)


@pytest.mark.asyncio
async def test_multiple_commands_each_dispatch_independently(tmp_path: Path) -> None:
    """Each command dispatches as its own solo control input even when sent rapidly."""
    bot = _make_bot(tmp_path, debounce_ms=60_000)
    room = _make_room()
    first_cmd = _text_event(event_id="$c1", body="!help", server_timestamp=1000)
    second_cmd = _text_event(event_id="$c2", body="!list_schedules", server_timestamp=1001)
    calls: list[tuple[str, list[str]]] = []

    async def record_dispatch(
        _room: nio.MatrixRoom,
        dispatched_event: nio.RoomMessageText,
        _requester_user_id: str,
        *,
        media_events: list[object] | None = None,
        handled_turn: TurnRecord | None = None,
        **_metadata: object,
    ) -> None:
        _ = media_events, handled_turn
        calls.append((dispatched_event.body, _handled_turn_source_event_ids(handled_turn)))

    with patch.object(
        TurnDispatcher,
        "dispatch_turn",
        new=AsyncMock(side_effect=prepared_turn_recorder(record_dispatch)),
    ):
        await bot._turn_ingress.handle_text_event(room, first_cmd)
        await bot._turn_ingress.handle_text_event(room, second_cmd)

    assert calls == [
        ("!help", ["$c1"]),
        ("!list_schedules", ["$c2"]),
    ]


@pytest.mark.asyncio
async def test_gate_entry_removed_after_dispatch_with_no_pending(tmp_path: Path) -> None:
    """A gate entry should be cleaned up once dispatch completes with no new pending."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    event = _text_event(event_id="$m1", body="hello")

    with patch.object(TurnDispatcher, "dispatch_turn", new=AsyncMock()):
        assert _coalescing_gate_is_idle(bot._coalescing_gate)
        await _enqueue_for_dispatch(
            bot,
            event,
            room,
            source_kind="message",
            requester_user_id="@user:localhost",
        )
        await _wait_for(lambda: _coalescing_gate_is_idle(bot._coalescing_gate))

    assert _coalescing_gate_is_idle(bot._coalescing_gate)


# ---------------------------------------------------------------------------
# BLOCKER 1 regression: thread-history guard for backlog/replay scenarios
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_backlog_replay_skips_older_message_when_newer_exists(tmp_path: Path) -> None:
    """Skip an older message during backlog replay when a newer unresponded message exists."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    older_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$m1",
        body="old",
        source={"content": {"msgtype": "m.text", "body": "old"}},
        server_timestamp=1000,
    )
    dispatch = _prepared_dispatch(event_id="$m1", body="old")

    # Thread history already contains a newer unresponded message from the same sender, which the journal still owes
    newer_msg = ResolvedVisibleMessage(
        sender="@user:localhost",
        body="newer",
        timestamp=2000,
        event_id="$m2",
        content={"body": "newer"},
        thread_id=None,
        latest_event_id="$m2",
    )
    dispatch.context.thread_history = [newer_msg]
    await _admit_visible_message(bot, newer_msg)

    action_mock = AsyncMock()
    with (
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=AsyncMock(return_value=dispatch),
        ),
        patch.object(bot._turn_policy, "plan_turn", new=action_mock),
    ):
        await dispatch_test_turn(bot._turn_dispatcher, room, older_event, "@user:localhost")

    # Older message should be skipped — resolve_dispatch_action never called
    action_mock.assert_not_awaited()
    assert not await bot._turn_store.is_handled(room.room_id, "$m1")


_SourceOwnership = Literal["single", "mixed", "absent", "partial"]


def _coalesced_ownership_record(ownership: _SourceOwnership) -> TurnRecord:
    """Build the persisted coalesced record for one source-ownership shape.

    ``absent`` models a record written before ``source_event_metadata`` existed, which still
    decodes because the ledger schema version never changed. ``partial`` models a map missing one
    source's entry.
    """
    if ownership == "absent":
        record = TurnRecord.create(["$alice", "$bob"])
        assert record.source_event_metadata is None
        return record
    alice_metadata = SourceEventMetadata(
        sender="@alice:localhost" if ownership == "mixed" else "@bob:localhost",
        timestamp_ms=1000,
    )
    bob_metadata = SourceEventMetadata(sender="@bob:localhost", timestamp_ms=2000)
    record = TurnRecord.create(
        ["$alice", "$bob"],
        source_event_metadata=(
            {"$bob": bob_metadata} if ownership == "partial" else {"$alice": alice_metadata, "$bob": bob_metadata}
        ),
    )
    assert record.source_event_metadata is not None
    assert set(record.source_event_metadata) == ({"$bob"} if ownership == "partial" else {"$alice", "$bob"})
    return record


@pytest.mark.asyncio
@pytest.mark.parametrize("degraded", [False, True])
@pytest.mark.parametrize("ownership", get_args(_SourceOwnership))
async def test_backlog_replay_respects_coalesced_source_ownership(
    tmp_path: Path,
    *,
    degraded: bool,
    ownership: _SourceOwnership,
) -> None:
    """A newer requester turn supersedes a coalesced batch only when every replayable source is theirs.

    Sources the record cannot attribute — metadata absent entirely, or missing for one source — fail
    closed, because whole-turn suppression would settle another requester's message without a reply.
    """
    bot = _make_bot(tmp_path)
    room = _make_room()
    primary_event = PreparedIngress(
        sender="@bob:localhost",
        event_id="$bob",
        body="bob",
        source={"content": {"msgtype": "m.text", "body": "bob"}},
        server_timestamp=2000,
    )
    dispatch = _prepared_dispatch(
        event_id="$bob",
        requester_user_id="@bob:localhost",
        body="bob",
        thread_id="$thread",
    )
    newer_bob_message = ResolvedVisibleMessage(
        sender="@bob:localhost",
        body="newer bob",
        timestamp=3000,
        event_id="$newer-bob",
        content={"body": "newer bob"},
        thread_id="$thread",
        latest_event_id="$newer-bob",
    )
    if degraded:
        degraded_history = ThreadHistoryResult(
            [newer_bob_message],
            is_full_history=False,
            diagnostics={
                THREAD_HISTORY_SOURCE_DIAGNOSTIC: THREAD_HISTORY_SOURCE_DEGRADED,
                THREAD_HISTORY_DEGRADED_DIAGNOSTIC: True,
            },
        )
        dispatch.context.thread_history = degraded_history
    else:
        dispatch.context.thread_history = [newer_bob_message]
    await _admit_visible_message(bot, newer_bob_message)
    pending_turns = _watch_pending_turns(bot)
    handled_turn = _coalesced_ownership_record(ownership)
    superseded = ownership == "single"

    plan_calls: list[PreparedDispatch] = []

    async def prepare_dispatch(*_args: object, **_kwargs: object) -> object:
        return dispatch

    async def plan_turn(
        _room: object,
        prepared_dispatch: PreparedDispatch,
        **_kwargs: object,
    ) -> DispatchPlan:
        plan_calls.append(prepared_dispatch)
        return DispatchPlan(kind="ignore")

    with (
        capture_logs() as captured_logs,
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=prepare_dispatch,
        ),
        patch.object(bot._turn_policy, "plan_turn", new=plan_turn),
    ):
        await dispatch_test_turn(
            bot._turn_dispatcher,
            room,
            primary_event,
            "@bob:localhost",
            handled_turn=handled_turn,
        )

    assert plan_calls == ([] if superseded else [dispatch])
    assert not any(
        log.get("event") == "Thread replay guard degraded; proceeding without negative newer-message proof"
        for log in captured_logs
    )
    if degraded and superseded:
        assert pending_turns.calls == [(room.room_id, "$thread", 2000, "$bob")]
    else:
        assert pending_turns.calls == []
    assert not await bot._turn_store.is_handled(room.room_id, "$alice")
    assert not await bot._turn_store.is_handled(room.room_id, "$bob")


@pytest.mark.asyncio
@pytest.mark.parametrize("include_physical_metadata", [False, True])
async def test_backlog_replay_fails_closed_when_physical_source_collides_with_alias(
    tmp_path: Path,
    *,
    include_physical_metadata: bool,
) -> None:
    """A relay alias cannot hide a differently owned physical source during whole-turn suppression."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    relay_event_id = "$relay"
    human_event_id = "$human"
    primary_event = PreparedIngress(
        sender="@bob:localhost",
        event_id=relay_event_id,
        body="relay",
        source={"content": {"msgtype": "m.text", "body": "relay"}},
        server_timestamp=1000,
    )
    dispatch = _prepared_dispatch(
        event_id=relay_event_id,
        requester_user_id="@bob:localhost",
        body="relay",
        thread_id="$thread",
    )
    dispatch.context.thread_history = [
        ResolvedVisibleMessage(
            sender="@bob:localhost",
            body="newer bob",
            timestamp=3000,
            event_id="$newer-bob",
            content={"body": "newer bob"},
            thread_id="$thread",
            latest_event_id="$newer-bob",
        ),
    ]
    await _admit_visible_message(bot, dispatch.context.thread_history[0])
    source_event_metadata = {
        relay_event_id: SourceEventMetadata(
            sender="@bob:localhost",
            discovery_event_id=human_event_id,
        ),
    }
    if include_physical_metadata:
        source_event_metadata[human_event_id] = SourceEventMetadata(sender="@alice:localhost")
    handled_turn = TurnRecord.create(
        [relay_event_id, human_event_id],
        source_event_metadata=source_event_metadata,
        requester_id="@bob:localhost",
    )
    plan_turn = AsyncMock(return_value=DispatchPlan(kind="ignore"))

    with (
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=AsyncMock(return_value=dispatch),
        ),
        patch.object(bot._turn_policy, "plan_turn", new=plan_turn),
    ):
        await dispatch_test_turn(
            bot._turn_dispatcher,
            room,
            primary_event,
            "@bob:localhost",
            handled_turn=handled_turn,
        )

    plan_turn.assert_awaited_once()
    assert not await bot._turn_store.is_handled(room.room_id, relay_event_id)
    assert not await bot._turn_store.is_handled(room.room_id, human_event_id)


@pytest.mark.asyncio
async def test_backlog_replay_degraded_thread_history_uses_pending_journal_event_positive_proof(
    tmp_path: Path,
) -> None:
    """Degraded empty thread history must not prove that no newer thread message exists."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    older_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$m1",
        body="old",
        source={"content": {"msgtype": "m.text", "body": "old"}},
        server_timestamp=1000,
    )
    dispatch = _prepared_dispatch(event_id="$m1", body="old", thread_id="$thread")
    degraded_history = ThreadHistoryResult(
        [],
        is_full_history=False,
        diagnostics={
            THREAD_HISTORY_SOURCE_DIAGNOSTIC: THREAD_HISTORY_SOURCE_DEGRADED,
            THREAD_HISTORY_DEGRADED_DIAGNOSTIC: True,
        },
    )
    dispatch.context.am_i_mentioned = False
    dispatch.context.thread_history = degraded_history
    dispatch.context.requires_model_history_refresh = True
    newer_event_source = {
        "event_id": "$m2",
        "sender": "@user:localhost",
        "origin_server_ts": 2000,
        "room_id": room.room_id,
        "type": "m.room.message",
        "content": {
            "msgtype": "m.text",
            "body": "newer",
            "m.relates_to": {"rel_type": "m.thread", "event_id": "$thread"},
        },
    }
    await _admit_pending_thread_event(bot, newer_event_source)
    pending_turns = _watch_pending_turns(bot)

    action_mock = AsyncMock()
    history_guard = MagicMock(wraps=bot._turn_dispatcher._has_newer_unresponded_in_thread)
    with (
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=AsyncMock(return_value=dispatch),
        ),
        patch.object(bot._turn_dispatcher, "_has_newer_unresponded_in_thread", new=history_guard),
        patch.object(bot._turn_policy, "plan_turn", new=action_mock),
    ):
        await dispatch_test_turn(bot._turn_dispatcher, room, older_event, "@user:localhost")

    history_guard.assert_not_called()
    assert pending_turns.calls == [(room.room_id, "$thread", 1000, "$m1")]
    action_mock.assert_not_awaited()
    assert not await bot._turn_store.is_handled(room.room_id, "$m1")


@pytest.mark.asyncio
async def test_backlog_replay_degraded_thread_history_ignores_equal_timestamp_pending_event(
    tmp_path: Path,
) -> None:
    """Journal replay proof must be strictly newer, matching the full-history guard."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    older_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$m1",
        body="old",
        source={"content": {"msgtype": "m.text", "body": "old"}},
        server_timestamp=1000,
    )
    dispatch = _prepared_dispatch(event_id="$m1", body="old", thread_id="$thread")
    degraded_history = ThreadHistoryResult(
        [],
        is_full_history=False,
        diagnostics={
            THREAD_HISTORY_SOURCE_DIAGNOSTIC: THREAD_HISTORY_SOURCE_DEGRADED,
            THREAD_HISTORY_DEGRADED_DIAGNOSTIC: True,
        },
    )
    dispatch.context.am_i_mentioned = False
    dispatch.context.thread_history = degraded_history
    dispatch.context.requires_model_history_refresh = True
    same_timestamp_event_source = {
        "event_id": "$m2",
        "sender": "@user:localhost",
        "origin_server_ts": 1000,
        "room_id": room.room_id,
        "type": "m.room.message",
        "content": {
            "msgtype": "m.text",
            "body": "same millisecond",
            "m.relates_to": {"rel_type": "m.thread", "event_id": "$thread"},
        },
    }
    await _admit_pending_thread_event(bot, same_timestamp_event_source)
    pending_turns = _watch_pending_turns(bot)

    action_mock = AsyncMock(return_value=DispatchPlan(kind="ignore"))
    history_guard = MagicMock(wraps=bot._turn_dispatcher._has_newer_unresponded_in_thread)
    with (
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=AsyncMock(return_value=dispatch),
        ),
        patch.object(bot._turn_dispatcher, "_has_newer_unresponded_in_thread", new=history_guard),
        patch.object(bot._turn_policy, "plan_turn", new=action_mock),
    ):
        await dispatch_test_turn(bot._turn_dispatcher, room, older_event, "@user:localhost")

    history_guard.assert_not_called()
    assert pending_turns.calls == [(room.room_id, "$thread", 1000, "$m1")]
    action_mock.assert_awaited_once()
    assert not await bot._turn_store.is_handled(room.room_id, "$m1")


@pytest.mark.asyncio
async def test_backlog_replay_degraded_thread_history_counts_trusted_voice_command_body(tmp_path: Path) -> None:
    """Journal voice transcripts that parse like commands should still count as requester turns."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    older_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$m1",
        body="old",
        source={"content": {"msgtype": "m.text", "body": "old"}},
        server_timestamp=1000,
    )
    dispatch = _prepared_dispatch(event_id="$m1", body="old", thread_id="$thread")
    degraded_history = ThreadHistoryResult(
        [],
        is_full_history=False,
        diagnostics={
            THREAD_HISTORY_SOURCE_DIAGNOSTIC: THREAD_HISTORY_SOURCE_DEGRADED,
            THREAD_HISTORY_DEGRADED_DIAGNOSTIC: True,
        },
    )
    dispatch.context.am_i_mentioned = False
    dispatch.context.thread_history = degraded_history
    dispatch.context.requires_model_history_refresh = True
    newer_voice_event_source = {
        "event_id": "$m2",
        "sender": bot.agent_user.user_id,
        "origin_server_ts": 2000,
        "room_id": room.room_id,
        "type": "m.room.message",
        "content": {
            "msgtype": "m.text",
            "body": "!help",
            SOURCE_KIND_KEY: "voice",
            ORIGINAL_SENDER_KEY: "@user:localhost",
            "m.relates_to": {"rel_type": "m.thread", "event_id": "$thread"},
        },
    }
    await _admit_pending_thread_event(bot, newer_voice_event_source)

    action_mock = AsyncMock()
    with (
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=AsyncMock(return_value=dispatch),
        ),
        patch.object(bot._turn_policy, "plan_turn", new=action_mock),
    ):
        await dispatch_test_turn(bot._turn_dispatcher, room, older_event, "@user:localhost")

    action_mock.assert_not_awaited()
    assert not await bot._turn_store.is_handled(room.room_id, "$m1")


@pytest.mark.asyncio
async def test_replay_guard_does_not_supersede_non_interactive_origin_turns() -> None:
    """Replay suppression is gated by turn-origin policy, not just sender/timestamp matching."""
    older_event = PreparedIngress(
        sender="@mindroom_general:localhost",
        event_id="$managed",
        body="internal status",
        source={"content": {"msgtype": "m.text", "body": "internal status"}},
        server_timestamp=1000,
    )
    newer_msg = ResolvedVisibleMessage(
        sender="@mindroom_general:localhost",
        body="newer internal status",
        timestamp=2000,
        event_id="$managed-newer",
        content={"body": "newer internal status"},
        thread_id="$thread",
        latest_event_id="$managed-newer",
    )

    should_skip = await has_newer_unresponded_in_thread(
        older_event,
        ("@mindroom_general:localhost", None),
        [newer_msg],
        may_be_superseded_by_newer_requester_turn=False,
        pending_turns=_journal_owing_every_event(),
        classify=lambda sender, _source: make_ingress_facts(sender, sender_entity_name="general"),
        is_handled=AsyncMock(return_value=frozenset()),
        for_another_participant=AsyncMock(return_value=False),
        has_command_claim=AsyncMock(return_value=False),
        logger=MagicMock(),
    )

    assert not should_skip


@pytest.mark.asyncio
async def test_full_history_replay_guard_ignores_visible_router_voice_echo() -> None:
    """Visible router voice echoes must not suppress the canonical voice turn in full history."""
    older_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$voice",
        body="check my calendar",
        source={"content": {"msgtype": "m.text", "body": "check my calendar", SOURCE_KIND_KEY: "voice"}},
        server_timestamp=1000,
    )
    visible_echo = ResolvedVisibleMessage(
        sender="@mindroom_router:localhost",
        body="check my calendar",
        timestamp=2000,
        event_id="$visible_echo",
        content={
            "msgtype": "m.text",
            "body": "check my calendar",
            SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
            ORIGINAL_SENDER_KEY: "@user:localhost",
            VISIBLE_ROUTER_VOICE_ECHO_KEY: True,
        },
        thread_id="$thread",
        latest_event_id="$visible_echo",
    )

    should_skip = await has_newer_unresponded_in_thread(
        older_event,
        ("@user:localhost", None),
        [visible_echo],
        may_be_superseded_by_newer_requester_turn=True,
        pending_turns=_journal_owing_every_event(),
        classify=lambda sender, source: make_ingress_facts(
            sender,
            source_kind=TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
            requester_user_id=source["content"][ORIGINAL_SENDER_KEY],
            original_sender=source["content"][ORIGINAL_SENDER_KEY],
            original_sender_is_human=True,
            sender_entity_name="router",
        ),
        is_handled=AsyncMock(return_value=frozenset()),
        for_another_participant=AsyncMock(return_value=False),
        has_command_claim=AsyncMock(return_value=False),
        logger=MagicMock(),
    )

    assert not should_skip


@pytest.mark.asyncio
async def test_backlog_replay_degraded_thread_history_ignores_visible_router_voice_echo(tmp_path: Path) -> None:
    """Router transcript echoes must not suppress the canonical voice turn they represent."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    older_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$voice",
        body="check my calendar",
        source={"content": {"msgtype": "m.text", "body": "check my calendar", SOURCE_KIND_KEY: "voice"}},
        server_timestamp=1000,
    )
    dispatch = _prepared_dispatch(event_id="$voice", body="check my calendar", thread_id="$thread")
    degraded_history = ThreadHistoryResult(
        [],
        is_full_history=False,
        diagnostics={
            THREAD_HISTORY_SOURCE_DIAGNOSTIC: THREAD_HISTORY_SOURCE_DEGRADED,
            THREAD_HISTORY_DEGRADED_DIAGNOSTIC: True,
        },
    )
    dispatch.context.am_i_mentioned = False
    dispatch.context.thread_history = degraded_history
    dispatch.context.requires_model_history_refresh = True
    visible_echo_source = {
        "event_id": "$visible_echo",
        "sender": "@mindroom_router:localhost",
        "origin_server_ts": 2000,
        "room_id": room.room_id,
        "type": "m.room.message",
        "content": {
            "msgtype": "m.text",
            "body": "check my calendar",
            SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
            ORIGINAL_SENDER_KEY: "@user:localhost",
            VISIBLE_ROUTER_VOICE_ECHO_KEY: True,
            "m.relates_to": {"rel_type": "m.thread", "event_id": "$thread"},
        },
    }
    await _admit_pending_thread_event(bot, visible_echo_source)
    pending_turns = _watch_pending_turns(bot)

    action_mock = AsyncMock(return_value=DispatchPlan(kind="ignore"))
    history_guard = MagicMock(wraps=bot._turn_dispatcher._has_newer_unresponded_in_thread)
    with (
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=AsyncMock(return_value=dispatch),
        ),
        patch.object(bot._turn_dispatcher, "_has_newer_unresponded_in_thread", new=history_guard),
        patch.object(bot._turn_policy, "plan_turn", new=action_mock),
    ):
        await dispatch_test_turn(bot._turn_dispatcher, room, older_event, "@user:localhost")

    history_guard.assert_not_called()
    assert pending_turns.calls == [(room.room_id, "$thread", 1000, "$voice")]
    action_mock.assert_awaited_once()
    assert not await bot._turn_store.is_handled(room.room_id, "$voice")


@pytest.mark.asyncio
async def test_backlog_replay_degraded_thread_history_ignores_plain_reply_outside_the_thread(
    tmp_path: Path,
) -> None:
    """A plain reply the journal placed in no thread is not proof of a newer turn in one.

    Thread membership is now the column the journal recorded at admission, which
    is the event's own MSC3440 relation. A reply that only carries
    ``m.in_reply_to`` belongs to the room conversation, so suppressing a
    threaded turn on its account would answer neither message.
    """
    bot = _make_bot(tmp_path)
    room = _make_room()
    older_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$m1",
        body="old",
        source={"content": {"msgtype": "m.text", "body": "old"}},
        server_timestamp=1000,
    )
    dispatch = _prepared_dispatch(event_id="$m1", body="old", thread_id="$thread")
    degraded_history = ThreadHistoryResult(
        [],
        is_full_history=False,
        diagnostics={
            THREAD_HISTORY_SOURCE_DIAGNOSTIC: THREAD_HISTORY_SOURCE_DEGRADED,
            THREAD_HISTORY_DEGRADED_DIAGNOSTIC: True,
        },
    )
    dispatch.context.am_i_mentioned = False
    dispatch.context.thread_history = degraded_history
    dispatch.context.requires_model_history_refresh = True
    newer_event_source = {
        "event_id": "$m2",
        "sender": "@user:localhost",
        "origin_server_ts": 2000,
        "room_id": room.room_id,
        "type": "m.room.message",
        "content": {
            "msgtype": "m.text",
            "body": "newer",
            "m.relates_to": {"m.in_reply_to": {"event_id": "$root"}},
        },
    }
    await _admit_pending_thread_event(bot, newer_event_source)
    pending_turns = _watch_pending_turns(bot)
    action_mock = AsyncMock(return_value=DispatchPlan(kind="ignore"))
    history_guard = MagicMock(wraps=bot._turn_dispatcher._has_newer_unresponded_in_thread)
    with (
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=AsyncMock(return_value=dispatch),
        ),
        patch.object(bot._turn_dispatcher, "_has_newer_unresponded_in_thread", new=history_guard),
        patch.object(bot._turn_policy, "plan_turn", new=action_mock),
    ):
        await dispatch_test_turn(bot._turn_dispatcher, room, older_event, "@user:localhost")

    history_guard.assert_not_called()
    assert pending_turns.calls == [(room.room_id, "$thread", 1000, "$m1")]
    action_mock.assert_awaited_once()
    assert not await bot._turn_store.is_handled(room.room_id, "$m1")


@pytest.mark.asyncio
async def test_backlog_replay_degraded_thread_history_ignores_edit_events(tmp_path: Path) -> None:
    """Edits should not count as newer unresponded requester turns."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    older_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$m1",
        body="old",
        source={"content": {"msgtype": "m.text", "body": "old"}},
        server_timestamp=1000,
    )
    dispatch = _prepared_dispatch(event_id="$m1", body="old", thread_id="$thread")
    degraded_history = ThreadHistoryResult(
        [],
        is_full_history=False,
        diagnostics={
            THREAD_HISTORY_SOURCE_DIAGNOSTIC: THREAD_HISTORY_SOURCE_DEGRADED,
            THREAD_HISTORY_DEGRADED_DIAGNOSTIC: True,
        },
    )
    dispatch.context.am_i_mentioned = False
    dispatch.context.thread_history = degraded_history
    dispatch.context.requires_model_history_refresh = True
    edit_event_source = {
        "event_id": "$edit",
        "sender": "@user:localhost",
        "origin_server_ts": 2000,
        "room_id": room.room_id,
        "type": "m.room.message",
        "content": {
            "msgtype": "m.text",
            "body": "* newer",
            "m.new_content": {
                "msgtype": "m.text",
                "body": "newer",
                "m.relates_to": {"rel_type": "m.thread", "event_id": "$thread"},
            },
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
        },
    }
    await _admit_pending_thread_event(bot, edit_event_source)

    action_mock = AsyncMock(return_value=DispatchPlan(kind="ignore"))
    history_guard = MagicMock(wraps=bot._turn_dispatcher._has_newer_unresponded_in_thread)
    with (
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=AsyncMock(return_value=dispatch),
        ),
        patch.object(bot._turn_dispatcher, "_has_newer_unresponded_in_thread", new=history_guard),
        patch.object(bot._turn_policy, "plan_turn", new=action_mock),
    ):
        await dispatch_test_turn(bot._turn_dispatcher, room, older_event, "@user:localhost")

    history_guard.assert_not_called()
    action_mock.assert_awaited_once()
    assert not await bot._turn_store.is_handled(room.room_id, "$m1")


@pytest.mark.asyncio
async def test_backlog_replay_degraded_thread_history_fails_open_without_positive_journal_proof(
    tmp_path: Path,
) -> None:
    """Degraded replay guard should proceed unless a pending journal event proves a newer same-thread turn."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    older_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$m1",
        body="old",
        source={"content": {"msgtype": "m.text", "body": "old"}},
        server_timestamp=1000,
    )
    dispatch = _prepared_dispatch(event_id="$m1", body="old", thread_id="$thread")
    degraded_history = ThreadHistoryResult(
        [],
        is_full_history=False,
        diagnostics={
            THREAD_HISTORY_SOURCE_DIAGNOSTIC: THREAD_HISTORY_SOURCE_DEGRADED,
            THREAD_HISTORY_DEGRADED_DIAGNOSTIC: True,
        },
    )
    dispatch.context.am_i_mentioned = False
    dispatch.context.thread_history = degraded_history
    dispatch.context.requires_model_history_refresh = True
    pending_turns = _watch_pending_turns(bot)

    action_mock = AsyncMock(return_value=DispatchPlan(kind="ignore"))
    history_guard = MagicMock(wraps=bot._turn_dispatcher._has_newer_unresponded_in_thread)
    with (
        capture_logs() as captured_logs,
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=AsyncMock(return_value=dispatch),
        ),
        patch.object(bot._turn_dispatcher, "_has_newer_unresponded_in_thread", new=history_guard),
        patch.object(bot._turn_policy, "plan_turn", new=action_mock),
    ):
        await dispatch_test_turn(bot._turn_dispatcher, room, older_event, "@user:localhost")

    history_guard.assert_not_called()
    assert pending_turns.calls == [(room.room_id, "$thread", 1000, "$m1")]
    action_mock.assert_awaited_once()
    assert not await bot._turn_store.is_handled(room.room_id, "$m1")
    assert any(
        log.get("event") == "Thread replay guard degraded; proceeding without negative newer-message proof"
        for log in captured_logs
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("settled", [False, True])
async def test_backlog_replay_degraded_thread_history_only_counts_unsettled_journal_events(
    tmp_path: Path,
    *,
    settled: bool,
) -> None:
    """Only a journal event that still owes an answer supersedes an older turn.

    Settling is not a cheaper way of saying "old". It says the turn already ran
    or was deliberately dropped, and it releases the replay payload with it, so
    a settled event will never produce the newer response the older message
    would be held back for. Holding the older one back anyway answers neither.
    """
    bot = _make_bot(tmp_path)
    room = _make_room()
    older_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$m1",
        body="old",
        source={"content": {"msgtype": "m.text", "body": "old"}},
        server_timestamp=1000,
    )
    dispatch = _prepared_dispatch(event_id="$m1", body="old", thread_id="$thread")
    degraded_history = ThreadHistoryResult(
        [],
        is_full_history=False,
        diagnostics={
            THREAD_HISTORY_SOURCE_DIAGNOSTIC: THREAD_HISTORY_SOURCE_DEGRADED,
            THREAD_HISTORY_DEGRADED_DIAGNOSTIC: True,
        },
    )
    dispatch.context.am_i_mentioned = False
    dispatch.context.thread_history = degraded_history
    dispatch.context.requires_model_history_refresh = True
    await _admit_pending_thread_event(
        bot,
        {
            "event_id": "$m2",
            "sender": "@user:localhost",
            "origin_server_ts": 2000,
            "room_id": room.room_id,
            "type": "m.room.message",
            "content": {
                "msgtype": "m.text",
                "body": "newer",
                "m.relates_to": {"rel_type": "m.thread", "event_id": "$thread"},
            },
        },
    )
    if settled:
        await bot._journal_store.principal(bot._journal_principal_id).settle("$m2")
    pending_turns = _watch_pending_turns(bot)

    action_mock = AsyncMock(return_value=DispatchPlan(kind="ignore"))
    with (
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=AsyncMock(return_value=dispatch),
        ),
        patch.object(bot._turn_policy, "plan_turn", new=action_mock),
    ):
        await dispatch_test_turn(bot._turn_dispatcher, room, older_event, "@user:localhost")

    assert pending_turns.calls == [(room.room_id, "$thread", 1000, "$m1")]
    assert action_mock.await_count == (1 if settled else 0)
    assert not await bot._turn_store.is_handled(room.room_id, "$m1")


@pytest.mark.asyncio
async def test_thread_history_guard_does_not_interfere_with_normal_dispatch(tmp_path: Path) -> None:
    """Normal live dispatch proceeds when no newer unresponded message exists."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    event = PreparedIngress(
        sender="@user:localhost",
        event_id="$m1",
        body="hello",
        source={"content": {"msgtype": "m.text", "body": "hello"}},
        server_timestamp=2000,
    )
    dispatch = _prepared_dispatch(event_id="$m1", body="hello")
    dispatch.context.thread_history = []
    send_response = AsyncMock(return_value="$placeholder")
    generate_response = AsyncMock(return_value="$response")
    install_send_response_mock(bot, send_response)
    install_generate_response_mock(bot, generate_response)

    with (
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=AsyncMock(return_value=dispatch),
        ),
        patch.object(bot._turn_policy, "plan_turn", new=AsyncMock(return_value=_respond_dispatch_plan())),
        patch.object(
            bot._inbound_turn_normalizer,
            "build_dispatch_payload_with_attachments",
            new=AsyncMock(return_value=DispatchPayload(prompt="hello")),
        ),
        patch.object(ResponsePayloadPreparer, "_log_dispatch_latency"),
    ):
        await dispatch_test_turn(bot._turn_dispatcher, room, event, "@user:localhost")

    # Dispatch proceeded to completion
    assert await bot._turn_store.is_handled(room.room_id, "$m1")


# ---------------------------------------------------------------------------
# BLOCKER 2 regression: multi-event batch preserves merged metadata
# ---------------------------------------------------------------------------


def _mention_text_event(
    *,
    event_id: str,
    body: str,
    mentioned_user_ids: list[str],
    sender: str = "@user:localhost",
    server_timestamp: int = 1000,
    thread_id: str | None = None,
) -> nio.RoomMessageText:
    """Build a text event with m.mentions metadata."""
    content: dict[str, object] = {
        "msgtype": "m.text",
        "body": body,
        "m.mentions": {"user_ids": mentioned_user_ids},
    }
    if thread_id is not None:
        content["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread_id}
    return cast(
        "nio.RoomMessageText",
        nio.RoomMessageText.from_dict(
            {
                "event_id": event_id,
                "sender": sender,
                "origin_server_ts": server_timestamp,
                "room_id": "!room:localhost",
                "type": "m.room.message",
                "content": content,
            },
        ),
    )


def test_prepared_turn_merges_mentions_across_events() -> None:
    """A turn of '@agent first' + 'follow up' must preserve the mention."""
    room = _make_room()
    mention_event = _mention_text_event(
        event_id="$m1",
        body="@agent first",
        mentioned_user_ids=["@mindroom_test_agent:localhost"],
        server_timestamp=1000,
    )
    followup_event = _text_event(event_id="$m2", body="follow up", server_timestamp=1001)

    batch = build_prepared_turn(
        CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost")),
        [
            make_pending_event(mention_event, room, source_kind="message"),
            make_pending_event(followup_event, room, source_kind="message"),
        ],
        queues_other_run=nothing_else_queued,
    )
    _assert_batch_mentions(batch, "@mindroom_test_agent:localhost")


def test_prepared_turn_preserves_voice_fallback_metadata() -> None:
    """A trusted voice + text batch must preserve system-owned fallback metadata."""
    room = _make_room()
    voice_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$voice1",
        body="transcribed voice",
        source={
            "content": {
                "body": "transcribed voice",
                SOURCE_KIND_KEY: "voice",
                VOICE_RAW_AUDIO_FALLBACK_KEY: True,
            },
        },
        server_timestamp=1000,
    )
    text_event = _text_event(event_id="$m2", body="and this too", server_timestamp=1001)

    batch = build_prepared_turn(
        CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost")),
        [
            make_pending_event(
                voice_event,
                room,
                source_kind="voice",
                payload_trusted=True,
            ),
            make_pending_event(text_event, room, source_kind="message"),
        ],
        queues_other_run=nothing_else_queued,
    )
    assert batch.payload.raw_audio_fallback is True


def test_single_prepared_turn_preserves_source_kind() -> None:
    """Single prepared events should carry active policy separately from source kind."""
    room = _make_room()
    event = PreparedIngress(
        sender="@user:localhost",
        event_id="$followup",
        body="stop if you see this",
        source={"content": {"body": "stop if you see this"}},
        server_timestamp=1000,
    )

    batch = build_prepared_turn(
        CoalescingKey("!room:localhost", "$thread", RequesterCoalescingOwner("@user:localhost")),
        [
            make_pending_event(
                event,
                room,
                source_kind="message",
                active_follow_up=True,
            ),
        ],
        queues_other_run=nothing_else_queued,
    )
    assert batch.facts.source_kind == "message"
    assert batch.active_follow_up


def test_single_text_turn_preserves_dispatch_policy_source_kind() -> None:
    """Single text active follow-ups should expose policy without changing source kind."""
    room = _make_room()
    event = PreparedIngress(
        sender="@user:localhost",
        event_id="$relay",
        body="@agent relay",
        source={"event_id": "$relay", "sender": "@user:localhost", "content": {"msgtype": "m.text"}},
        server_timestamp=1000,
    )

    pending = make_pending_event(
        event,
        room,
        source_kind="message",
        active_follow_up=True,
    )
    batch = build_prepared_turn(
        CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost")),
        [pending],
        queues_other_run=nothing_else_queued,
    )
    assert batch.facts.source_kind == "message"
    assert batch.active_follow_up
    assert batch.event.event_id == pending.event.event_id
    assert batch.event.source is pending.event.source


def test_prepared_turn_preserves_original_sender() -> None:
    """A relay batch must preserve original_sender metadata."""
    room = _make_room()
    relay_event = PreparedIngress(
        sender="@bridge:localhost",
        event_id="$relay1",
        body="relayed message",
        source={
            "content": {
                "body": "relayed message",
                ORIGINAL_SENDER_KEY: "@real_user:remote",
            },
        },
        server_timestamp=1000,
    )
    followup = _text_event(
        event_id="$m2",
        body="follow up",
        sender="@bridge:localhost",
        server_timestamp=1001,
    )

    batch = build_prepared_turn(
        CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@real_user:remote")),
        [
            make_pending_event(
                relay_event,
                room,
                source_kind="message",
                payload_trusted=True,
            ),
            make_pending_event(followup, room, source_kind="message"),
        ],
        queues_other_run=nothing_else_queued,
    )
    assert batch.payload.original_sender == "@real_user:remote"


def test_prepared_turn_preserves_attachment_ids() -> None:
    """Attachment IDs from all events must flow through turn metadata."""
    room = _make_room()
    event_with_attachment = PreparedIngress(
        sender="@user:localhost",
        event_id="$m1",
        body="see attached",
        source={
            "content": {
                "body": "see attached",
                ATTACHMENT_IDS_KEY: ["att-001"],
            },
        },
        server_timestamp=1000,
    )
    event_with_another = PreparedIngress(
        sender="@user:localhost",
        event_id="$m2",
        body="another",
        source={
            "content": {
                "body": "another",
                ATTACHMENT_IDS_KEY: ["att-002"],
            },
        },
        server_timestamp=1001,
    )

    batch = build_prepared_turn(
        CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost")),
        [
            make_pending_event(
                event_with_attachment,
                room,
                source_kind="message",
                payload_trusted=True,
            ),
            make_pending_event(
                event_with_another,
                room,
                source_kind="message",
                payload_trusted=True,
            ),
        ],
        queues_other_run=nothing_else_queued,
    )
    assert batch.payload.attachment_ids == ("att-001", "att-002")


# ---------------------------------------------------------------------------
# Thread-history guard: command exclusion (BLOCKER 1 from R2 review)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_newer_command_does_not_suppress_older_message(tmp_path: Path) -> None:
    """A newer !command must not suppress an older legitimate message during backlog replay."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    older_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$m1",
        body="What is the project structure?",
        source={"content": {"msgtype": "m.text", "body": "What is the project structure?"}},
        server_timestamp=1000,
    )
    dispatch = _prepared_dispatch(event_id="$m1", body="What is the project structure?")

    # Thread history contains a newer !help command from the same sender
    newer_cmd = ResolvedVisibleMessage(
        sender="@user:localhost",
        body="!help",
        timestamp=2000,
        event_id="$m2",
        content={"body": "!help"},
        thread_id=None,
        latest_event_id="$m2",
    )
    dispatch.context.thread_history = [newer_cmd]
    await _admit_visible_message(bot, newer_cmd)
    send_response = AsyncMock(return_value="$placeholder")
    generate_response = AsyncMock(return_value="$response")
    install_send_response_mock(bot, send_response)
    install_generate_response_mock(bot, generate_response)

    action_mock = AsyncMock(return_value=_respond_dispatch_plan())
    with (
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=AsyncMock(return_value=dispatch),
        ),
        patch.object(bot._turn_policy, "plan_turn", new=action_mock),
        patch.object(
            bot._inbound_turn_normalizer,
            "build_dispatch_payload_with_attachments",
            new=AsyncMock(return_value=DispatchPayload(prompt="What is the project structure?")),
        ),
        patch.object(ResponsePayloadPreparer, "_log_dispatch_latency"),
    ):
        await dispatch_test_turn(bot._turn_dispatcher, room, older_event, "@user:localhost")

    # The older message must NOT be suppressed — dispatch action should be called
    action_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_newer_command_with_whitespace_does_not_suppress(tmp_path: Path) -> None:
    """A newer command with leading whitespace must not suppress older messages."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    older_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$m1",
        body="hello",
        source={"content": {"msgtype": "m.text", "body": "hello"}},
        server_timestamp=1000,
    )
    dispatch = _prepared_dispatch(event_id="$m1", body="hello")

    newer_cmd = ResolvedVisibleMessage(
        sender="@user:localhost",
        body="  !help  ",
        timestamp=2000,
        event_id="$m2",
        content={"body": "  !help  "},
        thread_id=None,
        latest_event_id="$m2",
    )
    dispatch.context.thread_history = [newer_cmd]
    await _admit_visible_message(bot, newer_cmd)
    send_response = AsyncMock(return_value="$placeholder")
    generate_response = AsyncMock(return_value="$response")
    install_send_response_mock(bot, send_response)
    install_generate_response_mock(bot, generate_response)

    action_mock = AsyncMock(return_value=_respond_dispatch_plan())
    with (
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=AsyncMock(return_value=dispatch),
        ),
        patch.object(bot._turn_policy, "plan_turn", new=action_mock),
        patch.object(
            bot._inbound_turn_normalizer,
            "build_dispatch_payload_with_attachments",
            new=AsyncMock(return_value=DispatchPayload(prompt="hello")),
        ),
        patch.object(ResponsePayloadPreparer, "_log_dispatch_latency"),
    ):
        await dispatch_test_turn(bot._turn_dispatcher, room, older_event, "@user:localhost")

    action_mock.assert_awaited_once()


# ---------------------------------------------------------------------------
# Thread-history guard: synthetic/automation bypass (BLOCKER 2 from R2 review)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scheduled_event_not_suppressed(tmp_path: Path) -> None:
    """Synthetic scheduled events must never be suppressed by the thread-history guard."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    scheduled_event = PreparedIngress(
        sender="@mindroom_test_agent:localhost",
        event_id="$s1",
        body="scheduled task output",
        source={
            "content": {"msgtype": "m.text", "body": "scheduled task output", SOURCE_KIND_KEY: "scheduled"},
        },
        server_timestamp=1000,
    )
    dispatch = _prepared_dispatch(event_id="$s1", body="scheduled task output", source_kind="scheduled")

    # A newer unresponded message from the same sender exists
    newer_msg = ResolvedVisibleMessage(
        sender="@mindroom_test_agent:localhost",
        body="another scheduled output",
        timestamp=2000,
        event_id="$s2",
        content={"body": "another scheduled output"},
        thread_id=None,
        latest_event_id="$s2",
    )
    dispatch.context.thread_history = [newer_msg]
    await _admit_visible_message(bot, newer_msg)
    send_response = AsyncMock(return_value="$placeholder")
    generate_response = AsyncMock(return_value="$response")
    install_send_response_mock(bot, send_response)
    install_generate_response_mock(bot, generate_response)

    action_mock = AsyncMock(return_value=_respond_dispatch_plan())
    with (
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=AsyncMock(return_value=dispatch),
        ),
        patch.object(bot._turn_policy, "plan_turn", new=action_mock),
        patch.object(
            bot._inbound_turn_normalizer,
            "build_dispatch_payload_with_attachments",
            new=AsyncMock(return_value=DispatchPayload(prompt="scheduled task output")),
        ),
        patch.object(ResponsePayloadPreparer, "_log_dispatch_latency"),
    ):
        await dispatch_test_turn(bot._turn_dispatcher, room, scheduled_event, "@mindroom_test_agent:localhost")

    action_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_hook_event_not_suppressed(tmp_path: Path) -> None:
    """Synthetic hook events must never be suppressed by the thread-history guard."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    hook_event = PreparedIngress(
        sender="@mindroom_test_agent:localhost",
        event_id="$h1",
        body="hook result",
        source={"content": {"msgtype": "m.text", "body": "hook result", SOURCE_KIND_KEY: "hook"}},
        server_timestamp=1000,
    )
    dispatch = _prepared_dispatch(event_id="$h1", body="hook result", source_kind="hook")

    newer_msg = ResolvedVisibleMessage(
        sender="@mindroom_test_agent:localhost",
        body="newer message",
        timestamp=2000,
        event_id="$h2",
        content={"body": "newer message"},
        thread_id=None,
        latest_event_id="$h2",
    )
    dispatch.context.thread_history = [newer_msg]
    await _admit_visible_message(bot, newer_msg)
    send_response = AsyncMock(return_value="$placeholder")
    generate_response = AsyncMock(return_value="$response")
    install_send_response_mock(bot, send_response)
    install_generate_response_mock(bot, generate_response)

    action_mock = AsyncMock(return_value=_respond_dispatch_plan())
    with (
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=AsyncMock(return_value=dispatch),
        ),
        patch.object(bot._turn_policy, "plan_turn", new=action_mock),
        patch.object(
            bot._inbound_turn_normalizer,
            "build_dispatch_payload_with_attachments",
            new=AsyncMock(return_value=DispatchPayload(prompt="hook result")),
        ),
        patch.object(ResponsePayloadPreparer, "_log_dispatch_latency"),
    ):
        await dispatch_test_turn(bot._turn_dispatcher, room, hook_event, "@mindroom_test_agent:localhost")

    action_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_multiple_scheduled_fires_not_suppressed(tmp_path: Path) -> None:
    """Two scheduled fires from the same sender must both execute independently."""
    bot = _make_bot(tmp_path)
    room = _make_room()

    first_fire = PreparedIngress(
        sender="@mindroom_test_agent:localhost",
        event_id="$s1",
        body="scheduled fire 1",
        source={"content": {"msgtype": "m.text", "body": "scheduled fire 1", SOURCE_KIND_KEY: "scheduled"}},
        server_timestamp=1000,
    )
    dispatch = _prepared_dispatch(event_id="$s1", body="scheduled fire 1", source_kind="scheduled")

    # Second scheduled fire is newer and unresponded
    second_fire_msg = ResolvedVisibleMessage(
        sender="@mindroom_test_agent:localhost",
        body="scheduled fire 2",
        timestamp=2000,
        event_id="$s2",
        content={"body": "scheduled fire 2"},
        thread_id=None,
        latest_event_id="$s2",
    )
    dispatch.context.thread_history = [second_fire_msg]
    await _admit_visible_message(bot, second_fire_msg)
    send_response = AsyncMock(return_value="$placeholder")
    generate_response = AsyncMock(return_value="$response")
    install_send_response_mock(bot, send_response)
    install_generate_response_mock(bot, generate_response)

    action_mock = AsyncMock(return_value=_respond_dispatch_plan())
    with (
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=AsyncMock(return_value=dispatch),
        ),
        patch.object(bot._turn_policy, "plan_turn", new=action_mock),
        patch.object(
            bot._inbound_turn_normalizer,
            "build_dispatch_payload_with_attachments",
            new=AsyncMock(return_value=DispatchPayload(prompt="scheduled fire 1")),
        ),
        patch.object(ResponsePayloadPreparer, "_log_dispatch_latency"),
    ):
        await dispatch_test_turn(bot._turn_dispatcher, room, first_fire, "@mindroom_test_agent:localhost")

    # First fire must NOT be suppressed
    action_mock.assert_awaited_once()


# ---------------------------------------------------------------------------
# R3 regression: user-originated synthetics must still be guarded
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_coalesced_user_batch_suppressed_by_thread_guard(tmp_path: Path) -> None:
    """Coalesced user batches (is_synthetic=True, source_kind='user') must be guarded."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    coalesced_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$m1",
        body="batched message",
        source={"content": {"msgtype": "m.text", "body": "batched message"}},
        server_timestamp=1000,
    )
    dispatch = _prepared_dispatch(event_id="$m1", body="batched message")

    newer_msg = ResolvedVisibleMessage(
        sender="@user:localhost",
        body="newer message",
        timestamp=2000,
        event_id="$m2",
        content={"body": "newer message"},
        thread_id=None,
        latest_event_id="$m2",
    )
    dispatch.context.thread_history = [newer_msg]
    await _admit_visible_message(bot, newer_msg)

    action_mock = AsyncMock()
    with (
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=AsyncMock(return_value=dispatch),
        ),
        patch.object(bot._turn_policy, "plan_turn", new=action_mock),
    ):
        await dispatch_test_turn(bot._turn_dispatcher, room, coalesced_event, "@user:localhost")

    # Coalesced user batch MUST be suppressed — not an automation event
    action_mock.assert_not_awaited()
    assert not await bot._turn_store.is_handled(room.room_id, "$m1")


@pytest.mark.asyncio
async def test_coalesced_media_batch_suppressed_by_replay_snapshot(tmp_path: Path) -> None:
    """Media-backed coalesced user batches must still be suppressed by newer-user replay snapshots."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    image_event = _image_event(event_id="$img1", server_timestamp=1000)
    coalesced_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$img1",
        body="[Attached image]",
        source={"content": {"msgtype": "m.text", "body": "[Attached image]"}},
        server_timestamp=1000,
    )
    dispatch = _prepared_dispatch(event_id="$img1", body="[Attached image]")

    newer_msg = ResolvedVisibleMessage(
        sender="@user:localhost",
        body="newer message",
        timestamp=2000,
        event_id="$img2",
        content={"body": "newer message"},
        thread_id=None,
        latest_event_id="$img2",
    )
    dispatch.context.thread_history = [newer_msg]
    await _admit_visible_message(bot, newer_msg)

    action_mock = AsyncMock()
    with (
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=AsyncMock(return_value=dispatch),
        ),
        patch.object(bot._turn_policy, "plan_turn", new=action_mock),
    ):
        await dispatch_test_turn(
            bot._turn_dispatcher,
            room,
            coalesced_event,
            "@user:localhost",
            media_events=[image_event],
        )

    # Media-backed coalesced user batch MUST still be suppressed.
    action_mock.assert_not_awaited()
    assert not await bot._turn_store.is_handled(room.room_id, "$img1")


@pytest.mark.asyncio
async def test_normal_text_command_still_dispatches_as_command(tmp_path: Path) -> None:
    """Non-voice !commands must still take the command execution path."""
    bot = _make_bot(tmp_path, agent_name="router")
    room = _make_room()
    command_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$c1",
        body="!list_schedules",
        source={
            "content": {
                "msgtype": "m.text",
                "body": "!list_schedules",
            },
        },
        server_timestamp=1000,
    )
    dispatch = _prepared_dispatch(event_id="$c1", body="!list_schedules")

    handle_cmd_mock = AsyncMock(return_value=True)
    prepare_dispatch_mock = AsyncMock(return_value=dispatch)
    with (
        patch.object(bot._turn_dispatcher, "_prepare_dispatch", new=prepare_dispatch_mock),
        patch.object(bot._command_turn_executor, "execute_if_owned", new=handle_cmd_mock),
    ):
        await dispatch_test_turn(bot._turn_dispatcher, room, command_event, "@user:localhost")

    # A command reads only the conversation it can without waiting on thread history.
    assert prepare_dispatch_mock.await_args.args[0].command is not None
    handle_cmd_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_active_voice_follow_up_preserves_voice_command_policy(tmp_path: Path) -> None:
    """Voice active follow-ups should force response policy without becoming commands."""
    bot = _make_bot(tmp_path, agent_name="router")
    room = _make_room()
    voice_command_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$voice_command",
        body="!list_schedules",
        source={
            "content": {
                "msgtype": "m.text",
                "body": "!list_schedules",
                SOURCE_KIND_KEY: "voice",
            },
        },
        server_timestamp=1000,
        payload_trusted=True,
    )
    dispatch = _prepared_dispatch(
        event_id="$voice_command",
        body="!list_schedules",
        thread_id="$thread",
        source_kind="voice",
        dispatch_policy_source_kind=ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND,
    )

    plan_mock = AsyncMock(return_value=_respond_dispatch_plan())
    execute_command_mock = AsyncMock()
    execute_response_mock = AsyncMock()
    prepare_dispatch_mock = AsyncMock(return_value=dispatch)
    with (
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=prepare_dispatch_mock,
        ),
        patch.object(bot._turn_policy, "plan_turn", new=plan_mock),
        patch.object(bot._command_turn_executor, "execute_if_owned", new=execute_command_mock),
        patch.object(bot._turn_dispatcher, "_execute_response_action", new=execute_response_mock),
    ):
        await dispatch_test_turn(
            bot._turn_dispatcher,
            room,
            voice_command_event,
            "@user:localhost",
            facts=make_ingress_facts("@user:localhost", source_kind="voice"),
        )

    prepare_dispatch_mock.assert_awaited_once()
    assert prepare_dispatch_mock.await_args.args[0].command is None
    execute_command_mock.assert_not_awaited()
    plan_mock.assert_awaited_once()
    execute_response_mock.assert_awaited_once()


# ---------------------------------------------------------------------------
# R3 regression: commands must not be suppressed during backlog replay
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_older_command_not_suppressed_during_replay(tmp_path: Path) -> None:
    """An older !help replayed while a newer normal message exists must still dispatch."""
    bot = _make_bot(tmp_path, agent_name="router")
    room = _make_room()
    cmd_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$c1",
        body="!help",
        source={"content": {"msgtype": "m.text", "body": "!help"}},
        server_timestamp=1000,
    )
    dispatch = _prepared_dispatch(event_id="$c1", body="!help")

    newer_msg = ResolvedVisibleMessage(
        sender="@user:localhost",
        body="some question",
        timestamp=2000,
        event_id="$c2",
        content={"body": "some question"},
        thread_id=None,
        latest_event_id="$c2",
    )
    dispatch.context.thread_history = [newer_msg]

    handle_cmd_mock = AsyncMock(return_value=True)
    with (
        patch.object(
            bot._turn_dispatcher,
            "_prepare_dispatch",
            new=AsyncMock(return_value=dispatch),
        ),
        patch.object(bot._command_turn_executor, "execute_if_owned", new=handle_cmd_mock),
    ):
        await dispatch_test_turn(bot._turn_dispatcher, room, cmd_event, "@user:localhost")

    # Command must have been dispatched, not suppressed
    handle_cmd_mock.assert_awaited_once()


# ---------------------------------------------------------------------------
# Batch formatted_body merging (BLOCKER 4 from R2 review)
# ---------------------------------------------------------------------------


def _formatted_body_event(
    *,
    event_id: str,
    body: str,
    formatted_body: str,
    mentioned_user_ids: list[str] | None = None,
    sender: str = "@user:localhost",
    server_timestamp: int = 1000,
) -> nio.RoomMessageText:
    """Build a text event with formatted_body (bridge-style pill mentions)."""
    content: dict[str, object] = {
        "msgtype": "m.text",
        "body": body,
        "format": "org.matrix.custom.html",
        "formatted_body": formatted_body,
    }
    if mentioned_user_ids is not None:
        content["m.mentions"] = {"user_ids": mentioned_user_ids}
    return cast(
        "nio.RoomMessageText",
        nio.RoomMessageText.from_dict(
            {
                "event_id": event_id,
                "sender": sender,
                "origin_server_ts": server_timestamp,
                "room_id": "!room:localhost",
                "type": "m.room.message",
                "content": content,
            },
        ),
    )


def test_prepared_turn_preserves_formatted_body_mentions() -> None:
    """Bridge-style pill mentions in formatted_body must survive turn preparation."""
    room = _make_room()
    pill_event = _formatted_body_event(
        event_id="$m1",
        body="@agent hello",
        formatted_body='<a href="https://matrix.to/#/@mindroom_test_agent:localhost">agent</a> hello',
        server_timestamp=1000,
    )
    followup = _text_event(event_id="$m2", body="follow up", server_timestamp=1001)

    batch = build_prepared_turn(
        CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost")),
        [
            make_pending_event(pill_event, room, source_kind="message"),
            make_pending_event(followup, room, source_kind="message"),
        ],
        queues_other_run=nothing_else_queued,
    )
    assert batch.payload.mention_sources is not None
    assert any(
        "@mindroom_test_agent:localhost" in str(source.get("formatted_body"))
        for source in batch.payload.mention_sources
    )


def _resolver_mention_context(
    bot: AgentBot,
    captured_event_ids: list[str] | None = None,
    *,
    history: Sequence[ResolvedVisibleMessage] = (),
) -> Callable[..., Awaitable[MessageContext]]:
    """Return an ``extract_dispatch_context`` with supplied thread history and the resolver's mentions.

    As in production, the mentions are the resolver's for the turn's payload. ``captured_event_ids`` collects the
    events whose context took this normal path.
    """

    async def extract_dispatch_context(
        room: nio.MatrixRoom,
        event: DispatchEvent,
        *,
        thread_id: str | None,
        payload_metadata: DispatchPayloadMetadata | None = None,
        requester_id: str | None = None,
    ) -> MessageContext:
        del requester_id
        if captured_event_ids is not None:
            captured_event_ids.append(event.event_id)
        mentioned_agents, _am_i_mentioned = bot._conversation_resolver.pre_hydration_mentions(
            room=room,
            event=event,
            payload_metadata=payload_metadata,
        )
        return MessageContext(
            am_i_mentioned=True,
            is_thread=thread_id is not None,
            thread_id=thread_id,
            thread_history=list(history),
            mentioned_agents=mentioned_agents,
            has_non_agent_mentions=False,
        )

    return extract_dispatch_context


async def _capture_gate_dispatches(
    bot: AgentBot,
    room: nio.MatrixRoom,
    enqueued: Sequence[tuple[nio.Event | PreparedIngress, str, str | None, dict[str, object]]],
    *,
    captured_plan_extra_content: list[object] | None = None,
    captured_context_event_ids: list[str] | None = None,
    history: Sequence[ResolvedVisibleMessage] = (),
) -> tuple[list[MessageEnvelope], list[list[object]], list[DispatchPayloadWithAttachmentsRequest]]:
    """Dispatch queued events through the real handoff path and capture final envelopes.

    ``captured_context_event_ids`` collects the events whose dispatch context took the normal path.
    """
    envelopes: list[MessageEnvelope] = []
    media_batches: list[list[object]] = []
    payload_requests: list[DispatchPayloadWithAttachmentsRequest] = []

    async def record_plan(*args: object, **_kwargs: object) -> DispatchPlan:
        dispatch = cast("PreparedDispatch", args[1])
        envelopes.append(dispatch.envelope)
        return _respond_dispatch_plan()

    def record_attachment_parts(prepared: Any) -> tuple[list[str], list[str], dict[str, Any]]:  # noqa: ANN401
        # What the turn would route with: its media batch and its extra content.
        parts = _attachment_parts(prepared)
        media_batches.append(list(prepared.turn.media_events))
        if captured_plan_extra_content is not None:
            captured_plan_extra_content.append(parts[2] or None)
        return parts

    async def record_response(*args: object, **_kwargs: object) -> None:
        await prepare_payload_via_seam(bot, args)

    async def record_payload_request(request: DispatchPayloadWithAttachmentsRequest) -> DispatchPayload:
        payload_requests.append(request)
        return DispatchPayload(prompt=request.prompt, attachment_ids=list(request.current_attachment_ids))

    coalescing_thread_id_overrides = {
        event.event_id: metadata["coalescing_thread_id"]
        for event, _source_kind, _dispatch_policy_source_kind, metadata in enqueued
        if "coalescing_thread_id" in metadata
    }
    original_coalescing_thread_id = bot._conversation_resolver.coalescing_thread_id

    async def coalescing_thread_id(room: nio.MatrixRoom, event: nio.Event | PreparedIngress) -> str | None:
        if event.event_id in coalescing_thread_id_overrides:
            return cast("str | None", coalescing_thread_id_overrides[event.event_id])
        return await original_coalescing_thread_id(room, event)

    with (
        patch.object(
            bot._conversation_resolver,
            "coalescing_thread_id",
            new=AsyncMock(side_effect=coalescing_thread_id),
        ),
        patch.object(
            bot._conversation_resolver,
            "extract_dispatch_context",
            new=AsyncMock(side_effect=_resolver_mention_context(bot, captured_context_event_ids, history=history)),
        ),
        patch.object(bot._turn_policy, "plan_turn", new=AsyncMock(side_effect=record_plan)),
        patch("mindroom.turns.dispatch._attachment_parts", side_effect=record_attachment_parts),
        patch.object(bot._turn_dispatcher, "_execute_response_action", new=AsyncMock(side_effect=record_response)),
        patch.object(
            bot._inbound_turn_normalizer,
            "build_dispatch_payload_with_attachments",
            new=AsyncMock(side_effect=record_payload_request),
        ),
        patch.object(
            bot._inbound_turn_normalizer,
            "register_batch_media_attachments",
            new=AsyncMock(return_value=_BatchMediaAttachmentResult(attachment_ids=[])),
        ),
    ):
        for event, source_kind, dispatch_policy_source_kind, metadata in enqueued:
            await _enqueue_for_dispatch(
                bot,
                cast("nio.RoomMessageText | PreparedIngress", event),
                room,
                source_kind=source_kind,
                active_follow_up=dispatch_policy_source_kind == ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND,
                hook_source=cast("str | None", metadata.get("hook_source")),
                message_received_depth=cast("int", metadata.get("message_received_depth", 0)),
                requester_user_id=cast("str", metadata.get("requester_user_id", "@user:localhost")),
                payload_trusted=cast("bool", metadata.get("payload_trusted", False)),
            )
        await bot._coalescing_gate.drain_all()

    return envelopes, media_batches, payload_requests


@pytest.mark.asyncio
async def test_gate_final_envelope_preserves_active_voice_source_and_policy(tmp_path: Path) -> None:
    """Active voice follow-ups should keep voice source kind and active policy separate."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    bot.config.agents["test_agent"].thread_mode = "room"
    room = _make_room()
    voice_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$voice-active",
        body="!help",
        source={"content": {"msgtype": "m.text", "body": "!help", SOURCE_KIND_KEY: "voice"}},
        server_timestamp=1000,
        payload_trusted=True,
    )

    envelopes, media_batches, _payload_requests = await _capture_gate_dispatches(
        bot,
        room,
        [
            (
                voice_event,
                "voice",
                ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND,
                {},
            ),
        ],
    )

    assert [envelope.source_kind for envelope in envelopes] == ["voice"]
    assert envelopes[0].dispatch_policy_source_kind == ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND
    assert media_batches == [[]]


@pytest.mark.asyncio
async def test_gate_final_envelope_preserves_non_active_voice_command_policy(tmp_path: Path) -> None:
    """Non-active voice transcripts that look like commands should still plan as voice turns."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    bot.config.agents["test_agent"].thread_mode = "room"
    room = _make_room()
    voice_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$voice-normal",
        body="!help",
        source={"content": {"msgtype": "m.text", "body": "!help", SOURCE_KIND_KEY: "voice"}},
        server_timestamp=1000,
        payload_trusted=True,
    )

    envelopes, _media_batches, _payload_requests = await _capture_gate_dispatches(
        bot,
        room,
        [(voice_event, "voice", None, {})],
    )

    assert [envelope.source_kind for envelope in envelopes] == ["voice"]
    assert envelopes[0].dispatch_policy_source_kind is None


@pytest.mark.asyncio
async def test_gate_final_envelope_preserves_active_text_source_and_policy(tmp_path: Path) -> None:
    """Active text follow-ups should stay message source kind with separate active policy."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room()
    event = _text_event(event_id="$text-active", body="I have more context")

    envelopes, _media_batches, _payload_requests = await _capture_gate_dispatches(
        bot,
        room,
        [(event, "message", ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND, {})],
    )

    assert [envelope.source_kind for envelope in envelopes] == ["message"]
    assert envelopes[0].dispatch_policy_source_kind == ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND


@pytest.mark.asyncio
async def test_gate_final_envelope_preserves_active_and_normal_media_sources(tmp_path: Path) -> None:
    """Media handoffs should keep modality while active policy stays separate."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room()
    image_event = _image_event(event_id="$image-active", server_timestamp=1000)
    file_event = _file_event(event_id="$file-normal", server_timestamp=1001)

    envelopes, media_batches, _payload_requests = await _capture_gate_dispatches(
        bot,
        room,
        [
            (
                image_event,
                "image",
                ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND,
                {},
            ),
            (
                file_event,
                "media",
                None,
                {"requester_user_id": "@other:localhost"},
            ),
        ],
    )

    active, normal = sorted(envelopes, key=lambda envelope: envelope.source_kind)
    assert (active.source_kind, active.dispatch_policy_source_kind) == ("image", ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND)
    assert (normal.source_kind, normal.dispatch_policy_source_kind) == ("media", None)
    assert sorted([event.event_id for event in media_batch] for media_batch in media_batches) == [
        ["$file-normal"],
        ["$image-active"],
    ]


@pytest.mark.asyncio
async def test_gate_final_envelope_preserves_raw_trusted_relay_source_kind(tmp_path: Path) -> None:
    """Raw relay text should stay raw for hydration while handoff source metadata reaches the envelope."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room()
    relay_event = _text_event(
        event_id="$relay",
        body="relayed",
        sender="@mindroom_test_agent:localhost",
        source_kind=None,
        original_sender="@external:example.org",
    )

    envelopes, _media_batches, _payload_requests = await _capture_gate_dispatches(
        bot,
        room,
        [(relay_event, "trusted_internal_relay", None, {"requester_user_id": "@external:example.org"})],
    )

    assert [envelope.source_kind for envelope in envelopes] == ["trusted_internal_relay"]
    assert envelopes[0].requester_id == "@external:example.org"


@pytest.mark.asyncio
async def test_trusted_router_relay_context_uses_handoff_ingress_metadata(tmp_path: Path) -> None:
    """Coalesced relay dispatch should choose router relay context from handoff metadata."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room()
    relay_event = _text_event(
        event_id="$router-relay",
        body="router relay",
        sender="@mindroom_router:localhost",
        source_kind=TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
        original_sender="@external:example.org",
    )
    trusted_context = MessageContext(
        am_i_mentioned=False,
        is_thread=False,
        thread_id=None,
        thread_history=[],
        mentioned_agents=[],
        has_non_agent_mentions=False,
    )

    normal_context_event_ids: list[str] = []

    with patch.object(
        bot._conversation_resolver,
        "extract_trusted_router_relay_context",
        new=AsyncMock(return_value=trusted_context),
    ) as trusted_context_mock:
        envelopes, _media_batches, _payload_requests = await _capture_gate_dispatches(
            bot,
            room,
            [
                (
                    relay_event,
                    "trusted_internal_relay",
                    None,
                    {"requester_user_id": "@external:example.org"},
                ),
            ],
            captured_context_event_ids=normal_context_event_ids,
        )

    trusted_context_mock.assert_awaited_once()
    assert normal_context_event_ids == []
    assert envelopes[0].source_kind == "trusted_internal_relay"


@pytest.mark.asyncio
async def test_gate_final_envelope_preserves_hook_metadata_with_original_sender(tmp_path: Path) -> None:
    """Hook dispatch should not become a trusted relay just because original sender is present."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room()
    hook_event = _text_event(
        event_id="$hook-dispatch",
        body="@test_agent hook output",
        sender="@mindroom_test_agent:localhost",
        source_kind="hook_dispatch",
        original_sender="@requester:localhost",
    )

    envelopes, _media_batches, _payload_requests = await _capture_gate_dispatches(
        bot,
        room,
        [
            (
                hook_event,
                "hook_dispatch",
                None,
                {
                    "hook_source": "message_received",
                    "message_received_depth": 1,
                    "requester_user_id": "@requester:localhost",
                },
            ),
        ],
    )

    assert [envelope.source_kind for envelope in envelopes] == ["hook_dispatch"]
    assert envelopes[0].hook_source == "message_received"
    assert envelopes[0].message_received_depth == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source_kind", "event_id"),
    [
        ("scheduled", "$scheduled"),
        ("hook", "$hook"),
        ("hook_dispatch", "$hook-dispatch"),
        ("trusted_internal_relay", "$relay"),
        ("trusted_internal_relay", "$relayed-wake"),
    ],
)
async def test_automation_and_relay_source_kinds_dispatch_solo_with_human_neighbor(
    tmp_path: Path,
    source_kind: str,
    event_id: str,
) -> None:
    """Waiting automation yields to people, while a trusted human relay keeps receipt order."""
    bot = _make_bot(tmp_path, debounce_ms=50)
    room = _make_room()
    automated = _text_event(
        event_id=event_id,
        body=f"{source_kind} turn",
        sender="@mindroom_test_agent:localhost",
        source_kind=source_kind,
        original_sender="@requester:localhost",
    )
    human = _text_event(event_id="$human", body="human turn", sender="@requester:localhost", server_timestamp=1001)
    history: list[ResolvedVisibleMessage] = []
    if event_id == "$relayed-wake":
        automated.source["content"][AUTOMATION_ORIGIN_KEY] = "scheduled"
        # The person's turn has reached the dispatcher but its reply still owns pending journal work.
        newer = make_visible_message(
            sender=human.sender,
            body=human.body,
            event_id=human.event_id,
            timestamp=1001,
            thread_id="$thread",
        )
        await _admit_visible_message(bot, newer)
        history.append(newer)

    envelopes, _media_batches, _payload_requests = await _capture_gate_dispatches(
        bot,
        room,
        [
            (
                automated,
                source_kind,
                None,
                {
                    "coalescing_thread_id": "$thread",
                    "requester_user_id": "@requester:localhost",
                    "hook_source": "message_received" if source_kind.startswith("hook") else None,
                    "message_received_depth": 1 if source_kind.startswith("hook") else 0,
                },
            ),
            (human, "message", None, {"coalescing_thread_id": "$thread", "requester_user_id": "@requester:localhost"}),
        ],
        history=history,
    )

    expected = [("message", "$human"), (source_kind, event_id)]
    if event_id == "$relay":
        expected.reverse()
    assert [(envelope.source_kind, envelope.source_event_id) for envelope in envelopes] == expected


@pytest.mark.asyncio
async def test_waiting_wakes_do_not_supersede_the_persons_turn(tmp_path: Path) -> None:
    """The replay guard must not mistake a newer pending wake for the person's next question."""
    bot = _make_bot(tmp_path)
    room = _make_room()
    turns = [("$wake", "scheduled"), ("$question", "message"), ("$newer-wake", "trusted_internal_relay")]
    enqueued: list[tuple[nio.Event | PreparedIngress, str, str | None, dict[str, object]]] = []
    history: list[ResolvedVisibleMessage] = []
    for timestamp, (event_id, kind) in enumerate(turns, start=1000):
        is_question = kind == "message"
        event = _text_event(
            event_id=event_id,
            body="Can you check the forecast?" if is_question else "Forecast reminder",
            sender="@user:localhost" if is_question else bot.agent_user.user_id,
            server_timestamp=timestamp,
            thread_id="$thread",
            source_kind=None if is_question else kind,
            original_sender=None if is_question else "@user:localhost",
        )
        if kind == "trusted_internal_relay":
            event.source["content"][AUTOMATION_ORIGIN_KEY] = "scheduled"
        await _admit_pending_thread_event(bot, event.source)
        history.append(
            make_visible_message(
                sender=event.sender,
                body=event.body,
                event_id=event_id,
                timestamp=timestamp,
                content=event.source["content"],
                thread_id="$thread",
            ),
        )
        enqueued.append((event, kind, None, {"coalescing_thread_id": "$thread"}))

    envelopes, _, _ = await _capture_gate_dispatches(bot, room, enqueued, history=history)

    assert [envelope.source_event_id for envelope in envelopes] == ["$question", "$wake", "$newer-wake"]


@pytest.mark.asyncio
async def test_coalesced_attachment_ids_reach_envelope_and_model_payload(tmp_path: Path) -> None:
    """Coalesced attachment IDs should reach both the final envelope and model payload request."""
    bot = _make_bot(tmp_path, debounce_ms=10)
    room = _make_room()
    first = PreparedIngress(
        sender="@user:localhost",
        event_id="$att1",
        body="first attachment",
        source={
            "content": {
                "msgtype": "m.text",
                "body": "first attachment",
                ATTACHMENT_IDS_KEY: ["att-001"],
            },
        },
        server_timestamp=1000,
    )
    second = PreparedIngress(
        sender="@user:localhost",
        event_id="$att2",
        body="second attachment",
        source={
            "content": {
                "msgtype": "m.text",
                "body": "second attachment",
                ATTACHMENT_IDS_KEY: ["att-002"],
            },
        },
        server_timestamp=1001,
    )

    envelopes, _media_batches, payload_requests = await _capture_gate_dispatches(
        bot,
        room,
        [
            (
                first,
                "message",
                None,
                {"coalescing_thread_id": "$thread", "payload_trusted": True},
            ),
            (
                second,
                "message",
                None,
                {"coalescing_thread_id": "$thread", "payload_trusted": True},
            ),
        ],
    )

    assert len(envelopes) == 1
    assert envelopes[0].attachment_ids == ("att-001", "att-002")
    assert payload_requests[0].current_attachment_ids == ["att-001", "att-002"]


@pytest.mark.asyncio
async def test_coalesced_non_primary_mention_reaches_final_envelope(tmp_path: Path) -> None:
    """Mention metadata from non-primary coalesced events should reach context extraction."""
    bot = _make_bot(tmp_path, debounce_ms=10)
    room = _make_room(joined_user_id=bot.matrix_id.full_id)
    # The batch's last event is its primary one, so the mention rides on an earlier event.
    first = _mention_text_event(
        event_id="$mention",
        body="@test_agent first",
        mentioned_user_ids=["@mindroom_test_agent:localhost"],
    )
    second = _text_event(event_id="$plain", body="second", server_timestamp=1001)

    envelopes, _media_batches, _payload_requests = await _capture_gate_dispatches(
        bot,
        room,
        [
            (first, "message", None, {"coalescing_thread_id": "$thread"}),
            (second, "message", None, {"coalescing_thread_id": "$thread"}),
        ],
    )

    assert len(envelopes) == 1
    assert envelopes[0].mentioned_agents == ("test_agent",)


@pytest.mark.asyncio
async def test_untrusted_raw_payload_metadata_spoofing_does_not_reach_envelope_or_payload(
    tmp_path: Path,
) -> None:
    """User-authored internal payload keys should not become trusted handoff metadata."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room()
    event = _text_event(event_id="$spoof", body="hello", source_kind="hook_dispatch")
    content = event.source["content"]
    assert isinstance(content, dict)
    content[ATTACHMENT_IDS_KEY] = ["spoofed-attachment"]
    content[ORIGINAL_SENDER_KEY] = "@spoofed:localhost"
    content[VOICE_RAW_AUDIO_FALLBACK_KEY] = True
    content[SKIP_MENTIONS_KEY] = True
    content["com.mindroom.hook_source"] = "spoofed:message_received"
    content[HOOK_MESSAGE_RECEIVED_DEPTH_KEY] = 2
    captured_extra_content: list[object] = []

    envelopes, _media_batches, payload_requests = await _capture_gate_dispatches(
        bot,
        room,
        [(event, "message", None, {})],
        captured_plan_extra_content=captured_extra_content,
    )

    assert envelopes[0].source_kind == "message"
    assert envelopes[0].hook_source is None
    assert envelopes[0].message_received_depth == 0
    assert envelopes[0].attachment_ids == ()
    assert payload_requests[0].current_attachment_ids == []
    assert captured_extra_content == [None]


@pytest.mark.asyncio
async def test_untrusted_nested_skip_mentions_does_not_suppress_visible_mentions(
    tmp_path: Path,
) -> None:
    """Nested edit-layer skip metadata should not suppress visible mentions."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room(joined_user_id=bot.matrix_id.full_id)
    event = _text_event(event_id="$nested-skip", body="* @test_agent edited")
    content = event.source["content"]
    assert isinstance(content, dict)
    content["m.new_content"] = {
        "msgtype": "m.text",
        "body": "@test_agent edited",
        "m.mentions": {"user_ids": ["@mindroom_test_agent:localhost"]},
        SKIP_MENTIONS_KEY: True,
    }
    captured_extra_content: list[object] = []

    envelopes, _media_batches, payload_requests = await _capture_gate_dispatches(
        bot,
        room,
        [(event, "message", None, {})],
        captured_plan_extra_content=captured_extra_content,
    )

    assert envelopes[0].source_kind == "message"
    assert envelopes[0].mentioned_agents == ("test_agent",)
    assert envelopes[0].attachment_ids == ()
    assert payload_requests[0].current_attachment_ids == []
    assert captured_extra_content == [None]


@pytest.mark.asyncio
async def test_untrusted_coalesced_payload_metadata_spoofing_does_not_reach_envelope_or_payload(
    tmp_path: Path,
) -> None:
    """Synthetic coalesced user batches should not trust internal keys from primary content."""
    bot = _make_bot(tmp_path, debounce_ms=10)
    room = _make_room(joined_user_id=bot.matrix_id.full_id)
    first = _text_event(event_id="$coalesced-first", body="first")
    second = _text_event(event_id="$coalesced-spoof", body="@test_agent second", server_timestamp=1001)
    second_content = second.source["content"]
    assert isinstance(second_content, dict)
    second_content["m.mentions"] = {"user_ids": ["@mindroom_test_agent:localhost"]}
    second_content[ATTACHMENT_IDS_KEY] = ["spoofed-attachment"]
    second_content[ORIGINAL_SENDER_KEY] = "@spoofed:localhost"
    second_content[VOICE_RAW_AUDIO_FALLBACK_KEY] = True
    second_content[SKIP_MENTIONS_KEY] = True
    captured_extra_content: list[object] = []

    envelopes, _media_batches, payload_requests = await _capture_gate_dispatches(
        bot,
        room,
        [
            (first, "message", None, {"coalescing_thread_id": "$thread"}),
            (second, "message", None, {"coalescing_thread_id": "$thread"}),
        ],
        captured_plan_extra_content=captured_extra_content,
    )

    assert len(envelopes) == 1
    assert envelopes[0].mentioned_agents == ("test_agent",)
    assert envelopes[0].requester_id == "@user:localhost"
    assert envelopes[0].attachment_ids == ()
    assert payload_requests[0].current_attachment_ids == []
    assert captured_extra_content == [None]


@pytest.mark.asyncio
async def test_untrusted_synthetic_voice_payload_metadata_spoofing_is_not_trusted(
    tmp_path: Path,
) -> None:
    """Synthetic voice wrappers should not imply trusted internal payload metadata."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    bot.config.agents["test_agent"].thread_mode = "room"
    room = _make_room()
    spoofed_voice = PreparedIngress(
        sender="@user:localhost",
        event_id="$voice-spoof",
        body="voice transcript",
        source={
            "content": {
                "msgtype": "m.text",
                "body": "voice transcript",
                ATTACHMENT_IDS_KEY: ["spoofed-attachment"],
                ORIGINAL_SENDER_KEY: "@spoofed:localhost",
                VOICE_RAW_AUDIO_FALLBACK_KEY: True,
                SKIP_MENTIONS_KEY: True,
            },
        },
        server_timestamp=1000,
        payload_trusted=True,
    )
    captured_extra_content: list[object] = []

    envelopes, _media_batches, payload_requests = await _capture_gate_dispatches(
        bot,
        room,
        [(spoofed_voice, "voice", None, {})],
        captured_plan_extra_content=captured_extra_content,
    )

    assert envelopes[0].source_kind == "voice"
    assert envelopes[0].attachment_ids == ()
    assert payload_requests[0].current_attachment_ids == []
    assert captured_extra_content == [None]


@pytest.mark.asyncio
async def test_trusted_voice_normalized_payload_metadata_reaches_envelope_and_payload(
    tmp_path: Path,
) -> None:
    """Voice normalizer-owned internal metadata should remain trusted when explicitly marked."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    bot.config.agents["test_agent"].thread_mode = "room"
    room = _make_room()
    voice_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$voice-trusted",
        body="voice transcript",
        source={
            "content": {
                "msgtype": "m.text",
                "body": "voice transcript",
                ATTACHMENT_IDS_KEY: ["voice-attachment"],
                ORIGINAL_SENDER_KEY: "@user:localhost",
                VOICE_RAW_AUDIO_FALLBACK_KEY: True,
            },
        },
        server_timestamp=1000,
        payload_trusted=True,
    )
    captured_extra_content: list[object] = []

    envelopes, _media_batches, payload_requests = await _capture_gate_dispatches(
        bot,
        room,
        [(voice_event, "voice", None, {"payload_trusted": True})],
        captured_plan_extra_content=captured_extra_content,
    )

    assert envelopes[0].source_kind == "voice"
    assert envelopes[0].attachment_ids == ("voice-attachment",)
    assert payload_requests[0].current_attachment_ids == ["voice-attachment"]
    assert payload_requests[0].trusted_current_attachment_ids == ["voice-attachment"]
    assert captured_extra_content == [
        {
            ATTACHMENT_IDS_KEY: ["voice-attachment"],
            ORIGINAL_SENDER_KEY: "@user:localhost",
            VOICE_RAW_AUDIO_FALLBACK_KEY: True,
        },
    ]


@pytest.mark.asyncio
async def test_trusted_voice_transcript_metadata_reaches_envelope_and_payload(
    tmp_path: Path,
) -> None:
    """Successful voice transcript metadata should survive handoff as hidden payload guidance."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    bot.config.agents["test_agent"].thread_mode = "room"
    room = _make_room()
    voice_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$voice-transcript",
        body="voice transcript",
        source={
            "content": {
                "msgtype": "m.text",
                "body": "voice transcript",
                ATTACHMENT_IDS_KEY: ["voice-attachment"],
                ORIGINAL_SENDER_KEY: "@user:localhost",
                VOICE_TRANSCRIPT_KEY: True,
            },
        },
        server_timestamp=1000,
        payload_trusted=True,
    )
    captured_extra_content: list[object] = []

    envelopes, _media_batches, payload_requests = await _capture_gate_dispatches(
        bot,
        room,
        [(voice_event, "voice", None, {"payload_trusted": True})],
        captured_plan_extra_content=captured_extra_content,
    )

    assert envelopes[0].source_kind == "voice"
    assert payload_requests[0].current_attachment_ids == ["voice-attachment"]
    assert payload_requests[0].trusted_current_attachment_ids == ["voice-attachment"]
    assert payload_requests[0].voice_transcript is True
    assert captured_extra_content == [
        {
            ATTACHMENT_IDS_KEY: ["voice-attachment"],
            ORIGINAL_SENDER_KEY: "@user:localhost",
            VOICE_TRANSCRIPT_KEY: True,
        },
    ]


@pytest.mark.asyncio
async def test_coalesced_root_voice_attachment_is_trusted_when_later_text_is_primary(tmp_path: Path) -> None:
    """Root voice audio should stay in the current payload when later root text becomes primary."""
    bot = _make_bot(tmp_path, debounce_ms=10)
    room = _make_room()
    voice_event = PreparedIngress(
        sender="@user:localhost",
        event_id="$voice-root",
        body="voice transcript",
        source={
            "content": {
                "msgtype": "m.text",
                "body": "voice transcript",
                ATTACHMENT_IDS_KEY: ["voice-attachment"],
                ORIGINAL_SENDER_KEY: "@user:localhost",
                VOICE_RAW_AUDIO_FALLBACK_KEY: True,
            },
        },
        server_timestamp=1000,
        payload_trusted=True,
    )
    text_event = _text_event(event_id="$typed-root", body="typed follow-up", server_timestamp=1001)

    envelopes, _media_batches, payload_requests = await _capture_gate_dispatches(
        bot,
        room,
        [
            (
                voice_event,
                "voice",
                None,
                {"coalescing_thread_id": None, "payload_trusted": True},
            ),
            (text_event, "message", None, {"coalescing_thread_id": None}),
        ],
    )

    assert len(envelopes) == 1
    assert envelopes[0].attachment_ids == ("voice-attachment",)
    assert payload_requests[0].current_attachment_ids == ["voice-attachment"]
    assert payload_requests[0].trusted_current_attachment_ids == ["voice-attachment"]


@pytest.mark.asyncio
async def test_untrusted_sidecar_payload_metadata_spoofing_does_not_reach_envelope_or_payload(
    tmp_path: Path,
) -> None:
    """User-authored sidecar JSON should hydrate text without trusting internal payload keys."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room(joined_user_id=bot.matrix_id.full_id)
    sidecar_event = _file_event(event_id="$sidecar-spoof", body="preview.txt")
    sidecar_content = sidecar_event.source["content"]
    assert isinstance(sidecar_content, dict)
    sidecar_content.update(
        {
            "msgtype": "m.file",
            "body": "preview",
            "info": {"mimetype": "application/json"},
            "io.mindroom.long_text": {
                "version": 2,
                "encoding": "matrix_event_content_json",
            },
            "url": "mxc://localhost/spoof-sidecar",
        },
    )
    hydrated_content = {
        "msgtype": "m.text",
        "body": "@test_agent hydrated sidecar",
        "m.mentions": {"user_ids": ["@mindroom_test_agent:localhost"]},
        ATTACHMENT_IDS_KEY: ["spoofed-attachment"],
        ORIGINAL_SENDER_KEY: "@spoofed:localhost",
        VOICE_RAW_AUDIO_FALLBACK_KEY: True,
        SKIP_MENTIONS_KEY: True,
    }
    response = MagicMock(spec=nio.DownloadResponse)
    response.body = json.dumps(hydrated_content).encode("utf-8")
    bot.client.download = AsyncMock(return_value=response)
    captured_envelopes: list[MessageEnvelope] = []
    captured_extra_content: list[object] = []
    payload_requests: list[DispatchPayloadWithAttachmentsRequest] = []

    async def record_plan(*args: object, **_kwargs: object) -> DispatchPlan:
        dispatch = cast("PreparedDispatch", args[1])
        captured_envelopes.append(dispatch.envelope)
        return _respond_dispatch_plan()

    def record_attachment_parts(prepared: Any) -> tuple[list[str], list[str], dict[str, Any]]:  # noqa: ANN401
        parts = _attachment_parts(prepared)
        captured_extra_content.append(parts[2] or None)
        return parts

    async def record_payload_request(request: DispatchPayloadWithAttachmentsRequest) -> DispatchPayload:
        payload_requests.append(request)
        return DispatchPayload(prompt=request.prompt, attachment_ids=list(request.current_attachment_ids))

    async def record_response(*args: object, **_kwargs: object) -> None:
        await prepare_payload_via_seam(bot, args)

    with (
        patch.object(
            bot._conversation_resolver,
            "extract_dispatch_context",
            new=AsyncMock(side_effect=_resolver_mention_context(bot)),
        ),
        patch.object(bot._turn_policy, "plan_turn", new=AsyncMock(side_effect=record_plan)),
        patch("mindroom.turns.dispatch._attachment_parts", side_effect=record_attachment_parts),
        patch.object(bot._turn_dispatcher, "_execute_response_action", new=AsyncMock(side_effect=record_response)),
        patch.object(
            bot._inbound_turn_normalizer,
            "build_dispatch_payload_with_attachments",
            new=AsyncMock(side_effect=record_payload_request),
        ),
    ):
        ticket = bot._turn_ingress.reserve_prompt_ingress_order(room, "@user:localhost")
        handled = await bot._turn_ingress._normalize_and_dispatch_text(
            room,
            sidecar_event,
            make_ingress_facts(sidecar_event.sender, requester_user_id="@user:localhost"),
            ticket=ticket,
            coalescing_thread_id="$thread",
        )
        ticket.close()
        await bot._coalescing_gate.drain_all()

    assert handled is TurnDispatchOutcome.DEFERRED
    assert captured_envelopes[0].source_kind == "message"
    assert captured_envelopes[0].mentioned_agents == ("test_agent",)
    assert captured_envelopes[0].requester_id == "@user:localhost"
    assert captured_envelopes[0].attachment_ids == ()
    assert payload_requests[0].current_attachment_ids == []
    assert captured_extra_content == [None]


@pytest.mark.asyncio
async def test_sidecar_hydration_preserves_trusted_attachment_metadata(tmp_path: Path) -> None:
    """Trusted hydrated sidecar attachment metadata should feed the envelope and payload request."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room()
    hydrated = PreparedIngress(
        sender="@mindroom_test_agent:localhost",
        event_id="$trusted-sidecar",
        body="hydrated scheduled body",
        source={
            "content": {
                "msgtype": "m.text",
                "body": "hydrated scheduled body",
                ATTACHMENT_IDS_KEY: ["sidecar-att"],
            },
        },
        server_timestamp=1000,
    )
    captured_envelopes: list[MessageEnvelope] = []
    payload_requests: list[DispatchPayloadWithAttachmentsRequest] = []

    async def record_plan(*args: object, **_kwargs: object) -> DispatchPlan:
        dispatch = cast("PreparedDispatch", args[1])
        captured_envelopes.append(dispatch.envelope)
        return _respond_dispatch_plan()

    async def record_payload_request(request: DispatchPayloadWithAttachmentsRequest) -> DispatchPayload:
        payload_requests.append(request)
        return DispatchPayload(prompt=request.prompt, attachment_ids=list(request.current_attachment_ids))

    async def record_response(*args: object, **_kwargs: object) -> None:
        await prepare_payload_via_seam(bot, args)

    with (
        patch.object(
            bot._inbound_turn_normalizer,
            "build_dispatch_payload_with_attachments",
            new=AsyncMock(side_effect=record_payload_request),
        ),
        patch.object(bot._turn_policy, "plan_turn", new=AsyncMock(side_effect=record_plan)),
        patch.object(bot._turn_dispatcher, "_execute_response_action", new=AsyncMock(side_effect=record_response)),
    ):
        await dispatch_test_turn(
            bot._turn_dispatcher,
            room,
            hydrated,
            "@requester:localhost",
            facts=replace(
                bot._ingress_validator.classify(hydrated, room_id=room.room_id),
                source_kind="scheduled",
                lane_requester_id="@requester:localhost",
            ),
            payload_metadata=DispatchPayloadMetadata(attachment_ids=None),
        )

    assert captured_envelopes[0].source_kind == "scheduled"
    assert captured_envelopes[0].attachment_ids == ("sidecar-att",)
    assert payload_requests[0].current_attachment_ids == ["sidecar-att"]


@pytest.mark.asyncio
async def test_sidecar_hydration_refreshes_prompt_and_mentions_before_dispatch(tmp_path: Path) -> None:
    """Prepared sidecar metadata should feed the envelope and persisted prompts before dispatch."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room(joined_user_id=bot.matrix_id.full_id)
    hydrated = PreparedIngress(
        sender="@user:localhost",
        event_id="$sidecar",
        body="@test_agent hydrated body",
        source={
            "content": {
                "msgtype": "m.text",
                "body": "@test_agent hydrated body",
                "m.mentions": {"user_ids": ["@mindroom_test_agent:localhost"]},
            },
        },
        server_timestamp=1000,
    )
    captured_envelopes: list[MessageEnvelope] = []
    captured_handled_turns: list[TurnRecord] = []

    async def record_plan(*args: object, **_kwargs: object) -> DispatchPlan:
        dispatch = cast("PreparedDispatch", args[1])
        captured_envelopes.append(dispatch.envelope)
        return _respond_dispatch_plan()

    async def record_response(*_args: object, **kwargs: object) -> None:
        captured_handled_turns.append(cast("TurnRecord", kwargs["handled_turn"]))

    handled_turn = TurnRecord.create(["$sidecar"], source_event_prompts={"$sidecar": "@test_agent hydrated body"})
    with (
        patch.object(bot._turn_policy, "plan_turn", new=AsyncMock(side_effect=record_plan)),
        patch.object(bot._turn_dispatcher, "_execute_response_action", new=AsyncMock(side_effect=record_response)),
    ):
        await dispatch_test_turn(
            bot._turn_dispatcher,
            room,
            hydrated,
            "@user:localhost",
            handled_turn=handled_turn,
        )

    assert captured_envelopes[0].mentioned_agents == ("test_agent",)
    assert captured_handled_turns[0].source_event_prompts == {"$sidecar": "@test_agent hydrated body"}


@pytest.mark.asyncio
async def test_sidecar_gate_failure_retries_original_media_callback(tmp_path: Path) -> None:
    """A hydrated file sidecar must retain its exact MEDIA callback owner."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = _make_room()
    sidecar = _file_event(event_id="$sidecar-retry", body="preview.txt")
    sidecar_content = sidecar.source["content"]
    assert isinstance(sidecar_content, dict)
    sidecar_content["io.mindroom.long_text"] = {
        "version": 2,
        "encoding": "matrix_event_content_json",
        "original_event_size": 100_000,
        "preview_size": len(sidecar.body),
        "is_complete_content": True,
    }
    hydrated = PreparedIngress(
        sender=sidecar.sender,
        event_id=sidecar.event_id,
        body="hydrated body",
        source={"content": {"msgtype": "m.text", "body": "hydrated body"}},
        server_timestamp=sidecar.server_timestamp,
    )
    retry_pending_source = MagicMock()

    with (
        # The gate hands a failed batch's sources back to the journal, which retries their callbacks.
        patch.object(bot._coalescing_gate, "_on_dispatch_failure", new=retry_pending_source),
        patch.object(
            bot._inbound_turn_normalizer,
            "resolve_text_event",
            new=AsyncMock(return_value=hydrated),
        ),
        patch.object(
            TurnDispatcher,
            "dispatch_turn",
            new=AsyncMock(side_effect=RuntimeError("dispatch failed")),
        ),
    ):
        ticket = bot._turn_ingress.reserve_prompt_ingress_order(room, sidecar.sender)
        outcome = await bot._turn_ingress._normalize_and_dispatch_text(
            room,
            sidecar,
            make_ingress_facts(sidecar.sender, requester_user_id=sidecar.sender),
            ticket=ticket,
            coalescing_thread_id=None,
        )
        drain_result = await bot._coalescing_gate.drain_all()

    assert outcome is TurnDispatchOutcome.DEFERRED
    assert drain_result.dispatch_failure_count == 1
    retry_pending_source.assert_called_once_with(room.room_id, (sidecar.event_id,))


@pytest.mark.asyncio
async def test_router_skips_intermediate_agent_stream_edit_without_precheck(tmp_path: Path) -> None:
    """Keep progressive stream edits on the pre-existing fast ignore path."""
    bot = _make_bot(tmp_path, agent_name="router")
    room = _make_room()
    streaming_edit = _text_event(
        event_id="$agent-stream-edit",
        body="* partial response",
        sender="@mindroom_test_agent:localhost",
    )
    content = streaming_edit.source["content"]
    assert isinstance(content, dict)
    content[STREAM_STATUS_KEY] = STREAM_STATUS_STREAMING
    content["m.new_content"] = {
        "msgtype": "m.text",
        "body": "partial response",
        STREAM_STATUS_KEY: STREAM_STATUS_STREAMING,
    }
    content["m.relates_to"] = {
        "rel_type": "m.replace",
        "event_id": "$agent-placeholder",
    }
    assert EventInfo.from_event(streaming_edit.source).is_edit
    replace_turn_deps(bot)

    with patch(
        "mindroom.turns.ingress.TurnIngress._precheck_dispatch_event",
        side_effect=AssertionError("intermediate stream edits must skip ingress precheck"),
    ) as precheck:
        outcome = await bot._turn_ingress.handle_text_event(room, streaming_edit)

    assert outcome is TurnDispatchOutcome.INTENTIONALLY_IGNORED
    precheck.assert_not_called()


@pytest.mark.asyncio
async def test_first_router_turn_refreshes_lazy_members_before_mention_routing(tmp_path: Path) -> None:
    """A partial lazy-member cache must not hide a joined mentioned participant."""
    bot = _make_bot(tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = nio.MatrixRoom("!room:localhost", bot.matrix_id.full_id)
    requester_user_id = "@user:localhost"
    mentioned_user_id = "@human:localhost"
    room.add_member(bot.matrix_id.full_id, "Router", None)
    room.add_member(requester_user_id, "User", None)
    bot.client.joined_members.return_value = nio.JoinedMembersResponse(
        members=[
            nio.RoomMember(bot.matrix_id.full_id, "Router", None),
            nio.RoomMember(requester_user_id, "User", None),
            nio.RoomMember(mentioned_user_id, "Human", None),
        ],
        room_id=room.room_id,
    )
    event = _text_event(event_id="$lazy-human-mention", body=f"hello {mentioned_user_id}")
    content = event.source["content"]
    assert isinstance(content, dict)
    content["m.mentions"] = {"user_ids": [mentioned_user_id]}

    with patch.object(
        bot._turn_ingress,
        "_dispatch_prepared_text_like_ingress",
        new=AsyncMock(return_value=TurnDispatchOutcome.DEFERRED),
    ):
        await bot._turn_ingress.handle_text_event(room, event)

    assert room_membership_is_complete(room)
    assert mentioned_user_id in cached_joined_member_ids(room)
    assert not room.members_synced
    assert mentioned_user_id not in room.users


@pytest.mark.asyncio
async def test_first_turn_membership_refresh_failure_reuses_cached_state_for_planning(tmp_path: Path) -> None:
    """A failed boundary refresh must not be retried during the same turn's planning."""
    bot = _make_bot(tmp_path, debounce_ms=0)
    room = nio.MatrixRoom("!adhoc:localhost", bot.matrix_id.full_id)
    requester_user_id = "@user:localhost"
    room.add_member(bot.matrix_id.full_id, "TestAgent", None)
    room.add_member(requester_user_id, "User", None)
    bot.client.joined_members.side_effect = TimeoutError("membership lookup timed out")
    event = _text_event(event_id="$membership-timeout", body="hello")

    with patch.object(bot._turn_dispatcher, "_execute_response_action", new=AsyncMock()):
        outcome = await bot._turn_ingress.handle_text_event(room, event)
        drain_result = await bot._coalescing_gate.drain_all()

    assert outcome is TurnDispatchOutcome.DEFERRED
    assert drain_result.dispatch_failure_count == 0
    bot.client.joined_members.assert_awaited_once_with(room.room_id)
    assert not room.members_synced
