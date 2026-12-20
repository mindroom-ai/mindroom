"""Fixtures shared by the authored-turn admission, delivery, and usage tests."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import nio

from mindroom.dispatch_recovery_context import turn_dispatch_recovery_scope
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.hooks.registry import HookRegistry
from mindroom.matrix.client_visible_messages import RawRoomEventResponse
from tests.access_schema_support import with_responder_access
from tests.bot_helpers import _hook_plugin
from tests.response_runner_helpers import _bot, _plain_request, _target

if TYPE_CHECKING:
    from contextlib import AbstractContextManager
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.reply_turn.request import ResponseRequest


def _authored_bot(tmp_path: Path, *, journal_store: EventJournalStore | None = None) -> AgentBot:
    """Give the human an explicit grant for cases exercising a specific authored proof."""
    bot = _bot(tmp_path, journal_store=journal_store)
    with_responder_access(bot.config, bot.agent_name, current_room_members=True, users=["@user:localhost"])
    return bot


def _human_event(
    event_id: str,
    content: dict[str, object],
    *,
    room_id: str = "!room:localhost",
    author_id: str = "@user:localhost",
) -> nio.RoomMessageText:
    return nio.RoomMessageText.from_dict(
        {
            "type": "m.room.message",
            "room_id": room_id,
            "event_id": event_id,
            "sender": author_id,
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
    author_id: str = "@user:localhost",
    **extra_content: object,
) -> tuple[ResponseRequest, int]:
    request = _plain_request(_target(thread_id=thread_id))
    envelope = request.response_envelope
    request = replace(
        request,
        response_envelope=replace(
            envelope,
            origin=replace(envelope.origin, _human_authored=True, transport_sender_id=author_id),
        ),
    )
    source = _human_event("$event", extra_content, room_id=request.room_id, author_id=author_id)
    assert bot.client is not None
    bot.client._send = AsyncMock(return_value=RawRoomEventResponse(source))
    return request, source.server_timestamp


def _human_inbound_event(request: ResponseRequest, timestamp: int) -> InboundEvent:
    """Build the durable ingress row for a request prepared by `_human_request`."""
    return InboundEvent(
        request.response_envelope.source_event_id,
        request.room_id,
        None,
        EventKind.MESSAGE,
        EventClass.ACTIONABLE,
        request.user_id,
        timestamp,
        {},
    )


def _live_request(request: ResponseRequest) -> AbstractContextManager[None]:
    return turn_dispatch_recovery_scope(
        active=True,
        live_source=(request.room_id, request.response_envelope.source_event_id),
    )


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


def install_authored_hooks(bot: AgentBot, hooks: list[object], *, plugin_name: str = "aid") -> None:
    """Install one hook fixture under the requested plugin name."""
    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin(plugin_name, hooks)])
