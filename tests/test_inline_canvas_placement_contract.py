"""Pin the anchored Canvas wire case separately from the stable Chat UI export."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

import pytest

from mindroom.custom_tools.chat_ui import ChatUITools
from mindroom.event_journal.store import EventJournalStore
from mindroom.matrix.message_builder import build_message_content
from mindroom.matrix_content_keys import REPLY_ID_CONTENT_KEY
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.chat_ui_contract_fixture import (
    CONTRACT_CANVAS_HTML,
    CONTRACT_CANVAS_TITLE,
    CONTRACT_REQUESTER_ID,
    CONTRACT_ROOM_ID,
    CONTRACT_THREAD_ID,
    _contract_event,
    _update_contract_canvas,
    make_chat_ui_context,
    serialize_chat_ui_contract,
)
from tests.reply_span_helpers import reply_span


async def _build_inline_canvas_placement(tmp_path: Path) -> dict[str, object]:
    """Capture a bound inline create, an update outside the span, and the formatted reply."""
    case_id = "thread/show_canvas/anchored"
    event_id = "$chat-ui-contract-thread-show_canvas-anchored"
    context = replace(
        make_chat_ui_context(
            tmp_path,
            room_id=CONTRACT_ROOM_ID,
            thread_id=CONTRACT_THREAD_ID,
            requester_id=CONTRACT_REQUESTER_ID,
            event_id=event_id,
        ),
        _matrix_reply_available=True,
    )
    journal = EventJournalStore.open_sqlite(tmp_path / "chat-ui-contract.sqlite")
    try:
        with patch("mindroom.reply_scope.uuid4", side_effect=(UUID(int=1), UUID("0123456789abcdef0123456789abcdef"))):
            async with reply_span(
                journal.principal("researcher"),
                source_event_id="$request",
                room_id=context.room_id,
                thread_id=context.resolved_thread_id,
                entity_name=context.agent_name,
            ) as span:
                with tool_runtime_context(context):
                    result = json.loads(
                        await ChatUITools().show_canvas(
                            title=CONTRACT_CANVAS_TITLE,
                            html=CONTRACT_CANVAS_HTML,
                            inline=True,
                        ),
                    )
                reply_id = span.reply_id
    finally:
        await journal.close()
    assert result.get("status") == "ok", result
    assert result.get("event_id") == event_id
    place = result.get("place")
    assert place, result
    original = _contract_event(context, event_id)
    reply = {
        **original,
        "event_id": "$chat-ui-contract-anchored-reply",
        "content": build_message_content(
            f"Choose a plan.\n\n{place}\n\nThen review your selection.",
            thread_event_id=CONTRACT_THREAD_ID,
            reply_to_event_id="$request",
            extra_content={REPLY_ID_CONTENT_KEY: reply_id},
        ),
    }
    edit_id = f"{event_id}-edit"
    update = json.loads(await _update_contract_canvas(context, original, edit_id))
    assert update.get("status") == "ok", update
    assert update.get("revision_event_id") == edit_id
    assert "place" not in update
    return {
        "id": case_id,
        "event": original,
        "replacement": _contract_event(context, edit_id),
        "place": place,
        "reply": reply,
    }


@pytest.mark.asyncio
async def test_inline_canvas_placement_wire_case(tmp_path: Path) -> None:
    """The shared fixture pins the notice, Markdown placement, rendered reply, and notice edit bytes."""
    fixture = Path(__file__).parent / "fixtures" / "inline-canvas-placement-v1.json"
    case = await _build_inline_canvas_placement(tmp_path)
    assert serialize_chat_ui_contract(case).encode("utf-8") == fixture.read_bytes()
