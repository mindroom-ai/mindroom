"""Passive projection and point reads render poll definitions, not live results."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlsplit

import nio
import pytest

from mindroom.matrix.client_visible_messages import (
    RawRoomEventResponse,
    is_visible_poll_start_event,
    is_visible_room_message,
    latest_visible_sources,
    thread_root_body_preview,
)
from mindroom.matrix.conversation_reads import projected_visible_messages
from mindroom.matrix.event_types import POLL_START_EVENT_TYPES, STABLE_POLL_START_TYPE, UNSTABLE_POLL_RESPONSE_TYPE
from mindroom.matrix.journal_ingress import ingestion_timeline_views
from mindroom.matrix.polls import (
    PollStart,
    build_poll_edit_content,
    build_poll_response_content,
    build_poll_start_content,
    format_poll_context_summary,
)
from mindroom.matrix.room_thread_pages import (
    ROOM_HISTORY_MESSAGE_TYPES,
    is_standalone_thread_root,
    raw_room_messages_page,
)
from mindroom.matrix_content_keys import UNREADABLE_EDIT_NOTICE
from tests.polls.conftest import wire_event
from tests.test_conversation_hydration import BOT, ROOM, FakeClient, encrypted, hydrator, parse, raw, redaction
from tests.test_matrix_message_tool import _make_context

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from mindroom.event_journal.store import EventJournalStore

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("redact_edit", [False, True])
async def test_room_walk_matches_live_projection(
    journal_store: EventJournalStore,
    draft: PollStart,
    stable_content: dict[str, Any],
    redact_edit: bool,
) -> None:
    """Specs without body and native replacements survive rebuilding without reading poll relations."""
    draft = replace(draft, event_type=STABLE_POLL_START_TYPE)
    content = {"m.poll": stable_content["m.poll"]}
    root = wire_event("$poll", content, event_type=draft.event_type)
    changed = replace(draft, question="Dinner?")
    edit_content = build_poll_edit_content("$poll", changed)
    edit_content["m.new_content"] = {"m.poll": edit_content["m.poll"]}
    edit = wire_event("$edit", edit_content, event_type=draft.event_type, ts=12)
    vote = wire_event(
        "$vote",
        build_poll_response_content("$poll", ["a"]),
        event_type=UNSTABLE_POLL_RESPONSE_TYPE,
        ts=13,
    )
    live, rebuilt = journal_store.principal("live"), journal_store.principal("rebuilt")
    sources = [root, edit, vote]
    if redact_edit:
        sources.append(redaction("$redaction", "$edit", ts=14))
    cold = (
        [root, {**edit, "content": {}, "unsigned": {"redacted_because": sources[-1]}}, vote] if redact_edit else sources
    )
    client = FakeClient(history=list(reversed(cold)), events={"$poll": root})
    for source in sources:
        views = ingestion_timeline_views(
            room_id=ROOM,
            source=source,
            self_sender=BOT,
            provenance=nio.TimelineEventProvenance.LIVE,
        )
        if views is not None:
            await live.admit(*views)
    live_page = await live.read_conversation(room_id=ROOM, thread_id=None, limit=10)
    if redact_edit:
        assert len(live_page.refresh_pending) == 1
        await hydrator(live, client).resolve_refreshes(live_page.refresh_pending)
        live_page = await live.read_conversation(room_id=ROOM, thread_id=None, limit=10)
    refresh_calls = client.relation_calls
    await hydrator(rebuilt, client).ensure_hydrated(room_id=ROOM, thread_id=None)
    assert client.relation_calls == refresh_calls == int(redact_edit)
    rebuilt_page = await rebuilt.read_conversation(room_id=ROOM, thread_id=None, limit=10)
    assert projected_visible_messages(rebuilt_page) == projected_visible_messages(live_page)
    [message] = projected_visible_messages(rebuilt_page)
    assert message.body == format_poll_context_summary(draft if redact_edit else changed, "$poll")
    assert message.content == (content if redact_edit else edit_content["m.new_content"])
    assert ROOM_HISTORY_MESSAGE_TYPES == ("m.room.message", "m.room.encrypted")


async def test_poll_edit_requires_new_content_live_and_rebuilt(
    journal_store: EventJournalStore,
    draft: PollStart,
) -> None:
    """A parseable replacement fallback is not a poll definition."""
    root = wire_event("$poll", build_poll_start_content(draft))
    fallback = build_poll_edit_content("$poll", replace(draft, question="Dinner?"))
    del fallback["m.new_content"]
    malformed = wire_event("$bad", fallback, ts=12)
    live, rebuilt = journal_store.principal("live"), journal_store.principal("rebuilt")
    for source in (root, malformed):
        views = ingestion_timeline_views(
            room_id=ROOM,
            source=source,
            self_sender=BOT,
            provenance=nio.TimelineEventProvenance.LIVE,
        )
        assert views is not None
        await live.admit(*views)

    client = FakeClient(history=[malformed, root])
    await hydrator(rebuilt, client).ensure_hydrated(room_id=ROOM, thread_id=None)
    for store in (live, rebuilt):
        page = await store.read_conversation(room_id=ROOM, thread_id=None, limit=10)
        [message] = projected_visible_messages(page)
        assert message.latest_event_id == "$poll"
        assert message.body == format_poll_context_summary(draft, "$poll")


async def test_redaction_refresh_preserves_unreadable_poll_edit_notice(
    journal_store: EventJournalStore,
    draft: PollStart,
) -> None:
    """A readable fallback poll revision must not look current after a newer edit stays encrypted."""
    store = journal_store.principal("refresh")
    root = wire_event("$poll", {draft.event_type: build_poll_start_content(draft)[draft.event_type]})
    edit = wire_event("$edit", build_poll_edit_content("$poll", replace(draft, question="Dinner?")), ts=12)
    for source in (root, edit, redaction("$redaction", "$edit", ts=14)):
        views = ingestion_timeline_views(
            room_id=ROOM,
            source=source,
            self_sender=BOT,
            provenance=nio.TimelineEventProvenance.LIVE,
        )
        assert views is not None
        await store.admit(*views)
    page = await store.read_conversation(room_id=ROOM, thread_id=None, limit=10)
    assert len(page.refresh_pending) == 1
    hidden_edit = encrypted(
        "$hidden",
        sender=root["sender"],
        ts=15,
        relates_to={"rel_type": "m.replace", "event_id": "$poll"},
    )
    wrong_type = raw("$text-edit", "Not a poll", ts=16, replaces="$poll", sender=root["sender"])
    client = FakeClient(events={"$poll": root}, relations={"$poll": [wrong_type, hidden_edit]}, olm=object())
    await hydrator(store, client).resolve_refreshes(page.refresh_pending)
    page = await store.read_conversation(room_id=ROOM, thread_id=None, limit=10)
    assert not page.refresh_pending
    messages = projected_visible_messages(page)
    [message] = messages
    assert message.body == f"{format_poll_context_summary(draft, '$poll')}\n\n{UNREADABLE_EDIT_NOTICE}"
    assert await latest_visible_sources(None, ROOM, ["$poll"], messages) == {}


async def test_poll_as_thread_root(journal_store: EventJournalStore, draft: PollStart) -> None:
    """The existing thread walk admits a poll root and its replies, but not votes."""
    root = wire_event("$poll", build_poll_start_content(draft))
    vote = wire_event("$vote", build_poll_response_content("$poll", ["a"]), event_type=UNSTABLE_POLL_RESPONSE_TYPE)
    client = FakeClient(events={"$poll": root}, relations={"$poll": [vote, raw("$reply", "Hello", thread_id="$poll")]})
    store = journal_store.principal("thread")
    await hydrator(store, client).ensure_hydrated(room_id=ROOM, thread_id="$poll")
    page = await store.read_conversation(room_id=ROOM, thread_id="$poll", limit=10)
    assert {message.event_id: message.body for message in projected_visible_messages(page)} == {
        "$poll": format_poll_context_summary(draft, "$poll"),
        "$reply": "Hello",
    }
    assert client.relation_calls == 2  # Normal recursive walk and reply-edit coverage probe only.


async def test_visible_reads_fold_bundled_edit_without_relations(draft: PollStart, tmp_path: Path) -> None:
    """Raw point reads and standalone-root previews work for minimal content and bundled edits."""
    changed = replace(draft, question="Dinner?")
    content = {draft.event_type: build_poll_start_content(draft)[draft.event_type], "m.poll": {}}
    root = wire_event("$poll", content)
    edit_content = build_poll_edit_content("$poll", changed)
    new_content = {draft.event_type: edit_content[draft.event_type], "m.poll": {}}
    edit_content["m.new_content"] = new_content
    mismatched = wire_event("$wrong-type", edit_content, event_type=STABLE_POLL_START_TYPE, ts=16)
    root["unsigned"] = {
        "m.relations": {"m.replace": {"event": wire_event("$edit", edit_content, ts=15), "latest_event": mismatched}},
    }
    context = _make_context(storage_path=tmp_path)
    client = context.client
    client._send = AsyncMock(return_value=RawRoomEventResponse.from_dict(root, ROOM))
    event = parse(root)
    assert is_visible_poll_start_event(event)
    assert not is_visible_room_message(event)
    assert is_standalone_thread_root(client, ROOM, event)
    preview = await thread_root_body_preview(
        event,
        client=client,
        config=context.current_config,
        runtime_paths=context.runtime_paths,
    )
    assert "Dinner?" in preview
    assert "Lunch?" not in preview
    sources = await latest_visible_sources(client, ROOM, ["$poll"], [])
    message = sources["$poll"]
    assert message.is_poll
    assert message.event_type == draft.event_type
    assert message.body == format_poll_context_summary(changed, "$poll")
    assert message.content == new_content
    assert message.latest_event_id == "$edit"
    assert client._send.await_count == 1
    assert "/event/" in client._send.call_args.args[2]


async def test_text_preview_and_point_read_skip_wrong_type_bundled_edits(tmp_path: Path, draft: PollStart) -> None:
    """An ineligible bundle entry cannot win or mask the valid fallback replacement."""
    root = raw("$root", "Lunch?", ts=10)
    edit = raw("$match", "Dinner?", ts=11, replaces="$root")
    edit["content"]["m.new_content"][draft.event_type] = build_poll_start_content(draft)[draft.event_type]
    invalid = {**raw("$mismatch", "Breakfast?", ts=12, replaces="$root"), "type": "m.sticker"}
    root["unsigned"] = {"m.relations": {"m.replace": {"latest_event": invalid, "event": edit}}}
    context = _make_context(storage_path=tmp_path)
    client = context.client
    client._send = AsyncMock(return_value=RawRoomEventResponse.from_dict(root, ROOM))

    preview = await thread_root_body_preview(
        parse(root),
        client=client,
        config=context.current_config,
        runtime_paths=context.runtime_paths,
    )
    assert preview == "Dinner?"
    sources = await latest_visible_sources(client, ROOM, ["$root"], [])
    message = sources["$root"]
    assert not message.is_poll
    assert message.body == "Dinner?"
    assert message.latest_event_id == "$match"


async def test_standalone_history_filter_includes_poll_starts(tmp_path: Path) -> None:
    """The thread listing wire filter, unlike delivery recovery, asks for poll starts."""
    client = _make_context(storage_path=tmp_path).client

    async def send(response_class: type, _method: str, path: str, **_kwargs: object) -> object:
        assert json.loads(parse_qs(urlsplit(path).query)["filter"][0]) == {
            "types": [*ROOM_HISTORY_MESSAGE_TYPES, *POLL_START_EVENT_TYPES],
        }
        return response_class.from_dict({"chunk": [], "start": "from"}, ROOM)

    client._send = AsyncMock(side_effect=send)
    await raw_room_messages_page(client, ROOM, start=None)
