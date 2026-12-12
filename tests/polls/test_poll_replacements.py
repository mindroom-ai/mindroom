"""A replacement may change a body, but never a Matrix wire event type."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

import nio
import pytest

from mindroom.matrix.conversation_hydration import _projected_from_event, _reduce_current_revision
from mindroom.matrix.event_types import STABLE_POLL_START_TYPE, UNSTABLE_POLL_START_TYPE
from mindroom.matrix.journal_ingress import ingestion_timeline_views
from mindroom.matrix.polls import PollStart, build_poll_edit_content, build_poll_start_content
from tests.polls.conftest import wire_event
from tests.test_conversation_hydration import BOT, ROOM, FakeClient, hydrator, parse, raw, redaction

if TYPE_CHECKING:
    from mindroom.event_journal.store import EventJournalStore

_TEXT = "m.room.message"
type _ReplacementEvents = tuple[dict[str, Any], dict[str, Any], dict[str, Any]]


@pytest.fixture(
    params=[
        (_TEXT, STABLE_POLL_START_TYPE),
        (STABLE_POLL_START_TYPE, _TEXT),
        (STABLE_POLL_START_TYPE, UNSTABLE_POLL_START_TYPE),
    ],
    ids=["text-to-poll", "poll-to-text", "stable-to-unstable"],
)
def replacements(request: pytest.FixtureRequest, draft: PollStart) -> _ReplacementEvents:
    """Return an original, a matching edit and a newer same-sender cross-type edit."""
    original_type, wrong_type = request.param
    draft = replace(draft, event_type=original_type)
    root = (
        raw("$root", "Lunch?", ts=10)
        if original_type == _TEXT
        else wire_event("$root", build_poll_start_content(draft), event_type=original_type)
    )

    def edit(event_id: str, event_type: str, ts: int) -> dict[str, Any]:
        if event_type == _TEXT:
            return raw(event_id, "Dinner?", ts=ts, replaces="$root", sender=root["sender"])
        content = build_poll_edit_content("$root", replace(draft, question="Dinner?", event_type=event_type))
        return wire_event(event_id, content, event_type=event_type, sender=root["sender"], ts=ts)

    return root, edit("$match", original_type, 11), edit("$mismatch", wrong_type, 12)


@pytest.mark.asyncio
@pytest.mark.parametrize("order", ["live", "held", "held-with-match"])
async def test_live_projection_requires_exact_replacement_type(
    journal_store: EventJournalStore,
    replacements: _ReplacementEvents,
    order: Literal["live", "held", "held-with-match"],
) -> None:
    """A newer wrong-type edit cannot replace the original or evict a matching held edit."""
    root, matching, mismatched = replacements
    sources = {"live": [root, mismatched], "held": [mismatched, root], "held-with-match": [matching, mismatched, root]}
    store = journal_store.principal("live")
    for source in sources[order]:
        views = ingestion_timeline_views(
            room_id=ROOM,
            source=source,
            self_sender=BOT,
            provenance=nio.TimelineEventProvenance.LIVE,
        )
        assert views is not None
        await store.admit(*views)
    [message] = (await store.read_conversation(room_id=ROOM, thread_id=None, limit=10)).messages
    assert message.logical_event_id == "$root"
    assert message.revision_event_id == ("$match" if order == "held-with-match" else "$root")


@pytest.mark.asyncio
async def test_rebuilt_projection_requires_exact_replacement_type(
    journal_store: EventJournalStore,
    replacements: _ReplacementEvents,
) -> None:
    """Both rebuilding a room and reducing its fetched edits keep the same-type revision."""
    root, matching, mismatched = replacements
    original, valid, invalid = (_projected_from_event(ROOM, parse(source), self_sender=BOT) for source in replacements)
    assert original is not None
    assert valid is not None
    assert invalid is not None
    assert _reduce_current_revision(original, [invalid, valid]).event_id == "$match"

    store = journal_store.principal("rebuilt")
    client = FakeClient(history=[mismatched, matching, root])
    await hydrator(store, client).ensure_hydrated(room_id=ROOM, thread_id=None)
    [message] = (await store.read_conversation(room_id=ROOM, thread_id=None, limit=10)).messages
    assert message.revision_event_id == "$match"


@pytest.mark.asyncio
async def test_refetch_requires_exact_event_type(journal_store: EventJournalStore, draft: PollStart) -> None:
    """Resolving a redacted revision cannot install a body of a different event type."""
    content = build_poll_start_content(draft)
    root = wire_event("$poll", content)
    edit = wire_event("$edit", build_poll_edit_content("$poll", replace(draft, question="Dinner?")), ts=12)
    store = journal_store.principal("refresh")
    for source in (root, edit, redaction("$redaction", "$edit", ts=14)):
        views = ingestion_timeline_views(
            room_id=ROOM,
            source=source,
            self_sender=BOT,
            provenance=nio.TimelineEventProvenance.LIVE,
        )
        assert views is not None
        await store.admit(*views)
    [request] = (await store.read_conversation(room_id=ROOM, thread_id=None, limit=10)).refresh_pending
    assert (
        await store.install_refetched_revision(
            request,
            revision_event_id="$text",
            revision_event_type=_TEXT,
            revision_ts=11,
            revision_sender=root["sender"],
            content={"msgtype": "m.text", "body": "Wrong type"},
        )
        is None
    )
    assert await store.install_refetched_revision(
        request,
        revision_event_id="$poll",
        revision_event_type=draft.event_type,
        revision_ts=10,
        revision_sender=root["sender"],
        content=content,
    )
