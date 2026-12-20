"""Application membership lookup reuse and invalidation without projection writes."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock
from uuid import uuid4

import nio
import pytest
from nio.durable import RecordKind, SyncBatch, SyncRecord
from nio.durable.model import OwnMembership

from mindroom.event_journal.store import EventJournalStore
from mindroom.matrix.durable_ingestion import _consume_one_ingestion_batch
from mindroom.matrix.member_display_names import room_member_display_names
from mindroom.matrix.room_membership import (
    cached_joined_member_ids,
    capture_room_dispatch_evidence,
    ensure_room_membership_synced,
    invalidate_membership_lookups,
    invalidate_room_dispatch_evidence,
    observe_sync_room_changes,
    room_membership_is_complete,
)
from mindroom.stop import send_stop_button
from tests.runtime_fixture_helpers import make_matrix_client_mock
from tests.test_durable_ingestion_admission import ACCOUNT, ROOM, Session, principal_for

if TYPE_CHECKING:
    from pathlib import Path

PEER = "@peer:example.org"


@pytest.mark.asyncio
async def test_lookup_reuses_application_members_without_rewriting_projection() -> None:
    """Concurrent and repeated turns share one lookup; nio retains its own members."""
    room = nio.MatrixRoom(ROOM, ACCOUNT)
    room.add_member(ACCOUNT, "Bot", None)
    room.add_member("@stale:example.org", "Stale", None)
    client = AsyncMock(spec=nio.AsyncClient)
    requests: list[str] = []

    async def joined_members(room_id: str) -> nio.JoinedMembersResponse:
        requests.append(room_id)
        await asyncio.sleep(0)
        return nio.JoinedMembersResponse(
            [nio.RoomMember(ACCOUNT, "Bot", None), nio.RoomMember(PEER, "Peer", None)],
            ROOM,
        )

    client.joined_members.side_effect = joined_members
    assert all(await asyncio.gather(*(ensure_room_membership_synced(client, room, sender_id=PEER) for _ in range(4))))
    assert await ensure_room_membership_synced(client, room, sender_id=PEER)
    assert requests == [ROOM]
    assert set(room.users) == {ACCOUNT, "@stale:example.org"}
    assert not room.members_synced
    assert cached_joined_member_ids(room) == {ACCOUNT, PEER}
    assert room_member_display_names(room) == {ACCOUNT: "Bot", PEER: "Peer"}


@pytest.mark.asyncio
async def test_projection_change_requires_a_new_membership_lookup() -> None:
    """A new producer membership invalidates the application lookup before reuse."""
    room = nio.MatrixRoom(ROOM, ACCOUNT)
    room.add_member(ACCOUNT, "Bot", None)
    client = AsyncMock(spec=nio.AsyncClient)
    client.joined_members.side_effect = [
        nio.JoinedMembersResponse([nio.RoomMember(ACCOUNT, "Bot", None), nio.RoomMember(PEER, "Peer", None)], ROOM),
        nio.JoinedMembersResponse([nio.RoomMember(ACCOUNT, "Bot", None)], ROOM),
    ]
    assert await ensure_room_membership_synced(client, room, sender_id=PEER)
    room.add_member("@new:example.org", "New", None)
    assert await ensure_room_membership_synced(client, room, sender_id=PEER)
    assert cached_joined_member_ids(room) == {ACCOUNT}
    assert set(room.users) == {ACCOUNT, "@new:example.org"}


@pytest.mark.asyncio
async def test_a_lookup_refused_for_a_membership_change_is_read_again() -> None:
    """A member list the client refused for a membership change during the read is read again and kept."""
    room = nio.MatrixRoom(ROOM, ACCOUNT)
    room.add_member(ACCOUNT, "Bot", None)
    client = AsyncMock(spec=nio.AsyncClient)
    client.joined_members.side_effect = [
        nio.LocalProtocolError("room membership changed during lookup"),
        nio.JoinedMembersResponse([nio.RoomMember(ACCOUNT, "Bot", None), nio.RoomMember(PEER, "Peer", None)], ROOM),
    ]

    assert await ensure_room_membership_synced(client, room, sender_id=PEER)
    assert cached_joined_member_ids(room) == {ACCOUNT, PEER}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "legacy",
        "current",
        "same-target",
        "unknown",
        "other-sender",
        "wrong-raw-room",
        "conflict",
        "malformed",
        "decrypted",
        "state",
        "membership",
        "watched-source",
        "watched-reply",
        "with-policy-change",
    ],
)
async def test_only_unambiguous_redactions_of_acknowledged_stop_reactions_are_ignored(case: str) -> None:
    """The proof follows the room and send acknowledgement, not the event's sender or appearance alone."""
    client = make_matrix_client_mock(user_id=ACCOUNT)
    client.rooms = {ROOM: nio.MatrixRoom(ROOM, ACCOUNT)}
    client.room_send.return_value = nio.RoomSendResponse(event_id="$stop", room_id=ROOM)
    assert await send_stop_button(client, ROOM, "$root") == "$stop"
    current = capture_room_dispatch_evidence(
        client,
        ROOM,
        source_event_id="$stop" if case == "watched-source" else "$source",
        reply_event_id="$stop" if case == "watched-reply" else "$root",
    )
    assert current is not None
    assert current()
    row = _stop_redaction("$unknown" if case == "unknown" else "$stop")
    if case == "legacy":
        row.update(redacts="$stop", content={})
    if case == "same-target":
        row["redacts"] = "$stop"
    if case == "conflict":
        row["redacts"] = "$root"
    if case == "malformed":
        row["redacts"] = None
    if case == "state":
        row["state_key"] = ""
    if case == "other-sender":
        row["sender"] = PEER
    if case == "wrong-raw-room":
        row["room_id"] = "!other:example.org"
    record = SyncRecord(
        RecordKind.TIMELINE,
        ROOM,
        row,
        clear=row if case == "decrypted" else None,
        membership=OwnMembership("join", "leave", 0, 1) if case == "membership" else None,
    )
    records = [record]
    if case == "with-policy-change":
        records.append(SyncRecord(RecordKind.STATE, ROOM, {"type": "m.room.history_visibility", "state_key": ""}))

    for _ in range(2):
        invalidate_membership_lookups(records, account_id=ACCOUNT)
        assert current() is (case in {"legacy", "current", "same-target"})


def _stop_redaction(target: str) -> dict[str, object]:
    return {
        "type": "m.room.redaction",
        "event_id": "$cleanup",
        "origin_server_ts": 20,
        "sender": ACCOUNT,
        "content": {"redacts": target},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["during-send", "after-ack", "wrong-ack-room"])
async def test_stop_ack_does_not_transfer_across_room_lifetimes(case: str) -> None:
    """Only the room owner present throughout the send can remember the acknowledgement."""
    client = make_matrix_client_mock(user_id=ACCOUNT)
    old_room = nio.MatrixRoom(ROOM, ACCOUNT)
    client.rooms = {ROOM: old_room}

    async def send(**_kwargs: object) -> nio.RoomSendResponse:
        if case == "during-send":
            client.rooms[ROOM] = nio.MatrixRoom(ROOM, ACCOUNT)
        ack_room = "!other:example.org" if case == "wrong-ack-room" else ROOM
        return nio.RoomSendResponse(event_id="$stop", room_id=ack_room)

    client.room_send.side_effect = send
    assert await send_stop_button(client, ROOM, "$root") == "$stop"
    if case == "after-ack":
        client.rooms[ROOM] = nio.MatrixRoom(ROOM, ACCOUNT)
    current = capture_room_dispatch_evidence(client, ROOM)
    assert current is not None
    assert current()
    invalidate_membership_lookups([SyncRecord(RecordKind.TIMELINE, ROOM, _stop_redaction("$stop"))], account_id=ACCOUNT)
    assert not current()


@pytest.mark.asyncio
async def test_old_stop_acknowledgements_are_evicted() -> None:
    """Forgetting old acknowledged reactions fails closed without forgetting a recent one."""
    client = make_matrix_client_mock(user_id=ACCOUNT)
    client.rooms = {ROOM: nio.MatrixRoom(ROOM, ACCOUNT)}
    for index in range(65):
        event_id = f"$stop{index}"
        client.room_send.return_value = nio.RoomSendResponse(event_id=event_id, room_id=ROOM)
        assert await send_stop_button(client, ROOM, "$root") == event_id
    current = capture_room_dispatch_evidence(client, ROOM)
    assert current is not None
    assert current()
    recent = SyncRecord(RecordKind.TIMELINE, ROOM, _stop_redaction("$stop64"))
    invalidate_membership_lookups([recent], account_id=ACCOUNT)
    assert current()
    evicted = SyncRecord(RecordKind.TIMELINE, ROOM, _stop_redaction("$stop0"))
    invalidate_membership_lookups([evicted], account_id=ACCOUNT)
    assert not current()


def _member_record(user_id: str, membership: str, display_name: str | None) -> SyncRecord:
    content: dict[str, object] = {"membership": membership}
    if display_name is not None:
        content["displayname"] = display_name
    return SyncRecord(RecordKind.STATE, ROOM, {"type": "m.room.member", "state_key": user_id, "content": content})


@pytest.mark.asyncio
async def test_a_lookup_a_membership_change_interrupted_is_read_again() -> None:
    """A lookup whose room changed while it read is read again, and the answer after the change is kept."""
    room = nio.MatrixRoom(ROOM, ACCOUNT)
    room.add_member(ACCOUNT, "Bot", None)
    client = AsyncMock(spec=nio.AsyncClient)
    answers = [
        nio.JoinedMembersResponse([nio.RoomMember(ACCOUNT, "Bot", None)], ROOM),
        nio.JoinedMembersResponse([nio.RoomMember(ACCOUNT, "Bot", None), nio.RoomMember(PEER, "Peer", None)], ROOM),
    ]

    async def joined_members(_room_id: str) -> nio.JoinedMembersResponse:
        if len(answers) == 2:
            # The peer's join is synced while the first read is in flight.
            invalidate_membership_lookups([_member_record(PEER, "join", "Peer")], account_id=ACCOUNT)
        return answers.pop(0)

    client.joined_members.side_effect = joined_members

    assert await ensure_room_membership_synced(client, room, sender_id=PEER)
    assert cached_joined_member_ids(room) == {ACCOUNT, PEER}
    assert client.joined_members.await_count == 2


@pytest.mark.asyncio
async def test_a_lookup_that_changes_on_every_read_fails_after_3_reads() -> None:
    """A room that changes during each of 3 reads is not known, so the lookup fails."""
    room = nio.MatrixRoom(ROOM, ACCOUNT)
    room.add_member(ACCOUNT, "Bot", None)
    client = AsyncMock(spec=nio.AsyncClient)

    async def joined_members(_room_id: str) -> nio.JoinedMembersResponse:
        invalidate_membership_lookups([_member_record(PEER, "join", "Peer")], account_id=ACCOUNT)
        return nio.JoinedMembersResponse([nio.RoomMember(ACCOUNT, "Bot", None)], ROOM)

    client.joined_members.side_effect = joined_members

    assert not await ensure_room_membership_synced(client, room, sender_id=PEER)
    assert client.joined_members.await_count == 3


async def _looked_up_room() -> tuple[nio.MatrixRoom, AsyncMock]:
    """A room whose partial projection knows only the bot, after one lookup found the bot and a peer."""
    room = nio.MatrixRoom(ROOM, ACCOUNT)
    room.add_member(ACCOUNT, "Bot", None)
    client = AsyncMock(spec=nio.AsyncClient)
    client.joined_members.return_value = nio.JoinedMembersResponse(
        [nio.RoomMember(ACCOUNT, "Bot", None), nio.RoomMember(PEER, "Peer", None)],
        ROOM,
    )
    assert await ensure_room_membership_synced(client, room, sender_id=PEER)
    return room, client


def _member_state(event_id: str, *, avatar: str | None = None) -> dict[str, object]:
    content = {"membership": "join", "displayname": "Peer"}
    if avatar is not None:
        content["avatar_url"] = avatar
    return {
        "type": "m.room.member",
        "event_id": event_id,
        "sender": PEER,
        "state_key": PEER,
        "origin_server_ts": 1,
        "content": content,
    }


@pytest.mark.asyncio
async def test_a_repeated_member_event_keeps_the_lookup() -> None:
    """A known required_state event stays harmless alongside the sender's ordinary timeline traffic."""
    room, client = await _looked_up_room()
    client.user_id = ACCOUNT
    client.rooms = {ROOM: room}
    state = nio.Event.parse_event(_member_state("$member"))
    assert isinstance(state, nio.RoomMemberEvent)
    observe_sync_room_changes(client, ROOM, state=[state], timeline=[])
    evidence = capture_room_dispatch_evidence(client, ROOM)
    lookups = client.joined_members.await_count
    message = nio.Event.parse_event(
        {
            "type": "m.room.message",
            "event_id": "$message",
            "sender": PEER,
            "origin_server_ts": 2,
            "content": {"msgtype": "m.text", "body": "Hello"},
        },
    )

    observe_sync_room_changes(client, ROOM, state=[state], timeline=[message])
    invalidate_membership_lookups([SyncRecord(RecordKind.STATE, ROOM, state.source)], account_id=ACCOUNT)

    assert evidence is not None
    assert evidence()
    assert room_membership_is_complete(room)
    assert await ensure_room_membership_synced(client, room, sender_id=PEER)
    assert client.joined_members.await_count == lookups


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [RecordKind.STATE, RecordKind.TIMELINE])
async def test_a_same_name_member_revision_keeps_only_the_roster(kind: RecordKind) -> None:
    """A cheap roster reuse is not proof that the exact membership state still holds."""
    room, client = await _looked_up_room()
    client.user_id = ACCOUNT
    client.rooms = {ROOM: room}
    known = nio.Event.parse_event(_member_state("$before"))
    observe_sync_room_changes(client, ROOM, state=[known], timeline=[])
    evidence = capture_room_dispatch_evidence(client, ROOM)
    lookups = client.joined_members.await_count

    revision = nio.Event.parse_event(_member_state("$after", avatar="mxc://example.org/new"))
    if kind is RecordKind.STATE:
        observe_sync_room_changes(client, ROOM, state=[revision], timeline=[])
    else:
        observe_sync_room_changes(client, ROOM, state=[], timeline=[revision])

    assert evidence is not None
    assert not evidence()
    assert await ensure_room_membership_synced(client, room, sender_id=PEER)
    assert client.joined_members.await_count == lookups


@pytest.mark.parametrize("mutation", ["timeline", "changed-content", "redacted", "invalid-key", "durable-only"])
def test_only_a_known_parsed_join_can_repeat(mutation: str) -> None:
    """Event IDs, state keys and content must match parsed required state, not a durable replay or timeline."""
    room = nio.MatrixRoom(ROOM, ACCOUNT)
    client = AsyncMock(spec=nio.AsyncClient, user_id=ACCOUNT, rooms={ROOM: room})
    raw = _member_state("$before", avatar="mxc://example.org/avatar")
    member = nio.Event.parse_event(raw)
    if mutation == "durable-only":
        capture_room_dispatch_evidence(client, ROOM)
        invalidate_membership_lookups([SyncRecord(RecordKind.STATE, ROOM, raw)], account_id=ACCOUNT)
    elif mutation == "invalid-key":
        member = nio.Event.parse_event({**raw, "state_key": "@peer:not a server"})
        observe_sync_room_changes(client, ROOM, state=[member], timeline=[])
    else:
        observe_sync_room_changes(client, ROOM, state=[member], timeline=[])
    evidence = capture_room_dispatch_evidence(client, ROOM)

    if mutation == "changed-content":
        member = nio.Event.parse_event(_member_state("$before"))
    if mutation == "redacted":
        member = nio.Event.parse_event({**raw, "unsigned": {"redacted_because": _stop_redaction("$before")}})
    if mutation == "timeline":
        observe_sync_room_changes(client, ROOM, state=[], timeline=[member])
    else:
        observe_sync_room_changes(client, ROOM, state=[member], timeline=[])
    assert evidence is not None
    assert not evidence()


@pytest.mark.parametrize("boundary", ["parsed-gap", "durable-gap", "redaction", "replacement"])
def test_a_room_boundary_forgets_exact_member_state(boundary: str) -> None:
    """A previously seen state ID isn't evidence across a redaction, gap, or replacement room."""
    room = nio.MatrixRoom(ROOM, ACCOUNT)
    client = AsyncMock(spec=nio.AsyncClient, user_id=ACCOUNT, rooms={ROOM: room})
    state = nio.Event.parse_event(_member_state("$before"))
    observe_sync_room_changes(client, ROOM, state=[state], timeline=[])
    evidence = capture_room_dispatch_evidence(client, ROOM)

    if boundary == "parsed-gap":
        invalidate_room_dispatch_evidence(client, ROOM)
    elif boundary == "durable-gap":
        invalidate_membership_lookups([SyncRecord(RecordKind.LOSS, ROOM, {})], account_id=ACCOUNT)
    elif boundary == "redaction":
        observe_sync_room_changes(client, ROOM, state=[], timeline=[nio.Event.parse_event(_stop_redaction("$before"))])
    else:
        client.rooms[ROOM] = nio.MatrixRoom(ROOM, ACCOUNT)
    assert evidence is not None
    assert not evidence()

    evidence = capture_room_dispatch_evidence(client, ROOM)
    observe_sync_room_changes(client, ROOM, state=[state], timeline=[])
    assert evidence is not None
    assert not evidence()


@pytest.mark.asyncio
async def test_the_projection_learning_a_known_member_keeps_the_lookup() -> None:
    """Nio adding a member the lookup already holds, as a lazily loaded sender, needs no new lookup."""
    room, client = await _looked_up_room()

    room.add_member(PEER, "Peer", None)

    assert await ensure_room_membership_synced(client, room, sender_id=PEER)
    assert client.joined_members.await_count == 1
    assert cached_joined_member_ids(room) == {ACCOUNT, PEER}


@pytest.mark.asyncio
async def test_a_member_event_with_a_new_display_name_drops_the_lookup() -> None:
    """A changed display name is new information, so mentions are resolved from a fresh lookup."""
    room, client = await _looked_up_room()

    invalidate_membership_lookups([_member_record(PEER, "join", "Renamed")], account_id=ACCOUNT)

    assert not room_membership_is_complete(room)
    assert await ensure_room_membership_synced(client, room, sender_id=PEER)
    assert client.joined_members.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "records",
    [
        pytest.param(
            [_member_record(PEER, "join", "Peer"), _member_record("@other:example.org", "leave", None)],
            id="repeat-then-leave",
        ),
        pytest.param(
            [_member_record("@other:example.org", "leave", None), _member_record(PEER, "join", "Peer")],
            id="leave-then-repeat",
        ),
        pytest.param([_member_record("@stranger:example.org", "join", "Stranger")], id="unknown-member"),
        pytest.param([_member_record("@stranger:example.org", "knock", None)], id="knock"),
        pytest.param(
            [SyncRecord(RecordKind.TIMELINE, ROOM, {"type": "org.example.policy", "state_key": "", "content": {}})],
            id="plugin-policy-state-in-timeline",
        ),
        pytest.param(
            [_member_record(PEER, "join", "Peer"), SyncRecord(RecordKind.LOSS, ROOM, {})],
            id="repeat-and-gap",
        ),
        pytest.param(
            [SyncRecord(RecordKind.STATE, ROOM, {"type": "m.room.member", "state_key": PEER, "content": "join"})],
            id="malformed-content",
        ),
        pytest.param(
            [SyncRecord(RecordKind.STATE, ROOM, {"type": "m.room.member", "state_key": [PEER], "content": {}})],
            id="malformed-state-key",
        ),
    ],
)
async def test_a_batch_that_is_not_only_repeats_drops_the_lookup(records: list[SyncRecord]) -> None:
    """One real change, or a record that cannot be read, anywhere in a batch drops the whole room's lookup."""
    room, client = await _looked_up_room()
    client.user_id = ACCOUNT
    client.rooms = {ROOM: room}
    evidence = capture_room_dispatch_evidence(client, ROOM)

    invalidate_membership_lookups(records, account_id=ACCOUNT)

    assert evidence is not None
    assert not evidence()
    assert not room_membership_is_complete(room)


@pytest.mark.asyncio
async def test_an_empty_display_name_still_counts_as_a_repeat() -> None:
    """The lookup leaves out empty names, so a member event carrying an empty name restates no name."""
    room = nio.MatrixRoom(ROOM, ACCOUNT)
    room.add_member(ACCOUNT, "Bot", None)
    client = AsyncMock(spec=nio.AsyncClient)
    client.joined_members.return_value = nio.JoinedMembersResponse(
        [nio.RoomMember(ACCOUNT, "Bot", None), nio.RoomMember(PEER, "", None)],
        ROOM,
    )
    assert await ensure_room_membership_synced(client, room, sender_id=PEER)

    invalidate_membership_lookups([_member_record(PEER, "join", "")], account_id=ACCOUNT)
    room.add_member(PEER, "", None)

    assert await ensure_room_membership_synced(client, room, sender_id=PEER)
    assert client.joined_members.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [RecordKind.STATE, RecordKind.TIMELINE])
async def test_membership_record_invalidates_peer_absent_from_projection(tmp_path: Path, kind: RecordKind) -> None:
    """A partial projection may never have held the departed member being invalidated."""
    room = nio.MatrixRoom(ROOM, ACCOUNT)
    room.add_member(ACCOUNT, "Bot", None)
    client = AsyncMock(spec=nio.AsyncClient)
    client.joined_members.side_effect = [
        nio.JoinedMembersResponse([nio.RoomMember(ACCOUNT, "Bot", None), nio.RoomMember(PEER, "Peer", None)], ROOM),
        nio.JoinedMembersResponse([nio.RoomMember(ACCOUNT, "Bot", None)], ROOM),
    ]
    assert await ensure_room_membership_synced(client, room, sender_id=PEER)
    store = EventJournalStore.open_sqlite(tmp_path / "journal.db")
    stream = uuid4()
    principal = await principal_for(store, stream)
    record = SyncRecord(
        kind,
        ROOM,
        {
            "type": "m.room.member",
            "state_key": PEER,
            "sender": PEER,
            "event_id": "$leave",
            "origin_server_ts": 1,
            "content": {"membership": "leave"},
        },
        provenance=nio.TimelineEventProvenance.LIVE,
    )
    try:
        await _consume_one_ingestion_batch(Session(SyncBatch(stream, 1, (record,))), principal, account_id=ACCOUNT)
        assert await ensure_room_membership_synced(client, room, sender_id=PEER)
        assert cached_joined_member_ids(room) == {ACCOUNT}
        assert set(room.users) == {ACCOUNT}
        assert not room.members_synced
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_lookup_cannot_install_over_a_changed_projection() -> None:
    """A membership transition during HTTP lookup discards that answer, and the room is read again."""
    room = nio.MatrixRoom(ROOM, ACCOUNT)
    room.add_member(ACCOUNT, "Bot", None)
    client = AsyncMock(spec=nio.AsyncClient)
    answers = [
        nio.JoinedMembersResponse([nio.RoomMember(PEER, "Peer", None)], ROOM),
        nio.JoinedMembersResponse(
            [nio.RoomMember(ACCOUNT, "Bot", None), nio.RoomMember("@new:example.org", "New", None)],
            ROOM,
        ),
    ]

    async def joined_members(_room_id: str) -> nio.JoinedMembersResponse:
        room.add_member("@new:example.org", "New", None)
        return answers.pop(0)

    client.joined_members.side_effect = joined_members
    assert await ensure_room_membership_synced(client, room, sender_id=PEER)
    assert cached_joined_member_ids(room) == {ACCOUNT, "@new:example.org"}
    assert client.joined_members.await_count == 2
    assert not room.members_synced


@pytest.mark.asyncio
async def test_inflight_lookup_is_rejected_after_membership_invalidation() -> None:
    """A leave for a member absent from nio's projection invalidates an awaited lookup, which reads again."""
    room = nio.MatrixRoom(ROOM, ACCOUNT)
    room.add_member(ACCOUNT, "Bot", None)
    client = AsyncMock(spec=nio.AsyncClient)
    started = asyncio.Event()
    release = asyncio.Event()
    answers = [
        nio.JoinedMembersResponse([nio.RoomMember(PEER, "Peer", None)], ROOM),
        nio.JoinedMembersResponse([nio.RoomMember(ACCOUNT, "Bot", None)], ROOM),
    ]

    async def joined_members(_room_id: str) -> nio.JoinedMembersResponse:
        started.set()
        await release.wait()
        return answers.pop(0)

    client.joined_members.side_effect = joined_members
    lookup = asyncio.create_task(ensure_room_membership_synced(client, room, sender_id=PEER))
    await started.wait()
    invalidate_membership_lookups(
        [
            SyncRecord(
                RecordKind.STATE,
                ROOM,
                {"type": "m.room.member", "state_key": PEER, "content": {"membership": "leave"}},
            ),
        ],
        account_id=ACCOUNT,
    )
    release.set()
    assert await lookup
    assert cached_joined_member_ids(room) == {ACCOUNT}
    assert room_membership_is_complete(room)
    assert client.joined_members.await_count == 2


@pytest.mark.asyncio
async def test_snapshots_are_scoped_to_account_and_room_lifetime() -> None:
    """A transition for one account cannot clear another's lookup or populate a replacement room."""
    room = nio.MatrixRoom(ROOM, ACCOUNT)
    other_room = nio.MatrixRoom(ROOM, "@other:example.org")
    client = AsyncMock(spec=nio.AsyncClient)
    client.joined_members.return_value = nio.JoinedMembersResponse([nio.RoomMember(PEER, "Peer", None)], ROOM)
    assert await ensure_room_membership_synced(client, room, sender_id=PEER)
    assert await ensure_room_membership_synced(client, other_room, sender_id=PEER)
    invalidate_membership_lookups([SyncRecord(RecordKind.LOSS, ROOM, {})], account_id=ACCOUNT)
    assert not room_membership_is_complete(room)
    assert room_membership_is_complete(other_room)
    assert cached_joined_member_ids(other_room) == {PEER}
    replacement = nio.MatrixRoom(ROOM, other_room.own_user_id)
    assert not room_membership_is_complete(replacement)
    assert not cached_joined_member_ids(replacement)


@pytest.mark.asyncio
async def test_queued_lookup_uses_the_fresh_members_an_invalidated_lookup_read_again() -> None:
    """An invalidated lookup reads fresh members again, and a turn waiting behind it uses them without a read."""
    room = nio.MatrixRoom(ROOM, ACCOUNT)
    room.add_member(ACCOUNT, "Bot", None)
    client = AsyncMock(spec=nio.AsyncClient)
    started = asyncio.Event()
    release = asyncio.Event()

    async def joined_members(_room_id: str) -> nio.JoinedMembersResponse:
        started.set()
        await release.wait()
        return nio.JoinedMembersResponse([nio.RoomMember(PEER, "Peer", None)], ROOM)

    client.joined_members.side_effect = joined_members
    first = asyncio.create_task(ensure_room_membership_synced(client, room, sender_id=PEER))
    await started.wait()
    second = asyncio.create_task(ensure_room_membership_synced(client, room, sender_id=PEER))
    await asyncio.sleep(0)
    invalidate_membership_lookups([SyncRecord(RecordKind.LOSS, ROOM, {})], account_id=ACCOUNT)
    release.set()
    assert await asyncio.gather(first, second) == [True, True]
    assert client.joined_members.await_count == 2
    assert cached_joined_member_ids(room) == {PEER}
