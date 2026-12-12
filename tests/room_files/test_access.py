"""The raw Matrix snapshot must prove plaintext and the live actor's authority."""

from __future__ import annotations

import nio
import pytest

from mindroom.matrix.client_session import _RoomStateResponse
from mindroom.room_files.access import authorize_room_access, require_purge_permission
from mindroom.room_files.models import RoomAccessForbiddenError, RoomAccessUnavailableError, RoomEncryptedError
from tests.room_files.support import ALICE, BOB, BOT, OTHER_ROOM, ROOM, event, plaintext

_MEMBERS = {ALICE: "Alice", BOB: "Bob"}


@pytest.mark.parametrize(
    "response",
    [
        object(),
        nio.RoomGetStateResponse([], ROOM),
        plaintext(OTHER_ROOM),
        nio.RoomGetStateResponse([event("m.room.name", {})], ROOM),
    ],
    ids=["not-success", "empty", "wrong-room", "no-create"],
)
def test_no_access_without_complete_state(response: object) -> None:
    """An unavailable read is never proof of plaintext."""
    with pytest.raises(RoomAccessUnavailableError) as exc:
        authorize_room_access(ROOM, ALICE, _MEMBERS, response)
    assert exc.value.code == "encryption_state_unavailable"


@pytest.mark.parametrize(
    "event_type",
    ["m.room.create", "m.room.power_levels", "m.room.member", "m.room.encryption", None],
)
def test_wire_decoder_drops_fail_closed(event_type: str | None) -> None:
    """The client drops malformed events; the resulting partial state must not be trusted."""
    malformed = {"type": event_type}
    state = _RoomStateResponse.from_dict([event("m.room.create", {}), malformed], ROOM)
    with pytest.raises(RoomAccessUnavailableError, match="encryption state"):
        authorize_room_access(ROOM, ALICE, _MEMBERS, state)


def test_unrelated_dropped_event_does_not_disable_files() -> None:
    """A dropped event with a known unrelated type cannot affect the access decision."""
    state = _RoomStateResponse.from_dict([event("m.room.create", {}), {"type": "m.room.topic"}], ROOM)
    assert authorize_room_access(ROOM, ALICE, _MEMBERS, state).may_write


@pytest.mark.parametrize("event_type", ["m.room.create", "m.room.power_levels"])
def test_duplicate_auth_key_never_last_wins(event_type: str) -> None:
    """Duplicates make the authorization state ambiguous, even if the contents agree."""
    events = [] if event_type == "m.room.create" else [event("m.room.create", {})]
    events += [event(event_type, {}), event(event_type, {})]
    state = _RoomStateResponse.from_dict(events, ROOM)
    with pytest.raises(RoomAccessUnavailableError):
        authorize_room_access(ROOM, ALICE, _MEMBERS, state)


@pytest.mark.parametrize("duplicate_type", ["m.room.encryption", "m.room.power_levels"])
def test_encryption_takes_precedence_over_duplicate_auth_keys(duplicate_type: str) -> None:
    """A positive encryption event disables files even when the authorization state is ambiguous."""
    events = [event("m.room.create", {}), event(duplicate_type, {}), event(duplicate_type, {})]
    if duplicate_type != "m.room.encryption":
        events.append(event("m.room.encryption", {}))
    state = _RoomStateResponse.from_dict(events, ROOM)
    with pytest.raises(RoomEncryptedError) as exc:
        authorize_room_access(ROOM, ALICE, _MEMBERS, state)
    assert (exc.value.status_code, exc.value.code, exc.value.extra) == (403, "encrypted_room", {"enabled": False})


@pytest.mark.parametrize(("key", "content"), [("", {}), ("unexpected", {}), ("unexpected", None)])
def test_encryption_presence_never_needs_a_valid_algorithm(key: str, content: object) -> None:
    """Any observed encryption event disables native room files."""
    state = nio.RoomGetStateResponse([event("m.room.create", {}), event("m.room.encryption", content, key)], ROOM)
    with pytest.raises(RoomEncryptedError) as exc:
        authorize_room_access(ROOM, ALICE, _MEMBERS, state)
    assert (exc.value.code, exc.value.extra) == ("encrypted_room", {"enabled": False})


@pytest.mark.parametrize("bad", [None, {"type": "m.room.member", "state_key": "", "content": []}, {"type": 42}])
def test_malformed_retained_event_is_not_ignored(bad: object) -> None:
    """Defend even when the client hands us unsanitized retained events."""
    with pytest.raises(RoomAccessUnavailableError):
        authorize_room_access(ROOM, ALICE, _MEMBERS, nio.RoomGetStateResponse([event("m.room.create", {}), bad], ROOM))


def test_write_uses_message_power_and_membership_not_bot_power() -> None:
    """Moderation and posting are independent; a bot's power is irrelevant to the actor."""
    state = plaintext(power={"users": {ALICE: 50, BOT: 100}, "events_default": 0, "events": {"m.room.message": 51}})
    alice = authorize_room_access(ROOM, ALICE, _MEMBERS, state)
    assert alice.is_moderator
    assert not alice.may_write
    with pytest.raises(RoomAccessForbiddenError) as denied:
        authorize_room_access(ROOM, ALICE, _MEMBERS, state, require_write=True)
    assert denied.value.code == "write_forbidden"
    with pytest.raises(RoomAccessForbiddenError) as unjoined:
        authorize_room_access(ROOM, BOT, _MEMBERS, state)
    assert unjoined.value.code == "not_joined"
    require_purge_permission(alice, [BOB])
    bob = authorize_room_access(ROOM, BOB, _MEMBERS, state)
    require_purge_permission(bob, [BOB, BOB])
    for creators in ([], [BOB, ALICE]):
        with pytest.raises(RoomAccessForbiddenError) as purge:
            require_purge_permission(bob, creators)
        assert purge.value.code == "purge_forbidden"


def test_only_canonical_room_v12_create_event_grants_creator_power() -> None:
    """Room v12's additional creators moderate, but a stray create state key cannot confer power."""
    state = _RoomStateResponse.from_dict(
        [
            event("m.room.create", {"room_version": "12"}, "stray", sender=BOT),
            event("m.room.create", {"room_version": "12", "additional_creators": [BOB]}),
            event("m.room.power_levels", {"events_default": 100}),
        ],
        ROOM,
    )
    members = dict.fromkeys([ALICE, BOB, BOT])
    for creator in (ALICE, BOB):
        assert authorize_room_access(ROOM, creator, members, state, require_write=True).is_moderator
    bot = authorize_room_access(ROOM, BOT, members, state)
    assert not bot.may_write
    assert not bot.is_moderator
