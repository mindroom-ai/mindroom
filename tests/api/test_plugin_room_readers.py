"""Plugin routes read a room's members' names, its power levels, and whether it is a direct message.

Each read happens only once the caller is found joined to the room, through a running bot in the room, the router
first, and answers 503 rather than a guess when Matrix cannot answer.
"""

from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, Annotated
from unittest.mock import AsyncMock, call
from urllib.parse import quote
from uuid import uuid4

import nio
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from nio.durable import open_durable_sync

from mindroom import plugin_http
from mindroom.api import config_lifecycle, room_reads
from mindroom.api.app_state import ensure_app_state
from mindroom.api.client_sessions import client_session_store
from mindroom.api.main import initialize_api_app
from mindroom.config.main import Config
from mindroom.matrix import rooms
from mindroom.matrix.client_session import _RoomStateResponse
from mindroom.matrix.joined_members import read_joined_room
from mindroom.matrix.rooms import is_dm_room
from mindroom.orchestration.plugin_http_runtime import bind_room_members, unbind_room_members
from mindroom.plugin_http import (
    ClientUser,
    RoomPower,
    RoomReader,
    client_rooms,
    require_room_member,
    require_room_reader,
    runtime_room_reader,
)
from tests.api.conftest import publish_api_config
from tests.runtime_fakes import bind_test_embedded_runtime
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.test_olm_to_device import olm_transport

if TYPE_CHECKING:
    from collections.abc import Awaitable
    from pathlib import Path

    from mindroom.constants import RuntimePaths

ROOM = "!room:example.org"
OTHER_ROOM = "!other:example.org"
THIRD_ROOM = "!third:example.org"
ALICE = "@alice:example.org"
BOB = "@bob:example.org"
CAROL = "@carol:example.org"
ROUTER = "@mindroom_router:example.org"


@pytest.fixture(autouse=True)
def _fresh_dm_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Core's direct-message rule caches its answers per bot and room; each test starts without them."""
    monkeypatch.setattr(rooms, "_DM_ROOM_CACHE", {})
    monkeypatch.setattr(rooms, "_DIRECT_ROOMS_CACHE", {})


def _joined(room_id: str, names: dict[str, str | None]) -> nio.JoinedMembersResponse:
    """A joined-members answer listing each user with the display name they have in the room."""
    return nio.JoinedMembersResponse(
        members=[nio.RoomMember(user_id, name, None) for user_id, name in names.items()],
        room_id=room_id,
    )


def _state(
    *,
    power_levels: dict[str, object] | None = None,
    room_version: str = "10",
    additional_creators: tuple[str, ...] = (),
    encrypted: bool = False,
    members: dict[str, dict[str, object]] | None = None,
) -> nio.RoomGetStateResponse:
    """A full state read of a room Alice created that anyone may join and whose history is world readable."""
    create: dict[str, object] = {"room_version": room_version}
    if additional_creators:
        create["additional_creators"] = list(additional_creators)
    events: list[dict[str, object]] = [
        {"type": "m.room.create", "state_key": "", "sender": ALICE, "content": create},
        {"type": "m.room.join_rules", "state_key": "", "sender": ALICE, "content": {"join_rule": "public"}},
        {
            "type": "m.room.history_visibility",
            "state_key": "",
            "sender": ALICE,
            "content": {"history_visibility": "world_readable"},
        },
        {
            "type": "m.room.power_levels",
            "state_key": "",
            "sender": ALICE,
            "content": power_levels if power_levels is not None else {"users": {ALICE: 100}},
        },
    ]
    for user_id, content in (members if members is not None else {ROUTER: {"membership": "join"}}).items():
        events.append({"type": "m.room.member", "state_key": user_id, "sender": user_id, "content": content})
    if encrypted:
        events.append(
            {
                "type": "m.room.encryption",
                "state_key": "",
                "sender": ALICE,
                "content": {"algorithm": "m.megolm.v1.aes-sha2"},
            },
        )
    return nio.RoomGetStateResponse(
        [event | {"event_id": f"${i}", "origin_server_ts": i} for i, event in enumerate(events)],
        ROOM,
    )


def _filtered_state(state: nio.RoomGetStateResponse, dropped: dict[str, object]) -> nio.RoomGetStateResponse:
    response = _RoomStateResponse.from_dict([*state.events, dropped], ROOM)
    assert isinstance(response, nio.RoomGetStateResponse)
    return response


def _client(
    names: dict[str, str | None] | None = None,
    *,
    state: nio.RoomGetStateResponse | None = None,
    joined_rooms: tuple[str, ...] = (ROOM,),
) -> SimpleNamespace:
    """The router's Matrix client, joined to ``joined_rooms``, which answers ``names`` as the members of ``ROOM``."""
    return SimpleNamespace(
        user_id=ROUTER,
        rooms={room_id: nio.MatrixRoom(room_id, ROUTER) for room_id in joined_rooms},
        joined_members=AsyncMock(return_value=_joined(ROOM, names if names is not None else {ALICE: "Alice"})),
        room_get_state=AsyncMock(return_value=state or _state()),
        room_get_state_event=AsyncMock(),
        list_direct_rooms=AsyncMock(return_value=nio.DirectRoomsErrorResponse("No direct rooms", "M_NOT_FOUND")),
    )


def _bound(client: SimpleNamespace | nio.AsyncClient) -> FastAPI:
    """An app whose room readers ask only a running router bot with ``client``."""
    app = FastAPI()
    bind_room_members(app, {"router": SimpleNamespace(client=client, running=True, config=Config())})  # type: ignore[dict-item]
    return app


def _embedded_app(client: SimpleNamespace, paths: RuntimePaths, config: Config | None = None) -> FastAPI:
    """Register an embedded app, with the fake Matrix client serving its real room reads."""
    app = _bound(client)
    initialize_api_app(app, paths)
    bind_test_embedded_runtime(app)
    if config is not None:
        publish_api_config(app, config)
    return app


def _request(app: FastAPI, user_id: str = ALICE) -> Request:
    """A request signed in with a client session of ``user_id``."""
    token = client_session_store(app).create(user_id).token
    return Request({"type": "http", "app": app, "headers": [(b"authorization", f"Bearer {token}".encode())]})


async def _reader(client: SimpleNamespace, user_id: str = ALICE) -> RoomReader:
    return await require_room_reader(_request(_bound(client), user_id), ROOM)


async def _answer(read: Awaitable[object]) -> tuple[int, object]:
    """The status and detail a read answers: 200 and None when it returns, else its HTTP error's."""
    try:
        async with asyncio.timeout(5):
            await read
    except HTTPException as error:
        return error.status_code, error.detail
    return 200, None


async def _never_answers(*_args: object) -> None:
    await asyncio.Event().wait()


@pytest.mark.asyncio
@pytest.mark.parametrize("same_config", [True, False], ids=["same-instance", "equivalent-config"])
async def test_runtime_reader_reads_fresh_members_without_a_session(tmp_path: Path, same_config: bool) -> None:
    """Both forms of matching config open a working reader without request auth and with live membership."""
    paths = test_runtime_paths(tmp_path)
    config = Config()
    expected = config if same_config else Config()
    client = _client({ALICE: "Alice", BOB: "Bob"})
    app = _embedded_app(client, paths, config)
    user = ClientUser(ALICE)

    reader = await runtime_room_reader(paths, user, ROOM, expected_config=expected)
    assert reader.user is user
    assert dict(reader.members) == {ALICE: "Alice", BOB: "Bob"}
    assert (await reader.power()).is_admin(ALICE)
    assert await reader.agents() == []
    assert (await _answer(reader.agent(ROUTER)))[0] == 403

    client.joined_members.return_value = _joined(ROOM, {ALICE: "Alice in Wonderland"})
    fresh = await runtime_room_reader(paths, user, ROOM, expected_config=expected)
    assert dict(fresh.members) == {ALICE: "Alice in Wonderland"}
    assert client.joined_members.await_args_list == [call(ROOM), call(ROOM)]
    unbind_room_members(app)


@pytest.mark.asyncio
async def test_runtime_reader_refuses_missing_or_ambiguous_apps(tmp_path: Path) -> None:
    """Do not ask Matrix when the runtime has no registered room API or more than one."""
    paths = test_runtime_paths(tmp_path)
    config = Config()
    user = ClientUser(ALICE)
    unavailable = (503, "Room membership is unavailable.")
    assert await _answer(runtime_room_reader(paths, user, ROOM, expected_config=config)) == unavailable

    client = _client()
    apps = [_embedded_app(client, paths, config) for _ in range(2)]
    assert await _answer(runtime_room_reader(paths, user, ROOM, expected_config=config)) == unavailable
    client.joined_members.assert_not_awaited()
    for app in apps:
        unbind_room_members(app)


@pytest.mark.asyncio
@pytest.mark.parametrize("drift", ["unloaded", "timezone", "plugin", "approval"])
async def test_runtime_reader_refuses_unavailable_or_changed_config(tmp_path: Path, drift: str) -> None:
    """A publication mismatch fails before membership, even if Python considers the serialized values equal."""
    paths = test_runtime_paths(tmp_path)
    expected = Config.model_validate(
        {
            "plugins": [{"path": "plugins/demo", "settings": {"flag": True}}],
            "tool_approval": {"rules": [{"match": "demo", "action": "require_approval", "arguments": {"flag": True}}]},
        },
    )
    live = expected.model_copy(deep=True)
    if drift == "timezone":
        live.timezone = "Europe/Paris"
    elif drift == "plugin":
        live.plugins[0].settings["flag"] = 1
    elif drift == "approval":
        assert live.tool_approval.rules[0].arguments is not None
        live.tool_approval.rules[0].arguments["flag"] = 1

    client = _client()
    app = _embedded_app(client, paths, None if drift == "unloaded" else live)
    assert await _answer(runtime_room_reader(paths, ClientUser(ALICE), ROOM, expected_config=expected)) == (
        503,
        "Room membership is unavailable.",
    )
    client.joined_members.assert_not_awaited()
    unbind_room_members(app)


@pytest.mark.asyncio
async def test_runtime_reader_refuses_a_runtime_move_before_snapshot_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even the same config cannot authorize a room read after the app moves to another runtime."""
    paths = test_runtime_paths(tmp_path)
    other_paths = test_runtime_paths(tmp_path / "other")
    config = Config()
    client = _client()
    app = _embedded_app(client, paths, config)

    def discover_then_move(runtime_paths: RuntimePaths) -> FastAPI:
        matched = config_lifecycle.embedded_room_api_app(runtime_paths)
        assert matched is app
        assert config_lifecycle.publish_runtime_paths(config_lifecycle.require_api_state(app), other_paths)
        publish_api_config(app, config)
        return matched

    monkeypatch.setattr(plugin_http, "embedded_room_api_app", discover_then_move)
    assert await _answer(runtime_room_reader(paths, ClientUser(ALICE), ROOM, expected_config=config)) == (
        503,
        "Room membership is unavailable.",
    )
    client.joined_members.assert_not_awaited()
    unbind_room_members(app)


@pytest.mark.asyncio
async def test_runtime_reader_keeps_the_live_membership_errors(tmp_path: Path) -> None:
    """A known non-member gets 403, not the 503 that an unavailable membership lookup gets."""
    paths = test_runtime_paths(tmp_path)
    config = Config()
    client = _client()
    app = _embedded_app(client, paths, config)
    user = ClientUser(BOB)
    assert await _answer(runtime_room_reader(paths, user, ROOM, expected_config=config)) == (
        403,
        "Not a member of this room.",
    )
    client.joined_members.return_value = nio.JoinedMembersError("M_UNKNOWN", "Unavailable")
    assert await _answer(runtime_room_reader(paths, user, ROOM, expected_config=config)) == (
        503,
        "Room membership lookup failed; try again.",
    )
    unbind_room_members(app)


@pytest.mark.asyncio
@pytest.mark.parametrize("user_id", [CAROL, BOB, "@left:example.org"])
async def test_only_joined_users_get_a_reader_and_nothing_else_is_read_first(user_id: str) -> None:
    """A user who never joined, is only invited, or left gets 403, though anyone may join and read the history.

    Nothing of the room but its joined members is read for them.
    """
    state = _state(
        members={
            ALICE: {"membership": "join"},
            BOB: {"membership": "invite"},
            "@left:example.org": {"membership": "leave"},
        },
    )
    client = _client({ALICE: "Alice"}, state=state)
    assert await _answer(_reader(client, user_id)) == (403, "Not a member of this room.")
    client.joined_members.assert_awaited_once_with(ROOM)
    client.room_get_state.assert_not_awaited()
    client.room_get_state_event.assert_not_awaited()
    client.list_direct_rooms.assert_not_awaited()


@pytest.mark.asyncio
async def test_no_session_401_before_any_read() -> None:
    """Without a client session the answer is 401, and no bot is asked anything about the room."""
    client = _client()
    no_session = Request({"type": "http", "app": _bound(client), "headers": []})
    assert (await _answer(require_room_reader(no_session, ROOM)))[0] == 401
    client.joined_members.assert_not_awaited()


@pytest.mark.asyncio
async def test_unbound_503() -> None:
    """Served without MindRoom's bots, a reader answers 503 like the membership check, and so does `client_rooms`."""
    only_membership = FastAPI()

    async def room_members(_room_id: str) -> dict[str, str | None]:
        return {ALICE: None}

    ensure_app_state(only_membership).room_members = room_members
    unbound = (
        require_room_reader(_request(FastAPI()), ROOM),
        client_rooms(_request(FastAPI()), [ROOM]),
        require_room_reader(_request(only_membership), ROOM),
    )
    for read in unbound:
        assert await _answer(read) == (503, "Room membership is unavailable.")


@pytest.mark.asyncio
async def test_members_are_room_display_names_from_the_call_that_proved_membership() -> None:
    """Each joined user maps to their display name in the room, None without one, read by the one membership call."""
    client = _client({ALICE: "Alice in Wonderland", BOB: None, CAROL: ""})
    reader = await _reader(client)
    assert reader.user == ClientUser(ALICE)
    assert dict(reader.members) == {ALICE: "Alice in Wonderland", BOB: None, CAROL: None}
    with pytest.raises(TypeError):
        reader.members[BOB] = "Bobby"  # type: ignore[index]
    client.joined_members.assert_awaited_once_with(ROOM)


@pytest.mark.asyncio
async def test_concurrent_readers_share_the_membership_call() -> None:
    """Readers asked for at once share one membership call, each answered for their own user."""
    client = _client({ALICE: "Alice", BOB: "Bob"})
    app = _bound(client)
    users = (ALICE, BOB, CAROL)
    asked = [asyncio.create_task(_answer(require_room_reader(_request(app, user_id), ROOM))) for user_id in users]
    assert [status for status, _ in await asyncio.gather(*asked)] == [200, 200, 403]
    client.joined_members.assert_awaited_once_with(ROOM)


@pytest.mark.asyncio
async def test_power_reads_levels_admins_and_creators() -> None:
    """A listed level, `users_default` for anyone unlisted, and admin power from level 100."""
    client = _client(state=_state(power_levels={"users": {ALICE: 100, BOB: 50}, "users_default": 10}))
    power = await (await _reader(client)).power()
    assert (power.level(ALICE), power.level(BOB), power.level(CAROL)) == (100, 50, 10)
    assert (power.is_admin(ALICE), power.is_admin(BOB)) == (True, False)
    assert power.creators == frozenset()


@pytest.mark.asyncio
async def test_power_reader_narrows_state_but_plugin_source_reader_keeps_full_state() -> None:
    """The power reader cannot limit the separate state read handed to registered sources."""
    plug_event = {"type": "com.example.source", "state_key": "", "content": {"enabled": True}}
    state = _state()
    state.events.append(plug_event)
    client = _client(state=state)

    class FilteredClient(SimpleNamespace):
        async def room_get_filtered_state(self, room_id: str, event_types: tuple[str, ...]) -> nio.RoomGetStateResponse:
            assert event_types == ("m.room.create", "m.room.power_levels", "m.room.encryption")
            return nio.RoomGetStateResponse([event for event in state.events if event["type"] in event_types], room_id)

    app = _bound(FilteredClient(**vars(client)))
    reader = await require_room_reader(_request(app), ROOM)
    assert (await reader.power()).is_admin(ALICE)
    client.room_get_state.assert_not_awaited()
    source_reader = ensure_app_state(app).room_state
    assert source_reader is not None
    snapshot = await source_reader(ROOM)
    assert snapshot.fetched_types is None
    assert snapshot.events["com.example.source", ""] == {"enabled": True}
    client.room_get_state.assert_awaited_once_with(ROOM)


@pytest.mark.asyncio
@pytest.mark.parametrize("room_version", ["12", "org.matrix.hydra.11"])
async def test_power_gives_version_12_creators_unlimited_power(room_version: str) -> None:
    """In a version 12 room the creator and each additional creator, never listed in `users`, hold unlimited power."""
    state = _state(power_levels={"users": {BOB: 50}}, room_version=room_version, additional_creators=(CAROL,))
    power = await (await _reader(_client(state=state))).power()
    assert (power.level(ALICE), power.level(CAROL), power.level(BOB)) == (math.inf, math.inf, 50)
    assert (power.is_admin(ALICE), power.is_admin(CAROL), power.is_admin(BOB)) == (True, True, False)
    assert power.creators == frozenset({ALICE, CAROL})


@pytest.mark.asyncio
async def test_may_send_uses_the_events_level_then_events_default() -> None:
    """A type listed in `events` needs its own level, any other type `events_default`, and 0 without either."""
    levels = {"users": {ALICE: 100, BOB: 50}, "events": {"m.room.message": 50}, "events_default": 75}
    power = await (await _reader(_client(state=_state(power_levels=levels)))).power()
    assert (power.may_send(BOB, "m.room.message"), power.may_send(CAROL, "m.room.message")) == (True, False)
    assert (power.may_send(BOB, "m.reaction"), power.may_send(ALICE, "m.reaction")) == (False, True)
    open_room = RoomPower({"users": {}}, frozenset(), encrypted=False)
    assert open_room.may_send(CAROL, "m.room.message")


@pytest.mark.parametrize(
    ("levels", "encrypted", "allowed_at_50"),
    [
        ({"events": {"m.room.message": "50"}}, False, True),
        ({"events_default": " 50 "}, False, True),
        ({"events": {"m.room.message": True}, "events_default": 0}, False, False),
        ({"events": {"m.room.message": 0, "m.room.encrypted": None}}, True, False),
        ({"events": {"m.room.message": "fifty", "m.room.encrypted": 0}}, True, False),
    ],
)
def test_may_send_honors_legacy_levels_and_denies_malformed_levels(
    levels: dict[str, object],
    encrypted: bool,
    allowed_at_50: bool,
) -> None:
    """A malformed threshold denies sending even when every other applicable threshold allows it."""
    power = RoomPower({"users": {ALICE: 50}, **levels}, frozenset(), encrypted=encrypted)
    assert power.may_send(BOB, "m.room.message") is False
    assert power.may_send(ALICE, "m.room.message") is allowed_at_50


@pytest.mark.asyncio
async def test_may_send_in_an_encrypted_room_needs_the_encrypted_level_too() -> None:
    """In an encrypted room a message goes out as `m.room.encrypted`, so that type's level must allow it as well."""
    levels = {"users": {BOB: 50}, "events": {"m.room.message": 0, "m.room.encrypted": 50}}
    power = await (await _reader(_client(state=_state(power_levels=levels, encrypted=True)))).power()
    assert power.encrypted
    assert (power.may_send(BOB, "m.room.message"), power.may_send(CAROL, "m.room.message")) == (True, False)
    plain = await (await _reader(_client(state=_state(power_levels=levels)))).power()
    assert (plain.encrypted, plain.may_send(CAROL, "m.room.message")) == (False, True)
    # The message type's own level still counts in an encrypted room.
    strict = {"users": {BOB: 50}, "events": {"m.room.message": 75, "m.room.encrypted": 0}}
    power = await (await _reader(_client(state=_state(power_levels=strict, encrypted=True)))).power()
    assert (power.may_send(BOB, "m.room.message"), power.may_send(BOB, "m.reaction")) == (False, True)


@pytest.mark.asyncio
async def test_a_failed_power_read_answers_503_never_no_power() -> None:
    """A state read that raises or answers an error is 503, never a False that would read as "not an admin"."""
    client = _client()
    reader = await _reader(client)
    client.room_get_state.side_effect = nio.exceptions.ProtocolError("connection reset")
    assert await _answer(reader.power()) == (503, "Room state read failed; try again.")
    client.room_get_state.side_effect = None
    client.room_get_state.return_value = nio.RoomGetStateError("M_FORBIDDEN", "M_FORBIDDEN")
    assert await _answer(reader.power()) == (503, "Room state read failed; try again.")


@pytest.mark.asyncio
async def test_plaintext_power_is_fresh_and_uses_only_canonical_creator_power() -> None:
    """Read power anew without rechecking membership or using the steward's authority."""
    state = _state(room_version="12", additional_creators=(CAROL,), power_levels={"events_default": 100})
    state.events.insert(0, state.events[0] | {"state_key": "stray", "sender": ROUTER})
    client = _client({BOB: None}, state=_filtered_state(state, {"type": "m.room.topic"}))
    reader = await _reader(client, BOB)
    power = await reader.plaintext_power()
    assert power is not None
    assert not power.encrypted
    assert power.creators == {ALICE, CAROL}
    assert power.may_send(CAROL, "m.room.message")
    assert not power.may_send(reader.user.user_id, "m.room.message")
    assert not power.is_admin(ROUTER)

    client.room_get_state.return_value = _state(
        room_version="9",
        power_levels={"users": {BOB: "50"}, "events_default": "50"},
    )
    renewed = await reader.plaintext_power()
    assert renewed is not None
    assert renewed.may_send(BOB, "m.room.message")
    assert client.room_get_state.await_count == 2
    client.joined_members.assert_awaited_once_with(ROOM)


@pytest.mark.asyncio
@pytest.mark.parametrize("room_version", ["9", "10", "12", "org.matrix.hydra.11"])
@pytest.mark.parametrize(
    "threshold",
    [{"events_default": "50"}, {"events": {"m.room.message": "50"}}],
    ids=["scalar", "map"],
)
async def test_plaintext_power_only_accepts_string_thresholds_before_version_10(
    room_version: str,
    threshold: dict[str, object],
) -> None:
    """Verify both scalar and event-specific thresholds according to the canonical room version."""
    reader = await _reader(_client(state=_state(room_version=room_version, power_levels=threshold)))
    assert (await _answer(reader.plaintext_power()))[0] == (200 if room_version == "9" else 503)


@pytest.mark.asyncio
@pytest.mark.parametrize("decoder", [nio.RoomGetStateResponse, _RoomStateResponse])
@pytest.mark.parametrize("reader_membership", ["leave", "missing", "duplicate"])
async def test_plaintext_power_requires_current_state(
    decoder: type[nio.RoomGetStateResponse],
    reader_membership: str,
) -> None:
    """A joined requester cannot use a departure snapshot or one without an unambiguous join for the reading bot."""
    members = {ALICE: {"membership": "join"}}
    if reader_membership != "missing":
        members[ROUTER] = {"membership": "join" if reader_membership == "duplicate" else reader_membership}
    state = _state(members=members)
    if reader_membership == "duplicate":
        state.events.append(state.events[-1] | {"event_id": "$leave", "content": {"membership": "leave"}})
    response = decoder.from_dict(state.events, ROOM)
    assert isinstance(response, nio.RoomGetStateResponse)
    reader = await _reader(_client(state=response))
    assert reader.user.user_id == ALICE
    assert (await _answer(reader.plaintext_power()))[0] == 503


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["", "unexpected"])
async def test_plaintext_power_reports_encryption_at_any_key(key: str) -> None:
    """Even an unexpected key or malformed algorithm does not make an encrypted room plaintext."""
    state = _state(encrypted=True)
    state.events[-1].update(state_key=key, content=None)
    assert await (await _reader(_client(state=state))).plaintext_power() is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "damage",
    ["missing-create", "duplicate-create", "duplicate-power", "wrong-room", "foreign-event", "untyped", "non-list"],
)
async def test_plaintext_power_rejects_ambiguous_state(damage: str) -> None:
    """Malformed, inconsistent or conflicting responses cannot grant plaintext power."""
    state = _state()
    match damage:
        case "missing-create":
            state.events[0]["state_key"] = "stray"
        case "duplicate-create" | "duplicate-power":
            state.events.append(state.events[0 if damage == "duplicate-create" else 3])
        case "wrong-room":
            state.room_id = OTHER_ROOM
        case "foreign-event":
            state.events[-1]["room_id"] = OTHER_ROOM
        case "untyped":
            state.events.append({"state_key": "", "content": {}})
        case "non-list":
            state.events = None  # type: ignore[assignment]
    reader = await _reader(_client(state=state))
    assert (await _answer(reader.plaintext_power()))[0] == 503


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event_type",
    [None, "", "m.room.create", "m.room.power_levels", "m.room.member", "m.room.encryption"],
)
async def test_plaintext_power_rejects_dropped_relevant_state(event_type: str | None) -> None:
    """An apparently intact remainder is not proof when the decoder dropped relevant state."""
    state = _filtered_state(_state(), {"type": event_type})
    reader = await _reader(_client(state=state))
    assert (await _answer(reader.plaintext_power()))[0] == 503


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event_index", "fields"),
    [
        (0, {"sender": None}),
        (0, {"content": {"room_version": "unknown"}}),
        (0, {"content": {"room_version": "12", "additional_creators": [BOB, None]}}),
        (3, {"content": []}),
        (3, {"content": {"users": {BOB: True}, "users_default": 100}}),
        (3, {"content": {"events": {"m.room.message": None}}}),
    ],
)
async def test_plaintext_power_rejects_malformed_auth_content(event_index: int, fields: dict[str, object]) -> None:
    """Unusable creators or levels cannot be interpreted with permissive defaults."""
    state = _state()
    state.events[event_index].update(fields)
    assert (await _answer((await _reader(_client(state=state))).plaintext_power()))[0] == 503


@pytest.mark.asyncio
async def test_a_power_read_that_never_answers_503(monkeypatch: pytest.MonkeyPatch) -> None:
    """A state read that hangs gives up after the lookup timeout with 503, never holding the request open."""
    monkeypatch.setattr(room_reads, "_ROOM_READ_TIMEOUT_SECONDS", 0.01)
    client = _client()
    reader = await _reader(client)
    client.room_get_state = _never_answers
    assert await _answer(reader.power()) == (503, "Room state read failed; try again.")
    assert (await _answer(reader.plaintext_power()))[0] == 503


@pytest.mark.asyncio
async def test_power_read_asks_a_bot_still_in_the_room() -> None:
    """A power read once no running bot is in the room any more is 503, and asks no bot about a room it left."""
    client = _client()
    reader = await _reader(client)
    del client.rooms[ROOM]
    assert await _answer(reader.power()) == (503, "No running MindRoom bot is in this room.")
    client.room_get_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_changed_names_and_levels_show_on_the_next_read() -> None:
    """No answer outlives its read: a new display name shows on the next request, a new level on the next power read."""
    client = _client({ALICE: "Alice", BOB: "Bob"})
    app = _bound(client)
    reader = await require_room_reader(_request(app), ROOM)
    assert not (await reader.power()).is_admin(BOB)
    client.joined_members.return_value = _joined(ROOM, {ALICE: "Alice", BOB: "Robert"})
    client.room_get_state.return_value = _state(power_levels={"users": {ALICE: 100, BOB: 100}})
    assert (await reader.power()).is_admin(BOB)
    assert reader.members[BOB] == "Bob"
    assert (await require_room_reader(_request(app), ROOM)).members[BOB] == "Robert"
    assert client.room_get_state.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("member_content", "direct"),
    [({"membership": "join", "is_direct": True}, True), ({"membership": "join"}, False)],
)
async def test_is_direct_follows_core_direct_message_rule(member_content: dict[str, object], direct: bool) -> None:
    """A room with an `is_direct` member event reads as direct, a group room does not, exactly as core decides."""
    state = _state(members={ALICE: member_content, BOB: {"membership": "join"}, ROUTER: {"membership": "join"}})
    client = _client({ALICE: "Alice", BOB: "Bob", ROUTER: "Router"}, state=state)
    assert await (await _reader(client)).is_direct() is direct
    rooms._DM_ROOM_CACHE.clear()
    assert await is_dm_room(client, ROOM) is direct  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_a_failed_direct_message_read_answers_503(monkeypatch: pytest.MonkeyPatch) -> None:
    """A direct-message read that fails, raises or hangs is 503, never a guess."""
    monkeypatch.setattr(room_reads, "_ROOM_READ_TIMEOUT_SECONDS", 0.01)
    client = _client()
    reader = await _reader(client)
    client.list_direct_rooms.return_value = nio.DirectRoomsErrorResponse("Internal server error", "M_UNKNOWN")
    assert await _answer(reader.is_direct()) == (503, "Direct message lookup failed; try again.")
    client.list_direct_rooms.side_effect = nio.exceptions.ProtocolError("connection reset")
    assert await _answer(reader.is_direct()) == (503, "Direct message lookup failed; try again.")
    client.list_direct_rooms = _never_answers
    assert await _answer(reader.is_direct()) == (503, "Direct message lookup failed; try again.")


@pytest.mark.asyncio
async def test_a_failed_state_read_after_a_clean_direct_message_read_answers_503() -> None:
    """A room the direct-message list leaves out is 503 when its state read fails, never a guess that it is a group."""
    client = _client()
    reader = await _reader(client)
    client.room_get_state.return_value = nio.RoomGetStateError("Internal server error", "M_UNKNOWN")
    assert await _answer(reader.is_direct()) == (503, "Direct message lookup failed; try again.")


@pytest.mark.asyncio
async def test_client_rooms_keeps_the_joined_candidates_in_order(fake_plain_member_reads: AsyncMock) -> None:
    """Only candidates the session's user is joined to now come back, in the given order; a failed lookup leaves its room out."""
    client = _client(joined_rooms=(ROOM, OTHER_ROOM, THIRD_ROOM))
    answers = {
        ROOM: _joined(ROOM, {ALICE: None, BOB: None}),
        OTHER_ROOM: _joined(OTHER_ROOM, {ALICE: None}),
        THIRD_ROOM: nio.JoinedMembersError("boom"),
    }
    client.joined_members.side_effect = answers.__getitem__
    app = _bound(client)
    candidates = iter([ROOM, THIRD_ROOM, "!nobot:example.org", OTHER_ROOM])
    assert await client_rooms(_request(app), candidates) == [ROOM, OTHER_ROOM]
    fake_plain_member_reads.assert_any_await(client, ROOM)
    assert await client_rooms(_request(app, BOB), [OTHER_ROOM, ROOM, THIRD_ROOM]) == [ROOM]
    no_session = Request({"type": "http", "app": app, "headers": []})
    assert (await _answer(client_rooms(no_session, [ROOM])))[0] == 401


@pytest.mark.asyncio
async def test_plain_reads_pass_a_waiting_admission_without_touching_crypto_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Neither plain read waits for crypto, even with a refreshing lookup in flight for its room."""
    async with olm_transport(
        sender=ROUTER,
        durable_path=tmp_path,
        on_request=lambda _: web.json_response({"joined": {ALICE: {}}}),
    ) as (client, _, requests, _):
        session = client._durable_session
        assert session is not None
        room = nio.MatrixRoom(ROOM, ROUTER, encrypted=True)
        room.add_member(BOB, None, None)
        client.rooms[ROOM] = room
        cache = session._outbound.member_cache
        cached = cache[ROOM] = [BOB]
        original = client.joined_members
        refreshing = asyncio.Event()

        async def refresh(room_id: str) -> nio.JoinedMembersResponse | nio.JoinedMembersError:
            refreshing.set()
            return await original(room_id)

        monkeypatch.setattr(client, "joined_members", refresh)
        app = _bound(client)
        async with asyncio.TaskGroup() as group, session._crypto_lock:
            admission = group.create_task(require_room_member(_request(app), ROOM))
            async with asyncio.timeout(5):
                await refreshing.wait()
                assert await client_rooms(_request(app), [ROOM]) == [ROOM]
                detached = await read_joined_room(client, ROOM, plain=True)
            assert detached is not None
            assert set(detached.users) == {ALICE}
            assert not admission.done()
            assert client.rooms == {ROOM: room}
            assert client.rooms[ROOM] is room
            assert not room.members_synced
            assert set(room.users) == {BOB}
            assert cache == {ROOM: [BOB]}
            assert cache[ROOM] is cached
        assert admission.result().user_id == ALICE
        assert cache == {ROOM: [ALICE]}
        assert len(requests) == 3


@pytest.mark.asyncio
async def test_plain_lookup_fails_both_waiters_if_its_steward_closes(tmp_path: Path) -> None:
    """A late waiter cannot share a successful roster from a steward that stopped during the read."""
    headers_sent, release = asyncio.Event(), asyncio.Event()
    requests = 0

    async def joined_members(request: web.Request) -> web.StreamResponse:
        nonlocal requests
        requests += 1
        response = web.StreamResponse()
        await response.prepare(request)
        headers_sent.set()
        await release.wait()
        await response.write_eof(b'{"joined":{"@alice:example.org":{}}}')
        return response

    homeserver = web.Application()
    homeserver.router.add_get("/_matrix/client/v3/rooms/{room}/joined_members", joined_members)
    async with TestServer(homeserver) as server:
        client = nio.AsyncClient(str(server.make_url("/")).rstrip("/"), ROUTER, "DEVICE")
        client.restore_login(ROUTER, "DEVICE", "test-token")
        session = open_durable_sync(client, consumer_id=uuid4(), store_path=tmp_path)
        client.rooms[ROOM] = nio.MatrixRoom(ROOM, ROUTER)
        listing = ensure_app_state(_bound(client)).room_members_for_listing
        assert listing is not None
        try:
            async with asyncio.timeout(5), asyncio.TaskGroup() as group:
                first = group.create_task(_answer(listing(ROOM)))
                await headers_sent.wait()
                await session.close()
                second = group.create_task(_answer(listing(ROOM)))
                await asyncio.sleep(0)  # The second caller reaches the in-flight lookup before its body arrives.
                release.set()
            assert requests == 1
            assert [first.result()[0], second.result()[0]] == [503, 503]
        finally:
            release.set()
            await session.close()
            await client.close()


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_plain_member_reads")
async def test_plain_listing_bounds_concurrency_across_requests() -> None:
    """Distinct-room listings share one cap, even when every caller lists only one room."""
    room_ids = tuple(f"!room-{index}:example.org" for index in range(20))
    at_limit, release = asyncio.Event(), asyncio.Event()
    active = peak = 0

    async def joined_members(room_id: str) -> nio.JoinedMembersResponse:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 16:
            at_limit.set()
        await release.wait()
        active -= 1
        return _joined(room_id, {ALICE: None})

    client = _client(joined_rooms=room_ids)
    client.joined_members.side_effect = joined_members
    scope = _request(_bound(client)).scope
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        listings = [group.create_task(client_rooms(Request(scope.copy()), [room_id])) for room_id in room_ids]
        await at_limit.wait()
        release.set()
    assert peak == 16
    assert [listing.result() for listing in listings] == [[room_id] for room_id in room_ids]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "body"),
    [(403, b'{"joined":{}}'), (404, b"{}"), (503, b'{"joined":{}}'), (200, b"{"), (200, b'{"joined": []}')],
)
async def test_plain_reads_fail_closed(tmp_path: Path, status: int, body: bytes) -> None:
    """A refusal or malformed reply cannot authorize either plain caller."""
    async with olm_transport(
        sender=ROUTER,
        durable_path=tmp_path,
        on_request=lambda _: web.Response(status=status, body=body, headers={"Retry-After": "0"}),
    ) as (client, _, requests, _):
        client.rooms[ROOM] = nio.MatrixRoom(ROOM, ROUTER)
        assert await read_joined_room(client, ROOM, plain=True) is None
        listing = ensure_app_state(_bound(client)).room_members_for_listing
        assert listing is not None
        assert (await _answer(listing(ROOM)))[0] == 503
        assert len(requests) == (10 if status == 503 else 2)


@pytest.mark.usefixtures("fake_plain_member_reads")
def test_routes_read_a_room_through_the_dependency() -> None:
    """A route that depends on `require_room_reader` takes its room from the path and its user from the session."""
    client = _client({ALICE: "Alice", BOB: None}, state=_state(power_levels={"users": {ALICE: 100}}))
    app = _bound(client)

    @app.get("/rooms/{room_id}/roster")
    async def roster(reader: Annotated[RoomReader, Depends(require_room_reader)]) -> dict[str, object]:
        power = await reader.power()
        return {
            "members": {user_id: [name, power.level(user_id)] for user_id, name in reader.members.items()},
            "admin": power.is_admin(reader.user.user_id),
            "may_post": power.may_send(reader.user.user_id, "m.room.message"),
            "direct": await reader.is_direct(),
        }

    @app.get("/my-rooms")
    async def my_rooms(request: Request) -> list[str]:
        return await client_rooms(request, [OTHER_ROOM, ROOM])

    http = TestClient(app)
    alice = {"Authorization": f"Bearer {client_session_store(app).create(ALICE).token}"}
    carol = {"Authorization": f"Bearer {client_session_store(app).create(CAROL).token}"}
    room = quote(ROOM, safe="")
    response = http.get(f"/rooms/{room}/roster?user_id={quote(CAROL)}", headers=alice)
    assert (response.status_code, response.json()) == (
        200,
        {"members": {ALICE: ["Alice", 100], BOB: [None, 0]}, "admin": True, "may_post": True, "direct": False},
    )
    assert http.get(f"/rooms/{room}/roster", headers=carol).status_code == 403
    assert http.get(f"/rooms/{room}/roster").status_code == 401
    assert http.get("/my-rooms", headers=alice).json() == [ROOM]
    unbind_room_members(app)
    assert http.get(f"/rooms/{room}/roster", headers=alice).status_code == 503


def test_route_gates_plaintext_power_on_membership_and_state() -> None:
    """The route sees distinct results for non-membership, encrypted state and unavailable state."""
    client = _client(state=_state(power_levels={"users": {ROUTER: 100}, "events_default": 50}))
    app = _bound(client)

    @app.get("/rooms/{room_id}/power")
    async def read(reader: Annotated[RoomReader, Depends(require_room_reader)]) -> bool | None:
        power = await reader.plaintext_power()
        return None if power is None else power.may_send(reader.user.user_id, "m.room.message")

    http = TestClient(app)
    path = f"/rooms/{quote(ROOM, safe='')}/power"
    headers = {user: dict(_request(app, user).headers) for user in (ALICE, BOB)}
    assert http.get(path, headers=headers[BOB]).status_code == 403
    client.room_get_state.assert_not_awaited()
    denied = http.get(path, headers=headers[ALICE])
    assert (denied.status_code, denied.json()) == (200, False)
    client.room_get_state.return_value = _state(encrypted=True)
    encrypted = http.get(path, headers=headers[ALICE])
    assert (encrypted.status_code, encrypted.json()) == (200, None)
    client.room_get_state.return_value = nio.RoomGetStateError("Unknown", "M_UNKNOWN")
    assert http.get(path, headers=headers[ALICE]).status_code == 503
