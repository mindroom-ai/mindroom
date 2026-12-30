"""Historical tag publication cannot assume every watching deployment shares its provenance rules."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from mindroom.config.matrix import MindRoomUserConfig
from mindroom.matrix.event_types import (
    MINDROOM_ACCOUNTS_EVENT_TYPE,
    MINDROOM_SERVER_EVENT_TYPE,
    ROUTER_BINDING_EVENT_TYPE,
)
from mindroom.requester_identity import INTERNAL_USER_ENTITY_NAME
from tests.scheduled_task_room_fixtures import native_bot as native_bot  # noqa: PLC0414 - pytest fixture
from tests.scheduling_helpers import persist_schedule_writer
from tests.thread_tag_recovery_helpers import HUMAN, RESOLVED, ROOT, ThreadTagRoom, metadata

if TYPE_CHECKING:
    from collections.abc import Collection

    import nio

    from mindroom.bot import AgentBot

CUSTOM = "@helper_elsewhere:localhost"
INTERNAL = "@mindroom_user:localhost"


@pytest.mark.asyncio
@pytest.mark.parametrize("hint", ["join", "invite", "router", "roster", "owner", "server"])
async def test_second_deployment_hint_vetoes_tag_publication(
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
    hint: str,
) -> None:
    """Use hints only to refuse publication, even if an ordinary human supplied the hint."""
    room = ThreadTagRoom(native_bot)
    legacy = {"tags": {"resolved": metadata()}}
    room.tag(ROOT, legacy)

    async def filtered(_client: nio.AsyncClient, room_id: str, types: Collection[str]) -> nio.RoomGetStateResponse:
        return room.filtered(room_id, types)

    monkeypatch.setattr(type(room.matrix_client), "room_get_filtered_state", filtered, raising=False)
    if hint in {"join", "invite"}:
        room._put("m.room.member", "@mindroom_router_other:localhost", {"membership": hint}, HUMAN)
    elif hint == "router":
        room._put(ROUTER_BINDING_EVENT_TYPE, "", {"user_id": CUSTOM}, HUMAN)
    elif hint == "roster":
        room._put(MINDROOM_ACCOUNTS_EVENT_TYPE, room.writer, {"accounts": [room.writer, CUSTOM]}, room.writer)
    elif hint == "owner":
        roster = {"accounts": [room.writer], "owner_user_id": CUSTOM}
        room._put(MINDROOM_ACCOUNTS_EVENT_TYPE, room.writer, roster, room.writer)
    else:
        room._put(MINDROOM_SERVER_EVENT_TYPE, CUSTOM, {"role": "Helper"}, CUSTOM)

    await room.recover("inline")

    assert room.content(ROOT) == legacy
    room.matrix_client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_own_persisted_roster_and_router_do_not_prevent_upgrade(native_bot: AgentBot) -> None:
    """An installation's own account signals are not second-deployment hints."""
    room = ThreadTagRoom(native_bot)
    room.tag(ROOT, {"tags": {"resolved": metadata()}})
    room._put(ROUTER_BINDING_EVENT_TYPE, "", {"user_id": room.writer}, room.writer)
    room._put(
        MINDROOM_ACCOUNTS_EVENT_TYPE,
        room.writer,
        {"accounts": [room.writer], "owner_user_id": room.writer},
        room.writer,
    )

    await room.recover("inline")

    assert room.content(ROOT) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("membership", "persisted", "eligible"),
    [("join", INTERNAL, True), ("invite", INTERNAL, True), ("join", None, False), ("invite", CUSTOM, False)],
)
async def test_internal_membership_requires_exact_persisted_account(
    native_bot: AgentBot,
    membership: str,
    persisted: str | None,
    eligible: bool,
) -> None:
    """The persisted internal user can still be present after its config is removed."""
    room = ThreadTagRoom(native_bot)
    assert native_bot.config.mindroom_user is None
    if persisted is not None:
        persist_schedule_writer(native_bot.runtime_paths, persisted, entity_name=INTERNAL_USER_ENTITY_NAME)
    legacy = {"tags": {"resolved": metadata()}}
    room.tag(ROOT, legacy)
    room._put("m.room.member", INTERNAL, {"membership": membership}, HUMAN)

    await room.recover("inline")

    assert room.content(ROOT) == ({} if eligible else legacy)
    assert room.matrix_client.room_put_state.await_count == (2 if eligible else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event_type", "key", "content"),
    [
        (ROUTER_BINDING_EVENT_TYPE, "", {"user_id": INTERNAL}),
        (MINDROOM_ACCOUNTS_EVENT_TYPE, INTERNAL, {"accounts": [INTERNAL]}),
        (MINDROOM_SERVER_EVENT_TYPE, INTERNAL, {"role": "Helper"}),
    ],
)
async def test_internal_membership_exemption_does_not_cover_service_claims(
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
    event_type: str,
    key: str,
    content: dict[str, Any],
) -> None:
    """The human-capable account can only be exempt for membership, not service claims."""
    room = ThreadTagRoom(native_bot)
    monkeypatch.setattr(native_bot.config, "mindroom_user", MindRoomUserConfig())
    persist_schedule_writer(native_bot.runtime_paths, INTERNAL, entity_name=INTERNAL_USER_ENTITY_NAME)
    legacy = {"tags": {"resolved": metadata()}}
    room.tag(ROOT, legacy)
    room._put("m.room.member", INTERNAL, {"membership": "join"}, HUMAN)
    room._put(event_type, key, content, INTERNAL)

    await room.recover("inline")

    assert room.content(ROOT) == legacy
    room.matrix_client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["history", "invite", "join", "roster"])
async def test_room_authority_change_during_import_blocks_sibling_publication(
    native_bot: AgentBot,
    change: str,
) -> None:
    """The next key must still be safe to publish under the current history policy and audience."""
    room = ThreadTagRoom(native_bot)
    legacy = {"tags": {"resolved": metadata(), "waiting": metadata()}}
    room.tag(ROOT, legacy)
    put = room.matrix_client.room_put_state.side_effect

    async def publish(**kwargs: Any) -> nio.Response:  # noqa: ANN401 - mirrors the Matrix transport
        response = await put(**kwargs)
        if kwargs["state_key"] == RESOLVED:
            if change == "history":
                room._put("m.room.history_visibility", "", {"history_visibility": "world_readable"}, HUMAN)
            elif change == "roster":
                room._put(MINDROOM_ACCOUNTS_EVENT_TYPE, room.writer, {"accounts": [CUSTOM]}, room.writer)
            else:
                room._put("m.room.member", "@guest:elsewhere.test", {"membership": change}, HUMAN)
        return response

    room.matrix_client.room_put_state.side_effect = publish
    await room.recover("inline")

    assert [call.kwargs["state_key"] for call in room.matrix_client.room_put_state.await_args_list] == [RESOLVED]
    assert room.content(ROOT) == legacy
