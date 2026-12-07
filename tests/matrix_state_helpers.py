"""Seed persisted Matrix state and serve room-state snapshots for tests."""

from __future__ import annotations

import nio

from mindroom import constants
from mindroom.matrix.identity import managed_account_key
from mindroom.matrix.state import MatrixState, _write_matrix_state_file
from mindroom.matrix_identifiers import agent_username_localpart
from mindroom.requester_identity import runtime_matrix_domain


def room_state_from_room(room: nio.MatrixRoom) -> nio.RoomGetStateResponse:
    """Represent a fixture room's current membership, history and encryption as server state."""
    events: list[dict[str, object]] = [{"type": "m.room.create", "state_key": "", "content": {}}]
    for members, membership in ((room.users, "join"), (room.invited_users, "invite")):
        events.extend(
            {
                "type": "m.room.member",
                "state_key": user_id,
                "origin_server_ts": 0,
                "content": {"membership": membership},
            }
            for user_id in members
        )
    if room.history_visibility != "shared":
        events.append(
            {
                "type": "m.room.history_visibility",
                "state_key": "",
                "origin_server_ts": 0,
                "content": {"history_visibility": room.history_visibility},
            },
        )
    if room.encrypted:
        events.append(
            {"type": "m.room.encryption", "state_key": "", "content": {"algorithm": "m.megolm.v1.aes-sha2"}},
        )
    return nio.RoomGetStateResponse(events=events, room_id=room.room_id)


def save_matrix_state(state: MatrixState, runtime_paths: constants.RuntimePaths) -> None:
    """Publish ``state`` as the whole persisted file, the way a test sets up a runtime it then starts."""
    _write_matrix_state_file(constants.matrix_state_file(runtime_paths=runtime_paths), state.model_dump(mode="json"))


def persist_owner_account(runtime_paths: constants.RuntimePaths) -> None:
    """Persist the owner's account under its generated ID, which is anyone's to register until then."""
    state = MatrixState.load(runtime_paths=runtime_paths)
    state.add_account(
        managed_account_key(constants.ROUTER_AGENT_NAME),
        agent_username_localpart(constants.ROUTER_AGENT_NAME, runtime_paths),
        "pw",
        domain=runtime_matrix_domain(runtime_paths),
    )
    save_matrix_state(state, runtime_paths)
