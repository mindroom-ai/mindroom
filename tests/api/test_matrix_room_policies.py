"""The operator probe reads actual Matrix policy, not the policy configured on disk."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock, call

import aiohttp
import nio
import pytest

from mindroom import constants
from mindroom.api import main
from mindroom.matrix.state import MatrixState
from mindroom.runtime_state import reset_runtime_state, set_runtime_ready, set_runtime_starting
from tests.api.conftest import login_with_api_key, publish_api_payload
from tests.matrix_state_helpers import save_matrix_state
from tests.runtime_fakes import bind_test_embedded_runtime

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from fastapi.testclient import TestClient

_PATH = "/api/matrix/room-policies"
_OPERATOR = {"Authorization": "Bearer test-key"}


@pytest.fixture
def namespace() -> str:
    """Use unnamespaced room aliases unless the test chooses a namespace."""
    return ""


@pytest.fixture
def owner(test_client: TestClient, temp_config_file: Path, namespace: str) -> Iterator[MagicMock]:
    """Bind the app to a test homeserver and a live owner client at the Matrix seam."""
    paths = constants.resolve_primary_runtime_paths(
        config_path=temp_config_file,
        process_env={
            "MINDROOM_API_KEY": "test-key",
            "MATRIX_HOMESERVER": "https://matrix.example.test",
            "MINDROOM_NAMESPACE": namespace,
        },
    )
    main.initialize_api_app(test_client.app, paths)
    publish_api_payload(test_client.app, {"rooms": {"zeta": {}, "alpha": {"join_policy": "public"}}})
    state = MatrixState()
    state.add_room("alpha", "!a:matrix.example.test", "#alpha:matrix.example.test", "Alpha")
    state.add_room("zeta", "", "#zeta:matrix.example.test", "Zeta")
    save_matrix_state(state, paths)
    matrix = MagicMock(spec=nio.AsyncClient)
    bind_test_embedded_runtime(test_client.app, owner_client=lambda: matrix)
    set_runtime_ready()
    try:
        yield matrix
    finally:
        reset_runtime_state()


@pytest.mark.parametrize(
    "missing",
    [
        nio.RoomResolveAliasError("Missing", "M_NOT_FOUND"),
        nio.RoomResolveAliasError("Missing", "M_UNKNOWN", http_status=404),
    ],
)
@pytest.mark.parametrize("namespace", ["", "local"], ids=["unnamespaced", "namespaced"])
def test_live_room_policies(
    test_client: TestClient,
    owner: MagicMock,
    missing: nio.RoomResolveAliasError,
    namespace: str,
) -> None:
    """Recorded rooms beat alias lookups, and retired rooms can still exist on Matrix."""
    suffix = f"_{namespace}" if namespace else ""
    old_alias = f"#Old._=-{suffix}:matrix.example.test"
    missing_alias = f"#zeta{suffix}:matrix.example.test"
    old_id = "!old:matrix.example.test"
    owner.room_resolve_alias.side_effect = {
        old_alias: nio.RoomResolveAliasResponse(old_alias, old_id, ["matrix.example.test"]),
        missing_alias: missing,
    }.__getitem__
    owner.room_get_state.side_effect = lambda room_id: nio.RoomGetStateResponse(
        events=[
            {"type": "m.room.join_rules", "state_key": "", "content": {"join_rule": "invite"}},
            {"type": "m.room.history_visibility", "state_key": "", "content": {"history_visibility": "joined"}},
            {"type": "m.room.join_rules", "state_key": "ignored", "content": {"join_rule": "public"}},
        ]
        if room_id == old_id
        else [],
        room_id=room_id,
    )

    default = test_client.get(_PATH, headers=_OPERATOR)
    assert default.status_code == 200
    assert list(default.json()["rooms"]) == ["alpha", "zeta"]

    response = test_client.get(_PATH, headers=_OPERATOR, params={"key": ["Old._=-", "zeta", "alpha", "Old._=-"]})
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    rooms = response.json()["rooms"]
    assert list(rooms) == ["Old._=-", "zeta", "alpha"]
    assert rooms == {
        "Old._=-": {
            "configured": False,
            "exists": True,
            "room_id": old_id,
            "join_rule": "invite",
            "history_visibility": "joined",
        },
        "zeta": {"configured": True, "exists": False, "room_id": None, "join_rule": None, "history_visibility": None},
        "alpha": {
            "configured": True,
            "exists": True,
            "room_id": "!a:matrix.example.test",
            "join_rule": None,
            "history_visibility": None,
        },
    }
    assert owner.room_resolve_alias.await_args_list == [call(missing_alias), call(old_alias), call(missing_alias)]


@pytest.mark.usefixtures("owner")
@pytest.mark.parametrize("key", ["", "remote:example.test", "alpha\n"])
def test_rejects_invalid_room_keys(test_client: TestClient, key: str) -> None:
    """Every supplied key must be a nonempty local key."""
    assert test_client.get(_PATH, headers=_OPERATOR, params={"key": ["alpha", key]}).status_code == 400


@pytest.mark.usefixtures("owner")
def test_room_policy_probe_rejects_browser_cookie(test_client: TestClient) -> None:
    """Only a valid operator bearer key is accepted, even for a logged-in browser."""
    login_with_api_key(test_client)
    assert test_client.get(_PATH).status_code == 401
    assert test_client.get(_PATH, headers={"Authorization": "Bearer wrong"}).status_code == 401


@pytest.mark.usefixtures("owner")
def test_requires_ready_owner(test_client: TestClient) -> None:
    """The probe cannot return a usable snapshot while starting or without a live owner."""
    set_runtime_starting()
    starting = test_client.get(_PATH, headers=_OPERATOR)
    assert starting.status_code == 503
    assert starting.headers["cache-control"] == "no-store"

    set_runtime_ready()
    bind_test_embedded_runtime(test_client.app, owner_client=lambda: None)
    owner_missing = test_client.get(_PATH, headers=_OPERATOR)
    assert owner_missing.status_code == 503
    assert owner_missing.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    "reply",
    [
        nio.RoomResolveAliasError("Unavailable", "M_NOT_FOUND", http_status=503),
        nio.RoomResolveAliasError("Forbidden", "M_FORBIDDEN"),
        nio.RoomResolveAliasResponse("#zeta:matrix.example.test", "", []),
        object(),
        aiohttp.ClientError(),
        TimeoutError(),
        ValueError(),
    ],
)
def test_alias_lookup_failures_are_not_absence(test_client: TestClient, owner: MagicMock, reply: object) -> None:
    """A failed or malformed lookup must not be mistaken for a missing room."""
    if isinstance(reply, Exception):
        owner.room_resolve_alias.side_effect = reply
    else:
        owner.room_resolve_alias.return_value = reply
    response = test_client.get(_PATH, headers=_OPERATOR, params={"key": "zeta"})
    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"
    owner.room_get_state.assert_not_awaited()


def test_existing_room_with_unreadable_state_fails_closed(test_client: TestClient, owner: MagicMock) -> None:
    """Never report absence or default policies when the owner cannot read an existing room."""
    owner.room_get_state.return_value = nio.RoomGetStateError("Forbidden", "M_FORBIDDEN")
    response = test_client.get(_PATH, headers=_OPERATOR, params={"key": "alpha"})
    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"
    owner.room_resolve_alias.assert_not_awaited()
