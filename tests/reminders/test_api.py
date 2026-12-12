"""The two HTTP carriers obey the same privacy, membership and update rules."""

from __future__ import annotations

from contextlib import closing
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.datastructures import State

from mindroom.api import main, reminders
from mindroom.api.app_state import app_state, ensure_app_state
from mindroom.api.client_sessions import client_session_store
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from tests.api.conftest import publish_api_config
from tests.reminders.conftest import ALICE, BOB, BOT, DUE, EVENT, ROOM
from tests.support.matrix_http import matrix_http_client, matrix_identity

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from mindroom.constants import RuntimePaths
    from mindroom.reminders.store import ReminderStore
    from tests.reminders.conftest import Clock

_PREFIX = "/api/reminders"
_DATA = {"room_id": ROOM, "event_id": EVENT, "due_at": DUE}
_ORIGIN = "https://chat.example"
_ALIAS = "@alice-bridge:localhost"
_BRIDGED_ROOM = "!bridged:localhost"


@pytest.fixture(params=["https", "olm"])
def client_for(
    request: pytest.FixtureRequest,
    paths: RuntimePaths,
    store: ReminderStore,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Callable[[str], TestClient]]:
    """Use real client sessions or the authenticated scope handed off by the Olm carrier."""
    paths = resolve_runtime_paths(
        config_path=paths.config_path,
        storage_path=paths.storage_root,
        process_env={**paths.process_env, "MINDROOM_COMPUTER_ALLOWED_ORIGINS": f'["{_ORIGIN}"]'},
    )
    state = ensure_app_state(FastAPI())
    for api in (main.app, main.client_api_app):
        monkeypatch.setattr(api, "state", State({"mindroom_app_state": state}))
    main.initialize_api_app(main.app, paths)
    publish_api_config(main.app, Config(bot_accounts=[BOT], authorization={"aliases": {ALICE: [_ALIAS]}}))
    monkeypatch.setattr(reminders, "ReminderStore", lambda _paths: store)

    async def members(room_id: str) -> dict[str, str]:
        if room_id == _BRIDGED_ROOM:
            return {_ALIAS: "Alice's bridge account", BOT: "Helper"}
        if room_id != ROOM:
            raise HTTPException(503, "No running MindRoom bot is in this room.")
        return {ALICE: "Alice's display name", BOB: "Bob", BOT: "Helper"}

    state.room_members = members
    state.embedded = SimpleNamespace(reminders=SimpleNamespace(notify_work=Mock()))
    clients: list[TestClient] = []

    def client(user: str) -> TestClient:
        if request.param == "olm":
            result = matrix_http_client(main.client_api_app, matrix_identity(user))
        else:
            token = client_session_store(main.app).create(user).token
            result = TestClient(
                main.app,
                base_url="https://mindroom.test",
                headers={"Authorization": f"Bearer {token}", "Origin": _ORIGIN},
            )
        clients.append(result)
        return result

    yield client
    for item in clients:
        item.close()


def _create(client: TestClient, **fields: object) -> dict[str, Any]:
    result = client.post(_PREFIX, json={**_DATA, **fields})
    assert result.status_code == 201, result.text
    assert result.headers["cache-control"] == "no-store"
    return result.json()


def test_create_list_patch_delete_and_foreign_404(client_for: Callable[[str], TestClient]) -> None:
    """All four operations use the session owner, and cancellation is idempotent without exposing internal fields."""
    owner, foreign = client_for(ALICE), client_for(BOB)
    created = _create(owner, note="User-entered note", thread_root_id="$root")
    path = f"{_PREFIX}/{created['reminder_id']}"
    assert set(created) == {"reminder_id", "room_id", "event_id", "thread_root_id", "due_at", "note", "status"}
    assert created["status"] == "pending"
    assert created["note"] == "User-entered note"
    assert owner.get(_PREFIX).json() == {"items": [created], "next_cursor": None}
    assert foreign.get(_PREFIX, params={"user_id": ALICE}).json() == {"items": [], "next_cursor": None}
    assert foreign.patch(path, json={"note": "not mine"}).status_code == 404
    assert foreign.delete(path).status_code == 404
    assert owner.patch(path, json={}).status_code == 422
    assert owner.patch(path, json={"due_at": "2030-02-01T00:00:00Z"}).json()["note"] == created["note"]
    cleared = owner.patch(path, json={"note": None})
    assert cleared.status_code == 200
    assert cleared.headers["cache-control"] == "no-store"
    assert cleared.json()["note"] is None
    for _ in range(2):
        response = owner.delete(path)
        assert response.status_code == 204
        assert response.content == b""
        assert response.headers["cache-control"] == "no-store"
    assert owner.get(_PREFIX, params={"status": "cancelled"}).json()["items"][0]["status"] == "cancelled"
    assert owner.patch(path, json={"note": None}).status_code == 409
    assert app_state(main.app).embedded.reminders.notify_work.call_count == 3


def test_membership_validation_and_canonical_owner(client_for: Callable[[str], TestClient]) -> None:
    """Never accept non-human owners, non-members, unknown rooms or source plaintext in either transport."""
    alice = client_for(ALICE)
    alias = client_for(_ALIAS)
    assert client_for(BOT).get(_PREFIX).status_code == 403
    assert client_for("@outside:localhost").post(_PREFIX, json=_DATA).status_code == 403
    assert alice.post(_PREFIX, json={**_DATA, "room_id": "!no-bot:localhost"}).status_code == 503
    assert alice.post(_PREFIX, json={**_DATA, "due_at": "2029-12-31T23:58:59Z"}).status_code == 422
    invalid = alice.post(_PREFIX, json={**_DATA, "message_body": "plaintext which must not be echoed"})
    assert invalid.status_code == 422
    assert "plaintext which must not be echoed" not in invalid.text
    assert alias.post(_PREFIX, json=_DATA).status_code == 403
    assert alice.post(_PREFIX, json={**_DATA, "room_id": _BRIDGED_ROOM}).status_code == 403
    created = _create(alias, room_id=_BRIDGED_ROOM)
    assert alice.get(_PREFIX).json()["items"] == [created]


def test_keyset_filters_and_limit(client_for: Callable[[str], TestClient]) -> None:
    """Equal due times page by ID without repeats, even if another owner submits a reminder."""
    alice = client_for(ALICE)
    _create(client_for(BOB))
    created = [_create(alice) for _ in range(3)]
    _create(alice, event_id="$different")
    params = {"status": "pending", "room_id": ROOM, "event_id": EVENT, "limit": 2}
    page = alice.get(_PREFIX, params=params)
    assert page.status_code == 200
    assert page.headers["cache-control"] == "no-store"
    first = page.json()
    assert first["next_cursor"] is not None
    second = alice.get(_PREFIX, params={**params, "cursor": first["next_cursor"]}).json()
    assert first["items"] + second["items"] == sorted(created, key=lambda row: row["reminder_id"])
    assert second["next_cursor"] is None
    for invalid in ({"limit": 0}, {"limit": 101}, {"cursor": "invalid"}, {"status": "delivering"}, {"room_id": "room"}):
        assert alice.get(_PREFIX, params=invalid).status_code == 422


@pytest.mark.asyncio
async def test_delivering_is_publicly_pending_but_cannot_be_edited(
    client_for: Callable[[str], TestClient],
    store: ReminderStore,
    clock: Clock,
) -> None:
    """The public status projection cannot be used to modify or cancel a live claim."""
    owner = client_for(ALICE)
    created = _create(owner)
    claim = await store.claim_due(clock(), "worker")
    assert claim is not None
    assert claim.lease_token is not None
    path = f"{_PREFIX}/{created['reminder_id']}"
    assert owner.get(_PREFIX, params={"status": "pending"}).json()["items"] == [created]
    assert owner.patch(path, json={"note": None}).status_code == 409
    assert owner.delete(path).status_code == 409
    assert await store.mark_delivered(claim.reminder_id, claim.lease_token)
    assert owner.delete(path).status_code == 409
    assert owner.get(_PREFIX, params={"status": "delivered"}).json()["items"][0]["status"] == "delivered"


def test_auth_cors_and_storage_errors(client_for: Callable[[str], TestClient], store: ReminderStore) -> None:
    """Anonymous callers are rejected, browsers can preflight PATCH, and bad disk state is a safe 503."""
    with closing(TestClient(main.app, base_url="https://mindroom.test")) as anonymous:
        assert anonymous.get(_PREFIX).status_code == 401
        preflight = anonymous.options(
            f"{_PREFIX}/id",
            headers={
                "Origin": _ORIGIN,
                "Access-Control-Request-Method": "PATCH",
                "Access-Control-Request-Headers": "authorization",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers["access-control-allow-origin"] == _ORIGIN
    store.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    store.path.write_bytes(b"not a valid SQLite file")
    response = client_for(ALICE).get(_PREFIX)
    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {"detail": "Reminder storage is unavailable."}
