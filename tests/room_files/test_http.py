"""Native HTTP behavior with authenticated sessions, live Matrix reads and real storage."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import threading
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock
from urllib.parse import quote

import nio
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mindroom.api import main, room_files
from mindroom.api.app_state import ensure_app_state
from mindroom.api.client_api import create_client_api_app
from mindroom.api.client_sessions import client_session_store
from mindroom.constants import resolve_runtime_paths
from mindroom.matrix.client_session import _RoomStateResponse
from mindroom.matrix.http_asgi import invoke_client_api_asgi
from mindroom.matrix.http_protocol import MAX_MXC_BODY_BYTES, HttpMatrixRequest
from mindroom.room_files import operations, store
from mindroom.room_files.models import MAX_FILE_BYTES, MAX_INLINE_BYTES, RoomAccess
from mindroom.workspace_files import raw
from tests.room_files.support import ALICE, BOB, BOT, OTHER_ROOM, ROOM, event, plaintext
from tests.support.matrix_http import matrix_identity

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Mapping
    from pathlib import Path

    from starlette.types import Message, Scope

    from mindroom.constants import RuntimePaths

_BASE = f"/api/rooms/{ROOM}/files"


@dataclass
class _Matrix:
    state: object = field(default_factory=plaintext)
    members: dict[str, str | None] = field(default_factory=lambda: {ALICE: "Alice", BOB: "Bob"})
    state_reads: int = 0
    member_reads: int = 0

    async def room_get_state(self, room_id: str) -> object:
        self.state_reads += 1
        return self.state if room_id == ROOM else plaintext(room_id)

    async def joined(self, room_id: str) -> Mapping[str, str | None]:
        self.member_reads += 1
        return dict(self.members) if room_id == ROOM else {ALICE: "Alice"}


@dataclass
class _Web:
    app: FastAPI
    paths: RuntimePaths
    matrix: _Matrix
    client: TestClient

    def headers(self, user: str = ALICE) -> dict[str, str]:
        session = client_session_store(self.app).create(user)
        return {"Authorization": f"Bearer {session.token}"}

    def create(self, content: str = "some text", **fields: object) -> dict:
        response = self.client.post(
            f"{_BASE}/entries",
            headers=self.headers(),
            json={"name": "test.txt", "content": content, **fields},
        )
        assert response.status_code == 201, response.text
        return response.json()

    def ticket(self, entry_id: str, **body: object) -> str:
        response = self.client.post(
            f"{_BASE}/entries/{entry_id}/raw-ticket",
            headers=self.headers(),
            json=body or None,
        )
        assert response.status_code == 200, response.text
        assert response.headers["Cache-Control"] == "no-store"
        assert isinstance(response.json()["expires_at"], int)
        return response.json()["ticket"]


@pytest.fixture
def web(tmp_path: Path) -> _Web:
    """Serve the production router and session/membership guards with live controllable Matrix responses."""
    app = FastAPI()
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    main.initialize_api_app(app, paths)
    app.include_router(room_files.router)
    matrix = _Matrix()
    state = ensure_app_state(app)
    state.room_members = matrix.joined
    state.room_state = AsyncMock(side_effect=AssertionError("Use raw Matrix room state, not the projection"))
    state.room_direct = AsyncMock(side_effect=AssertionError("Room files do not use direct-message status"))
    state.room_history = AsyncMock(side_effect=AssertionError("Room files do not use message history"))
    client = SimpleNamespace(
        user_id=BOT,
        rooms={room: nio.MatrixRoom(room, BOT) for room in (ROOM, OTHER_ROOM)},
        room_get_state=matrix.room_get_state,
    )
    state.room_bots = {"test": SimpleNamespace(running=True, client=client)}
    return _Web(app, paths, matrix, TestClient(app))


def test_session_membership_and_plaintext_status(web: _Web) -> None:
    """The session and live member guards run before asking Matrix about encryption or touching storage."""
    assert web.client.get(f"{_BASE}/status").status_code == 401
    web.matrix.members.pop(BOB)
    forbidden = web.client.get(f"{_BASE}/status", headers=web.headers(BOB))
    assert forbidden.status_code == 403
    assert forbidden.json()["code"] == "not_joined"
    assert web.matrix.state_reads == 0
    assert not web.paths.storage_root.exists()
    web.matrix.state = plaintext(power={"users": {ALICE: 50}})
    response = web.client.get(f"{_BASE}/status", headers=web.headers())
    assert response.status_code == 200
    assert response.json() == {
        "enabled": True,
        "reason": None,
        "can_write": True,
        "can_moderate": True,
        "trash_retention_days": 30,
        "quota": {
            "used_bytes": 0,
            "entry_count": 0,
            "max_room_bytes": 1024**3,
            "max_file_bytes": MAX_FILE_BYTES,
            "max_inline_bytes": MAX_INLINE_BYTES,
            "max_entries": 10_000,
        },
    }


def test_encrypted_room_disables_json_raw_upload_and_issued_tickets(web: _Web) -> None:
    """Turning on encryption after files exist immediately disables every access mechanism."""
    created = web.create()
    entry = f"{_BASE}/entries/{created['entry_id']}"
    ticket = web.ticket(created["entry_id"])
    web.matrix.state = _RoomStateResponse.from_dict(
        [event("m.room.create", {}), event("m.room.encryption", {}, "anything")],
        ROOM,
    )
    status = web.client.get(f"{_BASE}/status", headers=web.headers())
    assert status.status_code == 200
    assert status.json() == {
        "enabled": False,
        "reason": "encrypted_room",
        "can_write": False,
        "can_moderate": False,
        "quota": None,
        "trash_retention_days": 30,
    }
    for response in (
        web.client.get(_BASE, headers=web.headers()),
        web.client.get(f"{entry}/content", headers=web.headers()),
        web.client.post(f"{_BASE}/upload", headers=web.headers(), params={"name": "other"}, content=b"x"),
        web.client.post(f"{entry}/raw-ticket", headers=web.headers()),
        web.client.get(f"{entry}/raw", params={"ticket": ticket}),
        web.client.head(f"{entry}/raw", params={"ticket": ticket}),
    ):
        assert response.status_code == 403
        if response.request.method != "HEAD":
            assert response.json()["code"] == "encrypted_room"
            assert response.json()["enabled"] is False
    assert operations.get_room_quota(web.paths.storage_root, ROOM).entry_count == 1


@pytest.mark.parametrize("scenario", ["dropped", "no-steward", "wrong-room", "membership-offline"])
def test_unreadable_auth_state_is_503_and_does_not_create_storage(web: _Web, scenario: str) -> None:
    """Authoritative membership/state failures are not evidence of a plaintext room."""
    if scenario == "dropped":
        web.matrix.state = _RoomStateResponse.from_dict(
            [event("m.room.create", {}), {"type": "m.room.encryption"}],
            ROOM,
        )
    elif scenario == "no-steward":
        ensure_app_state(web.app).room_bots = None
    elif scenario == "wrong-room":
        web.matrix.state = plaintext(OTHER_ROOM)
    else:
        ensure_app_state(web.app).room_members = None
    response = web.client.get(f"{_BASE}/status", headers=web.headers())
    assert response.status_code == 503
    assert response.json()["code"] == (
        "room_access_unavailable" if scenario == "membership-offline" else "encryption_state_unavailable"
    )
    assert not web.paths.storage_root.exists()


def test_json_tree_version_and_trash_round_trip(web: _Web) -> None:
    """Exercise create/read/update, pagination, both forms of restore, and purge with real guards."""
    headers = web.headers()
    folder = web.client.post(f"{_BASE}/folders", headers=headers, json={"name": "Café"})
    assert folder.status_code == 201
    folder_id = folder.json()["entry_id"]
    data = b"invalid utf8 \xff\x00"
    first = web.create(base64.b64encode(data).decode(), encoding="base64", parent_id=folder_id)
    endpoint = f"{_BASE}/entries/{first['entry_id']}"
    listing = web.client.get(_BASE, headers=headers, params={"recursive": True, "limit": 1}).json()
    assert [r["entry_id"] for r in listing["entries"]] == [folder_id]
    listing = web.client.get(
        _BASE,
        headers=headers,
        params={"recursive": True, "cursor": listing["next_cursor"]},
    ).json()
    assert listing == {"entries": [first], "next_cursor": None}
    assert web.client.get(f"{_BASE}/resolve", headers=headers, params={"path": "CAFE\u0301/TEST.txt"}).json() == first
    assert web.client.get(endpoint, headers=headers).json() == first
    inline = web.client.get(f"{endpoint}/content", headers=headers).json()
    assert inline["encoding"] == "base64"
    assert base64.b64decode(inline["content"]) == data
    updated = web.client.put(
        f"{endpoint}/content",
        headers=headers,
        json={"content": "now UTF-8", "expected_etag": first["etag"]},
    )
    assert updated.status_code == 200
    stale = web.client.patch(endpoint, headers=headers, json={"name": "renamed.txt", "expected_etag": first["etag"]})
    assert stale.status_code == 409
    assert (
        stale.json().items()
        >= {"code": "stale_etag", "current_etag": updated.json()["etag"], "current_version": 2}.items()
    )
    renamed = web.client.patch(
        endpoint,
        headers=headers,
        json={"name": "renamed.txt", "expected_etag": updated.json()["etag"]},
    )
    assert renamed.json()["path"] == "Café/renamed.txt"
    moved = web.client.patch(
        endpoint,
        headers=headers,
        json={"parent_id": None, "expected_etag": renamed.json()["etag"]},
    )
    assert moved.json()["path"] == "renamed.txt"
    current = web.client.get(f"{endpoint}/content", headers=headers).json()
    assert current["encoding"] == "utf-8"
    assert current["content"] == "now UTF-8"
    versions = web.client.get(f"{endpoint}/versions", headers=headers, params={"limit": 1}).json()
    assert versions["versions"][0]["version_number"] == 2
    assert versions["next_cursor"]
    restored = web.client.post(
        f"{endpoint}/versions/1/restore",
        headers=headers,
        json={"expected_etag": moved.json()["etag"]},
    ).json()
    assert restored["current_version"]["restored_from_version"] == 1
    trashed = web.client.delete(endpoint, headers=headers, params={"expected_etag": restored["etag"]}).json()
    assert web.client.get(endpoint, headers=headers).status_code == 404
    assert web.client.get(f"{_BASE}/trash", headers=headers).json() == {"entries": [trashed], "next_cursor": None}
    trash_url = f"{_BASE}/trash/{first['entry_id']}"
    entry = web.client.post(
        f"{trash_url}/restore",
        headers=headers,
        json={
            "expected_etag": trashed["etag"],
            "parent_id": folder_id,
            "name": "other.txt",
            "on_conflict": "rename",
        },
    ).json()
    assert entry["path"] == "Café/other.txt"
    assert (
        web.client.get(f"{endpoint}/content", headers=headers, params={"version_number": 1}).json()["content"]
        == base64.b64encode(data).decode()
    )
    trashed = web.client.delete(endpoint, headers=headers, params={"expected_etag": entry["etag"]}).json()
    purge = web.client.delete(trash_url, headers=headers, params={"expected_etag": trashed["etag"]})
    assert purge.status_code == 204
    assert not purge.content
    assert web.client.get(f"{_BASE}/trash", headers=headers).json()["entries"] == []


def test_inline_size_encoding_and_cross_room_ids(web: _Web) -> None:
    """Reject invalid encoding and inline overflow; real IDs cannot open entries in a different room."""
    headers = web.headers()
    invalid = web.client.post(
        f"{_BASE}/entries",
        headers=headers,
        json={"name": "bad", "encoding": "base64", "content": "!"},
    )
    assert invalid.status_code == 400
    assert invalid.json()["code"] == "invalid_encoding"
    over = web.client.post(
        f"{_BASE}/entries",
        headers=headers,
        json={"name": "bad", "content": "a" * (MAX_INLINE_BYTES + 1)},
    )
    assert over.status_code == 413
    assert over.json()["code"] == "inline_content_too_large"
    created = web.create()
    elsewhere = f"/api/rooms/{OTHER_ROOM}/files/entries/{created['entry_id']}"
    assert web.client.get(elsewhere, headers=headers).json()["code"] == "entry_not_found"
    assert web.client.get(f"{elsewhere}/content", headers=headers).status_code == 404
    assert web.client.post(f"{elsewhere}/raw-ticket", headers=headers).status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", ["utf-8", "base64"])
async def test_inline_content_fits_matrix_http_response(web: _Web, encoding: str) -> None:
    """Even valid UTF-8 that grows sixfold on JSON serialization must round-trip without raw HTTP."""
    data = b"a" * MAX_INLINE_BYTES if encoding == "utf-8" else b"\x01" * (2 * 1024 * 1024)
    access = RoomAccess(ROOM, ALICE, True, False)
    entry = operations.create_file(web.paths.storage_root, access, name="test.txt", content_bytes=data)
    request = HttpMatrixRequest.from_content(
        {
            "v": 1,
            "request_id": "room-file",
            "method": "GET",
            "path": f"/api/rooms/{quote(ROOM, safe='')}/files/entries/{entry.entry_id}/content",
        },
    )
    status, headers, body = await invoke_client_api_asgi(
        create_client_api_app(web.app),
        request=request,
        body=b"",
        authenticated_user=matrix_identity(ALICE),
        timeout_seconds=request.timeout_seconds,
        max_response_bytes=MAX_MXC_BODY_BYTES,
        reserve_response_bytes=lambda _: True,
    )
    assert status == 200
    assert headers["content-type"] == "application/json"
    result = json.loads(body)
    assert result["entry"]["etag"] == entry.etag
    assert result["encoding"] == encoding
    assert data == (result["content"].encode() if encoding == "utf-8" else base64.b64decode(result["content"]))


def test_read_only_actor_cannot_change_files_or_moderate_trash(web: _Web) -> None:
    """A joined actor with insufficient post power can read, not write or purge others' entries."""
    web.matrix.state = plaintext(power={"events_default": 1, "users": {ALICE: 1}})
    created = web.create()
    endpoint = f"{_BASE}/entries/{created['entry_id']}"
    headers = web.headers(BOB)
    assert web.client.get(endpoint, headers=headers).status_code == 200
    assert (
        web.client.delete(endpoint, headers=headers, params={"expected_etag": created["etag"]}).json()["code"]
        == "write_forbidden"
    )
    trashed = web.client.delete(endpoint, headers=web.headers(), params={"expected_etag": created["etag"]}).json()
    purge = web.client.delete(
        f"{_BASE}/trash/{created['entry_id']}",
        headers=headers,
        params={"expected_etag": trashed["etag"]},
    )
    assert purge.status_code == 403
    assert purge.json()["code"] == "purge_forbidden"


def test_large_raw_upload_and_range_on_the_ticketed_version(web: _Web) -> None:
    """Raw upload permits larger files; a download ticket remains bound to one immutable version."""
    data = b"\x89PNG\r\n\x1a\n" + b"a" * MAX_INLINE_BYTES
    upload = web.client.post(f"{_BASE}/upload", params={"name": "média.png"}, content=data, headers=web.headers())
    assert upload.status_code == 201
    created = upload.json()
    endpoint = f"{_BASE}/entries/{created['entry_id']}"
    assert web.client.get(f"{endpoint}/content", headers=web.headers()).json()["code"] == "inline_content_too_large"
    ticket = web.ticket(created["entry_id"])
    overwrite = web.client.put(
        f"{endpoint}/upload",
        params={"expected_etag": created["etag"]},
        content=b"updated",
        headers=web.headers(),
    )
    assert overwrite.status_code == 200
    assert overwrite.json()["current_version"]["version_number"] == 2
    selected = web.client.get(f"{endpoint}/raw", params={"ticket": ticket}, headers={"Range": "bytes=0-7"})
    assert (selected.status_code, selected.content) == (206, data[:8])
    assert selected.headers["content-range"] == f"bytes 0-7/{len(data)}"
    assert selected.headers["content-length"] == "8"
    assert selected.headers["content-type"] == "image/png"
    assert selected.headers["content-disposition"].startswith("inline;")
    assert "m%C3%A9dia.png" in selected.headers["content-disposition"]
    for header, value in {
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
        "Accept-Ranges": "bytes",
    }.items():
        assert selected.headers[header] == value
    unsatisfiable = web.client.get(f"{endpoint}/raw", params={"ticket": ticket}, headers={"Range": "bytes=999999999-"})
    assert unsatisfiable.status_code == 416
    assert unsatisfiable.headers["Content-Range"] == f"bytes */{len(data)}"
    head = web.client.head(f"{endpoint}/raw", params={"ticket": ticket}, headers={"Range": "bytes=10-11"})
    assert head.status_code == 200
    assert head.content == b""
    assert head.headers["Content-Length"] == str(len(data))
    assert "Content-Range" not in head.headers
    newer = web.ticket(created["entry_id"], version_number=2)
    attachment = web.client.get(
        f"{endpoint}/raw",
        params={"ticket": newer},
        headers={"Range": "bytes=0-2", "If-Range": "unmatched"},
    )
    assert (attachment.status_code, attachment.content) == (200, b"updated")
    assert attachment.headers["Content-Type"] == "application/octet-stream"
    assert attachment.headers["Content-Disposition"].startswith("attachment;")
    assert web.matrix.member_reads >= 9
    assert web.matrix.state_reads >= 9


def test_tampered_wrong_scope_expired_or_revoked_raw_tickets_fail(web: _Web, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check expiry, binding and fresh room membership even without a session header on raw requests."""
    created = web.create()
    entry_id = created["entry_id"]
    endpoint = f"{_BASE}/entries/{entry_id}/raw"
    ticket = web.ticket(entry_id)
    assert web.client.get(endpoint).status_code == 401
    assert web.client.get(endpoint, params={"ticket": ticket + "x"}).status_code == 401
    assert web.client.get(endpoint.replace(entry_id, "elsewhere"), params={"ticket": ticket}).status_code == 403
    assert web.client.get(endpoint.replace(ROOM, OTHER_ROOM), params={"ticket": ticket}).status_code == 403
    web.matrix.members.pop(ALICE)
    response = web.client.get(endpoint, params={"ticket": ticket}, headers=web.headers(BOB))
    assert response.status_code == 403
    assert response.json()["code"] == "not_joined"
    web.matrix.members[ALICE] = "Alice"
    expires_at = raw.verify_raw_ticket(room_files._RAW_TICKET_KEY, ticket).expires_at
    monkeypatch.setattr(raw, "time", lambda: expires_at + 1)
    assert web.client.get(endpoint, params={"ticket": ticket}).status_code == 401


def test_ticket_cannot_open_trash_or_cross_runtime_publish(web: _Web, tmp_path: Path) -> None:
    """A ticket does not preserve access to removed entries or to a different storage root."""
    entry = web.create()
    endpoint = f"{_BASE}/entries/{entry['entry_id']}"
    ticket = web.ticket(entry["entry_id"])
    assert (
        web.client.delete(endpoint, headers=web.headers(), params={"expected_etag": entry["etag"]}).status_code == 200
    )
    missing = web.client.get(f"{endpoint}/raw", params={"ticket": ticket})
    assert missing.status_code == 404
    assert missing.json()["code"] == "entry_not_found"
    other_paths = resolve_runtime_paths(
        config_path=web.paths.config_path,
        storage_path=tmp_path / "other",
        process_env={},
    )
    main.initialize_api_app(web.app, other_paths)
    assert web.client.get(f"{endpoint}/raw", params={"ticket": ticket}).status_code == 403
    assert not other_paths.storage_root.exists()


def _scope(web: _Web, path: str, *, method: str, query: str, headers: dict[str, str] | None = None) -> Scope:
    return {
        "type": "http",
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": query.encode(),
        "root_path": "",
        "server": ("localhost", 80),
        "client": ("127.0.0.1", 1234),
        "headers": [(key.lower().encode(), value.encode()) for key, value in (headers or {}).items()],
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "app": web.app,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "after_body",
    ["encrypted", "left", "no-power", "still-allowed", "over-limit", "never-authorized"],
)
async def test_upload_proves_authorization_before_body_and_rechecks_before_commit(
    web: _Web,
    monkeypatch: pytest.MonkeyPatch,
    after_body: str,
) -> None:
    """A read-only or expired grant cannot be used to stream bytes in or publish them after a room changes."""
    sent: list[Message] = []
    body_reads = 0
    if after_body == "never-authorized":
        web.matrix.state = plaintext(power={"events_default": 1})
    monkeypatch.setattr(room_files, "MAX_FILE_BYTES", 8)
    scope = _scope(web, f"{_BASE}/upload", method="POST", query="name=upload.txt", headers=web.headers())

    async def receive() -> Message:
        nonlocal body_reads
        body_reads += 1
        if after_body == "encrypted":
            web.matrix.state = _RoomStateResponse.from_dict(
                [event("m.room.create", {}), event("m.room.encryption", {})],
                ROOM,
            )
        elif after_body == "left":
            web.matrix.members.pop(ALICE)
        elif after_body == "no-power":
            web.matrix.state = plaintext(power={"events_default": 1})
        return {
            "type": "http.request",
            "body": b"too large" if after_body == "over-limit" else b"allowed",
            "more_body": False,
        }

    async def send(message: Message) -> None:
        sent.append(message)

    await web.app(scope, receive, send)
    assert sent[0]["status"] == {"still-allowed": 201, "over-limit": 413}.get(after_body, 403)
    assert body_reads == (0 if after_body == "never-authorized" else 1)
    assert web.matrix.member_reads == (1 if after_body in {"never-authorized", "over-limit"} else 2)
    assert web.paths.storage_root.exists() == (after_body == "still-allowed")


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["POST", "PUT"])
async def test_upload_rejects_session_revoked_during_body(web: _Web, method: str) -> None:
    """A direct HTTP upload must still present a live bearer after the room recheck."""
    root = web.paths.storage_root
    access = RoomAccess(ROOM, ALICE, True, False)
    entry = operations.create_file(root, access, name="first.txt", content_bytes=b"first")
    sessions = client_session_store(web.app)
    session = sessions.create(ALICE)
    path, query = (
        (f"{_BASE}/upload", "name=second.txt")
        if method == "POST"
        else (f"{_BASE}/entries/{entry.entry_id}/upload", f"expected_etag={entry.etag}")
    )
    scope = _scope(web, path, method=method, query=query, headers={"Authorization": f"Bearer {session.token}"})
    sent: list[Message] = []

    async def receive() -> Message:
        assert web.matrix.state_reads == 1
        sessions.revoke(session.token)
        return {"type": "http.request", "body": b"second", "more_body": False}

    async def send(message: Message) -> None:
        sent.append(message)

    await web.app(scope, receive, send)
    assert sent[0]["status"] == 401
    assert web.matrix.member_reads == web.matrix.state_reads == 2
    assert operations.list_entries(root, ROOM) == ([entry], None)
    assert operations.get_room_quota(root, ROOM).used_bytes == len(b"first")


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["member-left", "encryption-started", "peer-disconnected"])
async def test_slow_raw_stream_cancels_and_closes_fd(web: _Web, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    """While ASGI send is stalled, revoke access or disconnect; no more chunks or descriptors survive."""
    access = RoomAccess(ROOM, ALICE, True, False)
    created = operations.create_file(web.paths.storage_root, access, name="chunked", content_bytes=b"x" * 150_000)
    ticket = web.ticket(created.entry_id)
    opened_fds: list[int] = []
    original_open = store.open_blob

    def track_open(root: Path, digest: str, size: int) -> int:
        opened_fds.append(original_open(root, digest, size))
        return opened_fds[-1]

    monkeypatch.setattr(store, "open_blob", track_open)
    monkeypatch.setattr(room_files, "_RECHECK_SECONDS", 0.01)
    scope = _scope(web, f"{_BASE}/entries/{created.entry_id}/raw", method="GET", query=f"ticket={ticket}")
    chunks: list[bytes] = []
    receive = AsyncMock(side_effect=AssertionError("ASGI 2.4 reports disconnect during send"))

    async def send(message: Message) -> None:
        if message["type"] == "http.response.body":
            chunks.append(message["body"])
            if change == "peer-disconnected":
                msg = "connection closed"
                raise OSError(msg)
            if change == "member-left":
                web.matrix.members.clear()
            else:
                web.matrix.state = _RoomStateResponse.from_dict(
                    [event("m.room.create", {}), event("m.room.encryption", {})],
                    ROOM,
                )
            await asyncio.Future()

    await asyncio.wait_for(web.app(scope, receive, send), timeout=5)
    assert len(chunks) == 1
    assert len(chunks[0]) == 65_536
    assert len(opened_fds) == 1
    with pytest.raises(OSError, match="Bad file descriptor"):
        os.fstat(opened_fds[0])


@pytest.mark.asyncio
async def test_maintenance_joins_active_batch_without_draining_pending_batches(
    web: _Web,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown waits for the active trash deletion, leaving later batches for the next pass."""
    root = web.paths.storage_root
    access = RoomAccess(ROOM, ALICE, True, False)
    expired = store.timestamp_ms() - store.TRASH_RETENTION_MS - 1
    with monkeypatch.context() as patch:
        patch.setattr(store, "timestamp_ms", lambda: expired)
        for name in ("a", "b", "c"):
            entry = operations.create_folder(root, access, name=name)
            operations.trash_entry(root, access, entry_id=entry.entry_id, expected_etag=entry.etag)

    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    original_purge, original_delete = store.purge_expired_trash, store.delete_trash_root

    def purge(path: Path, *, stop: threading.Event, sweep: store.OrphanSweep) -> int:
        return original_purge(path, batch_limit=1, stop=stop, sweep=sweep)

    def delete(conn: sqlite3.Connection, room_id: str, entry_id: str) -> set[str]:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)
        return original_delete(conn, room_id, entry_id)

    monkeypatch.setattr(store, "purge_expired_trash", purge)
    monkeypatch.setattr(store, "delete_trash_root", delete)
    manager = room_files.room_files_maintenance(lambda: web.paths)
    await manager.__aenter__()
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        stop = asyncio.create_task(manager.__aexit__(None, None, None))
        await asyncio.sleep(0)
        assert not stop.done()
    finally:
        release.set()
    await asyncio.wait_for(stop, timeout=5)
    assert len(operations.list_trash(root, access)[0]) == 2
