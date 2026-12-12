"""Direct room-file uploads, ticketed range streaming, and maintenance lifecycle."""

from __future__ import annotations

import asyncio
import errno
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest
from structlog.testing import capture_logs

from mindroom.api import main, request_body_limit, room_files, room_files_transfer
from mindroom.api.client_sessions import client_session_store
from mindroom.constants import resolve_runtime_paths
from mindroom.matrix.client_session import _RoomStateResponse
from mindroom.room_files import maintenance, operations, store, trash
from mindroom.room_files.models import MAX_INLINE_BYTES, RoomAccess
from mindroom.workspace_files import raw
from tests.room_files.http_support import BASE
from tests.room_files.support import ALICE, BOB, OTHER_ROOM, ROOM, event, plaintext

if TYPE_CHECKING:
    import sqlite3

    from starlette.types import Message, Scope

    from tests.room_files.http_support import Web


def test_large_raw_upload_and_range_on_the_ticketed_version(web: Web) -> None:
    """Raw upload permits larger files; a download ticket remains bound to one immutable version."""
    data = b"\x89PNG\r\n\x1a\n" + b"a" * MAX_INLINE_BYTES
    upload = web.client.post(f"{BASE}/upload", params={"name": "média.png"}, content=data, headers=web.headers())
    assert upload.status_code == 201
    created = upload.json()
    endpoint = f"{BASE}/entries/{created['entry_id']}"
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


def test_streamed_upload_over_middleware_limit_has_room_file_error(web: Web, monkeypatch: pytest.MonkeyPatch) -> None:
    """The body-limit middleware's 413 uses the room-file error contract once the route starts reading."""
    monkeypatch.setattr(request_body_limit, "_MAX_REQUEST_BODY_BYTES", 8)
    web.app.add_middleware(request_body_limit.RequestBodyLimitMiddleware)
    response = web.client.post(
        f"{BASE}/upload",
        params={"name": "oversized.txt"},
        content=iter((b"first", b"second")),
        headers=web.headers(),
    )
    assert response.status_code == 413
    assert response.json()["code"] == "file_too_large"
    assert not web.paths.storage_root.exists()


def test_tampered_wrong_scope_expired_or_revoked_raw_tickets_fail(web: Web, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check expiry, binding and fresh room membership even without a session header on raw requests."""
    created = web.create()
    entry_id = created["entry_id"]
    endpoint = f"{BASE}/entries/{entry_id}/raw"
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
    expires_at = raw.verify_raw_ticket(room_files_transfer._RAW_TICKET_KEY, ticket).expires_at
    monkeypatch.setattr(raw, "time", lambda: expires_at + 1)
    assert web.client.get(endpoint, params={"ticket": ticket}).status_code == 401


def test_ticket_cannot_open_trash_or_cross_runtime_publish(web: Web, tmp_path: Path) -> None:
    """A ticket does not preserve access to removed entries or to a different storage root."""
    entry = web.create()
    endpoint = f"{BASE}/entries/{entry['entry_id']}"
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


def _scope(web: Web, path: str, *, method: str, query: str, headers: dict[str, str] | None = None) -> Scope:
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
    web: Web,
    monkeypatch: pytest.MonkeyPatch,
    after_body: str,
) -> None:
    """A read-only or expired grant cannot be used to stream bytes in or publish them after a room changes."""
    sent: list[Message] = []
    body_reads = 0
    if after_body == "never-authorized":
        web.matrix.state = plaintext(power={"events_default": 1})
    monkeypatch.setattr(room_files_transfer, "MAX_FILE_BYTES", 8)
    scope = _scope(web, f"{BASE}/upload", method="POST", query="name=upload.txt", headers=web.headers())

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
async def test_upload_rejects_session_revoked_during_body(web: Web, method: str) -> None:
    """A direct HTTP upload must still present a live bearer after the room recheck."""
    root = web.paths.storage_root
    access = RoomAccess(ROOM, ALICE, True, False)
    entry = operations.create_file(root, access, name="first.txt", content_bytes=b"first")
    sessions = client_session_store(web.app)
    session = sessions.create(ALICE)
    path, query = (
        (f"{BASE}/upload", "name=second.txt")
        if method == "POST"
        else (f"{BASE}/entries/{entry.entry_id}/upload", f"expected_etag={entry.etag}")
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
@pytest.mark.parametrize("change", ["member-left", "encryption-started", "recheck-failed", "peer-disconnected"])
async def test_slow_raw_stream_cancels_and_closes_fd(
    web: Web,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    change: str,
) -> None:
    """While ASGI send is stalled, stop the stream if access is lost, unknown, or the peer disconnects."""
    access = RoomAccess(ROOM, ALICE, True, False)
    created = operations.create_file(web.paths.storage_root, access, name="chunked", content_bytes=b"x" * 150_000)
    ticket = web.ticket(created.entry_id)
    opened_fds: list[int] = []
    original_open = store.open_blob

    def track_open(root: Path, digest: str, size: int) -> int:
        opened_fds.append(original_open(root, digest, size))
        return opened_fds[-1]

    monkeypatch.setattr(store, "open_blob", track_open)
    monkeypatch.setattr(room_files_transfer, "_RECHECK_SECONDS", 0.01)
    scope = _scope(web, f"{BASE}/entries/{created.entry_id}/raw", method="GET", query=f"ticket={ticket}")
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
            elif change == "recheck-failed":
                failure = AsyncMock(side_effect=RuntimeError("recheck failed"))
                monkeypatch.setattr(room_files_transfer, "refresh_access", failure)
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
    if change == "recheck-failed":
        assert "Room-file download access recheck failed (RuntimeError)" in caplog.text
    with pytest.raises(OSError, match="Bad file descriptor"):
        os.fstat(opened_fds[0])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "logged_type", "level"),
    [
        (PermissionError(errno.EACCES, "index probe denied"), "RoomAccessUnavailableError", "warning"),
        (RuntimeError("unexpected index probe failure"), "RuntimeError", "error"),
    ],
)
async def test_maintenance_retries_after_index_probe_error(
    web: Web,
    monkeypatch: pytest.MonkeyPatch,
    failure: Exception,
    logged_type: str,
    level: str,
) -> None:
    """Even unexpected errors are logged and retried without breaking lifespan shutdown."""
    root = web.paths.storage_root
    index = root / "tracking/room_files/index.sqlite3"
    loop = asyncio.get_running_loop()
    retried = asyncio.Event()
    stat = Path.stat
    first_probe = True

    def probe(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        nonlocal first_probe
        if path == index:
            if first_probe:
                first_probe = False
                raise failure
            loop.call_soon_threadsafe(retried.set)
        return stat(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", probe)
    monkeypatch.setattr(maintenance, "_MAINTENANCE_SECONDS", 0.01)
    with capture_logs() as logs:
        async with room_files.room_files_maintenance(lambda: web.paths):
            await asyncio.wait_for(retried.wait(), timeout=5)
    assert [
        (log["error_type"], log["log_level"]) for log in logs if log["event"] == "Room-file maintenance failed"
    ] == [
        (logged_type, level),
    ]
    assert not root.exists()


@pytest.mark.asyncio
async def test_maintenance_joins_active_batch_without_draining_pending_batches(
    web: Web,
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
            trash.trash_entry(root, access, entry_id=entry.entry_id, expected_etag=entry.etag)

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
    assert len(trash.list_trash(root, access)[0]) == 2
