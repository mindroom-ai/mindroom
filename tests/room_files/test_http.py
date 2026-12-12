"""Native HTTP behavior with authenticated sessions, live Matrix reads and real storage."""

from __future__ import annotations

import base64
import json
from typing import TYPE_CHECKING
from urllib.parse import quote, urlencode

import pytest

from mindroom.api.app_state import ensure_app_state
from mindroom.api.client_api import create_client_api_app
from mindroom.matrix.client_session import _RoomStateResponse
from mindroom.matrix.http_asgi import invoke_client_api_asgi
from mindroom.matrix.http_protocol import MAX_MXC_BODY_BYTES, HttpMatrixRequest
from mindroom.room_files import operations
from mindroom.room_files.models import MAX_FILE_BYTES, MAX_INLINE_BYTES, MAX_PATH_BYTES, MAX_TREE_DEPTH, RoomAccess
from tests.room_files.http_support import BASE
from tests.room_files.support import ALICE, BOB, OTHER_ROOM, ROOM, event, plaintext
from tests.support.matrix_http import matrix_identity

if TYPE_CHECKING:
    from tests.room_files.http_support import Web


def test_session_membership_and_plaintext_status(web: Web) -> None:
    """The session and live member guards run before asking Matrix about encryption or touching storage."""
    assert web.client.get(f"{BASE}/status").status_code == 401
    web.matrix.members.pop(BOB)
    forbidden = web.client.get(f"{BASE}/status", headers=web.headers(BOB))
    assert forbidden.status_code == 403
    assert forbidden.json()["code"] == "not_joined"
    assert web.matrix.state_reads == 0
    assert not web.paths.storage_root.exists()
    web.matrix.state = plaintext(power={"users": {ALICE: 50}})
    response = web.client.get(f"{BASE}/status", headers=web.headers())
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


def test_encrypted_room_disables_json_raw_upload_and_issued_tickets(web: Web) -> None:
    """Turning on encryption after files exist immediately disables every access mechanism."""
    created = web.create()
    entry = f"{BASE}/entries/{created['entry_id']}"
    ticket = web.ticket(created["entry_id"])
    web.matrix.state = _RoomStateResponse.from_dict(
        [event("m.room.create", {}), event("m.room.encryption", {}, "anything")],
        ROOM,
    )
    status = web.client.get(f"{BASE}/status", headers=web.headers())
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
        web.client.get(BASE, headers=web.headers()),
        web.client.get(f"{entry}/content", headers=web.headers()),
        web.client.post(f"{BASE}/upload", headers=web.headers(), params={"name": "other"}, content=b"x"),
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
def test_unreadable_auth_state_is_503_and_does_not_create_storage(web: Web, scenario: str) -> None:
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
    response = web.client.get(f"{BASE}/status", headers=web.headers())
    assert response.status_code == 503
    assert response.json()["code"] == (
        "room_access_unavailable" if scenario == "membership-offline" else "encryption_state_unavailable"
    )
    assert not web.paths.storage_root.exists()


def test_json_tree_version_and_trash_round_trip(web: Web) -> None:
    """Exercise create/read/update, pagination, both forms of restore, and purge with real guards."""
    headers = web.headers()
    folder = web.client.post(f"{BASE}/folders", headers=headers, json={"name": "Café"})
    assert folder.status_code == 201
    folder_id = folder.json()["entry_id"]
    data = b"invalid utf8 \xff\x00"
    first = web.create(base64.b64encode(data).decode(), encoding="base64", parent_id=folder_id)
    endpoint = f"{BASE}/entries/{first['entry_id']}"
    listing = web.client.get(BASE, headers=headers, params={"recursive": True, "limit": 1}).json()
    assert [r["entry_id"] for r in listing["entries"]] == [folder_id]
    listing = web.client.get(
        BASE,
        headers=headers,
        params={"recursive": True, "cursor": listing["next_cursor"]},
    ).json()
    assert listing == {"entries": [first], "next_cursor": None}
    assert web.client.get(f"{BASE}/resolve", headers=headers, params={"path": "CAFE\u0301/TEST.txt"}).json() == first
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
    assert web.client.get(f"{BASE}/trash", headers=headers).json() == {"entries": [trashed], "next_cursor": None}
    trash_url = f"{BASE}/trash/{first['entry_id']}"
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
    assert web.client.get(f"{BASE}/trash", headers=headers).json()["entries"] == []


def test_inline_size_encoding_and_cross_room_ids(web: Web) -> None:
    """Reject invalid encoding and inline overflow; real IDs cannot open entries in a different room."""
    headers = web.headers()
    invalid = web.client.post(
        f"{BASE}/entries",
        headers=headers,
        json={"name": "bad", "encoding": "base64", "content": "!"},
    )
    assert invalid.status_code == 400
    assert invalid.json()["code"] == "invalid_encoding"
    over = web.client.post(
        f"{BASE}/entries",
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
@pytest.mark.parametrize("stem", ["a:!" + "a" * 28, "ΐ" * 15 + "a"], ids=["ascii", "expanding-casefold"])
async def test_recursive_cursor_round_trips_at_matrix_http_limits(web: Web, stem: str) -> None:
    """The cursor for a maximum-depth, maximum-length path fits unchanged in the next Matrix query."""
    root = web.paths.storage_root
    access = RoomAccess(ROOM, ALICE, True, False)
    parent_id = None
    for _ in range(MAX_TREE_DEPTH - 1):
        parent_id = operations.create_folder(root, access, name=stem, parent_id=parent_id).entry_id
    first = operations.create_file(root, access, name=stem + "a", content_bytes=b"", parent_id=parent_id)
    second = operations.create_file(root, access, name=stem + "b", content_bytes=b"", parent_id=parent_id)
    last = operations.create_file(root, access, name="last.txt", content_bytes=b"")
    assert len(first.path.encode()) == MAX_PATH_BYTES
    assert first.path.count("/") + 1 == MAX_TREE_DEPTH
    app = create_client_api_app(web.app)

    async def list_page(request_id: str, **params: str | int) -> dict:
        request = HttpMatrixRequest.from_content(
            {
                "v": 1,
                "request_id": request_id,
                "method": "GET",
                "path": f"/api/rooms/{quote(ROOM, safe='')}/files",
                "query": urlencode({"recursive": "true", **params}),
            },
        )
        status, _, body = await invoke_client_api_asgi(
            app,
            request=request,
            body=b"",
            authenticated_user=matrix_identity(ALICE),
            timeout_seconds=request.timeout_seconds,
            max_response_bytes=MAX_MXC_BODY_BYTES,
            reserve_response_bytes=lambda _: True,
        )
        assert status == 200, body
        return json.loads(body)

    page = await list_page("room-file-page-1", limit=MAX_TREE_DEPTH)
    assert len(page["entries"]) == MAX_TREE_DEPTH
    assert page["entries"][-1]["entry_id"] == first.entry_id
    assert page["next_cursor"]
    next_page = await list_page("room-file-page-2", cursor=page["next_cursor"])
    assert [entry["entry_id"] for entry in next_page["entries"]] == [second.entry_id, last.entry_id]
    assert next_page["next_cursor"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", ["utf-8", "base64"])
async def test_inline_content_fits_matrix_http_response(web: Web, encoding: str) -> None:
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


def test_read_only_actor_cannot_change_files_or_moderate_trash(web: Web) -> None:
    """A joined actor with insufficient post power can read, not write or purge others' entries."""
    web.matrix.state = plaintext(power={"events_default": 1, "users": {ALICE: 1}})
    created = web.create()
    endpoint = f"{BASE}/entries/{created['entry_id']}"
    headers = web.headers(BOB)
    assert web.client.get(endpoint, headers=headers).status_code == 200
    assert (
        web.client.delete(endpoint, headers=headers, params={"expected_etag": created["etag"]}).json()["code"]
        == "write_forbidden"
    )
    trashed = web.client.delete(endpoint, headers=web.headers(), params={"expected_etag": created["etag"]}).json()
    purge = web.client.delete(
        f"{BASE}/trash/{created['entry_id']}",
        headers=headers,
        params={"expected_etag": trashed["etag"]},
    )
    assert purge.status_code == 403
    assert purge.json()["code"] == "purge_forbidden"
