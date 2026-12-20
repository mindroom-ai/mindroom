"""Tests for MindRoom-specific Matrix client behavior."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sqlite3
import ssl
import stat
from collections.abc import Iterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager, nullcontext, suppress
from json import scanner
from threading import Barrier
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, Mock, patch
from uuid import UUID

import aiohttp
import nio
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from fastapi.testclient import TestClient
from nio.durable import DurableSyncConfig, open_durable_sync
from nio.durable.transport import Transport
from nio.store.database import DefaultStore, SqliteStore
from structlog.testing import capture_logs
from yarl import URL

from mindroom.api import config_lifecycle, main
from mindroom.constants import (
    ACTING_REQUESTER_KEY,
    CONFIG_CONFIRMATION_REACTION_KEY,
    TURN_RESTRICTIONS_KEY,
    VISIBLE_ROUTER_VOICE_ECHO_KEY,
    RuntimePaths,
    resolve_runtime_paths,
)
from mindroom.event_journal.models import IngestionConsumer
from mindroom.event_journal.store import EventJournalStore
from mindroom.hooks.sender import send_matrix_message
from mindroom.matrix import _owned_session, client_session, server_features
from mindroom.matrix.client_delivery import send_frozen_outcome, send_message_result, send_room_event_result
from mindroom.matrix.client_session import (
    MatrixRoomSendAbortedError,
    MatrixToDeviceSendAbortedError,
    MindRoomAsyncClient,
    PermanentMatrixStartupError,
    _MatrixTransportShutdownError,
    create_matrix_http_client,
    login_flows,
    matrix_client_config,
)
from mindroom.matrix.history_visibility import read_authorization_room_state
from mindroom.matrix.large_messages import MatrixSidecarUploadError, prepare_large_message, upload_json_sidecar
from mindroom.matrix.provenance import FrozenContent, TurnOutput, stamped
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT, TurnSource
from mindroom.matrix_content_keys import STREAM_STATUS_KEY
from mindroom.tool_system.context_scope import tool_runtime_context
from mindroom.turn_restrictions import (
    AUTOMATION_WRITE_CAPABILITY,
    SLACK_WRITE_CAPABILITY,
    GitHubPRScope,
    TurnRestrictions,
)
from tests.runtime_fixture_helpers import make_matrix_client_mock
from tests.support.delivery import legacy_default_store_client
from tests.support.matrix_http import matrix_http_client, matrix_identity

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

_CLIENT_SESSIONS_HEALTH_PATH = "/api/client-sessions/health"
_CLIENT_ORIGIN = "https://chat.example.org"
_STRICT_FEATURE = server_features.STRICT_FILTERED_STATE_FEATURE


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_strict_filtered_state_discovery")
@pytest.mark.parametrize("initial", [True, False, None])
async def test_strict_state_capability_ttl_and_url_normalization(
    monkeypatch: pytest.MonkeyPatch,
    initial: bool | None,
) -> None:
    """Both definitive answers live for ten minutes; a failed check recovers in thirty seconds."""
    url = "https://matrix.example.org"
    now = 100.0
    monkeypatch.setattr(server_features, "monotonic", lambda: now)
    fetch = AsyncMock(
        side_effect=[None if initial is None else {_STRICT_FEATURE: initial}, {_STRICT_FEATURE: not initial}],
    )
    monkeypatch.setattr(server_features, "homeserver_unstable_features", fetch)

    assert await server_features.homeserver_supports_strict_filtered_state(url + "///") is bool(initial)
    expires_at = now + (30 if initial is None else 600)
    now = expires_at - 0.01
    assert await server_features.homeserver_supports_strict_filtered_state(url) is bool(initial)
    assert [args.args for args in fetch.await_args_list] == [(url,)]
    now = expires_at
    assert await server_features.homeserver_supports_strict_filtered_state(url) is (not initial)
    assert fetch.await_count == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_strict_filtered_state_discovery")
async def test_strict_state_capability_evicts_the_least_recently_used_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hit refreshes LRU order; inserting the 65th URL evicts the next-oldest entry."""
    fetch = AsyncMock(return_value={_STRICT_FEATURE: True})
    monkeypatch.setattr(server_features, "homeserver_unstable_features", fetch)
    supports = server_features.homeserver_supports_strict_filtered_state
    urls = [f"https://matrix-{n}.example.org" for n in range(65)]
    for url in [*urls[:64], urls[0], urls[64], urls[0], urls[1]]:
        assert await supports(url)
    assert [args.args[0] for args in fetch.await_args_list] == [*urls, urls[1]]
    server_features.clear_strict_filtered_state_cache()
    assert await supports(urls[0])
    assert fetch.await_count == 67


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_strict_filtered_state_discovery")
async def test_strict_state_probe_survives_a_waiter_cancelling(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first caller does not own the singleflight task or cancel other callers' result."""
    url = "https://matrix.example.org"
    started, release = asyncio.Event(), asyncio.Event()

    async def probe(_url: str, **_kwargs: object) -> dict[str, bool]:
        started.set()
        await release.wait()
        return {_STRICT_FEATURE: True}

    fetch = AsyncMock(side_effect=probe)
    monkeypatch.setattr(server_features, "homeserver_unstable_features", fetch)
    supports = server_features.homeserver_supports_strict_filtered_state
    first = asyncio.create_task(supports(url))
    async with asyncio.timeout(5):
        await started.wait()
        second = asyncio.create_task(supports(url + "/"))
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        release.set()
        assert await second
        assert await supports(url)
    fetch.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_strict_filtered_state_discovery")
async def test_strict_state_cold_probes_are_not_shared_across_event_loops(monkeypatch: pytest.MonkeyPatch) -> None:
    """While the same URL is still cold, each loop can run its own probe."""
    both_started = Barrier(2, timeout=5)
    loops: list[asyncio.AbstractEventLoop] = []

    async def probe(_url: str, **_kwargs: object) -> dict[str, bool]:
        loops.append(asyncio.get_running_loop())
        await asyncio.to_thread(both_started.wait)
        return {_STRICT_FEATURE: True}

    async def discover() -> bool:
        return await server_features.homeserver_supports_strict_filtered_state("https://matrix.example.org")

    monkeypatch.setattr(server_features, "homeserver_unstable_features", probe)
    assert all(await asyncio.gather(discover(), asyncio.to_thread(lambda: asyncio.run(discover()))))
    assert len(loops) == 2
    assert loops[0] is not loops[1]


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_strict_filtered_state_discovery")
async def test_strict_state_discovery_prepares_headers_and_forwards_ssl(monkeypatch: pytest.MonkeyPatch) -> None:
    """Discovery forwards the client's TLS configuration and routing headers but never Authorization."""
    received: list[tuple[str | None, str | None]] = []

    class Headers(dict[str, str]):
        async def prepare(self) -> None:
            self["X-Proxy"] = "prepared"

    async def versions(request: web.Request) -> web.Response:
        received.append((request.headers.get("X-Proxy"), request.headers.get("Authorization")))
        return web.json_response({"unstable_features": {_STRICT_FEATURE: True}})

    app = web.Application()
    app.router.add_get("/_matrix/client/versions", versions)
    config = nio.AsyncClientConfig(custom_headers=Headers({"aUtHoRiZaTiOn": "not-for-discovery"}))
    tls = ssl.create_default_context()
    async with TestServer(app) as server:
        url = str(server.make_url(""))
        client = MindRoomAsyncClient(url, "@bot:localhost", config=config, ssl=tls)
        client.access_token = "token"  # noqa: S105
        send = AsyncMock(return_value=nio.RoomGetStateError("unused test state"))
        monkeypatch.setattr(client, "_send", send)
        with patch.object(aiohttp.ClientSession, "get", autospec=True, side_effect=aiohttp.ClientSession.get) as get:
            await client.room_get_authorization_state("!room:localhost")
            features = await server_features.homeserver_unstable_features(
                url,
                failure_message="versions failed",
                ssl=False,
                headers={"AUTHORIZATION": "also-private", "X-Proxy": "static"},
            )
    assert features == {_STRICT_FEATURE: True}
    assert received == [("prepared", None), ("static", None)]
    assert [args.kwargs["ssl"] for args in get.call_args_list] == [tls, False]
    assert get.call_args_list[0].kwargs["headers"] == {"X-Proxy": "prepared"}
    send.assert_awaited_once()


@pytest.mark.asyncio
async def test_unstable_features_remain_uncached_bounded_and_do_not_follow_redirects() -> None:
    """The raw /versions reader keeps its existing freshness, redirect and body limits."""
    bodies = iter(
        [
            web.Response(status=302, headers={"Location": "/redirect"}),
            web.json_response({"padding": "x" * 16384}),
            web.json_response({"unstable_features": {_STRICT_FEATURE: True}}),
            web.json_response({"unstable_features": {_STRICT_FEATURE: False}}),
        ],
    )

    async def versions(_request: web.Request) -> web.Response:
        return next(bodies)

    app = web.Application()
    app.router.add_get("/_matrix/client/versions", versions)
    app.router.add_get("/redirect", versions)
    async with TestServer(app) as server:
        url = str(server.make_url(""))
        actual = [
            await server_features.homeserver_unstable_features(url, failure_message="versions failed") for _ in range(4)
        ]
    assert actual == [None, None, {_STRICT_FEATURE: True}, {_STRICT_FEATURE: False}]


@pytest.mark.asyncio
async def test_unstable_features_treat_deeply_nested_json_as_discovery_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """A response under the byte limit can still be too deeply nested to parse."""
    # The C accelerator can accept this nesting depth. Use the stdlib's Python scanner to exercise the failure.
    decoder = json.JSONDecoder()
    decoder.scan_once = scanner.py_make_scanner(decoder)
    monkeypatch.setattr(server_features, "json", SimpleNamespace(loads=lambda body: decoder.decode(body.decode())))

    async def versions(_request: web.Request) -> web.Response:
        return web.Response(text="[" * 2000 + "]" * 2000, content_type="application/json")

    app = web.Application()
    app.router.add_get("/_matrix/client/versions", versions)
    async with TestServer(app) as server:
        features = await server_features.homeserver_unstable_features(
            str(server.make_url("")),
            failure_message="versions failed",
        )
    assert features is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_strict_filtered_state_discovery")
async def test_shared_authorization_reader_uses_only_full_state_on_mock_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Neither mock specs nor synthetic instance attributes opt a client into discovery."""
    probe = AsyncMock()
    monkeypatch.setattr(server_features, "homeserver_unstable_features", probe)
    room_id = "!room:localhost"
    response = nio.RoomGetStateResponse([], room_id)
    for client in (
        make_matrix_client_mock(),
        AsyncMock(spec=nio.AsyncClient),
        MagicMock(spec=MindRoomAsyncClient),
        AsyncMock(),
        SimpleNamespace(),
    ):
        client.homeserver = "https://matrix.example.org"
        client.room_get_state = AsyncMock(return_value=response)
        client.room_get_filtered_state = AsyncMock(side_effect=AssertionError("instance-only strict reader"))
        client.room_get_authorization_state = AsyncMock(
            side_effect=AssertionError("instance-only authorization reader"),
        )
        assert await read_authorization_room_state(client, room_id) is response
        client.room_get_state.assert_awaited_once_with(room_id)
    probe.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("homeserver", [None, "not-a-homeserver"])
async def test_authorization_state_skips_discovery_without_http_homeserver(
    monkeypatch: pytest.MonkeyPatch,
    homeserver: str | None,
) -> None:
    """A client with no usable URL still delegates to its normal state reader."""
    discovery = AsyncMock()
    monkeypatch.setattr(client_session, "homeserver_supports_strict_filtered_state", discovery)
    client = MindRoomAsyncClient("https://matrix.example.org", "@bot:localhost")
    client.homeserver = homeserver
    client.access_token = "token"  # noqa: S105
    room_id = "!room:localhost"
    full_state = AsyncMock(return_value=nio.RoomGetStateResponse([], room_id))
    monkeypatch.setattr(client, "room_get_state", full_state)
    assert await client.room_get_authorization_state(room_id) is full_state.return_value
    full_state.assert_awaited_once_with(room_id)
    discovery.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["wrong-room", "redirect-history"])
async def test_strict_state_rejects_inconsistent_success_metadata(
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """A valid-looking snapshot for another room or reached by a redirect is not authoritative."""
    monkeypatch.setattr(client_session, "homeserver_supports_strict_filtered_state", AsyncMock(return_value=True))
    client = MindRoomAsyncClient("https://matrix.example.org", "@bot:localhost")
    client.access_token = "token"  # noqa: S105
    room_id = "!room:localhost"
    response = client_session._RoomStateResponse(
        [{"type": "m.room.create", "state_key": "", "content": {}}],
        "!other:localhost" if failure == "wrong-room" else room_id,
    )
    transport = Mock(
        spec=aiohttp.ClientResponse,
        status=200,
        history=(Mock(),) if failure == "redirect-history" else (),
    )
    response.transport_response = transport
    monkeypatch.setattr(client, "_send", AsyncMock(return_value=response))
    error = await client.room_get_authorization_state(room_id)
    assert isinstance(error, nio.RoomGetStateError)
    assert (error.room_id, error.http_status, error.transport_response) == (room_id, 200, transport)


def test_client_sessions_health_is_public_and_independent_of_matrix_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """The direct probe succeeds without credentials or reading Matrix sync health."""
    sync_health = Mock(side_effect=AssertionError("The liveness probe must not read Matrix sync health"))
    monkeypatch.setattr(main, "get_matrix_sync_health_snapshot", sync_health)

    response = TestClient(main.app, base_url="https://mindroom.example.org").get(_CLIENT_SESSIONS_HEALTH_PATH)

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {"status": "ok", "service": "mindroom"}
    assert response.headers["cache-control"] == "no-store"
    sync_health.assert_not_called()


@pytest.mark.parametrize(("origin", "allowed"), [(_CLIENT_ORIGIN, True), ("https://other.example.org", False)])
def test_client_sessions_health_cors(
    origin: str,
    allowed: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simple cross-origin GETs use the client allowlist without enabling credentials."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"MINDROOM_COMPUTER_ALLOWED_ORIGINS": json.dumps([_CLIENT_ORIGIN])},
    )
    monkeypatch.setattr(config_lifecycle.require_api_state(main.app).snapshot, "runtime_paths", paths)

    client = TestClient(main.app, base_url="https://mindroom.example.org")
    response = client.get(_CLIENT_SESSIONS_HEALTH_PATH, headers={"Origin": origin, "Accept": "application/json"})

    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == (origin if allowed else None)
    assert "access-control-allow-credentials" not in response.headers


def test_client_sessions_health_is_not_exposed_over_matrix_http() -> None:
    """Even authenticated Matrix HTTP callers cannot reach the direct probe."""
    client = matrix_http_client(main.client_api_app, matrix_identity("@alice:example.org"))
    assert client.get(_CLIENT_SESSIONS_HEALTH_PATH).status_code == 404


@pytest.mark.parametrize(
    ("visibility", "timestamp"),
    [("joined", None), ("joined", True), ("joined", "42"), (None, 42), ("", 42), ([], 42)],
)
def test_malformed_history_visibility_flags_the_room_state_read(visibility: object, timestamp: object) -> None:
    """Losing a malformed history policy must not turn it into default shared history."""
    event = {
        "type": "m.room.history_visibility",
        "state_key": "",
        "sender": "@admin:localhost",
        "event_id": "$policy",
        "content": {"history_visibility": visibility},
    }
    if timestamp is not None:
        event["origin_server_ts"] = timestamp
    result = client_session._RoomStateResponse.from_dict([event], "!room:localhost")
    assert isinstance(result, client_session._RoomStateResponse)
    assert result.has_invalid_history_state
    assert result.events == ([event] if timestamp == 42 else [])
    assert result.room_id == "!room:localhost"


@pytest.mark.parametrize(
    ("event_type", "content"),
    [("m.room.create", {"predecessor": []}), ("m.room.tombstone", {"replacement_room": 3}), (None, None)],
)
def test_room_state_decoder_flags_unusable_upgrade_state(event_type: str | None, content: object) -> None:
    """Malformed authorization state does not prevent other readers from using the snapshot."""
    source = {
        "type": "org.example.state",
        "state_key": "custom",
        "sender": "@admin:localhost",
        "event_id": "$custom",
        "origin_server_ts": 1,
        "content": {"custom": [1, 2]},
    }
    result = client_session._RoomStateResponse.from_dict([source], "!room:localhost")
    assert isinstance(result, client_session._RoomStateResponse)
    assert not result.has_invalid_history_state
    assert result.events == [source]
    invalid = None if event_type is None else {**source, "type": event_type, "state_key": "", "content": content}
    result = client_session._RoomStateResponse.from_dict([source, invalid, {"state_key": "unknown"}], "!room:localhost")
    assert isinstance(result, client_session._RoomStateResponse)
    assert result.has_invalid_history_state
    assert result.events == ([source] if invalid is None else [source, invalid])


def test_room_state_decoder_accepts_v12_upgrade_redaction_and_historical_ids() -> None:
    """Room v12 predecessors need no event ID and redaction may erase a tombstone body."""
    events = [
        {"type": "m.room.create", "state_key": "", "content": {"predecessor": {"room_id": "!old:localhost"}}},
        {"type": "m.room.tombstone", "state_key": "", "content": {}},
        {"type": "m.room.member", "state_key": "@a!b:example.org", "content": {"membership": "join"}},
        {"type": "m.room.history_visibility", "state_key": "not-policy", "content": {"invalid": True}},
    ]
    state = [
        {"sender": "@Alice:example.org", "event_id": f"$event{index}", "origin_server_ts": index, **event}
        for index, event in enumerate(events)
    ]
    result = client_session._RoomStateResponse.from_dict(state, "!room:localhost")
    assert isinstance(result, nio.RoomGetStateResponse)
    assert not result.has_invalid_history_state
    assert result.events == state


def _runtime_paths(tmp_path: Path) -> RuntimePaths:
    return RuntimePaths(
        config_path=tmp_path / "config.yaml",
        config_dir=tmp_path,
        env_path=tmp_path / ".env",
        storage_root=tmp_path / "data",
    )


_TOOL_POLICY = TurnRestrictions(
    frozenset({AUTOMATION_WRITE_CAPABILITY}),
    GitHubPRScope("source", "@asker:example.org", "agent", "!room:example.org", "$thread", "a" * 64),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("pre_upgrade", [False, True])
async def test_frozen_send_replays_original_provenance_inside_a_different_tool_turn(pre_upgrade: bool) -> None:
    """The publisher must not rewrite payloads already frozen under a transaction ID."""
    room_id = "!room:example.org"
    client = MindRoomAsyncClient("https://example.org", "@mindroom_agent:example.org")
    client.rooms[room_id] = nio.MatrixRoom(room_id, client.user_id)
    content = {"body": "already prepared", "msgtype": "m.text"}
    if not pre_upgrade:
        content = stamped(content, TurnOutput(TurnRestrictions(frozenset({SLACK_WRITE_CAPABILITY}))))
    with (
        patch.object(nio.AsyncClient, "room_send", new_callable=AsyncMock) as parent_send,
        tool_runtime_context(SimpleNamespace(turn_restrictions=_TOOL_POLICY)),
    ):
        parent_send.return_value = nio.RoomSendResponse("$sent", room_id)
        await send_frozen_outcome(client, room_id, FrozenContent(content), transaction_id="tx")

    parent_send.assert_awaited_once_with(
        room_id=room_id,
        message_type="m.room.message",
        content=content,
        tx_id="tx",
        ignore_unverified_devices=True,
    )


@pytest.mark.asyncio
async def test_scoped_room_send_refuses_a_wire_type_change_at_transport() -> None:
    """A transaction pinned to plaintext must not start a PUT if nio instead prepared encrypted content."""
    room_id = "!room:example.org"
    client = MindRoomAsyncClient("https://example.org", "@mindroom_agent:example.org")
    request = AsyncMock()
    client.client_session = Mock(spec=aiohttp.ClientSession, closed=False, request=request)
    method, path, data = nio.Api.room_send("", room_id, "m.room.encrypted", {}, "tx")
    with (
        client.scoped_room_send(room_id, "tx", lambda: True, wire_event_type="m.room.message"),
        pytest.raises(MatrixRoomSendAbortedError),
    ):
        await client.send(method, path, data)
    request.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("veto", ["outer-validator", "sync-after-validator", "wire-conflict", "unrelated"])
async def test_nested_room_send_retains_matching_authority(veto: str) -> None:
    """A nested scope can add checks, but cannot replace any matching transport fence."""
    received: list[str] = []

    async def record(request: web.Request) -> web.Response:
        received.append(request.path)
        return web.json_response({})

    app = web.Application()
    app.router.add_put("/{path:.*}", record)
    allowed = True

    async def outer_validator() -> None:
        if veto == "outer-validator":
            msg = "revoked"
            raise RuntimeError(msg)

    async def revoke() -> None:
        nonlocal allowed
        allowed = False

    later = AsyncMock()
    async with TestServer(app) as server:
        client = MindRoomAsyncClient(str(server.make_url("")), "@agent:localhost")
        try:
            outer_room = "!other:localhost" if veto == "unrelated" else _ROOM_ID
            outer_wire = "m.room.message" if veto in {"wire-conflict", "unrelated"} else None
            method, path, data = nio.Api.room_send("", _ROOM_ID, "m.room.encrypted", {}, "tx")
            with (
                client.scoped_room_send(
                    outer_room,
                    "tx",
                    lambda: allowed,
                    wire_event_type=outer_wire,
                    validate_send=outer_validator,
                ),
                client.scoped_room_send(
                    _ROOM_ID,
                    "tx",
                    None,
                    wire_event_type="m.room.encrypted",
                    validate_send=revoke if veto == "sync-after-validator" else None,
                ),
                client.scoped_room_send(_ROOM_ID, "tx", None, validate_send=later),
            ):
                if veto == "unrelated":
                    response = await client.send(method, path, data)
                    response.release()
                else:
                    with pytest.raises(MatrixRoomSendAbortedError):
                        await client.send(method, path, data)
        finally:
            await client.close()
    if veto == "unrelated":
        assert len(received) == 1
        later.assert_awaited_once()
    else:
        assert not received
        later.assert_not_awaited()


@pytest.mark.asyncio
async def test_publisher_keeps_oversized_preview_and_sidecar_provenance_consistent() -> None:
    """An active tool scope cannot add policy to a preview after the publisher uploads its JSON."""
    client = MindRoomAsyncClient("https://example.org", "@mindroom_agent:example.org")
    client.rooms[_ROOM_ID] = nio.MatrixRoom(_ROOM_ID, client.user_id)
    provenance = TurnOutput(TurnRestrictions(frozenset({SLACK_WRITE_CAPABILITY})), "@asker:example.org")
    content = {"msgtype": "m.text", "body": "long text " * 7000}
    mxc = "mxc://example.org/sidecar"
    with (
        patch.object(nio.AsyncClient, "room_send", return_value=nio.RoomSendResponse("$sent", _ROOM_ID)) as room_send,
        patch(
            "mindroom.matrix.large_messages.upload_media_bytes",
            return_value=(nio.UploadResponse(mxc), None),
        ) as upload,
        tool_runtime_context(SimpleNamespace(turn_restrictions=_TOOL_POLICY)),
    ):
        delivered = await send_message_result(client, _ROOM_ID, content, provenance=provenance)

    assert delivered is not None
    sidecar = json.loads(upload.await_args.args[1])
    assert sidecar == stamped(content, provenance)
    preview = room_send.await_args.kwargs["content"]
    assert preview["url"] == mxc
    assert preview["body"] != sidecar["body"]
    for key in (TURN_RESTRICTIONS_KEY, ACTING_REQUESTER_KEY):
        assert preview[key] == sidecar[key]


@pytest.mark.asyncio
@pytest.mark.parametrize("provenance", [SYSTEM_OUTPUT, TurnSource(_TOOL_POLICY)], ids=["system", "bound-source"])
async def test_hook_publisher_keeps_explicit_source_provenance_during_a_restricted_turn(provenance: TurnSource) -> None:
    """A hook's explicit authority is the only source of policy, even during a restricted tool turn."""
    client = MindRoomAsyncClient("https://example.org", "@mindroom_agent:example.org")
    client.rooms[_ROOM_ID] = nio.MatrixRoom(_ROOM_ID, client.user_id)
    with (
        patch.object(nio.AsyncClient, "room_send", return_value=nio.RoomSendResponse("$sent", _ROOM_ID)) as room_send,
        tool_runtime_context(SimpleNamespace(turn_restrictions=_TOOL_POLICY)),
    ):
        assert await send_matrix_message(client, _ROOM_ID, _MESSAGE, provenance=provenance) is not None

    room_send.assert_awaited_once()
    assert room_send.await_args.kwargs["content"] == stamped(_MESSAGE, provenance)


def test_encryption_exposes_only_mindroom_recovery_markers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Encrypted events expose recovery markers but no private message fields."""
    relation = {"event_id": "$original:example.org", "rel_type": "m.replace"}

    def fake_encrypt(
        _client: nio.AsyncClient,
        _room_id: str,
        _message_type: str,
        _content: dict[Any, Any],
    ) -> tuple[str, dict[str, Any]]:
        return "m.room.encrypted", {
            "algorithm": "m.megolm.v1.aes-sha2",
            "ciphertext": "encrypted payload",
            "m.relates_to": relation,
        }

    monkeypatch.setattr(nio.AsyncClient, "encrypt", fake_encrypt)
    client = MindRoomAsyncClient("https://example.org", "@mindroom_agent:example.org")

    message_type, encrypted_content = client.encrypt(
        "!room:example.org",
        "m.room.message",
        {
            "body": "private answer text",
            "m.mentions": {"user_ids": ["@private:example.org"]},
            "msgtype": "m.notice",
            STREAM_STATUS_KEY: "streaming",
            VISIBLE_ROUTER_VOICE_ECHO_KEY: True,
            CONFIG_CONFIRMATION_REACTION_KEY: "$reaction",
        },
    )

    assert message_type == "m.room.encrypted"
    assert encrypted_content == {
        "algorithm": "m.megolm.v1.aes-sha2",
        "ciphertext": "encrypted payload",
        "m.relates_to": relation,
        STREAM_STATUS_KEY: "streaming",
        VISIBLE_ROUTER_VOICE_ECHO_KEY: True,
        CONFIG_CONFIRMATION_REACTION_KEY: "$reaction",
    }


def test_encryption_does_not_add_metadata_to_ordinary_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ordinary encrypted messages retain nio's standard envelope."""

    def fake_encrypt(
        _client: nio.AsyncClient,
        _room_id: str,
        _message_type: str,
        _content: dict[Any, Any],
    ) -> tuple[str, dict[str, str]]:
        return "m.room.encrypted", {"ciphertext": "encrypted payload"}

    monkeypatch.setattr(nio.AsyncClient, "encrypt", fake_encrypt)
    client = MindRoomAsyncClient("https://example.org", "@mindroom_agent:example.org")

    _, encrypted_content = client.encrypt(
        "!room:example.org",
        "m.room.message",
        {"body": "private answer text", "msgtype": "m.text"},
    )

    assert encrypted_content == {"ciphertext": "encrypted payload"}


def test_explicit_zero_one_time_key_count_requests_replenishment(
    tmp_path: Path,
) -> None:
    """A drained server OTK pool must make nio upload replacement keys."""
    user_id = "@agent:example.org"
    client = MindRoomAsyncClient(
        "https://example.org",
        user_id,
        device_id="AGENTDEVICE",
        store_path=str(tmp_path),
    )
    client.restore_login(user_id, "AGENTDEVICE", "access-token")
    client.load_store()
    assert client.olm is not None
    client.olm.account.shared = True
    client.olm.uploaded_key_count = 50

    response = nio.SyncResponse(
        next_batch="next",
        rooms=nio.Rooms(invite={}, join={}, leave={}),
        device_key_count=nio.DeviceOneTimeKeyCount(curve25519=7, signed_curve25519=0),
        device_list=nio.DeviceList(changed=[], left=[]),
        to_device_events=[],
        presence_events=[],
        account_data_events=[],
    )
    client._handle_olm_events(response)

    assert client.olm.uploaded_key_count == 0
    assert client.should_upload_keys


def test_matrix_client_config_copies_custom_http_headers() -> None:
    """Caller-owned secrets cannot mutate a running client's request headers."""
    headers = {"X-Access-Client": "test-secret"}

    config = matrix_client_config(http_headers=headers)
    headers.clear()

    assert config.custom_headers == {"X-Access-Client": "test-secret"}


def test_matrix_client_config_enables_sync_token_storage() -> None:
    """MindRoom clients persist their ordinary Classic sync cursor."""
    config = matrix_client_config()

    assert config.store_sync_tokens is True


_ROOM_ID = "!room:example.org"
_MESSAGE = {"msgtype": "m.text", "body": "hello"}


@pytest.mark.asyncio
async def test_matrix_requests_give_up_on_a_homeserver_that_stays_down(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An event lookup and a send end in an error instead of retrying forever, after outlasting a one-minute restart."""
    waits: list[float] = []
    nio_wait = nio.AsyncClient.get_timeout_retry_wait_time

    async def skip_wait(client: nio.AsyncClient, got_timeouts: int) -> float:
        waits.append(await nio_wait(client, got_timeouts))
        return 0.0

    monkeypatch.setattr(nio.AsyncClient, "get_timeout_retry_wait_time", skip_wait)
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        port = closed.getsockname()[1]
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    client = create_matrix_http_client(f"http://127.0.0.1:{port}", runtime_paths, "@mindroom_agent:example.org")
    client.access_token = "token"  # noqa: S105

    try:
        async with asyncio.timeout(5):
            with pytest.raises(aiohttp.ClientConnectionError):
                await client.room_get_event(_ROOM_ID, "$event")
            assert 60 < sum(waits) < 120
            waits.clear()
            assert (
                await send_room_event_result(client, _ROOM_ID, "m.room.message", _MESSAGE, provenance=SYSTEM_OUTPUT)
                is None
            )
            assert 60 < sum(waits) < 120
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_matrix_requests_give_up_on_a_homeserver_that_keeps_rate_limiting(tmp_path: Path) -> None:
    """An event lookup and a send return the 429 after a bounded number of tries instead of retrying forever."""
    attempts: list[str] = []

    async def rate_limited(request: web.Request) -> web.Response:
        attempts.append(request.path)
        return web.json_response(
            {"errcode": "M_LIMIT_EXCEEDED", "error": "Too many requests", "retry_after_ms": 1},
            status=429,
        )

    app = web.Application()
    app.router.add_route("*", "/{path:.*}", rate_limited)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    assert site._server is not None
    port = site._server.sockets[0].getsockname()[1]
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    client = create_matrix_http_client(f"http://127.0.0.1:{port}", runtime_paths, "@mindroom_agent:example.org")
    client.access_token = "token"  # noqa: S105

    try:
        async with asyncio.timeout(5):
            lookup = await client.room_get_event(_ROOM_ID, "$event")
            send = await send_room_event_result(client, _ROOM_ID, "m.room.message", _MESSAGE, provenance=SYSTEM_OUTPUT)
    finally:
        await client.close()
        await runner.cleanup()

    assert isinstance(lookup, nio.RoomGetEventError)
    assert isinstance(send, nio.RoomSendError)
    assert lookup.status_code == send.status_code == "M_LIMIT_EXCEEDED"
    assert len(attempts) == 2 * 21


@pytest.mark.asyncio
async def test_process_shutdown_transport_fence_stops_retry_before_session_recreation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An active request cannot reopen Matrix transport after the shutdown fence."""
    request_started = asyncio.Event()
    close_released_request = asyncio.Event()
    replacement_sessions: list[object] = []

    class ActiveSession:
        closed = False

        async def request(self, *_args: object, **_kwargs: object) -> object:
            request_started.set()
            await close_released_request.wait()
            message = "closed by orderly shutdown"
            raise aiohttp.ClientConnectionError(message)

        async def close(self) -> None:
            self.closed = True
            close_released_request.set()

    class ReplacementSession:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            replacement_sessions.append(self)
            self.connector = SimpleNamespace(connect=lambda: None)

        async def request(self, *_args: object, **_kwargs: object) -> object:
            message = "shutdown request reached a replacement session"
            raise AssertionError(message)

    monkeypatch.setattr("nio.client.async_client.ClientSession", ReplacementSession)
    client = MindRoomAsyncClient("https://example.org", "@mindroom_agent:example.org")
    client.client_session = ActiveSession()  # type: ignore[assignment]
    request = asyncio.create_task(
        client._send(nio.WhoamiResponse, "GET", "/_matrix/client/v3/account/whoami"),
    )
    await asyncio.wait_for(request_started.wait(), timeout=1.0)

    try:
        client.begin_process_shutdown_transport_fence()
        await client.close()
        with pytest.raises(RuntimeError, match="transport is fenced for process shutdown"):
            await asyncio.wait_for(request, timeout=1.0)
    finally:
        if not request.done():
            request.cancel()
        await asyncio.gather(request, return_exceptions=True)

    assert replacement_sessions == []


@pytest.mark.asyncio
@pytest.mark.parametrize("authorization_state", [False, True])
async def test_process_shutdown_transport_fence_stops_send_after_header_preparation(
    monkeypatch: pytest.MonkeyPatch,
    *,
    authorization_state: bool,
) -> None:
    """Header renewal cannot resume into a new request after shutdown starts."""
    prepare_started = asyncio.Event()
    release_prepare = asyncio.Event()
    replacement_sessions: list[object] = []

    class BlockingHeaders(Mapping[str, str]):
        async def prepare(self) -> None:
            prepare_started.set()
            await release_prepare.wait()

        def __getitem__(self, key: str) -> str:
            if key != "X-Test":
                raise KeyError(key)
            return "value"

        def __iter__(self) -> Iterator[str]:
            return iter(("X-Test",))

        def __len__(self) -> int:
            return 1

    class ReplacementSession:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            replacement_sessions.append(self)
            self.connector = SimpleNamespace(connect=lambda: None)

        async def request(self, *_args: object, **_kwargs: object) -> object:
            message = "shutdown request started after header preparation"
            raise AssertionError(message)

    monkeypatch.setattr("nio.client.async_client.ClientSession", ReplacementSession)
    discovery = AsyncMock(return_value=True)
    monkeypatch.setattr(client_session, "homeserver_supports_strict_filtered_state", discovery)
    client = MindRoomAsyncClient(
        "https://example.org",
        "@mindroom_agent:example.org",
        config=matrix_client_config(http_headers=BlockingHeaders()),
    )
    client.access_token = "token"  # noqa: S105
    request = asyncio.create_task(
        client.room_get_authorization_state("!room:localhost")
        if authorization_state
        else client.send("GET", "/_matrix/client/v3/account/whoami"),
    )
    await asyncio.wait_for(prepare_started.wait(), timeout=1.0)

    client.begin_process_shutdown_transport_fence()
    await client.close()
    release_prepare.set()

    with pytest.raises(RuntimeError, match="transport is fenced for process shutdown"):
        await asyncio.wait_for(request, timeout=1.0)
    assert replacement_sessions == []
    discovery.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_strict_filtered_state_discovery")
@pytest.mark.parametrize("concurrent_waiter", [False, True], ids=["only-fenced", "another-client-admitted"])
async def test_process_shutdown_transport_fence_before_queued_versions_probe(*, concurrent_waiter: bool) -> None:
    """A queued probe can start only on behalf of a client still admitted to transport."""
    probes: list[str] = []

    async def versions(request: web.Request) -> web.Response:
        probes.append(request.headers["X-Route"])
        return web.json_response({"unstable_features": {_STRICT_FEATURE: True}})

    async def state(request: web.Request) -> web.Response:
        assert "io.mindroom.types" in request.query
        return web.json_response(
            [
                {
                    "type": "m.room.create",
                    "state_key": "",
                    "sender": "@bot:localhost",
                    "event_id": "$create",
                    "origin_server_ts": 1,
                    "content": {},
                },
            ],
        )

    app = web.Application()
    app.router.add_get("/_matrix/client/versions", versions)
    app.router.add_get("/_matrix/client/v3/rooms/{room_id}/state", state)
    async with TestServer(app) as server, AsyncExitStack() as clients, asyncio.timeout(5):

        def make_client(route: str) -> MindRoomAsyncClient:
            client = MindRoomAsyncClient(
                str(server.make_url("")),
                "@bot:localhost",
                config=matrix_client_config(http_headers={"X-Route": route}),
            )
            client.access_token = "token"  # noqa: S105
            clients.push_async_callback(client.close)
            return client

        fenced, live = make_client("fenced"), make_client("live")
        with patch.object(aiohttp.ClientSession, "get", autospec=True, side_effect=aiohttp.ClientSession.get) as get:
            async with asyncio.TaskGroup() as tasks:
                first = tasks.create_task(fenced.room_get_authorization_state(_ROOM_ID))
                second = tasks.create_task(live.room_get_authorization_state(_ROOM_ID)) if concurrent_waiter else None
                # Let the reads queue/join discovery. Its new task runs after this continuation.
                await asyncio.sleep(0)
                fenced.begin_process_shutdown_transport_fence()
                first.cancel()

            assert first.cancelled()
            if second is None:
                get.assert_not_called()  # No hidden probe may still be traveling to the TestServer.
                assert probes == []
            else:
                assert isinstance(second.result(), nio.RoomGetStateResponse)
                assert probes == ["live"]

        # A skipped probe is not a negative capability result, and the live client's result is cached.
        assert isinstance(await live.room_get_authorization_state(_ROOM_ID), nio.RoomGetStateResponse)
        assert probes == ["live"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_timeout", "action", "expected"),
    [
        (0, "release", None),
        (0, "close", nio.LocalProtocolError),
        (0, "commit-error", sqlite3.OperationalError),
        (0, "fence", _MatrixTransportShutdownError),
        (None, "fence", _MatrixTransportShutdownError),
        (None, "fence-and-close", _MatrixTransportShutdownError),
    ],
)
async def test_send_binds_transport_and_waits_for_durability(
    monkeypatch: pytest.MonkeyPatch,
    request_timeout: float | None,
    action: str,
    expected: type[Exception] | None,
) -> None:
    """No transport path sends until commit finishes, and close cannot be bypassed by a new session."""
    release = asyncio.Event()

    async def make_durable() -> None:
        await release.wait()
        if action == "commit-error":
            msg = "SQLite commit failed"
            raise sqlite3.OperationalError(msg)

    request = AsyncMock(return_value=Mock(status=200))
    barrier = AsyncMock(side_effect=make_durable)
    monkeypatch.setattr(aiohttp.ClientSession, "request", request)
    client = MindRoomAsyncClient("https://example.org")
    monkeypatch.setattr(client, "_make_durable", barrier)
    sending = asyncio.create_task(client.send("GET", "/", timeout=request_timeout))
    try:
        await asyncio.sleep(0)
        barrier.assert_awaited_once()
        assert client.client_session is not None
        request.assert_not_awaited()
        if "fence" in action:
            client.begin_process_shutdown_transport_fence()
        if "close" in action:
            await client.close()
        release.set()
        with pytest.raises(expected) if expected is not None else nullcontext():
            assert (await sending).status == 200
        assert request.await_count == (1 if expected is None else 0)
        if "close" in action:
            assert client.client_session is None
    finally:
        sending.cancel()
        await asyncio.gather(sending, return_exceptions=True)
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("during_headers", [False, True], ids=["commit", "headers"])
@pytest.mark.parametrize("exit_scope", [False, True], ids=["denied", "scope-exited"])
@pytest.mark.parametrize("to_device", [False, True], ids=["room", "device"])
async def test_send_rechecks_live_scope_after_transport_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    during_headers: bool,
    exit_scope: bool,
    to_device: bool,
) -> None:
    """A suspended PUT cannot send with stale authority, even in a task that inherited the scope."""
    release = asyncio.Event()
    allowed = True
    received: list[str] = []

    class Headers(dict[str, str]):
        async def prepare(self) -> None:
            await release.wait()

    async def record(request: web.Request) -> web.Response:
        received.append(request.path)
        return web.json_response({})

    app = web.Application()
    app.router.add_put("/{path:.*}", record)
    async with TestServer(app) as server, AsyncExitStack() as scope:
        client = MindRoomAsyncClient(str(server.make_url("")), "@agent:localhost", "DEV")
        client.user_id = "@agent:localhost"
        client.access_token = "test"  # noqa: S105
        durable = open_durable_sync(client, consumer_id=UUID(int=1), store_path=tmp_path)
        if during_headers:
            client.config = nio.AsyncClientConfig(custom_headers=Headers({"X-Test": "fixture"}))
        else:
            monkeypatch.setattr(client, "_make_durable", release.wait)
        if to_device:
            tx_id = scope.enter_context(client.scoped_to_device_send(lambda: allowed))
            with durable._outbound.transaction():
                durable._crypto.enqueue_to_device("m.room.encrypted", {}, request_id=tx_id)
            sending = asyncio.create_task(durable._outbound._finish_pending())
        else:
            scope.enter_context(client.scoped_room_send(_ROOM_ID, "tx", lambda: allowed))
            method, path, data = nio.Api.room_send("", _ROOM_ID, "m.room.message", {}, "tx")
            sending = asyncio.create_task(client.send(method, path, data))
        try:
            await asyncio.sleep(0)
            assert not sending.done()
            if exit_scope:
                await scope.aclose()
            else:
                allowed = False
            release.set()
            with pytest.raises(MatrixToDeviceSendAbortedError if to_device else MatrixRoomSendAbortedError):
                await sending
            assert not received
            assert durable._crypto._pending() is None
        finally:
            sending.cancel()
            await asyncio.gather(sending, return_exceptions=True)
            await durable.close()
            await client.close()


@pytest.mark.asyncio
async def test_matrix_client_is_http_only_for_its_account(tmp_path: Path) -> None:
    """Registration and collision logins never open an encryption store, so they leave none behind."""
    runtime_paths = _runtime_paths(tmp_path)
    async with client_session.matrix_client(
        "https://matrix.example.org",
        runtime_paths,
        "@mindroom_agent:example.org",
    ) as client:
        assert client.user_id == "@mindroom_agent:example.org"
        assert client.store_path is None
        assert client.config.encryption_enabled is False
    assert not client_session.olm_store_dir("@mindroom_agent:example.org", runtime_paths).exists()


@pytest.mark.asyncio
async def test_login_flows_uses_proxy_headers_and_closes_client(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Automatic method discovery crosses the same authenticated proxy as login."""
    client = SimpleNamespace(
        login_info=AsyncMock(
            return_value=nio.LoginInfoResponse(["m.login.token", "m.login.sso"]),
        ),
        close=AsyncMock(),
    )
    create_client = Mock(return_value=client)
    monkeypatch.setattr(client_session, "create_matrix_http_client", create_client)
    runtime_paths = _runtime_paths(tmp_path)

    flows = await login_flows(
        "https://matrix.example.org",
        runtime_paths,
        http_headers={"X-Access-Client": "test-secret"},
    )

    assert flows == ("m.login.token", "m.login.sso")
    create_client.assert_called_once_with(
        "https://matrix.example.org",
        runtime_paths,
        "",
        http_headers={"X-Access-Client": "test-secret"},
    )
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_password_credentials_use_storeless_client_and_close_before_return(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Credential HTTP must finish and close before exclusive store construction."""
    response = nio.LoginResponse(
        "@agent:example.org",
        "AGENTDEVICE",
        "access-token",
    )
    temporary = SimpleNamespace(
        login=AsyncMock(return_value=response),
        close=AsyncMock(),
    )
    create_temporary = Mock(return_value=temporary)
    monkeypatch.setattr(
        _owned_session,
        "create_matrix_http_client",
        create_temporary,
    )
    runtime_paths = _runtime_paths(tmp_path)

    credentials = await _owned_session.login_password_credentials(
        "https://matrix.example.org",
        "@agent:example.org",
        "password",
        runtime_paths,
        http_headers={"X-Access-Client": "test-secret"},
    )

    assert type(credentials) is _owned_session.MatrixCredentials
    assert (
        credentials.user_id,
        credentials.device_id,
        credentials.access_token,
    ) == (
        "@agent:example.org",
        "AGENTDEVICE",
        "access-token",
    )
    create_temporary.assert_called_once_with(
        "https://matrix.example.org",
        runtime_paths,
        "@agent:example.org",
        http_headers={"X-Access-Client": "test-secret"},
    )
    temporary.login.assert_awaited_once_with("password")
    temporary.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("login_result", "expected_exception"),
    [
        (nio.LoginError("rejected", "M_FORBIDDEN"), PermanentMatrixStartupError),
        (asyncio.CancelledError(), asyncio.CancelledError),
    ],
)
async def test_password_credentials_close_temporary_client_on_failure_or_cancel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    login_result: object,
    expected_exception: type[BaseException],
) -> None:
    """No credential failure may leave HTTP or a pre-lease client alive."""
    login = (
        AsyncMock(side_effect=login_result)
        if isinstance(login_result, BaseException)
        else AsyncMock(return_value=login_result)
    )
    temporary = SimpleNamespace(
        login=login,
        close=AsyncMock(),
    )
    monkeypatch.setattr(
        _owned_session,
        "create_matrix_http_client",
        Mock(return_value=temporary),
    )
    runtime_paths = _runtime_paths(tmp_path)

    with pytest.raises(expected_exception):
        await _owned_session.login_password_credentials(
            "https://matrix.example.org",
            "@agent:example.org",
            "password",
            runtime_paths,
        )

    temporary.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_restored_credentials_verify_identity_storeless_and_close(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Restored tokens are verified before any configured store is opened."""
    temporary = SimpleNamespace(
        device_id="",
        access_token="",
        whoami=AsyncMock(
            return_value=nio.WhoamiResponse(
                "@agent:example.org",
                "AGENTDEVICE",
                False,
            ),
        ),
        close=AsyncMock(),
    )
    create_temporary = Mock(return_value=temporary)
    monkeypatch.setattr(
        _owned_session,
        "create_matrix_http_client",
        create_temporary,
    )
    runtime_paths = _runtime_paths(tmp_path)

    credentials = await _owned_session.restore_credentials(
        "https://matrix.example.org",
        "@agent:example.org",
        "AGENTDEVICE",
        "access-token",
        runtime_paths,
        http_headers={"X-Access-Client": "test-secret"},
    )

    assert credentials == _owned_session.MatrixCredentials(
        "@agent:example.org",
        "AGENTDEVICE",
        "access-token",
    )
    assert (temporary.device_id, temporary.access_token) == (credentials.device_id, credentials.access_token)
    create_temporary.assert_called_once_with(
        "https://matrix.example.org",
        runtime_paths,
        "@agent:example.org",
        http_headers={"X-Access-Client": "test-secret"},
    )
    temporary.whoami.assert_awaited_once()
    temporary.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_owned_matrix_session_factory_creates_one_fresh_store_and_binding(
    tmp_path: Path,
) -> None:
    """Fresh credentials transfer one store and stream into one owned session."""
    generation = UUID("22222222-2222-4222-8222-222222222222")
    consumer_store = SimpleNamespace(
        load_or_create_ingestion_consumer=AsyncMock(
            return_value=IngestionConsumer(generation, None),
        ),
        bind_ingestion_stream=AsyncMock(),
    )

    async def bind_stream(*, generation: UUID, stream_id: UUID) -> IngestionConsumer:
        return IngestionConsumer(generation, stream_id)

    consumer_store.bind_ingestion_stream.side_effect = bind_stream
    runtime_paths = _runtime_paths(tmp_path)
    credentials = _owned_session.MatrixCredentials(
        "@agent:example.org",
        "AGENTDEVICE",
        "access-token",
    )
    config = DurableSyncConfig(sync_timeout_ms=30_000)

    opened = await _owned_session.open_owned_matrix_session(
        "https://matrix.example.org",
        credentials,
        runtime_paths,
        consumer_store=consumer_store,
        new_consumer_generation=generation,
        config=config,
        http_headers={"X-Access-Client": "test-secret"},
    )
    try:
        assert type(opened) is _owned_session.OwnedMatrixSession
        assert opened.consumer.generation == generation
        assert type(opened.consumer.stream_id) is UUID
        assert opened.client.user_id == credentials.user_id
        assert opened.client.device_id == credentials.device_id
        assert opened.client.access_token == credentials.access_token
        assert isinstance(opened.client.store, SqliteStore)
        assert opened.client.olm is not None
        assert await opened.session.next_batch() is None
        consumer_store.load_or_create_ingestion_consumer.assert_awaited_once_with(
            new_generation=generation,
        )
        consumer_store.bind_ingestion_stream.assert_awaited_once_with(
            generation=generation,
            stream_id=opened.consumer.stream_id,
        )
        database_path = (
            client_session.olm_store_dir(credentials.user_id, runtime_paths)
            / f"{credentials.user_id}_{credentials.device_id}.db"
        )
        assert database_path.is_file()
    finally:
        await opened.session.close()
        await opened.client.close()


@pytest.mark.asyncio
async def test_owned_matrix_session_factory_reopens_with_established_consumer_identity(
    tmp_path: Path,
) -> None:
    """A later creation candidate must reopen the exact durable consumer."""
    first_candidate = UUID("22222222-2222-4222-8222-222222222222")
    later_candidate = UUID("33333333-3333-4333-8333-333333333333")
    runtime_paths = _runtime_paths(tmp_path)
    credentials = _owned_session.MatrixCredentials(
        "@agent:example.org",
        "AGENTDEVICE",
        "access-token",
    )
    config = DurableSyncConfig(sync_timeout_ms=30_000)
    journal = EventJournalStore.open_sqlite(tmp_path / "event-journal.db")
    principal = journal.principal(credentials.user_id)
    reopened: _owned_session.OwnedMatrixSession | None = None
    try:
        first = await _owned_session.open_owned_matrix_session(
            "https://matrix.example.org",
            credentials,
            runtime_paths,
            consumer_store=principal,
            new_consumer_generation=first_candidate,
            config=config,
        )
        established = first.consumer
        assert established.generation == first_candidate
        assert type(established.stream_id) is UUID
        await first.session.close()
        await first.client.close()

        async def consumer_row() -> tuple[object, ...]:
            row = await journal.backend.read(
                lambda transaction: transaction.fetchone(
                    "SELECT principal_id, consumer_generation, stream_id, "
                    "next_sequence FROM matrix_sync_consumers WHERE principal_id = ?",
                    (credentials.user_id,),
                ),
            )
            assert row is not None
            return tuple(
                row[column]
                for column in (
                    "principal_id",
                    "consumer_generation",
                    "stream_id",
                    "next_sequence",
                )
            )

        before = await consumer_row()
        reopened = await _owned_session.open_owned_matrix_session(
            "https://matrix.example.org",
            credentials,
            runtime_paths,
            consumer_store=principal,
            new_consumer_generation=later_candidate,
            config=config,
        )

        assert reopened.consumer == established
        assert reopened.session.stream_id == established.stream_id
        assert await consumer_row() == before
    finally:
        if reopened is not None:
            await reopened.session.close()
            await reopened.client.close()
        await journal.close()


@pytest.mark.asyncio
async def test_owned_matrix_session_factory_failure_closes_http_and_reopens(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A failed transfer closes its client and releases the marked store lease."""
    generation = UUID("22222222-2222-4222-8222-222222222222")
    consumer_store = SimpleNamespace(
        load_or_create_ingestion_consumer=AsyncMock(
            return_value=IngestionConsumer(generation, None),
        ),
        bind_ingestion_stream=AsyncMock(
            side_effect=lambda *, generation, stream_id: IngestionConsumer(
                generation,
                stream_id,
            ),
        ),
    )
    runtime_paths = _runtime_paths(tmp_path)
    credentials = _owned_session.MatrixCredentials(
        "@agent:example.org",
        "AGENTDEVICE",
        "access-token",
    )
    config = DurableSyncConfig(sync_timeout_ms=30_000)
    real_open = open_durable_sync
    failed_clients: list[nio.AsyncClient] = []
    transfer_error = RuntimeError("owned transfer failed")

    def fail_transfer(client: nio.AsyncClient, *_args: object, **_kwargs: object) -> None:
        client.close = AsyncMock(  # type: ignore[method-assign]
            side_effect=OSError("HTTP close failed"),
        )
        failed_clients.append(client)
        raise transfer_error

    monkeypatch.setattr(_owned_session, "open_durable_sync", fail_transfer)
    with pytest.raises(RuntimeError, match="owned transfer failed"):
        await _owned_session.open_owned_matrix_session(
            "https://matrix.example.org",
            credentials,
            runtime_paths,
            consumer_store=consumer_store,
            new_consumer_generation=generation,
            config=config,
        )

    assert len(failed_clients) == 1
    failed_clients[0].close.assert_awaited_once()  # type: ignore[attr-defined]
    monkeypatch.setattr(_owned_session, "open_durable_sync", real_open)
    reopened = await _owned_session.open_owned_matrix_session(
        "https://matrix.example.org",
        credentials,
        runtime_paths,
        consumer_store=consumer_store,
        new_consumer_generation=generation,
        config=config,
    )
    await reopened.session.close()
    await reopened.client.close()


@pytest.mark.asyncio
async def test_owned_matrix_session_factory_cancellation_releases_bootstrap(
    tmp_path: Path,
) -> None:
    """Cancellation while binding the consumer leaves the fresh graph reopenable."""
    generation = UUID("22222222-2222-4222-8222-222222222222")
    bind_calls = 0

    async def bind_stream(*, generation: UUID, stream_id: UUID) -> IngestionConsumer:
        nonlocal bind_calls
        bind_calls += 1
        if bind_calls == 1:
            raise asyncio.CancelledError
        return IngestionConsumer(generation, stream_id)

    consumer_store = SimpleNamespace(
        load_or_create_ingestion_consumer=AsyncMock(
            return_value=IngestionConsumer(generation, None),
        ),
        bind_ingestion_stream=AsyncMock(side_effect=bind_stream),
    )
    runtime_paths = _runtime_paths(tmp_path)
    credentials = _owned_session.MatrixCredentials(
        "@agent:example.org",
        "AGENTDEVICE",
        "access-token",
    )
    config = DurableSyncConfig(sync_timeout_ms=30_000)

    with pytest.raises(asyncio.CancelledError):
        await _owned_session.open_owned_matrix_session(
            "https://matrix.example.org",
            credentials,
            runtime_paths,
            consumer_store=consumer_store,
            new_consumer_generation=generation,
            config=config,
        )

    reopened = await _owned_session.open_owned_matrix_session(
        "https://matrix.example.org",
        credentials,
        runtime_paths,
        consumer_store=consumer_store,
        new_consumer_generation=generation,
        config=config,
    )
    await reopened.session.close()
    await reopened.client.close()


@pytest.mark.asyncio
async def test_owned_matrix_session_factory_adopts_default_then_reopens_marked(
    tmp_path: Path,
) -> None:
    """Historical DefaultStore identity survives adoption and typed marked retry."""
    generation = UUID("22222222-2222-4222-8222-222222222222")
    bound = IngestionConsumer(generation, None)

    async def load_consumer(*, new_generation: UUID) -> IngestionConsumer:
        assert new_generation == generation
        return bound

    async def bind_stream(*, generation: UUID, stream_id: UUID) -> IngestionConsumer:
        nonlocal bound
        assert generation == bound.generation
        if bound.stream_id is not None:
            assert stream_id == bound.stream_id
        bound = IngestionConsumer(generation, stream_id)
        return bound

    consumer_store = SimpleNamespace(
        load_or_create_ingestion_consumer=AsyncMock(side_effect=load_consumer),
        bind_ingestion_stream=AsyncMock(side_effect=bind_stream),
    )
    runtime_paths = _runtime_paths(tmp_path)
    credentials = _owned_session.MatrixCredentials(
        "@agent:example.org",
        "AGENTDEVICE",
        "access-token",
    )
    legacy = legacy_default_store_client(
        "https://matrix.example.org",
        credentials.user_id,
        credentials.device_id,
        credentials.access_token,
        runtime_paths,
    )
    assert type(legacy.store) is DefaultStore
    assert legacy.olm is not None
    identity_keys = dict(legacy.olm.account.identity_keys)
    await legacy.close()
    legacy.store.database.close()
    config = DurableSyncConfig(sync_timeout_ms=30_000)

    adopted = await _owned_session.open_owned_matrix_session(
        "https://matrix.example.org",
        credentials,
        runtime_paths,
        consumer_store=consumer_store,
        new_consumer_generation=generation,
        config=config,
    )
    assert isinstance(adopted.client.store, SqliteStore)
    assert adopted.client.olm is not None
    assert adopted.client.olm.account.identity_keys == identity_keys
    first_stream = adopted.consumer.stream_id
    await adopted.session.close()
    await adopted.client.close()

    reopened = await _owned_session.open_owned_matrix_session(
        "https://matrix.example.org",
        credentials,
        runtime_paths,
        consumer_store=consumer_store,
        new_consumer_generation=generation,
        config=config,
    )
    try:
        assert reopened.consumer.stream_id == first_stream
        assert isinstance(reopened.client.store, SqliteStore)
        assert reopened.client.olm is not None
        assert reopened.client.olm.account.identity_keys == identity_keys
    finally:
        await reopened.session.close()
        await reopened.client.close()


@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="POSIX directory permissions")
@pytest.mark.parametrize("existing_directory", [False, True])
async def test_owned_crypto_directory_is_private(tmp_path: Path, existing_directory: bool) -> None:
    """An owned store must protect keys even under a permissive parent and umask."""
    runtime_paths = _runtime_paths(tmp_path)
    credentials = _owned_session.MatrixCredentials("@bot:example.org", "DEVICE", "token")
    directory = client_session.olm_store_dir(credentials.user_id, runtime_paths)
    if existing_directory:
        directory.mkdir(parents=True)
        directory.chmod(0o755)
    store = EventJournalStore.open_sqlite(tmp_path / "journal.db")
    opened = None
    previous_mask = os.umask(0o022)
    try:
        opened = await _owned_session.open_owned_matrix_session(
            "https://example.org",
            credentials,
            runtime_paths,
            consumer_store=store.principal(credentials.user_id),
            new_consumer_generation=UUID("22222222-2222-4222-8222-222222222222"),
            config=DurableSyncConfig(),
        )
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    finally:
        os.umask(previous_mask)
        if opened is not None:
            await opened.session.close()
            await opened.client.close()
        await store.close()


@pytest.mark.asyncio
async def test_credential_renewal_requests_the_existing_device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A soft-logged-out device keeps its identity instead of getting a new stream."""
    runtime_paths = _runtime_paths(tmp_path)
    temporary = create_matrix_http_client("https://example.org", runtime_paths, "@bot:example.org")
    requested_devices = []

    async def login(_password: str) -> nio.LoginResponse:
        requested_devices.append(temporary.device_id)
        return nio.LoginResponse("@bot:example.org", "DEVICE", "renewed-token")

    monkeypatch.setattr(temporary, "login", login)
    monkeypatch.setattr(_owned_session, "create_matrix_http_client", lambda *_args, **_kwargs: temporary)
    credentials = await _owned_session.login_password_credentials(
        "https://example.org",
        "@bot:example.org",
        "password",
        runtime_paths,
        device_id="DEVICE",
    )
    assert requested_devices == ["DEVICE"]
    assert credentials.device_id == "DEVICE"


@pytest.mark.asyncio
@pytest.mark.parametrize("soft_logout", [False, True])
async def test_restore_only_renews_a_soft_logged_out_device(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    soft_logout: bool,
) -> None:
    """A deleted server device cannot be recreated with stale published crypto state."""
    runtime_paths = _runtime_paths(tmp_path)
    temporary = create_matrix_http_client("https://example.org", runtime_paths, "@bot:example.org")
    monkeypatch.setattr(
        temporary,
        "whoami",
        AsyncMock(
            return_value=nio.WhoamiError(
                "expired",
                "M_UNKNOWN_TOKEN",
                soft_logout=soft_logout,
            ),
        ),
    )
    monkeypatch.setattr(_owned_session, "create_matrix_http_client", lambda *_args, **_kwargs: temporary)
    restore = _owned_session.restore_credentials(
        "https://example.org",
        "@bot:example.org",
        "DEVICE",
        "token",
        runtime_paths,
    )
    if soft_logout:
        assert await restore is None
    else:
        with pytest.raises(PermanentMatrixStartupError):
            await restore


def _bare_tls_context() -> ssl.SSLContext:
    """A verifying client context without any trust roots, like a Python whose OpenSSL CA paths are absent."""
    return ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


def test_matrix_tls_trusts_certifi_roots_when_system_paths_are_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Matrix logins verify certificates even when the Python build cannot find the system trust store."""
    monkeypatch.setattr(ssl, "create_default_context", _bare_tls_context)
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})

    context = client_session.maybe_ssl_context("https://mindroom.chat", runtime_paths=runtime_paths)

    assert context is not None
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.cert_store_stats()["x509_ca"] > 0


@pytest.mark.parametrize(
    ("homeserver", "verify_mode"),
    [
        ("https://matrix.dev.test", ssl.CERT_NONE),
        ("https://matrix.dev.test/", ssl.CERT_NONE),
        ("https://mindroom.chat", ssl.CERT_REQUIRED),
    ],
)
def test_matrix_ssl_verify_opt_out_covers_only_the_configured_homeserver(
    tmp_path: Path,
    homeserver: str,
    verify_mode: ssl.VerifyMode,
) -> None:
    """MATRIX_SSL_VERIFY=false set for a dev homeserver never turns off checks for another one, such as the desktop's."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        process_env={"MATRIX_HOMESERVER": "https://matrix.dev.test", "MATRIX_SSL_VERIFY": "false"},
    )

    context = client_session.maybe_ssl_context(homeserver, runtime_paths=runtime_paths)

    assert context is not None
    assert context.verify_mode == verify_mode


def test_matrix_tls_respects_explicit_trust_configuration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An operator's SSL_CERT_FILE or SSL_CERT_DIR choice is left to OpenSSL without adding certifi."""
    monkeypatch.setattr(ssl, "create_default_context", _bare_tls_context)
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        process_env={"SSL_CERT_FILE": str(tmp_path / "private-ca.pem")},
    )

    context = client_session.maybe_ssl_context("https://mindroom.chat", runtime_paths=runtime_paths)

    assert context is not None
    assert context.cert_store_stats()["x509_ca"] == 0


def _connection_key(host: str, port: int) -> aiohttp.client_reqrep.ConnectionKey:
    return aiohttp.client_reqrep.ConnectionKey(host, port, True, True, None, None, None)


def _certificate_failure() -> aiohttp.ClientConnectorCertificateError:
    """Build the error aiohttp raises, chained from the verification error like aiohttp's connector does."""
    verification_error = ssl.SSLCertVerificationError(
        1,
        "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: self-signed certificate",
    )
    with pytest.raises(aiohttp.ClientConnectorCertificateError) as raised:
        raise aiohttp.ClientConnectorCertificateError(
            _connection_key("matrix.example.org", 443),
            verification_error,
        ) from verification_error
    return raised.value


def _connection_refused() -> aiohttp.ClientConnectorError:
    return aiohttp.ClientConnectorError(
        _connection_key("matrix.example.org", 443),
        ConnectionRefusedError(111, "Connection refused"),
    )


def _install_scripted_transport(
    monkeypatch: pytest.MonkeyPatch,
    *outcomes: object,
) -> tuple[list[int], asyncio.Event]:
    """Make nio HTTP sessions raise or return each outcome in turn, then block until cancelled."""
    requests: list[int] = []
    blocked = asyncio.Event()

    class ScriptedSession:
        closed = False

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self.connector = SimpleNamespace(connect=lambda: None)

        async def request(self, *_args: object, **_kwargs: object) -> object:
            requests.append(1)
            if len(requests) <= len(outcomes):
                outcome = outcomes[len(requests) - 1]
                if isinstance(outcome, BaseException):
                    raise outcome
                return outcome
            blocked.set()
            await asyncio.Event().wait()
            raise AssertionError

        async def close(self) -> None:
            self.closed = True

    monkeypatch.setattr("nio.client.async_client.ClientSession", ScriptedSession)
    return requests, blocked


@pytest.mark.asyncio
async def test_certificate_failure_keeps_nio_retrying_and_logs_the_aiohttp_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A certificate failure (captive portal, TLS interception) may heal, so nio retries and the log names it."""
    requests, blocked = _install_scripted_transport(monkeypatch, _certificate_failure())
    client = MindRoomAsyncClient("https://matrix.example.org", "@mindroom_router:example.org")
    client.access_token = "token"  # noqa: S105

    with capture_logs() as logs:
        sync = asyncio.create_task(client._send(nio.SyncResponse, "GET", "/_matrix/client/v3/sync?timeout=0"))
        await asyncio.wait_for(blocked.wait(), timeout=1.0)
        sync.cancel()
        with pytest.raises(asyncio.CancelledError):
            await sync

    assert requests == [1, 1]
    [failure] = [entry for entry in logs if entry["event"] == "matrix_request_transport_failed"]
    assert failure["log_level"] == "warning"
    assert failure["error_type"] == "ClientConnectorCertificateError"
    assert "self-signed certificate" in failure["error"]
    assert "SSL_CERT_FILE" not in failure["error"]


@pytest.mark.asyncio
async def test_transient_transport_failure_logs_the_underlying_error_before_nio_retries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Each retried transport failure names its real cause instead of only nio's generic timeout line."""
    requests, blocked = _install_scripted_transport(monkeypatch, _connection_refused())
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})

    with capture_logs() as logs:
        login_flows = asyncio.create_task(
            client_session.login_flows("https://matrix.example.org", runtime_paths),
        )
        await asyncio.wait_for(blocked.wait(), timeout=1.0)
        login_flows.cancel()
        with pytest.raises(asyncio.CancelledError):
            await login_flows

    assert requests == [1, 1]
    transport_errors = [entry for entry in logs if entry["event"] == "matrix_request_transport_failed"]
    assert len(transport_errors) == 1
    assert transport_errors[0]["homeserver"] == "https://matrix.example.org"
    assert transport_errors[0]["error_type"] == "ClientConnectorError"
    assert "Connection refused" in transport_errors[0]["error"]


@pytest.mark.asyncio
async def test_transport_failures_warn_once_until_a_request_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    """An outage warns once per client; repeats drop to debug until a request gets through again."""
    success = object()
    _install_scripted_transport(monkeypatch, _connection_refused(), TimeoutError(), success, _connection_refused())
    client = MindRoomAsyncClient("https://matrix.example.org", "@mindroom_router:example.org")

    with capture_logs() as logs:
        for expected in (aiohttp.ClientConnectorError, TimeoutError):
            with pytest.raises(expected):
                await client.send("GET", "/_matrix/client/v3/sync")
        assert await client.send("GET", "/_matrix/client/v3/sync") is success
        with pytest.raises(aiohttp.ClientConnectorError):
            await client.send("GET", "/_matrix/client/v3/sync")

    failures = [entry for entry in logs if entry["event"] == "matrix_request_transport_failed"]
    assert [(entry["log_level"], entry["error_type"]) for entry in failures] == [
        ("warning", "ClientConnectorError"),
        ("debug", "TimeoutError"),
        ("warning", "ClientConnectorError"),
    ]
    assert failures[1]["error"] == "TimeoutError"


@asynccontextmanager
async def _local_raw_http_server(
    handler: Callable[[asyncio.StreamReader, asyncio.StreamWriter], Awaitable[None]],
) -> AsyncIterator[str]:
    """Serve raw TCP HTTP responses on an ephemeral loopback port and clean up open sockets on exit."""
    active: set[asyncio.Task[None]] = set()

    async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        active.add(task)
        try:
            await handler(reader, writer)
        finally:
            active.discard(task)
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()

    server = await asyncio.start_server(handle_client, "127.0.0.1", 0)
    try:
        port = server.sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}"
    finally:
        server.close()
        for task in list(active):
            task.cancel()
        if active:
            await asyncio.gather(*active, return_exceptions=True)
        await server.wait_closed()


@asynccontextmanager
async def _timeout_test_client(
    base_url: str,
    *,
    request_timeout: float = 0.15,
    access_token: str | None = None,
) -> AsyncIterator[MindRoomAsyncClient]:
    """Yield one ``MindRoomAsyncClient`` configured for local timeout tests and close it on exit."""
    client = MindRoomAsyncClient(
        base_url,
        "@agent:localhost",
        config=nio.AsyncClientConfig(request_timeout=request_timeout, max_timeouts=0),
    )
    if access_token is not None:
        client.access_token = access_token
    try:
        yield client
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stall_mode", ["headers", "body"])
async def test_send_timeout_zero_bounds_stalled_headers_and_body_and_retries_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    stall_mode: str,
) -> None:
    """``timeout=0`` bounds stalled header and body reads via ``request_timeout`` and recovers on a fresh socket."""
    connections = 0

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal connections
        connections += 1
        await reader.readuntil(b"\r\n\r\n")
        if connections in (1, 2):
            if stall_mode == "body":
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nabc")
                await writer.drain()
            await asyncio.Event().wait()
            return
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 7\r\n\r\npayload")
        await writer.drain()

    monkeypatch.setattr("nio.durable.transport.asyncio.sleep", AsyncMock())
    async with (
        _local_raw_http_server(handler) as base_url,
        _timeout_test_client(base_url, access_token="tok") as client,  # noqa: S106
    ):

        async def read_stalled() -> bytes:
            response = await client.send("GET", "/stall", None, None, None, 0)
            try:
                return await response.read()
            finally:
                response.release()

        # Connection 1: positional timeout=0 hits SocketTimeoutError (TimeoutError) on headers or body.
        with pytest.raises(aiohttp.SocketTimeoutError):
            await read_stalled()
        # Connections 2 -> 3: keyword timeout=0 via Transport times out on dead socket and retries on a fresh one.
        payload = await asyncio.wait_for(
            Transport(client, max_bytes=1024).request("GET", "/media", request_timeout=0),
            timeout=3.0,
        )
        assert payload == b"payload"
        assert connections == 3


@pytest.mark.asyncio
async def test_send_timeout_zero_allows_slow_trickle_past_request_timeout() -> None:
    """A multi-chunk body trickling past ``request_timeout`` total still succeeds when each chunk arrives in time."""

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 12\r\n\r\n")
        await writer.drain()
        for chunk in (b"aaa", b"bbb", b"ccc", b"ddd"):
            await asyncio.sleep(0.07)
            writer.write(chunk)
            await writer.drain()

    async with _local_raw_http_server(handler) as base_url, _timeout_test_client(base_url) as client:
        response = await client.send("GET", "/trickle", None, None, None, 0)
        try:
            assert await response.read() == b"aaabbbcccddd"
        finally:
            response.release()


@pytest.mark.asyncio
@pytest.mark.parametrize("rate_limited", [True, False], ids=["http-429", "socket-timeout"])
async def test_outbox_sidecar_attempts_http_only_once(monkeypatch: pytest.MonkeyPatch, rate_limited: bool) -> None:
    """Retryable failures return the upload debt to recovery without sleeping in nio."""
    config = matrix_client_config(http_headers={"X-Test": "sidecar"})
    client = MindRoomAsyncClient("https://matrix.example.org", "@agent:localhost", config=config)
    client.access_token = "test-token"  # noqa: S105
    response = Mock(spec=aiohttp.ClientResponse, status=429, content_type="application/json", content_disposition=None)
    response.json = AsyncMock(
        return_value={"errcode": "M_LIMIT_EXCEEDED", "error": "Too many requests", "retry_after_ms": 60_000},
    )
    stalled = TimeoutError("socket read stalled")
    entered = asyncio.Event()
    release = asyncio.Event()

    async def request(*_args: object, **_kwargs: object) -> aiohttp.ClientResponse:
        entered.set()
        await release.wait()
        if not rate_limited:
            raise stalled
        return response

    transport = AsyncMock(side_effect=request)
    client.client_session = Mock(spec=aiohttp.ClientSession, closed=False, request=transport)
    sleep = AsyncMock(side_effect=AssertionError("single-attempt upload retried"))
    monkeypatch.setattr("nio.client.async_client.asyncio.sleep", sleep)

    upload = asyncio.create_task(
        upload_json_sidecar(
            client,
            "!room:localhost",
            {"body": "sample"},
            room_encrypted=False,
            durable=False,
            raise_on_failure=True,
        ),
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        # A concurrent task using the same client still sees the original retry policy.
        assert client.config is config
        assert (client.config.max_limit_exceeded, client.config.max_timeouts) == (20, 10)
    finally:
        release.set()
    with pytest.raises(MatrixSidecarUploadError) as raised:
        await upload
    assert raised.value.__cause__ is (None if rate_limited else stalled)
    transport.assert_awaited_once()
    sleep.assert_not_awaited()
    assert transport.await_args.kwargs["headers"]["X-Test"] == "sidecar"
    assert transport.await_args.kwargs["timeout"] == aiohttp.ClientTimeout(
        total=None,
        connect=config.request_timeout,
        sock_connect=config.request_timeout,
        sock_read=config.request_timeout,
    )


@pytest.mark.asyncio
async def test_outbox_sidecar_allows_slow_progress_past_request_timeout() -> None:
    """A sidecar upload's steadily progressing HTTP response may outlast the socket stall bound in total."""
    uri = "mxc://localhost/slow-sidecar"
    body = b'{"content_uri":"mxc://localhost/slow-sidecar"}'

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        request = await reader.readuntil(b"\r\n\r\n")
        length = next(
            line.split(b":", 1)[1] for line in request.splitlines() if line.lower().startswith(b"content-length:")
        )
        await reader.readexactly(int(length))
        headers = f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
        writer.write(headers.encode())
        await writer.drain()
        for index in range(0, len(body), 6):
            await asyncio.sleep(0.045)
            writer.write(body[index : index + 6])
            await writer.drain()

    async with (
        _local_raw_http_server(handler) as base_url,
        _timeout_test_client(base_url, access_token="tok") as client,  # noqa: S106
    ):
        prepared = await prepare_large_message(
            client,
            "!room:localhost",
            {"msgtype": "m.text", "body": "sample " * 10_000},
            room_encrypted=False,
            prepare_for_encrypted_delivery=True,
            wait_for_upload_outage=False,
        )
    assert prepared["file"]["url"] == uri


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "status", "redirected_method", "streaming"),
    [
        ("POST", 200, None, False),
        ("POST", 301, "GET", False),
        ("POST", 302, "GET", False),
        ("POST", 303, "GET", False),
        ("POST", 307, "POST", False),
        ("POST", 308, "POST", False),
        ("PUT", 301, "PUT", False),
        ("PUT", 302, "PUT", False),
        ("PUT", 303, None, False),
        pytest.param("PUT", 302, None, True, id="do-not-replay-put-stream"),
        pytest.param("POST", 307, None, True, id="do-not-replay-post-stream"),
    ],
)
async def test_send_custom_headers_follows_same_origin_redirect(
    method: str,
    status: int,
    redirected_method: str | None,
    *,
    streaming: bool,
) -> None:
    """Keep custom headers and replay a body only when the same-origin redirect preserves the method."""
    calls: list[tuple[web.Request, bytes]] = []

    async def record(request: web.Request) -> web.Response:
        calls.append((request, await request.read()))
        if request.path == "/matrix/login" and status != 200:
            return web.Response(status=status, headers={"Location": "canonical"})
        return web.Response(text="ok")

    async def chunks() -> AsyncIterator[bytes]:
        yield b"body"

    app = web.Application()
    app.router.add_route("*", "/matrix/{path}", record)
    async with TestServer(app) as server:
        client = MindRoomAsyncClient(
            str(server.make_url("/matrix")),
            "",
            config=matrix_client_config(http_headers={"X-Custom": "fixture"}),
        )
        try:
            headers = {"content-type": "text/plain"}
            if not streaming:
                headers["CONTENT-LENGTH"] = "4"
            data = chunks() if streaming else "body"
            async with await client.send(method, "/login", data=data, headers=headers) as res:
                assert res.status == (status if redirected_method is None else 200)
                assert await res.text() == ("" if res.status != 200 else "ok")
        finally:
            await client.close()

    assert all(request.headers["X-Custom"] == "fixture" for request, _ in calls)
    expected = [(method, "/matrix/login", b"body")]
    if redirected_method is not None:
        expected.append((redirected_method, "/matrix/canonical", b"body" if redirected_method == method else b""))
    assert [(request.method, request.path, body) for request, body in calls] == expected
    if redirected_method == "GET":
        assert "Content-Length" not in calls[-1][0].headers
        assert "Content-Type" not in calls[-1][0].headers


@pytest.mark.asyncio
@pytest.mark.parametrize("loop", [False, True], ids=["foreign-origin", "loop"])
async def test_send_custom_headers_stops_at_redirect_boundary(*, loop: bool) -> None:
    """Return the last response when a later redirect leaves the origin or the hop limit is reached."""
    foreign_requests: list[web.Request] = []
    visited: list[str] = []

    async def foreign(request: web.Request) -> web.Response:
        foreign_requests.append(request)
        return web.Response()

    other_app = web.Application()
    other_app.router.add_get("/", foreign)
    async with TestServer(other_app) as other_server:

        async def redirect(request: web.Request) -> web.Response:
            visited.append(request.path)
            location = "/next" if request.path == "/start" or loop else str(other_server.make_url("/"))
            return web.Response(status=307, headers={"Location": location}, text="redirect")

        app = web.Application()
        app.router.add_get("/{path}", redirect)
        async with TestServer(app) as server:
            client = MindRoomAsyncClient(
                str(server.make_url("")),
                "",
                config=matrix_client_config(http_headers={"X-Custom": "fixture"}),
            )
            try:
                async with await client.send("GET", "/start") as res:
                    assert res.status == 307
                    assert res.url.path == "/next"
                    assert await res.text() == "redirect"
            finally:
                await client.close()

    assert visited == ["/start", *(["/next"] * (5 if loop else 1))]
    assert not foreign_requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("locations", "reason"),
    [
        (["https://other.example.org/"], "redirected outside its origin"),
        (["/next"] * 6, "exceeded the redirect limit"),
    ],
    ids=["foreign-origin", "loop"],
)
async def test_send_same_origin_only_releases_refused_redirects(locations: list[str], reason: str) -> None:
    """Follow relative redirects within the limit, but release any refused response and fail permanently."""
    base_url = "https://matrix.example.org"
    redirects = [
        Mock(spec=aiohttp.ClientResponse, status=307, url=URL(base_url), headers={"Location": location})
        for location in locations
    ]
    request = AsyncMock(side_effect=redirects)
    client = MindRoomAsyncClient(base_url, "")
    client.same_origin_redirects_only = True
    client.client_session = Mock(spec=aiohttp.ClientSession, closed=False, request=request)

    with pytest.raises(PermanentMatrixStartupError, match=rf"{reason}.*MATRIX_HOMESERVER.*canonical homeserver URL"):
        await client.send("POST", "/start", data="{}")

    assert request.await_count == len(redirects)
    for redirect in redirects:
        redirect.release.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize("fenced", [False, True], ids=["timeout", "shutdown"])
async def test_send_custom_headers_respects_timeout_and_shutdown_across_redirects(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fenced: bool,
) -> None:
    """Redirect hops share a deadline and cannot start after the shutdown fence."""
    base_url = "https://matrix.example.org"
    redirects = [
        Mock(spec=aiohttp.ClientResponse, status=307, url=URL(base_url + source), headers={"Location": target})
        for source, target in [("/start", "/next"), ("/next", "/last")]
    ]
    request = AsyncMock(side_effect=redirects)
    client = MindRoomAsyncClient(base_url, "", config=matrix_client_config(http_headers={"X-Custom": "fixture"}))
    client.client_session = Mock(spec=aiohttp.ClientSession, closed=False, request=request)
    clock = Mock(side_effect=[10.0, 10.0, 12.0, 15.0])
    monkeypatch.setattr(client_session, "monotonic", clock)
    if fenced:
        redirects[0].release.side_effect = client.begin_process_shutdown_transport_fence

    with pytest.raises(_MatrixTransportShutdownError if fenced else TimeoutError):
        await client.send("GET", "/start", timeout=5)

    assert [call.kwargs["timeout"].total for call in request.await_args_list] == ([5.0] if fenced else [5.0, 3.0])
    for redirect in redirects[: request.await_count]:
        redirect.release.assert_called_once_with()


@pytest.mark.asyncio
async def test_send_timeout_zero_session_init_headers_ssl_fence_and_unbounded_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``timeout=0`` respects the shutdown fence, lazily creates ``client_session``, merges headers/ssl, and honors config=0."""
    calls: list[dict[str, Any]] = []

    class RecordingSession:
        closed = False

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self.connector = SimpleNamespace(connect=lambda: None)

        async def request(self, method: str, url: str, **kwargs: Any) -> object:  # noqa: ANN401
            calls.append({"method": method, "url": url, **kwargs})
            return SimpleNamespace(status=200)

        async def close(self) -> None:
            self.closed = True

    monkeypatch.setattr("nio.client.async_client.ClientSession", RecordingSession)

    fenced = MindRoomAsyncClient("https://matrix.example.org", "@agent:localhost")
    fenced.begin_process_shutdown_transport_fence()
    with pytest.raises(_MatrixTransportShutdownError):
        await fenced.send("GET", "/fenced", timeout=0)
    assert fenced.client_session is None

    ssl_context = ssl.create_default_context()
    client = MindRoomAsyncClient(
        "https://matrix.example.org",
        "@agent:localhost",
        ssl=ssl_context,
        config=nio.AsyncClientConfig(
            request_timeout=12.5,
            custom_headers={"X-Custom": "override", "X-Extra": "1"},
        ),
    )
    assert client.client_session is None
    await client.send("GET", "/media", headers={"X-Custom": "base", "X-Keep": "ok"}, timeout=0)
    assert client.client_session is not None
    assert calls[-1]["headers"] == {"X-Custom": "override", "X-Keep": "ok", "X-Extra": "1"}
    assert calls[-1]["ssl"] is ssl_context
    assert calls[-1]["timeout"] == aiohttp.ClientTimeout(total=None, connect=12.5, sock_connect=12.5, sock_read=12.5)

    unbounded = MindRoomAsyncClient(
        "https://matrix.example.org",
        "@agent:localhost",
        config=nio.AsyncClientConfig(request_timeout=0, custom_headers={"X-Custom": "fixture"}),
    )
    await unbounded.send("GET", "/unbounded", timeout=0)
    assert calls[-1]["ssl"] is True
    assert calls[-1]["timeout"] == aiohttp.ClientTimeout(total=0)
