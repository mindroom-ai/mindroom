"""Standalone runtime fixtures shared by pytest and the Chat UI contract exporter."""

from __future__ import annotations

import json
import sys
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from threading import Event
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import DEFAULT, AsyncMock, MagicMock
from urllib.parse import unquote, urlsplit

import nio

from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import resolve_runtime_paths
from mindroom.event_journal.models import ConversationPage
from mindroom.matrix.relation_lookup import RelationLookup
from mindroom.tool_system import tool_calls
from tests.identity_helpers import persist_entity_accounts

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterator
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.views import RelationView
    from mindroom.matrix.conversation_reads import ConversationReader


TEST_ACCESS_TOKEN = "mock_test_token"  # noqa: S105
_TEST_RUNTIME_PATHS_BY_CONFIG_ID: dict[int, RuntimePaths] = {}


async def _empty_async_iterator() -> AsyncGenerator[object]:
    """Yield nothing while preserving async-iterator semantics for nio relations APIs."""
    if False:
        yield None


def _make_room_get_event_response(
    event_id: str,
    *,
    sender: str = "@user:localhost",
) -> nio.RoomGetEventResponse:
    """Return a minimal RoomGetEventResponse containing one visible text event."""
    event = MagicMock(spec=nio.RoomMessageText)
    event.event_id = event_id
    event.sender = sender
    event.body = event_id
    event.server_timestamp = 0
    event.transaction_id = None
    event.source = {
        "type": "m.room.message",
        "event_id": event_id,
        "sender": sender,
        "origin_server_ts": event.server_timestamp,
        "content": {
            "msgtype": "m.text",
            "body": event_id,
        },
    }
    response = nio.RoomGetEventResponse()
    response.event = event
    return response


class _AutoRoomCache(MutableMapping[str, nio.MatrixRoom]):
    """Mutable test room cache that lazily vends joined unencrypted rooms."""

    def __init__(self, own_user_id: str) -> None:
        self._own_user_id = own_user_id
        self._rooms: dict[str, nio.MatrixRoom] = {}

    def __getitem__(self, room_id: str) -> nio.MatrixRoom:
        room = self._rooms.get(room_id)
        if room is not None:
            return room
        if not room_id.startswith("!"):
            raise KeyError(room_id)
        room = nio.MatrixRoom(room_id, self._own_user_id)
        self._rooms[room_id] = room
        return room

    def __setitem__(self, room_id: str, room: nio.MatrixRoom) -> None:
        self._rooms[room_id] = room

    def __delitem__(self, room_id: str) -> None:
        del self._rooms[room_id]

    def __iter__(self) -> Iterator[str]:
        yield from self._rooms

    def __len__(self) -> int:
        return len(self._rooms)


@dataclass
class FakeMediaResponse:
    """The part of an aiohttp response that a streamed Matrix media download reads."""

    body: bytes
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    streamed_bytes: int = 0
    released: bool = False

    @property
    def content(self) -> FakeMediaResponse:
        """Stand in for the response's payload stream."""
        return self

    async def iter_chunked(self, size: int) -> AsyncIterator[bytes]:
        """Yield the body in chunks, counting what the reader actually took."""
        for start in range(0, len(self.body), size):
            chunk = self.body[start : start + size]
            self.streamed_bytes += len(chunk)
            yield chunk

    def release(self) -> None:
        """Record that the reader gave the connection back."""
        self.released = True


def readable_text_sidecar(client: AsyncMock, body: str) -> dict[str, object]:
    """Serve a real sidecar preview whose authenticated download resolves to an m.text message."""
    client.send = AsyncMock(return_value=FakeMediaResponse(json.dumps({"msgtype": "m.text", "body": body}).encode()))
    client.access_token = TEST_ACCESS_TOKEN
    return {
        "msgtype": "m.file",
        "body": "Text preview",
        "url": "mxc://example.org/text",
        "io.mindroom.long_text": {"version": 2, "encoding": "matrix_event_content_json"},
    }


async def serve_media_download(download: Callable[..., Awaitable[object]], path: str) -> FakeMediaResponse:
    """Answer one streamed media download request from a test's ``download(mxc=...)`` fake."""
    server_name, media_id = urlsplit(path).path.split("/")[-2:]
    response = await download(mxc=f"mxc://{unquote(server_name)}/{unquote(media_id)}")
    if isinstance(response, nio.DownloadResponse):
        return FakeMediaResponse(response.body)
    return FakeMediaResponse(b'{"errcode": "M_NOT_FOUND"}', status=404)


def serve_media_from_download(client: AsyncMock) -> None:
    """Answer streamed media requests on ``client.send`` from ``client.download`` as it is when each is sent."""

    async def send(_method: str, path: str, *_args: object, **_kwargs: object) -> object:
        if "/media/download/" not in path:
            return DEFAULT
        return await serve_media_download(client.download, path)

    client.access_token = TEST_ACCESS_TOKEN
    client.send = AsyncMock(side_effect=send)


def make_matrix_client_mock(*, user_id: str = "@mindroom_test:example.com") -> AsyncMock:
    """Return an AsyncClient-shaped mock with safe defaults for sync nio APIs."""
    client = AsyncMock(spec=nio.AsyncClient)
    client.user_id = user_id
    client.homeserver = "https://localhost"
    # A logged-in client always has one, and delivery records it on every claim
    # so a resend can tell whether its frozen transaction ID still deduplicates.
    client.device_id = "TESTDEVICE"
    client.olm = None
    client.rooms = _AutoRoomCache(user_id)
    client.invited_rooms = {}
    client.next_batch = "s_test_token"
    client.loaded_sync_token = ""
    presence_response = MagicMock()
    presence_response.presence = "offline"
    presence_response.last_active_ago = 3_600_000
    room_messages_response = nio.RoomMessagesResponse(room_id="!test:localhost", chunk=[], start="", end=None)
    client.add_event_callback = MagicMock()
    client.add_response_callback = MagicMock()
    client.get_presence = AsyncMock(return_value=presence_response)
    client.room_get_event = AsyncMock(
        side_effect=lambda _room_id, event_id: _make_room_get_event_response(event_id, sender=user_id),
    )
    client.room_get_event_relations = MagicMock(return_value=_empty_async_iterator())
    client.room_messages = AsyncMock(return_value=room_messages_response)
    client.room_get_state = AsyncMock(
        return_value=nio.RoomGetStateResponse(
            [{"type": "m.room.create", "state_key": "", "content": {}}],
            "!test:localhost",
        ),
    )
    client.joined_rooms = AsyncMock(return_value=nio.JoinedRoomsResponse(rooms=[]))
    client.list_direct_rooms = AsyncMock(return_value=nio.DirectRoomsErrorResponse("No direct rooms", "M_NOT_FOUND"))
    serve_media_from_download(client)

    return client


@dataclass
class FakeRelationStore:
    """The journal's answer about which events it admitted, and their threads."""

    threads: dict[str, str | None] = field(default_factory=dict)
    asked: list[tuple[str, str]] = field(default_factory=list)
    failure: Exception | None = None

    async def admitted_thread_id(self, *, room_id: str, event_id: str) -> tuple[bool, str | None]:
        """Return whether one event was admitted, and the thread it belongs to."""
        self.asked.append((room_id, event_id))
        if self.failure is not None:
            raise self.failure
        if event_id not in self.threads:
            return False, None
        return True, self.threads[event_id]


def make_relation_lookup(
    *,
    threads: dict[str, str | None] | None = None,
    client: object | None = None,
    failure: Exception | None = None,
) -> RelationLookup:
    """Return a real relation lookup over an in-memory set of admitted events.

    The real object rather than a mock, so a caller that starts relying on the
    journal-before-homeserver order, or on the per-turn memo, is tested against
    the behaviour it will actually get. Without an explicit ``client`` the
    homeserver serves a plain text event for any ID, which is what the old
    cache double did.
    """
    resolved_client = SimpleNamespace(client=client) if client is not None else _serving_client()
    return RelationLookup(
        store=cast("RelationView", FakeRelationStore(threads=dict(threads or {}), failure=failure)),
        runtime=resolved_client,  # type: ignore[arg-type]
    )


def _serving_client() -> SimpleNamespace:
    """Return a runtime whose homeserver answers any point lookup."""
    client = MagicMock()
    client.room_get_event = AsyncMock(side_effect=lambda _room_id, event_id: _make_room_get_event_response(event_id))
    return SimpleNamespace(client=client)


def make_conversation_reader_mock() -> ConversationReader:
    """Return a reader shaped like the projection one, serving an empty conversation."""
    page = ConversationPage(messages=(), refresh_pending=(), next_cursor=None)
    return cast(
        "ConversationReader",
        SimpleNamespace(
            may_have_unread_history=AsyncMock(return_value=False),
            hydration_was_truncated=AsyncMock(return_value=False),
            read=AsyncMock(return_value=page),
            read_strict=AsyncMock(return_value=page),
            latest_thread_event_id=AsyncMock(return_value=None),
            # A walk on the server again that read the whole conversation.
            hydrator=SimpleNamespace(rewalk=AsyncMock(return_value=True)),
        ),
    )


def test_runtime_paths(tmp_root: Path) -> RuntimePaths:
    """Create an isolated runtime context for one test config."""
    tmp_root.mkdir(parents=True, exist_ok=True)
    config_path = tmp_root / "config.yaml"
    config_path.write_text("router:\n  model: default\n", encoding="utf-8")
    return resolve_runtime_paths(
        config_path=config_path,
        storage_path=tmp_root / "mindroom_data",
        process_env={
            "MATRIX_HOMESERVER": "http://localhost:8008",
            "MINDROOM_NAMESPACE": "",
        },
    )


test_runtime_paths.__dict__["__test__"] = False


def flush_tool_call_logs() -> None:
    """Drain queued tool calls without closing their files."""
    tool_calls._report_notices(*tool_calls._TOOL_CALL_WRITER.sync(tool_calls._DrainItem(None, Event())))


def bind_runtime_paths(
    config: Config,
    runtime_paths: RuntimePaths,
) -> Config:
    """Return a runtime-bound copy of a test config.

    Unless the test config authors them, a reply waits no coalescing debounce and starts no automatic thread summary.
    A summary builds a model by name in the background, usually the reply's own ``default``, so it would take a turn
    that the test scripted for the reply. A config that authors no models gets the ``default`` model its entities name.
    """
    data = config.authored_model_dump()
    if not data.get("models"):
        data["models"] = {"default": {"provider": "openai", "id": "test-model"}}
    bound = validate_config_with_runtime(data, runtime_paths)
    persist_entity_accounts(bound, runtime_paths)
    authored_coalescing = config.defaults.coalescing
    if "debounce_ms" not in authored_coalescing.model_fields_set:
        bound.defaults.coalescing.debounce_ms = 0
    if "thread_summary_first_threshold" not in config.defaults.model_fields_set:
        # No test thread reaches this many messages.
        bound.defaults.thread_summary_first_threshold = sys.maxsize
    _TEST_RUNTIME_PATHS_BY_CONFIG_ID[id(bound)] = runtime_paths
    return bound


def runtime_paths_for(config: Config) -> RuntimePaths:
    """Return the explicit runtime context previously bound to a test config."""
    runtime_paths = _TEST_RUNTIME_PATHS_BY_CONFIG_ID.get(id(config))
    if runtime_paths is None:
        msg = "Test config is missing bound RuntimePaths"
        raise KeyError(msg)
    return runtime_paths
