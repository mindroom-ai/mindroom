"""Matrix session lifecycle helpers."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import ssl as ssl_module
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from itertools import chain, islice
from time import monotonic
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable
from urllib.parse import parse_qs, quote
from uuid import uuid4

import aiohttp
import nio
from nio.client.base_client import _SyncItem, logged_in_async
from nio.client.sliding_sync import live_event_count
from nio.durable.codec import freeze_event
from nio.store.database import DefaultStore, SqliteStore
from yarl import URL

from mindroom.constants import (
    RuntimePaths,
    encryption_keys_dir,
    runtime_matrix_homeserver,
    runtime_matrix_ssl_verify,
)
from mindroom.failure_text import failure_text
from mindroom.logging_config import get_logger
from mindroom.matrix.encrypted_event_metadata import encryption_visible_metadata
from mindroom.matrix.history_visibility import is_valid_history_state
from mindroom.matrix.http_protocol import HTTP_INGRESS_TYPES
from mindroom.matrix.server_features import homeserver_supports_strict_filtered_state
from mindroom.matrix_filtered_state import AUTHORIZATION_STATE_TYPES
from mindroom.startup_errors import PermanentStartupError
from mindroom.tls_trust import verifying_ssl_context

if TYPE_CHECKING:
    from collections.abc import (
        AsyncGenerator,
        AsyncIterator,
        Awaitable,
        Callable,
        Collection,
        Iterable,
        Iterator,
        Mapping,
    )
    from pathlib import Path

    from nio.client.async_client import AsyncDataT
    from nio.durable import DurableSync
    from nio.durable.crypto import CryptoRequest

    from mindroom.config.matrix import MatrixSyncMode


logger = get_logger(__name__)

_SINGLE_ATTEMPT_TRANSPORT: ContextVar[bool] = ContextVar("matrix_single_attempt_transport", default=False)
_SCOPED_TO_DEVICE_PREFIX = "mindroom-scoped-"


# A child task can inherit the ContextVar; scope exit must revoke that copy too.
@dataclass(slots=True)
class _ScopedToDeviceSend:
    client: MindRoomAsyncClient
    tx_id: str
    authorize: Callable[[], bool]
    active: bool = True


_SCOPED_TO_DEVICE_SEND: ContextVar[_ScopedToDeviceSend | None] = ContextVar("matrix_scoped_to_device", default=None)


@dataclass(slots=True)
class _ScopedRoomSend:
    client: MindRoomAsyncClient
    endpoint: str
    tx_id: str
    authorize: Callable[[], bool] | None
    wire_event_type: str | None
    validate_send: Callable[[], Awaitable[None]] | None
    active: bool = True


_SCOPED_ROOM_SEND: ContextVar[_ScopedRoomSend | None] = ContextVar("matrix_scoped_room_send", default=None)


class _RetiredScopedResponse:
    """Local acknowledgment consumed only by nio's durable HTTP transport."""

    status = 200

    @property
    def content(self) -> _RetiredScopedResponse:
        return self

    async def iter_chunked(self, _size: int) -> AsyncIterator[bytes]:
        yield b"{}"

    def release(self) -> None:
        pass


_SAME_ORIGIN_REDIRECT_LIMIT = 5
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_POST_REDIRECT_TO_GET_STATUSES = frozenset({301, 302, 303})

_PERMANENT_MATRIX_STARTUP_ERROR_CODES = frozenset(
    {
        "M_FORBIDDEN",
        "M_USER_DEACTIVATED",
        "M_UNKNOWN_TOKEN",
        "M_INVALID_USERNAME",
    },
)


class PermanentMatrixStartupError(PermanentStartupError):
    """Raised for Matrix startup failures that should not be retried."""


class MatrixSyncModeMismatchError(PermanentMatrixStartupError):
    """The durable store already belongs to a different sync mode."""

    def __init__(self, bound_mode: MatrixSyncMode) -> None:
        """Explain how to reopen the existing store without migrating it."""
        self.bound_mode = bound_mode
        super().__init__(f"Durable store mode cannot change. Restore matrix_sync.mode: {bound_mode} to reopen it")


class MatrixToDeviceSendAbortedError(RuntimeError):
    """The live authorization of an encrypted to-device message changed."""


class MatrixRoomSendAbortedError(RuntimeError):
    """The room-event PUT lost live authorization or would change its reserved transaction scope."""


class _MatrixTransportShutdownError(RuntimeError):
    """Raised when process shutdown has permanently fenced Matrix transport."""

    def __init__(self) -> None:
        super().__init__("Matrix transport is fenced for process shutdown")


@runtime_checkable
class _AsyncRequestHeaders(Protocol):
    async def prepare(self) -> None:
        """Prepare dynamic headers without blocking the event loop."""
        ...


_STATE_EVENT_STRING_FIELDS = ("type", "state_key", "sender", "event_id")
_FILTERED_STATE_QUERY_PARAM = "io.mindroom.types"


def _is_state_event(event: object) -> bool:
    """Return whether one room-state entry has the fields nio's room-state schema requires."""
    if not isinstance(event, dict):
        return False
    fields = cast("dict[str, object]", event)
    if not all(isinstance(fields.get(field), str) for field in _STATE_EVENT_STRING_FIELDS):
        return False
    timestamp = fields.get("origin_server_ts")
    return isinstance(timestamp, int) and not isinstance(timestamp, bool)


class _RoomStateResponse(nio.RoomGetStateResponse):
    """Room state checked field by field instead of by nio's JSON schema validation.

    nio validates every event with jsonschema on the event loop, hundreds of milliseconds per read of a room with
    thousands of state events. A body that is not a list answers with nio's error response, and an entry without the
    required fields is dropped. Track drops so snapshot readers can reject incomplete state for their event types.
    """

    is_strict_filtered_state: bool = False
    has_invalid_history_state: bool = False
    has_invalid_encryption_state: bool = False
    has_dropped_untyped_state_event: bool = False
    dropped_state_event_types: frozenset[str] = frozenset()

    @classmethod
    def from_dict(cls, parsed_dict: Any, room_id: str) -> _RoomStateResponse | nio.RoomGetStateError:  # noqa: ANN401
        """Keep the well-formed state events of one room-state body."""
        if not isinstance(parsed_dict, list):
            return cls.create_error(parsed_dict, room_id)
        events = []
        invalid_history = False
        dropped_untyped = False
        dropped_types: set[str] = set()
        for event in parsed_dict:
            valid_shape = _is_state_event(event)
            if valid_shape:
                events.append(event)
            elif isinstance(event, dict) and isinstance(event_type := event.get("type"), str):
                dropped_types.add(event_type)
            else:
                dropped_untyped = True
            if not invalid_history:
                invalid_history = not is_valid_history_state(event, has_wire_fields=valid_shape)
        response = cls(events, room_id)
        response.has_invalid_history_state = invalid_history
        response.has_invalid_encryption_state = "m.room.encryption" in dropped_types
        response.has_dropped_untyped_state_event = dropped_untyped
        response.dropped_state_event_types = frozenset(dropped_types)
        return response


def _strict_filtered_state_error(
    response: _RoomStateResponse | nio.RoomGetStateError,
    room_id: str,
    reason: str,
) -> nio.RoomGetStateError:
    transport = cast("aiohttp.ClientResponse | None", response.transport_response)
    error = nio.RoomGetStateError(
        message=f"Invalid strict filtered state: {reason}",
        status_code="M_UNKNOWN",
        room_id=room_id,
        http_status=transport.status if transport is not None else None,
    )
    error.transport_response = response.transport_response
    return error


def _validate_strict_filtered_state(
    response: _RoomStateResponse | nio.RoomGetStateError,
    room_id: str,
    wire_type_set: frozenset[str],
) -> _RoomStateResponse | nio.RoomGetStateError:
    # nio can decode arrays on non-200 responses and Matrix error objects on 200s or redirects.
    transport = cast("aiohttp.ClientResponse | None", response.transport_response)
    if isinstance(response, nio.RoomGetStateError):
        # Preserve HTTP error responses such as an explicit homeserver denial, never one from a redirect.
        if transport is not None and 400 <= transport.status < 600 and not transport.history:
            return response
        reason = "unexpected error response"
    elif transport is None or transport.status != 200 or transport.history:
        reason = "unexpected HTTP status or redirect"
    elif response.room_id != room_id or any(
        "room_id" in event and event["room_id"] != room_id for event in response.events
    ):
        reason = "mismatched room ID"
    elif (
        response.has_invalid_encryption_state
        or response.has_dropped_untyped_state_event
        or response.dropped_state_event_types
    ):
        reason = "invalid or dropped state events"
    elif any(event.get("type") not in wire_type_set for event in response.events):
        reason = "unexpected state event type"
    elif not any(event.get("type") == "m.room.create" and event.get("state_key") == "" for event in response.events):
        reason = "missing room creation event"
    else:
        return response
    return _strict_filtered_state_error(response, room_id, reason)


@contextmanager
def single_attempt_transport() -> Iterator[None]:
    """Disable nio retries in this task without changing request timeouts or the shared config."""
    token = _SINGLE_ATTEMPT_TRANSPORT.set(True)
    try:
        yield
    finally:
        _SINGLE_ATTEMPT_TRANSPORT.reset(token)


def _http_origin(url: URL) -> tuple[str, str, int | None]:
    # yarl's port property includes the default when the URL omits a port.
    return url.scheme.lower(), (url.raw_host or "").lower(), url.port


def _same_origin_redirect(url: URL, location: str | None) -> URL | None:
    if not location or not (location := location.strip()):
        return None
    try:
        reference = URL(location)
        if (reference.scheme or location.startswith("//")) and not reference.raw_host:
            return None
        target = url.join(reference)
        if target.raw_user is None and target.raw_password is None and _http_origin(target) == _http_origin(url):
            return target
    except ValueError:
        return None
    return None


@runtime_checkable
class _SyncWithRooms(Protocol):
    """The room section the durable to-device hook can inspect."""

    @property
    def rooms(self) -> nio.Rooms | Mapping[str, nio.SlidingSyncRoom]:
        """The already parsed room section."""
        ...


def _sync_room_evidence(
    rooms: nio.Rooms | Mapping[str, nio.SlidingSyncRoom],
) -> Iterator[tuple[str, bool, Iterable[object], Iterable[object]]]:
    """Project room boundaries, state snapshots and live timeline evidence."""
    if isinstance(rooms, nio.Rooms):
        for room_id in chain(rooms.invite, rooms.leave):
            yield room_id, True, (), ()
        for room_id, room in rooms.join.items():
            yield room_id, room.timeline.limited, room.state, room.timeline.events
    else:
        for room_id, room in rooms.items():
            boundary = (
                room.initial or room.limited or bool(room.stripped_state) or room.membership not in (None, "join")
            )
            start = len(room.timeline) - live_event_count(room)
            yield room_id, boundary, room.required_state, islice(room.timeline, start, None)


class MindRoomAsyncClient(nio.AsyncClient):
    """Matrix client for MindRoom-specific encrypted event behavior."""

    same_origin_redirects_only = False
    reject_redirects = False
    _process_shutdown_transport_fenced = False
    _transport_failure_logged = False
    cross_signed_device_id: str | None = None
    on_matrix_http_event: Callable[[nio.AuthenticatedToDeviceEvent], asyncio.Task[None] | None] | None = None
    on_sync_room_evidence: (
        Callable[[MindRoomAsyncClient, str, bool, Iterable[object], Iterable[object]], None] | None
    ) = None
    _matrix_http_pending: list[nio.AuthenticatedToDeviceEvent] | None = None
    _matrix_http_delivery: asyncio.Task[None] | None = None
    _matrix_http_closes = 0

    def _iter_to_device(self, response: nio.Response) -> Iterator[_SyncItem]:
        # Durable sync consumes this iterator in the synchronous body of its
        # transaction. Never yield a clear RPC to the record freezer (even for
        # malformed or unauthenticated RPCs). Deliver best-effort after commit.
        durable = self._durable_session
        if durable is not None and (inspect_room := self.on_sync_room_evidence) is not None:
            # The durable hook gives us the parsed room section before recovery can page missing history.
            assert isinstance(response, _SyncWithRooms)
            for room_id, boundary, state, timeline in _sync_room_evidence(response.rooms):
                inspect_room(self, room_id, boundary, state, timeline)
        # Nio calls this hook only with its sync response variants.
        for item in super()._iter_to_device(response):  # ty: ignore[invalid-argument-type]
            event = item.event
            if (
                durable is None
                or not isinstance(event, nio.UnknownToDeviceEvent)
                or event.type not in HTTP_INGRESS_TYPES
            ):
                yield item
            elif (
                not self._matrix_http_closes
                and self.on_matrix_http_event is not None
                and isinstance(event, nio.AuthenticatedToDeviceEvent)
            ):
                if self._matrix_http_pending is None:
                    self._matrix_http_pending = []
                    # Start on the next loop turn, even with an eager task factory.
                    self._matrix_http_delivery = asyncio.Task(self._deliver_matrix_http_events(durable))
                self._matrix_http_pending.append(event)

    async def _deliver_matrix_http_events(self, durable: DurableSync) -> None:
        try:
            # The capture can still be committing on the SQLite writer. The
            # barrier also rejects a rolled-back or closing durable session.
            await durable._make_durable()
            handler = self.on_matrix_http_event
            if handler is None or durable.closing or durable.closed or durable.poisoned or self._matrix_http_closes:
                return
            for event in self._matrix_http_pending or ():
                try:
                    handler(event)
                except Exception as exc:
                    # Do not log an exception that may contain the clear RPC.
                    logger.error("matrix_http_event_delivery_failed", error_type=type(exc).__name__)  # noqa: TRY400
        except (OSError, sqlite3.Error, nio.LocalProtocolError):
            # Volatile RPCs are dropped when the session is no longer usable.
            pass
        finally:
            self._matrix_http_pending = self._matrix_http_delivery = None

    async def close(self) -> None:
        """Discard volatile RPCs still waiting on durability and close HTTP transport."""
        self._matrix_http_closes += 1
        delivery = self._matrix_http_delivery
        if delivery is not None:
            delivery.cancel()
        try:
            try:
                await super().close()
            finally:
                if delivery is not None:
                    await asyncio.gather(delivery, return_exceptions=True)
        finally:
            self._matrix_http_pending = self._matrix_http_delivery = None
            self._matrix_http_closes -= 1

    @property
    def config(self) -> nio.AsyncClientConfig:
        """Return nio's config with task-local retry limits during single-attempt requests."""
        if _SINGLE_ATTEMPT_TRANSPORT.get():
            return replace(self._config, max_limit_exceeded=0, max_timeouts=0)
        return self._config

    @config.setter
    def config(self, value: nio.AsyncClientConfig) -> None:
        self._config = value

    @property
    def process_shutdown_transport_fenced(self) -> bool:
        """Return whether orderly shutdown permanently closed new transport."""
        return self._process_shutdown_transport_fenced

    @contextmanager
    def scoped_room_send(
        self,
        room_id: str,
        tx_id: str,
        authorize: Callable[[], bool] | None,
        *,
        wire_event_type: str | None = None,
        validate_send: Callable[[], Awaitable[None]] | None = None,
    ) -> Iterator[None]:
        """Fence each room-event PUT, not nio's preceding member reads or key sharing."""
        scope = _ScopedRoomSend(
            self,
            f"/rooms/{quote(room_id, safe='')}/send",
            quote(tx_id, safe=""),
            authorize,
            wire_event_type,
            validate_send,
        )
        token = _SCOPED_ROOM_SEND.set(scope)
        try:
            yield
        finally:
            scope.active = False
            _SCOPED_ROOM_SEND.reset(token)

    def _room_send_authorization(self, endpoint: str, tx_id: str) -> Callable[[], Awaitable[bool]] | None:
        scope = _SCOPED_ROOM_SEND.get()
        if scope is None or scope.client is not self or scope.tx_id != tx_id:
            return None
        room_endpoint, _, event_type = endpoint.rpartition("/")
        if not room_endpoint.endswith(scope.endpoint):
            return None
        if scope.wire_event_type is not None and event_type != quote(scope.wire_event_type, safe=""):
            raise MatrixRoomSendAbortedError
        authorize, validate_send = scope.authorize, scope.validate_send
        if authorize is None and validate_send is None:
            return None

        def allowed() -> bool:
            return scope.active and (authorize is None or authorize())

        async def check() -> bool:
            if not allowed():
                return False
            if validate_send is None:
                return True
            try:
                await validate_send()
            except Exception as error:
                raise MatrixRoomSendAbortedError from error
            return allowed()

        return check

    @contextmanager
    def scoped_to_device_send(
        self,
        authorize: Callable[[], bool],
        *,
        delivery_digest: str | None = None,
    ) -> Iterator[str]:
        """Bind live authorization to one encrypted transaction, including exact retries."""
        scope = _ScopedToDeviceSend(self, f"{_SCOPED_TO_DEVICE_PREFIX}{delivery_digest or uuid4()}", authorize)
        token = _SCOPED_TO_DEVICE_SEND.set(scope)
        try:
            yield scope.tx_id
        finally:
            scope.active = False
            _SCOPED_TO_DEVICE_SEND.reset(token)

    def _scoped_to_device(self, tx_id: str) -> _ScopedToDeviceSend | None:
        scope = _SCOPED_TO_DEVICE_SEND.get()
        return scope if scope is not None and scope.active and scope.client is self and scope.tx_id == tx_id else None

    async def retire_pending_encrypted_to_device(self, expected_tx_id: str | None = None) -> None:
        """Retire a denied transaction, or any retained pinned ciphertext on desktop-store open."""
        if (session := self._durable_session) is not None:
            await session._make_durable()
            outbound = session._outbound

            def matching_request() -> CryptoRequest | None:
                pending, fingerprint = outbound.crypto._pending_state()
                if pending is None:
                    return None
                request, _ = pending
                matches = fingerprint is not None if expected_tx_id is None else request.request_id == expected_tx_id
                return request if matches else None

            if matching_request() is None:
                return
            async with outbound.async_transaction():
                # Transaction entry can await a commit that changed the pending request.
                if (request := matching_request()) is None:
                    return
                # Consume the request as nio would on acknowledgment, without rewinding Olm.
                _, observations = outbound.crypto.apply(request, {})
                if observations:
                    session._publish_records(
                        tuple(freeze_event(_SyncItem("to_device", event)) for event in observations),
                    )
            session._changed.set()
        elif self._pending_encrypted_to_device is not None and self._pending_encrypted_to_device[0] == expected_tx_id:
            self._pending_encrypted_to_device = None

    async def send(
        self,
        method: str,
        path: str,
        data: None | str | AsyncDataT = None,
        headers: dict[str, str] | None = None,
        trace_context: object = None,
        timeout: float | None = None,  # noqa: ASYNC109 - nio's request timeout parameter
    ) -> aiohttp.ClientResponse:
        """Prepare dynamic request headers before every transport attempt and bound ``timeout=0`` requests."""
        self._assert_transport_open()
        path_only, _, query = path.partition("?")
        endpoint, _, tx_id = path_only.rpartition("/")
        is_put = method.upper() == "PUT"
        room_send_authorize = self._room_send_authorization(endpoint, tx_id) if is_put else None
        scoped = is_put and endpoint.endswith("/sendToDevice/m.room.encrypted")
        scoped_tx_id = tx_id if scoped and tx_id.startswith(_SCOPED_TO_DEVICE_PREFIX) else None
        if scoped_tx_id and self._durable_session and self._scoped_to_device(scoped_tx_id) is None:
            # Local-only acknowledgment: nio retires it in its outbound transaction without any wire effect.
            return cast("aiohttp.ClientResponse", _RetiredScopedResponse())
        custom_headers = self.config.custom_headers
        if isinstance(custom_headers, _AsyncRequestHeaders):
            await custom_headers.prepare()
        self._assert_transport_open()
        # aiohttp can replay custom headers and request bodies on cross-origin redirects.
        # Do not let either aiohttp or our manual redirect policy leave the strict state endpoint.
        reject_redirects = self.reject_redirects or (
            bool(query) and _FILTERED_STATE_QUERY_PARAM in parse_qs(query, keep_blank_values=True)
        )
        allow_redirects = not (
            custom_headers
            or self.same_origin_redirects_only
            or reject_redirects
            or scoped_tx_id is not None
            or room_send_authorize is not None
        )
        # nio retries connection errors while logging only "Timed out", so name the real cause here.
        bound = self.config.request_timeout
        no_total_timeout = timeout == 0 and not isinstance(timeout, bool) and bound > 0
        try:
            if not allow_redirects or no_total_timeout:
                request_timeout = (
                    aiohttp.ClientTimeout(total=None, connect=bound, sock_connect=bound, sock_read=bound)
                    if no_total_timeout
                    else aiohttp.ClientTimeout(total=bound if timeout is None else timeout)
                )
                response = await self._send_with_transport_policy(
                    method,
                    path,
                    data=data,
                    headers=headers,
                    trace_context=trace_context,
                    request_timeout=request_timeout,
                    allow_redirects=allow_redirects,
                    reject_redirects=reject_redirects,
                    scoped_tx_id=scoped_tx_id,
                    room_send_authorize=room_send_authorize,
                )
            else:
                response = await super().send(method, path, data, headers, trace_context, timeout)
        except (aiohttp.ClientConnectionError, TimeoutError) as exc:
            self._log_transport_failure(exc)
            raise
        self._transport_failure_logged = False
        return response

    def _assert_transport_open(self) -> None:
        if self._process_shutdown_transport_fenced:
            raise _MatrixTransportShutdownError

    async def _http_session(self) -> aiohttp.ClientSession:
        self._assert_transport_open()
        try:
            session = await super()._http_session()
        except nio.LocalProtocolError:
            # Close and the process shutdown fence can race the same durability wait.
            self._assert_transport_open()
            raise
        self._assert_transport_open()
        return session

    async def _send_with_transport_policy(  # noqa: C901 - enforce transport policy on each bounded redirect
        self,
        method: str,
        path: str,
        *,
        data: None | str | AsyncDataT,
        headers: dict[str, str] | None,
        trace_context: object,
        request_timeout: aiohttp.ClientTimeout,
        allow_redirects: bool,
        reject_redirects: bool,
        scoped_tx_id: str | None,
        room_send_authorize: Callable[[], Awaitable[bool]] | None,
    ) -> aiohttp.ClientResponse:
        """Send with explicit timeout and redirect policy rather than nio defaults."""
        session = await self._http_session()
        request_headers = dict(headers) if headers is not None else {}
        if self.config.custom_headers is not None:
            request_headers.update(self.config.custom_headers)
        request_ssl = self.ssl if self.ssl is not None else True
        url: str | URL = self.homeserver + path
        remaining_redirects = _SAME_ORIGIN_REDIRECT_LIMIT
        method = method.upper()
        total = request_timeout.total
        # aiohttp treats a nonpositive or absent total as unbounded.
        deadline = monotonic() + total if total is not None and total > 0 else None
        hop_timeout = request_timeout

        async def authorize_attempt(
            req: aiohttp.ClientRequest,
            send: aiohttp.ClientHandlerType,
        ) -> aiohttp.ClientResponse:
            # Recheck live policy after the durability wait, including aiohttp's own redirects and retries.
            self._assert_transport_open()
            if room_send_authorize is not None:
                if not await room_send_authorize():
                    raise MatrixRoomSendAbortedError
                self._assert_transport_open()
            if scoped_tx_id is not None:
                scope = self._scoped_to_device(scoped_tx_id)
                if scope is None or not scope.authorize():
                    await self.retire_pending_encrypted_to_device(scoped_tx_id)
                    raise MatrixToDeviceSendAbortedError
            return await send(req)

        while True:
            self._assert_transport_open()
            if deadline is not None:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    msg = "Matrix request exhausted its total timeout."
                    raise TimeoutError(msg)
                hop_timeout = aiohttp.ClientTimeout(
                    total=remaining,
                    connect=request_timeout.connect,
                    sock_connect=request_timeout.sock_connect,
                    sock_read=request_timeout.sock_read,
                    ceil_threshold=request_timeout.ceil_threshold,
                )
            response = await session.request(
                method,
                url,
                data=data,
                ssl=request_ssl,
                headers=request_headers,
                trace_request_ctx=trace_context,
                timeout=hop_timeout,
                allow_redirects=allow_redirects,
                middlewares=(authorize_attempt,),
            )
            if allow_redirects or reject_redirects or response.status not in _REDIRECT_STATUSES:
                return response
            target = (
                _same_origin_redirect(response.url, response.headers.get("Location")) if remaining_redirects else None
            )
            if target is None:
                return self._refuse_redirect(response, limit_exceeded=not remaining_redirects)
            if response.status == 303 and method not in {"GET", "HEAD", "POST"}:
                return response  # Do not turn a Matrix PUT or DELETE into a GET.
            if response.status in _POST_REDIRECT_TO_GET_STATUSES and method == "POST":
                method, data = "GET", None
                request_headers = {
                    key: value
                    for key, value in request_headers.items()
                    if key.lower() not in {"content-length", "content-type"}
                }
            elif data is not None and not isinstance(data, (bytes, str)):
                return response  # A streamed body cannot safely be sent again.
            response.release()
            url = target
            remaining_redirects -= 1

    def _refuse_redirect(self, response: aiohttp.ClientResponse, *, limit_exceeded: bool) -> aiohttp.ClientResponse:
        """Keep the response for custom-header clients; fail permanently for strict registration."""
        if not self.same_origin_redirects_only:
            return response
        response.release()
        reason = (
            "exceeded the redirect limit"
            if limit_exceeded
            else "redirected outside its origin or returned an invalid redirect"
        )
        msg = f"Matrix homeserver {reason}. Configure MATRIX_HOMESERVER with the canonical homeserver URL."
        raise matrix_startup_error(msg, permanent=True)

    @logged_in_async
    async def room_get_state(self, room_id: str) -> nio.RoomGetStateResponse | nio.RoomGetStateError:
        """Fetch a room's full state through ``_RoomStateResponse``."""
        method, path = nio.Api.room_get_state(self.access_token, room_id)
        return await self._send(_RoomStateResponse, method, path, response_data=(room_id,))

    async def room_get_authorization_state(self, room_id: str) -> nio.RoomGetStateResponse | nio.RoomGetStateError:
        """Read the state needed for room history authorization."""
        response = await self.room_get_filtered_state(room_id, AUTHORIZATION_STATE_TYPES)
        if (
            isinstance(response, _RoomStateResponse)
            and response.is_strict_filtered_state
            and response.has_invalid_history_state
        ):
            return _strict_filtered_state_error(response, room_id, "invalid history state")
        return response

    @logged_in_async
    async def room_get_filtered_state(
        self,
        room_id: str,
        event_types: Collection[str],
    ) -> nio.RoomGetStateResponse | nio.RoomGetStateError:
        """Use strict exact-type filtering only when the homeserver advertises fail-closed reads."""
        if any(not isinstance(event_type, str) for event_type in event_types):
            msg = "Room state event types must be strings"
            raise TypeError(msg)
        requested_types = tuple(dict.fromkeys(event_types))
        # The server treats '*' as a wildcard; don't turn a literal request into a pattern.
        if not requested_types or any(not event_type or "*" in event_type for event_type in requested_types):
            return await self.room_get_state(room_id)
        requested_create = "m.room.create" in requested_types
        wire_types = requested_types if requested_create else (*requested_types, "m.room.create")
        if not isinstance(self.homeserver, str) or not self.homeserver.startswith(("http://", "https://")):
            return await self.room_get_state(room_id)
        self._assert_transport_open()
        custom_headers = self.config.custom_headers
        if isinstance(custom_headers, _AsyncRequestHeaders):
            await custom_headers.prepare()
            self._assert_transport_open()
        headers = (
            None
            if custom_headers is None
            else {name: custom_headers[name] for name in custom_headers if name.lower() != "authorization"}
        )
        supported = await homeserver_supports_strict_filtered_state(
            self.homeserver,
            ssl=self.ssl,
            headers=headers,
            can_probe=lambda: not self.process_shutdown_transport_fenced,
        )
        self._assert_transport_open()
        if not supported:
            return await self.room_get_state(room_id)
        path = nio.Api._build_path(
            ["rooms", room_id, "state"],
            {_FILTERED_STATE_QUERY_PARAM: json.dumps(list(wire_types), separators=(",", ":"))},
        )
        response = await self._send(_RoomStateResponse, "GET", path, response_data=(room_id,))
        response = _validate_strict_filtered_state(response, room_id, frozenset(wire_types))
        if isinstance(response, _RoomStateResponse):
            response.is_strict_filtered_state = True
            if not requested_create:
                response.events = [event for event in response.events if event.get("type") != "m.room.create"]
        return response

    def _log_transport_failure(self, error: BaseException) -> None:
        """Warn once per outage with the real cause; repeats stay at debug until the homeserver answers."""
        log = logger.debug if self._transport_failure_logged else logger.warning
        self._transport_failure_logged = True
        log(
            "matrix_request_transport_failed",
            homeserver=self.homeserver,
            error_type=type(error).__name__,
            error=failure_text(error),
        )

    def begin_process_shutdown_transport_fence(self) -> None:
        """Permanently refuse new requests before owned work is drained."""
        self._process_shutdown_transport_fenced = True

    def encrypt(
        self,
        room_id: str,
        message_type: str,
        content: dict[Any, Any],
    ) -> tuple[str, dict[str, Any]]:
        """Expose coarse delivery markers needed without decrypting room history."""
        encrypted_message_type, encrypted_content = super().encrypt(
            room_id,
            message_type,
            content,
        )
        encrypted_content.update(encryption_visible_metadata(content))
        return encrypted_message_type, encrypted_content


def require_runtime_paths_arg(runtime_paths: object) -> RuntimePaths:
    """Reject stale positional call shapes with a clear error."""
    if isinstance(runtime_paths, RuntimePaths):
        return runtime_paths
    msg = (
        "matrix_client() requires RuntimePaths as its second argument. "
        "Call matrix_client(homeserver, runtime_paths, user_id=...)"
    )
    raise TypeError(msg)


def matrix_startup_error(
    message: str,
    *,
    response: object | None = None,
    permanent: bool = False,
) -> ValueError:
    """Return the appropriate startup exception type for a Matrix failure."""
    if permanent:
        return PermanentMatrixStartupError(message)
    if isinstance(response, nio.ErrorResponse) and response.status_code in _PERMANENT_MATRIX_STARTUP_ERROR_CODES:
        return PermanentMatrixStartupError(message)
    return ValueError(message)


def maybe_ssl_context(
    homeserver: str,
    runtime_paths: RuntimePaths,
    *,
    shared: bool = True,
) -> ssl_module.SSLContext | None:
    """Return the configured Matrix SSL context when HTTPS requires one.

    MATRIX_SSL_VERIFY=false applies only to the configured MATRIX_HOMESERVER, so any other homeserver,
    such as one the desktop bridge signs in to, keeps certificate verification.
    A verifying context is shared unless ``shared=False``, so a client that changes the context must pass that.
    """
    if homeserver.startswith("https://"):
        configured_homeserver = homeserver.rstrip("/") == runtime_matrix_homeserver(runtime_paths).rstrip("/")
        if configured_homeserver and not runtime_matrix_ssl_verify(runtime_paths=runtime_paths):
            ssl_context = ssl_module.create_default_context()
            ssl_context.check_hostname = False
            ssl_context.verify_mode = ssl_module.CERT_NONE
        else:
            ssl_context = verifying_ssl_context(runtime_paths.process_env, shared=shared)
        return ssl_context
    return None


_OLM_PATH_ESCAPES = str.maketrans(
    {char: f"%{ord(char):02X}" for char in "%/\\\0" + (':<>"|?*' if os.name == "nt" else "")},
)


def olm_store_dir(user_id: str, runtime_paths: RuntimePaths) -> Path:
    """Return the per-user encryption store directory as one path component."""
    safe_user_id = user_id.replace(":", "_").replace("@", "").translate(_OLM_PATH_ESCAPES)
    if safe_user_id in {"", ".", ".."}:
        msg = "Matrix user ID does not name an encryption store directory."
        raise ValueError(msg)
    return encryption_keys_dir(runtime_paths=runtime_paths) / safe_user_id


def olm_store_database(user_id: str, device_id: str) -> tuple[str, type[DefaultStore | SqliteStore]]:
    """Return the database basename and the nio source store class for adoption."""
    default_name = f"{user_id}_{device_id}.db"
    safe_name = default_name.translate(_OLM_PATH_ESCAPES)
    # DefaultStore derives legacy trust sidecars from the raw IDs, not the supplied database name.
    return safe_name, DefaultStore if safe_name == default_name else SqliteStore


def olm_store_exists(user_id: str, device_id: str, runtime_paths: RuntimePaths) -> bool:
    """Return whether the persisted olm store for one device is present on disk."""
    database_name, _ = olm_store_database(user_id, device_id)
    return (olm_store_dir(user_id, runtime_paths) / database_name).is_file()


def matrix_client_config(
    *,
    http_headers: Mapping[str, str] | None = None,
) -> nio.AsyncClientConfig:
    """Return nio config, copying plain headers while preserving request-time mappings."""
    custom_headers = dict(http_headers) if isinstance(http_headers, dict) else http_headers
    return nio.AsyncClientConfig(
        store_sync_tokens=True,
        custom_headers=cast("dict[str, str] | None", custom_headers),
        # Agents trust devices on first use and never verify interactively;
        # accept a peer device's re-registered olm identity (trust reset)
        # instead of keeping stale keys that silently break E2EE and calls.
        replace_rotated_device_keys=True,
        # nio retries a failed request forever by default. Ten retries of a connection failure or timeout
        # span about 100 s of nio's doubling backoff, outlasting a homeserver restart of about a minute; a 429
        # is retried twenty times, each after the wait the server asks for. Sync uses its own bounded transport.
        max_timeouts=10,
        max_limit_exceeded=20,
    )


def create_matrix_http_client(
    homeserver: str,
    runtime_paths: RuntimePaths,
    user_id: str,
    *,
    http_headers: Mapping[str, str] | None = None,
) -> MindRoomAsyncClient:
    """Create an HTTP-only client that cannot open the managed crypto store."""
    runtime_paths = require_runtime_paths_arg(runtime_paths)
    client = MindRoomAsyncClient(
        homeserver,
        user_id,
        store_path=None,
        config=replace(matrix_client_config(http_headers=http_headers), encryption_enabled=False),
        ssl=maybe_ssl_context(homeserver, runtime_paths=runtime_paths),
    )
    client.user_id = user_id
    return client


@asynccontextmanager
async def matrix_client(
    homeserver: str,
    runtime_paths: RuntimePaths,
    user_id: str,
    *,
    same_origin_redirects_only: bool = False,
) -> AsyncGenerator[nio.AsyncClient]:
    """Open an HTTP-only Matrix client for one account and close it afterwards."""
    client = create_matrix_http_client(homeserver, runtime_paths, user_id)
    client.same_origin_redirects_only = same_origin_redirects_only
    try:
        yield client
    finally:
        await client.close()


async def login_flows(
    homeserver: str,
    runtime_paths: RuntimePaths,
    *,
    http_headers: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Return login methods advertised by one Matrix homeserver."""
    client = create_matrix_http_client(homeserver, runtime_paths, "", http_headers=http_headers)
    try:
        response = await client.login_info()
    finally:
        await client.close()
    if isinstance(response, nio.LoginInfoResponse):
        return tuple(response.flows)
    msg = f"Failed to query Matrix login methods: {response}"
    raise matrix_startup_error(msg, response=response)


__all__ = [
    "MatrixRoomSendAbortedError",
    "MatrixSyncModeMismatchError",
    "MatrixToDeviceSendAbortedError",
    "MindRoomAsyncClient",
    "PermanentMatrixStartupError",
    "create_matrix_http_client",
    "login_flows",
    "matrix_client",
    "matrix_client_config",
    "matrix_startup_error",
    "maybe_ssl_context",
    "olm_store_database",
    "olm_store_dir",
    "olm_store_exists",
    "require_runtime_paths_arg",
    "single_attempt_transport",
]
