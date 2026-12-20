"""Public helpers that plugin HTTP routes and plugin tools import."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import re
from collections import Counter
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass, field
from functools import partial
from hmac import compare_digest
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, TypeGuard, cast, overload

import nio
from fastapi import HTTPException, Path, Request, WebSocket, WebSocketDisconnect, status
from fastapi.requests import HTTPConnection

from mindroom.api import plugin_origins
from mindroom.api.app_state import ensure_app_state
from mindroom.api.auth import is_administrator
from mindroom.api.client_sessions import (
    SESSION_PROTOCOL,
    allowed_client_origin,
    authenticated_client_user_id,
    client_session_guard,
    client_session_store,
    has_any_session_subprotocol,
    offered_session,
    presented_ws_session,
)
from mindroom.api.config_lifecycle import (
    bind_current_request_snapshot,
    embedded_room_api_app,
    rebind_current_request_snapshot,
    require_api_state,
)
from mindroom.api.connection_agents import build_connection_agent_target
from mindroom.api.plugin_routes import published_plugins
from mindroom.api.room_reads import bounded_room_read, read_in_room
from mindroom.api.verified_room_state import (
    AUTH_STATE_TYPES,
    POWER_STATE_TYPES,
    valid_matrix_user_id,
    verified_create,
    verified_room_state_events,
)
from mindroom.authorization import is_sender_allowed_for_agent_oauth_connection, is_sender_allowed_for_responder
from mindroom.config.agent import RoomReplyMode  # noqa: TC001 - Pydantic resolves RoomModes when a route returns it.
from mindroom.constants import HOOK_MESSAGE_RECEIVED_DEPTH_KEY, ORIGINAL_SENDER_KEY
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.entity_directory import entity_directory
from mindroom.event_sources import (
    EventSourceDeliveryReceipts,
    EventSourceInactiveError,
    EventSourceReceiptReadError,
    normalize_receipt_filters,
)
from mindroom.hooks.state import group_room_state_events
from mindroom.hooks.types import RoomStateEvent, format_hook_source
from mindroom.logging_config import get_logger
from mindroom.matrix.agent_authored import carries_agent_authored_marker
from mindroom.matrix.client_visible_messages import read_verified_message
from mindroom.matrix.history_visibility import RoomHistory, RoomHistoryState, is_valid_history_timestamp
from mindroom.matrix.reserved_content import validate_plugin_content_keys
from mindroom.matrix.room_membership import capture_room_dispatch_evidence
from mindroom.matrix.room_power import (
    ROOM_ADMIN_POWER_LEVEL,
    send_power_level,
    user_power_level,
    valid_power_levels,
)
from mindroom.matrix.room_reconciliation import room_state_snapshot_from_events
from mindroom.matrix.room_thread_mode import reconcile_room_thread_mode
from mindroom.matrix_content_keys import (
    MEMBER_NOTIFICATION_CONTENT_KEY,
    STREAM_STATUS_CANCELLED,
    STREAM_STATUS_COMPLETED,
    STREAM_STATUS_ERROR,
    STREAM_STATUS_INTERRUPTED,
    STREAM_STATUS_KEY,
    is_member_notification,
)
from mindroom.matrix_filtered_state import AUTHORIZATION_STATE_TYPES, read_filtered_room_state, room_state_complete
from mindroom.matrix_identifiers import storable_matrix_id
from mindroom.oauth.credential_lifecycle import resolve_oauth_credential_context
from mindroom.oauth.providers import OAuthProviderError
from mindroom.oauth.service import current_oauth_access_token, oauth_provider_service_account_configured
from mindroom.origins import allowed_client_origins
from mindroom.plugin_context import PluginContext, build_plugin_context
from mindroom.plugin_worker_relay import WorkerRelay, open_worker_relay
from mindroom.reactive_triggers.matching import is_human_room_trigger_actor
from mindroom.requester_identity import is_access_checked_requester_id, resolve_human_requester_alias
from mindroom.response_admission import ResponseAdmissionRefusedError
from mindroom.room_agent_access import (
    AgentWorkspace,
    admission_room_members,
    joined_room_members,
    room_agent_workspaces,
    room_execution_identity,
)
from mindroom.room_settings import (
    REPLY_MODE,
    THREAD_MODE,
    RoomSetting,
    RoomThreadMode,
    request_thread_mode_republish,
    resolve_room_setting,
    write_room_setting,
)
from mindroom.room_steward import joined_bot, room_poster, room_steward
from mindroom.runtime_env_policy import COMPUTER_ALLOWED_ORIGINS_ENV
from mindroom.steward_duties import moderator_rights_message
from mindroom.terminal.client import WorkerTerminals
from mindroom.terminal.resolution import agent_terminals
from mindroom.terminal.session import TerminalError
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.plugins import PLUGIN_NAME_SCOPE_KEY, PluginInactiveError, config_plugins

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
    from types import EllipsisType
    from typing import Self

    from fastapi import FastAPI

    from mindroom.api.client_sessions import ClientSession
    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.event_sources import EventSourceEmitter
    from mindroom.matrix.room_reconciliation import RoomStateSnapshot
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

logger = get_logger(__name__)

# Plugin routes import these from outside src/, so they stay public though no module here imports them.
__all__ = [
    "AgentWorkspace",
    "ClientUser",
    "RoomHistory",
    "RoomMessenger",
    "RoomModes",
    "RoomPower",
    "RoomReader",
    "TerminalError",
    "WorkerRelay",
    "WorkerTerminals",
    "acknowledged_authored_reply",
    "client_origins",
    "client_rooms",
    "client_session_guard",
    "client_stream",
    "client_user_oauth_access_token",
    "event_source_delivery_receipts",
    "event_source_emitter",
    "plugin_context",
    "plugin_origin_url",
    "require_client_user",
    "require_platform_administrator",
    "require_room_member",
    "require_room_messenger",
    "require_room_reader",
    "runtime_room_reader",
    "stream_room_reader",
    "tool_room_plaintext_power",
    "verified_message_room_state",
    "worker_relay",
]

# A stream in a room rechecks its user's membership this long after each check.
_MEMBERSHIP_RECHECK_SECONDS = 60.0
# Each stream holds a membership recheck and whatever its route attaches, such as a terminal or a workspace watcher;
# a client opens a few streams for each room it shows, so a user rarely needs more than this many at once.
_STREAMS_PER_USER = 16
# Each user's open streams in this process, across every route on client_stream.
_open_streams: Counter[str] = Counter()
# The websocket counterpart of HTTP 401, from the private-use range: the client signs in again.
_SESSION_ENDED_CLOSE_CODE = 4401
_NOT_A_MEMBER = "Not a member of this room."
_MAX_NOTIFY_MENTIONS = 32
_PLAINTEXT_POWER_FAILED = "Room encryption and power could not be verified; try again."
_TERMINAL_STREAM_STATUSES = frozenset(
    {
        STREAM_STATUS_CANCELLED,
        STREAM_STATUS_COMPLETED,
        STREAM_STATUS_ERROR,
        STREAM_STATUS_INTERRUPTED,
    },
)


@dataclass(frozen=True)
class ClientUser:
    """The Matrix user a client session belongs to."""

    user_id: str


async def require_client_user(request: Request) -> ClientUser:
    """Resolve an authenticated client user, or answer 401."""
    return ClientUser(authenticated_client_user_id(request))


async def require_room_member(request: Request, room_id: Annotated[str, Path()]) -> ClientUser:
    """Return the client session's user once they are joined to ``room_id``, answering 401, 403 or 503 otherwise.

    The user is always the session's: as a dependency, FastAPI fills every parameter from the request, so one naming
    the user would let the caller choose it. For the same reason ``room_id`` comes only from the route's path: a route
    without a ``{room_id}`` answers 422 rather than check a room the query string names.
    """
    user = await require_client_user(request)
    await admission_room_members(request, user.user_id, room_id)
    return user


# The last symbol of a canonical, unpadded 32-byte base64url value has two zero pad bits.
_PROOF_VALUE = re.compile(r"[A-Za-z0-9_-]{42}[AEIMQUYcgkosw048]")


def _valid_proof_value(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and _PROOF_VALUE.fullmatch(value) is not None


def _matches_revision_proof(
    proof: str,
    identities: tuple[str, str, str, str, str],
    original_nonce: object,
    revision_nonce: object,
) -> bool:
    """Check possession of both ciphertext-only nonces, bound to the authenticated identity."""
    if not _valid_proof_value(original_nonce) or not _valid_proof_value(revision_nonce):
        return False
    if any("\0" in identifier for identifier in identities):
        return False
    fields = ("mindroom.e2ee.revision.v1", *identities, original_nonce, revision_nonce)
    expected = base64.urlsafe_b64encode(hashlib.sha256("\0".join(fields).encode()).digest()).rstrip(b"=")
    return compare_digest(expected, proof.encode("ascii"))


async def _verified_message_snapshot(
    client: nio.AsyncClient,
    room_id: str,
    event_types: tuple[str, ...],
) -> tuple[dict[str, dict[str, RoomStateEvent]], RoomHistoryState, bool] | None:
    types = tuple(dict.fromkeys((*event_types, *AUTHORIZATION_STATE_TYPES)))
    response = await read_filtered_room_state(client, room_id, types)
    if not isinstance(response, nio.RoomGetStateResponse) or not room_state_complete(response, room_id, types):
        return None
    snapshot = group_room_state_events(response.events, types)
    if snapshot is None or any(
        not row.event_id or row.origin_server_ts is None or not valid_matrix_user_id(row.sender)
        for bucket in snapshot.values()
        for row in bucket.values()
    ):
        return None
    state = RoomHistoryState.from_response(response)
    encryption = snapshot["m.room.encryption"]
    if state.create_event is None or (
        encryption and (set(encryption) != {""} or encryption[""].content.get("algorithm") != "m.megolm.v1.aes-sha2")
    ):
        return None
    return snapshot, state, bool(encryption)


async def _verified_source_timestamp(
    client: nio.AsyncClient,
    room_id: str,
    event_id: str,
    timestamp: int,
    sender: str,
    thread_id: str | None,
    *,
    encrypted: bool,
) -> int | None:
    live = await read_verified_message(client, room_id, event_id, encrypted=encrypted, inline_text_only=True)
    if live is None:
        return None
    source = live.message
    if (
        source.sender != sender
        or source.latest_event_id != event_id
        or source.timestamp != timestamp
        or carries_agent_authored_marker(source.content)
        or not source.thread_id_known
        or not (source.thread_id == thread_id or (thread_id == event_id and live.can_be_thread_root))
    ):
        return None
    return source.timestamp


async def _verified_reply_timestamps(
    client: nio.AsyncClient,
    room_id: str,
    event_id: str,
    revision_event_id: str,
    sender_id: str,
    thread_id: str | None,
    user_id: str,
    revision_proof: str | None,
) -> tuple[int, int] | None:
    live = await read_verified_message(client, room_id, event_id, encrypted=revision_proof is not None)
    if live is None:
        return None
    reply = live.message
    if (
        reply.sender != sender_id
        or not reply.thread_id_known
        or reply.thread_id != thread_id
        or reply.latest_event_id != revision_event_id
        or (STREAM_STATUS_KEY in reply.content and reply.stream_status not in _TERMINAL_STREAM_STATUSES)
        or (
            revision_proof is not None
            and not _matches_revision_proof(
                revision_proof,
                (room_id, event_id, revision_event_id, sender_id, user_id),
                live.original_nonce,
                live.revision_nonce,
            )
        )
    ):
        return None
    latest = reply.edited_timestamp
    return (reply.timestamp, latest if latest is not None else reply.timestamp)


async def _verified_room_message_snapshot(
    client: nio.AsyncClient,
    room_id: str,
    requested: tuple[str, ...],
    event_id: str,
    revision_event_id: str,
    sender_id: str,
    thread_id: str | None,
    user_id: str,
    revision_proof: str | None,
    source: tuple[str, int] | None,
) -> dict[str, dict[str, RoomStateEvent]] | None:
    expected_encryption = revision_proof is not None
    reply_timestamps = await _verified_reply_timestamps(
        client,
        room_id,
        event_id,
        revision_event_id,
        sender_id,
        thread_id,
        user_id,
        revision_proof,
    )
    if reply_timestamps is None:
        return None
    timestamps = list(reply_timestamps)
    if source is not None:
        source_ts = await _verified_source_timestamp(
            client,
            room_id,
            *source,
            user_id,
            thread_id,
            encrypted=expected_encryption,
        )
        if source_ts is None:
            return None
        timestamps.append(source_ts)
    # Snapshot the audience only after potentially slow event, replacement and source reads.
    loaded = await _verified_message_snapshot(client, room_id, requested)
    if loaded is None:
        return None
    snapshot, state, encrypted = loaded
    if encrypted != expected_encryption or not {user_id, sender_id} <= state.joined_members.keys():
        return None
    for member_id in {user_id, sender_id}:
        history = await state.history_for(client, room_id, member_id)
        if history is None or not all(history.allows_timestamp(ts) for ts in timestamps):
            return None
    return {event_type: snapshot[event_type] for event_type in requested}


async def verified_message_room_state(
    request: Request,
    room_id: str,
    *,
    event_id: str,
    revision_event_id: str,
    sender_id: str,
    thread_id: str | None,
    event_types: tuple[str, ...],
    revision_proof: str | None = None,
    source_event_id: str | None = None,
    source_timestamp_ms: int | None = None,
) -> dict[str, dict[str, RoomStateEvent]] | None:
    """Verify a live message revision (and optionally its human source) for an authenticated client.

    Without a proof, accept only plaintext rooms. In encrypted rooms the caller must prove possession of
    both decrypted revision nonces. Return selected state and membership, never message content or keys.
    """
    user = await require_client_user(request)
    if (
        (revision_proof is not None and not _valid_proof_value(revision_proof))
        or (source_event_id is None) != (source_timestamp_ms is None)
        or (source_event_id is not None and not is_valid_history_timestamp(source_timestamp_ms))
    ):
        return None
    app_state = ensure_app_state(request.app)
    runtime, bots = app_state.embedded, app_state.room_bots
    bot = joined_bot(bots, room_id, sender_id) if bots is not None else None
    if bot is None or (client := bot.client) is None:
        return None
    config, paths = bot.config, bot.runtime_paths
    room_evidence = capture_room_dispatch_evidence(
        client,
        room_id,
        source_event_id=source_event_id,
        reply_event_id=event_id,
    )
    if room_evidence is None:
        return None
    source = (
        (source_event_id, source_timestamp_ms)
        if source_event_id is not None and source_timestamp_ms is not None
        else None
    )
    if source is not None and not is_human_room_trigger_actor(
        user.user_id,
        config,
        paths,
        room_id=room_id,
    ):
        return None
    read = partial(
        _verified_room_message_snapshot,
        client,
        room_id,
        (*event_types, "m.room.member"),
        event_id,
        revision_event_id,
        sender_id,
        thread_id,
        user.user_id,
        revision_proof,
        source,
    )

    snapshot = None
    with suppress(HTTPException):  # Unavailable Matrix evidence must never grant access.
        snapshot = await bounded_room_read(room_id, read, "Message or room state could not be verified.")

    # History reads can outlast the snapshot; recheck at return without yielding again.
    if authenticated_client_user_id(request) != user.user_id:
        return None
    current = ensure_app_state(request.app)
    return (
        snapshot
        if snapshot is not None
        and current.embedded is runtime
        and (current_bots := current.room_bots) is not None
        and joined_bot(current_bots, room_id, sender_id) is bot
        and bot.client is client
        and bot.config is config
        and bot.runtime_paths is paths
        and room_evidence()
        else None
    )


async def acknowledged_authored_reply(
    request: Request,
    room_id: str,
    *,
    sender_id: str,
    source_event_id: str,
    source_timestamp_ms: int,
    span_id: str,
    thread_id: str | None,
    expected_body: str | None = None,
) -> tuple[str, str] | None:
    """Find the original and final event IDs of one acknowledged authored span, without replaying hooks.

    This is a durable coordinate lookup, not live verification of the message, body or audience.
    """
    user = await require_client_user(request)
    if (
        not is_valid_history_timestamp(source_timestamp_ms)
        or storable_matrix_id(source_event_id) is None
        or storable_matrix_id(span_id) is None
    ):
        return None
    state = ensure_app_state(request.app)
    runtime, bots = state.embedded, state.room_bots
    bot = joined_bot(bots, room_id, sender_id) if bots is not None else None
    if runtime is None or bot is None or (session := bot.room_observer_session()) is None:
        return None
    client = session.client
    config, paths = bot.config, bot.runtime_paths
    observed = capture_room_dispatch_evidence(client, room_id, source_event_id=source_event_id)
    if observed is None or not is_human_room_trigger_actor(user.user_id, config, paths, room_id=room_id):
        return None
    principal = bot.journal_principal()

    async def read() -> tuple[str, str] | None:
        # Nio can already be in a new joined tenure while the journal still knows only the old one.
        if await session.next_batch() is not None:
            return None
        return await principal.acknowledged_authored_reply(
            room_id=room_id,
            author_id=user.user_id,
            source_event_id=source_event_id,
            source_timestamp_ms=source_timestamp_ms,
            span_id=span_id,
            thread_id=thread_id,
            expected_body=expected_body,
        )

    result = None
    with suppress(HTTPException):
        result = await bounded_room_read(room_id, read, "Authored reply delivery could not be verified.")
    if authenticated_client_user_id(request) != user.user_id:
        return None
    current = ensure_app_state(request.app)
    return (
        result
        if result is not None
        and current.embedded is runtime
        and (current_bots := current.room_bots) is not None
        and joined_bot(current_bots, room_id, sender_id) is bot
        and bot.client is client
        and bot.room_observer_session() is session
        and bot.config is config
        and bot.runtime_paths is paths
        and bot.journal_principal() is principal
        and observed()
        else None
    )


@asynccontextmanager
async def client_stream(
    websocket: WebSocket,
    room_id: str | None = None,
    *,
    admit: Callable[[ClientUser], bool | Awaitable[bool]] | None = None,
    allow_native_bearer: bool = False,
    on_invalidation: Callable[[], None] | None = None,
) -> AsyncIterator[ClientUser]:
    """Sign a websocket's caller in with their client session, accept it, and yield their user while it stays signed in.

    The client offers the subprotocols ``mindroom-session`` and ``mindroom-session.<session_token>``, from an origin
    ``MINDROOM_COMPUTER_ALLOWED_ORIGINS`` lists. Opted-in routes also accept a native bearer header without any
    Origin, Cookie, or competing session credential. Given ``room_id`` the user must be joined to that room. Given
    ``admit``, the route's own rule, sync or async, is then asked whether to let the user in. Before accepting, a
    refusal raises ``HTTPException``, which the handshake answers: 401 for no live session, 403 for another origin or a
    non-member, 503 when membership is unavailable, ``admit`` returns false, or the user already holds 16 open streams
    across every route on ``client_stream``. Once accepted, the block is cancelled where it
    waits and the websocket closed with 4401 when the session expires or is revoked, and given ``room_id``, with 1008
    when a recheck finds the user gone or 1013 when one fails; code after the block runs. The optional synchronous
    ``on_invalidation`` callback runs before cancellation so the route can distinguish it from a normal hangup.
    """
    native = allow_native_bearer and "authorization" in websocket.headers
    if native:
        _require_native_handshake(websocket)
    elif not allowed_client_origin(websocket):
        raise HTTPException(403, "Origin is not allowed.")
    read_session = presented_ws_session if native else offered_session
    session = read_session(websocket)
    user = ClientUser(session.user_id)
    if room_id is not None:
        await admission_room_members(websocket, session.user_id, room_id)
    if admit is not None:
        answer = admit(user)
        if inspect.isawaitable(answer):
            answer = await answer
        if not answer:
            raise HTTPException(503, "The route refused this stream; try again later.")
    # The session may have ended while membership was read or the route's check ran.
    read_session(websocket)
    with _stream_slot(user.user_id):
        await websocket.accept(subprotocol=None if native else SESSION_PROTOCOL)
        stream = asyncio.timeout(None)

        async def watch() -> tuple[int, str]:
            end = await _stream_end(websocket, session, room_id)
            # Schedule cancellation; notify synchronously before the block can unwind.
            stream.reschedule(asyncio.get_running_loop().time())
            _notify_stream_invalidation(on_invalidation)
            return end

        watcher = asyncio.create_task(watch())
        try:
            async with stream:
                yield user
        except TimeoutError:
            if not stream.expired():
                raise
            # The client may be gone already.
            with suppress(RuntimeError, WebSocketDisconnect):
                await websocket.close(*watcher.result())
        finally:
            watcher.cancel()


def _notify_stream_invalidation(callback: Callable[[], None] | None) -> None:
    if callback is not None:
        try:
            callback()
        except Exception:
            logger.warning("client_stream_invalidation_callback_failed", exc_info=True)


def _require_native_handshake(websocket: WebSocket) -> None:
    if (
        "origin" in websocket.headers
        or "cookie" in websocket.headers
        or has_any_session_subprotocol(websocket)
        or any(key in websocket.query_params for key in ("token", "access_token", "session_token"))
    ):
        raise HTTPException(403, "Native bearer authentication cannot be combined with browser or URL credentials.")


@contextmanager
def _stream_slot(user_id: str) -> Iterator[None]:
    """Hold one of ``user_id``'s open streams, answering 503 when they hold the limit already."""
    if _open_streams[user_id] >= _STREAMS_PER_USER:
        raise HTTPException(503, "This user has too many open streams; close one and try again.")
    _open_streams[user_id] += 1
    try:
        yield
    finally:
        _open_streams[user_id] -= 1
        if not _open_streams[user_id]:
            del _open_streams[user_id]


async def _stream_end(websocket: WebSocket, session: ClientSession, room_id: str | None) -> tuple[int, str]:
    """Wait until the session ends or, given ``room_id``, a membership recheck fails; return the close code and reason."""
    ends = [asyncio.create_task(_session_end(websocket, session))]
    if room_id is not None:
        ends.append(asyncio.create_task(_membership_end(websocket, session.user_id, room_id)))
    try:
        # A revocation must not wait for a membership recheck that is still running.
        done, _ = await asyncio.wait(ends, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in ends:
            task.cancel()
    return done.pop().result()


async def _session_end(websocket: WebSocket, session: ClientSession) -> tuple[int, str]:
    store = client_session_store(websocket.app)
    while store.lookup(session.token) is not None:
        with suppress(TimeoutError):
            async with asyncio.timeout(session.expires_at - store.clock()):
                await session.revoked.wait()
    return _SESSION_ENDED_CLOSE_CODE, "Client session ended; sign in again."


async def _membership_end(websocket: WebSocket, user_id: str, room_id: str) -> tuple[int, str]:
    while True:
        await asyncio.sleep(_MEMBERSHIP_RECHECK_SECONDS)
        try:
            await joined_room_members(websocket, user_id, room_id)
        except HTTPException as error:
            gone = error.status_code == status.HTTP_403_FORBIDDEN
            return status.WS_1008_POLICY_VIOLATION if gone else status.WS_1013_TRY_AGAIN_LATER, error.detail


@dataclass(frozen=True)
class RoomPower:
    """Who may do what in a room, by one read of its power levels."""

    power_levels: Mapping[str, object]
    """The content of the room's ``m.room.power_levels``, empty when it has none."""
    creators: frozenset[str]
    """The users a room version 12 room's creation gives unlimited power, empty in earlier versions."""
    encrypted: bool
    """Whether the room is encrypted, so that its messages go out as ``m.room.encrypted``."""

    @classmethod
    def from_state_events(cls, room_id: str, events: Sequence[Mapping[str, object]]) -> Self | None:
        """Extract power from complete room state; callers must establish how much of that state they trust."""
        snapshot = room_state_snapshot_from_events(room_id, events)
        return None if snapshot is None else cls._from_snapshot(snapshot)

    @classmethod
    def _from_snapshot(cls, snapshot: RoomStateSnapshot) -> Self:
        snapshot.require_fetched(*AUTH_STATE_TYPES, "m.room.encryption")
        return cls(
            snapshot.events.get(("m.room.power_levels", ""), {}),
            snapshot.creators,
            ("m.room.encryption", "") in snapshot.events,
        )

    def level(self, user_id: str) -> float:
        """Return the user's power level: ``math.inf`` for a creator, else their listed level, else ``users_default``."""
        return user_power_level(self.power_levels, user_id, self.creators)

    def is_admin(self, user_id: str) -> bool:
        """Return whether the user holds room admin power: level 100 or more, or a creator."""
        return self.level(user_id) >= ROOM_ADMIN_POWER_LEVEL

    def may_send(self, user_id: str, event_type: str) -> bool:
        """Return whether the user's level lets them send message events, never state events, of ``event_type``.

        That takes the type's level in ``events``, else ``events_default``; in an encrypted room the message goes out
        as ``m.room.encrypted``, so that type's level must allow it too. Malformed thresholds deny sending.
        """
        sent_as = {event_type, "m.room.encrypted"} if self.encrypted else {event_type}
        return all(
            (required := send_power_level(self.power_levels, sent)) is not None and self.level(user_id) >= required
            for sent in sent_as
        )


@dataclass(frozen=True)
class RoomModes:
    """A room's thread and reply mode overrides, and the reply mode it uses."""

    thread: RoomThreadMode | None
    """The room's thread mode override, its ``thread_mode`` room setting as the runtime last read it; None while unset."""
    reply: RoomReplyMode | None
    """The room's reply mode override, its ``reply_mode`` room setting as the runtime last read it; None while unset."""
    reply_in_effect: RoomReplyMode
    """The reply mode the room uses: its override, else its ``rooms`` entry's, else ``auto``."""


def _is_notifiable_human_member(user_id: str, bot: AgentBot, room_id: str) -> bool:
    return is_human_room_trigger_actor(user_id, bot.config, bot.runtime_paths, room_id=room_id)


async def _read_plaintext_power(room_id: str, client: nio.AsyncClient) -> RoomPower | None:
    reader_id = client.user_id
    response = await read_filtered_room_state(client, room_id, POWER_STATE_TYPES)
    events = verified_room_state_events(response, room_id, POWER_STATE_TYPES, _PLAINTEXT_POWER_FAILED)
    # A reported encryption event is enough to refuse plaintext, whatever its key or algorithm.
    if any(isinstance(event, dict) and event.get("type") == "m.room.encryption" for event in events):
        return None

    reader_join = ("m.room.member", reader_id)
    auth: dict[tuple[str, str], dict[str, object]] = {}
    for event in events:
        if (
            not isinstance(event, dict)
            or not isinstance(kind := event.get("type"), str)
            or not kind
            or not isinstance(key := event.get("state_key"), str)
            or not isinstance(event.get("content"), dict)
        ):
            raise HTTPException(503, _PLAINTEXT_POWER_FAILED)
        if kind in AUTH_STATE_TYPES or (kind, key) == reader_join:
            if (kind, key) in auth:
                raise HTTPException(503, _PLAINTEXT_POWER_FAILED)
            auth[kind, key] = event

    # Matrix can return a departure snapshot after the reading account leaves.
    membership = cast("dict[str, object]", auth.get(reader_join, {}).get("content", {}))
    if not valid_matrix_user_id(reader_id) or membership.get("membership") != "join":
        raise HTTPException(503, _PLAINTEXT_POWER_FAILED)
    room_version, creators = verified_create(auth.get(("m.room.create", "")), _PLAINTEXT_POWER_FAILED)
    levels = cast("dict[str, object]", auth.get(("m.room.power_levels", ""), {}).get("content", {}))
    if not valid_power_levels(levels, room_version=room_version):
        raise HTTPException(503, _PLAINTEXT_POWER_FAILED)
    return RoomPower(levels, creators, encrypted=False)


async def tool_room_plaintext_power(context: ToolRuntimeContext) -> RoomPower | None:
    """Verify the turn room's plaintext power with a fresh, bounded state read using its Matrix client.

    Return None for encryption or raise HTTPException(503) if the relevant state cannot be verified.
    This does not verify the requester's membership or authority; the tool must check both separately.
    """
    room_id = context.room_id
    return await bounded_room_read(
        room_id,
        partial(_read_plaintext_power, room_id, context.client),
        _PLAINTEXT_POWER_FAILED,
    )


@dataclass(frozen=True)
class RoomReader:
    """What a route may read about one room, and change as its admin, once its caller is found joined to it."""

    user: ClientUser
    """The session's user, joined to the room."""
    members: Mapping[str, str | None]
    """Each joined user's display name in the room, None for one without; read by the check that proved membership."""
    _room_power_state: Callable[[], Awaitable[RoomStateSnapshot]] = field(repr=False)
    _room_direct: Callable[[], Awaitable[bool]] = field(repr=False)
    _room_id: str = field(repr=False)
    _steward: Callable[[], AgentBot] = field(repr=False)
    _room_history: Callable[[], Awaitable[RoomHistory | None]] = field(repr=False)
    _room_agents: Callable[[Callable[[], Awaitable[RoomPower]], str | None], Awaitable[list[AgentWorkspace]]] = field(
        repr=False,
    )
    _workspace_terminals: Callable[[AgentWorkspace, bool], Awaitable[WorkerTerminals | None]] = field(repr=False)
    _plaintext_power: Callable[[], Awaitable[RoomPower | None]] = field(repr=False)

    def human_members(self) -> Mapping[str, str | None]:
        """Return the read-only roster of joined people eligible for ``RoomMessenger.notify_members()``.

        It includes the caller when eligible and answers 503 without a running agent in the room.
        """
        steward = self._steward()
        return MappingProxyType(
            {
                user_id: display_name
                for user_id, display_name in self.members.items()
                if _is_notifiable_human_member(user_id, steward, self._room_id)
            },
        )

    async def power(self) -> RoomPower:
        """Read the room's power levels now, answering 503 when they cannot be read."""
        return RoomPower._from_snapshot(await self._room_power_state())

    async def is_direct(self) -> bool:
        """Return whether MindRoom's agents treat the room as a direct message; a hint for display, never a grant.

        It is their own answer, which they keep for a few minutes; it answers 503 when the bot's direct-message list
        or the room's state cannot be read and nothing else marks the room as direct, or when the lookup raises or
        times out.
        """
        return await self._room_direct()

    async def plaintext_power(self) -> RoomPower | None:
        """Read fresh power for an unencrypted room, or return None when encryption is reported.

        Answer 503 when the relevant state cannot be verified. This does not recheck the caller's membership or grant
        permission; use the session's ``user.user_id`` to check what the caller may do with the returned power levels.
        """
        return await self._plaintext_power()

    def modes(self) -> RoomModes:
        """Return the room's thread and reply mode overrides and the reply mode it uses, answering 503 without an agent."""
        steward = self._steward()
        paths = steward.runtime_paths
        return RoomModes(
            resolve_room_setting(THREAD_MODE, paths, self._room_id),
            resolve_room_setting(REPLY_MODE, paths, self._room_id),
            steward.config.get_room_reply_mode(paths, self._room_id),
        )

    async def set_modes(
        self,
        *,
        thread: RoomThreadMode | None | EllipsisType = ...,
        reply: RoomReplyMode | None | EllipsisType = ...,
    ) -> None:
        """Change the room's overrides as ``!thread_mode`` and ``!reply_mode`` do: None clears one, one left out stays.

        Before anything is written it answers 403 unless the caller holds room admin power by a ``power()`` read, 503
        when that read fails, and 503 unless a running agent is in the room: its steward writes both modes.
        Each is the room's setting of that name. A mode the room refuses for lack of power answers 403 with what the
        steward needs, and one it does not take for another reason 503; the reply mode is written first, so its answer
        comes before the thread mode changes. A thread mode the room took that cannot be published to clients stays set
        and answers 403 or 503 the same way.
        """
        if not (await self.power()).is_admin(self.user.user_id):
            raise HTTPException(403, "Only room admins change the room's modes.")
        steward = self._steward()
        client = cast("nio.AsyncClient", steward.client)
        paths = steward.runtime_paths

        async def write[T: str](
            setting: RoomSetting[T],
            value: T | None | EllipsisType,
            name: str,
            untaken: str,
        ) -> None:
            if value is ...:
                return
            taken = await write_room_setting(setting, client, paths, self._room_id, value)
            if taken is None:
                raise HTTPException(403, moderator_rights_message(f"change the {name}"))
            if not taken:
                raise HTTPException(503, untaken)

        await write(REPLY_MODE, reply, "reply mode", "The room did not take its reply mode; nothing was changed.")
        await write(THREAD_MODE, thread, "thread mode", "The room did not take its thread mode; try again.")
        published = thread is ... or await reconcile_room_thread_mode(client, steward.config, paths, self._room_id)
        if published is None:
            raise HTTPException(403, moderator_rights_message("show clients this room's thread mode"))
        if not published:
            # Nothing else republishes a mode whose change the steward's sync does not show: the steward retries.
            request_thread_mode_republish(paths, self._room_id)
            raise HTTPException(
                503,
                "The modes were saved, but the room's thread mode is not published yet; try again.",
            )

    async def history(self) -> RoomHistory:
        """Read the room's history visibility and where the caller's view of its history begins under it.

        It reads the caller's membership again, answering 403 once they are no longer joined, and 503 when the read
        fails or times out.
        """
        history = await self._room_history()
        if history is None:
            raise HTTPException(403, _NOT_A_MEMBER)
        return history

    async def agents(self) -> list[AgentWorkspace]:
        """Return the agents joined to the room that the caller may use there, in config order, with their workspaces.

        It leaves out an agent whose contact room this is, and, logging why, one without its account, with unresolved
        grant rooms, or with unreadable contacts or stored tool settings. It answers 503 while the bots' rooms are
        unknown and an agent's access rules wait on them, or while the runtime has not applied the API's membership
        policy.
        """
        return await self._room_agents(self.power, None)

    async def agent(self, agent_user_id: str) -> AgentWorkspace:
        """Return the agent ``agent_user_id`` names with its workspace once the caller may use it there.

        It answers as the Computer does: 403 for a user ID that is no current agent, an agent not joined to the room, or
        one whose access rules refuse the caller, and 503 while those cannot be resolved. It also answers 403 in the
        agent's contact room, and 503 while the runtime has not applied the API's membership policy.
        """
        (workspace,) = await self._room_agents(self.power, agent_user_id)
        return workspace

    async def terminals(self, workspace: AgentWorkspace, *, create: bool = False) -> WorkerTerminals | None:
        """Return the terminals of ``workspace``, which ``agents()`` or ``agent()`` returned, or None while it has none.

        They are those the agent's turns for the caller in this room run beside, which the chat's Terminal tab shows.
        It checks nothing more than ``agent()`` did: a route opens, closes, and types in them only while ``terminal``
        is ``type``. ``create`` makes the agent's workspace first, as a terminal it opens needs.
        """
        return await self._workspace_terminals(workspace, create)


async def require_room_reader(request: Request, room_id: Annotated[str, Path()]) -> RoomReader:
    """Return what a route may read and change about ``room_id``, once the client session's user is joined to it.

    It checks the caller exactly as ``require_room_member`` does, answering 401, 403 or 503, before it reads anything
    else of the room.
    """
    user = await require_client_user(request)
    return await _room_reader(request, user, room_id)


async def stream_room_reader(websocket: HTTPConnection, user: ClientUser, room_id: str) -> RoomReader:
    """Return what ``user`` may read and change about ``room_id`` now, for a route that established ``user`` itself.

    It is ``require_room_reader`` for a route that has no session's ``Authorization``: a ``client_stream`` block, whose
    websocket can't send one, or an origin route, passing its request as ``websocket``, whose own gate names its user.
    It reads the room's members again, answering 403 once ``user`` left and 503 when they can't be read, and answers
    ``agents()`` and ``agent()`` under the config the API serves now, or 409 when the API serves another runtime. A
    stream that keeps checking what its caller may do calls it again for each check.
    """
    rebind_current_request_snapshot(websocket)
    return await _room_reader(websocket, user, room_id)


async def runtime_room_reader(
    runtime_paths: RuntimePaths,
    user: ClientUser,
    room_id: str,
    *,
    expected_config: Config,
) -> RoomReader:
    """Open a fresh room reader for trusted background work on behalf of an identified user.

    The caller supplies the runtime and user from server-owned state, never from an unauthenticated request.
    Membership and workspace admission are identical to those for a client request.
    """
    app = embedded_room_api_app(runtime_paths)
    if app is None:
        raise HTTPException(503, "Room membership is unavailable.")
    connection = HTTPConnection({"type": "http", "app": app})
    snapshot = bind_current_request_snapshot(connection)
    config = snapshot.runtime_config
    if (
        snapshot.runtime_paths != runtime_paths
        or config is None
        or (
            config is not expected_config
            and config.effective_reload_state() != expected_config.effective_reload_state()
        )
    ):
        raise HTTPException(503, "Room membership is unavailable.")
    return await _room_reader(connection, user, room_id)


async def _room_reader(connection: HTTPConnection, user: ClientUser, room_id: str) -> RoomReader:
    members = await joined_room_members(connection, user.user_id, room_id)
    state = ensure_app_state(connection.app)
    return RoomReader(
        user,
        members,
        partial(_bound(state.room_power_state), room_id),
        partial(_bound(state.room_direct), room_id),
        room_id,
        partial(_room_bot, connection.app, room_steward, room_id),
        partial(_bound(state.room_history), room_id, user.user_id),
        partial(room_agent_workspaces, connection, user.user_id, room_id, members),
        partial(_workspace_terminals, connection, user.user_id, room_id),
        partial(
            read_in_room,
            connection.app,
            room_id,
            partial(_read_plaintext_power, room_id),
            _PLAINTEXT_POWER_FAILED,
        ),
    )


async def _workspace_terminals(
    connection: HTTPConnection,
    user_id: str,
    room_id: str,
    workspace: AgentWorkspace,
    create: bool,
) -> WorkerTerminals | None:
    if workspace.terminal == "none":
        return None
    paths = bind_current_request_snapshot(connection).runtime_paths
    identity = room_execution_identity(workspace.name, user_id, room_id, workspace.config, paths)
    return await asyncio.to_thread(agent_terminals, workspace.name, workspace.config, paths, identity, create=create)


@dataclass(frozen=True)
class RoomMessenger:
    """Posts to one room as a MindRoom account for a route whose caller is joined to it, never as any person's account.

    Each message carries its plugin's name as its hook source.
    """

    user: ClientUser
    """The session's user, joined to the room."""
    _request: Request = field(repr=False)
    _room_id: str = field(repr=False)
    _plugin_name: str = field(repr=False)

    async def notice(
        self,
        text: str,
        *,
        thread_id: str | None = None,
        content: Mapping[str, object] | None = None,
    ) -> str:
        """Post ``text`` as the room poster's ``m.notice``, which mentions no one and wakes no agent; return its event ID.

        It checks no power level: the route decides who may have MindRoom post. ``content`` adds namespaced keys of
        the plugin's own, and it answers 400 before anything is sent when ``content`` sets one of Matrix's own keys,
        such as ``body`` or ``m.relates_to``, or a key under ``com.mindroom.``, ``io.mindroom.``, ``chat.mindroom.``
        or a namespace another loaded plugin reserves and this one does not, at any depth. It answers 503 when no
        agent is running or in the room, or when the send fails.
        """
        poster = _room_bot(self._request.app, room_poster, self._room_id)
        extra = self._content(poster, content)
        extra["msgtype"] = "m.notice"
        return await self._send(poster, text, thread_id, extra, ())

    async def relay(
        self,
        text: str,
        *,
        mentions: Sequence[str],
        thread_id: str | None = None,
        content: Mapping[str, object] | None = None,
    ) -> str:
        """Post ``text`` for the caller as the first of ``mentions``, waking exactly the agents and teams it names.

        It names the caller as the message's original sender, so each agent it wakes, the one that posts it included,
        answers and authorizes them, and its text says it is sent for them. ``mentions`` must name at least one agent
        or team, and only agents and teams joined to the room, else it answers 400. It answers 503 while the first
        one's bot is not running in the room. Just before sending it checks again that the session is live (401),
        that the caller is joined (403) and may send ``m.room.message`` (403), answering 503 when either cannot be read.
        ``content`` and the other answers are as for ``notice()``. It returns the message's event ID.
        """
        if not mentions:
            raise HTTPException(400, "A relay mentions at least one agent or team.")
        room = await self._require_sender_room()
        steward = _room_bot(self._request.app, room_steward, self._room_id)
        extra = self._content(steward, content)
        directory = entity_directory(steward.config, steward.runtime_paths)
        for mentioned in mentions:
            entity = directory.get(mentioned)
            if entity is None or entity.kind == "router" or mentioned not in room.members:
                raise HTTPException(400, f"A relay mentions only agents and teams in this room, not {mentioned}.")
        poster = _room_bot(self._request.app, partial(joined_bot, user_id=mentions[0]), self._room_id)
        extra[ORIGINAL_SENDER_KEY] = room.user.user_id
        return await self._send(poster, f"Sent for {room.user.user_id}:\n\n{text}", thread_id, extra, mentions)

    async def notify_members(
        self,
        text: str,
        *,
        mentions: Iterable[str],
        thread_id: str | None = None,
        content: Mapping[str, object] | None = None,
    ) -> str:
        """Post ``text`` as the room poster's ``m.text``, mentioning only the named people and waking no agent.

        ``mentions`` must name between 1 and 32 distinct joined people by Matrix ID, else it answers 400.
        It checks the caller's session, membership and send power as ``relay()`` does; ``content`` and posting
        failures are as for ``notice()``. It returns the event ID; client push settings control alerts.
        """
        if isinstance(mentions, (str, bytes)):
            raise HTTPException(400, "Pass Matrix user IDs in an iterable, not a single str or bytes value.")
        unique_mentions: dict[str, None] = {}
        for mentioned in mentions:
            if not isinstance(mentioned, str):
                raise HTTPException(400, "Each mention must be a Matrix user ID string.")
            unique_mentions[mentioned] = None
        if not 1 <= len(unique_mentions) <= _MAX_NOTIFY_MENTIONS:
            raise HTTPException(400, f"A notification mentions between 1 and {_MAX_NOTIFY_MENTIONS} distinct people.")
        room = await self._require_sender_room()
        poster = _room_bot(self._request.app, room_poster, self._room_id)
        extra = self._content(poster, content)
        for target in unique_mentions:
            if target not in room.members or not _is_notifiable_human_member(target, poster, self._room_id):
                raise HTTPException(400, f"A notification mentions only people in this room, not {target}.")
        extra[MEMBER_NOTIFICATION_CONTENT_KEY] = True
        return await self._send(poster, text, thread_id, extra, unique_mentions)

    async def _require_sender_room(self) -> RoomReader:
        room = await require_room_reader(self._request, self._room_id)
        if not (await room.power()).may_send(room.user.user_id, "m.room.message"):
            raise HTTPException(403, "Not allowed to send messages in this room.")
        # The session may have ended while the room was read.
        await require_client_user(self._request)
        return room

    def _content(self, bot: AgentBot, content: Mapping[str, object] | None) -> dict[str, object]:
        """Return a copy of ``content``, answering 400 unless its keys are namespaced and none is reserved for another.

        A Matrix key such as ``body``, ``m.relates_to`` or ``m.new_content`` would change what the message says, where
        it goes, or which message it edits; a MindRoom key would claim metadata such as its requester, and another
        plugin's key a card that plugin's clients trust.
        """
        plugins = config_plugins(bot.config, bot.runtime_paths)
        try:
            return validate_plugin_content_keys(content, plugins.reserved_namespaces_except(self._plugin_name))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    async def _send(
        self,
        poster: AgentBot,
        text: str,
        thread_id: str | None,
        extra: dict[str, object],
        mentions: Iterable[str],
    ) -> str:
        # One hop into the synthetic chain, as a hook's own send outside a message is, so hooks reacting to it cannot loop.
        extra[HOOK_MESSAGE_RECEIVED_DEPTH_KEY] = 1
        try:
            # The poster is held from the thread lookup to the send, so a reload waits instead of closing its client.
            async with poster.new_work_admission_fence():
                event_id = await poster.hook_context.send_message(
                    self._room_id,
                    text,
                    thread_id,
                    format_hook_source(self._plugin_name, "http"),
                    extra,
                    mentions=list(dict.fromkeys(mentions)),
                    wake_mentioned=not is_member_notification(extra),
                )
        except (ResponseAdmissionRefusedError, nio.LocalProtocolError):
            event_id = None  # The poster is stopping, or stopped and closed its client.
        if event_id is None:
            raise HTTPException(503, "The message could not be sent; try again.")
        return event_id


async def require_room_messenger(request: Request, room_id: Annotated[str, Path()]) -> RoomMessenger:
    """Return a ``RoomMessenger`` for ``room_id``, once the client session's user is joined to it.

    It checks the caller exactly as ``require_room_member`` does, answering 401, 403 or 503, and serves only a
    plugin's own routes.
    """
    plugin_name = _route_plugin_name(request, "require_room_messenger")
    user = await require_room_member(request, room_id)
    return RoomMessenger(user, request, room_id, plugin_name)


async def client_rooms(request: Request, candidates: Iterable[str]) -> list[str]:
    """Return those of ``candidates`` the client session's user is joined to now, in their order.

    Each is checked as ``require_room_member`` checks one, all at once, and a room whose check fails is left out. It
    answers 401 without a live session, and 503 when membership is unavailable.
    """
    user = await require_client_user(request)
    room_members = _bound(ensure_app_state(request.app).room_members)
    rooms = list(candidates)
    answers = await asyncio.gather(*map(room_members, rooms), return_exceptions=True)
    return [
        room_id
        for room_id, members in zip(rooms, answers, strict=True)
        if not isinstance(members, BaseException) and user.user_id in members
    ]


def _room_bot(
    app: FastAPI,
    pick: Callable[[Mapping[str, AgentBot], str], AgentBot | None],
    room_id: str,
) -> AgentBot:
    """Return the bot ``pick`` names for the room among the runtime's bots running now.

    A restarted bot acts with its new client. It answers 503 when no agent runs, or none it may pick is in the room.
    """
    bots = ensure_app_state(app).room_bots or {}
    if not any(bot.running for bot in bots.values()):
        raise HTTPException(503, "No MindRoom agent is running; try again.")
    bot = pick(bots, room_id)
    if bot is None:
        raise HTTPException(503, "No MindRoom agent is in this room.")
    return bot


def _bound[T](reader: T | None) -> T:
    """Return a room reader `mindroom run` bound, or answer 503 while the API is served without MindRoom's bots."""
    if reader is None:
        raise HTTPException(503, "Room membership is unavailable.")
    return reader


async def require_platform_administrator(request: Request) -> ClientUser:
    """Return the client session's user once they administer the config the API serves now, else answer 401 or 403."""
    user = await require_client_user(request)
    if not is_administrator(user.user_id, bind_current_request_snapshot(request)):
        raise HTTPException(403, "Not a platform administrator.")
    return user


def event_source_emitter(request: Request, source_id: str) -> EventSourceEmitter:
    """Return the active ``EventSourceEmitter`` for ``source_id`` owned by the plugin serving ``request``.

    Raises ``RuntimeError`` outside a plugin route, ``PluginInactiveError`` (answered with 503 by plugin routes)
    when the config no longer loads the plugin, and HTTP 503 while the primary runtime is unavailable or ``source_id``
    is not currently registered by this plugin.
    """
    plugin_name = _route_plugin_name(request, "event_source_emitter")
    snapshot = require_api_state(request.app).snapshot
    if (
        snapshot.runtime_config is None
        or config_plugins(snapshot.runtime_config, snapshot.runtime_paths).plugin_entry(plugin_name) is None
    ):
        raise PluginInactiveError(plugin_name)
    embedded = ensure_app_state(request.app).embedded
    if embedded is None:
        raise HTTPException(503, "Event sources are unavailable.")
    emitter = embedded.reactive_triggers.event_sources.emitter_for_plugin(plugin_name, source_id)
    if emitter is None:
        raise HTTPException(503, f"Event source {source_id!r} is not available for plugin {plugin_name!r}.")
    return emitter


async def event_source_delivery_receipts(
    request: Request,
    user: ClientUser,
    source_id: str,
    *,
    event_id: str | None = None,
    dedupe_key: str | None = None,
    trigger_id: str | None = None,
    room_id: str | None = None,
) -> EventSourceDeliveryReceipts:
    """Read receipts for the authenticated client user and the serving plugin's own source.

    Answer 400 for invalid lookup filters and 503 if the emitter is inactive or the ledger is unavailable.
    Pass the ``ClientUser`` resolved by a dependency like ``require_client_user``, never one built from request data.
    """
    emitter = event_source_emitter(request, source_id)
    try:
        normalize_receipt_filters(event_id=event_id, dedupe_key=dedupe_key, trigger_id=trigger_id, room_id=room_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        return await emitter.delivery_receipts(
            owner_user_id=user.user_id,
            event_id=event_id,
            dedupe_key=dedupe_key,
            trigger_id=trigger_id,
            room_id=room_id,
        )
    except (EventSourceInactiveError, EventSourceReceiptReadError) as exc:
        raise HTTPException(503, "Event source delivery receipts are unavailable.") from exc


def plugin_context(connection: HTTPConnection) -> PluginContext:
    """Return the context of the plugin whose route serves ``connection``, under the config the API serves now.

    Called again, as by a websocket after a config reload, it returns the newer config's context. It raises
    ``PluginInactiveError``, which the route answers with 503, when that config no longer loads the plugin.
    """
    plugin_name = _route_plugin_name(connection, "plugin_context")
    state = require_api_state(connection.app)
    snapshot = state.snapshot

    def current_config() -> Config | None:
        latest = state.snapshot
        return latest.runtime_config if latest.runtime_paths == snapshot.runtime_paths else None

    return build_plugin_context(plugin_name, snapshot.runtime_config, snapshot.runtime_paths, current_config)


async def client_user_oauth_access_token(
    request: Request,
    user: ClientUser,
    provider_id: str,
    agent_name: str,
) -> str:
    """Return a current access token of ``user``'s own connection to ``provider_id``, as ``agent_name``'s tools use it for them.

    ``user`` is the ``ClientUser`` a dependency such as ``require_client_user`` or ``require_room_member`` resolved for
    the request; a route never builds one from request data, which would let its caller name someone else. It raises
    ``LookupError`` for a provider or agent the config does not have, or a provider none of the agent's tools uses, as
    the agent's reset links and the Connections portal refuse it. It raises ``PermissionError`` before reading
    anything when the provider's tools act as a service account; when ``user`` may not use the agent or connect its
    accounts, as the Connections portal and the agent's connect links decide; when ``user`` is one of MindRoom's own
    accounts rather than a person or a configured bot account; and when the agent's ``worker_scope`` is not ``user``
    or ``user_agent``, the scopes that keep a connection for each person alone: a ``shared`` or unscoped agent's
    connection, like a service account, serves everyone who uses the agent. Like the Connections portal it decides
    access on the room grants as MindRoom holds them and reads no room itself, so right after a start or a change to
    an agent's room grants, a caller the agent admits only as a member of a room is refused until MindRoom has read
    that room; a route may tell them to try again. A token about to expire is refreshed first, as the agent's tools
    refresh it. It raises ``OAuthConnectionRequired`` while ``user`` has no usable connection, whose ``connect_url``
    signs them in for this agent, or is ``None`` while the stored connection cannot be read and must first be reset,
    as the Connections portal's Reset connection does, and ``OAuthProviderError`` when a refresh fails for another
    reason, which a retry may fix. It answers 503 while the API is served without MindRoom's bots, whose room grants
    an agent's access may rely on.
    """
    context = plugin_context(request)
    config, paths = context.config, context.runtime_paths
    plugins = config_plugins(config, paths)
    provider = plugins.oauth_providers.get(provider_id)
    if provider is None:
        msg = f"No OAuth provider {provider_id!r} is configured"
        raise LookupError(msg)
    if agent_name not in config.agents:
        msg = f"No agent {agent_name!r} is configured"
        raise LookupError(msg)
    # The agent's reset links and the Connections portal offer only the providers its tools use, as here.
    agent_tool_names = resolve_agent_tools(config, agent_name, plugins.tools).tool_names
    if provider_id not in {plugins.tools.entries[tool_name].auth_provider for tool_name in agent_tool_names}:
        msg = f"Agent {agent_name!r} has no tool that uses OAuth provider {provider_id!r}"
        raise LookupError(msg)
    # The provider's tools then act as the service account, for everyone, and the portal offers no personal connection.
    if oauth_provider_service_account_configured(provider, paths):
        msg = f"OAuth provider {provider_id!r} uses a service account, which serves everyone"
        raise PermissionError(msg)
    requester_id = resolve_human_requester_alias(user.user_id, config, paths)
    memberships = _bound(ensure_app_state(request.app).embedded).agent_reply_memberships
    # The portal lists only agents the requester may converse with, and a connect link completes only for a requester
    # who may connect the agent's accounts; the token is the connection both would serve.
    if not (
        is_sender_allowed_for_responder(requester_id, agent_name, None, config, paths, memberships)
        and is_sender_allowed_for_agent_oauth_connection(
            requester_id,
            agent_name,
            config,
            paths,
            memberships,
            requester_owned=True,
        )
    ):
        msg = f"The caller may not use agent {agent_name!r}"
        raise PermissionError(msg)
    # A responder admits its own account, and anyone may connect a private agent's accounts, but a private agent's
    # instances belong only to people and bot accounts, as building its target requires.
    if not is_access_checked_requester_id(requester_id, config, paths):
        msg = "The caller is one of MindRoom's own accounts, which keeps no connection of its own"
        raise PermissionError(msg)
    target = build_connection_agent_target(config, paths, requester_id, agent_name)
    identity = target.execution_identity
    if target.worker_scope not in {"user", "user_agent"} or identity is None or identity.requester_id != requester_id:
        msg = f"Agent {agent_name!r} keeps no connection for one person alone"
        raise PermissionError(msg)
    credential_context = resolve_oauth_credential_context(
        provider,
        paths,
        get_runtime_credentials_manager(paths),
        target,
        config=config,
    )

    def refresh_failed(error: OAuthProviderError) -> OAuthProviderError:
        del error  # The credential lifecycle logged it, and its cause may quote the provider.
        return OAuthProviderError(f"{provider.display_name} authorization could not be refreshed; try again shortly.")

    token, _ = await asyncio.to_thread(current_oauth_access_token, credential_context, refresh_failed)
    return token


async def worker_relay(connection: HTTPConnection | PluginContext, target: ResolvedWorkerTarget) -> WorkerRelay:
    """Return the relay into the dedicated worker ``target`` names, for the plugin a route or tool calls it for.

    ``connection`` is the connection a plugin's route serves, or a tool's ``current_plugin_context``. ``target`` is an
    ``AgentWorkspace``'s ``worker_target``, which ``RoomReader.agent()`` and ``agents()`` return once the caller may use
    the agent, or the calling tool's own ``resolve_worker_target()``. By name, the relay reaches only that plugin's own
    worker services. It never starts the worker: it answers 503 while the worker is not running, and without a
    dedicated worker backend.
    """
    if isinstance(connection, PluginContext):
        plugin_name, paths = connection.plugin_name, connection.runtime_paths
    else:
        plugin_name = _route_plugin_name(connection, "worker_relay")
        paths = require_api_state(connection.app).snapshot.runtime_paths
    return await open_worker_relay(paths, target, plugin_name)


@overload
def plugin_origin_url(connection: HTTPConnection, label: str) -> str: ...


@overload
def plugin_origin_url(connection: PluginContext, label: str) -> str | None: ...


def plugin_origin_url(connection: HTTPConnection | PluginContext, label: str) -> str | None:
    """Return the public URL of host ``label`` of the plugin a route or tool calls it for.

    ``connection`` is the connection a plugin's route serves, or a tool's ``current_plugin_context``. ``label`` is one
    DNS label the plugin picks, else ``ValueError``. While plugin origins are off, a route's call answers 503 and a
    tool's returns None. It raises ``RuntimeError`` for a plugin without an ``origin_module``, whose hosts answer only
    404.
    """
    if isinstance(connection, PluginContext):
        plugin_name = connection.plugin_name
        plugins = config_plugins(connection.config, connection.runtime_paths)
    else:
        plugin_name = _route_plugin_name(connection, "plugin_origin_url")
        plugins = published_plugins(connection.app)
    # A staged load sets one of these exactly when the manifest names an origin module.
    if plugins is None or not any(
        plugin.name == plugin_name and (plugin.origin_app is not None or plugin.origin_error is not None)
        for plugin in plugins.loaded_plugins
    ):
        msg = f"Plugin {plugin_name!r} has no origin_module, so plugin_origin_url() has no host of it to name"
        raise RuntimeError(msg)
    url = plugin_origins.plugin_origin_url(plugins.runtime_paths, plugin_name, label)
    if url is None and not isinstance(connection, PluginContext):
        raise HTTPException(503, "Plugin origins are off.")
    return url


def client_origins(connection: HTTPConnection) -> tuple[str, ...]:
    """Return the chat's origins, those ``MINDROOM_COMPUTER_ALLOWED_ORIGINS`` lists, under the config served now."""
    paths = require_api_state(connection.app).snapshot.runtime_paths
    return allowed_client_origins(paths, COMPUTER_ALLOWED_ORIGINS_ENV)


def _route_plugin_name(connection: HTTPConnection, helper: str) -> str:
    """Return the name of the plugin whose route serves ``connection``; ``helper`` serves no other route."""
    plugin_name = connection.scope.get(PLUGIN_NAME_SCOPE_KEY)
    if plugin_name is None:
        msg = f"{helper}() serves only a plugin's own routes"
        raise RuntimeError(msg)
    return plugin_name
