"""Matrix delivery helpers for sends, edits, and attachments."""

from __future__ import annotations

import asyncio
import enum
import stat
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

import nio
from nio import crypto
from nio.api import Api
from nio.exceptions import OlmTrustError

from mindroom.llm.media import named_mime_type
from mindroom.logging_config import get_logger, tool_log_details
from mindroom.matrix.client_session import MatrixRoomSendAbortedError, MindRoomAsyncClient
from mindroom.matrix.guarded_rooms import send_refused
from mindroom.matrix.inline_media import attach_inline_media
from mindroom.matrix.large_messages import (
    MatrixEventTooLargeError,
    MatrixSidecarUploadError,
    fit_reasoning_to_ordinary_event,
    fits_one_event,
    prepare_large_message,
)
from mindroom.matrix.media import (
    cached_homeserver_max_upload_size,
    format_byte_size,
    homeserver_max_upload_size,
    prepare_media_upload,
    transport_closed_for_shutdown,
    upload_content_uri,
    upload_media_bytes,
)
from mindroom.matrix.message_builder import build_matrix_edit_content, build_thread_relation
from mindroom.matrix.provenance import FrozenContent, stamped
from mindroom.matrix.state_failures import (
    StateFailure,
    is_transient_homeserver_status,
    response_http_status,
    state_failure,
)
from mindroom.matrix_content_keys import EDIT_REPLACEMENT_ONLY_CONTENT_KEYS
from mindroom.matrix_identifiers import has_agent_username
from mindroom.timing import emit_timing_event
from mindroom.tool_system.events import tool_markers_out_of_text

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from mindroom.matrix.provenance import OutboundProvenance
    from mindroom.matrix.runtime_media import RuntimeEncryptedMediaAttachment

logger = get_logger(__name__)

_MATRIX_TRUST_DELIVERY_ERROR_MESSAGE = "Matrix encrypted delivery rejected by local device trust policy."
_MATRIX_GENERIC_DELIVERY_ERROR_MESSAGE = "Matrix delivery raised an unexpected local exception."


@dataclass(frozen=True, slots=True)
class DeliveredMatrixEvent:
    """One successfully delivered Matrix event plus the prepared content it sent (before tool markers left its text)."""

    event_id: str
    content_sent: dict[str, Any]
    # The acknowledgement of a journal-owned delivery, whose event_id can name the logical message.
    revision_event_id: str | None = None


class MatrixDeliveryFailureKind(enum.Enum):
    """Internal classification of one Matrix delivery failure."""

    ENCRYPTION_GUARD = "encryption_guard"
    UNKNOWN_ENCRYPTION_STATE = "unknown_encryption_state"
    PAYLOAD_TOO_LARGE = "payload_too_large"
    # The homeserver refuses encrypted events, so no resend of this one can succeed.
    ENCRYPTION_REFUSED = "encryption_refused"
    SEND_EXCEPTION = "send_exception"
    UNEXPECTED_RESPONSE = "unexpected_response"


@dataclass(frozen=True, slots=True)
class MatrixDeliveryFailure:
    """One typed Matrix delivery failure."""

    kind: MatrixDeliveryFailureKind
    detail: str
    # The HTTP status of the homeserver's answer to the send, when it answered: a 4xx is its refusal.
    status: int | None = None


type MatrixSendOutcome = DeliveredMatrixEvent | MatrixDeliveryFailure


@dataclass(frozen=True, slots=True)
class _PreparedMatrixMessage:
    """Prepared content plus the transport path that must send it."""

    content: dict[str, Any]
    cache_bypass: bool


# The fixed reasons homeservers that can disable encryption (Conduwuit and its forks, Tuwunel included) give.
_ENCRYPTION_DISABLED_REASONS = frozenset(
    {"encryption has been disabled", "encryption is disabled on this homeserver"},
)


def says_encryption_is_disabled(reason: str) -> bool:
    """Return whether an `M_FORBIDDEN` reason is the one a homeserver that refuses encryption gives.

    Matrix has no errcode for this, so only the exact disabled-encryption reason counts. Any other refusal, such
    as one a membership or power-level change can lift, stays retryable, even when a user or room ID in its
    reason happens to contain "encryption". Tuwunel prefixes the errcode to the reason (`M_FORBIDDEN: ...`).
    """
    return reason.strip().removeprefix("M_FORBIDDEN:").strip().rstrip(".").lower() in _ENCRYPTION_DISABLED_REASONS


def _refuses_encryption(response: nio.RoomSendError) -> bool:
    return response.status_code == "M_FORBIDDEN" and says_encryption_is_disabled(response.message or "")


def _sanitized_delivery_error_message(error: Exception) -> str:
    """Return a log-safe Matrix delivery failure message."""
    if isinstance(error, OlmTrustError):
        return _MATRIX_TRUST_DELIVERY_ERROR_MESSAGE
    return _MATRIX_GENERIC_DELIVERY_ERROR_MESSAGE


def _delivery_exception_site(error: Exception) -> str | None:
    """Locate the innermost frame without exposing absolute paths or exception contents."""
    frame = error.__traceback__
    if frame is None:
        return None
    while frame.tb_next is not None:
        frame = frame.tb_next
    innermost = frame.tb_frame
    module = innermost.f_globals.get("__name__", "<unknown>")
    return f"{module}:{frame.tb_lineno} {innermost.f_code.co_name}"


def _log_matrix_delivery_exception(
    client: nio.AsyncClient,
    error: Exception,
    *,
    room_id: str,
    operation: str,
    cache_bypass: bool,
) -> None:
    """Log one local Matrix send/edit exception without exposing device details."""
    log = logger.warning if transport_closed_for_shutdown(client) else logger.error
    log(
        "matrix_message_delivery_exception",
        room_id=room_id,
        operation=operation,
        cache_bypass=cache_bypass,
        exception_type=error.__class__.__name__,
        exception_site=_delivery_exception_site(error),
        error_message=_sanitized_delivery_error_message(error),
    )


async def _send_prepared_room_message(
    client: nio.AsyncClient,
    room_id: str,
    content_sent: dict[str, Any],
    *,
    message_type: str,
    cache_bypass: bool,
    operation: str,
    transaction_id: str | None = None,
    write_allowed: Callable[[], bool] | None = None,
) -> object | None:
    """Send one prepared Matrix room message and normalize local delivery exceptions.

    Every message, edit, reaction, and file sent to a room passes here, so a send into the room this context guards
    is refused here as a failed one, and a reply's tool markers leave its text here, after it was sized, frozen and
    wrapped with them in. Reading the event back restores that content (``tool_markers_in_text``).
    """
    if send_refused(room_id):
        logger.warning("matrix_send_refused_in_guarded_room", room_id=room_id, operation=operation)
        return None
    try:
        if write_allowed is not None and not write_allowed():
            return None
        # Every read puts the markers back for an account with such a username and for no other.
        if has_agent_username(client.user_id):
            content_sent = tool_markers_out_of_text(content_sent)
        if cache_bypass:
            access_token = client.access_token
            if not access_token:
                _log_matrix_delivery_exception(
                    client,
                    nio.LocalProtocolError("Matrix client access token is required to send a message."),
                    room_id=room_id,
                    operation=operation,
                    cache_bypass=cache_bypass,
                )
                return None
            method, path, data = Api.room_send(
                access_token,
                room_id,
                message_type,
                content_sent,
                # A deterministic ID is the only thing that makes a resend
                # collapse onto the event the homeserver already accepted. A
                # fresh UUID here would turn every outbox retry on an
                # uncached room into a second visible message.
                transaction_id if transaction_id is not None else uuid4(),
            )
            return await client._send(
                nio.RoomSendResponse,
                method,
                path,
                data,
                response_data=(room_id,),
            )
        # Bots have no interactive device-verification flow, so encrypted sends
        # always deliver to unverified devices.
        return await client.room_send(
            room_id=room_id,
            message_type=message_type,
            content=content_sent,
            ignore_unverified_devices=True,
            **({"tx_id": transaction_id} if transaction_id is not None else {}),
        )
    except MatrixRoomSendAbortedError as aborted:
        if aborted.__cause__ is not None:
            raise aborted.__cause__ from None  # The caller owns its validation refusal.
    except Exception as error:
        _log_matrix_delivery_exception(
            client,
            error,
            room_id=room_id,
            operation=operation,
            cache_bypass=cache_bypass,
        )
    return None


def cached_room(client: nio.AsyncClient, room_id: str) -> nio.MatrixRoom | None:
    """Return one room from nio's in-memory room cache if present."""
    return client.rooms.get(room_id)


def _has_encrypted_delivery_support(
    client: nio.AsyncClient,
    *,
    room_id: str,
    operation: str,
) -> bool:
    """Return whether nio can protect one known-encrypted outbound payload."""
    if crypto.ENCRYPTION_ENABLED and client.olm is not None:
        return True
    logger.error(
        "matrix_e2ee_support_required",
        room_id=room_id,
        operation=operation,
        hint="Ensure `mindroom-nio[e2e]` is installed and the Matrix encryption store initialized.",
    )
    return False


def can_send_to_encrypted_room(client: nio.AsyncClient, room_id: str, *, operation: str) -> bool:
    """Return whether nio can protect a send to one cached room, passing rooms it has not synced."""
    room = cached_room(client, room_id)
    return (
        room is None
        or not room.encrypted
        or _has_encrypted_delivery_support(
            client,
            room_id=room_id,
            operation=operation,
        )
    )


async def resolve_room_encryption_outcome(
    client: nio.AsyncClient,
    room_id: str,
    *,
    operation: str,
    verify_plaintext: bool = False,
) -> bool | MatrixDeliveryFailure:
    """Return room encryption state or one typed preparation failure."""
    room = cached_room(client, room_id)
    if room is not None and (room.encrypted or not verify_plaintext):
        room_encrypted = bool(room.encrypted)
    else:
        encryption_state = await client.room_get_state_event(room_id, "m.room.encryption")
        if isinstance(encryption_state, nio.RoomGetStateEventResponse):
            room_encrypted = True
        elif (
            isinstance(encryption_state, nio.RoomGetStateEventError)
            and state_failure(encryption_state) is StateFailure.MISSING
        ):
            room_encrypted = False
        else:
            logger.error(
                "matrix_delivery_requires_known_encryption_state",
                room_id=room_id,
                operation=operation,
                hint="Unable to verify whether the room is encrypted.",
            )
            return MatrixDeliveryFailure(
                MatrixDeliveryFailureKind.UNKNOWN_ENCRYPTION_STATE,
                "room encryption state could not be verified"
                if room is not None
                else "room encryption state unknown without a synced room cache",
            )

    if room_encrypted and not _has_encrypted_delivery_support(
        client,
        room_id=room_id,
        operation=operation,
    ):
        return MatrixDeliveryFailure(
            MatrixDeliveryFailureKind.ENCRYPTION_GUARD,
            "encrypted delivery rejected by local trust policy",
        )
    return room_encrypted


async def send_room_event_result(
    client: nio.AsyncClient,
    room_id: str,
    message_type: str,
    content: dict[str, Any],
    *,
    provenance: OutboundProvenance,
    transaction_id: str | None = None,
    operation: str = "send_room_event",
) -> nio.RoomSendResponse | nio.RoomSendError | None:
    """Send one already-built room event behind the encryption guard, returning None on a local failure."""
    if not can_send_to_encrypted_room(client, room_id, operation=operation):
        return None
    response = await _send_prepared_room_message(
        client,
        room_id,
        stamped(content, provenance, event_type=message_type),
        message_type=message_type,
        cache_bypass=False,
        operation=operation,
        transaction_id=transaction_id,
    )
    return cast("nio.RoomSendResponse | nio.RoomSendError | None", response)


async def _prepare_matrix_message(
    client: nio.AsyncClient,
    room_id: str,
    content: dict[str, Any],
    *,
    room_encrypted: bool,
    operation: str,
    sidecar_required: bool = False,
) -> _PreparedMatrixMessage | MatrixDeliveryFailure:
    """Prepare one message, rebuilding once if encryption turns on while yielding."""
    rooms = client.rooms
    cache_bypass = rooms.get(room_id) is None and not room_encrypted

    while True:
        # Attach inline media keys before sizing so sidecar/reasoning limits see the full wire payload.
        attached = attach_inline_media(content, room_id, room_encrypted=room_encrypted)
        # Reasoning must not push an ordinary-size message or edit into a sidecar.
        fitted = fit_reasoning_to_ordinary_event(client, room_id, attached, room_encrypted=room_encrypted)
        try:
            content_sent = await prepare_large_message(
                client,
                room_id,
                fitted,
                room_encrypted=room_encrypted,
                sidecar_required=sidecar_required,
            )
        except MatrixEventTooLargeError as error:
            return MatrixDeliveryFailure(MatrixDeliveryFailureKind.PAYLOAD_TOO_LARGE, str(error))

        # An unchanged return means preparation did not yield, so room state
        # could not have changed within this task. A changed plaintext payload
        # may contain a sidecar uploaded across an await. Recheck only then.
        # If encryption became enabled, rebuild from the semantic source once:
        # the first upload remains unreferenced and the sent event points only
        # at encrypted bytes. Matrix room encryption cannot later be disabled.
        if room_encrypted or content_sent is fitted:
            return _PreparedMatrixMessage(content_sent, cache_bypass)
        encryption_outcome = await resolve_room_encryption_outcome(
            client,
            room_id,
            operation=operation,
        )
        if isinstance(encryption_outcome, MatrixDeliveryFailure):
            return encryption_outcome
        room_encrypted = encryption_outcome
        cache_bypass = rooms.get(room_id) is None and not room_encrypted
        if not room_encrypted:
            return _PreparedMatrixMessage(content_sent, cache_bypass)


async def prepare_message_content(
    client: nio.AsyncClient,
    room_id: str,
    content: dict[str, Any],
    *,
    provenance: OutboundProvenance,
    inline_only: bool = False,
    room_encrypted: bool | None = None,
) -> FrozenContent | MatrixDeliveryFailure:
    """Freeze content, sizing it for encrypted replay unless inline-only delivery was requested."""
    encryption_outcome = room_encrypted
    if encryption_outcome is None:
        encryption_outcome = await resolve_room_encryption_outcome(client, room_id, operation="prepare_message")
    if isinstance(encryption_outcome, MatrixDeliveryFailure):
        return encryption_outcome
    attached = attach_inline_media(stamped(content, provenance), room_id, room_encrypted=encryption_outcome)
    if inline_only:
        if not fits_one_event(client, room_id, attached, room_encrypted=encryption_outcome):
            return MatrixDeliveryFailure(MatrixDeliveryFailureKind.PAYLOAD_TOO_LARGE, "Payload does not fit inline")
        return FrozenContent(attached)
    try:
        prepared = await prepare_large_message(
            client,
            room_id,
            attached,
            room_encrypted=encryption_outcome,
            prepare_for_encrypted_delivery=True,
        )
        return FrozenContent(prepared)
    except MatrixSidecarUploadError as error:
        return MatrixDeliveryFailure(MatrixDeliveryFailureKind.SEND_EXCEPTION, str(error))
    except MatrixEventTooLargeError as error:
        return MatrixDeliveryFailure(MatrixDeliveryFailureKind.PAYLOAD_TOO_LARGE, str(error))


async def send_message_outcome(
    client: nio.AsyncClient,
    room_id: str,
    content: dict[str, Any],
    *,
    provenance: OutboundProvenance,
    message_type: str = "m.room.message",
    operation: str = "send_message",
    transaction_id: str | None = None,
    wire_event_type: str | None = None,
    write_allowed: Callable[[], bool] | None = None,
    sidecar_required: bool = False,
    validate_send: Callable[[], Awaitable[None]] | None = None,
    transient_failure_recoverable: bool = False,
) -> MatrixSendOutcome:
    """Publish a message, or return a typed failure instead of dropping a required sidecar."""
    room_encrypted = await resolve_room_encryption_outcome(client, room_id, operation=operation)
    if isinstance(room_encrypted, MatrixDeliveryFailure):
        return room_encrypted
    return await _send_resolved_message(
        client,
        room_id,
        content,
        provenance=provenance,
        room_encrypted=room_encrypted,
        message_type=message_type,
        operation=operation,
        transaction_id=transaction_id,
        wire_event_type=wire_event_type,
        write_allowed=write_allowed,
        sidecar_required=sidecar_required,
        validate_send=validate_send,
        transient_failure_recoverable=transient_failure_recoverable,
    )


async def send_frozen_outcome(
    client: nio.AsyncClient,
    room_id: str,
    frozen: FrozenContent,
    *,
    message_type: str = "m.room.message",
    operation: str = "send_message",
    transaction_id: str | None = None,
    wire_event_type: str | None = None,
    write_allowed: Callable[[], bool] | None = None,
    transient_failure_recoverable: bool = False,
) -> MatrixSendOutcome:
    """Replay a durable payload as frozen, with only the usual wire encoding of tool markers."""
    room_encrypted = await resolve_room_encryption_outcome(
        client,
        room_id,
        operation=operation,
        verify_plaintext=wire_event_type == "m.room.message",
    )
    if isinstance(room_encrypted, MatrixDeliveryFailure):
        return room_encrypted
    current_event_type = "m.room.encrypted" if room_encrypted and message_type != "m.reaction" else message_type
    if wire_event_type is not None and current_event_type != wire_event_type:
        return MatrixDeliveryFailure(
            MatrixDeliveryFailureKind.ENCRYPTION_GUARD,
            "Room encryption changed the event type of the reserved transaction",
        )
    cache_bypass = client.rooms.get(room_id) is None and not room_encrypted
    return await _deliver_prepared_message(
        client,
        room_id,
        _PreparedMatrixMessage(frozen, cache_bypass),
        room_encrypted=room_encrypted,
        message_type=message_type,
        operation=operation,
        transaction_id=transaction_id,
        wire_event_type=wire_event_type,
        write_allowed=write_allowed,
        transient_failure_recoverable=transient_failure_recoverable,
    )


async def _send_resolved_message(
    client: nio.AsyncClient,
    room_id: str,
    content: dict[str, Any],
    *,
    provenance: OutboundProvenance,
    room_encrypted: bool,
    message_type: str,
    operation: str,
    transaction_id: str | None = None,
    wire_event_type: str | None = None,
    write_allowed: Callable[[], bool] | None = None,
    sidecar_required: bool = False,
    validate_send: Callable[[], Awaitable[None]] | None = None,
    transient_failure_recoverable: bool = False,
) -> MatrixSendOutcome:
    """Prepare and send one message with the room encryption its caller resolved after any upload it references."""
    current_event_type = "m.room.encrypted" if room_encrypted and message_type != "m.reaction" else message_type
    if wire_event_type is not None and current_event_type != wire_event_type:
        return MatrixDeliveryFailure(
            MatrixDeliveryFailureKind.ENCRYPTION_GUARD,
            "Room encryption changed the expected event type",
        )
    emit_timing_event(
        "Matrix send timing",
        phase="prepare_start",
        room_id=room_id,
        message_type=message_type,
    )
    prepared = await _prepare_matrix_message(
        client,
        room_id,
        stamped(content, provenance, event_type=message_type),
        room_encrypted=room_encrypted,
        operation=operation,
        sidecar_required=sidecar_required,
    )
    if isinstance(prepared, MatrixDeliveryFailure):
        return prepared
    emit_timing_event(
        "Matrix send timing",
        phase="prepare_finish",
        room_id=room_id,
        message_type=message_type,
    )
    return await _deliver_prepared_message(
        client,
        room_id,
        prepared,
        room_encrypted=room_encrypted,
        message_type=message_type,
        operation=operation,
        transaction_id=transaction_id,
        wire_event_type=wire_event_type,
        write_allowed=write_allowed,
        transient_failure_recoverable=transient_failure_recoverable,
        validate_send=validate_send,
    )


async def _deliver_prepared_message(
    client: nio.AsyncClient,
    room_id: str,
    prepared: _PreparedMatrixMessage,
    *,
    room_encrypted: bool,
    message_type: str,
    operation: str,
    transaction_id: str | None,
    write_allowed: Callable[[], bool] | None,
    transient_failure_recoverable: bool,
    wire_event_type: str | None = None,
    validate_send: Callable[[], Awaitable[None]] | None = None,
) -> MatrixSendOutcome:
    content_sent = prepared.content
    cache_bypass = prepared.cache_bypass
    emit_timing_event(
        "Matrix send timing",
        phase="send_start",
        room_id=room_id,
        message_type=message_type,
        cache_bypass=cache_bypass,
    )
    # Only actual managed clients run the PUT guard; validate inline after preparation for other clients.
    if issubclass(type(client), MindRoomAsyncClient) and any(
        guard is not None for guard in (write_allowed, wire_event_type, validate_send)
    ):
        transaction_id = transaction_id or str(uuid4())
        scope = cast("MindRoomAsyncClient", client).scoped_room_send(
            room_id,
            transaction_id,
            write_allowed,
            wire_event_type=wire_event_type,
            validate_send=validate_send,
        )
    else:
        if validate_send is not None:
            await validate_send()
        scope = nullcontext()
    with scope:
        response = await _send_prepared_room_message(
            client,
            room_id,
            content_sent,
            message_type=message_type,
            cache_bypass=cache_bypass,
            operation=operation,
            transaction_id=transaction_id,
            write_allowed=write_allowed,
        )
    if response is None:
        emit_timing_event(
            "Matrix send timing",
            phase="send_finish",
            room_id=room_id,
            message_type=message_type,
            cache_bypass=cache_bypass,
            outcome="error",
            error="delivery_exception",
        )
        return MatrixDeliveryFailure(MatrixDeliveryFailureKind.SEND_EXCEPTION, "local delivery exception")
    if isinstance(response, nio.RoomSendResponse):
        emit_timing_event(
            "Matrix send timing",
            phase="send_finish",
            room_id=room_id,
            message_type=message_type,
            cache_bypass=cache_bypass,
            outcome="sent",
            event_id=str(response.event_id),
        )
        logger.debug(
            "matrix_message_sent",
            room_id=room_id,
            event_id=str(response.event_id),
            cache_bypass=cache_bypass,
        )
        return DeliveredMatrixEvent(event_id=str(response.event_id), content_sent=content_sent)
    failure_kind = MatrixDeliveryFailureKind.UNEXPECTED_RESPONSE
    failure_detail = None
    status = response_http_status(response)
    if isinstance(response, nio.RoomSendError):
        if response.status_code == "M_TOO_LARGE":
            failure_kind = MatrixDeliveryFailureKind.PAYLOAD_TOO_LARGE
            failure_detail = response.message
        elif room_encrypted and _refuses_encryption(response):
            failure_kind = MatrixDeliveryFailureKind.ENCRYPTION_REFUSED
            failure_detail = response.message
    emit_timing_event(
        "Matrix send timing",
        phase="send_finish",
        room_id=room_id,
        message_type=message_type,
        cache_bypass=cache_bypass,
        outcome="error",
        **tool_log_details(error=lambda: str(response)),
    )
    log = logger.warning if transient_failure_recoverable and is_transient_homeserver_status(status) else logger.error
    log(
        "matrix_message_send_failed",
        room_id=room_id,
        http_status=status,
        cache_bypass=cache_bypass,
        **tool_log_details(error=lambda: str(response)),
    )
    return MatrixDeliveryFailure(failure_kind, str(response) if failure_detail is None else failure_detail, status)


async def send_message_result(
    client: nio.AsyncClient,
    room_id: str,
    content: dict[str, Any],
    *,
    provenance: OutboundProvenance,
    message_type: str = "m.room.message",
    operation: str = "send_message",
    transaction_id: str | None = None,
    wire_event_type: str | None = None,
    write_allowed: Callable[[], bool] | None = None,
    sidecar_required: bool = False,
    validate_send: Callable[[], Awaitable[None]] | None = None,
) -> DeliveredMatrixEvent | None:
    """Send a message to a Matrix room and return the prepared delivered payload."""
    outcome = await send_message_outcome(
        client,
        room_id,
        content,
        provenance=provenance,
        message_type=message_type,
        operation=operation,
        transaction_id=transaction_id,
        wire_event_type=wire_event_type,
        write_allowed=write_allowed,
        sidecar_required=sidecar_required,
        validate_send=validate_send,
    )
    return outcome if isinstance(outcome, DeliveredMatrixEvent) else None


_MEDIA_TOO_LARGE_HINT = (
    "Compress it (for example into a .zip archive or a smaller/lower-bitrate media file) or split it, then send again."
)


def _format_media_too_large_detail(filename: str, file_size: int, max_upload_size: int | None) -> str:
    """Build an actionable M_TOO_LARGE error detail for an oversized media upload."""
    file_size_text = format_byte_size(file_size)
    if max_upload_size is not None and file_size > max_upload_size:
        limit_text = format_byte_size(max_upload_size)
        if file_size_text == limit_text:
            file_size_text = f"{file_size_text}, {file_size} B"
            limit_text = f"{limit_text} ({max_upload_size} B)"
        return (
            f"Attachment '{filename}' ({file_size_text}) exceeds the homeserver upload limit "
            f"of {limit_text} (M_TOO_LARGE). {_MEDIA_TOO_LARGE_HINT}"
        )
    return (
        f"Attachment '{filename}' ({file_size_text}) was rejected by the homeserver as too large "
        f"(M_TOO_LARGE). {_MEDIA_TOO_LARGE_HINT}"
    )


def _too_large_failure(
    *,
    room_id: str,
    filename: str,
    file_size: int,
    max_upload_size: int | None,
    http_status: int | None = None,
    response: object = None,
) -> MatrixDeliveryFailure:
    """Log and build a PAYLOAD_TOO_LARGE failure for pre-flight or server upload rejections."""
    detail = _format_media_too_large_detail(filename, file_size, max_upload_size)
    if response is None:
        logger.warning(
            "matrix_media_upload_exceeds_limit",
            room_id=room_id,
            size_bytes=file_size,
            max_upload_size=max_upload_size,
            **tool_log_details(filename=filename),
        )
    else:
        logger.error(
            "matrix_media_upload_too_large",
            room_id=room_id,
            size_bytes=file_size,
            max_upload_size=max_upload_size,
            http_status=http_status,
            **tool_log_details(filename=filename, response=lambda: str(response)),
        )
    return MatrixDeliveryFailure(MatrixDeliveryFailureKind.PAYLOAD_TOO_LARGE, detail, status=413)


async def _check_upload_size_limit(
    client: nio.AsyncClient,
    *,
    room_id: str,
    filename: str,
    file_size: int,
) -> MatrixDeliveryFailure | None:
    """Check ``file_size`` against ``m.upload.size``, revalidating a cached limit before rejecting."""
    cached_limit = cached_homeserver_max_upload_size(client)
    if cached_limit is not None:
        if file_size <= cached_limit:
            return None
        max_upload_size = await homeserver_max_upload_size(client, force_refresh=True)
    else:
        max_upload_size = await homeserver_max_upload_size(client)
    if max_upload_size is not None and file_size > max_upload_size:
        return _too_large_failure(
            room_id=room_id,
            filename=filename,
            file_size=file_size,
            max_upload_size=max_upload_size,
        )
    return None


async def _upload_checked_media_bytes(  # noqa: PLR0911
    client: nio.AsyncClient,
    room_id: str,
    media_bytes: bytes,
    *,
    filename: str,
    mimetype: str,
) -> tuple[str, dict[str, Any]] | MatrixDeliveryFailure:
    """Encrypt (when required) and upload media bytes whose size already passed pre-flight."""
    room_encrypted = await resolve_room_encryption_outcome(client, room_id, operation="upload_media_bytes")
    if isinstance(room_encrypted, MatrixDeliveryFailure):
        return room_encrypted
    try:
        prepared = prepare_media_upload(media_bytes, filename=filename, mimetype=mimetype, encrypt=room_encrypted)
        info = prepared.info()
    except Exception:
        logger.error(  # noqa: TRY400 - tracebacks can expose protected payloads
            "Failed to encrypt Matrix media upload",
            **tool_log_details(filename=filename, exc_info=True),
        )
        return MatrixDeliveryFailure(MatrixDeliveryFailureKind.SEND_EXCEPTION, "Failed to encrypt Matrix media upload")
    encrypted_file_payload = prepared.encrypted_file_content(url="")

    try:
        upload_response = await upload_media_bytes(
            client,
            prepared.data,
            content_type=prepared.content_type,
            filename=prepared.filename,
        )
    except Exception:
        logger.error(  # noqa: TRY400 - tracebacks can expose protected payloads
            "Failed uploading Matrix media",
            **tool_log_details(filename=filename, exc_info=True),
        )
        return MatrixDeliveryFailure(MatrixDeliveryFailureKind.SEND_EXCEPTION, "Failed uploading Matrix media")

    mxc_uri = upload_content_uri(upload_response)
    if mxc_uri is None:
        raw_response = upload_response[0] if isinstance(upload_response, tuple) else upload_response
        http_status = response_http_status(raw_response)
        if isinstance(raw_response, nio.UploadError) and (
            raw_response.status_code == "M_TOO_LARGE" or http_status == 413
        ):
            max_upload_size = await homeserver_max_upload_size(client, force_refresh=True)
            return _too_large_failure(
                room_id=room_id,
                filename=filename,
                file_size=len(media_bytes),
                max_upload_size=max_upload_size,
                http_status=http_status,
                response=upload_response,
            )
        logger.error(
            "Failed Matrix media upload response",
            http_status=http_status,
            **tool_log_details(filename=filename, response=lambda: str(upload_response)),
        )
        return MatrixDeliveryFailure(
            MatrixDeliveryFailureKind.UNEXPECTED_RESPONSE,
            str(raw_response),
            status=http_status,
        )

    # Encryption can turn on while a plaintext upload is in flight, and an event
    # must never point an encrypted room at plaintext bytes. Matrix room
    # encryption cannot later be disabled, so an encrypted upload stays valid.
    if not room_encrypted:
        post_upload = await resolve_room_encryption_outcome(client, room_id, operation="upload_media_bytes")
        if post_upload is not False:
            logger.error(
                "matrix_room_encrypted_during_plaintext_upload",
                room_id=room_id,
                **tool_log_details(filename=filename),
            )
            if isinstance(post_upload, MatrixDeliveryFailure):
                return post_upload
            return MatrixDeliveryFailure(
                MatrixDeliveryFailureKind.ENCRYPTION_GUARD,
                "Room encryption turned on during plaintext media upload",
            )

    upload_payload: dict[str, Any] = {"info": info}
    if encrypted_file_payload is not None:
        encrypted_file_payload["url"] = mxc_uri
        upload_payload["file"] = encrypted_file_payload
    return mxc_uri, upload_payload


async def _upload_file_as_mxc_outcome(
    client: nio.AsyncClient,
    room_id: str,
    file_path: Path,
    *,
    mimetype: str,
    filename: str,
) -> tuple[str, dict[str, Any]] | MatrixDeliveryFailure:
    """Upload a local file as MXC, checking ``m.upload.size`` before reading it into RAM."""
    try:
        file_stat = await asyncio.to_thread(file_path.stat)
    except OSError:
        logger.error(  # noqa: TRY400 - tracebacks can expose protected payloads
            "Failed to stat file before upload",
            **tool_log_details(path=str(file_path), exc_info=True),
        )
        return MatrixDeliveryFailure(MatrixDeliveryFailureKind.SEND_EXCEPTION, "Failed to read file before upload")
    if not stat.S_ISREG(file_stat.st_mode):
        logger.error("Cannot send non-file attachment", **tool_log_details(path=str(file_path)))
        return MatrixDeliveryFailure(MatrixDeliveryFailureKind.SEND_EXCEPTION, "Cannot send non-file attachment")
    file_size = file_stat.st_size

    if (
        too_large := await _check_upload_size_limit(client, room_id=room_id, filename=filename, file_size=file_size)
    ) is not None:
        return too_large

    try:
        file_bytes = await asyncio.to_thread(file_path.read_bytes)
    except OSError:
        logger.error(  # noqa: TRY400 - tracebacks can expose protected payloads
            "Failed to read file before upload",
            **tool_log_details(path=str(file_path), exc_info=True),
        )
        return MatrixDeliveryFailure(MatrixDeliveryFailureKind.SEND_EXCEPTION, "Failed to read file before upload")

    if (
        len(file_bytes) != file_size
        and (
            too_large := await _check_upload_size_limit(
                client,
                room_id=room_id,
                filename=filename,
                file_size=len(file_bytes),
            )
        )
        is not None
    ):
        return too_large

    return await _upload_checked_media_bytes(client, room_id, file_bytes, filename=filename, mimetype=mimetype)


async def upload_media_bytes_as_mxc_outcome(
    client: nio.AsyncClient,
    room_id: str,
    media_bytes: bytes,
    *,
    filename: str,
    mimetype: str,
) -> tuple[str, dict[str, Any]] | MatrixDeliveryFailure:
    """Upload an in-memory Matrix media payload as MXC, returning a typed failure on error.

    The payload carries an encrypted ``file`` exactly when the room is encrypted once the upload finished.
    """
    if (
        too_large := await _check_upload_size_limit(
            client,
            room_id=room_id,
            filename=filename,
            file_size=len(media_bytes),
        )
    ) is not None:
        return too_large
    return await _upload_checked_media_bytes(client, room_id, media_bytes, filename=filename, mimetype=mimetype)


async def upload_media_bytes_as_mxc(
    client: nio.AsyncClient,
    room_id: str,
    media_bytes: bytes,
    *,
    filename: str,
    mimetype: str,
) -> tuple[str | None, dict[str, Any] | None]:
    """Upload an in-memory Matrix media payload as MXC, encrypting for encrypted rooms.

    The payload carries an encrypted ``file`` exactly when the room is encrypted once the upload finished.
    """
    outcome = await upload_media_bytes_as_mxc_outcome(
        client,
        room_id,
        media_bytes,
        filename=filename,
        mimetype=mimetype,
    )
    return (None, None) if isinstance(outcome, MatrixDeliveryFailure) else outcome


def _msgtype_for_mimetype(mimetype: str) -> str:
    """Return the Matrix msgtype appropriate for the given MIME type."""
    major = mimetype.split("/", 1)[0]
    if major == "image":
        return "m.image"
    if major == "video":
        return "m.video"
    if major == "audio":
        return "m.audio"
    return "m.file"


def _voice_audio_details(duration_ms: int | None, waveform: Sequence[int] | None) -> dict[str, Any] | None:
    """Build Matrix voice-message audio details when duration is available."""
    if duration_ms is None:
        return None
    audio_details: dict[str, Any] = {"duration": duration_ms}
    if waveform is not None:
        audio_details["waveform"] = [min(1024, max(0, int(level))) for level in waveform]
    return audio_details


def _media_message_content(
    msgtype: str,
    body: str,
    info: dict[str, Any],
    media_source: dict[str, Any],
    *,
    filename: str | None,
    extra_content: dict[str, Any] | None,
    thread_id: str | None,
    latest_thread_event_id: str | None,
) -> dict[str, Any]:
    """Build one media event; extra content never replaces the media source or the thread relation."""
    content: dict[str, Any] = {"msgtype": msgtype, "body": body, "info": info}
    if filename is not None:
        content["filename"] = filename
    if extra_content:
        content.update(extra_content)
    content.update(media_source)
    if thread_id is not None:
        content["m.relates_to"] = build_thread_relation(thread_id, latest_thread_event_id=latest_thread_event_id)
    return content


async def _send_uploaded_media(
    client: nio.AsyncClient,
    room_id: str,
    mxc_uri: str,
    upload_payload: dict[str, Any],
    *,
    provenance: OutboundProvenance,
    msgtype: str,
    body: str,
    filename: str | None,
    extra_content: dict[str, Any] | None,
    thread_id: str | None,
    latest_thread_event_id: str | None,
) -> MatrixSendOutcome:
    """Send one media event from an upload that already matches the room's encryption."""
    encrypted_file = upload_payload.get("file")
    content = _media_message_content(
        msgtype,
        body,
        upload_payload["info"],
        {"file": encrypted_file} if encrypted_file is not None else {"url": mxc_uri},
        filename=filename,
        extra_content=extra_content,
        thread_id=thread_id,
        latest_thread_event_id=latest_thread_event_id,
    )
    return await _send_resolved_message(
        client,
        room_id,
        content,
        provenance=provenance,
        room_encrypted=encrypted_file is not None,
        message_type="m.room.message",
        operation="send_message",
    )


async def send_file_message_outcome(
    client: nio.AsyncClient,
    room_id: str,
    file_path: str | Path,
    *,
    provenance: OutboundProvenance,
    thread_id: str | None = None,
    latest_thread_event_id: str | None = None,
    filename: str | None = None,
    mimetype: str | None = None,
    extra_content: dict[str, Any] | None = None,
) -> MatrixSendOutcome | None:
    """Upload a file and send it with the appropriate Matrix message type, returning what came of the event's send.

    Returns ``MatrixDeliveryFailure(PAYLOAD_TOO_LARGE, ...)`` when the file exceeds the homeserver upload limit.
    ``None`` means the file could not be uploaded for another reason, so no event was requested.
    ``filename`` names the upload for recipients and defaults to the file's own name.
    ``mimetype`` defaults to a guess from the file's own name.
    """
    resolved_path = Path(file_path).expanduser().resolve()
    display_name = filename or resolved_path.name
    mimetype = mimetype or named_mime_type(resolved_path.name) or "application/octet-stream"
    upload_outcome = await _upload_file_as_mxc_outcome(
        client,
        room_id,
        resolved_path,
        mimetype=mimetype,
        filename=display_name,
    )
    if isinstance(upload_outcome, MatrixDeliveryFailure):
        # Surface PAYLOAD_TOO_LARGE directly; other upload failures return None so callers
        # like matrix_user_writes._delivered know no event was requested instead of reporting "unconfirmed".
        if upload_outcome.kind is MatrixDeliveryFailureKind.PAYLOAD_TOO_LARGE:
            return upload_outcome
        return None
    mxc_uri, upload_payload = upload_outcome

    msgtype = _msgtype_for_mimetype(mimetype)
    return await _send_uploaded_media(
        client,
        room_id,
        mxc_uri,
        upload_payload,
        provenance=provenance,
        msgtype=msgtype,
        body=display_name,
        filename=display_name if msgtype == "m.file" else None,
        extra_content=extra_content,
        thread_id=thread_id,
        latest_thread_event_id=latest_thread_event_id,
    )


async def send_file_message(
    client: nio.AsyncClient,
    room_id: str,
    file_path: str | Path,
    *,
    provenance: OutboundProvenance,
    thread_id: str | None = None,
    latest_thread_event_id: str | None = None,
    filename: str | None = None,
    mimetype: str | None = None,
    extra_content: dict[str, Any] | None = None,
) -> str | None:
    """Upload a file and send it as ``send_file_message_outcome`` does, returning the event's ID only when it was sent."""
    outcome = await send_file_message_outcome(
        client,
        room_id,
        file_path,
        provenance=provenance,
        thread_id=thread_id,
        latest_thread_event_id=latest_thread_event_id,
        filename=filename,
        mimetype=mimetype,
        extra_content=extra_content,
    )
    return outcome.event_id if isinstance(outcome, DeliveredMatrixEvent) else None


async def send_runtime_encrypted_media_message(
    client: nio.AsyncClient,
    room_id: str,
    attachment: RuntimeEncryptedMediaAttachment,
    *,
    provenance: OutboundProvenance,
    thread_id: str | None = None,
    caption: str | None = None,
    latest_thread_event_id: str | None = None,
    extra_content: dict[str, Any] | None = None,
) -> str | None:
    """Send an existing encrypted MXC object without writing or uploading plaintext bytes."""
    msgtype = _msgtype_for_mimetype(attachment.mime_type)
    content = _media_message_content(
        msgtype,
        caption or attachment.filename,
        {"size": attachment.size, "mimetype": attachment.mime_type},
        {"file": attachment.encrypted_file_content()},
        filename=attachment.filename if msgtype == "m.file" else None,
        extra_content=extra_content,
        thread_id=thread_id,
        latest_thread_event_id=latest_thread_event_id,
    )
    delivered = await send_message_result(
        client,
        room_id,
        content,
        provenance=provenance,
        operation="send_runtime_encrypted_media_message",
    )
    return delivered.event_id if delivered is not None else None


async def send_audio_message(
    client: nio.AsyncClient,
    room_id: str,
    audio_bytes: bytes,
    *,
    provenance: OutboundProvenance,
    mimetype: str,
    filename: str = "voice-message.opus",
    caption: str | None = None,
    duration_ms: int | None = None,
    waveform: Sequence[int] | None = None,
    thread_id: str | None = None,
    latest_thread_event_id: str | None = None,
) -> str | None:
    """Upload and send a Matrix voice message with generated voice metadata."""
    mxc_uri, upload_payload = await upload_media_bytes_as_mxc(
        client,
        room_id,
        audio_bytes,
        filename=filename,
        mimetype=mimetype,
    )
    if mxc_uri is None or upload_payload is None:
        return None

    audio_details = _voice_audio_details(duration_ms, waveform)
    voice_content: dict[str, Any] = {}
    if audio_details is not None:
        upload_payload["info"]["duration"] = audio_details["duration"]
        voice_content = {"org.matrix.msc3245.voice": {}, "org.matrix.msc1767.audio": audio_details}
    outcome = await _send_uploaded_media(
        client,
        room_id,
        mxc_uri,
        upload_payload,
        provenance=provenance,
        msgtype="m.audio",
        body=caption or filename,
        filename=filename if caption else None,
        extra_content=voice_content,
        thread_id=thread_id,
        latest_thread_event_id=latest_thread_event_id,
    )
    return outcome.event_id if isinstance(outcome, DeliveredMatrixEvent) else None


def build_edit_event_content(
    *,
    event_id: str,
    new_content: dict[str, Any],
    new_text: str,
    extra_content: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Wrap replacement content in one Matrix m.replace edit envelope."""
    replacement_content = dict(new_content)
    if extra_content:
        replacement_content.update(extra_content)
    edit_content = build_matrix_edit_content(event_id, replacement_content)
    edit_content.update(
        {
            # Keep the fallback event's notification semantics aligned with
            # the replacement. In-progress streams use m.notice; terminal
            # updates return to m.text.
            "msgtype": replacement_content.get("msgtype", "m.text"),
            "body": f"* {new_text}",
        },
    )
    if extra_content:
        edit_content.update(
            {key: value for key, value in extra_content.items() if key not in EDIT_REPLACEMENT_ONLY_CONTENT_KEYS},
        )
    formatted_body = replacement_content.get("formatted_body")
    if isinstance(formatted_body, str):
        edit_content.update(format="org.matrix.custom.html", formatted_body=formatted_body)
    else:
        edit_content.pop("format", None)
        edit_content.pop("formatted_body", None)
    return edit_content


async def edit_message_outcome(
    client: nio.AsyncClient,
    room_id: str,
    event_id: str,
    new_content: dict[str, Any],
    new_text: str,
    *,
    provenance: OutboundProvenance,
    extra_content: dict[str, Any] | None = None,
    transaction_id: str | None = None,
    transient_failure_recoverable: bool = False,
) -> MatrixSendOutcome:
    """Edit an existing Matrix message and return the delivered payload or a typed failure."""
    edit_content = build_edit_event_content(
        event_id=event_id,
        new_content=new_content,
        new_text=new_text,
        extra_content=extra_content,
    )

    return await send_message_outcome(
        client,
        room_id,
        edit_content,
        provenance=provenance,
        operation="edit_message",
        transaction_id=transaction_id,
        transient_failure_recoverable=transient_failure_recoverable,
    )


async def edit_message_result(
    client: nio.AsyncClient,
    room_id: str,
    event_id: str,
    new_content: dict[str, Any],
    new_text: str,
    *,
    provenance: OutboundProvenance,
    extra_content: dict[str, Any] | None = None,
    transaction_id: str | None = None,
    transient_failure_recoverable: bool = False,
) -> DeliveredMatrixEvent | None:
    """Edit an existing Matrix message and return the prepared delivered payload."""
    outcome = await edit_message_outcome(
        client,
        room_id,
        event_id,
        new_content,
        new_text,
        provenance=provenance,
        extra_content=extra_content,
        transaction_id=transaction_id,
        transient_failure_recoverable=transient_failure_recoverable,
    )
    return outcome if isinstance(outcome, DeliveredMatrixEvent) else None


__all__ = [
    "DeliveredMatrixEvent",
    "MatrixDeliveryFailure",
    "MatrixDeliveryFailureKind",
    "MatrixSendOutcome",
    "build_edit_event_content",
    "cached_room",
    "can_send_to_encrypted_room",
    "edit_message_outcome",
    "edit_message_result",
    "prepare_message_content",
    "resolve_room_encryption_outcome",
    "says_encryption_is_disabled",
    "send_audio_message",
    "send_file_message",
    "send_file_message_outcome",
    "send_frozen_outcome",
    "send_message_outcome",
    "send_message_result",
    "send_room_event_result",
    "send_runtime_encrypted_media_message",
    "upload_media_bytes_as_mxc",
    "upload_media_bytes_as_mxc_outcome",
]
