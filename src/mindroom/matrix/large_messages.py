"""Handle large Matrix messages that exceed the 64KB event limit.

When a message is too large, we upload the full original content payload as
JSON and send a compact preview event with a pointer to that sidecar.
"""

from __future__ import annotations

import json
import re
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from html import unescape as html_unescape
from time import monotonic
from typing import TYPE_CHECKING, Any

import nio
from aiohttp import ClientConnectionError

from mindroom.constants import (
    ATTACHMENT_IDS_KEY,
    HOOK_MESSAGE_RECEIVED_DEPTH_KEY,
    HOOK_SOURCE_KEY,
    ORIGINAL_SENDER_KEY,
    PER_FIRE_THREAD_ROOT_EVENT_ID_KEY,
    PER_FIRE_THREAD_ROOT_KEY,
    SKIP_MENTIONS_KEY,
    SOURCE_KIND_KEY,
    VISIBLE_ROUTER_VOICE_ECHO_KEY,
    VOICE_RAW_AUDIO_FALLBACK_KEY,
    VOICE_SOURCE_EVENT_ID_KEY,
    VOICE_TRANSCRIPT_KEY,
)
from mindroom.logging_config import get_logger
from mindroom.matrix.client_session import single_attempt_transport
from mindroom.matrix.encrypted_event_metadata import encryption_visible_metadata
from mindroom.matrix.inline_media import copy_referenced_inline_media
from mindroom.matrix.media import (
    is_retryable_upload_error,
    prepare_media_upload,
    transport_closed_for_shutdown,
    upload_content_uri,
    upload_http_status,
    upload_media_bytes,
)
from mindroom.matrix.message_builder import markdown_to_html
from mindroom.matrix.provenance import PROVENANCE_CONTENT_KEYS
from mindroom.matrix.thread_links import ORIGIN_KEY
from mindroom.matrix.utf16 import utf16_length
from mindroom.matrix_content_keys import (
    CALL_TRANSCRIPT_CONTENT_KEY,
    EDIT_REPLACEMENT_ONLY_CONTENT_KEYS,
    INLINE_MEDIA_CONTENT_KEY,
    NONTERMINAL_STREAM_STATUSES,
    REASONING_CONTENT_KEY,
    SCHEDULED_HISTORY_LIMIT_KEY,
    SCHEDULED_MODEL_KEY,
    SILENT_SCHEDULE_RUN_CONTENT_KEY,
    STREAM_STATUS_KEY,
    STREAM_VISIBLE_BODY_KEY,
    STREAM_WARMUP_SUFFIX_KEY,
    SUPPRESS_PUSH_KEY,
    TODO_POKE_CONTENT_KEY,
    TOOL_TRACE_CONTENT_KEY,
)
from mindroom.matrix_identifiers import has_agent_username
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.tool_system.events import has_placeholder_body, html_block_spans, tool_markers_out_of_text

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

__all__ = [
    "EDIT_MESSAGE_SIZE_LIMIT",
    "MatrixEventTooLargeError",
    "MatrixSidecarUploadError",
    "calculate_event_size",
    "content_fits_normal_event",
    "fit_reasoning_to_ordinary_event",
    "fit_silent_run_content",
    "fits_one_event",
    "is_edit_message",
    "prepare_large_message",
    "should_send_oversized_nonterminal_streaming_edit",
    "sidecar_upload_is_usable",
    "upload_json_sidecar",
]

logger = get_logger(__name__)

# Conservative limits accounting for Matrix overhead
_NORMAL_MESSAGE_LIMIT = 55000  # ~55KB for regular messages
EDIT_MESSAGE_SIZE_LIMIT = 27000  # ~27KB for edits (they roughly double in size)
# The most reasoning a progress edit carries when it goes out as a sidecar; its terminal update carries all of it.
_PROGRESS_SIDECAR_REASONING_CHARACTERS = 16_000
_LARGE_MESSAGE_PREVIEW_OVERHEAD_BYTES = 5000  # Reserve room for Matrix relation and preview metadata.
_PASSTHROUGH_CONTENT_KEYS = frozenset(
    {
        *PROVENANCE_CONTENT_KEYS,
        "m.mentions",
        HOOK_SOURCE_KEY,
        SKIP_MENTIONS_KEY,
        SOURCE_KIND_KEY,
        ATTACHMENT_IDS_KEY,
        HOOK_MESSAGE_RECEIVED_DEPTH_KEY,
        ORIGINAL_SENDER_KEY,
        PER_FIRE_THREAD_ROOT_EVENT_ID_KEY,
        PER_FIRE_THREAD_ROOT_KEY,
        SCHEDULED_HISTORY_LIMIT_KEY,
        SCHEDULED_MODEL_KEY,
        AI_RUN_METADATA_KEY,
        STREAM_STATUS_KEY,
        STREAM_WARMUP_SUFFIX_KEY,
        SUPPRESS_PUSH_KEY,
        VISIBLE_ROUTER_VOICE_ECHO_KEY,
        VOICE_RAW_AUDIO_FALLBACK_KEY,
        VOICE_SOURCE_EVENT_ID_KEY,
        VOICE_TRANSCRIPT_KEY,
    },
)
_SIDECAR_ONLY_MINDROOM_KEYS = frozenset(
    {
        "io.mindroom.long_text",
        INLINE_MEDIA_CONTENT_KEY,
        CALL_TRANSCRIPT_CONTENT_KEY,
        TODO_POKE_CONTENT_KEY,
        TOOL_TRACE_CONTENT_KEY,
        REASONING_CONTENT_KEY,
        STREAM_VISIBLE_BODY_KEY,
    },
)
_EDIT_WRAPPER_EXCLUDED_KEYS = _SIDECAR_ONLY_MINDROOM_KEYS | EDIT_REPLACEMENT_ONLY_CONTENT_KEYS
_FILE_FALLBACK_KEYS = ("url", "file", "filename", "info")
_NONTERMINAL_STREAM_PREVIEW_BYTES = 12000
_PREVIEW_SHRINK_MARGIN = 0.9
_MATRIX_EVENT_HARD_LIMIT = 64000
_MEGOLM_AES_BLOCK_BYTES = 16
_MEGOLM_MAX_MESSAGE_INDEX_VARINT_BYTES = 5
_MEGOLM_BASE64_KEY_LENGTH = 43
_UNREPRESENTABLE_MESSAGE_ERROR = "Large message cannot fit within the Matrix event limit after sidecar preparation"
_OVERSIZED_NONTERMINAL_STREAMING_EDIT_MIN_INTERVAL_SECONDS = 5.0
_OVERSIZED_NONTERMINAL_STREAMING_EDIT_BYTES_PER_SECOND = 4096
_oversized_nonterminal_streaming_edit_next_allowed_at: dict[tuple[str, str], float] = {}


class MatrixEventTooLargeError(ValueError):
    """The complete Matrix event cannot fit even after sidecar preparation."""


class MatrixSidecarUploadError(RuntimeError):
    """A local or transient failure prevented preparing a durable sidecar."""

    def __init__(self) -> None:
        super().__init__("Failed to upload Matrix message sidecar")


def _is_mindroom_passthrough_key(key: str, excluded_keys: frozenset[str]) -> bool:
    return key.startswith("io.mindroom.") and key not in excluded_keys


def _is_passthrough_preview_key(key: object) -> bool:
    """Return whether one source key should stay on the preview event."""
    if not isinstance(key, str):
        return False

    return key in _PASSTHROUGH_CONTENT_KEYS or _is_mindroom_passthrough_key(key, _SIDECAR_ONLY_MINDROOM_KEYS)


def _is_passthrough_edit_wrapper_key(key: object) -> bool:
    """Return whether one source key should be mirrored onto the edit wrapper."""
    return isinstance(key, str) and (
        key in PROVENANCE_CONTENT_KEYS or _is_mindroom_passthrough_key(key, _EDIT_WRAPPER_EXCLUDED_KEYS)
    )


def _copy_preview_metadata(source_content: dict[str, Any], target_content: dict[str, Any]) -> None:
    """Copy metadata keys that should survive the large-message preview event."""
    target_content.update({key: value for key, value in source_content.items() if _is_passthrough_preview_key(key)})


def _copy_edit_wrapper_metadata(source_content: dict[str, Any], target_content: dict[str, Any]) -> None:
    """Mirror edit metadata onto the outer replacement event for client access."""
    target_content.update(
        {key: value for key, value in source_content.items() if _is_passthrough_edit_wrapper_key(key)},
    )


def _copy_file_edit_fallback_fields(source_content: dict[str, Any], target_content: dict[str, Any]) -> None:
    """Keep the outer fallback independently valid when an edit replaces a file."""
    target_content.update({key: source_content[key] for key in _FILE_FALLBACK_KEYS if key in source_content})


def _wrap_large_edit(
    content: dict[str, Any],
    source_content: dict[str, Any],
    replacement_content: dict[str, Any],
) -> dict[str, Any]:
    """Build a compact edit wrapper whose fallback is valid on its own."""
    source_msgtype = source_content.get("msgtype", "m.text")
    wrapper_msgtype = (
        replacement_content.get("msgtype", source_msgtype) if source_msgtype == "m.file" else source_msgtype
    )
    wrapper = {
        "msgtype": wrapper_msgtype,
        "body": f"* {replacement_content['body']}",
        "m.new_content": replacement_content,
        "m.relates_to": content.get("m.relates_to", {}),
    }
    if source_msgtype == "m.file":
        _copy_file_edit_fallback_fields(replacement_content, wrapper)
    _copy_edit_wrapper_metadata(source_content, wrapper)
    return wrapper


def _add_sidecar_metadata(
    target_content: dict[str, Any],
    *,
    room_encrypted: bool,
    mxc_uri: str | None,
    file_info: dict[str, Any] | None,
    original_size: int,
) -> None:
    if mxc_uri is None or file_info is None:
        return

    if room_encrypted:
        target_content["file"] = file_info
    else:
        target_content["url"] = mxc_uri

    target_content["io.mindroom.long_text"] = {
        "version": 2,
        "encoding": "matrix_event_content_json",
        "original_event_size": original_size,
        "preview_size": len(target_content["body"]),
        "is_complete_content": True,
    }


def calculate_event_size(content: dict[str, Any]) -> int:
    """Calculate the approximate size of a Matrix event.

    Args:
        content: The message content dictionary

    Returns:
        Approximate size in bytes including JSON overhead

    """
    # Convert to canonical JSON (sorted keys, no spaces)
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
    # Add ~2KB overhead for event metadata, signatures, etc.
    return len(canonical.encode("utf-8")) + 2000


def _calculate_delivery_event_size(
    content: dict[str, Any],
    *,
    room_id: str,
    room_encrypted: bool,
    device_id: str | None,
    message_type: str = "m.room.message",
) -> int:
    """Estimate the complete event size after nio's optional Megolm wrapping.

    The custom client copies a small recovery-metadata allowlist onto the
    encrypted envelope after Megolm encryption. Those outer fields are wire
    bytes too. Real encryption and this estimate therefore share
    ``encryption_visible_metadata``; letting the contracts drift would make a
    boundary payload fail identically on every replay.
    """
    if not room_encrypted:
        return calculate_event_size(content)

    plaintext = nio.Api.to_json(
        {
            "content": content,
            "type": message_type,
            "room_id": room_id,
        },
    )
    plaintext_bytes = len(plaintext.encode("utf-8"))
    padded_bytes = ((plaintext_bytes // _MEGOLM_AES_BLOCK_BYTES) + 1) * _MEGOLM_AES_BLOCK_BYTES
    ciphertext_length_varint_bytes = max(1, (padded_bytes.bit_length() + 6) // 7)
    signed_message_bytes = (
        padded_bytes
        + 1  # Megolm version byte.
        + 1  # Message-index protobuf tag.
        + _MEGOLM_MAX_MESSAGE_INDEX_VARINT_BYTES
        + 1  # Ciphertext protobuf tag.
        + ciphertext_length_varint_bytes
        + 8  # HMAC-SHA-256 truncated MAC.
        + 64  # Ed25519 signature.
    )
    ciphertext_bytes = ((signed_message_bytes + 2) // 3) * 4
    estimated_content: dict[str, Any] = {
        "algorithm": "m.megolm.v1.aes-sha2",
        "sender_key": "s" * _MEGOLM_BASE64_KEY_LENGTH,
        "ciphertext": "c" * ciphertext_bytes,
        "session_id": "i" * _MEGOLM_BASE64_KEY_LENGTH,
        "device_id": device_id,
    }
    relation = content.get("m.relates_to")
    if isinstance(relation, dict):
        estimated_content["m.relates_to"] = relation
    estimated_content.update(encryption_visible_metadata(content))
    return calculate_event_size(estimated_content)


def _delivery_event_size_calculator(
    client: nio.AsyncClient,
    *,
    room_id: str,
    room_encrypted: bool,
    message_type: str = "m.room.message",
) -> Callable[[dict[str, Any]], int]:
    """Bind the currently observed delivery fields for size estimation."""
    device_id: str | None = None
    if room_encrypted:
        olm = client.olm
        raw_device_id = olm.device_id if olm is not None else client.device_id
        device_id = raw_device_id if isinstance(raw_device_id, str) else None

    def calculate(candidate: dict[str, Any]) -> int:
        return _calculate_delivery_event_size(
            candidate,
            room_id=room_id,
            room_encrypted=room_encrypted,
            device_id=device_id,
            message_type=message_type,
        )

    return calculate


def fits_one_event(
    client: nio.AsyncClient,
    room_id: str,
    content: dict[str, Any],
    *,
    room_encrypted: bool,
    message_type: str = "m.room.message",
) -> bool:
    """Return whether a message goes out as it is: within the limit of its kind, and one event once it is encrypted.

    An event without text, such as a hidden route, has nothing a sidecar could carry: only the event limit binds it.
    """
    is_edit = is_edit_message(content)
    source_content = content["m.new_content"] if is_edit and "m.new_content" in content else content
    size_limit = EDIT_MESSAGE_SIZE_LIMIT if is_edit else _NORMAL_MESSAGE_LIMIT
    delivery_size = _delivery_event_size_calculator(
        client,
        room_id=room_id,
        room_encrypted=room_encrypted,
        message_type=message_type,
    )
    if "body" in source_content and calculate_event_size(content) > size_limit:
        return False
    return delivery_size(content) <= _MATRIX_EVENT_HARD_LIMIT


def fit_silent_run_content(
    content: dict[str, Any],
    *,
    fits_wire: Callable[[dict[str, Any]], bool] | None = None,
) -> dict[str, Any]:
    """Keep one audit under both budgets, preferring call identities to optional detail."""

    def fits(candidate: dict[str, Any]) -> bool:
        size = len(nio.Api.to_json(candidate).encode())
        return size <= 48 * 1024 and (fits_wire is None or fits_wire(candidate))

    if fits(content):
        return content
    fitted = deepcopy(content)
    metadata = fitted[SILENT_SCHEDULE_RUN_CONTENT_KEY]
    metadata["content_truncated"] = True
    trace = fitted.get(TOOL_TRACE_CONTENT_KEY, {})
    for field_name in ("result_preview", "args_preview"):
        _trim_audit_trace_field(trace, field_name)
        if fits(fitted):
            return fitted

    metadata.pop("prompt_preview", None)
    if "description" in metadata:
        metadata["description"] = metadata["description"][:40]
    if fits(fitted):
        return fitted
    _trim_audit_trace_field(trace, "tool_call_id")
    if not fits(fitted):
        _limit_audit_trace(fitted, fits)
    return fitted


def _trim_audit_trace_field(trace: dict[str, Any], field_name: str) -> None:
    """Remove optional detail without discarding the calls it describes."""
    for entry in trace.get("events", ()):
        if field_name in entry:
            del entry[field_name]
            entry["truncated"] = trace["content_truncated"] = True


def _limit_audit_trace(content: dict[str, Any], fits: Callable[[dict[str, Any]], bool]) -> None:
    """Keep the longest ordered prefix that still fits, or keep only the run metadata."""
    metadata = content[SILENT_SCHEDULE_RUN_CONTENT_KEY]
    metadata["truncated"] = True
    trace = content.get(TOOL_TRACE_CONTENT_KEY, {})
    trace["content_truncated"] = True
    events = trace.get("events", [])
    low, high = 0, len(events)
    while low < high:
        keep = (low + high + 1) // 2
        trace["events"] = events[:keep]
        if fits(content):
            low = keep
        else:
            high = keep - 1
    if low:
        trace["events"] = events[:low]
        return
    content.pop(TOOL_TRACE_CONTENT_KEY, None)
    if not fits(content):
        metadata.pop("description", None)
        if isinstance(ai_run := content.get(AI_RUN_METADATA_KEY), dict):
            content[AI_RUN_METADATA_KEY] = {key: ai_run[key] for key in ("version", "status") if key in ai_run}


def is_edit_message(content: dict[str, Any]) -> bool:
    """Check if this is an edit message."""
    return "m.new_content" in content or (
        "m.relates_to" in content and content.get("m.relates_to", {}).get("rel_type") == "m.replace"
    )


def _is_nonterminal_stream_content(content: dict[str, Any]) -> bool:
    """Return whether content is an in-progress streaming payload."""
    status = content.get(STREAM_STATUS_KEY)
    return isinstance(status, str) and status in NONTERMINAL_STREAM_STATUSES


def _prune_expired_oversized_nonterminal_streaming_edit_rate_limits(now: float) -> None:
    expired_keys = [
        key
        for key, next_allowed_at in _oversized_nonterminal_streaming_edit_next_allowed_at.items()
        if now >= next_allowed_at
    ]
    for key in expired_keys:
        _oversized_nonterminal_streaming_edit_next_allowed_at.pop(key, None)


def should_send_oversized_nonterminal_streaming_edit(
    *,
    room_id: str,
    original_event_id: str,
    edit_content: dict[str, Any],
) -> bool:
    """Return whether one oversized non-terminal streaming edit may be sent now, at a size-proportional cadence."""
    if not original_event_id or not is_edit_message(edit_content):
        return True

    source_content = edit_content.get("m.new_content")
    if not isinstance(source_content, dict) or not _is_nonterminal_stream_content(source_content):
        return True

    has_reasoning = REASONING_CONTENT_KEY in source_content
    measured_content = edit_content
    if has_reasoning:
        # Delivery cuts reasoning to fit an edit that is ordinary without it.
        measured_content = {key: value for key, value in edit_content.items() if key != REASONING_CONTENT_KEY}
        measured_content["m.new_content"] = {
            key: value for key, value in source_content.items() if key != REASONING_CONTENT_KEY
        }
    event_size = calculate_event_size(measured_content)
    if event_size <= EDIT_MESSAGE_SIZE_LIMIT:
        return True

    key = (room_id, original_event_id)
    now = monotonic()
    _prune_expired_oversized_nonterminal_streaming_edit_rate_limits(now)
    if key in _oversized_nonterminal_streaming_edit_next_allowed_at:
        return False

    if has_reasoning:
        reasoning = source_content[REASONING_CONTENT_KEY]
        text = reasoning.get("text") if isinstance(reasoning, dict) else None
        if isinstance(text, str) and len(text) > _PROGRESS_SIDECAR_REASONING_CHARACTERS:
            # Sized as fit_reasoning_to_ordinary_event sends it: the text cut, and the segments it no longer reaches.
            kept = text[:_PROGRESS_SIDECAR_REASONING_CHARACTERS]
            reasoning = {**reasoning, "text": f"{kept}…"}
            segments = reasoning.get("segments")
            if isinstance(segments, list):
                end = utf16_length(kept)
                reasoning["segments"] = [segment for segment in segments if segment["start"] < end]
        measured_content["m.new_content"][REASONING_CONTENT_KEY] = reasoning
        event_size = calculate_event_size(measured_content)

    # Each allowed oversized edit uploads a fresh full-content sidecar, so the
    # wait grows with its size and bounds the average upload rate per stream.
    min_interval = max(
        _OVERSIZED_NONTERMINAL_STREAMING_EDIT_MIN_INTERVAL_SECONDS,
        event_size / _OVERSIZED_NONTERMINAL_STREAMING_EDIT_BYTES_PER_SECOND,
    )
    _oversized_nonterminal_streaming_edit_next_allowed_at[key] = now + min_interval
    return True


def _build_nonterminal_streaming_edit_preview(
    content: dict[str, Any],
    source_content: dict[str, Any],
    preview_text: str,
    *,
    room_encrypted: bool,
    inline_media_source: Mapping[str, Any] | None = None,
    mxc_uri: str | None,
    file_info: dict[str, Any] | None,
    original_size: int,
    calculate_event_size: Callable[[dict[str, Any]], int],
) -> dict[str, Any] | None:
    """Build an in-progress rich edit preview with a fresh full-content sidecar."""
    preview_limit = _NONTERMINAL_STREAM_PREVIEW_BYTES
    while True:
        preview = _create_preview(
            preview_text,
            preview_limit,
            continuation_indicator=_STREAMING_PREVIEW_TRUNCATION_INDICATOR,
        )
        formatted_preview = markdown_to_html(preview)
        preview_content: dict[str, Any] = {
            "msgtype": source_content.get("msgtype", "m.text"),
            "body": preview,
            "format": "org.matrix.custom.html",
            "formatted_body": formatted_preview,
        }
        _copy_preview_metadata(source_content, preview_content)
        _add_sidecar_metadata(
            preview_content,
            room_encrypted=room_encrypted,
            mxc_uri=mxc_uri,
            file_info=file_info,
            original_size=original_size,
        )
        copy_referenced_inline_media(inline_media_source, preview_content)
        modified_content: dict[str, Any] = {
            "msgtype": source_content.get("msgtype", "m.text"),
            "body": f"* {preview}",
            "format": "org.matrix.custom.html",
            "formatted_body": formatted_preview,
            "m.new_content": preview_content,
            "m.relates_to": content.get("m.relates_to", {}),
        }
        _copy_edit_wrapper_metadata(source_content, modified_content)
        if calculate_event_size(modified_content) <= _MATRIX_EVENT_HARD_LIMIT:
            return modified_content
        if preview_limit == 0:
            break
        preview_limit = max(0, preview_limit // 2)
    return None


def _set_preview_text(preview_content: dict[str, Any], text: str, full_text: str) -> None:
    """Show *text* in one preview, keeping its HTML and sidecar size in step.

    A preview that holds the whole text keeps the reply's own HTML, mention
    pills included; a truncated one renders the text it shows.
    """
    preview_content["body"] = text
    if "formatted_body" in preview_content and text != full_text:
        preview_content["formatted_body"] = markdown_to_html(text)
    sidecar_metadata = preview_content.get("io.mindroom.long_text")
    if isinstance(sidecar_metadata, dict):
        preview_content["io.mindroom.long_text"] = {**sidecar_metadata, "preview_size": len(text)}


def _build_terminal_edit_preview(
    content: dict[str, Any],
    source_content: dict[str, Any],
    preview_content: dict[str, Any],
    preview_text: str,
    *,
    continuation_indicator: str,
    calculate_event_size: Callable[[dict[str, Any]], int],
    inline_media_source: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit a terminal edit after all replacement and wrapper metadata is present."""

    def build_event(inner_content: dict[str, Any], outer_limit: int) -> dict[str, Any]:
        outer_body = (
            f"* {_create_preview(preview_text, outer_limit, continuation_indicator=continuation_indicator)}"
            if outer_limit > 0
            else ""
        )
        modified_content = _wrap_large_edit(content, source_content, inner_content)
        modified_content["body"] = outer_body
        return modified_content

    fitted_inner = _fit_preview(
        preview_content,
        preview_text,
        continuation_indicator=continuation_indicator,
        calculate_event_size=lambda inner_content: calculate_event_size(build_event(inner_content, 0)),
        inline_media_source=inline_media_source,
    )
    outer_limit = _largest_fitting_limit(
        len(fitted_inner["body"].encode("utf-8")),
        lambda candidate_limit: (
            calculate_event_size(build_event(fitted_inner, candidate_limit)) <= _MATRIX_EVENT_HARD_LIMIT
        ),
    )
    return build_event(fitted_inner, outer_limit)


def _fit_preview(
    preview_content: dict[str, Any],
    preview_text: str,
    *,
    continuation_indicator: str,
    calculate_event_size: Callable[[dict[str, Any]], int],
    inline_media_source: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the preview whose event fits, shrinking its text in proportion to the overshoot.

    Each candidate with HTML renders Markdown, which takes tens of milliseconds
    on the event loop for a long preview, so this takes one to three renders
    where a bisection takes about twenty, for a preview somewhat shorter than
    the largest that fits.
    """

    def build(limit: int) -> dict[str, Any]:
        preview = dict(preview_content)
        text = _create_preview(preview_text, limit, continuation_indicator=continuation_indicator) if limit > 0 else ""
        _set_preview_text(preview, text, preview_text)
        copy_referenced_inline_media(inline_media_source, preview)
        return preview

    limit = len(preview_content["body"].encode("utf-8"))
    preview = build(limit)
    used = calculate_event_size(preview)
    if used <= _MATRIX_EVENT_HARD_LIMIT:
        return preview
    overhead = calculate_event_size(build(0))
    if overhead > _MATRIX_EVENT_HARD_LIMIT:
        raise MatrixEventTooLargeError(_UNREPRESENTABLE_MESSAGE_ERROR)
    budget = _MATRIX_EVENT_HARD_LIMIT - overhead
    while used > _MATRIX_EVENT_HARD_LIMIT:
        limit = int(limit * budget / (used - overhead) * _PREVIEW_SHRINK_MARGIN)
        preview = build(limit)
        used = calculate_event_size(preview)
    return preview


def _largest_fitting_limit(maximum: int, fits: Callable[[int], bool]) -> int:
    """Return the greatest monotonic byte limit accepted by ``fits``."""
    lower = 0
    upper = maximum
    while lower < upper:
        candidate = (lower + upper + 1) // 2
        if fits(candidate):
            lower = candidate
        else:
            upper = candidate - 1
    return lower


def _ensure_event_fits(
    content: dict[str, Any],
    *,
    room_id: str,
    calculate_event_size: Callable[[dict[str, Any]], int],
) -> None:
    """Reject any prepared payload that still exceeds the Matrix event limit."""
    final_size = calculate_event_size(content)
    if final_size <= _MATRIX_EVENT_HARD_LIMIT:
        return
    logger.error(
        "large_message_cannot_fit_event_limit",
        room_id=room_id,
        final_size_bytes=final_size,
        size_limit_bytes=_MATRIX_EVENT_HARD_LIMIT,
    )
    raise MatrixEventTooLargeError(_UNREPRESENTABLE_MESSAGE_ERROR)


_CONTINUATION_INDICATOR = "\n\n[Message continues in attached file]"
_STREAMING_PREVIEW_TRUNCATION_INDICATOR = "\n\n[Streaming preview truncated]"
_SIDECAR_UPLOAD_FALLBACK_INDICATOR = "\n\n[Message truncated because the attachment upload failed.]"


def _create_preview(
    text: str,
    max_bytes: int,
    *,
    continuation_indicator: str = _CONTINUATION_INDICATOR,
) -> str:
    """Create a preview that fits within byte limit.

    Args:
        text: The full text to preview
        max_bytes: Maximum size in bytes for the preview
        continuation_indicator: Marker appended when the preview truncates text

    Returns:
        Preview text that fits within the byte limit

    """
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text

    indicator_bytes = len(continuation_indicator.encode("utf-8"))
    target_bytes = max_bytes - indicator_bytes
    if target_bytes <= 0:
        return continuation_indicator.lstrip()

    return encoded[:target_bytes].decode("utf-8", errors="ignore") + continuation_indicator


def _sidecar_upload_has_common_metadata(file_info: dict[str, Any]) -> bool:
    size = file_info.get("size")
    mimetype = file_info.get("mimetype")
    return (
        isinstance(size, int)
        and not isinstance(size, bool)
        and size >= 0
        and isinstance(mimetype, str)
        and mimetype != ""
    )


def _sidecar_upload_has_encrypted_metadata(mxc_uri: str, file_info: dict[str, Any]) -> bool:
    file_url = file_info.get("url")
    key = file_info.get("key")
    iv = file_info.get("iv")
    hashes = file_info.get("hashes")
    sha256 = hashes.get("sha256") if isinstance(hashes, dict) else None
    version = file_info.get("v")
    return (
        file_url == mxc_uri
        and isinstance(key, dict)
        and bool(key)
        and isinstance(iv, str)
        and iv != ""
        and isinstance(sha256, str)
        and sha256 != ""
        and version == "v2"
    )


def sidecar_upload_is_usable(
    mxc_uri: str | None,
    file_info: dict[str, Any] | None,
    *,
    room_encrypted: bool,
) -> bool:
    """Return whether one uploaded sidecar carries the metadata clients need to fetch it."""
    if not isinstance(mxc_uri, str) or not mxc_uri or not isinstance(file_info, dict):
        return False

    if not _sidecar_upload_has_common_metadata(file_info):
        return False

    return not room_encrypted or _sidecar_upload_has_encrypted_metadata(mxc_uri, file_info)


def content_fits_normal_event(content: dict[str, Any]) -> bool:
    """Return whether one content payload fits a normal Matrix event send."""
    return calculate_event_size(content) <= _NORMAL_MESSAGE_LIMIT


def fit_reasoning_to_ordinary_event(
    client: nio.AsyncClient,
    room_id: str,
    content: dict[str, Any],
    *,
    room_encrypted: bool,
    size_limit: int | None = None,
) -> dict[str, Any]:
    """Keep a reply's reasoning from pushing an ordinary-size reply into a sidecar or segments.

    An edit carries reasoning only in ``m.new_content``, since clients that read the fallback do not show it, and the
    reasoning text is cut to the space the answer leaves. An answer too large on its own keeps its reasoning whole,
    for the sidecar that carries the full content. ``size_limit`` replaces the sidecar threshold with the size at which
    the split strategy segments a reply.
    """
    new_content = content.get("m.new_content")
    holder: dict[str, Any] = new_content if isinstance(new_content, dict) else content
    reasoning = holder.get(REASONING_CONTENT_KEY) or content.get(REASONING_CONTENT_KEY)
    if not isinstance(reasoning, dict) or not isinstance(reasoning.get("text"), str):
        return content
    limit = size_limit or (EDIT_MESSAGE_SIZE_LIMIT if is_edit_message(content) else _NORMAL_MESSAGE_LIMIT)
    delivery_size = _delivery_event_size_calculator(client, room_id=room_id, room_encrypted=room_encrypted)

    def fits(candidate: dict[str, Any]) -> bool:
        return calculate_event_size(candidate) <= limit and delivery_size(candidate) <= _MATRIX_EVENT_HARD_LIMIT

    base = {key: value for key, value in content.items() if key != REASONING_CONTENT_KEY}
    if isinstance(new_content, dict):
        base["m.new_content"] = {key: value for key, value in new_content.items() if key != REASONING_CONTENT_KEY}

    def with_text(kept_text: str, marker: str = "") -> dict[str, Any]:
        fitted = dict(base)
        target = dict(fitted["m.new_content"]) if isinstance(new_content, dict) else fitted
        target[REASONING_CONTENT_KEY] = {**reasoning, "text": kept_text + marker}
        segments = reasoning.get("segments")
        if isinstance(segments, list):
            end = utf16_length(kept_text)
            target[REASONING_CONTENT_KEY]["segments"] = [segment for segment in segments if segment["start"] < end]
        if isinstance(new_content, dict):
            fitted["m.new_content"] = target
        return fitted

    full_text = reasoning["text"]
    if not fits(base):
        # A progress edit that goes out as a sidecar keeps a bounded part of the reasoning, so each one stays within
        # its upload budget; the terminal update keeps all of it.
        if not _is_nonterminal_stream_content(holder):
            return content
        bounded = len(full_text) > _PROGRESS_SIDECAR_REASONING_CHARACTERS
        return with_text(full_text[:_PROGRESS_SIDECAR_REASONING_CHARACTERS], "…" if bounded else "")
    if fits(with_text(full_text)):
        return with_text(full_text)
    kept = _largest_fitting_limit(len(full_text), lambda length: fits(with_text(full_text[:length], "…")))
    return with_text(full_text[:kept], "…") if kept else base


async def upload_json_sidecar(
    client: nio.AsyncClient,
    room_id: str,
    payload: dict[str, Any],
    *,
    room_encrypted: bool,
    durable: bool = False,
    raise_on_failure: bool = False,
) -> tuple[str | None, dict[str, Any] | None]:
    """Upload one JSON payload as an MXC sidecar and return ``(mxc_uri, file_info)``.

    ``room_encrypted`` is the authoritative room encryption state and decides whether the upload is encrypted.
    ``durable`` waits out transient homeserver failures. ``raise_on_failure`` makes upload exceptions and
    retryable refusals raise ``MatrixSidecarUploadError``. Without ``durable``, it also disables nio retries.
    """
    text_bytes = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    try:
        prepared = prepare_media_upload(
            text_bytes,
            filename="message-content.json",
            mimetype="application/json",
            encrypt=room_encrypted,
        )
        file_info = prepared.encrypted_file_content(url="") or prepared.info()
    except Exception:
        logger.exception("Failed to encrypt attachment")
        return None, None

    # nio's inner retry loop would delay unrelated rooms in an outbox recovery pass.
    scope = single_attempt_transport() if raise_on_failure and not durable else nullcontext()
    try:
        with scope:
            upload_result, _encryption_dict = await upload_media_bytes(
                client,
                prepared.data,
                content_type=prepared.content_type,
                filename=prepared.filename,
                durable=durable,
                room_id=room_id,
            )
    except Exception as error:
        recovering_outage = (
            raise_on_failure and not durable and isinstance(error, (ClientConnectionError, TimeoutError))
        )
        log = logger.warning if recovering_outage or transport_closed_for_shutdown(client) else logger.exception
        log("Failed to upload text")
        if raise_on_failure:
            raise MatrixSidecarUploadError from error
        return None, None

    if not isinstance(upload_result, nio.UploadResponse):
        retryable = is_retryable_upload_error(upload_result)
        log = logger.warning if retryable else logger.error
        log(
            "large_message_sidecar_upload_failed",
            room_id=room_id,
            error=str(upload_result),
            http_status=upload_http_status(upload_result),
        )
        if raise_on_failure and retryable:
            raise MatrixSidecarUploadError
        return None, None

    mxc_uri = upload_content_uri(upload_result)
    if mxc_uri is None:
        logger.error("Upload response missing content_uri")
        return None, None
    file_info["url"] = mxc_uri
    return mxc_uri, file_info


def _text_preview_base(source_content: dict[str, Any], body: str) -> dict[str, Any]:
    """Build the text and metadata shared by minimum envelopes and fallback previews."""
    preview: dict[str, Any] = {
        "msgtype": "m.notice" if source_content.get("msgtype") == "m.notice" else "m.text",
        "body": body,
    }
    _copy_preview_metadata(source_content, preview)
    return preview


def _ensure_minimum_preview_can_fit(
    content: dict[str, Any],
    source_content: dict[str, Any],
    *,
    is_edit: bool,
    room_id: str,
    calculate_event_size: Callable[[dict[str, Any]], int],
) -> None:
    """Reject fixed metadata that cannot fit even with an empty text preview.

    This is deliberately a lower-bound check before any sidecar upload. If the
    smallest possible fallback cannot fit, uploading cannot make the event
    deliverable and would only leave an unreferenced attachment behind.
    """
    if "body" not in source_content:
        msg = f"Matrix event without text exceeds the event size limit in room {room_id}"
        raise MatrixEventTooLargeError(msg)
    minimum_preview = _text_preview_base(source_content, "")

    if is_edit:
        minimum_event = _wrap_large_edit(content, source_content, minimum_preview)
        minimum_event["body"] = ""
    else:
        minimum_event = minimum_preview
        if "m.relates_to" in content:
            minimum_event["m.relates_to"] = content["m.relates_to"]

    _ensure_event_fits(
        minimum_event,
        room_id=room_id,
        calculate_event_size=calculate_event_size,
    )


def _fit_large_message_preview(
    content: dict[str, Any],
    source_content: dict[str, Any],
    preview_content: dict[str, Any],
    preview_text: str,
    *,
    is_edit: bool,
    room_encrypted: bool,
    continuation_indicator: str,
    calculate_event_size: Callable[[dict[str, Any]], int],
) -> dict[str, Any]:
    """Attach relations and fit one regular or replacement preview."""
    if "m.relates_to" in content:
        preview_content["m.relates_to"] = content["m.relates_to"]
    inline_media_source = source_content if room_encrypted else None

    if is_edit and "m.new_content" in content:
        return _build_terminal_edit_preview(
            content,
            source_content,
            preview_content,
            preview_text,
            continuation_indicator=continuation_indicator,
            calculate_event_size=calculate_event_size,
            inline_media_source=inline_media_source,
        )
    return _fit_preview(
        preview_content,
        preview_text,
        continuation_indicator=continuation_indicator,
        calculate_event_size=calculate_event_size,
        inline_media_source=inline_media_source,
    )


def _fit_large_message_text_fallback(
    content: dict[str, Any],
    source_content: dict[str, Any],
    fallback_source: dict[str, Any],
    fallback_text: str,
    size_limit: int,
    *,
    is_edit: bool,
    room_encrypted: bool,
    calculate_event_size: Callable[[dict[str, Any]], int],
) -> dict[str, Any]:
    """Prefer a complete answer to a truncated one; keep HTML when completeness is equal."""

    def fit(formatted_body: str | None, *, truncate_to_preview_limit: bool) -> dict[str, Any]:
        body = fallback_text
        if truncate_to_preview_limit:
            body = _create_preview(
                fallback_text,
                max(0, size_limit - _LARGE_MESSAGE_PREVIEW_OVERHEAD_BYTES),
                continuation_indicator=_SIDECAR_UPLOAD_FALLBACK_INDICATOR,
            )
        preview = _text_preview_base(source_content, body)
        if formatted_body is not None:
            preview.update(format="org.matrix.custom.html", formatted_body=formatted_body)
        return _fit_large_message_preview(
            content,
            source_content,
            preview,
            fallback_text,
            is_edit=is_edit,
            room_encrypted=room_encrypted,
            continuation_indicator=_SIDECAR_UPLOAD_FALLBACK_INDICATOR,
            calculate_event_size=calculate_event_size,
        )

    def is_complete(fitted: dict[str, Any]) -> bool:
        visible = fitted["m.new_content"] if is_edit and "m.new_content" in fitted else fitted
        return visible["body"] == fallback_text

    formatted_body = fallback_source.get("formatted_body")
    if not isinstance(formatted_body, str):
        plain = fit(None, truncate_to_preview_limit=False)
        return plain if is_complete(plain) else fit(None, truncate_to_preview_limit=True)
    try:
        rich = fit(formatted_body, truncate_to_preview_limit=False)
    except MatrixEventTooLargeError:
        return fit(None, truncate_to_preview_limit=True)
    if is_complete(rich):
        return rich
    plain = fit(None, truncate_to_preview_limit=False)
    return plain if is_complete(plain) else rich


_FINISHED_AI_RUN_STATUSES = frozenset({"completed", "cached"})
_FINISHED_STREAM_STATUSES = frozenset({"complete", "completed", "done"})
_INVISIBLE_PREVIEW_CHARS_RE = re.compile(r"[\u200b-\u200d\u2060\ufeff\ufe0f⏳]")
_THEMATIC_BREAK_LINE_RE = re.compile(r"^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$")
_HTML_MEDIA_TAG_RE = re.compile(r"<(?:img|video|audio)(?=[\s/>])", re.IGNORECASE)
_HTML_TAG_STRIP_RE = re.compile(r"<[^>]*>")
_FOOTNOTE_HREF_RE = re.compile(r"""(?<=\s)href\s*=\s*(["'])#(fn[^"'\s>]*)\1""", re.IGNORECASE)
_FOOTNOTE_ID_RE = re.compile(r"""(?<=\s)id\s*=\s*(["'])(fn[^"'\s>]*)\1""", re.IGNORECASE)


def _nonneg_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _is_finished_agent_reply(content: dict[str, Any], source_content: dict[str, Any]) -> bool:
    """Return whether a reply carries terminal finished run and stream status metadata."""
    ai_run = source_content.get(AI_RUN_METADATA_KEY)
    ai_run = content.get(AI_RUN_METADATA_KEY) if ai_run is None else ai_run
    run_status = ai_run.get("status") if isinstance(ai_run, dict) else None
    if not isinstance(run_status, str) or run_status.strip().lower() not in _FINISHED_AI_RUN_STATUSES:
        return False
    stream_status = source_content.get(STREAM_STATUS_KEY)
    stream_status = content.get(STREAM_STATUS_KEY) if stream_status is None else stream_status
    if stream_status is None:
        return True
    if isinstance(stream_status, dict):
        raw_status = stream_status.get("status")
        stream_status = raw_status if raw_status is not None else stream_status.get("state")
    return isinstance(stream_status, str) and stream_status.strip().lower() in _FINISHED_STREAM_STATUSES


def _has_visible_preview_text(text: str) -> bool:
    return any(
        (cleaned := _INVISIBLE_PREVIEW_CHARS_RE.sub("", line).strip())
        and _THEMATIC_BREAK_LINE_RE.fullmatch(cleaned) is None
        for line in text.splitlines()
    )


def _has_visible_preview_html(fragment: str) -> bool:
    return _HTML_MEDIA_TAG_RE.search(fragment) is not None or bool(
        _INVISIBLE_PREVIEW_CHARS_RE.sub("", html_unescape(_HTML_TAG_STRIP_RE.sub("", fragment))).strip(),
    )


def _has_cross_half_footnotes(head_html: str, answer_html: str) -> bool:
    if "#fn" not in head_html.lower() and "#fn" not in answer_html.lower():
        return False
    head_hrefs = {match.group(2) for match in _FOOTNOTE_HREF_RE.finditer(head_html)}
    head_ids = {match.group(2) for match in _FOOTNOTE_ID_RE.finditer(head_html)}
    answer_hrefs = {match.group(2) for match in _FOOTNOTE_HREF_RE.finditer(answer_html)}
    answer_ids = {match.group(2) for match in _FOOTNOTE_ID_RE.finditer(answer_html)}
    return bool((head_hrefs & (answer_ids - head_ids)) or (answer_hrefs & (head_ids - answer_ids)))


def _last_placed_tool_position(events: list[object], *, require_html: bool) -> tuple[int, int] | None:
    cut_line = cut_at = 0
    for event in events:
        if not isinstance(event, dict):
            continue
        body_line, at = _nonneg_int(event.get("body_line")), _nonneg_int(event.get("at"))
        if require_html and (body_line is None) != (at is None):
            return None
        if body_line is not None:
            cut_line = max(cut_line, body_line)
        if at is not None:
            cut_at = max(cut_at, at)
    return (cut_line, cut_at) if cut_line > 0 else None


def _extract_finished_answer_preview(
    preview_source: dict[str, Any],
    preview_text: str,
) -> dict[str, Any] | None:
    """Slice a finished v3 agent reply down to the post-tool-call answer when safe and non-empty."""
    trace = preview_source.get(TOOL_TRACE_CONTENT_KEY)
    events = trace.get("events") if isinstance(trace, dict) else None
    if (
        not isinstance(trace, dict)
        or trace.get("version") != 3
        or trace.get("placeholder_body")
        or not isinstance(events, list)
    ):
        return None
    formatted_body = preview_source.get("formatted_body")
    cut = _last_placed_tool_position(events, require_html=isinstance(formatted_body, str))
    full_body = preview_text.split("\n")
    if cut is None or cut[0] >= len(full_body):
        return None
    cut_line, cut_at = cut
    answer_body = "\n".join(full_body[cut_line:]).lstrip("\n")
    if not _has_visible_preview_text(answer_body):
        return None
    updated_source = {**preview_source, "body": answer_body}
    if isinstance(formatted_body, str):
        spans = html_block_spans(formatted_body)
        if not 0 < cut_at < len(spans):
            return None
        head_html, answer_html = formatted_body[: spans[cut_at][0]], formatted_body[spans[cut_at][0] :]
        if _has_cross_half_footnotes(head_html, answer_html) or not _has_visible_preview_html(answer_html):
            return None
        updated_source["formatted_body"] = answer_html
    return updated_source


def _large_message_preview(
    client: nio.AsyncClient,
    content: dict[str, Any],
    source_content: dict[str, Any],
    *,
    is_edit: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the preview and fallback layers.

    An agent's preview shows its text without its tool markers, as its events that fit are sent. A reply of calls
    alone then shows a placeholder for the calls its sidecar holds. Without a sidecar nothing sent names them, so
    the text sent in its place keeps their markers. Terminal finished agent replies with pre-tool work start their
    sidecar-backed preview at the post-tool answer while keeping the full text for sidecarless fallbacks.
    """
    is_agent = has_agent_username(client.user_id)
    sent = tool_markers_out_of_text(content) if is_agent else content
    preview_source = sent["m.new_content"] if is_edit and "m.new_content" in sent else sent
    preview_text = preview_source.get("body", "")
    fallback_source = source_content if has_placeholder_body(preview_source) else preview_source
    if is_agent and isinstance(preview_text, str) and _is_finished_agent_reply(content, source_content):
        preview_source = _extract_finished_answer_preview(preview_source, preview_text) or preview_source
    return preview_source, fallback_source


async def prepare_large_message(
    client: nio.AsyncClient,
    room_id: str,
    content: dict[str, Any],
    *,
    room_encrypted: bool,
    prepare_for_encrypted_delivery: bool = False,
    sidecar_required: bool = False,
    wait_for_upload_outage: bool = True,
) -> dict[str, Any]:
    """Fit ordinary content and add thread origin only to the actual clear event, never to a sidecar."""
    ordinary = {key: value for key, value in content.items() if key != ORIGIN_KEY} if ORIGIN_KEY in content else content
    prepared = await _prepare_large_message(
        client,
        room_id,
        ordinary,
        room_encrypted=room_encrypted,
        prepare_for_encrypted_delivery=prepare_for_encrypted_delivery,
        sidecar_required=sidecar_required,
        wait_for_upload_outage=wait_for_upload_outage,
    )
    if room_encrypted or ordinary is content:
        return prepared
    envelope = content if prepared is ordinary else {**prepared, ORIGIN_KEY: content[ORIGIN_KEY]}
    return (
        envelope
        if fits_one_event(client, room_id, envelope, room_encrypted=prepare_for_encrypted_delivery)
        else prepared
    )


async def _prepare_large_message(
    client: nio.AsyncClient,
    room_id: str,
    content: dict[str, Any],
    *,
    room_encrypted: bool,
    prepare_for_encrypted_delivery: bool = False,
    sidecar_required: bool = False,
    wait_for_upload_outage: bool = True,
) -> dict[str, Any]:
    """Check if message is too large and prepare it if needed.

    This function:
    1. Checks the message size
    2. If too large, uploads full original event content JSON as MXC
    3. Replaces body with maximum-size preview
    4. Adds metadata for reconstruction/hydration

    Args:
        client: The Matrix client
        room_id: The room to send to
        content: The message content dictionary
        room_encrypted: Authoritative room encryption state from the delivery boundary
        prepare_for_encrypted_delivery: Encrypt sidecars and fit a durable payload for later encrypted delivery,
            waiting out a homeserver outage and raising ``MatrixSidecarUploadError`` on a local upload exception,
            rather than freezing a truncated text
        sidecar_required: Raise ``MatrixEventTooLargeError`` instead of falling back to a truncated text without
            the content's sidecar-only keys, for a message that must arrive whole or not at all
        wait_for_upload_outage: Wait out transient upload outages during live durable preparation. Recovery disables
            this to make one HTTP attempt, then leave the intent owed on a transient failure.

    Returns:
        The original content object when no preparation is needed, otherwise
        modified content with a preview and MXC reference. The identity
        guarantee lets the delivery boundary avoid a redundant state lookup
        when this coroutine completed without yielding.

    """
    encrypted_delivery_safe = room_encrypted or prepare_for_encrypted_delivery
    if fits_one_event(client, room_id, content, room_encrypted=encrypted_delivery_safe):
        return content
    is_edit = is_edit_message(content)
    size_limit = EDIT_MESSAGE_SIZE_LIMIT if is_edit else _NORMAL_MESSAGE_LIMIT
    calculate_delivery_event_size = _delivery_event_size_calculator(
        client,
        room_id=room_id,
        room_encrypted=encrypted_delivery_safe,
    )
    current_size = calculate_event_size(content)
    source_content = content["m.new_content"] if is_edit and "m.new_content" in content else content

    # The sidecar holds the message as it was built, tool markers in its text, as every reader takes it.
    preview_source, fallback_source = _large_message_preview(
        client,
        content,
        source_content,
        is_edit=is_edit,
    )
    preview_text, fallback_text = preview_source.get("body", ""), fallback_source.get("body", "")
    _ensure_minimum_preview_can_fit(
        content,
        source_content,
        is_edit=is_edit,
        room_id=room_id,
        calculate_event_size=calculate_delivery_event_size,
    )

    upload_sidecar = partial(
        upload_json_sidecar,
        client,
        room_id,
        content,
        room_encrypted=encrypted_delivery_safe,
        **(
            {"durable": wait_for_upload_outage, "raise_on_failure": True}
            if prepare_for_encrypted_delivery
            else {"durable": False}
        ),
    )

    if is_edit and _is_nonterminal_stream_content(source_content):
        logger.info(
            "large_streaming_edit_sidecar_upload_started",
            room_id=room_id,
            original_size_bytes=current_size,
        )
        mxc_uri, file_info = await upload_sidecar()
        if not sidecar_upload_is_usable(
            mxc_uri,
            file_info,
            room_encrypted=encrypted_delivery_safe,
        ):
            logger.warning(
                "large_message_sidecar_unavailable_using_inline_preview",
                room_id=room_id,
                original_size_bytes=current_size,
                is_edit=True,
                has_mxc_uri=bool(mxc_uri),
                has_file_info=bool(file_info),
            )
            mxc_uri = None
            file_info = None
        modified_content = _build_nonterminal_streaming_edit_preview(
            content,
            source_content,
            fallback_text if mxc_uri is None else preview_text,
            room_encrypted=encrypted_delivery_safe,
            inline_media_source=source_content if room_encrypted else None,
            mxc_uri=mxc_uri,
            file_info=file_info,
            original_size=current_size,
            calculate_event_size=calculate_delivery_event_size,
        )
        if modified_content is not None:
            inner: dict[str, Any] = modified_content["m.new_content"]
            logger.info(
                "large_streaming_edit_preview_prepared",
                room_id=room_id,
                original_size_bytes=current_size,
                preview_length=len(inner["body"]),
                final_size_bytes=calculate_delivery_event_size(modified_content),
                has_sidecar="io.mindroom.long_text" in inner,
            )
            return modified_content

    logger.info(
        "large_message_sidecar_upload_started",
        room_id=room_id,
        original_size_bytes=current_size,
        is_edit=is_edit,
    )

    mxc_uri, file_info = await upload_sidecar()
    modified_content = None
    fallback_log = "large_message_sidecar_unavailable_using_text_fallback"
    if sidecar_upload_is_usable(mxc_uri, file_info, room_encrypted=encrypted_delivery_safe):
        modified_content = {
            # Keep notice previews quiet under the existing push rule.
            "msgtype": "m.notice" if source_content.get("msgtype") == "m.notice" else "m.file",
            "body": _create_preview(preview_text, size_limit - _LARGE_MESSAGE_PREVIEW_OVERHEAD_BYTES),
            "filename": "message-content.json",
            "info": file_info,
        }
        _copy_preview_metadata(source_content, modified_content)
        _add_sidecar_metadata(
            modified_content,
            room_encrypted=encrypted_delivery_safe,
            mxc_uri=mxc_uri,
            file_info=file_info,
            original_size=current_size,
        )
        if isinstance(preview_source.get("formatted_body"), str):
            # Clients render the preview until the sidecar loads, so it carries
            # the HTML of the text it shows; fitting re-renders it if truncated.
            modified_content["format"] = "org.matrix.custom.html"
            modified_content["formatted_body"] = preview_source["formatted_body"]
        try:
            modified_content = _fit_large_message_preview(
                content,
                source_content,
                modified_content,
                preview_text,
                is_edit=is_edit,
                room_encrypted=room_encrypted,
                continuation_indicator=_CONTINUATION_INDICATOR,
                calculate_event_size=calculate_delivery_event_size,
            )
        except MatrixEventTooLargeError:
            # The server chooses the final MXC URI, so its exact sidecar envelope cannot be proven before upload.
            # The empty text envelope was proven above; fall back instead of uploading again on the next attempt.
            modified_content = None
            fallback_log = "large_message_sidecar_envelope_too_large_using_text_fallback"

    if modified_content is None:
        if sidecar_required:
            msg = "Large message needs a sidecar, which could not be used"
            raise MatrixEventTooLargeError(msg)
        logger.warning(
            fallback_log,
            room_id=room_id,
            original_size_bytes=current_size,
            is_edit=is_edit,
            has_mxc_uri=bool(mxc_uri),
            has_file_info=bool(file_info),
        )
        modified_content = _fit_large_message_text_fallback(
            content,
            source_content,
            fallback_source,
            fallback_text,
            size_limit,
            is_edit=is_edit,
            room_encrypted=room_encrypted,
            calculate_event_size=calculate_delivery_event_size,
        )

    _ensure_event_fits(
        modified_content,
        room_id=room_id,
        calculate_event_size=calculate_delivery_event_size,
    )

    new_content = modified_content.get("m.new_content")
    inner = new_content if isinstance(new_content, dict) else modified_content
    body = inner.get("body")
    logger.info(
        "large_message_prepared",
        room_id=room_id,
        original_size_bytes=current_size,
        preview_length=len(body) if isinstance(body, str) else 0,
        is_edit=is_edit,
    )

    return modified_content
