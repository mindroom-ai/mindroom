"""Attachment persistence, registration, and context-scoped resolution."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import hashlib
import json
import mimetypes
import os
import re
import stat
import time
from collections import OrderedDict
from contextvars import Context
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

import nio

from mindroom.atomic_file import atomic_write_bytes_at, atomic_write_file_at
from mindroom.background_tasks import create_background_task, run_blocking_until_complete, wait_for_background_tasks
from mindroom.constants import ATTACHMENT_IDS_KEY
from mindroom.llm.media import canonical_mime_type, is_text_mime_type, named_mime_type, rendered_label
from mindroom.logging_config import get_logger
from mindroom.matrix.media import (
    FileOrVideoMessageEvent,
    ImageMessageEvent,
    download_media_bytes,
    format_byte_size,
    is_audio_message_event,
    is_file_or_video_message_event,
    is_image_message_event,
    is_matrix_media_dispatch_event,
    is_matrix_media_msgtype,
    is_video_message_event,
    media_filename,
    media_mime_type,
    media_payload_exceeds_limit,
    media_size_exceeds_limit,
    parse_matrix_media_dispatch_event_source,
    resolve_image_mime_type,
)
from mindroom.path_confinement import open_directory_within_root, open_regular_file_within_root
from mindroom.timing import emit_elapsed_timing

from .ids import normalize_attachment_id
from .legacy_attachments import (
    adopt_legacy_attachment,
    attachment_records_checked,
    mark_attachment_records_checked,
    migrate_legacy_attachment_records,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence
    from typing import BinaryIO

    from mindroom.llm.media import File
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage

__all__ = [
    "OMITTED_INLINE_FILES_HEADING",
    "OMITTED_INLINE_FILES_PATTERN",
    "AttachmentRecord",
    "attachment_records_for_visible_message",
    "attachments_for_tool_payload",
    "filter_attachments_for_context",
    "format_attachment_annotation",
    "format_attachments_prompt",
    "format_omitted_inline_files_note",
    "format_voice_transcript_attachment_guidance",
    "load_attachment",
    "mentions_attachments",
    "migrate_legacy_attachments",
    "parent_attachment_refs_in_history",
    "parse_attachment_ids_from_event_source",
    "parse_attachment_ids_from_thread_history",
    "register_audio_attachment",
    "register_bytes_attachment",
    "register_local_attachment",
    "register_matrix_media_attachment",
    "register_thread_history_media_attachments",
    "resolve_attachments",
    "resolve_thread_attachment_ids",
    "retained_attachment_matches",
    "wait_for_attachment_cleanup_tasks",
]

logger = get_logger(__name__)

_AttachmentKind = Literal["audio", "file", "image", "video"]
_ATTACHMENT_RETENTION_DAYS = 30
_CLEANUP_INTERVAL = timedelta(hours=1)
_last_cleanup_time_by_storage_path: dict[Path, datetime] = {}
_attachment_cleanup_lock = Lock()
_attachment_cleanup_claim_tokens_by_storage_path: dict[Path, object] = {}
_attachment_cleanup_scheduled_tokens_by_storage_path: dict[Path, object] = {}
_ATTACHMENT_CLEANUP_TASK_OWNER = object()
# Thread-history media that failed to register, by storage root and event, with when to try it again.
# Nothing on disk records a failure, so without this every turn would download it again, and anyone
# who can post can name media that always fails, such as a file over the size cap or with a wrong hash.
_FAILED_HISTORY_MEDIA_RETRY_SECONDS = 3600.0
_MAX_FAILED_HISTORY_MEDIA = 10_000
_failed_history_media_retry_at: OrderedDict[tuple[str, str], float] = OrderedDict()
# Thread-history media one turn downloads at most; the rest waits for a later turn. The failure memory
# alone cannot bound a turn, because anyone who can post can fill a thread with media that fails.
_MAX_HISTORY_MEDIA_DOWNLOADS_PER_TURN = 10


@dataclass(frozen=True)
class AttachmentRecord:
    """Persistent metadata for an attachment stored on local disk."""

    attachment_id: str
    local_path: Path
    kind: _AttachmentKind
    filename: str | None = None
    mime_type: str | None = None
    room_id: str | None = None
    thread_id: str | None = None
    source_event_id: str | None = None
    sender: str | None = None
    event_timestamp: int | None = None
    size_bytes: int | None = None
    content_sha256: str | None = None
    created_at: str | None = None

    def __post_init__(self) -> None:
        """Hold ``mime_type`` as its bare ``type/subtype``, whether the record is registered now or read from disk.

        Matrix events and bridges can carry HTTP-style parameters, as in ``text/plain; charset=utf-8``, and every
        model route matches the bare type.
        """
        object.__setattr__(self, "mime_type", canonical_mime_type(self.mime_type))

    def to_payload(self) -> dict[str, Any]:
        """Serialize record into a JSON-safe dictionary."""
        return {
            "attachment_id": self.attachment_id,
            "local_path": str(self.local_path),
            "kind": self.kind,
            "filename": self.filename,
            "mime_type": self.mime_type,
            "room_id": self.room_id,
            "thread_id": self.thread_id,
            "source_event_id": self.source_event_id,
            "sender": self.sender,
            "event_timestamp": self.event_timestamp,
            "size_bytes": self.size_bytes,
            "content_sha256": self.content_sha256,
            "created_at": self.created_at,
        }


def parse_attachment_ids_from_event_source(event_source: dict[str, Any] | None) -> list[str]:
    """Extract attachment IDs from Matrix event content metadata."""
    if not isinstance(event_source, dict):
        return []
    content = event_source.get("content")
    if not isinstance(content, dict):
        return []
    raw_attachment_ids = content.get(ATTACHMENT_IDS_KEY)
    if not isinstance(raw_attachment_ids, list):
        return []
    normalized: list[str] = []
    seen_attachment_ids: set[str] = set()
    for raw_attachment_id in raw_attachment_ids:
        if not isinstance(raw_attachment_id, str):
            continue
        attachment_id = normalize_attachment_id(raw_attachment_id)
        if attachment_id and attachment_id not in seen_attachment_ids:
            seen_attachment_ids.add(attachment_id)
            normalized.append(attachment_id)
    return normalized


def parse_attachment_ids_from_thread_history(thread_history: Sequence[ResolvedVisibleMessage]) -> list[str]:
    """Extract attachment IDs referenced by message metadata in thread history."""
    attachment_ids: list[str] = []
    seen_attachment_ids: set[str] = set()
    for message in thread_history:
        message_attachment_ids = parse_attachment_ids_from_event_source({"content": message.content})
        for attachment_id in message_attachment_ids:
            if attachment_id not in seen_attachment_ids:
                seen_attachment_ids.add(attachment_id)
                attachment_ids.append(attachment_id)
    return attachment_ids


def _thread_history_message_in_scope(message: ResolvedVisibleMessage, thread_id: str | None) -> bool:
    if thread_id is None:
        return message.thread_id is None
    return thread_id in (message.thread_id, message.event_id)


def _attachment_ids_for_visible_message(message: ResolvedVisibleMessage) -> list[str]:
    """Return attachment IDs carried by one visible message.

    MindRoom-sent messages reference attachments via content metadata; raw
    media events map to the deterministic per-event attachment ID used at
    registration time.
    """
    attachment_ids = parse_attachment_ids_from_event_source({"content": message.content})
    if attachment_ids:
        return attachment_ids
    msgtype = message.content.get("msgtype")
    if not is_matrix_media_msgtype(msgtype):
        return []
    # Voice handling registers audio under its original event; thread history registers other media per revision.
    event_id = message.event_id if msgtype == "m.audio" else message.visible_event_id
    return [_attachment_id_for_event(event_id)] if event_id else []


def _attachment_record_in_message_scope(
    record: AttachmentRecord,
    message: ResolvedVisibleMessage,
    *,
    room_id: str | None,
) -> bool:
    expected_room_id = message.room_id if message.room_id is not None else room_id
    if expected_room_id is not None and record.room_id != expected_room_id:
        return False
    # A record belongs to the thread of the message that references it:
    # thread members match by thread ID, thread roots by their own event ID,
    # and room-level messages only see room-level (thread-less) records.
    return record.thread_id in (message.thread_id, message.event_id)


def parent_attachment_refs_in_history(
    thread_history: Sequence[ResolvedVisibleMessage],
    *,
    room_id: str,
    parent_scopes: Collection[tuple[str, str]],
) -> tuple[tuple[str, str, str], ...]:
    """Return ordered ``(room_id, thread_id, attachment_id)`` refs carried by in-cut parent messages."""
    refs: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for message in thread_history:
        message_room_id = room_id if message.room_id is None else message.room_id
        parent_thread_id = next(
            (
                scope_thread_id
                for scope_room_id, scope_thread_id in parent_scopes
                if scope_room_id == message_room_id and _thread_history_message_in_scope(message, scope_thread_id)
            ),
            None,
        )
        if parent_thread_id is None:
            continue
        for attachment_id in _attachment_ids_for_visible_message(message):
            ref = (message_room_id, parent_thread_id, attachment_id)
            if ref not in seen:
                seen.add(ref)
                refs.append(ref)
    return tuple(refs)


def attachment_records_for_visible_message(
    storage_path: Path,
    message: ResolvedVisibleMessage,
    *,
    room_id: str | None,
) -> list[AttachmentRecord]:
    """Resolve attachment records carried by one visible message, scoped to its room and thread."""
    attachment_ids = _attachment_ids_for_visible_message(message)
    if not attachment_ids:
        return []
    records = resolve_attachments(storage_path, attachment_ids)
    return [record for record in records if _attachment_record_in_message_scope(record, message, room_id=room_id)]


def _attachment_provenance_line(record: AttachmentRecord) -> str:
    details: list[str] = [record.kind]
    if record.filename:
        details.append(f'"{rendered_label(record.filename)}"')
    if record.sender:
        details.append(f"from {record.sender}")
    if record.event_timestamp is not None:
        timestamp = datetime.fromtimestamp(record.event_timestamp / 1000, UTC)
        details.append(f"sent {timestamp.strftime('%Y-%m-%d %H:%M UTC')}")
    if record.source_event_id:
        details.append(f"event {record.source_event_id}")
    return f"- {record.attachment_id} ({', '.join(details)})"


# The model-visible text that names attachments: the current message's provenance block and an earlier
# message's inline annotation.
_CURRENT_ATTACHMENTS_HEADING = "Attachments sent with the current message"
_ATTACHMENT_ANNOTATION_PREFIX = "[attachments:"


def mentions_attachments(text: str) -> bool:
    """Return whether ``text`` names attachments the way model input renders them, which plain text cannot show."""
    return _ATTACHMENT_ANNOTATION_PREFIX in text or _CURRENT_ATTACHMENTS_HEADING in text


def format_attachments_prompt(current_records: list[AttachmentRecord]) -> str | None:
    """Render provenance for attachments sent with the current message.

    Earlier attachments are not listed here; they are annotated in place on
    the thread-history messages that carried them.
    """
    if not current_records:
        return None
    lines = [f"{_CURRENT_ATTACHMENTS_HEADING} (use tool calls to inspect or process them by ID):"]
    lines.extend(_attachment_provenance_line(record) for record in current_records)
    return "\n".join(lines)


_ATTACHMENT_ID_PREFIX = "att_"
OMITTED_INLINE_FILES_HEADING = "[Inline file attachment omitted]"
_OMITTED_INLINE_FILES_BASE_GUIDANCE = (
    "Not included inline because it exceeds the inline attachment budget. "
    "Do not claim to have read the omitted file content."
)
_OMITTED_INLINE_FILES_TOOL_GUIDANCE = (
    ' Use attachment(action="get", attachment_id=..., mindroom_output_path=...) to save and inspect it selectively with tools, '
    'or attachment(action="get", attachment_id=..., view=True) if full viewing is needed. '
    "If attachment tools are unavailable, ask the user for a smaller excerpt."
)
_OMITTED_INLINE_FILES_NO_ID_GUIDANCE = " Ask the user for a smaller excerpt."
OMITTED_INLINE_FILES_PATTERN = re.compile(
    rf"(\n{{1,2}})?^{re.escape(OMITTED_INLINE_FILES_HEADING)}\n"
    r"Omitted files: [^\n]+\.\n"
    rf"{re.escape(_OMITTED_INLINE_FILES_BASE_GUIDANCE)}"
    rf"(?:{re.escape(_OMITTED_INLINE_FILES_TOOL_GUIDANCE)}|{re.escape(_OMITTED_INLINE_FILES_NO_ID_GUIDANCE)})"
    r"(?=\n|$)",
    re.MULTILINE,
)


def _file_byte_size(file: File) -> int | None:
    """Return ``file``'s size in bytes without reading its full contents from disk, or None when unavailable."""
    if isinstance(file.content, bytes):
        return len(file.content)
    if isinstance(file.content, str):
        if file.content.isascii():
            return len(file.content)
        return file.size if file.size is not None else len(file.content.encode("utf-8"))
    if file.filepath is not None:
        try:
            file_stat = Path(file.filepath).stat()
        except OSError:
            return file.size
        if stat.S_ISREG(file_stat.st_mode):
            return file_stat.st_size
    return file.size


def format_omitted_inline_files_note(omitted_files: Sequence[File]) -> str:
    """Return a concise, byte-stable sanitized note naming files omitted from inline prompt media."""
    labels: list[str] = []
    has_attachment_id = False
    for file in omitted_files:
        raw_name = file.filename or file.name
        label = (raw_name and rendered_label(raw_name)) or "file"
        is_attachment = file.id.startswith(_ATTACHMENT_ID_PREFIX)
        has_attachment_id = has_attachment_id or is_attachment
        details = [
            *([rendered_label(file.id)] if is_attachment else []),
            *([format_byte_size(size)] if (size := _file_byte_size(file)) is not None else []),
        ]
        labels.append(f"{label} ({', '.join(details)})" if details else label)
    guidance = _OMITTED_INLINE_FILES_BASE_GUIDANCE + (
        _OMITTED_INLINE_FILES_TOOL_GUIDANCE if has_attachment_id else _OMITTED_INLINE_FILES_NO_ID_GUIDANCE
    )
    return f"{OMITTED_INLINE_FILES_HEADING}\nOmitted files: {', '.join(labels)}.\n{guidance}"


def format_voice_transcript_attachment_guidance(current_records: list[AttachmentRecord]) -> str | None:
    """Render model-only guidance for raw audio that already has a transcript."""
    audio_attachment_ids = [record.attachment_id for record in current_records if record.kind == "audio"]
    if not audio_attachment_ids:
        return None
    rendered_ids = ", ".join(audio_attachment_ids)
    message_label = "message" if len(audio_attachment_ids) == 1 else "messages"
    id_label = "ID" if len(audio_attachment_ids) == 1 else "IDs"
    verb = "is" if len(audio_attachment_ids) == 1 else "are"
    return (
        f"MindRoom already transcribed the current voice {message_label}. "
        f"The raw audio attachment {id_label} {verb} available for verification or deeper audio work: "
        f"{rendered_ids}. "
        "Only inspect or re-transcribe the raw audio if the user asks, the transcript seems wrong, "
        "or the task specifically requires audio-level analysis."
    )


def format_attachment_annotation(attachment_records: list[AttachmentRecord]) -> str | None:
    """Render a compact inline annotation for attachments carried by one message."""
    if not attachment_records:
        return None
    parts = [
        f'{record.attachment_id} ({record.kind}, "{rendered_label(record.filename)}")'
        if record.filename
        else f"{record.attachment_id} ({record.kind})"
        for record in attachment_records
    ]
    return f"{_ATTACHMENT_ANNOTATION_PREFIX} {', '.join(parts)}]"


def _attachments_dir(storage_path: Path) -> Path:
    return storage_path / "attachments"


def _incoming_media_dir(storage_path: Path) -> Path:
    return storage_path / "incoming_media"


def _attachment_record_path(storage_path: Path, attachment_id: str) -> Path:
    return _attachments_dir(storage_path) / f"{attachment_id}.json"


def _extension_from_mime_type(mime_type: str | None) -> str:
    """Map MIME type to a stable file extension."""
    canonical = canonical_mime_type(mime_type)
    extension = mimetypes.guess_extension(canonical) if canonical is not None else None
    return extension or ".bin"


def _store_media_bytes_locally(
    storage_path: Path,
    media_bytes: bytes | None,
    mime_type: str | None,
) -> Path | None:
    """Persist media bytes to storage so agents can access them as files.

    The file is named by its content, so any number of events naming one
    upload keep one copy rather than one each. Reusing it refreshes its
    modification time, which cleanup reads before deleting media whose records
    expired, so a cleanup that saw only an old record keeps it for the new one.
    """
    if media_bytes is None:
        return None
    media_name = f"sha256_{hashlib.sha256(media_bytes).hexdigest()}{_extension_from_mime_type(mime_type)}"
    try:
        media_dir = _prepare_retained_media_dir(storage_path)
        with open_directory_within_root(media_dir) as media_fd:
            try:
                os.utime(media_name, dir_fd=media_fd, follow_symlinks=False)
            except FileNotFoundError:
                atomic_write_bytes_at(media_fd, media_name, media_bytes, file_mode=0o600)
    except OSError:
        logger.exception("Failed to persist media payload")
        return None
    return media_dir / media_name


async def _store_media_bytes_locally_async(
    storage_path: Path,
    media_bytes: bytes | None,
    mime_type: str | None,
) -> Path | None:
    """Persist media bytes without blocking the event loop."""
    return await asyncio.to_thread(
        _store_media_bytes_locally,
        storage_path,
        media_bytes,
        mime_type,
    )


def _attachment_id_for_event(event_id: str) -> str:
    """Create a stable low-collision attachment ID from a Matrix event ID."""
    digest = hashlib.sha256(event_id.encode("utf-8")).hexdigest()
    return f"att_{digest[:24]}"


def _record_mtime(path: Path) -> datetime | None:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, UTC)
    except OSError:
        return None


def _record_created_at(created_at: object, record_path: Path) -> datetime | None:
    if isinstance(created_at, str) and created_at:
        with contextlib.suppress(ValueError):
            parsed = datetime.fromisoformat(created_at)
            if parsed.tzinfo is None:
                return parsed.replace(tzinfo=UTC)
            return parsed.astimezone(UTC)
    return _record_mtime(record_path)


def _is_managed_media_path(storage_path: Path, local_path: Path) -> bool:
    """Return whether *local_path* lives under this storage's incoming media dir."""
    incoming_media_dir = _incoming_media_dir(storage_path).resolve()
    with contextlib.suppress(OSError):
        return local_path.resolve().is_relative_to(incoming_media_dir)
    return False


def _collect_attachment_cleanup_state(
    storage_path: Path,
    *,
    cutoff: datetime,
) -> tuple[int, set[Path], list[tuple[Path, Path]], list[Path]]:
    """Collect references and expiry using the storage root resolved by the cleanup claim."""
    incoming_media = _incoming_media_dir(storage_path)
    active_media_paths: set[Path] = set()
    expired_records: list[tuple[Path, Path]] = []
    stale_record_paths: list[Path] = []
    metadata_files_scanned = 0

    for record_path in _attachments_dir(storage_path).glob("*.json"):
        metadata_files_scanned += 1
        loaded = _load_attachment_payload(
            storage_path,
            record_path.stem,
            incoming_media=incoming_media,
            allow_unsaved_relocation=True,
        )
        if loaded is None:
            record_mtime = _record_mtime(record_path)
            if record_mtime is not None and record_mtime < cutoff:
                stale_record_paths.append(record_path)
            continue

        _, payload = loaded
        media_path = Path(payload["local_path"])
        created_at = _record_created_at(payload.get("created_at"), record_path)
        if created_at is not None and created_at < cutoff:
            expired_records.append((record_path, media_path))
        else:
            active_media_paths.add(media_path.resolve())

    return metadata_files_scanned, active_media_paths, expired_records, stale_record_paths


def _remove_paths(paths: list[Path]) -> int:
    """Delete filesystem paths, ignoring filesystem errors."""
    removed = 0
    for path in paths:
        try:
            path.unlink()
        except OSError:
            continue
        removed += 1
    return removed


def _prune_expired_records_and_collect_removable_media_paths(
    storage_path: Path,
    *,
    cutoff: datetime,
    expired_records: list[tuple[Path, Path]],
    active_media_paths: set[Path],
) -> tuple[set[Path], int]:
    """Delete expired metadata records and collect removable managed media files.

    Media modified since the cutoff is kept, as the orphan pass keeps it,
    because a record registered after this cleanup counted references may
    already be reusing it.
    """
    removable_media_paths: set[Path] = set()
    expired_records_deleted = _remove_paths([record_path for record_path, _ in expired_records])
    for _, media_path in expired_records:
        resolved_media_path = media_path.resolve()
        if not _is_managed_media_path(storage_path, resolved_media_path):
            continue
        if resolved_media_path in active_media_paths:
            continue
        media_mtime = _record_mtime(resolved_media_path)
        if media_mtime is None or media_mtime >= cutoff:
            continue
        removable_media_paths.add(resolved_media_path)
    return removable_media_paths, expired_records_deleted


def _prune_orphan_incoming_media(
    storage_path: Path,
    *,
    cutoff: datetime,
    active_media_paths: set[Path],
) -> tuple[int, int]:
    """Delete old incoming-media files that are no longer referenced."""
    incoming_media_dir = _incoming_media_dir(storage_path)
    if not incoming_media_dir.is_dir():
        return 0, 0

    removed = 0
    incoming_media_files_scanned = 0
    for media_path in incoming_media_dir.iterdir():
        if not media_path.is_file():
            continue
        incoming_media_files_scanned += 1
        resolved_media_path = media_path.resolve()
        if resolved_media_path in active_media_paths:
            continue
        media_mtime = _record_mtime(media_path)
        if media_mtime is None or media_mtime >= cutoff:
            continue
        try:
            media_path.unlink()
        except OSError:
            continue
        removed += 1
    return removed, incoming_media_files_scanned


def _cleanup_attachment_storage(storage_path: Path) -> None:
    """Prune expired attachment metadata and managed media files."""
    started = time.monotonic()
    attachments_dir = _attachments_dir(storage_path)
    if not attachments_dir.is_dir():
        return

    cutoff = datetime.now(UTC) - timedelta(days=_ATTACHMENT_RETENTION_DAYS)
    metadata_files_scanned, active_media_paths, expired_records, stale_record_paths = _collect_attachment_cleanup_state(
        storage_path,
        cutoff=cutoff,
    )
    stale_records_removed = _remove_paths(stale_record_paths)

    removable_media_paths, expired_records_deleted = _prune_expired_records_and_collect_removable_media_paths(
        storage_path,
        cutoff=cutoff,
        expired_records=expired_records,
        active_media_paths=active_media_paths,
    )
    expired_media_removed = _remove_paths(list(removable_media_paths))
    orphan_media_removed, incoming_media_files_scanned = _prune_orphan_incoming_media(
        storage_path,
        cutoff=cutoff,
        active_media_paths=active_media_paths,
    )
    logger.debug(
        "Attachment cleanup completed",
        stale_records_removed=stale_records_removed,
        expired_records_removed=len(expired_records),
        expired_records_deleted=expired_records_deleted,
        expired_media_removed=expired_media_removed,
        orphan_media_removed=orphan_media_removed,
        active_media_paths=len(active_media_paths),
        metadata_files_scanned=metadata_files_scanned,
        incoming_media_files_scanned=incoming_media_files_scanned,
        files_scanned=metadata_files_scanned + incoming_media_files_scanned,
        files_deleted=(stale_records_removed + expired_records_deleted + expired_media_removed + orphan_media_removed),
        total_cleanup_duration_ms=(time.monotonic() - started) * 1000,
    )


def _claim_due_attachment_cleanup(storage_path: Path) -> tuple[Path, object, datetime] | None:
    """Atomically claim one due storage path for attachment cleanup."""
    resolved_storage_path = storage_path.resolve()
    cleanup_started_at = datetime.now(UTC)
    with _attachment_cleanup_lock:
        if resolved_storage_path in _attachment_cleanup_claim_tokens_by_storage_path:
            return None
        last_cleanup_time = _last_cleanup_time_by_storage_path.get(resolved_storage_path)
        if last_cleanup_time is not None and cleanup_started_at - last_cleanup_time < _CLEANUP_INTERVAL:
            return None
        claim_token = object()
        _attachment_cleanup_claim_tokens_by_storage_path[resolved_storage_path] = claim_token
    return resolved_storage_path, claim_token, cleanup_started_at


def _release_attachment_cleanup_claim(storage_path: Path, claim_token: object) -> None:
    """Release a cleanup claim only when it still belongs to this cleanup."""
    with _attachment_cleanup_lock:
        if _attachment_cleanup_claim_tokens_by_storage_path.get(storage_path) is claim_token:
            del _attachment_cleanup_claim_tokens_by_storage_path[storage_path]


def _claim_attachment_cleanup_schedule(storage_path: Path) -> object | None:
    """Claim the cheap pre-worker scheduling slot for one storage path."""
    now = datetime.now(UTC)
    with _attachment_cleanup_lock:
        if storage_path in _attachment_cleanup_scheduled_tokens_by_storage_path:
            return None
        if storage_path in _attachment_cleanup_claim_tokens_by_storage_path:
            return None
        last_cleanup_time = _last_cleanup_time_by_storage_path.get(storage_path)
        if last_cleanup_time is not None and now - last_cleanup_time < _CLEANUP_INTERVAL:
            return None
        schedule_token = object()
        _attachment_cleanup_scheduled_tokens_by_storage_path[storage_path] = schedule_token
    return schedule_token


def _release_attachment_cleanup_schedule(storage_path: Path, schedule_token: object) -> None:
    """Release a pre-worker scheduling slot owned by this cleanup task."""
    with _attachment_cleanup_lock:
        if _attachment_cleanup_scheduled_tokens_by_storage_path.get(storage_path) is schedule_token:
            del _attachment_cleanup_scheduled_tokens_by_storage_path[storage_path]


def _claim_and_cleanup_attachment_storage(storage_path: Path) -> None:
    """Resolve, claim, and clean one storage path in the calling worker."""
    try:
        cleanup_claim = _claim_due_attachment_cleanup(storage_path)
    except Exception:
        logger.exception("Failed to prune expired attachment storage")
        return

    if cleanup_claim is None:
        return

    resolved_storage_path, claim_token, cleanup_started_at = cleanup_claim
    try:
        _cleanup_attachment_storage(resolved_storage_path)
    except Exception:
        logger.exception("Failed to prune expired attachment storage")
    else:
        with _attachment_cleanup_lock:
            if _attachment_cleanup_claim_tokens_by_storage_path.get(resolved_storage_path) is claim_token:
                _last_cleanup_time_by_storage_path[resolved_storage_path] = cleanup_started_at
    finally:
        _release_attachment_cleanup_claim(resolved_storage_path, claim_token)


async def _run_scheduled_attachment_cleanup(storage_path: Path, schedule_token: object) -> None:
    """Run one claimed cleanup job and release its scheduling slot."""
    try:
        await run_blocking_until_complete(_claim_and_cleanup_attachment_storage, storage_path)
    finally:
        _release_attachment_cleanup_schedule(storage_path, schedule_token)


def _finish_attachment_cleanup_task(task: asyncio.Task[object]) -> None:
    """Log an unexpected scheduling failure after worker cleanup completes."""
    try:
        task.result()
    except asyncio.CancelledError:
        pass
    except Exception:
        logger.exception("Attachment cleanup background task failed")


def _maybe_cleanup_attachment_storage(storage_path: Path) -> None:
    """Run cleanup at most once per ``_CLEANUP_INTERVAL``."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        _claim_and_cleanup_attachment_storage(storage_path)
        return

    scheduling_started = time.monotonic()
    schedule_token = _claim_attachment_cleanup_schedule(storage_path)
    if schedule_token is None:
        return
    cleanup_task = create_background_task(
        _run_scheduled_attachment_cleanup(storage_path, schedule_token),
        name="attachment_cleanup",
        owner=_ATTACHMENT_CLEANUP_TASK_OWNER,
        log_exceptions=False,
        # The sweep covers every room's records, so it must not log under the turn that scheduled it.
        context=Context(),
    )
    cleanup_task.add_done_callback(_finish_attachment_cleanup_task)
    logger.debug(
        "Attachment cleanup scheduled",
        event_loop_scheduling_duration_ms=(time.monotonic() - scheduling_started) * 1000,
    )


async def wait_for_attachment_cleanup_tasks() -> bool:
    """Drain attachment cleanup tasks during orderly process shutdown."""
    return await wait_for_background_tasks(owner=_ATTACHMENT_CLEANUP_TASK_OWNER)


def _is_retained_attachment_path(local_path: object, *, incoming_media: Path) -> bool:
    """Check whether metadata already names the current retained directory, without filesystem I/O."""
    return isinstance(local_path, str) and Path(local_path).parent == incoming_media


def _retain_media_copy(
    source_fd: int,
    media_fd: int,
    media_name: str,
    *,
    expected_sha256: str | None = None,
) -> tuple[int, str]:
    """Hash an open regular file and publish it as managed media unless it already is that file.

    With ``expected_sha256``, a copy whose bytes differ is discarded before publication.
    """
    try:
        already_retained = os.path.samestat(
            os.fstat(source_fd),
            os.stat(media_name, dir_fd=media_fd, follow_symlinks=False),
        )
    except FileNotFoundError:
        already_retained = False
    output_context = (
        contextlib.nullcontext() if already_retained else atomic_write_file_at(media_fd, media_name, file_mode=0o600)
    )
    with output_context as output:
        return _hash_media_file(source_fd, expected_sha256=expected_sha256, output=output)


def _hash_media_file(
    source_fd: int,
    *,
    expected_sha256: str | None,
    output: BinaryIO | None = None,
) -> tuple[int, str]:
    hasher = hashlib.sha256()
    size_bytes = 0
    with os.fdopen(source_fd, "rb", closefd=False) as source:
        for chunk in iter(partial(source.read, 65536), b""):
            size_bytes += len(chunk)
            if media_size_exceeds_limit(size_bytes):
                message = "Attachment file exceeds the retained media size limit."
                raise ValueError(message)
            hasher.update(chunk)
            if output is not None:
                output.write(chunk)
    digest = hasher.hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        message = "Attachment file no longer matches its recorded content."
        raise ValueError(message)
    return size_bytes, digest


def retained_attachment_matches(record: AttachmentRecord) -> bool:
    """Check a retained record's bytes without following symlinks or exceeding the storage read cap."""
    if record.content_sha256 is None:
        return False
    try:
        with open_regular_file_within_root(record.local_path.parent, record.local_path.name) as fd:
            _hash_media_file(fd, expected_sha256=record.content_sha256)
    except (OSError, ValueError):
        return False
    return True


def _retained_media_name(attachment_id: str, mime_type: str | None) -> str:
    return f"{attachment_id}{_extension_from_mime_type(mime_type)}"


def _prepare_retained_media_dir(storage_path: Path) -> Path:
    media_dir = _incoming_media_dir(storage_path)
    media_dir.mkdir(parents=True, exist_ok=True)
    return media_dir.resolve()


def _persist_attachment_record(storage_path: Path, attachment_id: str, payload: dict[str, Any]) -> bool:
    """Atomically publish one attachment metadata record."""
    record_path = _attachment_record_path(storage_path, attachment_id)
    tmp_path = record_path.with_suffix(f".{uuid4().hex[:8]}.tmp")
    try:
        record_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        tmp_path.replace(record_path)
    except OSError:
        logger.exception("Failed to persist attachment metadata", attachment_id=attachment_id)
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        return False
    return True


def register_local_attachment(
    storage_path: Path,
    local_path: Path,
    *,
    kind: _AttachmentKind,
    source_root: Path | None = None,
    attachment_id: str | None = None,
    filename: str | None = None,
    mime_type: str | None = None,
    room_id: str | None = None,
    thread_id: str | None = None,
    source_event_id: str | None = None,
    sender: str | None = None,
    event_timestamp: int | None = None,
    cleanup_loop: asyncio.AbstractEventLoop | None = None,
    retained_name: str | None = None,
) -> AttachmentRecord | None:
    """Retain a local file in primary-owned media storage and persist its metadata.

    The file is opened below ``source_root`` (default: its parent) without following
    links. The record references only the retained copy, so later reads and sends
    never reopen a caller path that sandboxed code may be able to replace.
    ``retained_name`` names that copy instead of the attachment ID.
    """
    resolved_attachment_id = attachment_id or f"att_{uuid4().hex[:16]}"
    normalized_attachment_id = normalize_attachment_id(resolved_attachment_id)
    if normalized_attachment_id is None:
        logger.warning("Invalid attachment ID", attachment_id=resolved_attachment_id)
        return None

    source_directory = local_path.parent if source_root is None else source_root
    media_name = retained_name or _retained_media_name(normalized_attachment_id, mime_type)
    try:
        media_dir = _prepare_retained_media_dir(storage_path)
        with (
            open_regular_file_within_root(source_directory, local_path.relative_to(source_directory)) as source_fd,
            open_directory_within_root(media_dir) as media_fd,
        ):
            size_bytes, content_sha256 = _retain_media_copy(source_fd, media_fd, media_name)
    except (OSError, ValueError) as exc:
        logger.warning("Attachment file cannot be retained", path=str(local_path), kind=kind, error=str(exc))
        return None

    record = AttachmentRecord(
        attachment_id=normalized_attachment_id,
        local_path=media_dir / media_name,
        kind=kind,
        # The retained copy has an opaque name, so keep the source name for display.
        filename=filename or local_path.name,
        mime_type=mime_type,
        room_id=room_id,
        thread_id=thread_id,
        source_event_id=source_event_id,
        sender=sender,
        event_timestamp=event_timestamp,
        size_bytes=size_bytes,
        content_sha256=content_sha256,
        created_at=datetime.now(UTC).isoformat(),
    )

    if not _persist_attachment_record(storage_path, normalized_attachment_id, record.to_payload()):
        return None

    if cleanup_loop is None:
        _maybe_cleanup_attachment_storage(storage_path)
    else:
        # Hand off inside the worker, even when its awaiting caller was cancelled.
        cleanup_loop.call_soon_threadsafe(_maybe_cleanup_attachment_storage, storage_path)

    return record


def _validate_attachment_directories(root: Path, root_fd: int, directories: dict[str, int]) -> None:
    """Reject a replaced storage directory before handing out a retained path."""
    if not os.path.samestat(os.fstat(root_fd), root.stat(follow_symlinks=False)) or any(
        not os.path.samestat(os.fstat(descriptor), os.stat(name, dir_fd=root_fd, follow_symlinks=False))
        for name, descriptor in directories.items()
    ):
        message = "Attachment storage directory changed during retention."
        raise OSError(message)


def register_bytes_attachment(
    storage_path: Path,
    payload: bytes,
    *,
    kind: _AttachmentKind,
    mime_type: str,
    attachment_id: str,
    filename: str,
    room_id: str,
    thread_id: str | None,
    sender: str,
) -> AttachmentRecord | None:
    """Retain tool-produced bytes without reopening paths that can change during registration.

    The retained file name derives from the attachment ID, so ``filename`` is display metadata only.
    """
    normalized_id = normalize_attachment_id(attachment_id)
    if normalized_id is None or media_payload_exceeds_limit(payload):
        return None
    try:
        root = storage_path.resolve()
        root.mkdir(parents=True, exist_ok=True)
        with contextlib.ExitStack() as descriptors:
            root_fd = descriptors.enter_context(open_directory_within_root(root))
            directories: dict[str, int] = {}
            media_directory = _incoming_media_dir(root).name
            metadata_directory = _attachments_dir(root).name
            for name in (media_directory, metadata_directory):
                directories[name] = descriptors.enter_context(
                    open_directory_within_root(root_fd, name, create=True, mode=0o700),
                )
            media_fd, metadata_fd = directories[media_directory], directories[metadata_directory]
            local_path = _incoming_media_dir(root) / _retained_media_name(normalized_id, mime_type)
            record_path = _attachment_record_path(root, normalized_id)
            record = AttachmentRecord(
                attachment_id=normalized_id,
                local_path=local_path,
                kind=kind,
                filename=filename,
                mime_type=mime_type,
                room_id=room_id,
                thread_id=thread_id,
                sender=sender,
                size_bytes=len(payload),
                content_sha256=hashlib.sha256(payload).hexdigest(),
                created_at=datetime.now(UTC).isoformat(),
            )
            try:
                _validate_attachment_directories(root, root_fd, directories)
                atomic_write_bytes_at(media_fd, local_path.name, payload, file_mode=0o600)
                _validate_attachment_directories(root, root_fd, directories)
                atomic_write_bytes_at(
                    metadata_fd,
                    record_path.name,
                    json.dumps(record.to_payload(), sort_keys=True).encode("utf-8"),
                    file_mode=0o600,
                )
                _validate_attachment_directories(root, root_fd, directories)
            except OSError:
                for name, descriptor in ((local_path.name, media_fd), (record_path.name, metadata_fd)):
                    with contextlib.suppress(OSError):
                        os.unlink(name, dir_fd=descriptor)
                raise
    except OSError:
        logger.exception("Failed to retain attachment bytes", attachment_id=normalized_id)
        return None
    # Normal attachment registration also prunes these managed records.
    # Do not start path-based cleanup after releasing the pinned directories.
    return record


async def _register_media_attachment(
    *,
    storage_path: Path,
    event_id: str,
    media_bytes: bytes | None,
    mime_type: str | None,
    room_id: str,
    thread_id: str | None,
    sender: str,
    event_timestamp: int | None,
    filename: str | None,
    kind: _AttachmentKind,
) -> AttachmentRecord | None:
    """Persist media bytes and register a scoped attachment record."""
    if media_payload_exceeds_limit(media_bytes):
        logger.warning(
            "Matrix media attachment exceeds byte limit",
            event_id=event_id,
            kind=kind,
            size_bytes=len(media_bytes) if media_bytes is not None else None,
        )
        return None
    local_media_path = await _store_media_bytes_locally_async(
        storage_path,
        media_bytes,
        mime_type,
    )
    if local_media_path is None:
        return None
    return await run_blocking_until_complete(
        partial(
            register_local_attachment,
            storage_path,
            local_media_path,
            kind=kind,
            attachment_id=_attachment_id_for_event(event_id),
            filename=filename,
            mime_type=mime_type,
            room_id=room_id,
            thread_id=thread_id,
            source_event_id=event_id,
            sender=sender,
            event_timestamp=event_timestamp,
            cleanup_loop=asyncio.get_running_loop(),
            retained_name=local_media_path.name,
        ),
    )


def _is_text_file(data: bytes | None) -> bool:
    """Return whether ``data`` is UTF-8 text without NULs and not a PDF, whose bytes may all be ASCII."""
    if data is None or data.startswith(b"%PDF-"):
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return b"\0" not in data


def _received_file_type(declared: str | None, filename: str | None, data: bytes | None) -> str | None:
    """Return a received file's type, and ``text/plain`` for UTF-8 text whose candidate type is not a text type.

    A declared type stands unless it is missing, ``application/octet-stream``, or an audio or video type; then the
    candidate decides. The candidate is the declared audio or video type, because browsers type a TypeScript file
    (``.ts``) as an MPEG transport stream, else the filename's type, because clients declare no type or
    ``application/octet-stream`` for an extension the browser cannot type, such as ``.yaml``. A host's MIME table may
    give a text file's name a non-text type, such as ``model/vnd.mts`` for ``.mts``, so UTF-8 text without NULs, other
    than a PDF, whose candidate is not a text type is ``text/plain``. Any other file takes its candidate, else the
    declared type.
    """
    declared_type = canonical_mime_type(declared)
    if declared_type is None or declared_type == "application/octet-stream":
        candidate = named_mime_type(filename or "")
    elif declared_type.startswith(("audio/", "video/")):
        candidate = declared_type
    else:
        return declared_type
    if not is_text_mime_type(candidate) and _is_text_file(data):
        return "text/plain"
    return candidate if candidate not in {None, "application/octet-stream"} else declared


async def _register_file_or_video_attachment(
    client: nio.AsyncClient,
    storage_path: Path,
    *,
    room_id: str,
    thread_id: str | None,
    event: FileOrVideoMessageEvent,
) -> AttachmentRecord | None:
    """Persist a file/video event and register it as an attachment record; a video event holding text is a file."""
    media_bytes = await download_media_bytes(client, event)
    filename = media_filename(event)
    mime_type = _received_file_type(media_mime_type(event), filename, media_bytes)
    video = is_video_message_event(event) and not is_text_mime_type(mime_type)
    kind: _AttachmentKind = "video" if video else "file"
    return await _register_media_attachment(
        storage_path=storage_path,
        event_id=event.event_id,
        media_bytes=media_bytes,
        mime_type=mime_type,
        room_id=room_id,
        thread_id=thread_id,
        sender=event.sender,
        event_timestamp=event.server_timestamp,
        filename=filename,
        kind=kind,
    )


async def _register_image_attachment(
    client: nio.AsyncClient,
    storage_path: Path,
    *,
    room_id: str,
    thread_id: str | None,
    event: ImageMessageEvent,
    image_bytes: bytes | None = None,
) -> AttachmentRecord | None:
    """Persist an image event and register it as an attachment record."""
    media_bytes = image_bytes if image_bytes is not None else await download_media_bytes(client, event)
    mime_resolution = resolve_image_mime_type(media_bytes, media_mime_type(event))
    if mime_resolution.is_mismatch:
        logger.warning(
            "Image attachment MIME mismatch between Matrix metadata and payload bytes",
            event_id=event.event_id,
            declared_mime_type=mime_resolution.declared_mime_type,
            detected_mime_type=mime_resolution.detected_mime_type,
        )
    return await _register_media_attachment(
        storage_path=storage_path,
        event_id=event.event_id,
        media_bytes=media_bytes,
        mime_type=mime_resolution.effective_mime_type,
        room_id=room_id,
        thread_id=thread_id,
        sender=event.sender,
        event_timestamp=event.server_timestamp,
        filename=media_filename(event),
        kind="image",
    )


async def register_audio_attachment(
    storage_path: Path,
    *,
    event_id: str,
    audio_bytes: bytes | None,
    mime_type: str | None,
    room_id: str,
    thread_id: str | None,
    sender: str,
    event_timestamp: int | None = None,
    filename: str | None = None,
) -> AttachmentRecord | None:
    """Persist raw audio bytes and register them as an attachment record."""
    return await _register_media_attachment(
        storage_path=storage_path,
        event_id=event_id,
        media_bytes=audio_bytes,
        mime_type=mime_type,
        room_id=room_id,
        thread_id=thread_id,
        sender=sender,
        event_timestamp=event_timestamp,
        filename=filename,
        kind="audio",
    )


def _verify_retained_media_file(candidate_fd: int, media_fd: int, candidate_name: str, *, expected_sha256: str) -> None:
    """Verify that the named copy still refers to the opened bytes, without rewriting it."""
    if not os.path.samestat(
        os.fstat(candidate_fd),
        os.stat(candidate_name, dir_fd=media_fd, follow_symlinks=False),
    ):
        msg = "Attachment file changed before its retained copy could be verified."
        raise ValueError(msg)
    _hash_media_file(candidate_fd, expected_sha256=expected_sha256)


def _relocated_retained_attachment_path(local_path: str, content_sha256: object, incoming_media: Path) -> Path | None:
    """Verify retained bytes at the new root; raise if an I/O error prevents checking for a match."""
    source_path = Path(local_path)
    candidate_name = source_path.name
    if (
        source_path.parent.name != incoming_media.name
        or candidate_name in {"", ".", ".."}
        or not isinstance(content_sha256, str)
        or not content_sha256
    ):
        return None

    try:
        with (
            open_directory_within_root(incoming_media) as media_fd,
            open_regular_file_within_root(media_fd, Path(candidate_name)) as candidate_fd,
        ):
            _verify_retained_media_file(candidate_fd, media_fd, candidate_name, expected_sha256=content_sha256)
    except ValueError:
        return None  # Wrong file type or contents (including size).
    except OSError as exc:
        if exc.errno in {errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.EISDIR}:
            return None
        raise
    return incoming_media / candidate_name


def _retain_legacy_attachment_media(
    storage_path: Path,
    attachment_id: str,
    source_fd: int,
    mime_type: str | None,
    expected_sha256: str,
) -> Path:
    media_name = _retained_media_name(attachment_id, mime_type)
    media_dir = _prepare_retained_media_dir(storage_path)
    with open_directory_within_root(media_dir) as media_fd:
        _retain_media_copy(source_fd, media_fd, media_name, expected_sha256=expected_sha256)
    return media_dir / media_name


def _recover_attachment_record(
    storage_path: Path,
    attachment_id: str,
    raw_payload: dict[str, Any],
    incoming_media: Path,
    *,
    blockers: list[str] | None = None,
    allow_unsaved_relocation: bool = False,
) -> dict[str, Any] | None:
    """Recover a moved copy before treating the old path as a legacy in-place source."""

    def persist(payload: dict[str, Any]) -> bool:
        saved = _persist_attachment_record(storage_path, attachment_id, payload)
        if not saved and blockers is not None:
            blockers.append(f"attachments: could not save {attachment_id}")
        return saved

    try:
        relocated = _relocated_retained_attachment_path(
            raw_payload["local_path"],
            raw_payload.get("content_sha256"),
            incoming_media,
        )
    except OSError as exc:
        if blockers is not None:
            blockers.append(f"attachments: could not verify {attachment_id}")
        logger.warning(
            "Could not verify relocated retained attachment; leaving record for retry",
            attachment_id=attachment_id,
            error=str(exc),
        )
        return None
    if relocated is None:
        return adopt_legacy_attachment(
            _attachment_record_path(storage_path, attachment_id),
            raw_payload,
            retain_media=partial(_retain_legacy_attachment_media, storage_path, attachment_id),
            persist=persist,
            blockers=blockers,
        )

    updated = {**raw_payload, "local_path": str(relocated)}
    # Leave the record for a later load if the write fails, but let retention classify the verified copy.
    return updated if persist(updated) or allow_unsaved_relocation else None


def _is_attachment_kind(kind: object) -> bool:
    return isinstance(kind, str) and kind in {"audio", "file", "image", "video"}


def _load_attachment_payload(  # noqa: PLR0911
    storage_path: Path,
    attachment_id: str,
    *,
    incoming_media: Path | None = None,
    allow_unsaved_relocation: bool = False,
    retained_only: bool = False,
) -> tuple[str, dict[str, Any]] | None:
    """Validate and recover metadata for both lookup and retention."""
    normalized_attachment_id = normalize_attachment_id(attachment_id)
    if normalized_attachment_id is None:
        return None
    record_path = _attachment_record_path(storage_path, normalized_attachment_id)
    if not record_path.is_file():
        return None

    try:
        raw_payload = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        logger.exception("Failed to parse attachment metadata", attachment_id=normalized_attachment_id)
        return None

    if not isinstance(raw_payload, dict):
        return None

    local_path = raw_payload.get("local_path")
    if not _is_attachment_kind(raw_payload.get("kind")) or not isinstance(local_path, str) or not local_path:
        return None
    if incoming_media is None:
        incoming_media = _incoming_media_dir(storage_path.resolve())
    if not _is_retained_attachment_path(local_path, incoming_media=incoming_media):
        if retained_only:
            return None
        raw_payload = _recover_attachment_record(
            storage_path,
            normalized_attachment_id,
            raw_payload,
            incoming_media,
            allow_unsaved_relocation=allow_unsaved_relocation,
        )
        if raw_payload is None:
            return None
    return normalized_attachment_id, raw_payload


def load_attachment(storage_path: Path, attachment_id: str, *, retained_only: bool = False) -> AttachmentRecord | None:
    """Load attachment metadata by ID, skipping relocation and legacy adoption in retained-only mode."""
    loaded = _load_attachment_payload(storage_path, attachment_id, retained_only=retained_only)
    if loaded is None:
        return None
    normalized_attachment_id, raw_payload = loaded

    filename = raw_payload.get("filename")
    mime_type = raw_payload.get("mime_type")
    room_id = raw_payload.get("room_id")
    thread_id = raw_payload.get("thread_id")
    source_event_id = raw_payload.get("source_event_id")
    sender = raw_payload.get("sender")
    event_timestamp = raw_payload.get("event_timestamp")
    size_bytes = raw_payload.get("size_bytes")
    content_sha256 = raw_payload.get("content_sha256")
    created_at = raw_payload.get("created_at")

    return AttachmentRecord(
        attachment_id=normalized_attachment_id,
        local_path=Path(raw_payload["local_path"]),
        kind=raw_payload["kind"],
        filename=filename if isinstance(filename, str) else None,
        mime_type=mime_type if isinstance(mime_type, str) else None,
        room_id=room_id if isinstance(room_id, str) else None,
        thread_id=thread_id if isinstance(thread_id, str) else None,
        source_event_id=source_event_id if isinstance(source_event_id, str) else None,
        sender=sender if isinstance(sender, str) else None,
        event_timestamp=event_timestamp if isinstance(event_timestamp, int) else None,
        size_bytes=size_bytes if isinstance(size_bytes, int) else None,
        content_sha256=content_sha256 if isinstance(content_sha256, str) else None,
        created_at=created_at if isinstance(created_at, str) else None,
    )


def migrate_legacy_attachments(storage_path: Path, *, blockers: list[str] | None = None) -> None:
    """Repair relocated retained records and adopt legacy in-place records at startup."""
    storage_root = storage_path.resolve()
    incoming_media = _incoming_media_dir(storage_root)
    # Reading every record can take minutes on network storage, so ordinary restarts must not repeat a finished scan.
    if attachment_records_checked(storage_root, incoming_media):
        return
    pending: list[str] = []

    def migrate(path: Path) -> bool:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (RecursionError, ValueError):
            return False  # Invalid legacy metadata is left alone.
        if not isinstance(payload, dict) or not _is_attachment_kind(payload.get("kind")):
            return False
        local_path = payload.get("local_path")
        if (
            not isinstance(local_path, str)
            or not local_path
            or _is_retained_attachment_path(local_path, incoming_media=incoming_media)
        ):
            return False
        return (
            _recover_attachment_record(storage_path, path.stem, payload, incoming_media, blockers=pending) is not None
        )

    scanned = migrate_legacy_attachment_records(_attachments_dir(storage_root), migrate=migrate, pending=pending)
    if scanned and not pending:
        mark_attachment_records_checked(storage_root, incoming_media)
    if blockers is not None:
        blockers.extend(pending)


def resolve_attachments(storage_path: Path, attachment_ids: list[str]) -> list[AttachmentRecord]:
    """Resolve a list of attachment IDs into records, preserving order."""
    resolved: list[AttachmentRecord] = []
    seen_ids: set[str] = set()
    for attachment_id in attachment_ids:
        normalized_attachment_id = normalize_attachment_id(attachment_id)
        if normalized_attachment_id is None or normalized_attachment_id in seen_ids:
            continue
        seen_ids.add(normalized_attachment_id)
        record = load_attachment(storage_path, normalized_attachment_id)
        if record is not None:
            resolved.append(record)
    return resolved


def filter_attachments_for_context(
    attachment_records: list[AttachmentRecord],
    *,
    room_id: str,
    thread_id: str | None = None,
    parent_scopes: Collection[tuple[str, str]] = (),
) -> tuple[list[AttachmentRecord], list[str]]:
    """Keep only attachments registered for the current room/thread context, or a forked thread's parents."""
    allowed_parent_scopes = set(parent_scopes)
    allowed_records: list[AttachmentRecord] = []
    rejected_attachment_ids: list[str] = []
    for record in attachment_records:
        if thread_id is None:
            if record.room_id == room_id and record.thread_id is None:
                allowed_records.append(record)
            else:
                rejected_attachment_ids.append(record.attachment_id)
            continue

        if (record.room_id == room_id and record.thread_id == thread_id) or (
            record.room_id is not None
            and record.thread_id is not None
            and (record.room_id, record.thread_id) in allowed_parent_scopes
        ):
            allowed_records.append(record)
        else:
            rejected_attachment_ids.append(record.attachment_id)
    return allowed_records, rejected_attachment_ids


def _load_existing_context_attachment(
    storage_path: Path,
    *,
    room_id: str,
    thread_id: str | None,
    event_id: str,
) -> AttachmentRecord | None:
    existing_record = load_attachment(storage_path, _attachment_id_for_event(event_id))
    if (
        existing_record is not None
        and existing_record.room_id == room_id
        and existing_record.thread_id == thread_id
        and existing_record.local_path.is_file()
    ):
        return existing_record
    return None


def _media_event_from_thread_history_message(
    room_id: str,
    message: ResolvedVisibleMessage,
) -> FileOrVideoMessageEvent | ImageMessageEvent | None:
    content = {key: value for key, value in message.content.items() if isinstance(key, str)}
    # An edit can replace the media, so each visible revision is its own attachment.
    return parse_matrix_media_dispatch_event_source(
        {
            "content": content,
            "event_id": message.visible_event_id,
            "origin_server_ts": message.timestamp,
            "room_id": room_id,
            "sender": message.sender,
            "type": "m.room.message",
        },
    )


async def register_matrix_media_attachment(
    client: nio.AsyncClient,
    storage_path: Path,
    *,
    room_id: str,
    thread_id: str | None,
    event: FileOrVideoMessageEvent | ImageMessageEvent,
    image_bytes: bytes | None = None,
) -> AttachmentRecord | None:
    """Persist an image/file/video Matrix event and register an attachment record."""
    if is_image_message_event(event):
        return await _register_image_attachment(
            client,
            storage_path,
            room_id=room_id,
            thread_id=thread_id,
            event=event,
            image_bytes=image_bytes,
        )
    if is_file_or_video_message_event(event):
        return await _register_file_or_video_attachment(
            client,
            storage_path,
            room_id=room_id,
            thread_id=thread_id,
            event=event,
        )
    msg = f"Expected image, file, or video event, got {type(event).__name__}"
    raise TypeError(msg)


async def _register_thread_history_media_attachment(
    client: nio.AsyncClient,
    storage_path: Path,
    *,
    room_id: str,
    thread_id: str | None,
    event: FileOrVideoMessageEvent | ImageMessageEvent,
    may_download: bool,
) -> tuple[AttachmentRecord | None, bool]:
    """Return the event's attachment record, if any, and whether a download was attempted for it."""
    existing_record = await run_blocking_until_complete(
        partial(
            _load_existing_context_attachment,
            storage_path,
            room_id=room_id,
            thread_id=thread_id,
            event_id=event.event_id,
        ),
    )
    if existing_record is not None:
        return existing_record, False

    failure_key = (str(storage_path), event.event_id)
    retry_at = _failed_history_media_retry_at.get(failure_key)
    if not may_download or (retry_at is not None and retry_at > time.monotonic()):
        return None, False
    record = await register_matrix_media_attachment(
        client,
        storage_path,
        room_id=room_id,
        thread_id=thread_id,
        event=event,
    )
    if record is None:
        _failed_history_media_retry_at[failure_key] = time.monotonic() + _FAILED_HISTORY_MEDIA_RETRY_SECONDS
        _failed_history_media_retry_at.move_to_end(failure_key)
        while len(_failed_history_media_retry_at) > _MAX_FAILED_HISTORY_MEDIA:
            _failed_history_media_retry_at.popitem(last=False)
    else:
        _failed_history_media_retry_at.pop(failure_key, None)
    return record, True


async def register_thread_history_media_attachments(
    client: nio.AsyncClient,
    storage_path: Path,
    *,
    room_id: str,
    thread_id: str | None,
    thread_history: Sequence[ResolvedVisibleMessage],
    parent_scopes: Collection[tuple[str, str]] = (),
) -> list[str]:
    """Register unannotated image/file/video events visible in thread history.

    Media from a forked thread's parents registers under the true parent room and thread it was sent in.
    The turn's download budget goes to the newest media first, so older media
    that keeps failing cannot hold back newer media turn after turn.
    """
    allowed_parent_scopes = set(parent_scopes)
    attachment_ids: list[str] = []
    seen_attachment_ids: set[str] = set()
    downloads = 0
    for message in reversed(thread_history):
        message_room_id = room_id if message.room_id is None else message.room_id
        if message_room_id == room_id and _thread_history_message_in_scope(message, thread_id):
            message_thread_id: str | None = thread_id
        else:
            message_thread_id = next(
                (
                    parent_thread_id
                    for parent_room_id, parent_thread_id in allowed_parent_scopes
                    if parent_room_id == message_room_id and _thread_history_message_in_scope(message, parent_thread_id)
                ),
                None,
            )
            if message_thread_id is None:
                continue
        event = _media_event_from_thread_history_message(message_room_id, message)
        if event is None:
            continue
        attachment_record, downloaded = await _register_thread_history_media_attachment(
            client,
            storage_path,
            room_id=message_room_id,
            thread_id=message_thread_id,
            event=event,
            may_download=downloads < _MAX_HISTORY_MEDIA_DOWNLOADS_PER_TURN,
        )
        downloads += downloaded
        if attachment_record is None or attachment_record.attachment_id in seen_attachment_ids:
            continue
        seen_attachment_ids.add(attachment_record.attachment_id)
        attachment_ids.append(attachment_record.attachment_id)
    return attachment_ids[::-1]


async def resolve_thread_attachment_ids(  # noqa: PLR0911
    client: nio.AsyncClient,
    storage_path: Path,
    *,
    room_id: str,
    thread_id: str,
    thread_root_event: nio.Event | None = None,
    thread_history: Sequence[ResolvedVisibleMessage] = (),
) -> list[str]:
    """Resolve attachment IDs from thread root event metadata or media payload.

    When *thread_root_event* is provided, the ``room_get_event`` round-trip
    is skipped, avoiding duplicate homeserver calls when the caller already
    fetched the root event for image/audio resolution.
    A media root edited in *thread_history* is left to thread-history
    registration, because the root event still holds the original revision.
    """
    started = time.monotonic()
    event_kind = "provided" if thread_root_event is not None else "fetched"

    def finish(attachment_ids: list[str], outcome: str) -> list[str]:
        emit_elapsed_timing(
            "response_payload.resolve_thread_attachment_ids",
            started,
            room_id=room_id,
            thread_id=thread_id,
            outcome=outcome,
            event_kind=event_kind,
            attachment_count=len(attachment_ids),
        )
        return attachment_ids

    if any(
        message.event_id == thread_id
        and message.visible_event_id != thread_id
        and _media_event_from_thread_history_message(room_id, message) is not None
        for message in thread_history
    ):
        return finish([], "edited_media_root")

    event = thread_root_event
    if event is None:
        response = await client.room_get_event(room_id, thread_id)
        if not isinstance(response, nio.RoomGetEventResponse):
            return finish([], "event_fetch_miss")
        event = response.event

    event_attachment_ids = parse_attachment_ids_from_event_source(event.source)
    if event_attachment_ids:
        return finish(event_attachment_ids, "event_metadata")

    # Check for an existing attachment record for any media root (file, video,
    # image, or audio). Audio roots are registered by the voice handler and
    # can be looked up but not re-downloaded here.
    if not is_matrix_media_dispatch_event(event) and not is_audio_message_event(event):
        return finish([], "not_media_root")

    existing_record = await run_blocking_until_complete(
        partial(
            _load_existing_context_attachment,
            storage_path,
            room_id=room_id,
            thread_id=thread_id,
            event_id=event.event_id,
        ),
    )
    if existing_record is not None:
        return finish([existing_record.attachment_id], "existing_record")

    # Audio roots cannot be re-registered here (the voice handler owns that
    # lifecycle), so only existing audio records are returned above.
    record = (
        await register_matrix_media_attachment(
            client,
            storage_path,
            room_id=room_id,
            thread_id=thread_id,
            event=event,
        )
        if is_matrix_media_dispatch_event(event)
        else None
    )
    if record is None:
        return finish([], "no_record")
    return finish([record.attachment_id], "registered_record")


def attachments_for_tool_payload(attachment_records: list[AttachmentRecord]) -> list[dict[str, Any]]:
    """Render attachment records for tool JSON responses."""
    payloads: list[dict[str, Any]] = []
    for record in attachment_records:
        payload = record.to_payload()
        payload["available"] = record.local_path.is_file()
        payloads.append(payload)
    return payloads
