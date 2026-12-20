"""Visible Matrix message projection helpers."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, TypeGuard

import nio
from nio.api import RelationshipType
from nio.responses import Response, verify
from nio.schemas import Schemas

from mindroom.entity_resolution import current_internal_sender_ids
from mindroom.matrix.conversation_hydration import readable_event
from mindroom.matrix.event_info import EventInfo, reply_to_event_id_from_content
from mindroom.matrix.event_types import POLL_START_EVENT_TYPES, is_timeline_event
from mindroom.matrix.message_content import (
    VisibleRoomMessage,
    extract_and_resolve_message,
    extract_edit_body,
    resolve_event_source_content,
)
from mindroom.matrix.polls import (
    PollRelationEvent,
    format_poll_context_summary,
    parse_poll_replacement,
    parse_poll_start_content,
    parse_poll_start_event_content,
)
from mindroom.matrix.sidecar_content import holds_unresolved_sidecar
from mindroom.matrix.visible_body import bundled_visible_body_preview, visible_body_from_event_source
from mindroom.matrix_content_keys import (
    EVENT_NONCE_KEY,
    STREAM_STATUS_KEY,
    THREAD_SUMMARY_CONTENT_KEY,
    UNREADABLE_EDIT_NOTICE,
    UNREADABLE_SIDECAR_NOTICE,
    without_event_nonce,
)
from mindroom.tool_system.events import body_without_tool_markers

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from nio.events import BadEventType

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.polls import PollStart


def is_visible_room_message(event: object) -> TypeGuard[VisibleRoomMessage]:
    """Return whether a server-paginated read treats one parsed event as a visible message.

    Matrix state can use the same type string and must never appear as a message.
    The timeline check uses the base class minus its unknown subtype, rather than a list of
    the children that qualify. That is the whole point of the shape: four
    curated lists of `RoomMessage` subclasses have now each dropped a msgtype
    after shipping -- notices, then emotes at admission, then emotes here, then
    media here -- and a rule that names `nio.RoomMessage` cannot drop the next
    one.

    The exclusion is `RoomMessageUnknown`, the class nio uses for a msgtype it
    cannot type. It carries no `body`, so there is nothing for a read to show
    and nothing for an edit of it to install; letting one in would reach
    ``.body`` on a class that has none and let an untypeable payload rewrite a
    message. Demoting that class is not the same mistake as enumerating
    msgtypes, because the set it describes stays correct as Matrix grows.

    What the read must contain is decided by what the projection keeps, not by
    what can start a turn. `matrix.journal_ingress` splits `m.room.message` into
    `EventKind.MESSAGE` and `EventKind.MEDIA` because those become different
    work, but both project, and ``event_journal.projection.project`` applies
    ``m.replace`` from the relation alone without ever consulting a msgtype. So
    a conversation watched live holds media and media caption edits, and a read
    that skipped either would make that conversation read one way watched and
    another way rebuilt from ``/messages`` -- which is the divergence the
    projection exists to remove.
    """
    return (
        isinstance(event, nio.RoomMessage)
        and not isinstance(event, nio.RoomMessageUnknown)
        and is_timeline_event(event.source)
    )


def is_visible_poll_start_event(event: object) -> TypeGuard[nio.Event]:
    """Recognize a readable poll without treating it as a nio room message."""
    return isinstance(event, nio.Event) and _visible_poll_start(event.source) is not None


def _visible_poll_start(source: Mapping[str, Any]) -> PollStart | None:
    if source.get("type") not in POLL_START_EVENT_TYPES or (event := PollRelationEvent.from_source(source)) is None:
        return None
    return parse_poll_start_event_content(event.content, event.event_type)


def _poll_context_body(start: PollStart, event_id: str, content: Mapping[str, object]) -> str:
    summary = format_poll_context_summary(start, event_id)
    body = content.get("body")
    if isinstance(body, str) and body.endswith(UNREADABLE_EDIT_NOTICE):
        return f"{summary}\n\n{UNREADABLE_EDIT_NOTICE}"
    return summary


@dataclass(slots=True)
class ResolvedVisibleMessage:
    """Canonical visible message state used during history reconstruction."""

    sender: str
    body: str
    timestamp: int
    event_id: str
    content: dict[str, Any]
    thread_id: str | None
    latest_event_id: str
    stream_status: str | None = None
    edited_timestamp: int | None = None
    room_id: str | None = None
    thread_id_known: bool = True
    """Whether ``thread_id`` is a fact about this message rather than an absence of one.

    A message reconstructed from an edit alone has never been read: its thread lives on the
    original event's ``m.relates_to``, which the replacement inherits rather than restates, so no
    window that lacks the original contains it. A replacement that does write a relation into its
    ``m.new_content`` has not supplied it either, because applying ``m.new_content`` ignores every
    relation found there. ``False`` says the placement is unknown, which is not the statement
    ``thread_id=None`` makes - the canonical thread rules call an unavailable original
    indeterminate, never room level.
    """

    original_timestamp_known: bool = True
    """Whether the timestamp came from the original rather than from an edit alone."""

    original_is_summary: bool = False
    original_content_known: bool = True
    """Whether we saw the original content, rather than only the latest replacement."""

    event_type: str = "m.room.message"
    """The logical event's original cleartext wire type, which replacements cannot change."""

    def __post_init__(self) -> None:
        """Keep the ordinary visible message separate from its private wire proof."""
        self.content = without_event_nonce(self.content)

    @classmethod
    def from_message_data(
        cls,
        message_data: dict[str, Any],
        *,
        thread_id: str | None,
        latest_event_id: str,
        event_type: str = "m.room.message",
    ) -> ResolvedVisibleMessage:
        """Build a resolved visible message from extracted message data."""
        start = parse_poll_start_content(message_data["content"], event_type)
        message = cls(
            sender=message_data["sender"],
            body=_poll_context_body(start, message_data["event_id"], message_data["content"])
            if start
            else message_data.get("body", ""),
            timestamp=message_data["timestamp"],
            event_id=message_data["event_id"],
            content=message_data["content"],
            thread_id=thread_id,
            latest_event_id=latest_event_id,
            original_is_summary=THREAD_SUMMARY_CONTENT_KEY in message_data["content"],
            event_type=event_type,
        )
        message.refresh_stream_status()
        return message

    @classmethod
    def synthetic(
        cls,
        *,
        sender: str,
        body: str,
        event_id: str,
        timestamp: int = 0,
        content: dict[str, Any] | None = None,
        thread_id: str | None = None,
        room_id: str | None = None,
    ) -> ResolvedVisibleMessage:
        """Build a synthetic visible message for non-Matrix history inputs."""
        message = cls(
            sender=sender,
            body=body,
            timestamp=timestamp,
            event_id=event_id,
            content=content or {"body": body},
            thread_id=thread_id,
            latest_event_id=event_id,
            room_id=room_id,
            original_is_summary=content is not None and THREAD_SUMMARY_CONTENT_KEY in content,
        )
        message.refresh_stream_status()
        return message

    def refresh_stream_status(self) -> None:
        """Refresh normalized stream status from message content."""
        self.stream_status = _stream_status_from_content(self.content)

    def apply_edit(
        self,
        *,
        body: str,
        timestamp: int,
        latest_event_id: str,
        content: dict[str, Any] | None,
    ) -> None:
        """Apply the newest visible edit state to this message.

        ``thread_id`` is deliberately absent. Applying ``m.new_content`` keeps the original event's
        relation and ignores every ``m.relates_to`` written inside the replacement, so an edit has
        nothing to say about where the message it edits lives. Letting one speak would let anyone
        who can send an edit drag a known message into a thread of their choosing.

        ``timestamp`` deliberately stays the original event's. It is the thread's ordering key, and
        an edit is a correction to a message rather than a new position in the conversation - a
        reply from an hour ago does not become the newest thing in the room because its author
        fixed a typo. It also has to stay immutable for the collapsed read to agree with the raw
        read: the query orders by the original timestamp, so a fold that moved edited messages to
        the end would disagree with it about the order of the thread itself. The edit's own time
        is kept separately for callers that want it.
        """
        self.body = (
            _poll_context_body(start, self.event_id, content)
            if content is not None and (start := parse_poll_start_content(content, self.event_type)) is not None
            else body
        )
        self.edited_timestamp = timestamp
        self.latest_event_id = latest_event_id
        if content is not None:
            self.content = without_event_nonce(content)
        self.refresh_stream_status()

    @property
    def is_poll(self) -> bool:
        """Whether this message is a native poll shown only as passive context."""
        return self.event_type in POLL_START_EVENT_TYPES

    @property
    def visible_event_id(self) -> str:
        """Return the event ID for the currently visible event state."""
        return self.latest_event_id

    @property
    def reply_to_event_id(self) -> str | None:
        """Return the explicit reply target encoded on the visible content."""
        return reply_to_event_id_from_content(self.content)

    def to_dict(self) -> dict[str, Any]:
        """Convert the resolved message back to the public dictionary shape."""
        message_data: dict[str, Any] = {
            "sender": self.sender,
            "body": self.body,
            "timestamp": self.timestamp,
            "event_id": self.event_id,
            "content": self.content,
            # An unplaced message reports that its thread is unknown instead of reporting no
            # thread. A reader told a threaded reply sits at room level answers it in the room,
            # outside the thread it belongs to.
            **({"thread_id": self.thread_id} if self.thread_id_known else {"thread_id_unknown": True}),
            "latest_event_id": self.latest_event_id,
        }
        # "timestamp" is the creation time that orders the message; an edit's own time is a
        # separate fact, reported only when the message was edited.
        if self.edited_timestamp is not None:
            message_data["edited_timestamp"] = self.edited_timestamp
        msgtype = self.content.get("msgtype")
        if isinstance(msgtype, str) and msgtype != "m.text":
            message_data["msgtype"] = msgtype
        if self.stream_status is not None:
            message_data["stream_status"] = self.stream_status
        return message_data


def trusted_visible_sender_ids(
    config: Config,
    runtime_paths: RuntimePaths,
) -> frozenset[str]:
    """Return the trusted internal senders for high-level Matrix read helpers."""
    return current_internal_sender_ids(config, runtime_paths)


def _resolved_trusted_sender_ids(
    config: Config,
    runtime_paths: RuntimePaths,
    trusted_sender_ids: Collection[str] | None,
) -> Collection[str]:
    """Reuse one caller-provided trust set or derive it from the current runtime."""
    if trusted_sender_ids is not None:
        return trusted_sender_ids
    return trusted_visible_sender_ids(config, runtime_paths)


async def extract_visible_edit_body(
    event_source: dict[str, Any],
    client: nio.AsyncClient | None = None,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
) -> tuple[str | None, dict[str, Any] | None]:
    """Extract one visible edit body using runtime-derived sender trust."""
    return await extract_edit_body(
        event_source,
        client,
        trusted_sender_ids=trusted_visible_sender_ids(config, runtime_paths),
    )


async def resolve_visible_event_source(
    event_source: Mapping[str, Any],
    client: nio.AsyncClient | None = None,
    *,
    fallback_body: str,
    config: Config,
    runtime_paths: RuntimePaths,
    trusted_sender_ids: Collection[str] | None = None,
) -> tuple[dict[str, Any], str]:
    """Resolve one event source plus its canonical visible body from runtime config."""
    normalized_event_source = {key: value for key, value in event_source.items() if isinstance(key, str)}
    resolved_event_source = await resolve_event_source_content(normalized_event_source, client)
    return resolved_event_source, visible_body_from_event_source(
        resolved_event_source,
        fallback_body,
        trusted_sender_ids=_resolved_trusted_sender_ids(config, runtime_paths, trusted_sender_ids),
    )


def message_preview(body: object, max_length: int = 120) -> str:
    """Return one compact visible-body preview."""
    if not isinstance(body, str):
        return ""
    compact = " ".join(body.split())
    if len(compact) <= max_length:
        return compact
    return f"{compact[: max_length - 3].rstrip()}..."


def bundled_replacement_candidates(event_source: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return bundled replacement candidates in preference order.

    ``latest_event`` before ``event`` is the order that is correct when they
    differ. ``event`` is whichever replacement the server chose to bundle;
    ``latest_event`` is the statement that this is the most recent one, which
    is the question a reader is asking. The bare aggregation is last because it
    is a stub rather than an event and only sometimes carries enough to parse.

    Whether a candidate may be trusted is not decided here: the caller validates
    each candidate's sender and skips the ones it cannot use.
    """
    candidates: list[dict[str, Any]] = []
    unsigned = event_source.get("unsigned")
    for container in (unsigned, event_source):
        if not isinstance(container, Mapping):
            continue
        relations = container.get("m.relations")
        if not isinstance(relations, Mapping):
            continue
        replacement = relations.get("m.replace")
        if not isinstance(replacement, Mapping):
            continue
        for candidate in (
            replacement.get("latest_event"),
            replacement.get("event"),
            replacement,
        ):
            if isinstance(candidate, Mapping) and is_timeline_event(candidate):
                candidates.extend(
                    [{key: value for key, value in candidate.items() if isinstance(key, str)}],
                )
    return candidates


async def _bundled_replacement_body(
    event_source: Mapping[str, Any],
    *,
    client: nio.AsyncClient,
    config: Config,
    runtime_paths: RuntimePaths,
    trusted_sender_ids: Collection[str] | None = None,
    allows_timestamp: Callable[[object], Awaitable[bool]] | None = None,
) -> str | None:
    """Return one canonical bundled replacement body using runtime-derived sender trust."""
    trusted_sender_ids = _resolved_trusted_sender_ids(config, runtime_paths, trusted_sender_ids)
    event_type = event_source.get("type")
    if not isinstance(event_type, str):
        return None
    for candidate in bundled_replacement_candidates(event_source):
        if candidate.get("type") != event_type or (
            allows_timestamp is not None and not await allows_timestamp(candidate.get("origin_server_ts"))
        ):
            continue
        resolved_candidate = await resolve_event_source_content(candidate, client)
        body = bundled_visible_body_preview(
            resolved_candidate,
            trusted_sender_ids=trusted_sender_ids,
        )
        if body is not None:
            new_content = resolved_candidate.get("content", {}).get("m.new_content")
            return body_without_tool_markers(body, new_content) if isinstance(new_content, dict) else body
    return None


def _room_message_fallback_body(event: nio.Event | nio.BadEvent) -> str:
    """Return one best-effort Matrix body for a room message event."""
    if is_visible_room_message(event):
        return event.body
    event_source = event.source if isinstance(event.source, dict) else {}
    content = event_source.get("content")
    if isinstance(content, dict):
        body = content.get("body")
        if isinstance(body, str):
            return body
    return ""


def _decrypt_wire_event_source(
    client: nio.AsyncClient,
    event_source: Mapping[str, Any],
    room_id: str | None = None,
) -> dict[str, Any] | None:
    """Return one wire event source in the clear, decrypting Megolm locally when keys exist."""
    if not is_timeline_event(event_source):
        return None
    source = dict(event_source)
    if source.get("type") != "m.room.encrypted":
        return source
    if not source.get("room_id"):
        if not room_id:
            return None
        source["room_id"] = room_id
    elif room_id is not None and source["room_id"] != room_id:
        return None
    decrypted = readable_event(client, nio.Event.parse_event(source))
    return decrypted.source if decrypted is not None and is_timeline_event(decrypted.source) else None


def has_redaction_marker(source: Mapping[str, Any]) -> bool:
    """Recognize a Matrix redaction marker on a wire event or in its unsigned metadata."""
    unsigned = source.get("unsigned")
    return "redacted_because" in source or (isinstance(unsigned, dict) and "redacted_because" in unsigned)


def room_timeline_event_source(event: nio.Event | BadEventType, room_id: str) -> dict[str, Any] | None:
    """Return the source of a non-redacted timeline event bound to the requested room."""
    source = event.source
    if (
        not isinstance(source, dict)
        or source.get("room_id", room_id) != room_id
        or not is_timeline_event(source)
        or has_redaction_marker(source)
    ):
        return None
    return source


def decrypt_bundled_replacement(
    client: nio.AsyncClient,
    raw_source: Mapping[str, Any],
    *,
    sender: str,
    event_type: str = "m.room.message",
    event_id: str | None = None,
    room_id: str | None = None,
    poll_root: PollRelationEvent | None = None,
) -> tuple[dict[str, Any] | None, bool]:
    """Return ``(edit_source, unreadable)`` for the newest same-sender, same-type bundled edit."""
    for candidate in bundled_replacement_candidates(raw_source):
        if (
            candidate.get("sender") != sender
            or (room_id is not None and candidate.get("room_id", room_id) != room_id)
            or has_redaction_marker(candidate)
        ):
            continue
        resolved = _decrypt_wire_event_source(client, candidate, room_id)
        if resolved is None:
            return None, True
        if resolved.get("type") != event_type:
            continue
        if event_type in POLL_START_EVENT_TYPES:
            if (
                poll_root is not None
                and (edit := PollRelationEvent.from_source(resolved)) is not None
                and parse_poll_replacement(poll_root, edit) is not None
            ):
                return resolved, False
            continue
        content = resolved.get("content")
        if not isinstance(content, dict):
            continue
        relates = content.get("m.relates_to")
        if isinstance(relates, dict) and (
            relates.get("rel_type") != "m.replace" or (event_id is not None and relates.get("event_id") != event_id)
        ):
            continue
        if isinstance(content.get("m.new_content"), dict):
            return resolved, False
    return None, False


def decrypt_event_with_edit(
    client: nio.AsyncClient,
    raw: Mapping[str, Any],
    *,
    room_id: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None] | None:
    """Decrypt one wire event source and its newest same-sender bundled ``m.replace`` edit."""
    decrypted = _decrypt_wire_event_source(client, raw, room_id)
    if decrypted is None:
        return None
    sender = raw.get("sender")
    event_type = decrypted.get("type")
    if not isinstance(sender, str) or not isinstance(event_type, str):
        return decrypted, None
    event_id = decrypted.get("event_id") or raw.get("event_id")
    edit, unreadable = decrypt_bundled_replacement(
        client,
        raw,
        sender=sender,
        event_type=event_type,
        event_id=event_id if isinstance(event_id, str) else None,
        room_id=room_id,
        poll_root=PollRelationEvent.from_source(decrypted) if event_type in POLL_START_EVENT_TYPES else None,
    )
    if unreadable:
        return None
    return decrypted, edit


def _resolved_poll_message(
    root: dict[str, Any],
    edit: dict[str, Any] | None,
    room_id: str,
) -> ResolvedVisibleMessage | None:
    if (start := _visible_poll_start(root)) is None:
        return None
    info = EventInfo.from_event(root)
    if info.is_edit:
        return None
    message = ResolvedVisibleMessage.from_message_data(
        {
            "sender": root["sender"],
            "timestamp": root["origin_server_ts"],
            "event_id": root["event_id"],
            "content": root["content"],
        },
        thread_id=info.thread_id,
        latest_event_id=root["event_id"],
        event_type=start.event_type,
    )
    message.room_id = room_id
    if edit is not None:
        message.apply_edit(
            body="",
            timestamp=edit["origin_server_ts"],
            latest_event_id=edit["event_id"],
            content=edit["content"]["m.new_content"],
        )
    return message


def resolve_latest_visible_polls(
    events: Sequence[nio.Event | BadEventType],
    client: nio.AsyncClient,
    room_id: str,
) -> dict[str, ResolvedVisibleMessage]:
    """Fold a room page's readable poll starts and their standalone and bundled edits."""
    roots: dict[str, tuple[PollRelationEvent, dict[str, Any]]] = {}
    edits: dict[str, list[tuple[PollRelationEvent, dict[str, Any]]]] = {}
    for event in events:
        if (
            (source := room_timeline_event_source(event, room_id)) is None
            or source.get("type") not in POLL_START_EVENT_TYPES
            or (poll := PollRelationEvent.from_source(source)) is None
        ):
            continue
        info = EventInfo.from_event(source)
        if not info.is_edit:
            roots.setdefault(poll.event_id, (poll, source))
        elif info.original_event_id is not None:
            edits.setdefault(info.original_event_id, []).append((poll, source))

    messages: dict[str, ResolvedVisibleMessage] = {}
    for root, source in roots.values():
        edit, unreadable = decrypt_bundled_replacement(
            client,
            source,
            sender=root.sender,
            event_type=root.event_type,
            room_id=room_id,
            poll_root=root,
        )
        if unreadable:
            continue
        for candidate, candidate_source in edits.get(root.event_id, ()):
            if (edit is None or candidate.order > (edit["origin_server_ts"], edit["event_id"])) and (
                parse_poll_replacement(root, candidate) is not None
            ):
                edit = candidate_source
        if (message := _resolved_poll_message(source, edit, room_id)) is not None:
            messages[root.event_id] = message
    return messages


async def thread_root_body_preview(
    event: nio.Event | nio.BadEvent,
    *,
    client: nio.AsyncClient,
    config: Config,
    runtime_paths: RuntimePaths,
    trusted_sender_ids: Collection[str] | None = None,
    room_id: str | None = None,
    allows_timestamp: Callable[[object], Awaitable[bool]] | None = None,
) -> str:
    """Return the canonical preview body for one thread root event."""
    trusted_sender_ids = _resolved_trusted_sender_ids(config, runtime_paths, trusted_sender_ids)
    raw_source = event.source if isinstance(event.source, dict) else {}
    if not is_timeline_event(raw_source):
        return ""
    replacement_source: Mapping[str, Any] = raw_source
    if isinstance(event, nio.MegolmEvent):
        if (
            raw_source.get("type") != "m.room.encrypted"
            or (decrypted := decrypt_event_with_edit(client, raw_source, room_id=room_id)) is None
        ):
            return "[encrypted]"
        event_source, edit = decrypted
        replacement_source = {"type": event_source.get("type"), "unsigned": {"m.relations": {"m.replace": edit}}}
        fallback_body = (event_source.get("content") or {}).get("body", "")
    else:
        event_source = raw_source
        fallback_body = _room_message_fallback_body(event)
    if event_source.get("type") in POLL_START_EVENT_TYPES:
        if (start := _visible_poll_start(event_source)) is None:
            return ""
        poll_id = event_source["event_id"]
        edit, _ = decrypt_bundled_replacement(
            client,
            replacement_source,
            sender=event_source["sender"],
            event_type=start.event_type,
            event_id=poll_id,
            room_id=room_id,
            poll_root=PollRelationEvent.from_source(event_source),
        )
        if edit is not None and (allows_timestamp is None or await allows_timestamp(edit["origin_server_ts"])):
            start = parse_poll_start_content(edit["content"]["m.new_content"], start.event_type) or start
        return message_preview(format_poll_context_summary(start, poll_id))
    replacement_body = await _bundled_replacement_body(
        replacement_source,
        client=client,
        config=config,
        runtime_paths=runtime_paths,
        trusted_sender_ids=trusted_sender_ids,
        allows_timestamp=allows_timestamp,
    )
    if replacement_body is not None:
        return message_preview(replacement_body)
    resolved_event_source, visible_body = await resolve_visible_event_source(
        event_source,
        client,
        fallback_body=fallback_body if isinstance(fallback_body, str) else "",
        config=config,
        runtime_paths=runtime_paths,
        trusted_sender_ids=trusted_sender_ids,
    )
    content = resolved_event_source.get("content")
    return message_preview(
        body_without_tool_markers(visible_body, content) if isinstance(content, dict) else visible_body,
    )


def replace_visible_message(
    message: ResolvedVisibleMessage,
    *,
    sender: str | None = None,
    body: str | None = None,
) -> ResolvedVisibleMessage:
    """Return one visible-message copy while keeping body/content coherent."""
    updates: dict[str, str | dict[str, Any]] = {}
    if sender is not None:
        updates["sender"] = sender
    if body is not None:
        updates["body"] = body
        updates["content"] = {**message.content, "body": body}
    return replace(message, **updates)


def _stream_status_from_content(content: dict[str, Any] | None) -> str | None:
    """Extract persisted stream status from message content when present."""
    if content is None:
        return None
    status = content.get(STREAM_STATUS_KEY)
    return status if isinstance(status, str) else None


def _edit_candidate_is_newer(
    candidate: VisibleRoomMessage,
    current: VisibleRoomMessage,
) -> bool:
    """Return whether one replacement candidate outranks another from the same sender.

    Timestamp then event ID is the Matrix rule and decides every real comparison, so it is checked
    first and alone. The payload terms exist only for the case those two tie, which means two
    payloads claiming the same event ID - one event observed both bundled and standalone, with the
    copies disagreeing. Ordering on the payload rather than on arrival keeps a reconstruction from
    depending on which copy the scan saw first, and prefers the copy carrying replacement content
    over an abridged one.

    Serialization is deferred into that tie because streaming emits tens to hundreds of
    replacements per response and each is compared against its bucket's running winner; doing it
    eagerly would put a JSON dump of every edit payload on the event loop.

    Deliberately not shared with ``event_journal.projection.is_newer_revision``, which orders the
    live projection and hydration on the same ``(origin_server_ts, event_id)`` key and stops there.
    The extra terms are not an improvement that rule is missing; they answer a question only this
    reader is asked. Two payloads for one event ID is one event observed both bundled under
    ``unsigned`` and standalone in the same page, and this scan is the only thing that merges those
    two sources. Admission conflicts on the ``(principal_id, event_id)`` primary key and returns
    before the projection is touched, and both hydration walks read standalone events from server
    pagination, so no writer on that side can present the pair. Giving that rule these terms would
    buy nothing and would put the serialization above on the admission path instead.
    """
    if (candidate.server_timestamp, candidate.event_id) != (current.server_timestamp, current.event_id):
        return (candidate.server_timestamp, candidate.event_id) > (current.server_timestamp, current.event_id)
    return _edit_payload_rank(candidate) > _edit_payload_rank(current)


def _edit_payload_rank(event: VisibleRoomMessage) -> tuple[bool, int, str]:
    """Return the content-derived tiebreak for two payloads claiming one event ID."""
    content = event.source.get("content") if isinstance(event.source, dict) else None
    normalized_content = content if isinstance(content, dict) else {}
    serialized_content = json.dumps(normalized_content, sort_keys=True, separators=(",", ":"))
    return (
        isinstance(normalized_content.get("m.new_content"), dict),
        len(serialized_content),
        serialized_content,
    )


@dataclass(slots=True)
class _EditCandidates:
    """Replacement candidates among raw message events, kept per original and per sender.

    Matrix replacement events are only legitimate from the sender of the event they replace, but
    raw timeline events carry no homeserver-applied bundled relations, so nothing upstream has
    applied that rule. Candidates are therefore kept per sender
    and the sender check is applied when an edit is matched to its original, which is the first
    point where the original's sender is known. Keeping only a single global newest candidate
    would let one foreign edit hide the newest legitimate one.
    """

    _by_original_and_sender: dict[str, dict[str, VisibleRoomMessage]] = field(
        default_factory=dict,
    )

    def record(
        self,
        event: VisibleRoomMessage,
        *,
        event_info: EventInfo,
    ) -> bool:
        """Track one replacement candidate, returning whether the event was an edit at all.

        Only the replacement event is kept. The thread its ``m.new_content`` names is not: Matrix
        applies ``m.new_content`` by keeping the original event's relation and ignoring every
        ``m.relates_to`` written inside the replacement, so that value places nothing, proves no
        membership, and is not evidence that the edit belongs to any particular read.
        """
        if not (event_info.is_edit and event_info.original_event_id):
            return False

        by_sender = self._by_original_and_sender.setdefault(event_info.original_event_id, {})
        current = by_sender.get(event.sender)
        if current is None or _edit_candidate_is_newer(event, current):
            by_sender[event.sender] = event
        return True

    def _original_event_ids(self) -> list[str]:
        """Return every original event ID some candidate claims to replace."""
        return list(self._by_original_and_sender)

    def _winner_for(
        self,
        original_event_id: str,
        *,
        sender: str | None,
    ) -> VisibleRoomMessage | None:
        """Return the newest legitimate replacement for one original.

        ``sender`` is the original's sender, or ``None`` when the original was never seen. An
        unseen original cannot be impersonated - the synthesized message carries the edit's own
        sender - so the newest candidate across senders wins in that case only.
        """
        by_sender = self._by_original_and_sender.get(original_event_id)
        if not by_sender:
            return None
        if sender is not None:
            return by_sender.get(sender)
        newest = next(iter(by_sender.values()))
        for candidate in by_sender.values():
            if _edit_candidate_is_newer(candidate, newest):
                newest = candidate
        return newest


async def _apply_latest_edits_to_messages(
    client: nio.AsyncClient | None,
    *,
    messages_by_event_id: dict[str, ResolvedVisibleMessage],
    edit_candidates: _EditCandidates,
    trusted_sender_ids: Collection[str] = (),
) -> None:
    """Apply latest edits to message records, reconstructing originals that were never seen."""
    for original_event_id in edit_candidates._original_event_ids():
        existing_message = messages_by_event_id.get(original_event_id)
        edit_event = edit_candidates._winner_for(
            original_event_id,
            sender=None if existing_message is None else existing_message.sender,
        )
        # A replacement from anyone but the original's sender is not an edit of that message.
        if edit_event is None:
            continue

        edited_body, edited_content = await extract_edit_body(
            edit_event.source,
            client,
            trusted_sender_ids=trusted_sender_ids,
        )
        if edited_body is None:
            continue

        if existing_message is not None:
            existing_message.apply_edit(
                body=edited_body,
                timestamp=edit_event.server_timestamp,
                latest_event_id=edit_event.event_id,
                content=edited_content,
            )
            continue

        # Everything this message is made of came from the replacement, because the message it
        # replaces is outside the window. Matrix keeps an edited message's thread on the original
        # alone - a replacement inherits the relation rather than restating it, and applying
        # ``m.new_content`` ignores any relation written inside it - so nothing here can place this
        # message, whether or not the edit named a thread. The placement stays unknown until the
        # original event or another authoritative source is read, which is not the same statement
        # as room level.
        #
        # The revision's time stands in for a creation time nothing here can see, and is reported
        # as the edit time as well, so a reader can tell that this message's position is a
        # revision's rather than the original's.
        synthesized_message = ResolvedVisibleMessage(
            sender=edit_event.sender,
            body=edited_body,
            timestamp=edit_event.server_timestamp,
            event_id=original_event_id,
            content=edited_content if edited_content is not None else {},
            thread_id=None,
            latest_event_id=edit_event.event_id,
            edited_timestamp=edit_event.server_timestamp,
            thread_id_known=False,
            original_timestamp_known=False,
            original_content_known=False,
        )
        synthesized_message.refresh_stream_status()
        messages_by_event_id[original_event_id] = synthesized_message


async def resolve_latest_visible_messages(
    events: Sequence[VisibleRoomMessage],
    client: nio.AsyncClient,
    *,
    trusted_sender_ids: Collection[str] = (),
) -> dict[str, ResolvedVisibleMessage]:
    """Resolve the latest visible message state by original event ID for a set of message events."""
    messages_by_event_id: dict[str, ResolvedVisibleMessage] = {}
    edit_candidates = _EditCandidates()

    for event in events:
        event_info = EventInfo.from_event(event.source)
        if edit_candidates.record(event, event_info=event_info):
            continue

        if event.event_id in messages_by_event_id:
            continue

        message_data = await extract_and_resolve_message(
            event,
            client,
            trusted_sender_ids=trusted_sender_ids,
        )
        messages_by_event_id[event.event_id] = ResolvedVisibleMessage.from_message_data(
            message_data,
            thread_id=event_info.thread_id,
            latest_event_id=event.event_id,
        )

    await _apply_latest_edits_to_messages(
        client,
        messages_by_event_id=messages_by_event_id,
        edit_candidates=edit_candidates,
        trusted_sender_ids=trusted_sender_ids,
    )
    return messages_by_event_id


@dataclass
class RawRoomEventResponse(Response):
    """A point read that does not let nio replace Megolm events during response handling."""

    event: nio.Event | BadEventType

    @classmethod
    @verify(Schemas.room_event, nio.RoomGetEventError, pass_arguments=False)
    def from_dict(cls, parsed_dict: dict[str, Any], room_id: str) -> RawRoomEventResponse | nio.RoomGetEventError:
        """Keep the original wire event and any bundled relations."""
        event = nio.Event.parse_event(parsed_dict)
        if isinstance(event, nio.MegolmEvent):
            event.room_id = room_id
        return cls(event)


# Both ceilings are required: a homeserver may return empty pages with advancing cursors.
_MAX_REPLACEMENT_PAGES = 32
_MAX_REPLACEMENTS = 1000


@dataclass
class _RawReplacementPage(Response):
    """Keep the wire rows and pagination token without nio filtering or decrypting them."""

    rows: list[dict[str, Any]]
    next_batch: str | None

    @classmethod
    def from_dict(cls, data: object) -> _RawReplacementPage | None:
        if not isinstance(data, dict) or not isinstance(rows := data.get("chunk"), list):
            return None
        cursor = data.get("next_batch")
        if ("next_batch" in data and (not isinstance(cursor, str) or not cursor)) or not all(
            isinstance(row, dict) for row in rows
        ):
            return None
        return cls(rows, cursor)


async def _read_direct_replacements(
    client: nio.AsyncClient,
    room_id: str,
    event_id: str,
) -> list[dict[str, Any]] | None:
    """Require exhaustion of a bounded, direct m.replace listing."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    cursor = None
    for _ in range(_MAX_REPLACEMENT_PAGES):
        method, path = nio.Api.room_get_event_relations(
            client.access_token,
            room_id,
            event_id,
            rel_type=RelationshipType.replacement,
            paginate_from=cursor,
            limit=100,
        )
        page = await client._send(_RawReplacementPage, method, path)
        if not isinstance(page, _RawReplacementPage) or len(rows) + len(page.rows) > _MAX_REPLACEMENTS:
            return None
        rows.extend(page.rows)
        cursor = page.next_batch
        if cursor is None:
            return rows
        if cursor in seen:
            return None
        seen.add(cursor)
    return None


def _strict_wire_row(row: Mapping[str, Any], room_id: str) -> bool:
    return (
        row.get("room_id", room_id) == room_id
        and is_timeline_event(row)
        and isinstance(event_id := row.get("event_id"), str)
        and event_id.startswith("$")
        and len(event_id) > 1
        and isinstance(row.get("sender"), str)
        and bool(row["sender"])
        and type(row.get("origin_server_ts")) is int
        and row["origin_server_ts"] >= 0
        and isinstance(row.get("type"), str)
        and isinstance(row.get("content"), dict)
        and ("unsigned" not in row or isinstance(row["unsigned"], dict))
    )


def _strict_replacement_event(
    client: nio.AsyncClient,
    room_id: str,
    row: dict[str, Any],
    original: VisibleRoomMessage,
    *,
    encrypted: bool,
) -> VisibleRoomMessage | None:
    if (
        has_redaction_marker(row)
        or row["type"] != ("m.room.encrypted" if encrypted else "m.room.message")
        or (encrypted and EVENT_NONCE_KEY in row["content"])
    ):
        return None
    raw_relation = EventInfo.from_event(row)
    if raw_relation.original_event_id != original.event_id:
        return None
    clear = _decrypt_wire_event_source(client, row, room_id)
    if (
        clear is None
        or not _strict_wire_row(clear, room_id)
        or has_redaction_marker(clear)
        or clear["event_id"] != row["event_id"]
        or clear["sender"] != row["sender"]
        or clear["origin_server_ts"] != row["origin_server_ts"]
        or clear["type"] != "m.room.message"
        or EventInfo.from_event(clear).original_event_id != original.event_id
        or not isinstance(clear["content"].get("m.new_content"), dict)
        or (encrypted and EVENT_NONCE_KEY in clear["content"]["m.new_content"])
    ):
        return None
    event = nio.Event.parse_event(clear)
    return event if is_visible_room_message(event) else None


@dataclass(frozen=True, slots=True)
class VerifiedMessageRead:
    """One live message fold plus original wire placement and private ciphertext evidence."""

    message: ResolvedVisibleMessage = field(repr=False)
    can_be_thread_root: bool
    original_nonce: object = field(repr=False)
    revision_nonce: object = field(repr=False)


def _is_inline_text_source(event: dict[str, Any]) -> bool:
    content = event.get("content")
    return (
        event.get("type") == "m.room.message"
        and isinstance(content, dict)
        and content.get("msgtype") == "m.text"
        and not holds_unresolved_sidecar(content)
    )


async def read_verified_message(
    client: nio.AsyncClient,
    room_id: str,
    event_id: str,
    *,
    encrypted: bool,
    inline_text_only: bool = False,
) -> VerifiedMessageRead | None:
    """Prove a live message and its newest same-sender edit without cached history or downgraded wire rows."""
    method, path = nio.Api.room_get_event(client.access_token, room_id, event_id)
    response = await client._send(RawRoomEventResponse, method, path, response_data=(room_id,))
    if not isinstance(response, RawRoomEventResponse):
        return None
    raw = room_timeline_event_source(response.event, room_id)
    if (
        raw is None
        or not _strict_wire_row(raw, room_id)
        or raw["event_id"] != event_id
        or raw["type"] != ("m.room.encrypted" if encrypted else "m.room.message")
        or (encrypted and EVENT_NONCE_KEY in raw["content"])
        or not (decrypted := decrypt_event_with_edit(client, raw, room_id=room_id))
    ):
        return None
    clear, bundled = decrypted
    original = nio.Event.parse_event(clear)
    if (
        not _strict_wire_row(clear, room_id)
        or has_redaction_marker(clear)
        or not is_visible_room_message(original)
        or original.event_id != event_id
        or original.sender != raw["sender"]
        or original.server_timestamp != raw["origin_server_ts"]
        or (inline_text_only and not _is_inline_text_source(clear))
    ):
        return None
    info = EventInfo.from_event(clear)
    relation = clear["content"].get("m.relates_to", {})
    if (
        info.is_edit
        or not isinstance(relation, dict)
        or ("rel_type" in relation and not isinstance(relation["rel_type"], str))
        or (info.is_thread and (not info.thread_id or not info.thread_id.startswith("$") or info.thread_id == event_id))
        or (encrypted and raw["content"].get("m.relates_to", {}) != relation)
    ):
        return None
    if (relations := await _read_direct_replacements(client, room_id, event_id)) is None:
        return None
    return await _fold_verified_message(client, room_id, original, info, bundled, relations, encrypted=encrypted)


def _bundle_agrees_with_direct_edit(bundle: dict[str, Any], direct: VisibleRoomMessage | None) -> bool:
    return direct is not None and all(
        bundle.get(key) == direct.source.get(key) for key in ("sender", "type", "origin_server_ts", "content")
    )


async def _fold_verified_message(
    client: nio.AsyncClient,
    room_id: str,
    original: VisibleRoomMessage,
    info: EventInfo,
    bundled: dict[str, Any] | None,
    relations: list[dict[str, Any]],
    *,
    encrypted: bool,
) -> VerifiedMessageRead | None:
    edits: dict[str, VisibleRoomMessage] = {}
    seen = {original.event_id}
    for row in relations:
        if not _strict_wire_row(row, room_id) or row["event_id"] in seen:
            return None
        seen.add(row["event_id"])
        if row["sender"] != original.sender:
            continue
        if not encrypted and row["type"] not in ("m.room.message", "m.room.encrypted"):
            continue  # Matrix does not apply a replacement of a different event type.
        if (event := _strict_replacement_event(client, room_id, row, original, encrypted=encrypted)) is None:
            return None
        edits[event.event_id] = event
    if bundled is not None and not _bundle_agrees_with_direct_edit(bundled, edits.get(bundled.get("event_id"))):
        return None  # Never claim exhaustion when the point read disagrees with the listing.
    newest = max(edits.values(), key=lambda event: (event.server_timestamp, event.event_id), default=original)
    message = (await resolve_latest_visible_messages([original, *edits.values()], client)).get(original.event_id)
    if (
        message is None
        or message.latest_event_id != newest.event_id
        or message.body.endswith(
            (UNREADABLE_SIDECAR_NOTICE, UNREADABLE_EDIT_NOTICE),
        )
    ):
        return None
    message.room_id = room_id
    return VerifiedMessageRead(
        message,
        info.can_be_thread_root,
        original.source["content"].get(EVENT_NONCE_KEY),
        newest.source["content"].get(EVENT_NONCE_KEY),
    )


async def _read_visible_message(
    client: nio.AsyncClient,
    room_id: str,
    event_id: str,
    *,
    inline_text_only: bool,
) -> ResolvedVisibleMessage | None:
    """Read one optional visible message, folding the same-sender replacement bundled by Matrix."""
    try:
        method, path = nio.Api.room_get_event(client.access_token, room_id, event_id)
        response = await client._send(RawRoomEventResponse, method, path, response_data=(room_id,))
        if not isinstance(response, RawRoomEventResponse):
            return None
        original = room_timeline_event_source(response.event, room_id)
        if (
            original is None
            or not (resolved := decrypt_event_with_edit(client, original, room_id=room_id))
            or (inline_text_only and not _is_inline_text_source(resolved[0]))
        ):
            return None
        root, edit = resolved
        if root.get("type") in POLL_START_EVENT_TYPES:
            return _resolved_poll_message(root, edit, room_id) if root.get("event_id") == event_id else None
        events = [nio.Event.parse_event(source) for source in resolved if source is not None]
        visible = [event for event in events if is_visible_room_message(event)]
        if not visible or len(visible) != len(events) or visible[0].event_id != event_id:
            return None
        message = (await resolve_latest_visible_messages(visible, client)).get(event_id)
        # An unreadable replacement must not make the original look like the current revision.
        return message if message is not None and message.latest_event_id == visible[-1].event_id else None
    except Exception:
        # Optional context cannot hold the reply if the homeserver or its event is unreadable.
        return None


_OPTIONAL_SOURCE_READ_TIMEOUT_SECONDS = 10.0


async def latest_visible_sources(
    client: nio.AsyncClient | None,
    room_id: str,
    event_ids: Sequence[str],
    history: Sequence[ResolvedVisibleMessage],
    *,
    inline_text_only: bool = False,
) -> dict[str, ResolvedVisibleMessage]:
    """Read source revisions, bypassing folded history when the original inline text is required."""
    sources = (
        {} if inline_text_only else {message.event_id: message for message in history if message.event_id in event_ids}
    )
    if client is not None:
        with suppress(TimeoutError):
            async with asyncio.timeout(_OPTIONAL_SOURCE_READ_TIMEOUT_SECONDS):
                for event_id in event_ids:
                    if event_id not in sources and (
                        message := await _read_visible_message(
                            client,
                            room_id,
                            event_id,
                            inline_text_only=inline_text_only,
                        )
                    ):
                        sources[event_id] = message
    return {
        event_id: message
        for event_id in event_ids
        if (message := sources.get(event_id)) is not None
        and not message.body.endswith((UNREADABLE_SIDECAR_NOTICE, UNREADABLE_EDIT_NOTICE))
    }


__all__ = [
    "RawRoomEventResponse",
    "ResolvedVisibleMessage",
    "VerifiedMessageRead",
    "bundled_replacement_candidates",
    "decrypt_bundled_replacement",
    "decrypt_event_with_edit",
    "extract_visible_edit_body",
    "has_redaction_marker",
    "is_visible_poll_start_event",
    "is_visible_room_message",
    "latest_visible_sources",
    "message_preview",
    "read_verified_message",
    "replace_visible_message",
    "resolve_latest_visible_messages",
    "resolve_latest_visible_polls",
    "resolve_visible_event_source",
    "room_timeline_event_source",
    "thread_root_body_preview",
    "trusted_visible_sender_ids",
]
