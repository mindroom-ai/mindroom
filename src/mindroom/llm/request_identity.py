"""Identify what a model request holds before each of its messages, so an answer records which request it answered.

A request's identity before message ``i`` digests the route's context key (``ModelProvider.context_key``: the cache
route and what it renders besides the messages) and each message before ``i``: its fields a route can send, and the
content of its media rather than their references. When audio is replaced by a note, only its clip ID matters.
A queued-message notice adds nothing, since a reply only removes one, or moves it last, after the request that held it.
An unknown context has no identities. Media sent from a URL or a missing local file makes identities unknown
from that message on.
"""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import replace
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Self, cast

from mindroom.llm.errors import ModelStageError, ProviderError
from mindroom.llm.message_meta import EMPTY_META
from mindroom.llm.messages import Message, is_queued_notice_message, media_items, stable_serialize
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from mindroom.llm.media import Audio, File, Image, Video
    from mindroom.llm.provider import ModelProvider, ModelRequest, TurnCompleted

__all__ = [
    "RequestDigestMemo",
    "audio_omission_boundary",
    "carried_answered_audio",
    "is_v2_stamp",
    "latest_fallback_model",
    "matching_answer_indices",
    "message_digest",
    "plain_context_key",
    "request_prefixes",
    "stamp_request_identity",
    "v2_digest",
    "wire_context_key",
]

logger = get_logger(__name__)

_STAMP_VERSION = "v2:"

type _DigestEntry = tuple[dict[str, object], bytes]
type _DigestScan = tuple[_DigestEntry | None, ...]


class RequestDigestMemo:
    """One model loop's last scan of detached, value-verified message digests."""

    def __init__(self) -> None:
        """Start an empty memo, separate from every other loop and summary fork."""
        self._lock = Lock()
        self._scan: _DigestScan | None = ()

    def __deepcopy__(self, _memo: dict[int, object]) -> Self:
        """Keep copies of a request tied to the same loop's lifetime."""
        return self

    def _snapshot(self) -> _DigestScan | None:
        """Read a complete scan, or None if the owning loop has ended."""
        with self._lock:
            return self._scan

    def _publish(self, scan: _DigestScan) -> None:
        """Replace the last scan unless the owning loop closed while the scan was running."""
        with self._lock:
            if self._scan is not None:
                self._scan = scan

    def close(self) -> None:
        """Drop the retained values even if a derived request outlives the loop."""
        with self._lock:
            self._scan = None


class _UnsupportedProjectionError(Exception):
    """The message has a value whose equality cannot prove identical serialization."""


def _detached_projection(values: dict[str, object]) -> dict[str, object]:
    """Copy plain JSON objects with exact string keys without retaining mutable aliases."""
    copied = values.copy()
    for key, value in copied.items():
        if type(key) is not str:
            raise _UnsupportedProjectionError
        if type(value) is not str:
            copied[key] = _detach(value)
    return copied


def _detach(value: object) -> object:
    """Snapshot values whose equality implies the same canonical JSON, leaving numbers and subclasses alone."""
    if type(value) is str or type(value) is bool or value is None:
        return value
    if type(value) is dict:
        return _detached_projection(cast("dict[str, object]", value))
    if type(value) is list:
        return [_detach(item) for item in value.copy()]
    raise _UnsupportedProjectionError


def v2_digest(payload: object) -> str:
    """Fingerprint a stably serialized payload with the wire-derived stamp version."""
    return _STAMP_VERSION + hashlib.sha256(stable_serialize(payload).encode("utf-8", "surrogatepass")).hexdigest()


def is_v2_stamp(stamp: str | None) -> bool:
    """Whether the stamp was written with the wire-derived format."""
    return stamp is not None and stamp.startswith(_STAMP_VERSION)


def wire_context_key(
    *,
    cache_route_key: str,
    body: object,
    request: ModelRequest,
    flags: Sequence[object] = (),
) -> str:
    """Fingerprint a message-free wire body and the inputs that affect how it renders messages or loads tools."""
    deferred = [
        [tool.name, tool.description, tool.parameters, tool.strict]
        for tool in request.tools
        if tool.name in request.deferred_tools.names
    ]
    return v2_digest([cache_route_key, body, list(flags), deferred, request.deferred_tools.portable])


def plain_context_key(cache_route_key: str, request: ModelRequest, *, flags: Sequence[object] = ()) -> str:
    """Fingerprint typed tools and the output schema for routes without a wire body."""
    body = {
        "tools": [
            (tool.name, tool.description, dict(tool.parameters), tool.strict)
            for tool in request.tools
            if tool.name not in request.deferred_tools.names
        ],
        "output_schema": request.output_schema.model_json_schema() if request.output_schema else None,
    }
    return wire_context_key(cache_route_key=cache_route_key, body=body, request=request, flags=flags)


def audio_omission_boundary(model: ModelProvider, messages: Sequence[Message]) -> int:
    """Return the index before which media fallback replaces audio with a note, apart from replayed audio."""
    if "audio" in model.capabilities.omitted_media:
        return len(messages)
    return max((index for index, message in enumerate(messages) if message.role == "assistant"), default=-1)


def carried_answered_audio(messages: Sequence[Message], answer_index: int) -> bool:
    """Return whether ``messages[:answer_index]`` sent inline audio that a request containing ``answer_index`` drops."""
    for message in reversed(messages[:answer_index]):
        if message.role == "assistant":
            return False
        if message.audio:
            return True
    return False


def request_prefixes(
    model: ModelProvider,
    request: ModelRequest,
    *,
    count_queued_notices: bool = False,
) -> list[str | None]:
    """Return, for each index ``i`` up to ``len(request.messages)``, the identity of what precedes message ``i``.

    None for an unknown context or once the prefix includes an unknown message. ``count_queued_notices`` includes
    notices by their text.
    """
    key = model.context_key(request)
    if key is None:
        return [None] * (len(request.messages) + 1)
    if request.fallback_model is not None:
        key = v2_digest([key, request.fallback_model])
    digest = hashlib.sha256(key.encode())
    identities: list[str | None] = [_STAMP_VERSION + digest.hexdigest()]
    boundary = audio_omission_boundary(model, request.messages)
    memo = request._request_digest_memo
    previous = memo._snapshot() if memo is not None else None
    scan: list[_DigestEntry | None] | None = [] if previous is not None else None
    for index, message in enumerate(request.messages):
        piece = None
        if identities[-1] is not None:
            if scan is not None:
                scan.append(None)
            piece = _message_digest(
                message,
                count_queued_notices=count_queued_notices,
                omit_audio=index < boundary,
                previous=previous[index] if previous is not None and index < len(previous) else None,
                scan=scan,
            )
        if piece is None:
            identities.append(None)
            continue
        digest.update(piece)
        identities.append(_STAMP_VERSION + digest.hexdigest())
    if scan is not None and memo is not None:
        memo._publish(tuple(scan))
    return identities


async def stamp_request_identity(model: ModelProvider, request: ModelRequest, turn: TurnCompleted) -> None:
    """Fill missing stamps only when the dispatched request matches the static route."""
    meta = turn.message.meta
    if meta.attempt_rewritten or meta.fallback_model != request.fallback_model:
        return
    static_routing = model.cache_route_key
    cache_routing = meta.cache_routing if meta.cache_routing is not None else static_routing
    request_identity = meta.request_identity
    if cache_routing != static_routing:
        # A wrapper may have stamped its projected request using the static route before seeing the answer.
        request_identity = None
    elif request_identity is None:
        try:
            # Digesting a long history would stall the replies sharing the event loop; the turn is still this stream's.
            request_identity = (await asyncio.to_thread(request_prefixes, model, request))[-1]
        except (ModelStageError, ProviderError) as error:
            # The model already answered, and an answer without an identity only cannot prove a warm cache.
            logger.warning("Could not identify an answered request", error_type=type(error).__name__)
    if request_identity != meta.request_identity or cache_routing != meta.cache_routing:
        turn.message.meta = replace(meta, request_identity=request_identity, cache_routing=cache_routing)


def latest_fallback_model(messages: Sequence[Message]) -> str | None:
    """Return the exact fallback alias of the newest answer, if it used one."""
    return next((msg.meta.fallback_model for msg in reversed(messages) if msg.role == "assistant"), None)


def matching_answer_indices(
    model: ModelProvider,
    request: ModelRequest,
    prefixes: Sequence[str | None],
    boundary: int,
) -> Iterator[int]:
    """Yield newest first the replayed answers whose recorded requests match this request's prefix."""
    messages = request.messages
    sends_audio = "audio" not in model.capabilities.omitted_media
    for index in range(len(messages) - 1, boundary, -1):
        message = messages[index]
        recorded = message.meta.request_identity
        if (
            message.role != "assistant"
            or message.meta.fallback_model != request.fallback_model
            or recorded is None
            or recorded != prefixes[index]
            or (sends_audio and carried_answered_audio(messages, index))
        ):
            continue
        routing = message.meta.cache_routing
        if is_v2_stamp(routing) and routing != model.cache_route_key:
            continue
        yield index


def message_digest(message: Message, *, count_queued_notices: bool = False, omit_audio: bool = False) -> bytes | None:
    """Return the digest of what ``message`` can give a model, empty for a queued notice unless counted by text.

    None when media to be sent cannot be identified here: an item at a URL, or a local file that is gone.
    """
    return _message_digest(message, count_queued_notices=count_queued_notices, omit_audio=omit_audio)


def _message_digest(
    message: Message,
    *,
    count_queued_notices: bool,
    omit_audio: bool,
    previous: _DigestEntry | None = None,
    scan: list[_DigestEntry | None] | None = None,
) -> bytes | None:
    if is_queued_notice_message(message):
        if not count_queued_notices:
            return b""
        message = replace(message, provider_data=None, meta=EMPTY_META)
    fields = message.to_dict(for_identity=True)
    media: list[object] = []
    for kind, item in media_items(message):
        identity = item.id if kind == "audio" and (message.from_history or omit_audio) else _media_identity(item)
        if identity is None:
            return None
        media.append([kind, identity])
    if scan is not None and not media and type(message) is Message:
        try:
            fields = _detached_projection(fields)
        except (_UnsupportedProjectionError, RecursionError):
            # Respect the canonical encoder for custom values or deeper nesting than a snapshot can follow.
            scan = None
        else:
            if previous is not None and fields == previous[0]:
                scan[-1] = previous
                return previous[1]
    else:
        scan = None
    piece = hashlib.sha256(stable_serialize([fields, media]).encode("utf-8", "surrogatepass")).digest()
    if scan is not None:
        scan[-1] = (fields, piece)
    return piece


def _media_identity(item: Image | Audio | Video | File) -> object | None:
    """Return what identifies one media item's content: its bytes' digest, or its file's path, size, and change time."""
    metadata = item.to_dict(include_content=False)
    content = item.content
    if content is not None:
        data = content.encode("utf-8", "surrogatepass") if isinstance(content, str) else content
        return [metadata, hashlib.sha256(data).hexdigest()]
    if item.filepath is not None:
        try:
            status = Path(item.filepath).stat()
        except OSError:
            return None
        return [metadata, status.st_size, status.st_mtime_ns]
    return None
