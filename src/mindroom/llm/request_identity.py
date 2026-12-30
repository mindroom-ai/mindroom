"""Identify what a model request holds before each of its messages, so an answer records which request it answered.

A request's identity before message ``i`` digests the route's context key (``ModelProvider.context_key``: the cache
route and what it renders besides the messages) and each message before ``i``: its fields a route can send, and the
content of its media rather than their references. When audio is replaced by a note, only its clip ID matters.
A queued-message notice adds nothing, since a reply only removes one, or moves it last, after the request that held it.
An unknown context has no identities. Media sent from a URL or a missing local file makes identities unknown
from that message on.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.llm.message_meta import EMPTY_META
from mindroom.llm.messages import is_queued_notice_message, media_items, stable_serialize

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from mindroom.llm.media import Audio, File, Image, Video
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelProvider, ModelRequest

__all__ = [
    "audio_omission_boundary",
    "carried_answered_audio",
    "is_v2_stamp",
    "matching_answer_indices",
    "message_digest",
    "plain_context_key",
    "request_prefixes",
    "v2_digest",
    "wire_context_key",
]

_STAMP_VERSION = "v2:"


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
    """Omit answered audio only before the last assistant that preceded the first live native exchange."""
    if "audio" in model.capabilities.omitted_media:
        return len(messages)
    native_video = model.capabilities.native_client_video
    limit = -1
    for index, message in enumerate(messages):
        if native_video and message._provider_exchange is not None:
            break
        if message.role == "assistant":
            limit = index
    return limit


def carried_answered_audio(messages: Sequence[Message], answer_index: int, omission_boundary: int) -> bool:
    """Return whether ``messages[:answer_index]`` sent inline audio that a request containing ``answer_index`` drops."""
    for index in range(answer_index - 1, -1, -1):
        message = messages[index]
        if message.role == "assistant":
            return False
        if index < omission_boundary and message.audio:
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
    digest = hashlib.sha256(key.encode())
    identities: list[str | None] = [_STAMP_VERSION + digest.hexdigest()]
    boundary = audio_omission_boundary(model, request.messages)
    for index, message in enumerate(request.messages):
        piece = None
        if identities[-1] is not None:
            piece = message_digest(message, count_queued_notices=count_queued_notices, omit_audio=index < boundary)
        if piece is None:
            identities.append(None)
            continue
        digest.update(piece)
        identities.append(_STAMP_VERSION + digest.hexdigest())
    return identities


def matching_answer_indices(
    model: ModelProvider,
    request: ModelRequest,
    prefixes: Sequence[str | None],
    boundary: int,
) -> Iterator[int]:
    """Yield newest first the replayed answers whose recorded requests match this request's prefix."""
    messages = request.messages
    audio_boundary = audio_omission_boundary(model, messages) if "audio" not in model.capabilities.omitted_media else -1
    for index in range(len(messages) - 1, boundary, -1):
        message = messages[index]
        recorded = message.meta.request_identity
        if (
            message.role != "assistant"
            or recorded is None
            or recorded != prefixes[index]
            or carried_answered_audio(messages, index, audio_boundary)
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
    if is_queued_notice_message(message):
        if not count_queued_notices:
            return b""
        message = replace(message, provider_data=None, meta=EMPTY_META)
    fields = message.to_dict(for_identity=True)
    if message._provider_exchange is not None:
        fields["provider_exchange"] = message._provider_exchange.identity
    media: list[object] = []
    for kind, item in media_items(message):
        identity = item.id if kind == "audio" and (message.from_history or omit_audio) else _media_identity(item)
        if identity is None:
            return None
        media.append([kind, identity])
    return hashlib.sha256(stable_serialize([fields, media]).encode("utf-8", "surrogatepass")).digest()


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
