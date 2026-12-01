"""Identify what a model request holds before each of its messages, so an answer records which request it answered.

A request's identity before message ``i`` digests the route's context key (``ModelProvider.context_key``: the model,
its endpoint, and what the route renders besides the messages) and each message before ``i``: its fields a route can
send, and the content of its media rather than their references. A queued-message notice adds nothing, since a reply
only removes one, or moves it last, after the request that held it. An answer whose request held a URL media item, or
a local file that is gone, has no identity from that message on: its content can change between requests unseen.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mindroom.llm.messages import EMPTY_META, is_queued_notice_message, media_items, stable_serialize

if TYPE_CHECKING:
    from mindroom.llm.media import Audio, File, Image, Video
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelProvider, ModelRequest

__all__ = ["cache_routing_digest", "message_digest", "request_prefixes"]

# The message fields no route sends.
_UNSENT_FIELDS = frozenset({"id", "created_at", "from_history", "metrics"})


def cache_routing_digest(model_params: Mapping[str, Any]) -> str | None:
    """Fingerprint authored cache routing, including the upstream selected at a gateway."""
    params = model_params.get("request_params")
    if not isinstance(params, Mapping):
        params = {}
    extra = params.get("extra_body", model_params.get("extra_body"))
    if not isinstance(extra, Mapping):
        extra = {}
    sent = {**params, **extra}
    key = sent.get("prompt_cache_key", model_params.get("prompt_cache_key"))
    session_id = model_params.get("session_id")
    extended = False if model_params.get("extended_cache_time") is False else None
    retention = sent.get("prompt_cache_retention", model_params.get("prompt_cache_retention"))
    provider_routing = sent.get("provider")
    client = model_params.get("client_params")
    organization = model_params.get("organization")
    if isinstance(client, Mapping):
        organization = client.get("organization", organization)
    if all(part is None for part in (key, session_id, extended, retention, provider_routing, organization)):
        return None
    # Keep existing cache-key/session stamps interoperable when the route has no retention setting.
    routing = [key, session_id]
    if extended is not None or retention is not None:
        routing += [extended, retention]
    if provider_routing is not None:
        routing.append(provider_routing)
    if organization is not None:
        routing.append(organization)
    return hashlib.sha256(stable_serialize(routing).encode("utf-8", "surrogatepass")).hexdigest()


def request_prefixes(
    model: ModelProvider,
    request: ModelRequest,
    *,
    count_queued_notices: bool = False,
) -> list[str | None]:
    """Return, for each index ``i`` up to ``len(request.messages)``, the identity of what precedes message ``i``.

    None from the first message that has no identity on. ``count_queued_notices`` includes notices by their text.
    """
    digest = hashlib.sha256(model.context_key(request).encode())
    identities: list[str | None] = [digest.hexdigest()]
    for message in request.messages:
        piece = None if identities[-1] is None else message_digest(message, count_queued_notices=count_queued_notices)
        if piece is None:
            identities.append(None)
            continue
        digest.update(piece)
        identities.append(digest.hexdigest())
    return identities


def message_digest(message: Message, *, count_queued_notices: bool = False) -> bytes | None:
    """Return the digest of what ``message`` can give a model, empty for a queued notice unless counted by text.

    None when its content cannot be known here: a media item at a URL, or a local file that is gone.
    """
    if is_queued_notice_message(message):
        if not count_queued_notices:
            return b""
        message = replace(message, provider_data=None, meta=EMPTY_META)
    without_media = replace(message, images=None, audio=None, videos=None, files=None)
    fields = {key: value for key, value in without_media.to_dict().items() if key not in _UNSENT_FIELDS}
    media: list[object] = []
    for kind, item in media_items(message):
        identity = _media_identity(item)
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
