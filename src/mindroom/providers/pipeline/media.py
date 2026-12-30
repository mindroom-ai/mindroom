"""Send a request without inline media its route cannot take, and retry without what the provider rejects.

Media a route never accepts (``Capabilities.omitted_media``) and media a route rejected earlier in this
process are replaced up front by a note telling the model the attachment was not inspected. On routes that
accept audio, replayed or answered inline audio is replaced up front by a byte-stable note rather than resent.
Routes that earlier accepted transcoded WebP after an image format/MIME rejection also transcode local WebP
images to PNG/JPEG up front. When the provider then rejects the request before the attempt committed (no visible
output and no hosted tool that acts), an image format/MIME rejection first retries once after transcoding local
WebP images to PNG/JPEG; if that does not apply or still fails, the request is sent again without the rejected media.
Exact inline file rejections and item hints (``ProviderError.rejected_media``) narrow the retry when possible; otherwise
an error naming media kinds removes only those kinds still present. Rejections that cannot narrow the latest
attempt use the all-media-free backstop. Explicitly named unsupported kinds are remembered for the route only after a
successful retry sends no items of those kinds, and WebP incompatibility is remembered only after a transcoded
retry succeeds without stripping images. A MIME rejection traced to rendered inline files remembers just
their IDs in the current model loop after a successful targeted retry on the same route. Input size/type errors never
teach route media-kind capabilities, nor do failed, cancelled, or partially visible attempts.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

from mindroom.llm.errors import (
    CLIENT_VIDEO_PROTOCOL_ERROR,
    CLIENT_VIDEO_UNSUPPORTED,
    CODEX_INCLUDED_USAGE_BLOCKED,
    CODEX_INCLUDED_USAGE_EXHAUSTED,
    DLP_BLOCKED,
    ENCRYPTED_REPLAY_REJECTED,
    MALFORMED_TOOL_CALL,
    QUOTA_EXHAUSTED,
    SAFEGUARD_REFUSAL,
    TLS_CERTIFICATE_ERROR,
    AuthenticationFailed,
    ContextWindowExceeded,
    InvalidRequest,
    MediaRejection,
    ProviderError,
    ToolFreeRequestUnsupported,
)
from mindroom.llm.media import VIEWED_IMAGE_ID_PREFIX, File, rendered_label
from mindroom.llm.messages import media_items
from mindroom.llm.provider import TurnCompleted
from mindroom.llm.request_context import has_bound_request_headers
from mindroom.logging_config import get_logger
from mindroom.providers.pipeline import webp
from mindroom.providers.pipeline.wrapped import RequestProjection, Retry, attempts
from mindroom.redaction import redact_sensitive_text
from mindroom.tool_system.context_bound_streams import closing_async_stream

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from mindroom.llm.errors import InlineFileRejection
    from mindroom.llm.media import Audio, Image, Video
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import MediaKind, ModelProvider, ModelRequest, StreamEvent

    type _Media = Image | Audio | Video | File

__all__ = ["media_fallback_projection", "media_fallback_stream", "remember_media_rejection", "with_media_omission"]

logger = get_logger(__name__)

_FALLBACK_MARKER = "[Inline media unavailable for this model]"
_ANSWERED_AUDIO_MARKER = "[Earlier inline audio omitted]"
_ANSWERED_AUDIO_PROMPT = 'Call attachment(action="get", attachment_id=..., view=True) to inspect the audio if needed.'
# The ids of stored attachments, which ``attachment(action="get", ...)`` takes, so the note names them beside their labels.
_ATTACHMENT_ID_PREFIX = "att_"
_FILES: frozenset[MediaKind] = frozenset({"file"})
_IMAGES: frozenset[MediaKind] = frozenset({"image"})
_VIDEOS: frozenset[MediaKind] = frozenset({"video"})
# A retried media-free request must not repeat a failure the media cannot have caused.
_NOT_MEDIA_RELATED_CODES = frozenset(
    {
        CLIENT_VIDEO_PROTOCOL_ERROR,
        CODEX_INCLUDED_USAGE_BLOCKED,
        CODEX_INCLUDED_USAGE_EXHAUSTED,
        DLP_BLOCKED,
        SAFEGUARD_REFUSAL,
        MALFORMED_TOOL_CALL,
        QUOTA_EXHAUSTED,
        ENCRYPTED_REPLAY_REJECTED,
        TLS_CERTIFICATE_ERROR,
    },
)
# Rejections naming one input's size or type prove only that this input failed, not the whole media kind.
_INPUT_SPECIFIC_ERROR_MARKERS = ("exceed", "too large", "size", "format", "media_type", "media type", "mime", "webp")
_MIME_NAME = r"[a-z0-9][a-z0-9!#$&^_.+-]*"
_MIME_TYPE = re.compile(rf"\b{_MIME_NAME}/{_MIME_NAME}")
_MEDIA_KIND_NAMES: dict[MediaKind, str] = {
    "audio": r"audio",
    "image": r"(?:images?|vision)",
    "video": r"videos?",
    "file": r"(?:files?|pdfs?|documents?)",
}
_MEDIA_KIND = rf"(?:{'|'.join(_MEDIA_KIND_NAMES.values())})"
_MEDIA_KIND_LIST = rf"{_MEDIA_KIND}(?:(?:,\s*(?:(?:and|or)\s+)?|\s+(?:and|or)\s+){_MEDIA_KIND})*"
# Bind the unsupported claim to its coordinated kind list, not to supported kinds elsewhere in the error;
# a kind that opens its own "is/are ..." clause ends the list.
_CAPABILITY_GAP_ERRORS = re.compile(
    rf"\b(?:(?:does not|doesn't) support|no endpoints found that support) (?:inputs? )?{_MEDIA_KIND_LIST}\b"
    r"(?!\s+(?:is|are)\b)"
    rf"|\b(?:input )?{_MEDIA_KIND_LIST}(?: inputs?)? (?:is |are )?not supported\b"
    rf"|\b{_MEDIA_KIND_LIST}(?: inputs?)? is only supported by certain models\b",
)


# Learned limits live for the process only; a provider may add a capability at any time.
_LEARNED_UNSUPPORTED: dict[webp.MediaRoute, set[MediaKind]] = {}


def _media_kinds(messages: Sequence[Message], omitted: frozenset[str] = frozenset()) -> frozenset[MediaKind]:
    return frozenset(kind for message in messages for kind, item in media_items(message) if item.id not in omitted)


def _label(kind: MediaKind, item: _Media) -> str:
    """Return how the note names a removed item: its file name, else its kind, with the id ``attachment(action="get", ...)`` takes."""
    name = item.filename or item.name if isinstance(item, File) else None
    label = (name and rendered_label(name)) or kind
    return f"{label} ({item.id})" if item.id.startswith(_ATTACHMENT_ID_PREFIX) else label


def _note(
    named: Sequence[tuple[MediaKind, _Media]],
    prompt: str,
    *,
    marker: str = _FALLBACK_MARKER,
) -> str:
    """Return a media-omission note, which names the ``named`` items when there are any."""
    if not named:
        return f"{marker}\n{prompt}"
    labels = ", ".join(_label(kind, item) for kind, item in named)
    return f"{marker}\nNot sent: {labels}.\n{prompt}"


def _without_answered_audio(messages: Sequence[Message]) -> list[Message]:
    """Replace audio in history or before an assistant message with a stable note."""
    last_assistant = max((index for index, message in enumerate(messages) if message.role == "assistant"), default=-1)
    return [
        replace(
            message,
            audio=None,
            content=_with_note(
                message.content,
                _note(
                    [("audio", clip) for clip in message.audio],
                    _ANSWERED_AUDIO_PROMPT,
                    marker=_ANSWERED_AUDIO_MARKER,
                ),
            ),
        )
        if message.audio and (message.from_history or index < last_assistant)
        else message
        for index, message in enumerate(messages)
    ]


def _prepared_messages(
    inner: ModelProvider,
    messages: Sequence[Message],
    ids: frozenset[str],
) -> tuple[Sequence[Message], frozenset[MediaKind], frozenset[MediaKind]]:
    """Return ``(base, present, known)`` after dropping answered audio and excluding previously rejected files."""
    unsupported = _unsupported_kinds(inner)
    base = messages if "audio" in unsupported else _without_answered_audio(messages)
    present = _media_kinds(base, ids)
    return base, present, unsupported & present


def _known_rejected_files(inner: ModelProvider, request: ModelRequest) -> frozenset[str]:
    # Bound headers can change the route at every send; the configured key cannot identify it.
    if request.rejected_inline_files and not has_bound_request_headers() and any(msg.files for msg in request.messages):
        return request.rejected_inline_files.get((inner.cache_route_key, request.fallback_model), frozenset())
    return frozenset()


def _kept[T: (Image, Audio, Video, File)](
    items: Sequence[T] | None,
    kind: MediaKind,
    removed: frozenset[MediaKind],
    ids: frozenset[str],
) -> Sequence[T] | None:
    """Return the items of one kind that stay: none of a removed kind, else those whose id is not in ``ids``."""
    if kind in removed:
        return None
    if not items or not ids:
        return items
    return [item for item in items if item.id not in ids] or None


def _mark_view_unsupported(
    content: str | list[Any] | None,
    removed: frozenset[MediaKind],
) -> str | list[Any] | None:
    """Turn one ready ``attachment(action="get", ..., view=True)`` receipt into an explicit unsupported result."""
    if not isinstance(content, str):
        return content
    try:
        receipt = json.loads(content)
    except (TypeError, ValueError):
        return content
    if not isinstance(receipt, dict) or receipt.get("view_status") != "ready":
        return content
    kind = "video" if receipt.get("view_kind") == "video" else "image"
    if kind not in removed:
        return content
    receipt["view_status"] = "unsupported"
    receipt["message"] = (
        f"The active model rejected the viewed {kind} input; the retained attachment is still available."
    )
    return json.dumps(receipt, sort_keys=True)


def _with_note(content: str | list[Any] | None, note: str) -> str | list[Any]:
    if isinstance(content, list):
        return [*content, {"type": "text", "text": note}]
    return f"{content}\n\n{note}" if content else note


def with_media_omission(
    content: str | list[Any] | None,
    items: Sequence[tuple[MediaKind, _Media]],
    fallback_prompt: str,
) -> str | list[Any]:
    """Append the media fallback's note, naming selectively omitted items when known."""
    return _with_note(content, _note(items, fallback_prompt))


def _without_media(
    messages: Sequence[Message],
    removed: frozenset[MediaKind],
    ids: frozenset[str],
    fallback_prompt: str,
) -> list[Message]:
    """Return copies without the removed kinds and the items whose id is in ``ids``.

    Each message that lost media carries the fallback note. The note of a message that lost an item in ``ids`` names
    every item it lost, of a removed kind too, so its list never reads as complete while leaving one out. Any other
    note names none, so a message that lost only removed kinds reads as it did in the first request.
    """
    if not removed and not ids:
        return list(messages)
    stripped: list[Message] = []
    for message in messages:
        content = message.content
        if removed & (_IMAGES | _VIDEOS):
            # The viewed media follows the tool results on a separate message.
            content = _mark_view_unsupported(content, removed)
        lost = [(kind, item) for kind, item in media_items(message) if kind in removed or item.id in ids]
        named = lost if any(item.id in ids for _kind, item in lost) else []
        stripped.append(
            replace(
                message,
                audio=_kept(message.audio, "audio", removed, ids),
                images=_kept(message.images, "image", removed, ids),
                files=_kept(message.files, "file", removed, ids),
                videos=_kept(message.videos, "video", removed, ids),
                content=with_media_omission(content, named, fallback_prompt) if lost else content,
            ),
        )
    return stripped


def _named_capability_gaps(text: str, *, for_learning: bool = False) -> frozenset[MediaKind]:
    """Return kinds explicitly described as unsupported, ignoring unrelated media mentions."""
    limit = webp.MAX_SCANNED_ERROR_CHARS
    window = text[:limit]
    kind_text = window
    if for_learning:
        # A claim about inputs sent together describes this combination, not a kind-wide ban.
        if webp.is_combination_rejection(window):
            return frozenset()
        # Mask in place so the original clause spans stay valid and no new clauses are matched.
        # Read two extra characters to mask a MIME token whose "/x" falls just past the cutoff.
        kind_text = _MIME_TYPE.sub(lambda token: "_" * len(token[0]), text[: limit + 2])
    return frozenset(
        kind
        for clause in _CAPABILITY_GAP_ERRORS.finditer(window)
        for kind, name in _MEDIA_KIND_NAMES.items()
        if re.search(rf"\b{name}\b", kind_text[clause.start() : clause.end()])
    )


def _named_media_kinds(error: ProviderError) -> frozenset[MediaKind]:
    """Prefer explicit unsupported kinds, otherwise narrow even input-specific failures to the kinds they name."""
    text = str(error).lower()
    return _named_capability_gaps(text) or frozenset(
        kind for kind, name in _MEDIA_KIND_NAMES.items() if re.search(rf"\b{name}\b", text)
    )


def _names_capability_gap(
    error: ProviderError,
    removed: frozenset[MediaKind],
    *,
    for_learning: bool = False,
) -> frozenset[MediaKind]:
    """Return explicitly unsupported kinds fully removed by a successful retry, excluding input-specific errors."""
    if isinstance(error, ContextWindowExceeded) or error.status_code == webp.PAYLOAD_TOO_LARGE_STATUS:
        return frozenset()
    if for_learning and error.status_code == webp.UNSUPPORTED_MEDIA_TYPE_STATUS:
        return frozenset()
    text = str(error).lower()
    if any(marker in text for marker in _INPUT_SPECIFIC_ERROR_MARKERS):
        return frozenset()
    return _named_capability_gaps(text, for_learning=for_learning) & removed


def _unsupported_kinds(inner: ModelProvider) -> frozenset[MediaKind]:
    """Return the media kinds ``inner`` is never sent: those its route omits and those it learned the model rejects."""
    route = webp.media_route(inner)
    learned = _LEARNED_UNSUPPORTED.get(route, ()) if route is not None else ()
    return frozenset(learned) | inner.capabilities.omitted_media


def _first_attempt(inner: ModelProvider, request: ModelRequest, *, fallback_prompt: str) -> ModelRequest:
    """Return the first attempt the media fallback sends ``inner``: answered audio and unsupported media replaced."""
    ids = _known_rejected_files(inner, request)
    base, _present, known = _prepared_messages(inner, request.messages, ids)
    return replace(request, messages=_without_media(base, known, ids, fallback_prompt))


def _first_attempt_inputs(inner: ModelProvider, request: ModelRequest, *, fallback_prompt: str) -> object:
    """Include route media policy and loop-local omissions in the context fingerprint."""
    ids = _known_rejected_files(inner, request)
    omitted = ids.intersection(file.id for message in request.messages for file in message.files or ()) if ids else ids
    return [
        sorted(_unsupported_kinds(inner)),
        webp.media_route(inner) in webp.LEARNED_WEBP_UNSUPPORTED,
        fallback_prompt,
        *([sorted(omitted)] if omitted else []),
    ]


def media_fallback_projection(fallback_prompt: str) -> RequestProjection:
    """Return how the media fallback rewrites a request's first attempt, which sizes and identifies the request."""
    return RequestProjection(
        partial(_first_attempt, fallback_prompt=fallback_prompt),
        partial(_first_attempt_inputs, fallback_prompt=fallback_prompt),
    )


def _sent_media(messages: Sequence[Message]) -> dict[str, MediaKind]:
    return {item.id: kind for message in messages for kind, item in media_items(message)}


def _classify_media_rejection(
    error: ProviderError,
    sent: dict[str, MediaKind],
    local_images: frozenset[str],
) -> MediaRejection:
    named = _named_media_kinds(error)
    transcode = webp.is_webp_transcode_candidate(
        error,
        sent,
        local_images,
        is_image_capability_gap=bool(_names_capability_gap(error, _IMAGES)),
        names_image_kind="image" in named,
    )
    return MediaRejection(
        named_kinds=named,
        learnable_kinds=_names_capability_gap(error, frozenset(sent.values()), for_learning=True),
        transcode_webp=transcode,
        learn_webp=transcode and webp.should_learn_webp_unsupported(error),
    )


def remember_media_rejection(error: ProviderError, messages: Sequence[Message]) -> None:
    """Keep only the media fallback's structured verdict before discarding private error text and codes."""
    error.media_rejection = _classify_media_rejection(error, _sent_media(messages), webp.local_image_ids(messages))


def _narrowed_removal(
    error: ProviderError,
    sent: dict[str, MediaKind],
    remaining: frozenset[MediaKind],
    named_kinds: frozenset[MediaKind],
    *,
    transcoded_webp: bool,
) -> tuple[frozenset[MediaKind], frozenset[str]]:
    """Return the kinds and IDs to remove next; every remaining kind is the media-free backstop."""
    everything = (remaining, frozenset[str]())
    if isinstance(error, InvalidRequest):
        if error.code == CLIENT_VIDEO_UNSUPPORTED and "video" in remaining:
            return _VIDEOS, frozenset()
        inline = error.inline_file_rejection
        if inline is not None and inline.ids and inline.ids <= sent.keys():
            return frozenset(), inline.ids
        if ids := error.rejected_media & sent.keys():
            # A ready view receipt cannot be matched to one image, so rejecting one removes them all.
            removed = _IMAGES if any(mid.startswith(VIEWED_IMAGE_ID_PREFIX) for mid in ids) else frozenset()
            keeps = any(mid not in ids and kind not in removed for mid, kind in sent.items())
            return (removed, ids) if keeps else everything
        kinds = (_FILES if inline is not None else named_kinds) & remaining
        if kinds and kinds != remaining:
            return kinds, frozenset()
    if (
        transcoded_webp
        and error.status_code == webp.PAYLOAD_TOO_LARGE_STATUS
        and "image" in remaining
        and remaining != _IMAGES
    ):
        return _IMAGES, frozenset()
    return everything


def _remember_inline_retry(
    request: ModelRequest,
    inline_retry: InlineFileRejection | None,
    answered_route: str | None,
) -> None:
    # The login may change between attempts; only the actual dispatch stamps can prove a match.
    if (
        inline_retry is not None
        and answered_route is not None
        and inline_retry.route == answered_route
        and (files := request.rejected_inline_files) is not None
        and not has_bound_request_headers()
    ):
        key = (answered_route, request.fallback_model)
        files[key] = files.get(key, frozenset()) | inline_retry.ids


async def _wait_for_rejected_session(error: ProviderError) -> None:
    """Wait for the retry's own slot outside the timed stream read, so slow teardown cannot mask the rejection."""
    if (retirement := error.session_retirement) is not None:
        # The registry releases the slot and reports close errors independently of the retry.
        await asyncio.gather(retirement, return_exceptions=True)


async def media_fallback_stream(  # noqa: C901, PLR0915 - keep one selective retry owner
    inner: ModelProvider,
    request: ModelRequest,
    *,
    fallback_prompt: str,
) -> AsyncIterator[StreamEvent]:
    """Stream ``request`` with unsupported media replaced, transcoding WebP on format rejection, then stripping."""
    identity = inner.identity
    route = webp.media_route(inner)
    # Resolving the configured Codex route can read login metadata from disk.
    ids = (
        await asyncio.to_thread(_known_rejected_files, inner, request) if request.rejected_inline_files else frozenset()
    )
    base, present, removed = _prepared_messages(inner, request.messages, ids)
    checked_webp = route in webp.LEARNED_WEBP_UNSUPPORTED and "image" in present - removed
    base, transcoded_webp = await webp.transcode_webp_if(checked_webp, base)
    first = replace(request, messages=_without_media(base, removed, ids, fallback_prompt))
    sent = _sent_media(first.messages)
    local_images = webp.local_image_ids(first.messages)
    learn_webp = False
    learned: set[MediaKind] = set()
    inline_retry: InlineFileRejection | None = None
    video_retry_route: str | None = None

    async def without_rejected_media(error: ProviderError) -> Retry | None:
        nonlocal base, checked_webp, transcoded_webp, learn_webp, sent, ids, removed, inline_retry, video_retry_route
        video_retry_route = None
        if (
            request.overrides.transient_retries != "pipeline"
            or not sent
            or isinstance(error, AuthenticationFailed | ToolFreeRequestUnsupported)
            or error.retryable
            or error.already_retried
            or error.code in _NOT_MEDIA_RELATED_CODES
        ):
            return None
        await _wait_for_rejected_session(error)
        remaining = frozenset(sent.values())
        log = partial(
            logger.warning,
            provider=identity.provider,
            model_id=identity.id,
            status_code=error.status_code,
            error=redact_sensitive_text(str(error), max_length=500),
        )
        remaining_local_images = local_images.intersection(sent)
        rejection = error.media_rejection or _classify_media_rejection(error, sent, remaining_local_images)
        if not checked_webp and rejection.transcode_webp:
            checked_webp = True
            base, transcoded_webp = await webp.transcode_webp_if(True, base, image_ids=remaining_local_images)
            if transcoded_webp:
                inline_retry = None
                learn_webp = rejection.learn_webp
                log("Retrying model request after transcoding WebP images")
                return Retry(replace(request, messages=_without_media(base, removed, ids, fallback_prompt)))
        # Every subsequent retry must remove something the latest attempt still carried.
        kinds, rejected = _narrowed_removal(
            error,
            sent,
            remaining,
            rejection.named_kinds,
            transcoded_webp=transcoded_webp,
        )
        learn_webp &= "image" not in kinds and all(sent[mid] != "image" for mid in rejected)
        removed |= kinds
        ids |= rejected
        messages = _without_media(base, removed, ids, fallback_prompt)
        sent = _sent_media(messages)
        log(
            "Retrying model request without inline media",
            media_kinds=sorted(kinds),
            rejected_media=len(rejected),
        )

        # Only an immediately answering targeted file retry confirms attribution; an earlier failing retry does not.
        inline = error.inline_file_rejection if isinstance(error, InvalidRequest) else None
        inline_retry = (
            inline if inline is not None and inline.route is not None and rejected and rejected == inline.ids else None
        )
        learned.update(rejection.learnable_kinds & remaining.difference(sent.values()))
        if inner.capabilities.native_client_video:
            learned.discard("video")
        if route is not None and isinstance(error, InvalidRequest) and error.code == CLIENT_VIDEO_UNSUPPORTED:
            video_retry_route = error.client_video_rejection_route
        return Retry(
            replace(
                request,
                messages=messages,
                stamp_inline_retry_route=inline_retry is not None or video_retry_route is not None,
            ),
        )

    events = attempts(inner, first, without_rejected_media)
    answered_route = None
    video_recovered = False
    async with closing_async_stream(events):
        async for event in events:
            if isinstance(event, TurnCompleted):
                answered_route = event.message.meta.cache_routing
                video_recovered = event.stop_reason in ("end", "tool_use")
            yield event
    _remember_inline_retry(request, inline_retry, answered_route)
    if route is not None:
        if video_recovered and video_retry_route is not None and answered_route == video_retry_route:
            learned.add("video")
        if learned:
            _LEARNED_UNSUPPORTED.setdefault(route, set()).update(learned)
        if learn_webp:
            webp.LEARNED_WEBP_UNSUPPORTED.add(route)
