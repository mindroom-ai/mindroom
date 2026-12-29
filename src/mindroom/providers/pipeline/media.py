"""Send a request without inline media its route cannot take, and retry without what the provider rejects.

Media a route never accepts (``Capabilities.omitted_media``) and media a route rejected earlier in this
process are replaced up front by a note telling the model the attachment was not inspected. On routes that
accept audio, replayed or answered inline audio is replaced up front by a byte-stable note rather than resent.
Routes that earlier accepted transcoded WebP after an image format/MIME rejection also transcode local WebP
images to PNG/JPEG up front. When the provider then rejects the request before the attempt committed (no visible
output and no hosted tool that acts), an image format/MIME rejection first retries once after transcoding local
WebP images to PNG/JPEG; if that does not apply or still fails, the request is sent again without the rejected media.
Exact inline file rejections and item hints (``ProviderError.rejected_media``) narrow the retry when possible; otherwise
an error naming media kinds removes only those kinds present. Untyped rejections and failed narrowed retries
use the all-media-free backstop. Explicitly named unsupported kinds are remembered for the route only after a
successful retry sends no items of those kinds, and WebP incompatibility is remembered only after a transcoded
retry succeeds without stripping images. A MIME rejection traced to rendered inline files remembers just
their IDs in the current model loop after a successful targeted retry on the same route. Input size/type errors never
teach route media-kind capabilities, nor do failed, cancelled, or partially visible attempts.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

from mindroom.llm.errors import (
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
    ProviderError,
    ToolFreeRequestUnsupported,
)
from mindroom.llm.media import VIEWED_IMAGE_ID_PREFIX, File, rendered_label
from mindroom.llm.messages import media_items
from mindroom.llm.provider import TurnCompleted
from mindroom.llm.request_context import has_bound_request_headers
from mindroom.logging_config import get_logger
from mindroom.providers.pipeline import webp
from mindroom.providers.pipeline.wrapped import (
    RequestProjection,
    Retry,
    attempts,
    no_payload_veto,
    provider_error_log_text,
)
from mindroom.tool_system.context_bound_streams import closing_async_stream

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Sequence

    from mindroom.llm.errors import InlineFileRejection
    from mindroom.llm.media import Audio, Image, Video
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import MediaKind, ModelIdentity, ModelProvider, ModelRequest, StreamEvent

    type _Media = Image | Audio | Video | File

__all__ = ["media_fallback_projection", "media_fallback_stream"]

logger = get_logger(__name__)

_FALLBACK_MARKER = "[Inline media unavailable for this model]"
_ANSWERED_AUDIO_MARKER = "[Earlier inline audio omitted]"
_ANSWERED_AUDIO_PROMPT = 'Call attachment(action="get", attachment_id=..., view=True) to inspect the audio if needed.'
_UNSUPPORTED_VIEW_MESSAGE = (
    "The active model rejected the viewed image input; the retained attachment is still available."
)
# The ids of stored attachments, which ``attachment(action="get", ...)`` takes, so the note names them beside their labels.
_ATTACHMENT_ID_PREFIX = "att_"
_FILES: frozenset[MediaKind] = frozenset({"file"})
_IMAGES: frozenset[MediaKind] = frozenset({"image"})
# A retried media-free request must not repeat a failure the media cannot have caused.
_NOT_MEDIA_RELATED_CODES = frozenset(
    {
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


def _mark_view_unsupported(content: str | list[Any] | None) -> str | list[Any] | None:
    """Turn one ready ``attachment(action="get", ..., view=True)`` receipt into an explicit unsupported result."""
    if not isinstance(content, str):
        return content
    try:
        receipt = json.loads(content)
    except (TypeError, ValueError):
        return content
    if not isinstance(receipt, dict) or receipt.get("view_status") != "ready":
        return content
    receipt["view_status"] = "unsupported"
    receipt["message"] = _UNSUPPORTED_VIEW_MESSAGE
    return json.dumps(receipt, sort_keys=True)


def _with_note(content: str | list[Any] | None, note: str) -> str | list[Any]:
    if isinstance(content, list):
        return [*content, {"type": "text", "text": note}]
    return f"{content}\n\n{note}" if content else note


def _without_media(
    messages: Sequence[Message],
    removed: frozenset[MediaKind],
    ids: frozenset[str],
    fallback_prompt: str,
) -> list[Message]:
    """Return copies without the removed kinds and the items whose id is in ``ids``.

    Each message that lost media carries the fallback note. The note of a message that lost an item in ``ids`` names
    every item it lost, of a removed kind too, so its list never reads as complete while leaving one out. Any other
    note names none, as the first request and the media-free retry send it, so a message that lost only removed
    kinds reads as it did in the first request.
    """
    if not removed and not ids:
        return list(messages)
    stripped: list[Message] = []
    for message in messages:
        content = message.content
        if "image" in removed:
            # Every ready view receipt, also one whose image follows its tool results as a separate message.
            content = _mark_view_unsupported(content)
        lost = [(kind, item) for kind, item in media_items(message) if kind in removed or item.id in ids]
        named = lost if any(item.id in ids for _kind, item in lost) else []
        stripped.append(
            replace(
                message,
                audio=_kept(message.audio, "audio", removed, ids),
                images=_kept(message.images, "image", removed, ids),
                files=_kept(message.files, "file", removed, ids),
                videos=_kept(message.videos, "video", removed, ids),
                content=_with_note(content, _note(named, fallback_prompt)) if lost else content,
            ),
        )
    return stripped


def _named_capability_gaps(text: str, *, ignore_mime_types: bool = False) -> frozenset[MediaKind]:
    """Return kinds explicitly described as unsupported, ignoring unrelated media mentions."""
    limit = webp.MAX_SCANNED_ERROR_CHARS
    window = text[:limit]
    kind_text = window
    if ignore_mime_types:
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
    ignore_mime_types: bool = False,
) -> frozenset[MediaKind]:
    """Return explicitly unsupported kinds fully removed by a successful retry, excluding input-specific errors."""
    if isinstance(error, ContextWindowExceeded) or error.status_code == webp.PAYLOAD_TOO_LARGE_STATUS:
        return frozenset()
    text = str(error).lower()
    if any(marker in text for marker in _INPUT_SPECIFIC_ERROR_MARKERS):
        return frozenset()
    return _named_capability_gaps(text, ignore_mime_types=ignore_mime_types) & removed


def _selective_removal(
    rejected: frozenset[str],
    sent: dict[str, MediaKind],
    known: frozenset[MediaKind],
) -> tuple[frozenset[MediaKind], frozenset[str]] | None:
    """Return the kinds and ids a retry without only the ``rejected`` items removes, or None when it would keep nothing.

    ``sent`` maps the id of each item the first request sent to its kind. A viewed image cannot be told apart from the
    other images by its tool receipt, so rejecting one removes every image and marks the receipts.
    """
    ids = rejected & sent.keys()
    if not ids:
        return None
    viewed = any(item.startswith(VIEWED_IMAGE_ID_PREFIX) for item in ids)
    removed = known | _IMAGES if viewed else known
    if all(item in ids or kind in removed for item, kind in sent.items()):
        return None
    return removed, ids


def _unsupported_kinds(inner: ModelProvider) -> frozenset[MediaKind]:
    """Return the media kinds ``inner`` is never sent: those its route omits and those it learned the model rejects."""
    return frozenset(_LEARNED_UNSUPPORTED.get(webp.media_route(inner), ())) | inner.capabilities.omitted_media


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


def _narrowed_removal(
    error: ProviderError,
    sent: dict[str, MediaKind],
    known: frozenset[MediaKind],
    remaining: frozenset[MediaKind],
    log: Callable[..., None],
    *,
    transcoded_webp: bool,
) -> tuple[frozenset[MediaKind], frozenset[str]] | None:
    named = error.rejected_media if isinstance(error, InvalidRequest) else frozenset()
    if isinstance(error, InvalidRequest):
        # Only a rejected request body can name its parts; a request too large for the window shrinks as a whole.
        # An explicit MIME attribution can also give the media-free retry a stable, named note.
        inline = error.inline_file_rejection
        exact = inline.ids if inline is not None and inline.ids <= sent.keys() else frozenset()
        if (selective := (known, exact) if exact else _selective_removal(named, sent, known)) is not None:
            removed, ids = selective
            log("Retrying model request without the inline media its failure names", rejected_media=len(ids))
            return removed, ids
        kinds = (_FILES if inline is not None else _named_media_kinds(error)) & remaining
        if kinds and kinds != remaining and not (named & sent.keys()):
            log(
                "Retrying model request without the inline media kinds its failure names",
                media_kinds=sorted(kinds),
            )
            return known | kinds, frozenset()
    if (
        transcoded_webp
        and error.status_code == webp.PAYLOAD_TOO_LARGE_STATUS
        and remaining != _IMAGES
        and not (named & sent.keys())
    ):
        log("Retrying model request without images after transcoded payload exceeded size limit")
        return known | _IMAGES, frozenset()
    return None


@dataclass(slots=True)
class _FallbackState:
    base: Sequence[Message]
    checked_webp: bool
    transcoded_webp: bool
    webp_trigger: ProviderError | None = None
    failure: ProviderError | None = None
    inline_retry: InlineFileRejection | None = None
    sent_broad: bool = False
    stripped_image: bool = False
    removed_kinds: frozenset[MediaKind] = frozenset()


def _remember_successful_omissions(
    state: _FallbackState,
    route: webp.MediaRoute,
    request: ModelRequest,
    answered_route: str | None,
) -> None:
    failure = state.failure
    # The login may have changed between the rejection and retry. Only the actual dispatch stamps can prove a match.
    if (
        not state.sent_broad
        and (inline := state.inline_retry) is not None
        and inline.ids
        and answered_route is not None
        and inline.route == answered_route
        and (files := request.rejected_inline_files) is not None
        and not has_bound_request_headers()
    ):
        # Distinct aliases can have the same cache fingerprint but different credentials.
        key = (answered_route, request.fallback_model)
        files[key] = files.get(key, frozenset()) | inline.ids
    if (
        state.transcoded_webp
        and not state.stripped_image
        and state.webp_trigger is not None
        and webp.should_learn_webp_unsupported(state.webp_trigger)
    ):
        webp.LEARNED_WEBP_UNSUPPORTED.add(route)
    # Successful removal of a whole named kind can teach the route; partial item removal cannot.
    if failure is not None and (learned := _names_capability_gap(failure, state.removed_kinds, ignore_mime_types=True)):
        _LEARNED_UNSUPPORTED.setdefault(route, set()).update(learned)


def _log_media_retry(
    event: str,
    *,
    identity: ModelIdentity,
    error: ProviderError,
    payload_vetoed: Callable[[], bool],
    **fields: object,
) -> None:
    logger.warning(
        event,
        provider=identity.provider,
        model_id=identity.id,
        status_code=error.status_code,
        error=provider_error_log_text(error, omit=payload_vetoed()),
        **fields,
    )


async def media_fallback_stream(
    inner: ModelProvider,
    request: ModelRequest,
    *,
    fallback_prompt: str,
    payload_vetoed: Callable[[], bool] = no_payload_veto,
) -> AsyncIterator[StreamEvent]:
    """Stream ``request`` with unsupported media replaced, transcoding WebP on format rejection, then stripping."""
    identity = inner.identity
    route = webp.media_route(inner)
    # Resolving the configured Codex route can read login metadata from disk.
    ids = (
        await asyncio.to_thread(_known_rejected_files, inner, request) if request.rejected_inline_files else frozenset()
    )
    base, present, known = _prepared_messages(inner, request.messages, ids)
    remaining = present - known
    checked_webp = route in webp.LEARNED_WEBP_UNSUPPORTED and "image" in remaining
    base, transcoded_webp = await webp.transcode_webp_if(checked_webp, base)
    state = _FallbackState(base=base, checked_webp=checked_webp, transcoded_webp=transcoded_webp)
    first = replace(request, messages=_without_media(state.base, known, ids, fallback_prompt))
    sent = _sent_media(first.messages)
    local_images = webp.local_image_ids(first.messages)

    async def without_rejected_media(error: ProviderError) -> Retry | None:
        if (
            request.overrides.transient_retries != "pipeline"
            or state.sent_broad
            or not remaining
            or state.removed_kinds == remaining
            or isinstance(error, AuthenticationFailed | ToolFreeRequestUnsupported)
            or error.retryable
            or error.already_retried
            or error.code in _NOT_MEDIA_RELATED_CODES
        ):
            return None

        log = partial(_log_media_retry, identity=identity, error=error, payload_vetoed=payload_vetoed)
        if (
            not state.checked_webp
            and state.failure is None
            and webp.is_webp_transcode_candidate(
                error,
                remaining,
                sent,
                local_images,
                is_image_capability_gap="image" in _names_capability_gap(error, _IMAGES),
                names_image_kind="image" in _named_media_kinds(error),
            )
        ):
            state.checked_webp = True
            state.base, state.transcoded_webp = await webp.transcode_webp_if(True, state.base)
            if state.transcoded_webp:
                state.webp_trigger = error
                log("Retrying model request after transcoding WebP images")
                return Retry(replace(request, messages=_without_media(state.base, known, ids, fallback_prompt)))
        if state.failure is None:
            state.failure = error
            if (
                narrowed := _narrowed_removal(
                    error,
                    sent,
                    known,
                    remaining,
                    log,
                    transcoded_webp=state.transcoded_webp,
                )
            ) is not None:
                removed, rejected = narrowed
                messages = _without_media(state.base, removed, ids | rejected, fallback_prompt)
                state.removed_kinds = remaining - _media_kinds(messages)
                state.stripped_image |= "image" in removed or any(sent[mid] == "image" for mid in rejected)
                inline = error.inline_file_rejection if isinstance(error, InvalidRequest) else None
                if inline is not None and inline.ids and inline.route is not None and rejected == inline.ids:
                    state.inline_retry = inline
                stamp = state.inline_retry is not None
                return Retry(replace(request, messages=messages, stamp_inline_retry_route=stamp))
        state.sent_broad = True
        state.removed_kinds = remaining
        state.stripped_image = state.stripped_image or "image" in remaining
        log("Retrying model request without inline media")
        return Retry(replace(request, messages=_without_media(state.base, present, ids, fallback_prompt)))

    events = attempts(inner, first, without_rejected_media)
    answered_route = None
    async with closing_async_stream(events):
        async for event in events:
            if isinstance(event, TurnCompleted):
                answered_route = event.message.meta.cache_routing
            yield event
    _remember_successful_omissions(state, route, request, answered_route)
