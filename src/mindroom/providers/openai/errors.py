"""Map OpenAI SDK, OpenAI-compatible server, and transport failures to the normalized provider errors.

``retryable`` carries the transient-failure judgment the stream retry wrapper acts on; statuses and
codes are preserved so user-facing messages and compaction can still tell failures apart.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, cast

from mindroom.failure_text import failure_text
from mindroom.llm.errors import (
    QUOTA_EXHAUSTED,
    AuthenticationFailed,
    ContextWindowExceeded,
    InlineFileRejection,
    InvalidRequest,
    ModelSafeguardRefusal,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
)
from mindroom.model_defaults import OPENAI_BASE_URL_DEFAULT, OPENROUTER_BASE_URL_DEFAULT
from mindroom.providers.errors import (
    IMAGE_DOWNLOAD_ERROR_CODES,
    classify_provider_error,
    media_ids,
    part_at,
    path_tokens,
    provider_failure,
    quota_display_error,
    retry_after_seconds,
)
from mindroom.providers.names import is_unpinned_openrouter_route
from mindroom.providers.openai.media import file_part_name
from mindroom.redaction import redact_sensitive_text

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from openai import APIStatusError

    from mindroom.llm.messages import Message
    from mindroom.llm.provider import MediaKind, ModelIdentity, ModelRequest

__all__ = [
    "attribute_openrouter_file_rejection",
    "body_retry_after",
    "codex_inline_file_rejection",
    "provider_error",
    "rejected_download_media",
    "rejected_media",
    "sdk_failures",
    "track_paid_send",
]

# The media kind of each part type the Chat and Responses wires send.
_PART_KINDS: dict[str, MediaKind] = {
    "image_url": "image",
    "input_image": "image",
    "input_audio": "audio",
    "video_url": "video",
    "input_video": "video",
    "file": "file",
    "input_file": "file",
}
# How OpenAI names a rejected image whose ``param`` names no part. Recorded in October 2026: Chat's unreadable image
# ("You uploaded an unsupported image. ...", ``invalid_image_format``) and its image URL it could not download ("Failed
# to download file.", ``invalid_image_url``), and Responses' unreadable image ("The image data you provided does not
# represent a valid image. ...", ``invalid_value`` with ``param: "input"``). The other codes identify image download
# or parse failures.
_IMAGE_CODES = IMAGE_DOWNLOAD_ERROR_CODES | {"invalid_image_format", "image_parse_error", "invalid_image"}
_IMAGE_WORDING = ("does not represent a valid image",)
# How OpenAI names a rejected file whose ``param`` names no part: Azure's ``unsupported_file`` code, Responses'
# unreadable file, recorded in October 2026 without a code or ``param`` ("You uploaded an invalid file. Please try again
# with a different file"), and its reported "The file type you uploaded is not supported. ...".
_FILE_CODES = frozenset({"unsupported_file"})
_FILE_WORDING = ("you uploaded an invalid file", "the file type you uploaded is not supported")
# Responses' reported rejection of a file by its extension: "Expected file type to be a supported format: .pdf but got
# .md."
_REJECTED_EXTENSION = re.compile(r"but got (\.[a-z0-9]{1,16})(?![a-z0-9])")
# OpenRouter wraps upstream 400s in this generic message and puts the upstream payload in ``metadata.raw``.
_OPENROUTER_PROVIDER_ERROR = "Provider returned error"
_MAX_UPSTREAM_DETAIL_CHARS = 500
_OPENROUTER_FILE_VALIDATOR = re.compile(
    rf"{_OPENROUTER_PROVIDER_ERROR}: Invalid file data: '[^'\r\n]+\.file_data'\. "
    r"Expected a base64-encoded data URL with a valid file MIME type \(e\.g\. 'data:[^'\r\n]+'\), "
    r"but got unsupported MIME type '(?P<mime>[\w.+-]+/[\w.+-]+)'\."
    r"(?: Please see \S+ for supported file types\.)?",
)
_TIMEOUT_CODES = {"timeout", "timeout_error", "upstream_timeout", "vector_store_timeout", "408", "504"}
_TIMEOUT_MESSAGE = re.compile(r"\b(?:time[- ]?out|timed out)\b", re.IGNORECASE)


def sdk_failures() -> type[Exception]:
    """Return the exception type adapters map with ``provider_error``; resolved late to keep the SDK unloaded.

    The SDK raises every failure as its own error, a transport failure in a request or a stream included.
    """
    import openai  # noqa: PLC0415 - keep the SDK out of module import time

    return openai.OpenAIError


def _is_openrouter(provider: str, endpoint: str | None) -> bool:
    return provider.casefold() == "openrouter" or (endpoint or "").rstrip("/") == OPENROUTER_BASE_URL_DEFAULT


def _upstream_error_fields(metadata: object) -> tuple[str | None, str | None, str | None]:
    """Read the redacted message and structured fields from OpenRouter's ``metadata.raw`` payload."""
    parsed = metadata.get("raw") if isinstance(metadata, Mapping) else None
    if isinstance(parsed, str):
        if not (stripped := parsed.strip()):
            return None, None, None
        try:
            parsed = json.loads(stripped)
        except ValueError:
            return redact_sensitive_text(stripped, max_length=_MAX_UPSTREAM_DETAIL_CHARS), None, None
    if isinstance(parsed, list) and len(parsed) == 1:
        parsed = parsed[0]
    if not isinstance(parsed, Mapping):
        return None, None, None
    nested = parsed.get("error")
    fields = nested if isinstance(nested, Mapping) else parsed
    message = fields.get("message")
    if not isinstance(message, str) or not message.strip():
        message = parsed.get("message")
    detail = message.strip() if isinstance(message, str) else ""
    code, error_type = fields.get("code"), fields.get("type")
    return (
        redact_sensitive_text(detail, max_length=_MAX_UPSTREAM_DETAIL_CHARS) if detail else None,
        str(code).strip() if isinstance(code, str | int) and not isinstance(code, bool) else None,
        error_type.strip() if isinstance(error_type, str) else None,
    )


def _error_fields(
    body: object,
    *,
    openrouter: bool = False,
    has_http_status: bool = False,
) -> tuple[str | None, str | None, str | None, str | None]:
    """Return the SDK error body's message, code, type, and numeric stream wrapper code, if any."""
    if not isinstance(body, Mapping):
        return (body if isinstance(body, str) and body else None), None, None, None
    fields = cast("Mapping[str, Any]", body)
    message, raw_code, raw_type = fields.get("message"), fields.get("code"), fields.get("type")
    text = message if isinstance(message, str) else None
    code = str(raw_code) if isinstance(raw_code, str | int) and not isinstance(raw_code, bool) else None
    error_type = raw_type if isinstance(raw_type, str) else None
    stream_code = None
    if openrouter and isinstance(metadata := fields.get("metadata"), Mapping):
        if not has_http_status and code and code.isdecimal():
            stream_code = code
        if isinstance(reasons := metadata.get("reasons"), list) and reasons and "flagged_input" in metadata:
            code = "moderation_blocked"
        else:
            detail, upstream_code, upstream_type = _upstream_error_fields(metadata)
            if detail and text == _OPENROUTER_PROVIDER_ERROR:
                text = f"{text}: {detail}"
            if code is None or not code.strip() or code.isdecimal():
                code = upstream_code or code
            if error_type is None or not error_type.strip() or error_type.isdecimal():
                error_type = upstream_type or error_type
    return text, code, error_type, stream_code


def body_retry_after(body: object) -> float | None:
    """Return the reset a Codex usage-limit error body names, in seconds from now, or None.

    The Codex backend names it as ``resets_in_seconds`` or as a ``resets_at`` Unix time, and sends no header.
    """
    fields = cast("Mapping[str, Any]", body) if isinstance(body, Mapping) else {}
    seconds, at = fields.get("resets_in_seconds"), fields.get("resets_at")
    if isinstance(seconds, int | float) and not isinstance(seconds, bool) and seconds > 0:
        return float(seconds)
    if isinstance(at, int | float) and not isinstance(at, bool) and (remaining := at - time.time()) > 0:
        return remaining
    return None


def provider_error(error: Exception, *, provider: str, endpoint: str | None = None) -> ProviderError:
    """Return the normalized error for one SDK or transport failure; ``provider`` is the route's provider name."""
    import openai  # noqa: PLC0415 - keep the SDK out of module import time

    if (failure := provider_failure(error, provider=provider)) is not None:
        return failure
    openrouter = _is_openrouter(provider, endpoint)
    if isinstance(error, openai.APIStatusError):
        message, code, error_type, _stream_code = _error_fields(error.body, openrouter=openrouter, has_http_status=True)
        classify_text = message if message is not None else (error.response.text or str(error))
        retry_after = retry_after_seconds(error.response.headers)
        failure = classify_provider_error(
            classify_text,
            provider=provider,
            status_code=error.status_code,
            code=code,
            error_type=error_type,
            retry_after_seconds=retry_after if retry_after is not None else body_retry_after(error.body),
        )
        return quota_display_error(
            failure,
            message=message,
            body=error.body if error.body is not None else (error.response.text or None),
        )
    if isinstance(error, openai.APIError):
        # The SDK raises an error chunk inside a stream as an ``APIError`` that carries the chunk's ``error`` body.
        message, code, error_type, stream_code = _error_fields(error.body, openrouter=openrouter)
        failure = classify_provider_error(
            message or error.message,
            provider=provider,
            code=code,
            error_type=error_type,
            stream_code=stream_code,
            retry_after_seconds=body_retry_after(error.body),
        )
        return quota_display_error(failure, message=message, body=error.body) if error.body is not None else failure
    return ProviderError(failure_text(error), provider=provider)


# Codes that add no contradiction to these HTTP statuses. Quota names also use the shared classifier below.
_PAID_REJECTION_CODES = {
    402: {"402", "payment_required"},
    429: {"429", "rate_limit_exceeded", "rate_limit_error", "requests", "tokens"},
    503: {"503", "service_unavailable", "overloaded", "overloaded_error"},
}


def _clear_http_rejection(error: APIStatusError, identity: ModelIdentity) -> bool:
    status = error.status_code
    if status != 503 and not (400 <= status < 500 and status not in {408, 409}):
        return False
    message, code, error_type, _ = _error_fields(error.body)
    # This exact direct OpenAI 503 rejects admission; a generic server_error does not.
    if (
        status == 503
        and identity.provider.casefold() == "openai"
        and identity.endpoint == OPENAI_BASE_URL_DEFAULT
        and error_type == "server_error"
        and message == "The server is overloaded or not ready yet."
    ):
        error_type = "overloaded"
    text = message or error.response.text
    names = {name.strip().casefold() for name in (code, error_type) if name and name.strip()}
    metadata = error.body.get("metadata") if isinstance(error.body, Mapping) else None
    # OpenRouter's 402 credit gate returns only a null provider name, before trying any upstream.
    ambiguous_metadata = metadata is not None and not (status == 402 and metadata == {"provider_name": None})
    if (
        names & _TIMEOUT_CODES
        or _TIMEOUT_MESSAGE.search(text)
        or (
            _is_openrouter(identity.provider, identity.endpoint)
            and (ambiguous_metadata or text.casefold().startswith(_OPENROUTER_PROVIDER_ERROR.casefold()))
        )
    ):
        return False
    allowed = _PAID_REJECTION_CODES.get(status)
    if allowed is None:
        return True  # A clear client rejection, but not one that can authorize another alias.
    if isinstance(error.body, Mapping) and (
        "error" in error.body
        or (error.body.get("code") is not None and code is None)
        or (error.body.get("type") is not None and error_type is None)
    ):
        return False
    details = classify_provider_error(text, provider=identity.provider)
    if (
        isinstance(details, (AuthenticationFailed, ContextWindowExceeded, ModelSafeguardRefusal))
        or (status == 503 and (details.code == QUOTA_EXHAUSTED or isinstance(details, RateLimited)))
        or (status != 503 and isinstance(details, ProviderUnavailable))
    ):
        return False
    # A bare 503 status does not distinguish an admission rejection from a gateway failure.
    return (status != 503 or bool(names - {"503"})) and all(
        name in allowed
        or (
            status in {402, 429}
            and classify_provider_error("", provider=identity.provider, code=name).code == QUOTA_EXHAUSTED
        )
        for name in names
    )


@contextmanager
def track_paid_send(request: ModelRequest, identity: ModelIdentity) -> Iterator[None]:
    """Prove a rejection at the SDK send boundary, never from a stream event or a local pipeline failure."""
    history = request.paid_overflow_history
    if request.fallback_model is None or history is None:
        yield
        return

    import openai  # noqa: PLC0415 - keep the SDK out of module import time

    history.paid_alias = request.fallback_model
    history.rejection = None
    # Success here opens the stream, even if it never yields an event. Transport failures are also uncertain.
    already_uncertain = history.uncertain
    history.uncertain = True
    try:
        yield
    except openai.APIStatusError as error:
        if not already_uncertain and _clear_http_rejection(error, identity):
            history.uncertain = False
            if error.status_code in _PAID_REJECTION_CODES:
                history.rejection = error
        raise


def rejected_download_media(
    failure: ProviderError,
    messages: Sequence[Message],
    *,
    openrouter_error: Exception | None = None,
    error_type: str | None = None,
) -> frozenset[str]:
    """Use structured download names when no trustworthy request path is available."""
    import openai  # noqa: PLC0415 - keep the SDK out of module import time

    if not isinstance(failure, InvalidRequest):
        return frozenset()
    code = failure.provider_code
    if isinstance(openrouter_error, openai.APIError):
        _, code, error_type, _ = _error_fields(
            openrouter_error.body,
            openrouter=True,
            has_http_status=isinstance(openrouter_error, openai.APIStatusError),
        )
    names = {name.casefold() for name in (code, error_type) if name}
    return media_ids(messages, "image") if names & IMAGE_DOWNLOAD_ERROR_CODES else frozenset()


def attribute_openrouter_file_rejection(
    failure: ProviderError,
    body: Mapping[str, Any],
    inline_file_ids: Mapping[int, str] | None,
    *,
    identity: ModelIdentity,
    learning_route: str | None,
) -> bool:
    """Handle OpenRouter's wrapped file validator without interpreting either of its rewritten paths."""
    if (
        identity.endpoint != OPENROUTER_BASE_URL_DEFAULT
        or not isinstance(failure, InvalidRequest)
        or failure.status_code != 400
        or (validator := _OPENROUTER_FILE_VALIDATOR.fullmatch(str(failure))) is None
    ):
        return False
    mime = validator["mime"].casefold()
    ids = _rendered_inline_file_ids(body, inline_file_ids, mime) if inline_file_ids else frozenset()
    model_pinned = (
        body.get("model") == identity.id
        and re.fullmatch(r"openai/[\w.-]+", identity.id) is not None
        and not is_unpinned_openrouter_route(identity.id, body)
    )
    failure.inline_file_rejection = InlineFileRejection(ids, learning_route if ids and model_pinned else None)
    return True  # Even without exact IDs, do not fall through to OpenRouter's rewritten indices.


def codex_inline_file_rejection(
    error: Exception,
    failure: InvalidRequest,
    body: Mapping[str, Any],
    inline_file_ids: Mapping[int, str],
    *,
    learning_route: str | None,
) -> InlineFileRejection | None:
    """Recognize a Codex MIME rejection of a rendered inline file, including a raw part without a typed ID."""
    import openai  # noqa: PLC0415 - keep the SDK out of module import time

    if (
        not isinstance(error, openai.BadRequestError)
        or "unsupported mime type" not in str(failure).casefold()
        or not isinstance(error.param, str)
        or not re.fullmatch(r"input\[\d+\]\.content\[\d+\]\.file_data", error.param)
    ):
        return None
    part = part_at(body, path_tokens(error.param))
    if part is None or part.get("type") != "input_file" or not (mime := _data_url_type(part.get("file_data"))):
        return None
    ids = _rendered_inline_file_ids(body, inline_file_ids, mime)
    return InlineFileRejection(ids, learning_route if ids else None)


def rejected_media(  # noqa: PLR0911 - one return per rule
    error: Exception,
    body: Mapping[str, Any],
    messages: Sequence[Message],
    *,
    chat: bool,
    provider: str = "",
    endpoint: str | None = None,
) -> frozenset[str]:
    """Return the ids of the attachments an SDK rejection names, among ``messages``, the ones the request ``body`` sent.

    ``chat`` says the body is a Chat Completions request, else a Responses one. The first rule that matches decides:

    1. A trustworthy ``param`` path names the part's kind, or for a file its type: the files the body sent under the
       part's data-URL type, or the file at the part's URL. A path that ends at a file part's ``type`` names every
       file, as for a model without file input.
    2. A download failure that quotes a URL names the media at that URL.
    3. Responses' "but got .md" names the files the body sent under a name with that extension.
    4. An image code, type, or wording names every image, and a file code, type, or wording every file.

    Anything else, an error without a body included, names none.
    """
    import openai  # noqa: PLC0415 - keep the SDK out of module import time

    if not isinstance(error, openai.APIError):
        return frozenset()
    openrouter = _is_openrouter(provider, endpoint)
    message, code, error_type, _stream_code = _error_fields(
        error.body,
        openrouter=openrouter,
        has_http_status=isinstance(error, openai.APIStatusError),
    )
    text = message or ""
    lowered = text.casefold()
    if isinstance(error.param, str) and not (openrouter and text.startswith(_OPENROUTER_PROVIDER_ERROR)):
        tokens = path_tokens(error.param)
        part = part_at(body, tokens)
        if part is not None and (kind := _PART_KINDS.get(part["type"])) is not None:
            if kind == "file" and tokens[-1:] != ["type"]:
                return _files_like(part, body, messages, chat=chat)
            return media_ids(messages, kind)
    if "download" in lowered and (at_url := _media_at_urls(text, messages)):
        return at_url
    if (extension := _REJECTED_EXTENSION.search(lowered)) is not None:
        names = {name for name, _type in _sent_files(body) if name.casefold().endswith(extension[1])}
        return _files_named(names, messages, chat=chat)
    names = {name.casefold() for name in (code, error_type) if name}
    if names & _IMAGE_CODES or any(wording in lowered for wording in _IMAGE_WORDING):
        return media_ids(messages, "image")
    if names & _FILE_CODES or any(wording in lowered for wording in _FILE_WORDING):
        return media_ids(messages, "file")
    return frozenset()


def _file_fields(part: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the fields of a file part: Chat nests them under ``file``, Responses keeps them on the part."""
    fields = part.get("file") if part["type"] == "file" else part
    return fields if isinstance(fields, Mapping) else {}


def _data_url_type(value: object) -> str | None:
    """Return the MIME type a ``data:`` URL declares, or None for any other value."""
    if not isinstance(value, str) or not value.startswith("data:"):
        return None
    end = value.find(";", len("data:"))
    return value[len("data:") : end if end != -1 else None].casefold() or None


def _sent_file_parts(body: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    """Yield the file fields from each actual part of the sent body."""
    for item in (*_as_list(body.get("messages")), *_as_list(body.get("input"))):
        content = item.get("content") if isinstance(item, Mapping) else None
        for part in _as_list(content):
            if isinstance(part, Mapping) and part.get("type") in ("file", "input_file"):
                yield _file_fields(part)


def _rendered_inline_file_ids(
    body: Mapping[str, Any],
    inline_file_ids: Mapping[int, str],
    mime: str,
) -> frozenset[str]:
    """Attribute a MIME to typed attachment IDs only if every matching wire part maps to one."""
    ids: set[str] = set()
    for fields in _sent_file_parts(body):
        if _data_url_type(fields.get("file_data")) == mime:
            if (media_id := inline_file_ids.get(id(fields))) is None:
                return frozenset()
            ids.add(media_id)
    return frozenset(ids)


def _sent_files(body: Mapping[str, Any]) -> Iterator[tuple[str, str | None]]:
    """Yield the name and data-URL type of each inline file part the body sent."""
    for fields in _sent_file_parts(body):
        if isinstance(name := fields.get("filename"), str):
            yield name, _data_url_type(fields.get("file_data"))


def _as_list(value: object) -> list[Any]:
    return value if isinstance(value, list) else []


def _files_like(
    part: Mapping[str, Any],
    body: Mapping[str, Any],
    messages: Sequence[Message],
    *,
    chat: bool,
) -> frozenset[str]:
    """Return the files a rejected file part stands for: the file at its URL, else every file sent with its type."""
    fields = _file_fields(part)
    if isinstance(url := fields.get("file_url"), str):
        return frozenset(file.id for message in messages for file in message.files or () if file.url == url)
    if (rejected_type := _data_url_type(fields.get("file_data"))) is None:
        return media_ids(messages, "file")
    names = {name for name, sent_type in _sent_files(body) if sent_type == rejected_type}
    return _files_named(names, messages, chat=chat)


def _files_named(names: set[str], messages: Sequence[Message], *, chat: bool) -> frozenset[str]:
    """Return the ids of the files whose parts carry one of ``names`` (``file_part_name``)."""
    return frozenset(
        file.id for message in messages for file in message.files or () if file_part_name(file, chat=chat) in names
    )


def _media_at_urls(text: str, messages: Sequence[Message]) -> frozenset[str]:
    """Return the ids of the images, videos, and files sent by URL whose URL ``text`` quotes."""
    return frozenset(
        item.id
        for message in messages
        for item in (*(message.images or ()), *(message.videos or ()), *(message.files or ()))
        if item.url and item.url in text
    )
