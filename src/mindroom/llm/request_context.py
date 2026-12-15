"""The context callers bind around model requests, the logging context and the request headers, and a JSON view of values.

Request telemetry (``LLM usage`` lines, the opt-in request log) attributes each provider request to the agent,
session, and correlation id bound here; the context travels with the task, so stages wrapped around the
adapter read it without being handed it. The request headers travel the same way to the adapters that send them.
"""

from __future__ import annotations

import base64
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, fields, is_dataclass
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from mindroom.llm.errors import ProviderError

__all__ = [
    "REQUEST_ATTRIBUTION_FIELDS",
    "JSONValue",
    "RequestAttribution",
    "apply_request_headers",
    "bind_llm_request_log_context",
    "bind_request_headers",
    "capture_idle_timeout_error",
    "current_llm_request_log_context",
    "has_bound_request_headers",
    "json_safe",
    "record_idle_timeout_error",
]

type _JSONScalar = str | int | float | bool | None
type JSONValue = _JSONScalar | list["JSONValue"] | dict[str, "JSONValue"]

_REQUEST_CONTEXT = ContextVar[dict[str, JSONValue] | None]("mindroom_llm_request_log_context", default=None)
_REQUEST_HEADERS: ContextVar[Callable[[], Mapping[str, str]] | None] = ContextVar(
    "mindroom_llm_request_headers",
    default=None,
)


@dataclass(slots=True)
class _IdleTimeoutError:
    error: ProviderError | None = None


_IDLE_TIMEOUT_ERROR = ContextVar[_IdleTimeoutError | None]("mindroom_idle_timeout_error", default=None)


@contextmanager
def capture_idle_timeout_error() -> Iterator[_IdleTimeoutError]:
    """Capture an adapter's failure for the owner of this single stream read deadline."""
    read = _IdleTimeoutError()
    token = _IDLE_TIMEOUT_ERROR.set(read)
    try:
        yield read
    finally:
        _IDLE_TIMEOUT_ERROR.reset(token)


def record_idle_timeout_error(error: ProviderError) -> None:
    """Offer an error to the deadline owner without changing cancellation propagation."""
    if (read := _IDLE_TIMEOUT_ERROR.get()) is not None:
        read.error = error


@dataclass(frozen=True, slots=True, kw_only=True)
class RequestAttribution:
    """The turn a provider request belongs to, as its request-log context names it; the turn's prompts stay out."""

    agent_id: str
    session_id: str
    room_id: str | None
    thread_id: str | None
    reply_to_event_id: str | None
    requester_id: str | None
    correlation_id: str | None


# The request-log context keys that attribute a request to its turn, which the usage line and response record repeat.
REQUEST_ATTRIBUTION_FIELDS = tuple(attribute.name for attribute in fields(RequestAttribution))


def json_safe(value: object) -> JSONValue:
    """Return ``value`` as JSON-serializable data.

    Dataclasses become dicts, bytes become base64 text as the provider SDKs send media, and other unknown values
    become their ``repr``.
    """
    # The request log converts every value of every request, so plain JSON values skip the checks for other types.
    value_type = type(value)
    if value_type is str or value_type is int or value_type is float or value_type is bool or value is None:
        return cast("JSONValue", value)
    if value_type is not dict and value_type is not list and not isinstance(value, type) and is_dataclass(value):
        value = asdict(value)
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in cast("dict[Any, Any]", value).items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [json_safe(item) for item in cast("Any", value)]
    if isinstance(value, str | int | float | bool):
        return value
    return repr(value)


def current_llm_request_log_context() -> dict[str, JSONValue]:
    """Return a detached copy of the request-log context bound to the current task."""
    return cast("dict[str, JSONValue]", json_safe(_REQUEST_CONTEXT.get() or {}))


@contextmanager
def bind_llm_request_log_context(**context: object) -> Iterator[None]:
    """Bind per-run request metadata so log entries can be attributed later; None values are left out."""
    bound = {key: json_safe(value) for key, value in context.items() if value is not None}
    token = _REQUEST_CONTEXT.set({**(_REQUEST_CONTEXT.get() or {}), **bound} or None)
    try:
        yield
    finally:
        _REQUEST_CONTEXT.reset(token)


@contextmanager
def bind_request_headers(headers: Callable[[], Mapping[str, str]] | None) -> Iterator[None]:
    """Bind the headers of OpenAI-family, Claude, and Gemini generation requests sent in this context, read as each is sent."""
    token = _REQUEST_HEADERS.set(headers)
    try:
        yield
    finally:
        _REQUEST_HEADERS.reset(token)


def has_bound_request_headers() -> bool:
    """Return whether dispatch has a header callback without calling it."""
    return _REQUEST_HEADERS.get() is not None


def apply_request_headers(kwargs: dict[str, Any]) -> tuple[dict[str, Any], Mapping[str, str]]:
    """Return dispatch arguments with the bound headers applied, and the raw injected headers for route checks.

    OpenAI-family and Claude callers can use ``extra_headers``; Gemini merges the returned headers into its
    generation options. Read the callback once, only at dispatch.
    """
    headers = _REQUEST_HEADERS.get()
    if headers is None:
        return kwargs, {}
    injected = headers()
    return {**kwargs, "extra_headers": {**(kwargs.get("extra_headers") or {}), **injected}}, injected
