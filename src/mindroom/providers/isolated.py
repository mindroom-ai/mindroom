"""Audited text-only routes whose actual SDK dispatch can be pinned to one destination."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, override

import httpx2

from mindroom.providers.identity import model_identity
from mindroom.providers.names import provider_route
from mindroom.providers.openai.build import configured_openai_operation

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator

    from mindroom.config.models import ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import ModelProvider, ModelRequest, StreamEvent

__all__ = [
    "IsolatedHttpClient",
    "IsolatedModelRoute",
    "isolated_model_logging",
    "resolve_isolated_model_route",
    "stateless_config",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class IsolatedModelRoute:
    """One configured model alias and the exact provider operation its isolated request can reach."""

    model_name: str
    provider: str
    model_id: str
    api: Literal["chat_completions", "responses"]
    endpoint: str


_VENDOR_HOST = "api.openai.com"
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
# Reject rather than silently discarding unreviewed request or client options that could reroute or retain input.
_ALLOWED_SETTINGS = frozenset(
    {
        "api_key",
        "base_url",
        "client_params",
        "timeout",
        "max_tokens",
        "max_completion_tokens",
        "max_output_tokens",
        "reasoning_effort",
        "reasoning",
        "temperature",
        "top_p",
        "store",
    },
)
_ALLOWED_WIRE_FIELDS = frozenset(
    {
        "model",
        "input",
        "include",
        "messages",
        "stream",
        "stream_options",
        "store",
        "reasoning",
        "reasoning_effort",
        "max_tokens",
        "max_completion_tokens",
        "max_output_tokens",
        "temperature",
        "top_p",
        "tool_choice",
    },
)


def resolve_isolated_model_route(model_name: str, model: ModelConfig, paths: RuntimePaths) -> IsolatedModelRoute | None:
    """Resolve a credential-free operation URL with the same endpoint and API precedence as the normal adapter."""
    provider = provider_route(model.provider)
    settings = model.extra_kwargs or {}
    client = settings.get("client_params") or {}
    if (
        provider not in {"openai", "llama_cpp"}
        or settings.keys() - _ALLOWED_SETTINGS
        or not isinstance(client, Mapping)
        or client.keys() - {"base_url"}
    ):
        return None
    reasoning = settings.get("reasoning")
    if reasoning is not None and (not isinstance(reasoning, dict) or reasoning.keys() - {"effort", "summary"}):
        return None
    try:
        endpoint, responses = configured_openai_operation(model, paths)
        base = httpx2.URL(endpoint)
    except (TypeError, ValueError, httpx2.InvalidURL):
        return None
    if base.userinfo or base.query or base.fragment or base.raw_path.rstrip(b"/") != b"/v1":
        return None
    official = base.host == _VENDOR_HOST and base.scheme == "https" and base.port is None and provider == "openai"
    local = base.host in _LOCAL_HOSTS and base.scheme in {"http", "https"}
    if not (official or local):
        return None
    operation = "responses" if responses else "chat/completions"
    return IsolatedModelRoute(
        model_name=model_name,
        provider=provider,
        model_id=model_identity(model).id,
        api="responses" if responses else "chat_completions",
        endpoint=f"{str(base).rstrip('/')}/{operation}",
    )


def stateless_config(model: ModelConfig, route: IsolatedModelRoute) -> ModelConfig:
    """Pin the audited operation, keeping ordinary provider behavior unchanged for all other requests."""
    settings = dict(model.extra_kwargs or {})
    settings.pop("client_params", None)
    settings.pop("store", None)
    operation = "/responses" if route.api == "responses" else "/chat/completions"
    settings["base_url"] = route.endpoint.removesuffix(operation)
    if route.api == "responses":
        settings["store"] = False
    elif httpx2.URL(route.endpoint).host == _VENDOR_HOST:
        settings["extra_body"] = {"store": False}
    return model.model_copy(update={"api": route.api, "extra_kwargs": settings})


_PRIVATE_REQUEST: ContextVar[bool] = ContextVar("isolated_model_request", default=False)


class _PrivateRequestFilter(logging.Filter):
    @override
    def filter(self, record: logging.LogRecord) -> bool:
        return not _PRIVATE_REQUEST.get()


_PRIVATE_FILTER = _PrivateRequestFilter()


@contextmanager
def isolated_model_logging() -> Iterator[None]:
    """Suppress SDK and transport wire diagnostics for this call, not other live responses."""
    for name in (
        "openai._base_client",
        "openai._response",
        "openai._legacy_response",
        "openai.resources.responses.responses",
        "httpx2",
        "httpcore.http11",
        "httpcore.connection",
        "httpcore2.http11",
        "httpcore2.connection",
        "mindroom.providers.openai.chat",
        "mindroom.providers.openai.responses",
    ):
        logging.getLogger(name).addFilter(_PRIVATE_FILTER)
    token = _PRIVATE_REQUEST.set(True)
    try:
        yield
    finally:
        _PRIVATE_REQUEST.reset(token)


async def _ignore_send(_body: Mapping[str, Any]) -> None:
    """The dispatch evidence for this request belongs to the guarded HTTP send, not SDK preparation."""


@dataclass(frozen=True, slots=True, repr=False)
class _GuardedBody(httpx2.AsyncByteStream):
    payload: bytes
    validate: Callable[[], bool] | None
    source_current: Callable[[], Awaitable[bool]]

    def require_current(self, *, source_is_current: bool = True) -> None:
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise asyncio.CancelledError
        allowed = source_is_current is True and self.validate is not None and self.validate() is True
        if task is not None and task.cancelling():
            raise asyncio.CancelledError
        if not allowed:
            msg = "Isolated model dispatch refused."
            raise ValueError(msg)

    @override
    async def __aiter__(self) -> AsyncIterator[bytes]:
        # Opening the connection and writing headers can outlast the earlier source proof.
        self.require_current(source_is_current=await self.source_current())
        yield self.payload


class IsolatedHttpClient(httpx2.AsyncClient):
    """One request, without redirects, environment proxies, or a second handoff."""

    def __init__(
        self,
        route: IsolatedModelRoute,
        prepare_dispatch: Callable[[], Awaitable[Callable[[], bool] | None]],
        *,
        source_current: Callable[[], Awaitable[bool]],
    ) -> None:
        super().__init__(trust_env=False, follow_redirects=False)
        self.route = route
        self._prepare_dispatch = prepare_dispatch
        self._source_current = source_current
        self._on_dispatch = _ignore_send
        self._sent = False

    def stream_once(self, inner: ModelProvider, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """Move the existing attempt recorder to the actual dispatch boundary."""
        self._on_dispatch = request.on_send
        return inner.stream(replace(request, on_send=_ignore_send))

    @override
    async def send(self, request: httpx2.Request, **kwargs: Any) -> httpx2.Response:
        """Refuse any SDK operation other than the single expected text completion."""
        if (
            self._sent
            or request.method != "POST"
            or request.url != httpx2.URL(self.route.endpoint)
            or request.headers.get("host") != request.url.netloc.decode("ascii")
        ):
            msg = "Unexpected isolated model operation."
            raise ValueError(msg)
        payload = request.content
        body = json.loads(payload)
        require_no_store = self.route.api == "responses" or request.url.host == _VENDOR_HOST
        if (
            not isinstance(body, dict)
            or body.keys() - _ALLOWED_WIRE_FIELDS
            or body.get("model") != self.route.model_id
            or body.get("store", False) is not False
            or body.get("tool_choice", "none") != "none"
            or body.get("include", []) not in ([], ["reasoning.encrypted_content"])
            or (require_no_store and body.get("store") is not False)
        ):
            msg = "Isolated model dispatch refused."
            raise ValueError(msg)
        guarded = _GuardedBody(payload, await self._prepare_dispatch(), self._source_current)
        guarded.require_current()
        self._sent = True
        await self._on_dispatch(body)
        guarded.require_current()
        request.stream = guarded
        return await super().send(request, stream=kwargs.get("stream", False), follow_redirects=False)
