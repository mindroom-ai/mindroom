"""Policy checks on Google GenAI requests after the SDK's async preparation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from aiohttp import TraceConfig

from mindroom.llm.request_context import check_model_dispatch

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import httpx
    import httpx2
    from aiohttp import ClientRequest, ClientResponse, ClientSession, TraceRequestHeadersSentParams
    from google.genai import Client

_UPLOAD_COMMAND = "x-goog-upload-command"
_MODEL_PATHS = (":streamGenerateContent", ":embedContent", ":predict")


async def _check_aiohttp_model(
    request: ClientRequest,
    send: Callable[[ClientRequest], Awaitable[ClientResponse]],
) -> ClientResponse:
    if request.url.path.endswith(_MODEL_PATHS):
        check_model_dispatch()
    return await send(request)


def with_aiohttp_dispatch_check(options: dict[str, Any]) -> dict[str, Any]:
    """Attach a request middleware so the guard runs even when Google auth manages the underlying session."""
    http = options["http_options"]
    args = http.get("async_client_args") or {}
    if http.get("httpx_async_client") is not None or args.get("transport") is not None:
        return options
    middlewares = args.get("middlewares")
    if middlewares is None and (session := http.get("aiohttp_client")) is not None:
        middlewares = session._middlewares
    args = {**args, "middlewares": (*(middlewares or ()), _check_aiohttp_model)}
    return {**options, "http_options": {**http, "async_client_args": args}}


async def _check_aiohttp_upload(
    _session: ClientSession,
    _context: object,
    params: TraceRequestHeadersSentParams,
) -> None:
    if params.headers.get(_UPLOAD_COMMAND, "").startswith("upload"):
        check_model_dispatch()


async def _check_httpx_dispatch(request: httpx.Request | httpx2.Request) -> None:
    if request.url.path.endswith(_MODEL_PATHS) or request.headers.get(_UPLOAD_COMMAND, "").startswith("upload"):
        check_model_dispatch()


_UPLOAD_TRACE = TraceConfig()
_UPLOAD_TRACE.on_request_headers_sent.append(_check_aiohttp_upload)
_UPLOAD_TRACE.freeze()


def guard_httpx_dispatch(client: Client) -> None:
    """Install a stateless hook on the SDK's HTTPX transport, without replacing the client or connection pool."""
    api = client._api_client
    if api._use_aiohttp():
        return
    http = api._async_httpx_client
    assert http is not None  # The async SDK uses aiohttp or an async HTTPX client.
    loop_client = getattr(http, "_client_for_running_loop", None)
    if loop_client is not None and getattr(http, "_per_loop", False):
        http = loop_client()
    hooks = http.event_hooks["request"]
    if _check_httpx_dispatch not in hooks:
        hooks.append(_check_httpx_dispatch)


async def guard_upload_requests(client: Client) -> None:
    """The SDK's resumable uploader uses its transport for every chunk and retry, but omits request middleware."""
    api = client._api_client
    if api._use_aiohttp():
        traces = (await api._get_aiohttp_session()).trace_configs
        if _UPLOAD_TRACE not in traces:
            traces.append(_UPLOAD_TRACE)
    else:
        guard_httpx_dispatch(client)


__all__ = ["guard_httpx_dispatch", "guard_upload_requests", "with_aiohttp_dispatch_check"]
