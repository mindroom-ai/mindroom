"""Run one Olm-authenticated request against the isolated client API."""
# These exceptions take closed protocol codes, not interpolated messages.
# ruff: noqa: EM101

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from fastapi.routing import _get_scope_effective_route_context
from starlette.routing import Route, compile_path

from mindroom.matrix.authenticated_user import AUTHENTICATED_USER_SCOPE_KEY
from mindroom.matrix.http_protocol import (
    NULL_BODY_STATUSES,
    HttpProtocolError,
    filter_request_headers,
    filter_response_headers,
    validate_http_path,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from starlette.types import ASGIApp, Message, Scope

    from mindroom.matrix.authenticated_user import AuthenticatedMatrixUser
    from mindroom.matrix.http_protocol import HttpMatrixRequest

__all__ = ["ROUTE_TEMPLATE_SCOPE_KEY", "SECRET_ANSWER_PATH", "invoke_client_api_asgi", "is_secret_answer_path"]

ROUTE_TEMPLATE_SCOPE_KEY = "mindroom.route_template"
SECRET_ANSWER_PATH = "/api/rooms/{room_id}/secret-requests/{request_id}"  # noqa: S105 - route template
_SECRET_ANSWER_ROUTE, _, _ = compile_path(SECRET_ANSWER_PATH)


def is_secret_answer_path(decoded_path: str) -> bool:
    """Match the decoded ASGI path with the router's trailing-slash normalization."""
    return _SECRET_ANSWER_ROUTE.fullmatch(decoded_path.rstrip("/")) is not None


def _route_template(scope: Scope) -> str | None:
    if isinstance(template := scope.get(ROUTE_TEMPLATE_SCOPE_KEY), str):
        return template
    # FastAPI's scope route is the original route, without any router inclusion prefixes.
    if (matched := _get_scope_effective_route_context(scope)) is not None:
        return matched.path_format
    route = scope.get("route")
    return route.path_format if isinstance(route, Route) else None


async def invoke_client_api_asgi(  # noqa: C901 - ASGI framing and body limits are checked at the boundary
    asgi_app: ASGIApp,
    *,
    request: HttpMatrixRequest,
    body: bytes,
    authenticated_user: AuthenticatedMatrixUser,
    timeout_seconds: float,
    max_response_bytes: int,
    reserve_response_bytes: Callable[[int], bool],
) -> tuple[int, dict[str, str], bytes, str]:
    """Build a fresh in-process scope and bound the body as ASGI emits it, not after collection."""
    path, raw_path = validate_http_path(request.path)
    headers = [(key.encode("ascii"), value.encode()) for key, value in filter_request_headers(request.headers).items()]
    headers.append((b"content-length", str(len(body)).encode("ascii")))
    scope: Scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": request.method,
        "scheme": "https",
        "path": path,
        "raw_path": raw_path,
        "query_string": request.query.encode(),
        "root_path": "",
        "headers": headers,
        "client": ("matrix-olm", 0),
        "server": ("matrix-http.internal", 0),
        AUTHENTICATED_USER_SCOPE_KEY: authenticated_user,
    }
    finished = asyncio.Event()
    delivered = False
    status: int | None = None
    response_headers: dict[str, str] = {}
    response_body = bytearray()

    async def receive() -> Message:
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        await finished.wait()
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        nonlocal status, response_headers
        if message["type"] == "http.response.start" and status is None:
            value = message["status"]
            if type(value) is not int or not 200 <= value <= 599:
                raise HttpProtocolError("internal_error")
            status = value
            # ASGI (and Starlette Headers) represents HTTP header values as Latin-1 bytes.
            response_headers = filter_response_headers(
                status,
                {key.decode("latin-1"): val.decode("latin-1") for key, val in message.get("headers", ())},
            )
            return
        if message["type"] != "http.response.body" or status is None or finished.is_set():
            raise HttpProtocolError("internal_error")
        if status not in NULL_BODY_STATUSES and request.method != "HEAD":
            chunk = message.get("body", b"")
            size = len(chunk)
            if len(response_body) + size > max_response_bytes:
                raise HttpProtocolError("body_too_large")
            if not reserve_response_bytes(size):
                # Reads can be retried; mutations may already have committed.
                raise HttpProtocolError("overloaded" if request.method == "GET" else "internal_error")
            response_body.extend(chunk)
        if not message.get("more_body", False):
            finished.set()

    if timeout_seconds <= 0:
        raise TimeoutError
    async with asyncio.timeout(timeout_seconds):
        await asgi_app(scope, receive, send)
    if status is None or not finished.is_set():
        raise HttpProtocolError("internal_error")
    template = _route_template(scope)
    return status, response_headers, bytes(response_body), f"{request.method} {template}" if template else "unmatched"
