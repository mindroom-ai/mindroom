"""Stdlib-only HTTP/auth transport shared by the script and workflow SDKs."""

from __future__ import annotations

import errno
import json
import os
import socket
import ssl
import sys
import time
from http.client import BadStatusLine, HTTPException, HTTPResponse, IncompleteRead, LineTooLong, RemoteDisconnected
from pathlib import Path
from typing import TYPE_CHECKING, cast
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from mindroom.script_runs.launch_contract import GATEWAY_URL_ENV, MAX_TOKEN_BYTES, RUN_ID_ENV, TOKEN_PATH_ENV

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "GATEWAY_RETRY_GRACE_SECONDS",
    "GATEWAY_RETRY_INITIAL_DELAY_SECONDS",
    "GATEWAY_RETRY_LOG_INTERVAL_SECONDS",
    "GATEWAY_RETRY_MAX_DELAY_SECONDS",
    "GatewayDecodeError",
    "GatewayHTTPError",
    "GatewayRetryBudget",
    "GatewayTransportError",
    "ScriptGatewayTransport",
    "warn_gateway_retry",
]

_CAPABILITY_INVALID_MESSAGE = "The MindRoom script capability token is invalid."
GATEWAY_RETRY_GRACE_SECONDS = 300.0
GATEWAY_RETRY_INITIAL_DELAY_SECONDS = 1.0
GATEWAY_RETRY_MAX_DELAY_SECONDS = 10.0
GATEWAY_RETRY_LOG_INTERVAL_SECONDS = 60.0


class GatewayRetryBudget:
    """Bound one consecutive failure streak, including time spent on the first attempt."""

    def __init__(self, *, initial_delay_seconds: float = GATEWAY_RETRY_INITIAL_DELAY_SECONDS) -> None:
        self._deadline = time.monotonic() + GATEWAY_RETRY_GRACE_SECONDS
        self._delay = min(initial_delay_seconds, GATEWAY_RETRY_MAX_DELAY_SECONDS)

    @property
    def remaining(self) -> float:
        """Seconds left before reconnecting must stop."""
        return self._deadline - time.monotonic()

    def pause(self, wait: Callable[[float], object]) -> None:
        """Back off without waiting past the deadline, optionally waking early when fenced."""
        if (delay := min(self._delay, self.remaining)) > 0:
            wait(delay)
        self._delay = min(2 * self._delay, GATEWAY_RETRY_MAX_DELAY_SECONDS)


def warn_gateway_retry(diagnostic: str, next_warning_at: float) -> float:
    """Warn on stderr when allowed, returning the next warning's earliest time."""
    now = time.monotonic()
    if now >= next_warning_at:
        print(f"Retrying script gateway: {diagnostic}", file=sys.stderr, flush=True)
        return now + GATEWAY_RETRY_LOG_INTERVAL_SECONDS
    return next_warning_at


class GatewayHTTPError(RuntimeError):
    """Non-2xx HTTP response returned by the script gateway."""

    def __init__(
        self,
        *,
        status: int,
        reason: str,
        payload: dict[str, object] | None,
        sent_bytes: int,
    ) -> None:
        raw_detail = payload.get("detail") if payload is not None else None
        self.detail = str(raw_detail) if raw_detail else None
        super().__init__(self.detail or f"Script gateway request failed with status {status}.")
        self.status = status
        self.reason = reason
        self.payload = payload
        self.sent_bytes = sent_bytes


class GatewayTransportError(RuntimeError):
    """Network, timeout, or HTTP protocol error talking to the script gateway."""


class GatewayDecodeError(RuntimeError):
    """Invalid UTF-8 or JSON payload in a 2xx script gateway response."""


class _NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req: Request, fp: object, code: int, msg: str, headers: object, newurl: str) -> None:
        del req, fp, code, msg, headers, newurl


class ScriptGatewayTransport:
    """Authenticated, proxy-bypassing, no-redirect JSON transport for script gateway calls."""

    def __init__(self, *, timeout_seconds: float) -> None:
        self._gateway_url = _validated_gateway_url(_required_env(GATEWAY_URL_ENV))
        self.run_id = _required_env(RUN_ID_ENV)
        self._token = _read_token(Path(_required_env(TOKEN_PATH_ENV)))
        self._timeout_seconds = timeout_seconds
        # Scripts may inherit proxy env vars; never route bearer tokens through a proxy or redirect.
        self._opener = build_opener(ProxyHandler({}), _NoRedirects())

    def request_json(
        self,
        method: str,
        path: str,
        body: object = None,
        *,
        headers: dict[str, str] | None = None,
        timeout_seconds: float | None = None,
    ) -> object:
        """Send one authenticated JSON request to *path* and return the decoded JSON body."""
        data = None if body is None else json.dumps(body, allow_nan=False, separators=(",", ":")).encode("utf-8")
        sent_bytes = len(data or b"")
        request_headers = {
            "Authorization": f"Bearer {self._token}",
            **({"Content-Type": "application/json"} if data is not None else {}),
            **(headers or {}),
        }
        request = Request(  # noqa: S310 - the constructor restricts the gateway to HTTP(S).
            f"{self._gateway_url}/{path.lstrip('/')}",
            data=data,
            headers=request_headers,
            method=method,
        )
        timeout = self._timeout_seconds if timeout_seconds is None else timeout_seconds
        try:
            with self._open(request, timeout_seconds=timeout) as response:
                return json.loads(response.read())
        except HTTPError as exc:
            raise _http_error(exc, sent_bytes=sent_bytes) from exc
        except (OSError, HTTPException) as exc:
            kind = f"URLError / {_failure_kind(exc.reason)}" if isinstance(exc, URLError) else _failure_kind(exc)
            msg = f"Script gateway transport failed: {kind}"
            raise GatewayTransportError(msg) from None
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            msg = "The script gateway returned invalid JSON."
            raise GatewayDecodeError(msg) from exc

    def _open(self, request: Request, *, timeout_seconds: float) -> HTTPResponse:
        return self._opener.open(request, timeout=timeout_seconds)


def _failure_kind(reason: object) -> str:
    """Classify by known types and errno names, never by exception or server text."""
    if isinstance(reason, TimeoutError):
        return "TimeoutError (timed out)"
    if isinstance(reason, socket.gaierror):
        return "gaierror (DNS lookup failed)"
    if isinstance(reason, ssl.SSLError):
        return "SSLError (TLS error)"
    for kind in (RemoteDisconnected, BadStatusLine, IncompleteRead, LineTooLong, HTTPException):
        if isinstance(reason, kind):
            return kind.__name__
    if isinstance(reason, OSError):
        label = next(
            (
                cls.__name__
                for cls in (ConnectionRefusedError, ConnectionResetError, BrokenPipeError)
                if isinstance(reason, cls)
            ),
            "OSError",
        )
        code = errno.errorcode.get(reason.errno) if isinstance(reason.errno, int) else None
        return f"{label} ({code})" if code else label
    return "unclassified failure"


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        msg = f"{name} is required inside a MindRoom background script."
        raise RuntimeError(msg)
    return value


def _validated_gateway_url(raw_url: str) -> str:
    invalid = f"{GATEWAY_URL_ENV} must be an HTTP(S) URL."
    try:
        parsed = urlsplit(raw_url)
        _ = parsed.port
    except ValueError as exc:
        raise RuntimeError(invalid) from exc
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or "?" in raw_url
        or "#" in raw_url
        or any(ch.isspace() for ch in raw_url)
    ):
        raise RuntimeError(invalid)
    return raw_url.rstrip("/")


def _read_token(path: Path) -> str:
    if not path.is_file():
        msg = "The MindRoom script capability token is unavailable."
        raise RuntimeError(msg)
    if path.stat().st_size > MAX_TOKEN_BYTES:
        raise RuntimeError(_CAPABILITY_INVALID_MESSAGE)
    try:
        token = path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        raise RuntimeError(_CAPABILITY_INVALID_MESSAGE) from None
    if not token or not token.isascii() or any(ch.isspace() for ch in token):
        raise RuntimeError(_CAPABILITY_INVALID_MESSAGE)
    return token


def _http_error(exc: HTTPError, *, sent_bytes: int) -> GatewayHTTPError:
    with exc:
        try:
            parsed = json.loads(exc.read())
        except (json.JSONDecodeError, UnicodeDecodeError, OSError, HTTPException):
            parsed = None
    payload = cast("dict[str, object]", parsed) if isinstance(parsed, dict) else None
    return GatewayHTTPError(
        status=exc.code,
        reason=str(exc.reason),
        payload=payload,
        sent_bytes=sent_bytes,
    )
