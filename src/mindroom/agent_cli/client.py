"""Small stdlib HTTP client using only server-injected CLI authority."""

from __future__ import annotations

__all__ = [
    "AgentCliClient",
    "AgentCliRefusedError",
    "AgentCliStreamDrainedError",
    "AgentCliUnavailableError",
]

import base64
import os
from contextlib import contextmanager, suppress
from http import HTTPStatus
from http.client import HTTPConnection, HTTPException, HTTPSConnection, IncompleteRead, RemoteDisconnected
from threading import Lock
from typing import TYPE_CHECKING, cast
from urllib.parse import urlsplit
from uuid import UUID
from weakref import finalize

from mindroom.agent_cli.json_io import (
    MAX_ENVELOPE_BYTES,
    MAX_LONG_POLL_SECONDS,
    MAX_RAW_RESULT_BYTES,
    STREAM_SHUTDOWN_LINE,
    STREAM_SHUTDOWN_QUERY,
    canonical_json,
    read_json,
)
from mindroom.agent_cli.shell_contract import (
    AGENT_CLI_TOKEN_ENV,
    AGENT_CLI_URL_ENV,
    AGENT_CLI_WINDOW_ENV,
    AGENT_CLI_WINDOW_HEADER,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from http.client import HTTPResponse

_HTTP_TIMEOUT_SECONDS = 30
_CANCEL_TIMEOUT_SECONDS = 8


class AgentCliUnavailableError(RuntimeError):
    """Authority or transport could not yield a known response."""


class AgentCliRefusedError(AgentCliUnavailableError):
    """The server answered a request with a 4xx it gave no reason for, so it did not act on it."""


class AgentCliStreamDrainedError(Exception):
    """The listener released the stream before the shell owner stops its process group."""


def _read_bounded(response: HTTPResponse, max_bytes: int) -> bytes:
    payload = response.read(max_bytes + 1)
    # With a size argument, http.client can return a short Content-Length body without raising.
    if len(payload) <= max_bytes and response.length:
        raise IncompleteRead(payload, response.length)
    return payload


def _rejection(response: HTTPResponse) -> ValueError:
    """Relay the server's bounded ``detail`` so the caller learns why it was refused."""
    msg = "Agent CLI request was rejected"
    try:
        body = read_json(_read_bounded(response, MAX_ENVELOPE_BYTES))
    except (OSError, HTTPException, ValueError):
        body = None
    match body:
        case {"detail": str(detail)} if detail:
            return ValueError(f"{msg}: {detail}")
        case _:
            return ValueError(msg)


def _envelope(payload: bytes) -> dict[str, object]:
    result = read_json(payload)
    if not isinstance(result, dict):
        msg = "Agent CLI returned an invalid envelope"
        raise AgentCliUnavailableError(msg)
    return cast("dict[str, object]", result)


def _close_connections(stdin: HTTPConnection, idle: list[HTTPConnection]) -> None:
    stdin.close()
    for connection in idle:
        connection.close()


class AgentCliClient:
    """Use the response's grant from the environment; never print it or follow redirects."""

    def __init__(self) -> None:
        self._url = os.environ.get(AGENT_CLI_URL_ENV, "").rstrip("/")
        self._token = os.environ.get(AGENT_CLI_TOKEN_ENV, "")
        self._window = os.environ.get(AGENT_CLI_WINDOW_ENV)
        parsed = urlsplit(self._url)
        try:
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username
                or parsed.password
                or parsed.query
                or parsed.fragment
                or parsed.path
                or not self._token
                or len(self._token) > 4096
                or not self._token.isascii()
                or any(character.isspace() for character in self._token)
            ):
                raise ValueError  # noqa: TRY301 - Normalize configuration errors without exposing token data.
        except ValueError as exc:
            msg = "Agent CLI authority is unavailable"
            raise AgentCliUnavailableError(msg) from exc
        # Connect directly: no environment proxy or redirect can receive the grant.
        self._connection_type = HTTPSConnection if parsed.scheme == "https" else HTTPConnection
        self._netloc = parsed.netloc
        self._pool_lock = Lock()
        self._idle: list[HTTPConnection] = []
        # A stream and the command's stdin can run concurrently with one another and with normal requests.
        self._stdin = self._connection_type(self._netloc, timeout=_HTTP_TIMEOUT_SECONDS)
        # At process exit the daemon forwarding stdin can still be using its socket.
        finalize(self, _close_connections, self._stdin, self._idle).atexit = False

    def operation(self, payload: dict[str, object], *, timeout: float = _HTTP_TIMEOUT_SECONDS) -> dict[str, object]:
        """Submit an operation; any stale-socket retry sends the identical payload and call ID."""
        return self._request("/api/agent-cli/operations", canonical_json(payload).encode("utf-8"), timeout=timeout)

    def receipt(
        self,
        call_id: str,
        *,
        timeout: float = _HTTP_TIMEOUT_SECONDS,
        wait: float | None = None,
        after_progress: int | None = None,
    ) -> dict[str, object]:
        """Read one canonical call ID, optionally long-polling up to 25 seconds."""
        route = f"/api/agent-cli/calls/{UUID(call_id)}"
        params: list[str] = []
        if wait is not None and wait > 0:
            params.append(f"wait={min(wait, MAX_LONG_POLL_SECONDS):g}")
        if after_progress is not None and after_progress >= 0:
            params.append(f"after_progress={after_progress}")
        if params:
            route = f"{route}?{'&'.join(params)}"
        return self._request(route, timeout=min(timeout, _HTTP_TIMEOUT_SECONDS))

    def call_result(self, call_id: str) -> object:
        """Fetch and decode a referenced result, then acknowledge it to release its server buffer."""
        call_id = str(UUID(call_id))
        with self._response(f"/api/agent-cli/calls/{call_id}/result", timeout=_HTTP_TIMEOUT_SECONDS) as response:
            payload = _read_bounded(response, MAX_RAW_RESULT_BYTES)
        result = read_json(payload, max_bytes=MAX_RAW_RESULT_BYTES)
        with suppress(AgentCliUnavailableError, ValueError):
            self.operation(
                {"operation": "calls.result.ack", "call_id": call_id},
                timeout=_CANCEL_TIMEOUT_SECONDS,
            )
        return result

    def cancel(self, call_id: str, *, timeout: float = _CANCEL_TIMEOUT_SECONDS) -> dict[str, object]:
        """Idempotently cancel one canonical call ID."""
        return self._request(
            f"/api/agent-cli/calls/{UUID(call_id)}/cancel",
            b"",
            timeout=min(timeout, _HTTP_TIMEOUT_SECONDS),
        )

    def stdin(self, call_id: str, seq: int, data: bytes, *, eof: bool) -> dict[str, object]:
        """Write chunk ``seq`` to a streamed command's stdin, once however often it is sent; ValueError refuses it."""
        chunk = {"seq": seq, "b": base64.b64encode(data).decode("ascii"), "eof": eof}
        route, body = f"/api/agent-cli/calls/{UUID(call_id)}/stdin", canonical_json(chunk).encode("utf-8")
        try:
            # The chunks share a connection; one the server closed is opened again when this chunk is sent again.
            self._stdin.request("POST", route, body, self._headers())
            response = self._stdin.getresponse()
            payload = _read_bounded(response, MAX_ENVELOPE_BYTES)
        except (OSError, HTTPException) as exc:
            self._stdin.close()
            msg = f"Agent CLI transport outcome is unknown; check that this shell can reach {self._url}"
            raise AgentCliUnavailableError(msg) from exc
        if response.status != HTTPStatus.OK:
            # A 408, 429 or 5xx passes, so the chunk is sent again; any other answer is the same next time.
            passing = response.status in {408, 429} or response.status >= HTTPStatus.INTERNAL_SERVER_ERROR
            msg = f"HTTP {response.status}"
            raise (AgentCliUnavailableError if passing else ValueError)(msg)
        return _envelope(payload)

    def _headers(self) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self._token}", "Content-Type": "application/json"}
        if self._window:
            headers[AGENT_CLI_WINDOW_HEADER] = self._window
        return headers

    def stream(self, call_id: str) -> Iterator[dict[str, object]]:
        """Yield frames through the receipt, or raise if the listener hands teardown back to the owner."""
        route = f"/api/agent-cli/calls/{UUID(call_id)}/stream?{STREAM_SHUTDOWN_QUERY}=1"
        with self._response(route, pooled=False) as response:
            while line := response.readline(MAX_ENVELOPE_BYTES + 2):
                if line == STREAM_SHUTDOWN_LINE:
                    msg = "MindRoom released the command's output stream during shutdown"
                    raise AgentCliStreamDrainedError(msg)
                yield _envelope(line.rstrip(b"\n"))

    def _request(
        self,
        route: str,
        data: bytes | None = None,
        *,
        timeout: float = _HTTP_TIMEOUT_SECONDS,
    ) -> dict[str, object]:
        with self._response(route, data, timeout=timeout) as response:
            return _envelope(_read_bounded(response, MAX_ENVELOPE_BYTES))

    @contextmanager
    def _response(
        self,
        route: str,
        data: bytes | None = None,
        *,
        timeout: float = _HTTP_TIMEOUT_SECONDS,
        pooled: bool = True,
    ) -> Iterator[HTTPResponse]:
        """Check out one idle connection at most; never replay a stream claim or an interrupted response body."""
        with self._pool_lock:
            idle = self._idle.pop() if pooled and self._idle else None
        connection = idle or self._connection_type(self._netloc, timeout=timeout)
        failure: ValueError | None = None
        try:
            response = self._exchange(connection, route, data, timeout=timeout)
            with response:
                if response.status in {400, 409, 413, 422}:
                    failure = _rejection(response)
                elif not 200 <= response.status < 300:
                    msg = "Agent CLI authority or transport is unavailable"
                    refused = HTTPStatus.BAD_REQUEST <= response.status < HTTPStatus.INTERNAL_SERVER_ERROR
                    raise (AgentCliRefusedError if refused else AgentCliUnavailableError)(msg)
                else:
                    yield response
                reusable = pooled and response.isclosed() and connection.sock is not None
            if reusable:
                with self._pool_lock:
                    if not self._idle:
                        self._idle.append(connection)
                        connection = None
        except (OSError, HTTPException, ValueError) as exc:
            # Name the address so a blocked route back to MindRoom is diagnosable from the shell.
            msg = f"Agent CLI transport outcome is unknown; check that this shell can reach {self._url}"
            raise AgentCliUnavailableError(msg) from exc
        finally:
            if connection is not None:
                connection.close()
        if failure is not None:
            raise failure

    def _exchange(self, connection: HTTPConnection, route: str, data: bytes | None, *, timeout: float) -> HTTPResponse:
        connection.timeout = timeout
        sock = connection.sock
        if sock is not None:
            sock.settimeout(timeout)
        method = "GET" if data is None else "POST"
        headers = self._headers()
        replayed = False
        while True:
            try:
                connection.request(method, route, data, headers)
                response = connection.getresponse()
            except (RemoteDisconnected, BrokenPipeError, ConnectionResetError):
                # Pooled routes are read-only or idempotent, including tools.call with its caller-generated ID.
                if replayed or sock is None:
                    raise
                replayed = True
                connection.close()
            else:
                break
        if replayed and method == "POST" and response.status == HTTPStatus.UNAUTHORIZED:
            response.close()
            msg = "Agent CLI transport outcome is unknown; authority was lost when retrying the request"
            raise AgentCliUnavailableError(msg)
        return response
