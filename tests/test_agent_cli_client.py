"""Stdlib transport never follows redirects or exposes capability contents."""

# ruff: noqa: D103
from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import uuid4

import pytest

from mindroom.agent_cli.client import AgentCliClient, AgentCliUnavailableError
from mindroom.agent_cli.main import main
from tests.workers_run_frames import command_frames


@pytest.mark.parametrize("redirect", [False, True])
def test_real_http_client_and_redirect_fence(monkeypatch: pytest.MonkeyPatch, redirect: bool) -> None:
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            seen.append(
                (
                    self.path,
                    self.headers.get("Authorization"),
                    json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
                ),
            )
            self.send_response(307 if redirect else 200)
            if redirect:
                self.send_header("Location", f"http://localhost:{self.server.server_port}/stolen")
            self.end_headers()
            self.wfile.write(b'{"status":"queued"}')

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib override
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("MINDROOM_AGENT_CLI_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("MINDROOM_AGENT_CLI_TOKEN", "private-capability")
    # Shells inherit proxy settings, but the grant must go straight to MindRoom, never to a proxy.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    payload = {"operation": "tools.call", "call_id": str(uuid4()), "toolkit": "a", "function": "b", "arguments": {}}
    try:
        if redirect:
            with pytest.raises(AgentCliUnavailableError) as error:
                AgentCliClient().operation(payload)
            assert "private-capability" not in str(error.value)
        else:
            assert AgentCliClient().operation(payload) == {"status": "queued"}
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert seen == [("/api/agent-cli/operations", "Bearer private-capability", payload)]


def test_stdin_chunks_share_one_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    """A command's stdin is many small requests, so they go over one connection, also after the server closed it."""
    seen: list[tuple[tuple[str, int], str, str | None, dict[str, object]]] = []
    close_after = [2]

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            chunk = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.client_address, self.path, self.headers.get("Authorization"), chunk))
            body = json.dumps({"open": not chunk["eof"]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            # As a server does with a connection that stayed idle: the next chunk finds it closed.
            self.close_connection = len(seen) == close_after[0]

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib override
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("MINDROOM_AGENT_CLI_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("MINDROOM_AGENT_CLI_TOKEN", "private-capability")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    call_id = str(uuid4())
    client = AgentCliClient()
    try:
        answers = [client.stdin(call_id, seq, b"hi", eof=False) for seq in range(2)]
        # The connection the server closed is replaced once the chunk that found it closed is sent again.
        with pytest.raises(AgentCliUnavailableError):
            client.stdin(call_id, 2, b"", eof=True)
        answers.append(client.stdin(call_id, 2, b"", eof=True))
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert answers == [{"open": True}, {"open": True}, {"open": False}]
    assert {(path, grant) for _, path, grant, _ in seen} == {
        (f"/api/agent-cli/calls/{call_id}/stdin", "Bearer private-capability"),
    }
    assert [chunk["seq"] for *_, chunk in seen] == [0, 1, 2]
    assert seen[0][0] == seen[1][0] != seen[2][0]


@pytest.mark.parametrize("status", [200, 409])
def test_workers_run_handles_a_truncated_chunked_stream_without_resubmitting(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status: int,
) -> None:
    submitted: list[str] = []
    polled: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.end_headers()
            if self.path.endswith("/stdin"):
                self.wfile.write(b'{"open":false}')
                return
            submitted.append(payload["call_id"])
            self.wfile.write(b'{"status":"running"}')

        def do_GET(self) -> None:
            polled.append(self.path)
            if len(polled) == 1:
                self.send_response(status)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b"20\r\npartial")  # Close before the advertised chunk is complete.
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"".join(json.dumps(frame).encode() + b"\n" for frame in command_frames(b"shard ok\n")))

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib override
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("MINDROOM_AGENT_CLI_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("MINDROOM_AGENT_CLI_TOKEN", "private-capability")
    try:
        exit_code = main(["workers", "run", "w", "--", "true"])
    finally:
        server.shutdown()
        server.server_close()
        thread.join()

    [call_id] = submitted
    output = capsys.readouterr()
    if status == 200:
        assert exit_code == 0
        assert polled == [f"/api/agent-cli/calls/{call_id}/stream"] * 2
        assert (output.out, output.err) == ("shard ok\n", "")
    else:
        assert exit_code == 255
        assert polled == [f"/api/agent-cli/calls/{call_id}/stream"]
        assert "Agent CLI request was rejected" in output.err


@pytest.mark.parametrize("timeout", [0, 1])
def test_wait_timeout_returns_pending_receipt(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    timeout: int,
) -> None:
    call_id = str(uuid4())
    now = 0.0
    polls: list[float] = []
    paths: list[str] = []

    def advance(seconds: float) -> None:
        nonlocal now
        now += seconds

    monkeypatch.setattr("mindroom.agent_cli.main.time.monotonic", lambda: now)
    monkeypatch.setattr("mindroom.agent_cli.main.time.sleep", advance)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            polls.append(now)
            paths.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"call_id": call_id, "status": "waiting"}).encode())

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib override
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("MINDROOM_AGENT_CLI_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("MINDROOM_AGENT_CLI_TOKEN", "private-capability")
    try:
        assert main(["calls", "wait", call_id, "--timeout", str(timeout)]) == 3
        assert json.loads(capsys.readouterr().out) == {"call_id": call_id, "status": "waiting"}
        assert polls[0] == 0
        assert all(poll < timeout for poll in polls[1:])
        expected_first_path = f"/api/agent-cli/calls/{call_id}" + (f"?wait={timeout}" if timeout > 0 else "")
        assert paths[0] == expected_first_path
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (
            b'{"detail":"This shell command\'s Bash call has ended; call mindroom-agent from a Bash call that is still running"}',
            "Agent CLI request was rejected: This shell command's Bash call has ended; call mindroom-agent from a Bash call that is still running",
        ),
        (b"<html>conflict</html>", "Agent CLI request was rejected"),
    ],
)
def test_rejection_relays_server_detail(
    monkeypatch: pytest.MonkeyPatch,
    body: bytes,
    expected: str,
) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(409)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib override
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("MINDROOM_AGENT_CLI_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("MINDROOM_AGENT_CLI_TOKEN", "private-capability")
    payload = {"operation": "tools.call", "call_id": str(uuid4()), "toolkit": "a", "function": "b", "arguments": {}}
    try:
        with pytest.raises(ValueError, match="rejected") as error:
            AgentCliClient().operation(payload)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert str(error.value) == expected


@pytest.mark.parametrize("token", ["", "private capability", "private-capabilité", "x" * 4097])
def test_malformed_grant_is_unavailable_without_echo(monkeypatch: pytest.MonkeyPatch, token: str) -> None:
    monkeypatch.setenv("MINDROOM_AGENT_CLI_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("MINDROOM_AGENT_CLI_TOKEN", token)
    with pytest.raises(AgentCliUnavailableError, match="authority is unavailable") as error:
        AgentCliClient()
    assert "capabilit" not in str(error.value)


def test_unreachable_api_names_the_address_but_not_the_grant(monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
    monkeypatch.setenv("MINDROOM_AGENT_CLI_URL", url)
    monkeypatch.setenv("MINDROOM_AGENT_CLI_TOKEN", "private-capability")
    payload = {"operation": "tools.call", "call_id": str(uuid4()), "toolkit": "a", "function": "b", "arguments": {}}
    with pytest.raises(AgentCliUnavailableError, match="outcome is unknown") as error:
        AgentCliClient().operation(payload)
    assert url in str(error.value)
    assert "private-capability" not in str(error.value)


def test_operations_reuse_http_and_reconnect_with_the_same_call_id(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.client_address, payload))
            body = b'{"status":"completed","outcome":5}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            # The server may time out a keep-alive socket after responding, without a Connection: close header.
            self.close_connection = len(seen) == 2

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib override
            del format, args

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        monkeypatch.setenv("MINDROOM_AGENT_CLI_URL", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("MINDROOM_AGENT_CLI_TOKEN", "private-capability")
        client = AgentCliClient()
        template = {"operation": "tools.call", "toolkit": "a", "function": "b", "wait": 1}
        payloads = [template | {"call_id": str(uuid4())} for _ in range(3)]
        try:
            assert [client.operation(payload)["outcome"] for payload in payloads] == [5, 5, 5]
        finally:
            server.shutdown()
            thread.join()
    assert [payload for _, payload in seen] == payloads
    assert seen[0][0] == seen[1][0] != seen[2][0]


@pytest.mark.parametrize(
    ("body", "length", "error"),
    [(b'{"content":', None, ValueError), (b"1", 2, AgentCliUnavailableError), (b'{"content":"read"}', None, None)],
    ids=["invalid-json", "truncated-number", "valid-result"],
)
def test_client_acks_only_after_decoding_even_if_ack_fails(
    monkeypatch: pytest.MonkeyPatch,
    body: bytes,
    length: int | None,
    error: type[Exception] | None,
) -> None:
    call_id = str(uuid4())
    acks = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            assert self.path == f"/api/agent-cli/calls/{call_id}/result"
            self.send_response(200)
            if length is not None:
                self.send_header("Content-Length", str(length))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            acks.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(503)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib override
            del format, args

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        monkeypatch.setenv("MINDROOM_AGENT_CLI_URL", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("MINDROOM_AGENT_CLI_TOKEN", "private-capability")
        client = AgentCliClient()
        try:
            if error is None:
                assert client.call_result(call_id) == {"content": "read"}
            else:
                with pytest.raises(error, match=r"strict JSON|outcome is unknown"):
                    client.call_result(call_id)
        finally:
            server.shutdown()
            thread.join()
    assert acks == (
        [("/api/agent-cli/operations", {"operation": "calls.result.ack", "call_id": call_id})] if error is None else []
    )
