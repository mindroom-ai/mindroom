"""Tests for the shared stdlib-only script gateway transport."""

from __future__ import annotations

import ast
import errno
import json
import socket
import ssl
import subprocess
import sys
import threading
import traceback
from contextlib import contextmanager
from http.client import BadStatusLine, IncompleteRead, RemoteDisconnected
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.error import URLError

import pytest

import mindroom.workflow as workflow_sdk
from mindroom.script_runs.launch_contract import (
    ENTRY_ENV,
    GATEWAY_URL_ENV,
    MAX_TOKEN_BYTES,
    RUN_ID_ENV,
    TOKEN_PATH_ENV,
    digest_arguments,
)
from mindroom.script_runs.transport import (
    GatewayDecodeError,
    GatewayHTTPError,
    GatewayTransportError,
    ScriptGatewayTransport,
)
from mindroom.script_sdk import MindRoomToolCallError, MindRoomTools
from mindroom.workflow import ToolError, tool

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

_TOKEN = "private-script-capability"  # noqa: S105 - test placeholder, not a real credential.


@contextmanager
def _serve(
    respond: Callable[[BaseHTTPRequestHandler], None],
) -> Iterator[tuple[str, list[tuple[str, str, str | None, str | None, bytes]]]]:
    seen: list[tuple[str, str, str | None, str | None, bytes]] = []

    class Handler(BaseHTTPRequestHandler):
        def _handle(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            seen.append(
                (self.command, self.path, self.headers.get("Authorization"), self.headers.get("Content-Type"), body),
            )
            respond(self)

        do_GET = do_POST = _handle  # noqa: N815 - stdlib HTTP method dispatch names.

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib override.
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/api/script-gateway", seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@contextmanager
def _workflow_lane() -> Iterator[None]:
    workflow_sdk._gateway.cache_clear()
    workflow_sdk._local.lane = workflow_sdk._Lane("")
    try:
        yield
    finally:
        workflow_sdk._local.lane = None
        workflow_sdk._gateway.cache_clear()


def _configure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    gateway_url: str = "http://127.0.0.1:8765/api/script-gateway",
    run_id: str = "run-1",
    token_bytes: bytes | None = None,
) -> Path:
    token_path = tmp_path / "capability"
    token_path.write_bytes(f"{_TOKEN}\n".encode() if token_bytes is None else token_bytes)
    monkeypatch.setenv(GATEWAY_URL_ENV, gateway_url)
    monkeypatch.setenv(RUN_ID_ENV, run_id)
    monkeypatch.setenv(TOKEN_PATH_ENV, str(token_path))
    return token_path


def _send(handler: BaseHTTPRequestHandler, status: int, body: bytes, *, headers: dict[str, str] | None = None) -> None:
    handler.send_response(status)
    for key, value in (headers or {}).items():
        handler.send_header(key, value)
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _send_receipt(handler: BaseHTTPRequestHandler, body: bytes, state: str, **details: object) -> None:
    request = json.loads(body)
    digest = digest_arguments(request["arguments"], structured_shell=request.get("structured_shell", False))
    receipt = {**request, "arguments_digest": digest, "state": state, **details}
    _send(handler, 202 if state == "pending" else 200, json.dumps(receipt).encode())


@pytest.mark.parametrize(
    ("state", "gateway_kind", "kind"),
    [
        ("failed", "tool_failure", "failed"),
        ("failed", "capability_revoked", "unavailable"),
        ("failed", "approval_denied", "denied"),
        ("failed", "result_too_large", "result_unavailable"),
        ("failed", "cancelled", "cancelled"),
        ("indeterminate", "indeterminate", "indeterminate"),
    ],
)
def test_plain_script_tool_translates_gateway_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    state: str,
    gateway_kind: str,
    kind: str,
) -> None:
    """The shared ToolError preserves what a script can conclude about the call."""

    def respond(handler: BaseHTTPRequestHandler) -> None:
        _send_receipt(handler, seen[-1][-1], state, error={"kind": gateway_kind, "message": "Gateway detail"})

    with _serve(respond) as (url, seen):
        _configure(monkeypatch, tmp_path, gateway_url=url)
        monkeypatch.setenv(ENTRY_ENV, "script")
        with pytest.raises(ToolError, match="Gateway detail") as exc:
            tool("website", "read_url")
        assert exc.value.kind == kind
    assert [(method, path) for method, path, *_ in seen] == [("POST", "/api/script-gateway/calls")]


@pytest.mark.parametrize(
    ("stage", "mismatch"),
    [
        pytest.param(None, {}, id="accepted"),
        pytest.param("POST", {"toolkit_name": "notebook"}, id="owner-on-post"),
        pytest.param("GET", {"toolkit_name": "notebook"}, id="owner-on-get"),
        pytest.param("GET", {"toolkit_name": None}, id="null-owner"),
        pytest.param("GET", {"function_name": "other"}, id="wrong-function"),
        pytest.param("GET", {"arguments_digest": "other"}, id="wrong-digest"),
        pytest.param("GET", {"run_id": "other"}, id="wrong-run"),
        pytest.param("GET", {"call_id": "other"}, id="wrong-call"),
    ],
)
def test_background_exact_function_validates_the_original_request_on_post_and_get(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stage: str | None,
    mismatch: dict[str, object],
) -> None:
    """Only the literal omitted-toolkit identity can match a bare request or any of its polls."""

    def respond(handler: BaseHTTPRequestHandler) -> None:
        if stage is None and len(seen) == 1:
            _send(handler, 503, b"{}")
            return
        details: dict[str, object] = {"toolkit_name": "", "result": 8}
        if stage == handler.command:
            details.update(mismatch)
        state = "pending" if handler.command == "POST" else "completed"
        _send_receipt(handler, seen[0][-1], state, **details)

    with _serve(respond) as (url, seen):
        _configure(monkeypatch, tmp_path, gateway_url=url)
        monkeypatch.setenv(ENTRY_ENV, "script")
        if stage is None:
            assert tool("tally", function="score", toolkit="memo") == 8
        else:
            with pytest.raises(ToolError, match=r"different tool request|invalid receipt"):
                tool("tally", function="score", toolkit="memo")
    if stage is None:
        assert [method for method, *_ in seen] == ["POST", "POST", "GET"]
        assert seen[0][-1] == seen[1][-1]
    else:
        assert [method for method, *_ in seen] == (["POST"] if stage == "POST" else ["POST", "GET"])
    request = json.loads(seen[0][-1])
    assert "toolkit_name" not in request
    assert (request["function_name"], request["arguments"]) == ("tally", {"function": "score", "toolkit": "memo"})


def test_background_tool_ignores_cached_keyword_but_accepts_it_in_payload_mapping(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An inherited inline token does not change background's established cache-keyword handling."""

    def respond(handler: BaseHTTPRequestHandler) -> None:
        body = seen[-1][-1]
        owner = json.loads(body).get("toolkit_name", "")
        _send_receipt(handler, body, "completed", toolkit_name=owner, result={"exit_code": 0, "output": "ok"})

    with _serve(respond) as (url, seen):
        _configure(monkeypatch, tmp_path, gateway_url=url)
        monkeypatch.setenv(ENTRY_ENV, "script")
        monkeypatch.setenv("MINDROOM_AGENT_CLI_TOKEN", "unused")
        workflow_sdk.tool("files", "read", path="a", cached=False)
        workflow_sdk.tool("files", "read", {"cached": "payload"}, path="b", cached=False)
        assert workflow_sdk.shell("true", cached=False).ok
        assert tool("run_shell_command", args="true") == {"exit_code": 0, "output": "ok"}
    assert [json.loads(body)["arguments"] for _, _, _, _, body in seen] == [
        {"path": "a"},
        {"cached": "payload", "path": "b"},
        {"args": "true", "kill_after": 3600, "tail": 2000},
        {"args": "true"},
    ]
    assert json.loads(seen[-1][-1])["structured_shell"] is True


@pytest.mark.parametrize("accepted", [False, True])
def test_plain_script_gateway_refusal_after_acceptance_preserves_uncertainty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    accepted: bool,
) -> None:
    """A missing grant prevents dispatch; a missing receipt does not prove that the tool never ran."""

    def respond(handler: BaseHTTPRequestHandler) -> None:
        if accepted and handler.command == "POST":
            _send_receipt(handler, seen[-1][-1], "pending")
        else:
            _send(handler, 404, b'{"detail": "Background script call is unavailable."}')

    with _serve(respond) as (url, seen):
        _configure(monkeypatch, tmp_path, gateway_url=url)
        monkeypatch.setenv(ENTRY_ENV, "script")
        with pytest.raises(ToolError, match="Background script call is unavailable") as exc:
            tool("website", "read_url")
        assert exc.value.kind == ("indeterminate" if accepted else "unavailable")
    assert [method for method, *_ in seen] == (["POST", "GET"] if accepted else ["POST"])


def test_transport_bypasses_env_proxy_and_sends_auth_and_headers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Proxy env vars must never intercept capability-bearing gateway calls."""
    seen_state_headers: list[str | None] = []

    def respond(handler: BaseHTTPRequestHandler) -> None:
        seen_state_headers.append(handler.headers.get("X-Workflow-State"))
        _send(handler, 200, b'{"ok":true}')

    with _serve(respond) as (url, seen):
        _configure(monkeypatch, tmp_path, gateway_url=f"{url}/")
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)

        transport = ScriptGatewayTransport(timeout_seconds=5.0)
        assert transport.run_id == "run-1"
        assert transport.request_json("POST", "calls", {"a": 1}) == {"ok": True}
        assert transport.request_json("GET", "/runs/run-1", headers={"X-Workflow-State": "running"}) == {"ok": True}

    assert seen == [
        ("POST", "/api/script-gateway/calls", f"Bearer {_TOKEN}", "application/json", b'{"a":1}'),
        ("GET", "/api/script-gateway/runs/run-1", f"Bearer {_TOKEN}", None, b""),
    ]
    assert seen_state_headers == [None, "running"]


def test_redirect_is_refused_without_following_or_leaking_token(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A 302 redirect is never followed across transport, script SDK (indeterminate), and workflow SDK."""

    def respond(handler: BaseHTTPRequestHandler) -> None:
        _send(handler, 302, b"", headers={"Location": f"http://localhost:{handler.server.server_port}/stolen"})

    with _serve(respond) as (url, seen):
        _configure(monkeypatch, tmp_path, gateway_url=url)
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)

        with pytest.raises(GatewayHTTPError) as transport_err:
            ScriptGatewayTransport(timeout_seconds=5.0).request_json("POST", "calls", {"x": 1})
        assert transport_err.value.status == 302
        assert _TOKEN not in str(transport_err.value)

        with pytest.raises(MindRoomToolCallError) as script_err:
            MindRoomTools(http_timeout_seconds=5.0, poll_interval_seconds=0.0001).call("website", "read_url")
        assert (script_err.value.kind, script_err.value.retryable, script_err.value.state) == (
            "unexpected_redirect",
            False,
            None,
        )
        assert _TOKEN not in str(script_err.value)

        with _workflow_lane(), pytest.raises(workflow_sdk.WorkflowError, match="302") as wf_err:
            workflow_sdk.tool("files", "read", path="a.txt")
        assert _TOKEN not in str(wf_err.value)

    assert [path for _method, path, *_rest in seen] == [
        "/api/script-gateway/calls",
        "/api/script-gateway/calls",
        "/api/script-gateway/workflow/run-1/nodes",
    ]


@pytest.mark.parametrize("env_name", [GATEWAY_URL_ENV, RUN_ID_ENV, TOKEN_PATH_ENV])
@pytest.mark.parametrize("value", [None, "   "])
def test_missing_or_blank_env_var_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    env_name: str,
    value: str | None,
) -> None:
    """Every required launcher env var must be present and non-blank."""
    _configure(monkeypatch, tmp_path)
    if value is None:
        monkeypatch.delenv(env_name, raising=False)
    else:
        monkeypatch.setenv(env_name, value)

    with pytest.raises(RuntimeError, match=rf"^{env_name} is required inside a MindRoom background script\.$"):
        ScriptGatewayTransport(timeout_seconds=5.0)


@pytest.mark.parametrize(
    "bad_url",
    [
        "ftp://127.0.0.1:8765/api",
        "file:///etc/passwd",
        "not-a-url",
        "http://",
        "http://user:pass@127.0.0.1:8765/api",
        "http://user@127.0.0.1:8765/api",
        "http://@127.0.0.1:8765/api",
        "http://127.0.0.1:8765/api?token=x",
        "http://127.0.0.1:8765/api#frag",
        "http://127.0.0.1:notaport/api",
        "http://127.0.0.1:8765/api path",
    ],
)
def test_invalid_gateway_url_is_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad_url: str) -> None:
    """Only plain HTTP(S) base URLs without credentials, query, fragment, or whitespace are accepted."""
    _configure(monkeypatch, tmp_path, gateway_url=bad_url)

    with pytest.raises(RuntimeError, match=rf"^{GATEWAY_URL_ENV} must be an HTTP\(S\) URL\.$"):
        ScriptGatewayTransport(timeout_seconds=5.0)


def test_missing_or_directory_token_path_reports_unavailable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A missing or non-file capability path reports the stable unavailable error."""
    token_path = _configure(monkeypatch, tmp_path)
    token_path.unlink()
    with pytest.raises(RuntimeError, match=r"^The MindRoom script capability token is unavailable\.$"):
        ScriptGatewayTransport(timeout_seconds=5.0)

    monkeypatch.setenv(TOKEN_PATH_ENV, str(tmp_path))
    with pytest.raises(RuntimeError, match=r"^The MindRoom script capability token is unavailable\.$"):
        ScriptGatewayTransport(timeout_seconds=5.0)


@pytest.mark.parametrize(
    "token_bytes",
    [
        pytest.param(b"", id="empty"),
        pytest.param(b"   \n\t ", id="whitespace-only"),
        pytest.param(b"x" * (MAX_TOKEN_BYTES + 1), id="oversized"),
        pytest.param("capabilité".encode(), id="non-ascii"),
        pytest.param(b"\xff\xfe", id="invalid-utf8"),
        pytest.param(b"secret token", id="internal-space"),
        pytest.param(b"secret\ntoken", id="internal-newline"),
    ],
)
def test_invalid_token_file_contents_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    token_bytes: bytes,
) -> None:
    """Malformed, oversized, non-ASCII, or whitespace-containing tokens are rejected before sending requests."""
    _configure(monkeypatch, tmp_path, token_bytes=token_bytes)

    with pytest.raises(RuntimeError, match=r"^The MindRoom script capability token is invalid\.$") as exc_info:
        ScriptGatewayTransport(timeout_seconds=5.0)
    assert "secret" not in str(exc_info.value)


@pytest.mark.parametrize(
    ("status", "body", "expected_payload", "expected_detail"),
    [
        (
            413,
            b'{"bytes":123,"limit":100,"detail":"too large"}',
            {"bytes": 123, "limit": 100, "detail": "too large"},
            "too large",
        ),
        (400, b'{"detail":""}', {"detail": ""}, None),
        (502, b"<html>bad gateway</html>", None, None),
        (500, b'["not","a","dict"]', None, None),
    ],
)
def test_http_error_parses_payload_detail_and_sent_bytes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    status: int,
    body: bytes,
    expected_payload: dict[str, object] | None,
    expected_detail: str | None,
) -> None:
    """GatewayHTTPError exposes structured payload/detail when present, tolerates non-JSON, and tracks sent_bytes."""
    with _serve(lambda handler: _send(handler, status, body)) as (url, _seen):
        _configure(monkeypatch, tmp_path, gateway_url=url)
        request_body = {"key": "value"}

        with pytest.raises(GatewayHTTPError) as exc_info:
            ScriptGatewayTransport(timeout_seconds=5.0).request_json("POST", "calls", request_body)

    err = exc_info.value
    assert (err.status, err.payload, err.detail) == (status, expected_payload, expected_detail)
    assert err.sent_bytes == len(json.dumps(request_body, separators=(",", ":")).encode("utf-8"))
    assert err.reason


@pytest.mark.parametrize(
    ("failure", "diagnosis"),
    [
        (lambda secret: URLError(TimeoutError(secret)), "URLError / TimeoutError (timed out)"),
        (
            lambda secret: URLError(ConnectionRefusedError(errno.ECONNREFUSED, secret)),
            "URLError / ConnectionRefusedError (ECONNREFUSED)",
        ),
        (lambda secret: OSError(errno.EHOSTUNREACH, secret), "OSError (EHOSTUNREACH)"),
        (lambda secret: socket.gaierror(socket.EAI_AGAIN, secret), "gaierror (DNS lookup failed)"),
        (lambda secret: ssl.SSLError(secret), "SSLError (TLS error)"),
        (RemoteDisconnected, "RemoteDisconnected"),
        (BadStatusLine, "BadStatusLine"),
        (lambda secret: IncompleteRead(secret.encode(), 20), "IncompleteRead"),
        (URLError, "URLError / unclassified failure"),
    ],
)
def test_transport_errors_classify_without_printing_raw_cause(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure: Callable[[str], Exception],
    diagnosis: str,
) -> None:
    """Even the full traceback must omit URL, request data and raw exception text."""
    url = "https://private.example/gateway"
    token_path = _configure(monkeypatch, tmp_path, gateway_url=url)
    transport = ScriptGatewayTransport(timeout_seconds=5.0)
    canaries = [_TOKEN, str(token_path), url, "private-header", "private-body", "private-path"]
    timeouts: list[float] = []

    def fail(*_args: object, timeout: float) -> None:
        timeouts.append(timeout)
        raise failure("\n".join(canaries))

    monkeypatch.setattr(transport._opener, "open", fail)
    header, body, path = canaries[-3:]
    for options in ({}, {"timeout_seconds": 0.25}):
        with pytest.raises(GatewayTransportError) as caught:
            transport.request_json("POST", path, body, headers={"X-Test": header}, **options)
        assert str(caught.value) == f"Script gateway transport failed: {diagnosis}"
        assert caught.value.__cause__ is None
        traceback_text = "".join(traceback.format_exception(caught.value))
        assert all(canary not in traceback_text for canary in canaries)
    assert timeouts == [5.0, 0.25]


@pytest.mark.parametrize("raw_body", [b"not json", b"\xff\xfe"])
def test_invalid_2xx_json_raises_decode_error_and_workflow_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    raw_body: bytes,
) -> None:
    """Malformed 2xx bodies raise GatewayDecodeError and become WorkflowError in workflow.py without looping."""
    with _serve(lambda handler: _send(handler, 200, raw_body)) as (url, seen):
        _configure(monkeypatch, tmp_path, gateway_url=url)

        with pytest.raises(GatewayDecodeError):
            ScriptGatewayTransport(timeout_seconds=5.0).request_json("GET", "run")

        with (
            _workflow_lane(),
            pytest.raises(
                workflow_sdk.WorkflowError,
                match=r"^MindRoom returned an invalid JSON response\.$",
            ),
        ):
            workflow_sdk.tool("files", "read", path="a.txt")

    assert len(seen) == 2


@pytest.mark.parametrize(
    ("module_name", "expected_non_stdlib"),
    [
        ("mindroom.script_runs.launch_contract", set()),
        ("mindroom.script_runs.transport", {"mindroom.script_runs.launch_contract"}),
        ("mindroom.script_sdk", {"mindroom.script_runs.launch_contract", "mindroom.script_runs.transport"}),
        (
            "mindroom.workflow",
            {
                "mindroom.script_runs.launch_contract",
                "mindroom.script_runs.transport",
                "mindroom.agent_cli.workflow_bridge",
                "mindroom.script_sdk",
            },
        ),
        (
            "mindroom.agent_cli.workflow_bridge",
            {"mindroom.agent_cli.client", "mindroom.agent_cli.json_io", "mindroom.workflow"},
        ),
        ("mindroom.agent_cli.ptc_runner", {"mindroom.workflow"}),
        ("mindroom.agent_cli.client", {"mindroom.agent_cli.json_io", "mindroom.agent_cli.shell_contract"}),
        ("mindroom.agent_cli.json_io", {"mindroom.json_utils"}),
        ("mindroom.agent_cli.shell_contract", set()),
        ("mindroom.json_utils", set()),
    ],
)
def test_script_process_modules_import_only_stdlib_and_declared_closure(
    module_name: str,
    expected_non_stdlib: set[str],
) -> None:
    """Each listed script-process module's direct imports stay within stdlib and the declared closure."""
    source = Path(__file__).resolve().parents[1] / "src" / Path(*module_name.split(".")).with_suffix(".py")
    tree = ast.parse(source.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            if node.module == "mindroom":
                imported.update(f"mindroom.{alias.name}" for alias in node.names)
            else:
                imported.add(node.module or "")
    foreign = {name for name in imported if name.partition(".")[0] not in sys.stdlib_module_names}
    assert foreign == expected_non_stdlib


def test_durable_workflow_import_does_not_load_the_cli_bridge() -> None:
    """Start a fresh durable interpreter, with an inherited CLI token that must not win."""
    result = subprocess.run(
        [
            sys.executable,
            "-P",
            "-c",
            """\
import os
import sys

os.environ['MINDROOM_SCRIPT_RUN_ID'] = 'durable'
os.environ['MINDROOM_SCRIPT_ENTRY'] = 'workflow'
os.environ['MINDROOM_AGENT_CLI_TOKEN'] = 'unused'
from mindroom.workflow import WorkflowError, tool

try:
    tool('files', 'read', path='example.txt')
except WorkflowError as exc:
    assert 'inside main(args)' in str(exc), exc
else:
    raise AssertionError('A durable call needs a workflow lane')
assert not any(name.startswith('mindroom.agent_cli') for name in sys.modules)
""",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
