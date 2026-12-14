"""Authenticated internal computer HTTP routes."""

import asyncio
import json
import os
import shutil
import tempfile
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Never

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from structlog.testing import capture_logs

from mindroom.api import sandbox_runner, sandbox_runner_app, sandbox_worker_prep, worker_computer
from mindroom.api.sandbox_runner import initialize_sandbox_runner_app
from mindroom.api.worker_computer import router
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.custom_tools.browser import BrowserTools
from mindroom.tool_system.authoring import tool
from mindroom.tool_system.media_transport import decode_media_result
from mindroom.tool_system.tool_function import ToolValue
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, resolve_worker_key
from mindroom.worker_computer.rfb import RfbClientFilter
from mindroom.worker_computer.runtime import WorkerComputerRuntime
from mindroom.worker_computer.worker_browser import WorkerBrowserRuntime
from mindroom.workers.backends.local import local_worker_state_paths_for_root
from mindroom.workers.models import WorkerHandle
from mindroom.workers.protocol import WORKER_PROTOCOL_VERSION, ExecuteResponse
from tests.support.plugins import replace_test_tool_factory
from tests.test_worker_computer_runtime import FakeDisplay

RUNNER_TOKEN = "test-runner-token"  # noqa: S105 - isolated test credential


def test_internal_routes_require_runner_token_and_preserve_stopped_status(tmp_path: Path) -> None:
    """Internal routes deny missing tokens and do not restart stopped displays."""
    app = FastAPI()
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    initialize_sandbox_runner_app(app, paths, config=Config(), runner_token=RUNNER_TOKEN)
    app.state.worker_computer = WorkerComputerRuntime(FakeDisplay())
    app.include_router(router)
    with TestClient(app) as client:
        assert client.get("/computer").status_code == 401
        headers = {"X-Mindroom-Sandbox-Token": RUNNER_TOKEN}
        response = client.post("/computer/start", headers=headers)
        assert response.status_code == 200
        assert response.json()["state"] == "ready"
        response = client.post("/computer/control", headers=headers, json={"session_id": "viewer", "action": "take"})
        assert response.status_code == 409
        assert (
            client.post(
                "/computer/control",
                headers=headers,
                json={"session_id": "other", "action": "take"},
            ).status_code
            == 409
        )
        client.post("/computer/control", headers=headers, json={"session_id": "viewer", "action": "stop"})
        assert client.get("/computer", headers=headers).json()["state"] == "stopped"


def _dedicated_writer_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_env: dict[str, str],
) -> tuple[FastAPI, dict[str, object], Path]:
    """Return a runner pinned to writer's dedicated user_agent worker, a browser call payload for it, and its root."""
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="writer",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id="session",
    )
    worker_key = resolve_worker_key("user_agent", identity, agent_name="writer")
    root = tmp_path / "worker"
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=root,
        process_env={
            **process_env,
            "MINDROOM_SANDBOX_DEDICATED_WORKER_KEY": worker_key,
            "MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT": str(root),
        },
    )
    app = FastAPI()
    initialize_sandbox_runner_app(app, paths, config=Config(), runner_token=RUNNER_TOKEN)
    app.include_router(sandbox_runner.router)
    prepared = sandbox_worker_prep.PreparedWorkerRequest(
        handle=WorkerHandle("test", worker_key, "http://worker/execute", "secret", "ready", "docker", 0, 0),
        paths=local_worker_state_paths_for_root(root),
        base_dir=root / "workspace",
    )
    monkeypatch.setattr(sandbox_worker_prep, "prepare_worker_request", lambda **_kwargs: prepared)
    payload: dict[str, object] = {
        "protocol": WORKER_PROTOCOL_VERSION,
        "tool_name": "browser",
        "function_name": "browser_control",
        "worker_key": worker_key,
        "worker_scope": "user_agent",
        "execution_identity": asdict(identity),
        "private_agent_names": [],
        "kwargs": {},
    }
    return app, payload, root


@pytest.mark.parametrize("worker_scope", ["user_agent", None])
def test_two_execute_requests_reuse_browser_and_disabled_uses_subprocess(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    worker_scope: str | None,
) -> None:
    """Intercept only validated browser calls; preserve the dedicated subprocess fallback."""
    app, payload, root = _dedicated_writer_worker(tmp_path, monkeypatch, {"MINDROOM_WORKER_COMPUTER_ENABLED": "true"})
    app.state.worker_computer = WorkerComputerRuntime(FakeDisplay())
    pages = {}

    @tool(name="browser_control")
    async def browser_control(self: BrowserTools, action: str, targetId: str | None = None) -> str:  # noqa: N803
        if action == "open":
            pages[id(self)] = "target-one"
        return json.dumps({"targetId": pages.get(id(self)), "same_target": targetId == pages.get(id(self))})

    @tool(name="browser_read")
    async def browser_read(self: BrowserTools, action: str, targetId: str | None = None) -> str:  # noqa: N803
        del action
        return json.dumps({"targetId": pages.get(id(self)), "same_target": targetId == pages.get(id(self))})

    async def subprocess(*_args: object, **_kwargs: object) -> ExecuteResponse:
        return ExecuteResponse(ok=True, result="subprocess")

    monkeypatch.setattr(BrowserTools, "browser_control", browser_control)
    monkeypatch.setattr(BrowserTools, "browser_read", browser_read)
    monkeypatch.setattr(sandbox_runner, "_execute_request_subprocess", subprocess)
    payload["kwargs"] = {"action": "open"}
    if worker_scope is None:
        payload.pop("worker_scope")
    headers = {"X-Mindroom-Sandbox-Token": RUNNER_TOKEN}
    with TestClient(app) as client:
        first = client.post("/api/sandbox-runner/execute", headers=headers, json=payload)
        if worker_scope is None:
            assert first.status_code == 200, first.text
            assert first.json()["failure_kind"] == "tool"
            assert "user_agent" in first.json()["error"]
            assert not pages
            return
        assert first.status_code == 200, first.text
        assert json.loads(first.json()["result"])["targetId"] == "target-one"
        payload["function_name"] = "browser_read"
        payload["kwargs"] = {"action": "tabs", "targetId": "target-one"}
        second = client.post("/api/sandbox-runner/execute", headers=headers, json=payload)
        assert json.loads(second.json()["result"])["same_target"] is True
        payload["kwargs"]["mindroom_output_path"] = "tabs.json"
        saved = client.post("/api/sandbox-runner/execute", headers=headers, json=payload)
        receipt = saved.json()["result"]["mindroom_tool_output"]
        assert receipt["status"] == "saved_to_file"
        assert json.loads((root / "workspace" / "tabs.json").read_text())["same_target"] is True
        app.state.worker_computer = None
        assert (
            client.post("/api/sandbox-runner/execute", headers=headers, json=payload).json()["result"] == "subprocess"
        )


@pytest.mark.parametrize("runtime", ["headless", "computer"])
def test_worker_browser_call_reaches_its_own_time_limit_past_a_shorter_runner_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runtime: str,
) -> None:
    """The runner lets a browser call reach its own limit, so the model learns the call ran out of time."""
    app, payload, _root = _dedicated_writer_worker(
        tmp_path,
        monkeypatch,
        {"MINDROOM_SANDBOX_RUNNER_SUBPROCESS_TIMEOUT_SECONDS": "1"},
    )
    if runtime == "computer":
        app.state.worker_computer = WorkerComputerRuntime(FakeDisplay())
    else:
        app.state.worker_browser = WorkerBrowserRuntime()
    monkeypatch.setattr("mindroom.custom_tools.browser.HOST_CALL_TIMEOUT_SECONDS", 1.5)
    monkeypatch.setattr("mindroom.browser.call_limit.HOST_CALL_TIMEOUT_SECONDS", 1.5)

    async def unresponsive_status(_self: BrowserTools, _profile_name: str) -> Never:
        await asyncio.Event().wait()
        raise AssertionError

    monkeypatch.setattr(BrowserTools, "_status_payload", unresponsive_status)
    payload |= {"function_name": "browser_read", "kwargs": {"action": "status"}, "run_as_job": True}
    with TestClient(app) as client:
        response = client.post(
            "/api/sandbox-runner/execute",
            headers={"X-Mindroom-Sandbox-Token": RUNNER_TOKEN},
            json=payload,
        )

    assert response.json()["error"] == (
        "Sandbox tool execution failed: HostCallTimeLimitError: Browser action=status did not finish within 1.5 "
        "seconds, so MindRoom stopped waiting for it. Work it already sent to the page, such as a running script or a "
        "pending upload, may continue. Check the tab with action=tabs: close it with action=close if it is marked "
        "unresponsive, and otherwise take a snapshot before acting on it again."
    )


@pytest.fixture
def socket_dir() -> Iterator[Path]:
    """Bind Unix sockets outside pytest's temp root, which a long TMPDIR can push past the ~107-byte limit."""
    path = Path(tempfile.mkdtemp(prefix="mr-rfb-", dir="/tmp"))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.mark.parametrize("termination", ["normal", "text", "protocol", "bug"])
def test_rfb_stream(  # noqa: PLR0915 - transport lifecycle through teardown
    tmp_path: Path,
    socket_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    termination: str,
) -> None:
    """Watcher input is filtered on the worker even when the viewer sends raw key bytes."""
    received = bytearray()
    display = FakeDisplay()
    display.socket_path = socket_dir / "rfb"
    runtime = WorkerComputerRuntime(display)

    async def echo(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while data := await reader.read(4096):
                received.extend(data)
                writer.write(data)
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        server = await asyncio.start_unix_server(echo, path=display.socket_path)
        await runtime.ensure_started()
        yield
        await runtime.close()
        server.close()
        await server.wait_closed()

    app = FastAPI(lifespan=lifespan)
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    initialize_sandbox_runner_app(app, paths, config=Config(), runner_token=RUNNER_TOKEN)
    app.state.worker_computer = runtime
    app.include_router(router)
    headers = {"X-Mindroom-Sandbox-Token": RUNNER_TOKEN}
    key = bytes.fromhex("0401000000000061")
    update = bytes.fromhex("03010000000005000320")
    hello = b"RFB 003.008\n\x01\x01"
    with TestClient(app) as client, capture_logs() as logs:
        generation = client.get("/computer", headers=headers).json()["generation"]
        with client.websocket_connect(
            f"/computer/stream?session_id=viewer&generation={generation}",
            headers=headers,
        ) as ws:
            ws.send_bytes(hello + key[:3])
            assert ws.receive_bytes() == hello
            ws.send_bytes(key[3:] + update)
            assert ws.receive_bytes() == update
            assert key not in received
            takeover = client.post(
                "/computer/control",
                headers=headers,
                json={"session_id": "viewer", "action": "take"},
            )
            assert takeover.status_code == 200
            ws.send_bytes(key)
            assert ws.receive_bytes() == key
            assert (
                client.post(
                    "/computer/control",
                    headers=headers,
                    json={"session_id": "other", "action": "take"},
                ).status_code
                == 409
            )
            if termination == "bug":

                def fail_parser(*_args: object, **_kwargs: object) -> Never:
                    message = "credential-bearing-secret"
                    raise KeyError(message)

                monkeypatch.setattr(RfbClientFilter, "feed", fail_parser)
                ws.send_bytes(key)
            elif termination == "text":
                ws.send_text("credential-bearing-secret")
            elif termination == "protocol":
                ws.send_bytes(b"\x07")
            if termination != "normal":
                with pytest.raises(WebSocketDisconnect):
                    ws.receive_bytes()
        assert client.get("/computer", headers=headers).json()["controller_session_id"] is None
        assert [entry["ended_by"] for entry in logs if entry["event"] == "Worker computer stream ended"] == [["viewer"]]
        rejections = [entry for entry in logs if entry["event"] == "Worker computer stream rejected client input"]
        assert [entry["reason"] for entry in rejections] == (
            ["Unsupported RFB client message."] if termination == "protocol" else []
        )
        if termination == "bug":
            assert any(entry.get("error_type") == "KeyError" for entry in logs)
        assert "credential-bearing-secret" not in str(logs)
        assert all(not entry.get("exc_info") for entry in logs)


@pytest.mark.asyncio
async def test_worker_stream_cancellation_drains_socket_and_exact_ownership(  # noqa: PLR0915 - real transport ownership through repeated cancellation
    tmp_path: Path,
    socket_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated cancellation during sibling drain cannot strand the Unix socket or viewer lease."""
    runtime = WorkerComputerRuntime(FakeDisplay())
    runtime.display.socket_path = socket_dir / "cancellation-rfb"
    status = await runtime.ensure_started()
    closed = asyncio.Event()

    async def peer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await reader.read()
        finally:
            writer.close()
            await writer.wait_closed()
            closed.set()

    server = await asyncio.start_unix_server(peer, path=runtime.display.socket_path)
    app = FastAPI()
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    initialize_sandbox_runner_app(app, paths, config=Config(), runner_token=RUNNER_TOKEN)
    app.state.worker_computer = runtime
    messages: asyncio.Queue[dict] = asyncio.Queue()
    await messages.put({"type": "websocket.connect"})
    accepted, draining, proceed = (asyncio.Event() for _ in range(3))

    async def send(message: dict) -> None:
        if message["type"] == "websocket.accept":
            accepted.set()

    websocket = WebSocket(
        {"type": "websocket", "app": app, "headers": [(b"x-mindroom-sandbox-token", RUNNER_TOKEN.encode())]},
        messages.get,
        send,
    )
    downstream = worker_computer._display_to_client

    async def pause_drain(reader: asyncio.StreamReader, socket: WebSocket) -> None:
        try:
            await downstream(reader, socket)
        finally:
            draining.set()
            await proceed.wait()

    monkeypatch.setattr(worker_computer, "_display_to_client", pause_drain)
    handler = asyncio.create_task(worker_computer.stream(websocket, "viewer", status["generation"]))
    try:
        await asyncio.wait_for(accepted.wait(), timeout=1)
        await runtime.take_control("viewer")
        await messages.put({"type": "websocket.disconnect", "code": 1000})
        await asyncio.wait_for(draining.wait(), timeout=1)
        for _ in range(3):
            handler.cancel()
            await asyncio.sleep(0)
        assert not handler.done(), "Cancellation escaped before socket and ownership cleanup"
        proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await handler
        assert runtime.status()["controller_session_id"] is None
        assert not runtime._streams
        await asyncio.wait_for(closed.wait(), timeout=1)
    finally:
        proceed.set()
        await asyncio.gather(handler, return_exceptions=True)
        await runtime.close()
        server.close()
        server.abort_clients()
        await server.wait_closed()


@pytest.mark.parametrize("enabled", [True, False])
def test_native_functions_reuse_one_guarded_session(  # noqa: PLR0915 - full HTTP ownership lifecycle
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
) -> None:
    """Current native names route through one retained toolkit; disabled mode fails closed."""
    from mindroom.worker_computer.mcp_provider import WorkerBrowserMCP  # noqa: PLC0415

    app, payload, root = _dedicated_writer_worker(
        tmp_path,
        monkeypatch,
        {"MINDROOM_WORKER_COMPUTER_ENABLED": str(enabled).lower()},
    )
    computer = WorkerComputerRuntime(FakeDisplay())
    app.state.worker_browser = WorkerBrowserRuntime()
    if enabled:
        app.state.worker_computer = computer
    calls = []

    async def execute(self: WorkerBrowserMCP, name: str, arguments: dict[str, object]) -> ToolValue:
        calls.append((id(self), name, arguments))
        return ToolValue(content=name)

    monkeypatch.setattr(WorkerBrowserMCP, "execute", execute)
    payload |= {"tool_name": "browser_mcp", "function_name": "browser_snapshot"}
    headers = {"X-Mindroom-Sandbox-Token": RUNNER_TOKEN}
    with TestClient(app) as client:
        for name in ["browser_snapshot", "browser_tabs", "browser_close"]:
            payload["function_name"] = name
            payload["kwargs"] = {"action": "list"} if name == "browser_tabs" else {}
            response = client.post("/api/sandbox-runner/execute", headers=headers, json=payload)
            if not enabled:
                assert response.status_code == 400
                assert not calls
                return
            assert response.status_code == 200, response.text
            assert response.json()["ok"], response.text
            result = decode_media_result(response.json()["result"])
            assert result.content == name
        assert [call[1] for call in calls] == ["browser_snapshot", "browser_tabs", "browser_close"]
        payload["function_name"] = "browser_snapshot"
        payload["kwargs"] = {"mindroom_output_path": "snapshot.txt"}
        saved = client.post("/api/sandbox-runner/execute", headers=headers, json=payload)
        receipt = decode_media_result(saved.json()["result"])["mindroom_tool_output"]
        assert receipt["status"] == "saved_to_file"
        assert (root / "workspace" / "snapshot.txt").read_text() == "browser_snapshot"
        assert len({call[0] for call in calls}) == 1
        generation = computer.status()["generation"]
        client.portal.call(computer.attach_stream, "viewer", generation)
        client.portal.call(computer.take_control, "viewer")
        for name in ["browser_snapshot", "browser_tabs", "browser_close"]:
            payload["function_name"] = name
            payload["kwargs"] = {"action": "list"} if name == "browser_tabs" else {}
            denied = client.post("/api/sandbox-runner/execute", headers=headers, json=payload)
            assert denied.json()["ok"] is False
            assert "under user control" in denied.json()["error"]
        assert len(calls) == 4
        payload["function_name"] = "browser_run_code_unsafe"
        payload["kwargs"] = {}
        unsupported = client.post("/api/sandbox-runner/execute", headers=headers, json=payload)
        assert unsupported.json()["failure_kind"] == "tool"
        payload["function_name"] = "browser_snapshot"
        replace_test_tool_factory(monkeypatch, "browser_mcp", lambda: type(None))
        replaced = client.post("/api/sandbox-runner/execute", headers=headers, json=payload)
        assert replaced.json()["failure_kind"] == "tool"
        assert "built-in browser factory" in replaced.json()["error"]
        assert len(calls) == 4
        client.portal.call(computer.close)


@pytest.mark.parametrize(
    ("provider", "function"),
    [("browser", "browser_read"), ("browser", "browser_control"), ("browser_mcp", "browser_snapshot")],
)
@pytest.mark.parametrize("agent_name", [[], {}, ["writer"], {"name": "writer"}, 7, True])
def test_computer_execute_rejects_malformed_agent_name(
    tmp_path: Path,
    provider: str,
    function: str,
    agent_name: object,
) -> None:
    """Arbitrary identity values fail the call before provider dispatch."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    app = FastAPI()
    initialize_sandbox_runner_app(app, paths, config=Config(), runner_token=RUNNER_TOKEN)
    app.state.worker_computer = WorkerComputerRuntime(FakeDisplay())
    app.include_router(sandbox_runner.router)
    with TestClient(app) as client:
        response = client.post(
            "/api/sandbox-runner/execute",
            headers={"X-Mindroom-Sandbox-Token": RUNNER_TOKEN},
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": provider,
                "function_name": function,
                "execution_identity": {
                    "channel": "matrix",
                    "agent_name": agent_name,
                    "requester_id": "@alice:example.org",
                    "room_id": "!room:example.org",
                    "thread_id": None,
                    "resolved_thread_id": None,
                    "session_id": "session",
                },
            },
        )
    assert response.status_code == 200, response.text
    assert response.json()["failure_kind"] == "tool"
    assert "agent_name" in response.json()["error"]


@pytest.mark.parametrize(
    ("enabled", "effective_uid", "platform", "scope"),
    [
        (True, 0, "posix", "user_agent"),
        (True, 1000, "posix", "user_agent"),
        (False, 0, "posix", "shared"),
        (False, 0, "posix", None),
        (True, 0, "nt", "user_agent"),
    ],
)
def test_dedicated_runner_startup_requires_nonroot_effective_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    enabled: bool,
    effective_uid: int,
    platform: str,
    scope: str | None,
) -> None:
    """Actual worker identity covers named/image users before any requests are prepared."""
    process = SimpleNamespace(name=platform, environ=os.environ)
    if platform == "posix":
        process.geteuid = lambda: 1000
    monkeypatch.setattr(sandbox_runner, "os", process)
    prepared = []

    async def prepare(_app: FastAPI) -> None:
        prepared.append(True)

    monkeypatch.setattr(sandbox_runner_app, "prepare_script_worker_before_serving", prepare)
    env = {"MINDROOM_WORKER_COMPUTER_ENABLED": str(enabled).lower()}
    if scope is not None:
        env["MINDROOM_SANDBOX_DEDICATED_WORKER_KEY"] = (
            "v1:default:shared:writer" if scope == "shared" else "v1:default:user_agent:~@alice:example.org:writer"
        )
        env["MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT"] = str(tmp_path)
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env=env,
    )
    app = FastAPI(lifespan=sandbox_runner_app._lifespan)
    initialize_sandbox_runner_app(app, paths, config=Config(), runner_token=RUNNER_TOKEN)
    if platform == "posix":
        process.geteuid = lambda: effective_uid
    if scope is not None and platform == "posix" and effective_uid == 0:
        with pytest.raises(RuntimeError, match="non-root"), TestClient(app):
            pass
        assert not prepared
    else:
        with TestClient(app):
            assert isinstance(app.state.worker_computer, WorkerComputerRuntime) is enabled
            assert prepared == [True]


@pytest.mark.parametrize(
    "worker_key",
    ["v1:default:shared:writer", "v1:default:user:~@alice:example.org"],
)
def test_computer_flag_leaves_shared_and_user_workers_their_browser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    worker_key: str,
) -> None:
    """Only a user_agent worker can be a Computer, so a deployment-wide flag keeps other workers' browser working."""

    async def prepare(_app: FastAPI) -> None:
        return None

    monkeypatch.setattr(sandbox_runner_app, "prepare_script_worker_before_serving", prepare)
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={
            "MINDROOM_WORKER_COMPUTER_ENABLED": "true",
            "MINDROOM_SANDBOX_DEDICATED_WORKER_KEY": worker_key,
            "MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT": str(tmp_path),
        },
    )
    app = FastAPI(lifespan=sandbox_runner_app._lifespan)
    initialize_sandbox_runner_app(app, paths, config=Config(), runner_token=RUNNER_TOKEN)
    with TestClient(app):
        assert app.state.worker_computer is None
        assert isinstance(app.state.worker_browser, WorkerBrowserRuntime)
