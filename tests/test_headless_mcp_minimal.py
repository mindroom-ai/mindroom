"""Headless integration at the scripted model, real subprocess, and loopback boundaries."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import pickle
import shlex
import signal
import socket
import subprocess
import sys
import textwrap
from contextlib import suppress
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NoReturn

import httpx
import nio
import pytest

from mindroom import ai, logging_config
from mindroom.agent_cli.session import (
    ScopedAgentCliEndpoint,
    TurnToolRegistry,
    cli_turn_owner,
    headless_agent_cli_endpoint,
    scoped_agent_cli_endpoint,
)
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import resolve_runtime_paths
from mindroom.delegation.lifecycle import prepare_child_turn
from mindroom.delegation.state import child_execution_identity
from mindroom.delegation.targets import minimal_mode_refusal
from mindroom.headless import HeadlessConfigError, HeadlessSession, run_turn, validate_config
from mindroom.hooks.decorators import hook
from mindroom.llm.request_context import apply_request_headers, has_bound_request_headers
from mindroom.mcp.errors import MCPConnectionError
from mindroom.mcp.manager import MCPServerManager
from mindroom.mcp.toolkit import require_mcp_server_manager
from mindroom.providers import model_http_client
from mindroom.response_turn import detached_turn_context
from mindroom.tool_system.context_scope import detached_requester_context
from mindroom.tool_system.output_files import current_tool_workdir
from mindroom.tool_system.runtime_context import (
    DetachedRequesterContext,
    DetachedToolRuntime,
    current_execution_identity,
    detached_tool_scope,
)
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, durable_conversation_scope
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.listener_helpers import record_listener_sockets
from tests.minimal_agent_fixtures import ScriptedProvider, offered_tools
from tests.process_helpers import with_sigterm_wait
from tests.support.turn_mocks import install_model_providers
from tests.test_headless import _header_config, _model_server, _run_headers, _sent, _sent_run

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.hooks.context import ToolBeforeCallContext
    from mindroom.llm.provider import ModelRequest
    from mindroom.response_turn import ResponseTurnContext
    from mindroom.tool_system.tool_function import ToolFunction


@pytest.fixture(autouse=True)
def _restore_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(logging_config, "_library_logging", False)


def _config(*tools: str, model: str = "default", **agent: object) -> dict[str, Any]:
    return {
        "administrators": ["@alice:localhost"],
        "models": {name: {"provider": "openai", "id": "scripted"} for name in {"default", model}},
        "memory": "none",
        "defaults": {"allow_shell_without_worker": True},
        "agents": {"coder": {"display_name": "Coder", "model": model, "tools": list(tools), **agent}},
    }


@pytest.fixture
def mcp_script(tmp_path: Path) -> Path:
    """Write an MCP server that identifies its process and distinguishes identically named tools."""
    script = tmp_path / "mcp_server.py"
    source = textwrap.dedent("""\
        import os
        import sys
        from pathlib import Path

        from mcp.server.mcpserver import MCPServer

        value, pidfile = sys.argv[1:]
        Path(pidfile).write_text(str(os.getpid()))
        server = MCPServer("Echo")

        @server.tool()
        def echo(text: str) -> str:
            return f"{value}:{text}"

        server.run()
        """)
    script.write_text(source)
    return script


def _stdio(script: Path, pidfile: Path, value: str) -> dict[str, object]:
    return {"transport": "stdio", "command": sys.executable, "args": [str(script), value, str(pidfile)]}


def _assert_process_gone(pidfile: Path) -> None:
    with pytest.raises(ProcessLookupError):
        os.kill(int(pidfile.read_text()), 0)


def _tool_result(request: ModelRequest) -> str:
    return str([message.content for message in request.messages if message.role == "tool"][-1])


@pytest.mark.asyncio
async def test_stdio_mcp_discovery_call_and_shutdown(
    tmp_path: Path,
    mcp_script: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expose a real MCP tool without starting an unrelated required server."""
    pidfile, unused = tmp_path / "server.pid", tmp_path / "unused.pid"
    config = _config("mcp_echo")
    config["mcp_servers"] = {
        "echo": {**_stdio(mcp_script, pidfile, "server"), "close_timeout_seconds": 3.0},
        "unused": {**_stdio(mcp_script, unused, "unrelated"), "required": True},
    }
    config["agents"]["other"] = {"display_name": "Other", "tools": ["mcp_unused"]}
    model = ScriptedProvider(steps=[[("echo_echo", {"text": "hello"})], "done"])
    model.install(monkeypatch)
    storage = tmp_path / "storage"

    validate_config(config, agent="coder", storage=storage)
    assert not pidfile.exists()
    result = await run_turn(config, agent="coder", prompt="go", storage=storage)

    assert result.completed
    assert result.text == "done"
    assert "echo_echo" in offered_tools(model.requests[0])
    assert "server:hello" in _tool_result(model.requests[1])
    _assert_process_gone(pidfile)
    assert not unused.exists()


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="Requires POSIX signals")
async def test_stdio_mcp_reaps_a_server_that_ignores_eof_and_sigterm(tmp_path: Path, mcp_script: Path) -> None:
    """The close budget leaves enough time to kill and reap a non-cooperative stdio child."""
    mcp_script.write_text(
        "import signal\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        + mcp_script.read_text()
        + "\nwhile True:\n    signal.pause()\n",
    )
    pidfile = tmp_path / "server.pid"
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env={})
    close_timeout = 0.6
    config = validate_config_with_runtime(
        {"mcp_servers": {"echo": {**_stdio(mcp_script, pidfile, "server"), "close_timeout_seconds": close_timeout}}},
        paths,
    )
    manager = MCPServerManager(paths)
    await manager.sync_servers(config)
    try:
        assert manager.get_catalog("echo").tools
        loop = asyncio.get_running_loop()
        started = loop.time()
        async with asyncio.timeout(close_timeout + 0.2):
            await manager.shutdown()
        assert loop.time() - started < close_timeout + 0.2
        _assert_process_gone(pidfile)
    finally:
        # A failing regression must not leave the test child running.
        if pidfile.exists():
            with suppress(ProcessLookupError):
                os.kill(int(pidfile.read_text()), signal.SIGKILL)


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="Requires POSIX signals")
@pytest.mark.parametrize("phase", ["eof", "sigterm"])
async def test_stdio_mcp_default_timeout_preserves_the_sdk_grace_periods(
    tmp_path: Path,
    mcp_script: Path,
    phase: str,
) -> None:
    """Allow slow cooperative exits without escalating past EOF or SIGTERM unnecessarily."""
    shutdown = textwrap.dedent("""\
        def mark_terminated(*_):
            Path(pidfile).with_suffix(".terminated").touch()

        if value == "sigterm":
            block_sigterm()
        else:
            # Record any unexpected TERM during the EOF phase, even while finishing.
            signal.signal(signal.SIGTERM, mark_terminated)
        server.run()
        if value == "sigterm":
            wait_for_sigterm()
            mark_terminated()
        time.sleep(1.8)
        Path(pidfile).with_suffix(".exited").touch()
        sys.exit(0)
        """)
    source = mcp_script.read_text().replace("server.run()", shutdown)
    mcp_script.write_text(with_sigterm_wait("import time\n" + source))
    pidfile = tmp_path / "server.pid"
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env={})
    config = validate_config_with_runtime({"mcp_servers": {"echo": _stdio(mcp_script, pidfile, phase)}}, paths)
    manager = MCPServerManager(paths)
    try:
        await manager.sync_servers(config)
        assert manager.get_catalog("echo").tools
    finally:
        await manager.shutdown()

    _assert_process_gone(pidfile)
    assert pidfile.with_suffix(".exited").exists()
    assert pidfile.with_suffix(".terminated").exists() == (phase == "sigterm")


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="Requires POSIX pipe and process-group semantics")
async def test_stdio_mcp_closes_stdout_without_waiting_for_an_inheriting_helper(
    tmp_path: Path,
    mcp_script: Path,
) -> None:
    """A clean server exit closes the client pipe without terminating its surviving helper."""

    async def wait_for_marker(name: str) -> None:
        async with asyncio.timeout(3):
            while not (tmp_path / name).exists():  # noqa: ASYNC110 - marker written by a subprocess
                await asyncio.sleep(0.01)

    (tmp_path / "helper.py").write_text(
        textwrap.dedent("""\
        import os
        import signal
        import time
        from pathlib import Path

        root = Path(__file__).parent
        signal.signal(signal.SIGTERM, lambda *_: (root / "terminated").touch())
        (root / "ready").touch()
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if (root / "probe").exists():
                try:
                    os.write(1, b"probe\\n")
                except BrokenPipeError:
                    result = "closed"
                else:
                    result = "open"
                (root / "result.tmp").write_text(result)
                (root / "result.tmp").replace(root / "result")
                break
            time.sleep(0.01)
        """),
    )
    mcp_script.write_text(
        "import subprocess\nimport time\n"
        + mcp_script.read_text().replace(
            "server.run()",
            'subprocess.Popen([sys.executable, str(Path(pidfile).with_name("helper.py"))], stdin=subprocess.DEVNULL)\n'
            "server.run()\n"
            "time.sleep(0.05)\n",  # Make sure the client starts its graceful wait before the server exits.
        ),
    )
    pidfile = tmp_path / "server.pid"
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env={})
    config = validate_config_with_runtime(
        {"mcp_servers": {"echo": {**_stdio(mcp_script, pidfile, "server"), "close_timeout_seconds": 6.0}}},
        paths,
    )
    manager = MCPServerManager(paths)
    try:
        await manager.sync_servers(config)
        assert manager.get_catalog("echo").tools
        await wait_for_marker("ready")
        loop = asyncio.get_running_loop()
        started = loop.time()
        await manager.shutdown()
        elapsed = loop.time() - started
        _assert_process_gone(pidfile)
    finally:
        (tmp_path / "probe").touch()
        await manager.shutdown()

    await wait_for_marker("result")
    assert (tmp_path / "result").read_text() == "closed"
    assert not (tmp_path / "terminated").exists()
    assert elapsed < 1.5  # Finish before the two-second EOF grace period expires.


@pytest.mark.asyncio
async def test_open_sessions_reuse_mcp_and_hooks_without_leaking_turn_scopes(
    tmp_path: Path,
    mcp_script: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each open session owns its server and hook lifetime, but binds authority only during send."""
    first_pid, second_pid = tmp_path / "first.pid", tmp_path / "second.pid"
    first_config, second_config = _config("mcp_echo", model="first"), _config("mcp_echo", model="second")
    first_config["mcp_servers"] = {"echo": _stdio(mcp_script, first_pid, "first")}
    second_config["mcp_servers"] = {"echo": _stdio(mcp_script, second_pid, "second")}
    seen: list[tuple[str, ToolBeforeCallContext, object]] = []

    @hook("tool:before_call")
    async def record_binding(ctx: ToolBeforeCallContext) -> None:
        identity = current_execution_identity()
        manager = require_mcp_server_manager()
        assert identity is not None
        assert manager is not None
        assert ctx.is_active()
        assert current_tool_workdir() == tmp_path
        seen.append((durable_conversation_scope(identity), ctx, manager))

    def check_headers(expected: str) -> Await:
        async def check() -> None:
            assert apply_request_headers({})[1]["x-session"] == expected

        return Await(check)

    echo = tool_call("echo_echo", "echo", text="hello")
    first_model = ScriptedModel(
        [
            [check_headers("first"), *calls(echo)],
            answer("first answer"),
            [check_headers("override"), *calls(echo)],
            answer("follow-up answer"),
        ],
    )
    second_model = ScriptedModel([[check_headers("second"), *calls(echo)], answer("second answer")])
    install_model_providers(monkeypatch, {"first": first_model, "second": second_model})

    def assert_unbound() -> None:
        assert require_mcp_server_manager() is None
        assert current_execution_identity() is None
        assert current_tool_workdir() is None
        assert not has_bound_request_headers()

    async with (
        HeadlessSession(
            first_config,
            agent="coder",
            storage=tmp_path / "first",
            workdir=tmp_path,
            hooks=[record_binding],
            request_headers=lambda _: {"x-session": "first"},
        ) as first,
        HeadlessSession(
            second_config,
            agent="coder",
            storage=tmp_path / "second",
            workdir=tmp_path,
            hooks=[record_binding],
            request_headers=lambda _: {"x-session": "second"},
        ) as second,
    ):
        assert_unbound()
        first_result, second_result = await asyncio.gather(first.send("First question"), second.send("Other question"))
        assert (first_result.text, second_result.text) == ("first answer", "second answer")
        assert "first:hello" in _tool_result(first_model.requests[-1])
        assert "second:hello" in _tool_result(second_model.requests[-1])
        assert_unbound()
        original_pid = first_pid.read_text()
        follow_up = await first.send("Follow up", request_headers=lambda _: {"x-session": "override"})
        assert follow_up.text == "follow-up answer"
        assert first_pid.read_text() == original_pid
        assert "First question" in _sent(first_model.requests[-1], "user")
        assert "first answer" in _sent(first_model.requests[-1], "assistant")
        left, right = ([entry for entry in seen if entry[0] == session.session_id] for session in (first, second))
        assert (len(left), len(right)) == (2, 1)
        assert left[0][2] is left[1][2]
        assert left[0][2] is not right[0][2]
        assert all(ctx.is_active() for _, ctx, _ in seen)
        assert_unbound()
    _assert_process_gone(first_pid)
    _assert_process_gone(second_pid)
    assert all(not ctx.is_active() for _, ctx, _ in seen)
    assert_unbound()


@pytest.mark.asyncio
async def test_context_exit_cancels_active_send_and_preserves_the_body_error(
    tmp_path: Path,
    mcp_script: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller exception drains in-flight work before the session releases MCP, hooks, and HTTP."""
    started, stopped = asyncio.Event(), asyncio.Event()
    seen: list[ToolBeforeCallContext] = []

    @hook("tool:before_call")
    async def remember(ctx: ToolBeforeCallContext) -> None:
        seen.append(ctx)

    async def hold() -> None:
        started.set()
        try:
            await asyncio.Future()
        finally:
            stopped.set()

    pidfile = tmp_path / "server.pid"
    config = _config("mcp_echo")
    config["mcp_servers"] = {"echo": _stdio(mcp_script, pidfile, "session")}
    model = ScriptedModel([calls(tool_call("echo_echo", "echo", text="hello")), [Await(hold)]])
    install_model_providers(monkeypatch, {"default": model})
    session = HeadlessSession(config, agent="coder", storage=tmp_path, hooks=[remember])
    task: asyncio.Task | None = None
    client = model_http_client._loop_client()
    msg = "caller failed"

    async def send_then_fail() -> None:
        nonlocal task
        async with session:
            task = asyncio.create_task(session.send("Call echo"))
            await started.wait()
            assert seen[0].is_active()
            raise RuntimeError(msg)

    try:
        with pytest.raises(RuntimeError, match=msg):
            await send_then_fail()
        assert task is not None
        assert stopped.is_set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not seen[0].is_active()
        assert client.is_closed
        _assert_process_gone(pidfile)
        with pytest.raises(RuntimeError, match="not open"):
            await session.send("Too late")
    finally:
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await session.__aexit__(None, None, None)


def test_import_headless_leaves_the_sdk_sse_opener_untouched() -> None:
    """Import in a fresh interpreter so an already-loaded MCP manager cannot hide an import side effect."""
    probe = textwrap.dedent("""\
        import importlib
        import inspect
        from mcp.client import sse

        opener = sse.sse_within_origin
        importlib.import_module("mindroom.headless")
        assert sse.sse_within_origin is opener
        assert inspect.signature(opener).parameters["max_event_size"].default == 1048576
        """)
    subprocess.run([sys.executable, "-c", probe], check=True, timeout=30)


@pytest.mark.asyncio
@pytest.mark.parametrize("required", [True, False])
async def test_mcp_discovery_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, required: bool) -> None:
    """Refuse required failures before a model request, but omit unavailable optional tools."""
    config = _config("mcp_second", "mcp_first")
    config["mcp_servers"] = {
        name: {"transport": "stdio", "command": str(tmp_path / "absent"), "required": required}
        for name in ("second", "first")
    }
    model = ScriptedProvider()
    model.install(monkeypatch)
    storage = tmp_path / "storage"
    if required:
        with pytest.raises(
            MCPConnectionError,
            match=r"Required MCP servers failed discovery: first .*second ",
        ) as failed:
            await run_turn(config, agent="coder", prompt="go", storage=storage)
        restored = pickle.loads(pickle.dumps(failed.value))  # noqa: S301 - trusted exception serialized by this test.
        assert isinstance(restored, MCPConnectionError)
        assert restored.server_id == "first"
        assert str(restored) == str(failed.value)
        assert not model.requests
    else:
        assert (await run_turn(config, agent="coder", prompt="go", storage=storage)).completed
        assert not offered_tools(model.requests[0])


@pytest.mark.asyncio
async def test_mcp_turns_isolate_same_server_and_cancellation(
    tmp_path: Path,
    mcp_script: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel one overlapping turn without disturbing a second turn using the same tool name."""
    a_ready, b_ready, a_called, b_can_call = (asyncio.Event() for _ in range(4))

    async def wait_after_call() -> None:
        a_called.set()
        await asyncio.Future()

    async def start_a() -> None:
        a_ready.set()
        await b_ready.wait()

    async def start_b() -> None:
        b_ready.set()
        await b_can_call.wait()

    echo = calls(tool_call("echo_echo", "call-echo", text="hello"))
    a = ScriptedModel([[Await(start_a), *echo], [Await(wait_after_call)]])
    b = ScriptedModel([[Await(start_b), *calls(tool_call("echo_echo", "call-echo", text="hello"))], answer("done")])
    install_model_providers(monkeypatch, {"a": a, "b": b})

    async def turn(name: str) -> None:
        config = _config("mcp_echo", model=name)
        config["mcp_servers"] = {"echo": _stdio(mcp_script, tmp_path / f"{name}.pid", name)}
        result = await run_turn(config, agent="coder", prompt="go", storage=tmp_path / name)
        assert result.completed

    async with asyncio.timeout(30), asyncio.TaskGroup() as group:
        cancelled = group.create_task(turn("a"))
        await a_ready.wait()
        group.create_task(turn("b"))
        await a_called.wait()
        assert "a:hello" in _tool_result(a.requests[1])
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        _assert_process_gone(tmp_path / "a.pid")
        b_can_call.set()

    assert "b:hello" in _tool_result(b.requests[1])
    _assert_process_gone(tmp_path / "b.pid")


def _cli(tool: str, /, **arguments: object) -> str:
    return f"mindroom-agent tools call {tool} --json {shlex.quote(json.dumps(arguments))}"


def _forbidden(*_args: object, **_kwargs: object) -> NoReturn:
    msg = "Unexpected Matrix client, listener, or subprocess"
    raise AssertionError(msg)


@pytest.mark.asyncio
async def test_minimal_listener_preserves_host_uvicorn_logging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Starting a headless loopback listener cannot reconfigure host Uvicorn loggers."""
    loggers = [logging.getLogger(name) for name in ("uvicorn.access", "uvicorn.error")]
    handlers = [logging.NullHandler() for _ in loggers]
    for logger, handler in zip(loggers, handlers, strict=True):
        monkeypatch.setattr(logger, "level", logging.DEBUG)
        monkeypatch.setattr(logger, "handlers", [handler])
    ScriptedProvider().install(monkeypatch)

    result = await run_turn(_config("shell"), agent="coder", prompt="go", storage=tmp_path, minimal=True)

    assert result.completed
    assert [logger.level for logger in loggers] == [logging.DEBUG, logging.DEBUG]
    assert [logger.handlers for logger in loggers] == [[handler] for handler in handlers]


@pytest.mark.asyncio
async def test_minimal_prompt_and_cli_exclude_room_only_toolkits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The prompt and live catalog omit scheduler but keep room-independent attachment lookup."""
    model = ScriptedProvider(steps=[[("bash", {"command": "mindroom-agent tools list", "kill_after": 15})], "done"])
    model.install(monkeypatch)
    result = await run_turn(
        _config("shell", "scheduler", "attachments"),
        agent="coder",
        prompt="go",
        storage=tmp_path,
        minimal=True,
    )

    assert result.completed
    roster = next(
        line
        for message in model.requests[0].messages
        if message.role == "system"
        for line in str(message.content).splitlines()
        if line.startswith("Toolkits callable through mindroom-agent:")
    )
    assert "attachments" in roster
    assert "scheduler" not in roster
    listing = _tool_result(model.requests[1])
    assert "view_file" in listing
    assert "scheduler" not in listing


@pytest.mark.asyncio
async def test_minimal_bash_calls_file_and_mcp_tools(
    tmp_path: Path,
    mcp_script: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use only Bash on the model wire, with local file and MCP calls over the scoped CLI."""
    created = record_listener_sockets(monkeypatch)
    monkeypatch.setattr(nio.AsyncClient, "__init__", _forbidden)
    workdir = tmp_path / "work"
    workdir.mkdir()
    pidfile = tmp_path / "mcp.pid"
    config = _config("shell", "file", "mcp_echo")
    config["models"] = _header_config("chat")["models"]
    config["mcp_servers"] = {"echo": _stdio(mcp_script, pidfile, "stdio")}
    command = " && ".join(
        (
            'printf "%s\\n" "$MINDROOM_AGENT_CLI_URL" > listener.txt',
            _cli("file.write_file", path="note.txt", content="written by CLI"),
            _cli("file.read_file", path="note.txt"),
            _cli("mcp_echo.echo_echo", text="hello"),
        ),
    )
    wire = _model_server(monkeypatch, "chat", ("bash", {"command": command, "kill_after": 20}), "done")

    result = await run_turn(
        config,
        agent="coder",
        prompt="go",
        storage=tmp_path / "storage",
        workdir=workdir,
        minimal=True,
        request_headers=_run_headers,
    )

    assert (result.completed, result.text, result.tool_calls) == (True, "done", 1)
    first, last = wire.requests
    assert [tool["function"]["name"] for tool in json.loads(first.content)["tools"]] == ["bash"]
    assert _sent_run(first) == _sent_run(last) == ("coder", "lead", "-", "0")
    assert b"written by CLI" in last.content
    assert b"stdio:hello" in last.content
    assert (workdir / "note.txt").read_text() == "written by CLI"
    _assert_process_gone(pidfile)
    [(sock, port)] = created
    assert f"http://127.0.0.1:{port}" == (workdir / "listener.txt").read_text().strip()
    assert sock.fileno() == -1
    assert not any(task.get_name() == "headless_agent_cli" for task in asyncio.all_tasks())


@pytest.mark.asyncio
@pytest.mark.parametrize("minimal_lead", [False, True], ids=["standard-lead", "minimal-lead"])
async def test_headless_delegates_to_minimal_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    minimal_lead: bool,
) -> None:
    """Both lead modes can run a minimal child in their workdir with a distinct lineage on model requests."""
    monkeypatch.setattr(nio.AsyncClient, "__init__", _forbidden)
    config = _config("shell", delegate_to=["helper"])
    config["models"] = _header_config("chat")["models"]
    config["agents"]["helper"] = {"display_name": "Helper", "tools": ["shell", "file"]}
    workdir = tmp_path / "work"
    command_dir = workdir / "build dir"
    command_dir.mkdir(parents=True)
    arguments = {"agent_name": "helper", "task": "write a note", "title": "Write note", "minimal": True}
    delegate = (
        ("bash", {"command": _cli("delegate.run_subagent", **arguments), "kill_after": 25})
        if minimal_lead
        else ("run_subagent", arguments)
    )
    wire = _model_server(
        monkeypatch,
        "chat",
        delegate,
        (
            "bash",
            {
                "command": _cli("file.write_file", path="child.txt", content="from child") + " && pwd -P",
                "kill_after": 15,
                "workdir": command_dir.name,
            },
        ),
        "child done",
        "lead done",
    )
    result = await run_turn(
        config,
        agent="coder",
        prompt="go",
        storage=tmp_path / "storage",
        workdir=workdir,
        minimal=minimal_lead,
        request_headers=_run_headers,
    )

    assert (result.completed, result.text) == (True, "lead done")
    first, child_first, child_last, last = wire.requests
    assert _sent_run(first) == _sent_run(last) == ("coder", "lead", "-", "0")
    child_run = _sent_run(child_first)[1]
    assert child_run not in ("", "lead")
    assert _sent_run(child_first) == _sent_run(child_last) == ("helper", child_run, "-", "1")
    assert str(command_dir.resolve()).encode() in child_last.content
    assert b"child done" in last.content
    assert (workdir / "child.txt").read_text() == "from child"


@pytest.mark.asyncio
async def test_detached_child_forwards_explicit_turn_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The delegated response gets the caller's explicit metadata but still runs as the authorized child."""
    config = validate_config(_header_config("chat"), agent="coder", storage=tmp_path)
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    requester = "@alice:localhost"
    owner = ToolExecutionIdentity("headless", "coder", requester, None, None, None, "session")
    authority = DetachedRequesterContext(requester, config, paths, AgentReplyMembershipIndex(), lambda: config, None)
    child = prepare_child_turn(
        "coder",
        "helper",
        "Do the work",
        owner=owner,
        config=config,
        runtime_paths=paths,
        depth=0,
        budget_monitor=None,
        model=None,
        agent_mode="standard",
        previous=None,
        persona=None,
    )

    def allowed(function: ToolFunction) -> bool:
        return function.name != "run_shell_command"

    async def respond(turn: ResponseTurnContext, *_args: object, **_kwargs: object) -> ai.TurnResult:
        assert turn.correlation_id == "detached-child-correlation"
        assert turn.tool_function_filter is allowed
        assert current_execution_identity() == child_execution_identity(child)
        return ai.TurnResult("child answer")

    monkeypatch.setattr(ai, "ai_response", respond)
    with detached_requester_context(authority), detached_tool_scope(owner):
        result = await ai.run_delegated_child_response(
            child,
            prompt=child.task,
            config=config,
            runtime_paths=paths,
            refresh_scheduler=None,
            correlation_id="detached-child-correlation",
            tool_function_filter=allowed,
        )
    assert result == "child answer"


@pytest.mark.parametrize(
    ("tools", "approval", "problem"),
    [
        ([], [], "Add the `shell` tool"),
        ([{"shell": {"local_sandbox": "workspace_write"}}], [], "OS-sandboxed shell"),
        (
            ["shell"],
            [{"match": "run_shell_command", "action": "require_approval"}],
            "approval-gated `run_shell_command`",
        ),
    ],
)
def test_static_minimal_refusals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tools: list[object],
    approval: list[dict[str, str]],
    problem: str,
) -> None:
    """Report unavailable minimal shells during validation without starting a listener or subprocess."""
    monkeypatch.setattr(socket, "create_server", _forbidden)
    monkeypatch.setattr(subprocess, "Popen", _forbidden)
    config = _config(tools=tools)
    config["tool_approval"] = {"rules": approval}
    with pytest.raises(HeadlessConfigError, match=problem):
        validate_config(config, agent="coder", storage=tmp_path, minimal=True)
    validate_config(_config("shell"), agent="coder", storage=tmp_path, minimal=True)


def test_scoped_listener_does_not_enable_other_detached_channels(tmp_path: Path) -> None:
    """A scoped endpoint cannot authorize another channel or a different headless turn identity."""
    config = validate_config(_config("shell"), agent="coder", storage=tmp_path)
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    requester = "@alice:localhost"
    detached = DetachedRequesterContext(requester, config, paths, AgentReplyMembershipIndex(), lambda: config, None)
    identity = ToolExecutionIdentity("openai_compat", "coder", requester, None, None, None, "session")
    turn = replace(detached_turn_context("coder", session_id="session", execution_identity=identity), run_id="run")
    with (
        detached_requester_context(detached),
        scoped_agent_cli_endpoint(ScopedAgentCliEndpoint(TurnToolRegistry(), "http://127.0.0.1:1")),
    ):
        assert minimal_mode_refusal("minimal", execution_identity=identity, runtime_context=None) is not None
        with pytest.raises(ValueError, match="headless requester"):
            cli_turn_owner(None, turn, detached=DetachedToolRuntime(detached, identity))

        headless = replace(identity, channel="headless")
        authority = DetachedToolRuntime(detached, headless)
        with pytest.raises(ValueError, match="headless requester"):
            cli_turn_owner(
                None,
                replace(turn, execution_identity=replace(headless, account_id="other")),
                detached=authority,
            )
        assert (
            cli_turn_owner(None, replace(turn, execution_identity=headless), detached=authority).execution_identity
            == headless
        )


@pytest.mark.asyncio
async def test_concurrent_minimal_turns_share_storage_but_not_grants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent Bash calls use isolated listeners, only live grants, and the same atomic launcher."""
    created = record_listener_sockets(monkeypatch)
    ready = {name: asyncio.Event() for name in ("a", "b")}
    finish = asyncio.Event()
    registries: dict[str, TurnToolRegistry] = {}

    async def hold(name: str) -> None:
        endpoint = headless_agent_cli_endpoint(current_execution_identity())
        assert endpoint is not None
        registries[name] = endpoint.registry
        ready[name].set()
        await finish.wait()

    command = 'printf "%s\\n" "$MINDROOM_AGENT_CLI_URL" "$MINDROOM_AGENT_CLI_TOKEN" > grant.txt && ' + _cli(
        "file.write_file",
        path="result.txt",
        content="ok",
    )

    def model(name: str) -> ScriptedModel:
        async def wait() -> None:
            await hold(name)

        return ScriptedModel(
            [
                calls(tool_call("bash", "bash", command=command, kill_after=20)),
                [Await(wait), *answer(name)],
            ],
        )

    install_model_providers(monkeypatch, {name: model(name) for name in ready})
    storage = tmp_path / "shared"
    async with asyncio.timeout(35), asyncio.TaskGroup() as group:
        turns = {}
        for name in ready:
            workdir = tmp_path / name
            workdir.mkdir()
            turns[name] = group.create_task(
                run_turn(
                    _config("shell", "file", model=name),
                    agent="coder",
                    prompt=name,
                    storage=storage,
                    workdir=workdir,
                    minimal=True,
                ),
            )
        await asyncio.gather(*(event.wait() for event in ready.values()))
        url_a, token_a = (tmp_path / "a" / "grant.txt").read_text().splitlines()
        url_b, token_b = (tmp_path / "b" / "grant.txt").read_text().splitlines()
        assert url_a != url_b
        sockets = {f"http://127.0.0.1:{port}": sock for sock, port in created}
        async with httpx.AsyncClient(trust_env=False, timeout=3) as client:

            async def status(url: str, token: str) -> int:
                response = await client.post(
                    f"{url}/api/agent-cli/operations",
                    headers={"Authorization": f"Bearer {token}"},
                    json={"operation": "tools.list"},
                )
                return response.status_code

            assert await status(url_a, token_a) == 409
            assert await status(url_b, token_a) == 401
            assert await status(url_b, token_b) == 409
            turns["a"].cancel()
            with pytest.raises(asyncio.CancelledError):
                await turns["a"]
            assert sockets[url_a].fileno() == -1
            assert sockets[url_b].fileno() != -1
            assert await status(url_b, token_b) == 409
            registries["b"].close()
            assert await status(url_b, token_b) == 401
        finish.set()

    assert turns["b"].result().completed
    assert sockets[url_b].fileno() == -1
    assert not any(task.get_name() == "headless_agent_cli" for task in asyncio.all_tasks())
    assert [(tmp_path / name / "result.txt").read_text() for name in ready] == ["ok", "ok"]
