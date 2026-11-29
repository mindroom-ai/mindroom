"""Headless integration at the scripted model, real subprocess, and loopback boundaries."""

from __future__ import annotations

import asyncio
import os
import sys
import textwrap
from typing import TYPE_CHECKING, Any

import pytest

from mindroom import logging_config
from mindroom.headless import run_turn, validate_config
from mindroom.mcp.errors import MCPConnectionError
from tests.conftest import install_model_providers
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.minimal_agent_fixtures import ScriptedProvider, offered_tools

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.llm.provider import ModelRequest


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
        "echo": _stdio(mcp_script, pidfile, "server"),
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
        with pytest.raises(MCPConnectionError, match=r"Required MCP servers failed discovery: first .*second "):
            await run_turn(config, agent="coder", prompt="go", storage=storage)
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
