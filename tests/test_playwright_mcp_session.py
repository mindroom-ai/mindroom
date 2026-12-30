"""Shared MCP actor lifetime and serialized calls."""

import asyncio
import contextlib
import contextvars
import json
import os
import shutil
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import anyio
import pytest
from mcp import StdioServerParameters
from mcp.types import CallToolResult, ListToolsResult, TextContent

from mindroom.browser import playwright_mcp_session
from mindroom.browser.playwright_mcp_session import PlaywrightMCPSession
from tests.process_helpers import linux_pid_is_running
from tests.support.common import SETTLE_TIMEOUT_SECONDS

_TURN_OWNER: contextvars.ContextVar[object] = contextvars.ContextVar("turn_owner")


@dataclass(frozen=True)
class _Transport:
    events: list[str]
    session_type: type
    stdio: Callable[[StdioServerParameters], AbstractAsyncContextManager[tuple[object, object]]]


@pytest.fixture
def fake_transport(monkeypatch: pytest.MonkeyPatch) -> _Transport:
    """Record actual actor ordering and context cleanup around an async session seam."""
    events: list[str] = []

    class Session:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        async def __aenter__(self) -> "Session":
            events.append("session")
            return self

        async def __aexit__(self, *_args: object) -> None:
            events.append("closed")

        async def initialize(self) -> None:
            events.append("initialize")

        async def list_tools(self) -> ListToolsResult:
            return ListToolsResult(tools=[])

        async def call_tool(self, name: str, _arguments: dict[str, object], **_kwargs: object) -> CallToolResult:
            events.append(name)
            if name == "stuck":
                await asyncio.Event().wait()
            await asyncio.sleep(0.01)
            events.append(name + ":done")
            return CallToolResult(content=[TextContent(type="text", text=name)])

    @asynccontextmanager
    async def stdio(_parameters: StdioServerParameters) -> AsyncIterator[tuple[object, object]]:
        try:
            writer, reader = anyio.create_memory_object_stream(0)
            yield reader, writer
        finally:
            events.append("reaped")

    monkeypatch.setattr("mindroom.browser.playwright_mcp_session.ClientSession", Session)
    monkeypatch.setattr("mindroom.browser.playwright_mcp_session.stdio_client", stdio)
    return _Transport(events, Session, stdio)


@pytest.fixture
def transport(fake_transport: _Transport) -> list[str]:
    """Return the ordered lifecycle events from the fake transport."""
    return fake_transport.events


@pytest.mark.asyncio
async def test_shared_actor_serializes_calls_and_closes(transport: list[str]) -> None:
    """Calls run sequentially and entered transport resources exit exactly once."""
    actor = PlaywrightMCPSession(StdioServerParameters(command="unused"), call_timeout_seconds=1)
    assert not actor.running
    assert await actor.list_tools() == ()
    await asyncio.gather(actor.call_tool("one", {}), actor.call_tool("two", {}))
    await actor.close()
    assert transport == ["session", "initialize", "one", "one:done", "two", "two:done", "closed", "reaped"]


@pytest.mark.asyncio
async def test_actor_does_not_keep_the_context_of_the_call_that_opened_it(
    fake_transport: _Transport,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The long-lived actor serves later calls, so it must not hold the opening turn's contextvars."""
    contexts: list[contextvars.Context] = []
    session_type = fake_transport.session_type
    original_call_tool = session_type.call_tool

    async def recording_call_tool(self: object, name: str, arguments: dict[str, object], **kwargs: object) -> object:
        contexts.append(contextvars.copy_context())
        return await original_call_tool(self, name, arguments, **kwargs)

    monkeypatch.setattr(session_type, "call_tool", recording_call_tool)
    actor = PlaywrightMCPSession(StdioServerParameters(command="unused"), call_timeout_seconds=1)

    async def turn() -> None:
        _TURN_OWNER.set(object())
        await actor.call_tool("one", {})

    await asyncio.create_task(turn())
    await actor.call_tool("two", {})
    await actor.close()
    assert fake_transport.events[-2:] == ["closed", "reaped"]
    assert len(contexts) == 2
    assert all(_TURN_OWNER not in context for context in contexts)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["timeout", "cancel", "close"])
async def test_stuck_call_releases_transport(transport: list[str], operation: str) -> None:
    """Abandoned work cannot block bounded closure of the owning transport."""
    actor = PlaywrightMCPSession(StdioServerParameters(command="unused"), call_timeout_seconds=0.05)
    call = asyncio.create_task(actor.call_tool("stuck", {}))
    async with asyncio.timeout(1):
        while "stuck" not in transport:  # noqa: ASYNC110 - observe fake collaborator dispatch
            await asyncio.sleep(0)
    if operation == "cancel":
        call.cancel()
    elif operation == "close":
        await asyncio.wait_for(actor.close(), 0.5)
    with pytest.raises((TimeoutError, asyncio.CancelledError, RuntimeError)):
        await call
    assert not actor.running
    assert transport[-2:] == ["closed", "reaped"]


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["close", "cancel_active", "cancel_queued"])
async def test_retirement_settles_active_and_queued_calls_without_queued_dispatch(
    transport: list[str],
    operation: str,
) -> None:
    """Retiring a session interrupts active work and never dispatches queued mutations."""
    actor = PlaywrightMCPSession(
        StdioServerParameters(command="unused"),
        call_timeout_seconds=5,
        cancelled_call_cleanup=lambda name, _arguments: transport.append(f"cleanup:{name}"),
    )
    active = asyncio.create_task(actor.call_tool("stuck", {}))
    queued: asyncio.Task[CallToolResult] | None = None
    try:
        async with asyncio.timeout(1):
            while "stuck" not in transport:  # noqa: ASYNC110 - observe fake collaborator dispatch
                await asyncio.sleep(0)
        queued = asyncio.create_task(actor.call_tool("queued_mutation", {}))
        await asyncio.sleep(0)
        assert actor._queue.qsize() == 1
        if operation == "close":
            await asyncio.wait_for(actor.close(), 1)
        elif operation == "cancel_active":
            active.cancel()
        else:
            queued.cancel()
        results = await asyncio.wait_for(asyncio.gather(active, queued, return_exceptions=True), 1)
        assert isinstance(results[0], asyncio.CancelledError if operation == "cancel_active" else RuntimeError)
        assert isinstance(results[1], asyncio.CancelledError if operation == "cancel_queued" else RuntimeError)
        expected_cleanup = ["cleanup:stuck"] if operation == "cancel_active" else []
        assert transport == ["session", "initialize", "stuck", "closed", "reaped", *expected_cleanup]
        assert not actor.running
        with pytest.raises(RuntimeError, match="session is closed"):
            await actor.call_tool("later_mutation", {})
        await actor.close()
        assert transport.count("reaped") == 1
    finally:
        await actor.close()
        await asyncio.gather(active, *([queued] if queued is not None else []), return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["close", "timeout", "cancel"])
@pytest.mark.parametrize("cleanup_failure", [False, True])
async def test_cancellation_during_close_propagates_after_cleanup_and_settlement(  # noqa: PLR0915
    fake_transport: _Transport,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    *,
    cleanup_failure: bool,
) -> None:
    """Cancelling a cleanup waiter must not report success or the earlier timeout."""
    cleanup_started = asyncio.Event()
    finish_cleanup = asyncio.Event()
    transport = fake_transport.events

    @asynccontextmanager
    async def paused_stdio(parameters: StdioServerParameters) -> AsyncIterator[tuple[object, object]]:
        async with fake_transport.stdio(parameters) as streams:
            try:
                yield streams
            finally:
                cleanup_started.set()
                await finish_cleanup.wait()
        if cleanup_failure:
            msg = "transport cleanup failed"
            raise RuntimeError(msg)

    monkeypatch.setattr(playwright_mcp_session, "stdio_client", paused_stdio)
    actor = PlaywrightMCPSession(
        StdioServerParameters(command="unused"),
        call_timeout_seconds=0.05 if operation == "timeout" else 5,
    )
    active = asyncio.create_task(actor.call_tool("stuck", {}))
    queued: asyncio.Task[CallToolResult] | None = None
    closing: asyncio.Task[object] | None = None
    try:
        async with asyncio.timeout(1):
            while "stuck" not in transport:  # noqa: ASYNC110 - observe fake collaborator dispatch
                await asyncio.sleep(0)
        actor._timeout = 5
        queued = asyncio.create_task(actor.call_tool("queued_mutation", {}))
        await asyncio.sleep(0)
        closing = asyncio.create_task(actor.close()) if operation == "close" else active
        if operation == "cancel":
            active.cancel("request cancellation")
        await asyncio.wait_for(cleanup_started.wait(), 1)
        closing.cancel("first cancellation")
        await asyncio.sleep(0)
        closing.cancel("repeated cancellation")
        await asyncio.sleep(0)
        assert not closing.done()
        assert not queued.done()
        finish_cleanup.set()
        expected_cancellation = "request cancellation" if operation == "cancel" else "first cancellation"
        with pytest.raises(asyncio.CancelledError, match=expected_cancellation):
            await asyncio.wait_for(closing, 1)
        results = await asyncio.gather(active, queued, return_exceptions=True)
        assert isinstance(results[0], RuntimeError if operation == "close" else asyncio.CancelledError)
        assert isinstance(results[1], RuntimeError)
        assert "queued_mutation" not in transport
        assert not actor.running
        await actor.close()
        assert transport.count("reaped") == 1
    finally:
        finish_cleanup.set()
        await actor.close()
        await asyncio.gather(
            active,
            *([queued] if queued is not None else []),
            *([closing] if closing is not None else []),
            return_exceptions=True,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["cancel", "timeout"])
@pytest.mark.usefixtures("library_logging")
async def test_cleanup_failure_cannot_strand_queued_calls_or_replace_abandonment(
    transport: list[str],
    caplog: pytest.LogCaptureFixture,
    operation: str,
) -> None:
    """Fallible cleanup is logged once after teardown without changing retirement outcomes."""
    cleanup_error = PermissionError("screenshot unlink failed")

    def cleanup(_name: str, _arguments: dict[str, object]) -> None:
        transport.append("cleanup")
        raise cleanup_error

    actor = PlaywrightMCPSession(
        StdioServerParameters(command="unused"),
        call_timeout_seconds=0.05 if operation == "timeout" else 5,
        cancelled_call_cleanup=cleanup,
    )
    active = asyncio.create_task(actor.call_tool("stuck", {}))
    queued: asyncio.Task[CallToolResult] | None = None
    try:
        async with asyncio.timeout(1):
            while "stuck" not in transport:  # noqa: ASYNC110 - observe fake collaborator dispatch
                await asyncio.sleep(0)
        # Keep the queued caller's own deadline well beyond the settlement check.
        actor._timeout = 5
        queued = asyncio.create_task(actor.call_tool("queued_mutation", {}))
        await asyncio.sleep(0)
        assert actor._queue.qsize() == 1
        if operation == "cancel":
            active.cancel()
        _done, pending = await asyncio.wait({active, queued}, timeout=1)
        assert not pending, "Cleanup failure must not strand an admitted caller"
        results = await asyncio.gather(active, queued, return_exceptions=True)
        assert isinstance(results[0], asyncio.CancelledError if operation == "cancel" else TimeoutError)
        assert isinstance(results[1], RuntimeError)
        assert str(results[1]) == "Playwright MCP session is closed."
        assert transport == ["session", "initialize", "stuck", "closed", "reaped", "cleanup"]
        assert not actor.running
        assert actor._work_scope is None
        assert actor._queue.empty()
        with pytest.raises(RuntimeError, match="session is closed"):
            await actor.call_tool("later_mutation", {})
        await actor.close()
        await actor.close()
        assert transport.count("cleanup") == 1
        errors = [record for record in caplog.records if record.name == "mindroom.browser.playwright_mcp_session"]
        assert len(errors) == 1
        assert "Playwright MCP cancelled-call cleanup failed for stuck" in errors[0].getMessage()
        assert f"PermissionError: {cleanup_error}" in errors[0].getMessage()
        assert errors[0].exc_info is None
    finally:
        with contextlib.suppress(PermissionError):
            await actor.close()
        for call in (active, queued):
            if call is not None:
                call.cancel()
        await asyncio.gather(active, *([queued] if queued is not None else []), return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["timeout", "cancel", "crash", "startup", "close"])
@pytest.mark.parametrize("detached", [False, True])
@pytest.mark.parametrize("birth_delay_ms", [0, 500])
async def test_real_stdio_child_tree_is_reaped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    detached: bool,
    birth_delay_ms: int,
) -> None:
    """A real Node child cannot outlive timeout, cancellation, or server crash."""
    node = shutil.which("node")
    if node is None or sys.platform != "linux":
        pytest.skip("Linux subreaper and Node fixture required")
    # The fixture server ignores stdin EOF, so closing a live one ends in SDK
    # termination. Reach it without first idling through the two-second grace.
    monkeypatch.setattr("mcp.client.stdio.PROCESS_TERMINATION_TIMEOUT", 0.1)
    script = tmp_path / "server.cjs"
    pidfile = tmp_path / "child.pid"
    script.write_text("""
const fs = require('fs');
setTimeout(() => {
const child = require('child_process').spawn(process.execPath, ['-e', 'setInterval(()=>{},1000)'], {stdio:'ignore', detached:process.argv[3] === 'true'});
fs.writeFileSync(process.argv[2], String(child.pid));
require('readline').createInterface({input:process.stdin}).on('line', line => {
  const request = JSON.parse(line);
  if (request.method === 'initialize' && process.argv[4] !== 'startup') {
    setTimeout(() => console.log(JSON.stringify({jsonrpc:'2.0',id:request.id,result:{protocolVersion:'2025-11-25',capabilities:{tools:{}},serverInfo:{name:'fixture',version:'1'}}})), process.argv[4] === 'close' ? 50 : 0);
  } else if (request.method === 'tools/call') {
    fs.writeFileSync(process.argv[2] + '.called', request.params.name);
    if (request.params.name === 'crash') process.exit(1);
  }
});
setInterval(()=>{},1000);
}, Number(process.argv[5]));
""")
    session = PlaywrightMCPSession(
        StdioServerParameters(
            command=node,
            args=[str(script), str(pidfile), str(detached).lower(), operation, str(birth_delay_ms)],
        ),
        # Only the timeout cases may expire the call; elsewhere a slow server must still receive it.
        call_timeout_seconds=0.3 if operation in {"timeout", "startup"} else SETTLE_TIMEOUT_SECONDS,
    )
    call: asyncio.Task[CallToolResult] | None = None
    pid: int | None = None
    # Start the real actor before arming a request deadline: process birth is
    # fixture setup, while "startup" still stalls inside MCP initialize.
    session._actor_task = asyncio.create_task(session._run_actor())
    try:
        # Birth spans the Python supervisor, Node, and its grandchild. Loaded CI
        # runners have stalled it past 5 seconds, so only a hang should fail here.
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            while not (pidfile.exists() and pidfile.read_text()):
                assert not session._actor_task.done(), "Fixture actor exited before child readiness"
                await asyncio.sleep(0.01)
        pid = int(pidfile.read_text())
        call = asyncio.create_task(session.call_tool("crash" if operation == "crash" else "stuck", {}))
        if operation in {"cancel", "crash"}:
            async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
                while not pidfile.with_suffix(".pid.called").exists():  # noqa: ASYNC110 - real tool dispatch
                    await asyncio.sleep(0.01)
        if operation == "cancel":
            call.cancel()
        elif operation == "close":
            await asyncio.wait_for(session.close(), SETTLE_TIMEOUT_SECONDS)
        expected_error = (
            TimeoutError
            if operation in {"timeout", "startup"}
            else (asyncio.CancelledError, ExceptionGroup, RuntimeError)
        )
        with pytest.raises(expected_error):
            await asyncio.wait_for(call, SETTLE_TIMEOUT_SECONDS)
        await asyncio.wait_for(session.close(), SETTLE_TIMEOUT_SECONDS)
        assert not linux_pid_is_running(pid)
    finally:
        try:
            await asyncio.wait_for(session.close(), SETTLE_TIMEOUT_SECONDS)
        finally:
            if call is not None:
                call.cancel()
                await asyncio.gather(call, return_exceptions=True)
            # Clean only the child created by this fixture when RED exposes a leak.
            if pid is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, 9)


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_code", [0, 23])
async def test_live_supervisor_reaps_adopted_exits_and_preserves_main_status(tmp_path: Path, exit_code: int) -> None:
    """Adopted zombies disappear during service while live children and main status survive."""
    node = shutil.which("node")
    if node is None or sys.platform != "linux":
        pytest.skip("Linux subreaper and Node fixture required")
    script = tmp_path / "live-server.cjs"
    script.write_text("""
const {spawn} = require('child_process');
const orphan = `
const {spawn} = require('child_process');
const short = spawn(process.execPath, ['-e', 'setTimeout(()=>process.exit(0),150)'], {stdio:'ignore', detached:true});
const live = spawn(process.execPath, ['-e', 'setInterval(()=>{},1000)'], {stdio:'ignore', detached:true});
console.log(JSON.stringify([short.pid, live.pid]));
short.unref(); live.unref();
`;
require('readline').createInterface({input:process.stdin}).on('line', line => {
  if (line === 'spawn') spawn(process.execPath, ['-e', orphan], {stdio:['ignore','inherit','inherit']});
  else if (line === 'ping') console.log('alive');
  else if (line === 'exit') process.exit(Number(process.argv[2]));
});
""")
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-m",
        "mindroom.browser.playwright_mcp_process",
        node,
        str(script),
        str(exit_code),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    assert process.stdin is not None
    assert process.stdout is not None
    children: list[int] = []
    try:
        for _ in range(6):
            process.stdin.write(b"spawn\n")
            await process.stdin.drain()
            pids = json.loads(await asyncio.wait_for(process.stdout.readline(), 5))
            children.extend(pids)
            short, live = (Path(f"/proc/{pid}") for pid in pids)
            async with asyncio.timeout(2):
                while short.exists():  # noqa: ASYNC110 - observe actual kernel child reaping
                    await asyncio.sleep(0.01)
            assert live.exists()
            assert (live / "stat").read_text().split()[2] != "Z"
            process.stdin.write(b"ping\n")
            await process.stdin.drain()
            assert await asyncio.wait_for(process.stdout.readline(), 2) == b"alive\n"
            assert process.returncode is None
        process.stdin.write(b"exit\n")
        await process.stdin.drain()
        assert await asyncio.wait_for(process.wait(), 5) == exit_code
    finally:
        if process.returncode is None:
            process.terminate()
            await asyncio.wait_for(process.wait(), 5)
    assert all(not Path(f"/proc/{pid}").exists() for pid in children)
