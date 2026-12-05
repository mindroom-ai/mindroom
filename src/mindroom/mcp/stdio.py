"""Stdio MCP framing and process cleanup against the session owner's close deadline."""

from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager, suppress
from typing import TYPE_CHECKING

import anyio
from anyio.abc import Process
from anyio.streams.text import TextReceiveStream
from mcp.os.posix.utilities import terminate_posix_process_tree
from mcp.os.win32.utilities import (
    close_process_job,
    create_windows_process,
    get_windows_executable_command,
    terminate_windows_process_tree,
)
from mcp.shared.message import SessionMessage
from mcp.types import jsonrpc_message_adapter

from mindroom.background_tasks import run_coroutine_until_complete

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from anyio.abc import ByteReceiveStream, ByteSendStream
    from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
    from mcp.client._transport import TransportStreams
    from mcp.client.stdio import StdioServerParameters
    from mcp.os.win32.utilities import ServerProcess

__all__ = ["open_stdio"]

# As in the MCP SDK, cap the EOF and TERM waits even when the overall budget is large.
_MAX_GRACE_SECONDS = 2.0
_MAX_REAP_RESERVE_SECONDS = 0.5
_EXIT_POLL_SECONDS = 0.01
_PIPE_ERRORS = (anyio.ClosedResourceError, anyio.BrokenResourceError, OSError)


def _parse_message(line: str) -> SessionMessage | Exception:
    try:
        return SessionMessage(jsonrpc_message_adapter.validate_json(line, by_name=False))
    except ValueError as exc:
        return exc


async def _pump_stdout(stdout: ByteReceiveStream, incoming: MemoryObjectSendStream[SessionMessage | Exception]) -> None:
    with incoming, suppress(*_PIPE_ERRORS):
        buffer = ""
        try:
            async for chunk in TextReceiveStream(stdout):
                lines = (buffer + chunk).split("\n")
                buffer = lines.pop()
                for line in lines:
                    await incoming.send(_parse_message(line))
        except (anyio.ClosedResourceError, anyio.BrokenResourceError):
            # A server flushing output should not block before it can observe EOF on stdin.
            async for _chunk in stdout:
                pass


async def _pump_stdin(
    stdin: ByteSendStream,
    outgoing: MemoryObjectReceiveStream[SessionMessage],
    incoming: MemoryObjectSendStream[SessionMessage | Exception],
) -> None:
    with outgoing:
        try:
            async for message in outgoing:
                data = message.message.model_dump_json(by_alias=True, exclude_unset=True)
                await stdin.send(f"{data}\n".encode())
        except _PIPE_ERRORS:
            incoming.close()


async def _spawn_stdio_process(params: StdioServerParameters) -> ServerProcess:
    if sys.platform == "win32":
        command = await asyncio.to_thread(get_windows_executable_command, params.command)
        return await create_windows_process(command, params.args, params.env, cwd=params.cwd)
    return await anyio.open_process(
        [params.command, *params.args],
        env=params.env,
        cwd=params.cwd,
        stderr=None,
        start_new_session=True,
    )


async def _wait_for_process_exit(process: ServerProcess, deadline: float) -> bool:
    # As in the MCP SDK, check for process exit independently of pipe EOF. In older AnyIO versions,
    # waiting on the asyncio process can hang if a descendant inherits stdout.
    loop = asyncio.get_running_loop()
    while process.returncode is None:
        remaining = deadline - loop.time()
        if remaining <= 0:
            return False
        await anyio.sleep(min(_EXIT_POLL_SECONDS, remaining))
    return True


def _close_subprocess_transport(process: ServerProcess) -> None:
    # AnyIO 4.10's reader close wakes waiters but does not close the OS pipe. Like the SDK, close the
    # underlying asyncio transport for all three pipes. Duck-type it for uvloop and the Windows fallback.
    transport = getattr(getattr(process, "_process", None), "_transport", None)
    if callable(close := getattr(transport, "close", None)):
        with suppress(PermissionError):
            close()


async def _stop_stdio_process(
    process: ServerProcess,
    stdin: ByteSendStream,
    stdout: ByteReceiveStream,
    deadline: float,
) -> None:
    loop = asyncio.get_running_loop()
    try:
        with suppress(*_PIPE_ERRORS):
            await stdin.aclose()
        # Reserve time to reap after SIGKILL without shortening the SDK's grace periods on ordinary closes.
        now = loop.time()
        remaining = max(0.0, deadline - now)
        reap_reserve = min(_MAX_REAP_RESERVE_SECONDS, remaining / 3)
        eof_deadline = now + min(_MAX_GRACE_SECONDS, (remaining - reap_reserve) / 2)
        if not await _wait_for_process_exit(process, eof_deadline):
            if sys.platform == "win32":
                await terminate_windows_process_tree(process)
            else:
                assert isinstance(process, Process)
                term_grace = min(_MAX_GRACE_SECONDS, max(0.0, deadline - loop.time() - reap_reserve))
                await terminate_posix_process_tree(process, term_grace)
            await _wait_for_process_exit(process, deadline)
    finally:
        close_process_job(process)
        try:
            with suppress(*_PIPE_ERRORS):
                await stdout.aclose()
        finally:
            _close_subprocess_transport(process)


@asynccontextmanager
async def open_stdio(
    params: StdioServerParameters,
    *,
    close_timeout_seconds: float,
    close_request: asyncio.Future[float] | None,
) -> AsyncIterator[TransportStreams]:
    """Run one subprocess with MCP pipes; escalate and reap it even if the session owner is cancelled."""
    process = await _spawn_stdio_process(params)
    stdin, stdout = process.stdin, process.stdout
    assert stdin is not None
    assert stdout is not None
    incoming, read_stream = anyio.create_memory_object_stream[SessionMessage | Exception](0)
    write_stream, outgoing = anyio.create_memory_object_stream[SessionMessage](0)
    async with anyio.create_task_group() as pumps:
        pumps.start_soon(_pump_stdout, stdout, incoming)
        pumps.start_soon(_pump_stdin, stdin, outgoing, incoming)
        try:
            yield read_stream, write_stream
        finally:
            read_stream.close()
            write_stream.close()
            deadline = (
                close_request.result()
                if close_request is not None and close_request.done() and not close_request.cancelled()
                else asyncio.get_running_loop().time() + close_timeout_seconds
            )
            try:
                # Shield from both AnyIO scope cancellation and raw asyncio task cancellation.
                with anyio.CancelScope(shield=True):
                    await run_coroutine_until_complete(_stop_stdio_process(process, stdin, stdout, deadline))
            finally:
                pumps.cancel_scope.cancel()
