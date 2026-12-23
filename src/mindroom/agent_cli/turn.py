"""Response-owned CLI operations admitted only inside active Bash windows; no model loop here."""

from __future__ import annotations

import asyncio
import inspect
import json
import secrets
from contextlib import asynccontextmanager, nullcontext, suppress
from contextvars import Context, copy_context
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, cast
from uuid import uuid4

from mindroom.agent_cli.approval import CliApprovalCall
from mindroom.agent_cli.checkpoint import BatchCheckpoint
from mindroom.agent_cli.delegation import advance_cli_delegation, approval_calls_for_cli_pause, refuse_cli_delegation
from mindroom.agent_cli.events import emit_cli_run_event, emit_cli_tool_event
from mindroom.agent_cli.json_io import (
    MAX_ENVELOPE_BYTES,
    MAX_LONG_POLL_SECONDS,
    MAX_RAW_RESULT_BYTES,
    canonical_json,
    read_json,
)
from mindroom.agent_cli.projection import (
    project_cli_result,
    project_tool_search,
    register_cli_media,
    schema_context_document,
)
from mindroom.agent_cli.protocol import (
    ContextListOperation,
    ContextReadOperation,
    ToolCallOperation,
    ToolCallReceipt,
    ToolDescribeOperation,
    ToolListOperation,
    ToolSearchOperation,
)
from mindroom.agent_cli.session import (
    CONFIG_RELOAD_CALL,
    RELOAD_STOPPED,
    CliAuthenticationError,
    CliBashWindowRequiredError,
    CliCallConflictError,
    CliCatalogReloadedError,
    CliOperationError,
    CliShuttingDownError,
    TurnToolBridge,
)
from mindroom.agent_cli.shell_contract import WORKER_SHELL_FUNCTION, bound_agent_cli_shell_env, is_shell_command
from mindroom.approval.placement import freeze_worker_approval_options
from mindroom.background_tasks import wait_for_future_until_complete
from mindroom.cancellation import current_task_is_process_shutdown, request_task_cancel, task_is_process_shutdown
from mindroom.config.tool_aliases import canonical_tool_name
from mindroom.llm.events import ReportedCall, ToolCallOrigin, ToolCompleted, ToolStarted
from mindroom.llm.runs import ThreadWorkerPlacementChangedError, TurnDisposition
from mindroom.response_turn import PausedAttempt
from mindroom.tool_jobs.resources import defer_execution_cleanup
from mindroom.tool_system.agent_tool_calls import (
    AgentToolCallEvent,
    AgentToolCallMedia,
    AgentToolCallStep,
    AgentToolCallWaiting,
    AmbiguousToolkitError,
    UnknownToolkitError,
    execute_agent_shell_call,
    execute_agent_tool_call,
    structured_result_preview,
)
from mindroom.tool_system.context_bound_streams import closing_async_stream
from mindroom.tool_system.events import CollectedStreamPresentation
from mindroom.tool_system.invocation import client_tool_result
from mindroom.tool_system.placement import tool_placement
from mindroom.tool_system.progress import (
    display_progress,
    structured_result_requested,
    structured_tool_result,
    tool_progress_reporter,
)
from mindroom.tool_system.runtime_context import (
    CallOutputStream,
    call_progress_sink_scope,
    retained_runtime_attachment_ids,
)
from mindroom.tool_system.tool_access import ToolKey, UnknownToolError, search_tool_metadata, tool_definition
from mindroom.tool_system.tool_function import ToolOutcome, ToolValue, tool_outcome
from mindroom.tool_system.worker_proxy_client import to_json_compatible
from mindroom.workers.named import named_shell_refusal

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping

    from mindroom.agent_cli.protocol import AgentCliOperation
    from mindroom.agent_cli.session import CliTurnOwner
    from mindroom.agent_cli.shell_contract import AgentCliShellEnv
    from mindroom.delegation.state import ChildResponseRunner
    from mindroom.knowledge.refresh_scheduler import KnowledgeRefreshScheduler
    from mindroom.llm.runs import RunRequirement
    from mindroom.tool_system.agent_tool_calls import (
        PreparedAgentToolBinding,
        PreparedAgentToolCatalog,
    )
    from mindroom.tool_system.output_files import ToolOutputFilePolicy

__all__ = ["ContextDocument", "LiveTurnTools"]

type ContextDocument = str | Callable[[], str]

# Bound one response's orchestrator-side CLI state against runaway Bash loops.
# The catalog separately refuses calls past the agent's per-turn tool-call budget.
_MAX_CALL_RECEIPTS = 1024
_MAX_TURN_RAW_RESULT_BYTES = 32 * 1024 * 1024
_MAX_ACTIVE_OPERATIONS = 64
_MAX_LONG_POLL_WAITERS = 64
_CANCEL_SETTLE_TIMEOUT_SECONDS = 5.0
_MAX_PROGRESS_LENGTH = 256
# How long a streamed call waits for the reader of its output before it is cancelled, and how often its stream
# sends a line while the command is quiet.
_STREAM_ATTACH_SECONDS = 60.0
_STREAM_KEEPALIVE_SECONDS = 5.0
_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})

_BASH_DISPATCH_CANCELLED = ToolOutcome(
    content="Bash cancelled before dispatch: continuation requires a rebuilt tool catalog.",
    stop_after_call=True,
    is_error=True,
)


class _StaleAttemptError(ValueError):
    """Admitted work cannot execute after a control boundary."""


@dataclass
class _Queued:
    operation: ToolCallOperation | ToolDescribeOperation
    future: asyncio.Future[dict[str, object]] | None = None

    def settle_waiter(self, _task: asyncio.Task[None]) -> None:
        """Release a describe waiter even when its task was cancelled before start."""
        if self.future is not None and not self.future.done():
            self.future.set_exception(CliAuthenticationError("Agent CLI authority is unavailable"))


@dataclass
class _Call:
    """One response's immutable input and observed live execution."""

    arguments_json: str
    receipt: ToolCallReceipt
    window_secret: str = field(repr=False)
    raw_result: bool = False
    raw_bytes: bytes | None = None
    raw_size: int = 0
    task: asyncio.Task[None] | None = None
    cancel_requested: bool = False
    cancel_awaited: bool = False
    # The approval layer owns a call that waits for approval, so a cancel then takes effect when that wait ends.
    awaiting_approval: bool = False
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    # Where the command of a call that streams its output (`workers run`) puts it for the call's reader.
    stream: CallOutputStream | None = None
    # Whether the reader that claimed the stream has started to read it.
    read: bool = False

    def notify(self) -> None:
        """Wake all active long-poll and cancel waiters for this call."""
        event = self.changed
        self.changed = asyncio.Event()
        event.set()


@dataclass(frozen=True, slots=True)
class _OpenWindow:
    parent_bash_call_id: str
    context: Context


def _page(items: list[dict[str, object]], cursor: str | None, limit: int) -> dict[str, object]:
    offset = int(cursor or "0")
    if offset < 0 or offset > len(items):
        msg = "Invalid discovery cursor"
        raise CliOperationError(msg)
    selected: list[dict[str, object]] = []
    for item in items[offset : offset + limit]:
        candidate = {"items": [*selected, item], "next_cursor": str(offset + len(selected) + 1)}
        try:
            canonical_json(candidate)
        except ValueError:
            if not selected:
                raise
            break
        selected.append(item)
    end = offset + len(selected)
    return {"items": selected, "next_cursor": str(end) if end < len(items) else None}


def _with_media(content: object, media_results: list[ToolValue]) -> ToolValue:
    """Attach media that CLI calls returned during one shell command to its text result."""
    base = content if isinstance(content, ToolValue) else ToolValue(content=str(content))
    return replace(
        base,
        images=(*base.images, *(item for media in media_results for item in media.images)),
        audios=(*base.audios, *(item for media in media_results for item in media.audios)),
        videos=(*base.videos, *(item for media in media_results for item in media.videos)),
        files=(*base.files, *(item for media in media_results for item in media.files)),
    )


def _structured_outcome(event: AgentToolCallStep, metadata: dict[str, object]) -> tuple[str, object]:
    result = event.structured
    assert result is not None
    code = metadata.get("exit_code")
    shell_exit = (
        is_shell_command(event.key.toolkit, event.key.function)
        and type(code) is int
        and (result.succeeded or not event.counts_as_tool_failure)
    )
    if not (result.succeeded or shell_exit):
        return "failed", result.failure_text
    if event.saved_output is not None:
        return "completed", event.saved_output
    value = client_tool_result(result.value, structured=True)
    return "completed", {"exit_code": code, "output": value} if shell_exit else value


class LiveTurnTools(TurnToolBridge):
    """Own call receipts separately from admitted operation lifetimes.

    Admission opens only around a shell command (minimal Bash's shell leaf or a standard native shell call).
    Calls and describes outside their own open Bash window are rejected. Each admitted operation gets its own
    task so a nested shell can wait on another CLI call without blocking its parent window.
    """

    def __init__(
        self,
        owner: CliTurnOwner,
        *,
        catalog: PreparedAgentToolCatalog,
        authorize: Callable[[LiveTurnTools, ToolKey | str, dict[str, object]], Awaitable[None]],
        context: Mapping[str, ContextDocument],
        output_file_policy: ToolOutputFilePolicy | None,
        delegation_depth: int,
        refresh_scheduler: KnowledgeRefreshScheduler | None,
        sandbox_only: bool = False,
        run_child: ChildResponseRunner | None = None,
    ) -> None:
        if owner.execution_identity != catalog.effective_execution_identity:
            msg = "CLI catalog execution identity does not match its turn owner"
            raise ValueError(msg)
        super().__init__(owner)
        self.catalog = catalog
        self.checkpoint = BatchCheckpoint(catalog)
        # Set once the response's grant exists, before any Bash call (remains None when sandbox_only=True).
        self.shell_env: AgentCliShellEnv | None = None
        self._sandbox_only = sandbox_only
        # Called with this owner, so it holds no reference back to it: that would be a reference cycle, which keeps
        # the turn's whole tool catalog until the cyclic garbage collector runs.
        self._authorize = authorize
        self._context = dict(context)
        self._output_file_policy = output_file_policy
        # Media from admitted calls, kept per owning Bash window until that window's result is built.
        self._media: dict[str, list[ToolValue]] = {}
        self._delegation_depth = delegation_depth
        self._refresh_scheduler = refresh_scheduler
        self._run_child = run_child
        self._active_bash = 0
        self._bash_idle = asyncio.Event()
        self._bash_idle.set()
        self._delegation = asyncio.Lock()
        self._admission = asyncio.Lock()
        self._calls: dict[str, _Call] = {}
        self._long_poll_waiters = 0
        self._schema_documents: dict[ToolKey | str, str] = {}
        # Each admitted task belongs to the Bash window whose command made the call.
        self._active: dict[asyncio.Task[None], str] = {}
        # Open Bash windows, which may overlap, and the context their admitted calls run in.
        self._windows: dict[str, _OpenWindow] = {}
        self._binding_retired = False
        # Response-wide: a replacement attempt must not restore disk fold recall after a wait.
        self.approval_waited = False
        # Retired attempt catalogs that open shell windows still call through, closed with this owner.
        self._retired_catalogs: list[PreparedAgentToolCatalog] = []
        self.control_calls: list[ReportedCall] = []
        self._parked_bash_call_id: str | None = None
        self._close_task: asyncio.Task[None] | None = None
        self.close_for_shutdown = False
        self._shutting_down = False
        self._response_task: asyncio.Task | None = None

    @property
    def gateway_only(self) -> bool:
        """Whether this owner's shell reaches CLI routes via the isolated gateway listener."""
        return self.shell_env is not None and self.shell_env.gateway_only

    def window_parent(self, window: str) -> str | None:
        """Return the logical parent call ID of an open window without exposing its secret."""
        return entry.parent_bash_call_id if (entry := self._windows.get(window)) is not None else None

    def bind_response_task(self, task: asyncio.Task | None) -> None:
        """Retain the real response task before the run creates unmarked children."""
        self._response_task = task

    def _is_shutdown(self) -> bool:
        return (
            self.close_for_shutdown
            or task_is_process_shutdown(self._response_task)
            or current_task_is_process_shutdown()
        )

    def begin_shutdown(self) -> None:
        """Wake receipt polls without revoking authority or ending admitted calls."""
        if self._shutting_down:
            return
        self._shutting_down = True
        for call in self._calls.values():
            call.notify()

    def revoke(self) -> None:
        """Revoke bearer authority and wake any long-polling receipt readers."""
        super().revoke()
        for call in self._calls.values():
            call.notify()

    def _check_live(self) -> None:
        if self._revoked:
            msg = "Agent CLI authority is unavailable"
            raise CliAuthenticationError(msg)

    async def operation(  # noqa: PLR0911 - each wire operation returns its own response envelope.
        self,
        operation: AgentCliOperation,
        *,
        window: str | None,
    ) -> dict[str, object]:
        """Require the caller's open Bash window for reads and new operations."""
        self._check_live()
        if isinstance(operation, ToolListOperation | ToolSearchOperation | ContextListOperation | ContextReadOperation):
            self._require_bash_window(window)
        if isinstance(operation, ToolListOperation):
            return _page(self.catalog.metadata(operation.toolkit), operation.cursor, operation.limit)
        if isinstance(operation, ToolSearchOperation):
            return self._search(operation)
        if isinstance(operation, ContextListOperation):
            return _page(
                [
                    {"name": key, "length": len(value) if isinstance(value, str) else None}
                    for key, value in self._context.items()
                ],
                operation.cursor,
                operation.limit,
            )
        if isinstance(operation, ContextReadOperation):
            return await self._read_context(operation)
        if operation.operation == "calls.result.ack":
            call = self._owned_call(str(operation.call_id), window, usable=lambda entry: entry.receipt.result_ref)
            self._release_raw_result(call)
            return {"acknowledged": True}
        if isinstance(operation, ToolCallOperation):
            async with self._admission:
                self._check_live()
                call = self._submit_call(operation, window)
            return await self._poll_receipt(call, operation.submit_wait, window)
        async with self._admission:
            self._check_live()
            window = self._require_bash_window(window)
            self._require_capacity()
            future = asyncio.get_running_loop().create_future()
            self._admit(_Queued(operation, future), window)
        return await future

    def _search(self, operation: ToolSearchOperation) -> dict[str, object]:
        metadata = self.catalog.metadata(operation.toolkit)
        page = project_tool_search(search_tool_metadata(metadata, operation.query, operation.limit))
        if page is None:
            msg = "Tool search exceeds 16 KiB; narrow the query"
            raise CliOperationError(msg)
        return page

    def _submit_call(self, operation: ToolCallOperation, window: str | None) -> _Call:
        """Rejoin the existing call for a repeated call ID, or admit a new call."""
        call_id = str(operation.call_id)
        arguments = operation.canonical_arguments_json
        call = self._calls.get(call_id)
        if call is not None:
            self._check_result_window(call, window)
            if (
                call.receipt.toolkit,
                call.receipt.function,
                call.arguments_json,
                call.raw_result,
                call.stream is not None,
            ) != (operation.toolkit, operation.function, arguments, operation.raw_result, operation.stream):
                msg = "Call ID already belongs to a different operation"
                raise CliCallConflictError(msg)
            return call
        window = self._require_bash_window(window)
        if len(self._calls) >= _MAX_CALL_RECEIPTS:
            msg = f"This response already holds {_MAX_CALL_RECEIPTS} CLI call receipts"
            raise CliOperationError(msg)
        self._require_capacity()
        call = _Call(
            arguments,
            ToolCallReceipt(
                call_id=operation.call_id,
                toolkit=operation.toolkit,
                function=operation.function,
                status="queued",
                parent_bash_call_id=self._windows[window].parent_bash_call_id,
            ),
            window_secret=window,
            raw_result=operation.raw_result,
        )
        if operation.stream:
            loop = asyncio.get_running_loop()
            call.stream = CallOutputStream(loop)
            # Nobody reads the output of a call whose reader never comes or never starts to read, so it does not
            # run on.
            loop.call_later(_STREAM_ATTACH_SECONDS, lambda: call.read or self._request_cancel(call))
        self._calls[call_id] = call
        self._admit(_Queued(operation), window)
        return call

    def _require_bash_window(self, window: str | None) -> str:
        if window is None:
            # A mindroom-agent from another release, or a command that dropped the variable, sends none.
            msg = (
                "mindroom-agent sent no window; run this MindRoom release's mindroom-agent "
                "with its Bash command's MINDROOM_AGENT_CLI_WINDOW"
            )
            raise CliBashWindowRequiredError(msg)
        if self._stops_run:
            # The control fence rejects every window, including ones whose command still runs.
            msg = "Call cancelled before dispatch: continuation requires a rebuilt tool catalog"
            raise CliBashWindowRequiredError(msg)
        if window not in self._windows:
            msg = "This shell command's Bash call has ended; call mindroom-agent from a Bash call that is still running"
            raise CliBashWindowRequiredError(msg)
        return window

    def _require_capacity(self) -> None:
        # Finished tasks stay in the set until the window drains and reports their failures.
        if sum(not task.done() for task in self._active) >= _MAX_ACTIVE_OPERATIONS:
            msg = f"At most {_MAX_ACTIVE_OPERATIONS} CLI operations may run at once; wait for some to finish"
            raise CliOperationError(msg)

    async def _read_context(self, operation: ContextReadOperation) -> dict[str, object]:
        value = self._context.get(operation.name)
        if value is None:
            msg = "Context document is unavailable"
            raise CliOperationError(msg)
        if not isinstance(value, str):
            value = await asyncio.to_thread(value)
        end = min(len(value), operation.offset + operation.limit)
        while True:
            page: dict[str, object] = {
                "name": operation.name,
                "text": value[operation.offset : end],
                "next_offset": end if end < len(value) else None,
            }
            try:
                canonical_json(page)
            except ValueError:
                if end <= operation.offset:
                    raise
                end = operation.offset + (end - operation.offset) // 2
            else:
                return page

    async def _wait_for_call(self, call: _Call, wait_seconds: float, *, keep_waiting: Callable[[], bool]) -> None:
        with suppress(TimeoutError):
            async with asyncio.timeout(wait_seconds):
                while not self._revoked and keep_waiting():
                    await call.changed.wait()

    async def get_call(
        self,
        call_id: str,
        *,
        wait: float = 0.0,
        after_progress: int | None = None,
        window: str | None = None,
    ) -> dict[str, object]:
        """Receipt reads do not acquire the mutation or window locks or consume active capacity."""
        call = self._owned_call(call_id, window)
        seen = call.receipt.progress_revision if after_progress is None else after_progress
        return await self._poll_receipt(call, min(max(wait, 0.0), MAX_LONG_POLL_SECONDS), window, seen)

    async def _poll_receipt(
        self,
        call: _Call,
        wait_seconds: float,
        window: str | None,
        progress_revision: int | None = None,
    ) -> dict[str, object]:
        def pending() -> bool:
            return (
                not self._shutting_down
                and call.receipt.status not in _TERMINAL_STATUSES
                and (progress_revision is None or call.receipt.progress_revision == progress_revision)
            )

        if wait_seconds > 0 and pending() and self._long_poll_waiters < _MAX_LONG_POLL_WAITERS:
            self._long_poll_waiters += 1
            try:
                await self._wait_for_call(call, wait_seconds, keep_waiting=pending)
            finally:
                self._long_poll_waiters -= 1
            self._check_live()
            self._check_result_window(call, window)
        if wait_seconds > 0 and self._shutting_down and call.receipt.status not in _TERMINAL_STATUSES:
            msg = "The MindRoom process is shutting down."
            raise CliShuttingDownError(msg)
        return call.receipt.model_dump(mode="json")

    def _check_result_window(self, call: _Call, window: str | None) -> None:
        if call.raw_result:
            self._check_open_call_window(call, window)

    def _check_open_call_window(self, call: _Call, window: str | None) -> None:
        if window is None or call.window_secret != window or window not in self._windows:
            msg = "Agent CLI authority is unavailable"
            raise CliAuthenticationError(msg)

    def _owned_call(self, call_id: str, window: str | None, *, usable: Callable[[_Call], bool] = bool) -> _Call:
        self._check_live()
        call = self._calls.get(call_id)
        if call is None or not usable(call):
            msg = "Agent CLI authority is unavailable"
            raise CliAuthenticationError(msg)
        self._check_result_window(call, window)
        return call

    def get_call_result(self, call_id: str, *, window: str | None) -> bytes:
        """Return the buffered result only to its still-open command window."""
        call = self._owned_call(call_id, window, usable=lambda entry: entry.raw_bytes is not None)
        assert call.raw_bytes is not None
        return call.raw_bytes

    @staticmethod
    def _release_raw_result(call: _Call) -> None:
        call.raw_size = 0
        call.raw_bytes = None

    async def cancel_call(self, call_id: str, *, window: str | None = None) -> dict[str, object]:
        """Idempotently cancel one owned call without cancelling siblings or needing capacity."""
        call = self._owned_call(call_id, window)
        self._request_cancel(call)
        # Only the first cancel request waits for the task to end, so repeats hold no waiters.
        waits, call.cancel_awaited = not call.cancel_awaited, True
        if (
            waits
            and not call.awaiting_approval
            and call.task is not None
            and not call.task.done()
            and call.receipt.status not in _TERMINAL_STATUSES
        ):
            await self._wait_for_call(
                call,
                _CANCEL_SETTLE_TIMEOUT_SECONDS,
                keep_waiting=lambda: call.receipt.status not in _TERMINAL_STATUSES,
            )
        self._check_result_window(call, window)
        return call.receipt.model_dump(mode="json")

    def _request_cancel(self, call: _Call) -> None:
        """Cancel a call that has not ended, once: its task then ends soon."""
        if call.receipt.status in _TERMINAL_STATUSES:
            return
        first, call.cancel_requested = not call.cancel_requested, True
        if call.receipt.status == "queued":
            call.receipt = call.receipt.model_copy(
                update={
                    "status": "cancelled",
                    "cancel_outcome": "never_ran",
                    "outcome": "Call cancelled before dispatch",
                },
            )
            call.notify()
        if call.stream is not None:
            # The worker call's thread may wait to hand on output nobody reads now; it must get to the command's exit.
            call.stream.close()
        if first and not call.awaiting_approval and call.task is not None and not call.task.done():
            request_task_cancel(call.task, process_shutdown=self._is_shutdown())

    @staticmethod
    def _cancel_outcome(call: _Call, *, never_ran: bool) -> str | None:
        """Say what is known of a cancelled call's command: it never ran, or its runner saw its processes gone."""
        if never_ran:
            return "never_ran"
        return "stopped" if call.stream is not None and call.stream.stopped else None

    def _streamed_call(self, call_id: str, window: str | None) -> tuple[_Call, CallOutputStream]:
        call = self._owned_call(call_id, window, usable=lambda entry: entry.stream is not None)
        self._check_open_call_window(call, window)
        assert call.stream is not None
        return call, call.stream

    def stream_call(self, call_id: str, *, window: str | None) -> AsyncGenerator[dict[str, object]]:
        """Return the frames of one streamed call for its only reader; a reader that leaves cancels the call.

        Each frame has a ``t``: the call's ``progress``, then its command's ``started``, ``out`` and ``err`` bytes
        and ``exit`` as the worker sent them, and ``keepalive`` while it is quiet. The last line, without ``t``, is
        the call's settled receipt.
        """
        call, stream = self._streamed_call(call_id, window)
        if stream.attached:
            msg = "This call's output already has its reader"
            raise CliCallConflictError(msg)
        # Claimed before the response starts, so no second reader is told it may read. A reader that then never
        # starts to read keeps the claim, and the call is cancelled as one nobody came to read.
        stream.attached = True
        return self._relay(call, stream)

    async def _relay(self, call: _Call, stream: CallOutputStream) -> AsyncGenerator[dict[str, object]]:
        call.read = True
        revision = 0
        try:
            while not self._revoked:
                receipt = call.receipt
                if receipt.progress is not None and receipt.progress_revision > revision:
                    revision = receipt.progress_revision
                    yield {"t": "progress", "text": receipt.progress}
                elif not stream.frames.empty():
                    yield stream.frames.get_nowait()
                elif receipt.status in _TERMINAL_STATUSES:
                    yield receipt.model_dump(mode="json")
                    return
                else:
                    # After a cancel dropped the frames, only the call's end is left to wait for.
                    frame = None if stream.closed else asyncio.ensure_future(stream.frames.get())
                    waits = {asyncio.ensure_future(call.changed.wait()), *([frame] if frame else [])}
                    done, pending = await asyncio.wait(
                        waits,
                        timeout=_STREAM_KEEPALIVE_SECONDS,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for waiting in pending:
                        waiting.cancel()
                    if frame in done and frame.exception() is None:
                        yield frame.result()
                    elif not done:
                        yield {"t": "keepalive"}
        finally:
            stream.close()
            self._request_cancel(call)

    async def write_stdin(self, call_id: str, seq: int, data: str, *, eof: bool, window: str | None) -> bool:
        """Write one numbered chunk to the stdin of a streamed call's command; False once it takes no more."""
        call, stream = self._streamed_call(call_id, window)
        if stream.write_stdin is None or call.receipt.status in _TERMINAL_STATUSES:
            return False
        return await stream.write_stdin(seq, data, eof)

    @staticmethod
    def _show_progress(call: _Call, text: str) -> None:
        if call.receipt.status in _TERMINAL_STATUSES or call.receipt.progress == text:
            return
        call.receipt = call.receipt.model_copy(
            update={"progress": text, "progress_revision": call.receipt.progress_revision + 1},
        )
        call.notify()

    def _admit(self, queued: _Queued, window: str) -> None:
        call = self._calls[str(queued.operation.call_id)] if isinstance(queued.operation, ToolCallOperation) else None
        task = asyncio.create_task(
            self._dispatch(queued),
            name="agent-cli-admitted",
            context=self._windows[window].context.copy(),
        )
        if call is not None:
            call.task = task
        task.add_done_callback(queued.settle_waiter)
        self._active[task] = window

    @asynccontextmanager
    async def _window(self, parent_bash_call_id: str) -> AsyncIterator[str]:
        """Run one command's CLI calls; the command's timeout stops its processes, never the agent's calls it made."""
        window = f"mrwin_{secrets.token_urlsafe(24)}"
        async with self._admission:
            self._check_live()
            self._windows[window] = _OpenWindow(parent_bash_call_id, copy_context())
        try:
            yield window
        except asyncio.CancelledError:
            self._cancel_window(window)
            raise
        finally:
            # A call the command left running, such as one waiting for a person's approval, finishes first.
            await wait_for_future_until_complete(
                asyncio.create_task(self._drain_window(window), name="agent-cli-window-drain"),
                on_cancel=partial(self._cancel_window, window),
            )

    def _close_window(self, window: str) -> None:
        """Refuse later operations and drop the window's retained result data immediately."""
        self._windows.pop(window, None)
        for call in self._calls.values():
            if call.raw_result and call.window_secret == window:
                self._release_raw_result(call)
                call.receipt = call.receipt.model_copy(update={"outcome": None})

    def _cancel_window(self, window: str) -> None:
        """Stop one command's admitted CLI work and refuse its later calls; other running commands keep their CLI."""
        self._close_window(window)
        shutdown = self._is_shutdown()
        for task, owner in self._active.items():
            if owner == window:
                request_task_cancel(task, process_shutdown=shutdown)

    async def _drain_window(self, window: str) -> None:
        failures: list[Exception] = []
        while True:
            async with self._admission:
                tasks = tuple(task for task, owner in self._active.items() if owner == window)
                if not tasks:
                    # Recursive children may join while their admitted shell settles.
                    # Only quiescence closes this window's admission.
                    self._close_window(window)
                    break
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for task in tasks:
                self._active.pop(task, None)
            failures.extend(result for result in results if isinstance(result, Exception))
        if failures:
            msg = "Agent CLI admitted operation failed"
            raise ExceptionGroup(msg, failures)

    async def execute_bash(self, key: ToolKey, arguments: dict[str, object], call_id: str) -> ToolOutcome:
        """Own canonical execution of provider call ``call_id`` and forward the response's cancellation reason."""
        task = asyncio.create_task(self._execute_bash(key, arguments, call_id), name="agent-cli-bash")

        def cancel() -> None:
            self.revoke()
            self.close_for_shutdown = self._is_shutdown()
            request_task_cancel(task, process_shutdown=self.close_for_shutdown)

        try:
            return await wait_for_future_until_complete(task, on_cancel=cancel)
        except _StaleAttemptError:
            return _BASH_DISPATCH_CANCELLED
        except CliCatalogReloadedError as exc:
            # The refused call never ran; a minimal turn's run stops at this batch.
            return ToolOutcome(
                content=str(exc),
                stop_after_call=self._stops_run,
                turn_disposition=TurnDisposition.PARKED if self._parked_bash_call_id == call_id else None,
                is_error=True,
            )

    async def _execute_bash(self, key: ToolKey, arguments: dict[str, object], call_id: str) -> ToolOutcome:
        """Checkpoint exact provider history before any binding, hook or shell IO."""
        self._check_live()
        if self._stops_run:
            return _BASH_DISPATCH_CANCELLED
        if self._binding_retired or key.toolkit != "shell":
            msg = "Bash binding is unavailable"
            raise ValueError(msg)
        self._active_bash += 1
        self._bash_idle.clear()
        try:
            await self.checkpoint.persist(call_id)
            await self._authorize(self, key, arguments)
            binding = await self.catalog.bind(key)

            async def authorize() -> None:
                self._check_dispatch()
                await self._authorize(self, key, arguments)
                self._check_dispatch()

            events = self.execute_shell(
                binding,
                call_id,
                arguments,
                parent=call_id,
                authorize=authorize,
            )
            media_results = []
            async with closing_async_stream(events):
                terminal: AgentToolCallStep | None = None
                async for event in events:
                    if isinstance(event, AgentToolCallMedia):
                        media_results.append(event.media)
                    elif isinstance(event, AgentToolCallStep):
                        terminal = event
            if terminal is None:
                msg = "Canonical shell returned no terminal execution"
                raise RuntimeError(msg)
            result = terminal.call.result
            # A control call ends the run after its batch. The shell result still answers the provider's call.
            outcome = tool_outcome(
                _with_media(ToolValue(content="" if result is None else result), media_results),
                stop_after_call=self._stops_run,
                turn_disposition=TurnDisposition.PARKED if self._parked_bash_call_id == call_id else None,
                is_error=bool(terminal.call.is_error),
                counts_as_tool_failure=terminal.counts_as_tool_failure,
                saved_output=terminal.saved_output,
            )
            self.checkpoint.complete(call_id, outcome)
            if self.checkpoint.needs_approval_refresh(call_id):
                await self.checkpoint.persist(call_id, refresh=True)
            return outcome
        finally:
            self._finish_bash()

    def _finish_bash(self) -> None:
        """Release a closing turn's batch only once all its Bash calls and their CLI windows have settled."""
        self._active_bash -= 1
        if not self._active_bash:
            if self._close_task is not None:
                self.checkpoint.release_batch()
            self._bash_idle.set()

    async def execute_shell(
        self,
        binding: PreparedAgentToolBinding,
        call_id: str,
        arguments: dict[str, object],
        *,
        parent: str,
        authorize: Callable[[], Awaitable[None]],
        requirement: RunRequirement | None = None,
    ) -> AsyncIterator[AgentToolCallEvent]:
        """Drain shell work and nested media for both live Bash and exact recovery."""
        window: str | None = None

        async def leaf(values: dict[str, object]) -> object:
            nonlocal window
            async with self._window(parent) as window:
                return await self._invoke_shell(binding, values, window=window)

        events = self._execute(
            binding,
            call_id,
            arguments,
            parent=parent,
            authorize=authorize,
            shell_leaf=leaf,
            requirement=requirement,
        )
        drop_media = False
        try:
            async with closing_async_stream(events):
                async for event in events:
                    self._check_control(event, parent=parent)
                    if isinstance(event, AgentToolCallStep) and event.call.is_error and event.counts_as_tool_failure:
                        drop_media = True
                    yield event
        finally:
            media = self._media.pop(window, []) if window is not None else []
        if not drop_media:
            for item in media:
                yield AgentToolCallMedia(item)

    async def run_native_shell(self, run: Callable[[], Awaitable[object]]) -> object:
        """Run one standard-mode native shell call inside its own CLI window and environment."""
        self._check_live()
        if self.shell_env is None:
            msg = "Native shell has no CLI environment"
            raise RuntimeError(msg)
        window: str | None = None
        try:
            async with self._window(f"native-{uuid4().hex}") as window:
                with bound_agent_cli_shell_env(self.shell_env, window=window):
                    result = await run()
        finally:
            media = self._media.pop(window, []) if window is not None else []
        # Media returned by its CLI calls reaches the model with the shell result, as in minimal Bash.
        return _with_media(result, media) if media else result

    async def _invoke_shell(
        self,
        binding: PreparedAgentToolBinding,
        arguments: dict[str, object],
        *,
        window: str,
    ) -> object:
        """Run the agent's own shell function, wherever it runs, with the CLI environment of ``window``."""
        self._check_live()
        if self.shell_env is None and not self._sandbox_only:
            msg = "Minimal Bash has no CLI environment"
            raise RuntimeError(msg)
        entrypoint = binding.function.entrypoint
        env_ctx = (
            nullcontext()
            if self._sandbox_only and self.shell_env is None
            else bound_agent_cli_shell_env(cast("AgentCliShellEnv", self.shell_env), window=window)
        )
        with env_ctx:
            if inspect.iscoroutinefunction(entrypoint):
                return await entrypoint(**arguments)
            # Sync calls must finish before the owning operation's lifetime ends.
            return await wait_for_future_until_complete(asyncio.create_task(asyncio.to_thread(entrypoint, **arguments)))

    async def _execute(  # noqa: C901 - one call through its approval waits and its delegation
        self,
        binding: PreparedAgentToolBinding,
        call_id: str,
        arguments: dict[str, object],
        *,
        parent: str | None,
        authorize: Callable[[], Awaitable[None]],
        shell_leaf: Callable[[dict[str, object]], Awaitable[object]] | None = None,
        requirement: RunRequirement | None = None,
    ) -> AsyncIterator[AgentToolCallEvent]:
        while True:
            events = (
                execute_agent_tool_call(binding, call_id, arguments, authorize=authorize, requirement=requirement)
                if shell_leaf is None
                else execute_agent_shell_call(
                    binding,
                    call_id,
                    arguments,
                    shell_leaf=shell_leaf,
                    authorize=authorize,
                    requirement=requirement,
                )
            )
            waiting = None
            async with closing_async_stream(events):
                async for event in events:
                    if isinstance(event, AgentToolCallStep):
                        emit_cli_tool_event(event, parent)
                    elif isinstance(event, AgentToolCallWaiting):
                        waiting = event.requirement
                    yield event
            if waiting is None:
                return
            if waiting.needs_external_execution and binding.key.toolkit == "delegate" and parent is not None:
                async with self._delegation:
                    delegated = self._execute_delegation(
                        binding,
                        waiting,
                        call_id=call_id,
                        parent=parent,
                        authorize=authorize,
                    )
                    async with closing_async_stream(delegated):
                        async for event in delegated:
                            if structured_result_requested() and isinstance(text := event.call.result, str):
                                shown = replace(event, call=replace(event.call, result=structured_result_preview(text)))
                            else:
                                shown = event
                            emit_cli_tool_event(shown, parent)
                            yield event
                return
            if not waiting.needs_confirmation or waiting.needs_external_execution:
                msg = "CLI approval contains an unsupported non-confirmation requirement"
                raise RuntimeError(msg)
            runtime = self.catalog.runtime_context
            if runtime is None or (handler := runtime.cli_approval_handler) is None or parent is None:
                msg = "CLI approval requires its response owner"
                raise RuntimeError(msg)
            # Native iterator has closed; no catalog mutation lock spans human time.
            with self.catalog.tool_scope():
                freeze_worker_approval_options(
                    (waiting,),
                    runtime.runtime_paths,
                    self.catalog.agent_name,
                    {binding.function.name: binding.function},
                )
            await self.checkpoint.persist_approval(parent)
            presentation = CollectedStreamPresentation(
                show_tool_calls=True,
                track_hidden_tools=True,
                preview_limits=runtime.current_config.defaults.tool_trace_preview.to_limits(),
            )
            presentation.start_tool(waiting.tool_execution.call, origin=ToolCallOrigin(parent, binding.key.toolkit))
            resolved = await self._approved(
                call_id,
                handler,
                PausedAttempt(
                    session_id=self.catalog.run.session_id,
                    run_id=self.catalog.run.run_id,
                    requirements=(waiting,),
                    toolkit_owners={
                        (self.catalog.agent_name, binding.key.function): binding.approval_toolkit,
                    },
                    runtime_model_name=self.catalog.run.model_name,
                    runtime_attachment_ids=retained_runtime_attachment_ids(runtime),
                    memory_exposures=tuple(runtime._memory_exposures or ()),
                    response_text=presentation.final_text(),
                    tool_trace=tuple(presentation.tool_trace),
                    cli_call=CliApprovalCall(
                        toolkit=binding.approval_toolkit,
                        function=binding.key.function,
                        arguments=arguments,
                        call_id=call_id,
                        parent_bash_call_id=parent,
                        requirements=(waiting,),
                        delegation_depth=self._delegation_depth,
                    ).to_dict(),
                ),
            )
            if len(resolved) != 1:
                msg = "CLI approval no longer identifies its exact call"
                raise ValueError(msg)
            requirement = resolved[0]

    async def _approved(
        self,
        call_id: str,
        handler: Callable[[PausedAttempt], Awaitable[tuple[RunRequirement, ...]]],
        paused: PausedAttempt,
    ) -> tuple[RunRequirement, ...]:
        """Wait for one call's approval; a cancel that arrived meanwhile ends the call unrun when the wait ends."""
        self.approval_waited = True
        if (reader := self.catalog.run.tool_output_reader) is not None:
            reader.disable_disk_fold_recall()
        call = self._calls.get(call_id)
        if call is None:
            return await handler(paused)
        call.awaiting_approval = True
        try:
            resolved = await handler(paused)
        finally:
            call.awaiting_approval = False
        if call.cancel_requested:
            # Only a delegation, whose child may have run, has started before it waits for approval.
            msg = (
                "Call cancelled before dispatch"
                if call.receipt.status == "waiting"
                else "Call interrupted after dispatch; effects may have occurred"
            )
            raise _StaleAttemptError(msg)
        return resolved

    async def _execute_delegation(  # noqa: C901 - serialized child lifecycle across approval waits
        self,
        binding: PreparedAgentToolBinding,
        requirement: RunRequirement,
        *,
        call_id: str,
        parent: str,
        authorize: Callable[[], Awaitable[None]],
    ) -> AsyncIterator[AgentToolCallStep]:
        if self._run_child is None:
            msg = "CLI delegation requires a child response runner"
            raise RuntimeError(msg)
        approval_calls = None
        started = False
        child_toolkits: dict[str, str | None] = {}

        def on_child_event(event: object) -> None:
            if isinstance(event, ToolStarted | ToolCompleted):
                child_call_id = event.call.tool_call_id
                if child_call_id in child_toolkits:
                    emit_cli_run_event(event, parent=parent, toolkit_name=child_toolkits[child_call_id])

        while True:
            try:
                async with self.catalog.dispatch(binding, authorize, exclusive=False):
                    if not started:
                        started = True
                        yield AgentToolCallStep("started", binding.key, requirement.tool_execution.call)
                    # Child progress and refusals belong to its own calls, not this call's receipt.
                    with call_progress_sink_scope(None):
                        result = await advance_cli_delegation(
                            binding,
                            requirement,
                            parent_bash_call_id=parent,
                            delegation_depth=self._delegation_depth,
                            refresh_scheduler=self._refresh_scheduler,
                            approval_calls=approval_calls,
                            on_event=on_child_event,
                            run_child=self._run_child,
                        )
            except (CliCatalogReloadedError, ThreadWorkerPlacementChangedError) as exc:
                # Dispatch has unwound; only an already presented child wait can need settlement.
                if approval_calls is None:
                    raise
                reason = str(exc)
                with call_progress_sink_scope(None):
                    settled = await refuse_cli_delegation(binding, requirement, reason=reason, on_event=on_child_event)
                call = replace(requirement.tool_execution.call, result=reason, is_error=True)
                completion = AgentToolCallStep("completed", binding.key, call)
                if isinstance(exc, CliCatalogReloadedError):
                    if settled:
                        emit_cli_tool_event(completion, parent)
                    raise
                yield completion
                return
            if not isinstance(result, PausedAttempt):
                yield AgentToolCallStep("completed", binding.key, result.call)
                return
            runtime = self.catalog.runtime_context
            if runtime is None or (handler := runtime.cli_approval_handler) is None:
                msg = "CLI approval requires its response owner"
                raise RuntimeError(msg)
            await self.checkpoint.persist_approval(parent)
            presentation = CollectedStreamPresentation(
                show_tool_calls=True,
                track_hidden_tools=True,
                preview_limits=runtime.current_config.defaults.tool_trace_preview.to_limits(),
            )
            for tool in result.tools:
                child_toolkit = result.toolkit_owners.get(
                    (result.approval_agent_name or self.catalog.agent_name, tool.tool_name),
                )
                child_toolkits[tool.tool_call_id] = child_toolkit
                emit_cli_run_event(ToolStarted(tool.call), parent=parent, toolkit_name=child_toolkit)
                presentation.start_tool(tool.call, origin=ToolCallOrigin(parent, child_toolkit))
            paused = replace(result, response_text=presentation.final_text(), tool_trace=tuple(presentation.tool_trace))
            resolved = await self._approved(call_id, handler, paused)
            approval_calls = approval_calls_for_cli_pause(
                paused,
                self.catalog.agent_name,
                resolved,
                self.catalog.runtime_paths,
            )

    @property
    def _stops_run(self) -> bool:
        return self._parked_bash_call_id is not None or bool(self.control_calls)

    def _check_control(self, event: AgentToolCallEvent, *, parent: str | None) -> None:
        if isinstance(event, AgentToolCallStep):
            # Fence while the call still owns the catalog lock. Calls already running can drain.
            if event.turn_disposition is not None:
                assert parent is not None
                self._parked_bash_call_id = parent
            elif event.kind == "continuation_required":
                self.control_calls.append(event.call)

    def _check_dispatch(self) -> None:
        self._check_live()
        if self._stops_run:
            msg = "Call cancelled before dispatch: continuation requires a rebuilt tool catalog"
            raise _StaleAttemptError(msg)

    async def authorize_prepared_read(self, key: ToolKey) -> None:
        """Recheck an eager read outside Bash without opening a window or executing a tool."""
        if self._revoked or self._binding_retired or self._stops_run or self.shell_env is None:
            msg = "The CLI turn no longer authorizes prepared reads"
            raise PermissionError(msg)
        if key not in self.catalog.prepared_keys(key.toolkit):
            msg = "The CLI turn does not offer this prepared read"
            raise PermissionError(msg)
        await self._authorize(self, key, {})

    async def _describe_function(self, key: ToolKey | str) -> dict[str, object]:
        self._check_dispatch()
        await self._authorize(self, key, {})
        binding = await self.catalog.bind(key, check_current=self._check_dispatch)
        self._check_dispatch()
        function = binding.function
        definition = tool_definition(function.definition())
        result: dict[str, object] = {
            "toolkit": binding.key.toolkit,
            "function": binding.key.function,
            "description": definition["description"],
            "input_schema": definition["parameters"],
            "instructions": list(binding.instructions),
        }
        if function.output_schema is not None:
            result["output_schema"] = function.output_schema
        if function.returns is not None:
            result["returns"] = function.returns
        return result

    async def _describe_toolkit(  # noqa: C901, PLR0912 - selector precedence stays in one place
        self,
        name: str,
        *,
        require_single: bool,
    ) -> dict[str, object]:
        toolkit = canonical_tool_name(name)
        keys = self.catalog.prepared_keys(toolkit)
        unbound = not keys and self.catalog.knows_toolkit(toolkit)
        if (
            require_single
            and (len(keys) == 1 or unbound)
            and self.catalog.has_competing_function(
                name,
                exclude_toolkit=toolkit,
            )
        ):
            raise PermissionError
        single = None
        if len(keys) == 1:
            single = await self._describe_function(keys[0])
        elif unbound:
            try:
                single = await self._describe_function(toolkit)
            except AmbiguousToolkitError as exc:
                if require_single:
                    raise
                keys = exc.keys
            except UnknownToolkitError:
                # An explicitly named deferred namespace that yielded no functions cannot redirect.
                raise PermissionError from None
        if single is not None:
            if require_single and self.catalog.has_competing_function(name, exclude_toolkit=toolkit):
                raise PermissionError
            return single
        if not keys or require_single:
            try:
                if (key := self.catalog.exact_key(name)) is not None:
                    return await self._describe_function(key)
            except (CliAuthenticationError, CliOperationError, _StaleAttemptError):
                raise
            except Exception:  # noqa: S110
                pass  # A failed inference is a miss, not a diagnostic about its candidate.
            if keys:
                raise AmbiguousToolkitError(toolkit, keys)
            return await self._describe_function(toolkit)  # Ordinary miss, with authorized suggestions.
        functions = []
        for key in sorted(keys, key=lambda key: key.function):
            with suppress(PermissionError):
                functions.append(await self._describe_function(key))
        if not functions:
            msg = "Tool is unavailable"
            raise CliOperationError(msg)
        return {"toolkit": toolkit, "functions": functions}

    async def _describe_selector(self, operation: ToolDescribeOperation) -> dict[str, object]:
        self._check_dispatch()
        toolkit = operation.toolkit
        result = (
            await self._describe_toolkit(toolkit, require_single=operation.require_single)
            if operation.function is None
            else await self._describe_function(ToolKey(canonical_tool_name(toolkit), operation.function))
        )
        document = schema_context_document(result)
        if len(document.encode()) > 32 * 1024:
            function = result.get("function")
            toolkit = cast("str", result["toolkit"])
            schema_key = ToolKey(toolkit, function) if isinstance(function, str) else toolkit
            result = {"toolkit": toolkit}
            if isinstance(function, str):
                result["function"] = function
            name = self._schema_documents.setdefault(schema_key, f"tool-schema-{len(self._schema_documents)}")
            self._context[name] = document
            result["context"] = {"name": name, "length": len(document), "operation": "context.read"}
        return result

    async def _describe(self, queued: _Queued, operation: ToolDescribeOperation) -> None:
        try:
            try:
                result = await self._describe_selector(operation)
            except PermissionError as exc:
                msg = "Tool is unavailable"
                raise CliOperationError(msg) from exc
            except UnknownToolError as exc:
                # Production authorization binds the key, so an unknown name can surface from either call.
                raise CliOperationError(str(exc)) from exc
            if queued.future is not None and not queued.future.done():
                queued.future.set_result(result)
        except Exception as exc:
            if queued.future is not None and not queued.future.done():
                queued.future.set_exception(exc)

    async def _dispatch(self, queued: _Queued) -> None:  # noqa: C901, PLR0912, PLR0915
        operation = queued.operation
        if isinstance(operation, ToolDescribeOperation):
            await self._describe(queued, operation)
            return
        key = ToolKey(operation.toolkit, operation.function)
        call_id = str(operation.call_id)
        call = self._calls[call_id]
        if call.receipt.status != "queued":
            return
        window = call.window_secret
        arguments = cast("dict[str, object]", read_json(call.arguments_json))
        call.receipt = call.receipt.model_copy(update={"status": "running"})
        started = False
        allow_output_files = True
        refused = False
        cancelled_never_ran = False
        observed_terminal = False
        status = "failed"
        result: object = "Tool did not return a terminal execution"
        media_results: list[ToolValue] = []
        try:
            self._check_dispatch()
            await self._authorize(self, key, arguments)
            binding = await self.catalog.bind(key, check_current=self._check_dispatch)
            allow_output_files = binding.function.allow_output_files

            async def authorize() -> None:
                if started:
                    self._check_live()
                else:
                    self._check_dispatch()
                await self._authorize(self, key, arguments)

            def mark_refused() -> None:
                nonlocal refused
                refused = True

            def mark_cancelled_never_ran() -> None:
                nonlocal cancelled_never_ran
                cancelled_never_ran = True

            structured = structured_tool_result() if operation.raw_result else nullcontext()
            async with display_progress(partial(self._show_progress, call), limit=_MAX_PROGRESS_LENGTH) as report:
                with (
                    structured as metadata,
                    call_progress_sink_scope(
                        report,
                        on_refused=mark_refused,
                        on_cancelled_never_ran=mark_cancelled_never_ran,
                        stream=call.stream,
                    ),
                    # The tool-hook mask runs inside both listeners; delegated tools do not report to the parent's receipt.
                    tool_progress_reporter(report, forward=True) if key.toolkit != "delegate" else nullcontext(),
                ):
                    events = self._execute(
                        binding,
                        call_id,
                        arguments,
                        parent=call.receipt.parent_bash_call_id,
                        shell_leaf=partial(self._invoke_shell, binding, window=window)
                        if is_shell_command(key.toolkit, key.function)
                        else None,
                        authorize=authorize,
                    )
                    async with closing_async_stream(events):
                        async for event in events:
                            self._check_control(event, parent=call.receipt.parent_bash_call_id)
                            if isinstance(event, AgentToolCallMedia):
                                self._media.setdefault(window, []).append(event.media)
                                media_results.append(event.media)
                            elif isinstance(event, AgentToolCallWaiting):
                                call.receipt = call.receipt.model_copy(update={"status": "waiting"})
                            elif event.kind == "started":
                                started = True
                                call.receipt = call.receipt.model_copy(update={"status": "running"})
                            else:
                                observed_terminal = True
                                status = "failed" if event.call.is_error else "completed"
                                result = event.saved_output if event.saved_output is not None else event.call.result
                                if metadata is not None and event.structured is not None:
                                    status, result = _structured_outcome(event, metadata)
        except _StaleAttemptError as exc:
            status = "cancelled"
            result = str(exc)
        except (UnknownToolError, CliCatalogReloadedError) as exc:
            result = str(exc)
            if key == ToolKey("shell", WORKER_SHELL_FUNCTION) and isinstance(exc, UnknownToolError):
                context = self.catalog.runtime_context
                if context is not None:
                    config, agent, paths = context.current_config, context.agent_name, context.runtime_paths
                    routed = agent in config.agents and tool_placement(paths, context.plugins.tools).runs_in_worker(
                        "shell",
                        config.resolve_agent(agent).tools.worker_tools,
                    )
                    with self.catalog.tool_scope():
                        reason = named_shell_refusal(agent, config, paths, routed=routed)
                    if reason is not None:
                        result, refused = reason, True
        except (ValueError, PermissionError):
            result = "Tool is unavailable or arguments are invalid"
        except asyncio.CancelledError:
            if not observed_terminal:
                status = "cancelled"
                result = "Call interrupted after dispatch; effects may have occurred"
            raise
        except Exception:
            result = "Internal CLI operation failed"
            raise
        finally:
            try:
                attachments = [
                    reference
                    for media in media_results
                    for reference in register_cli_media(
                        media,
                        context=self.catalog.runtime_context,
                        policy=self._output_file_policy if allow_output_files else None,
                        call_id=call_id,
                    )
                ]
                data = call.receipt.model_dump(mode="json") | {
                    "status": status,
                    "error_kind": "named_worker_refusal" if refused and status == "failed" else None,
                    "cancel_outcome": self._cancel_outcome(call, never_ran=cancelled_never_ran or not started)
                    if status == "cancelled"
                    else None,
                    "attachments": attachments,
                }
                if operation.raw_result and status == "completed":
                    call.receipt = self._raw_receipt(call, window, data, result)
                else:
                    data["outcome"] = (
                        str(result)[:2048]
                        if operation.raw_result
                        else project_cli_result(result, self._output_file_policy, key, allow_output_files)
                    )
                    call.receipt = ToolCallReceipt.model_validate(data)
            except Exception:  # Projection failure cannot undo an observed completed execution.
                call.receipt = call.receipt.model_copy(
                    update={
                        "status": status,
                        "error_kind": "result_unavailable" if operation.raw_result and status == "completed" else None,
                        "outcome": "Tool result receipt could not be encoded"
                        if operation.raw_result
                        else {"error": "Tool result projection failed; execution status is retained"},
                    },
                )
            finally:
                if call.stream is not None:
                    # The reader still takes the frames it holds; the worker call's thread stops waiting to add one.
                    call.stream.frames.shutdown()
                call.notify()

    def _raw_receipt(self, call: _Call, window: str, data: dict[str, object], value: object) -> ToolCallReceipt:
        if window not in self._windows:
            error = "Command window closed before the tool result was delivered"
        else:
            try:
                normalized = to_json_compatible(value)
                raw = json.dumps(normalized, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()
            except (TypeError, ValueError, RecursionError):
                error = "Tool result must be strict JSON"
            else:
                if len(raw) > MAX_RAW_RESULT_BYTES:
                    error = f"Tool result exceeded the {MAX_RAW_RESULT_BYTES:,}-byte per-call limit"
                elif len(raw) + sum(entry.raw_size for entry in self._calls.values()) > _MAX_TURN_RAW_RESULT_BYTES:
                    error = f"Tool result exceeded the {_MAX_TURN_RAW_RESULT_BYTES:,}-byte live turn limit"
                else:
                    inline = len(canonical_json(data).encode()) + len(raw) <= MAX_ENVELOPE_BYTES // 2
                    receipt = ToolCallReceipt.model_validate(
                        data | {"outcome": read_json(raw) if inline else None, "result_ref": not inline},
                    )
                    call.raw_size = len(raw)
                    call.raw_bytes = None if inline else raw
                    return receipt
        return ToolCallReceipt.model_validate(
            data | {"status": "completed", "error_kind": "result_unavailable", "outcome": error, "result_ref": False},
        )

    def end_run_for_reload(self) -> None:
        """Stop the attempt's run after its batch and refuse its later calls: a config reload refused one."""
        self.control_calls.append(ReportedCall("config-reload", CONFIG_RELOAD_CALL, None, RELOAD_STOPPED))
        if (record := self.catalog.record) is not None:
            # Stored with the run, so whoever settles it later, as recovery after a restart does, reads why it ended.
            record.metadata = {**(record.metadata or {}), CONFIG_RELOAD_CALL: RELOAD_STOPPED}

    async def retire_binding(self) -> None:
        """Retire this attempt while retaining receipts and the response grant.

        Join active minimal Bash calls first. Native shell windows can span rebuilds, and background jobs, which
        may still open a window once approved, keep the catalog until they settle.
        """
        self._binding_retired = True
        if (reader := self.catalog.run.tool_output_reader) is not None:
            reader.clear_run_local()
        await self._bash_idle.wait()
        self.checkpoint.release_batch()
        if defer_execution_cleanup(self.catalog.close, resource=self.catalog):
            return
        if self._windows:
            self._retired_catalogs.append(self.catalog)
        else:
            await self.catalog.close()

    def bind_catalog(
        self,
        catalog: PreparedAgentToolCatalog,
        *,
        context: Mapping[str, ContextDocument] | None = None,
    ) -> None:
        """Install the next attempt only after retiring the previous catalog."""
        if not self._binding_retired:
            msg = "Previous CLI catalog must retire before replacement"
            raise RuntimeError(msg)
        if self.owner.execution_identity != catalog.effective_execution_identity:
            msg = "Replacement CLI catalog execution identity does not match its turn owner"
            raise ValueError(msg)
        self.catalog = catalog
        if context is not None:
            self._context = dict(context)
        self.checkpoint = BatchCheckpoint(catalog)
        self.control_calls = []
        self._parked_bash_call_id = None
        self._binding_retired = False

    async def close(self) -> None:
        """Revoke first, preserve cancellation reason, then settle all owned work."""
        if self._close_task is None:
            self.revoke()
            # A running Bash may still need its batch while close cancels and drains its admitted CLI work.
            # Let the last Bash drop it rather than waiting on Bash here.
            if not self._active_bash:
                self.checkpoint.release_batch()
            self.close_for_shutdown = self._is_shutdown()
            self._close_task = asyncio.create_task(self._close(), name="agent-cli-turn-close")
        await wait_for_future_until_complete(self._close_task)

    async def _close(self) -> None:
        async with self._admission:
            for task in self._active:
                request_task_cancel(task, process_shutdown=self.close_for_shutdown)
            tasks = tuple(self._active)
            self._active.clear()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for call in self._calls.values():
            self._release_raw_result(call)
        self._calls.clear()
        self.shell_env = None
        for catalog in (*self._retired_catalogs, self.catalog):
            await catalog.close()
        self._retired_catalogs.clear()
