"""Run a Monty snippet against a native run's prepared tools, without exposing the host OS."""

from __future__ import annotations

import asyncio
import sys
from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from itertools import chain
from typing import TYPE_CHECKING
from uuid import uuid4

from pydantic import StrictFloat  # noqa: TC002 - the tool's runtime schema uses this annotation.

from mindroom.agent_cli.shell_contract import SHELL_FUNCTION
from mindroom.agent_loop.spec import UnstoredSession
from mindroom.agent_loop.tools import MAX_CONSECUTIVE_TOOL_FAILURES
from mindroom.approval.tool_owners import authorize_prepared_tool_call
from mindroom.custom_tools.job import is_job_function
from mindroom.custom_tools.python_sandbox import (
    bounded_sandbox_text,
    sandbox_input_error,
    sandbox_repr_parts,
    sandbox_slots,
)
from mindroom.delegation.lifecycle import running_child_id
from mindroom.delegation.state import is_delegate_toolkit_function
from mindroom.monty_runtime import resolve_monty_binary
from mindroom.redaction import redact_sensitive_text
from mindroom.tool_system.agent_tool_calls import (
    AgentToolCallStep,
    HeadlessToolAuthority,
    PreparedAgentToolCatalog,
    execute_agent_tool_call,
)
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.call_record import recording_tool_call_summaries
from mindroom.tool_system.context_bound_streams import closing_async_stream
from mindroom.tool_system.invocation import client_tool_result
from mindroom.tool_system.progress import structured_tool_result, tool_progress_reporter
from mindroom.tool_system.runtime_context import (
    code_mode_dispatch_scope,
    current_code_mode_run,
    current_execution_identity,
    current_plugins,
    get_detached_requester_context,
    get_tool_runtime_context,
)
from mindroom.tool_system.tool_access import ToolKey, UnknownToolError, search_tool_metadata, tool_definition
from mindroom.tool_system.tool_function import ToolOutcome

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import pydantic_monty as monty

    from mindroom.tool_system.agent_tool_calls import PreparedAgentToolBinding
    from mindroom.tool_system.runtime_context import CodeModeRun
    from mindroom.tool_system.tool_function import ToolFunction
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

_MAX_CALLS = 64
_MAX_OUTPUT_BYTES = 65_536
_TIMEOUT = "TimeoutError: Code Mode reached its time limit."
_UNAVAILABLE = "Code Mode requires an authenticated native agent run with `code_mode` enabled."
_WORKER_ERROR = "Code Mode could not run its Monty worker."
# Both Monty toolkits share a semaphore; a guest must not check out a second interpreter while holding its first.
_BLOCKED_TOOLKITS = {"code_mode", "dynamic_tools", "filesystem", "python_sandbox", "shell"}
_REJECTED_ARGUMENTS = {"background_after", "mindroom_output_path"}


def _callable(function: ToolFunction, blocked: set[str]) -> bool:
    return not (
        function.gate is not None
        or is_job_function(function)
        or function.controls_run
        or is_delegate_toolkit_function(function)
        or function.registered_toolkit in blocked
        or function.name in {"call_tool", "code_mode", SHELL_FUNCTION}
        or (function.registered_toolkit, function.name) == ("desktop", "run_desktop_shell")
    )


async def _prepare(scope: CodeModeRun) -> tuple[PreparedAgentToolCatalog, ResolvedWorkerTarget]:
    """Capture authority after the native middleware has bound the actual team member, if any."""
    async with scope.prepare_lock:
        if scope.prepared is not None:
            return scope.prepared
        authority = get_tool_runtime_context()
        if authority is None:
            detached = get_detached_requester_context()
            identity = current_execution_identity()
            if detached is None or identity is None or identity.channel != "headless":
                raise RuntimeError(_UNAVAILABLE)
            authority = HeadlessToolAuthority(detached, identity)
        elif authority.agent_reply_memberships is None:
            raise RuntimeError(_UNAVAILABLE)
        else:
            # Hooks still run with the real conversation, but only the enclosing Code Mode call is shown.
            authority = replace(authority, tool_calls_shown=False)
        if isinstance(scope.run.session, UnstoredSession):
            raise RuntimeError(_UNAVAILABLE)  # noqa: TRY004 - no stored authority
        catalog = PreparedAgentToolCatalog(
            run=scope.run,
            authority=authority,
            store=None,
            middleware=scope.middleware,
            max_tool_calls_per_turn=None,  # Native dispatch and scripts share the budget in CodeModeRun.
        )
        registry = current_plugins(catalog.config, catalog.runtime_paths).tools
        blocked = _BLOCKED_TOOLKITS | {name for name, metadata in registry.entries.items() if metadata.executes_code}
        await catalog.prepare(scope.toolkits, include=lambda function: _callable(function, blocked))
        scope.prepared = catalog, catalog.worker_target()
        return scope.prepared


def _name(value: object) -> str:
    if not isinstance(value, str) or not 1 <= len(value) <= 128:
        msg = "Expected a non-empty toolkit or function name (at most 128 characters)."
        raise RuntimeError(msg)
    return value


def _limit(value: object, maximum: int) -> int:
    if type(value) is not int or not 1 <= value <= maximum:
        msg = f"Expected an integer between 1 and {maximum}."
        raise RuntimeError(msg)
    return value


def _plain_data(value: object, depth: int = 0) -> bool:
    """Do not pass opaque Python objects or callable capabilities to Monty's host-object bridge."""
    if value is None or type(value) in (str, int, float, bool, bytes):
        return True
    if depth >= 64:
        return False
    if type(value) is dict:
        return all(type(key) is str and _plain_data(item, depth + 1) for key, item in value.items())
    if type(value) is list or type(value) is tuple:
        return all(_plain_data(item, depth + 1) for item in value)
    return False


def _reported_failure(event: AgentToolCallStep, fallback: str) -> str:
    if event.structured is not None and event.structured.succeeded:
        return f"Tool {event.key.toolkit}.{event.key.function} returned data Code Mode cannot use. Call it directly instead."
    # The structured trace bounds text, but model_tool_outcome does not redact it. Only forward deliberate
    # user-facing failure outcomes and catalog refusals, never the text of a host exception.
    if event.call.is_error and event.call.result and (event.structured is None or event.structured.error is None):
        return redact_sensitive_text(event.call.result, max_length=500)
    return fallback


def _guest_definition(binding: PreparedAgentToolBinding) -> dict[str, object]:
    definition = binding.function.definition()
    parameters = dict(definition.parameters)
    if isinstance(properties := parameters.get("properties"), Mapping):
        parameters["properties"] = {name: prop for name, prop in properties.items() if name not in _REJECTED_ARGUMENTS}
    if isinstance(required := parameters.get("required"), list):
        parameters["required"] = [name for name in required if name not in _REJECTED_ARGUMENTS]
    return {"toolkit": binding.key.toolkit, **tool_definition(replace(definition, parameters=parameters))}


def _metadata(binding: PreparedAgentToolBinding) -> dict[str, str]:
    return {
        "toolkit": binding.key.toolkit,
        "function": binding.key.function,
        "description": binding.function.description or "",
    }


class _ScriptCalls:
    """One script's host helpers. Only call names and statuses reach the automatic summary."""

    def __init__(self, scope: CodeModeRun, catalog: PreparedAgentToolCatalog, target: ResolvedWorkerTarget) -> None:
        self.scope = scope
        self.catalog = catalog
        self.target = target
        self.calls: list[tuple[str, str]] = []
        self.refused = 0
        self.stdout = bytearray()

    def collect_print(self, _stream: str, text: str) -> None:
        """Keep a bounded stdout prefix without aborting the script at the output limit."""
        if remaining := _MAX_OUTPUT_BYTES - len(self.stdout):
            self.stdout.extend(text[:remaining].encode("utf-8", errors="replace")[:remaining])

    def _reserve(self, count: int) -> int:
        first = len(self.calls)
        if first + count > _MAX_CALLS or not self.scope.reserve(count):
            self.refused += count
            msg = f"Tool call limit reached (at most {_MAX_CALLS} per script, subject to the turn's remaining budget)."
            raise RuntimeError(msg)
        self.calls.extend([("unresolved", "not started")] * count)
        return first

    async def _authorize(self, binding: PreparedAgentToolBinding) -> None:
        failing = self.scope.record.failing_tools.get(binding.function.name)
        if failing is not None and failing.failures >= MAX_CONSECUTIVE_TOOL_FAILURES:
            msg = "This tool has stopped running after repeated failures in this turn."
            raise PermissionError(msg)
        try:
            await authorize_prepared_tool_call(
                binding,
                expected_worker_target=self.target,
                # A rehydrated child can have no parent turn ID on its Matrix context.
                allow_team_member=running_child_id() is None,
            )
        except RuntimeError as exc:
            # A live authorization check can be unresolved rather than a known refusal (e.g. membership pending).
            msg = "Code Mode could not verify current tool authorization."
            raise PermissionError(msg) from exc

    async def _available(self, binding: PreparedAgentToolBinding) -> bool:
        try:
            await self._authorize(binding)
        except PermissionError:
            return False
        return True

    async def _invoke(self, index: int, toolkit: object, function: object, arguments: object) -> object:
        name = "unresolved"
        status = "failed"
        try:
            key = ToolKey(_name(toolkit), _name(function))
            if not isinstance(arguments, dict) or any(not isinstance(item, str) for item in arguments):
                msg = "Tool arguments must be a dict with string keys."
                raise RuntimeError(msg)
            if not _REJECTED_ARGUMENTS.isdisjoint(arguments):
                msg = "Code Mode tool calls cannot run in the background or save their result to a file."
                raise RuntimeError(msg)
            binding = await self.catalog.bind(key)
            name = f"{key.toolkit}.{key.function}"
            self.calls[index] = name, "not completed"

            async def authorize() -> None:
                await self._authorize(binding)

            events = execute_agent_tool_call(binding, uuid4().hex, arguments, authorize=authorize)
            failure = f"Tool {name} failed or rejected its arguments; check the tool's schema and availability."
            try:
                with (
                    code_mode_dispatch_scope(None),
                    recording_tool_call_summaries(),
                    structured_tool_result(),
                    tool_progress_reporter(lambda _text: None),
                ):
                    async with closing_async_stream(events):
                        async for event in events:
                            if isinstance(event, AgentToolCallStep) and event.kind == "completed":
                                if (
                                    event.structured is not None
                                    and event.structured.succeeded
                                    and _plain_data(result := client_tool_result(event.structured.value))
                                ):
                                    status = "ok"
                                    return result
                                failure = _reported_failure(event, failure)
                                break
            except PermissionError:
                raise
            except Exception:
                # Host exceptions may contain argument, credential, or result data.
                raise RuntimeError(failure) from None
            raise RuntimeError(failure)
        except (PermissionError, UnknownToolError):
            msg = "This tool is not available to Code Mode in this run."
            raise RuntimeError(msg) from None
        finally:
            self.calls[index] = name, status

    async def tool(self, /, *args: object, **kwargs: object) -> object:
        index = self._reserve(1)
        if len(args) == 1 and isinstance(args[0], str):
            toolkit, _, function = args[0].rpartition(".")
        elif len(args) == 2:
            toolkit, function = args
        else:
            self.calls[index] = "unresolved", "failed"
            msg = "Use tool(toolkit, function, **kwargs) or tool('toolkit.function', **kwargs)."
            raise RuntimeError(msg)
        return await self._invoke(index, toolkit, function, kwargs)

    async def batch(self, calls: object, max_concurrent: int = 8) -> list[dict[str, object]]:
        if not isinstance(calls, list):
            msg = "batch() requires a list of (toolkit, function, kwargs) triples."
            raise RuntimeError(msg)  # noqa: TRY004 - catchable script error
        slots = asyncio.Semaphore(_limit(max_concurrent, 8))
        first = self._reserve(len(calls))

        async def item(index: int, call: object) -> dict[str, object]:
            if not isinstance(call, (list, tuple)) or len(call) != 3:
                self.calls[index] = "unresolved", "failed"
                return {"ok": False, "error": "Expected a (toolkit, function, kwargs) triple."}
            async with slots:
                try:
                    return {"ok": True, "result": await self._invoke(index, *call)}
                except RuntimeError as exc:
                    return {"ok": False, "error": str(exc)}

        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(item(index, call)) for index, call in enumerate(calls, first)]
        return [task.result() for task in tasks]

    async def _list(self, query: str, toolkit: str | None, limit: int) -> list[dict[str, str]]:
        # Match text before doing live authorization, and stop as soon as enough visible results are found.
        rows = [
            _metadata(binding)
            for binding in self.catalog.bindings()
            if toolkit is None or binding.key.toolkit == toolkit
        ]
        visible = []
        for row in search_tool_metadata(rows, query, len(rows)) if query else rows:
            binding = await self.catalog.bind(ToolKey(row["toolkit"], row["function"]))
            if await self._available(binding):
                visible.append(row)
                if len(visible) == limit:
                    break
        return visible

    async def list_tools(self, limit: int = 100) -> list[dict[str, str]]:
        return await self._list("", None, _limit(limit, 100))

    async def search_tools(self, query: str, toolkit: str | None = None, limit: int = 20) -> list[dict[str, str]]:
        if not isinstance(query, str) or len(query) > 256:
            msg = "Expected a search query of at most 256 characters."
            raise RuntimeError(msg)
        return await self._list(query, None if toolkit is None else _name(toolkit), _limit(limit, 100))

    async def describe_tool(self, toolkit: str, function: str | None = None) -> object:
        toolkit = _name(toolkit)
        if function is not None:
            binding = await self.catalog.bind(ToolKey(toolkit, _name(function)))
            await self._authorize(binding)
            return _guest_definition(binding)
        return [
            _guest_definition(binding)
            for binding in self.catalog.bindings()
            if binding.key.toolkit == toolkit and await self._available(binding)
        ]

    def summary(self) -> str:
        counts = Counter(self.calls)
        entries = ", ".join(f"{name} {status} x{count}" for (name, status), count in counts.items())
        return (
            f"Tool calls: {len(self.calls) + self.refused} attempted, {self.refused} refused by the call limit"
            + (f" ({entries})" if entries else "")
            + "."
        )


async def _helper_reply(
    snapshot: monty.AsyncFunctionSnapshot,
    helper: Callable[..., Awaitable[object]],
) -> monty.ExternalResult:
    try:
        return {"return_value": await helper(*snapshot.args, **snapshot.kwargs)}
    except RuntimeError as exc:
        return {"exception": RuntimeError(str(exc))}
    except (PermissionError, UnknownToolError, TypeError):
        return {"exception": RuntimeError(f"Invalid arguments or unavailable tool for {snapshot.function_name}().")}


async def _drive(snapshot: monty.AsyncSnapshot, calls: _ScriptCalls) -> object:
    import pydantic_monty as monty  # noqa: PLC0415 - optional extra

    helpers = {
        "tool": calls.tool,
        "batch": calls.batch,
        "list_tools": calls.list_tools,
        "search_tools": calls.search_tools,
        "describe_tool": calls.describe_tool,
    }
    while not isinstance(snapshot, monty.MontyComplete):
        if isinstance(snapshot, monty.AsyncNameLookupSnapshot):
            snapshot = await snapshot.resume()  # Do not supply host values.
        elif not isinstance(snapshot, monty.AsyncFunctionSnapshot):
            msg = "Code Mode cannot handle this script suspension."
            raise RuntimeError(msg)  # noqa: TRY004 - unsupported worker state
        elif snapshot.is_os_function:
            snapshot = await snapshot.resume_not_handled()
        elif snapshot.object_id is not None or (helper := helpers.get(str(snapshot.function_name))) is None:
            snapshot = await snapshot.resume({"exception": NameError("Unknown Code Mode function.")})
        else:
            snapshot = await snapshot.resume(await _helper_reply(snapshot, helper))
    return snapshot.output


class CodeModeTools(Toolkit):
    """Compose the native agent's tools in a disposable, in-memory Monty interpreter."""

    offer_background_after = False
    offer_output_path = False
    allow_output_files = False

    def __init__(self) -> None:
        super().__init__(name="code_mode", tools=(self.code_mode,))

    @tool
    async def code_mode(self, code: str, timeout: StrictFloat | None = None) -> ToolOutcome:  # noqa: ASYNC109
        """Compose offered tools and process their results in sandboxed Python. Only prints and the final value are shown.

        Call tool(toolkit, function, **kwargs) or tool('toolkit.function', **kwargs). Failed calls raise RuntimeError.
        Discover callable tools with list_tools(limit=100), search_tools(query, toolkit=None, limit=20), and
        describe_tool(toolkit, function=None). The latter returns one schema for a function or a list for a toolkit.
        batch(calls, max_concurrent=8) runs a list of (toolkit, function, kwargs) triples concurrently, returning one
        {"ok": True, "result": ...} or {"ok": False, "error": ...} per item in input order. Failures don't undo other calls.
        No direct OS access, shell, or approval-gated tools. Timeout is in seconds (default 30, maximum 120).
        """
        if error := sandbox_input_error(code, timeout):
            return ToolOutcome(content=error.replace("Python Sandbox", "Code Mode"), is_error=True)
        if timeout is not None and timeout > 120:
            return ToolOutcome(content="Code Mode timeout must be at most 120 seconds.", is_error=True)
        scope = current_code_mode_run()
        if scope is None:
            return ToolOutcome(content=_UNAVAILABLE, is_error=True)
        try:
            import pydantic_monty as monty  # noqa: PLC0415 - optional extra

            binary_path = resolve_monty_binary()
        except (ImportError, FileNotFoundError):
            return ToolOutcome(
                content="Code Mode requires Monty. Install or reinstall `mindroom[code_mode]`.",
                is_error=True,
            )
        try:
            catalog, target = await _prepare(scope)
        except (ValueError, RuntimeError):
            return ToolOutcome(content=_UNAVAILABLE, is_error=True)
        calls = _ScriptCalls(scope, catalog, target)
        seconds = 30.0 if timeout is None else timeout
        error = ""
        value = None
        try:
            async with (
                asyncio.timeout(seconds),
                sandbox_slots(),
                monty.AsyncMonty(
                    binary_path=binary_path,
                    min_processes=0,
                    pre_warm=0,
                    max_processes=1,
                    max_checkouts_per_worker=1,
                    request_timeout=seconds + 1,
                    execution_clock="cpu" if sys.platform == "linux" else "wall",
                ) as pool,
                pool.checkout(
                    limits={
                        "max_memory": 64 * 1024**2,
                        "max_feed_duration_secs": seconds,
                        "max_turn_duration_secs": seconds,
                        "max_recursion_depth": 200,
                        "max_suspensions": 200,
                        "max_total_sleep_secs": 0.0,
                    },
                ) as session,
            ):
                value = await _drive(await session.feed_start(code, print_callback=calls.collect_print), calls)
        except (monty.MontySyntaxError, monty.MontyRuntimeError) as exc:
            detail = exc.exception()
            error = (
                _TIMEOUT
                if isinstance(detail, TimeoutError)
                else bounded_sandbox_text((type(detail).__name__, ": ", str(detail)), 2048)
            )
        except monty.MontyCrashedError as exc:
            error = _TIMEOUT if exc.timed_out else _WORKER_ERROR
        except TimeoutError:
            error = _TIMEOUT
        except (monty.MontyError, OSError, RuntimeError, ValueError):
            error = _WORKER_ERROR  # Do not expose subprocess/protocol details.
        summary = bounded_sandbox_text((calls.summary(),), 4096)
        final = (value,) if isinstance(value, str) else () if value is None else sandbox_repr_parts(value)
        body = bounded_sandbox_text(
            chain(
                (
                    f"{error}\n\n" if error else "",
                    calls.stdout.decode("utf-8", errors="ignore"),
                    "\nResult: " if value is not None else "",
                ),
                final,
            ),
            _MAX_OUTPUT_BYTES - len(summary.encode("utf-8")) - 2,
        )
        return ToolOutcome(
            content=f"{body}\n\n{summary}" if body else summary,
            is_error=bool(error),
            counts_as_tool_failure=error == _WORKER_ERROR,
        )
