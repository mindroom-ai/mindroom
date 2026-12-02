"""Run a Monty snippet against a native run's prepared tools, without exposing the host OS."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, NoReturn, cast
from uuid import uuid4

from pydantic import StrictBool  # noqa: TC002 - the tool's runtime schema uses this annotation.

from mindroom import monty_runtime
from mindroom.agent_cli.shell_contract import SHELL_FUNCTION
from mindroom.agent_loop.tools import MAX_CONSECUTIVE_TOOL_FAILURES
from mindroom.approval.tool_owners import authorize_prepared_tool_call
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.constants import DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES
from mindroom.custom_tools.job import is_job_function
from mindroom.delegation.state import is_delegate_toolkit_function
from mindroom.logging_config import get_logger
from mindroom.mcp.errors import MCPToolCallError
from mindroom.redaction import redact_sensitive_text
from mindroom.tool_system.agent_tool_calls import (
    AgentToolCallMedia,
    AgentToolCallStep,
    HeadlessToolAuthority,
    PreparedAgentToolCatalog,
    execute_agent_tool_call,
)
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.call_record import recording_tool_call_summaries, tool_call_summary
from mindroom.tool_system.context_bound_streams import closing_async_stream
from mindroom.tool_system.invocation import client_tool_result
from mindroom.tool_system.media_transport import MAX_MEDIA_BYTES, MAX_MEDIA_COUNT, MAX_TOTAL_MEDIA_BYTES
from mindroom.tool_system.progress import structured_tool_result, tool_progress_reporter
from mindroom.tool_system.runtime_context import (
    current_execution_identity,
    current_plugins,
    get_detached_requester_context,
    get_tool_runtime_context,
)
from mindroom.tool_system.tool_access import ToolKey, UnknownToolError, search_tool_metadata, tool_definition
from mindroom.tool_system.tool_function import OUTPUT_PATH_ARGUMENT, BoundToolRun, ToolOutcome
from mindroom.tool_system.tool_hooks import mask_given_secret_text

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator

    import pydantic_monty as monty

    from mindroom.agent_loop.tools import NestedToolHost
    from mindroom.llm.media import Audio, File, Image, Video
    from mindroom.tool_system.agent_tool_calls import PreparedAgentToolBinding
    from mindroom.tool_system.invocation import ToolCall, ToolNext
    from mindroom.tool_system.registry import ToolRegistry
    from mindroom.tool_system.tool_function import MediaKind, ToolFunction, ToolValue
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

    type _MediaItem = Image | Audio | Video | File
    type _MediaBundle = tuple[tuple[Image, ...], tuple[Audio, ...], tuple[Video, ...], tuple[File, ...]]

logger = get_logger(__name__)

_COMPUTE_TIMEOUT_SECONDS = 30.0
_MAX_CALLS = 64
_MAX_ERROR_BYTES = 2048
_MAX_NAME_CHARS = 128
_MAX_STATE_BYTES = 65_536
_MAX_STATE_DEPTH = 32
_STATE_EXPORT_FEED = f"""\
def __cm_export():
    import json as __cm_json
    try:
        __cm_val = state
    except:
        return b"{{}}"
    try:
        __cm_raw = __cm_json.dumps(__cm_val, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except:
        return "Code Mode state must be JSON-serializable with finite values."
    return (
        "Code Mode state exceeds maximum size of {_MAX_STATE_BYTES} bytes."
        if __cm_raw[{_MAX_STATE_BYTES}:{_MAX_STATE_BYTES + 1}]
        else __cm_raw
    )
__cm_export()
"""
_UNAVAILABLE = "Code Mode requires an authenticated native agent run with `code_mode` enabled."
_BLOCKED_TOOLKITS = {
    "dynamic_tools",
    "filesystem",
    "python_sandbox",  # Both Monty toolkits share a semaphore; the guest already holds a slot.
    "shell",
    "workflow_peers",  # Native workflow waits can yield the agent's workflow slot.
}
_BLOCKED_FUNCTIONS = {
    ("daytona", "daytona_run"),
    ("desktop", "run_desktop_shell"),
    ("e2b", "e2b_run"),
    ("egress_credentials", "request_secret"),
    ("scheduler", "run_scheduled_call"),
    ("temporary_secrets", "request_temporary_secret"),
}
_REJECTED_ARGUMENTS = {"background_after", OUTPUT_PATH_ARGUMENT}


class _StateError(Exception):
    """Invalid or oversized guest state; never counts as a host tool failure."""


def _state_error(message: str) -> NoReturn:
    raise _StateError(message)


def code_mode_callable(function: ToolFunction, *, tools: ToolRegistry) -> bool:
    """Return whether the function can be offered to the Monty guest catalog."""
    toolkit = function.registered_toolkit
    return not (
        function.gate is not None
        or is_job_function(function)
        or function.controls_run
        or function.requires_native_run
        or is_delegate_toolkit_function(function)
        or function.name in {"call_tool", SHELL_FUNCTION}
        or toolkit in _BLOCKED_TOOLKITS
        or (toolkit, function.name) in _BLOCKED_FUNCTIONS
        or (toolkit is not None and (metadata := tools.get(toolkit)) is not None and metadata.executes_code)
    )


def _state_children(current: object) -> Iterator[object] | None:
    if type(current) is dict:
        if any(type(key) is not str for key in current):
            _state_error("Code Mode state dictionary keys must be strings.")
        return iter(current.values())
    return iter(current) if type(current) is list else None


def _validate_json_state(value: object) -> dict[str, object]:
    """Validate that a host-decoded state value is a bounded, finite JSON object."""
    if type(value) is not dict:
        _state_error("Code Mode state must be a JSON object (dict).")
    stack: list[tuple[object, int]] = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if (children := _state_children(current)) is not None:
            if depth >= _MAX_STATE_DEPTH:
                _state_error(f"Code Mode state exceeds maximum nesting depth of {_MAX_STATE_DEPTH}.")
            stack.extend((item, depth + 1) for item in children)
        elif not (type(current) in (str, int, bool, type(None)) or (type(current) is float and math.isfinite(current))):
            _state_error("Code Mode state must contain only finite JSON values.")
    return cast("dict[str, object]", value)


def _decode_state(raw_state: object) -> dict[str, object]:
    if isinstance(raw_state, str):
        _state_error(raw_state)
    if not isinstance(raw_state, bytes):
        _state_error("Code Mode state payload is invalid.")
    if len(raw_state) > _MAX_STATE_BYTES:
        _state_error(f"Code Mode state exceeds maximum size of {_MAX_STATE_BYTES} bytes.")
    try:
        parsed = json.loads(raw_state.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        msg = "Code Mode state must be valid UTF-8 JSON."
        raise _StateError(msg) from exc
    return _validate_json_state(parsed)


def _compact_json(value: object, *, sort_keys: bool = False) -> bytes:
    return json.dumps(value, allow_nan=False, sort_keys=sort_keys, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True, slots=True)
class _MediaEntry:
    order: tuple[int, int]
    kind: MediaKind
    item: _MediaItem
    size: int
    fingerprint: tuple[object, ...]


class _MediaCollector:
    """Per-script bounded collector for tool media, keeping the newest unique items."""

    def __init__(self) -> None:
        self._entries: dict[tuple[object, ...], _MediaEntry] = {}
        self.omitted = 0

    def record(self, call_index: int, media: ToolValue | None) -> None:
        if media is None:
            return
        changed = False
        for item_index, (kind, item) in enumerate(media.media()):
            if (entry := self._entry((call_index, item_index), kind, item)) is None:
                self.omitted += 1
                continue
            existing = self._entries.get(entry.fingerprint)
            if existing is None or entry.order > existing.order:
                self._entries[entry.fingerprint] = entry
                changed = True
        if changed:
            self._compact()

    @staticmethod
    def _entry(order: tuple[int, int], kind: MediaKind, item: _MediaItem) -> _MediaEntry | None:
        if (content := item.content) is not None:
            raw = content if isinstance(content, bytes) else content.encode("utf-8")
            if (size := len(raw)) > MAX_MEDIA_BYTES:
                return None
            return _MediaEntry(order, kind, item, size, (kind, item.mime_type, size, hashlib.sha256(raw).digest()))
        for source in ("url", "filepath", "id"):
            if (ref := getattr(item, source)) is not None:
                return _MediaEntry(order, kind, item, 0, (kind, item.mime_type, source, ref))
        return None  # pragma: no cover - every media item carries an id

    def _compact(self) -> None:
        kept: dict[tuple[object, ...], _MediaEntry] = {}
        total_bytes = 0
        for entry in sorted(self._entries.values(), key=lambda item: item.order, reverse=True):
            if len(kept) < MAX_MEDIA_COUNT and total_bytes + entry.size <= MAX_TOTAL_MEDIA_BYTES:
                kept[entry.fingerprint] = entry
                total_bytes += entry.size
            else:
                self.omitted += 1
        self._entries = kept

    def ordered(self) -> _MediaBundle:
        buckets: dict[MediaKind, list[_MediaItem]] = {"image": [], "audio": [], "video": [], "file": []}
        for entry in sorted(self._entries.values(), key=lambda item: item.order):
            buckets[entry.kind].append(entry.item)
        return (
            tuple(cast("list[Image]", buckets["image"])),
            tuple(cast("list[Audio]", buckets["audio"])),
            tuple(cast("list[Video]", buckets["video"])),
            tuple(cast("list[File]", buckets["file"])),
        )

    def summary_suffix(self) -> str:
        if not self._entries and not self.omitted:
            return ""
        counts = Counter(entry.kind for entry in self._entries.values())
        parts = [f"{n} {k}{'s' if n != 1 else ''}" for k in ("image", "audio", "video", "file") if (n := counts[k])]
        omitted = f" ({self.omitted} omitted due to limits)" if self.omitted else ""
        return f" Media attached: {', '.join(parts) if parts else 'none'}{omitted}."


@dataclass(slots=True)
class _CodeModeSession:
    host: NestedToolHost
    prepared: tuple[PreparedAgentToolCatalog, ResolvedWorkerTarget] | None = None
    prepare_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    state: dict[str, object] = field(default_factory=dict)
    state_epoch: int = 0
    state_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def bind(self, call: ToolCall, call_next: ToolNext) -> object:
        with _session_scope(self):
            return await call_next(call.arguments)

    async def prepare(self) -> tuple[PreparedAgentToolCatalog, ResolvedWorkerTarget]:
        """Capture authority after the native middleware has bound the actual team member, if any."""
        async with self.prepare_lock:
            if self.prepared is not None:
                return self.prepared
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
                authority = replace(authority, tool_calls_shown=False)
            catalog = PreparedAgentToolCatalog(
                run=self.host.run,
                authority=authority,
                store=None,
                middleware=self.host.middleware,
                max_tool_calls_per_turn=None,  # The host shares the native budget with scripts.
                enclosing_tool="code_mode",
                allow_team_member=True,
            )
            registry = current_plugins(catalog.config, catalog.runtime_paths).tools
            await catalog.prepare(self.host.toolkits, include=partial(code_mode_callable, tools=registry))
            self.prepared = catalog, catalog.worker_target()
            return self.prepared

    async def snapshot_state(self, *, reset: bool) -> tuple[dict[str, object], int]:
        async with self.state_lock:
            return ({} if reset else self.state), self.state_epoch

    async def commit_state(
        self,
        base: dict[str, object],
        updated: dict[str, object],
        epoch: int,
        *,
        reset: bool,
    ) -> None:
        if reset:
            async with self.state_lock:
                if self.state_epoch != epoch:
                    return
                self.state = updated
                self.state_epoch += 1
            return
        changed = {
            k: v
            for k, v in updated.items()
            if k not in base or _compact_json(base[k], sort_keys=True) != _compact_json(v, sort_keys=True)
        }
        removed = base.keys() - updated.keys()
        if not changed and not removed:
            return
        async with self.state_lock:
            if self.state_epoch != epoch:
                return
            merged = {k: v for k, v in self.state.items() if k not in removed} | changed
            if len(_compact_json(merged)) > _MAX_STATE_BYTES:
                _state_error(f"Code Mode state exceeds maximum size of {_MAX_STATE_BYTES} bytes.")
            self.state = merged

    async def close(self) -> None:
        self.state = {}
        if self.prepared is not None:
            await run_coroutine_until_complete(self.prepared[0].close())


_SESSION: ContextVar[_CodeModeSession | None] = ContextVar("code_mode_session", default=None)


@contextmanager
def _session_scope(session: _CodeModeSession | None) -> Iterator[None]:
    token = _SESSION.set(session)
    try:
        yield
    finally:
        _SESSION.reset(token)


def _bind_code_mode_run(host: NestedToolHost) -> BoundToolRun:
    session = _CodeModeSession(host)
    return BoundToolRun(middleware=session.bind, close=session.close)


def _name(value: object) -> str:
    if not isinstance(value, str) or not 1 <= len(value) <= _MAX_NAME_CHARS:
        msg = f"Expected a non-empty toolkit or function name (at most {_MAX_NAME_CHARS} characters)."
        raise RuntimeError(msg)
    return value


def _limit(value: object, maximum: int) -> int:
    if type(value) is not int or not 1 <= value <= maximum:
        msg = f"Expected an integer between 1 and {maximum}."
        raise RuntimeError(msg)
    return value


def _tool_arguments(arguments: object) -> dict[str, object]:
    if not isinstance(arguments, dict) or any(not isinstance(item, str) for item in arguments):
        msg = "Tool arguments must be a dict with string keys."
        raise RuntimeError(msg)
    if not _REJECTED_ARGUMENTS.isdisjoint(arguments):
        msg = "Code Mode tool calls cannot run in the background or save their result to a file."
        raise RuntimeError(msg)
    return arguments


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


def _guest_parameters(binding: PreparedAgentToolBinding) -> dict[str, object]:
    parameters = dict(binding.function.parameters)
    if isinstance(properties := parameters.get("properties"), Mapping):
        parameters["properties"] = {name: prop for name, prop in properties.items() if name not in _REJECTED_ARGUMENTS}
    if isinstance(required := parameters.get("required"), list):
        parameters["required"] = [name for name in required if name not in _REJECTED_ARGUMENTS]
    return parameters


def _guest_definition(binding: PreparedAgentToolBinding, *, include_instructions: bool) -> dict[str, object]:
    function = binding.function
    definition = replace(function.definition(), parameters=_guest_parameters(binding))
    result = {"toolkit": binding.key.toolkit, **tool_definition(definition)}
    if include_instructions and binding.instructions:
        result["instructions"] = list(binding.instructions)
    if function.output_schema is not None:
        result["output_schema"] = function.output_schema
    if function.returns is not None:
        result["returns"] = function.returns
    return result


async def _guest_failure(event: AgentToolCallStep, catalog: PreparedAgentToolCatalog) -> str | None:
    outcome = event.structured
    error = outcome.error if outcome is not None else None
    if isinstance(error, MCPToolCallError):
        text, limit = str(error), 2000  # Leave room for the input schema MCP may append.
    elif error is None and event.call.is_error and event.call.result:
        # Mask before truncation, including when the reported call only holds a preview.
        text, limit = (outcome.failure_text if outcome is not None else event.call.result), 500
    else:
        return None  # Arbitrary host exceptions are not guest-visible.
    masked = await mask_given_secret_text(text, catalog.effective_execution_identity, catalog.runtime_paths)
    return redact_sensitive_text(masked, max_length=limit)


class _ScriptCalls:
    """One script's host helpers. Only call names and statuses reach the automatic summary."""

    def __init__(self, host: NestedToolHost, catalog: PreparedAgentToolCatalog, target: ResolvedWorkerTarget) -> None:
        self.host = host
        self.catalog = catalog
        self.target = target
        # Function names are unique in the run even when toolkits share a registered discovery namespace.
        self.hidden_functions = frozenset(
            function.name for toolkit in host.toolkits if not toolkit.model_visible for function in toolkit.functions
        )
        self.calls: list[tuple[str, str]] = []
        self.refused = 0
        self.stdout = bytearray()
        self.stdout_truncated = False
        self._media = _MediaCollector()

    def collect_print(self, _stream: str, text: str) -> None:
        """Keep a bounded stdout prefix without aborting the script at the output limit."""
        if self.stdout_truncated:
            return
        remaining = DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES - len(self.stdout)
        encoded = text[: remaining + 1].encode("utf-8", errors="replace")
        self.stdout.extend(encoded[:remaining])
        self.stdout_truncated = len(encoded) > remaining

    def _reserve(self, count: int) -> int:
        first = len(self.calls)
        if first + count > _MAX_CALLS or not self.host.reserve_calls(count):
            self.refused += count
            msg = f"Tool call limit reached (at most {_MAX_CALLS} per script, subject to the turn's remaining budget)."
            raise RuntimeError(msg)
        self.calls.extend([("unresolved", "not started")] * count)
        return first

    async def _authorize(self, binding: PreparedAgentToolBinding, *, invoking: bool = False) -> None:
        name = binding.function.name
        failing = self.host.failing_tools.get(name)
        if failing is not None and failing.failures >= MAX_CONSECUTIVE_TOOL_FAILURES:
            if invoking:
                self.host.record_refusal(name)
            msg = "This tool has stopped running after repeated failures in this turn."
            raise PermissionError(msg)
        try:
            await authorize_prepared_tool_call(binding, expected_worker_target=self.target)
        except RuntimeError as exc:
            # A live authorization check can be unresolved rather than a known refusal (e.g. membership pending).
            logger.warning(
                "code_mode_host_error",
                stage="authorize",
                run_id=self.host.run.run_id,
                error_type=type(exc).__name__,
            )
            msg = "Code Mode could not verify current tool authorization."
            raise PermissionError(msg) from exc

    async def _available(self, binding: PreparedAgentToolBinding) -> bool:
        try:
            await self._authorize(binding)
        except PermissionError:
            return False
        return True

    async def _available_bindings(self, toolkit: str) -> list[PreparedAgentToolBinding]:
        return [
            binding
            for binding in self.catalog.bindings()
            if binding.key.toolkit == toolkit and await self._available(binding)
        ]

    async def script_error(self, exc: monty_runtime.MontyExecutionError) -> str:
        """Fit the traceback and hint without revealing unavailable toolkits."""
        if exc.worker_failed or not (
            match := re.search(r"(?m)^NameError: name '([A-Za-z_][A-Za-z0-9_]*)' is not defined\.?$", str(exc))
        ):
            return exc.bounded_message(_MAX_ERROR_BYTES)
        symbol = match[1]
        if len(symbol) <= _MAX_NAME_CHARS and await self._available_bindings(symbol):
            hint = (
                f"Hint: {symbol!r} is a toolkit, not a Python object. "
                f"Call tool('{symbol}.<function>', **kwargs) or describe_tool({symbol!r})."
            )
        else:
            hint = (
                "Hint: each code_mode call runs in a fresh namespace (local variables and imports do not persist). "
                "Store values to reuse across calls in state['key']."
            )
        return f"{exc.bounded_message(_MAX_ERROR_BYTES - len(hint.encode('utf-8')) - 1)}\n{hint}"

    async def _finish_step(
        self,
        index: int,
        binding: PreparedAgentToolBinding,
        event: AgentToolCallStep,
        media: ToolValue | None,
    ) -> tuple[object, str | None]:
        name = f"{binding.key.toolkit}.{binding.key.function}"
        outcome = event.structured
        if outcome is not None:
            failed = not outcome.succeeded
            counts = event.counts_as_tool_failure
            self.host.record_outcome(
                binding.function.name,
                is_error=failed,
                counts_as_tool_failure=counts,
                error=tool_call_summary(failed=True) if failed and counts else None,
            )
            if not failed:
                if _plain_data(result := client_tool_result(outcome.value, structured=True)):
                    self._media.record(index, media)
                    self.calls[index] = name, "ok"
                    return result, None
                return None, f"Tool {name} returned data Code Mode cannot use. Call it directly instead."
        return None, await _guest_failure(event, self.catalog) or ""

    async def _invoke(self, index: int, toolkit: object, function: object, arguments: object) -> object:
        self.calls[index] = "invalid", "failed"
        key = ToolKey(_name(toolkit), _name(function))
        kwargs = _tool_arguments(arguments)
        name = f"{key.toolkit}.{key.function}"
        failure = f"Tool {name} failed or rejected its arguments; check the tool's schema and availability."
        try:
            binding = await self.catalog.bind(key)
            self.calls[index] = name, "failed"
            authorize = partial(self._authorize, binding, invoking=True)
            events = execute_agent_tool_call(
                binding,
                uuid4().hex,
                kwargs,
                authorize=authorize,
                validation_parameters=_guest_parameters(binding),
            )
            pending_media: ToolValue | None = None
            with (
                _session_scope(None),
                recording_tool_call_summaries("Code Mode"),
                structured_tool_result(),
                tool_progress_reporter(lambda _text: None),
            ):
                async with closing_async_stream(events):
                    async for event in events:
                        if isinstance(event, AgentToolCallMedia):
                            pending_media = event.media
                        elif isinstance(event, AgentToolCallStep) and event.kind == "completed":
                            result, err = await self._finish_step(index, binding, event, pending_media)
                            if err is None:
                                return result
                            failure = err or failure
                            break
        except (PermissionError, UnknownToolError):
            self.calls[index] = "unavailable", "failed"
            # Unknown and refused calls must expose the same live-authorized surface.
            if available := sorted(binding.key.function for binding in await self._available_bindings(key.toolkit)):
                failure = f"This tool is not available to Code Mode in this run; available functions in {key.toolkit!r}: {', '.join(available)}."
            else:
                failure = (
                    "This tool is not available to Code Mode in this run. "
                    "Use list_tools() or search_tools(query) to see available tools."
                )
        except Exception as exc:
            # Host exceptions may contain credentials or guest payloads.
            logger.warning(
                "code_mode_host_error",
                stage="invoke",
                run_id=self.host.run.run_id,
                error_type=type(exc).__name__,
            )
            raise RuntimeError(failure) from None
        raise RuntimeError(failure)

    async def tool(self, /, *args: object, **kwargs: object) -> object:
        index = self._reserve(1)
        if len(args) == 1 and isinstance(args[0], str) and "." in args[0]:
            toolkit, _, function = args[0].rpartition(".")
        elif len(args) == 2:
            toolkit, function = args
        else:
            self.calls[index] = "invalid", "failed"
            msg = "Use tool(toolkit, function, **kwargs) or tool('toolkit.function', **kwargs)."
            raise RuntimeError(msg)
        return await self._invoke(index, toolkit, function, kwargs)

    async def batch(self, calls: object, max_concurrent: int = 8) -> list[dict[str, object]]:
        if not isinstance(calls, list):
            msg = "batch() requires a list of (toolkit, function, kwargs) triples."
            raise RuntimeError(msg)  # noqa: TRY004 - catchable script error
        if type(max_concurrent) is not int or max_concurrent < 1:
            msg = "Expected max_concurrent to be a positive integer (clamped to 8)."
            raise RuntimeError(msg)
        slots = asyncio.Semaphore(min(max_concurrent, 8))
        first = self._reserve(len(calls))

        async def item(index: int, call: object) -> dict[str, object]:
            if not isinstance(call, (list, tuple)) or len(call) != 3:
                self.calls[index] = "invalid", "failed"
                return {"ok": False, "error": "Expected a (toolkit, function, kwargs) triple."}
            async with slots:
                try:
                    return {"ok": True, "result": await self._invoke(index, *call)}
                except RuntimeError as exc:
                    return {"ok": False, "error": str(exc)}

        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(item(index, call)) for index, call in enumerate(calls, first)]
        return [task.result() for task in tasks]

    async def list_tools(self, limit: int = 100, offset: int = 0) -> list[dict[str, object]]:
        if type(offset) is not int or offset < 0:
            msg = "Expected a non-negative integer offset."
            raise RuntimeError(msg)
        return await self._search_tools("", None, _limit(limit, 100), offset=offset)

    async def search_tools(
        self,
        query: str = "",
        toolkit: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, object]]:
        if not isinstance(query, str) or len(query) > 256:
            msg = "Expected a search query of at most 256 characters."
            raise RuntimeError(msg)
        toolkit = None if toolkit is None else _name(toolkit)
        return await self._search_tools(query, toolkit, _limit(limit, 100))

    async def _search_tools(
        self,
        query: str,
        toolkit: str | None,
        limit: int,
        *,
        offset: int = 0,
    ) -> list[dict[str, object]]:
        # Match text before doing live authorization, and stop as soon as enough visible results are found.
        rows = [row for row in self.catalog.metadata() if toolkit is None or row["toolkit"] == toolkit]
        if offset >= len(rows):
            return []
        visible = []
        for row in search_tool_metadata(rows, query, len(rows)):
            binding = await self.catalog.bind(ToolKey(str(row["toolkit"]), str(row["function"])))
            if await self._available(binding):
                if offset:
                    offset -= 1
                    continue
                visible.append(row)
                if len(visible) == limit:
                    break
        return visible

    async def describe_tool(self, toolkit: str, function: str | None = None) -> object:
        if function is None and isinstance(toolkit, str) and "." in toolkit:
            toolkit, _, function = toolkit.rpartition(".")
        toolkit = _name(toolkit)
        if function is not None:
            binding = await self.catalog.bind(ToolKey(toolkit, _name(function)))
            await self._authorize(binding)
            return _guest_definition(binding, include_instructions=binding.function.name in self.hidden_functions)
        definitions = []
        emitted_instructions = False
        for binding in await self._available_bindings(toolkit):
            include_instructions = not emitted_instructions and binding.function.name in self.hidden_functions
            definition = _guest_definition(binding, include_instructions=include_instructions)
            emitted_instructions |= "instructions" in definition
            definitions.append(definition)
        return definitions

    def media(self) -> _MediaBundle:
        return self._media.ordered()

    def summary(self, *, include_media: bool = True) -> str:
        counts = Counter(self.calls)
        entries = ", ".join(f"{name} {status} x{count}" for (name, status), count in counts.items())
        return (
            f"Tool calls: {len(self.calls) + self.refused} attempted, {self.refused} refused by the call limit"
            + (f" ({entries})" if entries else "")
            + "."
            + (self._media.summary_suffix() if include_media else "")
        )


def _discard_print(_stream: str, _text: str) -> None:
    pass


async def _drive(snapshot: monty.AsyncSnapshot, calls: _ScriptCalls | None = None) -> object:
    helpers: dict[str, Callable[..., Awaitable[object]]] = (
        {}
        if calls is None
        else {
            "tool": calls.tool,
            "batch": calls.batch,
            "list_tools": calls.list_tools,
            "search_tools": calls.search_tools,
            "describe_tool": calls.describe_tool,
        }
    )

    async def reply(request: monty.AsyncFunctionSnapshot) -> monty.ExternalResult:
        helper_name = str(request.function_name)
        if calls is None or request.object_id is not None:
            return {"exception": NameError("Unknown Code Mode function.")}
        if (helper := helpers.get(helper_name)) is None:
            if helper_name == "call_tool":
                hint = "Inside Code Mode use tool('toolkit.function', **kwargs), not call_tool."
            elif helper_name == "__import__":
                hint = "Use normal 'import <module>' syntax (e.g. 'import json'), not '__import__'."
            else:
                hint = f"Available helpers: {', '.join(helpers)}."
            return {"exception": NameError(f"Unknown Code Mode function {helper_name!r}. {hint}")}
        try:
            return {"return_value": await helper(*request.args, **request.kwargs)}
        except RuntimeError as exc:
            return {"exception": RuntimeError(str(exc))}
        except (PermissionError, UnknownToolError, TypeError):
            return {"exception": RuntimeError(f"Invalid arguments or unavailable tool for {helper_name}().")}
        except Exception as exc:
            # The dispatch check above admits only the fixed host helper names into the log.
            logger.warning(
                "code_mode_host_error",
                stage="reply",
                run_id=calls.host.run.run_id,
                helper=helper_name,
                error_type=type(exc).__name__,
            )
            return {"exception": RuntimeError(f"Code Mode helper {helper_name}() failed.")}

    unsupported = monty_runtime.MontyExecutionError("Code Mode cannot handle this script suspension.")
    return await monty_runtime.drive_monty(snapshot, reply, unsupported=unsupported)


class CodeModeTools(Toolkit):
    """Compose the native agent's tools in a disposable, in-memory Monty interpreter."""

    name = "code_mode"
    offer_background_after = False
    offer_output_path = False
    allow_output_files = False

    def offered_function(self, function: ToolFunction) -> ToolFunction:
        """Bind this tool only for native runs."""
        return replace(function, bind_run=_bind_code_mode_run)

    @tool
    async def code_mode(self, code: str, reset_state: StrictBool = False) -> ToolOutcome:
        """Use sandboxed Python for pagination, parallel calls, or filtering large tool results. Only prints and the final value are shown.

        Each call runs in a fresh namespace; local variables and imports do not persist. Save reusable values in
        the JSON-serializable `state` dict (up to 64 KiB). It persists within this turn, resets when the turn finishes
        or pauses for approval, and is never written to disk/storage. Pass reset_state=True to clear it.
        Toolkits are not Python objects. Call tool(toolkit, function, **kwargs) or tool('toolkit.function', **kwargs).
        For <toolkit>(action=...) tools, repeat the toolkit as function. Failed calls raise RuntimeError.
        Tools may return dicts, lists, or JSON strings; json.loads(...) requires import json.
        Discover tools with list_tools(limit=100, offset=0), search_tools(query="", toolkit=None, limit=20)
        (rows: toolkit, function, description), and describe_tool(toolkit, function=None) (one schema or a toolkit's list).
        batch(calls, max_concurrent=8) runs (toolkit, function, kwargs) triples concurrently, clamping max_concurrent to 8.
        It returns {"ok": True, "result": ...} or {"ok": False, "error": ...} per item in input order without undoing other calls.
        Media from inner tools (images, audio, video, files; up to 8 items / 20 MiB) attaches natively to the result.
        No direct OS access, shell, or approval-gated tools.
        """
        if error := monty_runtime.sandbox_input_error(code, None, label="Code Mode"):
            return ToolOutcome(content=error, is_error=True)
        code_session = _SESSION.get()
        if code_session is None:
            return ToolOutcome(content=_UNAVAILABLE, is_error=True)
        try:
            catalog, target = await code_session.prepare()
        except (TypeError, ValueError, RuntimeError) as exc:
            logger.warning(
                "code_mode_host_error",
                stage="prepare",
                run_id=code_session.host.run.run_id,
                error_type=type(exc).__name__,
            )
            return ToolOutcome(content=_UNAVAILABLE, is_error=True)
        base_state, base_epoch = await code_session.snapshot_state(reset=reset_state)
        calls = _ScriptCalls(code_session.host, catalog, target)
        error, value, worker_failed, raw_state, completed_script = "", None, False, None, False
        try:
            async with monty_runtime.monty_checkout(
                "Code Mode",
                _COMPUTE_TIMEOUT_SECONDS,
                64 * 1024**2,
                wall_timeout=None,
            ) as session:
                value = await _drive(
                    await session.feed_start(
                        code,
                        inputs={"state": base_state},
                        print_callback=calls.collect_print,
                    ),
                    calls,
                )
                completed_script = True
                raw_state = await _drive(await session.feed_start(_STATE_EXPORT_FEED, print_callback=_discard_print))
        except (ImportError, FileNotFoundError):
            return ToolOutcome(
                content="Code Mode requires Monty. Install or reinstall `mindroom[code_mode]`.",
                is_error=True,
            )
        except monty_runtime.MontyExecutionError as exc:
            error, worker_failed = await calls.script_error(exc), exc.worker_failed
        if not error and completed_script:
            try:
                await code_session.commit_state(base_state, _decode_state(raw_state), base_epoch, reset=reset_state)
            except _StateError as exc:
                error = monty_runtime.bounded_sandbox_text((str(exc),), _MAX_ERROR_BYTES)
        include_media = not worker_failed
        images, audios, videos, files = calls.media() if include_media else ((), (), (), ())
        summary = monty_runtime.bounded_sandbox_text((calls.summary(include_media=include_media),), 4096)
        budget = DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES - len(summary.encode("utf-8")) - 2
        if error:
            budget -= len(error.encode("utf-8")) + 2
        body = monty_runtime.format_sandbox_output(
            calls.stdout.decode("utf-8", errors="ignore"),
            value,
            budget,
            stdout_truncated=calls.stdout_truncated,
            label_result=True,
        )
        return ToolOutcome(
            content="\n\n".join(part for part in (error, body, summary) if part),
            is_error=bool(error),
            counts_as_tool_failure=worker_failed,
            images=images,
            audios=audios,
            videos=videos,
            files=files,
        )
