"""Run a Monty snippet against a native run's prepared tools, without exposing the host OS."""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, cast
from uuid import uuid4

from pydantic import StrictBool
from pydantic import ValidationError as PydanticValidationError

from mindroom import monty_runtime
from mindroom.agent_cli.shell_contract import SHELL_FUNCTION
from mindroom.agent_loop.tools import MAX_CONSECUTIVE_TOOL_FAILURES
from mindroom.approval.tool_owners import authorize_prepared_tool_call
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.config.tool_aliases import canonical_tool_name
from mindroom.constants import DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES
from mindroom.desktop.client import DesktopRequestError
from mindroom.logging_config import get_logger
from mindroom.mcp.errors import MCPToolCallError
from mindroom.nested_callability import inline_nested_callable
from mindroom.redaction import redact_sensitive_text
from mindroom.tool_system.agent_tool_calls import (
    AgentToolCallMedia,
    AgentToolCallStep,
    PreparedAgentToolCatalog,
    execute_agent_tool_call,
)
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.call_record import (
    MEMORY_WRITE_ACTIONS,
    is_memory_write,
    record_memory_write_proposal,
    recording_tool_call_summaries,
    tool_call_summary,
)
from mindroom.tool_system.context_bound_streams import closing_async_stream
from mindroom.tool_system.context_scope import get_detached_requester_context, get_tool_runtime_context
from mindroom.tool_system.invocation import client_tool_result
from mindroom.tool_system.media_transport import MAX_MEDIA_BYTES, MAX_MEDIA_COUNT, MAX_TOTAL_MEDIA_BYTES
from mindroom.tool_system.progress import structured_tool_result, tool_progress_reporter
from mindroom.tool_system.runtime_context import DetachedToolRuntime, current_execution_identity, current_plugins
from mindroom.tool_system.tool_access import (
    InvalidToolArgumentsError,
    ToolKey,
    UnknownToolError,
    search_tool_metadata,
    tool_definition,
    validate_tool_arguments,
)
from mindroom.tool_system.tool_function import OUTPUT_PATH_ARGUMENT, BoundToolRun, ToolOutcome
from mindroom.tool_system.tool_hooks import mask_given_secret_text

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Iterator, Sequence

    import pydantic_monty as monty

    from mindroom.agent_loop.tools import NestedToolHost
    from mindroom.llm.media import Audio, File, Image, Video
    from mindroom.llm.provider import MediaKind
    from mindroom.tool_system.agent_tool_calls import PreparedAgentToolBinding
    from mindroom.tool_system.invocation import ToolCall, ToolNext
    from mindroom.tool_system.registry import ToolRegistry
    from mindroom.tool_system.tool_function import ToolFunction, ToolValue
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

    type _MediaItem = Image | Audio | Video | File
    type _MediaBundle = tuple[tuple[Image, ...], tuple[Audio, ...], tuple[Video, ...], tuple[File, ...]]

__all__ = ["CodeModeTools", "code_mode_callable"]

logger = get_logger(__name__)

_COMPUTE_TIMEOUT_SECONDS = 30.0
_MAX_CALLS = 64
_MEMORY_TOOL = ToolKey("memory", "memory")
_MAX_ERROR_BYTES = 2048
_MAX_NAME_CHARS = 128
_MAX_SNAPSHOT_BYTES = 2 * 1024 * 1024
_UNAVAILABLE = "Code Mode requires an authenticated native agent run with `code_mode` enabled."
_BLOCKED_TOOLKITS = {
    "dynamic_tools",
    "python_sandbox",  # Both Monty toolkits share a semaphore; the guest already holds a slot.
    "shell",
    "workflow_peers",  # Native workflow waits can yield the agent's workflow slot.
}
_BLOCKED_FUNCTIONS = {
    ("boxd", "boxd_run"),
    ("daytona", "daytona_run"),
    ("desktop", "run_desktop_shell"),
    ("e2b", "e2b_run"),
    ("egress_credentials", "request_secret"),
    ("scheduler", "run_scheduled_call"),
    ("temporary_secrets", "request_temporary_secret"),
}
_REJECTED_ARGUMENTS = {"background_after", OUTPUT_PATH_ARGUMENT}
_TOOL_UNAVAILABLE = "This tool is not available to Code Mode in this run. Use list_tools() or search_tools(query) to see available tools."


def code_mode_callable(function: ToolFunction, *, tools: ToolRegistry) -> bool:
    """Return whether the function can be offered to the Monty guest catalog."""
    toolkit = function.registered_toolkit
    return inline_nested_callable(function) and not (
        function.name in {"call_tool", SHELL_FUNCTION}
        or toolkit in _BLOCKED_TOOLKITS
        or (toolkit, function.name) in _BLOCKED_FUNCTIONS
        or (toolkit is not None and (metadata := tools.get(toolkit)) is not None and metadata.executes_code)
    )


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
    # Only opaque dumps produced within this bound run can be restored.
    snapshot: bytes | None = field(default=None, repr=False)
    cell_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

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
                authority = DetachedToolRuntime(detached, identity)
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

    async def close(self) -> None:
        self.snapshot = None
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


def _toolkit_name(value: object) -> str:
    return canonical_tool_name(_name(value))


def _selector(parts: Sequence[object]) -> ToolKey | str:
    if len(parts) == 1 and isinstance(selector := parts[0], str):
        toolkit, dot, function = selector.rpartition(".")
        return ToolKey(_toolkit_name(toolkit), _name(function)) if dot else _name(selector)
    if len(parts) == 2:
        return ToolKey(_toolkit_name(parts[0]), _name(parts[1]))
    msg = "Expected a function name or toolkit and function."
    raise RuntimeError(msg)


def _limit(value: object, maximum: int) -> int:
    if type(value) is not int or value < 1:
        msg = f"Expected limit to be a positive integer (clamped to {maximum})."
        raise RuntimeError(msg)
    return min(value, maximum)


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


_NAMED_SUBSCHEMAS = {"properties", "$defs", "definitions", "patternProperties", "dependentSchemas"}
_SCHEMA_COMPOSITION = {"allOf", "anyOf", "oneOf", "not", "if", "then", "else"}
_UNEVALUATED = {"unevaluatedItems", "unevaluatedProperties"}
_SCHEMA_CHILDREN = (
    _SCHEMA_COMPOSITION
    | _UNEVALUATED
    | {"additionalItems", "additionalProperties", "contains", "contentSchema", "items", "prefixItems", "propertyNames"}
)
_NO_NULLABLE_HOIST = _SCHEMA_COMPOSITION | _UNEVALUATED | {"enum", "const", "definitions"}
_COUPLED_SCHEMA_KEYS = (
    {"additionalProperties", "patternProperties", "properties"},
    {"contains", "minContains", "maxContains"},
    {"items", "prefixItems"},
)


def _compact_schema(schema: object) -> object:
    """Compact schemas for display without touching literal instance data or named schema keys."""
    if isinstance(schema, list):
        return [_compact_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    compact = {}
    for key, value in schema.items():
        if key == "title":
            continue
        if key in _NAMED_SUBSCHEMAS and isinstance(value, dict):
            compact[key] = {name: _compact_schema(subschema) for name, subschema in value.items()}
        else:
            compact[key] = _compact_schema(value) if key in _SCHEMA_CHILDREN else value

    if isinstance(any_of := compact.get("anyOf"), list):
        non_null = [branch for branch in any_of if branch != {"type": "null"}]
        if len(non_null) == 1 < len(any_of) and isinstance(inner := non_null[0], dict):
            inner_type = inner.get("type")
            types = [inner_type] if isinstance(inner_type, str) else inner_type
            # Don't hoist constraints that can reject null or depend on their schema scope.
            if (
                isinstance(types, list)
                and all(isinstance(kind, str) for kind in types)
                and inner.keys().isdisjoint(compact.keys() - {"anyOf"})
                and not any(key.startswith("$") or key in _NO_NULLABLE_HOIST for key in inner)
                and not any(keys & inner.keys() and keys & compact.keys() for keys in _COUPLED_SCHEMA_KEYS)
            ):
                del compact["anyOf"]
                compact.update(inner, type=types if "null" in types else [*types, "null"])
    return compact


def _guest_definition(binding: PreparedAgentToolBinding, *, include_instructions: bool) -> dict[str, object]:
    function = binding.function
    parameters = cast("dict[str, object]", _compact_schema(_guest_parameters(binding)))
    definition = replace(function.definition(), parameters=parameters)
    result = {"toolkit": binding.key.toolkit, **tool_definition(definition)}
    if include_instructions and binding.instructions:
        result["instructions"] = list(binding.instructions)
    if function.output_schema is not None:
        output_schema = _compact_schema(function.output_schema)
        if output_schema not in ({"type": "object", "additionalProperties": True}, {"type": "object"}, {}):
            result["output_schema"] = output_schema
    if function.returns is not None:
        result["returns"] = function.returns
    return result


async def _guest_failure(event: AgentToolCallStep, binding: PreparedAgentToolBinding) -> str | None:
    catalog = binding.catalog
    outcome = event.structured
    error = outcome.error if outcome is not None else None
    if isinstance(error, MCPToolCallError):
        text, limit = str(error), 2000  # Leave room for the input schema MCP may append.
    elif isinstance(error, (DesktopRequestError, ValueError)) and not isinstance(
        error,
        (PydanticValidationError, UnicodeError),
    ):
        text, limit = str(error), 500
    elif error is None and event.call.is_error and event.call.result:
        # Mask before truncation, including when the reported call only holds a preview.
        text, limit = (outcome.failure_text if outcome is not None else event.call.result), 500
        # Refusals have their own status, and a failed result check replaces the non-counting application error.
        if (
            outcome is not None
            and outcome.status == "failed"
            and not event.counts_as_tool_failure
            and (toolkit := binding.function.registered_toolkit) is not None
            and current_plugins(catalog.config, catalog.runtime_paths).tools.mcp_server_id(toolkit) is not None
        ):
            limit = 2000
    else:
        return None
    if not text.strip():
        return None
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
        self._memory_write_observed = False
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

    async def _submit(self, count: int, calls: Iterable[tuple[Sequence[object], object]]) -> int:
        # An intrinsically oversized batch is not a submission. Cap scanning even if the turn is out of budget.
        if count <= _MAX_CALLS and not self._memory_write_observed:
            for parts, arguments in calls:
                if (binding := await self._bind_memory_write(parts, arguments)) is None:
                    continue
                try:
                    await self._authorize_binding(binding)
                except PermissionError:
                    break  # Only this binding can be a memory write; leave normal refusals to dispatch.
                await record_memory_write_proposal()
                self._memory_write_observed = True  # This script can veto the same singleton source only once.
                break
        return self._reserve(count)

    async def _bind_memory_write(self, parts: Sequence[object], arguments: object) -> PreparedAgentToolBinding | None:
        if not isinstance(arguments, dict) or arguments.get("action") not in MEMORY_WRITE_ACTIONS:
            return None
        try:
            selector = _selector(parts)
            if selector == _MEMORY_TOOL.function:
                selector = self.catalog.exact_key(_MEMORY_TOOL.function)
            if selector != _MEMORY_TOOL:
                return None
            binding = await self.catalog.bind(_MEMORY_TOOL)
            if not is_memory_write(binding.function, arguments):
                return None
            # The canonical schema is closed and scalar. Reject oversized dicts and compound values before validation.
            if len(arguments) > len(binding.function.parameters.get("properties", {})) or any(
                type(value) not in (str, int, float, bool, type(None)) for value in arguments.values()
            ):
                return None
            validate_tool_arguments(
                _guest_parameters(binding),
                _tool_arguments(arguments),
                nullable_optional_parameters=binding.function.nullable_optional_parameters,
            )
        except (PermissionError, RuntimeError, UnknownToolError, InvalidToolArgumentsError):
            return None  # Unavailable and malformed proposals do not change the normal guest error surface.
        return binding

    async def _authorize(self, binding: PreparedAgentToolBinding, *, invoking: bool = False) -> None:
        name = binding.function.name
        failing = self.host.failing_tools.get(name)
        if failing is not None and failing.failures >= MAX_CONSECUTIVE_TOOL_FAILURES:
            if invoking:
                self.host.record_refusal(name)
            msg = "This tool has stopped running after repeated failures in this turn."
            raise PermissionError(msg)
        await self._authorize_binding(binding)

    async def _authorize_binding(self, binding: PreparedAgentToolBinding) -> None:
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
        hint = ""
        if not exc.worker_failed:
            message = str(exc)
            if match := re.search(r"(?m)^NameError: name '([A-Za-z_][A-Za-z0-9_]*)' is not defined\.?$", message):
                symbol = match[1]
                canonical = canonical_tool_name(symbol)
                if len(symbol) <= _MAX_NAME_CHARS and await self._available_bindings(canonical):
                    subject = (
                        f"{symbol!r} is a toolkit"
                        if canonical == symbol
                        else f"{symbol!r} is an alias for the {canonical!r} toolkit"
                    )
                    hint = (
                        f"Hint: {subject}, not a Python object. "
                        f"Call tool('{canonical}.<function>', **kwargs) or describe_tool({canonical!r})."
                    )
            elif match := re.search(r"(?m)^ModuleNotFoundError: No module named '([A-Za-z0-9_.]+)'$", message):
                module = match[1].partition(".")[0]
                if module in {"concurrent", "threading", "multiprocessing"}:
                    hint = "Hint: Use batch([(toolkit, function, kwargs), ...], max_concurrent=8) for concurrent tool calls."
                elif module == "pprint":
                    hint = "Hint: Use print(json.dumps(value, indent=2)) instead of pprint."
            elif re.search(r"(?m)^PermissionError:", message):
                can_read_files = any(
                    binding.key.function == "read_file" for binding in await self._available_bindings("filesystem")
                )
                read_hint = "tool('filesystem.read_file', ...) within its allowed scope, or " if can_read_files else ""
                hint = (
                    "Hint: Code Mode has no direct host filesystem access. "
                    f"For saved files, use {read_hint}file or shell tools outside Code Mode, if available. "
                    "For large results, call a read-only tool available in Code Mode via tool(...) to filter its full "
                    "result in memory without saving to disk."
                )
        if not hint:
            return exc.bounded_message(_MAX_ERROR_BYTES)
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
                requested_name = self.calls[index][0]
                return None, f"Tool {requested_name} returned data Code Mode cannot use. Call it directly instead."
        return None, await _guest_failure(event, binding) or ""

    async def _invoke(self, index: int, parts: Sequence[object], arguments: object) -> object:
        self.calls[index] = "invalid", "failed"
        selector = _selector(parts)
        kwargs = _tool_arguments(arguments)
        if isinstance(selector, ToolKey):
            name = f"{selector.toolkit}.{selector.function}"
            step_failure = f"Tool {name} failed or rejected its arguments; check the tool's schema and availability."
            failure = step_failure
        else:
            name, failure = selector, _TOOL_UNAVAILABLE
            step_failure = "Tool failed or rejected its arguments; check the tool's schema."
        try:
            key = self.catalog.exact_key(selector) if isinstance(selector, str) else selector
            if key is None:
                raise UnknownToolError(failure)  # noqa: TRY301 - share the filtered refusal path
            binding = await self.catalog.bind(key)
            self.calls[index] = name, "failed"
            authorize = partial(self._authorize, binding, invoking=True)
            events = execute_agent_tool_call(
                binding,
                uuid4().hex,
                kwargs,
                authorize=authorize,
                validation_parameters=_guest_parameters(binding),
                observe_memory_proposal=False,  # Fresh guest calls were observed together at submission.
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
                            failure = step_failure
                            result, err = await self._finish_step(index, binding, event, pending_media)
                            if err is None:
                                return result
                            failure = err or failure
                            break
        except (PermissionError, UnknownToolError):
            self.calls[index] = "unavailable", "failed"
            # Only a caller-supplied toolkit may get a scoped hint, and only for its live authorized functions.
            if isinstance(selector, ToolKey) and (
                available := sorted(
                    binding.key.function for binding in await self._available_bindings(selector.toolkit)
                )
            ):
                failure = f"This tool is not available to Code Mode in this run; available functions in {selector.toolkit!r}: {', '.join(available)}."
            else:
                failure = _TOOL_UNAVAILABLE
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
        return await self._invoke(await self._submit(1, ((args, kwargs),)), args, kwargs)

    async def batch(self, calls: object, max_concurrent: int = 8) -> list[dict[str, object]]:
        if not isinstance(calls, list):
            msg = "batch() requires a list of tool selectors with argument dicts."
            raise RuntimeError(msg)  # noqa: TRY004 - catchable script error
        if type(max_concurrent) is not int or max_concurrent < 1:
            msg = "Expected max_concurrent to be a positive integer (clamped to 8)."
            raise RuntimeError(msg)
        slots = asyncio.Semaphore(min(max_concurrent, 8))
        first = await self._submit(
            len(calls),
            ((call[:-1], call[-1]) for call in calls if isinstance(call, (list, tuple)) and len(call) in (2, 3)),
        )

        async def item(index: int, call: object) -> dict[str, object]:
            if not isinstance(call, (list, tuple)) or len(call) not in (2, 3):
                self.calls[index] = "invalid", "failed"
                return {"ok": False, "error": "Expected a tool selector and an argument dict."}
            async with slots:
                try:
                    return {"ok": True, "result": await self._invoke(index, call[:-1], call[-1])}
                except RuntimeError as exc:
                    return {"ok": False, "error": str(exc)}

        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(item(index, call)) for index, call in enumerate(calls, first)]
        return [task.result() for task in tasks]

    async def list_tools(
        self,
        limit: int = 100,
        offset: int = 0,
        toolkit: str | None = None,
    ) -> list[dict[str, object]]:
        if type(offset) is not int or offset < 0:
            msg = "Expected a non-negative integer offset."
            raise RuntimeError(msg)
        toolkit = None if toolkit is None else _toolkit_name(toolkit)
        return await self._search_tools("", toolkit, _limit(limit, 100), offset=offset)

    async def search_tools(
        self,
        query: str = "",
        toolkit: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, object]]:
        if not isinstance(query, str) or len(query) > 256:
            msg = "Expected a search query of at most 256 characters."
            raise RuntimeError(msg)
        toolkit = None if toolkit is None else _toolkit_name(toolkit)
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
        rows = self.catalog.metadata(toolkit)
        if offset >= len(rows):
            return []
        visible = []
        for row in search_tool_metadata(rows, query, len(rows), canonicalize=canonical_tool_name):
            binding = await self.catalog.bind(ToolKey(str(row["toolkit"]), str(row["function"])))
            if await self._available(binding):
                if offset:
                    offset -= 1
                    continue
                visible.append(row)
                if len(visible) == limit:
                    break
        return visible

    def _single_definition(self, binding: PreparedAgentToolBinding) -> dict[str, object]:
        return _guest_definition(binding, include_instructions=binding.function.name in self.hidden_functions)

    async def describe_tool(self, toolkit: str, function: str | None = None) -> object:
        selector = _selector((toolkit,) if function is None else (toolkit, function))
        if isinstance(selector, ToolKey):
            binding = await self.catalog.bind(selector)
            await self._authorize(binding)
            return self._single_definition(binding)
        toolkit = canonical_tool_name(selector)
        if not self.catalog.knows_toolkit(toolkit) and (key := self.catalog.exact_key(selector)) is not None:
            binding = await self.catalog.bind(key)
            if await self._available(binding):
                return self._single_definition(binding)
        definitions = []
        emitted_instructions = False
        for binding in await self._available_bindings(toolkit):
            include_instructions = not emitted_instructions and binding.function.name in self.hidden_functions
            definition = _guest_definition(binding, include_instructions=include_instructions)
            emitted_instructions |= "instructions" in definition
            definitions.append(definition)
        return definitions

    def outcome(
        self,
        value: object,
        *,
        error: str,
        notice: str,
        completed_script: bool,
        worker_failed: bool,
    ) -> ToolOutcome:
        """Keep script output inline and distinguish cell errors from worker failures."""
        if completed_script and worker_failed:
            error = (
                "The cell ran, but its namespace snapshot could not be saved. "
                "The previous namespace was retained; completed tool calls were not undone."
            )
            notice = ""
        include_media = completed_script or not worker_failed
        images, audios, videos, files = self._media.ordered() if include_media else ((), (), (), ())
        summary = monty_runtime.bounded_sandbox_text((self._summary(include_media=include_media),), 4096)
        budget = DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES - len(summary.encode("utf-8")) - 2
        for part in (error, notice):
            if part:
                budget -= len(part.encode("utf-8")) + 2
        body = monty_runtime.format_sandbox_output(
            self.stdout.decode("utf-8", errors="ignore"),
            value,
            budget,
            stdout_truncated=self.stdout_truncated,
            label_result=True,
        )
        return ToolOutcome(
            content="\n\n".join(part for part in (error, body, notice, summary) if part),
            is_error=bool(error),
            counts_as_tool_failure=worker_failed,
            images=images,
            audios=audios,
            videos=videos,
            files=files,
        )

    def _summary(self, *, include_media: bool) -> str:
        counts = Counter(self.calls)
        entries = ", ".join(f"{name} {status} x{count}" for (name, status), count in counts.items())
        return (
            f"Tool calls: {len(self.calls) + self.refused} attempted, {self.refused} refused by the call limit"
            + (f" ({entries})" if entries else "")
            + "."
            + (self._media.summary_suffix() if include_media else "")
        )


async def _drive(snapshot: monty.AsyncSnapshot, calls: _ScriptCalls) -> object:
    helpers: dict[str, Callable[..., Awaitable[object]]] = {
        "tool": calls.tool,
        "batch": calls.batch,
        "list_tools": calls.list_tools,
        "search_tools": calls.search_tools,
        "describe_tool": calls.describe_tool,
    }

    async def reply(request: monty.AsyncFunctionSnapshot) -> monty.ExternalResult:
        helper_name = str(request.function_name)
        if request.object_id is not None:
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


async def _run_cell(
    code_session: _CodeModeSession,
    calls: _ScriptCalls,
    code: str,
    *,
    reset_state: bool,
) -> ToolOutcome:
    """Run one cell, committing its namespace only after a successful bounded dump."""
    error = notice = ""
    value, worker_failed, completed_script = None, False, False
    had_snapshot = False
    dump_notice = "Note: Namespace snapshot could not be saved; the previous namespace was retained."
    try:
        import pydantic_monty as monty  # noqa: PLC0415 - optional extra

        async with code_session.cell_lock:
            had_snapshot = code_session.snapshot is not None
            prior_snapshot = None if reset_state else code_session.snapshot
            dumped = None
            async with monty_runtime.monty_checkout(
                "Code Mode",
                _COMPUTE_TIMEOUT_SECONDS,
                64 * 1024**2,
                wall_timeout=None,
            ) as session:
                if prior_snapshot is None:
                    await session.feed_run("import json", inputs={"state": {}})
                else:
                    try:
                        await session.load_session(prior_snapshot)
                    except (monty.MontyError, OSError, RuntimeError, ValueError):
                        # Monty reports invalid snapshots as runtime errors, but the guest did not run.
                        msg = (
                            "Code Mode could not restore its namespace. The cell did not run; "
                            "pass reset_state=True to start fresh."
                        )
                        raise monty_runtime.MontyExecutionError(msg, worker_failed=True) from None
                started = await session.feed_start(code, print_callback=calls.collect_print)
                value = await _drive(started, calls)
                completed_script = True
                try:
                    dumped = await session.dump()
                except (monty.MontyError, ValueError) as exc:
                    worker_failed = isinstance(exc, monty.MontyCrashedError)
            if not isinstance(dumped, bytes):
                notice = dump_notice
            elif len(dumped) > _MAX_SNAPSHOT_BYTES:
                notice = (
                    "Note: Namespace snapshot exceeded the 2 MiB limit and was not saved; "
                    "the previous namespace was retained. For future cells, keep large payloads in function locals "
                    "or set temporary top-level variables to None before the cell ends."
                )
            else:
                code_session.snapshot = dumped
    except (ImportError, FileNotFoundError):
        return ToolOutcome(
            content="Code Mode requires Monty. Install or reinstall `mindroom[code_mode]`.",
            is_error=True,
        )
    except monty_runtime.MontyExecutionError as exc:
        worker_failed |= exc.worker_failed
        if completed_script:
            notice = dump_notice
        else:
            error = await calls.script_error(exc)
            if not worker_failed:
                notice = "Note: Variables and imports from this call were not saved"
                notice += "; the previous namespace was retained." if had_snapshot else "."
    return calls.outcome(
        value,
        error=error,
        notice=notice,
        completed_script=completed_script,
        worker_failed=worker_failed,
    )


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

        Variables, functions, imports, and a pre-initialized `state` dict persist across calls within this turn
        (up to a 2 MiB in-memory namespace snapshot). The namespace resets when the turn finishes or pauses for
        approval and is never written to disk or storage. Pass reset_state=True to start a call with a fresh namespace.
        Toolkits are not Python objects. Call tool(toolkit, function, **kwargs) or tool('toolkit.function', **kwargs).
        For <toolkit>(action=...) tools, repeat the toolkit as function. Failed calls raise RuntimeError.
        Inner calls do not accept `background_after` or `mindroom_output_path`. Tools may return dicts, lists, or JSON strings (`json` is pre-imported).
        Discover tools with list_tools(limit=100, offset=0, toolkit=None), search_tools(query="", toolkit=None, limit=100)
        (limit clamped to 100; rows: toolkit, function, description), and describe_tool(toolkit, function=None) (one schema or a toolkit's list).
        batch(calls, max_concurrent=8) runs (toolkit, function, kwargs) triples concurrently, clamping max_concurrent to 8.
        It returns {"ok": True, "result": ...} or {"ok": False, "error": ...} per item in input order without undoing other calls.
        Media from inner tools (images, audio, video, files; up to 8 items / 20 MiB) attaches natively to the result.
        Sandbox limits: no direct OS access, shell, approval-gated tools, or `time.sleep()`; generator expressions are not iterators (avoid `next((... for ...))`; use a `for` loop or list comprehension).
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
        calls = _ScriptCalls(code_session.host, catalog, target)
        return await _run_cell(code_session, calls, code, reset_state=reset_state)
