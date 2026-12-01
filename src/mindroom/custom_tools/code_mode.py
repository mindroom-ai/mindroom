"""Run a Monty snippet against a native run's prepared tools, without exposing the host OS."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, NoReturn, cast
from uuid import uuid4

from pydantic import StrictBool, StrictFloat  # noqa: TC002 - the tool's runtime schema uses these annotations.

from mindroom import monty_runtime
from mindroom.agent_cli.shell_contract import SHELL_FUNCTION
from mindroom.agent_loop.tools import MAX_CONSECUTIVE_TOOL_FAILURES
from mindroom.approval.tool_owners import authorize_prepared_tool_call
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.custom_tools.job import is_job_function
from mindroom.delegation.state import is_delegate_toolkit_function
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

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator

    import pydantic_monty as monty

    from mindroom.agent_loop.tools import NestedToolHost
    from mindroom.llm.media import Audio, File, Image, Video
    from mindroom.tool_system.agent_tool_calls import PreparedAgentToolBinding
    from mindroom.tool_system.invocation import ToolCall, ToolNext
    from mindroom.tool_system.tool_function import MediaKind, ToolFunction, ToolValue
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

    type _MediaItem = Image | Audio | Video | File
    type _MediaBundle = tuple[tuple[Image, ...], tuple[Audio, ...], tuple[Video, ...], tuple[File, ...]]

_MAX_CALLS = 64
_MAX_OUTPUT_BYTES = 65_536
_MAX_STATE_BYTES = 65_536
_MAX_STATE_DEPTH = 32
_STATE_INIT_FEED = "pass"
_STATE_EXPORT_FEED = f"""\
def __cm_export():
    import json as __cm_json
    try:
        __cm_root = state
    except:
        return b"{{}}"
    __cm_t = type
    __cm_d, __cm_l, __cm_s = __cm_t({{}}), __cm_t([]), __cm_t("")
    __cm_ok = (__cm_s, __cm_t(0), __cm_t(0.0), __cm_t(True), __cm_t(None))
    if __cm_d is __cm_l or __cm_s is __cm_t(0) or __cm_t(__cm_root) is not __cm_d:
        return "Code Mode state must be a JSON object (dict)."
    __cm_stack, __cm_seen, __cm_n = [(__cm_root, 0, None)], {{}}, 0
    while __cm_stack:
        __cm_v, __cm_depth, __cm_done = __cm_stack.pop()
        if __cm_done is not None:
            __cm_seen.pop(__cm_done, None)
            continue
        if (__cm_n := __cm_n + 1) > {_MAX_STATE_BYTES}:
            return "Code Mode state exceeds maximum size of {_MAX_STATE_BYTES} bytes."
        if (__cm_vt := __cm_t(__cm_v)) is __cm_d or __cm_vt is __cm_l:
            if __cm_depth >= {_MAX_STATE_DEPTH}:
                return "Code Mode state exceeds maximum nesting depth of {_MAX_STATE_DEPTH}."
            if (__cm_oid := id(__cm_v)) in __cm_seen:
                return "Code Mode state must not contain circular references."
            __cm_seen[__cm_oid] = 1
            __cm_stack.append((None, 0, __cm_oid))
            if __cm_vt is __cm_d:
                for __cm_k, __cm_x in __cm_v.items():
                    if __cm_t(__cm_k) is not __cm_s:
                        return "Code Mode state dictionary keys must be strings."
                    __cm_stack.append((__cm_x, __cm_depth + 1, None))
            else:
                for __cm_x in __cm_v:
                    __cm_stack.append((__cm_x, __cm_depth + 1, None))
        elif __cm_vt not in __cm_ok:
            return "Code Mode state must contain only finite JSON values."
    __cm_raw = __cm_json.dumps(__cm_root, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return "Code Mode state exceeds maximum size of {_MAX_STATE_BYTES} bytes." if __cm_raw[{_MAX_STATE_BYTES}:] else __cm_raw
__cm_export()
"""
_UNAVAILABLE = "Code Mode requires an authenticated native agent run with `code_mode` enabled."
_BLOCKED_TOOLKITS = {
    "dynamic_tools",
    "filesystem",
    "python_sandbox",  # Both Monty toolkits share a semaphore; the guest already holds a slot.
    "shell",
    "workflow_peers",  # A script timeout catches cancellation and can leave the agent running outside its yielded slot.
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


def _callable(function: ToolFunction, blocked: set[str]) -> bool:
    return not (
        function.gate is not None
        or is_job_function(function)
        or function.controls_run
        or function.requires_native_run
        or is_delegate_toolkit_function(function)
        or function.registered_toolkit in blocked
        or function.name in {"call_tool", SHELL_FUNCTION}
        or (function.registered_toolkit, function.name) in _BLOCKED_FUNCTIONS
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
            blocked = _BLOCKED_TOOLKITS | {name for name, meta in registry.entries.items() if meta.executes_code}
            await catalog.prepare(self.host.toolkits, include=lambda function: _callable(function, blocked))
            self.prepared = catalog, catalog.worker_target()
            return self.prepared

    async def snapshot_state(self, *, reset: bool) -> tuple[dict[str, object], int]:
        async with self.state_lock:
            if reset:
                self.state.clear()
                self.state_epoch += 1
            return copy.deepcopy(self.state), self.state_epoch

    async def commit_state(self, base: dict[str, object], updated: dict[str, object], epoch: int) -> None:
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
        self.state.clear()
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
    if not isinstance(value, str) or not 1 <= len(value) <= 128:
        msg = "Expected a non-empty toolkit or function name (at most 128 characters)."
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


def _guest_definition(binding: PreparedAgentToolBinding) -> dict[str, object]:
    definition = binding.function.definition()
    parameters = dict(definition.parameters)
    if isinstance(properties := parameters.get("properties"), Mapping):
        parameters["properties"] = {name: prop for name, prop in properties.items() if name not in _REJECTED_ARGUMENTS}
    if isinstance(required := parameters.get("required"), list):
        parameters["required"] = [name for name in required if name not in _REJECTED_ARGUMENTS]
    return {"toolkit": binding.key.toolkit, **tool_definition(replace(definition, parameters=parameters))}


class _ScriptCalls:
    """One script's host helpers. Only call names and statuses reach the automatic summary."""

    def __init__(self, host: NestedToolHost, catalog: PreparedAgentToolCatalog, target: ResolvedWorkerTarget) -> None:
        self.host = host
        self.catalog = catalog
        self.target = target
        self.calls: list[tuple[str, str]] = []
        self.refused = 0
        self.stdout = bytearray()
        self._media = _MediaCollector()

    def collect_print(self, _stream: str, text: str) -> None:
        """Keep a bounded stdout prefix without aborting the script at the output limit."""
        if remaining := _MAX_OUTPUT_BYTES - len(self.stdout):
            self.stdout.extend(text[:remaining].encode("utf-8", errors="replace")[:remaining])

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
            msg = "Code Mode could not verify current tool authorization."
            raise PermissionError(msg) from exc

    async def _available(self, binding: PreparedAgentToolBinding) -> bool:
        try:
            await self._authorize(binding)
        except PermissionError:
            return False
        return True

    def _finish_step(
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
                if _plain_data(result := client_tool_result(outcome.value)):
                    self._media.record(index, media)
                    self.calls[index] = name, "ok"
                    return result, None
                return None, f"Tool {name} returned data Code Mode cannot use. Call it directly instead."
        # Forward deliberate tool failures and admission refusals, never host exceptions.
        if event.call.is_error and event.call.result and (outcome is None or outcome.error is None):
            return None, redact_sensitive_text(event.call.result, max_length=500)
        return None, ""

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
                validation_parameters=cast("Mapping[str, object]", _guest_definition(binding)["parameters"]),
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
                            result, err = self._finish_step(index, binding, event, pending_media)
                            if err is None:
                                return result
                            failure = err or failure
                            break
        except (PermissionError, UnknownToolError):
            self.calls[index] = "unavailable", "failed"
            failure = "This tool is not available to Code Mode in this run."
        except Exception:
            # Host exceptions may contain credentials or guest payloads.
            raise RuntimeError(failure) from None
        raise RuntimeError(failure)

    async def tool(self, /, *args: object, **kwargs: object) -> object:
        index = self._reserve(1)
        if len(args) == 1 and isinstance(args[0], str):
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
        slots = asyncio.Semaphore(_limit(max_concurrent, 8))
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

    async def list_tools(self, limit: int = 100) -> list[dict[str, object]]:
        return await self.search_tools("", limit=limit)

    async def search_tools(self, query: str, toolkit: str | None = None, limit: int = 20) -> list[dict[str, object]]:
        if not isinstance(query, str) or len(query) > 256:
            msg = "Expected a search query of at most 256 characters."
            raise RuntimeError(msg)
        toolkit = None if toolkit is None else _name(toolkit)
        limit = _limit(limit, 100)
        # Match text before doing live authorization, and stop as soon as enough visible results are found.
        rows = [row for row in self.catalog.metadata() if toolkit is None or row["toolkit"] == toolkit]
        visible = []
        for row in search_tool_metadata(rows, query, len(rows)):
            binding = await self.catalog.bind(ToolKey(str(row["toolkit"]), str(row["function"])))
            if await self._available(binding):
                visible.append(row)
                if len(visible) == limit:
                    break
        return visible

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
        if request.object_id is not None or (helper := helpers.get(str(request.function_name))) is None:
            return {"exception": NameError("Unknown Code Mode function.")}
        try:
            return {"return_value": await helper(*request.args, **request.kwargs)}
        except RuntimeError as exc:
            return {"exception": RuntimeError(str(exc))}
        except (PermissionError, UnknownToolError, TypeError):
            return {"exception": RuntimeError(f"Invalid arguments or unavailable tool for {request.function_name}().")}

    unsupported = monty_runtime.MontyExecutionError("Code Mode cannot handle this script suspension.")
    return await monty_runtime.drive_monty(snapshot, reply, unsupported=unsupported)


def _body_parts(error: str, stdout: bytearray, value: object) -> Iterator[str]:
    if error:
        yield f"{error}\n\n"
    yield stdout.decode("utf-8", errors="ignore")
    if value is not None:
        yield "\nResult: "
        yield from (value,) if isinstance(value, str) else monty_runtime.sandbox_repr_parts(value)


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
    async def code_mode(
        self,
        code: str,
        timeout: StrictFloat | None = None,  # noqa: ASYNC109
        reset_state: StrictBool = False,
    ) -> ToolOutcome:
        """Compose offered tools and process their results in sandboxed Python. Only prints and the final value are shown.

        Call tool(toolkit, function, **kwargs) or tool('toolkit.function', **kwargs). Failed calls raise RuntimeError.
        Tools may return structured dicts or lists, or JSON strings you can parse with json.loads(...) when needed.
        Discover callable tools with list_tools(limit=100), search_tools(query, toolkit=None, limit=20), and
        describe_tool(toolkit, function=None). The latter returns one schema for a function or a list for a toolkit.
        batch(calls, max_concurrent=8) runs a list of (toolkit, function, kwargs) triples concurrently, returning one
        {"ok": True, "result": ...} or {"ok": False, "error": ...} per item in input order. Failures don't undo other calls.
        A JSON-serializable `state` dict (up to 64 KiB) persists across calls in one run; pass reset_state=True to clear it.
        Media from inner tools (images, audio, video, files; up to 8 items / 20 MiB) attaches natively to the result.
        No direct OS access, shell, or approval-gated tools. Timeout is in seconds (default 30, maximum 120).
        """
        if error := monty_runtime.sandbox_input_error(code, timeout, label="Code Mode"):
            return ToolOutcome(content=error, is_error=True)
        if timeout is not None and timeout > 120:
            return ToolOutcome(content="Code Mode timeout must be at most 120 seconds.", is_error=True)
        code_session = _SESSION.get()
        if code_session is None:
            return ToolOutcome(content=_UNAVAILABLE, is_error=True)
        try:
            catalog, target = await code_session.prepare()
        except (TypeError, ValueError, RuntimeError):
            return ToolOutcome(content=_UNAVAILABLE, is_error=True)
        base_state, base_epoch = await code_session.snapshot_state(reset=reset_state)
        calls = _ScriptCalls(code_session.host, catalog, target)
        error, value, worker_failed, raw_state, completed_script = "", None, False, None, False
        try:
            limit = 30.0 if timeout is None else timeout
            async with monty_runtime.monty_checkout("Code Mode", limit, 64 * 1024**2) as session:
                await _drive(
                    await session.feed_start(
                        _STATE_INIT_FEED,
                        inputs={"state": base_state},
                        print_callback=_discard_print,
                    ),
                )
                value = await _drive(await session.feed_start(code, print_callback=calls.collect_print), calls)
                completed_script = True
                raw_state = await _drive(await session.feed_start(_STATE_EXPORT_FEED, print_callback=_discard_print))
        except (ImportError, FileNotFoundError):
            return ToolOutcome(
                content="Code Mode requires Monty. Install or reinstall `mindroom[code_mode]`.",
                is_error=True,
            )
        except monty_runtime.MontyExecutionError as exc:
            error, worker_failed = monty_runtime.bounded_sandbox_text((str(exc),), 2048), exc.worker_failed
        if not error and completed_script:
            try:
                await code_session.commit_state(base_state, _decode_state(raw_state), base_epoch)
            except _StateError as exc:
                error = monty_runtime.bounded_sandbox_text((str(exc),), 2048)
        include_media = not worker_failed
        images, audios, videos, files = calls.media() if include_media else ((), (), (), ())
        summary = monty_runtime.bounded_sandbox_text((calls.summary(include_media=include_media),), 4096)
        body = monty_runtime.bounded_sandbox_text(
            _body_parts(error, calls.stdout, value),
            _MAX_OUTPUT_BYTES - len(summary.encode("utf-8")) - 2,
        )
        return ToolOutcome(
            content=f"{body}\n\n{summary}" if body else summary,
            is_error=bool(error),
            counts_as_tool_failure=worker_failed,
            images=images,
            audios=audios,
            videos=videos,
            files=files,
        )
