"""Decode a model's tool-call arguments and run one tool call to its outcome.

``parse_tool_arguments`` reads a provider's arguments string; a parameter whose schema admits a string may keep the
words none, null, true, and false, which otherwise read as values.
``execute_tool_call`` runs the entrypoint: framework parameters injected, synchronous bodies off the event loop under
the completion-ownership helpers, generators drained, and a raised exception turned into the error text the model
reads.
Middleware runs on the event loop around the leaf, outermost first, and may rewrite the arguments or answer the call
itself.
Whatever arguments reach the leaf, values sent for framework-reserved parameter names are dropped.
``current_tool_call()`` names the call being run to the middleware and the entrypoint below it, so a tool that needs
its own call id reads it there instead of taking it as a parameter.
``run_tool_call`` is the same execution for runners outside the loop: it returns a ``CallResult`` that says what the
call came to and keeps the tool's own value, and ``client_tool_result`` reads that value for a runner that hands it to
a client.
"""

from __future__ import annotations

import ast
import inspect
import json
from collections.abc import AsyncIterator, Iterator
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast

from mindroom.failure_text import failure_text
from mindroom.tool_system.context_bound_streams import closing_async_stream
from mindroom.tool_system.context_scope import bind_current_tool_call, get_tool_runtime_context
from mindroom.tool_system.output_files import saved_output_envelope
from mindroom.tool_system.sync_entrypoint import run_sync_tool_entrypoint
from mindroom.tool_system.tool_function import (
    OUTPUT_PATH_ARGUMENT,
    SERVICE_ARGUMENT,
    ToolOutcome,
    ToolReceiptText,
    ToolValue,
    is_oauth_connection_required_result,
    is_output_error_receipt,
    media_reference,
    normalize_output_path_argument,
    read_service,
    read_tool_value,
    tool_outcome,
)
from mindroom.tool_system.toolkits import StreamCollector, model_arguments

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from mindroom.history.tool_output_lookup import ToolOutputReader
    from mindroom.history.types import HistoryScope, MidTurnCompactionRequest
    from mindroom.tool_system.tool_function import ToolFunction

# What the loop sends the model for a call that names no function it offered.
MISSING_TOOL_ERROR_TEXT = "Error: The requested tool does not exist or is not available."
_DECODE_ERROR_TEXT = (
    "Error while decoding function arguments: {error}\n\nPlease make sure we can json.loads() the arguments and retry."
)
_NOT_AN_OBJECT_ERROR_TEXT = "Function arguments are not a valid JSON object.\n\n Please fix and retry."
_LITERAL_WORDS: dict[str, bool | None] = {"none": None, "null": None, "true": True, "false": False}
# Parameter schemas are a few nodes; a schema past these limits reads the literal words as values.
_MAX_SCHEMA_NODES = 256
_MAX_ALTERNATIVES = 64
# The session id of a call that belongs to no conversation, such as an MCP gateway or script-run call. Tools that key
# state by session, such as ``claude_agent``, share one session across those calls.
DETACHED_SESSION_ID = "default"


@dataclass(frozen=True, slots=True)
class ToolArgumentError:
    """A tool call the model sent with arguments that cannot be decoded; ``error_text`` is what the model reads.

    ``reason`` says whether the arguments did not parse or parsed to something other than an object.
    """

    error_text: str
    reason: Literal["decode", "not_object"]


@dataclass(slots=True)
class ToolSearchState:
    """Track the definitions and instructions already returned by portable search."""

    returned_functions: set[str] = field(default_factory=set)
    returned_instructions: dict[str, str] = field(default_factory=dict)

    def clear(self) -> None:
        """Forget results removed from replay by a committed text fold."""
        self.returned_functions.clear()
        self.returned_instructions.clear()


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolCallContext:
    """The run a tool call belongs to.

    ``session_state`` is shared with the tool, which may mutate it in place; the caller persists it afterwards.
    ``call_id`` is the provider's id of the tool call being run, when the call came from a model.
    ``history_scope`` is the run's stored conversation when it is a team's.
    ``model_name`` is the configured model the run resolved, which ``run_tool_call`` binds as the tool runtime
    context's ``active_model_name`` around the call's middleware; None leaves that as the surrounding context names it.
    A team member's call carries the leader's model; its innermost step (``teams.members``) shows the tool the member's.
    ``compaction_requests`` is the enclosing run's shared mapping of scopes to queued mid-turn compaction requests, or
    None when the call runs outside a model loop. ``tool_output_reader`` recalls live, pruned, or folded inline results.
    ``tool_search_state`` is shared by the run's calls, or None outside an agent run.
    """

    run_id: str
    session_id: str
    user_id: str | None
    call_id: str | None = None
    session_state: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    history_scope: HistoryScope | None = None
    model_name: str | None = None
    compaction_requests: dict[HistoryScope, MidTurnCompactionRequest] | None = None
    tool_output_reader: ToolOutputReader | None = None
    tool_search_state: ToolSearchState | None = field(default=None, repr=False, compare=False)
    # A person's grant to execute this call (including a matching timed grant), not approval by policy alone.
    human_approved: bool = False
    # An exact worker approval binds the placement it showed, even if the name was still free.
    approved_worker_digest: str | None = None
    worker_approval_options: Mapping[str, object] | None = None
    # A prepared dispatch can recheck its exact call on the owning loop after a blocking worker start.
    reauthorize: Callable[[], None] | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolCall:
    """One tool call as middleware sees it: the function, the current arguments, and the run context."""

    function: ToolFunction
    arguments: dict[str, Any]
    context: ToolCallContext


CallStatus = Literal["ok", "failed", "declined", "denied", "connection_required"]


@dataclass(frozen=True, slots=True)
class CallResult:
    """What one tool call came to, for a runner outside the model loop, with the value it answered with.

    ``failed`` is a call that raised, whose ``error`` is set, or one answered with a failed ``ToolOutcome`` of its
    own. ``declined`` is a call a plugin hook refused and ``denied`` one the run's approval gate refused; both answer
    with a failed ``ToolOutcome`` whose text says why. ``connection_required`` is a call that needs its requester to
    connect an OAuth account, answered with the connection payload. ``value`` is the answer unchanged, None when the
    call raised.
    """

    status: CallStatus
    value: object = None
    error: Exception | None = None

    @property
    def succeeded(self) -> bool:
        """Return whether the call ran to an answer of its own, an OAuth connection prompt included.

        Every other status, including one added later, is a call that failed or was refused.
        """
        return self.status in {"ok", "connection_required"}

    @property
    def failure_text(self) -> str:
        """Return the text a failed or refused call answers its caller with."""
        if self.error is not None:
            return failure_text(self.error)
        return self.value.content if isinstance(self.value, ToolOutcome) else str(self.value)


def _call_result(value: object) -> CallResult:
    if isinstance(value, ToolOutcome) and value.refused_by is not None:
        return CallResult("declined" if value.refused_by == "plugin_hook" else "denied", value)
    if isinstance(value, ToolOutcome) and value.is_error:
        return CallResult("failed", value)
    if is_oauth_connection_required_result(value.content if isinstance(value, ToolValue) else value):
        return CallResult("connection_required", value)
    return CallResult("ok", value)


type ToolNext = Callable[[dict[str, Any]], Awaitable[object]]
type ToolMiddleware = Callable[[ToolCall, ToolNext], Awaitable[object]]


@dataclass(frozen=True, slots=True)
class JobAdmission:
    """Middleware that admits jobs before policy hooks, possibly inside an identity scope."""

    admit: ToolMiddleware

    async def __call__(self, call: ToolCall, call_next: ToolNext) -> object:
        """Run admission before the rest of the call chain."""
        return await self.admit(call, call_next)


# One way a parameter schema admits a value: its allowed JSON types and its choices, each None when unrestricted.
type _Alternative = tuple[frozenset[str] | None, tuple[object, ...] | None]


class _SchemaTooLargeError(Exception):
    """A parameter schema past the read limits; its literal words read as values."""


def _argument_value(name: str, value: object, parameters: Mapping[str, Any]) -> object:
    """Return the value the top-level argument ``name`` reaches the tool as, given the function's ``parameters``.

    Models send the strings none, null, true, and false (any case, padded) to mean null or a boolean, so those read
    as values, except for a parameter whose schema admits a string: it keeps the model's string when the string is
    exactly one of its choices, or when it takes free text and the word is a boolean or the parameter is required
    and does not admit null. An optional string, and a choice parameter for words that are not its choices, read
    none and null as left out, because models send those to leave an optional parameter out. A parameter that is
    not required is optional even when its schema omits null: tool schemas leave null out of optional
    ``Optional[X]`` and ``X | None`` parameters and of a plain default.
    """
    if not isinstance(value, str) or (word := value.strip().lower()) not in _LITERAL_WORDS:
        return value
    converted = _LITERAL_WORDS[word]
    properties = parameters.get("properties")
    schema = properties.get(name) if isinstance(properties, dict) else None
    try:
        alternatives = _alternatives(schema, parameters, [_MAX_SCHEMA_NODES])
    except _SchemaTooLargeError:
        return converted
    free_text = any(types is not None and "string" in types and choices is None for types, choices in alternatives)
    optional = name not in _items(parameters.get("required")) or any(
        None in choices if choices is not None else types is not None and "null" in types
        for types, choices in alternatives
    )
    choices = [
        choice
        for types, options in alternatives
        if types is None or "string" in types
        for choice in options or ()
        if isinstance(choice, str)
    ]
    if value in choices or (free_text and (converted is not None or not optional)):
        return value
    return converted


def _alternatives(schema: object, root: Mapping[str, Any], budget: list[int]) -> list[_Alternative]:
    """Return the alternatives a JSON Schema admits, reading allOf and local references as further restrictions.

    ``budget`` holds the nodes the whole walk may still read, so self-references end.
    """
    budget[0] -= 1
    if budget[0] < 0:
        raise _SchemaTooLargeError
    if not isinstance(schema, dict):
        return [(None, None)]
    schema = cast("dict[str, Any]", schema)
    declared = schema.get("type")
    types = None if declared is None else frozenset(k for k in (_items(declared) or [declared]) if isinstance(k, str))
    choices = tuple(_items(schema.get("enum"))) if "enum" in schema else None
    if "const" in schema:
        choices = _both((None, choices), (None, (schema["const"],)))[1]
    restrictions = [_alternatives(member, root, budget) for member in _items(schema.get("allOf"))]
    reference = schema.get("$ref")
    if isinstance(reference, str) and reference.startswith("#/"):
        restrictions.append(_alternatives(_referenced(reference, root), root, budget))
    for key in ("anyOf", "oneOf"):
        if members := _items(schema.get(key)):
            options: list[_Alternative] = []
            for member in members:
                options.extend(_alternatives(member, root, budget))
            restrictions.append(options)
    alternatives: list[_Alternative] = [(types, choices)]
    for restriction in restrictions:
        alternatives = [_both(first, second) for first in alternatives for second in restriction]
        if len(alternatives) > _MAX_ALTERNATIVES:
            raise _SchemaTooLargeError
    return alternatives


def _both(first: _Alternative, second: _Alternative) -> _Alternative:
    """Return what two schemas that both apply admit together."""
    (first_types, first_choices), (second_types, second_choices) = first, second
    types = first_types if second_types is None else second_types if first_types is None else first_types & second_types
    if first_choices is None or second_choices is None:
        return types, first_choices if second_choices is None else second_choices
    return types, tuple(choice for choice in first_choices if choice in second_choices)


def _referenced(reference: str, root: Mapping[str, Any]) -> object:
    """Return the schema a local JSON Pointer reference names, or None."""
    target: Any = root
    for part in reference[2:].split("/"):
        target = target.get(part.replace("~1", "/").replace("~0", "~")) if isinstance(target, dict) else None
    return target


def _items(value: object) -> list[Any]:
    # Schemas from MCP servers arrive as written, so a keyword may hold the wrong JSON type.
    return value if isinstance(value, list) else []


def _strict_boolean_error(function: ToolFunction, arguments: Mapping[str, object]) -> str | None:
    for name in function.strict_boolean_arguments:
        if (value := arguments.get(name)) is not None and not isinstance(value, bool):
            return f"{name} must be a boolean or null."
    return None


def parse_tool_arguments(
    raw_arguments: str | None,
    function: ToolFunction,
) -> dict[str, Any] | None | ToolArgumentError:
    """Decode a provider's arguments string into the arguments a call stores and runs with.

    JSON first, then a Python literal; ``[]`` means the call has no arguments and decodes to None; any other
    non-object is an error the model reads.
    Top-level strings none, null, true, and false read as ``_argument_value`` decides unless the function marks
    the argument as literal. A paused call stores the result and resumes with the same values.
    Values the model sent for framework-reserved parameter names are dropped.
    """
    if not raw_arguments:
        return {}
    try:
        try:
            decoded = json.loads(raw_arguments)
        except Exception:
            decoded = ast.literal_eval(raw_arguments)
    except Exception as error:
        detail = str(error)
        if len(detail) > 200:
            detail = f"{detail[:197]}..."
        return ToolArgumentError(_DECODE_ERROR_TEXT.format(error=detail), "decode")
    if isinstance(decoded, list) and not decoded:
        return None
    if not isinstance(decoded, dict):
        return ToolArgumentError(_NOT_AN_OBJECT_ERROR_TEXT, "not_object")
    if error_text := _strict_boolean_error(function, decoded):
        return ToolArgumentError(error_text, "decode")
    cleaned = {
        name: value
        if name in function.literal_arguments or (function.offer_service and name == SERVICE_ARGUMENT)
        else _argument_value(name, value, function.parameters)
        for name, value in decoded.items()
    }
    return model_arguments(cleaned, function)


async def run_tool_call(
    function: ToolFunction,
    arguments: Mapping[str, Any] | None,
    context: ToolCallContext,
    *,
    middleware: Sequence[ToolMiddleware],
) -> CallResult:
    """Run one tool call through ``middleware``, then the function's own, to its entrypoint; return what it came to.

    A tool's ``ToolValue`` reaches the middleware as it is, and a stream as its drained value. Runners outside the
    model loop answer their callers from the result; one that hands the tool's value to a client reads it through
    ``client_tool_result``. An exception the call raises becomes a failed result; cancellation propagates.
    Values for framework-reserved parameter names are dropped before middleware sees the arguments, so a resumed call
    running from its stored arguments is as clean as a freshly parsed one.
    """
    call = ToolCall(function=function, arguments=model_arguments(arguments or {}, function), context=context)
    if error_text := _strict_boolean_error(function, call.arguments):
        return CallResult("failed", error=ValueError(error_text))
    runtime = get_tool_runtime_context()
    output_path = normalize_output_path_argument(call.arguments.get(OUTPUT_PATH_ARGUMENT))
    if runtime is not None and not runtime.tool_output_paths and output_path is not None:
        msg = f"{OUTPUT_PATH_ARGUMENT} is not available in this turn; the result stays in the call's answer."
        return CallResult("failed", error=ValueError(msg))
    try:
        # Identity wrappers can precede job admission. With no admission, refuse service intent before policy runs.
        has_job_admission = any(isinstance(step, JobAdmission) for step in middleware)
        read_service(function, call.arguments, allow=has_job_admission)
        if runtime is None or context.model_name is None:
            model_scope = nullcontext()
        else:
            from mindroom.tool_system.runtime_context import tool_runtime_model_context  # noqa: PLC0415 - loads Matrix

            model_scope = tool_runtime_model_context(context.model_name)
        with bind_current_tool_call(call), model_scope:
            value = await _run_chain(call, middleware)
    except Exception as error:
        return CallResult("failed", error=error)
    return _call_result(value)


def client_tool_result(result: object, *, structured: bool = False) -> object:
    """Return what a runner outside the model loop hands its client for a tool's own return value.

    A ``ToolValue`` gives its presentation text, or its explicit JSON data with ``structured=True``. Media adds
    an envelope with that value under ``content`` beside ``attachments`` (references only, never media bytes).
    A saved output without media gives its receipt. Other values, including JSON-looking strings, pass unchanged.
    """
    if not isinstance(result, ToolValue):
        return result
    attachments = [media_reference(kind, item) for kind, item in result.media()]
    if not attachments and isinstance(result, ToolOutcome) and result.saved_output is not None:
        return result.saved_output
    content = result.structured_content if structured else None
    if content is None:
        content = result.content
    return {"content": content, "attachments": attachments} if attachments else content


async def execute_tool_call(
    function: ToolFunction,
    arguments: Mapping[str, Any] | None,
    context: ToolCallContext,
    *,
    middleware: Sequence[ToolMiddleware],
) -> ToolOutcome:
    """Run one tool call as ``run_tool_call`` does and return what the model should read.

    Any exception other than cancellation becomes a failed outcome whose content is its ``failure_text``, and the call
    fails too when it returned a failed outcome, as the tool-call policy answers a call a plugin hook declined and
    minimal mode's Bash answers when its shell call failed. The run stops after the call when the function always
    stops it, or when this call returned an outcome that does, as a model switch for the current response does and
    minimal mode's Bash does after a control tool it ran.
    """
    result = await run_tool_call(function, arguments, context, middleware=middleware)
    return model_tool_outcome(function, result)


def model_tool_outcome(function: ToolFunction, result: CallResult) -> ToolOutcome:
    """Project the executed call for a model or tool trace, separately from its structured return value."""
    if result.error is not None:
        return ToolOutcome(content=result.failure_text, stop_after_call=function.stop_after_call, is_error=True)
    if isinstance(result.value, ToolOutcome):
        return replace(result.value, stop_after_call=function.stop_after_call or result.value.stop_after_call)
    value = result.value
    if not isinstance(value, ToolValue):
        text = str(value)
        if isinstance(value, ToolReceiptText) or is_output_error_receipt(value):
            text = ToolReceiptText(text)
        value = ToolValue(content=text)
    return tool_outcome(
        value,
        stop_after_call=function.stop_after_call,
        is_error=False,
        saved_output=saved_output_envelope(result.value),
    )


async def _run_chain(call: ToolCall, middleware: Sequence[ToolMiddleware]) -> object:
    handed_off = False

    async def leaf(arguments: dict[str, Any]) -> object:
        nonlocal handed_off
        value = await _run_entrypoint(call.function, arguments)
        handed_off |= isinstance(value, ToolReceiptText)
        return value

    call_next: ToolNext = leaf
    for step in reversed((*middleware, *call.function.middleware)):
        call_next = _link(step, call, call_next)
    value = await call_next(call.arguments)
    # Masking and hooks change the shown text, not whether the job handed off.
    return ToolReceiptText(value) if handed_off and isinstance(value, str) else value


def _link(step: ToolMiddleware, call: ToolCall, call_next: ToolNext) -> ToolNext:
    async def run(arguments: dict[str, Any]) -> object:
        return await step(ToolCall(function=call.function, arguments=arguments, context=call.context), call_next)

    return run


async def _run_entrypoint(function: ToolFunction, arguments: dict[str, Any]) -> object:
    """Call the entrypoint with the model's arguments; drain and close an iterator it returns."""
    entrypoint = function.entrypoint
    # Arguments skip ``parse_tool_arguments`` when a paused call resumes from its stored arguments or middleware
    # rewrites them, so values for reserved names are dropped here as well.
    kwargs = model_arguments(arguments, function)
    # Job admission strips service metadata. No middleware may send service intent straight to the tool body.
    read_service(function, kwargs, allow=False)
    if function.offer_service:
        kwargs.pop(SERVICE_ARGUMENT, None)
    if inspect.iscoroutinefunction(entrypoint) or inspect.isasyncgenfunction(entrypoint):
        result = entrypoint(**kwargs)
    else:
        result = await run_sync_tool_entrypoint(partial(_invoke_and_drain_sync, entrypoint, kwargs))
    if inspect.isawaitable(result):
        result = await result
    if isinstance(result, AsyncIterator):
        return await _drain_async(result)
    if isinstance(result, Iterator):
        # An async tool returned a synchronous iterator, which may block between items.
        return await run_sync_tool_entrypoint(partial(_drain_sync, result))
    value = read_tool_value(result)
    return result if value is None else value


def _invoke_and_drain_sync(entrypoint: Callable[..., Any], kwargs: dict[str, Any]) -> object:
    """Run a synchronous entrypoint and, when it returns an iterator, consume it on the same worker thread."""
    result = entrypoint(**kwargs)
    return _drain_sync(result) if isinstance(result, Iterator) else result


def _drain_sync(stream: Iterator[object]) -> object:
    collector = StreamCollector()
    try:
        for item in stream:
            collector.add(item)
    finally:
        close = getattr(stream, "close", None)
        if close is not None:
            close()
    return collector.value()


async def _drain_async(stream: AsyncIterator[object]) -> object:
    collector = StreamCollector()
    async with closing_async_stream(stream):
        async for item in stream:
            collector.add(item)
    return collector.value()


__all__ = [
    "DETACHED_SESSION_ID",
    "MISSING_TOOL_ERROR_TEXT",
    "CallResult",
    "CallStatus",
    "JobAdmission",
    "ToolArgumentError",
    "ToolCall",
    "ToolCallContext",
    "ToolMiddleware",
    "ToolNext",
    "ToolSearchState",
    "client_tool_result",
    "execute_tool_call",
    "model_tool_outcome",
    "parse_tool_arguments",
    "run_tool_call",
]
