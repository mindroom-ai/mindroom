"""The tool values the agent loop sees: ``ToolFunction``, the toolkits that group them, and the values tools return."""

from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from mindroom.llm.media import File, named_by_resource
from mindroom.llm.provider import ToolSpec
from mindroom.turn_restrictions import NO_TOOLS_DENIAL_MESSAGE, default_capability_denial_message

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Iterator

    from mindroom.agent_loop.tools import NestedToolHost
    from mindroom.llm.media import Audio, Image, Video
    from mindroom.llm.provider import MediaKind
    from mindroom.llm.runs import ToolExecution, TurnDisposition
    from mindroom.tool_system.authoring import CapabilityRequirement
    from mindroom.tool_system.invocation import ToolMiddleware
    from mindroom.tool_system.output_files import ToolOutputFilePolicy
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.turn_restrictions import TurnRestrictions

__all__ = [
    "CONFIRMATION_GATES",
    "EXPLICIT_CONFIRMATION_APPROVAL_TYPE",
    "NATIVE_TOOL_FAILURE",
    "NATIVE_TOOL_FAILURE_METADATA",
    "OAUTH_CONNECTION_REQUIRED_KEY",
    "OUTPUT_PATH_ARGUMENT",
    "POLICY_CONFIRMATION_APPROVAL_TYPE",
    "SERVICE_ARGUMENT",
    "SERVICE_REQUIRES_MANAGED_CALL",
    "AdaptedToolkit",
    "BoundToolRun",
    "ToolFunction",
    "ToolGate",
    "ToolOutcome",
    "ToolReceiptText",
    "ToolRunBind",
    "ToolValue",
    "ToolkitClose",
    "ToolkitConnect",
    "check_turn_restrictions",
    "close_toolkits",
    "connect_toolkits",
    "is_oauth_connection_required_result",
    "is_output_error_receipt",
    "media_reference",
    "normalize_output_path_argument",
    "note_native_tool_failure",
    "observe_raw_tool_result",
    "read_service",
    "read_shell_service",
    "read_tool_value",
    "tool_outcome",
    "turn_restrictions_refusal",
]

type ToolkitClose = Callable[[], Awaitable[None]]
type ToolkitConnect = Callable[[], Awaitable[ToolkitClose | None]]
type ToolRunBind = Callable[[NestedToolHost], BoundToolRun]

OAUTH_CONNECTION_REQUIRED_KEY = "oauth_connection_required"
OUTPUT_PATH_ARGUMENT = "mindroom_output_path"
SERVICE_ARGUMENT = "service"
SERVICE_REQUIRES_MANAGED_CALL = "service=True requires a managed top-level run_shell_command call"

# Internal worker metadata, never part of a tool's model-visible response.
NATIVE_TOOL_FAILURE_METADATA = "native_tool_failure"
NATIVE_TOOL_FAILURE = object()


_RAW_RESULT_OBSERVER: ContextVar[Callable[[object], None] | None] = ContextVar("raw_tool_result_observer", default=None)


@contextmanager
def observe_raw_tool_result(observer: Callable[[object], None] | None) -> Iterator[Callable[[object], None] | None]:
    """Bind a result observer; the output wrapper takes it out of scope while the tool body runs."""
    previous = _RAW_RESULT_OBSERVER.get()
    token = _RAW_RESULT_OBSERVER.set(observer)
    try:
        yield previous
    finally:
        _RAW_RESULT_OBSERVER.reset(token)


def note_native_tool_failure() -> None:
    """Notify the audit observer when a worker saved a native failure instead of returning it."""
    if (observe := _RAW_RESULT_OBSERVER.get()) is not None:
        observe(NATIVE_TOOL_FAILURE)


def is_oauth_connection_required_result(result: object) -> bool:
    """Return whether a tool answered with an OAuth connection prompt: the payload, or its JSON as a tool returns it."""
    if isinstance(result, str):
        # Most tool text is not a prompt; parse only text that could be one.
        if OAUTH_CONNECTION_REQUIRED_KEY not in result:
            return False
        try:
            result = json.loads(result)
        except ValueError:
            return False
    return (
        isinstance(result, Mapping) and cast("Mapping[str, object]", result).get(OAUTH_CONNECTION_REQUIRED_KEY) is True
    )


def is_output_error_receipt(result: object) -> bool:
    """Recognize the output-file error envelope, including receipts that carry publication metadata."""
    if not isinstance(result, dict) or result.keys() != {"mindroom_tool_output"}:
        return False
    payload = result["mindroom_tool_output"]
    return isinstance(payload, dict) and payload.get("status") == "error" and isinstance(payload.get("error"), str)


def read_shell_service(arguments: Mapping[str, Any] | None, *, allow: bool) -> bool:
    """Validate service intent on a known ``shell/run_shell_command`` call, even before resolving the tool."""
    value = None if arguments is None else arguments.get(SERVICE_ARGUMENT)
    if value is not None and not isinstance(value, bool):
        msg = "service must be a boolean or null"
        raise ValueError(msg)
    if value is True and not allow:
        raise ValueError(SERVICE_REQUIRES_MANAGED_CALL)
    return value is True


def read_service(function: ToolFunction, arguments: Mapping[str, Any] | None, *, allow: bool = True) -> bool:
    """Read reserved service intent for the managed shell, not an application argument with the same name."""
    if function.offer_service:
        return read_shell_service(arguments, allow=allow)
    if (
        function.registered_toolkit == "shell"
        and function.name in {"run_unsandboxed_shell_command", "run_worker_command"}
        and arguments is not None
        and SERVICE_ARGUMENT in arguments
    ):
        msg = f"service is not supported for {function.name}"
        raise ValueError(msg)
    return False


def normalize_output_path_argument(raw_path: object) -> object | None:
    """Return the canonical runtime value for the reserved output-path argument."""
    return None if isinstance(raw_path, str) and not raw_path.strip() else raw_path


class ToolGate(StrEnum):
    """Why a call of a function waits before it runs; a function without a gate runs each call at once."""

    # The tool asks a human to confirm each call, whatever the approval rules say; its run pauses for the answer.
    CONFIRM = "confirm"
    # An approval rule asks a human to approve the call; its run pauses for the answer.
    POLICY = "policy"
    # An approval rule asks a human as the first phase of the background job the call runs as; its run goes on.
    JOB = "job"
    # The delegation driver runs the call's child agent outside the loop; its run pauses until the child answers.
    DELEGATION = "delegation"


# Authored confirmation that neither a timed grant nor an auto-approve window can satisfy.
EXPLICIT_CONFIRMATION_APPROVAL_TYPE = "mindroom_explicit_confirm"
# The gates whose call pauses its run until a human confirms or denies it.
CONFIRMATION_GATES = frozenset({ToolGate.CONFIRM, ToolGate.POLICY})
# The ``approval_type`` a paused call stores when an approval rule, not the tool, asks for its confirmation; a timed
# approval covers only such calls, and a tool's own confirmation is asked whatever the rules say.
POLICY_CONFIRMATION_APPROVAL_TYPE = "mindroom_policy"


@dataclass(frozen=True, slots=True)
class BoundToolRun:
    """A tool's innermost middleware for one native run and its optional cleanup."""

    middleware: ToolMiddleware
    close: ToolkitClose | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolFunction:
    """One callable tool with its model-facing definition and the flags the loop reads.

    ``parameters`` is the final JSON schema the model receives; readers must not mutate it.
    ``nullable_optional_parameters`` names derived parameters whose ``None`` branch ``parameters`` omitted because
    their default is ``None``, so execution-side validation still accepts explicit JSON ``null`` for them.
    ``literal_arguments`` names arguments that bypass model-string coercion (for example, a selector named "null").
    ``strict_boolean_arguments`` must be booleans or null before approval or dispatch, even if not advertised.
    ``compat_parameters`` names entrypoint parameters intentionally omitted from an open ``parameters`` schema for
    compactness or capability gating, so scheduled-call validation still accepts and type-checks them against the
    entrypoint without reopening parameters hidden because an action was disabled.
    ``description`` and ``strict`` are None when the tool never set them, which the wire omits.
    ``output_schema`` and ``returns`` are discovery metadata only, not part of the provider tool definition.
    ``managed_description``, if set, replaces the description when ``background_after`` is projected.
    ``gate`` says why a call waits before it runs, None for a function whose calls run at once.
    ``stop_after_call`` stops the run after every call of the function, and ``may_stop_run`` marks a function whose
    call stops it only when the call's outcome says so (``ToolOutcome.stop_after_call``), as a model switch for the
    current response does; either way the function controls the run (``controls_run``).
    ``offer_background_after`` and ``offer_output_path`` control whether the model-facing schema projects the reserved
    ``background_after`` and ``mindroom_output_path`` parameters; runtime job execution and large-result auto-save stay
    active even when a function opts out of advertising them. ``allow_output_files`` controls whether the framework
    may write a result to the workspace at all, including CLI result projection. ``output_file_policy`` carries
    the configured auto-save policy for a result delivered without running the wrapped entrypoint.
    ``middleware`` is the function's own policy, which every call of it runs inside whatever policy the caller runs.
    ``bind_run``, if set, adds innermost middleware for the duration of a native run.
    ``toolkit`` is the authored toolkit an agent is offered the function from, which approvals, scheduled calls, and
    tool jobs name it by; for an implied or preset tool that is the tool that brings it in.
    ``registered_toolkit`` is the registered tool the function comes from, which the agent CLI reaches it under,
    eager or deferred, and ``tool:environment`` hooks read; it differs from ``toolkit`` for an implied or preset tool.
    Both are None for a function generated for the agent, such as the knowledge search, the skill readers, and a
    team's delegation. The MCP gateway adapts the function a call names alone (``toolkit_function``) and sets only its
    ``registered_toolkit``, from the tool entry the call names; the gateway's search adapts a selected toolkit whole
    and sets neither. A script call's function carries both, set where the script policy checks its grant.
    ``builtin_origin`` is the original (toolkit, function name) for a built-in offered under an alias. It describes
    the implementation's result contract, not the identity used for authorization or dispatch.
    """

    name: str
    toolkit: str | None = None
    registered_toolkit: str | None = None
    builtin_origin: tuple[str, str] | None = None
    # Some native tools also return raw content: inspect their typed error before the result is rendered or masked.
    audit_failure_type: type[str] | None = None
    description: str | None
    parameters: Mapping[str, Any]
    output_schema: dict[str, Any] | None = None
    returns: str | None = None
    managed_description: str | None = None
    nullable_optional_parameters: frozenset[str] = frozenset()
    literal_arguments: frozenset[str] = frozenset()
    strict_boolean_arguments: tuple[str, ...] = ()
    compat_parameters: frozenset[str] = frozenset()
    strict: bool | None = None
    gate: ToolGate | None = None
    project_delegation_arguments: Callable[[dict[str, Any]], dict[str, Any] | str] | None = None
    require_explicit_approval: bool = False
    stop_after_call: bool = False
    may_stop_run: bool = False
    # A direct model tool, never callable through Bash CLI or Code Mode.
    direct_only: bool = False
    # Keep the operator-policy gate in the reply: two cards in the same job would collide at
    # script-approval:{run}:{call_id}. The job owns only the review of the proposed effect.
    reviews_in_job: bool = False
    owner_run_option: str | None = None
    offer_background_after: bool = True
    # Only the managed shell advertises and reserves the service argument.
    offer_service: bool = False
    offer_output_path: bool = True
    allow_output_files: bool = True
    output_file_policy: ToolOutputFilePolicy | None = None
    # Only tools explicitly proven not to mutate may be replayed after an uncertain outcome.
    read_only: bool = False
    required_capability: CapabilityRequirement = None
    capability_verifier: Callable[[ToolRuntimeContext, Mapping[str, Any], TurnRestrictions], str | None] | None = None
    capability_error_formatter: Callable[[str], str] | None = None
    entrypoint: Callable[..., Any]
    middleware: tuple[ToolMiddleware, ...] = ()
    bind_run: ToolRunBind | None = None

    @property
    def requires_native_run(self) -> bool:
        """Whether this function needs the agent loop to bind it to its run."""
        return self.bind_run is not None

    @property
    def controls_run(self) -> bool:
        """Whether a call of this function can stop the run, so it runs in the run that made it.

        Such a call runs inline, where its outcome reaches the run: never as a background job, a scheduled call, or a
        call through the standard agent CLI.
        """
        return self.stop_after_call or self.may_stop_run

    def definition(self) -> ToolSpec:
        """Return the model-facing definition a provider adapter formats; a field the tool never set is None."""
        return ToolSpec(name=self.name, description=self.description, parameters=self.parameters, strict=self.strict)

    def is_read_only_call(self, arguments: Mapping[str, Any] | None) -> bool:
        """Whether the tool body is read-only and the call does not explicitly request a write."""
        return self.read_only and normalize_output_path_argument((arguments or {}).get(OUTPUT_PATH_ARGUMENT)) is None

    def planned_execution(self, call_id: str, arguments: dict[str, Any] | None) -> ToolExecution:
        """Return the initial execution, with a result only if planning refuses the call.

        A call whose gate pauses its run starts paused. A confirmation an approval rule asks for stores
        ``POLICY_CONFIRMATION_APPROVAL_TYPE``, which decides how it is approved.
        """
        # Deferred so that these tool values import no pydantic, which run records pull in through redaction.
        from mindroom.llm.runs import ToolExecution  # noqa: PLC0415

        # This execution is checkpointed before dispatch. A read may still auto-save its result.
        execution = ToolExecution(tool_call_id=call_id, tool_name=self.name, tool_args=arguments)
        if self.gate in CONFIRMATION_GATES:
            execution.requires_confirmation = True
        if self.gate is ToolGate.DELEGATION:
            if self.project_delegation_arguments is not None:
                projected = self.project_delegation_arguments(arguments or {})
                if isinstance(projected, str):
                    return replace(execution, is_error=True, result=projected)
                execution.tool_args = projected
            execution.external_execution_required = True
        if self.gate is ToolGate.POLICY:
            execution.approval_type = POLICY_CONFIRMATION_APPROVAL_TYPE
        elif self.gate is ToolGate.CONFIRM and self.require_explicit_approval:
            execution.approval_type = EXPLICIT_CONFIRMATION_APPROVAL_TYPE
        return execution


@dataclass(frozen=True, slots=True)
class AdaptedToolkit:
    """One toolkit as the agent loop sees it; ``instructions`` is what the prompt shows of its instructions.

    The prompt shows them whenever the toolkit offers a function, unless the toolkit is deferred behind portable tool
    search, which shows them instead, or hidden from the model. When ``model_visible`` is false, its functions are
    available to nested execution but not as model tools. ``guidance`` holds instructions regardless of visibility,
    for Code Mode and CLI discovery and minimal-mode context documents.
    ``connect`` is set for a toolkit that holds a connection for one run, which whoever offers its functions to a
    run connects before the run and closes after it; it returns how to close the connection, or None when the run
    owns none because the toolkit was connected before it or connecting failed.
    """

    name: str
    functions: tuple[ToolFunction, ...]
    instructions: str | None
    guidance: str | None = None
    connect: ToolkitConnect | None = None
    model_visible: bool = True
    minimal_wire_policy: Literal["always", "sandbox_only", "ordinary"] = "ordinary"


async def connect_toolkits(toolkits: Iterable[AdaptedToolkit], closes: list[ToolkitClose]) -> None:
    """Connect each of ``toolkits`` that holds a connection for one run, adding how to close it to ``closes``.

    ``closes`` grows as each toolkit connects, so a caller cancelled partway still closes the ones it connected.
    """
    for toolkit in toolkits:
        if toolkit.connect is None:
            continue
        close = await toolkit.connect()
        if close is not None:
            closes.append(close)


async def close_toolkits(closes: list[ToolkitClose]) -> None:
    """Close what ``connect_toolkits`` connected, the last one first, emptying ``closes``."""
    while closes:
        await closes.pop()()


class ToolReceiptText(str):
    """A job or output-file receipt with ordinary string behavior on the wire."""

    __slots__ = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolValue:
    """Presentation text, optional explicit JSON data for programmatic callers, and any media."""

    content: str
    structured_content: object | None = None
    images: tuple[Image, ...] = ()
    audios: tuple[Audio, ...] = ()
    videos: tuple[Video, ...] = ()
    files: tuple[File, ...] = ()

    def media(self) -> Iterator[tuple[MediaKind, Image | Audio | Video | File]]:
        """Yield each medium with its kind: the images, then the audio clips, videos, and files."""
        for kind, items in (
            ("image", self.images),
            ("audio", self.audios),
            ("video", self.videos),
            ("file", self.files),
        ):
            for item in items:
                yield kind, item


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolOutcome(ToolValue):
    """What one tool call produced: the text the model reads (the error text on failure) and the tool's media.

    A tool or middleware may answer a call with one: ``stop_after_call`` stops the run after it, and ``is_error``
    fails it. ``counts_as_tool_failure`` says whether a failed outcome counts toward the agent loop's consecutive
    tool-failure circuit breaker (``False`` when the tool itself worked, such as a shell command exiting non-zero or
    timing out). ``refused_by`` is set only by the tool-call policy, for a call it refused before the body ran: a
    plugin hook declined it, or approval or turn restrictions denied it; a failed outcome a tool answers with leaves it
    unset. ``keep_output_inline`` bypasses file redirects and autosave for diagnostics that must remain in the result.
    """

    stop_after_call: bool = False
    turn_disposition: TurnDisposition | None = None
    is_error: bool = False
    counts_as_tool_failure: bool = True
    refused_by: Literal["plugin_hook", "approval", "turn_restrictions"] | None = None
    saved_output: dict[str, object] | None = None
    keep_output_inline: bool = False

    def __post_init__(self) -> None:
        """Require a disposition to end the run."""
        if self.turn_disposition is not None and not self.stop_after_call:
            msg = "A turn disposition requires stop_after_call=True"
            raise ValueError(msg)


def check_turn_restrictions(
    restrictions: TurnRestrictions,
    *,
    function: ToolFunction,
    arguments: Mapping[str, Any],
    runtime_context: ToolRuntimeContext | None,
) -> str | None:
    """Check the tool ban first, then require all named capabilities."""
    if restrictions.no_tools:
        return NO_TOOLS_DENIAL_MESSAGE
    required = function.required_capability
    capability = required(arguments) if callable(required) else required
    if isinstance(capability, tuple):
        if not capability:
            return None
        capability, *additional = capability
        for name in additional:
            if restrictions.denies(name):
                return default_capability_denial_message(name)
    if not isinstance(capability, str) or not restrictions.denies(capability):
        return None
    if not restrictions.denies_all and function.capability_verifier is not None and runtime_context is not None:
        return function.capability_verifier(runtime_context, arguments, restrictions)
    return default_capability_denial_message(capability)


def turn_restrictions_refusal(function: ToolFunction, denial: str) -> ToolOutcome:
    """Format the policy refusal in the tool's normal error format."""
    formatter = function.capability_error_formatter
    return ToolOutcome(
        content=formatter(denial) if formatter else denial,
        is_error=True,
        refused_by="turn_restrictions",
    )


def tool_outcome(
    value: ToolValue,
    *,
    stop_after_call: bool = False,
    turn_disposition: TurnDisposition | None = None,
    is_error: bool,
    counts_as_tool_failure: bool = True,
    saved_output: dict[str, object] | None = None,
) -> ToolOutcome:
    """Carry the tool value into an outcome, which stops the run or fails as given."""
    return ToolOutcome(
        content=value.content,
        structured_content=value.structured_content,
        images=value.images,
        audios=value.audios,
        videos=value.videos,
        files=value.files,
        stop_after_call=stop_after_call,
        turn_disposition=turn_disposition,
        is_error=is_error,
        counts_as_tool_failure=counts_as_tool_failure,
        saved_output=saved_output,
    )


def _normalize_file(file: File) -> File:
    """When inline bytes sit beside a path, keep the path's name and type and drop the path so readers never open it."""
    if file.content is not None and file.filepath is not None:
        return replace(named_by_resource(file, Path(file.filepath).name), filepath=None)
    return file


def read_tool_value(result: object) -> ToolValue | None:
    """Read a tool's return value as a ``ToolValue``; None for a value that is not a tool value."""
    if not isinstance(result, ToolValue):
        return None
    if any(file.content is not None and file.filepath is not None for file in result.files):
        return replace(result, files=tuple(_normalize_file(file) for file in result.files))
    return result


def media_reference(kind: MediaKind, medium: Image | Audio | Video | File) -> dict[str, object]:
    """Return a client's reference to one medium without its bytes: its kind, its MIME type, and its URL if any."""
    reference: dict[str, object] = {"kind": kind, "mime_type": medium.mime_type}
    if medium.url:
        reference["url"] = medium.url
    return reference
