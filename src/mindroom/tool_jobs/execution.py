"""Tool calls that run as background jobs on the agent loop.

``with_job_admission`` admits each call one actor makes: it runs in its reply, as a managed job the reply waits for
within the call's ``background_after`` budget, or not at all when a job-gated call cannot become a job, which also
asks for that call's approval as the job's first phase. Inside a managed job every call admitted here, a nested
MindRoom agent's included, keeps the synchronous leaves it starts owned by the job and has its grant checked again.
``job_definitions_hook`` offers the budget on the definitions of the functions whose calls can become jobs.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from mindroom.active_runs import pause_current_active_run
from mindroom.agent_cli.events import managed_shell_events
from mindroom.agent_cli.shell_contract import SHELL_FUNCTION, is_shell_command
from mindroom.agent_loop.model_loop import SendRequest
from mindroom.background_tasks import run_coroutine_until_complete, wait_for_future_until_complete
from mindroom.config.worker_backend import scratch_workers_enabled
from mindroom.custom_tools.job import JobTools
from mindroom.custom_tools.subagent_parent import SubagentParentTools
from mindroom.custom_tools.workflow_peers import WorkflowPeerTools
from mindroom.delegation.lifecycle import running_child_job_turn, running_child_run
from mindroom.delegation.state import (
    PARENT_DELEGATION_ID_KEY,
    STEER_SUBAGENT,
    is_delegation_function,
)
from mindroom.failure_text import failure_text
from mindroom.llm.runs import denial_note_for
from mindroom.logging_config import get_logger
from mindroom.reply_scope import current_reply_event_id, current_span
from mindroom.session_storage.types import session_state_snapshot
from mindroom.shell.policy import shell_job_wait_seconds
from mindroom.tool_jobs.approvals import ask_tool_call_approval
from mindroom.tool_jobs.authorization import toolkit_authority
from mindroom.tool_jobs.background_after import (
    BACKGROUND_AFTER,
    ToolWaitMode,
    application_arguments,
    background_after_schema,
    read_background_after,
    service_schema,
)
from mindroom.tool_jobs.consumption import StagedConsumptions, consume_tool_job, job_outcome, session_state_delta
from mindroom.tool_jobs.control import counted_tool_call, current_job_id, job_checkpoint, job_owns_execution
from mindroom.tool_jobs.conversation import current_approval_wait_timeout
from mindroom.tool_jobs.detached import ManagedWorkflowToolkit, current_detached_job_turn
from mindroom.tool_jobs.execution_authority import (
    JobCall,
    JobTool,
    authorized_tool_call,
    check_current_execution_authority,
    enclosing_grant,
)
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.tool_jobs.provenance import function_provenance
from mindroom.tool_jobs.resources import current_execution_resources
from mindroom.tool_jobs.results import ToolResultPayload, encode_result_payload, encode_tool_result
from mindroom.tool_jobs.runtime import JOB_ID_LENGTH, BackgroundOutcome, JobSpec, ManagedJobToolkit, legacy_call_job_id
from mindroom.tool_jobs.settings import background_tool_jobs_enabled, toolkit_is_background_excluded
from mindroom.tool_system.agent_tool_calls import cli_dispatch_active
from mindroom.tool_system.call_record import record_call
from mindroom.tool_system.context_scope import get_detached_requester_context, get_tool_runtime_context
from mindroom.tool_system.declarations import SupportsPrimaryCallPlacement
from mindroom.tool_system.dedicated_threads import JOB_CALL_EXECUTOR
from mindroom.tool_system.dynamic_toolkits import search_definition_projection
from mindroom.tool_system.invocation import JobAdmission, run_tool_call
from mindroom.tool_system.output_files import (
    ToolOutputFileRequest,
    finalize_tool_output_file_async,
    output_delivery_succeeded,
)
from mindroom.tool_system.runtime_context import current_execution_identity
from mindroom.tool_system.tool_function import (
    OUTPUT_PATH_ARGUMENT,
    SERVICE_ARGUMENT,
    SERVICE_REQUIRES_MANAGED_CALL,
    ToolGate,
    ToolOutcome,
    ToolReceiptText,
    ToolValue,
    check_turn_restrictions,
    normalize_output_path_argument,
    read_service,
    turn_restrictions_refusal,
)
from mindroom.tool_system.tool_hooks import mask_given_secret_text, owned_sync_tool_completion
from mindroom.tool_system.toolkits import requires_connect

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Iterable, Mapping, Sequence
    from contextlib import AbstractContextManager

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.agent_loop.model_loop import BeforeRequestHook, LoopState
    from mindroom.llm.events import ToolCompleted
    from mindroom.llm.provider import ToolSpec
    from mindroom.tool_jobs.approvals import ToolJobApproval
    from mindroom.tool_jobs.detached import DetachedJobTurn
    from mindroom.tool_jobs.resources import ExecutionResourceReference, ExecutionResources
    from mindroom.tool_jobs.runtime import BackgroundJob, JobClaim, ToolJobRuntime
    from mindroom.tool_system.authoring import Toolkit
    from mindroom.tool_system.dynamic_toolkits import DefinitionProjector
    from mindroom.tool_system.invocation import CallResult, ToolCall, ToolMiddleware, ToolNext
    from mindroom.tool_system.runtime_context import DetachedRequesterContext, ToolRuntimeContext
    from mindroom.tool_system.tool_function import ToolFunction
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


logger = get_logger(__name__)

_UNASKABLE = "This call needs approval, which it cannot ask for here, so it did not run."


@dataclass(frozen=True, slots=True, kw_only=True)
class JobActor:
    """An agent or team whose calls may run as tool jobs.

    ``name`` is the agent the calls run as, or the team; ``team`` says a team's run saves them; ``depth`` is the
    actor's delegation depth. ``tools`` holds each function a MindRoom-assembled toolkit offers the actor, by name;
    the knowledge search, skill, and team delegation functions MindRoom adds beside those toolkits always run in its
    reply. ``inline_only`` keeps every admitted call inline without offering ``background_after`` or detaching into a
    background job (as for a sandboxed agent without ``JobTools``), while retaining per-call authorization checks.
    """

    name: str
    team: bool
    depth: int
    tools: Mapping[str, JobTool]
    inline_only: bool = False


class _JobCallError(Exception):
    """A managed call whose job did not complete; the text tells the model why."""


def assembled_job_tools(
    sources: Iterable[tuple[Toolkit, ToolFunction]],
    snapshot: Mapping[str, Any],
    *,
    sandboxed: bool = False,
) -> dict[str, JobTool]:
    """Describe each function a MindRoom-assembled toolkit offers the actor, by name.

    ``sources`` holds, for each such function, the concrete toolkit built for the actor and the function itself,
    which names its authored toolkit; the knowledge search, skill, and team delegation functions MindRoom adds beside
    those toolkits are not among them. ``snapshot`` is the actor's execution scope and file access, empty for a team.
    """
    return {
        function.name: JobTool(
            function=function,
            toolkit=toolkit,
            authority=toolkit_authority(snapshot, toolkit),
            sandboxed=sandboxed,
        )
        for toolkit, function in sources
    }


def _declares_background_after(parameters: Mapping[str, Any]) -> bool:
    """Whether an application schema itself declares a ``background_after`` parameter."""
    return BACKGROUND_AFTER in parameters.get("properties", {})


def _always_in_reply(function: ToolFunction, toolkit: Toolkit) -> bool:
    """Recognize the static constraints shared by approval and execution."""
    return (
        isinstance(toolkit, JobTools | SubagentParentTools | WorkflowPeerTools)
        or function.requires_native_run
        # Mid-turn compaction acts on the enclosing model loop, never from a detached job.
        or function.registered_toolkit == "compact_context"
        or not function.allow_output_files  # Collecting a job can save its result to the workspace.
        or requires_connect(toolkit)  # A connection opened for one run must finish its calls inside that run.
    )


def approval_can_run_as_job(function: ToolFunction, toolkit: Toolkit) -> bool:
    """Whether a function of ``toolkit`` without a gate of its own can ask a rule's approval as its call's job."""
    return not (
        _always_in_reply(function, toolkit)
        # A toolkit that prepares its calls' jobs is asked only once the call has its approval, as any call is.
        or isinstance(toolkit, ManagedJobToolkit)
        or function.controls_run
        or function.require_explicit_approval
        or function.reviews_in_job
    )


def _is_background_job_excluded(tool: JobTool, context: ToolRuntimeContext) -> bool:
    """Share exact tool exclusions between definition projection and execution."""
    construction = tool.toolkit.tool_construction
    return construction is not None and toolkit_is_background_excluded(
        construction.name,
        context.config,
        context.runtime_paths,
    )


def wait_mode(
    tool: JobTool,
    *,
    depth: int,
    context: ToolRuntimeContext,
    inline_only: bool = False,
) -> ToolWaitMode:
    """Classify one call from current policy: run it unchanged, run it here, or let it become a managed job.

    ``context`` is the turn's tool context, whose configuration decides whether the call's toolkit is excluded.
    ``inline_only`` forces calls that could otherwise become managed jobs to stay inline.
    """
    if (
        _always_in_reply(tool.function, tool.toolkit)
        or (tool.function.registered_toolkit == "delegate" and tool.function.name == STEER_SUBAGENT)
        or _is_background_job_excluded(tool, context)
    ):
        return "native"
    # A call a CLI command makes returns to that command, whose own result is what the reply saves.
    if (
        inline_only
        or (
            (job_owns_execution() or depth > 0)
            and not (is_delegation_function(tool.function) and running_child_job_turn() is not None)
        )
        or tool.function.controls_run
        or tool.function.require_explicit_approval
        or cli_dispatch_active()
    ):
        return "inline"
    return "managed"


@dataclass(frozen=True, slots=True)
class _JobScope:
    """Where calls made now become jobs: the turn's tool context, the job runtime beside it, and its resources."""

    context: ToolRuntimeContext
    runtime: ToolJobRuntime
    resources: ExecutionResources


def _job_scope() -> _JobScope | None:
    """Return where calls made now become jobs, or None when the turn runs without the job runtime or resources."""
    context = get_tool_runtime_context()
    runtime = get_background_runtime(context.runtime_paths) if context is not None else None
    resources = current_execution_resources()
    if context is None or runtime is None or resources is None:
        return None
    return _JobScope(context, runtime, resources)


def _project_definitions(
    definitions: Sequence[ToolSpec],
    managed: Mapping[str, float | None],
    *,
    managed_descriptions: Mapping[str, str] | None = None,
    service_tools: Collection[str] = (),
) -> tuple[ToolSpec, ...]:
    """Add the optional ``background_after`` parameter to the definition of each function named in ``managed``.

    ``managed`` maps each such function to how long a call of it that sets no budget waits, None for no limit.
    A function that declares its own ``background_after`` keeps its authored schema; the collision fails only that
    call's execution. A strict definition requires the parameter, since a strict schema requires every property.
    An alternate description and the service parameter (for ``service_tools``) apply only with a managed budget.
    """
    descriptions = managed_descriptions or {}
    return tuple(
        _with_managed_arguments(
            definition,
            managed[definition.name],
            descriptions.get(definition.name),
            service=definition.name in service_tools,
        )
        if definition.name in managed and not _declares_background_after(definition.parameters)
        else definition
        for definition in definitions
    )


def _with_managed_arguments(
    definition: ToolSpec,
    default_wait: float | None,
    description: str | None,
    *,
    service: bool,
) -> ToolSpec:
    parameters = deepcopy(dict(definition.parameters))
    projected = {BACKGROUND_AFTER: background_after_schema(default_wait)}
    if service:
        projected[SERVICE_ARGUMENT] = service_schema()
    parameters["properties"] = {**parameters.get("properties", {}), **projected}
    if definition.strict:
        parameters["required"] = list(dict.fromkeys((*parameters.get("required", []), *projected)))
    return replace(
        definition,
        parameters=parameters,
        description=definition.description if description is None else description,
    )


def job_definitions_hook(actor: JobActor) -> BeforeRequestHook:
    """Return the pre-request hook that offers the wait budget of the actor's managed calls while they can be jobs."""

    async def project(state: LoopState) -> SendRequest:
        state.tools = offered_definitions(actor, state.tools)
        return SendRequest()

    return project


def offered_definitions(actor: JobActor, definitions: Sequence[ToolSpec]) -> tuple[ToolSpec, ...]:
    """Return ``definitions`` as a request of ``actor`` made now offers them: managed calls with their wait budget.

    Each request projects them, and preparation sizes the reply's first request with them.
    """
    return _definition_projector(actor)(definitions)


def _detached_turn(actor: JobActor, authority: DetachedRequesterContext) -> DetachedJobTurn | None:
    if actor.inline_only or actor.team:
        return None
    return current_detached_job_turn(authority.runtime_paths, current_execution_identity(), depth=actor.depth)


def _detached_workflow(authority: DetachedRequesterContext, tool: JobTool) -> bool:
    function = tool.function
    return (
        (function.registered_toolkit, function.name) == ("workflow", "workflow_write")
        and isinstance(tool.toolkit, ManagedWorkflowToolkit)
        and function.offer_background_after
        and function.gate != ToolGate.JOB
        and not function.require_explicit_approval
        and not tool.sandboxed
        and background_tool_jobs_enabled(authority.config, authority.runtime_paths)
        and not toolkit_is_background_excluded("workflow", authority.config, authority.runtime_paths)
    )


def _definition_projector(actor: JobActor) -> DefinitionProjector:
    """Capture the caller's policy now, before a tool runs in a job of its own."""
    scope = _job_scope()
    if scope is None:
        authority = get_detached_requester_context()
        if (
            authority is not None
            and (turn := _detached_turn(actor, authority)) is not None
            and not turn.frozen
            and any(_detached_workflow(authority, tool) for tool in actor.tools.values())
        ):
            return partial(_project_definitions, managed={"workflow_write": None})
        return tuple
    if actor.inline_only:
        return tuple
    managed = {
        name: _default_wait(tool.function)
        for name, tool in actor.tools.items()
        if wait_mode(tool, depth=actor.depth, context=scope.context, inline_only=actor.inline_only) == "managed"
        and tool.function.offer_background_after
    }
    descriptions = {
        name: description
        for name in managed
        if (description := actor.tools[name].function.managed_description) is not None
    }
    services = {name for name in managed if actor.tools[name].function.offer_service}
    return partial(_project_definitions, managed=managed, managed_descriptions=descriptions, service_tools=services)


def _default_wait(function: ToolFunction, *, job_kind: str | None = None, service: bool = False) -> float | None:
    """Return the default wait budget for work, approvals aside, or None to wait until completion."""
    if service:
        return 0.0
    if function.registered_toolkit == "workflow" and function.name == "workflow_write":
        # Workflow runs take as long as their agents do, so start/resume jobs return their handle at once,
        # while synchronous control actions (get/cancel/list/save) run as regular tool jobs and wait to finish.
        # Schema projection (job_kind=None) omits an unconditional 0s default since it depends on action.
        return 0.0 if job_kind == "workflow" else None
    return shell_job_wait_seconds(function.registered_toolkit, function.name)


def bind_inline_call_authority(tools: Mapping[str, JobTool]) -> ToolMiddleware:
    """Bind the call's exact grant without applying job admission or rewriting arguments."""

    async def bind(call: ToolCall, call_next: ToolNext) -> object:
        if (tool := tools.get(call.function.name)) is None:
            return await call_next(call.arguments)
        owner = current_execution_identity()
        if owner is None:
            msg = "The sandbox tool grant cannot be revalidated without an execution identity"
            raise PermissionError(msg)
        exact = JobCall(tool=tool, arguments=call.arguments, context=call.context, team=False)
        with authorized_tool_call(owner, exact):
            return await call_next(call.arguments)

    return bind


def with_job_admission(actor: JobActor | None, inner: Sequence[ToolMiddleware]) -> tuple[ToolMiddleware, ...]:
    """Return the actor's tool-call policy ``inner`` with job admission outermost, the policy the loop runs.

    A managed job runs its call through ``inner`` again in the job's own task, on a copy of the call's session
    state, so the reply's state changes only when the reply reads the job's result. Without an ``actor``, whose
    calls never run as jobs, the loop runs ``inner`` as it is.
    """
    rest = tuple(inner)
    if actor is None:
        return rest

    async def admit(call: ToolCall, call_next: ToolNext) -> object:
        # Every call of a reply passes here, so the reply knows when it does nothing but wait on jobs.
        with counted_tool_call():
            if (call.function.registered_toolkit, call.function.name) == ("dynamic_tools", "tool_search"):
                # Search can itself run as a job, but it describes what its caller can do.
                with search_definition_projection(_definition_projector(actor)):
                    return await _admit(actor, rest, call, call_next)
            return await _admit(actor, rest, call, call_next)

    return (JobAdmission(admit), *rest)


def agent_tool_middleware(build: AgentBuild) -> tuple[ToolMiddleware, ...]:
    """Return what the loop runs around each of the build's calls: ``tool_policy``, admitted as ``tool_jobs``."""
    return with_job_admission(build.tool_jobs, build.tool_policy)


def _inline_workflow_control(call: ToolCall, *, depth: int) -> bool:
    if (call.function.registered_toolkit, call.function.name) != ("workflow", "workflow_write") or (
        call.arguments.get("action") not in ("steer", "amend", "skip")
    ):
        return False
    if depth > 0:
        msg = "Live workflow controls require the direct owner in the same conversation."
        raise ValueError(msg)
    if call.arguments.get(BACKGROUND_AFTER) is not None:
        msg = f"Omit {BACKGROUND_AFTER} for inline workflow controls."
        raise ValueError(msg)
    return True


async def _admit(actor: JobActor, inner: Sequence[ToolMiddleware], call: ToolCall, call_next: ToolNext) -> object:
    """Admit one call: run it here, as a managed job, or not at all when a job-gated call cannot become one."""
    scope = _job_scope()
    tool = actor.tools.get(call.function.name)
    job_call = (
        None if tool is None else JobCall(tool=tool, arguments=call.arguments, context=call.context, team=actor.team)
    )
    live_control = _inline_workflow_control(call, depth=actor.depth)
    service = read_service(call.function, call.arguments)
    # A call that asks for its approval as its job never runs without becoming one.
    job_approval = call.function.gate is ToolGate.JOB
    if scope is None or job_call is None:
        if service:
            raise ValueError(SERVICE_REQUIRES_MANAGED_CALL)
        if job_approval:
            raise ValueError(_UNASKABLE)
        authority = get_detached_requester_context()
        if scope is None and authority is not None and authority.job_host is not None:
            return await _admit_detached(actor, authority, inner, call, call_next, job_call)
        job_checkpoint()
        with _inline_worker_authority(call, job_call):
            check_current_execution_authority()
            return await _run_here(call_next, call.arguments, unassembled=job_call is None)
    mode = (
        "inline"
        if live_control
        else wait_mode(
            job_call.tool,
            depth=actor.depth,
            context=scope.context,
            inline_only=actor.inline_only,
        )
    )
    if service:
        if mode != "managed":
            raise ValueError(SERVICE_REQUIRES_MANAGED_CALL)
        toolkit = job_call.tool.toolkit
        if (
            (call.function.registered_toolkit, call.function.name) == ("shell", "run_shell_command")
            and scratch_workers_enabled(scope.context.runtime_paths)
            and isinstance(toolkit, SupportsPrimaryCallPlacement)
            and not toolkit.runs_on_primary(call.function.name, call.arguments)
        ):
            msg = "service=True is only supported for local shell calls in off-cluster scratch mode."
            raise ValueError(msg)
    if job_approval and mode != "managed":
        raise ValueError(_UNASKABLE)
    background_after = _wait_budget(call, mode=mode, depth=actor.depth, inline_only=actor.inline_only)
    owner = scope.context.execution_identity
    job_checkpoint()
    with authorized_tool_call(owner, job_call):
        # Access may change after the call was offered, as a reload that removed its toolkit does: the call fails.
        check_current_execution_authority()
        if mode != "managed":
            # A native call keeps its arguments, so a stray wait budget fails instead of running silently.
            arguments = application_arguments(
                call.arguments,
                offer_service=call.function.offer_service,
                strip_background_after=mode != "native",
            )
            return await _run_here(call_next, arguments, unassembled=False)
    return await _run_managed_call(
        inner,
        call.function,
        job_call,
        scope,
        owner,
        depth=actor.depth,
        background_after=background_after,
        service=service,
    )


def _inline_worker_authority(call: ToolCall, exact: JobCall | None) -> AbstractContextManager[None]:
    """Keep the native worker call's exact grant even when jobs are disabled."""
    owner = current_execution_identity()
    if (
        exact is not None
        and owner is not None
        and (call.function.registered_toolkit, call.function.name) == ("shell", "run_worker_command")
    ):
        return authorized_tool_call(owner, exact)
    return nullcontext()


async def _admit_detached(
    actor: JobActor,
    authority: DetachedRequesterContext,
    inner: Sequence[ToolMiddleware],
    call: ToolCall,
    call_next: ToolNext,
    job_call: JobCall | None,
) -> object:
    owner, turn = current_execution_identity(), _detached_turn(actor, authority)
    application_wait = _declares_background_after(call.function.parameters)
    managed = (
        not application_wait
        and turn is not None
        and job_call is not None
        and _detached_workflow(authority, job_call.tool)
        and call.arguments.get("action") in ("start", "resume")
    )
    background_after = None if application_wait else read_background_after(call.arguments, owned_execution=False)
    if background_after is not None and not managed:
        msg = "background_after is only supported for top-level managed workflow starts and resumes here."
        raise ValueError(msg)
    job_checkpoint()
    with (
        authorized_tool_call(owner, job_call)
        if turn is not None
        and owner is not None
        and job_call is not None
        and isinstance(job_call.tool.toolkit, JobTools)
        else _inline_worker_authority(call, job_call)
    ):
        check_current_execution_authority()
        if denial := check_turn_restrictions(
            authority.turn_restrictions,
            function=call.function,
            arguments=call.arguments,
            runtime_context=None,
        ):
            return turn_restrictions_refusal(call.function, denial)
        if not managed:
            return await _run_here(
                call_next,
                call.arguments
                if application_wait
                else application_arguments(call.arguments, offer_service=call.function.offer_service),
                unassembled=job_call is None,
            )
    assert owner is not None
    assert job_call is not None
    assert turn is not None
    return await _run_managed_call(
        inner,
        call.function,
        job_call,
        turn,
        owner,
        depth=0,
        background_after=background_after,
        service=False,
    )


def _wait_budget(call: ToolCall, *, mode: ToolWaitMode, depth: int, inline_only: bool) -> float | None:
    """Return how long the caller waits for this call's job, or raise ValueError for an unusable budget."""
    if mode == "native":
        return None
    if _declares_background_after(call.function.parameters):
        msg = (
            f"Tool {call.function.name!r} declares its own {BACKGROUND_AFTER} parameter. "
            "Rename it or add its toolkit to background_tool_jobs.exclude_toolkits."
        )
        raise ValueError(msg)
    background_after = read_background_after(
        call.arguments,
        owned_execution=mode == "inline" and (inline_only or job_owns_execution() or depth > 0),
    )
    if call.function.require_explicit_approval and background_after is not None:
        msg = f"{BACKGROUND_AFTER} is not supported for tools that require explicit approval"
        raise ValueError(msg)
    if call.function.controls_run and background_after is not None:
        msg = f"{BACKGROUND_AFTER} is not supported for tools that can stop the current model step"
        raise ValueError(msg)
    return background_after


async def _run_here(call_next: ToolNext, arguments: dict[str, Any], *, unassembled: bool) -> object:
    """Run a call in this task; inside a managed job, the job owns the synchronous leaves it starts.

    ``unassembled`` says the function comes from no toolkit MindRoom assembles, as the knowledge search, skill, and
    team delegation functions MindRoom adds beside them do; inside a job, such a function runs under its enclosing
    call's grant.
    """
    if not job_owns_execution():
        return await call_next(arguments)
    # A managed job keeps its resources until every synchronous leaf the call started finishes.
    with enclosing_grant() if unassembled else nullcontext():
        async with owned_sync_tool_completion(JOB_CALL_EXECUTOR):
            return await call_next(arguments)


def _detached(call: JobCall) -> JobCall:
    """Return the call a job runs: its application arguments, on copies of the run's session state and metadata.

    The state is live: a sync tool of the same batch may be changing it from its executor thread.
    """
    context = replace(
        call.context,
        session_state=session_state_snapshot(call.context.session_state),
        metadata=deepcopy(call.context.metadata),
        compaction_requests=None,
    )
    arguments = application_arguments(deepcopy(dict(call.arguments)), offer_service=call.tool.function.offer_service)
    return replace(call, arguments=arguments, context=context)


async def _call_job(
    inner: Sequence[ToolMiddleware],
    function: ToolFunction,
    job_call: JobCall,
    detached: JobCall,
    context: ToolRuntimeContext | None,
    runtime: ToolJobRuntime,
    owner: ToolExecutionIdentity,
    *,
    job_id: str,
) -> JobSpec:
    """Return the job one managed call runs as; a call refused before it runs fails with why.

    ``detached`` holds the call's application arguments on copies of its context: a tool's job runs it, and a toolkit
    that prepares its calls' jobs (``ManagedJobToolkit``) prepares this one from it in the reply, as a subagent call's
    toolkit prepares its child, so the job is known as that child from its start. A call whose function asks for its
    approval as its job's first phase (``ToolGate.JOB``) asks before it runs.
    """
    if isinstance(job_call.tool.toolkit, ManagedJobToolkit):
        job = await job_call.tool.toolkit.managed_job(
            function.name,
            dict(detached.arguments),
            job_id=job_id,
            runtime=runtime,
        )
        if isinstance(job, str):
            # Detached preparation can refuse before the operation's masking and hook scopes exist.
            if context is None and (authority := get_detached_requester_context()) is not None:
                job = await mask_given_secret_text(job, owner, authority.runtime_paths)
            raise _JobCallError(job)
        if job is not None:
            return job
    if context is None:
        msg = "This detached call cannot become a background job."
        raise _JobCallError(msg)
    # The job's state changes are read against the copy it starts from, so a key a sibling adds to the live state
    # after that copy never reads as deleted by this job.
    baseline = deepcopy(detached.context.session_state)
    # The reply making the call, so the job's card names it; a reply that shows no event yet has none to name.
    response_event_id = current_reply_event_id()

    async def ask_approval() -> ToolJobApproval:
        # The policy and approver current when the job asks decide, as for a paused reply.
        decision = await ask_tool_call_approval(
            runtime,
            job_id,
            detached,
            owner=owner,
            config=context.current_config,
            runtime_paths=context.runtime_paths,
            response_event_id=response_event_id,
        )
        # The function was built under the reply's placement, not the config that accepted this approval.
        if (
            decision.approved
            and decision.human_approved
            and (live := context.current_config) is not context.config
            and context.agent_name in live.agents
            and context.worker_target().thread_worker_key
            != replace(context, config=live).worker_target().thread_worker_key
        ):
            msg = "The thread worker placement changed while this tool job was awaiting approval; retry the request."
            raise PermissionError(msg)
        if decision.approved:
            runtime.finish_pre_execution_approval(job_id)
        return decision

    approval = ask_approval if function.gate is ToolGate.JOB else None
    return JobSpec(
        tool_name=function.name,
        toolkit_name=job_call.tool.toolkit_name,
        adapter={
            "run_id": job_call.context.run_id,
            "tool_call_id": job_call.context.call_id,
            "arguments": encode_tool_result(job_call.arguments),
            "origin": function_provenance(job_call.tool, job_call.arguments),
            "authority": dict(job_call.tool.authority),
        },
        operation=lambda: _run_operation(inner, function, detached, owner, baseline, approval),
        pre_execution_approval=approval is not None,
    )


@asynccontextmanager
async def _managed_admission(
    runtime: ToolJobRuntime,
    call: JobCall,
    job_id: str,
    legacy_id: str,
) -> AsyncIterator[str]:
    """Hold the selected ID's admission lock from job preparation through the runtime's answer."""
    job_id = runtime.admission_job_id(job_id, legacy_id=legacy_id)
    toolkit = call.tool.toolkit
    async with runtime.admission(job_id):
        if isinstance(toolkit, ManagedJobToolkit) and job_id != legacy_id and runtime.retained_job(job_id) is None:
            # LEGACY_COMPAT: Full-digest workflow reservations.
            # Legacy format: a 64-hex workflow reservation may outlive or predate its job row.
            # Last legacy release: v2026.12.351; this branch reserves new workflows with 16-hex job IDs.
            # Handling: hold both admission locks, current first, so recovery cannot delete either intent.
            # Coverage: tests/test_workflow_owner.py::test_pass_deletes_no_intent_whose_start_is_being_admitted_again
            # and tests/test_workflow_tool.py::test_replay_of_expired_resume_does_not_rerun_a_node.
            async with runtime.admission(legacy_id):
                if await toolkit.has_job_reservation(call.tool.function.name, call.arguments, job_id=legacy_id):
                    yield legacy_id
                    return
        yield job_id


async def _run_managed_call(  # noqa: C901, PLR0912, PLR0915 - Keep admission, its resource lease, and wait ownership together.
    inner: Sequence[ToolMiddleware],
    function: ToolFunction,
    job_call: JobCall,
    scope: _JobScope | DetachedJobTurn,
    owner: ToolExecutionIdentity,
    *,
    depth: int,
    background_after: float | None,
    service: bool,
) -> object:
    """Accept one call as a managed job, wait for it within the caller's budget, and return what it returned.

    ``function`` is the function the loop called, which a tool's job runs; a subagent call's job runs the child its
    toolkit prepares (``_call_job``). ``job_call`` holds the call's grant.
    """
    if isinstance(scope, _JobScope):
        turn = None
        context, runtime, resources = scope.context, scope.runtime, scope.resources
        source_event_id, source_kind, silent = context.membership_turn_id, context.source_kind, context.silent
    else:
        turn = scope
        context, runtime, resources = None, turn.session.runtime, current_execution_resources()
        source_event_id, source_kind, silent = turn.correlation_id, None, False
        if resources is None:
            msg = "Managed tool execution requires a live response resource scope"
            raise ValueError(msg)
    run_id, call_id = job_call.context.run_id, job_call.context.call_id
    if not run_id or not call_id:
        msg = "Managed tool execution requires an exact run and tool-call identity"
        raise ValueError(msg)
    # A nested call is not replayed: after a restart its lead continues in a new run.
    legacy_id = legacy_call_job_id(owner, run_id, uuid4().hex if depth else call_id)
    job_id = legacy_id[:JOB_ID_LENGTH]
    detached = _detached(job_call)
    # The reply records the call before its job starts, as an inline call's hooks do; the job body runs unrecorded.
    record_return = await record_call(function.name, dict(detached.arguments))
    admitter = asyncio.current_task()
    clock = asyncio.get_running_loop().time
    deadline = None if turn is None or not background_after else clock() + background_after
    claim = None
    handoffs: tuple[ToolCompleted, ...] = ()

    def seal_at_release() -> None:
        nonlocal handoffs
        if seal_shell_events is not None:
            handoffs = seal_shell_events()

    retained = False
    job: JobSpec | None = None
    reference: ExecutionResourceReference | None = None

    def stopped() -> bool:
        assert turn is not None
        return turn.frozen or (admitter is not None and admitter.cancelling() > 0)

    try:
        # Deliveries of one call take turns from preparing the job to the runtime's answer.
        with turn.admission() if turn is not None else nullcontext():
            if runtime is None:
                assert turn is not None
                runtime = await turn.session.runtime_for_admission()
            async with _managed_admission(runtime, detached, job_id, legacy_id) as job_id:
                job = await _call_job(
                    inner,
                    function,
                    job_call,
                    detached,
                    context,
                    runtime,
                    owner,
                    job_id=job_id,
                )
                if service:
                    job.adapter[SERVICE_ARGUMENT] = True
                reference = resources.acquire()
                span = current_span()
                # A workflow run's job is tied to no reply, so a later Stop of the reply that started it ends no run.
                reply = None if span is None or job.kind == "workflow" or depth else span
                reply_id = None if reply is None else reply.reply_id
                stop_order = None if reply is None else reply.reply.stop_receipt_order
                if depth and (lead := running_child_job_turn()) is not None:
                    job.adapter[PARENT_DELEGATION_ID_KEY] = lead.child.delegation_id
                    if (parent_id := current_job_id()) is not None and (parent := runtime.retained_job(parent_id)):
                        reply_id, stop_order = parent.reply_id, parent.reply_stop_order
                shell_events = (
                    managed_shell_events(job_id)
                    if is_shell_command(function.registered_toolkit, function.name)
                    else nullcontext()
                )
                try:
                    with shell_events as seal_shell_events:
                        _, claim = await runtime.start(
                            job_id,
                            tool_name=job.tool_name,
                            depth=depth,
                            kind=job.kind,
                            toolkit_name=job.toolkit_name,
                            source_event_id=source_event_id,
                            source_kind=source_kind,
                            silent=silent,
                            adapter=job.adapter,
                            owner=owner,
                            operation=partial(_releasing, reference, job.operation, function.name),
                            cancel=partial(_release_on_cancel, reference, job.cancel),
                            reattach=True,
                            # A Stop of the reply making the call refuses the job every later approval, and a stopped span
                            # starts none.
                            reply_id=reply_id,
                            reply_stop_order=stop_order,
                            span_stopped=stopped
                            if turn is not None
                            else None
                            if span is None or depth
                            else span.stopped,
                            # Only the service default has no work allowance in which to evaluate the approval policy.
                            pre_execution_approval=service and background_after is None and job.pre_execution_approval,
                            progress_revision=job.progress_revision,
                        )
                except BaseException:
                    if job.refused is not None:
                        # No job has this ID, so nothing owns what preparing it wrote: a refused or cancelled start
                        # checks and takes it back inside one shielded task, holding the lock until it is gone.
                        await run_coroutine_until_complete(_undo_refused_job(runtime, job_id, job.refused))
                    raise
        binding = (
            None
            if turn is None
            else await runtime.wait_for_workflow_binding(job_id, deadline=deadline, release=turn.binding_released)
        )
        if binding is not None and (
            ("workflow" in binding.adapter and not background_after)
            or ("workflow" not in binding.adapter and not binding.is_terminal)
        ):
            # Omitted/zero hands off any bound run, even if it finished during admission. A deadline
            # or steering before binding hands off only the job ID; no run is promised yet.
            assert job.handle is not None
            result = ToolReceiptText(job.handle(binding))
        else:
            observation = running_child_run() if depth else None
            steering = None if observation is None else observation.steering
            waited = await runtime.wait(
                job_id,
                owner=owner,
                depth=depth,
                timeout=background_after if deadline is None else max(0.0, deadline - clock()),
                claim=claim,
                approval_timeout=current_approval_wait_timeout(),
                work_timeout=_default_wait(function, job_kind=job.kind, service=service)
                if background_after is None
                else None,
                pause_on_human_wait=pause_current_active_run,
                release=turn.released if turn is not None else None if steering is None else steering.released,
                on_release=seal_at_release if seal_shell_events is not None else None,
            )
            if waited.claim is None:
                if binding is not None and "workflow" not in binding.adapter:
                    # A simultaneous redelivery already owns this failure's claim.
                    result = ToolOutcome(content=binding.result or "Workflow admission failed.", is_error=True)
                else:
                    result = ToolReceiptText(waited.handle(job.handle))
            else:
                output = None
                if turn is not None and (policy := function.output_file_policy) is not None:
                    output = ToolOutputFileRequest(policy, function.name, path=None)
                result, retained = await _deliver_inline_outcome(runtime, waited.job, waited.claim, job_call, output)
        # A released wait's call returned its job handle, which names the job a restart's account points to. A
        # failed call is recorded as failed, with the text the model reads.
        if reply is not None and handoffs:
            await reply.record_shell_handoffs(handoffs)
        await record_return(result)
    except Exception as failure:
        # The call fails with what ended it, as the model reads it, such as the runtime refusing the job or this
        # caller's wait for it, which fails the call, not the reply's run. A cancelled call stays started, since its
        # job may still take effect.
        await record_return(ToolOutcome(content=failure_text(failure), is_error=True))
        raise
    finally:
        admitted = job is not None and runtime is not None and runtime.owns_execution(job_id, job.adapter)
        try:
            if not retained and runtime is not None:
                await runtime.release_wait(job_id, claim)
        finally:
            if reference is not None and not admitted:
                await reference.release()
    return result


async def _deliver_inline_outcome(
    runtime: ToolJobRuntime,
    job: BackgroundJob,
    claim: JobClaim,
    job_call: JobCall,
    output: ToolOutputFileRequest | None,
) -> tuple[object, bool]:
    """Auto-save the delivery, not the retained payload; keep the report available if delivery fails."""
    staging = None if output is None else StagedConsumptions(job_call)
    try:
        value, payload = await consume_tool_job(
            runtime,
            job,
            claim,
            job_call=job_call,
            returned_inline=True,
            staging=staging,
        )
        result = job_outcome(job, value, payload)
        if output is None or staging is None:
            return result, True
        finalized = await finalize_tool_output_file_async(output, result)
        delivered = output_delivery_succeeded(result, finalized)
        if delivered:
            await staging.commit()
        return finalized, delivered
    finally:
        if staging is not None:
            await staging.release()


async def _undo_refused_job(
    runtime: ToolJobRuntime,
    job_id: str,
    refused: Callable[[], Awaitable[object]],
) -> None:
    """Undo prepared side effects when *runtime* holds no job for *job_id*."""
    try:
        exists = await runtime.has_job(job_id)
    except Exception:
        logger.exception("Tool job existence check failed during refusal cleanup; skipping refusal", job_id=job_id)
        return
    if not exists:
        await refused()


async def _release_on_cancel(
    reference: ExecutionResourceReference,
    cancel: Callable[[BackgroundJob], Awaitable[BackgroundOutcome | None]] | None,
    job: BackgroundJob,
) -> BackgroundOutcome | None:
    """Also release a reference whose cancelled task never took its first step."""
    try:
        return None if cancel is None else await cancel(job)
    finally:
        await reference.release()


async def _releasing(
    reference: ExecutionResourceReference,
    operation: Callable[[], Awaitable[BackgroundOutcome]],
    tool_name: str,
) -> BackgroundOutcome:
    """Run a job's operation, then release the caller's resources it held, whatever the operation returned."""
    try:
        return await operation()
    finally:
        try:
            await reference.release()
        except asyncio.CancelledError:
            # Resource release drains before propagating cancellation. Preserve
            # the operation's outcome (or its original exception) after that drain.
            pass
        except Exception:
            logger.exception("Tool execution resource cleanup failed", tool_name=tool_name)


type _AskApproval = Callable[[], Awaitable[ToolJobApproval]]


async def _run_operation(
    inner: Sequence[ToolMiddleware],
    function: ToolFunction,
    call: JobCall,
    owner: ToolExecutionIdentity,
    baseline: dict[str, Any],
    approval: _AskApproval | None,
) -> BackgroundOutcome:
    """Run a managed call as its job: its approval first when it asks for one, then the call, then its saved outcome."""
    if approval is not None:
        decision = await approval()
        if not decision.approved:
            return BackgroundOutcome("denied", denial_note_for(decision.reason))
        if decision.human_approved or decision.approved_worker_digest is not None:
            call = replace(
                call,
                context=replace(
                    call.context,
                    human_approved=decision.human_approved,
                    approved_worker_digest=decision.approved_worker_digest,
                    worker_approval_options=decision.worker_approval_options,
                ),
            )
    with authorized_tool_call(owner, call):
        job_checkpoint()
        check_current_execution_authority()
        async with owned_sync_tool_completion(JOB_CALL_EXECUTOR):
            result = await run_tool_call(function, call.arguments, call.context, middleware=inner)
        # Shell file receipts (even failed redirects) and explicitly tailed output are not complete shell text.
        # A named-worker result can also contain placement metadata alongside its text.
        preview_safe = (
            function.registered_toolkit == "shell"
            and function.name == SHELL_FUNCTION
            and normalize_output_path_argument(call.arguments.get(OUTPUT_PATH_ARGUMENT)) is None
            and call.arguments.get("tail") is None
            and _plain_shell_output(result.value)
        )
        encoding = asyncio.create_task(
            asyncio.to_thread(_saved_outcome, result, baseline, call.context.session_state, preview_safe=preview_safe),
        )
        try:
            return await wait_for_future_until_complete(encoding)
        except asyncio.CancelledError:
            # The tool already returned; stopping its serializer must not erase that outcome.
            return encoding.result()


def _plain_shell_output(value: object) -> bool:
    """Recognize native shell text (including nonzero exits), not a file/handle receipt or tool diagnostic."""
    if isinstance(value, ToolOutcome) and (value.saved_output is not None or value.counts_as_tool_failure):
        return False
    text = value.content if isinstance(value, ToolOutcome) else value
    return isinstance(text, str) and not isinstance(text, ToolReceiptText)


def _saved_outcome(
    result: CallResult,
    baseline: dict[str, Any],
    state: dict[str, Any],
    *,
    preview_safe: bool,
) -> BackgroundOutcome:
    """Encode a finished call's outcome with the session-state changes it made, off the event loop.

    It fails when it raised, or when the policy answered it with a failed outcome, as for a call a plugin hook declined.
    """
    failure = None if result.succeeded else result.failure_text
    counts_as_tool_failure = (
        result.value.counts_as_tool_failure if failure is not None and isinstance(result.value, ToolOutcome) else True
    )
    value: Any = (
        result.value
        if failure is None
        else replace(result.value, content=failure)
        if isinstance(result.value, ToolValue) and any(result.value.media())
        else result.value.saved_output
        if isinstance(result.value, ToolOutcome) and result.value.saved_output is not None
        else None
    )
    try:
        payload = ToolResultPayload(
            value=value,
            state_delta=session_state_delta(baseline, state),
            error=failure,
            counts_as_tool_failure=counts_as_tool_failure,
            inspectable_shell_preview=preview_safe,
        )
        encoded = encode_result_payload(payload)
    except Exception as error:
        # Whatever fails here fails after the call ran, so its lost result must not read as a call that did not
        # take effect.
        reason = failure_text(error)
        return BackgroundOutcome(
            "failed",
            f"The call ran, but its result could not be saved ({reason}). Its effects stand: do not call it again.",
        )
    return BackgroundOutcome(
        "completed" if failure is None else "failed",
        result=failure if failure is not None else value.content if isinstance(value, ToolValue) else str(value),
        result_payload=encoded,
    )


__all__ = [
    "JobActor",
    "agent_tool_middleware",
    "approval_can_run_as_job",
    "assembled_job_tools",
    "bind_inline_call_authority",
    "job_definitions_hook",
    "offered_definitions",
    "wait_mode",
    "with_job_admission",
]
