"""Qualified tools bound to one live agent turn, independent of presentation.

The catalog lock serializes materialization and admission, and stays held for
run controls until their caller can fence subsequent dispatch.
Authorization and durable continuation remain responsibilities of the turn owner.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import wraps
from typing import TYPE_CHECKING, Any, Literal

from mindroom.agent_cli.shell_contract import SHELL_FUNCTION
from mindroom.agent_loop.spec import UnstoredSession
from mindroom.ai_policy import current_ai_policy_scope, rebind_ai_policy_scope
from mindroom.llm.events import ReportedCall
from mindroom.llm.runs import RunRequirement
from mindroom.runtime_resolution import resolve_agent_execution
from mindroom.tool_jobs.control import job_owns_execution
from mindroom.tool_system.dedicated_threads import JOB_CALL_EXECUTOR
from mindroom.tool_system.invocation import CallResult, model_tool_outcome, run_tool_call
from mindroom.tool_system.progress import structured_result_requested
from mindroom.tool_system.runtime_context import (
    DetachedToolRuntime,
    note_call_refusal,
    tool_execution_scope,
)
from mindroom.tool_system.tool_access import (
    InvalidToolArgumentsError,
    ToolKey,
    UnknownToolError,
    validate_tool_arguments,
)
from mindroom.tool_system.tool_function import (
    EXPLICIT_CONFIRMATION_APPROVAL_TYPE,
    POLICY_CONFIRMATION_APPROVAL_TYPE,
    ToolGate,
    ToolOutcome,
    check_turn_restrictions,
    close_toolkits,
    connect_toolkits,
    turn_restrictions_refusal,
)
from mindroom.tool_system.tool_hooks import owned_sync_tool_completion
from mindroom.tool_system.toolkit_run_state import (
    InitialToolkitState,
    ToolkitRunState,
    snapshot_toolkit_states,
)
from mindroom.workers.named import named_workers_refusal
from mindroom.workers.placements import placement_for_session

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence

    from mindroom.agent_loop.spec import RunContext
    from mindroom.ai_policy import AIPolicyScope
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.llm.runs import RunRecord
    from mindroom.session_storage.store import ConversationStore
    from mindroom.session_storage.types import ConversationSession
    from mindroom.tool_system.invocation import ToolMiddleware
    from mindroom.tool_system.runtime_context import ToolExecutionContext, ToolRuntimeContext
    from mindroom.tool_system.tool_function import AdaptedToolkit, ToolFunction, ToolkitClose, ToolValue
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget, ToolExecutionIdentity

_INNER: ContextVar[bool] = ContextVar("cli_inner_dispatch", default=False)


def cli_dispatch_active() -> bool:
    """Return whether a CLI-dispatched tool call is executing in this context."""
    return _INNER.get()


@contextmanager
def cli_dispatch_scope(*, active: bool = True) -> Iterator[None]:
    """Mark a CLI-dispatched tool call, or mask the marker when starting a separate response."""
    token = _INNER.set(active)
    try:
        yield
    finally:
        _INNER.reset(token)


@dataclass(frozen=True, slots=True)
class DeferredAgentToolkit:
    """Metadata and the owning turn's normal factory; listing never calls it.

    Factory includes normal configuration, filtering, approval policy, and adaptation to the tools the loop runs.
    """

    name: str
    description: str
    materialize: Callable[[], Awaitable[AdaptedToolkit]]
    checkpoints_run_state: bool = False
    initial_snapshot: Callable[[], Mapping[str, Any] | None] | None = None


@dataclass(frozen=True, slots=True)
class PreparedAgentToolBinding:
    """A prepared function, the catalog owning its exact live agent turn, and its toolkit's instructions."""

    key: ToolKey
    function: ToolFunction
    catalog: PreparedAgentToolCatalog = field(repr=False)
    instructions: tuple[str, ...]

    @property
    def approval_toolkit(self) -> str:
        """Return the toolkit an approval of this function's calls names: its authored toolkit, ``agent`` if generated.

        It differs from the toolkit this binding is reached under for an implied or preset tool. A resumed approval
        rebuilds the agent with that toolkit attached and finds the function's binding by it (``approved_binding``).
        """
        return self.function.toolkit or "agent"


@dataclass(frozen=True, slots=True)
class AgentToolCallStep:
    """A CLI call started or ended, with the call as reported then; an ended call carries its result and error flag.

    ``continuation_required`` ends a call after which the run stops, so the next attempt runs with what it did.
    """

    kind: Literal["started", "continuation_required", "completed"]
    key: ToolKey
    call: ReportedCall
    saved_output: dict[str, object] | None = None
    counts_as_tool_failure: bool = True
    structured: CallResult | None = None


@dataclass(frozen=True, slots=True)
class AgentToolCallWaiting:
    """A CLI call that waits for ``requirement``: a person's confirmation or its execution elsewhere."""

    requirement: RunRequirement


@dataclass(frozen=True, slots=True)
class AgentToolCallMedia:
    """The media a CLI call returned beside its text, without the programmatic payload."""

    media: ToolValue


type AgentToolCallEvent = AgentToolCallStep | AgentToolCallWaiting | AgentToolCallMedia


class UnknownToolkitError(UnknownToolError):
    """A toolkit is absent; only an authorizing caller may supply a suggestion."""

    def __init__(self, toolkit: str, *, suggestion: str | None = None) -> None:
        self.toolkit = toolkit
        message = f"No toolkit {toolkit!r}"
        if suggestion is not None:
            message += f"; did you mean {suggestion!r}?"
        super().__init__(message)


class AmbiguousToolkitError(UnknownToolError):
    """A toolkit-only selector cannot resolve to a single function."""

    def __init__(self, toolkit: str, keys: tuple[ToolKey, ...]) -> None:
        self.keys = tuple(sorted(keys, key=lambda key: key.function))
        functions = ", ".join(key.function for key in self.keys)
        super().__init__(f"Toolkit {toolkit!r} has multiple functions: {functions}; specify TOOLKIT.FUNCTION")


@dataclass
class PreparedAgentToolCatalog:
    """One turn's catalog of the agent's tools, each under the registered tool it comes from.

    Tools run under ``authority``: the agent's Matrix runtime or its headless requester and identity.
    ``run`` is the turn's run identity, whose session holds the state its calls share and receives the catalog's
    checkpoints and delegations; ``store`` is the store they write, and ``record`` is the run itself once known: the live run after its first
    tool batch is planned, or the stored run a recovery continues. ``middleware`` is the build's tool-call policy,
    which every call runs through, and ``max_tool_calls_per_turn`` bounds the calls of one turn. The toolkits it
    connects, the ones a run reaches only through it and every deferred toolkit it materializes, stay connected until
    it closes.
    """

    run: RunContext
    authority: ToolExecutionContext
    store: ConversationStore | None
    middleware: Sequence[ToolMiddleware]
    max_tool_calls_per_turn: int | None
    record: RunRecord | None = None
    enclosing_tool: str = SHELL_FUNCTION
    allow_team_member: bool = False
    _ai_policy_scope: AIPolicyScope | None = field(default_factory=current_ai_policy_scope, init=False)
    _bindings: dict[ToolKey, PreparedAgentToolBinding] = field(default_factory=dict, init=False)
    _deferred: dict[str, DeferredAgentToolkit] = field(default_factory=dict, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _call_count: int = field(default=0, init=False)
    _active_calls: int = field(default=0, init=False)
    _idle: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    _closed: bool = field(default=False, init=False)
    _closes: list[ToolkitClose] = field(default_factory=list, init=False)

    _checkpoints: dict[str, ToolkitRunState] = field(default_factory=dict, init=False)
    _restored_states: InitialToolkitState | None = field(default=None, init=False)

    @property
    def _has_deferred_checkpoints(self) -> bool:
        return any(toolkit.checkpoints_run_state for toolkit in self._deferred.values())

    @property
    def has_deferred_toolkits(self) -> bool:
        """Whether any toolkit is still waiting to be bound."""
        return bool(self._deferred)

    @property
    def has_stateful_toolkits(self) -> bool:
        """Whether this catalog holds local run state, including toolkits not yet bound."""
        states = self._restored_states.states if self._restored_states is not None else None
        return bool(
            self._checkpoints
            or self._has_deferred_checkpoints
            or (states is not None and any(name in states for name in self._deferred)),
        )

    def restore_run_state(self, states: Mapping[str, Any] | None) -> None:
        """Restore eager toolkits and hold deferred state until an approved call or a Bash CLI call binds it."""
        self.restore_initial_state(InitialToolkitState(None if states is None else dict(states)))

    def restore_initial_state(self, state: InitialToolkitState) -> None:
        """Restore a continuation's eager toolkits and carry its state and refusal until deferred binds."""
        state.restore(self._checkpoints.values())
        self._restored_states = state

    def has_refused_run_state(self) -> bool:
        """Whether a bound toolkit refused restore or deferred toolkits must fail closed on bind."""
        return any(checkpoint.is_refused() for checkpoint in self._checkpoints.values()) or (
            self.has_deferred_toolkits and self._restored_states is not None and self._restored_states.is_refused
        )

    def capture_initial_state(self) -> InitialToolkitState | None:
        """Carry a checkpoint (even an empty one) if a toolkit could hold state."""
        if not (self.has_stateful_toolkits or self.has_deferred_toolkits):
            return None
        checkpoint = ToolkitRunState(None, self.snapshot_run_state, self.restore_run_state, self.has_refused_run_state)
        return InitialToolkitState.capture((checkpoint,))

    def snapshot_run_state(self) -> dict[str, Any] | None:
        """Carry state of both bound and still-deferred toolkits through a checkpoint."""
        if not (self.has_stateful_toolkits or self.has_deferred_toolkits):
            return None
        if self._restored_states is not None:
            states = self._restored_states.states
            if states is None and self.has_deferred_toolkits:
                return None
            deferred_states = {name: states[name] for name in self._deferred if states is not None and name in states}
        else:
            deferred_states = {
                toolkit.name: snapshot
                for toolkit in self._deferred.values()
                if toolkit.initial_snapshot is not None and (snapshot := toolkit.initial_snapshot()) is not None
            }
        return {**deferred_states, **(snapshot_toolkit_states(self._checkpoints.values()) or {})}

    def __post_init__(self) -> None:
        """Refuse a run outside a stored session, since the catalog's checkpoints and delegations write its session."""
        if isinstance(self.run.session, UnstoredSession):
            msg = "A tool catalog needs a run that belongs to a session"
            raise TypeError(msg)
        if isinstance(context := self.authority, DetachedToolRuntime):
            identity = context.execution_identity
            if (
                identity.channel != "headless"
                or identity.room_id is not None
                or identity.agent_name not in context.config.agents
                or identity.requester_id != context.requester_id
                or self.run.user_id != context.requester_id
                or not identity.session_id
                or identity.session_id != self.run.session_id
            ):
                msg = "Detached tool catalog requires its authenticated headless requester"
                raise ValueError(msg)
        self._idle.set()

    @property
    def runtime_context(self) -> ToolRuntimeContext | None:
        """Return the catalog's Matrix context, if any."""
        return None if isinstance(self.authority, DetachedToolRuntime) else self.authority

    @property
    def agent_name(self) -> str:
        """Return the configured agent whose tools this catalog holds."""
        return self.effective_execution_identity.agent_name

    @property
    def config(self) -> Config:
        """Return the config snapshot under which the tools were prepared."""
        return self.authority.config

    @property
    def runtime_paths(self) -> RuntimePaths:
        """Return the paths of the runtime this catalog belongs to."""
        return self.authority.runtime_paths

    @property
    def effective_execution_identity(self) -> ToolExecutionIdentity:
        """Return the trusted identity of the agent's run."""
        return self.authority.execution_identity

    def worker_target(self) -> ResolvedWorkerTarget:
        """Resolve the bound agent's current routing, including any session-specific placement."""
        identity = self.effective_execution_identity
        target = resolve_agent_execution(
            identity.agent_name,
            self.config,
            self.runtime_paths,
            execution_identity=identity,
        ).worker_target
        return replace(target, placement=placement_for_session(identity.session_id))

    @contextmanager
    def tool_scope(self) -> Iterator[None]:
        """Rebind this catalog's authority without manufacturing a Matrix conversation."""
        with tool_execution_scope(self.authority), rebind_ai_policy_scope(self._ai_policy_scope):
            yield

    @property
    def session(self) -> ConversationSession:
        """Return the session the turn's run belongs to, which the catalog's checkpoints and delegations write."""
        session = self.run.session
        assert not isinstance(session, UnstoredSession)
        return session

    def owns(self, binding: PreparedAgentToolBinding) -> bool:
        """Check the exact prepared binding, including its live catalog lifetime."""
        return not self._closed and self._bindings.get(binding.key) is binding

    @asynccontextmanager
    async def dispatch(
        self,
        binding: PreparedAgentToolBinding,
        authorize: Callable[[], Awaitable[None]] | None,
        *,
        exclusive: bool = True,
        admit: Callable[[], AgentToolCallStep | AgentToolCallWaiting | None] | None = None,
    ) -> AsyncIterator[AgentToolCallStep | AgentToolCallWaiting | None]:
        """Run ``admit`` under the authority gate; yield its early event, if any, while pinning the catalog."""
        async with self._lock:
            self._check_binding(binding)
            if authorize is not None:
                await authorize()
                self._check_binding(binding)
            early = admit() if admit is not None else None
            self._active_calls += 1
            self._idle.clear()
            if exclusive:
                try:
                    yield early
                finally:
                    self._leave_active()
                return
        try:
            yield early
        finally:
            self._leave_active()

    def _check_binding(self, binding: PreparedAgentToolBinding) -> None:
        self._check_open()
        if not self.owns(binding):
            msg = "Stale Agent tool binding"
            raise ValueError(msg)

    def _leave_active(self) -> None:
        self._active_calls -= 1
        if not self._active_calls:
            self._idle.set()

    def add_deferred(self, toolkit: DeferredAgentToolkit) -> None:
        """Register metadata before dispatch; reject reserved or duplicate owners."""
        self._check_open()
        if toolkit.name == "agent":
            msg = "The agent toolkit namespace is reserved for generated functions"
            raise ValueError(msg)
        if toolkit.name in self._deferred or any(key.toolkit == toolkit.name for key in self._bindings):
            msg = f"Duplicate toolkit: {toolkit.name}"
            raise ValueError(msg)
        self._deferred[toolkit.name] = toolkit

    def _check_open(self) -> None:
        if self._closed:
            msg = "Agent tool catalog is closed"
            raise RuntimeError(msg)

    async def prepare(
        self,
        toolkits: Sequence[AdaptedToolkit],
        *,
        include: Callable[[ToolFunction], bool] | None = None,
    ) -> None:
        """Bind the run's functions under the registered tool each comes from; skip functions ``include`` rejects.

        ``toolkits`` are a run's, which offer each function name once. A function that names no toolkit was
        generated for the agent, such as the knowledge search and the skill readers, and is reached as ``agent``.
        """
        async with self._lock:
            self._check_open()
            for toolkit in toolkits:
                self._prepare(
                    toolkit,
                    [function for function in toolkit.functions if include is None or include(function)],
                )

    async def connect(self, toolkits: Sequence[AdaptedToolkit]) -> None:
        """Connect the toolkits among ``toolkits`` that hold a connection for one run, until the catalog closes.

        A run that offers only Bash reaches its agent's toolkits through this catalog, so the catalog connects them.
        """
        async with self._lock:
            self._check_open()
            await connect_toolkits(toolkits, self._closes)

    def _prepare(
        self,
        toolkit: AdaptedToolkit,
        functions: Sequence[ToolFunction],
        namespace: str | None = None,
    ) -> None:
        """Bind ``functions`` of ``toolkit`` under ``namespace``, or each under its registered tool, ``agent`` for none."""
        bindings: dict[ToolKey, PreparedAgentToolBinding] = {}
        instructions = (toolkit.guidance,) if toolkit.guidance else ()
        for function in functions:
            if function.direct_only:
                continue
            if namespace is None and function.registered_toolkit == "agent":
                msg = "The agent toolkit namespace is reserved for generated functions"
                raise ValueError(msg)
            key = ToolKey(namespace or function.registered_toolkit or "agent", function.name)
            if key in bindings or key in self._bindings:
                msg = f"Duplicate qualified tool: {key.toolkit}.{key.function}"
                raise ValueError(msg)
            bindings[key] = PreparedAgentToolBinding(key, function, self, instructions)
        # Nothing is recorded until every function is bound, so a refused toolkit leaves the catalog unchanged.
        self._bindings.update(bindings)
        if (checkpoint := toolkit.run_state) is not None and checkpoint.key is not None:
            self._checkpoints[checkpoint.key] = checkpoint

    def bindings(self) -> tuple[PreparedAgentToolBinding, ...]:
        """Return the bindings prepared so far, for a check over the whole prepared surface."""
        self._check_open()
        return tuple(self._bindings.values())

    def metadata(self, toolkit: str | None = None) -> list[dict[str, object]]:
        """Return discovery records without preparing deferred schemas."""
        self._check_open()
        records: list[dict[str, object]] = [
            {"toolkit": key.toolkit, "function": key.function, "description": binding.function.description or ""}
            for key, binding in self._bindings.items()
            if toolkit is None or key.toolkit == toolkit
        ]
        records.extend(
            {"toolkit": item.name, "description": item.description, "deferred": True}
            for item in self._deferred.values()
            if toolkit is None or item.name == toolkit
        )
        return records

    def prepared_keys(self, toolkit: str) -> tuple[ToolKey, ...]:
        """Return the already-prepared function keys for this toolkit without loading it."""
        self._check_open()
        return tuple(key for key in self._bindings if key.toolkit == toolkit)

    def is_deferred(self, toolkit: str) -> bool:
        """Check whether a toolkit still needs materialization."""
        self._check_open()
        return toolkit in self._deferred

    def _lookup_binding(self, key: ToolKey | str) -> PreparedAgentToolBinding:
        if isinstance(key, str):
            matches = self.prepared_keys(key)
            if len(matches) == 1:
                return self._bindings[matches[0]]
            if not matches:
                raise UnknownToolkitError(key)
            raise AmbiguousToolkitError(key, matches)
        binding = self._bindings.get(key)
        if binding is None:
            functions = sorted(known.function for known in self._bindings if known.toolkit == key.toolkit)
            if not functions:
                raise UnknownToolkitError(key.toolkit)
            msg = f"Toolkit {key.toolkit!r} has no function {key.function!r}; its functions: {', '.join(functions)}"
            raise UnknownToolError(msg)
        return binding

    async def bind(
        self,
        key: ToolKey | str,
        *,
        check_current: Callable[[], None] | None = None,
    ) -> PreparedAgentToolBinding:
        """Materialize one deferred toolkit once, under the owning turn's context."""
        self._check_open()
        if check_current is not None:
            check_current()
        toolkit_name = key if isinstance(key, str) else key.toolkit
        # Already-prepared toolkits do not need the execution lock; a deferred toolkit stays in ``_deferred`` across
        # its materialization awaits and is deleted synchronously right after ``_prepare`` populates ``_bindings``.
        if toolkit_name not in self._deferred:
            return self._lookup_binding(key)
        async with self._lock:
            self._check_open()
            if check_current is not None:
                check_current()
            deferred = self._deferred.get(toolkit_name)
            if deferred is not None:
                with self.tool_scope():
                    toolkit = await deferred.materialize()
                if (state := self._restored_states) is not None and (checkpoint := toolkit.run_state) is not None:
                    restored = state.states
                    # A trusted snapshot can omit a flagless toolkit that was not bound in the previous run.
                    if (
                        restored is None
                        or state.is_refused
                        or deferred.checkpoints_run_state
                        or deferred.name in restored
                    ):
                        state.restore((checkpoint,))
                with rebind_ai_policy_scope(self._ai_policy_scope):
                    await connect_toolkits((toolkit,), self._closes)
                # A deferred toolkit's functions are reached under the name it was listed under, which an agent's
                # build gives as the registered tool they come from.
                self._prepare(toolkit, toolkit.functions, deferred.name)
                del self._deferred[toolkit_name]
            return self._lookup_binding(key)

    def approved_binding(self, toolkit: str, function: str) -> PreparedAgentToolBinding:
        """Return the binding of ``function`` whose calls an approval naming ``toolkit`` approves.

        A resumed approval names the toolkit it approved (``approval_toolkit``), which its rebuilt agent attaches,
        so the function is bound here already, under the registered tool it comes from.
        """
        self._check_open()
        binding = next(
            (
                binding
                for binding in self._bindings.values()
                if binding.key.function == function and binding.approval_toolkit == toolkit
            ),
            None,
        )
        if binding is None:
            msg = f"No function {function!r} approved under toolkit {toolkit!r}"
            raise UnknownToolError(msg)
        return binding

    async def close(self) -> None:
        """Refuse new work and join active calls before closing connected toolkits."""
        self._closed = True
        await self._idle.wait()
        async with self._lock:
            # Each binding refers back to the catalog, so a closed catalog lets go of them, before a toolkit's close can
            # fail: refcounting then frees the turn's functions once the catalog is dropped.
            self._bindings.clear()
            await close_toolkits(self._closes)


def _failure(
    binding: PreparedAgentToolBinding,
    call_id: str,
    arguments: dict[str, object],
    message: str,
) -> AgentToolCallStep:
    call = ReportedCall(call_id, binding.key.function, arguments, result=message, is_error=True)
    return AgentToolCallStep("completed", binding.key, call)


def _invalid_arguments_reason(
    binding: PreparedAgentToolBinding,
    arguments: dict[str, object],
) -> str | None:
    """Explain an explicitly requested but unavailable named worker without opening the shell's schema."""
    if (
        binding.key == ToolKey("shell", SHELL_FUNCTION)
        and not {"worker", "resource_profile", "sandbox", "mount_dir", "mount_read_only"}.isdisjoint(arguments)
        and "worker" not in binding.function.parameters.get("properties", {})
    ):
        catalog = binding.catalog
        reason = named_workers_refusal(catalog.agent_name, catalog.config, catalog.runtime_paths)
        # A CLI call reports this as a named-worker refusal, as it does one its shell raises.
        note_call_refusal()
        return reason or "Named workers need a shell that runs in a worker."
    return None


def _check_resolves(
    requirement: RunRequirement,
    binding: PreparedAgentToolBinding,
    call_id: str,
    arguments: dict[str, object],
) -> None:
    """Refuse a decision unless it is a confirmation of exactly this call to this function.

    The function as offered now must still run in the loop, and confirm, if at all, as the call paused for.
    """
    execution = requirement.tool_execution
    paused_for = ToolGate.POLICY if execution.approval_type == POLICY_CONFIRMATION_APPROVAL_TYPE else ToolGate.CONFIRM
    if (
        execution.tool_call_id != call_id
        or execution.tool_name != binding.key.function
        or json.dumps(execution.tool_args, sort_keys=True, allow_nan=False)
        != json.dumps(arguments, sort_keys=True, allow_nan=False)
        or execution.requires_confirmation is not True
        or (
            binding.function.require_explicit_approval
            and execution.approval_type != EXPLICIT_CONFIRMATION_APPROVAL_TYPE
        )
        or not requirement.is_resolved()
        or requirement.confirmation is None
        or binding.function.gate not in (None, ToolGate.JOB, paused_for)
    ):
        msg = "Approval does not resolve this exact prepared call"
        raise ValueError(msg)


def execute_agent_tool_call(
    binding: PreparedAgentToolBinding,
    call_id: str,
    arguments: dict[str, object],
    *,
    authorize: Callable[[], Awaitable[None]] | None = None,
    requirement: RunRequirement | None = None,
    validation_parameters: Mapping[str, object] | None = None,
) -> AsyncIterator[AgentToolCallEvent]:
    """Execute a prepared call without a provider request or transcript insertion.

    Caller must authorize immediately before dispatch. Waiting and continuation
    events require the response owner's control adapter; never bypass pause checks.
    Closing/cancelling waits for the synchronous leaves a call started before releasing the catalog.
    Validation and argument-error hints use the binding schema unless the caller supplies its own projection.
    """
    return _execute_agent_tool_call(
        binding,
        call_id,
        arguments,
        authorize=authorize,
        requirement=requirement,
        validation_parameters=validation_parameters,
    )


def execute_agent_shell_call(
    binding: PreparedAgentToolBinding,
    call_id: str,
    arguments: dict[str, object],
    *,
    shell_leaf: Callable[[dict[str, object]], Awaitable[object]],
    authorize: Callable[[], Awaitable[None]] | None = None,
    requirement: RunRequirement | None = None,
) -> AsyncIterator[AgentToolCallEvent]:
    """Keep canonical hooks and pauses while letting other calls use the catalog.

    Only the response owner supplies this leaf, which runs the binding's own shell
    function, so CLI calls from inside the command can use the catalog meanwhile.
    """
    if binding.key.function != SHELL_FUNCTION:
        msg = "Shell leaf replacement requires the canonical shell function"
        raise ValueError(msg)
    return _execute_agent_tool_call(
        binding,
        call_id,
        arguments,
        shell_leaf=shell_leaf,
        authorize=authorize,
        requirement=requirement,
    )


def _admit_call(
    binding: PreparedAgentToolBinding,
    call_id: str,
    arguments: dict[str, object],
    requirement: RunRequirement | None,
    validation_parameters: Mapping[str, object] | None,
) -> AgentToolCallStep | AgentToolCallWaiting | None:
    """Validate, plan, and charge the call under the catalog's admission lock."""
    catalog = binding.catalog
    if requirement is not None:
        _check_resolves(requirement, binding, call_id, arguments)
        if not requirement.confirmation:
            return _failure(binding, call_id, arguments, requirement.denial_note)
    try:
        if validation_parameters is None:
            validate_tool_arguments(binding.function, arguments)
        else:
            nullable = binding.function.nullable_optional_parameters
            validate_tool_arguments(validation_parameters, arguments, nullable_optional_parameters=nullable)
    except InvalidToolArgumentsError as exc:
        return _failure(binding, call_id, arguments, _invalid_arguments_reason(binding, arguments) or str(exc))
    limit = catalog.max_tool_calls_per_turn
    if limit is not None and catalog._call_count >= limit:
        return _failure(binding, call_id, arguments, "Tool call limit reached")
    denial = check_turn_restrictions(
        catalog.authority.turn_restrictions,
        function=binding.function,
        arguments=arguments,
        runtime_context=catalog.runtime_context,
    )
    if denial is not None:
        catalog._call_count += 1
        outcome = turn_restrictions_refusal(binding.function, denial)
        return _failure(binding, call_id, arguments, outcome.content)
    # A call that resumes from its decision runs now, so only a fresh call plans its execution.
    execution = binding.function.planned_execution(call_id, arguments) if requirement is None else None
    if execution is not None and execution.is_paused:
        if execution.external_execution_required:
            catalog._call_count += 1
        return AgentToolCallWaiting(RunRequirement(execution))
    catalog._call_count += 1
    return None


def structured_result_preview(text: str) -> str:
    """Bound only the trace's UTF-8 text, not the structured result going back to the caller."""
    limit = 4096
    prefix = text[:limit].encode("utf-8", errors="replace")
    if len(text) <= limit and len(prefix) <= limit:
        return prefix.decode()
    marker = "\n[Tool result preview truncated]"
    return prefix[: limit - len(marker)].decode(errors="ignore") + marker


async def _execute_agent_tool_call(
    binding: PreparedAgentToolBinding,
    call_id: str,
    arguments: dict[str, object],
    *,
    shell_leaf: Callable[[dict[str, object]], Awaitable[object]] | None = None,
    authorize: Callable[[], Awaitable[None]] | None = None,
    requirement: RunRequirement | None = None,
    validation_parameters: Mapping[str, object] | None = None,
) -> AsyncIterator[AgentToolCallEvent]:
    catalog = binding.catalog
    # The call runs with the arguments it was admitted with, whatever the caller does with its dict later.
    arguments = deepcopy(arguments)

    async with catalog.dispatch(
        binding,
        authorize,
        exclusive=binding.function.controls_run,
        admit=lambda: _admit_call(binding, call_id, arguments, requirement, validation_parameters),
    ) as early:
        if early is not None:
            yield early
            return
        call = ReportedCall(call_id, binding.key.function, deepcopy(arguments))
        # The start reports a copy, so a consumer that edits its arguments changes neither the call nor its completion.
        yield AgentToolCallStep("started", binding.key, deepcopy(call))
        function = binding.function
        if shell_leaf is not None:

            @wraps(function.entrypoint)
            async def shell_entrypoint(**kwargs: object) -> object:
                return await shell_leaf(kwargs)

            function = replace(function, entrypoint=shell_entrypoint)
        # A job's call has no time limit, so what it offloads must not hold a shared pool's thread. The synchronous
        # bodies the call started keep the catalog until they finish, so their threads never outlive the catalog.
        with catalog.tool_scope():
            async with owned_sync_tool_completion(JOB_CALL_EXECUTOR if job_owns_execution() else None):
                with cli_dispatch_scope():
                    context = catalog.run.call_context(
                        call_id,
                        human_approved=requirement is not None and requirement.tool_execution.human_approved,
                    )
                    result = await run_tool_call(function, arguments, context, middleware=catalog.middleware)
                    if (error := result.error) is not None:
                        params = function.parameters if validation_parameters is None else validation_parameters
                        if arg_error := InvalidToolArgumentsError.from_unexpected_keyword(params, arguments, error):
                            result = CallResult("failed", ToolOutcome(content=str(arg_error), is_error=True))
                    outcome = model_tool_outcome(function, result)
                    structured = result if structured_result_requested() else None
                    if structured is not None:
                        outcome = replace(outcome, content=structured_result_preview(outcome.content))
        if outcome.images or outcome.audios or outcome.videos or outcome.files:
            yield AgentToolCallMedia(replace(outcome, structured_content=None))
        kind = "continuation_required" if outcome.stop_after_call else "completed"
        yield AgentToolCallStep(
            kind,
            binding.key,
            replace(call, result=outcome.content, is_error=outcome.is_error),
            outcome.saved_output,
            outcome.counts_as_tool_failure,
            structured,
        )


__all__ = [
    "AgentToolCallEvent",
    "AgentToolCallMedia",
    "AgentToolCallStep",
    "AgentToolCallWaiting",
    "AmbiguousToolkitError",
    "DeferredAgentToolkit",
    "PreparedAgentToolBinding",
    "PreparedAgentToolCatalog",
    "UnknownToolkitError",
    "cli_dispatch_active",
    "cli_dispatch_scope",
    "execute_agent_shell_call",
    "execute_agent_tool_call",
    "structured_result_preview",
]
