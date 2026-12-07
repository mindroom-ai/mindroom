"""Run configured MindRoom agents from Python, without a Matrix homeserver or ``mindroom run``."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from sys import float_info
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal, Self, cast
from uuid import uuid4

from mindroom._headless_config import HeadlessConfigError, load_and_check_plugins, validate_config, validated_config
from mindroom._headless_gateway import agent_cli_scope
from mindroom._headless_workflow import (
    execute_tool_workflow,
    execute_workflow,
    recover_tool_workflows,
    workflow_problems,
)
from mindroom.agent_loop.model_loop import (
    ContinueText,
    ModelCallBudget,
    PassText,
    SendRequest,
    StreamSteerHook,
)
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.ai import ai_response
from mindroom.ai_run_metadata import ai_run_error_from_metadata
from mindroom.background_tasks import run_coroutine_until_complete, wait_for_future_until_complete
from mindroom.constants import AI_RUN_METADATA_KEY
from mindroom.delegation.lifecycle import detached_child_run_scope, running_child_run
from mindroom.delegation.steering import MAX_STEERING_CHARS, SteeringMailbox
from mindroom.entity_resolution import persist_offline_entity_accounts
from mindroom.hooks.context import HookBindings
from mindroom.hooks.registry import HookRegistryState
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message
from mindroom.llm.request_context import bind_request_headers
from mindroom.mcp.errors import MCPConnectionError, MCPError
from mindroom.mcp.toolkit import mcp_server_manager_scope
from mindroom.providers.model_http_client import aclose_model_http_client
from mindroom.response_turn import TurnSinks, detached_turn_context
from mindroom.script_runs.manager import ScriptRunManagerError
from mindroom.session_storage.agent_storage import agent_session_database_path
from mindroom.tool_jobs.instances import background_runtime_scope
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.output_files import tool_workdir
from mindroom.tool_system.runtime_context import (
    DetachedRequesterContext,
    DetachedToolRuntime,
    HeadlessWorkflowHost,
    detached_authority_scope,
)
from mindroom.tool_system.worker_routing import is_headless_session_id
from mindroom.turn_model import ModelScope, TurnBudget, resolve_turn_model
from mindroom.usage.storage import carry_request_usage
from mindroom.workflow_runs.limits import run_usage, validate_max_cost_usd
from mindroom.workflow_runs.start import validate_max_concurrent
from mindroom.workflow_runs.store import WorkflowRunStoreError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from contextlib import AbstractContextManager
    from types import TracebackType

    from pydantic import JsonValue

    from mindroom.agent_loop.model_loop import LoopState, TextContinuation
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.types import HookCallback
    from mindroom.llm.provider import TurnCompleted
    from mindroom.mcp.manager import MCPServerManager
    from mindroom.tool_system.authoring import Toolkit
    from mindroom.tool_system.plugins import ConfigPlugins
    from mindroom.tool_system.registry import ToolRegistry
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.workflow_runs.models import WorkflowNode, WorkflowNodeState, WorkflowRun, WorkflowRunState
    from mindroom.workflow_runs.store import WorkflowRunStore


__all__ = [
    "HeadlessConfigError",
    "HeadlessError",
    "HeadlessResult",
    "HeadlessRun",
    "HeadlessSession",
    "HeadlessStopReason",
    "HeadlessWorkflowNode",
    "HeadlessWorkflowResult",
    "HeadlessWorkflowUsage",
    "RequestHeadersSpec",
    "run_turn",
    "run_workflow",
    "validate_config",
]


type HeadlessStopReason = Literal["completed", "max_model_calls", "max_tool_calls", "interrupted", "error"]


@dataclass(frozen=True, slots=True)
class HeadlessWorkflowNode:
    """One current node in the root workflow, in durable sequence order."""

    id: str
    key: str
    kind: str
    label: str
    name: str | None
    state: WorkflowNodeState
    generation: int
    cached: bool


@dataclass(frozen=True, slots=True)
class HeadlessWorkflowUsage:
    """Recorded usage; cost is a lower bound when ``cost_unknown`` is true."""

    input_tokens: int
    output_tokens: int
    tool_calls: int
    cost_usd: float
    cost_unknown: bool
    attempt_cost_usd: float


@dataclass(frozen=True, slots=True)
class HeadlessWorkflowResult:
    """The terminal root state, its script report, and a summary of its durable nodes and usage."""

    run_id: str
    state: WorkflowRunState
    result: JsonValue
    error: str | None
    nodes: tuple[HeadlessWorkflowNode, ...]
    usage: HeadlessWorkflowUsage


@dataclass(frozen=True)
class HeadlessError:
    """A classified turn failure with a user-facing message."""

    type: str
    message: str


@dataclass(frozen=True)
class HeadlessResult:
    """How one headless turn ended: its reply text, and whether the turn completed or failed with that text."""

    text: str
    completed: bool
    failed: bool
    # The tool calls the agent itself made in the attempt that ended the turn; a subagent's calls are not counted.
    tool_calls: int
    run_metadata: Mapping[str, Any]
    stop_reason: HeadlessStopReason = "completed"
    model_calls: int = 0
    error: HeadlessError | None = None
    undelivered_steers: tuple[str, ...] = ()


@dataclass(frozen=True)
class HeadlessRun:
    """One run within a headless turn that sends model requests: the lead agent's, or a subagent's."""

    agent_name: str
    # The subagent's ID, which its follow-ups keep; None for the lead.
    subagent_id: str | None
    # The ID of the subagent that started this one; None for the lead and the lead's own subagents.
    parent_subagent_id: str | None
    # 0 for the lead, 1 for its subagents, and one more for each nested level.
    depth: int
    workflow_run_id: str | None = None
    workflow_node_key: str | None = None
    workflow_node_label: str | None = None
    workflow_node_name: str | None = None


type RequestHeadersSpec = Callable[[HeadlessRun], Mapping[str, str]]


def _running_run(lead: str) -> HeadlessRun:
    """Return the run whose model request is being sent in this context: a running subagent, else the lead."""
    observation = running_child_run()
    if observation is None:
        return HeadlessRun(agent_name=lead, subagent_id=None, parent_subagent_id=None, depth=0)
    child, parent = observation.child, observation.parent
    return HeadlessRun(
        agent_name=child.child_agent_name,
        subagent_id=child.subagent_id,
        parent_subagent_id=None if parent is None else parent.child.subagent_id,
        depth=child.depth,
    )


# The last headless session or workflow to end closes its event loop's pooled model connections.
_MODEL_CONNECTION_LEASES: Counter[asyncio.AbstractEventLoop] = Counter()


@asynccontextmanager
async def _headless_model_connections() -> AsyncIterator[None]:
    """Keep model connections open until the last headless invocation on this loop ends."""
    loop = asyncio.get_running_loop()
    _MODEL_CONNECTION_LEASES[loop] += 1
    try:
        yield
    finally:
        _MODEL_CONNECTION_LEASES[loop] -= 1
        if not _MODEL_CONNECTION_LEASES[loop]:
            del _MODEL_CONNECTION_LEASES[loop]
            await aclose_model_http_client()


@asynccontextmanager
async def _headless_mcp_scope(
    config: Config,
    runtime_paths: RuntimePaths,
    agent: str,
    tools: ToolRegistry,
) -> AsyncIterator[MCPServerManager | None]:
    """Own only the MCP sessions the lead and its reachable subagents can use."""
    server_ids = {
        tools.mcp_server_id(tool)
        for name in config.get_agent_delegation_closure(agent)
        for tool in resolve_agent_tools(config, name, tools).tool_names
    }
    servers = {
        sid: server
        for sid, server in config.mcp_servers.items()
        if sid in server_ids and server.enabled and server.auth is None
    }
    if not servers:
        yield None
        return
    from mindroom.mcp.manager import MCPServerManager  # noqa: PLC0415 - keep the SDK transports out of ordinary runs.

    subset = config.model_copy(update={"mcp_servers": servers})
    manager = MCPServerManager(runtime_paths)
    try:
        await manager.sync_servers(subset)
        if failed := sorted(manager.failed_required_server_ids()):
            reasons = []
            for sid in failed:
                try:
                    manager.get_catalog(sid)
                except MCPError as exc:
                    # Transport errors can contain URLs or response details; report only the recorded error kind.
                    reasons.append(f"{sid} ({type(exc).__name__})")
                else:
                    reasons.append(sid)
            msg = f"Required MCP servers failed discovery: {', '.join(reasons)}"
            raise MCPConnectionError(failed[0], msg)
        yield manager
    finally:
        await run_coroutine_until_complete(manager.shutdown())


@asynccontextmanager
async def _requester_context(
    validated: Config,
    runtime_paths: RuntimePaths,
    identity: ToolExecutionIdentity,
    *,
    plugins: ConfigPlugins,
) -> AsyncIterator[DetachedRequesterContext]:
    requester = identity.requester_id
    assert requester is not None
    lifetime = HookRegistryState(plugins.hooks).lifetime()
    authority = DetachedRequesterContext(
        requester_id=requester,
        config=validated,
        runtime_paths=runtime_paths,
        agent_reply_memberships=AgentReplyMembershipIndex(),
        config_provider=lambda: validated,
        budget_monitor=None,
        plugins=plugins,
        hooks=HookBindings(registry=lifetime.registry, registry_state=lifetime),
    )
    try:
        yield authority
    finally:
        lifetime.end()


def _headers_scope(
    agent: str,
    request_headers: RequestHeadersSpec | None,
    run: WorkflowRun | None = None,
    node: WorkflowNode | None = None,
) -> AbstractContextManager[None]:
    if request_headers is None:
        return bind_request_headers(None)
    if run is None or node is None:
        return bind_request_headers(lambda: request_headers(_running_run(agent)))
    run_id, key, label, name = run.run_id, node.key, node.label, node.name
    return bind_request_headers(
        lambda: request_headers(
            replace(
                _running_run(agent),
                workflow_run_id=run_id,
                workflow_node_key=key,
                workflow_node_label=label,
                workflow_node_name=name,
            ),
        ),
    )


def _validate_model_call_limit(limit: int | None) -> None:
    if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
        raise HeadlessConfigError(["max_model_calls must be an integer >= 1 or None"])


@dataclass(frozen=True, slots=True)
class _OpenSession:
    stack: AsyncExitStack
    authority: DetachedRequesterContext
    identity: ToolExecutionIdentity
    workdir: Path | None
    tools: ToolRegistry
    mcp: MCPServerManager | None


@dataclass(slots=True)
class _TurnControl:
    task: asyncio.Task[Any]
    send_finished: asyncio.Future[None] = field(default_factory=lambda: asyncio.get_running_loop().create_future())
    steering: SteeringMailbox[str] = field(default_factory=SteeringMailbox)
    interrupted: asyncio.Event = field(default_factory=asyncio.Event)
    # A note is visible to compaction before it is acknowledged at request start.
    staged: tuple[LoopState, str, int] | None = None

    async def before_compaction(self, state: LoopState) -> SendRequest:
        if notes := self.steering.peek():
            update = "\n\n".join(notes)
            message = Message(
                role="user",
                content=f"[Steering update]\n{update}",
                meta=MessageMeta(parent_steering=True),
            )
            self.staged = state, message.id, len(notes)
            state.staged_message_ids.add(message.id)
            state.messages.append(message)
        return SendRequest()

    def request_started(self) -> None:
        if self.staged is not None:
            state, message_id, count = self.staged
            state.staged_message_ids.remove(message_id)
            self.steering.drain(count)
            self.staged = None

    def discard_unsent(self) -> None:
        if self.staged is not None:
            state, message_id, _count = self.staged
            state.messages[:] = [message for message in state.messages if message.id != message_id]
            state.staged_message_ids.remove(message_id)
            self.staged = None

    async def continue_after_text(self, _state: LoopState, _turn: TurnCompleted) -> TextContinuation:
        return ContinueText() if self.steering.has_pending else PassText()

    def stream_steer(self) -> StreamSteerHook:
        return StreamSteerHook(self.interrupted.wait, self.interrupted.is_set, carry_request_usage)

    def is_interrupted(self) -> bool:
        return self.interrupted.is_set()

    def settle(self) -> None:
        self.steering.seal()


_OPEN_CONVERSATIONS: set[tuple[Path, str]] = set()
_OPEN_CONVERSATIONS_LOCK = Lock()


@contextmanager
def _reserve_conversation(database: Path, session_id: str) -> Iterator[None]:
    """Keep one session owner per conversation, even on different event loops in this process."""
    key = database, session_id
    with _OPEN_CONVERSATIONS_LOCK:
        if key in _OPEN_CONVERSATIONS:
            msg = f"HeadlessSession is already open for session_id {session_id!r} in this session database"
            raise RuntimeError(msg)
        _OPEN_CONVERSATIONS.add(key)
    try:
        yield
    finally:
        with _OPEN_CONVERSATIONS_LOCK:
            _OPEN_CONVERSATIONS.remove(key)


class HeadlessSession:
    """An async context manager for sequential, steerable turns in one headless conversation."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        agent: str,
        storage: str | Path,
        config_dir: str | Path | None = None,
        toolkits: Sequence[Toolkit] | Mapping[str, Sequence[Toolkit]] = (),
        hooks: Sequence[HookCallback] = (),
        workdir: str | Path | None = None,
        requester_id: str | None = None,
        request_headers: RequestHeadersSpec | None = None,
        minimal: bool = False,
        max_model_calls: int | None = None,
        session_id: str | None = None,
    ) -> None:
        _validate_model_call_limit(max_model_calls)
        if session_id is not None and not is_headless_session_id(session_id):
            msg = "session_id must be 'headless:' followed by 32 lowercase hexadecimal characters"
            raise ValueError(msg)
        self._session_id = session_id if session_id is not None else f"headless:{uuid4().hex}"
        self._validate = partial(
            validated_config,
            config,
            agent=agent,
            storage=Path(storage),
            config_dir=None if config_dir is None else Path(config_dir),
            toolkits=toolkits,
            hooks=hooks,
            workdir=None if workdir is None else Path(workdir),
            requester_id=requester_id,
            minimal=minimal,
            session_id=self._session_id,
        )
        self._minimal = minimal
        self._request_headers = request_headers
        self._max_model_calls = max_model_calls
        self._loop: asyncio.AbstractEventLoop | None = None
        self._open: _OpenSession | None = None
        self._closing = False
        self._active: _TurnControl | None = None

    @property
    def session_id(self) -> str:
        """The durable conversation ID shared by every send on this session."""
        return self._session_id

    async def __aenter__(self) -> Self:
        """Validate the configuration and acquire the session's resources."""
        if self._loop is not None:
            msg = "HeadlessSession can only be entered once"
            raise RuntimeError(msg)
        self._loop = asyncio.get_running_loop()
        validated, paths, workdir, identity, local = self._validate()
        database = agent_session_database_path(identity.agent_name, validated, paths, identity).resolve()
        async with AsyncExitStack() as stack:
            stack.enter_context(_reserve_conversation(database, self.session_id))
            plugins = load_and_check_plugins(validated, paths, identity, local, minimal=self._minimal)
            persist_offline_entity_accounts(validated, paths)
            tools = plugins.tools
            authority = await stack.enter_async_context(_requester_context(validated, paths, identity, plugins=plugins))
            mcp = await stack.enter_async_context(_headless_mcp_scope(validated, paths, identity.agent_name, tools))
            await stack.enter_async_context(_headless_model_connections())
            self._open = _OpenSession(stack.pop_all(), authority, identity, workdir, tools, mcp)
        return self

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        """Release resources on the entering loop, cancelling and draining any active send first."""
        if self._loop is None:
            msg = "HeadlessSession was not entered"
            raise RuntimeError(msg)
        self._check_loop()
        self._closing = True
        opened, self._open = self._open, None
        if opened is None:
            return
        try:
            if (active := self._active) is not None and active.task is not asyncio.current_task():
                active.settle()
                active.task.cancel()
                await wait_for_future_until_complete(active.send_finished)
        finally:
            await run_coroutine_until_complete(opened.stack.aclose())

    def _check_loop(self) -> None:
        if asyncio.get_running_loop() is not self._loop:
            msg = "HeadlessSession must be used on its entering event loop"
            raise RuntimeError(msg)

    def _require_open(self) -> _OpenSession:
        if self._closing or self._open is None:
            msg = "HeadlessSession is not open"
            raise RuntimeError(msg)
        self._check_loop()
        return self._open

    async def send(
        self,
        prompt: str,
        *,
        max_model_calls: int | None = None,
        request_headers: RequestHeadersSpec | None = None,
    ) -> HeadlessResult:
        """Answer a prompt in this conversation; ``None`` options inherit the session defaults."""
        opened = self._require_open()
        if self._active is not None:
            msg = "HeadlessSession already has an active send"
            raise RuntimeError(msg)
        _validate_model_call_limit(max_model_calls)
        identity, authority = opened.identity, opened.authority
        agent, config, paths = identity.agent_name, authority.config, authority.runtime_paths
        limit = self._max_model_calls if max_model_calls is None else max_model_calls
        budget = ModelCallBudget(limit) if limit is not None else None
        effective_headers = self._request_headers if request_headers is None else request_headers
        headers = partial(_headers_scope, agent, effective_headers)
        task = asyncio.current_task()
        assert task is not None
        control = _TurnControl(task)
        self._active = control
        try:
            model = resolve_turn_model(config, paths, ModelScope(entity=agent), TurnBudget(None, identity.requester_id))
            turn = detached_turn_context(
                agent,
                session_id=self.session_id,
                execution_identity=identity,
                model_name=model.model_name,
                prompt=prompt,
            )
            if not workflow_problems(config, paths):
                authority = replace(
                    authority,
                    workflow_host=HeadlessWorkflowHost(
                        lead=identity,
                        correlation_id=turn.correlation_id,
                        execute=partial(execute_tool_workflow, workdir=opened.workdir, mcp=opened.mcp, headers=headers),
                        recover=recover_tool_workflows,
                    ),
                )
            async with agent_cli_scope(config, paths, identity, minimal=self._minimal, tools=opened.tools):
                with (
                    mcp_server_manager_scope(opened.mcp),
                    detached_authority_scope(authority, identity),
                    detached_child_run_scope(),
                    tool_workdir(opened.workdir),
                    background_runtime_scope(paths, None),
                    headers(),
                ):
                    result = await ai_response(
                        replace(turn, show_tool_calls=False, agent_mode="minimal" if self._minimal else "standard"),
                        paths,
                        config,
                        sinks=TurnSinks(model_call_budget=budget, loop_control=control),
                    )
        finally:
            undelivered = control.steering.close()
            self._active = None
            control.send_finished.set_result(None)
        metadata = result.run_metadata
        error = ai_run_error_from_metadata(metadata) or (
            result.failed.error_info if result.failed is not None else None
        )
        failed = result.stop_reason == "error"
        return HeadlessResult(
            text=result.text,
            completed=not failed,
            failed=failed,
            tool_calls=metadata.get(AI_RUN_METADATA_KEY, {}).get("tools", {}).get("count", 0),
            run_metadata=metadata,
            stop_reason=result.stop_reason,
            model_calls=result.model_calls,
            error=HeadlessError(type=error["kind"], message=error["summary"]) if error else None,
            undelivered_steers=undelivered,
        )

    def steer(self, message: str) -> None:
        """Queue a note for the active send's next model request."""
        self._require_open()
        if (control := self._active) is None:
            msg = "HeadlessSession has no active send to steer"
            raise RuntimeError(msg)
        if control.steering.closed:
            msg = "The active send no longer accepts steering"
            raise RuntimeError(msg)
        message = message.strip()
        if not message:
            msg = "A steering message cannot be blank"
            raise ValueError(msg)
        if len(message) > MAX_STEERING_CHARS:
            msg = f"A steering message cannot exceed {MAX_STEERING_CHARS} characters"
            raise ValueError(msg)
        rejected = control.steering.enqueue_note(message, lambda _seq, text: text)
        if rejected in ("full", "limit"):
            msg = "The active send's steering limit was exceeded"
            raise ValueError(msg)

    def interrupt(self) -> bool:
        """Signal the active send to stop at a safe boundary; return false when idle or closed."""
        if self._closing or (control := self._active) is None or control.steering.closed:
            return False
        self._check_loop()
        control.interrupted.set()
        return True


async def run_turn(
    config: Mapping[str, Any],
    *,
    agent: str,
    prompt: str,
    storage: str | Path,
    config_dir: str | Path | None = None,
    toolkits: Sequence[Toolkit] | Mapping[str, Sequence[Toolkit]] = (),
    hooks: Sequence[HookCallback] = (),
    workdir: str | Path | None = None,
    requester_id: str | None = None,
    request_headers: RequestHeadersSpec | None = None,
    minimal: bool = False,
    max_model_calls: int | None = None,
) -> HeadlessResult:
    """Answer ``prompt`` in a new headless conversation, as the requester or first administrator.

    With ``minimal=True``, the lead agent reaches its tools through Bash. ``max_model_calls`` limits lead requests.
    Cancelling the call cancels the turn and its running tool calls.
    """
    async with HeadlessSession(
        config,
        agent=agent,
        storage=storage,
        config_dir=config_dir,
        toolkits=toolkits,
        hooks=hooks,
        workdir=workdir,
        requester_id=requester_id,
        request_headers=request_headers,
        minimal=minimal,
        max_model_calls=max_model_calls,
    ) as session:
        return await session.send(prompt)


def _workflow_arguments(
    source: str | None,
    name: str | None,
    args: Mapping[str, JsonValue] | None,
    max_concurrent: int,
    max_cost_usd: float | None,
    wall_seconds: float | None,
) -> dict[str, Any]:
    """Normalize a headless start and refuse invalid arguments before opening a listener or discovering MCP tools."""
    if (source is None) == (name is None):
        msg = "Give exactly one of source or name."
        raise WorkflowRunStoreError(msg)
    concurrency = validate_max_concurrent(max_concurrent)
    if wall_seconds is not None and (
        isinstance(wall_seconds, bool)
        or not isinstance(wall_seconds, (int, float))
        or not 0 < wall_seconds <= float_info.max
    ):
        msg = "max_wall_seconds must be positive and finite."
        raise WorkflowRunStoreError(msg)
    cost = validate_max_cost_usd(max_cost_usd)
    try:
        script_args = json.loads(json.dumps(dict(args) if args is not None else {}, allow_nan=False))
    except (TypeError, ValueError, RecursionError) as exc:
        msg = "args must be a JSON-serializable object with finite numbers."
        raise WorkflowRunStoreError(msg) from exc
    return {
        "source": source,
        "name": name,
        "args": script_args,
        "max_concurrent": concurrency,
        "max_cost_usd": cost,
    }


def _workflow_result(run: WorkflowRun, store: WorkflowRunStore) -> HeadlessWorkflowResult:
    nodes = store.nodes(run.run_id, light=True)
    return HeadlessWorkflowResult(
        run.run_id,
        run.state,
        cast("JsonValue", run.result),
        run.error,
        tuple(
            HeadlessWorkflowNode(f"n{n.seq}", n.key, n.kind, n.label, n.name, n.state, n.generation, n.cached)
            for n in nodes
        ),
        HeadlessWorkflowUsage(**run_usage(store, run.run_id)),
    )


async def run_workflow(
    config: Mapping[str, Any],
    *,
    agent: str,
    storage: Path,
    config_dir: Path | None = None,
    toolkits: Sequence[Toolkit] | Mapping[str, Sequence[Toolkit]] = (),
    hooks: Sequence[HookCallback] = (),
    source: str | None = None,
    name: str | None = None,
    args: Mapping[str, JsonValue] | None = None,
    workdir: Path | None = None,
    requester_id: str | None = None,
    request_headers: RequestHeadersSpec | None = None,
    max_concurrent: int = 16,
    max_cost_usd: float | None = None,
    max_wall_seconds: float | None = None,
) -> HeadlessWorkflowResult:
    """Run trusted local workflow Python as ``agent`` without a Matrix homeserver.

    Supply either inline ``source`` or the ``name`` of a saved workflow in the owner's workspace. ``workdir``
    changes the file and shell tools' base directory, not the script workspace. Cancellation stops the owned
    process and agent jobs before propagating; a wall deadline instead returns an interrupted result.
    """
    started = monotonic()
    try:
        arguments = _workflow_arguments(source, name, args, max_concurrent, max_cost_usd, max_wall_seconds)
        wall_deadline = None if max_wall_seconds is None else started + max_wall_seconds
        validated, paths, workdir, identity, local = validated_config(
            config,
            agent=agent,
            storage=storage,
            config_dir=config_dir,
            toolkits=toolkits,
            hooks=hooks,
            workdir=workdir,
            requester_id=requester_id,
            minimal=False,
            workflow=True,
        )
        plugins = load_and_check_plugins(validated, paths, identity, local, workflow=True)
        persist_offline_entity_accounts(validated, paths)
        with detached_child_run_scope():
            async with (
                _requester_context(validated, paths, identity, plugins=plugins) as authority,
                _headless_model_connections(),
                _headless_mcp_scope(validated, paths, agent, plugins.tools) as mcp,
            ):
                with mcp_server_manager_scope(mcp):
                    async with execute_workflow(
                        DetachedToolRuntime(authority, identity),
                        arguments,
                        workdir=workdir,
                        mcp=mcp,
                        headers=partial(_headers_scope, agent, request_headers),
                        wall_deadline=wall_deadline,
                        recover_storage=True,
                    ) as (run, store):
                        return _workflow_result(run, store)
    except (ScriptRunManagerError, WorkflowRunStoreError) as exc:
        raise HeadlessConfigError([str(exc)]) from exc
