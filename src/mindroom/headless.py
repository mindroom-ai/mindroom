"""Run configured MindRoom agents from Python, without a Matrix homeserver or ``mindroom run``."""

from __future__ import annotations

import asyncio
import inspect
import json
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from concurrent.futures import Future
from contextlib import AsyncExitStack, asynccontextmanager, closing, contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import partial
from sys import float_info
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal, Self, TypedDict, Unpack, cast, overload
from uuid import uuid4

from pydantic import BaseModel, PydanticUserError, ValidationError

from mindroom._headless_approvals import (
    ApprovalHandler,
    HeadlessApprovalDecision,
    HeadlessApprovalRequest,
    InlineApprovals,
    PausingApprovals,
)
from mindroom._headless_config import (
    HeadlessConfigError,
    build_ad_hoc_agent_config,
    headless_storage,
    load_and_check_plugins,
    reachable_agents,
    validate_config,
    validated_config,
)
from mindroom._headless_gateway import agent_cli_scope, take_turn_readiness, take_turn_result_callback
from mindroom._headless_resume import (
    continue_reply,
    decided_reply,
    load_paused_reply,
    settle_undecided_reply,
    unreadable_reply,
)
from mindroom._headless_team import run_detached_team
from mindroom._headless_workflow import (
    execute_tool_workflow,
    execute_workflow,
    prepare_workflow_job,
    recover_tool_workflows,
    workflow_problems,
)
from mindroom.agent_loop.model_loop import (
    ContinueText,
    EndRun,
    ModelCallBudget,
    PassText,
    SendRequest,
    StopText,
    StreamSteerHook,
)
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.ai import TurnResult, ai_response
from mindroom.ai_run_metadata import ai_run_error_from_metadata
from mindroom.background_tasks import (
    run_blocking_until_complete,
    run_coroutine_until_complete,
    wait_for_future_until_complete,
)
from mindroom.budgets.pricing import is_priced_model, model_prices
from mindroom.budgets.run_budget import (
    DEFAULT_CHILD_BUDGET_FRACTION,
    RunCostBudget,
    WallTimeBudget,
    run_cost_budget_scope,
    validate_child_budget_fraction,
    wall_time_budget_scope,
)
from mindroom.config.database import StoreDatabaseConfig
from mindroom.constants import tracking_dir
from mindroom.delegation.cost import SubagentCost, received_delegation_ids, stored_receipts
from mindroom.delegation.lifecycle import detached_child_run_scope, running_child_run
from mindroom.delegation.steering import MAX_STEERING_CHARS, SteeringMailbox
from mindroom.entity_resolution import persist_offline_entity_accounts
from mindroom.file_locks import release_file_lock, try_exclusive_file_lock
from mindroom.history.session_context import create_scope_session_storage, scope_session_database_path
from mindroom.history.turn_recorder import TurnRecorder
from mindroom.history.types import HistoryScope
from mindroom.hooks.context import HookBindings
from mindroom.hooks.enrichment import runtime_enrichment_message
from mindroom.hooks.registry import HookRegistryState
from mindroom.http_pool import runtime_http_pool
from mindroom.legacy_state_root_records import migrate_state_root_records
from mindroom.llm.events import ToolCompleted, ToolProgress, ToolStarted
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message
from mindroom.llm.provider import ReasoningDelta, ReasoningReset, TextDelta
from mindroom.llm.request_context import bind_request_headers
from mindroom.logging_config import get_logger
from mindroom.mcp.errors import MCPConnectionError, MCPError
from mindroom.mcp.toolkit import mcp_server_manager_scope
from mindroom.memory.runtime import bind_memory, retire_memory
from mindroom.orchestration.agent_state_migration import (
    agent_state_prerequisites_error,
    migrate_agent_state,
    needs_agent_state_migration,
)
from mindroom.owner_run_options import OwnerRun, OwnerRunOption
from mindroom.private_storage.legacy_private_storage import migrate_private_storage
from mindroom.providers.live_sessions import temporary_storage_live_sessions
from mindroom.providers.model_http_client import aclose_model_http_client
from mindroom.redaction import redact_sensitive_text
from mindroom.response_turn import ResponsePausedForApproval, TurnSinks, detached_turn_context
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.script_runs.manager import ScriptRunManagerError
from mindroom.session_storage.agent_storage import session_database_settings
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.storage_format import StorageFormatError
from mindroom.tool_jobs.detached import DetachedJobTurn, DetachedSessionJobs
from mindroom.tool_jobs.instances import background_runtime_scope
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.output_files import tool_workdir
from mindroom.tool_system.plugin_imports import PluginValidationError
from mindroom.tool_system.runtime_context import (
    DetachedRequesterContext,
    DetachedToolRuntime,
    HeadlessWorkflowHost,
    detached_authority_scope,
)
from mindroom.tool_system.tool_calls import aclose_tool_call_logs
from mindroom.tool_system.worker_routing import is_headless_session_id
from mindroom.turn_model import ModelScope, TurnBudget, resolve_turn_model
from mindroom.usage.storage import carry_request_usage
from mindroom.usage.turn import project_turn_usage
from mindroom.workflow_runs.limits import run_usage, workflow_cost_limit
from mindroom.workflow_runs.start import validate_max_concurrent
from mindroom.workflow_runs.store import WorkflowRunStoreError
from mindroom.workflow_runs.structured import SchemaError, check_schema, extract_json, schema_prompt, validation_error

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from contextlib import AbstractContextManager
    from pathlib import Path
    from types import TracebackType

    from pydantic import JsonValue

    from mindroom._headless_approvals import PauseRecord
    from mindroom._headless_config import ValidatedConfig
    from mindroom._headless_resume import PausedReply
    from mindroom.agent_loop.build import InlineToolApproval
    from mindroom.agent_loop.model_loop import LoopState, TextContinuation
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.types import HookCallback
    from mindroom.llm.provider import TurnCompleted
    from mindroom.llm.runs import AnyRunRecord, RunRecord
    from mindroom.mcp.manager import MCPServerManager
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_jobs.runtime import BackgroundJob
    from mindroom.tool_system.authoring import Toolkit
    from mindroom.tool_system.events import StreamInputChunk
    from mindroom.tool_system.plugins import ConfigPlugins
    from mindroom.tool_system.registry import ToolRegistry
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.workflow_runs.models import WorkflowNode, WorkflowNodeState, WorkflowRun, WorkflowRunState
    from mindroom.workflow_runs.store import WorkflowRunStore


__all__ = [
    "ApprovalHandler",
    "EventHandler",
    "HeadlessApprovalDecision",
    "HeadlessApprovalRequest",
    "HeadlessConfigError",
    "HeadlessError",
    "HeadlessEvent",
    "HeadlessReasoningDelta",
    "HeadlessReasoningReset",
    "HeadlessResult",
    "HeadlessRun",
    "HeadlessSession",
    "HeadlessStopReason",
    "HeadlessTextDelta",
    "HeadlessToolCompleted",
    "HeadlessToolProgress",
    "HeadlessToolStarted",
    "HeadlessWorkflowNode",
    "HeadlessWorkflowResult",
    "HeadlessWorkflowUsage",
    "RequestHeadersSpec",
    "RunCostBudget",
    "WallTimeBudget",
    "run_agent",
    "run_team",
    "run_turn",
    "run_workflow",
    "validate_config",
]


logger = get_logger(__name__)


type HeadlessStopReason = Literal[
    "completed",
    "max_model_calls",
    "max_tool_calls",
    "max_cost_usd",
    "interrupted",
    "pending_approval",
    "error",
]


@dataclass(frozen=True, slots=True)
class HeadlessTextDelta:
    """Visible assistant text; ``separate`` starts a new prose segment."""

    text: str
    separate: bool = False
    member: str | None = None


@dataclass(frozen=True, slots=True)
class HeadlessReasoningDelta:
    """Reasoning text from an opted-in stream."""

    text: str
    member: str | None = None


@dataclass(frozen=True, slots=True)
class HeadlessReasoningReset:
    """Discard the reasoning streamed for this member's abandoned model attempt."""

    member: str | None = None


@dataclass(frozen=True, slots=True)
class HeadlessToolStarted:
    """A tool call was announced, with a detached snapshot of its arguments."""

    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any]
    member: str | None = None


@dataclass(frozen=True, slots=True)
class HeadlessToolProgress:
    """The latest progress reported for a running call."""

    tool_call_id: str
    tool_name: str
    message: str
    member: str | None = None


@dataclass(frozen=True, slots=True)
class HeadlessToolCompleted:
    """A tool call returned or was refused."""

    tool_call_id: str
    tool_name: str
    result: str
    is_error: bool
    member: str | None = None


type HeadlessEvent = (
    HeadlessTextDelta
    | HeadlessReasoningDelta
    | HeadlessReasoningReset
    | HeadlessToolStarted
    | HeadlessToolProgress
    | HeadlessToolCompleted
)
type EventHandler = Callable[[HeadlessEvent], Awaitable[None] | None]
type _Schema = Mapping[str, Any] | type[BaseModel]


class _Events:
    def __init__(self, observer: EventHandler, include_reasoning: bool) -> None:
        self._observer = observer
        self._include_reasoning = include_reasoning
        self._names: dict[tuple[str | None, str], str] = {}

    async def emit(
        self,
        chunk: StreamInputChunk,
        *,
        member: str | None = None,
        run_id: str | None = None,
    ) -> None:
        event: HeadlessEvent
        match chunk:
            case TextDelta(text=text, separate=separate):
                event = HeadlessTextDelta(text, separate, member)
            case ReasoningDelta(text=text) if self._include_reasoning:
                event = HeadlessReasoningDelta(text, member)
            case ReasoningReset() if self._include_reasoning:
                event = HeadlessReasoningReset(member)
            case ToolStarted(call=call):
                self._names[run_id, call.tool_call_id] = call.tool_name
                event = HeadlessToolStarted(call.tool_call_id, call.tool_name, deepcopy(call.tool_args or {}), member)
            case ToolProgress(tool_call_id=call_id, text=text) if name := self._names.get((run_id, call_id)):
                event = HeadlessToolProgress(call_id, name, text, member)
            case ToolCompleted(call=call):
                self._names.pop((run_id, call.tool_call_id), None)
                event = HeadlessToolCompleted(
                    call.tool_call_id,
                    call.tool_name,
                    call.result or "",
                    call.is_error is True,
                    member,
                )
            case _:
                return
        response = self._observer(event)
        if inspect.isawaitable(response):
            await response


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
class HeadlessResult[ParsedT = Any]:
    """How one headless turn ended: its reply text, and whether the turn completed or failed with that text."""

    text: str
    completed: bool
    failed: bool
    # Calls in the final attempt, including configured team members but not delegated subagents.
    tool_calls: int
    run_metadata: Mapping[str, Any]
    stop_reason: HeadlessStopReason = "completed"
    model_calls: int = 0
    error: HeadlessError | None = None
    undelivered_steers: tuple[str, ...] = ()
    parsed: ParsedT | None = None
    # The calls that wait for their requester's decision; the turn has neither completed nor failed yet.
    pending_approvals: tuple[HeadlessApprovalRequest, ...] = ()


@dataclass(frozen=True, slots=True)
class _StructuredOutput:
    schema: dict[str, Any]
    model: type[BaseModel] | None
    model_prompt: str

    @classmethod
    def prepare(cls, schema: _Schema | None, prompt: str) -> Self | None:
        if schema is None:
            return None
        model = schema if isinstance(schema, type) and issubclass(schema, BaseModel) else None
        try:
            if model is not None:
                snapshot = deepcopy(model.model_json_schema())
            elif isinstance(schema, Mapping):
                snapshot = deepcopy(dict(schema))
            else:
                msg = "schema must be a JSON Schema mapping or a Pydantic model class"
                raise ValueError(msg)
            # Reject non-JSON extensions, cycles and non-finite values before starting the turn.
            json.dumps(snapshot, allow_nan=False)
            check_schema(snapshot)
        except (AttributeError, TypeError, PydanticUserError, RecursionError) as exc:
            msg = "schema must be a JSON-serializable JSON Schema"
            raise ValueError(msg) from exc
        return cls(snapshot, model, schema_prompt(prompt, snapshot))

    def validate(self, result: HeadlessResult, *, final_text_at_cost_limit: str | None = None) -> HeadlessResult:
        if result.stop_reason == "completed":
            text = result.text
        elif result.stop_reason == "max_cost_usd" and final_text_at_cost_limit is not None:
            text = final_text_at_cost_limit
        else:
            return result
        try:
            value = extract_json(text)
            problem = validation_error(value, self.schema)
            if problem is None:
                if self.model is not None:
                    value = self.model.model_validate_json(json.dumps(value, allow_nan=False))
                return replace(result, parsed=value)
        except (SchemaError, ValidationError, RecursionError) as exc:
            problem = "JSON value is too deeply nested" if isinstance(exc, RecursionError) else str(exc)
        return replace(
            result,
            completed=False,
            failed=True,
            stop_reason="error",
            error=HeadlessError("invalid_structured_output", redact_sensitive_text(problem, max_length=500)),
        )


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
async def _headless_http_connections() -> AsyncIterator[None]:
    """Keep HTTP connections open until the last headless invocation on this loop ends."""
    async with runtime_http_pool.connections():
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
    reachable: frozenset[str],
    tools: ToolRegistry,
) -> AsyncIterator[MCPServerManager | None]:
    """Own only the MCP sessions the lead and its reachable subagents can use."""
    server_ids = {
        tools.mcp_server_id(tool) for name in reachable for tool in resolve_agent_tools(config, name, tools).tool_names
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
    try:
        serving = await bind_memory(validated, plugins)
    except PluginValidationError as exc:
        raise HeadlessConfigError([str(exc)]) from exc
    async with AsyncExitStack() as stack:
        stack.push_async_callback(retire_memory, serving.generation)
        lifetime = HookRegistryState(serving.hooks).lifetime()
        stack.callback(lifetime.end)
        yield DetachedRequesterContext(
            requester_id=requester,
            config=validated,
            runtime_paths=runtime_paths,
            agent_reply_memberships=AgentReplyMembershipIndex(),
            config_provider=lambda: validated,
            budget_monitor=None,
            plugins=serving,
            hooks=HookBindings(registry=lifetime.registry, registry_state=lifetime),
        )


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


def _warn_if_unpriced(config: Config, model_name: str, budget: RunCostBudget) -> None:
    if is_priced_model(config, model_name):
        return
    logger.warning("headless_cost_budget_unpriced_model", model=model_name, max_cost_usd=budget.max_cost_usd)


def _validate_goal(goal: object, *, allow_none: bool = False) -> None:
    if not isinstance(goal, bool) and not (allow_none and goal is None):
        expected = "a bool or None" if allow_none else "a bool"
        raise HeadlessConfigError([f"goal must be {expected}"])


def _validate_approval(handler: ApprovalHandler | None, timeout: float | None, *, minimal: bool = False) -> None:
    if handler is not None and minimal:
        raise HeadlessConfigError(["on_approval cannot be used with minimal=True"])
    if timeout is not None and (
        isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= float_info.max
    ):
        raise HeadlessConfigError(["approval_timeout must be positive and finite"])


@dataclass(frozen=True, slots=True)
class _OpenSession:
    stack: AsyncExitStack
    authority: DetachedRequesterContext
    identity: ToolExecutionIdentity
    workdir: Path | None
    tools: ToolRegistry
    mcp: MCPServerManager | None
    reachable: frozenset[str]
    jobs: DetachedSessionJobs | None

    def approval_plan(
        self,
        handler: ApprovalHandler | None,
        timeout: float | None,
        interrupted: asyncio.Event | None,
    ) -> InlineToolApproval | None:
        if handler is None:
            return None
        config, paths = self.authority.config, self.authority.runtime_paths
        return InlineApprovals(config, paths, self.tools, timeout, handler, interrupted).plan


@dataclass(slots=True)
class _TurnControl:
    task: asyncio.Task[Any]
    config: Config
    cost_budget: RunCostBudget | None = None
    budget_stopped: bool = False
    final_text_at_cost_limit: str | None = None
    record: AnyRunRecord | None = None
    turn_recorder: TurnRecorder = field(default_factory=TurnRecorder)
    subagent_cost: SubagentCost = field(default_factory=SubagentCost)
    send_finished: asyncio.Future[None] = field(default_factory=lambda: asyncio.get_running_loop().create_future())
    steering: SteeringMailbox[str] = field(default_factory=SteeringMailbox)
    interrupted: asyncio.Event = field(default_factory=asyncio.Event)
    jobs: DetachedJobTurn | None = None
    staged_notice: tuple[LoopState, str, tuple[BackgroundJob, ...]] | None = None
    # A note is visible to compaction before it is acknowledged at request start.
    staged: tuple[LoopState, str, int] | None = None

    def record_spend(self, record: AnyRunRecord | None) -> bool:
        budget = self.cost_budget
        if budget is None or record is None:
            return False
        self.record = record
        usage = project_turn_usage(record, self.config, scope="own_run")
        cost, unknown = usage.ledger_cost_usd, usage.cost_unknown
        if (
            not cost
            and record.model_calls
            and (record.model_provider, record.model) not in model_prices(self.config)
            and all(call.cost_usd is None for call in usage.provider_calls)
        ):
            cost, unknown = None, True
        budget.record_spend(record.run_id, cost, is_child=False, unknown=unknown)
        if not self.budget_stopped and budget.remaining_run_usd <= 0:
            self.budget_stopped = True
            logger.info(
                "headless_cost_budget_stopped",
                run_spend_usd=budget.total_spend_usd,
                child_spend_usd=budget.child_spend_usd,
            )
        return self.budget_stopped

    def reply_caps(self, record: AnyRunRecord) -> tuple[float | None, float | None]:
        """Return what this reply, and the subagents in it, may cost in all under the tightest caps that apply.

        A resume in another process charges the reply's own cost against these, so what earlier sends spent stays
        with the session that spent it.
        """
        if (budget := self.cost_budget) is None:
            return None, None
        self.record_spend(record)
        lead_usd = project_turn_usage(record, self.config, scope="turn").ledger_cost_usd or 0.0
        subagents_usd = self.subagent_cost.usd or 0.0
        return budget.remaining_run_usd + lead_usd + subagents_usd, budget.remaining_child_usd + subagents_usd

    def restore_caps(self, paused: PauseRecord, child_fraction: float) -> None:
        """Hold a reopened reply to its own caps and to this session's, without charging either yet."""
        if (cap := paused.max_cost_usd) is None or (subagent_cap := paused.max_subagent_cost_usd) is None:
            return
        session = self.cost_budget
        budget = RunCostBudget(cap, child_fraction) if session is None else session.for_send(cap, child_fraction)
        budget.child_pool_usd = subagent_cap
        self.cost_budget = budget

    def charge_paused_turn(self, run: RunRecord) -> None:
        """Charge what a reopened reply had cost before its pause, the lead and its subagents each as their own."""
        if (budget := self.cost_budget) is None:
            return
        self.record_spend(run)
        own_usd = project_turn_usage(run, self.config, scope="own_run").ledger_cost_usd or 0.0
        turn = project_turn_usage(run, self.config, scope="turn")
        earlier_usd = (turn.ledger_cost_usd or 0.0) - own_usd
        budget.record_spend(f"{run.run_id}:earlier-attempts", earlier_usd, is_child=False, unknown=turn.cost_unknown)
        receipts, incomplete = stored_receipts(run.metadata), received_delegation_ids(run.metadata)
        for delegation_id in receipts.keys() | incomplete:
            usd, unknown = receipts.get(delegation_id), delegation_id in incomplete
            budget.record_spend(delegation_id, usd, is_child=True, unknown=unknown)

    @staticmethod
    def _stage(state: LoopState, message: Message) -> tuple[LoopState, str]:
        state.staged_message_ids.add(message.id)
        state.messages.append(message)
        return state, message.id

    @staticmethod
    def _unstage(state: LoopState, message_id: str, *, keep_message: bool = False) -> None:
        if not keep_message:
            state.messages[:] = [message for message in state.messages if message.id != message_id]
        state.staged_message_ids.remove(message_id)

    async def before_compaction(self, state: LoopState) -> SendRequest | EndRun:
        if self.record_spend(state.record):
            return EndRun("interrupted")
        if notes := self.steering.peek():
            update = "\n\n".join(notes)
            message = Message(
                role="user",
                content=f"[Steering update]\n{update}",
                meta=MessageMeta(parent_steering=True),
            )
            self.staged = (*self._stage(state, message), len(notes))
        if self.jobs is not None and (runtime := self.jobs.session.runtime) is not None:
            session = self.jobs.session
            if ended := session.reserve_notices(await runtime.ended_for_owner(session.lead)):
                text = "\n".join(f"- {job.job_id}: {job.status}" for job in ended)
                message = runtime_enrichment_message(
                    "background_jobs",
                    f'Background jobs ended:\n{text}\nUse job(action="collect") or job(action="wait") to read results.',
                    event="handoff",
                )
                self.staged_notice = (*self._stage(state, message), ended)
        return SendRequest()

    def request_started(self) -> None:
        self._finish_notice(delivered=True)
        if self.staged is not None:
            state, message_id, count = self.staged
            self._unstage(state, message_id, keep_message=True)
            self.steering.drain(count)
            self.staged = None
        if self.jobs is not None and not self.jobs.frozen and not self.steering.has_pending:
            self.jobs.released.clear()
            self.jobs.binding_released.clear()

    def discard_unsent(self) -> None:
        self._finish_notice(delivered=False)
        if self.staged is not None:
            state, message_id, _count = self.staged
            self._unstage(state, message_id)
            self.staged = None

    def _finish_notice(self, *, delivered: bool) -> None:
        if self.staged_notice is not None:
            assert self.jobs is not None
            state, message_id, ended = self.staged_notice
            self._unstage(state, message_id)
            self.jobs.session.finish_notices(ended, delivered=delivered)
            self.staged_notice = None

    @asynccontextmanager
    async def job_lifetime(self, paths: RuntimePaths, session_id: str) -> AsyncIterator[None]:
        """Drain before making a result or leaving this send's budget and execution scopes."""
        unwinding = False
        try:
            yield
        except BaseException:
            unwinding = True
            raise
        finally:
            if (jobs := self.jobs) is not None:
                self.settle()
                jobs.freeze()
                try:
                    await run_coroutine_until_complete(self._drain_jobs(jobs, paths, session_id))
                except Exception:
                    if not unwinding and not self.task.cancelling():
                        raise
                    logger.exception("Headless background job teardown failed while unwinding")

    async def _drain_jobs(self, jobs: DetachedJobTurn, paths: RuntimePaths, session_id: str) -> None:
        await jobs.close_turn()
        # The turn driver names the final replay row even on failure; a budget's last sampled record need not be it.
        run_id = self.turn_recorder.run_id
        if jobs.session.runtime is None or run_id is None or not (changes := self.subagent_cost.to_metadata()):
            return
        identity = jobs.session.lead

        def patch(store: ConversationStore) -> None:
            with closing(store):
                store.patch_run_metadata(session_id, run_id, changes)

        await run_session_storage_operation(
            partial(
                create_scope_session_storage,
                scope=HistoryScope(kind="agent", scope_id=identity.agent_name),
                config=self.config,
                runtime_paths=paths,
                execution_identity=identity,
            ),
            patch,
            session_id=session_id,
        )

    async def continue_after_text(self, state: LoopState, turn: TurnCompleted) -> TextContinuation:
        if self.record_spend(state.record):
            self.final_text_at_cost_limit = turn.message.get_content_string()
            return StopText()
        return ContinueText() if self.steering.has_pending else PassText()

    def stream_steer(self) -> StreamSteerHook:
        return StreamSteerHook(self.interrupted.wait, self.interrupted.is_set, carry_request_usage)

    def is_interrupted(self) -> bool:
        return self.budget_stopped or self.interrupted.is_set()

    def settle(self) -> None:
        self.steering.seal()


_OPEN_CONVERSATIONS: set[tuple[Path | str, str]] = set()
_OPEN_CONVERSATIONS_LOCK = Lock()
_STORAGE_MIGRATIONS: dict[Path, Future[None]] = {}
_STORAGE_MIGRATIONS_LOCK = Lock()


@contextmanager
def _reserve_conversation(database: Path | str, session_id: str) -> Iterator[None]:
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


async def _prepare_persistent_storage(paths: RuntimePaths) -> None:
    root = paths.storage_root
    while await run_blocking_until_complete(needs_agent_state_migration, paths):
        # Concurrent invocations in this process wait for the first one to seal the store. The file lock
        # still fails fast if a different process owns the runtime.
        owned: Future[None] = Future()
        with _STORAGE_MIGRATIONS_LOCK:
            pending = _STORAGE_MIGRATIONS.setdefault(root, owned)
        if pending is not owned:
            await asyncio.shield(asyncio.wrap_future(pending))
            continue
        try:
            await _migrate_persistent_storage(paths)
        finally:
            with _STORAGE_MIGRATIONS_LOCK:
                del _STORAGE_MIGRATIONS[root]
            owned.set_result(None)
        return


async def _migrate_persistent_storage(paths: RuntimePaths) -> None:
    lock_path = tracking_dir(paths) / "runtime.lock"
    lock = try_exclusive_file_lock(lock_path)
    if lock is None:
        msg = f"Agent state v2 migration requires exclusive access; another MindRoom process holds {lock_path}"
        raise StorageFormatError(msg)
    try:
        if not await run_blocking_until_complete(needs_agent_state_migration, paths):
            return
        await migrate_private_storage(paths)
        blockers: list[str] = []
        await migrate_state_root_records(paths, blockers=blockers)
        if blockers:
            raise agent_state_prerequisites_error(blockers)
        await run_blocking_until_complete(migrate_agent_state, paths.storage_root)
    finally:
        release_file_lock(lock)


async def _open_session(
    validate: Callable[..., ValidatedConfig],
    storage: str | Path | None,
    *,
    session_id: str,
    minimal: bool = False,
) -> _OpenSession:
    async with AsyncExitStack() as stack:
        root = stack.enter_context(headless_storage(storage))
        config, paths, workdir, identity, local = validate(storage=root, temporary_storage=storage is None)
        if storage is not None:
            await _prepare_persistent_storage(paths)
        elif "postgres" in (config.session_storage.backend, config.workflow_runs.backend):
            # Closing the invocation can delete its SQLite files, not rows in a shared database.
            config = config.model_copy(
                update={"session_storage": StoreDatabaseConfig(), "workflow_runs": StoreDatabaseConfig()},
            )
        name = identity.agent_name
        scope = HistoryScope(kind="team" if name in config.teams else "agent", scope_id=name)
        if session_database_settings(paths, config).backend == "postgres":
            store = await asyncio.to_thread(
                create_scope_session_storage,
                scope=scope,
                config=config,
                runtime_paths=paths,
                execution_identity=identity,
            )
            database = store.identity_key
        else:
            database = scope_session_database_path(
                scope=scope,
                config=config,
                runtime_paths=paths,
                execution_identity=identity,
            ).resolve()
        stack.enter_context(_reserve_conversation(database, session_id))
        plugins = load_and_check_plugins(config, paths, identity, local, minimal=minimal)
        stack.push_async_callback(aclose_tool_call_logs, paths.storage_root)
        persist_offline_entity_accounts(config, paths)
        authority = await stack.enter_async_context(_requester_context(config, paths, identity, plugins=plugins))
        reachable = reachable_agents(config, name)
        tools = plugins.tools
        mcp = await stack.enter_async_context(_headless_mcp_scope(config, paths, reachable, tools))
        await stack.enter_async_context(_headless_http_connections())
        if storage is None:
            await stack.enter_async_context(temporary_storage_live_sessions(paths.storage_root))

        jobs = None
        if (
            scope.kind == "agent"
            and not minimal
            and not workflow_problems(config, paths)
            and "workflow" in resolve_agent_tools(config, name, tools).tool_names
        ):
            job_stack = await stack.enter_async_context(AsyncExitStack())
            jobs = DetachedSessionJobs(job_stack, identity)
        return _OpenSession(stack.pop_all(), authority, identity, workdir, tools, mcp, reachable, jobs)


@asynccontextmanager
async def _turn_scope(
    opened: _OpenSession,
    authority: DetachedRequesterContext,
    request_headers: RequestHeadersSpec | None,
    *,
    minimal: bool = False,
) -> AsyncIterator[None]:
    config, paths, identity = authority.config, authority.runtime_paths, opened.identity
    ready = take_turn_readiness()
    async with agent_cli_scope(
        config,
        paths,
        identity,
        minimal=minimal,
        tools=opened.tools,
        reachable=opened.reachable,
    ):
        with (
            mcp_server_manager_scope(opened.mcp),
            detached_authority_scope(authority, identity),
            detached_child_run_scope(),
            tool_workdir(opened.workdir),
            background_runtime_scope(paths, None),
            _headers_scope(identity.agent_name, request_headers),
        ):
            if ready is not None:
                ready()
            yield


def _session_id(session_id: str | None) -> str:
    if session_id is not None and not is_headless_session_id(session_id):
        msg = "session_id must be 'headless:' followed by 32 lowercase hexadecimal characters"
        raise ValueError(msg)
    return session_id if session_id is not None else f"headless:{uuid4().hex}"


_ACTIVE_SENDS: ContextVar[tuple[_TurnControl, ...]] = ContextVar("headless_active_sends", default=())


class _RuntimeOptions(TypedDict, total=False):
    storage: str | Path | None
    config_dir: str | Path | None
    hooks: Sequence[HookCallback]
    workdir: str | Path | None
    requester_id: str | None
    request_headers: RequestHeadersSpec | None
    goal: bool
    max_model_calls: int | None
    on_approval: ApprovalHandler | None
    approval_timeout: float | None


class _AgentOptions(_RuntimeOptions, total=False):
    minimal: bool
    max_cost_usd: float | None
    child_budget_fraction: float
    cost_budget: RunCostBudget | None
    wall_budget: WallTimeBudget | None


class _SendOptions(TypedDict, total=False):
    max_cost_usd: float | None
    child_budget_fraction: float | None
    goal: bool | None
    max_model_calls: int | None
    request_headers: RequestHeadersSpec | None
    on_event: EventHandler | None
    include_reasoning: bool


class _TurnOptions(_AgentOptions, total=False):
    toolkits: Sequence[Toolkit] | Mapping[str, Sequence[Toolkit]]
    on_event: EventHandler | None
    include_reasoning: bool


class _RunAgentOptions(_AgentOptions, total=False):
    on_event: EventHandler | None
    include_reasoning: bool
    provider: str
    instructions: str | Sequence[str]
    tools: Sequence[str]
    toolkits: Sequence[Toolkit]
    session_id: str | None


class _RunTeamOptions(_RuntimeOptions, total=False):
    config_path: str | Path | None
    toolkits: Sequence[Toolkit] | Mapping[str, Sequence[Toolkit]]
    on_event: EventHandler | None
    include_reasoning: bool
    session_id: str | None


def _validate_budget_options(max_cost_usd: float | None, cost_budget: RunCostBudget | None) -> None:
    if max_cost_usd is not None and cost_budget is not None:
        msg = "Pass either max_cost_usd or cost_budget, not both."
        raise ValueError(msg)


class HeadlessSession:
    """An async context manager for sequential, steerable turns in one headless conversation.

    Omit storage for invocation-local SQLite history and workflow runs in a temporary directory. Configured PostgreSQL
    stores are used only with an explicit storage path. An optional approval callback decides only the foreground call
    it receives; ``pause_for_approval`` ends the reply there for a later ``resume()``. A cost limit counts known spend
    across sends and their descendants. It is checked between requests, so in-flight calls can overshoot it. A supplied
    ``cost_budget`` replaces the configured cap and child fraction; ``wall_budget`` only supplies telemetry.
    """

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        agent: str,
        storage: str | Path | None = None,
        config_dir: str | Path | None = None,
        config_path: str | Path | None = None,
        toolkits: Sequence[Toolkit] | Mapping[str, Sequence[Toolkit]] = (),
        hooks: Sequence[HookCallback] = (),
        workdir: str | Path | None = None,
        requester_id: str | None = None,
        request_headers: RequestHeadersSpec | None = None,
        minimal: bool = False,
        goal: bool = False,
        max_model_calls: int | None = None,
        max_cost_usd: float | None = None,
        child_budget_fraction: float = DEFAULT_CHILD_BUDGET_FRACTION,
        cost_budget: RunCostBudget | None = None,
        wall_budget: WallTimeBudget | None = None,
        session_id: str | None = None,
        on_approval: ApprovalHandler | None = None,
        approval_timeout: float | None = None,
        pause_for_approval: bool = False,
    ) -> None:
        _validate_goal(goal)
        _validate_model_call_limit(max_model_calls)
        _validate_approval(on_approval, approval_timeout, minimal=minimal)
        if pause_for_approval and (storage is None or on_approval or approval_timeout is not None or minimal):
            msg = "pause_for_approval requires storage, without on_approval, approval_timeout, or minimal=True"
            raise HeadlessConfigError([msg])
        self._session_id = _session_id(session_id)
        self._storage = storage
        self._on_approval = on_approval
        self._approval_timeout = approval_timeout
        self._pause_for_approval = pause_for_approval
        # The pause this open session made and its live ledger; a reopened session has only what the run stores.
        self._paused_ledger: tuple[PauseRecord, RunCostBudget | None] | None = None
        self._validate = partial(
            validated_config,
            config,
            agent=agent,
            config_dir=config_dir,
            config_path=config_path,
            toolkits=toolkits,
            hooks=hooks,
            workdir=workdir,
            requester_id=requester_id,
            minimal=minimal,
            session_id=self._session_id,
        )
        self._minimal = minimal
        self._goal = goal
        self._request_headers = request_headers
        self._max_model_calls = max_model_calls
        _validate_budget_options(max_cost_usd, cost_budget)
        if cost_budget is None:
            validate_child_budget_fraction(child_budget_fraction)
            if max_cost_usd is not None:
                cost_budget = RunCostBudget(max_cost_usd, child_budget_fraction)
        self._child_budget_fraction = (
            child_budget_fraction if cost_budget is None else cost_budget.child_budget_fraction
        )
        self._cost_budget = cost_budget
        self._wall_budget = wall_budget
        self._loop: asyncio.AbstractEventLoop | None = None
        self._entering = False
        self._open: _OpenSession | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._active: _TurnControl | None = None

    @classmethod
    def from_agent(
        cls,
        *,
        model: str | Mapping[str, Any],
        provider: str = "openai",
        instructions: str | Sequence[str] = (),
        tools: Sequence[str] = (),
        toolkits: Sequence[Toolkit] = (),
        storage: str | Path | None = None,
        config_dir: str | Path | None = None,
        hooks: Sequence[HookCallback] = (),
        workdir: str | Path | None = None,
        session_id: str | None = None,
        requester_id: str | None = None,
        request_headers: RequestHeadersSpec | None = None,
        minimal: bool = False,
        goal: bool = False,
        max_model_calls: int | None = None,
        max_cost_usd: float | None = None,
        child_budget_fraction: float = DEFAULT_CHILD_BUDGET_FRACTION,
        cost_budget: RunCostBudget | None = None,
        wall_budget: WallTimeBudget | None = None,
        on_approval: ApprovalHandler | None = None,
        approval_timeout: float | None = None,
        pause_for_approval: bool = False,
    ) -> Self:
        """Create a single-agent session without authoring config; model IDs are passed through verbatim."""
        return cls(
            build_ad_hoc_agent_config(model, provider, instructions, tools, requester_id=requester_id),
            agent="agent",
            toolkits=toolkits,
            storage=storage,
            config_dir=config_dir,
            hooks=hooks,
            workdir=workdir,
            session_id=session_id,
            requester_id=requester_id,
            request_headers=request_headers,
            minimal=minimal,
            goal=goal,
            max_model_calls=max_model_calls,
            max_cost_usd=max_cost_usd,
            child_budget_fraction=child_budget_fraction,
            cost_budget=cost_budget,
            wall_budget=wall_budget,
            on_approval=on_approval,
            approval_timeout=approval_timeout,
            pause_for_approval=pause_for_approval,
        )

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
        self._entering = True
        try:
            self._open = await _open_session(
                self._validate,
                self._storage,
                session_id=self.session_id,
                minimal=self._minimal,
            )
        finally:
            self._entering = False
        return self

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        """Close this session when leaving its context."""
        await self.close()

    async def close(self) -> None:
        """Release resources on the entering loop, cancelling and draining any active send first.

        If startup is still pending, this raises RuntimeError. Wait for entry to finish or cancel and await it first.
        """
        if self._loop is None:
            msg = "HeadlessSession was not entered"
            raise RuntimeError(msg)
        self._check_loop()
        if self._entering:
            msg = "HeadlessSession cannot be closed while starting"
            raise RuntimeError(msg)
        if self._active is not None and any(active is self._active for active in _ACTIVE_SENDS.get()):
            msg = "HeadlessSession cannot be closed from its active send"
            raise RuntimeError(msg)
        if (opened := self._open) is not None:
            self._open = None
            if self._active is not None and self._active.jobs is not None:
                self._active.jobs.freeze()
            self._close_task = asyncio.create_task(self._teardown(opened))
        if self._close_task is not None:
            await wait_for_future_until_complete(self._close_task)

    async def _teardown(self, opened: _OpenSession) -> None:
        try:
            if (active := self._active) is not None:
                active.settle()
                active.task.cancel()
                # The send task may join this teardown in __aexit__; wait for the send, not the task.
                await active.send_finished
        finally:
            await opened.stack.aclose()

    def _check_loop(self) -> None:
        if asyncio.get_running_loop() is not self._loop:
            msg = "HeadlessSession must be used on its entering event loop"
            raise RuntimeError(msg)

    def _require_open(self) -> _OpenSession:
        if self._open is None:
            msg = "HeadlessSession is not open"
            raise RuntimeError(msg)
        self._check_loop()
        return self._open

    async def _paused_reply(self, opened: _OpenSession) -> PausedReply | None:
        config, paths = opened.authority.config, opened.authority.runtime_paths
        return await run_blocking_until_complete(load_paused_reply, config, paths, opened.identity, self.session_id)

    async def pending_approvals(self) -> tuple[HeadlessApprovalRequest, ...]:
        """Read the calls of this conversation that wait for a decision, whichever process paused them."""
        paused = await self._paused_reply(self._require_open())
        return () if paused is None else paused.pending_approvals

    @overload
    async def send[ModelT: BaseModel](
        self,
        prompt: str,
        *,
        schema: type[ModelT],
        **options: Unpack[_SendOptions],
    ) -> HeadlessResult[ModelT]: ...

    @overload
    async def send(
        self,
        prompt: str,
        *,
        schema: Mapping[str, Any],
        **options: Unpack[_SendOptions],
    ) -> HeadlessResult[JsonValue]: ...

    @overload
    async def send(
        self,
        prompt: str,
        *,
        schema: _Schema | None = None,
        **options: Unpack[_SendOptions],
    ) -> HeadlessResult: ...

    async def send(
        self,
        prompt: str,
        *,
        goal: bool | None = None,
        max_model_calls: int | None = None,
        max_cost_usd: float | None = None,
        child_budget_fraction: float | None = None,
        request_headers: RequestHeadersSpec | None = None,
        on_event: EventHandler | None = None,
        include_reasoning: bool = False,
        schema: _Schema | None = None,
    ) -> HeadlessResult:
        """Answer a prompt, optionally observing live events and validating the final text against a schema.

        The observer runs in stream order and may be sync or async. Its errors abort the turn and propagate.
        Reasoning text is opt-in; the returned result is authoritative, not a concatenation of all events.
        A send's cost limit counts only this send and never overrides a tighter session limit.
        The child fraction defaults to the session's fraction and can tighten its reserve for this send.
        The cost limit counts priced root and descendant runs, not separate helper requests such as history compaction.
        """
        _validate_goal(goal, allow_none=True)
        opened = self._require_open()
        structured = _StructuredOutput.prepare(schema, prompt)
        cost_budget = None
        if max_cost_usd is not None or child_budget_fraction is not None:
            fraction = self._child_budget_fraction if child_budget_fraction is None else child_budget_fraction
            validate_child_budget_fraction(fraction)
            if self._cost_budget is not None:
                cost_budget = self._cost_budget.for_send(max_cost_usd, fraction)
            elif max_cost_usd is not None:
                cost_budget = RunCostBudget(max_cost_usd, fraction)
        return await self._send(
            opened,
            prompt,
            goal=goal,
            max_model_calls=max_model_calls,
            cost_budget=cost_budget,
            request_headers=request_headers,
            on_event=on_event,
            include_reasoning=include_reasoning,
            structured=structured,
        )

    async def resume(
        self,
        decisions: Mapping[str, bool | HeadlessApprovalDecision],
        *,
        on_event: EventHandler | None = None,
        include_reasoning: bool = False,
    ) -> HeadlessResult:
        """Finish the reply that paused, with one decision per pending ``approval_id``, in this process or a later one.

        Only the requester whose message paused may decide. An approved call runs at most once with its stored
        arguments, and the reply keeps its original cost and model-call limits. The result covers the whole reply.
        """
        opened = self._require_open()
        if not self._pause_for_approval:
            msg = "resume() needs a session opened with pause_for_approval=True"
            raise RuntimeError(msg)
        return await self._send(
            opened,
            "",
            goal=False,
            on_event=on_event,
            include_reasoning=include_reasoning,
            structured=None,
            decisions=decisions,
        )

    async def _send(  # noqa: C901, PLR0912, PLR0915 - One send owns the model loop, turn scopes, and result finalization.
        self,
        opened: _OpenSession,
        prompt: str,
        *,
        goal: bool | None = None,
        max_model_calls: int | None = None,
        request_headers: RequestHeadersSpec | None = None,
        on_event: EventHandler | None,
        include_reasoning: bool,
        structured: _StructuredOutput | None,
        cost_budget: RunCostBudget | None = None,
        decisions: Mapping[str, bool | HeadlessApprovalDecision] | None = None,
    ) -> HeadlessResult:
        if self._active is not None:
            msg = "HeadlessSession already has an active send"
            raise RuntimeError(msg)
        on_result = take_turn_result_callback()
        _validate_model_call_limit(max_model_calls)
        identity, authority = opened.identity, opened.authority
        agent, config, paths = identity.agent_name, authority.config, authority.runtime_paths
        effective_goal = self._goal if goal is None else goal
        limit = self._max_model_calls if max_model_calls is None else max_model_calls
        budget = ModelCallBudget(limit) if limit is not None else None
        effective_headers = self._request_headers if request_headers is None else request_headers
        task = asyncio.current_task()
        assert task is not None
        cost_budget = cost_budget or self._cost_budget
        control = _TurnControl(task, config, cost_budget)
        self._active = control
        token = _ACTIVE_SENDS.set((*_ACTIVE_SENDS.get(), control))
        undelivered: tuple[str, ...] | None = None
        pending: tuple[HeadlessApprovalRequest, ...] = ()
        try:
            paused, answer, model_name = None, ai_response, None
            if self._storage is not None:
                try:
                    paused = await self._paused_reply(opened)
                except Exception as error:
                    if decisions is not None:
                        raise
                    answer = partial(unreadable_reply, error)
            charge = None
            if decisions is not None:
                ledger = self._paused_ledger
                if ledger is not None and paused is not None and ledger[0] == paused.record:
                    # This session paused the reply, so its live ledger already holds everything spent.
                    control.cost_budget = ledger[1]
                elif paused is not None:
                    control.restore_caps(paused.record, self._child_budget_fraction)
                    charge = control.charge_paused_turn
                paused = decided_reply(paused, decisions, identity.requester_id)
                cost_budget, budget = control.cost_budget, ModelCallBudget(paused.record.max_model_calls)
                prompt, model_name = paused.record.prompt, paused.record.model_name
            elif paused is not None:
                await settle_undecided_reply(paused)
            scope = ModelScope(entity=agent, explicit=model_name)
            model = resolve_turn_model(config, paths, scope, TurnBudget(None, identity.requester_id))
            if decisions is not None and paused is not None:
                answer = partial(continue_reply, paused, model, charge)
            approval_plan = opened.approval_plan(self._on_approval, self._approval_timeout, control.interrupted)
            if self._pause_for_approval:
                caps = control.reply_caps
                approval_plan = PausingApprovals(config, paths, opened.tools, None, prompt, caps).plan
            if cost_budget is not None:
                _warn_if_unpriced(config, model.model_name, cost_budget)
            turn = detached_turn_context(
                agent,
                session_id=self.session_id,
                execution_identity=identity,
                model_name=model.model_name,
                prompt=prompt,
            )
            owner_run = OwnerRun(OwnerRunOption.GOAL, f"headless:{turn.correlation_id}") if effective_goal else None
            if not workflow_problems(config, paths):
                if opened.jobs is not None:
                    control.jobs = DetachedJobTurn(opened.jobs, turn.correlation_id)
                bind_workflow = partial(
                    partial,
                    workdir=opened.workdir,
                    mcp=opened.mcp,
                    headers=partial(_headers_scope, agent, effective_headers),
                )
                authority = replace(
                    authority,
                    job_host=control.jobs,
                    workflow_host=HeadlessWorkflowHost(
                        lead=identity,
                        correlation_id=turn.correlation_id,
                        execute=bind_workflow(execute_tool_workflow),
                        recover=recover_tool_workflows,
                        prepare_job=bind_workflow(prepare_workflow_job),
                    ),
                )
            observer = None if on_event is None else _Events(on_event, include_reasoning).emit

            async def observe(chunk: StreamInputChunk) -> None:
                # The lead has billed this request and the announced tools have not started yet.
                if isinstance(chunk, ToolStarted):
                    control.record_spend(control.record)
                if observer is not None:
                    await observer(chunk)

            with run_cost_budget_scope(cost_budget), wall_time_budget_scope(self._wall_budget):
                async with _turn_scope(opened, authority, effective_headers, minimal=self._minimal):
                    async with control.job_lifetime(paths, self.session_id):
                        try:
                            result = await answer(
                                replace(
                                    turn,
                                    show_tool_calls=False,
                                    show_reasoning=include_reasoning,
                                    agent_mode="minimal" if self._minimal else "standard",
                                    model_prompt=None if structured is None else structured.model_prompt,
                                    preserve_raw_prompt=structured is not None,
                                    owner_run=owner_run,
                                ),
                                paths,
                                config,
                                sinks=TurnSinks(
                                    turn_recorder=control.turn_recorder,
                                    subagent_cost=control.subagent_cost,
                                    model_call_budget=budget,
                                    loop_control=control,
                                    inline_tool_approval=approval_plan,
                                ),
                                on_update=observe if cost_budget is not None else observer,
                            )
                        except ResponsePausedForApproval as pause:
                            paused = await self._paused_reply(opened) if self._pause_for_approval else None
                            if paused is None:
                                raise
                            pending = paused.pending_approvals
                            self._paused_ledger = paused.record, cost_budget
                            # Jobs that end with this send add their cost to the paused run, which its resume counts.
                            control.turn_recorder.run_id = paused.run.run_id
                            text = "" if pause.presentation is None else pause.presentation.response_text
                            result = TurnResult(text, model_calls=paused.run.model_calls or 0)
                    undelivered = control.steering.close()
                    # A tool or request-limit stop can bypass both loop hooks after the last billed call.
                    control.record_spend(control.record)
                    metadata = result.run_metadata
                    error = ai_run_error_from_metadata(metadata) or (
                        result.failed.error_info if result.failed is not None else None
                    )
                    failed = result.stop_reason == "error"
                    reply = HeadlessResult(
                        text=result.text,
                        completed=not failed and not pending,
                        failed=failed,
                        tool_calls=metadata.get(AI_RUN_METADATA_KEY, {}).get("tools", {}).get("count", 0),
                        run_metadata=metadata
                        if cost_budget is None
                        else {**metadata, "run_cost_budget": cost_budget.format_budget_status()},
                        stop_reason="pending_approval"
                        if pending
                        else "max_cost_usd"
                        if control.budget_stopped and not failed
                        else result.stop_reason,
                        model_calls=result.model_calls,
                        error=HeadlessError(type=error["kind"], message=error["summary"]) if error else None,
                        undelivered_steers=undelivered,
                        pending_approvals=pending,
                    )
                    if structured is not None:
                        reply = structured.validate(reply, final_text_at_cost_limit=control.final_text_at_cost_limit)
                    if on_result is not None:
                        on_result(reply)
        finally:
            control.discard_unsent()
            _ACTIVE_SENDS.reset(token)
            self._active = None
            control.send_finished.set_result(None)
            if undelivered is None:
                control.steering.close()
                control.record_spend(control.record)
        return reply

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
        if control.jobs is not None:
            control.jobs.release_for_steering()

    def interrupt(self) -> bool:
        """Signal the active send to stop at a safe boundary; return false when idle or closed."""
        if self._open is None or (control := self._active) is None or control.steering.closed:
            return False
        self._check_loop()
        control.interrupted.set()
        if control.jobs is not None:
            control.jobs.stop()
        return True


@overload
async def run_turn[ModelT: BaseModel](
    config: Mapping[str, Any],
    *,
    agent: str,
    prompt: str,
    schema: type[ModelT],
    **options: Unpack[_TurnOptions],
) -> HeadlessResult[ModelT]: ...


@overload
async def run_turn(
    config: Mapping[str, Any],
    *,
    agent: str,
    prompt: str,
    schema: Mapping[str, Any],
    **options: Unpack[_TurnOptions],
) -> HeadlessResult[JsonValue]: ...


@overload
async def run_turn(
    config: Mapping[str, Any],
    *,
    agent: str,
    prompt: str,
    schema: _Schema | None = None,
    **options: Unpack[_TurnOptions],
) -> HeadlessResult: ...


async def run_turn(
    config: Mapping[str, Any],
    *,
    agent: str,
    prompt: str,
    storage: str | Path | None = None,
    config_dir: str | Path | None = None,
    toolkits: Sequence[Toolkit] | Mapping[str, Sequence[Toolkit]] = (),
    hooks: Sequence[HookCallback] = (),
    workdir: str | Path | None = None,
    requester_id: str | None = None,
    request_headers: RequestHeadersSpec | None = None,
    minimal: bool = False,
    goal: bool = False,
    max_model_calls: int | None = None,
    max_cost_usd: float | None = None,
    child_budget_fraction: float = DEFAULT_CHILD_BUDGET_FRACTION,
    cost_budget: RunCostBudget | None = None,
    wall_budget: WallTimeBudget | None = None,
    on_event: EventHandler | None = None,
    include_reasoning: bool = False,
    schema: _Schema | None = None,
    on_approval: ApprovalHandler | None = None,
    approval_timeout: float | None = None,
) -> HeadlessResult:
    """Answer ``prompt`` in a new conversation, using temporary storage unless a path is supplied.

    With ``minimal=True``, the lead agent reaches its tools through Bash and cannot use inline approvals.
    ``max_model_calls`` limits lead requests. ``max_cost_usd`` limits known spend at request boundaries and
    ``child_budget_fraction`` reserves the rest for the lead. Cancelling the call drains the turn and its tools.
    The cap excludes separately billed helper requests such as history compaction.
    """
    structured = _StructuredOutput.prepare(schema, prompt)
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
        goal=goal,
        max_model_calls=max_model_calls,
        max_cost_usd=max_cost_usd,
        child_budget_fraction=child_budget_fraction,
        cost_budget=cost_budget,
        wall_budget=wall_budget,
        on_approval=on_approval,
        approval_timeout=approval_timeout,
    ) as session:
        return await session._send(
            session._require_open(),
            prompt,
            on_event=on_event,
            include_reasoning=include_reasoning,
            structured=structured,
        )


@overload
async def run_agent[ModelT: BaseModel](
    prompt: str,
    *,
    model: str | Mapping[str, Any],
    schema: type[ModelT],
    **options: Unpack[_RunAgentOptions],
) -> HeadlessResult[ModelT]: ...


@overload
async def run_agent(
    prompt: str,
    *,
    model: str | Mapping[str, Any],
    schema: Mapping[str, Any],
    **options: Unpack[_RunAgentOptions],
) -> HeadlessResult[JsonValue]: ...


@overload
async def run_agent(
    prompt: str,
    *,
    model: str | Mapping[str, Any],
    schema: _Schema | None = None,
    **options: Unpack[_RunAgentOptions],
) -> HeadlessResult: ...


async def run_agent(
    prompt: str,
    *,
    model: str | Mapping[str, Any],
    provider: str = "openai",
    instructions: str | Sequence[str] = (),
    tools: Sequence[str] = (),
    toolkits: Sequence[Toolkit] = (),
    storage: str | Path | None = None,
    config_dir: str | Path | None = None,
    hooks: Sequence[HookCallback] = (),
    workdir: str | Path | None = None,
    session_id: str | None = None,
    requester_id: str | None = None,
    request_headers: RequestHeadersSpec | None = None,
    minimal: bool = False,
    goal: bool = False,
    max_model_calls: int | None = None,
    max_cost_usd: float | None = None,
    child_budget_fraction: float = DEFAULT_CHILD_BUDGET_FRACTION,
    cost_budget: RunCostBudget | None = None,
    wall_budget: WallTimeBudget | None = None,
    on_event: EventHandler | None = None,
    include_reasoning: bool = False,
    schema: _Schema | None = None,
    on_approval: ApprovalHandler | None = None,
    approval_timeout: float | None = None,
) -> HeadlessResult:
    """Run a single agent without authoring config. Toolkits are borrowed and memory is disabled."""
    structured = _StructuredOutput.prepare(schema, prompt)
    async with HeadlessSession.from_agent(
        model=model,
        provider=provider,
        instructions=instructions,
        tools=tools,
        toolkits=toolkits,
        storage=storage,
        config_dir=config_dir,
        hooks=hooks,
        workdir=workdir,
        session_id=session_id,
        requester_id=requester_id,
        request_headers=request_headers,
        minimal=minimal,
        goal=goal,
        max_model_calls=max_model_calls,
        max_cost_usd=max_cost_usd,
        child_budget_fraction=child_budget_fraction,
        cost_budget=cost_budget,
        wall_budget=wall_budget,
        on_approval=on_approval,
        approval_timeout=approval_timeout,
    ) as session:
        return await session._send(
            session._require_open(),
            prompt,
            on_event=on_event,
            include_reasoning=include_reasoning,
            structured=structured,
        )


@overload
async def run_team[ModelT: BaseModel](
    config: Mapping[str, Any],
    *,
    team: str,
    prompt: str,
    schema: type[ModelT],
    **options: Unpack[_RunTeamOptions],
) -> HeadlessResult[ModelT]: ...


@overload
async def run_team(
    config: Mapping[str, Any],
    *,
    team: str,
    prompt: str,
    schema: Mapping[str, Any],
    **options: Unpack[_RunTeamOptions],
) -> HeadlessResult[JsonValue]: ...


@overload
async def run_team(
    config: Mapping[str, Any],
    *,
    team: str,
    prompt: str,
    schema: _Schema | None = None,
    **options: Unpack[_RunTeamOptions],
) -> HeadlessResult: ...


async def run_team(
    config: Mapping[str, Any],
    *,
    team: str,
    prompt: str,
    storage: str | Path | None = None,
    config_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    toolkits: Sequence[Toolkit] | Mapping[str, Sequence[Toolkit]] = (),
    hooks: Sequence[HookCallback] = (),
    workdir: str | Path | None = None,
    requester_id: str | None = None,
    request_headers: RequestHeadersSpec | None = None,
    goal: bool = False,
    max_model_calls: int | None = None,
    on_event: EventHandler | None = None,
    include_reasoning: bool = False,
    schema: _Schema | None = None,
    on_approval: ApprovalHandler | None = None,
    approval_timeout: float | None = None,
    session_id: str | None = None,
) -> HeadlessResult:
    """Run one configured team turn; the result's text is only the leader's answer, not the members' prose."""
    on_result = take_turn_result_callback()
    _validate_goal(goal)
    _validate_model_call_limit(max_model_calls)
    _validate_approval(on_approval, approval_timeout)
    structured = _StructuredOutput.prepare(schema, prompt)
    session_id = _session_id(session_id)
    owner_run = OwnerRun(OwnerRunOption.GOAL, f"headless:{uuid4().hex}") if goal else None
    opened = await _open_session(
        partial(
            validated_config,
            config,
            agent=team,
            config_dir=config_dir,
            config_path=config_path,
            toolkits=toolkits,
            hooks=hooks,
            workdir=workdir,
            requester_id=requester_id,
            minimal=False,
            session_id=session_id,
            team=True,
        ),
        storage,
        session_id=session_id,
    )
    try:
        observer = None if on_event is None else _Events(on_event, include_reasoning).emit
        async with _turn_scope(opened, opened.authority, request_headers):
            turn = await run_detached_team(
                opened.authority.config,
                opened.authority.runtime_paths,
                opened.identity,
                prompt,
                session_id=session_id,
                max_model_calls=max_model_calls,
                model_prompt=None if structured is None else structured.model_prompt,
                observe=observer,
                inline_tool_approval=opened.approval_plan(on_approval, approval_timeout, None),
                owner_run=owner_run,
            )
            settled = HeadlessResult(
                text=turn.text,
                completed=turn.error is None,
                failed=turn.error is not None,
                tool_calls=turn.metadata.get(AI_RUN_METADATA_KEY, {}).get("tools", {}).get("count", 0),
                run_metadata=turn.metadata,
                stop_reason=turn.stop_reason,
                model_calls=turn.model_calls,
                error=HeadlessError(*turn.error) if turn.error is not None else None,
            )
            if structured is not None:
                settled = structured.validate(settled)
            if on_result is not None:
                on_result(settled)
        return settled
    finally:
        await run_coroutine_until_complete(opened.stack.aclose())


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
    cost = workflow_cost_limit(max_cost_usd)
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
    usage = run_usage(store, run.run_id)
    # These facts are part of tool-result receipts, not the existing Python API usage shape.
    usage.pop("steps", None)
    usage.pop("ctx_peak_tokens", None)
    return HeadlessWorkflowResult(
        run.run_id,
        run.state,
        cast("JsonValue", run.result),
        run.error,
        tuple(
            HeadlessWorkflowNode(f"n{n.seq}", n.key, n.kind, n.label, n.name, n.state, n.generation, n.cached)
            for n in nodes
        ),
        HeadlessWorkflowUsage(**usage),
    )


async def run_workflow(
    config: Mapping[str, Any],
    *,
    agent: str,
    storage: str | Path,
    config_dir: str | Path | None = None,
    toolkits: Sequence[Toolkit] | Mapping[str, Sequence[Toolkit]] = (),
    hooks: Sequence[HookCallback] = (),
    source: str | None = None,
    name: str | None = None,
    args: Mapping[str, JsonValue] | None = None,
    workdir: str | Path | None = None,
    requester_id: str | None = None,
    request_headers: RequestHeadersSpec | None = None,
    max_concurrent: int = 16,
    max_cost_usd: float | None = None,
    max_wall_seconds: float | None = None,
    cost_budget: RunCostBudget | None = None,
    wall_budget: WallTimeBudget | None = None,
) -> HeadlessWorkflowResult:
    """Run trusted local workflow Python as ``agent`` without a Matrix homeserver.

    Supply either inline ``source`` or the ``name`` of a saved workflow in the owner's workspace. ``workdir``
    changes the file and shell tools' base directory, not the script workspace. Cancellation stops the owned
    process and agent jobs before propagating; a ``max_wall_seconds`` deadline instead returns an interrupted
    result. A supplied ``wall_budget`` only supplies telemetry, and ``cost_budget`` replaces ``max_cost_usd``.
    """
    started = monotonic()
    _validate_budget_options(max_cost_usd, cost_budget)
    try:
        arguments = _workflow_arguments(source, name, args, max_concurrent, max_cost_usd, max_wall_seconds)
        wall_deadline = None if max_wall_seconds is None else started + max_wall_seconds
        effective_wall_budget = wall_budget
        if effective_wall_budget is None and max_wall_seconds is not None:
            effective_wall_budget = WallTimeBudget(started, max_wall_seconds)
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
        await _prepare_persistent_storage(paths)
        plugins = load_and_check_plugins(validated, paths, identity, local, workflow=True)
        persist_offline_entity_accounts(validated, paths)
        async with AsyncExitStack() as stack:
            stack.push_async_callback(aclose_tool_call_logs, paths.storage_root)
            stack.enter_context(detached_child_run_scope())
            stack.enter_context(run_cost_budget_scope(cost_budget))
            stack.enter_context(wall_time_budget_scope(effective_wall_budget))
            async with (
                _requester_context(validated, paths, identity, plugins=plugins) as authority,
                _headless_http_connections(),
                _headless_mcp_scope(validated, paths, reachable_agents(validated, agent), plugins.tools) as mcp,
            ):
                with mcp_server_manager_scope(mcp):
                    async with execute_workflow(
                        DetachedToolRuntime(authority, identity),
                        arguments,
                        workdir=workdir,
                        mcp=mcp,
                        headers=partial(_headers_scope, agent, request_headers),
                        wall_deadline=wall_deadline,
                        standalone=True,
                    ) as (run, store):
                        return await run_blocking_until_complete(_workflow_result, run, store)
    except (ScriptRunManagerError, WorkflowRunStoreError) as exc:
        raise HeadlessConfigError([str(exc)]) from exc
