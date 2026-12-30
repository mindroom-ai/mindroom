"""Managed tool-job lifecycle: recovery, revocation, follow-ups, and retention."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NoReturn
from uuid import uuid4

from mindroom.ai_policy import current_ai_policy_scope
from mindroom.authorization import accessed_entities
from mindroom.constants import EXACT_MENTIONS_KEY
from mindroom.contacts.parties import remote_target
from mindroom.contacts.turns import contact_room
from mindroom.custom_tools.job import JobTools
from mindroom.custom_tools.subagent_parent import SubagentParentTools
from mindroom.custom_tools.workflow import continued_workflow_job, stopped_workflow_job
from mindroom.custom_tools.workflow_peers import WorkflowPeerTools
from mindroom.delegation.background import delegation_child, reconcile_delegation
from mindroom.delegation.continuation import continued_subagent_job
from mindroom.delegation.lifecycle import (
    DelegationPendingError,
    active_delegation_edges,
    bot_in_room,
    caller_grants_child,
    delegation_grant,
    execution_caller_access,
    requester_access,
    running_child_run,
    transport_allows_actor,
    workflow_runs_agent,
)
from mindroom.delegation.parent_updates import latest_blocker_seq
from mindroom.delegation.recovery import interrupt_stopped_child
from mindroom.delegation.storage import freeze_delegation_storage
from mindroom.delegation.workers import dedicated_worker_caller_refusal
from mindroom.event_journal import turn_rows
from mindroom.logging_config import get_logger
from mindroom.matrix.client_delivery import send_message_result
from mindroom.matrix.mentions import format_user_mention
from mindroom.matrix.message_builder import build_message_content, markdown_to_html
from mindroom.matrix.provenance import TurnOutput
from mindroom.matrix.state import matrix_state_for_runtime
from mindroom.matrix_content_keys import CONVERSATION_CONTENT_KEY
from mindroom.matrix_identifiers import is_concrete_matrix_user_id
from mindroom.message_target import MessageTarget
from mindroom.requester_identity import is_human_requester_id
from mindroom.session_storage.checkpoint import retry_checkpoint_read
from mindroom.tool_jobs.approvals import end_tool_call_approval, prune_job_approvals
from mindroom.tool_jobs.authorization import locally_allowed, toolkit_offered
from mindroom.tool_jobs.conversation import current_source_turn, restored_job_context, unheld_jobs
from mindroom.tool_jobs.follow_ups import (
    follow_up_jobs,
    follow_up_turn_restrictions,
    held_jobs,
    held_notice,
    next_blocker_follow_up_id,
    next_follow_up_id,
)
from mindroom.tool_jobs.instances import pin_background_tool_jobs, release_background_tool_jobs
from mindroom.tool_jobs.provenance import function_provenance
from mindroom.tool_jobs.publication import JobStatePublisher
from mindroom.tool_jobs.runtime import (
    DESKTOP_PAIRING_REF_KEY,
    BackgroundJob,
    BackgroundOutcome,
    JobAccessError,
    JobGrant,
    JobRecoveryBlockedError,
    ToolJobRuntime,
    is_workflow_node_job,
    parent_channel,
    register_background_runtime,
)
from mindroom.tool_system.context_scope import get_detached_requester_context, get_tool_runtime_context
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.settings import ToolConfigOverrideError
from mindroom.workflow_runs.models import TERMINAL_RUN_STATES
from mindroom.workflow_runs.peer_delivery import reconcile_peer_delivery
from mindroom.workflow_runs.store import workflow_store_read_errors

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Mapping

    import nio

    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.tool_jobs.conversation_key import ConversationKey
    from mindroom.tool_jobs.execution_authority import JobTool
    from mindroom.tool_jobs.instances import ToolJobInstance
    from mindroom.tool_system.plugins import ConfigPlugins
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.turn_restrictions import TurnRestrictions
    from mindroom.workflow_runs.engine import WorkflowEngine

__all__ = ["ToolJobRuntimeCoordinator"]

type _RoomSource = tuple[AgentBot, nio.AsyncClient]
type _TransportReady = Callable[[], Awaitable[bool]]

logger = get_logger(__name__)
# How long the worker sleeps between passes without a change, which also sets how soon a running job past its grace is listed.
_RETRY_SECONDS = 5.0
_SHUTDOWN_PUBLICATION_TIMEOUT_SECONDS = 2.0
# How long a stopped subagent job waits for its requester's access once its bot and room are ready.
_ACCESS_WAIT_SECONDS = 600.0
_REFUSED_NOT_AUTHORIZED = "Tool execution is no longer authorized for this caller."
_REFUSED_RUNTIME_UNAVAILABLE = "This tool is currently unavailable in the current runtime."
_REFUSED_PLUGIN_NOT_LOADED = "The plugin that supplied this tool for this turn did not load in the current runtime."


def _refuse_execution(
    owner: ToolExecutionIdentity,
    tool: JobTool,
    *,
    constructed_toolkit: str | None,
    reason: str,
    message: str = _REFUSED_NOT_AUTHORIZED,
) -> NoReturn:
    """Log one structured execution refusal without arguments, paths, or raw plugin errors, then raise."""
    logger.warning(
        "Refused tool execution",
        agent_name=owner.agent_name,
        tool_name=tool.function.name,
        toolkit_name=tool.toolkit_name,
        constructed_toolkit=constructed_toolkit,
        reason=reason,
    )
    raise JobAccessError(message)


def _unavailability_reason(
    live_plugins: ConfigPlugins,
    construction: object,
    check_local: Callable[..., bool],
) -> tuple[str, str] | None:
    """Diagnose whether ``locally_allowed`` refused solely due to tool/plugin unavailability; never permits."""
    if not isinstance(construction, dict) or not isinstance(constructed_name := construction.get("name"), str):
        return None
    live_tools = live_plugins.tools
    if constructed_name in live_tools.runtime_unavailable:
        diagnostic_tools = replace(live_tools, runtime_unavailable=live_tools.runtime_unavailable - {constructed_name})
        result = ("runtime_unavailable", _REFUSED_RUNTIME_UNAVAILABLE)
    elif constructed_name not in live_tools.entries:
        context = get_tool_runtime_context()
        raw_origin = construction.get("factory_origin")
        factory_origin = (
            raw_origin if isinstance(raw_origin, list) and all(isinstance(part, str) for part in raw_origin) else None
        )
        source = context.plugins.plugin_tool_source(constructed_name, factory_origin) if context is not None else None
        if source is None or not live_plugins.has_unloaded_plugin_root(source[0]):
            return None
        diagnostic_tools = replace(
            live_tools,
            entries=MappingProxyType({**live_tools.entries, constructed_name: source[1]}),
            unavailable=MappingProxyType({k: v for k, v in live_tools.unavailable.items() if k != constructed_name}),
        )
        result = ("plugin_not_loaded", _REFUSED_PLUGIN_NOT_LOADED)
    else:
        return None
    try:
        return result if check_local(tools=diagnostic_tools) else None
    except ToolConfigOverrideError:
        return None


def _is_subagent_job(job: BackgroundJob) -> bool:
    """Return whether a restart leaves the job running to continue it: a subagent's turn continues, a tool call never."""
    return job.kind == "delegation" and (job.depth == 0 or is_workflow_node_job(job))


def _continues(job: BackgroundJob) -> bool:
    """Return whether a restart leaves the job running to continue it: also a workflow run's job, which waits again."""
    return _is_subagent_job(job) or job.kind == "workflow"


def _cache_revocation_grant(job: BackgroundJob) -> bool:
    """Desktop pairing readiness and a workflow child bot's room roster can change outside the snapshot."""
    return job.toolkit_name != "desktop" and (
        job.kind != "delegation" or delegation_grant(delegation_child(job)) != "workflow"
    )


def _mention_held_notice_requester(
    config: Config,
    runtime_paths: RuntimePaths,
    key: ConversationKey,
    jobs: Iterable[BackgroundJob],
) -> bool:
    """Return whether a held-jobs notice should mention ``key.requester_id`` as a human requester."""
    if not is_concrete_matrix_user_id(key.requester_id) or not is_human_requester_id(
        key.requester_id,
        config,
        runtime_paths,
    ):
        return False
    agents = {name for name in (key.recipient, *(job.owner.agent_name for job in jobs)) if name in config.agents}
    return not any(
        remote_target(config, runtime_paths, agent_name, key.requester_id) is not None
        or contact_room(config, runtime_paths, key.room_id, agent_name) is not None
        for agent_name in agents
    )


async def _post_held_notice(
    client: nio.AsyncClient,
    key: ConversationKey,
    txn: str,
    text: str,
    *,
    mention_requester: bool,
    turn_restrictions: TurnRestrictions,
) -> bool:
    """Post the agent's notice that the limit holds jobs; a failed send is retried on a later pass, as the same transaction."""
    if mention_requester:
        plain_mention, mentioned_user_ids, markdown_mention = format_user_mention(key.requester_id)
        body, formatted_body = f"{plain_mention} {text}", markdown_to_html(f"{markdown_mention} {text}")
    else:
        body, formatted_body, mentioned_user_ids = text, None, []
    # Exact mentions prevent job titles from adding agents to thread history or waking anyone else.
    content = build_message_content(
        body,
        formatted_body=formatted_body,
        thread_event_id=key.thread_id,
        latest_thread_event_id=key.thread_id,
        extra_content={
            "msgtype": "m.text" if mention_requester else "m.notice",
            CONVERSATION_CONTENT_KEY: True,
            EXACT_MENTIONS_KEY: True,
            "m.mentions": {"user_ids": mentioned_user_ids},
        },
    )
    delivered = await send_message_result(
        client,
        key.room_id,
        content,
        provenance=TurnOutput(turn_restrictions),
        operation="send_job_hold",
        transaction_id=txn,
    )
    return delivered is not None


def _key_order(key: ConversationKey) -> tuple[str, str, str, str, bool]:
    return (key.recipient, key.room_id, key.thread_id or "", key.requester_id, key.silent)


@dataclass
class ToolJobRuntimeCoordinator:
    """Own the background job runtime; replies deliver outcomes."""

    runtime_paths: RuntimePaths
    config_provider: Callable[[], Config]
    bot_provider: Callable[[str], AgentBot | None]
    agent_reply_memberships: AgentReplyMembershipIndex
    # The event journal jobs are kept in; it outlives this coordinator.
    journal_provider: Callable[[], EventJournalStore]
    # Whether an entity's bot failed to start for good, so a job that waits for it to continue ends instead.
    entity_unavailable: Callable[[str], bool] = lambda _entity_name: False
    # The workflow engine, which says how the run of a stopped workflow job ended; None where no runs exist.
    workflow_engine: Callable[[], WorkflowEngine] | None = None
    # The orchestrator replaces its config on reload; providers that edit it in place must not opt in.
    stable_config_snapshots: bool = False
    # When each stopped job's requester's access was first found unresolved under a synced bot, by the loop's clock.
    _unresolved_since: dict[str, float] = field(default_factory=dict, init=False)
    _room_roster_probes: dict[_RoomSource, asyncio.Task[frozenset[str] | None]] = field(
        default_factory=dict,
        init=False,
    )
    _room_retention_probes: dict[tuple[_RoomSource, str, int], asyncio.Task[bool | None]] = field(
        default_factory=dict,
        init=False,
    )
    _instance: ToolJobInstance | None = field(default=None, init=False)
    _runtime: ToolJobRuntime | None = field(default=None, init=False)
    _task: asyncio.Task[None] | None = field(default=None, init=False)
    _cancelled_task: asyncio.Task[None] | None = field(default=None, init=False)
    _initialized: bool = field(default=False, init=False)
    _recovered: bool = field(default=False, init=False)
    _journal: EventJournalStore | None = field(default=None, init=False)
    _publisher: JobStatePublisher = field(default_factory=JobStatePublisher, init=False)
    _shutdown_publication_finished: bool = field(default=False, init=False)
    # Follow-ups this process admitted for jobs still waiting to be reported, which later passes leave alone.
    _admitted_follow_ups: set[str] = field(default_factory=set, init=False)
    # Held-jobs notices this process posted, by the jobs each names; kept until one of those jobs is reported or gone.
    _sent_notices: dict[str, frozenset[str]] = field(default_factory=dict, init=False)
    _sent_notice_revisions: dict[str, tuple[ConversationKey, int]] = field(default_factory=dict, init=False)
    # Pure follow-up/held-notice IDs cached per candidate bucket revision so unchanged buckets skip hashing.
    _follow_up_known: dict[ConversationKey, tuple[int, frozenset[str]]] = field(default_factory=dict, init=False)
    _follow_up_known_runtime: ToolJobRuntime | None = field(default=None, init=False)

    def publish_authorizer(self) -> ToolJobInstance:
        """Publish live execution checks before starting jobs or opening their journal."""
        if (instance := self._instance) is None:
            self._instance = instance = pin_background_tool_jobs(self.config_provider(), self.runtime_paths)
        instance.authorize_execution = self._authorize_execution
        return instance

    def release_instance(self) -> None:
        """Withdraw the published instance even if orderly shutdown cannot finish."""
        if self._instance is not None:
            release_background_tool_jobs(self.runtime_paths, self._instance)
            self._instance = None

    async def initialize(self) -> None:
        """Build the job runtime when the instance runs jobs, before dispatch can start."""
        if self._initialized:
            return
        instance = self.publish_authorizer()
        self._journal = journal = self.journal_provider()
        # With background jobs off, saved jobs wait untouched for the next enabled start, which reports them.
        if instance.settings.enabled:
            store = journal.tool_jobs(uuid4().hex)
            # Take the jobs over before dispatch starts, fencing any runtime that still writes from before;
            # the first sync recovers them, and a later one never takes them back from a newer process.
            await store.take_ownership()
            self._runtime = ToolJobRuntime(
                store,
                grant=self._grant,
                authorize_execution=self._authorize_execution,
                cancel=self._interrupt,
                continues=_continues,
                source_turn=current_source_turn,
                reply_stopped=self._reply_stopped,
                workflow_cost=self._reconcile_workflow_job_cost,
            )
        self._initialized = True

    @property
    def runtime(self) -> ToolJobRuntime:
        """The job owner an enabled instance created at startup; a stopped or disabled coordinator has none."""
        if self._runtime is None:
            msg = "Background tool jobs are not running."
            raise RuntimeError(msg)
        return self._runtime

    async def _reconcile_workflow_job_cost(self, job: BackgroundJob) -> tuple[float | None, bool] | None:
        """Resolve this job's invocation in the workflow ledger when its result is claimed."""
        if job.kind != "workflow" or self.workflow_engine is None:
            return None
        if not isinstance(run_id := job.adapter.get("workflow"), str) or not run_id:
            return None
        engine = self.workflow_engine()
        try:
            run = await asyncio.to_thread(engine.store.get_run, run_id)
        except workflow_store_read_errors():
            # A pruned or unavailable ledger cannot tell us the price of a saved result.
            return None, True
        still_running = run.owner == job.job_id and run.state not in TERMINAL_RUN_STATES
        if still_running and job.status in ("cancelled", "denied"):
            # The job journal can settle a saved Stop before workflow recovery reconciles its child spend.
            await engine.cancel(
                run_id,
                owner=job.job_id,
                **engine.job_stop(run, "The run's job was stopped before its next attempt started."),
            )
            still_running = False
        try:
            cost = await asyncio.to_thread(engine.store.invocation_cost, run_id, job.job_id)
        except workflow_store_read_errors():
            return None, True
        if cost is None:
            return (None, True) if still_running else None
        return cost.usd, cost.unknown or still_running

    async def _interrupt(self, job: BackgroundJob) -> BackgroundOutcome | None:
        """Settle a stopped job's own cleanup and reconcile a subagent's child; the save of its end denies its cards."""
        engine = self.workflow_engine() if job.kind == "workflow" and self.workflow_engine else None
        # A Stop that a restart found saved: the job's own handler is gone, and a run that ended keeps its report.
        if engine and (outcome := await stopped_workflow_job(engine, job, live=False)):
            return outcome
        if job.kind != "delegation":
            # A gated tool call that runs as a job may wait on its approval card.
            return end_tool_call_approval(job)
        config = self.config_provider()
        with retry_checkpoint_read(JobRecoveryBlockedError):
            return await reconcile_delegation(
                job,
                config=config,
                cleanup=partial(
                    interrupt_stopped_child,
                    config=config,
                    runtime_paths=self.runtime_paths,
                    cancel_reason="Background execution was cancelled; tools were not replayed.",
                ),
                runtime_paths=self.runtime_paths,
            )

    async def _reply_stopped(self, job: BackgroundJob) -> bool:
        """Return whether the reply that started a job recorded a Stop since the job began.

        The reply's record is the authority for a Stop: it holds one the process that recorded it did not live to
        apply to the job. A reply stopped and regenerated before the job began does not count.
        """
        if job.reply_id is None or (bot := self.bot_provider(job.owner.recipient)) is None:
            return False
        reply = await bot.journal_principal().replies.load(job.reply_id)
        return reply is not None and reply.stop_receipt_order != job.reply_stop_order

    def _grant(self, job: BackgroundJob) -> JobGrant:
        stopped = self._runtime is not None and self._runtime.is_awaiting_continuation(job.job_id)
        access, joined = self._grants(job, stopped=stopped)
        return "pending" if joined is None and access == "allowed" else access

    def _grants(self, job: BackgroundJob, *, stopped: bool) -> tuple[JobGrant, bool | None]:
        """Check access separately from the target membership required by a room-only workflow call."""
        config = self.config_provider()
        owner = job.owner
        if owner.channel != "matrix" or owner.requester_id is None or owner.room_id is None:
            return "denied", False
        if owner.agent_name not in config.agents:
            return "denied", False
        answers_for_caller = job.depth == 0 or is_workflow_node_job(job)
        entities = (
            accessed_entities(config, owner.recipient, owner.agent_name) if answers_for_caller else {owner.agent_name}
        )
        tools = config_plugins(config, self.runtime_paths).tools
        runs: bool | None = True
        if job.kind == "delegation":
            child = delegation_child(job)
            child_name = child.child_agent_name
            grant = delegation_grant(child)
            if grant == "workflow" and not workflow_runs_agent(owner.agent_name, child_name, config, False):
                if stopped and config.matrix_sync.mode == "sliding":
                    runs = self._target_joined(child_name, owner.room_id, config)
                else:
                    runs = bot_in_room(self.bot_provider(child_name), owner.room_id)
            if (
                not caller_grants_child(owner.agent_name, child_name, config, grant)
                or child_name not in config.agents
                or child.storage_bindings != freeze_delegation_storage(config, child.storage_bindings)
                or runs is False
            ):
                return "denied", False
            if grant != "workflow" or child_name != owner.agent_name:
                # A run's copy of its own agent keeps the access the requester has to that agent, as its dispatch
                # said (`authorize_delegation`): possibly only through the team that answers.
                entities.add(child_name)
        elif not (
            # A run's job answers for the run, not for one call: its agent must still have the toolkit.
            toolkit_offered(config, owner, tools=tools, name="workflow", depth=job.depth)
            if job.kind == "workflow"
            else locally_allowed(
                config,
                owner,
                tools=tools,
                tool_name=job.tool_name,
                toolkit_name=job.toolkit_name,
                origin=job.adapter.get("origin", {}),
                depth=job.depth,
                authority=job.adapter.get("authority", {}),
                runtime_paths=self.runtime_paths,
                # A pairing generation authorizes live work, not access to its saved result.
                **(
                    {DESKTOP_PAIRING_REF_KEY: job.adapter[DESKTOP_PAIRING_REF_KEY]}
                    if not job.is_terminal and DESKTOP_PAIRING_REF_KEY in job.adapter
                    else {}
                ),
            )
        ):
            return "denied", False
        if answers_for_caller and not transport_allows_actor(config, owner.recipient, owner.agent_name):
            return "denied", False
        access = requester_access(
            config,
            owner.requester_id,
            owner.room_id,
            entities,
            self.runtime_paths,
            self.agent_reply_memberships,
        )
        return access, runs

    def _authorize_execution(
        self,
        owner: ToolExecutionIdentity,
        tool: JobTool,
        arguments: Mapping[str, Any] | None = None,
    ) -> None:
        """Recheck retained functions immediately before application execution."""
        if isinstance(tool.toolkit, JobTools) and running_child_run() is None:
            return  # Root controls check their exact stored owner through the runtime.

        config = self.config_provider()
        if tool.sandboxed and get_tool_runtime_context() is None and (detached := get_detached_requester_context()):
            if (
                detached.runtime_paths != self.runtime_paths
                or detached.requester_id != owner.requester_id
                or (live := detached.config_provider()) is None
            ):
                _refuse_execution(owner, tool, constructed_toolkit=None, reason="detached_authority_unavailable")
            # The API can publish a save before the coordinator applies it. Neither snapshot may override a denial.
            if live is not config:
                self._authorize_execution_for_config(live, owner, tool, arguments)
        self._authorize_execution_for_config(config, owner, tool, arguments)

    def _authorize_execution_for_config(
        self,
        config: Config,
        owner: ToolExecutionIdentity,
        tool: JobTool,
        arguments: Mapping[str, Any] | None,
    ) -> None:
        """Check the retained function against one source of live authority."""
        edges = active_delegation_edges(owner)
        construction = tool.authority.get("construction")
        constructed_name = (
            construction.get("name")
            if isinstance(construction, dict) and isinstance(construction.get("name"), str)
            else None
        )
        # The immediate caller granted this sandbox, not necessarily the transport or root agent.
        if tool.sandboxed and edges and dedicated_worker_caller_refusal(edges[-1][0], config, self.runtime_paths):
            _refuse_execution(owner, tool, constructed_toolkit=constructed_name, reason="dedicated_worker_revoked")

        # Evaluate caller, transport, delegation, and requester access before inspecting tool availability.
        caller_failure, access = execution_caller_access(
            config,
            owner,
            edges,
            self.runtime_paths,
            self.agent_reply_memberships,
        )
        if isinstance(tool.toolkit, WorkflowPeerTools | SubagentParentTools):
            # Runtime-attached to a live child; authorize its binding instead of config tools.
            if owner.agent_name not in config.agents or not tool.toolkit.matches_caller(owner):
                reason = (
                    "workflow_peer_mismatch"
                    if isinstance(tool.toolkit, WorkflowPeerTools)
                    else "subagent_parent_mismatch"
                )
                _refuse_execution(owner, tool, constructed_toolkit=constructed_name, reason=reason)
            if caller_failure is not None:
                _refuse_execution(owner, tool, constructed_toolkit=constructed_name, reason=caller_failure)
            return

        if caller_failure is not None:
            _refuse_execution(owner, tool, constructed_toolkit=constructed_name, reason=caller_failure)

        if isinstance(tool.toolkit, JobTools):
            if not edges:
                _refuse_execution(owner, tool, constructed_toolkit=constructed_name, reason="job_owner_mismatch")
            return

        live_plugins = config_plugins(config, self.runtime_paths)
        check_local = partial(
            locally_allowed,
            config,
            owner,
            tool_name=tool.function.name,
            toolkit_name=tool.toolkit_name,
            origin=function_provenance(tool, arguments),
            depth=len(edges),
            authority=dict(tool.authority),
            runtime_paths=self.runtime_paths,
            sandboxed=tool.sandboxed,
        )
        if not check_local(tools=live_plugins.tools):
            diagnostic = (
                _unavailability_reason(live_plugins, construction, check_local) if access == "allowed" else None
            )
            reason, message = diagnostic or ("not_locally_allowed", _REFUSED_NOT_AUTHORIZED)
            _refuse_execution(owner, tool, constructed_toolkit=constructed_name, reason=reason, message=message)

    async def sync(self) -> None:
        """Recover once, publish the service, and wake it after config changes."""
        await self.initialize()
        runtime = self._runtime
        if runtime is None:
            return
        if self._task is None or self._task.done():
            if self._task is not None and not self._task.cancelled():
                error = self._task.exception()
                if error is not None:
                    logger.error("Tool job worker stopped; restarting", error=str(error))
            await self._recover(runtime)
            self._task = asyncio.create_task(self._run(), name="tool_job_worker")
        runtime.changed.set()

    async def _recover(self, runtime: ToolJobRuntime) -> None:
        while not self._recovered:
            runtime.changed.clear()
            try:
                await runtime.recover()
            except JobRecoveryBlockedError:
                logger.warning("Tool job recovery blocked; retrying")
                with suppress(TimeoutError):
                    await asyncio.wait_for(runtime.changed.wait(), timeout=_RETRY_SECONDS)
            else:
                self._recovered = True
                register_background_runtime(self.runtime_paths, runtime)

    def _cancel_task(self, task: asyncio.Task[None] | None) -> None:
        """Cancel the worker once, independently of its own timeouts."""
        if task is not None and task is not self._cancelled_task and not task.done():
            task.cancel()
            self._cancelled_task = task

    def begin_shutdown(self) -> None:
        """Cancel the worker and its executions now; quiesce still joins both."""
        self._cancel_task(self._task)
        if self._runtime is not None:
            self._runtime.begin_shutdown()

    async def quiesce(self) -> None:
        """Stop the worker and execution while live response owners finish their receipts."""
        task, self._task = self._task, None
        if task is not None:
            self._cancel_task(task)
            await asyncio.gather(task, return_exceptions=True)
        probes = (*self._room_roster_probes.values(), *self._room_retention_probes.values())
        self._room_roster_probes.clear()
        self._room_retention_probes.clear()
        for probe in probes:
            probe.cancel()
        await asyncio.gather(*probes, return_exceptions=True)
        if (runtime := self._runtime) is not None:
            await runtime.quiesce()
            if self._shutdown_publication_finished:
                return
            # The jobs it ended leave the rooms' state now; the subagent jobs it kept for the next start to continue
            # stay listed, unless the authored config turned jobs off for that start, when every job, published as
            # ended, clears its room. Jobs turned off while MindRoom is down leave them listed until a start with jobs
            # on, as a crash before a start with jobs off does.
            live = runtime.live_jobs()
            enabled = self.config_provider().background_tool_jobs.enabled
            ended_rooms = runtime.ended_rooms()
            if not enabled:
                ended_rooms |= {(j.owner.recipient, j.owner.room_id) for j in live if j.owner.room_id is not None}
            try:
                async with asyncio.timeout(_SHUTDOWN_PUBLICATION_TIMEOUT_SECONDS):
                    await self._publisher.publish(
                        self.bot_provider,
                        live if enabled else (),
                        awaited=runtime.awaited_job_ids(),
                        ended_rooms=ended_rooms,
                        waiting_on=runtime.waiting_on_by_job(),
                    )
            except TimeoutError:
                logger.warning("background_job_shutdown_publication_timed_out")
            self._shutdown_publication_finished = True

    async def stop(self) -> None:
        """Release the service after response finalization has stopped using its receipts."""
        try:
            try:
                await self.quiesce()
            finally:
                if self._runtime is not None:
                    await self._runtime.shutdown()
        finally:
            self.release_instance()
            self._runtime = self._journal = None
            self._cancelled_task = None
            self._follow_up_known.clear()
            self._sent_notice_revisions.clear()
            self._follow_up_known_runtime = None
            self._initialized = self._recovered = self._shutdown_publication_finished = False

    async def _run(self) -> None:
        next_retention = 0.0
        while True:
            self.runtime.changed.clear()
            try:
                await self._reconcile()
                if asyncio.get_running_loop().time() >= next_retention:
                    await self._expire_ended_jobs()
                    next_retention = asyncio.get_running_loop().time() + 3600
            except Exception:
                logger.exception("Background tool job reconciliation failed; retrying")
            with suppress(TimeoutError):
                await asyncio.wait_for(self.runtime.changed.wait(), timeout=_RETRY_SECONDS)

    async def _reconcile(self) -> None:
        """Stop revoked work, continue what a restart stopped, publish live jobs, and admit follow-ups."""
        runtime = self.runtime
        await runtime.cancel_revoked(
            grant_snapshot=self._revocation_snapshot if self.stable_config_snapshots else None,
            cache_allowed=_cache_revocation_grant,
        )
        await self._continue_stopped_jobs(runtime)
        await self._publisher.publish(
            self.bot_provider,
            runtime.live_jobs(),
            awaited=runtime.awaited_job_ids(),
            ended_rooms=runtime.ended_rooms(),
            waiting_on=runtime.waiting_on_by_job(),
        )
        await self._admit_follow_ups(self.runtime)

    def _revocation_snapshot(self) -> tuple[object, ...]:
        config = self.config_provider()
        try:
            matrix_state = matrix_state_for_runtime(self.runtime_paths)
        except Exception:
            # Config-only revocations can still run without Matrix state.
            logger.warning("Failed to load Matrix state for revocation snapshot; skipping cache", exc_info=True)
            return ()
        return (
            config,
            self.agent_reply_memberships.snapshot,
            config_plugins(config, self.runtime_paths),
            matrix_state,
            current_ai_policy_scope(),
        )

    async def _continue_stopped_jobs(self, runtime: ToolJobRuntime) -> None:
        """Continue each subagent or workflow job a restart stopped, or end it when it cannot go on.

        One job that fails here is retried on the next pass and does not hold up the others.
        """
        jobs = runtime.awaiting_continuation()
        waiting = {job.job_id for job in jobs}
        self._unresolved_since = {job_id: at for job_id, at in self._unresolved_since.items() if job_id in waiting}
        # A completed probe is shared for this pass, not kept as durable membership or retention evidence.
        rosters = [key for key, probe in self._room_roster_probes.items() if probe.done()]
        retentions = [key for key, probe in self._room_retention_probes.items() if probe.done()]
        try:
            # A run's agents before the run: its replay then finds each of them continued or ended.
            for job in sorted(jobs, key=lambda job: job.kind == "workflow"):
                try:
                    await self._continue_stopped_job(runtime, job)
                except Exception:
                    logger.exception("Subagent job a restart stopped was not settled; retrying", job_id=job.job_id)
        finally:
            for source in rosters:
                del self._room_roster_probes[source]
            for key in retentions:
                del self._room_retention_probes[key]

    async def _continue_stopped_job(self, runtime: ToolJobRuntime, job: BackgroundJob) -> None:
        """Continue one stopped job, end it, or leave it for a later pass while its bot or its access is not ready."""
        ready = await self._ready_bot(job)
        if ready is None:
            return
        bot, still_ready = ready
        if isinstance(bot, (str, BackgroundOutcome)):
            reason, outcome = (bot, None) if isinstance(bot, str) else (bot.result, bot)
            logger.info("Subagent job ends instead of continuing after a restart", job_id=job.job_id, reason=reason)
            await runtime.continue_stopped(job.job_id, outcome, still_ready=still_ready)
            return
        context = self._conversation_context(bot, job)
        if context is None:
            return
        # The task starts in this context, so its child runs in its conversation as a reply's job does.
        with tool_runtime_context(context):
            try:
                spec = await (
                    continued_workflow_job(job)
                    if job.kind == "workflow"
                    else continued_subagent_job(job, runtime, reconcile_run=reconcile_peer_delivery)
                )
            except DelegationPendingError:
                # The bot of a run's agent is still starting: a later pass decides.
                return
            except Exception:
                logger.exception("Subagent job could not continue after a restart", job_id=job.job_id)
                spec = "its continuation could not be prepared"
            if isinstance(spec, str):
                logger.info("Subagent job ends instead of continuing after a restart", job_id=job.job_id, reason=spec)
                spec = None
            await runtime.continue_stopped(job.job_id, spec, still_ready=still_ready)

    def _room_source(self, name: str) -> _RoomSource | None:
        if (
            (bot := self.bot_provider(name)) is None
            or not bot.running
            or not bot.accepting_work
            or not bot.first_sync_complete
            or bot.matrix_session_poisoned is True
            or (client := bot.client) is None
        ):
            return None
        return bot, client

    async def _ready_bot(  # noqa: C901, PLR0911 - keep transport guards with the decisions they validate.
        self,
        job: BackgroundJob,
    ) -> tuple[AgentBot | str | BackgroundOutcome, _TransportReady | None] | None:
        """Resolve transport readiness, keeping any room decision guarded until it is acted on."""
        recipient = job.owner.recipient
        if self.entity_unavailable(recipient):
            return f"the bot of {recipient!r} could not start", None
        config = self.config_provider()
        if (source := self._room_source(recipient)) is None:
            return None
        bot, client = source
        room_id = job.owner.room_id
        sliding = config.matrix_sync.mode == "sliding" and room_id is not None
        room = client.rooms.get(room_id) if room_id is not None else None

        def current() -> bool:
            return (
                self._room_source(recipient) == source
                and (not (sliding or self.stable_config_snapshots) or self.config_provider() is config)
                and (room_id is None or client.rooms.get(room_id) is room)
            )

        def joined_here() -> bool | None:
            if sliding and room_id is not None:
                return self._sliding_joined(source, room_id)
            return room_id in client.rooms

        async def still_ready() -> bool:
            if not current() or room_id is None or room_id not in client.rooms:
                return False
            return not sliding or (
                await bot.has_initial_room_state(room_id) and current() and room_id not in client.invited_rooms
            )

        joined = joined_here()
        if joined is False:

            async def still_departed() -> bool:
                return current() and joined_here() is False

            reason = f"the bot of {recipient!r} is no longer in the job's room"
            # Cancellation tells workflow maintenance to stop the owned run rather than launch it from cached state.
            return (BackgroundOutcome("cancelled", reason) if job.kind == "workflow" else reason), still_departed
        if joined is None or (
            sliding and not (self._room_retained(source, room_id, config, current) and await still_ready())
        ):
            return None
        grant, target_joined = self._grants(job, stopped=True)
        if target_joined is not True:
            if target_joined is None and self.entity_unavailable(target := delegation_child(job).child_agent_name):

                async def still_unavailable() -> bool:
                    return (
                        await still_ready()
                        and self.entity_unavailable(target)
                        and self._grants(job, stopped=True)[1] is None
                    )

                return f"the bot of {target!r} could not start", still_unavailable
            return None

        async def access_still(expected: JobGrant) -> bool:
            return await still_ready() and self._grants(job, stopped=True) == (expected, True)

        if grant == "allowed":
            return bot, partial(access_still, "allowed")
        now = asyncio.get_running_loop().time()
        if grant == "pending" and now - self._unresolved_since.setdefault(job.job_id, now) >= _ACCESS_WAIT_SECONDS:
            reason = "its requester's access stayed unresolved after the bot's first sync"
            return reason, partial(access_still, "pending")
        return None

    def _target_joined(self, name: str, room_id: str, config: Config) -> bool | None:
        if (source := self._room_source(name)) is None:
            return None
        joined = self._sliding_joined(source, room_id)
        if joined and not self._observed_join(source, room_id):
            # Request observation for a retained target, but don't authorize a child on a transient roster alone.
            self._room_retained(
                source,
                room_id,
                config,
                lambda: self._room_source(name) == source and self.config_provider() is config,
            )
            return None
        return joined

    @staticmethod
    def _observed_join(source: _RoomSource, room_id: str) -> bool:
        bot, client = source
        return room_id not in client.invited_rooms and room_id in client.rooms and bot.observed_sliding_join(room_id)

    def _sliding_joined(self, source: _RoomSource, room_id: str) -> bool | None:
        """Use a fresh join observation or one bounded authoritative roster per session, never cached rooms alone."""
        bot, client = source
        if self._observed_join(source, room_id):
            return True
        if (probe := self._room_roster_probes.get(source)) is None:
            self._room_roster_probes[source] = asyncio.create_task(
                self._probe_room_evidence(bot.current_joined_room_ids),
            )
        elif probe.done() and (joined := probe.result()) is not None:
            return (None if room_id in client.invited_rooms else True) if room_id in joined else False
        return None

    def _room_retained(self, source: _RoomSource, room_id: str, config: Config, current: Callable[[], bool]) -> bool:
        """Resolve slow retention and subscription off the shared pass, once per room and session."""

        async def retained() -> bool:
            bot, _ = source
            if not await bot.is_room_retained(room_id) or not current():
                return False
            needs_state = not bot.observed_sliding_join(room_id) or not await bot.has_initial_room_state(room_id)
            if needs_state and current():
                await bot.ensure_sliding_room_subscription(room_id)
            return current()

        key = (source, room_id, id(config))
        if (probe := self._room_retention_probes.get(key)) is None:
            self._room_retention_probes[key] = asyncio.create_task(self._probe_room_evidence(retained))
        return probe is not None and probe.done() and probe.result() is True

    @staticmethod
    async def _probe_room_evidence[T](probe: Callable[[], Awaitable[T]]) -> T | None:
        """Bound Matrix retries without holding up reconciliation or Stop."""
        try:
            async with asyncio.timeout(_RETRY_SECONDS):
                return await probe()
        except TimeoutError:
            return None
        except Exception:
            logger.warning("Could not check room evidence for tool jobs", exc_info=True)
            return None

    def _conversation_context(self, bot: AgentBot, job: BackgroundJob) -> ToolRuntimeContext | None:
        """Rebuild a job's turn once its bot can provide a context."""
        owner = job.owner
        if owner.room_id is None or owner.session_id is None or not owner.requester_id:
            return None
        context = bot.tool_runtime_support.context_for_identity(owner)
        if context is None:
            return None
        return restored_job_context(context, job)

    def _known_follow_up_ids(
        self,
        runtime: ToolJobRuntime,
        key: ConversationKey,
        revision: int,
    ) -> frozenset[str]:
        cached = self._follow_up_known.get(key)
        if cached is not None and cached[0] == revision:
            return cached[1]
        group = runtime.follow_up_candidate_jobs(key)
        candidates, held = follow_up_jobs(group), held_jobs(group)
        known_ids = {next_follow_up_id(key, candidates)} if candidates else set()
        if held and not key.silent:
            known_ids.add(held_notice(key, held)[0])
        known = frozenset(known_ids)
        self._follow_up_known[key] = (revision, known)
        return known

    async def _admit_follow_ups(self, runtime: ToolJobRuntime) -> None:
        """Admit one follow-up per conversation whose ended jobs no reply collected, at most the limit in a row.

        A job a follow-up turn started counts that follow-up, so work that keeps starting work stops at the limit;
        a job a human message started counts none. Jobs only the limit holds get one notice instead.
        """
        if self._follow_up_known_runtime is not runtime:
            self._follow_up_known.clear()
            self._sent_notice_revisions.clear()
            self._follow_up_known_runtime = runtime
        due: set[str] = set()
        blocker_keys = runtime.blocker_follow_up_candidate_keys()
        ended_follow_ups: dict[ConversationKey, str] = {}
        holds: dict[str, dict[str, bool]] = {}
        revisions = runtime.follow_up_candidate_revisions()
        for key in sorted(revisions, key=_key_order):
            revision = revisions[key]
            # Jobs an admitted follow-up or a sent notice already reports need no access check again.
            known = self._known_follow_up_ids(runtime, key, revision)
            if not known or all(item in self._admitted_follow_ups or item in self._sent_notices for item in known):
                due |= known
                if admitted := known & self._admitted_follow_ups:
                    ended_follow_ups[key] = next(iter(admitted))
                continue
            # The jobs the requester may still access decide between a follow-up and a notice of jobs the limit holds.
            ended = await runtime.ended_jobs(key, include_cancelled=False)
            if (bot := self.bot_provider(key.recipient)) is None:
                continue
            ended = await unheld_jobs(ended, bot.journal_principal().replies, holds=holds.setdefault(key.recipient, {}))
            if jobs := follow_up_jobs(ended):
                follow_up_id = next_follow_up_id(key, jobs)
                if follow_up_id not in self._admitted_follow_ups:
                    await bot.admit_job_follow_up(
                        key,
                        follow_up_id,
                        turn_restrictions=follow_up_turn_restrictions(jobs),
                    )
                    self._admitted_follow_ups.add(follow_up_id)
                    blocker_keys.discard(key)
                due.add(follow_up_id)
                ended_follow_ups[key] = follow_up_id
            elif not key.silent and (held := held_jobs(ended)) and bot.client is not None:
                notice_id, text = held_notice(key, held)
                if notice_id in self._sent_notices or await _post_held_notice(
                    bot.client,
                    key,
                    notice_id,
                    text,
                    turn_restrictions=follow_up_turn_restrictions(held),
                    mention_requester=_mention_held_notice_requester(
                        self.config_provider(),
                        self.runtime_paths,
                        key,
                        held,
                    ),
                ):
                    self._sent_notices[notice_id] = frozenset(job.job_id for job in held)
                    self._sent_notice_revisions[notice_id] = (key, revision)
        await self._admit_blocker_follow_ups(runtime, blocker_keys, ended_follow_ups)
        # Forget follow-ups whose jobs were reported since, so a long-running process does not keep them all.
        self._admitted_follow_ups &= due
        remaining = runtime.follow_up_candidate_revisions()
        self._prune_sent_notices(runtime, remaining)
        self._follow_up_known = {k: v for k, v in self._follow_up_known.items() if k in remaining}

    async def _admit_blocker_follow_ups(
        self,
        runtime: ToolJobRuntime,
        keys: set[ConversationKey],
        ended_follow_ups: dict[ConversationKey, str],
    ) -> None:
        for key in keys:
            bot = self.bot_provider(key.recipient)
            if bot is None or bot.has_active_response_for_target(
                MessageTarget.resolve(key.room_id, key.thread_id, None),
            ):
                continue
            principal = bot.journal_principal()
            if (ended_id := ended_follow_ups.get(key)) is not None and await principal.is_pending(ended_id):
                continue
            active = await runtime.wakeable_blocker_jobs(key)
            jobs = follow_up_jobs(await unheld_jobs(active, principal.replies))
            if jobs:
                await bot.admit_job_follow_up(
                    key,
                    next_blocker_follow_up_id(key, jobs),
                    subagent_update=True,
                    turn_restrictions=follow_up_turn_restrictions(jobs),
                )
                for job in jobs:
                    await runtime.mark_blocker_woke(job.job_id, latest_blocker_seq(parent_channel(job)))

    def _prune_sent_notices(self, runtime: ToolJobRuntime, remaining: dict[ConversationKey, int]) -> None:
        stale: list[str] = []
        for notice_id, ids in self._sent_notices.items():
            meta = self._sent_notice_revisions.get(notice_id)
            if meta is None:
                if not all(runtime.is_follow_up_candidate(j) for j in ids):
                    stale.append(notice_id)
            elif (current_rev := remaining.get(meta[0])) != meta[1]:
                if current_rev is not None and all(runtime.is_follow_up_candidate(j) for j in ids):
                    self._sent_notice_revisions[notice_id] = (meta[0], current_rev)
                else:
                    stale.append(notice_id)
        for notice_id in stale:
            self._sent_notices.pop(notice_id, None)
            self._sent_notice_revisions.pop(notice_id, None)
        if not self._sent_notices:
            self._sent_notice_revisions.clear()

    async def _expire_ended_jobs(self) -> None:
        """Keep ended jobs for the retention period and as long as response or approval work owns them."""
        journal = self._journal
        if journal is None:
            return
        protected_sessions: set[tuple[str, str]] = set()
        cursor: str | None = None
        while owners := await journal.approval_continuations(limit=100, after=cursor):
            protected_sessions.update((owner.entity_name, owner.session_id) for _principal, owner in owners)
            cursor = owners[-1][1].approval_id
        finished: dict[tuple[str, str], bool] = {}

        async def source_finished(job: BackgroundJob) -> bool:
            if is_workflow_node_job(job) and self.workflow_engine is not None:
                # The call of a run owns its job, until it has an outcome or went with its run.
                child = job.adapter["child"]
                call = (child["workflow_run_id"], child.get("workflow_node_key"), child.get("workflow_generation"))
                return await self.workflow_engine().node_prompt(*call) is None
            entity, source = job.owner.recipient, job.source_event_id
            if (entity, job.owner.session_id) in protected_sessions:
                return False
            if source is None:
                # A control-resumed workflow job has no chat turn that could replay it; the run records its job_id.
                return job.kind == "workflow"
            # The turn that started the job may still need its outcome to recover.
            key = (entity, source)
            if key not in finished:
                if await journal.turn_records(entity).read(turn_rows.is_answered, source):
                    finished[key] = True
                # A turn that ended unanswered, as when its request was deleted, finished once its source settled.
                elif (bot := self.bot_provider(entity)) is not None:
                    principal = bot.journal_principal()
                    admitted = await principal.load_event(source)
                    finished[key] = admitted is not None and not await principal.is_pending(source)
                else:
                    finished[key] = False
            return finished[key]

        expired = await self.runtime.expire_ended(now=datetime.now(UTC), source_finished=source_finished)
        await prune_job_approvals(expired)
