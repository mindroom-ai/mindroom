"""Continue the child turn a restart cut short in a subagent job, as the follow-up its caller would send."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from mindroom.ai import run_delegated_child_response
from mindroom.budgets.limits import remaining_cost_usd
from mindroom.config.model_policy import ModelPolicyError
from mindroom.delegation.background import carried_job_cost, delegation_child, delegation_outcome, reconcile_delegation
from mindroom.delegation.cost import SubagentCost
from mindroom.delegation.execution import delegation_call_job
from mindroom.delegation.lifecycle import (
    DelegationPendingError,
    NodeAdmissionRefusal,
    authorize_delegation,
    original_prompt,
    prepare_child_turn,
    retained_child_own_usage,
    workflow_call_prompt,
    workflow_node_admission,
    workflow_work_left,
)
from mindroom.delegation.parent_updates import PARENT_CHANNEL_KEY
from mindroom.delegation.personas import follow_up_refusal
from mindroom.delegation.policy import check_child_dispatch_policy, delegation_grant
from mindroom.delegation.recovery import (
    confirmation_call_ids,
    interrupt_child,
    paused_for_approval,
    read_child_run,
    settled_subagent,
)
from mindroom.delegation.sessions import SubagentSessionError
from mindroom.delegation.state import (
    APPROVAL_TOOLKITS_KEY,
    CONTINUE_SUBAGENT,
    PARENT_DELEGATION_ID_KEY,
    SPENT_RUNS_KEY,
    interrupted_by_restart,
)
from mindroom.delegation.workers import validate_sandbox_child
from mindroom.history.interrupted_replay import stopped_attempt_account, stored_turn_input
from mindroom.history.run_checkpoint import INTERRUPTED_CALL_RESULT, is_recovered_run
from mindroom.run_metadata_keys import RECEIVED_DELEGATIONS_KEY
from mindroom.session_storage.checkpoint import retry_checkpoint_read
from mindroom.tool_jobs.runtime import JobRecoveryBlockedError, waited_for_approval, waited_for_user
from mindroom.tool_system.events import format_tool_completed_event
from mindroom.tool_system.runtime_context import live_plugins, require_tool_runtime_context
from mindroom.tool_system.tool_function import OUTPUT_PATH_ARGUMENT
from mindroom.usage.turn import predecessor_run_ids

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.state import DelegationChild
    from mindroom.llm.runs import RunRecord
    from mindroom.tool_jobs.runtime import BackgroundJob, BackgroundOutcome, JobSpec, ToolJobRuntime
    from mindroom.tool_system.events import ToolTraceEntry
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["checkpoint_tool_trace", "continuation_prompt", "continued_subagent_job"]

# How many of a job's continuations its saved adapter counts, so the count survives further restarts.
_CONTINUATIONS_KEY = "restart_continuations"
# What the job's latest continuation was sent in place of its task, saved with the job and nowhere a room reads.
_PROMPT_KEY = "continuation_prompt"
# What stands in a saved continuation prompt for the prompt of the workflow run's call, which the run keeps.
_CALL_PROMPT_MARK = "<<mindroom:workflow-call-prompt>>"
# What the job's latest continuation started from having received, in case a restart stops it before its run's first row.
_RECEIPTS_KEY = "continuation_receipts"
# How many restarts may cut one subagent job short before the next one ends it, in case continuing is what stops it.
_RESTART_CONTINUATION_LIMIT = 2
# How much of what the cut-short turn was sent the continuation prompt repeats.
_MAX_TASK_CHARACTERS = 8_000


async def continued_subagent_job(  # noqa: C901, PLR0911, PLR0912 - one restart decision from recovery through job creation
    job: BackgroundJob,
    runtime: ToolJobRuntime,
    *,
    reconcile_run: Callable[[DelegationChild, RunRecord], Awaitable[None]] | None = None,
) -> JobSpec | BackgroundOutcome | str:
    """Return what subagent job ``job`` runs on as after a restart cut its child's turn short, or why it ends instead.

    Called in the tool context of the job's conversation, as a reply's ``continue_subagent`` call is. The child's
    handle is settled first, so this writes state. The job continues only from a turn the restart settled: a turn
    that ended on its own stands, and a turn left paused for an approval holds no run history replays. The
    continuation is a follow-up turn of the same subagent, which the caller's delegation and the requester's access
    must still allow. Its task, which the room shows as the turn's label, stays the cut-short turn's; the child is
    sent the continuation prompt instead (`_continuation_prompt`), after its history, which holds the cut-short run's
    own messages as far as its history limits replay them. The prompt is built here once and saved with the job: only
    this turn's first response starts on it, and a restart that stops the turn before its first call sends it again.

    Only the call of a workflow run is kept from a wait for approvals (`waited_for_approval`), and no restart cut
    that short. Its turn is still paused when the stop left it so: the job then resumes that same turn, asking about
    its calls on the cards they have, with the decisions those hold.
    """
    context = require_tool_runtime_context()
    config, runtime_paths, owner = context.current_config, context.runtime_paths, job.owner
    continuations = job.adapter.get(_CONTINUATIONS_KEY, 0)
    # A job waiting on an approval or its own ask_user was not cut short by work retries.
    for_user = waited_for_user(job)
    if continuations >= _RESTART_CONTINUATION_LIMIT and not (for_user or waited_for_approval(job)):
        return f"restarts already cut it short {continuations + 1} times"
    with retry_checkpoint_read(DelegationPendingError):
        child = await _stopped_turn(job, config, runtime_paths)
        if isinstance(child, str):
            return child
        sent = await _sent_or_resumed(job, child, config, runtime_paths)
        admission = await workflow_node_admission(child, job.job_id) if child.workflow_run_id is not None else None
    run = sent[2] if not isinstance(sent, str) else None
    # Refusing new work must not discard a saved peer acknowledgement.
    if run is not None and reconcile_run is not None:
        await reconcile_run(child, run)
    if isinstance(admission, NodeAdmissionRefusal):
        if child.status == "paused":
            return await _refuse_paused(job, admission, run, config, runtime_paths)
        return admission.reason
    if isinstance(sent, str):
        return sent
    prompt, paused, _ = sent
    authorized = _authorize_continuation(
        child,
        prompt,
        owner=owner,
        config=config,
        runtime_paths=runtime_paths,
        depth=job.depth,
    )
    if isinstance(authorized, str):
        if paused is not None:
            return await _refuse_paused(
                job,
                NodeAdmissionRefusal(authorized, status="failed"),
                run,
                config,
                runtime_paths,
            )
        return authorized
    carried_cost = await _continued_cost(job, child, run, config, runtime_paths, runtime)
    if paused is not None:
        follow_up = child
    else:
        cap = _remaining_restart_cap(job, child, carried_cost)
        if cap == 0:
            return "its child already reached max_cost_usd before the restart"
        try:
            follow_up = prepare_child_turn(
                owner.agent_name,
                child.child_agent_name,
                child.task,
                owner=owner,
                config=authorized,
                runtime_paths=runtime_paths,
                depth=job.depth,
                budget_monitor=context.budget_monitor,
                model=None,
                agent_mode=child.agent_mode,
                previous=child,
                persona=child.persona,
                parent_tool_call_id=child.parent_tool_call_id,
                max_cost_usd=cap,
            )
        except ModelPolicyError as error:
            return delegation_outcome("failed", str(error))
        # The continuation is a turn of the same call of a workflow run, which no other follow-up of its agent is.
        follow_up.workflow_run_id = child.workflow_run_id
        follow_up.workflow_node_key = child.workflow_node_key
        follow_up.workflow_generation = child.workflow_generation
        denial = await check_child_dispatch_policy(
            follow_up,
            task=prompt,
            config=authorized,
            runtime_paths=runtime_paths,
            execution_identity=owner,
            operation="continue",
        )
        if denial is not None:
            # An interruption would let a workflow replay the same refused call. End the job instead.
            return delegation_outcome("failed", denial)
    # A recovered paused child only restores its approval wait here. The real dispatch, including its policy
    # gate and terminal settlement on denial, happens after approval in _run_job_child.
    if child.workflow_run_id is not None:
        with retry_checkpoint_read(DelegationPendingError):
            follow_up.node_timeout_seconds = await workflow_work_left(child, job.job_id)
    if carried_cost is not None:
        follow_up.cost_usd = follow_up.subagents_cost_usd = carried_cost.usd
        follow_up.subagents_cost_unknown = carried_cost.unknown
    arguments = {"subagent_id": child.subagent_id, "message": child.task}
    if OUTPUT_PATH_ARGUMENT in job.adapter:
        arguments[OUTPUT_PATH_ARGUMENT] = job.adapter[OUTPUT_PATH_ARGUMENT]
    orchestrator = context.orchestrator
    spec = delegation_call_job(
        follow_up,
        job_id=job.job_id,
        runtime=runtime,
        owner=owner,
        parent_run_id=None,
        tool_name=CONTINUE_SUBAGENT,
        arguments=arguments,
        run_child=run_delegated_child_response,
        prompt=prompt if paused is None else await _retained_turn_prompt(job, child),
        config=authorized,
        runtime_paths=runtime_paths,
        refresh_scheduler=None if orchestrator is None else orchestrator.knowledge_refresh_scheduler,
        paused=paused,
        carried_cost=carried_cost,
    )
    if not isinstance(spec, str):
        await _record_continuation_adapter(
            spec,
            job,
            child,
            prompt=prompt,
            continuations=continuations + (not for_user),
            paused=paused is not None,
            carried_cost=carried_cost,
        )
    return spec


async def _refuse_paused(
    job: BackgroundJob,
    refusal: NodeAdmissionRefusal,
    run: RunRecord | None,
    config: Config,
    runtime_paths: RuntimePaths,
) -> BackgroundOutcome | str:
    async def settle(child: DelegationChild) -> None:
        await interrupt_child(
            child,
            config=config,
            runtime_paths=runtime_paths,
            reason=refusal.reason,
            status=refusal.status,
            budget_stop=refusal.limit,
            workflow_budget_stop=refusal.workflow_scope,
            undispatched_call_ids=confirmation_call_ids(run),
        )

    try:
        with retry_checkpoint_read(DelegationPendingError):
            outcome = await reconcile_delegation(job, config=config, runtime_paths=runtime_paths, cleanup=settle)
    except JobRecoveryBlockedError as exc:
        raise DelegationPendingError(str(exc)) from exc
    return outcome if outcome is not None else refusal.reason


def _remaining_restart_cap(
    job: BackgroundJob,
    child: DelegationChild,
    carried_cost: SubagentCost | None,
) -> float | None:
    """Deduct only the work since this job last saved its remaining cap."""
    saved = delegation_child(job)
    cap = saved.max_cost_usd
    if cap is None or saved.delegation_id != child.delegation_id:
        # A continuation saved but never reserved its turn still has its full saved remainder.
        return cap
    previous = _retained_restart_cost(job).usd or 0.0
    recovered = carried_cost.usd if carried_cost is not None else None
    spent = max(0.0, max(child.cost_usd or 0.0, recovered or 0.0) - previous)
    return remaining_cost_usd(spent, cap)


def _authorize_continuation(
    child: DelegationChild,
    prompt: str,
    *,
    owner: ToolExecutionIdentity,
    config: Config,
    runtime_paths: RuntimePaths,
    depth: int,
) -> Config | str:
    tools = live_plugins(config, runtime_paths).tools
    refusal = follow_up_refusal(child.persona, owner.agent_name, config, tools, delegation_depth=depth)
    if refusal is not None:
        return refusal
    try:
        authorized = authorize_delegation(
            owner.agent_name,
            child.child_agent_name,
            prompt,
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=owner,
            depth=depth,
            saved_model=child.requested_model_name,
            grant=delegation_grant(child),
        )
    except ModelPolicyError as error:
        return str(error)
    if isinstance(authorized, str):
        return authorized
    sandbox_refusal = validate_sandbox_child(child, authorized, runtime_paths, caller_name=owner.agent_name)
    return sandbox_refusal if sandbox_refusal is not None else authorized


async def _record_continuation_adapter(
    spec: JobSpec,
    job: BackgroundJob,
    child: DelegationChild,
    *,
    prompt: str,
    continuations: int,
    paused: bool,
    carried_cost: SubagentCost | None,
) -> None:
    """Populate ``spec.adapter`` with the state a continuation job carries across further restarts."""
    if paused:
        # The same turn goes on, so the job keeps what it had saved beside its child.
        spec.adapter.update({key: value for key, value in job.adapter.items() if key != "child"})
        return
    spec.adapter.update({_CONTINUATIONS_KEY: continuations, _PROMPT_KEY: prompt})
    if PARENT_CHANNEL_KEY in job.adapter:
        spec.adapter[PARENT_CHANNEL_KEY] = job.adapter[PARENT_CHANNEL_KEY]
    if carried_cost is None:
        # The job stays the call of its workflow run, which reads what each run of the call used and did.
        spec.adapter[SPENT_RUNS_KEY] = [*dict.fromkeys([*job.adapter.get(SPENT_RUNS_KEY, ()), child.run_id])]
        # The run keeps the call's prompt, so the job, whose every snapshot repeats its adapter, keeps a mark
        # in its place.
        asked = await workflow_call_prompt(child) or _CALL_PROMPT_MARK
        spec.adapter[_PROMPT_KEY] = prompt.replace(asked, _CALL_PROMPT_MARK)
    else:
        spec.adapter[_RECEIPTS_KEY] = carried_cost.receipts.copy()
        if carried_cost.received:
            spec.adapter[RECEIVED_DELEGATIONS_KEY] = sorted(carried_cost.received)


async def _continued_cost(
    job: BackgroundJob,
    child: DelegationChild,
    run: RunRecord | None,
    config: Config,
    runtime_paths: RuntimePaths,
    runtime: ToolJobRuntime,
) -> SubagentCost | None:
    """Return what a non-workflow continuation carries; workflow calls track spent runs by attempt."""
    if child.workflow_run_id is not None:
        return None
    cost = _retained_restart_cost(job)
    await _add_interrupted_subagents(child, cost, config, runtime_paths, runtime)
    # A reserved turn cut short by restart may have dispatched work before its first checkpoint.
    own_unknown = child.own_cost_unknown or (run is None and interrupted_by_restart(child))
    if run is not None:
        _, own_usd, usage_unknown = await retained_child_own_usage(child, run, config, runtime_paths)
        own_unknown |= usage_unknown
        ran = {**dict.fromkeys(predecessor_run_ids(run.metadata)), run.run_id: run.metadata}
        received = await carried_job_cost(ran, runtime.receipt_jobs)
        cost.add(received.receipts)
        cost.received.update(received.received)
        if own_usd is not None:
            cost.add({child.delegation_id: own_usd})
    if own_unknown:
        cost.received.add(child.delegation_id)
    cost.unknown |= bool(cost.received)
    return cost


async def _add_interrupted_subagents(
    child: DelegationChild,
    cost: SubagentCost,
    config: Config,
    paths: RuntimePaths,
    runtime: ToolJobRuntime,
) -> None:
    """Recover this turn's unread spend after the journal settles jobs at every depth."""
    by_parent: dict[str, list[BackgroundJob]] = {}
    for job in runtime.retained_jobs():
        parent = job.adapter.get(PARENT_DELEGATION_ID_KEY)
        if isinstance(parent, str) and not job.consumed:
            by_parent.setdefault(parent, []).append(job)

    async def add(parent: DelegationChild, receipts: SubagentCost) -> None:
        for job in by_parent.get(parent.delegation_id, ()):
            child = delegation_child(job)
            if not child.has_job_cost(job.adapter):
                continue
            usd, unknown = child.cost_usd, child.cost_unknown
            if job.status == "interrupted" and child.delegation_id in by_parent:
                # A finished child already includes all its descendants. A restart can cut off that settlement.
                run = await read_child_run(child, config, paths)
                earlier = SubagentCost.from_metadata(run.metadata if run is not None else None)
                await add(child, earlier)
                extra = (earlier.usd or 0.0) - (child.subagents_cost_usd or 0.0)
                if extra > 0:
                    usd = (usd or 0.0) + extra
                unknown |= earlier.unknown
            receipts.record_receipt(child.delegation_id, usd, unknown=unknown)

    await add(child, cost)


def _retained_restart_cost(job: BackgroundJob) -> SubagentCost:
    cost = SubagentCost(dict(job.adapter.get(_RECEIPTS_KEY) or {}))
    cost.add_stored(job.adapter)
    return cost


async def _sent_or_resumed(
    job: BackgroundJob,
    child: DelegationChild,
    config: Config,
    runtime_paths: RuntimePaths,
) -> tuple[str, tuple[RunRecord, Sequence[Sequence[str]]] | None, RunRecord | None] | str:
    """Return what the job's next turn is sent, or the paused turn it resumes and its task, or why it does neither.

    A paused turn comes with the owners of its calls, which the job saved when it asked about them.
    """
    if child.status == "paused":
        owners, run = job.adapter.get(APPROVAL_TOOLKITS_KEY), await paused_for_approval(child, config, runtime_paths)
        return (
            "its paused turn cannot be resumed"
            if owners is None or run is None
            else (stored_turn_input(run.messages).prompt_text or "", (run, owners), run)
        )
    run = await read_child_run(child, config, runtime_paths)
    if run is not None and run.child_budget_stop is not None:
        return run.unfinished_handoff("Restart interrupted the cost-limited child.")
    prompt = await _continuation_prompt(job, child, run, config)
    if prompt is None:
        return "its turn's run holds calls recovery could not finish, as a run paused for a decision does"
    return prompt, None, run


async def _stopped_turn(job: BackgroundJob, config: Config, runtime_paths: RuntimePaths) -> DelegationChild | str:
    """Return the settled child turn a restart cut short under ``job``, or why no such turn is its current one."""
    saved = delegation_child(job)
    try:
        child = await settled_subagent(
            saved.subagent_id,
            owner=job.owner,
            config=config,
            runtime_paths=runtime_paths,
            depth=job.depth,
        )
    except SubagentSessionError as error:
        return str(error)
    # The handle names the turn the job ran. A job that saved a continuation may find the turn before it instead: a
    # second restart stopped it after that save and before the continuation reserved its turn. A manual follow-up's
    # job names a previous turn too, which is not its own to continue.
    continued = _CONTINUATIONS_KEY in job.adapter
    if child.delegation_id not in (saved.delegation_id, saved.previous_delegation_id if continued else None):
        return "its subagent is on another turn than the one the job ran"
    # Only the call of a workflow run waits here from a wait for approvals, with the turn that asked still paused.
    if child.workflow_run_id is not None and child.status == "running":
        msg = "Waiting for the workflow agent's retained turn to settle."
        raise DelegationPendingError(msg)
    if not interrupted_by_restart(child) and not (child.status == "paused" and waited_for_approval(job)):
        return f"its turn ended {child.status} before the restart settled it"
    return child


async def _retained_turn_prompt(job: BackgroundJob, child: DelegationChild) -> str:
    """Recover the turn's unrendered input, including any saved restart continuation."""
    original = await original_prompt(child)
    sent = job.adapter.get(_PROMPT_KEY) or original
    return sent.replace(_CALL_PROMPT_MARK, original) if child.workflow_run_id is not None else sent


async def _continuation_prompt(
    job: BackgroundJob,
    child: DelegationChild,
    run: RunRecord | None,
    config: Config,
) -> str | None:
    """Return what the child is sent to continue cut-short turn ``child``, or None for a run that cannot continue.

    A continuation that was prepared and never reserved its turn is sent what was prepared. A run with calls that
    recovery did not turn into history cannot continue. A turn that called no tool left nothing in history and is sent
    again what it was sent: its task, or the prompt of the continuation it was. Any other turn is sent the
    continuation note, what it was sent, and an account of its run's calls: the child's history limits apply to the
    recovered run as to any turn, and may leave out both.
    """
    sent = await _retained_turn_prompt(job, child)
    if child.delegation_id != delegation_child(job).delegation_id:
        return sent
    if run is None:
        # The call of a workflow run goes on only on proof that its turn called no tool, which no run is not.
        return sent if child.workflow_run_id is None else None
    if not is_recovered_run(run):
        return None if run.tools else sent
    guidance, account = (
        stopped_attempt_account(checkpoint_tool_trace(run, config), partial_text="") if run.tools else ("", "")
    )
    # The prompt of a workflow run's call is sent whole: what it asks for may stand at its end.
    return continuation_prompt(sent, guidance, account, config, clip=child.workflow_run_id is None)


def continuation_prompt(sent: str, guidance: str, account: str, config: Config, *, clip: bool = True) -> str:
    """Tell the agent to continue its original task with the account of the interrupted turn."""
    task = f"{sent[:_MAX_TASK_CHARACTERS]}…" if clip and len(sent) > _MAX_TASK_CHARACTERS else sent
    note = config.get_prompt("SUBAGENT_RESTART_CONTINUATION_PROMPT")
    head = " ".join(part for part in (note, guidance) if part)
    return "\n\n".join(part for part in (head, f"<interrupted_task>\n{task}\n</interrupted_task>", account) if part)


def checkpoint_tool_trace(run: RunRecord, config: Config) -> list[ToolTraceEntry]:
    """Read bounded tool previews even when history limits leave a cut-short run's calls out."""
    preview_limits = config.defaults.tool_trace_preview.to_limits()
    entries = []
    for tool in run.tools or ():
        entry = format_tool_completed_event(tool.call, preview_limits=preview_limits)
        kind = "tool_call_started" if tool.result == INTERRUPTED_CALL_RESULT else entry.type
        entries.append(replace(entry, call=None, type=kind))
    return entries
