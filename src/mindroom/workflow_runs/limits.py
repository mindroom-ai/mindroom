"""Limits, persona ceiling, spend totals, and budget rules for workflow runs."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from functools import cache
from itertools import chain
from operator import itemgetter
from typing import TYPE_CHECKING, Any

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.budgets.limits import limit_reached, validate_max_cost_usd
from mindroom.budgets.run_budget import (
    BudgetLimit,
    binding_budget_facts,
    lookup_workflow_budget_binding,
)
from mindroom.delegation.cost import receive_subagent_cost
from mindroom.delegation.lifecycle import budget_for_child_admission, receiving_budget_status
from mindroom.delegation.state import SubagentPersona
from mindroom.workflow_runs.graph import AGENT_KINDS, redacted_title
from mindroom.workflow_runs.models import LIVE_NODE_STATES, TERMINAL_RUN_STATES, WorkflowRunState
from mindroom.workflow_runs.store import WorkflowRunStoreError, sum_usage

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from mindroom.budgets.run_budget import BudgetStatus
    from mindroom.config.main import Config
    from mindroom.tool_system.runtime_context import ToolExecutionContext
    from mindroom.workflow_runs.models import WorkflowNode, WorkflowRun
    from mindroom.workflow_runs.store import BudgetCallers, BudgetCharge, UsageSummary, UsageTotals, WorkflowRunStore

__all__ = [
    "WorkflowBudgetCutoff",
    "WorkflowLimits",
    "budget_exceeded",
    "ceiling",
    "duration_seconds",
    "fits_ceiling",
    "node_generation_spend_usd",
    "node_runtime_facts",
    "receive_workflow_attempt_cost",
    "received_workflow_budget_stop",
    "route_recovered_charges",
    "run_usage",
    "run_usage_with_breakdown",
    "usd",
    "workflow_cost_limit",
    "workflow_delivery",
    "workflow_delivery_envelope",
    "workflow_runtime_facts",
]

_OVER_BUDGET = "Stopped at the cost limit (${spent} of ${limit})."
_FILTERED_TURN = "A turn that is limited to some of its agent's tools cannot start or resume a workflow."
_USAGE_COUNTS = ("input_tokens", "output_tokens", "tool_calls")
_RESULT_NODES = 10
_EARLIER = "earlier attempts"
_BUCKET_LIMIT = 20
type _UsageRow = dict[str, Any]
type _ChildUsage = tuple[WorkflowRun, _UsageRow]


@dataclass(frozen=True, slots=True)
class WorkflowLimits:
    """The limits one `workflow` toolkit sets for the runs it starts."""

    max_concurrent_runs: int = 8
    max_runtime_hours: float = 72
    max_tool_calls_per_minute: int = 600
    max_concurrent_agents: int | None = None
    # What a run may be projected to cost before its card says it is large; 0 never says so for its cost.
    large_run_notice_usd: float = 10


def ceiling(context: ToolExecutionContext, *saved: Mapping[str, object] | None) -> dict[str, object] | None:
    """Return the persona a run is saved with: what the turn in *context* and every persona of *saved* all keep.

    *saved* is the run's own persona when the turn resumes it, and its outer run's when the turn starts it inside
    that run. A run so never has more than the turn that started it, nor more than a narrower one that resumed it.
    A turn that a filter narrows keeps a list no persona holds, so it is refused.
    """
    if context.tool_function_filter is not None:
        raise WorkflowRunStoreError(_FILTERED_TURN)
    kept = context.persona
    for other in (SubagentPersona.from_dict(persona) for persona in saved if persona is not None):
        kept = (
            other
            if kept is None
            else replace(
                kept,
                tools=_both(kept.tools, other.tools, toolkits=True),
                skills=_both(kept.kept_skills, other.kept_skills),
                knowledge=_both(kept.kept_knowledge, other.kept_knowledge),
            )
        )
    return asdict(kept) if kept is not None else None


def _covers(side: tuple[str, ...] | None, name: str, *, toolkits: bool = False) -> bool:
    return side is None or name in side or (toolkits and name.partition(".")[0] in side)


def _both(
    one: tuple[str, ...] | None,
    other: tuple[str, ...] | None,
    *,
    toolkits: bool = False,
) -> tuple[str, ...] | None:
    """Return the names both lists hold, where None holds every name and a toolkit holds each of its functions."""
    if one is None or other is None:
        return other if one is None else one
    return tuple(
        name
        for name in dict.fromkeys((*one, *other))
        if _covers(one, name, toolkits=toolkits) and _covers(other, name, toolkits=toolkits)
    )


def _within(actual: tuple[str, ...] | None, cap: tuple[str, ...] | None, *, toolkits: bool = False) -> bool:
    return cap is None or (actual is not None and all(_covers(cap, name, toolkits=toolkits) for name in actual))


def fits_ceiling(persona: SubagentPersona | None, cap: SubagentPersona) -> bool:
    """Return whether *persona* stays within *cap*, using the same coverage rule as `ceiling()`."""
    return (
        _within(None if persona is None else persona.tools, cap.tools, toolkits=True)
        and _within(None if persona is None else persona.kept_skills, cap.kept_skills)
        and _within(None if persona is None else persona.kept_knowledge, cap.kept_knowledge)
    )


def run_usage(
    store: WorkflowRunStore,
    run_id: str,
    *,
    root_summary: UsageSummary | None = None,
) -> dict[str, Any]:
    """Return lifetime usage and current-attempt cost, counting nested spend once.

    Nested spend belongs to the caller's attempt that admitted the invocation, not to a later replay.
    """
    run = store.get_run(run_id)
    summary = root_summary or store.usage_summary(run_id, attempt=run.attempt)
    return _run_usage(summary, _child_usage(store, run_id, summary))


async def receive_workflow_attempt_cost(
    store: WorkflowRunStore,
    run: WorkflowRun,
    *,
    nested: bool,
    owner: str | None = None,
    receipt_id: str | None = None,
) -> None:
    """Give an inline caller its invocation's spend, excluding work already charged to an enclosing workflow."""
    if nested:
        return
    key = receipt_id or run.budget_scope_key
    if (resolved_owner := owner or run.owner) is not None:
        if (cost := await run_blocking_until_complete(store.invocation_cost, run.run_id, resolved_owner)) is not None:
            receive_subagent_cost(key, cost.usd, unknown=cost.unknown)
    elif run.script_run_id is not None:
        usage = await run_blocking_until_complete(run_usage, store, run.run_id)
        if usage["attempt_cost_usd"] or usage["cost_unknown"]:
            receive_subagent_cost(key, usage["attempt_cost_usd"] or None, usage["cost_unknown"])


def _charge_scope(
    charge: BudgetCharge,
    path: BudgetCallers,
    tree: Mapping[str, tuple[WorkflowRun, BudgetCallers]],
) -> tuple[str, str | None]:
    # A reopened run can have charges from a different invocation. Use the nearest live scope
    # whose path still matches that invocation, not the run's current caller for an old charge.
    scope, delegate = charge.run_id, charge.delegation_id
    for index, (caller, invoker) in enumerate(path):
        if scope in tree and tree[scope][1] == path[index:]:
            break
        scope, delegate = caller, invoker
    return scope, delegate


def route_recovered_charges(
    root_id: str,
    charges: list[BudgetCharge],
    tree: Mapping[str, tuple[WorkflowRun, BudgetCallers]],
    private_delegates: set[str] | None,
) -> tuple[dict[str, list[float]], list[tuple[str, str | None, BudgetCharge]]]:
    """Route settled usage to its live scope or preserve it only against historical caps."""
    postings = []
    prior: defaultdict[str, list[float]] = defaultdict(list)
    for charge in charges:
        charged = set()
        path = charge.within(root_id)
        if path is not None and (private_delegates is None or (path and path[-1][1] in private_delegates)):
            scope, delegate = _charge_scope(charge, path, tree)
            postings.append((scope, delegate, charge))
            if scope in tree:
                charged = {scope, *(parent for parent, _ in tree[scope][1])}
        # Earlier invocations count against a workflow's cap without charging its current caller.
        for owner in (charge.run_id, *(parent for parent, _ in charge.callers)):
            if owner in tree and owner not in charged:
                prior[owner].append(float(charge.totals["cost_usd"]))
    return prior, postings


def node_generation_spend_usd(store: WorkflowRunStore, node: WorkflowNode) -> float:
    """Sum this generation's turns and the nested spend attributed to those turns."""
    run_id = node.run_id
    history = store.budget_history(run_id)
    summary = history[run_id][1]
    generation = (node.key, node.generation)
    delegates = summary.delegations.get(generation, set()) | {node.links.get("delegation_id")}
    costs = [float(summary.by_generation.get(generation, {}).get("cost_usd", 0.0))]
    for charge in store.budget_charges(history):
        if not (path := charge.within(run_id)):
            continue
        delegate = path[-1][1]
        if delegate is not None and delegate in delegates:
            costs.append(float(charge.totals["cost_usd"]))
        elif charge.legacy:
            # Only old untagged rows can rely on the group that originally started the workflow.
            child_id = _direct_child(charge, path, len(path) - 1)
            group = store.get_node(run_id, f"{node.key}/{child_id}")
            if group is not None and group.links.get("parent_generation", "1") == str(node.generation):
                costs.append(float(charge.totals["cost_usd"]))
    return math.fsum(costs)


def _direct_child(charge: BudgetCharge, path: BudgetCallers, index: int) -> str:
    return path[index - 1][0] if index else charge.run_id


def _attempt_cost(
    charge: BudgetCharge,
    path: BudgetCallers,
    history: Mapping[str, tuple[WorkflowRun, UsageSummary]],
    group: Callable[[str, str], WorkflowNode | None],
) -> float:
    # Walk inwards, considering only the ancestry under which this usage was actually charged.
    # LEGACY_COMPAT: Invocations admitted through v2026.12.350 lack a saved caller attempt.
    # Use the original group for unstamped edges: a new group includes its subtree; a reopened one its current attempt.
    # Coverage: tests/test_workflow_run_store.py::test_budget_charge_attribution.
    for index in range(len(path) - 1, -1, -1):
        parent = path[index][0]
        if parent not in history:
            return 0.0
        if charge.caller_attempts and (attempt := charge.caller_attempts[index]) is not None:
            return float(charge.totals["cost_usd"]) if attempt == history[parent][0].attempt else 0.0
        child = _direct_child(charge, path, index)
        node = group(parent, child)
        if node is None or node.attempt != history[parent][0].attempt:
            return 0.0
        if node.generation == 1:
            return float(charge.totals["cost_usd"])
        if history[child][0].state is WorkflowRunState.STARTING:
            return 0.0
    return charge.attempt_cost_usd


def _child_usage(store: WorkflowRunStore, run_id: str, summary: UsageSummary) -> list[_ChildUsage]:
    # Keep the report's group layout, but price each group from the usage recorded under this owner.
    history = store.budget_history(run_id, root_summary=summary)
    rows: defaultdict[str, list[_UsageRow]] = defaultdict(list)

    @cache
    def group(parent: str, child: str) -> WorkflowNode | None:
        if (entry := history.get(child)) is None:
            return None
        return store.get_node(parent, f"{entry[0].parent_node_key}/{child}")

    for charge in store.budget_charges(history):
        if path := charge.within(run_id):
            child_id = _direct_child(charge, path, len(path) - 1)
            rows[child_id].append({**charge.totals, "attempt_cost_usd": _attempt_cost(charge, path, history, group)})
    return [
        (child, _sum_usage_rows(rows.get(child_id, ())))
        for child_id, (child, _) in history.items()
        if child.parent_run_id == run_id or child_id in rows
    ]


def _sum_usage_rows(rows: Sequence[_UsageRow]) -> _UsageRow:
    return {**sum_usage(rows), "attempt_cost_usd": math.fsum(row["attempt_cost_usd"] for row in rows)}


def _run_usage(summary: UsageSummary, children: Iterable[_ChildUsage]) -> _UsageRow:
    root = {**summary.totals, "attempt_cost_usd": summary.attempt_cost_usd}
    return _sum_usage_rows([root, *(inner for _, inner in children)])


def run_usage_with_breakdown(
    store: WorkflowRunStore,
    run_id: str,
    summary: UsageSummary,
    listed: Sequence[WorkflowNode],
) -> tuple[_UsageRow, dict[str, list[_UsageRow]]]:
    """Read nested usage once for the totals and the breakdown of non-stale calls and past spend."""
    children = _child_usage(store, run_id, summary)
    return _run_usage(summary, children), _breakdown(summary.by_generation, listed, children)


@dataclass(slots=True)
class _PhaseBucket:
    calls: list[WorkflowNode] = field(default_factory=list)
    nested: list[tuple[WorkflowNode, WorkflowRun]] = field(default_factory=list)
    usage: list[UsageTotals] = field(default_factory=list)

    def row(self, phase: str | None) -> _UsageRow:
        states = Counter(node.state.value for node in self.calls)
        start = _phase_time(
            chain(
                (node.started_at for node in self.calls),
                (group.started_at or child.created_at for group, child in self.nested),
            ),
        )
        # An independent resume can outlast the lifetime recorded on the parent's group.
        live = any(node.state in LIVE_NODE_STATES for node in self.calls) or any(
            group.state in LIVE_NODE_STATES or child.state not in TERMINAL_RUN_STATES for group, child in self.nested
        )
        ends = chain(
            (node.ended_at for node in self.calls),
            (stamp for group, child in self.nested for stamp in (group.ended_at, child.finished_at)),
        )
        end = None if live else _phase_time(ends, latest=True)
        return {
            "phase": phase,
            "calls": states.total(),
            "states": states,
            **sum_usage(self.usage),
            "started_at": start,
            "ended_at": end,
            "duration_seconds": duration_seconds(start, end),
        }


def _owns_child_group(parent: WorkflowNode, group: WorkflowNode) -> bool:
    if parent.kind == "group":
        return False
    if (parent_gen := group.links.get("parent_generation")) is not None:
        return parent_gen == str(parent.generation)
    if parent.generation == 1:
        return True
    # An unstamped group that predates the current call belongs to an earlier generation.
    group_start, parent_start = _utc_timestamp(group.started_at), _utc_timestamp(parent.started_at)
    return group_start is None or parent_start is None or group_start >= parent_start


def _add_child_to_phase(
    group: WorkflowNode,
    child_usage: _ChildUsage,
    nodes_by_key: Mapping[str, WorkflowNode],
    phase_buckets: defaultdict[str | None, _PhaseBucket],
) -> bool:
    child, inner = child_usage
    key = child.parent_node_key
    parent = nodes_by_key.get(key) if key is not None else None
    if parent is not None and not _owns_child_group(parent, group):
        # Its group can still be visible after a failed edit; leave its usage for earlier attempts.
        return False
    phase = parent.phase if group.phase is None and parent is not None else group.phase
    bucket = phase_buckets[phase]
    bucket.nested.append((group, child))
    bucket.usage.append(inner)
    return True


def _breakdown(
    by_generation: Mapping[tuple[str, int], UsageTotals],
    listed: Sequence[WorkflowNode],
    children: Sequence[_ChildUsage],
) -> dict[str, list[_UsageRow]]:
    phase_buckets: defaultdict[str | None, _PhaseBucket] = defaultdict(_PhaseBucket)
    model_usage: defaultdict[str | None, list[UsageTotals | None]] = defaultdict(list)
    top: list[tuple[WorkflowNode, UsageTotals]] = []
    residual = dict(by_generation)
    nodes_by_key = {node.key: node for node in listed}
    children_by_group = {f"{child.parent_node_key}/{child.run_id}": (child, used) for child, used in children}
    for node in listed:
        if node.kind == "group":
            child_usage = children_by_group.get(node.key)
            if child_usage is not None and _add_child_to_phase(node, child_usage, nodes_by_key, phase_buckets):
                del children_by_group[node.key]
            continue
        bucket = phase_buckets[node.phase]
        bucket.calls.append(node)
        used = residual.pop((node.key, node.generation), None)
        model = node.links.get("model")
        if used is not None or (model is not None and node.kind in AGENT_KINDS):
            model_usage[model].append(used)
        if used is not None:
            bucket.usage.append(used)
            if _has_usage(used):
                top.append((node, used))

    phases = [bucket.row(phase) for phase, bucket in phase_buckets.items()]
    models: list[_UsageRow] = [
        {"model": model, "calls": len(entries), **sum_usage(entry for entry in entries if entry is not None)}
        for model, entries in model_usage.items()
    ]
    # Synthetic rows live outside the real-name maps, even when their displayed names match.
    stale_children = [used for _, used in children_by_group.values() if _has_usage(used)]
    if residual or stale_children:
        phases.append(_PhaseBucket(usage=[*residual.values(), *stale_children]).row(_EARLIER))
    if residual:
        models.append({"model": _EARLIER, "calls": 0, **sum_usage(residual.values())})
    if nested := [used for _, used in children if _has_usage(used)]:
        models.append({"model": "nested", "calls": len(nested), **sum_usage(nested)})

    # Stable sorting breaks ties in phase order of first appearance.
    phases.sort(key=lambda row: (-row["cost_usd"], -row["calls"]))
    models.sort(key=lambda row: (-row["cost_usd"], -row["calls"], str(row["model"])))
    top.sort(key=lambda pair: (-pair[1]["cost_usd"], -pair[1]["tool_calls"], pair[0].seq))
    return {
        "by_phase": _bounded_rows(phases, "phase"),
        "by_model": _bounded_rows(models, "model"),
        "top_nodes": [
            {
                "id": f"n{node.seq}",
                "label": _display_name(node.label),
                "phase": _display_name(node.phase),
                "model": _display_name(node.links.get("model")),
                "status": node.state.value,
                **used,
                "duration_seconds": duration_seconds(node.started_at, node.ended_at),
            }
            for node, used in top[:5]
        ],
    }


def _has_usage(used: UsageTotals) -> bool:
    return used["cost_usd"] > 0 or bool(used["cost_unknown"]) or any(used[name] > 0 for name in _USAGE_COUNTS)


def _display_name(name: str | None) -> str | None:
    # Unlike a card title, these fields distinguish an explicitly empty string from an absent name.
    return redacted_title(name) if name else name


def _bounded_rows(rows: list[_UsageRow], name: str) -> list[_UsageRow]:
    visible = [row | {name: _display_name(row[name])} for row in rows[:_BUCKET_LIMIT]]
    if len(rows) <= _BUCKET_LIMIT:
        return visible
    rest = rows[_BUCKET_LIMIT:]
    other: _UsageRow = {name: "other", "calls": sum(row["calls"] for row in rest), **sum_usage(rest)}
    if name == "phase":
        states: Counter[str] = Counter()
        for row in rest:
            states.update(row["states"])
        other |= {"states": states, "started_at": None, "ended_at": None, "duration_seconds": None}
    return [*visible, other]


def _phase_time(stamps: Iterable[str | None], *, latest: bool = False) -> str | None:
    # Keep the original timestamp text on the wire.
    dates = ((date, text) for text in stamps if (date := _utc_timestamp(text)) is not None)
    return (max if latest else min)(dates, key=itemgetter(0), default=(None, None))[1]


def _utc_timestamp(text: str | None) -> datetime | None:
    """Treat offset-free timestamps as UTC when ordering events."""
    date = _timestamp(text)
    return date.replace(tzinfo=UTC) if date is not None and date.tzinfo is None else date


def _timestamp(text: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(text) if text is not None else None
    except (TypeError, ValueError):
        return None


def duration_seconds(started_at: str | None, ended_at: str | None) -> float | None:
    """Return elapsed wall-clock seconds from the stored timestamps, if both are usable."""
    start, end = _timestamp(started_at), _timestamp(ended_at)
    if start is None or end is None or (start.tzinfo is None) != (end.tzinfo is None):
        return None
    return round(max(0.0, (end - start).total_seconds()), 3)


def _runtime_facts(status: str, elapsed: float | None, usage: Mapping[str, Any]) -> dict[str, object]:
    """Select the scalar facts shown beside a tool result."""
    return {
        "status": status,
        **({"elapsed_seconds": elapsed} if elapsed is not None else {}),
        **{key: usage[key] for key in ("steps", "cost_usd", "cost_unknown", "ctx_peak_tokens") if key in usage},
    }


def node_runtime_facts(node: WorkflowNode, usage: Mapping[str, Any]) -> dict[str, object]:
    """Summarize a node without reading its output or preview."""
    facts = _runtime_facts(node.state.value, duration_seconds(node.started_at, node.ended_at), usage)
    stop = node.links.get("stop_reason") or (node.error or {}).get("cause") or (node.error or {}).get("kind")
    return facts | ({"stop_reason": stop} if isinstance(stop, str) else {})


def workflow_runtime_facts(run: WorkflowRun, usage: Mapping[str, Any]) -> dict[str, object]:
    """Report what ended the run, independently of any node's advisory budget stop."""
    facts = _runtime_facts(run.state.value, duration_seconds(run.created_at, run.finished_at), usage)
    if run.error:
        stop = run.budget_stop or {}
        spent, cap = stop.get("binding_spend_usd"), stop.get("binding_cap_usd")
        # A workflow cutoff saves this reason alongside the binding figures, unlike a node wrap-up.
        cutoff = (
            run.state is WorkflowRunState.INTERRUPTED
            and isinstance(spent, (int, float))
            and isinstance(cap, (int, float))
            and run.error == _cost_limit_reason(spent, cap)
        )
        facts["stop_reason"] = "cost_limit" if cutoff else run.error[:160]
    return facts


def received_workflow_budget_stop(
    config: Config,
    facts: BudgetStatus | None,
    *,
    parent_workflow_id: str | None = None,
) -> BudgetStatus | None:
    """Project an inline stop for the model or script receiving that result."""
    if facts is None:
        return None
    budget, _, scope = budget_for_child_admission(config, parent_workflow_id=parent_workflow_id)
    return binding_budget_facts(facts) | receiving_budget_status(budget, scope_key=scope)


def workflow_delivery(
    store: WorkflowRunStore,
    run: WorkflowRun,
    *,
    report: str | None = None,
    stop: BudgetStatus | None = None,
) -> str:
    """Serialize the result envelope for tool delivery."""
    return json.dumps(workflow_delivery_envelope(store, run, report=report, stop=stop), ensure_ascii=False)


def workflow_delivery_envelope(
    store: WorkflowRunStore,
    run: WorkflowRun,
    *,
    report: str | None = None,
    stop: BudgetStatus | None = None,
) -> dict[str, object]:
    """Build the delivery facts, with a display report for inline tools or a separate error for headless."""
    if report is None:
        outcome = {"report": run.result} if run.state is WorkflowRunState.COMPLETED else {"error": run.error}
    else:
        raw = run.outcome_text()
        # "notices" is reserved for updates from other background jobs.
        outcome = {"report": raw, **({"notice": report.removesuffix(f"\n\n{raw}")} if report != raw else {})}
    nodes = [node for node in store.nodes(run.run_id, light=True) if not node.stale and node.kind != "group"]
    used = store.usage_summary(
        run.run_id,
        attempt=run.attempt,
        current_generations={node.key: node.generation for node in nodes},
    )
    return {
        "run_id": run.run_id,
        "status": run.state.value,
        **outcome,
        "runtime": workflow_runtime_facts(run, run_usage(store, run.run_id, root_summary=used)),
        "nodes": [
            {"id": f"n{node.seq}", "kind": node.kind, **node_runtime_facts(node, used.by_node.get(node.key, {}))}
            for node in nodes[:_RESULT_NODES]
        ],
        "node_count": len(nodes),
        "details": 'Use workflow_read(action="get", nodes="all") or workflow_read(action="node") with this run_id.',
        **({"budget_stopped": stop} if stop is not None else {}),
    }


def workflow_cost_limit(value: object) -> float | None:
    """Validate a workflow cap, reporting invalid input as a workflow error."""
    try:
        return validate_max_cost_usd(value)
    except ValueError as exc:
        raise WorkflowRunStoreError(str(exc)) from exc


def _cost_limit_reason(spent: float, cap: float) -> str:
    return _OVER_BUDGET.format(spent=usd(spent), limit=usd(cap))


@dataclass(frozen=True, slots=True)
class WorkflowBudgetCutoff:
    """The evidence for a workflow cutoff, including durable spend from earlier attempts."""

    limit: BudgetLimit

    @property
    def reason(self) -> str:
        """Keep the human-readable error paired with the spend and cap that caused it."""
        return _cost_limit_reason(self.limit.spent_usd, self.limit.cap_usd)


def budget_exceeded(store: WorkflowRunStore, run: WorkflowRun) -> WorkflowBudgetCutoff | None:
    """Return the reached cap of the run, an ancestor, or a bound ledger."""
    for current in (run, *(store.owner_chain(run) or ())):
        if current.max_cost_usd is not None:
            spent = run_usage(store, current.run_id)["cost_usd"]
            if limit_reached(spent, current.max_cost_usd):
                return WorkflowBudgetCutoff(BudgetLimit("explicit_cap", spent, current.max_cost_usd))
        # A ledger created for the workflow's own durable ceiling is not an additional cap.
        if (
            (binding := lookup_workflow_budget_binding(current.run_id)) is not None
            and binding.has_outer_cap
            and (stop := binding.budget.exhausted_run_limit()) is not None
        ):
            return WorkflowBudgetCutoff(stop)
    return None


def usd(amount: float) -> str:
    """Return an amount of money as a person reads it: two decimal places, and more for one under a cent."""
    return f"{amount:.2f}" if amount >= 0.01 or amount == 0 else f"{amount:.6f}".rstrip("0")
