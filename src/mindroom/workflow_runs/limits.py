"""Limits, persona ceiling, spend totals, and budget rules for workflow runs."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from itertools import chain
from operator import itemgetter
from sys import float_info
from typing import TYPE_CHECKING, Any

from mindroom.delegation.state import SubagentPersona
from mindroom.workflow_runs.models import LIVE_NODE_STATES, NAME_CHARS, WorkflowRunState
from mindroom.workflow_runs.store import WorkflowRunStoreError, sum_usage

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence

    from mindroom.tool_system.runtime_context import ToolExecutionContext
    from mindroom.workflow_runs.models import WorkflowNode, WorkflowRun
    from mindroom.workflow_runs.store import UsageSummary, UsageTotals, WorkflowRunStore

__all__ = [
    "WorkflowLimits",
    "budget_exceeded",
    "ceiling",
    "duration_seconds",
    "fits_ceiling",
    "limit_reached",
    "run_usage",
    "run_usage_with_breakdown",
    "usd",
    "validate_max_cost_usd",
]

_OVER_BUDGET = "Stopped at the cost limit (${spent} of ${limit})."
_FILTERED_TURN = "A turn that is limited to some of its agent's tools cannot start or resume a workflow."
_USAGE_FIELDS = ("input_tokens", "output_tokens", "tool_calls", "cost_usd")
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
    """Return what a run used so far and what its current attempt cost, with the runs inside it, each once.

    A nested run is part of the attempt that started it.
    """
    run = store.get_run(run_id)
    summary = root_summary or store.usage_summary(run_id, attempt=run.attempt)
    return _run_usage(store, run, summary, _child_usage(store, run_id))


def _child_usage(store: WorkflowRunStore, run_id: str) -> Iterator[_ChildUsage]:
    return ((child, run_usage(store, child.run_id)) for child in store.child_runs(run_id))


def _run_usage(
    store: WorkflowRunStore,
    run: WorkflowRun,
    summary: UsageSummary,
    children: Iterable[_ChildUsage],
) -> _UsageRow:
    used: _UsageRow = {**summary.totals, "attempt_cost_usd": summary.attempt_cost_usd}
    for child, inner in children:
        for name in _USAGE_FIELDS:
            used[name] += inner[name]
        used["cost_unknown"] = used["cost_unknown"] or inner["cost_unknown"]
        group = store.get_node(run.run_id, f"{child.parent_node_key}/{child.run_id}")
        if group is not None and group.attempt == run.attempt:
            if group.generation == 1:
                used["attempt_cost_usd"] += inner["cost_usd"]
            elif child.state is not WorkflowRunState.STARTING:
                used["attempt_cost_usd"] += inner["attempt_cost_usd"]
    return used


def run_usage_with_breakdown(
    store: WorkflowRunStore,
    run_id: str,
    summary: UsageSummary,
    listed: Sequence[WorkflowNode],
) -> tuple[_UsageRow, dict[str, list[_UsageRow]]]:
    """Read nested usage once for the totals and the breakdown of non-stale calls and past spend."""
    run = store.get_run(run_id)
    children = list(_child_usage(store, run_id))
    return _run_usage(store, run, summary, children), _breakdown(summary.by_node, listed, children)


def _breakdown(
    by_node: Mapping[str, UsageTotals],
    listed: Sequence[WorkflowNode],
    children: Sequence[_ChildUsage],
) -> dict[str, list[_UsageRow]]:
    phase_calls: defaultdict[str | None, list[WorkflowNode]] = defaultdict(list)
    phase_usage: defaultdict[str | None, list[UsageTotals]] = defaultdict(list)
    model_usage: defaultdict[str | None, list[UsageTotals | None]] = defaultdict(list)
    top: list[tuple[WorkflowNode, UsageTotals]] = []
    residual = dict(by_node)
    children_by_group = {f"{child.parent_node_key}/{child.run_id}": used for child, used in children}
    for node in listed:
        phase = _short_name(node.phase)
        if node.kind == "group":
            if (inner := children_by_group.pop(node.key, None)) is not None:
                phase_calls.setdefault(phase, [])
                phase_usage[phase].append(inner)
            continue
        phase_calls[phase].append(node)
        used = residual.pop(node.key, None)
        model = node.links.get("model")
        if model is not None or used is not None:
            model_usage[_short_name(model)].append(used)
        if used is not None:
            phase_usage[phase].append(used)
            if _has_usage(used):
                top.append((node, used))

    phases = [_phase_row(phase, nodes, phase_usage[phase]) for phase, nodes in phase_calls.items()]
    models: list[_UsageRow] = [
        {"model": model, "calls": len(entries), **sum_usage(entry for entry in entries if entry is not None)}
        for model, entries in model_usage.items()
    ]
    # Synthetic rows live outside the real-name maps, even when their displayed names match.
    stale_children = [used for used in children_by_group.values() if _has_usage(used)]
    if residual or stale_children:
        phases.append(_phase_row(_EARLIER, (), chain(residual.values(), stale_children)))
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
                "label": node.label[:NAME_CHARS],
                "phase": _short_name(node.phase),
                "model": node.links.get("model"),
                "status": node.state.value,
                **used,
                "duration_seconds": duration_seconds(node.started_at, node.ended_at),
            }
            for node, used in top[:5]
        ],
    }


def _has_usage(used: UsageTotals) -> bool:
    return any(used[name] > 0 for name in _USAGE_FIELDS) or bool(used["cost_unknown"])


def _short_name(name: str | None) -> str | None:
    return name[:NAME_CHARS] if name is not None else None


def _bounded_rows(rows: list[_UsageRow], name: str) -> list[_UsageRow]:
    if len(rows) <= _BUCKET_LIMIT:
        return rows
    rest = rows[_BUCKET_LIMIT:]
    other: _UsageRow = _phase_row("other", (), rest) if name == "phase" else {"model": "other", **sum_usage(rest)}
    other["calls"] = sum(row["calls"] for row in rest)
    if name == "phase":
        for row in rest:
            other["states"].update(row["states"])
    return [*rows[:_BUCKET_LIMIT], other]


def _phase_row(phase: str | None, calls: Sequence[WorkflowNode], entries: Iterable[UsageTotals]) -> _UsageRow:
    states = Counter(node.state.value for node in calls)
    start = _phase_time(node.started_at for node in calls)
    end = None if LIVE_NODE_STATES.intersection(states) else _phase_time((node.ended_at for node in calls), latest=True)
    return {
        "phase": phase,
        "calls": len(calls),
        "states": states,
        **sum_usage(entries),
        "started_at": start,
        "ended_at": end,
        "duration_seconds": duration_seconds(start, end),
    }


def _phase_time(stamps: Iterable[str | None], *, latest: bool = False) -> str | None:
    # Treat offset-free timestamps as UTC for ordering, but keep the original text on the wire.
    dates = ((date if date.tzinfo else date.replace(tzinfo=UTC), text) for text in stamps if (date := _timestamp(text)))
    return (max if latest else min)(dates, key=itemgetter(0), default=(None, None))[1]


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


def validate_max_cost_usd(value: object) -> float | None:
    """Return *value* as a positive finite USD amount, None when omitted, or raise."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= float_info.max:
        msg = "max_cost_usd must be a positive amount in USD."
        raise WorkflowRunStoreError(msg)
    return float(value)


def budget_exceeded(store: WorkflowRunStore, run: WorkflowRun) -> str | None:
    """Return the stop reason when *run* or any ancestor has reached its `max_cost_usd`, else None."""
    current: WorkflowRun | None = run
    while current is not None:
        if current.max_cost_usd is not None:
            spent = run_usage(store, current.run_id)["cost_usd"]
            if limit_reached(spent, current.max_cost_usd):
                return _OVER_BUDGET.format(spent=usd(spent), limit=usd(current.max_cost_usd))
        current = store.get_run(current.parent_run_id) if current.parent_run_id is not None else None
    return None


def limit_reached(spent: float, limit: float) -> bool:
    """Return whether *spent* has reached *limit*, tolerating binary float drift on summed turn costs."""
    return spent >= limit or math.isclose(spent, limit, rel_tol=1e-9, abs_tol=0.0)


def usd(amount: float) -> str:
    """Return an amount of money as a person reads it: two decimal places, and more for one under a cent."""
    return f"{amount:.2f}" if amount >= 0.01 or amount == 0 else f"{amount:.6f}".rstrip("0")
