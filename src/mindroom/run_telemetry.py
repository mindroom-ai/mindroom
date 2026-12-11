"""Project live turn usage and terminal run telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from math import isfinite
from time import monotonic
from typing import TYPE_CHECKING, Any

from mindroom.ai_run_metadata import ReplyUsage, prior_usage_by_run, turn_usage
from mindroom.budgets.pricing import format_cost_usd, model_prices, price_provider_calls, price_run_usage
from mindroom.delegation.cost import SubagentCost, received_subagent_cost_unknown, received_subagent_cost_usd
from mindroom.llm.runs import TeamRunRecord, provider_calls_from_dicts, run_tool_executions
from mindroom.llm.usage import TokenCounts, team_run_usage
from mindroom.logging_config import get_logger
from mindroom.run_metadata_keys import AI_RUN_METADATA_VERSION, CONTINUED_RUNS_METADATA_KEY, LEGACY_COST_ID

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from mindroom.config.main import Config
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.llm.usage import ProviderCall, RunMetrics
    from mindroom.session_storage.store import ConversationStore
    from mindroom.workflow_runs.store import WorkflowRunStore

__all__ = [
    "RunTelemetry",
    "TurnTelemetry",
    "prior_approval_provider_calls",
    "prior_provider_calls",
    "project_run_telemetry",
    "project_turn_usage",
    "workflow_reply_summary",
]

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class RunTelemetry:
    """A settled turn's run identity, usage, and provider calls, without its prompts or tool data."""

    run_id: str | None = None
    parent_run_id: str | None = None
    workflow_run_id: str | None = None
    model_name: str | None = None
    model_id: str | None = None
    provider: str | None = None
    fallback_from: str | None = None
    budget_fallback_from: str | None = None
    tokens: TokenCounts | None = None
    time_to_first_token_ms: float | None = None
    duration_ms: float | None = None
    cost_usd: Decimal | None = None
    cost_unknown: bool = False
    subagents_cost_usd: Decimal | None = None
    tool_count: int | None = None
    tool_error_count: int | None = None
    provider_calls: tuple[ProviderCall, ...] = ()


async def prior_approval_provider_calls(record: AnyRunRecord, store: ConversationStore) -> tuple[ProviderCall, ...]:
    """Recover a paused turn's spent attempts, not other turns' sends in the session."""
    if record.parent_run_id is not None or (session_id := record.session_id) is None:
        return ()
    return await prior_provider_calls(
        lambda: store,
        session_id,
        record.metadata,
        include_members=isinstance(record, TeamRunRecord),
    )


async def prior_provider_calls(
    store: Callable[[], ConversationStore],
    session_id: str,
    metadata: Mapping[str, Any] | None,
    *,
    include_members: bool,
    raise_on_error: bool = False,
    require_all: bool = False,
) -> tuple[ProviderCall, ...]:
    """Read a turn's named predecessors in dispatch order, best-effort unless ``raise_on_error`` is set."""
    try:
        spent = prior_usage_by_run(metadata).keys() - {LEGACY_COST_ID}
        if isinstance(continued := (metadata or {}).get(CONTINUED_RUNS_METADATA_KEY), list):
            spent.update(run_id for run_id in continued if isinstance(run_id, str) and run_id != LEGACY_COST_ID)
        if not spent:
            return ()
        # Importing hook context types must not load the session storage backend.
        from mindroom.session_storage.lanes import run_session_storage_operation  # noqa: PLC0415

        calls = await run_session_storage_operation(
            store,
            lambda opened: opened.run_provider_calls(
                session_id,
                tuple(spent),
                include_members=include_members,
                require_all=require_all,
            ),
            session_id=session_id,
        )
        return tuple(sorted({call.provider_attempt_id: call for call in calls}.values(), key=_dispatch_order))
    except Exception:
        if raise_on_error:
            raise
        logger.exception("prior_provider_calls_unavailable", session_id=session_id)
        return ()


@dataclass(frozen=True, slots=True)
class _TurnUsage:
    """The usage and pricing shared by live meters and terminal telemetry."""

    metrics: RunMetrics | None
    elapsed_seconds: float | None
    cost_usd: float | None
    cost_unknown: bool
    provider_calls: tuple[ProviderCall, ...]
    subagents_usd: float | None
    subagents_cost_unknown: bool


def project_turn_usage(
    record: AnyRunRecord,
    config: Config,
    *,
    model_provider: str | None,
    model_id: str | None,
    earlier_calls: tuple[ProviderCall, ...] = (),
    started_monotonic: float | None = None,
    include_subagents: bool = False,
) -> _TurnUsage:
    """Price the turn's own usage and project its duration, live when a start time is supplied."""
    members = record.ended_member_runs if isinstance(record, TeamRunRecord) else ()
    prior = tuple(prior_usage_by_run(record.metadata).values())
    metrics = turn_usage(prior, team_run_usage(record.metrics, (member.metrics for member in members)))
    cost, unknown, calls = price_run_usage(
        metrics,
        (*earlier_calls, *(call for run in (*members, record) for call in run.provider_calls)),
        model_provider=record.model_provider or model_provider,
        model_id=record.model or model_id,
        prices=model_prices(config),
        zero_when_known_empty=False,
    )
    elapsed = metrics.duration if metrics is not None else None
    if started_monotonic is not None:
        # The live start already carries paused legs of this record, but not earlier attempts.
        elapsed = max(0.0, monotonic() - started_monotonic) + sum(m.duration or 0.0 for m in prior)
    return _TurnUsage(
        metrics=metrics,
        elapsed_seconds=elapsed,
        cost_usd=cost,
        cost_unknown=unknown,
        provider_calls=calls,
        subagents_usd=received_subagent_cost_usd() if include_subagents else None,
        subagents_cost_unknown=received_subagent_cost_unknown() if include_subagents else False,
    )


def project_run_telemetry(
    record: AnyRunRecord,
    config: Config,
    *,
    model_name: str | None,
    budget_fallback_from: str | None,
    earlier_calls: tuple[ProviderCall, ...] = (),
    include_subagents: bool = False,
) -> RunTelemetry:
    """Summarize a root run, including its team's members and any usage carried from spent attempts."""
    resolved_name = record.model_name or model_name
    configured = config.models.get(resolved_name) if resolved_name is not None else None
    model_id = record.model or (configured.id if configured is not None else None)
    provider = record.model_provider
    subagents = SubagentCost.from_metadata(record.metadata)
    tools = run_tool_executions(record)
    usage = project_turn_usage(
        record,
        config,
        model_provider=provider,
        model_id=model_id,
        earlier_calls=earlier_calls,
        include_subagents=include_subagents,
    )
    metrics = usage.metrics
    workflow_run_id = (record.metadata or {}).get("workflow_run_id")
    return RunTelemetry(
        run_id=record.run_id,
        parent_run_id=record.parent_run_id,
        workflow_run_id=workflow_run_id if isinstance(workflow_run_id, str) else None,
        model_name=resolved_name,
        model_id=model_id,
        provider=provider or (configured.provider if configured is not None else None),
        fallback_from=model_name if resolved_name != model_name else None,
        budget_fallback_from=budget_fallback_from,
        tokens=metrics.tokens if metrics is not None and metrics.reported else None,
        time_to_first_token_ms=_milliseconds(metrics.time_to_first_token) if metrics is not None else None,
        duration_ms=_milliseconds(usage.elapsed_seconds),
        cost_usd=_usd(usage.cost_usd),
        cost_unknown=usage.cost_unknown or usage.subagents_cost_unknown or subagents.unknown,
        subagents_cost_usd=_usd(usage.subagents_usd if usage.subagents_usd is not None else subagents.usd),
        tool_count=len(tools),
        tool_error_count=sum(tool.is_error is True for tool in tools),
        provider_calls=tuple(sorted(usage.provider_calls, key=_dispatch_order)),
    )


def workflow_reply_summary(
    store: WorkflowRunStore,
    origin: str | None,
    run_id: str,
    session_id: str,
    config: Config,
) -> tuple[RunTelemetry, dict[str, Any]]:
    """Project one no-model reply; the child usage ledger, not this reply, owns the spend."""
    payload: dict[str, Any] = {"version": AI_RUN_METADATA_VERSION, "run_id": run_id, "session_id": session_id}
    if origin is None or (run := store.run_at_origin(origin)) is None or run.owner != origin:
        return RunTelemetry(run_id=run_id), payload
    entries, legacy_unknown = store.invocation_usage_entries(run.run_id, origin)
    tokens = sum((TokenCounts(**entry.get("tokens", {})) for entry in entries), TokenCounts())
    provider_calls, calls_unknown = _workflow_provider_calls(entries, config)
    costs = [entry["cost_usd"] for entry in entries if entry.get("cost_usd") is not None]
    spend = sum(costs) if costs else None
    cost_unknown = (
        legacy_unknown
        or len(costs) != len(entries)
        or calls_unknown
        or any(entry.get("cost_unknown") is True for entry in entries)
    )
    end = datetime.fromisoformat(run.finished_at) if run.finished_at else datetime.now(UTC)
    duration = max(0.0, (end - datetime.fromisoformat(run.created_at)).total_seconds())
    tool_count = sum(entry.get("tools", 0) for entry in entries)
    usage = ReplyUsage(tokens, None, duration, None).to_wire()
    payload.update(workflow_run_id=run.run_id, usage=usage, tools={"count": tool_count})
    if spend is not None:
        payload["cost"] = {"workflows_usd": format_cost_usd(spend)}
    if cost_unknown:
        payload["cost_unknown"] = True
    return RunTelemetry(
        run_id=run_id,
        workflow_run_id=run.run_id,
        tokens=tokens,
        duration_ms=duration * 1000,
        subagents_cost_usd=_usd(spend),
        cost_unknown=cost_unknown,
        tool_count=tool_count,
        tool_error_count=sum(entry.get("tool_errors", 0) for entry in entries),
        provider_calls=provider_calls,
    ), payload


def _workflow_provider_calls(
    entries: Sequence[dict[str, Any]],
    config: Config,
) -> tuple[tuple[ProviderCall, ...], bool]:
    settled: dict[str, ProviderCall] = {}
    legacy: dict[str, ProviderCall] = {}
    for entry in entries:
        # LEGACY_COMPAT: workflow ledger entries without settlement completeness.
        # Legacy format: an entry has no `cost_unknown` key, even if it has provider attempts.
        # Last legacy release: v2026.12.2; this PR's unreleased writer records settlement completeness.
        # Handling: reprice legacy attempts only; settled duplicates keep their original prices.
        # Coverage: tests/test_workflow_direct_accounting.py::test_workflow_settles_attempt_cost_once.
        calls = settled if "cost_unknown" in entry else legacy
        for call in provider_calls_from_dicts(entry.get("provider_calls")) or ():
            attempt = call.provider_attempt_id
            if attempt not in calls or call.node_name is not None:
                calls[attempt] = call
    fallback, unknown = price_provider_calls(
        (call for key, call in legacy.items() if key not in settled),
        model_prices(config),
    )
    return tuple(sorted((*settled.values(), *fallback), key=_dispatch_order)), unknown


def _dispatch_order(call: ProviderCall) -> tuple[float, str]:
    return call.started_at, call.provider_attempt_id


def _milliseconds(seconds: float | None) -> float | None:
    return seconds * 1000 if seconds is not None and isfinite(seconds * 1000) else None


def _usd(amount: float | None) -> Decimal | None:
    return Decimal(str(amount)) if amount is not None and isfinite(amount) else None


@dataclass(slots=True)
class TurnTelemetry:
    """Collect content-free terminal facts; the latest root replaces everything except earlier provider calls."""

    config: Config
    model_name: str | None
    budget_fallback_from: str | None
    run: RunTelemetry | None = field(default=None, init=False)
    routing_metadata: dict[str, Any] | None = None
    earlier_calls: tuple[ProviderCall, ...] = ()

    async def observe_approval_resume(self, record: AnyRunRecord, store: ConversationStore) -> None:
        """Seed a resumed turn with the earlier attempts and the run that paused."""
        self.earlier_calls = await prior_approval_provider_calls(record, store)
        self.observe(record)

    def observe(self, record: AnyRunRecord) -> None:
        """Observe a root snapshot, which already owns the team's member records."""
        if record.parent_run_id is not None:
            return
        try:
            self.run = project_run_telemetry(
                record,
                self.config,
                model_name=self.model_name,
                budget_fallback_from=self.budget_fallback_from,
                earlier_calls=self.run.provider_calls if self.run is not None else self.earlier_calls,
                include_subagents=True,
            )
        except Exception:
            logger.exception("run_telemetry_projection_failed", run_id=record.run_id)
