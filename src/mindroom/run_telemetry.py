"""Project live turn usage and terminal run telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from math import isfinite
from typing import TYPE_CHECKING, Any

from mindroom.ai_run_metadata import ReplyUsage
from mindroom.budgets.pricing import format_cost_usd, model_prices
from mindroom.delegation.cost import descendant_receipts
from mindroom.llm.runs import provider_calls_from_dicts, run_tool_executions
from mindroom.llm.usage import TokenCounts
from mindroom.logging_config import get_logger
from mindroom.run_metadata_keys import AI_RUN_METADATA_VERSION
from mindroom.usage.settlement import price_provider_calls
from mindroom.usage.turn import dispatch_order, project_turn_usage

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.config.main import Config
    from mindroom.delegation.cost import SubagentCost
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.llm.usage import ProviderCall
    from mindroom.usage.turn import TurnUsage
    from mindroom.workflow_runs.store import WorkflowRunStore

__all__ = [
    "RunTelemetry",
    "TurnTelemetry",
    "meter_turn_usage",
    "project_run_telemetry",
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


def meter_turn_usage(
    record: AnyRunRecord,
    config: Config,
    *,
    owns_turn: bool,
    model_name: str | None,
    live_elapsed_seconds: float | None,
) -> tuple[TurnUsage, SubagentCost]:
    """Project a live meter's own and descendant spend, scoped to the run unless it owns the turn."""
    usage = project_turn_usage(
        record,
        config,
        scope="turn" if owns_turn else "own_run",
        model_name=model_name,
        live_elapsed_seconds=live_elapsed_seconds,
    )
    return usage, descendant_receipts(record.metadata if owns_turn else None, live=owns_turn)


def project_run_telemetry(
    record: AnyRunRecord,
    config: Config,
    *,
    model_name: str | None,
    budget_fallback_from: str | None,
    include_subagents: bool = False,
) -> RunTelemetry:
    """Summarize a root run, including its team's members and any usage carried from spent attempts."""
    resolved_name = record.model_name or model_name
    configured = config.models.get(resolved_name) if resolved_name is not None else None
    model_id = record.model or (configured.id if configured is not None else None)
    provider = record.model_provider
    receipts = descendant_receipts(record.metadata, live=include_subagents)
    tools = run_tool_executions(record)
    usage = project_turn_usage(record, config, scope="turn", model_name=model_name)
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
        cost_unknown=usage.cost_unknown or receipts.unknown,
        subagents_cost_usd=_usd(receipts.usd),
        tool_count=len(tools),
        tool_error_count=sum(tool.is_error is True for tool in tools),
        provider_calls=usage.provider_calls,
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
    return tuple(sorted((*settled.values(), *fallback), key=dispatch_order)), unknown


def _milliseconds(seconds: float | None) -> float | None:
    return seconds * 1000 if seconds is not None and isfinite(seconds * 1000) else None


def _usd(amount: float | None) -> Decimal | None:
    return Decimal(str(amount)) if amount is not None and isfinite(amount) else None


@dataclass(slots=True)
class TurnTelemetry:
    """Collect content-free terminal facts from the latest root run snapshot."""

    config: Config
    model_name: str | None
    budget_fallback_from: str | None
    run: RunTelemetry | None = field(default=None, init=False)
    routing_metadata: dict[str, Any] | None = None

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
                include_subagents=True,
            )
        except Exception:
            logger.exception("run_telemetry_projection_failed", run_id=record.run_id)
