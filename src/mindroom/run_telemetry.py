"""The typed run summary terminal response hooks receive."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from math import isfinite
from typing import TYPE_CHECKING

from mindroom.constants import AI_RUN_METADATA_KEY
from mindroom.llm.usage import TOKEN_FIELDS, TokenCounts

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.history.turn_recorder import TurnRecorder
    from mindroom.llm.usage import ProviderCall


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
    subagents_cost_usd: Decimal | None = None
    tool_count: int | None = None
    tool_error_count: int | None = None
    provider_calls: tuple[ProviderCall, ...] = ()

    @property
    def provider_attempt_ids(self) -> tuple[str, ...]:
        """Return the provider attempt IDs in observation order."""
        return tuple(call.provider_attempt_id for call in self.provider_calls)


def _section(content: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = content.get(key)
    return value if isinstance(value, dict) else {}


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _cost(value: object) -> Decimal | None:
    if not isinstance(value, str):
        return None
    try:
        amount = Decimal(value)
    except InvalidOperation:
        return None
    return amount if amount.is_finite() else None


def _milliseconds(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, str | int | float):
        return None
    try:
        milliseconds = float(value) * 1000
    except (ValueError, OverflowError):
        return None
    return milliseconds if isfinite(milliseconds) else None


def project_run_telemetry(
    content: Mapping[str, object] | None,
    *,
    recorder: TurnRecorder | None = None,
    budget_fallback_from: str | None = None,
) -> RunTelemetry | None:
    """Project settled run facts once, using delivery metadata for aggregate turn usage and cost."""
    payload = _section(content or {}, AI_RUN_METADATA_KEY)
    if recorder is not None:
        payload = {**payload, **_section(recorder.terminal_metadata, AI_RUN_METADATA_KEY)}
    run_id = _text(payload.get("run_id"))
    record = recorder.observed_runs.get(run_id or "") if recorder is not None else None
    if record is None and recorder is not None:
        record = next((run for run in reversed(recorder.observed_runs.values()) if run.parent_run_id is None), None)
    if run_id is None and record is None:
        return None
    model = _section(payload, "model")
    usage = _section(payload, "usage")
    cost = _section(payload, "cost")
    counters = {key: value for key in TOKEN_FIELDS if type(value := usage.get(key)) is int}
    metrics = record.metrics if record is not None else None
    tokens = metrics.tokens if metrics is not None and metrics.reported else None
    tools = _section(payload, "tools").get("count")
    known_tools = recorder.tools_for_run(record.run_id) if recorder is not None and record is not None else None
    return RunTelemetry(
        run_id=run_id or (record.run_id if record is not None else None),
        parent_run_id=record.parent_run_id if record is not None else None,
        workflow_run_id=_text((record.metadata or {}).get("workflow_run_id")) if record is not None else None,
        model_name=_text(model.get("config")) or (record.model_name if record is not None else None),
        model_id=_text(model.get("id")) or (record.model if record is not None else None),
        provider=_text(model.get("provider")) or (record.model_provider if record is not None else None),
        fallback_from=_text(model.get("fallback_from")),
        budget_fallback_from=recorder.budget_fallback_from if recorder is not None else budget_fallback_from,
        tokens=TokenCounts(**counters) if counters else tokens,
        time_to_first_token_ms=_milliseconds(
            usage.get("time_to_first_token", metrics.time_to_first_token if metrics is not None else None),
        ),
        duration_ms=_milliseconds(usage.get("duration", metrics.duration if metrics is not None else None)),
        cost_usd=_cost(cost.get("usd")),
        subagents_cost_usd=_cost(cost.get("subagents_usd")),
        tool_count=tools if type(tools) is int else (len(known_tools) if known_tools is not None else None),
        tool_error_count=sum(tool.is_error is True for tool in known_tools) if known_tools is not None else None,
        provider_calls=tuple(recorder.provider_calls.values()) if recorder is not None else (),
    )
