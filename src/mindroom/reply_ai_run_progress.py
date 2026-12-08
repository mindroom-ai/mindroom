"""Live provisional ``io.mindroom.ai_run`` payload builder and per-span progress holder."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from mindroom.ai_run_metadata import (
    PROVISIONAL_METRIC_KEYS,
    ai_run_metrics_summary,
    prepared_context_tokens_from_metadata,
    prior_usage_by_run,
)
from mindroom.budgets.pricing import format_cost_usd, model_prices
from mindroom.constants import AI_RUN_METADATA_KEY, AI_RUN_METADATA_VERSION

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.config.main import Config
    from mindroom.delegation.cost import SubagentCost
    from mindroom.history.types import PreparedHistoryState
    from mindroom.llm.messages import Message
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.llm.usage import RunMetrics


def _copy_provisional_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {key: dict(value) if isinstance(value, Mapping) else value for key, value in payload.items()}


def build_provisional_ai_run_content(
    *,
    config: Config,
    model_name: str,
    model: str | None = None,
    model_provider: str | None = None,
    answering_model_name: str | None = None,
    metrics: RunMetrics | None = None,
    prior_usage: Sequence[RunMetrics] = (),
    messages: Sequence[Message] | None = None,
    prepared_history: PreparedHistoryState | None = None,
    prepared_context_tokens: int | None = None,
    tool_count: int | None = None,
    subagents_usd: float | None = None,
    workflows_usd: float | None = None,
) -> dict[str, Any]:
    """Build provisional, status-less ``io.mindroom.ai_run`` metadata carrying live usage, cost, context, and tools.

    Receipt spend is passed explicitly rather than read from ContextVars because streaming delivery and terminal
    note writers run outside ``receiving_subagent_cost``.
    """
    fields, own_cost_unknown = ai_run_metrics_summary(
        config=config,
        model_name=model_name,
        model=model,
        model_provider=model_provider,
        answering_model_name=answering_model_name,
        prices=model_prices(config),
        metrics=metrics,
        prior_usage=prior_usage,
        messages=messages,
        prepared_history=prepared_history,
        prepared_context_tokens=prepared_context_tokens,
        subagents_usd=subagents_usd,
        workflows_usd=workflows_usd,
    )
    payload = _provisional_payload(fields, tool_count=tool_count)
    if own_cost_unknown and "cost" in payload:
        payload["cost_unknown"] = True
    return {AI_RUN_METADATA_KEY: payload}


def _provisional_payload(fields: dict[str, Any], *, tool_count: int | None = None) -> dict[str, Any]:
    payload = {"version": AI_RUN_METADATA_VERSION, **fields}
    if tool_count is not None and tool_count > 0:
        payload["tools"] = {"count": tool_count}
    return payload


class ReplyAiRunProgress:
    """Live provisional, status-less ``io.mindroom.ai_run`` progress for one reply span."""

    __slots__ = ("_base_payload", "_model", "_own_cost_unknown", "_subagent_cost", "_version")

    def __init__(self) -> None:
        self._model: dict[str, str] | None = None
        self._base_payload: dict[str, Any] | None = None
        self._own_cost_unknown = False
        self._subagent_cost: SubagentCost | None = None
        self._version = 0

    def set_model(self, model: Mapping[str, str] | None) -> None:
        """Record the reply's active model payload, clearing attempt-local context and tools when switching models."""
        new_model = dict(model) if model is not None else None
        if new_model == self._model:
            return
        self._model = new_model
        if self._base_payload is not None:
            updated = _copy_provisional_payload(self._base_payload)
            updated.pop("context", None)
            updated.pop("tools", None)
            if new_model is not None:
                updated["model"] = dict(new_model)
            else:
                updated.pop("model", None)
            if updated != self._base_payload:
                self._base_payload = updated
                self._version += 1

    def set_workflow_progress(self, payload: dict[str, Any]) -> None:
        """Keep a no-model workflow summary for a reply's terminal note, including on Stop."""
        self._own_cost_unknown = False
        self._store_payload(payload)

    def bind_subagent_cost(self, cost: SubagentCost | None) -> None:
        """Bind the live collector of settled subagent and workflow receipts."""
        self._subagent_cost = cost

    def set_prepared_context(
        self,
        config: Config,
        model_name: str,
        prepared_history: PreparedHistoryState | None,
        *,
        prior_usage: Sequence[RunMetrics] = (),
    ) -> None:
        """Seed pre-flight context and prior-attempt spend before an attempt's first request settles."""
        fields, self._own_cost_unknown = ai_run_metrics_summary(
            config=config,
            model_name=model_name,
            prices=model_prices(config),
            prior_usage=prior_usage,
            prepared_history=prepared_history,
        )
        self._store_payload(_provisional_payload(fields))

    def update_from_run(
        self,
        config: Config,
        *,
        model_name: str,
        record: AnyRunRecord,
        messages: Sequence[Message],
        prior_usage: Sequence[RunMetrics] = (),
        prepared_history: PreparedHistoryState | None = None,
        metrics_override: RunMetrics | None = None,
        tool_count_override: int | None = None,
    ) -> None:
        """Refresh provisional usage, cost, context, tools, and answering model from a live run."""
        tool_count = len(record.tools or ()) if tool_count_override is None else tool_count_override
        prepared_context_tokens = (
            prepared_context_tokens_from_metadata(record.metadata) if prepared_history is None else None
        )
        fields, self._own_cost_unknown = ai_run_metrics_summary(
            config=config,
            model_name=model_name,
            model=record.model,
            model_provider=record.model_provider,
            answering_model_name=record.model_name,
            prices=model_prices(config),
            metrics=record.metrics if metrics_override is None else metrics_override,
            prior_usage=prior_usage,
            messages=messages,
            prepared_history=prepared_history,
            prepared_context_tokens=prepared_context_tokens,
        )
        self._store_payload(_provisional_payload(fields, tool_count=tool_count))

    def seed_from_paused(
        self,
        config: Config,
        *,
        model_name: str,
        persisted: AnyRunRecord,
        subagent_cost: SubagentCost | None = None,
    ) -> None:
        """Seed provisional progress from a persisted paused run before resumed progress edits land."""
        if subagent_cost is not None:
            self.bind_subagent_cost(subagent_cost)
        self.update_from_run(
            config,
            model_name=model_name,
            record=persisted,
            messages=persisted.messages,
            prior_usage=tuple(prior_usage_by_run(persisted.metadata).values()),
            prepared_history=None,
        )

    def has_metrics(self) -> bool:
        """Return whether live usage, cost, context, or tool counts are known beyond bare model identity."""
        subagents, workflows, unknown = self._receipt_cost()
        if subagents is not None or workflows is not None or unknown:
            return True
        if self._base_payload is None:
            return False
        return self._base_payload.get("cost_unknown") is True or any(
            key in self._base_payload for key in PROVISIONAL_METRIC_KEYS
        )

    def snapshot_version(self) -> tuple[int, str | None, str | None, bool]:
        """Return a version key that changes on request updates or changes in the published receipt spend."""
        subagents, workflows, unknown = self._receipt_cost()
        return (
            self._version,
            None if subagents is None else format_cost_usd(subagents),
            None if workflows is None else format_cost_usd(workflows),
            unknown,
        )

    def _receipt_cost(self) -> tuple[float | None, float | None, bool]:
        cost = self._subagent_cost
        subagents = cost.subagents_usd if cost is not None else None
        workflows = cost.workflows_usd if cost is not None else None
        has_cost = "cost" in (self._base_payload or {}) or subagents is not None or workflows is not None
        unknown = (self._own_cost_unknown and has_cost) or (
            cost is not None and cost.reply_cost_unknown(has_cost=has_cost)
        )
        return subagents, workflows, unknown

    def payload(self, *, fallback_model: Mapping[str, str] | None = None) -> dict[str, Any] | None:
        """Return a fresh copy of the status-less ``io.mindroom.ai_run`` dict, or ``None`` if nothing is known."""
        _, subagents, workflows, unknown = self.snapshot_version()
        if self._base_payload is not None:
            result = _copy_provisional_payload(self._base_payload)
            if "model" not in result:
                model = self._model if self._model is not None else fallback_model
                if model is not None:
                    result["model"] = dict(model)
        else:
            model = self._model if self._model is not None else fallback_model
            if model is None and subagents is None and workflows is None and not unknown:
                return None
            result = {"version": AI_RUN_METADATA_VERSION}
            if model is not None:
                result["model"] = dict(model)
        if subagents is not None or workflows is not None:
            existing = result.get("cost")
            cost = dict(existing) if isinstance(existing, Mapping) else {}
            if subagents is not None:
                cost["subagents_usd"] = subagents
            if workflows is not None:
                cost["workflows_usd"] = workflows
            result["cost"] = cost
        if unknown:
            result["cost_unknown"] = True
        return result

    def content(self, *, fallback_model: Mapping[str, str] | None = None) -> dict[str, Any]:
        """Return ``{AI_RUN_METADATA_KEY: payload}`` or ``{}`` when nothing is known."""
        provisional = self.payload(fallback_model=fallback_model)
        return {} if provisional is None else {AI_RUN_METADATA_KEY: provisional}

    def _store_payload(self, payload: dict[str, Any]) -> None:
        model = payload.get("model")
        if isinstance(model, dict):
            self._model = dict(model)
        if payload != self._base_payload:
            self._base_payload = payload
            self._version += 1


__all__ = ["ReplyAiRunProgress", "build_provisional_ai_run_content"]
