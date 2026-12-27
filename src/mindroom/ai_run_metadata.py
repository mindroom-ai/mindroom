"""Build Matrix-visible AI run metadata from model usage counters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from mindroom.budgets.pricing import format_cost_usd
from mindroom.delegation.cost import descendant_receipts
from mindroom.llm.messages import is_own_model_message
from mindroom.llm.runs import run_tool_executions
from mindroom.model_usage import (
    ContextTokens,
    context_input_tokens_from_counts,
    message_context_tokens,
    uncached_input_tokens_from_counts,
)
from mindroom.providers.identity import model_identity
from mindroom.providers.names import provider_route
from mindroom.run_metadata_keys import (
    AI_RUN_METADATA_KEY,
    AI_RUN_METADATA_VERSION,
    APPROVAL_REPLAY_BOUND_RUN_METADATA_KEY,
)
from mindroom.usage.turn import project_turn_usage

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.config.main import Config
    from mindroom.config.models import ModelConfig
    from mindroom.history.types import PreparedHistoryState
    from mindroom.llm.messages import Message
    from mindroom.llm.runs import AnyRunRecord, RunStatus
    from mindroom.llm.usage import RunMetrics, TokenCounts

__all__ = [
    "PROVISIONAL_METRIC_KEYS",
    "ReplyUsage",
    "ai_run_error_from_metadata",
    "ai_run_extra_content_from_metadata",
    "ai_run_metrics_summary",
    "build_ai_run_metadata_content",
    "build_prepared_history_metadata_content",
    "build_streaming_ai_run_metadata_content",
    "build_terminal_note_ai_run_metadata_content",
    "model_payload",
    "prepared_context_tokens_from_metadata",
    "prompt_input_tokens",
    "reply_cost_usd",
    "streaming_ai_run_content",
]

# The ``usage`` object lists the counters first, in this order; a counter it omits follows them. It equals the stored
# order (``llm/usage.py``) today but is its own tuple: the published event and the stored row are separate contracts.
_PUBLISHED_COUNTERS = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "audio_input_tokens",
    "audio_output_tokens",
    "audio_total_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
)


@dataclass(frozen=True, slots=True)
class ReplyUsage:
    """The ``usage`` object of a reply's ``io.mindroom.ai_run`` metadata, kept apart from how runs store usage.

    A delegated child's record reports its usage in this shape too. Zero counters and unset values are left out, and
    fractions are published as decimal strings, because Matrix event JSON forbids floats.
    """

    tokens: TokenCounts
    time_to_first_token: float | None
    duration: float | None
    # None when the provider reported no usage, whose input then has no split to publish.
    uncached_input_tokens: int | None
    output_tokens_per_second: float | None = None

    @classmethod
    def of(
        cls,
        metrics: RunMetrics,
        *,
        provider: str | None,
        configured_provider: str | None,
        model_id: str | None,
    ) -> ReplyUsage:
        """Return the usage a run's metrics publish, for the model that answered when ``metrics`` has no breakdown."""
        uncached_input_tokens = (
            _uncached_input_tokens(
                metrics,
                provider=provider,
                configured_provider=configured_provider,
                model_id=model_id,
            )
            if metrics.reported
            else None
        )
        decode_duration = metrics.decode_duration
        throughput = (
            metrics.decode_output_tokens / decode_duration
            if decode_duration is not None and decode_duration > 0 and metrics.decode_output_tokens > 0
            else None
        )
        return cls(metrics.tokens, metrics.time_to_first_token, metrics.duration, uncached_input_tokens, throughput)

    def to_wire(self, *, include_duration: bool = True) -> dict[str, Any]:
        """Return the published object; the uncached input is published as given, zero included."""
        values: dict[str, Any] = {
            **self.tokens.to_dict(first=_PUBLISHED_COUNTERS),
            "time_to_first_token": self.time_to_first_token,
        }
        if include_duration:
            values["duration"] = self.duration
        if (throughput := self.output_tokens_per_second) is not None and throughput > 0:
            values["output_tokens_per_second"] = throughput
        wire: dict[str, Any] = {
            key: format(value, ".12g") if isinstance(value, float) else value
            for key, value in values.items()
            if isinstance(value, (float, str)) or (isinstance(value, int) and value != 0)
        }
        if self.uncached_input_tokens is not None:
            wire["uncached_input_tokens"] = self.uncached_input_tokens
        return wire


def _build_context_payload(context: ContextTokens | None, model_config: ModelConfig | None) -> dict[str, Any] | None:
    if context is None or model_config is None or model_config.context_window is None:
        return None
    payload = {
        "input_tokens": context.tokens,
        "window_tokens": model_config.context_window,
    }
    if context.cache_read_input_tokens > 0:
        payload["cache_read_input_tokens"] = context.cache_read_input_tokens
    # The split into cache reads and the rest is shown only when the provider reported a cache counter.
    if context.cache_read_tokens is None and context.cache_write_tokens is None:
        return payload
    payload["uncached_input_tokens"] = context.uncached_input_tokens
    cache_write_tokens = context.cache_write_tokens
    if cache_write_tokens is not None and 0 < cache_write_tokens <= context.uncached_input_tokens:
        payload["cache_write_input_tokens"] = cache_write_tokens
    return payload


def _prepared_history_payload(prepared_history: PreparedHistoryState) -> dict[str, Any]:
    """Return the prepared-context and compaction diagnostics a reply's run metadata publishes."""
    payload: dict[str, Any] = {}
    if prepared_history.prepared_context_tokens is not None:
        payload["prepared_context"] = {"tokens": prepared_history.prepared_context_tokens}
    decision = prepared_history.compaction_decision
    if decision is None:
        return payload
    compaction: dict[str, Any] = {
        "decision": decision.mode,
        "outcome": prepared_history.compaction_reply_outcome,
        "reason": decision.reason,
    }
    sizes = (
        ("request_tokens", decision.request_tokens),
        ("trigger_tokens", decision.trigger_tokens),
        ("limit_tokens", decision.limit_tokens),
    )
    compaction.update({name: value for name, value in sizes if value is not None})
    if prepared_history.replay_plan is not None:
        compaction["replay_plan"] = {
            "mode": prepared_history.replay_plan.mode,
            "estimated_tokens": prepared_history.replay_plan.estimated_tokens,
        }
    payload["compaction"] = compaction
    return payload


def build_prepared_history_metadata_content(prepared_history: PreparedHistoryState) -> dict[str, Any]:
    """Store the public diagnostics and any private replay bound a paused run needs."""
    payload = _prepared_history_payload(prepared_history)
    metadata = {AI_RUN_METADATA_KEY: {"version": AI_RUN_METADATA_VERSION, **payload}}
    if (plan := prepared_history.replay_plan) is not None and plan.mode != "configured":
        metadata[APPROVAL_REPLAY_BOUND_RUN_METADATA_KEY] = {
            "replay": plan.add_history_to_context,
            "runs": plan.num_history_runs,
            "messages": plan.num_history_messages,
            "cut_to_fit": plan.cut_to_fit,
        }
    return metadata


def ai_run_extra_content_from_metadata(run_metadata: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return the Matrix-visible AI run metadata subset from persisted run metadata."""
    if run_metadata is None:
        return None
    ai_run_metadata = run_metadata.get(AI_RUN_METADATA_KEY)
    if not isinstance(ai_run_metadata, dict):
        return None
    return {AI_RUN_METADATA_KEY: dict(ai_run_metadata)}


def ai_run_error_from_metadata(run_metadata: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return the structured ``io.mindroom.ai_run["error"]`` payload from collected run metadata, if present."""
    if run_metadata is None:
        return None
    ai_run_metadata = run_metadata.get(AI_RUN_METADATA_KEY)
    error = ai_run_metadata.get("error") if isinstance(ai_run_metadata, dict) else None
    return dict(error) if isinstance(error, dict) else None


def prepared_context_tokens_from_metadata(run_metadata: Mapping[str, Any] | None) -> int | None:
    """Return the pre-flight ``prepared_context.tokens`` estimate stored in persisted run metadata, if present."""
    if run_metadata is None:
        return None
    ai_run_metadata = run_metadata.get(AI_RUN_METADATA_KEY)
    prepared = ai_run_metadata.get("prepared_context") if isinstance(ai_run_metadata, Mapping) else None
    tokens = prepared.get("tokens") if isinstance(prepared, Mapping) else None
    return tokens if isinstance(tokens, int) and not isinstance(tokens, bool) else None


def reply_cost_usd(content: Mapping[str, Any] | None, *, completed: bool) -> float | None:
    """Return the USD cost a reply's AI run metadata reports, or None when the cost is unknown.

    A completed reply publishes its run metadata, which leaves the cost out only when no priced model was used, so its
    cost is zero then. Another ending, such as a stopped or failed run, can leave usage that no metadata reports.
    """
    ai_run_metadata = (content or {}).get(AI_RUN_METADATA_KEY)
    cost = ai_run_metadata.get("cost") if isinstance(ai_run_metadata, dict) else None
    usd = cost.get("usd") if isinstance(cost, dict) else None
    if isinstance(usd, str):
        return float(usd)
    return 0.0 if completed else None


def _reply_context_tokens_from_messages(
    messages: Sequence[Message] | None,
    prepared_history: PreparedHistoryState | None,
    *,
    prepared_context_tokens: int | None = None,
    provider: str | None,
    configured_provider: str | None,
    model_id: str | None,
) -> ContextTokens | None:
    """Return the context the last own model message reported, else the pre-flight estimate of its history.

    The estimate stands in when no request was answered by the model, and when the last one reported no usage
    of its own: on a route that reports none, or for a retried request whose usage sums its attempts.
    """
    newest_first = reversed(messages) if messages is not None else ()
    last = next((message for message in newest_first if is_own_model_message(message)), None)
    if last is not None:
        reported = message_context_tokens(
            last,
            provider=provider,
            configured_provider=configured_provider,
            model_id=model_id,
        )
        if reported is not None:
            return reported
    estimate = (
        prepared_history.prepared_context_tokens
        if prepared_history is not None and prepared_history.prepared_context_tokens is not None
        else prepared_context_tokens
    )
    return None if estimate is None else ContextTokens(estimate)


def _uncached_input_tokens(
    metrics: RunMetrics,
    *,
    provider: str | None,
    configured_provider: str | None,
    model_id: str | None,
) -> int | None:
    """Split new input from cache reads per model, since providers count cache tokens differently."""
    entries = [entry for entries in (metrics.details or {}).values() for entry in entries]
    if entries:
        return sum(
            uncached_input_tokens_from_counts(
                input_tokens=entry.tokens.input_tokens,
                cache_read_tokens=entry.tokens.cache_read_tokens,
                cache_write_tokens=entry.tokens.cache_write_tokens,
                provider=entry.provider,
                configured_provider=None,
                model_id=entry.id,
            )
            or 0
            for entry in entries
        )
    # A zero counter counts as unreported, as the published usage leaves it out.
    return uncached_input_tokens_from_counts(
        input_tokens=metrics.tokens.input_tokens or None,
        cache_read_tokens=metrics.tokens.cache_read_tokens or None,
        cache_write_tokens=metrics.tokens.cache_write_tokens or None,
        provider=provider,
        configured_provider=configured_provider,
        model_id=model_id,
    )


def prompt_input_tokens(metrics: RunMetrics, *, provider: str | None, model_id: str | None, config: Config) -> int:
    """Return the input tokens of a run's usage as whole prompts, cache reads and writes included.

    Providers count cached tokens inside or outside their input, so each model of the breakdown is counted by its
    own provider's rule; usage without a breakdown is counted as ``provider``'s and ``model_id``'s. Usage names a
    model by the identity its config gives it, which Claude and Gemini on Vertex AI share a provider in, so the
    provider ``config`` configures for that identity decides, and the identity alone for a model ``config`` lacks.
    """
    configured = {}
    for model_config in config.models.values():
        identity = model_identity(model_config)
        # The route, since the cache rule compares the canonical name, not every spelling the config accepts.
        configured[identity.provider, identity.id] = provider_route(model_config.provider)
    entries = [entry for entries in (metrics.details or {}).values() for entry in entries]
    counted = [(entry.tokens, entry.provider, entry.id) for entry in entries] or [(metrics.tokens, provider, model_id)]
    return sum(
        context_input_tokens_from_counts(
            input_tokens=tokens.input_tokens,
            cache_read_tokens=tokens.cache_read_tokens,
            cache_write_tokens=tokens.cache_write_tokens,
            provider=entry_provider,
            configured_provider=configured.get((entry_provider, entry_model_id)),
            model_id=entry_model_id,
        )
        or 0
        for tokens, entry_provider, entry_model_id in counted
    )


def model_payload(
    config: Config,
    model_name: str,
    *,
    model_id: str | None = None,
    provider: str | None = None,
) -> dict[str, str]:
    """Return the ``model`` object clients show: the configured name, its display name, model ID, and provider.

    ``model_id`` and ``provider`` are what the run recorded; each falls back to the configured model's.
    """
    model_config = config.models.get(model_name)
    payload = {"config": model_name}
    if model_config is not None:
        if model_config.display_name:
            payload["display_name"] = model_config.display_name
        model_id = model_id or model_config.id
        provider = provider or model_config.provider
    if model_id is not None:
        payload["id"] = model_id
    if provider is not None:
        payload["provider"] = provider
    return payload


def streaming_ai_run_content(model: Mapping[str, str]) -> dict[str, Any]:
    """Build provisional, status-less ``io.mindroom.ai_run`` metadata for a live reply."""
    return {AI_RUN_METADATA_KEY: {"version": AI_RUN_METADATA_VERSION, "model": dict(model)}}


def build_streaming_ai_run_metadata_content(config: Config, model_name: str) -> dict[str, Any]:
    """Build provisional, status-less ``io.mindroom.ai_run`` metadata for ``model_name``."""
    return streaming_ai_run_content(model_payload(config, model_name))


PROVISIONAL_METRIC_KEYS = ("usage", "cost", "context", "tools")


def ai_run_metrics_summary(
    *,
    config: Config,
    model_name: str,
    record: AnyRunRecord,
    messages: Sequence[Message] | None = None,
    prepared_history: PreparedHistoryState | None = None,
    prepared_context_tokens: int | None = None,
    subagents_usd: float | None = None,
    include_duration: bool = False,
    workflows_usd: float | None = None,
) -> tuple[dict[str, Any], bool]:
    """Build shared reply metrics and report whether any of the reply's own spend is unpriced."""
    turn = project_turn_usage(record, config, scope="turn", model_name=model_name)
    resolved_model_name = record.model_name or model_name
    model_config = config.models.get(resolved_model_name)
    model_id = record.model or (model_config.id if model_config else None)
    provider = record.model_provider or (model_config.provider if model_config else None)
    configured_provider = model_config.provider if model_config is not None else None

    fields: dict[str, Any] = {
        "model": model_payload(config, resolved_model_name, model_id=model_id, provider=provider),
    }
    if resolved_model_name != model_name:
        fields["model"]["fallback_from"] = model_name
    if turn.metrics is not None and (
        usage := ReplyUsage.of(
            turn.metrics,
            provider=provider,
            configured_provider=configured_provider,
            model_id=model_id,
        ).to_wire(include_duration=include_duration)
    ):
        fields["usage"] = usage
    cost_payload: dict[str, str] = {}
    if turn.cost_usd is not None:
        cost_payload["usd"] = format_cost_usd(turn.cost_usd)
    if subagents_usd is not None:
        cost_payload["subagents_usd"] = format_cost_usd(subagents_usd)
    if workflows_usd is not None:
        cost_payload["workflows_usd"] = format_cost_usd(workflows_usd)
    if cost_payload:
        fields["cost"] = cost_payload
    context = _reply_context_tokens_from_messages(
        messages,
        prepared_history,
        prepared_context_tokens=prepared_context_tokens,
        provider=provider,
        configured_provider=configured_provider,
        model_id=model_id,
    )
    if context_payload := _build_context_payload(context, model_config):
        fields["context"] = context_payload
    return fields, turn.cost_unknown


def build_terminal_note_ai_run_metadata_content(
    status: Literal["completed", "cancelled", "error"],
    *,
    model: Mapping[str, str] | None = None,
    error_info: Mapping[str, Any] | None = None,
    provisional: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build terminal ``io.mindroom.ai_run`` metadata for a note or finalized reply without full run metrics."""
    payload: dict[str, Any] = {
        "version": AI_RUN_METADATA_VERSION,
        "status": status,
    }
    provisional_model = provisional.get("model") if provisional is not None else None
    resolved_model = (
        model if model is not None else (provisional_model if isinstance(provisional_model, Mapping) else None)
    )
    if resolved_model is not None:
        payload["model"] = dict(resolved_model)
    if provisional is not None:
        if "workflow_run_id" in provisional:
            for key in ("run_id", "session_id", "workflow_run_id"):
                if key in provisional:
                    payload[key] = provisional[key]
        if "cost_unknown" in provisional:
            payload["cost_unknown"] = provisional["cost_unknown"]
        for key in PROVISIONAL_METRIC_KEYS:
            value = provisional.get(key)
            if isinstance(value, Mapping):
                payload[key] = dict(value)
    if error_info is not None:
        payload["error"] = dict(error_info)
    return {AI_RUN_METADATA_KEY: payload}


def build_ai_run_metadata_content(
    config: Config,
    record: AnyRunRecord,
    *,
    model_name: str,
    session_id: str,
    status: RunStatus,
    prepared_history: PreparedHistoryState | None = None,
    error_info: Mapping[str, Any] | None = None,
    ended_for_follow_up: bool = False,
) -> dict[str, Any]:
    """Render the terminal turn's own usage, with descendant receipts and leader-only context beside it.

    ``model_name`` is pinned at preparation. ``status`` may override the record's status (e.g. an empty reply).
    Receipt spend is read at render time: an approval resume can make its builder before its calls run.
    """
    receipts = descendant_receipts(record.metadata, live=True)
    metrics_payload, own_cost_unknown = ai_run_metrics_summary(
        config=config,
        model_name=model_name,
        record=record,
        messages=record.messages,
        prepared_history=prepared_history,
        subagents_usd=receipts.subagents_usd,
        workflows_usd=receipts.workflows_usd,
        include_duration=True,
    )
    payload: dict[str, Any] = {
        "version": AI_RUN_METADATA_VERSION,
        "run_id": record.run_id,
        "session_id": session_id,
        "status": status.value.lower(),
        **metrics_payload,
    }
    has_cost = "cost" in payload
    if (own_cost_unknown and has_cost) or receipts.reply_cost_unknown(has_cost=has_cost):
        payload["cost_unknown"] = True
    if prepared_history is not None:
        payload.update(_prepared_history_payload(prepared_history))
    payload["tools"] = {"count": len(run_tool_executions(record))}
    if error_info is not None:
        payload["error"] = dict(error_info)
    if ended_for_follow_up and payload["status"] == "completed":
        payload["ended_for"] = "steer"

    return {AI_RUN_METADATA_KEY: payload}
