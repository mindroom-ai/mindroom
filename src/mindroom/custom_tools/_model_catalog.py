"""Compact model choices for the delegation and workflow tools."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.budgets.pricing import model_prices
from mindroom.config.model_policy import ModelPolicyError
from mindroom.providers.identity import model_identity
from mindroom.token_counting.counts import format_token_threshold
from mindroom.turn_model import ModelScope, resolve_turn_model

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.config.models import ModelConfig, ModelPricing, _TokenRates
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["format_model_catalog"]


def _model_choice(
    name: str,
    model: ModelConfig,
    model_id: str,
    pricing: ModelPricing | None,
    *,
    self_copy_default: str | None,
) -> str:
    """Show an alias, its routed model ID, and its effective rates."""
    choice = name
    if reasoning := model.reasoning:
        levels = "|".join(f"*{level}" if level == reasoning.default else level for level in reasoning.levels)
        choice = f"{name}[{levels}]"
    if model_id != name:
        choice += f" ({model_id or 'unknown ID'})"
    if self_copy_default is not None:
        _, _, effort = self_copy_default.partition("@")
        selected = (
            f": {self_copy_default}"
            if effort and (model.reasoning is None or effort != model.reasoning.default)
            else ""
        )
        choice += f" [self-copy default{selected}]"
    window = model.context_window
    context = "unknown" if window is None else (str(window) if window % 1000 else f"{window // 1000}k")
    rates = "unknown rates"
    if pricing is not None:
        rates = ", ".join(
            [
                _format_rates(pricing),
                *(
                    f">{format_token_threshold(tier.above_input_tokens)}: {_format_rates(tier)}"
                    for tier in pricing.tiers
                ),
            ],
        )
    return f"{choice}: {context} ctx, {rates}"


def _format_rates(rates: _TokenRates) -> str:
    values = (rates.input, rates.output, rates.cache_read_price, rates.cache_write_price)
    return "/".join(str(value).removesuffix(".0") for value in values)


def format_model_catalog(
    config: Config | None,
    agent_name: str | None,
    runtime_paths: RuntimePaths | None,
    *,
    prefix: str = "Available models",
    execution_identity: ToolExecutionIdentity | None = None,
    room_id: str | None = None,
    self_copy: bool = True,
) -> str:
    """List allowed model choices and mark the unbudgeted model requested by a fresh self-copy."""
    if config is None:
        return ""
    caller = config.agents.get(agent_name) if agent_name is not None else None
    allowed = caller.allowed_subagent_models if caller is not None else None
    models = config.models
    filtered = models if allowed is None else {name: model for name, model in models.items() if name in allowed}
    if not filtered:
        return ""
    default_model = None
    if caller is not None and self_copy:
        default_model = caller.default_subagent_model or caller.model
        if caller.default_subagent_model is None and runtime_paths is not None:
            try:
                default_model = resolve_turn_model(
                    config,
                    runtime_paths,
                    ModelScope(
                        entity=agent_name,
                        room_id=execution_identity.room_id if execution_identity is not None else room_id,
                        thread_id=execution_identity.resolved_thread_id if execution_identity is not None else None,
                    ),
                    budget=None,
                ).requested_model_name
            except ModelPolicyError:
                # The default can be fenced even when this turn chose an allowed model explicitly.
                default_model = None
    if any(model.reasoning for model in filtered.values()):
        prefix += " (append @<level> for reasoning effort; * = default)"
    alias = default_model.partition("@")[0] if default_model is not None else None
    prices = model_prices(config)
    choices = []
    has_rates = False
    for name, model in sorted(filtered.items()):
        identity = model_identity(model)
        priced = prices.get((identity.provider, identity.id))
        pricing = priced.pricing if priced is not None else None
        has_rates |= pricing is not None
        default = default_model if name == alias else None
        choices.append(_model_choice(name, model, identity.id, pricing, self_copy_default=default))
    units = " (rates in USD/1M tokens: input/output/cache-read/cache-write)" if has_rates else ""
    return f"{prefix}: {'; '.join(choices)}{units}."
