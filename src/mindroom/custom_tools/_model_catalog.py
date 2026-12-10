"""Compact model choices for the delegation and workflow tools."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.turn_model import ModelScope, resolve_turn_model

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.config.models import ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["format_model_catalog"]


def _model_choice(name: str, model: ModelConfig, *, is_default: bool) -> str:
    """Show an alias and its configured routing and pricing facts."""
    choice = name
    if reasoning := model.reasoning:
        levels = "|".join(f"*{level}" if level == reasoning.default else level for level in reasoning.levels)
        choice = f"{name}[{levels}]"
    if model.id != name:
        choice += f" ({model.id or 'unknown ID'})"
    if is_default:
        choice += " [self-copy default]"
    window = model.context_window
    context = "unknown" if window is None else (str(window) if window % 1000 else f"{window // 1000}k")
    rates = "unknown rates"
    if pricing := model.pricing:
        values = (pricing.input, pricing.output, pricing.cache_read_price, pricing.cache_write_price)
        rates = "/".join(str(value).removesuffix(".0") for value in values)
    return f"{choice}: {context} ctx, {rates}"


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
        default_model = caller.default_subagent_model
        if default_model is None and runtime_paths is not None:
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
        if default_model is None:
            default_model = caller.model
    if any(model.reasoning for model in filtered.values()):
        prefix += " (append @<level> for reasoning effort; * = default)"
    alias = default_model.partition("@")[0] if default_model is not None else None
    choices = "; ".join(
        _model_choice(name, model, is_default=name == alias) for name, model in sorted(filtered.items())
    )
    units = (
        " (rates in USD/1M tokens: input/output/cache-read/cache-write)"
        if any(model.pricing is not None for model in filtered.values())
        else ""
    )
    return f"{prefix}: {choices}{units}."
