"""Compact model choices for the delegation and workflow tools."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from mindroom.config.models import ModelConfig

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
    models: Mapping[str, ModelConfig],
    *,
    prefix: str = "Available models",
    allowed: Collection[str] | None = None,
    default_model: str | None = None,
) -> str:
    """List configured model choices and explain the reasoning syntax when relevant."""
    filtered = models if allowed is None else {name: model for name, model in models.items() if name in allowed}
    if not filtered:
        return ""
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
