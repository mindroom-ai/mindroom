"""Compact model choices for the delegation and workflow tools."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from mindroom.config.models import ModelConfig

__all__ = ["format_model_catalog"]


def _model_choice(name: str, model: ModelConfig) -> str:
    """Show the alias, any reasoning levels, and a distinct model ID."""
    choice = name
    if reasoning := model.reasoning:
        levels = "|".join(f"*{level}" if level == reasoning.default else level for level in reasoning.levels)
        choice = f"{name}[{levels}]"
    return f"{choice} ({model.id})" if model.id and model.id != name else choice


def format_model_catalog(
    models: Mapping[str, ModelConfig],
    *,
    prefix: str = "Available models",
    allowed: Collection[str] | None = None,
) -> str:
    """List configured model choices and explain the reasoning syntax when relevant."""
    filtered = models if allowed is None else {name: model for name, model in models.items() if name in allowed}
    if not filtered:
        return ""
    if any(model.reasoning for model in filtered.values()):
        prefix += " (append @<level> for reasoning effort; * = default)"
    choices = ", ".join(_model_choice(name, model) for name, model in sorted(filtered.items()))
    return f"{prefix}: {choices}."
