"""Opt-in switch to the agent's cheap model once a thread's prompt cache has expired."""

from pydantic import BaseModel, ConfigDict, Field

from mindroom.config.judgment import JudgmentAlias, JudgmentThreshold
from mindroom.config.schema_hints import dashboard_hint

__all__ = ["ColdCacheConfig"]


class ColdCacheConfig(BaseModel):
    """Let a judge move a thread to the agent's cheap model once its prompt cache went cold."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = Field(default=True, description="Whether to consider switching cold threads to the cheap model")
    idle_seconds: int | None = Field(
        default=None,
        ge=1,
        description="Idle seconds before a thread counts as cold; unset uses the route's cache lifetime, or 3600 without one",
        json_schema_extra=dashboard_hint(explicit_null=True),
    )
    judgment: JudgmentAlias | None = Field(
        default=None,
        description=(
            "Judgment alias. Omit on an agent to inherit defaults.cold_cache.judgment if defined, "
            "or judgments.default otherwise. Explicit null clears the inherited alias and uses judgments.default. "
            "Use the agent's cheap model if no backend resolves or the alias is 'disabled'."
        ),
        json_schema_extra=dashboard_hint(reference="judgment_or_disabled", explicit_null=True),
    )
    threshold: JudgmentThreshold = Field(
        default=0.8,
        description="Minimum probability to switch to the cheap model (ignored by LLM judgments)",
    )
