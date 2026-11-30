"""Opt-in switch to the agent's cheap model once a thread's prompt cache has expired."""

from pydantic import BaseModel, ConfigDict, Field

from mindroom.config.judgment import JudgmentAlias, JudgmentThreshold
from mindroom.config.schema_hints import dashboard_hint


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
            "Judgment alias; unset inherits judgments.default. If there is no default, or judgment is disabled, "
            "ask the cheap model itself"
        ),
        json_schema_extra=dashboard_hint(reference="judgment_or_disabled", explicit_null=True),
    )
    threshold: JudgmentThreshold = Field(
        default=0.8,
        description="Minimum probability to switch to the cheap model (ignored by LLM judgments)",
    )
