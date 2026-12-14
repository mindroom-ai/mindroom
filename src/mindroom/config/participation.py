"""Opt-in participation in conversations between multiple humans."""

from pydantic import BaseModel, ConfigDict, Field

from mindroom.config.judgment import JudgmentAlias, JudgmentThreshold
from mindroom.config.schema_hints import dashboard_hint

__all__ = ["ParticipationConfig"]


class ParticipationConfig(BaseModel):
    """Pause and judgment settings for an agent's existing threads in any room."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True, description="Whether to decide when to join existing multi-human threads")
    debounce_seconds: float = Field(
        default=3.0,
        ge=0.0,
        le=30.0,
        allow_inf_nan=False,
        description="Quiet window in seconds for eligible text before deciding whether to participate",
    )
    instructions: str = Field(
        default="",
        description="Additional guidance for deciding whether the agent should participate",
        json_schema_extra=dashboard_hint(multiline=True, explicit_empty=True),
    )
    decline_reaction: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=r"\S",
        description="Reaction such as 👍 added to a deliberately declined message; unset keeps declines invisible",
        json_schema_extra=dashboard_hint(explicit_null=True),
    )
    judgment: JudgmentAlias | None = Field(
        default=None,
        description=(
            "Judgment alias. Omit on an agent to inherit defaults.participation.judgment if defined, "
            "or judgments.default otherwise. Explicit null clears the inherited alias and uses judgments.default. "
            "Use the agent's reply model if no backend resolves or the alias is 'disabled'."
        ),
        json_schema_extra=dashboard_hint(reference="judgment_or_disabled", explicit_null=True),
    )
    threshold: JudgmentThreshold = Field(
        default=0.5,
        description="Minimum probability to participate (probability backends only; ignored by LLM judgments)",
    )
