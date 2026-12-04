"""Opt-in judgments for messages queued during an active response."""

from pydantic import BaseModel, ConfigDict, Field, field_validator

from mindroom.config.judgment import JudgmentAlias, JudgmentThreshold, reject_disabled_judgment
from mindroom.config.schema_hints import dashboard_hint

__all__ = ["MidTurnConfig"]


class MidTurnConfig(BaseModel):
    """Choose whether an agent's active turn may finish before handling queued messages."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = Field(default=True, description="Whether to judge queued messages during an active response")
    judgment: JudgmentAlias | None = Field(
        default=None,
        description=(
            "Judgment alias. Omit on an agent to inherit defaults.mid_turn.judgment if defined, "
            "or judgments.default otherwise. Explicit null clears the inherited alias and uses judgments.default. "
            "A configured backend is required when enabled; 'disabled' is not accepted."
        ),
        json_schema_extra=dashboard_hint(reference="judgment", explicit_null=True),
    )
    threshold: JudgmentThreshold = Field(
        default=0.8,
        description="Minimum probability of deferring a queued message (ignored by LLM judgments)",
    )
    instructions: str = Field(
        default="",
        description="Extra guidance for the finish-or-wrap-up decision",
        json_schema_extra=dashboard_hint(multiline=True, explicit_empty=True),
    )
    defer_reaction: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=r"\S",
        description="Reaction such as 👀 added when a queued message can wait; the message remains queued",
        json_schema_extra=dashboard_hint(explicit_null=True),
    )

    @field_validator("judgment")
    @classmethod
    def require_judgment(cls, alias: str | None) -> str | None:
        """Disable the feature, not its backend."""
        return reject_disabled_judgment(alias, message="Use enabled: false to disable mid_turn")
