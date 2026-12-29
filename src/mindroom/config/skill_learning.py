"""Opt-in background skill review settings."""

from pydantic import BaseModel, ConfigDict, Field

from mindroom.config.schema_hints import dashboard_hint

__all__ = ["SkillLearningConfig"]


class SkillLearningConfig(BaseModel):
    """Review standalone agent conversations for durable improvements to learned workspace skills."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=False, description="Review conversations and maintain learned workspace skills")
    model: str | None = Field(
        default=None,
        description="Editor model alias; defaults to the agent's resolved room or thread model",
        json_schema_extra=dashboard_hint(reference="model"),
    )
    # LEGACY_COMPAT: Turn-count scheduling for skill review.
    # Legacy format: `skill_learning.review_interval` counted model replies between reviews.
    # Last legacy release: v2026.12.209; evidence-based scheduling is unreleased.
    # Handling: Accept and validate the setting, but do not use it to schedule reviews.
    # Coverage: tests/test_config_schema.py::test_dashboard_schema_snapshot_is_current
    review_interval: int = Field(
        default=10,
        ge=1,
        le=1000,
        deprecated=True,
        description="Deprecated compatibility field; evidence-based skill learning ignores this value",
    )
    cooldown_seconds: int = Field(
        default=1800,
        ge=0,
        le=86400,
        description="Minimum seconds between review attempts in one conversation",
    )
    triage_model: str | None = Field(
        default=None,
        description="Optional candidate-filter model alias; omit to review in one stage",
        json_schema_extra=dashboard_hint(reference="model"),
    )
    max_input_tokens: int = Field(
        default=100_000,
        ge=4_000,
        le=600_000,
        description="Aggregate input token budget for the editor",
    )
    max_tool_calls: int = Field(default=6, ge=1, le=32, description="Maximum tool calls per review")
    timeout_seconds: int = Field(default=90, ge=10, le=900, description="Maximum seconds per review")
    notify: bool = Field(default=True, description="Post a notice in the conversation when a review changes skills")
    archive_after_days: int = Field(
        default=30,
        ge=0,
        le=3650,
        description="Archive learned skills this many days after creation or last use; 0 keeps them indefinitely",
    )
