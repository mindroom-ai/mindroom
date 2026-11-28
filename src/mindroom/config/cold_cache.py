"""Opt-in switch to the agent's cheap model once a thread's prompt cache has expired."""

from pydantic import BaseModel, ConfigDict, Field

from mindroom.config.judgment import JudgmentConfig, LLMJudgmentConfig


class ColdCacheConfig(BaseModel):
    """Let a judge move a thread to the agent's cheap model once its prompt cache went cold."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    idle_seconds: int | None = Field(
        default=None,
        ge=1,
        description="Idle seconds before a thread counts as cold; unset uses the route's cache lifetime, or 3600 without one",
    )
    judgment: JudgmentConfig | None = Field(
        default=None,
        description="LLM model alias, TypeSafe, or OpenAI Decisions backend; unset asks the cheap model itself",
    )

    def effective_judgment(self, cheap_model: str) -> JudgmentConfig:
        """Return the configured backend, defaulting to the cheap model as an LLM judge."""
        return self.judgment or LLMJudgmentConfig(provider="llm", model=cheap_model)
