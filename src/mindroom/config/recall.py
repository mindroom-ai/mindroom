"""Operator opt-in for Chat's direct Find anything embedding service."""

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["RecallConfig"]


class RecallConfig(BaseModel):
    """Expose only the configured embedder, without giving the client access to MindRoom history."""

    model_config = ConfigDict(extra="forbid", strict=True)

    enabled: bool = Field(default=False, description="Allow authorized Chat clients to use the configured embedder")
