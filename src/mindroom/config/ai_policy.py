"""Tag schema for configured AI destinations and their outbound allowlists."""

from __future__ import annotations

import re
from itertools import count
from typing import Annotated, Literal, Self, get_args

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from mindroom.config.legacy_fields import retired_tool_message
from mindroom.config.tool_aliases import canonical_tool_name

__all__ = [
    "AI_PURPOSES",
    "AIPolicyConfig",
    "AIPurpose",
    "AITagAllowlist",
    "AITags",
]

AIPurpose = Literal["chat", "routing", "judgment", "summary", "memory", "embedding", "rerank", "speech", "ai_tool"]
AI_PURPOSES: tuple[AIPurpose, ...] = get_args(AIPurpose)
_TAG_SLUG = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_policy_instance_ids = count(1)


def _validate_tags(tags: list[str]) -> list[str]:
    tags = [tag.strip() for tag in tags]
    if any(tag == "any" or not _TAG_SLUG.fullmatch(tag) for tag in tags):
        msg = "AI tags must be lowercase slugs (1-64 characters); 'any' is reserved"
        raise ValueError(msg)
    if len(tags) != len(set(tags)):
        msg = "Duplicate AI tags"
        raise ValueError(msg)
    return tags


AITags = Annotated[list[str], AfterValidator(_validate_tags)]
AITagAllowlist = Literal["any"] | AITags


class AIPolicyConfig(BaseModel):  # noqa: PLW1641 - the policy is mutable
    """Instance-wide allowlists and operator attestations for AI destinations."""

    model_config = ConfigDict(extra="forbid")

    default: AITagAllowlist = Field(
        description="Default allowed AI destination tags ('any' = unrestricted, [] = deny all)",
    )
    purposes: dict[AIPurpose, AITagAllowlist] = Field(
        default_factory=dict,
        description="Per-purpose allowlists, each replacing the default",
    )
    tool_tags: dict[str, AITags] = Field(default_factory=dict, description="Trust tags for AI-service toolkits by name")

    _policy_instance_id: int = PrivateAttr(default_factory=_policy_instance_ids.__next__)

    def __eq__(self, other: object) -> bool:
        """Compare authored rules, not the logging identity of the loaded snapshot."""
        if not isinstance(other, AIPolicyConfig):
            return NotImplemented
        return self.__dict__ == other.__dict__

    @field_validator("tool_tags")
    @classmethod
    def _canonical_tool_tags(cls, value: dict[str, AITags]) -> dict[str, AITags]:
        for name in value:
            if guidance := retired_tool_message(name):
                raise ValueError(guidance)
        canonical = {canonical_tool_name(name): tags for name, tags in value.items()}
        if len(canonical) != len(value):
            msg = "Duplicate AI policy tool names after canonicalization"
            raise ValueError(msg)
        return canonical

    @model_validator(mode="after")
    def _require_restrictions(self) -> Self:
        if self.default == "any" and not (self.purposes or self.tool_tags):
            msg = "AI policy with default: any must specify at least one purpose or tool tag; omit ai_policy to leave it off"
            raise ValueError(msg)
        return self
