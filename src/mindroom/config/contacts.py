"""Opt-in contacts: approved relationships between a personal agent and other agents or people."""

from pydantic import BaseModel, ConfigDict, Field, field_validator

from mindroom.config.judgment import JudgmentAlias, JudgmentThreshold
from mindroom.config.legacy_fields import retired_tool_message
from mindroom.config.schema_hints import dashboard_hint
from mindroom.config.tool_aliases import ToolNames
from mindroom.config.validation import validate_unique_entries

__all__ = ["CONTACT_CONTROL_TOOLS", "ContactsConfig"]

# Tools that act with the owner's authority beyond the conversation, so a contact turn never offers them.
CONTACT_CONTROL_TOOLS = frozenset(
    {
        "contacts",
        "delegate",
        "agent_manager",
        "self_config",
        "config_manager",
        "workflow",
        "claude_agent",
        "skill_manage",
        "dynamic_tools",
        "matrix_user",
    },
)


class ContactsConfig(BaseModel):
    """Contacts settings of one agent: the rules, default tools, and judge of every contact it has."""

    model_config = ConfigDict(extra="forbid")

    rules: list[str] = Field(
        default_factory=list,
        description="Rules that apply to every contact of this agent, ahead of each owner's own rules",
    )
    tools: ToolNames = Field(
        default_factory=list,
        description="Default tools offered in contact turns when the owner chose none for that contact",
        json_schema_extra=dashboard_hint(reference="tool"),
    )
    judgment: JudgmentAlias | None = Field(
        default=None,
        description="Judgment alias for checking messages against the rules; unset inherits judgments.default",
        json_schema_extra=dashboard_hint(reference="judgment_or_disabled"),
    )
    threshold: JudgmentThreshold = Field(
        default=0.8,
        description="Minimum probability that a message passes the rules (ignored by LLM judgments)",
    )
    remote_agents: list[str] = Field(
        default_factory=list,
        description=(
            "Exact or wildcard Matrix IDs of agents on other MindRoom deployments that this agent may ask for "
            "contact and be asked by; empty keeps contacts within this deployment"
        ),
    )

    @field_validator("tools")
    @classmethod
    def refuse_control_tools(cls, tools: list[str]) -> list[str]:
        """Keep retired tools and tools that control MindRoom out of contact turns."""
        for name in tools:
            if guidance := retired_tool_message(name):
                msg = f"contacts.tools: {guidance}"
                raise ValueError(msg)
            if name in CONTACT_CONTROL_TOOLS:
                msg = f"contacts.tools may not include {name}"
                raise ValueError(msg)
        return tools

    @field_validator("remote_agents")
    @classmethod
    def refuse_duplicate_remote_agents(cls, remote_agents: list[str]) -> list[str]:
        """Name each pattern once, so the configured intent has one reading."""
        return validate_unique_entries(remote_agents, field_name="contacts.remote_agents")
