"""Agent and team configuration models."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from mindroom.config.access import (
    InviteAcceptancePolicy,
    OwnerPlaceholderUserIds,
    ResponderAccessConfig,
    RoomJoinPolicy,
    validate_concrete_matrix_user_ids,
)
from mindroom.config.ai_policy import AITagAllowlist  # noqa: TC001
from mindroom.config.automations import AutomationList  # noqa: TC001
from mindroom.config.cold_cache import ColdCacheConfig  # noqa: TC001
from mindroom.config.contacts import ContactsConfig  # noqa: TC001
from mindroom.config.knowledge import KnowledgeGitConfig  # noqa: TC001
from mindroom.config.legacy_fields import reject_legacy_agent_fields
from mindroom.config.listening import ListenConfig  # noqa: TC001
from mindroom.config.memory import AgentMemorySearchConfig, MemoryBackend  # noqa: TC001
from mindroom.config.mid_turn import MidTurnConfig  # noqa: TC001
from mindroom.config.models import (
    CompactionOverrideConfig,
    FileAccess,
    ToolConfigEntry,
    split_model_reference,
    validate_unique_tool_entries,
)
from mindroom.config.participation import ParticipationConfig  # noqa: TC001
from mindroom.config.room_activity import AgentRoomActivityConfig  # noqa: TC001
from mindroom.config.schema_hints import dashboard_hint
from mindroom.config.skill_learning import SkillLearningConfig
from mindroom.config.tool_aliases import ToolNames  # noqa: TC001
from mindroom.config.validation import (
    OptionalNonBlankStr,
    TimezoneName,
    duplicate_items,
    non_empty_stripped,
    validate_history_limit_choice,
    validate_matrix_localpart,
    validate_unique_entries,
)
from mindroom.matrix_identifiers import has_agent_username, validate_matrix_user_id
from mindroom.tool_system.worker_routing import WorkerScope, agent_workspace_relative_path

__all__ = [
    "AgentConfig",
    "AgentPrivateConfig",
    "AgentPrivateKnowledgeConfig",
    "AgentThreadExportConfig",
    "RoomConfig",
    "RoomReplyMode",
    "TeamConfig",
    "is_reserved_private_root_part",
]

_PrivateWorkerScope = Literal["user", "user_agent"]
# `auto` lets the best-fitting or a room's only responder answer a message that mentions no one; `mentions` does not.
RoomReplyMode = Literal["auto", "mentions"]
# Names the primary used beside private workspaces before storage format v2. Keep reserving them so
# the migration can distinguish state from workspaces, even for agents no longer in the config.
# LEGACY_COMPAT: Agno Learning databases left beside private workspaces.
# Legacy format: `learning/<agent>.db` holding requester profiles and memories, written while Learning was enabled.
# Last legacy release: v2026.10.498; replacement: v2026.10.499 retired Learning and writes no learning databases.
# Handling: Storage v2 relocates these databases; `learning` stays reserved to distinguish them from workspaces.
# Coverage: tests/test_private_root_reservations.py::test_primary_state_written_beside_a_private_workspace_is_reserved.
# LEGACY_COMPAT: File memory left in `memory_files/` beside a private workspace.
# Legacy format: `memory_files/<scope>/`, the file-memory root of a scope whose agent had no workspace file-memory path,
#   which the primary could write beside a private workspace.
# Last legacy release: v2026.10.732; replacement: unreleased; file memory lives only in workspaces and team roots.
# Handling: Storage v2 relocates these files; `memory_files` stays reserved to distinguish them from workspaces.
# Coverage: tests/test_private_root_reservations.py::test_primary_state_written_beside_a_private_workspace_is_reserved.
_RESERVED_PRIVATE_ROOT_FIRST_PARTS = frozenset(
    {
        # Session schema and recovery, before and after the Agno bridge.
        ".sessions-recovery.lock",
        "sessions",
        # Obsolete authority paths; v2 relocation leaves them to the tracking migration.
        "agent_modes.json",
        "agent_modes.lock",
        # Primary browser artifacts and profiles, and Matrix call transcripts.
        "browser",
        "browser-profiles",
        "calls",
        # Mem0 vectors and history, and historical private knowledge, Learning and file memory.
        "chroma",
        "mem0",
        "knowledge_db",
        "learning",
        "memory_files",
    },
)


def is_reserved_private_root_part(name: str) -> bool:
    """Check if the first component of a private workspace is a reserved name."""
    return name in _RESERVED_PRIVATE_ROOT_FIRST_PARTS


def _validate_safe_relative_path(
    value: str,
    *,
    field_name: str,
    allow_current_dir: bool = False,
) -> str:
    stripped = non_empty_stripped(value, field_name=field_name)
    path = Path(stripped)
    if path.is_absolute():
        msg = f"{field_name} must be a relative path"
        raise ValueError(msg)
    if ".." in path.parts:
        msg = f"{field_name} must stay within the workspace root"
        raise ValueError(msg)
    if not allow_current_dir and path == Path():
        msg = f"{field_name} must not be the workspace root"
        raise ValueError(msg)

    return stripped


class AgentPrivateKnowledgeConfig(BaseModel):
    """PrivateAgentKnowledge indexed from the agent's private root."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=True,
        description="Whether to index private agent knowledge for this private agent instance",
    )
    description: str = Field(
        default="",
        description="Short description of what this private knowledge contains, shown to agents in knowledge-search tool metadata",
    )
    path: str | None = Field(
        default=None,
        description="Path to a private knowledge directory relative to the private root",
    )
    watch: bool = Field(
        default=True,
        description="When true, private agent knowledge schedules background refresh on access; when false, direct external edits require explicit refresh",
    )
    chunk_size: int = Field(
        default=5000,
        ge=128,
        description="Maximum number of characters per indexed chunk for text-like private knowledge files",
    )
    chunk_overlap: int = Field(
        default=0,
        ge=0,
        description="Number of overlapping characters between adjacent private knowledge chunks",
    )
    git: KnowledgeGitConfig | None = Field(
        default=None,
        description="Optional Git sync configuration for private agent knowledge",
    )

    @field_validator("path")
    @classmethod
    def validate_private_knowledge_path(cls, value: str | None) -> str | None:
        """Private knowledge paths must stay inside the private root."""
        if value is None:
            return None
        return _validate_safe_relative_path(
            value,
            field_name="private.knowledge.path",
            allow_current_dir=True,
        )

    @model_validator(mode="after")
    def validate_chunking(self) -> Self:
        """Ensure chunk overlap is always smaller than chunk size."""
        if self.chunk_overlap >= self.chunk_size:
            msg = "private.knowledge.chunk_overlap must be smaller than private.knowledge.chunk_size"
            raise ValueError(msg)
        return self


class AgentPrivateConfig(BaseModel):
    """Requester-private materialized state for one shared agent definition."""

    model_config = ConfigDict(extra="forbid")

    per: _PrivateWorkerScope = Field(
        description="Worker boundary that gets its own private copy of this agent's state",
    )
    root: str | None = Field(
        default=None,
        description="Workspace path relative to the private-instance agent directory under private_instances/; defaults to <agent_name>_data",
    )
    template_dir: str | None = Field(
        default=None,
        description="Optional local directory copied into each requester root on first use",
    )
    context_files: list[str] | None = Field(
        default=None,
        description="Optional private-root-relative context files loaded into the agent's role context",
    )
    knowledge: AgentPrivateKnowledgeConfig | None = Field(
        default=None,
        description="Optional private agent knowledge indexed from the private root",
    )

    @field_validator("root")
    @classmethod
    def validate_private_root(cls, value: str | None) -> str | None:
        """Private roots must stay relative so requester scoping remains deterministic."""
        if value is None:
            return None
        root = _validate_safe_relative_path(value, field_name="private.root")
        first = Path(root).parts[0]
        if is_reserved_private_root_part(first):
            msg = f"private.root must not use reserved runtime directory '{first}'"
            raise ValueError(msg)
        return root

    @field_validator("template_dir")
    @classmethod
    def validate_template_dir(cls, value: str | None) -> str | None:
        """Normalize configured template directories."""
        if value is None:
            return None
        return non_empty_stripped(value, field_name="private.template_dir")

    @field_validator("context_files")
    @classmethod
    def validate_private_context_files(cls, value: list[str] | None) -> list[str] | None:
        """Private context files must stay inside the private root."""
        if value is None:
            return None
        return [_validate_safe_relative_path(path, field_name="private.context_files") for path in value]


_PrivateThreadExportRoomScope = Literal["owner", "owner_and_agent"]


class AgentThreadExportConfig(BaseModel):
    """Continuous YAML thread exports into this agent's workspace."""

    model_config = ConfigDict(extra="forbid")

    invited_rooms: bool = Field(
        default=True,
        description=(
            "Also export user-created rooms the agent joined through invites; current membership is always required"
        ),
    )
    private_room_scope: _PrivateThreadExportRoomScope = Field(
        default="owner_and_agent",
        description=(
            "Private agents only: require the owner alone, or both owner and agent, to be joined to an exported room"
        ),
    )


class AgentConfig(BaseModel):
    """Configuration for a single agent."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    display_name: str = Field(description="Human-readable name for the agent")
    matrix_username: str | None = Field(
        default=None,
        description=(
            "Matrix localpart for the account MindRoom creates for this agent, instead of mindroom_<agent key>; "
            "set it before the agent's first start"
        ),
    )
    role: str = Field(
        default="",
        description="Description of the agent's purpose",
        json_schema_extra=dashboard_hint(multiline=True),
    )
    tools: list[ToolConfigEntry] = Field(
        default_factory=list,
        description="List of tool entries with optional inline per-agent overrides",
        json_schema_extra=dashboard_hint(reference="tool"),
    )
    include_default_tools: bool = Field(
        default=True,
        description="Whether to merge defaults.tools into this agent's tools",
    )
    skills: list[str] = Field(default_factory=list, description="List of skill names")
    instructions: list[str] = Field(default_factory=list, description="Agent instructions")
    minimal_instructions: list[str] = Field(
        default_factory=list,
        description="Always-present minimal mode instructions",
    )
    rooms: list[str] = Field(
        default_factory=list,
        description="Room keys or Matrix room IDs to join",
        json_schema_extra=dashboard_hint(reference="room"),
    )
    participation: ParticipationConfig | None = Field(
        default=None,
        description=(
            "Adaptive participation in existing multi-human threads across all rooms; "
            "inherits defaults.participation, or set enabled: false to opt out"
        ),
    )
    listen: ListenConfig | None = Field(
        default=None,
        description="Opt-in listening: hear chosen rooms and act silently, through an allowlist of tools, after a quiet period",
    )
    contacts: ContactsConfig | None = Field(
        default=None,
        description="Opt-in contacts: approved relationships with other personal agents and people",
    )
    mid_turn: MidTurnConfig | None = Field(
        default=None,
        description=(
            "Judgments for messages queued during this agent's response across all rooms; "
            "inherits defaults.mid_turn, or set enabled: false to opt out"
        ),
    )
    cold_cache: ColdCacheConfig | None = Field(
        default=None,
        description=(
            "Switch an idle thread to cheap_model for the rest of the thread; "
            "inherits defaults.cold_cache, or set enabled: false to opt out"
        ),
    )
    room_activity: AgentRoomActivityConfig | None = Field(
        default=None,
        description="Per-agent override of defaults.room_activity; omitted fields inherit it",
    )
    access: ResponderAccessConfig | None = Field(
        default=None,
        description="Optional membership-based conversation access policy",
    )
    credential_managers: list[str] = Field(
        default_factory=list,
        description="Concrete Matrix user IDs allowed to manage this agent's credentials",
    )
    desktop_pairing_users: list[str] = Field(
        default_factory=list,
        max_length=32,
        description="Same-server human Matrix IDs allowed new Desktop pairings with this linked agent on mindroom.chat",
    )
    mcp_gateway_shared_credentials: bool = Field(
        default=False,
        description=(
            "Let users who may use this agent call its tools through the MCP gateway even though its worker scope "
            "is shared or unset, so every caller runs them with the agent's shared credentials and worker, "
            "without the agent's instructions; agents with per-user scopes are available without it"
        ),
    )
    accept_invites: InviteAcceptancePolicy = Field(
        default=True,
        description=(
            "true accepts every room invite to this agent, false accepts none, and a list accepts only "
            "invites from matching inviter Matrix IDs or glob patterns"
        ),
    )
    markdown: bool | None = Field(
        default=None,
        description="Whether the system prompt tells the agent its replies are shown as Markdown",
    )
    knowledge_graph: bool | None = Field(
        default=None,
        description="Build a knowledge graph from this agent's conversations and give it the knowledge_graph tool",
    )
    knowledge_graph_edits: bool | None = Field(
        default=None,
        description=(
            "Let this agent delete wrong facts and entities from its knowledge graph, merge duplicate entities, and "
            "rewrite entity summaries"
        ),
    )
    model: str = Field(
        default="default",
        description="Configured model alias used for this agent's replies",
        json_schema_extra=dashboard_hint(reference="model"),
    )
    allow_ai_tags: AITagAllowlist | None = Field(
        default=None,
        description="Further restrict AI destinations by tag (null or 'any' inherits; [] denies all)",
        json_schema_extra=dashboard_hint(explicit_empty=True),
    )
    cheap_model: str | None = Field(
        default=None,
        description="Cheaper model alias this agent may switch to, used by cold_cache",
        json_schema_extra=dashboard_hint(reference="model"),
    )
    default_subagent_model: str | None = Field(
        default=None,
        description="Model alias for new self-copies when neither the call nor its profile specifies a model",
        json_schema_extra=dashboard_hint(reference="model"),
    )
    allowed_subagent_models: list[str] | None = Field(
        default=None,
        description=(
            "Optional allowlist of configured model aliases (without @<level>) for subagents and workflow "
            "agent() calls started by this agent; null allows all configured models"
        ),
        json_schema_extra=dashboard_hint(reference="model"),
    )
    allowed_models: list[str] | None = Field(
        default=None,
        description=(
            "Optional allowlist of configured model aliases (without @<level>) this agent may itself run, covering "
            "its replies, compaction, cheap, listen, and skill-review models, and provider fallbacks; judgment models "
            "stay under the shared ai_policy instead; null allows all configured models"
        ),
        json_schema_extra=dashboard_hint(reference="model"),
    )
    timezone: TimezoneName | None = Field(
        default=None,
        description="IANA timezone for this agent's dates, times, and schedules; inherits the top-level timezone",
    )
    memory_backend: MemoryBackend | None = Field(
        default=None,
        description=(
            "Memory backend override for this agent ('mem0', 'file', 'none', or 'plugin:<name>'); "
            "inherits memory.backend when omitted"
        ),
    )
    memory_search: AgentMemorySearchConfig | None = Field(
        default=None,
        description="Optional per-agent file-memory search override; omitted fields inherit memory.search",
    )
    compaction: CompactionOverrideConfig | None = Field(
        default=None,
        description="Per-agent required-compaction overrides",
    )
    private: AgentPrivateConfig | None = Field(
        default=None,
        description="Optional requester-private state materialized per private.per partition",
    )
    thread_exports: AgentThreadExportConfig | None = Field(
        default=None,
        description=(
            "Keep <workspace>/thread_exports/ current with YAML exports of every thread in rooms this agent is "
            "joined to; true enables the defaults"
        ),
    )
    knowledge_bases: list[str] = Field(
        default_factory=list,
        description="Knowledge base IDs assigned to this agent",
    )
    context_files: list[str] = Field(
        default_factory=list,
        description="Workspace-relative file paths loaded into each freshly built agent instance and prepended to role context",
    )
    thread_mode: Literal["thread", "room"] = Field(
        default="thread",
        description="Conversation threading mode: 'thread' creates Matrix threads per conversation, 'room' uses a single continuous conversation per room (ideal for bridges/mobile)",
    )
    room_thread_modes: dict[str, Literal["thread", "room"]] = Field(
        default_factory=dict,
        description="Per-room thread mode overrides keyed by room key or Matrix room ID",
        json_schema_extra=dashboard_hint(key_reference="room"),
    )
    num_history_runs: int | None = Field(
        default=None,
        ge=1,
        description="Number of prior runs to include as history context (per-agent override)",
    )
    num_history_messages: int | None = Field(
        default=None,
        ge=1,
        description="Max messages from history (mutually exclusive with num_history_runs)",
    )
    max_tool_calls_from_history: int | None = Field(
        default=None,
        ge=0,
        description="Max tool call messages replayed from history (per-agent override)",
    )
    max_tool_calls_per_turn: int | None = Field(
        default=None,
        ge=1,
        description="Maximum tool calls one turn may execute (per-agent override)",
    )
    max_model_calls_per_turn: int | None = Field(
        default=None,
        ge=1,
        strict=True,
        description="Maximum logical model requests started per turn (per-agent override)",
    )
    show_tool_calls: bool | None = Field(
        default=None,
        description="Whether to show tool call details inline in responses (per-agent override)",
    )
    show_reasoning: bool | None = Field(
        default=None,
        description="Whether streamed replies show the model's reasoning to the room (per-agent override)",
    )
    worker_tools: ToolNames | None = Field(
        default=None,
        description="Tool names to route through scoped workers (overrides defaults; None = use the built-in default routing policy)",
        json_schema_extra=dashboard_hint(reference="tool"),
    )
    worker_scope: WorkerScope | None = Field(
        default=None,
        description="Worker runtime reuse mode for routed tools: shared, user, or user_agent. user reuses one runtime per requester across agents and is not an agent-level filesystem isolation boundary",
    )
    file_access: FileAccess | None = Field(
        default=None,
        description="Per-agent override of defaults.file_access (None = inherit the default)",
    )
    terminals: Literal["none", "watch", "type"] = Field(
        default="none",
        description="What people in the agent's rooms may do with its terminals: none, watch, or type",
    )
    allow_self_config: bool | None = Field(
        default=None,
        description="Allow this agent to modify its own configuration via a tool",
    )
    created_agents_per_owner: int = Field(
        default=0,
        ge=0,
        description='How many agents each person may create through this agent with agent_manager_write(action="create", ...); 0 turns agent creation off',
    )
    automations: AutomationList | None = Field(
        default=None,
        description="Automations for this agent, built-in such as prompt_curation or from a plugin; omitted inherits defaults.automations",
    )
    skill_learning: SkillLearningConfig = Field(
        default_factory=SkillLearningConfig,
        description="Opt-in background reviews that create and maintain learned skills in this agent's workspace",
    )
    delegate_to: list[str] = Field(
        default_factory=list,
        description="Allowed agents for run_subagent and continue_subagent, including this agent when explicitly listed",
        json_schema_extra=dashboard_hint(reference="agent"),
    )
    dedicated_subagent_workers: bool = Field(
        default=False,
        description="Allow run_subagent to run a subagent in its own dedicated worker on the docker or kubernetes worker backend",
    )
    tailnet_ssh: bool = Field(
        default=False,
        description=(
            "Let authorized users SSH from the operator's tailnet to the dedicated worker this agent's shell uses"
        ),
    )
    # Keep existing timed grant hashes unchanged when thread workers are disabled.
    thread_workers: bool = Field(
        default=False,
        exclude_if=lambda value: value is False,
        description=(
            "Use separate compute per conversation thread and normal worker key on Docker or Kubernetes, "
            "without changing workspace or credential scope; requires idle worker cleanup"
        ),
    )
    named_workers: int = Field(
        default=0,
        ge=0,
        description=(
            "Maximum named shell workers per requester (0 disables them). "
            "Primary Kubernetes requires user_agent worker scope; auxiliary scratch beside Docker keeps the existing scope."
        ),
    )

    @property
    def tool_names(self) -> list[str]:
        """Return authored tool names without inline override details."""
        return [entry.name for entry in self.tools]

    @model_validator(mode="after")
    def _check_history_config(self) -> Self:
        validate_history_limit_choice(
            num_history_runs=self.num_history_runs,
            num_history_messages=self.num_history_messages,
        )
        if self.private is not None and self.worker_scope is not None:
            msg = "Private agents derive their execution scope from private.per; configure private or worker_scope, not both"
            raise ValueError(msg)
        if self.private is not None and self.listen is not None:
            msg = "Private agents run one instance per requester, so none can listen; configure private or listen, not both"
            raise ValueError(msg)
        return self

    @model_validator(mode="before")
    @classmethod
    def reject_legacy_agent_fields(cls, data: object) -> object:
        """Reject removed legacy fields to prevent silent misconfiguration."""
        return reject_legacy_agent_fields(data)

    @field_validator("thread_exports", mode="before")
    @classmethod
    def normalize_thread_exports(cls, value: object) -> object:
        """Accept ``true``/``false`` as enable-with-defaults/disable."""
        if value is True:
            return AgentThreadExportConfig()
        if value is False:
            return None
        return value

    @field_validator("matrix_username")
    @classmethod
    def _validate_matrix_username(cls, value: str | None) -> str | None:
        """Require a bare Matrix localpart."""
        return None if value is None else validate_matrix_localpart(value, field_name="matrix_username")

    @field_validator("tools")
    @classmethod
    def validate_unique_tools(cls, tools: list[ToolConfigEntry]) -> list[ToolConfigEntry]:
        """Ensure each normalized tool appears at most once."""
        return validate_unique_tool_entries(tools, scope_name="agent")

    @field_validator("allowed_subagent_models")
    @classmethod
    def _validate_allowed_subagent_models(cls, models: list[str] | None) -> list[str] | None:
        if models is None:
            return None
        if not models:
            msg = "allowed_subagent_models must not be empty; omit or set to null to allow all configured models"
            raise ValueError(msg)
        for entry in models:
            if split_model_reference(entry)[1] is not None:
                msg = f"allowed_subagent_models: {entry!r} must be a configured model alias without '@<level>'"
                raise ValueError(msg)
        return validate_unique_entries(models, field_name="allowed_subagent_models")

    @field_validator("knowledge_bases")
    @classmethod
    def validate_unique_knowledge_bases(cls, knowledge_bases: list[str]) -> list[str]:
        """Ensure each knowledge base assignment appears at most once per agent."""
        return validate_unique_entries(knowledge_bases, field_name="knowledge bases")

    @field_validator("context_files")
    @classmethod
    def validate_context_files(cls, values: list[str]) -> list[str]:
        """Ensure configured context files stay inside the canonical workspace."""
        return [agent_workspace_relative_path(value).as_posix() for value in values]

    @field_validator("credential_managers")
    @classmethod
    def validate_credential_managers(cls, values: list[str]) -> list[str]:
        """Require unique, concrete credential-manager identities."""
        return validate_concrete_matrix_user_ids(values, field_name="credential_managers")

    @field_validator("desktop_pairing_users")
    @classmethod
    def validate_desktop_pairing_users(cls, values: list[str]) -> list[str]:
        """Require distinct, exact human account IDs, not managed bot names or globs."""
        for value in values:
            try:
                if not has_agent_username(value):
                    validate_matrix_user_id(value)
                    continue
            except ValueError:
                pass
            msg = "desktop_pairing_users must contain canonical human Matrix user IDs"
            raise ValueError(msg)
        return validate_unique_entries(values, field_name="desktop_pairing_users")


class TeamConfig(BaseModel):
    """Configuration for a team of agents."""

    model_config = ConfigDict(extra="forbid")

    display_name: str = Field(description="Human-readable name for the team")
    role: str = Field(
        description="Description of the team's purpose",
        json_schema_extra=dashboard_hint(multiline=True),
    )
    agents: list[str] = Field(
        min_length=1,
        description="List of agent names that compose this team",
        json_schema_extra=dashboard_hint(reference="agent"),
    )
    rooms: list[str] = Field(
        default_factory=list,
        description="Room keys or Matrix room IDs to join",
        json_schema_extra=dashboard_hint(reference="room"),
    )
    access: ResponderAccessConfig | None = Field(
        default=None,
        description="Optional membership-based conversation access policy",
    )
    accept_invites: InviteAcceptancePolicy = Field(
        default=True,
        description=(
            "true accepts every room invite to this team, false accepts none, and a list accepts only "
            "invites from matching inviter Matrix IDs or glob patterns"
        ),
    )
    model: str = Field(
        default="default",
        description="Configured model alias used for this team's replies",
        json_schema_extra=dashboard_hint(reference="model"),
    )
    mode: Literal["coordinate", "collaborate"] = Field(
        default="coordinate",
        description="Team collaboration mode: coordinate or collaborate",
    )
    compaction: CompactionOverrideConfig | None = Field(
        default=None,
        description="Per-team required-compaction overrides",
    )
    num_history_runs: int | None = Field(
        default=None,
        ge=1,
        description="Number of prior scoped runs to include as team history context",
    )
    num_history_messages: int | None = Field(
        default=None,
        ge=1,
        description="Max messages from team-scoped history (mutually exclusive with num_history_runs)",
    )
    max_tool_calls_from_history: int | None = Field(
        default=None,
        ge=0,
        description="Max tool call messages replayed from team history",
    )
    max_tool_calls_per_turn: int | None = Field(
        default=None,
        ge=1,
        description="Maximum tool calls the team coordinator may execute in one turn, delegations included (per-team override)",
    )
    max_model_calls_per_turn: int | None = Field(
        default=None,
        ge=1,
        strict=True,
        description="Maximum logical model requests started by the team leader per turn (per-team override)",
    )

    @field_validator("agents")
    @classmethod
    def validate_unique_agents(cls, agents: list[str]) -> list[str]:
        """Ensure each team member appears at most once."""
        duplicates = duplicate_items(agents)
        if duplicates:
            msg = f"Duplicate agents are not allowed in a team: {', '.join(duplicates)}"
            raise ValueError(msg)
        return agents

    @model_validator(mode="after")
    def validate_history_settings(self) -> Self:
        """Ensure team history replay knobs stay unambiguous."""
        validate_history_limit_choice(
            num_history_runs=self.num_history_runs,
            num_history_messages=self.num_history_messages,
        )
        return self


class RoomConfig(BaseModel):
    """Configuration for a managed Matrix room."""

    model_config = ConfigDict(extra="forbid")

    display_name: OptionalNonBlankStr = Field(default=None, description="Human-readable Matrix room name")
    description: str = Field(
        default="",
        description="Room purpose shown in the dashboard and used as the topic of a new room or a room without one",
    )
    join_policy: RoomJoinPolicy | None = Field(default=None, description="Room-specific join-policy override")
    listed: bool | None = Field(default=None, description="Room-specific directory-listing override")
    encrypted: bool | None = Field(
        default=None,
        description=(
            "Whether this managed room should have Matrix end-to-end encryption enabled. "
            "Unset inherits room_defaults.encrypted. "
            "Enabling encryption on a Matrix room is irreversible; MindRoom never disables it."
        ),
    )
    invite_users: OwnerPlaceholderUserIds | None = Field(
        default=None,
        description="Room-specific invitation roster override",
    )
    admins: OwnerPlaceholderUserIds | None = Field(
        default=None,
        description="Room-specific Matrix administrator override",
    )
    reply_mode: RoomReplyMode = Field(
        default="auto",
        description=(
            "'auto' lets the best-fitting or the room's only agent or team answer a message that mentions no one; "
            "'mentions' answers only messages that mention an agent or team, and follow-ups in threads an agent or "
            "team already replied in or is still answering"
        ),
    )

    @model_serializer(mode="wrap")
    def serialize_model(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Omit empty room metadata from authored serialization."""
        data = handler(self)
        for field_name in ("display_name", "encrypted", "join_policy", "listed", "invite_users", "admins"):
            if data.get(field_name) is None:
                data.pop(field_name, None)
        return data
