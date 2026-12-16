"""Root configuration model and helpers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from mindroom import yaml_io
from mindroom.access_policy import resolve_responder_access
from mindroom.agent_policy import (
    PRIVATE_KNOWLEDGE_BASE_ID_PREFIX,
    PolicyInputs,
    build_agent_policy_seeds,
    get_agent_delegation_closure,
    get_unsupported_team_agents,
    resolve_agent_policy_index,
    unsupported_team_agent_message,
)
from mindroom.config.access import OwnerPlaceholderUserIds, RoomDefaultsConfig
from mindroom.config.agent import AgentConfig, RoomConfig, TeamConfig  # noqa: TC001
from mindroom.config.ai_policy import AIPolicyConfig  # noqa: TC001 - Pydantic needs the runtime model
from mindroom.config.approval import ToolApprovalConfig
from mindroom.config.auth import AuthorizationConfig
from mindroom.config.budgets import BudgetsConfig  # noqa: TC001
from mindroom.config.calls import CallsConfig, CascadedCallProfile, LiveCallProfile
from mindroom.config.database import DatabaseDefaultsConfig, StoreDatabaseConfig
from mindroom.config.egress_broker import EgressBrokerConfig
from mindroom.config.email_invites import EmailInvitesConfig
from mindroom.config.judgment import DEFAULT_JUDGMENT, DISABLED_JUDGMENT, JudgmentConfig, LLMJudgmentConfig
from mindroom.config.judgment_resolution import cold_cache_cheap_model_issue, mid_turn, mid_turn_judgment
from mindroom.config.knowledge import KnowledgeBaseConfig, RerankerConfig
from mindroom.config.knowledge_graph import KnowledgeGraphConfig
from mindroom.config.legacy_access import AccessMigrationError, migrate_access_config_data
from mindroom.config.legacy_fields import (
    RETIRED_PROMPT_NAMES,
    drop_retired_fields,
    rename_legacy_external_trigger_policy,
    rename_legacy_knowledge_reranker,
)
from mindroom.config.matrix import (
    EventJournalConfig,
    MatrixSpaceConfig,
    MatrixSyncConfig,
    MindRoomUserConfig,
    ServerEmojiConfig,
)
from mindroom.config.memory import MemoryConfig, memory_writer, selection_recalls_graph
from mindroom.config.models import (
    TOOL_PRESETS,
    BackgroundToolJobsConfig,
    DebugConfig,
    DefaultsConfig,
    ModelConfig,
    ModelTable,
    RouterConfig,
    allows_connection_fallback,
    effective_model_reference,
    fallback_references,
    reject_unmergeable_spellings,
    split_model_reference,
    unsupported_level_message,
)
from mindroom.config.personal_agents import (
    PersonalAgentTemplateConfig,
    is_possible_unexpanded_personal_agent_name,
)
from mindroom.config.personal_rooms import PersonalRoomsConfig  # noqa: TC001
from mindroom.config.plugin import PluginEntryConfig  # noqa: TC001
from mindroom.config.resolution import (
    ResolvedAgent,
    ResolvedScope,
    agent_policy,
    agent_tool_facts,
    authored_tool_entries,
    automation_block_reason,
    configured_entity,
    expand_tool_names,
    memory_backend,
    memory_plugin_selectors,
    resolve_agent,
    resolve_scope,
    team_memory_backend,
    team_uses_mem0,
    uses_knowledge_graph,
)
from mindroom.config.resolution import cheap_model as agent_cheap_model
from mindroom.config.schema_hints import DashboardJsonSchema, dashboard_hint, redact_config_for_display
from mindroom.config.slack import SlackConfig, validate_slack_agents
from mindroom.config.tailnet_ssh import TailnetSshConfig
from mindroom.config.triggers import TriggersConfig
from mindroom.config.validation import TimezoneName  # noqa: TC001
from mindroom.config.voice import VoiceConfig
from mindroom.config.yaml_includes import ConfigIncludeError, source_files_fingerprint
from mindroom.constants import (
    AGENT_NAME_PATTERN,
    DEFAULT_WORKER_GRANTABLE_CREDENTIALS,
    RESERVED_ENTITY_NAMES,
    ROUTER_AGENT_NAME,
    ROUTER_DISPLAY_NAME,
    RuntimePaths,
    config_relative_path,
    matrix_state_file,
    resolve_config_relative_path,
    runtime_matrix_homeserver,
)
from mindroom.credentials.service_names import SERVICE_NAME_CHARACTERS, SERVICE_NAME_PATTERN
from mindroom.entity_resolution import (
    names_room,
    resolve_agent_thread_mode,
    resolve_room_scoped_value,
    router_agents_for_room,
)
from mindroom.git_urls import credential_free_repo_url
from mindroom.logging_config import get_logger
from mindroom.matrix.identity import managed_account_key
from mindroom.matrix_identifiers import (
    extract_server_name_from_homeserver,
    is_managed_room_key,
    managed_room_alias_localpart,
    managed_space_alias_localpart,
    server_emoji_alias_localpart,
)
from mindroom.mcp.config import MCPServerConfig, normalize_mcp_server_id
from mindroom.prompt_templates import render_prompt_template, validate_prompt_template_fields
from mindroom.prompts import PROMPT_DEFAULT_NAMES, PROMPT_DEFAULTS
from mindroom.providers.identity import configured_model_prices, model_identity
from mindroom.providers.names import provider_route
from mindroom.providers.openai.settings import validate_paid_destination, validate_paid_model_overrides
from mindroom.room_settings import REPLY_MODE, THREAD_MODE, resolve_room_setting
from mindroom.tool_system.worker_routing import unsupported_shared_only_integration_names
from mindroom.workspaces import runs_in_sandbox_runner, validate_workspace_template_dir

if TYPE_CHECKING:
    from collections.abc import Collection

    from pydantic_core import ErrorDetails

    from mindroom.agent_policy import AgentPolicySeed, ResolvedAgentPolicy
    from mindroom.config.agent import RoomReplyMode
    from mindroom.config.generated_agents import GeneratedAgentInfo
    from mindroom.config.mid_turn import MidTurnConfig
    from mindroom.config.personal_agents import PersonalAgentInstance
    from mindroom.room_settings import RoomThreadMode, SettingRead
    from mindroom.tool_system.worker_routing import WorkerScope

__all__ = [
    "CONFIG_LOAD_USER_ERROR_TYPES",
    "Config",
    "ConfigFileChangedError",
    "ConfigLoadUserError",
    "ConfigRuntimeValidationError",
    "config_validation_issues",
    "config_validation_summary",
    "dashboard_config_schema",
    "format_invalid_config_message",
    "iter_config_validation_messages",
    "redact_authored_config",
    "validation_issue_message",
]

logger = get_logger(__name__)


def _persisted_account_usernames(runtime_paths: RuntimePaths) -> dict[str, str]:
    state_file = matrix_state_file(runtime_paths=runtime_paths)
    if not state_file.exists():
        return {}
    data = yaml_io.safe_load(state_file.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        return {}
    accounts = data.get("accounts")
    if not isinstance(accounts, dict):
        return {}
    usernames: dict[str, str] = {}
    for account_key, account in accounts.items():
        if not isinstance(account_key, str) or not isinstance(account, dict):
            continue
        username = account.get("username")
        if isinstance(username, str) and username:
            usernames[account_key] = username
    return usernames


# Optional root sections an explicit YAML null leaves empty, and that authored serialization drops when empty.
_OPTIONAL_SECTION_NAMES = (
    "teams",
    "rooms",
    "room_models",
    "room_thread_summary_models",
    "knowledge_bases",
    "judgments",
    "mcp_servers",
    "prompts",
    "matrix_space",
    "server_emoji",
    "debug",
    "triggers",
    "matrix_sync",
    "tool_approval",
    "tailnet_ssh",
)


class ConfigRuntimeValidationError(ValueError):
    """Runtime-aware config validation failed after Pydantic schema validation."""


class ConfigFileChangedError(ConfigRuntimeValidationError):
    """The config file changed after a writer loaded the config its change came from."""

    def __init__(self) -> None:
        super().__init__("The configuration file changed after this change read it; retry the change.")


type ConfigLoadUserError = (
    ValidationError | ConfigRuntimeValidationError | AccessMigrationError | yaml.YAMLError | OSError | UnicodeError
)


CONFIG_LOAD_USER_ERROR_TYPES = (
    ValidationError,
    ConfigRuntimeValidationError,
    AccessMigrationError,
    yaml.YAMLError,
    OSError,
    UnicodeError,
)


def validation_issue_message(error: ErrorDetails) -> str:
    """Return what a user reads for one Pydantic error: how to fix an unknown key, or the message a validator raised."""
    if error["type"] == "extra_forbidden":
        return f"Unknown key '{error['loc'][-1]}': remove it or correct its spelling"
    # Pydantic writes a validator's raised message after this prefix.
    return error["msg"].removeprefix("Value error, ")


def config_validation_issues(
    exc: Exception,
) -> list[tuple[tuple[str | int, ...], str]]:
    """Return the user-facing messages of one config validation exception, each with its config location.

    An issue about the whole config is located at `config`.
    """
    if isinstance(exc, ValidationError):
        return [
            (error["loc"] or ("config",), validation_issue_message(error))
            for error in exc.errors(include_context=False)
        ]
    if isinstance(exc, (ConfigRuntimeValidationError, ConfigIncludeError)):
        return [(("config",), str(exc))]
    if isinstance(exc, yaml.YAMLError):
        return [(("config",), f"Could not parse configuration YAML: {exc}")]
    if isinstance(exc, UnicodeError):
        return [(("config",), f"Could not read configuration text: {exc}")]
    return [(("config",), f"Could not load configuration: {exc}")]


def iter_config_validation_messages(
    exc: Exception,
) -> list[tuple[str, str]]:
    """Return the messages of ``config_validation_issues`` with each location written as text."""
    return [
        (" → ".join(str(part) for part in location), message) for location, message in config_validation_issues(exc)
    ]


def config_validation_summary(exc: Exception) -> str:
    """Return a config validation error's issues on one line as ``<location>: <message>``, or another error's text."""
    if not isinstance(exc, (ValidationError, ConfigRuntimeValidationError)):
        return str(exc)
    return "; ".join(f"{location}: {message}" for location, message in iter_config_validation_messages(exc))


def format_invalid_config_message(
    exc: ConfigLoadUserError,
    *,
    footer: str | None = None,
) -> str:
    """Return one shared message for a refused config change: invalid, or the file changed since it was read."""
    if isinstance(exc, ConfigFileChangedError):
        response = f"❌ {exc}"
    else:
        errors = [f"• {location}: {message}" for location, message in iter_config_validation_messages(exc)]
        response = f"❌ Invalid configuration:\n{'\n'.join(errors)}"
    if footer:
        response = f"{response}\n\n{footer}"
    return response


def _strip_empty_root_sections(payload: dict[str, Any]) -> dict[str, Any]:
    """Drop normalized empty root sections from authored config serialization."""
    authored_payload = dict(payload)
    for name in _OPTIONAL_SECTION_NAMES:
        if authored_payload.get(name) == {}:
            authored_payload.pop(name, None)
    if authored_payload.get("plugins") == []:
        authored_payload.pop("plugins", None)
    return authored_payload


def _relative_paths_overlap(left: Path, right: Path) -> bool:
    """Return whether two relative paths overlap by equality, ancestry, or descent."""
    return left == right or left.is_relative_to(right) or right.is_relative_to(left)


@dataclass(frozen=True)
class _KnowledgeBaseSourceSemantics:
    """Source ownership semantics that must match for exact duplicate roots."""

    git_enabled: bool
    git_repo_identity: str
    git_branch: str
    git_credentials_service: str | None
    git_lfs: bool


def _knowledge_base_source_semantics(base_config: KnowledgeBaseConfig) -> _KnowledgeBaseSourceSemantics:
    """Return the source semantics for duplicate-path compatibility checks."""
    git_config = base_config.git
    return _KnowledgeBaseSourceSemantics(
        git_enabled=git_config is not None,
        git_repo_identity=credential_free_repo_url(git_config.repo_url) if git_config is not None else "",
        git_branch=git_config.branch if git_config is not None else "",
        git_credentials_service=git_config.credentials_service if git_config is not None else None,
        git_lfs=git_config.lfs if git_config is not None else False,
    )


def _template_contains_overlapping_subtree(template_dir: Path, target_path: Path) -> bool:
    """Return whether a template already seeds content at or around one target subtree."""
    if not template_dir.is_dir():
        return False
    return any(
        _relative_paths_overlap(source_path.relative_to(template_dir), target_path)
        for source_path in template_dir.rglob("*")
    )


def _context_runtime_paths(info: ValidationInfo) -> RuntimePaths | None:
    """Return the runtime context a caller passed to validation, if any."""
    return info.context.get("runtime_paths") if isinstance(info.context, dict) else None


def _allows_unexpanded_personal_agents(info: ValidationInfo) -> bool:
    """Return whether runtime validation deliberately left the personal-agent roster unexpanded."""
    return isinstance(info.context, dict) and bool(info.context.get("allow_unexpanded_personal_agents"))


def _legacy_paid_aliases(raw: dict[object, object], models: dict[str, ModelConfig], field: str) -> list[str]:
    # LEGACY_COMPAT: per-provider paid overflow slots.
    # Legacy format: {openai: alias, openrouter: alias}, with either slot optional.
    # Last legacy release: openai-first mapping in v2026.12.521; OpenRouter-only maps also landed after that tag.
    # Handling: null openrouter meant omitted; preserve provider pairing and order before validating base aliases.
    # Coverage: tests/test_codex_paid_overflow.py::test_paid_overflow_normalizes_only_the_loaded_config,
    #   tests/test_codex_paid_overflow.py::test_invalid_overflow_config.
    ordered = ("openai", "openrouter")
    if raw.keys() - set(ordered):
        msg = f"{field} legacy mapping accepts only openai and openrouter"
        raise ValueError(msg)
    aliases: list[str] = []
    for route in ordered:
        if route not in raw:
            continue
        alias = raw[route]
        if alias is None and route == "openrouter":
            continue
        if (
            not isinstance(alias, str)
            or (target := models.get(alias)) is None
            or provider_route(target.provider) != route
        ):
            msg = f"{field}.{route} must name a configured {route} model alias"
            raise ValueError(msg)
        aliases.append(alias)
    return aliases


class Config(BaseModel):
    """Complete configuration from YAML."""

    # For runtime-validated loading with roster expansion and plugin/tool checks,
    # use mindroom.config.runtime.load_config or validate_config_with_runtime.
    # Config carries API keys, so rendered validation errors must never echo input values.
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    _source_files: frozenset[Path] = PrivateAttr(default=frozenset())
    _source_fingerprint: str | None = PrivateAttr(default=None)
    _uses_includes: bool = PrivateAttr(default=False)
    _approved_egress_enabled: bool = PrivateAttr(default=False)
    _runtime_knowledge_base_overlays: dict[str, KnowledgeBaseConfig] = PrivateAttr(default_factory=dict)
    _personal_agent_instances: dict[str, PersonalAgentInstance] = PrivateAttr(default_factory=dict)
    _personal_agent_call_templates: dict[str, str] = PrivateAttr(default_factory=dict)
    _personal_agent_call_agents: dict[str, str] = PrivateAttr(default_factory=dict)
    _allows_unexpanded_team_members: bool = PrivateAttr(default=False)
    _generated_agent_dumps: dict[str, dict[str, Any]] = PrivateAttr(default_factory=dict)
    _generated_agents: dict[str, GeneratedAgentInfo] = PrivateAttr(default_factory=dict)
    _reserved_created_agent_names: frozenset[str] = PrivateAttr(default=frozenset())
    _personal_agents_added_agents_section: bool = PrivateAttr(default=False)

    egress_broker: EgressBrokerConfig = Field(
        default_factory=EgressBrokerConfig,
        description="Credential-injecting egress broker for shell traffic",
    )

    IMPLIED_TOOLS: ClassVar[dict[str, tuple[str, ...]]] = {
        "matrix_message": ("attachments", "matrix_room"),
    }

    administrators: OwnerPlaceholderUserIds = Field(
        default_factory=list,
        description="Concrete Matrix user IDs with platform-wide administrative authority",
    )
    room_defaults: RoomDefaultsConfig = Field(
        default_factory=RoomDefaultsConfig,
        description="Desired Matrix state inherited by managed rooms",
    )
    agents: dict[str, AgentConfig] = Field(default_factory=dict, description="Agent configurations")
    teams: dict[str, TeamConfig] = Field(default_factory=dict, description="Team configurations")
    rooms: dict[str, RoomConfig] = Field(default_factory=dict, description="Managed Matrix room metadata")
    room_models: dict[str, str] = Field(
        default_factory=dict,
        description="Room-specific model overrides",
        json_schema_extra=dashboard_hint(key_reference="room", reference="model"),
    )
    room_thread_summary_models: dict[str, str] = Field(
        default_factory=dict,
        description="Room-specific model overrides for automatic thread summaries",
        json_schema_extra=dashboard_hint(key_reference="room", reference="model"),
    )
    plugins: list[PluginEntryConfig] = Field(default_factory=list, description="Plugin entries")
    debug: DebugConfig = Field(default_factory=DebugConfig, description="Debug and diagnostic settings")
    prompts: dict[str, str] = Field(
        default_factory=dict,
        description="Built-in prompt overrides keyed by the uppercase global name from mindroom.prompts",
        json_schema_extra=dashboard_hint(multiline=True),
    )
    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig, description="Default values")
    memory: MemoryConfig = Field(default_factory=MemoryConfig, description="Memory configuration")
    knowledge_graph: KnowledgeGraphConfig = Field(
        default_factory=KnowledgeGraphConfig,
        description="Knowledge graph built from graph-enabled agents' conversations",
    )
    knowledge_bases: dict[str, KnowledgeBaseConfig] = Field(
        default_factory=dict,
        description="Knowledge base configurations keyed by base ID",
    )
    ai_policy: AIPolicyConfig | None = Field(default=None, description="Allowed destinations for outbound AI requests")
    reranker: RerankerConfig | None = Field(
        default=None,
        description=(
            "Optional reranker for search_knowledge_base results, and for memory searches with memory.search.rerank; "
            "searches keep hybrid ranking without one"
        ),
    )
    mcp_servers: dict[str, MCPServerConfig] = Field(
        default_factory=dict,
        description="MCP server configurations keyed by server id",
    )
    triggers: TriggersConfig = Field(
        default_factory=TriggersConfig,
        description="Global settings for direct signed webhooks, reactive watches, shared event sources, and script checks",
    )
    # Validating the default turns it into a ``ModelTable`` too, so an omitted ``models`` still reads references.
    models: dict[str, ModelConfig] = Field(
        default_factory=dict,
        validate_default=True,
        description="Model configurations",
    )
    tool_approval: ToolApprovalConfig = Field(
        default_factory=ToolApprovalConfig,
        description="Tool-approval rules for agent-initiated tool calls",
    )
    email_invites: EmailInvitesConfig = Field(
        default_factory=EmailInvitesConfig,
        description="Invites to a room by email through the email_invite tool",
    )
    judgments: dict[str, JudgmentConfig] = Field(
        default_factory=dict,
        description="Named judgment backends (optional 'default' is inherited by active judgment sites)",
        json_schema_extra=dashboard_hint(key_placeholder="default"),
    )
    router: RouterConfig = Field(default_factory=RouterConfig, description="Router configuration")
    personal_agents: dict[str, PersonalAgentTemplateConfig] = Field(
        default_factory=dict,
        description=(
            "Templates that give every onboarded user their own agent; "
            "select a template's key as the Personal rooms agent to use it"
        ),
        json_schema_extra=dashboard_hint(key_placeholder="mind"),
    )
    personal_rooms: PersonalRoomsConfig | None = Field(default=None, description="Optional native personal agent rooms")
    budgets: BudgetsConfig | None = Field(default=None, description="Optional per-user monthly spending budgets")
    voice: VoiceConfig = Field(default_factory=VoiceConfig, description="Voice configuration")
    calls: CallsConfig = Field(default_factory=CallsConfig, description="Voice call (MatrixRTC) configuration")
    background_tool_jobs: BackgroundToolJobsConfig = Field(
        default_factory=BackgroundToolJobsConfig,
        description="Managed background tool execution, on by default; turning it on or off and its exclusions need a restart.",
    )
    event_journal: EventJournalConfig = Field(
        default_factory=EventJournalConfig,
        description="Durable Matrix event-journal store",
    )
    database: DatabaseDefaultsConfig = Field(
        default_factory=DatabaseDefaultsConfig,
        description="Shared PostgreSQL defaults for session storage and workflow runs (not the event journal)",
    )
    session_storage: StoreDatabaseConfig = Field(
        default_factory=StoreDatabaseConfig,
        description="Session storage database settings, pinned at startup",
    )
    workflow_runs: StoreDatabaseConfig = Field(
        default_factory=StoreDatabaseConfig,
        description="Workflow run database settings, pinned at startup",
    )
    matrix_sync: MatrixSyncConfig = Field(
        default_factory=MatrixSyncConfig,
        description="Matrix event sync transport configuration",
    )
    slack: SlackConfig = Field(
        default_factory=SlackConfig,
        description="Slack integration: how Slack workspace members map to Matrix users",
    )
    tailnet_ssh: TailnetSshConfig = Field(
        default_factory=TailnetSshConfig,
        description="Tailnet SSH credentials for users of the operator-managed tailnet",
    )
    timezone: TimezoneName = Field(
        default="UTC",
        description="IANA timezone for dates, times, and schedules (e.g., 'America/New_York'); agents can override it",
    )
    scheduler_catch_up_grace_seconds: int = Field(
        default=3600,
        ge=0,
        description="Maximum lateness for recovering a missed recurring task; 0 disables catch-up",
    )
    mindroom_user: MindRoomUserConfig | None = Field(
        default=None,
        description="Configuration for the internal MindRoom user account (omit for hosted/public profiles)",
    )
    matrix_space: MatrixSpaceConfig = Field(
        default_factory=MatrixSpaceConfig,
        description="Optional root Matrix Space for grouping managed rooms",
    )
    server_emoji: ServerEmojiConfig = Field(
        default_factory=ServerEmojiConfig,
        description="Optional room whose emoji packs every MindRoom Chat user on the homeserver can use",
    )
    authorization: AuthorizationConfig = Field(
        default_factory=AuthorizationConfig,
        description="Authorization configuration with fine-grained permissions",
    )
    bot_accounts: list[str] = Field(
        default_factory=list,
        description="Matrix user IDs of non-MindRoom bots (e.g., bridge bots) that should be treated like agents for response logic — their messages won't trigger the multi-human-thread mention requirement",
    )

    @field_validator("models")
    @classmethod
    def validate_model_names(cls, models: dict[str, ModelConfig]) -> ModelTable:
        """Reject an empty model name, or one with a character its dashboard key ``model:<name>`` cannot carry.

        The names cannot carry ``@``, so the returned table reads ``name@level`` as the model at that level.
        """
        invalid = sorted(name for name in models if not SERVICE_NAME_PATTERN.fullmatch(name))
        if invalid:
            keys = ", ".join(f"models.{name}" for name in invalid)
            msg = f"Model names can only include {SERVICE_NAME_CHARACTERS}; rename {keys} and update every reference"
            raise ValueError(msg)
        return ModelTable(models)

    def _unknown_model_message(self, label: str, model: str, fallback: str | None = None) -> str:
        if reason := unsupported_level_message(self.models, model):
            return f"{label}: {reason}"
        return fallback if fallback is not None else f"Unknown {label}: {model!r}"

    @model_validator(mode="after")
    def validate_codex_allowance_guards(self) -> Config:
        """Prevent bypassing the included usage guard by selecting another model on the same login."""
        guarded: dict[str, bool] = {}
        for model in self.models.values():
            if (slot := model.codex_connection) is None:
                continue
            if guarded.setdefault(slot, model.requires_included_usage) != model.requires_included_usage:
                msg = f"Models on Codex connection {slot!r} must agree on require_included_usage"
                raise ValueError(msg)
        self._validate_paid_overflow()
        return self

    def _validate_paid_overflow(self) -> None:
        """Validate the authored chain and keep only ordered base aliases in the loaded config."""
        for name, model in self.models.items():
            extra = model.extra_kwargs or {}
            if "paid_overflow" not in extra:
                continue
            field = f"models.{name}.extra_kwargs.paid_overflow"
            route = provider_route(model.provider)
            authored = extra["paid_overflow"]
            # LEGACY_COMPAT: explicit top-level null disabled paid overflow on Codex.
            # Legacy format: extra_kwargs.paid_overflow: null; last legacy release: v2026.12.523 (pre-list schema).
            # Handling: omit the key on the loaded copy only; nested legacy slot validation is unchanged.
            # Coverage: tests/test_codex_paid_overflow.py::test_top_level_null_disables_paid_overflow.
            if route == "codex" and authored is None:
                settings = dict(extra)
                del settings["paid_overflow"]
                self.models[name] = model.model_copy(update={"extra_kwargs": settings or None})
                continue
            if route != "codex" or not model.requires_included_usage:
                msg = f"{field} requires a Codex model with require_included_usage: true"
                raise ValueError(msg)
            validate_paid_model_overrides(model, field)
            aliases = _legacy_paid_aliases(authored, self.models, field) if isinstance(authored, dict) else authored
            if not isinstance(aliases, list) or not aliases or not all(isinstance(alias, str) for alias in aliases):
                msg = f"{field} must be a nonempty list of configured model aliases"
                raise ValueError(msg)
            if len(aliases) != len(set(aliases)) or any(
                alias == name or "@" in alias or alias not in self.models for alias in aliases
            ):
                msg = f"{field} must name distinct configured model aliases without a reasoning level or self-reference"
                raise ValueError(msg)
            model_id = model_identity(model).id
            for alias in aliases:
                target = self.models[alias]
                if target.fallbacks or "paid_overflow" in (target.extra_kwargs or {}):
                    msg = f"{field} targets cannot configure fallbacks or paid_overflow"
                    raise ValueError(msg)
                validate_paid_destination(target, field, codex_model_id=model_id)
            self.models[name] = model.model_copy(update={"extra_kwargs": extra | {"paid_overflow": list(aliases)}})

    @model_validator(mode="after")
    def validate_model_fallbacks(self) -> Config:
        """Require each model's ``fallbacks`` to name other configured models, once each, without a cycle."""
        for name, model in self.models.items():
            for fallback in model.fallbacks:
                if fallback == name:
                    msg = f"models.{name}.fallbacks must not name the model itself"
                    raise ValueError(msg)
                # A ``name@level`` reference is not a configured name, though the table finds it.
                if fallback not in self.models.keys():  # noqa: SIM118 - ModelTable.__contains__ accepts name@level
                    available = ", ".join(sorted(self.models))
                    msg = f"models.{name}.fallbacks: unknown model {fallback!r}. Configured models: {available}"
                    raise ValueError(msg)
            if len(set(model.fallbacks)) != len(model.fallbacks):
                msg = f"models.{name}.fallbacks must not repeat a model"
                raise ValueError(msg)
        self._validate_fallback_cycles()
        return self

    def _validate_fallback_cycles(self) -> None:
        """Raise ``ValueError`` when following ``fallbacks`` reaches a cycle; each model is explored once."""
        done: set[str] = set()
        path: list[str] = []

        def visit(name: str) -> None:
            path.append(name)
            for fallback in self.models[name].fallbacks:
                if fallback in path:
                    cycle = [*path[path.index(fallback) :], fallback]
                    msg = f"models fallbacks form a cycle: {' -> '.join(cycle)}"
                    raise ValueError(msg)
                if fallback not in done:
                    visit(fallback)
            path.pop()
            done.add(name)

        for name in self.models:
            if name not in done:
                visit(name)

    @model_validator(mode="after")
    def validate_budgets(self) -> Config:
        """Require a configured fallback model for budgets."""
        if self.budgets is None:
            return self
        fallback = self.budgets.fallback_model
        if fallback not in self.models:
            msg = self._unknown_model_message("budgets fallback_model", fallback)
            raise ValueError(msg)
        # Substitution starts a new chain. Check it only for named routes the budget can actually substitute.
        destination = self.models[fallback]
        chain = (destination, *(self.models[ref] for ref in fallback_references(self.models, fallback)))
        priced = {identity for identity, _, _ in configured_model_prices(self.models)}
        if destination.codex_connection is not None or any(
            model.codex_connection is not None
            and any(not allows_connection_fallback(model, candidate) for candidate in chain)
            and model_identity(model) in priced
            for model in self.models.values()
        ):
            msg = (
                "budgets.fallback_model and its fallbacks cannot switch Codex connections "
                "or substitute for models that require included Codex usage"
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_memory_auto_flush_model(self) -> Config:
        """Require the auto-flush extractor model to name a configured model."""
        extractor_model = self.memory.auto_flush.extractor.model
        if extractor_model is not None and extractor_model not in self.models:
            msg = self._unknown_model_message("memory.auto_flush.extractor.model", extractor_model)
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_vertex_ai_embedder_memory(self) -> Config:
        """Reject the vertex_ai embedder where memory uses Mem0, whose own embedder clients cannot call it."""
        if self.memory.embedder.provider != "vertex_ai":
            return self
        agents = [*self.agents.values(), *(template.agent for template in self.personal_agents.values())]
        selections = {agent.memory_backend or self.memory.backend for agent in agents}
        backends = {memory_writer(selection) for selection in selections}
        mixed_team = backends >= {"file", "none"}
        if mixed_team and any(map(selection_recalls_graph, selections)):
            # A graph-only agent has no writer, but only an actual mixed team would fall back to Mem0.
            mixed_team = any(team_uses_mem0(self, name) for name in self.teams)
        if memory_backend(self, None) == "mem0" or "mem0" in backends or mixed_team:
            msg = (
                "the vertex_ai embedder does not serve the mem0 memory backend; set memory.backend and every "
                "agent's memory_backend to file, or all of them to none"
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_personal_rooms(self, info: ValidationInfo) -> Config:
        """Require a real target and onboarding rooms observed by the router."""
        if self.personal_rooms is not None:
            if self.personal_rooms.agent not in self.agents and self.personal_rooms.agent not in self.personal_agents:
                msg = "personal_rooms.agent must name a configured agent or personal_agents template"
                raise ValueError(msg)
            configured_rooms = self.get_all_configured_rooms()
            if self.personal_agents and _allows_unexpanded_personal_agents(info):
                configured_rooms.update(self._unexpanded_personal_agent_rooms())
            if set(self.personal_rooms.onboarding_rooms) - configured_rooms:
                msg = "personal_rooms.onboarding_rooms must name configured rooms"
                raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_personal_agent_templates(self) -> Config:
        """Check template names and memory selectors in raw overrides even before roster expansion."""
        invalid = sorted(
            key for key in self.personal_agents if not AGENT_NAME_PATTERN.fullmatch(key) or key in RESERVED_ENTITY_NAMES
        )
        if invalid:
            msg = f"personal_agents keys must be alphanumeric/underscore and not reserved, got: {', '.join(invalid)}"
            raise ValueError(msg)
        reused = sorted(set(self.personal_agents) & (set(self.agents) | set(self.teams)))
        if reused:
            msg = f"personal_agents keys must not equal an agent or team key: {', '.join(reused)}"
            raise ValueError(msg)
        if self.personal_agents:
            memory_plugin_selectors(self)  # Validate raw users overrides before expansion.
        return self

    @model_validator(mode="before")
    @classmethod
    def normalize_root_config(cls, data: object) -> object:
        """Replace explicit YAML nulls in optional root sections and migrate retired settings."""
        if not isinstance(data, dict):
            return data
        normalized = rename_legacy_knowledge_reranker(cast("dict[str, Any]", data.copy()))
        normalized = rename_legacy_external_trigger_policy(normalized)
        for name in _OPTIONAL_SECTION_NAMES:
            if normalized.get(name) is None:
                normalized[name] = {}
        if normalized.get("plugins") is None:
            normalized["plugins"] = []
        return migrate_access_config_data(normalized).data

    @field_validator("plugins", mode="before")
    @classmethod
    def normalize_plugins(cls, value: object) -> object:
        """Normalize legacy string plugin entries into structured config objects."""
        if not isinstance(value, list):
            return value
        return [{"path": plugin_entry} if isinstance(plugin_entry, str) else plugin_entry for plugin_entry in value]

    @field_validator("prompts", mode="before")
    @classmethod
    def drop_retired_prompt_overrides(cls, value: object) -> object:
        """Drop overrides of retired prompts, before unknown names are rejected."""
        return drop_retired_fields(value, RETIRED_PROMPT_NAMES)

    @field_validator("prompts")
    @classmethod
    def validate_prompt_overrides(cls, value: dict[str, str]) -> dict[str, str]:
        """Ensure prompt overrides map to known built-in string prompt globals."""
        unknown_names = sorted(set(value) - PROMPT_DEFAULT_NAMES)
        if unknown_names:
            allowed = ", ".join(sorted(PROMPT_DEFAULT_NAMES))
            unknown = ", ".join(unknown_names)
            msg = f"Unknown prompt override(s): {unknown}. Allowed prompt names: {allowed}"
            raise ValueError(msg)
        for prompt_name, prompt_text in value.items():
            validate_prompt_template_fields(prompt_name, prompt_text)
        return value

    def get_prompt(self, name: str) -> str:
        """Return one configured prompt override or the built-in default."""
        if name in self.prompts:
            return self.prompts[name]
        return PROMPT_DEFAULTS[name]

    def render_prompt(self, name: str, **kwargs: object) -> str:
        """Render one configured prompt with MindRoom's small bare-field template syntax."""
        return render_prompt_template(self.get_prompt(name), **kwargs)

    @model_validator(mode="after")
    def validate_entity_names(self) -> Config:
        """Ensure agent and team names contain only alphanumeric characters and underscores."""
        invalid_agents = [name for name in self.agents if not AGENT_NAME_PATTERN.fullmatch(name)]
        invalid_teams = [name for name in self.teams if not AGENT_NAME_PATTERN.fullmatch(name)]
        invalid_mcp_servers = [name for name in self.mcp_servers if not AGENT_NAME_PATTERN.fullmatch(name)]
        invalid = sorted(invalid_agents + invalid_teams + invalid_mcp_servers)
        if invalid:
            msg = f"Agent, team, and MCP server names must be alphanumeric/underscore only, got: {', '.join(invalid)}"
            raise ValueError(msg)
        overlapping_names = sorted(set(self.agents) & set(self.teams))
        if overlapping_names:
            msg = f"Agent and team names must be distinct, overlapping keys: {', '.join(overlapping_names)}"
            raise ValueError(msg)
        reserved_entity_names = sorted((set(self.agents) | set(self.teams)) & RESERVED_ENTITY_NAMES)
        if reserved_entity_names:
            msg = (
                f"Agent and team names must not use reserved internal entity names: {', '.join(reserved_entity_names)}"
            )
            raise ValueError(msg)
        for server_id in self.mcp_servers:
            normalize_mcp_server_id(server_id)
        return self

    @model_validator(mode="after")
    def validate_tool_spellings_across_layers(self) -> Config:
        """Refuse a default and an agent entry that name one toolkit differently unless both are plain."""
        defaults = {entry.name: entry for entry in self.defaults.tools}
        for agent_name, agent in self.agents.items():
            for entry in agent.tools if agent.include_default_tools else ():
                default = defaults.get(entry.name)
                if default is not None and len({*default.spellings, *entry.spellings}) > 1:
                    reject_unmergeable_spellings(entry, default, scope=f"agents.{agent_name}.tools and defaults.tools")
        return self

    @model_validator(mode="after")
    def validate_egress_service_agents(self, info: ValidationInfo) -> Config:
        """Ensure each egress service's `agents` list names configured agents."""
        allow_unexpanded = bool(self.personal_agents) and _allows_unexpanded_personal_agents(info)
        for name, service in self.egress_broker.services.items():
            unknown_agents = sorted(
                agent_name
                for agent_name in set(service.agents or ()) - self.agents.keys()
                if not (allow_unexpanded and self._is_possible_unexpanded_personal_agent_name(agent_name))
            )
            if unknown_agents:
                msg = f"egress_broker.services.{name}.agents references unknown agent(s): {', '.join(unknown_agents)}"
                raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_call_agents(self) -> Config:
        """Ensure call agents and normal-agent model references are valid."""
        unknown_agents = sorted(set(self.calls.agents) - set(self.agents))
        if unknown_agents:
            msg = f"calls.agents references unknown agent(s): {', '.join(unknown_agents)}"
            raise ValueError(msg)

        for profile_name, profile in sorted(self.calls.profiles.items()):
            field, model = (
                ("model", profile.model)
                if isinstance(profile, CascadedCallProfile)
                else ("agent_model", profile.agent_model)
                if isinstance(profile, LiveCallProfile)
                else (None, None)
            )
            if field is not None and (reason := unsupported_level_message(self.models, model)):
                msg = f"calls.profiles.{profile_name}.{field}: {reason}"
                raise ValueError(msg)

        invalid_models = sorted(
            f"{profile_name} -> {profile.model}"
            for profile_name, profile in self.calls.profiles.items()
            if isinstance(profile, CascadedCallProfile)
            and profile.model is not None
            and profile.model not in self.models
        )
        if invalid_models:
            msg = "calls.profiles references unknown cascaded model(s): " + ", ".join(invalid_models)
            raise ValueError(msg)

        invalid_live_models = sorted(
            f"{profile_name} -> {profile.agent_model}"
            for profile_name, profile in self.calls.profiles.items()
            if isinstance(profile, LiveCallProfile)
            and profile.agent_model is not None
            and profile.agent_model not in self.models
        )
        if invalid_live_models:
            msg = "calls.profiles references unknown Live agent model(s): " + ", ".join(invalid_live_models)
            raise ValueError(msg)

        notes_model = self.calls.transcripts.notes_model
        if notes_model is not None and notes_model not in self.models:
            msg = self._unknown_model_message(
                "calls.transcripts.notes_model",
                notes_model,
                f"calls.transcripts.notes_model references unknown model: {notes_model}",
            )
            raise ValueError(msg)

        return self

    @model_validator(mode="after")
    def validate_desktop_pairing_users(self, info: ValidationInfo) -> Config:
        """Reject foreign or configured bot recipients in the deployment's pairing policy."""
        paths = _context_runtime_paths(info)
        domain = self.get_domain(paths) if paths is not None else None
        if sum(bool(agent.desktop_pairing_users) for agent in self.agents.values()) > 16:
            msg = "desktop_pairing_users may be configured on at most 16 agents"
            raise ValueError(msg)
        for name, agent in self.agents.items():
            for user_id in agent.desktop_pairing_users:
                if user_id in self.bot_accounts or (domain is not None and user_id.partition(":")[2] != domain):
                    msg = f"agents.{name}.desktop_pairing_users must contain only same-server human Matrix user IDs"
                    raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_membership_access_room_references(self, info: ValidationInfo) -> Config:
        """Require membership grants to reference configured managed-room keys."""
        configured_managed_room_keys = self.managed_room_keys()
        if self.personal_agents and _allows_unexpanded_personal_agents(info):
            configured_managed_room_keys.update(self._unexpanded_personal_agent_room_keys())
        responder_names = (*self.agents, *self.teams, ROUTER_AGENT_NAME)
        invalid_room_references = sorted(
            f"{entity_name} -> {room_key}"
            for entity_name in responder_names
            for room_key in resolve_responder_access(self, entity_name).members_of_rooms
            if room_key not in configured_managed_room_keys
        )
        if invalid_room_references:
            msg = "Responder access members_of_rooms must reference configured managed room keys: " + ", ".join(
                invalid_room_references,
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_slack_config(self) -> Config:
        """Check each agent's Slack `channels` and `room`, and that every channel has at most one answering agent."""
        validate_slack_agents(self)
        return self

    @model_validator(mode="after")
    def validate_delegate_to(self, info: ValidationInfo) -> Config:
        """Ensure delegate_to targets exist."""
        allow_unexpanded = bool(self.personal_agents) and _allows_unexpanded_personal_agents(info)
        for agent_name, agent_config in self.agents.items():
            for target in agent_config.delegate_to:
                if target not in self.agents and not (
                    allow_unexpanded and self._is_possible_unexpanded_personal_agent_name(target)
                ):
                    msg = f"Agent '{agent_name}' delegates to unknown agent '{target}'"
                    raise ValueError(msg)
        return self

    def _is_possible_unexpanded_personal_agent_name(self, name: str) -> bool:
        """Return whether a missing name could belong to an unexpanded personal-agent roster entry."""
        return is_possible_unexpanded_personal_agent_name(name, teams=self.teams, personal_agents=self.personal_agents)

    @model_validator(mode="after")
    def validate_team_agents(self, info: ValidationInfo) -> Config:
        """Ensure team members exist and do not use private requester-local state."""
        allow_unexpanded = bool(self.personal_agents) and _allows_unexpanded_personal_agents(info)
        for team_name, team_config in self.teams.items():
            members = team_config.agents
            if allow_unexpanded:
                members = [
                    name
                    for name in members
                    if name in self.agents or not self._is_possible_unexpanded_personal_agent_name(name)
                ]
            self.assert_team_agents_supported(members, team_name=team_name)
            if len(members) == len(team_config.agents):
                team_memory_backend(self, members, team_name=team_name)
        self._allows_unexpanded_team_members = allow_unexpanded
        return self

    def _explicit_compaction_model_references(self) -> list[tuple[str, str]]:
        """Return `(label, model)` for each explicit compaction model reference in defaults, agents, and teams."""
        scoped_compactions = [
            ("defaults", self.defaults.compaction),
            *((f"agents.{agent_name}", agent_config.compaction) for agent_name, agent_config in self.agents.items()),
            *((f"teams.{team_name}", team_config.compaction) for team_name, team_config in self.teams.items()),
        ]
        return [
            (f"{scope_label}.compaction.model", compaction.model)
            for scope_label, compaction in scoped_compactions
            if compaction is not None and compaction.model is not None
        ]

    @model_validator(mode="after")
    def validate_compaction_model_references(self) -> Config:
        """Ensure explicit compaction model references are statically valid."""
        references = self._explicit_compaction_model_references()
        for label, model in references:
            if reason := unsupported_level_message(self.models, model):
                msg = f"{label}: {reason}"
                raise ValueError(msg)
        invalid_references = sorted(f"{label} -> {model}" for label, model in references if model not in self.models)
        if invalid_references:
            msg = "Compaction model references unknown models: " + ", ".join(invalid_references)
            raise ValueError(msg)

        missing_context_windows = sorted(
            f"{label} -> {model}" for label, model in references if self.models[model].context_window is None
        )
        if missing_context_windows:
            msg = "Explicit compaction model references require a model with context_window: " + ", ".join(
                missing_context_windows,
            )
            raise ValueError(msg)

        return self

    @model_validator(mode="after")
    def validate_contact_matrix_message(self) -> Config:
        """Keep matrix_message available outside Code Mode, including for expanded personal agents."""
        for agent_name, agent in self.agents.items():
            if agent.contacts is not None and any(
                entry.name == "matrix_message" and entry.defer == "code_mode"
                for entry in authored_tool_entries(self, agent_name)
            ):
                msg = (
                    f"agents.{agent_name}.tools: contact turns require direct matrix_message access; "
                    "override matrix_message to defer: false or defer: true on that agent."
                )
                raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_shared_only_integration_assignments(self) -> Config:
        """Reject shared-only integrations on isolating scopes for static and dynamic tool assignments."""
        invalid_assignments: list[str] = []
        for agent_name in sorted(self.agents):
            policy = agent_policy(self, agent_name)
            facts = agent_tool_facts(self, agent_name, policy=policy)
            scope_label = policy.scope_label
            unsupported_tools = unsupported_shared_only_integration_names(
                self.expand_tool_names([entry.name for entry in facts.authored if not entry.defer]),
                policy.effective_execution_scope,
            )
            invalid_assignments.extend(
                f"{agent_name} -> {tool_name} ({scope_label})" for tool_name in unsupported_tools
            )
            for authored_name, incompatible_tools in facts.scope_incompatible.items():
                invalid_assignments.extend(
                    f"{agent_name} -> deferred tool '{authored_name}' -> {tool_name} ({scope_label})"
                    for tool_name in incompatible_tools
                )
        if invalid_assignments:
            msg = (
                "Shared-only integrations are supported only for unscoped agents or worker_scope=shared. "
                f"Invalid assignments: {', '.join(invalid_assignments)}"
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_knowledge_base_assignments(self) -> Config:
        """Ensure agents only reference configured knowledge base IDs."""
        invalid_assignments = [
            (agent_name, base_id)
            for agent_name, agent_config in self.agents.items()
            for base_id in agent_config.knowledge_bases
            if base_id not in self.knowledge_bases
        ]
        if invalid_assignments:
            formatted = ", ".join(f"{agent_name} -> {base_id}" for agent_name, base_id in sorted(invalid_assignments))
            msg = f"Agents reference unknown knowledge bases: {formatted}"
            raise ValueError(msg)
        return self

    @classmethod
    def _validate_knowledge_base_ids(cls, base_ids: Collection[str]) -> None:
        """Apply authored knowledge-base ID constraints to any config entry point."""
        reserved_ids = sorted(base_id for base_id in base_ids if base_id.startswith(PRIVATE_KNOWLEDGE_BASE_ID_PREFIX))
        if reserved_ids:
            formatted = ", ".join(reserved_ids)
            msg = (
                "knowledge_bases keys must not use the reserved private prefix "
                f"'{PRIVATE_KNOWLEDGE_BASE_ID_PREFIX}'; invalid keys: {formatted}"
            )
            raise ValueError(msg)

        invalid_ids = sorted(base_id for base_id in base_ids if "\n" in base_id or "\r" in base_id)
        if invalid_ids:
            formatted = ", ".join(invalid_ids)
            msg = f"knowledge_bases keys must not contain line breaks; invalid keys: {formatted}"
            raise ValueError(msg)

        invalid_ids = sorted(
            base_id
            for base_id in base_ids
            if not base_id.strip() or base_id in {".", ".."} or "/" in base_id or "\\" in base_id
        )
        if invalid_ids:
            formatted = ", ".join(invalid_ids)
            msg = (
                "knowledge_bases keys must be non-empty single path components without path separators "
                f"or dot segments; invalid keys: {formatted}"
            )
            raise ValueError(msg)

    @model_validator(mode="after")
    def validate_knowledge_base_ids(self) -> Config:
        """Reject reserved, multiline, empty, and path-unsafe knowledge base IDs."""
        self._validate_knowledge_base_ids(self.knowledge_bases)
        return self

    @model_validator(mode="after")
    def validate_knowledge_base_paths_do_not_overlap(self, info: ValidationInfo) -> Config:
        """Reject parent/child top-level knowledge roots while allowing exact aliases."""
        runtime_paths = _context_runtime_paths(info)
        if runtime_paths is None or len(self.knowledge_bases) < 2:
            return self

        resolved_paths = [
            (base_id, resolve_config_relative_path(base_config.path, runtime_paths))
            for base_id, base_config in self.knowledge_bases.items()
        ]
        # Path ordering groups aliases and puts parents before their descendants;
        # any overlap therefore includes a neighboring pair.
        resolved_paths.sort(key=lambda entry: entry[1])
        for (base_id, root), (other_base_id, other_root) in pairwise(resolved_paths):
            if root == other_root:
                semantics = _knowledge_base_source_semantics(self.knowledge_bases[base_id])
                other_semantics = _knowledge_base_source_semantics(self.knowledge_bases[other_base_id])
                if semantics != other_semantics:
                    msg = (
                        "knowledge_bases exact duplicate aliases must use compatible source configuration; "
                        f"'{base_id}' and '{other_base_id}' both resolve to '{root}'"
                    )
                    raise ValueError(msg)
                continue
            if other_root.is_relative_to(root):
                msg = (
                    "knowledge_bases paths must not overlap unless they are exact duplicate aliases; "
                    f"'{base_id}' resolves to '{root}' and '{other_base_id}' resolves to '{other_root}'"
                )
                raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_private_knowledge(self) -> Config:
        """Ensure enabled private knowledge declares an explicit path."""
        invalid_private_knowledge = [
            agent_name
            for agent_name, agent_config in self.agents.items()
            if (
                agent_config.private is not None
                and agent_config.private.knowledge is not None
                and agent_config.private.knowledge.enabled
                and agent_config.private.knowledge.path is None
            )
        ]
        if invalid_private_knowledge:
            formatted = ", ".join(sorted(invalid_private_knowledge))
            msg = f"agents.<name>.private.knowledge.path is required when private.knowledge is enabled; invalid agents: {formatted}"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_private_git_knowledge_paths(self, info: ValidationInfo) -> Config:
        """Ensure git-backed private knowledge uses a dedicated subtree."""
        memory_notes_dir = Path("memory")
        memory_notes_entrypoint = Path("MEMORY.md")
        runtime_paths = _context_runtime_paths(info)
        for agent_name, agent_config in self.agents.items():
            private_config = agent_config.private
            if private_config is None or private_config.knowledge is None:
                continue
            private_knowledge = private_config.knowledge
            if private_knowledge.git is None or private_knowledge.path is None:
                continue
            knowledge_path = Path(private_knowledge.path)
            overlaps_memory_notes = _relative_paths_overlap(knowledge_path, memory_notes_dir)
            template_dir = private_config.template_dir
            if (
                knowledge_path == Path()
                or (
                    memory_backend(self, agent_name) == "file"
                    and (overlaps_memory_notes or _relative_paths_overlap(knowledge_path, memory_notes_entrypoint))
                )
                or (template_dir is not None and overlaps_memory_notes)
                or (
                    template_dir is not None
                    and runtime_paths is not None
                    and _template_contains_overlapping_subtree(
                        config_relative_path(template_dir, runtime_paths),
                        knowledge_path,
                    )
                )
            ):
                msg = (
                    f"Agent '{agent_name}' uses git-backed private knowledge at '{private_knowledge.path}', "
                    "but git-backed private knowledge must use a dedicated subtree outside the private root "
                    "and outside scaffolded private workspace content"
                )
                raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_private_template_dirs(self, info: ValidationInfo) -> Config:
        """Ensure private template directories exist when runtime path resolution is available."""
        runtime_paths = _context_runtime_paths(info)
        if runtime_paths is None or runs_in_sandbox_runner(runtime_paths):
            return self
        for agent_name, agent_config in self.agents.items():
            private_config = agent_config.private
            if private_config is None or private_config.template_dir is None:
                continue
            template_dir = config_relative_path(private_config.template_dir, runtime_paths)
            try:
                validate_workspace_template_dir(template_dir)
            except ValueError as exc:
                msg = f"Agent '{agent_name}' has invalid private.template_dir: {exc}"
                raise ValueError(msg) from exc
        return self

    @model_validator(mode="after")
    def validate_internal_user_username_not_reserved(self, info: ValidationInfo) -> Config:
        """Ensure the internal user localpart does not collide with bot accounts."""
        if self.mindroom_user is None:
            return self
        runtime_paths = _context_runtime_paths(info)
        if runtime_paths is None:
            return self
        reserved_localparts: dict[str, str] = {}
        persisted_usernames = _persisted_account_usernames(runtime_paths)
        entity_names = [ROUTER_AGENT_NAME, *self.agents, *self.teams]
        for entity_name in entity_names:
            persisted_username = persisted_usernames.get(managed_account_key(entity_name))
            if persisted_username is None:
                continue
            if entity_name == ROUTER_AGENT_NAME:
                label = f"router '{ROUTER_AGENT_NAME}'"
            elif entity_name in self.agents:
                label = f"agent '{entity_name}'"
            else:
                label = f"team '{entity_name}'"
            reserved_localparts[persisted_username] = label
        conflict = reserved_localparts.get(self.mindroom_user.username)
        if conflict:
            msg = f"mindroom_user.username '{self.mindroom_user.username}' conflicts with {conflict} Matrix localpart"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_reserved_aliases_do_not_collide_with_managed_rooms(self, info: ValidationInfo) -> Config:
        """Ensure no managed room key maps to the reserved alias of the root Space or the server emoji room."""
        runtime_paths = _context_runtime_paths(info)
        if runtime_paths is None:
            return self
        reserved_aliases: dict[str, str] = {}
        if self.matrix_space.enabled:
            reserved_aliases[managed_space_alias_localpart(runtime_paths=runtime_paths)] = "root Space"
        if self.server_emoji.enabled:
            reserved_aliases[server_emoji_alias_localpart(runtime_paths)] = "server emoji room"
        for reserved_alias_localpart, owner in reserved_aliases.items():
            colliding_rooms = sorted(
                room_key
                for room_key in self.managed_room_keys()
                if managed_room_alias_localpart(room_key, runtime_paths=runtime_paths) == reserved_alias_localpart
            )
            if colliding_rooms:
                formatted = ", ".join(colliding_rooms)
                msg = f"Managed room keys conflict with the reserved {owner} alias '{reserved_alias_localpart}': {formatted}"
                raise ValueError(msg)
        return self

    def _unexpanded_personal_agent_rooms(self) -> set[str]:
        """Collect room references declared on personal-agent templates and overrides."""
        room_refs: set[str] = set()
        for template in self.personal_agents.values():
            room_refs.update(template.agent.rooms)
            for overrides in template.users.values():
                rooms = overrides.get("rooms")
                if isinstance(rooms, list) and all(isinstance(room, str) for room in rooms):
                    room_refs.update(rooms)
        return room_refs

    def _unexpanded_personal_agent_room_keys(self) -> set[str]:
        """Collect managed room keys declared on personal-agent templates and overrides."""
        return {room for room in self._unexpanded_personal_agent_rooms() if is_managed_room_key(room)}

    @model_validator(mode="after")
    def validate_room_references_name_rooms(self, info: ValidationInfo) -> Config:
        """Reject a room reference that the runtime cannot map to a room ID."""
        runtime_paths = _context_runtime_paths(info)
        if runtime_paths is None:
            return self
        allow_unexpanded = bool(self.personal_agents) and _allows_unexpanded_personal_agents(info)
        extra_managed_rooms = self._unexpanded_personal_agent_room_keys() if allow_unexpanded else frozenset()
        references: list[tuple[str, str | None]] = [("rooms", room) for room in self.rooms]
        for name, agent in self.agents.items():
            references += [(f"agents.{name}.rooms", room) for room in agent.rooms]
            references += [(f"agents.{name}.room_thread_modes", room) for room in agent.room_thread_modes]
            if agent.listen is not None:
                references += [(f"agents.{name}.listen.rooms", room) for room in agent.listen.rooms]
            references += [
                (f"agents.{name}.automations.{automation.name}.room", automation.room)
                for automation in agent.automations or ()
            ]
        references += [(f"teams.{name}.rooms", room) for name, team in self.teams.items() for room in team.rooms]
        references += [
            (f"defaults.automations.{automation.name}.room", automation.room)
            for automation in self.defaults.automations
        ]
        references += [("room_models", room) for room in self.room_models]
        # A summary model may also be keyed by the responding agent or team, for rooms without a configured key.
        references += [
            ("room_thread_summary_models", key)
            for key in self.room_thread_summary_models
            if key not in self.agents
            and key not in self.teams
            and not (allow_unexpanded and self._is_possible_unexpanded_personal_agent_name(key))
        ]
        unknown_rooms = sorted(
            f"{location} -> {room}"
            for location, room in references
            if room is not None and not names_room(self, room, runtime_paths, extra_managed_rooms=extra_managed_rooms)
        )
        if unknown_rooms:
            msg = (
                "Each room reference must be a room key MindRoom manages, that room's full alias, or a ! room ID: "
                + ", ".join(unknown_rooms)
            )
            raise ValueError(msg)
        return self

    def get_domain(self, runtime_paths: RuntimePaths) -> str:
        """Extract the Matrix domain for one explicit runtime context."""
        homeserver = runtime_matrix_homeserver(runtime_paths)
        return extract_server_name_from_homeserver(homeserver, runtime_paths)

    @property
    def source_files(self) -> frozenset[Path]:
        """Files this config was loaded from: the top-level file plus every include.

        Empty when the config was constructed without YAML source metadata.
        """
        return self._source_files

    @property
    def source_fingerprint(self) -> str | None:
        """Fingerprint of source bytes captured at load time, including includes."""
        return self._source_fingerprint

    @property
    def uses_includes(self) -> bool:
        """Whether the loaded YAML source resolved include or expansion tags."""
        return self._uses_includes

    def record_source_metadata(
        self,
        config_path: Path,
        source_digests: dict[Path, str],
        *,
        uses_includes: bool,
    ) -> None:
        """Retain the source identity and topology of one validated YAML config."""
        self._source_files = frozenset(source_digests)
        self._source_fingerprint = source_files_fingerprint(config_path, source_digests)
        self._uses_includes = uses_includes

    def record_approved_egress(self, *, enabled: bool) -> None:
        """Retain whether this runtime enables the approved_egress tool and its approval rule."""
        self._approved_egress_enabled = enabled

    def record_personal_agent_expansion(
        self,
        instances: dict[str, PersonalAgentInstance],
        call_templates: dict[str, str],
        call_agents: dict[str, str],
    ) -> None:
        """Retain the roster instances and the call profiles copied from their templates."""
        self._personal_agent_instances = instances
        self._personal_agent_call_templates = call_templates
        self._personal_agent_call_agents = call_agents

    def record_reserved_created_agent_names(self, names: frozenset[str]) -> None:
        """Retain names reserved by the roster, including created agents skipped during expansion."""
        self._reserved_created_agent_names = names

    @property
    def reserved_created_agent_names(self) -> frozenset[str]:
        """Names that cannot belong to future personal agents, even when absent from config.agents."""
        return self._reserved_created_agent_names

    def record_generated_agents(self, generated: dict[str, GeneratedAgentInfo], *, added_agents_section: bool) -> None:
        """Keep the generated agents that validated and their dumps for authored serialization."""
        self._generated_agents = {name: info for name, info in generated.items() if name in self.agents}
        self._generated_agent_dumps = {
            name: self.agents[name].model_dump(exclude_unset=True) for name in self._generated_agents
        }
        self._personal_agents_added_agents_section = bool(self._generated_agents) and added_agents_section

    def authored_model_dump(self) -> dict[str, Any]:
        """Serialize authored config, without the personal and created agents the roster generates."""
        payload = self.runtime_model_dump()
        agents = payload.get("agents")
        if isinstance(agents, dict):
            for agent_name, info in self._generated_agents.items():
                if agents.get(agent_name) == self._generated_agent_dumps[agent_name]:
                    agents.pop(agent_name)
                elif info.created:
                    # A created agent lives only in the roster, so saving a change made here would lose it.
                    msg = f'agents.{agent_name} was created by another agent; its owners change it with agent_manager_write(action="update", ...)'
                    raise ConfigRuntimeValidationError(msg)
                # An edited personal agent stays, so saving it collides with its roster entry.
            if not agents and self._personal_agents_added_agents_section:
                payload.pop("agents")
        calls = payload.get("calls")
        if self._personal_agent_call_templates and isinstance(calls, dict):
            # Loading gave each generated agent its template's call profile; the saved config keeps the template key.
            calls["agents"] = {
                agent_name: profile
                for agent_name, profile in calls.get("agents", {}).items()
                if self._personal_agent_call_agents.get(agent_name) != profile
            } | self._personal_agent_call_templates
        return payload

    def runtime_model_dump(self) -> dict[str, Any]:
        """Serialize authored config plus the agents generated from personal_agents templates."""
        payload = self.model_dump(exclude_unset=True)
        knowledge_bases = payload.get("knowledge_bases")
        if isinstance(knowledge_bases, dict):
            for base_id in self._runtime_knowledge_base_overlays:
                knowledge_bases.pop(base_id, None)
            if not knowledge_bases:
                payload.pop("knowledge_bases", None)
        return _strip_empty_root_sections(payload)

    def effective_reload_state(self) -> tuple[dict[str, object], object, tuple[object, ...]]:
        """Compare runtime config, preserving typed approval rules and plugin settings."""
        payload = self.runtime_model_dump()
        payload.pop("plugins", None)
        return payload, self.tool_approval, tuple(entry.reload_state() for entry in self.plugins)

    def redacted_authored_model_dump(self) -> dict[str, Any]:
        """Serialize authored config for display, masking schema-marked secrets and credential-named keys."""
        return redact_authored_config(self.authored_model_dump())

    def with_runtime_knowledge_base_overlay(
        self,
        base_id: str,
        base_config: KnowledgeBaseConfig,
    ) -> Config:
        """Return an effective config with one non-authored knowledge base."""
        self._validate_knowledge_base_ids([base_id])
        if base_id in self.knowledge_bases and base_id not in self._runtime_knowledge_base_overlays:
            msg = f"Runtime knowledge base '{base_id}' conflicts with an authored knowledge base"
            raise ValueError(msg)
        config = self.model_copy(
            update={"knowledge_bases": {**self.knowledge_bases, base_id: base_config}},
        )
        config._runtime_knowledge_base_overlays = {
            **self._runtime_knowledge_base_overlays,
            base_id: base_config,
        }
        return config

    def runtime_knowledge_base_overlay(self, base_id: str) -> KnowledgeBaseConfig | None:
        """Return one runtime-only knowledge base overlay, when present."""
        return self._runtime_knowledge_base_overlays.get(base_id)

    def personal_agent_instance(self, agent_name: str) -> PersonalAgentInstance | None:
        """Return the template and owner of one generated agent, or None for an authored agent."""
        return self._personal_agent_instances.get(agent_name)

    def personal_room_settings_for(self, agent_name: str) -> PersonalRoomsConfig | None:
        """Return the settings this agent serves, directly or as an instance of the named template."""
        settings = self.personal_rooms
        instance = self.personal_agent_instance(agent_name)
        target = agent_name if instance is None else instance.template
        return settings if settings is not None and settings.agent == target else None

    def generated_agent(self, agent_name: str) -> GeneratedAgentInfo | None:
        """Return whether one personal or created agent was created and its allowed tools, or None for an authored one."""
        return self._generated_agents.get(agent_name)

    def generated_agent_owners(self, agent_name: str) -> tuple[str, ...] | None:
        """Return the owners of a personal or created agent, or None for a shared agent."""
        if (info := self.generated_agent(agent_name)) is not None and info.owners:
            return info.owners
        if (instance := self.personal_agent_instance(agent_name)) is not None:
            return (instance.user_id,)
        return None

    def tool_ceiling(self, agent_name: str) -> tuple[str, ...]:
        """Return the tools this agent's edits, or the agents it creates, may choose from; pass one's if generated."""
        if (info := self._generated_agents.get(agent_name)) is not None:
            return info.allowed_tools
        return tuple(entry.name for entry in authored_tool_entries(self, agent_name))

    def personal_agent_name(self, template: str, user_id: str) -> str | None:
        """Return the agent generated from one template for one user, or None before that user is onboarded."""
        return next(
            (
                agent_name
                for agent_name, instance in self._personal_agent_instances.items()
                if instance.template == template and instance.user_id == user_id
            ),
            None,
        )

    def get_agent(self, agent_name: str) -> AgentConfig:
        """Get an agent configuration by name.

        Args:
            agent_name: Name of the agent

        Returns:
            Agent configuration

        Raises:
            ValueError: If agent not found

        """
        if agent_name not in self.agents:
            available = ", ".join(sorted(self.agents.keys()))
            msg = f"Unknown agent: {agent_name}. Available agents: {available}"
            raise ValueError(msg)
        return self.agents[agent_name]

    def configured_team_name(self, team_name: str) -> str | None:
        """Return ``team_name`` when it names a configured team, else None: an ad hoc team is no configured entity."""
        return team_name if team_name in self.teams else None

    def entity_display_name(self, entity_name: str) -> str:
        """Return the display name of the router or of one configured agent or team."""
        if entity_name == ROUTER_AGENT_NAME:
            return ROUTER_DISPLAY_NAME
        return configured_entity(self, entity_name).display_name

    def resolve_scope(self, entity_name: str | None) -> ResolvedScope:
        """Return what one agent, team, or the router shares with every scope; None is an ad hoc team's defaults."""
        return resolve_scope(self, entity_name)

    def resolve_agent(self, agent_name: str) -> ResolvedAgent:
        """Return what one configured agent gets; an unknown name raises."""
        return resolve_agent(self, agent_name)

    @property
    def approved_egress_enabled(self) -> bool:
        """Whether this deployment gives agents the approved_egress tool, whose calls always need approval."""
        return self._approved_egress_enabled

    def get_model_context_window(self, model_name: str) -> int | None:
        """Return the configured context window for one model name, when known."""
        model_config = self.models.get(model_name)
        return model_config.context_window if model_config and model_config.context_window else None

    def fallback_references(self, model_name: str) -> list[str]:
        """Return the configured chain of fallback model references in order."""
        return fallback_references(self.models, model_name)

    def paid_overflow_references(self, model_name: str) -> list[str]:
        """Return configured paid overflow routes in dispatch order."""
        name, level = split_model_reference(model_name)
        return [
            ref if level is not None and (ref := f"{alias}@{level}") in self.models else alias
            for alias in self.models[name].codex_paid_overflow
        ]

    def effective_model_reference(self, model_name: str) -> tuple[str, str | None]:
        """Return the model alias and its effective reasoning level."""
        return effective_model_reference(self.models, model_name)

    def get_worker_grantable_credentials(self) -> frozenset[str]:
        """Return shared credential service names allowed inside isolated workers."""
        configured = self.defaults.worker_grantable_credentials
        if configured is None:
            return DEFAULT_WORKER_GRANTABLE_CREDENTIALS
        return frozenset(configured)

    def _agent_policy_seeds(self) -> dict[str, AgentPolicySeed]:
        """Return the policy seed of every configured agent."""
        return build_agent_policy_seeds(
            {agent_name: PolicyInputs.from_agent(agent) for agent_name, agent in self.agents.items()},
            default_worker_scope=self.defaults.worker_scope,
        )

    def get_agent_policies(self) -> dict[str, ResolvedAgentPolicy]:
        """Return the canonical execution policy of every configured agent."""
        return resolve_agent_policy_index(self._agent_policy_seeds()).policies

    def agent_has_tool_at_execution_scope(
        self,
        agent_name: str,
        tool_name: str,
        execution_scope: WorkerScope | None,
    ) -> bool:
        """Return whether one agent can still reach a tool at an exact execution scope."""
        if agent_name not in self.agents:
            return False
        agent = resolve_agent(self, agent_name)
        return tool_name in agent.tools.tool_names and agent.policy.effective_execution_scope == execution_scope

    def get_private_knowledge_base_agent(self, base_id: str) -> str | None:
        """Return the private agent whose synthetic private knowledge base ``base_id`` names, or None."""
        agent_name = base_id.removeprefix(PRIVATE_KNOWLEDGE_BASE_ID_PREFIX)
        if agent_name == base_id or agent_name not in self.agents:
            return None
        return agent_name if agent_policy(self, agent_name).private_knowledge_base_id == base_id else None

    def get_knowledge_base_config(self, base_id: str) -> KnowledgeBaseConfig:
        """Return one effective knowledge base config, including synthetic private bases."""
        configured = self.knowledge_bases.get(base_id)
        if configured is not None:
            return configured

        agent_name = self.get_private_knowledge_base_agent(base_id)
        private_config = self.get_agent(agent_name).private if agent_name is not None else None
        private_knowledge = private_config.knowledge if private_config is not None else None
        if private_knowledge is None or not private_knowledge.enabled or private_knowledge.path is None:
            msg = f"Knowledge base '{base_id}' is not configured"
            raise ValueError(msg)

        return KnowledgeBaseConfig(
            description=private_knowledge.description,
            path=private_knowledge.path,
            watch=private_knowledge.watch,
            chunk_size=private_knowledge.chunk_size,
            chunk_overlap=private_knowledge.chunk_overlap,
            git=private_knowledge.git,
        )

    def get_entities_referencing_tools(self, tool_names: set[str]) -> set[str]:
        """Return agents and teams that depend on any of the given tools."""
        matching_agents = {
            agent_name
            for agent_name in self.agents
            if agent_tool_facts(self, agent_name, policy=agent_policy(self, agent_name)).startup_tool_names & tool_names
        }
        matching_teams = {
            team_name
            for team_name, team_config in self.teams.items()
            if any(agent_name in matching_agents for agent_name in team_config.agents)
        }
        return matching_agents | matching_teams

    def get_agent_delegation_closure(
        self,
        agent_name: str,
        *,
        closures: dict[str, frozenset[str]] | None = None,
    ) -> frozenset[str]:
        """Return one agent plus all agents reachable through transitive delegation."""
        return get_agent_delegation_closure(agent_name, self._agent_policy_seeds(), closures=closures)

    def get_unsupported_team_agents(
        self,
        agent_names: list[str],
        *,
        allow_direct_private_agents: bool = False,
    ) -> dict[str, tuple[str, ...] | None]:
        """Return unsupported team members keyed by agent name.

        Unknown agents map to `None`.
        Supported known agents are omitted.
        Private or transitively private members map to their reachable private targets.
        """
        return get_unsupported_team_agents(
            agent_names,
            self._agent_policy_seeds(),
            allow_direct_private_agents=allow_direct_private_agents,
        )

    def assert_team_agents_supported(
        self,
        agent_names: list[str],
        *,
        team_name: str | None = None,
        allow_direct_private_agents: bool = False,
    ) -> None:
        """Reject unknown or currently unsupported team members."""
        prefix = f"Team '{team_name}'" if team_name is not None else "Team request"
        unsupported_agents = self.get_unsupported_team_agents(
            agent_names,
            allow_direct_private_agents=allow_direct_private_agents,
        )
        if not unsupported_agents:
            return
        first_unsupported_agent, private_targets = next(iter(unsupported_agents.items()))
        raise ValueError(
            unsupported_team_agent_message(
                first_unsupported_agent,
                prefix=prefix,
                private_targets=private_targets,
            ),
        )

    def team_has_unexpanded_members(self, team: TeamConfig) -> bool:
        """Return whether offline validation left some members of this team unresolved."""
        return self._allows_unexpanded_team_members and any(name not in self.agents for name in team.agents)

    @classmethod
    def is_tool_preset(cls, tool_name: str) -> bool:
        """Return whether a tool name is a known config preset."""
        return tool_name in TOOL_PRESETS

    @classmethod
    def expand_tool_names(cls, tool_names: list[str]) -> list[str]:
        """Expand tool presets and implied tools, deduping while preserving order."""
        return list(expand_tool_names(tool_names, cls.IMPLIED_TOOLS))

    @model_validator(mode="after")
    def validate_agent_automations(self) -> Config:
        """Reject automations an agent lists but cannot run, or that name an unknown model."""
        for automation in self.defaults.automations:
            if automation.model is not None and automation.model not in self.models:
                msg = self._unknown_model_message(
                    f"defaults.automations {automation.name!r}",
                    automation.model,
                    f"defaults.automations {automation.name!r} uses unknown model {automation.model!r}",
                )
                raise ValueError(msg)
        for agent_name, agent in self.agents.items():
            for automation in agent.automations or []:
                if (reason := automation_block_reason(self, agent_name, automation)) is not None:
                    msg = f"Agent {agent_name!r} {reason}"
                    raise ValueError(msg)
                if automation.model is not None and automation.model not in self.models:
                    msg = self._unknown_model_message(
                        f"Agent {agent_name!r} automation {automation.name!r}",
                        automation.model,
                        f"Agent {agent_name!r} automation {automation.name!r} uses unknown model {automation.model!r}",
                    )
                    raise ValueError(msg)
        return self

    def knowledge_graph_agents(self) -> list[str]:
        """Return the agents that build a knowledge graph."""
        return [agent_name for agent_name in self.agents if uses_knowledge_graph(self, agent_name)]

    def uses_file_memory(self) -> bool:
        """Return whether any configured agent uses file-backed memory."""
        if not self.agents:
            return memory_backend(self, None) == "file"
        return any(memory_backend(self, agent_name) == "file" for agent_name in self.agents)

    def get_all_configured_rooms(self) -> set[str]:
        """Extract all configured room references.

        Returns:
            Set of all unique room references from room, agent, and team configurations

        """
        all_room_aliases = set(self.rooms)
        for agent_config in self.agents.values():
            all_room_aliases.update(agent_config.rooms)
        for team_config in self.teams.values():
            all_room_aliases.update(team_config.rooms)
        return all_room_aliases

    def needs_owner_account(self) -> bool:
        """Return whether this config has a room (the root Space links only those) or the emoji room for the owner."""
        return bool(self.get_all_configured_rooms()) or self.server_emoji.enabled

    def managed_room_keys(self) -> set[str]:
        """Return configured room keys, excluding Matrix room IDs (`!…`) and aliases (`#…`)."""
        return {room_key for room_key in self.get_all_configured_rooms() if is_managed_room_key(room_key)}

    def get_entity_thread_mode(
        self,
        entity_name: str,
        runtime_paths: RuntimePaths,
        room_id: str | None = None,
        read: SettingRead[RoomThreadMode] | None = None,
    ) -> Literal["thread", "room"]:
        """Get effective thread mode for an agent, team, or router.

        The room's `thread_mode` setting decides for every entity when set: ``read`` is the setting a refresh just
        found, to decide by; without it, the runtime's copy of the setting.
        Otherwise agents use their explicit per-agent setting.
        Teams inherit a mode only when all member agents share it.
        Router inherits a mode only when all relevant configured agents share it.
        In ambiguous cases, default to "thread".
        """
        runtime_room_override = (
            resolve_room_setting(THREAD_MODE, runtime_paths, room_id) if read is None else read.value
        )
        if runtime_room_override is not None:
            return runtime_room_override

        if entity_name in self.agents:
            return resolve_agent_thread_mode(self.agents[entity_name], room_id, runtime_paths)

        if entity_name in self.teams:
            member_names = [name for name in self.teams[entity_name].agents if name in self.agents]
        elif entity_name == ROUTER_AGENT_NAME:
            member_names = router_agents_for_room(self.agents, self.teams, room_id, runtime_paths)
        else:
            return "thread"
        member_modes = {resolve_agent_thread_mode(self.agents[name], room_id, runtime_paths) for name in member_names}
        return next(iter(member_modes)) if len(member_modes) == 1 else "thread"

    def get_room_reply_mode(
        self,
        runtime_paths: RuntimePaths,
        room_id: str,
        read: SettingRead[RoomReplyMode] | None = None,
    ) -> RoomReplyMode:
        """Return one room's reply mode: its `reply_mode` room setting, else its `rooms` entry, else `auto`.

        ``read`` is the setting a refresh just found, to decide by; without it, the runtime's copy of the setting.
        """
        runtime_room_override = resolve_room_setting(REPLY_MODE, runtime_paths, room_id) if read is None else read.value
        if runtime_room_override is not None:
            return runtime_room_override
        room = resolve_room_scoped_value(self.rooms, room_id, runtime_paths)
        return "auto" if room is None else room.reply_mode

    def _validate_judgment_reference(self, alias: str | None, site: str) -> None:
        if alias not in (None, DISABLED_JUDGMENT) and alias not in self.judgments:
            msg = f"{site}.judgment references unknown judgment {alias!r}; define it in judgments"
            raise ValueError(msg)

    def _validate_judgment_registry(self) -> None:
        for alias, backend in self.judgments.items():
            if not alias.strip() or alias == DISABLED_JUDGMENT:
                msg = f"Invalid judgments key {alias!r}: keys must not be blank or {DISABLED_JUDGMENT!r}"
                raise ValueError(msg)
            if isinstance(backend, LLMJudgmentConfig) and backend.model not in self.models:
                msg = self._unknown_model_message(f"judgments.{alias}.model", backend.model)
                raise ValueError(msg)

    def _require_mid_turn_backend(self, settings: MidTurnConfig | None, site: str) -> None:
        if settings is not None and settings.enabled and mid_turn_judgment(self, settings) is None:
            msg = f"{site} needs mid_turn.judgment or judgments.{DEFAULT_JUDGMENT}"
            raise ValueError(msg)

    @model_validator(mode="after")
    def validate_judgments(self) -> Config:
        """Validate every configured judgment backend and authored reference."""
        self._validate_judgment_registry()
        self._validate_judgment_reference(self.router.judgment, "router")
        for feature, settings in (
            ("participation", self.defaults.participation),
            ("mid_turn", self.defaults.mid_turn),
            ("cold_cache", self.defaults.cold_cache),
        ):
            if settings is not None:
                self._validate_judgment_reference(settings.judgment, f"defaults.{feature}")
        for base, agent in (
            *((f"agents.{name}", agent) for name, agent in self.agents.items()),
            *((f"personal_agents.{name}.agent", template.agent) for name, template in self.personal_agents.items()),
        ):
            for feature, settings in (
                ("participation", agent.participation),
                ("mid_turn", agent.mid_turn),
                ("cold_cache", agent.cold_cache),
                ("contacts", agent.contacts),
            ):
                if settings is not None:
                    self._validate_judgment_reference(settings.judgment, f"{base}.{feature}")

        self._require_mid_turn_backend(self.defaults.mid_turn, "defaults.mid_turn")
        for agent_name in self.agents:
            self._require_mid_turn_backend(mid_turn(self, agent_name), f"agents.{agent_name}.mid_turn")
        return self

    def _validate_subagent_models(self) -> None:
        """Validate subagent model choices for agents and personal templates."""
        for name, base, agent in (
            *((name, f"agents.{name}", agent) for name, agent in self.agents.items()),
            *(
                (name, f"personal_agents.{name}.agent", template.agent)
                for name, template in self.personal_agents.items()
            ),
        ):
            default_model = agent.default_subagent_model
            default = f"{base}.default_subagent_model"
            if default_model is not None and default_model not in self.models:
                raise ValueError(self._unknown_model_message(default, default_model))
            if (allowed := agent.allowed_subagent_models) is None:
                continue
            field = f"{base}.allowed_subagent_models"
            for entry in allowed:
                if entry not in self.models:
                    raise ValueError(self._unknown_model_message(field, entry))
            if default_model is not None:
                if split_model_reference(default_model)[0] not in allowed:
                    msg = f"{default} ({default_model!r}) is not in {field} ({allowed!r})"
                    raise ValueError(msg)
            elif agent.model in self.models and (alias := split_model_reference(agent.model)[0]) not in allowed:
                defaults = self.defaults.tool_names if agent.include_default_tools else []
                if name in agent.delegate_to or "workflow" in self.expand_tool_names([*defaults, *agent.tool_names]):
                    msg = (
                        f"{base}.model ({agent.model!r}) is not in {field} ({allowed!r}); "
                        f"set {default} to an allowed model or include {alias!r}"
                    )
                    raise ValueError(msg)

    @model_validator(mode="after")
    def validate_agent_helper_models(self) -> Config:
        """Validate aliases for self-copies, cold-cache turns, listens, and skill reviews."""
        self._validate_subagent_models()
        if self.defaults.cheap_model is not None and self.defaults.cheap_model not in self.models:
            msg = self._unknown_model_message("defaults.cheap_model", self.defaults.cheap_model)
            raise ValueError(msg)
        for agent_name, agent in self.agents.items():
            if agent.cold_cache is not None and agent.cold_cache.enabled:
                cheap_model = agent_cheap_model(self, agent_name)
                if cheap_model is None:
                    msg = (
                        f"cold_cache needs a cheap_model for agent {agent_name!r}; "
                        "set agents.<name>.cheap_model or defaults.cheap_model"
                    )
                    raise ValueError(msg)
                self._validate_cheap_model(agent_name, cheap_model)
            elif agent.cheap_model is not None:
                self._validate_cheap_model(agent_name, agent.cheap_model)
            if agent.listen is not None and agent.listen.model is not None and agent.listen.model not in self.models:
                msg = self._unknown_model_message(f"listen model for agent {agent_name!r}", agent.listen.model)
                raise ValueError(msg)
            learning = agent.skill_learning
            for field, review_model in (("model", learning.model), ("triage_model", learning.triage_model)):
                if review_model is not None and review_model not in self.models:
                    msg = self._unknown_model_message(f"skill_learning {field} for agent {agent_name!r}", review_model)
                    raise ValueError(msg)
        return self

    def _validate_cheap_model(self, agent_name: str, cheap_model: str) -> None:
        if issue := cold_cache_cheap_model_issue(self, agent_name, cheap_model):
            raise ValueError(issue)

    @model_validator(mode="after")
    def validate_knowledge_chunk_context_models(self) -> Config:
        """Validate that every knowledge base's chunk context model is a configured model."""
        for base_id, base in self.knowledge_bases.items():
            if base.chunk_context_model is not None and base.chunk_context_model not in self.models:
                msg = self._unknown_model_message(
                    f"chunk_context_model for knowledge base {base_id!r}",
                    base.chunk_context_model,
                )
                raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_knowledge_graph(self) -> Config:
        """Validate that agents allowing graph edits have a graph, and the graph's model once any agent enables it."""
        for agent_name, agent in self.agents.items():
            if agent.knowledge_graph_edits and not uses_knowledge_graph(self, agent_name):
                msg = f"Agent {agent_name!r} knowledge_graph_edits needs knowledge_graph: true"
                raise ValueError(msg)
        has_recall = False
        variants = [
            (f"agents.{name}", agent.memory_backend, agent.knowledge_graph) for name, agent in self.agents.items()
        ]
        for name, template in self.personal_agents.items():
            prefix = f"personal_agents.{name}"
            agent = template.agent
            variants.append((f"{prefix}.agent", agent.memory_backend, agent.knowledge_graph))
            variants.extend(
                (
                    f"{prefix}.users[{user}]",
                    overrides.get("memory_backend", agent.memory_backend),
                    overrides.get("knowledge_graph", agent.knowledge_graph),
                )
                for user, overrides in template.users.items()
            )
        for path, selection, enabled in variants:
            if selection_recalls_graph(selection if selection is not None else self.memory.backend):
                has_recall = True
                # Expanded agents use the validated bool; normalize the raw personal overrides the same way.
                if not (
                    self.defaults.knowledge_graph if enabled is None else TypeAdapter(bool).validate_python(enabled)
                ):
                    msg = f"{path}.memory_backend needs knowledge_graph: true for automatic graph recall"
                    raise ValueError(msg)
        settings = self.knowledge_graph
        if not has_recall and not self.knowledge_graph_agents():
            return self
        if settings.model is None:
            msg = "knowledge_graph.model is required when an agent enables knowledge_graph"
            raise ValueError(msg)
        if settings.model not in self.models:
            msg = self._unknown_model_message("knowledge_graph model", settings.model)
            raise ValueError(msg)
        return self


def _tag_automation_unions(node: Any) -> None:  # noqa: ANN401 - a JSON schema node
    """Mark each automation union as chosen by ``name``, which the built-ins pin and plugin automations leave free."""
    if isinstance(node, dict):
        branches = node.get("oneOf")
        if isinstance(branches, list) and {"$ref": "#/$defs/PluginAutomation"} in branches:
            node["discriminator"] = {"propertyName": "name"}
        for value in node.values():
            _tag_automation_unions(value)
    elif isinstance(node, list):
        for value in node:
            _tag_automation_unions(value)


def _describe_automation_union(schema: dict[str, Any]) -> None:
    """Shape the automation union for the dashboard's form: a pinned name per built-in and a free one for plugins."""
    defs = schema["$defs"]
    for built_in in ("PromptCurationAutomation", "DreamingAutomation", "ExplorationAutomation"):
        # The form fills required fields when a variant is picked, and the name is what selects the variant.
        defs[built_in]["required"] = ["name", *defs[built_in].get("required", [])]
    plugin = defs["PluginAutomation"]
    plugin["title"] = "Plugin automation"
    # Validation errors for a plugin entry are reported under this tag, since its name is not fixed.
    plugin.setdefault("x-mindroom", {})["union_tag"] = "plugin"
    _tag_automation_unions(schema)


@cache
def dashboard_config_schema() -> dict[str, Any]:
    """Return the Config JSON schema with dashboard hints and default-factory values."""
    schema = Config.model_json_schema(schema_generator=DashboardJsonSchema)
    _describe_automation_union(schema)
    return schema


def redact_authored_config(payload: dict[str, Any]) -> dict[str, Any]:
    """Redact one authored config payload for display, letting the config schema decide for typed fields."""
    return cast("dict[str, Any]", redact_config_for_display(payload, dashboard_config_schema()))
