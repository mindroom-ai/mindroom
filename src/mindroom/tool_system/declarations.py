"""Leaf declarations shared by tool implementations and the runtime catalog."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

__all__ = [
    "ApprovalAlias",
    "ConfigField",
    "FunctionDisableRule",
    "SetupType",
    "SupportsPrimaryCallPlacement",
    "SupportsPrimaryShellEnvironment",
    "ToolAuthoredOverrideValidator",
    "ToolCategory",
    "ToolExecutionTarget",
    "ToolFileAccess",
    "ToolManagedInitArg",
    "ToolMetadata",
    "ToolStatus",
    "ToolValidationInfo",
    "bool_config_field",
    "is_ai_service_tool",
    "unconfined_by_file_access",
]

_BUILTIN_AI_SERVICE_TOOLS: frozenset[str] = frozenset(
    {
        "openai",
        "gemini",
        "groq",
        "cartesia",
        "eleven_labs",
        "fal",
        "replicate",
        "modelslabs",
        "lumalabs",
        "claude_agent",
        "mem0",
        "zep",
        "matrix_voice_message",
        "agentql",
        "scrapegraph",
        "tavily",
        "linkup",
        "exa",
        "jina",
        "firecrawl",
    },
)


@runtime_checkable
class SupportsPrimaryCallPlacement(Protocol):
    """Toolkit-owned placement for calls that need the live primary runtime."""

    def runs_on_primary(self, function_name: str, arguments: Mapping[str, object]) -> bool:
        """Return whether one bound call must keep its original primary entrypoint."""
        ...


@runtime_checkable
class SupportsPrimaryShellEnvironment(SupportsPrimaryCallPlacement, Protocol):
    """A toolkit that can supply the environment of its own local shell commands."""

    def primary_shell_environment(self) -> Mapping[str, str]:
        """Return the environment the toolkit gives an ordinary local command."""
        ...


class ToolAuthoredOverrideValidator(str, Enum):
    """Explicit authored-override validation modes for a tool."""

    DEFAULT = "default"
    MCP = "mcp"


class ToolCategory(str, Enum):
    """Tool categories for organization."""

    EMAIL = "email"
    ENTERTAINMENT = "entertainment"
    SOCIAL = "social"
    DEVELOPMENT = "development"
    RESEARCH = "research"
    INFORMATION = "information"
    PRODUCTIVITY = "productivity"
    COMMUNICATION = "communication"
    INTEGRATIONS = "integrations"
    SMART_HOME = "smart_home"


class ToolStatus(str, Enum):
    """Tool availability status."""

    AVAILABLE = "available"
    REQUIRES_CONFIG = "requires_config"


class SetupType(str, Enum):
    """Tool setup type."""

    NONE = "none"
    API_KEY = "api_key"
    OAUTH = "oauth"
    SPECIAL = "special"


class ToolExecutionTarget(str, Enum):
    """Default runtime location for one tool."""

    PRIMARY = "primary"
    WORKER = "worker"


class ToolFileAccess(str, Enum):
    """How a tool's own local file access relates to the agent ``file_access`` setting."""

    NONE = "none"  # takes no local file paths
    AGENT = "agent"  # follows the agent's file_access setting
    UNCONFINED = "unconfined"  # not confined by file_access; only a worker isolates its local file access


class ToolManagedInitArg(str, Enum):
    """Explicit MindRoom-managed constructor inputs."""

    RUNTIME_PATHS = "runtime_paths"
    CREDENTIALS_MANAGER = "credentials_manager"
    WORKER_TARGET = "worker_target"
    RUNTIME_CONFIG = "runtime_config"
    TOOL_OUTPUT_WORKSPACE_ROOT = "tool_output_workspace_root"
    WORKSPACE_IN_WORKER = "workspace_in_worker"
    CURRENT_ROOM_ID = "current_room_id"
    AGENT_NAME = "agent_name"
    FILE_ACCESS = "file_access"
    AGENT_STATE_ROOT = "agent_state_root"
    SHARED_DIRECTORY_ROOTS = "shared_directory_roots"
    IN_SANDBOX_REQUEST = "in_sandbox_request"


@dataclass
class ConfigField:
    """Definition of a configuration field."""

    name: str
    label: str
    type: Literal["boolean", "number", "password", "text", "url", "select", "string[]"] = "text"
    required: bool = True
    default: Any = None
    placeholder: str | None = None
    description: str | None = None
    options: list[dict[str, str]] | None = None
    validation: dict[str, Any] | None = None
    authored_override: bool = True
    # Variables the field falls back to, in order, when no saved, inline, or runtime value sets it, read as
    # `RuntimePaths.first_env_value` reads them: the process environment, the `.env`, then each `<NAME>_FILE`.
    env: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Keep a password field out of tool entries: only saved settings or the environment may set a secret."""
        if self.type == "password":
            self.authored_override = False


def bool_config_field(
    name: str,
    label: str,
    default: bool | None = True,
    *,
    description: str | None = None,
) -> ConfigField:
    """Return an optional boolean configuration field."""
    return ConfigField(
        name=name,
        label=label,
        type="boolean",
        required=False,
        default=default,
        description=description,
    )


@dataclass(frozen=True)
class ApprovalAlias:
    """Calls of a toolkit's function that do what calls of ``judged_as`` do, so ``judged_as``'s rules judge them too.

    ``judge`` returns the arguments of each call of ``judged_as`` one call amounts to, read from that call's arguments
    alone, since an approval covers exactly those: an empty list for a call that amounts to none, and None when its
    arguments cannot tell, which asks for approval whenever ``judged_as``'s rules may.
    With ``equivalent_spellings``, the first map gets ordinary first-match evaluation, including scripts.
    Other spellings can add requirements selected by their own arguments, but cannot relax that decision.
    """

    judged_as: str
    judge: Callable[[Mapping[str, object]], Sequence[Mapping[str, object]] | None]
    allow_non_resumable_passthrough: bool = False
    equivalent_spellings: bool = False


@dataclass(frozen=True)
class ToolValidationInfo:
    """Validation-only metadata for authored tool references."""

    name: str
    config_fields: tuple[ConfigField, ...] = ()
    agent_override_fields: tuple[ConfigField, ...] = ()
    authored_override_validator: ToolAuthoredOverrideValidator = ToolAuthoredOverrideValidator.DEFAULT
    file_access: ToolFileAccess = ToolFileAccess.NONE
    supports_toolkit_filters: bool = False
    requires_room_context: bool = False
    requires_primary_runtime: bool = False
    runtime_loadable: bool = True
    unavailable_due_to_plugin_load_error: bool = False
    retired_functions: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class FunctionDisableRule:
    """Declarative rule predicting functions omitted by a toolkit constructor."""

    setting: str
    functions: tuple[str, ...]
    when: Literal["falsy", "empty_list"] = "falsy"


@dataclass(frozen=True)
class ToolMetadata:
    """Complete metadata for a tool.

    ``requires_room_context`` marks toolkits that need the live Matrix room
    runtime, including its client, requester, and conversation context.
    ``requires_conversation`` marks toolkits that need the calling agent's
    conversation, such as its session, model, and usage accounting, but no room.
    ``requires_primary_runtime`` prevents worker routing even when an authored
    ``worker_tools`` override selects the tool. It is independent from the
    overridable ``default_execution_target``.
    ``requires_native_run`` limits calls to native agent-run dispatch.
    """

    name: str
    display_name: str
    description: str
    category: ToolCategory
    # Required so every tool, including plugins and MCP servers, states how it reaches local files.
    file_access: ToolFileAccess
    status: ToolStatus = ToolStatus.AVAILABLE
    setup_type: SetupType = SetupType.NONE
    default_execution_target: ToolExecutionTarget = ToolExecutionTarget.PRIMARY
    requires_primary_runtime: bool = False
    consumes_workspace_paths: bool = False
    # Runs arbitrary programs (shell, interpreters, containers); independent of the file_access class.
    executes_code: bool = False
    ai_service_tool: bool = False
    requires_room_context: bool = False
    requires_conversation: bool = False
    requires_native_run: bool = False
    icon: str | None = None
    icon_color: str | None = None
    config_fields: list[ConfigField] | None = None
    agent_override_fields: list[ConfigField] | None = None
    authored_override_validator: ToolAuthoredOverrideValidator = ToolAuthoredOverrideValidator.DEFAULT
    dependencies: list[str] | None = None
    # Optional extra that installs this tool's dependencies; None means the extra named like the tool.
    dependency_extra: str | None = None
    auth_provider: str | None = None
    oauth_fallback_fields: tuple[str, ...] = ()
    docs_url: str | None = None
    helper_text: str | None = None
    function_names: tuple[str, ...] = ()
    # The toolkit's functions that change the workspace's files, by writing them or by running code there. A toolkit
    # that names none and runs code counts as changing them through every function.
    workspace_writers: tuple[str, ...] = ()
    # The toolkit's functions, by name, whose calls another function's approval rules judge too.
    approval_aliases: Mapping[str, ApprovalAlias | tuple[ApprovalAlias, ...]] = field(default_factory=dict)
    # The toolkit's action-dispatched functions whose timed approval grants bind to (tool_name, action).
    action_scoped_grants: tuple[str, ...] = ()
    # Retired function names mapped to their replacement function name, for fail-closed approval rule validation.
    retired_functions: Mapping[str, str] = field(default_factory=dict)
    # A dispatcher is offered when `all` or at least one of its constructor action toggles is enabled.
    function_action_toggles: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    # Predict additional functions the constructor will omit for the effective settings, independently of `all`.
    disabled_function_rules: tuple[FunctionDisableRule, ...] = ()
    managed_init_args: tuple[ToolManagedInitArg, ...] = ()
    supports_toolkit_filters: bool = False
    factory: Callable[[], type] | None = None
    # Set only on the entry of one configured MCP server.
    mcp_server_id: str | None = None

    @property
    def mcp_available(self) -> bool:
        """Whether the MCP gateway can use the tool without a room, conversation, or native run."""
        return not (self.requires_room_context or self.requires_conversation or self.requires_native_run)


def is_ai_service_tool(tool_name: str, metadata: ToolMetadata | None) -> bool:
    """Return whether this registered toolkit uses an external AI service."""
    return tool_name in _BUILTIN_AI_SERVICE_TOOLS or bool(metadata and metadata.ai_service_tool)


def unconfined_by_file_access(metadata: ToolMetadata, file_access: str) -> bool:
    """Return whether an agent's ``file_access`` setting leaves a tool's local file access unconfined.

    An ``unconfined`` tool always is, and a tool that follows the setting is under ``unrestricted`` access.
    """
    return metadata.file_access is ToolFileAccess.UNCONFINED or (
        metadata.file_access is ToolFileAccess.AGENT and file_access == "unrestricted"
    )
